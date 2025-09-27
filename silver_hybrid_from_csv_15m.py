# -*- coding: utf-8 -*-
"""
Hybrid ARIMA + LSTM for Silver (15m CSV input) — Signal Ready
Usage:
  python silver_hybrid_from_csv_15m.py --si-csv F:\\B\\data\\silver_15m_close_15T.csv --threshold_bps 5 --cost_bps 10
"""
import os, argparse
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


def set_seed(seed: int = 42):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def fetch_close_from_csv(path, colname="SI=F"):
    s = pd.read_csv(path, parse_dates=["Date"], index_col="Date")[colname]
    s = s.dropna().rename(colname).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s


def compute_rsi_vol(series: pd.Series, rsi_window=14, vol_window=20):
    s = series.astype(float)
    delta = s.diff()
    up = np.where(delta > 0, delta, 0.0)
    down = np.where(delta < 0, -delta, 0.0)
    roll_up = pd.Series(up, index=s.index).rolling(rsi_window).mean()
    roll_down = pd.Series(down, index=s.index).rolling(rsi_window).mean()
    rs = roll_up / (roll_down + 1e-9)
    rsi14 = 100.0 - (100.0 / (1.0 + rs))
    vol20 = s.pct_change().rolling(vol_window).std()
    return rsi14, vol20


def make_supervised(residuals: pd.Series, exog_df: pd.DataFrame = None, window: int = 480, horizon: int = 1):
    res = residuals.values
    X_list, y_list, idx = [], [], []
    exog_np = exog_df.values if exog_df is not None else None
    for t in range(window, len(res) - horizon + 1):
        seq = res[t-window:t]
        if exog_np is not None:
            seq_ex = exog_np[t-1, :]
            seq = np.hstack([seq, seq_ex])
        X_list.append(seq)
        y_list.append(res[t + horizon - 1])
        idx.append(residuals.index[t + horizon - 1])
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    index = pd.Index(idx, name="date")
    return X, y, index


def build_lstm(input_dim: int):
    model = Sequential([
        LSTM(32, input_shape=(1, input_dim), return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(loss="mse", optimizer="adam")
    return model


def decide_action(yhat_next, threshold_bps=5.0):
    thr = threshold_bps / 10000.0
    if yhat_next > thr:
        return "BUY"
    elif yhat_next > 0.0:
        return "FLAT"
    else:
        return "EXIT"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--si-csv", required=True, help="Path to 15m Close CSV (column 'SI=F')")
    ap.add_argument("--threshold_bps", type=float, default=5.0, help="entry threshold in bps")
    ap.add_argument("--cost_bps", type=float, default=10.0, help="txn cost per position change in bps")
    ap.add_argument("--window", type=int, default=480, help="lookback window for residuals")
    args = ap.parse_args()

    set_seed(42)

    si = fetch_close_from_csv(args.si_csv, "SI=F")
    df = pd.DataFrame({"SI=F": si}).dropna()

    logp = np.log(df["SI=F"]).dropna()

    arima = SARIMAX(logp, order=(1,1,1), enforce_stationarity=False, enforce_invertibility=False)
    arima_res = arima.fit(disp=False)

    resid = pd.Series(arima_res.resid, index=logp.index).dropna()

    exog = pd.DataFrame(index=resid.index)  # placeholder (no exog)

    rsi14, vol20 = compute_rsi_vol(df["SI=F"])
    rsi_last = float(rsi14.dropna().iloc[-1]) if rsi14.dropna().shape[0] else float("nan")
    vol_last = float(vol20.dropna().iloc[-1]) if vol20.dropna().shape[0] else float("nan")
    ret_dxy_last = 0.0

    WINDOW, HORIZON = args.window, 1
    X, y, idx = make_supervised(resid, exog, window=WINDOW, horizon=HORIZON)

    n = X.shape[0]
    test_size = int(0.2 * n)
    valid_size = int(0.1 * n)
    train_end = n - test_size - valid_size
    valid_end = n - test_size

    X_tr_raw, y_tr = X[:train_end], y[:train_end]
    X_v_raw, y_v = X[train_end:valid_end], y[train_end:valid_end]
    X_te_raw, y_te = X[valid_end:], y[valid_end:]
    idx_te = idx[valid_end:]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw)
    X_v = scaler.transform(X_v_raw) if len(X_v_raw) else X_v_raw
    X_te = scaler.transform(X_te_raw)

    def reshape_for_lstm(arr):
        if arr.size == 0:
            return arr.reshape(0, 1, X.shape[1])
        return arr.reshape(arr.shape[0], 1, arr.shape[1])

    X_tr = reshape_for_lstm(X_tr)
    X_v = reshape_for_lstm(X_v) if len(X_v_raw) else None
    X_te = reshape_for_lstm(X_te)

    model = build_lstm(X_tr.shape[-1])

    if X_v is not None and len(X_v_raw):
        es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
        fit_kwargs = {"validation_data": (X_v, y_v), "callbacks": [es]}
    else:
        es = EarlyStopping(monitor="loss", patience=10, restore_best_weights=True)
        fit_kwargs = {"callbacks": [es]}

    model.fit(X_tr, y_tr, epochs=200, batch_size=64, verbose=0, **fit_kwargs)

    yhat_resid = model.predict(X_te, verbose=0).flatten()

    try:
        arima_pred = arima_res.get_prediction(start=idx_te[0], end=idx_te[-1])
        arima_mean = pd.Series(arima_pred.predicted_mean, index=idx_te)
    except Exception:
        steps = len(idx_te)
        arima_fore = arima_res.get_forecast(steps=steps)
        arima_mean = pd.Series(arima_fore.predicted_mean.values, index=idx_te)

    logp_pred = arima_mean.add(pd.Series(yhat_resid, index=idx_te), fill_value=0.0)

    true_logp = logp.loc[logp_pred.index]
    ret_true = true_logp.diff().dropna()
    ret_pred = logp_pred.diff().dropna()
    common_idx = ret_true.index.intersection(ret_pred.index)
    rmse = mean_squared_error(ret_true.loc[common_idx], ret_pred.loc[common_idx], squared=False)
    mae = mean_absolute_error(ret_true.loc[common_idx], ret_pred.loc[common_idx])

    print("=== Test metrics (log-returns) ===")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE:  {mae:.6f}")

    signal_series = (ret_pred.loc[common_idx] > 0).astype(int)
    trade = signal_series.shift(1).fillna(0)
    net = trade * ret_true.loc[common_idx]
    pos_change = trade.diff().abs().fillna(trade)
    cost = pos_change * (args.cost_bps / 10000.0)
    net_after = net - cost
    equity = net_after.cumsum().apply(np.exp)

    plt.figure()
    equity.plot(title="Hybrid ARIMA+LSTM Equity (15m, net of costs)")
    plt.xlabel("Date"); plt.ylabel("Equity")
    plt.tight_layout()
    plt.savefig("silver_hybrid_equity.png")
    print("Saved: silver_hybrid_equity.png")

    arima_next = arima_res.get_forecast(steps=1).predicted_mean.iloc[0]
    last_resid_window = resid.iloc[-WINDOW:].values
    x_next = last_resid_window.astype(np.float32).reshape(1, -1)
    x_next_scaled = scaler.transform(x_next).reshape(1, 1, x_next.shape[1])
    yhat_resid_next = float(model.predict(x_next_scaled, verbose=0).flatten()[0])

    logp_last = float(logp.iloc[-1])
    logp_next_pred = float(arima_next + yhat_resid_next)
    yhat_next_return = logp_next_pred - logp_last

    action = decide_action(yhat_next_return, threshold_bps=args.threshold_bps)

    print("=== Signal (next 15m bar) ===")
    print(f"CSV: {args.si_csv}")
    print(f"yhat_hyb (next log-return): {yhat_next_return:.6f}")
    print(f"RSI14: {rsi_last:.2f}   vol20: {vol_last:.6f}   ret_DXY(last): {ret_dxy_last:.6f}")
    print(f"ACTION: {action} (threshold_bps={args.threshold_bps:.1f}, cost_bps={args.cost_bps:.1f})")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rep_csv = f"hybrid_signal_report_{ts}.csv"
    pd.DataFrame([{
        "csv": args.si_csv,
        "threshold_bps": args.threshold_bps,
        "cost_bps": args.cost_bps,
        "window": args.window,
        "yhat_hyb_next": yhat_next_return,
        "RSI14": rsi_last,
        "vol20": vol_last,
        "ret_DXY_last": ret_dxy_last,
        "ACTION": action,
        "RMSE_test": rmse,
        "MAE_test": mae
    }]).to_csv(rep_csv, index=False)

    with open(f"hybrid_signal_report_{ts}.txt", "w", encoding="utf-8") as f:
        f.write(f"CSV={args.si_csv}\n")
        f.write(f"threshold_bps={args.threshold_bps}  cost_bps={args.cost_bps}  window={args.window}\n")
        f.write(f"yhat_hyb_next={yhat_next_return:.6f}\n")
        f.write(f"RSI14={rsi_last:.2f}  vol20={vol_last:.6f}  ret_DXY(last)={ret_dxy_last:.6f}\n")
        f.write(f"ACTION={action}\n")
        f.write(f"RMSE_test={rmse:.6f}  MAE_test={mae:.6f}\n")

    print(f"Saved reports: {rep_csv}, hybrid_signal_report_{ts}.txt")


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    set_seed(42)
    main()
