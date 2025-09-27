import datetime as dt

import pytest

from mainapp.datetime_utils import parse_iso_datetime


def test_parse_trailing_z_is_normalised_to_utc():
    parsed = parse_iso_datetime("2023-03-25T12:00:00Z")
    assert parsed == dt.datetime(2023, 3, 25, 12, 0, tzinfo=dt.timezone.utc)


def test_parse_offset_without_colon():
    parsed = parse_iso_datetime("2023-03-25T12:00:00+0530")
    assert parsed.utcoffset() == dt.timedelta(hours=5, minutes=30)


def test_existing_colon_offset_is_preserved():
    parsed = parse_iso_datetime("2023-03-25T12:00:00+05:30")
    assert parsed.utcoffset() == dt.timedelta(hours=5, minutes=30)


def test_whitespace_is_ignored():
    parsed = parse_iso_datetime(" 2023-03-25T12:00:00Z ")
    assert parsed == dt.datetime(2023, 3, 25, 12, 0, tzinfo=dt.timezone.utc)


def test_invalid_value_raises_value_error():
    with pytest.raises(ValueError):
        parse_iso_datetime("")


def test_non_string_type_raises_type_error():
    with pytest.raises(TypeError):
        parse_iso_datetime(123)  # type: ignore[arg-type]
