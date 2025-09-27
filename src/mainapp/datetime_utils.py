"""Datetime helpers for working with ISO 8601 timestamps."""
from __future__ import annotations

from datetime import datetime
import re
from typing import Final

_COLONLESS_OFFSET_RE: Final = re.compile(
    r"^(?P<body>.+?)(?P<sign>[+-])(?P<hours>\d{2})(?P<minutes>\d{2})$"
)


def _normalise_offset(value: str) -> str:
    """Return a representation compatible with :func:`datetime.fromisoformat`.

    Python's :func:`datetime.fromisoformat` expects a colon in the timezone
    offset, while many APIs emit ``+HHMM`` without a separator.  This helper
    inserts the missing colon when necessary and also converts ``Z`` to the
    explicit ``+00:00`` form.
    """

    value = value.strip()
    if not value:
        return value

    if value[-1] in {"Z", "z"}:
        return f"{value[:-1]}+00:00"

    match = _COLONLESS_OFFSET_RE.match(value)
    if match:
        body = match.group("body")
        # Guard against already-normalised offsets such as ``+05:30``.
        if not body.endswith(":") and not body.endswith("+") and not body.endswith("-"):
            hours = match.group("hours")
            minutes = match.group("minutes")
            sign = match.group("sign")
            return f"{body}{sign}{hours}:{minutes}"

    return value


def parse_iso_datetime(value: str) -> datetime:
    """Parse an ISO 8601 timestamp and return a timezone-aware datetime.

    The stock :func:`datetime.fromisoformat` raises ``ValueError`` for
    timestamps that use a trailing ``Z`` or ``+HHMM`` style offsets.  The
    project receives data in these formats from upstream APIs, which previously
    caused a runtime crash.  The parser now normalises these inputs before
    delegating to :func:`datetime.fromisoformat`.

    Args:
        value: The ISO 8601 timestamp string to parse.

    Returns:
        A :class:`~datetime.datetime` instance representing the parsed value.

    Raises:
        TypeError: If ``value`` is not a string.
        ValueError: If the value cannot be parsed as ISO 8601 datetime.
    """

    if not isinstance(value, str):  # type: ignore[unreachable]
        raise TypeError("parse_iso_datetime expects a string input")

    normalised = _normalise_offset(value)
    if not normalised:
        raise ValueError("ISO timestamp must not be empty")

    try:
        return datetime.fromisoformat(normalised)
    except ValueError as exc:  # pragma: no cover - defensive message wrapping
        raise ValueError(f"Invalid ISO 8601 datetime: {value!r}") from exc
