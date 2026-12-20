"""Timestamp and JSON serialization helpers for persistence."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from app.database.exceptions import SerializationError

_TIMESTAMP_FORMAT = "microseconds"


def utc_now() -> datetime:
    """Return the current UTC timestamp in the canonical naive representation."""
    return datetime.now(UTC).replace(tzinfo=None)


def normalize_utc(value: datetime) -> datetime:
    """Normalize a datetime to naive UTC for storage and comparison."""
    if value.tzinfo is not None:
        return value.astimezone(UTC).replace(tzinfo=None)
    return value


def serialize_timestamp(value: datetime) -> str:
    """Serialize a datetime as fixed-width naive UTC ISO 8601 text."""
    return normalize_utc(value).isoformat(timespec=_TIMESTAMP_FORMAT)


def deserialize_timestamp(value: str | None) -> datetime | None:
    """Parse a stored timestamp into a naive UTC datetime."""
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise SerializationError("Invalid timestamp in persisted record") from exc
    if parsed.tzinfo is not None:
        return parsed.astimezone(UTC).replace(tzinfo=None)
    return parsed


def serialize_json(value: Any) -> str:
    """Serialize a JSON-compatible value without non-standard constants."""
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise SerializationError("Value is not JSON-compatible") from exc


def deserialize_json(value: str | None) -> Any:
    """Parse stored JSON while rejecting non-standard numeric constants."""
    if value is None:
        return None

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Unsupported JSON constant: {token}")

    try:
        return json.loads(value, parse_constant=_reject_constant)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SerializationError("Invalid JSON in persisted record") from exc
