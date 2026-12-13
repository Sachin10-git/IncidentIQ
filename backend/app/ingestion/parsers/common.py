"""Shared parsing helpers for normalized evidence documents."""

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

SENTINEL_TIMESTAMP = "0001-01-01T00:00:00Z"


class ParserValidationError(ValueError):
    """Raised when an input JSON structure cannot be parsed safely."""


def canonical_sha256(record: dict[str, Any]) -> str:
    """Hash the canonical JSON representation of an original parsed record."""

    canonical = json.dumps(
        record,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def parse_timezone_datetime(
    value: object,
    field_name: str,
    *,
    allow_sentinel: bool = False,
) -> datetime | None:
    """Parse an ISO 8601 timestamp and normalize it to UTC."""

    if value is None:
        return None
    if not isinstance(value, str):
        raise ParserValidationError(f"{field_name} must be an ISO 8601 string or null.")

    normalized = value.strip()
    if allow_sentinel and normalized == SENTINEL_TIMESTAMP:
        return None
    if not normalized:
        return None

    try:
        parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ParserValidationError(
            f"{field_name} is not a valid ISO 8601 timestamp: {value}"
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ParserValidationError(f"{field_name} must include timezone information.")
    return parsed.astimezone(timezone.utc)


def require_dict(value: object, field_name: str) -> dict[str, Any]:
    """Require a dictionary value."""

    if not isinstance(value, dict):
        raise ParserValidationError(f"{field_name} must be a JSON object.")
    return value


def require_non_empty_string(value: object, field_name: str) -> str:
    """Require a non-empty string value."""

    if not isinstance(value, str) or not value.strip():
        raise ParserValidationError(f"{field_name} must be a non-empty string.")
    return value.strip()
