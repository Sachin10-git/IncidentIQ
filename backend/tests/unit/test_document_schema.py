"""Tests for the normalized IncidentIQ document schema."""

from datetime import datetime, timezone

import pytest
from app.schemas.document import NormalizedDocument
from pydantic import ValidationError


def valid_document_data() -> dict[str, object]:
    return {
        "document_id": "postmortem:test",
        "source_type": "postmortem",
        "source_name": "Postmortems.app",
        "source_record_id": "00b7f759-21f8-4767-8803-f09d863005cd",
        "title": "Test incident",
        "text": "Detailed synthetic evidence.",
        "document_type": "postmortem",
        "is_synthetic": False,
        "source_record_hash": "a" * 64,
        "labels": [],
        "categories": [],
        "keywords": [],
    }


def test_valid_document_normalizes_utc_datetime() -> None:
    data = valid_document_data()
    data["created_at"] = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

    document = NormalizedDocument.model_validate(data)

    assert document.created_at == datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    assert document.schema_version == "1.0"


def test_naive_datetime_is_rejected() -> None:
    data = valid_document_data()
    data["created_at"] = datetime(2026, 1, 1, 12, 0)

    with pytest.raises(ValidationError, match="timezone"):
        NormalizedDocument.model_validate(data)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("document_id", ""),
        ("source_record_id", ""),
        ("title", ""),
        ("text", ""),
        ("source_record_hash", "not-a-hash"),
    ],
)
def test_required_identifiers_and_text_are_validated(field_name: str, value: str) -> None:
    data = valid_document_data()
    data[field_name] = value

    with pytest.raises(ValidationError):
        NormalizedDocument.model_validate(data)


def test_document_is_frozen() -> None:
    document = NormalizedDocument.model_validate(valid_document_data())

    with pytest.raises(ValidationError):
        document.title = "changed"
