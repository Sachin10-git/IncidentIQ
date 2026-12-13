"""Unit tests for Postmortems.app parsing."""

import copy
import json
from pathlib import Path

import pytest
from app.ingestion.parsers.common import ParserValidationError
from app.ingestion.parsers.postmortem_parser import parse_postmortem_record


def postmortem_record() -> dict[str, object]:
    return {
        "UUID": "00b7f759-21f8-4767-8803-f09d863005cd",
        "URL": "https://example.com/postmortem",
        "ArchiveURL": "https://archive.example.com/postmortem",
        "Title": "Database incident",
        "Summary": "Database nodes lost availability.",
        "Description": "Detailed database incident narrative.",
        "StartTime": "2026-01-01T10:00:00Z",
        "EndTime": "2026-01-01T11:00:00Z",
        "SourcePublishedAt": "2026-01-02T12:00:00+00:00",
        "SourceFetchedAt": "2026-01-03T12:00:00Z",
        "Categories": ["database"],
        "Keywords": ["timeout", "postgresql"],
        "Company": "Example Company",
        "Product": "Order Database",
    }


def test_postmortem_parses_expected_fields() -> None:
    raw = postmortem_record()

    document = parse_postmortem_record(raw)

    assert document.source_record_id == "00b7f759-21f8-4767-8803-f09d863005cd"
    assert document.document_id == "postmortem:00b7f759-21f8-4767-8803-f09d863005cd"
    assert document.title == "Database incident"
    assert document.summary == "Database nodes lost availability."
    assert document.text == "Detailed database incident narrative."
    assert document.service == "Order Database"
    assert document.categories == ["database"]
    assert document.keywords == ["timeout", "postgresql"]
    assert document.archive_url.startswith("https://archive.")
    assert document.source_metadata["company"] == "Example Company"


def test_postmortem_sentinel_timestamps_become_null() -> None:
    raw = postmortem_record()
    raw["StartTime"] = "0001-01-01T00:00:00Z"
    raw["EndTime"] = "0001-01-01T00:00:00Z"
    raw["SourcePublishedAt"] = "0001-01-01T00:00:00Z"

    document = parse_postmortem_record(raw)

    assert document.incident_start is None
    assert document.incident_end is None
    assert document.created_at is None


def test_postmortem_naive_timestamp_is_rejected() -> None:
    raw = postmortem_record()
    raw["SourceFetchedAt"] = "2026-01-03T12:00:00"

    with pytest.raises(ParserValidationError, match="timezone"):
        parse_postmortem_record(raw)


def test_postmortem_noncanonical_uuid_is_rejected() -> None:
    raw = postmortem_record()
    raw["UUID"] = "00b7f75921f84769880af09d863005cd"

    with pytest.raises(ParserValidationError, match="canonical"):
        parse_postmortem_record(raw)


def test_postmortem_input_is_not_mutated() -> None:
    raw = postmortem_record()
    before = copy.deepcopy(raw)

    parse_postmortem_record(raw)

    assert raw == before


def test_postmortem_hash_is_deterministic() -> None:
    raw = postmortem_record()

    first = parse_postmortem_record(raw)
    second = parse_postmortem_record(copy.deepcopy(raw))

    assert first.document_id == second.document_id
    assert first.source_record_hash == second.source_record_hash


def test_real_postmortem_raw_record_parses() -> None:
    project_root = Path(__file__).resolve().parents[3]
    raw_path = (
        project_root / "data" / "raw" / "postmortems" / "00b7f759-21f8-4767-8803-f09d863005cd.json"
    )
    raw = json.loads(raw_path.read_text(encoding="utf-8"))

    document = parse_postmortem_record(raw)

    assert document.source_record_id == "00b7f759-21f8-4767-8803-f09d863005cd"
    assert document.incident_start is None
    assert document.incident_end is None
