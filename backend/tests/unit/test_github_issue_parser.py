"""Unit tests for GitHub issue parsing."""

import copy
import json
from pathlib import Path

import pytest
from app.ingestion.parsers.common import ParserValidationError
from app.ingestion.parsers.github_issue_parser import parse_github_issue_record


def github_issue_record() -> dict[str, object]:
    return {
        "source": {
            "name": "GitHub Issues",
            "provider": "GitHub",
            "repository": "kubernetes/kubernetes",
            "source_url": "https://github.com/kubernetes/kubernetes/issues/144904",
            "api_url": "https://api.github.com/repos/kubernetes/kubernetes/issues/144904",
            "collected_at": "2026-12-13T08:35:16Z",
            "record_type": "reported_issue",
            "confirmed_incident": False,
        },
        "issue": {
            "number": 144904,
            "title": "RWX volume expansion issue",
            "body": "Detailed reproduction steps.",
            "labels": [
                {"name": "kind/bug"},
                {"name": "sig/storage"},
            ],
            "state": "open",
            "created_at": "2026-12-12T11:54:05Z",
            "updated_at": "2026-12-12T11:54:14Z",
            "html_url": "https://github.com/kubernetes/kubernetes/issues/144904",
            "api_url": "https://api.github.com/repos/kubernetes/kubernetes/issues/144904",
        },
    }


def test_github_issue_parses_expected_fields() -> None:
    raw = github_issue_record()

    document = parse_github_issue_record(raw)

    assert document.repository == "kubernetes/kubernetes"
    assert document.issue_number == 144904
    assert document.source_record_id == "kubernetes/kubernetes#144904"
    assert document.document_id == "github_issue:kubernetes/kubernetes:144904"
    assert document.labels == ["kind/bug", "sig/storage"]
    assert document.text == "Detailed reproduction steps."
    assert document.incident_start is None
    assert document.environment is None
    assert document.source_metadata["confirmed_incident"] is False


def test_github_issue_null_body_falls_back_to_title() -> None:
    raw = github_issue_record()
    raw_issue = raw["issue"]
    assert isinstance(raw_issue, dict)
    raw_issue["body"] = None
    raw_issue["labels"] = []

    document = parse_github_issue_record(raw)

    assert document.text == "RWX volume expansion issue"
    assert document.labels == []


def test_github_issue_missing_number_is_rejected() -> None:
    raw = github_issue_record()
    raw_issue = raw["issue"]
    assert isinstance(raw_issue, dict)
    raw_issue.pop("number")

    with pytest.raises(ParserValidationError, match="number"):
        parse_github_issue_record(raw)


def test_github_issue_input_is_not_mutated() -> None:
    raw = github_issue_record()
    before = copy.deepcopy(raw)

    parse_github_issue_record(raw)

    assert raw == before


def test_github_issue_hash_is_deterministic() -> None:
    raw = github_issue_record()

    first = parse_github_issue_record(raw)
    second = parse_github_issue_record(copy.deepcopy(raw))

    assert first.document_id == second.document_id
    assert first.source_record_hash == second.source_record_hash


def test_real_github_issue_raw_record_parses() -> None:
    project_root = Path(__file__).resolve().parents[3]
    raw_path = project_root / "data" / "raw" / "github_issues" / "kubernetes_kubernetes-144904.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8"))

    document = parse_github_issue_record(raw)

    assert document.repository == "kubernetes/kubernetes"
    assert document.issue_number == 144904
    assert document.source_metadata["confirmed_incident"] is False
