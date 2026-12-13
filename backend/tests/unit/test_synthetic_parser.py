"""Unit tests for synthetic scenario parsing."""

import copy
import json
from pathlib import Path

import pytest
from app.ingestion.parsers.common import ParserValidationError
from app.ingestion.parsers.synthetic_parser import (
    parse_synthetic_evidence_record,
    parse_synthetic_scenario,
    parse_synthetic_scenario_directory,
)


def scenario_record() -> dict[str, object]:
    return {
        "scenario_id": "INC-001",
        "title": "Test payment incident",
        "description": "Synthetic payment incident.",
    }


def evidence_record() -> dict[str, object]:
    return {
        "document_id": "SYN-INC001-TEST-001",
        "scenario_id": "INC-001",
        "document_type": "application_logs",
        "title": "Payment test logs",
        "service": "billing-payment-api",
        "component": "response serializer",
        "environment": "production",
        "version": "3.14.2",
        "created_at": "2026-02-18T09:12:15Z",
        "updated_at": "2026-02-18T09:28:00Z",
        "source_type": "synthetic",
        "content": {
            "nested": {
                "exception": "SerializationException",
                "values": ["one", "two"],
            },
            "count": 3,
        },
    }


def test_synthetic_evidence_is_parsed_with_nested_content() -> None:
    raw = evidence_record()

    document = parse_synthetic_evidence_record(
        raw,
        scenario_record=scenario_record(),
        raw_file_reference="/data/synthetic/INC-001/documents/test.json",
    )

    assert document.document_id == "SYN-INC001-TEST-001"
    assert document.scenario_id == "INC-001"
    assert document.service == "billing-payment-api"
    assert document.component == "response serializer"
    assert document.environment == "production"
    assert document.version == "3.14.2"
    assert "SerializationException" in document.text
    assert "count: 3" in document.text
    assert document.source_metadata["raw_file_reference"].endswith("test.json")


def test_multiple_synthetic_documents_are_parsed() -> None:
    first = evidence_record()
    second = evidence_record()
    second["document_id"] = "SYN-INC001-TEST-002"
    second["document_type"] = "deployment_record"

    documents = parse_synthetic_scenario(
        scenario_record(),
        [
            ("one.json", first),
            ("two.json", second),
        ],
    )

    assert len(documents) == 2
    assert {document.document_id for document in documents} == {
        "SYN-INC001-TEST-001",
        "SYN-INC001-TEST-002",
    }


def test_ground_truth_directory_is_never_parsed(tmp_path) -> None:
    scenario_dir = tmp_path / "INC-001"
    documents_dir = scenario_dir / "documents"
    documents_dir.mkdir(parents=True)
    (scenario_dir / "scenario.json").write_text(
        json.dumps(scenario_record()),
        encoding="utf-8",
    )
    (documents_dir / "test.json").write_text(
        json.dumps(evidence_record()),
        encoding="utf-8",
    )
    (scenario_dir / "ground_truth.json").write_text(
        json.dumps({"actual_root_cause": "not evidence"}),
        encoding="utf-8",
    )
    (documents_dir / "ground_truth.json").write_text(
        json.dumps({"actual_root_cause": "not evidence"}),
        encoding="utf-8",
    )

    documents = parse_synthetic_scenario_directory(scenario_dir)

    assert len(documents) == 1
    assert all(document.document_id != "ground_truth" for document in documents)


def test_synthetic_wrong_scenario_is_rejected() -> None:
    raw = evidence_record()
    raw["scenario_id"] = "INC-002"

    with pytest.raises(ParserValidationError, match="does not match"):
        parse_synthetic_evidence_record(
            raw,
            scenario_record=scenario_record(),
        )


def test_synthetic_duplicate_document_id_is_rejected() -> None:
    raw = evidence_record()

    with pytest.raises(ParserValidationError, match="Duplicate synthetic document_id"):
        parse_synthetic_scenario(
            scenario_record(),
            [
                ("one.json", raw),
                ("two.json", copy.deepcopy(raw)),
            ],
        )


def test_synthetic_input_is_not_mutated() -> None:
    raw = evidence_record()
    before = copy.deepcopy(raw)

    parse_synthetic_evidence_record(raw, scenario_record=scenario_record())

    assert raw == before


def test_synthetic_naive_timestamp_is_rejected() -> None:
    raw = evidence_record()
    raw["created_at"] = "2026-02-18T09:12:15"

    with pytest.raises(ParserValidationError, match="timezone"):
        parse_synthetic_evidence_record(
            raw,
            scenario_record=scenario_record(),
        )


def test_all_real_synthetic_scenarios_parse_without_ground_truth() -> None:
    project_root = Path(__file__).resolve().parents[3]
    scenarios_root = project_root / "data" / "synthetic" / "scenarios"
    total = 0

    for scenario_dir in sorted(scenarios_root.glob("INC-*")):
        documents = parse_synthetic_scenario_directory(scenario_dir)
        total += len(documents)
        assert all(document.scenario_id == scenario_dir.name for document in documents)

    assert total == 31
