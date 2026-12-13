"""Tests for the IncidentIQ synthetic incident dataset."""

import json
import shutil
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_synthetic_dataset import (  # noqa: E402
    DatasetValidationError,
    validate_synthetic_dataset,
)

DATA_ROOT = PROJECT_ROOT / "data" / "synthetic" / "scenarios"


def copy_dataset(tmp_path: Path) -> Path:
    """Create an isolated copy of the synthetic dataset."""

    copied_root = tmp_path / "scenarios"
    shutil.copytree(DATA_ROOT, copied_root)
    return copied_root


def test_valid_synthetic_dataset() -> None:
    messages = validate_synthetic_dataset(DATA_ROOT)

    assert len(messages) == 7
    assert "Validated 31 globally unique evidence documents" in messages


def test_missing_scenario_directory(tmp_path: Path) -> None:
    copied_root = copy_dataset(tmp_path)
    shutil.rmtree(copied_root / "INC-006")

    with pytest.raises(DatasetValidationError, match="Missing scenario directory"):
        validate_synthetic_dataset(copied_root)


def test_missing_document_field(tmp_path: Path) -> None:
    copied_root = copy_dataset(tmp_path)
    document_path = copied_root / "INC-001" / "documents" / "incident_report.json"
    document = json.loads(document_path.read_text(encoding="utf-8"))
    document.pop("updated_at")
    document_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="missing fields"):
        validate_synthetic_dataset(copied_root)


def test_duplicate_document_ids(tmp_path: Path) -> None:
    copied_root = copy_dataset(tmp_path)
    first = copied_root / "INC-001" / "documents" / "incident_report.json"
    second = copied_root / "INC-002" / "documents" / "incident_report.json"

    first_document = json.loads(first.read_text(encoding="utf-8"))
    second_document = json.loads(second.read_text(encoding="utf-8"))
    second_document["document_id"] = first_document["document_id"]
    second.write_text(json.dumps(second_document), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="Duplicate document_id"):
        validate_synthetic_dataset(copied_root)


@pytest.mark.parametrize(
    ("timestamp_field", "timestamp_value"),
    [
        ("created_at", "2026-01-01"),
        ("updated_at", "not-a-timestamp"),
    ],
)
def test_invalid_document_timestamp(
    tmp_path: Path,
    timestamp_field: str,
    timestamp_value: str,
) -> None:
    copied_root = copy_dataset(tmp_path)
    document_path = copied_root / "INC-001" / "documents" / "incident_report.json"
    document = json.loads(document_path.read_text(encoding="utf-8"))
    document[timestamp_field] = timestamp_value
    document_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="timestamp"):
        validate_synthetic_dataset(copied_root)


def test_unknown_ground_truth_document_reference(tmp_path: Path) -> None:
    copied_root = copy_dataset(tmp_path)
    ground_truth_path = copied_root / "INC-001" / "ground_truth.json"
    ground_truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    ground_truth["expected_relevant_documents"].append("SYN-MISSING-999")
    ground_truth_path.write_text(json.dumps(ground_truth), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="unknown document references"):
        validate_synthetic_dataset(copied_root)


def test_ground_truth_not_in_documents_directory(tmp_path: Path) -> None:
    copied_root = copy_dataset(tmp_path)
    scenario_dir = copied_root / "INC-001"
    ground_truth = scenario_dir / "ground_truth.json"
    shutil.copy(ground_truth, scenario_dir / "documents" / "ground_truth.json")

    with pytest.raises(DatasetValidationError, match="must not be stored"):
        validate_synthetic_dataset(copied_root)
