"""Validate IncidentIQ synthetic incident datasets."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "synthetic" / "scenarios"
SCENARIO_IDS = tuple(f"INC-{number:03d}" for number in range(1, 7))

SCENARIO_FIELDS = {
    "scenario_id",
    "title",
    "description",
    "service",
    "component",
    "environment",
    "severity",
    "incident_time",
    "symptoms",
    "expected_investigation_challenges",
}

DOCUMENT_FIELDS = {
    "document_id",
    "scenario_id",
    "document_type",
    "title",
    "service",
    "component",
    "environment",
    "version",
    "created_at",
    "updated_at",
    "source_type",
    "content",
}

GROUND_TRUTH_FIELDS = {
    "scenario_id",
    "actual_root_cause",
    "expected_relevant_documents",
    "misleading_documents",
    "known_contradictions",
    "expected_findings",
    "expected_diagnostic_steps",
    "should_abstain",
    "explanation",
}


class DatasetValidationError(ValueError):
    """Raised when synthetic dataset validation fails."""


def load_json(path: Path) -> dict[str, object]:
    """Load a JSON object from disk."""

    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"Malformed JSON at {path}: {exc}") from exc
    except OSError as exc:
        raise DatasetValidationError(f"Could not read {path}: {exc}") from exc

    if not isinstance(value, dict):
        raise DatasetValidationError(f"Expected a JSON object at {path}")
    return value


def validate_iso8601(value: object, field_name: str, path: Path) -> None:
    """Require an ISO 8601 timestamp with timezone information."""

    if not isinstance(value, str):
        raise DatasetValidationError(f"{path}: {field_name} must be a timestamp string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DatasetValidationError(f"{path}: invalid {field_name} timestamp") from exc
    if parsed.tzinfo is None:
        raise DatasetValidationError(
            f"{path}: {field_name} timestamp must include timezone information"
        )


def validate_synthetic_dataset(data_root: Path) -> list[str]:
    """Validate all six synthetic scenarios and return validation messages."""

    if not data_root.exists():
        raise DatasetValidationError(f"Dataset directory does not exist: {data_root}")

    document_ids: set[str] = set()
    document_paths: dict[str, Path] = {}
    messages: list[str] = []

    for scenario_id in SCENARIO_IDS:
        scenario_dir = data_root / scenario_id
        if not scenario_dir.is_dir():
            raise DatasetValidationError(f"Missing scenario directory: {scenario_dir}")

        scenario_path = scenario_dir / "scenario.json"
        ground_truth_path = scenario_dir / "ground_truth.json"
        documents_dir = scenario_dir / "documents"

        if not scenario_path.is_file():
            raise DatasetValidationError(f"Missing scenario.json: {scenario_path}")
        if not ground_truth_path.is_file():
            raise DatasetValidationError(f"Missing ground_truth.json: {ground_truth_path}")
        if not documents_dir.is_dir():
            raise DatasetValidationError(f"Missing documents directory: {documents_dir}")

        ground_truth_in_documents = documents_dir / "ground_truth.json"
        if ground_truth_in_documents.exists():
            raise DatasetValidationError(
                f"Ground truth must not be stored in evidence directory: "
                f"{ground_truth_in_documents}"
            )

        scenario = load_json(scenario_path)
        missing = SCENARIO_FIELDS - scenario.keys()
        if missing:
            raise DatasetValidationError(
                f"{scenario_path}: missing fields: {', '.join(sorted(missing))}"
            )
        if scenario["scenario_id"] != scenario_id:
            raise DatasetValidationError(f"{scenario_path}: scenario_id must be {scenario_id}")
        validate_iso8601(scenario["incident_time"], "incident_time", scenario_path)

        document_files = sorted(documents_dir.glob("*.json"))
        if not 4 <= len(document_files) <= 6:
            raise DatasetValidationError(
                f"{scenario_id}: expected 4-6 evidence documents, found {len(document_files)}"
            )

        scenario_document_ids: set[str] = set()
        for document_path in document_files:
            document = load_json(document_path)
            missing = DOCUMENT_FIELDS - document.keys()
            if missing:
                raise DatasetValidationError(
                    f"{document_path}: missing fields: {', '.join(sorted(missing))}"
                )

            document_id = document["document_id"]
            if not isinstance(document_id, str) or not document_id:
                raise DatasetValidationError(f"{document_path}: invalid document_id")
            if document_id in document_ids:
                raise DatasetValidationError(f"Duplicate document_id: {document_id}")

            if document["scenario_id"] != scenario_id:
                raise DatasetValidationError(
                    f"{document_path}: document scenario_id must be {scenario_id}"
                )
            if document["source_type"] != "synthetic":
                raise DatasetValidationError(f"{document_path}: source_type must be synthetic")

            validate_iso8601(document["created_at"], "created_at", document_path)
            validate_iso8601(document["updated_at"], "updated_at", document_path)

            document_ids.add(document_id)
            document_paths[document_id] = document_path
            scenario_document_ids.add(document_id)

        ground_truth = load_json(ground_truth_path)
        missing = GROUND_TRUTH_FIELDS - ground_truth.keys()
        if missing:
            raise DatasetValidationError(
                f"{ground_truth_path}: missing fields: {', '.join(sorted(missing))}"
            )
        if ground_truth["scenario_id"] != scenario_id:
            raise DatasetValidationError(f"{ground_truth_path}: scenario_id must be {scenario_id}")

        for reference_field in (
            "expected_relevant_documents",
            "misleading_documents",
        ):
            references = ground_truth[reference_field]
            if not isinstance(references, list):
                raise DatasetValidationError(
                    f"{ground_truth_path}: {reference_field} must be a list"
                )
            unknown = [
                document_id
                for document_id in references
                if document_id not in scenario_document_ids
            ]
            if unknown:
                raise DatasetValidationError(
                    f"{ground_truth_path}: unknown document references: {', '.join(unknown)}"
                )

        challenge = " ".join(
            str(value).lower() for value in scenario["expected_investigation_challenges"]
        )
        challenge_checks = {
            "INC-001": ("deployment", "stale", "historical"),
            "INC-002": ("timestamp", "version", "connection"),
            "INC-003": ("environment", "outdated", "configuration"),
            "INC-004": ("incomplete", "scrape", "assumption"),
            "INC-005": ("promql", "wrong service", "dashboard"),
            "INC-006": ("wrong service", "service identity", "dependency"),
        }
        if not all(term in challenge for term in challenge_checks[scenario_id]):
            raise DatasetValidationError(
                f"{scenario_id}: missing intended investigation challenge metadata"
            )

        messages.append(f"{scenario_id}: {len(document_files)} evidence documents validated")

    messages.append(f"Validated {len(document_ids)} globally unique evidence documents")
    return messages


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse validator command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Validate IncidentIQ synthetic incident scenarios."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Synthetic scenario root directory.",
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    """Run synthetic dataset validation."""

    args = parse_args(argv)
    try:
        messages = validate_synthetic_dataset(args.data_root)
    except DatasetValidationError as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1

    for message in messages:
        print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
