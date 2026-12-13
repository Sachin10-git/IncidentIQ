"""Parser for IncidentIQ synthetic scenario evidence."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from app.schemas.document import NormalizedDocument

from .common import (
    ParserValidationError,
    canonical_sha256,
    parse_timezone_datetime,
    require_dict,
    require_non_empty_string,
)


def serialize_nested_content(value: object, indent: int = 0) -> str:
    """Serialize nested synthetic content deterministically without data loss."""

    prefix = " " * indent
    if isinstance(value, dict):
        lines: list[str] = []
        for key in sorted(value, key=str):
            child = value[key]
            if isinstance(child, (dict, list)):
                lines.append(f"{prefix}{key}:")
                lines.append(serialize_nested_content(child, indent + 2))
            else:
                lines.append(f"{prefix}{key}: {json.dumps(child, ensure_ascii=False)}")
        return "\n".join(lines)
    if isinstance(value, list):
        lines = []
        for index, child in enumerate(value):
            if isinstance(child, (dict, list)):
                lines.append(f"{prefix}- item {index + 1}:")
                lines.append(serialize_nested_content(child, indent + 2))
            else:
                lines.append(f"{prefix}- {json.dumps(child, ensure_ascii=False)}")
        return "\n".join(lines)
    return f"{prefix}{json.dumps(value, ensure_ascii=False)}"


def parse_synthetic_evidence_record(
    evidence_record: dict[str, Any],
    scenario_record: dict[str, Any] | None = None,
    raw_file_reference: str | Path | None = None,
) -> NormalizedDocument:
    """Convert one synthetic evidence JSON object into a normalized document."""

    if not isinstance(evidence_record, dict):
        raise ParserValidationError("Synthetic evidence input must be a JSON object.")

    document_id = require_non_empty_string(
        evidence_record.get("document_id"),
        "document_id",
    )
    evidence_scenario_id = require_non_empty_string(
        evidence_record.get("scenario_id"),
        "scenario_id",
    )

    if scenario_record is not None:
        scenario = require_dict(scenario_record, "scenario")
        scenario_id = scenario.get("scenario_id")
        if not isinstance(scenario_id, str) or not scenario_id.strip():
            raise ParserValidationError("scenario.scenario_id must be a non-empty string.")
        if scenario_id != evidence_scenario_id:
            raise ParserValidationError(
                "Evidence scenario_id does not match the scenario.json scenario_id."
            )

    title = require_non_empty_string(evidence_record.get("title"), "title")
    document_type = require_non_empty_string(
        evidence_record.get("document_type"),
        "document_type",
    )

    if evidence_record.get("source_type") != "synthetic":
        raise ParserValidationError("source_type must be synthetic.")

    content = require_dict(evidence_record.get("content"), "content")
    serialized_content = serialize_nested_content(content).strip()
    if not serialized_content:
        raise ParserValidationError("Synthetic evidence content must not be empty.")

    text = f"{title}\n\n{serialized_content}"

    service = evidence_record.get("service")
    component = evidence_record.get("component")
    environment = evidence_record.get("environment")
    version = evidence_record.get("version")

    for field_name, value in (
        ("service", service),
        ("component", component),
        ("environment", environment),
        ("version", version),
    ):
        if value is not None and not isinstance(value, str):
            raise ParserValidationError(f"{field_name} must be a string or null.")

    scenario_title = None
    if scenario_record is not None:
        scenario_title_value = scenario_record.get("title")
        if isinstance(scenario_title_value, str) and scenario_title_value.strip():
            scenario_title = scenario_title_value.strip()

    raw_reference = str(raw_file_reference) if raw_file_reference is not None else None

    return NormalizedDocument(
        document_id=document_id,
        schema_version="1.0",
        source_type="synthetic",
        source_name="IncidentIQ Synthetic",
        source_record_id=document_id,
        source_url=None,
        api_url=None,
        collected_at=None,
        title=title,
        summary=None,
        text=text,
        service=service.strip() if isinstance(service, str) and service.strip() else None,
        component=component.strip() if isinstance(component, str) and component.strip() else None,
        environment=environment.strip()
        if isinstance(environment, str) and environment.strip()
        else None,
        version=version.strip() if isinstance(version, str) and version.strip() else None,
        created_at=parse_timezone_datetime(
            evidence_record.get("created_at"),
            "created_at",
        ),
        updated_at=parse_timezone_datetime(
            evidence_record.get("updated_at"),
            "updated_at",
        ),
        incident_start=None,
        incident_end=None,
        document_type=document_type,
        labels=[],
        categories=[],
        keywords=[],
        repository=None,
        issue_number=None,
        issue_state=None,
        scenario_id=evidence_scenario_id,
        is_synthetic=True,
        source_record_hash=canonical_sha256(evidence_record),
        archive_url=None,
        source_metadata={
            "raw_file_reference": raw_reference,
            "scenario_title": scenario_title,
        },
    )


def parse_synthetic_scenario(
    scenario_record: dict[str, Any],
    evidence_records: Iterable[dict[str, Any] | tuple[str | Path, dict[str, Any]]],
) -> list[NormalizedDocument]:
    """Parse scenario evidence records without parsing ground truth."""

    if not isinstance(scenario_record, dict):
        raise ParserValidationError("Scenario input must be a JSON object.")

    scenario_id = require_non_empty_string(
        scenario_record.get("scenario_id"),
        "scenario.scenario_id",
    )

    parsed_documents: list[NormalizedDocument] = []
    seen_document_ids: set[str] = set()

    for evidence in evidence_records:
        raw_file_reference: str | Path | None = None
        evidence_record: dict[str, Any]
        if isinstance(evidence, tuple) and len(evidence) == 2:
            raw_file_reference, evidence_record = evidence
        else:
            evidence_record = evidence

        parsed = parse_synthetic_evidence_record(
            evidence_record,
            scenario_record=scenario_record,
            raw_file_reference=raw_file_reference,
        )
        if parsed.document_id in seen_document_ids:
            raise ParserValidationError(f"Duplicate synthetic document_id: {parsed.document_id}")
        seen_document_ids.add(parsed.document_id)
        parsed_documents.append(parsed)

    if not parsed_documents:
        raise ParserValidationError(
            f"Scenario {scenario_id} must contain at least one evidence document."
        )
    return parsed_documents


def parse_synthetic_scenario_directory(
    scenario_dir: str | Path,
) -> list[NormalizedDocument]:
    """Parse one scenario directory, excluding ground_truth.json."""

    directory = Path(scenario_dir)
    scenario_path = directory / "scenario.json"
    documents_dir = directory / "documents"

    if not scenario_path.is_file():
        raise ParserValidationError(f"Missing scenario.json: {scenario_path}")
    if not documents_dir.is_dir():
        raise ParserValidationError(f"Missing documents directory: {documents_dir}")

    try:
        scenario_record = json.loads(scenario_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ParserValidationError(f"Malformed scenario JSON: {scenario_path}") from exc
    except OSError as exc:
        raise ParserValidationError(f"Could not read scenario JSON: {scenario_path}") from exc
    if not isinstance(scenario_record, dict):
        raise ParserValidationError("scenario.json must contain a JSON object.")

    evidence_records: list[tuple[Path, dict[str, Any]]] = []
    for document_path in sorted(documents_dir.glob("*.json")):
        if document_path.name == "ground_truth.json":
            continue
        try:
            evidence_record = json.loads(document_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ParserValidationError(f"Malformed evidence JSON: {document_path}") from exc
        except OSError as exc:
            raise ParserValidationError(f"Could not read evidence JSON: {document_path}") from exc
        if not isinstance(evidence_record, dict):
            raise ParserValidationError(f"Evidence JSON must contain an object: {document_path}")
        evidence_records.append((document_path, evidence_record))

    return parse_synthetic_scenario(scenario_record, evidence_records)
