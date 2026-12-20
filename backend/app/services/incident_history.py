"""Build filtered incident history responses from existing persistence records."""

from pydantic import ValidationError

from app.schemas.incident import IncidentSubmissionResponse
from app.schemas.incident_history import (
    IncidentHistoryDetails,
    IncidentHistoryResponse,
    InvestigationFailureSummary,
    InvestigationHistoryEntry,
    InvestigationReportSummary,
)
from app.schemas.investigation import InvestigationRunRecord
from app.schemas.investigation_report import InvestigationReport

_EXECUTION_STATUSES = {"in_progress", "completed", "insufficient_evidence", "failed"}
_SAFE_FAILED_STAGES = {
    "context_analysis",
    "retrieval",
    "reranking",
    "evidence_grading",
    "query_rewrite",
    "fallback_retrieval",
    "evidence_correlation",
    "investigation_generation",
    "evidence_verification",
    "workflow_execution",
    "persistence",
    "citation_validation",
    "prompt_construction",
}


def _report_summary(run: InvestigationRunRecord) -> InvestigationReportSummary | None:
    metadata = run.workflow_metadata
    raw_report = metadata.get("investigation_report") if isinstance(metadata, dict) else None
    if not isinstance(raw_report, dict):
        return None
    try:
        report = InvestigationReport.model_validate(raw_report)
    except (ValidationError, ValueError):
        return None
    citations = (
        report.citation_validation.valid_citations if report.citation_validation else []
    )
    return InvestigationReportSummary(
        status=report.status,
        original_incident_query=report.original_incident_query,
        incident_summary=report.incident_summary,
        observed_facts=report.observed_facts,
        root_cause_hypotheses=report.root_cause_hypotheses,
        conflicting_evidence_ids=report.conflicting_evidence_ids,
        uncertainty=report.uncertainty,
        diagnostic_steps=report.diagnostic_steps,
        evidence_gaps=report.evidence_gaps,
        limitations=report.limitations,
        citations=citations,
    )


def _execution_status(run: InvestigationRunRecord) -> str:
    metadata_status = (
        run.workflow_metadata.get("workflow_status")
        if isinstance(run.workflow_metadata, dict)
        else None
    )
    if isinstance(metadata_status, str) and metadata_status in _EXECUTION_STATUSES:
        return metadata_status
    return run.status


def _history_entry(run: InvestigationRunRecord) -> InvestigationHistoryEntry:
    execution_status = _execution_status(run)
    completed_at = run.updated_at if execution_status != "in_progress" else None
    duration_ms = run.latency.total_pipeline_latency_ms
    if duration_ms is None and completed_at is not None:
        duration_ms = max(0.0, (completed_at - run.created_at).total_seconds() * 1000)

    failure = None
    if execution_status == "failed":
        failure = InvestigationFailureSummary(
            failed_stage=run.failed_stage if run.failed_stage in _SAFE_FAILED_STAGES else None,
            error_category=run.error_category,
            message="Investigation failed.",
        )
    return InvestigationHistoryEntry(
        run_id=run.run_id,
        execution_status=execution_status,  # type: ignore[arg-type]
        started_at=run.created_at,
        completed_at=completed_at,
        duration_ms=duration_ms,
        report=_report_summary(run),
        failure=failure,
    )


def build_incident_history_response(
    incident: IncidentSubmissionResponse,
    runs: list[InvestigationRunRecord],
) -> IncidentHistoryResponse:
    """Convert records to a strict public projection, excluding graph metadata."""

    details = IncidentHistoryDetails(
        incident_id=incident.incident_id,
        title=incident.title,
        description=incident.description,
        affected_service=incident.affected_service,
        environment=incident.environment,
        severity=incident.severity,
        additional_context=incident.additional_context,
        created_at=incident.created_at,
        status=incident.status,
    )
    ordered_runs = sorted(runs, key=lambda item: (item.created_at, item.run_id))
    return IncidentHistoryResponse(
        incident=details,
        investigation_history=[_history_entry(run) for run in ordered_runs],
    )
