"""Build filtered incident history responses from existing persistence records."""

from urllib.parse import urlsplit

from pydantic import ValidationError

from app.schemas.incident import IncidentSubmissionResponse
from app.schemas.incident_history import (
    IncidentHistoryDetails,
    IncidentHistoryResponse,
    InvestigationFailureSummary,
    InvestigationHistoryEntry,
    InvestigationReportSummary,
    WorkspaceCorrelationSummary,
    WorkspaceEvidenceRecord,
    WorkspaceEvidenceVerification,
    WorkspaceGradingAttempt,
    WorkspaceRetrievalAttempt,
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


def _safe_source_url(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = urlsplit(value.strip())
    except ValueError:
        return None
    return value.strip() if parsed.scheme in {"http", "https"} and parsed.netloc else None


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
        citations=[
            citation.model_copy(update={"source_url": _safe_source_url(citation.source_url)})
            for citation in citations
        ],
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
    metadata = run.workflow_metadata if isinstance(run.workflow_metadata, dict) else {}
    stored_evidence = metadata.get("selected_evidence")
    evidence_ids = {
        item.chunk_id: item.evidence_id
        for item in run.retrieved_evidence
        if item.chunk_id
    }
    retrieved_evidence = _workspace_evidence_list(stored_evidence, evidence_ids)
    retrieval_history = _retrieval_history(metadata.get("retrieval_history"))
    grading_history = _grading_history(metadata.get("grading_history"))
    correlation = _correlation_summary(metadata.get("evidence_correlation"))
    verification = _verification_summary(metadata.get("evidence_verification"))

    return InvestigationHistoryEntry(
        run_id=run.run_id,
        execution_status=execution_status,  # type: ignore[arg-type]
        started_at=run.created_at,
        completed_at=completed_at,
        duration_ms=duration_ms,
        original_incident_query=run.original_incident_query,
        correction_count=_non_negative_int(metadata.get("correction_count"), 0),
        retrieved_evidence=retrieved_evidence,
        retrieval_history=retrieval_history,
        grading_history=grading_history,
        correlation=correlation,
        verification=verification,
        report=_report_summary(run),
        failure=failure,
    )


def _non_negative_int(value: object, default: int = 0) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return default


def _workspace_evidence_list(
    value: object,
    evidence_ids: dict[str, str],
) -> list[WorkspaceEvidenceRecord]:
    if not isinstance(value, list):
        return []
    projected: list[WorkspaceEvidenceRecord] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        raw: dict[str, object] = {
            "point_id": item.get("point_id"),
            "chunk_id": item.get("chunk_id"),
            "document_id": item.get("document_id"),
            "qdrant_rank": item.get("rank"),
            "qdrant_score": item.get("score"),
            "reranked_position": item.get("reranked_rank"),
            "reranker_score": item.get("reranker_score"),
            "text": item.get("text"),
            "source_type": item.get("source_type"),
            "source_name": item.get("source_name"),
            "source_url": _safe_source_url(item.get("source_url")),
            "service": item.get("service"),
            "component": item.get("component"),
            "environment": item.get("environment"),
            "version": item.get("version"),
            "document_type": item.get("document_type"),
            "scenario_id": item.get("scenario_id"),
        }
        chunk_id = raw["chunk_id"]
        raw["evidence_id"] = evidence_ids.get(chunk_id) if isinstance(chunk_id, str) else None
        try:
            projected.append(WorkspaceEvidenceRecord.model_validate(raw))
        except ValidationError:
            continue
    return projected


def _retrieval_history(value: object) -> list[WorkspaceRetrievalAttempt]:
    if not isinstance(value, list):
        return []
    projected: list[WorkspaceRetrievalAttempt] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        evidence = _workspace_evidence_list(item.get("evidence"), {})
        try:
            projected.append(
                WorkspaceRetrievalAttempt.model_validate(
                    {
                        "attempt": item.get("attempt"),
                        "query": item.get("query"),
                        "used_fallback": item.get("used_fallback"),
                        "status": item.get("status"),
                        "evidence": evidence,
                        "service_pass_ran": item.get("service_pass_ran"),
                        "service_pass_candidate_count": item.get("service_pass_candidate_count"),
                        "component_pass_ran": item.get("component_pass_ran"),
                        "component_pass_candidate_count": item.get(
                            "component_pass_candidate_count"
                        ),
                        "global_fallback_pass_ran": item.get("global_fallback_pass_ran"),
                        "global_fallback_candidate_count": item.get(
                            "global_fallback_candidate_count"
                        ),
                        "unique_merged_candidate_count": item.get(
                            "unique_merged_candidate_count"
                        ),
                    }
                )
            )
        except ValidationError:
            continue
    return projected


def _grading_history(value: object) -> list[WorkspaceGradingAttempt]:
    if not isinstance(value, list):
        return []
    projected: list[WorkspaceGradingAttempt] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        grades = item.get("grades")
        safe_grades = []
        if isinstance(grades, list):
            for grade in grades:
                if not isinstance(grade, dict):
                    continue
                safe_grades.append(
                    {
                        "evidence_id": grade.get("evidence_id"),
                        "overall_classification": grade.get("overall_classification"),
                        "relevance": grade.get("relevance"),
                        "freshness": grade.get("freshness"),
                        "service_component_match": grade.get("service_component_match"),
                        "quality": grade.get("quality"),
                        "conflicting_evidence_ids": grade.get("conflicting_evidence_ids", []),
                        "reasons": grade.get("reasons", []),
                    }
                )
        try:
            projected.append(
                WorkspaceGradingAttempt.model_validate(
                    {
                        "attempt": item.get("attempt"),
                        "overall_classification": item.get("overall_classification"),
                        "conflicting_evidence_ids": item.get("conflicting_evidence_ids", []),
                        "outdated_evidence_ids": item.get("outdated_evidence_ids", []),
                        "status": item.get("status"),
                        "grades": safe_grades,
                    }
                )
            )
        except ValidationError:
            continue
    return projected


def _correlation_summary(value: object) -> WorkspaceCorrelationSummary | None:
    if not isinstance(value, dict):
        return None
    def ids_for(key: str) -> list[str]:
        entries = value.get(key)
        if not isinstance(entries, list):
            return []
        return [
            item["evidence_id"]
            for item in entries
            if isinstance(item, dict) and isinstance(item.get("evidence_id"), str)
        ]
    correlations = value.get("correlations")
    gaps = value.get("investigation_gaps")
    safe_correlations = [
        {
            "kind": item.get("kind"),
            "value": item.get("value"),
            "evidence_ids": item.get("evidence_ids", []),
            "explanation": item.get("explanation"),
        }
        for item in correlations
        if isinstance(item, dict)
    ] if isinstance(correlations, list) else []
    try:
        return WorkspaceCorrelationSummary.model_validate(
            {
                "correlations": safe_correlations,
                "supporting_evidence_ids": ids_for("supporting_evidence"),
                "conflicting_evidence_ids": ids_for("conflicting_evidence"),
                "outdated_evidence_ids": ids_for("outdated_evidence"),
                "investigation_gaps": gaps if isinstance(gaps, list) else [],
            }
        )
    except ValidationError:
        return None


def _verification_reference(value: object) -> dict[str, object] | None:
    if not isinstance(value, dict):
        return None
    return {
        "evidence_id": value.get("evidence_id"),
        "prompt_reference": value.get("prompt_reference"),
        "document_id": value.get("document_id"),
        "chunk_id": value.get("chunk_id"),
        "source_type": value.get("source_type"),
        "source_name": value.get("source_name"),
        "source_url": _safe_source_url(value.get("source_url")),
    }


def _verification_summary(value: object) -> WorkspaceEvidenceVerification | None:
    if not isinstance(value, dict) or not isinstance(value.get("summary"), dict):
        return None
    claims = value.get("claims") if isinstance(value.get("claims"), list) else []
    projected_claims: list[dict[str, object]] = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        projected = dict(claim)
        for key in ("supporting_evidence", "contradicting_evidence"):
            references = claim.get(key)
            projected[key] = [
                reference
                for item in references if (reference := _verification_reference(item)) is not None
            ] if isinstance(references, list) else []
        projected_claims.append(projected)
    issues = value.get("citation_issues")
    try:
        return WorkspaceEvidenceVerification.model_validate(
            {
                "claims": projected_claims,
                "unsupported_hypothesis_ids": value.get("unsupported_hypothesis_ids", []),
                "citation_issues": issues if isinstance(issues, list) else [],
                "summary": value["summary"],
            }
        )
    except ValidationError:
        return None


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
