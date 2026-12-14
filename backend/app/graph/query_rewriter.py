"""Deterministic query refinement driven by incident context and grading feedback."""

from app.graph.retriever import build_context_enriched_query
from app.graph.routing import MAX_CORRECTION_COUNT
from app.graph.state import IncidentWorkflowState
from app.schemas.context_analysis import IncidentContextAnalysis
from app.schemas.evidence_grading import EvidenceGradingResult
from app.schemas.prompt import IncidentContext


def _failed_update(message: str) -> IncidentWorkflowState:
    """Return sanitized failure metadata without changing query/history state."""

    return IncidentWorkflowState(
        query_rewrite_status="failed",
        workflow_status="failed",
        failed_stage="query_rewrite",
        error_category="unknown_error",
        error_message=message,
    )


def _incident_version(state: IncidentWorkflowState) -> str | None:
    supplied = state.get("incident_context")
    analyzed = state.get("context_analysis")
    if supplied is not None and not isinstance(supplied, IncidentContext):
        raise ValueError("incident_context has an invalid type")
    if analyzed is not None and not isinstance(analyzed, IncidentContextAnalysis):
        raise ValueError("context_analysis has an invalid type")
    version = supplied.application_version if supplied else None
    if version and version.strip():
        return version.strip()
    if analyzed and analyzed.version and analyzed.version.strip():
        return analyzed.version.strip()
    return None


def _feedback_focus(
    grading: EvidenceGradingResult,
    *,
    incident_version: str | None,
) -> list[str]:
    """Create conservative search focuses from typed grading signals only."""

    focuses: list[str] = []
    if any(grade.service_component_match.classification == "mismatch" for grade in grading.grades):
        focuses.append("prefer evidence matching the incident service and component")
    if grading.outdated_evidence_ids and incident_version:
        focuses.append(f"include evidence relevant to incident version {incident_version}")
    if grading.conflicting_evidence_ids:
        focuses.append("find evidence that resolves the conflicting findings")
    if any(grade.relevance.classification in {"weak", "unknown"} for grade in grading.grades):
        focuses.append("prioritize evidence matching the reported symptoms")
    if not focuses:
        focuses.append("search for evidence directly matching the reported incident")
    return focuses


def rewrite_query_for_state(state: IncidentWorkflowState) -> IncidentWorkflowState:
    """Return a partial state update initiating one bounded rewrite attempt.

    The original query is retained as the anchor. Only caller-provided or
    explicitly extracted context and structured grading signals are used; no
    incident facts are inferred. A rewrite that adds no useful information is
    a no-op and does not consume a correction attempt.
    """

    original_query = state.get("original_incident_query")
    if not isinstance(original_query, str) or not original_query.strip():
        return _failed_update("Original incident query is unavailable; query rewrite was skipped.")

    grading = state.get("evidence_grading")
    if (
        not isinstance(grading, EvidenceGradingResult)
        or state.get("grading_status") not in {"succeeded", "empty"}
        or grading.overall_classification not in {"ambiguous", "insufficient"}
    ):
        return _failed_update(
            "Usable evidence grading feedback is unavailable; query rewrite was skipped."
        )

    correction_count = state.get("correction_count")
    if (
        isinstance(correction_count, bool)
        or not isinstance(correction_count, int)
        or correction_count < 0
    ):
        return _failed_update("Correction count is invalid; query rewrite was skipped.")
    if correction_count >= MAX_CORRECTION_COUNT:
        return IncidentWorkflowState(query_rewrite_status="skipped")

    try:
        context_query = build_context_enriched_query(state, use_rewritten_query=False)
        focuses = _feedback_focus(grading, incident_version=_incident_version(state))
    except (TypeError, ValueError):
        return _failed_update("Incident context is invalid; query rewrite was skipped.")

    additions: list[str] = []
    if context_query != original_query:
        additions.append(context_query[len(original_query) :].strip())
    if focuses:
        additions.append("Evidence search focus: " + "; ".join(focuses))
    if not additions:
        return IncidentWorkflowState(query_rewrite_status="skipped")

    rewritten_query = original_query.rstrip() + "\n\n" + "\n".join(additions)
    if rewritten_query.strip() == original_query.strip():
        return IncidentWorkflowState(query_rewrite_status="skipped")

    history = state.get("query_rewrite_history", [])
    if isinstance(history, (str, bytes)) or not isinstance(history, list):
        return _failed_update("Query rewrite history is invalid; query rewrite was skipped.")
    if rewritten_query in history:
        return IncidentWorkflowState(query_rewrite_status="skipped")

    return IncidentWorkflowState(
        query_rewrite_status="initiated",
        current_rewritten_query=rewritten_query,
        current_retrieval_query=rewritten_query,
        query_rewrite_history=[rewritten_query],
        correction_count=correction_count + 1,
    )
