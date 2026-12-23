"""Bounded, query-expanded retrieval over the existing Qdrant candidate service."""

from collections.abc import Callable, Sequence

from app.core.config import Settings, get_settings
from app.graph.retriever import (
    _accepted_retrieval_kwargs,
    build_context_enriched_query,
    retrieval_context_filters,
)
from app.graph.routing import MAX_CORRECTION_COUNT
from app.graph.state import IncidentWorkflowState, RetrievalAttempt
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.context_analysis import IncidentContextAnalysis
from app.schemas.evidence_grading import EvidenceGradingResult
from app.schemas.prompt import IncidentContext

CandidateRetriever = Callable[..., Sequence[RetrievalResult]]

_QUERY_EXPANSIONS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("http 500", "http 5xx", "5xx"), "server error; internal server error; HTTP 5xx"),
    (("connection pool",), "database connection exhaustion; connection limit"),
    (("crashloopbackoff",), "pod restart; container startup failure; Kubernetes pod events"),
    (("scrape",), "Prometheus scrape target; scrape failure; target down"),
    (("dashboard", "metrics"), "Prometheus metric; Grafana panel; metric query"),
)


def _feedback_terms(grading: EvidenceGradingResult) -> list[str]:
    """Translate typed weaknesses into search directions, not asserted facts."""

    terms: list[str] = []
    if any(grade.service_component_match.classification == "mismatch" for grade in grading.grades):
        terms.append("matching service or component evidence")
    if grading.outdated_evidence_ids:
        terms.append("current-version or time-relevant evidence")
    if grading.conflicting_evidence_ids:
        terms.append("conflicting incident evidence")
    if any(grade.relevance.classification in {"weak", "unknown"} for grade in grading.grades):
        terms.append("evidence matching the reported symptoms")
    if not terms:
        terms.append("evidence directly related to the incident symptoms")
    return terms


def build_fallback_query(state: IncidentWorkflowState) -> str:
    """Build deterministic search expansion from supplied query/context/feedback."""

    original = state.get("original_incident_query")
    grading = state.get("evidence_grading")
    if not isinstance(original, str) or not original.strip():
        raise ValueError("Original incident query is empty or unavailable.")
    if not isinstance(grading, EvidenceGradingResult):
        raise ValueError("Evidence grading feedback is unavailable.")
    if grading.overall_classification != "insufficient":
        raise ValueError("Fallback retrieval requires insufficient evidence grading.")

    supplied = state.get("incident_context")
    analyzed = state.get("context_analysis")
    if supplied is not None and not isinstance(supplied, IncidentContext):
        raise ValueError("Incident context has an invalid type.")
    if analyzed is not None and not isinstance(analyzed, IncidentContextAnalysis):
        raise ValueError("Context analysis has an invalid type.")

    rewritten = state.get("current_rewritten_query")
    if rewritten is not None and (not isinstance(rewritten, str) or not rewritten.strip()):
        raise ValueError("Latest rewritten query has an invalid value.")
    context_query = build_context_enriched_query(state, use_rewritten_query=False)

    source_text = " ".join(
        (
            original,
            rewritten or "",
            context_query,
            " ".join(state.get("incident_symptoms", [])),
            " ".join(analyzed.symptoms if analyzed else []),
        )
    ).casefold()
    expansions = [
        expansion
        for triggers, expansion in _QUERY_EXPANSIONS
        if any(trigger in source_text for trigger in triggers)
    ]

    sections = [f"Original incident query: {original.strip()}"]
    if rewritten and rewritten.strip() != original.strip():
        sections.append(f"Latest refined query: {rewritten.strip()}")
    if context_query != original:
        sections.append(context_query[len(original) :].strip())
    sections.append("Evidence search focus: " + "; ".join(_feedback_terms(grading)))
    if expansions:
        sections.append("Related search terminology: " + "; ".join(dict.fromkeys(expansions)))
    return "\n\n".join(sections)


def _evidence_key(item: RetrievalResult) -> tuple[str, str] | None:
    """Prefer stable chunk identity; fall back to document and point identity."""

    if item.chunk_id and item.chunk_id.strip():
        return ("chunk", item.chunk_id.strip())
    if item.document_id and item.document_id.strip() and item.point_id:
        return ("point", f"{item.document_id.strip()}:{item.point_id}")
    return None


def _previous_evidence(state: IncidentWorkflowState) -> list[RetrievalResult]:
    collected = list(state.get("retrieved_evidence_candidates", []))
    for attempt in state.get("retrieval_history", []):
        collected.extend(attempt.get("evidence", []))
    return collected


def retrieve_fallback_for_state(
    state: IncidentWorkflowState,
    *,
    settings: Settings | None = None,
    candidate_retriever: CandidateRetriever | None = None,
) -> IncidentWorkflowState:
    """Initiate one bounded fallback retrieval and return a partial state update."""

    grading = state.get("evidence_grading")
    if (
        not isinstance(grading, EvidenceGradingResult)
        or state.get("grading_status") not in {"succeeded", "empty"}
        or grading.overall_classification != "insufficient"
    ):
        return IncidentWorkflowState(
            fallback_retrieval_status="failed",
            workflow_status="failed",
            failed_stage="fallback_retrieval",
            error_category="retrieval_error",
            error_message=(
                "Insufficient-evidence grading is unavailable; fallback retrieval was skipped."
            ),
        )

    count = state.get("correction_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return IncidentWorkflowState(
            fallback_retrieval_status="failed",
            workflow_status="failed",
            failed_stage="fallback_retrieval",
            error_category="retrieval_error",
            error_message="Correction count is invalid; fallback retrieval was skipped.",
        )
    if count >= MAX_CORRECTION_COUNT:
        return IncidentWorkflowState()

    history = state.get("retrieval_history", [])
    if isinstance(history, (str, bytes)) or not isinstance(history, list):
        return IncidentWorkflowState(
            fallback_retrieval_status="failed",
            workflow_status="failed",
            failed_stage="fallback_retrieval",
            error_category="retrieval_error",
            error_message="Retrieval history is invalid; fallback retrieval was skipped.",
        )

    attempt_number = len(history) + 1
    try:
        query = build_fallback_query(state)
    except (TypeError, ValueError):
        return IncidentWorkflowState(
            fallback_retrieval_status="failed",
            workflow_status="failed",
            failed_stage="fallback_retrieval",
            error_category="retrieval_error",
            error_message="Fallback query could not be constructed from available incident state.",
        )
    if not query.strip():
        return IncidentWorkflowState(
            fallback_retrieval_status="failed",
            workflow_status="failed",
            failed_stage="fallback_retrieval",
            error_category="retrieval_error",
            error_message="Fallback query is empty; retrieval was skipped.",
        )

    active_settings = settings or get_settings()
    pass_counts: dict[str, bool | int | None] = {
        "service_pass_ran": False,
        "service_pass_candidate_count": 0,
        "component_pass_ran": False,
        "component_pass_candidate_count": 0,
        "global_fallback_pass_ran": False,
        "global_fallback_candidate_count": 0,
        "unique_merged_candidate_count": 0,
    }
    attempt_metadata: dict[str, bool | int | None] = {}
    records_counts = False
    try:
        if candidate_retriever is None:
            from app.retrieval.retrieval_service import retrieve_candidate_evidence

            retriever = retrieve_candidate_evidence
        else:
            retriever = candidate_retriever
        service, component = retrieval_context_filters(state)
        retrieval_kwargs = {
            "candidate_k": active_settings.RETRIEVAL_CANDIDATE_K,
            "settings": active_settings,
            "service": service,
            "component": component,
            "pass_counts": pass_counts,
        }
        accepted_kwargs, records_counts = _accepted_retrieval_kwargs(
            retriever,
            retrieval_kwargs,
        )
        retrieved = list(retriever(query, **accepted_kwargs))
        if records_counts:
            attempt_metadata.update(pass_counts)
        if any(not isinstance(item, RetrievalResult) for item in retrieved):
            raise TypeError("Candidate retrieval returned an invalid evidence item.")
    except Exception as exc:
        if records_counts:
            attempt_metadata.update(pass_counts)
        message = f"Fallback retrieval failed ({type(exc).__name__})."
        attempt: RetrievalAttempt = {
            "attempt": attempt_number,
            "query": query,
            "evidence": [],
            "used_fallback": True,
            "status": "failed",
            "error_message": message,
            **attempt_metadata,
        }
        return IncidentWorkflowState(
            current_retrieval_query=query,
            retrieval_history=[attempt],
            correction_count=count + 1,
            fallback_retrieval_status="failed",
            workflow_status="failed",
            failed_stage="fallback_retrieval",
            error_category="retrieval_error",
            error_message=message,
        )

    seen = {
        key
        for item in _previous_evidence(state)
        if (key := _evidence_key(item)) is not None
    }
    novel: list[RetrievalResult] = []
    for item in retrieved:
        key = _evidence_key(item)
        if key is None or key not in seen:
            novel.append(item)
            if key is not None:
                seen.add(key)

    attempt_status = "succeeded" if novel else "empty"
    attempt = RetrievalAttempt(
        attempt=attempt_number,
        query=query,
        evidence=retrieved,
        used_fallback=True,
        status=attempt_status,
        error_message=None,
        **attempt_metadata,
    )
    combined = list(state.get("retrieved_evidence_candidates", [])) + novel
    return IncidentWorkflowState(
        current_retrieval_query=query,
        retrieved_evidence_candidates=combined,
        retrieval_history=[attempt],
        correction_count=count + 1,
        fallback_retrieval_status="succeeded",
        workflow_status="running",
        failed_stage=None,
        error_category=None,
        error_message=None,
    )
