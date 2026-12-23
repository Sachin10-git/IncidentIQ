"""Context-enriched candidate retrieval for future graph workflows.

This component returns a partial state update and does not create or invoke a
LangGraph node. The retrieval history update is a single delta because its
state channel uses an append reducer.
"""

from collections.abc import Callable, Sequence
from inspect import Parameter, signature
from typing import Any

from app.core.config import Settings, get_settings
from app.graph.state import IncidentWorkflowState, RetrievalAttempt
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.context_analysis import IncidentContextAnalysis
from app.schemas.prompt import IncidentContext

CandidateRetriever = Callable[..., Sequence[RetrievalResult]]


def _accepted_retrieval_kwargs(
    retriever: CandidateRetriever,
    kwargs: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Keep older injected retriever callbacks usable as the interface grows."""

    try:
        parameters = signature(retriever).parameters
    except (TypeError, ValueError):
        return kwargs, True
    accepts_any = any(
        parameter.kind is Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    if accepts_any:
        return kwargs, True
    return {key: value for key, value in kwargs.items() if key in parameters}, (
        "pass_counts" in parameters
    )


def _context_values(state: IncidentWorkflowState) -> list[tuple[str, str]]:
    """Gather only populated context, preferring caller-supplied values."""

    supplied = state.get("incident_context")
    analyzed = state.get("context_analysis")
    if supplied is not None and not isinstance(supplied, IncidentContext):
        raise ValueError("incident_context must be an IncidentContext or None.")
    if analyzed is not None and not isinstance(analyzed, IncidentContextAnalysis):
        raise ValueError("context_analysis must be an IncidentContextAnalysis or None.")

    values: list[tuple[str, str]] = []
    fields = (
        ("service", supplied.service if supplied else None, analyzed.service if analyzed else None),
        (
            "component",
            supplied.component if supplied else None,
            analyzed.component if analyzed else None,
        ),
        (
            "environment",
            supplied.environment if supplied else None,
            analyzed.environment if analyzed else None,
        ),
        (
            "version",
            supplied.application_version if supplied else None,
            analyzed.version if analyzed else None,
        ),
    )
    for label, caller_value, extracted_value in fields:
        value = caller_value if caller_value and caller_value.strip() else extracted_value
        if value and value.strip():
            values.append((label, value.strip()))

    symptoms: list[str] = []
    seen_symptoms: set[str] = set()
    symptom_sources = (
        state.get("incident_symptoms", []),
        analyzed.symptoms if analyzed else [],
    )
    for source in symptom_sources:
        for symptom in source:
            if isinstance(symptom, str) and symptom.strip():
                normalized = symptom.strip().casefold()
                if normalized not in seen_symptoms:
                    seen_symptoms.add(normalized)
                    symptoms.append(symptom.strip())
    if symptoms:
        values.append(("symptoms", "; ".join(symptoms)))
    return values


def retrieval_context_filters(
    state: IncidentWorkflowState,
) -> tuple[str | None, str | None]:
    """Return only explicitly supplied or analyzed service/component values."""

    values = dict(_context_values(state))
    return values.get("service"), values.get("component")


def build_context_enriched_query(
    state: IncidentWorkflowState,
    *,
    use_rewritten_query: bool = True,
) -> str:
    """Return the active rewritten query or enrich the original with context."""

    original_query = state.get("original_incident_query")
    if not isinstance(original_query, str):
        raise ValueError("original_incident_query must be a string.")
    rewritten_query = state.get("current_rewritten_query")
    if use_rewritten_query and isinstance(rewritten_query, str) and rewritten_query.strip():
        return rewritten_query
    context = _context_values(state)
    if not context:
        return original_query
    rendered_context = "; ".join(f"{label}: {value}" for label, value in context)
    if not original_query.strip():
        return rendered_context
    return f"{original_query}\n\nIncident context: {rendered_context}"


def retrieve_candidates_for_state(
    state: IncidentWorkflowState,
    *,
    settings: Settings | None = None,
    candidate_retriever: CandidateRetriever | None = None,
) -> IncidentWorkflowState:
    """Retrieve the configured candidate pool and return a partial state update.

    Retrieval errors are represented as a failed attempt with no evidence and a
    sanitized error category; the underlying exception text is not copied into
    shared state. Successful empty searches are marked separately from errors.
    """

    active_settings = settings or get_settings()
    retrieval_query = build_context_enriched_query(state)
    history = state.get("retrieval_history", [])
    attempt_number = len(history) + 1
    original_query = state.get("original_incident_query")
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

    def failed_update(message: str) -> IncidentWorkflowState:
        attempt: RetrievalAttempt = {
            "attempt": attempt_number,
            "query": retrieval_query,
            "evidence": [],
            "used_fallback": False,
            "status": "failed",
            "error_message": message,
            **attempt_metadata,
        }
        return IncidentWorkflowState(
            current_retrieval_query=retrieval_query,
            retrieved_evidence_candidates=[],
            retrieval_history=[attempt],
            workflow_status="failed",
            failed_stage="retrieval",
            error_category="retrieval_error",
            error_message=message,
        )

    if not isinstance(original_query, str) or not original_query.strip():
        return failed_update("Original incident query is empty; retrieval was skipped.")

    try:
        service, component = retrieval_context_filters(state)
        if candidate_retriever is None:
            from app.retrieval.retrieval_service import retrieve_candidate_evidence

            retriever = retrieve_candidate_evidence
        else:
            retriever = candidate_retriever
        retrieval_kwargs: dict[str, Any] = {
            "candidate_k": active_settings.RETRIEVAL_CANDIDATE_K,
            "settings": active_settings,
        }
        retrieval_kwargs.update(
            service=service,
            component=component,
            pass_counts=pass_counts,
        )
        accepted_kwargs, records_counts = _accepted_retrieval_kwargs(
            retriever,
            retrieval_kwargs,
        )
        evidence = list(retriever(retrieval_query, **accepted_kwargs))
        if records_counts:
            attempt_metadata.update(pass_counts)
        if any(not isinstance(item, RetrievalResult) for item in evidence):
            raise TypeError("Candidate retrieval returned an invalid evidence item.")
    except Exception as exc:
        if records_counts:
            attempt_metadata.update(pass_counts)
        message = f"Candidate retrieval failed ({type(exc).__name__})."
        return failed_update(message)

    attempt = RetrievalAttempt(
        attempt=attempt_number,
        query=retrieval_query,
        evidence=evidence,
        used_fallback=False,
        status="succeeded" if evidence else "empty",
        error_message=None,
        **attempt_metadata,
    )
    update: dict[str, Any] = {
        "current_retrieval_query": retrieval_query,
        "retrieved_evidence_candidates": evidence,
        "retrieval_history": [attempt],
    }
    return IncidentWorkflowState(**update)
