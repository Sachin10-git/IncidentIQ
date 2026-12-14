"""Graph-state adapter for the existing BGE CrossEncoder reranker."""

from collections.abc import Sequence
from typing import Any

from app.core.config import Settings, get_settings
from app.graph.state import IncidentWorkflowState
from app.retrieval.retrieval_verifier import RetrievalResult


def rerank_state_evidence(
    state: IncidentWorkflowState,
    *,
    settings: Settings | None = None,
    model: Any | None = None,
) -> IncidentWorkflowState:
    """Rerank current candidates and return a partial LangGraph state update.

    Scoring and lazy model loading remain in Phase 3's ``rerank_evidence``.
    Failures yield an empty reranked list and a sanitized status message; no
    candidate is fabricated or mislabeled as reranked.
    """

    active_settings = settings or get_settings()
    query = state.get("current_retrieval_query")
    candidates = state.get("retrieved_evidence_candidates", [])

    def failed_update(message: str) -> IncidentWorkflowState:
        return IncidentWorkflowState(
            reranked_evidence=[],
            reranking_status="failed",
            reranking_error_message=message,
        )

    if not isinstance(query, str) or not query.strip():
        return failed_update("No current retrieval query is available; reranking was skipped.")
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        return failed_update("Retrieved candidates have an invalid state representation.")
    if any(not isinstance(item, RetrievalResult) for item in candidates):
        return failed_update("Retrieved candidates contain an invalid evidence item.")
    if not candidates:
        return IncidentWorkflowState(
            reranked_evidence=[],
            reranking_status="empty",
            reranking_error_message=None,
        )

    try:
        from app.retrieval.reranker import rerank_evidence

        ranked = rerank_evidence(
            query,
            candidates,
            top_k=active_settings.RETRIEVAL_TOP_K,
            model=model,
            settings=active_settings,
        )
    except Exception as exc:
        return failed_update(f"Evidence reranking failed ({type(exc).__name__}).")

    return IncidentWorkflowState(
        reranked_evidence=ranked,
        reranking_status="succeeded" if ranked else "empty",
        reranking_error_message=None,
    )
