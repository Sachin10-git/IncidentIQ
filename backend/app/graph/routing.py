"""Deterministic conditional-edge routing based on evidence grading state."""

from typing import Final, Literal, cast

from app.graph.state import IncidentWorkflowState
from app.schemas.evidence_grading import EvidenceGradingResult

EVIDENCE_CORRELATION: Final = "evidence_correlation"
QUERY_REWRITE: Final = "query_rewrite"
FALLBACK_RETRIEVAL: Final = "fallback_retrieval"
EVIDENCE_BASED_ABSTENTION: Final = "evidence_based_abstention"

Route = Literal[
    "evidence_correlation",
    "query_rewrite",
    "fallback_retrieval",
    "evidence_based_abstention",
]

# Corrections mean query rewrite or fallback retrieval attempts. The future
# workflow increments this only when it actually starts one of those attempts.
MAX_CORRECTION_COUNT: Final[int] = 2


def route_after_grading(state: IncidentWorkflowState) -> Route:
    """Return a LangGraph conditional-edge key without mutating shared state.

    Missing, failed, or malformed grading state fails closed to abstention.
    A sufficient grading result remains eligible for evidence correlation even
    after the correction limit has been reached.
    """

    grading = state.get("evidence_grading")
    status = state.get("grading_status")
    count = state.get("correction_count")
    if (
        not isinstance(grading, EvidenceGradingResult)
        or status not in {"succeeded", "empty"}
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 0
    ):
        return EVIDENCE_BASED_ABSTENTION

    classification = grading.overall_classification
    if classification == "sufficient":
        return EVIDENCE_CORRELATION
    if classification not in {"ambiguous", "insufficient"}:
        return EVIDENCE_BASED_ABSTENTION
    if count >= MAX_CORRECTION_COUNT:
        return EVIDENCE_BASED_ABSTENTION
    if classification == "ambiguous":
        return QUERY_REWRITE
    return FALLBACK_RETRIEVAL


def route_after_grading_for_graph(state: IncidentWorkflowState) -> str:
    """String-returning adapter for LangGraph conditional edges."""

    return cast(str, route_after_grading(state))
