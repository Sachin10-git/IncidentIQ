"""Tests for deterministic graph conditional routing."""

import pytest
from app.graph.routing import (
    EVIDENCE_BASED_ABSTENTION,
    EVIDENCE_CORRELATION,
    FALLBACK_RETRIEVAL,
    MAX_CORRECTION_COUNT,
    QUERY_REWRITE,
    route_after_grading,
)
from app.graph.state import create_initial_workflow_state
from app.schemas.evidence_grading import EvidenceGradingResult


def make_state(classification: str, correction_count: int = 0):
    state = create_initial_workflow_state("payments-api is returning HTTP 500")
    state["evidence_grading"] = EvidenceGradingResult(
        original_incident_query=state["original_incident_query"],
        overall_classification=classification,
    )
    state["grading_status"] = "succeeded"
    state["correction_count"] = correction_count
    return state


@pytest.mark.parametrize("count", [0, 1, MAX_CORRECTION_COUNT])
def test_sufficient_evidence_routes_to_correlation_at_any_count(count: int) -> None:
    assert route_after_grading(make_state("sufficient", count)) == EVIDENCE_CORRELATION


@pytest.mark.parametrize("count", [0, 1])
def test_ambiguous_evidence_routes_to_query_rewrite_below_limit(count: int) -> None:
    assert route_after_grading(make_state("ambiguous", count)) == QUERY_REWRITE


@pytest.mark.parametrize("count", [0, 1])
def test_insufficient_evidence_routes_to_fallback_below_limit(count: int) -> None:
    assert route_after_grading(make_state("insufficient", count)) == FALLBACK_RETRIEVAL


@pytest.mark.parametrize("classification", ["ambiguous", "insufficient"])
@pytest.mark.parametrize("count", [MAX_CORRECTION_COUNT, MAX_CORRECTION_COUNT + 1])
def test_correction_limit_routes_to_abstention(classification: str, count: int) -> None:
    assert route_after_grading(make_state(classification, count)) == EVIDENCE_BASED_ABSTENTION


@pytest.mark.parametrize(
    "update",
    [
        {"evidence_grading": None},
        {"evidence_grading": {"overall_classification": "sufficient"}},
        {"grading_status": "failed"},
        {"grading_status": "not_attempted"},
        {"correction_count": -1},
        {"correction_count": True},
        {"correction_count": None},
    ],
)
def test_invalid_or_missing_grading_state_abstains(update: dict) -> None:
    state = make_state("sufficient")
    state.update(update)
    assert route_after_grading(state) == EVIDENCE_BASED_ABSTENTION


def test_routing_does_not_mutate_count_or_attempt_histories() -> None:
    state = make_state("ambiguous", 1)
    state["retrieval_history"] = []
    state["grading_history"] = []
    before = state.copy()

    assert route_after_grading(state) == QUERY_REWRITE
    assert state == before
    assert state["correction_count"] == 1


def test_empty_grading_result_uses_its_structured_insufficient_classification() -> None:
    state = make_state("insufficient")
    state["grading_status"] = "empty"
    assert route_after_grading(state) == FALLBACK_RETRIEVAL
