"""Tests for the shared LangGraph-compatible workflow state contract."""

from typing import get_type_hints

import pytest
from app.graph.state import (
    IncidentWorkflowState,
    create_initial_workflow_state,
)
from app.schemas.prompt import IncidentContext


def test_initial_state_preserves_query_context_and_symptoms() -> None:
    context = IncidentContext(
        service="payments-api",
        component="http-handler",
        environment="production",
        application_version="3.14.2",
    )

    state = create_initial_workflow_state(
        "Payments API returns HTTP 500 after deployment",
        incident_context=context,
        incident_symptoms=["HTTP 500 responses", "Started after deployment"],
    )

    assert state["original_incident_query"] == "Payments API returns HTTP 500 after deployment"
    assert state["current_retrieval_query"] == state["original_incident_query"]
    assert state["incident_context"] is context
    assert state["incident_symptoms"] == ["HTTP 500 responses", "Started after deployment"]
    assert state["correction_count"] == 0
    assert state["workflow_status"] == "pending"
    assert state["fallback_retrieval_status"] == "not_attempted"


def test_initial_state_has_empty_histories_and_result_fields() -> None:
    state = create_initial_workflow_state("Investigate elevated error rates")

    for field in (
        "query_rewrite_history",
        "retrieved_evidence_candidates",
        "reranked_evidence",
        "retrieval_history",
        "evidence_grades",
        "grading_history",
        "selected_evidence",
        "verified_evidence",
        "conflicting_evidence_ids",
        "outdated_evidence_ids",
        "citations",
    ):
        assert state[field] == []
    assert state["current_rewritten_query"] is None
    assert state["prompt"] is None
    assert state["generation_result"] is None
    assert state["investigation_output"] is None
    assert state["citation_validation"] is None
    assert state["failed_stage"] is None
    assert state["error_category"] is None
    assert state["error_message"] is None


def test_initial_states_do_not_share_mutable_defaults() -> None:
    first = create_initial_workflow_state("Query one")
    second = create_initial_workflow_state("Query two")
    first["query_rewrite_history"].append("rewritten")
    first["conflicting_evidence_ids"].append("E1")

    assert second["query_rewrite_history"] == []
    assert second["conflicting_evidence_ids"] == []


def test_state_declares_append_reducers_for_histories() -> None:
    hints = get_type_hints(IncidentWorkflowState, include_extras=True)

    for field in ("query_rewrite_history", "retrieval_history", "grading_history"):
        assert hints[field].__metadata__
        assert hints[field].__metadata__[0].__name__ == "add"


@pytest.mark.parametrize("query", ["", "  ", None])
def test_state_rejects_missing_incident_query(query) -> None:
    with pytest.raises(ValueError, match="original_incident_query"):
        create_initial_workflow_state(query)


def test_state_rejects_invalid_symptom_values() -> None:
    with pytest.raises(ValueError, match="incident_symptoms"):
        create_initial_workflow_state("Query", incident_symptoms=["  "])

