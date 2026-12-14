"""Focused tests for deterministic, bounded graph query rewriting."""

from app.graph.query_rewriter import rewrite_query_for_state
from app.graph.routing import MAX_CORRECTION_COUNT
from app.graph.state import create_initial_workflow_state
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.context_analysis import IncidentContextAnalysis
from app.schemas.evidence_grading import (
    EvidenceGrade,
    EvidenceGradingResult,
    FreshnessAssessment,
    MatchAssessment,
    QualityAssessment,
    RelevanceAssessment,
    ServiceComponentAssessment,
)
from app.schemas.prompt import IncidentContext


def state_for(
    query: str = "Database connection pool exhausted",
    *,
    classification: str = "ambiguous",
    count: int = 0,
):
    state = create_initial_workflow_state(query)
    state["evidence_grading"] = EvidenceGradingResult(
        original_incident_query=query,
        overall_classification=classification,
    )
    state["grading_status"] = "succeeded"
    state["correction_count"] = count
    return state


def make_grade() -> EvidenceGrade:
    return EvidenceGrade(
        evidence_id="chunk-1",
        retrieved_evidence=RetrievalResult(
            rank=1,
            score=0.5,
            point_id="point-1",
            payload={},
            document_id="doc-1",
            chunk_id="chunk-1",
            source_type="synthetic",
            service="billing-api",
            component=None,
            environment=None,
            text="Some evidence",
            source_name=None,
            source_url=None,
            version=None,
            document_type=None,
            scenario_id=None,
        ),
        relevance=RelevanceAssessment(
            classification="weak", matched_terms=[], reason="Weak symptom match."
        ),
        freshness=FreshnessAssessment(
            classification="unknown", basis="none", reason="No timestamp or version."
        ),
        service_component_match=ServiceComponentAssessment(
            classification="mismatch",
            service=MatchAssessment(
                classification="mismatch",
                expected="payments-api",
                observed="billing-api",
                reason="Mismatch.",
            ),
            component=MatchAssessment(classification="unknown", reason="Unknown."),
            reason="Service mismatch.",
        ),
        quality=QualityAssessment(
            classification="unknown",
            source_type=None,
            source_type_recorded=False,
            specificity=None,
            actionability=None,
            reason="Unknown quality.",
        ),
        overall_classification="ambiguous",
    )


def test_rewrite_enriches_query_with_context_and_grading_feedback() -> None:
    state = state_for()
    state["incident_context"] = IncidentContext(
        service="payments-api", application_version="4.2.1"
    )
    state["evidence_grading"] = EvidenceGradingResult(
        original_incident_query=state["original_incident_query"],
        overall_classification="ambiguous",
        grades=[make_grade()],
        outdated_evidence_ids=["chunk-old"],
        conflicting_evidence_ids=["chunk-1", "chunk-2"],
    )

    update = rewrite_query_for_state(state)

    assert update["current_rewritten_query"].startswith(state["original_incident_query"])
    assert "service: payments-api" in update["current_rewritten_query"]
    assert "incident version 4.2.1" in update["current_rewritten_query"]
    assert "resolves the conflicting findings" in update["current_rewritten_query"]
    assert "reported symptoms" in update["current_rewritten_query"]
    assert state["original_incident_query"] == "Database connection pool exhausted"
    assert update["correction_count"] == 1


def test_missing_context_uses_only_original_and_explicit_grading_focus() -> None:
    state = state_for(classification="insufficient")
    state["evidence_grading"] = EvidenceGradingResult(
        original_incident_query=state["original_incident_query"],
        overall_classification="insufficient",
        reasons=["No evidence matched."],
    )
    update = rewrite_query_for_state(state)
    assert update["current_rewritten_query"].startswith(state["original_incident_query"])
    assert "Database" not in update["current_rewritten_query"].replace(
        state["original_incident_query"], ""
    )
    assert update["correction_count"] == 1


def test_context_analysis_is_used_and_original_query_is_preserved() -> None:
    query = "Requests are failing"
    state = state_for(query)
    state["context_analysis"] = IncidentContextAnalysis(
        original_incident_query=query,
        service="checkout-api",
        environment="production",
        symptoms=["HTTP 503"],
    )
    update = rewrite_query_for_state(state)
    assert update["current_rewritten_query"].startswith(query)
    assert "service: checkout-api" in update["current_rewritten_query"]
    assert "symptoms: HTTP 503" in update["current_rewritten_query"]


def test_rewrite_appends_history_and_preserves_previous_attempts() -> None:
    state = state_for(count=1)
    state["query_rewrite_history"] = ["first rewrite"]
    state["retrieval_history"] = [{"attempt": 1}]
    state["grading_history"] = [{"attempt": 1}]
    update = rewrite_query_for_state(state)

    assert update["query_rewrite_history"] == [update["current_rewritten_query"]]
    assert state["query_rewrite_history"] + update["query_rewrite_history"] == [
        "first rewrite",
        update["current_rewritten_query"],
    ]
    assert state["retrieval_history"] == [{"attempt": 1}]
    assert state["grading_history"] == [{"attempt": 1}]
    assert update["correction_count"] == 2


def test_no_improvement_does_not_initiate_or_count_rewrite() -> None:
    state = state_for()
    candidate = (
        f"{state['original_incident_query']}\n\nEvidence search focus: "
        "search for evidence directly matching the reported incident"
    )
    state["query_rewrite_history"] = [candidate]
    update = rewrite_query_for_state(state)
    assert update == {"query_rewrite_status": "skipped"}
    assert state["correction_count"] == 0


def test_rewrite_is_not_initiated_at_correction_limit() -> None:
    state = state_for(count=MAX_CORRECTION_COUNT)
    assert rewrite_query_for_state(state) == {"query_rewrite_status": "skipped"}
    assert state["correction_count"] == MAX_CORRECTION_COUNT


def test_missing_grading_feedback_fails_safely_without_changing_query() -> None:
    state = create_initial_workflow_state("An incident query")
    update = rewrite_query_for_state(state)
    assert "current_rewritten_query" not in update
    assert "query_rewrite_history" not in update
    assert "correction_count" not in update
    assert update["failed_stage"] == "query_rewrite"


def test_empty_query_fails_safely_without_inventing_query() -> None:
    state = {"original_incident_query": "", "correction_count": 0}
    update = rewrite_query_for_state(state)
    assert "current_rewritten_query" not in update
    assert "query_rewrite_history" not in update
    assert update["failed_stage"] == "query_rewrite"


def test_rewrite_failure_from_invalid_context_is_sanitized() -> None:
    state = state_for()
    state["incident_context"] = "not structured context"
    update = rewrite_query_for_state(state)
    assert update["failed_stage"] == "query_rewrite"
    assert "not structured context" not in update["error_message"]
    assert "correction_count" not in update
