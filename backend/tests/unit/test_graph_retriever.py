"""Focused tests for context-enriched graph candidate retrieval."""

from app.core.config import Settings
from app.graph.retriever import (
    build_context_enriched_query,
    retrieve_candidates_for_state,
)
from app.graph.state import create_initial_workflow_state
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.context_analysis import IncidentContextAnalysis
from app.schemas.prompt import IncidentContext


def evidence(
    *,
    rank: int = 1,
    score: float = 0.91,
    document_id: str = "doc-1",
    chunk_id: str = "chunk-1",
) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        score=score,
        point_id=f"point-{rank}",
        payload={"private_field": "must remain on original evidence"},
        document_id=document_id,
        chunk_id=chunk_id,
        source_type="synthetic",
        service="payments-api",
        component="http-handler",
        environment="production",
        text="HTTP 500 evidence text",
        source_name="incident report",
        source_url="https://example.test/report",
        version="3.14.2",
        document_type="incident_report",
        scenario_id="INC-001",
    )


def test_builds_context_enriched_query_from_analysis_and_caller_context() -> None:
    state = create_initial_workflow_state(
        "Payments API returns HTTP 500",
        incident_context=IncidentContext(component="request handler"),
        incident_symptoms=["HTTP 500"],
    )
    state["context_analysis"] = IncidentContextAnalysis(
        original_incident_query=state["original_incident_query"],
        service="payments-api",
        component="api gateway",
        environment="production",
        version="3.14.2",
        symptoms=["HTTP 500", "timeouts"],
    )

    query = build_context_enriched_query(state)

    assert query == (
        "Payments API returns HTTP 500\n\nIncident context: "
        "service: payments-api; component: request handler; environment: production; "
        "version: 3.14.2; symptoms: HTTP 500; timeouts"
    )
    assert state["original_incident_query"] == "Payments API returns HTTP 500"


def test_missing_context_uses_original_query_unchanged() -> None:
    state = create_initial_workflow_state("  Database pool is exhausted.  ")

    assert build_context_enriched_query(state) == "  Database pool is exhausted.  "


def test_retrieves_configured_candidate_pool_and_preserves_evidence_metadata() -> None:
    state = create_initial_workflow_state("Payments API returns HTTP 500")
    state["context_analysis"] = IncidentContextAnalysis(
        original_incident_query=state["original_incident_query"],
        service="payments-api",
        component="api gateway",
    )
    settings = Settings(_env_file=None, RETRIEVAL_CANDIDATE_K=13)
    returned = [evidence(score=0.88), evidence(rank=2, score=0.72, chunk_id="chunk-2")]
    calls = []

    def fake_retriever(
        query,
        *,
        candidate_k,
        settings,
        service=None,
        component=None,
        pass_counts=None,
    ):
        calls.append((query, candidate_k, settings, service, component))
        pass_counts.update(
            service_pass_ran=True,
            service_pass_candidate_count=1,
            component_pass_ran=True,
            component_pass_candidate_count=2,
            global_fallback_pass_ran=True,
            global_fallback_candidate_count=3,
            unique_merged_candidate_count=2,
        )
        return returned

    update = retrieve_candidates_for_state(
        state,
        settings=settings,
        candidate_retriever=fake_retriever,
    )

    assert calls == [
        (
            "Payments API returns HTTP 500\n\nIncident context: "
            "service: payments-api; component: api gateway",
            13,
            settings,
            "payments-api",
            "api gateway",
        )
    ]
    assert update["retrieved_evidence_candidates"] == returned
    assert update["retrieved_evidence_candidates"][0] is returned[0]
    assert update["retrieved_evidence_candidates"][0].rank == 1
    assert update["retrieved_evidence_candidates"][0].score == 0.88
    assert update["retrieved_evidence_candidates"][0].payload["private_field"]
    assert update["retrieved_evidence_candidates"][0].source_url == "https://example.test/report"
    assert update["current_retrieval_query"].endswith(
        "service: payments-api; component: api gateway"
    )
    assert update["retrieval_history"][0]["status"] == "succeeded"
    assert update["retrieval_history"][0]["service_pass_candidate_count"] == 1
    assert update["retrieval_history"][0]["component_pass_candidate_count"] == 2
    assert update["retrieval_history"][0]["global_fallback_candidate_count"] == 3
    assert update["retrieval_history"][0]["unique_merged_candidate_count"] == 2


def test_missing_service_context_does_not_request_service_filter() -> None:
    state = create_initial_workflow_state("Investigate an unknown service failure")
    calls = []

    def fake_retriever(query, *, candidate_k, settings):
        calls.append((query, candidate_k, settings))
        return [evidence()]

    update = retrieve_candidates_for_state(state, candidate_retriever=fake_retriever)

    assert len(calls) == 1
    assert update["retrieved_evidence_candidates"] == [evidence()]


def test_retrieval_history_update_appends_without_replacing_prior_attempts() -> None:
    state = create_initial_workflow_state("Query for a later attempt")
    previous = {
        "attempt": 1,
        "query": "previous query",
        "evidence": [evidence()],
        "used_fallback": False,
        "status": "succeeded",
        "error_message": None,
    }
    state["retrieval_history"] = [previous]
    update = retrieve_candidates_for_state(
        state,
        candidate_retriever=lambda _query, **_kwargs: [evidence(rank=2)],
    )

    # The LangGraph append reducer combines the old history with this delta.
    combined_history = state["retrieval_history"] + update["retrieval_history"]
    assert [item["attempt"] for item in combined_history] == [1, 2]
    assert combined_history[0] is previous
    assert update["retrieval_history"][0]["query"] == "Query for a later attempt"


def test_empty_query_skips_retriever_and_records_failed_attempt() -> None:
    calls = []
    state = {"original_incident_query": ""}

    update = retrieve_candidates_for_state(
        state,
        candidate_retriever=lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    assert calls == []
    assert update["retrieved_evidence_candidates"] == []
    assert update["workflow_status"] == "failed"
    assert update["failed_stage"] == "retrieval"
    assert update["error_category"] == "retrieval_error"
    assert update["retrieval_history"][0]["status"] == "failed"


def test_retrieval_failure_returns_no_evidence_and_sanitized_error() -> None:
    state = create_initial_workflow_state("Investigate payment errors")

    def fail_retrieval(_query, **_kwargs):
        raise RuntimeError("secret=should-not-be-copied")

    update = retrieve_candidates_for_state(state, candidate_retriever=fail_retrieval)

    assert update["retrieved_evidence_candidates"] == []
    assert update["retrieval_history"][0]["status"] == "failed"
    assert update["retrieval_history"][0]["evidence"] == []
    assert "RuntimeError" in update["error_message"]
    assert "should-not-be-copied" not in update["error_message"]


def test_empty_retrieval_is_recorded_as_empty_not_failed() -> None:
    state = create_initial_workflow_state("A query with no matching evidence")
    update = retrieve_candidates_for_state(
        state,
        candidate_retriever=lambda _query, **_kwargs: [],
    )

    assert update["retrieved_evidence_candidates"] == []
    assert update["retrieval_history"][0]["status"] == "empty"
    assert update["retrieval_history"][0]["error_message"] is None

