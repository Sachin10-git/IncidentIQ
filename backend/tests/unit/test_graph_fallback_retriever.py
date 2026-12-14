"""Focused tests for bounded fallback candidate retrieval."""

import pytest
from app.core.config import Settings
from app.graph.fallback_retriever import build_fallback_query, retrieve_fallback_for_state
from app.graph.routing import MAX_CORRECTION_COUNT
from app.graph.state import create_initial_workflow_state
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.context_analysis import IncidentContextAnalysis
from app.schemas.evidence_grading import EvidenceGradingResult
from app.schemas.prompt import IncidentContext


def evidence(chunk_id: str, *, rank: int = 1, url: str | None = None) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        score=0.91 - (rank * 0.01),
        point_id=f"point-{chunk_id}",
        payload={"retained": True},
        document_id=f"doc-{chunk_id}",
        chunk_id=chunk_id,
        source_type="synthetic",
        service="payments-api",
        component="database pool",
        environment="production",
        text=f"Evidence for {chunk_id}",
        source_name="incident report",
        source_url=url,
        version="3.2.1",
        document_type="incident_report",
        scenario_id="INC-001",
    )


def make_state(query: str = "Payments API HTTP 500 after deploy", *, count: int = 0):
    state = create_initial_workflow_state(query)
    state["evidence_grading"] = EvidenceGradingResult(
        original_incident_query=query,
        overall_classification="insufficient",
        reasons=["No relevant evidence was found."],
    )
    state["grading_status"] = "succeeded"
    state["correction_count"] = count
    return state


def test_fallback_query_expands_terms_and_uses_query_context_and_feedback() -> None:
    state = make_state()
    state["current_rewritten_query"] = "Payment API HTTP 500 deploy evidence search"
    state["incident_context"] = IncidentContext(
        service="payments-api", component="database pool", environment="production"
    )
    state["incident_symptoms"] = ["connection pool exhausted"]
    state["evidence_grading"] = EvidenceGradingResult(
        original_incident_query=state["original_incident_query"],
        overall_classification="insufficient",
        conflicting_evidence_ids=["chunk-conflict"],
    )

    query = build_fallback_query(state)

    assert "Original incident query: Payments API HTTP 500 after deploy" in query
    assert "Latest refined query: Payment API HTTP 500 deploy evidence search" in query
    assert "service: payments-api" in query
    assert "conflicting incident evidence" in query
    assert "internal server error" in query
    assert "database connection exhaustion" in query


def test_fallback_reuses_candidate_retrieval_and_preserves_provenance() -> None:
    state = make_state()
    settings = Settings(_env_file=None, RETRIEVAL_CANDIDATE_K=17)
    found = evidence("chunk-new", url="https://example.test/report")
    calls = []

    def fake_retriever(query, *, candidate_k, settings):
        calls.append((query, candidate_k, settings))
        return [found]

    update = retrieve_fallback_for_state(
        state, settings=settings, candidate_retriever=fake_retriever
    )

    assert len(calls) == 1
    assert calls[0][1:] == (17, settings)
    assert "Related search terminology" in calls[0][0]
    assert update["retrieved_evidence_candidates"] == [found]
    assert update["retrieved_evidence_candidates"][0].score == found.score
    assert update["retrieved_evidence_candidates"][0].rank == found.rank
    assert update["retrieved_evidence_candidates"][0].source_url == found.source_url
    assert update["retrieval_history"][0]["used_fallback"] is True
    assert update["fallback_retrieval_status"] == "succeeded"
    assert update["correction_count"] == 1


def test_fallback_deduplicates_against_prior_candidates_and_history() -> None:
    state = make_state()
    previous = evidence("chunk-same")
    state["retrieved_evidence_candidates"] = [previous]
    state["retrieval_history"] = [
        {
            "attempt": 1,
            "query": "initial",
            "evidence": [previous],
            "used_fallback": False,
            "status": "succeeded",
            "error_message": None,
        }
    ]
    update = retrieve_fallback_for_state(
        state, candidate_retriever=lambda *_args, **_kwargs: [evidence("chunk-same")]
    )

    assert update["retrieved_evidence_candidates"] == [previous]
    assert update["retrieval_history"][0]["status"] == "empty"
    assert update["retrieval_history"][0]["evidence"][0].chunk_id == "chunk-same"
    assert update["correction_count"] == 1
    assert state["retrieval_history"][0]["query"] == "initial"


def test_history_entry_is_delta_for_append_reducer() -> None:
    state = make_state()
    previous = {
        "attempt": 1,
        "query": "prior",
        "evidence": [],
        "used_fallback": False,
        "status": "empty",
        "error_message": None,
    }
    state["retrieval_history"] = [previous]
    update = retrieve_fallback_for_state(
        state, candidate_retriever=lambda *_args, **_kwargs: [evidence("chunk-new")]
    )
    assert state["retrieval_history"] + update["retrieval_history"] == [
        previous,
        update["retrieval_history"][0],
    ]
    assert update["retrieval_history"][0]["attempt"] == 2


def test_context_analysis_is_used_without_inventing_context() -> None:
    state = make_state("A workload is restarting")
    state["context_analysis"] = IncidentContextAnalysis(
        original_incident_query=state["original_incident_query"],
        service="worker-api",
        symptoms=["CrashLoopBackOff"],
    )
    query = build_fallback_query(state)
    assert "service: worker-api" in query
    assert "CrashLoopBackOff" in query
    assert "container startup failure" in query
    assert "environment:" not in query


def test_fallback_limit_skips_retrieval_without_increment() -> None:
    state = make_state(count=MAX_CORRECTION_COUNT)
    calls = []
    update = retrieve_fallback_for_state(
        state,
        candidate_retriever=lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    assert update == {}
    assert calls == []
    assert state["correction_count"] == MAX_CORRECTION_COUNT


def test_empty_results_are_recorded_and_count_the_initiated_attempt() -> None:
    state = make_state()
    update = retrieve_fallback_for_state(
        state, candidate_retriever=lambda *_args, **_kwargs: []
    )
    assert update["retrieved_evidence_candidates"] == []
    assert update["retrieval_history"][0]["status"] == "empty"
    assert update["fallback_retrieval_status"] == "succeeded"
    assert update["correction_count"] == 1


def test_retrieval_failure_is_recorded_without_losing_existing_evidence() -> None:
    state = make_state()
    prior = evidence("chunk-old")
    state["retrieved_evidence_candidates"] = [prior]

    def fail(*_args, **_kwargs):
        raise RuntimeError("sensitive connection detail")

    update = retrieve_fallback_for_state(state, candidate_retriever=fail)
    assert update["retrieval_history"][0]["status"] == "failed"
    assert "retrieved_evidence_candidates" not in update
    assert state["retrieved_evidence_candidates"] == [prior]
    assert update["correction_count"] == 1
    assert update["fallback_retrieval_status"] == "failed"
    assert "sensitive connection detail" not in update["error_message"]


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_does_not_initiate_retrieval(query: str) -> None:
    state = make_state()
    state["original_incident_query"] = query
    calls = []
    update = retrieve_fallback_for_state(
        state, candidate_retriever=lambda *args, **kwargs: calls.append((args, kwargs))
    )
    assert calls == []
    assert "correction_count" not in update
    assert update["fallback_retrieval_status"] == "failed"
