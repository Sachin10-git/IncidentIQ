"""Focused tests for reranking shared graph-state candidates."""

from app.core.config import Settings
from app.graph.reranker import rerank_state_evidence
from app.graph.state import create_initial_workflow_state
from app.retrieval.retrieval_verifier import RetrievalResult


def evidence(rank: int, score: float) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        score=score,
        point_id=f"point-{rank}",
        payload={"retained": True},
        document_id=f"doc-{rank}",
        chunk_id=f"chunk-{rank}",
        source_type="synthetic",
        service="payments-api",
        component="api",
        environment="production",
        text=f"Evidence {rank}",
        source_name="Incident report",
        source_url=f"https://example.test/{rank}",
        version="3.14.2",
        document_type="incident_report",
        scenario_id="INC-001",
    )


class FakeCrossEncoder:
    def __init__(self, scores=None, error=None):
        self.scores = scores or []
        self.error = error
        self.pairs = None

    def predict(self, pairs, *, show_progress_bar):
        assert show_progress_bar is False
        self.pairs = pairs
        if self.error is not None:
            raise self.error
        return self.scores


def test_reranks_by_enriched_query_and_preserves_original_evidence_metadata() -> None:
    state = create_initial_workflow_state("Payments API errors")
    state["current_retrieval_query"] = "Payments API errors; service: payments-api"
    state["retrieved_evidence_candidates"] = [
        evidence(1, 0.91),
        evidence(2, 0.82),
        evidence(3, 0.73),
    ]
    settings = Settings(_env_file=None, RETRIEVAL_TOP_K=2)
    model = FakeCrossEncoder([0.1, 0.9, 0.4])

    update = rerank_state_evidence(state, settings=settings, model=model)

    reranked = update["reranked_evidence"]
    assert model.pairs == [
        ("Payments API errors; service: payments-api", "Evidence 1"),
        ("Payments API errors; service: payments-api", "Evidence 2"),
        ("Payments API errors; service: payments-api", "Evidence 3"),
    ]
    assert [item.document_id for item in reranked] == ["doc-2", "doc-3"]
    assert [item.reranker_score for item in reranked] == [0.9, 0.4]
    assert [item.reranked_rank for item in reranked] == [1, 2]
    assert [item.rank for item in reranked] == [2, 3]
    assert [item.score for item in reranked] == [0.82, 0.73]
    assert [item.chunk_id for item in reranked] == ["chunk-2", "chunk-3"]
    assert [item.point_id for item in reranked] == ["point-2", "point-3"]
    assert [item.payload["retained"] for item in reranked] == [True, True]
    assert [item.source_url for item in reranked] == [
        "https://example.test/2",
        "https://example.test/3",
    ]
    assert [item.service for item in reranked] == ["payments-api", "payments-api"]
    assert update["reranking_status"] == "succeeded"
    assert update["reranking_error_message"] is None


def test_empty_candidates_skip_reranker() -> None:
    state = create_initial_workflow_state("A query with no candidates")
    model = FakeCrossEncoder(error=AssertionError("model must not be called"))

    update = rerank_state_evidence(state, model=model)

    assert update["reranked_evidence"] == []
    assert update["reranking_status"] == "empty"
    assert update["reranking_error_message"] is None
    assert model.pairs is None


def test_reranking_failure_returns_no_evidence_and_safe_status() -> None:
    state = create_initial_workflow_state("A query with candidates")
    state["retrieved_evidence_candidates"] = [evidence(1, 0.9)]
    model = FakeCrossEncoder(error=RuntimeError("secret=do-not-copy"))

    update = rerank_state_evidence(state, model=model)

    assert update["reranked_evidence"] == []
    assert update["reranking_status"] == "failed"
    assert "RerankerError" in update["reranking_error_message"]
    assert "do-not-copy" not in update["reranking_error_message"]


def test_empty_retrieval_query_fails_without_invoking_reranker() -> None:
    state = create_initial_workflow_state("Original query")
    state["current_retrieval_query"] = " "
    state["retrieved_evidence_candidates"] = [evidence(1, 0.9)]
    model = FakeCrossEncoder(error=AssertionError("model must not be called"))

    update = rerank_state_evidence(state, model=model)

    assert update["reranked_evidence"] == []
    assert update["reranking_status"] == "failed"
    assert "query" in update["reranking_error_message"]
    assert model.pairs is None
