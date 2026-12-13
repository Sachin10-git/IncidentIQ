"""Hand-calculated tests for Phase 3 ranking metrics."""

import math

import pytest
from app.evaluation.retrieval_metrics import (
    calculate_retrieval_metrics,
    mean_reciprocal_rank,
)
from app.evaluation.retrieval_relevance import evaluate_retrieval_relevance
from app.retrieval.retrieval_verifier import RetrievalResult


def result(rank: int, *, relevant: bool, reranked_rank: int | None = None) -> RetrievalResult:
    document_id = "relevant-doc" if relevant else f"other-doc-{rank}"
    return RetrievalResult(
        rank=rank,
        score=0.9 - rank / 100,
        point_id=f"point-{rank}",
        payload={},
        document_id=document_id,
        chunk_id=f"chunk-{rank}",
        source_type="synthetic",
        service=None,
        component=None,
        environment=None,
        text=f"evidence {rank}",
        source_name=None,
        source_url=None,
        version=None,
        document_type=None,
        scenario_id="INC-001",
        reranker_score=0.8 if reranked_rank else None,
        reranked_rank=reranked_rank,
    )


def evaluation(relevance: list[bool], *, reranked: bool = False):
    results = [
        result(index, relevant=is_relevant, reranked_rank=index if reranked else None)
        for index, is_relevant in enumerate(relevance, start=1)
    ]
    return evaluate_retrieval_relevance(results, {"relevant-doc"})


def test_metrics_match_hand_calculated_values_for_raw_order() -> None:
    # Relevance [0, 1, 1]: P@2 = 1/2; RR = 1/2.
    # DCG@3 = 1/log2(3) + 1/log2(4); IDCG@3 = 1 + 1/log2(3).
    metrics = calculate_retrieval_metrics(evaluation([False, True, True]), k=2)

    assert metrics.precision_at_k == pytest.approx(0.5)
    assert metrics.reciprocal_rank == pytest.approx(0.5)
    assert metrics.ndcg_at_k == pytest.approx(
        (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    )


def test_metrics_follow_reranked_order() -> None:
    # The reranked sequence places the relevant item first, regardless of its
    # original Qdrant position retained on the result.
    results = [
        result(3, relevant=True, reranked_rank=1),
        result(1, relevant=False, reranked_rank=2),
        result(2, relevant=True, reranked_rank=3),
    ]
    judged = evaluate_retrieval_relevance(results, {"relevant-doc"})
    metrics = calculate_retrieval_metrics(judged, k=2)

    assert metrics.precision_at_k == pytest.approx(0.5)
    assert metrics.reciprocal_rank == pytest.approx(1.0)
    assert metrics.ndcg_at_k == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_empty_results_with_labels_return_zero_metrics() -> None:
    judged = evaluate_retrieval_relevance([], {"relevant-doc"})

    assert calculate_retrieval_metrics(judged, k=5).precision_at_k == 0.0
    assert calculate_retrieval_metrics(judged, k=5).reciprocal_rank == 0.0
    assert calculate_retrieval_metrics(judged, k=5).ndcg_at_k == 0.0


def test_no_relevant_results_return_zero_metrics() -> None:
    judged = evaluation([False, False, False])
    metrics = calculate_retrieval_metrics(judged, k=2)

    assert metrics.precision_at_k == 0.0
    assert metrics.reciprocal_rank == 0.0
    assert metrics.ndcg_at_k == 0.0


def test_precision_uses_k_denominator_when_fewer_results_are_returned() -> None:
    metrics = calculate_retrieval_metrics(evaluation([True]), k=4)

    assert metrics.precision_at_k == pytest.approx(0.25)
    assert metrics.reciprocal_rank == 1.0
    assert metrics.ndcg_at_k == 1.0


def test_missing_labels_return_unavailable_metrics_and_are_excluded_from_mrr() -> None:
    missing = evaluate_retrieval_relevance([], None)
    labeled = evaluation([False, True])

    metrics = calculate_retrieval_metrics(missing)
    assert metrics.precision_at_k is None
    assert metrics.reciprocal_rank is None
    assert metrics.ndcg_at_k is None
    assert mean_reciprocal_rank([missing, labeled]) == pytest.approx(0.5)
    assert mean_reciprocal_rank([missing]) is None


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_k_must_be_a_positive_integer(k) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        calculate_retrieval_metrics(evaluation([True]), k=k)

