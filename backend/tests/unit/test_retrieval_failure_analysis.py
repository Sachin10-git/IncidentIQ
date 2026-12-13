"""Synthetic tests for evaluation-only retrieval failure analysis."""

from collections import Counter

import pytest
from app.evaluation.naive_rag import load_evaluation_manifest
from app.evaluation.retrieval_comparison import compare_retrieval_paths
from app.evaluation.retrieval_failure_analysis import (
    RetrievalFailureCategory,
    analyze_retrieval_failures,
)
from app.retrieval.retrieval_verifier import RetrievalResult


def result(document_id: str, chunk_id: str, rank: int, reranked_rank: int | None = None):
    return RetrievalResult(
        rank=rank,
        score=0.9 - rank / 100,
        point_id=f"point-{chunk_id}",
        payload={},
        document_id=document_id,
        chunk_id=chunk_id,
        source_type="synthetic",
        service=None,
        component=None,
        environment=None,
        text=f"evidence {chunk_id}",
        source_name=None,
        source_url=None,
        version=None,
        document_type=None,
        scenario_id="INC-001",
        reranker_score=0.8 if reranked_rank else None,
        reranked_rank=reranked_rank,
    )


def comparison_with_labels(labels):
    manifest = load_evaluation_manifest()
    raw_pool = [
        result("irrelevant-a", "chunk-ia", 1),
        result("relevant-a", "chunk-ra", 2),
        result("irrelevant-b", "chunk-ib", 3),
        result("relevant-b", "chunk-rb", 4),
    ]
    reranked_pool = [
        result("relevant-a", "chunk-ra", 2, reranked_rank=1),
        result("irrelevant-a", "chunk-ia", 1, reranked_rank=2),
        result("relevant-b", "chunk-rb", 4, reranked_rank=3),
        result("irrelevant-b", "chunk-ib", 3, reranked_rank=4),
    ]
    report = compare_retrieval_paths(
        manifest,
        top_k=2,
        candidate_k=4,
        candidate_retriever=lambda _query: raw_pool,
        reranked_retriever=lambda _query: reranked_pool,
        ground_truth_loader=lambda _case: labels,
    )
    return report.cases[0]


def test_reports_candidate_miss_below_top_k_and_irrelevant_ahead_per_path() -> None:
    comparison = comparison_with_labels({"relevant-a", "relevant-b", "relevant-missing"})

    analysis = analyze_retrieval_failures(comparison, top_k=2)

    assert analysis.labels_available is True
    counts = Counter(failure.category for failure in analysis.failures)
    assert counts[RetrievalFailureCategory.CANDIDATE_POOL_MISS] == 1
    assert counts[RetrievalFailureCategory.RELEVANT_BELOW_TOP_K] == 2
    assert counts[RetrievalFailureCategory.IRRELEVANT_AHEAD_OF_RELEVANT] == 4

    candidate_miss = next(
        failure
        for failure in analysis.failures
        if failure.category is RetrievalFailureCategory.CANDIDATE_POOL_MISS
    )
    assert candidate_miss.path == "candidate_pool"
    assert candidate_miss.document_ids == ("relevant-missing",)

    below_top_k = [
        failure
        for failure in analysis.failures
        if failure.category is RetrievalFailureCategory.RELEVANT_BELOW_TOP_K
    ]
    assert {failure.path for failure in below_top_k} == {"raw", "reranked"}
    assert all(failure.chunk_ids == ("chunk-rb",) for failure in below_top_k)
    assert all("below top-K=2" in failure.detail for failure in below_top_k)

    outranking = [
        failure
        for failure in analysis.failures
        if failure.category is RetrievalFailureCategory.IRRELEVANT_AHEAD_OF_RELEVANT
    ]
    assert Counter(failure.path for failure in outranking) == {"raw": 3, "reranked": 1}
    assert all(len(failure.chunk_ids) == 2 for failure in outranking)


def test_missing_labels_produce_no_failure_classifications() -> None:
    comparison = comparison_with_labels(None)

    analysis = analyze_retrieval_failures(comparison, top_k=2)

    assert analysis.labels_available is False
    assert analysis.failures == ()


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_failure_analysis_requires_positive_integer_top_k(top_k) -> None:
    comparison = comparison_with_labels({"relevant-a"})

    with pytest.raises(ValueError, match="positive integer"):
        analyze_retrieval_failures(comparison, top_k=top_k)

