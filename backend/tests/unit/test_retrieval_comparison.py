"""Tests for isolated raw-versus-reranked retrieval evaluation."""

import math

import pytest
from app.evaluation.naive_rag import load_evaluation_manifest
from app.evaluation.retrieval_comparison import compare_retrieval_paths
from app.retrieval.retrieval_verifier import RetrievalResult


def result(document_id: str, index: int, *, reranked_rank: int | None = None):
    return RetrievalResult(
        rank=index,
        score=0.9 - index / 100,
        point_id=f"point-{document_id}-{index}",
        payload={},
        document_id=document_id,
        chunk_id=f"chunk-{document_id}-{index}",
        source_type="synthetic",
        service=None,
        component=None,
        environment=None,
        text=f"evidence {document_id}",
        source_name=None,
        source_url=None,
        version=None,
        document_type=None,
        scenario_id="INC-001",
        reranker_score=0.8 if reranked_rank else None,
        reranked_rank=reranked_rank,
    )


def test_compares_identical_manifest_queries_with_shared_post_retrieval_labels() -> None:
    manifest = load_evaluation_manifest()
    events = []
    candidate_queries = []
    reranked_queries = []

    def candidate(query):
        candidate_queries.append(query)
        events.append(("candidate", query))
        scenario = manifest.cases[candidate_queries.index(query)].scenario_id
        return [
            result(f"other-{scenario}", 1),
            result(f"relevant-{scenario}", 2),
            result(f"tail-{scenario}", 3),
        ]

    def reranked(query):
        reranked_queries.append(query)
        events.append(("reranked", query))
        scenario = manifest.cases[reranked_queries.index(query)].scenario_id
        return [
            result(f"relevant-{scenario}", 2, reranked_rank=1),
            result(f"other-{scenario}", 1, reranked_rank=2),
        ]

    def labels(case):
        events.append(("labels", case.query))
        return {f"relevant-{case.scenario_id}"}

    report = compare_retrieval_paths(
        manifest,
        top_k=2,
        candidate_k=3,
        candidate_retriever=candidate,
        reranked_retriever=reranked,
        ground_truth_loader=labels,
    )

    assert candidate_queries == [case.query for case in manifest.cases]
    assert reranked_queries == candidate_queries
    assert len(report.cases) == 6
    assert all(case.raw.document_ids[0].startswith("other-") for case in report.cases)
    assert all(case.reranked.document_ids[0].startswith("relevant-") for case in report.cases)
    assert all(
        case.relevant_document_ids == (f"relevant-{case.scenario_id}",)
        for case in report.cases
    )
    assert all(case.raw.latency_ms >= 0 for case in report.cases)
    assert all(case.reranked.latency_ms >= 0 for case in report.cases)

    # Ground-truth labels are read after both retrieval calls for each query.
    assert events[:3] == [
        ("candidate", manifest.cases[0].query),
        ("reranked", manifest.cases[0].query),
        ("labels", manifest.cases[0].query),
    ]
    raw = report.cases[0].raw.metrics
    reranked_result = report.cases[0].reranked.metrics
    assert raw.precision_at_k == pytest.approx(0.5)
    assert raw.reciprocal_rank == pytest.approx(0.5)
    assert raw.ndcg_at_k == pytest.approx(1 / math.log2(3))
    assert reranked_result.precision_at_k == pytest.approx(0.5)
    assert reranked_result.reciprocal_rank == pytest.approx(1.0)
    assert reranked_result.ndcg_at_k == pytest.approx(1.0)
    assert report.raw_aggregate.mean_reciprocal_rank == pytest.approx(0.5)
    assert report.reranked_aggregate.mean_reciprocal_rank == pytest.approx(1.0)


def test_missing_labels_remain_unavailable_for_both_paths() -> None:
    manifest = load_evaluation_manifest()

    def empty(_query):
        return []

    report = compare_retrieval_paths(
        manifest,
        top_k=2,
        candidate_k=2,
        candidate_retriever=empty,
        reranked_retriever=empty,
        ground_truth_loader=lambda _case: None,
    )

    assert report.cases[0].relevant_document_ids is None
    assert report.cases[0].raw.metrics.precision_at_k is None
    assert report.cases[0].reranked.metrics.ndcg_at_k is None
    assert report.raw_aggregate.mean_precision_at_k is None


@pytest.mark.parametrize("top_k,candidate_k", [(0, 2), (3, 2), (1, True)])
def test_invalid_comparison_limits_are_rejected(top_k, candidate_k) -> None:
    with pytest.raises(ValueError):
        compare_retrieval_paths(
            top_k=top_k,
            candidate_k=candidate_k,
            candidate_retriever=lambda _query: [],
            reranked_retriever=lambda _query: [],
            ground_truth_loader=lambda _case: None,
        )
