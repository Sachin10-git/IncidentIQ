"""Tests for projected document-level chunk relevance judgments."""

from dataclasses import replace

import pytest
from app.evaluation.retrieval_relevance import evaluate_retrieval_relevance
from app.retrieval.retrieval_verifier import RetrievalResult


def result(
    chunk_id: str | None,
    rank: int,
    *,
    document_id: str | None = None,
    reranked_rank: int | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        score=0.9 - rank / 100,
        point_id=f"point-{rank}",
        payload={"chunk_id": chunk_id},
        document_id=document_id or f"doc-{rank}",
        chunk_id=chunk_id,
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


def test_raw_results_project_relevant_documents_to_each_chunk_in_order() -> None:
    raw_results = [result("chunk-a", 1), result("chunk-b", 2), result("chunk-c", 3)]

    evaluation = evaluate_retrieval_relevance(raw_results, {"doc-2", "doc-3"})

    assert evaluation.labels_available is True
    assert evaluation.relevant_document_count == 2
    assert evaluation.judgment_basis == "document_label_projected_to_chunks"
    assert [(item.position, item.chunk_id, item.relevant) for item in evaluation.judgments] == [
        (1, "chunk-a", False),
        (2, "chunk-b", True),
        (3, "chunk-c", True),
    ]
    assert [item.qdrant_rank for item in evaluation.judgments] == [1, 2, 3]
    assert [item.reranked_rank for item in evaluation.judgments] == [None, None, None]


def test_reranked_results_keep_supplied_order_and_original_qdrant_rank() -> None:
    reranked = [
        result("chunk-c", 3, reranked_rank=1),
        result("chunk-a", 1, reranked_rank=2),
        result("chunk-b", 2, reranked_rank=3),
    ]

    evaluation = evaluate_retrieval_relevance(reranked, {"doc-1", "doc-3"})

    assert [item.position for item in evaluation.judgments] == [1, 2, 3]
    assert [item.chunk_id for item in evaluation.judgments] == ["chunk-c", "chunk-a", "chunk-b"]
    assert [item.relevant for item in evaluation.judgments] == [True, True, False]
    assert [item.qdrant_rank for item in evaluation.judgments] == [3, 1, 2]
    assert [item.reranked_rank for item in evaluation.judgments] == [1, 2, 3]


def test_missing_document_labels_are_not_misreported_as_all_irrelevant() -> None:
    evaluation = evaluate_retrieval_relevance([result("chunk-a", 1)], None)

    assert evaluation.labels_available is False
    assert evaluation.relevant_document_count is None
    assert [item.relevant for item in evaluation.judgments] == [None]


def test_empty_retrieval_returns_empty_judgments_with_available_labels() -> None:
    evaluation = evaluate_retrieval_relevance([], {"doc-1"})

    assert evaluation.labels_available is True
    assert evaluation.judgments == ()


def test_empty_document_labels_are_a_valid_all_negative_label_set() -> None:
    evaluation = evaluate_retrieval_relevance([result("chunk-a", 1)], set())

    assert evaluation.labels_available is True
    assert evaluation.relevant_document_count == 0
    assert [item.relevant for item in evaluation.judgments] == [False]


def test_relevant_parent_document_marks_multiple_chunks_relevant() -> None:
    retrieved = [
        result("chunk-a-0", 1, document_id="doc-relevant"),
        result("chunk-a-1", 2, document_id="doc-relevant"),
    ]

    evaluation = evaluate_retrieval_relevance(retrieved, {"doc-relevant"})

    assert [item.chunk_id for item in evaluation.judgments] == ["chunk-a-0", "chunk-a-1"]
    assert [item.relevant for item in evaluation.judgments] == [True, True]


def test_missing_document_id_is_not_a_match() -> None:
    missing_document = replace(result("chunk-a", 1), document_id=None)
    evaluation = evaluate_retrieval_relevance([missing_document], {"doc-1"})

    assert evaluation.judgments[0].chunk_id == "chunk-a"
    assert evaluation.judgments[0].relevant is False


@pytest.mark.parametrize("labels", ["doc-1", [" "]])
def test_invalid_label_inputs_are_rejected(labels) -> None:
    with pytest.raises(ValueError):
        evaluate_retrieval_relevance([result("chunk-a", 1)], labels)

