"""Evaluation-only binary relevance judgments for retrieved evidence chunks.

Call this after retrieval (or after reranking) and supply labels from the
evaluation layer. Labels are deliberately not read or consumed by retrieval,
prompt construction, or generation.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from app.retrieval.retrieval_verifier import RetrievalResult


@dataclass(frozen=True, slots=True)
class RelevanceJudgment:
    """Projected document relevance for a chunk at its result-order position."""

    position: int
    chunk_id: str | None
    document_id: str | None
    relevant: bool | None
    qdrant_rank: int
    reranked_rank: int | None


@dataclass(frozen=True, slots=True)
class RetrievalRelevanceEvaluation:
    """Ordered judgments projected from document labels to retrieved chunks."""

    labels_available: bool
    relevant_document_count: int | None
    judgment_basis: str
    judgments: tuple[RelevanceJudgment, ...]


def evaluate_retrieval_relevance(
    retrieved: Sequence[RetrievalResult],
    relevant_document_ids: Collection[str] | None,
) -> RetrievalRelevanceEvaluation:
    """Project document-level ground-truth labels onto retrieved chunks.

    ``retrieved`` may be raw Qdrant results or reranked results; their supplied
    sequence order is authoritative. Original Qdrant rank and optional reranked
    rank remain separately visible. Each chunk is judged using its parent
    ``document_id``. These are projected document-level judgments, not
    independently annotated chunk relevance. ``None`` labels mean unavailable
    ground truth, while an empty collection is a valid all-negative label set.
    """

    if isinstance(retrieved, (str, bytes)) or not isinstance(retrieved, Sequence):
        raise ValueError("retrieved must be a sequence of RetrievalResult values.")
    if any(not isinstance(item, RetrievalResult) for item in retrieved):
        raise ValueError("Each retrieved item must be a RetrievalResult.")

    if relevant_document_ids is None:
        labels: set[str] | None = None
    else:
        if isinstance(relevant_document_ids, (str, bytes)) or not isinstance(
            relevant_document_ids, Collection
        ):
            raise ValueError("relevant_document_ids must be a collection of document IDs or None.")
        if any(
            not isinstance(value, str) or not value.strip() for value in relevant_document_ids
        ):
            raise ValueError("Relevant document IDs must be non-empty strings.")
        labels = set(relevant_document_ids)

    judgments = tuple(
        RelevanceJudgment(
            position=position,
            chunk_id=result.chunk_id,
            document_id=result.document_id,
            relevant=(
                None
                if labels is None
                else result.document_id is not None and result.document_id in labels
            ),
            qdrant_rank=result.rank,
            reranked_rank=result.reranked_rank,
        )
        for position, result in enumerate(retrieved, start=1)
    )
    return RetrievalRelevanceEvaluation(
        labels_available=labels is not None,
        relevant_document_count=len(labels) if labels is not None else None,
        judgment_basis="document_label_projected_to_chunks",
        judgments=judgments,
    )
