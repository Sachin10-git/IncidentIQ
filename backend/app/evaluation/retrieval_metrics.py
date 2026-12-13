"""Ranking metrics over evaluation-only projected relevance judgments."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from app.evaluation.retrieval_relevance import RetrievalRelevanceEvaluation


@dataclass(frozen=True, slots=True)
class RetrievalRankingMetrics:
    """Single-query ranking metrics; values are unavailable without labels."""

    precision_at_k: float | None
    reciprocal_rank: float | None
    ndcg_at_k: float | None


def calculate_retrieval_metrics(
    evaluation: RetrievalRelevanceEvaluation,
    *,
    k: int = 5,
) -> RetrievalRankingMetrics:
    """Calculate P@K, reciprocal rank, and binary nDCG@K in judgment order.

    Precision@K uses K as its denominator, including when fewer than K results
    were retrieved. nDCG's ideal ranking is formed from the available binary
    chunk judgments. These judgments may be projected from document labels and
    do not imply independently annotated chunk relevance.
    """

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")
    if not isinstance(evaluation, RetrievalRelevanceEvaluation):
        raise ValueError("evaluation must be a RetrievalRelevanceEvaluation.")
    if not evaluation.labels_available:
        return RetrievalRankingMetrics(None, None, None)

    relevant = [item.relevant is True for item in evaluation.judgments]
    top_k = relevant[:k]
    precision = sum(top_k) / k
    first_relevant = next((index for index, value in enumerate(relevant, start=1) if value), None)
    reciprocal_rank = 1 / first_relevant if first_relevant is not None else 0.0

    dcg = sum(
        1 / math.log2(position + 1)
        for position, is_relevant in enumerate(top_k, start=1)
        if is_relevant
    )
    ideal_relevant_count = min(sum(relevant), k)
    ideal_dcg = sum(
        1 / math.log2(position + 1) for position in range(1, ideal_relevant_count + 1)
    )
    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0
    return RetrievalRankingMetrics(precision, reciprocal_rank, ndcg)


def mean_reciprocal_rank(
    evaluations: Sequence[RetrievalRelevanceEvaluation],
) -> float | None:
    """Average per-query reciprocal rank, excluding cases with missing labels.

    A labeled query with no relevant result contributes zero. If no supplied
    query has labels, return ``None`` rather than implying a zero score.
    """

    if isinstance(evaluations, (str, bytes)) or not isinstance(evaluations, Sequence):
        raise ValueError("evaluations must be a sequence of relevance evaluations.")
    available = [
        calculate_retrieval_metrics(evaluation).reciprocal_rank
        for evaluation in evaluations
        if evaluation.labels_available
    ]
    if not available:
        return None
    return sum(value for value in available if value is not None) / len(available)
