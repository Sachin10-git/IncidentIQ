"""Evaluation-only comparison of candidate and reranked retrieval paths."""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from statistics import mean
from time import perf_counter

from app.core.config import PROJECT_ROOT, get_settings
from app.evaluation.naive_rag import (
    DEFAULT_MANIFEST_PATH,
    load_evaluation_manifest,
    load_relevant_document_ids,
)
from app.evaluation.retrieval_metrics import (
    RetrievalRankingMetrics,
    calculate_retrieval_metrics,
)
from app.evaluation.retrieval_relevance import (
    RelevanceJudgment,
    evaluate_retrieval_relevance,
)
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.evaluation import EvaluationCase, EvaluationManifest

RetrievalFunction = Callable[[str], Sequence[RetrievalResult]]
GroundTruthLoader = Callable[[EvaluationCase], Collection[str] | None]


@dataclass(frozen=True, slots=True)
class RetrievalPathCaseResult:
    """One retrieval path's ordered results and metrics for a scenario."""

    chunk_ids: tuple[str | None, ...]
    document_ids: tuple[str | None, ...]
    candidate_pool_chunk_ids: tuple[str | None, ...]
    candidate_pool_document_ids: tuple[str | None, ...]
    judgments: tuple[RelevanceJudgment, ...]
    candidate_pool_judgments: tuple[RelevanceJudgment, ...]
    latency_ms: float
    metrics: RetrievalRankingMetrics


@dataclass(frozen=True, slots=True)
class RetrievalComparisonCase:
    """Paired result for one manifest query, using shared evaluation labels."""

    scenario_id: str
    query: str
    relevant_document_ids: tuple[str, ...] | None
    raw: RetrievalPathCaseResult
    reranked: RetrievalPathCaseResult


@dataclass(frozen=True, slots=True)
class RetrievalPathAggregate:
    """Macro-averaged metrics and latency for one retrieval path."""

    mean_precision_at_k: float | None
    mean_reciprocal_rank: float | None
    mean_ndcg_at_k: float | None
    mean_latency_ms: float | None


@dataclass(frozen=True, slots=True)
class RetrievalComparisonReport:
    """Deterministic query/label comparison plus separately measured latency."""

    manifest_version: str
    top_k: int
    candidate_k: int
    cases: tuple[RetrievalComparisonCase, ...]
    raw_aggregate: RetrievalPathAggregate
    reranked_aggregate: RetrievalPathAggregate


def _path_result(
    results: Sequence[RetrievalResult],
    relevant_document_ids: Collection[str] | None,
    latency_ms: float,
    *,
    top_k: int,
) -> RetrievalPathCaseResult:
    pool_judged = evaluate_retrieval_relevance(results, relevant_document_ids)
    top_k_results = results[:top_k]
    judged = evaluate_retrieval_relevance(top_k_results, relevant_document_ids)
    return RetrievalPathCaseResult(
        chunk_ids=tuple(item.chunk_id for item in top_k_results),
        document_ids=tuple(item.document_id for item in top_k_results),
        candidate_pool_chunk_ids=tuple(item.chunk_id for item in results),
        candidate_pool_document_ids=tuple(item.document_id for item in results),
        judgments=judged.judgments,
        candidate_pool_judgments=pool_judged.judgments,
        latency_ms=latency_ms,
        metrics=calculate_retrieval_metrics(judged, k=top_k),
    )


def _aggregate(cases: Sequence[RetrievalComparisonCase], path: str) -> RetrievalPathAggregate:
    results = [getattr(case, path) for case in cases]
    metric_values = [item.metrics for item in results]

    def available_mean(values: Sequence[float | None]) -> float | None:
        selected = [value for value in values if value is not None]
        return mean(selected) if selected else None

    return RetrievalPathAggregate(
        mean_precision_at_k=available_mean([item.precision_at_k for item in metric_values]),
        mean_reciprocal_rank=available_mean([item.reciprocal_rank for item in metric_values]),
        mean_ndcg_at_k=available_mean([item.ndcg_at_k for item in metric_values]),
        mean_latency_ms=available_mean([item.latency_ms for item in results]),
    )


def compare_retrieval_paths(
    manifest: EvaluationManifest | None = None,
    *,
    top_k: int | None = None,
    candidate_k: int | None = None,
    project_root=PROJECT_ROOT,
    candidate_retriever: RetrievalFunction | None = None,
    reranked_retriever: RetrievalFunction | None = None,
    ground_truth_loader: GroundTruthLoader | None = None,
) -> RetrievalComparisonReport:
    """Compare raw candidate top-K with reranked top-K on identical cases.

    Raw retrieval fetches the same candidate pool used by reranking and judges
    its first K results. Ground-truth labels are loaded only after both
    retrieval calls, and are passed solely to the relevance evaluator.
    Retrieval latency includes each path's retrieval work (including
    cross-encoder scoring for the reranked path), but not label loading or
    metric calculation.
    """

    active_manifest = manifest or load_evaluation_manifest(DEFAULT_MANIFEST_PATH)
    settings = get_settings()
    selected_top_k = settings.RETRIEVAL_TOP_K if top_k is None else top_k
    selected_candidate_k = settings.RETRIEVAL_CANDIDATE_K if candidate_k is None else candidate_k
    if (
        isinstance(selected_top_k, bool)
        or not isinstance(selected_top_k, int)
        or selected_top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")
    if (
        isinstance(selected_candidate_k, bool)
        or not isinstance(selected_candidate_k, int)
        or selected_candidate_k < selected_top_k
    ):
        raise ValueError("candidate_k must be an integer greater than or equal to top_k.")

    if candidate_retriever is None:
        from app.retrieval.retrieval_service import retrieve_candidate_evidence

        def candidate_call(query: str) -> Sequence[RetrievalResult]:
            return retrieve_candidate_evidence(query, candidate_k=selected_candidate_k)

        selected_candidate_retriever = candidate_call
    else:
        selected_candidate_retriever = candidate_retriever

    if reranked_retriever is None:
        from app.retrieval.reranker import retrieve_reranked_evidence

        def reranked_call(query: str) -> Sequence[RetrievalResult]:
            return retrieve_reranked_evidence(
                query,
                top_k=selected_candidate_k,
                candidate_k=selected_candidate_k,
            )

        selected_reranked_retriever = reranked_call
    else:
        selected_reranked_retriever = reranked_retriever

    cases: list[RetrievalComparisonCase] = []
    for case in active_manifest.cases:
        raw_start = perf_counter()
        raw_pool = list(selected_candidate_retriever(case.query))
        raw_latency_ms = (perf_counter() - raw_start) * 1000

        reranked_start = perf_counter()
        reranked_results = list(selected_reranked_retriever(case.query))
        reranked_latency_ms = (perf_counter() - reranked_start) * 1000

        labels = (
            ground_truth_loader(case)
            if ground_truth_loader is not None
            else load_relevant_document_ids(case, project_root=project_root)
        )
        label_tuple = tuple(dict.fromkeys(labels)) if labels is not None else None
        cases.append(
            RetrievalComparisonCase(
                scenario_id=case.scenario_id,
                query=case.query,
                relevant_document_ids=label_tuple,
                raw=_path_result(
                    raw_pool,
                    labels,
                    raw_latency_ms,
                    top_k=selected_top_k,
                ),
                reranked=_path_result(
                    reranked_results,
                    labels,
                    reranked_latency_ms,
                    top_k=selected_top_k,
                ),
            )
        )

    frozen_cases = tuple(cases)
    return RetrievalComparisonReport(
        manifest_version=active_manifest.manifest_version,
        top_k=selected_top_k,
        candidate_k=selected_candidate_k,
        cases=frozen_cases,
        raw_aggregate=_aggregate(frozen_cases, "raw"),
        reranked_aggregate=_aggregate(frozen_cases, "reranked"),
    )
