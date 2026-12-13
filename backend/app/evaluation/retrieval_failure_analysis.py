"""Evaluation-only diagnosis of ranking failures in paired retrieval results."""

from dataclasses import dataclass
from enum import Enum

from app.evaluation.retrieval_comparison import RetrievalComparisonCase
from app.evaluation.retrieval_relevance import RelevanceJudgment


class RetrievalFailureCategory(str, Enum):
    """Stable categories for candidate coverage and ranking errors."""

    CANDIDATE_POOL_MISS = "candidate_pool_miss"
    RELEVANT_BELOW_TOP_K = "relevant_below_top_k"
    IRRELEVANT_AHEAD_OF_RELEVANT = "irrelevant_ahead_of_relevant"


@dataclass(frozen=True, slots=True)
class RetrievalFailure:
    """One concise, traceable failure observation for a scenario and path."""

    category: RetrievalFailureCategory
    path: str
    chunk_ids: tuple[str | None, ...]
    document_ids: tuple[str, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class ScenarioRetrievalFailureAnalysis:
    """Failure findings for one comparison case; labels may be unavailable."""

    scenario_id: str
    labels_available: bool
    failures: tuple[RetrievalFailure, ...]


def _ranking_failures(
    path: str,
    judgments: tuple[RelevanceJudgment, ...],
    *,
    top_k: int,
) -> list[RetrievalFailure]:
    failures: list[RetrievalFailure] = []
    for judgment in judgments:
        if judgment.position > top_k and judgment.relevant is True:
            failures.append(
                RetrievalFailure(
                    category=RetrievalFailureCategory.RELEVANT_BELOW_TOP_K,
                    path=path,
                    chunk_ids=(judgment.chunk_id,),
                    document_ids=(judgment.document_id,)
                    if judgment.document_id is not None
                    else (),
                    detail=(
                        f"Relevant chunk at candidate-pool position {judgment.position} "
                        f"falls below top-K={top_k}."
                    ),
                )
            )

    for earlier_index, earlier in enumerate(judgments):
        if earlier.relevant is not False:
            continue
        for later in judgments[earlier_index + 1 :]:
            if later.relevant is True:
                failures.append(
                    RetrievalFailure(
                        category=RetrievalFailureCategory.IRRELEVANT_AHEAD_OF_RELEVANT,
                        path=path,
                        chunk_ids=(earlier.chunk_id, later.chunk_id),
                        document_ids=tuple(
                            dict.fromkeys(
                                document_id
                                for document_id in (earlier.document_id, later.document_id)
                                if document_id is not None
                            )
                        ),
                        detail=(
                            f"Irrelevant chunk at position {earlier.position} ranks ahead of "
                            f"relevant chunk at position {later.position}."
                        ),
                    )
                )
    return failures


def analyze_retrieval_failures(
    comparison: RetrievalComparisonCase,
    *,
    top_k: int,
) -> ScenarioRetrievalFailureAnalysis:
    """Diagnose candidate misses and ranking failures without pipeline access.

    Judgments are the projected document-level labels carried by the
    comparison result. If labels are unavailable, return no findings rather
    than inventing negative judgments or failure categories.
    """

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if comparison.relevant_document_ids is None:
        return ScenarioRetrievalFailureAnalysis(
            scenario_id=comparison.scenario_id,
            labels_available=False,
            failures=(),
        )

    relevant_documents = set(comparison.relevant_document_ids)
    candidate_documents = {
        document_id
        for path_result in (comparison.raw, comparison.reranked)
        for document_id in path_result.candidate_pool_document_ids
        if document_id is not None
    }
    failures: list[RetrievalFailure] = []
    missing = sorted(relevant_documents - candidate_documents)
    if missing:
        failures.append(
            RetrievalFailure(
                category=RetrievalFailureCategory.CANDIDATE_POOL_MISS,
                path="candidate_pool",
                chunk_ids=(),
                document_ids=tuple(missing),
                detail=f"{len(missing)} relevant document(s) are absent from the candidate pool.",
            )
        )

    failures.extend(
        _ranking_failures("raw", comparison.raw.candidate_pool_judgments, top_k=top_k)
    )
    failures.extend(
        _ranking_failures("reranked", comparison.reranked.candidate_pool_judgments, top_k=top_k)
    )
    return ScenarioRetrievalFailureAnalysis(
        scenario_id=comparison.scenario_id,
        labels_available=True,
        failures=tuple(failures),
    )
