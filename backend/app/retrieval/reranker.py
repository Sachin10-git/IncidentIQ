"""Optional CrossEncoder reranking for retrieved incident evidence."""

import math
from collections.abc import Sequence
from dataclasses import replace
from threading import Lock
from typing import Any

from sentence_transformers import CrossEncoder

from app.core.config import Settings, get_settings
from app.retrieval.retrieval_verifier import RetrievalResult

_models: dict[str, CrossEncoder] = {}
_model_lock = Lock()
_MAX_CROSS_ENCODER_SEQUENCE_LENGTH = 512


class RerankerError(RuntimeError):
    """Raised when the reranker cannot load or score candidates safely."""


def _enforce_model_max_length(model: CrossEncoder) -> CrossEncoder:
    """Apply the configured sequence cap to newly loaded and cached models."""

    try:
        if model.max_length != _MAX_CROSS_ENCODER_SEQUENCE_LENGTH:
            model.max_length = _MAX_CROSS_ENCODER_SEQUENCE_LENGTH
    except Exception as exc:
        raise RerankerError("Could not enforce reranker tokenizer maximum length.") from exc
    if model.max_length != _MAX_CROSS_ENCODER_SEQUENCE_LENGTH:
        raise RerankerError("Reranker tokenizer maximum length was not applied.")
    return model


def get_reranker_model(
    model_name: str | None = None,
    *,
    settings: Settings | None = None,
) -> CrossEncoder:
    """Load each configured CrossEncoder once, on CPU, when first requested."""

    active_settings = settings or get_settings()
    selected_name = model_name or active_settings.RERANKER_MODEL
    if not isinstance(selected_name, str) or not selected_name.strip():
        raise RerankerError("Reranker model name must be a non-empty string.")

    cached = _models.get(selected_name)
    if cached is not None:
        return _enforce_model_max_length(cached)

    with _model_lock:
        cached = _models.get(selected_name)
        if cached is not None:
            return _enforce_model_max_length(cached)
        try:
            model = CrossEncoder(
                selected_name,
                device="cpu",
                max_length=_MAX_CROSS_ENCODER_SEQUENCE_LENGTH,
            )
        except Exception as exc:
            raise RerankerError(
                f"Could not load reranker model '{selected_name}'."
            ) from exc
        model = _enforce_model_max_length(model)
        _models[selected_name] = model
        return model


def rerank_evidence(
    query: str,
    candidates: Sequence[RetrievalResult],
    *,
    top_k: int = 5,
    model: Any | None = None,
    settings: Settings | None = None,
) -> list[RetrievalResult]:
    """Score query/evidence-text pairs and return a stable reranked prefix.

    Original Qdrant rank and cosine score remain unchanged. Reranker score and
    reranked position are carried in their own optional result fields.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query text must not be empty or whitespace-only.")
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise ValueError("candidates must be a sequence of retrieval results.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if any(not isinstance(item, RetrievalResult) for item in candidates):
        raise ValueError("Each candidate must be a RetrievalResult.")
    if not candidates:
        return []

    active_model = model or get_reranker_model(settings=settings)
    pairs = [(query, candidate.text) for candidate in candidates]
    try:
        raw_scores = active_model.predict(pairs, show_progress_bar=False)
        scores = list(raw_scores)
    except Exception as exc:
        raise RerankerError("Could not score retrieved evidence candidates.") from exc

    if len(scores) != len(candidates):
        raise RerankerError(
            f"Reranker returned {len(scores)} scores for {len(candidates)} candidates."
        )
    try:
        normalized_scores = [float(score) for score in scores]
    except (TypeError, ValueError, OverflowError) as exc:
        raise RerankerError("Reranker returned a non-numeric score.") from exc
    if not all(math.isfinite(score) for score in normalized_scores):
        raise RerankerError("Reranker returned a non-finite score.")

    ranked = sorted(
        zip(candidates, normalized_scores, strict=True),
        key=lambda pair: -pair[1],
    )
    return [
        replace(
            candidate,
            reranker_score=score,
            reranked_rank=rank,
        )
        for rank, (candidate, score) in enumerate(ranked[:top_k], start=1)
    ]


def retrieve_reranked_evidence(
    query: str,
    *,
    client: Any | None = None,
    top_k: int | None = None,
    candidate_k: int | None = None,
    collection_name: str | None = None,
    settings: Settings | None = None,
    model: Any | None = None,
) -> list[RetrievalResult]:
    """Retrieve a configurable candidate pool, then rerank to final top-K.

    This function is opt-in and leaves Phase 2 ``retrieve_evidence`` behavior
    unchanged. Retrieval remains read-only through the existing Qdrant service.
    """

    from app.retrieval.qdrant_store import COLLECTION_NAME
    from app.retrieval.retrieval_service import retrieve_candidate_evidence

    active_settings = settings or get_settings()
    final_top_k = active_settings.RETRIEVAL_TOP_K if top_k is None else top_k
    pool_size = active_settings.RETRIEVAL_CANDIDATE_K if candidate_k is None else candidate_k
    if isinstance(final_top_k, bool) or not isinstance(final_top_k, int) or final_top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size <= 0:
        raise ValueError("candidate_k must be a positive integer.")
    if pool_size < final_top_k:
        raise ValueError("candidate_k must be greater than or equal to top_k.")

    candidates = retrieve_candidate_evidence(
        query,
        client=client,
        candidate_k=pool_size,
        collection_name=collection_name or COLLECTION_NAME,
        settings=active_settings,
    )
    return rerank_evidence(
        query,
        candidates,
        top_k=final_top_k,
        model=model,
        settings=active_settings,
    )
