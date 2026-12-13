"""Reusable read-only retrieval service for incident evidence."""

from collections.abc import Sequence

from qdrant_client import QdrantClient

from app.core.config import Settings, get_settings
from app.retrieval.qdrant_store import COLLECTION_NAME
from app.retrieval.retrieval_verifier import RetrievalResult, retrieve


def retrieve_evidence(
    query: str,
    *,
    client: QdrantClient | None = None,
    top_k: int | None = None,
    collection_name: str = COLLECTION_NAME,
    settings: Settings | None = None,
    query_embedding: Sequence[float] | None = None,
) -> list[RetrievalResult]:
    """Return ranked evidence from Qdrant without modifying stored data.

    The existing verification retrieval path owns collection validation,
    Qdrant client lifecycle, and the read-only search operation. Standalone
    callers may let it embed the query; an orchestrator can pass a previously
    computed vector to avoid embedding the same query twice.
    """

    active_settings = settings or get_settings()
    effective_top_k = active_settings.RETRIEVAL_TOP_K if top_k is None else top_k
    return retrieve(
        query,
        client=client,
        top_k=effective_top_k,
        collection_name=collection_name,
        query_embedding=query_embedding,
    )


def retrieve_candidate_evidence(
    query: str,
    *,
    client: QdrantClient | None = None,
    candidate_k: int | None = None,
    collection_name: str = COLLECTION_NAME,
    settings: Settings | None = None,
    query_embedding: Sequence[float] | None = None,
) -> list[RetrievalResult]:
    """Fetch the initial Qdrant candidate pool without invoking a reranker.

    Candidate-pool size is independent of the final ``RETRIEVAL_TOP_K``. Results
    retain Qdrant order, original ranks, scores, text, and source metadata.
    """

    active_settings = settings or get_settings()
    pool_size = active_settings.RETRIEVAL_CANDIDATE_K if candidate_k is None else candidate_k
    if isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size <= 0:
        raise ValueError("candidate_k must be a positive integer.")

    return retrieve_evidence(
        query,
        client=client,
        top_k=pool_size,
        collection_name=collection_name,
        settings=active_settings,
        query_embedding=query_embedding,
    )
