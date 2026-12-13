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
