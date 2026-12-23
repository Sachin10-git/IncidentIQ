"""Reusable read-only retrieval service for incident evidence."""

from collections.abc import MutableMapping, Sequence

from qdrant_client import QdrantClient

from app.core.config import Settings, get_settings
from app.retrieval.qdrant_store import COLLECTION_NAME, create_qdrant_client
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
    service: str | None = None,
    component: str | None = None,
    pass_counts: MutableMapping[str, bool | int | None] | None = None,
) -> list[RetrievalResult]:
    """Fetch service-first, component-second candidates and globally fill.

    Candidate-pool size is independent of the final ``RETRIEVAL_TOP_K``. Results
    retain Qdrant score, payload, text, and source metadata. Service and
    component matches lead in that order; a global read-only pass fills any
    remaining capacity. One embedding is reused across all passes.
    """

    active_settings = settings or get_settings()
    pool_size = active_settings.RETRIEVAL_CANDIDATE_K if candidate_k is None else candidate_k
    if isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size <= 0:
        raise ValueError("candidate_k must be a positive integer.")

    if service is not None and not isinstance(service, str):
        raise ValueError("service must be text or None.")
    if component is not None and not isinstance(component, str):
        raise ValueError("component must be text or None.")
    service = service.strip() if service and service.strip() else None
    component = component.strip() if component and component.strip() else None

    counts: dict[str, bool | int | None] = {
        "service_pass_ran": False,
        "service_pass_candidate_count": 0,
        "component_pass_ran": False,
        "component_pass_candidate_count": 0,
        "global_fallback_pass_ran": False,
        "global_fallback_candidate_count": 0,
        "unique_merged_candidate_count": 0,
    }
    if pass_counts is not None:
        pass_counts.update(counts)

    selected_client = client or create_qdrant_client()
    owns_client = client is None
    try:
        if query_embedding is None:
            # Reuse the same embedder and validation path as ordinary retrieval.
            from app.retrieval.retrieval_verifier import embed_query

            embedding = embed_query(query)
        else:
            embedding = query_embedding

        service_results: list[RetrievalResult] = []
        component_results: list[RetrievalResult] = []
        if service is not None:
            counts["service_pass_ran"] = True
            counts["service_pass_candidate_count"] = None
            if pass_counts is not None:
                pass_counts.update(counts)
            service_results = retrieve(
                query,
                client=selected_client,
                top_k=pool_size,
                collection_name=collection_name,
                query_embedding=embedding,
                service=service,
            )
            counts["service_pass_candidate_count"] = len(service_results)
            if pass_counts is not None:
                pass_counts.update(counts)

        if component is not None:
            counts["component_pass_ran"] = True
            counts["component_pass_candidate_count"] = None
            if pass_counts is not None:
                pass_counts.update(counts)
            component_results = retrieve(
                query,
                client=selected_client,
                top_k=pool_size,
                collection_name=collection_name,
                query_embedding=embedding,
                component=component,
            )
            counts["component_pass_candidate_count"] = len(component_results)
            if pass_counts is not None:
                pass_counts.update(counts)

        merged: list[RetrievalResult] = []
        seen_chunks: set[str] = set()
        seen_points: set[str] = set()

        def merge_pass(results: Sequence[RetrievalResult]) -> None:
            for result in results:
                if len(merged) >= pool_size:
                    return
                if result.chunk_id in seen_chunks or result.point_id in seen_points:
                    continue
                merged.append(result)
                if result.chunk_id is not None:
                    seen_chunks.add(result.chunk_id)
                seen_points.add(result.point_id)
                if len(merged) >= pool_size:
                    break

        merge_pass(service_results)
        merge_pass(component_results)
        if len(merged) < pool_size:
            counts["global_fallback_pass_ran"] = True
            counts["global_fallback_candidate_count"] = None
            if pass_counts is not None:
                pass_counts.update(counts)
            global_results = retrieve(
                query,
                client=selected_client,
                top_k=pool_size,
                collection_name=collection_name,
                query_embedding=embedding,
            )
            counts["global_fallback_candidate_count"] = len(global_results)
            merge_pass(global_results)

        counts["unique_merged_candidate_count"] = len(merged)
        if pass_counts is not None:
            pass_counts.update(counts)
        return merged
    finally:
        if owns_client:
            selected_client.close()
