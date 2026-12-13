"""Read-only retrieval verification against the local IncidentIQ Qdrant collection."""

from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import ScoredPoint
from qdrant_client.models import Distance

from app.ingestion.embedder import EMBEDDING_DIMENSION, generate_embedding
from app.retrieval.qdrant_store import (
    COLLECTION_NAME,
    QdrantConnectionError,
    create_qdrant_client,
)


class RetrievalVerificationError(RuntimeError):
    """Raised when retrieval verification cannot be completed safely."""


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """One validated retrieval result."""

    rank: int
    score: float
    point_id: str
    payload: dict[str, Any]
    document_id: str | None
    chunk_id: str | None
    source_type: str | None
    service: str | None
    component: str | None
    environment: str | None


def validate_collection(
    client: QdrantClient,
    *,
    collection_name: str = COLLECTION_NAME,
) -> tuple[int, int]:
    """Verify collection existence, dimension, cosine distance and point count."""

    try:
        if not client.collection_exists(collection_name):
            raise RetrievalVerificationError(f"Collection '{collection_name}' does not exist.")
        info = client.get_collection(collection_name)
    except RetrievalVerificationError:
        raise
    except Exception as exc:
        raise QdrantConnectionError(
            f"Could not inspect Qdrant collection '{collection_name}': {exc}"
        ) from exc

    vectors_config = info.config.params.vectors
    if isinstance(vectors_config, dict):
        raise RetrievalVerificationError(
            f"Collection '{collection_name}' uses named vector configuration."
        )
    if getattr(vectors_config, "size", None) != EMBEDDING_DIMENSION:
        raise RetrievalVerificationError(
            f"Collection '{collection_name}' dimension is "
            f"{getattr(vectors_config, 'size', None)}; expected {EMBEDDING_DIMENSION}"
        )
    if getattr(vectors_config, "distance", None) != Distance.COSINE:
        raise RetrievalVerificationError(
            f"Collection '{collection_name}' distance is "
            f"{getattr(vectors_config, 'distance', None)}; expected COSINE"
        )

    return info.points_count, EMBEDDING_DIMENSION


def parse_retrieval_result(
    point: ScoredPoint,
    rank: int,
) -> RetrievalResult:
    """Validate and convert a Qdrant scored point into a result."""

    payload = point.payload
    if not isinstance(payload, dict):
        raise RetrievalVerificationError(f"Retrieval result rank {rank} has no payload object.")

    document_id = payload.get("document_id")
    chunk_id = payload.get("chunk_id")
    if not isinstance(document_id, str) or not document_id.strip():
        raise RetrievalVerificationError(f"Retrieval result rank {rank} is missing document_id.")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise RetrievalVerificationError(f"Retrieval result rank {rank} is missing chunk_id.")

    source_type = payload.get("source_type")
    if not isinstance(source_type, str) or not source_type.strip():
        raise RetrievalVerificationError(f"Retrieval result rank {rank} is missing source_type.")

    def optional_text(field_name: str) -> str | None:
        value = payload.get(field_name)
        if value is None:
            return None
        if not isinstance(value, str):
            raise RetrievalVerificationError(
                f"Retrieval result rank {rank} has invalid {field_name}."
            )
        return value

    return RetrievalResult(
        rank=rank,
        score=float(point.score),
        point_id=str(point.id),
        payload=payload,
        document_id=document_id,
        chunk_id=chunk_id,
        source_type=source_type,
        service=optional_text("service"),
        component=optional_text("component"),
        environment=optional_text("environment"),
    )


def retrieve(
    query: str,
    *,
    client: QdrantClient | None = None,
    top_k: int = 5,
    collection_name: str = COLLECTION_NAME,
    expected_point_count: int | None = None,
) -> list[RetrievalResult]:
    """Embed a query and retrieve top-k points without modifying Qdrant."""

    if not isinstance(query, str) or not query.strip():
        raise RetrievalVerificationError("Query text must not be empty.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise RetrievalVerificationError("top_k must be a positive integer.")

    selected_client = client or create_qdrant_client()
    owns_client = client is None
    try:
        point_count, dimension = validate_collection(
            selected_client,
            collection_name=collection_name,
        )
        if expected_point_count is not None and point_count != expected_point_count:
            raise RetrievalVerificationError(
                f"Collection '{collection_name}' contains {point_count} points; "
                f"expected {expected_point_count}"
            )

        embedding = generate_embedding(query)
        if len(embedding) != EMBEDDING_DIMENSION:
            raise RetrievalVerificationError(
                f"Query embedding dimension is {len(embedding)}; expected {EMBEDDING_DIMENSION}"
            )

        try:
            response = selected_client.query_points(
                collection_name=collection_name,
                query=embedding,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise QdrantConnectionError(
                f"Could not query Qdrant collection '{collection_name}': {exc}"
            ) from exc

        points = getattr(response, "points", None)
        if points is None:
            raise RetrievalVerificationError(
                f"Qdrant query returned no points field for '{collection_name}'."
            )

        return [
            parse_retrieval_result(point, rank)
            for rank, point in enumerate(points[:top_k], start=1)
        ]
    finally:
        if owns_client:
            selected_client.close()
