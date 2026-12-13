"""Retrieval-facing query embedding using the shared BGE model."""

import math

from app.ingestion.embedder import (
    EMBEDDING_DIMENSION,
    EmbeddingError,
    EmbeddingTimings,
    generate_embedding,
)


class QueryEmbeddingError(RuntimeError):
    """Raised when an incident query cannot be embedded safely."""


def embed_query(
    query: str,
    *,
    timings: EmbeddingTimings | None = None,
) -> list[float]:
    """Embed one incident query and validate its normalized vector.

    The existing document index encodes chunk text without a prompt prefix.
    This function therefore also embeds queries without a prefix, preserving
    the current retrieval representation until retrieval evaluation justifies
    changing it.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Incident query must not be empty or whitespace-only.")

    try:
        vector = (
            generate_embedding(query, timings=timings)
            if timings is not None
            else generate_embedding(query)
        )
    except (EmbeddingError, ValueError) as exc:
        raise QueryEmbeddingError(f"Could not embed incident query: {exc}") from exc

    if len(vector) != EMBEDDING_DIMENSION:
        raise QueryEmbeddingError(
            f"Query embedding returned {len(vector)} dimensions; expected {EMBEDDING_DIMENSION}."
        )
    if not all(math.isfinite(value) for value in vector):
        raise QueryEmbeddingError("Query embedding contains non-finite values.")

    norm = math.sqrt(sum(value * value for value in vector))
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-3):
        raise QueryEmbeddingError(
            f"Query embedding is not normalized (L2 norm {norm:.6f}; expected 1.0)."
        )

    return vector
