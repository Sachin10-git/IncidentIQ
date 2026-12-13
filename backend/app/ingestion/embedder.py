"""Lazy embedding generation using the configured SentenceTransformer model."""

from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from time import perf_counter
from typing import Any

from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384

_model: SentenceTransformer | None = None
_model_lock = Lock()


class EmbeddingError(RuntimeError):
    """Raised when the embedding model cannot be loaded or generate embeddings."""


@dataclass(slots=True)
class EmbeddingTimings:
    """Optional timings for one embedding call; values are milliseconds."""

    model_initialization_ms: float | None = None
    encoding_ms: float | None = None


def get_embedding_model(*, timings: EmbeddingTimings | None = None) -> SentenceTransformer:
    """Load the embedding model once on CPU and reuse the initialized instance.

    The model is not loaded when this module is imported. The lock ensures that
    concurrent callers share the same initialized model instance.

    Returns:
        The initialized SentenceTransformer model.

    Raises:
        EmbeddingError: If the model cannot be loaded or has an unexpected
            embedding dimension.
    """

    global _model

    if _model is not None:
        if timings is not None:
            timings.model_initialization_ms = 0.0
        return _model

    with _model_lock:
        if _model is not None:
            if timings is not None:
                timings.model_initialization_ms = 0.0
            return _model

        started_at = perf_counter() if timings is not None else None
        try:
            model = SentenceTransformer(MODEL_NAME, device="cpu")
            model.eval()
            model_dimension = model.get_sentence_embedding_dimension()
            if model_dimension != EMBEDDING_DIMENSION:
                raise EmbeddingError(
                    f"Embedding model '{MODEL_NAME}' returned dimension "
                    f"{model_dimension}; expected {EMBEDDING_DIMENSION}"
                )
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"Could not load embedding model '{MODEL_NAME}' on CPU: {exc}"
            ) from exc
        finally:
            if timings is not None and started_at is not None:
                timings.model_initialization_ms = max(
                    0.0,
                    (perf_counter() - started_at) * 1000.0,
                )

        _model = model
        return _model


def _validate_text(text: str) -> str:
    """Validate and return one non-empty text input."""

    if not isinstance(text, str):
        raise ValueError("Text input must be a string.")

    normalized = text.strip()
    if not normalized:
        raise ValueError("Text input must not be empty or whitespace.")

    return normalized


def _validate_embedding_dimension(embedding: Sequence[Any], context: str) -> list[float]:
    """Convert and validate a one-dimensional embedding."""

    if len(embedding) != EMBEDDING_DIMENSION:
        raise EmbeddingError(
            f"{context} returned {len(embedding)} dimensions; expected {EMBEDDING_DIMENSION}"
        )

    return [float(value) for value in embedding]


def generate_embedding(
    text: str,
    *,
    timings: EmbeddingTimings | None = None,
) -> list[float]:
    """Generate a 384-dimensional embedding for one text input.

    Args:
        text: Non-empty text to encode.

    Returns:
        The embedding as a list of 384 Python floats.

    Raises:
        ValueError: If the text is empty or not a string.
        EmbeddingError: If the model fails or produces an invalid dimension.
    """

    validated_text = _validate_text(text)
    model = get_embedding_model(timings=timings) if timings is not None else get_embedding_model()
    started_at = perf_counter() if timings is not None else None

    try:
        encoded = model.encode(
            validated_text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            device="cpu",
        )
        embedding = encoded.tolist()
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(f"Could not generate embedding for the input text: {exc}") from exc
    finally:
        if timings is not None and started_at is not None:
            timings.encoding_ms = max(0.0, (perf_counter() - started_at) * 1000.0)

    if not isinstance(embedding, list):
        raise EmbeddingError("Embedding generation returned an invalid result.")

    return _validate_embedding_dimension(embedding, "Single-text embedding")


def generate_embeddings_batch(
    texts: Sequence[str],
    batch_size: int = 32,
) -> list[list[float]]:
    """Generate embeddings for a sequence of non-empty texts.

    Args:
        texts: Non-empty sequence of strings to encode.
        batch_size: Positive number of texts encoded by the model in each batch.

    Returns:
        A list of 384-dimensional embeddings in the same order as ``texts``.

    Raises:
        ValueError: If the input sequence or batch size is invalid.
        EmbeddingError: If the model fails or produces invalid dimensions.
    """

    if isinstance(texts, (str, bytes)):
        raise ValueError("Batch input must be a sequence of strings, not a string.")
    if not isinstance(texts, Sequence):
        raise ValueError("Batch input must be a sequence of strings.")
    if not texts:
        raise ValueError("Batch input must contain at least one text.")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    validated_texts = [_validate_text(text) for text in texts]
    model = get_embedding_model()

    try:
        encoded = model.encode(
            validated_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            device="cpu",
        )
        embeddings = encoded.tolist()
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(f"Could not generate embeddings for the batch: {exc}") from exc

    if not isinstance(embeddings, list) or len(embeddings) != len(validated_texts):
        raise EmbeddingError("Batch embedding generation returned an invalid result.")

    return [
        _validate_embedding_dimension(
            embedding,
            f"Batch embedding at index {index}",
        )
        for index, embedding in enumerate(embeddings)
    ]
