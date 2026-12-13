"""Unit tests for the retrieval-facing query embedder."""

import math

import numpy as np
import pytest
from app.ingestion import embedder
from app.retrieval import query_embedder


class FakeModel:
    """Deterministic model double that records encoded inputs."""

    def __init__(self, vector: list[float] | None = None) -> None:
        self.vector = vector or [1.0 / math.sqrt(384)] * 384
        self.calls: list[str] = []

    def encode(self, text: str, **kwargs):
        self.calls.append(text)
        assert kwargs["normalize_embeddings"] is True
        assert kwargs["device"] == "cpu"
        return np.asarray(self.vector, dtype=np.float32)


def test_valid_query_uses_existing_embedding_model(monkeypatch) -> None:
    model = FakeModel()
    monkeypatch.setattr(embedder, "_model", model)

    vector = query_embedder.embed_query("  database connections are timing out  ")

    assert len(vector) == 384
    assert model.calls == ["database connections are timing out"]


@pytest.mark.parametrize("query", ["", "   ", "\t\n"])
def test_empty_query_is_rejected(query: str) -> None:
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        query_embedder.embed_query(query)


def test_wrong_dimension_is_reported(monkeypatch) -> None:
    monkeypatch.setattr(
        query_embedder,
        "generate_embedding",
        lambda query: [1.0] * 383,
    )

    with pytest.raises(query_embedder.QueryEmbeddingError, match="383 dimensions"):
        query_embedder.embed_query("incident query")


def test_non_finite_values_are_reported(monkeypatch) -> None:
    vector = [0.0] * 384
    vector[0] = float("nan")
    monkeypatch.setattr(query_embedder, "generate_embedding", lambda query: vector)

    with pytest.raises(query_embedder.QueryEmbeddingError, match="non-finite"):
        query_embedder.embed_query("incident query")


def test_non_normalized_vector_is_reported(monkeypatch) -> None:
    monkeypatch.setattr(
        query_embedder,
        "generate_embedding",
        lambda query: [0.0] * 384,
    )

    with pytest.raises(query_embedder.QueryEmbeddingError, match="not normalized"):
        query_embedder.embed_query("incident query")


def test_normalized_vector_is_accepted(monkeypatch) -> None:
    monkeypatch.setattr(
        query_embedder,
        "generate_embedding",
        lambda query: [1.0, *([0.0] * 383)],
    )

    vector = query_embedder.embed_query("incident query")

    assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0)


def test_query_embedding_forwards_timing_collector(monkeypatch) -> None:
    timings = embedder.EmbeddingTimings()
    vector = [1.0, *([0.0] * 383)]
    seen = []

    def generate(query, *, timings=None):
        seen.append((query, timings))
        timings.model_initialization_ms = 1.25
        timings.encoding_ms = 0.5
        return vector

    monkeypatch.setattr(query_embedder, "generate_embedding", generate)

    result = query_embedder.embed_query("incident", timings=timings)

    assert result == vector
    assert seen == [("incident", timings)]
    assert timings.model_initialization_ms == 1.25
    assert timings.encoding_ms == 0.5


def test_embedding_failure_is_wrapped_clearly(monkeypatch) -> None:
    def fail(query: str) -> list[float]:
        raise embedder.EmbeddingError("model unavailable")

    monkeypatch.setattr(query_embedder, "generate_embedding", fail)

    with pytest.raises(query_embedder.QueryEmbeddingError, match="model unavailable"):
        query_embedder.embed_query("incident query")


def test_shared_model_is_initialized_once(monkeypatch) -> None:
    class InitializableFakeModel(FakeModel):
        def eval(self):
            return self

        def get_sentence_embedding_dimension(self) -> int:
            return 384

    instances: list[InitializableFakeModel] = []

    def initialize(*args, **kwargs) -> InitializableFakeModel:
        model = InitializableFakeModel()
        instances.append(model)
        return model

    monkeypatch.setattr(embedder, "_model", None)
    monkeypatch.setattr(embedder, "SentenceTransformer", initialize)

    query_embedder.embed_query("first query")
    query_embedder.embed_query("second query")

    assert len(instances) == 1
    assert instances[0].calls == ["first query", "second query"]
