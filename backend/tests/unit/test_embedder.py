"""Unit tests for the IncidentIQ batch embedding implementation."""

import math

import app.ingestion.embedder as embedder
import numpy as np
import pytest


class FakeEmbeddingModel:
    """Small deterministic model double for embedding unit tests."""

    @staticmethod
    def normalize(rows):
        normalized_rows = []
        for row in rows:
            values = np.asarray(row, dtype=np.float32)
            norm = float(np.linalg.norm(values))
            normalized_rows.append((values / norm).tolist())
        return np.asarray(normalized_rows, dtype=np.float32)

    def encode(
        self,
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        device="cpu",
        **kwargs,
    ):
        assert device == "cpu"
        assert normalize_embeddings is True
        if isinstance(texts, str):
            value = float(sum(ord(character) for character in texts) % 100 + 1)
            row = [value, 1.0, 1.0, *([0.0] * 381)]
            return np.asarray(
                self.normalize([row])[0],
                dtype=np.float32,
            )
        rows = [
            [
                float(sum(ord(character) for character in text) % 100 + 1),
                1.0,
                1.0,
                *([0.0] * 381),
            ]
            for text in texts
        ]
        return self.normalize(rows)

    def eval(self):
        return self

    def get_sentence_embedding_dimension(self) -> int:
        return 384


def test_batch_embedding_shape(monkeypatch) -> None:
    monkeypatch.setattr(embedder, "_model", FakeEmbeddingModel())

    vectors = embedder.generate_embeddings_batch(
        ["database timeout", "pod crash"],
        batch_size=2,
    )

    assert len(vectors) == 2
    assert all(len(vector) == 384 for vector in vectors)


def test_empty_batch_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(embedder, "_model", FakeEmbeddingModel())

    with pytest.raises(ValueError, match="at least one"):
        embedder.generate_embeddings_batch([])


def test_invalid_batch_input_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(embedder, "_model", FakeEmbeddingModel())

    with pytest.raises(ValueError, match="sequence"):
        embedder.generate_embeddings_batch("not a batch")
    with pytest.raises(ValueError, match="positive"):
        embedder.generate_embeddings_batch(["text"], batch_size=0)


def test_empty_single_text_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(embedder, "_model", FakeEmbeddingModel())

    with pytest.raises(ValueError, match="empty"):
        embedder.generate_embedding("   ")


def test_batch_values_are_finite(monkeypatch) -> None:
    monkeypatch.setattr(embedder, "_model", FakeEmbeddingModel())

    vectors = embedder.generate_embeddings_batch(["alpha", "beta"], batch_size=2)

    assert all(math.isfinite(value) for vector in vectors for value in vector)


def test_batch_vectors_are_normalized(monkeypatch) -> None:
    monkeypatch.setattr(embedder, "_model", FakeEmbeddingModel())

    vectors = embedder.generate_embeddings_batch(["alpha", "beta"], batch_size=2)

    for vector in vectors:
        norm = math.sqrt(sum(value * value for value in vector))
        assert abs(norm - 1.0) <= 0.000001


def test_batch_and_individual_results_match(monkeypatch) -> None:
    monkeypatch.setattr(embedder, "_model", FakeEmbeddingModel())
    texts = ["alpha", "beta", "gamma"]

    batch_vectors = embedder.generate_embeddings_batch(texts, batch_size=2)
    individual_vectors = [embedder.generate_embedding(text) for text in texts]

    assert len(batch_vectors) == len(individual_vectors)
    for batch_vector, individual_vector in zip(
        batch_vectors,
        individual_vectors,
        strict=True,
    ):
        assert all(
            abs(batch_value - individual_value) <= 1e-6
            for batch_value, individual_value in zip(
                batch_vector,
                individual_vector,
                strict=True,
            )
        )


def test_model_initialization_and_query_encoding_timings_are_separate(monkeypatch) -> None:
    clock_values = iter([10.0, 10.125, 20.0, 20.010])
    monkeypatch.setattr(embedder, "perf_counter", lambda: next(clock_values))
    monkeypatch.setattr(embedder, "_model", None)
    monkeypatch.setattr(
        embedder,
        "SentenceTransformer",
        lambda *args, **kwargs: FakeEmbeddingModel(),
    )
    timings = embedder.EmbeddingTimings()

    vector = embedder.generate_embedding("query text", timings=timings)

    assert len(vector) == 384
    assert timings.model_initialization_ms == pytest.approx(125.0)
    assert timings.encoding_ms == pytest.approx(10.0)


def test_cached_model_reports_zero_initialization_and_does_not_reload(monkeypatch) -> None:
    model = FakeEmbeddingModel()
    monkeypatch.setattr(embedder, "_model", model)
    monkeypatch.setattr(
        embedder,
        "SentenceTransformer",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("model reloaded")),
    )
    timings = embedder.EmbeddingTimings()

    loaded = embedder.get_embedding_model(timings=timings)

    assert loaded is model
    assert timings.model_initialization_ms == 0.0
