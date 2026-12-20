"""Unit tests for optional read-only CrossEncoder reranking."""

from types import SimpleNamespace

import numpy as np
import pytest
from app.core.config import Settings
from app.retrieval import reranker
from app.retrieval.retrieval_verifier import RetrievalResult
from qdrant_client.http.models import ScoredPoint
from qdrant_client.models import Distance, VectorParams


def item(rank: int, *, text: str | None = None, score: float = 0.95) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        score=score,
        point_id=f"point-{rank}",
        payload={},
        document_id=f"doc-{rank}",
        chunk_id=f"chunk-{rank}",
        source_type="synthetic",
        service="payments",
        component="api",
        environment="production",
        text=text or f"Evidence text {rank}",
        source_name="Incident report",
        source_url=f"https://example.test/source/{rank}",
        version="1.2.3",
        document_type="incident_report",
        scenario_id="INC-001",
    )


class FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.pairs = None
        self.calls = 0

    def predict(self, pairs, *, show_progress_bar):
        self.calls += 1
        self.pairs = pairs
        assert show_progress_bar is False
        if isinstance(self.scores, Exception):
            raise self.scores
        return self.scores


def test_pairs_query_with_each_evidence_text_and_preserves_original_scores() -> None:
    candidates = [
        item(1, text="first evidence", score=0.91),
        item(2, text="second evidence", score=0.82),
    ]
    model = FakeCrossEncoder([0.2, 0.9])

    results = reranker.rerank_evidence("incident query", candidates, top_k=2, model=model)

    assert model.pairs == [
        ("incident query", "first evidence"),
        ("incident query", "second evidence"),
    ]
    assert [result.document_id for result in results] == ["doc-2", "doc-1"]
    assert [result.reranker_score for result in results] == [0.9, 0.2]
    assert [result.reranked_rank for result in results] == [1, 2]
    assert [result.rank for result in results] == [2, 1]
    assert [result.score for result in results] == [0.82, 0.91]
    assert [result.point_id for result in results] == ["point-2", "point-1"]
    assert [result.chunk_id for result in results] == ["chunk-2", "chunk-1"]
    assert [result.source_type for result in results] == ["synthetic", "synthetic"]
    assert [result.service for result in results] == ["payments", "payments"]
    assert [result.component for result in results] == ["api", "api"]
    assert [result.environment for result in results] == ["production", "production"]
    assert [result.source_name for result in results] == [
        "Incident report",
        "Incident report",
    ]
    assert [result.source_url for result in results] == [
        "https://example.test/source/2",
        "https://example.test/source/1",
    ]
    assert [result.version for result in results] == ["1.2.3", "1.2.3"]
    assert [result.document_type for result in results] == [
        "incident_report",
        "incident_report",
    ]
    assert [result.scenario_id for result in results] == ["INC-001", "INC-001"]
    assert [result.text for result in results] == ["second evidence", "first evidence"]
    assert candidates[0].reranker_score is None
    assert candidates[0].reranked_rank is None


def test_equal_scores_keep_original_retrieval_order() -> None:
    candidates = [item(3), item(1), item(2)]

    results = reranker.rerank_evidence(
        "incident query",
        candidates,
        top_k=3,
        model=FakeCrossEncoder([0.5, 0.5, 0.5]),
    )

    assert [result.document_id for result in results] == ["doc-3", "doc-1", "doc-2"]
    assert [result.reranked_rank for result in results] == [1, 2, 3]


def test_final_selection_returns_exact_highest_scoring_top_k_with_metadata() -> None:
    candidates = [
        item(1, text="evidence one", score=0.91),
        item(2, text="evidence two", score=0.82),
        item(3, text="evidence three", score=0.73),
        item(4, text="evidence four", score=0.64),
    ]

    results = reranker.rerank_evidence(
        "incident query",
        candidates,
        top_k=3,
        model=FakeCrossEncoder([0.2, 0.95, 0.7, 0.8]),
    )

    assert len(results) == 3
    assert [result.document_id for result in results] == ["doc-2", "doc-4", "doc-3"]
    assert [result.reranker_score for result in results] == [0.95, 0.8, 0.7]
    assert [result.reranked_rank for result in results] == [1, 2, 3]
    assert [result.rank for result in results] == [2, 4, 3]
    assert [result.score for result in results] == [0.82, 0.64, 0.73]
    assert [result.text for result in results] == [
        "evidence two",
        "evidence four",
        "evidence three",
    ]
    assert [result.source_url for result in results] == [
        "https://example.test/source/2",
        "https://example.test/source/4",
        "https://example.test/source/3",
    ]


def test_final_selection_returns_all_candidates_when_fewer_than_top_k() -> None:
    candidates = [item(1, text="first"), item(2, text="second")]

    results = reranker.rerank_evidence(
        "incident query",
        candidates,
        top_k=5,
        model=FakeCrossEncoder([0.4, 0.9]),
    )

    assert len(results) == 2
    assert [result.document_id for result in results] == ["doc-2", "doc-1"]
    assert [result.reranked_rank for result in results] == [1, 2]
    assert [result.reranker_score for result in results] == [0.9, 0.4]


@pytest.mark.parametrize(
    ("scores", "message"),
    [
        ([0.1, float("nan")], "non-finite"),
        ([0.1], "scores for 2 candidates"),
        ([0.1, "bad"], "non-numeric"),
    ],
)
def test_invalid_reranker_scores_raise(scores, message) -> None:
    with pytest.raises(reranker.RerankerError, match=message):
        reranker.rerank_evidence(
            "incident query",
            [item(1), item(2)],
            model=FakeCrossEncoder(scores),
        )


def test_empty_candidates_return_without_loading_model(monkeypatch) -> None:
    monkeypatch.setattr(
        reranker,
        "get_reranker_model",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("model loaded for no candidates")),
    )

    assert reranker.rerank_evidence("incident query", []) == []


def test_cached_model_is_loaded_once_per_model_name(monkeypatch) -> None:
    instances = []

    def load(model_name, *, device, max_length):
        model = SimpleNamespace(max_length=max_length)
        instances.append((model_name, device, max_length, model))
        return model

    monkeypatch.setattr(reranker, "_models", {})
    monkeypatch.setattr(reranker, "CrossEncoder", load)
    settings = Settings(RERANKER_MODEL="test/reranker")

    first = reranker.get_reranker_model(settings=settings)
    second = reranker.get_reranker_model(settings=settings)

    assert first is second
    assert instances == [("test/reranker", "cpu", 512, first)]


def test_cached_model_with_unset_max_length_is_fixed_before_tokenization(monkeypatch) -> None:
    tokenizer_calls = []

    class MockTokenizer:
        def __call__(self, *text_batches, **kwargs):
            tokenizer_calls.append((text_batches, kwargs))
            return {}

    cached = reranker.CrossEncoder.__new__(reranker.CrossEncoder)
    cached.max_length = None
    cached.tokenizer = MockTokenizer()
    cached.model = SimpleNamespace(device="cpu")
    monkeypatch.setattr(reranker, "_models", {"test/reranker": cached})
    settings = Settings(RERANKER_MODEL="test/reranker")

    returned = reranker.get_reranker_model(settings=settings)
    query = "incident query " * 100
    evidence_text = "long evidence " * 400
    returned.smart_batching_collate_text_only([(query, evidence_text)])

    assert returned is cached
    assert returned.max_length == 512
    assert tokenizer_calls == [
        (
            ([query.strip()], [evidence_text.strip()]),
            {
                "padding": True,
                "truncation": "longest_first",
                "return_tensors": "pt",
                "max_length": 512,
            },
        )
    ]


@pytest.mark.parametrize("evidence_text", ["short evidence text", "word " * 700])
def test_cross_encoder_has_tokenizer_limit_without_mutating_evidence(
    monkeypatch, evidence_text
) -> None:
    captured = {}

    class LoadedModel:
        max_length = None

        def predict(self, pairs, *, show_progress_bar):
            captured["pairs"] = pairs
            return [0.8]

    def load(model_name, *, device, max_length):
        captured.update(model_name=model_name, device=device, max_length=max_length)
        model = LoadedModel()
        model.max_length = max_length
        return model

    monkeypatch.setattr(reranker, "_models", {})
    monkeypatch.setattr(reranker, "CrossEncoder", load)
    candidate = item(1, text=evidence_text)
    result = reranker.rerank_evidence("query " * 700, [candidate], top_k=1)

    assert captured["max_length"] == 512
    assert captured["pairs"] == [("query " * 700, evidence_text)]
    assert result[0].text == evidence_text


def test_model_load_and_prediction_errors_are_application_errors(monkeypatch) -> None:
    monkeypatch.setattr(reranker, "_models", {})

    def fail_load(*args, **kwargs):
        raise OSError("model unavailable")

    monkeypatch.setattr(reranker, "CrossEncoder", fail_load)
    with pytest.raises(reranker.RerankerError, match="Could not load reranker"):
        reranker.get_reranker_model("test/missing")

    with pytest.raises(reranker.RerankerError, match="Could not score"):
        reranker.rerank_evidence(
            "incident query",
            [item(1)],
            model=FakeCrossEncoder(RuntimeError("prediction failed")),
        )


class MockQdrantClient:
    def __init__(self, points):
        self.points = points
        self.query_calls = []
        self.write_calls = 0

    def collection_exists(self, collection_name):
        return True

    def get_collection(self, collection_name):
        return SimpleNamespace(
            points_count=len(self.points),
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=VectorParams(size=384, distance=Distance.COSINE)
                )
            ),
        )

    def query_points(self, **kwargs):
        self.query_calls.append(kwargs)
        return SimpleNamespace(points=self.points)

    def upsert(self, **kwargs):
        self.write_calls += 1
        raise AssertionError("Reranked retrieval must not write to Qdrant.")

    def update(self, **kwargs):
        self.write_calls += 1
        raise AssertionError("Reranked retrieval must not update Qdrant.")

    def delete(self, **kwargs):
        self.write_calls += 1
        raise AssertionError("Reranked retrieval must not delete from Qdrant.")

    def close(self):
        pass


def test_reranked_entrypoint_uses_candidate_pool_then_final_top_k_read_only(monkeypatch) -> None:
    points = [
        ScoredPoint(
            id=f"point-{rank}",
            version=1,
            score=1.0 - rank / 10,
            payload={
                "document_id": f"doc-{rank}",
                "chunk_id": f"chunk-{rank}",
                "source_type": "synthetic",
                "text": f"Evidence text {rank}",
            },
        )
        for rank in range(1, 5)
    ]
    client = MockQdrantClient(points)
    monkeypatch.setattr(
        "app.retrieval.retrieval_verifier.embed_query",
        lambda query: [1.0 / np.sqrt(384)] * 384,
    )
    settings = Settings(RETRIEVAL_TOP_K=2, RETRIEVAL_CANDIDATE_K=4)
    model = FakeCrossEncoder([0.1, 0.8, 0.2, 0.9])

    results = reranker.retrieve_reranked_evidence(
        "incident query",
        client=client,
        settings=settings,
        model=model,
    )

    assert client.query_calls[0]["limit"] == 4
    assert client.query_calls[0]["collection_name"] == "incidentiq_knowledge"
    assert len(results) == 2
    assert [result.document_id for result in results] == ["doc-4", "doc-2"]
    assert [result.rank for result in results] == [4, 2]
    assert [result.reranked_rank for result in results] == [1, 2]
    assert [result.reranker_score for result in results] == [0.9, 0.8]
    assert client.write_calls == 0


def test_candidate_pool_cannot_be_smaller_than_final_top_k() -> None:
    with pytest.raises(ValueError, match="candidate_k must be greater"):
        reranker.retrieve_reranked_evidence(
            "incident query",
            top_k=5,
            candidate_k=3,
        )
