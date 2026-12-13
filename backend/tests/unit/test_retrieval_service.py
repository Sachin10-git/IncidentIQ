"""Unit tests for the configured read-only evidence retrieval service."""

from types import SimpleNamespace

import pytest
from app.core.config import Settings
from app.retrieval.qdrant_store import QdrantConnectionError
from app.retrieval.retrieval_service import retrieve_evidence
from app.retrieval.retrieval_verifier import RetrievalVerificationError
from qdrant_client.http.models import ScoredPoint
from qdrant_client.models import Distance, VectorParams


class MockQdrantClient:
    def __init__(
        self,
        *,
        points: list[ScoredPoint] | None = None,
        query_error: Exception | None = None,
        inspection_error: Exception | None = None,
    ) -> None:
        self.points = points or []
        self.query_error = query_error
        self.inspection_error = inspection_error
        self.query_calls: list[dict[str, object]] = []
        self.write_calls = 0
        self.closed = False

    def collection_exists(self, collection_name: str) -> bool:
        if self.inspection_error:
            raise self.inspection_error
        return True

    def get_collection(self, collection_name: str):
        if self.inspection_error:
            raise self.inspection_error
        return SimpleNamespace(
            points_count=len(self.points),
            config=SimpleNamespace(
                params=SimpleNamespace(vectors=VectorParams(size=384, distance=Distance.COSINE))
            ),
        )

    def query_points(self, **kwargs):
        self.query_calls.append(kwargs)
        if self.query_error:
            raise self.query_error
        return SimpleNamespace(points=self.points)

    def upsert(self, **kwargs):
        self.write_calls += 1
        raise AssertionError("Retrieval must never write to Qdrant.")

    def close(self) -> None:
        self.closed = True


def point(
    *,
    point_id: str = "00000000-0000-0000-0000-000000000001",
    score: float = 0.93,
    payload: dict[str, object] | None = None,
) -> ScoredPoint:
    fields: dict[str, object] = {
        "chunk_id": "a" * 64,
        "document_id": "postmortem:sample",
        "text": "Database connections were exhausted after deployment.",
        "source_type": "postmortem",
        "source_name": "Incident archive",
        "source_url": "https://example.com/postmortem",
        "service": "payments",
        "component": "connection pool",
        "environment": "production",
        "version": "2.4.1",
        "document_type": "postmortem",
        "scenario_id": "INC-002",
    }
    if payload is not None:
        fields = payload
    return ScoredPoint(id=point_id, version=1, score=score, payload=fields)


def mock_query_embedding(monkeypatch, *, error: Exception | None = None) -> list[str]:
    queries: list[str] = []

    def embed(query: str) -> list[float]:
        if error:
            raise error
        queries.append(query)
        return [1.0 / (384**0.5)] * 384

    monkeypatch.setattr("app.retrieval.retrieval_verifier.embed_query", embed)
    return queries


def test_retrieves_query_from_configured_collection_and_default_top_k(monkeypatch) -> None:
    queries = mock_query_embedding(monkeypatch)
    client = MockQdrantClient(points=[point()])

    results = retrieve_evidence(
        "payments database connection exhaustion",
        client=client,
        settings=Settings(RETRIEVAL_TOP_K=7),
    )

    assert queries == ["payments database connection exhaustion"]
    assert client.query_calls[0]["collection_name"] == "incidentiq_knowledge"
    assert client.query_calls[0]["limit"] == 7
    assert client.query_calls[0]["with_payload"] is True
    assert client.query_calls[0]["with_vectors"] is False
    assert len(results) == 1


def test_explicit_top_k_and_ranked_scores_are_preserved(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    points = [
        point(point_id=f"00000000-0000-0000-0000-{index:012d}", score=score)
        for index, score in ((2, 0.98), (3, 0.82))
    ]
    client = MockQdrantClient(points=points)

    results = retrieve_evidence("incident query", client=client, top_k=2)

    assert [result.rank for result in results] == [1, 2]
    assert [result.score for result in results] == [0.98, 0.82]
    assert [result.point_id for result in results] == [item.id for item in points]
    assert client.query_calls[0]["limit"] == 2


def test_reuses_precomputed_query_embedding_without_embedding_again(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.retrieval.retrieval_verifier.embed_query",
        lambda query: (_ for _ in ()).throw(AssertionError("query was embedded twice")),
    )
    client = MockQdrantClient(points=[point()])
    vector = [1.0 / (384**0.5)] * 384

    results = retrieve_evidence("incident query", client=client, query_embedding=vector)

    assert len(results) == 1
    assert client.query_calls[0]["query"] == vector


def test_maps_evidence_and_source_provenance(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    client = MockQdrantClient(points=[point()])

    result = retrieve_evidence("incident query", client=client)[0]

    assert result.chunk_id == "a" * 64
    assert result.document_id == "postmortem:sample"
    assert result.text.startswith("Database connections")
    assert result.source_type == "postmortem"
    assert result.source_name == "Incident archive"
    assert result.source_url == "https://example.com/postmortem"
    assert result.service == "payments"
    assert result.component == "connection pool"
    assert result.environment == "production"
    assert result.version == "2.4.1"
    assert result.document_type == "postmortem"
    assert result.scenario_id == "INC-002"


def test_missing_optional_metadata_stays_none(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    client = MockQdrantClient(
        points=[
            point(
                payload={
                    "chunk_id": "a" * 64,
                    "document_id": "synthetic:sample",
                    "text": "Evidence text.",
                    "source_type": "synthetic",
                }
            )
        ]
    )

    result = retrieve_evidence("incident query", client=client)[0]

    assert result.source_name is None
    assert result.source_url is None
    assert result.service is None
    assert result.component is None
    assert result.environment is None
    assert result.version is None
    assert result.document_type is None
    assert result.scenario_id is None


def test_empty_retrieval_returns_empty_list(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    client = MockQdrantClient()

    assert retrieve_evidence("unknown issue", client=client) == []


@pytest.mark.parametrize("query", ["", "  ", "\n\t"])
def test_invalid_queries_are_rejected(query: str) -> None:
    client = MockQdrantClient()

    with pytest.raises(RetrievalVerificationError, match="Query text"):
        retrieve_evidence(query, client=client)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_invalid_top_k_is_rejected(top_k: object) -> None:
    with pytest.raises(RetrievalVerificationError, match="top_k"):
        retrieve_evidence("incident query", top_k=top_k)  # type: ignore[arg-type]


def test_embedding_failure_propagates_clearly(monkeypatch) -> None:
    from app.retrieval.query_embedder import QueryEmbeddingError

    mock_query_embedding(monkeypatch, error=QueryEmbeddingError("embedding unavailable"))
    client = MockQdrantClient()

    with pytest.raises(QueryEmbeddingError, match="embedding unavailable"):
        retrieve_evidence("incident query", client=client)


def test_qdrant_search_failure_is_wrapped(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    client = MockQdrantClient(query_error=RuntimeError("connection refused"))

    with pytest.raises(QdrantConnectionError, match="Could not query"):
        retrieve_evidence("incident query", client=client)


def test_qdrant_inspection_failure_is_wrapped() -> None:
    client = MockQdrantClient(inspection_error=RuntimeError("connection refused"))

    with pytest.raises(QdrantConnectionError, match="Could not inspect"):
        retrieve_evidence("incident query", client=client)


def test_retrieval_does_not_write_to_qdrant(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    client = MockQdrantClient(points=[point()])

    retrieve_evidence("incident query", client=client)

    assert client.write_calls == 0
