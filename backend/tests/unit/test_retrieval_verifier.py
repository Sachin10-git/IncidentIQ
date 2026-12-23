"""Mocked unit tests for read-only Qdrant retrieval verification."""

from types import SimpleNamespace

import pytest
from app.retrieval.qdrant_store import QdrantConnectionError
from app.retrieval.retrieval_verifier import (
    RetrievalVerificationError,
    parse_retrieval_result,
    retrieve,
    validate_collection,
)
from qdrant_client.http.models import ScoredPoint
from qdrant_client.models import Distance, VectorParams


class MockCollectionInfo:
    def __init__(
        self,
        *,
        size: int = 384,
        distance: Distance = Distance.COSINE,
        points_count: int = 154,
    ) -> None:
        self.points_count = points_count
        self.config = SimpleNamespace(
            params=SimpleNamespace(vectors=VectorParams(size=size, distance=distance))
        )


class MockQdrantClient:
    def __init__(
        self,
        *,
        exists: bool = True,
        size: int = 384,
        distance: Distance = Distance.COSINE,
        points_count: int = 154,
        points: list[ScoredPoint] | None = None,
        query_error: Exception | None = None,
    ) -> None:
        self.exists = exists
        self.info = MockCollectionInfo(
            size=size,
            distance=distance,
            points_count=points_count,
        )
        self.points = points or []
        self.query_error = query_error
        self.queries: list[dict[str, object]] = []
        self.closed = False

    def collection_exists(self, collection_name: str) -> bool:
        return self.exists

    def get_collection(self, collection_name: str):
        return self.info

    def query_points(self, **kwargs):
        self.queries.append(kwargs)
        if self.query_error is not None:
            raise self.query_error
        return SimpleNamespace(points=self.points)

    def close(self) -> None:
        self.closed = True


def make_scored_point(
    *,
    document_id: str = "postmortem:test",
    chunk_id: str = "a" * 64,
    source_type: str = "postmortem",
) -> ScoredPoint:
    return ScoredPoint(
        id="00000000-0000-0000-0000-000000000001",
        version=1,
        score=0.91,
        payload={
            "document_id": document_id,
            "chunk_id": chunk_id,
            "source_type": source_type,
            "service": "billing-payment-api",
            "component": "payment authorization",
            "environment": "production",
            "text": "A deployment-related payment 500 failure.",
            "source_name": "Incident archive",
            "source_url": "https://example.com/incident",
            "version": "1.2.3",
            "document_type": "postmortem",
            "scenario_id": "INC-001",
        },
    )


def test_collection_selection(monkeypatch) -> None:
    client = MockQdrantClient()
    monkeypatch.setattr(
        "app.retrieval.retrieval_verifier.embed_query",
        lambda query: [0.1] * 384,
    )

    results = retrieve(
        "payment deployment 500",
        client=client,
        top_k=5,
        collection_name="incidentiq_knowledge",
        expected_point_count=154,
    )

    assert results == []
    assert len(client.queries) == 1
    assert client.queries[0]["collection_name"] == "incidentiq_knowledge"


def test_correct_query_embedding(monkeypatch) -> None:
    client = MockQdrantClient(
        points=[make_scored_point()],
    )
    captured: dict[str, object] = {}

    def fake_embedding(query: str) -> list[float]:
        captured["query"] = query
        return [0.25] * 384

    monkeypatch.setattr(
        "app.retrieval.retrieval_verifier.embed_query",
        fake_embedding,
    )

    results = retrieve(
        "database exhaustion",
        client=client,
        top_k=5,
    )

    assert captured["query"] == "database exhaustion"
    assert client.queries[0]["query"] == [0.25] * 384
    assert len(results) == 1


def test_top_k_retrieval(monkeypatch) -> None:
    points = [
        make_scored_point(document_id=f"postmortem:{index}", chunk_id=f"{index:064x}")
        for index in range(1, 4)
    ]
    client = MockQdrantClient(points=points)
    monkeypatch.setattr(
        "app.retrieval.retrieval_verifier.embed_query",
        lambda query: [0.1] * 384,
    )

    results = retrieve(
        "incident query",
        client=client,
        top_k=3,
    )

    assert len(results) == 3
    assert [result.rank for result in results] == [1, 2, 3]
    assert client.queries[0]["limit"] == 3


def test_service_filter_uses_exact_indexed_payload_field(monkeypatch) -> None:
    client = MockQdrantClient(points=[make_scored_point()])
    monkeypatch.setattr(
        "app.retrieval.retrieval_verifier.embed_query",
        lambda query: [0.1] * 384,
    )

    results = retrieve("payment incident", client=client, top_k=4, service=" billing-payment-api ")

    assert len(results) == 1
    query_filter = client.queries[0]["query_filter"]
    assert len(query_filter.must) == 1
    assert query_filter.must[0].key == "service"
    assert query_filter.must[0].match.value == "billing-payment-api"
    assert client.queries[0]["limit"] == 4


def test_missing_service_uses_unfiltered_global_query(monkeypatch) -> None:
    client = MockQdrantClient(points=[make_scored_point()])
    monkeypatch.setattr(
        "app.retrieval.retrieval_verifier.embed_query",
        lambda query: [0.1] * 384,
    )

    results = retrieve("payment incident", client=client, top_k=4)

    assert len(results) == 1
    assert "query_filter" not in client.queries[0]


def test_component_filter_uses_exact_component_payload_field(monkeypatch) -> None:
    client = MockQdrantClient(points=[make_scored_point()])
    monkeypatch.setattr(
        "app.retrieval.retrieval_verifier.embed_query",
        lambda query: [0.1] * 384,
    )

    from app.retrieval.component_normalization import component_filter_values

    for incident_component in (
        "PostgreSQL connection pool",
        "database connection pool",
        "connection pool",
    ):
        retrieve(
            "database connection pool",
            client=client,
            top_k=5,
            component=incident_component,
        )

    for query in client.queries:
        query_filter = query["query_filter"]
        assert len(query_filter.must) == 1
        assert query_filter.must[0].key == "component"
        assert set(query_filter.must[0].match.any) == set(
            component_filter_values("database connection pool")
        )


def test_unknown_component_filter_stays_exact() -> None:
    from app.retrieval.component_normalization import component_filter_values

    assert component_filter_values("response serializer") == ["response serializer"]
    assert component_filter_values("request handler") == ["request handler"]


def test_result_parsing() -> None:
    result = parse_retrieval_result(make_scored_point(), rank=1)

    assert result.rank == 1
    assert result.score == 0.91
    assert result.document_id == "postmortem:test"
    assert result.chunk_id == "a" * 64
    assert result.source_type == "postmortem"
    assert result.service == "billing-payment-api"
    assert result.component == "payment authorization"
    assert result.environment == "production"
    assert result.text == "A deployment-related payment 500 failure."
    assert result.source_name == "Incident archive"
    assert result.source_url == "https://example.com/incident"
    assert result.version == "1.2.3"
    assert result.document_type == "postmortem"
    assert result.scenario_id == "INC-001"


def test_empty_results(monkeypatch) -> None:
    client = MockQdrantClient(points=[])
    monkeypatch.setattr(
        "app.retrieval.retrieval_verifier.embed_query",
        lambda query: [0.1] * 384,
    )

    results = retrieve(
        "unknown issue",
        client=client,
        top_k=5,
    )

    assert results == []


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"document_id": "", "chunk_id": "a", "source_type": "postmortem"},
        {"document_id": "postmortem:test", "chunk_id": "", "source_type": "postmortem"},
        {"document_id": "postmortem:test", "chunk_id": "a", "source_type": ""},
    ],
)
def test_missing_payload_fields(payload: dict[str, object]) -> None:
    point = ScoredPoint(
        id="00000000-0000-0000-0000-000000000001",
        version=1,
        score=0.8,
        payload=payload,
    )

    with pytest.raises(RetrievalVerificationError, match="missing|rank"):
        parse_retrieval_result(point, rank=1)


def test_collection_does_not_exist() -> None:
    client = MockQdrantClient(exists=False)

    with pytest.raises(RetrievalVerificationError, match="does not exist"):
        validate_collection(client)


def test_qdrant_connection_error(monkeypatch) -> None:
    client = MockQdrantClient(
        query_error=RuntimeError("connection refused"),
    )
    monkeypatch.setattr(
        "app.retrieval.retrieval_verifier.embed_query",
        lambda query: [0.1] * 384,
    )

    with pytest.raises(QdrantConnectionError, match="Could not query"):
        retrieve(
            "database issue",
            client=client,
        )


def test_invalid_embedding_dimension(monkeypatch) -> None:
    client = MockQdrantClient(points=[make_scored_point()])
    monkeypatch.setattr(
        "app.retrieval.retrieval_verifier.embed_query",
        lambda query: [0.1] * 383,
    )

    with pytest.raises(RetrievalVerificationError, match="dimension"):
        retrieve(
            "invalid dimension",
            client=client,
        )


def test_collection_dimension_mismatch() -> None:
    client = MockQdrantClient(size=768)

    with pytest.raises(RetrievalVerificationError, match="dimension"):
        validate_collection(client)


def test_collection_distance_mismatch() -> None:
    client = MockQdrantClient(distance=Distance.DOT)

    with pytest.raises(RetrievalVerificationError, match="COSINE"):
        validate_collection(client)
