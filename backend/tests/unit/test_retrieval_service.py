"""Unit tests for the configured read-only evidence retrieval service."""

from types import SimpleNamespace

import pytest
from app.core.config import Settings
from app.retrieval.qdrant_store import QdrantConnectionError
from app.retrieval.retrieval_service import retrieve_candidate_evidence, retrieve_evidence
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


class MultiPassQdrantClient(MockQdrantClient):
    def __init__(
        self,
        *,
        service_points: list[ScoredPoint],
        component_points: list[ScoredPoint] | None = None,
        global_points: list[ScoredPoint],
    ):
        super().__init__()
        self.service_points = service_points
        self.component_points = component_points or []
        self.global_points = global_points

    def query_points(self, **kwargs):
        self.query_calls.append(kwargs)
        query_filter = kwargs.get("query_filter")
        keys = {condition.key for condition in query_filter.must} if query_filter else set()
        if keys == {"service"}:
            points = self.service_points
        elif keys == {"component"}:
            points = self.component_points
        else:
            points = self.global_points
        return SimpleNamespace(points=points)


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


def test_candidate_retrieval_uses_candidate_pool_independent_of_final_top_k(monkeypatch) -> None:
    queries = mock_query_embedding(monkeypatch)
    points = [
        point(
            point_id=f"00000000-0000-0000-0000-{index:012d}",
            score=score,
            payload={
                "chunk_id": f"chunk-{index}",
                "document_id": f"doc-{index}",
                "text": f"Evidence text {index}.",
                "source_type": "postmortem",
                "source_name": f"Source {index}",
                "source_url": f"https://example.test/{index}",
                "service": "payments",
                "component": "api",
                "environment": "production",
                "version": "2.1",
                "document_type": "incident_report",
                "scenario_id": "INC-001",
            },
        )
        for index, score in ((1, 0.97), (2, 0.89), (3, 0.73))
    ]
    client = MockQdrantClient(points=points)

    candidates = retrieve_candidate_evidence(
        "incident query",
        client=client,
        settings=Settings(RETRIEVAL_TOP_K=1, RETRIEVAL_CANDIDATE_K=3),
    )

    assert client.query_calls[0]["limit"] == 3
    assert queries == ["incident query"]
    assert len(candidates) == 3
    assert [candidate.rank for candidate in candidates] == [1, 2, 3]
    assert [candidate.score for candidate in candidates] == [0.97, 0.89, 0.73]
    assert [candidate.document_id for candidate in candidates] == ["doc-1", "doc-2", "doc-3"]
    assert [candidate.text for candidate in candidates] == [
        "Evidence text 1.",
        "Evidence text 2.",
        "Evidence text 3.",
    ]
    assert [candidate.source_url for candidate in candidates] == [
        "https://example.test/1",
        "https://example.test/2",
        "https://example.test/3",
    ]
    assert all(candidate.reranker_score is None for candidate in candidates)
    assert all(candidate.reranked_rank is None for candidate in candidates)


def test_explicit_candidate_pool_size_overrides_configuration(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    client = MockQdrantClient(points=[point()])

    retrieve_candidate_evidence(
        "incident query",
        client=client,
        candidate_k=2,
        settings=Settings(RETRIEVAL_CANDIDATE_K=9),
    )

    assert client.query_calls[0]["limit"] == 2


def test_empty_candidate_pool_returns_empty_list(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    client = MockQdrantClient()

    candidates = retrieve_candidate_evidence("incident query", client=client, candidate_k=6)

    assert candidates == []
    assert client.query_calls[0]["limit"] == 6


@pytest.mark.parametrize("candidate_k", [0, -1, True, 1.5])
def test_invalid_candidate_pool_size_is_rejected(candidate_k: object) -> None:
    with pytest.raises(ValueError, match="candidate_k"):
        retrieve_candidate_evidence("incident query", candidate_k=candidate_k)  # type: ignore[arg-type]


def test_candidate_retrieval_is_read_only_and_does_not_load_reranker(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    client = MockQdrantClient(points=[point()])

    def forbidden(*args, **kwargs):
        raise AssertionError("Initial candidate retrieval must not load or call CrossEncoder.")

    monkeypatch.setattr("app.retrieval.reranker.get_reranker_model", forbidden)

    candidates = retrieve_candidate_evidence("incident query", client=client)

    assert len(candidates) == 1
    assert client.write_calls == 0


def test_service_results_fill_candidate_pool_without_global_pass(monkeypatch) -> None:
    queries = mock_query_embedding(monkeypatch)
    scoped = [
        point(
            point_id=f"00000000-0000-0000-0000-{index:012d}",
            score=0.98 - index / 100,
            payload={
                "chunk_id": f"service-chunk-{index}",
                "document_id": f"service-doc-{index}",
                "text": f"Service evidence {index}",
                "source_type": "synthetic",
                "service": "payments-api",
            },
        )
        for index in (1, 2)
    ]
    client = MultiPassQdrantClient(service_points=scoped, global_points=[])

    candidates = retrieve_candidate_evidence(
        "payment errors",
        client=client,
        candidate_k=2,
        service="payments-api",
    )

    assert len(candidates) == 2
    assert len(client.query_calls) == 1
    assert client.query_calls[0]["query_filter"].must[0].match.value == "payments-api"
    assert queries == ["payment errors"]


def test_insufficient_service_results_fill_globally_deduplicated_and_capped(monkeypatch) -> None:
    queries = mock_query_embedding(monkeypatch)
    scoped_point = point(
        point_id="00000000-0000-0000-0000-000000000001",
        score=0.97,
        payload={
            "chunk_id": "shared-chunk",
            "document_id": "doc-service",
            "text": "Service-specific evidence.",
            "source_type": "synthetic",
            "service": "payments-api",
        },
    )
    duplicate_global = point(
        point_id="00000000-0000-0000-0000-000000000001",
        score=0.97,
        payload={
            "chunk_id": "shared-chunk",
            "document_id": "doc-service",
            "text": "Service-specific evidence.",
            "source_type": "synthetic",
            "service": "payments-api",
        },
    )
    global_points = [
        duplicate_global,
        point(
            point_id="00000000-0000-0000-0000-000000000002",
            score=0.91,
            payload={
                "chunk_id": "global-chunk-1",
                "document_id": "doc-global-1",
                "text": "Related cross-service evidence.",
                "source_type": "postmortem",
                # Missing service metadata remains valid and is not invented.
            },
        ),
        point(
            point_id="00000000-0000-0000-0000-000000000003",
            score=0.89,
            payload={
                "chunk_id": "global-chunk-2",
                "document_id": "doc-global-2",
                "text": "Another related evidence item.",
                "source_type": "postmortem",
                "service": "another-service",
            },
        ),
    ]
    client = MultiPassQdrantClient(service_points=[scoped_point], global_points=global_points)

    candidates = retrieve_candidate_evidence(
        "payment errors",
        client=client,
        candidate_k=2,
        service="payments-api",
    )

    assert len(client.query_calls) == 2
    assert "query_filter" in client.query_calls[0]
    assert "query_filter" not in client.query_calls[1]
    assert [item.chunk_id for item in candidates] == ["shared-chunk", "global-chunk-1"]
    assert [item.rank for item in candidates] == [1, 2]
    assert [item.score for item in candidates] == [0.97, 0.91]
    assert candidates[1].service is None
    assert candidates[1].source_type == "postmortem"
    assert client.query_calls[0]["query"] == client.query_calls[1]["query"]
    assert queries == ["payment errors"]


def test_service_search_empty_then_global_empty_is_safe(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    client = MultiPassQdrantClient(service_points=[], global_points=[])

    assert retrieve_candidate_evidence(
        "payment errors", client=client, candidate_k=3, service="payments-api"
    ) == []
    assert len(client.query_calls) == 2


def test_no_service_keeps_single_global_retrieval(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    client = MockQdrantClient(points=[point()])

    results = retrieve_candidate_evidence("incident query", client=client, candidate_k=4)

    assert len(results) == 1
    assert len(client.query_calls) == 1
    assert "query_filter" not in client.query_calls[0]


def test_component_pass_runs_after_service_and_precedes_global_fill(monkeypatch) -> None:
    queries = mock_query_embedding(monkeypatch)
    service_point = point(
        point_id="00000000-0000-0000-0000-000000000011",
        score=0.96,
        payload={
            "chunk_id": "service-chunk",
            "document_id": "service-doc",
            "text": "Exact service evidence.",
            "source_type": "synthetic",
            "service": "payment-service",
            "component": "payment transaction handler",
        },
    )
    component_duplicate = point(
        point_id="00000000-0000-0000-0000-000000000011",
        score=0.96,
        payload=service_point.payload,
    )
    component_point = point(
        point_id="00000000-0000-0000-0000-000000000012",
        score=0.94,
        payload={
            "chunk_id": "component-chunk",
            "document_id": "component-doc",
            "text": "Connection pool evidence for another service.",
            "source_type": "synthetic",
            "service": "commerce-order-worker",
            "component": "PostgreSQL connection pool",
            "environment": "production",
            "version": "2.7.0",
        },
    )
    global_point = point(
        point_id="00000000-0000-0000-0000-000000000013",
        score=0.90,
        payload={
            "chunk_id": "global-chunk",
            "document_id": "global-doc",
            "text": "Global related evidence without component metadata.",
            "source_type": "postmortem",
        },
    )
    client = MultiPassQdrantClient(
        service_points=[service_point],
        component_points=[component_duplicate, component_point],
        global_points=[component_point, global_point],
    )
    pass_counts: dict[str, bool | int | None] = {}

    candidates = retrieve_candidate_evidence(
        "payment database connection issue",
        client=client,
        candidate_k=3,
        service="payment-service",
        component="PostgreSQL connection pool / HikariCP",
        pass_counts=pass_counts,
    )

    assert [item.chunk_id for item in candidates] == [
        "service-chunk",
        "component-chunk",
        "global-chunk",
    ]
    assert [item.service for item in candidates] == [
        "payment-service",
        "commerce-order-worker",
        None,
    ]
    assert candidates[1].component == "PostgreSQL connection pool"
    assert candidates[1].version == "2.7.0"
    assert candidates[1].score == 0.94
    assert len(client.query_calls) == 3
    assert {condition.key for condition in client.query_calls[0]["query_filter"].must} == {
        "service"
    }
    assert {condition.key for condition in client.query_calls[1]["query_filter"].must} == {
        "component"
    }
    assert "query_filter" not in client.query_calls[2]
    assert all(client.query_calls[0]["query"] == call["query"] for call in client.query_calls)
    assert queries == ["payment database connection issue"]
    assert pass_counts == {
        "service_pass_ran": True,
        "service_pass_candidate_count": 1,
        "component_pass_ran": True,
        "component_pass_candidate_count": 2,
        "global_fallback_pass_ran": True,
        "global_fallback_candidate_count": 2,
        "unique_merged_candidate_count": 3,
    }


def test_component_pass_runs_when_service_pass_returns_zero(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    component_point = point(
        point_id="00000000-0000-0000-0000-000000000021",
        payload={
            "chunk_id": "component-only",
            "document_id": "component-doc",
            "text": "PostgreSQL connection pool was exhausted.",
            "source_type": "synthetic",
            "service": "commerce-order-worker",
            "component": "PostgreSQL connection pool",
        },
    )
    global_point = point(
        point_id="00000000-0000-0000-0000-000000000022",
        payload={
            "chunk_id": "global-only",
            "document_id": "global-doc",
            "text": "Related evidence without component metadata.",
            "source_type": "postmortem",
        },
    )
    client = MultiPassQdrantClient(
        service_points=[], component_points=[component_point], global_points=[global_point]
    )
    pass_counts: dict[str, bool | int | None] = {}

    candidates = retrieve_candidate_evidence(
        "payment connection pool",
        client=client,
        candidate_k=2,
        service="payment-service",
        component="PostgreSQL connection pool",
        pass_counts=pass_counts,
    )

    assert [item.chunk_id for item in candidates] == ["component-only", "global-only"]
    assert [condition.key for condition in client.query_calls[0]["query_filter"].must] == [
        "service"
    ]
    assert [condition.key for condition in client.query_calls[1]["query_filter"].must] == [
        "component"
    ]
    assert pass_counts["service_pass_candidate_count"] == 0
    assert pass_counts["component_pass_candidate_count"] == 1
    assert pass_counts["unique_merged_candidate_count"] == 2


def test_component_pass_still_runs_when_service_pass_fills_pool(monkeypatch) -> None:
    mock_query_embedding(monkeypatch)
    service_point = point(
        point_id="00000000-0000-0000-0000-000000000031",
        payload={
            "chunk_id": "service-only",
            "document_id": "service-doc",
            "text": "Payment service evidence.",
            "source_type": "synthetic",
            "service": "payment-service",
        },
    )
    client = MultiPassQdrantClient(
        service_points=[service_point],
        component_points=[point()],
        global_points=[],
    )
    pass_counts: dict[str, bool | int | None] = {}

    candidates = retrieve_candidate_evidence(
        "payment issue",
        client=client,
        candidate_k=1,
        service="payment-service",
        component="PostgreSQL connection pool",
        pass_counts=pass_counts,
    )

    assert [item.chunk_id for item in candidates] == ["service-only"]
    assert len(client.query_calls) == 2
    assert pass_counts["component_pass_ran"] is True
    assert pass_counts["component_pass_candidate_count"] == 1
    assert pass_counts["global_fallback_pass_ran"] is False
    assert pass_counts["unique_merged_candidate_count"] == 1
