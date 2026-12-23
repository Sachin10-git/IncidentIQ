"""Mocked unit tests for Qdrant chunk ingestion."""

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from app.ingestion.qdrant_ingester import (
    QdrantIngestionError,
    build_qdrant_point,
    chunk_payload,
    ingest_chunks,
    ingest_curated_manifest,
    split_batches,
    validate_collection_configuration,
)
from app.schemas.chunk import DocumentChunk
from qdrant_client.models import Distance, UpdateStatus, VectorParams


def utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def make_chunk(
    *,
    chunk_id: str = "a" * 64,
    document_id: str = "postmortem:test",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        qdrant_point_id=str(
            __import__("uuid").uuid5(
                __import__("uuid").NAMESPACE_URL,
                f"incidentiq-chunk:{chunk_id}",
            )
        ),
        document_id=document_id,
        chunk_index=0,
        chunk_count=1,
        text="Test chunk text.",
        token_count=4,
        section_title="Test section",
        source_type="postmortem",
        source_name="Postmortems.app",
        source_url="https://example.com/postmortem",
        api_url=None,
        archive_url=None,
        source_record_id="00b7f759-21f8-4767-8803-f09d863005cd",
        source_record_hash="b" * 64,
        service="Example Product",
        component=None,
        environment="production",
        version=None,
        scenario_id=None,
        document_type="postmortem",
        repository=None,
        issue_number=None,
        issue_state=None,
        labels=[],
        categories=["cloud"],
        keywords=["database"],
        collected_at=utc("2026-01-03T12:00:00Z"),
        created_at=utc("2026-01-02T12:00:00Z"),
        updated_at=utc("2026-01-02T13:00:00Z"),
        incident_start=utc("2026-01-01T10:00:00Z"),
        incident_end=utc("2026-01-01T11:00:00Z"),
        summary="Database incident summary.",
        is_synthetic=False,
        source_metadata={"company": "Example Company"},
        chunking_version="1.0",
    )


class MockCollectionInfo:
    def __init__(self, size: int = 384, distance: Distance = Distance.COSINE) -> None:
        self.config = SimpleNamespace(
            params=SimpleNamespace(vectors=VectorParams(size=size, distance=distance))
        )


class MockQdrantClient:
    def __init__(
        self,
        *,
        size: int = 384,
        distance: Distance = Distance.COSINE,
        fail_batches: set[int] | None = None,
    ) -> None:
        self.info = MockCollectionInfo(size=size, distance=distance)
        self.fail_batches = fail_batches or set()
        self.upsert_calls: list[tuple[str, list[object], bool]] = []
        self.create_calls = 0
        self._exists = True

    def collection_exists(self, collection_name: str) -> bool:
        return self._exists

    def create_collection(self, *args, **kwargs) -> bool:
        self.create_calls += 1
        self._exists = True
        return True

    def get_collection(self, collection_name: str):
        return self.info

    def upsert(self, *, collection_name: str, points: list[object], wait: bool):
        batch_number = len(self.upsert_calls)
        self.upsert_calls.append((collection_name, points, wait))
        if batch_number in self.fail_batches:
            raise RuntimeError("mock batch failure")
        return SimpleNamespace(status=UpdateStatus.COMPLETED)


def test_correct_uuid_point_id() -> None:
    chunk = make_chunk()
    point = build_qdrant_point(chunk, [0.1] * 384)

    assert str(UUID(str(point.id))) == str(point.id)
    assert point.payload["chunk_id"] == chunk.chunk_id


def test_correct_vector_dimension() -> None:
    point = build_qdrant_point(make_chunk(), [0.25] * 384)

    assert len(point.vector) == 384


def test_complete_metadata_payload() -> None:
    payload = chunk_payload(make_chunk())

    required_fields = {
        "chunk_id",
        "document_id",
        "chunk_index",
        "chunk_count",
        "text",
        "token_count",
        "section_title",
        "chunking_version",
        "source_type",
        "source_name",
        "source_record_id",
        "source_url",
        "api_url",
        "archive_url",
        "source_record_hash",
        "service",
        "component",
        "environment",
        "version",
        "scenario_id",
        "document_type",
        "repository",
        "issue_number",
        "issue_state",
        "labels",
        "categories",
        "keywords",
        "collected_at",
        "created_at",
        "updated_at",
        "incident_start",
        "incident_end",
        "summary",
        "is_synthetic",
        "source_metadata",
    }
    assert required_fields.issubset(payload)
    assert "ground_truth" not in payload


def test_datetime_payload_serialization() -> None:
    payload = chunk_payload(make_chunk())

    assert payload["created_at"] == "2026-01-02T12:00:00+00:00"
    assert payload["incident_start"] == "2026-01-01T10:00:00+00:00"


def test_null_metadata_is_preserved() -> None:
    payload = chunk_payload(make_chunk())

    assert payload["component"] is None
    assert payload["api_url"] is None
    assert payload["scenario_id"] is None


def test_correct_batch_splitting() -> None:
    points = [object()] * 35

    batches = split_batches(points, batch_size=32)

    assert [len(batch) for batch in batches] == [32, 3]


def test_successful_upsert_reporting(monkeypatch) -> None:
    chunk = make_chunk()
    client = MockQdrantClient()
    monkeypatch.setattr(
        "app.ingestion.qdrant_ingester.generate_embeddings_batch",
        lambda texts, batch_size: [[0.1] * 384 for _ in texts],
    )

    result = ingest_chunks(client, [chunk], batch_size=32)

    assert result.total_chunks == 1
    assert result.total_embeddings == 1
    assert result.total_points_upserted == 1
    assert result.failed_batch_count == 0
    assert len(client.upsert_calls) == 1
    assert client.upsert_calls[0][2] is True


def test_repeated_upserts_use_identical_point_ids(monkeypatch) -> None:
    chunk = make_chunk()
    client = MockQdrantClient()
    monkeypatch.setattr(
        "app.ingestion.qdrant_ingester.generate_embeddings_batch",
        lambda texts, batch_size: [[0.1] * 384 for _ in texts],
    )

    ingest_chunks(client, [chunk], batch_size=32)
    ingest_chunks(client, [chunk], batch_size=32)

    first_points = client.upsert_calls[0][1]
    second_points = client.upsert_calls[1][1]
    assert first_points[0].id == second_points[0].id


def test_collection_dimension_mismatch(monkeypatch) -> None:
    client = MockQdrantClient(size=768)
    monkeypatch.setattr(
        "app.ingestion.qdrant_ingester.generate_embeddings_batch",
        lambda texts, batch_size: [[0.1] * 384 for _ in texts],
    )

    with pytest.raises(QdrantIngestionError, match="dimension"):
        ingest_chunks(client, [make_chunk()], batch_size=32)


def test_collection_distance_mismatch(monkeypatch) -> None:
    client = MockQdrantClient(distance=Distance.DOT)
    monkeypatch.setattr(
        "app.ingestion.qdrant_ingester.generate_embeddings_batch",
        lambda texts, batch_size: [[0.1] * 384 for _ in texts],
    )

    with pytest.raises(QdrantIngestionError, match="COSINE"):
        ingest_chunks(client, [make_chunk()], batch_size=32)


def test_failed_batch_is_reported(monkeypatch) -> None:
    chunks = [make_chunk(chunk_id=f"{index:064x}") for index in range(33)]
    client = MockQdrantClient(fail_batches={1})
    monkeypatch.setattr(
        "app.ingestion.qdrant_ingester.generate_embeddings_batch",
        lambda texts, batch_size: [[0.1] * 384 for _ in texts],
    )

    result = ingest_chunks(client, chunks, batch_size=32)

    assert result.failed_batch_count == 1
    assert result.total_points_upserted == 32


def test_empty_input_is_rejected() -> None:
    client = MockQdrantClient()

    with pytest.raises(QdrantIngestionError, match="No chunks"):
        ingest_chunks(client, [], batch_size=32)


def test_no_ground_truth_in_payload() -> None:
    payload = chunk_payload(make_chunk())

    serialized = str(payload).lower()
    assert "ground_truth" not in serialized
    assert "actual_root_cause" not in serialized


class CollectionAwareMockQdrantClient:
    def __init__(self) -> None:
        self.collections = {"incidentiq_knowledge"}
        self.create_calls: list[str] = []
        self.points: dict[str, dict[str, object]] = {}
        self.info = MockCollectionInfo()

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(self, *, collection_name: str, vectors_config: object) -> bool:
        self.create_calls.append(collection_name)
        self.collections.add(collection_name)
        return True

    def get_collection(self, collection_name: str):
        assert collection_name in self.collections
        return self.info

    def count(self, *, collection_name: str, exact: bool):
        assert exact is True
        return SimpleNamespace(count=len(self.points.get(collection_name, {})))

    def upsert(self, *, collection_name: str, points: list[object], wait: bool):
        assert wait is True
        selected = self.points.setdefault(collection_name, {})
        for point in points:
            selected[str(point.id)] = point
        return SimpleNamespace(status=UpdateStatus.COMPLETED)


def test_collection_validation_creates_the_requested_collection() -> None:
    client = CollectionAwareMockQdrantClient()

    validate_collection_configuration(client, "incidentiq_kafka_staging")

    assert client.create_calls == ["incidentiq_kafka_staging"]
    assert "incidentiq_knowledge" not in client.create_calls


class WordTokenizer:
    def __call__(self, text: str, **kwargs: object) -> dict[str, list[int]]:
        return {"input_ids": list(range(max(1, len(text.split()))))}


def write_technical_manifest(path: Path, *, extra: bool = False) -> None:
    document: dict[str, object] = {
        "source_record_id": "consumer-configs-4.2",
        "publisher": "Apache Kafka",
        "source_url": "https://kafka.apache.org/42/configuration/consumer-configs/",
        "title": "Consumer Configs",
        "text": "Consumer group offsets can be committed automatically or manually.",
        "component": "message queue consumer",
        "keywords": ["consumer group", "offset commit"],
    }
    if extra:
        document["ground_truth"] = {"root_cause": "must not be accepted"}
    path.write_text(json.dumps({"documents": [document]}), encoding="utf-8")


def test_curated_manifest_ingestion_targets_only_named_collection_and_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = tmp_path / "manifest.json"
    write_technical_manifest(manifest)
    client = CollectionAwareMockQdrantClient()
    monkeypatch.setattr("app.ingestion.chunker.get_chunk_tokenizer", lambda *_: WordTokenizer())
    monkeypatch.setattr(
        "app.ingestion.qdrant_ingester.generate_embeddings_batch",
        lambda texts, batch_size: [[0.1] * 384 for _ in texts],
    )

    first = ingest_curated_manifest(
        client,
        manifest,
        collection_name="incidentiq_kafka_staging",
    )
    second = ingest_curated_manifest(
        client,
        manifest,
        collection_name="incidentiq_kafka_staging",
    )

    assert first.total_documents == first.total_chunks == first.total_points_upserted == 1
    assert (first.point_count_before, first.point_count_after) == (0, 1)
    assert (second.point_count_before, second.point_count_after) == (1, 1)
    assert len(client.points["incidentiq_kafka_staging"]) == 1
    assert "incidentiq_knowledge" not in client.points


def test_invalid_curated_manifest_is_rejected_before_collection_changes(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "invalid.json"
    write_technical_manifest(manifest, extra=True)
    client = CollectionAwareMockQdrantClient()

    with pytest.raises(QdrantIngestionError, match="validation"):
        ingest_curated_manifest(
            client,
            manifest,
            collection_name="incidentiq_kafka_staging",
        )

    assert client.create_calls == []
    assert client.points == {}


def test_curated_manifest_requires_explicit_collection(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.json"
    write_technical_manifest(manifest)

    with pytest.raises(QdrantIngestionError, match="explicit"):
        ingest_curated_manifest(
            CollectionAwareMockQdrantClient(),
            manifest,
            collection_name=" ",
        )
