"""Batch ingestion orchestration for normalized IncidentIQ chunks."""

import json
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence
from uuid import UUID

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct

from app.ingestion.chunker import ChunkingConfig, chunk_document
from app.ingestion.embedder import (
    EMBEDDING_DIMENSION,
    generate_embeddings_batch,
)
from app.ingestion.parsers.github_issue_parser import parse_github_issue_record
from app.ingestion.parsers.postmortem_parser import parse_postmortem_record
from app.ingestion.parsers.synthetic_parser import parse_synthetic_scenario_directory
from app.ingestion.parsers.technical_document_parser import (
    TechnicalDocumentManifestError,
    parse_technical_document_manifest,
)
from app.retrieval.qdrant_store import (
    COLLECTION_NAME,
    create_collection_if_not_exists,
)
from app.schemas.chunk import DocumentChunk
from app.schemas.document import NormalizedDocument


class QdrantIngestionError(RuntimeError):
    """Raised when validated data cannot be safely ingested into Qdrant."""


@dataclass(frozen=True, slots=True)
class QdrantIngestionResult:
    """Structured summary of a Qdrant ingestion run."""

    total_documents: int
    total_chunks: int
    total_embeddings: int
    total_points_upserted: int
    failed_batch_count: int
    collection_name: str
    embedding_dimension: int
    batch_size: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class CuratedManifestIngestionResult:
    """Counts for an explicit curated-manifest ingestion into one collection."""

    total_documents: int
    total_chunks: int
    total_embeddings: int
    total_points_upserted: int
    failed_batch_count: int
    collection_name: str
    point_count_before: int
    point_count_after: int
    elapsed_seconds: float


def _datetime_to_json(value: datetime | None) -> str | None:
    """Serialize a timezone-aware datetime to an ISO 8601 UTC string."""

    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise QdrantIngestionError("Chunk datetime metadata must include timezone information.")
    return value.isoformat()


def chunk_payload(chunk: DocumentChunk) -> dict[str, object]:
    """Convert a DocumentChunk into a JSON-compatible Qdrant payload."""

    payload: dict[str, object] = {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "chunk_index": chunk.chunk_index,
        "chunk_count": chunk.chunk_count,
        "text": chunk.text,
        "token_count": chunk.token_count,
        "section_title": chunk.section_title,
        "chunking_version": chunk.chunking_version,
        "source_type": chunk.source_type,
        "source_name": chunk.source_name,
        "source_record_id": chunk.source_record_id,
        "source_url": chunk.source_url,
        "api_url": chunk.api_url,
        "archive_url": chunk.archive_url,
        "source_record_hash": chunk.source_record_hash,
        "service": chunk.service,
        "component": chunk.component,
        "environment": chunk.environment,
        "version": chunk.version,
        "scenario_id": chunk.scenario_id,
        "document_type": chunk.document_type,
        "repository": chunk.repository,
        "issue_number": chunk.issue_number,
        "issue_state": chunk.issue_state,
        "labels": list(chunk.labels),
        "categories": list(chunk.categories),
        "keywords": list(chunk.keywords),
        "collected_at": _datetime_to_json(chunk.collected_at),
        "created_at": _datetime_to_json(chunk.created_at),
        "updated_at": _datetime_to_json(chunk.updated_at),
        "incident_start": _datetime_to_json(chunk.incident_start),
        "incident_end": _datetime_to_json(chunk.incident_end),
        "summary": chunk.summary,
        "is_synthetic": chunk.is_synthetic,
        "source_metadata": dict(chunk.source_metadata),
    }

    try:
        json.dumps(payload, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise QdrantIngestionError(
            f"Chunk payload is not JSON-compatible: {chunk.chunk_id}"
        ) from exc
    return payload


def build_qdrant_point(
    chunk: DocumentChunk,
    vector: Sequence[float],
) -> PointStruct:
    """Construct one Qdrant point from a chunk and its embedding."""

    if len(vector) != EMBEDDING_DIMENSION:
        raise QdrantIngestionError(
            f"Embedding for chunk '{chunk.chunk_id}' has dimension "
            f"{len(vector)}; expected {EMBEDDING_DIMENSION}"
        )
    if any(
        not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in vector
    ):
        raise QdrantIngestionError(
            f"Embedding for chunk '{chunk.chunk_id}' contains non-finite values."
        )

    try:
        point_id = str(UUID(chunk.qdrant_point_id))
    except (ValueError, AttributeError) as exc:
        raise QdrantIngestionError(f"Chunk '{chunk.chunk_id}' has an invalid Qdrant UUID.") from exc

    return PointStruct(
        id=point_id,
        vector=[float(value) for value in vector],
        payload=chunk_payload(chunk),
    )


def load_normalized_documents(
    project_root: Path,
) -> list[NormalizedDocument]:
    """Load the existing three source datasets through their parsers."""

    documents: list[NormalizedDocument] = []

    postmortem_dir = project_root / "data" / "raw" / "postmortems"
    github_dir = project_root / "data" / "raw" / "github_issues"
    synthetic_dir = project_root / "data" / "synthetic" / "scenarios"

    for path in sorted(postmortem_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        documents.append(parse_postmortem_record(raw))

    for path in sorted(github_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        documents.append(parse_github_issue_record(raw))

    for scenario_dir in sorted(synthetic_dir.glob("INC-*")):
        documents.extend(parse_synthetic_scenario_directory(scenario_dir))

    return documents


def validate_collection_configuration(
    client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Ensure the collection exists with 384-dimensional COSINE vectors."""

    create_collection_if_not_exists(client, collection_name)

    try:
        info = client.get_collection(collection_name)
    except Exception as exc:
        raise QdrantIngestionError(
            f"Could not inspect Qdrant collection '{collection_name}': {exc}"
        ) from exc

    vectors_config = info.config.params.vectors
    if isinstance(vectors_config, dict):
        raise QdrantIngestionError(
            f"Collection '{collection_name}' uses named vector configuration; "
            "a single anonymous 384-dimensional COSINE vector is required."
        )

    if getattr(vectors_config, "size", None) != EMBEDDING_DIMENSION:
        raise QdrantIngestionError(
            f"Collection '{collection_name}' vector dimension is "
            f"{getattr(vectors_config, 'size', None)}; "
            f"expected {EMBEDDING_DIMENSION}"
        )
    if getattr(vectors_config, "distance", None) != Distance.COSINE:
        raise QdrantIngestionError(
            f"Collection '{collection_name}' distance is "
            f"{getattr(vectors_config, 'distance', None)}; "
            "expected COSINE"
        )


def split_batches(values: list[PointStruct], batch_size: int) -> list[list[PointStruct]]:
    """Split Qdrant points into bounded batches."""

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise QdrantIngestionError("batch_size must be a positive integer.")
    return [values[index : index + batch_size] for index in range(0, len(values), batch_size)]


def ingest_project_dataset(
    client: QdrantClient,
    project_root: Path,
    batch_size: int = 32,
    *,
    collection_name: str = COLLECTION_NAME,
) -> QdrantIngestionResult:
    """Load, chunk, embed and ingest the existing project dataset."""

    documents = load_normalized_documents(project_root)
    chunk_config = ChunkingConfig()
    chunks = [chunk for document in documents for chunk in chunk_document(document, chunk_config)]
    return ingest_chunks(
        client,
        chunks,
        batch_size=batch_size,
        collection_name=collection_name,
    )


def ingest_chunks(
    client: QdrantClient,
    chunks: list[DocumentChunk],
    batch_size: int = 32,
    *,
    collection_name: str = COLLECTION_NAME,
    generate_vectors: bool = True,
) -> QdrantIngestionResult:
    """Generate embeddings and upsert chunks into Qdrant in batches."""

    started = time.perf_counter()

    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise QdrantIngestionError("batch_size must be a positive integer.")
    if not chunks:
        raise QdrantIngestionError("No chunks were supplied for ingestion.")

    validate_collection_configuration(client, collection_name)

    chunk_texts = [chunk.text for chunk in chunks]
    if generate_vectors:
        vectors = generate_embeddings_batch(
            chunk_texts,
            batch_size=batch_size,
        )
    else:
        vectors = [[0.0] * EMBEDDING_DIMENSION for _ in chunks]

    if len(vectors) != len(chunks):
        raise QdrantIngestionError(
            f"Embedding count mismatch: generated {len(vectors)} vectors for {len(chunks)} chunks."
        )

    points = [
        build_qdrant_point(chunk, vector) for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    batches = split_batches(points, batch_size)

    total_upserted = 0
    failed_batch_count = 0
    for batch in batches:
        try:
            update_result = client.upsert(
                collection_name=collection_name,
                points=batch,
                wait=True,
            )
            status = getattr(update_result, "status", None)
            status_value = getattr(status, "value", status)
            if status_value != "completed":
                failed_batch_count += 1
                continue
            total_upserted += len(batch)
        except Exception:
            failed_batch_count += 1

    elapsed = time.perf_counter() - started
    return QdrantIngestionResult(
        total_documents=len({chunk.document_id for chunk in chunks}),
        total_chunks=len(chunks),
        total_embeddings=len(vectors),
        total_points_upserted=total_upserted,
        failed_batch_count=failed_batch_count,
        collection_name=collection_name,
        embedding_dimension=EMBEDDING_DIMENSION,
        batch_size=batch_size,
        elapsed_seconds=elapsed,
    )


def ingest_curated_manifest(
    client: QdrantClient,
    manifest_path: Path,
    *,
    collection_name: str,
    batch_size: int = 32,
    chunk_config: ChunkingConfig | None = None,
) -> CuratedManifestIngestionResult:
    """Validate and incrementally upsert only documents listed in a manifest.

    A collection name is mandatory so this entry point cannot silently target the
    production collection. Existing collection contents are never deleted or reset.
    """

    started = time.perf_counter()
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise QdrantIngestionError("An explicit non-empty target collection is required.")
    collection_name = collection_name.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{1,128}", collection_name, flags=re.ASCII) is None:
        raise QdrantIngestionError("Target collection name contains unsupported characters.")

    try:
        documents = parse_technical_document_manifest(manifest_path)
    except TechnicalDocumentManifestError as exc:
        raise QdrantIngestionError(f"Curated manifest validation failed: {exc}") from exc
    if not documents:
        raise QdrantIngestionError("Curated manifest contains no documents.")

    document_ids = [document.document_id for document in documents]
    if len(document_ids) != len(set(document_ids)):
        raise QdrantIngestionError("Curated manifest contains duplicate document IDs.")

    active_chunk_config = chunk_config or ChunkingConfig()
    chunks = [
        chunk
        for document in documents
        for chunk in chunk_document(document, active_chunk_config)
    ]

    validate_collection_configuration(client, collection_name)
    try:
        count_before = int(client.count(collection_name=collection_name, exact=True).count)
    except Exception as exc:
        raise QdrantIngestionError(
            f"Could not count points in target collection '{collection_name}'."
        ) from exc

    result = ingest_chunks(
        client,
        chunks,
        batch_size=batch_size,
        collection_name=collection_name,
    )

    try:
        count_after = int(client.count(collection_name=collection_name, exact=True).count)
    except Exception as exc:
        raise QdrantIngestionError(
            f"Could not count points in target collection '{collection_name}' after ingestion."
        ) from exc

    return CuratedManifestIngestionResult(
        total_documents=result.total_documents,
        total_chunks=result.total_chunks,
        total_embeddings=result.total_embeddings,
        total_points_upserted=result.total_points_upserted,
        failed_batch_count=result.failed_batch_count,
        collection_name=result.collection_name,
        point_count_before=count_before,
        point_count_after=count_after,
        elapsed_seconds=time.perf_counter() - started,
    )
