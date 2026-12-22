"""Read-only listing of distinct document metadata from the existing Qdrant collection."""

import re
from datetime import datetime
from math import ceil
from typing import Any
from urllib.parse import urlsplit

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from app.retrieval.qdrant_store import COLLECTION_NAME, create_qdrant_client
from app.schemas.document_catalog import (
    DocumentSourceType,
    KnowledgeDocumentChunk,
    KnowledgeDocumentDetails,
    KnowledgeDocumentMetadata,
    KnowledgeDocumentsPage,
)

_SCROLL_BATCH_SIZE = 256
_PAYLOAD_FIELDS = [
    "document_id",
    "source_type",
    "source_name",
    "source_url",
    "service",
    "component",
    "environment",
    "version",
    "created_at",
    "collected_at",
    "document_type",
    "scenario_id",
    "source_metadata",
    "text",
]
_DETAIL_PAYLOAD_FIELDS = [
    "document_id",
    "chunk_id",
    "chunk_index",
    "chunk_count",
    "section_title",
    "text",
    "source_type",
    "source_name",
    "source_url",
    "service",
    "component",
    "environment",
    "version",
    "created_at",
    "collected_at",
    "updated_at",
    "incident_start",
    "incident_end",
    "document_type",
    "scenario_id",
    "source_metadata",
]


class DocumentCatalogError(RuntimeError):
    """Raised when document metadata cannot be listed safely from Qdrant."""


def create_document_catalog_client() -> QdrantClient:
    """Create a client for read-only access to the configured Qdrant collection."""

    return create_qdrant_client()


def list_knowledge_documents(
    *,
    page: int = 1,
    page_size: int = 20,
    source_type: DocumentSourceType | None = None,
    search: str | None = None,
    client: Any | None = None,
    collection_name: str = COLLECTION_NAME,
) -> KnowledgeDocumentsPage:
    """Scroll metadata, deduplicate chunks by document ID, then paginate stably."""

    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError("page must be a positive integer.")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        raise ValueError("page_size must be a positive integer.")
    if search is not None and (not isinstance(search, str) or not search.strip()):
        raise ValueError("search must contain non-whitespace text.")

    owned_client = client is None
    active_client = client if client is not None else create_document_catalog_client()
    scroll_filter = (
        Filter(must=[FieldCondition(key="source_type", match=MatchValue(value=source_type))])
        if source_type
        else None
    )
    documents: dict[str, KnowledgeDocumentMetadata] = {}
    offset: Any | None = None
    visited_offsets: set[str] = set()
    try:
        while True:
            points, next_offset = active_client.scroll(
                collection_name=collection_name,
                scroll_filter=scroll_filter,
                limit=_SCROLL_BATCH_SIZE,
                offset=offset,
                with_payload=_PAYLOAD_FIELDS,
                with_vectors=False,
            )
            for point in points:
                payload = getattr(point, "payload", None)
                if not isinstance(payload, dict):
                    continue
                document_id = payload.get("document_id")
                source = payload.get("source_type")
                if (
                    not isinstance(document_id, str)
                    or not document_id.strip()
                    or not isinstance(source, str)
                    or source not in {"postmortem", "github_issue", "synthetic"}
                ):
                    continue
                source_metadata = payload.get("source_metadata")
                source_metadata = source_metadata if isinstance(source_metadata, dict) else {}
                title = _document_title(payload, source_metadata)
                if document_id in documents:
                    existing = documents[document_id]
                    if existing.title is None and title is not None:
                        documents[document_id] = existing.model_copy(update={"title": title})
                    continue
                documents[document_id] = KnowledgeDocumentMetadata(
                    document_id=document_id,
                    title=title,
                    source_type=source,
                    source_name=_optional_string(payload.get("source_name")),
                    source_url=_safe_source_url(payload.get("source_url")),
                    service=_optional_string(payload.get("service")),
                    component=_optional_string(payload.get("component")),
                    environment=_optional_string(payload.get("environment")),
                    version=_optional_string(payload.get("version")),
                    created_at=_optional_datetime(payload.get("created_at")),
                    collected_at=_optional_datetime(payload.get("collected_at")),
                    document_type=_optional_string(payload.get("document_type")),
                    scenario_id=_optional_string(payload.get("scenario_id")),
                )
            if next_offset is None:
                break
            next_key = str(next_offset)
            if next_key in visited_offsets:
                raise DocumentCatalogError("Qdrant metadata pagination did not advance.")
            visited_offsets.add(next_key)
            offset = next_offset
    except DocumentCatalogError:
        raise
    except Exception as exc:
        raise DocumentCatalogError("Could not list documents from the knowledge base.") from exc
    finally:
        if owned_client:
            close = getattr(active_client, "close", None)
            if callable(close):
                close()

    ordered = [documents[key] for key in sorted(documents)]
    if search is not None:
        needle = search.strip().casefold()
        ordered = [
            item
            for item in ordered
            if needle in item.document_id.casefold()
            or (item.title is not None and needle in item.title.casefold())
        ]
    total_count = len(ordered)
    total_pages = ceil(total_count / page_size) if total_count else 0
    start = (page - 1) * page_size
    return KnowledgeDocumentsPage(
        documents=ordered[start : start + page_size],
        page=page,
        page_size=page_size,
        total_count=total_count,
        total_pages=total_pages,
    )


class DocumentNotFoundError(LookupError):
    """Raised when no indexed chunks belong to the requested document ID."""


def get_knowledge_document_details(
    document_id: str,
    *,
    page: int = 1,
    page_size: int = 20,
    client: Any | None = None,
    collection_name: str = COLLECTION_NAME,
) -> KnowledgeDocumentDetails:
    """Read one document's safe metadata and chunks in stable index order."""

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must not be empty.")
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError("page must be a positive integer.")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        raise ValueError("page_size must be a positive integer.")

    owned_client = client is None
    active_client = client if client is not None else create_document_catalog_client()
    scroll_filter = Filter(
        must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
    )
    payloads: dict[str, dict[str, Any]] = {}
    offset: Any | None = None
    visited_offsets: set[str] = set()
    try:
        while True:
            points, next_offset = active_client.scroll(
                collection_name=collection_name,
                scroll_filter=scroll_filter,
                limit=_SCROLL_BATCH_SIZE,
                offset=offset,
                with_payload=_DETAIL_PAYLOAD_FIELDS,
                with_vectors=False,
            )
            for point in points:
                payload = getattr(point, "payload", None)
                if not isinstance(payload, dict) or payload.get("document_id") != document_id:
                    continue
                chunk_id = payload.get("chunk_id")
                if isinstance(chunk_id, str) and chunk_id.strip():
                    payloads.setdefault(chunk_id, payload)
            if next_offset is None:
                break
            next_key = str(next_offset)
            if next_key in visited_offsets:
                raise DocumentCatalogError("Qdrant chunk pagination did not advance.")
            visited_offsets.add(next_key)
            offset = next_offset
    except DocumentCatalogError:
        raise
    except Exception as exc:
        raise DocumentCatalogError("Could not retrieve document chunks.") from exc
    finally:
        if owned_client:
            close = getattr(active_client, "close", None)
            if callable(close):
                close()

    if not payloads:
        raise DocumentNotFoundError("Document was not found in the knowledge base.")

    ordered_payloads = sorted(
        payloads.values(),
        key=lambda item: (
            item.get("chunk_index")
            if isinstance(item.get("chunk_index"), int)
            and not isinstance(item.get("chunk_index"), bool)
            else 2**31,
            str(item.get("chunk_id", "")),
        ),
    )
    first = ordered_payloads[0]
    source_type = first.get("source_type")
    if source_type not in {"postmortem", "github_issue", "synthetic"}:
        raise DocumentCatalogError("Document metadata is invalid.")
    source_metadata = first.get("source_metadata")
    source_metadata = source_metadata if isinstance(source_metadata, dict) else {}
    document = KnowledgeDocumentMetadata(
        document_id=document_id,
        title=_document_title(first, source_metadata),
        source_type=source_type,
        source_name=_optional_string(first.get("source_name")),
        source_url=_safe_source_url(first.get("source_url")),
        service=_optional_string(first.get("service")),
        component=_optional_string(first.get("component")),
        environment=_optional_string(first.get("environment")),
        version=_optional_string(first.get("version")),
        created_at=_optional_datetime(first.get("created_at")),
        collected_at=_optional_datetime(first.get("collected_at")),
        document_type=_optional_string(first.get("document_type")),
        scenario_id=_optional_string(first.get("scenario_id")),
    )
    chunks: list[KnowledgeDocumentChunk] = []
    for payload in ordered_payloads:
        try:
            chunks.append(
                KnowledgeDocumentChunk(
                    chunk_id=payload["chunk_id"],
                    chunk_index=payload["chunk_index"],
                    chunk_count=payload["chunk_count"],
                    section_title=_optional_string(payload.get("section_title")),
                    text=payload["text"],
                    source_url=_safe_source_url(payload.get("source_url")),
                    service=_optional_string(payload.get("service")),
                    component=_optional_string(payload.get("component")),
                    environment=_optional_string(payload.get("environment")),
                    version=_optional_string(payload.get("version")),
                    created_at=_optional_datetime(payload.get("created_at")),
                    collected_at=_optional_datetime(payload.get("collected_at")),
                    updated_at=_optional_datetime(payload.get("updated_at")),
                    incident_start=_optional_datetime(payload.get("incident_start")),
                    incident_end=_optional_datetime(payload.get("incident_end")),
                )
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise DocumentCatalogError("Document chunk metadata is invalid.") from exc

    total_chunks = len(chunks)
    total_pages = ceil(total_chunks / page_size) if total_chunks else 0
    start = (page - 1) * page_size
    return KnowledgeDocumentDetails(
        document=document,
        chunks=chunks[start : start + page_size],
        page=page,
        page_size=page_size,
        total_chunks=total_chunks,
        total_pages=total_pages,
    )


def _optional_string(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _optional_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed
    except ValueError:
        return None


def _safe_source_url(value: Any) -> str | None:
    normalized = _optional_string(value)
    if normalized is None:
        return None
    try:
        parsed = urlsplit(normalized)
    except ValueError:
        return None
    return normalized if parsed.scheme in {"http", "https"} and parsed.netloc else None


def _document_title(payload: dict[str, Any], source_metadata: dict[str, Any]) -> str | None:
    """Use source metadata or the normalized Title line, without returning body text."""

    text = payload.get("text")
    if isinstance(text, str):
        match = re.search(r"(?m)^Title:\s*(.+?)\s*$", text)
        if match:
            return match.group(1).strip()
    for key in ("title", "scenario_title"):
        value = source_metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None
