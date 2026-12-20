"""Read-only listing of distinct document metadata from the existing Qdrant collection."""

import re
from datetime import datetime
from math import ceil
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from app.retrieval.qdrant_store import COLLECTION_NAME, create_qdrant_client
from app.schemas.document_catalog import (
    DocumentSourceType,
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
    client: Any | None = None,
    collection_name: str = COLLECTION_NAME,
) -> KnowledgeDocumentsPage:
    """Scroll metadata, deduplicate chunks by document ID, then paginate stably."""

    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError("page must be a positive integer.")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        raise ValueError("page_size must be a positive integer.")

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
                    or document_id in documents
                ):
                    continue
                source_metadata = payload.get("source_metadata")
                source_metadata = source_metadata if isinstance(source_metadata, dict) else {}
                title = _document_title(payload, source_metadata)
                documents[document_id] = KnowledgeDocumentMetadata(
                    document_id=document_id,
                    title=title,
                    source_type=source,
                    source_name=_optional_string(payload.get("source_name")),
                    source_url=_optional_string(payload.get("source_url")),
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
