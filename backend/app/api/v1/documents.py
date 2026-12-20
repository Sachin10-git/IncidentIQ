"""Read-only document catalog endpoint backed by the Qdrant knowledge collection."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from qdrant_client import QdrantClient

from app.schemas.document_catalog import (
    DocumentSourceType,
    KnowledgeDocumentsPage,
)
from app.services.document_catalog import (
    DocumentCatalogError,
    create_document_catalog_client,
    list_knowledge_documents,
)

router = APIRouter(prefix="/api/documents", tags=["documents"])


def get_document_catalog_client() -> Iterator[QdrantClient]:
    """Yield and close a client for read-only metadata listing."""

    client = create_document_catalog_client()
    try:
        yield client
    finally:
        client.close()


@router.get("", response_model=KnowledgeDocumentsPage)
def get_documents(
    client: Annotated[QdrantClient, Depends(get_document_catalog_client)],
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    source_type: Annotated[DocumentSourceType | None, Query()] = None,
) -> KnowledgeDocumentsPage:
    """Return metadata for distinct indexed documents, never full contents."""

    try:
        return list_knowledge_documents(
            page=page,
            page_size=page_size,
            source_type=source_type,
            client=client,
        )
    except DocumentCatalogError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document catalog is currently unavailable.",
        ) from exc
