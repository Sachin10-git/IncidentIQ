"""Read-only document catalog endpoint backed by the Qdrant knowledge collection."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from qdrant_client import QdrantClient

from app.schemas.document_catalog import (
    DocumentSourceType,
    KnowledgeDocumentDetails,
    KnowledgeDocumentsPage,
)
from app.services.document_catalog import (
    DocumentCatalogError,
    DocumentNotFoundError,
    create_document_catalog_client,
    get_knowledge_document_details,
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
    search: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
) -> KnowledgeDocumentsPage:
    """Return metadata for distinct indexed documents, never full contents."""

    search_value = search.strip() if search is not None else None
    if search is not None and not search_value:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="search must not be blank.",
        )
    try:
        return list_knowledge_documents(
            page=page,
            page_size=page_size,
            source_type=source_type,
            search=search_value,
            client=client,
        )
    except DocumentCatalogError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document catalog is currently unavailable.",
        ) from exc


@router.get("/chunks", response_model=KnowledgeDocumentDetails)
def get_document_details(
    document_id: Annotated[str, Query(min_length=1, max_length=500)],
    client: Annotated[QdrantClient, Depends(get_document_catalog_client)],
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> KnowledgeDocumentDetails:
    """Return safe chunk text and metadata for one indexed document."""

    try:
        return get_knowledge_document_details(
            document_id,
            page=page,
            page_size=page_size,
            client=client,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document was not found in the knowledge base.",
        ) from exc
    except DocumentCatalogError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document details are currently unavailable.",
        ) from exc
