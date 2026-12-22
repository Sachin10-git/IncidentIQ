"""Public metadata-only schemas for the Qdrant document catalog."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DocumentSourceType = Literal["postmortem", "github_issue", "synthetic"]


class KnowledgeDocumentMetadata(BaseModel):
    """Safe metadata for one normalized document represented in Qdrant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(min_length=1)
    title: str | None = None
    source_type: DocumentSourceType
    source_name: str | None = None
    source_url: str | None = None
    service: str | None = None
    component: str | None = None
    environment: str | None = None
    version: str | None = None
    created_at: datetime | None = None
    collected_at: datetime | None = None
    document_type: str | None = None
    scenario_id: str | None = None


class KnowledgeDocumentsPage(BaseModel):
    """Paginated document metadata and exact distinct-document counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    documents: list[KnowledgeDocumentMetadata]
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)
    total_count: int = Field(ge=0)
    total_pages: int = Field(ge=0)


class KnowledgeDocumentChunk(BaseModel):
    """Safe extracted text and indexed metadata for one document chunk."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    chunk_count: int = Field(ge=1)
    section_title: str | None = None
    text: str = Field(min_length=1)
    source_url: str | None = None
    service: str | None = None
    component: str | None = None
    environment: str | None = None
    version: str | None = None
    created_at: datetime | None = None
    collected_at: datetime | None = None
    updated_at: datetime | None = None
    incident_start: datetime | None = None
    incident_end: datetime | None = None


class KnowledgeDocumentDetails(BaseModel):
    """Document metadata plus one deterministic page of extracted chunks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document: KnowledgeDocumentMetadata
    chunks: list[KnowledgeDocumentChunk]
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)
    total_chunks: int = Field(ge=0)
    total_pages: int = Field(ge=0)
