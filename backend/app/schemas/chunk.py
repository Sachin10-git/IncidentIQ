"""Normalized chunk model for source-aware document chunking."""

from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

CHUNKING_VERSION = "1.0"


class DocumentChunk(BaseModel):
    """An immutable traceable chunk derived from a normalized document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(min_length=1)
    qdrant_point_id: str = Field(min_length=36, max_length=36)
    document_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    chunk_count: int = Field(ge=1)
    text: str = Field(min_length=1)
    token_count: int = Field(ge=1, le=480)
    section_title: str | None = None
    source_type: Literal["postmortem", "github_issue", "synthetic", "technical_document"]
    source_name: str | None = None
    source_url: str | None = None
    api_url: str | None = None
    service: str | None = None
    component: str | None = None
    environment: str | None = None
    version: str | None = None
    scenario_id: str | None = None
    collected_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    incident_start: datetime | None = None
    incident_end: datetime | None = None
    issue_state: str | None = None
    summary: str | None = None
    is_synthetic: bool
    document_type: str = Field(min_length=1)
    repository: str | None = None
    issue_number: int | None = Field(default=None, ge=1)
    source_record_id: str = Field(min_length=1)
    source_record_hash: str = Field(min_length=64, max_length=64)
    archive_url: str | None = None
    labels: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    source_metadata: dict[str, object] = Field(default_factory=dict)
    chunking_version: str = CHUNKING_VERSION

    @field_validator("chunk_id", "document_id", "source_record_id")
    @classmethod
    def validate_required_ids(cls, value: str) -> str:
        """Require non-empty chunk and provenance identifiers."""

        normalized = value.strip()
        if not normalized:
            raise ValueError("Chunk and document identifiers must not be empty.")
        return normalized

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        """Require non-empty chunk text."""

        normalized = value.strip()
        if not normalized:
            raise ValueError("Chunk text must not be empty.")
        return normalized

    @field_validator("source_record_hash")
    @classmethod
    def validate_source_hash(cls, value: str) -> str:
        """Require a hexadecimal SHA-256 source record hash."""

        normalized = value.strip().lower()
        if len(normalized) != 64:
            raise ValueError("source_record_hash must be a SHA-256 hash.")
        if any(character not in "0123456789abcdef" for character in normalized):
            raise ValueError("source_record_hash must be hexadecimal.")
        return normalized

    @field_validator("qdrant_point_id")
    @classmethod
    def validate_qdrant_point_uuid(cls, value: str) -> str:
        """Require a canonical RFC 4122 UUID for Qdrant point IDs."""

        try:
            parsed = UUID(value)
        except (ValueError, AttributeError) as exc:
            raise ValueError("qdrant_point_id must be a valid UUID.") from exc
        if str(parsed) != value.lower():
            raise ValueError("qdrant_point_id must use canonical UUID format.")
        return str(parsed)

    @field_validator(
        "collected_at",
        "created_at",
        "updated_at",
        "incident_start",
        "incident_end",
        mode="after",
    )
    @classmethod
    def normalize_utc_datetime(cls, value: datetime | None) -> datetime | None:
        """Reject naive timestamps and normalize timezone-aware values to UTC."""

        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Datetime fields must include timezone information.")
        return value.astimezone(timezone.utc)
