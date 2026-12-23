"""Normalized evidence document model for IncidentIQ."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION = "1.0"


class NormalizedDocument(BaseModel):
    """A source-independent evidence document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(min_length=1)
    schema_version: str = SCHEMA_VERSION
    source_type: Literal["postmortem", "github_issue", "synthetic", "technical_document"]
    source_name: str = Field(min_length=1)
    source_record_id: str = Field(min_length=1)
    source_url: str | None = None
    api_url: str | None = None
    collected_at: datetime | None = None
    title: str = Field(min_length=1)
    summary: str | None = None
    text: str = Field(min_length=1)
    service: str | None = None
    component: str | None = None
    environment: str | None = None
    version: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    incident_start: datetime | None = None
    incident_end: datetime | None = None
    document_type: str = Field(min_length=1)
    labels: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    repository: str | None = None
    issue_number: int | None = Field(default=None, ge=1)
    issue_state: str | None = None
    scenario_id: str | None = None
    is_synthetic: bool
    source_record_hash: str = Field(min_length=64, max_length=64)
    archive_url: str | None = None
    source_metadata: dict[str, object] = Field(default_factory=dict)

    @field_validator("document_id", "source_record_id", "source_name")
    @classmethod
    def validate_required_text(cls, value: str) -> str:
        """Strip and require non-empty identifiers and source names."""

        normalized = value.strip()
        if not normalized:
            raise ValueError("Required text fields must not be empty.")
        return normalized

    @field_validator("title", "text")
    @classmethod
    def validate_content(cls, value: str) -> str:
        """Require meaningful normalized textual content."""

        normalized = value.strip()
        if not normalized:
            raise ValueError("Title and text must not be empty.")
        return normalized

    @field_validator("labels", "categories", "keywords")
    @classmethod
    def normalize_string_lists(cls, values: list[str]) -> list[str]:
        """Remove empty list entries and duplicate values."""

        normalized: list[str] = []
        for value in values:
            if not isinstance(value, str):
                raise ValueError("Classification values must be strings.")
            item = value.strip()
            if item and item not in normalized:
                normalized.append(item)
        return normalized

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
        """Reject naive datetimes and normalize timezone-aware values to UTC."""

        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Datetime fields must include timezone information.")
        return value.astimezone(timezone.utc)

    @field_validator("source_record_hash")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        """Require a lowercase or uppercase SHA-256 hexadecimal hash."""

        normalized = value.strip().lower()
        if len(normalized) != 64:
            raise ValueError("source_record_hash must be a SHA-256 hash.")
        if any(character not in "0123456789abcdef" for character in normalized):
            raise ValueError("source_record_hash must be hexadecimal.")
        return normalized
