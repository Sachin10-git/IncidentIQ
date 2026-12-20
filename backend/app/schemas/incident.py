"""REST API schemas for incident submission and persistence."""

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

IncidentSeverity = Literal["low", "medium", "high", "critical"]
IncidentStatus = Literal[
    "submitted",
    "investigating",
    "completed",
    "insufficient_evidence",
    "failed",
]


class IncidentSubmissionRequest(BaseModel):
    """Validated client-supplied incident details."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=20_000)
    affected_service: str | None = Field(default=None, max_length=200)
    environment: str | None = Field(default=None, max_length=100)
    severity: IncidentSeverity
    additional_context: dict[str, Any] | None = None

    @field_validator("title", "description", mode="before")
    @classmethod
    def require_non_whitespace(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("must not be empty or whitespace-only")
        return value

    @field_validator("affected_service", "environment", mode="before")
    @classmethod
    def normalize_optional_labels(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return None
        return value


class IncidentSubmissionResponse(BaseModel):
    """Persisted incident returned to the submitting client."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    incident_id: str = Field(min_length=1)
    title: str
    description: str
    affected_service: str | None = None
    environment: str | None = None
    severity: IncidentSeverity
    additional_context: dict[str, Any] | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: IncidentStatus = "submitted"

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Incident creation timestamp must include timezone information.")
        return value.astimezone(timezone.utc)


class IncidentSummary(BaseModel):
    """Public incident-list item containing only dashboard summary fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    incident_id: str = Field(min_length=1)
    title: str
    affected_service: str | None = None
    environment: str | None = None
    severity: IncidentSeverity
    status: IncidentStatus
    created_at: datetime


class IncidentListResponse(BaseModel):
    """Paginated incident summaries, with zero pages for an empty result set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    items: list[IncidentSummary]
    page: int = Field(ge=1)
    page_size: int = Field(ge=1, le=100)
    total_count: int = Field(ge=0)
    total_pages: int = Field(ge=0)
