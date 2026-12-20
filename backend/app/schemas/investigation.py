"""Persistence schemas for RAG investigation runs."""

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.citation import (
    CitationValidationSummary,
    EvidenceCitation,
    InvalidEvidenceReference,
)

RunStatus = Literal["in_progress", "completed", "failed"]
ErrorCategory = Literal[
    "embedding_error",
    "retrieval_error",
    "prompt_error",
    "llm_timeout",
    "llm_authentication_error",
    "llm_rate_limit_error",
    "llm_provider_error",
    "structured_output_validation_error",
    "citation_validation_error",
    "persistence_error",
    "unknown_error",
]


class InvestigationEvidenceRecord(BaseModel):
    """Traceable retrieval evidence persisted with a run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str = Field(min_length=2)
    rank: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    similarity_score: float = Field(allow_inf_nan=False)
    source_type: str = Field(min_length=1)
    source_name: str | None = None
    source_url: str | None = None
    point_id: str | None = None
    service: str | None = None
    component: str | None = None
    environment: str | None = None
    version: str | None = None
    document_type: str | None = None
    scenario_id: str | None = None


class StageLatencies(BaseModel):
    """Pipeline stage durations, represented consistently in milliseconds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    embedding_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    embedding_model_initialization_latency_ms: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    query_encoding_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    retrieval_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    prompt_construction_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    llm_generation_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    citation_validation_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    persistence_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    total_pipeline_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class InvestigationRunRecord(BaseModel):
    """Complete, incrementally updated investigation run record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: RunStatus = "in_progress"
    incident_id: str | None = None

    original_incident_query: str = Field(min_length=1)
    incident_context: dict[str, Any] | None = None

    retrieved_evidence: list[InvestigationEvidenceRecord] = Field(default_factory=list)
    retrieval_top_k: int | None = Field(default=None, ge=1)
    collection_name: str | None = None

    prompt_version: str | None = None
    included_evidence_ids: list[str] = Field(default_factory=list)
    excluded_evidence_ids: list[str] = Field(default_factory=list)
    evidence_token_count: int | None = Field(default=None, ge=0)

    generated_answer: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    generation_status: str | None = None
    finish_reason: str | None = None

    valid_citations: list[EvidenceCitation] = Field(default_factory=list)
    invalid_evidence_references: list[InvalidEvidenceReference] = Field(default_factory=list)
    unique_evidence_ids_used: list[str] = Field(default_factory=list)
    citation_validation_status: str | None = None
    citation_summary: CitationValidationSummary | None = None

    latency: StageLatencies = Field(default_factory=StageLatencies)
    # Additive graph/evaluation metadata; older Phase 2 records remain valid.
    workflow_metadata: dict[str, Any] | None = None

    failed_stage: str | None = None
    error_category: ErrorCategory | None = None
    error_message: str | None = None

    @field_validator("created_at", "updated_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        """Require timestamps to retain timezone information."""

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Run timestamps must include timezone information.")
        return value.astimezone(timezone.utc)


class InvestigationResponse(BaseModel):
    """Structured result returned by the end-to-end Naive RAG service."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    status: Literal["completed", "insufficient_evidence", "failed"]
    original_incident_query: str
    incident_context: dict[str, Any] | None = None
    retrieved_evidence: list[InvestigationEvidenceRecord] = Field(default_factory=list)
    retrieval_top_k: int
    collection_name: str
    prompt_version: str | None = None
    included_evidence_ids: list[str] = Field(default_factory=list)
    excluded_evidence_ids: list[str] = Field(default_factory=list)
    evidence_token_count: int | None = None
    generated_answer: str | None = None
    generation_status: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    finish_reason: str | None = None
    valid_citations: list[EvidenceCitation] = Field(default_factory=list)
    invalid_evidence_references: list[InvalidEvidenceReference] = Field(default_factory=list)
    unique_evidence_ids_used: list[str] = Field(default_factory=list)
    citation_summary: CitationValidationSummary | None = None
    latency: StageLatencies = Field(default_factory=StageLatencies)
    failed_stage: str | None = None
    error_category: ErrorCategory | None = None
    error_message: str | None = None
