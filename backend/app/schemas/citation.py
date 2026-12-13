"""Validated citation output schemas for generated incident answers."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CitationStatus = Literal["valid", "invalid"]
CitationReason = Literal[
    "unknown_evidence_id",
    "malformed_reference",
    "missing_provenance",
]
CitationSummaryStatus = Literal["valid", "partially_valid", "invalid", "no_citations"]


class EvidenceCitation(BaseModel):
    """A unique valid reference resolved to retrieved evidence metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    citation_id: str = Field(min_length=1)
    evidence_id: str = Field(min_length=2)
    rank: int = Field(ge=1)
    document_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    source_type: str = Field(min_length=1)
    source_name: str | None = None
    source_url: str | None = None
    service: str | None = None
    component: str | None = None
    environment: str | None = None
    validation_status: Literal["valid"] = "valid"
    occurrence_count: int = Field(default=1, ge=1)


class InvalidEvidenceReference(BaseModel):
    """A unique malformed or unsupported citation-like reference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    citation_id: str = Field(min_length=1)
    reference_text: str = Field(min_length=1)
    evidence_id: str | None = None
    validation_status: Literal["invalid"] = "invalid"
    reason: CitationReason
    occurrence_count: int = Field(default=1, ge=1)


class CitationValidationSummary(BaseModel):
    """Counts and overall outcome for citation validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: CitationSummaryStatus
    citation_occurrences: int = Field(ge=0)
    unique_references: int = Field(ge=0)
    valid_unique_citations: int = Field(ge=0)
    invalid_unique_references: int = Field(ge=0)
    repeated_occurrences: int = Field(ge=0)
    message: str = Field(min_length=1)


class CitationValidationResult(BaseModel):
    """Original answer and its validated evidence reference mapping."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    original_answer_text: str
    valid_citations: list[EvidenceCitation]
    invalid_evidence_references: list[InvalidEvidenceReference]
    unique_evidence_ids_used: list[str]
    summary: CitationValidationSummary
