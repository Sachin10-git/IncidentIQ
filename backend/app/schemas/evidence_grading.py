"""Typed, explainable evidence-grading outputs for graph workflows."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.retrieval_verifier import RetrievalResult

RelevanceClass = Literal["strong", "partial", "weak", "unknown"]
FreshnessClass = Literal["current", "potentially_outdated", "unknown"]
MatchClass = Literal["match", "mismatch", "unknown"]
CombinedMatchClass = Literal["match", "partial_match", "mismatch", "unknown"]
QualityClass = Literal["strong", "partial", "weak", "unknown"]
EvidenceClass = Literal["sufficient", "ambiguous", "insufficient"]
EvidenceSetClass = Literal["sufficient", "ambiguous", "insufficient"]
GradingStatus = Literal["not_attempted", "succeeded", "empty", "failed"]


class RelevanceAssessment(BaseModel):
    """Deterministic lexical relevance assessment against query and symptoms."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    classification: RelevanceClass
    score: float | None = Field(default=None, ge=0, le=1)
    matched_terms: list[str] = Field(default_factory=list)
    reason: str


class FreshnessAssessment(BaseModel):
    """Freshness based only on directly comparable versions or timestamps."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    classification: FreshnessClass
    basis: Literal["version", "timestamp", "none"]
    evidence_version: str | None = None
    incident_version: str | None = None
    evidence_timestamp: datetime | None = None
    incident_timestamp: datetime | None = None
    reason: str


class MatchAssessment(BaseModel):
    """One exact service or component comparison."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    classification: MatchClass
    expected: str | None = None
    observed: str | None = None
    reason: str


class ServiceComponentAssessment(BaseModel):
    """Service and component comparisons with a combined status."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    classification: CombinedMatchClass
    service: MatchAssessment
    component: MatchAssessment
    reason: str


class QualityAssessment(BaseModel):
    """Source/provenance, specificity, and actionability indicators."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    classification: QualityClass
    source_type: str | None = None
    source_type_recorded: bool
    specificity: bool | None
    actionability: bool | None
    reason: str


class EvidenceGrade(BaseModel):
    """Graded evidence retaining its complete retrieval result and provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    evidence_id: str
    retrieved_evidence: RetrievalResult
    relevance: RelevanceAssessment
    freshness: FreshnessAssessment
    service_component_match: ServiceComponentAssessment
    quality: QualityAssessment
    overall_classification: EvidenceClass
    conflicting_evidence_ids: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class EvidenceGradingResult(BaseModel):
    """Grading output and evidence sufficiency classification for one attempt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    original_incident_query: str
    overall_classification: EvidenceSetClass
    grades: list[EvidenceGrade] = Field(default_factory=list)
    conflicting_evidence_ids: list[str] = Field(default_factory=list)
    outdated_evidence_ids: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
