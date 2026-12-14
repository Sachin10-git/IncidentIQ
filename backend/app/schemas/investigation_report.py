"""Structured graph-stage investigation report and generated content schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.citation import CitationValidationResult


class InvestigationFact(BaseModel):
    """An observed fact with evidence identifiers that support the statement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    statement: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)


class RootCauseHypothesis(BaseModel):
    """Ranked, explicitly unconfirmed explanation for investigation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: int = Field(ge=1)
    hypothesis: str = Field(min_length=1)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    conflicting_evidence_ids: list[str] = Field(default_factory=list)
    uncertainty: str = Field(min_length=1)


class DiagnosticStep(BaseModel):
    """Read-only diagnostic recommendation grounded in available evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)


class InvestigationReportContent(BaseModel):
    """JSON-shaped report content expected from the configured LLM provider."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    incident_summary: str = Field(min_length=1)
    observed_facts: list[InvestigationFact] = Field(default_factory=list)
    root_cause_hypotheses: list[RootCauseHypothesis] = Field(default_factory=list)
    conflicting_evidence_ids: list[str] = Field(default_factory=list)
    uncertainty: str = Field(min_length=1)
    diagnostic_steps: list[DiagnosticStep] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class InvestigationReport(BaseModel):
    """Generated or evidence-based abstention report returned in graph state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["completed", "insufficient_evidence"]
    original_incident_query: str
    incident_summary: str
    observed_facts: list[InvestigationFact] = Field(default_factory=list)
    root_cause_hypotheses: list[RootCauseHypothesis] = Field(default_factory=list)
    conflicting_evidence_ids: list[str] = Field(default_factory=list)
    uncertainty: str
    diagnostic_steps: list[DiagnosticStep] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    raw_answer_text: str | None = None
    provider: str | None = None
    model: str | None = None
    finish_reason: str | None = None
    citation_validation: CitationValidationResult | None = None
