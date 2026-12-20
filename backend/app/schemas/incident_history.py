"""Filtered REST response schemas for incident investigation history."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.schemas.citation import EvidenceCitation
from app.schemas.incident import IncidentSeverity, IncidentStatus
from app.schemas.investigation import ErrorCategory
from app.schemas.investigation_report import (
    DiagnosticStep,
    InvestigationFact,
    RootCauseHypothesis,
)


class IncidentHistoryDetails(BaseModel):
    """Submitted incident fields and its current lifecycle status."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    incident_id: str
    title: str
    description: str
    affected_service: str | None
    environment: str | None
    severity: IncidentSeverity
    additional_context: dict[str, object] | None
    created_at: datetime
    status: IncidentStatus


class InvestigationReportSummary(BaseModel):
    """Public report projection without raw provider text or graph metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["completed", "insufficient_evidence"]
    original_incident_query: str
    incident_summary: str
    observed_facts: list[InvestigationFact]
    root_cause_hypotheses: list[RootCauseHypothesis]
    conflicting_evidence_ids: list[str]
    uncertainty: str
    diagnostic_steps: list[DiagnosticStep]
    evidence_gaps: list[str]
    limitations: list[str]
    citations: list[EvidenceCitation]


class InvestigationFailureSummary(BaseModel):
    """Allow-listed failure information safe for API clients."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    failed_stage: str | None = None
    error_category: ErrorCategory | None = None
    message: str = "Investigation failed."


class InvestigationHistoryEntry(BaseModel):
    """Filtered execution identity, timing, result, and optional failure."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    execution_status: Literal["in_progress", "completed", "insufficient_evidence", "failed"]
    started_at: datetime
    completed_at: datetime | None = None
    duration_ms: float | None = None
    report: InvestigationReportSummary | None = None
    failure: InvestigationFailureSummary | None = None


class IncidentHistoryResponse(BaseModel):
    """Incident details and chronologically ordered investigation executions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    incident: IncidentHistoryDetails
    investigation_history: list[InvestigationHistoryEntry]
