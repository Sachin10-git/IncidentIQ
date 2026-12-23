"""Filtered REST response schemas for incident investigation history."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.citation import EvidenceCitation
from app.schemas.evidence_grading import (
    FreshnessAssessment,
    QualityAssessment,
    RelevanceAssessment,
    ServiceComponentAssessment,
)
from app.schemas.evidence_verification import (
    CitationIssueKind,
    ClaimClassification,
    ClaimKind,
    VerificationStatus,
)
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


class WorkspaceEvidenceRecord(BaseModel):
    """Allow-listed persisted retrieval evidence; raw Qdrant payload is excluded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str | None = None
    point_id: str
    chunk_id: str | None = None
    document_id: str | None = None
    qdrant_rank: int
    qdrant_score: float
    reranked_position: int | None = None
    reranker_score: float | None = None
    text: str
    source_type: str | None = None
    source_name: str | None = None
    source_url: str | None = None
    service: str | None = None
    component: str | None = None
    environment: str | None = None
    version: str | None = None
    document_type: str | None = None
    scenario_id: str | None = None


class WorkspaceRetrievalAttempt(BaseModel):
    """Persisted retrieval attempt with its actual query and candidate ordering."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attempt: int
    query: str
    used_fallback: bool
    status: Literal["succeeded", "empty", "failed"]
    evidence: list[WorkspaceEvidenceRecord]
    service_pass_ran: bool | None = None
    service_pass_candidate_count: int | None = None
    component_pass_ran: bool | None = None
    component_pass_candidate_count: int | None = None
    global_fallback_pass_ran: bool | None = None
    global_fallback_candidate_count: int | None = None
    unique_merged_candidate_count: int | None = None


class WorkspaceEvidenceGrade(BaseModel):
    """Safe grading dimensions for one evidence item."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str
    overall_classification: Literal["sufficient", "ambiguous", "insufficient"]
    relevance: RelevanceAssessment
    freshness: FreshnessAssessment
    service_component_match: ServiceComponentAssessment
    quality: QualityAssessment
    conflicting_evidence_ids: list[str]
    reasons: list[str]


class WorkspaceGradingAttempt(BaseModel):
    """Persisted grader output for one correction cycle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attempt: int
    overall_classification: Literal["sufficient", "ambiguous", "insufficient"] | None
    conflicting_evidence_ids: list[str]
    outdated_evidence_ids: list[str]
    status: Literal["succeeded", "empty", "failed"]
    grades: list[WorkspaceEvidenceGrade]


class WorkspaceCorrelationSummary(BaseModel):
    """Persisted non-causal relationships and evidence roles."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    correlations: list["WorkspaceCorrelation"]
    supporting_evidence_ids: list[str]
    conflicting_evidence_ids: list[str]
    outdated_evidence_ids: list[str]
    investigation_gaps: list[str]


class WorkspaceCorrelation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal[
        "shared_service",
        "shared_component",
        "shared_version",
        "shared_symptom",
        "failure_pattern",
        "deployment_relationship",
    ]
    value: str
    evidence_ids: list[str]
    explanation: str


class WorkspaceEvidenceReference(BaseModel):
    """Citation provenance resolved from stored evidence, not model metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str
    prompt_reference: str | None = None
    document_id: str | None = None
    chunk_id: str | None = None
    source_type: str | None = None
    source_name: str | None = None
    source_url: str | None = None


class WorkspaceCitationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: CitationIssueKind
    evidence_id: str | None = None
    claim_id: str | None = None
    detail: str


class WorkspaceVerifiedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str
    kind: ClaimKind
    text: str
    classification: ClaimClassification
    cited_evidence_ids: list[str]
    supporting_evidence: list[WorkspaceEvidenceReference]
    contradicting_evidence: list[WorkspaceEvidenceReference]
    citation_issues: list[WorkspaceCitationIssue]
    reason: str


class WorkspaceVerificationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: VerificationStatus
    total_claims: int
    supported_claims: int
    partially_supported_claims: int
    unsupported_claims: int
    contradicted_claims: int
    citation_issue_count: int
    message: str


class WorkspaceEvidenceVerification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claims: list[WorkspaceVerifiedClaim]
    unsupported_hypothesis_ids: list[str]
    citation_issues: list[WorkspaceCitationIssue]
    summary: WorkspaceVerificationSummary


class InvestigationHistoryEntry(BaseModel):
    """Filtered execution identity, timing, result, and optional failure."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    execution_status: Literal["in_progress", "completed", "insufficient_evidence", "failed"]
    started_at: datetime
    completed_at: datetime | None = None
    duration_ms: float | None = None
    original_incident_query: str | None = None
    correction_count: int = 0
    retrieved_evidence: list[WorkspaceEvidenceRecord] = Field(default_factory=list)
    retrieval_history: list[WorkspaceRetrievalAttempt] = Field(default_factory=list)
    grading_history: list[WorkspaceGradingAttempt] = Field(default_factory=list)
    correlation: WorkspaceCorrelationSummary | None = None
    verification: WorkspaceEvidenceVerification | None = None
    report: InvestigationReportSummary | None = None
    failure: InvestigationFailureSummary | None = None


class IncidentHistoryResponse(BaseModel):
    """Incident details and chronologically ordered investigation executions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    incident: IncidentHistoryDetails
    investigation_history: list[InvestigationHistoryEntry]
