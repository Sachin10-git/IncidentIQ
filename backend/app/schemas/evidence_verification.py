"""Typed claim-level evidence verification results."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.retrieval_verifier import RetrievalResult

ClaimKind = Literal[
    "incident_summary",
    "observed_fact",
    "root_cause_hypothesis",
    "diagnostic_finding",
]
ClaimClassification = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "contradicted",
]
VerificationStatus = Literal[
    "verified",
    "warning",
    "abstained",
    "empty_report",
    "verification_failed",
]
CitationIssueKind = Literal["missing", "invalid", "unresolvable"]


class VerifiedEvidenceReference(BaseModel):
    """Reference resolved from trusted shared-state retrieval evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    evidence_id: str
    prompt_reference: str | None = None
    document_id: str | None
    chunk_id: str | None
    source_type: str | None
    source_name: str | None
    source_url: str | None
    evidence: RetrievalResult


class VerificationCitationIssue(BaseModel):
    """Citation or provenance issue found while resolving a report claim."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: CitationIssueKind
    evidence_id: str | None = None
    claim_id: str | None = None
    detail: str


class VerifiedClaim(BaseModel):
    """One extracted report claim and its deterministic evidence assessment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str
    kind: ClaimKind
    text: str
    classification: ClaimClassification
    cited_evidence_ids: list[str] = Field(default_factory=list)
    supporting_evidence: list[VerifiedEvidenceReference] = Field(default_factory=list)
    contradicting_evidence: list[VerifiedEvidenceReference] = Field(default_factory=list)
    citation_issues: list[VerificationCitationIssue] = Field(default_factory=list)
    reason: str


class VerificationSummary(BaseModel):
    """Aggregate verification counts and outcome."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: VerificationStatus
    total_claims: int = Field(ge=0)
    supported_claims: int = Field(ge=0)
    partially_supported_claims: int = Field(ge=0)
    unsupported_claims: int = Field(ge=0)
    contradicted_claims: int = Field(ge=0)
    citation_issue_count: int = Field(ge=0)
    message: str


class EvidenceVerificationResult(BaseModel):
    """Verification output; the original generated report remains unchanged."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    original_report_text: str | None
    claims: list[VerifiedClaim] = Field(default_factory=list)
    unsupported_hypothesis_ids: list[str] = Field(default_factory=list)
    citation_issues: list[VerificationCitationIssue] = Field(default_factory=list)
    summary: VerificationSummary
