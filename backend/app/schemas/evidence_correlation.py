"""Typed, traceable outputs from deterministic evidence correlation."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.retrieval_verifier import RetrievalResult

EvidenceRole = Literal["supporting", "conflicting", "outdated"]
EvidenceSourceCategory = Literal[
    "historical_incident",
    "runbook",
    "application_log",
    "deployment_record",
    "configuration",
    "other",
    "unknown",
]
CorrelationKind = Literal[
    "shared_service",
    "shared_component",
    "shared_version",
    "shared_symptom",
    "failure_pattern",
    "deployment_relationship",
]


class CorrelatedEvidence(BaseModel):
    """Evidence classification retaining the original retrieval object."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    evidence_id: str
    role: EvidenceRole
    source_category: EvidenceSourceCategory
    evidence: RetrievalResult
    reasons: list[str] = Field(default_factory=list)


class EvidenceCorrelation(BaseModel):
    """A non-causal relationship grounded in shared metadata or explicit text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: CorrelationKind
    value: str
    evidence_ids: list[str] = Field(min_length=2)
    source_categories: list[EvidenceSourceCategory] = Field(default_factory=list)
    explanation: str
    causal_relationship_established: Literal[False] = False


class EvidenceCorrelationResult(BaseModel):
    """Correlation output and evidence gaps for a future investigation generator."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    original_incident_query: str
    correlations: list[EvidenceCorrelation] = Field(default_factory=list)
    supporting_evidence: list[CorrelatedEvidence] = Field(default_factory=list)
    conflicting_evidence: list[CorrelatedEvidence] = Field(default_factory=list)
    outdated_evidence: list[CorrelatedEvidence] = Field(default_factory=list)
    investigation_gaps: list[str] = Field(default_factory=list)
