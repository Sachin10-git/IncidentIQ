"""Shared, LangGraph-compatible state types for incident investigation workflows.

This module defines state only. It intentionally contains no graph nodes,
edges, routing, or orchestration behavior.
"""

import operator
from typing import Annotated, Literal, NotRequired, TypedDict

from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.citation import CitationValidationResult, EvidenceCitation
from app.schemas.context_analysis import IncidentContextAnalysis
from app.schemas.evidence_correlation import EvidenceCorrelationResult
from app.schemas.evidence_grading import (
    EvidenceGrade,
    EvidenceGradingResult,
    EvidenceSetClass,
    GradingStatus,
)
from app.schemas.evidence_verification import EvidenceVerificationResult
from app.schemas.generation import GenerationResponse
from app.schemas.investigation import ErrorCategory, InvestigationResponse
from app.schemas.investigation_report import InvestigationReport
from app.schemas.prompt import IncidentContext, StructuredPrompt

WorkflowStatus = Literal[
    "pending",
    "running",
    "completed",
    "insufficient_evidence",
    "failed",
]
FallbackRetrievalStatus = Literal["not_attempted", "succeeded", "failed"]
QueryRewriteStatus = Literal["not_attempted", "initiated", "skipped", "failed"]
RetrievalAttemptStatus = Literal["succeeded", "empty", "failed"]
RerankingStatus = Literal["not_attempted", "succeeded", "empty", "failed"]
GradingAttemptStatus = Literal["succeeded", "empty", "failed"]


class RetrievalAttempt(TypedDict):
    """Retrieval results and query used for one workflow attempt."""

    attempt: int
    query: str
    evidence: list[RetrievalResult]
    used_fallback: bool
    status: RetrievalAttemptStatus
    error_message: str | None
    service_pass_ran: NotRequired[bool]
    service_pass_candidate_count: NotRequired[int | None]
    component_pass_ran: NotRequired[bool]
    component_pass_candidate_count: NotRequired[int | None]
    global_fallback_pass_ran: NotRequired[bool]
    global_fallback_candidate_count: NotRequired[int | None]
    unique_merged_candidate_count: NotRequired[int]


class GradingAttempt(TypedDict):
    """Evidence grades produced for one retrieval attempt."""

    attempt: int
    grades: list[EvidenceGrade]
    overall_classification: EvidenceSetClass | None
    conflicting_evidence_ids: list[str]
    outdated_evidence_ids: list[str]
    status: GradingAttemptStatus
    error_message: str | None


class IncidentWorkflowState(TypedDict, total=False):
    """Typed state contract consumed and partially updated by LangGraph nodes.

    The append-only history fields use ``operator.add`` reducers. Other fields
    follow LangGraph's normal last-update-wins behavior. ``incident_context``
    reuses the existing schema; its ``application_version`` field represents
    the requested incident version. Symptoms are kept separately because the
    Phase 3 context schema has no symptoms field.
    """

    # Input and extracted context.
    original_incident_query: str
    incident_context: IncidentContext | None
    context_analysis: IncidentContextAnalysis | None
    incident_symptoms: list[str]

    # Active retrieval and query rewrites.
    current_retrieval_query: str
    current_rewritten_query: str | None
    query_rewrite_status: QueryRewriteStatus
    query_rewrite_history: Annotated[list[str], operator.add]
    retrieved_evidence_candidates: list[RetrievalResult]
    reranked_evidence: list[RetrievalResult]
    reranking_status: RerankingStatus
    reranking_error_message: str | None
    retrieval_history: Annotated[list[RetrievalAttempt], operator.add]
    fallback_retrieval_status: FallbackRetrievalStatus
    fallback_attempt_initiated: bool

    # Evidence assessment and selection.
    evidence_grades: list[EvidenceGrade]
    evidence_grading: EvidenceGradingResult | None
    grading_history: Annotated[list[GradingAttempt], operator.add]
    grading_status: GradingStatus
    grading_error_message: str | None
    selected_evidence: list[RetrievalResult]
    verified_evidence: list[RetrievalResult]
    conflicting_evidence_ids: list[str]
    outdated_evidence_ids: list[str]
    evidence_correlation: EvidenceCorrelationResult | None
    evidence_verification: EvidenceVerificationResult | None

    # Prompt, generation, investigation result, and citations.
    prompt: StructuredPrompt | None
    generation_result: GenerationResponse | None
    investigation_report: InvestigationReport | None
    investigation_output: InvestigationResponse | None
    citations: list[EvidenceCitation]
    citation_validation: CitationValidationResult | None

    # Workflow control and failures.
    correction_count: int
    workflow_status: WorkflowStatus
    failed_stage: str | None
    error_category: ErrorCategory | None
    error_message: str | None
    validation_diagnostics: list[dict[str, str]]
    generation_error_diagnostics: dict[str, object] | None


def create_initial_workflow_state(
    original_incident_query: str,
    *,
    incident_context: IncidentContext | None = None,
    incident_symptoms: list[str] | None = None,
) -> IncidentWorkflowState:
    """Create a fresh state with explicit defaults and no shared mutable lists."""

    if not isinstance(original_incident_query, str) or not original_incident_query.strip():
        raise ValueError("original_incident_query must not be empty or whitespace-only.")
    if incident_context is not None and not isinstance(incident_context, IncidentContext):
        raise ValueError("incident_context must be an IncidentContext or None.")
    if incident_symptoms is not None and (
        isinstance(incident_symptoms, (str, bytes))
        or not isinstance(incident_symptoms, list)
        or any(not isinstance(symptom, str) or not symptom.strip() for symptom in incident_symptoms)
    ):
        raise ValueError("incident_symptoms must be a list of non-empty strings.")

    return IncidentWorkflowState(
        original_incident_query=original_incident_query,
        incident_context=incident_context,
        context_analysis=None,
        incident_symptoms=list(incident_symptoms or []),
        current_retrieval_query=original_incident_query,
        current_rewritten_query=None,
        query_rewrite_status="not_attempted",
        query_rewrite_history=[],
        retrieved_evidence_candidates=[],
        reranked_evidence=[],
        reranking_status="not_attempted",
        reranking_error_message=None,
        retrieval_history=[],
        fallback_retrieval_status="not_attempted",
        fallback_attempt_initiated=False,
        evidence_grades=[],
        evidence_grading=None,
        grading_history=[],
        grading_status="not_attempted",
        grading_error_message=None,
        selected_evidence=[],
        verified_evidence=[],
        conflicting_evidence_ids=[],
        outdated_evidence_ids=[],
        evidence_correlation=None,
        evidence_verification=None,
        prompt=None,
        generation_result=None,
        investigation_report=None,
        investigation_output=None,
        citations=[],
        citation_validation=None,
        correction_count=0,
        workflow_status="pending",
        failed_stage=None,
        error_category=None,
        error_message=None,
        validation_diagnostics=[],
        generation_error_diagnostics=None,
    )
