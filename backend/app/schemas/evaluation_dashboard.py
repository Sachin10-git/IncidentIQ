"""Allow-listed read models for stored evaluation report files."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EvaluationPhase = Literal["phase2_naive_rag", "phase4_corrective_graph"]
EvaluationStatus = Literal["completed", "partial", "failed"]


class EvaluationRunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    phase: EvaluationPhase
    system_name: str
    created_at: datetime | None = None
    manifest_version: str | None = None
    scenario_count: int = Field(ge=0)
    successful_scenario_count: int = Field(ge=0)
    failed_scenario_count: int = Field(ge=0)
    abstention_count: int = Field(ge=0)
    status: EvaluationStatus
    mean_total_latency_ms: float | None = Field(default=None, ge=0)


class EvaluationRunsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    runs: list[EvaluationRunSummary]


class EvaluationMetrics(BaseModel):
    """Metrics actually recorded by reports or safely derived from case outcomes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_count: int = Field(ge=0)
    successful_scenario_count: int = Field(ge=0)
    failed_scenario_count: int = Field(ge=0)
    abstention_count: int = Field(ge=0)
    mean_recall_at_k: float | None = None
    mean_precision_at_k: float | None = None
    mean_reciprocal_rank: float | None = None
    mean_ndcg_at_k: float | None = None
    workflow_completion_rate: float | None = None
    answer_completion_rate: float | None = None
    citation_validity_rate: float | None = None
    mean_retrieval_latency_ms: float | None = None
    mean_generation_latency_ms: float | None = None
    mean_total_latency_ms: float | None = None
    failed_investigation_rate: float | None = None
    mean_correction_count: float | None = None
    total_correction_attempts: int | None = None
    correction_trigger_rate: float | None = None
    verified_claim_count: int | None = None
    supported_claim_count: int | None = None
    partially_supported_claim_count: int | None = None
    unsupported_claim_count: int | None = None
    contradicted_claim_count: int | None = None
    unsupported_claim_rate: float | None = None
    contradicted_claim_rate: float | None = None
    manual_answer_quality_assessed: bool


class EvaluationScenarioSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str
    status: str
    correction_count: int | None = None
    retrieval_attempt_count: int | None = None
    retrieved_evidence_count: int | None = None
    recall_at_k: float | None = None
    answer_generation_attempted: bool | None = None
    answer_generation_completed: bool | None = None
    valid_citation_occurrences: int | None = None
    invalid_citation_occurrences: int | None = None
    citation_validity_rate: float | None = None
    retrieval_latency_ms: float | None = None
    generation_latency_ms: float | None = None
    total_latency_ms: float | None = None
    verification_status: str | None = None
    verified_claim_count: int | None = None
    supported_claim_count: int | None = None
    partially_supported_claim_count: int | None = None
    unsupported_claim_count: int | None = None
    contradicted_claim_count: int | None = None


class EvaluationReportDetail(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run: EvaluationRunSummary
    metrics: EvaluationMetrics
    scenarios: list[EvaluationScenarioSummary]
    methodology_note: str
