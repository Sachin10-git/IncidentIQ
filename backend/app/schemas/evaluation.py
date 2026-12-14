"""Schemas for the fixed Naive RAG representative-query evaluation."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.investigation import InvestigationResponse
from app.schemas.prompt import IncidentContext


class EvaluationCase(BaseModel):
    """One incident query with a separate evaluation-only ground-truth path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str = Field(pattern=r"^INC-00[1-6]$")
    query: str = Field(min_length=1)
    ground_truth_path: str = Field(min_length=1)
    incident_context: IncidentContext | None = None


class EvaluationManifest(BaseModel):
    """Versioned six-scenario manifest for repeatable baseline runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: str = Field(min_length=1)
    cases: list[EvaluationCase] = Field(min_length=6, max_length=6)

    @model_validator(mode="after")
    def validate_scenario_set(self) -> "EvaluationManifest":
        scenario_ids = [case.scenario_id for case in self.cases]
        expected_ids = [f"INC-{index:03d}" for index in range(1, 7)]
        if sorted(scenario_ids) != expected_ids:
            raise ValueError("Manifest must contain each of INC-001 through INC-006 exactly once.")
        for case in self.cases:
            expected_path = f"data/synthetic/scenarios/{case.scenario_id}/ground_truth.json"
            if case.ground_truth_path.replace("\\", "/") != expected_path:
                raise ValueError(
                    "Each ground_truth_path must point to its scenario ground_truth.json."
                )
        return self


class EvaluationCaseResult(BaseModel):
    """Per-query retrieval, citation, generation, and latency results."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str
    query: str
    investigation: InvestigationResponse
    relevant_document_ids: list[str]
    retrieved_document_ids: list[str]
    recall_at_k: float
    valid_citation_count: int = Field(ge=0)
    invalid_citation_count: int = Field(ge=0)
    citation_validity_rate: float | None = Field(default=None, ge=0, le=1)
    answer_generation_attempted: bool
    answer_generation_completed: bool


class EvaluationMetricSummary(BaseModel):
    """Aggregate automatic metrics; no root-cause correctness claim is made."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_count: int = Field(ge=0)
    mean_recall_at_k: float | None = Field(default=None, ge=0, le=1)
    citation_validity_rate: float | None = Field(default=None, ge=0, le=1)
    answer_completion_rate: float | None = Field(default=None, ge=0, le=1)
    mean_retrieval_latency_ms: float | None = Field(default=None, ge=0)
    mean_generation_latency_ms: float | None = Field(default=None, ge=0)
    mean_total_latency_ms: float | None = Field(default=None, ge=0)
    failed_investigation_count: int = Field(ge=0)
    answer_generation_attempt_count: int = Field(ge=0)
    citation_occurrence_count: int = Field(ge=0)
    manual_answer_quality_assessed: bool = False


class NaiveRAGEvaluationReport(BaseModel):
    """Evaluation results plus a summary of automatic baseline metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: str
    cases: list[EvaluationCaseResult]
    summary: EvaluationMetricSummary
