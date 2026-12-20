"""Operational metrics response derived from persisted IncidentIQ records."""

from pydantic import BaseModel, ConfigDict, Field


class IncidentIQMetrics(BaseModel):
    """Persisted incident and investigation totals and outcome rates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_incidents: int = Field(ge=0)
    incidents_by_status: dict[str, int]
    incidents_by_severity: dict[str, int]
    total_investigation_runs: int = Field(ge=0)
    investigations_by_status: dict[str, int]
    investigation_completion_rate: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Completed runs divided by all persisted runs; null when no runs exist.",
    )
    failed_investigation_count: int = Field(ge=0)
    insufficient_evidence_count: int = Field(ge=0)
    average_investigation_duration_ms: float | None = Field(
        default=None,
        ge=0,
        description="Mean recorded total latency; null when no runs have a duration.",
    )
