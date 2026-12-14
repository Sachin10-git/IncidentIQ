"""Typed, provider-independent incident-query context extraction result."""

from pydantic import BaseModel, ConfigDict, Field


class IncidentContextAnalysis(BaseModel):
    """Conservative context extracted from the original query only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    original_incident_query: str
    service: str | None = None
    component: str | None = None
    environment: str | None = None
    version: str | None = None
    symptoms: list[str] = Field(default_factory=list)
