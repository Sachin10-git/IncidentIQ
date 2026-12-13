"""Provider-independent schemas for incident prompt construction."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

PROMPT_VERSION = "1.0"


class IncidentContext(BaseModel):
    """Optional caller-supplied incident details for prompt context."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    service: str | None = None
    component: str | None = None
    environment: str | None = None
    application_version: str | None = None
    incident_timestamp: datetime | str | None = None


class StructuredPrompt(BaseModel):
    """Structured system and user prompt with evidence budget accounting."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    system_prompt: str
    user_prompt: str
    included_evidence_ids: list[str]
    excluded_evidence_ids: list[str]
    evidence_token_count: int
    prompt_version: str = PROMPT_VERSION
    original_incident_query: str
