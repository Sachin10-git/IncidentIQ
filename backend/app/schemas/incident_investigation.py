"""REST response schema for a submitted incident investigation execution."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.schemas.investigation_report import InvestigationReport


class IncidentInvestigationResponse(BaseModel):
    """Execution identity, terminal status, and available investigation report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    incident_id: str
    run_id: str
    execution_status: Literal["completed", "insufficient_evidence", "failed"]
    report: InvestigationReport | None = None
    error_message: str | None = None
