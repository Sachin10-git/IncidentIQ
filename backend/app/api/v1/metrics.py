"""Operational metrics API endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.v1.incidents import (
    get_incident_repository,
    get_investigation_run_repository,
)
from app.schemas.metrics import IncidentIQMetrics
from app.services.incidents import IncidentPersistenceError, IncidentRepository
from app.services.investigation_runs import (
    InvestigationPersistenceError,
    InvestigationRunRepository,
)
from app.services.metrics import collect_metrics

router = APIRouter(prefix="/api/metrics", tags=["metrics"])


@router.get("", response_model=IncidentIQMetrics)
def get_metrics(
    incident_repository: Annotated[IncidentRepository, Depends(get_incident_repository)],
    run_repository: Annotated[
        InvestigationRunRepository, Depends(get_investigation_run_repository)
    ],
) -> IncidentIQMetrics:
    """Return counts and durations derived from the configured SQLite database."""

    try:
        return collect_metrics(incident_repository, run_repository)
    except (IncidentPersistenceError, InvestigationPersistenceError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Operational metrics are currently unavailable.",
        ) from exc
