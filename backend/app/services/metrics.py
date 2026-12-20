"""Build operational metrics from persisted incident and run repositories."""

from app.schemas.metrics import IncidentIQMetrics
from app.services.incidents import IncidentRepository
from app.services.investigation_runs import InvestigationRunRepository

_INCIDENT_STATUSES = (
    "submitted",
    "investigating",
    "completed",
    "insufficient_evidence",
    "failed",
)
_INCIDENT_SEVERITIES = ("low", "medium", "high", "critical")
_INVESTIGATION_STATUSES = (
    "in_progress",
    "completed",
    "insufficient_evidence",
    "failed",
)


def collect_metrics(
    incident_repository: IncidentRepository,
    run_repository: InvestigationRunRepository,
) -> IncidentIQMetrics:
    """Compute a response from actual rows, with zero-filled status distributions."""

    incident_metrics = incident_repository.aggregate_metrics()
    run_metrics = run_repository.aggregate_metrics()
    incident_statuses = {
        status: incident_metrics["by_status"].get(status, 0) for status in _INCIDENT_STATUSES
    }
    severity_counts = {
        severity: incident_metrics["by_severity"].get(severity, 0)
        for severity in _INCIDENT_SEVERITIES
    }
    run_statuses = {
        status: run_metrics["by_status"].get(status, 0) for status in _INVESTIGATION_STATUSES
    }
    total_runs = run_metrics["total_count"]
    completion_rate = run_statuses["completed"] / total_runs if total_runs else None
    return IncidentIQMetrics(
        total_incidents=sum(incident_statuses.values()),
        incidents_by_status=incident_statuses,
        incidents_by_severity=severity_counts,
        incidents_by_service=incident_metrics["by_service"],
        total_investigation_runs=total_runs,
        investigations_by_status=run_statuses,
        investigation_completion_rate=completion_rate,
        failed_investigation_count=run_statuses["failed"],
        insufficient_evidence_count=run_statuses["insufficient_evidence"],
        average_investigation_duration_ms=run_metrics["average_duration_ms"],
    )
