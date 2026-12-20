"""API tests for metrics derived from temporary persisted application records."""

from datetime import UTC, datetime

import pytest
from app.api.v1.incidents import get_incident_repository, get_investigation_run_repository
from app.db.sqlite import SQLiteDatabase
from app.main import app
from app.schemas.incident import IncidentSubmissionRequest
from app.schemas.investigation import InvestigationRunRecord, StageLatencies
from app.services.incidents import IncidentRepository
from app.services.investigation_runs import InvestigationRunRepository
from fastapi.testclient import TestClient


@pytest.fixture
def metrics_context(tmp_path):
    database = SQLiteDatabase(f"sqlite:///{tmp_path / 'metrics.sqlite3'}")
    incidents = IncidentRepository(database)
    runs = InvestigationRunRepository(database)
    app.dependency_overrides[get_incident_repository] = lambda: incidents
    app.dependency_overrides[get_investigation_run_repository] = lambda: runs
    with TestClient(app) as client:
        yield client, incidents, runs
    app.dependency_overrides.pop(get_incident_repository, None)
    app.dependency_overrides.pop(get_investigation_run_repository, None)


def incident(repository, title, severity, service=None):
    return repository.create(
        IncidentSubmissionRequest(
            title=title,
            description="A persisted test incident.",
            severity=severity,
            affected_service=service,
        )
    )


def run(repository, run_id, *, db_status, workflow_status=None, duration=None):
    repository.create_run(
        InvestigationRunRecord(
            run_id=run_id,
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
            original_incident_query=f"query {run_id}",
            status=db_status,
            latency=StageLatencies(total_pipeline_latency_ms=duration),
            workflow_metadata={"workflow_status": workflow_status}
            if workflow_status
            else None,
        )
    )


def test_empty_database_returns_zero_counts_and_null_aggregates(metrics_context):
    client, _incidents, _runs = metrics_context

    response = client.get("/api/metrics")

    assert response.status_code == 200
    assert response.json() == {
        "total_incidents": 0,
        "incidents_by_status": {
            "submitted": 0,
            "investigating": 0,
            "completed": 0,
            "insufficient_evidence": 0,
            "failed": 0,
        },
        "incidents_by_severity": {"low": 0, "medium": 0, "high": 0, "critical": 0},
        "incidents_by_service": [],
        "total_investigation_runs": 0,
        "investigations_by_status": {
            "in_progress": 0,
            "completed": 0,
            "insufficient_evidence": 0,
            "failed": 0,
        },
        "investigation_completion_rate": None,
        "failed_investigation_count": 0,
        "insufficient_evidence_count": 0,
        "average_investigation_duration_ms": None,
    }


def test_populated_metrics_reflect_persisted_statuses_and_durations(metrics_context):
    client, incidents, runs = metrics_context
    incident(incidents, "Submitted", "low")
    completed = incident(incidents, "Completed", "high")
    failed = incident(incidents, "Failed", "high")
    incidents.update_status(completed.incident_id, "completed")
    incidents.update_status(failed.incident_id, "failed")

    run(runs, "run-completed", db_status="completed", duration=1000.0)
    run(runs, "run-failed", db_status="failed", workflow_status="failed", duration=3000.0)
    run(
        runs,
        "run-abstained",
        db_status="completed",
        workflow_status="insufficient_evidence",
    )
    run(runs, "run-active", db_status="in_progress")

    response = client.get("/api/metrics")

    assert response.status_code == 200
    body = response.json()
    assert body["total_incidents"] == 3
    assert body["incidents_by_status"] == {
        "submitted": 1,
        "investigating": 0,
        "completed": 1,
        "insufficient_evidence": 0,
        "failed": 1,
    }
    assert body["incidents_by_severity"] == {
        "low": 1,
        "medium": 0,
        "high": 2,
        "critical": 0,
    }
    assert body["incidents_by_service"] == [{"service": None, "count": 3}]
    assert body["total_investigation_runs"] == 4
    assert body["investigations_by_status"] == {
        "in_progress": 1,
        "completed": 1,
        "insufficient_evidence": 1,
        "failed": 1,
    }
    assert body["investigation_completion_rate"] == 0.25
    assert body["failed_investigation_count"] == 1
    assert body["insufficient_evidence_count"] == 1
    assert body["average_investigation_duration_ms"] == 2000.0


def test_service_distribution_aggregates_all_incidents_and_groups_unassigned(metrics_context):
    client, incidents, _runs = metrics_context
    incident(incidents, "Orders 1", "low", service="orders-api")
    incident(incidents, "Orders 2", "medium", service="orders-api")
    incident(incidents, "Billing", "high", service="billing-api")
    incident(incidents, "Unassigned", "low")

    response = client.get("/api/metrics")

    assert response.status_code == 200
    assert response.json()["incidents_by_service"] == [
        {"service": "orders-api", "count": 2},
        {"service": "billing-api", "count": 1},
        {"service": None, "count": 1},
    ]
