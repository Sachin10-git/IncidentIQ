"""Tests for filtered incident and investigation history responses."""

from datetime import UTC, datetime, timedelta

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
def history_context(tmp_path):
    database = SQLiteDatabase(f"sqlite:///{tmp_path / 'incident-history.sqlite3'}")
    incidents = IncidentRepository(database)
    runs = InvestigationRunRepository(database)
    app.dependency_overrides[get_incident_repository] = lambda: incidents
    app.dependency_overrides[get_investigation_run_repository] = lambda: runs
    with TestClient(app) as client:
        yield client, incidents, runs
    app.dependency_overrides.pop(get_incident_repository, None)
    app.dependency_overrides.pop(get_investigation_run_repository, None)


def create_incident(repository, title="Database pool incident"):
    return repository.create(
        IncidentSubmissionRequest(
            title=title,
            description="Requests fail when the database pool is exhausted.",
            affected_service="orders-api",
            environment="production",
            severity="high",
            additional_context={"component": "database connection pool"},
        )
    )


def add_run(repository, incident_id, run_id, created_at, *, status="completed", metadata=None):
    return repository.create_run(
        InvestigationRunRecord(
            run_id=run_id,
            incident_id=incident_id,
            created_at=created_at,
            updated_at=created_at + timedelta(seconds=2),
            status=status,
            original_incident_query="Database pool incident",
            latency=StageLatencies(total_pipeline_latency_ms=1234.5),
            failed_stage="investigation_generation" if status == "failed" else None,
            error_category="llm_rate_limit_error" if status == "failed" else None,
            error_message=(
                "private provider body must not be exposed" if status == "failed" else None
            ),
            workflow_metadata=metadata or {"workflow_status": status},
        )
    )


def test_existing_incident_without_runs_returns_empty_history(history_context):
    client, incidents, _runs = history_context
    incident = create_incident(incidents)

    response = client.get(f"/api/incidents/{incident.incident_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["incident"]["incident_id"] == incident.incident_id
    assert body["incident"]["status"] == "submitted"
    assert body["incident"]["created_at"]
    assert body["investigation_history"] == []


def test_multiple_runs_are_associated_filtered_and_chronological(history_context):
    client, incidents, runs = history_context
    incident = create_incident(incidents)
    other = create_incident(incidents, "Other incident")
    start = datetime(2026, 1, 1, tzinfo=UTC)
    add_run(runs, incident.incident_id, "run-later", start + timedelta(minutes=2))
    add_run(runs, incident.incident_id, "run-earlier", start)
    add_run(runs, other.incident_id, "run-other", start + timedelta(minutes=1))

    response = client.get(f"/api/incidents/{incident.incident_id}")

    assert response.status_code == 200
    history = response.json()["investigation_history"]
    assert [entry["run_id"] for entry in history] == ["run-earlier", "run-later"]
    assert [entry["execution_status"] for entry in history] == ["completed", "completed"]
    assert all(entry["duration_ms"] == 1234.5 for entry in history)
    assert all(entry["completed_at"] is not None for entry in history)
    assert all("workflow_metadata" not in entry for entry in history)


def test_report_is_projected_and_missing_report_fields_are_safe(history_context):
    client, incidents, runs = history_context
    incident = create_incident(incidents)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    add_run(
        runs,
        incident.incident_id,
        "run-with-report",
        start,
        metadata={
            "workflow_status": "completed",
            "investigation_report": {
                "status": "completed",
                "original_incident_query": "Database pool incident",
                "incident_summary": "The pool was exhausted.",
                "observed_facts": [],
                "root_cause_hypotheses": [],
                "conflicting_evidence_ids": [],
                "uncertainty": "Root cause is unconfirmed.",
                "diagnostic_steps": [],
                "evidence_gaps": [],
                "limitations": [],
                "raw_answer_text": "PRIVATE RAW PROVIDER TEXT",
                "provider": "groq",
                "model": "internal-model-metadata",
            },
        },
    )
    add_run(
        runs,
        incident.incident_id,
        "run-without-report",
        start + timedelta(minutes=1),
        status="failed",
        metadata={"workflow_status": "failed"},
    )

    response = client.get(f"/api/incidents/{incident.incident_id}")

    assert response.status_code == 200
    first, second = response.json()["investigation_history"]
    assert first["report"]["incident_summary"] == "The pool was exhausted."
    assert "raw_answer_text" not in first["report"]
    assert "provider" not in first["report"]
    assert second["report"] is None
    assert second["failure"] == {
        "failed_stage": "investigation_generation",
        "error_category": "llm_rate_limit_error",
        "message": "Investigation failed.",
    }
    assert "PRIVATE RAW PROVIDER TEXT" not in response.text
    assert "private provider body" not in response.text


def test_missing_incident_returns_404(history_context):
    client, _incidents, _runs = history_context
    response = client.get("/api/incidents/not-present")
    assert response.status_code == 404
    assert response.json()["detail"] == "Incident was not found."
