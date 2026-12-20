"""Tests for incident submission validation and SQLite persistence."""

import sqlite3

import pytest
from app.api.v1.incidents import get_incident_repository
from app.db.sqlite import SQLiteDatabase
from app.main import app
from app.schemas.incident import IncidentSubmissionRequest
from app.services.incidents import IncidentRepository
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path):
    repository = IncidentRepository(
        SQLiteDatabase(f"sqlite:///{tmp_path / 'submitted-incidents.sqlite3'}")
    )
    app.dependency_overrides[get_incident_repository] = lambda: repository
    with TestClient(app) as test_client:
        yield test_client, repository
    app.dependency_overrides.pop(get_incident_repository, None)


def test_submit_incident_returns_created_record_and_persists_it(client) -> None:
    test_client, repository = client
    payload = {
        "title": "Checkout errors after deployment",
        "description": "The checkout service returns HTTP 500 after release.",
        "affected_service": "commerce-checkout-api",
        "environment": "production",
        "severity": "high",
        "additional_context": {"deployment": "release-42", "region": "west"},
    }

    response = test_client.post("/api/incidents", json=payload)

    assert response.status_code == 201
    body = response.json()
    assert body["incident_id"]
    assert body["title"] == payload["title"]
    assert body["description"] == payload["description"]
    assert body["affected_service"] == payload["affected_service"]
    assert body["environment"] == payload["environment"]
    assert body["severity"] == "high"
    assert body["additional_context"] == payload["additional_context"]
    assert body["status"] == "submitted"
    assert body["created_at"].endswith("Z") or "+00:00" in body["created_at"]

    stored = repository.get(body["incident_id"])
    assert stored.model_dump(mode="json") == body


@pytest.mark.parametrize(
    "payload",
    [
        {"description": "Missing title", "severity": "high"},
        {"title": "Missing description", "severity": "medium"},
        {"title": " ", "description": "Description", "severity": "low"},
        {"title": "Title", "description": "  ", "severity": "critical"},
    ],
)
def test_missing_or_empty_required_fields_return_validation_error(client, payload) -> None:
    test_client, _repository = client
    response = test_client.post("/api/incidents", json=payload)
    assert response.status_code == 422


def test_invalid_severity_is_rejected(client) -> None:
    test_client, _repository = client
    response = test_client.post(
        "/api/incidents",
        json={"title": "An incident", "description": "Details", "severity": "urgent"},
    )
    assert response.status_code == 422


def test_optional_incident_fields_can_be_omitted(client) -> None:
    test_client, _repository = client
    response = test_client.post(
        "/api/incidents",
        json={"title": "An incident", "description": "Details", "severity": "low"},
    )
    assert response.status_code == 201
    assert response.json()["affected_service"] is None
    assert response.json()["environment"] is None
    assert response.json()["additional_context"] is None


def test_existing_submission_table_is_migrated_for_execution_statuses(tmp_path) -> None:
    database_path = tmp_path / "legacy-incidents.sqlite3"
    connection = sqlite3.connect(database_path)
    connection.execute(
        """
        CREATE TABLE incidents (
            incident_id TEXT PRIMARY KEY NOT NULL,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('submitted')),
            record_json TEXT NOT NULL
        )
        """
    )
    connection.commit()
    connection.close()

    repository = IncidentRepository(SQLiteDatabase(f"sqlite:///{database_path}"))
    created = repository.create(
        IncidentSubmissionRequest(
            title="Existing database incident",
            description="Legacy table should accept later statuses.",
            severity="medium",
        )
    )
    assert repository.update_status(created.incident_id, "investigating").status == "investigating"
