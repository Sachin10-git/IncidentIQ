"""Tests for the FastAPI application foundation."""

from app.main import app
from fastapi.testclient import TestClient


def test_application_has_incidentiq_metadata() -> None:
    assert app.title == "IncidentIQ"
    assert app.version == "0.1.0"


def test_health_endpoint_reports_application_and_service_status() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"application": "IncidentIQ", "status": "healthy"}
