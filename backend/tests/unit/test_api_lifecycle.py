"""Cross-endpoint lifecycle coverage using temporary SQLite and mocked graphs."""

import json

from app.api.v1.incidents import (
    get_incident_repository,
    get_investigation_run_repository,
    get_investigation_workflow,
)
from app.db.sqlite import SQLiteDatabase
from app.main import app
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.investigation_report import InvestigationReport
from app.services.incidents import IncidentRepository
from app.services.investigation_runs import InvestigationRunRepository
from fastapi.testclient import TestClient


class LifecycleGraph:
    """Provide separate invoke/stream contracts without external services."""

    def __init__(self) -> None:
        self.invoke_calls = 0
        self.stream_calls = 0
        self.input_state = None

    def _result(self, state):
        evidence = RetrievalResult(
            rank=1,
            score=0.95,
            point_id="mock-point",
            payload={},
            document_id="mock-document",
            chunk_id="mock-chunk",
            source_type="synthetic",
            service="checkout-api",
            component="HTTP handler",
            environment="production",
            text="The checkout API returned HTTP 500 after deployment.",
            source_name="mock incident record",
            source_url="https://example.test/mock-evidence",
            version="1.2.3",
            document_type="incident_report",
            scenario_id="API-LIFECYCLE",
        )
        report = InvestigationReport(
            status="completed",
            original_incident_query="query",
            incident_summary="The checkout API returned HTTP 500 after deployment.",
            uncertainty="The evidence does not establish a confirmed root cause.",
            limitations=["Root cause remains unconfirmed."],
        )
        return {
            **state,
            "workflow_status": "completed",
            "selected_evidence": [evidence],
            "investigation_report": report,
            "correction_count": 0,
            "retrieval_history": [],
            "grading_history": [],
        }

    def invoke(self, state):
        self.invoke_calls += 1
        self.input_state = state
        return self._result(state)

    def stream(self, state, *, stream_mode):
        self.stream_calls += 1
        assert stream_mode == "updates"
        yield {"context_analyzer": {"workflow_status": "running"}}
        yield {"evidence_abstention": {"workflow_status": "completed"}}


def test_incident_lifecycle_is_consistent_across_api_endpoints(tmp_path) -> None:
    database = SQLiteDatabase(f"sqlite:///{tmp_path / 'api-lifecycle.sqlite3'}")
    incidents = IncidentRepository(database)
    runs = InvestigationRunRepository(database)
    graph = LifecycleGraph()
    app.dependency_overrides[get_incident_repository] = lambda: incidents
    app.dependency_overrides[get_investigation_run_repository] = lambda: runs
    app.dependency_overrides[get_investigation_workflow] = lambda: graph

    try:
        with TestClient(app) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            assert health.json() == {"application": "IncidentIQ", "status": "healthy"}

            openapi = client.get("/openapi.json")
            assert openapi.status_code == 200
            paths = openapi.json()["paths"]
            assert {
                "/api/health",
                "/api/incidents",
                "/api/incidents/{incident_id}",
                "/api/incidents/{incident_id}/investigate",
                "/api/incidents/{incident_id}/events",
                "/api/documents",
                "/api/metrics",
            } <= paths.keys()

            submission = {
                "title": "Checkout failures after deployment",
                "description": "The checkout API returns HTTP 500 after release.",
                "affected_service": "checkout-api",
                "environment": "production",
                "severity": "high",
                "additional_context": {"component": "HTTP handler"},
            }
            submitted = client.post("/api/incidents", json=submission)
            assert submitted.status_code == 201
            incident_id = submitted.json()["incident_id"]
            assert submitted.json()["status"] == "submitted"
            assert "record_json" not in submitted.json()

            initial_history = client.get(f"/api/incidents/{incident_id}")
            assert initial_history.status_code == 200
            assert initial_history.json()["investigation_history"] == []

            execution = client.post(f"/api/incidents/{incident_id}/investigate")
            assert execution.status_code == 200
            result = execution.json()
            assert result["incident_id"] == incident_id
            assert result["execution_status"] == "completed"
            first_run_id = result["run_id"]
            assert first_run_id
            assert "workflow_metadata" not in result
            assert graph.invoke_calls == 1
            assert graph.input_state["original_incident_query"].startswith(
                "Incident: Checkout failures after deployment"
            )

            history = client.get(f"/api/incidents/{incident_id}")
            assert history.status_code == 200
            history_body = history.json()
            assert history_body["incident"]["status"] == "completed"
            assert [item["run_id"] for item in history_body["investigation_history"]] == [
                first_run_id
            ]
            assert history_body["investigation_history"][0]["execution_status"] == "completed"
            assert history_body["investigation_history"][0]["report"]["incident_summary"]
            assert "workflow_metadata" not in history.text

            metrics = client.get("/api/metrics")
            assert metrics.status_code == 200
            metrics_body = metrics.json()
            assert metrics_body["total_incidents"] == 1
            assert metrics_body["total_investigation_runs"] == 1
            assert metrics_body["investigations_by_status"]["completed"] == 1
            assert metrics_body["incidents_by_status"]["completed"] == 1

            # SSE is a separate request and must use exactly one stream execution.
            stream_response = client.get(f"/api/incidents/{incident_id}/events")
            assert stream_response.status_code == 200
            assert stream_response.headers["content-type"].startswith("text/event-stream")
            event_blocks = stream_response.text.strip().split("\n\n")
            terminal = json.loads(next(line[6:] for line in event_blocks[-1].splitlines()
                                       if line.startswith("data: ")))
            assert terminal["event_type"] == "investigation_completed"
            assert terminal["incident_id"] == incident_id
            assert terminal["run_id"] != first_run_id
            assert graph.stream_calls == 1
            assert graph.invoke_calls == 1

            final_history = client.get(f"/api/incidents/{incident_id}").json()
            assert len(final_history["investigation_history"]) == 2
            assert [run["run_id"] for run in final_history["investigation_history"]] == [
                first_run_id,
                terminal["run_id"],
            ]
            final_metrics = client.get("/api/metrics").json()
            assert final_metrics["total_investigation_runs"] == 2
            assert final_metrics["investigations_by_status"]["completed"] == 2
    finally:
        app.dependency_overrides.pop(get_incident_repository, None)
        app.dependency_overrides.pop(get_investigation_run_repository, None)
        app.dependency_overrides.pop(get_investigation_workflow, None)


def test_api_returns_404_for_missing_incident_resources(tmp_path) -> None:
    database = SQLiteDatabase(f"sqlite:///{tmp_path / 'api-missing.sqlite3'}")
    app.dependency_overrides[get_incident_repository] = lambda: IncidentRepository(database)
    app.dependency_overrides[get_investigation_run_repository] = lambda: InvestigationRunRepository(
        database
    )
    try:
        with TestClient(app) as client:
            assert client.get("/api/incidents/absent").status_code == 404
            assert client.post("/api/incidents/absent/investigate").status_code == 404
            assert client.get("/api/incidents/absent/events").status_code == 404
    finally:
        app.dependency_overrides.pop(get_incident_repository, None)
        app.dependency_overrides.pop(get_investigation_run_repository, None)
        app.dependency_overrides.pop(get_investigation_workflow, None)
