"""Mocked API tests for execution of the compiled Phase 4 workflow."""

import pytest
from app.api.v1.incidents import (
    get_incident_repository,
    get_investigation_run_repository,
    get_investigation_workflow,
)
from app.db.sqlite import SQLiteDatabase
from app.main import app
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.evidence_correlation import EvidenceCorrelationResult
from app.schemas.incident import IncidentSubmissionRequest, IncidentSubmissionResponse
from app.schemas.investigation_report import InvestigationReport
from app.services.incident_investigation import _incident_graph_input
from app.services.incidents import IncidentRepository
from app.services.investigation_runs import InvestigationRunRepository
from fastapi.testclient import TestClient


@pytest.fixture
def api_context(tmp_path):
    database = SQLiteDatabase(f"sqlite:///{tmp_path / 'investigation-api.sqlite3'}")
    incidents = IncidentRepository(database)
    runs = InvestigationRunRepository(database)
    app.dependency_overrides[get_incident_repository] = lambda: incidents
    app.dependency_overrides[get_investigation_run_repository] = lambda: runs
    with TestClient(app) as client:
        yield client, incidents, runs
    app.dependency_overrides.pop(get_incident_repository, None)
    app.dependency_overrides.pop(get_investigation_run_repository, None)
    app.dependency_overrides.pop(get_investigation_workflow, None)


def create_incident(repository):
    return repository.create(
        IncidentSubmissionRequest(
            title="Checkout API errors after release",
            description="The service returns HTTP 500 after the latest deployment.",
            affected_service="commerce-checkout-api",
            environment="production",
            severity="high",
            additional_context={
                "component": "HTTP handler",
                "application_version": "2.4.1",
                "symptoms": ["HTTP 500", "deployment-related"],
            },
        )
    )


def test_additional_technical_context_is_available_to_the_investigation_query():
    incident = IncidentSubmissionRequest(
        title="Checkout errors",
        description="The service returns HTTP 500.",
        affected_service="checkout-api",
        environment="production",
        severity="high",
        additional_context={
            "application_version": "2.4.1",
            "error_logs": "Database timeout after deploy",
            "deployment_context": "Release 42 replaced the pool configuration",
            "additional_investigation_context": "Compare the previous release behavior",
        },
    )
    stored_incident = IncidentSubmissionResponse(
        incident_id="incident-context-test",
        **incident.model_dump(),
    )

    query, context, _symptoms = _incident_graph_input(stored_incident)

    assert context is not None
    assert context.application_version == "2.4.1"
    assert "Error logs and messages:\nDatabase timeout after deploy" in query
    assert "Deployment context:\nRelease 42 replaced the pool configuration" in query
    assert "Additional investigation context:\nCompare the previous release behavior" in query


class SuccessfulGraph:
    def __init__(self, report=None, on_invoke=None):
        self.input_state = None
        self.on_invoke = on_invoke
        self.report = report or InvestigationReport(
            status="completed",
            original_incident_query="query",
            incident_summary="Observed HTTP 500 errors after release.",
            uncertainty="The evidence does not establish a root cause.",
            limitations=["Root cause remains unconfirmed."],
        )

    def invoke(self, state):
        self.input_state = state
        if self.on_invoke is not None:
            self.on_invoke(state)
        item = RetrievalResult(
            rank=1,
            score=0.91,
            point_id="point-1",
            payload={},
            document_id="doc-1",
            chunk_id="chunk-1",
            source_type="synthetic",
            service="commerce-checkout-api",
            component="HTTP handler",
            environment="production",
            text="The checkout API returned HTTP 500 after release.",
            source_name="incident report",
            source_url="https://example.test/evidence",
            version="2.4.1",
            document_type="incident_report",
            scenario_id="INC-005",
        )
        return {
            **state,
            "workflow_status": "completed",
            "selected_evidence": [item],
            "investigation_report": self.report,
            "correction_count": 0,
            "retrieval_history": [],
            "grading_history": [],
            "evidence_correlation": EvidenceCorrelationResult(original_incident_query="query"),
        }


def test_investigate_executes_graph_maps_context_and_persists_association(api_context):
    client, incidents, runs = api_context
    incident = create_incident(incidents)
    def assert_in_progress(_state):
        assert incidents.get(incident.incident_id).status == "investigating"
        assert runs.list_runs(limit=1)[0].status == "in_progress"

    graph = SuccessfulGraph(on_invoke=assert_in_progress)
    app.dependency_overrides[get_investigation_workflow] = lambda: graph

    response = client.post(f"/api/incidents/{incident.incident_id}/investigate")

    assert response.status_code == 200
    body = response.json()
    assert body["incident_id"] == incident.incident_id
    assert body["run_id"]
    assert body["execution_status"] == "completed"
    assert body["report"]["incident_summary"].startswith("Observed HTTP 500")

    graph_state = graph.input_state
    assert graph_state["original_incident_query"] == (
        "Incident: Checkout API errors after release\n"
        "Severity: high\n\n"
        "The service returns HTTP 500 after the latest deployment."
    )
    assert graph_state["incident_context"].service == "commerce-checkout-api"
    assert graph_state["incident_context"].component == "HTTP handler"
    assert graph_state["incident_context"].environment == "production"
    assert graph_state["incident_context"].application_version == "2.4.1"
    assert graph_state["incident_symptoms"] == ["HTTP 500", "deployment-related"]

    stored_run = runs.get_run(body["run_id"])
    assert stored_run.incident_id == incident.incident_id
    assert stored_run.status == "completed"
    assert stored_run.retrieved_evidence[0].chunk_id == "chunk-1"
    assert stored_run.workflow_metadata["workflow_status"] == "completed"
    assert (
        stored_run.workflow_metadata["evidence_correlation"]["original_incident_query"]
        == "query"
    )
    assert incidents.get(incident.incident_id).status == "completed"


def test_missing_incident_returns_404_without_graph_invocation(api_context):
    client, _incidents, _runs = api_context

    class ForbiddenGraph:
        def invoke(self, _state):
            pytest.fail("graph must not run for a missing incident")

    app.dependency_overrides[get_investigation_workflow] = lambda: ForbiddenGraph()
    response = client.post("/api/incidents/missing-id/investigate")
    assert response.status_code == 404
    assert response.json()["detail"] == "Incident was not found."


def test_workflow_exception_is_safely_persisted_with_internal_diagnostics(api_context, caplog):
    client, incidents, runs = api_context
    incident = create_incident(incidents)

    class FailingGraph:
        def invoke(self, _state):
            raise RuntimeError("provider body gsk_TEST_SECRET must not be exposed") from ValueError(
                "Authorization: Bearer sensitive-provider-value"
            )

    app.dependency_overrides[get_investigation_workflow] = lambda: FailingGraph()
    response = client.post(f"/api/incidents/{incident.incident_id}/investigate")

    assert response.status_code == 200
    body = response.json()
    assert body["execution_status"] == "failed"
    assert body["error_message"] == "Investigation workflow failed."
    assert "gsk_TEST_SECRET" not in response.text
    run = runs.get_run(body["run_id"])
    assert run.incident_id == incident.incident_id
    assert run.status == "failed"
    assert run.failed_stage == "workflow_execution"
    assert run.error_category == "unknown_error"
    assert incidents.get(incident.incident_id).status == "failed"
    diagnostic = run.workflow_metadata["workflow_execution_diagnostic"]
    assert diagnostic["incident_id"] == incident.incident_id
    assert diagnostic["run_id"] == body["run_id"]
    assert diagnostic["failed_stage"] == "workflow_execution"
    assert diagnostic["exception_type"] == "RuntimeError"
    assert any(frame["function"] == "invoke" for frame in diagnostic["traceback"])
    assert diagnostic["cause_chain"][0]["exception_type"] == "ValueError"
    assert "gsk_TEST_SECRET" not in caplog.text
    assert "sensitive-provider-value" not in caplog.text
    assert "gsk_TEST_SECRET" not in str(diagnostic)
    assert "sensitive-provider-value" not in str(diagnostic)
