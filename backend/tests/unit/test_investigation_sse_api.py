"""Mocked SSE integration tests for one-pass graph progress reporting."""

import json

import pytest
from app.api.v1.incidents import (
    get_incident_repository,
    get_investigation_run_repository,
    get_investigation_workflow,
)
from app.db.sqlite import SQLiteDatabase
from app.main import app
from app.schemas.incident import IncidentSubmissionRequest
from app.services.incidents import IncidentRepository
from app.services.investigation_runs import InvestigationRunRepository
from fastapi.testclient import TestClient


@pytest.fixture
def sse_context(tmp_path):
    database = SQLiteDatabase(f"sqlite:///{tmp_path / 'sse.sqlite3'}")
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
            title="Billing API returns HTTP 500",
            description="Failures started after deployment.",
            affected_service="billing-api",
            environment="production",
            severity="high",
        )
    )


class StreamingGraph:
    def __init__(self, terminal_status="completed"):
        self.terminal_status = terminal_status
        self.stream_calls = 0
        self.invoke_calls = 0

    def invoke(self, _state):
        self.invoke_calls += 1
        raise AssertionError("SSE must execute via one graph stream, not invoke as well")

    def stream(self, state, *, stream_mode):
        self.stream_calls += 1
        assert stream_mode == "updates"
        nodes = [
            "context_analyzer",
            "retriever",
            "reranker",
            "evidence_grader",
        ]
        if self.terminal_status == "completed":
            nodes.extend(
                ["evidence_correlation", "investigation_generator", "evidence_verifier"]
            )
        elif self.terminal_status == "insufficient_evidence":
            nodes.append("evidence_abstention")
        else:
            nodes.extend(["evidence_correlation", "investigation_generator"])

        for index, node in enumerate(nodes):
            partial = {"workflow_status": "running"}
            if node == nodes[-1]:
                partial["workflow_status"] = self.terminal_status
                if self.terminal_status == "failed":
                    partial["failed_stage"] = "investigation_generation"
                    partial["error_category"] = "llm_rate_limit_error"
            yield {node: partial}


def parse_events(body):
    parsed = []
    for block in body.strip().split("\n\n"):
        lines = block.splitlines()
        event_name = next(line[7:] for line in lines if line.startswith("event: "))
        data_line = next(line[6:] for line in lines if line.startswith("data: "))
        parsed.append((event_name, json.loads(data_line)))
    return parsed


def test_sse_streams_ordered_progress_and_runs_graph_exactly_once(sse_context):
    client, incidents, runs = sse_context
    incident = create_incident(incidents)
    graph = StreamingGraph()
    app.dependency_overrides[get_investigation_workflow] = lambda: graph

    response = client.get(f"/api/incidents/{incident.incident_id}/events")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_events(response.text)
    names = [name for name, _payload in events]
    assert names == [
        "investigation_started",
        "context_analysis",
        "evidence_retrieval",
        "evidence_reranking",
        "evidence_grading",
        "evidence_correlation",
        "investigation_generation",
        "evidence_verification",
        "investigation_completed",
    ]
    assert graph.stream_calls == 1
    assert graph.invoke_calls == 0
    run_id = events[0][1]["run_id"]
    assert run_id
    assert all(payload["incident_id"] == incident.incident_id for _, payload in events)
    assert all(payload["run_id"] == run_id for _, payload in events)
    assert all(payload["event_type"] == name for name, payload in events)
    assert all(payload["timestamp"].endswith("+00:00") for _, payload in events)
    assert all(
        set(payload) == {"incident_id", "run_id", "event_type", "timestamp", "progress"}
        and all(key in {"status", "correction_count"} for key in payload["progress"])
        for _, payload in events
    )
    assert runs.get_run(run_id).status == "completed"
    assert incidents.get(incident.incident_id).status == "completed"


@pytest.mark.parametrize(
    ("terminal_status", "event_name"),
    [
        ("failed", "investigation_failed"),
        ("insufficient_evidence", "investigation_insufficient_evidence"),
    ],
)
def test_sse_emits_actual_failed_and_abstention_terminal_statuses(
    sse_context, terminal_status, event_name
):
    client, incidents, runs = sse_context
    incident = create_incident(incidents)
    graph = StreamingGraph(terminal_status)
    app.dependency_overrides[get_investigation_workflow] = lambda: graph

    response = client.get(f"/api/incidents/{incident.incident_id}/events")

    assert response.status_code == 200
    events = parse_events(response.text)
    assert events[-1][0] == event_name
    assert events[-1][1]["progress"]["status"] == terminal_status
    assert graph.stream_calls == 1
    assert len(runs.list_runs(limit=10)) == 1
    assert incidents.get(incident.incident_id).status == terminal_status


def test_sse_missing_incident_returns_404_without_running_graph(sse_context):
    client, _incidents, _runs = sse_context
    graph = StreamingGraph()
    app.dependency_overrides[get_investigation_workflow] = lambda: graph

    response = client.get("/api/incidents/missing/events")

    assert response.status_code == 404
    assert graph.stream_calls == 0


def test_sse_rejects_concurrent_execution_for_same_incident(sse_context):
    client, incidents, _runs = sse_context
    incident = create_incident(incidents)
    incidents.update_status(incident.incident_id, "investigating")
    graph = StreamingGraph()
    app.dependency_overrides[get_investigation_workflow] = lambda: graph

    response = client.get(f"/api/incidents/{incident.incident_id}/events")

    assert response.status_code == 409
    assert graph.stream_calls == 0
