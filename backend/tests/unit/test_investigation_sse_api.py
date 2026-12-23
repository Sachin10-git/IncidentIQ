"""Mocked SSE integration tests for one-pass graph progress reporting."""

import asyncio
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from io import StringIO

import pytest
from app.api.v1 import incidents as incidents_api
from app.api.v1.incidents import (
    get_incident_repository,
    get_investigation_run_repository,
    get_investigation_workflow,
)
from app.core.config import get_settings
from app.db.sqlite import SQLiteDatabase
from app.main import app
from app.schemas.incident import IncidentSubmissionRequest
from app.services.incident_investigation import (
    ProgressStreamDisconnected,
    execute_incident_investigation,
)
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


@contextmanager
def capture_lifecycle_logger() -> Iterator[StringIO]:
    handler = next(
        item
        for item in incidents_api._logger.handlers
        if getattr(item, "_incidentiq_sse_lifecycle", False)
    )
    original_stream = handler.stream
    output = StringIO()
    handler.setStream(output)
    try:
        yield output
    finally:
        handler.setStream(original_stream)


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


def test_sse_heartbeat_during_blocked_node_preserves_actual_event_order(
    sse_context, monkeypatch
):
    _client, incidents, runs = sse_context
    incident = create_incident(incidents)
    monkeypatch.setattr(incidents_api, "_SSE_HEARTBEAT_INTERVAL_SECONDS", 0.01)

    class PausedGraph:
        def __init__(self):
            self.waiting = threading.Event()
            self.release = threading.Event()
            self.completed = False
            self.stream_calls = 0

        def stream(self, _state, *, stream_mode):
            self.stream_calls += 1
            assert stream_mode == "updates"
            yield {"context_analyzer": {}}
            self.waiting.set()
            assert self.release.wait(timeout=2)
            yield {"evidence_abstention": {"workflow_status": "insufficient_evidence"}}
            self.completed = True

    graph = PausedGraph()
    response = incidents_api.stream_incident_investigation_events(
        incident.incident_id,
        incident_repository=incidents,
        run_repository=runs,
        graph=graph,
        settings=get_settings(),
    )

    async def consume_stream():
        iterator = response.body_iterator
        try:
            initial_chunks = []
            while True:
                chunk = await anext(iterator)
                initial_chunks.append(chunk)
                if "event: investigation_started\n" in chunk:
                    break
            first = initial_chunks[-1]
            context_event = ""
            while "event: context_analysis\n" not in context_event:
                context_event = await anext(iterator)
            assert "event: investigation_started\n" in first
            assert "event: context_analysis\n" in context_event
            assert await asyncio.to_thread(graph.waiting.wait, 1)
            heartbeat = await asyncio.wait_for(anext(iterator), timeout=1)
            assert heartbeat == ": keep-alive\n\n"
            assert not graph.completed
            graph.release.set()
            remaining = []
            async for chunk in iterator:
                remaining.append(chunk)
            return initial_chunks, context_event, remaining
        finally:
            graph.release.set()
            await iterator.aclose()

    with capture_lifecycle_logger() as lifecycle_log:
        initial_chunks, context_event, remaining = asyncio.run(consume_stream())
    delivered_events = [*initial_chunks, context_event, *remaining]
    event_names = [
        line.removeprefix("event: ")
        for chunk in delivered_events
        for line in chunk.splitlines()
        if line.startswith("event: ")
    ]
    assert event_names == [
        "investigation_started",
        "context_analysis",
        "evidence_abstention",
        "investigation_insufficient_evidence",
    ]
    assert all(
        not any(line.startswith("event: ") for line in chunk.splitlines())
        for chunk in delivered_events
        if chunk.startswith(": keep-alive")
    )
    assert graph.completed
    assert graph.stream_calls == 1
    assert runs.list_runs_for_incident(incident.incident_id)[0].status == "completed"
    lifecycle_output = lifecycle_log.getvalue()
    assert "exit_reason=normal_sentinel" in lifecycle_output
    assert "worker_completed_on_exit=True" in lifecycle_output
    assert "last_yielded_event_type=investigation_insufficient_evidence" in lifecycle_output
    assert "last_successful_event_type=investigation_insufficient_evidence" in lifecycle_output
    assert "disconnected=False" in lifecycle_output
    assert "terminal_event_delivery_completed=True" in lifecycle_output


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


def test_sse_stream_exception_persists_partial_history_and_safe_diagnostics(sse_context, caplog):
    client, incidents, runs = sse_context
    incident = create_incident(incidents)

    class FailingStreamGraph:
        def stream(self, _state, *, stream_mode):
            assert stream_mode == "updates"
            yield {
                "retriever": {
                    "retrieval_history": [
                        {
                            "attempt": 1,
                            "query": "redacted test query",
                            "evidence": [],
                            "used_fallback": False,
                            "status": "empty",
                            "error_message": None,
                        }
                    ],
                    "retrieved_evidence_candidates": [],
                }
            }
            raise RuntimeError("provider body gsk_STREAM_SECRET must not be stored")

    graph = FailingStreamGraph()
    app.dependency_overrides[get_investigation_workflow] = lambda: graph

    response = client.get(f"/api/incidents/{incident.incident_id}/events")

    assert response.status_code == 200
    assert "gsk_STREAM_SECRET" not in response.text
    events = parse_events(response.text)
    assert [name for name, _payload in events] == [
        "investigation_started",
        "evidence_retrieval",
        "investigation_failed",
    ]
    run_id = events[0][1]["run_id"]
    run = runs.get_run(run_id)
    assert run.status == "failed"
    assert run.failed_stage == "workflow_execution"
    assert run.workflow_metadata["retrieval_history"][0]["status"] == "empty"
    diagnostic = run.workflow_metadata["workflow_execution_diagnostic"]
    assert diagnostic["incident_id"] == incident.incident_id
    assert diagnostic["run_id"] == run_id
    assert diagnostic["exception_type"] == "RuntimeError"
    assert any(frame["function"] == "stream" for frame in diagnostic["traceback"])
    assert "gsk_STREAM_SECRET" not in str(diagnostic)
    assert "gsk_STREAM_SECRET" not in caplog.text
    assert incidents.get(incident.incident_id).status == "failed"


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


def test_generator_cancellation_cancels_worker_and_persists_failed_status(
    sse_context
):
    _client, incidents, runs = sse_context
    incident = create_incident(incidents)

    class PausedGraph:
        def __init__(self):
            self.waiting = threading.Event()
            self.release = threading.Event()

        def stream(self, _state, *, stream_mode):
            assert stream_mode == "updates"
            yield {"retriever": {"retrieved_evidence_candidates": []}}
            self.waiting.set()
            assert self.release.wait(timeout=2)
            yield {"reranker": {"reranked_evidence": []}}

    graph = PausedGraph()
    response = incidents_api.stream_incident_investigation_events(
        incident.incident_id,
        incident_repository=incidents,
        run_repository=runs,
        graph=graph,
        settings=get_settings(),
    )

    async def cancel_stream():
        iterator = response.body_iterator
        first = await anext(iterator)
        retrieval = await anext(iterator)
        assert "event: investigation_started\n" in first
        assert "event: evidence_retrieval\n" in retrieval
        assert await asyncio.to_thread(graph.waiting.wait, 1)
        closing = asyncio.create_task(iterator.aclose())
        await asyncio.sleep(0)
        graph.release.set()
        await asyncio.wait_for(closing, timeout=2)

    with capture_lifecycle_logger() as lifecycle_log:
        asyncio.run(cancel_stream())

    persisted = runs.list_runs_for_incident(incident.incident_id)[0]
    assert persisted.status == "failed"
    assert persisted.failed_stage == "workflow_execution"
    assert incidents.get(incident.incident_id).status == "failed"
    lifecycle_output = lifecycle_log.getvalue()
    assert "exit_reason=cancellation" in lifecycle_output
    assert "worker_completed_on_exit=False" in lifecycle_output
    assert "worker_completed_after_cleanup=True" in lifecycle_output
    assert "last_yielded_event_type=evidence_retrieval" in lifecycle_output
    assert "last_successful_event_type=investigation_started" in lifecycle_output
    assert "disconnected=True" in lifecycle_output
    assert "terminal_event_delivery_completed=False" in lifecycle_output
    assert incidents_api._reserve_execution(incident.incident_id)
    incidents_api._release_execution(incident.incident_id)


def test_asgi_http_disconnect_cancels_worker_without_leaving_in_progress(
    sse_context
):
    _client, incidents, runs = sse_context
    incident = create_incident(incidents)

    class PausedGraph:
        def __init__(self):
            self.waiting = threading.Event()
            self.release = threading.Event()

        def stream(self, _state, *, stream_mode):
            assert stream_mode == "updates"
            yield {"retriever": {"retrieved_evidence_candidates": []}}
            self.waiting.set()
            assert self.release.wait(timeout=2)
            yield {"reranker": {"reranked_evidence": []}}

    graph = PausedGraph()
    response = incidents_api.stream_incident_investigation_events(
        incident.incident_id,
        incident_repository=incidents,
        run_repository=runs,
        graph=graph,
        settings=get_settings(),
    )

    async def run_asgi_disconnect():
        disconnect_ready = asyncio.Event()
        sent_messages = []

        async def receive():
            await disconnect_ready.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent_messages.append(message)
            body = message.get("body", b"")
            if b"event: evidence_retrieval\n" in body:
                disconnect_ready.set()

        task = asyncio.create_task(
            response(
                {"type": "http", "asgi": {"spec_version": "2.3"}},
                receive,
                send,
            )
        )
        try:
            await asyncio.wait_for(disconnect_ready.wait(), timeout=1)
            assert await asyncio.to_thread(graph.waiting.wait, 1)
            await asyncio.sleep(0.02)
            graph.release.set()
            await asyncio.wait_for(task, timeout=2)
            assert any(message["type"] == "http.response.start" for message in sent_messages)
        finally:
            graph.release.set()
            if not task.done():
                await asyncio.gather(task, return_exceptions=True)

    with capture_lifecycle_logger() as lifecycle_log:
        asyncio.run(run_asgi_disconnect())

    persisted = runs.list_runs_for_incident(incident.incident_id)[0]
    assert persisted.status == "failed"
    assert incidents.get(incident.incident_id).status == "failed"
    lifecycle_output = lifecycle_log.getvalue()
    assert "exit_reason=cancellation" in lifecycle_output
    assert "disconnected=True" in lifecycle_output
    assert "worker_completed_after_cleanup=True" in lifecycle_output


def test_progress_delivery_error_does_not_fail_or_interrupt_graph(sse_context, caplog):
    _client, incidents, runs = sse_context
    incident = create_incident(incidents)

    class CompletingGraph:
        def __init__(self):
            self.stream_calls = 0

        def stream(self, _state, *, stream_mode):
            self.stream_calls += 1
            assert stream_mode == "updates"
            yield {"retriever": {"retrieved_evidence_candidates": []}}
            yield {"evidence_abstention": {"workflow_status": "insufficient_evidence"}}

    graph = CompletingGraph()
    callback_events = []

    def broken_delivery(event):
        callback_events.append(event["event_type"])
        if event["event_type"] == "evidence_retrieval":
            raise RuntimeError("temporary event transport failure")

    result = execute_incident_investigation(
        incident,
        graph=graph,
        incident_repository=incidents,
        run_repository=runs,
        progress_callback=broken_delivery,
    )

    assert result.execution_status == "insufficient_evidence"
    assert graph.stream_calls == 1
    assert callback_events == ["investigation_started", "evidence_retrieval"]
    assert "exception_type=RuntimeError" in caplog.text
    persisted = runs.get_run(result.run_id)
    assert persisted.status == "completed"
    assert persisted.failed_stage is None
    assert incidents.get(incident.incident_id).status == "insufficient_evidence"


def test_explicit_progress_disconnect_cancels_before_graph_execution(sse_context):
    _client, incidents, runs = sse_context
    incident = create_incident(incidents)

    class GraphMustNotStart:
        def stream(self, _state, *, stream_mode):
            pytest.fail("graph execution must stop after intentional disconnect")

    def disconnected(_event):
        raise ProgressStreamDisconnected("client disconnected")

    result = execute_incident_investigation(
        incident,
        graph=GraphMustNotStart(),
        incident_repository=incidents,
        run_repository=runs,
        progress_callback=disconnected,
    )

    assert result.execution_status == "failed"
    persisted = runs.get_run(result.run_id)
    assert persisted.status == "failed"
    assert persisted.workflow_metadata["workflow_execution_diagnostic"][
        "exception_type"
    ] == "ProgressStreamDisconnected"
    assert incidents.get(incident.incident_id).status == "failed"
