"""Mocked integration tests for the compiled IncidentIQ LangGraph workflow."""

import json

from app.core.config import Settings
from app.graph.routing import MAX_CORRECTION_COUNT
from app.graph.state import create_initial_workflow_state
from app.graph.workflow import build_investigation_workflow
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.generation import GenerationResponse
from app.schemas.prompt import IncidentContext, StructuredPrompt

QUERY = "payments-api returns HTTP 500 after deployment"


def evidence(
    chunk_id: str,
    *,
    text: str,
    service: str = "payments-api",
    version: str | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        rank=1,
        score=0.9,
        point_id=f"point-{chunk_id}",
        payload={},
        document_id=f"doc-{chunk_id}",
        chunk_id=chunk_id,
        source_type="synthetic",
        service=service,
        component="api",
        environment="production",
        text=text,
        source_name="synthetic incident report",
        source_url=f"https://trusted.test/{chunk_id}",
        version=version,
        document_type="incident_report",
        scenario_id="INC-001",
    )


class MockCrossEncoder:
    def __init__(self) -> None:
        self.calls = []

    def predict(self, pairs, *, show_progress_bar):
        self.calls.append((pairs, show_progress_bar))
        return [0.9 - index / 100 for index, _ in enumerate(pairs)]


def mock_prompt_builder(query, evidence_items, **kwargs):
    return StructuredPrompt(
        system_prompt="Evidence-only investigation.",
        user_prompt=query + "\n" + str(kwargs.get("supplemental_context", "")),
        included_evidence_ids=[f"E{index}" for index, _ in enumerate(evidence_items, start=1)],
        excluded_evidence_ids=[],
        evidence_token_count=20,
        original_incident_query=query,
    )


def report_json() -> str:
    return json.dumps(
        {
            "incident_summary": "payments-api returned HTTP 500 [E1]",
            "observed_facts": [
                {"statement": "payments-api returned HTTP 500 [E1]", "evidence_ids": ["E1"]}
            ],
            "root_cause_hypotheses": [],
            "conflicting_evidence_ids": [],
            "uncertainty": "The evidence does not establish root cause.",
            "diagnostic_steps": [],
            "evidence_gaps": [],
            "limitations": ["No causal conclusion is established."],
        }
    )


def build_graph(retrieve, *, generator=None):
    settings = Settings(_env_file=None, RETRIEVAL_TOP_K=5, RETRIEVAL_CANDIDATE_K=20)
    model = MockCrossEncoder()
    generated = []

    def answer(prompt, *, settings, provider):
        generated.append(prompt)
        return GenerationResponse(answer_text=report_json(), provider="mock", model="mock-model")

    graph = build_investigation_workflow(
        settings=settings,
        candidate_retriever=retrieve,
        reranker_model=model,
        prompt_builder=mock_prompt_builder,
        answer_generator=generator or answer,
    )
    return graph, model, generated


def test_graph_compiles_and_runs_sufficient_evidence_path() -> None:
    item = evidence(
        "chunk-good",
        text=(
            "payments-api returns HTTP 500 after deployment. "
            "Inspect PAYMENT_RETRY_COUNT=3 and verify the release record."
        ),
    )
    graph, model, generated = build_graph(lambda *_args, **_kwargs: [item])

    result = graph.invoke(create_initial_workflow_state(QUERY))

    assert result["workflow_status"] == "completed"
    assert result["evidence_grading"].overall_classification == "sufficient"
    assert result["evidence_correlation"] is not None
    assert result["investigation_report"].status == "completed"
    assert result["evidence_verification"] is not None
    assert result["original_incident_query"] == QUERY
    assert result["selected_evidence"] == result["reranked_evidence"]
    assert len(model.calls) == 1
    assert len(generated) == 1
    assert result["correction_count"] == 0
    assert len(result["retrieval_history"]) == 1
    assert len(result["grading_history"]) == 1
    assert result["investigation_report"].incident_summary
    assert result["investigation_report"].observed_facts
    assert result["citations"]
    citation = result["citations"][0]
    assert citation.evidence_id == "E1"
    assert citation.document_id == item.document_id
    assert citation.chunk_id == item.chunk_id
    assert citation.source_url == item.source_url
    assert result["evidence_verification"].summary.status in {"verified", "warning"}
    assert result["evidence_verification"].original_report_text == report_json()


def test_ambiguous_route_rewrites_then_retrieves_and_preserves_histories() -> None:
    first = evidence(
        "chunk-mismatch",
        text=("payments-api returns HTTP 500 after deployment. Inspect PAYMENT_RETRY_COUNT=3."),
        service="inventory-api",
    )
    second = evidence(
        "chunk-matched",
        text=(
            "payments-api returns HTTP 500 after deployment. "
            "Inspect PAYMENT_RETRY_COUNT=3 and verify the release record."
        ),
    )
    retrieval_queries = []

    def retrieve(query, *, candidate_k, settings, service=None):
        retrieval_queries.append(query)
        return [first] if len(retrieval_queries) == 1 else [second]

    graph, model, generated = build_graph(retrieve)
    result = graph.invoke(create_initial_workflow_state(QUERY))

    assert result["workflow_status"] == "completed"
    assert result["correction_count"] == 1
    assert result["original_incident_query"] == QUERY
    assert len(result["query_rewrite_history"]) == 1
    assert len(result["retrieval_history"]) == 2
    assert len(result["grading_history"]) == 2
    assert retrieval_queries[1] == result["current_rewritten_query"]
    assert retrieval_queries[1] != retrieval_queries[0]
    assert len(model.calls) == 2
    assert result["selected_evidence"] == result["reranked_evidence"]
    assert result["grading_history"][-1]["grades"] == result["evidence_grades"]
    assert result["retrieval_history"][0]["evidence"] == [first]
    assert result["retrieval_history"][1]["evidence"] == [second]
    assert len(generated) == 1


def test_insufficient_route_uses_fallback_retrieval_once_then_completes() -> None:
    irrelevant = evidence("chunk-irrelevant", text="Grafana dashboard labels are documented here.")
    relevant = evidence(
        "chunk-fallback",
        text=(
            "payments-api returns HTTP 500 after deployment. "
            "Inspect PAYMENT_RETRY_COUNT=3 and verify the release record."
        ),
    )
    retrieval_queries = []

    def retrieve(query, *, candidate_k, settings, service=None):
        retrieval_queries.append(query)
        return [irrelevant] if len(retrieval_queries) == 1 else [relevant]

    graph, model, generated = build_graph(retrieve)
    result = graph.invoke(create_initial_workflow_state(QUERY))

    assert result["workflow_status"] == "completed"
    assert result["correction_count"] == 1
    assert result["original_incident_query"] == QUERY
    assert result["fallback_retrieval_status"] == "succeeded"
    assert result["retrieval_history"][1]["used_fallback"] is True
    assert len(result["retrieval_history"]) == 2
    assert len(result["grading_history"]) == 2
    assert len(model.calls) == 2
    assert result["selected_evidence"] == result["reranked_evidence"]
    assert result["grading_history"][-1]["grades"] == result["evidence_grades"]
    assert result["retrieval_history"][0]["evidence"] == [irrelevant]
    assert result["retrieval_history"][1]["evidence"] == [relevant]
    assert "Related search terminology" in retrieval_queries[1]
    assert len(generated) == 1


def test_correction_limit_terminates_with_abstention_without_extra_attempt() -> None:
    irrelevant = evidence("chunk-irrelevant", text="Unrelated dashboard and metrics reference.")
    graph, model, generated = build_graph(lambda *_args, **_kwargs: [irrelevant])
    initial = create_initial_workflow_state(QUERY)
    initial["correction_count"] = MAX_CORRECTION_COUNT

    result = graph.invoke(initial)

    assert result["workflow_status"] == "insufficient_evidence"
    assert result["investigation_report"].status == "insufficient_evidence"
    assert result["correction_count"] == MAX_CORRECTION_COUNT
    assert result["fallback_retrieval_status"] == "not_attempted"
    assert len(result["retrieval_history"]) == 1
    assert generated == []
    assert len(model.calls) == 1


def test_skipped_duplicate_rewrite_abstains_without_another_retrieval() -> None:
    mismatch = evidence(
        "chunk-mismatch",
        text="payments-api returns HTTP 500 after deployment. Inspect PAYMENT_RETRY_COUNT=3.",
        service="inventory-api",
    )
    retrieve_calls = []

    def retrieve(query, *, candidate_k, settings, service=None):
        retrieve_calls.append(query)
        return [mismatch]

    graph, model, generated = build_graph(retrieve)
    result = graph.invoke(create_initial_workflow_state(QUERY))

    assert result["workflow_status"] == "insufficient_evidence"
    assert result["query_rewrite_status"] == "skipped"
    assert result["correction_count"] == 1
    assert len(result["query_rewrite_history"]) == 1
    assert len(result["retrieval_history"]) == 2
    assert len(result["grading_history"]) == 2
    assert len(retrieve_calls) == 2
    assert len(model.calls) == 2
    assert generated == []


def test_failed_fallback_attempts_are_bounded_and_abstain() -> None:
    irrelevant = evidence("chunk-irrelevant", text="Grafana dashboard labels are documented here.")
    retrieve_calls = []

    def retrieve(query, *, candidate_k, settings, service=None):
        retrieve_calls.append(query)
        if len(retrieve_calls) > 1:
            raise ConnectionError("private provider details")
        return [irrelevant]

    graph, model, generated = build_graph(retrieve)
    result = graph.invoke(create_initial_workflow_state(QUERY))

    assert result["workflow_status"] == "insufficient_evidence"
    assert result["investigation_report"].status == "insufficient_evidence"
    assert result["correction_count"] == MAX_CORRECTION_COUNT
    assert result["correction_count"] <= MAX_CORRECTION_COUNT
    assert len(result["retrieval_history"]) == MAX_CORRECTION_COUNT + 1
    assert result["retrieval_history"][-1]["status"] == "failed"
    assert "ConnectionError" in result["retrieval_history"][-1]["error_message"]
    assert "private provider details" not in result["retrieval_history"][-1]["error_message"]
    assert len(result["grading_history"]) == MAX_CORRECTION_COUNT + 1
    assert len(model.calls) == MAX_CORRECTION_COUNT + 1
    assert generated == []


def test_two_empty_fallback_attempts_end_in_abstention_without_exceeding_limit() -> None:
    graph, _model, generated = build_graph(lambda *_args, **_kwargs: [])
    result = graph.invoke(create_initial_workflow_state(QUERY))

    assert result["workflow_status"] == "insufficient_evidence"
    assert result["correction_count"] == MAX_CORRECTION_COUNT
    assert len(result["retrieval_history"]) == MAX_CORRECTION_COUNT + 1
    assert all(attempt["status"] == "empty" for attempt in result["retrieval_history"])
    assert generated == []


def test_two_distinct_correction_cycles_then_successful_investigation() -> None:
    stale_mismatch = evidence(
        "chunk-mismatch-old",
        text="payments-api returns HTTP 500 after deployment. Inspect PAYMENT_RETRY_COUNT=3.",
        service="inventory-api",
        version="1.0",
    )
    stale_match = evidence(
        "chunk-matched-old",
        text="payments-api returns HTTP 500 after deployment. Inspect PAYMENT_RETRY_COUNT=3.",
        version="1.0",
    )
    current_match = evidence(
        "chunk-matched-current",
        text=(
            "payments-api returns HTTP 500 after deployment. "
            "Inspect PAYMENT_RETRY_COUNT=3 and verify the release record."
        ),
        version="2.0",
    )
    retrieval_queries = []
    items = [stale_mismatch, stale_match, current_match]

    def retrieve(query, *, candidate_k, settings, service=None):
        retrieval_queries.append(query)
        return [items[len(retrieval_queries) - 1]]

    graph, model, generated = build_graph(retrieve)
    initial = create_initial_workflow_state(
        QUERY,
        incident_context=IncidentContext(service="payments-api", application_version="2.0"),
    )
    result = graph.invoke(initial)

    assert result["workflow_status"] == "completed"
    assert result["original_incident_query"] == QUERY
    assert result["correction_count"] == 2
    assert result["correction_count"] <= MAX_CORRECTION_COUNT
    assert len(result["query_rewrite_history"]) == 2
    assert len(result["retrieval_history"]) == 3
    assert len(result["grading_history"]) == 3
    assert len(model.calls) == 3
    assert len(generated) == 1
    assert retrieval_queries[0] != retrieval_queries[1] != retrieval_queries[2]
    assert [item.chunk_id for item in result["selected_evidence"]] == [
        current_match.chunk_id
    ]
    assert result["selected_evidence"] == result["reranked_evidence"]
    assert result["evidence_grading"].overall_classification == "sufficient"
    assert result["investigation_report"].status == "completed"
    assert result["evidence_verification"] is not None


def test_generation_failure_is_failed_and_not_reported_as_success() -> None:
    item = evidence(
        "chunk-good",
        text=(
            "payments-api returns HTTP 500 after deployment. "
            "Inspect PAYMENT_RETRY_COUNT=3 and verify the release record."
        ),
    )

    def failing_generator(*_args, **_kwargs):
        raise TimeoutError("sensitive provider response")

    graph, _model, generated = build_graph(
        lambda *_args, **_kwargs: [item], generator=failing_generator
    )
    result = graph.invoke(create_initial_workflow_state(QUERY))

    assert result["workflow_status"] == "failed"
    assert result["failed_stage"] == "investigation_generation"
    assert result["investigation_report"] is None
    assert result["evidence_verification"].summary.status == "verification_failed"
    assert "sensitive provider response" not in result["error_message"]
    assert generated == []


def test_retrieval_failures_are_recorded_and_end_in_abstention() -> None:
    def failing_retriever(*_args, **_kwargs):
        raise ConnectionError("private Qdrant endpoint")

    graph, _model, generated = build_graph(failing_retriever)
    result = graph.invoke(create_initial_workflow_state(QUERY))

    assert result["workflow_status"] == "insufficient_evidence"
    assert result["investigation_report"].status == "insufficient_evidence"
    assert result["correction_count"] == MAX_CORRECTION_COUNT
    assert len(result["retrieval_history"]) == MAX_CORRECTION_COUNT + 1
    assert all(attempt["status"] == "failed" for attempt in result["retrieval_history"])
    assert result["fallback_retrieval_status"] == "failed"
    assert generated == []


def test_verification_failure_is_reported_after_generation(monkeypatch) -> None:
    import app.graph.workflow as workflow_module

    item = evidence(
        "chunk-good",
        text=(
            "payments-api returns HTTP 500 after deployment. "
            "Inspect PAYMENT_RETRY_COUNT=3 and verify the release record."
        ),
    )

    def failing_verifier(_state):
        raise RuntimeError("verification internals")

    monkeypatch.setattr(workflow_module, "verify_investigation_report", failing_verifier)
    graph, _model, generated = build_graph(lambda *_args, **_kwargs: [item])
    result = graph.invoke(create_initial_workflow_state(QUERY))

    assert result["workflow_status"] == "failed"
    assert result["failed_stage"] == "evidence_verification"
    assert result["investigation_report"].status == "completed"
    assert result["evidence_verification"] is None
    assert "verification internals" not in result["error_message"]
    assert len(generated) == 1


def test_missing_workflow_input_fails_safely_without_external_calls() -> None:
    calls = []
    graph, _model, generated = build_graph(
        lambda *args, **kwargs: calls.append((args, kwargs))
    )

    result = graph.invoke({})

    assert result["workflow_status"] == "failed"
    assert calls == []
    assert generated == []
