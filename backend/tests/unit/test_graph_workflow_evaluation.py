"""Mocked workflow evaluation and temporary SQLite persistence tests."""

import json

import pytest
from app.core.config import Settings
from app.db.sqlite import SQLiteDatabase
from app.evaluation.graph_workflow_evaluation import (
    dry_run_plan,
    run_graph_evaluation,
    write_unique_report,
)
from app.evaluation.naive_rag import load_evaluation_manifest
from app.graph.investigation_generator import generate_investigation_for_state
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.evidence_correlation import EvidenceCorrelationResult
from app.schemas.evidence_grading import EvidenceGradingResult
from app.schemas.generation import GenerationResponse
from app.schemas.prompt import StructuredPrompt
from app.services.investigation_runs import InvestigationRunRepository


class FakeGraph:
    def __init__(
        self,
        *,
        fail: bool = False,
        validation_diagnostics=None,
        error_category: str | None = None,
        generation_error_diagnostics=None,
    ) -> None:
        self.fail = fail
        self.validation_diagnostics = validation_diagnostics or []
        self.error_category = error_category
        self.generation_error_diagnostics = generation_error_diagnostics
        self.received = []

    def stream(self, state, *, stream_mode):
        self.received.append((state, stream_mode))
        assert stream_mode == "updates"
        if self.fail:
            raise RuntimeError("mock graph failure")
        result = RetrievalResult(
            rank=1,
            score=0.93,
            point_id="point-1",
            payload={},
            document_id="doc-1",
            chunk_id="chunk-1",
            source_type="synthetic",
            service="billing-api",
            component="api",
            environment="production",
            text="billing-api returned HTTP 500 after release.",
            source_name="synthetic report",
            source_url="https://example.test/source",
            version="1.2.0",
            document_type="incident_report",
            scenario_id="INC-001",
        )
        yield {
            "retriever": {
                "current_retrieval_query": state["original_incident_query"],
                "retrieval_history": [
                    {
                        "attempt": 1,
                        "query": state["original_incident_query"],
                        "evidence": [result],
                        "used_fallback": False,
                        "status": "succeeded",
                        "error_message": None,
                    }
                ],
            }
        }
        yield {
            "evidence_grader": {
                "grading_history": [
                    {
                        "attempt": 1,
                        "grades": [],
                        "overall_classification": "sufficient",
                        "conflicting_evidence_ids": [],
                        "outdated_evidence_ids": [],
                        "status": "succeeded",
                        "error_message": None,
                    }
                ],
                "selected_evidence": [result],
                "correction_count": 0,
                "workflow_status": (
                    "failed"
                    if self.validation_diagnostics or self.error_category
                    else "completed"
                ),
                "failed_stage": (
                    "investigation_generation"
                    if self.validation_diagnostics or self.error_category
                    else None
                ),
                "error_category": (
                    "structured_output_validation_error"
                    if self.validation_diagnostics
                    else self.error_category
                ),
                "error_message": (
                    "Investigation report failed schema validation."
                    if self.validation_diagnostics
                    else "Sanitized mocked provider failure."
                    if self.error_category
                    else None
                ),
                "validation_diagnostics": self.validation_diagnostics,
                "generation_error_diagnostics": self.generation_error_diagnostics,
            }
        }


def repository(tmp_path):
    return InvestigationRunRepository(
        SQLiteDatabase(f"sqlite:///{tmp_path / 'phase4-evaluation.sqlite3'}")
    )


def test_dry_run_is_query_plan_only_and_does_not_build_graph_or_write(tmp_path) -> None:
    manifest = load_evaluation_manifest()
    plan = dry_run_plan(manifest, selected_scenario="INC-001")

    assert plan["requests_made"] is False
    assert plan["database_writes"] is False
    assert plan["scenarios"] == ["INC-001"]
    assert len(plan["queries"]) == 1
    assert not list(tmp_path.iterdir())


def test_evaluation_passes_only_query_and_persists_history(tmp_path) -> None:
    graph = FakeGraph()
    repo = repository(tmp_path)
    manifest = load_evaluation_manifest()
    settings = Settings(_env_file=None)

    report = run_graph_evaluation(
        graph=graph,
        manifest=manifest,
        selected_scenario="INC-001",
        repository=repo,
        settings=settings,
    )

    assert len(graph.received) == 1
    initial_state, stream_mode = graph.received[0]
    assert set(initial_state) == {
        "original_incident_query",
        "incident_context",
        "context_analysis",
        "incident_symptoms",
        "current_retrieval_query",
        "current_rewritten_query",
        "query_rewrite_status",
        "query_rewrite_history",
        "retrieved_evidence_candidates",
        "reranked_evidence",
        "reranking_status",
        "reranking_error_message",
        "retrieval_history",
        "fallback_retrieval_status",
        "fallback_attempt_initiated",
        "evidence_grades",
        "evidence_grading",
        "grading_history",
        "grading_status",
        "grading_error_message",
        "selected_evidence",
        "verified_evidence",
        "conflicting_evidence_ids",
        "outdated_evidence_ids",
        "evidence_correlation",
        "evidence_verification",
        "prompt",
        "generation_result",
        "investigation_report",
        "investigation_output",
        "citations",
        "citation_validation",
        "correction_count",
        "workflow_status",
        "failed_stage",
        "error_category",
        "error_message",
        "validation_diagnostics",
        "generation_error_diagnostics",
    }
    assert stream_mode == "updates"
    assert initial_state["original_incident_query"] == manifest.cases[0].query
    assert initial_state["incident_context"] is None
    assert initial_state["incident_symptoms"] == []
    assert all("ground_truth" not in key for key in initial_state)
    case = report["cases"][0]
    assert case["workflow_status"] == "completed"
    assert case["correction_count"] == 0
    assert len(case["retrieval_history"]) == len(case["grading_history"]) == 1
    assert case["selected_evidence"][0]["chunk_id"] == "chunk-1"
    assert case["persistence_status"] == "saved"
    assert report["metrics"]["completion_rate"] == 1.0
    assert report["metrics"]["manual_answer_quality_assessed"] is False

    record = repo.get_run(case["run_id"])
    assert record.workflow_metadata["retrieval_history"][0]["evidence"][0]["chunk_id"] == "chunk-1"
    assert record.workflow_metadata["grading_history"][0]["overall_classification"] == "sufficient"
    assert record.workflow_metadata["correction_count"] == 0


def test_inc006_structured_context_reaches_graph_and_sqlite_without_ground_truth(
    tmp_path,
) -> None:
    graph = FakeGraph()
    repo = repository(tmp_path)

    report = run_graph_evaluation(
        graph=graph,
        manifest=load_evaluation_manifest(),
        selected_scenario="INC-006",
        repository=repo,
        settings=Settings(_env_file=None),
    )

    case = report["cases"][0]
    initial_state, _ = graph.received[0]
    expected_context = {
        "service": "identity-session-api",
        "component": "identity provider dependency",
        "environment": "production",
        "application_version": None,
        "incident_timestamp": None,
    }
    assert initial_state["incident_context"].model_dump(mode="json") == expected_context
    assert "ground_truth" not in initial_state
    graph_input_text = repr(initial_state)
    assert "expected_relevant_documents" not in graph_input_text
    assert "actual_root_cause" not in graph_input_text
    record = repo.get_run(case["run_id"])
    assert record.workflow_metadata["incident_context"] == expected_context


def test_inc005_structured_context_reaches_graph(tmp_path) -> None:
    graph = FakeGraph()

    run_graph_evaluation(
        graph=graph,
        manifest=load_evaluation_manifest(),
        selected_scenario="INC-005",
        repository=repository(tmp_path),
        settings=Settings(_env_file=None),
    )

    initial_state, _ = graph.received[0]
    assert initial_state["incident_context"].model_dump(mode="json") == {
        "service": "commerce-checkout-api",
        "component": "Grafana dashboard query",
        "environment": "production",
        "application_version": None,
        "incident_timestamp": None,
    }


def test_scenarios_other_than_inc005_and_inc006_remain_context_free() -> None:
    manifest = load_evaluation_manifest()

    assert all(
        case.incident_context is None
        for case in manifest.cases
        if case.scenario_id not in {"INC-005", "INC-006"}
    )


def test_validation_diagnostics_are_persisted_in_failed_run_metadata(tmp_path) -> None:
    diagnostics = [
        {
            "location": "observed_facts.0.evidence_ids",
            "type": "list_type",
            "message": "Input should be a valid list",
            "input_type": "int",
        }
    ]
    report = run_graph_evaluation(
        graph=FakeGraph(validation_diagnostics=diagnostics),
        manifest=load_evaluation_manifest(),
        selected_scenario="INC-001",
        repository=repository(tmp_path),
        settings=Settings(_env_file=None),
    )

    case = report["cases"][0]
    record = repository(tmp_path).get_run(case["run_id"])
    assert case["workflow_status"] == "failed"
    assert record.workflow_metadata["validation_diagnostics"] == diagnostics


def test_rate_limit_diagnostics_are_persisted_without_provider_body(tmp_path) -> None:
    diagnostics = {
        "http_status": 429,
        "retry_after": "1.5",
        "retry_after_seconds": 1.5,
        "rate_limit_remaining_tokens": "0",
        "provider_error_category": "rate_limit_exceeded",
        "attempt": 2,
        "max_attempts": 2,
    }
    report = run_graph_evaluation(
        graph=FakeGraph(
            error_category="llm_rate_limit_error",
            generation_error_diagnostics=diagnostics,
        ),
        manifest=load_evaluation_manifest(),
        selected_scenario="INC-001",
        repository=repository(tmp_path),
        settings=Settings(_env_file=None),
    )
    case = report["cases"][0]
    record = repository(tmp_path).get_run(case["run_id"])
    assert case["generation_error_diagnostics"] == diagnostics
    assert record.workflow_metadata["generation_error_diagnostics"] == diagnostics
    assert case["workflow_status"] == record.status == "failed"
    serialized = json.dumps(record.workflow_metadata)
    assert "authorization" not in serialized.lower()
    assert "private provider" not in serialized.lower()


def test_generator_validation_diagnostics_reach_sqlite_without_raw_values(tmp_path) -> None:
    sensitive_value = "RAW_LLM_INPUT_MUST_NOT_PERSIST"

    class GeneratorFailureGraph:
        generation_update = None
        generation_error = None

        def stream(self, initial_state, *, stream_mode):
            assert stream_mode == "updates"
            state = dict(initial_state)
            state["selected_evidence"] = [
                RetrievalResult(
                    rank=1,
                    score=0.9,
                    point_id="point-1",
                    payload={},
                    document_id="doc-1",
                    chunk_id="chunk-1",
                    source_type="synthetic",
                    service="billing-api",
                    component="api",
                    environment="production",
                    text="Evidence supporting the incident query.",
                    source_name="synthetic report",
                    source_url="https://example.test/source",
                    version="1.0",
                    document_type="incident_report",
                    scenario_id="INC-001",
                )
            ]
            state["grading_status"] = "succeeded"
            state["evidence_grading"] = EvidenceGradingResult(
                original_incident_query=state["original_incident_query"],
                overall_classification="sufficient",
            )
            state["evidence_correlation"] = EvidenceCorrelationResult(
                original_incident_query=state["original_incident_query"]
            )

            def prompt_builder(query, evidence, **_kwargs):
                return StructuredPrompt(
                    system_prompt="Use only evidence.",
                    user_prompt=query,
                    included_evidence_ids=["E1"],
                    excluded_evidence_ids=[],
                    evidence_token_count=1,
                    original_incident_query=query,
                )

            response = GenerationResponse(
                answer_text=(
                    '{"incident_summary":"summary", "uncertainty":"unknown", '
                    f'"observed_facts":[{{"statement":"fact", "evidence_ids":"{sensitive_value}"}}]'
                    "}"
                ),
                provider="mock",
                model="mock-model",
            )
            try:
                update = generate_investigation_for_state(
                    state,
                    prompt_builder=prompt_builder,
                    answer_generator=lambda *_args, **_kwargs: response,
                )
            except Exception as exc:
                self.generation_error = f"{type(exc).__name__}: {exc}"
                raise
            self.generation_update = update
            yield {"investigation_generator": update}

    repo = repository(tmp_path)
    graph = GeneratorFailureGraph()
    report = run_graph_evaluation(
        graph=graph,
        manifest=load_evaluation_manifest(),
        selected_scenario="INC-001",
        repository=repo,
        settings=Settings(_env_file=None),
    )

    case = report["cases"][0]
    record = repo.get_run(case["run_id"])
    diagnostics = record.workflow_metadata["validation_diagnostics"]
    assert graph.generation_error is None, graph.generation_error
    assert graph.generation_update["failed_stage"] == "investigation_generation"
    assert graph.generation_update["validation_diagnostics"]
    assert case["validation_diagnostics"] == graph.generation_update["validation_diagnostics"]
    assert case["error"]["error_category"] == "structured_output_validation_error"
    assert case["workflow_status"] == record.status == "failed"
    assert record.failed_stage == "investigation_generation"
    assert diagnostics[0]["location"] == "observed_facts.0.evidence_ids"
    assert diagnostics[0]["type"] == "list_type"
    assert diagnostics[0]["message"] == "Input should be a valid array"
    assert diagnostics[0]["input_type"] == "str"
    assert sensitive_value not in json.dumps(diagnostics)
    assert record.generated_answer is None
    assert case["generation_result"] is None
    assert sensitive_value not in json.dumps(case)
    assert sensitive_value not in json.dumps(record.workflow_metadata)


@pytest.mark.parametrize(
    "category",
    [
        "llm_rate_limit_error",
        "llm_timeout",
        "llm_authentication_error",
        "llm_provider_error",
        "structured_output_validation_error",
    ],
)
def test_generation_error_categories_are_present_in_final_evaluation_and_sqlite(
    tmp_path, category
) -> None:
    repo = repository(tmp_path)
    report = run_graph_evaluation(
        graph=FakeGraph(error_category=category),
        manifest=load_evaluation_manifest(),
        selected_scenario="INC-001",
        repository=repo,
        settings=Settings(_env_file=None),
    )

    case = report["cases"][0]
    saved = repo.get_run(case["run_id"])
    assert case["workflow_status"] == saved.status == "failed"
    assert case["error"]["error_category"] == category
    assert saved.error_category == category


def test_scenario_failures_are_recorded_and_reported_not_marked_success(tmp_path) -> None:
    manifest = load_evaluation_manifest()
    graph = FakeGraph(fail=True)
    repo = repository(tmp_path)

    report = run_graph_evaluation(
        graph=graph,
        manifest=manifest,
        selected_scenario="INC-002",
        repository=repo,
        settings=Settings(_env_file=None),
    )

    case = report["cases"][0]
    assert case["workflow_status"] == "failed"
    assert case["error"]["failed_stage"] == "workflow_execution"
    assert case["persistence_status"] == "saved"
    assert report["metrics"]["failed_run_count"] == 1
    assert report["metrics"]["completion_rate"] == 0.0
    assert repo.get_run(case["run_id"]).status == "failed"


def test_report_writer_uses_a_unique_phase4_filename(tmp_path) -> None:
    first = write_unique_report({"phase": 4}, reports_dir=tmp_path)
    second = write_unique_report({"phase": 4}, reports_dir=tmp_path)

    assert first != second
    assert first.name.startswith("phase4_graph_evaluation_")
    assert second.name.startswith("phase4_graph_evaluation_")
    assert json.loads(first.read_text(encoding="utf-8")) == {"phase": 4}
    assert json.loads(second.read_text(encoding="utf-8")) == {"phase": 4}
