"""Safe read-only evaluation report discovery and projection tests."""

import json

import pytest
from app.api.v1.evaluations import get_evaluation_reports_directory
from app.main import app
from fastapi.testclient import TestClient


@pytest.fixture
def evaluation_api(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    app.dependency_overrides[get_evaluation_reports_directory] = lambda: reports
    with TestClient(app) as client:
        yield client, reports
    app.dependency_overrides.pop(get_evaluation_reports_directory, None)


def write_baseline(reports):
    (reports / "naive_rag_baseline.json").write_text(
        json.dumps(
            {
                "manifest_version": "v1",
                "cases": [
                    {
                        "scenario_id": "INC-001",
                        "investigation": {
                            "status": "completed",
                            "latency": {
                                "retrieval_latency_ms": 100,
                                "llm_generation_latency_ms": 250,
                                "total_pipeline_latency_ms": 400,
                            },
                            "retrieved_evidence": [{"document_id": "private-doc"}],
                        },
                        "relevant_document_ids": ["private-label"],
                        "retrieved_document_ids": ["private-doc"],
                        "recall_at_k": 1,
                        "valid_citation_count": 2,
                        "invalid_citation_count": 1,
                        "citation_validity_rate": 2 / 3,
                        "answer_generation_attempted": True,
                        "answer_generation_completed": True,
                        "provider_key": "gsk_private_secret",
                    },
                    {
                        "scenario_id": "INC-002",
                        "investigation": {"status": "failed", "latency": {}},
                        "relevant_document_ids": ["not-for-api"],
                        "retrieved_document_ids": [],
                        "recall_at_k": 0,
                        "valid_citation_count": 0,
                        "invalid_citation_count": 0,
                        "citation_validity_rate": None,
                        "answer_generation_attempted": False,
                        "answer_generation_completed": False,
                    },
                ],
                "summary": {
                    "case_count": 2,
                    "mean_recall_at_k": 0.5,
                    "citation_validity_rate": 2 / 3,
                    "answer_completion_rate": 1,
                    "mean_retrieval_latency_ms": 100,
                    "mean_generation_latency_ms": 250,
                    "mean_total_latency_ms": 400,
                    "failed_investigation_count": 1,
                    "manual_answer_quality_assessed": False,
                },
            }
        ),
        encoding="utf-8",
    )


def write_graph_report(reports):
    run_id = "phase4_graph_evaluation_20261220T150947076163Z_a7d1222f"
    (reports / f"{run_id}.json").write_text(
        json.dumps(
            {
                "evaluation": "phase4_langgraph_workflow",
                "manifest_version": "v2",
                "created_at": "2026-12-20T15:09:47.076163Z",
                "case_count": 2,
                "cases": [
                    {
                        "scenario_id": "INC-001",
                        "workflow_status": "completed",
                        "correction_count": 2,
                        "retrieval_history": [{}, {}, {}],
                        "selected_evidence": [{}, {}],
                        "generation_attempted": True,
                        "generation_completed": True,
                        "valid_citation_occurrences": 3,
                        "invalid_citation_occurrences": 1,
                        "latency": {
                            "retrieval_latency_ms": 120,
                            "llm_generation_latency_ms": 500,
                            "total_pipeline_latency_ms": 900,
                        },
                        "evidence_verification": {
                            "summary": {
                                "status": "warning",
                                "total_claims": 4,
                                "supported_claims": 2,
                                "partially_supported_claims": 1,
                                "unsupported_claims": 1,
                                "contradicted_claims": 0,
                            }
                        },
                        "generation_result": {"raw": "PRIVATE MODEL OUTPUT"},
                    },
                    {
                        "scenario_id": "INC-002",
                        "workflow_status": "insufficient_evidence",
                        "correction_count": 0,
                        "retrieval_history": [{"used_fallback": True}],
                        "selected_evidence": [],
                        "generation_attempted": False,
                        "generation_completed": False,
                        "valid_citation_occurrences": 0,
                        "invalid_citation_occurrences": 0,
                        "latency": {
                            "retrieval_latency_ms": 80,
                            "total_pipeline_latency_ms": 250,
                        },
                        "evidence_verification": None,
                    },
                ],
                "metrics": {
                    "completion_rate": 0.5,
                    "abstention_rate": 0.5,
                    "failed_run_count": 0,
                    "mean_correction_count": 1,
                    "answer_completion_rate": 1,
                    "citation_validity_rate": 0.75,
                    "mean_total_latency_ms": 575,
                    "manual_answer_quality_assessed": False,
                },
            }
        ),
        encoding="utf-8",
    )
    return run_id


def test_lists_only_supported_report_families_and_safe_summary(evaluation_api):
    client, reports = evaluation_api
    write_baseline(reports)
    run_id = write_graph_report(reports)
    (reports / "unrelated.json").write_text("{}", encoding="utf-8")

    response = client.get("/api/evaluations")

    assert response.status_code == 200
    runs = response.json()["runs"]
    assert [item["run_id"] for item in runs] == [run_id, "naive_rag_baseline"]
    assert runs[0]["phase"] == "phase4_corrective_graph"
    assert runs[0]["scenario_count"] == 2
    assert runs[0]["abstention_count"] == 1
    assert runs[1]["failed_scenario_count"] == 1
    assert "gsk_private_secret" not in response.text


def test_detail_projects_metrics_without_ground_truth_or_provider_output(evaluation_api):
    client, reports = evaluation_api
    write_baseline(reports)
    run_id = write_graph_report(reports)

    response = client.get(f"/api/evaluations/{run_id}")

    assert response.status_code == 200
    body = response.json()
    metrics = body["metrics"]
    assert metrics["correction_trigger_rate"] == 0.5
    assert metrics["total_correction_attempts"] == 2
    assert metrics["mean_retrieval_latency_ms"] == 100
    assert metrics["mean_generation_latency_ms"] == 500
    assert metrics["verified_claim_count"] == 4
    assert metrics["unsupported_claim_rate"] == 0.25
    assert body["scenarios"][0]["retrieval_attempt_count"] == 3
    assert body["scenarios"][1]["status"] == "insufficient_evidence"
    assert body["run"]["created_at"] == "2026-12-20T15:09:47.076163Z"
    assert "structured incident context" in body["methodology_note"]
    assert "private-label" not in response.text
    assert "private-doc" not in response.text
    assert "PRIVATE MODEL OUTPUT" not in response.text


def test_baseline_detail_exposes_only_its_available_metrics(evaluation_api):
    client, reports = evaluation_api
    write_baseline(reports)

    response = client.get("/api/evaluations/naive_rag_baseline")

    assert response.status_code == 200
    metrics = response.json()["metrics"]
    assert metrics["mean_recall_at_k"] == 0.5
    assert metrics["answer_completion_rate"] == 1
    assert metrics["mean_precision_at_k"] is None
    assert metrics["mean_reciprocal_rank"] is None
    assert metrics["mean_ndcg_at_k"] is None
    assert metrics["manual_answer_quality_assessed"] is False


@pytest.mark.parametrize(
    "run_id",
    [
        "..",
        "../naive_rag_baseline",
        "unrelated",
        "phase4_graph_evaluation_20261220T150947076163Z_zzzzzzzz",
    ],
)
def test_unsafe_or_unsupported_report_id_returns_404_without_path_access(evaluation_api, run_id):
    client, _reports = evaluation_api
    response = client.get(f"/api/evaluations/{run_id}")
    assert response.status_code == 404


def test_malformed_report_is_skipped_in_listing_and_safely_rejected_on_detail(evaluation_api):
    client, reports = evaluation_api
    run_id = "phase4_graph_evaluation_20261220T150947076163Z_a7d1222f"
    (reports / f"{run_id}.json").write_text("not JSON", encoding="utf-8")

    listed = client.get("/api/evaluations")
    detail = client.get(f"/api/evaluations/{run_id}")

    assert listed.status_code == 200
    assert listed.json()["runs"] == []
    assert detail.status_code == 503
    assert detail.json()["detail"] == "Evaluation report is malformed or unavailable."
