"""Evaluation metric and ground-truth isolation tests."""

import json

import pytest
from app.evaluation.naive_rag import (
    evaluate_cases,
    load_evaluation_manifest,
    recall_at_k,
)
from app.schemas.citation import EvidenceCitation, InvalidEvidenceReference
from app.schemas.evaluation import EvaluationManifest
from app.schemas.investigation import (
    InvestigationEvidenceRecord,
    InvestigationResponse,
    StageLatencies,
)


def response(
    *,
    retrieved: list[str] | None = None,
    status: str = "completed",
    generation_status: str = "completed",
    valid: int = 0,
    invalid: int = 0,
) -> InvestigationResponse:
    retrieved = retrieved or []
    return InvestigationResponse(
        run_id="run-1",
        status=status,
        original_incident_query="A user query",
        retrieved_evidence=[
            InvestigationEvidenceRecord(
                evidence_id=f"E{index}",
                rank=index,
                chunk_id=f"chunk-{doc}",
                document_id=doc,
                similarity_score=0.9,
                source_type="synthetic",
            )
            for index, doc in enumerate(retrieved, start=1)
        ],
        retrieval_top_k=5,
        collection_name="incidentiq_knowledge",
        generated_answer="Answer" if generation_status == "completed" else None,
        generation_status=generation_status,
        valid_citations=[
            EvidenceCitation(
                citation_id=f"C{index}",
                evidence_id=f"E{index}",
                rank=index,
                document_id=f"doc-{index}",
                chunk_id=f"chunk-{index}",
                source_type="synthetic",
            )
            for index in range(1, valid + 1)
        ],
        invalid_evidence_references=[
            InvalidEvidenceReference(
                citation_id=f"C{valid + index}",
                reference_text=f"[E{100 + index}]",
                evidence_id=f"E{100 + index}",
                reason="unknown_evidence_id",
            )
            for index in range(1, invalid + 1)
        ],
        latency=StageLatencies(
            retrieval_latency_ms=10,
            llm_generation_latency_ms=20,
            total_pipeline_latency_ms=40,
        ),
    )


class FakePipeline:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.received = []

    def run(self, query):
        self.received.append(query)
        return next(self.answers)


def manifest(root):
    cases = []
    for index in range(1, 7):
        scenario_id = f"INC-{index:03d}"
        truth = root / "data" / "synthetic" / "scenarios" / scenario_id / "ground_truth.json"
        truth.parent.mkdir(parents=True, exist_ok=True)
        truth.write_text(
            json.dumps(
                {
                    "expected_relevant_documents": [f"doc-{index}"],
                    "root_cause": "GROUND_TRUTH_CANARY_SECRET",
                }
            ),
            encoding="utf-8",
        )
        cases.append(
            {
                "scenario_id": scenario_id,
                "query": f"investigate incident {index}",
                "ground_truth_path": f"data/synthetic/scenarios/{scenario_id}/ground_truth.json",
            }
        )
    return EvaluationManifest(manifest_version="test", cases=cases)


def test_default_manifest_contains_six_queries_only() -> None:
    loaded = load_evaluation_manifest()
    assert len(loaded.cases) == 6
    assert all("root cause" not in case.query.lower() for case in loaded.cases)
    assert all(
        case.incident_context is None
        for case in loaded.cases
        if case.scenario_id not in {"INC-005", "INC-006"}
    )
    assert loaded.cases[-1].incident_context is not None
    assert loaded.cases[-1].incident_context.service == "identity-session-api"


def test_recall_at_k_uses_relevant_document_set() -> None:
    assert recall_at_k(["a", "b", "b"], ["b", "c"]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="At least one"):
        recall_at_k([], ["a"])


def test_manifest_rejects_missing_scenario_and_noncanonical_ground_truth_path(tmp_path) -> None:
    valid = manifest(tmp_path)
    with pytest.raises(ValueError):
        EvaluationManifest(manifest_version="bad", cases=valid.cases[:5])
    raw = valid.model_dump(mode="json")
    raw["cases"][0]["ground_truth_path"] = "../../outside.json"
    with pytest.raises(ValueError, match="ground_truth_path"):
        EvaluationManifest.model_validate(raw)


def test_evaluation_never_passes_ground_truth_to_pipeline_and_calculates_metrics(tmp_path) -> None:
    active_manifest = manifest(tmp_path)
    pipeline = FakePipeline(
        [
            response(retrieved=[f"doc-{index}"], valid=1, invalid=1)
            if index == 1
            else response(
                retrieved=[f"wrong-{index}"],
                status="failed" if index == 2 else "completed",
                generation_status="failed" if index == 2 else "skipped_no_evidence",
            )
            for index in range(1, 7)
        ]
    )

    report = evaluate_cases(
        pipeline,
        active_manifest.cases,
        manifest_version=active_manifest.manifest_version,
        project_root=tmp_path,
    )

    assert pipeline.received == [case.query for case in active_manifest.cases]
    assert all(isinstance(query, str) for query in pipeline.received)
    assert all("GROUND_TRUTH_CANARY_SECRET" not in query for query in pipeline.received)
    assert report.cases[0].recall_at_k == 1.0
    assert report.cases[1].recall_at_k == 0.0
    assert report.cases[0].citation_validity_rate == 0.5
    assert report.cases[1].citation_validity_rate is None
    assert report.summary.citation_validity_rate == 0.5
    assert report.summary.answer_generation_attempt_count == 2
    assert report.summary.answer_completion_rate == 0.5
    assert report.summary.failed_investigation_count == 1
    assert report.summary.mean_retrieval_latency_ms == 10
    assert report.summary.mean_total_latency_ms == 40
    assert report.summary.manual_answer_quality_assessed is False
    assert "GROUND_TRUTH_CANARY_SECRET" not in report.model_dump_json()


def test_empty_citations_report_metric_as_not_applicable(tmp_path) -> None:
    active_manifest = manifest(tmp_path)
    pipeline = FakePipeline([response() for _ in active_manifest.cases])
    report = evaluate_cases(
        pipeline,
        active_manifest.cases,
        manifest_version="test",
        project_root=tmp_path,
    )
    assert report.summary.citation_validity_rate is None
