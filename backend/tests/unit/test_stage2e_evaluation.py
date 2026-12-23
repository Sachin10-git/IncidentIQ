import json
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from app.evaluation import stage2e
from app.graph.evidence_grader import grade_reranked_evidence
from app.graph.state import create_initial_workflow_state
from app.retrieval.qdrant_store import COLLECTION_NAME
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.prompt import IncidentContext


class MockCrossEncoder:
    def predict(self, pairs, show_progress_bar=False):
        assert pairs
        return [0.8] * len(pairs)


def _result() -> RetrievalResult:
    return RetrievalResult(
        rank=1,
        score=0.8,
        point_id="point-1",
        payload={"doc_id": "doc-1", "chunk_id": "chunk-1"},
        document_id="doc-1",
        chunk_id="chunk-1",
        source_type="technical_document",
        service="kafka-consumer-service",
        component="Kafka consumer group",
        environment="production",
        text=(
            "Kafka consumer group max.poll.interval.ms settings. Inspect consumer lag and "
            "verify the partition assignment before restarting a consumer."
        ),
        source_name="Apache Kafka",
        source_url="https://kafka.apache.org/",
        version=None,
        document_type="technical_document",
        scenario_id=None,
    )


def test_manifest_has_six_valid_full_incident_inputs():
    cases = stage2e.load_manifest()

    assert [case.scenario_id for case in cases] == [f"INC-TEST-{i:02d}" for i in range(1, 7)]
    assert all(case.title and case.description and case.severity for case in cases)
    assert all(case.affected_service and case.environment for case in cases)
    assert all("Controlled synthetic test input" in case.description for case in cases)


def test_dry_run_has_no_measured_or_fabricated_retrieval_values():
    report = stage2e.build_report()

    assert report["mode"] == "dry_run"
    assert report["collection"] == "incidentiq_kafka_staging"
    assert report["llm_calls"] == report["sqlite_writes"] == report["qdrant_writes"] == 0
    assert len(report["results"]) == 6
    assert {item["status"] for item in report["results"]} == {"not_run_dry_run"}
    assert all(item["retrieval_attempts"] is None for item in report["results"])


def test_execution_explicitly_selects_staging_and_never_calls_provider(monkeypatch):
    collection_calls = []

    def fake_retrieve(query, *, collection_name, **kwargs):
        collection_calls.append(collection_name)
        return [_result()]

    monkeypatch.setattr(stage2e, "retrieve_candidate_evidence", fake_retrieve)
    report = stage2e.build_report(
        execute_retrieval=True,
        reranker_model=MockCrossEncoder(),
    )

    assert collection_calls
    assert set(collection_calls) == {"incidentiq_kafka_staging"}
    assert COLLECTION_NAME == "incidentiq_knowledge"
    assert report["production_collection_modified"] is False
    assert report["llm_calls"] == report["sqlite_writes"] == report["qdrant_writes"] == 0
    assert len(report["results"]) == 6
    assert all(item["generation_status"] == "not_run_by_design" for item in report["results"])


def test_reports_are_complete_and_serializable():
    report = stage2e.build_report()
    serialized = json.dumps(report)
    markdown = stage2e.render_markdown(report)

    assert "INC-TEST-06" in serialized
    assert "generation_status" in serialized
    assert "Total ms" in markdown
    assert "INC-TEST-01" in markdown and "INC-TEST-06" in markdown


def test_measured_run_records_context_grades_and_correction_fields(monkeypatch):
    monkeypatch.setattr(
        stage2e,
        "retrieve_candidate_evidence",
        lambda query, **kwargs: [_result()],
    )
    scenario = stage2e.load_manifest()[0]

    result = stage2e._run_scenario(scenario, reranker_model=MockCrossEncoder())

    assert result["input"]["scenario_id"] == "INC-TEST-01"
    assert result["extracted_context"] is not None
    assert result["retrieval_attempts"]
    assert result["reranked_evidence"]
    assert result["evidence_grades"]
    assert result["evidence_classification"] in {"sufficient", "ambiguous", "insufficient"}
    assert result["corrective_retrieval_triggered"] in {True, False}
    assert result["latency_ms"]["total_ms"] >= 0
    assert result["generation_status"] == "not_run_by_design"
    json.dumps(result)


def test_retrieval_result_serialization_preserves_all_fields_and_nulls():
    result = _result()

    converted = stage2e._dump(result)

    assert converted == {
        "rank": 1,
        "score": 0.8,
        "point_id": "point-1",
        "payload": {"doc_id": "doc-1", "chunk_id": "chunk-1"},
        "document_id": "doc-1",
        "chunk_id": "chunk-1",
        "source_type": "technical_document",
        "service": "kafka-consumer-service",
        "component": "Kafka consumer group",
        "environment": "production",
        "text": result.text,
        "source_name": "Apache Kafka",
        "source_url": "https://kafka.apache.org/",
        "version": None,
        "document_type": "technical_document",
        "scenario_id": None,
        "reranker_score": None,
        "reranked_rank": None,
    }


def test_nested_grading_and_report_objects_are_json_compatible():
    evidence = _result()
    state = create_initial_workflow_state(
        "Kafka consumer lag and processing throughput",
        incident_context=IncidentContext(
            service="kafka-consumer-service",
            component="Kafka consumer group",
            environment="production",
        ),
    )
    state["reranked_evidence"] = [evidence]
    grading_update = grade_reranked_evidence(state)
    report = {
        "candidate": evidence,
        "grades": grading_update["evidence_grading"],
        "history": grading_update["grading_history"],
    }

    encoded = json.dumps(stage2e._dump(report), sort_keys=True)
    decoded = json.loads(encoded)

    assert decoded["candidate"]["document_id"] == "doc-1"
    assert decoded["candidate"]["reranker_score"] is None
    assert decoded["grades"]["grades"][0]["retrieved_evidence"]["text"] == evidence.text
    assert decoded["grades"]["grades"][0]["reasons"]


def test_dump_supports_nested_dataclasses_enums_dates_and_deterministic_sets():
    class Label(Enum):
        DIRECT = "direct"

    @dataclass(frozen=True)
    class Nested:
        label: Label
        created_at: datetime
        ids: set[str]

    value = Nested(
        label=Label.DIRECT,
        created_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
        ids={"b", "a"},
    )

    assert stage2e._dump(value) == {
        "label": "direct",
        "created_at": "2026-01-02T00:00:00+00:00",
        "ids": ["a", "b"],
    }


def test_dump_rejects_unsupported_objects_instead_of_stringifying():
    class Unsupported:
        pass

    try:
        stage2e._dump(Unsupported())
    except TypeError as exc:
        assert "Unsupported Stage 2E report value type" in str(exc)
    else:
        raise AssertionError("unsupported report object should be rejected")
