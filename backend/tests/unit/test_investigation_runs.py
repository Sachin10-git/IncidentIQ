"""Temporary-SQLite tests for investigation run persistence."""

from datetime import UTC, datetime

import pytest
from app.db.sqlite import DatabaseConfigurationError, DatabaseError, SQLiteDatabase
from app.schemas.citation import EvidenceCitation, InvalidEvidenceReference
from app.schemas.investigation import (
    InvestigationEvidenceRecord,
    InvestigationRunRecord,
    StageLatencies,
)
from app.services.investigation_runs import (
    DuplicateInvestigationRunError,
    InvestigationPersistenceError,
    InvestigationRunNotFoundError,
    InvestigationRunRepository,
)


def repository(tmp_path):
    db_file = tmp_path / "incidentiq-test.sqlite3"
    return InvestigationRunRepository(SQLiteDatabase(f"sqlite:///{db_file}"))


def completed_record(run_id: str = "run-001") -> InvestigationRunRecord:
    return InvestigationRunRecord(
        run_id=run_id,
        status="completed",
        original_incident_query="Why did payments return HTTP 500?",
        incident_context={"service": "payments-api", "environment": "production"},
        retrieved_evidence=[
            InvestigationEvidenceRecord(
                evidence_id="E1",
                rank=1,
                chunk_id="chunk-1",
                document_id="doc-1",
                similarity_score=0.91,
                source_type="postmortem",
                source_name="Incident archive",
                source_url="https://example.test/postmortem",
            )
        ],
        retrieval_top_k=5,
        collection_name="incidentiq_knowledge",
        prompt_version="1.0",
        included_evidence_ids=["E1"],
        excluded_evidence_ids=["E2"],
        evidence_token_count=123,
        generated_answer="Connection pool saturation likely caused the failures [E1].",
        llm_provider="groq",
        llm_model="unit-model",
        generation_status="completed",
        finish_reason="stop",
        valid_citations=[
            EvidenceCitation(
                citation_id="C1",
                evidence_id="E1",
                rank=1,
                document_id="doc-1",
                chunk_id="chunk-1",
                source_type="postmortem",
                source_url="https://example.test/postmortem",
            )
        ],
        invalid_evidence_references=[
            InvalidEvidenceReference(
                citation_id="C2",
                reference_text="[E99]",
                evidence_id="E99",
                reason="unknown_evidence_id",
            )
        ],
        citation_validation_status="partially_valid",
        latency=StageLatencies(
            embedding_latency_ms=11.0,
            retrieval_latency_ms=24.0,
            prompt_construction_latency_ms=3.0,
            llm_generation_latency_ms=410.0,
            citation_validation_latency_ms=2.0,
            total_pipeline_latency_ms=470.0,
        ),
    )


def test_database_initialization_is_idempotent_and_creates_table(tmp_path) -> None:
    database = SQLiteDatabase(f"sqlite:///{tmp_path / 'init.sqlite3'}")

    database.initialize()
    database.initialize()

    with database.transaction() as connection:
        tables = {
            row["name"]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    assert "investigation_runs" in tables


def test_successful_run_persists_all_run_stages_and_latency(tmp_path) -> None:
    store = repository(tmp_path)
    record = completed_record()

    created = store.create_run(record)
    loaded = store.get_run(record.run_id)

    assert created.run_id == record.run_id
    assert loaded.status == "completed"
    assert loaded.original_incident_query == record.original_incident_query
    assert loaded.incident_context == record.incident_context
    assert loaded.retrieved_evidence[0].evidence_id == "E1"
    assert loaded.retrieved_evidence[0].source_url == "https://example.test/postmortem"
    assert loaded.retrieval_top_k == 5
    assert loaded.collection_name == "incidentiq_knowledge"
    assert loaded.prompt_version == "1.0"
    assert loaded.included_evidence_ids == ["E1"]
    assert loaded.excluded_evidence_ids == ["E2"]
    assert loaded.evidence_token_count == 123
    assert loaded.generated_answer.endswith("[E1].")
    assert loaded.llm_provider == "groq"
    assert loaded.llm_model == "unit-model"
    assert loaded.finish_reason == "stop"
    assert loaded.valid_citations[0].document_id == "doc-1"
    assert loaded.invalid_evidence_references[0].evidence_id == "E99"
    assert loaded.citation_validation_status == "partially_valid"
    assert loaded.latency.total_pipeline_latency_ms == 470.0
    assert loaded.latency.retrieval_latency_ms == 24.0


def test_run_status_can_be_updated_as_pipeline_progresses(tmp_path) -> None:
    store = repository(tmp_path)
    store.create_run(InvestigationRunRecord(run_id="run-progress", original_incident_query="query"))

    updated = store.update_run(
        "run-progress",
        status="completed",
        generated_answer="Finished.",
        generation_status="completed",
        latency=StageLatencies(total_pipeline_latency_ms=12.5),
    )

    assert updated.status == "completed"
    assert updated.generated_answer == "Finished."
    assert updated.updated_at > updated.created_at
    assert store.get_run("run-progress").status == "completed"


def test_failed_run_records_stage_sanitized_error_and_latency(tmp_path) -> None:
    store = repository(tmp_path)
    store.create_run(InvestigationRunRecord(run_id="run-failed", original_incident_query="query"))
    latency = StageLatencies(llm_generation_latency_ms=120.0, total_pipeline_latency_ms=150.0)

    failed = store.fail_run(
        "run-failed",
        failed_stage="llm_generation",
        error_category="llm_provider_error",
        error_message="provider exception included secret gsk_SUPERSECRET in body",
        latency=latency,
    )

    assert failed.status == "failed"
    assert failed.failed_stage == "llm_generation"
    assert failed.error_category == "llm_provider_error"
    assert "SUPERSECRET" not in (failed.error_message or "")
    assert failed.error_message == "LLM generation failed. Provider exception details were omitted."
    assert failed.latency.total_pipeline_latency_ms == 150.0
    assert store.get_run("run-failed").status == "failed"


def test_non_provider_error_messages_are_redacted_before_storage(tmp_path) -> None:
    store = repository(tmp_path)
    store.create_run(InvestigationRunRecord(run_id="run-redact", original_incident_query="query"))

    failed = store.fail_run(
        "run-redact",
        failed_stage="retrieval",
        error_category="retrieval_error",
        error_message="Request failed with Authorization: Bearer abc.def.ghi and api_key=secret123",
    )

    assert "abc.def.ghi" not in (failed.error_message or "")
    assert "secret123" not in (failed.error_message or "")


def test_duplicate_run_ids_are_rejected_without_overwriting(tmp_path) -> None:
    store = repository(tmp_path)
    store.create_run(completed_record("duplicate"))

    with pytest.raises(DuplicateInvestigationRunError):
        store.create_run(completed_record("duplicate"))

    stored = store.get_run("duplicate")
    assert stored.generated_answer == completed_record("duplicate").generated_answer


def test_historical_runs_can_be_retrieved_and_paginated(tmp_path) -> None:
    store = repository(tmp_path)
    first = InvestigationRunRecord(
        run_id="history-a",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        original_incident_query="first",
    )
    second = InvestigationRunRecord(
        run_id="history-b",
        created_at=datetime(2026, 1, 2, tzinfo=UTC),
        original_incident_query="second",
    )
    store.create_run(first)
    store.create_run(second)

    records = store.list_runs(limit=1)

    assert len(records) == 1
    assert records[0].run_id == "history-b"
    assert store.list_runs(offset=1)[0].run_id == "history-a"


def test_missing_runs_raise_application_error(tmp_path) -> None:
    store = repository(tmp_path)

    with pytest.raises(InvestigationRunNotFoundError):
        store.get_run("missing")
    with pytest.raises(InvestigationRunNotFoundError):
        store.update_run("missing", status="failed")


def test_immutable_identity_fields_cannot_be_updated(tmp_path) -> None:
    store = repository(tmp_path)
    record = InvestigationRunRecord(run_id="run-immutable", original_incident_query="query")
    store.create_run(record)

    with pytest.raises(ValueError, match="identity fields"):
        store.update_run("run-immutable", created_at=datetime(2026, 1, 1, tzinfo=UTC))


def test_database_update_failure_rolls_back_transaction(tmp_path) -> None:
    store = repository(tmp_path)
    store.create_run(InvestigationRunRecord(run_id="run-rollback", original_incident_query="query"))
    with store.database.transaction() as connection:
        connection.execute(
            """
            CREATE TRIGGER reject_run_update BEFORE UPDATE ON investigation_runs
            BEGIN SELECT RAISE(ABORT, 'forced transaction failure'); END;
            """
        )

    with pytest.raises(InvestigationPersistenceError, match="Could not update"):
        store.update_run("run-rollback", status="completed")

    assert store.get_run("run-rollback").status == "in_progress"


def test_database_url_must_be_sqlite_file_url() -> None:
    with pytest.raises(DatabaseConfigurationError, match="sqlite"):
        SQLiteDatabase("postgresql://localhost/incidentiq")
    with pytest.raises(DatabaseConfigurationError, match="file"):
        SQLiteDatabase("sqlite:///:memory:")


def test_database_configuration_failure_is_wrapped(tmp_path) -> None:
    file_instead_of_parent = tmp_path / "not-a-directory"
    file_instead_of_parent.write_text("not a directory", encoding="utf-8")
    database = SQLiteDatabase(f"sqlite:///{file_instead_of_parent / 'child.sqlite3'}")

    with pytest.raises(DatabaseError, match="path"):
        database.initialize()
