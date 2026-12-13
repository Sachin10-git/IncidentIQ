"""Mocked end-to-end tests for the conventional Naive RAG pipeline."""

from app.core.config import Settings
from app.db.sqlite import SQLiteDatabase
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.citation import (
    CitationValidationResult,
    CitationValidationSummary,
    EvidenceCitation,
)
from app.schemas.generation import GenerationResponse
from app.schemas.prompt import StructuredPrompt
from app.services.investigation_runs import InvestigationRunRepository
from app.services.naive_rag import NaiveRAGPipeline


def evidence() -> RetrievalResult:
    return RetrievalResult(
        rank=1,
        score=0.91,
        point_id="point-1",
        payload={},
        document_id="doc-1",
        chunk_id="chunk-1",
        source_type="synthetic",
        service="payments",
        component="database",
        environment="production",
        text="Pool saturation was reported.",
        source_name="Incident report",
        source_url="https://example.test/incident",
        version="1.2",
        document_type="incident_report",
        scenario_id="INC-001",
    )


def prompt(query: str, included: list[str] | None = None) -> StructuredPrompt:
    return StructuredPrompt(
        system_prompt="system",
        user_prompt=f"Query: {query}",
        included_evidence_ids=included if included is not None else ["E1"],
        excluded_evidence_ids=["E2"],
        evidence_token_count=12,
        original_incident_query=query,
    )


def citation_result(answer: str = "Investigate pool pressure [E1].") -> CitationValidationResult:
    return CitationValidationResult(
        original_answer_text=answer,
        valid_citations=[
            EvidenceCitation(
                citation_id="C1",
                evidence_id="E1",
                rank=1,
                document_id="doc-1",
                chunk_id="chunk-1",
                source_type="synthetic",
                source_url="https://example.test/incident",
            )
        ],
        invalid_evidence_references=[],
        unique_evidence_ids_used=["E1"],
        summary=CitationValidationSummary(
            status="valid",
            citation_occurrences=1,
            unique_references=1,
            valid_unique_citations=1,
            invalid_unique_references=0,
            repeated_occurrences=0,
            message="valid",
        ),
    )


def make_repository(tmp_path):
    database = SQLiteDatabase(f"sqlite:///{tmp_path / 'pipeline.sqlite3'}")
    return InvestigationRunRepository(database)


def test_successful_run_uses_components_in_order_and_persists_metadata(tmp_path) -> None:
    events = []
    query = "Why is payments returning HTTP 500?"
    incident_context = {"service": "payments", "environment": "production"}
    retrieved = evidence()
    structured_prompt = prompt(query)

    def embed(value):
        events.append("embedding")
        assert value == query
        return [1.0] * 384

    def retrieve(value, **kwargs):
        events.append("retrieval")
        assert value == query
        assert kwargs["query_embedding"] == [1.0] * 384
        return [retrieved]

    def build(value, items, **kwargs):
        events.append("prompt")
        assert items == [retrieved]
        assert kwargs["context"].service == "payments"
        return structured_prompt

    def generate(value, **kwargs):
        events.append("generation")
        assert value is structured_prompt
        return GenerationResponse(
            answer_text="Check pool pressure [E1].", provider="groq", model="test"
        )

    def validate(value, actual_prompt, items):
        events.append("citation")
        assert value.answer_text == "Check pool pressure [E1]."
        assert actual_prompt is structured_prompt
        assert items == [retrieved]
        return citation_result(value.answer_text)

    class OrderedRepository(InvestigationRunRepository):
        def create_run(self, record):
            events.append("persistence")
            return super().create_run(record)

    pipeline = NaiveRAGPipeline(
        settings=Settings(RETRIEVAL_TOP_K=5),
        repository=OrderedRepository(
            SQLiteDatabase(f"sqlite:///{tmp_path / 'pipeline.sqlite3'}")
        ),
        embedding_fn=embed,
        retrieval_fn=retrieve,
        prompt_fn=build,
        generation_fn=generate,
        citation_fn=validate,
    )

    response = pipeline.run(query, context=incident_context)

    assert events == [
        "embedding",
        "retrieval",
        "prompt",
        "generation",
        "citation",
        "persistence",
    ]
    assert response.status == "completed"
    assert response.original_incident_query == query
    assert response.incident_context == incident_context
    assert response.retrieved_evidence[0].source_url == "https://example.test/incident"
    assert response.retrieved_evidence[0].point_id == "point-1"
    assert response.retrieved_evidence[0].service == "payments"
    assert response.retrieved_evidence[0].scenario_id == "INC-001"
    assert response.valid_citations[0].document_id == "doc-1"
    assert response.included_evidence_ids == ["E1"]
    assert response.excluded_evidence_ids == ["E2"]
    assert response.latency.total_pipeline_latency_ms is not None
    assert response.latency.embedding_latency_ms is not None
    assert response.latency.retrieval_latency_ms is not None
    assert response.latency.prompt_construction_latency_ms is not None
    assert response.latency.llm_generation_latency_ms is not None
    assert response.latency.citation_validation_latency_ms is not None
    assert response.latency.persistence_latency_ms is not None
    stored = pipeline.repository.get_run(response.run_id)
    assert stored.status == "completed"
    assert stored.retrieved_evidence[0].document_id == "doc-1"
    assert stored.citation_summary.status == "valid"


def test_no_evidence_skips_generation_and_persists_insufficient_result(tmp_path) -> None:
    calls = []

    def build(query, items, **kwargs):
        return prompt(query, included=[])

    def validate(answer, actual_prompt, items):
        calls.append((answer, actual_prompt, items))
        return CitationValidationResult(
            original_answer_text=answer,
            valid_citations=[],
            invalid_evidence_references=[],
            unique_evidence_ids_used=[],
            summary=CitationValidationSummary(
                status="no_citations",
                citation_occurrences=0,
                unique_references=0,
                valid_unique_citations=0,
                invalid_unique_references=0,
                repeated_occurrences=0,
                message="No citations",
            ),
        )

    pipeline = NaiveRAGPipeline(
        repository=make_repository(tmp_path),
        embedding_fn=lambda _: [1.0] * 384,
        retrieval_fn=lambda *args, **kwargs: [],
        prompt_fn=build,
        generation_fn=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("LLM called")),
        citation_fn=validate,
    )

    response = pipeline.run("What happened?")

    assert response.status == "insufficient_evidence"
    assert "No supporting evidence" in response.generated_answer
    assert response.generation_status == "skipped_no_evidence"
    assert len(calls) == 1
    assert response.latency.total_pipeline_latency_ms is not None
    assert pipeline.repository.get_run(response.run_id).status == "completed"


def test_each_pipeline_stage_failure_is_persisted_with_failed_stage(tmp_path) -> None:
    stages = (
        ("embedding", {"embedding_fn": lambda _: (_ for _ in ()).throw(RuntimeError("embed"))}),
        (
            "retrieval",
            {
                "embedding_fn": lambda _: [1.0] * 384,
                "retrieval_fn": lambda *args, **kwargs: (_ for _ in ()).throw(
                    RuntimeError("qdrant")
                ),
            },
        ),
        (
            "prompt_construction",
            {
                "embedding_fn": lambda _: [1.0] * 384,
                "retrieval_fn": lambda *args, **kwargs: [evidence()],
                "prompt_fn": lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("prompt")),
            },
        ),
        (
            "llm_generation",
            {
                "embedding_fn": lambda _: [1.0] * 384,
                "retrieval_fn": lambda *args, **kwargs: [evidence()],
                "prompt_fn": lambda query, *args, **kwargs: prompt(query),
                "generation_fn": lambda *args, **kwargs: (_ for _ in ()).throw(
                    RuntimeError("api_key=gsk_secret")
                ),
            },
        ),
        (
            "citation_validation",
            {
                "embedding_fn": lambda _: [1.0] * 384,
                "retrieval_fn": lambda *args, **kwargs: [evidence()],
                "prompt_fn": lambda query, *args, **kwargs: prompt(query),
                "generation_fn": lambda *args, **kwargs: GenerationResponse(
                    answer_text="answer", provider="groq", model="test"
                ),
                "citation_fn": lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("cite")),
            },
        ),
    )
    for index, (expected_stage, functions) in enumerate(stages):
        pipeline = NaiveRAGPipeline(repository=make_repository(tmp_path / str(index)), **functions)
        response = pipeline.run("investigate")
        assert response.status == "failed"
        assert response.failed_stage == expected_stage
        assert response.latency.total_pipeline_latency_ms is not None
        saved = pipeline.repository.get_run(response.run_id)
        assert saved.status == "failed"
        assert saved.failed_stage == expected_stage
        assert saved.error_message is not None
        assert "gsk_secret" not in saved.error_message


def test_repeated_investigations_create_distinct_history_records(tmp_path) -> None:
    repository = make_repository(tmp_path)
    pipeline = NaiveRAGPipeline(
        repository=repository,
        embedding_fn=lambda _: [1.0] * 384,
        retrieval_fn=lambda *args, **kwargs: [],
        prompt_fn=lambda query, *args, **kwargs: prompt(query, included=[]),
        citation_fn=lambda answer, *args: CitationValidationResult(
            original_answer_text=answer,
            valid_citations=[],
            invalid_evidence_references=[],
            unique_evidence_ids_used=[],
            summary=CitationValidationSummary(
                status="no_citations",
                citation_occurrences=0,
                unique_references=0,
                valid_unique_citations=0,
                invalid_unique_references=0,
                repeated_occurrences=0,
                message="No citations",
            ),
        ),
    )

    first = pipeline.run("query one")
    second = pipeline.run("query two")

    assert first.run_id != second.run_id
    assert len(repository.list_runs()) == 2


def test_default_query_embedder_timing_breakdown_is_persisted(monkeypatch, tmp_path) -> None:
    import app.services.naive_rag as naive_rag

    def timed_embed(query, *, timings):
        timings.model_initialization_ms = 125.0
        timings.encoding_ms = 10.0
        return [1.0] * 384

    monkeypatch.setattr(naive_rag, "embed_query", timed_embed)
    pipeline = NaiveRAGPipeline(
        repository=make_repository(tmp_path),
        retrieval_fn=lambda *args, **kwargs: [],
        prompt_fn=lambda query, *args, **kwargs: prompt(query, included=[]),
        citation_fn=lambda answer, *args: CitationValidationResult(
            original_answer_text=answer,
            valid_citations=[],
            invalid_evidence_references=[],
            unique_evidence_ids_used=[],
            summary=CitationValidationSummary(
                status="no_citations",
                citation_occurrences=0,
                unique_references=0,
                valid_unique_citations=0,
                invalid_unique_references=0,
                repeated_occurrences=0,
                message="No citations",
            ),
        ),
    )

    response = pipeline.run("query")

    assert response.latency.embedding_model_initialization_latency_ms == 125.0
    assert response.latency.query_encoding_latency_ms == 10.0
    assert response.latency.embedding_latency_ms is not None
    assert response.latency.embedding_latency_ms >= 0.0
    stored = pipeline.repository.get_run(response.run_id)
    assert stored.latency.embedding_model_initialization_latency_ms == 125.0
    assert stored.latency.query_encoding_latency_ms == 10.0


def test_initial_persistence_failure_is_raised_without_claiming_a_saved_run() -> None:
    from app.services.investigation_runs import InvestigationPersistenceError

    class BrokenRepository:
        def create_run(self, record):
            raise RuntimeError("sqlite unavailable")

    pipeline = NaiveRAGPipeline(
        repository=BrokenRepository(),  # type: ignore[arg-type]
        embedding_fn=lambda _: [1.0] * 384,
        retrieval_fn=lambda *args, **kwargs: [],
        prompt_fn=lambda query, *args, **kwargs: prompt(query, included=[]),
        citation_fn=lambda answer, *args: citation_result(answer),
    )

    try:
        pipeline.run("query")
    except InvestigationPersistenceError as exc:
        assert "no saved run is being reported" in str(exc)
    else:
        raise AssertionError("Persistence failure should be surfaced to the caller")
