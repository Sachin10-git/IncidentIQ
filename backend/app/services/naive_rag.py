"""Provider-independent orchestration for the conventional Naive RAG baseline."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any
from uuid import uuid4

from app.core.config import Settings, get_settings
from app.ingestion.embedder import EmbeddingTimings
from app.retrieval.qdrant_store import COLLECTION_NAME, QdrantConnectionError
from app.retrieval.query_embedder import QueryEmbeddingError, embed_query
from app.retrieval.retrieval_service import retrieve_evidence
from app.retrieval.retrieval_verifier import RetrievalResult, RetrievalVerificationError
from app.schemas.citation import CitationValidationResult
from app.schemas.generation import GenerationResponse
from app.schemas.investigation import (
    ErrorCategory,
    InvestigationEvidenceRecord,
    InvestigationResponse,
    InvestigationRunRecord,
    RunStatus,
    StageLatencies,
)
from app.schemas.prompt import IncidentContext, StructuredPrompt
from app.services.citation_handler import CitationValidationError, validate_answer_citations
from app.services.investigation_runs import (
    InvestigationPersistenceError,
    InvestigationRunRepository,
    sanitize_error_message,
)
from app.services.latency import PipelineTimer
from app.services.llm.base import (
    LLMAuthenticationError,
    LLMProviderAPIError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    MissingAPIKeyError,
    UnsupportedLLMProviderError,
)
from app.services.llm.generation_service import generate_answer
from app.services.prompt_builder import PromptConstructionError, build_incident_prompt

NO_EVIDENCE_ANSWER = (
    "No supporting evidence was retrieved, so I cannot provide a grounded incident diagnosis. "
    "Collect relevant logs, metrics, deployment history, and configuration records, then "
    "investigate again."
)
NO_INCLUDED_EVIDENCE_ANSWER = (
    "No retrieved evidence fit within the configured prompt budget, so I cannot provide a "
    "grounded incident diagnosis. Reduce the query scope or review the evidence budget."
)


class NaiveRAGPipeline:
    """Coordinate existing Phase 2 services in a fixed, observable sequence."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        repository: InvestigationRunRepository | None = None,
        embedding_fn: Callable[[str], list[float]] | None = None,
        retrieval_fn: Callable[..., list[RetrievalResult]] | None = None,
        prompt_fn: Callable[..., StructuredPrompt] | None = None,
        generation_fn: Callable[..., GenerationResponse] | None = None,
        citation_fn: Callable[..., CitationValidationResult] | None = None,
        timer_factory: Callable[[], PipelineTimer] = PipelineTimer,
    ) -> None:
        self.settings = settings or get_settings()
        self.repository = repository or InvestigationRunRepository()
        self.embedding_fn = embedding_fn or embed_query
        self._uses_shared_embedding = embedding_fn is None
        self.retrieval_fn = retrieval_fn or retrieve_evidence
        self.prompt_fn = prompt_fn or build_incident_prompt
        self.generation_fn = generation_fn or generate_answer
        self.citation_fn = citation_fn or validate_answer_citations
        self.timer_factory = timer_factory

    def run(
        self,
        original_incident_query: str,
        *,
        context: IncidentContext | Mapping[str, Any] | None = None,
    ) -> InvestigationResponse:
        """Execute one investigation, persist its outcome, and return its result."""

        if not isinstance(original_incident_query, str) or not original_incident_query.strip():
            raise ValueError("Incident query must not be empty or whitespace-only.")
        normalized_context = self._normalize_context(context)
        run_id = str(uuid4())
        timer = self.timer_factory()
        embedding_timings = EmbeddingTimings()

        evidence: list[RetrievalResult] = []
        evidence_records: list[InvestigationEvidenceRecord] = []
        prompt: StructuredPrompt | None = None
        generation: GenerationResponse | None = None
        answer_text: str | None = None
        citations: CitationValidationResult | None = None
        failed_stage: str | None = None

        try:
            failed_stage = "embedding"
            with timer.measure("embedding"):
                if self._uses_shared_embedding:
                    query_embedding = self.embedding_fn(
                        original_incident_query,
                        timings=embedding_timings,
                    )
                else:
                    query_embedding = self.embedding_fn(original_incident_query)

            failed_stage = "retrieval"
            with timer.measure("retrieval"):
                evidence = self.retrieval_fn(
                    original_incident_query,
                    query_embedding=query_embedding,
                    top_k=self.settings.RETRIEVAL_TOP_K,
                    collection_name=COLLECTION_NAME,
                    settings=self.settings,
                )
                evidence_records = self._persisted_evidence(evidence)

            failed_stage = "prompt_construction"
            with timer.measure("prompt_construction"):
                prompt = self.prompt_fn(
                    original_incident_query,
                    evidence,
                    context=normalized_context,
                    settings=self.settings,
                )

            if prompt.included_evidence_ids:
                failed_stage = "llm_generation"
                with timer.measure("llm_generation"):
                    generation = self.generation_fn(prompt, settings=self.settings)
                answer_text = generation.answer_text
            elif evidence:
                answer_text = NO_INCLUDED_EVIDENCE_ANSWER
            else:
                answer_text = NO_EVIDENCE_ANSWER

            failed_stage = "citation_validation"
            with timer.measure("citation_validation"):
                citations = self.citation_fn(
                    generation if generation is not None else answer_text or "",
                    prompt,
                    evidence,
                )
        except Exception as exc:
            category = self._error_category(exc, failed_stage)
            latency = self._latency_snapshot(timer, embedding_timings)
            safe_message = sanitize_error_message(
                str(exc),
                failed_stage=failed_stage,
                error_category=category,
            )
            run_record = self._record(
                run_id=run_id,
                status="failed",
                query=original_incident_query,
                context=normalized_context,
                evidence=evidence_records,
                prompt=prompt,
                generation=generation,
                answer=answer_text,
                citations=citations,
                latency=latency,
                failed_stage=failed_stage,
                error_category=category,
                error_message=safe_message,
                generation_status="failed" if failed_stage == "llm_generation" else None,
            )
            final_latency = self._persist_and_measure(run_record, timer)
            return self._response(
                run_record,
                status="failed",
                latency=final_latency,
            )

        status = "completed" if generation is not None else "insufficient_evidence"
        if generation is not None:
            generation_status = "completed"
        elif evidence:
            generation_status = "skipped_no_included_evidence"
        else:
            generation_status = "skipped_no_evidence"
        run_record = self._record(
            run_id=run_id,
            status="completed",
            query=original_incident_query,
            context=normalized_context,
            evidence=evidence_records,
            prompt=prompt,
            generation=generation,
            answer=answer_text,
            citations=citations,
            latency=self._latency_snapshot(timer, embedding_timings),
            generation_status=generation_status,
        )
        final_latency = self._persist_and_measure(run_record, timer)
        return self._response(run_record, status=status, latency=final_latency)

    @staticmethod
    def _normalize_context(
        context: IncidentContext | Mapping[str, Any] | None,
    ) -> IncidentContext | None:
        if context is None or isinstance(context, IncidentContext):
            return context
        if isinstance(context, Mapping):
            return IncidentContext.model_validate(context)
        raise ValueError("context must be IncidentContext, a mapping, or None.")

    @staticmethod
    def _persisted_evidence(
        evidence: Sequence[RetrievalResult],
    ) -> list[InvestigationEvidenceRecord]:
        records: list[InvestigationEvidenceRecord] = []
        for index, item in enumerate(evidence, start=1):
            records.append(
                InvestigationEvidenceRecord(
                    evidence_id=f"E{index}",
                    rank=item.rank,
                    chunk_id=item.chunk_id,
                    document_id=item.document_id,
                    similarity_score=item.score,
                    source_type=item.source_type,
                    source_name=item.source_name,
                    source_url=item.source_url,
                    point_id=item.point_id,
                    service=item.service,
                    component=item.component,
                    environment=item.environment,
                    version=item.version,
                    document_type=item.document_type,
                    scenario_id=item.scenario_id,
                )
            )
        return records

    def _record(
        self,
        *,
        run_id: str,
        status: RunStatus,
        query: str,
        context: IncidentContext | None,
        evidence: list[InvestigationEvidenceRecord],
        prompt: StructuredPrompt | None,
        generation: GenerationResponse | None,
        answer: str | None,
        citations: CitationValidationResult | None,
        latency: StageLatencies,
        generation_status: str | None = None,
        failed_stage: str | None = None,
        error_category: ErrorCategory | None = None,
        error_message: str | None = None,
    ) -> InvestigationRunRecord:
        return InvestigationRunRecord(
            run_id=run_id,
            status=status,
            original_incident_query=query,
            incident_context=(
                context.model_dump(mode="json", exclude_none=True) if context is not None else None
            ),
            retrieved_evidence=evidence,
            retrieval_top_k=self.settings.RETRIEVAL_TOP_K,
            collection_name=COLLECTION_NAME,
            prompt_version=prompt.prompt_version if prompt is not None else None,
            included_evidence_ids=prompt.included_evidence_ids if prompt is not None else [],
            excluded_evidence_ids=prompt.excluded_evidence_ids if prompt is not None else [],
            evidence_token_count=prompt.evidence_token_count if prompt is not None else None,
            generated_answer=answer,
            llm_provider=(
                generation.provider
                if generation is not None
                else self.settings.LLM_PROVIDER
                if generation_status == "failed"
                else None
            ),
            llm_model=(
                generation.model
                if generation is not None
                else self.settings.GROQ_MODEL
                if generation_status == "failed" and self.settings.LLM_PROVIDER == "groq"
                else None
            ),
            generation_status=generation_status or (generation.status if generation else None),
            finish_reason=generation.finish_reason if generation is not None else None,
            valid_citations=citations.valid_citations if citations is not None else [],
            invalid_evidence_references=(
                citations.invalid_evidence_references if citations is not None else []
            ),
            unique_evidence_ids_used=(
                citations.unique_evidence_ids_used if citations is not None else []
            ),
            citation_validation_status=(
                citations.summary.status if citations is not None else None
            ),
            citation_summary=citations.summary if citations is not None else None,
            latency=latency,
            failed_stage=failed_stage,
            error_category=error_category,
            error_message=error_message,
        )

    def _persist_and_measure(
        self,
        record: InvestigationRunRecord,
        timer: PipelineTimer,
    ) -> StageLatencies:
        """Persist the run, then store total time measured through the first write."""

        try:
            with timer.measure("persistence"):
                self.repository.create_run(record)
        except Exception as exc:
            raise InvestigationPersistenceError(
                "Investigation run could not be persisted; no saved run is being reported."
            ) from exc

        measured_total = timer.finish()
        final_latency = measured_total.model_copy(
            update={
                "embedding_model_initialization_latency_ms": (
                    record.latency.embedding_model_initialization_latency_ms
                ),
                "query_encoding_latency_ms": record.latency.query_encoding_latency_ms,
            }
        )
        try:
            self.repository.update_run(record.run_id, latency=final_latency)
        except Exception as exc:
            raise InvestigationPersistenceError(
                f"Investigation run {record.run_id} was created, but final latency metadata "
                "could not be saved."
            ) from exc
        return final_latency

    @staticmethod
    def _latency_snapshot(
        timer: PipelineTimer,
        embedding_timings: EmbeddingTimings,
    ) -> StageLatencies:
        """Combine overall pipeline stages with shared embedder sub-stage timings."""

        return timer.snapshot().model_copy(
            update={
                "embedding_model_initialization_latency_ms": (
                    embedding_timings.model_initialization_ms
                ),
                "query_encoding_latency_ms": embedding_timings.encoding_ms,
            }
        )

    @staticmethod
    def _response(
        record: InvestigationRunRecord,
        *,
        status: str,
        latency: StageLatencies,
    ) -> InvestigationResponse:
        return InvestigationResponse(
            run_id=record.run_id,
            status=status,
            original_incident_query=record.original_incident_query,
            incident_context=record.incident_context,
            retrieved_evidence=record.retrieved_evidence,
            retrieval_top_k=(
                record.retrieval_top_k
                if record.retrieval_top_k is not None
                else get_settings().RETRIEVAL_TOP_K
            ),
            collection_name=record.collection_name or COLLECTION_NAME,
            prompt_version=record.prompt_version,
            included_evidence_ids=record.included_evidence_ids,
            excluded_evidence_ids=record.excluded_evidence_ids,
            evidence_token_count=record.evidence_token_count,
            generated_answer=record.generated_answer,
            generation_status=record.generation_status,
            llm_provider=record.llm_provider,
            llm_model=record.llm_model,
            finish_reason=record.finish_reason,
            valid_citations=record.valid_citations,
            invalid_evidence_references=record.invalid_evidence_references,
            unique_evidence_ids_used=record.unique_evidence_ids_used,
            citation_summary=record.citation_summary,
            latency=latency,
            failed_stage=record.failed_stage,
            error_category=record.error_category,
            error_message=record.error_message,
        )

    @staticmethod
    def _error_category(exc: Exception, stage: str | None) -> ErrorCategory:
        if isinstance(exc, QueryEmbeddingError):
            return "embedding_error"
        if isinstance(exc, (QdrantConnectionError, RetrievalVerificationError)):
            return "retrieval_error"
        if isinstance(exc, PromptConstructionError):
            return "prompt_error"
        if isinstance(exc, LLMTimeoutError):
            return "llm_timeout"
        if isinstance(exc, (LLMAuthenticationError, MissingAPIKeyError)):
            return "llm_authentication_error"
        if isinstance(exc, LLMRateLimitError):
            return "llm_rate_limit_error"
        if isinstance(
            exc,
            (LLMProviderAPIError, LLMResponseError, UnsupportedLLMProviderError),
        ):
            return "llm_provider_error"
        if isinstance(exc, CitationValidationError):
            return "citation_validation_error"
        return {
            "embedding": "embedding_error",
            "retrieval": "retrieval_error",
            "prompt_construction": "prompt_error",
            "llm_generation": "llm_provider_error",
            "citation_validation": "citation_validation_error",
        }.get(stage or "", "unknown_error")  # type: ignore[return-value]
