"""Execution adapter from persisted API incidents to the Phase 4 graph."""

import json
import logging
import traceback
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.graph.state import IncidentWorkflowState, create_initial_workflow_state
from app.retrieval.qdrant_store import COLLECTION_NAME
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.citation import CitationValidationResult
from app.schemas.incident import IncidentStatus, IncidentSubmissionResponse
from app.schemas.incident_investigation import IncidentInvestigationResponse
from app.schemas.investigation import (
    ErrorCategory,
    InvestigationEvidenceRecord,
    InvestigationRunRecord,
    StageLatencies,
)
from app.schemas.investigation_report import InvestigationReport
from app.schemas.prompt import IncidentContext, StructuredPrompt
from app.services.incidents import IncidentRepository
from app.services.investigation_runs import InvestigationRunRepository

_ERROR_CATEGORIES = {
    "embedding_error",
    "retrieval_error",
    "prompt_error",
    "llm_timeout",
    "llm_authentication_error",
    "llm_rate_limit_error",
    "llm_provider_error",
    "structured_output_validation_error",
    "citation_validation_error",
    "persistence_error",
    "unknown_error",
}
_APPEND_CHANNELS = {"retrieval_history", "grading_history", "query_rewrite_history"}
_PROGRESS_EVENT_TYPES = {
    "context_analyzer": "context_analysis",
    "retriever": "evidence_retrieval",
    "reranker": "evidence_reranking",
    "evidence_grader": "evidence_grading",
    "query_rewriter": "query_correction",
    "fallback_retriever": "fallback_retrieval",
    "evidence_correlation": "evidence_correlation",
    "investigation_generator": "investigation_generation",
    "evidence_verifier": "evidence_verification",
    "evidence_abstention": "evidence_abstention",
}
_logger = logging.getLogger(__name__)


class ProgressStreamDisconnected(RuntimeError):
    """Raised by a progress callback to stop work after its client disconnects."""


def _traceback_locations(error: BaseException) -> list[dict[str, str | int]]:
    """Return stack locations only, excluding exception text and local values."""

    return [
        {
            "file": Path(frame.filename).name,
            "line": frame.lineno,
            "function": frame.name,
        }
        for frame in traceback.extract_tb(error.__traceback__)[-32:]
    ]


def _execution_diagnostic(
    error: Exception,
    *,
    incident_id: str,
    run_id: str,
    failed_stage: str,
) -> dict[str, Any]:
    """Build safe internal diagnostics without exception messages or locals."""

    diagnostic: dict[str, Any] = {
        "incident_id": incident_id,
        "run_id": run_id,
        "failed_stage": failed_stage,
        "exception_type": type(error).__name__,
        "traceback": _traceback_locations(error),
        "cause_chain": [],
    }
    seen = {id(error)}
    cause = error.__cause__ or error.__context__
    while cause is not None and id(cause) not in seen and len(diagnostic["cause_chain"]) < 4:
        seen.add(id(cause))
        diagnostic["cause_chain"].append(
            {
                "exception_type": type(cause).__name__,
                "traceback": _traceback_locations(cause),
            }
        )
        cause = cause.__cause__ or cause.__context__
    return diagnostic


def log_investigation_execution_exception(
    error: Exception,
    *,
    incident_id: str,
    run_id: str,
    failed_stage: str,
) -> dict[str, Any]:
    """Log safe exception details and return the same internal diagnostic record."""

    diagnostic = _execution_diagnostic(
        error,
        incident_id=incident_id,
        run_id=run_id,
        failed_stage=failed_stage,
    )
    _logger.error(
        "Incident investigation execution failed: incident_id=%s run_id=%s "
        "failed_stage=%s diagnostic=%s",
        diagnostic["incident_id"],
        diagnostic["run_id"],
        diagnostic["failed_stage"],
        json.dumps(diagnostic, sort_keys=True),
    )
    return diagnostic


def _incident_graph_input(
    incident: IncidentSubmissionResponse,
) -> tuple[str, IncidentContext | None, list[str]]:
    """Map submitted fields into the existing query, context, and symptom channels."""

    query = f"Incident: {incident.title}\nSeverity: {incident.severity}\n\n{incident.description}"
    extra = incident.additional_context or {}
    technical_context = [
        ("Error logs and messages", extra.get("error_logs")),
        ("Deployment context", extra.get("deployment_context")),
        (
            "Additional investigation context",
            extra.get("additional_investigation_context"),
        ),
    ]
    context_lines = [
        f"{label}:\n{value.strip()}"
        for label, value in technical_context
        if isinstance(value, str) and value.strip()
    ]
    if context_lines:
        query = f"{query}\n\nAdditional technical context:\n" + "\n\n".join(context_lines)

    component = extra.get("component") if isinstance(extra.get("component"), str) else None
    version_value = extra.get("application_version", extra.get("version"))
    application_version = version_value if isinstance(version_value, str) else None
    timestamp = extra.get("incident_timestamp")
    incident_timestamp = (
        timestamp if isinstance(timestamp, (str, datetime)) else None
    )
    context_values = {
        "service": incident.affected_service,
        "component": component,
        "environment": incident.environment,
        "application_version": application_version,
        "incident_timestamp": incident_timestamp,
    }
    context = IncidentContext(**context_values) if any(context_values.values()) else None

    raw_symptoms = extra.get("symptoms")
    if isinstance(raw_symptoms, str) and raw_symptoms.strip():
        symptoms = [raw_symptoms.strip()]
    elif isinstance(raw_symptoms, list):
        symptoms = [item.strip() for item in raw_symptoms if isinstance(item, str) and item.strip()]
    else:
        symptoms = []
    return query, context, symptoms


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _evidence_records(evidence: Any) -> list[InvestigationEvidenceRecord]:
    if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)):
        return []
    records: list[InvestigationEvidenceRecord] = []
    for index, item in enumerate(evidence, start=1):
        if not isinstance(item, RetrievalResult):
            continue
        chunk_id = item.chunk_id or item.point_id
        document_id = item.document_id or item.point_id
        if not chunk_id or not document_id:
            continue
        records.append(
            InvestigationEvidenceRecord(
                evidence_id=f"E{index}",
                rank=getattr(item, "reranked_rank", None) or item.rank,
                chunk_id=chunk_id,
                document_id=document_id,
                similarity_score=float(item.score),
                source_type=item.source_type or "unknown",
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


def _category(value: Any) -> ErrorCategory | None:
    return value if isinstance(value, str) and value in _ERROR_CATEGORIES else None


def _persisted_status(workflow_status: str) -> tuple[str, IncidentStatus]:
    if workflow_status in {"completed", "insufficient_evidence"}:
        return "completed", workflow_status  # type: ignore[return-value]
    return "failed", "failed"


def _record_updates(
    state: IncidentWorkflowState,
    *,
    query: str,
    context: IncidentContext | None,
    total_ms: float,
) -> dict[str, Any]:
    prompt = state.get("prompt")
    report = state.get("investigation_report")
    generation = state.get("generation_result")
    citations = state.get("citations", [])
    citation_validation = state.get("citation_validation")
    selected = state.get("selected_evidence", [])
    return {
        "status": _persisted_status(str(state.get("workflow_status")))[0],
        "original_incident_query": query,
        "incident_context": context.model_dump(mode="json", exclude_none=True)
        if context
        else None,
        "retrieved_evidence": _evidence_records(selected),
        "prompt_version": prompt.prompt_version if isinstance(prompt, StructuredPrompt) else None,
        "included_evidence_ids": prompt.included_evidence_ids
        if isinstance(prompt, StructuredPrompt)
        else [],
        "excluded_evidence_ids": prompt.excluded_evidence_ids
        if isinstance(prompt, StructuredPrompt)
        else [],
        "evidence_token_count": prompt.evidence_token_count
        if isinstance(prompt, StructuredPrompt)
        else None,
        "generated_answer": report.raw_answer_text
        if isinstance(report, InvestigationReport)
        and state.get("workflow_status") == "completed"
        else None,
        "llm_provider": report.provider if isinstance(report, InvestigationReport) else None,
        "llm_model": report.model if isinstance(report, InvestigationReport) else None,
        "generation_status": "completed"
        if generation is not None and state.get("workflow_status") == "completed"
        else "failed"
        if state.get("failed_stage") == "investigation_generation"
        else None,
        "finish_reason": report.finish_reason if isinstance(report, InvestigationReport) else None,
        "valid_citations": citations,
        "invalid_evidence_references": citation_validation.invalid_evidence_references
        if isinstance(citation_validation, CitationValidationResult)
        else [],
        "unique_evidence_ids_used": citation_validation.unique_evidence_ids_used
        if isinstance(citation_validation, CitationValidationResult)
        else [],
        "citation_validation_status": citation_validation.summary.status
        if isinstance(citation_validation, CitationValidationResult)
        else None,
        "citation_summary": citation_validation.summary
        if isinstance(citation_validation, CitationValidationResult)
        else None,
        "latency": StageLatencies(total_pipeline_latency_ms=total_ms),
        "failed_stage": state.get("failed_stage"),
        "error_category": _category(state.get("error_category")),
        "error_message": "Investigation workflow failed."
        if state.get("workflow_status") == "failed"
        else None,
        "workflow_metadata": {
            "workflow_status": state.get("workflow_status"),
            "correction_count": state.get("correction_count", 0),
            "retrieval_history": _jsonable(state.get("retrieval_history", [])),
            "grading_history": _jsonable(state.get("grading_history", [])),
            "selected_evidence": _jsonable(selected),
            "evidence_correlation": _jsonable(state.get("evidence_correlation")),
            "citations": _jsonable(citations),
            "evidence_verification": _jsonable(state.get("evidence_verification")),
            "investigation_report": _jsonable(report)
            if isinstance(report, InvestigationReport)
            and state.get("workflow_status") != "failed"
            else None,
        },
    }


def execute_incident_investigation(
    incident: IncidentSubmissionResponse,
    *,
    graph: Any,
    incident_repository: IncidentRepository,
    run_repository: InvestigationRunRepository,
    settings: Settings | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> IncidentInvestigationResponse:
    """Run the existing graph once, optionally streaming sanitized node progress."""

    active_settings = settings or get_settings()
    query, context, symptoms = _incident_graph_input(incident)
    run_id = str(uuid4())
    context_record = context.model_dump(mode="json", exclude_none=True) if context else None
    incident_repository.begin_investigation(incident.incident_id)
    try:
        run_repository.create_run(
            InvestigationRunRecord(
                run_id=run_id,
                incident_id=incident.incident_id,
                original_incident_query=query,
                incident_context=context_record,
                retrieval_top_k=active_settings.RETRIEVAL_TOP_K,
                collection_name=COLLECTION_NAME,
                workflow_metadata={
                    "workflow_status": "pending",
                    "incident_severity": incident.severity,
                    "submitted_additional_context": incident.additional_context,
                },
            )
        )
    except Exception:
        incident_repository.update_status(incident.incident_id, incident.status)
        raise

    started = perf_counter()
    run_state: IncidentWorkflowState = {}
    progress_delivery_available = progress_callback is not None

    def notify(event_type: str, **progress: Any) -> None:
        nonlocal progress_delivery_available
        if not progress_delivery_available or progress_callback is None:
            return
        event = {
            "incident_id": incident.incident_id,
            "run_id": run_id,
            "event_type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "progress": progress,
        }
        try:
            progress_callback(event)
        except ProgressStreamDisconnected:
            # A real client disconnect is the established cancellation signal.
            raise
        except Exception as exc:
            # Progress delivery is best effort. A queue/loop delivery error must
            # not turn a healthy investigation into a failed run.
            progress_delivery_available = False
            _logger.warning(
                "Incident investigation progress delivery disabled: incident_id=%s "
                "run_id=%s event_type=%s exception_type=%s",
                incident.incident_id,
                run_id,
                event_type,
                type(exc).__name__,
            )

    try:
        initial_state = create_initial_workflow_state(
            query,
            incident_context=context,
            incident_symptoms=symptoms,
        )
        run_state = dict(initial_state)
        notify("investigation_started", status="investigating")
        if progress_callback is None:
            final_state = graph.invoke(initial_state)
        else:
            for update in graph.stream(initial_state, stream_mode="updates"):
                if not isinstance(update, dict):
                    continue
                for node_name, partial in update.items():
                    if not isinstance(partial, dict):
                        continue
                    for key, value in partial.items():
                        if key in _APPEND_CHANNELS and isinstance(value, list):
                            run_state[key] = [*run_state.get(key, []), *value]
                        else:
                            run_state[key] = value
                    event_type = _PROGRESS_EVENT_TYPES.get(str(node_name))
                    if event_type:
                        node_failed = (
                            partial.get("workflow_status") == "failed"
                            or partial.get("failed_stage") is not None
                        )
                        notify(
                            event_type,
                            status="failed" if node_failed else "completed",
                            correction_count=run_state.get("correction_count", 0),
                        )
            final_state = run_state
        if not isinstance(final_state, dict):
            raise TypeError("Compiled investigation workflow returned an invalid state.")
    except Exception as exc:
        total_ms = max(0.0, (perf_counter() - started) * 1000)
        diagnostic = log_investigation_execution_exception(
            exc,
            incident_id=incident.incident_id,
            run_id=run_id,
            failed_stage="workflow_execution",
        )
        failure_state: IncidentWorkflowState = {
            **run_state,
            "workflow_status": "failed",
            "failed_stage": "workflow_execution",
            "error_category": "unknown_error",
            "error_message": "Investigation workflow failed.",
        }
        updates = _record_updates(
            failure_state,
            query=query,
            context=context,
            total_ms=total_ms,
        )
        updates["status"] = "failed"
        updates["failed_stage"] = "workflow_execution"
        updates["error_category"] = "unknown_error"
        updates["error_message"] = "Investigation workflow failed."
        updates["workflow_metadata"] = {
            **(updates.get("workflow_metadata") or {}),
            "workflow_execution_diagnostic": diagnostic,
        }
        updates["latency"] = StageLatencies(total_pipeline_latency_ms=total_ms)
        run_repository.update_run(run_id, **updates)
        incident_repository.update_status(incident.incident_id, "failed")
        result = IncidentInvestigationResponse(
            incident_id=incident.incident_id,
            run_id=run_id,
            execution_status="failed",
            error_message="Investigation workflow failed.",
        )
        try:
            notify("investigation_failed", status="failed")
        except Exception:
            pass
        return result

    total_ms = max(0.0, (perf_counter() - started) * 1000)
    workflow_status = final_state.get("workflow_status")
    if workflow_status not in {"completed", "insufficient_evidence", "failed"}:
        final_state = {
            **final_state,
            "workflow_status": "failed",
            "failed_stage": "workflow_execution",
            "error_category": "unknown_error",
        }
        workflow_status = "failed"
    run_status, incident_status = _persisted_status(workflow_status)
    run_repository.update_run(
        run_id,
        incident_id=incident.incident_id,
        **_record_updates(final_state, query=query, context=context, total_ms=total_ms),
    )
    incident_repository.update_status(incident.incident_id, incident_status)

    report = final_state.get("investigation_report")
    result = IncidentInvestigationResponse(
        incident_id=incident.incident_id,
        run_id=run_id,
        execution_status=workflow_status,
        report=report if isinstance(report, InvestigationReport) else None,
        error_message="Investigation workflow failed." if run_status == "failed" else None,
    )
    terminal_event = {
        "completed": "investigation_completed",
        "insufficient_evidence": "investigation_insufficient_evidence",
        "failed": "investigation_failed",
    }[workflow_status]
    try:
        notify(terminal_event, status=workflow_status)
    except Exception:
        pass
    return result
