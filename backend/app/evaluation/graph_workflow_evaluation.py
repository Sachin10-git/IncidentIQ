"""Evaluation runner for the complete Phase 4 compiled investigation graph.

Ground-truth files are deliberately not loaded here: this runner records
workflow behavior and operational metrics, never labels or root-cause accuracy.
"""

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.evaluation.naive_rag import DEFAULT_MANIFEST_PATH, load_evaluation_manifest
from app.schemas.evaluation import EvaluationCase, EvaluationManifest
from app.schemas.investigation import (
    InvestigationEvidenceRecord,
    InvestigationRunRecord,
    StageLatencies,
)
from app.services.investigation_runs import InvestigationRunRepository

APPEND_CHANNELS = {"retrieval_history", "grading_history", "query_rewrite_history"}


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _run_case(
    graph: Any,
    case: EvaluationCase,
) -> tuple[dict[str, Any], dict[str, list[float]], float]:
    """Stream node updates, merge reducer channels, and time each node invocation."""

    from app.graph.state import create_initial_workflow_state

    state = create_initial_workflow_state(
        case.query,
        incident_context=case.incident_context,
    )
    node_latencies: dict[str, list[float]] = {}
    started = perf_counter()
    previous = started
    try:
        for update in graph.stream(state, stream_mode="updates"):
            now = perf_counter()
            elapsed_ms = max(0.0, (now - previous) * 1000)
            previous = now
            if not isinstance(update, dict):
                continue
            for node_name, partial in update.items():
                node_latencies.setdefault(str(node_name), []).append(elapsed_ms)
                if not isinstance(partial, dict):
                    continue
                for key, value in partial.items():
                    if key in APPEND_CHANNELS and isinstance(value, list):
                        state[key] = [*state.get(key, []), *value]
                    else:
                        state[key] = value
    except Exception as exc:
        state.update(
            workflow_status="failed",
            failed_stage="workflow_execution",
            error_category="unknown_error",
            error_message=f"Compiled graph execution failed ({type(exc).__name__}).",
        )
    total_ms = max(0.0, (perf_counter() - started) * 1000)
    return state, node_latencies, total_ms


def _evidence_records(selected: list[Any]) -> list[InvestigationEvidenceRecord]:
    records: list[InvestigationEvidenceRecord] = []
    for index, item in enumerate(selected, start=1):
        point_id = getattr(item, "point_id", None)
        chunk_id = getattr(item, "chunk_id", None) or point_id
        document_id = getattr(item, "document_id", None) or point_id
        if not chunk_id or not document_id:
            continue
        records.append(
            InvestigationEvidenceRecord(
                evidence_id=f"E{index}",
                rank=getattr(item, "reranked_rank", None) or index,
                chunk_id=chunk_id,
                document_id=document_id,
                similarity_score=float(item.score),
                source_type=getattr(item, "source_type", None) or "unknown",
                source_name=getattr(item, "source_name", None),
                source_url=getattr(item, "source_url", None),
                point_id=point_id,
                service=getattr(item, "service", None),
                component=getattr(item, "component", None),
                environment=getattr(item, "environment", None),
                version=getattr(item, "version", None),
                document_type=getattr(item, "document_type", None),
                scenario_id=getattr(item, "scenario_id", None),
            )
        )
    return records


def _case_record(
    case: EvaluationCase,
    state: dict[str, Any],
    node_latencies: dict[str, list[float]],
    total_ms: float,
    settings: Settings,
) -> dict[str, Any]:
    selected = state.get("selected_evidence", [])
    validation = state.get("citation_validation")
    report = state.get("investigation_report")
    generation = state.get("generation_result")
    workflow_status = state.get("workflow_status", "failed")
    valid_citations = state.get("citations", [])
    invalid_refs = validation.invalid_evidence_references if validation else []
    citation_occurrences = validation.summary.citation_occurrences if validation else 0
    valid_occurrences = sum(item.occurrence_count for item in valid_citations)
    invalid_occurrences = sum(item.occurrence_count for item in invalid_refs)
    node_totals = {name: sum(times) for name, times in node_latencies.items()}
    latency = StageLatencies(
        retrieval_latency_ms=node_totals.get("retriever", 0.0)
        + node_totals.get("fallback_retriever", 0.0),
        llm_generation_latency_ms=node_totals.get("investigation_generator"),
        total_pipeline_latency_ms=total_ms,
    )
    verification = state.get("evidence_verification")
    return {
        "scenario_id": case.scenario_id,
        "query": case.query,
        "workflow_status": workflow_status,
        "correction_count": state.get("correction_count", 0),
        "retrieval_history": _jsonable(state.get("retrieval_history", [])),
        "grading_history": _jsonable(state.get("grading_history", [])),
        "selected_evidence": _jsonable(selected),
        "citations": _jsonable(valid_citations),
        "citation_validation": _jsonable(validation),
        "evidence_verification": _jsonable(verification),
        "investigation_report": _jsonable(report),
        # Failed generation outputs may contain malformed or sensitive provider
        # content. Keep them out of evaluation JSON; sanitized diagnostics remain.
        "generation_result": _jsonable(generation) if workflow_status == "completed" else None,
        "validation_diagnostics": _jsonable(state.get("validation_diagnostics", [])),
        "generation_error_diagnostics": _jsonable(
            state.get("generation_error_diagnostics")
        ),
        "node_latency_ms": node_latencies,
        "latency": latency.model_dump(mode="json"),
        "run_id": str(uuid4()),
        "generation_attempted": generation is not None
        or state.get("failed_stage") == "investigation_generation",
        "generation_completed": workflow_status == "completed" and generation is not None,
        "valid_citation_occurrences": valid_occurrences,
        "invalid_citation_occurrences": invalid_occurrences,
        "citation_occurrences": max(citation_occurrences, valid_occurrences + invalid_occurrences),
        "error": {
            "failed_stage": state.get("failed_stage"),
            "error_category": state.get("error_category"),
            "error_message": state.get("error_message"),
        }
        if workflow_status == "failed"
        else None,
        "_persist": {
            "status": "failed" if workflow_status == "failed" else "completed",
            "original_incident_query": case.query,
            "retrieved_evidence": _evidence_records(selected),
            "retrieval_top_k": settings.RETRIEVAL_TOP_K,
            "collection_name": "incidentiq_knowledge",
            "generated_answer": report.raw_answer_text if report else None,
            "llm_provider": report.provider if report else None,
            "llm_model": report.model if report else None,
            "generation_status": "completed" if generation else (
                "failed" if state.get("failed_stage") == "investigation_generation" else None
            ),
            "finish_reason": generation.finish_reason if generation else None,
            "valid_citations": valid_citations,
            "invalid_evidence_references": invalid_refs,
            "unique_evidence_ids_used": validation.unique_evidence_ids_used if validation else [],
            "citation_validation_status": validation.summary.status if validation else None,
            "citation_summary": validation.summary if validation else None,
            "latency": latency,
            "failed_stage": state.get("failed_stage"),
            "error_category": state.get("error_category"),
            "error_message": state.get("error_message"),
            "workflow_metadata": {
                key: _jsonable(value)
                for key, value in state.items()
                if key
                in {
                    "workflow_status",
                    "incident_context",
                    "correction_count",
                    "query_rewrite_history",
                    "retrieval_history",
                    "grading_history",
                    "selected_evidence",
                    "citations",
                    "citation_validation",
                    "evidence_verification",
                    "investigation_report",
                    "node_latency_ms",
                    "validation_diagnostics",
                    "generation_error_diagnostics",
                }
            }
            | {"node_latency_ms": node_latencies, "total_pipeline_latency_ms": total_ms},
        },
    }


def run_graph_evaluation(
    *,
    graph: Any | None = None,
    manifest: EvaluationManifest | None = None,
    selected_scenario: str | None = None,
    repository: InvestigationRunRepository | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute graph cases and persist each final graph state in SQLite.

    The graph receives only the manifest query. Ground-truth paths are never
    read or passed to graph execution; these aggregate metrics are operational.
    """

    active_manifest = manifest or load_evaluation_manifest()
    selected_cases = active_manifest.cases
    if selected_scenario is not None:
        selected_cases = [case for case in selected_cases if case.scenario_id == selected_scenario]
        if not selected_cases:
            raise ValueError("selected_scenario must be one of INC-001 through INC-006.")
    active_settings = settings or get_settings()
    if graph is None:
        from app.graph.workflow import build_investigation_workflow

        graph = build_investigation_workflow(settings=active_settings)
    active_repository = repository or InvestigationRunRepository()
    cases: list[dict[str, Any]] = []
    for case in selected_cases:
        state, node_latencies, total_ms = _run_case(graph, case)
        result: dict[str, Any] | None = None
        try:
            result = _case_record(case, state, node_latencies, total_ms, active_settings)
            persistence_data = result.pop("_persist")
            record = InvestigationRunRecord(
                run_id=result["run_id"],
                **persistence_data,
            )
            active_repository.create_run(record)
            result["persistence_status"] = "saved"
        except Exception as exc:
            if result is None:
                result = {
                    "scenario_id": case.scenario_id,
                    "query": case.query,
                    "run_id": str(uuid4()),
                    "correction_count": state.get("correction_count", 0),
                    "retrieval_history": _jsonable(state.get("retrieval_history", [])),
                    "grading_history": _jsonable(state.get("grading_history", [])),
                    "selected_evidence": _jsonable(state.get("selected_evidence", [])),
                    "citations": _jsonable(state.get("citations", [])),
                    "evidence_verification": _jsonable(state.get("evidence_verification")),
                    "node_latency_ms": node_latencies,
                    "latency": {"total_pipeline_latency_ms": total_ms},
                    "generation_attempted": False,
                    "generation_completed": False,
                    "valid_citation_occurrences": 0,
                    "invalid_citation_occurrences": 0,
                    "citation_occurrences": 0,
                }
            result["persistence_status"] = "failed"
            result["workflow_status"] = "failed"
            result["error"] = {
                "failed_stage": "evaluation_persistence",
                "error_category": "persistence_error",
                "error_message": f"Could not persist scenario run ({type(exc).__name__}).",
            }
        cases.append(result)

    generations_attempted = sum(case["generation_attempted"] for case in cases)
    generations_completed = sum(case["generation_completed"] for case in cases)
    citations = sum(case["citation_occurrences"] for case in cases)
    valid_citations = sum(case["valid_citation_occurrences"] for case in cases)
    correction_counts = [case["correction_count"] for case in cases]
    total_latencies = [case["latency"]["total_pipeline_latency_ms"] for case in cases]
    return {
        "evaluation": "phase4_langgraph_workflow",
        "manifest_version": active_manifest.manifest_version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "case_count": len(cases),
        "cases": cases,
        "metrics": {
            "completion_rate": sum(case["workflow_status"] == "completed" for case in cases)
            / len(cases)
            if cases
            else None,
            "abstention_rate": sum(
                case["workflow_status"] == "insufficient_evidence" for case in cases
            )
            / len(cases)
            if cases
            else None,
            "failed_run_count": sum(case["workflow_status"] == "failed" for case in cases),
            "mean_correction_count": mean(correction_counts) if cases else None,
            "maximum_correction_count": max(correction_counts) if cases else None,
            "answer_completion_rate": generations_completed / generations_attempted
            if generations_attempted
            else None,
            "citation_validity_rate": valid_citations / citations if citations else None,
            "mean_total_latency_ms": mean(total_latencies) if total_latencies else None,
            "manual_answer_quality_assessed": False,
            "answer_quality_note": (
                "Automatic workflow metrics do not assess root-cause correctness."
            ),
        },
    }


def write_unique_report(report: dict[str, Any], *, reports_dir: Path | None = None) -> Path:
    """Write a new Phase 4 report without replacing an earlier evaluation."""

    directory = reports_dir or PROJECT_ROOT / "reports"
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = directory / f"phase4_graph_evaluation_{timestamp}_{uuid4().hex[:8]}.json"
    with path.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, default=_jsonable)
        output.write("\n")
    return path


def dry_run_plan(
    manifest: EvaluationManifest | None = None, *, selected_scenario: str | None = None
) -> dict[str, Any]:
    """Return the fixed scenario plan without constructing the graph or writing data."""

    active_manifest = manifest or load_evaluation_manifest()
    cases = active_manifest.cases
    if selected_scenario is not None:
        cases = [case for case in cases if case.scenario_id == selected_scenario]
        if not cases:
            raise ValueError("selected_scenario must be one of INC-001 through INC-006.")
    return {
        "mode": "dry_run",
        "requests_made": False,
        "database_writes": False,
        "manifest_version": active_manifest.manifest_version,
        "scenarios": [case.scenario_id for case in cases],
        "queries": [case.query for case in cases],
    }


__all__ = ["DEFAULT_MANIFEST_PATH", "dry_run_plan", "run_graph_evaluation", "write_unique_report"]
