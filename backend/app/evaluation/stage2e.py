"""Isolated, no-generation evaluation of complete synthetic incident inputs.

The default CLI mode writes a dry-run report only. ``--execute-retrieval`` opts
into read-only Qdrant searches against the staging collection, local embeddings
and the existing BGE reranker. No provider, incident API, or SQLite repository
is used by this module.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Mapping, Set
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.config import PROJECT_ROOT, get_settings
from app.graph.evidence_correlator import correlate_selected_evidence
from app.graph.evidence_grader import grade_reranked_evidence
from app.graph.fallback_retriever import retrieve_fallback_for_state
from app.graph.query_rewriter import rewrite_query_for_state
from app.graph.reranker import rerank_state_evidence
from app.graph.retriever import retrieve_candidates_for_state
from app.graph.routing import (
    EVIDENCE_BASED_ABSTENTION,
    EVIDENCE_CORRELATION,
    FALLBACK_RETRIEVAL,
    QUERY_REWRITE,
    route_after_grading,
)
from app.graph.state import IncidentWorkflowState, create_initial_workflow_state
from app.retrieval.retrieval_service import retrieve_candidate_evidence
from app.schemas.prompt import IncidentContext
from app.services.context_analyzer import analyze_incident_context

STAGING_COLLECTION = "incidentiq_kafka_staging"
DEFAULT_MANIFEST = Path(__file__).with_name("stage2e_manifest.json")
DEFAULT_JSON_REPORT = PROJECT_ROOT / "reports" / "phase2e_full_incident_input_validation.json"
DEFAULT_MARKDOWN_REPORT = PROJECT_ROOT / "reports" / "phase2e_full_incident_input_validation.md"


class Stage2EScenario(BaseModel):
    """One fully specified controlled synthetic incident input."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str = Field(pattern=r"^INC-TEST-0[1-6]$")
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    severity: str = Field(pattern=r"^(low|medium|high|critical)$")
    affected_service: str = Field(min_length=1)
    environment: str = Field(min_length=1)
    additional_context: dict[str, Any] = Field(default_factory=dict)


def load_manifest(path: Path = DEFAULT_MANIFEST) -> list[Stage2EScenario]:
    """Load and validate exactly the six named synthetic input cases."""

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        scenarios = [Stage2EScenario.model_validate(item) for item in raw["scenarios"]]
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValidationError) as exc:
        raise ValueError("Stage 2E scenario manifest is invalid.") from exc
    expected = [f"INC-TEST-{index:02d}" for index in range(1, 7)]
    if [item.scenario_id for item in scenarios] != expected:
        raise ValueError("Stage 2E manifest must contain the six ordered scenario IDs.")
    return scenarios


def _dump(value: Any) -> Any:
    """Convert supported report values recursively without dropping fields."""

    if isinstance(value, BaseModel):
        return _dump(value.model_dump(mode="python"))
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _dump(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Enum):
        return _dump(value.value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _dump(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dump(item) for item in value]
    if isinstance(value, Set) and not isinstance(value, (str, bytes)):
        converted = [_dump(item) for item in value]
        return sorted(converted, key=lambda item: json.dumps(item, sort_keys=True))
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite numeric values cannot be written to an evaluation report.")
        return value
    raise TypeError(f"Unsupported Stage 2E report value type: {type(value).__name__}")


def _input_query(scenario: Stage2EScenario) -> str:
    context = scenario.additional_context
    lines = [f"Incident: {scenario.title}", f"Severity: {scenario.severity}", scenario.description]
    for key in ("component", "application_version", "version"):
        value = context.get(key)
        if isinstance(value, str) and value.strip():
            lines.append(f"{key.replace('_', ' ').title()}: {value.strip()}")
    return "\n".join(lines)


def _initial_state(scenario: Stage2EScenario) -> IncidentWorkflowState:
    query = _input_query(scenario)
    context = IncidentContext(
        service=scenario.affected_service,
        component=(
            scenario.additional_context.get("component")
            if isinstance(scenario.additional_context.get("component"), str)
            else None
        ),
        environment=scenario.environment,
        application_version=(
            scenario.additional_context.get("application_version")
            if isinstance(scenario.additional_context.get("application_version"), str)
            else None
        ),
    )
    symptoms_value = scenario.additional_context.get("symptoms", [])
    symptoms = [item for item in symptoms_value if isinstance(item, str)] if isinstance(
        symptoms_value, list
    ) else []
    state = create_initial_workflow_state(
        query,
        incident_context=context,
        incident_symptoms=symptoms,
    )
    analysis = analyze_incident_context(query)
    initialized = dict(state)
    initialized["context_analysis"] = analysis
    initialized["incident_symptoms"] = list(
        dict.fromkeys([*symptoms, *analysis.symptoms])
    )
    return IncidentWorkflowState(**initialized)


def _merge_update(
    state: IncidentWorkflowState,
    update: IncidentWorkflowState,
    *,
    append_channels: tuple[str, ...] = (),
) -> IncidentWorkflowState:
    merged = dict(state)
    for key, value in update.items():
        if key in append_channels and isinstance(value, list):
            merged[key] = [*merged.get(key, []), *value]
        else:
            merged[key] = value
    return IncidentWorkflowState(**merged)


def _timed(timings: dict[str, float | None], key: str, action):
    started = perf_counter()
    try:
        return action()
    finally:
        previous = timings.get(key)
        timings[key] = (previous or 0.0) + (perf_counter() - started) * 1000.0


def _run_scenario(
    scenario: Stage2EScenario,
    *,
    candidate_retriever=None,
    reranker_model=None,
) -> dict[str, Any]:
    """Run retrieval, reranking, grading, correction, and optional correlation."""

    total_started = perf_counter()
    timings: dict[str, float | None] = {
        "context_analysis_ms": None,
        "retrieval_ms": None,
        "reranking_ms": None,
        "grading_ms": None,
        "query_rewrite_ms": None,
        "fallback_retrieval_ms": None,
        "correlation_ms": None,
        "generation_ms": None,
        "total_ms": None,
    }
    state = _timed(timings, "context_analysis_ms", lambda: _initial_state(scenario))
    settings = get_settings()

    if candidate_retriever is None:
        def staging_retriever(query, **kwargs):
            return retrieve_candidate_evidence(
                query,
                collection_name=STAGING_COLLECTION,
                **kwargs,
            )

        candidate_retriever = staging_retriever

    retrieval_attempts: list[dict[str, Any]] = []
    grading_attempts: list[dict[str, Any]] = []
    corrective_queries: list[str] = []
    final_route = EVIDENCE_BASED_ABSTENTION
    error_category: str | None = None

    try:
        update = _timed(
            timings,
            "retrieval_ms",
            lambda: retrieve_candidates_for_state(
                state,
                settings=settings,
                candidate_retriever=candidate_retriever,
            ),
        )
        state = _merge_update(state, update, append_channels=("retrieval_history",))

        while True:
            update = _timed(
                timings,
                "reranking_ms",
                lambda: rerank_state_evidence(
                    state,
                    settings=settings,
                    model=reranker_model,
                ),
            )
            state = _merge_update(state, update)
            update = _timed(
                timings,
                "grading_ms",
                lambda: grade_reranked_evidence(state),
            )
            state = _merge_update(
                state,
                update,
                append_channels=("grading_history",),
            )
            state["selected_evidence"] = list(state.get("reranked_evidence", []))
            route = route_after_grading(state)

            if route == QUERY_REWRITE:
                update = _timed(
                    timings,
                    "query_rewrite_ms",
                    lambda: rewrite_query_for_state(state),
                )
                state = _merge_update(
                    state,
                    update,
                    append_channels=("query_rewrite_history",),
                )
                if update.get("query_rewrite_status") != "initiated":
                    final_route = EVIDENCE_BASED_ABSTENTION
                    break
                corrective_queries.append(str(state.get("current_rewritten_query", "")))
                update = _timed(
                    timings,
                    "retrieval_ms",
                    lambda: retrieve_candidates_for_state(
                        state,
                        settings=settings,
                        candidate_retriever=candidate_retriever,
                    ),
                )
                state = _merge_update(state, update, append_channels=("retrieval_history",))
                continue

            if route == FALLBACK_RETRIEVAL:
                update = _timed(
                    timings,
                    "fallback_retrieval_ms",
                    lambda: retrieve_fallback_for_state(
                        state,
                        settings=settings,
                        candidate_retriever=candidate_retriever,
                    ),
                )
                state = _merge_update(state, update, append_channels=("retrieval_history",))
                if update.get("fallback_retrieval_status") != "succeeded":
                    final_route = EVIDENCE_BASED_ABSTENTION
                    break
                corrective_queries.append(str(state.get("current_retrieval_query", "")))
                continue

            final_route = route
            break

        if final_route == EVIDENCE_CORRELATION:
            update = _timed(
                timings,
                "correlation_ms",
                lambda: correlate_selected_evidence(state),
            )
            state = _merge_update(state, update)
        else:
            state["investigation_output"] = {
                "status": "abstained",
                "reason": "Evidence remained insufficient or ambiguous after bounded correction.",
            }
    except Exception as exc:
        error_category = type(exc).__name__
        state["workflow_status"] = "failed"
        state["failed_stage"] = "stage2e_evaluation"
        final_route = EVIDENCE_BASED_ABSTENTION

    timings["total_ms"] = (perf_counter() - total_started) * 1000.0
    retrieval_attempts = [_dump(item) for item in state.get("retrieval_history", [])]
    grading_attempts = [_dump(item) for item in state.get("grading_history", [])]
    last_grading = state.get("evidence_grading")
    return {
        "scenario_id": scenario.scenario_id,
        "input": scenario.model_dump(mode="json"),
        "extracted_context": _dump(state.get("context_analysis")),
        "supplied_context": _dump(state.get("incident_context")),
        "retrieval_attempts": retrieval_attempts,
        "reranked_evidence": _dump(state.get("reranked_evidence", [])),
        "evidence_grades": _dump(last_grading.grades if last_grading else []),
        "evidence_classification": (
            last_grading.overall_classification if last_grading else "unavailable"
        ),
        "grading_attempts": grading_attempts,
        "correction_count": state.get("correction_count", 0),
        "corrective_queries": corrective_queries,
        "corrective_retrieval_triggered": bool(corrective_queries),
        "workflow_route": final_route,
        "abstained": final_route == EVIDENCE_BASED_ABSTENTION,
        "correlation": _dump(state.get("evidence_correlation")),
        "generation_status": "not_run_by_design",
        "error_category": error_category,
        "latency_ms": timings,
        "status": "measured_retrieval_only" if error_category is None else "failed",
    }


def build_report(
    *,
    execute_retrieval: bool = False,
    manifest_path: Path = DEFAULT_MANIFEST,
    candidate_retriever=None,
    reranker_model=None,
) -> dict[str, Any]:
    """Build a dry-run report or perform isolated read-only staging retrieval."""

    scenarios = load_manifest(manifest_path)
    if not execute_retrieval:
        results = [
            {
                "scenario_id": scenario.scenario_id,
                "input": scenario.model_dump(mode="json"),
                "status": "not_run_dry_run",
                "retrieval_attempts": None,
                "reranked_evidence": None,
                "evidence_grades": None,
                "evidence_classification": "unavailable",
                "corrective_retrieval_triggered": None,
                "abstained": None,
                "generation_status": "not_run",
                "latency_ms": None,
            }
            for scenario in scenarios
        ]
        mode = "dry_run"
    else:
        results = [
            _run_scenario(
                scenario,
                candidate_retriever=candidate_retriever,
                reranker_model=reranker_model,
            )
            for scenario in scenarios
        ]
        mode = "read_only_staging_retrieval_no_generation"
    return {
        "evaluation_id": "stage2e_full_incident_input_validation",
        "mode": mode,
        "collection": STAGING_COLLECTION,
        "production_collection_modified": False,
        "llm_calls": 0,
        "sqlite_writes": 0,
        "qdrant_writes": 0,
        "scenario_count": len(results),
        "results": results,
        "limitations": [
            "Generation and generated-report verification are intentionally not run.",
            "A dry run validates the manifest only; retrieval values are unavailable.",
            "Executing retrieval requires the local staging collection and local model artifacts.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render concise scenario status and measured stage data."""

    lines = [
        "# IncidentIQ Stage 2E — Full Incident Input Validation",
        "",
        f"- Mode: `{report['mode']}`",
        f"- Target collection: `{report['collection']}`",
        f"- Scenarios: {report['scenario_count']}",
        "- LLM calls: 0",
        "- SQLite writes: 0",
        "- Qdrant writes: 0",
        "",
        (
            "This report uses controlled synthetic incident inputs, not production incidents "
            "or ground truth."
        ),
        "Retrieval and reranker scores are ranking signals, not probabilities.",
        "",
        "| Scenario | Status | Classification | Corrections | Abstained | Total ms |",
        "|---|---|---|---:|---|---:|",
    ]
    for result in report["results"]:
        latency = result.get("latency_ms")
        total = latency.get("total_ms") if isinstance(latency, dict) else None
        lines.append(
            (
                "| {scenario_id} | {status} | {classification} | {corrections} | "
                "{abstained} | {total} |"
            ).format(
                scenario_id=result["scenario_id"],
                status=result["status"],
                classification=result.get("evidence_classification", "unavailable"),
                corrections=result.get("correction_count", "—"),
                abstained=result.get("abstained", "—"),
                total=f"{total:.2f}" if isinstance(total, (int, float)) else "Unavailable",
            )
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    return "\n".join(lines) + "\n"


def _require_local_qdrant() -> None:
    """Reject accidental remote Qdrant use in this controlled harness."""

    hostname = urlparse(get_settings().QDRANT_URL).hostname
    if hostname not in {"localhost", "127.0.0.1", "::1", "qdrant"}:
        raise ValueError("Stage 2E permits only the local Docker Qdrant service.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute-retrieval",
        action="store_true",
        help="Run read-only retrieval against incidentiq_kafka_staging; never calls an LLM.",
    )
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_REPORT)
    parser.add_argument("--markdown-out", type=Path, default=DEFAULT_MARKDOWN_REPORT)
    args = parser.parse_args()

    if args.execute_retrieval:
        _require_local_qdrant()
        # Prevent implicit Hugging Face downloads; both model artifacts must be cached.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    report = build_report(execute_retrieval=args.execute_retrieval)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.markdown_out.write_text(render_markdown(report), encoding="utf-8")
    print(f"Stage 2E {report['mode']}: {len(report['results'])} scenarios")
    print(f"JSON: {args.json_out}")
    print(f"Markdown: {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
