"""Safe, read-only discovery and projection of stored evaluation JSON reports."""

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import PROJECT_ROOT
from app.schemas.evaluation_dashboard import (
    EvaluationMetrics,
    EvaluationPhase,
    EvaluationReportDetail,
    EvaluationRunsResponse,
    EvaluationRunSummary,
    EvaluationScenarioSummary,
)

REPORTS_DIRECTORY = PROJECT_ROOT / "reports"
_RUN_ID = re.compile(
    r"(?:naive_rag_baseline|phase4_graph_evaluation_\d{8}T\d{12}Z_[0-9a-f]{8})\Z"
)
_PHASE4_FILE = re.compile(r"phase4_graph_evaluation_\d{8}T\d{12}Z_[0-9a-f]{8}\.json\Z")


class EvaluationReportError(RuntimeError):
    """Raised when a stored evaluation report cannot be read safely."""


class EvaluationReportNotFoundError(LookupError):
    """Raised when a safe report identifier is not present in report storage."""


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = float(value)
    return converted if math.isfinite(converted) and converted >= 0 else None


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed
    except ValueError:
        return None


def _phase(raw: dict[str, Any], run_id: str) -> EvaluationPhase | None:
    if run_id == "naive_rag_baseline" and isinstance(raw.get("summary"), dict):
        return "phase2_naive_rag"
    if raw.get("evaluation") == "phase4_langgraph_workflow":
        return "phase4_corrective_graph"
    return None


def _case_status(case: dict[str, Any], phase: EvaluationPhase) -> str:
    if phase == "phase2_naive_rag":
        investigation = case.get("investigation")
        status = investigation.get("status") if isinstance(investigation, dict) else None
    else:
        status = case.get("workflow_status")
    return status if isinstance(status, str) else "unavailable"


def _scenario_counts(raw: dict[str, Any], phase: EvaluationPhase) -> tuple[int, int, int, int]:
    cases = raw.get("cases")
    if not isinstance(cases, list):
        raise EvaluationReportError("Evaluation report case data is invalid.")
    records = [case for case in cases if isinstance(case, dict)]
    statuses = [_case_status(case, phase) for case in records]
    failed = sum(value == "failed" for value in statuses)
    completed = sum(value == "completed" for value in statuses)
    abstentions = sum(value == "insufficient_evidence" for value in statuses)
    return len(records), completed, failed, abstentions


def _metrics_block(raw: dict[str, Any], phase: EvaluationPhase) -> dict[str, Any]:
    metrics_key = "summary" if phase == "phase2_naive_rag" else "metrics"
    value = raw.get(metrics_key)
    return value if isinstance(value, dict) else {}


def _summary(run_id: str, raw: dict[str, Any]) -> EvaluationRunSummary:
    phase = _phase(raw, run_id)
    if phase is None:
        raise EvaluationReportError("Evaluation report type is not supported.")
    scenario_count, successful, failed, abstentions = _scenario_counts(raw, phase)
    metrics = _metrics_block(raw, phase)
    timestamp = _timestamp(raw.get("created_at"))
    status = "completed" if failed == 0 else "partial" if successful else "failed"
    return EvaluationRunSummary(
        run_id=run_id,
        phase=phase,
        system_name=(
            "Phase 2 · Naive RAG baseline"
            if phase == "phase2_naive_rag"
            else "Phase 4 · Corrective investigation graph"
        ),
        created_at=timestamp,
        manifest_version=raw.get("manifest_version")
        if isinstance(raw.get("manifest_version"), str)
        else None,
        scenario_count=scenario_count,
        successful_scenario_count=successful,
        failed_scenario_count=failed,
        abstention_count=abstentions,
        status=status,
        mean_total_latency_ms=_number(
            metrics.get("mean_total_latency_ms")
        ),
    )


def _claim_summary(case: dict[str, Any]) -> dict[str, int | str | None]:
    verification = case.get("evidence_verification")
    summary = verification.get("summary") if isinstance(verification, dict) else None
    if not isinstance(summary, dict):
        return {}
    result: dict[str, int | str | None] = {}
    for source, target in (
        ("total_claims", "verified_claim_count"),
        ("supported_claims", "supported_claim_count"),
        ("partially_supported_claims", "partially_supported_claim_count"),
        ("unsupported_claims", "unsupported_claim_count"),
        ("contradicted_claims", "contradicted_claim_count"),
    ):
        value = _integer(summary.get(source))
        if value is not None:
            result[target] = value
    status = summary.get("status")
    if isinstance(status, str):
        result["verification_status"] = status
    return result


def _scenario(case: dict[str, Any], phase: EvaluationPhase) -> EvaluationScenarioSummary:
    scenario_id = case.get("scenario_id")
    if not isinstance(scenario_id, str) or not scenario_id:
        raise EvaluationReportError("Evaluation report scenario identity is invalid.")
    if phase == "phase2_naive_rag":
        investigation = case.get("investigation")
        investigation = investigation if isinstance(investigation, dict) else {}
        latency = investigation.get("latency")
        latency = latency if isinstance(latency, dict) else {}
        valid = _integer(case.get("valid_citation_count"))
        invalid = _integer(case.get("invalid_citation_count"))
        retrieval = investigation.get("retrieved_evidence")
        return EvaluationScenarioSummary(
            scenario_id=scenario_id,
            status=_case_status(case, phase),
            retrieved_evidence_count=len(retrieval) if isinstance(retrieval, list) else None,
            recall_at_k=_number(case.get("recall_at_k")),
            answer_generation_attempted=case.get("answer_generation_attempted")
            if isinstance(case.get("answer_generation_attempted"), bool)
            else None,
            answer_generation_completed=case.get("answer_generation_completed")
            if isinstance(case.get("answer_generation_completed"), bool)
            else None,
            valid_citation_occurrences=valid,
            invalid_citation_occurrences=invalid,
            citation_validity_rate=_number(case.get("citation_validity_rate")),
            retrieval_latency_ms=_number(latency.get("retrieval_latency_ms")),
            generation_latency_ms=_number(latency.get("llm_generation_latency_ms")),
            total_latency_ms=_number(latency.get("total_pipeline_latency_ms")),
        )

    retrieval_history = case.get("retrieval_history")
    retrieval_history = retrieval_history if isinstance(retrieval_history, list) else []
    selected = case.get("selected_evidence")
    valid = _integer(case.get("valid_citation_occurrences"))
    invalid = _integer(case.get("invalid_citation_occurrences"))
    latency = case.get("latency")
    latency = latency if isinstance(latency, dict) else {}
    claim = _claim_summary(case)
    return EvaluationScenarioSummary(
        scenario_id=scenario_id,
        status=_case_status(case, phase),
        correction_count=_integer(case.get("correction_count")),
        retrieval_attempt_count=len(retrieval_history),
        retrieved_evidence_count=len(selected) if isinstance(selected, list) else None,
        answer_generation_attempted=case.get("generation_attempted")
        if isinstance(case.get("generation_attempted"), bool)
        else None,
        answer_generation_completed=case.get("generation_completed")
        if isinstance(case.get("generation_completed"), bool)
        else None,
        valid_citation_occurrences=valid,
        invalid_citation_occurrences=invalid,
        citation_validity_rate=(
            valid / (valid + invalid)
            if valid is not None and invalid is not None and valid + invalid
            else None
        ),
        retrieval_latency_ms=_number(latency.get("retrieval_latency_ms")),
        generation_latency_ms=_number(latency.get("llm_generation_latency_ms")),
        total_latency_ms=_number(latency.get("total_pipeline_latency_ms")),
        verification_status=claim.get("verification_status")
        if isinstance(claim.get("verification_status"), str)
        else None,
        verified_claim_count=claim.get("verified_claim_count")
        if isinstance(claim.get("verified_claim_count"), int)
        else None,
        supported_claim_count=claim.get("supported_claim_count")
        if isinstance(claim.get("supported_claim_count"), int)
        else None,
        partially_supported_claim_count=claim.get("partially_supported_claim_count")
        if isinstance(claim.get("partially_supported_claim_count"), int)
        else None,
        unsupported_claim_count=claim.get("unsupported_claim_count")
        if isinstance(claim.get("unsupported_claim_count"), int)
        else None,
        contradicted_claim_count=claim.get("contradicted_claim_count")
        if isinstance(claim.get("contradicted_claim_count"), int)
        else None,
    )


def _detail(run_id: str, raw: dict[str, Any]) -> EvaluationReportDetail:
    run = _summary(run_id, raw)
    cases_raw = raw.get("cases")
    if not isinstance(cases_raw, list) or any(not isinstance(case, dict) for case in cases_raw):
        raise EvaluationReportError("Evaluation report case data is invalid.")
    scenarios = [_scenario(case, run.phase) for case in cases_raw]
    source_metrics = _metrics_block(raw, run.phase)
    scenario_count = run.scenario_count
    failed_count = run.failed_scenario_count
    summary: dict[str, Any] = {
        "scenario_count": scenario_count,
        "successful_scenario_count": run.successful_scenario_count,
        "failed_scenario_count": failed_count,
        "abstention_count": run.abstention_count,
        "mean_recall_at_k": _number(source_metrics.get("mean_recall_at_k")),
        "mean_precision_at_k": _number(source_metrics.get("mean_precision_at_k")),
        "mean_reciprocal_rank": _number(source_metrics.get("mean_reciprocal_rank")),
        "mean_ndcg_at_k": _number(source_metrics.get("mean_ndcg_at_k")),
        "workflow_completion_rate": _number(source_metrics.get("completion_rate")),
        "answer_completion_rate": _number(source_metrics.get("answer_completion_rate")),
        "citation_validity_rate": _number(source_metrics.get("citation_validity_rate")),
        "mean_total_latency_ms": _number(source_metrics.get("mean_total_latency_ms")),
        "mean_retrieval_latency_ms": _mean_available(
            scenario.retrieval_latency_ms for scenario in scenarios
        ),
        "mean_generation_latency_ms": _mean_available(
            scenario.generation_latency_ms for scenario in scenarios
        ),
        "failed_investigation_rate": failed_count / scenario_count if scenario_count else None,
        "mean_correction_count": _number(source_metrics.get("mean_correction_count")),
        "manual_answer_quality_assessed": (
            source_metrics.get("manual_answer_quality_assessed") is True
        ),
    }
    if run.phase == "phase4_corrective_graph":
        corrections = [
            scenario.correction_count
            for scenario in scenarios
            if scenario.correction_count is not None
        ]
        summary["total_correction_attempts"] = sum(corrections)
        summary["correction_trigger_rate"] = (
            sum(count > 0 for count in corrections) / scenario_count if scenario_count else None
        )
        for key in (
            "verified_claim_count",
            "supported_claim_count",
            "partially_supported_claim_count",
            "unsupported_claim_count",
            "contradicted_claim_count",
        ):
            summary[key] = sum(getattr(scenario, key) or 0 for scenario in scenarios)
        total_claims = summary["verified_claim_count"]
        summary["unsupported_claim_rate"] = (
            summary["unsupported_claim_count"] / total_claims if total_claims else None
        )
        summary["contradicted_claim_rate"] = (
            summary["contradicted_claim_count"] / total_claims if total_claims else None
        )
    else:
        summary.update(
            mean_recall_at_k=_number(source_metrics.get("mean_recall_at_k")),
            citation_validity_rate=_number(source_metrics.get("citation_validity_rate")),
        )

    note = (
        "Phase 2 runs the Naive RAG pipeline with query-only inputs."
        if run.phase == "phase2_naive_rag"
        else (
            "Phase 4 uses structured incident context and corrective retrieval. These "
            "conditions differ from the Phase 2 query-only baseline."
        )
    )
    return EvaluationReportDetail(
        run=run,
        metrics=EvaluationMetrics.model_validate(summary),
        scenarios=scenarios,
        methodology_note=note,
    )


def _mean_available(values) -> float | None:
    available = [value for value in values if value is not None]
    return sum(available) / len(available) if available else None


def _read_report(path: Path) -> dict[str, Any]:
    try:
        root = path.parent.resolve()
        resolved = path.resolve(strict=True)
        if resolved.parent != root or resolved.suffix != ".json":
            raise EvaluationReportNotFoundError("Evaluation report was not found.")
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except EvaluationReportNotFoundError:
        raise
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise EvaluationReportError(
            "Stored evaluation report is unavailable or malformed."
        ) from exc
    if not isinstance(raw, dict):
        raise EvaluationReportError("Stored evaluation report is malformed.")
    return raw


def _path_for(run_id: str, reports_dir: Path) -> Path:
    if not _RUN_ID.fullmatch(run_id):
        raise EvaluationReportNotFoundError("Evaluation report was not found.")
    return reports_dir / f"{run_id}.json"


def list_evaluation_reports(
    *, reports_dir: Path = REPORTS_DIRECTORY
) -> EvaluationRunsResponse:
    """Discover only the known Phase 2 baseline and Phase 4 report filename forms."""

    try:
        paths = []
        baseline = reports_dir / "naive_rag_baseline.json"
        if baseline.is_file():
            paths.append(baseline)
        paths.extend(path for path in reports_dir.iterdir() if _PHASE4_FILE.fullmatch(path.name))
    except OSError as exc:
        raise EvaluationReportError("Evaluation report storage is unavailable.") from exc

    runs: list[EvaluationRunSummary] = []
    for path in set(paths):
        try:
            run_id = path.stem
            runs.append(_summary(run_id, _read_report(path)))
        except (EvaluationReportError, EvaluationReportNotFoundError, ValueError):
            continue
    runs.sort(
        key=lambda run: (
            run.created_at.isoformat() if run.created_at is not None else "",
            run.run_id,
        ),
        reverse=True,
    )
    return EvaluationRunsResponse(runs=runs)


def get_evaluation_report(
    run_id: str,
    *,
    reports_dir: Path = REPORTS_DIRECTORY,
) -> EvaluationReportDetail:
    """Read one exact, allow-listed report and return only typed summary data."""

    path = _path_for(run_id, reports_dir)
    if not path.is_file():
        raise EvaluationReportNotFoundError("Evaluation report was not found.")
    return _detail(run_id, _read_report(path))
