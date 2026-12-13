"""Evaluation-only runner for the fixed six-scenario Naive RAG baseline."""

import json
from pathlib import Path
from statistics import mean
from typing import Any

from pydantic import ValidationError

from app.core.config import PROJECT_ROOT
from app.schemas.evaluation import (
    EvaluationCase,
    EvaluationCaseResult,
    EvaluationManifest,
    EvaluationMetricSummary,
    NaiveRAGEvaluationReport,
)
from app.schemas.investigation import InvestigationResponse
from app.services.naive_rag import NaiveRAGPipeline

DEFAULT_MANIFEST_PATH = Path(__file__).with_name("naive_rag_manifest.json")


class EvaluationError(RuntimeError):
    """Raised for an invalid manifest or unreadable evaluation ground truth."""


def load_evaluation_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> EvaluationManifest:
    """Load and validate the fixed query manifest, which contains no ground-truth facts."""

    try:
        return EvaluationManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise EvaluationError("Could not load a valid Naive RAG evaluation manifest.") from exc


def _ground_truth_path(case: EvaluationCase, project_root: Path) -> Path:
    expected_relative = Path("data/synthetic/scenarios") / case.scenario_id / "ground_truth.json"
    if Path(case.ground_truth_path.replace("\\", "/")) != expected_relative:
        raise EvaluationError("Ground-truth path does not match the fixed scenario path.")
    root = project_root.resolve()
    path = (root / expected_relative).resolve()
    if root not in path.parents:
        raise EvaluationError("Ground-truth path escapes the project data directory.")
    return path


def load_relevant_document_ids(
    case: EvaluationCase, *, project_root: Path = PROJECT_ROOT
) -> list[str]:
    """Read relevant IDs strictly in the evaluation layer, after a pipeline run."""

    path = _ground_truth_path(case, project_root)
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
        identifiers = data["expected_relevant_documents"]
        if (
            not isinstance(identifiers, list)
            or not identifiers
            or not all(isinstance(value, str) and value.strip() for value in identifiers)
        ):
            raise ValueError("expected_relevant_documents must be a non-empty string list")
        return list(dict.fromkeys(identifiers))
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise EvaluationError(
            f"Could not read relevant document IDs for {case.scenario_id}."
        ) from exc


def recall_at_k(relevant_document_ids: list[str], retrieved_document_ids: list[str]) -> float:
    """Return set-based Recall@K, or zero when no relevant IDs are supplied."""

    relevant = set(relevant_document_ids)
    if not relevant:
        raise ValueError("At least one relevant document ID is required to calculate Recall@K.")
    return len(relevant.intersection(retrieved_document_ids)) / len(relevant)


def _mean_available(values: list[float | None]) -> float | None:
    available = [value for value in values if value is not None]
    return mean(available) if available else None


def evaluate_cases(
    pipeline: NaiveRAGPipeline,
    cases: list[EvaluationCase],
    *,
    manifest_version: str,
    project_root: Path = PROJECT_ROOT,
) -> NaiveRAGEvaluationReport:
    """Run cases without passing evaluation labels into the investigation pipeline."""

    results: list[EvaluationCaseResult] = []
    for case in cases:
        investigation: InvestigationResponse = pipeline.run(case.query)
        # Ground truth is read only after query processing, generation, and persistence finish.
        relevant = load_relevant_document_ids(case, project_root=project_root)
        retrieved = [item.document_id for item in investigation.retrieved_evidence]
        valid_count = sum(item.occurrence_count for item in investigation.valid_citations)
        invalid_count = sum(
            item.occurrence_count for item in investigation.invalid_evidence_references
        )
        extracted_count = valid_count + invalid_count
        generation_attempted = investigation.generation_status in {"completed", "failed"}
        generation_completed = investigation.generation_status == "completed" and bool(
            investigation.generated_answer and investigation.generated_answer.strip()
        )
        results.append(
            EvaluationCaseResult(
                scenario_id=case.scenario_id,
                query=case.query,
                investigation=investigation,
                relevant_document_ids=relevant,
                retrieved_document_ids=retrieved,
                recall_at_k=recall_at_k(relevant, retrieved),
                valid_citation_count=valid_count,
                invalid_citation_count=invalid_count,
                citation_validity_rate=(valid_count / extracted_count if extracted_count else None),
                answer_generation_attempted=generation_attempted,
                answer_generation_completed=generation_completed,
            )
        )

    attempts = sum(result.answer_generation_attempted for result in results)
    completions = sum(result.answer_generation_completed for result in results)
    citation_occurrences = sum(
        result.valid_citation_count + result.invalid_citation_count for result in results
    )
    valid_occurrences = sum(result.valid_citation_count for result in results)
    summary = EvaluationMetricSummary(
        case_count=len(results),
        mean_recall_at_k=mean([result.recall_at_k for result in results]) if results else None,
        citation_validity_rate=(
            valid_occurrences / citation_occurrences if citation_occurrences else None
        ),
        answer_completion_rate=(completions / attempts if attempts else None),
        mean_retrieval_latency_ms=_mean_available(
            [result.investigation.latency.retrieval_latency_ms for result in results]
        ),
        mean_generation_latency_ms=_mean_available(
            [result.investigation.latency.llm_generation_latency_ms for result in results]
        ),
        mean_total_latency_ms=_mean_available(
            [result.investigation.latency.total_pipeline_latency_ms for result in results]
        ),
        failed_investigation_count=sum(
            result.investigation.status == "failed" for result in results
        ),
        answer_generation_attempt_count=attempts,
        citation_occurrence_count=citation_occurrences,
        manual_answer_quality_assessed=False,
    )
    return NaiveRAGEvaluationReport(
        manifest_version=manifest_version,
        cases=results,
        summary=summary,
    )


def run_evaluation(
    pipeline: NaiveRAGPipeline,
    manifest: EvaluationManifest | None = None,
    *,
    project_root: Path = PROJECT_ROOT,
) -> NaiveRAGEvaluationReport:
    """Run all six fixed scenarios and calculate automatic baseline metrics."""

    active_manifest = manifest or load_evaluation_manifest()
    return evaluate_cases(
        pipeline,
        active_manifest.cases,
        manifest_version=active_manifest.manifest_version,
        project_root=project_root,
    )
