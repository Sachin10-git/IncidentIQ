"""Dry-run or explicitly opt in to live Groq-backed Naive RAG evaluation."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.evaluation.naive_rag import evaluate_cases, load_evaluation_manifest  # noqa: E402
from app.services.investigation_runs import InvestigationRunRepository  # noqa: E402
from app.services.naive_rag import NaiveRAGPipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-live", action="store_true", help="Allow real Groq requests.")
    parser.add_argument("--scenario", help="Run one scenario, for example INC-001.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "naive_rag_baseline.json",
        help="Live report JSON output path.",
    )
    args = parser.parse_args()

    manifest = load_evaluation_manifest()
    cases = manifest.cases
    if args.scenario:
        cases = [case for case in cases if case.scenario_id == args.scenario]
        if not cases:
            parser.error("--scenario must be one of INC-001 through INC-006")

    if not args.execute_live:
        print("DRY RUN: no embeddings, Qdrant requests, LLM requests, or database writes made.")
        for case in cases:
            print(f"{case.scenario_id}: {case.query}")
        print("Add --execute-live only after explicit approval to run live Groq evaluation.")
        return 0

    settings = get_settings()
    if settings.LLM_PROVIDER.strip().lower() != "groq":
        parser.error("Live evaluation requires LLM_PROVIDER=groq.")
    if settings.GROQ_API_KEY is None or not settings.GROQ_API_KEY.get_secret_value().strip():
        parser.error("Live evaluation requires GROQ_API_KEY in local configuration.")

    pipeline = NaiveRAGPipeline(
        settings=settings,
        repository=InvestigationRunRepository(),
    )
    report = evaluate_cases(
        pipeline,
        cases,
        manifest_version=manifest.manifest_version,
        project_root=PROJECT_ROOT,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Evaluation completed for {len(report.cases)} scenario(s).")
    print(f"Report written to: {args.output}")
    print(json.dumps(report.summary.model_dump(mode="json"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
