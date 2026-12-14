"""Dry-run or explicitly opt in to the live six-scenario Phase 4 graph evaluation."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.evaluation.graph_workflow_evaluation import (  # noqa: E402
    dry_run_plan,
    run_graph_evaluation,
    write_unique_report,
)
from app.evaluation.naive_rag import load_evaluation_manifest  # noqa: E402
from app.graph.workflow import build_investigation_workflow  # noqa: E402
from app.services.investigation_runs import InvestigationRunRepository  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-live", action="store_true", help="Allow Groq and Qdrant calls.")
    parser.add_argument("--scenario", help="Run one scenario, for example INC-001.")
    args = parser.parse_args()
    manifest = load_evaluation_manifest()
    try:
        plan = dry_run_plan(manifest, selected_scenario=args.scenario)
    except ValueError as exc:
        parser.error(str(exc))

    if not args.execute_live:
        print("DRY RUN: no Groq/Qdrant requests, model loading, or SQLite writes made.")
        for scenario_id, query in zip(plan["scenarios"], plan["queries"], strict=True):
            print(f"{scenario_id}: {query}")
        print("Add --execute-live only when authorized to run a live evaluation.")
        return 0

    settings = get_settings()
    if settings.LLM_PROVIDER.strip().casefold() != "groq":
        parser.error("Live evaluation requires LLM_PROVIDER=groq.")
    if settings.GROQ_API_KEY is None or not settings.GROQ_API_KEY.get_secret_value().strip():
        parser.error("Live evaluation requires GROQ_API_KEY in local configuration.")

    graph = build_investigation_workflow(settings=settings)
    report = run_graph_evaluation(
        graph=graph,
        manifest=manifest,
        selected_scenario=args.scenario,
        repository=InvestigationRunRepository(),
        settings=settings,
    )
    path = write_unique_report(report)
    print(f"Phase 4 evaluation completed for {report['case_count']} scenario(s).")
    print(f"Separate report saved to: {path}")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
