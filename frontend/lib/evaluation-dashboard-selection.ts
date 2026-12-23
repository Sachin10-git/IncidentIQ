import type { EvaluationReportDetail } from "./api/evaluations";

export interface EvaluationDashboardReports {
  selected: EvaluationReportDetail | null;
  baseline: EvaluationReportDetail | null;
  comparison: {
    baseline: EvaluationReportDetail;
    corrective: EvaluationReportDetail;
  } | null;
}

/** Resolve reports by identity so a previous request cannot masquerade as the new selection. */
export function resolveEvaluationDashboardReports(
  selectedRunId: string,
  selectedReport: EvaluationReportDetail | null,
  baselineRunId: string,
  baselineReport: EvaluationReportDetail | null,
): EvaluationDashboardReports {
  const selected = selectedReport?.run.run_id === selectedRunId ? selectedReport : null;
  const baseline =
    baselineReport?.run.run_id === baselineRunId &&
    baselineReport.run.phase === "phase2_naive_rag"
      ? baselineReport
      : null;
  const comparison =
    selected?.run.phase === "phase4_corrective_graph" && baseline
      ? { baseline, corrective: selected }
      : null;

  return { selected, baseline, comparison };
}
