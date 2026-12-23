"use client";

import { useEffect, useMemo, useReducer, useRef, useState, type KeyboardEvent } from "react";
import { createPortal } from "react-dom";
import {
  Button,
  EmptyState,
  ErrorState,
  LoadingIndicator,
  SelectInput,
  Skeleton,
  StatusBadge,
  type StatusTone,
} from "@/components/ui";
import {
  EvaluationApiError,
  fetchEvaluationReport,
  fetchEvaluationRuns,
  type EvaluationMetrics,
  type EvaluationReportDetail,
  type EvaluationRunSummary,
} from "@/lib/api/evaluations";
import { resolveEvaluationDashboardReports } from "@/lib/evaluation-dashboard-selection";
import {
  createEvaluationScrollLock,
  evaluationReportDialogReducer,
  handleEvaluationDialogKey,
  triggerEvaluationPrint,
} from "@/lib/evaluation-report-dialog";

function formatPercent(value: number | null) {
  return value === null || !Number.isFinite(value) ? "Not evaluated" : `${(value * 100).toFixed(1)}%`;
}

function formatLatency(value: number | null) {
  if (value === null || !Number.isFinite(value)) return "Not evaluated";
  if (value < 1000) return `${Math.round(value)} ms`;
  if (value < 60_000) return `${(value / 1000).toFixed(2)} s`;
  return `${(value / 60_000).toFixed(2)} min`;
}

function formatDate(value: string | null) {
  if (!value) return "Timestamp not recorded";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Timestamp not recorded"
    : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short", timeZone: "UTC" }).format(date) + " UTC";
}

function statusTone(status: string): StatusTone {
  if (status === "completed") return "success";
  if (status === "partial") return "caution";
  if (status === "failed") return "failure";
  return "neutral";
}

function MetricValue({
  label,
  value,
  detail,
}: {
  label: string;
  value: string;
  detail?: string;
}) {
  return (
    <div className="min-w-0 border-b border-border py-3 last:border-b-0 sm:border-b-0 sm:border-r sm:px-4 sm:first:pl-0 sm:last:border-r-0 sm:last:pr-0">
      <dt className="text-label font-semibold uppercase tracking-[0.06em] text-muted">{label}</dt>
      <dd className="mt-1 break-words font-mono text-xl font-medium text-ink">{value}</dd>
      {detail ? <p className="mt-1 text-label text-muted">{detail}</p> : null}
    </div>
  );
}

function MetricsTable({
  rows,
  headings = ["Metric", "Value"],
}: {
  rows: Array<[string, string, string?]>;
  headings?: [string, string];
}) {
  return (
    <div role="region" aria-label="Evaluation metrics table" tabIndex={0} className="overflow-x-auto border-y border-border focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal">
      <table className="w-full min-w-[28rem] border-collapse text-left text-body">
        <caption className="sr-only">{headings.join(" and ")}</caption>
        <thead className="border-b border-border bg-canvas text-label font-semibold uppercase tracking-[0.05em] text-muted">
          <tr><th scope="col" className="px-3 py-2">{headings[0]}</th><th scope="col" className="px-3 py-2">{headings[1]}</th></tr>
        </thead>
        <tbody className="divide-y divide-border">
          {rows.map(([label, value, note]) => (
            <tr key={label}>
              <th scope="row" className="px-3 py-2.5 font-medium text-ink">{label}{note ? <span className="mt-0.5 block text-label font-normal text-muted">{note}</span> : null}</th>
              <td className="px-3 py-2.5 font-mono text-label text-ink">{value}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RunHistory({
  runs,
  selected,
  onSelect,
}: {
  runs: EvaluationRunSummary[];
  selected: string;
  onSelect: (runId: string, trigger: HTMLElement) => void;
}) {
  return (
    <ol className="divide-y divide-border border-y border-border">
      {runs.map((run) => (
        <li key={run.run_id}>
          <button
            type="button"
            aria-pressed={run.run_id === selected}
            onClick={(event) => onSelect(run.run_id, event.currentTarget)}
            className={`iiq-interactive w-full px-3 py-3 text-left hover:bg-canvas focus-visible:relative focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-signal ${run.run_id === selected ? "bg-signal-subtle" : ""}`}
          >
            <span className="flex flex-wrap items-center justify-between gap-2">
              <span className="min-w-0 font-semibold text-ink">{run.system_name}</span>
              <StatusBadge tone={statusTone(run.status)}>{run.status}</StatusBadge>
            </span>
            <span className="mt-1 block break-all font-mono text-label text-muted">{run.run_id}</span>
            <span className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-label text-muted">
              <span>{formatDate(run.created_at)}</span>
              <span>{run.scenario_count} scenario(s)</span>
              <span>{run.successful_scenario_count} completed</span>
              <span>{run.failed_scenario_count} failed</span>
              <span>{run.abstention_count} abstained</span>
              <span>{formatLatency(run.mean_total_latency_ms)} mean total</span>
            </span>
          </button>
        </li>
      ))}
    </ol>
  );
}

function comparisonRows(baseline: EvaluationMetrics, corrective: EvaluationMetrics) {
  return [
    ["Scenario coverage", `${baseline.scenario_count} scenarios`, `${corrective.scenario_count} scenarios`],
    ["Answer completion", formatPercent(baseline.answer_completion_rate), formatPercent(corrective.answer_completion_rate)],
    ["Citation validity", formatPercent(baseline.citation_validity_rate), formatPercent(corrective.citation_validity_rate)],
    ["Mean total latency", formatLatency(baseline.mean_total_latency_ms), formatLatency(corrective.mean_total_latency_ms)],
    ["Failed investigations", String(baseline.failed_scenario_count), String(corrective.failed_scenario_count)],
    ["Insufficient evidence", String(baseline.abstention_count), String(corrective.abstention_count)],
  ] as Array<[string, string, string]>;
}

function ComparisonTable({ baseline, corrective }: { baseline: EvaluationMetrics; corrective: EvaluationMetrics }) {
  const rows = comparisonRows(baseline, corrective);
  return (
    <div role="region" aria-label="Baseline and corrective comparison table" tabIndex={0} className="overflow-x-auto border-y border-border focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal">
      <table className="w-full min-w-[42rem] border-collapse text-left text-body">
        <caption className="sr-only">Reported Phase 2 and Phase 4 metric values; evaluation conditions differ</caption>
        <thead className="border-b border-border bg-canvas text-label font-semibold uppercase tracking-[0.05em] text-muted"><tr><th scope="col" className="px-3 py-2">Metric</th><th scope="col" className="px-3 py-2">Phase 2 baseline</th><th scope="col" className="px-3 py-2">Phase 4 selected run</th></tr></thead>
        <tbody className="divide-y divide-border">{rows.map(([metric, phase2, phase4]) => <tr key={metric}><th scope="row" className="px-3 py-2.5 font-medium text-ink">{metric}</th><td className="px-3 py-2.5 font-mono text-label text-ink">{phase2}</td><td className="px-3 py-2.5 font-mono text-label text-ink">{phase4}</td></tr>)}</tbody>
      </table>
    </div>
  );
}

function RetrievalSection({ metrics }: { metrics: EvaluationMetrics }) {
  return (
    <section aria-labelledby="retrieval-performance-heading" className="border-t border-border pt-5">
      <h2 id="retrieval-performance-heading" className="text-section font-semibold text-ink">Retrieval performance</h2>
      <p className="mt-1 text-label text-muted">Higher ranking-quality metrics are generally better; lower latency is generally better.</p>
      <div className="mt-3">
        <MetricsTable rows={[
          ["Mean Recall@K", formatPercent(metrics.mean_recall_at_k), "Available in the Phase 2 baseline report only"],
          ["Precision@K", metrics.mean_precision_at_k === null ? "Unavailable" : formatPercent(metrics.mean_precision_at_k)],
          ["MRR", metrics.mean_reciprocal_rank === null ? "Unavailable" : metrics.mean_reciprocal_rank.toFixed(4)],
          ["nDCG@K", metrics.mean_ndcg_at_k === null ? "Unavailable" : metrics.mean_ndcg_at_k.toFixed(4)],
        ]} />
      </div>
      <p className="mt-3 max-w-reading text-label text-muted">Raw-versus-reranked Precision@K, MRR, and nDCG are not available from saved JSON reports. The Phase 3 comparison runner returns these metrics in memory, but no Phase 3 report is present in report storage. No values are substituted from documentation.</p>
    </section>
  );
}

function InvestigationQuality({ metrics }: { metrics: EvaluationMetrics }) {
  return (
    <section aria-labelledby="investigation-quality-heading" className="border-t border-border pt-5">
      <h2 id="investigation-quality-heading" className="text-section font-semibold text-ink">Investigation quality and correction activity</h2>
      <div className="mt-3"><MetricsTable rows={[
        ["Workflow completion", formatPercent(metrics.workflow_completion_rate)],
        ["Answer completion", formatPercent(metrics.answer_completion_rate), "Completed generations / attempted generations"],
        ["Citation validity", formatPercent(metrics.citation_validity_rate), "Valid cited occurrences / all extracted citation occurrences; not a faithfulness measure"],
        ["Failed investigation rate", formatPercent(metrics.failed_investigation_rate)],
        ["Insufficient-evidence outcomes", `${metrics.abstention_count} of ${metrics.scenario_count}`],
        ["Correction trigger rate", metrics.correction_trigger_rate === null ? "Not evaluated" : formatPercent(metrics.correction_trigger_rate)],
        ["Correction attempts", metrics.total_correction_attempts === null ? "Not evaluated" : String(metrics.total_correction_attempts)],
        ["Mean corrections per scenario", metrics.mean_correction_count === null ? "Not evaluated" : metrics.mean_correction_count.toFixed(2)],
      ]} /></div>
      {metrics.verified_claim_count !== null ? (
        <div className="mt-5">
          <h3 className="text-body font-semibold text-ink">Automated claim verification</h3>
          <p className="mt-1 text-label text-muted">These are deterministic evidence-verification outcomes, not human-reviewed correctness or root-cause accuracy.</p>
          <div className="mt-2"><MetricsTable rows={[
            ["Claims assessed", String(metrics.verified_claim_count)],
            ["Supported", String(metrics.supported_claim_count ?? 0)],
            ["Partially supported", String(metrics.partially_supported_claim_count ?? 0)],
            ["Unsupported", `${metrics.unsupported_claim_count ?? 0} · ${formatPercent(metrics.unsupported_claim_rate)}`],
            ["Contradicted", `${metrics.contradicted_claim_count ?? 0} · ${formatPercent(metrics.contradicted_claim_rate)}`],
          ]} /></div>
        </div>
      ) : <p className="mt-3 text-label text-muted">Claim-verification summaries are unavailable for this report.</p>}
      <p className="mt-3 text-label text-muted">Manual answer quality assessed: <strong className="text-ink">{metrics.manual_answer_quality_assessed ? "Yes" : "No"}</strong>. These reports do not establish root-cause accuracy.</p>
    </section>
  );
}

function LatencySection({ metrics, baseline }: { metrics: EvaluationMetrics; baseline: EvaluationMetrics | null }) {
  return (
    <section aria-labelledby="latency-heading" className="border-t border-border pt-5">
      <h2 id="latency-heading" className="text-section font-semibold text-ink">Latency</h2>
      <p className="mt-1 text-label text-muted">Lower is generally better. Values are reported/aggregated pipeline durations, not a controlled performance benchmark.</p>
      <div className="mt-3"><MetricsTable headings={["Stage", "Measured duration"]} rows={[
        ["Evidence retrieval", formatLatency(metrics.mean_retrieval_latency_ms)],
        ["LLM generation", formatLatency(metrics.mean_generation_latency_ms)],
        ["Total pipeline", formatLatency(metrics.mean_total_latency_ms)],
      ]} /></div>
      {baseline ? <p className="mt-2 text-label text-muted">The table above uses this selected run. The Phase 2 total is shown separately in the comparison section; Phase 2 and Phase 4 pipeline conditions differ.</p> : null}
    </section>
  );
}

function ScenarioTable({ report }: { report: EvaluationReportDetail }) {
  return (
    <section aria-labelledby="scenario-results-heading" className="border-t border-border pt-5">
      <h2 id="scenario-results-heading" className="text-section font-semibold text-ink">Scenario results</h2>
      <div role="region" aria-label="Scenario evaluation results table" tabIndex={0} className="mt-3 overflow-x-auto border-y border-border focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal">
        <table className="w-full min-w-[50rem] border-collapse text-left text-body">
          <caption className="sr-only">Scenario outcomes and available evaluation metrics</caption>
          <thead className="border-b border-border bg-canvas text-label font-semibold uppercase tracking-[0.05em] text-muted"><tr><th scope="col" className="px-3 py-2">Scenario</th><th scope="col" className="px-3 py-2">Outcome</th><th scope="col" className="px-3 py-2">Retrieval</th><th scope="col" className="px-3 py-2">Generation</th><th scope="col" className="px-3 py-2">Corrections</th><th scope="col" className="px-3 py-2">Total latency</th><th scope="col" className="px-3 py-2">Verification</th></tr></thead>
          <tbody className="divide-y divide-border">{report.scenarios.map((scenario) => <tr key={scenario.scenario_id}><th scope="row" className="px-3 py-2.5 font-mono text-label text-ink">{scenario.scenario_id}</th><td className="px-3 py-2.5"><StatusBadge tone={statusTone(scenario.status)}>{scenario.status.replaceAll("_", " ")}</StatusBadge></td><td className="px-3 py-2.5 font-mono text-label text-ink">{scenario.recall_at_k === null ? scenario.retrieved_evidence_count == null ? "Unavailable" : `${scenario.retrieved_evidence_count} selected` : `Recall ${formatPercent(scenario.recall_at_k)}`}</td><td className="px-3 py-2.5 text-label text-ink">{scenario.answer_generation_completed === null ? "Unavailable" : scenario.answer_generation_completed ? "Completed" : scenario.answer_generation_attempted ? "Attempted, incomplete" : "Not attempted"}</td><td className="px-3 py-2.5 font-mono text-label text-ink">{scenario.correction_count == null ? "—" : scenario.correction_count}</td><td className="px-3 py-2.5 font-mono text-label text-ink">{formatLatency(scenario.total_latency_ms)}</td><td className="px-3 py-2.5 text-label text-ink">{scenario.verification_status ?? "Not available"}</td></tr>)}</tbody>
        </table>
      </div>
    </section>
  );
}

export function EvaluationDashboard() {
  const [runs, setRuns] = useState<EvaluationRunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [reportOpen, dispatchDialog] = useReducer(evaluationReportDialogReducer, false);
  const reportDialogRef = useRef<HTMLDivElement>(null);
  const reportTriggerRef = useRef<HTMLElement | null>(null);
  const [selectedReport, setSelectedReport] = useState<EvaluationReportDetail | null>(null);
  const [baselineReport, setBaselineReport] = useState<EvaluationReportDetail | null>(null);
  const [listLoading, setListLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [baselineLoading, setBaselineLoading] = useState(false);
  const [listError, setListError] = useState<string | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [baselineError, setBaselineError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setListLoading(true);
    setListError(null);
    fetchEvaluationRuns(controller.signal)
      .then(({ runs: available }) => {
        if (controller.signal.aborted) return;
        setRuns(available);
        setSelectedRunId((current) => current && available.some((run) => run.run_id === current)
          ? current
          : available.find((run) => run.phase === "phase4_corrective_graph")?.run_id ?? available[0]?.run_id ?? "");
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setListError(error instanceof Error ? error.message : "Evaluation report storage is unavailable.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setListLoading(false);
      });
    return () => controller.abort();
  }, [retry]);

  useEffect(() => {
    if (!selectedRunId) {
      setSelectedReport(null);
      return;
    }
    const controller = new AbortController();
    setDetailLoading(true);
    setDetailError(null);
    fetchEvaluationReport(selectedRunId, controller.signal)
      .then((report) => { if (!controller.signal.aborted) setSelectedReport(report); })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setDetailError(error instanceof Error ? error.message : "The selected evaluation report is unavailable.");
      })
      .finally(() => { if (!controller.signal.aborted) setDetailLoading(false); });
    return () => controller.abort();
  }, [selectedRunId, retry]);

  const baselineId = runs.find((run) => run.phase === "phase2_naive_rag")?.run_id ?? "";
  useEffect(() => {
    if (!baselineId) {
      setBaselineReport(null);
      return;
    }
    const controller = new AbortController();
    setBaselineLoading(true);
    setBaselineError(null);
    fetchEvaluationReport(baselineId, controller.signal)
      .then((report) => { if (!controller.signal.aborted) setBaselineReport(report); })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setBaselineError(error instanceof Error ? error.message : "The Phase 2 baseline report is unavailable.");
      })
      .finally(() => { if (!controller.signal.aborted) setBaselineLoading(false); });
    return () => controller.abort();
  }, [baselineId, retry]);

  useEffect(() => {
    if (!reportOpen) return;
    const dialog = reportDialogRef.current;
    const appShell = document.getElementById("incidentiq-app-shell");
    if (!dialog || !appShell) return;
    const restorePage = createEvaluationScrollLock({
      rootStyle: document.documentElement.style,
      bodyStyle: document.body.style,
      appShell,
      scrollbarWidth: window.innerWidth - document.documentElement.clientWidth,
      currentBodyPaddingRight: Number.parseFloat(getComputedStyle(document.body).paddingRight) || 0,
      scrollY: window.scrollY,
      restoreScroll: (scrollY) => window.scrollTo(window.scrollX, scrollY),
    });
    dialog.querySelector<HTMLButtonElement>("[data-dialog-close]")?.focus();

    return () => {
      restorePage();
      reportTriggerRef.current?.focus();
    };
  }, [reportOpen]);

  const selectedRun = runs.find((run) => run.run_id === selectedRunId) ?? null;
  const resolvedReports = resolveEvaluationDashboardReports(
    selectedRunId,
    selectedReport,
    baselineId,
    baselineReport,
  );
  const currentReport = resolvedReports.selected;
  const currentBaseline = resolvedReports.baseline;
  const comparison = resolvedReports.comparison;
  const summaryText = useMemo(() => {
    if (!currentReport) return null;
    const metrics = currentReport.metrics;
    return `${metrics.scenario_count} scenarios · ${metrics.successful_scenario_count} completed · ${metrics.failed_scenario_count} failed · ${metrics.abstention_count} abstained`;
  }, [currentReport]);

  function openSelectedReport(runId: string, trigger: HTMLElement) {
    reportTriggerRef.current = trigger;
    setSelectedRunId(runId);
    dispatchDialog({ type: "open" });
  }

  function closeSelectedReport() {
    dispatchDialog({ type: "close" });
  }

  function onReportDialogKeyDown(event: KeyboardEvent<HTMLDialogElement>) {
    const focusable = Array.from(
      event.currentTarget.querySelectorAll<HTMLElement>(
        'button:not([disabled]), a[href], select:not([disabled]), input:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
      ),
    );
    handleEvaluationDialogKey(
      event,
      focusable,
      document.activeElement instanceof HTMLElement ? document.activeElement : null,
      closeSelectedReport,
    );
  }

  return (
    <main className="mx-auto w-full max-w-content min-w-0 pb-12">
      <header className="border-b border-border pb-5">
        <p className="text-label font-semibold uppercase tracking-[0.1em] text-signal-hover">Evaluation records</p>
        <h1 className="mt-1 text-page font-semibold tracking-tight text-ink">Evaluation Dashboard</h1>
        <p className="mt-2 max-w-reading text-body text-muted">Inspect persisted baseline and corrective-workflow evaluation runs. Results are automated measurements, not root-cause accuracy judgments.</p>
      </header>

      {listLoading ? <div aria-busy="true" className="mt-5 space-y-3"><LoadingIndicator label="Loading stored evaluation runs" /><Skeleton /><Skeleton /><Skeleton shape="block" /></div> : null}
      {listError ? <div className="mt-5"><ErrorState title="Evaluation reports unavailable" description={listError} action={<Button onClick={() => setRetry((value) => value + 1)}>Retry report discovery</Button>} /></div> : null}
      {!listLoading && !listError && runs.length === 0 ? <div className="mt-7"><EmptyState title="No evaluation reports found" description="No supported Phase 2 baseline or Phase 4 workflow JSON reports are available in the configured reports directory." /></div> : null}

      {runs.length > 0 ? (
        <>
          <section aria-labelledby="evaluation-runs-heading" className="mt-6">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
              <div><h2 id="evaluation-runs-heading" className="text-section font-semibold text-ink">Available evaluation runs</h2><p className="mt-1 text-label text-muted">{runs.length} stored report(s); latest recorded run selected by default</p></div>
              <SelectInput id="evaluation-run-select" label="Selected evaluation run" value={selectedRunId} onChange={(event) => openSelectedReport(event.target.value, event.currentTarget)} className="sm:min-w-[22rem]">{runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.system_name} · {formatDate(run.created_at)}</option>)}</SelectInput>
            </div>
            <div className="mt-3"><RunHistory runs={runs} selected={selectedRunId} onSelect={openSelectedReport} /></div>
          </section>

          {reportOpen && typeof document !== "undefined" ? createPortal(
          <div className="evaluation-report-overlay fixed inset-0 z-[100] flex items-center justify-center p-2 sm:p-6">
            <div
              className="evaluation-report-backdrop absolute inset-0"
              aria-hidden="true"
              onClick={closeSelectedReport}
            />
            <section
            ref={reportDialogRef}
            role="dialog"
            aria-labelledby="evaluation-report-dialog-title"
            aria-modal="true"
            tabIndex={-1}
            onKeyDown={onReportDialogKeyDown}
            className="evaluation-report-dialog relative z-10 flex h-[94dvh] max-h-[96vh] w-full max-w-6xl flex-col overflow-hidden rounded-xl border border-border bg-surface p-0 text-ink shadow-xl sm:h-[88vh] sm:max-h-[90vh]"
          >
            <header className="evaluation-report-header sticky top-0 z-10 flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-border bg-surface px-4 py-3 sm:px-6">
              <div className="min-w-0">
                <h2 id="evaluation-report-dialog-title" className="text-section font-semibold text-ink">Evaluation report</h2>
                <p className="mt-1 break-all font-mono text-label text-muted">{currentReport?.run.run_id ?? selectedRunId}</p>
                <p className="mt-1 text-label text-muted">{formatDate(currentReport?.run.created_at ?? selectedRun?.created_at ?? null)}</p>
              </div>
              <div className="evaluation-report-actions flex flex-wrap items-center gap-2">
                <StatusBadge tone={statusTone(currentReport?.run.status ?? selectedRun?.status ?? "unavailable")}>
                  {currentReport?.run.status ?? selectedRun?.status ?? (detailLoading ? "loading" : "unavailable")}
                </StatusBadge>
                <Button variant="secondary" disabled={!currentReport} onClick={() => triggerEvaluationPrint(() => window.print())}>Export PDF</Button>
                <Button variant="subtle" data-dialog-close onClick={closeSelectedReport}>Close report</Button>
              </div>
            </header>

            <div className="evaluation-report-scroll min-h-0 flex-1 overflow-y-auto px-4 py-5 sm:px-6">
              <div className="evaluation-report-print">
                {detailLoading && !currentReport ? <div aria-busy="true" className="space-y-3"><LoadingIndicator label="Loading selected evaluation report" /><Skeleton shape="block" /><Skeleton shape="block" /></div> : null}
                {detailError && !currentReport ? <ErrorState title="Selected report unavailable" description={detailError} action={<Button onClick={() => setRetry((value) => value + 1)}>Retry selected report</Button>} /> : null}

                {!detailLoading && !detailError && !currentReport ? <EmptyState title="Report unavailable" description="No report details are available for this selection." /> : null}
                {currentReport ? (
                  <>
              <section aria-labelledby="selected-report-heading" aria-busy={detailLoading} className="mt-7 border-t-2 border-ink pt-5">
                <div className="flex flex-wrap items-start justify-between gap-4">
                  <div className="min-w-0"><p className="text-label font-semibold uppercase tracking-[0.08em] text-signal-hover">{currentReport.run.system_name}</p><h2 id="selected-report-heading" className="mt-1 text-section font-semibold text-ink">Run overview</h2><p className="mt-1 break-all font-mono text-label text-muted">{currentReport.run.run_id}</p><p className="mt-1 text-label text-muted">{formatDate(currentReport.run.created_at)}{currentReport.run.manifest_version ? ` · Manifest ${currentReport.run.manifest_version}` : ""}</p></div>
                  <StatusBadge tone={statusTone(currentReport.run.status)}>{currentReport.run.status}</StatusBadge>
                </div>
                <dl className="mt-4 grid gap-x-5 sm:grid-cols-2 md:grid-cols-4">
                  <MetricValue label="Scenarios" value={String(currentReport.metrics.scenario_count)} detail={summaryText ?? undefined} />
                  <MetricValue label="Completed" value={String(currentReport.metrics.successful_scenario_count)} />
                  <MetricValue label="Failed" value={String(currentReport.metrics.failed_scenario_count)} />
                  <MetricValue label="Mean total latency" value={formatLatency(currentReport.metrics.mean_total_latency_ms)} />
                </dl>
                {currentReport.metrics.abstention_count ? <p className="mt-3 text-label text-caution">Insufficient-evidence outcomes: {currentReport.metrics.abstention_count}. These are distinct from failed runs.</p> : null}
                {detailLoading ? <p role="status" className="mt-2 text-label text-muted">Refreshing report data…</p> : null}
              </section>

              <section aria-labelledby="baseline-comparison-heading" className="mt-7 border-t border-border pt-5">
                <h2 id="baseline-comparison-heading" className="text-section font-semibold text-ink">Baseline and corrective workflow</h2>
                {!baselineId ? <EmptyState className="mt-3" title="Phase 2 baseline unavailable" description="No saved Naive RAG baseline report was found." /> : baselineLoading && !currentBaseline ? <div className="mt-3"><LoadingIndicator label="Loading Phase 2 baseline for comparison" /></div> : baselineError && !currentBaseline ? <p className="mt-3 text-label text-failure">{baselineError}</p> : null}
                {comparison ? (
                  <>
                    <p className="mt-2 max-w-reading text-label text-muted">Reported values are shown side by side without deltas. The Phase 2 baseline uses query-only inputs; Phase 4 supplies structured incident context and runs correction workflows, so these conditions are not directly comparable as a controlled experiment.</p>
                    <div className="mt-3"><ComparisonTable baseline={comparison.baseline.metrics} corrective={comparison.corrective.metrics} /></div>
                  </>
                ) : selectedRun?.phase !== "phase4_corrective_graph" && currentBaseline ? <p className="mt-3 text-label text-muted">Select a Phase 4 run above to view its side-by-side reported values with the Phase 2 baseline.</p> : null}
              </section>

              <div className="mt-7 grid gap-7 lg:grid-cols-2">
                <RetrievalSection metrics={currentReport.metrics} />
                <InvestigationQuality metrics={currentReport.metrics} />
              </div>
              <LatencySection metrics={currentReport.metrics} baseline={currentBaseline?.metrics ?? null} />
              <ScenarioTable report={currentReport} />
                  </>
                ) : null}
              </div>
            </div>
            </section>
          </div>, document.body) : null}
        </>
      ) : null}
    </main>
  );
}
