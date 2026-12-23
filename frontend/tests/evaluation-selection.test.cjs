const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const ts = require("typescript");

const sourcePath = path.resolve(__dirname, "..", "lib/evaluation-dashboard-selection.ts");
const source = fs.readFileSync(sourcePath, "utf8");
const compiled = ts.transpile(source, {
  module: ts.ModuleKind.CommonJS,
  target: ts.ScriptTarget.ES2022,
});
const moduleState = { exports: {} };
new Function("require", "module", "exports", compiled)(require, moduleState, moduleState.exports);
const { resolveEvaluationDashboardReports } = moduleState.exports;

function report(runId, phase, scenarioCount, latency, recall) {
  return {
    run: { run_id: runId, phase },
    metrics: {
      scenario_count: scenarioCount,
      mean_total_latency_ms: latency,
      mean_recall_at_k: recall,
    },
    scenarios: Array.from({ length: scenarioCount }, (_, index) => ({
      scenario_id: `INC-${String(index + 1).padStart(3, "0")}`,
    })),
  };
}

const baseline = report("naive_rag_baseline", "phase2_naive_rag", 6, 2000, 0.5);
const corrective = report(
  "phase4_graph_evaluation_latest",
  "phase4_corrective_graph",
  6,
  8700,
  null,
);

test("switching selection rejects stale baseline data until selected Phase 4 detail arrives", () => {
  const loadingSelection = resolveEvaluationDashboardReports(
    corrective.run.run_id,
    baseline,
    baseline.run.run_id,
    baseline,
  );

  assert.equal(loadingSelection.selected, null);
  assert.equal(loadingSelection.comparison, null);

  const loadedSelection = resolveEvaluationDashboardReports(
    corrective.run.run_id,
    corrective,
    baseline.run.run_id,
    baseline,
  );

  assert.equal(loadedSelection.selected.run.run_id, corrective.run.run_id);
  assert.equal(loadedSelection.selected.metrics.scenario_count, 6);
  assert.equal(loadedSelection.selected.metrics.mean_total_latency_ms, 8700);
  assert.equal(loadedSelection.selected.metrics.mean_recall_at_k, null);
  assert.equal(loadedSelection.selected.scenarios.length, 6);
  assert.equal(loadedSelection.comparison.baseline.run.run_id, "naive_rag_baseline");
  assert.equal(loadedSelection.comparison.baseline.metrics.mean_total_latency_ms, 2000);
  assert.equal(loadedSelection.comparison.corrective.run.run_id, corrective.run.run_id);
});

test("switching back to Phase 2 uses its report and never treats it as a Phase 4 comparison", () => {
  const stalePhase4 = resolveEvaluationDashboardReports(
    baseline.run.run_id,
    corrective,
    baseline.run.run_id,
    baseline,
  );
  assert.equal(stalePhase4.selected, null);
  assert.equal(stalePhase4.comparison, null);

  const loadedPhase2 = resolveEvaluationDashboardReports(
    baseline.run.run_id,
    baseline,
    baseline.run.run_id,
    baseline,
  );
  assert.equal(loadedPhase2.selected.run.run_id, "naive_rag_baseline");
  assert.equal(loadedPhase2.selected.metrics.mean_recall_at_k, 0.5);
  assert.equal(loadedPhase2.selected.metrics.mean_total_latency_ms, 2000);
  assert.equal(loadedPhase2.comparison, null);
});
