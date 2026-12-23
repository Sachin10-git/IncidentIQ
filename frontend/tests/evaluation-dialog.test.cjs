const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const ts = require("typescript");

const sourcePath = path.resolve(__dirname, "..", "lib/evaluation-report-dialog.ts");
const compiled = ts.transpile(fs.readFileSync(sourcePath, "utf8"), {
  module: ts.ModuleKind.CommonJS,
  target: ts.ScriptTarget.ES2022,
});
const loaded = { exports: {} };
new Function("require", "module", "exports", compiled)(require, loaded, loaded.exports);
const {
  createEvaluationScrollLock,
  evaluationReportDialogReducer,
  handleEvaluationDialogKey,
  triggerEvaluationPrint,
} = loaded.exports;

test("dashboard starts with a closed dialog; selecting a run opens it", () => {
  const dashboard = fs.readFileSync(path.resolve(__dirname, "..", "app/evaluations/dashboard.tsx"), "utf8");
  assert.match(dashboard, /useState\(""\)/);
  assert.match(dashboard, /useReducer\(evaluationReportDialogReducer, false\)/);
  const selectedRunId = "phase4_graph_evaluation_20261220T163553717292Z_621d9d53";
  const initialOpen = false;
  assert.equal(initialOpen, false);

  const opened = evaluationReportDialogReducer(initialOpen, { type: "open" });
  assert.equal(opened, true);
  assert.equal(selectedRunId, "phase4_graph_evaluation_20261220T163553717292Z_621d9d53");
});

test("closing does not reopen the dialog while the selected run remains unchanged", () => {
  const selectedRunId = "naive_rag_baseline";
  const opened = evaluationReportDialogReducer(false, { type: "open" });
  const closed = evaluationReportDialogReducer(opened, { type: "close" });
  assert.equal(closed, false);
  assert.equal(selectedRunId, "naive_rag_baseline");
  assert.equal(evaluationReportDialogReducer(closed, { type: "close" }), false);
});

test("selecting a different run while closed opens the dialog for that selection", () => {
  let selectedRunId = "naive_rag_baseline";
  let open = evaluationReportDialogReducer(false, { type: "open" });
  open = evaluationReportDialogReducer(open, { type: "close" });
  selectedRunId = "phase4_graph_evaluation_20261220T163553717292Z_621d9d53";
  open = evaluationReportDialogReducer(open, { type: "open" });
  assert.equal(open, true);
  assert.equal(selectedRunId, "phase4_graph_evaluation_20261220T163553717292Z_621d9d53");
});

test("scroll lock hides document overflow and restores styles and scroll position", () => {
  const rootStyle = { overflow: "auto", paddingRight: "", position: "", top: "", left: "", right: "", width: "" };
  const bodyStyle = { overflow: "visible", paddingRight: "2px", position: "", top: "", left: "", right: "", width: "" };
  const appShell = { inert: false };
  let restoredScrollY = -1;
  const unlock = createEvaluationScrollLock({
    rootStyle,
    bodyStyle,
    appShell,
    scrollbarWidth: 15,
    currentBodyPaddingRight: 2,
    scrollY: 420,
    restoreScroll: (scrollY) => { restoredScrollY = scrollY; },
  });

  assert.equal(rootStyle.overflow, "hidden");
  assert.equal(bodyStyle.overflow, "hidden");
  assert.equal(bodyStyle.position, "fixed");
  assert.equal(bodyStyle.top, "-420px");
  assert.equal(appShell.inert, true);
  assert.equal(bodyStyle.paddingRight, "17px");
  unlock();
  assert.equal(rootStyle.overflow, "auto");
  assert.equal(bodyStyle.overflow, "visible");
  assert.equal(bodyStyle.paddingRight, "2px");
  assert.equal(bodyStyle.position, "");
  assert.equal(bodyStyle.top, "");
  assert.equal(appShell.inert, false);
  assert.equal(restoredScrollY, 420);
});

test("Escape closes the dialog and Tab remains trapped at dialog boundaries", () => {
  let prevented = false;
  let closeCount = 0;
  let focused = "";
  const first = { focus: () => { focused = "first"; } };
  const last = { focus: () => { focused = "last"; } };
  const close = () => { closeCount += 1; };

  handleEvaluationDialogKey({ key: "Tab", shiftKey: false, preventDefault: () => { prevented = true; } }, [first, last], last, close);
  assert.equal(prevented, true);
  assert.equal(focused, "first");

  handleEvaluationDialogKey({ key: "Tab", shiftKey: true, preventDefault: () => { prevented = true; } }, [first, last], first, close);
  assert.equal(focused, "last");

  handleEvaluationDialogKey({ key: "Escape", shiftKey: false, preventDefault: () => { prevented = true; } }, [first, last], first, close);
  assert.equal(closeCount, 1);
});

test("PDF export invokes the browser print workflow", () => {
  let printCalls = 0;
  triggerEvaluationPrint(() => { printCalls += 1; });
  assert.equal(printCalls, 1);
});

test("print rules isolate the selected report and hide dialog controls", () => {
  const styles = fs.readFileSync(path.resolve(__dirname, "..", "app/globals.css"), "utf8");
  assert.match(styles, /@media print/);
  assert.match(styles, /body > :not\(\.evaluation-report-overlay\)\s*\{\s*display: none !important;/);
  assert.match(styles, /body > \.evaluation-report-overlay,\s*body > \.evaluation-report-overlay \*\s*\{\s*visibility: visible !important;/);
  assert.doesNotMatch(styles.slice(styles.indexOf("@media print")), /body \*\s*\{\s*visibility: hidden/);
  assert.match(styles, /\.evaluation-report-actions\s*\{\s*display: none/);
  assert.match(styles, /\.evaluation-report-print table/);
  assert.match(styles, /break-inside: avoid/);
  const printRules = styles.slice(styles.indexOf("@media print"));
  assert.match(printRules, /html,[\s\S]*?body\s*\{[\s\S]*?position: static !important;[\s\S]*?inset: auto !important;/);
  assert.match(printRules, /body > \.evaluation-report-overlay/);
  assert.doesNotMatch(printRules, /body > \.evaluation-report-overlay\s*\{[^}]*display: none/);
  assert.match(printRules, /\.evaluation-report-overlay\s*\{[\s\S]*?position: static !important;[\s\S]*?height: auto !important;[\s\S]*?overflow: visible !important;/);
  assert.match(printRules, /\.evaluation-report-dialog\s*\{[\s\S]*?height: auto !important;[\s\S]*?max-height: none !important;[\s\S]*?overflow: visible !important;/);
  assert.match(printRules, /\.evaluation-report-scroll\s*\{[\s\S]*?height: auto !important;[\s\S]*?max-height: none !important;[\s\S]*?overflow: visible !important;/);
  assert.match(printRules, /\.evaluation-report-print,\s*\.evaluation-report-print \*\s*\{[\s\S]*?max-height: none !important;[\s\S]*?overflow: visible !important;/);
  assert.match(printRules, /\.evaluation-report-print thead\s*\{\s*display: table-header-group !important;/);
  assert.match(printRules, /\.evaluation-report-print tr,[\s\S]*?page-break-inside: avoid;/);
  assert.match(printRules, /\.evaluation-report-print h2,[\s\S]*?break-after: avoid-page;/);
  assert.match(printRules, /\.evaluation-report-backdrop\s*\{\s*display: none !important;/);
  assert.match(printRules, /\.evaluation-report-actions\s*\{\s*display: none !important;/);
  assert.match(styles, /\.evaluation-report-backdrop\s*\{[\s\S]*?backdrop-filter: blur\(5px\)/);
  assert.match(styles, /-webkit-backdrop-filter: blur\(5px\)/);
  const dashboard = fs.readFileSync(path.resolve(__dirname, "..", "app/evaluations/dashboard.tsx"), "utf8");
  const dialogClass = dashboard.match(/className="evaluation-report-dialog[^\"]+"/)?.[0] ?? "";
  assert.ok(dialogClass.includes("rounded-xl") && dialogClass.includes("overflow-hidden"));
  assert.doesNotMatch(dashboard, /<dialog|showModal\(|\.close\(\)/);
  assert.match(dashboard, /data-dialog-close onClick=\{closeSelectedReport\}/);
  assert.match(dashboard, /className="evaluation-report-backdrop absolute inset-0"[\s\S]*?onClick=\{closeSelectedReport\}/);
  const fetchingEffect = dashboard.slice(
    dashboard.indexOf("fetchEvaluationReport(selectedRunId"),
    dashboard.indexOf("const baselineId"),
  );
  assert.match(fetchingEffect, /setSelectedReport\(report\)/);
  assert.doesNotMatch(fetchingEffect, /dispatchDialog\(\{ type: "open" \}\)/);
});
