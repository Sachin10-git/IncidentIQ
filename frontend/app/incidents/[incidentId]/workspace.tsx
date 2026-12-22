"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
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
  fetchIncidentWorkspace,
  WorkspaceApiError,
  type IncidentWorkspaceResponse,
  type WorkspaceEvidence,
  type WorkspaceGrade,
  type WorkspaceRun,
} from "@/lib/api/workspace";

const statusLabels: Record<string, string> = {
  submitted: "Submitted",
  investigating: "Investigating",
  in_progress: "In progress",
  completed: "Completed",
  insufficient_evidence: "Insufficient evidence",
  failed: "Failed",
};

function statusTone(status: string): StatusTone {
  if (status === "completed") return "success";
  if (status === "insufficient_evidence") return "caution";
  if (status === "failed") return "failure";
  if (status === "investigating" || status === "in_progress") return "active";
  return "neutral";
}

function formatDate(value: string | null) {
  if (!value) return "Not recorded";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Not recorded"
    : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function formatDuration(milliseconds: number | null) {
  if (milliseconds === null || !Number.isFinite(milliseconds)) return "Not recorded";
  if (milliseconds < 1000) return `${Math.round(milliseconds)} ms`;
  if (milliseconds < 60_000) return `${(milliseconds / 1000).toFixed(1)} s`;
  return `${(milliseconds / 60_000).toFixed(1)} min`;
}

function LabeledValue({ label, value }: { label: string; value: string | null }) {
  return (
    <div className="min-w-0">
      <dt className="text-label font-semibold uppercase tracking-[0.06em] text-muted">{label}</dt>
      <dd className="mt-1 break-words text-body text-ink">{value || "Not recorded"}</dd>
    </div>
  );
}

function Status({ value }: { value: string }) {
  return <StatusBadge tone={statusTone(value)}>{statusLabels[value] ?? value.replaceAll("_", " ")}</StatusBadge>;
}

function EvidenceSources({
  ids,
  evidenceById,
}: {
  ids: string[];
  evidenceById: Map<string, WorkspaceEvidence>;
}) {
  if (!ids.length) return <span className="text-muted">No evidence references recorded.</span>;
  return (
    <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-label">
      {ids.map((id) => {
        const item = evidenceById.get(id);
        return (
          <li key={id}>
            {item?.source_url ? (
              <a
                href={item.source_url}
                target="_blank"
                rel="noreferrer"
                className="font-mono font-medium text-signal-hover underline underline-offset-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal"
              >
                {id} · {item.source_name ?? item.document_id ?? "source"}
              </a>
            ) : (
              <span className="font-mono text-ink">{id}</span>
            )}
          </li>
        );
      })}
    </ul>
  );
}

function EvidenceItem({ item, grade }: { item: WorkspaceEvidence; grade?: WorkspaceGrade }) {
  return (
    <article className="border-b border-border py-4 last:border-b-0">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="break-words text-body font-semibold text-ink">
            {item.source_name || item.document_id || item.chunk_id || item.point_id}
          </h3>
          <p className="mt-1 text-label text-muted">
            {item.source_type || "Source type not recorded"}
            {item.document_type ? ` · ${item.document_type}` : ""}
          </p>
        </div>
        {grade ? <Status value={grade.overall_classification} /> : null}
      </div>
      <dl className="mt-3 grid gap-x-5 gap-y-3 sm:grid-cols-2 lg:grid-cols-4">
        <LabeledValue label="Evidence reference" value={item.evidence_id} />
        <LabeledValue label="Document ID" value={item.document_id} />
        <LabeledValue label="Chunk ID" value={item.chunk_id} />
        <LabeledValue label="Service / component" value={[item.service, item.component].filter(Boolean).join(" / ") || null} />
        <LabeledValue label="Qdrant rank / score" value={`#${item.qdrant_rank} · ${item.qdrant_score.toFixed(4)}`} />
        <LabeledValue label="Reranked position / score" value={item.reranked_position == null ? null : `#${item.reranked_position} · ${item.reranker_score?.toFixed(4) ?? "score unavailable"}`} />
        <LabeledValue label="Environment / version" value={[item.environment, item.version].filter(Boolean).join(" / ") || null} />
        <LabeledValue label="Scenario" value={item.scenario_id} />
      </dl>
      {item.source_url ? (
        <p className="mt-3 break-all text-label">
          <a href={item.source_url} target="_blank" rel="noreferrer" className="text-signal-hover underline underline-offset-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal">
            Open original source
          </a>
        </p>
      ) : null}
      {grade ? (
        <div className="mt-3 grid gap-2 border-l-2 border-border pl-3 text-label text-muted sm:grid-cols-2">
          <p><strong className="text-ink">Relevance:</strong> {grade.relevance.classification}{grade.relevance.score == null ? "" : ` (${grade.relevance.score.toFixed(2)})`} — {grade.relevance.reason}</p>
          <p><strong className="text-ink">Freshness:</strong> {grade.freshness.classification} — {grade.freshness.reason}</p>
          <p><strong className="text-ink">Service/component:</strong> {grade.service_component_match.classification} — {grade.service_component_match.reason}</p>
          <p><strong className="text-ink">Quality:</strong> {grade.quality.classification} — {grade.quality.reason}</p>
        </div>
      ) : null}
      <details className="mt-3 rounded-sm border border-border bg-canvas px-3 py-2">
        <summary className="cursor-pointer text-label font-semibold text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal">
          Evidence text
        </summary>
        <p className="mt-2 whitespace-pre-wrap break-words font-mono text-label leading-relaxed text-ink">{item.text}</p>
      </details>
    </article>
  );
}

function RunWorkspace({ run }: { run: WorkspaceRun }) {
  const gradeById = useMemo(() => {
    const map = new Map<string, WorkspaceGrade>();
    for (const attempt of run.grading_history) {
      for (const grade of attempt.grades) map.set(grade.evidence_id, grade);
    }
    return map;
  }, [run.grading_history]);
  const evidenceById = useMemo(() => {
    const map = new Map<string, WorkspaceEvidence>();
    for (const item of run.retrieved_evidence) {
      if (item.evidence_id) map.set(item.evidence_id, item);
      if (item.chunk_id) map.set(item.chunk_id, item);
      if (item.document_id) map.set(item.document_id, item);
    }
    return map;
  }, [run.retrieved_evidence]);

  const stages = [
    ...(run.retrieval_history.length ? [{ label: "Evidence retrieval", detail: `${run.retrieval_history.length} persisted attempt(s)` }] : []),
    ...(run.retrieved_evidence.some((item) => item.reranked_position != null) ? [{ label: "Evidence reranking", detail: "Reranked positions are present in selected evidence." }] : []),
    ...(run.grading_history.length ? [{ label: "Evidence grading", detail: `${run.grading_history.length} persisted grading cycle(s)` }] : []),
    ...(run.correction_count > 0 ? [{ label: "Query correction", detail: `${run.correction_count} correction(s); queries are shown below from retrieval history.` }] : []),
    ...(run.retrieval_history.some((attempt) => attempt.used_fallback) ? [{ label: "Fallback retrieval", detail: "At least one persisted retrieval attempt is marked as fallback." }] : []),
    ...(run.correlation ? [{ label: "Evidence correlation", detail: `${run.correlation.correlations.length} recorded relationship(s).` }] : []),
    ...(run.report ? [{ label: "Investigation generation", detail: "A persisted structured report is available." }] : []),
    ...(run.verification ? [{ label: "Claim verification", detail: `${run.verification.summary.total_claims} persisted claim assessment(s).` }] : []),
  ];

  return (
    <div className="grid min-w-0 gap-8">
      <section aria-labelledby="run-timeline-heading" className="border-y border-border py-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 id="run-timeline-heading" className="text-section font-semibold text-ink">Investigation timeline</h2>
          <Status value={run.execution_status} />
        </div>
        {run.execution_status === "in_progress" ? (
          <p className="mt-3 border-l-2 border-signal bg-signal-subtle px-3 py-2 text-body text-ink" role="status">
            This run is persisted as in progress. The workspace does not subscribe to live events or start another run. Refresh to check the latest persisted status.
          </p>
        ) : null}
        <ol className="mt-4 grid gap-3 sm:grid-cols-3">
          <li className="border-l-2 border-signal pl-3"><span className="text-label text-muted">Run started</span><p className="mt-1 font-mono text-label text-ink">{formatDate(run.started_at)}</p></li>
          <li className={`border-l-2 ${run.completed_at ? "border-success" : "border-border-strong"} pl-3`}><span className="text-label text-muted">Run finished</span><p className="mt-1 font-mono text-label text-ink">{formatDate(run.completed_at)}</p></li>
          <li className="border-l-2 border-border-strong pl-3"><span className="text-label text-muted">Total duration</span><p className="mt-1 font-mono text-label text-ink">{formatDuration(run.duration_ms)}</p></li>
        </ol>
        {stages.length ? (
          <div className="mt-5">
            <h3 className="text-label font-semibold uppercase tracking-[0.06em] text-muted">Stages evidenced by persisted outputs</h3>
            <ul className="mt-2 flex flex-wrap gap-2">
              {stages.map((stage) => <li key={stage.label} title={stage.detail}><StatusBadge tone="neutral">{stage.label}</StatusBadge></li>)}
            </ul>
            <p className="mt-2 text-label text-muted">Per-stage timestamps are not stored. These labels indicate persisted artifacts, not event timestamps.</p>
          </div>
        ) : <p className="mt-4 text-label text-muted">No stage-level artifacts are available for this run.</p>}
        {run.failure ? <p className="mt-4 text-label text-failure">Safe failure summary: {run.failure.failed_stage ?? "stage unavailable"} · {run.failure.error_category ?? "category unavailable"}. {run.failure.message}</p> : null}
      </section>

      <section aria-labelledby="retrieval-history-heading">
        <h2 id="retrieval-history-heading" className="text-section font-semibold text-ink">Retrieval and correction history</h2>
        {run.original_incident_query ? <p className="mt-2 max-w-reading whitespace-pre-wrap text-body text-muted"><strong className="text-ink">Original query:</strong> {run.original_incident_query}</p> : null}
        <p className="mt-2 text-label text-muted">Correction count: <span className="font-mono text-ink">{run.correction_count}</span></p>
        {run.retrieval_history.length ? (
          <div className="mt-3 divide-y divide-border border-y border-border">
            {run.retrieval_history.map((attempt) => (
              <details key={attempt.attempt} className="py-3">
                <summary className="cursor-pointer text-body font-semibold text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal">
                  Retrieval attempt {attempt.attempt} · {attempt.used_fallback ? "Fallback" : attempt.attempt === 1 ? "Initial" : "Corrected query"} · {attempt.status} · {attempt.evidence.length} candidates
                </summary>
                <p className="mt-3 whitespace-pre-wrap text-body text-muted">{attempt.query}</p>
                {attempt.evidence.length ? <ul className="mt-3 divide-y divide-border">{attempt.evidence.map((item) => <li key={`${attempt.attempt}-${item.point_id}`}><EvidenceItem item={item} /></li>)}</ul> : <p className="mt-3 text-label text-muted">No candidate evidence was persisted for this attempt.</p>}
              </details>
            ))}
          </div>
        ) : <p className="mt-3 text-label text-muted">No retrieval attempt history was persisted.</p>}
        {run.grading_history.length ? (
          <div className="mt-5">
            <h3 className="text-body font-semibold text-ink">Grading cycles</h3>
            <ol className="mt-2 grid gap-2">{run.grading_history.map((attempt) => <li key={attempt.attempt} className="border-l-2 border-border-strong pl-3"><div className="flex flex-wrap items-center gap-2"><span className="text-label font-semibold text-ink">Cycle {attempt.attempt}</span><span className="text-label text-muted">{attempt.status}</span>{attempt.overall_classification ? <Status value={attempt.overall_classification} /> : null}</div>{attempt.grades.map((grade) => <p key={grade.evidence_id} className="mt-1 text-label text-muted"><span className="font-mono text-ink">{grade.evidence_id}</span>: {grade.overall_classification} — {grade.reasons.join(" ")}</p>)}</li>)}</ol>
          </div>
        ) : null}
      </section>

      {run.retrieved_evidence.length ? (
        <section aria-labelledby="retrieved-evidence-heading">
          <h2 id="retrieved-evidence-heading" className="text-section font-semibold text-ink">Selected evidence</h2>
          <ul className="mt-2 divide-y divide-border border-y border-border">{run.retrieved_evidence.map((item) => <li key={item.point_id}><EvidenceItem item={item} grade={gradeById.get(item.chunk_id ?? "")} /></li>)}</ul>
        </section>
      ) : <EmptyState title="No selected evidence" description="This run has no persisted selected evidence. Retrieval attempts, if any, are shown above." />}

      {run.correlation ? (
        <section aria-labelledby="correlation-heading">
          <h2 id="correlation-heading" className="text-section font-semibold text-ink">Evidence correlation</h2>
          <p className="mt-1 text-label text-muted">Correlations are contextual associations; they do not establish causality.</p>
          {run.correlation.correlations.length ? <ul className="mt-3 grid gap-2">{run.correlation.correlations.map((item, index) => <li key={`${item.kind}-${index}`} className="border-l-2 border-signal pl-3"><p className="text-body font-medium text-ink">{item.kind.replaceAll("_", " ")}: {item.value}</p><p className="mt-1 text-label text-muted">{item.explanation}</p><EvidenceSources ids={item.evidence_ids} evidenceById={evidenceById} /></li>)}</ul> : <p className="mt-3 text-label text-muted">No explicit evidence relationships were recorded.</p>}
          <dl className="mt-4 grid gap-3 sm:grid-cols-3">
            <div><dt className="text-label font-semibold text-success">Supporting evidence</dt><dd><EvidenceSources ids={run.correlation.supporting_evidence_ids} evidenceById={evidenceById} /></dd></div>
            <div><dt className="text-label font-semibold text-caution">Conflicting evidence</dt><dd><EvidenceSources ids={run.correlation.conflicting_evidence_ids} evidenceById={evidenceById} /></dd></div>
            <div><dt className="text-label font-semibold text-caution">Potentially outdated evidence</dt><dd><EvidenceSources ids={run.correlation.outdated_evidence_ids} evidenceById={evidenceById} /></dd></div>
          </dl>
          {run.correlation.investigation_gaps.length ? <ul className="mt-3 list-disc space-y-1 pl-5 text-label text-muted">{run.correlation.investigation_gaps.map((gap, index) => <li key={`${index}-${gap}`}>{gap}</li>)}</ul> : null}
        </section>
      ) : null}

      {run.report ? (
        <section aria-labelledby="findings-heading" className="border-t-2 border-ink pt-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div><p className="text-label font-semibold uppercase tracking-[0.08em] text-signal-hover">Persisted report</p><h2 id="findings-heading" className="mt-1 text-section font-semibold text-ink">Investigation findings</h2></div>
            <Status value={run.report.status} />
          </div>
          <p className="mt-4 max-w-reading whitespace-pre-wrap text-body leading-relaxed text-ink">{run.report.incident_summary}</p>
          {run.report.observed_facts.length ? <div className="mt-5"><h3 className="text-body font-semibold text-ink">Observed facts</h3><ul className="mt-2 grid gap-3">{run.report.observed_facts.map((fact, index) => <li key={`${index}-${fact.statement}`} className="border-l-2 border-success pl-3"><p className="text-body text-ink">{fact.statement}</p><EvidenceSources ids={fact.evidence_ids} evidenceById={evidenceById} /></li>)}</ul></div> : null}
          {run.report.root_cause_hypotheses.length ? <div className="mt-6"><h3 className="text-body font-semibold text-ink">Root-cause hypotheses <span className="ml-1 font-normal text-muted">(unconfirmed)</span></h3><ol className="mt-2 grid gap-3">{run.report.root_cause_hypotheses.map((hypothesis) => <li key={hypothesis.rank} className="border-l-2 border-caution pl-3"><div className="flex flex-wrap items-center gap-2"><span className="font-mono text-label text-muted">#{hypothesis.rank}</span><StatusBadge tone="caution">Hypothesis · unconfirmed</StatusBadge></div><p className="mt-2 text-body font-medium text-ink">{hypothesis.hypothesis}</p><p className="mt-1 text-label text-muted">Uncertainty: {hypothesis.uncertainty}</p><p className="mt-2 text-label font-semibold text-muted">Supporting evidence</p><EvidenceSources ids={hypothesis.supporting_evidence_ids} evidenceById={evidenceById} />{hypothesis.conflicting_evidence_ids.length ? <><p className="mt-2 text-label font-semibold text-caution">Conflicting evidence</p><EvidenceSources ids={hypothesis.conflicting_evidence_ids} evidenceById={evidenceById} /></> : null}</li>)}</ol></div> : null}
          {run.report.diagnostic_steps.length ? <div className="mt-6"><h3 className="text-body font-semibold text-ink">Diagnostic next steps</h3><ol className="mt-2 grid list-decimal gap-3 pl-5">{run.report.diagnostic_steps.map((step, index) => <li key={`${index}-${step.step}`} className="pl-1"><p className="text-body font-medium text-ink">{step.step}</p><p className="mt-1 text-label text-muted">{step.rationale}</p><EvidenceSources ids={step.evidence_ids} evidenceById={evidenceById} /></li>)}</ol></div> : null}
          <p className="mt-5 text-body text-muted"><strong className="text-ink">Uncertainty:</strong> {run.report.uncertainty}</p>
          {run.report.conflicting_evidence_ids.length ? <div className="mt-4"><h3 className="text-label font-semibold text-caution">Conflicting evidence</h3><EvidenceSources ids={run.report.conflicting_evidence_ids} evidenceById={evidenceById} /></div> : null}
          {run.report.evidence_gaps.length ? <div className="mt-4"><h3 className="text-label font-semibold text-ink">Evidence gaps</h3><ul className="mt-1 list-disc space-y-1 pl-5 text-body text-muted">{run.report.evidence_gaps.map((gap) => <li key={gap}>{gap}</li>)}</ul></div> : null}
          {run.report.limitations.length ? <div className="mt-4"><h3 className="text-label font-semibold text-ink">Limitations</h3><ul className="mt-1 list-disc space-y-1 pl-5 text-body text-muted">{run.report.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul></div> : null}
          {run.report.citations.length ? <div className="mt-5"><h3 className="text-body font-semibold text-ink">Validated source citations</h3><ul className="mt-2 grid gap-2 sm:grid-cols-2">{run.report.citations.map((citation) => <li key={citation.citation_id} className="border-l-2 border-success pl-3 text-label"><span className="font-mono font-semibold text-ink">[{citation.evidence_id}]</span> {citation.source_name ?? citation.document_id}<span className="ml-1 text-muted">({citation.occurrence_count} occurrence{citation.occurrence_count === 1 ? "" : "s"})</span>{citation.source_url ? <a href={citation.source_url} target="_blank" rel="noreferrer" className="ml-2 text-signal-hover underline underline-offset-2">Source</a> : null}</li>)}</ul></div> : null}
        </section>
      ) : run.execution_status === "insufficient_evidence" ? <EmptyState title="Evidence-based abstention" description="The run did not persist a generated report because the available evidence was insufficient." /> : null}

      {run.verification ? (
        <section aria-labelledby="verification-heading" className="border-t border-border pt-5">
          <div className="flex flex-wrap items-center gap-3"><h2 id="verification-heading" className="text-section font-semibold text-ink">Claim verification</h2><Status value={run.verification.summary.status} /></div>
          <p className="mt-2 text-body text-muted">{run.verification.summary.message}</p>
          {run.verification.summary.total_claims ? <p className="mt-2 font-mono text-label text-muted">Supported {run.verification.summary.supported_claims} · Partial {run.verification.summary.partially_supported_claims} · Unsupported {run.verification.summary.unsupported_claims} · Contradicted {run.verification.summary.contradicted_claims}</p> : null}
          {run.verification.claims.length ? <ol className="mt-4 grid gap-3">{run.verification.claims.map((claim) => <li key={claim.claim_id} className="border-l-2 border-border-strong pl-3"><div className="flex flex-wrap items-center gap-2"><span className="text-label font-semibold text-muted">{claim.kind.replaceAll("_", " ")}</span><Status value={claim.classification} /></div><p className="mt-1 text-body text-ink">{claim.text}</p><p className="mt-1 text-label text-muted">{claim.reason}</p>{claim.cited_evidence_ids.length ? <EvidenceSources ids={claim.cited_evidence_ids} evidenceById={evidenceById} /> : null}{claim.contradicting_evidence.length ? <p className="mt-2 text-label text-caution">Contradicting evidence: {claim.contradicting_evidence.map((reference) => reference.evidence_id).join(", ")}</p> : null}{claim.citation_issues.length ? <p className="mt-1 text-label text-caution">{claim.citation_issues.map((issue) => `${issue.kind}: ${issue.detail}`).join(" · ")}</p> : null}</li>)}</ol> : null}
          {run.verification.unsupported_hypothesis_ids.length ? <p className="mt-3 text-label text-caution">Unsupported hypotheses: {run.verification.unsupported_hypothesis_ids.join(", ")}</p> : null}
          {run.verification.citation_issues.length ? <ul className="mt-3 grid gap-1 text-label text-caution">{run.verification.citation_issues.map((issue, index) => <li key={`${index}-${issue.kind}`}>{issue.kind}: {issue.detail}</li>)}</ul> : null}
        </section>
      ) : null}
    </div>
  );
}

export function InvestigationWorkspace({ incidentId }: { incidentId: string }) {
  const [data, setData] = useState<IncidentWorkspaceResponse | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<{ message: string; notFound: boolean } | null>(null);
  const [refresh, setRefresh] = useState(0);

  const load = useCallback(async (signal: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const response = await fetchIncidentWorkspace(incidentId, signal);
      if (signal.aborted) return;
      setData(response);
      setSelectedRunId((current) => {
        if (current && response.investigation_history.some((run) => run.run_id === current)) return current;
        return response.investigation_history.at(-1)?.run_id ?? null;
      });
    } catch (cause) {
      if (signal.aborted) return;
      setError({
        message: cause instanceof Error ? cause.message : "The workspace could not be loaded.",
        notFound: cause instanceof WorkspaceApiError && cause.status === 404,
      });
    } finally {
      if (!signal.aborted) setLoading(false);
    }
  }, [incidentId]);

  useEffect(() => {
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, [load, refresh]);

  const selectedRun = data?.investigation_history.find((run) => run.run_id === selectedRunId) ?? null;

  if (loading && !data) {
    return <div className="max-w-content space-y-5" aria-busy="true"><LoadingIndicator label="Loading incident workspace" /><Skeleton shape="block" className="h-36" /><Skeleton shape="block" className="h-64" /><Skeleton shape="block" className="h-48" /></div>;
  }
  if (error?.notFound) {
    return <div className="max-w-content"><EmptyState title="Incident not found" description="This incident ID does not match a persisted incident." action={<Link href="/incidents" className="font-semibold text-signal-hover underline underline-offset-2">Return to incidents</Link>} /></div>;
  }
  if (error && !data) {
    return <div className="max-w-content"><ErrorState title="Workspace unavailable" description={error.message} action={<Button onClick={() => setRefresh((value) => value + 1)}>Retry loading</Button>} /></div>;
  }
  if (!data) return null;

  const incident = data.incident;
  const latest = data.investigation_history.at(-1) ?? null;

  return (
    <main className="mx-auto w-full max-w-content min-w-0 pb-12">
      <nav aria-label="Breadcrumb" className="mb-5 text-label text-muted"><Link href="/incidents" className="text-signal-hover underline-offset-2 hover:underline">Incidents</Link><span aria-hidden="true"> / </span><span>Investigation workspace</span></nav>
      <header className="border-b border-border pb-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0"><p className="text-label font-semibold uppercase tracking-[0.1em] text-signal-hover">Incident workspace</p><h1 className="mt-1 break-words text-page font-semibold tracking-tight text-ink">{incident.title}</h1><p className="mt-2 break-all font-mono text-label text-muted">{incident.incident_id}</p></div>
          <div className="flex flex-wrap items-center gap-2"><Status value={incident.status} /><Button variant="secondary" loading={loading} loadingLabel="Refreshing persisted status" onClick={() => setRefresh((value) => value + 1)}>Refresh persisted status</Button></div>
        </div>
        <dl className="mt-5 grid gap-x-6 gap-y-4 sm:grid-cols-2 lg:grid-cols-4">
          <LabeledValue label="Severity" value={incident.severity} />
          <LabeledValue label="Affected service" value={incident.affected_service} />
          <LabeledValue label="Environment" value={incident.environment} />
          <LabeledValue label="Created" value={formatDate(incident.created_at)} />
        </dl>
        <p className="mt-5 max-w-reading whitespace-pre-wrap text-body leading-relaxed text-ink">{incident.description}</p>
      </header>

      {error && data ? <div className="mt-4"><ErrorState title="Refresh failed" description={`${error.message} Showing the last successfully loaded persisted data.`} /></div> : null}

      <section aria-labelledby="investigation-history-heading" className="mt-6 border-b border-border pb-5">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
          <div><h2 id="investigation-history-heading" className="text-section font-semibold text-ink">Investigation history</h2><p className="mt-1 text-label text-muted">Persisted runs only. This view does not launch or subscribe to an investigation.</p></div>
          {data.investigation_history.length ? <SelectInput id="workspace-run-select" label="Displayed run" value={selectedRunId ?? ""} onChange={(event) => setSelectedRunId(event.target.value)} className="sm:min-w-72">{data.investigation_history.map((run, index) => <option key={run.run_id} value={run.run_id}>Run {index + 1} · {statusLabels[run.execution_status] ?? run.execution_status} · {formatDate(run.started_at)}</option>)}</SelectInput> : null}
        </div>
        {latest ? <p className="mt-3 text-label text-muted">Latest run: <Status value={latest.execution_status} /> <span className="ml-2 font-mono">{formatDuration(latest.duration_ms)}</span></p> : null}
      </section>

      {selectedRun ? <div className="mt-6"><RunWorkspace run={selectedRun} /></div> : <div className="mt-7"><EmptyState title="No investigation runs yet" description="This incident has been submitted, but no persisted investigation run is associated with it. The workspace will not start one. Use the New Investigation flow only when you intend to begin a run." action={<Link href="/incidents" className="font-semibold text-signal-hover underline underline-offset-2">Return to incidents</Link>} /></div>}
    </main>
  );
}
