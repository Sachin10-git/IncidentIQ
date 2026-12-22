"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  Button,
  EmptyState,
  ErrorState,
  SelectInput,
  Skeleton,
  StatusBadge,
  type StatusTone,
} from "@/components/ui";
import { ShellIcon } from "@/components/shell/icons";
import {
  DashboardApiError,
  fetchIncidentMetrics,
  fetchIncidentPage,
  type IncidentListResponse,
  type IncidentMetrics,
  type IncidentSeverity,
  type IncidentStatus,
} from "@/lib/api/dashboard";

const PAGE_SIZE = 10;

const statusLabels: Record<IncidentStatus, string> = {
  submitted: "Submitted",
  investigating: "Investigating",
  completed: "Completed",
  insufficient_evidence: "Insufficient evidence",
  failed: "Failed",
};

const severityLabels: Record<IncidentSeverity, string> = {
  low: "Low",
  medium: "Medium",
  high: "High",
  critical: "Critical",
};

function statusTone(status: IncidentStatus): StatusTone {
  switch (status) {
    case "investigating":
      return "active";
    case "completed":
      return "success";
    case "insufficient_evidence":
      return "caution";
    case "failed":
      return "failure";
    default:
      return "neutral";
  }
}

function severityTone(severity: IncidentSeverity): StatusTone {
  switch (severity) {
    case "medium":
      return "active";
    case "high":
      return "caution";
    case "critical":
      return "failure";
    default:
      return "neutral";
  }
}

function formatDate(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : new Intl.DateTimeFormat(undefined, {
        dateStyle: "medium",
        timeStyle: "short",
      }).format(date);
}

function formatLatency(milliseconds: number | null) {
  if (milliseconds === null) return "Not available";
  if (milliseconds < 1000) return `${Math.round(milliseconds)} ms`;
  if (milliseconds < 60_000) return `${(milliseconds / 1000).toFixed(1)} s`;
  return `${(milliseconds / 60_000).toFixed(1)} min`;
}

function MetricValue({
  label,
  value,
  detail,
  loading,
}: {
  label: string;
  value: string;
  detail: string;
  loading: boolean;
}) {
  return (
    <div className="min-w-0 border-b border-border px-4 py-4 first:pl-0 last:pr-0 sm:border-b-0 sm:border-r sm:py-3 sm:last:border-r-0 sm:[&:nth-child(2n)]:border-r-0 md:[&:nth-child(2n)]:border-r xl:[&:nth-child(2n)]:border-r">
      <dt className="text-label font-semibold uppercase tracking-[0.08em] text-muted">{label}</dt>
      <dd className="mt-2 font-mono text-2xl font-medium tracking-tight text-ink">
        {loading ? <Skeleton className="h-8 w-24" /> : value}
      </dd>
      <p className="mt-1 text-label text-muted">{detail}</p>
    </div>
  );
}

function MetricsOverview({
  metrics,
  loading,
  error,
  onRetry,
}: {
  metrics: IncidentMetrics | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}) {
  const statuses = metrics?.incidents_by_status;
  const activeIncidents = statuses ? statuses.submitted + statuses.investigating : 0;

  if (error) {
    return (
      <div className="mb-6">
        <ErrorState
          title="Operational metrics unavailable"
          description={error}
          action={
            <Button variant="secondary" onClick={onRetry}>
              Retry metrics
            </Button>
          }
        />
      </div>
    );
  }

  return (
    <section aria-labelledby="overview-heading" aria-busy={loading} className="mb-8">
      {loading ? <p role="status" className="sr-only">Loading operational metrics</p> : null}
      <h2 id="overview-heading" className="sr-only">
        Operational overview
      </h2>
      <dl className="grid grid-cols-2 border-y border-border sm:grid-cols-3 xl:grid-cols-5">
        <MetricValue
          label="Total incidents"
          value={String(metrics?.total_incidents ?? 0)}
          detail="Persisted incidents"
          loading={loading}
        />
        <MetricValue
          label="Investigations"
          value={String(metrics?.total_investigation_runs ?? 0)}
          detail="Persisted runs"
          loading={loading}
        />
        <MetricValue
          label="Active incidents"
          value={String(activeIncidents)}
          detail="Submitted + investigating"
          loading={loading}
        />
        <MetricValue
          label="Completed incidents"
          value={String(statuses?.completed ?? 0)}
          detail="Completed status only"
          loading={loading}
        />
        <MetricValue
          label="Average latency"
          value={formatLatency(metrics?.average_investigation_duration_ms ?? null)}
          detail="Recorded total pipeline time"
          loading={loading}
        />
      </dl>
    </section>
  );
}

function ServiceDistribution({
  metrics,
  loading,
  error,
}: {
  metrics: IncidentMetrics | null;
  loading: boolean;
  error: string | null;
}) {
  const services = metrics?.incidents_by_service ?? [];
  const maxCount = Math.max(0, ...services.map((item) => item.count));

  return (
    <section
      aria-labelledby="service-distribution-heading"
      aria-busy={loading}
      className="min-w-0"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 id="service-distribution-heading" className="text-section font-semibold text-ink">
            Incidents by service
          </h2>
          <p className="mt-1 text-label text-muted">Aggregate across all persisted incidents</p>
        </div>
        <ShellIcon name="evaluation" className="h-5 w-5 shrink-0 text-muted" />
      </div>

      {loading ? (
        <>
          <p role="status" className="sr-only">Loading service distribution</p>
          <div className="mt-4 grid gap-3" aria-hidden="true">
            <Skeleton />
            <Skeleton />
            <Skeleton />
          </div>
        </>
      ) : error ? (
        <p className="mt-4 text-body text-failure">Service distribution unavailable.</p>
      ) : services.length === 0 ? (
        <p className="mt-4 text-body text-muted">No incidents have been submitted.</p>
      ) : (
        <ul className="mt-4 grid max-h-72 list-none gap-3 overflow-y-auto p-0 pr-2">
          {services.map((item) => {
            const width = maxCount > 0 ? (item.count / maxCount) * 100 : 0;
            return (
              <li key={item.service ?? "__unspecified__"} className="grid gap-1.5">
                <div className="flex items-baseline justify-between gap-3 text-body">
                  <span className="truncate font-medium text-ink">
                    {item.service ?? "Unspecified service"}
                  </span>
                  <span className="shrink-0 font-mono text-label text-muted">{item.count}</span>
                </div>
                <div aria-hidden="true" className="h-1.5 overflow-hidden rounded-pill bg-canvas">
                  <div
                    className="h-full rounded-pill bg-signal transition-[width] duration-standard ease-iiq motion-reduce:transition-none"
                    style={{ width: `${width}%` }}
                  />
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

function IncidentFilters({
  status,
  severity,
  onStatusChange,
  onSeverityChange,
  onClear,
}: {
  status: IncidentStatus | "";
  severity: IncidentSeverity | "";
  onStatusChange: (value: IncidentStatus | "") => void;
  onSeverityChange: (value: IncidentSeverity | "") => void;
  onClear: () => void;
}) {
  const hasFilters = Boolean(status || severity);

  return (
    <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
      <SelectInput
        id="incident-status-filter"
        label="Status"
        value={status}
        onChange={(event) => onStatusChange(event.target.value as IncidentStatus | "")}
        className="min-w-40"
      >
        <option value="">All statuses</option>
        {Object.entries(statusLabels).map(([value, label]) => (
          <option key={value} value={value}>
            {label}
          </option>
        ))}
      </SelectInput>
      <SelectInput
        id="incident-severity-filter"
        label="Severity"
        value={severity}
        onChange={(event) => onSeverityChange(event.target.value as IncidentSeverity | "")}
        className="min-w-40"
      >
        <option value="">All severities</option>
        {Object.entries(severityLabels).map(([value, label]) => (
          <option key={value} value={value}>
            {label}
          </option>
        ))}
      </SelectInput>
      {hasFilters ? (
        <Button variant="subtle" onClick={onClear} className="sm:mb-0.5">
          Clear filters
        </Button>
      ) : null}
    </div>
  );
}

function IncidentTable({ data }: { data: IncidentListResponse }) {
  return (
    <div
      className="mt-4 overflow-x-auto rounded border border-border bg-surface"
      role="region"
      aria-label="Recent incidents table"
      tabIndex={0}
    >
      <table className="w-full min-w-[760px] border-collapse text-left text-body">
        <caption className="sr-only">Recent incidents and their current status</caption>
        <thead className="border-b border-border bg-canvas text-label font-semibold uppercase tracking-[0.06em] text-muted">
          <tr>
            <th scope="col" className="px-4 py-3">Incident</th>
            <th scope="col" className="px-4 py-3">Affected service</th>
            <th scope="col" className="px-4 py-3">Environment</th>
            <th scope="col" className="px-4 py-3">Severity</th>
            <th scope="col" className="px-4 py-3">Status</th>
            <th scope="col" className="px-4 py-3">Created</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {data.items.map((incident) => (
            <tr key={incident.incident_id} className="align-middle hover:bg-canvas">
              <th scope="row" className="max-w-64 px-4 py-3.5 font-semibold text-ink">
                <Link
                  href={`/incidents/${encodeURIComponent(incident.incident_id)}`}
                  className="block truncate underline-offset-4 hover:text-signal-hover hover:underline focus-visible:rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal"
                  title={`Open investigation workspace for ${incident.title}`}
                >
                  {incident.title}
                </Link>
                <span className="mt-1 block truncate font-mono text-label font-normal text-muted">
                  {incident.incident_id}
                </span>
              </th>
              <td className="max-w-48 truncate px-4 py-3.5 text-muted">
                {incident.affected_service ?? "Unspecified"}
              </td>
              <td className="px-4 py-3.5 text-muted">{incident.environment ?? "—"}</td>
              <td className="px-4 py-3.5">
                <StatusBadge tone={severityTone(incident.severity)}>
                  {severityLabels[incident.severity]}
                </StatusBadge>
              </td>
              <td className="px-4 py-3.5">
                <StatusBadge tone={statusTone(incident.status)}>
                  {statusLabels[incident.status]}
                </StatusBadge>
              </td>
              <td className="whitespace-nowrap px-4 py-3.5 text-label text-muted">
                <time dateTime={incident.created_at}>{formatDate(incident.created_at)}</time>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function IncidentTableSkeleton() {
  return (
    <div aria-label="Loading incidents" className="mt-4 grid gap-3 rounded border border-border bg-surface p-4">
      {[0, 1, 2, 3].map((row) => (
        <div key={row} className="grid grid-cols-3 gap-4 sm:grid-cols-6">
          <Skeleton className="col-span-2" />
          <Skeleton />
          <Skeleton className="hidden sm:block" />
          <Skeleton />
          <Skeleton className="hidden sm:block" />
        </div>
      ))}
    </div>
  );
}

export function IncidentDashboard() {
  const [metrics, setMetrics] = useState<IncidentMetrics | null>(null);
  const [metricsLoading, setMetricsLoading] = useState(true);
  const [metricsError, setMetricsError] = useState<string | null>(null);
  const [metricsRetry, setMetricsRetry] = useState(0);
  const [incidents, setIncidents] = useState<IncidentListResponse | null>(null);
  const [incidentsLoading, setIncidentsLoading] = useState(true);
  const [incidentsError, setIncidentsError] = useState<string | null>(null);
  const [listRetry, setListRetry] = useState(0);
  const [page, setPage] = useState(1);
  const [statusFilter, setStatusFilter] = useState<IncidentStatus | "">("");
  const [severityFilter, setSeverityFilter] = useState<IncidentSeverity | "">("");

  useEffect(() => {
    const controller = new AbortController();
    setMetricsLoading(true);
    setMetricsError(null);
    fetchIncidentMetrics(controller.signal)
      .then((result) => setMetrics(result))
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setMetricsError(
            error instanceof DashboardApiError
              ? error.message
              : "Could not load operational metrics. Retry the request.",
          );
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setMetricsLoading(false);
      });
    return () => controller.abort();
  }, [metricsRetry]);

  useEffect(() => {
    const controller = new AbortController();
    setIncidentsLoading(true);
    setIncidentsError(null);
    setIncidents(null);
    fetchIncidentPage(
      {
        page,
        pageSize: PAGE_SIZE,
        status: statusFilter || undefined,
        severity: severityFilter || undefined,
      },
      controller.signal,
    )
      .then((result) => setIncidents(result))
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setIncidentsError(
            error instanceof DashboardApiError
              ? error.message
              : "Could not load incidents. Retry the request.",
          );
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setIncidentsLoading(false);
      });
    return () => controller.abort();
  }, [page, statusFilter, severityFilter, listRetry]);

  const hasFilters = Boolean(statusFilter || severityFilter);
  const pageSummary = useMemo(() => {
    if (!incidents || incidents.total_count === 0) return "No incidents to show";
    const first = (incidents.page - 1) * incidents.page_size + 1;
    const last = Math.min(incidents.page * incidents.page_size, incidents.total_count);
    return `Showing ${first}–${last} of ${incidents.total_count}`;
  }, [incidents]);

  const resetPageAndUpdateStatus = (value: IncidentStatus | "") => {
    setPage(1);
    setStatusFilter(value);
  };
  const resetPageAndUpdateSeverity = (value: IncidentSeverity | "") => {
    setPage(1);
    setSeverityFilter(value);
  };
  const clearFilters = () => {
    setPage(1);
    setStatusFilter("");
    setSeverityFilter("");
  };

  const noFilterResults = incidents && incidents.total_count === 0 && hasFilters;
  const noIncidents = incidents && incidents.total_count === 0 && !hasFilters;
  const previousDisabled = incidentsLoading || !incidents || page <= 1;
  const nextDisabled =
    incidentsLoading || !incidents || incidents.total_pages === 0 || page >= incidents.total_pages;

  return (
    <div>
      <div className="mb-6 flex flex-col justify-between gap-2 sm:flex-row sm:items-end">
        <div>
          <p className="text-label font-semibold uppercase tracking-[0.1em] text-signal-hover">
            Operational overview
          </p>
          <h1 className="mt-1 text-page font-semibold tracking-tight text-ink">Incidents</h1>
          <p className="mt-1 max-w-reading text-body text-muted">
            Current incident load and recent persisted reports.
          </p>
        </div>
        <p className="text-label text-muted">Metrics reflect stored incidents and investigation runs.</p>
      </div>

      <MetricsOverview
        metrics={metrics}
        loading={metricsLoading}
        error={metricsError}
        onRetry={() => setMetricsRetry((attempt) => attempt + 1)}
      />

      <section className="mb-8 border-b border-border pb-6">
        <ServiceDistribution metrics={metrics} loading={metricsLoading} error={metricsError} />
      </section>

      <section aria-labelledby="recent-incidents-heading">
        <div className="mb-4 flex flex-col justify-between gap-4 xl:flex-row xl:items-end">
          <div>
            <h2 id="recent-incidents-heading" className="text-section font-semibold text-ink">
              Recent incidents
            </h2>
            <p className="mt-1 text-label text-muted">Newest first · {pageSummary}</p>
          </div>
          <IncidentFilters
            status={statusFilter}
            severity={severityFilter}
            onStatusChange={resetPageAndUpdateStatus}
            onSeverityChange={resetPageAndUpdateSeverity}
            onClear={clearFilters}
          />
        </div>

        {incidentsLoading ? (
          <div role="status" aria-live="polite" aria-busy="true">
            <span className="sr-only">Loading recent incidents</span>
            <IncidentTableSkeleton />
          </div>
        ) : incidentsError ? (
          <ErrorState
            title="Incidents unavailable"
            description={incidentsError}
            action={
              <Button variant="secondary" onClick={() => setListRetry((attempt) => attempt + 1)}>
                Retry incidents
              </Button>
            }
          />
        ) : noFilterResults ? (
          <EmptyState
            title="No matching incidents"
            description="No incidents match the selected status and severity filters. Clear filters to view the full list."
            action={
              <Button variant="secondary" onClick={clearFilters}>
                Clear filters
              </Button>
            }
          />
        ) : noIncidents ? (
          <EmptyState
            title="No incident history yet"
            description="Incidents submitted to IncidentIQ will appear here with their current status and creation time."
          />
        ) : incidents ? (
          <>
            <IncidentTable data={incidents} />
            <div className="mt-4 flex flex-col gap-3 border-t border-border pt-4 sm:flex-row sm:items-center sm:justify-between">
              <p aria-live="polite" className="text-label text-muted">
                {pageSummary}
              </p>
              <div className="flex items-center gap-2">
                <span className="mr-2 text-label text-muted">
                  {incidents.total_pages === 0
                    ? "No pages"
                    : `Page ${page} of ${incidents.total_pages}`}
                </span>
                <Button
                  variant="secondary"
                  disabled={previousDisabled}
                  onClick={() => setPage((current) => Math.max(1, current - 1))}
                >
                  Previous
                </Button>
                <Button
                  variant="secondary"
                  disabled={nextDisabled}
                  onClick={() => setPage((current) => current + 1)}
                >
                  Next
                </Button>
              </div>
            </div>
          </>
        ) : null}
      </section>
    </div>
  );
}
