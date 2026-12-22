export type IncidentStatus =
  | "submitted"
  | "investigating"
  | "completed"
  | "insufficient_evidence"
  | "failed";

export type IncidentSeverity = "low" | "medium" | "high" | "critical";

export interface IncidentSummary {
  incident_id: string;
  title: string;
  affected_service: string | null;
  environment: string | null;
  severity: IncidentSeverity;
  status: IncidentStatus;
  created_at: string;
}

export interface IncidentListResponse {
  items: IncidentSummary[];
  page: number;
  page_size: number;
  total_count: number;
  total_pages: number;
}

export interface ServiceIncidentCount {
  service: string | null;
  count: number;
}

export interface IncidentMetrics {
  total_incidents: number;
  incidents_by_status: Record<IncidentStatus, number>;
  incidents_by_severity: Record<IncidentSeverity, number>;
  incidents_by_service: ServiceIncidentCount[];
  total_investigation_runs: number;
  investigations_by_status: Record<string, number>;
  investigation_completion_rate: number | null;
  failed_investigation_count: number;
  insufficient_evidence_count: number;
  average_investigation_duration_ms: number | null;
}

export interface IncidentListQuery {
  page: number;
  pageSize: number;
  status?: IncidentStatus;
  severity?: IncidentSeverity;
}

export class DashboardApiError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "DashboardApiError";
  }
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, { cache: "no-store", signal });
  } catch {
    throw new DashboardApiError("IncidentIQ API is unavailable. Check the connection and retry.");
  }

  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new DashboardApiError("IncidentIQ API returned an unreadable response.");
  }

  if (!response.ok) {
    if (response.status >= 500) {
      throw new DashboardApiError("IncidentIQ could not complete the request. Try again later.");
    }
    const detail =
      typeof payload === "object" &&
      payload !== null &&
      "detail" in payload &&
      typeof payload.detail === "string"
        ? payload.detail
        : "The request could not be completed.";
    throw new DashboardApiError(detail);
  }
  return payload as T;
}

export function fetchIncidentPage(
  query: IncidentListQuery,
  signal?: AbortSignal,
): Promise<IncidentListResponse> {
  const params = new URLSearchParams({
    page: String(query.page),
    page_size: String(query.pageSize),
  });
  if (query.status) params.set("status", query.status);
  if (query.severity) params.set("severity", query.severity);
  return getJson<IncidentListResponse>(`/api/backend/incidents?${params}`, signal);
}

export function fetchIncidentMetrics(signal?: AbortSignal): Promise<IncidentMetrics> {
  return getJson<IncidentMetrics>("/api/backend/metrics", signal);
}
