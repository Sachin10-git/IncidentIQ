import { consumeSseResponse, type SseFrame } from "./sse";

export type Severity = "low" | "medium" | "high" | "critical";

export interface IncidentSubmission {
  title: string;
  description: string;
  severity: Severity;
  affected_service: string;
  environment: string;
  additional_context: Record<string, string> | null;
}

export interface CreatedIncident {
  incident_id: string;
  title: string;
  description: string;
  affected_service: string | null;
  environment: string | null;
  severity: Severity;
  additional_context: Record<string, unknown> | null;
  created_at: string;
  status: "submitted" | "investigating" | "completed" | "insufficient_evidence" | "failed";
}

export class IncidentApiError extends Error {
  constructor(
    message: string,
    readonly status: number | null,
    readonly fieldErrors: Record<string, string> = {},
  ) {
    super(message);
    this.name = "IncidentApiError";
  }
}

export interface InvestigationProgressEvent {
  incident_id: string;
  run_id: string | null;
  event_type: string;
  timestamp: string;
  progress: {
    status?: string;
    correction_count?: number;
    message?: string;
  };
}

function readDetail(payload: unknown): { message: string; fieldErrors: Record<string, string> } {
  if (typeof payload !== "object" || payload === null || !("detail" in payload)) {
    return { message: "The request could not be completed.", fieldErrors: {} };
  }
  const detail = payload.detail;
  if (typeof detail === "string") return { message: detail, fieldErrors: {} };
  if (Array.isArray(detail)) {
    const fieldErrors: Record<string, string> = {};
    for (const item of detail) {
      if (typeof item !== "object" || item === null || !("loc" in item) || !("msg" in item)) {
        continue;
      }
      const location: unknown[] = Array.isArray(item.loc) ? item.loc : [];
      const fieldParts = location.filter((part: unknown) => part !== "body");
      const field = fieldParts.length ? String(fieldParts[fieldParts.length - 1]) : "form";
      if (typeof item.msg === "string") fieldErrors[field] = item.msg;
    }
    return {
      message: Object.keys(fieldErrors).length
        ? "Please correct the highlighted fields."
        : "The request could not be completed.",
      fieldErrors,
    };
  }
  return { message: "The request could not be completed.", fieldErrors: {} };
}

async function parseError(response: Response): Promise<IncidentApiError> {
  if (response.status >= 500) {
    return new IncidentApiError(
      "IncidentIQ could not complete the request. Try again later.",
      response.status,
    );
  }
  try {
    const result = readDetail(await response.json());
    return new IncidentApiError(result.message, response.status, result.fieldErrors);
  } catch {
    return new IncidentApiError("IncidentIQ API returned an unreadable response.", response.status);
  }
}

function isCreatedIncident(value: unknown): value is CreatedIncident {
  if (typeof value !== "object" || value === null) return false;
  const record = value as Record<string, unknown>;
  return (
    typeof record.incident_id === "string" && record.incident_id.length > 0 &&
    typeof record.title === "string" &&
    typeof record.description === "string" &&
    ["low", "medium", "high", "critical"].includes(String(record.severity)) &&
    typeof record.created_at === "string" &&
    ["submitted", "investigating", "completed", "insufficient_evidence", "failed"].includes(
      String(record.status),
    )
  );
}

export async function submitIncident(
  submission: IncidentSubmission,
  signal?: AbortSignal,
): Promise<CreatedIncident> {
  let response: Response;
  try {
    response = await fetch("/api/backend/incidents", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(submission),
      cache: "no-store",
      signal,
    });
  } catch {
    throw new IncidentApiError(
      "The submission response was not received. Check the incident dashboard before trying again.",
      null,
    );
  }
  if (!response.ok) throw await parseError(response);
  let result: unknown;
  try {
    result = await response.json();
  } catch {
    throw new IncidentApiError(
      "The incident may have been created, but its response could not be read. Check the incident dashboard before submitting again.",
      response.status,
    );
  }
  if (!isCreatedIncident(result)) {
    throw new IncidentApiError(
      "The incident may have been created, but its response was incomplete. Check the dashboard before submitting again.",
      response.status,
    );
  }
  return result;
}

function parseProgressFrame(frame: SseFrame): InvestigationProgressEvent {
  let value: unknown;
  try {
    value = JSON.parse(frame.data) as unknown;
  } catch {
    throw new Error("The investigation progress stream contained invalid data.");
  }
  if (typeof value !== "object" || value === null) {
    throw new Error("The investigation progress stream contained invalid data.");
  }

  const candidate = value as Record<string, unknown>;
  const progress = candidate.progress;
  if (
    candidate.event_type !== frame.event ||
    typeof candidate.incident_id !== "string" ||
    !(typeof candidate.run_id === "string" || candidate.run_id === null) ||
    typeof candidate.timestamp !== "string" ||
    typeof progress !== "object" ||
    progress === null
  ) {
    throw new Error("The investigation progress stream contained an unrecognized event.");
  }
  const progressRecord = progress as Record<string, unknown>;
  const safeProgress: InvestigationProgressEvent["progress"] = {};
  if (typeof progressRecord.status === "string") safeProgress.status = progressRecord.status;
  if (typeof progressRecord.correction_count === "number") {
    safeProgress.correction_count = progressRecord.correction_count;
  }
  if (typeof progressRecord.message === "string") safeProgress.message = progressRecord.message;

  return {
    incident_id: candidate.incident_id,
    run_id: candidate.run_id,
    event_type: candidate.event_type as string,
    timestamp: candidate.timestamp,
    progress: safeProgress,
  };
}

/** Open the one-shot execution SSE endpoint once; this function never retries or reconnects. */
export async function startInvestigationStream(
  incidentId: string,
  options: {
    signal: AbortSignal;
    onEvent: (event: InvestigationProgressEvent) => void;
  },
) {
  let response: Response;
  try {
    response = await fetch(
      `/api/backend/incidents/${encodeURIComponent(incidentId)}/events`,
      {
        method: "GET",
        headers: { Accept: "text/event-stream" },
        cache: "no-store",
        signal: options.signal,
      },
    );
  } catch {
    if (options.signal.aborted) throw new DOMException("Stream cancelled.", "AbortError");
    throw new IncidentApiError(
      "The progress connection was interrupted. The investigation may still be running; do not start it again.",
      null,
    );
  }

  if (!response.ok) throw await parseError(response);
  if (!(response.headers.get("content-type") ?? "").includes("text/event-stream")) {
    throw new IncidentApiError("IncidentIQ returned an invalid progress response.", response.status);
  }

  try {
    await consumeSseResponse(
      response,
      (frame) => options.onEvent(parseProgressFrame(frame)),
      options.signal,
    );
  } catch (error) {
    if (options.signal.aborted) throw new DOMException("Stream cancelled.", "AbortError");
    if (error instanceof IncidentApiError) throw error;
    throw new IncidentApiError(
      error instanceof Error
        ? error.message
        : "The progress connection was interrupted. The investigation may still be running; do not start it again.",
      null,
    );
  }
}
