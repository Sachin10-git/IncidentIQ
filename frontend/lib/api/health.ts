export type ApiHealthState = "loading" | "healthy" | "unavailable" | "error";

interface HealthPayload {
  application: string;
  status: string;
}

export async function fetchApiHealth(signal?: AbortSignal): Promise<ApiHealthState> {
  const response = await fetch("/api/health", {
    cache: "no-store",
    signal,
  });

  let payload: HealthPayload;
  try {
    payload = (await response.json()) as HealthPayload;
  } catch {
    return "error";
  }

  if (!response.ok || payload.application !== "IncidentIQ") {
    return "unavailable";
  }
  if (payload.status === "healthy") {
    return "healthy";
  }
  if (payload.status === "unavailable") {
    return "unavailable";
  }
  return "error";
}
