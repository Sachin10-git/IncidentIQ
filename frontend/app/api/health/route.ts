import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";

const unavailableResponse = () =>
  NextResponse.json(
    { application: "IncidentIQ", status: "unavailable" },
    { status: 503, headers: { "Cache-Control": "no-store" } },
  );

export async function GET() {
  const backendUrl = (
    process.env.INCIDENTIQ_API_URL ??
    process.env.NEXT_PUBLIC_API_URL ??
    "http://localhost:8000"
  ).replace(/\/+$/, "");
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 3000);

  try {
    const response = await fetch(`${backendUrl}/api/health`, {
      cache: "no-store",
      signal: controller.signal,
    });
    if (!response.ok) {
      return unavailableResponse();
    }

    const payload: unknown = await response.json();
    if (
      typeof payload === "object" &&
      payload !== null &&
      "application" in payload &&
      "status" in payload &&
      payload.application === "IncidentIQ" &&
      payload.status === "healthy"
    ) {
      return NextResponse.json(
        { application: "IncidentIQ", status: "healthy" },
        { headers: { "Cache-Control": "no-store" } },
      );
    }
    return unavailableResponse();
  } catch {
    return unavailableResponse();
  } finally {
    clearTimeout(timeout);
  }
}
