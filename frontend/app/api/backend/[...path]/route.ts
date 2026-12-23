import { NextResponse, type NextRequest } from "next/server";

export const dynamic = "force-dynamic";

const allowedResources = new Set(["incidents", "metrics", "documents", "evaluations"]);

function errorResponse(status: number, detail: string) {
  return NextResponse.json({ detail }, { status, headers: { "Cache-Control": "no-store" } });
}

async function forward(request: NextRequest, context: { params: { path: string[] } }) {
  const resource = context.params.path.join("/");
  const isDocumentDetail = resource === "documents/chunks";
  const isEvaluationDetail = /^evaluations\/[A-Za-z0-9_-]+$/.test(resource);
  const isIncidentDetail = /^incidents\/[^/]+$/.test(resource);
  const isIncidentEvents = /^incidents\/[^/]+\/events$/.test(resource);
  const isAllowed =
    allowedResources.has(resource) ||
    isDocumentDetail ||
    isEvaluationDetail ||
    isIncidentDetail ||
    isIncidentEvents;
  if (!isAllowed || (request.method === "POST" && resource !== "incidents")) {
    return errorResponse(404, "API resource not found.");
  }

  const backendUrl = (
    process.env.INCIDENTIQ_API_URL ??
    process.env.NEXT_PUBLIC_API_URL ??
    "http://localhost:8000"
  ).replace(/\/+$/, "");
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 5000);

  try {
    const headers = new Headers();
    if (request.method === "POST") {
      headers.set("Content-Type", request.headers.get("content-type") ?? "application/json");
    }
    if (isIncidentEvents) headers.set("Accept", "text/event-stream");
    const upstream = await fetch(`${backendUrl}/api/${resource}${request.nextUrl.search}`, {
      method: request.method,
      headers,
      body: request.method === "POST" ? await request.text() : undefined,
      cache: "no-store",
      signal: controller.signal,
    });
    const contentType = upstream.headers.get("content-type") ?? "";
    if (contentType.includes("text/event-stream")) {
      return new Response(upstream.body, {
        status: upstream.status,
        headers: {
          "Content-Type": contentType,
          "Cache-Control": "no-cache, no-transform",
          "X-Accel-Buffering": "no",
        },
      });
    }
    if (!contentType.includes("application/json")) {
      return errorResponse(502, "IncidentIQ API returned an invalid response.");
    }
    const payload: unknown = await upstream.json();
    return NextResponse.json(payload, {
      status: upstream.status,
      headers: { "Cache-Control": "no-store" },
    });
  } catch {
    return errorResponse(503, "IncidentIQ API is unavailable.");
  } finally {
    clearTimeout(timeout);
  }
}

export async function GET(
  request: NextRequest,
  context: { params: { path: string[] } },
) {
  return forward(request, context);
}

export async function POST(
  request: NextRequest,
  context: { params: { path: string[] } },
) {
  return forward(request, context);
}
