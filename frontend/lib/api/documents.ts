export type DocumentSourceType = "postmortem" | "github_issue" | "synthetic";

export interface KnowledgeDocument {
  document_id: string;
  title: string | null;
  source_type: DocumentSourceType;
  source_name: string | null;
  source_url: string | null;
  service: string | null;
  component: string | null;
  environment: string | null;
  version: string | null;
  created_at: string | null;
  collected_at: string | null;
  document_type: string | null;
  scenario_id: string | null;
}

export interface KnowledgeDocumentsPage {
  documents: KnowledgeDocument[];
  page: number;
  page_size: number;
  total_count: number;
  total_pages: number;
}

export interface KnowledgeDocumentChunk {
  chunk_id: string;
  chunk_index: number;
  chunk_count: number;
  section_title: string | null;
  text: string;
  source_url: string | null;
  service: string | null;
  component: string | null;
  environment: string | null;
  version: string | null;
  created_at: string | null;
  collected_at: string | null;
  updated_at: string | null;
  incident_start: string | null;
  incident_end: string | null;
}

export interface KnowledgeDocumentDetails {
  document: KnowledgeDocument;
  chunks: KnowledgeDocumentChunk[];
  page: number;
  page_size: number;
  total_chunks: number;
  total_pages: number;
}

export class DocumentApiError extends Error {
  constructor(message: string, readonly status: number | null) {
    super(message);
    this.name = "DocumentApiError";
  }
}

async function getDocumentJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, { cache: "no-store", signal });
  } catch {
    throw new DocumentApiError("IncidentIQ API is unavailable. Check the connection and retry.", null);
  }

  if (!response.ok) {
    let message = response.status >= 500
      ? "IncidentIQ could not complete the request. Try again later."
      : "The knowledge base request could not be completed.";
    if (response.status < 500) {
      try {
        const payload: unknown = await response.json();
        if (
          typeof payload === "object" && payload !== null && "detail" in payload &&
          typeof payload.detail === "string"
        ) message = payload.detail;
      } catch {
        // Keep the safe default for malformed upstream errors.
      }
    }
    throw new DocumentApiError(message, response.status);
  }

  try {
    return (await response.json()) as T;
  } catch {
    throw new DocumentApiError("IncidentIQ API returned an unreadable document response.", response.status);
  }
}

export function fetchKnowledgeDocuments(
  options: { page: number; pageSize: number; sourceType: DocumentSourceType | ""; search: string },
  signal?: AbortSignal,
): Promise<KnowledgeDocumentsPage> {
  const params = new URLSearchParams({ page: String(options.page), page_size: String(options.pageSize) });
  if (options.sourceType) params.set("source_type", options.sourceType);
  if (options.search.trim()) params.set("search", options.search.trim());
  return getDocumentJson<KnowledgeDocumentsPage>(`/api/backend/documents?${params}`, signal);
}

export function fetchKnowledgeDocumentDetails(
  documentId: string,
  options: { page: number; pageSize: number },
  signal?: AbortSignal,
): Promise<KnowledgeDocumentDetails> {
  const params = new URLSearchParams({ page: String(options.page), page_size: String(options.pageSize) });
  params.set("document_id", documentId);
  return getDocumentJson<KnowledgeDocumentDetails>(
    `/api/backend/documents/chunks?${params}`,
    signal,
  );
}

export function safeSourceHref(value: string | null): string | null {
  if (!value) return null;
  try {
    const parsed = new URL(value);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : null;
  } catch {
    return null;
  }
}
