import type { IncidentSeverity, IncidentStatus } from "./dashboard";

export interface WorkspaceIncident {
  incident_id: string;
  title: string;
  description: string;
  affected_service: string | null;
  environment: string | null;
  severity: IncidentSeverity;
  additional_context: Record<string, unknown> | null;
  created_at: string;
  status: IncidentStatus;
}

export interface WorkspaceEvidence {
  evidence_id: string | null;
  point_id: string;
  chunk_id: string | null;
  document_id: string | null;
  qdrant_rank: number;
  qdrant_score: number;
  reranked_position: number | null;
  reranker_score: number | null;
  text: string;
  source_type: string | null;
  source_name: string | null;
  source_url: string | null;
  service: string | null;
  component: string | null;
  environment: string | null;
  version: string | null;
  document_type: string | null;
  scenario_id: string | null;
}

export interface WorkspaceCitation {
  citation_id: string;
  evidence_id: string;
  rank: number;
  document_id: string;
  chunk_id: string;
  source_type: string;
  source_name: string | null;
  source_url: string | null;
  service: string | null;
  component: string | null;
  environment: string | null;
  validation_status: "valid";
  occurrence_count: number;
}

export interface WorkspaceReport {
  status: "completed" | "insufficient_evidence";
  original_incident_query: string;
  incident_summary: string;
  observed_facts: Array<{ statement: string; evidence_ids: string[] }>;
  root_cause_hypotheses: Array<{
    rank: number;
    hypothesis: string;
    supporting_evidence_ids: string[];
    conflicting_evidence_ids: string[];
    uncertainty: string;
  }>;
  conflicting_evidence_ids: string[];
  uncertainty: string;
  diagnostic_steps: Array<{ step: string; rationale: string; evidence_ids: string[] }>;
  evidence_gaps: string[];
  limitations: string[];
  citations: WorkspaceCitation[];
}

export interface WorkspaceGrade {
  evidence_id: string;
  overall_classification: "sufficient" | "ambiguous" | "insufficient";
  relevance: { classification: string; score: number | null; matched_terms: string[]; reason: string };
  freshness: { classification: string; basis: string; reason: string };
  service_component_match: {
    classification: string;
    service: { classification: string; expected: string | null; observed: string | null; reason: string };
    component: { classification: string; expected: string | null; observed: string | null; reason: string };
    reason: string;
  };
  quality: { classification: string; source_type: string | null; reason: string };
  conflicting_evidence_ids: string[];
  reasons: string[];
}

export interface WorkspaceVerification {
  claims: Array<{
    claim_id: string;
    kind: string;
    text: string;
    classification: string;
    cited_evidence_ids: string[];
    supporting_evidence: Array<{ evidence_id: string; source_name: string | null; source_url: string | null }>;
    contradicting_evidence: Array<{ evidence_id: string; source_name: string | null; source_url: string | null }>;
    citation_issues: Array<{ kind: string; evidence_id: string | null; detail: string }>;
    reason: string;
  }>;
  unsupported_hypothesis_ids: string[];
  citation_issues: Array<{ kind: string; evidence_id: string | null; claim_id: string | null; detail: string }>;
  summary: {
    status: string;
    total_claims: number;
    supported_claims: number;
    partially_supported_claims: number;
    unsupported_claims: number;
    contradicted_claims: number;
    citation_issue_count: number;
    message: string;
  };
}

export interface WorkspaceRetrievalAttempt {
  attempt: number;
  query: string;
  used_fallback: boolean;
  status: "succeeded" | "empty" | "failed";
  evidence: WorkspaceEvidence[];
}

export interface WorkspaceGradingAttempt {
  attempt: number;
  overall_classification: "sufficient" | "ambiguous" | "insufficient" | null;
  conflicting_evidence_ids: string[];
  outdated_evidence_ids: string[];
  status: "succeeded" | "empty" | "failed";
  grades: WorkspaceGrade[];
}

export interface WorkspaceRun {
  run_id: string;
  execution_status: "in_progress" | "completed" | "insufficient_evidence" | "failed";
  started_at: string;
  completed_at: string | null;
  duration_ms: number | null;
  original_incident_query: string | null;
  correction_count: number;
  retrieved_evidence: WorkspaceEvidence[];
  retrieval_history: WorkspaceRetrievalAttempt[];
  grading_history: WorkspaceGradingAttempt[];
  correlation: {
    correlations: Array<{ kind: string; value: string; evidence_ids: string[]; explanation: string }>;
    supporting_evidence_ids: string[];
    conflicting_evidence_ids: string[];
    outdated_evidence_ids: string[];
    investigation_gaps: string[];
  } | null;
  verification: WorkspaceVerification | null;
  report: WorkspaceReport | null;
  failure: { failed_stage: string | null; error_category: string | null; message: string } | null;
}

export interface IncidentWorkspaceResponse {
  incident: WorkspaceIncident;
  investigation_history: WorkspaceRun[];
}

export class WorkspaceApiError extends Error {
  constructor(message: string, readonly status: number | null) {
    super(message);
    this.name = "WorkspaceApiError";
  }
}

export async function fetchIncidentWorkspace(
  incidentId: string,
  signal?: AbortSignal,
): Promise<IncidentWorkspaceResponse> {
  let response: Response;
  try {
    response = await fetch(`/api/backend/incidents/${encodeURIComponent(incidentId)}`, {
      cache: "no-store",
      signal,
    });
  } catch {
    throw new WorkspaceApiError("IncidentIQ API is unavailable. Check the connection and retry.", null);
  }

  if (!response.ok) {
    let detail = response.status >= 500
      ? "IncidentIQ could not complete the request. Try again later."
      : "The incident workspace could not be loaded.";
    if (response.status < 500) {
      try {
        const payload: unknown = await response.json();
        if (
          typeof payload === "object" && payload !== null && "detail" in payload &&
          typeof payload.detail === "string"
        ) detail = payload.detail;
      } catch {
        // Keep the safe default message for malformed or non-JSON error responses.
      }
    }
    throw new WorkspaceApiError(detail, response.status);
  }
  try {
    return (await response.json()) as IncidentWorkspaceResponse;
  } catch {
    throw new WorkspaceApiError("IncidentIQ API returned an unreadable workspace response.", response.status);
  }
}
