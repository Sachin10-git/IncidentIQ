export type EvaluationPhase = "phase2_naive_rag" | "phase4_corrective_graph";
export type EvaluationStatus = "completed" | "partial" | "failed";

export interface EvaluationRunSummary {
  run_id: string;
  phase: EvaluationPhase;
  system_name: string;
  created_at: string | null;
  manifest_version: string | null;
  scenario_count: number;
  successful_scenario_count: number;
  failed_scenario_count: number;
  abstention_count: number;
  status: EvaluationStatus;
  mean_total_latency_ms: number | null;
}

export interface EvaluationMetrics {
  scenario_count: number;
  successful_scenario_count: number;
  failed_scenario_count: number;
  abstention_count: number;
  mean_recall_at_k: number | null;
  mean_precision_at_k: number | null;
  mean_reciprocal_rank: number | null;
  mean_ndcg_at_k: number | null;
  workflow_completion_rate: number | null;
  answer_completion_rate: number | null;
  citation_validity_rate: number | null;
  mean_retrieval_latency_ms: number | null;
  mean_generation_latency_ms: number | null;
  mean_total_latency_ms: number | null;
  failed_investigation_rate: number | null;
  mean_correction_count: number | null;
  total_correction_attempts: number | null;
  correction_trigger_rate: number | null;
  verified_claim_count: number | null;
  supported_claim_count: number | null;
  partially_supported_claim_count: number | null;
  unsupported_claim_count: number | null;
  contradicted_claim_count: number | null;
  unsupported_claim_rate: number | null;
  contradicted_claim_rate: number | null;
  manual_answer_quality_assessed: boolean;
}

export interface EvaluationScenarioSummary {
  scenario_id: string;
  status: string;
  correction_count: number | null;
  retrieval_attempt_count: number | null;
  retrieved_evidence_count: number | null;
  recall_at_k: number | null;
  answer_generation_attempted: boolean | null;
  answer_generation_completed: boolean | null;
  valid_citation_occurrences: number | null;
  invalid_citation_occurrences: number | null;
  citation_validity_rate: number | null;
  retrieval_latency_ms: number | null;
  generation_latency_ms: number | null;
  total_latency_ms: number | null;
  verification_status: string | null;
  verified_claim_count: number | null;
  supported_claim_count: number | null;
  partially_supported_claim_count: number | null;
  unsupported_claim_count: number | null;
  contradicted_claim_count: number | null;
}

export interface EvaluationReportDetail {
  run: EvaluationRunSummary;
  metrics: EvaluationMetrics;
  scenarios: EvaluationScenarioSummary[];
  methodology_note: string;
}

export class EvaluationApiError extends Error {
  constructor(message: string, readonly status: number | null) {
    super(message);
    this.name = "EvaluationApiError";
  }
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, { cache: "no-store", signal });
  } catch {
    throw new EvaluationApiError("Evaluation report API is unavailable. Retry the request.", null);
  }
  if (!response.ok) {
    let message = response.status >= 500
      ? "IncidentIQ could not complete the request. Try again later."
      : "The evaluation request could not be completed.";
    if (response.status < 500) {
      try {
        const payload: unknown = await response.json();
        if (
          typeof payload === "object" && payload !== null && "detail" in payload &&
          typeof payload.detail === "string"
        ) message = payload.detail;
      } catch {
        // Preserve the safe default for an unreadable upstream error.
      }
    }
    throw new EvaluationApiError(message, response.status);
  }
  try {
    return (await response.json()) as T;
  } catch {
    throw new EvaluationApiError("Evaluation API returned an unreadable response.", response.status);
  }
}

export function fetchEvaluationRuns(signal?: AbortSignal): Promise<{ runs: EvaluationRunSummary[] }> {
  return getJson("/api/backend/evaluations", signal);
}

export function fetchEvaluationReport(runId: string, signal?: AbortSignal): Promise<EvaluationReportDetail> {
  return getJson(`/api/backend/evaluations/${encodeURIComponent(runId)}`, signal);
}
