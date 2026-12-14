"""Compiled LangGraph workflow wiring the Phase 4 graph components."""

from collections.abc import Sequence
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.core.config import Settings
from app.graph.evidence_correlator import correlate_selected_evidence
from app.graph.evidence_grader import grade_reranked_evidence
from app.graph.evidence_verifier import verify_investigation_report
from app.graph.fallback_retriever import CandidateRetriever, retrieve_fallback_for_state
from app.graph.investigation_generator import (
    AnswerGenerator,
    CitationValidator,
    PromptBuilder,
    abstain_investigation_for_state,
    generate_investigation_for_state,
)
from app.graph.query_rewriter import rewrite_query_for_state
from app.graph.reranker import rerank_state_evidence
from app.graph.retriever import retrieve_candidates_for_state
from app.graph.routing import (
    EVIDENCE_BASED_ABSTENTION,
    EVIDENCE_CORRELATION,
    FALLBACK_RETRIEVAL,
    MAX_CORRECTION_COUNT,
    QUERY_REWRITE,
    route_after_grading,
)
from app.graph.state import IncidentWorkflowState
from app.schemas.evidence_correlation import EvidenceCorrelationResult
from app.services.context_analyzer import analyze_incident_context
from app.services.llm.base import GenerationProvider


def build_investigation_workflow(
    *,
    settings: Settings | None = None,
    candidate_retriever: CandidateRetriever | None = None,
    reranker_model: Any | None = None,
    provider: GenerationProvider | None = None,
    prompt_builder: PromptBuilder | None = None,
    answer_generator: AnswerGenerator | None = None,
    citation_validator: CitationValidator | None = None,
):
    """Build and compile the provider-configured Phase 4 state graph.

    External retrieval, reranking, and answer generation dependencies can be
    injected by tests. Correction counts are owned by the rewrite/fallback
    components; graph nodes never increment them independently.
    """

    def context_analyzer_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        query = state.get("original_incident_query")
        if not isinstance(query, str) or not query.strip():
            return _node_failure(
                "context_analysis", "unknown_error", "Original incident query is unavailable."
            )
        try:
            analysis = analyze_incident_context(query)
            prior_symptoms = state.get("incident_symptoms", [])
            symptoms = list(
                dict.fromkeys(
                    [
                        *[
                            item
                            for item in prior_symptoms
                            if isinstance(item, str) and item.strip()
                        ],
                        *analysis.symptoms,
                    ]
                )
            )
            return IncidentWorkflowState(
                context_analysis=analysis,
                incident_symptoms=symptoms,
            )
        except Exception as exc:
            return _node_failure(
                "context_analysis",
                "unknown_error",
                f"Context analysis failed ({type(exc).__name__}).",
            )

    def retriever_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        try:
            update = retrieve_candidates_for_state(
                state,
                settings=settings,
                candidate_retriever=candidate_retriever,
            )
        except Exception as exc:
            return _node_failure(
                "retrieval",
                "retrieval_error",
                f"Candidate retrieval failed ({type(exc).__name__}).",
            )
        attempt = (update.get("retrieval_history") or [None])[-1]
        if attempt is not None and attempt.get("status") != "failed":
            update.update(
                workflow_status="running",
                failed_stage=None,
                error_category=None,
                error_message=None,
            )
        return update

    def reranker_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        try:
            update = rerank_state_evidence(
                state,
                settings=settings,
                model=reranker_model,
            )
        except Exception as exc:
            return _node_failure(
                "reranking", "retrieval_error", f"Evidence reranking failed ({type(exc).__name__})."
            )
        if update.get("reranking_status") in {"succeeded", "empty"}:
            update.update(
                workflow_status="running",
                failed_stage=None,
                error_category=None,
                error_message=None,
            )
        return update

    def grader_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        try:
            update = grade_reranked_evidence(state)
        except Exception as exc:
            return _node_failure(
                "evidence_grading",
                "unknown_error",
                f"Evidence grading failed ({type(exc).__name__}).",
            )
        if update.get("grading_status") in {"succeeded", "empty"}:
            reranked = state.get("reranked_evidence", [])
            if isinstance(reranked, Sequence) and not isinstance(reranked, (str, bytes)):
                update["selected_evidence"] = list(reranked)
        return update

    def rewrite_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        try:
            return rewrite_query_for_state(state)
        except Exception as exc:
            return IncidentWorkflowState(
                **_node_failure(
                    "query_rewrite",
                    "unknown_error",
                    f"Query rewrite failed ({type(exc).__name__}).",
                ),
                query_rewrite_status="failed",
            )

    def fallback_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        try:
            before = state.get("correction_count", 0)
            update = retrieve_fallback_for_state(
                state,
                settings=settings,
                candidate_retriever=candidate_retriever,
            )
            after = update.get("correction_count", before)
            update["fallback_attempt_initiated"] = (
                isinstance(before, int)
                and not isinstance(before, bool)
                and after == before + 1
            )
            return update
        except Exception as exc:
            return IncidentWorkflowState(
                **_node_failure(
                    "fallback_retrieval",
                    "retrieval_error",
                    f"Fallback retrieval failed ({type(exc).__name__}).",
                ),
                fallback_attempt_initiated=False,
            )

    def correlation_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        try:
            update = correlate_selected_evidence(state)
            if isinstance(update.get("evidence_correlation"), EvidenceCorrelationResult):
                update.update(
                    workflow_status="running",
                    failed_stage=None,
                    error_category=None,
                    error_message=None,
                )
            return update
        except Exception as exc:
            return _node_failure(
                "evidence_correlation",
                "unknown_error",
                f"Evidence correlation failed ({type(exc).__name__}).",
            )

    def generator_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        try:
            return generate_investigation_for_state(
                state,
                settings=settings,
                provider=provider,
                prompt_builder=prompt_builder,
                answer_generator=answer_generator,
                citation_validator=citation_validator,
            )
        except Exception as exc:
            return _node_failure(
                "investigation_generation",
                "llm_provider_error",
                f"Investigation generation failed ({type(exc).__name__}).",
            )

    def verifier_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        try:
            return verify_investigation_report(state)
        except Exception as exc:
            return _node_failure(
                "evidence_verification",
                "unknown_error",
                f"Evidence verification failed ({type(exc).__name__}).",
            )

    def abstention_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        correction_count = state.get("correction_count", 0)
        reason = (
            f"Correction limit ({MAX_CORRECTION_COUNT}) reached without sufficient evidence."
            if isinstance(correction_count, int) and correction_count >= MAX_CORRECTION_COUNT
            else "Evidence grading was missing, invalid, or insufficient for a safe route."
        )
        return abstain_investigation_for_state(state, reason=reason)

    def grading_route(state: IncidentWorkflowState) -> str:
        return str(route_after_grading(state))

    def rewrite_route(state: IncidentWorkflowState) -> str:
        count = state.get("correction_count")
        if (
            state.get("query_rewrite_status") == "initiated"
            and isinstance(count, int)
            and not isinstance(count, bool)
            and 0 < count <= MAX_CORRECTION_COUNT
        ):
            return "retriever"
        return EVIDENCE_BASED_ABSTENTION

    def fallback_route(state: IncidentWorkflowState) -> str:
        return (
            "reranker"
            if state.get("fallback_attempt_initiated") is True
            else EVIDENCE_BASED_ABSTENTION
        )

    def correlation_route(state: IncidentWorkflowState) -> str:
        return (
            "investigation_generator"
            if isinstance(state.get("evidence_correlation"), EvidenceCorrelationResult)
            else EVIDENCE_BASED_ABSTENTION
        )

    graph = StateGraph(IncidentWorkflowState)
    graph.add_node("context_analyzer", context_analyzer_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("reranker", reranker_node)
    graph.add_node("evidence_grader", grader_node)
    graph.add_node("query_rewriter", rewrite_node)
    graph.add_node("fallback_retriever", fallback_node)
    graph.add_node("evidence_correlation", correlation_node)
    graph.add_node("investigation_generator", generator_node)
    graph.add_node("evidence_verifier", verifier_node)
    graph.add_node("evidence_abstention", abstention_node)

    graph.add_edge(START, "context_analyzer")
    graph.add_edge("context_analyzer", "retriever")
    graph.add_edge("retriever", "reranker")
    graph.add_edge("reranker", "evidence_grader")
    graph.add_conditional_edges(
        "evidence_grader",
        grading_route,
        {
            EVIDENCE_CORRELATION: "evidence_correlation",
            QUERY_REWRITE: "query_rewriter",
            FALLBACK_RETRIEVAL: "fallback_retriever",
            EVIDENCE_BASED_ABSTENTION: "evidence_abstention",
        },
    )
    graph.add_conditional_edges(
        "query_rewriter",
        rewrite_route,
        {"retriever": "retriever", EVIDENCE_BASED_ABSTENTION: "evidence_abstention"},
    )
    graph.add_conditional_edges(
        "fallback_retriever",
        fallback_route,
        {"reranker": "reranker", EVIDENCE_BASED_ABSTENTION: "evidence_abstention"},
    )
    graph.add_conditional_edges(
        "evidence_correlation",
        correlation_route,
        {
            "investigation_generator": "investigation_generator",
            EVIDENCE_BASED_ABSTENTION: "evidence_abstention",
        },
    )
    graph.add_edge("investigation_generator", "evidence_verifier")
    graph.add_edge("evidence_verifier", END)
    graph.add_edge("evidence_abstention", END)
    return graph.compile()


def _node_failure(stage: str, category: str, message: str) -> IncidentWorkflowState:
    """Create a sanitized failure update for unexpected node exceptions."""

    return IncidentWorkflowState(
        workflow_status="failed",
        failed_stage=stage,
        error_category=category,  # type: ignore[arg-type]
        error_message=message,
    )
