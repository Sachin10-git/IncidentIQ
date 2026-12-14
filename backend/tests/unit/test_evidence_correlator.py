"""Focused tests for deterministic, traceable evidence correlation."""

from app.graph.evidence_correlator import correlate_selected_evidence
from app.graph.state import create_initial_workflow_state
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.evidence_correlation import EvidenceCorrelationResult
from app.schemas.evidence_grading import (
    EvidenceGrade,
    EvidenceGradingResult,
    FreshnessAssessment,
    MatchAssessment,
    QualityAssessment,
    RelevanceAssessment,
    ServiceComponentAssessment,
)


def evidence(
    chunk_id: str,
    *,
    source_type: str = "synthetic",
    document_type: str = "incident_report",
    text: str = "payments-api returned HTTP 500 after deployment",
    service: str | None = "payments-api",
    component: str | None = "api",
    version: str | None = "2.4.0",
    url: str | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        rank=1,
        score=0.87,
        point_id=f"point-{chunk_id}",
        payload={"document_type": document_type},
        document_id=f"doc-{chunk_id}",
        chunk_id=chunk_id,
        source_type=source_type,
        service=service,
        component=component,
        environment="production",
        text=text,
        source_name=document_type,
        source_url=url,
        version=version,
        document_type=document_type,
        scenario_id="INC-001",
    )


def grade(
    item: RetrievalResult,
    *,
    classification: str = "sufficient",
    freshness: str = "current",
    conflicts: list[str] | None = None,
) -> EvidenceGrade:
    return EvidenceGrade(
        evidence_id=item.chunk_id,
        retrieved_evidence=item,
        relevance=RelevanceAssessment(
            classification="strong", score=0.8, matched_terms=["payments"], reason="Strong match."
        ),
        freshness=FreshnessAssessment(
            classification=freshness,
            basis="version" if freshness != "unknown" else "none",
            evidence_version=item.version,
            incident_version="2.4.0",
            reason=freshness,
        ),
        service_component_match=ServiceComponentAssessment(
            classification="match",
            service=MatchAssessment(
                classification="match",
                expected="payments-api",
                observed=item.service,
                reason="match",
            ),
            component=MatchAssessment(
                classification="match", expected="api", observed=item.component, reason="match"
            ),
            reason="match",
        ),
        quality=QualityAssessment(
            classification="strong",
            source_type=item.source_type,
            source_type_recorded=True,
            specificity=True,
            actionability=True,
            reason="Specific and actionable.",
        ),
        overall_classification=classification,
        conflicting_evidence_ids=conflicts or [],
        reasons=["Grader reason retained."],
    )


def make_state(items: list[RetrievalResult]):
    state = create_initial_workflow_state("payments-api HTTP 500 after deployment")
    state["selected_evidence"] = items
    return state


def test_correlates_cross_source_shared_context_and_failure_pattern() -> None:
    postmortem = evidence(
        "chunk-history",
        source_type="postmortem",
        document_type="postmortem",
        text="payments-api returned HTTP 500 after deployment",
    )
    runbook = evidence(
        "chunk-runbook",
        source_type="synthetic",
        document_type="runbook",
        text="For HTTP 500, inspect the payments-api request handler after deployment.",
    )
    deployment = evidence(
        "chunk-deploy",
        source_type="synthetic",
        document_type="deployment_record",
        text="Deployment rolled out to payments-api version 2.4.0.",
    )
    state = make_state([postmortem, runbook, deployment])

    result = correlate_selected_evidence(state)["evidence_correlation"]

    assert isinstance(result, EvidenceCorrelationResult)
    assert any(
        link.kind == "shared_service"
        and link.value == "payments-api"
        and link.evidence_ids == ["chunk-history", "chunk-runbook", "chunk-deploy"]
        for link in result.correlations
    )
    assert any(link.kind == "shared_symptom" for link in result.correlations)
    assert any(link.kind == "deployment_relationship" for link in result.correlations)
    assert all(link.causal_relationship_established is False for link in result.correlations)


def test_separates_supporting_conflicting_and_outdated_from_grader_output() -> None:
    supporting = evidence("chunk-support", url="https://evidence.test/support")
    conflicting = evidence("chunk-conflict")
    outdated = evidence("chunk-old", version="1.0.0")
    state = make_state([supporting, conflicting, outdated])
    state["evidence_grading"] = EvidenceGradingResult(
        original_incident_query=state["original_incident_query"],
        overall_classification="ambiguous",
        grades=[
            grade(supporting),
            grade(conflicting, classification="ambiguous", conflicts=["chunk-support"]),
            grade(outdated, classification="ambiguous", freshness="potentially_outdated"),
        ],
        conflicting_evidence_ids=["chunk-support", "chunk-conflict"],
        outdated_evidence_ids=["chunk-old"],
    )

    result = correlate_selected_evidence(state)["evidence_correlation"]

    assert [item.evidence_id for item in result.conflicting_evidence] == [
        "chunk-support",
        "chunk-conflict",
    ]
    assert [item.evidence_id for item in result.outdated_evidence] == ["chunk-old"]
    assert result.supporting_evidence == []
    assert result.conflicting_evidence[0].evidence.source_url == "https://evidence.test/support"


def test_supporting_evidence_retains_original_retrieval_provenance() -> None:
    item = evidence("chunk-support", url="https://evidence.test/source")
    state = make_state([item])
    state["evidence_grading"] = EvidenceGradingResult(
        original_incident_query=state["original_incident_query"],
        overall_classification="sufficient",
        grades=[grade(item)],
    )

    result = correlate_selected_evidence(state)["evidence_correlation"]
    reference = result.supporting_evidence[0]
    assert reference.evidence is item
    assert reference.evidence_id == "chunk-support"
    assert reference.evidence.rank == 1
    assert reference.evidence.score == 0.87
    assert reference.evidence.source_url == "https://evidence.test/source"
    assert reference.evidence.document_id == "doc-chunk-support"


def test_reports_source_and_metadata_gaps_without_inference() -> None:
    item = evidence(
        "chunk-minimal",
        source_type="synthetic",
        document_type="unknown_document",
        service=None,
        component=None,
        version=None,
    )
    state = make_state([item])
    result = correlate_selected_evidence(state)["evidence_correlation"]
    assert (
        "No runbook evidence is present in the selected evidence set."
        in result.investigation_gaps
    )
    assert "No deployment record evidence is present in the selected evidence set." in (
        result.investigation_gaps
    )
    assert "Service metadata is unavailable across selected evidence." in result.investigation_gaps
    assert (
        "Component metadata is unavailable across selected evidence." in result.investigation_gaps
    )
    assert result.supporting_evidence == []
    assert result.conflicting_evidence == []


def test_missing_grading_leaves_evidence_unclassified_and_records_gap() -> None:
    result = correlate_selected_evidence(make_state([evidence("chunk-1")]))[
        "evidence_correlation"
    ]
    assert result.supporting_evidence == []
    assert result.conflicting_evidence == []
    assert result.outdated_evidence == []
    assert any("Evidence grading is unavailable" in gap for gap in result.investigation_gaps)


def test_empty_evidence_returns_typed_result_and_explicit_gap() -> None:
    result = correlate_selected_evidence(make_state([]))["evidence_correlation"]
    assert isinstance(result, EvidenceCorrelationResult)
    assert result.correlations == []
    assert result.supporting_evidence == []
    assert result.conflicting_evidence == []
    assert result.outdated_evidence == []
    assert result.investigation_gaps[0] == "No selected evidence is available for correlation."
