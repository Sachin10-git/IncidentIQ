"""Focused tests for deterministic investigation-report verification."""

from app.graph.evidence_verifier import verify_investigation_report
from app.graph.state import create_initial_workflow_state
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.generation import GenerationResponse
from app.schemas.investigation_report import (
    DiagnosticStep,
    InvestigationFact,
    InvestigationReport,
    RootCauseHypothesis,
)
from app.schemas.prompt import StructuredPrompt
from app.services.citation_handler import validate_answer_citations


def evidence(text: str, *, chunk_id: str = "chunk-1", url: str = "https://trusted.test/evidence"):
    return RetrievalResult(
        rank=1,
        score=0.91,
        point_id=f"point-{chunk_id}",
        payload={},
        document_id=f"doc-{chunk_id}",
        chunk_id=chunk_id,
        source_type="synthetic",
        service="payments-api",
        component="api",
        environment="production",
        text=text,
        source_name="evidence source",
        source_url=url,
        version="2.4.0",
        document_type="incident_report",
        scenario_id="INC-001",
    )


def make_state(
    *,
    evidence_items: list[RetrievalResult] | None = None,
    facts: list[InvestigationFact] | None = None,
    hypotheses: list[RootCauseHypothesis] | None = None,
    diagnostic_steps: list[DiagnosticStep] | None = None,
    summary: str = "",
    report_status: str = "completed",
    raw_answer: str = "Generated report [E1]",
):
    items = evidence_items if evidence_items is not None else [
        evidence("payments-api returned HTTP 500 after deployment")
    ]
    state = create_initial_workflow_state("Payments API returned HTTP 500")
    state["selected_evidence"] = items
    prompt = StructuredPrompt(
        system_prompt="system",
        user_prompt="evidence [E1]",
        included_evidence_ids=[f"E{index}" for index, _ in enumerate(items, start=1)],
        excluded_evidence_ids=[],
        evidence_token_count=10,
        original_incident_query=state["original_incident_query"],
    )
    state["prompt"] = prompt
    generated = GenerationResponse(answer_text=raw_answer, provider="mock", model="mock")
    state["generation_result"] = generated
    state["citation_validation"] = validate_answer_citations(generated, prompt, items)
    state["investigation_report"] = InvestigationReport(
        status=report_status,
        original_incident_query=state["original_incident_query"],
        incident_summary=summary,
        observed_facts=facts or [],
        root_cause_hypotheses=hypotheses or [],
        conflicting_evidence_ids=[],
        uncertainty="The evidence has limitations.",
        diagnostic_steps=diagnostic_steps or [],
        evidence_gaps=[],
        limitations=[],
        raw_answer_text=raw_answer,
        provider="mock",
        model="mock",
        citation_validation=state["citation_validation"],
    )
    return state


def test_classifies_supported_partially_supported_and_unsupported_claims() -> None:
    state = make_state(
        facts=[
            InvestigationFact(
                statement="payments-api returned HTTP 500 [E1]", evidence_ids=["E1"]
            ),
            InvestigationFact(
                statement="payments-api failed after deploy with extended timeout [E1]",
                evidence_ids=["E1"],
            ),
            InvestigationFact(
                statement="Grafana displayed a missing dashboard metric [E1]",
                evidence_ids=["E1"],
            ),
        ]
    )

    result = verify_investigation_report(state)["evidence_verification"]

    assert [claim.classification for claim in result.claims] == [
        "supported",
        "partially_supported",
        "unsupported",
    ]
    assert result.summary.supported_claims == 1
    assert result.summary.partially_supported_claims == 1
    assert result.summary.unsupported_claims == 1
    assert result.summary.status == "warning"


def test_detects_direct_contradiction_and_preserves_source_provenance() -> None:
    item = evidence("payments-api did not return HTTP 500")
    state = make_state(
        evidence_items=[item],
        facts=[
            InvestigationFact(
                statement="payments-api returned HTTP 500 [E1]", evidence_ids=["E1"]
            )
        ],
    )

    result = verify_investigation_report(state)["evidence_verification"]
    claim = result.claims[0]
    assert claim.classification == "contradicted"
    assert claim.contradicting_evidence[0].evidence_id == "chunk-1"
    assert claim.contradicting_evidence[0].prompt_reference == "E1"
    assert claim.contradicting_evidence[0].source_url == "https://trusted.test/evidence"
    assert result.summary.contradicted_claims == 1


def test_reports_invalid_missing_and_unresolvable_citations() -> None:
    invalid_state = make_state(
        facts=[InvestigationFact(statement="A claim [E9]", evidence_ids=["E9"])],
        raw_answer="A claim [E9]",
    )
    invalid = verify_investigation_report(invalid_state)["evidence_verification"]
    assert any(issue.kind == "invalid" for issue in invalid.citation_issues)

    missing_state = make_state(
        diagnostic_steps=[
            DiagnosticStep(
                step="Investigate the report", rationale="No source was attached."
            )
        ],
        raw_answer="A claim without a reference",
    )
    missing = verify_investigation_report(missing_state)["evidence_verification"]
    assert any(issue.kind == "missing" for issue in missing.citation_issues)

    unresolvable_state = make_state(
        facts=[InvestigationFact(statement="payments-api HTTP 500 [E1]", evidence_ids=["E1"])],
        raw_answer="payments-api HTTP 500 [E1]",
    )
    unresolvable_state["selected_evidence"] = []
    unresolvable_state["verified_evidence"] = [evidence("payments-api returned HTTP 500")]
    unresolved = verify_investigation_report(unresolvable_state)["evidence_verification"]
    assert any(issue.kind == "unresolvable" for issue in unresolved.citation_issues)


def test_identifies_unsupported_root_cause_hypotheses_separately() -> None:
    state = make_state(
        hypotheses=[
            RootCauseHypothesis(
                rank=1,
                hypothesis="A Grafana dashboard query caused the outage [E1]",
                supporting_evidence_ids=["E1"],
                conflicting_evidence_ids=[],
                uncertainty="Not confirmed.",
            )
        ]
    )

    result = verify_investigation_report(state)["evidence_verification"]
    assert result.claims[0].kind == "root_cause_hypothesis"
    assert result.claims[0].classification == "unsupported"
    assert result.unsupported_hypothesis_ids == ["hypothesis-1"]


def test_similarity_or_shared_terms_do_not_establish_causal_hypothesis() -> None:
    state = make_state(
        evidence_items=[evidence("deployment HTTP 500")],
        hypotheses=[
            RootCauseHypothesis(
                rank=1,
                hypothesis="Deployment caused HTTP 500 [E1]",
                supporting_evidence_ids=["E1"],
                conflicting_evidence_ids=[],
                uncertainty="Causality is not proven.",
            )
        ],
    )

    claim = verify_investigation_report(state)["evidence_verification"].claims[0]
    assert claim.classification == "partially_supported"
    assert "does not explicitly establish a causal" in claim.reason


def test_abstention_and_empty_evidence_produce_explicit_statuses() -> None:
    abstained_state = make_state(report_status="insufficient_evidence")
    abstained = verify_investigation_report(abstained_state)["evidence_verification"]
    assert abstained.summary.status == "abstained"

    empty_state = make_state(
        evidence_items=[],
        facts=[
            InvestigationFact(
                statement="payments-api returned HTTP 500 [E1]", evidence_ids=["E1"]
            )
        ],
    )
    empty = verify_investigation_report(empty_state)["evidence_verification"]
    assert empty.summary.status == "warning"
    assert empty.claims[0].classification == "unsupported"
    assert empty.summary.message.startswith("No evidence is available")


def test_verification_stores_typed_result_without_modifying_original_report() -> None:
    state = make_state(
        summary="Observed HTTP 500 [E1]",
        diagnostic_steps=[
            DiagnosticStep(
                step="Check HTTP 500 logs [E1]",
                rationale="The logs contain the status phrase.",
                evidence_ids=["E1"],
            )
        ],
    )
    report_before = state["investigation_report"]
    raw_before = report_before.raw_answer_text

    update = verify_investigation_report(state)

    assert update["evidence_verification"].claims[0].kind == "incident_summary"
    assert update["evidence_verification"].claims[1].kind == "diagnostic_finding"
    assert state["investigation_report"] is report_before
    assert state["investigation_report"].raw_answer_text == raw_before
