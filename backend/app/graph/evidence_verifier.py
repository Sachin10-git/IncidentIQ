"""Deterministic, claim-level verification against trusted graph-state evidence."""

import re
from collections.abc import Sequence

from app.graph.state import IncidentWorkflowState
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.citation import CitationValidationResult
from app.schemas.evidence_verification import (
    CitationIssueKind,
    ClaimClassification,
    ClaimKind,
    EvidenceVerificationResult,
    VerificationCitationIssue,
    VerificationSummary,
    VerifiedClaim,
    VerifiedEvidenceReference,
)
from app.schemas.investigation_report import InvestigationReport
from app.schemas.prompt import StructuredPrompt

_EVIDENCE_ID = re.compile(r"E[1-9][0-9]*\Z")
_CITATION = re.compile(r"\[\s*(E[1-9][0-9]*)\s*\]", re.IGNORECASE)
_TOKEN = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)
_NEGATION = re.compile(
    r"\b(?:no|not|never|without|did not|does not|do not|didn't|doesn't|isn't|wasn't)\b",
    re.IGNORECASE,
)
_ASSERTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("HTTP status", re.compile(r"\bHTTP\s*[45]\d\d\b|\b[45]xx\b", re.IGNORECASE)),
    ("CrashLoopBackOff", re.compile(r"\bCrashLoopBackOff\b", re.IGNORECASE)),
    (
        "connection pool exhaustion",
        re.compile(r"\bconnection\s+pool\s+(?:exhaust(?:ed|ion)|full)\b", re.IGNORECASE),
    ),
    ("scrape failure", re.compile(r"\bscrape\s+(?:failures?|errors?)\b", re.IGNORECASE)),
    ("timeout", re.compile(r"\btimeouts?\b|\btimed out\b", re.IGNORECASE)),
)
_CONFIG_ASSIGNMENT = re.compile(
    r"(?<![A-Za-z0-9])([A-Z][A-Z0-9_]{2,})\s*(?:=|:)\s*[\"']?([A-Za-z0-9_.+-]+)"
)
_CAUSAL_LANGUAGE = re.compile(
    r"\b(?:caused by|caused|due to|resulted from|triggered by|led to|because of)\b",
    re.IGNORECASE,
)
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
    "from", "in", "into", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "with", "may", "might", "could", "should", "possibly",
}


def _terms(text: str) -> set[str]:
    return set(_ordered_terms(text))


def _ordered_terms(text: str) -> list[str]:
    without_citations = _CITATION.sub(" ", text.casefold())
    return [
        token
        for token in _TOKEN.findall(without_citations)
        if len(token) > 1 and token not in _STOP_WORDS
    ]


def _contains_ordered_phrase(phrase: Sequence[str], text: Sequence[str]) -> bool:
    if not phrase or len(phrase) > len(text):
        return False
    return any(
        list(text[start : start + len(phrase)]) == list(phrase)
        for start in range(len(text) - len(phrase) + 1)
    )


def _evidence_id(item: RetrievalResult) -> str:
    return item.chunk_id or item.point_id


def _evidence_reference(
    item: RetrievalResult, *, prompt_reference: str | None = None
) -> VerifiedEvidenceReference:
    return VerifiedEvidenceReference(
        evidence_id=_evidence_id(item),
        prompt_reference=prompt_reference,
        document_id=item.document_id,
        chunk_id=item.chunk_id,
        source_type=item.source_type,
        source_name=item.source_name,
        source_url=item.source_url,
        evidence=item,
    )


def _negative(text: str, start: int) -> bool:
    prefix = text[max(0, start - 45) : start]
    return _NEGATION.search(prefix) is not None


def _assertions(text: str) -> list[tuple[str, bool]]:
    assertions: list[tuple[str, bool]] = []
    for label, pattern in _ASSERTION_PATTERNS:
        for match in pattern.finditer(text):
            normalized = re.sub(r"\s+", "", match.group(0)).casefold()
            assertions.append((f"{label}:{normalized}", _negative(text, match.start())))
    return assertions


def _has_direct_contradiction(
    claim: str, evidence: Sequence[RetrievalResult]
) -> list[RetrievalResult]:
    claim_assertions = _assertions(claim)
    claim_assignments = {
        key.casefold(): value.strip().strip("\"'").casefold()
        for key, value in _CONFIG_ASSIGNMENT.findall(claim)
    }
    contradicting: list[RetrievalResult] = []
    for item in evidence:
        evidence_assertions = _assertions(item.text)
        opposite_assertion = any(
            claim_atom == evidence_atom and claim_negative != evidence_negative
            for claim_atom, claim_negative in claim_assertions
            for evidence_atom, evidence_negative in evidence_assertions
        )
        evidence_assignments = {
            key.casefold(): value.strip().strip("\"'").casefold()
            for key, value in _CONFIG_ASSIGNMENT.findall(item.text)
        }
        opposing_assignment = any(
            claim_assignments[key] != evidence_assignments[key]
            for key in claim_assignments.keys() & evidence_assignments.keys()
        )
        if opposite_assertion or opposing_assignment:
            contradicting.append(item)
    return contradicting


def _reference_index(
    state: IncidentWorkflowState,
    selected: Sequence[RetrievalResult],
    citation_validation: CitationValidationResult | None,
) -> tuple[dict[str, RetrievalResult], set[str], set[str]]:
    prompt = state.get("prompt")
    if not isinstance(prompt, StructuredPrompt):
        return {}, set(), set()
    included = set(prompt.included_evidence_ids)
    by_id = {
        f"E{index}": item
        for index, item in enumerate(selected, start=1)
        if f"E{index}" in included
    }
    valid_from_handler = {
        citation.evidence_id
        for citation in (
            citation_validation.valid_citations if citation_validation is not None else []
        )
    }
    return by_id, included, valid_from_handler


def _citation_issues_for_ids(
    ids: Sequence[str],
    *,
    claim_id: str,
    by_id: dict[str, RetrievalResult],
    included: set[str],
    handler_valid: set[str],
) -> tuple[list[VerifiedEvidenceReference], list[VerificationCitationIssue]]:
    references: list[VerifiedEvidenceReference] = []
    issues: list[VerificationCitationIssue] = []
    seen: set[str] = set()
    for evidence_id in ids:
        if evidence_id in seen:
            continue
        seen.add(evidence_id)
        if not _EVIDENCE_ID.fullmatch(evidence_id):
            issues.append(
                VerificationCitationIssue(
                    kind="invalid",
                    evidence_id=evidence_id,
                    claim_id=claim_id,
                    detail="Evidence reference does not match the E-number format.",
                )
            )
        elif evidence_id not in included:
            issues.append(
                VerificationCitationIssue(
                    kind="invalid",
                    evidence_id=evidence_id,
                    claim_id=claim_id,
                    detail="Evidence reference was not included in the generated prompt.",
                )
            )
        elif evidence_id not in handler_valid:
            issues.append(
                VerificationCitationIssue(
                    kind="missing",
                    evidence_id=evidence_id,
                    claim_id=claim_id,
                    detail="No validated citation-handler reference exists for this claim.",
                )
            )
        elif evidence_id not in by_id:
            issues.append(
                VerificationCitationIssue(
                    kind="unresolvable",
                    evidence_id=evidence_id,
                    claim_id=claim_id,
                    detail="Citation cannot be resolved to selected shared-state evidence.",
                )
            )
        else:
            references.append(
                _evidence_reference(by_id[evidence_id], prompt_reference=evidence_id)
            )
    if not ids:
        issues.append(
            VerificationCitationIssue(
                kind="missing",
                claim_id=claim_id,
                detail="Claim has no evidence citation.",
            )
        )
    return references, issues


def _verify_claim(
    claim_id: str,
    kind: ClaimKind,
    text: str,
    ids: Sequence[str],
    *,
    all_evidence: Sequence[RetrievalResult],
    by_id: dict[str, RetrievalResult],
    included: set[str],
    handler_valid: set[str],
) -> VerifiedClaim:
    citation_ids = list(dict.fromkeys([*ids, *_CITATION.findall(text)]))
    cited, issues = _citation_issues_for_ids(
        citation_ids,
        claim_id=claim_id,
        by_id=by_id,
        included=included,
        handler_valid=handler_valid,
    )
    contradicting_items = _has_direct_contradiction(text, all_evidence)
    prompt_ref_by_chunk = {_evidence_id(item): evidence_id for evidence_id, item in by_id.items()}
    contradicting_refs = [
        _evidence_reference(
            item, prompt_reference=prompt_ref_by_chunk.get(_evidence_id(item))
        )
        for item in contradicting_items
    ]
    cited_items = [reference.evidence for reference in cited]
    claim_ordered_terms = _ordered_terms(text)
    claim_terms = set(claim_ordered_terms)
    evidence_terms = (
        set().union(*(_terms(item.text) for item in cited_items)) if cited_items else set()
    )
    overlap = claim_terms & evidence_terms
    exact_phrase_match = any(
        _contains_ordered_phrase(claim_ordered_terms, _ordered_terms(item.text))
        for item in cited_items
    )

    if contradicting_refs:
        classification: ClaimClassification = "contradicted"
        reason = "Available evidence contains a directly opposite explicit assertion or setting."
    elif not cited_items or not claim_terms:
        classification = "unsupported"
        reason = "No cited evidence is available to check this factual claim."
    elif exact_phrase_match:
        classification = "supported"
        reason = "The cited evidence contains the same ordered factual terms as the claim."
    elif not overlap:
        classification = "unsupported"
        reason = "Cited evidence contains no exact claim terms that support this statement."
    else:
        classification = "partially_supported"
        reason = (
            f"Cited evidence matches {len(overlap)} of {len(claim_terms)} claim terms; "
            "the remaining details are not directly established."
        )

    if kind == "root_cause_hypothesis" and classification in {
        "supported",
        "partially_supported",
    }:
        cited_text = " ".join(item.text for item in cited_items)
        if not _CAUSAL_LANGUAGE.search(cited_text):
            classification = "partially_supported"
            reason = (
                "Evidence shares exact terms with this hypothesis but does not explicitly "
                "establish a causal relationship."
            )

    if not by_id:
        issues.append(
            VerificationCitationIssue(
                kind="unresolvable",
                claim_id=claim_id,
                detail="No prompt-included evidence can be resolved from shared state.",
            )
        )
    return VerifiedClaim(
        claim_id=claim_id,
        kind=kind,
        text=text,
        classification=classification,
        cited_evidence_ids=citation_ids,
        supporting_evidence=cited,
        contradicting_evidence=contradicting_refs,
        citation_issues=issues,
        reason=reason,
    )


def verify_investigation_report(state: IncidentWorkflowState) -> IncidentWorkflowState:
    """Verify report claims and citation resolution without mutating the report."""

    report = state.get("investigation_report")
    if not isinstance(report, InvestigationReport):
        return IncidentWorkflowState(
            evidence_verification=_failed_result(None, "Investigation report is unavailable."),
        )

    try:
        selected_raw = state.get("selected_evidence", [])
        verified_raw = state.get("verified_evidence", [])
        selected = list(selected_raw) if _valid_evidence_list(selected_raw) else []
        verified = list(verified_raw) if _valid_evidence_list(verified_raw) else []
        all_evidence = _unique_evidence([*selected, *verified])
        citation_validation = state.get("citation_validation")
        if citation_validation is None:
            citation_validation = report.citation_validation
        if not isinstance(citation_validation, CitationValidationResult):
            citation_validation = None
        by_id, included, handler_valid = _reference_index(state, selected, citation_validation)

        claims: list[VerifiedClaim] = []
        if report.incident_summary.strip():
            claims.append(
                _verify_claim(
                    "summary",
                    "incident_summary",
                    report.incident_summary,
                    [],
                    all_evidence=all_evidence,
                    by_id=by_id,
                    included=included,
                    handler_valid=handler_valid,
                )
            )
        for index, fact in enumerate(report.observed_facts, start=1):
            claims.append(
                _verify_claim(
                    f"fact-{index}",
                    "observed_fact",
                    fact.statement,
                    fact.evidence_ids,
                    all_evidence=all_evidence,
                    by_id=by_id,
                    included=included,
                    handler_valid=handler_valid,
                )
            )
        for index, hypothesis in enumerate(report.root_cause_hypotheses, start=1):
            claims.append(
                _verify_claim(
                    f"hypothesis-{index}",
                    "root_cause_hypothesis",
                    hypothesis.hypothesis,
                    [*hypothesis.supporting_evidence_ids, *hypothesis.conflicting_evidence_ids],
                    all_evidence=all_evidence,
                    by_id=by_id,
                    included=included,
                    handler_valid=handler_valid,
                )
            )
        for index, step in enumerate(report.diagnostic_steps, start=1):
            claims.append(
                _verify_claim(
                    f"diagnostic-{index}",
                    "diagnostic_finding",
                    f"{step.step} {step.rationale}",
                    step.evidence_ids,
                    all_evidence=all_evidence,
                    by_id=by_id,
                    included=included,
                    handler_valid=handler_valid,
                )
            )

        citation_issues = [issue for claim in claims for issue in claim.citation_issues]
        _, report_reference_issues = _citation_issues_for_ids(
            report.conflicting_evidence_ids,
            claim_id="report-conflicts",
            by_id=by_id,
            included=included,
            handler_valid=handler_valid,
        )
        citation_issues.extend(report_reference_issues)
        invalid_references = (
            citation_validation.invalid_evidence_references if citation_validation else []
        )
        for invalid in invalid_references:
            kind: CitationIssueKind = (
                "unresolvable" if invalid.reason == "missing_provenance" else "invalid"
            )
            citation_issues.append(
                VerificationCitationIssue(
                    kind=kind,
                    evidence_id=invalid.evidence_id,
                    detail=f"Citation handler marked {invalid.reason}.",
                )
            )
        if report.status == "insufficient_evidence":
            status = "abstained"
            message = "The generated report abstained because evidence was insufficient."
        elif not claims:
            status = "empty_report"
            message = "The report contains no verifiable incident claims."
        elif not all_evidence:
            status = "warning"
            message = (
                "No evidence is available in shared state; claims cannot be adequately verified."
            )
        elif citation_issues or any(claim.classification != "supported" for claim in claims):
            status = "warning"
            message = (
                "One or more claims or citations need review; the original report is unchanged."
            )
        else:
            status = "verified"
            message = "All extracted claims met the deterministic evidence checks."

        counts = {
            classification: sum(claim.classification == classification for claim in claims)
            for classification in (
                "supported",
                "partially_supported",
                "unsupported",
                "contradicted",
            )
        }
        unsupported_hypotheses = [
            claim.claim_id
            for claim in claims
            if claim.kind == "root_cause_hypothesis"
            and claim.classification in {"unsupported", "contradicted"}
        ]
        result = EvidenceVerificationResult(
            original_report_text=report.raw_answer_text,
            claims=claims,
            unsupported_hypothesis_ids=unsupported_hypotheses,
            citation_issues=_unique_issues(citation_issues),
            summary=VerificationSummary(
                status=status,
                total_claims=len(claims),
                supported_claims=counts["supported"],
                partially_supported_claims=counts["partially_supported"],
                unsupported_claims=counts["unsupported"],
                contradicted_claims=counts["contradicted"],
                citation_issue_count=len(_unique_issues(citation_issues)),
                message=message,
            ),
        )
    except Exception as exc:
        result = _failed_result(
            report.raw_answer_text, f"Verification failed ({type(exc).__name__})."
        )

    return IncidentWorkflowState(evidence_verification=result)


def _valid_evidence_list(value: object) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and all(isinstance(item, RetrievalResult) for item in value)
    )


def _unique_evidence(items: Sequence[object]) -> list[RetrievalResult]:
    result: list[RetrievalResult] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, RetrievalResult):
            identifier = item.chunk_id or item.point_id
            if identifier not in seen:
                result.append(item)
                seen.add(identifier)
    return result


def _unique_issues(
    issues: Sequence[VerificationCitationIssue],
) -> list[VerificationCitationIssue]:
    result: list[VerificationCitationIssue] = []
    seen: set[tuple[str, str | None, str | None, str]] = set()
    for issue in issues:
        key = (issue.kind, issue.evidence_id, issue.claim_id, issue.detail)
        if key not in seen:
            result.append(issue)
            seen.add(key)
    return result


def _failed_result(original_report: str | None, message: str) -> EvidenceVerificationResult:
    return EvidenceVerificationResult(
        original_report_text=original_report,
        claims=[],
        unsupported_hypothesis_ids=[],
        citation_issues=[],
        summary=VerificationSummary(
            status="verification_failed",
            total_claims=0,
            supported_claims=0,
            partially_supported_claims=0,
            unsupported_claims=0,
            contradicted_claims=0,
            citation_issue_count=0,
            message=message,
        ),
    )
