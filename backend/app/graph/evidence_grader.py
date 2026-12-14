"""Deterministic, explainable grading for reranked incident evidence."""

import re
from collections.abc import Sequence
from datetime import datetime, timezone

from app.graph.state import GradingAttempt, IncidentWorkflowState
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.context_analysis import IncidentContextAnalysis
from app.schemas.evidence_grading import (
    EvidenceGrade,
    EvidenceGradingResult,
    EvidenceSetClass,
    FreshnessAssessment,
    MatchAssessment,
    QualityAssessment,
    RelevanceAssessment,
    ServiceComponentAssessment,
)
from app.schemas.prompt import IncidentContext

_STOP_WORDS = {
    "a",
    "an",
    "and",
    "after",
    "are",
    "as",
    "at",
    "be",
    "because",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "since",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "with",
}
_POOL_EXHAUSTION_TERMS = {"exhausted", "exhaustion", "saturated"}
_CONFIG_ASSIGNMENT = re.compile(
    r"(?<![A-Za-z0-9])([A-Z][A-Z0-9_]{2,})\s*(?:=|:)\s*[\"']?([A-Za-z0-9_.+-]+)",
)
_SPECIFIC_DETAIL = re.compile(
    r"\b(?:HTTP\s*[45]\d{2}|[45]\d\d|\d+\.\d+(?:\.\d+)?|"
    r"[A-Z][A-Z0-9_]{2,}\s*(?:=|:)|[A-Za-z]+(?:Exception|Error))\b"
)
_ACTIONABLE_LANGUAGE = re.compile(
    r"\b(?:inspect|check|compare|verify|confirm|review|correlate|test|query|"
    r"investigate|trace|rollback|restore|configure|update|enable|disable)\b",
    re.IGNORECASE,
)
_CONTRADICTION_MARKER = re.compile(
    r"\b(?:contradicts?|conflicts? with|inconsistent with)\b", re.IGNORECASE
)
_SERVICE_ALIASES = {
    "order-processing-worker": "commerce-order-worker",
    "catalog-api": "retail-catalog-api",
    "notification-service": "communication-notifier",
}
_COMPONENT_ALIASES = {
    "connectionpool": "databaseconnectionpool",
    "databaseconnectionpool": "databaseconnectionpool",
    "postgresqlconnectionpool": "databaseconnectionpool",
}


def _terms(text: str) -> set[str]:
    terms = {
        token
        for token in re.findall(r"[a-z0-9]+", text.casefold())
        if len(token) > 1 and token not in _STOP_WORDS
    }
    if {"connection", "pool"}.issubset(terms) and terms & _POOL_EXHAUSTION_TERMS:
        terms.difference_update(_POOL_EXHAUSTION_TERMS)
        terms.add("connection_pool_exhaustion")
    return terms


def _context_value(
    supplied: IncidentContext | None,
    analyzed: IncidentContextAnalysis | None,
    field: str,
) -> str | None:
    caller_value = None
    if supplied is not None:
        caller_value = (
            supplied.application_version if field == "version" else getattr(supplied, field)
        )
    extracted_value = analyzed.version if field == "version" and analyzed else None
    if field != "version" and analyzed is not None:
        extracted_value = getattr(analyzed, field)
    value = (
        caller_value
        if isinstance(caller_value, str) and caller_value.strip()
        else extracted_value
    )
    return value.strip() if isinstance(value, str) and value.strip() else None


def _incident_timestamp(supplied: IncidentContext | None) -> datetime | None:
    return _parse_timestamp(supplied.incident_timestamp if supplied else None)


def _parse_timestamp(value: object) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _evidence_timestamp(item: RetrievalResult) -> datetime | None:
    payload = item.payload if isinstance(item.payload, dict) else {}
    # Updated/created timestamps describe source freshness. collected_at only
    # describes ingestion time and is intentionally not treated as freshness.
    for field in ("updated_at", "created_at"):
        parsed = _parse_timestamp(payload.get(field))
        if parsed is not None:
            return parsed
    return None


def _version_tuple(version: str) -> tuple[int, ...] | None:
    normalized = version.strip().casefold()
    if normalized.startswith("v"):
        normalized = normalized[1:]
    if not re.fullmatch(r"\d+(?:\.\d+){0,3}", normalized):
        return None
    parts = [int(part) for part in normalized.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def _freshness(
    item: RetrievalResult,
    *,
    incident_version: str | None,
    incident_timestamp: datetime | None,
) -> FreshnessAssessment:
    payload_version = item.payload.get("version") if isinstance(item.payload, dict) else None
    evidence_version = item.version or (
        payload_version.strip()
        if isinstance(payload_version, str) and payload_version.strip()
        else None
    )
    evidence_timestamp = _evidence_timestamp(item)

    if evidence_version and incident_version:
        observed_tuple = _version_tuple(evidence_version)
        expected_tuple = _version_tuple(incident_version)
        observed_normalized = evidence_version.strip().casefold().lstrip("v")
        expected_normalized = incident_version.strip().casefold().lstrip("v")
        if observed_normalized == expected_normalized:
            return FreshnessAssessment(
                classification="current",
                basis="version",
                evidence_version=evidence_version,
                incident_version=incident_version,
                evidence_timestamp=evidence_timestamp,
                incident_timestamp=incident_timestamp,
                reason="Evidence version matches the incident version.",
            )
        if (
            observed_tuple is not None
            and expected_tuple is not None
            and observed_tuple < expected_tuple
        ):
            return FreshnessAssessment(
                classification="potentially_outdated",
                basis="version",
                evidence_version=evidence_version,
                incident_version=incident_version,
                evidence_timestamp=evidence_timestamp,
                incident_timestamp=incident_timestamp,
                reason=(
                    f"Evidence version {evidence_version} is older than incident version "
                    f"{incident_version}."
                ),
            )

    if evidence_timestamp is not None and incident_timestamp is not None:
        if evidence_timestamp < incident_timestamp:
            return FreshnessAssessment(
                classification="potentially_outdated",
                basis="timestamp",
                evidence_version=evidence_version,
                incident_version=incident_version,
                evidence_timestamp=evidence_timestamp,
                incident_timestamp=incident_timestamp,
                reason="Evidence source timestamp predates the incident timestamp.",
            )
        return FreshnessAssessment(
            classification="current",
            basis="timestamp",
            evidence_version=evidence_version,
            incident_version=incident_version,
            evidence_timestamp=evidence_timestamp,
            incident_timestamp=incident_timestamp,
            reason="Evidence source timestamp is on or after the incident timestamp.",
        )

    if evidence_version and incident_version:
        reason = "Versions differ, but their ordering cannot be established safely."
    elif incident_timestamp is None:
        reason = "Incident timestamp is unavailable for a freshness comparison."
    else:
        reason = "Comparable evidence timestamp and version information is unavailable."
    return FreshnessAssessment(
        classification="unknown",
        basis="none",
        evidence_version=evidence_version,
        incident_version=incident_version,
        evidence_timestamp=evidence_timestamp,
        incident_timestamp=incident_timestamp,
        reason=reason,
    )


def _match(expected: str | None, observed: str | None, label: str) -> MatchAssessment:
    if not expected or not observed:
        return MatchAssessment(
            classification="unknown",
            expected=expected,
            observed=observed,
            reason=f"{label} context or evidence metadata is unavailable.",
        )
    if _normalize_component(expected) == _normalize_component(observed):
        return MatchAssessment(
            classification="match",
            expected=expected,
            observed=observed,
            reason=f"Evidence {label} matches incident context.",
        )
    return MatchAssessment(
        classification="mismatch",
        expected=expected,
        observed=observed,
        reason=f"Evidence {label} differs from incident context.",
    )


def _service_match(expected: str | None, observed: str | None) -> MatchAssessment:
    """Compare full service identifiers, normalizing separators only."""

    if not expected or not observed:
        return MatchAssessment(
            classification="unknown",
            expected=expected,
            observed=observed,
            reason="service context or evidence metadata is unavailable.",
        )
    def normalize(value: str) -> str:
        normalized = re.sub(r"[\s_-]+", "-", value.casefold()).strip("-")
        return _SERVICE_ALIASES.get(normalized, normalized)

    if normalize(expected) == normalize(observed):
        return MatchAssessment(
            classification="match",
            expected=expected,
            observed=observed,
            reason="Evidence service matches incident context.",
        )
    return MatchAssessment(
        classification="mismatch",
        expected=expected,
        observed=observed,
        reason="Evidence service differs from incident context.",
    )


def _normalize_component(value: str) -> str:
    """Canonicalize known component labels after separator normalization."""

    normalized = re.sub(r"[^a-z0-9]", "", value.casefold())
    return _COMPONENT_ALIASES.get(normalized, normalized)


def _service_component_match(
    item: RetrievalResult,
    *,
    supplied: IncidentContext | None,
    analyzed: IncidentContextAnalysis | None,
) -> ServiceComponentAssessment:
    service_match = _service_match(_context_value(supplied, analyzed, "service"), item.service)
    component_match = _match(
        _context_value(supplied, analyzed, "component"), item.component, "component"
    )
    dimensions = (service_match, component_match)
    if any(dimension.classification == "mismatch" for dimension in dimensions):
        classification = "mismatch"
    elif all(dimension.classification == "match" for dimension in dimensions):
        classification = "match"
    elif any(dimension.classification == "match" for dimension in dimensions):
        classification = "partial_match"
    else:
        classification = "unknown"
    return ServiceComponentAssessment(
        classification=classification,
        service=service_match,
        component=component_match,
        reason=f"{service_match.reason} {component_match.reason}",
    )


def _relevance(
    original_query: str,
    symptoms: Sequence[str],
    item: RetrievalResult,
) -> RelevanceAssessment:
    query_terms = _terms(original_query)
    symptom_terms = _terms(" ".join(symptoms))
    evidence_terms = _terms(item.text)
    if (
        "5xx" in query_terms | symptom_terms
        and re.search(r"\bHTTP\s*5\d{2}\b", item.text, re.IGNORECASE)
    ):
        evidence_terms.add("5xx")
    if not query_terms and not symptom_terms:
        return RelevanceAssessment(
            classification="unknown",
            reason="No usable incident terms or symptoms are available.",
        )

    query_matches = query_terms & evidence_terms
    symptom_matches = symptom_terms & evidence_terms
    query_coverage = len(query_matches) / len(query_terms) if query_terms else 0.0
    symptom_coverage = len(symptom_matches) / len(symptom_terms) if symptom_terms else 0.0
    if query_terms and symptom_terms:
        score = (query_coverage + symptom_coverage) / 2
    else:
        score = query_coverage if query_terms else symptom_coverage
    if score >= 0.5:
        classification = "strong"
    elif score > 0:
        classification = "partial"
    else:
        classification = "weak"
    matched_terms = sorted(query_matches | symptom_matches)
    reason = (
        f"Matched {len(query_matches)}/{len(query_terms)} incident terms and "
        f"{len(symptom_matches)}/{len(symptom_terms)} symptom terms."
    )
    return RelevanceAssessment(
        classification=classification,
        score=score,
        matched_terms=matched_terms,
        reason=reason,
    )


def _quality(item: RetrievalResult) -> QualityAssessment:
    text = item.text.strip() if isinstance(item.text, str) else ""
    if not text:
        return QualityAssessment(
            classification="unknown",
            source_type=item.source_type,
            source_type_recorded=bool(item.source_type),
            specificity=None,
            actionability=None,
            reason="Evidence text is unavailable; source reliability is not inferred.",
        )
    specificity = bool(_SPECIFIC_DETAIL.search(text))
    actionability = bool(_ACTIONABLE_LANGUAGE.search(text))
    if specificity and actionability:
        classification = "strong"
    elif specificity or actionability:
        classification = "partial"
    else:
        classification = "weak"
    source_note = (
        f"Source type {item.source_type!r} is recorded; no source reliability is inferred."
        if item.source_type
        else "Source type is unavailable; no source reliability is inferred."
    )
    reason = (
        f"{source_note} Specific technical detail: {'present' if specificity else 'not detected'}; "
        f"actionable diagnostic language: {'present' if actionability else 'not detected'}."
    )
    return QualityAssessment(
        classification=classification,
        source_type=item.source_type,
        source_type_recorded=bool(item.source_type),
        specificity=specificity,
        actionability=actionability,
        reason=reason,
    )


def _evidence_id(item: RetrievalResult) -> str:
    return item.chunk_id or item.point_id


def _assignments(item: RetrievalResult) -> dict[str, str]:
    return {
        key.casefold(): value.strip().strip("\"'").casefold()
        for key, value in _CONFIG_ASSIGNMENT.findall(item.text)
    }


def _same_evidence_scope(left: RetrievalResult, right: RetrievalResult) -> bool:
    if not left.service or not right.service or left.service.casefold() != right.service.casefold():
        return False
    for left_value, right_value in (
        (left.component, right.component),
        (left.environment, right.environment),
    ):
        if bool(left_value) != bool(right_value):
            return False
        if left_value and right_value and left_value.casefold() != right_value.casefold():
            return False
    if bool(left.version) != bool(right.version):
        return False
    if left.version and right.version and left.version.casefold() != right.version.casefold():
        return False
    return True


def _explicitly_references_other(source: RetrievalResult, other: RetrievalResult) -> bool:
    if not _CONTRADICTION_MARKER.search(source.text):
        return False
    text = source.text.casefold()
    identifiers = (other.document_id, other.chunk_id)
    return any(identifier and identifier.casefold() in text for identifier in identifiers)


def _conflicts(evidence: Sequence[RetrievalResult]) -> dict[str, set[str]]:
    """Find direct ID references or opposing values for the same scoped key."""

    conflicts: dict[str, set[str]] = {_evidence_id(item): set() for item in evidence}
    for left_index, left in enumerate(evidence):
        for right in evidence[left_index + 1 :]:
            left_id, right_id = _evidence_id(left), _evidence_id(right)
            direct_reference = _explicitly_references_other(
                left, right
            ) or _explicitly_references_other(right, left)
            left_assignments = _assignments(left)
            right_assignments = _assignments(right)
            shared_different_setting = (
                _same_evidence_scope(left, right)
                and any(
                    left_assignments[key] != right_assignments[key]
                    for key in left_assignments.keys() & right_assignments.keys()
                )
            )
            if direct_reference or shared_different_setting:
                conflicts[left_id].add(right_id)
                conflicts[right_id].add(left_id)
    return conflicts


def _evidence_classification(
    relevance: RelevanceAssessment,
    freshness: FreshnessAssessment,
    match: ServiceComponentAssessment,
    quality: QualityAssessment,
    conflict_ids: Sequence[str],
) -> str:
    if relevance.classification in {"weak", "unknown"}:
        return "insufficient"
    if (
        conflict_ids
        or freshness.classification == "potentially_outdated"
        or match.classification == "mismatch"
    ):
        return "ambiguous"
    if (
        relevance.classification == "strong"
        and match.classification in {"match", "partial_match", "unknown"}
        and quality.classification in {"strong", "partial"}
    ):
        return "sufficient"
    return "ambiguous"


def _overall_classification(grades: Sequence[EvidenceGrade]) -> tuple[EvidenceSetClass, list[str]]:
    if not grades:
        return "insufficient", ["No reranked evidence was available to grade."]
    relevant = [
        grade
        for grade in grades
        if grade.relevance.classification in {"strong", "partial"}
    ]
    if not relevant:
        return "insufficient", ["No evidence matched the incident query or symptoms."]

    def evidence_flags() -> list[str]:
        flags: list[str] = []
        outdated_ids = sorted(
            grade.evidence_id
            for grade in relevant
            if grade.freshness.classification == "potentially_outdated"
        )
        mismatched_ids = sorted(
            grade.evidence_id
            for grade in relevant
            if grade.service_component_match.classification == "mismatch"
        )
        if outdated_ids:
            flags.append(
                "Potentially outdated relevant evidence remains flagged: "
                + ", ".join(outdated_ids)
                + "."
            )
        if mismatched_ids:
            flags.append(
                "Relevant evidence with service/component mismatches remains flagged: "
                + ", ".join(mismatched_ids)
                + "."
            )
        return flags

    conflicting = [grade for grade in relevant if grade.conflicting_evidence_ids]
    if conflicting:
        conflict_ids = sorted(
            {
                evidence_id
                for grade in conflicting
                for evidence_id in (grade.evidence_id, *grade.conflicting_evidence_ids)
            }
        )
        return "ambiguous", [
            "Relevant evidence contains explicit conflicting claims: "
            + ", ".join(conflict_ids)
            + ".",
            *evidence_flags(),
        ]

    sufficient = [
        grade
        for grade in relevant
        if grade.overall_classification == "sufficient"
        and grade.service_component_match.service.classification == "match"
    ]
    if not sufficient:
        return "ambiguous", [
            "Relevant evidence exists, but no individually sufficient item matches "
            "the incident service.",
            *evidence_flags(),
        ]

    reasons = [
        "At least one relevant, individually sufficient item matches the incident service."
    ]
    reasons.extend(evidence_flags())
    return "sufficient", reasons


def grade_reranked_evidence(state: IncidentWorkflowState) -> IncidentWorkflowState:
    """Grade reranked evidence and return a partial state update with history delta."""

    history = state.get("grading_history", [])
    attempt_number = len(history) + 1
    original_query = state.get("original_incident_query")
    evidence = state.get("reranked_evidence", [])

    def failed_update(message: str) -> IncidentWorkflowState:
        attempt: GradingAttempt = {
            "attempt": attempt_number,
            "grades": [],
            "overall_classification": None,
            "conflicting_evidence_ids": [],
            "outdated_evidence_ids": [],
            "status": "failed",
            "error_message": message,
        }
        return IncidentWorkflowState(
            evidence_grades=[],
            evidence_grading=None,
            grading_history=[attempt],
            grading_status="failed",
            grading_error_message=message,
            conflicting_evidence_ids=[],
            outdated_evidence_ids=[],
        )

    if not isinstance(original_query, str) or not original_query.strip():
        return failed_update(
            "Original incident query is unavailable; evidence grading was skipped."
        )
    if isinstance(evidence, (str, bytes)) or not isinstance(evidence, Sequence):
        return failed_update("Reranked evidence has an invalid state representation.")
    if any(not isinstance(item, RetrievalResult) for item in evidence):
        return failed_update("Reranked evidence contains an invalid evidence item.")

    if not evidence:
        result = EvidenceGradingResult(
            original_incident_query=original_query,
            overall_classification="insufficient",
            reasons=["No reranked evidence was available to grade."],
        )
        attempt: GradingAttempt = {
            "attempt": attempt_number,
            "grades": [],
            "overall_classification": result.overall_classification,
            "conflicting_evidence_ids": [],
            "outdated_evidence_ids": [],
            "status": "empty",
            "error_message": None,
        }
        return IncidentWorkflowState(
            evidence_grades=[],
            evidence_grading=result,
            grading_history=[attempt],
            grading_status="empty",
            grading_error_message=None,
            conflicting_evidence_ids=[],
            outdated_evidence_ids=[],
        )

    try:
        supplied = state.get("incident_context")
        analyzed = state.get("context_analysis")
        if supplied is not None and not isinstance(supplied, IncidentContext):
            raise ValueError("incident_context has an invalid type")
        if analyzed is not None and not isinstance(analyzed, IncidentContextAnalysis):
            raise ValueError("context_analysis has an invalid type")
        symptoms = list(state.get("incident_symptoms", []))
        if analyzed is not None:
            symptoms.extend(analyzed.symptoms)
        reference_timestamp = _incident_timestamp(supplied)
        incident_version = _context_value(supplied, analyzed, "version")
        conflict_map = _conflicts(evidence)

        grades: list[EvidenceGrade] = []
        for item in evidence:
            relevance = _relevance(original_query, symptoms, item)
            freshness = _freshness(
                item,
                incident_version=incident_version,
                incident_timestamp=reference_timestamp,
            )
            match = _service_component_match(item, supplied=supplied, analyzed=analyzed)
            quality = _quality(item)
            evidence_id = _evidence_id(item)
            conflict_ids = sorted(conflict_map[evidence_id])
            classification = _evidence_classification(
                relevance,
                freshness,
                match,
                quality,
                conflict_ids,
            )
            reasons = [relevance.reason, freshness.reason, match.reason, quality.reason]
            if conflict_ids:
                reasons.append(
                    f"Explicit conflict detected with evidence: {', '.join(conflict_ids)}."
                )
            grades.append(
                EvidenceGrade(
                    evidence_id=evidence_id,
                    retrieved_evidence=item,
                    relevance=relevance,
                    freshness=freshness,
                    service_component_match=match,
                    quality=quality,
                    overall_classification=classification,
                    conflicting_evidence_ids=conflict_ids,
                    reasons=reasons,
                )
            )

        overall, overall_reasons = _overall_classification(grades)
        conflicting_ids = sorted(
            {
                evidence_id
                for grade in grades
                if grade.conflicting_evidence_ids
                for evidence_id in (grade.evidence_id, *grade.conflicting_evidence_ids)
            }
        )
        outdated_ids = sorted(
            {
                grade.evidence_id
                for grade in grades
                if grade.freshness.classification == "potentially_outdated"
            }
        )
        result = EvidenceGradingResult(
            original_incident_query=original_query,
            overall_classification=overall,
            grades=grades,
            conflicting_evidence_ids=conflicting_ids,
            outdated_evidence_ids=outdated_ids,
            reasons=overall_reasons,
        )
        attempt = GradingAttempt(
            attempt=attempt_number,
            grades=grades,
            overall_classification=overall,
            conflicting_evidence_ids=conflicting_ids,
            outdated_evidence_ids=outdated_ids,
            status="succeeded",
            error_message=None,
        )
    except Exception as exc:
        message = f"Evidence grading failed ({type(exc).__name__})."
        return failed_update(message)

    return IncidentWorkflowState(
        evidence_grades=grades,
        evidence_grading=result,
        grading_history=[attempt],
        grading_status="succeeded",
        grading_error_message=None,
        conflicting_evidence_ids=conflicting_ids,
        outdated_evidence_ids=outdated_ids,
    )
