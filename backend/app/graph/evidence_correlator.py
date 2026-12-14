"""Deterministic evidence grouping with explicit provenance and non-causal links."""

import re
from collections import defaultdict

from app.graph.state import IncidentWorkflowState
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.evidence_correlation import (
    CorrelatedEvidence,
    EvidenceCorrelation,
    EvidenceCorrelationResult,
    EvidenceSourceCategory,
)
from app.schemas.evidence_grading import EvidenceGrade, EvidenceGradingResult

_SOURCE_TYPES: tuple[tuple[tuple[str, ...], EvidenceSourceCategory], ...] = (
    (("postmortem", "historical", "incident_report"), "historical_incident"),
    (("runbook", "playbook"), "runbook"),
    (("application_log", "app_log", "logs", "log"), "application_log"),
    (("deployment", "release_record", "rollout"), "deployment_record"),
    (("configuration", "config", "manifest", "values"), "configuration"),
)
_FAILURE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("HTTP 5xx", re.compile(r"\bHTTP\s*5\d\d\b|\b5xx\b", re.IGNORECASE)),
    ("CrashLoopBackOff", re.compile(r"\bCrashLoopBackOff\b", re.IGNORECASE)),
    (
        "connection pool exhaustion",
        re.compile(r"connection\s+pool\s+(?:exhaust(?:ed|ion)|limit)", re.IGNORECASE),
    ),
    ("scrape failure", re.compile(r"\bscrape\s+(?:failures?|errors?)\b", re.IGNORECASE)),
    (
        "incorrect metrics",
        re.compile(r"\b(?:incorrect|wrong|missing)\s+(?:service\s+)?metrics?\b", re.IGNORECASE),
    ),
    ("timeout", re.compile(r"\btimeouts?\b|\btimed out\b", re.IGNORECASE)),
)
_DEPLOYMENT_LANGUAGE = re.compile(
    r"\b(?:deploy(?:ment|ed)?|rollout|release)\b", re.IGNORECASE
)


def _evidence_id(item: RetrievalResult) -> str:
    return item.chunk_id or item.point_id


def _source_category(item: RetrievalResult) -> EvidenceSourceCategory:
    metadata = " ".join(
        value.casefold()
        for value in (item.document_type, item.source_name, item.source_type)
        if isinstance(value, str)
    )
    for keywords, category in _SOURCE_TYPES:
        if any(keyword in metadata for keyword in keywords):
            return category
    return "other" if metadata else "unknown"


def _normalized(values: list[str | None]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if isinstance(value, str) and value.strip():
            trimmed = value.strip()
            key = trimmed.casefold()
            if key not in seen:
                result.append(trimmed)
                seen.add(key)
    return result


def _group_by_value(
    evidence: list[RetrievalResult],
    *,
    kind: str,
    values_for_item,
    explanation: str,
) -> list[EvidenceCorrelation]:
    groups: dict[str, list[RetrievalResult]] = defaultdict(list)
    display_values: dict[str, str] = {}
    for item in evidence:
        for value in values_for_item(item):
            key = value.casefold()
            if all(_evidence_id(existing) != _evidence_id(item) for existing in groups[key]):
                groups[key].append(item)
                display_values.setdefault(key, value)
    return [
        EvidenceCorrelation(
            kind=kind,
            value=display_values[key],
            evidence_ids=[_evidence_id(item) for item in items],
            source_categories=sorted({_source_category(item) for item in items}),
            explanation=explanation,
        )
        for key, items in sorted(groups.items())
        if len(items) > 1
    ]


def _correlations(evidence: list[RetrievalResult]) -> list[EvidenceCorrelation]:
    correlations: list[EvidenceCorrelation] = []
    for attribute, kind in (
        ("service", "shared_service"),
        ("component", "shared_component"),
        ("version", "shared_version"),
    ):
        correlations.extend(
            _group_by_value(
                evidence,
                kind=kind,
                values_for_item=lambda item, field=attribute: _normalized([getattr(item, field)]),
                explanation=(
                    f"Evidence items record the same {attribute}; "
                    "this is contextual association only."
                ),
            )
        )

    correlations.extend(
        _group_by_value(
            evidence,
            kind="shared_symptom",
            values_for_item=lambda item: [
                match.group(0).strip() for match in _FAILURE_PATTERNS[0][1].finditer(item.text)
            ],
            explanation="Evidence text contains the same explicit symptom phrase.",
        )
    )
    for label, pattern in _FAILURE_PATTERNS[1:]:
        correlations.extend(
            _group_by_value(
                evidence,
                kind="failure_pattern",
                values_for_item=lambda item, match_pattern=pattern, name=label: (
                    [name] if match_pattern.search(item.text) else []
                ),
                explanation="Evidence text explicitly mentions the same failure pattern.",
            )
        )

    deployment_records = [
        item
        for item in evidence
        if _source_category(item) == "deployment_record"
        and _DEPLOYMENT_LANGUAGE.search(item.text)
    ]
    for deployment in deployment_records:
        peers = [
            item
            for item in evidence
            if item is not deployment
            and (
                (
                    deployment.service
                    and item.service
                    and deployment.service.casefold() == item.service.casefold()
                )
                or (
                    deployment.version
                    and item.version
                    and deployment.version.casefold() == item.version.casefold()
                )
            )
        ]
        for peer in peers:
            correlations.append(
                EvidenceCorrelation(
                    kind="deployment_relationship",
                    value=deployment.service or deployment.version or "shared deployment context",
                    evidence_ids=[_evidence_id(deployment), _evidence_id(peer)],
                    source_categories=sorted(
                        {_source_category(deployment), _source_category(peer)}
                    ),
                    explanation=(
                        "Evidence shares service or version metadata with a deployment record; "
                        "temporal and causal relationships are not established."
                    ),
                )
            )
    return correlations


def _grade_index(grading: EvidenceGradingResult | None) -> dict[str, EvidenceGrade]:
    if grading is None:
        return {}
    index: dict[str, EvidenceGrade] = {}
    for grade in grading.grades:
        index[grade.evidence_id] = grade
        index[_evidence_id(grade.retrieved_evidence)] = grade
        index[grade.retrieved_evidence.point_id] = grade
    return index


def correlate_selected_evidence(state: IncidentWorkflowState) -> IncidentWorkflowState:
    """Correlate selected evidence and return a partial graph-state update."""

    query = state.get("original_incident_query")
    query = query if isinstance(query, str) else ""
    selected = state.get("selected_evidence", [])
    if isinstance(selected, (str, bytes)) or not isinstance(selected, list):
        selected = []
    evidence = [item for item in selected if isinstance(item, RetrievalResult)]
    grading = state.get("evidence_grading")
    if not isinstance(grading, EvidenceGradingResult):
        grading = None

    grades = _grade_index(grading)
    conflict_ids = set(grading.conflicting_evidence_ids if grading else [])
    outdated_ids = set(grading.outdated_evidence_ids if grading else [])
    supporting: list[CorrelatedEvidence] = []
    conflicting: list[CorrelatedEvidence] = []
    outdated: list[CorrelatedEvidence] = []
    for item in evidence:
        evidence_id = _evidence_id(item)
        grade = grades.get(evidence_id) or grades.get(item.point_id)
        reasons = list(grade.reasons) if grade else []
        conflict = evidence_id in conflict_ids or item.point_id in conflict_ids
        if grade:
            conflict = conflict or bool(grade.conflicting_evidence_ids)
        is_outdated = evidence_id in outdated_ids or item.point_id in outdated_ids
        if grade:
            is_outdated = is_outdated or grade.freshness.classification == "potentially_outdated"
        if conflict:
            conflicting.append(
                CorrelatedEvidence(
                    evidence_id=evidence_id,
                    role="conflicting",
                    source_category=_source_category(item),
                    evidence=item,
                    reasons=reasons,
                )
            )
        if is_outdated:
            outdated.append(
                CorrelatedEvidence(
                    evidence_id=evidence_id,
                    role="outdated",
                    source_category=_source_category(item),
                    evidence=item,
                    reasons=reasons,
                )
            )
        if (
            grade
            and grade.overall_classification == "sufficient"
            and not conflict
            and not is_outdated
        ):
            supporting.append(
                CorrelatedEvidence(
                    evidence_id=evidence_id,
                    role="supporting",
                    source_category=_source_category(item),
                    evidence=item,
                    reasons=reasons,
                )
            )

    gaps: list[str] = []
    if not evidence:
        gaps.append("No selected evidence is available for correlation.")
    if grading is None:
        gaps.append(
            "Evidence grading is unavailable; support, conflict, and freshness are unclassified."
        )
    categories = {_source_category(item) for item in evidence}
    for category, label in (
        ("historical_incident", "historical incident"),
        ("runbook", "runbook"),
        ("application_log", "application log"),
        ("deployment_record", "deployment record"),
        ("configuration", "configuration"),
    ):
        if evidence and category not in categories:
            gaps.append(f"No {label} evidence is present in the selected evidence set.")
    if evidence and all(not item.service for item in evidence):
        gaps.append("Service metadata is unavailable across selected evidence.")
    if evidence and all(not item.component for item in evidence):
        gaps.append("Component metadata is unavailable across selected evidence.")

    result = EvidenceCorrelationResult(
        original_incident_query=query,
        correlations=_correlations(evidence),
        supporting_evidence=supporting,
        conflicting_evidence=conflicting,
        outdated_evidence=outdated,
        investigation_gaps=gaps,
    )
    return IncidentWorkflowState(evidence_correlation=result)
