"""Conservative, provider-independent context extraction from incident text."""

import re

from app.schemas.context_analysis import IncidentContextAnalysis

_SERVICE_NAME_LEAD_INS = (
    "a|an|the|this|that|these|those|affected|application|production|prod|staging|stage|"
    "development|dev|new|same|latest|incomplete|incorrect|for|from|in|on|at|of|by|to|with|after|before|since|"
    "during|into|onto|about|around|across|under|over|within|without"
)
_SERVICE_NAME_WORD = rf"(?!(?:{_SERVICE_NAME_LEAD_INS})\b)[A-Za-z][\w-]*"

_SERVICE_PATTERNS = (
    re.compile(r"\b(?:service|svc)\s*[:=]\s*([\w][\w.-]*)", re.IGNORECASE),
    re.compile(r"\b([\w][\w.-]*(?:-api|-service|-worker))\b", re.IGNORECASE),
    re.compile(
        rf"\b(({_SERVICE_NAME_WORD})"
        rf"(?:\s+(?!(?:service|api|worker)\b){_SERVICE_NAME_WORD}){{0,2}}"
        r"\s+(?:service|api|worker))\b",
        re.IGNORECASE,
    ),
)
_COMPONENT_PATTERNS = (
    re.compile(
        r"\bcomponent\s*[:=]\s*([\w][\w ./-]*?)"
        r"(?=\s+(?:and|with|because|after|before|since)\b|[,;.!?]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(database connection pool|connection pool|api gateway|ingress controller|"
        r"metrics exporter|scrape target|dashboard panel)\b",
        re.IGNORECASE,
    ),
)
_ENVIRONMENT_PATTERN = re.compile(
    r"\b(production|prod|staging|stage|preproduction|pre-prod|development|dev|"
    r"testing|test|qa|local)\b",
    re.IGNORECASE,
)
_VERSION_PATTERNS = (
    re.compile(
        r"\b(?:version|release|deployment|deployed)\s*(?:version\s*)?[:=]?\s*"
        r"v?(\d+(?:\.\d+){1,3}(?:[-+][\w.-]+)?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bv(\d+\.\d+(?:\.\d+){0,2}(?:[-+][\w.-]+)?)\b", re.IGNORECASE),
)
_SYMPTOM_PATTERNS = (
    re.compile(r"\bHTTP\s*5\d{2}\b", re.IGNORECASE),
    re.compile(r"\b[45]xx\b", re.IGNORECASE),
    re.compile(r"\bCrashLoopBackOff\b", re.IGNORECASE),
    re.compile(
        r"\b(?:database\s+)?connection pool\s+(?:appears\s+)?(?:exhaustion|exhausted)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:failing to scrape|scrape failures?|scrape errors?)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:timed out|timeouts?|unavailable|degraded|restarts?|latency)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:incorrect|missing|incomplete)\s+(?:service\s+)?metrics?\b", re.IGNORECASE),
    re.compile(r"\b(?:errors?|failures?|failing|failed)\b", re.IGNORECASE),
)


def _normalized(value: str) -> str:
    """Normalize case and separators only for duplicate detection."""

    return re.sub(r"[\s_-]+", " ", value.casefold()).strip()


def _unique_match(patterns: tuple[re.Pattern[str], ...], query: str) -> str | None:
    """Return one distinct observed value, or None when absent or ambiguous."""

    candidates: list[str] = []
    seen: set[str] = set()
    for pattern in patterns:
        for match in pattern.finditer(query):
            value = match.group(1).strip()
            normalized = _normalized(value)
            if normalized and normalized not in seen:
                seen.add(normalized)
                candidates.append(value)
    return candidates[0] if len(candidates) == 1 else None


def _unique_component_match(query: str) -> str | None:
    """Prefer the longest component phrase when matches contain one another."""

    matches: list[tuple[int, int, str]] = []
    for pattern in _COMPONENT_PATTERNS:
        matches.extend(
            (match.start(1), match.end(1), match.group(1).strip())
            for match in pattern.finditer(query)
        )

    selected: list[tuple[int, int, str]] = []
    for candidate in sorted(matches, key=lambda item: (-(item[1] - item[0]), item[0])):
        start, end, _value = candidate
        if any(outer_start <= start and end <= outer_end for outer_start, outer_end, _ in selected):
            continue
        selected.append(candidate)

    candidates: list[str] = []
    seen: set[str] = set()
    for _start, _end, value in sorted(selected, key=lambda item: item[0]):
        normalized = _normalized(value)
        if normalized and normalized not in seen:
            seen.add(normalized)
            candidates.append(value)
    return candidates[0] if len(candidates) == 1 else None


def _extract_symptoms(query: str) -> list[str]:
    """Return distinct symptom phrases actually present, in query order."""

    matches: list[tuple[int, int, str]] = []
    for pattern in _SYMPTOM_PATTERNS:
        matches.extend(
            (match.start(), match.end(), match.group(0).strip())
            for match in pattern.finditer(query)
        )
    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))

    symptoms: list[str] = []
    seen: set[str] = set()
    accepted_spans: list[tuple[int, int]] = []
    for start, end, phrase in matches:
        normalized = _normalized(phrase)
        overlaps_existing = any(
            start < accepted_end and end > accepted_start
            for accepted_start, accepted_end in accepted_spans
        )
        if normalized not in seen and not overlaps_existing:
            seen.add(normalized)
            symptoms.append(phrase)
            accepted_spans.append((start, end))
    return symptoms


def analyze_incident_context(original_incident_query: str) -> IncidentContextAnalysis:
    """Extract only explicit, unambiguous context from the original query.

    This deterministic analyzer does not call a model, retrieval service, or
    answer-generation provider. Empty descriptions produce an empty analysis;
    ambiguous fields remain ``None`` instead of choosing an arbitrary value.
    The original query is retained byte-for-byte as a Python string.
    """

    if not isinstance(original_incident_query, str):
        raise ValueError("original_incident_query must be a string.")

    query = original_incident_query
    return IncidentContextAnalysis(
        original_incident_query=original_incident_query,
        service=_unique_match(_SERVICE_PATTERNS, query),
        component=_unique_component_match(query),
        environment=_unique_match((_ENVIRONMENT_PATTERN,), query),
        version=_unique_match(_VERSION_PATTERNS, query),
        symptoms=_extract_symptoms(query),
    )
