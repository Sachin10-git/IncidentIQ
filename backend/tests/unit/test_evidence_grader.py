"""Focused tests for deterministic, explainable evidence grading."""

from datetime import datetime, timezone

import pytest
from app.graph.evidence_grader import grade_reranked_evidence
from app.graph.routing import EVIDENCE_CORRELATION, QUERY_REWRITE, route_after_grading
from app.graph.state import create_initial_workflow_state
from app.retrieval.component_normalization import normalize_component
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.context_analysis import IncidentContextAnalysis
from app.schemas.evidence_grading import EvidenceGrade
from app.schemas.prompt import IncidentContext
from app.services.context_analyzer import analyze_incident_context


def evidence(
    chunk_id: str,
    text: str,
    *,
    rank: int = 1,
    service: str | None = "payments-api",
    component: str | None = "api",
    environment: str | None = "production",
    version: str | None = None,
    source_type: str | None = "synthetic",
    payload: dict | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        score=0.88 - rank / 100,
        point_id=f"point-{chunk_id}",
        payload=payload or {},
        document_id=f"doc-{chunk_id}",
        chunk_id=chunk_id,
        source_type=source_type,
        service=service,
        component=component,
        environment=environment,
        text=text,
        source_name="Synthetic incident evidence",
        source_url=f"https://example.test/{chunk_id}",
        version=version,
        document_type="incident_report",
        scenario_id="INC-001",
        reranker_score=0.7,
        reranked_rank=rank,
    )


def make_state(
    query: str,
    evidence_items: list[RetrievalResult],
    *,
    context: IncidentContext | None = None,
    service: str | None = "payments-api",
    component: str | None = "api",
    environment: str | None = "production",
    version: str | None = None,
    symptoms: list[str] | None = None,
):
    state = create_initial_workflow_state(
        query,
        incident_context=context,
        incident_symptoms=symptoms or [],
    )
    state["context_analysis"] = IncidentContextAnalysis(
        original_incident_query=query,
        service=service,
        component=component,
        environment=environment,
        version=version,
        symptoms=symptoms or [],
    )
    state["reranked_evidence"] = evidence_items
    return state


def test_grades_relevance_freshness_service_component_and_quality() -> None:
    query = "payments-api HTTP 500 timeout"
    item = evidence(
        "chunk-current",
        "payments-api HTTP 500 timeout; inspect PAYMENT_RETRY_COUNT=3 for version 3.2.0.",
        version="3.2.0",
    )
    state = make_state(
        query,
        [item],
        version="3.2.0",
        symptoms=["HTTP 500", "timeout"],
    )

    update = grade_reranked_evidence(state)
    grade = update["evidence_grades"][0]

    assert isinstance(grade, EvidenceGrade)
    assert grade.retrieved_evidence == item
    assert grade.evidence_id == "chunk-current"
    assert grade.relevance.classification == "strong"
    assert grade.relevance.score is not None and grade.relevance.score > 0.5
    assert {"500", "payments", "timeout"}.issubset(grade.relevance.matched_terms)
    assert grade.freshness.classification == "current"
    assert grade.freshness.basis == "version"
    assert grade.service_component_match.classification == "match"
    assert grade.service_component_match.service.classification == "match"
    assert grade.service_component_match.component.classification == "match"
    assert grade.quality.classification == "strong"
    assert grade.quality.specificity is True
    assert grade.quality.actionability is True
    assert "no source reliability is inferred" in grade.quality.reason
    assert grade.overall_classification == "sufficient"
    assert update["grading_status"] == "succeeded"


def test_inc002_query_and_database_evidence_get_strong_relevance() -> None:
    query = (
        "The order processing worker is failing requests because its database connection "
        "pool appears exhausted. What should I check?"
    )
    analysis = analyze_incident_context(query)
    item = evidence(
        "inc002-database",
        "Order processing worker PostgreSQL connection pool appears exhausted. "
        "PostgreSQL reports too many active sessions; max_connections=80, "
        "active_sessions=80, idle_sessions=0, connection_wait_timeout_count=1240. "
        "The database is saturated by application-held sessions, not slow SQL or CPU exhaustion.",
        service="commerce-order-worker",
        component="PostgreSQL connection pool",
    )
    state = make_state(
        query,
        [item],
        service="commerce-order-worker",
        component="PostgreSQL connection pool",
        symptoms=analysis.symptoms,
    )

    update = grade_reranked_evidence(state)
    relevance = update["evidence_grades"][0].relevance

    assert "database connection pool appears exhausted" in analysis.symptoms
    assert relevance.classification == "strong"
    assert relevance.score == pytest.approx((8 / 13 + 5 / 6) / 2)
    assert {"connection", "pool", "connection_pool_exhaustion"}.issubset(
        relevance.matched_terms
    )


def test_inc002_connection_exhaustion_wording_matches_pool_symptom() -> None:
    query = (
        "The order processing worker is failing requests because its database connection "
        "pool appears exhausted. What should I check?"
    )
    analysis = analyze_incident_context(query)
    item = evidence(
        "inc002-runbook",
        "Database pool exhaustion runbook. Service: commerce-order-worker. "
        "Component: PostgreSQL connection pool. Before scaling, inspect versions 2.8.0 "
        "and newer for unclosed connections; increase max_connections only for isolated "
        "capacity failure.",
        service="commerce-order-worker",
        component="PostgreSQL connection pool",
        version="2.7.0",
    )
    state = make_state(
        query,
        [item],
        service=analysis.service,
        component=analysis.component,
        symptoms=analysis.symptoms,
    )

    relevance = grade_reranked_evidence(state)["evidence_grades"][0].relevance

    assert relevance.classification == "strong"
    assert relevance.score == pytest.approx((6 / 13 + 4 / 6) / 2)
    assert "connection_pool_exhaustion" in relevance.matched_terms


@pytest.mark.parametrize("status_code", [500, 504])
def test_inc006_http_5xx_symptom_matches_concrete_status(status_code: int) -> None:
    query = (
        "Two microservices show similar HTTP 5xx symptoms, but I suspect their underlying "
        "causes may differ. What evidence should I compare?"
    )
    analysis = analyze_incident_context(query)
    item = evidence(
        f"inc006-http-{status_code}",
        f"identity-session-api returned HTTP {status_code} from identity-vault after "
        "a dependency timeout configuration change.",
        service="identity-session-api",
        component="identity provider dependency",
    )
    state = make_state(
        query,
        [item],
        service="identity-session-api",
        component="identity provider dependency",
        symptoms=analysis.symptoms,
    )

    relevance = grade_reranked_evidence(state)["evidence_grades"][0].relevance

    assert "5xx" in analysis.symptoms
    assert relevance.classification == "strong"
    assert "5xx" in relevance.matched_terms


def test_http_5xx_family_does_not_match_unrelated_http_4xx_symptom() -> None:
    query = "HTTP 5xx"
    analysis = analyze_incident_context(query)
    item = evidence(
        "unrelated-http-404",
        "The endpoint returned HTTP 404 because the requested resource was missing.",
    )
    state = make_state(query, [item], symptoms=analysis.symptoms)

    relevance = grade_reranked_evidence(state)["evidence_grades"][0].relevance

    assert relevance.classification == "partial"
    assert relevance.score == pytest.approx(0.25)
    assert "5xx" not in relevance.matched_terms


def test_inc006_http_5xx_relevance_does_not_override_service_mismatch() -> None:
    query = (
        "Two microservices show similar HTTP 5xx symptoms, but I suspect their underlying "
        "causes may differ. What evidence should I compare?"
    )
    analysis = analyze_incident_context(query)
    item = evidence(
        "inc006-wrong-service",
        "profile-sync-api returned HTTP 504 from profile-cache after a dependency timeout.",
        service="profile-sync-api",
        component="profile cache dependency",
    )
    state = make_state(
        query,
        [item],
        service="identity-session-api",
        component="identity provider dependency",
        symptoms=analysis.symptoms,
    )

    grade = grade_reranked_evidence(state)["evidence_grades"][0]

    assert grade.relevance.classification == "strong"
    assert grade.service_component_match.service.classification == "mismatch"
    assert grade.service_component_match.component.classification == "mismatch"
    assert grade.overall_classification == "ambiguous"


def test_freshness_is_unknown_when_comparison_metadata_is_missing() -> None:
    item = evidence("chunk-unknown", "payments-api HTTP 500 timeout", version=None)
    state = make_state("payments-api HTTP 500 timeout", [item], version="3.2.0")

    update = grade_reranked_evidence(state)
    freshness = update["evidence_grades"][0].freshness

    assert freshness.classification == "unknown"
    assert freshness.basis == "none"
    assert update["outdated_evidence_ids"] == []


def test_older_version_is_marked_potentially_outdated() -> None:
    item = evidence("chunk-old-version", "payments-api HTTP 500 timeout", version="3.1.0")
    state = make_state("payments-api HTTP 500 timeout", [item], version="3.2.0")

    update = grade_reranked_evidence(state)

    assert update["evidence_grades"][0].freshness.classification == "potentially_outdated"
    assert update["outdated_evidence_ids"] == ["chunk-old-version"]
    assert update["evidence_grading"].overall_classification == "ambiguous"
    assert any("chunk-old-version" in reason for reason in update["evidence_grading"].reasons)


def test_sufficient_current_evidence_is_not_vetoed_by_outdated_evidence() -> None:
    query = "payments-api HTTP 500 timeout"
    current = evidence(
        "chunk-current",
        "payments-api HTTP 500 timeout; inspect PAYMENT_RETRY_COUNT=3",
        version="3.2.0",
    )
    stale = evidence(
        "chunk-outdated",
        "payments-api HTTP 500 timeout; inspect the older release logs",
        rank=2,
        version="3.1.0",
    )

    update = grade_reranked_evidence(
        make_state(query, [current, stale], version="3.2.0")
    )

    assert update["evidence_grades"][0].overall_classification == "sufficient"
    assert update["evidence_grades"][1].freshness.classification == "potentially_outdated"
    assert update["outdated_evidence_ids"] == ["chunk-outdated"]
    assert update["evidence_grading"].overall_classification == "sufficient"
    assert any("chunk-outdated" in reason for reason in update["evidence_grading"].reasons)


def test_sufficient_matching_evidence_is_not_vetoed_by_other_service() -> None:
    query = "payments-api HTTP 500 timeout"
    matching = evidence(
        "chunk-payments",
        "payments-api HTTP 500 timeout; inspect PAYMENT_RETRY_COUNT=3",
    )
    other_service = evidence(
        "chunk-orders",
        "payments-api HTTP 500 timeout; inspect ORDER_RETRY_COUNT=3",
        rank=2,
        service="orders-api",
    )

    update = grade_reranked_evidence(make_state(query, [matching, other_service]))

    assert update["evidence_grades"][0].overall_classification == "sufficient"
    assert update["evidence_grades"][1].service_component_match.service.classification == "mismatch"
    assert update["evidence_grading"].overall_classification == "sufficient"
    assert any("chunk-orders" in reason for reason in update["evidence_grading"].reasons)


def test_older_source_timestamp_is_potentially_outdated() -> None:
    item = evidence(
        "chunk-old-time",
        "payments-api HTTP 500 timeout",
        payload={"updated_at": "2024-01-01T00:00:00Z"},
    )
    context = IncidentContext(
        service="payments-api",
        incident_timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )
    state = make_state("payments-api HTTP 500 timeout", [item], context=context)

    update = grade_reranked_evidence(state)

    assert update["evidence_grades"][0].freshness.classification == "potentially_outdated"
    assert update["evidence_grades"][0].freshness.basis == "timestamp"


def test_explicit_same_key_conflicting_values_are_flagged() -> None:
    left = evidence(
        "chunk-setting-a",
        "payments-api HTTP 500 timeout; CACHE_TTL_SECONDS=300",
        version="3.2.0",
    )
    right = evidence(
        "chunk-setting-b",
        "payments-api HTTP 500 timeout; CACHE_TTL_SECONDS=-1",
        rank=2,
        version="3.2.0",
    )
    state = make_state("payments-api HTTP 500 timeout CACHE_TTL_SECONDS", [left, right])

    update = grade_reranked_evidence(state)

    assert update["conflicting_evidence_ids"] == ["chunk-setting-a", "chunk-setting-b"]
    assert update["evidence_grading"].overall_classification == "ambiguous"
    assert update["evidence_grades"][0].conflicting_evidence_ids == ["chunk-setting-b"]


def test_different_content_without_explicit_contradiction_is_not_a_conflict() -> None:
    left = evidence("chunk-a", "payments-api HTTP 500 timeout occurred")
    right = evidence("chunk-b", "payments-api database pool metrics are normal", rank=2)

    update = grade_reranked_evidence(
        make_state("payments-api HTTP 500 timeout", [left, right])
    )

    assert update["conflicting_evidence_ids"] == []


def test_explicit_mismatch_makes_relevant_evidence_ambiguous() -> None:
    item = evidence(
        "chunk-wrong-service",
        "payments-api HTTP 500 timeout; inspect PAYMENT_RETRY_COUNT=3",
        service="orders-api",
    )

    update = grade_reranked_evidence(
        make_state("payments-api HTTP 500 timeout", [item])
    )

    assert update["evidence_grades"][0].service_component_match.service.classification == "mismatch"
    assert update["evidence_grading"].overall_classification == "ambiguous"


def test_compound_service_matches_qdrant_hyphenated_service_name() -> None:
    query = "The billing payment API returns HTTP 500 after release"
    analysis = analyze_incident_context(query)
    item = evidence(
        "chunk-billing-api",
        "billing payment API returns HTTP 500 after release; inspect PAYMENT_RETRY_COUNT=3",
        service="billing-payment-api",
    )
    state = make_state(query, [item], service=analysis.service)

    update = grade_reranked_evidence(state)

    assert analysis.service == "billing payment API"
    assert update["evidence_grades"][0].service_component_match.service.classification == "match"
    assert update["evidence_grading"].overall_classification == "sufficient"


def test_compound_service_normalization_keeps_real_mismatch() -> None:
    query = "The billing payment API returns HTTP 500 after release"
    analysis = analyze_incident_context(query)
    item = evidence(
        "chunk-orders-api",
        "billing payment API returns HTTP 500 after release; inspect PAYMENT_RETRY_COUNT=3",
        service="orders-api",
    )
    state = make_state(query, [item], service=analysis.service)

    update = grade_reranked_evidence(state)

    assert update["evidence_grades"][0].service_component_match.service.classification == "mismatch"
    assert update["evidence_grading"].overall_classification == "ambiguous"


@pytest.mark.parametrize(
    ("service_phrase", "metadata_service"),
    [
        ("order processing worker", "commerce-order-worker"),
        ("catalog API", "retail-catalog-api"),
        ("notification service", "communication-notifier"),
    ],
)
def test_confirmed_scenario_service_aliases_match_without_rewriting_context(
    service_phrase: str, metadata_service: str
) -> None:
    query = f"The {service_phrase} returns HTTP 500 after deployment."
    analysis = analyze_incident_context(query)
    item = evidence(
        f"chunk-{metadata_service}",
        f"{service_phrase} returns HTTP 500; inspect RETRY_COUNT=3",
        service=metadata_service,
    )
    state = make_state(query, [item], service=analysis.service)

    update = grade_reranked_evidence(state)

    service_assessment = update["evidence_grades"][0].service_component_match.service
    assert analysis.service == service_phrase
    assert service_assessment.classification == "match"
    assert service_assessment.expected == service_phrase
    assert service_assessment.observed == metadata_service
    assert update["evidence_grading"].overall_classification == "sufficient"
    routing_state = {
        **state,
        "evidence_grading": update["evidence_grading"],
        "grading_status": update["grading_status"],
        "correction_count": 0,
    }
    assert route_after_grading(routing_state) == EVIDENCE_CORRELATION


@pytest.mark.parametrize(
    ("context_component", "metadata_component"),
    [
        ("database connection pool", "connection pool"),
        ("database connection pool", "PostgreSQL connection pool"),
    ],
)
def test_confirmed_connection_pool_component_aliases_match(
    context_component: str, metadata_component: str
) -> None:
    item = evidence(
        "chunk-pool-alias",
        "payments-api HTTP 500 timeout; inspect POOL_SIZE=20",
        component=metadata_component,
    )
    state = make_state(
        "payments-api HTTP 500 timeout",
        [item],
        component=context_component,
    )

    update = grade_reranked_evidence(state)

    component = update["evidence_grades"][0].service_component_match.component
    assert component.classification == "match"
    assert component.expected == context_component
    assert component.observed == metadata_component
    assert update["evidence_grading"].overall_classification == "sufficient"


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("connection pool", "database connection pool"),
        ("database connection pool", "PostgreSQL connection pool"),
        ("PostgreSQL connection pool", "database connection pool"),
        ("PostgreSQL connection pool", "connection pool"),
    ],
)
def test_shared_component_normalization_is_bidirectional(left: str, right: str) -> None:
    assert normalize_component(left) == normalize_component(right)


def test_unknown_component_names_remain_distinct() -> None:
    assert normalize_component("request handler") != normalize_component("connection pool")


def test_aliases_do_not_match_a_genuinely_different_service_or_component() -> None:
    query = "The order processing worker returns HTTP 500 after deployment."
    analysis = analyze_incident_context(query)
    item = evidence(
        "chunk-unrelated-service",
        "The order processing worker returns HTTP 500; inspect RETRY_COUNT=3",
        service="invoice-processing-worker",
        component="response serializer",
    )
    state = make_state(
        query,
        [item],
        service=analysis.service,
        component="database connection pool",
    )

    update = grade_reranked_evidence(state)
    grade = update["evidence_grades"][0]

    assert grade.service_component_match.service.classification == "mismatch"
    assert grade.service_component_match.component.classification == "mismatch"
    assert update["evidence_grading"].overall_classification == "ambiguous"
    routing_state = {
        **state,
        "evidence_grading": update["evidence_grading"],
        "grading_status": update["grading_status"],
        "correction_count": 0,
    }
    assert route_after_grading(routing_state) == QUERY_REWRITE


def test_only_relevant_cross_service_mismatch_remains_ambiguous() -> None:
    item = evidence(
        "chunk-cross-service-only",
        "payments-api HTTP 500 timeout; inspect PAYMENT_RETRY_COUNT=3",
        service="orders-api",
    )

    update = grade_reranked_evidence(
        make_state("payments-api HTTP 500 timeout", [item])
    )

    assert update["evidence_grades"][0].overall_classification == "ambiguous"
    assert update["evidence_grading"].overall_classification == "ambiguous"
    assert any(
        "chunk-cross-service-only" in reason
        for reason in update["evidence_grading"].reasons
    )


def test_explicit_conflict_overrides_an_independent_sufficient_item() -> None:
    query = "payments-api HTTP 500 timeout"
    sufficient = evidence(
        "chunk-independent",
        "payments-api HTTP 500 timeout; inspect the request trace",
        rank=1,
    )
    conflict_a = evidence(
        "chunk-conflict-a",
        "payments-api HTTP 500 timeout; CACHE_TTL_SECONDS=300",
        rank=2,
    )
    conflict_b = evidence(
        "chunk-conflict-b",
        "payments-api HTTP 500 timeout; CACHE_TTL_SECONDS=-1",
        rank=3,
    )

    update = grade_reranked_evidence(
        make_state(query, [sufficient, conflict_a, conflict_b])
    )

    assert update["evidence_grades"][0].overall_classification == "sufficient"
    assert update["conflicting_evidence_ids"] == ["chunk-conflict-a", "chunk-conflict-b"]
    assert update["evidence_grading"].overall_classification == "ambiguous"


def test_unrelated_evidence_is_classified_insufficient() -> None:
    item = evidence("chunk-unrelated", "network partition in storage cluster")

    update = grade_reranked_evidence(
        make_state("payments-api HTTP 500 timeout", [item])
    )

    assert update["evidence_grades"][0].overall_classification == "insufficient"
    assert update["evidence_grading"].overall_classification == "insufficient"


def test_empty_evidence_returns_insufficient_result_without_failure() -> None:
    update = grade_reranked_evidence(make_state("payments-api HTTP 500", []))

    assert update["grading_status"] == "empty"
    assert update["evidence_grades"] == []
    assert update["evidence_grading"].overall_classification == "insufficient"
    assert update["grading_history"][0]["status"] == "empty"


def test_grading_history_appends_one_attempt_without_replacing_prior_attempts() -> None:
    state = make_state("payments-api HTTP 500", [evidence("chunk-one", "payments-api HTTP 500")])
    previous = {
        "attempt": 1,
        "grades": [],
        "overall_classification": "insufficient",
        "conflicting_evidence_ids": [],
        "outdated_evidence_ids": [],
        "status": "empty",
        "error_message": None,
    }
    state["grading_history"] = [previous]

    update = grade_reranked_evidence(state)

    appended = state["grading_history"] + update["grading_history"]
    assert [attempt["attempt"] for attempt in appended] == [1, 2]
    assert appended[0] is previous
    assert update["grading_history"][0]["status"] == "succeeded"


def test_invalid_reranked_state_fails_without_fabricating_grades() -> None:
    state = make_state("payments-api HTTP 500", [])
    state["reranked_evidence"] = ["not a RetrievalResult"]

    update = grade_reranked_evidence(state)

    assert update["grading_status"] == "failed"
    assert update["evidence_grades"] == []
    assert update["evidence_grading"] is None
    assert update["grading_history"][0]["status"] == "failed"
