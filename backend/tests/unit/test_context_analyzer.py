"""Focused tests for conservative incident-query context extraction."""

import pytest
from app.graph.state import create_initial_workflow_state
from app.schemas.context_analysis import IncidentContextAnalysis
from app.services.context_analyzer import analyze_incident_context


def test_extracts_complete_explicit_context_without_changing_query() -> None:
    query = (
        "  Deployment v3.14.2: service: billing-api in production, "
        "component: database connection pool, HTTP 500 responses and timeouts.  "
    )

    result = analyze_incident_context(query)

    assert result == IncidentContextAnalysis(
        original_incident_query=query,
        service="billing-api",
        component="database connection pool",
        environment="production",
        version="3.14.2",
        symptoms=["HTTP 500", "timeouts"],
    )


def test_partial_description_leaves_unmentioned_fields_unknown() -> None:
    result = analyze_incident_context("payments-api returns HTTP 500")

    assert result.service == "payments-api"
    assert result.component is None
    assert result.environment is None
    assert result.version is None
    assert result.symptoms == ["HTTP 500"]


def test_inc002_query_extracts_connection_pool_exhaustion_symptom() -> None:
    query = (
        "The order processing worker is failing requests because its database connection "
        "pool appears exhausted. What should I check?"
    )

    result = analyze_incident_context(query)

    assert "database connection pool appears exhausted" in result.symptoms


def test_preserves_compound_service_name_before_api_suffix() -> None:
    result = analyze_incident_context(
        "The billing payment API is returning HTTP 500 after release."
    )

    assert result.service == "billing payment API"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Component: database connection pool", "database connection pool"),
        ("Component: connection pool", "connection pool"),
        ("Component: PostgreSQL connection pool", "PostgreSQL connection pool"),
        (
            "Component: database connection pool. The database connection pool is saturated.",
            "database connection pool",
        ),
    ],
)
def test_component_extraction_prefers_longest_overlapping_phrase(
    query: str, expected: str
) -> None:
    assert analyze_incident_context(query).component == expected


def test_distinct_component_mentions_remain_ambiguous() -> None:
    result = analyze_incident_context(
        "Component: database connection pool and API gateway both show errors."
    )

    assert result.component is None


def test_descriptive_service_quality_phrase_is_not_extracted_as_service() -> None:
    result = analyze_incident_context("The incomplete or incorrect service caused errors.")

    assert result.service is None


def test_service_extraction_skips_prepositional_lead_in() -> None:
    result = analyze_incident_context(
        "Investigate errors for the catalog API after its configuration change."
    )

    assert result.service == "catalog API"


def test_service_extraction_skips_prepositional_lead_in_before_notification() -> None:
    result = analyze_incident_context(
        "Review scrape failures from the notification service in production."
    )

    assert result.service == "notification service"


def test_ambiguous_service_or_environment_remains_unknown() -> None:
    result = analyze_incident_context(
        "payments-api and catalog-api return HTTP 503 in production and staging"
    )

    assert result.service is None
    assert result.environment is None
    assert result.version is None
    assert result.component is None
    assert result.symptoms == ["HTTP 503"]


def test_generic_service_reference_is_not_mistaken_for_service_name() -> None:
    result = analyze_incident_context("The service is failing in production")

    assert result.service is None
    assert result.environment == "production"
    assert result.symptoms == ["failing"]


def test_overlapping_symptom_phrase_is_not_duplicated() -> None:
    result = analyze_incident_context("Prometheus is failing to scrape metrics")

    assert result.symptoms == ["failing to scrape"]


def test_empty_description_produces_empty_context_without_inference() -> None:
    result = analyze_incident_context("")

    assert result.original_incident_query == ""
    assert result.service is None
    assert result.component is None
    assert result.environment is None
    assert result.version is None
    assert result.symptoms == []


def test_context_analysis_is_typed_and_can_be_stored_in_shared_state() -> None:
    query = "catalog-api is in CrashLoopBackOff"
    state = create_initial_workflow_state(query)
    analysis = analyze_incident_context(query)

    state["context_analysis"] = analysis

    assert isinstance(state["context_analysis"], IncidentContextAnalysis)
    assert state["original_incident_query"] == query
    assert state["context_analysis"].symptoms == ["CrashLoopBackOff"]


def test_non_string_query_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be a string"):
        analyze_incident_context(None)
