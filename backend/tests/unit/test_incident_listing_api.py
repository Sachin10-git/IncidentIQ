"""Read-only incident listing API tests backed by isolated SQLite databases."""

import json
from datetime import UTC, datetime

import pytest
from app.api.v1.incidents import get_incident_repository
from app.db.sqlite import SQLiteDatabase
from app.main import app
from app.schemas.incident import IncidentSubmissionRequest
from app.services.incidents import IncidentRepository
from fastapi.testclient import TestClient


@pytest.fixture
def listing_context(tmp_path):
    database = SQLiteDatabase(f"sqlite:///{tmp_path / 'incident-listing.sqlite3'}")
    repository = IncidentRepository(database)
    app.dependency_overrides[get_incident_repository] = lambda: repository
    with TestClient(app) as client:
        yield client, repository, database
    app.dependency_overrides.pop(get_incident_repository, None)


def create_incident(
    repository: IncidentRepository,
    *,
    title: str,
    severity: str,
    service: str | None,
    environment: str = "production",
):
    return repository.create(
        IncidentSubmissionRequest(
            title=title,
            description=f"Details for {title}.",
            affected_service=service,
            environment=environment,
            severity=severity,
            additional_context={"private": "must not be returned"},
        )
    )


def set_creation_time(database: SQLiteDatabase, repository, incident_id: str, value: datetime):
    record = repository.get(incident_id).model_copy(update={"created_at": value})
    with database.transaction() as connection:
        connection.execute(
            "UPDATE incidents SET created_at = ?, record_json = ? WHERE incident_id = ?",
            (
                value.isoformat(),
                json.dumps(record.model_dump(mode="json"), sort_keys=True),
                incident_id,
            ),
        )


def test_listing_paginates_and_sorts_newest_first_with_stable_id_tie_breaker(
    listing_context,
) -> None:
    client, repository, database = listing_context
    records = [
        create_incident(
            repository,
            title=f"Incident {index}",
            severity="medium",
            service="orders-api",
        )
        for index in range(4)
    ]
    set_creation_time(
        database, repository, records[0].incident_id, datetime(2026, 1, 1, tzinfo=UTC)
    )
    set_creation_time(
        database, repository, records[1].incident_id, datetime(2026, 1, 3, tzinfo=UTC)
    )
    set_creation_time(
        database, repository, records[2].incident_id, datetime(2026, 1, 3, tzinfo=UTC)
    )
    set_creation_time(
        database, repository, records[3].incident_id, datetime(2026, 1, 2, tzinfo=UTC)
    )

    first_page = client.get("/api/incidents?page=1&page_size=2")
    second_page = client.get("/api/incidents?page=2&page_size=2")

    assert first_page.status_code == 200
    assert second_page.status_code == 200
    first = first_page.json()
    second = second_page.json()
    tie_ids = sorted([records[1].incident_id, records[2].incident_id])
    assert [item["incident_id"] for item in first["items"]] == [*tie_ids]
    assert [item["incident_id"] for item in second["items"]] == [
        records[3].incident_id,
        records[0].incident_id,
    ]
    assert first["page"] == 1
    assert first["page_size"] == 2
    assert first["total_count"] == 4
    assert first["total_pages"] == 2
    assert second["page"] == 2


def test_listing_filters_status_severity_and_exact_affected_service(listing_context) -> None:
    client, repository, _database = listing_context
    selected = create_incident(
        repository,
        title="Checkout failure",
        severity="high",
        service="checkout-api",
    )
    repository.update_status(selected.incident_id, "failed")
    create_incident(
        repository,
        title="Checkout lower severity",
        severity="low",
        service="checkout-api",
    )
    create_incident(
        repository,
        title="Different checkout service",
        severity="high",
        service="checkout-worker",
    )

    response = client.get(
        "/api/incidents?status=failed&severity=high&service=checkout-api"
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total_count"] == 1
    assert body["total_pages"] == 1
    assert [item["incident_id"] for item in body["items"]] == [selected.incident_id]
    summary = body["items"][0]
    assert summary["status"] == "failed"
    assert summary["severity"] == "high"
    assert summary["affected_service"] == "checkout-api"


def test_listing_returns_only_summary_fields(listing_context) -> None:
    client, repository, _database = listing_context
    create_incident(
        repository,
        title="Context omitted from list",
        severity="critical",
        service=None,
        environment="staging",
    )

    response = client.get("/api/incidents")

    assert response.status_code == 200
    item = response.json()["items"][0]
    assert set(item) == {
        "incident_id",
        "title",
        "affected_service",
        "environment",
        "severity",
        "status",
        "created_at",
    }
    assert item["affected_service"] is None
    assert item["environment"] == "staging"
    assert "must not be returned" not in response.text
    assert "description" not in item


def test_listing_empty_results_have_zero_pages(listing_context) -> None:
    client, _repository, _database = listing_context

    response = client.get("/api/incidents")

    assert response.status_code == 200
    assert response.json() == {
        "items": [],
        "page": 1,
        "page_size": 20,
        "total_count": 0,
        "total_pages": 0,
    }


@pytest.mark.parametrize(
    "query",
    [
        "page=0",
        "page=-1",
        "page_size=0",
        "page_size=101",
        "page_size=large",
        "status=unknown",
        "severity=urgent",
        "service=%20%20",
    ],
)
def test_listing_rejects_invalid_query_parameters(listing_context, query) -> None:
    client, _repository, _database = listing_context

    response = client.get(f"/api/incidents?{query}")

    assert response.status_code == 422
