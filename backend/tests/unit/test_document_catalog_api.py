"""Mocked Qdrant tests for the read-only document listing API."""

from types import SimpleNamespace

import pytest
from app.api.v1.documents import get_document_catalog_client
from app.main import app
from fastapi.testclient import TestClient


def point(document_id, source_type, *, title=None, text="chunk content", **metadata):
    payload = {
        "document_id": document_id,
        "source_type": source_type,
        "source_name": f"source-{source_type}",
        "text": f"Title: {title}\n\n{text}" if title else text,
        **metadata,
    }
    return SimpleNamespace(payload=payload)


class FakeQdrantClient:
    def __init__(self, points):
        self.points = points
        self.calls = []

    def scroll(
        self,
        *,
        collection_name,
        scroll_filter,
        limit,
        offset,
        with_payload,
        with_vectors,
    ):
        self.calls.append(
            {
                "collection_name": collection_name,
                "scroll_filter": scroll_filter,
                "limit": limit,
                "offset": offset,
                "with_payload": with_payload,
                "with_vectors": with_vectors,
            }
        )
        records = self.points
        if scroll_filter is not None:
            condition = scroll_filter.must[0]
            expected = condition.match.value
            records = [
                item for item in records if item.payload.get(condition.key) == expected
            ]
        start = int(offset or 0)
        batch = records[start : start + 2]
        next_offset = start + 2 if start + 2 < len(records) else None
        return batch, next_offset


@pytest.fixture
def api_client():
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.pop(get_document_catalog_client, None)


def catalog_fixture():
    return FakeQdrantClient(
        [
            point("doc-b", "synthetic", title="Synthetic incident", service="billing-api"),
            point("doc-a", "postmortem", title="Payment outage", created_at="2026-01-01T00:00:00Z"),
            point("doc-b", "synthetic", title="Synthetic incident", service="billing-api"),
            point("doc-c", "github_issue", title="Scrape failure", service="prometheus"),
        ]
    )


def test_document_listing_paginates_distinct_documents_and_returns_metadata(api_client):
    fake = catalog_fixture()
    app.dependency_overrides[get_document_catalog_client] = lambda: fake

    first = api_client.get("/api/documents?page=1&page_size=2")
    second = api_client.get("/api/documents?page=2&page_size=2")

    assert first.status_code == second.status_code == 200
    page_one = first.json()
    page_two = second.json()
    assert [item["document_id"] for item in page_one["documents"]] == ["doc-a", "doc-b"]
    assert page_one["documents"][0]["title"] == "Payment outage"
    assert page_one["documents"][1]["service"] == "billing-api"
    assert page_one["documents"][0]["created_at"] == "2026-01-01T00:00:00Z"
    assert page_one["page"] == 1
    assert page_one["page_size"] == 2
    assert page_one["total_count"] == 3
    assert page_one["total_pages"] == 2
    assert [item["document_id"] for item in page_two["documents"]] == ["doc-c"]
    assert page_two["page"] == 2
    assert all("text" not in item and "vector" not in item for item in page_one["documents"])
    assert all(call["with_vectors"] is False for call in fake.calls)


def test_source_type_filter_is_applied_in_qdrant_and_counted(api_client):
    fake = catalog_fixture()
    app.dependency_overrides[get_document_catalog_client] = lambda: fake

    response = api_client.get("/api/documents?source_type=synthetic")

    assert response.status_code == 200
    body = response.json()
    assert [item["document_id"] for item in body["documents"]] == ["doc-b"]
    assert body["total_count"] == 1
    assert body["total_pages"] == 1
    assert fake.calls[0]["scroll_filter"].must[0].key == "source_type"


def test_empty_knowledge_base_has_zero_counts(api_client):
    fake = FakeQdrantClient([])
    app.dependency_overrides[get_document_catalog_client] = lambda: fake

    response = api_client.get("/api/documents")

    assert response.status_code == 200
    assert response.json() == {
        "documents": [],
        "page": 1,
        "page_size": 20,
        "total_count": 0,
        "total_pages": 0,
    }


@pytest.mark.parametrize(
    "query",
    [
        "?page=0",
        "?page=-1",
        "?page_size=0",
        "?page_size=101",
        "?source_type=unknown",
    ],
)
def test_invalid_query_parameters_return_422_without_qdrant_calls(api_client, query):
    fake = catalog_fixture()
    app.dependency_overrides[get_document_catalog_client] = lambda: fake

    response = api_client.get(f"/api/documents{query}")

    assert response.status_code == 422
    assert fake.calls == []


def test_qdrant_failure_returns_safe_unavailable_response(api_client):
    class BrokenClient:
        def scroll(self, **_kwargs):
            raise RuntimeError("private endpoint details")

    app.dependency_overrides[get_document_catalog_client] = lambda: BrokenClient()
    response = api_client.get("/api/documents")
    assert response.status_code == 503
    assert response.json()["detail"] == "Document catalog is currently unavailable."
    assert "private endpoint details" not in response.text


def test_document_search_matches_id_or_title_before_pagination(api_client):
    fake = catalog_fixture()
    app.dependency_overrides[get_document_catalog_client] = lambda: fake

    response = api_client.get("/api/documents?search=payment&page_size=1")

    assert response.status_code == 200
    body = response.json()
    assert [item["document_id"] for item in body["documents"]] == ["doc-a"]
    assert body["total_count"] == 1
    assert body["total_pages"] == 1


def test_document_detail_returns_ordered_paginated_chunks_without_raw_payload(api_client):
    points = [
        point(
            "github_issue:kubernetes/kubernetes:144876",
            "synthetic",
            title="Pool incident",
            chunk_id="chunk-b",
            chunk_index=1,
            chunk_count=2,
            section_title="Resolution",
            source_url="javascript:alert(1)",
            version="3.2.1",
            collected_at="2026-01-02T00:00:00Z",
        ),
        point(
            "github_issue:kubernetes/kubernetes:144876",
            "synthetic",
            title="Pool incident",
            chunk_id="chunk-a",
            chunk_index=0,
            chunk_count=2,
            section_title="Symptoms",
            source_url="https://example.test/original",
            version="3.2.1",
            incident_start="2026-01-01T00:00:00Z",
        ),
    ]
    fake = FakeQdrantClient(points)
    app.dependency_overrides[get_document_catalog_client] = lambda: fake

    document_id = "github_issue:kubernetes/kubernetes:144876"
    encoded_id = "github_issue%3Akubernetes%2Fkubernetes%3A144876"
    first = api_client.get(f"/api/documents/chunks?document_id={encoded_id}&page=1&page_size=1")
    second = api_client.get(f"/api/documents/chunks?document_id={encoded_id}&page=2&page_size=1")

    assert first.status_code == second.status_code == 200
    first_body = first.json()
    assert first_body["document"]["document_id"] == document_id
    assert first_body["document"]["title"] == "Pool incident"
    assert first_body["chunks"][0]["chunk_id"] == "chunk-a"
    assert first_body["chunks"][0]["section_title"] == "Symptoms"
    assert first_body["chunks"][0]["incident_start"] == "2026-01-01T00:00:00Z"
    assert first_body["total_chunks"] == 2
    assert first_body["total_pages"] == 2
    assert second.json()["chunks"][0]["chunk_id"] == "chunk-b"
    assert second.json()["chunks"][0]["source_url"] is None
    assert "vector" not in first.text and "source_metadata" not in first.text
    assert all(call["with_vectors"] is False for call in fake.calls)
    assert "text" in fake.calls[0]["with_payload"]


def test_missing_document_detail_returns_404(api_client):
    fake = FakeQdrantClient([])
    app.dependency_overrides[get_document_catalog_client] = lambda: fake

    response = api_client.get("/api/documents/chunks?document_id=not-indexed")

    assert response.status_code == 404
    assert response.json()["detail"] == "Document was not found in the knowledge base."


def test_blank_document_search_is_rejected_without_qdrant_call(api_client):
    fake = catalog_fixture()
    app.dependency_overrides[get_document_catalog_client] = lambda: fake

    response = api_client.get("/api/documents?search=%20%20")

    assert response.status_code == 422
    assert fake.calls == []
