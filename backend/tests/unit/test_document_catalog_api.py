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
            expected = scroll_filter.must[0].match.value
            records = [item for item in records if item.payload["source_type"] == expected]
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
