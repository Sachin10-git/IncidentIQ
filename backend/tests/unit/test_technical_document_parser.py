"""Tests for strict, deterministic technical-document normalization."""

import hashlib

import pytest
from app.ingestion.parsers.technical_document_parser import (
    TechnicalDocumentManifestError,
    parse_technical_document_record,
)


def record() -> dict[str, object]:
    return {
        "source_record_id": "consumer-configs-4.2",
        "publisher": "Apache Kafka",
        "source_url": "https://kafka.apache.org/42/configuration/consumer-configs/",
        "title": "Consumer Configs",
        "text": "Consumer group and offset configuration details.",
        "publication_date": "2025-09-04",
        "component": "message queue consumer",
        "keywords": ["Kafka", "consumer groups", "offset commits"],
        "source_metadata": {"edition": "4.2"},
    }


def test_technical_document_normalizes_without_inferred_incident_context() -> None:
    document = parse_technical_document_record(record())

    assert document.source_type == "technical_document"
    assert document.source_name == "Apache Kafka"
    assert document.source_url == record()["source_url"]
    assert document.service is None
    assert document.environment is None
    assert document.version is None
    assert document.component == "message queue consumer"
    assert document.is_synthetic is False
    assert document.scenario_id is None
    assert document.source_metadata["content_sha256"] == hashlib.sha256(
        b"Consumer group and offset configuration details."
    ).hexdigest()
    assert document.source_metadata["publication_date"] == "2025-09-04"
    assert len(document.source_record_hash) == 64


def test_technical_document_identity_and_hash_are_stable() -> None:
    first = parse_technical_document_record(record())
    second = parse_technical_document_record(record())

    assert first.document_id == second.document_id
    assert first.source_record_id == second.source_record_id
    assert first.source_record_hash == second.source_record_hash


@pytest.mark.parametrize(
    "change",
    [
        {"source_url": "file:///etc/passwd"},
        {"text": " "},
        {"unexpected": "must be rejected"},
    ],
)
def test_invalid_technical_document_record_is_rejected(change: dict[str, object]) -> None:
    invalid = record() | change

    with pytest.raises(TechnicalDocumentManifestError):
        parse_technical_document_record(invalid)
