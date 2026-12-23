"""Unit tests for source-aware document chunking."""

from datetime import datetime, timezone
from uuid import UUID

import pytest
from app.ingestion.chunker import (
    ChunkingConfig,
    chunk_document,
    chunk_documents,
    chunk_id_to_qdrant_uuid,
    count_tokens,
)
from app.schemas.document import NormalizedDocument


def utc_now() -> datetime:
    return datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_document(
    *,
    document_id: str = "test-document",
    source_type: str = "synthetic",
    title: str = "Test document",
    text: str = "Short self-contained evidence.",
    summary: str | None = None,
    service: str | None = "test-service",
    component: str | None = "test-component",
    environment: str | None = "production",
    version: str | None = "1.0.0",
    scenario_id: str | None = "INC-001",
    repository: str | None = None,
    issue_number: int | None = None,
    labels: list[str] | None = None,
    source_url: str | None = None,
    document_type: str = "test",
    source_name: str = "Test Source",
    collected_at: datetime | None = None,
    created_at: datetime | None = None,
    updated_at: datetime | None = None,
    incident_start: datetime | None = None,
    incident_end: datetime | None = None,
    issue_state: str | None = None,
    is_synthetic: bool | None = None,
) -> NormalizedDocument:
    return NormalizedDocument(
        document_id=document_id,
        source_type=source_type,
        source_name=source_name,
        source_record_id=document_id,
        source_url=source_url,
        title=title,
        summary=summary,
        text=text,
        service=service,
        component=component,
        environment=environment,
        version=version,
        collected_at=collected_at,
        created_at=created_at or utc_now(),
        updated_at=updated_at or utc_now(),
        incident_start=incident_start,
        incident_end=incident_end,
        document_type=document_type,
        labels=labels or [],
        repository=repository,
        issue_number=issue_number,
        issue_state=issue_state,
        scenario_id=scenario_id,
        is_synthetic=source_type == "synthetic" if is_synthetic is None else is_synthetic,
        source_record_hash="a" * 64,
    )


def test_short_postmortem_produces_one_chunk() -> None:
    document = make_document(
        document_id="postmortem:test",
        source_type="postmortem",
        title="Database outage",
        summary="Database connections failed.",
        text="First paragraph.\n\nSecond paragraph.",
        service="example-db",
        scenario_id=None,
    )

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].chunk_count == 1
    assert "Database outage" in chunks[0].text
    assert "Database connections failed." in chunks[0].text


def test_technical_document_chunk_has_publisher_title_and_source_context() -> None:
    document = make_document(
        document_id="technical_document:apache-kafka:consumer-configs-abc",
        source_type="technical_document",
        title="Consumer Configs",
        text="# Consumer group\n\nOffsets may be committed automatically or manually.",
        source_name="Apache Kafka",
        source_url="https://kafka.apache.org/42/configuration/consumer-configs/",
        service=None,
        component="message queue consumer",
        environment=None,
        version=None,
        scenario_id=None,
    )

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert "Source: technical_document" in chunks[0].text
    assert "Publisher: Apache Kafka" in chunks[0].text
    assert "Title: Consumer Configs" in chunks[0].text
    assert (
        "Source URL: https://kafka.apache.org/42/configuration/consumer-configs/"
        in chunks[0].text
    )
    assert chunks[0].source_type == "technical_document"
    assert chunks[0].source_name == "Apache Kafka"
    assert chunks[0].source_url == document.source_url
    assert chunks[0].service is None
    assert chunks[0].environment is None
    assert chunks[0].version is None


def test_long_postmortem_splits_at_paragraph_boundaries() -> None:
    paragraph = "The database lost availability. " * 90
    document = make_document(
        document_id="postmortem:long",
        source_type="postmortem",
        text=f"{paragraph}\n\nSecond paragraph with independent evidence.\n\nThird paragraph.",
        summary="Database incident.",
        scenario_id=None,
    )

    chunks = chunk_document(document)

    assert len(chunks) > 1
    assert all(chunk.token_count <= 480 for chunk in chunks)
    assert "Second paragraph with independent evidence." in "\n".join(
        chunk.text for chunk in chunks
    )


def test_postmortem_title_and_summary_are_in_embedding_text() -> None:
    document = make_document(
        document_id="postmortem:context",
        source_type="postmortem",
        title="Payment 500 incident",
        summary="Failures began after deployment.",
        text="A serialization exception was logged.",
        scenario_id=None,
    )

    chunk = chunk_document(document)[0]

    assert "Title: Payment 500 incident" in chunk.text
    assert "Summary: Failures began after deployment." in chunk.text


def test_long_github_issue_produces_multiple_chunks() -> None:
    body = "\n\n".join(
        [
            "# What happened",
            "The worker entered an error state.",
            "## Reproduction",
            "Run the worker twice under load.",
            "## Suggested fix",
            "Guard the shared state before retrying.",
        ]
        + ["Additional evidence " * 400]
    )
    document = make_document(
        document_id="github_issue:test",
        source_type="github_issue",
        title="Worker retry bug",
        text=body,
        repository="example/worker",
        issue_number=123,
        labels=["kind/bug", "sig/worker"],
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)

    assert len(chunks) > 1
    assert all(chunk.repository == "example/worker" for chunk in chunks)
    assert all(chunk.issue_number == 123 for chunk in chunks)


def test_github_context_is_in_every_chunk() -> None:
    document = make_document(
        document_id="github_issue:context",
        source_type="github_issue",
        title="Storage resize bug",
        text=("## Details\n\nA detailed issue explanation. " * 180),
        repository="kubernetes/kubernetes",
        issue_number=144904,
        labels=["kind/bug"],
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)

    assert len(chunks) > 1
    for chunk in chunks:
        assert "Title: Storage resize bug" in chunk.text
        assert "Repository: kubernetes/kubernetes" in chunk.text
        assert "Issue: #144904" in chunk.text
        assert "Labels: kind/bug" in chunk.text


def test_markdown_heading_is_preserved_with_section() -> None:
    document = make_document(
        document_id="github_issue:heading",
        source_type="github_issue",
        title="PromQL formatting issue",
        text="## What happened\n\nThe formatted expression changed meaning.",
        repository="prometheus/prometheus",
        issue_number=20845,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert "## What happened" in chunks[0].text
    assert chunks[0].section_title == "## What happened"


def test_fenced_code_block_remains_intact_when_it_fits() -> None:
    block = '```go\nfunc recoverHandler() { panic("test") }\n```'
    document = make_document(
        document_id="github_issue:code",
        source_type="github_issue",
        title="Panic recovery bug",
        text=f"## Logs\n\n{block}",
        repository="example/worker",
        issue_number=99,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)

    assert any(block in chunk.text for chunk in chunks)


def test_oversized_code_block_is_split_without_content_loss() -> None:
    code = "\n".join([f"line_{index:04d}=value" for index in range(220)])
    block = f"```text\n{code}\n```"
    document = make_document(
        document_id="github_issue:long-code",
        source_type="github_issue",
        title="Large code report",
        text=f"## Code\n\n{block}",
        repository="example/project",
        issue_number=100,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)

    assert len(chunks) > 1
    combined = "\n".join(chunk.text for chunk in chunks)
    assert "line_0000=value" in combined
    assert "line_0219=value" in combined
    assert "```text" in combined
    assert all(chunk.token_count <= 480 for chunk in chunks)


def test_short_synthetic_document_remains_whole() -> None:
    document = make_document(
        document_id="SYN-INC001-LOG-001",
        source_type="synthetic",
        title="Payment application logs",
        text="Payment application logs\n\nexception: SerializationException",
        scenario_id="INC-001",
        document_type="application_logs",
    )

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert "Scenario: INC-001" in chunks[0].text
    assert "Service: test-service" in chunks[0].text
    assert "Component: test-component" in chunks[0].text
    assert "Environment: production" in chunks[0].text
    assert "Version: 1.0.0" in chunks[0].text


def test_no_empty_chunks_are_generated() -> None:
    document = make_document(text="Evidence\n\n")

    chunks = chunk_document(document)

    assert chunks
    assert all(chunk.text.strip() for chunk in chunks)


def test_every_chunk_respects_hard_limit() -> None:
    document = make_document(
        document_id="github_issue:limit",
        source_type="github_issue",
        title="Limit test",
        text="## Section\n\n" + ("long evidence " * 500),
        repository="example/project",
        issue_number=100,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)

    assert chunks
    assert all(chunk.token_count <= 480 for chunk in chunks)
    assert all(count_tokens(chunk.text) <= 480 for chunk in chunks)


def test_chunk_ids_are_deterministic() -> None:
    document = make_document(
        document_id="synthetic:deterministic",
        source_type="synthetic",
        text="Deterministic evidence.",
    )

    first = chunk_document(document)
    second = chunk_document(document)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]


def test_chunk_indices_and_counts_are_correct() -> None:
    document = make_document(
        document_id="github_issue:index",
        source_type="github_issue",
        text="## Section\n\n" + ("evidence " * 700),
        repository="example/project",
        issue_number=101,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.chunk_count == len(chunks) for chunk in chunks)


def test_parent_document_provenance_is_inherited() -> None:
    document = make_document(
        document_id="github_issue:provenance",
        source_type="github_issue",
        title="Provenance test",
        text="Issue body.",
        source_url="https://github.com/example/project/issues/102",
        repository="example/project",
        issue_number=102,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunk = chunk_document(document)[0]

    assert chunk.document_id == document.document_id
    assert chunk.source_record_id == document.source_record_id
    assert chunk.source_record_hash == document.source_record_hash
    assert chunk.source_url == document.source_url
    assert chunk.repository == "example/project"
    assert chunk.issue_number == 102


def test_empty_document_is_rejected() -> None:
    with pytest.raises(Exception):
        make_document(text="   ")


def test_no_document_content_is_lost_across_chunks() -> None:
    document = make_document(
        document_id="github_issue:content",
        source_type="github_issue",
        title="Content preservation",
        text="## Section\n\n" + "\n".join(f"evidence-token-{index}" for index in range(500)),
        repository="example/project",
        issue_number=103,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)
    combined = "\n".join(chunk.text for chunk in chunks)

    assert "## Section" in combined
    assert "evidence-token-0" in combined
    assert "evidence-token-499" in combined


def test_different_documents_have_different_chunk_ids() -> None:
    first = make_document(document_id="github_issue:first")
    second = make_document(document_id="github_issue:second")

    first_chunk = chunk_document(first)[0]
    second_chunk = chunk_document(second)[0]

    assert first_chunk.chunk_id != second_chunk.chunk_id


def test_chunk_documents_preserves_input_document_order() -> None:
    first = make_document(document_id="github_issue:first")
    second = make_document(document_id="github_issue:second")

    chunks = chunk_documents([first, second])

    document_ids = [chunk.document_id for chunk in chunks]
    assert document_ids[:1] == ["github_issue:first"]
    assert "github_issue:second" in document_ids


def test_consecutive_markdown_headings_are_preserved() -> None:
    document = make_document(
        document_id="github_issue:consecutive-headings",
        source_type="github_issue",
        title="Heading test",
        text="## First heading\n\n## Second heading\n\nBody text.",
        repository="example/project",
        issue_number=201,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)
    combined = "\n".join(chunk.text for chunk in chunks)

    assert "## First heading" in combined
    assert "## Second heading" in combined
    assert "Body text." in combined


def test_trailing_markdown_heading_is_preserved() -> None:
    document = make_document(
        document_id="github_issue:trailing-heading",
        source_type="github_issue",
        title="Trailing heading test",
        text="## What happened\n\nA failure occurred.\n\n### Closing state",
        repository="example/project",
        issue_number=202,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)
    combined = "\n".join(chunk.text for chunk in chunks)

    assert "### Closing state" in combined


def test_heading_without_body_is_preserved() -> None:
    document = make_document(
        document_id="github_issue:heading-only",
        source_type="github_issue",
        title="Heading only",
        text="## Standalone heading",
        repository="example/project",
        issue_number=203,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)

    assert "## Standalone heading" in "\n".join(chunk.text for chunk in chunks)


def test_closed_oversized_fenced_block_preserves_original_closing_fence() -> None:
    code = "\n".join([f"value_{index}=1" for index in range(260)])
    block = f"```python\n{code}\n```"
    document = make_document(
        document_id="github_issue:closed-code",
        source_type="github_issue",
        title="Closed code",
        text=f"## Code\n\n{block}",
        repository="example/project",
        issue_number=204,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)
    combined = "\n".join(chunk.text for chunk in chunks)

    assert "```python" in combined
    assert combined.count("```") >= 2
    assert "value_0=1" in combined
    assert "value_259=1" in combined


def test_unclosed_oversized_fenced_block_does_not_invent_closing_fence() -> None:
    code = "\n".join([f"value_{index}=1" for index in range(260)])
    block = f"```python\n{code}"
    document = make_document(
        document_id="github_issue:unclosed-code",
        source_type="github_issue",
        title="Unclosed code",
        text=f"## Code\n\n{block}",
        repository="example/project",
        issue_number=205,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunks = chunk_document(document)

    assert "value_0=1" in "\n".join(chunk.text for chunk in chunks)
    assert "value_259=1" in "\n".join(chunk.text for chunk in chunks)
    assert all("```python" in chunk.text or "```" not in chunk.text for chunk in chunks)
    assert all(not chunk.text.endswith("```") for chunk in chunks)


def test_qdrant_point_uuid_is_deterministic_valid_and_unique() -> None:
    first = chunk_id_to_qdrant_uuid("a" * 64)
    second = chunk_id_to_qdrant_uuid("a" * 64)
    different = chunk_id_to_qdrant_uuid("b" * 64)

    assert first == second
    assert first != different
    assert str(UUID(first)) == first
    assert str(UUID(different)) == different


def test_chunk_has_qdrant_point_uuid() -> None:
    chunk = chunk_document(
        make_document(
            document_id="github_issue:qdrant-id",
            source_type="github_issue",
            text="Issue body.",
            repository="example/project",
            issue_number=206,
            scenario_id=None,
            service=None,
            component=None,
            environment=None,
            version=None,
        )
    )[0]

    assert str(UUID(chunk.qdrant_point_id)) == chunk.qdrant_point_id
    assert chunk_id_to_qdrant_uuid(chunk.chunk_id) == chunk.qdrant_point_id


def test_configuration_identity_changes_with_configuration() -> None:
    document = make_document(
        document_id="synthetic:configuration",
        source_type="synthetic",
        text="Evidence.",
    )
    default_chunks = chunk_document(document)
    changed_chunks = chunk_document(
        document,
        ChunkingConfig(
            github_overlap_tokens=70,
            postmortem_overlap_tokens=30,
            target_max_tokens=420,
            hard_max_tokens=470,
        ),
    )

    assert default_chunks[0].chunking_version != changed_chunks[0].chunking_version


def test_postmortem_metadata_is_inherited() -> None:
    start = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    end = datetime(2026, 1, 1, 11, 0, tzinfo=timezone.utc)
    collected = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
    document = make_document(
        document_id="postmortem:metadata",
        source_type="postmortem",
        title="Postmortem metadata",
        text="Database failure.",
        summary="Database nodes failed.",
        source_name="Postmortems.app",
        collected_at=collected,
        incident_start=start,
        incident_end=end,
        scenario_id=None,
        is_synthetic=False,
    )

    chunk = chunk_document(document)[0]

    assert chunk.source_name == "Postmortems.app"
    assert chunk.collected_at == collected
    assert chunk.incident_start == start
    assert chunk.incident_end == end
    assert chunk.summary == "Database nodes failed."
    assert chunk.is_synthetic is False


def test_github_metadata_is_inherited() -> None:
    collected = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
    document = make_document(
        document_id="github_issue:metadata",
        source_type="github_issue",
        title="GitHub metadata",
        text="Issue body.",
        source_name="GitHub Issues",
        collected_at=collected,
        issue_state="open",
        repository="example/project",
        issue_number=207,
        scenario_id=None,
        service=None,
        component=None,
        environment=None,
        version=None,
    )

    chunk = chunk_document(document)[0]

    assert chunk.source_name == "GitHub Issues"
    assert chunk.collected_at == collected
    assert chunk.issue_state == "open"
    assert chunk.created_at is not None
    assert chunk.updated_at is not None
    assert chunk.is_synthetic is False


def test_synthetic_metadata_is_inherited() -> None:
    created = datetime(2026, 2, 1, 10, 0, tzinfo=timezone.utc)
    updated = datetime(2026, 2, 1, 11, 0, tzinfo=timezone.utc)
    document = make_document(
        document_id="SYN-INC001-METADATA",
        source_type="synthetic",
        title="Synthetic metadata",
        text="Synthetic evidence.",
        source_name="IncidentIQ Synthetic",
        created_at=created,
        updated_at=updated,
        scenario_id="INC-001",
        document_type="application_logs",
        is_synthetic=True,
    )

    chunk = chunk_document(document)[0]

    assert chunk.source_name == "IncidentIQ Synthetic"
    assert chunk.created_at == created
    assert chunk.updated_at == updated
    assert chunk.scenario_id == "INC-001"
    assert chunk.is_synthetic is True
