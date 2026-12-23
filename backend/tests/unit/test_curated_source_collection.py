"""Offline tests for the allow-listed technical-source collection workflow."""

import json
from pathlib import Path

import httpx
from app.ingestion.parsers.technical_document_parser import (
    parse_technical_document_manifest,
    parse_technical_document_record,
)

from scripts.collect_curated_technical_sources import (
    APPROVED_SOURCES,
    SourceSpec,
    collect_sources,
    extract_source,
)


def test_approved_source_manifest_has_six_fixed_canonical_urls() -> None:
    assert len(APPROVED_SOURCES) == 6
    assert len({source.url for source in APPROVED_SOURCES}) == 6
    assert all(source.url.startswith("https://") for source in APPROVED_SOURCES)


def test_html_extraction_removes_navigation_and_preserves_relevant_technical_text() -> None:
    spec = APPROVED_SOURCES[0]
    html = """<html><head><title>Kafka Consumers</title></head><body>
      <nav>Unrelated navigation menu</nav>
      <h1>Consumer Configs</h1>
      <p>The max.poll.interval.ms controls how long between calls to poll.</p>
      <pre>enable.auto.commit=false</pre>
      <footer>Cookie settings and unrelated footer</footer>
    </body></html>"""
    response = httpx.Response(
        200,
        request=httpx.Request("GET", spec.url),
        headers={"content-type": "text/html; charset=utf-8"},
        text=html,
    )

    record = extract_source(response, spec)

    assert record["title"] == "Consumer Configs"
    assert "max.poll.interval.ms" in str(record["text"])
    assert "enable.auto.commit=false" in str(record["text"])
    assert "Unrelated navigation" not in str(record["text"])
    assert "Cookie settings" not in str(record["text"])
    assert record["source_url"] == spec.url
    assert record["publication_date"] is None


def _response(spec: SourceSpec, html: str) -> httpx.Response:
    return httpx.Response(
        200,
        request=httpx.Request("GET", spec.url),
        headers={"content-type": "text/html; charset=utf-8"},
        text=html,
    )


def test_section_extraction_keeps_multiple_complete_technical_sections() -> None:
    spec = SourceSpec(
        "fixture-config",
        "Fixture",
        "Apache Kafka",
        "https://example.test/kafka",
        ("heartbeat", "poll timeout"),
        ("kafka",),
        ("heartbeat", "polling"),
        section_terms=("Consumer group", "Polling"),
    )
    record = extract_source(
        _response(
            spec,
            """<h1>Fixture</h1>
            <h2>Consumer group</h2>
            <p>Heartbeats indicate liveness and session timeout can initiate a rebalance.</p>
            <pre>heartbeat.interval.ms=3000</pre>
            <h2>Polling</h2>
            <p>poll timeout is related to processing throughput and max.poll.interval.ms.</p>
            <h2>Unrelated section</h2><p>Other product feature.</p>""",
        ),
        spec,
    )

    text = str(record["text"])
    assert "heartbeat.interval.ms=3000" in text
    assert "session timeout can initiate a rebalance" in text
    assert "max.poll.interval.ms" in text
    assert "Other product feature" not in text
    assert record["source_metadata"]["extracted_sections"] == ["Consumer group", "Polling"]


def test_configuration_definition_keeps_setting_and_its_full_description() -> None:
    spec = APPROVED_SOURCES[0]
    record = extract_source(
        _response(
            spec,
            """<h1>Consumer Configs</h1>
            <dl>
              <dt>heartbeat.interval.ms</dt>
              <dd>The interval between heartbeats. When a session expires, the broker may
              rebalance.</dd>
              <dt>enable.auto.commit</dt>
              <dd>If true, the consumer offset is periodically committed in the background.</dd>
              <dt>unused.setting</dt><dd>Not selected for this source.</dd>
            </dl>""",
        ),
        spec,
    )

    text = str(record["text"])
    assert "heartbeat.interval.ms" in text
    assert "broker may rebalance" in text
    assert "enable.auto.commit" in text
    assert "periodically committed in the background" in text
    assert "unused.setting" not in text


def test_configuration_code_preserves_setting_names_values_and_line_structure() -> None:
    spec = APPROVED_SOURCES[0]
    record = extract_source(
        _response(
            spec,
            "<h1>Consumer Configs</h1><dl><dt>max.poll.records</dt>"
            "<dd>Controls records returned per poll.</dd></dl>"
            "<pre>props.put(\"enable.auto.commit\", false);\n"
            "props.put(\"max.poll.records\", 100);</pre>",
        ),
        spec,
    )

    text = str(record["text"])
    assert "max.poll.records" in text
    assert 'props.put("enable.auto.commit", false);\nprops.put("max.poll.records", 100);' in text


def test_source_aware_extraction_has_no_universal_word_cap() -> None:
    spec = SourceSpec(
        "fixture-long-section",
        "Fixture",
        "Apache Kafka",
        "https://example.test/long",
        ("consumer",),
        ("kafka",),
        ("consumer",),
        section_terms=("Consumer lifecycle",),
    )
    paragraph = "Consumer behavior and broker coordination are documented here. " * 30
    record = extract_source(
        _response(
            spec,
            f"<h1>Fixture</h1><h2>Consumer lifecycle</h2><p>{paragraph}</p>",
        ),
        spec,
    )

    assert len(str(record["text"]).split()) > 200
    assert str(record["text"]).endswith(paragraph.strip())
    assert record["source_metadata"]["extractor_version"] == "source-aware-sections-v2"


def test_source_identity_canonical_url_and_content_hash_are_stable() -> None:
    spec = APPROVED_SOURCES[0]
    record = extract_source(
        _response(
            spec,
            "<h1>Consumer Configs</h1><dl><dt>group.id</dt>"
            "<dd>Identifies the consumer group.</dd></dl>",
        ),
        spec,
    )
    first = parse_technical_document_record(record)
    second = parse_technical_document_record(record)

    assert first.document_id == second.document_id
    assert first.source_record_id == spec.source_record_id
    assert first.source_url == spec.url
    assert first.source_metadata["content_sha256"] == second.source_metadata["content_sha256"]


def test_callback_extraction_keeps_revoke_assign_loss_descriptions() -> None:
    spec = APPROVED_SOURCES[1]
    record = extract_source(
        _response(
            spec,
            """<h1>ConsumerRebalanceListener</h1>
            <h2>Method Details</h2>
            <h3>onPartitionsRevoked</h3><p>Commit offsets before partition ownership changes.</p>
            <h3>onPartitionsAssigned</h3><p>Load external state for the assigned partitions.</p>
            <h3>onPartitionsLost</h3><p>Partitions may already be owned by another member.</p>
            <h3>onUnrelated</h3><p>Ignore unrelated method.</p>""",
        ),
        spec,
    )

    text = str(record["text"])
    assert "Commit offsets before partition ownership changes." in text
    assert "Load external state for the assigned partitions." in text
    assert "owned by another member" in text
    assert "Ignore unrelated method" not in text


def test_orphan_headings_and_parameter_labels_are_not_emitted() -> None:
    spec = SourceSpec(
        "fixture-api",
        "Fixture API",
        "Apache Kafka",
        "https://example.test/api",
        ("callback",),
        (),
        (),
        section_terms=("Callback Lifecycle",),
    )
    record = extract_source(
        _response(
            spec,
            """<h1>Fixture API</h1><h2>Callback Lifecycle</h2>
            <h3>Revoked callback</h3><p>Offsets may be committed before return.</p>
            <dt>Parameters:</dt><h3>Trailing callback heading</h3></body>""",
        ),
        spec,
    )

    text = str(record["text"])
    assert "Revoked callback" in text
    assert "Offsets may be committed before return." in text
    assert "Trailing callback heading" not in text
    assert not text.rstrip().endswith("Parameters:")


def test_postmortem_timeline_order_and_distinct_content_are_preserved() -> None:
    spec = SourceSpec(
        "fixture-postmortem",
        "Fixture Postmortem",
        "PagerDuty",
        "https://example.test/postmortem",
        ("queue", "recovery"),
        (),
        (),
        section_terms=("Outage timeline", "Recovery"),
    )
    record = extract_source(
        _response(
            spec,
            """<h1>Fixture Postmortem</h1><h2>Outage timeline</h2>
            <p>10:00 queue begins to grow.</p><p>10:00 queue begins to grow.</p>
            <p>10:10 worker restart does not drain the backlog.</p>
            <h2>Recovery</h2><p>Capacity was restored and the queue drained.</p>""",
        ),
        spec,
    )

    text = str(record["text"])
    assert text.index("10:00 queue begins") < text.index("10:10 worker restart")
    assert text.index("10:10 worker restart") < text.index("Capacity was restored")
    assert text.count("10:00 queue begins") == 1
    assert "10:10 worker restart" in text
    assert "Capacity was restored" in text


def test_extracted_section_metadata_includes_nested_headings_present_in_text() -> None:
    spec = SourceSpec(
        "fixture-postmortem-headings",
        "Fixture Postmortem",
        "PagerDuty",
        "https://example.test/postmortem-headings",
        ("incident",),
        (),
        (),
        section_terms=("Contributing Factors",),
    )
    record = extract_source(
        _response(
            spec,
            "<h1>Fixture</h1><h2>Contributing Factors</h2>"
            "<p>The provider issue increased queue delay.</p>"
            "<h3>Takeaways</h3><p>Use staged mitigation.</p>"
            "<h3>Follow up items</h3><p>Detect and prevent recurrence.</p>",
        ),
        spec,
    )

    sections = record["source_metadata"]["extracted_sections"]
    assert sections == ["Contributing Factors", "Takeaways", "Follow up items"]
    assert all(section in str(record["text"]) for section in sections)


def test_pagerduty_takeaways_heading_satisfies_lesson_coverage() -> None:
    spec = APPROVED_SOURCES[4]
    body = (
        "<h1>PagerDuty Incident</h1><h2>Impact Summary</h2>"
        "<p>Customers experienced delayed notifications.</p>"
        "<h2>The Triggering Event</h2><p>A Kafka producer change triggered impact.</p>"
        "<h2>The Kafka Impact</h2><p>Kafka processing was delayed.</p>"
        "<h2>The Recovery Process</h2><p>Service recovered.</p>"
        "<h2>Contributing Factors</h2><p>Telemetry was incomplete.</p>"
        "<h3>Takeaways</h3><p>Follow-up actions were identified.</p>"
    )

    record = extract_source(_response(spec, body), spec)
    text = str(record["text"]).casefold()
    missing = [term for term in spec.coverage_terms if term.casefold() not in text]

    assert not missing
    assert "Takeaways" in record["source_metadata"]["extracted_sections"]


def test_collector_writes_schema_compatible_manifest_and_auditable_records(
    tmp_path: Path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        spec = next(source for source in APPROVED_SOURCES if source.url == str(request.url))
        if spec.section_terms:
            body = (
                "<html><body><h1>Original publisher title</h1>"
                f"<h2>{spec.section_terms[0]}</h2><p>{spec.focus_terms[0]} "
                "is discussed in this technical document.</p></body></html>"
            )
        elif spec.config_keys:
            body = (
                "<html><body><h1>Original publisher title</h1><dl>"
                f"<dt>{spec.config_keys[0]}</dt><dd>{spec.focus_terms[0]} "
                "is described here.</dd></dl></body></html>"
            )
        else:
            body = (
                "<html><body><h1>Original publisher title</h1>"
                f"<p>{spec.focus_terms[0]} is discussed in this technical document.</p>"
                "</body></html>"
            )
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/html"},
            text=body,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = collect_sources(client, tmp_path)

    assert len(result["records"]) == 6
    assert all(item["status"] in {"collected", "partial"} for item in result["outcomes"])
    assert any(item["status"] == "partial" for item in result["outcomes"])
    manifest_path = tmp_path / "manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    normalized = parse_technical_document_manifest(manifest_path)
    assert len(normalized) == 6
    assert [document.source_url for document in normalized] == [
        source.url for source in APPROVED_SOURCES
    ]
    assert all(document.service is None for document in normalized)
    assert all(document.environment is None for document in normalized)
    assert all(document.version is None for document in normalized)
    assert all("ground_truth" not in item for item in manifest_data["documents"])
    pagerduty = next(
        document for document in normalized if document.source_name == "PagerDuty"
    )
    assert pagerduty.source_metadata["publication_date"] == "2025-09-04"
    assert len(list((tmp_path / "documents").glob("*.json"))) == 6
    assert len(manifest_data["documents"]) == 6
    assert (tmp_path / "collection_report.md").is_file()
    report = (tmp_path / "collection_report.md").read_text(encoding="utf-8")
    assert "partial coverage" in report
    assert "statuses distinguish complete, partial, and failed extraction" in report
    assert all(item["text"].strip() for item in manifest_data["documents"])


def test_inaccessible_source_is_reported_and_not_replaced_or_fabricated(
    tmp_path: Path,
) -> None:
    spec = APPROVED_SOURCES[0]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, request=request, text="temporarily unavailable")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = collect_sources(client, tmp_path, sources=(spec,))

    assert result["records"] == []
    assert result["outcomes"][0]["status"] == "failed"
    assert result["outcomes"][0]["failure"] == "http_status_503"
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8")) == {"documents": []}
    report = (tmp_path / "collection_report.md").read_text(encoding="utf-8")
    assert spec.url in report
    assert "http_status_503" in report
    assert "source-aware-sections-v2" in report
    assert "no universal" in report


def test_incomplete_expected_coverage_is_reported_as_partial(tmp_path: Path) -> None:
    spec = SourceSpec(
        "fixture-partial",
        "Fixture",
        "Apache Kafka",
        "https://example.test/partial",
        ("consumer",),
        (),
        (),
        section_terms=("Consumer group",),
        coverage_terms=("consumer", "offset recovery"),
    )

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/html"},
                text="<h1>Fixture</h1><h2>Consumer group</h2>"
                "<p>Consumer members share partitions.</p>",
            )
        )
    ) as client:
        result = collect_sources(client, tmp_path, sources=(spec,))

    outcome = result["outcomes"][0]
    assert outcome["status"] == "partial"
    assert outcome["missing_coverage"] == ["offset recovery"]
    assert len(parse_technical_document_manifest(tmp_path / "manifest.json")) == 1
    report = (tmp_path / "collection_report.md").read_text(encoding="utf-8")
    assert "partial coverage (not extracted: offset recovery)" in report


def test_extractor_rejects_non_html_and_missing_relevant_content() -> None:
    spec = APPROVED_SOURCES[0]
    response = httpx.Response(
        200,
        request=httpx.Request("GET", spec.url),
        headers={"content-type": "application/json"},
        text='{"title":"not HTML"}',
    )

    try:
        extract_source(response, spec)
    except ValueError as exc:
        assert str(exc) == "unexpected_content_type"
    else:
        raise AssertionError("non-HTML source must be rejected")
