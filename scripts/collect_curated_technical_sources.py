"""Collect a small allow-listed set of public Kafka and async-processing sources.

This script only writes local staging records, a manifest, and a collection report.
It never imports or calls Qdrant ingestion code.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ingestion.parsers.technical_document_parser import (  # noqa: E402
    TechnicalDocumentManifestError,
    parse_technical_document_record,
)

EXTRACTOR_VERSION = "source-aware-sections-v2"


@dataclass(frozen=True, slots=True)
class SourceSpec:
    source_record_id: str
    title_hint: str
    publisher: str
    url: str
    focus_terms: tuple[str, ...]
    categories: tuple[str, ...]
    keywords: tuple[str, ...]
    component: str | None = None
    publication_date: str | None = None
    section_terms: tuple[str, ...] = ()
    config_keys: tuple[str, ...] = ()
    coverage_terms: tuple[str, ...] = ()


APPROVED_SOURCES = (
    SourceSpec(
        "apache-kafka-consumer-configs-4.2",
        "Apache Kafka Consumer Configuration",
        "Apache Kafka",
        "https://kafka.apache.org/42/configuration/consumer-configs/",
        (
            "max.poll.interval.ms",
            "max.poll.records",
            "heartbeat.interval.ms",
            "enable.auto.commit",
            "session.timeout.ms",
            "max.poll",
            "group.id",
        ),
        ("kafka", "consumer configuration"),
        ("polling", "heartbeats", "throughput", "timeouts", "consumer groups"),
        "message queue consumer",
        config_keys=(
            "group.id",
            "heartbeat.interval.ms",
            "enable.auto.commit",
            "auto.commit.interval.ms",
            "max.poll.interval.ms",
            "max.poll.records",
            "session.timeout.ms",
        ),
        coverage_terms=(
            "group.id",
            "session.timeout.ms",
            "heartbeat.interval.ms",
            "max.poll.interval.ms",
            "max.poll.records",
            "enable.auto.commit",
            "auto.commit.interval.ms",
        ),
    ),
    SourceSpec(
        "apache-kafka-consumer-rebalance-listener-4.2",
        "Kafka ConsumerRebalanceListener API",
        "Apache Kafka",
        "https://kafka.apache.org/42/javadoc/org/apache/kafka/clients/consumer/ConsumerRebalanceListener.html",
        (
            "onPartitionsRevoked",
            "onPartitionsAssigned",
            "onPartitionsLost",
            "rebalance",
            "partition assignment",
            "offset",
        ),
        ("kafka", "consumer groups"),
        ("rebalance", "partition assignment", "offset commits", "consumer state"),
        "message queue consumer",
        section_terms=(
            "onPartitionsRevoked",
            "onPartitionsAssigned",
            "onPartitionsLost",
            "usage examples",
        ),
        coverage_terms=("onPartitionsRevoked", "onPartitionsAssigned", "onPartitionsLost"),
    ),
    SourceSpec(
        "apache-kafka-offset-management-4.2",
        "Kafka Consumer Offset Management",
        "Apache Kafka",
        "https://kafka.apache.org/42/implementation/distribution/",
        (
            "consumer group",
            "offset commit",
            "committed offset",
            "group coordinator",
            "consumer position",
            "offsets topic",
        ),
        ("kafka", "offset management"),
        ("consumer groups", "offset commits", "restart recovery"),
        "message queue consumer",
        section_terms=("consumer offset tracking",),
        coverage_terms=("consumer group", "group coordinator", "offset", "restart"),
    ),
    SourceSpec(
        "confluent-consumer-lag-monitoring-8.2",
        "Confluent Consumer Lag Monitoring",
        "Confluent",
        "https://docs.confluent.io/platform/8.2/monitor/monitor-consumer-lag.html",
        ("consumer lag", "offset lag", "consumer latency", "lag emitter", "consumer group", "jmx"),
        ("kafka", "monitoring"),
        ("consumer lag", "offset lag", "latency", "monitoring"),
        "message queue consumer",
        section_terms=(
            "what is consumer lag",
            "consumer group configuration",
            "monitor consumer lag",
            "monitor offset lag",
            "consumer latency",
            "view consumer lag",
            "monitoring configuration",
        ),
        coverage_terms=("consumer lag", "offset lag", "consumer latency", "emitter", "JMX"),
    ),
    SourceSpec(
        "pagerduty-kafka-incident-2025-08-28",
        "PagerDuty Kafka Incident Postmortem",
        "PagerDuty",
        "https://www.pagerduty.com/eng/august-28-kafka-outages-what-happened-and-how-were-improving/",
        (
            "delayed notifications",
            "duplicate webhooks",
            "stale messages",
            "new kafka producer",
            "consumer telemetry",
        ),
        ("kafka incident", "asynchronous processing"),
        ("event backlog", "notification delay", "webhook delivery", "observability"),
        publication_date="2025-09-04",
        section_terms=(
            "impact summary",
            "the triggering event",
            "the kafka impact",
            "the recovery process",
            "contributing factors",
            "customer impact",
            "takeaways",
        ),
        coverage_terms=(
            "impact",
            "triggering event",
            "contributing factors",
            "recovery",
            "takeaways",
        ),
    ),
    SourceSpec(
        "appsignal-postmortem-2018-04-19",
        "AppSignal Incident Postmortem",
        "AppSignal",
        "https://blog.appsignal.com/2018/04/20/post-mortem-april-19th-2018.html",
        (
            "large queues building up",
            "kafka output topic is starting to lag behind",
            "job duration",
            "alert batches",
            "workers have difficulties reading",
            "mongodb replica set",
        ),
        ("asynchronous processing", "incident postmortem"),
        ("worker queues", "kafka lag", "downstream pressure", "delayed processing"),
        "asynchronous worker queue",
        section_terms=("timeline", "cause", "solution", "lessons learned", "recovery"),
        coverage_terms=("timeline", "queues", "Kafka", "MongoDB", "solution"),
    ),
)


class SemanticHTMLExtractor(HTMLParser):
    """Extract headings, paragraphs, list items, definition text and code blocks."""

    SKIP_TAGS = {
        "nav",
        "footer",
        "header",
        "script",
        "style",
        "noscript",
        "svg",
        "form",
        "aside",
        "button",
        "iframe",
    }
    BLOCK_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "dt", "dd", "pre"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.blocks: list[tuple[str, str]] = []
        self.block_stack: list[tuple[str, list[str]]] = []
        self.meta: dict[str, str] = {}
        self._reading_title = False
        self.document_title = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key.lower(): value or "" for key, value in attrs}
        if tag == "time" and values.get("datetime"):
            self.meta.setdefault("time_datetime", values["datetime"].strip())
        class_tokens = {item.casefold() for item in values.get("class", "").split()}
        element_id = values.get("id", "").casefold()
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
            return
        if class_tokens & {"cookie-banner", "cookie-notice", "consent-banner", "newsletter-signup"}:
            self.skip_depth += 1
            return
        if any(
            token in element_id
            for token in ("cookie-banner", "cookie-notice", "consent-banner")
        ):
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "meta":
            key = values.get("property") or values.get("name") or values.get("itemprop")
            content = values.get("content")
            if key and content:
                self.meta[key.casefold()] = content.strip()
        elif tag == "title":
            self._reading_title = True
        elif tag in self.BLOCK_TAGS:
            self.block_stack.append((tag, []))

    def handle_endtag(self, tag: str) -> None:
        if self.skip_depth:
            if tag in self.SKIP_TAGS:
                self.skip_depth -= 1
            return
        if tag == "title":
            self._reading_title = False
        for index in range(len(self.block_stack) - 1, -1, -1):
            if self.block_stack[index][0] == tag:
                block_tag, pieces = self.block_stack.pop(index)
                if block_tag == "pre":
                    text = "".join(pieces).strip()
                else:
                    text = re.sub(r"\s+", " ", " ".join(pieces)).strip()
                if text:
                    self.blocks.append((block_tag, text))
                break

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        if self._reading_title:
            self.document_title += data
        if self.block_stack:
            self.block_stack[-1][1].append(data)


def _word_count(text: str) -> int:
    return len(text.split())


def _block_score(text: str, terms: Iterable[str]) -> int:
    normalized = text.casefold()
    return sum(normalized.count(term.casefold()) for term in terms)


def _extract_topical_text(
    blocks: list[tuple[str, str]],
    spec: SourceSpec,
) -> tuple[str, list[str]]:
    """Select complete relevant heading sections and configuration definitions.

    Content is selected as publisher-authored blocks, never clipped mid-paragraph.
    A heading is included only when it has substantive content beneath it.
    """

    selected_indices: set[int] = set()
    selected_sections: list[str] = []

    def add_section(start: int, end: int, title: str) -> None:
        substantive = [
            index
            for index in range(start + 1, end)
            if blocks[index][0] not in {"h1", "h2", "h3", "h4", "h5", "h6"}
            and blocks[index][1].strip()
            and not (
                blocks[index][0] == "dt"
                and blocks[index][1].strip().endswith(":")
                and (index + 1 >= end or blocks[index + 1][0] != "dd")
            )
        ]
        if not substantive:
            return
        selected_indices.add(start)
        selected_indices.update(substantive)
        for index in range(start + 1, end):
            tag, heading_text = blocks[index]
            if tag not in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                continue
            level = int(tag[1])
            heading_end = next(
                (
                    candidate
                    for candidate in range(index + 1, end)
                    if blocks[candidate][0].startswith("h")
                    and int(blocks[candidate][0][1]) <= level
                ),
                end,
            )
            if any(
                blocks[candidate][0] not in {"h1", "h2", "h3", "h4", "h5", "h6"}
                and blocks[candidate][1].strip()
                for candidate in range(index + 1, heading_end)
            ):
                selected_indices.add(index)

    heading_indices = [
        index
        for index, (tag, _) in enumerate(blocks)
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}
    ]
    for position, start in enumerate(heading_indices):
        tag, title = blocks[start]
        level = int(tag[1])
        end = len(blocks)
        for next_heading in heading_indices[position + 1 :]:
            next_level = int(blocks[next_heading][0][1])
            if next_level <= level:
                end = next_heading
                break
        title_matches = any(
            term.casefold() in title.casefold() for term in spec.section_terms
        )
        config_heading_matches = any(
            key.casefold() in title.casefold() for key in spec.config_keys
        )
        body_matches = (
            not spec.section_terms
            and not spec.config_keys
            and sum(
                _block_score(blocks[index][1], spec.focus_terms)
                for index in range(start + 1, end)
            )
            > 0
        )
        if title_matches or config_heading_matches or body_matches:
            add_section(start, end, title)

    # Kafka consumer settings are represented as definition terms with a following
    # dd/paragraph/code content rather than heading sections.
    for start, (tag, title) in enumerate(blocks):
        if tag != "dt":
            continue
        if not any(key.casefold() in title.casefold() for key in spec.config_keys):
            continue
        end = start + 1
        while end < len(blocks) and blocks[end][0] not in {
            "dt", "h1", "h2", "h3", "h4", "h5", "h6"
        }:
            end += 1
        content_indices = [
            index
            for index in range(start + 1, end)
            if blocks[index][0] in {"dd", "p", "li", "pre"} and blocks[index][1].strip()
        ]
        if content_indices:
            selected_indices.add(start)
            selected_indices.update(content_indices)

    # Include relevant source blocks outside selected sections, retaining adjacent
    # context. This catches incident detail whose page does not mark it as a heading.
    for index, (tag, text) in enumerate(blocks):
        config_example = tag == "pre" and any(
            key.casefold() in text.casefold() for key in spec.config_keys
        )
        if tag.startswith("h") or not (
            config_example or _block_score(text, spec.focus_terms) > 0
        ):
            continue
        if index > 0 and blocks[index - 1][0].startswith("h"):
            selected_indices.add(index - 1)
        selected_indices.add(index)
        if index + 1 < len(blocks) and blocks[index + 1][0] in {"p", "li", "pre", "dd"}:
            selected_indices.add(index + 1)

    seen: set[str] = set()
    selected: list[str] = []
    for index in sorted(selected_indices):
        text = blocks[index][1].strip()
        key = text.casefold()
        if text and key not in seen:
            selected.append(text)
            seen.add(key)
    selected_sections = []
    heading_tags = {"h1", "h2", "h3", "h4", "h5", "h6"}
    for index in sorted(selected_indices):
        tag, label = blocks[index]
        if tag not in heading_tags and not (spec.config_keys and tag == "dt"):
            continue
        label = re.sub(r"\s*[¶]+\s*$", "", label).strip()
        if label and label not in selected_sections:
            selected_sections.append(label)
    return "\n\n".join(selected), selected_sections


def _published_date(extractor: SemanticHTMLExtractor) -> str | None:
    candidates = (
        extractor.meta.get("article:published_time"),
        extractor.meta.get("datepublished"),
        extractor.meta.get("date"),
        extractor.meta.get("time_datetime"),
    )
    for value in candidates:
        if not value:
            continue
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            continue
        if parsed.tzinfo is not None and parsed.utcoffset() is not None:
            return parsed.isoformat()
    return None


def extract_source(response: httpx.Response, spec: SourceSpec) -> dict[str, object]:
    if response.status_code != 200:
        raise ValueError(f"http_status_{response.status_code}")
    content_type = response.headers.get("content-type", "").casefold()
    if "text/html" not in content_type:
        raise ValueError("unexpected_content_type")
    if str(response.url).split(":", 1)[0].casefold() not in {"https", "http"}:
        raise ValueError("unexpected_final_url_scheme")

    extractor = SemanticHTMLExtractor()
    extractor.feed(response.text)
    extractor.close()
    headings = [text for tag, text in extractor.blocks if tag == "h1"]
    title = (
        extractor.meta.get("og:title")
        or extractor.meta.get("twitter:title")
        or (headings[0] if headings else "")
        or extractor.document_title.strip()
    )
    title = re.sub(r"\s*[¶]+\s*$", "", title).strip()
    if not title:
        raise ValueError("page_title_not_found")
    content_blocks = [
        (tag, block_text)
        for tag, block_text in extractor.blocks
        if block_text.casefold() != title.casefold()
    ]
    text, extracted_sections = _extract_topical_text(content_blocks, spec)
    if not text:
        raise ValueError("no_relevant_semantic_content_extracted")

    published_at = _published_date(extractor)
    publication_date = spec.publication_date or (
        published_at[:10] if published_at else None
    )
    return {
        "source_record_id": spec.source_record_id,
        "publisher": spec.publisher,
        "source_url": spec.url,
        "title": title,
        "text": text,
        "summary": None,
        "component": spec.component,
        "categories": list(spec.categories),
        "keywords": list(spec.keywords),
        "published_at": published_at,
        "publication_date": publication_date,
        "source_metadata": {
            "extractor_version": EXTRACTOR_VERSION,
            "http_status": response.status_code,
            "content_type": content_type.split(";", 1)[0],
            "final_url": str(response.url),
            "page_title": title,
            "extracted_sections": extracted_sections,
            "extraction_blocks": ["headings", "paragraphs", "lists", "definitions", "code"],
            "extraction_limitation": "HTML tables and dynamic-only content may be incomplete.",
        },
    }


def collect_sources(
    client: httpx.Client,
    output_dir: Path,
    sources: tuple[SourceSpec, ...] = APPROVED_SOURCES,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records_dir = output_dir / "documents"
    records_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    outcomes: list[dict[str, object]] = []

    for spec in sources:
        outcome: dict[str, object] = {
            "source_record_id": spec.source_record_id,
            "title_hint": spec.title_hint,
            "publisher": spec.publisher,
            "source_url": spec.url,
            "status": "failed",
        }
        try:
            response = client.get(spec.url)
            record = extract_source(response, spec)
            normalized = parse_technical_document_record(record)
            record["source_metadata"] = dict(normalized.source_metadata)
            missing_coverage = [
                term
                for term in spec.coverage_terms
                if term.casefold() not in normalized.text.casefold()
            ]
            status = "partial" if missing_coverage else "collected"
            record_path = records_dir / f"{spec.source_record_id}.json"
            record_path.write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            records.append(record)
            outcome.update(
                {
                    "status": status,
                    "document_id": normalized.document_id,
                    "title": normalized.title,
                    "text_characters": len(normalized.text),
                    "text_words": _word_count(normalized.text),
                    "component": normalized.component,
                    "service": normalized.service,
                    "environment": normalized.environment,
                    "version": normalized.version,
                    "published_at": (
                        normalized.created_at.date().isoformat()
                        if normalized.created_at
                        else normalized.source_metadata.get("publication_date")
                    ),
                    "extracted_sections": normalized.source_metadata.get(
                        "extracted_sections", []
                    ),
                    "missing_coverage": missing_coverage,
                    "metadata_summary": (
                        f"service {normalized.service or '—'}; "
                        f"component {normalized.component or '—'}; "
                        f"environment {normalized.environment or '—'}; "
                        f"version {normalized.version or '—'}"
                    ),
                    "record_path": str(record_path.relative_to(output_dir)),
                }
            )
        except (httpx.HTTPError, ValueError, TechnicalDocumentManifestError) as exc:
            category = str(exc) if isinstance(exc, ValueError) else "request_failed"
            outcome["failure"] = category
        outcomes.append(outcome)

    manifest = {"documents": records}
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_path = output_dir / "collection_report.md"
    lines = [
        "# Curated Kafka and asynchronous-processing evidence collection",
        "",
        (
            f"Extractor: `{EXTRACTOR_VERSION}` (source-aware semantic sections; no universal "
            "word cap; selected publisher-authored blocks are retained whole)."
        ),
        (
            "Generic technical sources have no service, environment, or application version. "
            "Component labels are assigned only to sources directly discussing that subsystem."
        ),
        "Source text contains selected source sections, not an independently authored summary.",
        (
            "Extraction uses semantic HTML headings, paragraphs, lists, definitions, and code. "
            "Repeated exact blocks and common page chrome are omitted; tables or dynamic "
            "material may not retain every relationship."
        ),
        (
            "Kafka offset excerpts document consumer progress checkpoints, not application-level "
            "completion or notification delivery. Those require separate evidence."
        ),
        "",
        (
            "| Status | Source ID | Publisher | URL | Words/chars | Date | "
            "Sections | Metadata | Notes |"
        ),
        "|---|---|---|---|---:|---|---|---|---|",
    ]
    for item in outcomes:
        words = str(item.get("text_words", "—"))
        characters = str(item.get("text_characters", "—"))
        date = str(item.get("published_at") or "—")
        metadata = str(
            item.get("metadata_summary")
            or "service —; component —; environment —; version —"
        )
        sections = ", ".join(str(value) for value in item.get("extracted_sections", [])) or "—"
        notes = str(item.get("failure") or item.get("title") or "")
        missing = item.get("missing_coverage", [])
        if missing:
            notes = f"{notes}; partial coverage (not extracted: {', '.join(map(str, missing))})"
        sections = sections.replace("|", "\\|").replace("\n", " ")
        metadata = metadata.replace("|", "\\|").replace("\n", " ")
        notes = notes.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {item['status']} | `{item['source_record_id']}` | "
            f"{item['publisher']} | {item['source_url']} | {words} / {characters} | "
            f"{date} | {sections} | {metadata} | {notes} |"
        )
    lines.extend(
        [
            "",
            (
                f"Normalized records: {len(records)} / {len(sources)} "
                "(statuses distinguish complete, partial, and failed extraction)."
            ),
            f"Manifest: `{manifest_path.name}`. No ingestion was performed by this workflow.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"records": records, "outcomes": outcomes, "manifest_path": manifest_path}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "staging" / "kafka_async",
    )
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    with httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(args.timeout),
        headers={"User-Agent": "IncidentIQ-curated-technical-evidence/1.0"},
    ) as client:
        result = collect_sources(client, args.output_dir)
    normalized = sum(
        item["status"] in {"collected", "partial"} for item in result["outcomes"]
    )
    partial = sum(item["status"] == "partial" for item in result["outcomes"])
    failed = sum(item["status"] == "failed" for item in result["outcomes"])
    print(
        f"Normalized sources: {normalized}/{len(APPROVED_SOURCES)} "
        f"(complete={normalized - partial}, partial={partial}, failed={failed})"
    )
    print(f"Manifest: {result['manifest_path']}")
    print(f"Report: {args.output_dir / 'collection_report.md'}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
