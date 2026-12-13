"""Parser for normalized GitHub issue records."""

from typing import Any

from app.schemas.document import NormalizedDocument

from .common import (
    ParserValidationError,
    canonical_sha256,
    parse_timezone_datetime,
    require_dict,
    require_non_empty_string,
)


def parse_github_issue_record(record: dict[str, Any]) -> NormalizedDocument:
    """Convert one raw GitHub issue JSON object into a normalized document."""

    if not isinstance(record, dict):
        raise ParserValidationError("GitHub issue input must be a JSON object.")

    source = require_dict(record.get("source"), "source")
    issue = require_dict(record.get("issue"), "issue")

    repository = require_non_empty_string(source.get("repository"), "source.repository")
    issue_number = issue.get("number")
    if not isinstance(issue_number, int) or isinstance(issue_number, bool) or issue_number <= 0:
        raise ParserValidationError("issue.number must be a positive integer.")

    title = require_non_empty_string(issue.get("title"), "issue.title")
    body = issue.get("body")
    if body is not None and not isinstance(body, str):
        raise ParserValidationError("issue.body must be a string or null.")
    text = body.strip() if isinstance(body, str) and body.strip() else title

    state = issue.get("state")
    if state is not None and not isinstance(state, str):
        raise ParserValidationError("issue.state must be a string or null.")
    state = state.strip() if isinstance(state, str) and state.strip() else None

    source_url = issue.get("html_url")
    api_url = issue.get("api_url")
    if source_url is not None and not isinstance(source_url, str):
        raise ParserValidationError("issue.html_url must be a string or null.")
    if api_url is not None and not isinstance(api_url, str):
        raise ParserValidationError("issue.api_url must be a string or null.")
    source_url = source_url.strip() if isinstance(source_url, str) and source_url.strip() else None
    api_url = api_url.strip() if isinstance(api_url, str) and api_url.strip() else None

    labels_payload = issue.get("labels")
    if labels_payload is None:
        labels_payload = []
    if not isinstance(labels_payload, list):
        raise ParserValidationError("issue.labels must be an array.")

    labels: list[str] = []
    for label in labels_payload:
        if isinstance(label, str):
            name = label
        elif isinstance(label, dict):
            name = label.get("name")
        else:
            raise ParserValidationError("Issue label entries must be objects or strings.")
        if isinstance(name, str) and name.strip() and name.strip() not in labels:
            labels.append(name.strip())

    confirmed_incident = source.get("confirmed_incident")
    record_type = source.get("record_type")
    provider = source.get("provider")
    source_name = source.get("name")
    if not isinstance(source_name, str) or not source_name.strip():
        source_name = "GitHub Issues"

    source_record_id = f"{repository}#{issue_number}"
    return NormalizedDocument(
        document_id=f"github_issue:{repository}:{issue_number}",
        schema_version="1.0",
        source_type="github_issue",
        source_name=source_name,
        source_record_id=source_record_id,
        source_url=source_url,
        api_url=api_url,
        collected_at=parse_timezone_datetime(
            source.get("collected_at"),
            "source.collected_at",
        ),
        title=title,
        summary=None,
        text=text,
        service=None,
        component=None,
        environment=None,
        version=None,
        created_at=parse_timezone_datetime(
            issue.get("created_at"),
            "issue.created_at",
        ),
        updated_at=parse_timezone_datetime(
            issue.get("updated_at"),
            "issue.updated_at",
        ),
        incident_start=None,
        incident_end=None,
        document_type="github_issue",
        labels=labels,
        categories=[],
        keywords=[],
        repository=repository,
        issue_number=issue_number,
        issue_state=state,
        scenario_id=None,
        is_synthetic=False,
        source_record_hash=canonical_sha256(record),
        archive_url=None,
        source_metadata={
            "provider": provider if isinstance(provider, str) else None,
            "record_type": record_type if isinstance(record_type, str) else None,
            "confirmed_incident": confirmed_incident,
        },
    )
