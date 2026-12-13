"""Parser for raw Postmortems.app JSON records."""

import re
from typing import Any
from uuid import UUID

from app.schemas.document import NormalizedDocument

from .common import (
    ParserValidationError,
    canonical_sha256,
    parse_timezone_datetime,
    require_non_empty_string,
)

CANONICAL_UUID_PATTERN = re.compile(
    r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-"
    r"[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}",
    re.ASCII,
)


def parse_postmortem_record(record: dict[str, Any]) -> NormalizedDocument:
    """Convert one raw Postmortems.app JSON object into a normalized document."""

    if not isinstance(record, dict):
        raise ParserValidationError("Postmortem input must be a JSON object.")

    uuid_value = require_non_empty_string(record.get("UUID"), "UUID")
    if CANONICAL_UUID_PATTERN.fullmatch(uuid_value) is None:
        raise ParserValidationError("UUID must use canonical hyphenated format.")
    try:
        normalized_uuid = str(UUID(uuid_value)).lower()
    except (ValueError, AttributeError) as exc:
        raise ParserValidationError("UUID must be a valid canonical UUID.") from exc

    title = require_non_empty_string(record.get("Title"), "Title")
    text = require_non_empty_string(record.get("Description"), "Description")
    summary_value = record.get("Summary")
    summary = (
        summary_value.strip() if isinstance(summary_value, str) and summary_value.strip() else None
    )

    source_url = record.get("URL")
    if source_url is not None and not isinstance(source_url, str):
        raise ParserValidationError("URL must be a string or null.")
    source_url = source_url.strip() if isinstance(source_url, str) and source_url.strip() else None

    archive_url = record.get("ArchiveURL")
    if archive_url is not None and not isinstance(archive_url, str):
        raise ParserValidationError("ArchiveURL must be a string or null.")
    archive_url = (
        archive_url.strip() if isinstance(archive_url, str) and archive_url.strip() else None
    )

    company = record.get("Company")
    product = record.get("Product")

    categories = record.get("Categories")
    keywords = record.get("Keywords")
    if categories is not None and not isinstance(categories, list):
        raise ParserValidationError("Categories must be an array or null.")
    if keywords is not None and not isinstance(keywords, list):
        raise ParserValidationError("Keywords must be an array or null.")

    normalized_categories = [
        item.strip() for item in (categories or []) if isinstance(item, str) and item.strip()
    ]
    normalized_keywords = [
        item.strip() for item in (keywords or []) if isinstance(item, str) and item.strip()
    ]

    return NormalizedDocument(
        document_id=f"postmortem:{normalized_uuid}",
        schema_version="1.0",
        source_type="postmortem",
        source_name="Postmortems.app",
        source_record_id=normalized_uuid,
        source_url=source_url,
        api_url=None,
        collected_at=parse_timezone_datetime(
            record.get("SourceFetchedAt"),
            "SourceFetchedAt",
        ),
        title=title,
        summary=summary,
        text=text,
        service=product.strip() if isinstance(product, str) and product.strip() else None,
        component=None,
        environment=None,
        version=None,
        created_at=parse_timezone_datetime(
            record.get("SourcePublishedAt"),
            "SourcePublishedAt",
            allow_sentinel=True,
        ),
        updated_at=None,
        incident_start=parse_timezone_datetime(
            record.get("StartTime"),
            "StartTime",
            allow_sentinel=True,
        ),
        incident_end=parse_timezone_datetime(
            record.get("EndTime"),
            "EndTime",
            allow_sentinel=True,
        ),
        document_type="postmortem",
        labels=[],
        categories=normalized_categories,
        keywords=normalized_keywords,
        repository=None,
        issue_number=None,
        issue_state=None,
        scenario_id=None,
        is_synthetic=False,
        source_record_hash=canonical_sha256(record),
        archive_url=archive_url,
        source_metadata={
            "company": company if isinstance(company, str) and company.strip() else None,
            "product": product if isinstance(product, str) and product.strip() else None,
        },
    )
