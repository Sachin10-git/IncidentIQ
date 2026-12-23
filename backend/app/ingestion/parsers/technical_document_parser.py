"""Strict parser for explicitly curated public technical documents."""

import hashlib
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.schemas.document import NormalizedDocument

from .common import canonical_sha256


class TechnicalDocumentManifestError(ValueError):
    """Raised when a curated technical-document manifest is invalid."""


class TechnicalDocumentRecord(BaseModel):
    """Allow-listed raw manifest record; unsupported fields are rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_record_id: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    summary: str | None = None
    component: str | None = None
    categories: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    published_at: datetime | None = None
    publication_date: date | None = None
    source_metadata: dict[str, object] = Field(default_factory=dict)


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower(), flags=re.ASCII).strip("-")
    return slug or "source"


def _validate_source_url(value: str) -> str:
    normalized = value.strip()
    try:
        parts = urlsplit(normalized)
        valid = (
            parts.scheme in {"http", "https"}
            and bool(parts.hostname)
            and parts.username is None
            and parts.password is None
        )
    except ValueError:
        valid = False
    if not valid:
        raise TechnicalDocumentManifestError("source_url must be an absolute HTTP(S) URL.")
    return normalized


def parse_technical_document_record(record: dict[str, Any]) -> NormalizedDocument:
    """Normalize one allow-listed manifest record with deterministic identity."""

    if not isinstance(record, dict):
        raise TechnicalDocumentManifestError("Technical-document entries must be JSON objects.")
    try:
        parsed = TechnicalDocumentRecord.model_validate(record)
    except ValidationError as exc:
        raise TechnicalDocumentManifestError(
            "Technical-document entry failed schema validation."
        ) from exc

    publisher = parsed.publisher.strip()
    source_record_id = parsed.source_record_id.strip()
    source_url = _validate_source_url(parsed.source_url)
    identity = f"{publisher.casefold()}\n{source_record_id.casefold()}"
    identity_hash = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    document_id = (
        f"technical_document:{_slug(publisher)}:{_slug(source_record_id)}-{identity_hash}"
    )
    source_metadata = dict(parsed.source_metadata)
    if parsed.publication_date is not None:
        source_metadata["publication_date"] = parsed.publication_date.isoformat()
    source_metadata["content_sha256"] = hashlib.sha256(
        parsed.text.strip().encode("utf-8")
    ).hexdigest()

    try:
        return NormalizedDocument(
            document_id=document_id,
            source_type="technical_document",
            source_name=publisher,
            source_record_id=source_record_id,
            source_url=source_url,
            title=parsed.title,
            summary=parsed.summary,
            text=parsed.text,
            service=None,
            component=parsed.component,
            environment=None,
            version=None,
            created_at=parsed.published_at,
            document_type="technical_document",
            categories=list(parsed.categories),
            keywords=list(parsed.keywords),
            scenario_id=None,
            is_synthetic=False,
            source_record_hash=canonical_sha256(record),
            source_metadata=source_metadata,
        )
    except ValidationError as exc:
        raise TechnicalDocumentManifestError(
            "Technical-document entry failed normalization."
        ) from exc


def parse_technical_document_manifest(manifest_path: Path) -> list[NormalizedDocument]:
    """Load a JSON manifest with an explicit ``documents`` list."""

    path = Path(manifest_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise TechnicalDocumentManifestError("Could not read valid UTF-8 JSON manifest.") from exc
    if (
        not isinstance(data, dict)
        or set(data) != {"documents"}
        or not isinstance(data["documents"], list)
    ):
        raise TechnicalDocumentManifestError(
            "Manifest must contain only a top-level 'documents' array."
        )

    documents = [parse_technical_document_record(item) for item in data["documents"]]
    ids = [document.document_id for document in documents]
    if len(ids) != len(set(ids)):
        raise TechnicalDocumentManifestError("Manifest contains duplicate source identities.")
    return documents
