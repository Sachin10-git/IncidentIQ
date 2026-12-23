"""Source-aware chunking for normalized IncidentIQ documents."""

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from uuid import NAMESPACE_URL, uuid5

from transformers import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from app.schemas.chunk import CHUNKING_VERSION, DocumentChunk
from app.schemas.document import NormalizedDocument

MODEL_NAME = "BAAI/bge-small-en-v1.5"


class ChunkingError(ValueError):
    """Raised when normalized text cannot be chunked safely."""


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Configurable limits and overlap values for source-aware chunking."""

    target_min_tokens: int = 400
    target_max_tokens: int = 450
    hard_max_tokens: int = 480
    model_max_tokens: int = 512
    github_overlap_tokens: int = 70
    postmortem_overlap_tokens: int = 30
    synthetic_overlap_tokens: int = 0
    chunking_version: str = CHUNKING_VERSION
    tokenizer_name: str = MODEL_NAME

    def __post_init__(self) -> None:
        if not 1 <= self.target_min_tokens <= self.target_max_tokens:
            raise ValueError("Target token limits are invalid.")
        if self.target_max_tokens > self.hard_max_tokens:
            raise ValueError("target_max_tokens must not exceed hard_max_tokens.")
        if self.hard_max_tokens > self.model_max_tokens:
            raise ValueError("hard_max_tokens must not exceed model_max_tokens.")
        if self.github_overlap_tokens < 0:
            raise ValueError("GitHub overlap must not be negative.")
        if self.postmortem_overlap_tokens < 0:
            raise ValueError("Postmortem overlap must not be negative.")
        if self.synthetic_overlap_tokens != 0:
            raise ValueError("Synthetic overlap must be zero in the initial configuration.")
        if not self.tokenizer_name.strip():
            raise ValueError("tokenizer_name must not be empty.")

    def effective_chunking_version(self) -> str:
        """Return a version identity containing relevant limits and tokenizer."""

        identity = "\n".join(
            [
                CHUNKING_VERSION,
                str(self.target_min_tokens),
                str(self.target_max_tokens),
                str(self.hard_max_tokens),
                str(self.model_max_tokens),
                str(self.github_overlap_tokens),
                str(self.postmortem_overlap_tokens),
                str(self.synthetic_overlap_tokens),
                self.tokenizer_name,
            ]
        )
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
        return f"{CHUNKING_VERSION}-{digest}"


@dataclass(frozen=True, slots=True)
class _SemanticUnit:
    text: str
    section_title: str | None = None


_tokenizer_cache: PreTrainedTokenizerBase | None = None


def get_chunk_tokenizer(
    tokenizer_name: str = MODEL_NAME,
) -> PreTrainedTokenizerBase:
    """Load the cached BGE tokenizer locally without downloading."""

    global _tokenizer_cache
    if _tokenizer_cache is not None:
        return _tokenizer_cache

    try:
        _tokenizer_cache = AutoTokenizer.from_pretrained(
            tokenizer_name,
            local_files_only=True,
        )
    except Exception as exc:
        raise ChunkingError(f"Could not load cached tokenizer '{tokenizer_name}': {exc}") from exc
    return _tokenizer_cache


def count_tokens(text: str, config: ChunkingConfig | None = None) -> int:
    """Count tokens including special tokens."""

    if not isinstance(text, str) or text == "":
        raise ChunkingError("Cannot count tokens for empty text.")
    active_config = config or ChunkingConfig()
    tokenizer = get_chunk_tokenizer(active_config.tokenizer_name)
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
    )
    return len(encoded["input_ids"])


def _iso_datetime(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat()


def _context_header(document: NormalizedDocument) -> tuple[str, str | None]:
    """Build source-specific embedding context for every chunk."""

    if document.source_type == "postmortem":
        lines = [
            "Source: postmortem",
            f"Title: {document.title}",
        ]
        if document.summary:
            lines.append(f"Summary: {document.summary}")
        if document.service:
            lines.append(f"Product: {document.service}")
        if document.source_metadata.get("company"):
            lines.append(f"Company: {document.source_metadata['company']}")
        if document.incident_start:
            lines.append(f"Incident start: {_iso_datetime(document.incident_start)}")
        if document.incident_end:
            lines.append(f"Incident end: {_iso_datetime(document.incident_end)}")
        if document.source_url:
            lines.append(f"Source URL: {document.source_url}")
        if document.archive_url:
            lines.append(f"Archive URL: {document.archive_url}")
        if document.categories:
            lines.append(f"Categories: {', '.join(document.categories)}")
        if document.keywords:
            lines.append(f"Keywords: {', '.join(document.keywords)}")
        return "\n".join(lines), None

    if document.source_type == "github_issue":
        lines = [
            "Source: github_issue",
            f"Title: {document.title}",
        ]
        if document.repository:
            lines.append(f"Repository: {document.repository}")
        if document.issue_number is not None:
            lines.append(f"Issue: #{document.issue_number}")
        if document.labels:
            lines.append(f"Labels: {', '.join(document.labels)}")
        if document.issue_state:
            lines.append(f"State: {document.issue_state}")
        if document.created_at:
            lines.append(f"Created: {_iso_datetime(document.created_at)}")
        if document.updated_at:
            lines.append(f"Updated: {_iso_datetime(document.updated_at)}")
        if document.source_url:
            lines.append(f"Source URL: {document.source_url}")
        if document.api_url:
            lines.append(f"API URL: {document.api_url}")
        return "\n".join(lines), None

    if document.source_type == "technical_document":
        lines = [
            "Source: technical_document",
            f"Title: {document.title}",
            f"Publisher: {document.source_name}",
        ]
        if document.summary:
            lines.append(f"Summary: {document.summary}")
        if document.source_url:
            lines.append(f"Source URL: {document.source_url}")
        if document.component:
            lines.append(f"Component: {document.component}")
        if document.categories:
            lines.append(f"Categories: {', '.join(document.categories)}")
        if document.keywords:
            lines.append(f"Keywords: {', '.join(document.keywords)}")
        return "\n".join(lines), None

    lines = [
        "Source: synthetic",
        f"Scenario: {document.scenario_id or 'unknown'}",
        f"Title: {document.title}",
        f"Document type: {document.document_type}",
    ]
    if document.service:
        lines.append(f"Service: {document.service}")
    if document.component:
        lines.append(f"Component: {document.component}")
    if document.environment:
        lines.append(f"Environment: {document.environment}")
    if document.version:
        lines.append(f"Version: {document.version}")
    if document.created_at:
        lines.append(f"Created: {_iso_datetime(document.created_at)}")
    if document.updated_at:
        lines.append(f"Updated: {_iso_datetime(document.updated_at)}")
    return "\n".join(lines), None


def _compose_text(header: str, body_units: list[_SemanticUnit]) -> str:
    body = "\n\n".join(unit.text.strip() for unit in body_units if unit.text.strip())
    if body:
        return f"{header}\n\n{body}"
    return header


def _truncate_text(text: str, max_tokens: int, config: ChunkingConfig) -> str:
    """Find the longest character prefix that fits max_tokens."""

    if count_tokens(text, config) <= max_tokens:
        return text
    if not text:
        return ""

    low = 1
    high = len(text)
    best = ""
    while low <= high:
        middle = (low + high) // 2
        candidate = text[:middle]
        if count_tokens(candidate, config) <= max_tokens:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


def _split_by_character_budget(
    text: str,
    max_body_tokens: int,
    config: ChunkingConfig,
) -> list[str]:
    """Split arbitrary indivisible text without dropping characters."""

    if not text:
        return []
    pieces: list[str] = []
    remaining = text
    while remaining:
        piece = _truncate_text(remaining, max_body_tokens, config)
        if not piece:
            raise ChunkingError(
                "An indivisible text segment cannot fit within the hard token limit."
            )
        pieces.append(piece)
        remaining = remaining[len(piece) :]
    return pieces


def _take_overlap(text: str, overlap_tokens: int, config: ChunkingConfig) -> str:
    """Take a token-bounded suffix of existing text for overlap."""

    if overlap_tokens <= 0 or not text:
        return ""

    low = 1
    high = len(text)
    best = ""
    while low <= high:
        middle = (low + high) // 2
        candidate = text[-middle:]
        candidate_count = count_tokens(candidate, config)
        if candidate_count <= overlap_tokens:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


def _split_postmortem_units(document: NormalizedDocument) -> list[_SemanticUnit]:
    """Split postmortem description into paragraph units."""

    paragraphs = re.split(r"\n\s*\n", document.text.strip())
    units: list[_SemanticUnit] = []
    current = ""
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if not current:
            current = paragraph
        elif len((current + "\n\n" + paragraph).strip()) <= 1200:
            current = current + "\n\n" + paragraph
        else:
            units.append(_SemanticUnit(text=current))
            current = paragraph
    if current:
        units.append(_SemanticUnit(text=current))
    return units


def _split_markdown_units(document: NormalizedDocument) -> list[_SemanticUnit]:
    """Split GitHub Markdown at headings and blank-line semantic boundaries."""

    text = document.text.strip()
    if not text:
        raise ChunkingError("GitHub issue text must not be empty.")

    lines = text.splitlines()
    units: list[_SemanticUnit] = []
    current_heading: str | None = None
    body_lines: list[str] = []
    index = 0

    def flush_section() -> None:
        nonlocal body_lines
        body = "\n".join(body_lines).strip()
        body_lines = []
        if current_heading:
            if body:
                units.append(
                    _SemanticUnit(
                        text=f"{current_heading}\n\n{body}",
                        section_title=current_heading,
                    )
                )
            else:
                units.append(
                    _SemanticUnit(
                        text=current_heading,
                        section_title=current_heading,
                    )
                )
        elif body:
            units.append(_SemanticUnit(text=body, section_title=None))

    while index < len(lines):
        line = lines[index]

        if re.match(r"^#{1,6}\s+", line):
            flush_section()
            current_heading = line.strip()
            index += 1
            continue

        fence_match = re.match(r"^(```+|~~~+)(.*)$", line)
        if fence_match:
            fence_marker = fence_match.group(1)
            fence_lines = [line]
            index += 1
            closing_pattern = re.compile(rf"^\s*{re.escape(fence_marker)}\s*$")
            while index < len(lines):
                fence_lines.append(lines[index])
                if closing_pattern.match(lines[index]):
                    index += 1
                    break
                index += 1

            fence_text = "\n".join(fence_lines).strip()
            body_lines.append(fence_text)
            continue

        if not line.strip():
            index += 1
            continue

        body_lines.append(line)
        index += 1

    flush_section()
    if not units:
        units.append(_SemanticUnit(text=text))
    return units


def _split_synthetic_units(document: NormalizedDocument) -> list[_SemanticUnit]:
    """Preserve synthetic title and flattened content section boundaries."""

    lines = document.text.strip().splitlines()
    if not lines:
        raise ChunkingError("Synthetic document text must not be empty.")

    units: list[_SemanticUnit] = []
    current: list[str] = []
    current_section: str | None = None

    for line in lines:
        if line and not line.startswith((" ", "\t")) and ":" in line:
            if current:
                units.append(
                    _SemanticUnit(
                        text="\n".join(current).strip(),
                        section_title=current_section,
                    )
                )
                current = []
            current_section = line.split(":", 1)[0].strip()
            current.append(line)
        else:
            current.append(line)

    if current:
        units.append(
            _SemanticUnit(
                text="\n".join(current).strip(),
                section_title=current_section,
            )
        )
    return units


def _split_fenced_unit(
    unit: _SemanticUnit,
    max_body_tokens: int,
    config: ChunkingConfig,
) -> list[_SemanticUnit]:
    """Split an oversized fenced code block while preserving fence context."""

    lines = unit.text.splitlines()
    fence_index = next(
        (index for index, line in enumerate(lines) if re.match(r"^(```+|~~~+)(.*)$", line)),
        None,
    )
    if fence_index is None:
        return [
            _SemanticUnit(text=piece, section_title=unit.section_title)
            for piece in _split_by_character_budget(
                unit.text,
                max_body_tokens,
                config,
            )
        ]

    opening_match = re.match(r"^(```+|~~~+)(.*)$", lines[fence_index])
    if not opening_match:
        return [
            _SemanticUnit(text=piece, section_title=unit.section_title)
            for piece in _split_by_character_budget(
                unit.text,
                max_body_tokens,
                config,
            )
        ]

    marker = opening_match.group(1)
    fence_info = opening_match.group(2).strip()
    closing_index = len(lines) - 1
    closing_pattern = re.compile(rf"^\s*{re.escape(marker)}\s*$")
    originally_closed = (
        closing_index > fence_index and closing_pattern.match(lines[closing_index]) is not None
    )
    if originally_closed:
        code_lines = lines[fence_index + 1 : -1]
        closing_text: str | None = lines[closing_index]
    else:
        code_lines = lines[fence_index + 1 :]
        closing_text = None

    opening_text = marker + (f" {fence_info}" if fence_info else "")
    code_text = "\n".join(code_lines)
    prefix_text = "\n".join(lines[:fence_index]).strip()
    wrapper_text = opening_text + "\n"
    if closing_text is not None:
        wrapper_text += "\n" + closing_text
    if prefix_text:
        wrapper_text = prefix_text + "\n\n" + wrapper_text
    wrapper_count = count_tokens(wrapper_text, config)
    inner_limit = max(max_body_tokens - wrapper_count, 1)
    inner_parts = _split_by_character_budget(
        code_text,
        inner_limit,
        config,
    )

    pieces: list[_SemanticUnit] = []
    for inner in inner_parts:
        fenced_piece = f"{opening_text}\n{inner}"
        if closing_text is not None:
            if not fenced_piece.endswith("\n"):
                fenced_piece += "\n"
            fenced_piece += closing_text
        if prefix_text:
            fenced_piece = f"{prefix_text}\n\n{fenced_piece}"
        pieces.append(
            _SemanticUnit(
                text=fenced_piece,
                section_title=unit.section_title,
            )
        )
    return pieces


def _pack_units(
    document: NormalizedDocument,
    units: list[_SemanticUnit],
    overlap_tokens: int,
    config: ChunkingConfig,
) -> list[tuple[str, str | None]]:
    """Pack semantic units under the hard token limit."""

    header, _ = _context_header(document)
    header_count = count_tokens(header, config)
    if header_count >= config.hard_max_tokens:
        raise ChunkingError(
            f"Source context for document '{document.document_id}' exceeds the hard token limit."
        )

    separator = "\n\n"
    body_limit = config.hard_max_tokens - header_count - count_tokens(separator, config)
    if body_limit <= 0:
        raise ChunkingError("No body token budget remains after source context.")

    normalized_units: list[_SemanticUnit] = []
    for unit in units:
        if not unit.text.strip():
            continue
        unit_count = count_tokens(unit.text, config)
        if unit_count <= body_limit:
            normalized_units.append(unit)
            continue

        first_line = unit.text.splitlines()[0] if unit.text else ""
        if re.match(r"^(```+|~~~+)", first_line):
            split_units = _split_fenced_unit(unit, body_limit, config)
        else:
            split_units = [
                _SemanticUnit(
                    text=piece,
                    section_title=unit.section_title,
                )
                for piece in _split_by_character_budget(
                    unit.text,
                    body_limit,
                    config,
                )
            ]
        normalized_units.extend(split_units)

    if not normalized_units:
        raise ChunkingError(f"Document '{document.document_id}' produced no non-empty chunk units.")

    chunk_units: list[list[_SemanticUnit]] = []
    current: list[_SemanticUnit] = []

    for unit in normalized_units:
        candidate = current + [unit]
        candidate_text = _compose_text(header, candidate)
        if count_tokens(candidate_text, config) <= config.hard_max_tokens:
            current = candidate
            continue

        if current:
            chunk_units.append(current)
            previous_body = "\n\n".join(item.text for item in current)
            overlap_text = _take_overlap(previous_body, overlap_tokens, config)
            if overlap_text:
                overlap_unit = _SemanticUnit(
                    text=overlap_text,
                    section_title=current[-1].section_title,
                )
                current = [overlap_unit]
            else:
                current = []

            candidate = current + [unit]
            candidate_text = _compose_text(header, candidate)
            if count_tokens(candidate_text, config) <= config.hard_max_tokens:
                current = candidate
                continue

        current = [unit]
        if count_tokens(_compose_text(header, current), config) > config.hard_max_tokens:
            raise ChunkingError(
                f"Semantic unit in document '{document.document_id}' "
                "cannot fit after context is added."
            )

    if current:
        chunk_units.append(current)

    if not chunk_units:
        raise ChunkingError(f"Document '{document.document_id}' produced no chunks.")

    return [
        (
            _compose_text(header, units_for_chunk),
            units_for_chunk[-1].section_title,
        )
        for units_for_chunk in chunk_units
    ]


def _deterministic_chunk_id(
    document: NormalizedDocument,
    chunking_version: str,
    chunk_index: int,
    text: str,
) -> str:
    """Create a stable content-addressed chunk identifier."""

    identity = "\n".join(
        [
            document.document_id,
            chunking_version,
            str(chunk_index),
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
        ]
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def chunk_id_to_qdrant_uuid(chunk_id: str) -> str:
    """Map a SHA-256 chunk ID to a deterministic RFC 4122 UUID."""

    if not isinstance(chunk_id, str) or len(chunk_id) != 64:
        raise ChunkingError("chunk_id must be a 64-character SHA-256 value.")
    if any(character not in "0123456789abcdef" for character in chunk_id.lower()):
        raise ChunkingError("chunk_id must contain hexadecimal characters.")
    return str(uuid5(NAMESPACE_URL, f"incidentiq-chunk:{chunk_id.lower()}"))


def chunk_document(
    document: NormalizedDocument,
    config: ChunkingConfig | None = None,
) -> list[DocumentChunk]:
    """Chunk one normalized document using its source-aware strategy."""

    if not isinstance(document, NormalizedDocument):
        raise ChunkingError("chunk_document requires a NormalizedDocument.")
    if not document.text or not document.text.strip():
        raise ChunkingError(f"Document '{document.document_id}' has empty text.")

    active_config = config or ChunkingConfig()

    if document.source_type == "postmortem":
        units = _split_postmortem_units(document)
        overlap = active_config.postmortem_overlap_tokens
    elif document.source_type == "github_issue":
        units = _split_markdown_units(document)
        overlap = active_config.github_overlap_tokens
    elif document.source_type == "technical_document":
        units = _split_markdown_units(document)
        overlap = active_config.postmortem_overlap_tokens
    elif document.source_type == "synthetic":
        units = _split_synthetic_units(document)
        overlap = active_config.synthetic_overlap_tokens
    else:
        raise ChunkingError(f"Unsupported source_type: {document.source_type}")

    packed = _pack_units(document, units, overlap, active_config)
    chunk_count = len(packed)
    effective_chunking_version = active_config.effective_chunking_version()

    chunks: list[DocumentChunk] = []
    for chunk_index, (chunk_text, section_title) in enumerate(packed):
        token_count = count_tokens(chunk_text, active_config)
        if token_count > active_config.hard_max_tokens:
            raise ChunkingError(
                f"Generated chunk {chunk_index} for '{document.document_id}' "
                f"has {token_count} tokens; limit is {active_config.hard_max_tokens}."
            )
        chunk_id = _deterministic_chunk_id(
            document,
            effective_chunking_version,
            chunk_index,
            chunk_text,
        )
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                qdrant_point_id=chunk_id_to_qdrant_uuid(chunk_id),
                document_id=document.document_id,
                chunk_index=chunk_index,
                chunk_count=chunk_count,
                text=chunk_text,
                token_count=token_count,
                section_title=section_title,
                source_type=document.source_type,
                source_name=document.source_name,
                source_url=document.source_url,
                api_url=document.api_url,
                service=document.service,
                component=document.component,
                environment=document.environment,
                version=document.version,
                scenario_id=document.scenario_id,
                collected_at=document.collected_at,
                created_at=document.created_at,
                updated_at=document.updated_at,
                incident_start=document.incident_start,
                incident_end=document.incident_end,
                issue_state=document.issue_state,
                summary=document.summary,
                is_synthetic=document.is_synthetic,
                document_type=document.document_type,
                repository=document.repository,
                issue_number=document.issue_number,
                source_record_id=document.source_record_id,
                source_record_hash=document.source_record_hash,
                archive_url=document.archive_url,
                labels=list(document.labels),
                categories=list(document.categories),
                keywords=list(document.keywords),
                source_metadata=dict(document.source_metadata),
                chunking_version=effective_chunking_version,
            )
        )
    return chunks


def chunk_documents(
    documents: list[NormalizedDocument],
    config: ChunkingConfig | None = None,
) -> list[DocumentChunk]:
    """Chunk multiple normalized documents in input order."""

    chunks: list[DocumentChunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, config))
    return chunks
