"""Extract and validate answer citations against prompt-supplied evidence."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.citation import (
    CitationValidationResult,
    CitationValidationSummary,
    EvidenceCitation,
    InvalidEvidenceReference,
)
from app.schemas.generation import GenerationResponse
from app.schemas.prompt import StructuredPrompt

_CITATION_LIKE_PATTERN = re.compile(
    r"\[(?P<ascii_body>\s*[Ee][^\]\r\n]*)\]"
    r"|(?<![\w*])\*\*(?P<bold_body>E[1-9][0-9]*)\*\*(?![\w*])"
    r"|(?<![\w])\((?P<parenthetical_body>E[1-9][0-9]*)\)(?![\w])"
    r"|(?<![\w`])`(?P<backtick_body>E[1-9][0-9]*)`(?![\w`])"
    r"|【(?P<unicode_body>\s*[Ee][^】\r\n]*)】"
)
_EVIDENCE_ID_PATTERN = re.compile(r"E[1-9][0-9]*\Z")


class CitationValidationError(ValueError):
    """Raised when answer, prompt, or evidence inputs are invalid."""


@dataclass(slots=True)
class _ExtractedReference:
    """One deduplicated reference and its occurrence count."""

    citation_id: str
    reference_text: str
    body: str
    occurrence_count: int = 1


def _extract_unique_references(answer: str) -> tuple[list[_ExtractedReference], int]:
    references: list[_ExtractedReference] = []
    by_text: dict[str, _ExtractedReference] = {}
    occurrence_count = 0

    for match in _CITATION_LIKE_PATTERN.finditer(answer):
        occurrence_count += 1
        reference_text = match.group(0)
        existing = by_text.get(reference_text)
        if existing is not None:
            existing.occurrence_count += 1
            continue

        reference = _ExtractedReference(
            citation_id=f"C{len(references) + 1}",
            reference_text=reference_text,
            body=(
                match.group("ascii_body")
                or match.group("unicode_body")
                or match.group("bold_body")
                or match.group("parenthetical_body")
                or match.group("backtick_body")
            ),
        )
        references.append(reference)
        by_text[reference_text] = reference

    return references, occurrence_count


def validate_answer_citations(
    generation: GenerationResponse | str,
    prompt: StructuredPrompt,
    evidence: Sequence[RetrievalResult],
) -> CitationValidationResult:
    """Resolve answer references only to evidence included in the supplied prompt.

    Task 3 assigns evidence IDs by retrieval order and records which IDs made it
    into the prompt. This function reproduces that ID mapping and only resolves
    references present in ``prompt.included_evidence_ids``. It never queries
    Qdrant, calls a model, or trusts URLs and identifiers written in the answer.
    """

    if isinstance(generation, GenerationResponse):
        answer_text = generation.answer_text
    elif isinstance(generation, str):
        answer_text = generation
    else:
        raise CitationValidationError("generation must be a GenerationResponse or answer string.")
    if not isinstance(prompt, StructuredPrompt):
        raise CitationValidationError("prompt must be a StructuredPrompt.")
    if isinstance(evidence, (str, bytes)) or not isinstance(evidence, Sequence):
        raise CitationValidationError("evidence must be a sequence of Task 2 retrieval results.")
    for index, item in enumerate(evidence, start=1):
        if not isinstance(item, RetrievalResult):
            raise CitationValidationError(
                f"Evidence item {index} must be a Task 2 RetrievalResult."
            )

    included_ids = set(prompt.included_evidence_ids)
    evidence_by_id = {
        f"E{index}": item
        for index, item in enumerate(evidence, start=1)
        if f"E{index}" in included_ids
    }
    references, total_occurrences = _extract_unique_references(answer_text)
    valid_citations: list[EvidenceCitation] = []
    invalid_references: list[InvalidEvidenceReference] = []
    unique_evidence_ids: list[str] = []

    for reference in references:
        body = reference.body.strip()
        syntactically_valid = _EVIDENCE_ID_PATTERN.fullmatch(body) is not None
        evidence_id = body if syntactically_valid else None
        if evidence_id is not None and evidence_id not in unique_evidence_ids:
            unique_evidence_ids.append(evidence_id)

        retrieved_item = evidence_by_id.get(evidence_id) if evidence_id is not None else None
        if retrieved_item is not None and (
            retrieved_item.rank < 1
            or not retrieved_item.document_id
            or not retrieved_item.chunk_id
            or not retrieved_item.source_type
        ):
            invalid_references.append(
                InvalidEvidenceReference(
                    citation_id=reference.citation_id,
                    reference_text=reference.reference_text,
                    evidence_id=evidence_id,
                    reason="missing_provenance",
                    occurrence_count=reference.occurrence_count,
                )
            )
            continue

        if retrieved_item is not None:
            valid_citations.append(
                EvidenceCitation(
                    citation_id=reference.citation_id,
                    evidence_id=evidence_id,
                    rank=retrieved_item.rank,
                    document_id=retrieved_item.document_id,
                    chunk_id=retrieved_item.chunk_id,
                    source_type=retrieved_item.source_type,
                    source_name=retrieved_item.source_name,
                    source_url=retrieved_item.source_url,
                    service=retrieved_item.service,
                    component=retrieved_item.component,
                    environment=retrieved_item.environment,
                    occurrence_count=reference.occurrence_count,
                )
            )
            continue

        invalid_references.append(
            InvalidEvidenceReference(
                citation_id=reference.citation_id,
                reference_text=reference.reference_text,
                evidence_id=evidence_id,
                reason="unknown_evidence_id" if syntactically_valid else "malformed_reference",
                occurrence_count=reference.occurrence_count,
            )
        )

    unique_count = len(references)
    valid_count = len(valid_citations)
    invalid_count = len(invalid_references)
    if total_occurrences == 0:
        status = "no_citations"
        message = "No citations were provided; no valid citations are available."
    elif valid_count == 0:
        status = "invalid"
        message = "No valid evidence citations were provided."
    elif invalid_count:
        status = "partially_valid"
        message = "Some citations were valid; one or more evidence references were invalid."
    else:
        status = "valid"
        message = "All unique evidence references were validated."

    return CitationValidationResult(
        original_answer_text=answer_text,
        valid_citations=valid_citations,
        invalid_evidence_references=invalid_references,
        unique_evidence_ids_used=unique_evidence_ids,
        summary=CitationValidationSummary(
            status=status,
            citation_occurrences=total_occurrences,
            unique_references=unique_count,
            valid_unique_citations=valid_count,
            invalid_unique_references=invalid_count,
            repeated_occurrences=total_occurrences - unique_count,
            message=message,
        ),
    )
