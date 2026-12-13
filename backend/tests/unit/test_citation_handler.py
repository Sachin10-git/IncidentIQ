"""Unit tests for deterministic source citation extraction and validation."""

import pytest
from app.retrieval.retrieval_verifier import RetrievalResult
from app.schemas.citation import CitationValidationResult
from app.schemas.generation import GenerationResponse
from app.schemas.prompt import StructuredPrompt
from app.services.citation_handler import (
    CitationValidationError,
    validate_answer_citations,
)


def evidence(
    rank: int,
    *,
    source_url: str | None = None,
    document_id: str | None = None,
    chunk_id: str | None = None,
    source_type: str | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        score=0.9,
        point_id=f"point-{rank}",
        payload={},
        document_id=document_id or f"doc-{rank}",
        chunk_id=chunk_id or f"chunk-{rank}",
        source_type=source_type or "synthetic",
        service="payments-api",
        component="database pool",
        environment="production",
        text=f"Retrieved evidence {rank}.",
        source_name=f"Source {rank}",
        source_url=source_url,
        version="1.2.3",
        document_type="incident_report",
        scenario_id=f"INC-00{rank}",
    )


def generation(answer: str) -> GenerationResponse:
    return GenerationResponse(
        answer_text=answer,
        provider="groq",
        model="unit-model",
    )


def prompt(included_ids: list[str]) -> StructuredPrompt:
    return StructuredPrompt(
        system_prompt="Investigation system instructions.",
        user_prompt="Investigation prompt.",
        included_evidence_ids=included_ids,
        excluded_evidence_ids=[],
        evidence_token_count=10,
        original_incident_query="Why did the service fail?",
    )


def validate(answer: str, items: list[RetrievalResult], included_ids=None):
    ids = included_ids if included_ids is not None else [f"E{i}" for i in range(1, len(items) + 1)]
    return validate_answer_citations(generation(answer), prompt(ids), items)


def test_valid_single_citation_resolves_to_source_metadata() -> None:
    answer = "The pool saturated after deployment [E1]."
    result = validate(
        answer,
        [evidence(1, source_url="https://trusted.example/postmortem")],
    )

    assert result.original_answer_text == answer
    assert len(result.valid_citations) == 1
    citation = result.valid_citations[0]
    assert citation.citation_id == "C1"
    assert citation.evidence_id == "E1"
    assert citation.rank == 1
    assert citation.document_id == "doc-1"
    assert citation.chunk_id == "chunk-1"
    assert citation.source_type == "synthetic"
    assert citation.source_name == "Source 1"
    assert citation.source_url == "https://trusted.example/postmortem"
    assert citation.service == "payments-api"
    assert citation.component == "database pool"
    assert citation.environment == "production"
    assert citation.validation_status == "valid"
    assert result.summary.status == "valid"


def test_multiple_valid_citations_keep_first_mention_order() -> None:
    result = validate(
        "Both signals matter [E2], with additional context from [E1].",
        [evidence(1), evidence(2)],
    )

    assert [citation.evidence_id for citation in result.valid_citations] == ["E2", "E1"]
    assert result.unique_evidence_ids_used == ["E2", "E1"]
    assert result.summary.valid_unique_citations == 2


@pytest.mark.parametrize(
    ("evidence_id", "reference"),
    [
        ("E1", "[E1]"),
        ("E2", "\u3010E2\u3011"),
        ("E5", "[E5]"),
        ("E1", "\u3010E1\u3011"),
        ("E2", "[E2]"),
        ("E5", "\u3010E5\u3011"),
    ],
)
def test_ascii_and_unicode_references_resolve_included_evidence(
    evidence_id: str,
    reference: str,
) -> None:
    items = [evidence(index) for index in range(1, 6)]
    answer = f"Supported by {reference}."

    result = validate_answer_citations(
        answer,
        prompt([f"E{index}" for index in range(1, 6)]),
        items,
    )

    assert result.original_answer_text == answer
    assert len(result.valid_citations) == 1
    assert result.valid_citations[0].evidence_id == evidence_id
    assert result.valid_citations[0].document_id == f"doc-{int(evidence_id[1:])}"
    assert result.summary.status == "valid"


def test_unicode_reference_deduplication_and_original_text_are_preserved() -> None:
    answer = "Support \u3010E1\u3011, then repeat \u3010E1\u3011."

    result = validate_answer_citations(answer, prompt(["E1"]), [evidence(1)])

    assert result.original_answer_text == answer
    assert len(result.valid_citations) == 1
    assert result.valid_citations[0].occurrence_count == 2
    assert result.summary.citation_occurrences == 2
    assert result.summary.repeated_occurrences == 1


@pytest.mark.parametrize(
    ("reference", "evidence_id"),
    [
        ("[E1]", "E1"),
        ("[ E1 ]", "E1"),
        ("[\u202fE2\u202f]", "E2"),
        ("[\u00a0E5\u00a0]", "E5"),
        ("[\u2003E1\u3000]", "E1"),
        ("\u3010E2\u3011", "E2"),
    ],
)
def test_citation_id_is_normalized_from_bracket_whitespace(
    reference: str,
    evidence_id: str,
) -> None:
    items = [evidence(index) for index in range(1, 6)]
    answer = f"Supported by {reference}."

    result = validate_answer_citations(
        answer,
        prompt(["E1", "E2", "E5"]),
        items,
    )

    assert result.original_answer_text == answer
    assert result.valid_citations[0].evidence_id == evidence_id
    assert result.valid_citations[0].document_id == f"doc-{int(evidence_id[1:])}"
    assert result.invalid_evidence_references == []


@pytest.mark.parametrize(
    ("evidence_id", "reference"),
    [("E1", "**E1**"), ("E2", "(E2)"), ("E5", "**E5**")],
)
def test_bold_and_parenthetical_compatibility_references_resolve(
    evidence_id: str,
    reference: str,
) -> None:
    items = [evidence(index) for index in range(1, 6)]
    answer = f"Supported by {reference}."

    result = validate_answer_citations(
        answer,
        prompt(["E1", "E2", "E5"]),
        items,
    )

    assert result.original_answer_text == answer
    assert len(result.valid_citations) == 1
    assert result.valid_citations[0].evidence_id == evidence_id
    assert result.valid_citations[0].document_id == f"doc-{int(evidence_id[1:])}"
    assert result.invalid_evidence_references == []


def test_compatibility_reference_requires_prompt_inclusion() -> None:
    answer = "Claim **E2** is unsupported by supplied prompt evidence."

    result = validate_answer_citations(answer, prompt(["E1"]), [evidence(1), evidence(2)])

    assert result.original_answer_text == answer
    assert result.valid_citations == []
    assert result.invalid_evidence_references[0].evidence_id == "E2"
    assert result.invalid_evidence_references[0].reason == "unknown_evidence_id"


@pytest.mark.parametrize("evidence_id", ["E1", "E5"])
def test_backtick_reference_resolves_included_evidence(evidence_id: str) -> None:
    items = [evidence(index) for index in range(1, 6)]
    answer = f"Supported by `{evidence_id}`."

    result = validate_answer_citations(
        answer,
        prompt(["E1", "E2", "E5"]),
        items,
    )

    assert result.original_answer_text == answer
    assert len(result.valid_citations) == 1
    assert result.valid_citations[0].evidence_id == evidence_id
    assert result.valid_citations[0].document_id == f"doc-{int(evidence_id[1:])}"
    assert result.invalid_evidence_references == []


def test_backtick_reference_to_non_included_evidence_is_invalid() -> None:
    answer = "Unsupported reference `E5`."

    result = validate_answer_citations(answer, prompt(["E1"]), [evidence(1), evidence(5)])

    assert result.original_answer_text == answer
    assert result.valid_citations == []
    assert result.invalid_evidence_references[0].evidence_id == "E5"
    assert result.invalid_evidence_references[0].reason == "unknown_evidence_id"


def test_repeated_backtick_references_are_deduplicated_and_counted() -> None:
    answer = "Check `E1`, then verify `E1` again."

    result = validate_answer_citations(answer, prompt(["E1"]), [evidence(1)])

    assert result.original_answer_text == answer
    assert len(result.valid_citations) == 1
    assert result.valid_citations[0].evidence_id == "E1"
    assert result.valid_citations[0].occurrence_count == 2
    assert result.summary.citation_occurrences == 2
    assert result.summary.unique_references == 1
    assert result.summary.repeated_occurrences == 1


def test_whitespace_normalized_reference_still_requires_prompt_inclusion() -> None:
    answer = "Unsupported reference [\u202fE2\u202f]."

    result = validate_answer_citations(answer, prompt(["E1"]), [evidence(1), evidence(2)])

    assert result.original_answer_text == answer
    assert result.valid_citations == []
    assert result.invalid_evidence_references[0].evidence_id == "E2"
    assert result.invalid_evidence_references[0].reason == "unknown_evidence_id"


def test_repeated_citations_are_deduplicated_and_counted() -> None:
    result = validate("See [E1], then [E1] again ([E1]).", [evidence(1)])

    assert len(result.valid_citations) == 1
    assert result.valid_citations[0].occurrence_count == 3
    assert result.summary.citation_occurrences == 3
    assert result.summary.unique_references == 1
    assert result.summary.repeated_occurrences == 2


def test_unknown_evidence_id_is_invalid() -> None:
    result = validate("No record backs this claim [E99].", [evidence(1)])

    assert result.valid_citations == []
    assert result.invalid_evidence_references[0].evidence_id == "E99"
    assert result.invalid_evidence_references[0].reason == "unknown_evidence_id"
    assert result.invalid_evidence_references[0].validation_status == "invalid"
    assert result.unique_evidence_ids_used == ["E99"]
    assert result.summary.status == "invalid"
    assert "No valid evidence citations" in result.summary.message


def test_mixed_valid_and_invalid_references_are_distinguished() -> None:
    result = validate("Supported [E1], unsupported [E8].", [evidence(1)])

    assert [item.evidence_id for item in result.valid_citations] == ["E1"]
    assert [item.evidence_id for item in result.invalid_evidence_references] == ["E8"]
    assert result.summary.status == "partially_valid"
    assert result.summary.valid_unique_citations == 1
    assert result.summary.invalid_unique_references == 1


def test_malformed_citation_like_references_are_reported() -> None:
    result = validate("Bad forms [E], [E0], [e1], and [Eabc].", [evidence(1)])

    assert len(result.valid_citations) == 0
    assert [item.reference_text for item in result.invalid_evidence_references] == [
        "[E]",
        "[E0]",
        "[e1]",
        "[Eabc]",
    ]
    assert all(item.reason == "malformed_reference" for item in result.invalid_evidence_references)


def test_no_citations_has_explicit_status_and_does_not_invent_sources() -> None:
    answer = "The database may be saturated, but evidence is limited."
    result = validate(answer, [evidence(1, source_url="https://trusted.example")])

    assert result.original_answer_text == answer
    assert result.valid_citations == []
    assert result.invalid_evidence_references == []
    assert result.unique_evidence_ids_used == []
    assert result.summary.status == "no_citations"
    assert "no valid citations" in result.summary.message


def test_missing_source_url_remains_none() -> None:
    result = validate("Evidence [E1].", [evidence(1)])

    assert result.valid_citations[0].source_url is None


def test_valid_citation_source_metadata_comes_only_from_retrieval_result() -> None:
    source_url = "https://trusted.example/source"
    answer = "See [E1]. The model also suggested https://attacker.example/fake"
    result = validate(answer, [evidence(1, source_url=source_url)])

    assert result.original_answer_text == answer
    assert result.valid_citations[0].source_url == source_url
    assert "attacker.example" not in (result.valid_citations[0].source_url or "")


def test_reference_to_evidence_excluded_from_prompt_is_invalid() -> None:
    items = [evidence(1), evidence(2)]
    result = validate("This was caused by config [E2].", items, included_ids=["E1"])

    assert result.valid_citations == []
    assert result.invalid_evidence_references[0].reason == "unknown_evidence_id"


def test_original_answer_is_never_rewritten_to_remove_invalid_references() -> None:
    answer = "Claim [E404] is unsupported; inspect the logs."
    result = validate(answer, [evidence(1)])

    assert result.original_answer_text == answer


def test_validation_makes_no_llm_or_qdrant_calls(monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("Citation validation must not call providers or Qdrant.")

    from app.retrieval import retrieval_service
    from app.services.llm import generation_service

    monkeypatch.setattr(retrieval_service, "retrieve_evidence", forbidden)
    monkeypatch.setattr(generation_service, "generate_answer", forbidden)

    result = validate("Supported by [E1].", [evidence(1)])

    assert result.summary.status == "valid"


def test_output_is_deterministic() -> None:
    answer = "Repeated source [E1], cross-check [E2], and [E1] again."
    items = [evidence(1), evidence(2, source_url="https://trusted.example/two")]

    first = validate(answer, items)
    second = validate(answer, items)

    assert first.model_dump() == second.model_dump()
    assert isinstance(first, CitationValidationResult)


def test_plain_answer_string_is_supported_for_no_generation_outcomes() -> None:
    result = validate_answer_citations(
        "Evidence is insufficient [E1].",
        prompt(["E1"]),
        [evidence(1)],
    )

    assert result.original_answer_text == "Evidence is insufficient [E1]."
    assert result.valid_citations[0].evidence_id == "E1"


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(CitationValidationError, match="answer string"):
        validate_answer_citations(None, prompt(["E1"]), [evidence(1)])
    with pytest.raises(CitationValidationError, match="StructuredPrompt"):
        validate_answer_citations(generation("[E1]"), "not a prompt", [evidence(1)])
    with pytest.raises(CitationValidationError, match="sequence"):
        validate_answer_citations(generation("[E1]"), prompt(["E1"]), "not evidence")
    with pytest.raises(CitationValidationError, match="RetrievalResult"):
        validate_answer_citations(generation("[E1]"), prompt(["E1"]), [{}])


def test_missing_required_provenance_is_not_resolved_as_valid() -> None:
    item = evidence(1, document_id=None)
    object.__setattr__(item, "document_id", None)

    result = validate("See [E1].", [item])

    assert result.valid_citations == []
    assert result.invalid_evidence_references[0].reason == "missing_provenance"
