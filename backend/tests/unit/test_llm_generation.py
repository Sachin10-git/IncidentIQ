"""Unit tests for provider-independent Groq answer generation."""

import logging
from types import SimpleNamespace

import httpx
import pytest
from app.core.config import Settings
from app.schemas.generation import GenerationResponse
from app.schemas.prompt import StructuredPrompt
from app.services.llm import groq_provider
from app.services.llm.base import (
    LLMAuthenticationError,
    LLMProviderAPIError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    MissingAPIKeyError,
    UnsupportedLLMProviderError,
)
from app.services.llm.generation_service import generate_answer
from app.services.llm.groq_provider import GroqProvider
from groq import APIStatusError, APITimeoutError, AuthenticationError, RateLimitError
from pydantic import SecretStr

TEST_SECRET = "groq-test-secret-do-not-log"


def prompt() -> StructuredPrompt:
    return StructuredPrompt(
        system_prompt="System instructions [E1].",
        user_prompt="Investigate the database outage with evidence [E1].",
        included_evidence_ids=["E1"],
        excluded_evidence_ids=[],
        evidence_token_count=12,
        original_incident_query="Why did the database fail?",
    )


def settings(**overrides) -> Settings:
    values = {
        "GROQ_API_KEY": SecretStr(TEST_SECRET),
        "GROQ_MODEL": "openai/gpt-oss-120b",
        "LLM_PROVIDER": "groq",
        "LLM_REQUEST_TIMEOUT": 17.5,
    }
    values.update(overrides)
    return Settings(**values)


class FakeCompletions:
    def __init__(self, response=None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def fake_client(response=None, error: Exception | None = None):
    completions = FakeCompletions(response=response, error=error)
    return SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
        completions=completions,
    )


def completion(content: object = "Investigate pool saturation [E1].", finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ]
    )


def test_successful_generation_transmits_structured_prompt_and_model() -> None:
    client = fake_client(response=completion())
    provider = GroqProvider(settings(), client=client)
    result = generate_answer(prompt(), settings=settings(), provider=provider)

    call = client.completions.calls[0]
    assert call["model"] == "openai/gpt-oss-120b"
    assert call["messages"] == [
        {"role": "system", "content": "System instructions [E1]."},
        {"role": "user", "content": "Investigate the database outage with evidence [E1]."},
    ]
    assert call["timeout"] == 17.5
    assert result == GenerationResponse(
        answer_text="Investigate pool saturation [E1].",
        provider="groq",
        model="openai/gpt-oss-120b",
        status="completed",
        finish_reason="stop",
    )


def test_answer_references_are_passed_through_without_citation_processing() -> None:
    client = fake_client(response=completion("Finding [E1]."))
    result = GroqProvider(settings(), client=client).generate(prompt())

    assert result.answer_text == "Finding [E1]."


def test_provider_constructor_uses_secret_timeout_and_disables_retries(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_groq(**kwargs):
        captured.update(kwargs)
        return fake_client(response=completion())

    monkeypatch.setattr(groq_provider, "Groq", fake_groq)
    provider = GroqProvider(settings())

    assert isinstance(provider, GroqProvider)
    assert captured == {
        "api_key": TEST_SECRET,
        "timeout": 17.5,
        "max_retries": 0,
    }


def test_missing_api_key_fails_before_client_creation() -> None:
    with pytest.raises(MissingAPIKeyError, match="GROQ_API_KEY"):
        GroqProvider(settings(GROQ_API_KEY=None))


def test_unsupported_provider_is_rejected_without_echoing_configuration() -> None:
    with pytest.raises(UnsupportedLLMProviderError, match="not supported") as error:
        generate_answer(prompt(), settings=settings(LLM_PROVIDER=TEST_SECRET))

    assert TEST_SECRET not in str(error.value)


def test_timeout_is_mapped_to_application_error() -> None:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    client = fake_client(error=APITimeoutError(request))

    with pytest.raises(LLMTimeoutError, match="timed out"):
        GroqProvider(settings(), client=client).generate(prompt())


def test_authentication_error_is_mapped_without_secret_leakage(caplog) -> None:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(401, request=request)
    error = AuthenticationError(TEST_SECRET, response=response, body={"key": TEST_SECRET})
    client = fake_client(error=error)

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMAuthenticationError) as raised:
            GroqProvider(settings(), client=client).generate(prompt())

    assert TEST_SECRET not in str(raised.value)
    assert TEST_SECRET not in caplog.text


def test_rate_limit_is_mapped_to_application_error() -> None:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request)
    error = RateLimitError("rate limited", response=response, body={})

    with pytest.raises(LLMRateLimitError, match="rate limit"):
        GroqProvider(settings(), client=fake_client(error=error)).generate(prompt())


def test_generic_provider_api_error_is_mapped() -> None:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(500, request=request)
    error = APIStatusError(TEST_SECRET, response=response, body={"detail": TEST_SECRET})

    with pytest.raises(LLMProviderAPIError, match="API error") as raised:
        GroqProvider(settings(), client=fake_client(error=error)).generate(prompt())

    assert TEST_SECRET not in str(raised.value)


def test_unexpected_sdk_error_does_not_leak_message_or_log(caplog) -> None:
    client = fake_client(error=RuntimeError(TEST_SECRET))

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMProviderAPIError, match="request failed") as raised:
            GroqProvider(settings(), client=client).generate(prompt())

    assert TEST_SECRET not in str(raised.value)
    assert TEST_SECRET not in caplog.text


@pytest.mark.parametrize(
    "response",
    [
        None,
        SimpleNamespace(choices=[]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))]),
        completion("   "),
        completion([{"type": "text", "text": "unexpected format"}]),
    ],
)
def test_empty_or_malformed_responses_are_rejected(response) -> None:
    provider = GroqProvider(settings(), client=fake_client(response=response))

    with pytest.raises(LLMResponseError):
        provider.generate(prompt())


def test_generation_service_uses_injected_provider() -> None:
    response = GenerationResponse(
        answer_text="Answer.",
        provider="fake",
        model="unit-model",
    )

    class FakeProvider:
        def generate(self, received_prompt):
            assert received_prompt == prompt()
            return response

    assert generate_answer(prompt(), provider=FakeProvider()) == response


def test_generation_rejects_non_structured_prompt() -> None:
    with pytest.raises(LLMResponseError, match="StructuredPrompt"):
        generate_answer("raw user text", provider=object())  # type: ignore[arg-type]
