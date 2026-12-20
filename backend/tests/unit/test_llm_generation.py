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
from app.services.llm.groq_provider import GroqProvider, RequestPacer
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
        "GROQ_MAX_ATTEMPTS": 2,
        "GROQ_RETRY_BASE_DELAY_SECONDS": 0.0,
        "GROQ_RETRY_MAX_DELAY_SECONDS": 0.0,
        "GROQ_REQUEST_MIN_INTERVAL_SECONDS": 0.0,
    }
    values.update(overrides)
    return Settings(**values)


class FakeCompletions:
    def __init__(self, response=None, error: Exception | None = None, outcomes=None) -> None:
        self.response = response
        self.error = error
        self.outcomes = list(outcomes or [])
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.outcomes:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        if self.error:
            raise self.error
        return self.response


def fake_client(response=None, error: Exception | None = None, outcomes=None):
    completions = FakeCompletions(response=response, error=error, outcomes=outcomes)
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

    client = fake_client(error=error)
    with pytest.raises(LLMRateLimitError, match="rate limit") as raised:
        GroqProvider(settings(), client=client).generate(prompt())
    assert len(client.completions.calls) == 2
    assert raised.value.diagnostics["http_status"] == 429
    assert raised.value.diagnostics["attempt"] == 2


def _rate_limit_error(*, headers=None, body=None):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request, headers=headers or {})
    return RateLimitError("private provider response", response=response, body=body or {})


class RecordingPacer:
    def __init__(self):
        self.waits = []

    def wait(self, minimum_interval, *, not_before_seconds=0.0):
        self.waits.append((minimum_interval, not_before_seconds))


def test_429_retry_after_is_respected_and_successful_retry_returns_answer() -> None:
    error = _rate_limit_error(
        headers={
            "Retry-After": "2.5",
            "x-ratelimit-remaining-requests": "7",
            "x-ratelimit-reset-tokens": "1m",
        },
        body={"error": {"code": "rate_limit_exceeded", "message": TEST_SECRET}},
    )
    client = fake_client(outcomes=[error, completion("Recovered [E1].")])
    pacer = RecordingPacer()
    result = GroqProvider(settings(), client=client, pacer=pacer).generate(prompt())

    assert result.answer_text == "Recovered [E1]."
    assert len(client.completions.calls) == 2
    assert pacer.waits == [(0.0, 0.0), (0.0, 2.5)]


def test_429_without_retry_after_uses_capped_jitter_backoff() -> None:
    client = fake_client(outcomes=[_rate_limit_error(), completion()])
    pacer = RecordingPacer()
    provider = GroqProvider(
        settings(
            GROQ_RETRY_BASE_DELAY_SECONDS=2.0,
            GROQ_RETRY_MAX_DELAY_SECONDS=3.0,
        ),
        client=client,
        pacer=pacer,
        random_uniform=lambda low, high: high,
    )
    provider.generate(prompt())
    assert pacer.waits == [(0.0, 0.0), (0.0, 2.0)]


def test_retry_exhaustion_reports_safe_headers_and_never_provider_body() -> None:
    error = _rate_limit_error(
        headers={"retry-after": "bad-value", "x-ratelimit-remaining-tokens": "0"},
        body={"error": {"code": "rate_limit_exceeded", "message": TEST_SECRET}},
    )
    client = fake_client(error=error)
    with pytest.raises(LLMRateLimitError) as raised:
        GroqProvider(settings(), client=client).generate(prompt())
    diagnostics = raised.value.diagnostics
    assert len(client.completions.calls) == 2
    assert diagnostics["retry_after"] == "bad-value"
    assert diagnostics["retry_after_seconds"] is None
    assert diagnostics["rate_limit_remaining_tokens"] == "0"
    assert diagnostics["provider_error_category"] == "rate_limit_exceeded"
    assert diagnostics["attempt"] == diagnostics["max_attempts"] == 2
    assert TEST_SECRET not in str(diagnostics)


def test_hard_quota_rate_limit_is_not_retried() -> None:
    client = fake_client(
        error=_rate_limit_error(body={"error": {"code": "insufficient_quota"}})
    )
    with pytest.raises(LLMRateLimitError) as raised:
        GroqProvider(settings(), client=client).generate(prompt())
    assert len(client.completions.calls) == 1
    assert raised.value.diagnostics["provider_error_category"] == "insufficient_quota"


def test_authentication_and_response_validation_errors_are_not_retried() -> None:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    auth = AuthenticationError(TEST_SECRET, response=httpx.Response(401, request=request), body={})
    auth_client = fake_client(error=auth)
    with pytest.raises(LLMAuthenticationError):
        GroqProvider(settings(), client=auth_client).generate(prompt())
    assert len(auth_client.completions.calls) == 1

    invalid_client = fake_client(response=completion(" "))
    with pytest.raises(LLMResponseError):
        GroqProvider(settings(), client=invalid_client).generate(prompt())
    assert len(invalid_client.completions.calls) == 1

    request_validation = httpx.Response(400, request=request)
    validation_error = APIStatusError(
        TEST_SECRET, response=request_validation, body={"error": TEST_SECRET}
    )
    validation_client = fake_client(error=validation_error)
    with pytest.raises(LLMProviderAPIError):
        GroqProvider(settings(), client=validation_client).generate(prompt())
    assert len(validation_client.completions.calls) == 1


def test_request_pacer_enforces_interval_without_real_sleep() -> None:
    now = [0.0]
    sleeps = []

    def fake_sleep(duration):
        sleeps.append(duration)
        now[0] += duration

    pacer = RequestPacer(monotonic=lambda: now[0], sleep=fake_sleep)
    pacer.wait(60)
    pacer.wait(60)
    pacer.wait(60, not_before_seconds=90)
    assert sleeps == [60.0, 90.0]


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
