"""Groq SDK adapter with bounded 429 handling and shared request pacing."""

import math
import random
import re
import threading
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

from app.core.config import Settings, get_settings
from app.schemas.generation import GenerationResponse
from app.schemas.prompt import StructuredPrompt
from app.services.llm.base import (
    GenerationProvider,
    LLMAuthenticationError,
    LLMProviderAPIError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    MissingAPIKeyError,
)

_SAFE_CODE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_RATE_HEADERS = (
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
)
_HARD_QUOTA_CODES = {
    "insufficient_quota",
    "billing_hard_limit_reached",
    "hard_quota_exceeded",
    "usage_limit_exceeded",
}


class RequestPacer:
    """Serialize request starts to enforce a minimum interval, with injectable time."""

    def __init__(
        self,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._monotonic = monotonic
        self._sleep = sleep
        self._last_request_at: float | None = None
        self._lock = threading.Lock()

    def wait(self, minimum_interval: float, *, not_before_seconds: float = 0.0) -> None:
        """Wait until both pacing and any provider-supplied retry delay have elapsed."""

        with self._lock:
            now = self._monotonic()
            paced_at = (
                self._last_request_at + minimum_interval
                if self._last_request_at is not None
                else now
            )
            eligible_at = max(paced_at, now + max(0.0, not_before_seconds))
            delay = eligible_at - now
            if delay > 0:
                self._sleep(delay)
            self._last_request_at = self._monotonic()


_SHARED_REQUEST_PACER = RequestPacer()


def _header(headers: Any, name: str) -> str | None:
    if not isinstance(headers, Mapping):
        return None
    value = headers.get(name)
    if value is None:
        value = next(
            (item for key, item in headers.items() if str(key).lower() == name.lower()),
            None,
        )
    if value is None:
        return None
    return str(value).strip()[:120]


def _retry_after_seconds(raw: str | None, *, now: datetime | None = None) -> float | None:
    if not raw:
        return None
    try:
        seconds = float(raw)
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        current = now or datetime.now(timezone.utc)
        return max(0.0, (parsed - current).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _provider_error_category(body: Any) -> str | None:
    """Extract only a short allow-listed code/type string, never provider body text."""

    candidates: list[Any] = []
    if isinstance(body, Mapping):
        error = body.get("error")
        if isinstance(error, Mapping):
            candidates.extend((error.get("code"), error.get("type")))
        candidates.extend((body.get("code"), body.get("type")))
    for value in candidates:
        if isinstance(value, str) and _SAFE_CODE.fullmatch(value):
            return value
    return None


def _rate_limit_details(exc: RateLimitError, attempt: int, max_attempts: int) -> dict[str, object]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    retry_after = _header(headers, "retry-after")
    details: dict[str, object] = {
        "http_status": getattr(response, "status_code", None),
        "retry_after": retry_after,
        "retry_after_seconds": _retry_after_seconds(retry_after),
        "provider_error_category": _provider_error_category(getattr(exc, "body", None)),
        "attempt": attempt,
        "max_attempts": max_attempts,
    }
    for name in _RATE_HEADERS:
        value = _header(headers, name)
        if value is not None:
            details[name.replace("x-ratelimit-", "rate_limit_").replace("-", "_")] = value
    return details


class GroqProvider(GenerationProvider):
    """Generate incident answers with Groq chat completions."""

    provider_name = "groq"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
        pacer: RequestPacer | None = None,
        random_uniform: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self.settings = settings or get_settings()
        secret = self.settings.GROQ_API_KEY
        if secret is None or not secret.get_secret_value().strip():
            raise MissingAPIKeyError("GROQ_API_KEY must be configured to use Groq.")

        self.model = self.settings.GROQ_MODEL
        self.timeout = self.settings.LLM_REQUEST_TIMEOUT
        self.client = (
            client
            if client is not None
            else Groq(
                api_key=secret.get_secret_value(),
                timeout=self.timeout,
                max_retries=0,
            )
        )
        self._pacer = pacer or _SHARED_REQUEST_PACER
        self._random_uniform = random_uniform

    def _backoff(self, retry_number: int) -> float:
        ceiling = min(
            self.settings.GROQ_RETRY_MAX_DELAY_SECONDS,
            self.settings.GROQ_RETRY_BASE_DELAY_SECONDS * (2 ** (retry_number - 1)),
        )
        return self._random_uniform(0.0, ceiling) if ceiling > 0 else 0.0

    def _request(self, prompt: StructuredPrompt) -> Any:
        return self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": prompt.system_prompt},
                {"role": "user", "content": prompt.user_prompt},
            ],
            timeout=self.timeout,
        )

    def generate(self, prompt: StructuredPrompt) -> GenerationResponse:
        """Send prompts to Groq, retrying only bounded, retryable HTTP 429 errors."""

        if not isinstance(prompt, StructuredPrompt):
            raise LLMResponseError("Generation requires a Task 3 StructuredPrompt.")

        max_attempts = self.settings.GROQ_MAX_ATTEMPTS
        retry_delay = 0.0
        for attempt in range(1, max_attempts + 1):
            self._pacer.wait(
                self.settings.GROQ_REQUEST_MIN_INTERVAL_SECONDS,
                not_before_seconds=retry_delay,
            )
            try:
                response = self._request(prompt)
                break
            except APITimeoutError:
                raise LLMTimeoutError("Groq generation request timed out.") from None
            except AuthenticationError:
                raise LLMAuthenticationError(
                    "Groq rejected the configured API credentials."
                ) from None
            except RateLimitError as exc:
                diagnostics = _rate_limit_details(exc, attempt, max_attempts)
                error_category = diagnostics.get("provider_error_category")
                retryable = error_category not in _HARD_QUOTA_CODES
                if attempt >= max_attempts or not retryable:
                    raise LLMRateLimitError(
                        "Groq rate limit reached; bounded retries ended or quota is unavailable.",
                        diagnostics=diagnostics,
                    ) from None
                retry_after = diagnostics.get("retry_after_seconds")
                retry_delay = (
                    float(retry_after)
                    if isinstance(retry_after, (int, float))
                    else self._backoff(attempt)
                )
            except APIStatusError:
                raise LLMProviderAPIError("Groq returned an API error.") from None
            except APIConnectionError:
                raise LLMProviderAPIError("Could not connect to the Groq API.") from None
            except Exception:
                # Do not include SDK exception text: it may contain request details.
                raise LLMProviderAPIError("Groq generation request failed.") from None
        else:  # Defensive: the bounded loop either returns or raises.
            raise LLMRateLimitError("Groq rate limit retry policy exhausted.")

        try:
            choices = response.choices
            if not choices:
                raise LLMResponseError("Groq returned no completion choices.")
            choice = choices[0]
            message = choice.message
            content = message.content
            finish_reason = choice.finish_reason
        except LLMResponseError:
            raise
        except Exception:
            raise LLMResponseError("Groq returned a malformed completion response.") from None

        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("Groq returned an empty or non-text answer.")

        return GenerationResponse(
            answer_text=content,
            provider=self.provider_name,
            model=self.model,
            status="completed",
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        )
