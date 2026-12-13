"""Groq SDK adapter for the provider-independent generation interface."""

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


class GroqProvider(GenerationProvider):
    """Generate incident answers with Groq chat completions."""

    provider_name = "groq"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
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

    def generate(self, prompt: StructuredPrompt) -> GenerationResponse:
        """Send the Task 3 system and user prompts to Groq once."""

        if not isinstance(prompt, StructuredPrompt):
            raise LLMResponseError("Generation requires a Task 3 StructuredPrompt.")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": prompt.system_prompt},
                    {"role": "user", "content": prompt.user_prompt},
                ],
                timeout=self.timeout,
            )
        except APITimeoutError:
            raise LLMTimeoutError("Groq generation request timed out.") from None
        except AuthenticationError:
            raise LLMAuthenticationError("Groq rejected the configured API credentials.") from None
        except RateLimitError:
            raise LLMRateLimitError("Groq rate limit reached; retry later.") from None
        except APIStatusError:
            raise LLMProviderAPIError("Groq returned an API error.") from None
        except APIConnectionError:
            raise LLMProviderAPIError("Could not connect to the Groq API.") from None
        except Exception:
            # Do not include SDK exception text: it may contain request details.
            raise LLMProviderAPIError("Groq generation request failed.") from None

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
