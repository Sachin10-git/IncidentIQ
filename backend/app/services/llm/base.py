"""Provider-independent LLM generation interface."""

from typing import Protocol

from app.schemas.generation import GenerationResponse
from app.schemas.prompt import StructuredPrompt


class GenerationProvider(Protocol):
    """Interface implemented by each configured model provider."""

    def generate(self, prompt: StructuredPrompt) -> GenerationResponse:
        """Generate a response from an already constructed prompt."""


class LLMGenerationError(RuntimeError):
    """Base error for application-level generation failures."""


class MissingAPIKeyError(LLMGenerationError):
    """Raised when the selected provider has no configured API key."""


class UnsupportedLLMProviderError(LLMGenerationError):
    """Raised when the configured LLM provider is not implemented."""


class LLMTimeoutError(LLMGenerationError):
    """Raised when an LLM request times out."""


class LLMAuthenticationError(LLMGenerationError):
    """Raised when the LLM provider rejects configured credentials."""


class LLMRateLimitError(LLMGenerationError):
    """Raised when the LLM provider rate limits the request."""

    def __init__(self, message: str, *, diagnostics: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics or {}


class LLMProviderAPIError(LLMGenerationError):
    """Raised for provider connection, API, or other request failures."""


class LLMResponseError(LLMGenerationError):
    """Raised when the provider returns an empty or malformed response."""
