"""Provider-independent application entry point for answer generation."""

from app.core.config import Settings, get_settings
from app.schemas.generation import GenerationResponse
from app.schemas.prompt import StructuredPrompt
from app.services.llm.base import (
    GenerationProvider,
    LLMResponseError,
    UnsupportedLLMProviderError,
)
from app.services.llm.groq_provider import GroqProvider


def create_generation_provider(settings: Settings | None = None) -> GenerationProvider:
    """Construct the provider selected by application configuration."""

    active_settings = settings or get_settings()
    provider_name = active_settings.LLM_PROVIDER.strip().lower()
    if provider_name == "groq":
        return GroqProvider(active_settings)
    raise UnsupportedLLMProviderError("The configured LLM provider is not supported.")


def generate_answer(
    prompt: StructuredPrompt,
    *,
    settings: Settings | None = None,
    provider: GenerationProvider | None = None,
) -> GenerationResponse:
    """Generate an answer from a Task 3 prompt without coupling callers to an SDK."""

    if not isinstance(prompt, StructuredPrompt):
        raise LLMResponseError("Generation requires a Task 3 StructuredPrompt.")
    active_provider = provider if provider is not None else create_generation_provider(settings)
    return active_provider.generate(prompt)
