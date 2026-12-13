"""Structured output schema for provider-generated investigation answers."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class GenerationResponse(BaseModel):
    """Answer text and non-sensitive provider execution metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    answer_text: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    status: Literal["completed"] = "completed"
    finish_reason: str | None = None
