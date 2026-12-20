"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings for IncidentIQ."""

    QDRANT_URL: str = "http://localhost:6333"
    RETRIEVAL_TOP_K: int = 5
    RETRIEVAL_CANDIDATE_K: int = 20
    RERANKER_MODEL: str = "BAAI/bge-reranker-base"
    PROMPT_CONTEXT_TOKEN_BUDGET: int = 8192
    PROMPT_ANSWER_TOKEN_RESERVE: int = 2048
    PROMPT_EVIDENCE_TOKEN_BUDGET: int = 4096
    DATABASE_URL: str = "sqlite:///./incidentiq.db"
    LLM_PROVIDER: str = "groq"
    GROQ_API_KEY: SecretStr | None = None
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    LLM_REQUEST_TIMEOUT: float = Field(default=30.0, gt=0)
    GROQ_MAX_ATTEMPTS: int = Field(default=2, ge=1, le=3)
    GROQ_RETRY_BASE_DELAY_SECONDS: float = Field(default=1.0, ge=0, le=30)
    GROQ_RETRY_MAX_DELAY_SECONDS: float = Field(default=8.0, ge=0, le=60)
    GROQ_REQUEST_MIN_INTERVAL_SECONDS: float = Field(default=60.0, ge=0, le=3600)

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""

    return Settings()
