"""Application settings loaded from environment variables / .env."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed configuration for local Ollama and Gemini API integrations."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "bge-m3"
    ollama_llm_model: str = "gemma3:12b"
    gemini_embed_model: str = "gemini-embedding-001"
    gemini_llm_model: str = "gemini-2.5-flash"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_llm_model: str = "gpt-4o-mini"
    reranker_type: str = "auto"  # auto | cross_encoder | gemini | none
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_adapter_path: str = ""
    vector_store: str = "local"  # local | qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    data_dir: Path = PROJECT_ROOT / "data"


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance."""
    return Settings()
