"""Application settings loaded from the project-root .env and environment."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Single source of truth for application and LLM configuration.

    Fields can be overridden with ``MIRA_``-prefixed environment variables or
    values from the repository-root ``.env`` file. Process environment values
    take precedence over values in ``.env``.
    """

    model_config = SettingsConfigDict(
        env_prefix="MIRA_",
        env_file=_PROJECT_ROOT / ".env",
        env_ignore_empty=True,
        extra="ignore",
    )

    # --- API ---
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    # --- PostgreSQL ---
    # Explicitly select psycopg 3 for SQLAlchemy and Alembic.
    database_url: str = (
        "postgresql+psycopg://postgres:postgres@localhost:5432/assistant"
    )
    db_pool_min_size: int = 2
    db_pool_max_size: int = 10

    # --- LLM Gateway ---
    chat_provider: Literal["ollama", "openai", "anthropic"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "qwen3.5:9b"
    chat_temperature: float = 0.0
    # Ollama's default context window can truncate longer RAG prompts.
    chat_num_ctx: int = 8192
    embedding_model: str = "qwen3-embedding:0.6b"
    embedding_dim: int = 1024  # Must match the document_chunks embedding dimension.
    llm_timeout_s: float = 120.0

    # --- Document RAG ---
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    chunk_size: int = 800
    chunk_overlap: int = 100
    retrieval_top_k: int = 30
    rerank_top_n: int = 5
    max_upload_mb: int = 20

    # --- Memory ---
    memory_scope: str = "default"
    memory_max_chars: int = 2000

    # --- Web search ---
    tavily_api_key: str = ""
    web_search_max_results: int = 5
    tool_timeout_s: float = 20.0
    tool_max_retries: int = 1

    # --- Graph safety limits ---
    max_graph_iterations: int = 8
    max_graph_runtime_s: float = 180.0
    max_validation_retry: int = 1


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings."""

    return Settings()
