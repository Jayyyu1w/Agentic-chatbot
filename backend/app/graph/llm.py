"""Shared initialization for chat models used across graph nodes."""

from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama

from app.graph.config import get_llm_config


@lru_cache(maxsize=1)
def get_chat_model() -> BaseChatModel:
    """Return the shared Ollama chat model configured through environment vars.

    Model settings are read from ``app.graph.config``. The model is created
    lazily and reused by all nodes.
    """

    config = get_llm_config()
    return ChatOllama(
        model=config.ollama_model,
        base_url=config.ollama_base_url,
        temperature=config.temperature,
    )
