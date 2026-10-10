"""LLM Gateway — model factory.

The gateway hides *which* provider/model is used and how it is configured.
It returns standard LangChain objects; nodes then do whatever they need:

    model = gw.chat_model(think=False, node="route_request")
    out = await model.with_structured_output(Route).ainvoke(messages)

    agent = create_agent(model=gw.chat_model(think=True, node="synthesize"), ...)

Switching Ollama -> OpenAI/Anthropic means changing Settings (and filling in the
matching branch below), not touching any node.

Cross-cutting concerns:
  * `think` is expressed by the node as a bool; the factory translates it to the
    provider-specific parameter.
  * Per-call logging (node, model, duration, token usage — roadmap §19) is
    attached as a callback at construction time so the returned object is still
    a plain BaseChatModel (safe to pass to create_agent).
  * Retry is the node's job (see node contracts); the gateway does not retry.
"""

from __future__ import annotations

import logging
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import LLMResult
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.settings import Settings, get_settings

logger = logging.getLogger("app.llm")


class LLMLogCallback(BaseCallbackHandler):
    """Logs one line per model call: node, model, duration, token usage."""

    def __init__(self, node: str, model_name: str, think: bool) -> None:
        self.node = node or "-"
        self.model_name = model_name
        self.think = think
        self._started: dict[UUID, float] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id: UUID, **kwargs: Any) -> None:
        self._started[run_id] = time.perf_counter()

    def on_llm_start(self, serialized, prompts, *, run_id: UUID, **kwargs: Any) -> None:
        self._started[run_id] = time.perf_counter()

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        usage: dict = {}
        try:
            usage = dict(response.generations[0][0].message.usage_metadata or {})  # type: ignore[union-attr]
        except (IndexError, AttributeError):
            pass
        self._log(run_id, usage, error=None)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._log(run_id, {}, error=type(error).__name__)

    def _log(self, run_id: UUID, usage: dict, error: str | None) -> None:
        started = self._started.pop(run_id, None)
        duration_ms = int((time.perf_counter() - started) * 1000) if started else None
        logger.info(
            "llm_call node=%s model=%s think=%s duration_ms=%s input_tokens=%s output_tokens=%s error=%s",
            self.node,
            self.model_name,
            self.think,
            duration_ms,
            usage.get("input_tokens"),
            usage.get("output_tokens"),
            error,
        )


class LLMGateway:
    def __init__(self, settings: Settings | None = None) -> None:
        self._s = settings or get_settings()
        self._chat_cache: dict[tuple[bool, str], BaseChatModel] = {}
        self._embeddings: Embeddings | None = None

    # -- chat ----------------------------------------------------------------
    def chat_model(self, *, think: bool, node: str = "") -> BaseChatModel:
        """Return a configured chat model.

        think: whether the model should run its reasoning phase. Per-node choice
               (router: False; tool/RAG/web nodes: True — roadmap §4.1).
        node:  name used only for logging.
        """
        key = (think, node)
        if key not in self._chat_cache:
            self._chat_cache[key] = self._build_chat_model(think, node)
        return self._chat_cache[key]

    def _build_chat_model(self, think: bool, node: str) -> BaseChatModel:
        provider = self._s.chat_provider
        if provider == "ollama":
            return ChatOllama(
                model=self._s.chat_model,
                base_url=self._s.ollama_base_url,
                temperature=self._s.chat_temperature,
                num_ctx=self._s.chat_num_ctx,
                reasoning=think,
                client_kwargs={"timeout": self._s.llm_timeout_s},
                callbacks=[LLMLogCallback(node, self._s.chat_model, think)],
            )
        # Placeholders: implement together with the provider dependency, e.g.
        #   openai    -> ChatOpenAI(model=..., reasoning_effort="medium" if think else "minimal")
        #   anthropic -> ChatAnthropic(model=..., thinking={"type": "enabled", ...} if think else None)
        raise NotImplementedError(f"chat_provider '{provider}' is not implemented yet")

    # -- embeddings ----------------------------------------------------------
    def embeddings(self) -> Embeddings:
        if self._embeddings is None:
            self._embeddings = OllamaEmbeddings(
                model=self._s.embedding_model,
                base_url=self._s.ollama_base_url,
                client_kwargs={"timeout": self._s.llm_timeout_s},
            )
        return self._embeddings


_gateway: LLMGateway | None = None


def get_llm_gateway() -> LLMGateway:
    """Process-wide instance (FastAPI dependency / pass into nodes)."""
    global _gateway
    if _gateway is None:
        _gateway = LLMGateway()
    return _gateway
