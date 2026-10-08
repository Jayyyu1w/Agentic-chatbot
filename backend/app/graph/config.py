"""Configuration for graph integrations and model providers."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


# Load the project-root .env while leaving values already exported by the
# process environment authoritative.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(_PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class LLMConfig:
    """Runtime configuration for the shared Ollama chat model."""

    ollama_model: str
    ollama_base_url: str
    temperature: float

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Load model configuration from environment variables."""

        return cls(
            ollama_model=os.getenv("MIRA_OLLAMA_MODEL", "qwen3:8b"),
            ollama_base_url=os.getenv(
                "MIRA_OLLAMA_BASE_URL", "http://localhost:11434"
            ),
            temperature=float(os.getenv("MIRA_OLLAMA_TEMPERATURE", "0")),
        )


def get_llm_config() -> LLMConfig:
    """Return the current LLM settings loaded from the environment."""

    return LLMConfig.from_env()
