from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from app.schemas.memory import Memory, MemoryUpdateResult
from app.schemas.retrieval import RetrievedDocument
from app.schemas.routing import Intent
from app.schemas.validation import ValidationResult
from app.schemas.web import WebResult


class State(TypedDict):
    # Runtime / conversation
    thread_id: str
    messages: Annotated[list[BaseMessage], add_messages]

    # Query
    user_query: str
    normalized_query: str

    # Context
    conversation_context: str | None
    memory: list[Memory] | None

    # Workflow
    intent: Intent

    # Evidence
    retrieved_docs: list[RetrievedDocument] | None
    web_results: list[WebResult] | None

    # Validation
    validation_attempt: int
    validation_result: ValidationResult | None
    validation_reason: str | None

    # Memory
    memory_update_result: MemoryUpdateResult | None
