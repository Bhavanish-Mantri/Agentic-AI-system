"""LangGraph state definition for the Autonomous Research Agent."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Shared state passed across LangGraph nodes."""

    goal: str
    plan: dict[str, Any] | None
    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int
    max_steps: int
    retry_counts: dict[str, int]
    max_retries: int
    tool_logs: list[dict[str, Any]]
    recovery_events: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    status: str
    report: dict[str, Any] | None
    error: str | None
    simulate_failure: bool
