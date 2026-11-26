"""Web search tool powered by Tavily API with test-only failure injection support."""

from __future__ import annotations

import os
from typing import Any, Callable

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
from tavily import TavilyClient

from models.schemas import ToolResult


class WebSearchInput(BaseModel):
    """Validated input schema for web search."""

    query: str = Field(..., min_length=2, description="Search query to run against the live web.")
    max_results: int = Field(default=3, ge=1, le=5, description="Maximum number of search results to return.")


class FailureInjector:
    """Test-only helper to deliberately induce a transient failure on early invocations."""

    def __init__(self, fail_first_n: int = 0, error_type: str = "timeout") -> None:
        self.fail_first_n = fail_first_n
        self.error_type = error_type
        self.attempts = 0

    def should_fail(self) -> bool:
        self.attempts += 1
        return self.attempts <= self.fail_first_n


def run_web_search(
    query: str,
    max_results: int = 3,
    api_key: str | None = None,
    client: Any | None = None,
    failure_injector: FailureInjector | None = None,
) -> ToolResult:
    """Execute a live web search using Tavily and return a structured ToolResult."""
    try:
        validated = WebSearchInput(query=query.strip(), max_results=max_results)
    except Exception as exc:
        return ToolResult(
            tool_name="web_search",
            success=False,
            error=f"Invalid search input: {exc}",
            error_type="validation_error",
        )

    if failure_injector is not None and failure_injector.should_fail():
        return ToolResult(
            tool_name="web_search",
            success=False,
            error=(
                f"Simulated {failure_injector.error_type} on web_search attempt "
                f"#{failure_injector.attempts} for query '{validated.query}'."
            ),
            error_type=failure_injector.error_type,
            metadata={"simulated_failure": True, "attempt": failure_injector.attempts},
        )

    resolved_key = (api_key or os.getenv("TAVILY_API_KEY", "")).strip()
    if client is None and (not resolved_key or resolved_key == "your_tavily_api_key_here"):
        return ToolResult(
            tool_name="web_search",
            success=False,
            error="TAVILY_API_KEY is missing or not configured.",
            error_type="configuration_error",
        )

    try:
        tavily_client = client or TavilyClient(api_key=resolved_key)
        response = tavily_client.search(
            query=validated.query,
            max_results=validated.max_results,
            search_depth="basic",
        )
    except TimeoutError as exc:
        return ToolResult(
            tool_name="web_search",
            success=False,
            error=f"Tavily search timed out: {exc}",
            error_type="timeout",
        )
    except Exception as exc:
        err_msg = str(exc)
        err_type = "timeout" if "timeout" in err_msg.lower() else "api_error"
        return ToolResult(
            tool_name="web_search",
            success=False,
            error=f"Tavily search failed: {err_msg}",
            error_type=err_type,
        )

    raw_results = response.get("results", []) if isinstance(response, dict) else []
    cleaned_results = [
        {
            "title": item.get("title", "Untitled"),
            "url": item.get("url", ""),
            "content": (item.get("content", "") or "")[:500],
            "score": item.get("score"),
        }
        for item in raw_results
        if isinstance(item, dict) and item.get("url")
    ]

    if not cleaned_results:
        return ToolResult(
            tool_name="web_search",
            success=False,
            error=f"No search results returned for query '{validated.query}'.",
            error_type="empty_result",
            metadata={"query": validated.query},
        )

    return ToolResult(
        tool_name="web_search",
        success=True,
        data={"query": validated.query, "results": cleaned_results},
        metadata={"result_count": len(cleaned_results)},
    )


def create_web_search_tool(
    api_key: str | None = None,
    client: Any | None = None,
    failure_injector: FailureInjector | None = None,
) -> StructuredTool:
    """Build a LangChain StructuredTool for web search."""

    def _search(query: str, max_results: int = 3) -> str:
        result = run_web_search(
            query=query,
            max_results=max_results,
            api_key=api_key,
            client=client,
            failure_injector=failure_injector,
        )
        return result.model_dump_json()

    return StructuredTool.from_function(
        func=_search,
        name="web_search",
        description=(
            "Search the live web using Tavily for up-to-date facts, articles, statistics, "
            "and URLs. Use this when you need current information or to discover relevant sources."
        ),
        args_schema=WebSearchInput,
    )
