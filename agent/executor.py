"""Agent executor node logic for dynamic LLM tool selection and tool execution."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_groq import ChatGroq

from agent.recovery import evaluate_tool_outcome, parse_tool_result
from models.schemas import ToolResult
from utils.config import DEFAULT_GROQ_MODEL

EXECUTOR_SYSTEM_PROMPT = """You are an Autonomous Research Agent executing a research plan.
You have access to tools:
- web_search: Search the live web for facts, statistics, news, and URLs.
- web_reader: Read the full text of a specific HTTP/HTTPS URL.
- calculator: Perform exact mathematical calculations.

Operating rules:
1. Follow the generated execution plan dynamically, adapting as you observe tool outputs.
2. Always base claims on actual tool results—never invent facts, URLs, or numbers.
3. Use `calculator` whenever the goal requires arithmetic, differences, percentages, ratios, or aggregations—pass the actual retrieved numbers and preserve units in your analysis. Do NOT call `calculator` for purely qualitative tasks with no calculations.
4. If a tool fails (timeout, HTTP error, empty result, invalid input), read the error carefully:
   - Retry with a modified query or input, OR
   - Switch to an alternative tool or another source URL (e.g., use `web_search` if `web_reader` returns HTTP 403), OR
   - If retries are exhausted, proceed with remaining evidence and note the limitation.
5. Once you have gathered sufficient verified evidence to answer the research goal thoroughly,
   stop calling tools and provide a concise summary of your gathered findings.
"""


def build_default_executor_llm(api_key: str, model: str = DEFAULT_GROQ_MODEL) -> ChatGroq:
    """Create a ChatGroq instance configured for tool-calling execution."""
    return ChatGroq(api_key=api_key, model=model, temperature=0.1)


def format_plan_for_prompt(plan: dict[str, Any] | None) -> str:
    """Format the ExecutionPlan dict into readable context for the executor LLM."""
    if not plan:
        return "No plan available."
    lines = [f"Approach: {plan.get('approach_summary', '')}", "Steps:"]
    for step in plan.get("steps", []):
        lines.append(
            f"  {step.get('step_number')}. [{step.get('suggested_tool')}] "
            f"{step.get('description')} (Rationale: {step.get('rationale')})"
        )
    return "\n".join(lines)


def run_executor_step(
    goal: str,
    plan: dict[str, Any] | None,
    messages: list[Any],
    llm_with_tools: Any,
    step_count: int,
    max_steps: int,
) -> AIMessage:
    """Invoke the LLM to decide the next tool call(s) or conclude execution."""
    prompt_messages: list[Any] = [
        SystemMessage(
            content=(
                f"{EXECUTOR_SYSTEM_PROMPT}\n\n"
                f"Research Goal: {goal}\n"
                f"Execution Step: {step_count + 1} of {max_steps}\n\n"
                f"Generated Plan:\n{format_plan_for_prompt(plan)}"
            )
        )
    ]
    if not messages:
        prompt_messages.append(
            HumanMessage(content=f"Begin executing the research plan for: {goal}")
        )
    else:
        prompt_messages.extend(messages)

    response = llm_with_tools.invoke(prompt_messages)
    if not isinstance(response, AIMessage):
        response = AIMessage(content=str(response))
    return response


def extract_sources_from_result(tool_result: ToolResult) -> list[dict[str, str]]:
    """Extract normalized source references from successful web_search or web_reader outputs."""
    if not tool_result.success or not isinstance(tool_result.data, dict):
        return []

    extracted: list[dict[str, str]] = []
    if tool_result.tool_name == "web_search":
        for item in tool_result.data.get("results", []):
            url = item.get("url", "").strip()
            if url:
                extracted.append(
                    {
                        "title": item.get("title", url),
                        "url": url,
                        "snippet": (item.get("content", "") or "")[:300],
                        "evidence_type": "search_snippet",
                    }
                )
    elif tool_result.tool_name == "web_reader":
        url = tool_result.data.get("url", "").strip()
        if url:
            extracted.append(
                {
                    "title": tool_result.data.get("title", url),
                    "url": url,
                    "snippet": tool_result.data.get("content", "") or "",
                    "evidence_type": "webpage_content",
                }
            )
    return extracted


def execute_tool_calls(
    ai_message: AIMessage,
    tools_by_name: dict[str, StructuredTool],
    step_number: int,
    retry_counts: dict[str, int],
    max_retries: int,
    existing_sources: list[dict[str, Any]],
    existing_recovery_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute all tool calls in an AIMessage, evaluate outcomes, and build ToolMessages."""
    tool_messages: list[ToolMessage] = []
    new_logs: list[dict[str, Any]] = []
    updated_retries = dict(retry_counts)
    recovery_events = [dict(ev) for ev in existing_recovery_events]
    sources = list(existing_sources)
    source_indexes = {s.get("url"): index for index, s in enumerate(sources) if s.get("url")}

    for tool_call in ai_message.tool_calls:
        tool_name = tool_call.get("name", "")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id", f"call_{step_number}_{tool_name}")

        tool = tools_by_name.get(tool_name)
        if tool is None:
            result = ToolResult(
                tool_name=tool_name or "unknown",
                success=False,
                error=f"Requested tool '{tool_name}' does not exist.",
                error_type="unknown_tool",
            )
        else:
            try:
                raw_output = tool.invoke(tool_args)
                result = parse_tool_result(raw_output, tool_name)
            except Exception as exc:
                result = ToolResult(
                    tool_name=tool_name,
                    success=False,
                    error=f"Unhandled exception invoking '{tool_name}': {exc}",
                    error_type="execution_exception",
                )

        recovery_event, updated_retries, guidance = evaluate_tool_outcome(
            tool_result=result,
            step_number=step_number,
            retry_counts=updated_retries,
            max_retries=max_retries,
        )

        if result.success:
            # Mark prior unresolved failures for the same tool or an interchangeable
            # information-retrieval tool (e.g., web_reader 403 -> web_search) as recovered.
            retrieval_tools = {"web_search", "web_reader"}
            for ev in recovery_events:
                if ev.get("recovered"):
                    continue
                if ev.get("tool_name") == tool_name:
                    ev["recovered"] = True
                    ev["recovery_action"] += f" -> Recovered on step {step_number}."
                elif tool_name in retrieval_tools and ev.get("tool_name") in retrieval_tools:
                    ev["recovered"] = True
                    ev["recovery_action"] += (
                        f" -> Recovered via alternative tool '{tool_name}' on step {step_number}."
                    )

            for src in extract_sources_from_result(result):
                existing_index = source_indexes.get(src["url"])
                if existing_index is None:
                    source_indexes[src["url"]] = len(sources)
                    sources.append(src)
                elif src["evidence_type"] == "webpage_content":
                    sources[existing_index] = src

        if recovery_event is not None:
            recovery_events.append(recovery_event.model_dump())

        new_logs.append(
            {
                "step": step_number,
                "tool_name": tool_name,
                "args": tool_args,
                "success": result.success,
                "error_type": result.error_type,
                "error": result.error,
                "metadata": result.metadata,
            }
        )

        payload: dict[str, Any] = result.model_dump()
        if guidance:
            payload["recovery_guidance"] = guidance

        tool_messages.append(
            ToolMessage(
                content=json.dumps(payload, default=str),
                tool_call_id=tool_call_id,
                name=tool_name,
            )
        )

    return {
        "tool_messages": tool_messages,
        "tool_logs": new_logs,
        "retry_counts": updated_retries,
        "recovery_events": recovery_events,
        "sources": sources,
    }
