"""Error detection, bounded retry tracking, and LLM-guided recovery support."""

from __future__ import annotations

import json
from typing import Any

from models.schemas import RecoveryEvent, ToolResult


def parse_tool_result(raw_content: Any, tool_name: str) -> ToolResult:
    """Parse a tool output string or dict into a validated ToolResult."""
    if isinstance(raw_content, ToolResult):
        return raw_content
    if isinstance(raw_content, dict):
        return ToolResult.model_validate(raw_content)
    if isinstance(raw_content, str):
        try:
            payload = json.loads(raw_content)
            if isinstance(payload, dict) and "tool_name" in payload and "success" in payload:
                return ToolResult.model_validate(payload)
        except Exception:
            pass
    return ToolResult(
        tool_name=tool_name,
        success=False,
        error=f"Unrecognized or malformed output from tool '{tool_name}': {str(raw_content)[:300]}",
        error_type="invalid_response",
    )


def evaluate_tool_outcome(
    tool_result: ToolResult,
    step_number: int,
    retry_counts: dict[str, int],
    max_retries: int,
) -> tuple[RecoveryEvent | None, dict[str, int], str | None]:
    """
    Inspect a ToolResult for failure or empty data.

    Returns:
        (recovery_event_or_none, updated_retry_counts, recovery_guidance_for_llm_or_none)
    """
    updated_retries = dict(retry_counts)

    if tool_result.success:
        return None, updated_retries, None

    current_retries = updated_retries.get(tool_result.tool_name, 0) + 1
    updated_retries[tool_result.tool_name] = current_retries

    if current_retries <= max_retries:
        guidance = (
            f"Tool '{tool_result.tool_name}' failed ({tool_result.error_type or 'error'}): "
            f"{tool_result.error}. "
            f"Retry budget remaining for '{tool_result.tool_name}': {max_retries - current_retries + 1}. "
            "Decide whether to retry with a modified query/input, switch to an alternative tool "
            "(e.g., use web_search if web_reader failed, or vice versa), or proceed with available data."
        )
        action = f"Returned error context to LLM for retry/alternative decision (attempt {current_retries}/{max_retries})."
    else:
        guidance = (
            f"Tool '{tool_result.tool_name}' failed ({tool_result.error_type or 'error'}): "
            f"{tool_result.error}. "
            f"Maximum retries ({max_retries}) reached for '{tool_result.tool_name}'. "
            "Do NOT call this failing pattern again; use an alternative tool or conclude and document this limitation."
        )
        action = f"Retry budget exhausted ({current_retries}/{max_retries}); instructed LLM to switch approach or conclude."

    event = RecoveryEvent(
        step_number=step_number,
        tool_name=tool_result.tool_name,
        error_type=tool_result.error_type or "unknown_error",
        error_message=tool_result.error or "Unknown tool failure.",
        retry_count=current_retries,
        recovery_action=action,
        recovered=False,
    )
    return event, updated_retries, guidance
