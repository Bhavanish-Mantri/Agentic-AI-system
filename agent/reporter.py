"""Structured report generator producing validated Markdown and JSON outputs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from models.schemas import ResearchReport, SourceReference
from utils.config import DEFAULT_GROQ_MODEL

REPORTER_SYSTEM_PROMPT = """You are the Report Generation Module of an Autonomous Research Agent.
Synthesize the research findings strictly from the tool outputs, sources, and recovery events
observed during execution.

Rules:
- Never fabricate facts, statistics, or URLs that were not observed in tool outputs.
- Cite only relevant URLs present in the collected sources, and use their associated evidence.
- Distinguish extracted webpage content from search-result snippets; do not describe a snippet as a page that was read.
- Preserve units (e.g., USD billions, %) in all findings and calculations. Only list calculations computed with `calculator` or directly verified from retrieved values.
- Clearly document any tool failures, alternative-source recoveries (e.g., falling back to `web_search` after an HTTP 403 on `web_reader`), incomplete data, or execution limits under `limitations`.
- Set `task_completion_status` accurately:
  - 'Completed': all parts of the goal were answered and execution did not hit the step limit with pending tool calls.
  - 'Partially Completed': useful findings were gathered, but execution hit `MAX_EXECUTION_STEPS` with pending tool calls or a required sub-task/calculation remained incomplete.
  - 'Failed': no usable evidence was gathered to answer the goal.
"""


def build_default_reporter_llm(api_key: str, model: str = DEFAULT_GROQ_MODEL) -> ChatGroq:
    """Create a ChatGroq instance configured for report synthesis."""
    return ChatGroq(api_key=api_key, model=model, temperature=0.1)


def generate_report(
    goal: str,
    plan: dict[str, Any] | None,
    messages: list[Any],
    sources: list[dict[str, Any]],
    recovery_events: list[dict[str, Any]],
    llm: Any,
    execution_limit_reached: bool = False,
    pending_tools: list[str] | None = None,
    run_timestamp: datetime | None = None,
) -> ResearchReport:
    """Use the LLM with structured output to synthesize a ResearchReport."""
    structured_llm = llm.with_structured_output(ResearchReport)

    transcript_lines: list[str] = []
    for msg in messages:
        role = getattr(msg, "type", msg.__class__.__name__)
        content = getattr(msg, "content", "")
        if content:
            transcript_lines.append(f"[{role}] {str(content)[:1000]}")

    limit_note = (
        f"YES — reached MAX_EXECUTION_STEPS while pending tool calls remained: {pending_tools or []}"
        if execution_limit_reached
        else "No"
    )

    context_prompt = (
        f"Research Goal: {goal}\n\n"
        f"Execution Limit Reached With Pending Tools: {limit_note}\n\n"
        f"Execution Plan: {json.dumps(plan or {}, indent=2)}\n\n"
        f"Observed Sources (including evidence_type and evidence snippet): {json.dumps(sources, indent=2)}\n\n"
        f"Recovery Events: {json.dumps(recovery_events, indent=2)}\n\n"
        f"Execution Trace:\n" + "\n".join(transcript_lines[-10:])
    )

    report = structured_llm.invoke(
        [
            SystemMessage(content=REPORTER_SYSTEM_PROMPT),
            HumanMessage(content=context_prompt),
        ]
    )
    if not isinstance(report, ResearchReport):
        report = ResearchReport.model_validate(report)

    calculator_calculations = _extract_calculator_calculations(messages)
    if calculator_calculations:
        report.calculations = calculator_calculations

    calculation_required = bool(
        re.search(r"\b(calculate|compute|difference|sum|average|ratio|percentage)\b", goal, re.IGNORECASE)
    )
    if calculation_required and not calculator_calculations:
        if report.task_completion_status == "Completed":
            report.task_completion_status = (
                "Partially Completed" if (sources or report.key_findings) else "Failed"
            )
        report.limitations.append(
            "A calculation was requested, but no successful calculator result was recorded."
        )

    # Enforce accurate completion status when execution was truncated by step limits.
    if execution_limit_reached:
        if report.task_completion_status == "Completed":
            report.task_completion_status = (
                "Partially Completed" if (sources or report.key_findings) else "Failed"
            )
        limit_limitation = (
            f"Execution reached MAX_EXECUTION_STEPS before completing pending tool call(s): "
            f"{', '.join(pending_tools or ['unknown'])}."
        )
        if not any("MAX_EXECUTION_STEPS" in lim or "execution limit" in lim.lower() for lim in report.limitations):
            report.limitations.append(limit_limitation)
    elif not sources and not report.key_findings:
        report.task_completion_status = "Failed"

    observed_sources = _validated_observed_sources(goal, sources)
    observed_by_url = {src["url"]: src for src in observed_sources}
    unsupported_citations = [
        source for source in report.sources if source.url not in observed_by_url
    ]
    report.sources = [
        SourceReference(
            title=source["title"],
            url=source["url"],
            snippet=source["snippet"],
            evidence_type=source["evidence_type"],
        )
        for source in observed_sources
    ]
    if unsupported_citations:
        report.limitations.append(
            f"Excluded {len(unsupported_citations)} citation(s) that were not backed by collected source evidence."
        )

    snippet_sources = [
        source for source in report.sources if source.evidence_type == "search_snippet"
    ]
    if snippet_sources:
        report.limitations.append(
            f"{len(snippet_sources)} cited source(s) are supported only by Tavily search snippets; "
            "their webpages were not successfully read."
        )

    unread_source_urls = set()
    for event in recovery_events:
        if event.get("tool_name") != "web_reader":
            continue
        url = event.get("url")
        if not url:
            match = re.search(r"https?://[^\s'\"<>]+", event.get("error_message", ""))
            url = match.group(0) if match else None
        if url:
            unread_source_urls.add(url)
    if unread_source_urls:
        report.limitations.append(
            "The following source URL(s) could not be read directly: "
            + ", ".join(sorted(unread_source_urls))
            + "."
        )

    report.generated_at = _as_utc(run_timestamp or datetime.now(timezone.utc))

    return report


def _as_utc(value: datetime) -> datetime:
    """Return a timezone-aware UTC datetime."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Report timestamps must be timezone-aware.")
    return value.astimezone(timezone.utc)


def _extract_calculator_calculations(messages: list[Any]) -> list[str]:
    """Return calculations only from successful calculator tool responses."""
    calculations: list[str] = []
    for message in messages:
        if getattr(message, "name", None) != "calculator":
            continue
        try:
            payload = json.loads(getattr(message, "content", ""))
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(payload, dict) or payload.get("success") is not True:
            continue
        data = payload.get("data")
        if not isinstance(data, dict):
            continue
        expression = data.get("expression")
        result = data.get("result")
        if not isinstance(expression, str) or not expression.strip():
            continue
        if isinstance(result, bool) or not isinstance(result, (int, float)):
            continue
        formatted_result = format(result, ".15g") if isinstance(result, float) else str(result)
        calculation = f"{expression.strip()} = {formatted_result}"
        if calculation not in calculations:
            calculations.append(calculation)
    return calculations


def _validated_observed_sources(
    goal: str,
    sources: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Keep relevant, valid URLs with non-empty evidence from actual tool results."""
    entity_tokens = {
        token
        for token in re.findall(r"\b[A-Z][A-Z0-9.-]{1,}\b", goal)
        if token not in {"FY", "USD", "URL", "API"}
    }
    goal_tokens = {
        token.casefold()
        for token in re.findall(r"[A-Za-z0-9]{4,}", goal)
        if token.casefold() not in {
            "their", "respective", "from", "with", "find", "reliable",
            "sources", "calculate", "absolute", "difference", "explain",
        }
    }

    validated: dict[str, dict[str, str]] = {}
    for source in sources:
        url = str(source.get("url", "")).strip()
        parsed_url = urlparse(url)
        snippet = str(source.get("snippet", "")).strip()
        evidence_type = source.get("evidence_type")
        if (
            parsed_url.scheme not in {"http", "https"}
            or not parsed_url.netloc
            or not snippet
            or evidence_type not in {"webpage_content", "search_snippet"}
        ):
            continue

        source_text = f"{source.get('title', '')} {snippet}"
        if entity_tokens:
            is_relevant = any(
                re.search(rf"\b{re.escape(entity)}\b", source_text, re.IGNORECASE)
                for entity in entity_tokens
            )
        else:
            source_tokens = {
                token.casefold() for token in re.findall(r"[A-Za-z0-9]{4,}", source_text)
            }
            is_relevant = bool(goal_tokens & source_tokens)
        if not is_relevant:
            continue

        normalized = {
            "title": str(source.get("title") or url),
            "url": url,
            "snippet": snippet,
            "evidence_type": evidence_type,
        }
        existing = validated.get(url)
        if existing is None or (
            evidence_type == "webpage_content"
            and existing["evidence_type"] != "webpage_content"
        ):
            validated[url] = normalized
    return list(validated.values())


def format_report_markdown(report: ResearchReport) -> str:
    """Render a ResearchReport into clean, structured Markdown."""
    lines: list[str] = [
        f"# Research Report: {report.goal}",
        "",
        f"**Status:** {report.task_completion_status}  ",
        f"**Generated (UTC):** {_as_utc(report.generated_at).isoformat()}",
        "",
        "## Executive Summary",
        report.executive_summary,
        "",
        "## Key Findings",
    ]
    if report.key_findings:
        for finding in report.key_findings:
            lines.append(f"- {finding}")
    else:
        lines.append("- No key findings recorded.")

    lines.extend(["", "## Detailed Analysis", report.detailed_analysis, ""])

    if report.calculations:
        lines.append("## Calculations")
        for calc in report.calculations:
            lines.append(f"- {calc}")
        lines.append("")

    lines.append("## Sources")
    if report.sources:
        for idx, src in enumerate(report.sources, start=1):
            lines.append(f"{idx}. [{src.title}]({src.url})")
            if src.snippet:
                evidence_label = (
                    "Retrieved webpage content"
                    if src.evidence_type == "webpage_content"
                    else "Tavily search snippet (webpage not verified)"
                )
                lines.append(f"   - *{evidence_label}:* {src.snippet}")
    else:
        lines.append("No external sources were retrieved.")

    lines.extend(["", "## Limitations & Execution Notes"])
    if report.limitations:
        for lim in report.limitations:
            lines.append(f"- {lim}")
    else:
        lines.append("- None reported.")

    return "\n".join(lines) + "\n"


def save_report_outputs(
    report: ResearchReport,
    outputs_dir: Path,
    run_id: str,
) -> tuple[Path, Path]:
    """Save the ResearchReport as both Markdown and JSON in outputs_dir."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    md_path = outputs_dir / f"report_{run_id}.md"
    json_path = outputs_dir / f"report_{run_id}.json"

    md_path.write_text(format_report_markdown(report), encoding="utf-8")
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return md_path, json_path
