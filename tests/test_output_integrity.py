"""Regression tests for CLI encoding, report timestamps, and source evidence."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from langchain_core.messages import HumanMessage, ToolMessage

import main as cli
from agent.executor import extract_sources_from_result
from agent.reporter import format_report_markdown, generate_report, save_report_outputs
from models.schemas import ResearchReport, SourceReference, ToolResult
from utils.logger import ExecutionLogger


class _FakeStructuredLLM:
    def __init__(self, output) -> None:
        self.output = output

    def invoke(self, _messages):
        return self.output


class _FakeReporterLLM:
    def __init__(self, report: ResearchReport) -> None:
        self.report = report

    def with_structured_output(self, _schema):
        return _FakeStructuredLLM(self.report)


class _EncodingStream:
    def __init__(self) -> None:
        self.encoding = "cp1252"
        self.parts: list[str] = []

    def reconfigure(self, *, encoding: str) -> None:
        self.encoding = encoding

    def write(self, value: str) -> int:
        value.encode(self.encoding)
        self.parts.append(value)
        return len(value)

    def getvalue(self) -> str:
        return "".join(self.parts)


def _report(sources: list[SourceReference] | None = None) -> ResearchReport:
    return ResearchReport(
        goal="Compare NVIDIA and AMD FY2025 revenue.",
        executive_summary="NVIDIA’s revenue was greater.",
        key_findings=["FY 2025 revenue comparison."],
        detailed_analysis="Evidence was retrieved from company sources.",
        sources=sources or [],
        task_completion_status="Completed",
    )


def test_cli_configures_utf8_and_exits_successfully(monkeypatch, tmp_path: Path) -> None:
    stdout = _EncodingStream()
    stderr = _EncodingStream()
    monkeypatch.setattr(cli.sys, "stdout", stdout)
    monkeypatch.setattr(cli.sys, "stderr", stderr)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["main.py", "Compare NVIDIA and AMD revenue"],
    )
    monkeypatch.setattr(cli, "get_settings", lambda: type("Settings", (), {"validate_required_keys": lambda self: []})())
    monkeypatch.setattr(
        cli,
        "run_research_agent",
        lambda **_kwargs: {
            "state": {"plan": {"approach_summary": "Compare retrieved reports"}, "recovery_events": []},
            "report": _report(),
            "md_path": tmp_path / "report.md",
            "json_path": tmp_path / "report.json",
            "log_path": tmp_path / "execution.json",
        },
    )

    assert cli.main() == 0
    assert stdout.encoding == "utf-8"
    assert stderr.encoding == "utf-8"
    assert "NVIDIA’s" in stdout.getvalue()
    assert "FY 2025" in stdout.getvalue()
    assert stdout.getvalue().encode("utf-8")


def test_cli_passes_failure_simulation_option_to_agent(monkeypatch, tmp_path: Path) -> None:
    stdout = _EncodingStream()
    stderr = _EncodingStream()
    calls: list[bool] = []
    monkeypatch.setattr(cli.sys, "stdout", stdout)
    monkeypatch.setattr(cli.sys, "stderr", stderr)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["main.py", "--simulate-failure", "Compare NVIDIA and AMD revenue"],
    )
    monkeypatch.setattr(cli, "get_settings", lambda: type("Settings", (), {"validate_required_keys": lambda self: []})())

    def fake_run(**kwargs):
        calls.append(kwargs["simulate_failure"])
        return {
            "state": {"plan": {}, "recovery_events": []},
            "report": _report(),
            "md_path": tmp_path / "report.md",
            "json_path": tmp_path / "report.json",
            "log_path": tmp_path / "execution.json",
        }

    monkeypatch.setattr(cli, "run_research_agent", fake_run)
    assert cli.main() == 0
    assert calls == [True]


def test_report_timestamp_is_dynamic_valid_and_shared_with_outputs(tmp_path: Path) -> None:
    first = _report()
    second = _report()
    assert first.generated_at.tzinfo is not None
    assert first.generated_at.utcoffset() == timedelta(0)
    assert second.generated_at >= first.generated_at
    assert first.generated_at != second.generated_at
    assert datetime.fromisoformat(first.generated_at.isoformat()).utcoffset() == timedelta(0)

    run_timestamp = datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc)
    first.generated_at = run_timestamp
    logger = ExecutionLogger(run_id="timestamp-test", outputs_dir=tmp_path, run_timestamp=run_timestamp)
    logger.log("test", "timestamp consistency")
    markdown_path, json_path = save_report_outputs(first, tmp_path, "timestamp-test")
    log_path = logger.save()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    events = json.loads(log_path.read_text(encoding="utf-8"))
    assert payload["generated_at"] == run_timestamp.isoformat()
    assert f"**Generated (UTC):** {run_timestamp.isoformat()}" in markdown_path.read_text(encoding="utf-8")
    assert all(event["run_timestamp"] == payload["generated_at"] for event in events)
    assert all(datetime.fromisoformat(event["timestamp"]).utcoffset() == timedelta(0) for event in events)


def test_report_sources_keep_exact_evidence_and_exclude_unsupported_citations() -> None:
    observed = [
        {
            "title": "NVIDIA FY2025 Revenue",
            "url": "https://investor.nvidia.com/fy2025",
            "snippet": "NVIDIA FY2025 revenue was $130.5 billion.",
            "evidence_type": "webpage_content",
        },
        {
            "title": "AMD FY2025 Revenue",
            "url": "https://ir.amd.com/fy2025",
            "snippet": "AMD FY2025 revenue was $34.6 billion.",
            "evidence_type": "search_snippet",
        },
        {
            "title": "What is annual revenue?",
            "url": "https://example.com/generic-revenue",
            "snippet": "Annual revenue is money earned in a year.",
            "evidence_type": "search_snippet",
        },
    ]
    report = _report(
        [
            SourceReference(title="Invented", url="https://fabricated.example/source", snippet="unsupported"),
            SourceReference(
                title="NVIDIA FY2025 Revenue",
                url="https://investor.nvidia.com/fy2025",
                snippet="LLM supplied replacement evidence.",
                evidence_type="webpage_content",
            ),
        ]
    )
    requested_timestamp = datetime.now(timezone.utc)

    result = generate_report(
        goal="Compare NVIDIA and AMD FY2025 revenue.",
        plan=None,
        messages=[HumanMessage(content="Source goal")],
        sources=observed,
        recovery_events=[],
        llm=_FakeReporterLLM(report),
        run_timestamp=requested_timestamp,
    )

    assert [source.url for source in result.sources] == [
        "https://investor.nvidia.com/fy2025",
        "https://ir.amd.com/fy2025",
    ]
    assert result.sources[0].snippet == observed[0]["snippet"]
    assert result.sources[0].evidence_type == "webpage_content"
    assert result.sources[1].snippet == observed[1]["snippet"]
    assert result.sources[1].evidence_type == "search_snippet"
    assert any("Excluded 1 citation" in limitation for limitation in result.limitations)
    assert any("search snippets" in limitation for limitation in result.limitations)
    markdown = format_report_markdown(result)
    assert "Retrieved webpage content" in markdown
    assert "Tavily search snippet (webpage not verified)" in markdown
    assert "fabricated.example" not in markdown
    assert "generic-revenue" not in markdown
    assert result.generated_at == requested_timestamp


def test_tool_source_extraction_preserves_url_evidence_and_origin() -> None:
    search_sources = extract_sources_from_result(
        ToolResult(
            tool_name="web_search",
            success=True,
            data={
                "results": [
                    {
                        "title": "NVIDIA revenue",
                        "url": "https://nvidia.example/revenue",
                        "content": "NVIDIA revenue was $130.5 billion.",
                    }
                ]
            },
        )
    )
    page_sources = extract_sources_from_result(
        ToolResult(
            tool_name="web_reader",
            success=True,
            data={
                "title": "NVIDIA report",
                "url": "https://nvidia.example/revenue",
                "content": "Full extracted NVIDIA report text.",
            },
        )
    )
    assert search_sources[0]["url"] == "https://nvidia.example/revenue"
    assert search_sources[0]["snippet"] == "NVIDIA revenue was $130.5 billion."
    assert search_sources[0]["evidence_type"] == "search_snippet"
    assert page_sources[0]["snippet"] == "Full extracted NVIDIA report text."
    assert page_sources[0]["evidence_type"] == "webpage_content"


def test_report_uses_successful_calculator_result_and_downgrades_missing_calculation() -> None:
    report = _report()
    observed_sources = [
        {
            "title": "NVIDIA FY2025 Revenue",
            "url": "https://investor.nvidia.com/fy2025",
            "snippet": "NVIDIA FY2025 revenue was $130.5 billion.",
            "evidence_type": "webpage_content",
        }
    ]
    calculator_message = ToolMessage(
        name="calculator",
        tool_call_id="calc-1",
        content=json.dumps(
            {
                "tool_name": "calculator",
                "success": True,
                "data": {"expression": "130.5 - 34.639", "result": 95.86099999999999},
            }
        ),
    )
    completed = generate_report(
        goal="Calculate the revenue difference between NVIDIA and AMD.",
        plan=None,
        messages=[calculator_message],
        sources=observed_sources,
        recovery_events=[],
        llm=_FakeReporterLLM(report),
    )
    assert completed.calculations == ["130.5 - 34.639 = 95.861"]
    assert completed.task_completion_status == "Completed"

    missing = generate_report(
        goal="Calculate the revenue difference between NVIDIA and AMD.",
        plan=None,
        messages=[],
        sources=observed_sources,
        recovery_events=[],
        llm=_FakeReporterLLM(_report()),
    )
    assert missing.calculations == []
    assert missing.task_completion_status == "Partially Completed"
    assert any("no successful calculator result" in item for item in missing.limitations)
