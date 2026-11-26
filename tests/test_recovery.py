"""Integration tests for LLM tool selection, failure detection, recovery, and reporting."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from agent.graph import build_research_graph
from agent.recovery import evaluate_tool_outcome
from agent.reporter import format_report_markdown
from models.schemas import ExecutionPlan, PlanStep, ResearchReport, SourceReference, ToolResult
from tools.calculator import create_calculator_tool
from tools.web_search import FailureInjector, create_web_search_tool


class _FakeStructuredLLM:
    def __init__(self, output) -> None:
        self._output = output

    def invoke(self, _messages):
        return self._output


class _FakePlannerLLM:
    def __init__(self, plan: ExecutionPlan) -> None:
        self._plan = plan

    def with_structured_output(self, _schema):
        return _FakeStructuredLLM(self._plan)


class _FakeReporterLLM:
    def __init__(self, report: ResearchReport) -> None:
        self._report = report

    def with_structured_output(self, _schema):
        return _FakeStructuredLLM(self._report)


class _FakeExecutorLLM:
    """Simulates sequential LLM tool-calling decisions reacting to tool failures."""

    def __init__(self) -> None:
        self.calls = 0

    def bind_tools(self, _tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "web_search",
                        "args": {"query": "NVIDIA 2024 revenue", "max_results": 3},
                        "id": "call_1",
                    }
                ],
            )
        if self.calls == 2:
            # Verify the error and recovery_guidance were passed back to the LLM.
            last_tool_payload = json.loads(messages[-1].content)
            assert last_tool_payload["success"] is False
            assert "recovery_guidance" in last_tool_payload
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "web_search",
                        "args": {"query": "NVIDIA fiscal 2024 revenue billion", "max_results": 3},
                        "id": "call_2",
                    }
                ],
            )
        if self.calls == 3:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculator",
                        "args": {"expression": "(60.9 - 27.0) / 27.0 * 100"},
                        "id": "call_3",
                    }
                ],
            )
        return AIMessage(content="Gathered NVIDIA revenue and calculated YoY growth.")


def test_evaluate_tool_outcome_respects_retry_bounds() -> None:
    failed = ToolResult(
        tool_name="web_search",
        success=False,
        error="Simulated timeout",
        error_type="timeout",
    )
    ev1, retries1, guidance1 = evaluate_tool_outcome(failed, step_number=1, retry_counts={}, max_retries=1)
    assert ev1 is not None
    assert retries1["web_search"] == 1
    assert "Retry budget remaining" in guidance1

    ev2, retries2, guidance2 = evaluate_tool_outcome(failed, step_number=2, retry_counts=retries1, max_retries=1)
    assert ev2 is not None
    assert retries2["web_search"] == 2
    assert "Maximum retries (1) reached" in guidance2


def test_end_to_end_graph_with_induced_failure_and_recovery(tmp_path: Path) -> None:
    goal = "Find NVIDIA 2024 revenue and compute YoY growth from 27.0B."
    plan = ExecutionPlan(
        goal=goal,
        approach_summary="Search NVIDIA 2024 revenue and calculate growth percentage.",
        steps=[
            PlanStep(
                step_number=1,
                description="Search for NVIDIA 2024 revenue.",
                suggested_tool="web_search",
                rationale="Need revenue figures.",
            ),
            PlanStep(
                step_number=2,
                description="Compute YoY percentage growth.",
                suggested_tool="calculator",
                rationale="Calculate exact growth.",
            ),
        ],
        expected_tools=["web_search", "calculator"],
    )
    report = ResearchReport(
        goal=goal,
        executive_summary="NVIDIA 2024 revenue reached $60.9B, up ~125.56% YoY.",
        key_findings=["Revenue grew from $27.0B to $60.9B."],
        detailed_analysis="Verified via web search and calculator.",
        calculations=["(60.9 - 27.0) / 27.0 * 100 = 125.55555555555556"],
        sources=[SourceReference(title="NVIDIA Report", url="https://example.com/nvda", snippet="$60.9B")],
        task_completion_status="Completed",
        limitations=["Initial web_search attempt timed out and recovered on retry."],
    )

    mock_tavily = MagicMock()
    mock_tavily.search.return_value = {
        "results": [
            {
                "title": "NVIDIA Report",
                "url": "https://example.com/nvda",
                "content": "NVIDIA revenue was $60.9B.",
            }
        ]
    }
    injector = FailureInjector(fail_first_n=1, error_type="timeout")
    tools = [
        create_web_search_tool(client=mock_tavily, failure_injector=injector),
        create_calculator_tool(),
    ]

    graph = build_research_graph(
        planner_llm=_FakePlannerLLM(plan),
        executor_llm=_FakeExecutorLLM(),
        reporter_llm=_FakeReporterLLM(report),
        tools=tools,
    )

    final_state = graph.invoke(
        {
            "goal": goal,
            "plan": None,
            "messages": [],
            "step_count": 0,
            "max_steps": 10,
            "retry_counts": {},
            "max_retries": 2,
            "tool_logs": [],
            "recovery_events": [],
            "sources": [],
            "status": "planning",
            "report": None,
            "error": None,
            "simulate_failure": True,
        }
    )

    assert final_state["status"] == "completed"
    assert len(final_state["tool_logs"]) == 3
    assert final_state["tool_logs"][0]["success"] is False
    assert final_state["tool_logs"][1]["success"] is True
    assert final_state["tool_logs"][2]["success"] is True

    assert len(final_state["recovery_events"]) == 1
    assert final_state["recovery_events"][0]["recovered"] is True
    assert final_state["recovery_events"][0]["error_type"] == "timeout"

    parsed_report = ResearchReport.model_validate(final_state["report"])
    md = format_report_markdown(parsed_report)
    assert "# Research Report:" in md
    assert "https://example.com/nvda" in md


def test_alternative_tool_recovery_marks_web_reader_403_recovered() -> None:
    from unittest.mock import patch
    import requests as req_lib
    from tools.web_reader import create_web_reader_tool

    goal = "Get NVIDIA 2024 revenue."
    plan = ExecutionPlan(
        goal=goal,
        approach_summary="Read SEC filing or fall back to web search.",
        steps=[
            PlanStep(
                step_number=1,
                description="Read SEC filing.",
                suggested_tool="web_reader",
                rationale="Primary source.",
            )
        ],
        expected_tools=["web_reader", "web_search"],
    )
    report = ResearchReport(
        goal=goal,
        executive_summary="NVIDIA FY2024 revenue was $60.9B.",
        key_findings=["NVIDIA FY2024 revenue: $60.9 billion."],
        detailed_analysis="Recovered via web_search after SEC 403.",
        sources=[SourceReference(title="NVIDIA PR", url="https://investor.nvidia.com/pr", snippet="$60.9B")],
        task_completion_status="Completed",
        limitations=["SEC filing returned HTTP 403; recovered via web_search."],
    )

    class _AltRecoveryExecutor:
        def __init__(self) -> None:
            self.calls = 0

        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "web_reader",
                            "args": {"url": "https://www.sec.gov/Archives/edgar/data/1045810/nvda.htm"},
                            "id": "call_1",
                        }
                    ],
                )
            if self.calls == 2:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "web_search", "args": {"query": "NVIDIA FY2024 revenue"}, "id": "call_2"}
                    ],
                )
            return AIMessage(content="Found NVIDIA FY2024 revenue via web_search.")

    mock_tavily = MagicMock()
    mock_tavily.search.return_value = {
        "results": [{"title": "NVIDIA PR", "url": "https://investor.nvidia.com/pr", "content": "$60.9B"}]
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 403
    http_err = req_lib.HTTPError("403 Forbidden", response=mock_resp)

    tools = [create_web_reader_tool(), create_web_search_tool(client=mock_tavily)]
    graph = build_research_graph(
        planner_llm=_FakePlannerLLM(plan),
        executor_llm=_AltRecoveryExecutor(),
        reporter_llm=_FakeReporterLLM(report),
        tools=tools,
    )

    with patch("tools.web_reader.requests.get", side_effect=http_err):
        final_state = graph.invoke(
            {
                "goal": goal,
                "plan": None,
                "messages": [],
                "step_count": 0,
                "max_steps": 6,
                "retry_counts": {},
                "max_retries": 2,
                "tool_logs": [],
                "recovery_events": [],
                "sources": [],
                "status": "planning",
                "report": None,
                "error": None,
                "simulate_failure": False,
            }
        )

    assert len(final_state["recovery_events"]) == 1
    ev = final_state["recovery_events"][0]
    assert ev["tool_name"] == "web_reader"
    assert ev["error_type"] == "http_error"
    assert ev["recovered"] is True
    assert "alternative tool 'web_search'" in ev["recovery_action"]


def test_execution_limit_reached_marks_report_partially_completed() -> None:
    goal = "Compare NVIDIA and AMD 2024 revenue."
    plan = ExecutionPlan(
        goal=goal,
        approach_summary="Search both companies.",
        steps=[
            PlanStep(step_number=1, description="Search NVIDIA", suggested_tool="web_search", rationale="Data"),
        ],
        expected_tools=["web_search"],
    )
    # Even if mocked reporter returns Completed, reporter_node/generate_report must downgrade it.
    over_optimistic_report = ResearchReport(
        goal=goal,
        executive_summary="Partial info.",
        key_findings=["Partial finding."],
        detailed_analysis="Incomplete.",
        sources=[],
        task_completion_status="Completed",
        limitations=[],
    )

    class _AlwaysSearchExecutor:
        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            return AIMessage(
                content="",
                tool_calls=[{"name": "web_search", "args": {"query": "NVIDIA 2024"}, "id": "call_1"}],
            )

    graph = build_research_graph(
        planner_llm=_FakePlannerLLM(plan),
        executor_llm=_AlwaysSearchExecutor(),
        reporter_llm=_FakeReporterLLM(over_optimistic_report),
        tools=[create_web_search_tool(client=MagicMock())],
    )

    final_state = graph.invoke(
        {
            "goal": goal,
            "plan": None,
            "messages": [],
            "step_count": 0,
            "max_steps": 1,
            "retry_counts": {},
            "max_retries": 2,
            "tool_logs": [],
            "recovery_events": [],
            "sources": [],
            "status": "planning",
            "report": None,
            "error": None,
            "simulate_failure": False,
        }
    )

    assert final_state["status"] == "partially_completed"
    assert final_state["report"]["task_completion_status"] == "Partially Completed"
    assert any("MAX_EXECUTION_STEPS" in lim for lim in final_state["report"]["limitations"])
