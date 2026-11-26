"""Unit tests for dynamic LLM-based execution planning."""

from __future__ import annotations

from agent.planner import generate_plan
from models.schemas import ExecutionPlan, PlanStep


class _FakeStructuredLLM:
    def __init__(self, expected_plan: ExecutionPlan) -> None:
        self._plan = expected_plan
        self.received_messages = None

    def invoke(self, messages):
        self.received_messages = messages
        return self._plan


class _FakePlannerLLM:
    def __init__(self, expected_plan: ExecutionPlan) -> None:
        self.structured = _FakeStructuredLLM(expected_plan)

    def with_structured_output(self, schema):
        assert schema is ExecutionPlan
        return self.structured


def test_dynamic_plan_generation() -> None:
    goal = "Compare EV battery market share of CATL and BYD in 2024 and compute their combined share."
    fake_plan = ExecutionPlan(
        goal=goal,
        approach_summary="Search for 2024 EV battery market share data, verify details, and sum shares.",
        steps=[
            PlanStep(
                step_number=1,
                description="Search for 2024 global EV battery market share for CATL and BYD.",
                suggested_tool="web_search",
                rationale="Retrieve up-to-date market share figures.",
            ),
            PlanStep(
                step_number=2,
                description="Calculate combined market share percentage.",
                suggested_tool="calculator",
                rationale="Ensure accurate arithmetic.",
            ),
        ],
        expected_tools=["web_search", "calculator"],
    )
    fake_llm = _FakePlannerLLM(fake_plan)

    plan = generate_plan(goal=goal, llm=fake_llm)

    assert isinstance(plan, ExecutionPlan)
    assert plan.goal == goal
    assert len(plan.steps) == 2
    assert plan.steps[0].suggested_tool == "web_search"
    assert plan.steps[1].suggested_tool == "calculator"
    assert fake_llm.structured.received_messages is not None
    assert goal in fake_llm.structured.received_messages[1].content
