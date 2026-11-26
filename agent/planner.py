"""Dynamic LLM-based planner that decomposes a natural-language goal into a structured plan."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from models.schemas import ExecutionPlan
from utils.config import DEFAULT_GROQ_MODEL

PLANNER_SYSTEM_PROMPT = """You are the Planning Module of an Autonomous Research Agent.
Given a user's natural-language research goal and the available tools, generate a clear,
task-specific execution plan.

Available tools:
- web_search: Search the live web via Tavily for current information, articles, statistics, and URLs.
- web_reader: Fetch and extract full readable text from a specific HTTP/HTTPS URL.
- calculator: Evaluate mathematical expressions (arithmetic, percentages, growth rates, powers, etc.).

Guidelines:
- Tailor the plan specifically to the user's goal; do NOT use generic boilerplate steps.
- Only include tools that are genuinely relevant to the objective.
- Keep the plan concise and actionable (typically 3 to 6 steps).
- Each step must specify a suggested_tool from ['web_search', 'web_reader', 'calculator', 'synthesis'] and a clear rationale.
"""


def generate_plan(goal: str, llm: Any) -> ExecutionPlan:
    """Use the LLM with structured output to generate a dynamic ExecutionPlan."""
    structured_llm = llm.with_structured_output(ExecutionPlan)
    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"Research Goal: {goal}"),
    ]
    plan = structured_llm.invoke(messages)
    if not isinstance(plan, ExecutionPlan):
        plan = ExecutionPlan.model_validate(plan)
    return plan


def build_default_planner_llm(api_key: str, model: str = DEFAULT_GROQ_MODEL) -> ChatGroq:
    """Create a ChatGroq instance configured for planning."""
    return ChatGroq(api_key=api_key, model=model, temperature=0.1)
