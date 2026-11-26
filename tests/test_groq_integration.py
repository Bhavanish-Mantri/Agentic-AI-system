"""Tests for Groq configuration, ChatGroq builder functions, and tool/structured-output binding."""

from __future__ import annotations

from langchain_groq import ChatGroq

from agent.executor import build_default_executor_llm
from agent.planner import build_default_planner_llm
from agent.reporter import build_default_reporter_llm
from models.schemas import ExecutionPlan, ResearchReport
from tools.calculator import create_calculator_tool
from tools.web_reader import create_web_reader_tool
from tools.web_search import create_web_search_tool
from utils.config import get_settings


def test_groq_env_config_and_validation(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_123")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly_test_123")

    settings = get_settings()
    assert settings.groq_api_key == "gsk_test_123"
    assert settings.groq_model == "openai/gpt-oss-20b"
    assert settings.tavily_api_key == "tvly_test_123"
    assert settings.validate_required_keys() == []


def test_groq_missing_key_validation(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("TAVILY_API_KEY", "")

    settings = get_settings()
    missing = settings.validate_required_keys()
    assert "GROQ_API_KEY" in missing
    assert "TAVILY_API_KEY" in missing


def test_chatgroq_builders_support_structured_output_and_tools() -> None:
    planner_llm = build_default_planner_llm(api_key="gsk_test_key", model="openai/gpt-oss-20b")
    executor_llm = build_default_executor_llm(api_key="gsk_test_key", model="openai/gpt-oss-20b")
    reporter_llm = build_default_reporter_llm(api_key="gsk_test_key", model="openai/gpt-oss-20b")

    assert isinstance(planner_llm, ChatGroq)
    assert isinstance(executor_llm, ChatGroq)
    assert isinstance(reporter_llm, ChatGroq)
    assert planner_llm.model_name == "openai/gpt-oss-20b"

    assert planner_llm.with_structured_output(ExecutionPlan) is not None
    assert reporter_llm.with_structured_output(ResearchReport) is not None

    tools = [
        create_web_search_tool(api_key="tvly_test"),
        create_web_reader_tool(),
        create_calculator_tool(),
    ]
    bound = executor_llm.bind_tools(tools)
    assert bound is not None
