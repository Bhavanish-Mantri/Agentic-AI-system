"""LangGraph orchestration wiring planner, executor, tools, recovery, and reporter."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from agent.executor import build_default_executor_llm, execute_tool_calls, run_executor_step
from agent.planner import build_default_planner_llm, generate_plan
from agent.reporter import build_default_reporter_llm, generate_report, save_report_outputs
from agent.state import AgentState
from models.schemas import ExecutionPlan, PlanStep, ResearchReport
from tools.calculator import create_calculator_tool
from tools.web_reader import create_web_reader_tool
from tools.web_search import FailureInjector, create_web_search_tool
from utils.config import Settings, get_settings
from utils.logger import ExecutionLogger


def build_research_graph(
    planner_llm: Any,
    executor_llm: Any,
    reporter_llm: Any,
    tools: list[Any],
    logger: ExecutionLogger | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    run_timestamp: datetime | None = None,
) -> Any:
    """Construct and compile the LangGraph StateGraph for the research agent."""
    report_timestamp = run_timestamp or datetime.now(timezone.utc)
    tools_by_name = {tool.name: tool for tool in tools}
    llm_with_tools = executor_llm.bind_tools(tools)

    def _emit(stage: str, message: str, level: str = "INFO", details: dict[str, Any] | None = None) -> None:
        if logger is not None:
            event = logger.log(stage=stage, message=message, level=level, details=details)
        else:
            event = {"stage": stage, "message": message, "level": level, "details": details or {}}
        if on_event is not None:
            on_event(event)

    def planner_node(state: AgentState) -> dict[str, Any]:
        _emit("planner", f"Generating dynamic execution plan for goal: {state['goal']}")
        try:
            plan = generate_plan(state["goal"], planner_llm)
        except Exception as exc:
            err_str = str(exc)
            _emit("planner", f"Plan generation failed: {err_str[:300]}", level="ERROR")
            # Create a minimal fallback plan so execution can still attempt tool calls.
            plan = ExecutionPlan(
                goal=state["goal"],
                approach_summary="Fallback: plan generation failed; attempting direct web search.",
                steps=[
                    PlanStep(
                        step_number=1,
                        description="Search the web for information related to the goal.",
                        suggested_tool="web_search",
                        rationale="Fallback after planner error.",
                    )
                ],
                expected_tools=["web_search"],
            )
        plan_dict = plan.model_dump()
        _emit(
            "planner",
            f"Generated {len(plan.steps)}-step plan using tools: {', '.join(plan.expected_tools) or 'dynamic'}",
            details={"plan": plan_dict},
        )
        return {"plan": plan_dict, "status": "executing"}

    def agent_node(state: AgentState) -> dict[str, Any]:
        step_num = state["step_count"] + 1
        _emit("executor", f"Agent reasoning step {step_num}/{state['max_steps']}")
        try:
            ai_message = run_executor_step(
                goal=state["goal"],
                plan=state.get("plan"),
                messages=state.get("messages", []),
                llm_with_tools=llm_with_tools,
                step_count=state["step_count"],
                max_steps=state["max_steps"],
            )
        except Exception as exc:
            err_str = str(exc)
            is_rate_limit = "rate_limit" in err_str.lower() or "429" in err_str
            level = "WARNING" if is_rate_limit else "ERROR"
            label = "Rate limit reached" if is_rate_limit else "LLM invocation failed"
            _emit("executor", f"{label}: {err_str[:300]}", level=level)
            # Return a text-only AIMessage so the graph routes to reporter instead of tools.
            ai_message = AIMessage(
                content=(
                    f"[Agent stopped: {label}] {err_str[:500]}. "
                    "Proceeding to synthesize report from evidence gathered so far."
                )
            )
        if ai_message.tool_calls:
            names = [tc.get("name", "unknown") for tc in ai_message.tool_calls]
            _emit("executor", f"LLM selected tools: {', '.join(names)}", details={"tool_calls": ai_message.tool_calls})
        else:
            _emit("executor", "LLM concluded tool execution and is ready for report synthesis.")
        return {
            "messages": [ai_message],
            "step_count": step_num,
        }

    def tools_node(state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return {}

        outcome = execute_tool_calls(
            ai_message=last_msg,
            tools_by_name=tools_by_name,
            step_number=state["step_count"],
            retry_counts=state.get("retry_counts", {}),
            max_retries=state["max_retries"],
            existing_sources=state.get("sources", []),
            existing_recovery_events=state.get("recovery_events", []),
        )

        for log_entry in outcome["tool_logs"]:
            if log_entry["success"]:
                _emit("tool", f"Tool '{log_entry['tool_name']}' succeeded.", details=log_entry)
            else:
                _emit(
                    "recovery",
                    f"Tool '{log_entry['tool_name']}' failed ({log_entry['error_type']}): {log_entry['error']}",
                    level="WARNING",
                    details=log_entry,
                )

        prior_recovered = {
            (ev.get("step_number"), ev.get("tool_name")): ev.get("recovered")
            for ev in state.get("recovery_events", [])
        }
        for ev in outcome["recovery_events"]:
            key = (ev.get("step_number"), ev.get("tool_name"))
            if ev.get("recovered") and not prior_recovered.get(key):
                _emit(
                    "recovery",
                    f"Recovered from step {ev.get('step_number')} {ev.get('tool_name')} failure: {ev.get('recovery_action')}",
                    details=ev,
                )

        return {
            "messages": outcome["tool_messages"],
            "tool_logs": state.get("tool_logs", []) + outcome["tool_logs"],
            "retry_counts": outcome["retry_counts"],
            "recovery_events": outcome["recovery_events"],
            "sources": outcome["sources"],
        }

    def reporter_node(state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1] if state.get("messages") else None
        pending_tools = (
            [tc.get("name", "unknown") for tc in last_msg.tool_calls]
            if isinstance(last_msg, AIMessage) and last_msg.tool_calls
            else []
        )
        execution_limit_reached = bool(pending_tools) and state["step_count"] >= state["max_steps"]

        _emit("reporter", "Synthesizing final structured research report.")
        report = generate_report(
            goal=state["goal"],
            plan=state.get("plan"),
            messages=state.get("messages", []),
            sources=state.get("sources", []),
            recovery_events=state.get("recovery_events", []),
            llm=reporter_llm,
            execution_limit_reached=execution_limit_reached,
            pending_tools=pending_tools,
            run_timestamp=report_timestamp,
        )
        _emit("reporter", f"Report generated with status: {report.task_completion_status}")
        status_map = {
            "Completed": "completed",
            "Partially Completed": "partially_completed",
            "Failed": "failed",
        }
        return {
            "report": report.model_dump(),
            "status": status_map.get(report.task_completion_status, "completed"),
        }

    def route_after_agent(state: AgentState) -> str:
        last_msg = state["messages"][-1]
        has_tool_calls = isinstance(last_msg, AIMessage) and bool(last_msg.tool_calls)
        if has_tool_calls and state["step_count"] < state["max_steps"]:
            return "tools"
        if has_tool_calls and state["step_count"] >= state["max_steps"]:
            _emit(
                "executor",
                f"Reached max execution steps ({state['max_steps']}); proceeding to report synthesis.",
                level="WARNING",
            )
        return "reporter"

    graph = StateGraph(AgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("reporter", reporter_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "reporter": "reporter"})
    graph.add_edge("tools", "agent")
    graph.add_edge("reporter", END)

    return graph.compile()


def run_research_agent(
    goal: str,
    settings: Settings | None = None,
    simulate_failure: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the full autonomous research workflow end-to-end and persist outputs."""
    cfg = settings or get_settings()
    missing_keys = cfg.validate_required_keys()
    if missing_keys:
        raise ValueError(
            f"Missing required API key(s): {', '.join(missing_keys)}. "
            "Configure them in your .env file or environment variables."
        )

    run_timestamp = datetime.now(timezone.utc)
    run_id = run_timestamp.strftime("%Y%m%d_%H%M%S_%f")
    exec_logger = ExecutionLogger(
        run_id=run_id,
        outputs_dir=cfg.outputs_dir,
        run_timestamp=run_timestamp,
    )

    failure_injector = FailureInjector(fail_first_n=1, error_type="timeout") if simulate_failure else None
    if simulate_failure:
        exec_logger.log(
            "setup",
            "Test-only failure injection enabled: first web_search call will return a simulated timeout.",
            level="WARNING",
        )

    tools = [
        create_web_search_tool(api_key=cfg.tavily_api_key, failure_injector=failure_injector),
        create_web_reader_tool(timeout=cfg.request_timeout),
        create_calculator_tool(),
    ]

    compiled_graph = build_research_graph(
        planner_llm=build_default_planner_llm(api_key=cfg.groq_api_key, model=cfg.groq_model),
        executor_llm=build_default_executor_llm(api_key=cfg.groq_api_key, model=cfg.groq_model),
        reporter_llm=build_default_reporter_llm(api_key=cfg.groq_api_key, model=cfg.groq_model),
        tools=tools,
        logger=exec_logger,
        on_event=on_event,
        run_timestamp=run_timestamp,
    )

    initial_state: AgentState = {
        "goal": goal.strip(),
        "plan": None,
        "messages": [],
        "step_count": 0,
        "max_steps": cfg.max_execution_steps,
        "retry_counts": {},
        "max_retries": cfg.max_tool_retries,
        "tool_logs": [],
        "recovery_events": [],
        "sources": [],
        "status": "planning",
        "report": None,
        "error": None,
        "simulate_failure": simulate_failure,
    }

    final_state = compiled_graph.invoke(initial_state)

    report_obj = ResearchReport.model_validate(final_state["report"])
    md_path, json_path = save_report_outputs(report_obj, cfg.outputs_dir, run_id)
    log_path = exec_logger.save()

    return {
        "run_id": run_id,
        "state": final_state,
        "report": report_obj,
        "events": exec_logger.events,
        "md_path": md_path,
        "json_path": json_path,
        "log_path": log_path,
    }
