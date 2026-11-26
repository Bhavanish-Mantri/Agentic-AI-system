"""Streamlit UI for the Autonomous Research Agent."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from utils.config import get_settings

st.set_page_config(
    page_title="Autonomous Research Agent",
    page_icon="🔎",
    layout="wide",
)

st.title("Autonomous Research Agent")
st.caption(
    "LangGraph-orchestrated research agent with dynamic LLM planning, "
    "autonomous tool selection, failure recovery, and structured reporting."
)

settings = get_settings()

with st.sidebar:
    st.header("Configuration")
    model_name = st.text_input("Groq Model", value=settings.groq_model)
    max_steps = st.number_input("Max Execution Steps", min_value=2, max_value=25, value=settings.max_execution_steps)
    max_retries = st.number_input("Max Retries per Tool", min_value=0, max_value=5, value=settings.max_tool_retries)
    simulate_failure = st.checkbox(
        "Simulate first web_search timeout (Recovery Demo)",
        value=False,
        help="Test-only failure injection: makes the first web_search call fail with a simulated timeout so the LLM must recover.",
    )

    missing_keys = settings.validate_required_keys()
    if missing_keys:
        st.error(f"Missing API key(s): {', '.join(missing_keys)}. Add them to `.env`.")
    else:
        st.success("API keys configured.")

goal_input = st.text_area(
    "Research Goal",
    placeholder="e.g., Compare the 2024 market share and recent AI strategy of AMD vs NVIDIA, and calculate the revenue growth gap.",
    height=100,
)

execute_clicked = st.button("Execute Research", type="primary", use_container_width=False)

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if execute_clicked:
    if not goal_input.strip():
        st.warning("Please enter a natural-language research goal.")
    elif missing_keys:
        st.error(
            f"Cannot execute research. Missing required API key(s): {', '.join(missing_keys)}. "
            "Configure them in `.env` and restart or reload."
        )
    else:
        runtime_settings = replace(
            settings,
            groq_model=model_name.strip() or settings.groq_model,
            max_execution_steps=int(max_steps),
            max_tool_retries=int(max_retries),
        )

        status_box = st.status("Running Autonomous Research Agent...", expanded=True)
        live_events: list[dict] = []
        plan_placeholder = st.empty()

        def handle_event(event: dict) -> None:
            live_events.append(event)
            stage = event.get("stage", "info").upper()
            msg = event.get("message", "")
            status_box.write(f"**[{stage}]** {msg}")
            if event.get("stage") == "planner" and "plan" in event.get("details", {}):
                plan_data = event["details"]["plan"]
                with plan_placeholder.container():
                    st.subheader("Generated Execution Plan")
                    st.write(f"**Strategy:** {plan_data.get('approach_summary', '')}")
                    for step in plan_data.get("steps", []):
                        st.markdown(
                            f"- **Step {step['step_number']}** (`{step['suggested_tool']}`): "
                            f"{step['description']} — *{step['rationale']}*"
                        )

        try:
            from agent.graph import run_research_agent

            result = run_research_agent(
                goal=goal_input.strip(),
                settings=runtime_settings,
                simulate_failure=simulate_failure,
                on_event=handle_event,
            )
            st.session_state.last_result = result
            status_box.update(label="Research completed!", state="complete", expanded=False)
            plan_placeholder.empty()
        except Exception as exc:
            status_box.update(label="Research execution failed", state="error", expanded=True)
            st.error(f"Execution failed: {exc}")

result = st.session_state.last_result
if result is not None:
    state = result["state"]
    report = result["report"]
    plan = state.get("plan") or {}

    st.divider()
    col_status, col_steps, col_sources, col_recoveries = st.columns(4)
    col_status.metric("Status", report.task_completion_status)
    col_steps.metric("Agent Steps", state.get("step_count", 0))
    col_sources.metric("Sources Collected", len(report.sources))
    col_recoveries.metric("Recovery Events", len(state.get("recovery_events", [])))

    tab_report, tab_plan, tab_tools, tab_recovery, tab_sources = st.tabs(
        ["Final Report", "Execution Plan", "Tool Invocation Logs", "Recovery & Retry Events", "Sources"]
    )

    with tab_report:
        from agent.reporter import format_report_markdown

        md_content = format_report_markdown(report)
        st.markdown(md_content)

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="Download Report (Markdown)",
                data=md_content,
                file_name=f"research_report_{result['run_id']}.md",
                mime="text/markdown",
            )
        with dl_col2:
            st.download_button(
                label="Download Report (JSON)",
                data=report.model_dump_json(indent=2),
                file_name=f"research_report_{result['run_id']}.json",
                mime="application/json",
            )

    with tab_plan:
        st.write(f"**Approach Summary:** {plan.get('approach_summary', 'N/A')}")
        st.write(f"**Expected Tools:** {', '.join(plan.get('expected_tools', [])) or 'N/A'}")
        for step in plan.get("steps", []):
            st.markdown(
                f"**Step {step['step_number']}** — Tool: `{step['suggested_tool']}`  \n"
                f"{step['description']}  \n"
                f"*Rationale:* {step['rationale']}"
            )

    with tab_tools:
        tool_logs = state.get("tool_logs", [])
        if not tool_logs:
            st.info("No tools were invoked.")
        else:
            for idx, entry in enumerate(tool_logs, start=1):
                badge = "SUCCESS" if entry.get("success") else f"FAILED ({entry.get('error_type')})"
                with st.expander(f"#{idx} Step {entry.get('step')} — {entry.get('tool_name')} [{badge}]"):
                    st.json(entry)

    with tab_recovery:
        recovery_events = state.get("recovery_events", [])
        if not recovery_events:
            st.info("No failures or recovery events occurred during this run.")
        else:
            for ev in recovery_events:
                state_label = "Recovered" if ev.get("recovered") else "Unresolved / Handled"
                st.warning(
                    f"**Step {ev.get('step_number')} | `{ev.get('tool_name')}` | "
                    f"{ev.get('error_type')} | {state_label}**\n\n"
                    f"- Error: {ev.get('error_message')}\n"
                    f"- Retry Count: {ev.get('retry_count')}\n"
                    f"- Action: {ev.get('recovery_action')}"
                )

    with tab_sources:
        if not report.sources:
            st.info("No external sources were cited.")
        else:
            for idx, src in enumerate(report.sources, start=1):
                st.markdown(f"{idx}. [{src.title}]({src.url})")
                if src.snippet:
                    st.caption(src.snippet)
