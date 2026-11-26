"""CLI entry point for the Autonomous Research Agent."""

from __future__ import annotations

import argparse
import json
import sys

from agent.graph import run_research_agent
from agent.reporter import format_report_markdown
from utils.config import get_settings


def configure_console_encoding() -> None:
    """Use UTF-8 for CLI output where the active streams support reconfiguration."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def main() -> int:
    configure_console_encoding()
    parser = argparse.ArgumentParser(description="Autonomous Research Agent CLI")
    parser.add_argument("goal", nargs="?", help="Natural-language research goal.")
    parser.add_argument(
        "--simulate-failure",
        action="store_true",
        help="Enable test-only failure injection on the first web_search call to demonstrate recovery.",
    )
    args = parser.parse_args()

    goal = args.goal
    if not goal:
        goal = input("Enter your research goal: ").strip()

    if not goal:
        print("Error: Research goal cannot be empty.", file=sys.stderr)
        return 1

    settings = get_settings()
    missing = settings.validate_required_keys()
    if missing:
        print(
            f"Configuration error: Missing required environment variable(s): {', '.join(missing)}.\n"
            "Copy .env.example to .env and add your API keys.",
            file=sys.stderr,
        )
        return 1

    def _on_event(event: dict) -> None:
        print(f"[{event['stage'].upper()}] {event['message']}")

    result = run_research_agent(
        goal=goal,
        settings=settings,
        simulate_failure=args.simulate_failure,
        on_event=_on_event,
    )

    state = result["state"]
    print("\n=== GENERATED EXECUTION PLAN ===")
    print(json.dumps(state.get("plan"), indent=2))

    if state.get("recovery_events"):
        print("\n=== RECOVERY EVENTS ===")
        print(json.dumps(state.get("recovery_events"), indent=2))

    print("\n=== FINAL RESEARCH REPORT ===\n")
    print(format_report_markdown(result["report"]))
    print(f"Saved Markdown report: {result['md_path']}")
    print(f"Saved JSON report:     {result['json_path']}")
    print(f"Saved execution log:   {result['log_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
