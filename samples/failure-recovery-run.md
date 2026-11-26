# Live Failure-Recovery Run

**Type:** Live API execution with simulated tool failure
**Model:** `openai/gpt-oss-20b`
**Run ID:** `20261126_153455_229087`

The Groq, Tavily, reader, and calculator integrations were live. Only the first `web_search` timeout was simulated.

## Goal

Compare the annual revenue of NVIDIA and AMD for their respective fiscal years 2025. Find the figures from reliable sources, calculate the absolute revenue difference using the calculator tool, and explain the comparison.

## Planning and Failure Trace

1. Setup enabled test-only failure injection.
2. The planner generated a 6-step plan.
3. The first `web_search` call for NVIDIA fiscal year 2025 revenue returned a simulated timeout.
4. The timeout and retry guidance were passed back to the execution agent.
5. A subsequent `web_search` call succeeded.
6. The reader and search tools continued gathering evidence.
7. The calculator succeeded with `130.5-34.6 = 95.9`.
8. The reporter generated a completed report.

Observed recovery events:

- Initial `web_search` timeout
- Recovery via a successful subsequent `web_search`
- One additional reader/search alternative recovery recorded during the run

## Result

- Status: `Completed`
- Absolute revenue difference: `$95.9 billion`
- Sources collected: 13
- UTC report timestamp: `2026-11-26T15:34:55.229087+00:00`

## Artifacts

- [Markdown report](../outputs/report_20261126_153455_229087.md)
- [JSON report](../outputs/report_20261126_153455_229087.json)
- [Execution log](../outputs/execution_log_20261126_153455_229087.json)
