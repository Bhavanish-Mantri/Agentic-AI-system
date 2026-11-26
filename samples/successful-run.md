# Successful Live Research Run

**Type:** Live API verification
**Model:** `openai/gpt-oss-20b`
**Run ID:** `20261126_153121_863867`

This run used real Groq planning/execution/reporting and real Tavily search. It was not a mocked test.

## Goal

Compare the annual revenue of NVIDIA and AMD for their respective fiscal years 2025. Find the figures from reliable sources, calculate the absolute revenue difference using the calculator tool, and explain the comparison.

## Planning Trace

The planner generated a 6-step plan using `web_search`, `web_reader`, `calculator`, and synthesis.

## Observed Tool Calls

1. `web_search` — succeeded
2. `web_search` — succeeded
3. `web_reader` — succeeded
4. `web_reader` — succeeded
5. `calculator` — succeeded with `130.5-34.6 = 95.9`

One PDF annual report was not directly parsed because the reader does not support PDF content. The report disclosed this limitation.

## Result

- Status: `Completed`
- Reported NVIDIA FY2025 revenue: `$130.5 billion`
- Reported AMD FY2025 revenue: `$34.6 billion`
- Absolute difference: `$95.9 billion`
- Sources collected: 9
- UTC report timestamp: `2026-11-26T15:31:21.863867+00:00`

## Artifacts

- [Markdown report](../outputs/report_20261126_153121_863867.md)
- [JSON report](../outputs/report_20261126_153121_863867.json)
- [Execution log](../outputs/execution_log_20261126_153121_863867.json)
