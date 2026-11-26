# Autonomous Research Agent

A Python agentic AI application that converts a natural-language research goal into a structured plan, uses live tools to gather evidence, recovers from failures, and produces Markdown and JSON reports.

The project uses Groq, LangGraph, Tavily, Streamlit, and the existing Python CLI.

## Features

- Natural-language research goals
- Groq-generated structured execution plans
- Visible planning traces in the CLI and Streamlit UI
- Dynamic LangGraph tool routing
- Tavily web search
- HTML/text webpage extraction
- Safe AST-based calculator
- Bounded retries and alternative-tool recovery
- Deliberate timeout simulation
- Markdown and JSON reports
- UTC timestamps, source evidence provenance, and structured execution logs
- Windows UTF-8 console output

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| LLM planning and tool selection | Groq |
| Live model | `openai/gpt-oss-20b` |
| Agent orchestration | LangGraph |
| Live web search | Tavily Search API |
| User interface | Streamlit |
| CLI | Python `argparse` |
| Structured data | Pydantic |
| Web extraction | Requests and Beautiful Soup |
| Testing | pytest |

The code-level fallback model is also `openai/gpt-oss-20b`. Set `GROQ_MODEL=openai/gpt-oss-20b` for the demonstrated live configuration.

## Architecture

```mermaid
flowchart TD
    Goal["Natural-language research goal"] --> Planner["Groq planner"]
    Planner --> Plan["Visible execution plan"]
    Plan --> Agent["LangGraph execution agent"]

    Agent -->|Dynamic tool selection| Tools["Available tools"]
    Tools --> Search["web_search - Tavily"]
    Tools --> Reader["web_reader - webpage"]
    Tools --> Calculator["calculator - AST"]

    Search --> Result["Structured ToolResult"]
    Reader --> Result
    Calculator --> Result

    Result --> Recovery["Retry and recovery evaluation"]
    Recovery -->|Failure guidance| Agent
    Result --> Sources["Collected URLs and evidence"]
    Sources --> Agent

    Agent -->|Complete or execution limit| Reporter["Groq report generator"]
    Reporter --> Report["Validated structured report"]
    Report --> Markdown["Markdown report"]
    Report --> JSON["JSON report"]
    Result --> ExecutionLog["JSON execution log"]
    Recovery --> ExecutionLog
```

Source diagram: [docs/architecture.mmd](docs/architecture.mmd).

## Workflow

1. The CLI or Streamlit UI collects a natural-language goal.
2. The planner produces an ordered `ExecutionPlan` before tools run.
3. The execution agent sends tool-call decisions dynamically to LangGraph.
4. Search, reader, and calculator results are normalized as structured `ToolResult` values.
5. Failed calls increment a bounded retry count and provide guidance to the LLM.
6. Successful searches retain Tavily URLs and snippets.
7. Successful webpage reads retain extracted webpage content and replace weaker evidence for the same URL.
8. The reporter generates a Markdown/JSON report and records limits or missing evidence.

## Tools

### `web_search`

- Calls Tavily with `max_results` constrained to 1–5.
- Preserves result title, URL, snippet, and metadata.
- Supports a test-only first-call timeout simulation.

### `web_reader`

- Fetches HTTP/HTTPS URLs.
- Extracts readable text from HTML or text responses.
- Limits extracted text to 2500 characters.
- Does not parse PDF or unsupported binary content.
- Rejects localhost, private, loopback, link-local, reserved, and unresolved unsafe targets.
- Disables automatic redirects and validates every redirect destination.

### `calculator`

- Uses a restricted Python AST.
- Supports arithmetic, powers, functions, percentages, and constants `pi` and `e`.
- Rejects unsafe expressions and division by zero.

## Project Structure

```text
autonomous-research-agent/
├── agent/
│   ├── executor.py
│   ├── graph.py
│   ├── planner.py
│   ├── recovery.py
│   ├── reporter.py
│   └── state.py
├── models/
│   └── schemas.py
├── tools/
│   ├── calculator.py
│   ├── web_reader.py
│   └── web_search.py
├── utils/
│   ├── config.py
│   └── logger.py
├── tests/
├── outputs/
├── samples/
├── docs/
├── app.py
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Prerequisites

- Python 3
- `pip`
- Groq API key
- Tavily API key
- Internet access for live execution

The exact minimum Python version is not declared in the project dependencies.

## Installation

### Windows PowerShell

```powershell
cd "<project-directory>"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS or Linux

```bash
cd "<project-directory>"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
cp .env.example .env
```

## Environment Configuration

The required and optional variables are defined in `.env.example`.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | None | Required Groq authentication |
| `TAVILY_API_KEY` | None | Required Tavily authentication |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model |
| `MAX_EXECUTION_STEPS` | `12` | Maximum agent steps |
| `MAX_TOOL_RETRIES` | `2` | Retry budget per tool |
| `REQUEST_TIMEOUT` | `15` | Web reader timeout in seconds |
| `OUTPUTS_DIR` | `outputs` | Report directory |

The CLI and Streamlit application stop with a configuration error if required keys are missing or contain the `.env.example` placeholders.

Never commit `.env`. It is excluded by `.gitignore`.

## Run the CLI

### Windows

```powershell
python main.py "Compare annual revenue of NVIDIA and AMD for fiscal year 2025 and calculate the difference."
```

### macOS or Linux

```bash
python3 main.py "Compare annual revenue of NVIDIA and AMD for fiscal year 2025 and calculate the difference."
```

Without a positional goal, the CLI asks for input.

The CLI prints the generated plan before tool execution and then prints any recovery events and the final report. It reconfigures stdout/stderr for UTF-8 on supported Windows consoles.

## Run Streamlit

### Windows

```powershell
python -m streamlit run app.py
```

### macOS or Linux

```bash
python3 -m streamlit run app.py
```

Streamlit provides model and execution settings, a goal input, live stage events, a visible plan, tool logs, recovery events, source display, and Markdown/JSON downloads.

## Failure Simulation

The CLI accepts:

```powershell
python main.py --simulate-failure "Find NVIDIA and AMD 2025 revenue and calculate the difference."
```

The first `web_search` call returns a test-only timeout. The executor receives the structured error and retry guidance, then normally retries or changes tools. The resulting execution log records both the failure and recovery status.

In Streamlit, enable **Simulate first web_search timeout**.

This failure is simulated. Unit tests also use mocked Groq and Tavily behavior and do not consume live API calls.

## Report Output

Each run creates:

- `outputs/report_<run_id>.md`
- `outputs/report_<run_id>.json`
- `outputs/execution_log_<run_id>.json`

Reports contain:

- Completion status
- UTC generated timestamp
- Executive summary
- Key findings
- Detailed analysis
- Calculator calculations
- Source URLs and evidence
- Limitations and execution notes

The same timezone-aware UTC run timestamp is used by the report and execution log. Each execution event also has its own UTC event timestamp.

Sources that were only found by Tavily are labeled as search snippets and are not described as successfully retrieved webpages. URLs that could not be read are disclosed. Topic/evidence filtering does not independently verify every claim.

## Sample Runs

- [Successful live research run](samples/successful-run.md)
- [Live simulated-failure recovery run](samples/failure-recovery-run.md)

These transcripts were produced during live Groq and Tavily verification. They do not contain mock or fabricated tool results.

## Testing

Run all tests:

```powershell
python -m pytest -v
```

macOS/Linux:

```bash
python3 -m pytest -v
```

Run compilation checks:

```powershell
python -m compileall -q agent models tools utils tests app.py main.py
```

The suite includes mocked Groq, Tavily, webpage, calculator, recovery, Streamlit, timestamp, UTF-8, and source-integrity tests. Mocked tests are not live API integration tests.

## Known Limitations

- PDFs are not parsed directly by `web_reader`.
- HTTP 403, unsupported content, timeouts, DNS failure, and network errors can prevent webpage retrieval.
- Search snippets may remain the only evidence for an inaccessible page.
- Search relevance and report quality depend on provider and model responses.
- The report is not a claim-by-claim independent fact-checking system.
- Live runs can be interrupted by provider quotas, model limits, or network errors.
- Execution status is downgraded when the step limit or required calculation is not completed.

## Submission Documents

- [Architecture source](docs/architecture.mmd)
- [One-page design write-up](DESIGN_WRITEUP.md)
- [Successful run transcript](samples/successful-run.md)
- [Failure-recovery transcript](samples/failure-recovery-run.md)

## Security

- API keys belong only in `.env` or process environment variables.
- `.env` is excluded from Git.
- `.venv`, caches, temporary files, and generated report files are excluded from submissions.
- The webpage reader blocks private and local network targets and validates redirect destinations.
- If a real key is ever committed or shared, rotate it immediately.
