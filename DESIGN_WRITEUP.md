# Autonomous Research Agent — Design Decisions

The implementation is a small LangGraph agent rather than a conventional chatbot. A Groq-planner decomposes each goal into a Pydantic `ExecutionPlan`; the execution agent then follows the plan while Groq dynamically chooses between Tavily search, webpage extraction, and a safe calculator. LangGraph coordinates the planner, agent, tool, recovery, and reporter nodes.

The three tools cover independent subtasks. Tavily discovers live sources, `web_reader` extracts fuller text from supported public pages, and the calculator performs exact expression evaluation with a restricted AST. Structured `ToolResult` and Pydantic report models keep tool and report data predictable.

Tool failures are bounded by `MAX_TOOL_RETRIES` and `MAX_EXECUTION_STEPS`. A failed call creates an explicit recovery event and guidance for the next LLM decision. The first search timeout can also be deliberately simulated with `--simulate-failure` or the Streamlit checkbox. Execution status is not forced to “Completed” if a required calculation or tool call remains incomplete.

The source layer preserves Tavily URLs and snippets. If the same URL is later retrieved successfully, extracted webpage content upgrades the evidence. Reports label search-only evidence and inaccessible pages explicitly. This is deliberately more conservative than presenting every search hit as fully verified.

### Limitations

The webpage reader cannot parse PDFs or every modern page format. Search relevance, provider quotas, model availability, and source quality affect live results. The implementation is a topic/evidence-based research assistant, not a claim-by-claim independent fact-checking system.

### With more time

I would add PDF text extraction, stronger source-credibility ranking, per-claim citations, and provider-aware retry/backoff. A small content-cache and a clearer sample-run manifest would improve repeatability, while a deployment or container setup would be useful without changing the core agent architecture.
