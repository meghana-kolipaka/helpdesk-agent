# Helpdesk Agent

[![CI](https://github.com/meghana-kolipaka/helpdesk-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/meghana-kolipaka/helpdesk-agent/actions/workflows/ci.yml)

An enterprise IT-helpdesk agent built with **LangGraph**, an **MCP tool server**, and a
**RAG pipeline** (FAISS vector index). Employees ask a question; the agent classifies it,
retrieves from an IT knowledge base, and either answers with a citation or opens a ticket
when the issue is risky, out of scope, low-confidence, or a tool fails.

The whole system runs **offline and deterministically** (no API keys), so its behaviour is
covered by tests and a golden-dataset evaluation that runs in CI.

## Architecture

```
                 +-----------+     +-----------+      confident &     +---------+
 question ------>| classify  |---->| retrieve  |---- in scope -------->| answer  |--> END
                 | (intent,  |     | search_kb |                       | + source|
                 |  priority)|     +-----------+                       +---------+
                 +-----------+           |  security incident / hardware fault /
                                         |  out of scope / low score / tool error
                                         v
                                   +-----------+
                                   | escalate  |--> create_ticket --> END
                                   +-----------+

        HelpdeskTools (retry + auth + structured errors)
          |- search_kb      <- FAISS index over chunked markdown docs
          |- create_ticket  <- ticket backend (API key required, may fail transiently)
          `- get_ticket
                |
                +--> used in-process by the LangGraph agent
                +--> served over MCP (stdio) by helpdesk/mcp_server.py
```

| Module | What it does |
| --- | --- |
| `helpdesk/rag.py` | Heading-aware chunking, IDF-weighted hashing embedder, FAISS `IndexFlatIP` retrieval |
| `helpdesk/tools.py` | Tool wrappers: exponential-backoff retry for transient errors only, API-key auth, input validation, structured `{ok, error, detail}` results |
| `helpdesk/mcp_server.py` | MCP server (`FastMCP`) exposing `search_kb`, `create_ticket`, `get_ticket` |
| `helpdesk/agent.py` | LangGraph state graph with conditional routing and an optional `llm` hook |
| `helpdesk/evals.py` | Golden-set metrics, CI regression gate, chunk-size / embedder experiments |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q                 # 56 tests, incl. a real MCP-over-stdio round trip
python -m helpdesk.evals            # golden-set evaluation (exit code 1 on regression)
python -m helpdesk.evals --experiments
python -m helpdesk.agent            # interactive demo
```

### Use the tools from an MCP client (e.g. Claude Desktop)

```json
{
  "mcpServers": {
    "helpdesk": {
      "command": "python",
      "args": ["-m", "helpdesk.mcp_server"],
      "cwd": "/path/to/helpdesk-agent",
      "env": { "HELPDESK_API_KEY": "choose-a-secret" }
    }
  }
}
```

The server refuses to start without `HELPDESK_API_KEY`; the key is what the ticket backend
authenticates against.

## Design decisions

- **Retry only what is safe to retry.** `TransientToolError` is retried with exponential
  backoff; `AuthError` and `ValidationError` fail fast. Tests assert the exact backoff
  schedule and that auth failures are never retried.
- **Tools never raise to the agent.** Every tool returns a structured result, so a failing
  dependency becomes a routing decision (escalate) rather than a crash. If the ticket system
  itself is down, the user still gets a clear fallback message.
- **Risky intents always escalate.** Security incidents and hardware faults open a ticket
  (critical / high priority) even when retrieval is confident.
- **Deterministic core, pluggable LLM.** Intent rules and extractive answers keep CI
  reproducible. `build_graph(tools, llm=...)` accepts any `(question, passages) -> str`
  callable to generate answers with a model, and `KnowledgeBase` accepts any embedder.
- **Evaluation as a gate.** `python -m helpdesk.evals` scores intent accuracy, routing
  accuracy and retrieval hit@3 on `data/golden.json` and returns exit code 1 below 0.90, so
  CI fails on regressions.

## Chunking and embedding experiments

`python -m helpdesk.evals --experiments` (25 questions: 17 standard + 8 hard paraphrases):

| Embedder | max_words | chunks | hit@1 | hit@3 |
| --- | ---: | ---: | ---: | ---: |
| hashing | 30 | 26 | 0.783 | 0.783 |
| hashing | 60 | 15 | 0.826 | 0.913 |
| hashing | 90 | 14 | 0.826 | 0.913 |
| hashing + IDF | 30 | 26 | 0.826 | 0.870 |
| hashing + IDF | 60 | 15 | 0.870 | 0.913 |
| hashing + IDF | 90 | 14 | 0.870 | 0.913 |

Takeaways: IDF weighting helps top-1 ranking, and very small chunks hurt recall because
sections get split from their context. With 23 retrievable questions, each question is about
4 points, so treat differences as directional, not statistically significant.

## Known limitations

- The default embedder is **lexical** (hashed n-grams), not a neural model. It misses
  paraphrases with no shared vocabulary; the hard set shows this (hit@1 0.87). Swap in a
  sentence-transformer or hosted embedding model through the `Embedder` interface for real
  semantic recall.
- Intent classification is keyword-based. It is transparent and testable, but an LLM or
  trained classifier would handle phrasing the rules do not cover.
- The ticket backend is SQLite standing in for a real ITSM API (ServiceNow, Jira).
- The agent calls the tools in-process; the MCP server exposes the same functions to external
  clients rather than the agent consuming them over MCP.

## Project layout

```
helpdesk/        agent, rag, tools, mcp_server, evals
data/kb/         knowledge-base markdown documents
data/golden*.json  evaluation questions
tests/           unit, integration and MCP stdio tests
.github/workflows/ci.yml   mypy + pytest + eval gate on Python 3.11 and 3.12
```
