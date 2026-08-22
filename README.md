# Agentic ML Trust Auditor

A crew of LLM agents that interrogates a deployed ML model instead of
trusting its output at face value — checking it for drift, unfairness, and
miscalibration, then *arguing about the verdict* before committing to one.

Most model-monitoring tools compute a metric, compare it to a threshold,
and call it a day. This project treats "is this model trustworthy?" as a
question that deserves investigation, not a single number — so a
Supervisor agent decides what to look into and in what order, specialist
agents go gather evidence with real tools, and a Synthesizer/Adversary
pair debate the result until they either agree or run out of rounds.

## How an audit unfolds

```
                        ┌──────────────┐
             ┌─────────▶│  SUPERVISOR  │◀─────────┐
             │          └──────┬───────┘          │
             │     routes to whichever check(s)    │
             │     still need investigating…       │
             │                 │                    │
     ┌───────┴───────┬─────────┴─────────┬─────────┴───────┐
     │     DRIFT      │     FAIRNESS      │    CALIBRATION   │
     │ (ReAct + MCP)  │   (ReAct + MCP)   │   (ReAct + MCP)  │
     └───────┬────────┴─────────┬─────────┴─────────┬───────┘
             └─────────┬────────┴────────┬───────────┘
                        ▼ …until Supervisor says "done"
              ┌───────────────────┐
              │  something flagged? │
              └────────┬───────────┘
                yes ▼        ▼ no
          ┌────────────┐     │
          │ ROOT CAUSE │     │
          │  (SHAP)    │     │
          └──────┬─────┘     │
                 └─────┬─────┘
                        ▼
              ┌───────────────────┐
        ┌────▶│    SYNTHESIZER    │
        │     └─────────┬─────────┘
        │               ▼
        │     ┌───────────────────┐
        │     │     ADVERSARY      │  "I disagree — here's why"
        │     └─────────┬─────────┘
        │               ▼
        │      verdicts agree, or
        └──────  MAX_DEBATE_ROUNDS   ──▶  FINAL VERDICT
                    exceeded?              (trust_score, label, reasoning)
```

The Supervisor doesn't run a fixed pipeline — it reads what's been found
so far and *decides* what to check next, so a clean run and a suspicious
one take genuinely different paths through the graph. Each specialist
agent is a bounded ReAct loop that calls real MCP tools (not canned
data) to pull training-distribution stats, live prediction batches, and
historical outcomes. If a check comes back flagged, a Root-Cause agent
pulls SHAP explanations before anyone renders a verdict. And the verdict
itself isn't just whichever agent spoke last — the Synthesizer and
Adversary independently commit to a label, and if they don't match, they
go another round, citing specific evidence against each other, up to
`MAX_DEBATE_ROUNDS` — a real disagreement trail, not a rubber stamp.

Every one of those node transitions streams live over SSE to a React
dashboard, so you watch the routing decisions, tool calls, and debate
happen in real time rather than waiting on a final report.

## Architecture

```
model.py, data.py              baseline XGBoost credit-risk model + German Credit data
checks/                        drift / fairness / calibration statistical checks
mcp_servers/                   MCP tool servers (data access, SHAP explainability)
graph/                         LangGraph agent crew (supervisor, checks, root-cause,
                                synthesizer, adversary, debate loop)
api/                           FastAPI app streaming audit runs over SSE
frontend/                      React + TS + Vite dashboard for live audit visualization
scripts/                       CLI entry points and MCP integration tests
tests/                         pytest suite
```

## Setup

Requires Python 3.11+, Node 18+, and [Ollama](https://ollama.com) running
locally with the `llama3.1:8b` model pulled (`ollama pull llama3.1:8b`) —
every agent in the graph calls it.

```bash
pip install -r requirements.txt
pip install -e .

# Train the baseline model and produce scored train/test sets consumed by
# the checks and MCP servers
python -m trust_auditor.model

cd frontend && npm install
```

## Running

```bash
# CLI: audit a single test-set row end-to-end, printing each agent's output
# as it happens — routing decisions, check results, debate rounds, verdict
python scripts/run_audit.py <test_index>

# API + frontend, for the live dashboard
uvicorn trust_auditor.api.app:app --reload
cd frontend && npm run dev
```

MCP servers are spawned automatically as subprocesses by the graph/API —
they don't need to be started separately. See [mcp_servers/README.md](mcp_servers/README.md)
to run or test them standalone.

Since every agent calls a local LLM, a full run genuinely takes a few
minutes on CPU — that's the debate loop doing real reasoning, not a hang.

## Testing

```bash
pytest                                # 33 tests: checks, API, data access, explainability
python scripts/test_mcp_servers.py    # spawns both MCP servers, calls every tool for real
```
