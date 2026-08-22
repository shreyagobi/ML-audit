# Agentic ML Trust Auditor

A multi-agent system that audits a deployed ML model (a German Credit risk
classifier) for drift, fairness, and calibration issues, then debates its
way to a single, evidence-backed trust verdict.

A LangGraph **supervisor** dynamically routes to **Drift**, **Fairness**,
and **Calibration** agents (each a bounded ReAct loop calling MCP tools),
optionally escalates to a **Root-Cause** agent, then hands off to a
**Synthesizer** and an **Adversary** that debate the verdict for up to
`MAX_DEBATE_ROUNDS` before a final decision is written. A FastAPI backend
streams every node transition over SSE to a React/Recharts frontend that
visualizes the graph, evidence, and charts live as the audit runs.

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
python scripts/run_audit.py <test_index>

# API + frontend, for the live dashboard
uvicorn trust_auditor.api.app:app --reload
cd frontend && npm run dev
```

MCP servers are spawned automatically as subprocesses by the graph/API —
they don't need to be started separately. See [mcp_servers/README.md](mcp_servers/README.md)
to run or test them standalone.

## Testing

```bash
pytest
python scripts/test_mcp_servers.py   # spawns both MCP servers and exercises every tool
```
