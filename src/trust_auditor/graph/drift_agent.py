"""Drift Agent: checks whether the recent live traffic has drifted from the
training distribution, escalating to a larger live sample if the initial
read is borderline.
"""

from __future__ import annotations

import pandas as pd
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from trust_auditor.checks.drift import check_drift
from trust_auditor.graph.mcp_clients import MCPSessions
from trust_auditor.graph.react_loop import run_bounded_tool_loop
from trust_auditor.model import NUMERIC_FEATURES, SCORED_TRAIN_PATH

SYSTEM_PROMPT = """You are the Drift Agent auditing a credit-risk model for data drift.

You will be shown a check_drift() result comparing recent live traffic against
the training distribution, per numeric feature.

Decision rule:
- If the overall status is "ok" or "drift" (clear-cut), call finalize immediately
  with that status. Do not waste a tool call pulling more data when the evidence
  already gives a clear answer.
- If the overall status is "borderline", you MUST call pull_more_live_data first to
  see whether a larger sample resolves the ambiguity, then finalize based on the
  updated evidence. You get exactly one escalation — after that, finalize with
  whatever the evidence shows even if still borderline.
- Your `reasoning` in finalize should name the specific feature(s) driving your verdict.
"""


def _format_evidence(result: dict, n: int) -> str:
    lines = [f"check_drift result (live sample n={n}): overall status = {result['status']}"]
    for feature, r in result["features"].items():
        lines.append(f"  - {feature}: psi={r['psi']:.3f}, ks_pvalue={r['ks_pvalue']:.3f}, status={r['status']}")
    return "\n".join(lines)


@tool
def pull_more_live_data(n: int) -> str:
    """Pull a larger live sample (n records) to reduce uncertainty before deciding."""
    return ""  # executed manually by the react loop's escalation_handler; body unused


@tool
def finalize(status: str, reasoning: str) -> str:
    """Finalize the drift verdict now. `status` must be one of ok, borderline, drift.
    `reasoning` must be ONE short sentence naming the feature(s) that drove this verdict."""
    return "recorded"


async def run_drift_agent(sessions: MCPSessions, initial_n: int = 30, escalated_n: int = 150) -> dict:
    reference_df = pd.read_csv(SCORED_TRAIN_PATH)[NUMERIC_FEATURES]

    live_sample = await sessions.call_data_access("get_data_sample_tool", {"n": initial_n})
    live_df = pd.DataFrame(live_sample)[NUMERIC_FEATURES]
    result = check_drift(reference_df, live_df)

    last_result = {"result": result, "n": initial_n}

    async def escalate(args: dict) -> str:
        n = int(args.get("n", escalated_n))
        sample = await sessions.call_data_access("get_data_sample_tool", {"n": n})
        df = pd.DataFrame(sample)[NUMERIC_FEATURES]
        new_result = check_drift(reference_df, df)
        last_result["result"] = new_result
        last_result["n"] = n
        return _format_evidence(new_result, n)

    llm = ChatOllama(model="llama3.1:8b", temperature=0)
    llm_with_tools = llm.bind_tools([pull_more_live_data, finalize])
    llm_finalize_only = llm.bind_tools([finalize])

    finalize_args, trace = await run_bounded_tool_loop(
        llm_with_tools=llm_with_tools,
        llm_finalize_only=llm_finalize_only,
        system_prompt=SYSTEM_PROMPT,
        initial_human_message=_format_evidence(result, initial_n) + "\n\nDecide what to do now.",
        escalation_tool_name="pull_more_live_data",
        escalation_handler=escalate,
    )

    check_result = {
        "status": finalize_args.get("status", "unknown"),
        "evidence": last_result["result"],
        "reasoning": finalize_args.get("reasoning", ""),
        "escalations": sum(1 for t in trace if t.get("event") == "escalate"),
    }
    return {
        "check_results": {"drift": check_result},
        "evidence_trace": [{"agent": "drift", "trace": trace}],
    }
