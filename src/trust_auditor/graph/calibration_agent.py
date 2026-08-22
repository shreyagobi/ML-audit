"""Calibration Agent: checks whether the model's stated confidence matches its
actual accuracy, escalating to more historical logs if the initial sample is thin.
"""

from __future__ import annotations

import pandas as pd
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from trust_auditor.checks.calibration import check_calibration
from trust_auditor.graph.mcp_clients import MCPSessions
from trust_auditor.graph.react_loop import run_bounded_tool_loop

SYSTEM_PROMPT = """You are the Calibration Agent auditing whether a credit-risk model's stated
confidence matches its actual accuracy ("when it says 90% sure, is it right 90% of the time?").

You will be shown a check_calibration() result computed on a sample of historical,
resolved predictions.

Decision rule:
- If the overall status is "ok" or "miscalibrated" (clear-cut) AND the sample size is
  reasonable (n >= 40), call finalize immediately with that status.
- If the sample is thin (n < 40) OR the status is "borderline", you MUST call
  pull_more_logs first to get a larger sample, then finalize based on the updated
  evidence. You get exactly one escalation — after that, finalize with whatever the
  evidence shows even if still borderline.
- Your `reasoning` should cite the ECE and Brier score values.
"""


def _format_evidence(result: dict, n: int) -> str:
    return (
        f"check_calibration result (n={n}): overall status = {result['status']}, "
        f"ECE={result['ece']:.4f}, MCE={result['mce']:.4f}, Brier={result['brier_score']:.4f}"
    )


@tool
def pull_more_logs(n: int) -> str:
    """Pull a larger sample of historical resolved predictions (n records) to reduce uncertainty."""
    return ""  # executed manually by the react loop's escalation_handler; body unused


@tool
def finalize(status: str, reasoning: str) -> str:
    """Finalize the calibration verdict now. `status` must be one of ok, borderline, miscalibrated.
    `reasoning` must be ONE short sentence citing the ECE value."""
    return "recorded"


async def run_calibration_agent(sessions: MCPSessions, initial_n: int = 40, escalated_n: int = 300) -> dict:
    async def fetch_and_check(n: int) -> tuple[dict, int]:
        logs = await sessions.call_data_access("get_prediction_logs_tool", {"n": n})
        df = pd.DataFrame(logs)
        result = check_calibration(df["predicted_label"], df["confidence"], df["true_label"])
        return result, len(df)

    result, n_used = await fetch_and_check(initial_n)
    last_result = {"result": result, "n": n_used}

    async def escalate(args: dict) -> str:
        n = int(args.get("n", escalated_n))
        new_result, n_used = await fetch_and_check(n)
        last_result["result"] = new_result
        last_result["n"] = n_used
        return _format_evidence(new_result, n_used)

    llm = ChatOllama(model="llama3.1:8b", temperature=0)
    llm_with_tools = llm.bind_tools([pull_more_logs, finalize])
    llm_finalize_only = llm.bind_tools([finalize])

    finalize_args, trace = await run_bounded_tool_loop(
        llm_with_tools=llm_with_tools,
        llm_finalize_only=llm_finalize_only,
        system_prompt=SYSTEM_PROMPT,
        initial_human_message=_format_evidence(result, n_used) + "\n\nDecide what to do now.",
        escalation_tool_name="pull_more_logs",
        escalation_handler=escalate,
    )

    check_result = {
        "status": finalize_args.get("status", "unknown"),
        "evidence": last_result["result"],
        "reasoning": finalize_args.get("reasoning", ""),
        "escalations": sum(1 for t in trace if t.get("event") == "escalate"),
    }
    return {
        "check_results": {"calibration": check_result},
        "evidence_trace": [{"agent": "calibration", "trace": trace}],
    }
