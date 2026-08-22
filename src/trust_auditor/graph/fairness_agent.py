"""Fairness Agent: checks subgroup parity by sex, re-slicing by age group
(a recognized protected attribute in German Credit fairness literature,
e.g. Kamiran & Calders' 25-year cutoff) if the sex-based slice is ambiguous.
"""

from __future__ import annotations

import pandas as pd
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from trust_auditor.checks.fairness import check_fairness
from trust_auditor.graph.mcp_clients import MCPSessions
from trust_auditor.graph.react_loop import run_bounded_tool_loop

SYSTEM_PROMPT = """You are the Fairness Agent auditing a credit-risk model for subgroup parity.

You will be shown a check_fairness() result: demographic parity difference and
equal opportunity gap, initially sliced by sex.

Decision rule:
- If the result is clearly "ok" or clearly "unfair" on both metrics, call finalize
  immediately with that status.
- If the sex-based result is "borderline", or shows a split (one metric flagged, the
  other not), you MUST call check_by_attribute(attribute="age_group") first to see
  whether a different slice clarifies the picture, then finalize based on whichever
  slice's evidence you find more decisive. You get exactly one re-slice.
- Your `reasoning` should name which metric (demographic parity or equal opportunity)
  drove the verdict, and which attribute slice you used.
"""


def _bucket_age(df: pd.DataFrame) -> pd.Series:
    return pd.Series(["under_25" if a < 25 else "25_or_over" for a in df["age"]], index=df.index)


def _format_evidence(result: dict, attribute: str, n: int) -> str:
    lines = [
        f"check_fairness result (attribute={attribute}, n={n}): overall status = {result['status']}",
        f"  demographic_parity_difference={result['demographic_parity_difference']:.3f} "
        f"({result['status_by_metric']['demographic_parity']})",
        f"  equal_opportunity_gap={result['equal_opportunity_gap']:.3f} "
        f"({result['status_by_metric']['equal_opportunity']})",
    ]
    for group, stats in result["groups"].items():
        lines.append(f"  - {group}: n={stats['n']}, selection_rate={stats['selection_rate']:.3f}, tpr={stats['tpr']:.3f}")
    return "\n".join(lines)


@tool
def check_by_attribute(attribute: str) -> str:
    """Re-run the fairness check sliced by a different attribute. `attribute` must be "age_group"."""
    return ""  # executed manually by the react loop's escalation_handler; body unused


@tool
def finalize(status: str, reasoning: str) -> str:
    """Finalize the fairness verdict now. `status` must be one of ok, borderline, unfair.
    `reasoning` must be ONE short sentence naming which metric and which attribute slice drove the verdict."""
    return "recorded"


async def run_fairness_agent(sessions: MCPSessions, n: int = 400) -> dict:
    logs = await sessions.call_data_access("get_prediction_logs_tool", {"n": n})
    df = pd.DataFrame(logs)
    df["age_group"] = _bucket_age(df)

    result = check_fairness(df["predicted_label"], df["sex"], df["true_label"])
    last_result = {"result": result, "attribute": "sex"}

    async def escalate(args: dict) -> str:
        attribute = args.get("attribute", "age_group")
        if attribute not in df.columns:
            attribute = "age_group"
        new_result = check_fairness(df["predicted_label"], df[attribute], df["true_label"])
        last_result["result"] = new_result
        last_result["attribute"] = attribute
        return _format_evidence(new_result, attribute, len(df))

    llm = ChatOllama(model="llama3.1:8b", temperature=0)
    llm_with_tools = llm.bind_tools([check_by_attribute, finalize])
    llm_finalize_only = llm.bind_tools([finalize])

    finalize_args, trace = await run_bounded_tool_loop(
        llm_with_tools=llm_with_tools,
        llm_finalize_only=llm_finalize_only,
        system_prompt=SYSTEM_PROMPT,
        initial_human_message=_format_evidence(result, "sex", len(df)) + "\n\nDecide what to do now.",
        escalation_tool_name="check_by_attribute",
        escalation_handler=escalate,
    )

    check_result = {
        "status": finalize_args.get("status", "unknown"),
        "evidence": last_result["result"],
        "reasoning": finalize_args.get("reasoning", ""),
        "escalations": sum(1 for t in trace if t.get("event") == "escalate"),
        "attribute_used": last_result["attribute"],
    }
    return {
        "check_results": {"fairness": check_result},
        "evidence_trace": [{"agent": "fairness", "trace": trace}],
    }
