"""Root-Cause Agent: only runs if drift/fairness/calibration flagged
something. Pulls SHAP attributions for the specific prediction being
audited and judges whether the flagged issue looks like a one-off
data-quality glitch in this instance or evidence of a real, systematic shift.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from typing import Literal

from trust_auditor.graph.mcp_clients import MCPSessions
from trust_auditor.graph.state import TrustAuditState

ALL_CHECKS = ("drift", "fairness", "calibration")

SYSTEM_PROMPT = """You are the Root-Cause Agent. A cheaper check (drift, fairness, or
calibration) has flagged something on this specific prediction, and computing SHAP
values is expensive, so you're only invoked when it's actually worth it.

You will be shown which check(s) flagged an issue and the SHAP feature attributions
for this specific prediction (which features pushed it toward "bad credit risk" and
by how much).

Decide: is this flagged issue more consistent with
- "data_glitch": something specific and unusual about THIS instance (e.g. an
  extreme or implausible raw feature value driving an outsized SHAP contribution)
  that wouldn't generalize to other predictions, or
- "real_shift": the SHAP-implicated feature(s) line up with what the flagged
  check(s) actually complained about, suggesting a genuine, generalizable issue, or
- "inconclusive": the evidence doesn't clearly point either way.

Name the specific implicated feature(s) in your reasoning.
"""


class RootCauseVerdict(BaseModel):
    status: Literal["data_glitch", "real_shift", "inconclusive"]
    reasoning: str = Field(description="One or two sentences naming the implicated feature(s)")
    implicated_features: list[str] = Field(description="Feature names driving this judgment")


def should_run_root_cause(check_results: dict) -> bool:
    return any(check_results.get(c, {}).get("status", "ok") != "ok" for c in ALL_CHECKS)


def _format_evidence(check_results: dict, shap_result: dict) -> str:
    lines = ["Flagged checks:"]
    for name in ALL_CHECKS:
        result = check_results.get(name, {})
        if result.get("status", "ok") != "ok":
            lines.append(f"  - {name}: status={result['status']}, reasoning={result.get('reasoning', '')}")

    lines.append(f"\nModel's predicted probability of bad credit risk: {shap_result['predicted_proba_bad']:.3f}")
    lines.append("Top SHAP feature contributions for this specific prediction:")
    for feature, value in shap_result["top_features"]:
        direction = "toward BAD" if value > 0 else "toward GOOD"
        lines.append(f"  - {feature}: {value:+.3f} ({direction})")
    return "\n".join(lines)


async def run_root_cause_agent(sessions: MCPSessions, state: TrustAuditState) -> dict:
    shap_results = await sessions.call_explainability(
        "compute_shap_values_tool", {"instance": state["prediction_input"]}
    )
    shap_result = shap_results[0]

    llm = ChatOllama(model="llama3.1:8b", temperature=0)
    structured_llm = llm.with_structured_output(RootCauseVerdict)

    human_message = _format_evidence(state["check_results"], shap_result) + "\n\nMake your judgment now."
    verdict: RootCauseVerdict = await structured_llm.ainvoke(
        [SystemMessage(SYSTEM_PROMPT), HumanMessage(human_message)]
    )

    check_result = {
        "status": verdict.status,
        "evidence": shap_result,
        "reasoning": verdict.reasoning,
        "implicated_features": verdict.implicated_features,
    }
    return {
        "check_results": {"root_cause": check_result},
        "evidence_trace": [{"agent": "root_cause", "verdict": verdict.model_dump()}],
    }
