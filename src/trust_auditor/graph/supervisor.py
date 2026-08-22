"""Supervisor: reads live state and decides which check to run next.

This is the graph's dynamic-routing point (brief Section 2, item 1) — the
order checks run in, and whether all three run at all, depends on the LLM's
read of the triage signals and what's already come back, not a fixed
sequence baked into the graph's edges.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from trust_auditor.graph.root_cause_agent import should_run_root_cause
from trust_auditor.graph.state import TrustAuditState

ALL_CHECKS = ("drift", "fairness", "calibration")

SYSTEM_PROMPT = """You are the Supervisor routing a credit-risk model trust audit.

Decide which check to run next based on the triage signals and which checks have
already completed - you are not following a fixed order.

Guidance:
- Drift, fairness, and calibration each catch a different failure mode; none
  substitutes for another. All three must eventually run before you finish.
- If triage signals show an atypical input (large amount/duration z-score) or low
  model confidence, prioritize drift and calibration earlier - an unusual input is
  exactly when you most want to know if the underlying data or confidence behavior
  has shifted.
- Never pick a check that has already completed.
- Once all three have completed, call finish.
"""


class RouteDecision(BaseModel):
    next: Literal["drift", "fairness", "calibration", "finish"] = Field(
        description="Which check to run next, or finish once enough checks have run."
    )
    reasoning: str = Field(description="One short sentence explaining the choice.")


def _format_state(state: TrustAuditState) -> str:
    completed = state.get("check_results", {})
    lines = ["Triage signals:"]
    for k, v in state["triage_signals"].items():
        lines.append(f"  {k}: {v}")
    mo = state["model_output"]
    lines.append(f"\nModel output: predicted_label={mo['label']}, confidence={mo['confidence']:.3f}")
    lines.append("\nChecks completed so far:")
    if not completed:
        lines.append("  (none yet)")
    for name, result in completed.items():
        lines.append(f"  - {name}: status={result.get('status')}")
    pending = [c for c in ALL_CHECKS if c not in completed]
    lines.append(f"\nChecks not yet run: {pending if pending else 'none'}")
    return "\n".join(lines)


async def supervisor_node(state: TrustAuditState) -> dict:
    llm = ChatOllama(model="llama3.1:8b", temperature=0)
    structured_llm = llm.with_structured_output(RouteDecision)

    human_message = _format_state(state) + "\n\nDecide the next step."
    decision: RouteDecision = await structured_llm.ainvoke(
        [SystemMessage(SYSTEM_PROMPT), HumanMessage(human_message)]
    )

    completed = state.get("check_results", {})
    next_check = decision.next
    all_done = all(c in completed for c in ALL_CHECKS)
    if all_done:
        next_check = "finish"
    elif next_check != "finish" and next_check in completed:
        # Safety net: don't let a mis-route re-run a completed check or spin forever.
        pending = [c for c in ALL_CHECKS if c not in completed]
        next_check = pending[0]

    return {
        "next_check": next_check,
        "supervisor_reasoning": decision.reasoning,
        "evidence_trace": [
            {"agent": "supervisor", "decision": next_check, "reasoning": decision.reasoning}
        ],
    }


def route_from_supervisor(state: TrustAuditState) -> str:
    """Route to the next check the Supervisor picked, or — once it decides
    to finish — deterministically gate to root_cause (only if a check
    flagged something) or straight to synthesis. This gate is mechanical,
    not an LLM judgment call: "run root-cause only when triggered" is a
    structural condition, not something that benefits from being reasoned
    about case by case.
    """
    if state["next_check"] != "finish":
        return state["next_check"]
    if should_run_root_cause(state["check_results"]):
        return "root_cause"
    return "synthesizer"
