"""Shared pieces for the Synthesizer/Adversary debate loop."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from trust_auditor.graph.state import TrustAuditState

MAX_DEBATE_ROUNDS = 3  # rounds of actual back-and-forth beyond the initial independent pass


class Verdict(BaseModel):
    trust_score: float = Field(description="0.0 (completely untrustworthy) to 1.0 (fully trustworthy)")
    label: Literal["trustworthy", "flagged", "untrustworthy"]
    reasoning_summary: str = Field(
        description="2-3 sentences citing the specific evidence (feature names, status values) that drove this verdict"
    )


def format_evidence(state: TrustAuditState) -> str:
    mo = state["model_output"]
    lines = [
        f"Model output: predicted_label={mo['label']}, confidence={mo['confidence']:.3f}",
        f"Triage signals: {state['triage_signals']}",
        "\nCheck results:",
    ]
    for name in ("drift", "fairness", "calibration"):
        r = state["check_results"].get(name)
        if r:
            lines.append(f"  - {name}: status={r['status']} | {r.get('reasoning', '')}")
    rc = state["check_results"].get("root_cause")
    if rc:
        lines.append(
            f"  - root_cause: status={rc['status']} | {rc.get('reasoning', '')} "
            f"| implicated features: {rc.get('implicated_features')}"
        )
    return "\n".join(lines)


def verdicts_agree(synthesizer: dict, adversary: dict) -> bool:
    return synthesizer["label"] == adversary["label"]


def route_from_adversary(state: TrustAuditState) -> str:
    if verdicts_agree(state["synthesizer_position"], state["adversary_position"]):
        return "finalize"
    if state["debate_round"] > MAX_DEBATE_ROUNDS:
        return "finalize"
    return "debate"


async def finalize_verdict_node(state: TrustAuditState) -> dict:
    synth = state["synthesizer_position"]
    adv = state["adversary_position"]
    agreed = verdicts_agree(synth, adv)

    if agreed:
        summary = synth["reasoning_summary"]
    else:
        summary = (
            f"{synth['reasoning_summary']} (Note: after {state['debate_round']} debate round(s), "
            f"the Adversary still held a different view — '{adv['label']}': {adv['reasoning_summary']})"
        )

    final_verdict = {
        "trust_score": synth["trust_score"],
        "label": synth["label"],
        "reasoning_summary": summary,
    }
    return {
        "final_verdict": final_verdict,
        "evidence_trace": [
            {
                "agent": "finalize",
                "agreed": agreed,
                "debate_rounds": state["debate_round"],
                "final_verdict": final_verdict,
            }
        ],
    }
