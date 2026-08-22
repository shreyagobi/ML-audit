"""Synthesizer: produces the trust verdict from all gathered evidence, and
defends or revises it if the Adversary disagrees.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from trust_auditor.graph.debate import Verdict, format_evidence
from trust_auditor.graph.state import TrustAuditState

SYSTEM_PROMPT_INITIAL = """You are the Synthesizer producing a trust verdict for a credit-risk
model's prediction, based on the drift/fairness/calibration (and root-cause, if present) evidence.

trust_score: 0.0 (completely untrustworthy) to 1.0 (fully trustworthy).
label: "trustworthy" if the evidence is clean, "flagged" if there's a real but non-critical
concern, "untrustworthy" if a clear, serious issue was found.
Cite the SPECIFIC evidence (feature names, status values, numbers) that drove your verdict.
"""

SYSTEM_PROMPT_DEBATE = """You are the Synthesizer, continuing a debate with the Adversary reviewer
about this credit-risk model's trust verdict. The Adversary reviewed the same evidence and reached a
different verdict. Engage with their SPECIFIC objection: revise your verdict if their reasoning is
compelling, or hold firm and explain concretely why it doesn't change your assessment. Do not just
repeat your earlier reasoning verbatim.
"""


async def run_synthesizer(state: TrustAuditState) -> dict:
    llm = ChatOllama(model="llama3.1:8b", temperature=0)
    structured_llm = llm.with_structured_output(Verdict)

    round_ = state.get("debate_round", 0)
    if round_ == 0:
        system, human = SYSTEM_PROMPT_INITIAL, format_evidence(state) + "\n\nProduce your verdict now."
    else:
        prev, adv = state["synthesizer_position"], state["adversary_position"]
        system = SYSTEM_PROMPT_DEBATE
        human = (
            f"Your previous verdict: {prev['label']} (trust_score={prev['trust_score']:.2f}). "
            f"Reasoning: {prev['reasoning_summary']}\n\n"
            f"Adversary's verdict: {adv['label']} (trust_score={adv['trust_score']:.2f}). "
            f"Adversary's reasoning: {adv['reasoning_summary']}\n\n"
            "Respond now."
        )

    verdict: Verdict = await structured_llm.ainvoke([SystemMessage(system), HumanMessage(human)])
    verdict_dict = verdict.model_dump()

    return {
        "synthesizer_position": verdict_dict,
        "debate_transcript": [
            {
                "agent": "synthesizer",
                "round": round_,
                "position": verdict_dict["label"],
                "reasoning": verdict_dict["reasoning_summary"],
            }
        ],
    }
