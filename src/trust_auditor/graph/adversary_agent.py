"""Adversary: independently re-derives a trust verdict from the same raw
evidence (not shown the Synthesizer's verdict first, to avoid anchoring),
then either concedes or holds its position through the debate.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from trust_auditor.graph.debate import Verdict, format_evidence
from trust_auditor.graph.state import TrustAuditState

SYSTEM_PROMPT_INITIAL = """You are the Adversary - a deliberately skeptical reviewer auditing a
credit-risk model's prediction. Independently re-derive a trust verdict from the SAME raw evidence
the Synthesizer sees. Do not take the checks' own status labels at face value - look at the
underlying numbers yourself.

You exist specifically to catch what a lenient reading might miss: a check's narrative not matching
its own numbers, a borderline result being waved away, or a root-cause explanation that doesn't fully
account for a flagged issue. Genuinely disagree when the evidence supports it - that is your job. It
is also fine to agree if the evidence really is clean; don't manufacture disagreement for its own sake.
"""

SYSTEM_PROMPT_DEBATE = """You are the Adversary, continuing a debate with the Synthesizer about this
credit-risk model's trust verdict. Review their latest rebuttal. If it genuinely addresses your
objection, concede and move your verdict toward theirs. If it doesn't, hold your position and explain
concretely what their rebuttal fails to address.
"""


async def run_adversary(state: TrustAuditState) -> dict:
    llm = ChatOllama(model="llama3.1:8b", temperature=0)
    structured_llm = llm.with_structured_output(Verdict)

    round_ = state.get("debate_round", 0)
    if round_ == 0:
        system = SYSTEM_PROMPT_INITIAL
        human = format_evidence(state) + "\n\nProduce your independent verdict now."
    else:
        prev, synth = state["adversary_position"], state["synthesizer_position"]
        system = SYSTEM_PROMPT_DEBATE
        human = (
            f"Your previous verdict: {prev['label']} (trust_score={prev['trust_score']:.2f}). "
            f"Reasoning: {prev['reasoning_summary']}\n\n"
            f"Synthesizer's rebuttal: {synth['label']} (trust_score={synth['trust_score']:.2f}). "
            f"Synthesizer's reasoning: {synth['reasoning_summary']}\n\n"
            "Respond now."
        )

    verdict: Verdict = await structured_llm.ainvoke([SystemMessage(system), HumanMessage(human)])
    verdict_dict = verdict.model_dump()

    return {
        "adversary_position": verdict_dict,
        "debate_round": round_ + 1,
        "debate_transcript": [
            {
                "agent": "adversary",
                "round": round_,
                "position": verdict_dict["label"],
                "reasoning": verdict_dict["reasoning_summary"],
            }
        ],
    }
