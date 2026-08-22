"""LangGraph state schema for the audit crew (brief Section 3.4)."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict


class ModelOutput(TypedDict):
    label: int
    confidence: float


class TriageSignals(TypedDict, total=False):
    confidence_bucket: Literal["low", "medium", "high"]
    amount_zscore: float
    duration_zscore: float


class CheckResult(TypedDict, total=False):
    status: str
    evidence: dict
    reasoning: str
    escalations: int


class DebateEntry(TypedDict):
    agent: str
    round: int
    position: str
    reasoning: str


class FinalVerdict(TypedDict, total=False):
    trust_score: float
    label: str
    reasoning_summary: str


class Verdict(TypedDict):
    trust_score: float
    label: Literal["trustworthy", "flagged", "untrustworthy"]
    reasoning_summary: str


def merge_check_results(current: dict | None, update: dict | None) -> dict:
    """Shallow-merge check_results so one agent's write doesn't clobber another's.

    Without this, LangGraph's default reducer (overwrite) would replace the
    whole `check_results` dict on every node's return, wiping out drift's
    result the moment fairness's node writes its own key.
    """
    merged = dict(current or {})
    merged.update(update or {})
    return merged


class TrustAuditState(TypedDict):
    prediction_input: dict
    model_output: ModelOutput
    triage_signals: TriageSignals
    check_results: Annotated[dict, merge_check_results]
    debate_transcript: Annotated[list[DebateEntry], operator.add]
    final_verdict: FinalVerdict
    evidence_trace: Annotated[list[dict], operator.add]
    next_check: str
    supervisor_reasoning: str
    synthesizer_position: Verdict
    adversary_position: Verdict
    debate_round: int
