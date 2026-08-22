"""Shared graph-orchestration logic used by both the CLI script and the
FastAPI SSE endpoint: building initial state and streaming node-by-node
updates with the same accumulation semantics the graph itself uses.
"""

from __future__ import annotations

from typing import AsyncIterator

import pandas as pd

from trust_auditor.data import train_test_split_data
from trust_auditor.data_access import get_reference_stats
from trust_auditor.graph.build import build_graph
from trust_auditor.graph.mcp_clients import MCPSessions
from trust_auditor.graph.state import merge_check_results
from trust_auditor.model import FEATURE_COLUMNS, load_model


def _confidence_bucket(confidence: float) -> str:
    if confidence < 0.6:
        return "low"
    if confidence < 0.85:
        return "medium"
    return "high"


def _zscore(value: float, stats: dict) -> float:
    return (value - stats["mean"]) / stats["std"] if stats["std"] > 0 else 0.0


def build_initial_state(prediction_input: dict | None = None, test_index: int | None = None) -> dict:
    """Build the graph's initial state either from a raw feature dict or a
    held-out test-set row (for demo convenience). Exactly one should be given;
    if neither is, defaults to test row 0."""
    if prediction_input is None:
        _, test_df = train_test_split_data()
        prediction_input = test_df.iloc[test_index or 0][FEATURE_COLUMNS].to_dict()

    missing = [c for c in FEATURE_COLUMNS if c not in prediction_input]
    if missing:
        raise ValueError(f"prediction_input is missing required features: {missing}")

    pipeline = load_model()
    row_df = pd.DataFrame([prediction_input])[FEATURE_COLUMNS]
    proba_bad = float(pipeline.predict_proba(row_df)[0, 1])
    predicted_label = int(proba_bad >= 0.5)
    confidence = proba_bad if predicted_label == 1 else 1 - proba_bad

    amount_stats = get_reference_stats("credit_amount")["credit_amount"]
    duration_stats = get_reference_stats("duration")["duration"]

    triage_signals = {
        "confidence_bucket": _confidence_bucket(confidence),
        "amount_zscore": round(_zscore(prediction_input["credit_amount"], amount_stats), 2),
        "duration_zscore": round(_zscore(prediction_input["duration"], duration_stats), 2),
    }

    return {
        "prediction_input": prediction_input,
        "model_output": {"label": predicted_label, "confidence": confidence},
        "triage_signals": triage_signals,
        "check_results": {},
        "debate_transcript": [],
        "final_verdict": {},
        "evidence_trace": [],
        "next_check": "",
        "supervisor_reasoning": "",
        "synthesizer_position": {},
        "adversary_position": {},
        "debate_round": 0,
    }


async def stream_audit_events(sessions: MCPSessions, initial_state: dict) -> AsyncIterator[dict]:
    """Run the graph, yielding one {"type": "node_update", "node":, "update":}
    event per node activation, then a final {"type": "complete", "state":}
    event carrying the fully accumulated final state.

    Accumulation applies the same reducer semantics as the graph's own state
    schema (merge_check_results for check_results, list-append for
    debate_transcript/evidence_trace) so the final event doesn't require a
    second graph run to reconstruct.
    """
    graph = build_graph(sessions)
    accumulated = dict(initial_state)

    async for update in graph.astream(initial_state, stream_mode="updates"):
        for node_name, node_update in update.items():
            yield {"type": "node_update", "node": node_name, "update": node_update}

            for key, value in node_update.items():
                if key == "check_results":
                    accumulated["check_results"] = merge_check_results(accumulated.get("check_results"), value)
                elif key in ("debate_transcript", "evidence_trace"):
                    accumulated[key] = accumulated.get(key, []) + value
                else:
                    accumulated[key] = value

    yield {"type": "complete", "state": accumulated}
