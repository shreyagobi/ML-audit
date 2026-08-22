"""Assembles the full audit graph:

Supervisor conditionally routes to Drift / Fairness / Calibration and back,
until it decides to finish. At that point a deterministic gate sends the
run to the Root-Cause agent (only if something was flagged) or straight to
synthesis. Synthesizer and Adversary then run, and if they disagree, loop
against each other (a real debate, tracked in `debate_transcript`) for up
to `MAX_DEBATE_ROUNDS` before a final verdict is written.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from trust_auditor.graph.adversary_agent import run_adversary
from trust_auditor.graph.calibration_agent import run_calibration_agent
from trust_auditor.graph.debate import finalize_verdict_node, route_from_adversary
from trust_auditor.graph.drift_agent import run_drift_agent
from trust_auditor.graph.fairness_agent import run_fairness_agent
from trust_auditor.graph.mcp_clients import MCPSessions
from trust_auditor.graph.root_cause_agent import run_root_cause_agent
from trust_auditor.graph.state import TrustAuditState
from trust_auditor.graph.supervisor import route_from_supervisor, supervisor_node
from trust_auditor.graph.synthesizer_agent import run_synthesizer


def build_graph(sessions: MCPSessions):
    graph = StateGraph(TrustAuditState)

    async def drift_node(state: TrustAuditState) -> dict:
        return await run_drift_agent(sessions)

    async def fairness_node(state: TrustAuditState) -> dict:
        return await run_fairness_agent(sessions)

    async def calibration_node(state: TrustAuditState) -> dict:
        return await run_calibration_agent(sessions)

    async def root_cause_node(state: TrustAuditState) -> dict:
        return await run_root_cause_agent(sessions, state)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("drift", drift_node)
    graph.add_node("fairness", fairness_node)
    graph.add_node("calibration", calibration_node)
    graph.add_node("root_cause", root_cause_node)
    graph.add_node("synthesizer", run_synthesizer)
    graph.add_node("adversary", run_adversary)
    graph.add_node("finalize_verdict", finalize_verdict_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "drift": "drift",
            "fairness": "fairness",
            "calibration": "calibration",
            "root_cause": "root_cause",
            "synthesizer": "synthesizer",
        },
    )
    graph.add_edge("drift", "supervisor")
    graph.add_edge("fairness", "supervisor")
    graph.add_edge("calibration", "supervisor")
    graph.add_edge("root_cause", "synthesizer")

    graph.add_edge("synthesizer", "adversary")
    graph.add_conditional_edges(
        "adversary",
        route_from_adversary,
        {"debate": "synthesizer", "finalize": "finalize_verdict"},
    )
    graph.add_edge("finalize_verdict", END)

    return graph.compile()
