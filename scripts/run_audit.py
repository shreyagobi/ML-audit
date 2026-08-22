"""End-to-end CLI run: audit a single test prediction with the LangGraph crew.

Prints the Supervisor's routing decision and each agent's result as they
happen (not just a final summary), so the dynamic routing is visible.
"""

from __future__ import annotations

import asyncio
import json
import sys

from trust_auditor.graph.mcp_clients import open_mcp_sessions
from trust_auditor.graph.runner import build_initial_state, stream_audit_events


def _print_node_update(node_name: str, node_update: dict) -> None:
    print(f"\n--- node: {node_name} ---")
    if node_name == "supervisor":
        print(f"  routed to: {node_update['next_check']}")
        print(f"  reasoning: {node_update['supervisor_reasoning']}")
    elif node_name in ("synthesizer", "adversary"):
        position_key = "synthesizer_position" if node_name == "synthesizer" else "adversary_position"
        position = node_update[position_key]
        print(f"  round: {node_update['debate_transcript'][0]['round']}")
        print(f"  verdict: {position['label']} (trust_score={position['trust_score']:.2f})")
        print(f"  reasoning: {position['reasoning_summary']}")
    elif node_name == "finalize_verdict":
        fv = node_update["final_verdict"]
        print(f"  FINAL VERDICT: {fv['label']} (trust_score={fv['trust_score']:.2f})")
        print(f"  reasoning: {fv['reasoning_summary']}")
    else:
        check_name, result = next(iter(node_update["check_results"].items()))
        print(f"  check: {check_name}")
        print(f"  status: {result['status']}")
        if "escalations" in result:
            print(f"  escalations: {result['escalations']}")
        print(f"  reasoning: {result['reasoning']}")


async def main() -> None:
    test_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    initial_state = build_initial_state(test_index=test_index)
    print("=" * 70)
    print(f"AUDITING test row #{test_index}")
    print(f"  model_output:   {initial_state['model_output']}")
    print(f"  triage_signals: {initial_state['triage_signals']}")
    print("=" * 70)

    final_state = None
    async with open_mcp_sessions() as sessions:
        async for event in stream_audit_events(sessions, initial_state):
            if event["type"] == "node_update":
                _print_node_update(event["node"], event["update"])
            else:
                final_state = event["state"]

    print("\n" + "=" * 70)
    print("DEBATE TRANSCRIPT")
    print("=" * 70)
    for entry in final_state["debate_transcript"]:
        label = "initial" if entry["round"] == 0 else f"round {entry['round']}"
        print(f"  [{label}] {entry['agent']}: {entry['position']} - {entry['reasoning']}")

    print("\n" + "=" * 70)
    print("FINAL VERDICT")
    print("=" * 70)
    print(json.dumps(final_state["final_verdict"], indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
