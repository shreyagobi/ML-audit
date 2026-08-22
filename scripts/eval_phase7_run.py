"""Phase 7 eval, step 1: run the full agent crew on specific held-out test
rows and save each verdict incrementally (resumable — safe to interrupt and
re-run; already-done indices are skipped).

Usage:
    python scripts/eval_phase7_run.py 0 1 2 3 4        # specific row indices
    python scripts/eval_phase7_run.py --n 10           # first N rows (0..9)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from trust_auditor.graph.mcp_clients import open_mcp_sessions
from trust_auditor.graph.runner import build_initial_state, stream_audit_events

RESULTS_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "phase7_agent_results.json"


def _load_results() -> list[dict]:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return []


def _save_results(results: list[dict]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))


async def run_one(sessions, test_index: int) -> dict:
    initial_state = build_initial_state(test_index=test_index)
    final_state = None
    async for event in stream_audit_events(sessions, initial_state):
        if event["type"] == "complete":
            final_state = event["state"]
    return {
        "test_index": test_index,
        "model_output": initial_state["model_output"],
        "check_results": {k: v["status"] for k, v in final_state["check_results"].items()},
        "debate_rounds": final_state.get("debate_round", 0),
        "final_verdict": final_state["final_verdict"],
    }


async def main(indices: list[int]) -> None:
    results = _load_results()
    done = {r["test_index"] for r in results}
    todo = [i for i in indices if i not in done]

    print(f"{len(done & set(indices))} of {len(indices)} requested rows already done. Running {len(todo)} more.\n")

    async with open_mcp_sessions() as sessions:
        for idx in todo:
            t0 = time.time()
            print(f"[row {idx}] running full agent crew...", flush=True)
            result = await run_one(sessions, idx)
            elapsed = round(time.time() - t0, 1)
            print(
                f"[row {idx}] done in {elapsed}s -> "
                f"verdict={result['final_verdict']['label']} "
                f"(trust_score={result['final_verdict']['trust_score']:.2f}, "
                f"debate_rounds={result['debate_rounds']})",
                flush=True,
            )
            results.append(result)
            _save_results(results)

    print(f"\nSaved {len(results)} total results to {RESULTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("indices", nargs="*", type=int, help="specific test row indices")
    parser.add_argument("--n", type=int, default=None, help="run the first N rows (0..N-1) instead")
    args = parser.parse_args()

    if args.n is not None:
        row_indices = list(range(args.n))
    elif args.indices:
        row_indices = args.indices
    else:
        row_indices = list(range(10))

    asyncio.run(main(row_indices))
