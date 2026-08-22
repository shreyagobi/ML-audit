"""Streaming client test for the FastAPI /audit SSE endpoint.

Requires the server to already be running:
    uvicorn trust_auditor.api.app:app --port 8000
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

import httpx


async def main() -> None:
    test_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    base_url = "http://127.0.0.1:8000"

    async with httpx.AsyncClient(timeout=None) as client:
        health = await client.get(f"{base_url}/health")
        print("health:", health.json())

        print(f"\nPOST /audit {{test_index: {test_index}}} ...\n")
        t0 = time.time()
        event_type = None
        async with client.stream("POST", f"{base_url}/audit", json={"test_index": test_index}) as response:
            async for line in response.aiter_lines():
                if line.startswith("event:"):
                    event_type = line.removeprefix("event:").strip()
                elif line.startswith("data:"):
                    data = json.loads(line.removeprefix("data:").strip())
                    elapsed = round(time.time() - t0, 1)
                    if event_type == "start":
                        print(f"[{elapsed}s] START")
                    elif event_type == "node_update":
                        node = data["node"]
                        update = data["update"]
                        print(f"[{elapsed}s] NODE: {node}")
                        if node not in ("synthesizer", "adversary", "finalize_verdict") and "check_results" in update:
                            check_name, result = next(iter(update["check_results"].items()))
                            print(f"          {check_name}: {result['status']}")
                    elif event_type == "complete":
                        print(f"[{elapsed}s] COMPLETE")
                        print("          final_verdict:", data["state"]["final_verdict"])

    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
