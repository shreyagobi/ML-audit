"""Exercise both MCP servers over real stdio transport (not direct function calls).

Spawns each server as a subprocess, lists its tools, and calls each one
once, to confirm the tool schemas and wiring work end-to-end.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO_ROOT = Path(__file__).resolve().parents[1]


def _print_result(label: str, result) -> None:
    text = "".join(block.text for block in result.content if hasattr(block, "text"))
    print(f"--- {label} ---")
    try:
        print(json.dumps(json.loads(text), indent=2)[:1500])
    except json.JSONDecodeError:
        print(text[:1500])
    print()


async def test_data_access_server() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(REPO_ROOT / "mcp_servers" / "data_access_mcp" / "server.py")],
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("data-access-mcp tools:", [t.name for t in tools.tools])

            result = await session.call_tool("list_features_tool", {})
            _print_result("list_features_tool", result)

            result = await session.call_tool("get_reference_stats_tool", {"feature": "age"})
            _print_result("get_reference_stats_tool(age)", result)

            result = await session.call_tool("get_data_sample_tool", {"n": 2})
            _print_result("get_data_sample_tool(n=2)", result)

            result = await session.call_tool(
                "get_prediction_logs_tool", {"min_confidence": 0.9, "n": 2}
            )
            _print_result("get_prediction_logs_tool(min_confidence=0.9, n=2)", result)


async def test_explainability_server() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(REPO_ROOT / "mcp_servers" / "explainability_mcp" / "server.py")],
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("explainability-mcp tools:", [t.name for t in tools.tools])

            instance = {
                "duration": 24,
                "credit_amount": 2500,
                "installment_commitment": 3,
                "residence_since": 2,
                "age": 35,
                "existing_credits": 1,
                "num_dependents": 1,
                "checking_status": "no checking",
                "credit_history": "existing paid",
                "purpose": "radio/tv",
                "savings_status": "<100",
                "employment": "4<=X<7",
                "other_parties": "none",
                "property_magnitude": "real estate",
                "other_payment_plans": "none",
                "housing": "own",
                "job": "skilled",
                "own_telephone": "yes",
                "foreign_worker": "yes",
            }
            result = await session.call_tool("compute_shap_values_tool", {"instance": instance})
            _print_result("compute_shap_values_tool", result)


async def main() -> None:
    await test_data_access_server()
    await test_explainability_server()


if __name__ == "__main__":
    asyncio.run(main())
