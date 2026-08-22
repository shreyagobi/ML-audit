"""Persistent MCP client sessions shared across one audit graph run.

Both servers are spawned once as subprocesses and kept alive for the
duration of a run (rather than per tool call), matching how a real agent
host would hold MCP connections open.
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ACCESS_SERVER = REPO_ROOT / "mcp_servers" / "data_access_mcp" / "server.py"
EXPLAINABILITY_SERVER = REPO_ROOT / "mcp_servers" / "explainability_mcp" / "server.py"


def _parse_tool_result_values(result) -> list:
    """Parse every content block's text as JSON.

    FastMCP emits one TextContent block per top-level list item for tools
    that return a list, but a single block for tools that return a dict —
    and `structuredContent` isn't populated consistently across both cases.
    Concatenating and streaming multiple JSON values out of the text
    handles both shapes uniformly; callers unwrap based on which tool they
    called (single dict -> `values[0]`, list -> `values` as-is).
    """
    text = "".join(block.text for block in result.content if hasattr(block, "text"))
    decoder = json.JSONDecoder()
    values = []
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        obj, end = decoder.raw_decode(text, i)
        values.append(obj)
        i = end
    return values


class MCPSessions:
    def __init__(self, data_access: ClientSession, explainability: ClientSession):
        self.data_access = data_access
        self.explainability = explainability

    async def call_data_access(self, tool: str, args: dict) -> list:
        result = await self.data_access.call_tool(tool, args)
        return _parse_tool_result_values(result)

    async def call_explainability(self, tool: str, args: dict) -> list:
        result = await self.explainability.call_tool(tool, args)
        return _parse_tool_result_values(result)


@asynccontextmanager
async def open_mcp_sessions():
    data_params = StdioServerParameters(command=sys.executable, args=[str(DATA_ACCESS_SERVER)])
    explain_params = StdioServerParameters(command=sys.executable, args=[str(EXPLAINABILITY_SERVER)])

    async with stdio_client(data_params) as (d_read, d_write):
        async with ClientSession(d_read, d_write) as data_session:
            await data_session.initialize()
            async with stdio_client(explain_params) as (e_read, e_write):
                async with ClientSession(e_read, e_write) as explain_session:
                    await explain_session.initialize()
                    yield MCPSessions(data_access=data_session, explainability=explain_session)
