"""Shared bounded tool-calling loop used by the Drift/Fairness/Calibration agents.

Each agent gets exactly one escalation tool (pull more data, or re-slice by
a different attribute) plus a `finalize` tool. The loop is capped so it
always terminates: at most `max_escalations` escalations, then a forced
nudge, then one last strict attempt before falling back to "unknown".
"""

from __future__ import annotations

import json
import re
from typing import Awaitable, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

NUDGE = (
    "You must respond by calling one of your available tools (a function call), "
    "not with plain text. Call the appropriate tool now."
)


def _extract_finalize_from_text(content: str) -> dict | None:
    """Best-effort recovery when the model describes its finalize decision in
    prose or malformed/truncated JSON instead of an actual structured tool
    call. Tries strict JSON first, then a lenient key-value regex (handles
    mid-string truncation). Returns None if nothing usable is found."""
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict) and "status" in parsed:
                return parsed
        except json.JSONDecodeError:
            pass

    status_match = re.search(r'"status"\s*:\s*"(\w+)"', content)
    if not status_match:
        return None
    reasoning_match = re.search(r'"reasoning"\s*:\s*"([^"]*)', content)
    return {
        "status": status_match.group(1),
        "reasoning": reasoning_match.group(1) if reasoning_match else content,
    }


async def _invoke_ensuring_tool_call(
    llm_with_tools, messages: list, max_retries: int = 1, required_tool_name: str | None = None
) -> AIMessage:
    """Invoke the LLM; if it doesn't comply, nudge it once to retry.

    Non-compliance means either no tool call at all, or — when
    `required_tool_name` is set (e.g. forcing `finalize` after the
    escalation budget is spent) — a tool call to the wrong tool, such as
    trying to escalate again after being told not to.
    """

    def _needs_retry(resp: AIMessage) -> bool:
        if not resp.tool_calls:
            return True
        return required_tool_name is not None and resp.tool_calls[0]["name"] != required_tool_name

    response = await llm_with_tools.ainvoke(messages)
    retries = 0
    while _needs_retry(response) and retries < max_retries:
        messages.append(response)
        if not response.tool_calls:
            nudge = NUDGE
        else:
            nudge = f"You must call the '{required_tool_name}' tool now, not '{response.tool_calls[0]['name']}'."
        messages.append(HumanMessage(nudge))
        response = await llm_with_tools.ainvoke(messages)
        retries += 1
    return response


def _fallback_result(response: AIMessage, trace: list[dict], event: str) -> dict:
    recovered = _extract_finalize_from_text(response.content or "")
    if recovered is not None:
        trace.append({"event": f"{event}_recovered_from_text", "args": recovered})
        return recovered
    if response.tool_calls:
        wrong_tool = response.tool_calls[0]["name"]
        trace.append({"event": event, "wrong_tool_call": wrong_tool})
        return {
            "status": "unknown",
            "reasoning": f"Model kept calling '{wrong_tool}' instead of finalizing.",
        }
    trace.append({"event": event, "content": response.content})
    return {"status": "unknown", "reasoning": response.content or "Model did not call a tool."}


async def run_bounded_tool_loop(
    llm_with_tools,
    llm_finalize_only,
    system_prompt: str,
    initial_human_message: str,
    escalation_tool_name: str,
    escalation_handler: Callable[[dict], Awaitable[str]],
    max_escalations: int = 1,
) -> tuple[dict, list[dict]]:
    """Run the loop. Returns (finalize_args, trace) where trace records every step taken.

    `llm_finalize_only` must have ONLY the `finalize` tool bound (not the
    escalation tool). It's used once the escalation budget is spent, so the
    model structurally can't call the escalation tool again — a model that
    insists on re-escalating despite being told not to (observed in
    practice) simply has no such function available anymore, rather than
    us relying on it to comply with a text instruction.
    """
    messages: list = [SystemMessage(system_prompt), HumanMessage(initial_human_message)]
    trace: list[dict] = []
    escalations_used = 0

    while True:
        response = await _invoke_ensuring_tool_call(llm_with_tools, messages)
        messages.append(response)

        if not response.tool_calls:
            return _fallback_result(response, trace, "no_tool_call"), trace

        call = response.tool_calls[0]

        if call["name"] == "finalize":
            trace.append({"event": "finalize", "args": call["args"]})
            return call["args"], trace

        if call["name"] == escalation_tool_name and escalations_used < max_escalations:
            escalations_used += 1
            new_evidence = await escalation_handler(call["args"])
            trace.append({"event": "escalate", "args": call["args"], "result_preview": str(new_evidence)[:400]})
            messages.append(ToolMessage(content=new_evidence, tool_call_id=call["id"]))
            continue

        messages.append(
            ToolMessage(
                content="Escalation budget exhausted. Call finalize now with your best assessment.",
                tool_call_id=call["id"],
            )
        )
        response2 = await _invoke_ensuring_tool_call(llm_finalize_only, messages)
        if response2.tool_calls and response2.tool_calls[0]["name"] == "finalize":
            call2 = response2.tool_calls[0]
            trace.append({"event": "finalize_after_budget", "args": call2["args"]})
            return call2["args"], trace

        return _fallback_result(response2, trace, "forced_fallback"), trace
