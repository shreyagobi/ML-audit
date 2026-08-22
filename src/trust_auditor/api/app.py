"""FastAPI backend: runs the audit graph and streams state transitions over
Server-Sent Events, one event per node activation.

Run locally:
    uvicorn trust_auditor.api.app:app --reload
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from trust_auditor.api.schemas import AuditRequest
from trust_auditor.graph.mcp_clients import open_mcp_sessions
from trust_auditor.graph.runner import build_initial_state, stream_audit_events


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with open_mcp_sessions() as sessions:
        app.state.mcp_sessions = sessions
        yield


app = FastAPI(title="TrustCrew Audit API", lifespan=lifespan)

# Vite's dev server runs on a different origin than the API during
# development; the browser's fetch-based SSE client needs this to read the
# streaming response at all.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


def _sse_event(event_type: str, data: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, default=str)}\n\n"


@app.post("/audit")
async def audit(request: AuditRequest) -> StreamingResponse:
    try:
        initial_state = build_initial_state(
            prediction_input=request.prediction_input, test_index=request.test_index
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    async def event_stream() -> AsyncIterator[str]:
        yield _sse_event(
            "start",
            {
                "prediction_input": initial_state["prediction_input"],
                "model_output": initial_state["model_output"],
                "triage_signals": initial_state["triage_signals"],
            },
        )
        async for event in stream_audit_events(app.state.mcp_sessions, initial_state):
            if event["type"] == "node_update":
                yield _sse_event("node_update", {"node": event["node"], "update": event["update"]})
            else:
                yield _sse_event("complete", {"state": event["state"]})

    return StreamingResponse(event_stream(), media_type="text/event-stream")
