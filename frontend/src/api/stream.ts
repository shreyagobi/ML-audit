import type { SSEEvent } from "../types";

export const API_BASE = "http://127.0.0.1:8000";

/**
 * POST /audit returns Server-Sent Events, but the browser's native
 * EventSource only supports GET requests, so we parse the SSE wire format
 * ourselves from a streaming fetch() body instead.
 */
export async function* streamAudit(body: {
  test_index?: number;
  prediction_input?: Record<string, unknown>;
}): AsyncGenerator<SSEEvent> {
  const response = await fetch(`${API_BASE}/audit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  if (!response.ok || !response.body) {
    const text = await response.text().catch(() => "");
    throw new Error(`Audit request failed (${response.status}): ${text}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const rawEvent = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const parsed = parseEvent(rawEvent);
      if (parsed) yield parsed;
    }
  }
}

function parseEvent(raw: string): SSEEvent | null {
  let eventType = "message";
  const dataLines: string[] = [];
  for (const line of raw.split("\n")) {
    if (line.startsWith("event:")) {
      eventType = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).trim());
    }
  }
  if (dataLines.length === 0) return null;
  try {
    const data = JSON.parse(dataLines.join("\n"));
    return { event: eventType as SSEEvent["event"], data };
  } catch {
    return null;
  }
}
