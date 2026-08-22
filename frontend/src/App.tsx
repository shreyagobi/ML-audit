import { useEffect, useRef, useState } from "react";
import { streamAudit } from "./api/stream";
import type { AuditState, CheckResult, DebateEntry, NodeName, Verdict } from "./types";
import GraphView from "./components/GraphView";
import EvidencePanel from "./components/EvidencePanel";
import VerdictCard from "./components/VerdictCard";
import ControlBar from "./components/ControlBar";

function nextGuess(node: NodeName, update: any): NodeName[] {
  switch (node) {
    case "supervisor": {
      const next = update.next_check as string;
      if (next === "drift" || next === "fairness" || next === "calibration") return [next];
      return ["root_cause", "synthesizer"]; // "finish" -> gate resolves to one of these
    }
    case "drift":
    case "fairness":
    case "calibration":
      return ["supervisor"];
    case "root_cause":
      return ["synthesizer"];
    case "synthesizer":
      return ["adversary"];
    case "adversary":
      return ["synthesizer", "finalize_verdict"];
    default:
      return [];
  }
}

export default function App() {
  const [testIndex, setTestIndex] = useState(0);
  const [isRunning, setIsRunning] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const [startInfo, setStartInfo] = useState<Pick<AuditState, "prediction_input" | "model_output" | "triage_signals"> | null>(
    null
  );
  const [checkResults, setCheckResults] = useState<AuditState["check_results"]>({});
  const [debateTranscript, setDebateTranscript] = useState<DebateEntry[]>([]);
  const [finalVerdict, setFinalVerdict] = useState<Verdict | null>(null);

  const [completed, setCompleted] = useState<Set<NodeName>>(new Set());
  const [active, setActive] = useState<NodeName[]>([]);
  const [statuses, setStatuses] = useState<Partial<Record<NodeName, string>>>({});
  const [debateRound, setDebateRound] = useState(0);
  const [rootCauseRan, setRootCauseRan] = useState(false);

  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    if (isRunning) {
      const startedAt = Date.now();
      timerRef.current = window.setInterval(() => {
        setElapsedSeconds(Math.floor((Date.now() - startedAt) / 1000));
      }, 1000);
    } else if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
    };
  }, [isRunning]);

  async function runAudit() {
    setIsRunning(true);
    setError(null);
    setElapsedSeconds(0);
    setStartInfo(null);
    setCheckResults({});
    setDebateTranscript([]);
    setFinalVerdict(null);
    setCompleted(new Set());
    setActive(["supervisor"]);
    setStatuses({});
    setDebateRound(0);
    setRootCauseRan(false);

    try {
      for await (const event of streamAudit({ test_index: testIndex })) {
        if (event.event === "start") {
          setStartInfo(event.data);
          setActive(["supervisor"]);
        } else if (event.event === "node_update") {
          const node = event.data.node as NodeName;
          const update = event.data.update;

          setCompleted((prev) => new Set(prev).add(node));
          setActive(nextGuess(node, update));

          if (["drift", "fairness", "calibration", "root_cause"].includes(node)) {
            const [checkName, result] = Object.entries(update.check_results)[0] as [string, CheckResult];
            setCheckResults((prev) => ({ ...prev, [checkName]: result }));
            setStatuses((prev) => ({ ...prev, [node]: result.status }));
            if (node === "root_cause") setRootCauseRan(true);
          } else if (node === "synthesizer" || node === "adversary") {
            const entry: DebateEntry = update.debate_transcript[0];
            setDebateTranscript((prev) => [...prev, entry]);
            setStatuses((prev) => ({ ...prev, [node]: entry.position }));
            if (typeof update.debate_round === "number") setDebateRound(update.debate_round);
          } else if (node === "finalize_verdict") {
            setFinalVerdict(update.final_verdict);
            setStatuses((prev) => ({ ...prev, finalize_verdict: update.final_verdict.label }));
          }
        } else if (event.event === "complete") {
          const state: AuditState = event.data.state;
          setFinalVerdict(state.final_verdict as Verdict);
          setDebateTranscript(state.debate_transcript);
          setCheckResults(state.check_results);
          setActive([]);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsRunning(false);
    }
  }

  return (
    <div className="max-w-6xl mx-auto px-4 py-6 flex flex-col gap-4">
      <header>
        <h1 className="text-xl font-semibold text-neutral-100">TrustCrew — Agentic ML Trust Auditor</h1>
        <p className="text-sm text-neutral-500">Live view of the LangGraph audit crew as it inspects one credit-risk prediction.</p>
      </header>

      <ControlBar
        testIndex={testIndex}
        onTestIndexChange={setTestIndex}
        onRun={runAudit}
        isRunning={isRunning}
        elapsedSeconds={elapsedSeconds}
      />

      {error && (
        <div className="rounded-lg border border-red-800 bg-red-950/40 p-3 text-sm text-red-300">Error: {error}</div>
      )}

      {startInfo && (
        <div className="flex flex-wrap gap-4 rounded-lg border border-neutral-800 bg-neutral-950/60 p-3 text-xs font-mono text-neutral-400">
          <span>
            predicted_label=<span className="text-neutral-200">{startInfo.model_output.label}</span>
          </span>
          <span>
            confidence=<span className="text-neutral-200">{startInfo.model_output.confidence.toFixed(3)}</span>
          </span>
          <span>
            triage=<span className="text-neutral-200">{JSON.stringify(startInfo.triage_signals)}</span>
          </span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-[1.1fr_0.9fr] gap-4">
        <GraphView completed={completed} active={active} statuses={statuses} debateRound={debateRound} rootCauseRan={rootCauseRan} />
        <VerdictCard finalVerdict={finalVerdict} debateTranscript={debateTranscript} />
      </div>

      <EvidencePanel checkResults={checkResults} />
    </div>
  );
}
