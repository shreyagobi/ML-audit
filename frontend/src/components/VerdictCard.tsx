import type { DebateEntry, Verdict } from "../types";

function labelColor(label: string): string {
  if (label === "trustworthy") return "text-teal-400 border-teal-700";
  if (label === "untrustworthy") return "text-red-400 border-red-700";
  return "text-amber-400 border-amber-700";
}

function barColor(label: string): string {
  if (label === "trustworthy") return "bg-teal-500";
  if (label === "untrustworthy") return "bg-red-500";
  return "bg-amber-500";
}

export default function VerdictCard({
  finalVerdict,
  debateTranscript,
}: {
  finalVerdict: Verdict | null;
  debateTranscript: DebateEntry[];
}) {
  return (
    <div className="flex flex-col gap-3">
      <div className="rounded-lg border border-neutral-800 bg-neutral-950/60 p-4">
        <h3 className="text-sm font-medium text-neutral-200 mb-2">Trust Verdict</h3>
        {!finalVerdict ? (
          <p className="text-sm text-neutral-500">Waiting for the Synthesizer and Adversary to reach a conclusion&hellip;</p>
        ) : (
          <>
            <div className="flex items-baseline gap-3">
              <span className={`text-lg font-mono font-semibold px-2 py-0.5 rounded border ${labelColor(finalVerdict.label)}`}>
                {finalVerdict.label}
              </span>
              <span className="text-sm font-mono text-neutral-400">trust_score = {finalVerdict.trust_score.toFixed(2)}</span>
            </div>
            <div className="w-full h-2 rounded bg-neutral-800 mt-2 overflow-hidden">
              <div
                className={`h-full ${barColor(finalVerdict.label)}`}
                style={{ width: `${Math.round(finalVerdict.trust_score * 100)}%` }}
              />
            </div>
            <p className="text-sm text-neutral-300 mt-3 leading-relaxed">{finalVerdict.reasoning_summary}</p>
          </>
        )}
      </div>

      {debateTranscript.length > 0 && (
        <div className="rounded-lg border border-neutral-800 bg-neutral-950/60 p-4">
          <h3 className="text-sm font-medium text-neutral-200 mb-2">Debate Transcript</h3>
          <div className="flex flex-col gap-2 max-h-80 overflow-y-auto pr-1">
            {debateTranscript.map((entry, i) => (
              <div
                key={i}
                className={`rounded-md border px-3 py-2 text-xs ${
                  entry.agent === "synthesizer"
                    ? "border-sky-800 bg-sky-950/30 mr-8"
                    : "border-pink-800 bg-pink-950/30 ml-8"
                }`}
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="font-mono uppercase tracking-wide text-neutral-400">
                    {entry.agent} · {entry.round === 0 ? "initial" : `round ${entry.round}`}
                  </span>
                  <span className="font-mono text-neutral-300">{entry.position}</span>
                </div>
                <p className="text-neutral-300">{entry.reasoning}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
