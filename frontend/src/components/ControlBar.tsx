interface ControlBarProps {
  testIndex: number;
  onTestIndexChange: (value: number) => void;
  onRun: () => void;
  isRunning: boolean;
  elapsedSeconds: number;
}

export default function ControlBar({ testIndex, onTestIndexChange, onRun, isRunning, elapsedSeconds }: ControlBarProps) {
  return (
    <div className="flex flex-wrap items-center gap-3 rounded-lg border border-neutral-800 bg-neutral-950/60 p-3">
      <label className="flex items-center gap-2 text-sm text-neutral-300">
        Test row #
        <input
          type="number"
          min={0}
          max={199}
          value={testIndex}
          disabled={isRunning}
          onChange={(e) => onTestIndexChange(Number(e.target.value))}
          className="w-20 rounded border border-neutral-700 bg-neutral-900 px-2 py-1 text-sm font-mono disabled:opacity-50"
        />
      </label>

      <button
        onClick={onRun}
        disabled={isRunning}
        className="rounded bg-sky-600 hover:bg-sky-500 disabled:bg-neutral-700 disabled:cursor-not-allowed px-4 py-1.5 text-sm font-medium transition-colors"
      >
        {isRunning ? `Running… ${elapsedSeconds}s` : "Run Audit"}
      </button>

      {isRunning && (
        <span className="text-xs text-neutral-500">
          Local 8B model, ~15 sequential LLM calls — a full run typically takes 3-5 minutes.
        </span>
      )}

      <div className="ml-auto flex items-center gap-2" title="Available once Phase 7's rule-based baseline auditor is built">
        <label className="flex items-center gap-1.5 text-xs text-neutral-500 cursor-not-allowed select-none">
          <input type="checkbox" disabled className="accent-neutral-600" />
          Compare vs. rule-based baseline
        </label>
        <span className="text-[10px] font-mono px-1.5 py-0.5 rounded border border-neutral-700 text-neutral-500">
          Phase 7
        </span>
      </div>
    </div>
  );
}
