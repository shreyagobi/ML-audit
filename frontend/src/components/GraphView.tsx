import type { NodeName } from "../types";

interface GraphViewProps {
  completed: Set<NodeName>;
  active: NodeName[];
  statuses: Partial<Record<NodeName, string>>;
  debateRound: number;
  rootCauseRan: boolean;
}

interface Box {
  id: NodeName;
  label: string;
  sub?: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

const BOXES: Box[] = [
  { id: "supervisor", label: "Supervisor", x: 340, y: 20, w: 220, h: 58 },
  { id: "drift", label: "Drift Agent", x: 30, y: 140, w: 210, h: 58 },
  { id: "fairness", label: "Fairness Agent", x: 345, y: 140, w: 210, h: 58 },
  { id: "calibration", label: "Calibration Agent", x: 660, y: 140, w: 210, h: 58 },
  { id: "root_cause", label: "Root-Cause Agent", sub: "conditional", x: 345, y: 250, w: 210, h: 58 },
  { id: "synthesizer", label: "Synthesizer", x: 175, y: 360, w: 210, h: 58 },
  { id: "adversary", label: "Adversary", x: 515, y: 360, w: 210, h: 58 },
  { id: "finalize_verdict", label: "Final Verdict", x: 345, y: 460, w: 210, h: 58 },
];

function statusColor(status: string | undefined): string {
  if (!status) return "#3a3f47";
  if (["ok", "trustworthy"].includes(status)) return "#2dd4bf";
  if (["untrustworthy", "unfair", "miscalibrated"].includes(status)) return "#f87171";
  if (status === "unknown") return "#9ca3af";
  return "#fbbf24"; // borderline, drift, flagged, real_shift, data_glitch, inconclusive
}

function center(box: Box): [number, number] {
  return [box.x + box.w / 2, box.y + box.h / 2];
}

export default function GraphView({ completed, active, statuses, debateRound, rootCauseRan }: GraphViewProps) {
  const box = (id: NodeName) => BOXES.find((b) => b.id === id)!;

  const edges: [NodeName, NodeName, boolean][] = [
    ["supervisor", "drift", false],
    ["supervisor", "fairness", false],
    ["supervisor", "calibration", false],
    ["supervisor", "root_cause", true],
    ["root_cause", "synthesizer", false],
    ["synthesizer", "adversary", false],
    ["adversary", "finalize_verdict", false],
  ];

  return (
    <div className="rounded-lg border border-neutral-800 bg-neutral-950/60 p-3">
      <svg viewBox="0 0 900 540" className="w-full h-auto">
        <defs>
          <marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
            <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563" />
          </marker>
        </defs>

        {edges.map(([from, to, dashed], i) => {
          const [x1, y1] = center(box(from));
          const [x2, y2] = center(box(to));
          const isDashed = dashed && !rootCauseRan;
          return (
            <line
              key={i}
              x1={x1}
              y1={y1}
              x2={x2}
              y2={y2}
              stroke="#4b5563"
              strokeWidth={1.5}
              strokeDasharray={isDashed ? "4 4" : undefined}
              markerEnd="url(#arrow)"
            />
          );
        })}

        {/* debate loop back-and-forth indicator */}
        <path
          d={`M ${box("synthesizer").x + box("synthesizer").w},${box("synthesizer").y + 20}
              L ${box("adversary").x},${box("adversary").y + 20}`}
          stroke={debateRound > 0 ? "#f472b6" : "#374151"}
          strokeWidth={debateRound > 0 ? 2.5 : 1}
          markerEnd="url(#arrow)"
        />
        <path
          d={`M ${box("adversary").x},${box("adversary").y + 38}
              L ${box("synthesizer").x + box("synthesizer").w},${box("synthesizer").y + 38}`}
          stroke={debateRound > 0 ? "#f472b6" : "#374151"}
          strokeWidth={debateRound > 0 ? 2.5 : 1}
          markerEnd="url(#arrow)"
        />
        {debateRound > 0 && (
          <text x={450} y={355} textAnchor="middle" fontSize="11" fill="#f472b6" fontFamily="ui-monospace, monospace">
            debate round {debateRound}
          </text>
        )}

        {BOXES.map((b) => {
          const isActive = active.includes(b.id);
          const isDone = completed.has(b.id);
          const isDashedBox = b.id === "root_cause" && !rootCauseRan && !isActive;
          const color = isDone ? statusColor(statuses[b.id]) : isActive ? "#38bdf8" : "#3a3f47";

          return (
            <g key={b.id}>
              <rect
                x={b.x}
                y={b.y}
                width={b.w}
                height={b.h}
                rx={8}
                fill="#111418"
                stroke={color}
                strokeWidth={isActive ? 2.5 : 1.5}
                strokeDasharray={isDashedBox ? "5 4" : undefined}
                className={isActive ? "animate-pulse" : ""}
              />
              <text
                x={b.x + b.w / 2}
                y={b.y + b.h / 2 - (b.sub ? 6 : 0)}
                textAnchor="middle"
                fontSize="13"
                fill="#e6e8eb"
                fontFamily="ui-sans-serif, sans-serif"
              >
                {b.label}
              </text>
              {b.sub && !isDone && (
                <text
                  x={b.x + b.w / 2}
                  y={b.y + b.h / 2 + 12}
                  textAnchor="middle"
                  fontSize="9"
                  fill="#8b8f97"
                  fontFamily="ui-monospace, monospace"
                >
                  {b.sub}
                </text>
              )}
              {isDone && statuses[b.id] && (
                <text
                  x={b.x + b.w / 2}
                  y={b.y + b.h / 2 + 14}
                  textAnchor="middle"
                  fontSize="10"
                  fill={color}
                  fontFamily="ui-monospace, monospace"
                >
                  {statuses[b.id]}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
