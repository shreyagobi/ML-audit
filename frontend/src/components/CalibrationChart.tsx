import { CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from "recharts";
import type { CalibrationEvidence } from "../types";

export default function CalibrationChart({ evidence }: { evidence: CalibrationEvidence }) {
  const points = evidence.bins
    .filter((b) => b.count > 0 && b.avg_confidence !== null && b.accuracy !== null)
    .map((b) => ({
      confidence: b.avg_confidence as number,
      accuracy: b.accuracy as number,
      count: b.count,
    }));

  const identity = [
    { confidence: 0, accuracy: 0 },
    { confidence: 1, accuracy: 1 },
  ];

  return (
    <div>
      <ResponsiveContainer width="100%" height={220}>
        <ComposedChart margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#262b31" />
          <XAxis
            dataKey="confidence"
            type="number"
            domain={[0, 1]}
            tick={{ fill: "#9ca3af", fontSize: 10 }}
            label={{ value: "confidence", position: "insideBottom", offset: -4, fill: "#9ca3af", fontSize: 10 }}
          />
          <YAxis
            dataKey="accuracy"
            type="number"
            domain={[0, 1]}
            tick={{ fill: "#9ca3af", fontSize: 10 }}
            label={{ value: "accuracy", angle: -90, fill: "#9ca3af", fontSize: 10 }}
          />
          <Tooltip
            contentStyle={{ background: "#111418", border: "1px solid #2a2e33", fontSize: 12 }}
            formatter={(value) => Number(value).toFixed(3)}
          />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <Line
            data={identity}
            dataKey="accuracy"
            stroke="#4b5563"
            strokeDasharray="4 3"
            dot={false}
            name="perfect calibration"
            isAnimationActive={false}
          />
          <Scatter data={points} dataKey="accuracy" fill="#38bdf8" name="observed (per bin)" />
          <Line data={points} dataKey="accuracy" stroke="#38bdf8" dot={false} isAnimationActive={false} legendType="none" />
        </ComposedChart>
      </ResponsiveContainer>
      <p className="text-[10px] text-neutral-500 mt-1">
        ECE: {evidence.ece.toFixed(3)} · MCE: {evidence.mce.toFixed(3)} · Brier: {evidence.brier_score.toFixed(3)}
      </p>
    </div>
  );
}
