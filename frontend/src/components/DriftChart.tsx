import { Bar, BarChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis, Cell } from "recharts";
import type { DriftEvidence } from "../types";

function colorFor(status: string): string {
  if (status === "ok") return "#2dd4bf";
  if (status === "borderline") return "#fbbf24";
  return "#f87171";
}

export default function DriftChart({ evidence }: { evidence: DriftEvidence }) {
  const data = Object.entries(evidence.features).map(([feature, r]) => ({
    feature,
    psi: r.psi,
    status: r.status,
  }));

  return (
    <div>
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 40 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#262b31" />
          <XAxis dataKey="feature" tick={{ fill: "#9ca3af", fontSize: 10 }} angle={-35} textAnchor="end" interval={0} />
          <YAxis tick={{ fill: "#9ca3af", fontSize: 10 }} label={{ value: "PSI", angle: -90, fill: "#9ca3af", fontSize: 10 }} />
          <ReferenceLine y={0.1} stroke="#fbbf24" strokeDasharray="4 3" />
          <ReferenceLine y={0.25} stroke="#f87171" strokeDasharray="4 3" />
          <Tooltip
            contentStyle={{ background: "#111418", border: "1px solid #2a2e33", fontSize: 12 }}
            formatter={(value, _name, item) => [Number(value).toFixed(3), `PSI (${item.payload.status})`]}
          />
          <Bar dataKey="psi" radius={[3, 3, 0, 0]}>
            {data.map((d, i) => (
              <Cell key={i} fill={colorFor(d.status)} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <p className="text-[10px] text-neutral-500 mt-1">Dashed lines: PSI borderline (0.10) / drift (0.25) thresholds</p>
    </div>
  );
}
