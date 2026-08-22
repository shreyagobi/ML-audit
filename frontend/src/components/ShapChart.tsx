import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { ShapEvidence } from "../types";

export default function ShapChart({ evidence }: { evidence: ShapEvidence }) {
  const data = Object.entries(evidence.feature_contributions)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 8)
    .map(([feature, value]) => ({ feature, value }));

  return (
    <div>
      <ResponsiveContainer width="100%" height={240}>
        <BarChart data={data} layout="vertical" margin={{ top: 8, right: 20, left: 10, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#262b31" />
          <XAxis type="number" tick={{ fill: "#9ca3af", fontSize: 10 }} />
          <YAxis dataKey="feature" type="category" width={130} tick={{ fill: "#9ca3af", fontSize: 11 }} />
          <ReferenceLine x={0} stroke="#6b7280" />
          <Tooltip
            contentStyle={{ background: "#111418", border: "1px solid #2a2e33", fontSize: 12 }}
            formatter={(value) => [Number(value).toFixed(3), Number(value) > 0 ? "toward bad risk" : "toward good risk"]}
          />
          <Bar dataKey="value" radius={[0, 3, 3, 0]}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.value > 0 ? "#f87171" : "#2dd4bf"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <p className="text-[10px] text-neutral-500 mt-1">
        Predicted P(bad risk): {evidence.predicted_proba_bad.toFixed(3)} · red pushes toward bad, teal toward good
      </p>
    </div>
  );
}
