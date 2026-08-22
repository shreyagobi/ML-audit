import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { FairnessEvidence } from "../types";

export default function FairnessChart({ evidence }: { evidence: FairnessEvidence }) {
  const data = Object.entries(evidence.groups).map(([group, stats]) => ({
    group,
    selection_rate: stats.selection_rate,
    tpr: stats.tpr,
  }));

  return (
    <div>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#262b31" />
          <XAxis dataKey="group" tick={{ fill: "#9ca3af", fontSize: 11 }} />
          <YAxis tick={{ fill: "#9ca3af", fontSize: 10 }} domain={[0, 1]} />
          <Tooltip
            contentStyle={{ background: "#111418", border: "1px solid #2a2e33", fontSize: 12 }}
            formatter={(value) => Number(value).toFixed(3)}
          />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <Bar dataKey="selection_rate" name="Selection rate" fill="#38bdf8" radius={[3, 3, 0, 0]} />
          <Bar dataKey="tpr" name="True positive rate" fill="#a78bfa" radius={[3, 3, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
      <p className="text-[10px] text-neutral-500 mt-1">
        DP gap: {evidence.demographic_parity_difference.toFixed(3)} ({evidence.status_by_metric.demographic_parity}) ·
        EO gap: {evidence.equal_opportunity_gap.toFixed(3)} ({evidence.status_by_metric.equal_opportunity})
      </p>
    </div>
  );
}
