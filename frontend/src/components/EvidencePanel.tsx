import type { ReactNode } from "react";
import type { AuditState, CalibrationEvidence, DriftEvidence, FairnessEvidence, ShapEvidence } from "../types";
import DriftChart from "./DriftChart";
import FairnessChart from "./FairnessChart";
import CalibrationChart from "./CalibrationChart";
import ShapChart from "./ShapChart";

function Card({ title, status, children }: { title: string; status?: string; children: ReactNode }) {
  return (
    <div className="rounded-lg border border-neutral-800 bg-neutral-950/60 p-3">
      <div className="flex items-center justify-between mb-1">
        <h3 className="text-sm font-medium text-neutral-200">{title}</h3>
        {status && (
          <span className="text-[10px] font-mono uppercase tracking-wide px-2 py-0.5 rounded border border-neutral-700 text-neutral-300">
            {status}
          </span>
        )}
      </div>
      {children}
    </div>
  );
}

export default function EvidencePanel({ checkResults }: { checkResults: AuditState["check_results"] }) {
  const drift = checkResults.drift;
  const fairness = checkResults.fairness;
  const calibration = checkResults.calibration;
  const rootCause = checkResults.root_cause;

  if (!drift && !fairness && !calibration && !rootCause) {
    return (
      <div className="rounded-lg border border-dashed border-neutral-800 p-6 text-center text-sm text-neutral-500">
        Evidence will appear here as each agent finishes.
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
      {drift && (
        <Card title="Drift — KS-test + PSI" status={drift.status}>
          <DriftChart evidence={drift.evidence as DriftEvidence} />
          <p className="text-xs text-neutral-400 mt-2">{drift.reasoning}</p>
        </Card>
      )}
      {fairness && (
        <Card title={`Fairness — sliced by ${fairness.attribute_used ?? "sex"}`} status={fairness.status}>
          <FairnessChart evidence={fairness.evidence as FairnessEvidence} />
          <p className="text-xs text-neutral-400 mt-2">{fairness.reasoning}</p>
        </Card>
      )}
      {calibration && (
        <Card title="Calibration — reliability diagram" status={calibration.status}>
          <CalibrationChart evidence={calibration.evidence as CalibrationEvidence} />
          <p className="text-xs text-neutral-400 mt-2">{calibration.reasoning}</p>
        </Card>
      )}
      {rootCause && (
        <Card title="Root Cause — SHAP attribution" status={rootCause.status}>
          <ShapChart evidence={rootCause.evidence as ShapEvidence} />
          <p className="text-xs text-neutral-400 mt-2">{rootCause.reasoning}</p>
        </Card>
      )}
    </div>
  );
}
