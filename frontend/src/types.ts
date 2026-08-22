export type CheckStatus = string; // "ok" | "borderline" | "drift" | "unfair" | "miscalibrated" | "data_glitch" | "real_shift" | "inconclusive" | "unknown"

export interface DriftFeatureResult {
  ks_statistic: number;
  ks_pvalue: number;
  psi: number;
  status: CheckStatus;
}

export interface DriftEvidence {
  status: CheckStatus;
  features: Record<string, DriftFeatureResult>;
  drifted_features: string[];
  borderline_features: string[];
}

export interface FairnessGroupStats {
  n: number;
  selection_rate: number;
  tpr: number;
  fpr: number;
}

export interface FairnessEvidence {
  status: CheckStatus;
  groups: Record<string, FairnessGroupStats>;
  demographic_parity_difference: number;
  equal_opportunity_gap: number;
  status_by_metric: { demographic_parity: CheckStatus; equal_opportunity: CheckStatus };
}

export interface CalibrationBin {
  bin_range: [number, number];
  count: number;
  avg_confidence: number | null;
  accuracy: number | null;
}

export interface CalibrationEvidence {
  status: CheckStatus;
  ece: number;
  mce: number;
  brier_score: number;
  bins: CalibrationBin[];
}

export interface ShapEvidence {
  predicted_proba_bad: number;
  base_value_log_odds: number;
  feature_contributions: Record<string, number>;
  top_features: [string, number][];
}

export interface CheckResult {
  status: CheckStatus;
  evidence: DriftEvidence | FairnessEvidence | CalibrationEvidence | ShapEvidence;
  reasoning: string;
  escalations?: number;
  attribute_used?: string;
  implicated_features?: string[];
}

export interface Verdict {
  trust_score: number;
  label: "trustworthy" | "flagged" | "untrustworthy";
  reasoning_summary: string;
}

export interface DebateEntry {
  agent: "synthesizer" | "adversary";
  round: number;
  position: string;
  reasoning: string;
}

export type NodeName =
  | "supervisor"
  | "drift"
  | "fairness"
  | "calibration"
  | "root_cause"
  | "synthesizer"
  | "adversary"
  | "finalize_verdict";

export interface AuditState {
  prediction_input: Record<string, unknown>;
  model_output: { label: number; confidence: number };
  triage_signals: { confidence_bucket: string; amount_zscore: number; duration_zscore: number };
  check_results: Partial<Record<"drift" | "fairness" | "calibration" | "root_cause", CheckResult>>;
  debate_transcript: DebateEntry[];
  final_verdict: Verdict | Record<string, never>;
  next_check?: string;
  supervisor_reasoning?: string;
  synthesizer_position?: Verdict;
  adversary_position?: Verdict;
  debate_round?: number;
}

export interface SSEEvent {
  event: "start" | "node_update" | "complete";
  data: any;
}
