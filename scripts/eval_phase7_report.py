"""Phase 7 eval, step 2: compare the rule-based baseline against the agent
crew's saved results (from eval_phase7_run.py) on precision/recall/F1 for
"correctly flagged untrustworthy predictions."

Ground truth for "should have been flagged": the model's own prediction was
actually wrong (predicted_label != true_label) on that row. This is what
"untrustworthy" concretely means to evaluate against — the whole point of
the audit is to flag predictions you shouldn't have relied on, and a wrong
prediction is the clearest case of that.

"Flagged" is treated as an alarm (not trustworthy) for this comparison,
same as "untrustworthy" — both mean the auditor raised some concern rather
than giving the prediction a clean pass.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from trust_auditor.baseline import audit_population
from trust_auditor.model import NUMERIC_FEATURES, SCORED_TEST_PATH, SCORED_TRAIN_PATH

RESULTS_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "phase7_agent_results.json"


def _prf1(y_true: list[bool], y_pred: list[bool]) -> dict:
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
    tn = sum((not t) and (not p) for t, p in zip(y_true, y_pred))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true) if y_true else 0.0

    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def main() -> None:
    if not RESULTS_PATH.exists():
        print(f"No results yet at {RESULTS_PATH}. Run eval_phase7_run.py first.")
        return

    agent_results = {r["test_index"]: r for r in json.loads(RESULTS_PATH.read_text())}
    if not agent_results:
        print("Results file is empty.")
        return

    train = pd.read_csv(SCORED_TRAIN_PATH)
    test = pd.read_csv(SCORED_TEST_PATH)

    baseline_verdict = audit_population(
        reference_df=train[NUMERIC_FEATURES],
        live_df=test[NUMERIC_FEATURES],
        predictions=test["predicted_label"],
        sensitive_attr=test["sex"],
        labels=test["true_label"],
        confidences=test["confidence"],
    )
    baseline_label = baseline_verdict["label"]

    indices = sorted(agent_results.keys())
    y_true, y_baseline, y_agent = [], [], []
    y_baseline_strict, y_agent_strict = [], []
    scores_by_correctness: dict[bool, list[float]] = {True: [], False: []}

    print(f"{'idx':>4}  {'actually_wrong':>14}  {'baseline':>12}  {'agent':>13}  {'agent_score':>11}")
    for idx in indices:
        row = test.iloc[idx]
        actually_wrong = bool(row["predicted_label"] != row["true_label"])
        agent_label = agent_results[idx]["final_verdict"]["label"]
        agent_score = agent_results[idx]["final_verdict"]["trust_score"]

        y_true.append(actually_wrong)
        y_baseline.append(baseline_label != "trustworthy")
        y_agent.append(agent_label != "trustworthy")
        y_baseline_strict.append(baseline_label == "untrustworthy")
        y_agent_strict.append(agent_label == "untrustworthy")
        scores_by_correctness[actually_wrong].append(agent_score)

        print(f"{idx:>4}  {str(actually_wrong):>14}  {baseline_label:>12}  {agent_label:>13}  {agent_score:>11.2f}")

    print(f"\nBaseline population verdict (applied uniformly to every row): {baseline_label}")
    print(f"Ground truth positive rate (model actually wrong): {sum(y_true)}/{len(y_true)}\n")

    baseline_metrics = _prf1(y_true, y_baseline)
    agent_metrics = _prf1(y_true, y_agent)

    print("=== Alarm = 'flagged' OR 'untrustworthy' (any concern raised) ===")
    print(f"{'metric':>10}  {'baseline':>10}  {'agent crew':>10}")
    for key in ("precision", "recall", "f1", "accuracy"):
        print(f"{key:>10}  {baseline_metrics[key]:>10.3f}  {agent_metrics[key]:>10.3f}")
    print(
        f"\nconfusion (tp/fp/fn/tn) -- baseline: "
        f"{baseline_metrics['tp']}/{baseline_metrics['fp']}/{baseline_metrics['fn']}/{baseline_metrics['tn']}   "
        f"agent: {agent_metrics['tp']}/{agent_metrics['fp']}/{agent_metrics['fn']}/{agent_metrics['tn']}"
    )
    print(
        "\nNote: both systems raised a concern on every one of these rows, so this metric is\n"
        "identical for both by construction (100% recall, since neither missed an actual\n"
        "error, but low precision, since most flags weren't errors). It cannot show what the\n"
        "agentic layer adds — see the stricter comparison below for that.\n"
    )

    baseline_strict = _prf1(y_true, y_baseline_strict)
    agent_strict = _prf1(y_true, y_agent_strict)

    print("=== Alarm = 'untrustworthy' only (the severe tier) ===")
    print(f"{'metric':>10}  {'baseline':>10}  {'agent crew':>10}")
    for key in ("precision", "recall", "f1", "accuracy"):
        print(f"{key:>10}  {baseline_strict[key]:>10.3f}  {agent_strict[key]:>10.3f}")
    print(
        f"\nconfusion (tp/fp/fn/tn) -- baseline: "
        f"{baseline_strict['tp']}/{baseline_strict['fp']}/{baseline_strict['fn']}/{baseline_strict['tn']}   "
        f"agent: {agent_strict['tp']}/{agent_strict['fp']}/{agent_strict['fn']}/{agent_strict['tn']}"
    )
    print(
        "\nBaseline can never reach 'untrustworthy' here (its one combined population-level\n"
        "signal only reached 'borderline' calibration), so it's stuck at 0 on every metric\n"
        "in this view — it has no way to escalate severity per prediction. The agent crew's\n"
        "root-cause + debate loop can and does.\n"
    )

    print("=== Does trust_score itself track actual correctness? ===")
    for was_wrong, label in ((True, "actually wrong "), (False, "actually correct")):
        scores = scores_by_correctness[was_wrong]
        if scores:
            avg = sum(scores) / len(scores)
            print(f"  {label}: n={len(scores):>2}  mean trust_score={avg:.3f}  ({sorted(scores)})")
    print(
        "\nIf the audit is working as intended, 'actually wrong' rows should average a LOWER\n"
        "trust_score than 'actually correct' ones. With only a handful of wrong predictions\n"
        "in this sample, treat this as a direction to watch, not a settled conclusion —\n"
        "call this out honestly rather than reading too much into it."
    )


if __name__ == "__main__":
    main()
