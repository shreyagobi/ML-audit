# MCP servers

Two servers wrapping the Phase 1 data/model layer as MCP tools for the audit agent crew.

## data-access-mcp

Query the training-distribution baseline, a simulated live prediction stream, and historical (resolved-outcome) prediction logs.

| Tool | Purpose |
|---|---|
| `list_features_tool` | Enumerate numeric/categorical/sensitive feature names |
| `get_reference_stats_tool(feature=None)` | Training-data summary stats (drift baseline) |
| `get_data_sample_tool(n, offset, inject_drift, shift_feature, shift_multiplier)` | Page through a simulated live batch; `inject_drift` is a synthetic demo knob |
| `get_prediction_logs_tool(min_confidence, max_confidence, n, offset, sex)` | Historical logs with resolved `true_label`, for calibration/fairness |

Run:
```bash
python mcp_servers/data_access_mcp/server.py
```

## explainability-mcp

On-demand SHAP explanation for a single prediction.

| Tool | Purpose |
|---|---|
| `compute_shap_values_tool(instance)` | Per-feature SHAP contributions + predicted probability for one input row |

Run:
```bash
python mcp_servers/explainability_mcp/server.py
```

Both use stdio transport (the default MCP client/host contract — spawn as a subprocess, talk over stdin/stdout). Requires `data/processed/scored_train.csv`, `data/processed/scored_test.csv`, and `models/credit_risk_model.joblib` to exist (run `python -m trust_auditor.model` first).

## Testing

`scripts/test_mcp_servers.py` spawns both servers as real subprocesses and calls every tool over the actual MCP protocol (not direct function calls):
```bash
python scripts/test_mcp_servers.py
```
