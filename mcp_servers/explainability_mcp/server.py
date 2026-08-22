"""explainability-mcp: on-demand SHAP explanations for the audited model's predictions.

Run locally (stdio transport, for use by an MCP client / agent host):
    python mcp_servers/explainability_mcp/server.py
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from trust_auditor.explainability import compute_shap_values

mcp = FastMCP(
    name="explainability-mcp",
    instructions=(
        "Computes SHAP feature attributions for a single prediction from "
        "the audited credit-risk model. Use this when a cheaper check "
        "(drift, fairness, calibration) has flagged something and you need "
        "to determine which input features actually drove the prediction."
    ),
)


@mcp.tool()
def compute_shap_values_tool(instance: dict) -> dict:
    """Explain one prediction via SHAP.

    `instance` must be a dict of raw feature values keyed by the model's
    input feature names (call data-access-mcp's list_features_tool if
    unsure what those are). Returns predicted probability, the SHAP base
    value (log-odds), and per-feature contributions sorted by magnitude,
    aggregated back to original feature names (not one-hot dummy columns).
    """
    return compute_shap_values(instance)


if __name__ == "__main__":
    mcp.run()
