"""data-access-mcp: query training distribution stats, live data samples,
and historical prediction logs for the credit-risk audit crew.

Run locally (stdio transport, for use by an MCP client / agent host):
    python mcp_servers/data_access_mcp/server.py
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from trust_auditor.data_access import (
    get_data_sample,
    get_prediction_logs,
    get_reference_stats,
    list_features,
)

mcp = FastMCP(
    name="data-access-mcp",
    instructions=(
        "Provides access to the audited credit-risk model's training-data "
        "distribution, a simulated live prediction stream, and historical "
        "prediction logs with resolved outcomes. Use list_features first "
        "to see valid feature names."
    ),
)


@mcp.tool()
def list_features_tool() -> dict:
    """List the model's numeric features, categorical features, and sensitive attributes."""
    return list_features()


@mcp.tool()
def get_reference_stats_tool(feature: str | None = None) -> dict:
    """Get training-distribution summary statistics for one feature, or all features if omitted.

    This is the drift baseline: numeric features return
    count/mean/std/min/quartiles/max; categorical features return value
    proportions.
    """
    return get_reference_stats(feature=feature)


@mcp.tool()
def get_data_sample_tool(
    n: int = 50,
    offset: int = 0,
    inject_drift: bool = False,
    shift_feature: str = "credit_amount",
    shift_multiplier: float = 1.6,
) -> list[dict]:
    """Pull a batch of freshly-scored "live" records (outcomes not yet known).

    Use `offset` to page further into the stream (e.g. call again with a
    larger n or later offset if an initial small sample looked ambiguous).
    `inject_drift` is a synthetic testing knob for exercising drift
    detection in demos; leave it False for a realistic sample.
    """
    return get_data_sample(
        n=n,
        offset=offset,
        inject_drift=inject_drift,
        shift_feature=shift_feature,
        shift_multiplier=shift_multiplier,
    )


@mcp.tool()
def get_prediction_logs_tool(
    min_confidence: float = 0.0,
    max_confidence: float = 1.0,
    n: int = 100,
    offset: int = 0,
    sex: str | None = None,
) -> list[dict]:
    """Pull historical prediction logs with resolved (`true_label`) outcomes.

    Filter by confidence range to check calibration within a specific
    confidence bucket, or by `sex` to re-slice a fairness analysis by a
    different attribute.
    """
    return get_prediction_logs(
        min_confidence=min_confidence,
        max_confidence=max_confidence,
        n=n,
        offset=offset,
        sex=sex,
    )


if __name__ == "__main__":
    mcp.run()
