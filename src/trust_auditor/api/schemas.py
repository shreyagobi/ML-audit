"""Request/response schemas for the audit API."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class AuditRequest(BaseModel):
    """Submit either a raw feature dict for a real prediction, or a
    held-out test-set row index for a quick demo run. Exactly one of the
    two, or neither (defaults to test row 0)."""

    prediction_input: dict | None = Field(
        default=None, description="Raw feature values keyed by the model's input feature names"
    )
    test_index: int | None = Field(default=None, description="Index into the held-out test set (demo convenience)")

    @model_validator(mode="after")
    def _check_exclusive(self) -> "AuditRequest":
        if self.prediction_input is not None and self.test_index is not None:
            raise ValueError("Provide either prediction_input or test_index, not both")
        return self
