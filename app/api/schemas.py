"""Pydantic schemas for FastAPI validation and structured JSON responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from src.config import VALID_PAYMENT_MODES, VALID_SALES_CHANNELS, VALID_SOURCES


class OrderPredictRequest(BaseModel):
    """Single pre-dispatch order payload for return-risk prediction."""

    order_id: str = Field(..., min_length=1, max_length=64, examples=["KH-2026-10001"])
    order_placed_at: str = Field(
        ...,
        min_length=10,
        max_length=40,
        examples=["2026-11-15 14:30:00"],
        description="Order placement timestamp (IST)",
    )
    customer_id: str = Field(..., min_length=1, max_length=64, examples=["KC100005"])
    sku: str = Field(..., min_length=1, max_length=32, examples=["KH-AF-02"])
    sales_channel: Literal["app", "web", "marketplace", "partner_outlet"] = Field(
        ..., examples=["app"]
    )
    payment_mode: Literal["prepaid_upi", "prepaid_card", "cod", "emi"] = Field(
        ..., examples=["cod"]
    )
    discount_pct: float = Field(..., ge=0.0, le=100.0, examples=[15.0])
    qty: int = Field(..., ge=1, le=100, examples=[1])
    order_value_inr: float = Field(..., gt=0.0, le=5_000_000.0, examples=[5524.0])
    promised_delivery_days: int = Field(..., ge=0, le=60, examples=[4])
    delivery_pincode: str = Field(..., min_length=1, max_length=12, examples=["560001"])
    is_gift: Literal["Y", "N"] = Field(default="N", examples=["N"])
    customer_prior_orders: int = Field(..., ge=0, le=10_000, examples=[2])
    customer_prior_returns: int = Field(..., ge=0, le=10_000, examples=[1])
    delivery_note: str | None = Field(default="", max_length=500, examples=["Call before delivery"])
    source: Literal["crm", "partner_feed"] = Field(default="crm", examples=["crm"])

    # Optional customer context for single-order simulation when customer_id is new
    shield_member: Literal["Y", "N"] | None = Field(default=None, examples=["N"])
    city: str | None = Field(default=None, max_length=80, examples=["Bengaluru"])
    state: str | None = Field(default=None, max_length=16, examples=["KA"])
    signup_date: str | None = Field(default=None, max_length=32, examples=["2024-06-01"])

    @field_validator("order_id", "customer_id", "sku", "delivery_pincode", "order_placed_at")
    @classmethod
    def reject_blank_strings(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Field cannot be empty or whitespace.")
        return stripped

    @field_validator("delivery_pincode")
    @classmethod
    def validate_pincode_digits(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned.isdigit() or len(cleaned) > 6:
            raise ValueError("delivery_pincode must be numeric (up to 6 digits, or '000000').")
        return cleaned.zfill(6)

    @field_validator("customer_prior_returns")
    @classmethod
    def validate_prior_returns(cls, v: int, info) -> int:
        prior_orders = info.data.get("customer_prior_orders")
        if prior_orders is not None and v > prior_orders:
            raise ValueError("customer_prior_returns cannot exceed customer_prior_orders.")
        return v


class PredictionReason(BaseModel):
    """Single human-readable factor explaining a prediction."""

    feature: str
    reason: str
    impact: Literal["increases_risk", "reduces_risk"]
    contribution: float


class OrderPredictResponse(BaseModel):
    """Structured prediction response returned by POST /api/predict."""

    order_id: str
    return_probability: float = Field(..., ge=0.0, le=1.0)
    risk_classification: Literal["Low", "Medium", "High"]
    main_prediction_reasons: list[PredictionReason]
    recommended_employee_action: str
    shield_member: bool
    model_name: str
    thresholds_used: dict[str, float]


class HealthResponse(BaseModel):
    """API health and model-readiness response."""

    status: Literal["healthy", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    data_artifacts_ready: bool
    message: str


assert set(VALID_SALES_CHANNELS) == {"app", "web", "marketplace", "partner_outlet"}
assert set(VALID_PAYMENT_MODES) == {"prepaid_upi", "prepaid_card", "cod", "emi"}
assert set(VALID_SOURCES) == {"crm", "partner_feed"}
