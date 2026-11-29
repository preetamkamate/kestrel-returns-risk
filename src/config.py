"""Central configuration, business policy constants, and schema definitions."""

from pathlib import Path
from typing import Final

BASE_DIR: Final[Path] = Path(__file__).resolve().parent.parent
DATA_DIR: Final[Path] = BASE_DIR / "data" / "raw"
MODELS_DIR: Final[Path] = BASE_DIR / "models"
EVIDENCE_DIR: Final[Path] = BASE_DIR / "evidence"
REPORTS_DIR: Final[Path] = BASE_DIR / "reports"
PREDICTIONS_PATH: Final[Path] = BASE_DIR / "predictions.csv"

MODEL_BUNDLE_PATH: Final[Path] = MODELS_DIR / "model_bundle.joblib"
MODEL_METADATA_PATH: Final[Path] = MODELS_DIR / "model_metadata.json"
EVALUATION_REPORT_PATH: Final[Path] = EVIDENCE_DIR / "evaluation_report.json"
FINANCIAL_REPORT_PATH: Final[Path] = EVIDENCE_DIR / "financial_analysis.json"
DASHBOARD_ORDERS_PATH: Final[Path] = EVIDENCE_DIR / "scored_orders_summary.json"

# Operations Policy v4.1 constants (§4, §6, §7, §9)
POLICY_RETURN_COST_INR: Final[float] = 1150.0  # Reverse pickup, QC, repacking, write-down (excl. refund)
CLIENT_ESTIMATED_RETURN_COST_INR: Final[float] = 600.0  # Initial estimate in Ritu's email
POLICY_CONFIRMATION_CALL_COST_INR: Final[float] = 45.0  # Per completed pre-dispatch call
POLICY_CALL_PREVENTION_RATE: Final[float] = 0.35  # 35% of returns prevented on called orders
POLICY_HOLD_CANCELLATION_RATE: Final[float] = 0.12  # 12% of orders held >24h cancel
POLICY_SERVICE_CONTACT_COST_INR: Final[float] = 260.0
POLICY_TECH_VISIT_COST_INR: Final[float] = 540.0
CRM_MIGRATION_DATE: Final[str] = "2025-10-01"  # Zoho Desk -> Kestrel CRM cutoff

# Strict pre-dispatch leakage blacklist (README.txt + email-thread.txt + ops-policy.pdf §7)
# These columns are pulled from the service/logistics system as of export day and reflect
# post-dispatch or post-return events (e.g., REVERSE_PICKUP, INSTALL_DONE, pickup_scheduled_at).
LEAKAGE_COLUMNS: Final[tuple[str, ...]] = (
    "last_service_event_type",
    "pickup_scheduled_at",
    "returned",
)

EXPECTED_TRAIN_COLUMNS: Final[tuple[str, ...]] = (
    "order_id",
    "order_placed_at",
    "customer_id",
    "sku",
    "sales_channel",
    "payment_mode",
    "discount_pct",
    "qty",
    "order_value_inr",
    "promised_delivery_days",
    "delivery_pincode",
    "is_gift",
    "customer_prior_orders",
    "customer_prior_returns",
    "delivery_note",
    "last_service_event_type",
    "pickup_scheduled_at",
    "source",
    "returned",
)

EXPECTED_TEST_COLUMNS: Final[tuple[str, ...]] = tuple(
    c for c in EXPECTED_TRAIN_COLUMNS if c != "returned"
)

VALID_SALES_CHANNELS: Final[tuple[str, ...]] = (
    "app",
    "web",
    "marketplace",
    "partner_outlet",
)

VALID_PAYMENT_MODES: Final[tuple[str, ...]] = (
    "prepaid_upi",
    "prepaid_card",
    "cod",
    "emi",
)

VALID_SOURCES: Final[tuple[str, ...]] = (
    "crm",
    "partner_feed",
)

DEFAULT_PINCODE: Final[str] = "000000"
