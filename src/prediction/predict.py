"""Batch prediction pipeline producing validated predictions.csv and dashboard summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DASHBOARD_ORDERS_PATH,
    DATA_DIR,
    EVIDENCE_DIR,
    MODEL_BUNDLE_PATH,
    PREDICTIONS_PATH,
)
from src.features.engineering import engineer_features
from src.financial.policy_analysis import classify_order_action
from src.prediction.explainer import explain_dataframe
from src.preprocessing.cleaner import clean_orders, load_raw_assignment_data


def validate_predictions_csv(
    predictions_df: pd.DataFrame,
    sample_sub_df: pd.DataFrame,
) -> None:
    """Strictly verify predictions.csv format, ordering, nulls, duplicates, and score bounds."""
    expected_cols = list(sample_sub_df.columns)
    if list(predictions_df.columns) != expected_cols:
        raise ValueError(
            f"Column mismatch: expected {expected_cols}, got {list(predictions_df.columns)}"
        )
    if len(predictions_df) != len(sample_sub_df):
        raise ValueError(
            f"Row count mismatch: expected {len(sample_sub_df)}, got {len(predictions_df)}"
        )
    if predictions_df["order_id"].isna().any():
        raise ValueError("predictions.csv contains null order_id values.")
    if predictions_df["order_id"].duplicated().any():
        raise ValueError("predictions.csv contains duplicate order_id values.")
    if not (predictions_df["order_id"].astype(str).values == sample_sub_df["order_id"].astype(str).values).all():
        raise ValueError("predictions.csv order_id sequence does not match sample_submission.csv.")

    score_col = expected_cols[1]
    scores = pd.to_numeric(predictions_df[score_col], errors="coerce")
    if scores.isna().any():
        raise ValueError(f"predictions.csv contains NaN/non-numeric values in '{score_col}'.")
    if ((scores < 0.0) | (scores > 1.0)).any():
        raise ValueError(f"predictions.csv '{score_col}' values must lie in [0, 1].")


def run_batch_prediction(
    data_dir: Path = DATA_DIR,
    model_bundle_path: Path = MODEL_BUNDLE_PATH,
    output_csv_path: Path = PREDICTIONS_PATH,
    dashboard_summary_path: Path = DASHBOARD_ORDERS_PATH,
) -> dict[str, Any]:
    """Score test_unlabelled.csv and generate validated predictions.csv + anonymized UI feed."""
    if not model_bundle_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {model_bundle_path}. Run training first."
        )

    _, test_raw, customers_df, products_df, sample_sub_df = load_raw_assignment_data(data_dir)
    bundle = joblib.load(model_bundle_path)
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    thresholds = bundle["thresholds"]

    cleaned_test, _, test_cleaning_report = clean_orders(
        test_raw, products_df, customers_df, is_train=False, deduplicate=True
    )

    # Align strictly to sample_submission order_id sequence and row count
    sub_ids = sample_sub_df[["order_id"]].copy()
    aligned_test = sub_ids.merge(cleaned_test, on="order_id", how="left")
    if len(aligned_test) != len(sample_sub_df):
        raise ValueError("Aligned test rows do not match sample_submission length.")

    feat_test = engineer_features(aligned_test)
    X_test = preprocessor.transform(feat_test)
    probs = np.clip(model.predict_proba(X_test)[:, 1], 0.0, 1.0)

    score_col = list(sample_sub_df.columns)[1]
    predictions_df = pd.DataFrame(
        {
            "order_id": sample_sub_df["order_id"],
            score_col: np.round(probs.astype(float), 6),
        }
    )
    validate_predictions_csv(predictions_df, sample_sub_df)
    predictions_df.to_csv(output_csv_path, index=False)

    # Generate per-order explanations and non-PII summary for the Ops Dashboard
    explanations = explain_dataframe(bundle, feat_test, X_test, top_k=3)

    t_call = float(thresholds["medium_risk_call"])
    t_hold = float(thresholds["high_risk_hold"])

    summary_rows: list[dict[str, Any]] = []
    risk_counts = {"High": 0, "Medium": 0, "Low": 0}
    for idx, row in feat_test.iterrows():
        prob = float(probs[idx])
        is_shield = bool(int(row.get("shield_member_bin", 0)) == 1)
        level, action = classify_order_action(prob, is_shield, t_call, t_hold)
        risk_counts[level] += 1
        summary_rows.append(
            {
                "order_id": str(row["order_id"]),
                "order_placed_at": str(row.get("order_placed_at", "")),
                "sku": str(row.get("sku", "")),
                "product_family": str(row.get("family", "")),
                "sales_channel": str(row.get("sales_channel", "")),
                "payment_mode": str(row.get("payment_mode", "")),
                "order_value_inr": round(float(row.get("order_value_inr", 0.0)), 2),
                "discount_pct": round(float(row.get("discount_pct", 0.0)), 1),
                "qty": int(row.get("qty", 1)),
                "promised_delivery_days": int(row.get("promised_delivery_days", 0) or 0),
                "shield_member": is_shield,
                "is_default_pincode": bool(int(row.get("is_default_pincode", 0)) == 1),
                "customer_prior_orders": int(row.get("customer_prior_orders", 0)),
                "customer_prior_returns": int(row.get("customer_prior_returns", 0)),
                "risk_score": round(prob, 4),
                "risk_level": level,
                "recommended_action": action,
                "top_reasons": explanations[idx],
            }
        )

    dashboard_summary_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total_orders": len(summary_rows),
        "risk_counts": risk_counts,
        "thresholds": thresholds,
        "test_cleaning_report": test_cleaning_report.to_dict(),
        "orders": summary_rows,
    }
    dashboard_summary_path.write_text(json.dumps(payload, indent=2))

    return {
        "predictions_count": len(predictions_df),
        "risk_counts": risk_counts,
        "output_csv_path": str(output_csv_path),
    }
