"""Per-order explainability using SHAP / linear contributions with human-readable reasons."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _unwrap_estimator(model: Any) -> Any:
    """Return underlying estimator if wrapped in CalibratedClassifierCV."""
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        return model.calibrated_classifiers_[0].estimator
    return model


def _compute_contributions_matrix(model: Any, X: np.ndarray) -> np.ndarray:
    """Compute per-feature signed contributions toward positive return class."""
    base = _unwrap_estimator(model)
    X_dense = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)

    # 1. Exact linear log-odds contributions for Logistic Regression
    if hasattr(base, "coef_"):
        coef = np.asarray(base.coef_, dtype=float).ravel()
        return X_dense * coef[np.newaxis, :]

    # 2. TreeSHAP for XGBoost / Random Forest
    try:
        import shap

        explainer = shap.TreeExplainer(base)
        shap_vals = explainer.shap_values(X_dense)
        if isinstance(shap_vals, list):
            # Binary RandomForest returns [class0, class1]
            arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0], dtype=float)
        else:
            arr = np.asarray(shap_vals, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, 1]
        if arr.shape == X_dense.shape:
            return arr
    except Exception:
        pass

    # 3. Fallback: global feature importance weighted by absolute standardized signal
    if hasattr(base, "feature_importances_"):
        imp = np.asarray(base.feature_importances_, dtype=float)
        return np.abs(X_dense) * imp[np.newaxis, :]

    return np.zeros_like(X_dense)


def _humanize_feature(
    raw_feat_name: str,
    row: pd.Series,
    contribution: float,
) -> str:
    """Convert transformed feature name and order context into an operations-friendly reason."""
    direction = "increases risk" if contribution >= 0 else "reduces risk"
    clean = raw_feat_name.split("__", 1)[-1]

    prior_orders = int(row.get("customer_prior_orders", 0) or 0)
    prior_returns = int(row.get("customer_prior_returns", 0) or 0)
    discount = float(row.get("discount_pct", 0.0) or 0.0)
    order_val = float(row.get("order_value_inr", 0.0) or 0.0)
    promised_days = float(row.get("promised_delivery_days", 0.0) or 0.0)

    static_map: dict[str, str] = {
        "customer_prior_return_rate_smoothed": (
            f"Customer prior return history ({prior_returns} returns / {prior_orders} prior orders) {direction}"
        ),
        "customer_prior_returns": (
            f"Customer has {prior_returns} prior return(s) ({direction})"
        ),
        "has_prior_return": (
            f"Customer previously returned an order ({direction})"
            if int(row.get("has_prior_return", 0) or 0) == 1
            else f"No prior returns on customer account ({direction})"
        ),
        "is_first_time_buyer": (
            f"First-time buyer with no order history ({direction})"
            if int(row.get("is_first_time_buyer", 0) or 0) == 1
            else f"Repeat customer with {prior_orders} prior order(s) ({direction})"
        ),
        "is_cod": (
            f"Cash-on-Delivery (COD) payment mode ({direction})"
            if int(row.get("is_cod", 0) or 0) == 1
            else f"Prepaid/EMI payment mode ({direction})"
        ),
        "is_cod_high_value": f"High-value COD order (Rs {order_val:,.0f}) ({direction})",
        "non_shield_cod": f"Non-Shield COD order ({direction})",
        "shield_member_bin": (
            f"Kestrel Shield member (free 30-day returns eligible) ({direction})"
            if int(row.get("shield_member_bin", 0) or 0) == 1
            else f"Non-Shield customer ({direction})"
        ),
        "is_default_pincode": (
            f"Default pincode 000000 (walk-in / unverified address) ({direction})"
            if int(row.get("is_default_pincode", 0) or 0) == 1
            else f"Verified delivery pincode ({direction})"
        ),
        "discount_pct": f"Checkout discount of {discount:.1f}% ({direction})",
        "is_high_discount": f"Heavy promotional discount ({discount:.1f}%) ({direction})",
        "order_value_inr": f"Order value of Rs {order_val:,.0f} ({direction})",
        "log_order_value": f"Order value scale (Rs {order_val:,.0f}) ({direction})",
        "promised_delivery_days": f"Promised delivery SLA of {promised_days:.0f} day(s) ({direction})",
        "is_gift_bin": f"Order marked as gift ({direction})",
        "is_reimported_order": f"Partner-feed re-imported order ({direction})",
        "note_mentions_doubt_or_exchange": f"Delivery note indicates fitment/exchange uncertainty ({direction})",
        "note_mentions_install_or_demo": f"Delivery note references installation/demo setup ({direction})",
        "note_mentions_address": f"Delivery note mentions address/landmark clarification ({direction})",
        "note_mentions_call": f"Delivery note requests pre-delivery phone confirmation ({direction})",
        "has_delivery_note": f"Customer/outlet delivery note present ({direction})",
    }
    if clean in static_map:
        return static_map[clean]

    if clean.startswith("sales_channel_"):
        val = clean.replace("sales_channel_", "")
        return f"Sales channel '{val}' ({direction})"
    if clean.startswith("payment_mode_"):
        val = clean.replace("payment_mode_", "")
        return f"Payment mode '{val}' ({direction})"
    if clean.startswith("family_"):
        val = clean.replace("family_", "")
        return f"Product family '{val}' ({direction})"
    if clean.startswith("state_"):
        val = clean.replace("state_", "")
        return f"Customer state '{val}' ({direction})"
    if clean.startswith("product_tier_"):
        val = clean.replace("product_tier_", "")
        return f"Product tier '{val}' ({direction})"
    if clean.startswith("source_"):
        val = clean.replace("source_", "")
        return f"Order ingestion source '{val}' ({direction})"
    if raw_feat_name.startswith("txt__"):
        token = clean
        return f"Delivery note keyword '{token}' ({direction})"

    return f"{clean.replace('_', ' ')} ({direction})"


def explain_dataframe(
    bundle: dict[str, Any],
    feat_df: pd.DataFrame,
    X: np.ndarray,
    top_k: int = 3,
) -> list[list[dict[str, Any]]]:
    """Generate top-k risk-driving reasons for every row in feat_df."""
    feature_names: list[str] = list(bundle["feature_names"])
    model = bundle["model"]
    contrib_matrix = _compute_contributions_matrix(model, X)

    results: list[list[dict[str, Any]]] = []
    for idx in range(len(feat_df)):
        row = feat_df.iloc[idx]
        contribs = contrib_matrix[idx]
        # Rank primarily by positive risk drivers when available, else largest magnitude
        pos_indices = np.where(contribs > 0)[0]
        if len(pos_indices) >= top_k:
            ordered = pos_indices[np.argsort(contribs[pos_indices])[::-1]][:top_k]
        else:
            ordered = np.argsort(np.abs(contribs))[::-1][:top_k]

        seen_reasons: set[str] = set()
        row_reasons: list[dict[str, Any]] = []
        for col_idx in ordered:
            fname = feature_names[int(col_idx)]
            val = float(contribs[int(col_idx)])
            text = _humanize_feature(fname, row, val)
            if text in seen_reasons:
                continue
            seen_reasons.add(text)
            row_reasons.append(
                {
                    "feature": fname.split("__", 1)[-1],
                    "reason": text,
                    "impact": "increases_risk" if val >= 0 else "reduces_risk",
                    "contribution": round(val, 4),
                }
            )
            if len(row_reasons) >= top_k:
                break
        results.append(row_reasons)
    return results
