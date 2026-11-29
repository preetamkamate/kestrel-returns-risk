"""Classification, calibration, and error-analysis metrics for returns risk."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            bin_acc = float(np.mean(y_true[mask]))
            bin_conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute full binary classification, ranking, and calibration metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    unique_classes = len(np.unique(y_true_arr))
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if unique_classes > 1 else 0.5
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr)) if unique_classes > 1 else float(np.mean(y_true_arr))
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))
    ece = compute_ece(y_true_arr, y_prob_arr, n_bins=10)

    prob_true, prob_pred = calibration_curve(
        y_true_arr,
        y_prob_arr,
        n_bins=min(10, max(2, len(y_true_arr) // 20)),
        strategy="quantile",
    ) if unique_classes > 1 and len(y_true_arr) >= 20 else (np.array([]), np.array([]))

    return {
        "threshold": float(threshold),
        "support": int(len(y_true_arr)),
        "positive_rate": float(np.mean(y_true_arr)) if len(y_true_arr) else 0.0,
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "ece": ece,
        "fpr": fpr,
        "fnr": fnr,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "calibration_curve": {
            "mean_predicted_probability": [round(float(x), 4) for x in prob_pred],
            "fraction_of_positives": [round(float(x), 4) for x in prob_true],
        },
    }


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find probability threshold maximizing F1-score on validation probabilities."""
    best_thresh = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.10, 0.85, 76):
        preds = (y_prob >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(t)
    return round(best_thresh, 4)


def compute_error_analysis(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Slice validation FP/FN errors across key business segments."""
    df = val_df.copy().reset_index(drop=True)
    df["y_true"] = np.asarray(y_true, dtype=int)
    df["y_prob"] = np.asarray(y_prob, dtype=float)
    df["y_pred"] = (df["y_prob"] >= threshold).astype(int)

    df["error_type"] = np.select(
        [
            (df["y_true"] == 1) & (df["y_pred"] == 1),
            (df["y_true"] == 0) & (df["y_pred"] == 0),
            (df["y_true"] == 0) & (df["y_pred"] == 1),
            (df["y_true"] == 1) & (df["y_pred"] == 0),
        ],
        ["TP", "TN", "FP", "FN"],
        default="TN",
    )

    segment_summaries: dict[str, list[dict[str, Any]]] = {}
    for col in ["sales_channel", "payment_mode", "family", "source"]:
        if col not in df.columns:
            continue
        rows = []
        for val, grp in df.groupby(col):
            rows.append(
                {
                    "segment": str(val),
                    "orders": int(len(grp)),
                    "actual_return_rate": round(float(grp["y_true"].mean()), 4),
                    "mean_pred_prob": round(float(grp["y_prob"].mean()), 4),
                    "fp_count": int((grp["error_type"] == "FP").sum()),
                    "fn_count": int((grp["error_type"] == "FN").sum()),
                }
            )
        segment_summaries[col] = sorted(rows, key=lambda r: r["orders"], reverse=True)

    if "shield_member_bin" in df.columns:
        rows = []
        for val, grp in df.groupby("shield_member_bin"):
            rows.append(
                {
                    "segment": "Shield Member" if int(val) == 1 else "Non-Shield",
                    "orders": int(len(grp)),
                    "actual_return_rate": round(float(grp["y_true"].mean()), 4),
                    "mean_pred_prob": round(float(grp["y_prob"].mean()), 4),
                    "fp_count": int((grp["error_type"] == "FP").sum()),
                    "fn_count": int((grp["error_type"] == "FN").sum()),
                }
            )
        segment_summaries["shield_member"] = rows

    return {
        "threshold": float(threshold),
        "counts": {
            k: int((df["error_type"] == k).sum()) for k in ["TP", "TN", "FP", "FN"]
        },
        "segments": segment_summaries,
    }
