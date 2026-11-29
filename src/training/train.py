"""Chronological training, hyperparameter tuning, model comparison, and artifact persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

from src.config import (
    DATA_DIR,
    EVALUATION_REPORT_PATH,
    EVIDENCE_DIR,
    FINANCIAL_REPORT_PATH,
    MODEL_BUNDLE_PATH,
    MODEL_METADATA_PATH,
    MODELS_DIR,
)
from src.evaluation.metrics import (
    compute_error_analysis,
    evaluate_predictions,
    find_optimal_f1_threshold,
)
from src.features.engineering import build_preprocessor, engineer_features
from src.financial.policy_analysis import simulate_decision_strategies
from src.preprocessing.cleaner import clean_orders, load_raw_assignment_data


def chronological_split(
    df: pd.DataFrame,
    y: pd.Series,
    val_fraction: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict[str, str]]:
    """Sort orders chronologically by order_placed_at and split without time leakage."""
    if not (0.05 <= val_fraction <= 0.45):
        raise ValueError("val_fraction must be between 0.05 and 0.45.")

    work = df.copy()
    work["_target"] = y.to_numpy(dtype=int)
    work = work.sort_values(["order_placed_at_dt", "order_id"], kind="mergesort").reset_index(drop=True)

    split_idx = int(len(work) * (1.0 - val_fraction))
    split_idx = max(1, min(split_idx, len(work) - 1))

    train_part = work.iloc[:split_idx].copy()
    val_part = work.iloc[split_idx:].copy()

    y_train = train_part.pop("_target").astype(int).reset_index(drop=True)
    y_val = val_part.pop("_target").astype(int).reset_index(drop=True)

    meta = {
        "train_start": str(train_part["order_placed_at_dt"].min()),
        "train_end": str(train_part["order_placed_at_dt"].max()),
        "val_start": str(val_part["order_placed_at_dt"].min()),
        "val_end": str(val_part["order_placed_at_dt"].max()),
        "train_rows": int(len(train_part)),
        "val_rows": int(len(val_part)),
    }
    return train_part.reset_index(drop=True), val_part.reset_index(drop=True), y_train, y_val, meta


def _build_eda_summary(df: pd.DataFrame, y: pd.Series, cleaning_dict: dict[str, Any]) -> dict[str, Any]:
    """Compute historical return trends and segment statistics from cleaned historical orders."""
    work = df.copy()
    work["returned"] = y.to_numpy(dtype=int)
    work["year_month"] = work["order_placed_at_dt"].dt.to_period("M").astype(str)

    monthly_trend = []
    for ym, grp in work.groupby("year_month"):
        monthly_trend.append(
            {
                "month": str(ym),
                "orders": int(len(grp)),
                "returns": int(grp["returned"].sum()),
                "return_rate": round(float(grp["returned"].mean()), 4),
            }
        )
    monthly_trend = sorted(monthly_trend, key=lambda r: r["month"])

    breakdowns: dict[str, list[dict[str, Any]]] = {}
    for col in ["sales_channel", "payment_mode", "family", "source"]:
        if col in work.columns:
            rows = []
            for val, grp in work.groupby(col):
                rows.append(
                    {
                        "label": str(val),
                        "orders": int(len(grp)),
                        "return_rate": round(float(grp["returned"].mean()), 4),
                    }
                )
            breakdowns[col] = sorted(rows, key=lambda r: r["return_rate"], reverse=True)

    shield_rows = []
    for val, grp in work.groupby("shield_member_bin"):
        shield_rows.append(
            {
                "label": "Shield Member" if int(val) == 1 else "Non-Shield",
                "orders": int(len(grp)),
                "return_rate": round(float(grp["returned"].mean()), 4),
            }
        )
    breakdowns["shield_member"] = shield_rows

    return {
        "total_historical_orders_dedup": int(len(work)),
        "overall_return_rate": round(float(work["returned"].mean()), 4),
        "total_returns": int(work["returned"].sum()),
        "cleaning_report": cleaning_dict,
        "monthly_trend": monthly_trend,
        "segment_breakdowns": breakdowns,
    }


def _extract_feature_importances(model: Any, feature_names: list[str]) -> list[dict[str, Any]]:
    """Extract normalized global feature importances from linear, tree, or calibrated models."""
    base = model
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        base = model.calibrated_classifiers_[0].estimator

    importances: np.ndarray | None = None
    if hasattr(base, "feature_importances_"):
        importances = np.asarray(base.feature_importances_, dtype=float)
    elif hasattr(base, "coef_"):
        importances = np.abs(np.asarray(base.coef_, dtype=float).ravel())

    if importances is None or len(importances) != len(feature_names):
        return []

    total = float(np.sum(importances))
    if total > 0:
        importances = importances / total

    paired = [
        {"feature": str(name), "importance": round(float(imp), 6)}
        for name, imp in zip(feature_names, importances)
    ]
    return sorted(paired, key=lambda item: item["importance"], reverse=True)


def _tune_and_fit_candidates(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    random_state: int = 42,
) -> tuple[str, Any, dict[str, Any], dict[str, dict[str, Any]], np.ndarray]:
    """Tune and compare Logistic Regression, Random Forest, and XGBoost chronologically."""
    # Inner chronological split (80/20 of training data) for hyperparameter selection
    inner_idx = max(1, min(int(len(X_tr) * 0.8), len(X_tr) - 1))
    X_in_tr, X_in_dev = X_tr[:inner_idx], X_tr[inner_idx:]
    y_in_tr, y_in_dev = y_tr[:inner_idx], y_tr[inner_idx:]

    pos_count = max(1, int(np.sum(y_tr == 1)))
    neg_count = max(1, int(np.sum(y_tr == 0)))
    scale_pos_weight = neg_count / pos_count

    inner_pos = max(1, int(np.sum(y_in_tr == 1)))
    inner_neg = max(1, int(np.sum(y_in_tr == 0)))
    inner_spw = inner_neg / inner_pos

    # 1. Logistic Regression tuning (compare balanced vs unweighted calibrated log-odds)
    best_lr_cfg: dict[str, Any] = {"C": 0.1, "class_weight": None}
    best_lr_pr = -1.0
    for cw in [None, "balanced"]:
        for c_val in [0.05, 0.1, 0.5, 1.0]:
            clf = LogisticRegression(
                C=c_val,
                class_weight=cw,
                max_iter=1000,
                random_state=random_state,
            )
            clf.fit(X_in_tr, y_in_tr)
            prob_dev = clf.predict_proba(X_in_dev)[:, 1]
            score = evaluate_predictions(y_in_dev, prob_dev)["pr_auc"]
            if score > best_lr_pr:
                best_lr_pr = score
                best_lr_cfg = {"C": c_val, "class_weight": cw}

    lr_model = LogisticRegression(
        C=best_lr_cfg["C"],
        class_weight=best_lr_cfg["class_weight"],
        max_iter=1000,
        random_state=random_state,
    )
    lr_model.fit(X_tr, y_tr)

    # 2. Random Forest tuning
    best_rf_cfg = {"max_depth": 10, "min_samples_leaf": 10}
    best_rf_pr = -1.0
    for max_d in [8, 12, 18]:
        for min_leaf in [5, 15]:
            clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=max_d,
                min_samples_leaf=min_leaf,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            )
            clf.fit(X_in_tr, y_in_tr)
            prob_dev = clf.predict_proba(X_in_dev)[:, 1]
            score = evaluate_predictions(y_in_dev, prob_dev)["pr_auc"]
            if score > best_rf_pr:
                best_rf_pr = score
                best_rf_cfg = {"max_depth": max_d, "min_samples_leaf": min_leaf}

    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=best_rf_cfg["max_depth"],
        min_samples_leaf=best_rf_cfg["min_samples_leaf"],
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    rf_model.fit(X_tr, y_tr)

    # 3. XGBoost tuning (compare natural-prior vs weighted)
    best_xgb_cfg: dict[str, Any] = {
        "max_depth": 3,
        "learning_rate": 0.04,
        "n_estimators": 200,
        "scale_pos_weight": 1.0,
    }
    best_xgb_pr = -1.0
    for spw_factor in [1.0, inner_spw]:
        for max_d in [3, 5]:
            for lr_val in [0.04, 0.08]:
                for n_est in [200, 350]:
                    clf = XGBClassifier(
                        n_estimators=n_est,
                        max_depth=max_d,
                        learning_rate=lr_val,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=2.0,
                        scale_pos_weight=spw_factor,
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=-1,
                    )
                    clf.fit(X_in_tr, y_in_tr)
                    prob_dev = clf.predict_proba(X_in_dev)[:, 1]
                    score = evaluate_predictions(y_in_dev, prob_dev)["pr_auc"]
                    if score > best_xgb_pr:
                        best_xgb_pr = score
                        best_xgb_cfg = {
                            "max_depth": max_d,
                            "learning_rate": lr_val,
                            "n_estimators": n_est,
                            "scale_pos_weight": 1.0 if spw_factor == 1.0 else round(scale_pos_weight, 3),
                        }

    xgb_model = XGBClassifier(
        n_estimators=best_xgb_cfg["n_estimators"],
        max_depth=best_xgb_cfg["max_depth"],
        learning_rate=best_xgb_cfg["learning_rate"],
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        scale_pos_weight=best_xgb_cfg["scale_pos_weight"],
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    xgb_model.fit(X_tr, y_tr)

    candidates: dict[str, tuple[Any, dict[str, Any]]] = {
        "logistic_regression": (lr_model, best_lr_cfg),
        "random_forest": (rf_model, {"n_estimators": 300, **best_rf_cfg, "class_weight": "balanced_subsample"}),
        "xgboost": (xgb_model, best_xgb_cfg),
    }

    # Evaluate all raw candidates on the outer chronological validation set
    comparison: dict[str, dict[str, Any]] = {}
    raw_val_probs: dict[str, np.ndarray] = {}
    for name, (model_obj, params) in candidates.items():
        val_prob = model_obj.predict_proba(X_val)[:, 1]
        opt_thresh = find_optimal_f1_threshold(y_val, val_prob)
        metrics_05 = evaluate_predictions(y_val, val_prob, threshold=0.5)
        metrics_opt = evaluate_predictions(y_val, val_prob, threshold=opt_thresh)
        comparison[name] = {
            "params": params,
            "metrics_at_0_5": metrics_05,
            "metrics_at_optimal_f1": metrics_opt,
        }
        raw_val_probs[name] = val_prob

    # Check chronological probability calibration on the winning base model
    best_base_name = max(
        comparison.keys(),
        key=lambda k: (
            comparison[k]["metrics_at_0_5"]["pr_auc"],
            comparison[k]["metrics_at_0_5"]["roc_auc"],
        ),
    )
    best_base_model, best_base_params = candidates[best_base_name]
    best_val_prob = raw_val_probs[best_base_name]
    selected_name = best_base_name
    selected_model: Any = best_base_model
    selected_params = best_base_params

    # Try sigmoid calibration via TimeSeriesSplit inside training data ONLY
    if len(X_tr) >= 150 and len(np.unique(y_tr)) > 1:
        try:
            cal_clf = CalibratedClassifierCV(
                estimator=_clone_candidate(best_base_name, best_base_params, random_state),
                method="sigmoid",
                cv=TimeSeriesSplit(n_splits=3),
            )
            cal_clf.fit(X_tr, y_tr)
            cal_prob = cal_clf.predict_proba(X_val)[:, 1]
            cal_opt = find_optimal_f1_threshold(y_val, cal_prob)
            cal_metrics_05 = evaluate_predictions(y_val, cal_prob, threshold=0.5)
            cal_metrics_opt = evaluate_predictions(y_val, cal_prob, threshold=cal_opt)
            comparison[f"{best_base_name}_calibrated_sigmoid"] = {
                "params": {**best_base_params, "calibration": "sigmoid (TimeSeriesSplit)"},
                "metrics_at_0_5": cal_metrics_05,
                "metrics_at_optimal_f1": cal_metrics_opt,
            }
            base_brier = comparison[best_base_name]["metrics_at_0_5"]["brier_score"]
            base_pr = comparison[best_base_name]["metrics_at_0_5"]["pr_auc"]
            if cal_metrics_05["brier_score"] < base_brier and cal_metrics_05["pr_auc"] >= base_pr - 0.005:
                selected_name = f"{best_base_name}_calibrated_sigmoid"
                selected_model = cal_clf
                selected_params = {**best_base_params, "calibration": "sigmoid (TimeSeriesSplit)"}
                best_val_prob = cal_prob
        except Exception:
            pass

    return selected_name, selected_model, selected_params, comparison, best_val_prob


def _clone_candidate(name: str, params: dict[str, Any], random_state: int) -> Any:
    """Create a fresh unfitted estimator matching a candidate configuration."""
    if name == "logistic_regression":
        return LogisticRegression(
            C=params["C"],
            class_weight=params.get("class_weight"),
            max_iter=1000,
            random_state=random_state,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", 300),
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
    return XGBClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        scale_pos_weight=params["scale_pos_weight"],
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )


def run_training_pipeline(
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    evidence_dir: Path = EVIDENCE_DIR,
    val_fraction: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute end-to-end chronological training, validation, financial simulation, and export."""
    train_raw, _, customers_df, products_df, _ = load_raw_assignment_data(data_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    # Save non-PII product catalog for standalone API inference
    products_df.to_json(models_dir / "product_catalog.json", orient="records", indent=2)

    cleaned_df, y_all, cleaning_report = clean_orders(
        train_raw, products_df, customers_df, is_train=True, deduplicate=True
    )
    assert y_all is not None
    feat_df = engineer_features(cleaned_df)

    eda_summary = _build_eda_summary(feat_df, y_all, cleaning_report.to_dict())
    (evidence_dir / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2))

    # Chronological train/validation split
    train_df, val_df, y_train, y_val, split_meta = chronological_split(
        feat_df, y_all, val_fraction=val_fraction
    )

    # Fit preprocessor strictly on training split ONLY
    preprocessor = build_preprocessor(include_text_tfidf=True, max_tfidf_features=40)
    X_tr = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)
    feature_names = [str(n) for n in preprocessor.get_feature_names_out()]

    selected_name, selected_model, selected_params, comparison, val_probs = _tune_and_fit_candidates(
        X_tr, y_train.to_numpy(), X_val, y_val.to_numpy(), random_state=random_state
    )

    opt_thresh = find_optimal_f1_threshold(y_val.to_numpy(), val_probs)
    val_metrics_05 = evaluate_predictions(y_val.to_numpy(), val_probs, threshold=0.5)
    val_metrics_opt = evaluate_predictions(y_val.to_numpy(), val_probs, threshold=opt_thresh)
    error_analysis = compute_error_analysis(val_df, y_val.to_numpy(), val_probs, threshold=opt_thresh)
    financial_analysis = simulate_decision_strategies(val_df, y_val.to_numpy(), val_probs)

    # Extract importances from the chronologically validated model
    val_importances = _extract_feature_importances(selected_model, feature_names)

    # Refit winning architecture on 100% of historical orders for production scoring of future orders
    # while preserving honest chronological validation metrics above.
    full_sorted = feat_df.copy()
    full_sorted["_y"] = y_all.to_numpy(dtype=int)
    full_sorted = full_sorted.sort_values(["order_placed_at_dt", "order_id"], kind="mergesort").reset_index(drop=True)
    y_full = full_sorted.pop("_y").to_numpy(dtype=int)

    prod_preprocessor = build_preprocessor(include_text_tfidf=True, max_tfidf_features=40)
    X_full = prod_preprocessor.fit_transform(full_sorted)
    prod_feature_names = [str(n) for n in prod_preprocessor.get_feature_names_out()]

    base_key = selected_name.replace("_calibrated_sigmoid", "")
    full_spw = max(1, int(np.sum(y_full == 0))) / max(1, int(np.sum(y_full == 1)))
    prod_params = dict(selected_params)
    if base_key == "xgboost" and float(prod_params.get("scale_pos_weight", 1.0)) > 1.0:
        prod_params["scale_pos_weight"] = full_spw

    if selected_name.endswith("_calibrated_sigmoid"):
        prod_model: Any = CalibratedClassifierCV(
            estimator=_clone_candidate(base_key, prod_params, random_state),
            method="sigmoid",
            cv=TimeSeriesSplit(n_splits=3),
        )
        prod_model.fit(X_full, y_full)
    else:
        prod_model = _clone_candidate(base_key, prod_params, random_state)
        prod_model.fit(X_full, y_full)

    rec_thresholds = financial_analysis["recommended_thresholds"]
    bundle = {
        "model_name": selected_name,
        "base_model_type": base_key,
        "preprocessor": prod_preprocessor,
        "model": prod_model,
        "feature_names": prod_feature_names,
        "global_feature_importances": _extract_feature_importances(prod_model, prod_feature_names) or val_importances,
        "thresholds": {
            "medium_risk_call": rec_thresholds["medium_risk_call_threshold"],
            "high_risk_hold": rec_thresholds["high_risk_hold_threshold"],
            "optimal_f1": opt_thresh,
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, models_dir / "model_bundle.joblib")

    evaluation_report = {
        "generated_at_utc": bundle["trained_at_utc"],
        "validation_strategy": (
            f"Chronological holdout: earliest {int((1 - val_fraction) * 100)}% used for training, "
            f"latest {int(val_fraction * 100)}% held out as unseen validation period. "
            "No random shuffling across time; preprocessor and TF-IDF fit strictly on training split."
        ),
        "split_metadata": split_meta,
        "selected_model": selected_name,
        "selected_params": selected_params,
        "selected_validation_metrics_at_0_5": val_metrics_05,
        "selected_validation_metrics_at_optimal_f1": val_metrics_opt,
        "model_comparison": comparison,
        "top_features_validation": val_importances[:20],
        "error_analysis": error_analysis,
        "hidden_test_note": (
            "Validation metrics reflect unseen historical orders in the holdout period. "
            "Actual hidden test performance on test_unlabelled.csv is unlabelled and may shift if "
            "product mix, promotional pricing, or post-migration CRM behaviour diverges."
        ),
    }

    (evidence_dir / "evaluation_report.json").write_text(json.dumps(evaluation_report, indent=2))
    (evidence_dir / "financial_analysis.json").write_text(json.dumps(financial_analysis, indent=2))

    metadata = {
        "model_name": selected_name,
        "base_model_type": base_key,
        "trained_at_utc": bundle["trained_at_utc"],
        "feature_count": len(prod_feature_names),
        "thresholds": bundle["thresholds"],
        "validation_roc_auc": val_metrics_05["roc_auc"],
        "validation_pr_auc": val_metrics_05["pr_auc"],
        "validation_accuracy_at_optimal_f1": val_metrics_opt["accuracy"],
        "validation_f1_at_optimal_f1": val_metrics_opt["f1_score"],
    }
    (models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    return {
        "evaluation_report": evaluation_report,
        "financial_analysis": financial_analysis,
        "eda_summary": eda_summary,
        "metadata": metadata,
    }
