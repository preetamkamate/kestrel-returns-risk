"""Tests for chronological splitting, model training, metrics, and predictions.csv validation."""

from __future__ import annotations

import joblib
import pandas as pd
import pytest

from src.config import LEAKAGE_COLUMNS
from src.prediction.predict import run_batch_prediction, validate_predictions_csv
from src.training.train import chronological_split, run_training_pipeline
from src.preprocessing.cleaner import clean_orders, load_raw_assignment_data


def test_chronological_split_strict_time_order(isolated_pipeline_dirs):
    train_raw, _, customers_df, products_df, _ = load_raw_assignment_data(
        isolated_pipeline_dirs["data_dir"]
    )
    cleaned_df, y, _ = clean_orders(train_raw, products_df, customers_df, is_train=True)
    assert y is not None
    tr_df, val_df, y_tr, y_val, meta = chronological_split(cleaned_df, y, val_fraction=0.20)
    assert len(tr_df) + len(val_df) == len(cleaned_df)
    assert len(tr_df) == len(y_tr)
    assert len(val_df) == len(y_val)
    assert tr_df["order_placed_at_dt"].max() <= val_df["order_placed_at_dt"].min()
    assert meta["train_rows"] == len(tr_df)


def test_training_and_predictions_csv_end_to_end(isolated_pipeline_dirs):
    data_dir = isolated_pipeline_dirs["data_dir"]
    models_dir = isolated_pipeline_dirs["models_dir"]
    evidence_dir = isolated_pipeline_dirs["evidence_dir"]
    pred_path = isolated_pipeline_dirs["predictions_path"]

    train_out = run_training_pipeline(
        data_dir=data_dir,
        models_dir=models_dir,
        evidence_dir=evidence_dir,
        val_fraction=0.20,
        random_state=42,
    )
    assert (models_dir / "model_bundle.joblib").exists()
    assert (evidence_dir / "evaluation_report.json").exists()
    assert (evidence_dir / "financial_analysis.json").exists()

    # Verify zero leakage columns in trained feature names
    bundle = joblib.load(models_dir / "model_bundle.joblib")
    for fname in bundle["feature_names"]:
        for leak in LEAKAGE_COLUMNS:
            assert leak not in fname

    # Verify all required metrics exist
    m05 = train_out["evaluation_report"]["selected_validation_metrics_at_0_5"]
    for key in ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "confusion_matrix", "brier_score", "ece", "fpr", "fnr"]:
        assert key in m05

    pred_out = run_batch_prediction(
        data_dir=data_dir,
        model_bundle_path=models_dir / "model_bundle.joblib",
        output_csv_path=pred_path,
        dashboard_summary_path=evidence_dir / "scored_orders_summary.json",
    )
    assert pred_path.exists()
    assert pred_out["predictions_count"] == 25

    preds_df = pd.read_csv(pred_path)
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv")
    validate_predictions_csv(preds_df, sample_sub)


def test_validate_predictions_csv_rejects_bad_outputs():
    sample = pd.DataFrame({"order_id": ["O1", "O2"], "score": [0.0, 0.0]})

    # Out-of-bounds score
    bad_bounds = pd.DataFrame({"order_id": ["O1", "O2"], "score": [0.2, 1.5]})
    with pytest.raises(ValueError, match="must lie in"):
        validate_predictions_csv(bad_bounds, sample)

    # Duplicate order_id
    bad_dup = pd.DataFrame({"order_id": ["O1", "O1"], "score": [0.2, 0.4]})
    with pytest.raises(ValueError, match="duplicate"):
        validate_predictions_csv(bad_dup, sample)

    # Wrong row count
    bad_len = pd.DataFrame({"order_id": ["O1"], "score": [0.2]})
    with pytest.raises(ValueError, match="Row count"):
        validate_predictions_csv(bad_len, sample)
