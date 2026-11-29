"""Unit tests for data cleaning, deduplication, anomaly handling, and leakage prevention."""

from __future__ import annotations

import pandas as pd

from src.config import LEAKAGE_COLUMNS
from src.features.engineering import engineer_features
from src.preprocessing.cleaner import clean_orders, load_raw_assignment_data


def test_leakage_columns_stripped_and_duplicates_removed(isolated_pipeline_dirs):
    train_raw, _, customers_df, products_df, _ = load_raw_assignment_data(
        isolated_pipeline_dirs["data_dir"]
    )
    cleaned_df, y, report = clean_orders(
        train_raw, products_df, customers_df, is_train=True, deduplicate=True
    )
    assert y is not None
    assert len(cleaned_df) == len(y)
    assert report.duplicate_order_ids_removed == 5
    assert report.reimported_partner_orders == 5

    for leak_col in LEAKAGE_COLUMNS:
        assert leak_col not in cleaned_df.columns

    feat_df = engineer_features(cleaned_df)
    for leak_col in LEAKAGE_COLUMNS:
        assert leak_col not in feat_df.columns


def test_october_gateway_paise_anomaly_and_default_pincode_handled(isolated_pipeline_dirs):
    train_raw, _, customers_df, products_df, _ = load_raw_assignment_data(
        isolated_pipeline_dirs["data_dir"]
    )
    cleaned_df, _, report = clean_orders(
        train_raw, products_df, customers_df, is_train=True, deduplicate=True
    )
    assert report.order_value_scale_anomalies_fixed > 0
    assert report.default_pincode_rows > 0

    # Normalized October order values should be close to expected list price * qty * (1 - disc)
    oct_rows = cleaned_df[cleaned_df["order_placed_at_dt"].dt.month == 10]
    ratios = oct_rows["order_value_inr"] / oct_rows["expected_order_value_inr"]
    assert (ratios < 5.0).all()

    feat_df = engineer_features(cleaned_df)
    assert "DEFAULT_0" in set(feat_df["pincode_region"])
