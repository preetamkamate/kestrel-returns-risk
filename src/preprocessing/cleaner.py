"""Data loading, leakage removal, deduplication, and anomaly cleaning for Kestrel Home."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CRM_MIGRATION_DATE,
    DATA_DIR,
    DEFAULT_PINCODE,
    LEAKAGE_COLUMNS,
    MODELS_DIR,
)


@dataclass
class CleaningReport:
    """Audit trail of data quality issues detected and handled during cleaning."""

    raw_rows: int
    deduplicated_rows: int
    duplicate_order_ids_removed: int
    reimported_partner_orders: int
    leakage_columns_dropped: list[str]
    default_pincode_rows: int
    order_value_scale_anomalies_fixed: int
    missing_customer_joins: int
    missing_product_joins: int
    missing_values_before: dict[str, int]
    post_crm_migration_rows: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_reference_tables(
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load products and customers tables, caching non-PII product catalog for inference."""
    products_path = data_dir / "products.csv"
    catalog_path = models_dir / "product_catalog.json"

    if products_path.exists():
        products_df = pd.read_csv(products_path)
        models_dir.mkdir(parents=True, exist_ok=True)
        products_df.to_json(catalog_path, orient="records", indent=2)
    elif catalog_path.exists():
        products_df = pd.read_json(catalog_path)
    else:
        raise FileNotFoundError(
            f"Missing products catalog at {products_path} and {catalog_path}."
        )

    customers_path = data_dir / "customers.csv"
    if not customers_path.exists():
        raise FileNotFoundError(f"Missing customers file at {customers_path}.")
    customers_df = pd.read_csv(customers_path)

    return products_df, customers_df


def load_product_catalog_only(
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> pd.DataFrame:
    """Load non-PII product catalog for single-order API inference without raw customer PII."""
    catalog_path = models_dir / "product_catalog.json"
    products_path = data_dir / "products.csv"
    if catalog_path.exists():
        return pd.read_json(catalog_path)
    if products_path.exists():
        products_df = pd.read_csv(products_path)
        models_dir.mkdir(parents=True, exist_ok=True)
        products_df.to_json(catalog_path, orient="records", indent=2)
        return products_df
    raise FileNotFoundError(
        f"Product catalog not found at {catalog_path} or {products_path}."
    )


def load_raw_assignment_data(
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all five tabular assignment CSVs, raising clear errors if any are missing."""
    required = [
        "train.csv",
        "test_unlabelled.csv",
        "customers.csv",
        "products.csv",
        "sample_submission.csv",
    ]
    missing = [name for name in required if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required assignment CSV files in {data_dir}: {', '.join(missing)}"
        )

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test_unlabelled.csv")
    customers_df = pd.read_csv(data_dir / "customers.csv")
    products_df = pd.read_csv(data_dir / "products.csv")
    sample_sub_df = pd.read_csv(data_dir / "sample_submission.csv")
    return train_df, test_df, customers_df, products_df, sample_sub_df


def _normalize_flag_yn(series: pd.Series, default: int = 0) -> pd.Series:
    """Convert Y/N or boolean-like values to binary 0/1."""
    mapped = (
        series.astype(str)
        .str.strip()
        .str.upper()
        .map({"Y": 1, "YES": 1, "TRUE": 1, "1": 1, "N": 0, "NO": 0, "FALSE": 0, "0": 0})
    )
    return mapped.fillna(default).astype(int)


def _normalize_pincode(series: pd.Series) -> pd.Series:
    """Normalize Indian postal pincodes to 6-character strings; preserve 000000 default."""
    cleaned = (
        series.fillna(DEFAULT_PINCODE)
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    cleaned = cleaned.where(cleaned.str.len() > 0, DEFAULT_PINCODE)
    return cleaned.str.zfill(6)


def clean_orders(
    orders_df: pd.DataFrame,
    products_df: pd.DataFrame,
    customers_df: pd.DataFrame | None = None,
    *,
    is_train: bool = True,
    deduplicate: bool = True,
) -> tuple[pd.DataFrame, pd.Series | None, CleaningReport]:
    """Clean raw order records, remove post-dispatch leakage, merge catalog/customer info.

    Parameters
    ----------
    orders_df:
        Raw order rows (train, test, or single-row API payload).
    products_df:
        Product catalog dataframe.
    customers_df:
        Optional customer dimension dataframe. When omitted (e.g., API payload with
        inline shield_member/city/state or unknown customer), safe defaults are used.
    is_train:
        If True, extracts `returned` target series and returns it separately.
    deduplicate:
        If True, deduplicates partner-outlet re-imports on `order_id` preferring `crm`.
    """
    df = orders_df.copy()
    raw_rows = len(df)
    missing_before = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().any()}

    # Extract target before stripping leakage columns
    target: pd.Series | None = None
    if is_train:
        if "returned" not in df.columns:
            raise ValueError("Training dataframe must include 'returned' column.")
        df["returned"] = pd.to_numeric(df["returned"], errors="coerce")
        df = df.dropna(subset=["returned"]).copy()
        df["returned"] = df["returned"].astype(int)

    # Identify orders duplicated across crm & partner_feed before deduplication
    if "order_id" in df.columns:
        dup_counts = df["order_id"].value_counts()
        reimported_ids = set(dup_counts[dup_counts > 1].index)
        df["is_reimported_order"] = df["order_id"].isin(reimported_ids).astype(int)
    else:
        reimported_ids = set()
        df["is_reimported_order"] = 0

    if deduplicate and "order_id" in df.columns:
        if "source" in df.columns:
            source_rank = (
                df["source"]
                .astype(str)
                .str.lower()
                .map({"crm": 0, "partner_feed": 1})
                .fillna(2)
            )
            df["_source_rank"] = source_rank
            df = df.sort_values(["order_id", "_source_rank"], kind="mergesort")
            df = df.drop(columns=["_source_rank"])
        df = df.drop_duplicates(subset=["order_id"], keep="first").reset_index(drop=True)

    dedup_rows = len(df)
    duplicates_removed = raw_rows - dedup_rows

    if is_train:
        target = df["returned"].astype(int).reset_index(drop=True)

    # Strictly strip post-dispatch leakage columns and target from feature dataframe
    leakage_dropped = [col for col in LEAKAGE_COLUMNS if col in df.columns]
    df = df.drop(columns=leakage_dropped, errors="ignore")

    # Join product catalog
    prod_cols = ["sku", "family", "model_name", "list_price_inr", "warranty_months", "launch_date"]
    prod_sub = products_df[prod_cols].drop_duplicates(subset=["sku"]).copy()
    df = df.merge(prod_sub, on="sku", how="left")
    missing_product_joins = int(df["list_price_inr"].isna().sum())

    # Join customer dimension if available and not already supplied inline
    if customers_df is not None and "customer_id" in df.columns:
        cust_cols = ["customer_id", "city", "state", "signup_date", "shield_member"]
        cust_sub = customers_df[cust_cols].drop_duplicates(subset=["customer_id"]).copy()
        # Preserve inline overrides if provided on API input
        overlap = [c for c in ["city", "state", "signup_date", "shield_member"] if c in df.columns]
        if overlap:
            df = df.merge(
                cust_sub.rename(columns={c: f"{c}_cust" for c in overlap}),
                on="customer_id",
                how="left",
            )
            for c in overlap:
                df[c] = df[c].where(df[c].notna(), df[f"{c}_cust"])
            df = df.drop(columns=[f"{c}_cust" for c in overlap])
        else:
            df = df.merge(cust_sub, on="customer_id", how="left")
        missing_customer_joins = int(df["signup_date"].isna().sum()) if "signup_date" in df.columns else 0
    else:
        for col, default in [
            ("city", "Unknown"),
            ("state", "Unknown"),
            ("signup_date", pd.NaT),
            ("shield_member", "N"),
        ]:
            if col not in df.columns:
                df[col] = default
        missing_customer_joins = 0

    # Parse timestamps (IST)
    df["order_placed_at_dt"] = pd.to_datetime(df.get("order_placed_at"), errors="coerce")
    df["signup_date_dt"] = pd.to_datetime(df.get("signup_date"), errors="coerce")
    df["launch_date_dt"] = pd.to_datetime(df.get("launch_date"), errors="coerce")

    # Clean numeric fields safely
    df["discount_pct"] = pd.to_numeric(df.get("discount_pct"), errors="coerce").fillna(0.0).clip(0.0, 100.0)
    df["qty"] = pd.to_numeric(df.get("qty"), errors="coerce").fillna(1.0).clip(lower=1.0)
    df["promised_delivery_days"] = pd.to_numeric(df.get("promised_delivery_days"), errors="coerce").clip(lower=0.0)
    df["customer_prior_orders"] = pd.to_numeric(df.get("customer_prior_orders"), errors="coerce").fillna(0.0).clip(lower=0.0)
    df["customer_prior_returns"] = pd.to_numeric(df.get("customer_prior_returns"), errors="coerce").fillna(0.0).clip(lower=0.0)
    df["customer_prior_returns"] = np.minimum(df["customer_prior_returns"], df["customer_prior_orders"])

    df["list_price_inr"] = pd.to_numeric(df.get("list_price_inr"), errors="coerce")
    df["warranty_months"] = pd.to_numeric(df.get("warranty_months"), errors="coerce").fillna(12.0)

    # Expected value based on catalog price, qty, and checkout discount
    raw_order_val = pd.to_numeric(df.get("order_value_inr"), errors="coerce")
    fallback_list_price = df["list_price_inr"].fillna(raw_order_val / df["qty"]).fillna(0.0)
    df["expected_order_value_inr"] = (
        fallback_list_price * df["qty"] * (1.0 - df["discount_pct"] / 100.0)
    ).clip(lower=1.0)

    # Detect and normalize payment-gateway 100x (paise-vs-rupee) anomalies on order_value_inr
    ratio = raw_order_val / df["expected_order_value_inr"]
    paise_mask = ratio.notna() & (ratio >= 50.0) & (ratio <= 150.0)
    anomalies_fixed = int(paise_mask.sum())

    cleaned_order_val = raw_order_val.copy()
    cleaned_order_val = np.where(paise_mask, raw_order_val / 100.0, cleaned_order_val)
    cleaned_order_val = pd.Series(cleaned_order_val, index=df.index).fillna(df["expected_order_value_inr"])
    cleaned_order_val = cleaned_order_val.clip(lower=0.0)

    df["order_value_inr_raw"] = raw_order_val.fillna(cleaned_order_val)
    df["order_value_inr"] = cleaned_order_val
    df["order_value_anomaly_flag"] = paise_mask.astype(int)

    # Normalize categorical & binary fields
    df["delivery_pincode"] = _normalize_pincode(df.get("delivery_pincode", pd.Series(DEFAULT_PINCODE, index=df.index)))
    df["is_default_pincode"] = (df["delivery_pincode"] == DEFAULT_PINCODE).astype(int)
    df["is_gift_bin"] = _normalize_flag_yn(df.get("is_gift", pd.Series("N", index=df.index)), default=0)
    df["shield_member_bin"] = _normalize_flag_yn(df.get("shield_member", pd.Series("N", index=df.index)), default=0)

    for cat_col, default_val in [
        ("sales_channel", "unknown"),
        ("payment_mode", "unknown"),
        ("source", "crm"),
        ("family", "Unknown"),
        ("city", "Unknown"),
        ("state", "Unknown"),
    ]:
        df[cat_col] = df.get(cat_col, pd.Series(default_val, index=df.index)).fillna(default_val).astype(str).str.strip()

    df["delivery_note"] = df.get("delivery_note", pd.Series("", index=df.index)).fillna("").astype(str)

    # CRM migration indicator (ops-policy §9: 1 Oct 2025 cutoff)
    migration_dt = pd.Timestamp(CRM_MIGRATION_DATE)
    df["is_post_crm_migration"] = (df["order_placed_at_dt"] >= migration_dt).fillna(True).astype(int)

    report = CleaningReport(
        raw_rows=raw_rows,
        deduplicated_rows=dedup_rows,
        duplicate_order_ids_removed=duplicates_removed,
        reimported_partner_orders=len(reimported_ids),
        leakage_columns_dropped=leakage_dropped,
        default_pincode_rows=int(df["is_default_pincode"].sum()),
        order_value_scale_anomalies_fixed=anomalies_fixed,
        missing_customer_joins=missing_customer_joins,
        missing_product_joins=missing_product_joins,
        missing_values_before=missing_before,
        post_crm_migration_rows=int(df["is_post_crm_migration"].sum()),
    )

    return df.reset_index(drop=True), target, report
