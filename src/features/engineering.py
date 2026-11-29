"""Leakage-free pre-dispatch feature engineering for Kestrel Home orders."""

from __future__ import annotations

import re
from typing import Final

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CONTINUOUS_FEATURES: Final[list[str]] = [
    "discount_pct",
    "qty",
    "order_value_inr",
    "log_order_value",
    "list_price_inr",
    "expected_order_value_inr",
    "price_ratio_vs_expected",
    "discount_amount_inr",
    "unit_price_inr",
    "promised_delivery_days",
    "warranty_months",
    "product_age_days",
    "customer_tenure_days",
    "customer_prior_orders",
    "customer_prior_returns",
    "customer_prior_return_rate_smoothed",
    "order_hour",
    "order_dayofweek",
    "order_month",
    "note_length",
    "note_word_count",
]

BINARY_FEATURES: Final[list[str]] = [
    "is_first_time_buyer",
    "has_prior_return",
    "is_gift_bin",
    "shield_member_bin",
    "is_default_pincode",
    "is_reimported_order",
    "order_value_anomaly_flag",
    "is_post_crm_migration",
    "is_cod",
    "is_cod_high_value",
    "is_partner_outlet",
    "is_marketplace",
    "is_high_discount",
    "is_express_promise",
    "is_slow_promise",
    "non_shield_cod",
    "shield_repeat_buyer",
    "is_weekend",
    "is_festive_q4",
    "is_night_order",
    "has_delivery_note",
    "note_mentions_call",
    "note_mentions_urgent",
    "note_mentions_gift",
    "note_mentions_address",
    "note_mentions_doubt_or_exchange",
    "note_mentions_install_or_demo",
]

NUMERIC_FEATURES: Final[list[str]] = CONTINUOUS_FEATURES + BINARY_FEATURES

CATEGORICAL_FEATURES: Final[list[str]] = [
    "sales_channel",
    "payment_mode",
    "source",
    "sku",
    "family",
    "product_tier",
    "city",
    "state",
    "pincode_region",
]

TEXT_FEATURE: Final[str] = "delivery_note"

_RE_CALL = re.compile(r"\b(?:call|phone|ring|confirm|before delivery|contact)\b", re.I)
_RE_URGENT = re.compile(r"\b(?:urgent|asap|fast|today|tomorrow|quick|hurry)\b", re.I)
_RE_GIFT = re.compile(r"\b(?:gift|birthday|wedding|anniversary|surprise|wrap)\b", re.I)
_RE_ADDRESS = re.compile(r"\b(?:address|landmark|gate|floor|pin|wrong|shift|relocat|near)\b", re.I)
_RE_DOUBT = re.compile(r"\b(?:size|fit|cancel|exchange|return|check|open|test|doubt|compatible|volt|watt)\b", re.I)
_RE_INSTALL = re.compile(r"\b(?:install|demo|technician|plumber|mount|setup|wall)\b", re.I)


def _extract_product_tier(model_name_series: pd.Series) -> pd.Series:
    """Parse Lite / Pro / Max tier from product model name."""
    s = model_name_series.fillna("").astype(str).str.lower()
    return np.select(
        [s.str.contains("max"), s.str.contains("pro"), s.str.contains("lite")],
        ["Max", "Pro", "Lite"],
        default="Standard",
    )


def engineer_features(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Create purely pre-dispatch features from a cleaned order dataframe.

    Every feature computed here depends solely on attributes known BEFORE dispatch.
    """
    df = cleaned_df.copy()

    # Pricing and discount relationships
    df["list_price_inr"] = df["list_price_inr"].fillna(df["order_value_inr"]).clip(lower=1.0)
    df["log_order_value"] = np.log1p(df["order_value_inr"].clip(lower=0.0))
    df["price_ratio_vs_expected"] = (
        df["order_value_inr"] / df["expected_order_value_inr"].clip(lower=1.0)
    ).clip(0.0, 10.0)
    df["discount_amount_inr"] = (df["list_price_inr"] * df["qty"] - df["order_value_inr"]).clip(lower=0.0)
    df["unit_price_inr"] = (df["order_value_inr"] / df["qty"].clip(lower=1.0)).clip(lower=0.0)

    # Customer pre-order history (empirical Bayes smoothed return rate: prior ~ 0.5 / 3.0)
    prior_orders = df["customer_prior_orders"].clip(lower=0.0)
    prior_returns = np.minimum(df["customer_prior_returns"].clip(lower=0.0), prior_orders)
    df["customer_prior_return_rate_smoothed"] = (prior_returns + 0.5) / (prior_orders + 3.0)
    df["is_first_time_buyer"] = (prior_orders == 0).astype(int)
    df["has_prior_return"] = (prior_returns > 0).astype(int)

    # Product & customer age relative to order placement timestamp
    order_dt = df["order_placed_at_dt"]
    df["product_age_days"] = (
        (order_dt - df["launch_date_dt"]).dt.total_seconds().div(86400.0).clip(lower=0.0)
    )
    df["customer_tenure_days"] = (
        (order_dt - df["signup_date_dt"]).dt.total_seconds().div(86400.0).clip(lower=0.0)
    )

    # Channel & payment interactions
    payment_lower = df["payment_mode"].str.lower()
    channel_lower = df["sales_channel"].str.lower()
    df["is_cod"] = (payment_lower == "cod").astype(int)
    df["is_cod_high_value"] = ((df["is_cod"] == 1) & (df["order_value_inr"] >= 8000.0)).astype(int)
    df["is_partner_outlet"] = (channel_lower == "partner_outlet").astype(int)
    df["is_marketplace"] = (channel_lower == "marketplace").astype(int)
    df["is_high_discount"] = (df["discount_pct"] >= 20.0).astype(int)
    df["is_express_promise"] = (df["promised_delivery_days"] <= 2.0).astype(int)
    df["is_slow_promise"] = (df["promised_delivery_days"] >= 6.0).astype(int)
    df["non_shield_cod"] = ((df["shield_member_bin"] == 0) & (df["is_cod"] == 1)).astype(int)
    df["shield_repeat_buyer"] = ((df["shield_member_bin"] == 1) & (prior_orders >= 1)).astype(int)

    # Temporal features (fallback to neutral defaults when timestamp is absent)
    df["order_hour"] = order_dt.dt.hour.fillna(12).astype(int)
    df["order_dayofweek"] = order_dt.dt.day_of_week.fillna(2).astype(int)
    df["order_month"] = order_dt.dt.month.fillna(6).astype(int)
    df["is_weekend"] = df["order_dayofweek"].isin([5, 6]).astype(int)
    df["is_festive_q4"] = df["order_month"].isin([10, 11]).astype(int)
    df["is_night_order"] = ((df["order_hour"] < 6) | (df["order_hour"] >= 22)).astype(int)

    # Geography & product tier
    df["product_tier"] = _extract_product_tier(df.get("model_name", pd.Series("", index=df.index)))
    df["pincode_region"] = np.where(
        df["is_default_pincode"] == 1,
        "DEFAULT_0",
        df["delivery_pincode"].str.slice(0, 1).fillna("0"),
    )

    # Free-text delivery note engineering
    notes = df["delivery_note"].fillna("").astype(str).str.strip()
    df["delivery_note"] = notes
    df["has_delivery_note"] = (notes.str.len() > 0).astype(int)
    df["note_length"] = notes.str.len().astype(int)
    df["note_word_count"] = notes.str.split().str.len().fillna(0).astype(int)
    df["note_mentions_call"] = notes.str.contains(_RE_CALL).astype(int)
    df["note_mentions_urgent"] = notes.str.contains(_RE_URGENT).astype(int)
    df["note_mentions_gift"] = notes.str.contains(_RE_GIFT).astype(int)
    df["note_mentions_address"] = notes.str.contains(_RE_ADDRESS).astype(int)
    df["note_mentions_doubt_or_exchange"] = notes.str.contains(_RE_DOUBT).astype(int)
    df["note_mentions_install_or_demo"] = notes.str.contains(_RE_INSTALL).astype(int)

    return df


def build_preprocessor(include_text_tfidf: bool = True, max_tfidf_features: int = 40) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer that will be fit strictly on training data."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    binary_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers: list[tuple[str, object, object]] = [
        ("num", numeric_pipe, CONTINUOUS_FEATURES),
        ("bin", binary_pipe, BINARY_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ]

    if include_text_tfidf:
        text_pipe = TfidfVectorizer(
            max_features=max_tfidf_features,
            ngram_range=(1, 2),
            min_df=2,
            stop_words="english",
            sublinear_tf=True,
        )
        transformers.append(("txt", text_pipe, TEXT_FEATURE))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )
