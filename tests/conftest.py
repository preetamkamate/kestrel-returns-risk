"""Shared pytest fixtures using isolated tmp_path directories (never mutating repo outputs)."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from src.config import DATA_DIR


@pytest.fixture()
def isolated_pipeline_dirs(tmp_path: Path) -> dict[str, Path]:
    """Create isolated data/models/evidence/output directories with real catalog & unit test fixtures."""
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    evidence_dir = tmp_path / "evidence"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    # Load real products.csv and customers.csv from data/raw if present
    products_src = DATA_DIR / "products.csv"
    customers_src = DATA_DIR / "customers.csv"
    shutil.copy(products_src, data_dir / "products.csv")
    shutil.copy(customers_src, data_dir / "customers.csv")

    products_df = pd.read_csv(products_src)
    customers_df = pd.read_csv(customers_src).head(40)

    rng = np.random.default_rng(42)
    n_train = 220
    dates = pd.date_range("2025-05-01", periods=n_train, freq="1D")
    skus = rng.choice(products_df["sku"].tolist(), size=n_train)
    sku_prices = products_df.set_index("sku")["list_price_inr"].to_dict()
    channels = rng.choice(["app", "web", "marketplace", "partner_outlet"], size=n_train)
    payments = rng.choice(["prepaid_upi", "prepaid_card", "cod", "emi"], size=n_train)
    discounts = rng.choice([0, 5, 10, 20, 30], size=n_train)
    qtys = rng.choice([1, 1, 1, 2], size=n_train)
    prior_orders = rng.integers(0, 6, size=n_train)
    prior_returns = np.array([rng.integers(0, p + 1) for p in prior_orders])

    # Include known edge cases: October 100x gateway scale, 000000 default pincode, leakage cols
    order_vals = [
        round(sku_prices[s] * q * (1 - d / 100.0), 2)
        for s, q, d in zip(skus, qtys, discounts)
    ]
    for i in range(n_train):
        if dates[i].month == 10:
            order_vals[i] = order_vals[i] * 100.0  # simulate paise bug

    pincodes = [
        "000000" if ch == "partner_outlet" and i % 2 == 0 else "560001"
        for i, ch in enumerate(channels)
    ]
    # Construct deterministic signal + noise for unit testing pipeline mechanics
    logit = (
        -1.6
        + 1.1 * (payments == "cod")
        + 0.8 * (prior_returns > 0)
        + 0.04 * discounts
        + 0.4 * (np.array(pincodes) == "000000")
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    returned = (rng.random(n_train) < prob).astype(int)

    train_df = pd.DataFrame(
        {
            "order_id": [f"ORD-{1000 + i}" for i in range(n_train)],
            "order_placed_at": [d.strftime("%Y-%m-%d %H:%M:%S") for d in dates],
            "customer_id": rng.choice(customers_df["customer_id"].tolist(), size=n_train),
            "sku": skus,
            "sales_channel": channels,
            "payment_mode": payments,
            "discount_pct": discounts,
            "qty": qtys,
            "order_value_inr": order_vals,
            "promised_delivery_days": rng.integers(2, 8, size=n_train),
            "delivery_pincode": pincodes,
            "is_gift": rng.choice(["Y", "N"], size=n_train, p=[0.1, 0.9]),
            "customer_prior_orders": prior_orders,
            "customer_prior_returns": prior_returns,
            "delivery_note": [
                "Call before delivery" if i % 4 == 0 else ("Check installation size" if i % 7 == 0 else "")
                for i in range(n_train)
            ],
            "last_service_event_type": [
                "REVERSE_PICKUP" if r == 1 else "INSTALL_DONE" for r in returned
            ],
            "pickup_scheduled_at": [
                "2026-01-10 10:00:00" if r == 1 else "" for r in returned
            ],
            "source": [
                "crm" if pd.Timestamp(d) >= pd.Timestamp("2025-10-01") else "partner_feed"
                for d in dates
            ],
            "returned": returned,
        }
    )

    # Add duplicate partner_outlet re-import rows to verify deduplication
    dup_rows = train_df.iloc[:5].copy()
    dup_rows["source"] = "partner_feed"
    train_with_dups = pd.concat([train_df, dup_rows], ignore_index=True)
    train_with_dups.to_csv(data_dir / "train.csv", index=False)

    # Unlabelled test orders
    n_test = 25
    test_dates = pd.date_range("2026-01-01", periods=n_test, freq="1D")
    test_df = train_df.iloc[:n_test].drop(columns=["returned"]).copy()
    test_df["order_id"] = [f"TEST-{2000 + i}" for i in range(n_test)]
    test_df["order_placed_at"] = [d.strftime("%Y-%m-%d %H:%M:%S") for d in test_dates]
    test_df["last_service_event_type"] = "NONE"
    test_df["pickup_scheduled_at"] = ""
    test_df.to_csv(data_dir / "test_unlabelled.csv", index=False)

    sample_sub = pd.DataFrame({"order_id": test_df["order_id"], "score": 0.0})
    sample_sub.to_csv(data_dir / "sample_submission.csv", index=False)

    return {
        "data_dir": data_dir,
        "models_dir": models_dir,
        "evidence_dir": evidence_dir,
        "predictions_path": tmp_path / "predictions.csv",
    }
