"""Comprehensive FastAPI, validation, model failure, consistency, and Web UI tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.model_service import ModelService, get_model_service
from src.prediction.predict import run_batch_prediction
from src.training.train import run_training_pipeline


@pytest.fixture()
def trained_client(isolated_pipeline_dirs):
    """Provide FastAPI TestClient wired to an isolated trained model & artifacts."""
    data_dir = isolated_pipeline_dirs["data_dir"]
    models_dir = isolated_pipeline_dirs["models_dir"]
    evidence_dir = isolated_pipeline_dirs["evidence_dir"]
    pred_path = isolated_pipeline_dirs["predictions_path"]

    run_training_pipeline(
        data_dir=data_dir,
        models_dir=models_dir,
        evidence_dir=evidence_dir,
        val_fraction=0.20,
        random_state=42,
    )
    run_batch_prediction(
        data_dir=data_dir,
        model_bundle_path=models_dir / "model_bundle.joblib",
        output_csv_path=pred_path,
        dashboard_summary_path=evidence_dir / "scored_orders_summary.json",
    )

    svc = ModelService(
        model_bundle_path=models_dir / "model_bundle.joblib",
        models_dir=models_dir,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
    )
    app.dependency_overrides[get_model_service] = lambda: svc
    with TestClient(app) as client:
        yield client, isolated_pipeline_dirs
    app.dependency_overrides.clear()


def _valid_order_payload() -> dict:
    return {
        "order_id": "KH-TEST-9901",
        "order_placed_at": "2026-11-29 14:30:00",
        "customer_id": "KC100005",
        "sku": "KH-AF-02",
        "sales_channel": "app",
        "payment_mode": "cod",
        "discount_pct": 15.0,
        "qty": 1,
        "order_value_inr": 5524.0,
        "promised_delivery_days": 4,
        "delivery_pincode": "560001",
        "is_gift": "N",
        "customer_prior_orders": 2,
        "customer_prior_returns": 1,
        "delivery_note": "Call before delivery",
        "source": "crm",
    }


def test_health_endpoint_healthy(trained_client):
    client, _ = trained_client
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["data_artifacts_ready"] is True


def test_predict_valid_and_deterministic_consistency(trained_client):
    client, _ = trained_client
    payload = _valid_order_payload()
    r1 = client.post("/api/predict", json=payload)
    r2 = client.post("/api/predict", json=payload)
    assert r1.status_code == 200
    assert r2.status_code == 200
    d1, d2 = r1.json(), r2.json()
    assert 0.0 <= d1["return_probability"] <= 1.0
    assert d1["return_probability"] == d2["return_probability"]
    assert d1["risk_classification"] in {"Low", "Medium", "High"}
    assert len(d1["main_prediction_reasons"]) >= 1
    assert d1["recommended_employee_action"]


def test_predict_batch_vs_single_api_consistency(trained_client):
    client, dirs = trained_client
    test_df = pd.read_csv(dirs["data_dir"] / "test_unlabelled.csv")
    preds_df = pd.read_csv(dirs["predictions_path"])

    row = test_df.iloc[0]
    expected_score = float(preds_df.iloc[0]["score"])
    payload = {
        "order_id": str(row["order_id"]),
        "order_placed_at": str(row["order_placed_at"]),
        "customer_id": str(row["customer_id"]),
        "sku": str(row["sku"]),
        "sales_channel": str(row["sales_channel"]),
        "payment_mode": str(row["payment_mode"]),
        "discount_pct": float(row["discount_pct"]),
        "qty": int(row["qty"]),
        "order_value_inr": float(row["order_value_inr"]),
        "promised_delivery_days": int(row["promised_delivery_days"]),
        "delivery_pincode": str(row["delivery_pincode"]).zfill(6),
        "is_gift": str(row["is_gift"]),
        "customer_prior_orders": int(row["customer_prior_orders"]),
        "customer_prior_returns": int(row["customer_prior_returns"]),
        "delivery_note": "" if pd.isna(row["delivery_note"]) else str(row["delivery_note"]),
        "source": str(row["source"]),
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    api_prob = res.json()["return_probability"]
    assert abs(api_prob - expected_score) < 1e-3


def test_predict_missing_fields_null_empty_invalid_types_and_boundaries(trained_client):
    client, _ = trained_client

    # Empty JSON object
    r_empty = client.post("/api/predict", json={})
    assert r_empty.status_code == 422
    assert r_empty.json()["error"] == "ValidationError"

    # Missing required field
    missing = _valid_order_payload()
    missing.pop("sku")
    r_missing = client.post("/api/predict", json=missing)
    assert r_missing.status_code == 422

    # Null value on required numeric field
    null_val = _valid_order_payload()
    null_val["order_value_inr"] = None
    assert client.post("/api/predict", json=null_val).status_code == 422

    # Invalid type
    bad_type = _valid_order_payload()
    bad_type["qty"] = "two"
    assert client.post("/api/predict", json=bad_type).status_code == 422

    # Invalid domain constraint: prior_returns > prior_orders
    bad_returns = _valid_order_payload()
    bad_returns["customer_prior_orders"] = 1
    bad_returns["customer_prior_returns"] = 5
    assert client.post("/api/predict", json=bad_returns).status_code == 422

    # Valid boundary values: 0% discount, default pincode 000000, empty delivery_note
    boundary = _valid_order_payload()
    boundary["discount_pct"] = 0.0
    boundary["promised_delivery_days"] = 0
    boundary["delivery_pincode"] = "000000"
    boundary["customer_prior_orders"] = 0
    boundary["customer_prior_returns"] = 0
    boundary["delivery_note"] = ""
    r_bound = client.post("/api/predict", json=boundary)
    assert r_bound.status_code == 200
    assert 0.0 <= r_bound.json()["return_probability"] <= 1.0


def test_model_loading_failure_returns_503_and_degraded_health(tmp_path: Path):
    missing_bundle = tmp_path / "does_not_exist.joblib"
    broken_svc = ModelService(
        model_bundle_path=missing_bundle,
        models_dir=tmp_path,
        data_dir=tmp_path,
        evidence_dir=tmp_path,
    )
    app.dependency_overrides[get_model_service] = lambda: broken_svc
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"
        assert h.json()["model_loaded"] is False

        p = client.post("/api/predict", json=_valid_order_payload())
        assert p.status_code == 503
    app.dependency_overrides.clear()

    # Corrupted joblib file
    corrupt_bundle = tmp_path / "corrupt.joblib"
    corrupt_bundle.write_text("not a valid joblib pickle")
    corrupt_svc = ModelService(
        model_bundle_path=corrupt_bundle,
        models_dir=tmp_path,
        data_dir=tmp_path,
        evidence_dir=tmp_path,
    )
    app.dependency_overrides[get_model_service] = lambda: corrupt_svc
    with TestClient(app) as client:
        assert client.post("/api/predict", json=_valid_order_payload()).status_code == 503
    app.dependency_overrides.clear()


def test_frontend_and_dashboard_endpoints_integration(trained_client):
    client, _ = trained_client

    ui = client.get("/")
    assert ui.status_code == 200
    assert "Kestrel Home" in ui.text
    assert "/static/js/app.js" in ui.text

    css = client.get("/static/css/styles.css")
    assert css.status_code == 200

    js = client.get("/static/js/app.js")
    assert js.status_code == 200

    ov = client.get("/api/dashboard/overview")
    assert ov.status_code == 200
    assert ov.json()["ready"] is True
    assert ov.json()["total_orders_analysed"] == 25

    orders_res = client.get("/api/orders?risk_level=ALL&sort_by=risk_score&sort_dir=desc")
    assert orders_res.status_code == 200
    assert orders_res.json()["total"] == 25

    first_id = orders_res.json()["orders"][0]["order_id"]
    detail = client.get(f"/api/orders/{first_id}")
    assert detail.status_code == 200
    assert detail.json()["order"]["order_id"] == first_id

    perf = client.get("/api/model-performance")
    assert perf.status_code == 200
    assert perf.json()["ready"] is True


def test_clean_machine_startup_without_raw_data_directory(tmp_path: Path):
    """Verify the app boots and predicts using committed models/ and evidence/ when data/ is absent."""
    svc = ModelService(
        data_dir=tmp_path / "nonexistent_data_dir",
    )
    app.dependency_overrides[get_model_service] = lambda: svc
    try:
        with TestClient(app) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["status"] == "healthy"
            assert health.json()["model_loaded"] is True
            assert health.json()["data_artifacts_ready"] is True

            cat = client.get("/api/catalog")
            assert cat.status_code == 200
            assert len(cat.json()["products"]) == 21

            payload = _valid_order_payload()
            payload["shield_member"] = "N"
            pred = client.post("/api/predict", json=payload)
            assert pred.status_code == 200
            assert 0.0 <= pred.json()["return_probability"] <= 1.0
    finally:
        app.dependency_overrides.clear()
