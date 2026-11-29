"""Model loading, single-order inference, and evidence loading service."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.api.schemas import OrderPredictRequest, OrderPredictResponse, PredictionReason
from src.config import (
    DASHBOARD_ORDERS_PATH,
    DATA_DIR,
    EVALUATION_REPORT_PATH,
    EVIDENCE_DIR,
    FINANCIAL_REPORT_PATH,
    MODEL_BUNDLE_PATH,
    MODELS_DIR,
)
from src.features.engineering import engineer_features
from src.financial.policy_analysis import classify_order_action
from src.preprocessing.cleaner import clean_orders, load_product_catalog_only


class ModelNotReadyError(RuntimeError):
    """Raised when the trained model bundle cannot be loaded."""


class ModelService:
    """Thread-safe holder for trained model bundle, product catalog, and evidence JSONs."""

    def __init__(
        self,
        model_bundle_path: Path | None = None,
        models_dir: Path | None = None,
        data_dir: Path | None = None,
        evidence_dir: Path | None = None,
    ) -> None:
        self.model_bundle_path = model_bundle_path or Path(
            os.getenv("MODEL_BUNDLE_PATH", str(MODEL_BUNDLE_PATH))
        )
        self.models_dir = models_dir or MODELS_DIR
        self.data_dir = data_dir or DATA_DIR
        self.evidence_dir = evidence_dir or EVIDENCE_DIR
        self._bundle: dict[str, Any] | None = None
        self._products_df: pd.DataFrame | None = None
        self._customers_df: pd.DataFrame | None = None

    def load(self, force: bool = False) -> dict[str, Any]:
        """Load trained joblib model bundle from disk, raising ModelNotReadyError on failure."""
        if self._bundle is not None and not force:
            return self._bundle
        if not self.model_bundle_path.exists():
            raise ModelNotReadyError(
                f"Model bundle not found at {self.model_bundle_path}. Run the training pipeline first."
            )
        try:
            bundle = joblib.load(self.model_bundle_path)
        except Exception as exc:
            raise ModelNotReadyError(
                f"Failed to load model bundle from {self.model_bundle_path}: {exc}"
            ) from exc

        required_keys = {"preprocessor", "model", "feature_names", "thresholds", "model_name"}
        if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
            raise ModelNotReadyError(
                "Loaded model bundle is invalid or missing required keys."
            )
        self._bundle = bundle
        return self._bundle

    def is_model_loaded(self) -> bool:
        try:
            self.load()
            return True
        except ModelNotReadyError:
            return False

    def get_products_df(self) -> pd.DataFrame:
        if self._products_df is None:
            self._products_df = load_product_catalog_only(
                data_dir=self.data_dir, models_dir=self.models_dir
            )
        return self._products_df

    def get_customers_df(self) -> pd.DataFrame | None:
        if self._customers_df is not None:
            return self._customers_df
        cust_path = self.data_dir / "customers.csv"
        if cust_path.exists():
            self._customers_df = pd.read_csv(cust_path)
        return self._customers_df

    def predict_single(self, req: OrderPredictRequest) -> OrderPredictResponse:
        """Clean, engineer features, score, explain, and recommend action for one order."""
        bundle = self.load()
        products_df = self.get_products_df()
        customers_df = self.get_customers_df()

        raw_row = req.model_dump()
        # Drop None optional fields so clean_orders falls back to customer lookup if present
        cleaned_input = {k: v for k, v in raw_row.items() if v is not None}
        order_df = pd.DataFrame([cleaned_input])

        cleaned_df, _, _ = clean_orders(
            order_df,
            products_df=products_df,
            customers_df=customers_df,
            is_train=False,
            deduplicate=False,
        )
        feat_df = engineer_features(cleaned_df)
        X = bundle["preprocessor"].transform(feat_df)
        prob = float(np.clip(bundle["model"].predict_proba(X)[:, 1][0], 0.0, 1.0))

        from src.prediction.explainer import explain_dataframe

        reasons_raw = explain_dataframe(bundle, feat_df, X, top_k=3)[0]
        reasons = [PredictionReason(**item) for item in reasons_raw]

        t_call = float(bundle["thresholds"]["medium_risk_call"])
        t_hold = float(bundle["thresholds"]["high_risk_hold"])
        is_shield = bool(int(feat_df["shield_member_bin"].iloc[0]) == 1)

        risk_level, action = classify_order_action(prob, is_shield, t_call, t_hold)

        return OrderPredictResponse(
            order_id=req.order_id,
            return_probability=round(prob, 4),
            risk_classification=risk_level,
            main_prediction_reasons=reasons,
            recommended_employee_action=action,
            shield_member=is_shield,
            model_name=str(bundle["model_name"]),
            thresholds_used={
                "medium_risk_call": t_call,
                "high_risk_hold": t_hold,
            },
        )

    def read_json_artifact(self, path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        return json.loads(path.read_text())

    def get_evaluation_report(self) -> dict[str, Any] | None:
        return self.read_json_artifact(self.evidence_dir / "evaluation_report.json")

    def get_financial_report(self) -> dict[str, Any] | None:
        return self.read_json_artifact(self.evidence_dir / "financial_analysis.json")

    def get_eda_summary(self) -> dict[str, Any] | None:
        return self.read_json_artifact(self.evidence_dir / "eda_summary.json")

    def get_scored_orders_summary(self) -> dict[str, Any] | None:
        return self.read_json_artifact(self.evidence_dir / "scored_orders_summary.json")


_default_service = ModelService()


def get_model_service() -> ModelService:
    """FastAPI dependency returning the shared ModelService instance."""
    return _default_service
