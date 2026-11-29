"""FastAPI route definitions for predictions, health, and operations dashboard data."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.schemas import HealthResponse, OrderPredictRequest, OrderPredictResponse
from app.services.model_service import ModelNotReadyError, ModelService, get_model_service

router = APIRouter(prefix="/api", tags=["Kestrel Returns Risk API"])


@router.get("/health", response_model=HealthResponse)
def health_check(service: ModelService = Depends(get_model_service)) -> HealthResponse:
    """Return service health, model readiness, and evaluation artifact availability."""
    try:
        bundle = service.load()
        eval_ready = service.get_evaluation_report() is not None
        orders_ready = service.get_scored_orders_summary() is not None
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_name=str(bundle.get("model_name")),
            data_artifacts_ready=eval_ready and orders_ready,
            message="Model loaded and ready for pre-dispatch scoring.",
        )
    except ModelNotReadyError as exc:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            model_name=None,
            data_artifacts_ready=False,
            message=str(exc),
        )


@router.post("/predict", response_model=OrderPredictResponse)
def predict_order(
    payload: OrderPredictRequest,
    service: ModelService = Depends(get_model_service),
) -> OrderPredictResponse:
    """Predict return risk probability, top reasons, and recommended ops action for a single order."""
    try:
        return service.predict_single(payload)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc


@router.get("/catalog")
def get_catalog(service: ModelService = Depends(get_model_service)) -> dict[str, Any]:
    """Return Kestrel Home SKU product catalog for the prediction form."""
    try:
        df = service.get_products_df()
        return {"products": df.to_dict(orient="records")}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/dashboard/overview")
def get_dashboard_overview(service: ModelService = Depends(get_model_service)) -> dict[str, Any]:
    """Return real overview KPIs, risk distribution, monthly trends, and policy impact."""
    orders_summary = service.get_scored_orders_summary()
    eval_report = service.get_evaluation_report()
    financial = service.get_financial_report()
    eda = service.get_eda_summary()

    if not orders_summary or not eval_report:
        return {
            "ready": False,
            "message": (
                "Pipeline outputs not generated yet. Place train.csv, test_unlabelled.csv, "
                "and sample_submission.csv in data/raw/ and run `python3 -m src.pipeline`."
            ),
        }

    # Probability histogram (10 bins 0.0-1.0) from actual scored orders
    orders = orders_summary.get("orders", [])
    bins = [0] * 10
    for o in orders:
        score = float(o["risk_score"])
        idx = min(9, max(0, int(score * 10)))
        bins[idx] += 1

    return {
        "ready": True,
        "total_orders_analysed": orders_summary["total_orders"],
        "risk_counts": orders_summary["risk_counts"],
        "thresholds": orders_summary["thresholds"],
        "score_histogram": {
            "labels": [f"{i*10}-{(i+1)*10}%" for i in range(10)],
            "counts": bins,
        },
        "model_summary": {
            "selected_model": eval_report["selected_model"],
            "validation_metrics_0_5": eval_report["selected_validation_metrics_at_0_5"],
            "validation_metrics_optimal": eval_report["selected_validation_metrics_at_optimal_f1"],
        },
        "monthly_trend": eda.get("monthly_trend", []) if eda else [],
        "segment_breakdowns": eda.get("segment_breakdowns", {}) if eda else {},
        "financial_summary": financial,
    }


@router.get("/orders")
def list_scored_orders(
    q: str = Query(default="", description="Search order_id, SKU, product family, or channel"),
    risk_level: str = Query(default="ALL", description="Filter by High, Medium, Low, or ALL"),
    sort_by: str = Query(default="risk_score", description="Sort field"),
    sort_dir: str = Query(default="desc", description="asc or desc"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    service: ModelService = Depends(get_model_service),
) -> dict[str, Any]:
    """Return searchable, filterable, sortable list of scored recent orders."""
    orders_summary = service.get_scored_orders_summary()
    if not orders_summary:
        return {"ready": False, "total": 0, "orders": []}

    orders = list(orders_summary.get("orders", []))
    q_clean = q.strip().lower()
    if q_clean:
        orders = [
            o
            for o in orders
            if q_clean in str(o.get("order_id", "")).lower()
            or q_clean in str(o.get("sku", "")).lower()
            or q_clean in str(o.get("product_family", "")).lower()
            or q_clean in str(o.get("sales_channel", "")).lower()
            or q_clean in str(o.get("payment_mode", "")).lower()
        ]

    if risk_level.upper() in {"HIGH", "MEDIUM", "LOW"}:
        target_level = risk_level.capitalize()
        orders = [o for o in orders if o.get("risk_level") == target_level]

    allowed_sorts = {"risk_score", "order_value_inr", "order_id", "discount_pct", "order_placed_at"}
    sort_key = sort_by if sort_by in allowed_sorts else "risk_score"
    reverse = sort_dir.lower() != "asc"
    orders.sort(key=lambda o: o.get(sort_key, 0), reverse=reverse)

    total = len(orders)
    paged = orders[offset : offset + limit]
    return {"ready": True, "total": total, "orders": paged}


@router.get("/orders/{order_id}")
def get_order_detail(
    order_id: str,
    service: ModelService = Depends(get_model_service),
) -> dict[str, Any]:
    """Look up a specific scored order by order_id."""
    orders_summary = service.get_scored_orders_summary()
    if not orders_summary:
        raise HTTPException(
            status_code=503,
            detail="Scored orders summary not generated yet.",
        )

    target = order_id.strip().lower()
    for order in orders_summary.get("orders", []):
        if str(order.get("order_id", "")).lower() == target:
            return {"order": order}
    raise HTTPException(status_code=404, detail=f"Order '{order_id}' not found.")


@router.get("/model-performance")
def get_model_performance(service: ModelService = Depends(get_model_service)) -> dict[str, Any]:
    """Return real chronological validation metrics, comparison, confusion matrix, and limitations."""
    eval_report = service.get_evaluation_report()
    financial = service.get_financial_report()
    if not eval_report:
        return {
            "ready": False,
            "message": "Evaluation report not generated yet. Run the training pipeline first.",
        }
    return {
        "ready": True,
        "evaluation": eval_report,
        "financial": financial,
    }
