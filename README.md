# Kestrel Home — Pre-Dispatch Returns Risk Prediction System

End-to-end machine learning system, FastAPI inference backend, and D2C Operations web dashboard built to predict order return probability **before dispatch** and guide policy-aware interventions for Kestrel Home Appliances.

---

## 1. Project Overview
Kestrel Home Appliances wants to identify orders likely to be returned before dispatch, understand why each order is risky, and route orders to cost-effective operational actions (auto-dispatch, ₹45 pre-dispatch confirmation call, or selective manual review) without unnecessary dispatch holds or per-order third-party API costs.

## 2. Business Problem & Policy Constraints
Per **Operations Policy v4.1** (`ops-policy.pdf`) and stakeholder correspondence (`email-thread.txt`):
- **True operational return cost:** **₹1,150** on average per returned order (reverse pickup, QC inspection, repacking, write-down), on top of the refund itself (correcting the informal ₹600 estimate).
- **Dispatch hold penalty:** Orders held >24 hours at dispatch cancel **~12% of the time**.
- **Pre-dispatch confirmation call pilot:** Costs **₹45** per completed call and prevented **~35%** of returns on called orders without triggering hold cancellations.
- **Kestrel Shield VIPs:** Account for ~20% of orders and highest LTV; they receive free 30-day returns and must **not** be subjected to disruptive auto-holds.
- **Zero variable model billing:** Inference runs 100% locally with open-source Python libraries (₹0/prediction API fee).

## 3. System Architecture
```text
data/raw/ (git-ignored per Ops Policy §10)
  ├── train.csv, test_unlabelled.csv, sample_submission.csv
  └── customers.csv, products.csv
          │
          ▼
src/preprocessing/cleaner.py      -> Deduplication (crm > partner_feed), leakage strip, 100x gateway fix
src/features/engineering.py       -> Pre-dispatch pricing, customer Bayes-smoothed history, text/domain NLP
src/training/train.py             -> Chronological split, inner-split tuning (LR, RF, XGBoost), calibration
src/evaluation/metrics.py         -> Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, ECE, Confusion Matrix
src/financial/policy_analysis.py  -> Policy EV simulation & Shield-safe tiered thresholds
src/prediction/predict.py         -> Validated root predictions.csv + anonymized UI summary
          │
          ▼
models/model_bundle.joblib + evidence/*.json
          │
          ▼
app/main.py (FastAPI)
  ├── GET  /                      -> Enterprise HTML5 / CSS / Vanilla JS Dashboard
  ├── GET  /api/health            -> Model readiness & health check
  ├── POST /api/predict           -> Single-order risk scoring + SHAP/linear reasons + action
  ├── GET  /api/dashboard/overview
  ├── GET  /api/orders & /api/orders/{order_id}
  └── GET  /api/model-performance
```

## 4. Technologies Used
- **ML & Data:** Python 3.13, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, Joblib
- **Backend API:** FastAPI, Uvicorn, Pydantic v2, Jinja2
- **Frontend UI:** HTML5, Modern CSS, Vanilla JavaScript (zero external CDN dependencies; works offline)
- **Testing:** Pytest, FastAPI TestClient (`httpx`)

## 5. Dataset Descriptions & Data Quality Decisions
Inspected from `README.txt`, `products.csv` (21 SKUs across 7 appliance families), `customers.csv` (9,000 customers), `ops-policy.pdf`, and `email-thread.txt`:
- **Post-dispatch leakage excluded:** `last_service_event_type` and `pickup_scheduled_at` are pulled as of export day (including `REVERSE_PICKUP` and `INSTALL_DONE`). Both are strictly dropped prior to feature engineering.
- **Partner-feed duplicates:** Partner-outlet orders re-imported via `partner_feed` are deduplicated on `order_id` preferring `crm`, while preserving an `is_reimported_order` indicator.
- **October payment gateway anomaly:** `order_value_inr` is compared against `list_price_inr * qty * (1 - discount_pct / 100)`. Systematic ~100x (paise-vs-rupee) scaling is normalized and flagged (`order_value_anomaly_flag`).
- **Default pincode (`000000`):** Explicitly flagged via `is_default_pincode` for walk-in partner orders without address capture.
- **Legacy Zoho-to-CRM migration (1 Oct 2025):** Captured via `is_post_crm_migration` and `source`.

- **Actual findings verified in `train.csv` (`11,155` raw rows, `10,504` deduplicated) & `test_unlabelled.csv` (`2,096` rows):**
  - `651` exact duplicate `order_id`s from `partner_feed` re-imports (all deduplicated preferring `crm`).
  - `748` raw (`700` deduplicated) October 2025 orders had `order_value_inr` stored at `100.0x` expected value (paise vs. rupees) — automatically detected and divided by `100.0`.
  - `848` deduplicated training orders carried `000000` default pincode.
  - `last_service_event_type` and `pickup_scheduled_at` confirmed severe post-dispatch leakage (`REVERSE_PICKUP` = 100% returned in `train.csv`, whereas `test_unlabelled.csv` has only `NONE` and `INSTALL_BOOKED`, with 100% null `pickup_scheduled_at`). Both are excluded.

## 6. Feature Engineering
All features are strictly pre-dispatch:
- **Order & pricing:** `order_value_inr`, `log_order_value`, `expected_order_value_inr`, `price_ratio_vs_expected`, `discount_pct`, `discount_amount_inr`, `unit_price_inr`, `promised_delivery_days`, `is_gift_bin`.
- **Customer & Shield:** `shield_member_bin`, `customer_tenure_days`, `customer_prior_orders`, `customer_prior_returns`, empirical-Bayes smoothed prior return rate `(prior_returns + 0.5) / (prior_orders + 3.0)`, `is_first_time_buyer`, `has_prior_return`, `non_shield_cod`.
- **Product:** `family`, `product_tier` (`Lite`/`Pro`/`Max`), `warranty_months`, `product_age_days`.
- **Channel & geography:** `sales_channel`, `payment_mode`, `source`, `state`, `pincode_region`, `is_default_pincode`, `is_cod_high_value`.
- **Delivery note text:** Domain risk regex flags (fitment/size doubts, installation, address clarification, confirmation call request) + TF-IDF n-grams fit strictly on training data.

## 7. Model Comparison & 8. Validation Strategy
- **Chronological Validation:** Historical orders are sorted by `order_placed_at` ascending; the earliest 80% form the training split and the latest 20% form the unseen chronological holdout. Hyperparameter tuning uses an inner chronological 80/20 sub-split inside training data only. Preprocessors and TF-IDF fit strictly on training data.
- **Models Compared:** Logistic Regression (`class_weight="balanced"`), Random Forest (`class_weight="balanced_subsample"`), XGBoost (`scale_pos_weight`), plus chronological Platt/sigmoid calibration (`TimeSeriesSplit` inside training split).

## 9. Actual Evaluation Results
Evaluated strictly on the **chronological holdout** (`2026-04-02` to `2026-06-30`, `n = 2,101`, `242` actual returns = `11.52%`) after training on `2025-04-01` to `2026-04-01` (`n = 8,403`):

| Model | ROC-AUC | PR-AUC | Accuracy (0.50) | Precision (Opt F1) | Recall (Opt F1) | F1 (Opt) | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression (`C=0.05`, Selected)** | **0.7848** | **0.4071** | **89.29%** | **35.76%** | **46.69%** | **0.4050** | **0.0853** | **0.0084** |
| Logistic Regression (`TimeSeriesSplit` Sigmoid Cal.) | 0.7787 | 0.4013 | 89.24% | 41.81% | 40.08% | 0.4093 | 0.0858 | 0.0112 |
| XGBoost (`max_depth=3, lr=0.04, n=200`) | 0.7738 | 0.3921 | 89.15% | 38.04% | 43.39% | 0.4054 | 0.0864 | 0.0055 |
| Random Forest (`max_depth=8, min_leaf=5`) | 0.7575 | 0.3383 | 79.87% | 32.01% | 46.69% | 0.3798 | 0.1631 | 0.2648 |

- **Selected Model Confusion Matrix at Optimal F1 (`0.19` threshold):** `TN=1,656`, `FP=203`, `FN=129`, `TP=113` (`Accuracy=84.20%`, `FPR=10.92%`, `FNR=53.31%`).
- **Selected Model Confusion Matrix at `0.50` threshold:** `TN=1,846`, `FP=13`, `FN=212`, `TP=30` (`Precision=69.77%`, `Recall=12.40%`, `FPR=0.70%`, `FNR=87.60%`).
- **Note:** Validation metrics reflect unseen historical orders, not hidden test performance on `test_unlabelled.csv`.

## 10. API Documentation
- `GET /api/health` — Returns model readiness (`healthy` or `degraded`).
- `POST /api/predict` — Accepts a single order JSON payload and returns:
  ```json
  {
    "order_id": "KH-2026-10001",
    "return_probability": 0.4125,
    "risk_classification": "Medium",
    "main_prediction_reasons": [
      {"feature": "is_cod", "reason": "Cash-on-Delivery (COD) payment mode (increases risk)", "impact": "increases_risk", "contribution": 0.312}
    ],
    "recommended_employee_action": "Pre-Dispatch Confirmation Call (Rs 45) to verify address, model fit & intent",
    "shield_member": false,
    "model_name": "...",
    "thresholds_used": {"medium_risk_call": 0.25, "high_risk_hold": 0.60}
  }
  ```
- `GET /api/dashboard/overview`, `GET /api/orders`, `GET /api/orders/{order_id}`, `GET /api/model-performance`, `GET /api/catalog`.

## 11. Frontend Instructions
Open `http://127.0.0.1:8000` after starting FastAPI. Screens:
1. Overview Dashboard
2. Order Risk Analysis (ID search + probability gauge + reasons)
3. Single-Order Predictor (live `POST /api/predict` form)
4. Scored Orders Queue (search, risk filter, sort, click-to-inspect)
5. Model Performance (validation metrics, confusion matrix, limitations)

## 12. Installation & 13. How to Run
The repository includes the pre-trained `models/model_bundle.joblib`, `models/product_catalog.json`, `predictions.csv`, and `evidence/*.json` artifacts so you can run the API and dashboard **on a clean machine immediately** without `data/raw/` or any paid API keys:

```bash
git clone https://github.com/preetamkamate/kestrel-returns-risk.git
cd kestrel-returns-risk
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start the FastAPI server (API + Web UI) directly using the saved model bundle:
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

*(Optional — only if retraining from raw datasets)*: Place the 8 assignment files in `data/raw/` and run:
```bash
python3 -m src.pipeline
```

## 14. Testing Instructions
```bash
python3 -m pytest -v
```

## 15. Prediction CSV Details
`predictions.csv` is written to the repository root matching `sample_submission.csv` (`order_id, score`), with **2,096 predictions** (`KO2610504`–`KO2612599`), preserving exact row order, identifiers, and `[0, 1]` calibrated probabilities (`mean = 0.1084`, `min = 0.0054`, `max = 0.9745`; `44` High Risk, `837` Medium Risk, `1,215` Low Risk) without NaNs or duplicates.

## 16. Known Limitations
- Post-dispatch service/pickup columns excluded by design; pre-dispatch signal ceiling means 95% accuracy is neither expected nor claimed.
- Chronological validation metrics do not guarantee identical hidden-test performance under future promo/channel drift.
- Walk-in orders (`000000` pincode) lack delivery geography resolution.

## 17. AI Tools Disclosure
Built with AI engineering assistance for scaffolding, pipeline implementation, FastAPI/UI development, and test authoring; all data rules, leakage checks, and validations are verified locally via code and pytest.

## 18. Cost Analysis
- **Model inference cost:** **₹0.00 per prediction** and **₹0.00/month** at 700 orders (local scikit-learn + FastAPI; zero external paid APIs).
- **Operational policy parameters:** ₹1,150/return, ₹45/confirmation call (35% prevention), 12% >24h hold cancellation rate (assumed 28% gross margin on cancelled good orders). Break-even call probability: `45 / (0.35 × 1,150) ≈ 11.18%`.
- **Validation-period financial simulation (`n = 2,101`, baseline loss `₹2,78,300`):**
  - Baseline (No Intervention): `₹0` estimated net savings.
  - Naive Flag & Hold (`p >= 0.54`): `₹11,445` estimated net savings (34 holds, 18 Shield VIPs held).
  - Confirmation Call Only (`p >= 0.08`): `₹36,645` estimated net savings (903 calls, 0 holds).
  - **Recommended Tiered Strategy (`t_call = 0.08`, `t_hold = 0.54`, Shield VIPs protected):** **`₹38,052` estimated net savings** (887 calls, 16 non-Shield manual holds, 0 Shield VIPs held) — *validation estimates, not guaranteed savings*.
