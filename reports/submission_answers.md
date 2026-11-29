# Kestrel Home — Assignment Submission Answers

1. **What did you build and what business outcome does it move?**
   Built the end-to-end Kestrel Home Pre-Dispatch Returns Risk Prediction System: a leakage-safe chronological ML pipeline (`src/`), a FastAPI inference & dashboard backend (`app/`), a company-level HTML5/CSS/Vanilla JS D2C Operations web UI, a policy-grounded financial decision simulator, `predictions.csv` for all 2,096 unlabelled orders, an executive operations memo, and a pytest suite. It targets reducing Kestrel's ₹1,150/order operational return loss via ₹45 pre-dispatch confirmation calls and selective non-Shield verification rather than disruptive blanket >24h holds.

2. **Expected hidden-test score, metric and estimation method.**
   - **Primary metrics & estimation method:** Chronological holdout on the latest 20% of historical orders (`2026-04-02` to `2026-06-30`, `n=2,101`, `11.52%` return rate) trained strictly on the prior 12 months (`2025-04-01` to `2026-04-01`, `n=8,403`), with all preprocessors/TF-IDF fit only on training data.
   - **Observed validation results (`logistic_regression`, `C=0.05`):** **ROC-AUC `0.7848`**, **PR-AUC `0.4071`**, Brier `0.0853`, ECE `0.0084`; at optimal F1 threshold (`0.19`): Accuracy `84.20%`, Precision `35.76%`, Recall `46.69%`, F1 `0.4050`.
   - **Expected hidden-test (`test_unlabelled.csv`, `2026-07-01`–`2026-09-30`) range:** Likely **~0.75–0.79 ROC-AUC** and **~0.36–0.42 PR-AUC** assuming comparable return base rates (~11.4%), with possible drift from seasonality or post-migration CRM mix. Actual hidden-test scores are unmeasured until ground-truth returns arrive.

3. **How do you know it works?**
   - Executed `python3 -m src.pipeline` end-to-end on the real datasets: processed `11,155` raw training rows (`10,504` after removing `651` duplicate `partner_feed` rows, normalizing `700` October 2025 100x gateway anomalies, and dropping leakage columns), validated `predictions.csv` (`2,096` rows matching `sample_submission.csv` order/IDs, `mean=0.1084`, range `0.0054–0.9745`, zero nulls/duplicates).
   - Ran full `pytest` suite (`python3 -m pytest -v`, 12/12 passed) covering leakage guards, chronological splits, CSV validation, FastAPI schema/error/null/boundary/model-failure checks, clean-machine startup without `data/raw/`, batch-vs-API consistency, and UI/API integration, plus verified the live `uvicorn` server & dashboard endpoints.

4. **Did you change or challenge the client's ask?**
   Yes, in three evidence-backed ways:
   - **Cost basis:** Used Finance's policy figure of **₹1,150** all-in per return (excl. refund) rather than the informal ₹600 estimate.
   - **Decision rule:** Challenged "hold all flagged orders" because >24h holds cause a 12% cancellation rate and alienate high-LTV Shield members (who return at 18.61% vs 9.38% non-Shield). Replaced with a **Shield-safe tiered policy** (₹45 confirmation calls + selective non-Shield manual verification), increasing estimated validation net savings from **₹11,445** (Naive Hold) to **₹38,052** while holding **0 Shield VIPs**.
   - **Accuracy target:** Rejected the 95%+ pre-dispatch accuracy ask as impossible without target leakage from post-dispatch service/pickup columns.

5. **What is wrong with the delivered solution?**
   - Pre-dispatch features have an inherent predictability ceiling (`ROC-AUC 0.7848`, `F1 0.4050` at `0.19` threshold, `203` validation FPs vs `113` TPs) because post-dispatch surprises (installation faults, transit damage) are unobserved before dispatch.
   - The `28%` gross margin rate used to price 12% hold-cancellation opportunity cost is an explicit assumption because `ops-policy.pdf` did not state product gross margins.
   - `848` historical orders carry `000000` default pincodes, limiting spatial risk granularity for walk-in partner orders.

6. **What did you deliberately leave out?**
   - `last_service_event_type` and `pickup_scheduled_at` (confirmed export-day post-dispatch leakage: `REVERSE_PICKUP` was 100% returned in `train.csv` and absent in `test_unlabelled.csv`).
   - Random cross-validation across time.
   - Paid external ML/LLM APIs (per Finance's zero variable per-order billing constraint).
   - Raw customer/order datasets (`data/`) from GitHub per Ops Policy §10.

7. **Anything extra you built?**
   - Policy-grounded break-even & multi-strategy financial simulator (`src/financial/policy_analysis.py`).
   - Automated October 2025 100x payment-gateway anomaly detector and `partner_feed` deduplicator.
   - Per-order human-readable reason attribution (`src/prediction/explainer.py`) integrated into both `POST /api/predict` and the enterprise dashboard.

8. **AI tools, models, costs, discarded approaches and recording link.**
   - **AI tools:** Built with AI engineering assistance (Antigravity / Gemini) for coding, pipeline design, UI, and test authoring; all data inspection, model training, and tests were executed locally.
   - **Models compared:** Logistic Regression (selected, `C=0.05`, `ROC-AUC 0.7848`, `PR-AUC 0.4071`), XGBoost (`ROC-AUC 0.7738`, `PR-AUC 0.3921`), Random Forest (`ROC-AUC 0.7575`, `PR-AUC 0.3383`), and TimeSeriesSplit Sigmoid-Calibrated Logistic Regression (`ROC-AUC 0.7787`, `PR-AUC 0.4013`).
   - **Discarded:** Post-dispatch service/pickup columns, `class_weight="balanced"` (inflated probabilities to `ECE=0.2615` vs `0.0088`), random splits, and blanket Shield holds.
   - **Costs:** ₹0 external API/token cost for runtime inference.
   - **Recording link:** Follow `reports/demo_plan_3min.md` to record and paste your public Google Drive / Loom recording link here before final form submission.

9. **Public Google Drive link.**
   *[User action required: upload recording/deliverables if requested by submission form and paste link here]*

10. **Three important handover points.**
    1. **Leakage guardrail:** Never re-enable `last_service_event_type` or `pickup_scheduled_at` in pre-dispatch models (`train.csv` has export-day post-dispatch states like `REVERSE_PICKUP`, whereas `test_unlabelled.csv` only has `NONE` / `INSTALL_BOOKED`).
    2. **Shield VIP & <24h SLA rule:** Keep Shield VIPs out of >24h holds (route them to the ₹45 confirmation call queue) and ensure non-Shield manual reviews resolve within 24h to avoid the 12% cancellation loss.
    3. **Data hygiene & privacy:** Re-verify payment gateway scaling (`order_value_inr / expected_value`) before retraining on new exports, and keep `data/` out of public repositories per Ops Policy §10.

11. **Actual hours spent.**
    *[User action required: enter actual hours spent (~1.5 hours automated build + your review/recording time)]*

12. **GitHub repository URL.**
    https://github.com/preetamkamate/kestrel-returns-risk

13. **Cost per prediction and monthly cost at 700 orders.**
    - **ML inference cost:** `₹0.00` per prediction; at `700` orders/month: `700 × ₹0.00 = ₹0.00/month` (runs locally inside FastAPI with `scikit-learn` + `joblib`; zero external API/token billing, excluding fixed base server hosting).
    - **Operational confirmation-call cost arithmetic (at 700 orders/month):** In `test_unlabelled.csv` (`n = 2,096` orders), **860 orders** (`837` Medium Risk + `23` High-Risk Shield VIPs) route to the ₹45 confirmation call queue:
      - Call rate: `860 / 2,096 = 41.0305%`
      - Expected calls at 700 orders/month: `700 × 0.410305 = 287.21` calls/month
      - Expected monthly call cost: `287.21 × ₹45 = ₹12,924.62/month` (**~₹12,925/month**, or `₹18.46` blended call cost per order across all 700 orders) — *strictly an operational estimate from scored proportions, not guaranteed spend*.
