# Model Evaluation & Error Analysis Report

## 1. Chronological Validation Setup
- **Historical dataset:** 11,155 raw rows → **10,504** deduplicated orders (`2025-04-01 00:22` to `2026-06-30 23:08`, `1,200` returns = `11.42%`).
- **Chronological Split (No Random Shuffling):**
  - **Training window (80%):** `2025-04-01` to `2026-04-01` (`n = 8,403`)
  - **Validation holdout (20%):** `2026-04-02` to `2026-06-30` (`n = 2,101`, `242` returns = `11.52%`)
- **Leakage Guard:** `last_service_event_type` and `pickup_scheduled_at` are strictly excluded; preprocessors (`StandardScaler`, `OneHotEncoder`, `TfidfVectorizer`) fit only on the training split.

## 2. Model Comparison (Unseen Validation Holdout)

| Candidate Model | ROC-AUC | PR-AUC | Accuracy (0.50) | Precision (Opt F1) | Recall (Opt F1) | F1 (Opt) | Brier Score | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression (`C=0.05`, Selected)** | **0.7848** | **0.4071** | **89.29%** | **35.76%** | **46.69%** | **0.4050** | **0.0853** | **0.0084** |
| Logistic Regression (`TimeSeriesSplit` Sigmoid) | 0.7787 | 0.4013 | 89.24% | 41.81% | 40.08% | 0.4093 | 0.0858 | 0.0112 |
| XGBoost (`max_depth=3, lr=0.04, n=200`) | 0.7738 | 0.3921 | 89.15% | 38.04% | 43.39% | 0.4054 | 0.0864 | 0.0055 |
| Random Forest (`max_depth=8, min_leaf=5`) | 0.7575 | 0.3383 | 79.87% | 32.01% | 46.69% | 0.3798 | 0.1631 | 0.2648 |

## 3. Confusion Matrix & Operating Thresholds (Selected Model)
- **At Optimal F1 Threshold (`0.19`):** `TN = 1,656`, `FP = 203`, `FN = 129`, `TP = 113` (`FPR = 10.92%`, `FNR = 53.31%`).
- **At Standard `0.50` Threshold:** `TN = 1,846`, `FP = 13`, `FN = 212`, `TP = 30` (`FPR = 0.70%`, `FNR = 87.60%`).
- **Policy Operating Thresholds:** `t_call = 0.08` (pre-dispatch confirmation call), `t_hold = 0.54` (selective non-Shield manual verification).

## 4. Calibration Curve (10 Quantile Bins)
- Mean predicted probabilities vs. observed return fractions:
  - Predicted: `[0.0147, 0.0254, 0.0364, 0.0472, 0.0604, 0.0764, 0.0978, 0.1306, 0.1945, 0.4091]`
  - Observed:  `[0.0095, 0.0333, 0.0429, 0.0429, 0.0476, 0.1000, 0.1286, 0.1238, 0.2048, 0.4190]`
  - Expected Calibration Error (`ECE`) = **`0.0084`** (<1%).

## 5. Error Analysis & Failure Cases (At `0.19` Threshold)
- **Payment Mode:** `cod` accounts for **125 of 203 FPs** (high predicted base risk `17.66%` vs `19.88%` actual) and `prepaid_upi` has `37` FNs where low-risk prepaid orders still returned unexpectedly.
- **Product Family:** `Robot Vacuum` has the highest return rate (`18.48%` actual, `18.28%` predicted) and drives `76` FPs; `Ceiling Fan` (`7.23%`) and `Mixer Grinder` (`7.69%`) are low-risk.
- **Shield VIPs:** `Shield Member` validation return rate is **`20.26%`** (vs `16.91%` predicted, `41` FNs, `89` FPs) because free 30-day returns drive discretionary post-delivery returns that cannot be fully separated before dispatch.
- **Why errors occur:** Post-delivery issues (wrong expectations on unboxing, installation site constraints, transit damage) are invisible in pre-dispatch order metadata.
