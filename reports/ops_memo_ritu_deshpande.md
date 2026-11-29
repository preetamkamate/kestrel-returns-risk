# Memorandum

**To:** Ritu Deshpande, Head of D2C Operations, Kestrel Home Appliances  
**Cc:** Farhan Sheikh (Finance Controller), Meenal Joshi (Service Desk Manager), Tanmay Kulkarni (Data & IT Admin)  
**From:** ML Engineering Team  
**Date:** 2026-11-29  
**Subject:** Pre-Dispatch Returns Risk Decision Strategy & Estimated Financial Impact  

---

## 1. Recommended Decision
Do **not** deploy a blanket "flag and auto-hold" policy on all risky orders, and do **not** target a 95% pre-dispatch accuracy claim. Instead, adopt a **three-tier Shield-aware dispatch strategy** driven by calibrated pre-dispatch return probability:

1. **Low Risk (`p < 8.0%`, 1,215 of 2,096 recent orders):** Auto-dispatch immediately with ₹0 intervention cost.
2. **Medium Risk (`8.0% <= p < 54.0%`, 837 orders) & High-Risk Shield VIPs (23 orders):** Place a **₹45 pre-dispatch confirmation call** (`860` orders = `41.0%`, which prevented ~35% of returns in the spring pilot) to verify model fit, address, and intent—avoiding the 12% >24h hold cancellation penalty and protecting high-LTV Shield members.
3. **High Risk Non-Shield (`p >= 54.0%`, 21 orders = `1.0%`):** Route to same-day (<24h) manual verification review rather than silent >24h holds.

**Operational Threshold & False-Positive / False-Negative Trade-off:**
- **False Negative (missed return):** Costs **₹1,150** in reverse logistics, QC, and write-down on top of the refund.
- **False Positive on a Hold:** Costs **~₹274** on average per held good order (from the 12% cancellation rate on >24h holds) plus VIP churn risk—nearly **6× more expensive than a ₹45 phone call**.
- Therefore, we set a low **8.0% call threshold** (below the 11.2% theoretical break-even so we catch more returns cheaply by phone) and a strict **54.0% manual-hold threshold** applied **only to non-Shield orders**.

## 2. Model Performance (Chronological Validation)
- **Validation Method:** Chronological holdout on 10,504 deduplicated historical orders (`2025-04-01` to `2026-06-30`; 651 `partner_feed` re-imports removed). The earliest 8,403 orders (`2025-04-01` to `2026-04-01`) trained the model; the latest 2,101 unseen orders (`2026-04-02` to `2026-06-30`, 242 actual returns = 11.52%) formed the unseen validation holdout. Post-dispatch export fields (`last_service_event_type`, `pickup_scheduled_at`) were strictly excluded to prevent target leakage.
- **Selected Model (`logistic_regression`, `C=0.05`):**
  - **ROC-AUC:** `0.7848` | **PR-AUC:** `0.4071` (3.53x lift over 11.52% base rate)
  - **Calibration:** Brier Score `0.0853`, Expected Calibration Error `0.0084` (<1% calibration error)
  - **At Optimal F1 Threshold (`0.19`):** Accuracy `84.20%`, Precision `35.76%`, Recall `46.69%`, F1 `0.4050` (Confusion Matrix: `TP=113, FP=203, FN=129, TN=1656`)
  - **At `0.50` Threshold:** Accuracy `89.29%`, Precision `69.77%`, Recall `12.40%`, F1 `0.2105` (`TP=30, FP=13, FN=212, TN=1846`)
- **Why not 95% accuracy?** Pre-dispatch data cannot observe post-delivery causes (installation issues, transit damage, post-unboxing buyer's remorse). Achieving 95%+ in offline tests would require leaking post-dispatch columns (`REVERSE_PICKUP`, `pickup_scheduled_at`) that do not exist at dispatch time.

## 3. Estimated Rupee Impact (Validation Estimates — Not Guaranteed Savings)
Using Operations Policy v4.1 figures (**₹1,150** operational cost per return on top of refund, **₹45** per confirmation call, **35%** call return prevention, **12%** >24h hold cancellation rate, and an assumed 28% gross margin on cancelled good orders across the 2,101 unseen validation orders with `₹2,78,300` baseline return cost):

| Strategy (Unseen Validation Period, n = 2,101) | Calls | Holds (Shield Held) | Est. Returns Prevented | Call Cost (₹) | Est. FP Hold Cancel Loss (₹) | Est. Net Savings (₹) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (No Intervention) | 0 | 0 (0) | 0.0 | ₹0 | ₹0 | **₹0** |
| Naive Flag & Hold (`p >= 0.54`, >24h) | 0 | 34 (18) | 13.5 | ₹0 | ₹4,080 | **₹11,445** |
| Confirmation Call Only (`p >= 0.08`) | 903 | 0 (0) | 67.2 | ₹40,635 | ₹0 | **₹36,645** |
| **Recommended Tiered Strategy** | **887** | **16 (0)** | **69.2** | **₹39,915** | **₹1,556** | **₹38,052** |

- **Key takeaway:** On validation data, the **Recommended Tiered Strategy** produces **~3.32x higher estimated net savings** (`₹38,052` vs `₹11,445`) than Naive Flag & Hold while holding **0 Shield VIP orders** (vs 18 Shield VIPs held under naive rules).
- **Important caveat:** All rupee savings above are **validation-period estimates**, not guaranteed future savings. Live savings depend on actual call completion rates, actual gross margins, and future order mix.
- **Model/platform billing:** **₹0 per prediction** (100% local open-source inference).

## 4. Risks & Limitations
- **Hidden test drift:** The 2,096 unlabelled orders (`2026-07-01` to `2026-09-30`) have no ground-truth returns yet; promotional changes or product shifts can change actual return rates.
- **Data anomalies & missing addresses:** October 2025 orders had 100x (paise) gateway scaling (700 deduplicated rows normalized) and 848 historical orders used the `000000` default pincode.
- **Queue discipline:** Manual review of the ~44 high-risk non-Shield orders must complete within 24 hours to avoid triggering the 12% cancellation rate.

## 5. Actions for Next Week
1. **Launch pilot on the 881 flagged recent orders** (`860` ₹45 confirmation calls across Medium Risk + High-Risk Shield VIPs, plus `21` High-Risk non-Shield manual verification checks) via the Kestrel Ops Dashboard.
2. **Track operational outcomes:** Log call completion rates, <24h manual review turnaround, and Shield VIP feedback with Meenal Joshi's desk.
3. **30-day Finance reconciliation:** Compare actual post-dispatch return rates on called vs uncalled orders with Farhan Sheikh before expanding thresholds.
