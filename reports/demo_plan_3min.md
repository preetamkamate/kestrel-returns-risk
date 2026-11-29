# Three-Minute Demonstration Plan & Recording Instructions

## Target Duration: 3:00 Minutes

### Segment 1 — Business Problem & Hidden Traps (0:00 – 0:40)
- Show `ops-policy.pdf` (§4 ₹1,150 return cost vs ₹600 email estimate, ₹45 call pilot, 12% >24h hold cancellation) and `email-thread.txt`.
- Highlight why Ritu's "95% accuracy + hold all flagged orders" ask was challenged using Finance (Farhan) and Service Desk (Meenal) constraints.

### Segment 2 — ML Experimentation, Leakage Prevention & What Changed/Discarded (0:40 – 1:35)
- Show `src/config.py` (`LEAKAGE_COLUMNS`) and `src/preprocessing/cleaner.py`:
  - **Discarded:** `last_service_event_type` & `pickup_scheduled_at` (post-dispatch export-day leakage), random train/test split (replaced with chronological split), and blanket auto-holds on Shield VIPs.
  - **Changed:** Deduplicated `partner_outlet` re-imports across `source`, normalized 100x October gateway order values, and switched to a Shield-safe tiered decision policy.
- Walk through `src/training/train.py` (Logistic Regression vs. Random Forest vs. XGBoost + calibration).

### Segment 3 — Live Enterprise Dashboard & Real API Prediction (1:35 – 2:30)
- Start FastAPI locally (`uvicorn app.main:app --port 8000`) and open `http://127.0.0.1:8000`.
- Show **Overview Dashboard** KPIs and distribution charts.
- Search an order in **Order Risk Analysis** and filter/sort in **Orders Queue**.
- Submit a live order in **Single-Order Predictor** calling `POST /api/predict`, showing real probability, reasons, and Shield-aware recommended action.

### Segment 4 — Validation Evidence, Tests & CSV Verification (2:30 – 3:00)
- Open **Model Performance** tab showing chronological validation metrics, confusion matrix, and limitations.
- Run `python3 -m pytest -v` in terminal and inspect `predictions.csv`.

## Recording Instructions (Manual Step for User)
Automated screen recording is not enabled in this environment. On macOS:
1. Start the server: `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
2. Press `Cmd + Shift + 5` (macOS Screenshot/Recording toolbar) -> select **Record Entire Screen** or **Record Selected Window** -> enable microphone if narrating.
3. Follow the 4 segments above in 3 minutes, stop recording, and upload the `.mov`/`.mp4` to Google Drive with link sharing enabled.
