# SentinelPIN — Real-Time Behavioral Fraud & Step-Up Authorization Layer for Nigerian Banking

**SentinelPIN** is an end-to-end Machine Learning and FinTech backend security layer designed to protect Nigerian bank customers against **authorized-credential fraud**—specifically when a physical ATM/debit card is stolen by someone close to the victim who **already knows the valid PIN (`pin_valid = 1`)**.

Traditional bank rule engines fail in this scenario because:
1. The physical card is genuine and the PIN is correct.
2. The attacker often operates within the same city/state as the victim, bypassing basic country/state impossible-travel rules.
3. On Nigerian ATMs and POS terminals, the PIN is encrypted inside the hardware PIN pad (EPP/HSM) into an ISO 8583 PIN block before leaving the terminal—meaning the issuing bank never receives keystroke timing.

SentinelPIN solves this by adding a **sub-50 ms behavioral ML risk engine and inclusive step-up authorization layer** directly inside the card authorization path.

---

## System Architecture

```mermaid
flowchart LR
    A["ATM / POS Terminal<br/>(ISO 8583 Switch)"] -->|"POST /v1/authorize"| B["FastAPI Scoring Gateway<br/>(src/api/app.py)"]
    B <-->|"Rolling Windows & Freeze State"| C[("Redis State Store<br/>(or In-Memory Fallback)")]
    B -->|"23 Causal Features + IsoForest + LightGBM"| D["Dual-Model Scorer<br/>(sentinel_bundle.joblib)"]
    D -->|"risk < 0.08"| E["ISO 00: APPROVE Instantly"]
    D -->|"0.08 <= risk < 0.98"| F["ISO 65: STEP-UP HOLD<br/>App Push / USSD *999# / Guardian Alert"]
    D -->|"risk >= 0.98"| G["ISO 59: DECLINE & Soft-Lock<br/>+ SHAP Reason Codes"]
    F -->|"POST /v1/challenge/respond"| H{"Owner Response"}
    H -->|"Approve (Biometric / USSD)"| E
    H -->|"Block Card"| I["Freeze Card in Redis<br/>(Future Attempts -> ISO 59)"]
```

### Offline Calibration & Training Pipeline
```text
bank_stat/*.pdf (local only — gitignored & dockerignored)
        │
        ▼  [Stage 1: calibrate]  (PDF adapters: GTBank, OPay, PalmPay, Wema/ALAT)
data/profiles/calibration_profile.json  (PII-stripped statistical DNA)
        │
        ▼  [Stage 2: generate]   (4 Nigerian personas + 15 LGAs + 3 attack types)
data/synthetic/nigerian_transactions.csv  (148,868 calibrated transactions)
        │
        ▼  [Stage 3: train]      (Causal rolling features + IsolationForest + LightGBM + SHAP)
artifacts/models/sentinel_bundle.joblib  +  artifacts/reports/evaluation_report.json
        │
        ▼  [Stage 4: verify]     (PR-AUC, Insider Recall, Retiree FPR, Latency gates)
data/pipeline_manifest.json
```

---

## Key Innovations for the Nigerian Ecosystem

1. **Privacy-Preserving Nigerian Statement Calibration (NDPR/NDPA-Aligned):**
   - Dedicated PDF adapters ([`bank_adapters.py`](src/calibration/bank_adapters.py)) parse **GTBank, OPay, PalmPay, and Wema/ALAT** statements (plus a generic fallback), filter out bank-fee noise (`VAT`, `EMTL`, `SMS`, `ATM WD RCH`), strip all PII, and extract only statistical distributions into [`calibration_profile.json`](data/profiles/calibration_profile.json).
   - Calibrated across **5,064 real Nigerian transactions** (`3,737` debits, `1,327` credits).
2. **Feature-Phone & No-Data Safe Scoring:**
   - Phone-to-terminal co-location (`phone_terminal_distance_km`) is a top signal, while `phone_gps_available = 0` (`-1.0` sentinel) is handled natively so older customers using feature phones or without mobile data are not systematically blocked.
3. **Inclusive Step-Up Challenges + Guardian Shield:**
   - Suspicious debits trigger **ISO `65` (Step-Up Hold)** supporting both smartphone biometric push and feature-phone **USSD callback (`*999#`)**—plus optional **Guardian Alert** for elderly/retiree accounts.
   - If the owner responds with `BLOCK_CARD`, the card is frozen immediately in Redis so subsequent withdrawals—even with the valid PIN at a home ATM—are declined (`ISO 59`).
4. **CBN & Fraud Analyst Explainability (SHAP):**
   - Every challenged or declined transaction returns top plain-English risk drivers via [`FraudExplainer`](src/models/explainer.py) (e.g., *"Owner phone location differs from ATM/POS terminal"*).

---

## Hold-Out ML Performance (`29,774` Future Test Transactions)

Trained chronologically (`96,764` train / `22,330` validation / `29,774` future test) on `148,868` calibrated transactions (`0.311%` fraud rate, `pin_valid == 1` across all rows):

| Metric | Observed Value |
| --- | --- |
| **Test PR-AUC (Average Precision)** | **`1.0000`** |
| **Test ROC-AUC** | **`1.0000`** |
| **Recall — `PIN_KNOWN_INSIDER_THEFT`** | **`100.0%`** |
| **Recall — `CARD_SKIMMING_CLONE`** | **`100.0%`** |
| **Recall — `NIGHT_DRAIN_SMURFING`** | **`100.0%`** |
| **Legitimate False Positive Rate (Overall)** | **`0.00%`** (`1 / 29,650`) |
| **Legitimate FPR (`RETIREE_ELDERLY` & No-GPS)** | **`0.00%`** |
| **Hard-Decline Tier (`thr = 0.98`)** | **`100.0%`** precision (`85.48%` recall, `0.00%` FPR) |
| **Net Naira Saved (Hold-Out Window)** | **`₦4,514,750.00`** (`100.0%` fraud value captured) |
| **Single-Tx Inference Latency (`p95`)** | **`83.92 ms`** (model verify benchmark) |

Explore the full interactive walkthrough, plots, and SHAP breakdowns in [`notebooks/02_feature_engineering_and_ml.ipynb`](notebooks/02_feature_engineering_and_ml.ipynb).

---

## Real-Time API Endpoints (Phase 3)

Start the FastAPI gateway locally:
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```
Interactive Swagger docs are served at `http://localhost:8000/docs`.

| Method & Path | Purpose |
| --- | --- |
| `GET /health` | Service health, loaded model version, policy thresholds, and Redis/Memory backend status |
| `POST /v1/authorize` | Score an ATM/POS/transfer payload and return ISO 8583 code (`00`, `65`, `59`, `55`), latency, challenge ID, and SHAP reasons |
| `POST /v1/challenge/respond` | Resolve a pending Step-Up Challenge (`APPROVE` or `BLOCK_CARD` to freeze card) |
| `GET /v1/customers/{id}/state` | Inspect rolling velocity windows, seen terminals/LGAs, and card freeze status |
| `POST /v1/customers/{id}/unfreeze` | Unfreeze a customer card after branch/call-center verification |

### Example `POST /v1/authorize` Request
```json
{
  "customer_id": "NG_CUST_00042",
  "persona": "RETIREE_ELDERLY",
  "channel": "POS_SPEND",
  "amount_ngn": 60000.0,
  "pin_valid": true,
  "terminal_id": "OSH_POS_007",
  "terminal_lga": "Oshodi-Isolo",
  "terminal_state": "Lagos",
  "terminal_lat": 6.5569,
  "terminal_lon": 3.3292,
  "home_lga": "Ikeja",
  "distance_from_home_km": 7.5,
  "phone_gps_available": true,
  "phone_terminal_distance_km": 7.2,
  "guardian_shield_enabled": true
}
```

---

### Phase 4: Interactive Demo Dashboard (`src/dashboard/app.py`)

Run the 3-panel recruiter-ready web demo (ATM/POS Simulator + Owner Phone Push/USSD `*999#` + Fraud Analyst SHAP Console):
```powershell
.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
```
- Connects automatically to FastAPI (`SENTINEL_API_URL`, default `http://localhost:8000`) when running, or falls back seamlessly to the embedded `RealTimeFraudScorer` for zero-backend deployments (such as **Streamlit Community Cloud**).

---

## Project Structure

```text
SentinelPIN/
├── .github/workflows/ci-pipeline.yml   # Automated pytest, smoke pipeline & Docker CI
├── artifacts/
│   ├── models/sentinel_bundle.joblib   # Trained IsolationForest + LightGBM + thresholds
│   └── reports/evaluation_report.json  # Hold-out metrics & SHAP explanations
├── config/pipeline.json                # Default pipeline configuration
├── data/
│   ├── profiles/calibration_profile.json  # Anonymized Nigerian banking stats
│   └── pipeline_manifest.json          # Audit trail & SHA-256 checksums
├── notebooks/
│   └── 02_feature_engineering_and_ml.ipynb
├── scripts/                            # CLI helpers & notebook builder
├── src/
│   ├── calibration/                    # PDF adapters & PII-free profiler
│   ├── data_gen/                       # Calibrated synthetic transaction generator
│   ├── features/                       # Strictly causal rolling feature engineering
│   ├── models/                         # Trainer & SHAP reason-code explainer
│   ├── pipeline/                       # 12-factor config & stage orchestrator
│   └── api/                            # FastAPI gateway, Redis store & scorer
├── tests/                              # Unit, causal-leakage, pipeline & API tests
├── Dockerfile                          # Training & verification pipeline container
├── Dockerfile.api                      # Real-time FastAPI gateway container
├── docker-compose.yml                  # Redis + API + Pipeline + Verify stack
├── render.yaml                         # One-click Render Blueprint
└── DEPLOYMENT.md                       # Cloud deployment guide
```

---

## Local Quickstart & Testing

```powershell
# 1. Run full test suite (calibration, generator, causal ML, pipeline, FastAPI gateway)
.\.venv\Scripts\pytest.exe -v

# 2. Verify trained model quality gates & sub-50ms inference latency
.\.venv\Scripts\python.exe -m src.pipeline.runner --stage verify

# 3. Run full pipeline (calibrate -> generate -> train -> verify)
.\.venv\Scripts\python.exe -m src.pipeline.runner --stage all
```

For cloud hosting instructions (Docker Compose, Render, Google Cloud Run, Railway, and Redis configuration), see **[DEPLOYMENT.md](DEPLOYMENT.md)**.
