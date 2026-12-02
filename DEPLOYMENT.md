# Cloud Deployment Guide — SentinelPIN

SentinelPIN is structured as a **12-factor containerized system** with two independent runtime images so you can deploy the real-time authorization API separately from batch training/verification jobs:

- **`Dockerfile.api` (`sentinelpin-auth-gateway`):** Lightweight FastAPI + LightGBM + IsolationForest + SHAP inference server with automatic Redis / in-memory state store selection.
- **`Dockerfile.dashboard` (`sentinelpin-demo-dashboard`):** Interactive 3-panel Streamlit demo (connects to FastAPI via `SENTINEL_API_URL`, or falls back to embedded scoring).
- **`Dockerfile` (`sentinelpin-ml-pipeline`):** Batch calibration, synthetic data generation, dual-model training, and automated model quality-gate verification (`--stage verify`).

---

## 1. Privacy & Security Pre-Flight (Before Pushing)

Raw bank statement PDFs must **never** leave your local machine:
- `.gitignore` excludes `bank_stat/`, `*.pdf`, `*.csv`, `data/synthetic/`, `data/smoke_test/`, and `.venv/`.
- `.dockerignore` excludes `bank_stat/`, `*.pdf`, `.venv/`, and `notebooks/`.
- Only the **PII-stripped statistical profile** (`data/profiles/calibration_profile.json`) and trained model bundle (`artifacts/models/sentinel_bundle.joblib`) are committed for cloud boot.
- When `bank_stat/` is absent in the cloud, `SENTINEL_SKIP_PDF_IF_MISSING=true` instructs the pipeline to reuse `data/profiles/calibration_profile.json` seamlessly.

---

## 2. Option A — Full Local/VM Stack with Docker Compose + Redis

Runs real **Redis 7**, the **FastAPI Gateway** on port `8000`, and supports running the **ML Pipeline** or **Quality Gate (`verify`)**:

```bash
# Start Redis + Real-Time FastAPI Authorization Gateway + Streamlit Dashboard
docker compose up --build redis api dashboard

# Run the full ML training + verification pipeline in container
docker compose run --rm pipeline

# Run only the model quality gate against artifacts/models/sentinel_bundle.joblib
docker compose run --rm verify
```

Verify the live API:
```bash
curl http://localhost:8000/health
```

---

## 3. Option B — One-Click Render Deployment (`render.yaml`)

This repository includes a [`render.yaml`](render.yaml) Blueprint defining both services:
1. **`sentinelpin-auth-gateway`** (Web Service using `Dockerfile.api`, health check on `/health`)
2. **`sentinelpin-ml-pipeline`** (Worker using `Dockerfile`, controlled by `SENTINEL_STAGE`)

Steps:
1. Push this repo to GitHub.
2. In the Render Dashboard, choose **New + -> Blueprint** and connect your repository.
3. Render automatically provisions the services from `render.yaml`.
4. *(Optional)* Create a managed **Render Redis** instance and paste its internal connection string into the `REDIS_URL` environment variable on `sentinelpin-auth-gateway`. If `REDIS_URL` is left empty, the API automatically uses its thread-safe in-memory state store.

---

## 4. Option C — Google Cloud Run / Railway / AWS ECS

### Deploy Real-Time API to Google Cloud Run
```bash
gcloud run deploy sentinelpin-api \
  --source . \
  --dockerfile Dockerfile.api \
  --port 8000 \
  --allow-unauthenticated \
  --memory 1Gi \
  --set-env-vars SENTINEL_MODEL_BUNDLE_PATH=/app/artifacts/models/sentinel_bundle.joblib
```
*(Add `--set-env-vars REDIS_URL=redis://...` when connecting to Google Cloud Memorystore or Upstash Redis.)*

### Deploy ML Pipeline as a Cloud Run Job
```bash
gcloud builds submit --tag gcr.io/<PROJECT_ID>/sentinelpin-pipeline -f Dockerfile .
gcloud run jobs create sentinelpin-train \
  --image gcr.io/<PROJECT_ID>/sentinelpin-pipeline \
  --memory 2Gi \
  --set-env-vars SENTINEL_STAGE=all,SENTINEL_CUSTOMERS=1200,SENTINEL_DAYS=90,SENTINEL_SEED=42
gcloud run jobs execute sentinelpin-train
```

### Deploy the Interactive Demo Free on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and connect `Tiamz01/ATM_Card_security_layer`.
2. Set **Main file path** to `src/dashboard/app.py`.
3. Streamlit installs `requirements.txt` automatically (and because `SENTINEL_API_URL` isn't reachable externally, the dashboard seamlessly activates **Embedded Scorer** mode using `artifacts/models/sentinel_bundle.joblib`).

### Deploy to Railway
1. Connect your GitHub repository in Railway.
2. Set Dockerfile path to `Dockerfile.api` for the API service (Railway injects `$PORT`, which `Dockerfile.api` reads automatically via `--port ${PORT:-8000}`).
3. Optionally attach a Railway Redis plugin and map `REDIS_URL`.

---

## 5. Environment Variables Reference

### Real-Time API (`Dockerfile.api`)
| Variable | Default | Description |
| --- | --- | --- |
| `PORT` | `8000` | HTTP port bound by Uvicorn (injected automatically by Cloud Run / Render / Railway) |
| `REDIS_URL` | `""` | Redis connection URI (e.g. `redis://redis:6379/0`). Falls back to in-memory store if unset or unreachable |
| `SENTINEL_MODEL_BUNDLE_PATH` | `/app/artifacts/models/sentinel_bundle.joblib` | Path to serialized dual-model artifact |

### Batch Pipeline (`Dockerfile`)
| Variable | Default | Description |
| --- | --- | --- |
| `SENTINEL_STAGE` | `all` | `calibrate`, `generate`, `train`, `verify`, or `all` |
| `SENTINEL_CUSTOMERS` | `1200` | Number of Nigerian customers to simulate |
| `SENTINEL_DAYS` | `90` | Timeline horizon in days |
| `SENTINEL_FRAUD_RATE` | `0.14` | Fraction of customers experiencing an attack episode |
| `SENTINEL_SEED` | `42` | Random seed for reproducibility |
| `SENTINEL_SKIP_PDF_IF_MISSING` | `true` | Reuse `calibration_profile.json` when raw PDFs are absent in cloud |

---

## 6. Automated CI/CD (`.github/workflows/ci-pipeline.yml`)

Every push or pull request to `main`/`master` triggers GitHub Actions to:
1. Run the full `pytest` suite (calibration, generator, causal ML, pipeline, FastAPI gateway).
2. Run a smoke end-to-end cloud pipeline (`SENTINEL_STAGE=all`).
3. Build both `Dockerfile` and `Dockerfile.api` and execute the pipeline container to ensure zero runtime dependency regressions (`libgomp1` for LightGBM, Python imports, non-root permissions).

---

## 7. Post-Deployment Smoke Checks

Once your API URL is live (e.g. `https://<your-service>`), verify health and authorization scoring:

```bash
# 1. Health & State Store check
curl https://<your-service>/health

# 2. Simulate stolen-card-valid-PIN attack
curl -X POST https://<your-service>/v1/authorize \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "DEMO_PAPA_01",
    "persona": "RETIREE_ELDERLY",
    "channel": "POS_SPEND",
    "amount_ngn": 65000,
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
  }'
```
