# EMBER — Production Deployment Report

## 1. Deployment Architecture

- **Frontend Dashboard:** Streamlit Community Cloud (`src/dashboard/app.py`)
- **Inference & Explainability Backend:** Render Web Service (`src.api.main:app` via Uvicorn)
- **Source Control:** GitHub (`https://github.com/Himanshu-GenAI/2nd-Year-Mini-Project`, branch `main`)
- **Model & Runtime Artifacts:** Tracked in Git (`models/saved_models/wildfire_model.joblib`, `data/processed/live/*.parquet`, `configs/*.yaml`, `docs/audit/*`)

> **Disclaimer:** EMBER is a research-prototype wildfire intelligence and early-warning demonstration system, not an official operational emergency warning service.

---

## 2. Changes Made

- **[render.yaml](../../render.yaml):** Added Render Blueprint configuration (`uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`, `healthCheckPath: /health`, `branch: main`).
- **[src/api/main.py](../../src/api/main.py):** Added structured startup/shutdown logging in `lifespan()` (without exposing secrets) and `EMBER_CORS_ORIGIN_REGEX` support for `https://*.streamlit.app`.
- **[.streamlit/secrets.toml.example](../../.streamlit/secrets.toml.example):** Added template for `EMBER_API_URL` and `EMBER_API_TIMEOUT`.
- **[.gitignore](../../.gitignore):** Unignored `models/saved_models/wildfire_model.joblib` and `data/processed/live/*.parquet` for cloud deployment while keeping `.streamlit/secrets.toml` and `.env` ignored.
- **[src/dashboard/data_access.py](../../src/dashboard/data_access.py) & [src/dashboard/views/geospatial.py](../../src/dashboard/views/geospatial.py):** Added latest-observation fallback for the FIRMS Detections toggle on forecast dates, fixed map-click rerun loops, and corrected the `(-1, -1)` grid-cell offset in `src/dashboard/cell_places.csv`.

---

## 3. Configuration

### Render (FastAPI)
- **Runtime:** Python
- **Branch:** `main`
- **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
- **Start Command:** `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/health`
- **Environment Variables (names only):** `PYTHONUNBUFFERED`, `EMBER_CORS_ORIGINS`, `EMBER_CORS_ORIGIN_REGEX`, `EMBER_MODEL_DIR`

### Streamlit Community Cloud
- **Repository:** `Himanshu-GenAI/2nd-Year-Mini-Project`
- **Branch:** `main`
- **Main file path:** `src/dashboard/app.py`
- **Secrets (names only):** `EMBER_API_URL`, `EMBER_API_TIMEOUT`

---

## 4. Live Public URLs & Verification Results

- **Public API URL:** `https://twond-year-mini-project.onrender.com`
- **Public Dashboard URL:** `https://2nd-year-mini-project.streamlit.app/`

### API Endpoint Checks (Measured)
| Endpoint | Status | Latency | Observed Result |
| --- | --- | --- | --- |
| `GET /health` | HTTP 200 | 662.7 ms | `status: "healthy"`, `model_loaded: true`, `model_source: "models/saved_models/wildfire_model.joblib"`, `feature_count: 16` |
| `GET /info` | HTTP 200 | 302.7 ms | `title: "EMBER Wildfire Risk API"`, `grid_resolution_deg: 0.5`, `feature_count: 16` |
| `POST /predict` (valid: `27.75, 77.75`) | HTTP 200 | 298.7 ms | `grid_id: "r43c21"`, `fire_probability: 0.1321`, `risk_level: "Low"` |
| `POST /predict` (invalid: `latitude: 999.0`) | HTTP 422 | 296.4 ms | Pydantic validation error (`less_than_equal` 90.0) |
| `POST /explain` (valid: `27.75, 77.75`) | HTTP 200 | 395.4 ms | `grid_id: "r43c21"`, TreeSHAP `top_risk_drivers` & `top_mitigating_factors` returned |

### Streamlit Community Cloud Check
- **Status:** Loaded cleanly (`PAGE_ERRORS: []`)
- **Backend Connection:** Sidebar displays `● API online`, `Freshness: 2026-12-05`, `Model: v1_tuned_20261121`
- **Overview Metrics:** `Monitored Grid Cells: 1,167`, `High / Extreme Risk Cells: 81`, `Mean Predicted Risk: 8.23%`

---

## 5. Known Limitations & Outstanding Actions

- **Render Free Tier Cold Starts:** Free Render instances spin down after inactivity; the first `/health` or `/predict` request after idle may take ~30–50 seconds.
- **Optional Next.js Landing (`landing/`):** Not hosted on Streamlit Community Cloud; `← Overview` in the Streamlit sidebar defaults to `http://localhost:3000` unless `EMBER_LANDING_URL` is configured to a deployed landing URL.
