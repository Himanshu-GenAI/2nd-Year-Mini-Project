# EMBER: Wildfire Risk Early Warning & Forecasting System

An operational machine learning and geospatial intelligence system for wildfire hazard forecasting across India (`1,167` grid cells at `0.5 deg` resolution), combining NASA FIRMS active fire satellite detections, Open-Meteo surface meteorological observations and archive history, recursive Keetch-Byram Drought Index (KBDI) modeling, XGBoost inference, and TreeSHAP explainability.

---

## Project Architecture

```text
2nd-Year-Mini-Project/
├── configs/                 # Frozen Model v1 and alert tier YAML configs
├── data/
│   ├── raw/                 # FIRMS & Open-Meteo raw caches (git-ignored)
│   └── processed/           # Processed parquets & live cache (git-ignored; .gitkeep tracked)
├── docs/audit/              # Committed validation metrics, bootstrap CIs & SHAP summaries
├── models/                  # Trained model artifacts (git-ignored)
├── scripts/                 # Data ingestion, live refresh & audit scripts
├── src/
│   ├── config.py            # Grid extent (0.5 deg), paths, chronological split bounds
│   ├── api/main.py          # FastAPI inference & TreeSHAP backend microservice
│   ├── data/                # Grid geometry, FIRMS ingestion, Open-Meteo fetch, KBDI
│   ├── features/            # Backward-lagged meteorological & fire features + labels
│   ├── models/              # Baselines, XGBoost training, probability calibration
│   ├── explain/             # TreeSHAP attributions and human-readable driver labels
│   ├── reports/             # Deterministic briefing generator (Markdown)
│   └── dashboard/           # EMBER adaptive Light/Dark Liquid Glass Streamlit frontend
├── tests/                   # Unit, anti-leakage, API, and dashboard verification tests
├── .dockerignore
├── .env.example             # Environment variable template (no secrets)
├── docker-compose.yml       # Local multi-container API + Dashboard orchestration
├── Dockerfile               # Production container for FastAPI inference backend
├── Dockerfile.dashboard     # Production container for EMBER Streamlit frontend
├── requirements.txt         # Pinned runtime, ML, API, and dashboard dependencies
└── README.md
```

---

## Key Features & Pages

### Backend (`src/api/main.py`)
- **`GET /health`**: Reports service readiness (`healthy` / `degraded`), `model_loaded`, `model_source`, `feature_count`, API version, and UTC timestamp.
- **`GET /info`**: Exposes model metadata, grid resolution, and active feature schema.
- **`POST /predict`** & **`POST /predict/batch`**: Validates coordinates and bounded physical features (`temp_min_c <= temp_max_c`, finite floats, bounded KBDI `0-800` and non-negative precipitation) and returns calibrated ignition probabilities mapped to frozen danger tiers (`Low`, `Moderate`, `High`, `Extreme`).
- **`POST /explain`**: Computes per-cell TreeSHAP risk drivers and mitigating factors.
- Configurable CORS via `EMBER_CORS_ORIGINS`.

### Frontend (`src/dashboard/app.py`)
1. **Overview**: Situational KPI telemetry strip, interactive India spatial overview map, highest-risk locations list, tier distribution, and FIRMS historical activity.
2. **Geospatial Intelligence**: Filterable `0.5 deg` India map (`1,167` GeoNames-mapped locations), NASA FIRMS overlay, historical archive lookup via Open-Meteo, and floating Cell Inspector wired live to FastAPI `/predict` and `/explain`.
3. **Risk Analytics**: Historical FIRMS timeseries, seasonal ignition rates, top states by fire frequency, thermal distributions, correlation heatmap, and CSV download.
4. **Model Intelligence**: Locked 2024-2025 test PR-AUC (`0.3007`), Recall@Top 10% (`43.8%`), Brier score (`0.0406`), baseline comparisons, reliability curves, and global/local TreeSHAP views.
5. **Intelligence Reports**: Evidence-backed operational briefing builder with Markdown (`MD`), multi-page `PDF`, and session history provenance.

---

## Local Setup

### 1. Clone, Install, and Configure Environment
```bash
git clone https://github.com/Himanshu-GenAI/2nd-Year-Mini-Project.git
cd 2nd-Year-Mini-Project
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

### 2. Model Artifacts & Processed Data (Required vs Optional)
Because `/models/` and `data/processed/` binary `.parquet` / `.joblib` files are git-ignored:
- **Committed out of the box**: `docs/audit/` (validation metrics, cell audit CSV, FIRMS yearly summaries, global SHAP CSVs) and `configs/` (frozen Model v1 parameters and P90/P97/P99.5 thresholds).
- **Recommended live hydration** (trains `models/saved_models/wildfire_model.joblib` and writes `data/processed/live/*.parquet` from NASA FIRMS + Open-Meteo):
  ```bash
  python scripts/fetch_live_real_data.py
  ```
- **Model fallback behavior**: If `models/model_v1/model.json` and `models/saved_models/wildfire_model.joblib` are absent on startup, `src/api/main.py` initializes a startup fallback classifier and reports `model_source: "startup-fallback"` on `GET /health` so the API remains reachable while signaling non-frozen weights. For real scoring, generate or mount `models/saved_models/wildfire_model.joblib` (or `models/model_v1/`).

### 3. Start Backend and Frontend Locally
Terminal 1 (FastAPI backend on port `8000`):
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
Verify readiness: `http://localhost:8000/health` and Swagger docs at `http://localhost:8000/docs`.

Terminal 2 (EMBER Streamlit frontend on port `8501`):
```bash
streamlit run src/dashboard/app.py
```
Open `http://localhost:8501`.

### 4. Local Docker Compose (API + Frontend)
```bash
docker compose up --build
```
`docker-compose.yml` mounts local `./models` and `./data/processed` read-only into the containers and wires `EMBER_API_URL=http://api:8000`.

---

## Environment Variables

Configure via `.env`, platform environment variables, or Streamlit Secrets (`st.secrets`):

| Variable | Component | Default | Description |
|---|---|---|---|
| `PORT` | Both | `8000` (API) / `8501` (UI) | HTTP listen port assigned by hosting provider |
| `EMBER_CORS_ORIGINS` | Backend (`src/api/main.py`) | `http://localhost:8501,http://127.0.0.1:8501,http://localhost:3000` | Comma-separated allowed frontend origins |
| `EMBER_MODEL_DIR` | Backend (`src/api/main.py`) | `models/saved_models` | Directory holding `wildfire_model.joblib` (used if `models/model_v1/` is absent) |
| `EMBER_API_URL` | Frontend (`src/dashboard/api_client.py`) | `http://localhost:8000` | Public or internal URL of the FastAPI service |
| `EMBER_API_TIMEOUT` | Frontend (`src/dashboard/api_client.py`) | `12.0` | HTTP request timeout in seconds (`1.0` to `120.0`) |
| `FIRMS_MAP_KEY` | Scripts (`scripts/`) | empty | Optional NASA FIRMS API key for fresh ingestion scripts |

---

## Production Deployment (Separate Backend & Frontend)

Deploy the FastAPI backend first so you have its public HTTPS URL when configuring the Streamlit frontend.

### 1. Deploy Backend (FastAPI via `Dockerfile` on Render / Railway / Fly.io)
- **Container**: Build using root `Dockerfile` (exposes `$PORT`, runs `uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT}`, includes `HEALTHCHECK` on `/health`).
- **Model Artifact Setup**: Generate `models/saved_models/wildfire_model.joblib` via `python scripts/fetch_live_real_data.py` during an image build step or attach a persistent volume containing `models/` and point `EMBER_MODEL_DIR` to it.
- **Environment Variables**:
  - `EMBER_CORS_ORIGINS=https://<your-frontend-domain>`
  - `EMBER_MODEL_DIR=/app/models/saved_models`
- **Verify after deploy**: Open `https://<your-backend-domain>/health` and confirm `model_loaded: true` and expected `model_source`.

### 2. Deploy Frontend (Streamlit Community Cloud or `Dockerfile.dashboard`)
- **Option A — Streamlit Community Cloud**:
  - Repository entrypoint: `src/dashboard/app.py`
  - Dependencies file: `requirements.txt`
  - App Secrets (TOML):
    ```toml
    EMBER_API_URL = "https://<your-backend-domain>"
    EMBER_API_TIMEOUT = "15.0"
    ```
- **Option B — Docker Host (Render / Fly.io / Cloud Run)** via `Dockerfile.dashboard`:
  - Build command uses `Dockerfile.dashboard` (`streamlit run src/dashboard/app.py --server.address 0.0.0.0 --port ${PORT}`).
  - Set `EMBER_API_URL=https://<your-backend-domain>` and `EMBER_API_TIMEOUT=15.0`.
  - If mounting processed live parquets (`data/processed/live/*.parquet`), mount them at `/app/data/processed`; otherwise EMBER automatically operates on committed `docs/audit/` artifacts and queries Open-Meteo archive history plus live FastAPI scoring.

---

## Testing & Verification

```bash
ruff check src tests
pytest tests/ -v
```

---

## Anti-Leakage Guarantee

Time-series geospatial ML requires strict separation against lookahead and spatial leakage:
- **Chronological Separation:** `max(Train Dates) < min(Val Dates) < max(Val Dates) < min(Test Dates)`
- **Strict Backward Lagging:** Features only reference days `t - k` (`k >= 1`); observation day `t` targets never leak into features.
- **Automated Checks:** `tests/test_leakage.py` enforces split and lookahead invariants in CI.
