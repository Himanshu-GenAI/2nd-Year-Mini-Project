# 🔥 Wildfire Risk Early Warning & Forecasting System
*2nd-Year Mini Project*

An operational machine learning system for wildfire hazard risk forecasting, combining NASA FIRMS active fire satellite archives, ERA5 surface meteorological observations, and the recursive Keetch-Byram Drought Index (KBDI).

---

## 🏛️ Project Architecture

```text
2nd-Year-Mini-Project/
├── data/
│   ├── raw/          # firms/, weather/  (git-ignored)
│   └── processed/    # parquet, partitioned by year (git-ignored)
├── src/
│   ├── config.py         # grid size, paths, split dates, thresholds
│   ├── data/
│   │   ├── firms_ingest.py
│   │   ├── grid.py
│   │   ├── weather_fetch.py
│   │   └── kbdi.py
│   ├── features/
│   │   ├── build_features.py
│   │   └── labels.py
│   ├── models/
│   │   ├── baselines.py
│   │   ├── train.py
│   │   └── calibrate.py
│   ├── explain/shap_utils.py
│   ├── api/main.py       # FastAPI
│   ├── reports/llm_report.py
│   └── dashboard/app.py  # Streamlit
├── tests/                # pytest — incl. leakage checks
├── notebooks/            # exploration only, no production logic
├── docs/decisions.md
├── requirements.txt      # pinned versions
└── .github/workflows/ci.yml
```

---

## ⚙️ Core Components

1. **Spatial Mesh (`src/data/grid.py`):**
   - Discretizes geographical coordinates into regular $0.25^\circ$ spatial grid cells (~$27.5\text{ km}$).
   - Handles coordinate-to-grid mapping, centroid extraction, and Moore-neighborhood adjacency lookups.

2. **Data Ingestion (`src/data/`):**
   - **`firms_ingest.py`**: Ingests NASA MODIS/VIIRS thermal anomaly archives, filters low-confidence detections, and aggregates daily cell-level fire counts, max FRP, and day/night splits.
   - **`weather_fetch.py`**: Pulls historical daily weather reanalysis (temperature, precipitation, relative humidity, wind speed) from Open-Meteo with local caching and offline simulation fallback.
   - **`kbdi.py`**: Calculates the Keetch-Byram Drought Index ($0$ to $800$), modeling cumulative upper-soil duff moisture deficit with rain interception thresholding ($5.08\text{ mm}$).

3. **Feature Engineering & Labels (`src/features/`):**
   - **`labels.py`**: Generates strictly forward-shifted target labels ($t+1, t+3, t+7$) with lookahead protection.
   - **`build_features.py`**: Creates cyclical calendar encodings, rolling weather metrics, backward-looking fire lags ($1\text{d}, 3\text{d}, 7\text{d}$), and spatial neighbor fire propagation indicators. Parquet files are saved partitioned by year (`year=YYYY`).

4. **Modeling & Probability Calibration (`src/models/`):**
   - **`baselines.py`**: Persistence baseline, climatological frequency baseline, and logistic regression benchmarks.
   - **`train.py`**: Chronological train/validation/test pipeline with class-imbalance-aware XGBoost.
   - **`calibrate.py`**: Post-hoc probability calibration (Isotonic Regression / Platt Scaling) to minimize Expected Calibration Error (ECE).

5. **Explainability & Reports (`src/explain/` & `src/reports/`):**
   - **`shap_utils.py`**: TreeSHAP feature attributions decomposing risk into meteorological, drought, and historical drivers.
   - **`llm_report.py`**: Automated executive wildfire intelligence briefings for incident commanders and forestry managers.

6. **Serving & Dashboard (`src/api/` & `src/dashboard/`):**
   - **`api/main.py`**: FastAPI microservice exposing `/health`, `/info`, `/predict`, `/predict/batch`, and `/explain`.
   - **`dashboard/app.py` (EMBER — Wildfire Risk Early Warning and Forecasting)**: Adaptive Light (default) & Dark Liquid Glass Streamlit intelligence product built on `src/dashboard/theme.py`, `styles.py`, `state.py`, `api_client.py`, `data_access.py`, `components/`, and five views in `src/dashboard/views/`:
     - **Overview**: KPI summary strip, spatial grid overview / audit Tmax map, highest-risk cells or honest parquet status, tier share baseline, and 2015–2025 FIRMS trend.
     - **Geospatial Intelligence**: Interactive 0.5° India polygon Choroplethmap (`1,167` cells), FIRMS overlays, offline dark-canvas toggle, cell diagnostics, and live FastAPI `/predict` + `/explain` TreeSHAP waterfall inspection.
     - **Risk Analytics**: FIRMS multi-year activity, seasonal ignition rate & recall@10%, top-10 states by observed fire frequency, cell temperature climatology spread, per-cell Open-Meteo timeseries (when cached), spatial/thermal correlation heatmap, and CSV export.
     - **Model Intelligence**: Locked 2024–2025 test PR-AUC (`0.3007`), Recall@10% (`43.8%`), Brier (`0.0406`), baseline & bootstrap CI leaderboards, calibration tier hit-rates + reliability diagram, global & local TreeSHAP views, and chronological anti-leakage boundaries.
     - **Intelligence Reports**: Evidence-backed briefings via `src/reports/llm_report.py` deterministic template with transparent fallback provenance, Markdown download, and session history.

   Verified desktop (`1440px`, `1920px`) and mobile (`390px`) screenshots are stored under `docs/screenshots/` alongside the dashboard audit (`docs/dashboard_audit.md`) and implementation report (`docs/implementation_report.md`).

---

## 🚀 Getting Started

### 1. Installation & Configuration
Clone the repository, install dependencies, and copy the environment template:
```bash
git clone https://github.com/Himanshu-GenAI/2nd-Year-Mini-Project.git
cd 2nd-Year-Mini-Project
pip install -r requirements.txt
cp .env.example .env
# Optional: set EMBER_API_URL (default http://localhost:8000) and FIRMS_MAP_KEY
```

### 2. Run Leakage, Unit, and Dashboard Verification Tests
```bash
ruff check src tests
pytest tests/ -v
```

### 3. Generate Optional Local Parquets (If Working From a Fresh Clone)
Binary `.parquet` datasets and local `models/model_v1/` artifacts are git-ignored; EMBER renders committed audit CSVs/PNGs and live FastAPI inference out of the box, and unlocks local parquet panels when generated:
```bash
python scripts/run_weather_fetch.py        # Per-cell Open-Meteo archive parquets
python -m src.models.dev_predictions       # Per-day 2023 validation risk scores
python scripts/run_phase_e.py              # Locked test diagnostics & PNG plots
python scripts/run_shap_v1.py              # Global & per-cell TreeSHAP parquets
```

### 4. Launch the FastAPI Microservice
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive API documentation is accessible at: `http://localhost:8000/docs`

### 5. Launch the EMBER Streamlit Monitoring Dashboard
```bash
streamlit run src/dashboard/app.py
```
Open your browser at: `http://localhost:8501`

---

## 🛡️ Anti-Leakage Guarantee

Time-series geospatial ML is highly prone to lookahead bias and spatial autocorrelation leakage. This project enforces:
- **Chronological Separation:**
  $$\max(\text{Train Dates}) < \min(\text{Val Dates}) < \max(\text{Val Dates}) < \min(\text{Test Dates})$$
- **Strict Backward Lagging:** All lag features use $t-k$ ($k \ge 1$). Observations from day $t$ are never included in features for day $t$.
- **Automated CI Validation:** `tests/test_leakage.py` automatically checks and enforces these invariants on every push and pull request.
