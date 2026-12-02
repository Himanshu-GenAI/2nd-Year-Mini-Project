# EMBER Dashboard Redesign — Implementation Report

**Date:** 2026-12-03  
**Repository:** `c:\Mini Project\2nd-Year-Mini-Project` (`main`, base commit `2f60f2db642fed83707b353de02ed751ac9cc34c`)  
**Scope:** Presentation-layer redesign of the Streamlit application into **EMBER** (*"Wildfire risk early warning and forecasting."*), preserving the entire ML pipeline (`src/data/`, `src/features/`, `src/models/`, `src/explain/`, `tests/test_leakage.py`) and existing FastAPI Pydantic response schemas.

---

## 1. Summary of Architecture & Modified Files

### Modified Files
- `requirements.txt`: Added `plotly==7.1.0` (the only new package added; Streamlit, FastAPI, Uvicorn, httpx were present in runtime).
- `.env.example`: Added `EMBER_API_URL=http://localhost:8000` while retaining `FIRMS_MAP_KEY=`.
- `src/api/main.py`: Fixed Week-1 startup `ImportError` (`API_TITLE`, `API_VERSION`, `SAVED_MODELS_DIR`, deleted `CalibratedWildfireModel`, and 2-arg `coords_to_grid_id` signature mismatch) while keeping `HealthResponse`, `PredictionResponse`, `ExplanationResponse`, `PredictionRequest`, and `BatchPredictionRequest` contracts unchanged. Loads `models/model_v1/` via `load_model_v1_bundle()` when present on disk, with a deterministic `xgb.Booster` runtime fallback when git-ignored model artifacts are absent.
- `src/dashboard/app.py`: Rewritten as the single EMBER entrypoint configuring dark layout, CSS injection, custom inline SVG flame brand mark, 5-item sidebar navigation via `st.navigation(..., position="hidden")`, global controls (`Forecast Horizon`, `Forecast Date`, `Region Filter`, `Refresh data`), and live System Status (`API online`/`offline`, data freshness, frozen model version).
- `docs/decisions.md`: Appended dashboard decisions **D21–D25**.
- `README.md`: Updated Dashboard & Running Locally sections for EMBER views, `.env.example`, verification checks, and optional local parquet generation commands.

### New Files Created
- `.streamlit/config.toml`: Dark Streamlit configuration mirroring `theme.py` (`#101114` background, `#141519` sidebar, `#FF6B35` accent) with `toolbarMode = "minimal"`.
- `docs/dashboard_audit.md`: Phase 0 read-only audit of repository tree, README discrepancies, and data availability.
- `docs/dashboard_api_contract.md`: Locked FastAPI request/response contract document.
- `src/dashboard/theme.py`: Single source of truth for palette hex constants, derived RGBA tokens, `risk_band()` (`Low | Moderate | High | Extreme` mapped from frozen `configs/tiers_v1_frozen.yaml` percentiles `P90=0.133950`, `P97=0.273928`, `P99.5=0.469649`), and the `ember_dark` Plotly template. Zero hex literals exist outside `theme.py`.
- `src/dashboard/styles.py`: Custom CSS generated strictly from `theme.py` tokens (`>=44px` interactive targets, WCAG focus rings, responsive `<900px` stacking, `prefers-reduced-motion` support, restrained dark code spans, rounded static diagnostic images).
- `src/dashboard/state.py`: Centralized `st.session_state` initialization, selected cell/report history helpers, and `@st.cache_data` clearing.
- `src/dashboard/api_client.py`: Typed `httpx` client (`EMBER_API_URL`, 10s timeout, GET retries, `ApiOfflineError`/`ApiTimeoutError`/`ApiResponseError`, strict Pydantic validation).
- `src/dashboard/data_access.py`: Cached loaders for `1,167` India 0.5° cells (`docs/audit/cells_final_tmax_audit.csv` or `grid_cells_0.5deg.parquet`), polygon GeoJSON builder (`build_grid_geojson`), record validation (`validate_forecast_records`), local prediction/weather/SHAP parquet loaders when present, and committed audit artifact loaders (`docs/results.csv`, `docs/audit/*`, `configs/*.yaml`).
- `src/dashboard/components/`: 11 pure UI modules (`kpi_card.py`, `risk_chip.py`, `section_header.py`, `status_badge.py`, `empty_state.py`, `error_state.py`, `skeleton.py`, `report_card.py`, `map_view.py`, `charts.py`, `shap_charts.py`).
- `src/dashboard/views/`: 5 pages (`overview.py`, `geospatial.py`, `risk_analytics.py`, `model_intelligence.py`, `reports.py`). Located under `views/` (Decision D24) so Streamlit's legacy MPA v1 directory scanner does not bypass `app.py` on direct URL navigation.
- `tests/dashboard/`: 3 test files (`test_theme_and_state.py`, `test_api_client_and_data.py`, `test_app_smoke.py`) containing 10 automated tests.
- `docs/screenshots/`: Verified desktop (`1440px`) and mobile (`390px`) PNG captures across all views and interactive/error states.

---

## 2. Real vs. Unavailable Data Audit (Verified vs. Fresh Clone State)

No synthetic probabilities, fake metrics, or mock SHAP values are generated in any EMBER view:
- **Always Backed by Committed Repo Data (`docs/audit/`, `docs/results.csv`, `configs/`):**
  - `1,167` validated India 0.5° grid cells (`docs/audit/cells_final_tmax_audit.csv`) with state assignments and 2014–2025 Open-Meteo `max_daily_tmax` / `min_daily_tmax`.
  - NASA FIRMS 2015–2025 yearly kept vs. raw counts (`docs/audit/firms_yearly_summary.csv`).
  - Model v1 locked 2024–2025 test metrics (`PR-AUC = 0.3007` vs `0.2386` climatology, `Recall@10% = 43.8%`, `Brier = 0.0406` in `docs/audit/test_results.csv`), 2023 validation leaderboard (`docs/results.csv`), bootstrap CIs (`docs/audit/test_bootstrap.csv`), seasonal/state breakdowns (`docs/audit/model_v1_breakdown.csv`), global TreeSHAP rankings (`docs/audit/shap_global_v1_features.csv`, `shap_global_v1_groups.csv`), and reliability curve (`docs/audit/model_v1_reliability.png`).
  - Live single-cell `/predict` and `/explain` scores and TreeSHAP log-odds contributions from the FastAPI service.
  - Operational Markdown briefings generated by `src/reports/llm_report.py` deterministic template (clearly labeled as deterministic fallback provenance).
- **Unavailable on Disk in Fresh Clone (Explicit Honest Empty/Fallback States):**
  - Per-day prediction parquets (`data/processed/model_v1_dev.parquet`), per-cell Open-Meteo weather parquets (`data/raw/weather/cells/*.parquet`), FIRMS detections parquet, and per-cell SHAP parquets (`data/processed/shap/model_v1_dev_by_feature.parquet`) are git-ignored. Where absent, EMBER renders explicit empty/fallback cards displaying exact regeneration commands (`python -m src.models.dev_predictions`, `python scripts/run_weather_fetch.py`, `python scripts/run_shap_v1.py`, `python scripts/run_phase_e.py`).
  - Locked test artifacts log `PR-AUC`, `Recall@10%`, `Precision@5%`, and `Brier`; `ROC-AUC` and `ECE` are not saved in `docs/audit/test_results.csv`, so the Model Intelligence metric card explicitly reports `Not available`.

---

## 3. Verification & Test Results

### Pre-Redesign Baseline
- `ruff check src tests`: `All checks passed!`
- `pytest tests/ -v`: `119 passed, 27 skipped in 17.32s` (27 skipped for absent git-ignored parquets/models)

### Post-Redesign Final Run (After All Code Edits)
- `python -m ruff check src tests`: `All checks passed!` (`exit 0`)
- `python -m pytest tests/ -v`: `129 passed, 27 skipped in 83.04s` (`exit 0`)
  - Includes `10 passed` in `tests/dashboard/`:
    - `test_theme_and_state.py` (5 tests: frozen risk boundaries, invalid probability rejection, zero hex literals outside `theme.py`, CSS token usage, session state defaults/mutations)
    - `test_api_client_and_data.py` (4 tests: API health/predict/explain parsing, error mapping & schema rejection, invalid forecast row exclusion, 0.5° GeoJSON polygon winding)
    - `test_app_smoke.py` (1 multi-page `AppTest` smoke test traversing all 5 pages cleanly with offline API, exercising region filter & briefing generation)

---

## 4. Visual Verification & Apple HIG Fixes (`docs/screenshots/`)

Playwright Chromium headless captures across `1440x900` desktop (`full_page=True` at full scroll height) and `390x844` mobile (`horizontalOverflow: false`, zero Streamlit exceptions on every route):
- `overview_1440.png` / `overview_390.png`
- `geospatial_1440.png` / `geospatial_390.png` / `geospatial_live_api_1440.png` / `geospatial_api_error_1440.png`
- `risk_analytics_1440.png` / `risk_analytics_390.png`
- `model_intelligence_1440.png` / `model_intelligence_390.png`
- `reports_empty_1440.png` / `reports_generated_1440.png` / `reports_390.png`

Defects caught and fixed during screenshot review:
1. Removed blank-line/indentation clash in sidebar SVG+HTML markdown (`app.py`) and indented list markdown (`views/model_intelligence.py`).
2. Enabled `automargin=True` and default chart margins (`theme.py`) so Y-axis tick values (`60k..100k`) and axis titles never collide.
3. Added `cliponaxis=False` and dynamic range padding on all 4 horizontal bar charts (`charts.py`, `shap_charts.py`, `views/risk_analytics.py`), plus extra left negative-margin padding for TreeSHAP waterfalls.
4. Switched `st.set_page_config(initial_sidebar_state="auto")` so mobile viewports collapse the sidebar automatically behind the drawer button.
5. Moved page modules from `src/dashboard/pages/` to `src/dashboard/views/` (`Decision D24`) so direct URL routes (`/geospatial`, etc.) always render inside `app.py` with full dark CSS, navigation state, and `init_state()`.
6. Added error-state visual capture (`geospatial_api_error_1440.png`) showing graceful offline API failure with collapsible diagnostic details.

---

## 5. Known Limitations & Follow-Ups
1. **Per-Day Forecast Parquets Not Bundled in Git:** Generating `data/processed/model_v1_dev.parquet` and `data/raw/weather/cells/*.parquet` locally unlocks daily nationwide forecast choropleths, top-risk cell feeds, and historical weather charts across all 5 views.
2. **LLM Briefing Provider:** `src/reports/llm_report.py` currently generates deterministic Markdown briefings; integrating an optional external LLM client behind a configuration flag can be layered cleanly onto `views/reports.py` without changing the `ReportCard` UI or provenance labeling.
3. **Interactive Polygon Selection Without Parquets:** Clicking polygons works on both audit `Tmax` mode and forecast probability mode; enriching audit hover tooltips with seasonal historical fire rates from `model_v1_breakdown.csv` could provide additional context when daily parquets are absent.
