# Wildfire Early Alert (PS-113) - Decision Log

**Last Updated:** 2026-10-10  
**Project:** Wildfire Early Alert System for India (2015–2025)

---

## 1. Frozen Decisions (Week 1)

| ID | Date | Decision | Rationale | Evidence File | Owner | Status |
|---|---|---|---|---|---|---|
| **D1** | 2026-10-10 | Fire-type filter: retain `type == 0` (presumed vegetation fires). | Phase 1 audit verdict is `EXISTS` (94.40% retained). Non-zero codes (2, 3) represent static industrial/other thermal anomalies. | `docs/data_audit_firms.md` | Team | `frozen` |
| **D2** | 2026-10-10 | Detection confidence threshold set to `confidence >= 30`. | Retains 884,467 / 923,584 records (95.76%), eliminating low-confidence sensor noise while preserving valid ignitions. | `docs/data_audit_firms.md` | Team | `frozen` |
| **D3** | 2026-10-10 | Spatial grid: 0.5° resolution over lat [6.0, 38.0], lon [67.0, 98.0] (3,968 candidate cells). Inclusion rule `inside_share >= 0.50` (EPSG:6933) keeps 1,167 cells capturing 97.16% of total filtered detections. | Measured cell count is 1,167. Only 2.67% of in-India detections lost in dropped border cells (well within <10% ceiling). | `docs/audit/grid_summary.csv` | Team | `frozen` |
| **D4** | 2026-10-10 | Labels: `new_fire_next_48h(c,t) = 1` if cell has ≥1 kept detection on UTC dates t+1 or t+2 and none on t-2, t-1, t; primary evaluation set contains only cell-days with no detection on t-2..t; `fire_next_48h(c,t) = 1` if ≥1 detection on t+1 or t+2 (all cell-days). | Standardizes operational early warning for new ignitions versus continuous burn monitoring. | `src/config.py` | Team | `frozen` |
| **D5** | 2026-10-10 | Temporal splits: Train 2015-01-03 to 2022-12-29; Val 2023-01-01 to 2023-12-29; Test 2024-01-01 to 2025-12-29; with 2-day buffer gaps (Dec 30–31) between splits. | Prevents temporal leakage given the 2-day forward label horizon and 3-day lookback window. | `src/config.py`, `tests/test_config.py` | Team | `frozen` |
| **D6** | 2026-10-10 | Weather harvesting: Open-Meteo Archive API with `temperature_2m_max` + `precipitation_sum` only. Resumable per-cell Parquet cache (`data/raw/weather/cells/{cell_id}.parquet`), rolling-window quota ledger with 80% safety caps (480 weight/min, 4,000/hr, 8,000/day; daily reset at 00:00 UTC). Paced schedule at ~63 cells/hour (1 cell every ~57–60s), 127 cells/day over ~9–10 days. | Stop Gate 2 FAIL (>3 days) resolved by selecting Option C (phased background fetch). Rejected Option A (spatial sampling on 2015–2025 fire counts leaks test labels and inflates PR-AUC), D, and E. Extended variables (humidity, wind) postponed; direct Copernicus CDS ERA5 bulk ingestion to be evaluated in Week 2. | `docs/data_audit_weather.md`, `docs/audit/weather_probe.csv` | Team | `frozen` |
| **D7** | 2026-10-10 | Deduplication: drop duplicates on `(latitude, longitude, acq_date, acq_time, satellite)`, keeping first. | Eliminates duplicate telemetry across archive files. | `docs/data_audit_firms.md` | Team | `frozen` |
| **D8** | 2026-10-10 | Day boundary definition: UTC `acq_date` and Open-Meteo `timezone=GMT`. | Ensures consistent temporal alignment across disparate global satellite and meteorological datasets. | `src/config.py`, `docs/data_audit_weather.md` | Team | `frozen` |
| **D9** | 2026-10-10 | Satellite sensor fusion: combine MODIS Terra (morning pass) and Aqua (afternoon pass) detections. | Maximizes temporal sampling of diurnal wildfire cycles. | `docs/data_audit_firms.md` | Team | `frozen` |
| **D10** | 2026-10-10 | Out-of-grid handling: detections outside kept cells (3,275 outside boundary, 22,233 in dropped border cells) are excluded from ML panel and documented. | Maintains strict spatial boundary consistency across panel matrix. | `docs/audit/grid_coverage.csv` | Team | `frozen` |
| **D11** | 2026-10-10 | KBDI parameters: mean annual precipitation calculated from training period (2015–2022) only; drought index recursive spin-up starts 2014-01-01. | Eliminates lookahead leakage from test/validation rainfall into historical drought calculations. | `src/config.py` | Team | `frozen` |
| **D12** | 2026-11-09 | KBDI formulation: standard USDA Forest Service (Keetch & Byram 1968, SE-38) differential equation verified against NOAA/Texas A&M benchmarks. Interception: 0.20 inches per consecutive spell. Temperature floor: 50°F (10°C). | Two independent literature sources (USDA SE-38 and NOAA NWS KBDI guide) confirm exact mathematical constants (800, 0.968, 0.0486, 8.30, 0.001, 10.88, -0.0441). | `src/features/kbdi.py`, `docs/decisions.md` | Himanshu | `frozen` |
| **D13** | 2026-11-09 | KBDI initialization and rain-day threshold: spin-up initial value Q0 = 0 on 2014-01-01; rain-day defined as precipitation >= 0.254 mm (0.01 in). 2014 spin-up values discarded. | 365-day recursive spin-up through 2014 monsoon completely eliminates initial condition sensitivity prior to 2015 study start. | `src/config.py`, `src/features/kbdi.py` | Himanshu | `frozen` |
| **D14** | 2026-11-08 | Prototype test archival: archive obsolete prototype unit tests (`tests/test_*.py`) alongside prototype data modules in `archive/prototype_v0/tests/`. | Unblocks test runner so only the active Day 0 configuration suite runs; new replacement tests will be introduced sequentially in Days 2-6. | `pyproject.toml`, `tests/test_config.py` | Himanshu | `frozen` |
| **D15** | 2026-11-10 | Partial windows at start of 2015: compute 7-day (`fire_count_7d`, `neighbour_fire_7d`) and 30-day (`fire_count_30d`) windows over available 2015-01-01..t days rather than dropping or imputing NaNs. | Affects 4,668 rows (4 dates: 2015-01-03..2015-01-06) for 7d features and 31,509 rows (27 dates: 2015-01-03..2015-01-29) for 30d features; avoids NaNs and preserves training start date `2015-01-03`. | `src/features/fire_features.py`, `tests/test_fire_features.py` | Himanshu | `frozen` |
| **D16** | 2026-11-10 | Imbalance handling for Model v1: select **plain** XGBoost (no `scale_pos_weight`, no negative subsampling). | On 2023 val (`new_fire_next_48h`, single year), `xgb_v0_plain` ranks first on PR-AUC (0.2478), Recall@10% (0.4257), and Brier (0.041241 vs 0.041292 prior-corrected `sub20` and 0.162568 `spw`). Variant differences are `< 0.005` PR-AUC (0.0044 spread). | `docs/audit/model_v0_comparison.csv`, `docs/runs.csv` | Himanshu | `frozen` |
| **D17** | 2026-11-10 | Copernicus CDS ERA5 extended variables (humidity, wind): **No for Model v1.** | `derived-era5-single-levels-daily-statistics` computes dynamically with variable multi-hour queue latency and 1-month request chunking (~144 jobs for 12 years); Open-Meteo `tmax`/`precip`/`kbdi` provides a cleaner path for v1. | `docs/era5_note.md` | Himanshu | `frozen` |
| **D18** | 2026-11-10 | Weather temperature validation bounds widened to `[-60.0, 60.0]` °C (`TMAX_MIN_C`, `TMAX_MAX_C` in `src/config.py`). | Initial `-20.0` °C floor rejected 5 valid high-altitude Himalayan/Ladakh grid cells (`-20.6` °C to `-28.2` °C); centralizing in config ensures consistency across ingestion, validation, and feature extraction. | `data/raw/weather/weather_failed.csv`, `src/config.py`, `tests/test_weather.py` | Himanshu | `frozen` |
| **D19** | 2026-11-11 | Model v0 dev predictions scope: store **2023 validation primary-set rows only** (`373,605` rows, `burning_prev3 == False`) in `model_v0_dev.parquet`. | Matches `xgb_v0_plain` training domain (`new_fire_next_48h`), excludes in-sample train and locked test rows, and achieves exact `90.00 / 7.00 / 2.50 / 0.50%` tier calibration. | `configs/tiers_v0_preview.yaml`, `docs/schemas.md`, `tests/test_v0_dev_predictions.py` | Himanshu | `frozen` |
| **D20** | 2026-11-21 | Model v1 Winner Selection and Freezing: `xgb_v1_G3_tuned` (21 features, 455 trees, max_depth=10, lr=0.05, colsample=0.6, lambda=20.0). Artifact SHA-256s: `model.json` (`7bc35c76e25cd7b3c1f325083cc07c70bc271d50995540ff70d434778068b385`), `features.json` (`4d81ce84c6b5157ae53c349afc7a6be979a4f0ca14e8b1f1f23c9fdb567123ce`), `fit_dates.json` (`1455be2b0a72ea2c101b15a7396b337172081a269971186ff3a5b2e72f2acf7d`), `params.json` (`04f79cf9da6176f17bb42b5857fb387dae9bc09d383218d279257b6aca610c15`), `version.txt` (`1f9530a5ed49d4fcb7f6efb6713cbc53ec8abacdb9291b70f5788870a2e4f0f1`). | Ranked 1st in Phase D full-cell ablation (PR-AUC: 0.278369, Recall@10%: 0.4328, +0.0585 over Climatology). Significant gains across bootstrap contrasts; all 1,167 cells validated. | `docs/audit/full_run_diagnostics.md`, `models/model_v1/checksums.json` | Team | `frozen` |

---

## 2. External Data Source Provenance

- **India State Boundaries:** DataMeet Maps Repository (`States/Admin2.shp`, `Admin2.shx`, `Admin2.dbf`, `Admin2.prj`, `Admin2.cpg`)
  - Source URL: `https://raw.githubusercontent.com/datameet/maps/master/States/`
  - Download Date: 2026-10-10
  - Projected National Area (EPSG:6933): 3,270,089.99 km² (36 States & UTs)
- **NASA FIRMS MODIS C6.1:** `data/raw/firms/fire_archive_M-C61_808434.csv` (923,584 raw detections, 2015–2025)
- **Open-Meteo Historical Weather:** `https://archive-api.open-meteo.com/v1/archive` (ERA5/ERA5-Land reanalysis, 2014–2025)

---

## 3. Deferred Decisions

| ID | Open Question | Reason Deferred | Owner | Target Week |
|---|---|---|---|---|
| **DEF-1** | Local IST Day Boundary (+5:30 offset) vs UTC | Requires analyzing diurnal FIRMS detection distribution against ERA5 hourly reanalysis to confirm if local solar day reduces classification error. | Team | Week 2 |
| **DEF-2** | Island Territory Dedicated Sub-Grids (Andaman & Lakshadweep) | Island cells have `inside_share < 0.50` at 0.5° resolution; regional fine-mesh subgridding deferred to operational dashboard phase. | Team | Week 4 |
| **DEF-3** | VIIRS 375m High-Resolution Sensor Fusion | Initial ML baseline is calibrated on 11-year MODIS archive; VIIRS integration evaluated as extension deliverable. | Team | Post-Week 4 |

---

## 4. Dashboard Redesign Decisions (EMBER UI)

| ID | Decision | Alternatives Considered | Rationale | Status |
|---|---|---|---|---|
| **D21** | Keep Streamlit frontend (`src/dashboard/`) with dark-only EMBER design system (`theme.py` + `.streamlit/config.toml`) | React / Next.js SPA; Dash | Preserves single-language Python stack (`pyproject.toml` / `requirements.txt`), keeps all data/API tooling Python-native, and satisfies dark-only Apple HIG visual polish without splitting the repo stack. | Active |
| **D22** | Single palette token source in `src/dashboard/theme.py` (no hex literals outside `theme.py`) | Scattered CSS / Plotly color literals | Enforces consistent obsidian dark surfaces (`#101114` canvas, `#1A1B20` card, `#FF6B35` accent), accessible contrast, and semantic consistency across maps, charts, chips, and HTML components. Automated test enforces zero external hex literals. | Active |
| **D23** | Map frozen Model v1 `Critical` tier (`>= 0.469649`, 2023 val P99.5) from `configs/tiers_v1_frozen.yaml` to UI band `"Extreme"` (`Low \| Moderate \| High \| Extreme`) | Custom heuristic cutoffs (`0.25 / 0.50 / 0.75`) | Ensures every risk band matches frozen Model v1 validation calibration percentiles (`P90=0.133950`, `P97=0.273928`, `P99.5=0.469649`) without altering model calibration or leakage invariants. | Active |
| **D24** | Place EMBER page modules in `src/dashboard/views/` routed via `st.navigation(..., position="hidden")` in `src/dashboard/app.py` | Keeping modules in `src/dashboard/pages/` | Prevents Streamlit's legacy MPA v1 directory scanner from bypassing `app.py` global CSS/sidebar injection on direct URL deep links (`/geospatial`, `/risk-analytics`, etc.). | Active |
| **D25** | Fix broken Week-1 imports & 2-arg `coords_to_grid_id` call in `src/api/main.py` while keeping Pydantic response contracts unchanged | Leaving `/predict` + `/explain` offline | Required for live dashboard inference & TreeSHAP waterfall diagnostics against `/predict` and `/explain` without altering external response schemas. | Active |
| **D26** | Full-width desktop shell (`max-width: none`, `260px` macOS source-list sidebar, unified hairline telemetry strip, unboxed split stages, header connection pill) | Centered `1400px` container + 4 boxed KPI cards + bottom sidebar status | Eliminates wasted horizontal space on `1440px`/`1920px` displays, subordinates chrome to the centerpiece geospatial map, avoids double-bordered boxes (`boxes.md`), and keeps live API status visible in the page utility header (`sidebars.md`). | Active |
| **D27** | Adaptive Light-default + Dark-graphite Liquid Glass design system (`theme.py` dual palettes, `CartoDB Positron` / `DarkMatter`, `data_table.py`, query-param `?theme=` persistence) | Static dark-only theme + light-locked `st.dataframe` canvas | Implements Apple Liquid Glass strictly on floating functional layers (`sidebar`, `ember-telemetry-strip`, `ember-glass-panel`, `ember-glass-legend`, `geo_filter_toolbar`) with `prefers-reduced-transparency`/`prefers-reduced-motion` fallbacks and crisp Light/Dark parity across all widgets & tables. | Active |
