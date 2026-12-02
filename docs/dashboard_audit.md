# Phase 0 — Read-Only Audit Report (`2nd-Year-Mini-Project`)

**Audit Date:** 2026-12-03  
**Repository:** `https://github.com/Himanshu-GenAI/2nd-Year-Mini-Project` (`main`, commit `2f60f2db642fed83707b353de02ed751ac9cc34c`)  
**Rule Applied:** Read-only inspection performed prior to any code edits. Where README / prompt assumptions diverged from code and committed audit artifacts, verified code and audit artifacts govern.

---

## 1. Real Directory Tree (Top-Level & Active Modules)

```text
2nd-Year-Mini-Project/
├── .env.example                 # Contains only: FIRMS_MAP_KEY=
├── .github/workflows/ci.yml     # Python 3.13, pip install -r requirements.txt, ruff check src tests, pytest
├── pyproject.toml               # ruff (line-length=120, E/F/I ignore E501, exclude archive/.venv), pytest testpaths=["tests"]
├── requirements.txt             # 42 pinned ML/GIS/test packages (NO streamlit, plotly, fastapi, uvicorn, httpx)
├── README.md                    # Describes 0.25° grid & prototype module names (see discrepancies below)
├── archive/prototype_v0/        # Archived Week-1 prototype modules and tests (excluded from ruff)
├── configs/
│   ├── model_v1_frozen.yaml     # Frozen Model v1 (xgb_v1_G3_tuned, 21 features, 455 trees, SHA-256 hashes)
│   ├── tiers_v1_frozen.yaml     # Frozen 2023 val percentile cutoffs: P90=0.133950, P97=0.273928, P99.5=0.469649
│   └── tiers_*_preview.yaml     # Earlier v0/v1 preview tier configs
├── data/                        # Git-ignored binaries; only .gitkeep files exist in fresh clone
│   ├── raw/{firms,weather}/.gitkeep
│   └── processed/.gitkeep       # NOTE: grid_cells_0.5deg.parquet, features.parquet, model_v1_dev.parquet absent on disk
├── models/                      # Does NOT exist on disk in fresh clone (git-ignored)
├── docs/
│   ├── decisions.md             # Frozen decisions D1–D20 + external provenance
│   ├── era5_note.md             # Decision D17: CDS ERA5 rejected for v1; Open-Meteo Archive used
│   ├── schemas.md               # Canonical parquet schemas (detections, fire_cell_day, model_v0/v1_dev, shap)
│   ├── model_v1_report.md       # Complete Model v1 evaluation, ablation, bootstrap, slice breakdown
│   ├── results.csv / results.md # Validation leaderboard (25 runs)
│   ├── runs.csv                 # Run ledger
│   └── audit/                   # Rich committed CSV/MD/PNG audit tables:
│       ├── cells_final_tmax_audit.csv   # 1,167 India 0.5° cells (cell_id, state, max_daily_tmax, min_daily_tmax)
│       ├── test_results.csv             # Locked 2024–2025 test split results (360 metrics rows)
│       ├── test_bootstrap.csv           # Pooled, 2024, 2025 bootstrap contrasts vs climatology
│       ├── test_run_lock.json           # Test run lock COMPLETED / PASS
│       ├── model_v1_breakdown.csv       # Season, top-10 states, burning_prev3 slices
│       ├── shap_global_v1_features.csv  # Real global TreeSHAP mean |SHAP| for all 21 features
│       ├── shap_global_v1_groups.csv    # Real global TreeSHAP for 8 driver groups
│       ├── firms_yearly_summary.csv     # 2015–2025 FIRMS yearly raw vs kept counts
│       ├── confusion_matrices.md        # Operational confusion matrices at P90, P97, P99.5, 0.50
│       └── ...
├── src/
│   ├── config.py                # 0.5° grid (64×62, India 6..38°N, 67..98°E), 2015–2025 splits, Open-Meteo, KBDI
│   ├── data/
│   │   ├── firms.py             # Production NASA FIRMS MODIS C6.1 ingestion (no firms_ingest.py)
│   │   ├── grid.py              # 0.5° India grid utilities + prototype generate_grid_mesh()
│   │   ├── kbdi.py              # Re-exports USDA SE-38 KBDI from src/features/kbdi.py
│   │   ├── labels.py            # 48h forward labels (fire_next_48h, new_fire_next_48h) & split assignment
│   │   ├── quota.py             # Open-Meteo rolling rate-limit ledger
│   │   ├── weather.py           # Production resumable Open-Meteo Archive fetcher (tmax, precip only)
│   │   └── weather_fetch.py     # Earlier helper w/ broken import `grid_id_to_coords` + synthetic fallback
│   ├── features/
│   │   ├── registry.py          # Frozen 21-feature catalog with units, definitions, sources, causality flags
│   │   ├── base_features.py, fire_features.py, kbdi.py, labels.py, weather_features.py, build_features.py
│   ├── models/
│   │   ├── baselines.py         # ClimatologyModel (fit_climatology, predict_climatology)
│   │   ├── calibrate.py         # IsotonicRegression, quarterly blocked CV, Model v1 bundle I/O (SHA-256 verified)
│   │   ├── evaluate.py          # PR-AUC, Recall@10%, Prec@5%, Brier, reliability_table
│   │   ├── dataset.py, dev_predictions.py, diagnostics.py, features_io.py, train_v0.py, train_v1.py
│   │   └── train.py             # Legacy Week-1 trainer (broken imports against current src/config.py)
│   ├── explain/
│   │   ├── labels.py            # FEATURE_LABELS (21) and GROUPS (8 driver groups)
│   │   ├── shap_utils.py        # Helper explain_prediction() & get_global_feature_importance()
│   │   ├── shap_v0.py, shap_v1.py # Production TreeSHAP (log-odds units, additivity verified <= 1e-4)
│   ├── reports/llm_report.py    # Deterministic Markdown template generator (no live LLM API call)
│   ├── api/main.py              # Legacy Week-1 FastAPI app (CRASHES ON IMPORT — see Section 3)
│   └── dashboard/app.py         # Legacy Week-1 267-line prototype Streamlit app
└── tests/                       # 23 test files (146 collected tests; NO test_api.py or tests/dashboard/)
```

---

## 2. Discrepancies Between Prompt/README and Actual Repository

| Topic | Prompt / README Assumption | Actual Verified Codebase & Docs |
| --- | --- | --- |
| **Grid Resolution** | 0.25° (~27.5 km) | **0.5°** (`GRID_DEG = 0.5` in `src/config.py`, `1,167` kept Indian cells in `docs/decisions.md` D3). |
| **Weather Source & Vars** | Open-Meteo or ERA5 with temp, precip, RH, wind | Production `src/data/weather.py` uses **Open-Meteo Historical Archive** (`temperature_2m_max`, `precipitation_sum` only). `docs/era5_note.md` (D17) rejected CDS ERA5 & deferred RH/wind post-v1. `weather_fetch.py` has synthetic generator + broken `grid_id_to_coords` import. |
| **Model & Features** | `train.py` with persistence/logreg + `CalibratedWildfireModel` | Production Model v1 is `xgb_v1_G3_tuned` (**21 features** in `src/features/registry.py`, `src/models/train_v1.py`, `src/models/calibrate.py` with `IsotonicRegression` + SHA-256 bundle). `train.py` & `api/main.py` are stale Week-1 files. |
| **Split Dates** | Prompt notes `<2021 / 2021 / >=2022` in `train.py` | Frozen `src/config.py` splits: **Train** `2015-01-03..2022-12-29`, **Val** `2023-01-01..2023-12-29`, **Test** `2024-01-01..2025-12-29` (2-day Dec 30–31 gap). |
| **Target Labels** | `t+1, t+3, t+7` | **`fire_next_48h`** and **`new_fire_next_48h`** (`t+1` or `t+2`, `burning_prev3 == False` primary set). |
| **Risk Thresholds** | `tiers_v1_frozen.yaml` vs `api/main.py` | `configs/tiers_v1_frozen.yaml`: `Low (<0.133950)`, `Moderate (0.133950–0.273928)`, `High (0.273928–0.469649)`, `Critical (>=0.469649)` + `Already burning`. `api/main.py` & old `app.py` hardcoded `0.20 / 0.45 / 0.70`. |
| **Test Split Status** | README says test is locked | `docs/audit/test_run_lock.json` shows `run_test_once.py` was executed (`COMPLETED`, `PASS`), with real 2024–2025 test metrics in `docs/audit/test_results.csv` (`PR-AUC = 0.3007` primary / `0.5676` all). |
| **API & Data on Disk** | FastAPI runnable & parquets loaded | `src/api/main.py` fails to import (`ImportError: API_TITLE` from `src.config`). Binary `data/processed/*` & `models/model_v1/*` are git-ignored and absent on disk in this clone. |

---

## 3. Audit of Current `src/dashboard/app.py` (267 lines)

- **Libraries used**: `datetime`, `matplotlib.pyplot`, `numpy`, `pandas`, `streamlit`, `src.data.grid.generate_grid_mesh`, `src.data.kbdi.classify_kbdi_danger`, `src.reports.llm_report.generate_fire_risk_report`.
- **Structure**: Single-file script with 4 KPI metrics and 4 `st.tabs` (`Geospatial Risk Map`, `Cell Diagnostics & SHAP`, `Benchmarks & Calibration`, `Intelligence Briefing`). No multipage routing, no FastAPI client, no real data loading.
- **Hard-coded / Synthetic / Broken Items Found**:
  1. **Line 54–103 (`get_sample_grid_data`)**: Generates 100% synthetic `np.random.default_rng` weather/KBDI/risk over a small `30–34°N, 75–79°E` box instead of all-India `1,167` cells or FastAPI `/predict`.
  2. **Line 108**: Claims `"NASA FIRMS + ERA5 Weather + KBDI Drought Index"` (violates Decision D17 / `era5_note.md`).
  3. **Lines 121–123**: Hardcodes `delta="+3 today"`, `delta="Severe"`, `"Calibrated PR-AUC": "0.784"`, `delta="+0.21 vs baseline"`.
  4. **Lines 183–191**: Hardcodes 6 fake SHAP feature contributions (`+0.28`, `+0.19`, `+0.12`, `+0.07`, `-0.15`, `-0.22`) rendered via `matplotlib`.
  5. **Lines 215–223**: Fabricates benchmark table (`PR-AUC 0.784`, `ROC-AUC 0.895`, `ECE 0.024`); real Model v1 `val` PR-AUC is `0.2784` (`test` `0.3007`).
  6. **Lines 248–252**: Passes 3 hardcoded `shap_drivers` (`0.28`, `0.19`, `0.12`) into `generate_fire_risk_report()`.
  7. **No FastAPI calls, no error/empty/loading states, no unit consistency**.

---

## 4. Audit of `src/api/main.py`, `src/explain/shap_utils.py`, and `src/reports/llm_report.py`

- **`src/api/main.py`**: Defines `/health`, `/info`, `/predict`, `/predict/batch`, `/explain`. **Broken on import**: imports non-existent `API_TITLE, API_VERSION, FEATURE_COLUMNS, GRID_SIZE_DEG, SAVED_MODELS_DIR` from `src.config`, non-existent `CalibratedWildfireModel` from `src.models.calibrate`, and calls `coords_to_grid_id(lat, lon, GRID_SIZE_DEG)` with 3 args (actual takes 2). See `docs/dashboard_api_contract.md` for full schemas.
- **`src/explain/shap_utils.py`**: Exposes `explain_prediction(model, feature_names, instance_values, top_k=5)` returning `{top_risk_drivers, top_mitigating_factors, all_contributions}` and `get_global_feature_importance()`. Production `shap_v1.py` computes exact `shap.TreeExplainer` values in **log-odds margin units** across 21 features and 8 driver groups (`docs/audit/shap_global_v1_features.csv`, `shap_global_v1_groups.csv`).
- **`src/reports/llm_report.py`**: Exposes `generate_fire_risk_report(date_str, predictions_summary, top_high_risk_cells, dominant_shap_drivers, output_dir, save_to_file)`. **Important**: Despite docstring mentioning LLM APIs, it has **zero LLM API integration**—it is a 100% deterministic Markdown template formatter, and line 82 hardcodes `"ERA5 surface meteorological observations"`.

---

## 5. Installed Tooling & Baseline Verification

- **Python**: `3.14.2` (`C:\Users\DHRUV BHARDWAJ\AppData\Local\Programs\Python\Python314\python.exe`)
- **Installed Versions**:
  - `streamlit`: `1.67.0` (supports `st.navigation`, `st.Page`, `st.fragment`, `st.container(border=True)`)
  - `plotly`: `7.1.0`
  - `shap`: `0.54.1`
  - `xgboost`: `3.4.1`
  - `fastapi`: `0.136.0`, `uvicorn`: `0.44.0`, `httpx`: `0.28.1`
  - `folium`: `0.20.0`, `streamlit-folium`: `0.28.1`
  - `ruff`: `0.17.0`, `pytest`: `9.1.1`
- **`requirements.txt` gap**: Does **not** include `plotly` (or `streamlit`, `fastapi`, `uvicorn`, `httpx`).
- **Baseline Tests (`python -m pytest tests/ -v`)**: **119 passed, 27 skipped** in `17.32s` (27 skipped due to absent git-ignored `.parquet` and `models/model_v1/` files).
- **Baseline Lint (`python -m ruff check src tests`)**: **All checks passed**.

---

## 6. Apple Design Skill (`dickwu/apple-design-skill`) Summary

Loaded from `c:\Mini Project\.agents\skills\apple-design\SKILL.md` and HIG references (`accessibility.md`, `color.md`, `dark-mode.md`, `typography.md`, `layout.md`, `charting-data.md`, `charts.md`, `sidebars.md`, `maps.md`, `loading.md`, `feedback.md`, `writing.md`, `machine-learning.md`, `generative-ai.md`, `designing-for-macos.md`, `cross-platform.md`):
- **Core Thesis**: Restrained dark obsidian command surface (`#101114` canvas, `#141519` sidebar, `#1A1B20` surface, `#222329` elevated) with a single restrained accent (`#FF805E`), 4/8px spacing discipline, 1px borders (`#303138`), and zero decorative drop shadows or neon gradients.
- **Accessibility Floor**: `>= 4.5:1` contrast for small text (`#F5F5F7` and `#A1A1AA` on `#1A1B20` / `#222329`), `>= 44px` interactive touch/click targets, `prefers-reduced-motion` support, visible focus rings (`#FF805E` at 40% alpha), and redundant text/icon encoding on every risk band and SHAP direction.
- **ML/AI Honesty (`machine-learning.md`, `generative-ai.md`)**: Explicit data provenance, calibration & log-odds context, honest "Not available" / template-fallback disclosure, and clear error/empty states without tracebacks.
