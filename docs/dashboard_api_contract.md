# FastAPI Dashboard API Contract (`src/api/main.py`)

**Audited:** 2026-12-03 against `src/api/main.py` (242 lines).

---

## 1. Current Status & Blocking Import Issue

`src/api/main.py` currently fails on import with:
```text
ImportError: cannot import name 'API_TITLE' from 'src.config'
```
Additional stale Week-1 mismatches inside `src/api/main.py`:
1. Imports `API_TITLE`, `API_VERSION`, `FEATURE_COLUMNS`, `GRID_SIZE_DEG`, `SAVED_MODELS_DIR` from `src.config` (none are defined in `src/config.py`).
2. Imports `CalibratedWildfireModel` from `src.models.calibrate` (removed in Week 2).
3. Calls `coords_to_grid_id(request.latitude, request.longitude, GRID_SIZE_DEG)` with 3 arguments; `src/data/grid.py:coords_to_grid_id(lat, lon)` accepts 2 arguments.
4. `WeatherInput` lists 20 Week-1 prototype features (including `relative_humidity_pct`, `wind_speed_kmh`, `temp_min_c`), whereas frozen Model v1 (`configs/model_v1_frozen.yaml`) uses 21 features derived solely from FIRMS history, calendar/coordinates, Open-Meteo `tmax`/`precip`, and KBDI.
5. Thresholds in `_classify_risk_level()` use prototype values (`>=0.70` Extreme, `>=0.45` High, `>=0.20` Moderate, `<0.20` Low) rather than `configs/tiers_v1_frozen.yaml` (`P90=0.133950`, `P97=0.273928`, `P99.5=0.469649`).

---

## 2. Exact Endpoints & Pydantic Schemas (`src/api/main.py`)

### `GET /health`
- **Response (`HealthResponse`)**:
  ```json
  {
    "status": "string",
    "model_loaded": true,
    "version": "string",
    "uptime_timestamp": "ISO-8601 UTC string"
  }
  ```

### `GET /info`
- **Response (untyped dict)**:
  ```json
  {
    "title": "string",
    "version": "string",
    "grid_resolution_deg": 0.5,
    "feature_count": 20,
    "features": ["..."],
    "model_summary": {}
  }
  ```

### `POST /predict`
- **Request (`PredictionRequest`)**:
  - `latitude: float` (`-90.0 <= lat <= 90.0`, default `31.25`)
  - `longitude: float` (`-180.0 <= lon <= 180.0`, default `77.50`)
  - `features: WeatherInput` (20 fields: `temp_max_c`, `temp_min_c`, `precip_24h_mm`, `relative_humidity_pct`, `wind_speed_kmh`, `kbdi`, `kbdi_delta_7d`, `temp_max_rolling_mean_7d`, `precip_rolling_sum_14d`, `precip_rolling_sum_30d`, `rh_rolling_min_7d`, `wind_rolling_max_7d`, `fire_count_lag_1d`, `fire_count_lag_3d`, `fire_count_lag_7d`, `fire_sum_30d`, `neighbor_fire_count_lag_1d`, `day_of_year_sin`, `day_of_year_cos`, `month`)
- **Response (`PredictionResponse`)**:
  ```json
  {
    "grid_id": "string",
    "latitude": 31.25,
    "longitude": 77.50,
    "fire_probability": 0.4215,
    "risk_level": "Moderate",
    "is_fire_warning": false,
    "prediction_time": "ISO-8601 UTC string"
  }
  ```
- **Errors**: `503 Service Unavailable` if `model` is not loaded in `model_bundle`; `422 Unprocessable Entity` on invalid bounds/types.

### `POST /predict/batch`
- **Request**: `list[PredictionRequest]`
- **Response**: `list[PredictionResponse]`

### `POST /explain`
- **Request**: `PredictionRequest`
- **Response (`ExplanationResponse`)**:
  ```json
  {
    "grid_id": "string",
    "fire_probability": 0.4215,
    "risk_level": "Moderate",
    "top_risk_drivers": [
      {"feature": "string", "impact": 0.25, "direction": "increases_risk"}
    ],
    "top_mitigating_factors": [
      {"feature": "string", "impact": -0.15, "direction": "decreases_risk"}
    ]
  }
  ```
- **Errors**: `503 Service Unavailable` if `model` is not loaded.
