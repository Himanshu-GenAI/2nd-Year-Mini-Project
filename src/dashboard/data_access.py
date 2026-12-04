"""Cached data access, validation, GeoJSON mesh builder, and audit loaders."""

from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yaml

from src.config import (
    DOCS_AUDIT_DIR,
    DOCS_DIR,
    GRID_DEG,
    GRID_PATH,
    LAT_MIN,
    LON_MIN,
    PROCESSED_DIR,
    PROJECT_ROOT,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
    WEATHER_DIR,
)
from src.dashboard.api_client import ApiClientError, get_api_client
from src.dashboard.theme import risk_band
from src.data.grid import make_cell_id
from src.explain.labels import FEATURE_LABELS, GROUPS

CELL_ID_RE = re.compile(r"^r(\d{2})c(\d{2})$")

CELLS_AUDIT_CSV = DOCS_AUDIT_DIR / "cells_final_tmax_audit.csv"
RESULTS_CSV = DOCS_DIR / "results.csv"
TEST_RESULTS_CSV = DOCS_AUDIT_DIR / "test_results.csv"
TEST_BOOTSTRAP_CSV = DOCS_AUDIT_DIR / "test_bootstrap.csv"
BREAKDOWN_CSV = DOCS_AUDIT_DIR / "model_v1_breakdown.csv"
SHAP_GLOBAL_FEATURES_CSV = DOCS_AUDIT_DIR / "shap_global_v1_features.csv"
SHAP_GLOBAL_GROUPS_CSV = DOCS_AUDIT_DIR / "shap_global_v1_groups.csv"
FIRMS_YEARLY_CSV = DOCS_AUDIT_DIR / "firms_yearly_summary.csv"
CELL_PLACES_CSV = PROJECT_ROOT / "src" / "dashboard" / "cell_places.csv"
MODEL_V1_FROZEN_YAML = PROJECT_ROOT / "configs" / "model_v1_frozen.yaml"
TIERS_V1_FROZEN_YAML = PROJECT_ROOT / "configs" / "tiers_v1_frozen.yaml"

PREDICTIONS_V1_PATH = PROCESSED_DIR / "predictions" / "model_v1_dev.parquet"
SHAP_LOCAL_V1_PATH = PROCESSED_DIR / "shap" / "model_v1_dev.parquet"
SHAP_LOCAL_FEAT_V1_PATH = PROCESSED_DIR / "shap" / "model_v1_dev_by_feature.parquet"
FIRE_CELL_DAY_PATH = PROCESSED_DIR / "fire_cell_day.parquet"
DETECTIONS_CLEAN_PATH = PROCESSED_DIR / "detections_clean.parquet"

LIVE_DIR = PROCESSED_DIR / "live"
LIVE_FORECAST_PATH = LIVE_DIR / "forecast_live.parquet"
LIVE_FIRE_DAY_PATH = LIVE_DIR / "fire_cell_day_live.parquet"
LIVE_DETECTIONS_PATH = LIVE_DIR / "detections_live.parquet"
LIVE_WEATHER_PATH = LIVE_DIR / "weather_live.parquet"
LIVE_SHAP_FEAT_PATH = LIVE_DIR / "shap_live_by_feature.parquet"


def _cell_id_to_geometry(cell_id: str) -> dict[str, float]:
    """Derive exact 0.5-degree cell bounds and centroid from canonical cell_id."""
    match = CELL_ID_RE.match(str(cell_id))
    if not match:
        raise ValueError(f"Invalid canonical cell_id: {cell_id!r}")
    row = int(match.group(1))
    col = int(match.group(2))
    if make_cell_id(row, col) != cell_id:
        raise ValueError(f"Cell ID normalization mismatch for {cell_id!r}")
    lat_min = LAT_MIN + row * GRID_DEG
    lat_max = lat_min + GRID_DEG
    lon_min = LON_MIN + col * GRID_DEG
    lon_max = lon_min + GRID_DEG
    return {
        "row": row,
        "col": col,
        "lat_c": round(lat_min + GRID_DEG / 2.0, 4),
        "lon_c": round(lon_min + GRID_DEG / 2.0, 4),
        "lat_min": round(lat_min, 4),
        "lat_max": round(lat_max, 4),
        "lon_min": round(lon_min, 4),
        "lon_max": round(lon_max, 4),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def load_cell_place_map() -> dict[str, str]:
    """Load verified GeoNames Indian town/locality names keyed by canonical cell_id."""
    if not CELL_PLACES_CSV.exists():
        return {}
    try:
        df = pd.read_csv(CELL_PLACES_CSV)
        if {"cell_id", "place_name"}.issubset(df.columns):
            return dict(zip(df["cell_id"].astype(str), df["place_name"].astype(str)))
    except Exception:
        pass
    return {}


def get_place_name(cell_id: str, state: str | None = None, include_state: bool = False) -> str:
    """Resolve a human-readable Indian place name for a cell_id (never exposes codes when mapped)."""
    cid = str(cell_id)
    place = load_cell_place_map().get(cid, cid)
    if include_state and state:
        return f"{place}, {state}"
    return place


@st.cache_data(ttl=3600, show_spinner=False)
def load_grid_metadata() -> tuple[pd.DataFrame, str]:
    """Load the 1,167 India 0.5-degree grid cells from parquet or committed audit CSV."""
    place_map = load_cell_place_map()
    if GRID_PATH.exists():
        df = pd.read_parquet(GRID_PATH)
        df["place_name"] = df["cell_id"].astype(str).map(place_map).fillna(df["cell_id"].astype(str))
        return df, "processed_parquet"

    if CELLS_AUDIT_CSV.exists():
        audit_df = pd.read_csv(CELLS_AUDIT_CSV)
        rows = []
        for rec in audit_df.itertuples(index=False):
            cid = str(rec.cell_id)
            geom = _cell_id_to_geometry(cid)
            rows.append(
                {
                    "cell_id": cid,
                    "place_name": place_map.get(cid, cid),
                    "state": str(rec.state),
                    "max_daily_tmax": float(rec.max_daily_tmax),
                    "min_daily_tmax": float(rec.min_daily_tmax),
                    **geom,
                }
            )
        return pd.DataFrame(rows), "audit_csv"

    return pd.DataFrame(), "unavailable"


@st.cache_data(ttl=3600, show_spinner=False)
def build_grid_geojson(grid_source: str = "auto") -> dict[str, Any]:
    """Build GeoJSON FeatureCollection of 0.5-degree cell polygons keyed by cell_id."""
    grid_df, _ = load_grid_metadata()
    if grid_df.empty:
        return {"type": "FeatureCollection", "features": []}

    features = []
    for rec in grid_df.itertuples(index=False):
        cid = str(rec.cell_id)
        lon_min, lon_max = float(rec.lon_min), float(rec.lon_max)
        lat_min, lat_max = float(rec.lat_min), float(rec.lat_max)
        features.append(
            {
                "type": "Feature",
                "id": cid,
                "properties": {
                    "cell_id": cid,
                    "place_name": str(getattr(rec, "place_name", cid)),
                    "state": str(getattr(rec, "state", "")),
                    "lat_c": float(rec.lat_c),
                    "lon_c": float(rec.lon_c),
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [lon_min, lat_min],
                            [lon_max, lat_min],
                            [lon_max, lat_max],
                            [lon_min, lat_max],
                            [lon_min, lat_min],
                        ]
                    ],
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def validate_forecast_records(
    df: pd.DataFrame,
    known_cells: set[str],
    prob_col: str = "score",
) -> tuple[pd.DataFrame, int]:
    """Validate forecast rows (probability in [0,1], KBDI in [0,800], known cell_id, valid date).

    Returns (valid_df, n_excluded).
    """
    if df.empty:
        return df.copy(), 0

    work = df.copy()
    mask = pd.Series(True, index=work.index)

    if "cell_id" in work.columns and known_cells:
        mask &= work["cell_id"].astype(str).isin(known_cells)

    if prob_col in work.columns:
        probs = pd.to_numeric(work[prob_col], errors="coerce")
        mask &= probs.notna() & (probs >= 0.0) & (probs <= 1.0)
        work[prob_col] = probs

    if "kbdi" in work.columns:
        kbdi_vals = pd.to_numeric(work["kbdi"], errors="coerce")
        # Allow NaN kbdi when KBDI layer is absent, but reject out-of-range numeric KBDI
        mask &= kbdi_vals.isna() | ((kbdi_vals >= 0.0) & (kbdi_vals <= 800.0))
        work["kbdi"] = kbdi_vals

    if "date" in work.columns:
        parsed_dates = pd.to_datetime(work["date"], errors="coerce")
        mask &= parsed_dates.notna()
        work["date"] = parsed_dates

    n_excluded = int((~mask).sum())
    valid_df = work[mask].copy().reset_index(drop=True)
    if prob_col in valid_df.columns and not valid_df.empty:
        valid_df["risk_band"] = [risk_band(float(p)) for p in valid_df[prob_col]]
    return valid_df, n_excluded


def get_default_live_date():
    """Return latest real live forecast date (capped at today) if live cache exists."""
    from datetime import date as _date

    if LIVE_FORECAST_PATH.exists():
        try:
            dates = pd.to_datetime(pd.read_parquet(LIVE_FORECAST_PATH, columns=["date"])["date"]).dt.date
            today = _date.today()
            le_today = dates[dates <= today]
            if not le_today.empty:
                return le_today.max()
            if not dates.empty:
                return dates.max()
        except Exception:
            pass
    return _date(2023, 5, 15)


@st.cache_data(ttl=300, show_spinner=False)
def load_forecast_for_date(
    date_str: str,
    horizon: str,
    region_filter: str = "All States",
) -> dict[str, Any]:
    """Load real predictions for (date_str, horizon) from Model v1 or live Open-Meteo/FIRMS parquet.

    Never generates random probabilities or synthetic forecasts. When no forecast
    parquet is available locally, reports unavailability cleanly while still
    returning the validated 1,167 India grid cells for inspection.
    """
    grid_df, grid_source = load_grid_metadata()
    known_cells = set(grid_df["cell_id"].astype(str)) if not grid_df.empty else set()

    if region_filter and region_filter != "All States" and not grid_df.empty:
        grid_view = grid_df[grid_df["state"] == region_filter].copy()
    else:
        grid_view = grid_df.copy()

    if PREDICTIONS_V1_PATH.exists():
        pred_path = PREDICTIONS_V1_PATH
        source_label = "data/processed/predictions/model_v1_dev.parquet"
    elif LIVE_FORECAST_PATH.exists():
        pred_path = LIVE_FORECAST_PATH
        source_label = "Live Open-Meteo + NASA FIRMS (XGBoost)"
    else:
        return {
            "predictions": pd.DataFrame(),
            "grid": grid_view,
            "grid_source": grid_source,
            "data_available": False,
            "data_source": "Unavailable (processed forecast parquet not on disk)",
            "freshness_date": "Not available",
            "n_excluded": 0,
            "available_dates": [],
            "horizon": horizon,
        }

    pred_df = pd.read_parquet(pred_path)
    pred_df["date"] = pd.to_datetime(pred_df["date"], errors="coerce")
    avail_dates = sorted(pred_df["date"].dropna().dt.strftime("%Y-%m-%d").unique().tolist())
    freshness = avail_dates[-1] if avail_dates else "Not available"

    target_dt = pd.to_datetime(date_str)
    day_df = pred_df[pred_df["date"] == target_dt].copy()
    if day_df.empty and avail_dates:
        day_df = pd.DataFrame()

    if not day_df.empty and not grid_df.empty:
        day_df["cell_id"] = day_df["cell_id"].astype(str)
        merge_cols = [c for c in ["cell_id", "place_name", "state", "lat_c", "lon_c", "lat_min", "lat_max", "lon_min", "lon_max"] if c in grid_df.columns]
        day_df = day_df.merge(
            grid_df[merge_cols],
            on="cell_id",
            how="left",
        )
        if region_filter and region_filter != "All States":
            day_df = day_df[day_df["state"] == region_filter].copy()

    valid_df, n_excluded = validate_forecast_records(day_df, known_cells=known_cells, prob_col="score")

    return {
        "predictions": valid_df,
        "grid": grid_view,
        "grid_source": grid_source,
        "data_available": not valid_df.empty,
        "data_source": source_label,
        "freshness_date": freshness,
        "n_excluded": n_excluded,
        "available_dates": avail_dates,
        "horizon": horizon,
    }


@st.cache_data(ttl=300, show_spinner=False)
def load_firms_timeseries(date_str: str | None = None) -> dict[str, Any]:
    """Load processed FIRMS fire counts or committed yearly FIRMS summary."""
    yearly_df = pd.read_csv(FIRMS_YEARLY_CSV) if FIRMS_YEARLY_CSV.exists() else pd.DataFrame()
    detections_df = pd.DataFrame()
    daily_df = pd.DataFrame()

    fcd_path = FIRE_CELL_DAY_PATH if FIRE_CELL_DAY_PATH.exists() else (LIVE_FIRE_DAY_PATH if LIVE_FIRE_DAY_PATH.exists() else None)
    if fcd_path is not None:
        fcd = pd.read_parquet(fcd_path, columns=["cell_id", "date", "n_det", "frp_sum"])
        fcd["date"] = pd.to_datetime(fcd["date"])
        daily_df = (
            fcd.groupby("date", as_index=False)
            .agg(detections=("n_det", "sum"), frp_sum=("frp_sum", "sum"))
            .sort_values("date")
        )

    det_date_used: str | None = None
    det_is_latest = False
    det_path = DETECTIONS_CLEAN_PATH if DETECTIONS_CLEAN_PATH.exists() else (LIVE_DETECTIONS_PATH if LIVE_DETECTIONS_PATH.exists() else None)
    if det_path is not None and date_str:
        det = pd.read_parquet(det_path)
        det["acq_date"] = pd.to_datetime(det["acq_date"]).dt.strftime("%Y-%m-%d")
        detections_df = det[det["acq_date"] == date_str].copy()
        if not detections_df.empty:
            det_date_used = date_str
        else:
            prior = det[det["acq_date"] <= date_str]
            if not prior.empty:
                latest_dt = str(prior["acq_date"].max())
                detections_df = prior[prior["acq_date"] == latest_dt].copy()
                det_date_used = latest_dt
                det_is_latest = True

    return {
        "yearly": yearly_df,
        "daily": daily_df,
        "detections_day": detections_df,
        "detections_date": det_date_used,
        "detections_is_latest": det_is_latest,
        "has_processed_firms": not daily_df.empty,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def load_cell_weather_series(cell_id: str) -> dict[str, Any]:
    """Load Open-Meteo cached weather parquet for one cell if present on disk."""
    if not cell_id:
        return {"df": pd.DataFrame(), "source": "unavailable", "is_fallback": False}
    cache_path = WEATHER_DIR / f"{cell_id}.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return {
            "df": df.sort_values("date").reset_index(drop=True),
            "source": f"Open-Meteo Archive cache ({cache_path.name})",
            "is_fallback": False,
        }
    if LIVE_WEATHER_PATH.exists():
        wdf = pd.read_parquet(LIVE_WEATHER_PATH)
        sub = wdf[wdf["cell_id"].astype(str) == str(cell_id)].copy()
        if not sub.empty:
            sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
            return {
                "df": sub.sort_values("date").reset_index(drop=True),
                "source": "Live Open-Meteo Archive + Forecast (48 days)",
                "is_fallback": False,
            }
    return {
        "df": pd.DataFrame(),
        "source": "Open-Meteo cell parquet not cached locally",
        "is_fallback": False,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_historical_cell_weather(
    cell_id: str,
    lat: float,
    lon: float,
    date_str: str,
) -> dict[str, Any]:
    """Fetch on-demand real Open-Meteo Historical Archive weather + 45-day KBDI for any past date."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return {"available": False, "source": "Skipped during test"}
    try:
        target_dt = date.fromisoformat(str(date_str))
    except ValueError:
        return {"available": False, "source": "Invalid date"}
    if target_dt > date.today() or target_dt < date(1940, 1, 1):
        return {"available": False, "source": "Outside historical archive range"}

    start_dt = target_dt - timedelta(days=44)
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat:.4f}&longitude={lon:.4f}"
        f"&start_date={start_dt.isoformat()}&end_date={target_dt.isoformat()}"
        f"&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=UTC"
    )
    try:
        payload = json.loads(urllib.request.urlopen(url, timeout=6).read().decode("utf-8"))
        daily = payload.get("daily", {})
        times = daily.get("time", [])
        tmax_list = daily.get("temperature_2m_max", [])
        tmin_list = daily.get("temperature_2m_min", [])
        prcp_list = daily.get("precipitation_sum", [])
        if not times or target_dt.isoformat() not in times:
            return {"available": False, "source": "Historical archive unavailable for date"}

        from src.features.kbdi import compute_kbdi

        tmax_arr = np.asarray([30.0 if v is None else float(v) for v in tmax_list], dtype=np.float64).reshape(-1, 1)
        tmin_arr = np.asarray([18.0 if v is None else float(v) for v in tmin_list], dtype=np.float64)
        prcp_arr = np.asarray([0.0 if v is None else max(0.0, float(v)) for v in prcp_list], dtype=np.float64).reshape(-1, 1)
        est_annual = np.clip(prcp_arr.sum(axis=0) * (365.0 / max(1, len(times))), 400.0, 3000.0)
        kbdi_arr = compute_kbdi(tmax_arr, prcp_arr, est_annual, q0=200.0).ravel()

        idx = times.index(target_dt.isoformat())
        kbdi_7d = float(kbdi_arr[max(0, idx - 7)])
        doy = target_dt.timetuple().tm_yday
        return {
            "available": True,
            "date": target_dt.isoformat(),
            "temp_max_c": float(tmax_arr[idx, 0]),
            "temp_min_c": float(tmin_arr[idx]),
            "precip_24h_mm": float(prcp_arr[idx, 0]),
            "kbdi": float(kbdi_arr[idx]),
            "kbdi_delta_7d": float(kbdi_arr[idx] - kbdi_7d),
            "temp_max_rolling_mean_7d": float(tmax_arr[max(0, idx - 6) : idx + 1, 0].mean()),
            "precip_rolling_sum_14d": float(prcp_arr[max(0, idx - 13) : idx + 1, 0].sum()),
            "precip_rolling_sum_30d": float(prcp_arr[max(0, idx - 29) : idx + 1, 0].sum()),
            "day_of_year_sin": float(math.sin(2.0 * math.pi * doy / 365.25)),
            "day_of_year_cos": float(math.cos(2.0 * math.pi * doy / 365.25)),
            "month": int(target_dt.month),
            "source": "Open-Meteo Historical Archive (on-demand)",
        }
    except Exception as exc:
        return {"available": False, "source": f"Archive lookup unavailable ({exc})"}


@st.cache_data(ttl=600, show_spinner=False)
def load_local_shap_for_cell(cell_id: str, date_str: str) -> dict[str, Any]:
    """Load precomputed grouped & per-feature local SHAP from parquet if available."""
    grp_sub = pd.DataFrame()
    if SHAP_LOCAL_V1_PATH.exists():
        grp = pd.read_parquet(SHAP_LOCAL_V1_PATH)
        grp["date_str"] = pd.to_datetime(grp["date"]).dt.strftime("%Y-%m-%d")
        grp_sub = grp[(grp["cell_id"].astype(str) == str(cell_id)) & (grp["date_str"] == date_str)].copy()

    feat_sub = pd.DataFrame()
    feat_path = SHAP_LOCAL_FEAT_V1_PATH if SHAP_LOCAL_FEAT_V1_PATH.exists() else (LIVE_SHAP_FEAT_PATH if LIVE_SHAP_FEAT_PATH.exists() else None)
    if feat_path is not None:
        feat_df = pd.read_parquet(feat_path)
        feat_df["date_str"] = pd.to_datetime(feat_df["date"]).dt.strftime("%Y-%m-%d")
        feat_sub = feat_df[
            (feat_df["cell_id"].astype(str) == str(cell_id)) & (feat_df["date_str"] == date_str)
        ].copy()

    return {
        "grouped": grp_sub.sort_values("rank") if not grp_sub.empty else grp_sub,
        "by_feature": feat_sub.sort_values("rank") if not feat_sub.empty else feat_sub,
        "available": not grp_sub.empty or not feat_sub.empty,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def load_global_shap_artifacts() -> dict[str, Any]:
    """Load committed global TreeSHAP feature & driver-group rankings."""
    features_df = pd.read_csv(SHAP_GLOBAL_FEATURES_CSV) if SHAP_GLOBAL_FEATURES_CSV.exists() else pd.DataFrame()
    groups_df = pd.read_csv(SHAP_GLOBAL_GROUPS_CSV) if SHAP_GLOBAL_GROUPS_CSV.exists() else pd.DataFrame()
    return {
        "features": features_df,
        "groups": groups_df,
        "feature_labels": dict(FEATURE_LABELS),
        "driver_groups": dict(GROUPS),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def load_model_intelligence_artifacts() -> dict[str, Any]:
    """Load committed Model v1 config, validation benchmarks, test results, and breakdowns."""
    frozen_model = (
        yaml.safe_load(MODEL_V1_FROZEN_YAML.read_text(encoding="utf-8"))
        if MODEL_V1_FROZEN_YAML.exists()
        else {}
    )
    frozen_tiers = (
        yaml.safe_load(TIERS_V1_FROZEN_YAML.read_text(encoding="utf-8"))
        if TIERS_V1_FROZEN_YAML.exists()
        else {}
    )
    val_results = pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else pd.DataFrame()
    test_results = pd.read_csv(TEST_RESULTS_CSV) if TEST_RESULTS_CSV.exists() else pd.DataFrame()
    test_bootstrap = pd.read_csv(TEST_BOOTSTRAP_CSV) if TEST_BOOTSTRAP_CSV.exists() else pd.DataFrame()
    breakdown = pd.read_csv(BREAKDOWN_CSV) if BREAKDOWN_CSV.exists() else pd.DataFrame()

    reliability_png = DOCS_AUDIT_DIR / "model_v1_reliability.png"
    shap_summary_png = PROJECT_ROOT / "docs" / "figures" / "shap_summary_v1.png"
    lock_path = DOCS_AUDIT_DIR / "test_run_lock.json"
    test_lock: dict[str, Any] = {}
    if lock_path.exists():
        try:
            test_lock = json.loads(lock_path.read_text(encoding="utf-8"))
        except Exception:
            test_lock = {}

    return {
        "frozen_model": frozen_model,
        "frozen_tiers": frozen_tiers,
        "test_lock": test_lock,
        "val_results": val_results,
        "test_results": test_results,
        "test_bootstrap": test_bootstrap,
        "breakdown": breakdown,
        "reliability_png": str(reliability_png) if reliability_png.exists() else None,
        "shap_summary_png": str(shap_summary_png) if shap_summary_png.exists() else None,
        "splits": {
            "train": f"{TRAIN_START} to {TRAIN_END}",
            "val": f"{VAL_START} to {VAL_END}",
            "test": f"{TEST_START} to {TEST_END}",
        },
    }


def check_api_health_status() -> dict[str, Any]:
    """Poll FastAPI /health and /info cleanly without crashing the dashboard."""
    client = get_api_client()
    try:
        health = client.health()
        info_summary: dict[str, Any] = {}
        try:
            info = client.info()
            info_summary = info.model_summary
        except ApiClientError:
            pass
        return {
            "online": True,
            "status_text": "API online",
            "model_loaded": health.model_loaded,
            "version": health.version,
            "model_summary": info_summary,
        }
    except ApiClientError as exc:
        return {
            "online": False,
            "status_text": "API offline",
            "model_loaded": False,
            "version": "Not available",
            "model_summary": {"error": str(exc)},
        }
