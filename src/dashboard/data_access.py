"""Cached data access, validation, GeoJSON mesh builder, and audit loaders."""

from __future__ import annotations

import json
import re
from typing import Any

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
MODEL_V1_FROZEN_YAML = PROJECT_ROOT / "configs" / "model_v1_frozen.yaml"
TIERS_V1_FROZEN_YAML = PROJECT_ROOT / "configs" / "tiers_v1_frozen.yaml"

PREDICTIONS_V1_PATH = PROCESSED_DIR / "predictions" / "model_v1_dev.parquet"
SHAP_LOCAL_V1_PATH = PROCESSED_DIR / "shap" / "model_v1_dev.parquet"
SHAP_LOCAL_FEAT_V1_PATH = PROCESSED_DIR / "shap" / "model_v1_dev_by_feature.parquet"
FIRE_CELL_DAY_PATH = PROCESSED_DIR / "fire_cell_day.parquet"
DETECTIONS_CLEAN_PATH = PROCESSED_DIR / "detections_clean.parquet"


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
def load_grid_metadata() -> tuple[pd.DataFrame, str]:
    """Load the 1,167 India 0.5-degree grid cells from parquet or committed audit CSV."""
    if GRID_PATH.exists():
        df = pd.read_parquet(GRID_PATH)
        return df, "processed_parquet"

    if CELLS_AUDIT_CSV.exists():
        audit_df = pd.read_csv(CELLS_AUDIT_CSV)
        rows = []
        for rec in audit_df.itertuples(index=False):
            geom = _cell_id_to_geometry(str(rec.cell_id))
            rows.append(
                {
                    "cell_id": str(rec.cell_id),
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


@st.cache_data(ttl=300, show_spinner=False)
def load_forecast_for_date(
    date_str: str,
    horizon: str,
    region_filter: str = "All States",
) -> dict[str, Any]:
    """Load real predictions for (date_str, horizon) if processed parquet exists.

    Never generates random probabilities or synthetic forecasts. When
    model_v1_dev.parquet is absent (fresh clone), reports unavailability cleanly
    while still returning the validated 1,167 India grid cells for inspection.
    """
    grid_df, grid_source = load_grid_metadata()
    known_cells = set(grid_df["cell_id"].astype(str)) if not grid_df.empty else set()

    if region_filter and region_filter != "All States" and not grid_df.empty:
        grid_view = grid_df[grid_df["state"] == region_filter].copy()
    else:
        grid_view = grid_df.copy()

    if not PREDICTIONS_V1_PATH.exists():
        return {
            "predictions": pd.DataFrame(),
            "grid": grid_view,
            "grid_source": grid_source,
            "data_available": False,
            "data_source": "Unavailable (processed model_v1_dev.parquet not on disk)",
            "freshness_date": "Not available",
            "n_excluded": 0,
            "available_dates": [],
            "horizon": horizon,
        }

    pred_df = pd.read_parquet(PREDICTIONS_V1_PATH)
    pred_df["date"] = pd.to_datetime(pred_df["date"], errors="coerce")
    avail_dates = sorted(pred_df["date"].dropna().dt.strftime("%Y-%m-%d").unique().tolist())
    freshness = avail_dates[-1] if avail_dates else "Not available"

    target_dt = pd.to_datetime(date_str)
    day_df = pred_df[pred_df["date"] == target_dt].copy()
    if day_df.empty and avail_dates:
        # Nearest available date only if requested date not in 2023 val set
        day_df = pd.DataFrame()

    if not day_df.empty and not grid_df.empty:
        day_df["cell_id"] = day_df["cell_id"].astype(str)
        day_df = day_df.merge(
            grid_df[["cell_id", "state", "lat_c", "lon_c", "lat_min", "lat_max", "lon_min", "lon_max"]],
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
        "data_source": "data/processed/predictions/model_v1_dev.parquet",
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

    if FIRE_CELL_DAY_PATH.exists():
        fcd = pd.read_parquet(FIRE_CELL_DAY_PATH, columns=["cell_id", "date", "n_det", "frp_sum"])
        fcd["date"] = pd.to_datetime(fcd["date"])
        daily_df = (
            fcd.groupby("date", as_index=False)
            .agg(detections=("n_det", "sum"), frp_sum=("frp_sum", "sum"))
            .sort_values("date")
        )

    if DETECTIONS_CLEAN_PATH.exists() and date_str:
        det = pd.read_parquet(DETECTIONS_CLEAN_PATH)
        det["acq_date"] = pd.to_datetime(det["acq_date"]).dt.strftime("%Y-%m-%d")
        detections_df = det[det["acq_date"] == date_str].copy()

    return {
        "yearly": yearly_df,
        "daily": daily_df,
        "detections_day": detections_df,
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
    return {
        "df": pd.DataFrame(),
        "source": "Open-Meteo cell parquet not cached locally",
        "is_fallback": False,
    }


@st.cache_data(ttl=600, show_spinner=False)
def load_local_shap_for_cell(cell_id: str, date_str: str) -> dict[str, Any]:
    """Load precomputed grouped & per-feature local SHAP from parquet if available."""
    if not SHAP_LOCAL_V1_PATH.exists():
        return {"grouped": pd.DataFrame(), "by_feature": pd.DataFrame(), "available": False}

    grp = pd.read_parquet(SHAP_LOCAL_V1_PATH)
    grp["date_str"] = pd.to_datetime(grp["date"]).dt.strftime("%Y-%m-%d")
    grp_sub = grp[(grp["cell_id"].astype(str) == str(cell_id)) & (grp["date_str"] == date_str)].copy()

    feat_sub = pd.DataFrame()
    if SHAP_LOCAL_FEAT_V1_PATH.exists():
        feat_df = pd.read_parquet(SHAP_LOCAL_FEAT_V1_PATH)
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
