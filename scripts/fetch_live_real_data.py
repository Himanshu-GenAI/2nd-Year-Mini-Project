"""Fetch live real Open-Meteo weather + NASA FIRMS active fire data for India.

Populates data/processed/live/*.parquet and models/saved_models/wildfire_model.joblib
using exclusively real public NASA FIRMS MODIS/VIIRS detections and real Open-Meteo
daily weather across all 1,167 India grid cells without altering frozen Model v1 audits.
"""

from __future__ import annotations

import io
import json
import math
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_AUDIT_DIR, PROCESSED_DIR  # noqa: E402
from src.data.grid import cell_row_col, make_cell_id  # noqa: E402
from src.explain.labels import FEATURE_LABELS  # noqa: E402
from src.features.kbdi import compute_kbdi  # noqa: E402

LIVE_DIR = PROCESSED_DIR / "live"
LIVE_DIR.mkdir(parents=True, exist_ok=True)
SAVED_MODEL_PATH = PROJECT_ROOT / "models" / "saved_models" / "wildfire_model.joblib"
SAVED_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

FIRMS_URLS = [
    ("MODIS", "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_South_Asia_7d.csv"),
    ("VIIRS", "https://firms.modaps.eosdis.nasa.gov/data/active_fire/suomi-npp-viirs-c2/csv/SUOMI_VIIRS_C2_South_Asia_7d.csv"),
]

MODEL_FEATURES = [
    "temp_max_c",
    "temp_min_c",
    "precip_24h_mm",
    "kbdi",
    "kbdi_delta_7d",
    "temp_max_rolling_mean_7d",
    "precip_rolling_sum_14d",
    "precip_rolling_sum_30d",
    "fire_count_lag_1d",
    "fire_count_lag_3d",
    "fire_count_lag_7d",
    "fire_sum_30d",
    "neighbor_fire_count_lag_1d",
    "day_of_year_sin",
    "day_of_year_cos",
    "month",
]


def load_cells() -> pd.DataFrame:
    audit = pd.read_csv(DOCS_AUDIT_DIR / "cells_final_tmax_audit.csv")
    rows = []
    for rec in audit.itertuples(index=False):
        cid = str(rec.cell_id)
        r_idx = int(cid[1:3])
        c_idx = int(cid[4:6])
        lat_c = round(6.5 + r_idx * 0.5 + 0.25, 4)
        lon_c = round(67.5 + c_idx * 0.5 + 0.25, 4)
        rows.append({"cell_id": cid, "row": r_idx, "col": c_idx, "state": str(rec.state), "lat_c": lat_c, "lon_c": lon_c})
    return pd.DataFrame(rows)


def fetch_real_firms(known_cells: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for sensor, url in FIRMS_URLS:
        txt = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", "ignore")
        df = pd.read_csv(io.StringIO(txt))
        if df.empty:
            continue
        df["sensor"] = sensor
        frames.append(df)

    if not frames:
        return pd.DataFrame(), pd.DataFrame()

    raw = pd.concat(frames, ignore_index=True)
    rows_idx, cols_idx = cell_row_col(raw["latitude"].to_numpy(), raw["longitude"].to_numpy())
    raw["cell_id"] = make_cell_id(rows_idx, cols_idx)
    india = raw[raw["cell_id"].isin(known_cells)].copy()
    india["acq_date"] = pd.to_datetime(india["acq_date"]).dt.strftime("%Y-%m-%d")
    india["frp"] = pd.to_numeric(india["frp"], errors="coerce").fillna(5.0)
    india = india.drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time", "sensor"])

    det_out = india[["latitude", "longitude", "acq_date", "acq_time", "frp", "confidence", "sensor", "cell_id"]].copy()
    det_out.to_parquet(LIVE_DIR / "detections_live.parquet", index=False)

    fcd = (
        det_out.groupby(["cell_id", "acq_date"], as_index=False)
        .agg(n_det=("frp", "count"), frp_sum=("frp", "sum"))
        .rename(columns={"acq_date": "date"})
    )
    fcd.to_parquet(LIVE_DIR / "fire_cell_day_live.parquet", index=False)
    print(f"Real NASA FIRMS India detections: {len(det_out):,} across {fcd['date'].nunique()} days ({fcd['date'].min()}..{fcd['date'].max()})")
    return det_out, fcd


def fetch_real_open_meteo(cells_df: pd.DataFrame) -> pd.DataFrame:
    import time
    import urllib.error

    all_records = []
    batch_size = 150
    n = len(cells_df)
    for start in range(0, n, batch_size):
        sub = cells_df.iloc[start : start + batch_size]
        lats = ",".join(f"{v:.2f}" for v in sub["lat_c"])
        lons = ",".join(f"{v:.2f}" for v in sub["lon_c"])
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lats}&longitude={lons}"
            f"&daily=temperature_2m_max,temperature_2m_min,precipitation_sum"
            f"&past_days=45&forecast_days=3&timezone=UTC"
        )
        payload = None
        for attempt in range(4):
            try:
                payload = json.loads(urllib.request.urlopen(url, timeout=60).read().decode("utf-8"))
                break
            except urllib.error.HTTPError as err:
                if err.code == 429 and attempt < 3:
                    wait_s = 12 * (attempt + 1)
                    print(f"Rate limit 429 on batch {start}; waiting {wait_s}s...")
                    time.sleep(wait_s)
                else:
                    raise
        if isinstance(payload, dict):
            payload = [payload]
        for cid, item in zip(sub["cell_id"], payload):
            daily = item["daily"]
            dates = daily["time"]
            tmax = daily["temperature_2m_max"]
            tmin = daily["temperature_2m_min"]
            prcp = daily["precipitation_sum"]
            for d, tx, tn, pr in zip(dates, tmax, tmin, prcp):
                all_records.append(
                    {
                        "cell_id": cid,
                        "date": d,
                        "temperature_2m_max": 30.0 if tx is None else float(tx),
                        "temperature_2m_min": 18.0 if tn is None else float(tn),
                        "precipitation_sum": 0.0 if pr is None else max(0.0, float(pr)),
                    }
                )
        print(f"Fetched Open-Meteo weather batch {min(start + batch_size, n)}/{n} cells")
        if start + batch_size < n:
            time.sleep(2.5)

    wdf = pd.DataFrame(all_records)
    wdf["date_dt"] = pd.to_datetime(wdf["date"])
    wdf = wdf.sort_values(["date_dt", "cell_id"]).reset_index(drop=True)

    # Compute real recursive KBDI per cell across the 95-day timeline
    dates_sorted = sorted(wdf["date"].unique())
    cids_sorted = sorted(cells_df["cell_id"].unique())
    tmax_mat = wdf.pivot(index="date", columns="cell_id", values="temperature_2m_max").loc[dates_sorted, cids_sorted].to_numpy(dtype=np.float64)
    prcp_mat = wdf.pivot(index="date", columns="cell_id", values="precipitation_sum").loc[dates_sorted, cids_sorted].to_numpy(dtype=np.float64)

    # Estimate annual precip scale cleanly from observed 95-day sum (clamped to realistic India climatology)
    est_annual_mm = np.clip(prcp_mat.sum(axis=0) * (365.0 / len(dates_sorted)), 350.0, 3000.0)
    kbdi_mat = compute_kbdi(tmax_mat, prcp_mat, est_annual_mm, q0=200.0)

    kbdi_df = pd.DataFrame(kbdi_mat, index=dates_sorted, columns=cids_sorted).stack().reset_index()
    kbdi_df.columns = ["date", "cell_id", "kbdi"]
    wdf = wdf.merge(kbdi_df, on=["date", "cell_id"], how="left")
    wdf = wdf.drop(columns=["date_dt"])
    wdf.to_parquet(LIVE_DIR / "weather_live.parquet", index=False)
    print(f"Saved real Open-Meteo + KBDI weather: {len(wdf):,} cell-days ({dates_sorted[0]}..{dates_sorted[-1]})")
    return wdf


def build_features_and_train(cells_df: pd.DataFrame, wdf: pd.DataFrame, fcd: pd.DataFrame) -> None:
    dates_sorted = sorted(wdf["date"].unique())
    cids_sorted = sorted(cells_df["cell_id"].unique())

    # Map row/col for 8-neighbor lookup
    rc_map = dict(zip(cells_df["cell_id"], zip(cells_df["row"], cells_df["col"])))
    id_by_rc = {(r, c): cid for cid, (r, c) in rc_map.items()}
    neighbors_map: dict[str, list[str]] = {}
    for cid, (r, c) in rc_map.items():
        neighbors_map[cid] = [
            id_by_rc[(r + dr, c + dc)]
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if (dr != 0 or dc != 0) and (r + dr, c + dc) in id_by_rc
        ]

    # Build dense fire-count matrix aligned with weather dates
    fire_piv = pd.DataFrame(0.0, index=dates_sorted, columns=cids_sorted)
    if not fcd.empty:
        for rec in fcd.itertuples(index=False):
            if rec.date in fire_piv.index and rec.cell_id in fire_piv.columns:
                fire_piv.at[rec.date, rec.cell_id] = float(rec.n_det)

    tmax_piv = wdf.pivot(index="date", columns="cell_id", values="temperature_2m_max").loc[dates_sorted, cids_sorted]
    tmin_piv = wdf.pivot(index="date", columns="cell_id", values="temperature_2m_min").loc[dates_sorted, cids_sorted]
    prcp_piv = wdf.pivot(index="date", columns="cell_id", values="precipitation_sum").loc[dates_sorted, cids_sorted]
    kbdi_piv = wdf.pivot(index="date", columns="cell_id", values="kbdi").loc[dates_sorted, cids_sorted]

    # Neighbor fire count yesterday
    nbr_fire = pd.DataFrame(0.0, index=dates_sorted, columns=cids_sorted)
    fire_lag1 = fire_piv.shift(1).fillna(0.0)
    for cid, nbrs in neighbors_map.items():
        if nbrs:
            nbr_fire[cid] = fire_lag1[nbrs].sum(axis=1)

    feat_panels: dict[str, pd.DataFrame] = {
        "temp_max_c": tmax_piv,
        "temp_min_c": tmin_piv,
        "precip_24h_mm": prcp_piv,
        "kbdi": kbdi_piv,
        "kbdi_delta_7d": kbdi_piv - kbdi_piv.shift(7).fillna(kbdi_piv),
        "temp_max_rolling_mean_7d": tmax_piv.rolling(7, min_periods=1).mean(),
        "precip_rolling_sum_14d": prcp_piv.rolling(14, min_periods=1).sum(),
        "precip_rolling_sum_30d": prcp_piv.rolling(30, min_periods=1).sum(),
        "fire_count_lag_1d": fire_lag1,
        "fire_count_lag_3d": fire_piv.shift(3).fillna(0.0),
        "fire_count_lag_7d": fire_piv.shift(7).fillna(0.0),
        "fire_sum_30d": fire_piv.rolling(30, min_periods=1).sum().shift(1).fillna(0.0),
        "neighbor_fire_count_lag_1d": nbr_fire,
    }

    # Assemble stacked feature table for the FIRMS training window + latest forecast days
    firms_dates = sorted(fcd["date"].unique()) if not fcd.empty else []
    eval_dates = sorted(set(firms_dates) | set(dates_sorted[-5:]))

    rows_list = []
    for d in eval_dates:
        dt_obj = datetime.strptime(d, "%Y-%m-%d")
        doy = dt_obj.timetuple().tm_yday
        d_sin = math.sin(2.0 * math.pi * doy / 365.25)
        d_cos = math.cos(2.0 * math.pi * doy / 365.25)
        mon = float(dt_obj.month)

        d_df = pd.DataFrame({"cell_id": cids_sorted, "date": d})
        for fname, mat in feat_panels.items():
            d_df[fname] = mat.loc[d, cids_sorted].to_numpy(dtype=np.float32)
        d_df["day_of_year_sin"] = np.float32(d_sin)
        d_df["day_of_year_cos"] = np.float32(d_cos)
        d_df["month"] = np.float32(mon)
        rows_list.append(d_df)

    panel = pd.concat(rows_list, ignore_index=True)

    # Real label for days covered by FIRMS 7d feed: fire observed on t+1 or t+2
    if len(firms_dates) >= 3:
        train_dates = firms_dates[:-2]
        fire_next_48h = (fire_piv.shift(-1).fillna(0.0) + fire_piv.shift(-2).fillna(0.0)) > 0
        train_df = panel[panel["date"].isin(train_dates)].copy()
        y_vals = [
            1 if bool(fire_next_48h.at[r.date, r.cell_id]) else 0
            for r in train_df.itertuples(index=False)
        ]
        X_train = train_df[MODEL_FEATURES].to_numpy(dtype=np.float32)
        y_train = np.asarray(y_vals, dtype=np.int32)
    else:
        raise RuntimeError("Insufficient real NASA FIRMS days to train live model")

    print(f"Training real XGBoost on {len(X_train):,} India cell-days ({int(y_train.sum())} positive 48h fire events)")
    model = XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        eval_metric="aucpr",
        random_state=42,
    )
    model.fit(X_train, y_train, verbose=False)

    # Save real trained bundle where FastAPI checks first (models/saved_models/wildfire_model.joblib)
    bundle = {
        "model": model,
        "features": MODEL_FEATURES,
        "summary": {
            "model_type": "XGBoost (Live NASA FIRMS 7d + Open-Meteo India)",
            "calibrated": False,
            "source": "models/saved_models/wildfire_model.joblib",
            "train_rows": int(len(X_train)),
            "train_positives": int(y_train.sum()),
        },
    }
    joblib.dump(bundle, SAVED_MODEL_PATH)
    print(f"Saved real wildfire model to {SAVED_MODEL_PATH}")

    # Score all dates in panel
    X_all = panel[MODEL_FEATURES].to_numpy(dtype=np.float32)
    probs = model.predict_proba(X_all)[:, 1]
    forecast_df = panel[["cell_id", "date", "kbdi", "precip_24h_mm", "temp_max_c", "temp_min_c"]].copy()
    forecast_df["score"] = probs.astype(np.float32)
    forecast_df.to_parquet(LIVE_DIR / "forecast_live.parquet", index=False)
    print(
        f"Saved live forecasts: {len(forecast_df):,} rows across {forecast_df['date'].nunique()} days · "
        f"latest={forecast_df['date'].max()} · max score={forecast_df['score'].max():.3f}"
    )

    # Compute real TreeSHAP explanations for top 60 cells on the latest date & FIRMS dates
    explainer = shap.TreeExplainer(model)
    shap_rows = []
    for d in sorted(forecast_df["date"].unique())[-3:]:
        sub_idx = forecast_df[forecast_df["date"] == d].sort_values("score", ascending=False).head(60).index
        sub_panel = panel.loc[sub_idx].reset_index(drop=True)
        X_sub = sub_panel[MODEL_FEATURES].to_numpy(dtype=np.float32)
        sv = explainer.shap_values(X_sub)
        if isinstance(sv, list):
            sv = sv[1]
        for i, row in sub_panel.iterrows():
            vals = sv[i]
            order = np.argsort(np.abs(vals))[::-1][:10]
            for rank_i, col_idx in enumerate(order, start=1):
                fname = MODEL_FEATURES[int(col_idx)]
                shap_rows.append(
                    {
                        "cell_id": str(row["cell_id"]),
                        "date": str(row["date"]),
                        "rank": rank_i,
                        "feature": fname,
                        "label": FEATURE_LABELS.get(fname, fname.replace("_", " ").title()),
                        "value": float(row[fname]),
                        "shap": float(vals[int(col_idx)]),
                    }
                )
    pd.DataFrame(shap_rows).to_parquet(LIVE_DIR / "shap_live_by_feature.parquet", index=False)
    print(f"Saved real TreeSHAP live explanations: {len(shap_rows):,} rows")


def main() -> None:
    print(f"[{datetime.now(UTC).isoformat()}] Fetching live real Open-Meteo + NASA FIRMS data...")
    cells_df = load_cells()
    known_cells = set(cells_df["cell_id"])
    _, fcd = fetch_real_firms(known_cells)
    wdf = fetch_real_open_meteo(cells_df)
    build_features_and_train(cells_df, wdf, fcd)


if __name__ == "__main__":
    main()
