"""Geospatial Intelligence page — interactive 0.5° map and cell diagnostics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard.api_client import ApiClientError, get_api_client
from src.dashboard.components.empty_state import render_empty_state
from src.dashboard.components.error_state import render_error_state
from src.dashboard.components.map_view import render_risk_band_legend, render_risk_map
from src.dashboard.components.risk_chip import render_risk_chip
from src.dashboard.components.section_header import render_page_header, render_section_header
from src.dashboard.components.shap_charts import render_shap_waterfall
from src.dashboard.components.status_badge import render_simulated_weather_banner
from src.dashboard.data_access import (
    build_grid_geojson,
    load_cell_weather_series,
    load_firms_timeseries,
    load_forecast_for_date,
    load_local_shap_for_cell,
)
from src.dashboard.state import init_state, set_selected_cell
from src.dashboard.theme import RISK_BAND_ORDER, risk_band


@st.fragment
def _render_cell_diagnostics(
    cell_id: str,
    date_str: str,
    pred_df: pd.DataFrame,
    grid_df: pd.DataFrame,
) -> None:
    """Render cell diagnostics & live FastAPI /predict + /explain panel without full-page flicker."""
    grid_match = grid_df[grid_df["cell_id"].astype(str) == str(cell_id)]
    if grid_match.empty:
        render_empty_state("Cell not in active region filter", "Choose a cell ID from the selector or reset Region filter.")
        return

    g_row = grid_match.iloc[0]
    lat_c = float(g_row["lat_c"])
    lon_c = float(g_row["lon_c"])
    state_name = str(g_row.get("state", "India"))

    st.markdown(
        f"""
        <div class="ember-card-elevated" style="margin-bottom:14px;">
          <div class="ember-caption" style="text-transform:uppercase;letter-spacing:0.06em;">Selected Cell</div>
          <div class="ember-title ember-mono" style="margin-top:4px;">{cell_id} · {state_name}</div>
          <div class="ember-caption ember-mono" style="margin-top:4px;line-height:1.5;">
            Centroid: {lat_c:.2f}°N, {lon_c:.2f}°E<br/>
            Bounds: [{float(g_row['lat_min']):.1f}, {float(g_row['lat_max']):.1f}]°N × [{float(g_row['lon_min']):.1f}, {float(g_row['lon_max']):.1f}]°E
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Check forecast parquet row if present
    if not pred_df.empty:
        p_match = pred_df[pred_df["cell_id"].astype(str) == str(cell_id)]
        if not p_match.empty:
            p_row = p_match.iloc[0]
            prob = float(p_row["score"])
            render_risk_chip(risk_band(prob), probability=prob)
            st.caption(f"Model version: {p_row.get('model_version', 'v1')} · Split: {p_row.get('split', 'val')}")

    # Audit Tmax & Cached Open-Meteo telemetry
    weather_info = load_cell_weather_series(cell_id)
    if "max_daily_tmax" in g_row.index:
        c1, c2 = st.columns(2)
        c1.metric("Audit Max Daily Tmax", f"{float(g_row['max_daily_tmax']):.1f} °C")
        c2.metric("Audit Min Daily Tmax", f"{float(g_row['min_daily_tmax']):.1f} °C")

    if not weather_info["df"].empty:
        wdf = weather_info["df"]
        w_day = wdf[wdf["date"] == pd.to_datetime(date_str)]
        if not w_day.empty:
            w_row = w_day.iloc[0]
            st.caption(
                f"Open-Meteo cached on {date_str}: Tmax={float(w_row['temperature_2m_max']):.1f} °C, "
                f"Precip={float(w_row['precipitation_sum']):.1f} mm"
            )
    else:
        st.caption(f"Weather status: {weather_info['source']}")

    # Precomputed local SHAP if available on disk
    local_shap = load_local_shap_for_cell(cell_id, date_str)
    if local_shap["available"] and not local_shap["by_feature"].empty:
        st.markdown("#### Local TreeSHAP Waterfall (Parquet)")
        contribs = [
            {
                "feature": str(r.feature),
                "label": f"{r.label} ({r.value:.2f})",
                "impact": float(r.shap),
            }
            for r in local_shap["by_feature"].itertuples(index=False)
        ]
        render_shap_waterfall(contribs, top_n=10, height=300)

    # Live FastAPI /predict & /explain scoring
    st.markdown(
        '<div class="ember-headline" style="margin:12px 0 8px 0;">Live API Inference &amp; SHAP (/predict + /explain)</div>',
        unsafe_allow_html=True,
    )
    default_tmax = float(g_row.get("max_daily_tmax", 36.5))
    with st.expander("Input weather / drought telemetry for API call", expanded=not local_shap["available"]):
        in_tmax = st.number_input("Max Temp (°C)", min_value=-60.0, max_value=60.0, value=min(60.0, default_tmax), step=0.5, key=f"geo_tmax_{cell_id}")
        in_kbdi = st.number_input("KBDI (0–800)", min_value=0.0, max_value=800.0, value=480.0, step=10.0, key=f"geo_kbdi_{cell_id}")
        in_rain = st.number_input("24h Precip (mm)", min_value=0.0, max_value=500.0, value=0.0, step=1.0, key=f"geo_rain_{cell_id}")

    if st.button("Score & Explain Cell via API", type="primary", width="stretch", key=f"geo_api_btn_{cell_id}"):
        client = get_api_client()
        payload_feats = {
            "temp_max_c": float(in_tmax),
            "temp_min_c": round(float(in_tmax) - 11.0, 1),
            "precip_24h_mm": float(in_rain),
            "kbdi": float(in_kbdi),
            "temp_max_rolling_mean_7d": round(float(in_tmax) - 0.8, 1),
        }
        try:
            with st.spinner(f"Querying FastAPI for cell {cell_id}..."):
                pred_res = client.predict(lat_c, lon_c, features=payload_feats)
                exp_res = client.explain(lat_c, lon_c, features=payload_feats)
            st.session_state[f"live_api_{cell_id}"] = (pred_res, exp_res)
        except ApiClientError as exc:
            render_error_state(
                "FastAPI inference failed",
                str(exc),
            )

    cached_live = st.session_state.get(f"live_api_{cell_id}")
    if cached_live:
        pred_res, exp_res = cached_live
        render_risk_chip(risk_band(pred_res.fire_probability), probability=pred_res.fire_probability)
        st.caption(f"Live API response · grid_id={pred_res.grid_id} · timestamp={pred_res.prediction_time[:19]}Z")
        all_contribs = [
            {"feature": f.feature, "label": f.feature, "impact": f.impact}
            for f in (exp_res.top_risk_drivers + exp_res.top_mitigating_factors)
        ]
        if all_contribs:
            render_shap_waterfall(all_contribs, top_n=10, height=280)
        else:
            st.info("API returned zero non-zero SHAP attributions for this input.")


def render() -> None:
    """Render the Geospatial Intelligence page."""
    init_state()
    date_str = str(st.session_state["selected_date"])
    horizon = str(st.session_state["selected_horizon"])
    region = str(st.session_state["region_filter"])
    bands = list(st.session_state["band_filter"])

    forecast = load_forecast_for_date(date_str, horizon, region_filter=region)
    firms = load_firms_timeseries(date_str)
    geojson = build_grid_geojson()

    pred_df: pd.DataFrame = forecast["predictions"]
    grid_df: pd.DataFrame = forecast["grid"]
    data_avail: bool = forecast["data_available"]

    render_page_header(
        title="Geospatial Intelligence",
        description="Interactive 0.5-degree polygon risk grid, FIRMS thermal anomalies, and cell-level SHAP diagnostics.",
        as_of_date=date_str,
        data_source=forecast["data_source"] if data_avail else "docs/audit/cells_final_tmax_audit.csv",
        horizon=horizon,
    )

    if not data_avail:
        render_simulated_weather_banner(
            "Per-day forecast parquet absent; showing 0.5° grid audit Tmax layer with live API cell inspection"
        )

    # Layer Controls
    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    with c1:
        selected_bands = st.multiselect(
            "Risk Band Filter",
            options=list(RISK_BAND_ORDER),
            default=bands,
            key="geo_band_multiselect",
            disabled=not data_avail,
        )
        st.session_state["band_filter"] = selected_bands
    with c2:
        show_firms = st.checkbox(
            "Observed FIRMS Detections",
            value=False,
            disabled=firms["detections_day"].empty,
            help="Available when data/processed/detections_clean.parquet is present on disk.",
            key="geo_show_firms",
        )
    with c3:
        offline_canvas = st.checkbox(
            "No-Basemap Dark Canvas (Offline)",
            value=False,
            key="geo_offline_canvas",
        )

    if offline_canvas:
        st.caption("Offline canvas active: basemap tiles disabled; rendering raw 0.5° grid polygons on dark canvas.")

    # Filter active map DataFrame
    if data_avail and not pred_df.empty:
        map_df = pred_df[pred_df["risk_band"].isin(selected_bands)].copy()
        hover_mode = "risk"
        value_col = "score"
        band_counts = pred_df["risk_band"].value_counts().to_dict()
    else:
        map_df = grid_df.copy()
        hover_mode = "audit_tmax"
        value_col = "max_daily_tmax"
        band_counts = None

    if grid_df.empty:
        render_empty_state(
            "No grid cells available",
            "Verify docs/audit/cells_final_tmax_audit.csv or data/processed/grid_cells_0.5deg.parquet exists.",
        )
        return

    available_ids = map_df["cell_id"].astype(str).tolist() if not map_df.empty else grid_df["cell_id"].astype(str).tolist()
    if st.session_state["selected_cell_id"] not in available_ids and available_ids:
        set_selected_cell(available_ids[0])

    map_col, diag_col = st.columns([1.45, 1.0], gap="large")
    with map_col:
        with st.container(border=True):
            render_section_header(
                "0.5-Degree Spatial Risk Canvas",
                f"Showing {len(map_df):,} grid cells ({region}). Click any cell polygon to inspect diagnostics.",
            )
            if map_df.empty:
                render_empty_state(
                    "No cells match the active Risk Band filter",
                    "Select additional bands in the Risk Band Filter above.",
                )
            else:
                clicked = render_risk_map(
                    map_df,
                    geojson=geojson,
                    value_col=value_col,
                    hover_mode=hover_mode,
                    detections_df=firms["detections_day"] if show_firms else None,
                    selected_cell_id=st.session_state["selected_cell_id"],
                    height=520,
                    interactive=True,
                    offline_canvas=offline_canvas,
                    key="geo_interactive_map",
                )
                if clicked and clicked in available_ids:
                    set_selected_cell(clicked)
                if hover_mode == "risk" and band_counts is not None:
                    render_risk_band_legend({b: int(band_counts.get(b, 0)) for b in RISK_BAND_ORDER})
                else:
                    st.caption("Color scale: historical max daily Tmax (°C) across 2014–2025 Open-Meteo archive audit.")

    with diag_col:
        with st.container(border=True):
            render_section_header(
                "Cell Diagnostics",
                "Select a cell from the map or keyboard selector below.",
            )
            current_id = st.session_state["selected_cell_id"]
            idx = available_ids.index(current_id) if current_id in available_ids else 0
            chosen_cell = st.selectbox(
                "Grid Cell ID",
                options=available_ids,
                index=idx,
                key="geo_cell_selectbox",
            )
            set_selected_cell(chosen_cell)
            _render_cell_diagnostics(chosen_cell, date_str, pred_df, grid_df)


if __name__ == "__main__":
    render()
