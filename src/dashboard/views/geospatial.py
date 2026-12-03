"""Geospatial Intelligence view — Apple Maps-inspired Liquid Glass workspace & inspector."""

from __future__ import annotations

import html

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
from src.dashboard.state import get_appearance, init_state, set_selected_cell
from src.dashboard.theme import RISK_BAND_ORDER, get_theme, risk_band


@st.fragment
def _render_cell_diagnostics(
    cell_id: str,
    date_str: str,
    pred_df: pd.DataFrame,
    grid_df: pd.DataFrame,
) -> None:
    """Render floating Liquid Glass cell inspector with live /predict + /explain."""
    th = get_theme(get_appearance())
    pal = th["palette"]

    grid_match = grid_df[grid_df["cell_id"].astype(str) == str(cell_id)]
    if grid_match.empty:
        render_empty_state("No cell selected", "Click any 0.5° grid polygon on the map or search above.")
        return

    g_row = grid_match.iloc[0]
    lat_c = float(g_row["lat_c"])
    lon_c = float(g_row["lon_c"])
    state_name = str(g_row.get("state", "India"))

    st.markdown(
        f'<div class="ember-card-elevated" style="margin-bottom:14px;">'
        f'<div class="ember-eyebrow">Selected Grid Cell</div>'
        f'<div class="ember-title ember-mono" style="margin-top:4px;">{html.escape(str(cell_id))} · {html.escape(state_name)}</div>'
        f'<div class="ember-caption ember-mono" style="margin-top:6px;line-height:1.5;">'
        f'Centroid: {lat_c:.2f}°N, {lon_c:.2f}°E<br/>'
        f'Bounds: [{float(g_row["lat_min"]):.1f}, {float(g_row["lat_max"]):.1f}]°N × '
        f'[{float(g_row["lon_min"]):.1f}, {float(g_row["lon_max"]):.1f}]°E'
        f"</div></div>",
        unsafe_allow_html=True,
    )

    if not pred_df.empty:
        p_match = pred_df[pred_df["cell_id"].astype(str) == str(cell_id)]
        if not p_match.empty:
            p_row = p_match.iloc[0]
            render_risk_chip(str(p_row["risk_band"]), probability=float(p_row["score"]))

    tmax_audit = f"{float(g_row['max_daily_tmax']):.1f} °C" if "max_daily_tmax" in g_row else "Not available"
    tmin_audit = f"{float(g_row['min_daily_tmax']):.1f} °C" if "min_daily_tmax" in g_row else "Not available"
    weather_info = load_cell_weather_series(cell_id)

    st.markdown(
        f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:12px 0;border-top:1px solid {th["hairline"]};border-bottom:1px solid {th["hairline"]};margin-bottom:14px;">'
        f'<div><div class="ember-eyebrow">Audit Max Tmax</div><div class="ember-title ember-tabular" style="margin-top:4px;color:{pal.text_primary};">{tmax_audit}</div></div>'
        f'<div><div class="ember-eyebrow">Audit Min Tmax</div><div class="ember-title ember-tabular" style="margin-top:4px;color:{pal.text_primary};">{tmin_audit}</div></div>'
        f"</div>"
        f'<div class="ember-caption" style="margin-bottom:14px;">Weather cache: {html.escape(str(weather_info["source"]))}</div>',
        unsafe_allow_html=True,
    )

    local_shap = load_local_shap_for_cell(cell_id, date_str)
    if local_shap["available"] and not local_shap["by_feature"].empty:
        st.markdown('<div class="ember-headline" style="margin:6px 0;">Local TreeSHAP (Parquet)</div>', unsafe_allow_html=True)
        contribs = [
            {"feature": str(r.feature), "label": f"{r.label} ({r.value:.2f})", "impact": float(r.shap)}
            for r in local_shap["by_feature"].itertuples(index=False)
        ]
        render_shap_waterfall(contribs, top_n=10, height=290)

    st.markdown(
        '<div class="ember-headline" style="margin:6px 0 8px 0;">Live API Scoring &amp; SHAP (/predict + /explain)</div>',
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
            render_error_state("FastAPI inference failed", str(exc))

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
            render_shap_waterfall(all_contribs, top_n=10, height=290)
        else:
            st.info("API returned zero non-zero SHAP attributions for this input.")


def render() -> None:
    """Render the Geospatial Intelligence page."""
    init_state()
    th = get_theme(get_appearance())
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
        description="Interactive 0.5-degree India spatial workspace, MODIS FIRMS anomalies, and live cell diagnostics.",
        as_of_date=date_str,
        data_source=forecast["data_source"] if data_avail else "docs/audit/cells_final_tmax_audit.csv",
        horizon=horizon,
    )

    if not data_avail:
        render_simulated_weather_banner(
            "Per-day forecast parquet absent; showing 0.5° grid audit Tmax layer with live API cell scoring"
        )

    available_ids = (
        sorted(pred_df["cell_id"].astype(str).tolist())
        if not pred_df.empty
        else (sorted(grid_df["cell_id"].astype(str).tolist()) if not grid_df.empty else [])
    )
    current_sel = st.session_state.get("selected_cell_id")
    if current_sel not in available_ids and available_ids:
        current_sel = available_ids[0]
        set_selected_cell(current_sel)

    # Floating Glass Filter Toolbar Strip
    with st.container(border=True, key="geo_filter_toolbar"):
        tb1, tb2, tb3, tb4 = st.columns([2.0, 1.0, 1.0, 1.2], gap="medium")
        with tb1:
            selected_bands = st.multiselect(
                "Risk Classification Filter",
                options=list(RISK_BAND_ORDER),
                default=bands,
                key="geo_band_filter",
            )
            st.session_state["band_filter"] = selected_bands
        with tb2:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            show_firms = st.checkbox(
                "FIRMS Detections",
                value=False,
                disabled=firms["detections_day"].empty,
                help="Overlay daily NASA FIRMS detections when processed detections parquet exists.",
                key="geo_show_firms",
            )
        with tb3:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            offline_canvas = st.checkbox(
                "No-Basemap Canvas",
                value=False,
                key="geo_offline_canvas",
            )
        with tb4:
            if available_ids:
                chosen = st.selectbox(
                    "Search / Inspect Cell",
                    options=available_ids,
                    index=available_ids.index(current_sel) if current_sel in available_ids else 0,
                    key="geo_cell_selector",
                )
                if chosen != current_sel:
                    set_selected_cell(chosen)
                    current_sel = chosen

    # ~70% Map Workspace / ~30% Floating Liquid Glass Inspector
    map_col, insp_col = st.columns([2.25, 1.0], gap="large")

    with map_col:
        if data_avail and not pred_df.empty:
            filtered = pred_df[pred_df["risk_band"].isin(selected_bands)] if selected_bands else pred_df.iloc[0:0]
            render_section_header(
                "0.5-Degree Spatial Risk Canvas",
                f"Showing {len(filtered):,} of {len(pred_df):,} primary cells ({region}). Click any cell polygon to inspect.",
            )
            if filtered.empty:
                render_empty_state(
                    "No grid cells match current filter",
                    "Adjust the Risk Classification Filter or Region Filter in the sidebar.",
                )
            else:
                clicked = render_risk_map(
                    filtered,
                    geojson=geojson,
                    value_col="score",
                    hover_mode="risk",
                    detections_df=firms["detections_day"] if show_firms else None,
                    selected_cell_id=st.session_state.get("selected_cell_id"),
                    height=680,
                    interactive=True,
                    offline_canvas=offline_canvas,
                    key="geo_main_risk_map",
                )
                if clicked and clicked != st.session_state.get("selected_cell_id"):
                    set_selected_cell(clicked)
                    st.rerun()
                counts = filtered["risk_band"].value_counts().to_dict()
                render_risk_band_legend({b: int(counts.get(b, 0)) for b in RISK_BAND_ORDER})
        elif not grid_df.empty:
            render_section_header(
                "0.5-Degree Spatial Monitoring Canvas",
                f"Showing {len(grid_df):,} India grid cells ({region}). Click any polygon to load diagnostics.",
            )
            val_col = "max_daily_tmax" if "max_daily_tmax" in grid_df.columns else "lat_c"
            clicked = render_risk_map(
                grid_df,
                geojson=geojson,
                value_col=val_col,
                hover_mode="audit_tmax" if val_col == "max_daily_tmax" else "grid_only",
                selected_cell_id=st.session_state.get("selected_cell_id"),
                height=680,
                interactive=True,
                offline_canvas=offline_canvas,
                key="geo_audit_risk_map",
            )
            if clicked and clicked != st.session_state.get("selected_cell_id"):
                set_selected_cell(clicked)
                st.rerun()
            basemap_name = "CartoDB DarkMatter" if th["is_dark"] else "CartoDB Positron"
            st.markdown(
                f'<div class="ember-glass-legend">'
                f'<span class="ember-caption">Basemap: {basemap_name}</span>'
                f'<span class="ember-caption">·</span>'
                f'<span class="ember-caption">Color scale: 2014–2025 Open-Meteo Archive Max Tmax (°C)</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            render_empty_state("Grid layer unavailable", "Verify docs/audit/cells_final_tmax_audit.csv exists.")

    with insp_col:
        with st.container(border=True, key="geo_inspector_glass"):
            render_section_header(
                "Cell Inspector",
                "Geographic metadata, thermal bounds & live SHAP.",
            )
            if available_ids and current_sel:
                _render_cell_diagnostics(current_sel, date_str, pred_df, grid_df)
            else:
                render_empty_state("No grid cells available", "Change the Region Filter to view cells.")


if __name__ == "__main__":
    render()
