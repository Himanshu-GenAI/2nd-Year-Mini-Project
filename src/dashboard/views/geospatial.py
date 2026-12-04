"""Geospatial Intelligence view: spatial risk workspace & live cell inspector."""

from __future__ import annotations

import html
from datetime import date

import pandas as pd
import streamlit as st

from src.dashboard.api_client import ApiClientError, get_api_client
from src.dashboard.components.empty_state import render_empty_state
from src.dashboard.components.error_state import render_error_state
from src.dashboard.components.map_view import (
    BASEMAP_CHOICES,
    render_map_hud,
    render_risk_band_legend,
    render_risk_map,
    resolve_map_style,
)
from src.dashboard.components.risk_chip import render_risk_chip
from src.dashboard.components.section_header import render_page_header, render_section_header
from src.dashboard.components.shap_charts import render_shap_waterfall
from src.dashboard.components.status_badge import render_simulated_weather_banner
from src.dashboard.data_access import (
    build_grid_geojson,
    fetch_historical_cell_weather,
    get_place_name,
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
    place_name = str(g_row.get("place_name") or get_place_name(cell_id))

    st.markdown(
        f'<div style="padding-bottom:12px;border-bottom:1px solid {th["hairline"]};margin-bottom:12px;">'
        f'<div class="ember-eyebrow">Selected Location</div>'
        f'<div style="font-size:1.38rem;line-height:1.75rem;font-weight:600;letter-spacing:-0.018em;color:{pal.text_primary};margin-top:3px;">'
        f'{html.escape(place_name)} <span style="font-weight:400;color:{pal.text_secondary};">· {html.escape(state_name)}</span></div>'
        f'<div class="ember-caption ember-tabular" style="margin-top:4px;">'
        f'{lat_c:.2f}°N, {lon_c:.2f}°E · 0.5° sector [{float(g_row["lat_min"]):.1f}–{float(g_row["lat_max"]):.1f}°N, '
        f'{float(g_row["lon_min"]):.1f}–{float(g_row["lon_max"]):.1f}°E]'
        f"</div></div>",
        unsafe_allow_html=True,
    )

    p_row = None
    if not pred_df.empty:
        p_match = pred_df[pred_df["cell_id"].astype(str) == str(cell_id)]
        if not p_match.empty:
            p_row = p_match.iloc[0]
            render_risk_chip(str(p_row["risk_band"]), probability=float(p_row["score"]))

    weather_info = load_cell_weather_series(cell_id)
    w_day = None
    wdf = weather_info.get("df", pd.DataFrame())
    if not wdf.empty and "date" in wdf.columns:
        w_match = wdf[wdf["date"].dt.strftime("%Y-%m-%d") == date_str]
        if not w_match.empty:
            w_day = w_match.iloc[0]

    hist_day = None
    if p_row is None and w_day is None:
        hist_res = fetch_historical_cell_weather(cell_id, lat_c, lon_c, date_str)
        if hist_res.get("available"):
            hist_day = hist_res

    if p_row is not None and "temp_max_c" in p_row.index and pd.notna(p_row["temp_max_c"]):
        tmax_live = f"{float(p_row['temp_max_c']):.1f} °C"
        tmin_live = f"{float(p_row['temp_min_c']):.1f} °C" if "temp_min_c" in p_row.index and pd.notna(p_row["temp_min_c"]) else "Not available"
        tmax_label, tmin_label = "Day Max Temp", "Day Min Temp"
        weather_source_label = str(weather_info["source"])
    elif w_day is not None:
        tmax_live = f"{float(w_day['temperature_2m_max']):.1f} °C"
        tmin_live = f"{float(w_day['temperature_2m_min']):.1f} °C" if "temperature_2m_min" in w_day.index else "Not available"
        tmax_label, tmin_label = "Day Max Temp", "Day Min Temp"
        weather_source_label = str(weather_info["source"])
    elif hist_day is not None:
        tmax_live = f"{float(hist_day['temp_max_c']):.1f} °C"
        tmin_live = f"{float(hist_day['temp_min_c']):.1f} °C"
        tmax_label, tmin_label = f"Day Max Temp ({date_str})", f"Day Min Temp ({date_str})"
        weather_source_label = str(hist_day["source"])
        # Score historical date live via FastAPI if online
        if p_row is None and f"hist_api_{cell_id}_{date_str}" not in st.session_state:
            try:
                api_res = get_api_client().predict(
                    lat_c,
                    lon_c,
                    features={
                        "temp_max_c": hist_day["temp_max_c"],
                        "temp_min_c": hist_day["temp_min_c"],
                        "precip_24h_mm": hist_day["precip_24h_mm"],
                        "kbdi": hist_day["kbdi"],
                        "kbdi_delta_7d": hist_day["kbdi_delta_7d"],
                        "temp_max_rolling_mean_7d": hist_day["temp_max_rolling_mean_7d"],
                        "precip_rolling_sum_14d": hist_day["precip_rolling_sum_14d"],
                        "precip_rolling_sum_30d": hist_day["precip_rolling_sum_30d"],
                        "day_of_year_sin": hist_day["day_of_year_sin"],
                        "day_of_year_cos": hist_day["day_of_year_cos"],
                        "month": hist_day["month"],
                    },
                )
                st.session_state[f"hist_api_{cell_id}_{date_str}"] = api_res
            except ApiClientError:
                st.session_state[f"hist_api_{cell_id}_{date_str}"] = None
        cached_hist_api = st.session_state.get(f"hist_api_{cell_id}_{date_str}")
        if cached_hist_api is not None:
            render_risk_chip(risk_band(cached_hist_api.fire_probability), probability=cached_hist_api.fire_probability)
    else:
        tmax_live = f"{float(g_row['max_daily_tmax']):.1f} °C" if "max_daily_tmax" in g_row else "Not available"
        tmin_live = f"{float(g_row['min_daily_tmax']):.1f} °C" if "min_daily_tmax" in g_row else "Not available"
        tmax_label, tmin_label = "11-Yr Record High (2014–25)", "11-Yr Lowest High (2014–25)"
        weather_source_label = str(weather_info["source"])

    kbdi_num = (
        float(p_row["kbdi"])
        if p_row is not None and "kbdi" in p_row.index and pd.notna(p_row["kbdi"])
        else (
            float(w_day["kbdi"])
            if w_day is not None and "kbdi" in w_day.index
            else (float(hist_day["kbdi"]) if hist_day is not None else None)
        )
    )
    kbdi_val = f"{kbdi_num:.0f}" if kbdi_num is not None else "-"
    kbdi_pct = max(0.0, min(100.0, (kbdi_num / 800.0) * 100.0)) if kbdi_num is not None else 0.0
    kbdi_bar_color = (
        pal.risk_extreme
        if (kbdi_num or 0.0) >= 600
        else (pal.risk_high if (kbdi_num or 0.0) >= 400 else (pal.risk_moderate if (kbdi_num or 0.0) >= 200 else pal.accent))
    )
    precip_val = (
        f"{float(p_row['precip_24h_mm']):.1f} mm"
        if p_row is not None and "precip_24h_mm" in p_row.index and pd.notna(p_row["precip_24h_mm"])
        else (
            f"{float(w_day['precipitation_sum']):.1f} mm"
            if w_day is not None and "precipitation_sum" in w_day.index
            else (f"{float(hist_day['precip_24h_mm']):.1f} mm" if hist_day is not None else "-")
        )
    )

    st.markdown(
        f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:14px 0;border-top:1px solid {th["hairline"]};border-bottom:1px solid {th["hairline"]};margin:10px 0 12px 0;">'
        f'<div><div class="ember-eyebrow">{tmax_label}</div><div class="ember-tabular" style="font-size:1.65rem;line-height:2rem;font-weight:600;margin-top:4px;color:{pal.text_primary};">{tmax_live}</div></div>'
        f'<div><div class="ember-eyebrow">{tmin_label}</div><div class="ember-tabular" style="font-size:1.65rem;line-height:2rem;font-weight:600;margin-top:4px;color:{pal.text_primary};">{tmin_live}</div></div>'
        f'<div style="grid-column:1 / -1;padding-top:4px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:baseline;">'
        f'<span class="ember-eyebrow">Keetch-Byram Drought Index (0–800)</span>'
        f'<span class="ember-tabular" style="font-size:1.1rem;font-weight:600;color:{pal.text_primary};">{kbdi_val}</span></div>'
        f'<div style="height:6px;border-radius:999px;background:{th["hairline"]};margin-top:6px;overflow:hidden;">'
        f'<div style="width:{kbdi_pct:.1f}%;height:100%;border-radius:999px;background:{kbdi_bar_color};"></div></div></div>'
        f'<div><div class="ember-eyebrow">24h Precipitation</div><div class="ember-tabular" style="font-size:1.05rem;font-weight:600;margin-top:3px;color:{pal.text_primary};">{precip_val}</div></div>'
        f'<div><div class="ember-eyebrow">RH &amp; Wind</div><div class="ember-caption" style="margin-top:4px;color:{pal.text_muted};">Omitted in Model v1</div></div>'
        f"</div>"
        f'<div class="ember-caption" style="margin-bottom:14px;">Source: {html.escape(weather_source_label)}</div>',
        unsafe_allow_html=True,
    )

    local_shap = load_local_shap_for_cell(cell_id, date_str)
    if local_shap["available"] and not local_shap["by_feature"].empty:
        st.markdown(
            f'<div class="ember-headline" style="margin:6px 0;padding-top:10px;border-top:1px solid {th["hairline"]};">Local TreeSHAP (Parquet)</div>',
            unsafe_allow_html=True,
        )
        contribs = [
            {"feature": str(r.feature), "label": f"{r.label} ({r.value:.2f})", "impact": float(r.shap)}
            for r in local_shap["by_feature"].itertuples(index=False)
        ]
        render_shap_waterfall(contribs, top_n=10, height=290)

    st.markdown(
        f'<div class="ember-headline" style="margin:4px 0 10px 0;padding-top:12px;border-top:1px solid {th["hairline"]};">Live API Scoring &amp; SHAP (/predict + /explain)</div>',
        unsafe_allow_html=True,
    )
    latest_w = wdf.iloc[-1] if not wdf.empty else None
    default_tmax = (
        float(p_row["temp_max_c"])
        if (p_row is not None and "temp_max_c" in p_row.index and pd.notna(p_row["temp_max_c"]))
        else (
            float(hist_day["temp_max_c"])
            if hist_day is not None
            else (float(latest_w["temperature_2m_max"]) if latest_w is not None else float(g_row.get("max_daily_tmax", 36.5)))
        )
    )
    default_kbdi = (
        float(p_row["kbdi"])
        if (p_row is not None and "kbdi" in p_row.index and pd.notna(p_row["kbdi"]))
        else (
            float(hist_day["kbdi"])
            if hist_day is not None
            else (float(latest_w["kbdi"]) if latest_w is not None and "kbdi" in latest_w.index else 480.0)
        )
    )
    default_rain = (
        float(p_row["precip_24h_mm"])
        if (p_row is not None and "precip_24h_mm" in p_row.index and pd.notna(p_row["precip_24h_mm"]))
        else (
            float(hist_day["precip_24h_mm"])
            if hist_day is not None
            else (float(latest_w["precipitation_sum"]) if latest_w is not None and "precipitation_sum" in latest_w.index else 0.0)
        )
    )
    with st.expander("Input weather / drought telemetry for API call", expanded=not local_shap["available"]):
        in_tmax = st.number_input("Max Temp (°C)", min_value=-60.0, max_value=60.0, value=min(60.0, default_tmax), step=0.5, key=f"geo_tmax_{cell_id}_{date_str}")
        in_kbdi = st.number_input("KBDI (0–800)", min_value=0.0, max_value=800.0, value=min(800.0, max(0.0, default_kbdi)), step=10.0, key=f"geo_kbdi_{cell_id}_{date_str}")
        in_rain = st.number_input("24h Precip (mm)", min_value=0.0, max_value=500.0, value=max(0.0, default_rain), step=1.0, key=f"geo_rain_{cell_id}_{date_str}")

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
            with st.spinner(f"Querying FastAPI for {place_name}, {state_name}..."):
                pred_res = client.predict(lat_c, lon_c, features=payload_feats)
                exp_res = client.explain(lat_c, lon_c, features=payload_feats)
            st.session_state[f"live_api_{cell_id}"] = (pred_res, exp_res)
            st.success(f"Scored {place_name} ({pred_res.risk_level}, {pred_res.fire_probability:.1%}).")
        except ApiClientError as exc:
            render_error_state(
                "FastAPI inference unavailable",
                f"{exc}\nConfigured backend: {client.base_url}",
            )

    cached_live = st.session_state.get(f"live_api_{cell_id}")
    if cached_live:
        pred_res, exp_res = cached_live
        render_risk_chip(risk_band(pred_res.fire_probability), probability=pred_res.fire_probability)
        st.caption(f"Live API response · {place_name}, {state_name} · timestamp={pred_res.prediction_time[:19]}Z")
        all_contribs = [
            {"feature": f.feature, "label": f.feature, "impact": f.impact}
            for f in (exp_res.top_risk_drivers + exp_res.top_mitigating_factors)
        ]
        if all_contribs:
            render_shap_waterfall(all_contribs, top_n=10, height=290)
        else:
            st.info("API returned zero non-zero SHAP attributions for this input.")


def _on_cell_select_change() -> None:
    """Sync dropdown selection into shared selected_cell_id."""
    chosen = st.session_state.get("geo_cell_selector")
    if chosen:
        set_selected_cell(str(chosen))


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
        description="Interactive 0.5-degree India spatial workspace, MODIS FIRMS anomalies, and live cell diagnostics.",
        as_of_date=date_str,
        data_source=forecast["data_source"] if data_avail else "docs/audit/cells_final_tmax_audit.csv",
        horizon=horizon,
    )

    if not data_avail:
        render_simulated_weather_banner(
            "Per-day forecast parquet absent; showing 0.5° grid audit Tmax layer with live API cell scoring"
        )

    source_df = pred_df if not pred_df.empty else grid_df
    place_labels: dict[str, str] = {}
    if not source_df.empty:
        for row in source_df.itertuples(index=False):
            cid = str(row.cell_id)
            pname = str(getattr(row, "place_name", "") or get_place_name(cid))
            st_lbl = str(getattr(row, "state", "India"))
            place_labels[cid] = f"{pname}, {st_lbl}"
    available_ids = sorted(place_labels.keys(), key=lambda c: place_labels[c])
    current_sel = st.session_state.get("selected_cell_id")
    if current_sel not in available_ids and available_ids:
        current_sel = available_ids[0]
        set_selected_cell(current_sel)

    # Floating Glass Filter Toolbar Strip
    with st.container(border=True, key="geo_filter_toolbar"):
        tb1, tb2, tb3, tb4 = st.columns([0.98, 2.05, 0.98, 1.24], gap="medium")
        with tb1:
            try:
                cur_dt = date.fromisoformat(date_str)
            except ValueError:
                cur_dt = date(2026, 12, 3)
            if "geo_date_input" not in st.session_state or st.session_state.get("_prev_geo_synced_date") != cur_dt:
                st.session_state["geo_date_input"] = cur_dt
                st.session_state["_prev_geo_synced_date"] = cur_dt
            geo_date = st.date_input(
                "Forecast Date",
                min_value=date(2015, 1, 1),
                max_value=date(2026, 12, 31),
                key="geo_date_input",
            )
            if geo_date != cur_dt:
                st.session_state["_pending_date_sync"] = geo_date
                st.session_state["_prev_geo_synced_date"] = geo_date
                st.session_state["selected_date"] = geo_date
                st.rerun()
        with tb2:
            selected_bands = st.multiselect(
                "Risk Classification Filter",
                options=list(RISK_BAND_ORDER),
                default=bands,
                key="geo_band_filter",
            )
            st.session_state["band_filter"] = selected_bands
        with tb3:
            prob_threshold = st.slider(
                "Min Risk Threshold",
                min_value=0.0,
                max_value=0.95,
                value=float(st.session_state.get("prob_threshold", 0.0)),
                step=0.05,
                disabled=not data_avail,
                help="Filter grid cells above calibrated ignition probability (active when forecast parquet exists).",
                key="geo_prob_threshold",
            )
            st.session_state["prob_threshold"] = float(prob_threshold)
        with tb4:
            if available_ids:
                if st.session_state.get("geo_cell_selector") != current_sel and current_sel in available_ids:
                    st.session_state["geo_cell_selector"] = current_sel
                st.selectbox(
                    "Search / Inspect Location",
                    options=available_ids,
                    index=available_ids.index(current_sel) if current_sel in available_ids else 0,
                    format_func=lambda cid: place_labels.get(cid, cid),
                    key="geo_cell_selector",
                    on_change=_on_cell_select_change,
                )

        sub1, sub2, sub3 = st.columns([1.35, 1.1, 2.1], gap="medium")
        with sub1:
            basemap_opts = list(BASEMAP_CHOICES.keys())
            cur_bm = str(st.session_state.get("basemap_choice", "Auto (Theme)"))
            basemap_choice = st.selectbox(
                "Basemap Style",
                options=basemap_opts,
                index=basemap_opts.index(cur_bm) if cur_bm in basemap_opts else 0,
                key="geo_basemap_select",
            )
            st.session_state["basemap_choice"] = basemap_choice
        with sub2:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            firms_avail = not firms["detections_day"].empty
            firms_dt = firms.get("detections_date")
            firms_label = (
                f"FIRMS Detections ({firms_dt})"
                if firms_avail and firms.get("detections_is_latest") and firms_dt
                else "FIRMS Detections"
            )
            show_firms = st.checkbox(
                firms_label,
                value=firms_avail,
                disabled=not firms_avail,
                help=(
                    f"Overlay NASA FIRMS active fire detections from {firms_dt or date_str}."
                    if firms_avail
                    else "No NASA FIRMS detections available on or before the selected date."
                ),
                key="geo_show_firms",
            )
        with sub3:
            style_code = resolve_map_style(basemap_choice, get_appearance())
            _style_labels = {
                "carto-positron": "CartoDB Positron",
                "carto-darkmatter": "CartoDB DarkMatter",
                "open-street-map": "OpenStreetMap",
                "white-bg": "No-Basemap Canvas",
            }
            basemap_label = _style_labels.get(style_code, basemap_choice)
            st.markdown(
                f'<div class="ember-caption ember-tabular" style="padding-top:32px;">'
                f'Active Scope: {html.escape(region)} · Horizon: {html.escape(horizon)} · Basemap: {html.escape(basemap_label)}'
                f"</div>",
                unsafe_allow_html=True,
            )

    # 70% Map Workspace / 30% Floating Liquid Glass Inspector
    map_col, insp_col = st.columns([2.3, 1.0], gap="large")

    with map_col:
        if data_avail and not pred_df.empty:
            filtered = pred_df[pred_df["risk_band"].isin(selected_bands)] if selected_bands else pred_df.iloc[0:0]
            if prob_threshold > 0.0 and not filtered.empty:
                filtered = filtered[filtered["score"] >= prob_threshold]
            render_section_header(
                "0.5-Degree Spatial Risk Canvas",
                f"Showing {len(filtered):,} of {len(pred_df):,} primary cells ({region}). Click any cell polygon to inspect.",
            )
            if filtered.empty:
                render_empty_state(
                    "No grid cells match current filter",
                    "Adjust the Risk Classification Filter, Min Risk Threshold, or Region Filter.",
                )
            else:
                sel_id = st.session_state.get("selected_cell_id")
                sel_label = get_place_name(sel_id) if sel_id else None
                firms_n = len(firms["detections_day"]) if (show_firms and not firms["detections_day"].empty) else None
                render_map_hud(
                    layer_label="Predicted Risk Probability",
                    cell_count=len(filtered),
                    basemap_label=basemap_label,
                    selected_label=sel_label,
                    firms_count=firms_n,
                )
                clicked = render_risk_map(
                    filtered,
                    geojson=geojson,
                    value_col="score",
                    hover_mode="risk",
                    detections_df=firms["detections_day"] if show_firms else None,
                    selected_cell_id=sel_id,
                    basemap_choice=basemap_choice,
                    height=740,
                    interactive=True,
                    key="geo_main_risk_map",
                )
                prev_click = st.session_state.get("_last_map_click")
                if clicked != prev_click:
                    st.session_state["_last_map_click"] = clicked
                    if clicked and clicked != sel_id:
                        set_selected_cell(clicked)
                        st.rerun()
                counts = filtered["risk_band"].value_counts().to_dict()
                render_risk_band_legend(
                    {b: int(counts.get(b, 0)) for b in RISK_BAND_ORDER},
                    basemap_label=basemap_label,
                    floating=True,
                )
        elif not grid_df.empty:
            render_section_header(
                "0.5-Degree Spatial Monitoring Canvas",
                f"Showing {len(grid_df):,} India grid cells ({region}). Click any polygon to load diagnostics.",
            )
            sel_id = st.session_state.get("selected_cell_id")
            sel_label = get_place_name(sel_id) if sel_id else None
            render_map_hud(
                layer_label="11-Yr Audit Tmax Baseline",
                cell_count=len(grid_df),
                basemap_label=basemap_label,
                selected_label=sel_label,
            )
            val_col = "max_daily_tmax" if "max_daily_tmax" in grid_df.columns else "lat_c"
            clicked = render_risk_map(
                grid_df,
                geojson=geojson,
                value_col=val_col,
                hover_mode="audit_tmax" if val_col == "max_daily_tmax" else "grid_only",
                selected_cell_id=sel_id,
                basemap_choice=basemap_choice,
                height=740,
                interactive=True,
                key="geo_audit_risk_map",
            )
            prev_click = st.session_state.get("_last_audit_map_click")
            if clicked != prev_click:
                st.session_state["_last_audit_map_click"] = clicked
                if clicked and clicked != sel_id:
                    set_selected_cell(clicked)
                    st.rerun()
            st.markdown(
                f'<div class="ember-glass-legend ember-glass-legend--floating">'
                f'<span class="ember-caption">Color scale: 2014–2025 Open-Meteo Archive Max Tmax (°C)</span>'
                f'<span class="ember-caption ember-tabular">{html.escape(basemap_label)}</span>'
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
