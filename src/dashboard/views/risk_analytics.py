"""Risk Analytics view — adaptive Light/Dark scientific environmental & fire analytics."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.components.charts import (
    render_correlation_heatmap,
    render_risk_band_distribution,
    render_scatter_driver,
    render_tier_share_bars,
    render_timeseries_chart,
)
from src.dashboard.components.data_table import render_data_table
from src.dashboard.components.empty_state import render_empty_state
from src.dashboard.components.kpi_card import render_telemetry_strip
from src.dashboard.components.section_header import render_page_header, render_section_header
from src.dashboard.data_access import (
    get_place_name,
    load_cell_weather_series,
    load_firms_timeseries,
    load_forecast_for_date,
    load_model_intelligence_artifacts,
)
from src.dashboard.state import get_appearance, init_state
from src.dashboard.theme import (
    get_theme,
    plotly_config,
    register_ember_plotly_template,
)


def render() -> None:
    """Render the Risk Analytics scientific analysis workspace."""
    init_state()
    appearance = get_appearance()
    th = get_theme(appearance)
    pal = th["palette"]
    tname = register_ember_plotly_template(appearance)

    date_str = str(st.session_state["selected_date"])
    horizon = str(st.session_state["selected_horizon"])
    region = str(st.session_state["region_filter"])
    selected_cell = st.session_state.get("selected_cell_id")

    forecast = load_forecast_for_date(date_str, horizon, region_filter=region)
    firms = load_firms_timeseries(date_str)
    model_art = load_model_intelligence_artifacts()

    pred_df: pd.DataFrame = forecast["predictions"]
    grid_df: pd.DataFrame = forecast["grid"]
    data_avail: bool = forecast["data_available"]
    breakdown_df: pd.DataFrame = model_art.get("breakdown", pd.DataFrame())

    render_page_header(
        title="Risk Analytics",
        description="Historical fire activity, seasonal & regional hazard profiles, and meteorological telemetry.",
        as_of_date=date_str,
        data_source="FIRMS + Open-Meteo Archive Audits",
        horizon=horizon,
    )

    mean_peak_tmax = (
        f"{float(grid_df['max_daily_tmax'].mean()):.1f} °C"
        if not grid_df.empty and "max_daily_tmax" in grid_df.columns
        else "Not available"
    )
    total_firms = (
        f"{int(firms['yearly']['kept_rows'].sum()):,}"
        if not firms["yearly"].empty and "kept_rows" in firms["yearly"].columns
        else "Not available"
    )
    render_telemetry_strip(
        [
            {
                "label": "Mean Cell Peak Tmax",
                "value": mean_peak_tmax,
                "caption": f"Open-Meteo archive · {len(grid_df):,} cells",
                "value_color": pal.accent_text,
            },
            {
                "label": "FIRMS Kept Detections",
                "value": total_firms,
                "caption": "2015–2025 MODIS C6.1 vegetation fires",
                "value_color": pal.text_primary,
            },
            {
                "label": "Precipitation & KBDI",
                "value": "Archive + API",
                "caption": "Daily precip_24h_mm feeds recursive KBDI",
                "value_color": pal.secondary_accent,
            },
            {
                "label": "Humidity & Wind Speed",
                "value": "Deferred",
                "caption": "Not in Model v1 Open-Meteo inputs",
                "value_color": pal.text_secondary,
            },
        ]
    )

    # Row 1: Asymmetric 62% / 38% Temporal + Seasonal Band (content layer)
    r1_left, r1_right = st.columns([1.6, 1.0], gap="large")
    with r1_left:
        if firms["has_processed_firms"]:
            render_section_header(
                "Observed FIRMS Detections Over Time",
                "Daily NASA FIRMS MODIS C6.1 counts (2015–2025; source: data/processed/fire_cell_day.parquet).",
            )
            render_timeseries_chart(
                firms["daily"].tail(365),
                x_col="date",
                y_col="detections",
                x_title="Date (UTC)",
                y_title="Detections (count)",
                line_color=pal.accent,
                height=310,
                hover_fmt=",.0f",
            )
        elif not firms["yearly"].empty:
            render_section_header(
                "Annual Fire Activity (2015–2025)",
                "Filtered MODIS vegetation detections vs raw rows (source: docs/audit/firms_yearly_summary.csv).",
            )
            ydf = firms["yearly"]
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    x=ydf["year"],
                    y=ydf["kept_rows"],
                    name="Kept (type=0, conf>=30)",
                    marker_color=pal.accent,
                    hovertemplate="Year %{x}<br>Kept: %{y:,} detections<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=ydf["year"],
                    y=ydf["raw_rows"],
                    name="Raw MODIS rows",
                    mode="lines+markers",
                    line=dict(color=pal.text_secondary, width=2),
                    hovertemplate="Year %{x}<br>Raw: %{y:,} rows<extra></extra>",
                )
            )
            fig.update_layout(
                template=tname,
                height=310,
                xaxis_title="Calendar Year",
                yaxis_title="FIRMS Detections (count)",
            )
            st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))
        else:
            render_empty_state("FIRMS trend unavailable", "No FIRMS audit file found.")

    with r1_right:
        if not breakdown_df.empty:
            season_df = breakdown_df[breakdown_df["dimension"] == "season"].copy()
            render_section_header(
                "Seasonal Ignition Rate & Recall",
                "2023 validation primary-set base fire rate (%) & Recall@10%.",
            )
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    x=season_df["bucket"],
                    y=season_df["base_rate"] * 100.0,
                    name="Ignition Rate (%)",
                    marker_color=pal.accent,
                    hovertemplate="<b>%{x}</b><br>Base Rate: %{y:.2f}%<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=season_df["bucket"],
                    y=season_df["recall_top10"] * 100.0,
                    name="Recall@10% (%)",
                    mode="lines+markers",
                    line=dict(color=pal.secondary_accent, width=2.4),
                    yaxis="y2",
                    hovertemplate="<b>%{x}</b><br>Recall@10%: %{y:.1f}%<extra></extra>",
                )
            )
            fig.update_layout(
                template=tname,
                height=310,
                xaxis_title="Season (2023 Val)",
                yaxis_title="Base Fire Rate (%)",
                yaxis2=dict(
                    title="Recall@10% (%)",
                    overlaying="y",
                    side="right",
                    showgrid=False,
                    tickfont=dict(color=pal.text_secondary, size=11),
                    title_font=dict(color=pal.text_secondary, size=12),
                ),
            )
            st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))
        else:
            render_empty_state("Seasonal breakdown unavailable", "Run scripts/run_phase_e.py.")

    # Row 2: State Fire Frequency vs Temperature Climatology & Risk Distribution
    st.markdown('<div class="ember-hairline-top"></div>', unsafe_allow_html=True)
    r2_a, r2_b, r2_c = st.columns([1.1, 1.1, 0.9], gap="large")

    with r2_a:
        if not breakdown_df.empty:
            state_df = breakdown_df[breakdown_df["dimension"] == "state"].sort_values("base_rate", ascending=True)
            render_section_header(
                "Top-10 States by Fire Frequency",
                "2023 validation primary-set ignition rate (%).",
            )
            max_rate = float((state_df["base_rate"] * 100.0).max()) if not state_df.empty else 10.0
            fig = go.Figure(
                go.Bar(
                    x=state_df["base_rate"] * 100.0,
                    y=state_df["bucket"],
                    orientation="h",
                    marker_color=pal.accent,
                    text=(state_df["base_rate"] * 100.0).map(lambda v: f"{v:.2f}%"),
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="<b>%{y}</b><br>Base Rate: %{x:.2f}%<extra></extra>",
                )
            )
            fig.update_layout(
                template=tname,
                height=330,
                xaxis_title="New Ignition Rate (%)",
                xaxis_range=[0.0, max_rate * 1.24 if max_rate > 0 else 10.0],
                yaxis_title="",
                margin=dict(l=20, r=42, t=16, b=46),
            )
            st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))
        else:
            render_empty_state("State breakdown unavailable", "Run scripts/run_phase_e.py.")

    with r2_b:
        if not grid_df.empty and {"max_daily_tmax", "min_daily_tmax"}.issubset(grid_df.columns):
            render_section_header(
                "Temperature Climatology Spread (°C)",
                f"Max vs Min daily 2m Tmax across {len(grid_df):,} cells.",
            )
            render_scatter_driver(
                grid_df,
                x_col="min_daily_tmax",
                y_col="max_daily_tmax",
                x_title="Min Daily Tmax (°C)",
                y_title="Max Daily Tmax (°C)",
                height=330,
            )
        else:
            render_empty_state("Cell temperature audit unavailable", "Verify docs/audit/cells_final_tmax_audit.csv.")

    with r2_c:
        if data_avail and not pred_df.empty:
            render_section_header("Probability & Risk Distribution", f"Active forecast ({date_str}).")
            render_risk_band_distribution(pred_df, height=330)
        else:
            shares = model_art.get("frozen_tiers", {}).get("observed_2023_val_shares", {})
            if shares:
                render_section_header("Frozen Risk Distribution", "2023 validation primary-set shares.")
                render_tier_share_bars(shares, height=330)
            else:
                render_empty_state("Risk distribution unavailable", "configs/tiers_v1_frozen.yaml not found.")

    # Row 3: Meteorological Drivers (Tmax, Precip, KBDI, RH/Wind audit note) + Cell Explorer
    st.markdown('<div class="ember-hairline-top"></div>', unsafe_allow_html=True)
    tab_weather, tab_table = st.tabs(["Meteorological Drivers & Correlation", "Ranked Grid Cells Explorer & Export"])

    with tab_weather:
        w_left, w_right = st.columns([1.2, 1.0], gap="large")
        with w_left:
            target_cell = selected_cell or (str(grid_df.iloc[0]["cell_id"]) if not grid_df.empty else "r30c24")
            target_place = get_place_name(target_cell)
            weather_info = load_cell_weather_series(target_cell)
            render_section_header(
                f"Location Meteorological Timeseries — {target_place}",
                f"Open-Meteo Tmax & Precipitation (KBDI input). Source: {weather_info['source']}.",
            )
            if not weather_info["df"].empty:
                wdf = weather_info["df"].tail(365)
                render_timeseries_chart(
                    wdf,
                    x_col="date",
                    y_col="temperature_2m_max",
                    x_title="Date (UTC)",
                    y_title="Max Temp (°C)",
                    line_color=pal.risk_high,
                    height=300,
                    hover_fmt=".1f",
                )
            else:
                render_empty_state(
                    f"Per-cell weather & KBDI parquet absent for {target_cell}",
                    "Per-cell Open-Meteo parquets (data/raw/weather/cells/*.parquet) are git-ignored. Model v1 uses temperature_2m_max, precipitation_sum, and recursive KBDI; relative humidity and wind speed are deferred post-v1 (docs/era5_note.md).",
                    "python scripts/run_weather_fetch.py",
                )
        with w_right:
            if not grid_df.empty and {"lat_c", "lon_c", "max_daily_tmax", "min_daily_tmax"}.issubset(grid_df.columns):
                render_section_header(
                    "Spatial & Thermal Feature Correlation",
                    f"Pearson correlation across {len(grid_df):,} grid cells.",
                )
                corr_cols = [c for c in ["lat_c", "lon_c", "max_daily_tmax", "min_daily_tmax"] if c in grid_df.columns]
                corr_df = grid_df[corr_cols].corr()
                render_correlation_heatmap(corr_df, height=300)
            else:
                render_empty_state("Insufficient numeric features", "Grid audit data unavailable.")

    with tab_table:
        render_section_header(
            "Ranked Locations Explorer & Export",
            f"Filtered locations ({region}) with real place names, coordinates, and measured thermal extremes.",
        )
        if not grid_df.empty:
            cols = [c for c in ["place_name", "state", "lat_c", "lon_c", "max_daily_tmax", "min_daily_tmax"] if c in grid_df.columns]
            table_df = (
                grid_df[cols]
                .sort_values("max_daily_tmax" if "max_daily_tmax" in cols else cols[-1], ascending=False)
                .rename(
                    columns={
                        "place_name": "Location",
                        "state": "State",
                        "lat_c": "Lat (°N)",
                        "lon_c": "Lon (°E)",
                        "max_daily_tmax": "Peak Tmax (°C)",
                        "min_daily_tmax": "Min Tmax (°C)",
                    }
                )
            )
            render_data_table(table_df, max_height_px=340, max_rows=200, float_precision=2)
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            st.download_button(
                "Download Filtered Locations CSV",
                data=table_df.to_csv(index=False).encode("utf-8"),
                file_name=f"ember_locations_{date_str}.csv",
                mime="text/csv",
                key="analytics_download_csv",
            )
        else:
            render_empty_state("No grid cells to export", "Ensure grid audit metadata exists.")


if __name__ == "__main__":
    render()
