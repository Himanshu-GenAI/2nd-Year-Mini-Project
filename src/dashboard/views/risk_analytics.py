"""Risk Analytics page — descriptive temporal, regional, and meteorological analysis."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.components.charts import (
    render_correlation_heatmap,
    render_scatter_driver,
    render_timeseries_chart,
)
from src.dashboard.components.empty_state import render_empty_state
from src.dashboard.components.section_header import render_page_header, render_section_header
from src.dashboard.data_access import (
    load_cell_weather_series,
    load_firms_timeseries,
    load_forecast_for_date,
    load_model_intelligence_artifacts,
)
from src.dashboard.state import init_state
from src.dashboard.theme import (
    PALETTE,
    plotly_config,
    register_ember_plotly_template,
)


def render() -> None:
    """Render the Risk Analytics descriptive analysis page."""
    init_state()
    date_str = str(st.session_state["selected_date"])
    horizon = str(st.session_state["selected_horizon"])
    region = str(st.session_state["region_filter"])
    selected_cell = st.session_state.get("selected_cell_id")

    forecast = load_forecast_for_date(date_str, horizon, region_filter=region)
    firms = load_firms_timeseries(date_str)
    model_art = load_model_intelligence_artifacts()

    grid_df: pd.DataFrame = forecast["grid"]
    breakdown_df: pd.DataFrame = model_art.get("breakdown", pd.DataFrame())

    render_page_header(
        title="Risk Analytics",
        description="Temporal fire activity, seasonal & regional hazard profiles, and meteorological driver distributions.",
        as_of_date=date_str,
        data_source="FIRMS + Open-Meteo Archive Audits",
        horizon=horizon,
    )

    register_ember_plotly_template()

    # Row 1: Temporal Trend + Seasonal Risk Profile
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            if firms["has_processed_firms"]:
                render_section_header(
                    "Observed FIRMS Detections Over Time",
                    "Daily NASA FIRMS MODIS C6.1 counts (2015–2025, count/day; source: data/processed/fire_cell_day.parquet).",
                )
                render_timeseries_chart(
                    firms["daily"].tail(365),
                    x_col="date",
                    y_col="detections",
                    x_title="Date (UTC)",
                    y_title="Detections (count)",
                    line_color=PALETTE.accent,
                    height=270,
                    hover_fmt=",.0f",
                )
            elif not firms["yearly"].empty:
                render_section_header(
                    "Annual Fire Activity (2015–2025)",
                    "Filtered MODIS vegetation detections vs raw rows (count/year; source: docs/audit/firms_yearly_summary.csv).",
                )
                ydf = firms["yearly"]
                fig = go.Figure()
                fig.add_trace(
                    go.Bar(
                        x=ydf["year"],
                        y=ydf["kept_rows"],
                        name="Kept (type=0, conf>=30)",
                        marker_color=PALETTE.accent,
                        hovertemplate="Year %{x}<br>Kept: %{y:,} detections<extra></extra>",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=ydf["year"],
                        y=ydf["raw_rows"],
                        name="Raw MODIS rows",
                        mode="lines+markers",
                        line=dict(color=PALETTE.text_secondary, width=2),
                        hovertemplate="Year %{x}<br>Raw: %{y:,} rows<extra></extra>",
                    )
                )
                fig.update_layout(
                    template="ember_dark",
                    height=270,
                    xaxis_title="Calendar Year",
                    yaxis_title="FIRMS Detections (count)",
                )
                st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))
            else:
                render_empty_state("FIRMS trend unavailable", "No FIRMS audit file found.")

    with c2:
        with st.container(border=True):
            if not breakdown_df.empty:
                season_df = breakdown_df[breakdown_df["dimension"] == "season"].copy()
                render_section_header(
                    "Seasonal Ignition Rate & Model Recall",
                    "2023 Validation Primary Set base fire rate (%) across Indian fire seasons (source: docs/audit/model_v1_breakdown.csv).",
                )
                fig = go.Figure()
                fig.add_trace(
                    go.Bar(
                        x=season_df["bucket"],
                        y=season_df["base_rate"] * 100.0,
                        name="Observed Ignition Rate (%)",
                        marker_color=PALETTE.risk_high,
                        hovertemplate="<b>%{x}</b><br>Base Rate: %{y:.2f}%<extra></extra>",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=season_df["bucket"],
                        y=season_df["recall_top10"] * 100.0,
                        name="Recall@10% (%)",
                        mode="lines+markers",
                        line=dict(color=PALETTE.risk_low, width=2.2),
                        yaxis="y2",
                        hovertemplate="<b>%{x}</b><br>Recall@10%: %{y:.1f}%<extra></extra>",
                    )
                )
                fig.update_layout(
                    template="ember_dark",
                    height=270,
                    xaxis_title="Season (2023 Val)",
                    yaxis_title="Base Fire Rate (%)",
                    yaxis2=dict(
                        title="Recall@10% (%)",
                        overlaying="y",
                        side="right",
                        showgrid=False,
                    ),
                )
                st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))
            else:
                render_empty_state("Seasonal breakdown unavailable", "Run scripts/run_phase_e.py to build breakdown CSV.")

    # Row 2: State Breakdown + Temperature Driver Spread
    c3, c4 = st.columns(2, gap="large")
    with c3:
        with st.container(border=True):
            if not breakdown_df.empty:
                state_df = breakdown_df[breakdown_df["dimension"] == "state"].sort_values("base_rate", ascending=True)
                render_section_header(
                    "Top-10 States by Observed Fire Frequency",
                    "2023 Validation Primary Set new-ignition rate (%) and PR-AUC (source: docs/audit/model_v1_breakdown.csv).",
                )
                max_rate = float((state_df["base_rate"] * 100.0).max()) if not state_df.empty else 10.0
                fig = go.Figure(
                    go.Bar(
                        x=state_df["base_rate"] * 100.0,
                        y=state_df["bucket"],
                        orientation="h",
                        marker_color=PALETTE.risk_high,
                        text=(state_df["base_rate"] * 100.0).map(lambda v: f"{v:.2f}%"),
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate="<b>%{y}</b><br>Base Rate: %{x:.2f}%<extra></extra>",
                    )
                )
                fig.update_layout(
                    template="ember_dark",
                    height=310,
                    xaxis_title="New Ignition Rate (%)",
                    xaxis_range=[0.0, max_rate * 1.24 if max_rate > 0 else 10.0],
                    yaxis_title="",
                    margin=dict(l=20, r=40, t=20, b=48),
                )
                st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))
            else:
                render_empty_state("State breakdown unavailable", "Run scripts/run_phase_e.py.")

    with c4:
        with st.container(border=True):
            if not grid_df.empty and {"max_daily_tmax", "min_daily_tmax"}.issubset(grid_df.columns):
                render_section_header(
                    "Cell Temperature Climatology Spread (°C)",
                    f"Max vs Min daily 2m temperature across {len(grid_df):,} cells (2014–2025 Open-Meteo archive; source: docs/audit/cells_final_tmax_audit.csv).",
                )
                render_scatter_driver(
                    grid_df,
                    x_col="min_daily_tmax",
                    y_col="max_daily_tmax",
                    x_title="Min Daily Tmax (°C)",
                    y_title="Max Daily Tmax (°C)",
                    height=310,
                )
            else:
                render_empty_state("Cell temperature audit unavailable", "Verify docs/audit/cells_final_tmax_audit.csv.")

    # Row 3: Per-cell Open-Meteo Weather & KBDI OR Correlation Heatmap
    c5, c6 = st.columns(2, gap="large")
    with c5:
        with st.container(border=True):
            target_cell = selected_cell or (str(grid_df.iloc[0]["cell_id"]) if not grid_df.empty else "r30c24")
            weather_info = load_cell_weather_series(target_cell)
            render_section_header(
                f"Cell Meteorological Timeseries ({target_cell})",
                f"Daily max temperature (°C) and precipitation (mm); source: {weather_info['source']}.",
            )
            if not weather_info["df"].empty:
                wdf = weather_info["df"].tail(365)
                render_timeseries_chart(
                    wdf,
                    x_col="date",
                    y_col="temperature_2m_max",
                    x_title="Date (UTC)",
                    y_title="Max Temp (°C)",
                    line_color=PALETTE.risk_high,
                    height=290,
                    hover_fmt=".1f",
                )
            else:
                render_empty_state(
                    f"Weather cache absent for {target_cell}",
                    "Per-cell Open-Meteo parquet files (data/raw/weather/cells/*.parquet) are git-ignored. Model v1 uses Open-Meteo tmax & precip only (no RH/wind).",
                    "python scripts/run_weather_fetch.py",
                )

    with c6:
        with st.container(border=True):
            if not grid_df.empty and {"lat_c", "lon_c", "max_daily_tmax", "min_daily_tmax"}.issubset(grid_df.columns):
                render_section_header(
                    "Spatial & Thermal Feature Correlation",
                    f"Pearson correlation across {len(grid_df):,} grid cells (units normalized; source: grid + tmax audit).",
                )
                corr_cols = [c for c in ["lat_c", "lon_c", "max_daily_tmax", "min_daily_tmax"] if c in grid_df.columns]
                corr_df = grid_df[corr_cols].corr()
                render_correlation_heatmap(corr_df, height=290)
            else:
                render_empty_state("Insufficient numeric features", "Grid audit data unavailable.")

    # Row 4: Ranked Cell Table + CSV Download
    with st.container(border=True):
        render_section_header(
            "Ranked Grid Cells Explorer & Export",
            f"Filtered cells ({region}) with geographic centroids and measured thermal extremes.",
        )
        if not grid_df.empty:
            cols = [c for c in ["cell_id", "state", "lat_c", "lon_c", "max_daily_tmax", "min_daily_tmax"] if c in grid_df.columns]
            table_df = grid_df[cols].sort_values(cols[-1], ascending=False)
            st.dataframe(table_df, width="stretch", hide_index=True, height=280)
            st.download_button(
                "Download Filtered Cells CSV",
                data=table_df.to_csv(index=False).encode("utf-8"),
                file_name=f"ember_cells_{date_str}.csv",
                mime="text/csv",
                key="analytics_download_csv",
            )
        else:
            render_empty_state("No grid cells to export", "Ensure grid audit metadata exists.")


if __name__ == "__main__":
    render()
