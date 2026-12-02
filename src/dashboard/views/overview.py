"""Overview page — 10-second situational briefing."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard.components.charts import (
    render_risk_band_distribution,
    render_timeseries_chart,
)
from src.dashboard.components.empty_state import render_empty_state
from src.dashboard.components.error_state import render_error_state
from src.dashboard.components.kpi_card import render_kpi_card
from src.dashboard.components.map_view import render_risk_band_legend, render_risk_map
from src.dashboard.components.risk_chip import risk_chip_html
from src.dashboard.components.section_header import render_page_header, render_section_header
from src.dashboard.components.status_badge import render_simulated_weather_banner
from src.dashboard.data_access import (
    build_grid_geojson,
    load_firms_timeseries,
    load_forecast_for_date,
    load_global_shap_artifacts,
    load_model_intelligence_artifacts,
)
from src.dashboard.state import init_state
from src.dashboard.theme import PALETTE, RISK_BAND_ORDER


def render() -> None:
    """Render the Overview situational briefing page."""
    init_state()
    date_str = str(st.session_state["selected_date"])
    horizon = str(st.session_state["selected_horizon"])
    region = str(st.session_state["region_filter"])

    try:
        forecast = load_forecast_for_date(date_str, horizon, region_filter=region)
        firms = load_firms_timeseries(date_str)
        shap_art = load_global_shap_artifacts()
        model_art = load_model_intelligence_artifacts()
        geojson = build_grid_geojson()
    except Exception as exc:
        render_error_state(
            "Unable to load Overview data",
            str(exc),
        )
        return

    pred_df: pd.DataFrame = forecast["predictions"]
    grid_df: pd.DataFrame = forecast["grid"]
    data_avail: bool = forecast["data_available"]

    render_page_header(
        title="Overview",
        description="National wildfire hazard posture across the 0.5-degree India monitoring mesh.",
        as_of_date=date_str,
        data_source="Model v1 Parquet" if data_avail else "Audit Artifacts (Parquets Absent)",
        horizon=horizon,
    )

    if not data_avail:
        render_simulated_weather_banner(
            "Processed per-day forecast parquet is not present on disk; showing real committed audit telemetry"
        )

    if forecast.get("n_excluded", 0) > 0:
        st.caption(f"Validation notice: {forecast['n_excluded']} invalid forecast records excluded.")

    # KPI Strip (4 cards)
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    if data_avail and not pred_df.empty:
        high_ext = pred_df[pred_df["risk_band"].isin(["High", "Extreme"])]
        mean_risk = float(pred_df["score"].mean())
        top_row = pred_df.sort_values("score", ascending=False).iloc[0]
        top_cell_val = str(top_row["cell_id"])
        top_cell_cap = (
            f"{float(top_row['lat_c']):.2f}°N, {float(top_row['lon_c']):.2f}°E · "
            f"{float(top_row['score']):.1%} ({horizon})"
        )
        with k1:
            render_kpi_card(
                "High / Extreme Risk Cells",
                f"{len(high_ext):,}",
                f"Out of {len(pred_df):,} primary cells · {horizon}",
                value_color=PALETTE.risk_extreme if len(high_ext) > 0 else PALETTE.text_primary,
            )
        with k2:
            render_kpi_card(
                "Mean Predicted Risk",
                f"{mean_risk:.2%}",
                f"Estimated ignition prob · {horizon}",
                value_color=PALETTE.risk_high,
            )
        with k3:
            render_kpi_card(
                "Highest-Risk Cell",
                top_cell_val,
                top_cell_cap,
                value_color=PALETTE.accent,
            )
        with k4:
            render_kpi_card(
                "Data Freshness Date",
                str(forecast["freshness_date"]),
                f"Source: {forecast['grid_source']} · {horizon}",
            )
    else:
        with k1:
            render_kpi_card(
                "High / Extreme Risk Cells",
                "Not available",
                f"Forecast parquet absent · {horizon}",
                value_color=PALETTE.text_secondary,
            )
        with k2:
            render_kpi_card(
                "Mean Predicted Risk",
                "Not available",
                f"Run dev_predictions.py · {horizon}",
                value_color=PALETTE.text_secondary,
            )
        with k3:
            if not grid_df.empty and "max_daily_tmax" in grid_df.columns:
                hot = grid_df.sort_values("max_daily_tmax", ascending=False).iloc[0]
                render_kpi_card(
                    "Monitored Grid Cells",
                    f"{len(grid_df):,}",
                    f"Peak audit Tmax: {hot['cell_id']} ({hot['lat_c']:.2f}°N, {hot['lon_c']:.2f}°E) · {horizon}",
                    value_color=PALETTE.text_primary,
                )
            else:
                render_kpi_card("Highest-Risk Cell", "Not available", f"No grid loaded · {horizon}")
        with k4:
            render_kpi_card(
                "Data Freshness Date",
                "Not available",
                f"Audit lock: 2025-12-31 · {horizon}",
                value_color=PALETTE.text_secondary,
            )

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    # Hero: Compact Map + Top Risk Cells
    hero_left, hero_right = st.columns([1.35, 1.0], gap="large")
    with hero_left:
        with st.container(border=True):
            if data_avail and not pred_df.empty:
                render_section_header(
                    "Regional Risk Overview",
                    f"Estimated {horizon} ignition risk across {len(pred_df):,} primary cells ({date_str}).",
                )
                render_risk_map(
                    pred_df,
                    geojson=geojson,
                    value_col="score",
                    hover_mode="risk",
                    height=370,
                    interactive=False,
                    key="overview_compact_map",
                )
                counts = pred_df["risk_band"].value_counts().to_dict()
                render_risk_band_legend({b: int(counts.get(b, 0)) for b in RISK_BAND_ORDER})
            elif not grid_df.empty and "max_daily_tmax" in grid_df.columns:
                render_section_header(
                    "Monitored Grid Mesh (Audit Max Tmax °C)",
                    f"Showing {len(grid_df):,} validated India 0.5° cells from docs/audit/cells_final_tmax_audit.csv (per-day forecast parquet absent).",
                )
                render_risk_map(
                    grid_df,
                    geojson=geojson,
                    value_col="max_daily_tmax",
                    hover_mode="audit_tmax",
                    height=370,
                    interactive=False,
                    key="overview_audit_map",
                )
            else:
                render_empty_state(
                    "Spatial grid unavailable",
                    "Neither grid_cells_0.5deg.parquet nor docs/audit/cells_final_tmax_audit.csv was found.",
                )

    with hero_right:
        with st.container(border=True):
            if data_avail and not pred_df.empty:
                render_section_header(
                    "Top Risk Cells",
                    "Highest estimated ignition probabilities with frozen tier chips.",
                )
                top_driver = (
                    str(shap_art["groups"].iloc[0]["driver"])
                    if not shap_art["groups"].empty
                    else "Not available"
                )
                top_n = pred_df.sort_values("score", ascending=False).head(8)
                for row in top_n.itertuples(index=False):
                    chip = risk_chip_html(row.risk_band, float(row.score))
                    st.markdown(
                        f"""
                        <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-bottom:1px solid {PALETTE.border};gap:8px;">
                          <div>
                            <span class="ember-mono" style="font-weight:600;color:{PALETTE.text_primary};">{row.cell_id}</span>
                            <span class="ember-caption"> · {getattr(row, 'state', 'India')} ({row.lat_c:.2f}°N, {row.lon_c:.2f}°E)</span><br/>
                            <span class="ember-caption">Global top driver: {top_driver}</span>
                          </div>
                          <div>{chip}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                render_section_header(
                    "Top Risk Cells",
                    "Per-day cell predictions require local Model v1 artifacts.",
                )
                render_empty_state(
                    "Daily forecast scores not on disk",
                    "Binary parquet predictions are git-ignored in fresh clones. Generate local validation predictions or start FastAPI for live single-cell scoring.",
                    "python -m src.models.dev_predictions",
                )

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    # Secondary Row: Risk Distribution + FIRMS Trend
    sec_left, sec_right = st.columns(2, gap="large")
    with sec_left:
        with st.container(border=True):
            if data_avail and not pred_df.empty:
                render_section_header(
                    "Risk Band Distribution",
                    f"Cell counts across frozen Model v1 thresholds ({date_str}).",
                )
                render_risk_band_distribution(pred_df, height=250)
            else:
                tiers_cfg = model_art.get("frozen_tiers", {})
                shares = tiers_cfg.get("observed_2023_val_shares", {})
                if shares:
                    render_section_header(
                        "2023 Validation Tier Distribution (Frozen Baseline)",
                        "Observed primary-set share across 373,605 cell-days (configs/tiers_v1_frozen.yaml).",
                    )
                    share_df = pd.DataFrame(
                        [
                            {
                                "risk_band": "Extreme" if k == "Critical" else k,
                                "count": round(float(v) * 373605),
                            }
                            for k, v in shares.items()
                        ]
                    )
                    expanded_rows = []
                    for r in share_df.itertuples(index=False):
                        expanded_rows.append({"band": r.risk_band, "pct": r.count / 373605.0 * 100.0})
                    st.dataframe(
                        pd.DataFrame(expanded_rows).rename(columns={"band": "Risk Band", "pct": "2023 Val Share (%)"}),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    render_empty_state("Tier shares unavailable", "configs/tiers_v1_frozen.yaml not found.")

    with sec_right:
        with st.container(border=True):
            if firms["has_processed_firms"]:
                render_section_header(
                    "Observed FIRMS Detections Trend",
                    "Daily active-fire detections from data/processed/fire_cell_day.parquet.",
                )
                render_timeseries_chart(
                    firms["daily"].tail(90),
                    x_col="date",
                    y_col="detections",
                    x_title="Date (UTC)",
                    y_title="Detections (count)",
                    line_color=PALETTE.accent,
                    height=250,
                    hover_fmt=",.0f",
                )
            elif not firms["yearly"].empty:
                render_section_header(
                    "NASA FIRMS Annual Fire Detections (2015–2025)",
                    "Filtered vegetation detections (confidence >= 30, type == 0) from docs/audit/firms_yearly_summary.csv.",
                )
                render_timeseries_chart(
                    firms["yearly"],
                    x_col="year",
                    y_col="kept_rows",
                    x_title="Year",
                    y_title="Kept Detections (count)",
                    line_color=PALETTE.accent,
                    height=250,
                    hover_fmt=",.0f",
                )
            else:
                render_empty_state("FIRMS summary unavailable", "No FIRMS audit or processed parquet found.")

    # Deterministic Situation Summary
    test_df = model_art.get("test_results", pd.DataFrame())
    test_pr = "Not available"
    if not test_df.empty:
        row = test_df[
            (test_df["period"] == "pooled")
            & (test_df["label"] == "new_fire_next_48h")
            & (test_df["model"] == "model_v1")
            & (test_df["metric"] == "pr_auc")
        ]
        if not row.empty:
            test_pr = f"{float(row.iloc[0]['value']):.4f}"

    if data_avail and not pred_df.empty:
        n_high_ext = int(pred_df["risk_band"].isin(["High", "Extreme"]).sum())
        summary_text = (
            f"Situation summary: Across {len(pred_df):,} primary cells on {date_str} ({horizon}), "
            f"{n_high_ext:,} cells exceed the High threshold (>= {model_art.get('frozen_tiers', {}).get('thresholds', {}).get('p97', 0.274):.3f}), "
            f"with mean estimated probability {float(pred_df['score'].mean()):.2%} and pooled 2024–2025 Model v1 test PR-AUC {test_pr}."
        )
    else:
        summary_text = (
            f"Situation summary: Monitoring {len(grid_df):,} validated 0.5-degree Indian cells ({region}). "
            f"Model v1 pooled 2024–2025 test PR-AUC is {test_pr} (vs 0.2386 climatology baseline). "
            f"Per-day forecast probabilities are not loaded locally; use Geospatial Intelligence with the FastAPI service for live cell scoring."
        )

    st.markdown(
        f'<div class="ember-card ember-body" style="margin-top:20px;color:{PALETTE.text_secondary};">{summary_text}</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    render()
