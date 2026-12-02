"""Overview view — Apple-inspired situational briefing and centerpiece geospatial stage."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from src.dashboard.components.charts import (
    render_risk_band_distribution,
    render_tier_share_bars,
    render_timeseries_chart,
)
from src.dashboard.components.empty_state import render_empty_state
from src.dashboard.components.error_state import render_error_state
from src.dashboard.components.kpi_card import render_telemetry_strip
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
from src.dashboard.theme import PALETTE, RISK_BAND_ORDER, THRESHOLDS


def _extract_test_metric(test_df: pd.DataFrame, model_name: str, metric: str) -> float | None:
    """Safely look up a pooled primary-set test metric from committed audit CSV."""
    if test_df.empty:
        return None
    sub = test_df[
        (test_df["period"] == "pooled")
        & (test_df["label"] == "new_fire_next_48h")
        & (test_df["set_name"] == "primary")
        & (test_df["model"] == model_name)
        & (test_df["metric"] == metric)
    ]
    return float(sub.iloc[0]["value"]) if not sub.empty else None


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
        render_error_state("Unable to load Overview data", str(exc))
        return

    pred_df: pd.DataFrame = forecast["predictions"]
    grid_df: pd.DataFrame = forecast["grid"]
    data_avail: bool = forecast["data_available"]
    test_df: pd.DataFrame = model_art.get("test_results", pd.DataFrame())
    test_lock: dict = model_art.get("test_lock", {})

    render_page_header(
        title="Overview",
        description="National wildfire hazard posture across the 0.5-degree India monitoring mesh.",
        as_of_date=date_str,
        data_source="Model v1 Parquet" if data_avail else "Audit Artifacts (Parquets Absent)",
        horizon=horizon,
    )

    if not data_avail:
        render_simulated_weather_banner(
            "Processed per-day forecast parquet absent locally; showing committed 0.5° India grid, Open-Meteo Tmax audit, and locked Model v1 telemetry"
        )

    if forecast.get("n_excluded", 0) > 0:
        st.caption(f"Validation notice: {forecast['n_excluded']} invalid forecast records excluded.")

    # Dynamically extract real locked test metrics (never hardcoded)
    pr_auc_v1 = _extract_test_metric(test_df, "model_v1", "pr_auc")
    pr_auc_clim = _extract_test_metric(test_df, "climatology", "pr_auc")
    base_rate = _extract_test_metric(test_df, "model_v1", "base_rate")
    rec10 = _extract_test_metric(test_df, "model_v1", "recall_top10")
    lock_date = str(test_lock.get("execution_timestamp_utc", ""))[:10] or "Not available"

    # Integrated 4-Metric Telemetry Strip (zero individual boxes)
    if data_avail and not pred_df.empty:
        high_ext = pred_df[pred_df["risk_band"].isin(["High", "Extreme"])]
        mean_risk = float(pred_df["score"].mean())
        top_row = pred_df.sort_values("score", ascending=False).iloc[0]
        strip_metrics = [
            {
                "label": "High / Extreme Cells",
                "value": f"{len(high_ext):,}",
                "caption": f"Of {len(pred_df):,} primary cells · {horizon}",
                "value_color": PALETTE.risk_extreme if len(high_ext) > 0 else PALETTE.text_primary,
            },
            {
                "label": "Mean Ignition Risk",
                "value": f"{mean_risk:.2%}",
                "caption": f"Calibrated probability · {horizon}",
                "value_color": PALETTE.risk_high,
            },
            {
                "label": "Highest-Risk Cell",
                "value": str(top_row["cell_id"]),
                "caption": f"{float(top_row['lat_c']):.2f}°N, {float(top_row['lon_c']):.2f}°E · {float(top_row['score']):.1%}",
                "value_color": PALETTE.accent,
            },
            {
                "label": "Model PR-AUC (Test)",
                "value": f"{pr_auc_v1:.4f}" if pr_auc_v1 is not None else "Not available",
                "caption": f"Recall@10% {rec10:.1%}" if rec10 is not None else f"Freshness {forecast['freshness_date']}",
                "value_color": PALETTE.text_primary,
            },
        ]
    else:
        hot_cell_str = "Not available"
        hot_cap = "Grid temperature audit unavailable"
        if not grid_df.empty and "max_daily_tmax" in grid_df.columns:
            hot = grid_df.sort_values("max_daily_tmax", ascending=False).iloc[0]
            hot_cell_str = f"{float(hot['max_daily_tmax']):.1f} °C"
            hot_cap = f"{hot['cell_id']} ({hot['lat_c']:.2f}°N, {hot['lon_c']:.2f}°E)"

        lift_str = f"{pr_auc_v1 / base_rate:.2f}× base" if (pr_auc_v1 and base_rate) else "Locked test"
        strip_metrics = [
            {
                "label": "Monitored Grid Cells",
                "value": f"{len(grid_df):,}" if not grid_df.empty else "Not available",
                "caption": f"0.5° India mesh ({region})",
                "value_color": PALETTE.text_primary,
            },
            {
                "label": "High / Extreme Risk Cells",
                "value": "Not available",
                "caption": "Run dev_predictions.py for daily scores",
                "value_color": PALETTE.text_secondary,
            },
            {
                "label": "Peak Audit Tmax",
                "value": hot_cell_str,
                "caption": hot_cap,
                "value_color": PALETTE.accent,
            },
            {
                "label": "Locked Test PR-AUC",
                "value": f"{pr_auc_v1:.4f}" if pr_auc_v1 is not None else "Not available",
                "caption": f"{lift_str} · Verified {lock_date}",
                "value_color": PALETTE.risk_low if pr_auc_v1 else PALETTE.text_secondary,
            },
        ]

    render_telemetry_strip(strip_metrics)

    # Centerpiece Map Stage (~65%) + Editorial Summary & Watchlist Rail (~35%)
    hero_map, hero_rail = st.columns([1.85, 1.0], gap="large")

    with hero_map:
        if data_avail and not pred_df.empty:
            render_section_header(
                "National Ignition Hazard Map",
                f"Estimated {horizon} ignition probability across {len(pred_df):,} primary India cells ({date_str}).",
            )
            render_risk_map(
                pred_df,
                geojson=geojson,
                value_col="score",
                hover_mode="risk",
                height=580,
                interactive=False,
                key="overview_compact_map",
            )
            counts = pred_df["risk_band"].value_counts().to_dict()
            render_risk_band_legend({b: int(counts.get(b, 0)) for b in RISK_BAND_ORDER})
        elif not grid_df.empty and "max_daily_tmax" in grid_df.columns:
            render_section_header(
                "India 0.5° Monitoring Mesh — Audit Peak Tmax",
                f"Peak daily 2m temperature (°C) across {len(grid_df):,} validated India cells (docs/audit/cells_final_tmax_audit.csv).",
            )
            render_risk_map(
                grid_df,
                geojson=geojson,
                value_col="max_daily_tmax",
                hover_mode="audit_tmax",
                height=580,
                interactive=False,
                key="overview_audit_map",
            )
            st.caption("Basemap: CartoDB DarkMatter (OpenStreetMap / CARTO) · Color encodes 2014–2025 Open-Meteo archive peak Tmax (°C).")
        else:
            render_empty_state(
                "Spatial grid unavailable",
                "Neither grid_cells_0.5deg.parquet nor docs/audit/cells_final_tmax_audit.csv was found.",
            )

    with hero_rail:
        # Build non-fabricated situational brief from observed artifacts
        pr_v1_str = f"{pr_auc_v1:.4f}" if pr_auc_v1 is not None else "Not available"
        pr_clim_str = f"{pr_auc_clim:.4f}" if pr_auc_clim is not None else "Not available"
        top_driver = (
            str(shap_art["groups"].iloc[0]["driver"])
            if not shap_art["groups"].empty
            else "Not available"
        )

        if data_avail and not pred_df.empty:
            n_high_ext = int(pred_df["risk_band"].isin(["High", "Extreme"]).sum())
            p97_cut = float(model_art.get("frozen_tiers", {}).get("thresholds", {}).get("p97", THRESHOLDS["p97"]))
            brief_text = (
                f"Across {len(pred_df):,} primary grid cells for {date_str} ({horizon}), "
                f"{n_high_ext:,} cells exceed the High threshold (>= {p97_cut:.3f}), "
                f"with mean predicted ignition risk of {float(pred_df['score'].mean()):.2%}. "
                f"Top global SHAP driver family: {top_driver}."
            )
        else:
            brief_text = (
                f"Monitoring {len(grid_df):,} validated 0.5° Indian cells ({region}). "
                f"Model v1 achieves {pr_v1_str} pooled 2024–2025 test PR-AUC (vs {pr_clim_str} climatology baseline). "
                f"Daily forecast probabilities are not cached locally; open Geospatial Intelligence to score any cell live via FastAPI."
            )

        rows_html: list[str] = []
        if data_avail and not pred_df.empty:
            rail_title = "Highest-Risk Locations"
            rail_sub = "Calibrated top cells with frozen tier badges."
            top_n = pred_df.sort_values("score", ascending=False).head(8)
            for row in top_n.itertuples(index=False):
                chip = risk_chip_html(row.risk_band, float(row.score))
                rows_html.append(
                    f'<div class="ember-watchlist-row">'
                    f'<div><div class="ember-mono" style="font-weight:600;color:{PALETTE.text_primary};">{html.escape(str(row.cell_id))}</div>'
                    f'<div class="ember-caption">{html.escape(str(getattr(row, "state", "India")))} · {row.lat_c:.2f}°N, {row.lon_c:.2f}°E</div></div>'
                    f"<div>{chip}</div></div>"
                )
        elif not grid_df.empty and "max_daily_tmax" in grid_df.columns:
            rail_title = "Thermal Extremes Watchlist"
            rail_sub = "Highest audit Tmax cells (forecast parquet absent)."
            top_hot = grid_df.sort_values("max_daily_tmax", ascending=False).head(8)
            for row in top_hot.itertuples(index=False):
                rows_html.append(
                    f'<div class="ember-watchlist-row">'
                    f'<div><div class="ember-mono" style="font-weight:600;color:{PALETTE.text_primary};">{html.escape(str(row.cell_id))}</div>'
                    f'<div class="ember-caption">{html.escape(str(getattr(row, "state", "India")))} · {row.lat_c:.2f}°N, {row.lon_c:.2f}°E</div></div>'
                    f'<div class="ember-mono" style="font-weight:600;color:{PALETTE.accent};">{float(row.max_daily_tmax):.1f} °C</div></div>'
                )
        else:
            rail_title = "Watchlist Unavailable"
            rail_sub = "No grid metadata available."

        remediation_html = (
            ""
            if data_avail
            else f'<div class="ember-caption ember-mono" style="margin-top:14px;padding:8px 10px;background:{PALETTE.surface_elevated};border-radius:8px;font-size:0.74rem;color:{PALETTE.text_secondary};">python -m src.models.dev_predictions</div>'
        )

        st.markdown(
            f'<div class="ember-panel">'
            f'<div class="ember-eyebrow" style="margin-bottom:6px;">Situational Brief</div>'
            f'<div class="ember-summary-lead">{html.escape(brief_text)}</div>'
            f'<div class="ember-headline" style="margin-bottom:2px;">{html.escape(rail_title)}</div>'
            f'<div class="ember-caption" style="margin-bottom:10px;">{html.escape(rail_sub)}</div>'
            f'{"".join(rows_html)}'
            f"{remediation_html}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # Bottom Hairline Band: Risk Distribution + NASA FIRMS Activity
    st.markdown('<div class="ember-hairline-top"></div>', unsafe_allow_html=True)
    sec_left, sec_right = st.columns([1.05, 1.45], gap="large")

    with sec_left:
        if data_avail and not pred_df.empty:
            render_section_header(
                "Risk Band Distribution",
                f"Cell counts across frozen Model v1 thresholds ({date_str}).",
            )
            render_risk_band_distribution(pred_df, height=260)
        else:
            shares = model_art.get("frozen_tiers", {}).get("observed_2023_val_shares", {})
            if shares:
                render_section_header(
                    "Frozen Validation Tier Share",
                    "Observed 2023 primary-set proportions (configs/tiers_v1_frozen.yaml).",
                )
                render_tier_share_bars(shares, height=260)
            else:
                render_empty_state("Tier shares unavailable", "configs/tiers_v1_frozen.yaml not found.")

    with sec_right:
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
                height=260,
                hover_fmt=",.0f",
            )
        elif not firms["yearly"].empty:
            render_section_header(
                "Environmental & NASA FIRMS Fire Activity (2015–2025)",
                "Annual MODIS vegetation detections (confidence >= 30, type == 0) from docs/audit/firms_yearly_summary.csv.",
            )
            render_timeseries_chart(
                firms["yearly"],
                x_col="year",
                y_col="kept_rows",
                x_title="Year",
                y_title="Kept Detections (count)",
                line_color=PALETTE.accent,
                height=260,
                hover_fmt=",.0f",
            )
        else:
            render_empty_state("FIRMS summary unavailable", "No FIRMS audit or processed parquet found.")


if __name__ == "__main__":
    render()
