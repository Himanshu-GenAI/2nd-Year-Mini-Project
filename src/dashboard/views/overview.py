"""Overview view: Light/Dark Liquid Glass operational briefing & India map stage."""

from __future__ import annotations

import html
from datetime import date

import pandas as pd
import streamlit as st

from src.dashboard.components.charts import (
    render_risk_band_distribution,
    render_scatter_driver,
    render_tier_share_bars,
    render_timeseries_chart,
)
from src.dashboard.components.empty_state import render_empty_state
from src.dashboard.components.error_state import render_error_state
from src.dashboard.components.kpi_card import render_telemetry_strip
from src.dashboard.components.map_view import (
    render_risk_band_legend,
    render_risk_map,
    resolve_map_style,
)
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
from src.dashboard.state import get_appearance, init_state
from src.dashboard.theme import RISK_BAND_ORDER, THRESHOLDS, get_theme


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
    appearance = get_appearance()
    th = get_theme(appearance)
    pal = th["palette"]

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
        title="Wildfire Intelligence Overview",
        description=f"Regional context: {region} · 0.5° India monitoring mesh · Updated {forecast['freshness_date']}",
        as_of_date=date_str,
        data_source=forecast["data_source"] if data_avail else "Audit Artifacts (Parquets Absent)",
        horizon=horizon,
    )

    avail_dates: list[str] = list(forecast.get("available_dates") or [])
    if not data_avail:
        if avail_dates:
            render_simulated_weather_banner(
                f"Saved daily forecast covers {avail_dates[0]} to {avail_dates[-1]}; showing 0.5° India audit baseline for {date_str} (score any historical date live on Geospatial Intelligence)"
            )
            latest_str = avail_dates[-1]
            if st.button(f"Jump to Latest Forecast ({latest_str})", key="overview_jump_latest_btn"):
                latest_dt = date.fromisoformat(latest_str)
                st.session_state["_pending_date_sync"] = latest_dt
                st.session_state["selected_date"] = latest_dt
                st.rerun()
        else:
            render_simulated_weather_banner(
                "Processed per-day forecast parquet absent locally; showing committed 0.5° India grid, Open-Meteo Tmax audit, and locked Model v1 telemetry"
            )

    if forecast.get("n_excluded", 0) > 0:
        st.caption(f"Validation notice: {forecast['n_excluded']} invalid forecast records excluded.")

    pr_auc_v1 = _extract_test_metric(test_df, "model_v1", "pr_auc")
    pr_auc_clim = _extract_test_metric(test_df, "climatology", "pr_auc")
    lock_date = str(test_lock.get("execution_timestamp_utc", ""))[:10] or "Not available"

    hot_cell_str = "Not available"
    hot_cap = "Grid temperature audit unavailable"
    if not grid_df.empty and "max_daily_tmax" in grid_df.columns:
        hot = grid_df.sort_values("max_daily_tmax", ascending=False).iloc[0]
        hot_cell_str = f"{float(hot['max_daily_tmax']):.1f} °C"
        hot_place = str(hot.get("place_name", hot["cell_id"]))
        hot_state = str(hot.get("state", "India"))
        hot_loc = hot_place if hot_place == hot_state else f"{hot_place}, {hot_state}"
        hot_cap = f"{hot_loc} ({hot['lat_c']:.2f}°N, {hot['lon_c']:.2f}°E)"

    if data_avail and not pred_df.empty:
        high_ext = pred_df[pred_df["risk_band"].isin(["High", "Extreme"])]
        mean_risk = float(pred_df["score"].mean())
        if "kbdi" in pred_df.columns and pred_df["kbdi"].notna().any():
            pk = pred_df.sort_values("kbdi", ascending=False).iloc[0]
            pk_place = str(pk.get("place_name", pk["cell_id"]))
            fourth_card = {
                "label": "Peak KBDI",
                "value": f"{float(pk['kbdi']):.0f}",
                "caption": f"{pk_place}, {pk.get('state', 'India')} ({pk['lat_c']:.2f}°N, {pk['lon_c']:.2f}°E)",
                "value_color": pal.accent_text,
            }
        else:
            fourth_card = {
                "label": "Peak Audit Tmax",
                "value": hot_cell_str,
                "caption": hot_cap,
                "value_color": pal.accent_text,
            }
        strip_metrics = [
            {
                "label": "Monitored Grid Cells",
                "value": f"{len(pred_df):,}",
                "caption": f"Active primary cells ({region})",
                "value_color": pal.text_primary,
            },
            {
                "label": "High / Extreme Risk Cells",
                "value": f"{len(high_ext):,}",
                "caption": f"Threshold >= P97 · {horizon}",
                "value_color": th["risk_band_meta"]["Extreme"]["text_color"] if len(high_ext) > 0 else pal.text_primary,
            },
            {
                "label": "Mean Predicted Risk",
                "value": f"{mean_risk:.2%}",
                "caption": f"Calibrated probability · {horizon}",
                "value_color": th["risk_band_meta"]["High"]["text_color"],
            },
            fourth_card,
        ]
    else:
        strip_metrics = [
            {
                "label": "Monitored Grid Cells",
                "value": f"{len(grid_df):,}" if not grid_df.empty else "Not available",
                "caption": f"0.5° India mesh ({region})",
                "value_color": pal.text_primary,
            },
            {
                "label": "High / Extreme Risk Cells",
                "value": "Not available",
                "caption": "Run dev_predictions.py for daily scores",
                "value_color": pal.text_secondary,
            },
            {
                "label": "Mean Predicted Risk",
                "value": "Not available",
                "caption": f"Test PR-AUC: {pr_auc_v1:.4f} ({lock_date})" if pr_auc_v1 else "Forecast parquet absent",
                "value_color": pal.text_secondary,
            },
            {
                "label": "Peak Audit Tmax",
                "value": hot_cell_str,
                "caption": hot_cap,
                "value_color": pal.accent_text,
            },
        ]

    render_telemetry_strip(strip_metrics)

    # Centerpiece Map (68%) + Elevated Liquid Glass Intelligence Inspector (32%)
    basemap_choice = str(st.session_state.get("basemap_choice", "Auto (Theme)"))
    style_code = resolve_map_style(basemap_choice, appearance)
    _style_labels = {
        "carto-positron": "CartoDB Positron",
        "carto-darkmatter": "CartoDB DarkMatter",
        "open-street-map": "OpenStreetMap",
        "white-bg": "No-Basemap Canvas",
    }
    basemap_label = _style_labels.get(style_code, basemap_choice)
    hero_map, hero_rail = st.columns([2.12, 1.0], gap="large")

    with hero_map:
        if data_avail and not pred_df.empty:
            render_section_header(
                "National Ignition Hazard Map",
                f"Estimated {horizon} ignition risk across {len(pred_df):,} primary India cells ({date_str}).",
            )
            render_risk_map(
                pred_df,
                geojson=geojson,
                value_col="score",
                hover_mode="risk",
                detections_df=firms["detections_day"] if not firms["detections_day"].empty else None,
                selected_cell_id=st.session_state.get("selected_cell_id"),
                basemap_choice=basemap_choice,
                height=590,
                interactive=False,
                key="overview_compact_map",
            )
            counts = pred_df["risk_band"].value_counts().to_dict()
            render_risk_band_legend(
                {b: int(counts.get(b, 0)) for b in RISK_BAND_ORDER},
                basemap_label=basemap_label,
            )
        elif not grid_df.empty and "max_daily_tmax" in grid_df.columns:
            render_section_header(
                "India 0.5° Monitoring Mesh: Audit Peak Tmax",
                f"Peak daily 2m temperature (°C) across {len(grid_df):,} validated India cells (audit Tmax, not forecast risk).",
            )
            render_risk_map(
                grid_df,
                geojson=geojson,
                value_col="max_daily_tmax",
                hover_mode="audit_tmax",
                selected_cell_id=st.session_state.get("selected_cell_id"),
                basemap_choice=basemap_choice,
                height=590,
                interactive=False,
                key="overview_audit_map",
            )
            st.markdown(
                f'<div class="ember-glass-legend">'
                f'<span class="ember-caption">Basemap: {html.escape(basemap_label)}</span>'
                f'<span class="ember-caption">·</span>'
                f'<span class="ember-caption">Layer: 2014–2025 Open-Meteo Archive Peak Tmax (°C)</span>'
                f'<span class="ember-caption">·</span>'
                f'<span class="ember-caption">Use 02. Geospatial Intelligence for live cell predictions</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            render_empty_state(
                "Spatial grid unavailable",
                "Neither grid_cells_0.5deg.parquet nor docs/audit/cells_final_tmax_audit.csv was found.",
            )

    with hero_rail:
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
                f"Across {len(pred_df):,} primary cells on {date_str} ({horizon}), "
                f"{n_high_ext:,} cells exceed High threshold (>= {p97_cut:.3f}), "
                f"with mean predicted ignition probability {float(pred_df['score'].mean()):.2%}."
            )
        else:
            brief_text = (
                f"Monitoring {len(grid_df):,} validated 0.5° India cells ({region}). "
                f"Locked 2024–2025 Model v1 PR-AUC is {pr_v1_str} vs {pr_clim_str} climatology baseline. "
                f"Daily probability parquets are absent locally; score any cell live on Geospatial Intelligence."
            )

        rows_html: list[str] = []
        if data_avail and not pred_df.empty:
            rail_title = "Highest-Risk Locations"
            rail_sub = "Calibrated top locations with frozen tier badges."
            top_n = pred_df.sort_values("score", ascending=False).head(7)
            for row in top_n.itertuples(index=False):
                chip = risk_chip_html(row.risk_band, float(row.score))
                pname = str(getattr(row, "place_name", row.cell_id))
                rows_html.append(
                    f'<div class="ember-watchlist-row">'
                    f'<div><div style="font-weight:600;color:{pal.text_primary};">{html.escape(pname)}</div>'
                    f'<div class="ember-caption">{html.escape(str(getattr(row, "state", "India")))} · {row.lat_c:.2f}°N, {row.lon_c:.2f}°E</div></div>'
                    f"<div>{chip}</div></div>"
                )
        elif not grid_df.empty and "max_daily_tmax" in grid_df.columns:
            rail_title = "Highest-Risk Thermal Hotspots"
            rail_sub = "Top audit max Tmax locations (forecast parquet absent)."
            top_hot = grid_df.sort_values("max_daily_tmax", ascending=False).head(7)
            for row in top_hot.itertuples(index=False):
                pname = str(getattr(row, "place_name", row.cell_id))
                rows_html.append(
                    f'<div class="ember-watchlist-row">'
                    f'<div><div style="font-weight:600;color:{pal.text_primary};">{html.escape(pname)}</div>'
                    f'<div class="ember-caption">{html.escape(str(getattr(row, "state", "India")))} · {row.lat_c:.2f}°N, {row.lon_c:.2f}°E</div></div>'
                    f'<div class="ember-mono" style="font-weight:600;color:{pal.accent_text};">{float(row.max_daily_tmax):.1f} °C</div></div>'
                )
        else:
            rail_title = "Highest-Risk Locations"
            rail_sub = "Grid metadata unavailable."

        if data_avail and not pred_df.empty and {"temp_max_c", "kbdi"}.issubset(pred_df.columns):
            env_summary = (
                f"Mean live Tmax: {pred_df['temp_max_c'].mean():.1f} °C · "
                f"Mean KBDI: {pred_df['kbdi'].mean():.0f} (Open-Meteo + FIRMS)"
            )
        elif not grid_df.empty and "max_daily_tmax" in grid_df.columns:
            env_summary = (
                f"Top global SHAP driver: {top_driver} · "
                f"Mean cell peak Tmax: {grid_df['max_daily_tmax'].mean():.1f} °C (Open-Meteo archive)"
            )
        else:
            env_summary = f"Top global SHAP driver: {top_driver}"

        prov_summary = (
            f"{forecast['data_source']} · Model v1 lock {lock_date} · "
            f"Freshness: {forecast['freshness_date']} · "
            f"Metrics: calibrated {horizon} probability, KBDI (0 to 800 duff moisture deficit), "
            f"frozen tiers P90/P97/P99.5"
        )

        st.markdown(
            f'<div class="ember-glass-panel ember-glass-elevated">'
            f'<div class="ember-eyebrow" style="margin-bottom:6px;">Situational Brief</div>'
            f'<div class="ember-summary-lead">{html.escape(brief_text)}</div>'
            f'<div class="ember-headline" style="margin-bottom:2px;">{html.escape(rail_title)}</div>'
            f'<div class="ember-caption" style="margin-bottom:10px;">{html.escape(rail_sub)}</div>'
            f'{"".join(rows_html)}'
            f'<div style="margin-top:14px;padding-top:12px;border-top:1px solid {th["hairline"]};">'
            f'<div class="ember-eyebrow" style="margin-bottom:4px;">Environmental Conditions</div>'
            f'<div class="ember-caption">{html.escape(env_summary)}</div>'
            f"</div>"
            f'<div style="margin-top:10px;padding-top:10px;border-top:1px solid {th["hairline"]};">'
            f'<div class="ember-eyebrow" style="margin-bottom:4px;">Data Provenance</div>'
            f'<div class="ember-caption ember-tabular">{html.escape(prov_summary)}</div>'
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # Bottom Band: Risk Distribution + Historical Fire Activity + Environmental Spread
    st.markdown('<div class="ember-hairline-top"></div>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns([1.0, 1.15, 1.05], gap="large")

    with b1:
        if data_avail and not pred_df.empty:
            render_section_header("Risk Distribution", f"Frozen Model v1 bands ({date_str}).")
            render_risk_band_distribution(pred_df, height=250)
        else:
            shares = model_art.get("frozen_tiers", {}).get("observed_2023_val_shares", {})
            if shares:
                render_section_header("Risk Distribution (2023 Val)", "Frozen primary-set tier proportions.")
                render_tier_share_bars(shares, height=250)
            else:
                render_empty_state("Tier shares unavailable", "configs/tiers_v1_frozen.yaml not found.")

    with b2:
        if firms["has_processed_firms"]:
            render_section_header("FIRMS Fire Activity", "Daily detections (fire_cell_day.parquet).")
            render_timeseries_chart(
                firms["daily"].tail(90),
                x_col="date",
                y_col="detections",
                x_title="Date (UTC)",
                y_title="Detections",
                line_color=pal.accent,
                height=250,
                hover_fmt=",.0f",
            )
        elif not firms["yearly"].empty:
            render_section_header("NASA FIRMS Activity (2015–2025)", "Kept vegetation detections (count/yr).")
            render_timeseries_chart(
                firms["yearly"],
                x_col="year",
                y_col="kept_rows",
                x_title="Year",
                y_title="Detections (count)",
                line_color=pal.accent,
                height=250,
                hover_fmt=",.0f",
            )
        else:
            render_empty_state("FIRMS summary unavailable", "No FIRMS audit file found.")

    with b3:
        if not grid_df.empty and {"max_daily_tmax", "min_daily_tmax"}.issubset(grid_df.columns):
            render_section_header("Environmental Thermal Envelope", "Max vs Min Tmax (°C) across cells.")
            render_scatter_driver(
                grid_df,
                x_col="min_daily_tmax",
                y_col="max_daily_tmax",
                x_title="Min Tmax (°C)",
                y_title="Max Tmax (°C)",
                height=250,
            )
        else:
            render_empty_state("Thermal envelope unavailable", "Grid audit data not found.")


if __name__ == "__main__":
    render()
