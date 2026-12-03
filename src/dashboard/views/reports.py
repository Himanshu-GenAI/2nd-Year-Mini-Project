"""Intelligence Reports view — editorial briefing document studio & floating evidence rail."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import streamlit as st

from src.dashboard.components.empty_state import render_empty_state
from src.dashboard.components.error_state import render_error_state
from src.dashboard.components.report_card import render_report_card
from src.dashboard.components.section_header import render_page_header, render_section_header
from src.dashboard.data_access import load_forecast_for_date, load_global_shap_artifacts
from src.dashboard.state import append_report_history, init_state
from src.reports.llm_report import generate_fire_risk_report


def _assemble_real_evidence(
    date_str: str,
    region: str,
    horizon: str,
    audience: str,
    forecast: dict[str, Any],
    shap_art: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Assemble strict non-synthetic evidence dictionary from real loaded artifacts."""
    pred_df: pd.DataFrame = forecast["predictions"]
    grid_df: pd.DataFrame = forecast["grid"]
    used_real_predictions = forecast["data_available"] and not pred_df.empty

    if used_real_predictions:
        high_cnt = int((pred_df["risk_band"] == "High").sum())
        ext_cnt = int((pred_df["risk_band"] == "Extreme").sum())
        mod_cnt = int((pred_df["risk_band"] == "Moderate").sum())
        summary = {
            "total_cells": len(pred_df),
            "high_risk_count": high_cnt,
            "extreme_risk_count": ext_cnt,
            "moderate_risk_count": mod_cnt,
            "max_probability": float(pred_df["score"].max()),
            "horizon": horizon,
            "region": region,
            "audience": audience,
        }
        top_df = pred_df.sort_values("score", ascending=False).head(5)
        top_cells = [
            {
                "grid_id": str(r.cell_id),
                "latitude": float(r.lat_c),
                "longitude": float(r.lon_c),
                "fire_probability": float(r.score),
                "risk_level": str(r.risk_band),
            }
            for r in top_df.itertuples(index=False)
        ]
    else:
        summary = {
            "total_cells": len(grid_df),
            "high_risk_count": 0,
            "extreme_risk_count": 0,
            "moderate_risk_count": 0,
            "max_probability": 0.0,
            "horizon": horizon,
            "region": region,
            "audience": audience,
            "note": "Processed per-day forecast parquet absent locally; cells ranked by historical audit max_daily_tmax only.",
        }
        top_cells = []

    groups_df: pd.DataFrame = shap_art.get("groups", pd.DataFrame())
    shap_drivers = []
    if not groups_df.empty:
        for r in groups_df.head(4).itertuples(index=False):
            shap_drivers.append({"feature": str(r.driver), "impact": float(r.mean_abs_shap)})

    return summary, top_cells, shap_drivers, used_real_predictions


def render() -> None:
    """Render the Intelligence Reports generation and review studio."""
    init_state()
    date_str = str(st.session_state["selected_date"])
    horizon = str(st.session_state["selected_horizon"])
    region = str(st.session_state["region_filter"])

    forecast = load_forecast_for_date(date_str, horizon, region_filter=region)
    shap_art = load_global_shap_artifacts()

    render_page_header(
        title="Intelligence Reports",
        description="Executive operational briefings compiled from verified forecasts and TreeSHAP driver attributions.",
        as_of_date=date_str,
        data_source="src/reports/llm_report.py (Deterministic Template)",
        horizon=horizon,
    )

    with st.container(border=True, key="reports_toolbar_glass"):
        c1, c2, c3, c4 = st.columns([1.4, 1.0, 1.0, 1.0], gap="medium")
        with c1:
            audience = st.selectbox(
                "Target Audience",
                options=["Incident Commanders", "State Forestry Managers", "District Emergency Operations"],
                key="reports_audience",
            )
        with c2:
            scope_label = st.text_input(
                "Geographic Scope",
                value=region,
                disabled=True,
                key="reports_scope_display",
            )
        with c3:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            generate_clicked = st.button(
                "Generate briefing",
                type="primary",
                width="stretch",
                key="reports_generate_btn",
            )

        if generate_clicked:
            summary, top_cells, shap_drivers, used_real_preds = _assemble_real_evidence(
                date_str=date_str,
                region=scope_label,
                horizon=horizon,
                audience=audience,
                forecast=forecast,
                shap_art=shap_art,
            )
            try:
                with st.spinner(f"Generating briefing for {date_str}..."):
                    report_md = generate_fire_risk_report(
                        date_str=date_str,
                        predictions_summary=summary,
                        top_high_risk_cells=top_cells,
                        dominant_shap_drivers=shap_drivers,
                        save_to_file=True,
                    )
                entry = {
                    "title": f"Briefing · {date_str} ({scope_label})",
                    "date": date_str,
                    "horizon": horizon,
                    "audience": audience,
                    "provider": "Deterministic Template (src/reports/llm_report.py)",
                    "is_fallback": True,
                    "timestamp": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "markdown": report_md,
                    "evidence": {
                        "predictions_summary": summary,
                        "top_high_risk_cells": top_cells,
                        "dominant_shap_drivers": shap_drivers,
                        "used_real_forecast_parquet": used_real_preds,
                    },
                }
                append_report_history(entry)
            except Exception as exc:
                render_error_state("Failed to generate intelligence briefing", str(exc))

        history = list(st.session_state.get("report_history", []))
        with c4:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            if history:
                st.download_button(
                    "Download Markdown",
                    data=history[0]["markdown"].encode("utf-8"),
                    file_name=f"ember_briefing_{history[0]['date']}.md",
                    mime="text/markdown",
                    width="stretch",
                    key="reports_download_md",
                )

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    if not history:
        render_empty_state(
            "No briefings generated in this session",
            "Click 'Generate briefing' above to compile an evidence-backed situational report from real computed metrics and SHAP drivers.",
        )
        return

    doc_col, rail_col = st.columns([2.2, 1.0], gap="large")

    with rail_col:
        with st.container(border=True, key="reports_archive_glass"):
            render_section_header(
                "Briefing Archive & Provenance",
                "Note: src/reports/llm_report.py uses a deterministic template (no external LLM API configured).",
            )
            if len(history) > 1:
                idx = st.selectbox(
                    "Session Report History",
                    options=list(range(len(history))),
                    format_func=lambda i: f"{history[i]['title']} — {history[i]['timestamp']}",
                    key="reports_history_idx",
                )
            else:
                idx = 0
            active = history[idx]
            with st.expander("Verified evidence passed to generator", expanded=True):
                st.code(json.dumps(active["evidence"], indent=2), language="json")

    with doc_col:
        active = history[idx]
        render_report_card(
            title=active["title"],
            provider_label=active["provider"],
            timestamp_str=active["timestamp"],
            markdown_body=active["markdown"],
            is_fallback=active["is_fallback"],
        )


if __name__ == "__main__":
    render()
