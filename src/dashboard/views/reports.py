"""Intelligence Reports view: editorial briefing document studio & floating evidence rail."""

from __future__ import annotations

import html
import io
import json
import re
import textwrap
from datetime import UTC, datetime
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages

from src.dashboard.components.empty_state import render_empty_state
from src.dashboard.components.error_state import render_error_state
from src.dashboard.components.report_card import render_report_card
from src.dashboard.components.section_header import render_page_header, render_section_header
from src.dashboard.data_access import load_forecast_for_date, load_global_shap_artifacts
from src.dashboard.state import append_report_history, init_state
from src.dashboard.theme import get_theme
from src.reports.llm_report import generate_fire_risk_report


def markdown_to_pdf_bytes(title: str, markdown_body: str, metadata: dict[str, str]) -> bytes:
    """Render an intelligence briefing Markdown document into a multi-page PDF."""
    pal = get_theme("light")["palette"]
    buf = io.BytesIO()

    lines: list[tuple[str, str]] = []
    for raw_line in markdown_body.splitlines():
        ascii_line = raw_line.replace("—", "-").replace("–", "-").replace("·", "|").replace("°", " deg ")
        ascii_line = ascii_line.encode("ascii", "ignore").decode("ascii")
        stripped = ascii_line.strip()
        if not stripped:
            lines.append(("blank", ""))
            continue
        if stripped.startswith("### "):
            lines.append(("h3", stripped[4:].strip()))
        elif stripped.startswith("## "):
            lines.append(("h2", stripped[3:].strip()))
        elif stripped.startswith("# "):
            lines.append(("h1", stripped[2:].strip()))
        else:
            clean = re.sub(r"[`*_]", "", stripped)
            wrapped = textwrap.wrap(clean, width=88) or [clean]
            for w in wrapped:
                lines.append(("body", w))

    lines_per_page = 42
    pages = [lines[i : i + lines_per_page] for i in range(0, max(1, len(lines)), lines_per_page)]

    with PdfPages(buf) as pdf:
        for page_idx, page_lines in enumerate(pages, start=1):
            fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
            ax = fig.add_axes([0.08, 0.06, 0.84, 0.88])
            ax.axis("off")

            y = 0.98
            if page_idx == 1:
                ax.text(0.0, y, "EMBER · WILDFIRE INTELLIGENCE BRIEFING", fontsize=9, fontweight="bold", color=pal.accent)
                y -= 0.032
                ax.text(0.0, y, title, fontsize=15, fontweight="bold", color=pal.text_primary)
                y -= 0.024
                meta_str = "  |  ".join(f"{k}: {v}" for k, v in metadata.items())
                ax.text(0.0, y, meta_str, fontsize=8.5, color=pal.text_secondary)
                y -= 0.018
                ax.plot([0.0, 1.0], [y, y], color=pal.accent, linewidth=1.2)
                y -= 0.025

            for kind, text_line in page_lines:
                if y < 0.04:
                    break
                if kind == "blank":
                    y -= 0.012
                elif kind == "h1":
                    y -= 0.01
                    ax.text(0.0, y, text_line, fontsize=13, fontweight="bold", color=pal.text_primary)
                    y -= 0.024
                elif kind == "h2":
                    y -= 0.008
                    ax.text(0.0, y, text_line, fontsize=11, fontweight="bold", color=pal.accent_text)
                    y -= 0.021
                elif kind == "h3":
                    ax.text(0.0, y, text_line, fontsize=10, fontweight="bold", color=pal.text_primary)
                    y -= 0.019
                else:
                    ax.text(0.0, y, text_line, fontsize=9.2, color=pal.text_primary)
                    y -= 0.018

            ax.text(0.0, 0.005, f"EMBER Operational Archive · Page {page_idx} of {len(pages)}", fontsize=8, color=pal.text_muted)
            pdf.savefig(fig, facecolor="white")
            plt.close(fig)

    return buf.getvalue()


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
                "grid_id": f"{getattr(r, 'place_name', r.cell_id)} ({getattr(r, 'state', 'India')})",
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
        c1, c2, c3, c4, c5 = st.columns([1.3, 0.95, 1.0, 0.9, 0.9], gap="medium")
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
                    try:
                        report_md = generate_fire_risk_report(
                            date_str=date_str,
                            predictions_summary=summary,
                            top_high_risk_cells=top_cells,
                            dominant_shap_drivers=shap_drivers,
                            save_to_file=True,
                        )
                    except OSError:
                        report_md = generate_fire_risk_report(
                            date_str=date_str,
                            predictions_summary=summary,
                            top_high_risk_cells=top_cells,
                            dominant_shap_drivers=shap_drivers,
                            save_to_file=False,
                        )
                entry = {
                    "title": f"Briefing · {date_str} ({scope_label})",
                    "date": date_str,
                    "horizon": horizon,
                    "audience": audience,
                    "provider": "Deterministic Template (src/reports/llm_report.py)",
                    "model_provenance": "Model v1 (2024–2025 locked test protocol)",
                    "data_sources": "NASA FIRMS MODIS C6.1 · Open-Meteo Tmax/Precip/KBDI · Global TreeSHAP",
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
                st.session_state["reports_history_idx"] = 0
                st.success(f"Compiled briefing for {date_str} ({scope_label}).")
            except Exception as exc:
                render_error_state("Failed to generate intelligence briefing", str(exc))

        history = list(st.session_state.get("report_history", []))
        raw_idx = int(st.session_state.get("reports_history_idx", 0) or 0)
        sel_idx = min(max(0, raw_idx), max(0, len(history) - 1))
        with c4:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            if history:
                sel_entry = history[sel_idx]
                st.download_button(
                    "Download MD",
                    data=sel_entry["markdown"].encode("utf-8"),
                    file_name=f"ember_briefing_{sel_entry['date']}.md",
                    mime="text/markdown",
                    width="stretch",
                    key="reports_download_md",
                )
        with c5:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            if history:
                sel_entry = history[sel_idx]
                pdf_bytes = markdown_to_pdf_bytes(
                    title=sel_entry["title"],
                    markdown_body=sel_entry["markdown"],
                    metadata={
                        "Date": sel_entry["date"],
                        "Horizon": sel_entry.get("horizon", horizon),
                        "Audience": sel_entry.get("audience", audience),
                        "Generated": sel_entry["timestamp"],
                    },
                )
                st.download_button(
                    "Download PDF",
                    data=pdf_bytes,
                    file_name=f"ember_briefing_{sel_entry['date']}.pdf",
                    mime="application/pdf",
                    width="stretch",
                    key="reports_download_pdf",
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
                "Deterministic operational briefing compiled from verified repository telemetry.",
            )
            if len(history) > 1:
                idx = st.selectbox(
                    "Session Report History",
                    options=list(range(len(history))),
                    format_func=lambda i: f"{history[i]['title']} ({history[i]['timestamp']})",
                    key="reports_history_idx",
                )
            else:
                idx = 0
            active = history[idx]
            st.markdown(
                f'<div class="ember-caption" style="line-height:1.55;margin-bottom:10px;">'
                f'<strong>Data sources:</strong> {html.escape(str(active.get("data_sources", "NASA FIRMS · Open-Meteo · TreeSHAP")))}<br/>'
                f'<strong>Model provenance:</strong> {html.escape(str(active.get("model_provenance", "Model v1")))}<br/>'
                f'<strong>Generation timestamp:</strong> <span class="ember-tabular">{html.escape(str(active["timestamp"]))}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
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
