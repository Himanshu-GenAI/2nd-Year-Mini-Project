"""Plotly Choroplethmap & Scattermap component for EMBER 0.5-degree India grid."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.theme import (
    DERIVED,
    PALETTE,
    RISK_BAND_META,
    RISK_BAND_ORDER,
    SEQUENTIAL_RISK_SCALE,
    plotly_config,
    register_ember_plotly_template,
)


def _compute_auto_center_zoom(df: pd.DataFrame) -> tuple[float, float, float]:
    """Derive map center and zoom strictly from active data extent."""
    if df.empty or "lat_c" not in df.columns or "lon_c" not in df.columns:
        return 21.0, 78.5, 4.0
    lat_min, lat_max = float(df["lat_c"].min()), float(df["lat_c"].max())
    lon_min, lon_max = float(df["lon_c"].min()), float(df["lon_c"].max())
    center_lat = (lat_min + lat_max) / 2.0
    center_lon = (lon_min + lon_max) / 2.0
    span = max(lat_max - lat_min, lon_max - lon_min, 0.5)
    # Approximate Web-Mercator zoom from degree span
    zoom = max(3.2, min(8.5, 8.6 - math.log2(span)))
    return center_lat, center_lon, round(zoom, 2)


def render_risk_map(
    df: pd.DataFrame,
    geojson: dict[str, Any],
    value_col: str = "score",
    hover_mode: str = "risk",
    detections_df: pd.DataFrame | None = None,
    selected_cell_id: str | None = None,
    height: int = 520,
    interactive: bool = True,
    offline_canvas: bool = False,
    key: str = "ember_risk_map",
) -> str | None:
    """Render polygon Choroplethmap colored by risk band or continuous audit value.

    Returns clicked cell_id when interactive selection occurs, else None.
    """
    register_ember_plotly_template()
    if df.empty:
        return None

    work = df.copy()
    work["cell_id"] = work["cell_id"].astype(str)
    center_lat, center_lon, zoom = _compute_auto_center_zoom(work)

    fig = go.Figure()

    if hover_mode == "risk" and "risk_band" in work.columns:
        band_idx_map = {b: i for i, b in enumerate(RISK_BAND_ORDER)}
        work["_band_idx"] = work["risk_band"].map(band_idx_map).fillna(0).astype(float)
        colorscale = [
            [0.0 / 3.0, PALETTE.risk_low],
            [1.0 / 3.0, PALETTE.risk_moderate],
            [2.0 / 3.0, PALETTE.risk_high],
            [3.0 / 3.0, PALETTE.risk_extreme],
        ]
        custom = work[
            [c for c in ["cell_id", "state", value_col, "risk_band", "kbdi"] if c in work.columns]
        ].copy()
        if "kbdi" not in custom.columns:
            custom["kbdi"] = "Not available"
        if "state" not in custom.columns:
            custom["state"] = "India"
        custom_vals = custom[["cell_id", "state", value_col, "risk_band", "kbdi"]].values
        hover_tmpl = (
            "<b>Cell %{customdata[0]}</b> (%{customdata[1]})<br>"
            "Est. Probability: %{customdata[2]:.1%}<br>"
            "Risk Band: %{customdata[3]}<br>"
            "KBDI: %{customdata[4]}<extra></extra>"
        )
        z_vals = work["_band_idx"]
        zmin, zmax = 0.0, 3.0
    else:
        custom_vals = work[["cell_id", "state", value_col]].values
        label = "Max Daily Tmax (°C)" if value_col == "max_daily_tmax" else value_col
        hover_tmpl = (
            "<b>Cell %{customdata[0]}</b> (%{customdata[1]})<br>"
            f"{label}: %{{customdata[2]:.1f}}<extra></extra>"
        )
        colorscale = SEQUENTIAL_RISK_SCALE
        z_vals = work[value_col]
        zmin, zmax = float(z_vals.min()), float(z_vals.max())

    fig.add_trace(
        go.Choroplethmap(
            geojson=geojson,
            locations=work["cell_id"],
            featureidkey="properties.cell_id",
            z=z_vals,
            zmin=zmin,
            zmax=zmax,
            colorscale=colorscale,
            showscale=(hover_mode != "risk"),
            colorbar=dict(
                thickness=10,
                len=0.52,
                outlinewidth=0,
                tickfont=dict(size=10, color=PALETTE.text_secondary),
                bgcolor=DERIVED["transparent"],
            ),
            marker=dict(opacity=0.72, line=dict(width=0.45, color=PALETTE.border)),
            customdata=custom_vals,
            hovertemplate=hover_tmpl,
            name="Grid Cells",
        )
    )

    # Highlight currently selected cell outline & marker
    if selected_cell_id and selected_cell_id in set(work["cell_id"]):
        sel_row = work[work["cell_id"] == selected_cell_id].iloc[0]
        fig.add_trace(
            go.Scattermap(
                lat=[float(sel_row["lat_c"])],
                lon=[float(sel_row["lon_c"])],
                mode="markers",
                marker=dict(size=13, color=PALETTE.accent),
                text=[f"Selected: {selected_cell_id}"],
                hoverinfo="text",
                name="Selected Cell",
                showlegend=False,
            )
        )

    # Optional FIRMS detection point overlay sized by FRP
    if detections_df is not None and not detections_df.empty:
        frp = pd.to_numeric(detections_df.get("frp", 10.0), errors="coerce").fillna(10.0).clip(lower=1.0)
        sizes = (6.0 + (frp / max(float(frp.max()), 1.0)) * 12.0).tolist()
        fig.add_trace(
            go.Scattermap(
                lat=detections_df["latitude"],
                lon=detections_df["longitude"],
                mode="markers",
                marker=dict(size=sizes, color=PALETTE.accent, opacity=0.88),
                customdata=detections_df[["cell_id", "frp"]].values if "cell_id" in detections_df.columns else None,
                hovertemplate="FIRMS Detection · Cell %{customdata[0]}<br>FRP: %{customdata[1]:.1f} MW<extra></extra>",
                name="FIRMS Detections",
            )
        )

    map_style = "white-bg" if offline_canvas else "carto-darkmatter"
    fig.update_layout(
        template="ember_dark",
        height=height,
        margin=dict(l=0, r=0, t=0, b=0),
        map=dict(
            style=map_style,
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom,
        ),
        uirevision=f"{hover_mode}_{len(work)}_{offline_canvas}",
    )

    if offline_canvas:
        fig.update_layout(map=dict(style="white-bg", center=dict(lat=center_lat, lon=center_lon), zoom=zoom))
        fig.update_layout(paper_bgcolor=PALETTE.background, plot_bgcolor=PALETTE.background)

    if interactive:
        event = st.plotly_chart(
            fig,
            width="stretch",
            theme=None,
            config=plotly_config(allow_zoom=True),
            on_select="rerun",
            selection_mode="points",
            key=key,
        )
        points = []
        if isinstance(event, dict):
            points = event.get("selection", {}).get("points", [])
        elif hasattr(event, "selection"):
            points = getattr(event.selection, "points", []) or []
        if points:
            pt = points[0]
            loc = pt.get("location") if isinstance(pt, dict) else getattr(pt, "location", None)
            if loc:
                return str(loc)
            cd = pt.get("customdata") if isinstance(pt, dict) else getattr(pt, "customdata", None)
            if cd and len(cd) > 0:
                return str(cd[0])
        return None

    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config=plotly_config(allow_zoom=False),
        key=key,
    )
    return None


def render_risk_band_legend(counts: dict[str, int] | None = None) -> None:
    """Render an accessible four-band legend with symbols, thresholds, and optional counts."""
    items = []
    for band in RISK_BAND_ORDER:
        meta = RISK_BAND_META[band]
        cnt_str = f" · {counts.get(band, 0):,}" if counts is not None else ""
        items.append(
            f'<span class="ember-chip" style="color:{meta["color"]};background:{meta["bg"]};border-color:{meta["border"]};">'
            f'{meta["icon"]} {band}{cnt_str} <span style="color:{PALETTE.text_secondary};font-weight:400;">({meta["rule"]})</span></span>'
        )
    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:8px;">{"".join(items)}</div>',
        unsafe_allow_html=True,
    )
    if counts is None:
        st.caption("Basemap: CartoDB DarkMatter (OpenStreetMap contributors / CARTO). Note: color encoding always paired with band symbols.")
    else:
        st.caption(f"Basemap: CartoDB DarkMatter · Grid line alpha {DERIVED['grid_line']}")
