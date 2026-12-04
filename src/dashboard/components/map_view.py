"""Adaptive Light/Dark Plotly Choroplethmap & Scattermap component for EMBER."""

from __future__ import annotations

import html
import math
import re
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.data_access import load_cell_place_map
from src.dashboard.state import get_appearance
from src.dashboard.theme import (
    RISK_BAND_ORDER,
    get_theme,
    plotly_config,
    register_ember_plotly_template,
)

BASEMAP_CHOICES: dict[str, str] = {
    "Auto (Theme)": "auto",
    "CartoDB Positron (Light)": "carto-positron",
    "CartoDB DarkMatter (Dark)": "carto-darkmatter",
    "OpenStreetMap": "open-street-map",
    "No-Basemap Canvas": "white-bg",
}


def _compute_auto_center_zoom(df: pd.DataFrame) -> tuple[float, float, float]:
    """Derive map center and zoom strictly from active data extent."""
    if df.empty or "lat_c" not in df.columns or "lon_c" not in df.columns:
        return 21.0, 78.5, 4.0
    lat_min, lat_max = float(df["lat_c"].min()), float(df["lat_c"].max())
    lon_min, lon_max = float(df["lon_c"].min()), float(df["lon_c"].max())
    center_lat = (lat_min + lat_max) / 2.0
    center_lon = (lon_min + lon_max) / 2.0
    span = max(lat_max - lat_min, lon_max - lon_min, 0.5)
    zoom = max(3.2, min(8.5, 8.38 - math.log2(span)))
    return center_lat, center_lon, round(zoom, 2)


def resolve_map_style(basemap_choice: str, appearance: str, offline_canvas: bool = False) -> str:
    """Resolve Plotly MapLibre style name from basemap selector & active appearance."""
    if offline_canvas:
        return "white-bg"
    code = BASEMAP_CHOICES.get(basemap_choice, "auto")
    if code == "auto":
        return get_theme(appearance)["map_style"]
    return code


def render_risk_map(
    df: pd.DataFrame,
    geojson: dict[str, Any],
    value_col: str = "score",
    hover_mode: str = "risk",
    detections_df: pd.DataFrame | None = None,
    selected_cell_id: str | None = None,
    height: int = 580,
    interactive: bool = True,
    offline_canvas: bool = False,
    basemap_choice: str = "Auto (Theme)",
    key: str = "ember_risk_map",
) -> str | None:
    """Render polygon Choroplethmap colored by risk band or continuous audit value."""
    appearance = get_appearance()
    tname = register_ember_plotly_template(appearance)
    th = get_theme(appearance)
    pal = th["palette"]

    if df.empty:
        return None

    work = df.copy()
    work["cell_id"] = work["cell_id"].astype(str)
    place_map = load_cell_place_map()
    if "place_name" not in work.columns:
        work["place_name"] = work["cell_id"].map(place_map).fillna(work["cell_id"])
    else:
        work["place_name"] = work["place_name"].fillna(work["cell_id"].map(place_map)).fillna(work["cell_id"])
    if "state" not in work.columns:
        work["state"] = "India"
    center_lat, center_lon, zoom = _compute_auto_center_zoom(work)

    fig = go.Figure()

    if hover_mode == "risk" and "risk_band" in work.columns:
        band_idx_map = {b: i for i, b in enumerate(RISK_BAND_ORDER)}
        work["_band_idx"] = work["risk_band"].map(band_idx_map).fillna(0).astype(float)
        colorscale = [
            [0.0 / 3.0, pal.risk_low],
            [1.0 / 3.0, pal.risk_moderate],
            [2.0 / 3.0, pal.risk_high],
            [3.0 / 3.0, pal.risk_extreme],
        ]
        custom = work[
            [c for c in ["place_name", "state", value_col, "risk_band", "kbdi"] if c in work.columns]
        ].copy()
        if "kbdi" not in custom.columns:
            custom["kbdi"] = "Not available"
        custom_vals = custom[["place_name", "state", value_col, "risk_band", "kbdi"]].values
        hover_tmpl = (
            "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
            "Est. Probability: %{customdata[2]:.1%}<br>"
            "Risk Band: %{customdata[3]}<br>"
            "KBDI: %{customdata[4]}<extra></extra>"
        )
        z_vals = work["_band_idx"]
        zmin, zmax = 0.0, 3.0
    else:
        custom_vals = work[["place_name", "state", value_col]].values
        label = "Max Daily Tmax (°C)" if value_col == "max_daily_tmax" else value_col
        hover_tmpl = (
            "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
            f"{label}: %{{customdata[2]:.1f}}<extra></extra>"
        )
        colorscale = th["sequential_scale"]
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
                tickfont=dict(size=10, color=pal.text_secondary),
                bgcolor=th["transparent"],
            ),
            marker=dict(opacity=0.80 if not th["is_dark"] else 0.82, line=dict(width=0.55, color=th["map_grid_line"])),
            customdata=custom_vals,
            hovertemplate=hover_tmpl,
            name="Grid Cells",
        )
    )

    # Highlight selected cell with high-contrast Apple Maps style halo + electric-blue beacon
    if selected_cell_id and selected_cell_id in set(work["cell_id"]):
        sel_row = work[work["cell_id"] == selected_cell_id].iloc[0]
        sel_place = str(sel_row.get("place_name", selected_cell_id))
        fig.add_trace(
            go.Scattermap(
                lat=[float(sel_row["lat_c"]), float(sel_row["lat_c"])],
                lon=[float(sel_row["lon_c"]), float(sel_row["lon_c"])],
                mode="markers",
                marker=dict(size=[20, 11], color=[th["beacon_ring"], pal.accent]),
                text=[f"Selected: {sel_place}", f"Selected: {sel_place}"],
                hoverinfo="text",
                name="Selected Cell",
                showlegend=False,
            )
        )

    # Optional FIRMS detection overlay sized by FRP
    if detections_df is not None and not detections_df.empty:
        frp = pd.to_numeric(detections_df.get("frp", 10.0), errors="coerce").fillna(10.0).clip(lower=1.0)
        sizes = (6.0 + (frp / max(float(frp.max()), 1.0)) * 12.0).tolist()
        det_custom = None
        if "cell_id" in detections_df.columns:
            det_places = detections_df["cell_id"].astype(str).map(place_map).fillna(detections_df["cell_id"].astype(str))
            det_custom = pd.DataFrame({"place": det_places, "frp": detections_df["frp"]}).values
        fig.add_trace(
            go.Scattermap(
                lat=detections_df["latitude"],
                lon=detections_df["longitude"],
                mode="markers",
                marker=dict(size=sizes, color=pal.risk_extreme, opacity=0.88),
                customdata=det_custom,
                hovertemplate="FIRMS Detection · %{customdata[0]}<br>FRP: %{customdata[1]:.1f} MW<extra></extra>",
                name="FIRMS Detections",
                showlegend=(key != "geo_main_risk_map"),
            )
        )

    map_style = resolve_map_style(basemap_choice, appearance, offline_canvas=offline_canvas)
    fig.update_layout(
        template=tname,
        height=height,
        margin=dict(l=0, r=0, t=0, b=0),
        map=dict(
            style=map_style,
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom,
        ),
        uirevision=f"{hover_mode}_{len(work)}_{map_style}_{appearance}",
    )

    if map_style == "white-bg":
        fig.update_layout(
            paper_bgcolor=pal.background,
            plot_bgcolor=pal.background,
        )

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
        for pt in points:
            loc = pt.get("location") if isinstance(pt, dict) else getattr(pt, "location", None)
            if loc and re.match(r"^r\d{2}c\d{2}$", str(loc)):
                return str(loc)
        return None

    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config=plotly_config(allow_zoom=False),
        key=key,
    )
    return None


def render_map_hud(
    *,
    layer_label: str,
    cell_count: int,
    basemap_label: str,
    selected_label: str | None = None,
    firms_count: int | None = None,
) -> None:
    """Render an Elevated Liquid Glass HUD control/status strip above the spatial canvas."""
    th = get_theme(get_appearance())
    pal = th["palette"]
    chips = [
        f'<span class="ember-chip" style="background:{th["glass_ambient"]};color:{pal.text_primary};border-color:{th["glass_edge_border"]};">'
        f'<span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:{pal.accent};"></span>'
        f"{html.escape(layer_label)}</span>",
        f'<span class="ember-chip ember-tabular" style="background:{th["glass_ambient"]};color:{pal.text_secondary};border-color:{th["hairline"]};">'
        f"{cell_count:,} grid cells</span>",
    ]
    if firms_count is not None:
        high_txt = th["risk_band_meta"]["High"]["text_color"]
        chips.append(
            f'<span class="ember-chip ember-tabular" style="background:{th["glass_ambient"]};color:{high_txt};border-color:{th["hairline"]};">'
            f"● {firms_count:,} FIRMS anomalies</span>"
        )
    if selected_label:
        chips.append(
            f'<span class="ember-chip" style="background:{th["active_overlay"]};color:{pal.accent_text};border-color:{pal.accent};">'
            f"◎ Focus: {html.escape(selected_label)}</span>"
        )
    right_meta = (
        f'<span class="ember-caption ember-tabular" style="white-space:nowrap;">'
        f"{html.escape(basemap_label)} · Click cell to inspect</span>"
    )
    st.markdown(
        f'<div class="ember-map-hud">'
        f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:7px;">{"".join(chips)}</div>'
        f"{right_meta}</div>",
        unsafe_allow_html=True,
    )


def render_risk_band_legend(
    counts: dict[str, int] | None = None,
    basemap_label: str | None = None,
    floating: bool = False,
) -> None:
    """Render an accessible floating Liquid Glass four-band legend."""
    appearance = get_appearance()
    th = get_theme(appearance)
    pal = th["palette"]
    meta_map = th["risk_band_meta"]
    items = []
    for band in RISK_BAND_ORDER:
        meta = meta_map[band]
        txt_col = meta.get("text_color", meta["color"])
        cnt_str = f" · {counts.get(band, 0):,}" if counts is not None else ""
        items.append(
            f'<span class="ember-chip" style="color:{txt_col};background:{meta["bg"]};border-color:{meta["border"]};">'
            f'{meta["icon"]} {band}{cnt_str} <span style="color:{pal.text_secondary};font-weight:400;">({meta["rule"]})</span></span>'
        )
    b_name = basemap_label or ("CartoDB DarkMatter" if th["is_dark"] else "CartoDB Positron")
    attr_html = (
        f'<span class="ember-caption ember-tabular" style="white-space:nowrap;">'
        f"{html.escape(b_name)}</span>"
        if floating
        else f'<span class="ember-caption ember-tabular" style="white-space:nowrap;">{html.escape(b_name)} · OSM / CARTO</span>'
    )
    cls = "ember-glass-legend ember-glass-legend--floating" if floating else "ember-glass-legend"
    st.markdown(
        f'<div class="{cls}">'
        f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;">{"".join(items)}</div>'
        f"{attr_html}</div>",
        unsafe_allow_html=True,
    )
