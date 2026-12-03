"""Reusable Plotly charts formatted with adaptive EMBER Light/Dark templates."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.state import get_appearance
from src.dashboard.theme import (
    RISK_BAND_ORDER,
    get_theme,
    plotly_config,
    register_ember_plotly_template,
)


def render_risk_band_distribution(df: pd.DataFrame, band_col: str = "risk_band", height: int = 260) -> None:
    """Render risk band counts in fixed Low -> Extreme semantic colors."""
    appearance = get_appearance()
    tname = register_ember_plotly_template(appearance)
    meta_map = get_theme(appearance)["risk_band_meta"]
    if df.empty or band_col not in df.columns:
        return

    counts = df[band_col].value_counts()
    rows = [{"band": b, "count": int(counts.get(b, 0)), "color": meta_map[b]["color"]} for b in RISK_BAND_ORDER]
    plot_df = pd.DataFrame(rows)

    fig = go.Figure(
        go.Bar(
            x=plot_df["band"],
            y=plot_df["count"],
            marker_color=plot_df["color"],
            text=plot_df["count"].map(lambda v: f"{v:,}"),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Cells: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(
        template=tname,
        height=height,
        xaxis_title="Risk Band",
        yaxis_title="Grid Cells (count)",
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))


def render_tier_share_bars(shares: dict[str, float], height: int = 250) -> None:
    """Render horizontal proportional bars for frozen 2023 validation risk shares."""
    appearance = get_appearance()
    tname = register_ember_plotly_template(appearance)
    meta_map = get_theme(appearance)["risk_band_meta"]
    if not shares:
        return

    rows = []
    for band in reversed(RISK_BAND_ORDER):
        key = "Critical" if band == "Extreme" else band
        if key in shares:
            rows.append(
                {
                    "band": f"{meta_map[band]['icon']} {band}",
                    "pct": float(shares[key]) * 100.0,
                    "color": meta_map[band]["color"],
                }
            )
    if not rows:
        return

    plot_df = pd.DataFrame(rows)
    max_pct = float(plot_df["pct"].max())
    fig = go.Figure(
        go.Bar(
            x=plot_df["pct"],
            y=plot_df["band"],
            orientation="h",
            marker_color=plot_df["color"],
            text=plot_df["pct"].map(lambda v: f"{v:.2f}%"),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>2023 Validation Share: %{x:.3f}%<extra></extra>",
        )
    )
    fig.update_layout(
        template=tname,
        height=height,
        xaxis_title="2023 Validation Primary Share (%)",
        xaxis_range=[0.0, max_pct * 1.24 if max_pct > 0 else 100.0],
        yaxis_title="",
        margin=dict(l=20, r=42, t=12, b=44),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))


def render_timeseries_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_title: str,
    y_title: str,
    line_color: str | None = None,
    height: int = 260,
    hover_fmt: str = ".3f",
) -> None:
    """Render a clean single-series line chart with electric blue or semantic accent."""
    appearance = get_appearance()
    tname = register_ember_plotly_template(appearance)
    pal = get_theme(appearance)["palette"]
    color = line_color or pal.accent
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return

    fig = go.Figure(
        go.Scatter(
            x=df[x_col],
            y=df[y_col],
            mode="lines+markers",
            line=dict(color=color, width=2.4),
            marker=dict(size=5.5, color=pal.secondary_accent if line_color is None else color),
            hovertemplate=f"%{{x}}<br>{y_title}: %{{y:{hover_fmt}}}<extra></extra>",
        )
    )
    fig.update_layout(
        template=tname,
        height=height,
        xaxis_title=x_title,
        yaxis_title=y_title,
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=True))


def render_correlation_heatmap(corr_df: pd.DataFrame, height: int = 360) -> None:
    """Render feature correlation matrix using EMBER sequential scale."""
    appearance = get_appearance()
    tname = register_ember_plotly_template(appearance)
    th = get_theme(appearance)
    if corr_df.empty:
        return

    fig = go.Figure(
        go.Heatmap(
            z=corr_df.values,
            x=list(corr_df.columns),
            y=list(corr_df.index),
            colorscale=th["sequential_scale"],
            zmin=-1.0,
            zmax=1.0,
            hovertemplate="%{y} vs %{x}<br>Pearson r = %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        template=tname,
        height=height,
        xaxis_title="Feature",
        yaxis_title="Feature",
    )
    st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))


def render_benchmark_comparison(df: pd.DataFrame, metric_col: str = "pr_auc", height: int = 300) -> None:
    """Render horizontal comparison bar chart highlighting Model v1 in electric blue."""
    appearance = get_appearance()
    tname = register_ember_plotly_template(appearance)
    pal = get_theme(appearance)["palette"]
    if df.empty or metric_col not in df.columns or "model" not in df.columns:
        return

    sorted_df = df.sort_values(metric_col, ascending=True)
    colors = [
        pal.accent if "xgb_v1_G3_tuned" in str(m) or "model_v1" in str(m) else pal.text_muted
        for m in sorted_df["model"]
    ]
    max_val = float(sorted_df[metric_col].max()) if not sorted_df.empty else 1.0
    fig = go.Figure(
        go.Bar(
            x=sorted_df[metric_col],
            y=sorted_df["model"],
            orientation="h",
            marker_color=colors,
            text=sorted_df[metric_col].map(lambda v: f"{v:.4f}"),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>" + f"{metric_col}: %{{x:.4f}}<extra></extra>",
        )
    )
    fig.update_layout(
        template=tname,
        height=height,
        xaxis_title=metric_col.upper().replace("_", "-"),
        xaxis_range=[0.0, max_val * 1.24 if max_val > 0 else 1.0],
        yaxis_title="",
        margin=dict(l=20, r=42, t=16, b=46),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))


def render_scatter_driver(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_title: str,
    y_title: str,
    height: int = 280,
) -> None:
    """Render descriptive scatter/distribution plot with electric blue & cyan encoding."""
    appearance = get_appearance()
    tname = register_ember_plotly_template(appearance)
    th = get_theme(appearance)
    pal = th["palette"]
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return

    fig = go.Figure(
        go.Scattergl(
            x=df[x_col],
            y=df[y_col],
            mode="markers",
            marker=dict(size=6, color=pal.accent, opacity=0.68, line=dict(width=0.5, color=pal.secondary_accent)),
            hovertemplate=f"{x_title}: %{{x:.2f}}<br>{y_title}: %{{y:.2f}}<extra></extra>",
        )
    )
    fig.update_layout(
        template=tname,
        height=height,
        xaxis_title=x_title,
        yaxis_title=y_title,
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=True))
