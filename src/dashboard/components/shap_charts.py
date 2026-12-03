"""Adaptive Light/Dark Plotly SHAP waterfall and global attribution charts."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.state import get_appearance
from src.dashboard.theme import (
    get_theme,
    plotly_config,
    register_ember_plotly_template,
)


def render_shap_waterfall(
    contributions: list[dict[str, Any]],
    base_value: float | None = None,
    top_n: int = 10,
    height: int = 340,
) -> None:
    """Render local SHAP waterfall sorted by |impact| with aggregated 'Other features' bar."""
    appearance = get_appearance()
    tname = register_ember_plotly_template(appearance)
    th = get_theme(appearance)
    pal = th["palette"]
    if not contributions:
        return

    sorted_items = sorted(contributions, key=lambda d: abs(float(d.get("impact", 0.0))), reverse=True)
    head = sorted_items[:top_n]
    tail = sorted_items[top_n:]

    labels = [str(item.get("label", item.get("feature", ""))) for item in head]
    values = [float(item.get("impact", 0.0)) for item in head]

    if tail:
        other_sum = sum(float(item.get("impact", 0.0)) for item in tail)
        labels.append(f"Other features ({len(tail)})")
        values.append(other_sum)

    labels = list(reversed(labels))
    values = list(reversed(values))
    colors = [th["shap_positive"] if v >= 0 else th["shap_negative"] for v in values]

    min_v = min([0.0] + values)
    max_v = max([0.0] + values)
    span = max(max_v - min_v, 0.05)
    pad_l = max(abs(min_v) * 1.45, span * 0.14) if min_v < 0 else span * 0.04
    pad_r = span * 0.34

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>SHAP (log-odds): %{x:+.4f}<extra></extra>",
        )
    )

    for lbl, val in zip(labels, values, strict=True):
        fig.add_annotation(
            x=val if val >= 0 else 0.0,
            y=lbl,
            text=f"{val:+.4f}",
            xanchor="left",
            xshift=5,
            showarrow=False,
            font=dict(size=11, color=pal.text_primary),
        )

    if base_value is not None:
        fig.add_annotation(
            text=f"Base log-odds margin: {base_value:.4f}",
            xref="paper",
            yref="paper",
            x=1.0,
            y=1.06,
            showarrow=False,
            font=dict(size=11, color=pal.text_secondary),
        )

    fig.update_layout(
        template=tname,
        height=height,
        xaxis_title="SHAP (Log-Odds)",
        xaxis_range=[min_v - pad_l, max_v + pad_r],
        yaxis_title="",
        margin=dict(l=20, r=42, t=28, b=46),
        showlegend=False,
    )
    fig.add_vline(x=0.0, line_color=th["hairline"], line_width=1)
    st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))


def render_global_shap_bars(
    df: pd.DataFrame,
    name_col: str = "feature",
    val_col: str = "mean_abs_shap",
    top_n: int = 12,
    height: int = 360,
) -> None:
    """Render global mean |SHAP| ranking chart from real TreeSHAP CSV artifacts."""
    appearance = get_appearance()
    tname = register_ember_plotly_template(appearance)
    pal = get_theme(appearance)["palette"]
    if df.empty or name_col not in df.columns or val_col not in df.columns:
        return

    sub = df.sort_values(val_col, ascending=False).head(top_n).iloc[::-1]
    max_val = float(sub[val_col].max()) if not sub.empty else 1.0
    fig = go.Figure(
        go.Bar(
            x=sub[val_col],
            y=sub[name_col],
            orientation="h",
            marker_color=pal.accent,
            text=sub[val_col].map(lambda v: f"{v:.4f}"),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Mean |SHAP| (log-odds): %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        template=tname,
        height=height,
        xaxis_title="Mean |SHAP| (Log-Odds Margin Units)",
        xaxis_range=[0.0, max_val * 1.24 if max_val > 0 else 1.0],
        yaxis_title="",
        margin=dict(l=20, r=42, t=18, b=46),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))
