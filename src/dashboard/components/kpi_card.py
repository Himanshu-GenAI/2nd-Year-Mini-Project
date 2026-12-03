"""Floating Liquid Glass telemetry strip and single KPI metric components."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from src.dashboard.state import get_appearance
from src.dashboard.theme import get_theme


def render_telemetry_strip(metrics: list[dict[str, Any]]) -> None:
    """Render a floating Liquid Glass 4-metric telemetry strip separated by hairlines."""
    if not metrics:
        return
    pal = get_theme(get_appearance())["palette"]
    cells: list[str] = []
    for item in metrics:
        label = html.escape(str(item.get("label", "")))
        value = html.escape(str(item.get("value", "")))
        caption = html.escape(str(item.get("caption", "")))
        val_color = str(item.get("value_color") or pal.text_primary)
        cap_html = (
            f'<div class="ember-caption ember-tabular" style="margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{caption}</div>'
            if caption
            else ""
        )
        cells.append(
            f'<div class="ember-telemetry-cell">'
            f'<div class="ember-eyebrow">{label}</div>'
            f'<div class="ember-telemetry-value" style="color:{val_color};">{value}</div>'
            f"{cap_html}"
            f"</div>"
        )
    st.markdown(
        f'<div class="ember-telemetry-strip">{"".join(cells)}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    caption: str = "",
    value_color: str | None = None,
) -> None:
    """Render a standalone adaptive KPI card with tabular numerals."""
    pal = get_theme(get_appearance())["palette"]
    color = value_color or pal.text_primary
    cap_html = (
        f'<div class="ember-caption ember-tabular" style="margin-top:6px;">{html.escape(caption)}</div>'
        if caption
        else ""
    )
    st.markdown(
        f'<div class="ember-card" style="margin-bottom:0;height:100%;">'
        f'<div class="ember-eyebrow" style="margin-bottom:8px;">{html.escape(label)}</div>'
        f'<div class="ember-tabular" style="font-size:1.75rem;line-height:2.1rem;font-weight:600;letter-spacing:-0.02em;color:{color};">'
        f"{html.escape(value)}</div>{cap_html}</div>",
        unsafe_allow_html=True,
    )
