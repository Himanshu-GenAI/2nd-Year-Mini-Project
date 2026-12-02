"""KPI metric card component."""

from __future__ import annotations

import html

import streamlit as st

from src.dashboard.theme import PALETTE


def render_kpi_card(
    label: str,
    value: str,
    caption: str = "",
    value_color: str = PALETTE.text_primary,
) -> None:
    """Render a precision dark KPI card with tabular numerals."""
    cap_html = (
        f'<div class="ember-caption ember-tabular" style="margin-top:6px;">{html.escape(caption)}</div>'
        if caption
        else ""
    )
    st.markdown(
        f"""
        <div class="ember-card" style="margin-bottom:0;height:100%;">
          <div class="ember-caption" style="text-transform:uppercase;letter-spacing:0.06em;font-weight:600;margin-bottom:8px;">
            {html.escape(label)}
          </div>
          <div class="ember-tabular" style="font-size:1.75rem;line-height:2.1rem;font-weight:600;letter-spacing:-0.02em;color:{value_color};">
            {html.escape(value)}
          </div>
          {cap_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
