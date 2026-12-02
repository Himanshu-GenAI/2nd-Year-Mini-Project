"""Page header and card section header components."""

from __future__ import annotations

import html

import streamlit as st

from src.dashboard.theme import PALETTE


def render_page_header(
    title: str,
    description: str,
    as_of_date: str,
    data_source: str,
    horizon: str | None = None,
) -> None:
    """Render consistent top-of-page header with as-of date and provenance badge."""
    horizon_part = f" · {horizon}" if horizon else ""
    st.markdown(
        f"""
        <div class="ember-header-row">
          <div>
            <h1 class="ember-display">{html.escape(title)}</h1>
            <p class="ember-body" style="color:{PALETTE.text_secondary};margin:6px 0 0 0;">
              {html.escape(description)}
            </p>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
            <span class="ember-chip ember-mono" style="color:{PALETTE.text_primary};background:{PALETTE.surface_elevated};">
              As of {html.escape(as_of_date)}{html.escape(horizon_part)}
            </span>
            <span class="ember-chip" style="color:{PALETTE.text_secondary};background:{PALETTE.surface};">
              {html.escape(data_source)}
            </span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, caption: str = "") -> None:
    """Render a section/card header (chart titles live here, not inside Plotly figures)."""
    cap_html = (
        f'<p class="ember-caption" style="margin:4px 0 12px 0;">{html.escape(caption)}</p>'
        if caption
        else '<div style="height:8px;"></div>'
    )
    st.markdown(
        f'<h2 class="ember-headline">{html.escape(title)}</h2>{cap_html}',
        unsafe_allow_html=True,
    )
