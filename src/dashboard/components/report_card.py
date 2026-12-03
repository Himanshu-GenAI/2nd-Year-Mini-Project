"""Editorial Intelligence Briefing document viewer component."""

from __future__ import annotations

import html

import streamlit as st

from src.dashboard.state import get_appearance
from src.dashboard.theme import get_theme


def render_report_card(
    title: str,
    provider_label: str,
    timestamp_str: str,
    markdown_body: str,
    is_fallback: bool = False,
) -> None:
    """Render an editorial operational briefing with clear provenance header and readable measure."""
    th = get_theme(get_appearance())
    pal = th["palette"]
    meta = th["risk_band_meta"]
    badge_color = meta["Moderate"]["text_color"] if is_fallback else meta["Low"]["text_color"]
    badge_prefix = "Deterministic Template Fallback" if is_fallback else "LLM Briefing"
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;'
        f'padding:0 0 14px 14px;border-left:3px solid {badge_color};border-bottom:1px solid {th["hairline"]};margin-bottom:18px;">'
        f'<div class="ember-title">{html.escape(title)}</div>'
        f'<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">'
        f'<span class="ember-chip" style="color:{badge_color};background:{th["glass_elevated"]};">{html.escape(badge_prefix)} · {html.escape(provider_label)}</span>'
        f'<span class="ember-chip ember-mono" style="color:{pal.text_secondary};background:{th["glass_elevated"]};">{html.escape(timestamp_str)}</span>'
        f"</div></div>",
        unsafe_allow_html=True,
    )
    with st.container(key="report_reader_doc"):
        st.markdown(markdown_body)
