"""Editorial Intelligence Briefing document viewer component."""

from __future__ import annotations

import html

import streamlit as st

from src.dashboard.theme import DERIVED, PALETTE


def render_report_card(
    title: str,
    provider_label: str,
    timestamp_str: str,
    markdown_body: str,
    is_fallback: bool = False,
) -> None:
    """Render an editorial operational briefing with clear provenance header and readable measure."""
    badge_color = PALETTE.risk_moderate if is_fallback else PALETTE.risk_low
    badge_prefix = "Deterministic Template Fallback" if is_fallback else "LLM Briefing"
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;'
        f'padding:0 0 14px 14px;border-left:3px solid {badge_color};border-bottom:1px solid {DERIVED["hairline"]};margin-bottom:18px;">'
        f'<div class="ember-title">{html.escape(title)}</div>'
        f'<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">'
        f'<span class="ember-chip" style="color:{badge_color};background:{PALETTE.surface};">{html.escape(badge_prefix)} · {html.escape(provider_label)}</span>'
        f'<span class="ember-chip ember-mono" style="color:{PALETTE.text_secondary};background:{PALETTE.surface};">{html.escape(timestamp_str)}</span>'
        f"</div></div>",
        unsafe_allow_html=True,
    )
    with st.container(key="report_reader_doc"):
        st.markdown(markdown_body)
