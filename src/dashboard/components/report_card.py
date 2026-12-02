"""Typographically styled Intelligence Briefing document card."""

from __future__ import annotations

import html

import streamlit as st

from src.dashboard.theme import PALETTE


def render_report_card(
    title: str,
    provider_label: str,
    timestamp_str: str,
    markdown_body: str,
    is_fallback: bool = False,
) -> None:
    """Render a styled executive intelligence briefing card with explicit provenance."""
    badge_color = PALETTE.risk_moderate if is_fallback else PALETTE.risk_low
    badge_prefix = "Deterministic Template Fallback" if is_fallback else "LLM Briefing"
    st.markdown(
        f"""
        <div class="ember-card" style="border-left:3px solid {badge_color};margin-bottom:12px;">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
            <div class="ember-headline">{html.escape(title)}</div>
            <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
              <span class="ember-chip" style="color:{badge_color};background:{PALETTE.surface_elevated};">
                {html.escape(badge_prefix)} · {html.escape(provider_label)}
              </span>
              <span class="ember-chip ember-mono" style="color:{PALETTE.text_secondary};background:{PALETTE.surface_elevated};">
                {html.escape(timestamp_str)}
              </span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown(markdown_body)
