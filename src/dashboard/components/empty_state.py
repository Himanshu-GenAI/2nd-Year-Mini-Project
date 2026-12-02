"""Empty state component with clear explanation and remediation command."""

from __future__ import annotations

import html

import streamlit as st

from src.dashboard.theme import PALETTE


def render_empty_state(title: str, explanation: str, next_action: str = "") -> None:
    """Render a calm empty state card telling the user why data is absent and how to fix it."""
    action_html = (
        f'<div class="ember-mono" style="margin-top:10px;padding:8px 12px;background:{PALETTE.surface_elevated};border:1px solid {PALETTE.border};border-radius:8px;font-size:0.78rem;color:{PALETTE.text_primary};">{html.escape(next_action)}</div>'
        if next_action
        else ""
    )
    st.markdown(
        f"""
        <div class="ember-card" style="border-style:dashed;">
          <div class="ember-headline">{html.escape(title)}</div>
          <p class="ember-body" style="color:{PALETTE.text_secondary};margin:6px 0 0 0;">{html.escape(explanation)}</p>
          {action_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
