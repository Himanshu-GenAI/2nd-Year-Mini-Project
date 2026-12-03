"""Empty state component with clear explanation and remediation command."""

from __future__ import annotations

import html

import streamlit as st

from src.dashboard.state import get_appearance
from src.dashboard.theme import get_theme


def render_empty_state(title: str, explanation: str, next_action: str = "") -> None:
    """Render a calm empty state telling the user why data is absent and how to generate it."""
    th = get_theme(get_appearance())
    pal = th["palette"]
    action_html = (
        f'<div class="ember-mono" style="margin-top:10px;padding:8px 12px;background:{th["hover_overlay"]};border:1px solid {th["hairline"]};border-radius:8px;font-size:0.78rem;color:{pal.text_primary};">{html.escape(next_action)}</div>'
        if next_action
        else ""
    )
    st.markdown(
        f'<div class="ember-card" style="border-style:dashed;">'
        f'<div class="ember-headline">{html.escape(title)}</div>'
        f'<p class="ember-body" style="color:{pal.text_secondary};margin:6px 0 0 0;">{html.escape(explanation)}</p>'
        f"{action_html}</div>",
        unsafe_allow_html=True,
    )
