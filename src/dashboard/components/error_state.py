"""Error state component with expandable details and optional retry action."""

from __future__ import annotations

import html
from typing import Callable

import streamlit as st

from src.dashboard.theme import PALETTE, hex_to_rgba


def render_error_state(
    summary: str,
    details: str = "",
    retry_key: str | None = None,
    on_retry: Callable[[], None] | None = None,
) -> None:
    """Render a structured error card without exposing raw Python tracebacks."""
    bg = hex_to_rgba(PALETTE.risk_extreme, 0.08)
    border = hex_to_rgba(PALETTE.risk_extreme, 0.45)
    st.markdown(
        f"""
        <div class="ember-card" style="background:{bg};border-color:{border};">
          <div class="ember-headline" style="color:{PALETTE.risk_extreme};">▲ {html.escape(summary)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if details:
        with st.expander("Diagnostic details", expanded=False):
            st.code(details, language="text")
    if retry_key and on_retry is not None:
        st.button("Retry", key=retry_key, on_click=on_retry)
