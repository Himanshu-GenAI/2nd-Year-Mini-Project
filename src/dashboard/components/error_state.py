"""Error state component with expandable diagnostic details and optional retry action."""

from __future__ import annotations

import html
from typing import Callable

import streamlit as st

from src.dashboard.state import get_appearance
from src.dashboard.theme import get_theme, hex_to_rgba


def render_error_state(
    summary: str,
    details: str = "",
    retry_key: str | None = None,
    on_retry: Callable[[], None] | None = None,
) -> None:
    """Render a structured error surface without exposing raw Python tracebacks."""
    th = get_theme(get_appearance())
    pal = th["palette"]
    ext_txt = th["risk_band_meta"]["Extreme"]["text_color"]
    bg = hex_to_rgba(pal.risk_extreme, 0.08)
    border = hex_to_rgba(pal.risk_extreme, 0.38)
    st.markdown(
        f'<div class="ember-card" style="background:{bg};border-color:{border};">'
        f'<div class="ember-headline" style="color:{ext_txt};">▲ {html.escape(summary)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    if details:
        with st.expander("Diagnostic details", expanded=False):
            st.code(details, language="text")
    if retry_key and on_retry is not None:
        st.button("Retry", key=retry_key, on_click=on_retry)
