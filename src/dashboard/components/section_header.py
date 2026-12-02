"""Page header and section header components."""

from __future__ import annotations

import html

import streamlit as st

from src.dashboard.components.status_badge import status_badge_html
from src.dashboard.theme import PALETTE


def render_page_header(
    title: str,
    description: str,
    as_of_date: str,
    data_source: str,
    horizon: str | None = None,
    api_status: dict | None = None,
) -> None:
    """Render full-width editorial page header with inline connection status & provenance."""
    horizon_part = f" · {horizon}" if horizon else ""
    status_pill = ""
    if api_status is None:
        api_status = st.session_state.get("api_status")
    if isinstance(api_status, dict) and "status_text" in api_status:
        status_pill = status_badge_html(
            str(api_status["status_text"]),
            online=bool(api_status.get("online", False)),
        )

    st.markdown(
        f'<div class="ember-header-row">'
        f"<div>"
        f'<h1 class="ember-display">{html.escape(title)}</h1>'
        f'<p class="ember-body" style="color:{PALETTE.text_secondary};margin:6px 0 0 0;">{html.escape(description)}</p>'
        f"</div>"
        f'<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;flex-shrink:0;">'
        f"{status_pill}"
        f'<span class="ember-chip ember-mono" style="color:{PALETTE.text_primary};background:{PALETTE.surface};">'
        f"As of {html.escape(as_of_date)}{html.escape(horizon_part)}</span>"
        f'<span class="ember-chip" style="color:{PALETTE.text_secondary};background:{PALETTE.surface};">'
        f"{html.escape(data_source)}</span>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_section_header(title: str, caption: str = "") -> None:
    """Render an unboxed section header above charts, maps, or lists."""
    cap_html = (
        f'<p class="ember-caption" style="margin:3px 0 12px 0;">{html.escape(caption)}</p>'
        if caption
        else '<div style="height:8px;"></div>'
    )
    st.markdown(
        f'<h2 class="ember-headline">{html.escape(title)}</h2>{cap_html}',
        unsafe_allow_html=True,
    )
