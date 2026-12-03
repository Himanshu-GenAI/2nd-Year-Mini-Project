"""Status badge and weather fallback provenance banner components."""

from __future__ import annotations

import html

import streamlit as st

from src.dashboard.state import get_appearance
from src.dashboard.theme import get_theme


def status_badge_html(label: str, online: bool = True, neutral: bool = False) -> str:
    """Return an inline status pill with icon and appearance-adaptive semantic color."""
    th = get_theme(get_appearance())
    pal = th["palette"]
    if neutral:
        color = pal.text_secondary
        icon = "○"
    elif online:
        color = pal.risk_low
        icon = "●"
    else:
        color = pal.risk_moderate
        icon = "◐"
    return (
        f'<span class="ember-chip" style="color:{color};background:{th["glass_elevated"]};border-color:{th["hairline"]};">'
        f"{icon} {html.escape(label)}</span>"
    )


def render_status_badge(label: str, online: bool = True, neutral: bool = False) -> None:
    """Render a status pill badge."""
    st.markdown(status_badge_html(label, online=online, neutral=neutral), unsafe_allow_html=True)


def render_simulated_weather_banner(reason: str = "") -> None:
    """Render slim amber-accented provenance notice when forecast/weather parquets are absent."""
    detail = f" ({reason})" if reason else ""
    st.markdown(
        f'<div class="ember-fallback-banner">'
        f"<strong>Audit baseline active</strong>{html.escape(detail)} — "
        f"Open-Meteo per-cell reanalysis parquets are unavailable locally. Displayed telemetry fields are labeled accordingly."
        f"</div>",
        unsafe_allow_html=True,
    )
