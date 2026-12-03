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
    meta = th["risk_band_meta"]
    if neutral:
        color = pal.text_secondary
        icon = "○"
    elif online:
        color = meta["Low"]["text_color"]
        icon = "●"
    else:
        color = meta["Moderate"]["text_color"]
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
    detail = html.escape(reason) if reason else "Open-Meteo per-cell reanalysis parquets are unavailable locally. Displayed telemetry fields are labeled accordingly."
    st.markdown(
        f'<div class="ember-fallback-banner">'
        f"<strong>Audit baseline active</strong> — {detail}"
        f"</div>",
        unsafe_allow_html=True,
    )
