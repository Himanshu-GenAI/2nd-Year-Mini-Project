"""Status badge and weather fallback provenance banner components."""

from __future__ import annotations

import html

import streamlit as st

from src.dashboard.theme import PALETTE


def status_badge_html(label: str, online: bool = True, neutral: bool = False) -> str:
    """Return an inline status pill with icon and semantic color."""
    if neutral:
        color = PALETTE.text_secondary
        icon = "○"
    elif online:
        color = PALETTE.risk_low
        icon = "●"
    else:
        color = PALETTE.risk_moderate
        icon = "◐"
    return (
        f'<span class="ember-chip" style="color:{color};background:{PALETTE.surface_elevated};border-color:{PALETTE.border};">'
        f"{icon} {html.escape(label)}</span>"
    )


def render_status_badge(label: str, online: bool = True, neutral: bool = False) -> None:
    """Render a status pill badge."""
    st.markdown(status_badge_html(label, online=online, neutral=neutral), unsafe_allow_html=True)


def render_simulated_weather_banner(reason: str = "") -> None:
    """Render persistent amber-bordered notice when simulated weather fallback is active."""
    detail = f" ({reason})" if reason else ""
    st.markdown(
        f"""
        <div class="ember-fallback-banner">
          <strong>Simulated weather data in use</strong>{html.escape(detail)} —
          Open-Meteo per-cell reanalysis parquets are unavailable locally. Displayed weather fields are tagged accordingly.
        </div>
        """,
        unsafe_allow_html=True,
    )
