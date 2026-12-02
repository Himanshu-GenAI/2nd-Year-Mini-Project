"""Accessible risk severity chip combining symbol, text label, and color."""

from __future__ import annotations

import html

import streamlit as st

from src.dashboard.theme import RISK_BAND_META, RiskBand


def risk_chip_html(band: RiskBand, probability: float | None = None) -> str:
    """Return HTML pill chip for a risk band (never conveys risk by color alone)."""
    meta = RISK_BAND_META.get(band, RISK_BAND_META["Low"])
    pct = f" · {probability:.1%}" if probability is not None else ""
    text = f"{meta['icon']} {band}{pct}"
    return (
        f'<span class="ember-chip" style="'
        f"color:{meta['color']};"
        f"background:{meta['bg']};"
        f"border-color:{meta['border']};"
        f'">{html.escape(text)}</span>'
    )


def render_risk_chip(band: RiskBand, probability: float | None = None) -> None:
    """Render an accessible risk chip."""
    st.markdown(risk_chip_html(band, probability=probability), unsafe_allow_html=True)
