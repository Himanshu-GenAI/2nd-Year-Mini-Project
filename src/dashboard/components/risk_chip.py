"""Accessible risk severity chip combining symbol, text label, and semantic color."""

from __future__ import annotations

import html

import streamlit as st

from src.dashboard.state import get_appearance
from src.dashboard.theme import RiskBand, get_theme


def risk_chip_html(band: RiskBand, probability: float | None = None) -> str:
    """Return HTML pill chip for a risk band (semantic risk colors, never blue)."""
    meta_map = get_theme(get_appearance())["risk_band_meta"]
    meta = meta_map.get(band, meta_map["Low"])
    pct = f" · {probability:.1%}" if probability is not None else ""
    text = f"{meta['icon']} {band}{pct}"
    txt_col = meta.get("text_color", meta["color"])
    return (
        f'<span class="ember-chip" style="'
        f"color:{txt_col};"
        f"background:{meta['bg']};"
        f"border-color:{meta['border']};"
        f'">{html.escape(text)}</span>'
    )


def render_risk_chip(band: RiskBand, probability: float | None = None) -> None:
    """Render an accessible risk chip."""
    st.markdown(risk_chip_html(band, probability=probability), unsafe_allow_html=True)
