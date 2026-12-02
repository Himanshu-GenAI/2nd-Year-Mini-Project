"""Dimensioned skeleton placeholder blocks for loading states."""

from __future__ import annotations

import streamlit as st


def render_skeleton_block(height_px: int = 160, label: str = "Loading...") -> None:
    """Render a static dark skeleton placeholder matching target component height."""
    st.markdown(
        f"""
        <div class="ember-skeleton" style="height:{int(height_px)}px;display:flex;align-items:center;justify-content:center;">
          <span class="ember-caption">{label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_skeleton_row(count: int = 4) -> None:
    """Render a row of KPI card skeletons."""
    cols = st.columns(count, gap="medium")
    for col in cols:
        with col:
            render_skeleton_block(height_px=112, label="Loading metric...")
