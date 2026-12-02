"""Centralized Streamlit session state schema and cache management."""

from __future__ import annotations

from datetime import date
from typing import Any

import streamlit as st

from src.dashboard.theme import RISK_BAND_ORDER

NAV_PAGE_NAMES: tuple[str, ...] = (
    "Overview",
    "Geospatial Intelligence",
    "Risk Analytics",
    "Model Intelligence",
    "Intelligence Reports",
)

SUPPORTED_HORIZONS: tuple[str, ...] = ("48h (t+1..t+2)",)

DEFAULT_STATE: dict[str, Any] = {
    "current_page": "Overview",
    "selected_horizon": "48h (t+1..t+2)",
    "selected_date": date(2023, 5, 15),
    "selected_cell_id": None,
    "region_filter": "All States",
    "band_filter": list(RISK_BAND_ORDER),
    "report_history": [],
    "api_status": {
        "online": False,
        "status_text": "Checking...",
        "model_loaded": False,
        "version": "Not available",
        "model_summary": {},
    },
}


def init_state() -> None:
    """Initialize all canonical session_state keys exactly once."""
    for key, default_val in DEFAULT_STATE.items():
        if key not in st.session_state:
            if isinstance(default_val, list):
                st.session_state[key] = list(default_val)
            elif isinstance(default_val, dict):
                st.session_state[key] = dict(default_val)
            else:
                st.session_state[key] = default_val


def set_page(page_name: str) -> None:
    """Update active navigation page if valid."""
    if page_name in NAV_PAGE_NAMES:
        st.session_state["current_page"] = page_name


def set_selected_cell(cell_id: str | None) -> None:
    """Update selected grid cell id in shared session state."""
    st.session_state["selected_cell_id"] = cell_id


def append_report_history(entry: dict[str, Any]) -> None:
    """Prepend a generated briefing record to session report history."""
    history = list(st.session_state.get("report_history", []))
    history.insert(0, entry)
    st.session_state["report_history"] = history[:20]


def clear_all_caches() -> None:
    """Clear Streamlit data and resource caches for manual data refresh."""
    st.cache_data.clear()
    st.cache_resource.clear()
