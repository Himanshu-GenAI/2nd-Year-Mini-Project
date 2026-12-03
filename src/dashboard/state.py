"""Centralized Streamlit session state, appearance detection/persistence & cache helpers."""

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
    "appearance": "light",
    "selected_horizon": "48h (t+1..t+2)",
    "selected_date": date(2023, 5, 15),
    "selected_cell_id": None,
    "region_filter": "All States",
    "band_filter": list(RISK_BAND_ORDER),
    "prob_threshold": 0.0,
    "basemap_choice": "Auto (Theme)",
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
    """Initialize all canonical session_state keys and detect/restore appearance."""
    from src.dashboard.data_access import get_default_live_date

    for key, default_val in DEFAULT_STATE.items():
        if key not in st.session_state:
            if key == "selected_date":
                st.session_state[key] = get_default_live_date()
            elif isinstance(default_val, list):
                st.session_state[key] = list(default_val)
            elif isinstance(default_val, dict):
                st.session_state[key] = dict(default_val)
            else:
                st.session_state[key] = default_val

    # Restore manual query-param choice if provided, else keep Light default (or OS system hint)
    if not st.session_state.get("appearance_user_set"):
        try:
            qp_theme = st.query_params.get("theme")
            if qp_theme in ("light", "dark"):
                st.session_state["appearance"] = qp_theme
                st.session_state["appearance_user_set"] = True
            elif hasattr(st, "context") and hasattr(st.context, "theme"):
                ctx_type = getattr(st.context.theme, "type", None)
                if ctx_type == "dark":
                    st.session_state["appearance"] = "dark"
        except Exception:
            pass


def get_appearance() -> str:
    """Return active appearance mode ('light' default or 'dark')."""
    val = str(st.session_state.get("appearance", "light")).lower()
    return "dark" if val == "dark" else "light"


def set_appearance(mode: str) -> None:
    """Persist selected appearance mode across navigation and browser reloads."""
    normalized = "dark" if str(mode).lower() == "dark" else "light"
    st.session_state["appearance"] = normalized
    st.session_state["appearance_user_set"] = True
    try:
        st.query_params["theme"] = normalized
    except Exception:
        pass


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
