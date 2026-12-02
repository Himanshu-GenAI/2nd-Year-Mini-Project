"""EMBER — Wildfire Risk Early Warning & Forecasting Dashboard (Streamlit Entrypoint)."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st  # noqa: E402

from src.dashboard.components.status_badge import status_badge_html  # noqa: E402
from src.dashboard.data_access import (  # noqa: E402
    check_api_health_status,
    load_forecast_for_date,
    load_grid_metadata,
    load_model_intelligence_artifacts,
)
from src.dashboard.state import SUPPORTED_HORIZONS, clear_all_caches, init_state  # noqa: E402
from src.dashboard.styles import build_ember_css  # noqa: E402
from src.dashboard.theme import PALETTE  # noqa: E402

_EMBER_LOGO_SVG = (
    f'<svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">'
    f'<path d="M12.5 2C12.5 2 18 7.1 18 12.6C18 16.7 15.1 20.1 11.2 21C11.9 19.6 12.2 18.2 11.8 16.9C11.3 15.4 10 14.3 10 14.3C10 14.3 9.2 15.8 8.3 16.5C7.1 15.4 6.5 13.8 6.5 12.1C6.5 8.5 9.3 5.2 12.5 2Z" fill="{PALETTE.accent}"/>'
    f"</svg>"
)


def main() -> None:
    """Configure EMBER shell, multipage navigation, sidebar controls, and active page."""
    st.set_page_config(
        page_title="EMBER",
        layout="wide",
        initial_sidebar_state="auto",
    )
    init_state()
    st.markdown(build_ember_css(), unsafe_allow_html=True)

    pages = [
        st.Page("views/overview.py", title="Overview", url_path="overview", default=True),
        st.Page("views/geospatial.py", title="Geospatial Intelligence", url_path="geospatial"),
        st.Page("views/risk_analytics.py", title="Risk Analytics", url_path="risk-analytics"),
        st.Page("views/model_intelligence.py", title="Model Intelligence", url_path="model-intelligence"),
        st.Page("views/reports.py", title="Intelligence Reports", url_path="reports"),
    ]
    active_page = st.navigation(pages, position="hidden")

    grid_df, _ = load_grid_metadata()
    states_list = ["All States"] + (
        sorted(grid_df["state"].dropna().astype(str).unique().tolist())
        if (not grid_df.empty and "state" in grid_df.columns)
        else []
    )
    model_art = load_model_intelligence_artifacts()
    frozen_version = str(model_art.get("frozen_model", {}).get("model_version", "v1_tuned_20261121"))

    with st.sidebar:
        st.markdown(
            f'<div style="padding:4px 0 16px 0;border-bottom:1px solid {PALETTE.border};margin-bottom:14px;">'
            f'<div style="display:flex;align-items:center;gap:8px;">{_EMBER_LOGO_SVG}'
            f'<span style="font-size:1.25rem;font-weight:700;letter-spacing:0.04em;color:{PALETTE.text_primary};">EMBER</span></div>'
            f'<div class="ember-caption" style="margin-top:4px;">Wildfire risk early warning and forecasting.</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        # Five primary navigation items in exact specified order
        for idx, page_obj in enumerate(pages):
            is_active = active_page == page_obj
            if st.button(
                page_obj.title,
                key=f"sidebar_nav_{idx}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.switch_page(page_obj)

        st.markdown(
            f'<div style="border-top:1px solid {PALETTE.border};margin:16px 0 14px 0;"></div>',
            unsafe_allow_html=True,
        )

        # Global Controls
        st.markdown('<div class="ember-caption" style="text-transform:uppercase;letter-spacing:0.06em;margin-bottom:8px;">Global Controls</div>', unsafe_allow_html=True)

        horizon = st.selectbox(
            "Forecast Horizon",
            options=list(SUPPORTED_HORIZONS),
            index=0,
            key="sidebar_horizon_select",
        )
        st.session_state["selected_horizon"] = horizon

        selected_dt = st.date_input(
            "Forecast Date",
            value=st.session_state["selected_date"],
            min_value=date(2015, 1, 3),
            max_value=date(2025, 12, 29),
            key="sidebar_date_input",
        )
        st.session_state["selected_date"] = selected_dt

        cur_region = st.session_state["region_filter"]
        reg_idx = states_list.index(cur_region) if cur_region in states_list else 0
        region = st.selectbox(
            "Region Filter",
            options=states_list,
            index=reg_idx,
            key="sidebar_region_select",
        )
        st.session_state["region_filter"] = region

        if st.button("Refresh data", key="sidebar_refresh_btn", width="stretch"):
            clear_all_caches()
            st.rerun()

        # System Status Block pinned at bottom of sidebar
        api_status = check_api_health_status()
        st.session_state["api_status"] = api_status
        forecast_probe = load_forecast_for_date(str(selected_dt), horizon, region)
        freshness = forecast_probe.get("freshness_date", "Not available")

        st.markdown(
            f"""
            <div style="margin-top:20px;padding:12px 14px;background:{PALETTE.surface};border:1px solid {PALETTE.border};border-radius:12px;">
              <div class="ember-caption" style="text-transform:uppercase;letter-spacing:0.06em;margin-bottom:8px;">System Status</div>
              <div style="margin-bottom:8px;">{status_badge_html(api_status['status_text'], online=api_status['online'])}</div>
              <div class="ember-caption ember-mono">Freshness: {freshness}</div>
              <div class="ember-caption ember-mono" style="margin-top:2px;">Model: {frozen_version}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    active_page.run()


if __name__ == "__main__":
    main()
