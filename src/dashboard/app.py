"""EMBER: Wildfire Risk Early Warning & Forecasting Dashboard (Streamlit Entrypoint)."""

from __future__ import annotations

import html
import os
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
from src.dashboard.glass_fx import (  # noqa: E402
    liquid_glass_svg_defs_html,
    render_liquid_glass_runtime,
)
from src.dashboard.state import (  # noqa: E402
    SUPPORTED_HORIZONS,
    clear_all_caches,
    init_state,
)
from src.dashboard.styles import build_ember_css  # noqa: E402
from src.dashboard.theme import get_theme  # noqa: E402


def _ember_logo_svg(primary_blue: str, cool_cyan: str) -> str:
    """Return custom EMBER spatial emblem rendered in electric blue and cool cyan."""
    return (
        f'<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">'
        f'<circle cx="12" cy="12" r="10.2" stroke="{primary_blue}" stroke-width="1.4" stroke-opacity="0.35"/>'
        f'<path d="M12.4 3.4C12.4 3.4 17.2 7.8 17.2 12.6C17.2 16.0 14.7 18.8 11.4 19.6C12.0 18.4 12.2 17.2 11.9 16.1C11.4 14.8 10.3 13.8 10.3 13.8C10.3 13.8 9.6 15.1 8.8 15.7C7.8 14.7 7.2 13.4 7.2 12.0C7.2 8.9 9.7 6.1 12.4 3.4Z" fill="{primary_blue}"/>'
        f'<circle cx="12" cy="14.5" r="2.1" fill="{cool_cyan}"/>'
        f"</svg>"
    )


def main() -> None:
    """Configure EMBER Bold Liquid Glass shell, multipage navigation, sidebar & active view."""
    st.set_page_config(
        page_title="EMBER: Wildfire Intelligence",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    st.session_state["appearance"] = "light"
    appearance = "light"
    th = get_theme(appearance)
    pal = th["palette"]

    st.markdown(build_ember_css(appearance) + liquid_glass_svg_defs_html(), unsafe_allow_html=True)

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
    frozen_version = str(
        model_art.get("frozen_model", {}).get("model_version")
        or model_art.get("test_lock", {}).get("model_version")
        or "Not available"
    )

    with st.sidebar:
        landing_url = os.getenv("EMBER_LANDING_URL", "http://localhost:3000").strip() or "http://localhost:3000"
        st.markdown(
            f'<div style="padding:2px 4px 14px 4px;border-bottom:1px solid {th["hairline"]};margin-bottom:12px;">'
            f'<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">'
            f'<div style="display:flex;align-items:center;gap:9px;">{_ember_logo_svg(pal.accent, pal.secondary_accent)}'
            f'<span style="font-size:1.12rem;font-weight:700;letter-spacing:0.06em;color:{pal.text_primary};">EMBER</span></div>'
            f'<a href="{html.escape(landing_url)}" target="_self" '
            f'style="font-size:0.72rem;font-weight:600;color:{pal.accent};text-decoration:none;'
            f'padding:4px 9px;border-radius:999px;border:1px solid {th["hairline"]};'
            f'background:{pal.surface_elevated};white-space:nowrap;">← Overview</a>'
            f"</div>"
            f'<div class="ember-caption" style="margin-top:4px;font-size:0.72rem;letter-spacing:0.06em;font-weight:600;color:{pal.text_secondary};">WILDFIRE INTELLIGENCE</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="ember-eyebrow" style="padding:0 8px 6px 8px;">Navigation</div>',
            unsafe_allow_html=True,
        )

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
            f'<div style="border-top:1px solid {th["hairline"]};margin:14px 4px 12px 4px;"></div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="ember-eyebrow" style="padding:0 4px 8px 4px;">Forecast Scope</div>',
            unsafe_allow_html=True,
        )

        horizon = st.selectbox(
            "Forecast Horizon",
            options=list(SUPPORTED_HORIZONS),
            index=0,
            key="sidebar_horizon_select",
        )
        st.session_state["selected_horizon"] = horizon

        if "_pending_date_sync" in st.session_state:
            sync_dt = st.session_state.pop("_pending_date_sync")
            st.session_state["selected_date"] = sync_dt
            st.session_state["sidebar_date_input"] = sync_dt
            st.session_state["_prev_sidebar_date"] = sync_dt

        selected_dt = st.date_input(
            "Forecast Date",
            value=st.session_state["selected_date"],
            min_value=date(2015, 1, 3),
            max_value=date(2026, 12, 31),
            key="sidebar_date_input",
        )
        if st.session_state.get("_prev_sidebar_date") != selected_dt:
            st.session_state["_prev_sidebar_date"] = selected_dt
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

        api_status = check_api_health_status()
        st.session_state["api_status"] = api_status
        forecast_probe = load_forecast_for_date(str(selected_dt), horizon, region)
        freshness = str(forecast_probe.get("freshness_date", "Not available"))

        st.markdown(
            f'<div style="margin-top:14px;padding:12px 6px 0 6px;border-top:1px solid {th["hairline"]};">'
            f'<div style="margin-bottom:6px;">{status_badge_html(api_status["status_text"], online=api_status["online"])}</div>'
            f'<div class="ember-caption ember-mono" style="font-size:0.72rem;">Freshness: {html.escape(freshness)}</div>'
            f'<div class="ember-caption ember-mono" style="font-size:0.72rem;margin-top:2px;">Model: {html.escape(frozen_version)}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        render_liquid_glass_runtime()

    active_page.run()


if __name__ == "__main__":
    main()
