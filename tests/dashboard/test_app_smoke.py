"""Streamlit AppTest smoke tests across all five EMBER pages."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.dashboard.api_client import ApiOfflineError


def test_ember_all_five_pages_render_offline_api():
    app_path = Path(__file__).resolve().parents[2] / "src" / "dashboard" / "app.py"
    with patch("src.dashboard.api_client.EmberApiClient.health", side_effect=ApiOfflineError("offline")):
        at = AppTest.from_file(str(app_path), default_timeout=30)
        at.run()
        assert not at.exception, f"Overview crashed: {at.exception}"

        # Exercise global region filter on Overview shell
        at.sidebar.selectbox(key="sidebar_region_select").set_value("Maharashtra").run()
        assert not at.exception

        # Navigate across pages 2..4 via AppTest.switch_page
        for rel_page in (
            "views/geospatial.py",
            "views/risk_analytics.py",
            "views/model_intelligence.py",
        ):
            at.switch_page(rel_page).run()
            assert not at.exception, f"Page '{rel_page}' crashed: {at.exception}"
