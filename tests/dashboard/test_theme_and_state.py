"""Tests for EMBER theme tokens, risk_band boundaries, and state helpers."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import streamlit as st

from src.dashboard.components.kpi_card import render_telemetry_strip
from src.dashboard.state import (
    DEFAULT_STATE,
    NAV_PAGE_NAMES,
    append_report_history,
    get_appearance,
    init_state,
    set_appearance,
    set_page,
    set_selected_cell,
)
from src.dashboard.styles import build_ember_css
from src.dashboard.theme import DARK_PALETTE, LIGHT_PALETTE, PALETTE, THRESHOLDS, get_theme, risk_band


def test_risk_band_frozen_boundaries():
    p90 = THRESHOLDS["p90"]
    p97 = THRESHOLDS["p97"]
    p995 = THRESHOLDS["p99_5"]

    assert risk_band(0.0) == "Low"
    assert risk_band(p90 - 1e-6) == "Low"
    assert risk_band(p90) == "Moderate"
    assert risk_band(p97 - 1e-6) == "Moderate"
    assert risk_band(p97) == "High"
    assert risk_band(p995 - 1e-6) == "High"
    assert risk_band(p995) == "Extreme"
    assert risk_band(1.0) == "Extreme"


def test_risk_band_rejects_invalid_probabilities():
    for bad in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError):
            risk_band(bad)


def test_no_hex_literals_outside_theme():
    dashboard_dir = Path(__file__).resolve().parents[2] / "src" / "dashboard"
    hex_re = re.compile(r"#[0-9A-Fa-f]{6}\b|#[0-9A-Fa-f]{3}\b")
    offenders = []
    for py_file in dashboard_dir.rglob("*.py"):
        if py_file.name == "theme.py":
            continue
        text = py_file.read_text(encoding="utf-8")
        matches = hex_re.findall(text)
        if matches:
            offenders.append((str(py_file), matches))
    assert not offenders, f"Found forbidden hex literals outside theme.py: {offenders}"


def test_css_uses_palette_tokens():
    css = build_ember_css()
    assert PALETTE.background in css
    assert PALETTE.accent in css
    assert "prefers-reduced-motion" in css


def test_state_defaults_and_mutations():
    st.session_state.clear()
    init_state()
    for key in DEFAULT_STATE:
        assert key in st.session_state

    set_page(NAV_PAGE_NAMES[1])
    assert st.session_state["current_page"] == "Geospatial Intelligence"

    set_selected_cell("r30c24")
    assert st.session_state["selected_cell_id"] == "r30c24"

    append_report_history({"title": "Briefing 1"})
    assert len(st.session_state["report_history"]) == 1


def test_telemetry_strip_handles_empty_and_populated(monkeypatch):
    rendered: list[str] = []
    monkeypatch.setattr(st, "markdown", lambda body, **kwargs: rendered.append(body))
    render_telemetry_strip([])
    assert rendered == []

    render_telemetry_strip([{"label": "Cells", "value": "1,167", "caption": "0.5° mesh"}])
    assert len(rendered) == 1
    assert "ember-telemetry-strip" in rendered[0]
    assert "1,167" in rendered[0]


def test_appearance_switching_and_adaptive_css():
    st.session_state.clear()
    init_state()
    assert get_appearance() == "light"
    assert get_theme("light")["palette"] == LIGHT_PALETTE
    assert get_theme("dark")["palette"] == DARK_PALETTE

    set_appearance("dark")
    assert get_appearance() == "dark"
    dark_css = build_ember_css("dark")
    assert DARK_PALETTE.background in dark_css
    assert "carto-darkmatter" == get_theme("dark")["map_style"]
    assert "carto-positron" == get_theme("light")["map_style"]


def test_electric_blue_and_semantic_tokens():
    assert LIGHT_PALETTE.background == "#F5F6F8"
    assert LIGHT_PALETTE.accent == "#3478F6"
    assert LIGHT_PALETTE.secondary_accent == "#55B8FF"
    assert DARK_PALETTE.background == "#16181D"
    assert DARK_PALETTE.accent == "#65A5FF"
    assert DARK_PALETTE.secondary_accent == "#69D1FF"
    for pal in (LIGHT_PALETTE, DARK_PALETTE):
        assert pal.risk_low == "#36B879"
        assert pal.risk_moderate == "#E9B44C"
        assert pal.risk_high == "#F28B45"
        assert pal.risk_extreme == "#E45454"


def test_map_basemap_resolution_and_state_filters():
    from src.dashboard.components.map_view import BASEMAP_CHOICES, resolve_map_style

    assert DEFAULT_STATE["prob_threshold"] == 0.0
    assert DEFAULT_STATE["basemap_choice"] == "Auto (Theme)"
    assert "OpenStreetMap" in BASEMAP_CHOICES
    assert resolve_map_style("Auto (Theme)", "light") == "carto-positron"
    assert resolve_map_style("Auto (Theme)", "dark") == "carto-darkmatter"
    assert resolve_map_style("OpenStreetMap", "light") == "open-street-map"
    assert resolve_map_style("No-Basemap Canvas", "dark") == "white-bg"


def test_reports_pdf_export_bytes():
    from src.dashboard.views.reports import markdown_to_pdf_bytes

    pdf_bytes = markdown_to_pdf_bytes(
        title="Briefing · 2024-05-15 (All India)",
        markdown_body="# Executive Summary\n\nPrimary 0.5-degree cells monitored.\n\n## Drivers\n\n- Dryness Index",
        metadata={"Date": "2024-05-15", "Horizon": "48h", "Audience": "Incident Commanders"},
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1024


def test_real_place_names_lookup():
    from src.dashboard.data_access import get_place_name, load_cell_place_map, load_grid_metadata

    pmap = load_cell_place_map()
    assert len(pmap) == 1167
    assert pmap["r41c07"] == "Jaisalmer"
    assert get_place_name("r41c07", state="Rajasthan", include_state=True) == "Jaisalmer, Rajasthan"
    grid_df, _ = load_grid_metadata()
    assert "place_name" in grid_df.columns
    assert not grid_df["place_name"].isna().any()
