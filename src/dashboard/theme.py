"""Single source of truth for EMBER design tokens, risk bands, and Plotly template."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import plotly.graph_objects as go
import plotly.io as pio
import yaml

RiskBand = Literal["Low", "Moderate", "High", "Extreme"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TIERS_FROZEN_PATH = PROJECT_ROOT / "configs" / "tiers_v1_frozen.yaml"

# Frozen 2023 validation percentile thresholds (configs/tiers_v1_frozen.yaml)
DEFAULT_THRESHOLDS: dict[str, float] = {
    "p90": 0.13395016193389903,
    "p97": 0.27392757177352917,
    "p99_5": 0.4696485477685901,
}


def load_frozen_thresholds(path: Path = TIERS_FROZEN_PATH) -> dict[str, float]:
    """Load frozen risk band thresholds from configs/tiers_v1_frozen.yaml."""
    if path.exists():
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            th = payload.get("thresholds", {})
            if {"p90", "p97", "p99_5"}.issubset(th.keys()):
                return {
                    "p90": float(th["p90"]),
                    "p97": float(th["p97"]),
                    "p99_5": float(th["p99_5"]),
                }
        except Exception:
            pass
    return dict(DEFAULT_THRESHOLDS)


THRESHOLDS = load_frozen_thresholds()


@dataclass(frozen=True)
class Palette:
    """EMBER dark-only color tokens (no other file may define hex literals)."""

    background: str = "#0E1013"
    sidebar: str = "#131519"
    surface: str = "#17191F"
    surface_elevated: str = "#1F222A"
    border: str = "#262932"
    text_primary: str = "#F5F5F7"
    text_secondary: str = "#A1A6B3"
    accent: str = "#FF6B35"
    risk_extreme: str = "#FF453A"
    risk_high: str = "#FF6B35"
    risk_moderate: str = "#F5A623"
    risk_low: str = "#38B86A"


PALETTE = Palette()


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a #RRGGBB hex token to an rgba() CSS/Plotly string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    a = max(0.0, min(1.0, float(alpha)))
    return f"rgba({r}, {g}, {b}, {a:.3f})"


# Derived tokens computed strictly from PALETTE
DERIVED = {
    "hover_overlay": hex_to_rgba(PALETTE.text_primary, 0.05),
    "active_overlay": hex_to_rgba(PALETTE.text_primary, 0.08),
    "focus_ring": hex_to_rgba(PALETTE.accent, 0.40),
    "accent_tint": hex_to_rgba(PALETTE.accent, 0.14),
    "hairline": hex_to_rgba(PALETTE.text_primary, 0.08),
    "hairline_soft": hex_to_rgba(PALETTE.text_primary, 0.05),
    "surface_subtle": hex_to_rgba(PALETTE.surface, 0.72),
    "text_muted": hex_to_rgba(PALETTE.text_secondary, 0.76),
    "grid_line": hex_to_rgba(PALETTE.text_primary, 0.06),
    "shap_positive": hex_to_rgba(PALETTE.accent, 0.90),
    "shap_negative": hex_to_rgba(PALETTE.text_secondary, 0.65),
    "transparent": hex_to_rgba(PALETTE.background, 0.0),
    "warning_banner_bg": hex_to_rgba(PALETTE.risk_moderate, 0.08),
    "warning_banner_border": hex_to_rgba(PALETTE.risk_moderate, 0.36),
}

RISK_BAND_ORDER: tuple[RiskBand, ...] = ("Low", "Moderate", "High", "Extreme")

RISK_BAND_META: dict[RiskBand, dict[str, str]] = {
    "Low": {
        "color": PALETTE.risk_low,
        "bg": hex_to_rgba(PALETTE.risk_low, 0.14),
        "border": hex_to_rgba(PALETTE.risk_low, 0.42),
        "icon": "○",
        "rule": f"< {THRESHOLDS['p90']:.3f} (< P90)",
    },
    "Moderate": {
        "color": PALETTE.risk_moderate,
        "bg": hex_to_rgba(PALETTE.risk_moderate, 0.14),
        "border": hex_to_rgba(PALETTE.risk_moderate, 0.42),
        "icon": "●",
        "rule": f"{THRESHOLDS['p90']:.3f}–{THRESHOLDS['p97']:.3f} (P90–P97)",
    },
    "High": {
        "color": PALETTE.risk_high,
        "bg": hex_to_rgba(PALETTE.risk_high, 0.15),
        "border": hex_to_rgba(PALETTE.risk_high, 0.45),
        "icon": "▲",
        "rule": f"{THRESHOLDS['p97']:.3f}–{THRESHOLDS['p99_5']:.3f} (P97–P99.5)",
    },
    "Extreme": {
        "color": PALETTE.risk_extreme,
        "bg": hex_to_rgba(PALETTE.risk_extreme, 0.16),
        "border": hex_to_rgba(PALETTE.risk_extreme, 0.48),
        "icon": "◆",
        "rule": f">= {THRESHOLDS['p99_5']:.3f} (>= P99.5 / Critical)",
    },
}

FONT_STACK = (
    "-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text', "
    "'Inter', 'Segoe UI', Roboto, sans-serif"
)
MONO_STACK = "'SF Mono', 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

SEQUENTIAL_RISK_SCALE = [
    [0.0, PALETTE.surface_elevated],
    [0.35, PALETTE.risk_moderate],
    [0.70, PALETTE.risk_high],
    [1.0, PALETTE.risk_extreme],
]


def risk_band(probability: float) -> RiskBand:
    """Classify ignition probability [0, 1] into Low | Moderate | High | Extreme.

    Uses frozen 2023 validation percentiles from configs/tiers_v1_frozen.yaml
    (mapping frozen 'Critical' >= P99.5 to 'Extreme' per EMBER UI spec).
    """
    p = float(probability)
    if p != p or p < 0.0 or p > 1.0:
        raise ValueError(f"Probability must be within [0, 1], got {probability!r}")
    if p >= THRESHOLDS["p99_5"]:
        return "Extreme"
    if p >= THRESHOLDS["p97"]:
        return "High"
    if p >= THRESHOLDS["p90"]:
        return "Moderate"
    return "Low"


def register_ember_plotly_template() -> str:
    """Register and return the 'ember_dark' Plotly template."""
    template = go.layout.Template(
        layout=go.Layout(
            paper_bgcolor=DERIVED["transparent"],
            plot_bgcolor=DERIVED["transparent"],
            font=dict(family=FONT_STACK, size=12, color=PALETTE.text_primary),
            colorway=[
                PALETTE.risk_low,
                PALETTE.risk_moderate,
                PALETTE.risk_high,
                PALETTE.risk_extreme,
                PALETTE.text_secondary,
            ],
            xaxis=dict(
                automargin=True,
                showgrid=False,
                linecolor=DERIVED["hairline"],
                tickcolor=DERIVED["hairline"],
                zeroline=False,
                tickfont=dict(color=PALETTE.text_secondary, size=11),
                title=dict(font=dict(color=PALETTE.text_secondary, size=12), standoff=10),
            ),
            yaxis=dict(
                automargin=True,
                gridcolor=DERIVED["grid_line"],
                linecolor=DERIVED["hairline"],
                tickcolor=DERIVED["hairline"],
                zeroline=False,
                tickfont=dict(color=PALETTE.text_secondary, size=11),
                title=dict(font=dict(color=PALETTE.text_secondary, size=12), standoff=10),
            ),
            hoverlabel=dict(
                bgcolor=PALETTE.surface_elevated,
                bordercolor=PALETTE.border,
                font=dict(family=FONT_STACK, size=12, color=PALETTE.text_primary),
            ),
            legend=dict(
                bgcolor=DERIVED["transparent"],
                font=dict(color=PALETTE.text_secondary, size=11),
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0.0,
            ),
            margin=dict(l=56, r=20, t=28, b=48),
        )
    )
    pio.templates["ember_dark"] = template
    pio.templates.default = "ember_dark"
    return "ember_dark"


def plotly_config(allow_zoom: bool = True) -> dict[str, Any]:
    """Standard Plotly display config hiding chart chrome except essential zoom/reset."""
    if allow_zoom:
        return {
            "displaylogo": False,
            "modeBarButtonsToRemove": [
                "pan2d",
                "select2d",
                "lasso2d",
                "autoScale2d",
                "hoverClosestCartesian",
                "hoverCompareCartesian",
                "toggleSpikelines",
                "toImage",
            ],
        }
    return {"displayModeBar": False, "displaylogo": False}
