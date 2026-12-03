"""Single source of truth for EMBER Light/Dark Liquid Glass design tokens & Plotly templates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import plotly.graph_objects as go
import plotly.io as pio
import yaml

RiskBand = Literal["Low", "Moderate", "High", "Extreme"]
AppearanceMode = Literal["light", "dark"]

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
    """Semantic palette tokens for EMBER (no hex literals permitted outside theme.py)."""

    background: str
    sidebar: str
    surface: str
    surface_elevated: str
    border: str
    text_primary: str
    text_secondary: str
    accent: str
    accent_text: str
    risk_extreme: str
    risk_high: str
    risk_moderate: str
    risk_low: str
    shadow_base: str


LIGHT_PALETTE = Palette(
    background="#F4F5F7",
    sidebar="#FFFFFF",
    surface="#FFFFFF",
    surface_elevated="#FFFFFF",
    border="#D6DAE2",
    text_primary="#202124",
    text_secondary="#5D626D",
    accent="#FF754F",
    accent_text="#C84620",
    risk_extreme="#D93025",
    risk_high="#DF5B26",
    risk_moderate="#AD7408",
    risk_low="#1D8348",
    shadow_base="#0F172A",
)

DARK_PALETTE = Palette(
    background="#14161A",
    sidebar="#1A1D24",
    surface="#1C1F26",
    surface_elevated="#242832",
    border="#2E3340",
    text_primary="#F5F5F7",
    text_secondary="#A1A6B3",
    accent="#FF754F",
    accent_text="#FF8A68",
    risk_extreme="#FF453A",
    risk_high="#FF754F",
    risk_moderate="#F5A623",
    risk_low="#38B86A",
    shadow_base="#000000",
)

# Default appearance is Light per Liquid Glass specification
PALETTE = LIGHT_PALETTE


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a #RRGGBB hex token to an rgba() CSS/Plotly string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    a = max(0.0, min(1.0, float(alpha)))
    return f"rgba({r}, {g}, {b}, {a:.3f})"


RISK_BAND_ORDER: tuple[RiskBand, ...] = ("Low", "Moderate", "High", "Extreme")

FONT_STACK = (
    "-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text', "
    "'Inter', 'Segoe UI', Roboto, sans-serif"
)
MONO_STACK = "'SF Mono', 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"


def build_risk_band_meta(pal: Palette) -> dict[RiskBand, dict[str, str]]:
    """Build accessible risk band metadata (symbol + contrast-safe color/bg) for a palette."""
    return {
        "Low": {
            "color": pal.risk_low,
            "bg": hex_to_rgba(pal.risk_low, 0.12),
            "border": hex_to_rgba(pal.risk_low, 0.35),
            "icon": "○",
            "rule": f"< {THRESHOLDS['p90']:.3f} (< P90)",
        },
        "Moderate": {
            "color": pal.risk_moderate,
            "bg": hex_to_rgba(pal.risk_moderate, 0.13),
            "border": hex_to_rgba(pal.risk_moderate, 0.36),
            "icon": "●",
            "rule": f"{THRESHOLDS['p90']:.3f}–{THRESHOLDS['p97']:.3f} (P90–P97)",
        },
        "High": {
            "color": pal.risk_high,
            "bg": hex_to_rgba(pal.risk_high, 0.14),
            "border": hex_to_rgba(pal.risk_high, 0.38),
            "icon": "▲",
            "rule": f"{THRESHOLDS['p97']:.3f}–{THRESHOLDS['p99_5']:.3f} (P97–P99.5)",
        },
        "Extreme": {
            "color": pal.risk_extreme,
            "bg": hex_to_rgba(pal.risk_extreme, 0.14),
            "border": hex_to_rgba(pal.risk_extreme, 0.40),
            "icon": "◆",
            "rule": f">= {THRESHOLDS['p99_5']:.3f} (>= P99.5 / Critical)",
        },
    }


def get_theme(appearance: str = "light") -> dict[str, Any]:
    """Return full Liquid Glass token bundle for 'light' (default) or 'dark'."""
    is_dark = str(appearance).lower() == "dark"
    pal = DARK_PALETTE if is_dark else LIGHT_PALETTE

    if is_dark:
        glass_sidebar = hex_to_rgba(pal.sidebar, 0.74)
        glass_surface = hex_to_rgba(pal.surface, 0.76)
        glass_elevated = hex_to_rgba(pal.surface_elevated, 0.84)
        glass_border = hex_to_rgba(pal.text_primary, 0.12)
        glass_specular = hex_to_rgba(pal.text_primary, 0.08)
        hairline = hex_to_rgba(pal.text_primary, 0.09)
        hairline_soft = hex_to_rgba(pal.text_primary, 0.05)
        grid_line = hex_to_rgba(pal.text_primary, 0.07)
        hover_overlay = hex_to_rgba(pal.text_primary, 0.06)
        active_overlay = hex_to_rgba(pal.text_primary, 0.10)
        glass_shadow = (
            f"0 12px 34px {hex_to_rgba(pal.shadow_base, 0.36)}, "
            f"0 1px 2px {hex_to_rgba(pal.shadow_base, 0.24)}"
        )
        ambient_glow = hex_to_rgba(pal.accent, 0.07)
        button_primary_fg = "#FFFFFF"
        map_style = "carto-darkmatter"
        template_name = "ember_dark"
    else:
        glass_sidebar = hex_to_rgba(pal.sidebar, 0.68)
        glass_surface = hex_to_rgba(pal.surface, 0.68)
        glass_elevated = hex_to_rgba(pal.surface_elevated, 0.82)
        glass_border = hex_to_rgba(pal.surface, 0.65)
        glass_specular = hex_to_rgba(pal.surface, 0.92)
        hairline = hex_to_rgba(pal.text_primary, 0.08)
        hairline_soft = hex_to_rgba(pal.text_primary, 0.05)
        grid_line = hex_to_rgba(pal.text_primary, 0.06)
        hover_overlay = hex_to_rgba(pal.text_primary, 0.045)
        active_overlay = hex_to_rgba(pal.text_primary, 0.075)
        glass_shadow = (
            f"0 10px 30px {hex_to_rgba(pal.shadow_base, 0.06)}, "
            f"0 1px 3px {hex_to_rgba(pal.shadow_base, 0.04)}"
        )
        ambient_glow = hex_to_rgba(pal.accent, 0.055)
        button_primary_fg = "#FFFFFF"
        map_style = "carto-positron"
        template_name = "ember_light"

    seq_scale = [
        [0.0, pal.border if not is_dark else pal.surface_elevated],
        [0.35, pal.risk_moderate],
        [0.70, pal.risk_high],
        [1.0, pal.risk_extreme],
    ]

    return {
        "mode": "dark" if is_dark else "light",
        "is_dark": is_dark,
        "palette": pal,
        "glass_sidebar": glass_sidebar,
        "glass_surface": glass_surface,
        "glass_elevated": glass_elevated,
        "glass_border": glass_border,
        "glass_specular": glass_specular,
        "glass_shadow": glass_shadow,
        "ambient_glow": ambient_glow,
        "hairline": hairline,
        "hairline_soft": hairline_soft,
        "grid_line": grid_line,
        "hover_overlay": hover_overlay,
        "active_overlay": active_overlay,
        "focus_ring": hex_to_rgba(pal.accent, 0.38),
        "accent_tint": hex_to_rgba(pal.accent, 0.12),
        "button_primary_fg": button_primary_fg,
        "shap_positive": hex_to_rgba(pal.accent, 0.90),
        "shap_negative": hex_to_rgba(pal.text_secondary, 0.65),
        "transparent": hex_to_rgba(pal.background, 0.0),
        "warning_banner_bg": hex_to_rgba(pal.risk_moderate, 0.09),
        "warning_banner_border": hex_to_rgba(pal.risk_moderate, 0.35),
        "text_muted": hex_to_rgba(pal.text_secondary, 0.78),
        "map_style": map_style,
        "plotly_template": template_name,
        "sequential_scale": seq_scale,
        "risk_band_meta": build_risk_band_meta(pal),
    }


_DEFAULT_LIGHT = get_theme("light")

# Backwards-compatible module constants mapped to default Light theme
DERIVED = {
    "hover_overlay": _DEFAULT_LIGHT["hover_overlay"],
    "active_overlay": _DEFAULT_LIGHT["active_overlay"],
    "focus_ring": _DEFAULT_LIGHT["focus_ring"],
    "accent_tint": _DEFAULT_LIGHT["accent_tint"],
    "hairline": _DEFAULT_LIGHT["hairline"],
    "hairline_soft": _DEFAULT_LIGHT["hairline_soft"],
    "grid_line": _DEFAULT_LIGHT["grid_line"],
    "shap_positive": _DEFAULT_LIGHT["shap_positive"],
    "shap_negative": _DEFAULT_LIGHT["shap_negative"],
    "transparent": _DEFAULT_LIGHT["transparent"],
    "warning_banner_bg": _DEFAULT_LIGHT["warning_banner_bg"],
    "warning_banner_border": _DEFAULT_LIGHT["warning_banner_border"],
    "text_muted": _DEFAULT_LIGHT["text_muted"],
}
RISK_BAND_META = _DEFAULT_LIGHT["risk_band_meta"]
SEQUENTIAL_RISK_SCALE = _DEFAULT_LIGHT["sequential_scale"]


def risk_band(probability: float) -> RiskBand:
    """Classify ignition probability [0, 1] into Low | Moderate | High | Extreme."""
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


def register_ember_plotly_template(appearance: str = "light") -> str:
    """Register and activate adaptive 'ember_light' or 'ember_dark' Plotly template."""
    th = get_theme(appearance)
    pal: Palette = th["palette"]
    template = go.layout.Template(
        layout=go.Layout(
            paper_bgcolor=th["transparent"],
            plot_bgcolor=th["transparent"],
            font=dict(family=FONT_STACK, size=12, color=pal.text_primary),
            colorway=[
                pal.risk_low,
                pal.risk_moderate,
                pal.risk_high,
                pal.risk_extreme,
                pal.text_secondary,
            ],
            xaxis=dict(
                automargin=True,
                showgrid=False,
                linecolor=th["hairline"],
                tickcolor=th["hairline"],
                zeroline=False,
                tickfont=dict(color=pal.text_secondary, size=11),
                title=dict(font=dict(color=pal.text_secondary, size=12), standoff=10),
            ),
            yaxis=dict(
                automargin=True,
                gridcolor=th["grid_line"],
                linecolor=th["hairline"],
                tickcolor=th["hairline"],
                zeroline=False,
                tickfont=dict(color=pal.text_secondary, size=11),
                title=dict(font=dict(color=pal.text_secondary, size=12), standoff=10),
            ),
            hoverlabel=dict(
                bgcolor=pal.surface_elevated,
                bordercolor=pal.border,
                font=dict(family=FONT_STACK, size=12, color=pal.text_primary),
            ),
            legend=dict(
                bgcolor=th["transparent"],
                font=dict(color=pal.text_secondary, size=11),
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0.0,
            ),
            margin=dict(l=54, r=20, t=24, b=46),
        )
    )
    tname = th["plotly_template"]
    pio.templates[tname] = template
    pio.templates.default = tname
    return tname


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
