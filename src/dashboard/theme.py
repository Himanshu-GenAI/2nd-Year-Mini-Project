"""Single source of truth for EMBER Electric Blue & Cyan Bold Liquid Glass design tokens."""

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
    text_muted: str
    accent: str
    secondary_accent: str
    accent_text: str
    risk_low: str
    risk_moderate: str
    risk_high: str
    risk_extreme: str
    shadow_base: str


LIGHT_PALETTE = Palette(
    background="#F5F6F8",
    sidebar="#FFFFFF",
    surface="#FFFFFF",
    surface_elevated="#FFFFFF",
    border="#D6DCE6",
    text_primary="#141821",
    text_secondary="#525C6E",
    text_muted="#5C6678",
    accent="#3478F6",
    secondary_accent="#55B8FF",
    accent_text="#2260D8",
    risk_low="#36B879",
    risk_moderate="#E9B44C",
    risk_high="#F28B45",
    risk_extreme="#E45454",
    shadow_base="#0D1117",
)

DARK_PALETTE = Palette(
    background="#16181D",
    sidebar="#1A1F29",
    surface="#1F2532",
    surface_elevated="#283040",
    border="#353E4F",
    text_primary="#F3F5F9",
    text_secondary="#A6B0C0",
    text_muted="#909BB0",
    accent="#65A5FF",
    secondary_accent="#69D1FF",
    accent_text="#7CB4FF",
    risk_low="#36B879",
    risk_moderate="#E9B44C",
    risk_high="#F28B45",
    risk_extreme="#E45454",
    shadow_base="#040507",
)

# Light mode is default for first-time visitors
PALETTE = LIGHT_PALETTE


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a #RRGGBB hex token to an rgba() CSS/Plotly string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    a = max(0.0, min(1.0, float(alpha)))
    return f"rgba({r}, {g}, {b}, {a:.3f})"


RISK_BAND_ORDER: tuple[RiskBand, ...] = ("Low", "Moderate", "High", "Extreme")

FONT_STACK = "-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text', 'Inter', sans-serif"
MONO_STACK = "'SF Mono', 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"


def build_risk_band_meta(pal: Palette, is_dark: bool = False) -> dict[RiskBand, dict[str, str]]:
    """Build accessible risk band metadata (symbol + color/bg) while keeping semantic hues consistent."""
    # Ensure text contrast >= 4.5:1 on light and dark translucent glass badges
    mod_txt = pal.risk_moderate if is_dark else "#8C5C00"
    low_txt = pal.risk_low if is_dark else "#1D8051"
    high_txt = pal.risk_high if is_dark else "#A84506"
    ext_txt = "#F47878" if is_dark else "#C53030"
    return {
        "Low": {
            "color": pal.risk_low,
            "text_color": low_txt,
            "bg": hex_to_rgba(pal.risk_low, 0.14),
            "border": hex_to_rgba(pal.risk_low, 0.36),
            "icon": "○",
            "rule": f"< {THRESHOLDS['p90']:.3f} (< P90)",
        },
        "Moderate": {
            "color": pal.risk_moderate,
            "text_color": mod_txt,
            "bg": hex_to_rgba(pal.risk_moderate, 0.16),
            "border": hex_to_rgba(pal.risk_moderate, 0.38),
            "icon": "●",
            "rule": f"{THRESHOLDS['p90']:.3f}–{THRESHOLDS['p97']:.3f} (P90–P97)",
        },
        "High": {
            "color": pal.risk_high,
            "text_color": high_txt,
            "bg": hex_to_rgba(pal.risk_high, 0.16),
            "border": hex_to_rgba(pal.risk_high, 0.40),
            "icon": "▲",
            "rule": f"{THRESHOLDS['p97']:.3f}–{THRESHOLDS['p99_5']:.3f} (P97–P99.5)",
        },
        "Extreme": {
            "color": pal.risk_extreme,
            "text_color": ext_txt,
            "bg": hex_to_rgba(pal.risk_extreme, 0.16),
            "border": hex_to_rgba(pal.risk_extreme, 0.42),
            "icon": "◆",
            "rule": f">= {THRESHOLDS['p99_5']:.3f} (>= P99.5 / Critical)",
        },
    }


def get_theme(appearance: str = "light") -> dict[str, Any]:
    """Return full 3-level Bold Liquid Glass token bundle for 'light' or 'dark'."""
    is_dark = str(appearance).lower() == "dark"
    pal = DARK_PALETTE if is_dark else LIGHT_PALETTE

    if is_dark:
        # 3+ Liquid Glass tiers with genuine see-through refraction & specular rim (Graphite Dark)
        glass_hud = hex_to_rgba("#141E30", 0.28)
        glass_legend = hex_to_rgba("#141E30", 0.32)
        glass_ambient = hex_to_rgba("#162032", 0.28)
        glass_primary = hex_to_rgba("#141E2E", 0.34)
        glass_sidebar = hex_to_rgba("#121A2A", 0.36)
        glass_elevated = hex_to_rgba("#182438", 0.42)
        glass_popover = hex_to_rgba("#141C2A", 0.84)
        glass_border = hex_to_rgba("#FFFFFF", 0.18)
        glass_edge_border = hex_to_rgba("#FFFFFF", 0.16)
        glass_elevated_border = hex_to_rgba("#FFFFFF", 0.24)
        glass_specular = hex_to_rgba("#DCEEFF", 0.38)
        glass_rim_hi = hex_to_rgba("#E4F2FF", 0.48)
        glass_rim_mid = hex_to_rgba("#FFFFFF", 0.06)
        glass_rim_blue = hex_to_rgba(pal.secondary_accent, 0.34)
        glass_spot = hex_to_rgba("#A8D4FF", 0.14)
        glass_sheen_top = hex_to_rgba("#D6E8FF", 0.14)
        glass_blue_reflect = hex_to_rgba(pal.accent, 0.13)
        glass_cyan_reflect = hex_to_rgba(pal.secondary_accent, 0.09)
        glass_blue_edge = hex_to_rgba(pal.accent, 0.26)
        glass_perimeter = hex_to_rgba("#FFFFFF", 0.12)
        hud_text_shadow = f"0 1px 3px {hex_to_rgba(pal.shadow_base, 0.82)}"
        accent_glow = hex_to_rgba(pal.accent, 0.18)
        cyan_glow = hex_to_rgba(pal.secondary_accent, 0.14)
        neutral_depth = hex_to_rgba("#384766", 0.34)
        env_mesh_dot = hex_to_rgba(pal.text_primary, 0.10)
        env_mesh_line = hex_to_rgba(pal.text_primary, 0.052)
        canvas_grid_line = hex_to_rgba(pal.text_primary, 0.052)
        canvas_grid_accent = hex_to_rgba(pal.secondary_accent, 0.16)
        env_orb_blue = hex_to_rgba(pal.accent, 0.28)
        env_orb_cyan = hex_to_rgba(pal.secondary_accent, 0.22)
        env_orb_slate = hex_to_rgba("#4A608A", 0.24)
        hairline = hex_to_rgba("#FFFFFF", 0.13)
        hairline_soft = hex_to_rgba("#FFFFFF", 0.07)
        grid_line = hex_to_rgba(pal.text_primary, 0.08)
        hover_overlay = hex_to_rgba("#FFFFFF", 0.08)
        active_overlay = hex_to_rgba(pal.accent, 0.18)
        ambient_shadow = (
            f"0 8px 24px {hex_to_rgba(pal.shadow_base, 0.32)}, "
            f"0 1px 3px {hex_to_rgba(pal.shadow_base, 0.22)}"
        )
        glass_shadow = (
            f"0 16px 40px {hex_to_rgba(pal.shadow_base, 0.44)}, "
            f"0 3px 10px {hex_to_rgba(pal.shadow_base, 0.28)}"
        )
        elevated_shadow = (
            f"0 24px 56px {hex_to_rgba(pal.shadow_base, 0.58)}, "
            f"0 6px 18px {hex_to_rgba(pal.shadow_base, 0.36)}"
        )
        map_style = "carto-darkmatter"
        template_name = "ember_dark"
    else:
        # 3+ Liquid Glass tiers with genuine see-through refraction & specular rim (Neutral Light)
        glass_hud = hex_to_rgba("#FFFFFF", 0.20)
        glass_legend = hex_to_rgba("#FFFFFF", 0.22)
        glass_ambient = hex_to_rgba("#FFFFFF", 0.22)
        glass_primary = hex_to_rgba("#FFFFFF", 0.26)
        glass_sidebar = hex_to_rgba("#FFFFFF", 0.28)
        glass_elevated = hex_to_rgba("#FFFFFF", 0.34)
        glass_popover = hex_to_rgba("#FFFFFF", 0.78)
        glass_border = hex_to_rgba("#FFFFFF", 0.68)
        glass_edge_border = hex_to_rgba("#FFFFFF", 0.64)
        glass_elevated_border = hex_to_rgba("#FFFFFF", 0.78)
        glass_specular = hex_to_rgba("#FFFFFF", 0.96)
        glass_rim_hi = hex_to_rgba("#FFFFFF", 0.96)
        glass_rim_mid = hex_to_rgba("#FFFFFF", 0.16)
        glass_rim_blue = hex_to_rgba(pal.accent, 0.34)
        glass_spot = hex_to_rgba("#FFFFFF", 0.30)
        glass_sheen_top = hex_to_rgba("#FFFFFF", 0.44)
        glass_blue_reflect = hex_to_rgba(pal.accent, 0.10)
        glass_cyan_reflect = hex_to_rgba(pal.secondary_accent, 0.08)
        glass_blue_edge = hex_to_rgba(pal.accent, 0.20)
        glass_perimeter = hex_to_rgba(pal.text_primary, 0.09)
        hud_text_shadow = f"0 1px 2px {hex_to_rgba('#FFFFFF', 0.75)}"
        accent_glow = hex_to_rgba(pal.accent, 0.14)
        cyan_glow = hex_to_rgba(pal.secondary_accent, 0.11)
        neutral_depth = hex_to_rgba(pal.text_secondary, 0.14)
        env_mesh_dot = hex_to_rgba(pal.text_primary, 0.10)
        env_mesh_line = hex_to_rgba(pal.text_primary, 0.056)
        canvas_grid_line = hex_to_rgba(pal.text_primary, 0.056)
        canvas_grid_accent = hex_to_rgba(pal.accent, 0.14)
        env_orb_blue = hex_to_rgba(pal.accent, 0.24)
        env_orb_cyan = hex_to_rgba(pal.secondary_accent, 0.20)
        env_orb_slate = hex_to_rgba("#6E80A0", 0.14)
        hairline = hex_to_rgba(pal.text_primary, 0.10)
        hairline_soft = hex_to_rgba(pal.text_primary, 0.055)
        grid_line = hex_to_rgba(pal.text_primary, 0.06)
        hover_overlay = hex_to_rgba(pal.text_primary, 0.055)
        active_overlay = hex_to_rgba(pal.accent, 0.14)
        ambient_shadow = (
            f"0 8px 22px {hex_to_rgba(pal.shadow_base, 0.06)}, "
            f"0 1px 4px {hex_to_rgba(pal.shadow_base, 0.04)}"
        )
        glass_shadow = (
            f"0 14px 36px {hex_to_rgba(pal.shadow_base, 0.095)}, "
            f"0 3px 9px {hex_to_rgba(pal.shadow_base, 0.055)}"
        )
        elevated_shadow = (
            f"0 22px 52px {hex_to_rgba(pal.shadow_base, 0.145)}, "
            f"0 6px 16px {hex_to_rgba(pal.shadow_base, 0.075)}"
        )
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
        "glass_hud": glass_hud,
        "glass_legend": glass_legend,
        "glass_ambient": glass_ambient,
        "glass_sidebar": glass_sidebar,
        "glass_primary": glass_primary,
        "glass_surface": glass_primary,
        "glass_elevated": glass_elevated,
        "glass_popover": glass_popover,
        "glass_border": glass_border,
        "glass_edge_border": glass_edge_border,
        "glass_elevated_border": glass_elevated_border,
        "glass_specular": glass_specular,
        "glass_rim_hi": glass_rim_hi,
        "glass_rim_mid": glass_rim_mid,
        "glass_rim_blue": glass_rim_blue,
        "glass_spot": glass_spot,
        "glass_sheen_top": glass_sheen_top,
        "glass_blue_reflect": glass_blue_reflect,
        "glass_cyan_reflect": glass_cyan_reflect,
        "glass_blue_edge": glass_blue_edge,
        "glass_perimeter": glass_perimeter,
        "hud_text_shadow": hud_text_shadow,
        "ambient_shadow": ambient_shadow,
        "glass_shadow": glass_shadow,
        "elevated_shadow": elevated_shadow,
        "accent_glow": accent_glow,
        "cyan_glow": cyan_glow,
        "neutral_depth": neutral_depth,
        "env_mesh_dot": env_mesh_dot,
        "env_mesh_line": env_mesh_line,
        "canvas_grid_line": canvas_grid_line,
        "canvas_grid_accent": canvas_grid_accent,
        "env_orb_blue": env_orb_blue,
        "env_orb_cyan": env_orb_cyan,
        "env_orb_slate": env_orb_slate,
        "hairline": hairline,
        "hairline_soft": hairline_soft,
        "grid_line": grid_line,
        "map_grid_line": hex_to_rgba("#FFFFFF", 0.28) if is_dark else hex_to_rgba("#FFFFFF", 0.55),
        "beacon_ring": DARK_PALETTE.background if is_dark else "#FFFFFF",
        "hover_overlay": hover_overlay,
        "active_overlay": active_overlay,
        "focus_ring": hex_to_rgba(pal.accent, 0.36),
        "accent_tint": hex_to_rgba(pal.accent, 0.13),
        "cyan_tint": hex_to_rgba(pal.secondary_accent, 0.14),
        "button_primary_fg": DARK_PALETTE.background if is_dark else "#FFFFFF",
        "button_primary_bg": (
            f"linear-gradient(135deg, {pal.accent}, {pal.secondary_accent})"
            if is_dark
            else f"linear-gradient(135deg, #1D4ED8, {pal.accent_text})"
        ),
        "shap_positive": hex_to_rgba(pal.risk_high, 0.90),
        "shap_negative": hex_to_rgba(pal.accent, 0.72),
        "transparent": hex_to_rgba(pal.background, 0.0),
        "warning_banner_bg": hex_to_rgba(pal.risk_moderate, 0.11),
        "warning_banner_border": hex_to_rgba(pal.risk_moderate, 0.40),
        "text_muted": pal.text_muted,
        "map_style": map_style,
        "plotly_template": template_name,
        "sequential_scale": seq_scale,
        "risk_band_meta": build_risk_band_meta(pal, is_dark=is_dark),
    }


_DEFAULT_LIGHT = get_theme("light")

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
                pal.accent,
                pal.secondary_accent,
                pal.risk_high,
                pal.risk_low,
                pal.risk_moderate,
                pal.risk_extreme,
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
                bordercolor=pal.accent,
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
