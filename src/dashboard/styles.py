"""EMBER adaptive Light/Dark Bold Liquid Glass CSS design system.

Implements a 3-level Liquid Glass hierarchy (Ambient, Primary, Elevated) with
electric blue and cool cyan spatial illumination, backdrop-filter blur + saturation,
solid-color fallbacks, and responsive rules across 1920/1440/1366/1024/768px.
"""

from __future__ import annotations

from urllib.parse import quote

from src.dashboard.theme import FONT_STACK, MONO_STACK, Palette, get_theme


def _svg_mask_uri(svg_inner: str) -> str:
    """Encode an SVG fragment as a CSS mask-image URI with zero hex literals."""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="black" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">'
        f"{svg_inner}</svg>"
    )
    return f'url("data:image/svg+xml;utf8,{quote(svg)}")'


_NAV_MASKS = {
    0: _svg_mask_uri(
        '<rect x="3" y="3" width="7.5" height="7.5" rx="1.8"/>'
        '<rect x="13.5" y="3" width="7.5" height="7.5" rx="1.8"/>'
        '<rect x="3" y="13.5" width="7.5" height="7.5" rx="1.8"/>'
        '<rect x="13.5" y="13.5" width="7.5" height="7.5" rx="1.8"/>'
    ),
    1: _svg_mask_uri(
        '<polygon points="3 6 9 3 15 6 21 3 21 18 15 21 9 18 3 21"/>'
        '<line x1="9" y1="3" x2="9" y2="18"/>'
        '<line x1="15" y1="6" x2="15" y2="21"/>'
    ),
    2: _svg_mask_uri(
        '<path d="M3 3v18h18"/>'
        '<path d="M7 15l4-4 4 2 5-6"/>'
    ),
    3: _svg_mask_uri(
        '<line x1="4" y1="7" x2="20" y2="7"/>'
        '<line x1="4" y1="17" x2="20" y2="17"/>'
        '<circle cx="9" cy="7" r="2.2"/>'
        '<circle cx="15" cy="17" r="2.2"/>'
    ),
    4: _svg_mask_uri(
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/>'
        '<line x1="8" y1="13" x2="16" y2="13"/>'
        '<line x1="8" y1="17" x2="13" y2="17"/>'
    ),
}


def build_ember_css(appearance: str = "light") -> str:
    """Return complete 3-level Bold Liquid Glass CSS parameterized strictly by theme.py."""
    th = get_theme(appearance)
    pal: Palette = th["palette"]

    nav_icon_rules = "\n".join(
        f"""
.st-key-sidebar_nav_{idx} button::before {{
  content: "";
  display: inline-block;
  flex-shrink: 0;
  width: 16px;
  height: 16px;
  margin-right: 10px;
  background-color: currentColor;
  -webkit-mask-image: {mask_uri};
  mask-image: {mask_uri};
  -webkit-mask-size: contain;
  mask-size: contain;
  -webkit-mask-repeat: no-repeat;
  mask-repeat: no-repeat;
  -webkit-mask-position: center;
  mask-position: center;
  opacity: 0.78;
  transition: opacity 160ms ease-out, background-color 160ms ease-out;
}}
.st-key-sidebar_nav_{idx} button[kind="primary"]::before {{
  background-color: {pal.accent} !important;
  opacity: 1;
}}"""
        for idx, mask_uri in _NAV_MASKS.items()
    )

    return f"""
<style>
:root {{
  --ember-bg: {pal.background};
  --ember-glass-ambient: {th['glass_ambient']};
  --ember-glass-primary: {th['glass_primary']};
  --ember-glass-elevated: {th['glass_elevated']};
  --ember-glass-border: {th['glass_border']};
  --ember-hairline: {th['hairline']};
  --ember-text: {pal.text_primary};
  --ember-text-sec: {pal.text_secondary};
  --ember-text-muted: {pal.text_muted};
  --ember-accent: {pal.accent};
  --ember-cyan: {pal.secondary_accent};
  --ember-glow: {th['accent_glow']};
  color-scheme: {th['mode']};
}}

/* Global Spatial Canvas with multi-point electric-blue & cool-cyan ambient depth for glass refraction */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
  background-color: {pal.background} !important;
  background-image:
    radial-gradient(ellipse 68% 42% at 86% -6%, {th['accent_glow']}, {th['transparent']}),
    radial-gradient(ellipse 56% 42% at 12% 14%, {th['cyan_glow']}, {th['transparent']}),
    radial-gradient(ellipse 52% 44% at 76% 62%, {th['cyan_glow']}, {th['transparent']}),
    radial-gradient(ellipse 58% 42% at 24% 92%, {th['accent_glow']}, {th['transparent']}) !important;
  background-attachment: fixed !important;
  color: {pal.text_primary} !important;
  font-family: {FONT_STACK} !important;
  font-size: 15px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  transition: background-color 220ms ease-out, color 220ms ease-out;
}}

/* Hide Streamlit top bar chrome cleanly while keeping drawer toggle accessible */
[data-testid="stHeader"] {{
  background: transparent !important;
  border-bottom: none !important;
  height: 2.25rem !important;
}}

[data-testid="stToolbar"] {{
  background: transparent !important;
  right: 0.75rem !important;
}}

[data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"],
[data-testid="stDeployButton"],
[data-testid="stMainMenu"],
[data-testid="stDecoration"],
#MainMenu,
footer {{
  display: none !important;
}}

[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] button {{
  color: {pal.text_primary} !important;
  background-color: {th['glass_elevated']} !important;
  border: 1px solid {th['glass_border']} !important;
  border-radius: 10px !important;
  box-shadow: {th['glass_shadow']} !important;
}}

[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapseButton"] button svg {{
  color: {pal.text_primary} !important;
  fill: currentColor !important;
}}

/* Full-width desktop layout (no narrow centered box) */
[data-testid="stMainBlockContainer"] {{
  max-width: none !important;
  width: 100% !important;
  padding: 0.75rem 2.25rem 3rem 2.25rem !important;
}}

/* LEVEL 2 / LEVEL 3 Floating Translucent Sidebar (~256px) */
[data-testid="stSidebar"] {{
  background-color: {th['glass_sidebar']} !important;
  backdrop-filter: blur(26px) saturate(165%) !important;
  -webkit-backdrop-filter: blur(26px) saturate(165%) !important;
  border-right: 1px solid {th['glass_border']} !important;
  box-shadow: inset -1px 0 0 {th['hairline']}, {th['glass_shadow']} !important;
}}

@media (min-width: 901px) {{
  [data-testid="stSidebar"]:not([data-collapsed="true"]):not([aria-expanded="false"]) {{
    min-width: 256px !important;
    max-width: 256px !important;
  }}
}}

[data-testid="stSidebar"][data-collapsed="true"],
[data-testid="stSidebar"][aria-expanded="false"] {{
  min-width: 0 !important;
  max-width: 0 !important;
  width: 0 !important;
  border-right: none !important;
  box-shadow: none !important;
}}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
  padding: 1.1rem 0.9rem 1.25rem 0.9rem !important;
}}

[data-testid="stSidebar"] [data-testid="stSidebarNav"] {{
  display: none !important;
}}

/* Navigation rows with soft electric-blue illumination */
[data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button {{
  width: 100%;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: flex-start !important;
  min-height: 40px !important;
  padding: 0.45rem 0.75rem !important;
  margin-bottom: 3px !important;
  border-radius: 11px !important;
  border: 1px solid transparent !important;
  background-color: transparent !important;
  color: {pal.text_secondary} !important;
  font-weight: 500 !important;
  font-size: 0.885rem !important;
  text-align: left !important;
  box-shadow: none !important;
  transition: background-color 160ms ease-out, color 160ms ease-out, box-shadow 180ms ease-out, transform 160ms ease-out;
}}

[data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button:hover {{
  background-color: {th['hover_overlay']} !important;
  color: {pal.text_primary} !important;
}}

[data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button[kind="primary"] {{
  background-color: {th['glass_elevated']} !important;
  color: {pal.text_primary} !important;
  border: 1px solid {th['glass_border']} !important;
  box-shadow:
    inset 0 1px 0 {th['glass_specular']},
    inset 3px 0 0 {pal.accent},
    0 4px 16px {th['accent_glow']} !important;
  font-weight: 600 !important;
}}

{nav_icon_rules}

/* Appearance switcher segmented controls */
[data-testid="stSidebar"] [class*="st-key-appearance_btn_"] button {{
  min-height: 34px !important;
  padding: 0.25rem 0.5rem !important;
  border-radius: 9px !important;
  font-size: 0.8rem !important;
  font-weight: 500 !important;
  border: 1px solid {th['hairline']} !important;
  background-color: {th['glass_ambient']} !important;
  color: {pal.text_secondary} !important;
}}

[data-testid="stSidebar"] [class*="st-key-appearance_btn_"] button[kind="primary"] {{
  background-color: {th['glass_elevated']} !important;
  color: {pal.accent_text} !important;
  border-color: {pal.accent} !important;
  box-shadow: 0 2px 10px {th['accent_glow']} !important;
  font-weight: 600 !important;
}}

/* General interactive buttons & touch targets */
.stButton > button,
.stDownloadButton > button {{
  min-height: 40px !important;
  border-radius: 10px !important;
  border: 1px solid {th['glass_border']} !important;
  background-color: {th['glass_elevated']} !important;
  backdrop-filter: blur(18px) saturate(150%);
  -webkit-backdrop-filter: blur(18px) saturate(150%);
  color: {pal.text_primary} !important;
  font-weight: 500 !important;
  font-size: 0.875rem !important;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, 0 2px 8px {th['hairline_soft']} !important;
  transition: background-color 160ms ease-out, border-color 160ms ease-out, transform 160ms ease-out, box-shadow 160ms ease-out;
}}

.stButton > button:hover,
.stDownloadButton > button:hover {{
  background-color: {th['active_overlay']} !important;
  border-color: {pal.accent} !important;
  transform: translateY(-1px);
  box-shadow: inset 0 1px 0 {th['glass_specular']}, 0 4px 14px {th['accent_glow']} !important;
}}

.stButton > button:active,
.stDownloadButton > button:active {{
  transform: translateY(0px) scale(0.99);
}}

[data-testid="stMain"] .stButton > button[kind="primary"],
[data-testid="stMain"] .stDownloadButton > button[kind="primary"],
.stButton > button[kind="primary"]:not([data-testid="stSidebar"] *),
.stDownloadButton > button[kind="primary"] {{
  background: {th['button_primary_bg']} !important;
  border-color: {pal.accent} !important;
  color: {th['button_primary_fg']} !important;
  font-weight: 600 !important;
  box-shadow: 0 6px 18px {th['accent_glow']} !important;
}}

[data-testid="stMain"] .stButton > button[kind="primary"] p,
[data-testid="stMain"] .stButton > button[kind="primary"] span,
[data-testid="stMain"] .stDownloadButton > button[kind="primary"] p,
[data-testid="stMain"] .stDownloadButton > button[kind="primary"] span {{
  color: {th['button_primary_fg']} !important;
}}

[data-testid="stSidebar"] .st-key-sidebar_refresh_btn button {{
  min-height: 36px !important;
  background-color: {th['glass_ambient']} !important;
  border: 1px solid {th['hairline']} !important;
  color: {pal.text_secondary} !important;
  font-size: 0.82rem !important;
  box-shadow: none !important;
}}

[data-testid="stSidebar"] .st-key-sidebar_refresh_btn button:hover {{
  color: {pal.text_primary} !important;
  background-color: {th['hover_overlay']} !important;
  transform: none;
}}

/* Accessibility Focus Rings */
button:focus-visible,
a:focus-visible,
input:focus-visible,
select:focus-visible,
[tabindex]:focus-visible {{
  outline: 2px solid {pal.accent} !important;
  box-shadow: 0 0 0 4px {th['focus_ring']} !important;
  outline-offset: 1px !important;
}}

/* Adaptive Typography & Widget Text Colors */
[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4,
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stCheckbox"] label span {{
  color: {pal.text_primary} !important;
}}

[data-testid="stCaptionContainer"] p,
.stCaption {{
  color: {pal.text_secondary} !important;
}}

/* Adaptive Theme Inputs, Selectboxes, Sliders, DateInputs, Popovers, Checkboxes */
[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div,
[data-testid="stDateInputField"],
[data-testid="stDateInput"] > div > div,
[data-testid="stNumberInput"] > div > div,
[data-testid="stTextInput"] > div > div,
[data-baseweb="select"] > div,
[data-baseweb="select"] > div > div,
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-testid="stDateInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {{
  background-color: {th['glass_elevated']} !important;
  border-color: {th['hairline']} !important;
  color: {pal.text_primary} !important;
  -webkit-text-fill-color: {pal.text_primary} !important;
  border-radius: 10px !important;
  min-height: 40px !important;
}}

input:disabled,
[data-testid="stTextInput"] input:disabled {{
  color: {pal.text_secondary} !important;
  -webkit-text-fill-color: {pal.text_secondary} !important;
  opacity: 0.9 !important;
}}

[data-testid="stSelectbox"] span,
[data-testid="stSelectbox"] div,
[data-testid="stSelectbox"] input,
[data-testid="stDateInputField"] span,
[data-testid="stDateInputFieldsScroller"] span,
[data-baseweb="select"] span,
[data-baseweb="select"] div {{
  color: {pal.text_primary} !important;
}}

[data-testid="stSelectbox"] svg,
[data-testid="stDateInput"] svg,
[data-testid="stNumberInput"] button svg,
[data-testid="stTooltipIcon"] svg {{
  color: {pal.text_secondary} !important;
}}

[data-testid="stNumberInput"] button,
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {{
  background-color: {th['glass_primary']} !important;
  border-left: 1px solid {th['hairline']} !important;
  color: {pal.text_primary} !important;
}}

[data-testid="stCheckbox"] label > span:first-child {{
  background-color: {th['glass_elevated']} !important;
  border-color: {pal.border} !important;
}}

[data-testid="stCheckbox"] input:checked + span,
[data-testid="stCheckbox"] [aria-checked="true"] {{
  background-color: {pal.accent} !important;
  border-color: {pal.accent} !important;
}}

[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[role="listbox"],
[data-baseweb="calendar"] {{
  background-color: {pal.surface_elevated} !important;
  backdrop-filter: blur(26px) saturate(165%) !important;
  -webkit-backdrop-filter: blur(26px) saturate(165%) !important;
  color: {pal.text_primary} !important;
  border: 1px solid {th['glass_border']} !important;
  border-radius: 12px !important;
  box-shadow: {th['elevated_shadow']} !important;
}}

[role="option"] {{
  background-color: transparent !important;
  color: {pal.text_primary} !important;
}}

[role="option"]:hover,
[role="option"][aria-selected="true"] {{
  background-color: {th['hover_overlay']} !important;
}}

[data-baseweb="tag"] {{
  background-color: {th['accent_tint']} !important;
  color: {pal.accent_text} !important;
  border: 1px solid {th['focus_ring']} !important;
  border-radius: 7px !important;
}}

[data-baseweb="tag"] span {{
  color: {pal.accent_text} !important;
  font-weight: 600 !important;
}}

/* LEVEL 2 / LEVEL 3 Floating Glass Streamlit Containers */
[data-testid="stVerticalBlockBorderWrapper"] {{
  background-color: {th['glass_primary']} !important;
  backdrop-filter: blur(24px) saturate(160%) !important;
  -webkit-backdrop-filter: blur(24px) saturate(160%) !important;
  border: 1px solid {th['glass_border']} !important;
  border-radius: 18px !important;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, {th['glass_shadow']} !important;
  padding: 0.7rem 0.9rem !important;
  transition: box-shadow 200ms ease-out;
}}

.st-key-geo_inspector_glass [data-testid="stVerticalBlockBorderWrapper"],
.st-key-geo_filter_toolbar [data-testid="stVerticalBlockBorderWrapper"] {{
  background-color: {th['glass_elevated']} !important;
  backdrop-filter: blur(28px) saturate(175%) !important;
  -webkit-backdrop-filter: blur(28px) saturate(175%) !important;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, {th['elevated_shadow']} !important;
}}

/* Segmented Frosted Liquid Glass Tabs */
[data-baseweb="tab-list"] {{
  display: inline-flex !important;
  flex-wrap: wrap;
  gap: 4px !important;
  padding: 4px !important;
  margin-bottom: 10px !important;
  background-color: {th['glass_ambient']} !important;
  backdrop-filter: blur(18px) saturate(150%);
  -webkit-backdrop-filter: blur(18px) saturate(150%);
  border: 1px solid {th['glass_border']} !important;
  border-radius: 12px !important;
  box-shadow: inset 0 1px 0 {th['glass_specular']} !important;
}}

[data-baseweb="tab"] {{
  min-height: 36px !important;
  padding: 0.3rem 0.85rem !important;
  border-radius: 9px !important;
  color: {pal.text_secondary} !important;
  font-weight: 500;
  font-size: 0.855rem !important;
  background: transparent !important;
  border-bottom: none !important;
  transition: background-color 160ms ease-out, color 160ms ease-out, box-shadow 160ms ease-out;
}}

[data-baseweb="tab"][aria-selected="true"] {{
  background-color: {th['glass_elevated']} !important;
  color: {pal.accent_text} !important;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, 0 2px 10px {th['accent_glow']} !important;
  font-weight: 600 !important;
}}

[data-baseweb="tab-highlight"] {{
  display: none !important;
}}

/* Frosted Liquid Glass Frame for standalone Plotly Charts & Maps (no nested double-glass inside containers) */
[data-testid="stPlotlyChart"] {{
  background-color: {th['glass_primary']};
  backdrop-filter: blur(22px) saturate(165%);
  -webkit-backdrop-filter: blur(22px) saturate(165%);
  border: 1px solid {th['glass_border']};
  border-radius: 18px;
  padding: 10px 10px 4px 10px;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, {th['glass_shadow']};
  overflow: hidden;
}}

[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stPlotlyChart"] {{
  background-color: transparent !important;
  backdrop-filter: none !important;
  -webkit-backdrop-filter: none !important;
  border: none !important;
  border-radius: 12px !important;
  padding: 0 !important;
  box-shadow: none !important;
}}

/* Expanders & JSON / Code blocks */
[data-testid="stExpander"],
[data-testid="stExpander"] details,
[data-testid="stExpanderDetails"] {{
  background-color: {th['glass_ambient']} !important;
  border-color: {th['hairline']} !important;
  color: {pal.text_primary} !important;
  border-radius: 12px !important;
}}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary:hover {{
  background-color: {th['glass_ambient']} !important;
  color: {pal.text_primary} !important;
  border-radius: 12px !important;
}}

[data-testid="stExpander"] summary svg {{
  fill: {pal.text_secondary} !important;
  color: {pal.text_secondary} !important;
}}

[data-testid="stCode"],
[data-testid="stCode"] pre {{
  background-color: {th['glass_ambient']} !important;
  color: {pal.text_primary} !important;
  border: 1px solid {th['hairline']} !important;
  border-radius: 10px !important;
}}

[data-testid="stCode"] pre code {{
  background-color: transparent !important;
  border: none !important;
  padding: 0 !important;
}}

/* Typography Scale (§7: Display 34px, Headings 20px, Body 15px, Metadata 12.5px, KPI 32px) */
.ember-display {{
  font-size: 2.125rem;
  line-height: 2.45rem;
  font-weight: 600;
  letter-spacing: -0.025em;
  color: {pal.text_primary};
  margin: 0;
}}

.ember-title {{
  font-size: 1.3rem;
  line-height: 1.65rem;
  font-weight: 600;
  letter-spacing: -0.015em;
  color: {pal.text_primary};
  margin: 0;
}}

.ember-headline {{
  font-size: 1.2rem;
  line-height: 1.5rem;
  font-weight: 600;
  letter-spacing: -0.015em;
  color: {pal.text_primary};
  margin: 0;
}}

.ember-eyebrow {{
  font-size: 0.75rem;
  line-height: 1.05rem;
  font-weight: 600;
  letter-spacing: 0.02em;
  color: {pal.text_secondary};
}}

.ember-body {{
  font-size: 0.9375rem;
  line-height: 1.52rem;
  font-weight: 400;
  color: {pal.text_primary};
}}

.ember-caption {{
  font-size: 0.8rem;
  line-height: 1.25rem;
  font-weight: 400;
  color: {pal.text_secondary};
}}

.ember-tabular {{
  font-variant-numeric: tabular-nums;
}}

.ember-mono {{
  font-family: {MONO_STACK};
  font-variant-numeric: tabular-nums;
}}

/* Header bar & floating provenance pills */
.ember-header-row {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 16px;
  padding-bottom: 14px;
  margin-bottom: 18px;
  border-bottom: 1px solid {th['hairline']};
}}

@media (min-width: 1121px) {{
  .ember-header-row {{
    flex-wrap: nowrap;
    align-items: flex-end;
  }}
}}

.ember-chip {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 0.77rem;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
  border: 1px solid {th['glass_border']};
  backdrop-filter: blur(14px) saturate(140%);
  -webkit-backdrop-filter: blur(14px) saturate(140%);
  white-space: nowrap;
}}

/* LEVEL 2 Bold Liquid Glass Telemetry Strip */
.ember-telemetry-strip {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  background-color: {th['glass_primary']};
  backdrop-filter: blur(24px) saturate(160%);
  -webkit-backdrop-filter: blur(24px) saturate(160%);
  border: 1px solid {th['glass_border']};
  border-radius: 18px;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, {th['glass_shadow']};
  margin-bottom: 22px;
  overflow: hidden;
}}

.ember-telemetry-cell {{
  padding: 18px 22px;
  border-right: 1px solid {th['hairline']};
  min-width: 0;
  transition: background-color 160ms ease-out;
}}

.ember-telemetry-cell:hover {{
  background-color: {th['hover_overlay']};
}}

.ember-telemetry-cell:last-child {{
  border-right: none;
}}

.ember-telemetry-value {{
  font-size: 1.95rem;
  line-height: 2.25rem;
  font-weight: 600;
  letter-spacing: -0.025em;
  margin-top: 6px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}

/* LEVEL 3 Elevated Floating Glass Inspector & Map Legend */
.ember-glass-panel {{
  background-color: {th['glass_elevated']};
  backdrop-filter: blur(28px) saturate(175%);
  -webkit-backdrop-filter: blur(28px) saturate(175%);
  border: 1px solid {th['glass_border']};
  border-radius: 18px;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, {th['elevated_shadow']};
  padding: 20px 22px;
  transition: box-shadow 200ms ease-out;
}}

.ember-glass-legend {{
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 9px 13px;
  margin-top: 10px;
  background-color: {th['glass_elevated']};
  backdrop-filter: blur(22px) saturate(160%);
  -webkit-backdrop-filter: blur(22px) saturate(160%);
  border: 1px solid {th['glass_border']};
  border-radius: 14px;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, {th['glass_shadow']};
}}

/* LEVEL 1 Ambient Glass / Content Separators */
.ember-hairline-top {{
  border-top: 1px solid {th['hairline']};
  padding-top: 22px;
  margin-top: 22px;
}}

.ember-watchlist-row {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 9px 6px;
  border-bottom: 1px solid {th['hairline_soft']};
  transition: background-color 140ms ease-out;
}}

.ember-watchlist-row:hover {{
  background-color: {th['hover_overlay']};
  border-radius: 9px;
}}

.ember-watchlist-row:last-child {{
  border-bottom: none;
}}

.ember-summary-lead {{
  font-size: 0.9375rem;
  line-height: 1.56;
  color: {pal.text_secondary};
  padding-bottom: 14px;
  margin-bottom: 14px;
  border-bottom: 1px solid {th['hairline']};
}}

.ember-fallback-banner {{
  background-color: {th['warning_banner_bg']};
  backdrop-filter: blur(16px) saturate(140%);
  -webkit-backdrop-filter: blur(16px) saturate(140%);
  border: 1px solid {th['warning_banner_border']};
  border-left: 3px solid {pal.risk_moderate};
  border-radius: 12px;
  padding: 10px 16px;
  margin-bottom: 18px;
  color: {pal.text_primary};
  font-size: 0.85rem;
}}

/* Adaptive Glass Data Table */
.ember-table-wrap {{
  background-color: {th['glass_primary']};
  backdrop-filter: blur(20px) saturate(150%);
  -webkit-backdrop-filter: blur(20px) saturate(150%);
  border: 1px solid {th['glass_border']};
  border-radius: 14px;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, {th['glass_shadow']};
  overflow-x: auto;
  overflow-y: auto;
}}

.ember-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 0.835rem;
  font-variant-numeric: tabular-nums;
}}

.ember-table th {{
  text-align: left;
  padding: 10px 14px;
  font-size: 0.74rem;
  font-weight: 600;
  color: {pal.text_secondary};
  border-bottom: 1px solid {th['hairline']};
  background-color: {th['glass_elevated']};
  position: sticky;
  top: 0;
  white-space: nowrap;
}}

.ember-table td {{
  padding: 9px 14px;
  color: {pal.text_primary};
  border-bottom: 1px solid {th['hairline_soft']};
  white-space: nowrap;
}}

.ember-table tbody tr:hover {{
  background-color: {th['hover_overlay']};
}}

.ember-table tbody tr:last-child td {{
  border-bottom: none;
}}

/* Editorial Liquid Glass reading sheet on Intelligence Reports */
.st-key-report_reader_doc {{
  background-color: {th['glass_primary']} !important;
  backdrop-filter: blur(24px) saturate(160%) !important;
  -webkit-backdrop-filter: blur(24px) saturate(160%) !important;
  border: 1px solid {th['glass_border']} !important;
  border-radius: 18px !important;
  padding: 22px 26px !important;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, {th['glass_shadow']} !important;
}}

.st-key-report_reader_doc [data-testid="stMarkdownContainer"] p,
.st-key-report_reader_doc [data-testid="stMarkdownContainer"] li {{
  max-width: 74ch;
  line-height: 1.64;
  color: {pal.text_primary};
}}

.ember-card {{
  background-color: {th['glass_primary']};
  backdrop-filter: blur(20px) saturate(150%);
  -webkit-backdrop-filter: blur(20px) saturate(150%);
  border: 1px solid {th['glass_border']};
  border-radius: 16px;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, {th['glass_shadow']};
  padding: 16px 20px;
  margin-bottom: 14px;
}}

.ember-card-elevated {{
  background-color: {th['glass_elevated']};
  border: 1px solid {th['glass_border']};
  border-radius: 13px;
  padding: 14px 16px;
}}

.ember-skeleton {{
  background-color: {th['glass_ambient']};
  border: 1px solid {th['hairline']};
  border-radius: 12px;
}}

/* Inline code spans */
code {{
  font-family: {MONO_STACK} !important;
  color: {pal.text_primary} !important;
  background-color: {th['glass_ambient']} !important;
  border: 1px solid {th['hairline']} !important;
  border-radius: 6px !important;
  padding: 0.1rem 0.35rem !important;
}}

[data-testid="stImage"] img {{
  border-radius: 14px !important;
  border: 1px solid {th['glass_border']} !important;
  box-shadow: {th['glass_shadow']} !important;
}}

::-webkit-scrollbar {{
  width: 8px;
  height: 8px;
}}
::-webkit-scrollbar-track {{
  background: {pal.background};
}}
::-webkit-scrollbar-thumb {{
  background: {pal.border};
  border-radius: 999px;
}}

/* Solid-color fallback when backdrop-filter is unsupported or Reduce Transparency is enabled */
@supports not (backdrop-filter: blur(1px)) {{
  [data-testid="stSidebar"],
  [data-testid="stVerticalBlockBorderWrapper"],
  [data-testid="stPlotlyChart"],
  [data-baseweb="tab-list"],
  .st-key-report_reader_doc,
  .ember-telemetry-strip,
  .ember-glass-panel,
  .ember-glass-legend,
  .ember-table-wrap,
  .ember-card {{
    background-color: {pal.surface_elevated} !important;
  }}
}}

@media (prefers-reduced-transparency: reduce) {{
  [data-testid="stSidebar"],
  [data-testid="stVerticalBlockBorderWrapper"],
  [data-testid="stPlotlyChart"],
  [data-baseweb="tab-list"],
  .st-key-report_reader_doc,
  .ember-telemetry-strip,
  .ember-glass-panel,
  .ember-glass-legend,
  .ember-table-wrap,
  .ember-card {{
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
    background-color: {pal.surface_elevated} !important;
  }}
}}

@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    animation-duration: 0.01ms !important;
    transition-duration: 0.01ms !important;
    transform: none !important;
  }}
}}

/* Responsive rules: 1920, 1440, 1366, 1024, 768, <520px */
@media (max-width: 1120px) {{
  [data-testid="stMainBlockContainer"] {{
    padding: 0.75rem 1.35rem 2.5rem 1.35rem !important;
  }}
  .ember-telemetry-strip {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}
  .ember-telemetry-cell:nth-child(2) {{
    border-right: none;
  }}
  .ember-telemetry-cell:nth-child(1),
  .ember-telemetry-cell:nth-child(2) {{
    border-bottom: 1px solid {th['hairline']};
  }}
}}

@media (max-width: 900px) {{
  [data-testid="stMainBlockContainer"] {{
    padding: 0.5rem 1rem 2rem 1rem !important;
  }}
  [data-testid="stHorizontalBlock"] {{
    flex-direction: column !important;
  }}
  [data-testid="stHorizontalBlock"] > div {{
    width: 100% !important;
    flex: 1 1 100% !important;
  }}
  .ember-display {{
    font-size: 1.65rem;
    line-height: 2rem;
  }}
}}

@media (max-width: 520px) {{
  .ember-telemetry-strip {{
    grid-template-columns: 1fr;
  }}
  .ember-telemetry-cell {{
    border-right: none !important;
    border-bottom: 1px solid {th['hairline']};
  }}
  .ember-telemetry-cell:last-child {{
    border-bottom: none;
  }}
}}
</style>
"""
