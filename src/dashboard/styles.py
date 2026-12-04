"""EMBER adaptive Light/Dark Bold Liquid Glass CSS design system.

Implements a 3-level Liquid Glass hierarchy (Ambient, Primary, Elevated) with
electric blue and cool cyan spatial illumination, backdrop-filter blur + saturation,
solid-color fallbacks, and responsive rules across 1920/1440/1366/1024/768px.
"""

from __future__ import annotations

from urllib.parse import quote

from src.dashboard.glass_fx import build_ambient_grid_svg_uri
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
    ambient_grid_uri = build_ambient_grid_svg_uri(appearance)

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

/* Neutral spatial canvas with crisp 0.5° coordinate geometry & localized bokeh behind glass */
html, body, [data-testid="stAppViewContainer"] {{
  background-color: {pal.background} !important;
  background-image:
    radial-gradient(ellipse 28% 40% at 10% 22%, {th['env_orb_blue']}, {th['transparent']} 66%),
    radial-gradient(ellipse 25% 36% at 9% 78%, {th['env_orb_cyan']}, {th['transparent']} 66%),
    radial-gradient(ellipse 28% 36% at 88% 40%, {th['env_orb_blue']}, {th['transparent']} 66%),
    radial-gradient(ellipse 32% 30% at 62% 84%, {th['env_orb_slate']}, {th['transparent']} 70%),
    {ambient_grid_uri} !important;
  background-attachment: fixed !important;
  background-size: auto, auto, auto, auto, cover !important;
  background-position: 0 0, 0 0, 0 0, 0 0, center center !important;
  color: {pal.text_primary} !important;
  font-family: {FONT_STACK} !important;
  font-size: 15px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  transition: background-color 220ms ease-out, color 220ms ease-out;
}}

[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {{
  background-color: transparent !important;
  background-image: none !important;
  color: {pal.text_primary} !important;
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

[data-testid="stExpandSidebarButton"] *,
[data-testid="stSidebarCollapseButton"] button *,
[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapseButton"] button svg {{
  color: {pal.text_primary} !important;
  fill: currentColor !important;
  stroke: currentColor !important;
}}

/* Full-width desktop layout (no narrow centered box) */
[data-testid="stMainBlockContainer"] {{
  max-width: none !important;
  width: 100% !important;
  padding: 0.75rem 2.25rem 3rem 2.25rem !important;
}}

/* Floating translucent sidebar surface */
[data-testid="stSidebar"] {{
  background-color: {th['glass_sidebar']} !important;
  background-image: linear-gradient(155deg, {th['glass_sheen_top']} 0%, {th['transparent']} 38% 72%, {th['glass_blue_reflect']} 100%) !important;
  backdrop-filter: blur(22px) saturate(185%) !important;
  -webkit-backdrop-filter: blur(22px) saturate(185%) !important;
  border-right: 1px solid {th['glass_edge_border']} !important;
  box-shadow:
    inset 1px 1px 0 {th['glass_specular']},
    inset -1px -1px 0 {th['glass_blue_edge']},
    inset 0 -3px 10px {th['glass_cyan_reflect']},
    {th['glass_shadow']} !important;
  transition: box-shadow 200ms ease-out, border-color 200ms ease-out;
}}

.ember-chromium [data-testid="stSidebar"] {{
  backdrop-filter: url(#ember-liquid-glass) blur(20px) saturate(185%) !important;
  -webkit-backdrop-filter: url(#ember-liquid-glass) blur(20px) saturate(185%) !important;
}}

[data-testid="stSidebar"] > div:first-child,
[data-testid="stSidebar"] [data-testid="stSidebarHeader"],
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
  background-color: transparent !important;
  background-image: none !important;
}}

[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(iframe[height="0"]),
[data-testid="stSidebar"] iframe[height="0"] {{
  height: 0 !important;
  min-height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  overflow: hidden !important;
  border: none !important;
}}

@media (min-width: 901px) {{
  [data-testid="stSidebar"]:not([data-collapsed="true"]):not([aria-expanded="false"]) {{
    min-width: 256px !important;
    max-width: 256px !important;
    margin: 12px 0 12px 12px !important;
    height: calc(100vh - 24px) !important;
    border-radius: 20px !important;
    border: 1px solid {th['glass_edge_border']} !important;
    box-shadow:
      inset 0 1px 0 {th['glass_specular']},
      inset 0 -1px 0 {th['glass_blue_edge']},
      0 0 0 0.5px {th['glass_perimeter']},
      {th['glass_shadow']} !important;
    overflow: hidden !important;
  }}
}}

[data-testid="stSidebar"][data-collapsed="true"],
[data-testid="stSidebar"][aria-expanded="false"] {{
  min-width: 0 !important;
  max-width: 0 !important;
  width: 0 !important;
  margin: 0 !important;
  border: none !important;
  box-shadow: none !important;
}}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
  background-color: transparent !important;
  padding: 1.05rem 0.9rem 1.2rem 0.9rem !important;
}}

[data-testid="stSidebar"] [data-testid="stSidebarNav"] {{
  display: none !important;
}}

/* Navigation rows with restrained hover & electric-blue active indicator */
[data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button {{
  width: 100%;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: flex-start !important;
  min-height: 40px !important;
  padding: 0.45rem 0.78rem !important;
  margin-bottom: 4px !important;
  border-radius: 12px !important;
  border: 1px solid transparent !important;
  background-color: transparent !important;
  background-image: none !important;
  color: {pal.text_secondary} !important;
  font-weight: 500 !important;
  font-size: 0.885rem !important;
  text-align: left !important;
  box-shadow: none !important;
  transition: background-color 170ms cubic-bezier(0.22, 1, 0.36, 1), color 160ms ease-out, border-color 170ms ease-out, box-shadow 190ms ease-out, transform 170ms cubic-bezier(0.22, 1, 0.36, 1);
}}

[data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button:hover {{
  background-color: {th['hover_overlay']} !important;
  border-color: {th['hairline_soft']} !important;
  color: {pal.text_primary} !important;
  transform: translateX(1px);
}}

[data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button[kind="primary"] {{
  background-color: {th['glass_elevated']} !important;
  color: {pal.text_primary} !important;
  border: 1px solid {th['glass_elevated_border']} !important;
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
  background-color: {th['glass_ambient']} !important;
  backdrop-filter: blur(20px) saturate(165%);
  -webkit-backdrop-filter: blur(20px) saturate(165%);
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

/* Refined single-layer translucent glass form controls */
[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div,
[data-testid="stDateInput"] > div > div,
[data-testid="stDateInputField"],
[data-testid="stNumberInput"] > div > div,
[data-testid="stTextInput"] > div > div {{
  background-color: {th['glass_ambient']} !important;
  backdrop-filter: blur(18px) saturate(165%) !important;
  -webkit-backdrop-filter: blur(18px) saturate(165%) !important;
  border: 1px solid {th['glass_border']} !important;
  color: {pal.text_primary} !important;
  border-radius: 10px !important;
  min-height: 38px !important;
  box-shadow: inset 0 1px 0 {th['glass_specular']} !important;
  transition: border-color 140ms ease-out, box-shadow 140ms ease-out, background-color 140ms ease-out;
}}

[data-testid="stSelectbox"] > div > div:hover,
[data-testid="stMultiSelect"] > div > div:hover,
[data-testid="stDateInputField"]:hover,
[data-testid="stNumberInput"] > div > div:hover,
[data-testid="stTextInput"] > div > div:hover {{
  border-color: {pal.border} !important;
}}

[data-testid="stSelectbox"] > div > div:focus-within,
[data-testid="stMultiSelect"] > div > div:focus-within,
[data-testid="stDateInputField"]:focus-within,
[data-testid="stNumberInput"] > div > div:focus-within,
[data-testid="stTextInput"] > div > div:focus-within {{
  border-color: {pal.accent} !important;
  box-shadow: 0 0 0 3px {th['focus_ring']} !important;
}}

[data-baseweb="select"] > div,
[data-baseweb="select"] > div > div,
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-testid="stDateInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {{
  background-color: transparent !important;
  border: none !important;
  color: {pal.text_primary} !important;
  -webkit-text-fill-color: {pal.text_primary} !important;
  box-shadow: none !important;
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

[data-testid="stTooltipIcon"] svg circle,
[data-testid="stTooltipIcon"] svg path,
[data-testid="stTooltipIcon"] svg line {{
  stroke: {pal.text_secondary} !important;
}}

[data-testid="stNumberInput"] button,
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {{
  background-color: transparent !important;
  border-left: 1px solid {th['hairline']} !important;
  color: {pal.text_primary} !important;
  min-height: 36px !important;
}}

[data-testid="stCheckbox"] label > div:first-of-type,
[data-testid="stCheckbox"] [data-baseweb="checkbox"] > span:first-child,
[data-testid="stCheckbox"] label > span:first-child {{
  background-color: {th['glass_ambient']} !important;
  border: 1px solid {pal.border} !important;
  border-radius: 5px !important;
}}

[data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type,
[data-testid="stCheckbox"] input:checked + span,
[data-testid="stCheckbox"] [aria-checked="true"] {{
  background-color: {pal.accent} !important;
  border-color: {pal.accent} !important;
}}

[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[role="listbox"],
[data-baseweb="calendar"] {{
  background-color: {th['glass_popover']} !important;
  backdrop-filter: blur(26px) saturate(180%) !important;
  -webkit-backdrop-filter: blur(26px) saturate(180%) !important;
  color: {pal.text_primary} !important;
  border: 1px solid {th['glass_border']} !important;
  border-radius: 12px !important;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, {th['elevated_shadow']} !important;
}}

[role="option"] {{
  background-color: transparent !important;
  color: {pal.text_primary} !important;
}}

[role="option"]:hover,
[role="option"][aria-selected="true"] {{
  background-color: {th['hover_overlay']} !important;
}}

/* Restrained neutral glass tags inside multiselect (Streamlit 1.67 React-Aria data-tag + BaseWeb fallback) */
[data-testid="stMultiSelectTagsContainer"] [data-tag],
[data-testid="stMultiSelect"] [data-tag],
[data-testid="stMultiSelect"] [data-baseweb="tag"],
span[data-baseweb="tag"] {{
  background-color: {th['glass_elevated']} !important;
  background-image: none !important;
  color: {pal.text_primary} !important;
  border: 1px solid {th['glass_border']} !important;
  border-radius: 7px !important;
  padding: 2px 7px !important;
  font-size: 0.78rem !important;
  line-height: 1.25 !important;
  box-shadow: inset 0 1px 0 {th['glass_specular']} !important;
  transition: background-color 150ms ease-out, border-color 150ms ease-out;
}}

[data-testid="stMultiSelectTagsContainer"] [data-tag]:hover,
[data-testid="stMultiSelect"] [data-tag]:hover {{
  background-color: {th['hover_overlay']} !important;
  border-color: {pal.accent} !important;
}}

[data-testid="stMultiSelectTagsContainer"] [data-tag] *,
[data-testid="stMultiSelect"] [data-tag] span,
[data-testid="stMultiSelect"] [data-tag] button,
[data-testid="stMultiSelect"] [data-baseweb="tag"] *,
span[data-baseweb="tag"] span {{
  color: {pal.text_primary} !important;
  font-weight: 500 !important;
}}

[data-testid="stMultiSelectTagsContainer"] [data-tag] button svg,
[data-testid="stMultiSelect"] [data-tag] button svg {{
  color: {pal.text_secondary} !important;
  fill: currentColor !important;
}}

/* Streamlit 1.67 keyed translucent glass containers */
/* Ambient glass: filter toolbars and secondary controls */
.st-key-geo_filter_toolbar,
.st-key-reports_toolbar_glass {{
  position: relative;
  isolation: isolate;
  background-color: {th['glass_ambient']} !important;
  background-image: linear-gradient(150deg, {th['glass_sheen_top']} 0%, {th['transparent']} 36% 72%, {th['glass_blue_reflect']} 100%) !important;
  backdrop-filter: blur(18px) saturate(180%) !important;
  -webkit-backdrop-filter: blur(18px) saturate(180%) !important;
  border: 1px solid {th['glass_border']} !important;
  border-radius: 18px !important;
  box-shadow:
    inset 1px 1px 0 {th['glass_specular']},
    inset -1px -1px 0 {th['glass_blue_edge']},
    inset 0 -2px 8px {th['glass_cyan_reflect']},
    {th['ambient_shadow']} !important;
  padding: 0.9rem 1.15rem !important;
  transition: border-color 180ms cubic-bezier(0.22, 1, 0.36, 1), box-shadow 180ms cubic-bezier(0.22, 1, 0.36, 1);
}}

/* Primary glass: archive panels and reader documents */
.st-key-reports_archive_glass,
.st-key-report_reader_doc {{
  position: relative;
  isolation: isolate;
  background-color: {th['glass_primary']} !important;
  background-image: linear-gradient(148deg, {th['glass_sheen_top']} 0%, {th['transparent']} 34% 72%, {th['glass_blue_reflect']} 100%) !important;
  backdrop-filter: blur(22px) saturate(185%) !important;
  -webkit-backdrop-filter: blur(22px) saturate(185%) !important;
  border: 1px solid {th['glass_edge_border']} !important;
  border-radius: 18px !important;
  box-shadow:
    inset 1px 1px 0 {th['glass_specular']},
    inset -1px -1px 0 {th['glass_blue_edge']},
    inset 0 -3px 10px {th['glass_cyan_reflect']},
    {th['glass_shadow']} !important;
  padding: 1.05rem 1.25rem !important;
  transition: border-color 180ms cubic-bezier(0.22, 1, 0.36, 1), box-shadow 180ms cubic-bezier(0.22, 1, 0.36, 1);
}}

/* Elevated glass: floating cell inspector and SHAP workbench */
.st-key-geo_inspector_glass,
.st-key-model_local_shap_glass {{
  position: relative;
  isolation: isolate;
  background-color: {th['glass_elevated']} !important;
  background-image: linear-gradient(148deg, {th['glass_sheen_top']} 0%, {th['transparent']} 32% 72%, {th['glass_blue_reflect']} 100%) !important;
  backdrop-filter: blur(26px) saturate(190%) !important;
  -webkit-backdrop-filter: blur(26px) saturate(190%) !important;
  border: 1px solid {th['glass_elevated_border']} !important;
  border-radius: 20px !important;
  box-shadow:
    inset 1px 1px 0 {th['glass_specular']},
    inset -1px -1px 0 {th['glass_blue_edge']},
    inset 0 -4px 12px {th['glass_cyan_reflect']},
    {th['elevated_shadow']} !important;
  padding: 1.15rem 1.3rem !important;
  transition: border-color 200ms cubic-bezier(0.22, 1, 0.36, 1), box-shadow 200ms cubic-bezier(0.22, 1, 0.36, 1), transform 200ms cubic-bezier(0.22, 1, 0.36, 1);
}}

/* Prismatic Liquid Glass rim bevel & cursor-reactive specular sheen */
.st-key-geo_filter_toolbar::after,
.st-key-reports_toolbar_glass::after,
.st-key-reports_archive_glass::after,
.st-key-report_reader_doc::after,
.st-key-geo_inspector_glass::after,
.st-key-model_local_shap_glass::after,
.ember-telemetry-strip::after,
.ember-glass-panel::after,
.ember-map-hud::after,
.ember-glass-legend::after,
.ember-table-wrap::after,
.ember-card::after,
[data-testid="stPlotlyChart"]::after {{
  content: "";
  position: absolute;
  inset: -1px;
  border-radius: inherit;
  padding: 1px;
  pointer-events: none;
  z-index: 4;
  background: linear-gradient(
    135deg,
    {th['glass_rim_hi']} 0%,
    {th['glass_rim_mid']} 34%,
    {th['transparent']} 58%,
    {th['glass_rim_blue']} 100%
  );
  -webkit-mask: linear-gradient(black 0 0) content-box, linear-gradient(black 0 0);
  -webkit-mask-composite: xor;
  mask-composite: exclude;
}}

.st-key-geo_filter_toolbar::before,
.st-key-reports_toolbar_glass::before,
.st-key-reports_archive_glass::before,
.st-key-report_reader_doc::before,
.st-key-geo_inspector_glass::before,
.st-key-model_local_shap_glass::before,
.ember-telemetry-strip::before,
.ember-glass-panel::before,
.ember-map-hud::before,
.ember-glass-legend::before,
.ember-table-wrap::before,
.ember-card::before,
[data-testid="stPlotlyChart"]::before {{
  content: "";
  position: absolute;
  inset: 0;
  border-radius: inherit;
  pointer-events: none;
  z-index: 3;
  background: radial-gradient(
    360px circle at var(--mx, 50%) var(--my, 0%),
    {th['glass_spot']},
    {th['transparent']} 62%
  );
  opacity: 0;
  transition: opacity 260ms ease;
}}

.st-key-geo_filter_toolbar.ember-glass-hover::before,
.st-key-reports_toolbar_glass.ember-glass-hover::before,
.st-key-reports_archive_glass.ember-glass-hover::before,
.st-key-report_reader_doc.ember-glass-hover::before,
.st-key-geo_inspector_glass.ember-glass-hover::before,
.st-key-model_local_shap_glass.ember-glass-hover::before,
.ember-telemetry-strip.ember-glass-hover::before,
.ember-glass-panel.ember-glass-hover::before,
.ember-map-hud.ember-glass-hover::before,
.ember-glass-legend.ember-glass-hover::before,
.ember-table-wrap.ember-glass-hover::before,
.ember-card.ember-glass-hover::before,
[data-testid="stPlotlyChart"].ember-glass-hover::before {{
  opacity: 1;
}}

/* Chromium optical SVG displacement refraction (#ember-liquid-glass) */
.ember-chromium .st-key-geo_filter_toolbar,
.ember-chromium .st-key-reports_toolbar_glass,
.ember-chromium .ember-map-hud {{
  backdrop-filter: url(#ember-liquid-glass) blur(16px) saturate(180%) !important;
  -webkit-backdrop-filter: url(#ember-liquid-glass) blur(16px) saturate(180%) !important;
}}

.ember-chromium .st-key-reports_archive_glass,
.ember-chromium .st-key-report_reader_doc,
.ember-chromium .ember-telemetry-strip,
.ember-chromium .ember-glass-legend,
.ember-chromium .ember-table-wrap,
.ember-chromium .ember-card,
.ember-chromium [data-testid="stPlotlyChart"] {{
  backdrop-filter: url(#ember-liquid-glass) blur(20px) saturate(185%) !important;
  -webkit-backdrop-filter: url(#ember-liquid-glass) blur(20px) saturate(185%) !important;
}}

.ember-chromium .st-key-geo_inspector_glass,
.ember-chromium .st-key-model_local_shap_glass,
.ember-chromium .ember-glass-panel {{
  backdrop-filter: url(#ember-liquid-glass) blur(24px) saturate(190%) !important;
  -webkit-backdrop-filter: url(#ember-liquid-glass) blur(24px) saturate(190%) !important;
}}

.st-key-geo_inspector_glass:hover,
.st-key-model_local_shap_glass:hover {{
  border-color: {th['glass_specular']} !important;
}}

/* Segmented Frosted Liquid Glass Tabs */
[data-baseweb="tab-list"] {{
  display: inline-flex !important;
  flex-wrap: wrap;
  gap: 4px !important;
  padding: 4px !important;
  margin-bottom: 10px !important;
  background-color: {th['glass_ambient']} !important;
  backdrop-filter: blur(24px) saturate(180%);
  -webkit-backdrop-filter: blur(24px) saturate(180%);
  border: 1px solid {th['glass_edge_border']} !important;
  border-radius: 12px !important;
  box-shadow: inset 0 1px 0 {th['glass_specular']}, {th['ambient_shadow']} !important;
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
  position: relative;
  isolation: isolate;
  background-color: {th['glass_primary']};
  background-image: linear-gradient(150deg, {th['glass_sheen_top']} 0%, {th['transparent']} 36% 72%, {th['glass_blue_reflect']} 100%);
  backdrop-filter: blur(22px) saturate(185%);
  -webkit-backdrop-filter: blur(22px) saturate(185%);
  border: 1px solid {th['glass_edge_border']};
  border-radius: 20px;
  padding: 10px 10px 4px 10px;
  box-shadow:
    inset 1px 1px 0 {th['glass_specular']},
    inset -1px -1px 0 {th['glass_blue_edge']},
    inset 0 -3px 10px {th['glass_cyan_reflect']},
    {th['glass_shadow']};
  overflow: hidden;
  transition: border-color 180ms cubic-bezier(0.22, 1, 0.36, 1), box-shadow 180ms cubic-bezier(0.22, 1, 0.36, 1);
}}

.st-key-geo_inspector_glass [data-testid="stPlotlyChart"],
.st-key-model_local_shap_glass [data-testid="stPlotlyChart"],
.st-key-reports_archive_glass [data-testid="stPlotlyChart"],
.st-key-report_reader_doc [data-testid="stPlotlyChart"] {{
  background-color: transparent !important;
  background-image: none !important;
  backdrop-filter: none !important;
  -webkit-backdrop-filter: none !important;
  border: none !important;
  border-radius: 12px !important;
  padding: 0 !important;
  box-shadow: none !important;
}}

.st-key-geo_inspector_glass [data-testid="stPlotlyChart"]::before,
.st-key-geo_inspector_glass [data-testid="stPlotlyChart"]::after,
.st-key-model_local_shap_glass [data-testid="stPlotlyChart"]::before,
.st-key-model_local_shap_glass [data-testid="stPlotlyChart"]::after,
.st-key-reports_archive_glass [data-testid="stPlotlyChart"]::before,
.st-key-reports_archive_glass [data-testid="stPlotlyChart"]::after,
.st-key-report_reader_doc [data-testid="stPlotlyChart"]::before,
.st-key-report_reader_doc [data-testid="stPlotlyChart"]::after {{
  display: none !important;
}}

/* Expanders & JSON / Code blocks (subtle flush treatment inside inspectors) */
[data-testid="stExpander"],
[data-testid="stExpander"] details,
[data-testid="stExpanderDetails"] {{
  background-color: {th['glass_ambient']} !important;
  border-color: {th['hairline']} !important;
  color: {pal.text_primary} !important;
  border-radius: 12px !important;
}}

.st-key-geo_inspector_glass [data-testid="stExpander"],
.st-key-geo_inspector_glass [data-testid="stExpander"] details,
.st-key-geo_inspector_glass [data-testid="stExpanderDetails"] {{
  background-color: transparent !important;
  border: 1px solid {th['hairline']} !important;
  box-shadow: none !important;
}}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary:hover {{
  background-color: transparent !important;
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
  font-size: clamp(1.6rem, 3.1vw, 2.125rem);
  line-height: 1.18;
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

/* Header bar & provenance pills */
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

.ember-header-row > div {{
  min-width: 0;
  max-width: 100%;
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
  max-width: 100%;
  overflow: hidden;
  text-overflow: ellipsis;
}}

/* Primary telemetry strip */
.ember-telemetry-strip {{
  position: relative;
  isolation: isolate;
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  background-color: {th['glass_primary']};
  background-image: linear-gradient(150deg, {th['glass_sheen_top']} 0%, {th['transparent']} 36% 72%, {th['glass_blue_reflect']} 100%);
  backdrop-filter: blur(22px) saturate(185%);
  -webkit-backdrop-filter: blur(22px) saturate(185%);
  border: 1px solid {th['glass_edge_border']};
  border-radius: 18px;
  box-shadow:
    inset 1px 1px 0 {th['glass_specular']},
    inset -1px -1px 0 {th['glass_blue_edge']},
    inset 0 -3px 10px {th['glass_cyan_reflect']},
    {th['glass_shadow']};
  margin-bottom: 22px;
  overflow: hidden;
  transition: border-color 180ms ease-out, box-shadow 180ms ease-out;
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

/* Elevated floating glass inspector and over-map overlays */
.ember-glass-panel {{
  position: relative;
  isolation: isolate;
  background-color: {th['glass_elevated']};
  background-image: linear-gradient(148deg, {th['glass_sheen_top']} 0%, {th['transparent']} 34% 72%, {th['glass_blue_reflect']} 100%);
  backdrop-filter: blur(26px) saturate(190%);
  -webkit-backdrop-filter: blur(26px) saturate(190%);
  border: 1px solid {th['glass_elevated_border']};
  border-radius: 18px;
  box-shadow:
    inset 1px 1px 0 {th['glass_specular']},
    inset -1px -1px 0 {th['glass_blue_edge']},
    inset 0 -4px 12px {th['glass_cyan_reflect']},
    {th['elevated_shadow']};
  padding: 20px 22px;
  transition: box-shadow 200ms cubic-bezier(0.22, 1, 0.36, 1), border-color 180ms ease-out;
}}

[data-testid="stElementContainer"]:has(.ember-map-hud) {{
  position: relative !important;
  z-index: 30 !important;
  margin-bottom: -74px !important;
  padding: 14px 16px 0 16px !important;
  pointer-events: none;
}}

.ember-map-hud {{
  position: relative;
  isolation: isolate;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 12px;
  padding: 8px 13px;
  pointer-events: auto;
  background-color: {th['glass_hud']};
  background-image: linear-gradient(150deg, {th['glass_sheen_top']} 0%, {th['transparent']} 45%, {th['glass_blue_reflect']} 100%);
  backdrop-filter: blur(18px) saturate(185%);
  -webkit-backdrop-filter: blur(18px) saturate(185%);
  border: 1px solid {th['glass_border']};
  border-radius: 14px;
  text-shadow: {th['hud_text_shadow']};
  box-shadow:
    inset 1px 1px 0 {th['glass_specular']},
    inset -1px -1px 0 {th['glass_blue_edge']},
    {th['ambient_shadow']};
}}

.ember-glass-legend {{
  position: relative;
  isolation: isolate;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 12px;
  padding: 9px 13px;
  margin-top: 10px;
  background-color: {th['glass_legend']};
  background-image: linear-gradient(150deg, {th['glass_sheen_top']} 0%, {th['transparent']} 45%, {th['glass_blue_reflect']} 100%);
  backdrop-filter: blur(20px) saturate(185%);
  -webkit-backdrop-filter: blur(20px) saturate(185%);
  border: 1px solid {th['glass_border']};
  border-radius: 14px;
  text-shadow: {th['hud_text_shadow']};
  box-shadow:
    inset 1px 1px 0 {th['glass_specular']},
    inset -1px -1px 0 {th['glass_blue_edge']},
    {th['glass_shadow']};
}}

[data-testid="stElementContainer"]:has(.ember-glass-legend--floating) {{
  position: relative !important;
  z-index: 30 !important;
  margin-top: -102px !important;
  padding: 0 16px 20px 16px !important;
  pointer-events: none;
}}

.ember-glass-legend--floating {{
  margin-top: 0 !important;
  padding: 7px 11px !important;
  gap: 6px 10px !important;
  width: fit-content;
  max-width: calc(100% - 215px);
  pointer-events: auto;
}}

.ember-glass-legend--floating .ember-chip {{
  padding: 3px 8px !important;
  font-size: 0.72rem !important;
  gap: 4px !important;
}}

@media (max-width: 900px) {{
  [data-testid="stElementContainer"]:has(.ember-map-hud),
  [data-testid="stElementContainer"]:has(.ember-glass-legend--floating) {{
    margin-top: 0 !important;
    margin-bottom: 0 !important;
    padding: 0 !important;
  }}
  .ember-glass-legend--floating {{
    max-width: 100%;
    width: 100%;
    margin-top: 10px !important;
  }}
}}

/* Content section hairline separator */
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
  position: relative;
  isolation: isolate;
  background-color: {th['glass_primary']};
  background-image: linear-gradient(150deg, {th['glass_sheen_top']} 0%, {th['transparent']} 38% 72%, {th['glass_blue_reflect']} 100%);
  backdrop-filter: blur(22px) saturate(175%);
  -webkit-backdrop-filter: blur(22px) saturate(175%);
  border: 1px solid {th['glass_border']};
  border-radius: 14px;
  box-shadow: inset 1px 1px 0 {th['glass_specular']}, inset -1px -1px 0 {th['glass_blue_edge']}, {th['glass_shadow']};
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
  padding: 22px 26px !important;
}}

.st-key-report_reader_doc [data-testid="stMarkdownContainer"] p,
.st-key-report_reader_doc [data-testid="stMarkdownContainer"] li {{
  max-width: 74ch;
  line-height: 1.64;
  color: {pal.text_primary};
}}

.ember-card {{
  position: relative;
  isolation: isolate;
  background-color: {th['glass_primary']};
  background-image: linear-gradient(150deg, {th['glass_sheen_top']} 0%, {th['transparent']} 38% 72%, {th['glass_blue_reflect']} 100%);
  backdrop-filter: blur(20px) saturate(175%);
  -webkit-backdrop-filter: blur(20px) saturate(175%);
  border: 1px solid {th['glass_border']};
  border-radius: 16px;
  box-shadow: inset 1px 1px 0 {th['glass_specular']}, inset -1px -1px 0 {th['glass_blue_edge']}, {th['glass_shadow']};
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
  .st-key-geo_filter_toolbar,
  .st-key-reports_toolbar_glass,
  .st-key-reports_archive_glass,
  .st-key-geo_inspector_glass,
  .st-key-model_local_shap_glass,
  [data-testid="stPlotlyChart"],
  [data-baseweb="tab-list"],
  .st-key-report_reader_doc,
  .ember-telemetry-strip,
  .ember-glass-panel,
  .ember-map-hud,
  .ember-glass-legend,
  .ember-table-wrap,
  .ember-card {{
    background-color: {pal.surface_elevated} !important;
  }}
}}

@media (prefers-reduced-transparency: reduce) {{
  [data-testid="stSidebar"],
  .st-key-geo_filter_toolbar,
  .st-key-reports_toolbar_glass,
  .st-key-reports_archive_glass,
  .st-key-geo_inspector_glass,
  .st-key-model_local_shap_glass,
  [data-testid="stPlotlyChart"],
  [data-baseweb="tab-list"],
  .st-key-report_reader_doc,
  .ember-telemetry-strip,
  .ember-glass-panel,
  .ember-map-hud,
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
    padding: 2.85rem 0.9rem 2rem 0.9rem !important;
  }}
  [data-testid="stHorizontalBlock"] {{
    flex-direction: column !important;
  }}
  [data-testid="stHorizontalBlock"] > div {{
    width: 100% !important;
    flex: 1 1 100% !important;
  }}
  /* Minimum 44px touch targets across mobile and tablet navigation and controls */
  .stButton > button,
  .stDownloadButton > button,
  [data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button,
  [data-testid="stSidebar"] [class*="st-key-appearance_btn_"] button,
  [data-testid="stSidebar"] .st-key-sidebar_refresh_btn button,
  [data-testid="stExpandSidebarButton"],
  [data-testid="stSidebarCollapseButton"] button,
  [data-baseweb="tab"],
  [data-testid="stSelectbox"] > div > div,
  [data-testid="stDateInputField"],
  [data-testid="stNumberInput"] > div > div {{
    min-height: 44px !important;
  }}
  [data-testid="stExpandSidebarButton"],
  [data-testid="stSidebarCollapseButton"] button {{
    min-width: 44px !important;
  }}
  .ember-header-row {{
    gap: 10px;
    margin-bottom: 14px;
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
