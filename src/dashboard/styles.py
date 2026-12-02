"""EMBER CSS design system generated strictly from theme.py tokens.

Designed desktop-first (1440px & 1920px) with full-width canvas, macOS source-list
sidebar navigation with monochrome vector glyphs, hairline surface hierarchy, and
responsive mobile fallback below 900px.
"""

from __future__ import annotations

from urllib.parse import quote

from src.dashboard.theme import DERIVED, FONT_STACK, MONO_STACK, PALETTE


def _svg_mask_uri(svg_inner: str) -> str:
    """Encode an SVG fragment as a CSS mask-image data URI with zero hex literals."""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="black" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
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


def build_ember_css() -> str:
    """Return the complete EMBER dark stylesheet parameterized strictly by theme.py."""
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
  opacity: 0.85;
}}
.st-key-sidebar_nav_{idx} button[kind="primary"]::before {{
  background-color: {PALETTE.accent} !important;
  opacity: 1;
}}"""
        for idx, mask_uri in _NAV_MASKS.items()
    )

    return f"""
<style>
:root {{
  --ember-bg: {PALETTE.background};
  --ember-sidebar: {PALETTE.sidebar};
  --ember-surface: {PALETTE.surface};
  --ember-elevated: {PALETTE.surface_elevated};
  --ember-border: {PALETTE.border};
  --ember-hairline: {DERIVED['hairline']};
  --ember-text: {PALETTE.text_primary};
  --ember-text-sec: {PALETTE.text_secondary};
  --ember-accent: {PALETTE.accent};
  --ember-focus: {DERIVED['focus_ring']};
  --ember-hover: {DERIVED['hover_overlay']};
}}

/* Global charcoal canvas */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
  background-color: {PALETTE.background} !important;
  color: {PALETTE.text_primary} !important;
  font-family: {FONT_STACK} !important;
  font-size: 15px;
  line-height: 1.48;
  -webkit-font-smoothing: antialiased;
}}

/* Remove Streamlit top chrome bar & decoration while preserving sidebar toggle */
[data-testid="stHeader"] {{
  background: transparent !important;
  border-bottom: none !important;
  height: 2.25rem !important;
}}

[data-testid="stToolbar"],
[data-testid="stDeployButton"],
[data-testid="stDecoration"],
#MainMenu,
footer {{
  display: none !important;
}}

/* Full-width desktop canvas (eliminates narrow centered container) */
[data-testid="stMainBlockContainer"] {{
  max-width: none !important;
  width: 100% !important;
  padding: 0.75rem 2.25rem 3rem 2.25rem !important;
}}

/* Fixed macOS-grade 260px sidebar on desktop */
[data-testid="stSidebar"] {{
  background-color: {PALETTE.sidebar} !important;
  border-right: 1px solid {DERIVED['hairline']} !important;
}}

@media (min-width: 901px) {{
  [data-testid="stSidebar"] {{
    min-width: 260px !important;
    max-width: 260px !important;
  }}
}}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
  padding: 1.15rem 0.9rem 1.25rem 0.9rem !important;
}}

[data-testid="stSidebar"] [data-testid="stSidebarNav"] {{
  display: none !important;
}}

/* Source-list navigation buttons */
[data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button {{
  width: 100%;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: flex-start !important;
  min-height: 40px !important;
  padding: 0.5rem 0.75rem !important;
  margin-bottom: 2px !important;
  border-radius: 9px !important;
  border: 1px solid transparent !important;
  background-color: transparent !important;
  color: {PALETTE.text_secondary} !important;
  font-weight: 500 !important;
  font-size: 0.89rem !important;
  text-align: left !important;
  transition: background-color 150ms ease-out, color 150ms ease-out;
}}

[data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button:hover {{
  background-color: {DERIVED['hover_overlay']} !important;
  color: {PALETTE.text_primary} !important;
}}

[data-testid="stSidebar"] [class*="st-key-sidebar_nav_"] button[kind="primary"] {{
  background-color: {DERIVED['active_overlay']} !important;
  color: {PALETTE.text_primary} !important;
  border-color: transparent !important;
  box-shadow: inset 2.5px 0 0 {PALETTE.accent} !important;
  font-weight: 600 !important;
}}

{nav_icon_rules}

/* General interactive buttons & touch targets */
.stButton > button,
.stDownloadButton > button {{
  min-height: 40px !important;
  border-radius: 9px !important;
  border: 1px solid {DERIVED['hairline']} !important;
  background-color: {PALETTE.surface_elevated} !important;
  color: {PALETTE.text_primary} !important;
  font-weight: 500 !important;
  font-size: 0.875rem !important;
  transition: background-color 150ms ease-out, border-color 150ms ease-out;
}}

.stButton > button:hover,
.stDownloadButton > button:hover {{
  background-color: {DERIVED['active_overlay']} !important;
  border-color: {PALETTE.border} !important;
}}

.stButton > button[kind="primary"]:not([data-testid="stSidebar"] *),
.stDownloadButton > button[kind="primary"] {{
  background-color: {PALETTE.accent} !important;
  border-color: {PALETTE.accent} !important;
  color: {PALETTE.background} !important;
  font-weight: 600 !important;
}}

/* Sidebar utility refresh link-button */
[data-testid="stSidebar"] .st-key-sidebar_refresh_btn button {{
  min-height: 36px !important;
  background-color: transparent !important;
  border: 1px solid {DERIVED['hairline']} !important;
  color: {PALETTE.text_secondary} !important;
  font-size: 0.82rem !important;
}}

[data-testid="stSidebar"] .st-key-sidebar_refresh_btn button:hover {{
  color: {PALETTE.text_primary} !important;
  background-color: {DERIVED['hover_overlay']} !important;
}}

/* Focus accessibility rings */
button:focus-visible,
a:focus-visible,
input:focus-visible,
select:focus-visible,
[tabindex]:focus-visible {{
  outline: 2px solid {PALETTE.accent} !important;
  box-shadow: 0 0 0 4px {DERIVED['focus_ring']} !important;
  outline-offset: 1px !important;
}}

/* Inputs & selectboxes */
[data-baseweb="select"] > div,
[data-testid="stDateInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {{
  background-color: {PALETTE.surface} !important;
  border-color: {DERIVED['hairline']} !important;
  color: {PALETTE.text_primary} !important;
  border-radius: 9px !important;
  min-height: 40px !important;
}}

/* Soften any Streamlit bordered container to hairline surface instead of boxy wireframes */
[data-testid="stVerticalBlockBorderWrapper"] {{
  background-color: {PALETTE.surface} !important;
  border: 1px solid {DERIVED['hairline']} !important;
  border-radius: 14px !important;
  padding: 0.5rem 0.65rem !important;
}}

/* Tabs */
[data-baseweb="tab-list"] {{
  gap: 1rem;
  border-bottom: 1px solid {DERIVED['hairline']};
}}

[data-baseweb="tab"] {{
  min-height: 40px;
  color: {PALETTE.text_secondary} !important;
  font-weight: 500;
  font-size: 0.875rem !important;
}}

[data-baseweb="tab"][aria-selected="true"] {{
  color: {PALETTE.text_primary} !important;
  border-bottom-color: {PALETTE.accent} !important;
}}

/* Expanders */
[data-testid="stExpander"] {{
  background-color: {PALETTE.surface} !important;
  border: 1px solid {DERIVED['hairline']} !important;
  border-radius: 10px !important;
}}

/* Typography scale */
.ember-display {{
  font-size: 2rem;
  line-height: 2.3rem;
  font-weight: 600;
  letter-spacing: -0.025em;
  color: {PALETTE.text_primary};
  margin: 0;
}}

.ember-title {{
  font-size: 1.25rem;
  line-height: 1.65rem;
  font-weight: 600;
  letter-spacing: -0.015em;
  color: {PALETTE.text_primary};
  margin: 0;
}}

.ember-headline {{
  font-size: 1.05rem;
  line-height: 1.45rem;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: {PALETTE.text_primary};
  margin: 0;
}}

.ember-eyebrow {{
  font-size: 0.6875rem;
  line-height: 1rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: {DERIVED['text_muted']};
}}

.ember-body {{
  font-size: 0.9375rem;
  line-height: 1.5rem;
  font-weight: 400;
  color: {PALETTE.text_primary};
}}

.ember-caption {{
  font-size: 0.8125rem;
  line-height: 1.2rem;
  font-weight: 400;
  color: {PALETTE.text_secondary};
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
  border-bottom: 1px solid {DERIVED['hairline']};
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
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
  border: 1px solid {DERIVED['hairline']};
  white-space: nowrap;
}}

/* Apple Stocks-inspired integrated 4-metric telemetry strip */
.ember-telemetry-strip {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  background-color: {PALETTE.surface};
  border: 1px solid {DERIVED['hairline']};
  border-radius: 14px;
  margin-bottom: 22px;
  overflow: hidden;
}}

.ember-telemetry-cell {{
  padding: 16px 22px;
  border-right: 1px solid {DERIVED['hairline']};
  min-width: 0;
}}

.ember-telemetry-cell:last-child {{
  border-right: none;
}}

.ember-telemetry-value {{
  font-size: 1.8rem;
  line-height: 2.15rem;
  font-weight: 600;
  letter-spacing: -0.025em;
  margin-top: 6px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}

/* Subtle surface & hairline structural utilities (replaces boxed cards) */
.ember-panel {{
  background-color: {PALETTE.surface};
  border: 1px solid {DERIVED['hairline']};
  border-radius: 14px;
  padding: 20px 22px;
}}

.ember-hairline-top {{
  border-top: 1px solid {DERIVED['hairline']};
  padding-top: 22px;
  margin-top: 22px;
}}

.ember-watchlist-row {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 10px 2px;
  border-bottom: 1px solid {DERIVED['hairline_soft']};
}}

.ember-watchlist-row:last-child {{
  border-bottom: none;
}}

.ember-summary-lead {{
  font-size: 0.9375rem;
  line-height: 1.55;
  color: {PALETTE.text_secondary};
  padding-bottom: 16px;
  margin-bottom: 14px;
  border-bottom: 1px solid {DERIVED['hairline']};
}}

/* Thin inline warning / fallback bar */
.ember-fallback-banner {{
  background-color: {DERIVED['warning_banner_bg']};
  border: 1px solid {DERIVED['warning_banner_border']};
  border-left: 3px solid {PALETTE.risk_moderate};
  border-radius: 10px;
  padding: 10px 16px;
  margin-bottom: 18px;
  color: {PALETTE.text_primary};
  font-size: 0.85rem;
}}

/* Editorial reader measure on Intelligence Reports */
.ember-prose-reader,
.st-key-report_reader_doc [data-testid="stMarkdownContainer"] p,
.st-key-report_reader_doc [data-testid="stMarkdownContainer"] li {{
  max-width: 74ch;
  line-height: 1.6;
}}

.ember-card {{
  background-color: {PALETTE.surface};
  border: 1px solid {DERIVED['hairline']};
  border-radius: 12px;
  padding: 16px 20px;
  margin-bottom: 14px;
}}

.ember-card-elevated {{
  background-color: {PALETTE.surface_elevated};
  border-radius: 10px;
  padding: 14px 16px;
}}

.ember-skeleton {{
  background-color: {PALETTE.surface_elevated};
  border: 1px solid {DERIVED['hairline']};
  border-radius: 10px;
}}

/* Monospace code spans */
code {{
  font-family: {MONO_STACK} !important;
  color: {PALETTE.text_primary} !important;
  background-color: {PALETTE.surface_elevated} !important;
  border: 1px solid {DERIVED['hairline']} !important;
  border-radius: 6px !important;
  padding: 0.1rem 0.35rem !important;
}}

/* Diagnostic image borders */
[data-testid="stImage"] img {{
  border-radius: 10px !important;
  border: 1px solid {DERIVED['hairline']} !important;
}}

/* Scrollbar styling */
::-webkit-scrollbar {{
  width: 8px;
  height: 8px;
}}
::-webkit-scrollbar-track {{
  background: {PALETTE.background};
}}
::-webkit-scrollbar-thumb {{
  background: {PALETTE.border};
  border-radius: 999px;
}}

/* Reduced motion */
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    animation-duration: 0.01ms !important;
    transition-duration: 0.01ms !important;
  }}
}}

/* Tablet / intermediate responsive adjustments */
@media (max-width: 1120px) {{
  [data-testid="stMainBlockContainer"] {{
    padding: 0.75rem 1.4rem 2.5rem 1.4rem !important;
  }}
  .ember-telemetry-strip {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}
  .ember-telemetry-cell:nth-child(2) {{
    border-right: none;
  }}
  .ember-telemetry-cell:nth-child(1),
  .ember-telemetry-cell:nth-child(2) {{
    border-bottom: 1px solid {DERIVED['hairline']};
  }}
}}

/* Mobile responsive stacking below 900px */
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
    font-size: 1.625rem;
    line-height: 2rem;
  }}
}}

@media (max-width: 520px) {{
  .ember-telemetry-strip {{
    grid-template-columns: 1fr;
  }}
  .ember-telemetry-cell {{
    border-right: none !important;
    border-bottom: 1px solid {DERIVED['hairline']};
  }}
  .ember-telemetry-cell:last-child {{
    border-bottom: none;
  }}
}}
</style>
"""
