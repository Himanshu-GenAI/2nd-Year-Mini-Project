"""EMBER CSS injection generated strictly from theme.py tokens.

Selectors verified against Streamlit 1.67.0 using stable data-testid attributes.
"""

from __future__ import annotations

from src.dashboard.theme import DERIVED, FONT_STACK, MONO_STACK, PALETTE


def build_ember_css() -> str:
    """Return the complete EMBER dark stylesheet parameterized by PALETTE tokens."""
    return f"""
<style>
:root {{
  --ember-bg: {PALETTE.background};
  --ember-sidebar: {PALETTE.sidebar};
  --ember-surface: {PALETTE.surface};
  --ember-elevated: {PALETTE.surface_elevated};
  --ember-border: {PALETTE.border};
  --ember-text: {PALETTE.text_primary};
  --ember-text-sec: {PALETTE.text_secondary};
  --ember-accent: {PALETTE.accent};
  --ember-focus: {DERIVED['focus_ring']};
  --ember-hover: {DERIVED['hover_overlay']};
}}

/* Global obsidian canvas */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
  background-color: {PALETTE.background} !important;
  color: {PALETTE.text_primary} !important;
  font-family: {FONT_STACK} !important;
  font-size: 15px;
  line-height: 1.46;
  -webkit-font-smoothing: antialiased;
}}

[data-testid="stHeader"] {{
  background: {PALETTE.background} !important;
  border-bottom: 1px solid {PALETTE.border};
}}

[data-testid="stToolbar"], [data-testid="stDeployButton"] {{
  visibility: hidden;
}}

/* Main block container */
[data-testid="stMainBlockContainer"] {{
  max-width: 1400px !important;
  padding-top: 1.5rem !important;
  padding-bottom: 3rem !important;
}}

/* Sidebar shell */
[data-testid="stSidebar"] {{
  background-color: {PALETTE.sidebar} !important;
  border-right: 1px solid {PALETTE.border} !important;
}}

[data-testid="stSidebar"] [data-testid="stSidebarNav"] {{
  display: none !important;
}}

/* Sidebar nav buttons */
[data-testid="stSidebar"] .stButton > button {{
  width: 100%;
  justify-content: flex-start !important;
  min-height: 44px !important;
  padding: 0.6rem 0.85rem !important;
  border-radius: 10px !important;
  border: 1px solid transparent !important;
  background-color: transparent !important;
  color: {PALETTE.text_secondary} !important;
  font-weight: 500 !important;
  font-size: 0.92rem !important;
  text-align: left !important;
  transition: background-color 180ms ease-out, border-color 180ms ease-out, color 180ms ease-out;
}}

[data-testid="stSidebar"] .stButton > button:hover {{
  background-color: {DERIVED['hover_overlay']} !important;
  color: {PALETTE.text_primary} !important;
}}

[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
  background-color: {PALETTE.surface_elevated} !important;
  color: {PALETTE.text_primary} !important;
  border-color: {PALETTE.border} !important;
  border-left: 3px solid {PALETTE.accent} !important;
  font-weight: 600 !important;
}}

/* General interactive buttons & touch targets >= 44px */
.stButton > button,
.stDownloadButton > button {{
  min-height: 44px !important;
  border-radius: 10px !important;
  border: 1px solid {PALETTE.border} !important;
  background-color: {PALETTE.surface_elevated} !important;
  color: {PALETTE.text_primary} !important;
  font-weight: 500 !important;
  font-size: 0.9rem !important;
  transition: background-color 180ms ease-out, border-color 180ms ease-out;
}}

.stButton > button:hover,
.stDownloadButton > button:hover {{
  background-color: {DERIVED['active_overlay']} !important;
  border-color: {PALETTE.accent} !important;
}}

.stButton > button[kind="primary"]:not([data-testid="stSidebar"] *) ,
.stDownloadButton > button[kind="primary"] {{
  background-color: {PALETTE.accent} !important;
  border-color: {PALETTE.accent} !important;
  color: {PALETTE.background} !important;
  font-weight: 600 !important;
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
  border-color: {PALETTE.border} !important;
  color: {PALETTE.text_primary} !important;
  border-radius: 10px !important;
  min-height: 44px !important;
}}

/* Bordered containers styled as Apple dark surface cards */
[data-testid="stVerticalBlockBorderWrapper"] {{
  background-color: {PALETTE.surface} !important;
  border: 1px solid {PALETTE.border} !important;
  border-radius: 16px !important;
  padding: 0.35rem !important;
}}

/* Tabs */
[data-baseweb="tab-list"] {{
  gap: 0.5rem;
  border-bottom: 1px solid {PALETTE.border};
}}

[data-baseweb="tab"] {{
  min-height: 44px;
  color: {PALETTE.text_secondary} !important;
  font-weight: 500;
}}

[data-baseweb="tab"][aria-selected="true"] {{
  color: {PALETTE.text_primary} !important;
  border-bottom-color: {PALETTE.accent} !important;
}}

/* Expanders */
[data-testid="stExpander"] {{
  background-color: {PALETTE.surface} !important;
  border: 1px solid {PALETTE.border} !important;
  border-radius: 12px !important;
}}

/* Typography scale */
.ember-display {{
  font-size: 2rem;
  line-height: 2.375rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: {PALETTE.text_primary};
  margin: 0;
}}

.ember-title {{
  font-size: 1.375rem;
  line-height: 1.75rem;
  font-weight: 600;
  letter-spacing: -0.015em;
  color: {PALETTE.text_primary};
  margin: 0;
}}

.ember-headline {{
  font-size: 1.0625rem;
  line-height: 1.5rem;
  font-weight: 600;
  color: {PALETTE.text_primary};
  margin: 0;
}}

.ember-body {{
  font-size: 0.9375rem;
  line-height: 1.375rem;
  font-weight: 400;
  color: {PALETTE.text_primary};
}}

.ember-caption {{
  font-size: 0.75rem;
  line-height: 1rem;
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

/* Reusable card & component classes */
.ember-card {{
  background-color: {PALETTE.surface};
  border: 1px solid {PALETTE.border};
  border-radius: 16px;
  padding: 20px 22px;
  margin-bottom: 16px;
}}

.ember-card-elevated {{
  background-color: {PALETTE.surface_elevated};
  border: 1px solid {PALETTE.border};
  border-radius: 16px;
  padding: 20px 22px;
}}

.ember-chip {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  border: 1px solid {PALETTE.border};
  white-space: nowrap;
}}

.ember-fallback-banner {{
  background-color: {DERIVED['warning_banner_bg']};
  border: 1px solid {DERIVED['warning_banner_border']};
  border-left: 3px solid {PALETTE.risk_moderate};
  border-radius: 12px;
  padding: 12px 16px;
  margin-bottom: 20px;
  color: {PALETTE.text_primary};
  font-size: 0.875rem;
}}

.ember-header-row {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
  padding-bottom: 16px;
  margin-bottom: 24px;
  border-bottom: 1px solid {PALETTE.border};
}}

.ember-skeleton {{
  background-color: {PALETTE.surface_elevated};
  border: 1px solid {PALETTE.border};
  border-radius: 12px;
}}

/* Monospace code spans — restrained dark pill instead of default Streamlit green */
code {{
  font-family: {MONO_STACK} !important;
  color: {PALETTE.text_primary} !important;
  background-color: {PALETTE.surface_elevated} !important;
  border: 1px solid {PALETTE.border} !important;
  border-radius: 6px !important;
  padding: 0.1rem 0.35rem !important;
}}

/* Saved static diagnostics (e.g. Matplotlib reliability curve) */
[data-testid="stImage"] img {{
  border-radius: 10px !important;
  border: 1px solid {PALETTE.border} !important;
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

/* Responsive stacking below 900px and compact mobile 390px */
@media (max-width: 900px) {{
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
</style>
"""
