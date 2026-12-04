"""SVG optical refraction filters, spatial backdrop geometry & lightweight JS runtime."""

from __future__ import annotations

from urllib.parse import quote

import streamlit.components.v1 as components

from src.dashboard.theme import get_theme


def build_ambient_grid_svg_uri(appearance: str = "light") -> str:
    """Return subtle 0.5-degree coordinate graticule & contour ring SVG URI for glass refraction."""
    th = get_theme(appearance)
    grid_line = th["canvas_grid_line"]
    grid_accent = th["canvas_grid_accent"]
    dot_col = th["env_mesh_dot"]

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="900" viewBox="0 0 1440 900" fill="none">'
        '<defs>'
        '<pattern id="g" width="90" height="90" patternUnits="userSpaceOnUse">'
        f'<path d="M90 0H0V90" stroke="{grid_line}" stroke-width="1"/>'
        f'<path d="M87 0h6M0 87v6" stroke="{dot_col}" stroke-width="1.2" stroke-linecap="round"/>'
        '</pattern>'
        '</defs>'
        '<rect width="1440" height="900" fill="url(#g)"/>'
        f'<circle cx="190" cy="240" r="210" stroke="{grid_accent}" stroke-width="1.1"/>'
        f'<circle cx="190" cy="240" r="320" stroke="{grid_line}" stroke-width="1"/>'
        f'<circle cx="1160" cy="520" r="240" stroke="{grid_accent}" stroke-width="1.1"/>'
        f'<circle cx="1160" cy="520" r="370" stroke="{grid_line}" stroke-width="1"/>'
        f'<path d="M-80 680 Q 420 510 860 660 T 1520 560" stroke="{grid_accent}" stroke-width="1.15" fill="none"/>'
        '</svg>'
    )
    return f'url("data:image/svg+xml;utf8,{quote(svg)}")'


def liquid_glass_svg_defs_html() -> str:
    """Return zero-footprint inline SVG refraction filter definitions for Liquid Glass surfaces."""
    return (
        '<svg id="ember-liquid-svg" aria-hidden="true" width="0" height="0" '
        'style="position:fixed;left:-9999px;top:-9999px;width:0;height:0;opacity:0;pointer-events:none;overflow:hidden;">'
        "<defs>"
        '<filter id="ember-liquid-glass" x="-8%" y="-8%" width="116%" height="116%" color-interpolation-filters="sRGB">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.008 0.011" numOctaves="2" seed="7" result="noise"/>'
        '<feGaussianBlur in="noise" stdDeviation="2.6" result="softNoise"/>'
        '<feDisplacementMap in="SourceGraphic" in2="softNoise" scale="7" xChannelSelector="R" yChannelSelector="G"/>'
        "</filter>"
        "</defs>"
        "</svg>"
    )


_GLASS_RUNTIME_HTML = """
<script>
(() => {
  try {
    const pWin = window.parent;
    const pDoc = pWin && pWin.document;
    if (!pDoc) return;

    const ua = navigator.userAgentData;
    const isChromium = ua && Array.isArray(ua.brands)
      ? ua.brands.some(b => /Chrom|Edge|Opera|Brave/i.test(b.brand))
      : /Chrome|Chromium|Edg/i.test(navigator.userAgent || "");
    if (isChromium) {
      pDoc.documentElement.classList.add("ember-chromium");
    }

    if (pWin.__emberLiquidGlassWired) return;
    pWin.__emberLiquidGlassWired = true;

    const SELECTOR = [
      '[data-testid="stSidebar"]',
      '.ember-telemetry-strip',
      '.ember-glass-panel',
      '.ember-map-hud',
      '.ember-glass-legend',
      '.st-key-geo_filter_toolbar',
      '.st-key-geo_inspector_glass',
      '.st-key-model_local_shap_glass',
      '.st-key-reports_toolbar_glass',
      '.st-key-reports_archive_glass',
      '.st-key-report_reader_doc',
      '[data-testid="stPlotlyChart"]',
      '.ember-table-wrap',
      '.ember-card'
    ].join(',');

    const reduceMq = pWin.matchMedia ? pWin.matchMedia('(prefers-reduced-motion: reduce)') : null;
    let rafId = 0;
    let lastX = 0;
    let lastY = 0;
    let activeEl = null;

    const clearHover = () => {
      if (activeEl) {
        activeEl.classList.remove('ember-glass-hover');
        activeEl = null;
      }
    };

    pDoc.addEventListener('pointermove', (ev) => {
      if (reduceMq && reduceMq.matches) return;
      const target = ev.target && ev.target.closest ? ev.target.closest(SELECTOR) : null;
      if (!target) {
        clearHover();
        return;
      }
      if (activeEl && activeEl !== target) {
        activeEl.classList.remove('ember-glass-hover');
      }
      activeEl = target;
      lastX = ev.clientX;
      lastY = ev.clientY;
      if (rafId) return;
      rafId = pWin.requestAnimationFrame(() => {
        rafId = 0;
        if (!activeEl) return;
        const rect = activeEl.getBoundingClientRect();
        activeEl.style.setProperty('--mx', `${Math.round(lastX - rect.left)}px`);
        activeEl.style.setProperty('--my', `${Math.round(lastY - rect.top)}px`);
        activeEl.classList.add('ember-glass-hover');
      });
    }, { passive: true });

    pDoc.addEventListener('pointerleave', clearHover, { passive: true });
  } catch (err) {
    /* Graceful fallback if cross-origin isolation blocks parent access */
  }
})();
</script>
"""


def render_liquid_glass_runtime() -> None:
    """Mount lightweight parent-document JS for Chromium SVG refraction & cursor glass sheen."""
    components.html(_GLASS_RUNTIME_HTML, height=0, width=0)
