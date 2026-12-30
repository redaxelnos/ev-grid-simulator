"""Accessible dark-theme CSS tokens and helpers for EV Grid Command Terminal."""

from __future__ import annotations
Re-exports shared theme utilities from ``ev_grid_shared.theme`` to preserve
backwards compatibility for local imports and tests.
Provides WCAG 2.2 Level AA compliant color tokens (SC 1.4.3, SC 1.4.11),
relative ``rem`` typography (SC 1.4.4), and explicit two-color
``:focus-visible`` rings (SC 2.4.7, Techniques C40 and C45).
"""

from __future__ import annotations

# Verified WCAG 2.2 Level AA dark-surface color tokens.
# Contrast ratios on #0d1117 (bg_primary) / #161b22 (bg_secondary):
#   - text_primary (#c9d1d9): 12.26:1 / 11.21:1 (passes G18 >= 4.5:1)
#   - text_muted (#8b949e):    6.15:1 /  5.62:1 (passes G18 >= 4.5:1)
#   - text_bright (#ffffff):  18.92:1 / 17.30:1 (passes G18 >= 4.5:1)
#   - metric_value (#f0f6fc): 17.80:1 / 16.27:1 (passes G18 >= 4.5:1 & G145 >= 3.0:1)
#   - metric_alert (#ff7b72):  7.51:1 /  6.87:1 (passes G18 >= 4.5:1)
#   - metric_warning (#f5a623): 9.65:1 / 8.82:1 (passes G18 >= 4.5:1)
#   - accent_primary (#58a6ff): 7.49:1 /  6.85:1 (passes G18 >= 4.5:1)
#   - accent_soft (#a5d6ff):  12.31:1 / 11.25:1 (passes G18 >= 4.5:1)
#   - border_subtle (#6e7681): 4.12:1 /  3.77:1 (passes SC 1.4.11 >= 3.0:1)
#   - badge_fg (#58a6ff) on badge_bg (#1f2937): 5.81:1 (passes G18 >= 4.5:1)
#   - focus_ring (#58a6ff) on focus_offset (#0d1117): 7.49:1 (passes C40 >= 3.0:1)
#   - focus_ring_light (#1f6feb) on #ffffff: 4.63:1 (passes SC 1.4.11 >= 3.0:1)
THEME_TOKENS: dict[str, str] = {
    "bg_primary": "#0d1117",
    "bg_secondary": "#161b22",
    "text_primary": "#c9d1d9",
    "text_muted": "#8b949e",
    "text_bright": "#ffffff",
    "metric_value": "#f0f6fc",
    "metric_alert": "#ff7b72",
    "metric_warning": "#f5a623",
    "accent_primary": "#58a6ff",
    "accent_soft": "#a5d6ff",
    "border_subtle": "#6e7681",
    "badge_bg": "#1f2937",
    "badge_fg": "#58a6ff",
    "focus_ring": "#58a6ff",
    "focus_offset": "#0d1117",
    "focus_ring_light": "#1f6feb",
}


def get_accessible_css(include_iso_badge: bool = False) -> str:
    """Return the accessible ``<style>`` block for the dark command terminal."""
    t = THEME_TOKENS
    badge_css = ""
    if include_iso_badge:
        badge_css = """
    .iso-badge {
        background-color: var(--grid-badge-bg);
        color: var(--grid-text-primary);
        padding: 0.25rem 0.625rem;
        border-radius: 0.25rem;
        font-size: 0.875rem;
        line-height: 1.4;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        border: 1px solid var(--grid-border);
        display: inline-block;
        margin: 0.125rem;
        max-width: 100%;
        white-space: normal;
        overflow-wrap: break-word;
    }
    .iso-badge code {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.8125rem;
        color: var(--grid-badge-fg);
    }
"""

    return f"""
<style>
    :root {{
        --grid-bg-primary: {t["bg_primary"]};
        --grid-bg-secondary: {t["bg_secondary"]};
        --grid-text-primary: {t["text_primary"]};
        --grid-text-muted: {t["text_muted"]};
        --grid-text-bright: {t["text_bright"]};
        --grid-metric-value: {t["metric_value"]};
        --grid-metric-alert: {t["metric_alert"]};
        --grid-metric-warning: {t["metric_warning"]};
        --grid-accent-primary: {t["accent_primary"]};
        --grid-accent-soft: {t["accent_soft"]};
        --grid-border: {t["border_subtle"]};
        --grid-badge-bg: {t["badge_bg"]};
        --grid-badge-fg: {t["badge_fg"]};
        --grid-focus-ring: {t["focus_ring"]};
        --grid-focus-offset: {t["focus_offset"]};
        --grid-focus-ring-light: {t["focus_ring_light"]};
    }}

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {{
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        font-variant-numeric: tabular-nums;
        font-size: 1.75rem;
        line-height: 1.25;
        color: var(--grid-metric-value);
        white-space: normal;
        overflow: visible;
        overflow-wrap: anywhere;
    }}

    .st-key-critical_kpi_alert [data-testid="stMetricValue"],
    .st-key-critical_kpi_alert [data-testid="stMetricValue"] > div {{
        color: var(--grid-metric-alert);
    }}

    .st-key-critical_kpi_alert [data-testid="stMetric"] {{
        border-left: 0.1875rem solid var(--grid-metric-warning);
        padding-left: 0.75rem;
    }}

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] > div,
    [data-testid="stMetricLabel"] p {{
        font-size: 0.875rem;
        line-height: 1.4;
        text-transform: uppercase;
        letter-spacing: 0.0625rem;
        color: var(--grid-text-muted);
        white-space: normal;
        overflow: visible;
        text-overflow: clip;
    }}

    hr {{
        border-color: var(--grid-border);
        margin: 0.5rem 0;
    }}
{badge_css}
    /* WCAG 2.2 SC 2.4.7 & SC 1.4.11 Focus Visible (Techniques C45 + C40 two-color ring, prevents F78) */
    button:focus-visible,
    [role="button"]:focus-visible,
    a:focus-visible,
    input:focus-visible,
    textarea:focus-visible,
    select:focus-visible,
    [role="combobox"]:focus-visible,
    [role="slider"]:focus-visible,
    [data-testid="stExpander"] summary:focus-visible,
    [data-testid="stCheckbox"] label:has(input:focus-visible),
    [data-testid="stRadio"] label:has(input:focus-visible),
    div[data-baseweb="select"]:has(:focus-visible),
    div[data-baseweb="input"]:has(:focus-visible),
    [tabindex]:focus-visible {{
        outline: 2px solid var(--grid-focus-ring) !important;
        outline-offset: 2px !important;
        box-shadow: 0 0 0 2px var(--grid-focus-offset), 0 0 0 4px var(--grid-focus-ring) !important;
        border-radius: 0.25rem;
    }}

    @media (prefers-color-scheme: light) {{
        button:focus-visible,
        [role="button"]:focus-visible,
        a:focus-visible,
        input:focus-visible,
        textarea:focus-visible,
        select:focus-visible,
        [role="combobox"]:focus-visible,
        [role="slider"]:focus-visible,
        [data-testid="stExpander"] summary:focus-visible,
        [data-testid="stCheckbox"] label:has(input:focus-visible),
        [data-testid="stRadio"] label:has(input:focus-visible),
        div[data-baseweb="select"]:has(:focus-visible),
        div[data-baseweb="input"]:has(:focus-visible),
        [tabindex]:focus-visible {{
            outline: 2px solid var(--grid-focus-ring-light) !important;
            outline-offset: 2px !important;
            box-shadow: 0 0 0 2px var(--grid-focus-offset), 0 0 0 4px var(--grid-focus-ring-light) !important;
        }}
    }}
</style>
"""


def inject_accessible_theme(include_iso_badge: bool = False) -> None:
    """Inject the accessible CSS stylesheet into the active Streamlit page."""
    import streamlit as st

    st.markdown(get_accessible_css(include_iso_badge=include_iso_badge), unsafe_allow_html=True)


def get_pydeck_tooltip_style() -> dict[str, str]:
    """Return WCAG-compliant PyDeck tooltip style with paired colors and rem sans-serif sizing."""
    return {
        "color": THEME_TOKENS["text_bright"],
        "backgroundColor": THEME_TOKENS["bg_primary"],
        "border": f"1px solid {THEME_TOKENS['border_subtle']}",
        "fontFamily": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        "fontSize": "0.875rem",
        "lineHeight": "1.45",
        "padding": "0.625rem 0.75rem",
    }
from ev_grid_shared.theme import (
    THEME_TOKENS,
    get_accessible_css,
    get_pydeck_tooltip_style,
    inject_accessible_theme,
)

__all__ = [
    "THEME_TOKENS",
    "get_accessible_css",
    "get_pydeck_tooltip_style",
    "inject_accessible_theme",
]

# Verified WCAG 2.2 Level AA dark-surface color tokens.
# Contrast ratios on #0d1117 (bg_primary) / #161b22 (bg_secondary):
#   - text_primary (#c9d1d9): 12.26:1 / 11.21:1 (passes G18 >= 4.5:1)
#   - text_muted (#8b949e):    6.15:1 /  5.62:1 (passes G18 >= 4.5:1)
#   - text_bright (#ffffff):  18.92:1 / 17.30:1 (passes G18 >= 4.5:1)
#   - metric_value (#f0f6fc): 17.80:1 / 16.27:1 (passes G18 >= 4.5:1 & G145 >= 3.0:1)
#   - metric_alert (#ff7b72):  7.51:1 /  6.87:1 (passes G18 >= 4.5:1)
#   - metric_warning (#f5a623): 9.65:1 / 8.82:1 (passes G18 >= 4.5:1)
#   - accent_primary (#58a6ff): 7.49:1 /  6.85:1 (passes G18 >= 4.5:1)
#   - accent_soft (#a5d6ff):  12.31:1 / 11.25:1 (passes G18 >= 4.5:1)
#   - badge_fg (#58a6ff) on badge_bg (#1f2937): 5.81:1 (passes G18 >= 4.5:1)
#   - focus_ring (#58a6ff) on focus_offset (#0d1117): 7.49:1 (passes C40 >= 3.0:1)
THEME_TOKENS: dict[str, str] = {
    "bg_primary": "#0d1117",
    "bg_secondary": "#161b22",
    "text_primary": "#c9d1d9",
    "text_muted": "#8b949e",
    "text_bright": "#ffffff",
    "metric_value": "#f0f6fc",
    "metric_alert": "#ff7b72",
    "metric_warning": "#f5a623",
    "accent_primary": "#58a6ff",
    "accent_soft": "#a5d6ff",
    "border_subtle": "#30363d",
    "badge_bg": "#1f2937",
    "badge_fg": "#58a6ff",
    "focus_ring": "#58a6ff",
    "focus_offset": "#0d1117",
}


def get_accessible_css(include_iso_badge: bool = False) -> str:
    """Return the accessible ``<style>`` block for the dark command terminal."""
    t = THEME_TOKENS
    badge_css = ""
    if include_iso_badge:
        badge_css = """
    .iso-badge {
        background-color: var(--grid-badge-bg);
        color: var(--grid-text-primary);
        padding: 0.25rem 0.625rem;
        border-radius: 0.25rem;
        font-size: 0.875rem;
        line-height: 1.4;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        border: 1px solid var(--grid-border);
        display: inline-block;
        margin: 0.125rem;
        max-width: 100%;
        white-space: normal;
        overflow-wrap: break-word;
    }
    .iso-badge code {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.8125rem;
        color: var(--grid-badge-fg);
    }
"""

    return f"""
<style>
    :root {{
        --grid-bg-primary: {t["bg_primary"]};
        --grid-bg-secondary: {t["bg_secondary"]};
        --grid-text-primary: {t["text_primary"]};
        --grid-text-muted: {t["text_muted"]};
        --grid-text-bright: {t["text_bright"]};
        --grid-metric-value: {t["metric_value"]};
        --grid-metric-alert: {t["metric_alert"]};
        --grid-metric-warning: {t["metric_warning"]};
        --grid-accent-primary: {t["accent_primary"]};
        --grid-accent-soft: {t["accent_soft"]};
        --grid-border: {t["border_subtle"]};
        --grid-badge-bg: {t["badge_bg"]};
        --grid-badge-fg: {t["badge_fg"]};
        --grid-focus-ring: {t["focus_ring"]};
        --grid-focus-offset: {t["focus_offset"]};
    }}

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {{
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        font-variant-numeric: tabular-nums;
        font-size: 1.75rem;
        line-height: 1.25;
        color: var(--grid-metric-value);
        white-space: normal;
        overflow: visible;
        overflow-wrap: anywhere;
    }}

    .st-key-critical_kpi_alert [data-testid="stMetricValue"],
    .st-key-critical_kpi_alert [data-testid="stMetricValue"] > div {{
        color: var(--grid-metric-alert);
    }}

    .st-key-critical_kpi_alert [data-testid="stMetric"] {{
        border-left: 0.1875rem solid var(--grid-metric-warning);
        padding-left: 0.75rem;
    }}

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] > div,
    [data-testid="stMetricLabel"] p {{
        font-size: 0.875rem;
        line-height: 1.4;
        text-transform: uppercase;
        letter-spacing: 0.0625rem;
        color: var(--grid-text-muted);
        white-space: normal;
        overflow: visible;
        text-overflow: clip;
    }}

    hr {{
        border-color: var(--grid-border);
        margin: 0.5rem 0;
    }}
{badge_css}
    /* WCAG 2.2 SC 2.4.7 Focus Visible (Techniques C45 + C40 two-color ring) */
    button:focus-visible,
    [role="button"]:focus-visible,
    a:focus-visible,
    input:focus-visible,
    textarea:focus-visible,
    select:focus-visible,
    [role="combobox"]:focus-visible,
    [role="slider"]:focus-visible,
    [data-testid="stExpander"] summary:focus-visible,
    [data-testid="stCheckbox"] label:has(input:focus-visible),
    [data-testid="stRadio"] label:has(input:focus-visible),
    div[data-baseweb="select"]:has(:focus-visible),
    div[data-baseweb="input"]:has(:focus-visible),
    [tabindex]:focus-visible {{
        outline: 2px solid var(--grid-focus-ring) !important;
        outline-offset: 2px !important;
        box-shadow: 0 0 0 4px var(--grid-focus-offset) !important;
        border-radius: 0.25rem;
    }}
</style>
"""


def inject_accessible_theme(include_iso_badge: bool = False) -> None:
    """Inject the accessible CSS stylesheet into the active Streamlit page."""
    import streamlit as st

    st.markdown(get_accessible_css(include_iso_badge=include_iso_badge), unsafe_allow_html=True)


def get_pydeck_tooltip_style() -> dict[str, str]:
    """Return WCAG-compliant PyDeck tooltip style with paired colors and rem sans-serif sizing."""
    return {
        "color": THEME_TOKENS["text_bright"],
        "backgroundColor": THEME_TOKENS["bg_primary"],
        "border": f"1px solid {THEME_TOKENS['border_subtle']}",
        "fontFamily": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        "fontSize": "0.875rem",
        "lineHeight": "1.45",
        "padding": "0.625rem 0.75rem",
    }
