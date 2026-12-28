"""Unit tests for Streamlit dark theme config and accessible CSS helpers."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from ui_theme import (
    THEME_TOKENS,
    get_accessible_css,
    get_pydeck_tooltip_style,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _linearize(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _linearize(r) + 0.7152 * _linearize(g) + 0.0722 * _linearize(b)


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_streamlit_config_declares_dark_theme() -> None:
    config_path = REPO_ROOT / ".streamlit" / "config.toml"
    assert config_path.is_file(), ".streamlit/config.toml must exist"

    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    theme = config.get("theme", {})
    assert theme.get("base") == "dark"
    assert theme.get("backgroundColor") == "#0d1117"
    assert theme.get("secondaryBackgroundColor") == "#161b22"
    assert theme.get("textColor") == "#c9d1d9"
    assert theme.get("primaryColor") == "#58a6ff"


def test_theme_tokens_meet_wcag_aa_contrast() -> None:
    normal_text_pairs = [
        (THEME_TOKENS["text_primary"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["text_primary"], THEME_TOKENS["bg_secondary"]),
        (THEME_TOKENS["text_muted"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["text_muted"], THEME_TOKENS["bg_secondary"]),
        (THEME_TOKENS["text_bright"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["metric_value"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["metric_alert"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["metric_alert"], THEME_TOKENS["bg_secondary"]),
        (THEME_TOKENS["metric_warning"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["accent_primary"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["accent_primary"], THEME_TOKENS["bg_secondary"]),
        (THEME_TOKENS["accent_soft"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["badge_fg"], THEME_TOKENS["badge_bg"]),
        (THEME_TOKENS["focus_ring"], THEME_TOKENS["focus_offset"]),
        (THEME_TOKENS["focus_ring"], THEME_TOKENS["bg_secondary"]),
    ]
    for fg, bg in normal_text_pairs:
        ratio = _contrast_ratio(fg, bg)
        assert ratio >= 4.5, f"Contrast {fg} on {bg} is {ratio:.2f}:1 (< 4.5:1 WCAG AA)"
    assert THEME_TOKENS["metric_value"].lower() != "#00ff88"


def test_accessible_css_omits_stapp_override_and_pixel_fonts() -> None:
    css = get_accessible_css()
    assert ".stApp" not in css, "Must not override .stApp; Streamlit theme manages base surfaces"
    assert "#00ff88" not in css.lower(), "Must not style KPI metrics in glowing neon green"
    assert "rgba(0, 255, 136" not in css
    assert ".st-key-critical_kpi_alert" in css
    assert not re.search(r"font-size\s*:\s*\d+(?:\.\d+)?px", css, re.IGNORECASE)
    assert "font-size: 1.75rem" in css
    assert "font-size: 0.875rem" in css
    assert "outline: none" not in css.lower()
    assert ":focus-visible" in css
    assert "--grid-focus-ring" in css
    assert "--grid-focus-offset" in css


def test_pydeck_tooltip_style_uses_rem_and_paired_colors() -> None:
    style = get_pydeck_tooltip_style()
    assert style["fontSize"].endswith("rem")
    assert "px" not in style["fontSize"]
    assert float(style["fontSize"].removesuffix("rem")) >= 0.8125  # >= 13px at 16px root
    assert "sans-serif" in style["fontFamily"].lower()
    assert style["color"] and style["backgroundColor"]
    assert _contrast_ratio(style["color"], style["backgroundColor"]) >= 4.5


def test_grid_simulator_has_no_stapp_override_or_px_font_sizes() -> None:
    src = (REPO_ROOT / "grid_simulator.py").read_text(encoding="utf-8")
    assert ".stApp" not in src
    assert not re.search(r"font-size\s*:\s*\d+(?:\.\d+)?px", src, re.IGNORECASE)
    assert not re.search(r"fontSize[\"']\s*:\s*[\"']\d+(?:\.\d+)?px", src, re.IGNORECASE)
    assert "inject_accessible_theme" in src
