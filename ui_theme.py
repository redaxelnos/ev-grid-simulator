"""Accessible dark-theme CSS tokens and helpers for EV Grid Command Terminal.

Re-exports shared theme utilities from ``ev_grid_shared.theme`` to preserve
backwards compatibility for local imports and tests.
"""

from __future__ import annotations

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
