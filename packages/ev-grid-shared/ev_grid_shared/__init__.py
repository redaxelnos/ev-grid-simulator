"""Shared visualization, transmission parsing, selection, and CAPEX helpers for EV Grid Simulators."""

from ev_grid_shared.capex import CapexBreakdown, calculate_capex
from ev_grid_shared.layers import (
    build_candidate_sites_layer,
    build_charger_layers,
    build_kinetic_arcs_layer,
    build_pydeck_layers,
    build_transmission_layer,
)
from ev_grid_shared.selection import parse_map_selection
from ev_grid_shared.theme import (
    THEME_TOKENS,
    get_accessible_css,
    get_pydeck_tooltip_style,
    inject_accessible_theme,
)
from ev_grid_shared.transmission import (
    extract_transmission_paths,
    get_voltage_color,
    get_voltage_width,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "THEME_TOKENS",
    "get_accessible_css",
    "inject_accessible_theme",
    "get_pydeck_tooltip_style",
    "get_voltage_color",
    "get_voltage_width",
    "extract_transmission_paths",
    "build_transmission_layer",
    "build_kinetic_arcs_layer",
    "build_candidate_sites_layer",
    "build_charger_layers",
    "build_pydeck_layers",
    "parse_map_selection",
    "CapexBreakdown",
    "calculate_capex",
]
