"""Shared visualization, domain models, telemetry, lookup, shortlist, and a11y helpers."""

from ev_grid_shared import (
    a11y_controls,
    capex,
    copy,
    iso,
    legends,
    metrics,
    shortlist,
    tract_lookup,
)
from ev_grid_shared.capex import (
    ARCHITECTURE_MODULAR,
    ARCHITECTURE_PREFAB,
    ARCHITECTURES,
    POWER_OPTIONS,
    CapexBreakdown,
    calculate_capex,
    calculate_section_30c_credit,
)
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

__version__ = "0.2.0"

__all__ = [
    "ARCHITECTURES",
    "ARCHITECTURE_MODULAR",
    "ARCHITECTURE_PREFAB",
    "POWER_OPTIONS",
    "THEME_TOKENS",
    "CapexBreakdown",
    "__version__",
    "a11y_controls",
    "build_candidate_sites_layer",
    "build_charger_layers",
    "build_kinetic_arcs_layer",
    "build_pydeck_layers",
    "build_transmission_layer",
    "calculate_capex",
    "calculate_section_30c_credit",
    "capex",
    "copy",
    "extract_transmission_paths",
    "get_accessible_css",
    "get_pydeck_tooltip_style",
    "get_voltage_color",
    "get_voltage_width",
    "inject_accessible_theme",
    "iso",
    "legends",
    "metrics",
    "parse_map_selection",
    "shortlist",
    "tract_lookup",
]
