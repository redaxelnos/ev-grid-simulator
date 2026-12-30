"""Thin compatibility shim delegating ``grid_domain.capex`` to ``ev_grid_shared.capex``."""

from __future__ import annotations

from ev_grid_shared.capex import (
    ARCHITECTURE_MODULAR,
    ARCHITECTURE_PREFAB,
    ARCHITECTURES,
    POWER_OPTIONS,
    CapexBreakdown,
    calculate_capex,
    calculate_section_30c_credit,
)

__all__ = [
    "ARCHITECTURES",
    "ARCHITECTURE_MODULAR",
    "ARCHITECTURE_PREFAB",
    "POWER_OPTIONS",
    "CapexBreakdown",
    "calculate_capex",
    "calculate_section_30c_credit",
]
