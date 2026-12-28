"""Shared DCFC CAPEX estimation formulas."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CapexBreakdown:
    """Itemized CAPEX cost breakdown for a candidate EV charging installation."""

    power_kw: int
    total_mw: float
    hardware_cost: float
    civil_cost: float
    make_ready_base: float
    make_ready_multiplier: float
    make_ready_cost: float
    total_capex: float


def _parse_power_kw(power: int | float | str) -> int:
    if isinstance(power, str):
        cleaned = power.strip().lower().replace("kw", "").strip()
        return int(cleaned)
    return int(power)


def calculate_capex(
    ports: int,
    power: int | str,
    *,
    stress_score: float = 50.0,
    prefabricated: bool = False,
    high_stress_threshold: float = 80.0,
    moderate_stress_threshold: float = 65.0,
) -> CapexBreakdown:
    """Compute itemized DCFC hardware, civil/trenching, and make-ready CAPEX.

    Parameters
    ----------
    ports:
        Number of active DC fast-charging ports.
    power:
        Per-port power rating as an integer (e.g. ``150``, ``350``) or label
        (e.g. ``"150kW"``, ``"350kW"``).
    stress_score:
        Composite grid stress score used to select the make-ready multiplier.
    prefabricated:
        If ``True``, applies prefabricated skid discounts (0.65x hardware,
        0.40x civil).
    high_stress_threshold:
        Score threshold at or above which the 1.85x make-ready multiplier applies.
    moderate_stress_threshold:
        Score threshold at or above which the 1.35x make-ready multiplier applies.
    """
    kw_val = _parse_power_kw(power)
    total_mw = (ports * kw_val) / 1000.0

    hw_unit: float = 55000.0 if kw_val == 150 else 115000.0
    if prefabricated:
        hw_unit *= 0.65
    hardware_cost = ports * hw_unit

    civil_cost: float = 25000.0 + (ports * 10500.0)
    if prefabricated:
        civil_cost *= 0.40

    make_ready_base = 35000.0 + (total_mw * 1000.0 * 110.0)
    if stress_score >= high_stress_threshold:
        make_ready_multiplier = 1.85
    elif stress_score >= moderate_stress_threshold:
        make_ready_multiplier = 1.35
    else:
        make_ready_multiplier = 1.0
    make_ready_cost = make_ready_base * make_ready_multiplier

    total_capex = hardware_cost + make_ready_cost + civil_cost
    return CapexBreakdown(
        power_kw=kw_val,
        total_mw=total_mw,
        hardware_cost=hardware_cost,
        civil_cost=civil_cost,
        make_ready_base=make_ready_base,
        make_ready_multiplier=make_ready_multiplier,
        make_ready_cost=make_ready_cost,
        total_capex=total_capex,
    )
