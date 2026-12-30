"""Unified DCFC CAPEX and IRS Section 30C tax credit calculator."""

from __future__ import annotations

from dataclasses import dataclass

from ev_grid_shared.metrics import STRESS_CRITICAL_THRESHOLD, STRESS_MODERATE_THRESHOLD

ARCHITECTURE_MODULAR = "Modular (ChargePoint / ABB / EVgo)"
ARCHITECTURE_PREFAB = "Prefabricated Skid (Tesla PSU / NEVI)"
ARCHITECTURES = [ARCHITECTURE_MODULAR, ARCHITECTURE_PREFAB]
POWER_OPTIONS = ["150kW", "350kW"]


@dataclass(frozen=True)
class CapexBreakdown:
    """Itemized CAPEX and IRS Section 30C breakdown for a candidate EV charging installation."""

    ports: int
    power_kw: int
    architecture: str
    total_mw: float
    hardware_cost: float
    civil_cost: float
    make_ready_base: float
    make_ready_multiplier: float
    make_ready_cost: float
    gross_capex: float
    tax_credit: float
    net_capex: float
    credit_rate: float

    @property
    def total_capex(self) -> float:
        """Backward-compatible alias for ``gross_capex``."""
        return self.gross_capex


def _parse_power_kw(power: int | float | str) -> int:
    if isinstance(power, str):
        cleaned = power.strip().lower().replace("kw", "").strip()
        return int(cleaned)
    return int(power)


def calculate_section_30c_credit(
    gross_capex: float,
    ports: int,
    pwa_met: bool,
    is_30c_eligible: bool,
    tract_verified: bool = True,
) -> float:
    """Calculate statutory IRS Section 30C planning credit estimate.

    Applies 30% with Prevailing Wage & Apprenticeship (PWA) or 6% base rate,
    capped at $100,000 per port, strictly gated on verified eligible census tracts.
    """
    if not tract_verified or not is_30c_eligible or ports <= 0 or gross_capex <= 0:
        return 0.0
    credit_rate = 0.30 if pwa_met else 0.06
    potential_credit = float(gross_capex) * credit_rate
    max_allowable_credit = float(ports) * 100000.0
    return float(min(potential_credit, max_allowable_credit))


def calculate_capex(
    ports: int,
    power: int | float | str | None = None,
    stress_score: float = 50.0,
    architecture: str | None = None,
    pwa_met: bool = True,
    is_30c_eligible: bool = False,
    tract_verified: bool = True,
    *,
    power_kw: int | float | str | None = None,
    prefabricated: bool | None = None,
    high_stress_threshold: float = STRESS_CRITICAL_THRESHOLD,
    moderate_stress_threshold: float = STRESS_MODERATE_THRESHOLD,
) -> CapexBreakdown:
    """Compute unified EV charging station CAPEX and IRS Section 30C planning estimate.

    Supports both legacy ``ev_grid_shared`` parameters (``power``, ``prefabricated``,
    ``high_stress_threshold``, ``moderate_stress_threshold``) and ``grid_domain``
    parameters (``power_kw``, ``architecture``, ``pwa_met``, ``is_30c_eligible``,
    ``tract_verified``).
    """
    raw_power = power_kw if power_kw is not None else power
    if raw_power is None:
        raise TypeError("calculate_capex() requires either 'power' or 'power_kw'")

    ports_int = int(ports)
    kw_int = _parse_power_kw(raw_power)
    total_mw = (ports_int * kw_int) / 1000.0

    if architecture is not None:
        resolved_architecture = str(architecture)
        is_prefab = (
            bool(prefabricated)
            if prefabricated is not None
            else ("Prefabricated" in resolved_architecture)
        )
    elif prefabricated is not None:
        is_prefab = bool(prefabricated)
        resolved_architecture = ARCHITECTURE_PREFAB if is_prefab else ARCHITECTURE_MODULAR
    else:
        is_prefab = False
        resolved_architecture = ARCHITECTURE_MODULAR

    hw_unit: float = 55000.0 if kw_int == 150 else 115000.0
    if is_prefab:
        hw_unit *= 0.65
    hardware_cost = ports_int * hw_unit

    civil_cost: float = 25000.0 + (ports_int * 10500.0)
    if is_prefab:
        civil_cost *= 0.40

    score_val = float(stress_score)
    if score_val >= high_stress_threshold:
        mr_mult = 1.85
    elif score_val >= moderate_stress_threshold:
        mr_mult = 1.35
    else:
        mr_mult = 1.0

    mr_base = 35000.0 + (total_mw * 1000.0 * 110.0)
    make_ready_cost = mr_base * mr_mult

    gross_capex = hardware_cost + make_ready_cost + civil_cost
    tax_credit = calculate_section_30c_credit(
        gross_capex=gross_capex,
        ports=ports_int,
        pwa_met=bool(pwa_met),
        is_30c_eligible=bool(is_30c_eligible),
        tract_verified=bool(tract_verified),
    )
    net_capex = gross_capex - tax_credit
    credit_rate = (0.30 if pwa_met else 0.06) if (tract_verified and is_30c_eligible) else 0.0

    return CapexBreakdown(
        ports=ports_int,
        power_kw=kw_int,
        architecture=resolved_architecture,
        total_mw=round(total_mw, 3),
        hardware_cost=round(hardware_cost, 2),
        civil_cost=round(civil_cost, 2),
        make_ready_base=round(mr_base, 2),
        make_ready_multiplier=mr_mult,
        make_ready_cost=round(make_ready_cost, 2),
        gross_capex=round(gross_capex, 2),
        tax_credit=round(tax_credit, 2),
        net_capex=round(net_capex, 2),
        credit_rate=credit_rate,
    )
