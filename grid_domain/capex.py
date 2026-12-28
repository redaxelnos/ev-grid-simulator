"""Unified CAPEX and IRS Section 30C tax credit calculator."""

from __future__ import annotations

from dataclasses import dataclass

from grid_domain.metrics import STRESS_CRITICAL_THRESHOLD, STRESS_MODERATE_THRESHOLD

ARCHITECTURE_MODULAR = "Modular (ChargePoint / ABB / EVgo)"
ARCHITECTURE_PREFAB = "Prefabricated Skid (Tesla PSU / NEVI)"
ARCHITECTURES = [ARCHITECTURE_MODULAR, ARCHITECTURE_PREFAB]
POWER_OPTIONS = ["150kW", "350kW"]


@dataclass(frozen=True)
class CapexBreakdown:
    ports: int
    power_kw: int
    architecture: str
    total_mw: float
    hardware_cost: float
    civil_cost: float
    make_ready_cost: float
    make_ready_multiplier: float
    gross_capex: float
    tax_credit: float
    net_capex: float
    credit_rate: float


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
    power_kw: int,
    stress_score: float,
    architecture: str = ARCHITECTURE_MODULAR,
    pwa_met: bool = True,
    is_30c_eligible: bool = False,
    tract_verified: bool = True,
) -> CapexBreakdown:
    """Compute unified EV charging station CAPEX and Section 30C planning estimate."""
    ports_int = int(ports)
    kw_int = int(power_kw)
    total_mw = (ports_int * kw_int) / 1000.0

    is_prefab = "Prefabricated" in str(architecture)

    hw_unit = 55000.0 if kw_int == 150 else 115000.0
    if is_prefab:
        hw_unit *= 0.65
    hardware_cost = ports_int * hw_unit

    civil_cost = 25000.0 + (ports_int * 10500.0)
    if is_prefab:
        civil_cost *= 0.40

    score_val = float(stress_score)
    if score_val >= STRESS_CRITICAL_THRESHOLD:
        mr_mult = 1.85
    elif score_val >= STRESS_MODERATE_THRESHOLD:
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
        architecture=architecture,
        total_mw=round(total_mw, 3),
        hardware_cost=round(hardware_cost, 2),
        civil_cost=round(civil_cost, 2),
        make_ready_cost=round(make_ready_cost, 2),
        make_ready_multiplier=mr_mult,
        gross_capex=round(gross_capex, 2),
        tax_credit=round(tax_credit, 2),
        net_capex=round(net_capex, 2),
        credit_rate=credit_rate,
    )
