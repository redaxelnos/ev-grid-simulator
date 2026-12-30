"""Plain-language UI labels and methodology copy shared by both simulators."""

from __future__ import annotations

# Standardized mode names and controls
MODE_SPATIAL_DISTANCE = "Spatial Distance (Charger Gap)"
MODE_STRESS_INDEX = "Grid Stress Index (0-100)"
VISUAL_MODES = [MODE_SPATIAL_DISTANCE, MODE_STRESS_INDEX]

# Standardized KPI labels
KPI_AVG_CHARGER_DISTANCE = "Avg Distance to Nearest Charger"
KPI_AVG_STRESS_INDEX = "Avg Grid Stress Index (0-100)"
KPI_CRITICAL_STRESS_SITES = "Critical Stress Sites (Index >= 80)"
KPI_EV_DESERT_SITES = "EV Charging Deserts (>= 2.00 mi)"
KPI_AVG_TRAFFIC_EMPIRICAL = "Avg PennDOT Average Annual Daily Traffic"
KPI_AVG_TRAFFIC_FALLBACK = "Avg Average Annual Daily Traffic (Fallback Constant)"

# Sidebar control labels
CONTROL_SHOW_ARCS = "Show Charger Distance Connections"
CONTROL_CUSTOM_BOUNDARY = "Draw Custom Boundary"
CONTROL_SELECT_REGION = "Select Region / Balancing Authority"
CONTROL_SHOW_TRANSMISSION = "Show High-Voltage Transmission Lines"

# Shared plain-language methodology items (no filenames, DB jargon, or color-only instructions)
SHARED_METHODOLOGY_SECTIONS: list[tuple[str, list[str]]] = [
    (
        "Map Features: Candidate Sites & Active Fast-Charging Hubs",
        [
            "**Active DC Fast-Charging Hubs:** Operational fast-charging stations shown as flat green markers with a coverage ring because their charging gap is 0.00 miles.",
            "**Candidate Gas Station Conversion Sites:** Existing fuel stations evaluated for brownfield EV charging conversion, shown as 3D columns whose height scales with either distance to the nearest charger or Grid Stress Index.",
        ],
    ),
    (
        "Why a 2.00 Mile Threshold?",
        [
            "In urban and suburban corridors, a 2.00-mile gap to the nearest fast charger is a major adoption barrier. For residents in Multi-Unit Dwellings who cannot install home chargers, traveling more than 2.00 miles to refuel discourages EV adoption.",
        ],
    ),
    (
        "Grid Stress Index (0-100) & Make-Ready Upgrades",
        [
            "Both simulators calculate a unified 0 to 100 Grid Stress Index combining regional electrical load (live EIA-930 telemetry when available, or a 70.0% documented baseline load when offline) with distance to the nearest high-voltage transmission line.",
            "**Severity Tiers:** **Prime Interconnection** (Index below 65), **Moderate Upgrade Needed** (Index 65 to 79), and **Critical Transmission Constraint** (Index 80 or higher, indicating utility Make-Ready infrastructure upgrades are required).",
        ],
    ),
    (
        "Justice40 & IRS Section 30C Incentives",
        [
            "**Justice40 Disadvantaged Communities:** Identifies priority communities eligible for targeted federal clean energy investments.",
            "**IRS Section 30C Planning Credit:** Estimates the federal Alternative Fuel Vehicle Refueling Property Credit (30% with Prevailing Wage and Apprenticeship compliance, or 6% base rate, capped at $100,000 per port) for eligible census tracts. Planning estimates only, not formal tax advice.",
        ],
    ),
]
