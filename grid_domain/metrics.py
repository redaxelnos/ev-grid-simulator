"""Unified grid stress scoring, distance rounding, and tier classification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from grid_domain.iso import BASELINE_REGION_LOAD_PCT
from grid_domain.legends import (
    ARC_CRITICAL_RGBA,
    ARC_MODERATE_RGBA,
    ARC_PRIME_RGBA,
    PILLAR_CRITICAL_RGBA,
    PILLAR_MODERATE_RGBA,
    PILLAR_PRIME_RGBA,
)

STRESS_MIN = 0.0
STRESS_MAX = 100.0
STRESS_MODERATE_THRESHOLD = 65.0
STRESS_CRITICAL_THRESHOLD = 80.0

DISTANCE_MODERATE_THRESHOLD = 1.0
DISTANCE_DESERT_THRESHOLD = 2.0


@dataclass(frozen=True)
class SiteTier:
    status: str
    insight: str
    pillar_color: list[int]
    arc_color: list[int]


def round_distance(value: Any) -> float:
    """Round a distance value in miles to 2 decimal places."""
    if value is None:
        return 0.0
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(numeric) or math.isinf(numeric):
        return 0.0
    return round(numeric, 2)


def format_distance(value: Any) -> str:
    """Format a distance value in miles to exactly 2 decimal places."""
    if value is None:
        return "N/A"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if math.isnan(numeric) or math.isinf(numeric):
        return "N/A"
    return f"{round(numeric, 2):.2f}"


def round_distance_columns(
    df: pd.DataFrame,
    columns: Iterable[str] = ("dist_miles", "trans_dist_miles"),
) -> pd.DataFrame:
    """Round distance columns to 2 decimal places and populate string display columns."""
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(2)
            out[f"{col}_str"] = out[col].apply(format_distance)
    return out


def compute_grid_stress(
    trans_dist_miles: float,
    region_load_pct: float | None = None,
) -> float:
    """Compute the unified 0-100 Grid Stress Index.

    Accepts live EIA-930 regional load percentage when available and uses the
    documented baseline load (70.0%) when offline or operating in regional mode.
    """
    effective_load = (
        BASELINE_REGION_LOAD_PCT if region_load_pct is None else float(region_load_pct)
    )
    dist = max(0.0, round_distance(trans_dist_miles))
    raw_score = (effective_load * 0.65) + (dist * 12.0)
    clamped = max(STRESS_MIN, min(STRESS_MAX, raw_score))
    return round(clamped, 1)


def format_stress_index(score: float | None) -> str:
    """Format a stress score consistently as an Index (0-100)."""
    if score is None:
        return "N/A"
    try:
        numeric = float(score)
    except (TypeError, ValueError):
        return "N/A"
    if math.isnan(numeric) or math.isinf(numeric):
        return "N/A"
    return f"{numeric:.1f} / 100"


def classify_stress_tier(score: float, trans_dist_miles: float) -> SiteTier:
    """Classify a site on the unified 0-100 Grid Stress Index scale.

    Thresholds:
      - < 65: Prime Interconnection
      - 65 to < 80: Moderate Upgrade Needed
      - >= 80: Critical Transmission Constraint
    """
    rounded_dist = format_distance(trans_dist_miles)
    score_val = round(float(score), 1)
    if score_val >= STRESS_CRITICAL_THRESHOLD:
        return SiteTier(
            status="Critical Transmission Constraint",
            insight=(
                f"High upgrade cost: Stress Index {score_val:.1f} / 100 with "
                f"{rounded_dist} mi to nearest transmission line."
            ),
            pillar_color=list(PILLAR_CRITICAL_RGBA),
            arc_color=list(ARC_CRITICAL_RGBA),
        )
    if score_val >= STRESS_MODERATE_THRESHOLD:
        return SiteTier(
            status="Moderate Upgrade Needed",
            insight=(
                f"Moderate upgrade cost: Stress Index {score_val:.1f} / 100; "
                f"nearest transmission line is {rounded_dist} mi away."
            ),
            pillar_color=list(PILLAR_MODERATE_RGBA),
            arc_color=list(ARC_MODERATE_RGBA),
        )
    return SiteTier(
        status="Prime Interconnection",
        insight=(
            f"Ready to build: Stress Index {score_val:.1f} / 100; "
            f"high-voltage corridor is {rounded_dist} mi away."
        ),
        pillar_color=list(PILLAR_PRIME_RGBA),
        arc_color=list(ARC_PRIME_RGBA),
    )


def classify_distance_tier(dist_miles: float) -> SiteTier:
    """Classify a site by distance to the nearest active fast-charging hub."""
    dist_val = round_distance(dist_miles)
    dist_str = format_distance(dist_val)
    if dist_val >= DISTANCE_DESERT_THRESHOLD:
        return SiteTier(
            status="EV Charging Desert (>= 2.00 mi)",
            insight=f"High impact: Site is {dist_str} mi from the nearest active fast charger.",
            pillar_color=list(PILLAR_CRITICAL_RGBA),
            arc_color=list(ARC_CRITICAL_RGBA),
        )
    if dist_val >= DISTANCE_MODERATE_THRESHOLD:
        return SiteTier(
            status="Moderate Distance Gap (1.00-1.99 mi)",
            insight=f"Moderate impact: Site is {dist_str} mi from the nearest active fast charger.",
            pillar_color=list(PILLAR_MODERATE_RGBA),
            arc_color=list(ARC_MODERATE_RGBA),
        )
    return SiteTier(
        status="Well-Served (< 1.00 mi)",
        insight=f"Low priority: Nearest active fast charger is {dist_str} mi away.",
        pillar_color=list(PILLAR_PRIME_RGBA),
        arc_color=list(ARC_PRIME_RGBA),
    )


# Allow Any type annotation without importing typing.Any in hot paths
from typing import Any  # noqa: E402
