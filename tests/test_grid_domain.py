"""Unit tests for the shared grid_domain package and plain-language UI compliance."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from grid_domain import (
    ARCHITECTURE_MODULAR,
    ARCHITECTURE_PREFAB,
    BASELINE_REGION_LOAD_PCT,
    ISO_FOOTPRINTS,
    UNMAPPED_ISO_CODE,
    UNMAPPED_ISO_NAME,
    build_map_legend_html,
    build_tooltip_html,
    calculate_capex,
    classify_distance_tier,
    classify_stress_tier,
    compute_grid_stress,
    fetch_eia_region_load,
    fetch_loads_for_iso_codes,
    format_distance,
    format_stress_index,
    get_iso_for_point,
    get_voltage_color,
    get_voltage_width,
    resolve_site_iso,
    round_distance,
    round_distance_columns,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_iso_polygons_are_valid_and_strictly_non_overlapping():
    """All 14 balancing authority polygons must be valid and have zero interior overlap."""
    assert len(ISO_FOOTPRINTS) == 14
    keys = list(ISO_FOOTPRINTS.keys())
    for key, data in ISO_FOOTPRINTS.items():
        assert data["polygon"].is_valid, f"Invalid polygon for {key}"

    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            poly_a = ISO_FOOTPRINTS[keys[i]]["polygon"]
            poly_b = ISO_FOOTPRINTS[keys[j]]["polygon"]
            assert poly_a.intersection(poly_b).area == 0.0, (
                f"Overlapping polygons: {keys[i]} and {keys[j]}"
            )


@pytest.mark.parametrize(
    "lon,lat,expected_code",
    [
        (-79.9959, 40.4406, "PJM"),  # Pittsburgh, PA
        (-83.0007, 39.9612, "PJM"),  # Columbus, OH
        (-86.1581, 39.7684, "MISO"),  # Indianapolis, IN
        (-83.0458, 42.3314, "MISO"),  # Detroit, MI
        (-74.0060, 40.7128, "NYIS"),  # New York, NY
        (-71.0589, 42.3601, "ISNE"),  # Boston, MA
        (-86.7816, 36.1627, "TVA"),  # Nashville, TN
        (-80.8431, 35.2271, "DUK"),  # Charlotte, NC
        (-84.3880, 33.7490, "SOCO"),  # Atlanta, GA
        (-80.1918, 25.7617, "FPL"),  # Miami, FL
        (-97.7431, 30.2672, "ERCO"),  # Austin, TX
        (-97.5164, 35.4676, "SWPP"),  # Oklahoma City, OK
        (-108.5007, 45.7833, "NWMT"),  # Billings, MT
        (-122.3321, 47.6062, "BPAT"),  # Seattle, WA
        (-118.2437, 34.0522, "CISO"),  # Los Angeles, CA
        (-112.0740, 33.4484, "AZPS"),  # Phoenix, AZ
    ],
)
def test_iso_point_lookup_maps_known_cities(lon: float, lat: float, expected_code: str):
    code, _name = resolve_site_iso(lon, lat)
    assert code == expected_code
    assert get_iso_for_point(lon, lat)[0][0] == expected_code


@pytest.mark.parametrize(
    "lon,lat",
    [
        (-104.9903, 39.7392),  # Denver, CO (outside 14 mapped polygons)
        (-157.8583, 21.3069),  # Honolulu, HI
        (-149.9003, 61.2181),  # Anchorage, AK
        (-70.0, 35.0),  # Atlantic Ocean
        (0.0, 0.0),  # Null Island
    ],
)
def test_unmapped_coordinates_return_explicit_unmapped_not_miso(lon: float, lat: float):
    code, name = resolve_site_iso(lon, lat)
    assert code == UNMAPPED_ISO_CODE
    assert name == UNMAPPED_ISO_NAME
    assert code != "MISO"


def test_distance_rounding_and_formatting():
    assert round_distance(1.2345678912345) == 1.23
    assert round_distance(2.999) == 3.0
    assert round_distance(None) == 0.0
    assert format_distance(1.2345678912345) == "1.23"
    assert format_distance(2.5) == "2.50"
    assert format_distance(None) == "N/A"
    assert format_distance(float("nan")) == "N/A"

    df = pd.DataFrame(
        {
            "dist_miles": [1.23456789, 2.98765432],
            "trans_dist_miles": [0.45678912, 3.14159265],
        }
    )
    rounded = round_distance_columns(df)
    assert list(rounded["dist_miles"]) == [1.23, 2.99]
    assert list(rounded["trans_dist_miles"]) == [0.46, 3.14]
    assert list(rounded["dist_miles_str"]) == ["1.23", "2.99"]
    assert list(rounded["trans_dist_miles_str"]) == ["0.46", "3.14"]


def test_unified_grid_stress_formula_and_tiers():
    # Offline baseline load (70.0%) + 1.5 mi -> 70*0.65 + 1.5*12 = 45.5 + 18.0 = 63.5 (Prime)
    assert compute_grid_stress(1.5) == 63.5
    assert compute_grid_stress(1.5, BASELINE_REGION_LOAD_PCT) == 63.5
    assert format_stress_index(63.5) == "63.5 / 100"

    # Clamped to [0, 100]
    assert compute_grid_stress(10.0, 120.0) == 100.0
    assert compute_grid_stress(0.0, 0.0) == 0.0

    # Shared thresholds: <65 Prime, 65-79.9 Moderate, >=80 Critical
    prime = classify_stress_tier(64.9, 1.2345)
    assert prime.status == "Prime Interconnection"
    assert "1.23 mi" in prime.insight
    assert "1.2345" not in prime.insight

    moderate = classify_stress_tier(65.0, 1.8)
    assert moderate.status == "Moderate Upgrade Needed"

    critical = classify_stress_tier(80.0, 2.555)
    assert critical.status == "Critical Transmission Constraint"
    assert "2.56 mi" in critical.insight

    # Distance tiers also use 2-decimal rounded values
    dist_tier = classify_distance_tier(2.3456789)
    assert "2.35 mi" in dist_tier.insight
    assert "2.3456789" not in dist_tier.insight


def test_unified_capex_calculator_architectures_and_30c_credit():
    modular = calculate_capex(
        ports=4,
        power_kw=150,
        stress_score=85.0,
        architecture=ARCHITECTURE_MODULAR,
        pwa_met=True,
        is_30c_eligible=True,
        tract_verified=True,
    )
    prefab = calculate_capex(
        ports=4,
        power_kw=150,
        stress_score=85.0,
        architecture=ARCHITECTURE_PREFAB,
        pwa_met=True,
        is_30c_eligible=True,
        tract_verified=True,
    )
    assert prefab.hardware_cost < modular.hardware_cost
    assert prefab.civil_cost < modular.civil_cost
    assert modular.make_ready_multiplier == 1.85
    assert modular.tax_credit == pytest.approx(min(modular.gross_capex * 0.30, 400000.0), abs=0.01)
    assert modular.net_capex == pytest.approx(modular.gross_capex - modular.tax_credit, abs=0.01)

    # Unverified tract forces $0 credit even if is_30c_eligible=True
    unverified = calculate_capex(
        ports=4,
        power_kw=350,
        stress_score=70.0,
        architecture=ARCHITECTURE_MODULAR,
        pwa_met=True,
        is_30c_eligible=True,
        tract_verified=False,
    )
    assert unverified.make_ready_multiplier == 1.35
    assert unverified.tax_credit == 0.0
    assert unverified.net_capex == unverified.gross_capex


def test_eia_930_fetch_deduplication_and_fallback():
    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "response": {
            "data": [
                {"type": "D", "value": 92000},
                {"type": "DF", "value": 100000},
            ]
        }
    }
    mock_session.get.return_value = mock_resp

    load_pct, is_live, label = fetch_eia_region_load(
        "PJM", api_key="TEST_KEY", session=mock_session
    )
    assert load_pct == 92.0
    assert is_live is True
    assert "PJM" in label

    # Unmapped ISO never calls network and returns documented baseline
    u_load, u_live, u_label = fetch_eia_region_load(
        UNMAPPED_ISO_CODE, api_key="TEST_KEY", session=mock_session
    )
    assert u_load == BASELINE_REGION_LOAD_PCT
    assert u_live is False
    assert UNMAPPED_ISO_NAME in u_label

    # Deduplication calls fetcher at most once per unique mapped ISO and skips UNMAPPED
    calls = []

    def _fake_fetch(code: str):
        calls.append(code)
        return (88.0 if code == "PJM" else 74.5, True, f"Live EIA-930 ({code})")

    loads = fetch_loads_for_iso_codes(
        ["PJM", "MISO", "PJM", UNMAPPED_ISO_CODE, "MISO"], _fake_fetch
    )
    assert calls == ["PJM", "MISO"]
    assert loads["PJM"][0] == 88.0
    assert loads["MISO"][0] == 74.5
    assert loads[UNMAPPED_ISO_CODE][0] == BASELINE_REGION_LOAD_PCT


def test_legend_and_tooltip_cover_all_required_elements():
    for stress_mode in (False, True):
        legend = build_map_legend_html(is_stress_mode=stress_mode, show_arcs=True)
        assert "Map Legend" in legend
        assert "500 kV" in legend
        assert "230\u2013499 kV" in legend
        assert "230-499 kV" not in legend
        assert "230 kV" in legend
        assert "Active DC Fast-Charging Hub" in legend
        if stress_mode:
            assert "Critical Transmission Constraint" in legend
            assert "Moderate Upgrade Needed" in legend
            assert "Prime Interconnection" in legend
        else:
            assert "EV Charging Desert" in legend
            assert "Moderate Distance Gap" in legend
            assert "Well-Served" in legend

    tooltip = build_tooltip_html(include_iso_telemetry=True)
    assert "{site_title}" in tooltip
    assert "{status}" in tooltip
    assert "{dist_miles_str}" in tooltip
    assert "{trans_dist_miles_str}" in tooltip
    assert "{site_iso_name}" in tooltip
    assert "{site_load_display}" in tooltip

    assert get_voltage_color(500) != get_voltage_color(230)
    assert get_voltage_width(500) > get_voltage_width(230) > get_voltage_width(115)


def test_ev_grid_simulator_plain_language_ui_copy():
    """Ensure no raw parquet filenames, DB jargon, or internal terms appear in user-facing UI strings."""
    source = (REPO_ROOT / "grid_simulator.py").read_text(encoding="utf-8")
    assert "Duquesne Light Company" in source
    assert "Multi-Unit Dwelling" in source
    assert "Average Annual Daily Traffic" in source
    assert "Supabase PostGIS" not in source
    assert "PostGIS" not in source
    assert "Kinetic Deficit Arcs" not in source
    assert "Manual Seam" not in source
    assert "TOTAL_UNIT_COUNT" not in source
    assert "Magenta sites" not in source
