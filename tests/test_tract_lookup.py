"""Tests for live Census/ArcGIS tract lookup and Unverified Mode Section 30C gate."""

from __future__ import annotations

from pathlib import Path
import time
from unittest.mock import MagicMock

import pytest
import requests

import tract_lookup

REPO_ROOT = Path(__file__).resolve().parent.parent


def _mock_response(payload: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_no_synthetic_hash_formula_in_simulator():
    source = (REPO_ROOT / "grid_simulator.py").read_text(encoding="utf-8")
    assert "7654321" not in source
    assert "% 100) < 40" not in source


def test_bundled_eligibility_table_integrity():
    table = tract_lookup.load_eligibility_table()
    assert len(table) > 50000
    j40_count = sum(1 for v in table.values() if v["is_j40_dac"])
    c30_count = sum(1 for v in table.values() if v["is_30c_eligible"])
    assert j40_count > 20000
    assert c30_count > 40000
    sample_geoid, sample_row = next(iter(table.items()))
    assert len(sample_geoid) == 11 and sample_geoid.isdigit()
    assert "dataset_vintage" in sample_row and sample_row["dataset_vintage"]


def test_lookup_succeeds_via_census_geocoder():
    table = {
        "42003020100": {
            "is_j40_dac": True,
            "is_30c_eligible": True,
            "dataset_vintage": "CEJST v1.0 / IRS 30C Test",
        }
    }
    session = MagicMock()
    session.get.return_value = _mock_response(
        {
            "result": {
                "geographies": {
                    "Census Tracts": [
                        {"GEOID": "42003020100", "NAME": "Census Tract 201"}
                    ]
                }
            }
        }
    )

    result = tract_lookup.lookup_tract_eligibility(
        40.4406, -79.9959, eligibility_table=table, session=session
    )
    assert result.verified is True
    assert result.unverified_mode is False
    assert result.geoid == "42003020100"
    assert result.is_j40_dac is True
    assert result.is_30c_eligible is True
    assert result.source == "U.S. Census Geocoder"
    assert tract_lookup.format_j40_status(result) == "Yes (CEJST v1.0 DAC)"
    assert tract_lookup.format_30c_status(result) == "Yes (Eligible 30C Tract)"


def test_lookup_falls_back_to_tigerweb_when_census_times_out():
    table = {}
    session = MagicMock()
    session.get.side_effect = [
        requests.exceptions.Timeout("Census Geocoder timed out"),
        _mock_response(
            {
                "features": [
                    {
                        "attributes": {
                            "GEOID": "42003999999",
                            "NAME": "Census Tract 9999.99",
                        }
                    }
                ]
            }
        ),
    ]

    result = tract_lookup.lookup_tract_eligibility(
        40.4406, -79.9959, eligibility_table=table, session=session
    )
    assert result.verified is True
    assert result.unverified_mode is False
    assert result.geoid == "42003999999"
    assert result.is_j40_dac is False
    assert result.is_30c_eligible is False
    assert result.source == "Federal TIGERweb ArcGIS REST"
    assert tract_lookup.format_j40_status(result) == "No (Not CEJST v1.0 DAC)"
    assert tract_lookup.format_30c_status(result) == "No (Ineligible Tract)"


def test_unverified_mode_when_both_services_fail():
    session = MagicMock()
    session.get.side_effect = requests.exceptions.ConnectionError("Network offline")

    result = tract_lookup.lookup_tract_eligibility(
        40.4406, -79.9959, eligibility_table={}, session=session
    )
    assert result.verified is False
    assert result.unverified_mode is True
    assert result.geoid is None
    assert result.is_j40_dac is None
    assert result.is_30c_eligible is None
    assert result.error is not None
    assert tract_lookup.format_j40_status(result) == "Unverified"
    assert tract_lookup.format_30c_status(result) == "Unverified"


def test_unverified_mode_when_disabled_makes_no_http_calls(monkeypatch):
    session = MagicMock()
    res_disabled = tract_lookup.lookup_tract_eligibility(
        40.4406, -79.9959, enabled=False, eligibility_table={}, session=session
    )
    assert res_disabled.unverified_mode is True
    assert res_disabled.verified is False
    session.get.assert_not_called()

    monkeypatch.setenv("TRACT_LOOKUP_DISABLED", "1")
    res_env = tract_lookup.lookup_tract_eligibility(
        40.4406, -79.9959, enabled=True, eligibility_table={}, session=session
    )
    assert res_env.unverified_mode is True
    session.get.assert_not_called()


def test_section_30c_credit_gate_blocks_unverified_mode():
    unverified = tract_lookup.make_unverified_result("API offline")
    credit, display, blocked = tract_lookup.calculate_section_30c_credit(
        gross_capex=500000.0, ports=4, pwa_met=True, lookup_result=unverified
    )
    assert credit == 0.0
    assert display == "$0 (Unverified)"
    assert blocked is True

    credit_none, display_none, blocked_none = tract_lookup.calculate_section_30c_credit(
        gross_capex=500000.0, ports=4, pwa_met=True, lookup_result=None
    )
    assert credit_none == 0.0
    assert display_none == "$0 (Unverified)"
    assert blocked_none is True


def test_section_30c_credit_calculation_when_verified():
    eligible = tract_lookup.TractLookupResult(
        verified=True,
        unverified_mode=False,
        geoid="42003020100",
        tract_name="Census Tract 201",
        is_j40_dac=True,
        is_30c_eligible=True,
        dataset_vintage=tract_lookup.DEFAULT_DATASET_VINTAGE,
        source="U.S. Census Geocoder",
    )
    credit_pwa, display_pwa, blocked_pwa = tract_lookup.calculate_section_30c_credit(
        gross_capex=500000.0, ports=4, pwa_met=True, lookup_result=eligible
    )
    assert credit_pwa == pytest.approx(150000.0)
    assert display_pwa == "- $150,000"
    assert blocked_pwa is False

    # Cap at $100,000 per port
    credit_capped, _, _ = tract_lookup.calculate_section_30c_credit(
        gross_capex=2000000.0, ports=2, pwa_met=True, lookup_result=eligible
    )
    assert credit_capped == pytest.approx(200000.0)

    # Base 6% rate when PWA not met
    credit_base, _, _ = tract_lookup.calculate_section_30c_credit(
        gross_capex=500000.0, ports=4, pwa_met=False, lookup_result=eligible
    )
    assert credit_base == pytest.approx(30000.0)

    ineligible = tract_lookup.TractLookupResult(
        verified=True,
        unverified_mode=False,
        geoid="42003999999",
        tract_name="Census Tract 9999.99",
        is_j40_dac=False,
        is_30c_eligible=False,
        dataset_vintage=tract_lookup.DEFAULT_DATASET_VINTAGE,
        source="U.S. Census Geocoder",
    )
    credit_inel, display_inel, blocked_inel = tract_lookup.calculate_section_30c_credit(
        gross_capex=500000.0, ports=4, pwa_met=True, lookup_result=ineligible
    )
    assert credit_inel == 0.0
    assert display_inel == "$0 (Ineligible Tract)"
    assert blocked_inel is False


def test_live_pittsburgh_tract_lookup_under_two_seconds():
    start = time.monotonic()
    result = tract_lookup.lookup_tract_eligibility(40.4406, -79.9959)
    elapsed = time.monotonic() - start
    if result.unverified_mode:
        pytest.skip(f"Live Census/TIGERweb endpoints unreachable: {result.error}")
    assert result.verified is True
    assert result.geoid == "42003020100"
    assert elapsed < 2.0
