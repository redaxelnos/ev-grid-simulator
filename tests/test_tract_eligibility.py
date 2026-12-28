"""Automated tests for verified census-tract spatial joins and Section 30C gating."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_tract_eligibility = importlib.import_module("tract_eligibility")
assign_tract_eligibility = _tract_eligibility.assign_tract_eligibility
calculate_section_30c_credit = _tract_eligibility.calculate_section_30c_credit
load_tract_dataset = _tract_eligibility.load_tract_dataset

PARQUET_PATH = REPO_ROOT / "dlc_census_tracts.parquet"
METADATA_PATH = REPO_ROOT / "dlc_census_tracts_metadata.json"
GAS_STATIONS_PATH = REPO_ROOT / "gas_stations.parquet"


def test_no_synthetic_latitude_hash_in_grid_simulator() -> None:
    """Ensure the fabricated latitude-modulo hash has been completely removed."""
    source = (REPO_ROOT / "grid_simulator.py").read_text(encoding="utf-8")
    assert "7654321" not in source
    assert "% 100) < 40" not in source
    assert "Zero Proxy" not in source


def test_bundled_tract_dataset_loads_with_vintage_metadata() -> None:
    """Bundled GeoParquet and metadata JSON load cleanly with required fields."""
    tracts_gdf, metadata, warning = load_tract_dataset(PARQUET_PATH, METADATA_PATH)
    assert warning is None
    assert tracts_gdf is not None
    assert len(tracts_gdf) >= 400
    assert tracts_gdf.crs.to_epsg() == 4326
    assert "CEJST v1.0" in metadata.get("dataset_vintage", "")
    assert "IRS Notice 2024-20" in metadata.get("dataset_vintage", "")
    # Compact size for fast Streamlit cold starts (< 2 MB)
    assert PARQUET_PATH.stat().st_size < 2 * 1024 * 1024


@pytest.mark.parametrize(
    "label,lon,lat,expected_geoid,expected_j40,expected_30c",
    [
        ("both_j40_and_30c", -79.983571, 40.436848, "42003010302", True, True),
        ("30c_only_not_j40", -79.963825, 40.440804, "42003040200", False, True),
        ("j40_only_not_30c", -79.984371, 40.434583, "42003010301", True, False),
        ("neither_j40_nor_30c", -80.003390, 40.440530, "42003020100", False, False),
    ],
)
def test_known_allegheny_coordinates_return_exact_cejst_and_30c(
    label: str,
    lon: float,
    lat: float,
    expected_geoid: str,
    expected_j40: bool,
    expected_30c: bool,
) -> None:
    """Verify known coordinates in Allegheny County return exact CEJST and IRS 30C flags."""
    tracts_gdf, metadata, warning = load_tract_dataset(PARQUET_PATH, METADATA_PATH)
    assert warning is None

    sites = gpd.GeoDataFrame(
        {"name": [label]},
        geometry=[Point(lon, lat)],
        crs="EPSG:4326",
    )
    joined, warnings = assign_tract_eligibility(sites, tracts_gdf, metadata)
    assert warnings == []
    row = joined.iloc[0]
    assert bool(row["tract_verified"]) is True
    assert row["tract_geoid"] == expected_geoid
    assert bool(row["is_j40_dac"]) is expected_j40
    assert bool(row["is_30c_eligible"]) is expected_30c
    assert "CEJST v1.0" in row["dataset_vintage"]
    assert "IRS Notice 2024-20" in row["dataset_vintage"]


def test_j40_filter_and_kpis_on_bundled_gas_stations() -> None:
    """Justice40 filter isolates only verified CEJST sites and separates 30C eligibility."""
    tracts_gdf, metadata, warning = load_tract_dataset(PARQUET_PATH, METADATA_PATH)
    assert warning is None

    gas_gdf = gpd.read_parquet(GAS_STATIONS_PATH)
    joined, warnings = assign_tract_eligibility(gas_gdf, tracts_gdf, metadata)
    assert warnings == []
    assert len(joined) == len(gas_gdf)
    assert joined["tract_verified"].all()

    j40_only_df = joined[joined["is_j40_dac"] == True]  # noqa: E712
    assert len(j40_only_df) > 0
    assert len(j40_only_df) < len(joined)
    # Verify Justice40 and Section 30C are genuinely distinct on real DLC sites
    assert int(joined["is_j40_dac"].sum()) != int(joined["is_30c_eligible"].sum())


def test_missing_parquet_surfaces_unverified_warning_and_zero_credit(tmp_path: Path) -> None:
    """Removing the GeoParquet file yields explicit unverified warnings and $0 Section 30C credit."""
    missing_path = tmp_path / "does_not_exist.parquet"
    tracts_gdf, metadata, load_warning = load_tract_dataset(missing_path, tmp_path / "missing.json")
    assert tracts_gdf is None
    assert load_warning is not None
    assert "Unverified" in load_warning

    sites = gpd.GeoDataFrame(
        {"name": ["Pittsburgh Test Site"]},
        geometry=[Point(-79.983571, 40.436848)],
        crs="EPSG:4326",
    )
    joined, join_warnings = assign_tract_eligibility(sites, tracts_gdf, metadata)
    assert len(join_warnings) == 1
    row = joined.iloc[0]
    assert bool(row["tract_verified"]) is False
    assert row["tract_geoid"] == "Unverified"
    assert bool(row["is_j40_dac"]) is False
    assert bool(row["is_30c_eligible"]) is False

    credit = calculate_section_30c_credit(
        gross_capex=500000.0,
        ports=4,
        pwa_met=True,
        is_30c_eligible=bool(row["is_30c_eligible"]),
        tract_verified=bool(row["tract_verified"]),
    )
    assert credit == 0.0


def test_outside_coverage_coordinates_marked_unverified_with_zero_credit() -> None:
    """Coordinates outside Allegheny/Beaver counties are marked Unverified with $0 credit."""
    tracts_gdf, metadata, warning = load_tract_dataset(PARQUET_PATH, METADATA_PATH)
    assert warning is None

    # Coordinate in Los Angeles, CA (outside DLC Allegheny/Beaver coverage)
    sites = gpd.GeoDataFrame(
        {"name": ["Outside Coverage Site"]},
        geometry=[Point(-118.2437, 34.0522)],
        crs="EPSG:4326",
    )
    joined, join_warnings = assign_tract_eligibility(sites, tracts_gdf, metadata)
    assert len(join_warnings) == 1
    assert "outside verified census-tract polygon coverage" in join_warnings[0]
    row = joined.iloc[0]
    assert bool(row["tract_verified"]) is False
    assert row["tract_geoid"] == "Unverified"
    assert bool(row["is_j40_dac"]) is False
    assert bool(row["is_30c_eligible"]) is False

    assert (
        calculate_section_30c_credit(
            gross_capex=400000.0,
            ports=4,
            pwa_met=True,
            is_30c_eligible=bool(row["is_30c_eligible"]),
            tract_verified=bool(row["tract_verified"]),
        )
        == 0.0
    )


def test_section_30c_credit_gating_rules() -> None:
    """Section 30C credits apply 30%/6% capped at $100k/port ONLY for verified 30C-eligible tracts."""
    # Verified 30C eligible with PWA (30%)
    assert (
        calculate_section_30c_credit(500000.0, 4, True, is_30c_eligible=True, tract_verified=True)
        == 150000.0
    )
    # Verified 30C eligible without PWA (6%)
    assert (
        calculate_section_30c_credit(500000.0, 4, False, is_30c_eligible=True, tract_verified=True)
        == 30000.0
    )
    # Statutory cap at $100,000 per port
    assert (
        calculate_section_30c_credit(2000000.0, 4, True, is_30c_eligible=True, tract_verified=True)
        == 400000.0
    )
    # Verified ineligible (e.g., J40-only tract) -> $0
    assert (
        calculate_section_30c_credit(500000.0, 4, True, is_30c_eligible=False, tract_verified=True)
        == 0.0
    )
    # Unverified tract -> $0 even if flag were passed as True
    assert (
        calculate_section_30c_credit(500000.0, 4, True, is_30c_eligible=True, tract_verified=False)
        == 0.0
    )
