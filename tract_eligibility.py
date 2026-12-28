"""
Verified census-tract spatial join and IRS Section 30C planning-estimate helpers
for EV Grid Simulator.

Never falls back to synthetic coordinate hashes when tract data is missing or
a site falls outside tract polygon coverage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

DEFAULT_TRACT_PARQUET = Path("dlc_census_tracts.parquet")
DEFAULT_TRACT_METADATA = Path("dlc_census_tracts_metadata.json")

REQUIRED_TRACT_COLUMNS = {
    "tract_geoid",
    "is_j40_dac",
    "j40_basis",
    "is_30c_eligible",
    "section_30c_basis",
    "dataset_vintage",
    "geometry",
}

DEFAULT_VINTAGE = "CEJST v1.0 (Nov 2022) | IRS Notice 2024-20 / ANL 30C Portal (2020 Tracts)"


def load_tract_dataset(
    parquet_path: str | Path = DEFAULT_TRACT_PARQUET,
    metadata_path: str | Path = DEFAULT_TRACT_METADATA,
) -> tuple[gpd.GeoDataFrame | None, dict[str, Any], str | None]:
    """
    Load verified census-tract GeoParquet and optional sidecar metadata JSON.

    Returns:
        (tracts_gdf_or_None, metadata_dict, warning_message_or_None)
    """
    p_path = Path(parquet_path)
    m_path = Path(metadata_path)
    metadata: dict[str, Any] = {}

    if m_path.exists():
        try:
            metadata = json.loads(m_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}

    if not p_path.exists():
        return (
            None,
            metadata,
            f"Verified census-tract dataset (`{p_path.name}`) is missing. "
            "Justice40 DAC and IRS Section 30C eligibility are marked Unverified and Section 30C credits are disabled ($0).",
        )

    try:
        tracts_gdf = gpd.read_parquet(p_path)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return (
            None,
            metadata,
            f"Failed to read verified census-tract dataset (`{p_path.name}`): {exc}. "
            "Eligibility is marked Unverified and Section 30C credits are disabled ($0).",
        )

    if tracts_gdf.empty:
        return (
            None,
            metadata,
            f"Verified census-tract dataset (`{p_path.name}`) contains no tract polygons. "
            "Eligibility is marked Unverified and Section 30C credits are disabled ($0).",
        )

    missing = REQUIRED_TRACT_COLUMNS - set(tracts_gdf.columns)
    if missing:
        return (
            None,
            metadata,
            f"Verified census-tract dataset (`{p_path.name}`) is missing required columns ({sorted(missing)}). "
            "Eligibility is marked Unverified and Section 30C credits are disabled ($0).",
        )

    if tracts_gdf.crs is None:
        tracts_gdf = tracts_gdf.set_crs("EPSG:4326")
    elif tracts_gdf.crs.to_epsg() != 4326:
        tracts_gdf = tracts_gdf.to_crs("EPSG:4326")

    if "dataset_vintage" not in metadata and not tracts_gdf["dataset_vintage"].isna().all():
        metadata["dataset_vintage"] = str(tracts_gdf["dataset_vintage"].dropna().iloc[0])

    return tracts_gdf, metadata, None


def assign_tract_eligibility(
    sites_gdf: gpd.GeoDataFrame,
    tracts_gdf: gpd.GeoDataFrame | None,
    metadata: dict[str, Any] | None = None,
) -> tuple[gpd.GeoDataFrame, list[str]]:
    """
    Perform a verified point-in-polygon spatial join between candidate sites and
    official census-tract boundaries.

    If `tracts_gdf` is None/empty or a site falls outside tract polygon coverage,
    eligibility is marked Unverified (`tract_verified=False`, `is_j40_dac=False`,
    `is_30c_eligible=False`) with zero fallback to synthetic hashes.
    """
    result = sites_gdf.copy()
    warnings_list: list[str] = []
    vintage_fallback = (metadata or {}).get("dataset_vintage", "Unavailable")

    if result.empty:
        for col in (
            "tract_verified",
            "tract_geoid",
            "is_j40_dac",
            "j40_status",
            "j40_basis",
            "is_30c_eligible",
            "section_30c_status",
            "section_30c_basis",
            "qualification_basis",
            "dataset_vintage",
        ):
            result[col] = pd.Series(dtype=object)
        return result, warnings_list

    if tracts_gdf is None or tracts_gdf.empty:
        result["tract_verified"] = False
        result["tract_geoid"] = "Unverified"
        result["is_j40_dac"] = False
        result["j40_status"] = "Unverified (Tract Data Unavailable)"
        result["j40_basis"] = "Unverified — census-tract dataset unavailable"
        result["is_30c_eligible"] = False
        result["section_30c_status"] = "Unverified (Credits Disabled)"
        result["section_30c_basis"] = "Unverified — census-tract dataset unavailable"
        result["qualification_basis"] = "Unverified — census-tract dataset unavailable"
        result["dataset_vintage"] = vintage_fallback
        warnings_list.append(
            "Census-tract boundary dataset is unavailable. All sites are marked Unverified and Section 30C credits are set to $0."
        )
        return result, warnings_list

    sites_wgs84 = result.set_crs("EPSG:4326") if result.crs is None else result.to_crs("EPSG:4326")
    tracts_wgs84 = (
        tracts_gdf.set_crs("EPSG:4326")
        if tracts_gdf.crs is None
        else tracts_gdf.to_crs("EPSG:4326")
    )

    # Preserve original index for 1-to-1 mapping back to `result`
    sites_clean = sites_wgs84[["geometry"]].copy()
    tracts_cols = [
        "tract_geoid",
        "is_j40_dac",
        "j40_basis",
        "is_30c_eligible",
        "section_30c_basis",
        "dataset_vintage",
        "geometry",
    ]
    joined = gpd.sjoin(
        sites_clean,
        tracts_wgs84[tracts_cols],
        how="left",
        predicate="intersects",
    )
    joined = joined[~joined.index.duplicated(keep="first")].reindex(result.index)

    matched = joined["tract_geoid"].notna()
    unmatched_count = int((~matched).sum())

    result["tract_verified"] = matched.astype(bool)
    result["tract_geoid"] = joined["tract_geoid"].fillna("Unverified").astype(str)

    result["is_j40_dac"] = (matched & joined["is_j40_dac"].fillna(False).astype(bool)).astype(bool)
    result["is_30c_eligible"] = (
        matched & joined["is_30c_eligible"].fillna(False).astype(bool)
    ).astype(bool)

    result["j40_basis"] = joined["j40_basis"].where(
        matched, "Unverified — coordinates outside verified tract coverage"
    )
    result["section_30c_basis"] = joined["section_30c_basis"].where(
        matched, "Unverified — coordinates outside verified tract coverage"
    )
    result["dataset_vintage"] = joined["dataset_vintage"].where(matched, vintage_fallback)

    def _j40_status(row: pd.Series) -> str:
        if not row["tract_verified"]:
            return "Unverified (Outside Tract Coverage)"
        return "Yes (Verified CEJST v1.0 DAC)" if row["is_j40_dac"] else "No (Not CEJST DAC)"

    def _30c_status(row: pd.Series) -> str:
        if not row["tract_verified"]:
            return "Unverified (Credits Disabled)"
        return (
            "Eligible (Verified IRS 30C Tract)"
            if row["is_30c_eligible"]
            else "Ineligible (Non-30C Tract)"
        )

    def _combined_basis(row: pd.Series) -> str:
        if not row["tract_verified"]:
            return "Unverified — coordinates outside verified tract coverage"
        return f"30C: {row['section_30c_basis']} | J40: {row['j40_basis']}"

    result["j40_status"] = result.apply(_j40_status, axis=1)
    result["section_30c_status"] = result.apply(_30c_status, axis=1)
    result["qualification_basis"] = result.apply(_combined_basis, axis=1)

    if unmatched_count > 0:
        warnings_list.append(
            f"{unmatched_count} site(s) fall outside verified census-tract polygon coverage. "
            "Those sites are marked Unverified and their Section 30C planning credits are disabled ($0)."
        )

    return result, warnings_list


def calculate_section_30c_credit(
    gross_capex: float,
    ports: int,
    pwa_met: bool,
    is_30c_eligible: bool,
    tract_verified: bool = True,
) -> float:
    """
    Calculate an IRS Section 30C Alternative Fuel Vehicle Refueling Property Credit
    planning estimate, strictly gated on verified `is_30c_eligible` tract status.

    Not formal tax or legal advice.
    """
    if not tract_verified or not is_30c_eligible:
        return 0.0
    credit_rate = 0.30 if pwa_met else 0.06
    potential_credit = float(gross_capex) * credit_rate
    max_allowable_credit = float(ports) * 100000.0
    return float(min(potential_credit, max_allowable_credit))
