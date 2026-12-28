#!/usr/bin/env python3
"""
Refresh verified CEJST v1.0 (Justice40 DAC) and IRS Section 30C census-tract
GeoParquet dataset for Allegheny (42003) and Beaver (42007) counties.

Sources:
  - US Census Bureau 2020 Cartographic Boundary Tracts (PA):
      https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_42_tract_500k.zip
  - US Census Bureau 2020-to-2010 Tract Relationship File (PA):
      https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/tab20_tract20_tract10_st42.txt
  - CEJST v1.0 (White House CEQ, Nov 2022 via Esri Living Atlas):
      https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/usa_november_2022/FeatureServer/0
  - IRS Section 30C Eligible Tracts (Argonne National Laboratory / IRS Notice 2024-20):
      https://services3.arcgis.com/iG55tqjCD4FDcr5N/arcgis/rest/services/30C_Portal_April_Update/FeatureServer
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

CENSUS_2020_PA_TRACTS_URL = (
    "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_42_tract_500k.zip"
)
CENSUS_2020_2010_REL_PA_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/tab20_tract20_tract10_st42.txt"
)
CEJST_V1_FEATURE_URL = (
    "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/"
    "usa_november_2022/FeatureServer/0/query"
)
ANL_30C_BASE_URL = (
    "https://services3.arcgis.com/iG55tqjCD4FDcr5N/arcgis/rest/services/"
    "30C_Portal_April_Update/FeatureServer"
)

TARGET_COUNTIES = ("42003", "42007")  # Allegheny County, Beaver County (PA)

CEJST_VINTAGE = "CEJST v1.0 (Nov 2022)"
IRS_30C_VINTAGE = "IRS Notice 2024-20 / ANL 30C Portal (2020 Tracts)"
CENSUS_VINTAGE = "US Census TIGER/Line 2020 Cartographic Boundaries (500k)"
DATASET_VINTAGE = f"{CEJST_VINTAGE} | {IRS_30C_VINTAGE}"

REQUIRED_COLUMNS = [
    "tract_geoid",
    "cejst_geoid10",
    "state_fips",
    "county_fips",
    "tract_name",
    "is_j40_dac",
    "j40_basis",
    "is_30c_eligible",
    "section_30c_basis",
    "cejst_vintage",
    "irs_30c_vintage",
    "dataset_vintage",
    "geometry",
]

CEJST_BURDEN_FIELDS = {
    "N_CLT": "Climate Change",
    "N_ENY": "Energy",
    "N_TRN": "Transportation",
    "N_HSG": "Housing",
    "N_PLN": "Legacy Pollution",
    "N_WTR": "Water & Wastewater",
    "N_HLTH": "Health",
    "N_WKFC": "Workforce Development",
}


def query_arcgis_all(url: str, where: str, out_fields: str, timeout: int = 30) -> list[dict]:
    """Fetch all records from an ArcGIS FeatureServer query endpoint with pagination."""
    all_rows: list[dict] = []
    offset = 0
    page_size = 1000
    session = requests.Session()
    while True:
        params = {
            "where": where,
            "outFields": out_fields,
            "returnGeometry": "false",
            "f": "json",
            "resultOffset": offset,
            "resultRecordCount": page_size,
        }
        resp = session.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        if "error" in payload:
            raise RuntimeError(f"ArcGIS query error from {url}: {payload['error']}")
        features = payload.get("features", [])
        if not features:
            break
        all_rows.extend(f["attributes"] for f in features)
        if len(features) < page_size and not payload.get("exceededTransferLimit"):
            break
        offset += len(features)
    return all_rows


def fetch_census_tracts_pa(counties: tuple[str, ...] = TARGET_COUNTIES) -> gpd.GeoDataFrame:
    """Download 2020 PA Census Tracts and filter to target county FIPS prefixes."""
    resp = requests.get(CENSUS_2020_PA_TRACTS_URL, timeout=60)
    resp.raise_for_status()
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            zf.extractall(tmpdir)
        shp_files = list(Path(tmpdir).glob("*.shp"))
        if not shp_files:
            raise RuntimeError("No .shp file found inside Census TIGER 2020 PA zip")
        gdf = gpd.read_file(shp_files[0])

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    gdf["tract_geoid"] = gdf["GEOID"].astype(str).str.zfill(11)
    gdf["state_fips"] = gdf["tract_geoid"].str.slice(0, 2)
    gdf["county_fips"] = gdf["tract_geoid"].str.slice(0, 5)
    gdf["tract_name"] = gdf["NAMELSAD"].astype(str)
    gdf = gdf[gdf["county_fips"].isin(counties)].copy()
    return gdf[["tract_geoid", "state_fips", "county_fips", "tract_name", "geometry"]].reset_index(
        drop=True
    )


def fetch_2020_to_2010_crosswalk(counties: tuple[str, ...] = TARGET_COUNTIES) -> pd.DataFrame:
    """Download official Census 2020-to-2010 tract relationship file and pick primary 2010 tract."""
    resp = requests.get(CENSUS_2020_2010_REL_PA_URL, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(
        io.StringIO(resp.text),
        sep="|",
        dtype={"GEOID_TRACT_20": str, "GEOID_TRACT_10": str},
    )
    df["GEOID_TRACT_20"] = df["GEOID_TRACT_20"].str.zfill(11)
    df["GEOID_TRACT_10"] = df["GEOID_TRACT_10"].str.zfill(11)
    df = df[df["GEOID_TRACT_20"].str.slice(0, 5).isin(counties)].copy()
    df["AREALAND_PART"] = pd.to_numeric(df["AREALAND_PART"], errors="coerce").fillna(0)
    # Primary 2010 tract by largest overlapping land area avoids sliver-boundary artifacts
    primary = (
        df.sort_values(["GEOID_TRACT_20", "AREALAND_PART"], ascending=[True, False])
        .drop_duplicates(subset=["GEOID_TRACT_20"], keep="first")
        .rename(columns={"GEOID_TRACT_20": "tract_geoid", "GEOID_TRACT_10": "cejst_geoid10"})
    )
    return primary[["tract_geoid", "cejst_geoid10"]].reset_index(drop=True)


def format_cejst_basis(row: dict) -> str:
    """Format a human-readable CEJST v1.0 qualification basis string."""
    is_dac = int(row.get("SN_C") or 0) == 1
    if not is_dac:
        return "Not Designated (CEJST v1.0)"
    categories = [
        label for field, label in CEJST_BURDEN_FIELDS.items() if int(row.get(field) or 0) == 1
    ]
    tribal = str(row.get("SN_T") or "").strip() in ("1", "True", "true")
    adjacent = int(row.get("ADJ_ET") or 0) == 1
    parts = list(categories)
    if tribal:
        parts.append("Tribal Overlap")
    if adjacent and not parts:
        parts.append("Adjacent Tract Criterion")
    if parts:
        return f"CEJST v1.0 DAC ({', '.join(parts)})"
    return "CEJST v1.0 DAC"


def fetch_cejst_attributes(counties: tuple[str, ...] = TARGET_COUNTIES) -> pd.DataFrame:
    """Fetch official CEJST v1.0 attributes for target counties."""
    where = " OR ".join(f"GEOID10 LIKE '{c}%'" for c in counties)
    out_fields = ",".join(["GEOID10", "SN_C", "SN_T", "ADJ_ET", *CEJST_BURDEN_FIELDS.keys()])
    rows = query_arcgis_all(CEJST_V1_FEATURE_URL, where=where, out_fields=out_fields)
    records = []
    for row in rows:
        geoid10 = str(row.get("GEOID10", "")).zfill(11)
        is_dac = int(row.get("SN_C") or 0) == 1
        records.append(
            {
                "cejst_geoid10": geoid10,
                "is_j40_dac": is_dac,
                "j40_basis": format_cejst_basis(row),
            }
        )
    return pd.DataFrame(records).drop_duplicates(subset=["cejst_geoid10"])


def fetch_irs_30c_attributes(counties: tuple[str, ...] = TARGET_COUNTIES) -> pd.DataFrame:
    """Fetch official ANL / IRS Section 30C 2020 tract eligibility flags."""
    where = " OR ".join(f"tract LIKE '{c}%'" for c in counties)
    nmtc_rows = query_arcgis_all(
        f"{ANL_30C_BASE_URL}/1/query", where=where, out_fields="tract,nmtc,nonurb"
    )
    nonurb_rows = query_arcgis_all(
        f"{ANL_30C_BASE_URL}/2/query", where=where, out_fields="tract,nmtc,nonurb"
    )
    by_tract: dict[str, dict[str, bool]] = {}
    for row in nmtc_rows + nonurb_rows:
        geoid = str(row.get("tract", "")).zfill(11)
        entry = by_tract.setdefault(geoid, {"nmtc": False, "nonurb": False})
        if int(row.get("nmtc") or 0) == 1:
            entry["nmtc"] = True
        if int(row.get("nonurb") or 0) == 1:
            entry["nonurb"] = True

    records = []
    for geoid, flags in by_tract.items():
        nmtc = flags["nmtc"]
        nonurb = flags["nonurb"]
        if nmtc and nonurb:
            basis = "Low-Income Community (NMTC) & Non-Urban Area"
        elif nmtc:
            basis = "Low-Income Community (NMTC)"
        elif nonurb:
            basis = "Non-Urban Area"
        else:
            basis = "Ineligible (Urban, Non-LIC)"
        records.append(
            {
                "tract_geoid": geoid,
                "is_30c_eligible": bool(nmtc or nonurb),
                "section_30c_basis": basis,
            }
        )
    return pd.DataFrame(records)


def validate_tract_gdf(gdf: gpd.GeoDataFrame, min_rows: int = 400) -> dict:
    """Validate schema, CRS, geometry integrity, and minimum row counts."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in gdf.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    if len(gdf) < min_rows:
        raise ValueError(f"Expected at least {min_rows} tracts, got {len(gdf)}")
    if gdf.crs is None or gdf.crs.to_epsg() != 4326:
        raise ValueError(f"Expected EPSG:4326 CRS, got {gdf.crs}")
    if gdf["tract_geoid"].isna().any() or gdf["tract_geoid"].duplicated().any():
        raise ValueError("tract_geoid contains nulls or duplicates")
    if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
        raise ValueError("Dataset contains null or empty geometries")
    invalid_count = int((~gdf.geometry.is_valid).sum())
    if invalid_count > 0:
        raise ValueError(f"Dataset contains {invalid_count} invalid geometries")

    j40_count = int(gdf["is_j40_dac"].sum())
    c30_count = int(gdf["is_30c_eligible"].sum())
    if j40_count == 0:
        raise ValueError("Validation failed: zero Justice40 DAC tracts found")
    if c30_count == 0:
        raise ValueError("Validation failed: zero IRS Section 30C eligible tracts found")

    return {
        "total_tracts": len(gdf),
        "j40_dac_tracts": j40_count,
        "section_30c_eligible_tracts": c30_count,
        "both_j40_and_30c_tracts": int((gdf["is_j40_dac"] & gdf["is_30c_eligible"]).sum()),
        "j40_only_tracts": int((gdf["is_j40_dac"] & ~gdf["is_30c_eligible"]).sum()),
        "section_30c_only_tracts": int((~gdf["is_j40_dac"] & gdf["is_30c_eligible"]).sum()),
    }


def build_dlc_tracts(county_boundaries_path: Path) -> tuple[gpd.GeoDataFrame, dict]:
    """Fetch, join, clip, and validate Allegheny & Beaver County census tracts."""
    tracts_gdf = fetch_census_tracts_pa(TARGET_COUNTIES)
    crosswalk_df = fetch_2020_to_2010_crosswalk(TARGET_COUNTIES)
    cejst_df = fetch_cejst_attributes(TARGET_COUNTIES)
    irs_30c_df = fetch_irs_30c_attributes(TARGET_COUNTIES)

    merged = tracts_gdf.merge(crosswalk_df, on="tract_geoid", how="left")
    merged = merged.merge(cejst_df, on="cejst_geoid10", how="left")
    merged = merged.merge(irs_30c_df, on="tract_geoid", how="left")

    merged["cejst_geoid10"] = merged["cejst_geoid10"].fillna(merged["tract_geoid"])
    merged["is_j40_dac"] = merged["is_j40_dac"].fillna(False).astype(bool)
    merged["j40_basis"] = merged["j40_basis"].fillna("Not Designated (CEJST v1.0)")
    merged["is_30c_eligible"] = merged["is_30c_eligible"].fillna(False).astype(bool)
    merged["section_30c_basis"] = merged["section_30c_basis"].fillna("Ineligible (Urban, Non-LIC)")
    merged["cejst_vintage"] = CEJST_VINTAGE
    merged["irs_30c_vintage"] = IRS_30C_VINTAGE
    merged["dataset_vintage"] = DATASET_VINTAGE

    # Clip to county_boundaries.parquet to keep GeoParquet compact for fast Streamlit cold starts
    county_boundaries = gpd.read_parquet(county_boundaries_path)
    if county_boundaries.crs is None:
        county_boundaries = county_boundaries.set_crs("EPSG:4326")
    else:
        county_boundaries = county_boundaries.to_crs("EPSG:4326")

    clipped = gpd.clip(merged, county_boundaries)
    clipped["geometry"] = clipped.geometry.make_valid()
    clipped = clipped[~clipped.geometry.is_empty].copy()
    clipped = clipped[REQUIRED_COLUMNS].sort_values("tract_geoid").reset_index(drop=True)

    counts = validate_tract_gdf(clipped, min_rows=400)
    metadata = {
        "dataset_vintage": DATASET_VINTAGE,
        "cejst_vintage": CEJST_VINTAGE,
        "irs_30c_vintage": IRS_30C_VINTAGE,
        "census_vintage": CENSUS_VINTAGE,
        "counties": list(TARGET_COUNTIES),
        "refreshed_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "census_tracts": CENSUS_2020_PA_TRACTS_URL,
            "census_crosswalk": CENSUS_2020_2010_REL_PA_URL,
            "cejst": CEJST_V1_FEATURE_URL,
            "irs_30c": ANL_30C_BASE_URL,
        },
        "counts": counts,
    }
    return clipped, metadata


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Refresh verified DLC census-tract GeoParquet.")
    parser.add_argument(
        "--county-boundaries",
        type=Path,
        default=repo_root / "county_boundaries.parquet",
        help="Path to county_boundaries.parquet for clipping.",
    )
    parser.add_argument(
        "--output-parquet",
        type=Path,
        default=repo_root / "dlc_census_tracts.parquet",
        help="Destination GeoParquet path.",
    )
    parser.add_argument(
        "--output-metadata",
        type=Path,
        default=repo_root / "dlc_census_tracts_metadata.json",
        help="Destination JSON metadata path.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and write artifacts to a temporary directory without modifying tracked files.",
    )
    args = parser.parse_args()

    gdf, metadata = build_dlc_tracts(args.county_boundaries)

    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_parquet = Path(tmpdir) / "dlc_census_tracts.parquet"
            tmp_meta = Path(tmpdir) / "dlc_census_tracts_metadata.json"
            gdf.to_parquet(tmp_parquet, index=False, compression="snappy")
            tmp_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            # Re-read to verify round-trip serialization
            reloaded = gpd.read_parquet(tmp_parquet)
            validate_tract_gdf(reloaded, min_rows=400)
            size_kb = tmp_parquet.stat().st_size / 1024.0
            print(f"[DRY RUN] Validated {len(reloaded)} tracts ({size_kb:.1f} KB).")
            print(json.dumps(metadata, indent=2))
    else:
        gdf.to_parquet(args.output_parquet, index=False, compression="snappy")
        args.output_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        size_kb = os.path.getsize(args.output_parquet) / 1024.0
        print(f"Wrote {len(gdf)} tracts to {args.output_parquet} ({size_kb:.1f} KB).")
        print(f"Wrote metadata to {args.output_metadata}.")
        print(json.dumps(metadata["counts"], indent=2))


if __name__ == "__main__":
    main()
