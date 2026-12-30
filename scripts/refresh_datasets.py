#!/usr/bin/env python3
"""Unified ETL pipeline to refresh PennDOT traffic & optional NREL DCFC datasets and generate data_manifest.json.

Downloads PennDOT roadway traffic volume geometries for the Duquesne Light Company
footprint (Allegheny County = CTY_CODE '02', Beaver County = CTY_CODE '04'),
optionally refreshes `chargers.parquet` from the NREL Alternative Fuel Stations API
when `NREL_API_KEY` is provided, validates required schemas and geometry columns,
and records provenance metadata for all bundled datasets in the canonical dict-keyed
`data_manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import requests
from shapely.geometry import shape

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PENNDOT_TRAFFIC_LAYER_URL = (
    "https://gis.penndot.pa.gov/gis/rest/services/opendata/roadwaytraffic/MapServer/0"
)
PENNDOT_TRAFFIC_QUERY_URL = f"{PENNDOT_TRAFFIC_LAYER_URL}/query"
DLC_COUNTY_CODES = ("02", "04")  # Allegheny ('02') and Beaver ('04')
TRAFFIC_OUT_FIELDS = ("ST_RT_NO", "CUR_AADT", "TRK_PCT", "SEG_LNGTH_FEET", "CTY_CODE")
REQUIRED_TRAFFIC_COLUMNS = ("CUR_AADT", "TRK_PCT", "geometry")

DATASET_METADATA: dict[str, dict[str, Any]] = {
    "traffic": {
        "file": "dlc_traffic.parquet",
        "source_name": "PennDOT Roadway Traffic Volumes (RMSSEG - Allegheny & Beaver Counties)",
        "source_url": PENNDOT_TRAFFIC_LAYER_URL,
        "geometry_source": "geoparquet",
        "required_columns": ("ST_RT_NO", "CUR_AADT", "TRK_PCT"),
    },
    "hud_muds": {
        "file": "dlc_hud_muds.parquet",
        "source_name": "HUD Multifamily Assisted Properties (DLC Footprint)",
        "source_url": "https://hudgis-hud.opendata.arcgis.com/",
        "geometry_source": "lat_lon_columns",
        "required_columns": ("PROPERTY_NAME_TEXT", "TOTAL_UNIT_COUNT", "LAT", "LON"),
    },
    "chargers": {
        "file": "chargers.parquet",
        "source_name": "NREL AFDC Offline DCFC Snapshot (DLC Footprint)",
        "source_url": "https://developer.nlr.gov/api/alt-fuel-stations/v1.json",
        "geometry_source": "geoparquet",
        "required_columns": ("station_name", "ev_network", "ev_dc_fast_num", "geometry"),
    },
    "gas_stations": {
        "file": "gas_stations.parquet",
        "source_name": "OpenStreetMap Candidate Gas Station Sites (DLC Footprint)",
        "source_url": "https://www.openstreetmap.org/",
        "geometry_source": "geoparquet",
        "required_columns": ("name", "geometry"),
    },
    "county_boundaries": {
        "file": "county_boundaries.parquet",
        "source_name": "Pennsylvania County Boundaries (Allegheny & Beaver)",
        "source_url": "https://www.pasda.psu.edu/",
        "geometry_source": "geoparquet",
        "required_columns": ("geometry",),
    },
}


def fetch_penndot_traffic(
    county_codes: tuple[str, ...] = DLC_COUNTY_CODES,
    page_size: int = 1000,
    timeout: int = 30,
    session: requests.Session | None = None,
) -> gpd.GeoDataFrame:
    """Fetch PennDOT roadway traffic segments with geometries via ArcGIS REST pagination."""
    http = session or requests.Session()
    codes_sql = ", ".join(f"'{code}'" for code in county_codes)
    where_clause = f"CTY_CODE IN ({codes_sql})"

    all_features: list[dict[str, Any]] = []
    offset = 0

    while True:
        params = {
            "where": where_clause,
            "outFields": ",".join(TRAFFIC_OUT_FIELDS),
            "outSR": "4326",
            "f": "geojson",
            "resultOffset": offset,
            "resultRecordCount": page_size,
            "orderByFields": "OBJECTID",
        }
        response = http.get(PENNDOT_TRAFFIC_QUERY_URL, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()

        if "error" in payload:
            raise RuntimeError(f"PennDOT API error: {payload['error']}")

        features = payload.get("features", [])
        if not features:
            break

        all_features.extend(features)
        if len(features) < page_size:
            break
        offset += len(features)

    if not all_features:
        raise ValueError("PennDOT API returned zero roadway traffic features for DLC counties.")

    rows: list[dict[str, Any]] = []
    geometries = []
    for feat in all_features:
        geom_dict = feat.get("geometry")
        if not geom_dict:
            continue
        geom = shape(geom_dict)
        if geom.is_empty:
            continue
        props = feat.get("properties") or {}
        row = {field: props.get(field) for field in TRAFFIC_OUT_FIELDS}
        rows.append(row)
        geometries.append(geom)

    if not rows:
        raise ValueError("PennDOT API returned no features with valid geometries.")

    gdf = gpd.GeoDataFrame(rows, geometry=geometries, crs="EPSG:4326")
    return validate_traffic_gdf(gdf)


def validate_traffic_gdf(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Validate and normalize PennDOT traffic GeoDataFrame before writing GeoParquet."""
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError("Traffic dataset must be a GeoDataFrame.")

    missing = [col for col in REQUIRED_TRAFFIC_COLUMNS if col not in gdf.columns]
    if missing:
        raise ValueError(f"Traffic dataset missing required columns: {missing}")

    cleaned = gdf.copy()
    cleaned["CUR_AADT"] = pd.to_numeric(cleaned["CUR_AADT"], errors="coerce")
    cleaned["TRK_PCT"] = pd.to_numeric(cleaned["TRK_PCT"], errors="coerce")
    if "SEG_LNGTH_FEET" in cleaned.columns:
        cleaned["SEG_LNGTH_FEET"] = pd.to_numeric(cleaned["SEG_LNGTH_FEET"], errors="coerce")
    if "ST_RT_NO" in cleaned.columns:
        cleaned["ST_RT_NO"] = cleaned["ST_RT_NO"].astype(str)
    if "CTY_CODE" in cleaned.columns:
        cleaned["CTY_CODE"] = cleaned["CTY_CODE"].astype(str).str.zfill(2)

    cleaned = cleaned[cleaned.geometry.notna() & (~cleaned.geometry.is_empty)].copy()
    cleaned = cleaned.dropna(subset=["CUR_AADT", "TRK_PCT"]).reset_index(drop=True)

    if cleaned.empty:
        raise ValueError("Traffic dataset has zero valid rows after geometry and AADT validation.")

    cleaned["CUR_AADT"] = cleaned["CUR_AADT"].astype("int64")
    cleaned["TRK_PCT"] = cleaned["TRK_PCT"].astype("float64")

    if cleaned.crs is None:
        cleaned = cleaned.set_crs("EPSG:4326")
    elif cleaned.crs.to_epsg() != 4326:
        cleaned = cleaned.to_crs("EPSG:4326")

    return cleaned


def write_traffic_geoparquet(gdf: gpd.GeoDataFrame, output_path: Path) -> Path:
    """Write validated traffic GeoDataFrame as compact GeoParquet and verify readability."""
    validated = validate_traffic_gdf(gdf)
    validated.to_parquet(output_path, index=False, compression="zstd")

    # Round-trip verification via GeoPandas and PyArrow geo metadata
    pf = pq.ParquetFile(output_path)
    meta = pf.schema_arrow.metadata or {}
    if b"geo" not in meta:
        raise ValueError(f"{output_path} is missing GeoParquet 'geo' metadata.")

    verify_gdf = gpd.read_parquet(output_path)
    if verify_gdf.empty or verify_gdf.geometry.isna().any():
        raise ValueError(f"Round-trip verification failed for {output_path}.")
    for col in REQUIRED_TRAFFIC_COLUMNS:
        if col not in verify_gdf.columns:
            raise ValueError(f"Round-trip verification missing column '{col}' in {output_path}.")

    return output_path


def refresh_chargers_from_nrel(api_key: str, output_dir: Path | None = None) -> bool:
    """Optionally refresh chargers.parquet from NREL API after schema and row-count validation."""
    from data_loader import build_nrel_request

    target_dir = output_dir or REPO_ROOT
    boundaries_path = target_dir / "county_boundaries.parquet"
    county_boundaries = gpd.read_parquet(boundaries_path)
    if county_boundaries.crs is None:
        county_boundaries = county_boundaries.set_crs("EPSG:4326")

    cleaned_api_key = api_key.strip()
    url, params = build_nrel_request(cleaned_api_key, county_boundaries)
    params.pop("api_key", None)
    resp = requests.get(
        url,
        params=params,
        headers={"X-Api-Key": cleaned_api_key},
        timeout=20,
    )
    resp.raise_for_status()
    stations = resp.json().get("fuel_stations", [])
    if not stations:
        raise ValueError("NREL API returned zero fuel_stations records")

    df = pd.DataFrame(stations)
    if "ev_dc_fast_num" in df.columns:
        df["ev_dc_fast_num"] = pd.to_numeric(df["ev_dc_fast_num"], errors="coerce").fillna(0)
        df = df[df["ev_dc_fast_num"] > 0].copy()

    df = df.dropna(subset=["longitude", "latitude"])
    if df.empty:
        raise ValueError("NREL API yielded zero valid DCFC station coordinates")

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )
    local = gpd.sjoin(gdf, county_boundaries, how="inner", predicate="intersects")
    if local.empty:
        raise ValueError("Spatial join with county_boundaries.parquet yielded zero chargers")

    out = gpd.GeoDataFrame(
        {
            "station_name": local["station_name"].fillna("DC Fast Charger"),
            "ev_network": local.get(
                "ev_network", pd.Series(["Unknown Network"] * len(local))
            ).fillna("Unknown Network"),
            "ev_dc_fast_num": local["ev_dc_fast_num"].astype(int),
        },
        geometry=local.geometry.values,
        crs="EPSG:4326",
    )
    out.to_parquet(target_dir / "chargers.parquet", index=False)
    return True


def inspect_parquet_dataset(
    file_path: Path, metadata: dict[str, Any], refreshed_at: str
) -> dict[str, Any]:
    """Inspect a bundled Parquet file and build its manifest entry."""
    entry: dict[str, Any] = {
        "file": metadata["file"],
        "source_name": metadata["source_name"],
        "source_url": metadata["source_url"],
        "refreshed_at": refreshed_at,
        "exists": file_path.exists(),
        "row_count": 0,
        "geoparquet_valid": False,
        "geometry_source": metadata["geometry_source"],
        "crs": None,
        "columns": [],
    }

    if not file_path.exists():
        return entry

    pf = pq.ParquetFile(file_path)
    arrow_meta = pf.schema_arrow.metadata or {}
    has_geo_meta = b"geo" in arrow_meta
    entry["row_count"] = int(pf.metadata.num_rows)
    entry["columns"] = [col for col in pf.schema_arrow.names if col != "__index_level_0__"]

    if has_geo_meta:
        try:
            gdf = gpd.read_parquet(file_path)
            valid_geoms = (
                not gdf.empty
                and "geometry" in gdf.columns
                and not gdf.geometry.isna().all()
                and not gdf.geometry.is_empty.all()
            )
            entry["geoparquet_valid"] = bool(valid_geoms)
            entry["crs"] = (
                f"EPSG:{gdf.crs.to_epsg()}" if gdf.crs and gdf.crs.to_epsg() else str(gdf.crs)
            )
            entry["geometry_source"] = "geoparquet"
        except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            entry["geoparquet_valid"] = False
    else:
        df = pd.read_parquet(file_path)
        entry["row_count"] = len(df)
        if {"LAT", "LON"}.issubset(df.columns):
            valid_coords = df[["LAT", "LON"]].dropna()
            entry["valid_coordinate_rows"] = len(valid_coords)
            entry["crs"] = "EPSG:4326"
            entry["geometry_source"] = "lat_lon_columns"

    return entry


def validate_manifest_datasets(manifest: dict[str, Any]) -> None:
    """Validate that all bundled datasets exist, have rows, and contain required columns."""
    datasets = manifest.get("datasets")
    if not isinstance(datasets, dict):
        raise ValueError("Manifest 'datasets' field must be a dict keyed by dataset name.")

    for key, meta in DATASET_METADATA.items():
        entry = datasets.get(key)
        if not isinstance(entry, dict) or not entry.get("exists"):
            raise FileNotFoundError(f"Required dataset missing: {meta['file']}")
        if int(entry.get("row_count", 0)) <= 0:
            raise ValueError(f"Dataset {meta['file']} is empty (0 rows)")
        columns = set(entry.get("columns", []))
        missing = [col for col in meta.get("required_columns", ()) if col not in columns]
        if missing:
            raise ValueError(f"Dataset {meta['file']} missing required columns: {missing}")


def build_manifest(
    output_dir: Path,
    refreshed_datasets: set[str] | None = None,
    existing_manifest: dict[str, Any] | None = None,
    now_iso: str | None = None,
    nrel_refreshed: bool | None = None,
) -> dict[str, Any]:
    """Build the canonical dict-keyed data_manifest.json payload for all bundled datasets."""
    timestamp = now_iso or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    refreshed = refreshed_datasets or set()
    raw_prev = (existing_manifest or {}).get("datasets", {})
    prev_datasets = raw_prev if isinstance(raw_prev, dict) else {}

    datasets_manifest: dict[str, Any] = {}
    for key, meta in DATASET_METADATA.items():
        file_path = output_dir / meta["file"]
        prev_entry = prev_datasets.get(key)
        if key in refreshed or not isinstance(prev_entry, dict):
            item_timestamp = timestamp
        else:
            item_timestamp = prev_entry.get("refreshed_at", timestamp)
        entry = inspect_parquet_dataset(file_path, meta, item_timestamp)
        if key == "chargers" and nrel_refreshed is not None:
            entry["upstream_refreshed"] = bool(nrel_refreshed)
        datasets_manifest[key] = entry

    return {
        "schema_version": "1.0",
        "generated_at": timestamp,
        "footprint": "Duquesne Light Company (Allegheny & Beaver Counties, PA)",
        "datasets": datasets_manifest,
    }


def run_etl(
    output_dir: Path,
    skip_fetch: bool = False,
    skip_nrel: bool = False,
    nrel_api_key: str | None = None,
) -> dict[str, Any]:
    """Run PennDOT traffic and optional NREL DCFC refreshes, then write data_manifest.json."""
    manifest_path = output_dir / "data_manifest.json"
    existing_manifest = None
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("datasets"), dict):
                existing_manifest = loaded
        except (OSError, json.JSONDecodeError):
            existing_manifest = None

    refreshed: set[str] = set()
    if not skip_fetch:
        traffic_gdf = fetch_penndot_traffic()
        write_traffic_geoparquet(traffic_gdf, output_dir / "dlc_traffic.parquet")
        refreshed.add("traffic")

    refreshed_nrel = False
    if not skip_nrel:
        api_key = (
            nrel_api_key if nrel_api_key is not None else os.environ.get("NREL_API_KEY", "")
        ).strip()
        if api_key and api_key != "YOUR_NREL_API_KEY_HERE":
            try:
                refreshed_nrel = refresh_chargers_from_nrel(api_key, output_dir=output_dir)
                if refreshed_nrel:
                    refreshed.add("chargers")
            except (
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                requests.RequestException,
            ) as exc:
                print(f"Warning: NREL refresh skipped due to error: {exc}", file=sys.stderr)

    manifest = build_manifest(
        output_dir=output_dir,
        refreshed_datasets=refreshed,
        existing_manifest=existing_manifest,
        nrel_refreshed=refreshed_nrel,
    )
    validate_manifest_datasets(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refresh PennDOT traffic & optional NREL DCFC datasets and update data_manifest.json."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT,
        help="Directory containing bundled Parquet files and data_manifest.json.",
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip downloading PennDOT traffic data.",
    )
    parser.add_argument(
        "--skip-nrel",
        action="store_true",
        help="Skip optional NREL DCFC API refresh even if NREL_API_KEY is set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = run_etl(
        output_dir=args.output_dir,
        skip_fetch=args.skip_fetch,
        skip_nrel=args.skip_nrel,
    )
    traffic_info = manifest["datasets"]["traffic"]
    chargers_info = manifest["datasets"]["chargers"]
    print(
        f"ETL complete: dlc_traffic.parquet rows={traffic_info['row_count']} "
        f"geoparquet_valid={traffic_info['geoparquet_valid']} "
        f"chargers_rows={chargers_info['row_count']} "
        f"nrel_refreshed={chargers_info.get('upstream_refreshed', False)}"
    )


if __name__ == "__main__":
    main()
