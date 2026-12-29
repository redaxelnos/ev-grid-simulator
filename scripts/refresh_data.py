"""Validate and optionally refresh static Parquet datasets for ev-grid-simulator."""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATASET_SPECS = [
    {
        "source": "nrel_afdc_dcfc_chargers",
        "file": "chargers.parquet",
        "geo": True,
        "required_columns": ["station_name", "ev_network", "ev_dc_fast_num", "geometry"],
    },
    {
        "source": "census_tiger_dlc_counties",
        "file": "county_boundaries.parquet",
        "geo": True,
        "required_columns": ["geometry"],
    },
    {
        "source": "hud_multifamily_muds",
        "file": "dlc_hud_muds.parquet",
        "geo": False,
        "required_columns": ["PROPERTY_NAME_TEXT", "TOTAL_UNIT_COUNT", "LAT", "LON"],
    },
    {
        "source": "penndot_aadt_traffic",
        "file": "dlc_traffic.parquet",
        "geo": False,
        "required_columns": ["ST_RT_NO", "CUR_AADT", "TRK_PCT"],
    },
    {
        "source": "osm_candidate_gas_stations",
        "file": "gas_stations.parquet",
        "geo": True,
        "required_columns": ["name", "geometry"],
    },
]


def refresh_chargers_from_nrel(api_key: str) -> bool:
    """Optionally refresh chargers.parquet from NREL API after schema and row-count validation."""
    from data_loader import build_nrel_request

    boundaries_path = REPO_ROOT / "county_boundaries.parquet"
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
    out.to_parquet(REPO_ROOT / "chargers.parquet", index=False)
    return True


def validate_parquet(spec: dict) -> dict:
    path = REPO_ROOT / spec["file"]
    if not path.exists():
        raise FileNotFoundError(f"Required dataset missing: {spec['file']}")

    if spec["geo"]:
        df = gpd.read_parquet(path)
        columns = list(df.columns)
        row_count = len(df)
    else:
        table = pq.read_table(path)
        columns = list(table.column_names)
        row_count = table.num_rows

    if row_count <= 0:
        raise ValueError(f"Dataset {spec['file']} is empty (0 rows)")

    missing = [col for col in spec["required_columns"] if col not in columns]
    if missing:
        raise ValueError(f"Dataset {spec['file']} missing required columns: {missing}")

    return {
        "source": spec["source"],
        "file": spec["file"],
        "record_count": int(row_count),
        "columns": columns,
        "file_size_bytes": path.stat().st_size,
        "refreshed_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
    }


def main() -> int:
    nrel_key = os.environ.get("NREL_API_KEY", "").strip()
    refreshed_nrel = False
    if nrel_key and nrel_key != "YOUR_NREL_API_KEY_HERE":
        try:
            refreshed_nrel = refresh_chargers_from_nrel(nrel_key)
        except (
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            requests.RequestException,
        ) as exc:
            print(f"Warning: NREL refresh skipped due to error: {exc}", file=sys.stderr)

    for spec in DATASET_SPECS:
        validate_parquet(spec)

    from scripts.refresh_datasets import build_manifest

    manifest_path = REPO_ROOT / "data_manifest.json"
    existing_manifest = None
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("datasets"), dict):
                existing_manifest = loaded
        except (OSError, json.JSONDecodeError):
            existing_manifest = None

    refreshed_datasets = {"chargers"} if refreshed_nrel else set()
    manifest = build_manifest(
        output_dir=REPO_ROOT,
        refreshed_datasets=refreshed_datasets,
        existing_manifest=existing_manifest,
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {len(DATASET_SPECS)} Parquet datasets and wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
