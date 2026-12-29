"""Empirical data loaders, spatial joins, and dataset provenance helpers for EV Grid Simulator."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Generic, TypeVar

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from grid_domain import (
    compute_grid_stress,
    format_stress_index,
    round_distance_columns,
)

logger = logging.getLogger(__name__)

NREL_NEAREST_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1/nearest.json"
NREL_ALL_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1.json"
NLR_STATIONS_URL = NREL_ALL_URL
TRANSMISSION_SOURCE_NAME = "PostGIS Transmission Lines"
FEET_PER_MILE = 5280.0
_INDEX_CONFLICT_COLS = ("index", "index_left", "index_right", "level_0")


class DataStatus(StrEnum):
    LIVE = "LIVE"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"


T = TypeVar("T")


@dataclass(frozen=True)
class DataEnvelope(Generic[T]):
    status: DataStatus
    data: T
    message: str
    source: str = ""
    mode: str = ""
    label: str = ""
    source_name: str = ""
    refreshed_at: str | None = None
    row_count: int = 0
    warning: str | None = None

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "source": self.source,
            "mode": self.mode,
            "label": self.label,
            "source_name": self.source_name,
            "refreshed_at": self.refreshed_at,
            "row_count": int(self.row_count),
            "count": int(self.row_count),
            "is_fallback": self.status != DataStatus.LIVE,
            "detail": self.message,
            "message": self.message,
            "warning": self.warning,
        }


FEET_PER_MILE = 5280.0
_INDEX_CONFLICT_COLS = ("index", "index_left", "index_right", "level_0")


def load_manifest(manifest_path: str | Path = "data_manifest.json") -> dict[str, Any]:
    """Load data_manifest.json if present; return graceful unavailable structure if absent."""
    path = Path(manifest_path)
    if not path.exists():
        return {
            "available": False,
            "generated_at": None,
            "footprint": None,
            "datasets": {},
            "warning": f"{path.name} not found; displaying runtime loader provenance only.",
        }
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Manifest root must be a JSON object.")
        return {
            "available": True,
            "generated_at": raw.get("generated_at"),
            "footprint": raw.get("footprint"),
            "datasets": raw.get("datasets", {}),
            "warning": None,
        }
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return {
            "available": False,
            "generated_at": None,
            "footprint": None,
            "datasets": {},
            "warning": f"Unable to parse {path.name}: {exc}",
        }


def _format_manifest_date(iso_ts: str | None) -> str:
    if not iso_ts:
        return "unknown date"
    return str(iso_ts)[:10]


def load_hud_muds(
    path: str | Path = "dlc_hud_muds.parquet",
    manifest: dict[str, Any] | None = None,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Load dlc_hud_muds.parquet with pandas, drop missing LAT/LON, and build EPSG:4326 GeoDataFrame."""
    meta = (manifest or {}).get("datasets", {}).get("hud_muds", {})
    source_name = meta.get("source_name", "HUD Multifamily Assisted Properties")
    refreshed_at = meta.get("refreshed_at")
    file_path = Path(path)

    if not file_path.exists():
        msg = "HUD Multi-Unit Dwelling dataset is unavailable; multifamily proximity metrics will display as Unavailable."
        return gpd.GeoDataFrame(), DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name=source_name,
            refreshed_at=refreshed_at,
            row_count=0,
            warning=msg,
        ).to_status_dict()

    try:
        mud_df = pd.read_parquet(file_path)
    except (OSError, ValueError, RuntimeError):
        logger.warning("Failed to read HUD MUD dataset %s", file_path, exc_info=True)
        msg = "HUD Multi-Unit Dwelling dataset could not be read; multifamily proximity metrics are Unavailable."
        return gpd.GeoDataFrame(), DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name=source_name,
            refreshed_at=refreshed_at,
            row_count=0,
            warning=msg,
        ).to_status_dict()

    if "LAT" not in mud_df.columns or "LON" not in mud_df.columns:
        msg = "HUD Multi-Unit Dwelling dataset is missing LAT/LON columns; multifamily proximity metrics are Unavailable."
        return gpd.GeoDataFrame(), DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name=source_name,
            refreshed_at=refreshed_at,
            row_count=0,
            warning=msg,
        ).to_status_dict()

    mud_df = mud_df.copy()
    mud_df["LAT"] = pd.to_numeric(mud_df["LAT"], errors="coerce")
    mud_df["LON"] = pd.to_numeric(mud_df["LON"], errors="coerce")
    mud_df = mud_df.dropna(subset=["LAT", "LON"]).reset_index(drop=True)

    if mud_df.empty:
        msg = "HUD Multi-Unit Dwelling dataset has zero rows with valid LAT/LON coordinates; multifamily proximity metrics are Unavailable."
        return gpd.GeoDataFrame(), DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name=source_name,
            refreshed_at=refreshed_at,
            row_count=0,
            warning=msg,
        ).to_status_dict()

    mud_gdf = gpd.GeoDataFrame(
        mud_df,
        geometry=gpd.points_from_xy(mud_df["LON"], mud_df["LAT"]),
        crs="EPSG:4326",
    )

    return mud_gdf, {
        "status": DataStatus.LIVE.value,
        "source": "bundled",
        "mode": "empirical",
        "label": "HUD Empirical",
        "source_name": source_name,
        "refreshed_at": refreshed_at,
        "row_count": len(mud_gdf),
        "count": len(mud_gdf),
        "is_fallback": False,
        "warning": None,
    }
    return mud_gdf, DataEnvelope(
        status=DataStatus.LIVE,
        data=None,
        message=f"Loaded {len(mud_gdf)} HUD MUD records from {file_path.name}.",
        source="bundled",
        mode="empirical",
        label="HUD Empirical",
        source_name=source_name,
        refreshed_at=refreshed_at,
        row_count=len(mud_gdf),
        warning=None,
    ).to_status_dict()


def load_traffic(
    path: str | Path = "dlc_traffic.parquet",
    manifest: dict[str, Any] | None = None,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Load dlc_traffic.parquet as GeoParquet and validate geometry, CUR_AADT, and TRK_PCT."""
    meta = (manifest or {}).get("datasets", {}).get("traffic", {})
    source_name = meta.get("source_name", "PennDOT Roadway Traffic Volumes")
    refreshed_at = meta.get("refreshed_at")
    file_path = Path(path)

    if not file_path.exists():
        msg = "PennDOT roadway traffic dataset is unavailable; Average Annual Daily Traffic and truck share metrics will display as Unavailable."
        return gpd.GeoDataFrame(), DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name=source_name,
            refreshed_at=refreshed_at,
            row_count=0,
            warning=msg,
        ).to_status_dict()

    try:
        traffic_gdf = gpd.read_parquet(file_path)
    except (OSError, ValueError, RuntimeError):
        logger.warning("Failed to read PennDOT traffic GeoParquet %s", file_path, exc_info=True)
        msg = "PennDOT roadway traffic dataset could not be read; Average Annual Daily Traffic and truck share metrics are Unavailable."
        return gpd.GeoDataFrame(), DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name=source_name,
            refreshed_at=refreshed_at,
            row_count=0,
            warning=msg,
        ).to_status_dict()

    if traffic_gdf.empty or "geometry" not in traffic_gdf.columns:
        msg = "PennDOT roadway traffic dataset has no valid roadway geometries; traffic metrics are Unavailable."
        return gpd.GeoDataFrame(), DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name=source_name,
            refreshed_at=refreshed_at,
            row_count=0,
            warning=msg,
        ).to_status_dict()

    traffic_gdf = traffic_gdf[
        traffic_gdf.geometry.notna() & (~traffic_gdf.geometry.is_empty)
    ].copy()
    if traffic_gdf.empty:
        msg = "PennDOT roadway traffic dataset contains only empty geometries; traffic metrics are Unavailable."
        return gpd.GeoDataFrame(), DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name=source_name,
            refreshed_at=refreshed_at,
            row_count=0,
            warning=msg,
        ).to_status_dict()

    has_aadt = "CUR_AADT" in traffic_gdf.columns or "cur_aadt" in traffic_gdf.columns
    has_trk = "TRK_PCT" in traffic_gdf.columns or "trk_pct" in traffic_gdf.columns
    if not (has_aadt and has_trk):
        msg = "PennDOT roadway traffic dataset is missing required traffic volume columns; traffic metrics are Unavailable."
        return gpd.GeoDataFrame(), DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name=source_name,
            refreshed_at=refreshed_at,
            row_count=0,
            warning=msg,
        ).to_status_dict()

    if traffic_gdf.crs is None:
        traffic_gdf = traffic_gdf.set_crs("EPSG:4326")

    return traffic_gdf, {
        "status": DataStatus.LIVE.value,
        "source": "bundled",
        "mode": "empirical",
        "label": "PennDOT Empirical",
        "source_name": source_name,
        "refreshed_at": refreshed_at,
        "row_count": len(traffic_gdf),
        "count": len(traffic_gdf),
        "is_fallback": False,
        "warning": None,
    }
    return traffic_gdf, DataEnvelope(
        status=DataStatus.LIVE,
        data=None,
        message=f"Loaded {len(traffic_gdf)} PennDOT roadway segments.",
        source="bundled",
        mode="empirical",
        label="PennDOT Empirical",
        source_name=source_name,
        refreshed_at=refreshed_at,
        row_count=len(traffic_gdf),
        warning=None,
    ).to_status_dict()


def _normalize_chargers_gdf(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    normalized = gdf.copy()
    if normalized.crs is None:
        normalized = normalized.set_crs("EPSG:4326")
    elif normalized.crs.to_epsg() != 4326:
        normalized = normalized.to_crs("EPSG:4326")

    if "station_name" in normalized.columns:
        normalized["station_name"] = normalized["station_name"].fillna("DC Fast Charger")
    else:
        normalized["station_name"] = "DC Fast Charger"

    if "ev_network" in normalized.columns:
        normalized["ev_network"] = normalized["ev_network"].fillna("Unknown Network")
    else:
        normalized["ev_network"] = "Unknown Network"

    if "ev_dc_fast_num" in normalized.columns:
        normalized["ev_dc_fast_num"] = (
            pd.to_numeric(normalized["ev_dc_fast_num"], errors="coerce").fillna(1).astype(int)
        )
    else:
        normalized["ev_dc_fast_num"] = 1

    return normalized


def _load_offline_chargers(
    fallback_path: str | Path,
    reason: str,
    manifest: dict[str, Any] | None = None,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    meta = (manifest or {}).get("datasets", {}).get("chargers", {})
    source_name = meta.get("source_name", "NREL AFDC Offline DCFC Snapshot")
    refreshed_at = meta.get("refreshed_at")
    snapshot_date = _format_manifest_date(refreshed_at)
    file_path = Path(fallback_path)

    if not file_path.exists():
        msg = f"{reason} Bundled offline charger snapshot is unavailable; charger distance metrics will display as Unavailable."
        return gpd.GeoDataFrame(
            columns=["station_name", "ev_network", "ev_dc_fast_num", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        ), DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name=source_name,
            refreshed_at=refreshed_at,
            row_count=0,
            warning=msg,
        ).to_status_dict()

    try:
        offline_gdf = gpd.read_parquet(file_path)
        offline_gdf = offline_gdf[
            offline_gdf.geometry.notna() & (~offline_gdf.geometry.is_empty)
        ].copy()
        if offline_gdf.empty:
            raise ValueError(f"{file_path.name} contains zero valid charger points.")
        offline_gdf = _normalize_chargers_gdf(offline_gdf)
        msg = f"{reason} Loaded {len(offline_gdf)} bundled DCFC stations from offline snapshot ({snapshot_date})."
        msg = f"{reason} Loaded {len(offline_gdf)} bundled DCFC stations from {file_path.name} (snapshot {snapshot_date})."
        return offline_gdf, DataEnvelope(
            status=DataStatus.DEGRADED,
            data=None,
            message=msg,
            source="bundled_fallback",
            mode="offline_fallback",
            label=f"Offline Snapshot ({snapshot_date})",
            source_name=source_name,
            refreshed_at=refreshed_at,
            row_count=len(offline_gdf),
            warning=msg,
        ).to_status_dict()
    except (OSError, ValueError, RuntimeError):
        logger.warning("Failed to load bundled offline chargers from %s", file_path, exc_info=True)
        msg = f"{reason} Bundled offline charger snapshot could not be read; charger distance metrics are Unavailable."
        return gpd.GeoDataFrame(
            columns=["station_name", "ev_network", "ev_dc_fast_num", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        ), DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name=source_name,
            refreshed_at=refreshed_at,
            row_count=0,
            warning=msg,
        ).to_status_dict()


def compute_footprint_search_circle(county_boundaries, buffer_miles=5.0):
    """Compute (latitude, longitude, radius_miles) enclosing county_boundaries."""
    if county_boundaries is None or county_boundaries.empty or "geometry" not in county_boundaries:
        return None

    valid_boundaries = county_boundaries[
        county_boundaries.geometry.notna() & ~county_boundaries.geometry.is_empty
    ]
    if valid_boundaries.empty:
        return None

    if valid_boundaries.crs is None:
        valid_boundaries = valid_boundaries.set_crs("EPSG:4326")

    boundaries_4326 = valid_boundaries.to_crs("EPSG:4326")
    union_geom = (
        boundaries_4326.geometry.union_all()
        if hasattr(boundaries_4326.geometry, "union_all")
        else boundaries_4326.geometry.unary_union
    )
    if union_geom is None or union_geom.is_empty:
        return None

    centroid_4326 = union_geom.centroid
    if not (np.isfinite(centroid_4326.x) and np.isfinite(centroid_4326.y)):
        return None

    boundaries_2272 = boundaries_4326.to_crs(epsg=2272)
    centroid_2272 = gpd.GeoSeries([centroid_4326], crs="EPSG:4326").to_crs(epsg=2272).iloc[0]
    minx, miny, maxx, maxy = boundaries_2272.total_bounds
    if not np.all(np.isfinite([minx, miny, maxx, maxy, centroid_2272.x, centroid_2272.y])):
        return None

    max_corner_feet = max(
        np.hypot(centroid_2272.x - x, centroid_2272.y - y)
        for x in (minx, maxx)
        for y in (miny, maxy)
    )
    if not np.isfinite(max_corner_feet) or max_corner_feet <= 0:
        return None

    radius_miles = (max_corner_feet / FEET_PER_MILE) + buffer_miles
    if not np.isfinite(radius_miles) or radius_miles <= 0:
        return None

    return (
        round(float(centroid_4326.y), 6),
        round(float(centroid_4326.x), 6),
        round(float(radius_miles), 2),
    )


def build_nrel_request(api_key, county_boundaries, buffer_miles=5.0):
    """Build NREL endpoint URL and query params for active local DCFC stations."""
    search_circle = compute_footprint_search_circle(county_boundaries, buffer_miles=buffer_miles)
    if search_circle is not None:
        latitude, longitude, radius_miles = search_circle
        return NREL_NEAREST_URL, {
            "api_key": api_key,
            "fuel_type": "ELEC",
            "ev_charging_level": "dc_fast",
            "status": "E",
            "latitude": latitude,
            "longitude": longitude,
            "radius": radius_miles,
            "limit": "all",
        }

    return NREL_ALL_URL, {
        "api_key": api_key,
        "fuel_type": "ELEC",
        "state": "PA",
        "ev_charging_level": "dc_fast",
        "status": "E",
    }


def load_chargers(
    county_boundaries: gpd.GeoDataFrame,
    api_key: str | None,
    fallback_path: str | Path = "chargers.parquet",
    manifest: dict[str, Any] | None = None,
    session: requests.Session | None = None,
    timeout: int = 10,
    nlr_url: str | None = None,
    nlr_params: dict[str, Any] | None = None,
    nlr_headers: dict[str, str] | None = None,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Fetch live DCFC stations from NREL/NLR API, falling back to bundled chargers.parquet on failure or empty result."""
    if not api_key or not str(api_key).strip():
        return _load_offline_chargers(
            fallback_path=fallback_path,
            reason="NREL_API_KEY not configured. Operating on offline fallback mode.",
            manifest=manifest,
        )

    cleaned_api_key = str(api_key).strip()
    http = session or requests.Session()
    if session is None:
        http.trust_env = False

    if nlr_url is None:
        request_url, default_params = build_nrel_request(cleaned_api_key, county_boundaries)
        default_params.pop("api_key", None)
        request_params = nlr_params if nlr_params is not None else default_params
    else:
        request_url = nlr_url
        request_params = nlr_params

    request_headers = nlr_headers if nlr_headers is not None else {"X-Api-Key": cleaned_api_key}
    fallback_reason: str | None = None

    try:
        get_kwargs: dict[str, Any] = {"timeout": timeout}
        if request_params is not None:
            get_kwargs["params"] = request_params
        if request_headers is not None:
            get_kwargs["headers"] = request_headers
        response = http.get(request_url, **get_kwargs)
        if response.status_code != 200:
            fallback_reason = f"NREL/NLR API returned HTTP {response.status_code}."
        else:
            data = response.json()
            stations = data.get("fuel_stations", [])
            if not stations:
                fallback_reason = "NREL/NLR API returned zero PA charging stations."
            else:
                nlr_df = pd.DataFrame(stations)
                if "ev_dc_fast_num" in nlr_df.columns:
                    nlr_df["ev_dc_fast_num"] = pd.to_numeric(
                        nlr_df["ev_dc_fast_num"], errors="coerce"
                    ).fillna(0)
                    dcfc_df = nlr_df[nlr_df["ev_dc_fast_num"] > 0].copy()
                else:
                    dcfc_df = nlr_df.copy()

                if (
                    dcfc_df.empty
                    or "longitude" not in dcfc_df.columns
                    or "latitude" not in dcfc_df.columns
                ):
                    fallback_reason = (
                        "NREL/NLR API returned zero DC fast-charging stations with coordinates."
                    )
                else:
                    dcfc_df["longitude"] = pd.to_numeric(dcfc_df["longitude"], errors="coerce")
                    dcfc_df["latitude"] = pd.to_numeric(dcfc_df["latitude"], errors="coerce")
                    dcfc_df = dcfc_df.dropna(subset=["longitude", "latitude"])
                    if dcfc_df.empty:
                        fallback_reason = (
                            "NREL/NLR API returned zero DCFC stations with valid coordinates."
                        )
                    else:
                        nlr_gdf = gpd.GeoDataFrame(
                            dcfc_df,
                            geometry=gpd.points_from_xy(dcfc_df["longitude"], dcfc_df["latitude"]),
                            crs="EPSG:4326",
                        )
                        local_chargers_gdf = gpd.sjoin(
                            nlr_gdf, county_boundaries, how="inner", predicate="intersects"
                        )
                        if local_chargers_gdf.empty:
                            fallback_reason = (
                                "NREL/NLR API returned zero DCFC stations inside the DLC footprint."
                            )
                        else:
                            local_chargers_gdf = _normalize_chargers_gdf(local_chargers_gdf)
                            return local_chargers_gdf, {
                                "status": DataStatus.LIVE.value,
                                "source": "live",
                                "mode": "live",
                                "label": "Live NREL API",
                                "source_name": "NREL/NLR Alternative Fuel Stations API (Live)",
                                "refreshed_at": None,
                                "row_count": len(local_chargers_gdf),
                                "count": len(local_chargers_gdf),
                                "is_fallback": False,
                                "warning": None,
                            }
                            return local_chargers_gdf, DataEnvelope(
                                status=DataStatus.LIVE,
                                data=None,
                                message="Live NREL/NLR DCFC station feed.",
                                source="live",
                                mode="live",
                                label="Live NREL API",
                                source_name="NREL/NLR Alternative Fuel Stations API (Live)",
                                refreshed_at=None,
                                row_count=len(local_chargers_gdf),
                                warning=None,
                            ).to_status_dict()
    except (requests.exceptions.RequestException, ValueError, KeyError) as exc:
        fallback_reason = f"External NREL/NLR API unreachable ({type(exc).__name__})."

    return _load_offline_chargers(
        fallback_path=fallback_path,
        reason=fallback_reason or "NREL/NLR API unavailable.",
        manifest=manifest,
    )


def join_nearest_miles(
    base_2272: gpd.GeoDataFrame,
    target_gdf: gpd.GeoDataFrame,
    distance_col: str,
    extra_cols: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Join each geometry in base_2272 to its nearest feature in target_gdf (EPSG:2272) with distance in miles."""
    selected_cols = list(
        dict.fromkeys(
            col
            for col in (extra_cols or ())
            if col not in ("geometry", distance_col) and col in target_gdf.columns
        )
    )
    output_cols = [distance_col, *selected_cols]

    if base_2272.empty:
        return pd.DataFrame(columns=output_cols)

    if target_gdf.empty:
        return pd.DataFrame(dict.fromkeys(output_cols, np.nan), index=range(len(base_2272)))

    base_geom = base_2272[["geometry"]].reset_index(drop=True)
    target_m = target_gdf.to_crs(epsg=2272).reset_index(drop=True)
    target_m = target_m.drop(
        columns=[col for col in _INDEX_CONFLICT_COLS if col in target_m.columns]
    )
    target_subset = target_m[["geometry", *selected_cols]]

    joined = gpd.sjoin_nearest(
        base_geom,
        target_subset,
        how="left",
        distance_col="_sjoin_dist_feet",
    )
    joined = joined[~joined.index.duplicated(keep="first")].reset_index(drop=True)
    joined[distance_col] = joined["_sjoin_dist_feet"] / FEET_PER_MILE

    return pd.DataFrame(joined[output_cols])


def compute_site_metrics(
    gas_stations_gdf: gpd.GeoDataFrame,
    local_chargers_gdf: gpd.GeoDataFrame,
    transmission_gdf: gpd.GeoDataFrame,
    traffic_gdf: gpd.GeoDataFrame,
    mud_gdf: gpd.GeoDataFrame,
    tracts_gdf: gpd.GeoDataFrame | None = None,
    tract_meta: dict | None = None,
    tract_warnings_out: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run EPSG:2272 nearest-neighbor spatial joins and compute empirical site metrics."""
    gas_final = gas_stations_gdf.reset_index(drop=True).copy()
    if gas_final.crs is None:
        gas_final = gas_final.set_crs("EPSG:4326")
    elif gas_final.crs.to_epsg() != 4326:
        gas_final = gas_final.to_crs("EPSG:4326")

    gas_final = gas_final.drop(
        columns=[col for col in _INDEX_CONFLICT_COLS if col in gas_final.columns]
    )
    if gas_final.crs is not None and gas_final.crs.to_epsg() != 4326:
        gas_final = gas_final.to_crs(epsg=4326)
    gas_2272 = gas_final.to_crs(epsg=2272).reset_index(drop=True)
    gas_2272 = gas_2272.drop(
        columns=[col for col in _INDEX_CONFLICT_COLS if col in gas_2272.columns]
    )

    # 1. Nearest DCFC Charger Join (EPSG:2272)
    if not local_chargers_gdf.empty and not gas_2272.empty:
        chargers_copy = local_chargers_gdf.copy()
        chargers_copy["target_lon"] = chargers_copy.geometry.x
        chargers_copy["target_lat"] = chargers_copy.geometry.y

        charger_join = join_nearest_miles(
            gas_2272,
            chargers_copy,
            distance_col="dist_miles",
            extra_cols=["station_name", "target_lon", "target_lat", "ev_dc_fast_num", "ev_network"],
        )
        gas_final["dist_miles"] = charger_join["dist_miles"].round(2)
        gas_final["target_lon"] = charger_join["target_lon"]
        gas_final["target_lat"] = charger_join["target_lat"]
        gas_final["ev_dc_fast_num"] = charger_join["ev_dc_fast_num"]
        gas_final["ev_network"] = charger_join["ev_network"]
        gas_final["station_name"] = charger_join["station_name"]
    else:
        gas_final["dist_miles"] = np.nan
        gas_final["target_lon"] = np.nan
        gas_final["target_lat"] = np.nan
        gas_final["ev_network"] = "Unavailable"
        gas_final["station_name"] = "Unavailable"

    # 2. Transmission Distance Join (EPSG:2272)
    if not transmission_gdf.empty and not gas_2272.empty:
        trans_join = join_nearest_miles(
            gas_2272,
            transmission_gdf,
            distance_col="trans_dist_miles",
        )
        gas_final["trans_dist_miles"] = trans_join["trans_dist_miles"].round(2)
    else:
        gas_final["trans_dist_miles"] = np.nan

    # 3. PennDOT Traffic Spatial Join (EPSG:2272, Case-Insensitive Resolution)
    if not traffic_gdf.empty and not gas_2272.empty:
        aadt_col = (
            "CUR_AADT"
            if "CUR_AADT" in traffic_gdf.columns
            else ("cur_aadt" if "cur_aadt" in traffic_gdf.columns else None)
        )
        trk_col = (
            "TRK_PCT"
            if "TRK_PCT" in traffic_gdf.columns
            else ("trk_pct" if "trk_pct" in traffic_gdf.columns else None)
        )
        traffic_extra_cols = [col for col in (aadt_col, trk_col) if col is not None]
        traffic_nearest = join_nearest_miles(
            gas_2272,
            traffic_gdf,
            distance_col="traffic_dist_miles",
            extra_cols=traffic_extra_cols,
        )

        gas_final["aadt_index"] = (
            pd.to_numeric(traffic_nearest[aadt_col], errors="coerce").astype(float)
            if aadt_col
            else np.nan
        )
        gas_final["trk_pct"] = (
            pd.to_numeric(traffic_nearest[trk_col], errors="coerce").astype(float)
            if trk_col
            else np.nan
        )
    else:
        gas_final["aadt_index"] = np.nan
        gas_final["trk_pct"] = np.nan

    # 4. HUD MUD Spatial Join (EPSG:2272, Case-Insensitive Resolution)
    if not mud_gdf.empty and not gas_2272.empty:
        name_col = (
            "PROPERTY_NAME_TEXT"
            if "PROPERTY_NAME_TEXT" in mud_gdf.columns
            else ("property_name_text" if "property_name_text" in mud_gdf.columns else None)
        )
        unit_col = (
            "TOTAL_UNIT_COUNT"
            if "TOTAL_UNIT_COUNT" in mud_gdf.columns
            else ("total_unit_count" if "total_unit_count" in mud_gdf.columns else None)
        )
        mud_extra_cols = [col for col in (name_col, unit_col) if col is not None]
        mud_nearest = join_nearest_miles(
            gas_2272,
            mud_gdf,
            distance_col="mud_dist_miles",
            extra_cols=mud_extra_cols,
        )

        gas_final["nearest_mud_name"] = (
            mud_nearest[name_col].fillna("Unavailable") if name_col else "Unavailable"
        )
        gas_final["nearest_mud_units"] = (
            pd.to_numeric(mud_nearest[unit_col], errors="coerce").astype(float)
            if unit_col
            else np.nan
        )
        gas_final["mud_dist_miles"] = mud_nearest["mud_dist_miles"].round(2)
    else:
        gas_final["nearest_mud_name"] = "Unavailable"
        gas_final["nearest_mud_units"] = np.nan
        gas_final["mud_dist_miles"] = np.nan

    # --- VERIFIED CENSUS-TRACT SPATIAL JOIN (CEJST v1.0 & IRS SECTION 30C) ---
    from tract_eligibility import DEFAULT_VINTAGE, assign_tract_eligibility, load_tract_dataset

    if tracts_gdf is None or tract_meta is None:
        tracts_gdf, tract_meta, tract_load_warning = load_tract_dataset()
        if (
            tract_load_warning
            and tract_warnings_out is not None
            and tract_load_warning not in tract_warnings_out
        ):
            tract_warnings_out.append(tract_load_warning)
    gas_final, join_warnings = assign_tract_eligibility(gas_final, tracts_gdf, tract_meta)
    if tract_warnings_out is not None:
        tract_warnings_out.extend(w for w in join_warnings if w not in tract_warnings_out)

    # --- EMPIRICAL METRICS ---
    gas_final["source_lon"] = gas_final.geometry.x
    gas_final["source_lat"] = gas_final.geometry.y

    gas_final["real_grid_stress"] = (
        (50.0 + (gas_final["trans_dist_miles"] * 16.5)).clip(20.0, 100.0).round(1)
    )
    gas_final = round_distance_columns(
        gas_final,
        columns=("dist_miles", "trans_dist_miles", "mud_dist_miles"),
    )
    gas_final["real_grid_stress"] = gas_final["trans_dist_miles"].apply(
        lambda d: compute_grid_stress(d) if pd.notna(d) else np.nan
    )
    gas_final["stress_display"] = gas_final["real_grid_stress"].apply(format_stress_index)

    gas_final["feeder_headroom_pct"] = np.clip(
        100.0 - (gas_final["trans_dist_miles"] * 35.0), 10.0, 95.0
    ).round(1)
    gas_final["site_title"] = gas_final.get(
        "name", pd.Series(["Gas Station"] * len(gas_final))
    ).fillna("Candidate Conversion Site")

    dataset_vintage_label = (tract_meta or {}).get("dataset_vintage", DEFAULT_VINTAGE)

    if not local_chargers_gdf.empty:
        chargers_final = local_chargers_gdf.to_crs(epsg=4326)
        chargers_final["lon"] = chargers_final.geometry.x
        chargers_final["lat"] = chargers_final.geometry.y
        chargers_final["site_title"] = chargers_final["station_name"]
        chargers_final["ev_network"] = chargers_final["ev_network"]
        chargers_final["tract_geoid"] = "N/A (Active Hub)"
        chargers_final["j40_status"] = "N/A (Active Hub)"
        chargers_final["section_30c_status"] = "N/A (Active Hub)"
        chargers_final["qualification_basis"] = "Existing operational DCFC hub"
        chargers_final["dataset_vintage"] = dataset_vintage_label
        chargers_final_df = pd.DataFrame(chargers_final.drop(columns=["geometry"]))
    else:
        chargers_final_df = pd.DataFrame()

    return pd.DataFrame(gas_final.drop(columns=["geometry"])), chargers_final_df
