"""Empirical data loaders, spatial joins, and dataset provenance helpers for EV Grid Simulator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import logging
from pathlib import Path
from typing import Any, Generic, TypeVar

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from grid_domain import compute_grid_stress, format_distance, format_stress_index, round_distance_columns
logger = logging.getLogger(__name__)

NLR_STATIONS_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1.json"


class DataStatus(str, Enum):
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
        return gpd.GeoDataFrame(), {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": 0,
            "warning": "HUD Multi-Unit Dwelling dataset is unavailable; using fallback constants.",
        }
        msg = f"HUD MUD dataset ({file_path.name}) is unavailable; multifamily proximity metrics will display as Unavailable."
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
        msg = f"HUD MUD dataset ({file_path.name}) could not be read; multifamily proximity metrics are Unavailable."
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
        msg = f"HUD MUD dataset ({file_path.name}) is missing LAT/LON columns; multifamily proximity metrics are Unavailable."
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
        msg = f"HUD MUD dataset ({file_path.name}) has zero rows with valid LAT/LON coordinates; multifamily proximity metrics are Unavailable."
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

    return mud_gdf, DataEnvelope(
        status=DataStatus.LIVE,
        data=None,
        message=f"Loaded {len(mud_gdf)} HUD MUD records from {file_path.name}.",
        source="bundled",
        mode="empirical",
        label="HUD Empirical",
        source_name=source_name,
        refreshed_at=refreshed_at,
        row_count=int(len(mud_gdf)),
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
        return gpd.GeoDataFrame(), {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": 0,
            "warning": "PennDOT roadway traffic dataset is unavailable; using fallback constants (5,500 vehicles/day Average Annual Daily Traffic / 6.0% truck share).",
        }
        msg = f"PennDOT traffic dataset ({file_path.name}) is unavailable; AADT and truck mix metrics will display as Unavailable."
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
        msg = f"PennDOT traffic dataset ({file_path.name}) could not be read; AADT and truck mix metrics are Unavailable."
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
        msg = f"PennDOT traffic dataset ({file_path.name}) has no valid roadway geometries; traffic metrics are Unavailable."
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

    traffic_gdf = traffic_gdf[traffic_gdf.geometry.notna() & (~traffic_gdf.geometry.is_empty)].copy()
    if traffic_gdf.empty:
        msg = f"PennDOT traffic dataset ({file_path.name}) contains only empty geometries; traffic metrics are Unavailable."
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
        return gpd.GeoDataFrame(), {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": 0,
            "warning": "PennDOT roadway traffic dataset is missing required traffic volume or truck share fields; using fallback constants.",
        }
        msg = f"PennDOT traffic dataset ({file_path.name}) is missing CUR_AADT or TRK_PCT columns; traffic metrics are Unavailable."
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

    return traffic_gdf, DataEnvelope(
        status=DataStatus.LIVE,
        data=None,
        message=f"Loaded {len(traffic_gdf)} PennDOT roadway segments from {file_path.name}.",
        source="bundled",
        mode="empirical",
        label="PennDOT Empirical",
        source_name=source_name,
        refreshed_at=refreshed_at,
        row_count=int(len(traffic_gdf)),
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
        msg = f"{reason} Bundled {file_path.name} is unavailable; charger distance metrics will display as Unavailable."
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
        offline_gdf = offline_gdf[offline_gdf.geometry.notna() & (~offline_gdf.geometry.is_empty)].copy()
        if offline_gdf.empty:
            raise ValueError(f"{file_path.name} contains zero valid charger points.")
        offline_gdf = _normalize_chargers_gdf(offline_gdf)
        return offline_gdf, {
            "mode": "offline_fallback",
            "label": f"Offline Snapshot ({snapshot_date})",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": int(len(offline_gdf)),
            "warning": f"{reason} Loaded {len(offline_gdf)} bundled fast-charging stations from offline snapshot ({snapshot_date}).",
        }
    except (OSError, ValueError, RuntimeError) as exc:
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
            row_count=int(len(offline_gdf)),
            warning=msg,
        ).to_status_dict()
    except (OSError, ValueError, RuntimeError):
        logger.warning("Failed to load bundled offline chargers from %s", file_path, exc_info=True)
        msg = f"{reason} Bundled {file_path.name} could not be read; charger distance metrics are Unavailable."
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

    http = session or requests.Session()
    if session is None:
        http.trust_env = False

    request_url = nlr_url or f"{NLR_STATIONS_URL}?api_key={api_key}&fuel_type=ELEC&state=PA"
    fallback_reason: str | None = None

    try:
        get_kwargs: dict[str, Any] = {"timeout": timeout}
        if nlr_params is not None:
            get_kwargs["params"] = nlr_params
        if nlr_headers is not None:
            get_kwargs["headers"] = nlr_headers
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
                    nlr_df["ev_dc_fast_num"] = pd.to_numeric(nlr_df["ev_dc_fast_num"], errors="coerce").fillna(0)
                    dcfc_df = nlr_df[nlr_df["ev_dc_fast_num"] > 0].copy()
                else:
                    dcfc_df = nlr_df.copy()

                if dcfc_df.empty or "longitude" not in dcfc_df.columns or "latitude" not in dcfc_df.columns:
                    fallback_reason = "NREL/NLR API returned zero DC fast-charging stations with coordinates."
                else:
                    dcfc_df["longitude"] = pd.to_numeric(dcfc_df["longitude"], errors="coerce")
                    dcfc_df["latitude"] = pd.to_numeric(dcfc_df["latitude"], errors="coerce")
                    dcfc_df = dcfc_df.dropna(subset=["longitude", "latitude"])
                    if dcfc_df.empty:
                        fallback_reason = "NREL/NLR API returned zero DCFC stations with valid coordinates."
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
                            fallback_reason = "NREL/NLR API returned zero DCFC stations inside the DLC footprint."
                        else:
                            local_chargers_gdf = _normalize_chargers_gdf(local_chargers_gdf)
                            return local_chargers_gdf, DataEnvelope(
                                status=DataStatus.LIVE,
                                data=None,
                                message="Live NREL/NLR DCFC station feed.",
                                source="live",
                                mode="live",
                                label="Live NREL API",
                                source_name="NREL/NLR Alternative Fuel Stations API (Live)",
                                refreshed_at=None,
                                row_count=int(len(local_chargers_gdf)),
                                warning=None,
                            ).to_status_dict()
    except (requests.exceptions.RequestException, ValueError, KeyError) as exc:
        fallback_reason = f"External NREL/NLR API unreachable ({type(exc).__name__})."

    return _load_offline_chargers(
        fallback_path=fallback_path,
        reason=fallback_reason or "NREL/NLR API unavailable.",
        manifest=manifest,
    )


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
    gas_m = gas_stations_gdf.to_crs(epsg=2272).reset_index(drop=True)
    gas_m = gas_m.drop(
        columns=[col for col in ["index", "index_left", "index_right", "level_0"] if col in gas_m.columns]
    )

    # 1. Nearest DCFC Charger Join (EPSG:2272)
    if not local_chargers_gdf.empty and not gas_m.empty:
        chargers_copy = local_chargers_gdf.copy()
        chargers_copy["target_lon"] = chargers_copy.geometry.x
        chargers_copy["target_lat"] = chargers_copy.geometry.y

        chargers_m = chargers_copy.to_crs(epsg=2272).reset_index(drop=True)
        chargers_m = chargers_m.drop(
            columns=[col for col in ["index", "index_left", "index_right", "level_0"] if col in chargers_m.columns]
        )

        nearest_join = gpd.sjoin_nearest(
            gas_m,
            chargers_m[["geometry", "station_name", "target_lon", "target_lat", "ev_dc_fast_num", "ev_network"]],
            how="left",
            distance_col="dist_feet",
        )
        nearest_join = nearest_join[~nearest_join.index.duplicated(keep="first")].reset_index(drop=True)
        nearest_join["dist_miles"] = (nearest_join["dist_feet"] / 5280.0).round(2)
        gas_final = nearest_join.to_crs(epsg=4326)
    else:
        gas_final = gas_stations_gdf.reset_index(drop=True).copy()
        gas_final["dist_miles"] = np.nan
        gas_final["target_lon"] = np.nan
        gas_final["target_lat"] = np.nan
        gas_final["ev_network"] = "Unavailable"
        gas_final["station_name"] = "Unavailable"

    # 2. Transmission Distance Join (EPSG:2272)
    if not transmission_gdf.empty and not gas_final.empty:
        gas_final_m = gas_final.to_crs(epsg=2272).reset_index(drop=True)
        gas_final_m = gas_final_m.drop(
            columns=[col for col in ["index", "index_left", "index_right", "level_0"] if col in gas_final_m.columns]
        )

        trans_m = transmission_gdf.to_crs(epsg=2272).reset_index(drop=True)
        trans_m = trans_m.drop(
            columns=[col for col in ["index", "index_left", "index_right", "level_0"] if col in trans_m.columns]
        )

        trans_nearest = gpd.sjoin_nearest(gas_final_m, trans_m, how="left", distance_col="trans_dist_feet")
        trans_nearest = trans_nearest[~trans_nearest.index.duplicated(keep="first")].reset_index(drop=True)
        gas_final["trans_dist_miles"] = (trans_nearest["trans_dist_feet"] / 5280.0).round(2)
    else:
        gas_final["trans_dist_miles"] = np.nan

    # 3. PennDOT Traffic Spatial Join (EPSG:2272, Case-Insensitive Resolution)
    if not traffic_gdf.empty and not gas_final.empty:
        gas_final_m = gas_final.to_crs(epsg=2272).reset_index(drop=True)
        drop_cols = [
            col
            for col in ["index", "index_left", "index_right", "level_0", "CUR_AADT", "cur_aadt", "TRK_PCT", "trk_pct"]
            if col in gas_final_m.columns
        ]
        gas_final_m = gas_final_m.drop(columns=drop_cols)

        traffic_m = traffic_gdf.to_crs(epsg=2272).reset_index(drop=True)
        traffic_m = traffic_m.drop(
            columns=[col for col in ["index", "index_left", "index_right", "level_0"] if col in traffic_m.columns]
        )

        traffic_nearest = gpd.sjoin_nearest(gas_final_m, traffic_m, how="left", distance_col="traffic_dist_feet")
        traffic_nearest = traffic_nearest[~traffic_nearest.index.duplicated(keep="first")].reset_index(drop=True)

        aadt_col = (
            "CUR_AADT"
            if "CUR_AADT" in traffic_nearest.columns
            else ("cur_aadt" if "cur_aadt" in traffic_nearest.columns else None)
        )
        trk_col = (
            "TRK_PCT"
            if "TRK_PCT" in traffic_nearest.columns
            else ("trk_pct" if "trk_pct" in traffic_nearest.columns else None)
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
    if not mud_gdf.empty and not gas_final.empty:
        gas_final_m = gas_final.to_crs(epsg=2272).reset_index(drop=True)
        drop_cols = [
            col
            for col in [
                "index",
                "index_left",
                "index_right",
                "level_0",
                "PROPERTY_NAME_TEXT",
                "property_name_text",
                "TOTAL_UNIT_COUNT",
                "total_unit_count",
            ]
            if col in gas_final_m.columns
        ]
        gas_final_m = gas_final_m.drop(columns=drop_cols)

        mud_m = mud_gdf.to_crs(epsg=2272).reset_index(drop=True)
        mud_m = mud_m.drop(
            columns=[col for col in ["index", "index_left", "index_right", "level_0"] if col in mud_m.columns]
        )

        mud_nearest = gpd.sjoin_nearest(gas_final_m, mud_m, how="left", distance_col="mud_dist_feet")
        mud_nearest = mud_nearest[~mud_nearest.index.duplicated(keep="first")].reset_index(drop=True)

        name_col = (
            "PROPERTY_NAME_TEXT"
            if "PROPERTY_NAME_TEXT" in mud_nearest.columns
            else ("property_name_text" if "property_name_text" in mud_nearest.columns else None)
        )
        unit_col = (
            "TOTAL_UNIT_COUNT"
            if "TOTAL_UNIT_COUNT" in mud_nearest.columns
            else ("total_unit_count" if "total_unit_count" in mud_nearest.columns else None)
        )

        gas_final["nearest_mud_name"] = mud_nearest[name_col].fillna("Unavailable") if name_col else "Unavailable"
        gas_final["nearest_mud_units"] = (
            pd.to_numeric(mud_nearest[unit_col], errors="coerce").astype(float) if unit_col else np.nan
        )
        gas_final["mud_dist_miles"] = (mud_nearest["mud_dist_feet"] / 5280.0).round(2)
    else:
        gas_final["nearest_mud_name"] = "Unavailable"
        gas_final["nearest_mud_units"] = np.nan
        gas_final["mud_dist_miles"] = np.nan

    # --- VERIFIED CENSUS-TRACT SPATIAL JOIN (CEJST v1.0 & IRS SECTION 30C) ---
    from tract_eligibility import DEFAULT_VINTAGE, assign_tract_eligibility, load_tract_dataset

    if tracts_gdf is None or tract_meta is None:
        tracts_gdf, tract_meta, tract_load_warning = load_tract_dataset()
        if tract_load_warning and tract_warnings_out is not None and tract_load_warning not in tract_warnings_out:
            tract_warnings_out.append(tract_load_warning)
    gas_final, join_warnings = assign_tract_eligibility(gas_final, tracts_gdf, tract_meta)
    if tract_warnings_out is not None:
        tract_warnings_out.extend(w for w in join_warnings if w not in tract_warnings_out)

    # --- EMPIRICAL METRICS ---
    gas_final["source_lon"] = gas_final.geometry.x
    gas_final["source_lat"] = gas_final.geometry.y

    gas_final = round_distance_columns(
        gas_final,
        columns=("dist_miles", "trans_dist_miles", "mud_dist_miles"),
    )
    gas_final["real_grid_stress"] = gas_final["trans_dist_miles"].apply(
        lambda d: compute_grid_stress(d)
    )
    gas_final["stress_display"] = gas_final["real_grid_stress"].apply(format_stress_index)

    gas_final["feeder_headroom_pct"] = np.clip(100.0 - (gas_final["trans_dist_miles"] * 35.0), 10.0, 95.0).round(1)
    gas_final["site_title"] = gas_final.get("name", pd.Series(["Gas Station"] * len(gas_final))).fillna(
        "Candidate Conversion Site"
    )

    dataset_vintage_label = (tract_meta or {}).get("dataset_vintage", DEFAULT_VINTAGE)

    if not local_chargers_gdf.empty:
        chargers_final = local_chargers_gdf.to_crs(epsg=4326)
        chargers_final["lon"] = chargers_final.geometry.x
        chargers_final["lat"] = chargers_final.geometry.y
        chargers_final["site_title"] = chargers_final["station_name"]
        chargers_final["ev_network"] = chargers_final["ev_network"]
        chargers_final["status"] = "Active DC Fast-Charging Hub"
        chargers_final["dist_miles"] = 0.0
        chargers_final["trans_dist_miles"] = 0.0
        chargers_final["dist_miles_str"] = format_distance(0.0)
        chargers_final["trans_dist_miles_str"] = format_distance(0.0)
        chargers_final["stress_display"] = "Active Hub"
        chargers_final["tract_geoid"] = "N/A (Active Hub)"
        chargers_final["j40_status"] = "N/A (Active Hub)"
        chargers_final["section_30c_status"] = "N/A (Active Hub)"
        chargers_final["qualification_basis"] = "Existing operational DC Fast-Charging hub"
        chargers_final["dataset_vintage"] = dataset_vintage_label
        chargers_final_df = pd.DataFrame(chargers_final.drop(columns=["geometry"]))
    else:
        chargers_final_df = pd.DataFrame()

    return pd.DataFrame(gas_final.drop(columns=["geometry"])), chargers_final_df
