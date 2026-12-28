"""Empirical data loaders, spatial joins, and dataset provenance helpers for EV Grid Simulator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

NLR_STATIONS_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1.json"

DEFAULT_FALLBACK_AADT = 5500
DEFAULT_FALLBACK_TRK_PCT = 6.0
DEFAULT_FALLBACK_CHARGER_DIST_MILES = 5.0
DEFAULT_FALLBACK_TRANS_DIST_MILES = 1.5
DEFAULT_FALLBACK_MUD_DIST_MILES = 2.0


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
            "warning": f"HUD MUD dataset missing ({file_path.name}); using fallback constants.",
        }

    try:
        mud_df = pd.read_parquet(file_path)
    except (OSError, ValueError, RuntimeError) as exc:
        return gpd.GeoDataFrame(), {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": 0,
            "warning": f"Failed to read {file_path.name}: {exc}. Using fallback constants.",
        }

    if "LAT" not in mud_df.columns or "LON" not in mud_df.columns:
        return gpd.GeoDataFrame(), {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": 0,
            "warning": f"{file_path.name} is missing LAT/LON columns; using fallback constants.",
        }

    mud_df = mud_df.copy()
    mud_df["LAT"] = pd.to_numeric(mud_df["LAT"], errors="coerce")
    mud_df["LON"] = pd.to_numeric(mud_df["LON"], errors="coerce")
    mud_df = mud_df.dropna(subset=["LAT", "LON"]).reset_index(drop=True)

    if mud_df.empty:
        return gpd.GeoDataFrame(), {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": 0,
            "warning": f"{file_path.name} has zero rows with valid LAT/LON coordinates; using fallback constants.",
        }

    mud_gdf = gpd.GeoDataFrame(
        mud_df,
        geometry=gpd.points_from_xy(mud_df["LON"], mud_df["LAT"]),
        crs="EPSG:4326",
    )

    return mud_gdf, {
        "mode": "empirical",
        "label": "HUD Empirical",
        "source_name": source_name,
        "refreshed_at": refreshed_at,
        "row_count": len(mud_gdf),
        "warning": None,
    }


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
            "warning": f"PennDOT traffic dataset missing ({file_path.name}); using fallback constants (5,500 AADT / 6.0% truck mix).",
        }

    try:
        traffic_gdf = gpd.read_parquet(file_path)
    except (OSError, ValueError, RuntimeError) as exc:
        return gpd.GeoDataFrame(), {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": 0,
            "warning": f"Failed to read GeoParquet {file_path.name}: {exc}. Using fallback constants (5,500 AADT / 6.0% truck mix).",
        }

    if traffic_gdf.empty or "geometry" not in traffic_gdf.columns:
        return gpd.GeoDataFrame(), {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": 0,
            "warning": f"{file_path.name} has no valid roadway geometries; using fallback constants.",
        }

    traffic_gdf = traffic_gdf[
        traffic_gdf.geometry.notna() & (~traffic_gdf.geometry.is_empty)
    ].copy()
    if traffic_gdf.empty:
        return gpd.GeoDataFrame(), {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": 0,
            "warning": f"{file_path.name} contains only empty geometries; using fallback constants.",
        }

    has_aadt = "CUR_AADT" in traffic_gdf.columns or "cur_aadt" in traffic_gdf.columns
    has_trk = "TRK_PCT" in traffic_gdf.columns or "trk_pct" in traffic_gdf.columns
    if not (has_aadt and has_trk):
        return gpd.GeoDataFrame(), {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": 0,
            "warning": f"{file_path.name} is missing CUR_AADT or TRK_PCT columns; using fallback constants.",
        }

    if traffic_gdf.crs is None:
        traffic_gdf = traffic_gdf.set_crs("EPSG:4326")

    return traffic_gdf, {
        "mode": "empirical",
        "label": "PennDOT Empirical",
        "source_name": source_name,
        "refreshed_at": refreshed_at,
        "row_count": len(traffic_gdf),
        "warning": None,
    }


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
        return gpd.GeoDataFrame(
            columns=["station_name", "ev_network", "ev_dc_fast_num", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        ), {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": 0,
            "warning": f"{reason} Bundled {file_path.name} not found; using constant 5.0-mile fallback.",
        }

    try:
        offline_gdf = gpd.read_parquet(file_path)
        offline_gdf = offline_gdf[
            offline_gdf.geometry.notna() & (~offline_gdf.geometry.is_empty)
        ].copy()
        if offline_gdf.empty:
            raise ValueError(f"{file_path.name} contains zero valid charger points.")
        offline_gdf = _normalize_chargers_gdf(offline_gdf)
        return offline_gdf, {
            "mode": "offline_fallback",
            "label": f"Offline Snapshot ({snapshot_date})",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": len(offline_gdf),
            "warning": f"{reason} Loaded {len(offline_gdf)} bundled DCFC stations from {file_path.name} (snapshot {snapshot_date}).",
        }
    except (OSError, ValueError, RuntimeError) as exc:
        return gpd.GeoDataFrame(
            columns=["station_name", "ev_network", "ev_dc_fast_num", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        ), {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": source_name,
            "refreshed_at": refreshed_at,
            "row_count": 0,
            "warning": f"{reason} Failed to load bundled {file_path.name}: {exc}. Using constant 5.0-mile fallback.",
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
                                "mode": "live",
                                "label": "Live NREL API",
                                "source_name": "NREL/NLR Alternative Fuel Stations API (Live)",
                                "refreshed_at": None,
                                "row_count": len(local_chargers_gdf),
                                "warning": None,
                            }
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
        columns=[
            col for col in ["index", "index_left", "index_right", "level_0"] if col in gas_m.columns
        ]
    )

    # 1. Nearest DCFC Charger Join (EPSG:2272)
    if not local_chargers_gdf.empty and not gas_m.empty:
        chargers_copy = local_chargers_gdf.copy()
        chargers_copy["target_lon"] = chargers_copy.geometry.x
        chargers_copy["target_lat"] = chargers_copy.geometry.y

        chargers_m = chargers_copy.to_crs(epsg=2272).reset_index(drop=True)
        chargers_m = chargers_m.drop(
            columns=[
                col
                for col in ["index", "index_left", "index_right", "level_0"]
                if col in chargers_m.columns
            ]
        )

        nearest_join = gpd.sjoin_nearest(
            gas_m,
            chargers_m[
                [
                    "geometry",
                    "station_name",
                    "target_lon",
                    "target_lat",
                    "ev_dc_fast_num",
                    "ev_network",
                ]
            ],
            how="left",
            distance_col="dist_feet",
        )
        nearest_join = nearest_join[~nearest_join.index.duplicated(keep="first")].reset_index(
            drop=True
        )
        nearest_join["dist_miles"] = (nearest_join["dist_feet"] / 5280.0).round(2)
        gas_final = nearest_join.to_crs(epsg=4326)
    else:
        gas_final = gas_stations_gdf.reset_index(drop=True).copy()
        gas_final["dist_miles"] = DEFAULT_FALLBACK_CHARGER_DIST_MILES
        gas_final["target_lon"] = gas_final.geometry.x
        gas_final["target_lat"] = gas_final.geometry.y
        gas_final["ev_network"] = "None"
        gas_final["station_name"] = "None"

    # 2. Transmission Distance Join (EPSG:2272)
    if not transmission_gdf.empty and not gas_final.empty:
        gas_final_m = gas_final.to_crs(epsg=2272).reset_index(drop=True)
        gas_final_m = gas_final_m.drop(
            columns=[
                col
                for col in ["index", "index_left", "index_right", "level_0"]
                if col in gas_final_m.columns
            ]
        )

        trans_m = transmission_gdf.to_crs(epsg=2272).reset_index(drop=True)
        trans_m = trans_m.drop(
            columns=[
                col
                for col in ["index", "index_left", "index_right", "level_0"]
                if col in trans_m.columns
            ]
        )

        trans_nearest = gpd.sjoin_nearest(
            gas_final_m, trans_m, how="left", distance_col="trans_dist_feet"
        )
        trans_nearest = trans_nearest[~trans_nearest.index.duplicated(keep="first")].reset_index(
            drop=True
        )
        gas_final["trans_dist_miles"] = (
            (trans_nearest["trans_dist_feet"] / 5280.0).fillna(2.0).round(2)
        )
    else:
        gas_final["trans_dist_miles"] = DEFAULT_FALLBACK_TRANS_DIST_MILES

    # 3. PennDOT Traffic Spatial Join (EPSG:2272, Case-Insensitive Resolution)
    if not traffic_gdf.empty and not gas_final.empty:
        gas_final_m = gas_final.to_crs(epsg=2272).reset_index(drop=True)
        drop_cols = [
            col
            for col in [
                "index",
                "index_left",
                "index_right",
                "level_0",
                "CUR_AADT",
                "cur_aadt",
                "TRK_PCT",
                "trk_pct",
            ]
            if col in gas_final_m.columns
        ]
        gas_final_m = gas_final_m.drop(columns=drop_cols)

        traffic_m = traffic_gdf.to_crs(epsg=2272).reset_index(drop=True)
        traffic_m = traffic_m.drop(
            columns=[
                col
                for col in ["index", "index_left", "index_right", "level_0"]
                if col in traffic_m.columns
            ]
        )

        traffic_nearest = gpd.sjoin_nearest(
            gas_final_m, traffic_m, how="left", distance_col="traffic_dist_feet"
        )
        traffic_nearest = traffic_nearest[
            ~traffic_nearest.index.duplicated(keep="first")
        ].reset_index(drop=True)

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
            pd.to_numeric(traffic_nearest[aadt_col], errors="coerce")
            .fillna(DEFAULT_FALLBACK_AADT)
            .astype(int)
            if aadt_col
            else DEFAULT_FALLBACK_AADT
        )
        gas_final["trk_pct"] = (
            pd.to_numeric(traffic_nearest[trk_col], errors="coerce")
            .fillna(DEFAULT_FALLBACK_TRK_PCT)
            .astype(float)
            if trk_col
            else DEFAULT_FALLBACK_TRK_PCT
        )
    else:
        gas_final["aadt_index"] = DEFAULT_FALLBACK_AADT
        gas_final["trk_pct"] = DEFAULT_FALLBACK_TRK_PCT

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
            columns=[
                col
                for col in ["index", "index_left", "index_right", "level_0"]
                if col in mud_m.columns
            ]
        )

        mud_nearest = gpd.sjoin_nearest(
            gas_final_m, mud_m, how="left", distance_col="mud_dist_feet"
        )
        mud_nearest = mud_nearest[~mud_nearest.index.duplicated(keep="first")].reset_index(
            drop=True
        )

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

        gas_final["nearest_mud_name"] = mud_nearest[name_col].fillna("None") if name_col else "None"
        gas_final["nearest_mud_units"] = (
            pd.to_numeric(mud_nearest[unit_col], errors="coerce").fillna(0).astype(int)
            if unit_col
            else 0
        )
        gas_final["mud_dist_miles"] = (mud_nearest["mud_dist_feet"] / 5280.0).round(2)
    else:
        gas_final["nearest_mud_name"] = "None"
        gas_final["nearest_mud_units"] = 0
        gas_final["mud_dist_miles"] = DEFAULT_FALLBACK_MUD_DIST_MILES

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
