"""EV Grid Command & Empirical Analytics Terminal (Duquesne Light Company Footprint)."""

from __future__ import annotations

import json
import logging
import os
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import psycopg2
import pydeck as pdk
import requests
import streamlit as st
from shapely import wkt
from shapely.geometry import shape

from a11y_controls import (
    render_map_navigation_controls,
    render_synced_selectbox,
    sync_selection_from_map,
)
from a11y_helpers import (
    decorative_icon,
    inject_a11y_styles,
    mount_live_region,
    render_accessible_table,
    render_heading,
    render_semantic_list,
    render_viz_summary,
)
from data_loader import DataStatus, compute_site_metrics, load_manifest
from grid_domain import (
    ARCHITECTURES,
    ARC_TARGET_RGBA,
    BASELINE_REGION_LOAD_PCT,
    CONTROL_SHOW_ARCS,
    HUB_CORE_RGBA,
    HUB_HALO_RGBA,
    KPI_AVG_CHARGER_DISTANCE,
    KPI_AVG_STRESS_INDEX,
    KPI_AVG_TRAFFIC_EMPIRICAL,
    KPI_AVG_TRAFFIC_FALLBACK,
    KPI_CRITICAL_STRESS_SITES,
    KPI_EV_DESERT_SITES,
    MODE_STRESS_INDEX,
    POWER_OPTIONS,
    SHARED_METHODOLOGY_SECTIONS,
    STRESS_CRITICAL_THRESHOLD,
    VISUAL_MODES,
    build_map_legend_html,
    build_tooltip_html,
    calculate_capex,
    classify_distance_tier,
    classify_stress_tier,
    format_distance,
    format_stress_index,
    get_voltage_color,
    get_voltage_width,
)
from tract_eligibility import DEFAULT_VINTAGE, load_tract_dataset
from ui_theme import get_pydeck_tooltip_style, inject_accessible_theme

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

CACHE_TTL_SECONDS = 900
NREL_NEAREST_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1/nearest.json"
NREL_ALL_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1.json"

DEFAULT_FALLBACK_AADT = 5500.0
DEFAULT_FALLBACK_TRK_PCT = 6.0
DEFAULT_FALLBACK_MUD_DIST_MILES = 2.0
DEFAULT_FALLBACK_CHARGER_DIST_MILES = 5.0
MIN_UTILIZATION_PCT = 5.0
MAX_UTILIZATION_PCT = 35.0
HOURS_PER_YEAR = 8760.0
DEFAULT_LOCAL_UTILITY_RATE_KWH = 0.15  # Duquesne Light / PJM commercial blended default ($/kWh)
DEFAULT_RETAIL_PRICE_KWH = 0.45
DEFAULT_MONTHLY_OM_PER_PORT = 250.0


def _safe_float(value, default: float) -> float:
    """Convert value to finite float, returning default for None/NaN/unparseable values."""
    if value is None:
        return float(default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not np.isfinite(parsed):
        return float(default)
    return parsed


def estimate_local_utilization(
    aadt_index=DEFAULT_FALLBACK_AADT,
    trk_pct=DEFAULT_FALLBACK_TRK_PCT,
    nearest_mud_units=0,
    mud_dist_miles=DEFAULT_FALLBACK_MUD_DIST_MILES,
    dist_miles=DEFAULT_FALLBACK_CHARGER_DIST_MILES,
) -> float:
    """Deterministic heuristic estimator mapping local PennDOT traffic, HUD Multi-Unit Dwelling density,
    and charger gap signals to a bounded baseline port utilization percentage (5%-35%).
    """
    aadt = max(0.0, _safe_float(aadt_index, DEFAULT_FALLBACK_AADT))
    trk = max(0.0, _safe_float(trk_pct, DEFAULT_FALLBACK_TRK_PCT))
    mud_units = max(0.0, _safe_float(nearest_mud_units, 0.0))
    mud_dist = max(0.0, _safe_float(mud_dist_miles, DEFAULT_FALLBACK_MUD_DIST_MILES))
    charger_gap = max(0.0, _safe_float(dist_miles, DEFAULT_FALLBACK_CHARGER_DIST_MILES))

    base_util = 6.0
    aadt_boost = min(aadt / 25000.0, 1.0) * 11.0
    truck_boost = min(trk / 20.0, 1.0) * 3.0
    mud_proximity = max(0.0, 1.0 - (mud_dist / 3.0))
    mud_boost = min(mud_units / 300.0, 1.0) * mud_proximity * 6.5
    gap_boost = min(charger_gap / 5.0, 1.0) * 6.5

    raw_util = base_util + aadt_boost + truck_boost + mud_boost + gap_boost
    bounded = float(np.clip(raw_util, MIN_UTILIZATION_PCT, MAX_UTILIZATION_PCT))
    return round(bounded, 1)


def calculate_payback_metrics(
    ports: int,
    power_kw: float,
    net_capex: float,
    utilization_pct: float,
    retail_price_kwh: float,
    utility_cost_kwh: float,
    monthly_om_per_port: float,
) -> dict:
    """Calculate annual energy dispensed, revenue, utility + O&M expenses,
    annual net operating income (NOI), simple payback years, and 5-year cumulative ROI.
    """
    ports_val = max(0, int(ports))
    power_val = max(0.0, _safe_float(power_kw, 0.0))
    net_capex_val = max(0.0, _safe_float(net_capex, 0.0))
    util_val = max(0.0, _safe_float(utilization_pct, 0.0))
    retail_val = max(0.0, _safe_float(retail_price_kwh, 0.0))
    utility_val = max(0.0, _safe_float(utility_cost_kwh, 0.0))
    om_val = max(0.0, _safe_float(monthly_om_per_port, 0.0))

    annual_kwh = ports_val * power_val * HOURS_PER_YEAR * (util_val / 100.0)
    annual_revenue = annual_kwh * retail_val
    annual_energy_cost = annual_kwh * utility_val
    annual_om_cost = ports_val * om_val * 12.0
    annual_operating_cost = annual_energy_cost + annual_om_cost
    annual_noi = annual_revenue - annual_operating_cost

    if annual_noi <= 0.0:
        is_viable = False
        simple_payback_years = None
    else:
        is_viable = True
        simple_payback_years = 0.0 if net_capex_val <= 0.0 else (net_capex_val / annual_noi)

    five_year_net_profit = (5.0 * annual_noi) - net_capex_val
    five_year_roi_pct = (
        (five_year_net_profit / net_capex_val) * 100.0 if net_capex_val > 0.0 else None
    )

    return {
        "annual_kwh": annual_kwh,
        "annual_revenue": annual_revenue,
        "annual_energy_cost": annual_energy_cost,
        "annual_om_cost": annual_om_cost,
        "annual_operating_cost": annual_operating_cost,
        "annual_noi": annual_noi,
        "is_viable": is_viable,
        "simple_payback_years": simple_payback_years,
        "five_year_net_profit": five_year_net_profit,
        "five_year_roi_pct": five_year_roi_pct,
    }


def _get_secret(key: str, default: str | None = None) -> str | None:
    """Safely read Streamlit secrets or environment variables without failing when secrets.toml is absent."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


def _is_source_unavailable(status: dict | None) -> bool:
    if not status:
        return True
    if status.get("status") == DataStatus.UNAVAILABLE.value:
        return True
    return status.get("mode") in ("unavailable", "fallback") or status.get("source") == "missing"


def _clear_j40_filter() -> None:
    st.session_state["j40_filter"] = False


def _retry_data_load() -> None:
    load_data.clear()
    st.cache_data.clear()


def _format_provenance_badge(status: dict) -> str:
    mode = status.get("mode", "unavailable")
    label = status.get("label", "Unavailable")
    rows = status.get("row_count", status.get("count", 0))
    refreshed_at = status.get("refreshed_at")
    date_suffix = f" · {str(refreshed_at)[:10]}" if refreshed_at else ""
    if mode in ("live", "empirical"):
        return f"🟢 **{label}** ({rows:,} rows{date_suffix})"
    if mode == "offline_fallback":
        return f"🟡 **{label}** ({rows:,} rows)"
    return f"🔴 **{label}** (data unavailable)"


def _default_dataset_status() -> dict:
    return {
        "manifest": {"available": False, "generated_at": None, "datasets": {}, "warning": None},
        "warnings": [],
        "tract_warnings": [],
        "tract_meta": {},
        "chargers": {
            "status": DataStatus.UNAVAILABLE.value,
            "source": "missing",
            "mode": "unavailable",
            "label": "Unavailable",
            "source_name": "NREL Fast-Charging Network",
            "refreshed_at": None,
            "count": 0,
            "row_count": 0,
            "is_fallback": True,
            "detail": "Not loaded",
            "warning": None,
        },
        "transmission": {
            "status": DataStatus.UNAVAILABLE.value,
            "source": "missing",
            "mode": "unavailable",
            "label": "Unavailable",
            "source_name": "High-Voltage Transmission Line Database",
            "refreshed_at": None,
            "count": 0,
            "row_count": 0,
            "is_fallback": True,
            "detail": "Not loaded",
            "warning": None,
        },
        "traffic": {
            "status": DataStatus.UNAVAILABLE.value,
            "source": "missing",
            "mode": "unavailable",
            "label": "Unavailable",
            "source_name": "PennDOT Roadway Traffic Volumes",
            "refreshed_at": None,
            "count": 0,
            "row_count": 0,
            "is_fallback": True,
            "detail": "Not loaded",
            "warning": None,
        },
        "hud_muds": {
            "status": DataStatus.UNAVAILABLE.value,
            "source": "missing",
            "mode": "unavailable",
            "label": "Unavailable",
            "source_name": "HUD Multi-Unit Dwelling Properties",
            "refreshed_at": None,
            "count": 0,
            "row_count": 0,
            "is_fallback": True,
            "detail": "Not loaded",
            "warning": None,
        },
    }


def _load_bundled_chargers(parquet_path: str = "chargers.parquet") -> gpd.GeoDataFrame:
    """Load bundled offline fast-charger snapshot."""
    try:
        chargers_gdf = gpd.read_parquet(parquet_path)
        if chargers_gdf.crs is None:
            chargers_gdf = chargers_gdf.set_crs("EPSG:4326")
        if chargers_gdf.empty:
            return gpd.GeoDataFrame(
                columns=["station_name", "ev_network", "ev_dc_fast_num", "geometry"],
                geometry="geometry",
                crs="EPSG:4326",
            )
        chargers_gdf = chargers_gdf.copy()
        if "station_name" in chargers_gdf.columns:
            chargers_gdf["station_name"] = chargers_gdf["station_name"].fillna("DC Fast Charger")
        else:
            chargers_gdf["station_name"] = "DC Fast Charger"
        if "ev_network" in chargers_gdf.columns:
            chargers_gdf["ev_network"] = chargers_gdf["ev_network"].fillna("Unknown Network")
        else:
            chargers_gdf["ev_network"] = "Unknown Network"
        if "ev_dc_fast_num" in chargers_gdf.columns:
            chargers_gdf["ev_dc_fast_num"] = (
                pd.to_numeric(chargers_gdf["ev_dc_fast_num"], errors="coerce").fillna(1).astype(int)
            )
        else:
            chargers_gdf["ev_dc_fast_num"] = 1
        return chargers_gdf
    except Exception:
        return gpd.GeoDataFrame(
            columns=["station_name", "ev_network", "ev_dc_fast_num", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )


def _load_hud_muds(
    parquet_path: str = "dlc_hud_muds.parquet",
    csv_path: str = "dlc_hud_muds.csv",
) -> tuple[gpd.GeoDataFrame, str]:
    """Load HUD Multi-Unit Dwelling properties with geographic coordinates."""
    try:
        mud_df = pd.read_parquet(parquet_path)
        if "LAT" in mud_df.columns and "LON" in mud_df.columns:
            mud_df = mud_df.copy()
            mud_df["LAT"] = pd.to_numeric(mud_df["LAT"], errors="coerce")
            mud_df["LON"] = pd.to_numeric(mud_df["LON"], errors="coerce")
            mud_df = mud_df.dropna(subset=["LAT", "LON"])
            if mud_df.empty:
                return gpd.GeoDataFrame(), "No valid coordinates found in HUD Multi-Unit Dwelling dataset"
            mud_gdf = gpd.GeoDataFrame(
                mud_df,
                geometry=gpd.points_from_xy(mud_df["LON"], mud_df["LAT"]),
                crs="EPSG:4326",
            )
            return mud_gdf, f"Loaded {len(mud_gdf)} HUD Multi-Unit Dwelling records"
        mud_gdf = gpd.read_parquet(parquet_path)
        if not mud_gdf.empty and mud_gdf.crs is None:
            mud_gdf = mud_gdf.set_crs("EPSG:4326")
        return mud_gdf, f"Loaded {len(mud_gdf)} HUD Multi-Unit Dwelling records"
    except Exception:
        try:
            mud_df = pd.read_csv(csv_path)
            mud_df = mud_df.copy()
            mud_df["LAT"] = pd.to_numeric(mud_df["LAT"], errors="coerce")
            mud_df["LON"] = pd.to_numeric(mud_df["LON"], errors="coerce")
            mud_df = mud_df.dropna(subset=["LAT", "LON"])
            if mud_df.empty:
                return gpd.GeoDataFrame(), "No valid coordinates found in HUD Multi-Unit Dwelling dataset"
            mud_gdf = gpd.GeoDataFrame(
                mud_df,
                geometry=gpd.points_from_xy(mud_df["LON"], mud_df["LAT"]),
                crs="EPSG:4326",
            )
            return mud_gdf, f"Loaded {len(mud_gdf)} HUD Multi-Unit Dwelling records"
        except Exception as exc:
            return gpd.GeoDataFrame(), f"HUD Multi-Unit Dwelling dataset unavailable ({type(exc).__name__})"


def _load_traffic(
    parquet_path: str = "dlc_traffic.parquet",
    csv_path: str = "dlc_traffic.csv",
) -> tuple[gpd.GeoDataFrame, str]:
    """Load PennDOT roadway traffic geometries when present."""
    try:
        traffic_gdf = gpd.read_parquet(parquet_path)
        if not traffic_gdf.empty and traffic_gdf.crs is None:
            traffic_gdf = traffic_gdf.set_crs("EPSG:4326")
        if not traffic_gdf.empty and traffic_gdf.geometry is not None and not traffic_gdf.geometry.isna().all():
            return traffic_gdf, f"Loaded {len(traffic_gdf)} PennDOT roadway segments"
        return gpd.GeoDataFrame(), "PennDOT roadway traffic geometry unavailable"
    except Exception:
        try:
            traffic_df = pd.read_csv(csv_path)
            if "geometry" in traffic_df.columns:
                traffic_gdf = gpd.GeoDataFrame(
                    traffic_df,
                    geometry=traffic_df["geometry"].apply(wkt.loads),
                    crs="EPSG:4326",
                )
                if not traffic_gdf.empty:
                    return traffic_gdf, f"Loaded {len(traffic_gdf)} PennDOT roadway segments"
        except Exception:
            pass
        return gpd.GeoDataFrame(), "PennDOT roadway traffic geometry unavailable"


def format_traffic_display(selected_site: dict | None, traffic_status: dict) -> tuple[str, str]:
    """Format Average Annual Daily Traffic and commercial truck share for the site dossier."""
    is_fallback = traffic_status.get("is_fallback", True)
    aadt_val = selected_site.get("aadt_index") if selected_site else None
    trk_val = selected_site.get("trk_pct") if selected_site else None

    if is_fallback or aadt_val is None or pd.isna(aadt_val):
        aadt_text = "N/A (Traffic geometry unavailable)"
    else:
        aadt_text = f"{int(aadt_val):,} vehicles/day"

    if is_fallback or trk_val is None or pd.isna(trk_val):
        trk_text = "N/A (Traffic geometry unavailable)"
    else:
        trk_text = f"{float(trk_val):.1f}%"

    return aadt_text, trk_text


def compute_footprint_search_circle(
    county_boundaries: gpd.GeoDataFrame,
    buffer_miles: float = 5.0,
) -> tuple[float, float, float] | None:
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

    radius_miles = (max_corner_feet / 5280.0) + buffer_miles
    if not np.isfinite(radius_miles) or radius_miles <= 0:
        return None

    return (
        round(float(centroid_4326.y), 6),
        round(float(centroid_4326.x), 6),
        round(float(radius_miles), 2),
    )


def build_nrel_request(
    api_key: str,
    county_boundaries: gpd.GeoDataFrame,
    buffer_miles: float = 5.0,
) -> tuple[str, dict]:
    """Build NREL endpoint URL and query params for active local DC fast-charging stations."""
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


@st.cache_data(ttl=900)
def load_data():
    """Load footprint boundaries, candidate sites, chargers, transmission lines, traffic, and census tracts."""
    dataset_status = _default_dataset_status()
    manifest = load_manifest("data_manifest.json")
    dataset_status["manifest"] = manifest
    if manifest.get("warning"):
        dataset_status["warnings"].append(manifest["warning"])

    try:
        county_boundaries = gpd.read_parquet("county_boundaries.parquet")
        if county_boundaries.crs is None:
            county_boundaries = county_boundaries.set_crs("EPSG:4326")
    except Exception:
        logger.error("Failed to load county boundaries dataset", exc_info=True)
        msg = "Unable to load county boundary data. Please try again later."
        dataset_status["error"] = msg
        dataset_status["fatal_error"] = msg
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), dataset_status

    try:
        gas_stations_gdf = gpd.read_parquet("gas_stations.parquet")
        if gas_stations_gdf.crs is None:
            gas_stations_gdf = gas_stations_gdf.set_crs("EPSG:4326")
    except Exception:
        logger.error("Failed to load gas stations dataset", exc_info=True)
        msg = "Unable to load candidate site data. Please try again later."
        dataset_status["error"] = msg
        dataset_status["fatal_error"] = msg
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), dataset_status

    # 1. Fetch NREL Chargers with bundled offline snapshot fallback (pass API key via header only)
    raw_api_key = _get_secret("NREL_API_KEY")
    api_key = str(raw_api_key).strip() if raw_api_key is not None else ""

    local_chargers_gdf = gpd.GeoDataFrame(
        columns=["station_name", "ev_network", "ev_dc_fast_num", "geometry"],
        geometry="geometry",
        crs="EPSG:4326",
    )
    nrel_failure_reason = None

    if not api_key:
        nrel_failure_reason = (
            "NREL_API_KEY is not configured; operating in offline fallback mode."
        )
        dataset_status["warnings"].append(nrel_failure_reason)
    else:
        nlr_url, nlr_params = build_nrel_request(api_key, county_boundaries)
        nlr_params.pop("api_key", None)
        session = requests.Session()
        session.trust_env = False
        try:
            response = session.get(
                nlr_url,
                params=nlr_params,
                headers={"X-Api-Key": api_key},
                timeout=10,
            )
            if response.status_code == 200:
                data = response.json()
                stations = data.get("fuel_stations", [])
                if stations:
                    nlr_df = pd.DataFrame(stations)
                    if "ev_dc_fast_num" in nlr_df.columns:
                        nlr_df["ev_dc_fast_num"] = pd.to_numeric(
                            nlr_df["ev_dc_fast_num"], errors="coerce"
                        ).fillna(0)
                        dcfc_df = nlr_df[nlr_df["ev_dc_fast_num"] > 0].copy()
                    else:
                        dcfc_df = nlr_df.copy()

                    if not dcfc_df.empty and "longitude" in dcfc_df.columns and "latitude" in dcfc_df.columns:
                        dcfc_df["longitude"] = pd.to_numeric(dcfc_df["longitude"], errors="coerce")
                        dcfc_df["latitude"] = pd.to_numeric(dcfc_df["latitude"], errors="coerce")
                        dcfc_df = dcfc_df.dropna(subset=["longitude", "latitude"])
                        if not dcfc_df.empty:
                            nlr_gdf = gpd.GeoDataFrame(
                                dcfc_df,
                                geometry=gpd.points_from_xy(dcfc_df["longitude"], dcfc_df["latitude"]),
                                crs="EPSG:4326",
                            )
                            local_chargers_gdf = gpd.sjoin(
                                nlr_gdf, county_boundaries, how="inner", predicate="intersects"
                            )
                            if not local_chargers_gdf.empty:
                                local_chargers_gdf["station_name"] = local_chargers_gdf[
                                    "station_name"
                                ].fillna("DC Fast Charger")
                                local_chargers_gdf["ev_network"] = local_chargers_gdf.get(
                                    "ev_network",
                                    pd.Series(["Unknown Network"] * len(local_chargers_gdf)),
                                ).fillna("Unknown Network")
                                local_chargers_gdf["ev_dc_fast_num"] = local_chargers_gdf[
                                    "ev_dc_fast_num"
                                ].astype(int)
                                dataset_status["chargers"] = {
                                    "status": DataStatus.LIVE.value,
                                    "source": "live",
                                    "mode": "live",
                                    "label": "Live NREL API",
                                    "source_name": "NREL Alternative Fuel Stations API (Live)",
                                    "refreshed_at": None,
                                    "count": int(len(local_chargers_gdf)),
                                    "row_count": int(len(local_chargers_gdf)),
                                    "is_fallback": False,
                                    "detail": "Live NREL fast-charging station feed",
                                    "warning": None,
                                }
                            else:
                                nrel_failure_reason = "NREL API returned zero local fast-charging stations in footprint"
                        else:
                            nrel_failure_reason = "NREL API returned zero stations with valid coordinates"
                    else:
                        nrel_failure_reason = "NREL API returned zero fast-charging stations"
                else:
                    nrel_failure_reason = "NREL API returned an empty station list"
            else:
                nrel_failure_reason = f"NREL API returned HTTP {response.status_code}"
        except Exception as exc:
            nrel_failure_reason = f"NREL API unreachable ({type(exc).__name__})"
            dataset_status["warnings"].append(nrel_failure_reason)

    if local_chargers_gdf.empty:
        bundled_chargers = _load_bundled_chargers("chargers.parquet")
        chargers_meta = manifest.get("datasets", {}).get("chargers", {})
        refreshed_at = chargers_meta.get("refreshed_at")
        snapshot_date = str(refreshed_at)[:10] if refreshed_at else "bundled"
        if not bundled_chargers.empty:
            local_chargers_gdf = bundled_chargers
            dataset_status["chargers"] = {
                "status": DataStatus.DEGRADED.value,
                "source": "bundled_fallback",
                "mode": "offline_fallback",
                "label": f"Offline Snapshot ({snapshot_date})",
                "source_name": chargers_meta.get("source_name", "NREL Offline Fast-Charging Snapshot"),
                "refreshed_at": refreshed_at,
                "count": int(len(local_chargers_gdf)),
                "row_count": int(len(local_chargers_gdf)),
                "is_fallback": True,
                "detail": nrel_failure_reason or "Using bundled offline charger snapshot",
                "warning": None,
            }
        else:
            warn_msg = f"{nrel_failure_reason or 'NREL API unavailable'}; bundled offline charger snapshot unavailable."
            dataset_status["chargers"] = {
                "status": DataStatus.UNAVAILABLE.value,
                "source": "missing",
                "mode": "unavailable",
                "label": "Unavailable",
                "source_name": chargers_meta.get("source_name", "NREL Offline Fast-Charging Snapshot"),
                "refreshed_at": refreshed_at,
                "count": 0,
                "row_count": 0,
                "is_fallback": True,
                "detail": warn_msg,
                "warning": warn_msg,
            }
            dataset_status["warnings"].append(warn_msg)

    # 2. Query High-Voltage Transmission Lines
    trans_df = pd.DataFrame()
    transmission_gdf = gpd.GeoDataFrame(columns=["voltage", "geometry"], crs="EPSG:4326")
    redacted_trans_warning = (
        "Transmission line data is temporarily unavailable. "
        "Transmission distance and stress metrics will display as Unavailable."
    )
    db_url = _get_secret("DATABASE_URL")
    if not db_url:
        logger.warning("Supabase transmission query failed: database URL not configured")
        dataset_status["transmission"] = {
            "status": DataStatus.UNAVAILABLE.value,
            "source": "missing",
            "mode": "unavailable",
            "label": "Unavailable",
            "source_name": "High-Voltage Transmission Line Database",
            "refreshed_at": None,
            "count": 0,
            "row_count": 0,
            "is_fallback": True,
            "detail": redacted_trans_warning,
            "warning": redacted_trans_warning,
        }
        dataset_status["warnings"].append(redacted_trans_warning)
    else:
        try:
            conn = psycopg2.connect(db_url, connect_timeout=5)
            trans_query = """
            SELECT COALESCE("VOLTAGE", 0) AS voltage,
                   ST_AsGeoJSON(ST_Intersection(geometry, ST_MakeEnvelope(-81.0, 39.8, -79.0, 41.5, 4326))) AS geojson
            FROM transmission_lines
            WHERE ST_Intersects(geometry, ST_MakeEnvelope(-81.0, 39.8, -79.0, 41.5, 4326));
            """
            cur = conn.cursor()
            cur.execute(trans_query)
            rows = cur.fetchall()
            cur.close()
            conn.close()

            paths = []
            trans_geoms = []
            voltages = []
            for row in rows:
                v = row[0]
                geojson_str = row[1]
                if geojson_str:
                    geom_dict = json.loads(geojson_str)
                    coords = geom_dict.get("coordinates", [])
                    shp = shape(geom_dict)
                    if not shp.is_empty:
                        trans_geoms.append(shp)
                        voltages.append(v)
                        if geom_dict.get("type") == "LineString":
                            clean_coords = [
                                [pt[0], pt[1]]
                                for pt in coords
                                if len(pt) >= 2 and -81.0 <= pt[0] <= -79.0 and 39.8 <= pt[1] <= 41.5
                            ]
                            if len(clean_coords) >= 2:
                                paths.append({"path": clean_coords, "voltage": v})
                        elif geom_dict.get("type") == "MultiLineString":
                            for line_coords in coords:
                                clean_line_coords = [
                                    [pt[0], pt[1]]
                                    for pt in line_coords
                                    if len(pt) >= 2 and -81.0 <= pt[0] <= -79.0 and 39.8 <= pt[1] <= 41.5
                                ]
                                if len(clean_line_coords) >= 2:
                                    paths.append({"path": clean_line_coords, "voltage": v})

            trans_df = pd.DataFrame(paths)
            if not trans_df.empty:
                trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
                trans_df["width"] = trans_df["voltage"].apply(get_voltage_width)

            if trans_geoms:
                transmission_gdf = gpd.GeoDataFrame(
                    {"voltage": voltages}, geometry=trans_geoms, crs="EPSG:4326"
                )
                dataset_status["transmission"] = {
                    "status": DataStatus.LIVE.value,
                    "source": "live",
                    "mode": "live",
                    "label": "Live Transmission Database",
                    "source_name": "High-Voltage Transmission Line Database",
                    "refreshed_at": None,
                    "count": int(len(transmission_gdf)),
                    "row_count": int(len(transmission_gdf)),
                    "is_fallback": False,
                    "detail": "Live transmission corridor geometries",
                    "warning": None,
                }
            else:
                dataset_status["transmission"] = {
                    "status": DataStatus.UNAVAILABLE.value,
                    "source": "missing",
                    "mode": "unavailable",
                    "label": "Unavailable",
                    "source_name": "High-Voltage Transmission Line Database",
                    "refreshed_at": None,
                    "count": 0,
                    "row_count": 0,
                    "is_fallback": True,
                    "detail": redacted_trans_warning,
                    "warning": redacted_trans_warning,
                }
                dataset_status["warnings"].append(redacted_trans_warning)
        except Exception:
            logger.warning("Supabase transmission query failed", exc_info=True)
            dataset_status["transmission"] = {
                "status": DataStatus.UNAVAILABLE.value,
                "source": "missing",
                "mode": "unavailable",
                "label": "Unavailable",
                "source_name": "High-Voltage Transmission Line Database",
                "refreshed_at": None,
                "count": 0,
                "row_count": 0,
                "is_fallback": True,
                "detail": redacted_trans_warning,
                "warning": redacted_trans_warning,
            }
            dataset_status["warnings"].append(redacted_trans_warning)

    # 3. Load Local PennDOT Traffic & HUD Multi-Unit Dwelling Datasets
    traffic_gdf, traffic_detail = _load_traffic("dlc_traffic.parquet", "dlc_traffic.csv")
    traffic_meta = manifest.get("datasets", {}).get("traffic", {})
    has_traffic_cols = (
        not traffic_gdf.empty
        and ("CUR_AADT" in traffic_gdf.columns or "cur_aadt" in traffic_gdf.columns)
        and ("TRK_PCT" in traffic_gdf.columns or "trk_pct" in traffic_gdf.columns)
    )
    if has_traffic_cols:
        dataset_status["traffic"] = {
            "status": DataStatus.LIVE.value,
            "source": "bundled",
            "mode": "empirical",
            "label": "PennDOT Empirical",
            "source_name": traffic_meta.get("source_name", "PennDOT Roadway Traffic Volumes"),
            "refreshed_at": traffic_meta.get("refreshed_at"),
            "count": int(len(traffic_gdf)),
            "row_count": int(len(traffic_gdf)),
            "is_fallback": False,
            "detail": traffic_detail,
            "warning": None,
        }
    else:
        traffic_gdf = gpd.GeoDataFrame()
        traffic_warn = (
            "PennDOT roadway traffic geometry is unavailable. "
            "Traffic metrics will display as Unavailable."
        )
        dataset_status["traffic"] = {
            "status": DataStatus.UNAVAILABLE.value,
            "source": "missing",
            "mode": "unavailable",
            "label": "Unavailable",
            "source_name": traffic_meta.get("source_name", "PennDOT Roadway Traffic Volumes"),
            "refreshed_at": traffic_meta.get("refreshed_at"),
            "count": 0,
            "row_count": 0,
            "is_fallback": True,
            "detail": traffic_detail,
            "warning": traffic_warn,
        }
        dataset_status["warnings"].append(traffic_warn)

    mud_gdf, mud_detail = _load_hud_muds("dlc_hud_muds.parquet", "dlc_hud_muds.csv")
    hud_meta = manifest.get("datasets", {}).get("hud_muds", {})
    if not mud_gdf.empty:
        dataset_status["hud_muds"] = {
            "status": DataStatus.LIVE.value,
            "source": "bundled",
            "mode": "empirical",
            "label": "HUD Empirical",
            "source_name": hud_meta.get("source_name", "HUD Multi-Unit Dwelling Properties"),
            "refreshed_at": hud_meta.get("refreshed_at"),
            "count": int(len(mud_gdf)),
            "row_count": int(len(mud_gdf)),
            "is_fallback": False,
            "detail": mud_detail,
            "warning": None,
        }
    else:
        dataset_status["hud_muds"] = {
            "status": DataStatus.UNAVAILABLE.value,
            "source": "missing",
            "mode": "unavailable",
            "label": "Unavailable",
            "source_name": hud_meta.get("source_name", "HUD Multi-Unit Dwelling Properties"),
            "refreshed_at": hud_meta.get("refreshed_at"),
            "count": 0,
            "row_count": 0,
            "is_fallback": True,
            "detail": mud_detail,
            "warning": mud_detail,
        }
        dataset_status["warnings"].append(mud_detail)

    # 4. Spatial Joins, Verified Census Tracts & Unified Metrics Calculation
    tracts_gdf, tract_meta, tract_load_warning = load_tract_dataset()
    tract_warnings = [tract_load_warning] if tract_load_warning else []
    candidate_df, chargers_final_df = compute_site_metrics(
        gas_stations_gdf=gas_stations_gdf,
        local_chargers_gdf=local_chargers_gdf,
        transmission_gdf=transmission_gdf,
        traffic_gdf=traffic_gdf,
        mud_gdf=mud_gdf,
        tracts_gdf=tracts_gdf,
        tract_meta=tract_meta,
        tract_warnings_out=tract_warnings,
    )
    dataset_status["tract_warnings"] = tract_warnings
    dataset_status["tract_meta"] = tract_meta

    return candidate_df, chargers_final_df, trans_df, dataset_status


def render_app():
    """Render the Duquesne Light Company EV Grid Command Terminal."""
    st.set_page_config(layout="wide", page_title="EV Grid Command Terminal")

    inject_accessible_theme()
    inject_a11y_styles(theme="dark")

    render_heading(
        "EV Grid Command & Empirical Analytics Terminal (Duquesne Light Company Footprint)",
        level=1,
        emoji="⚡",
    )
    kpi_live_region = mount_live_region("ev-kpi-status", politeness="polite")
    roi_live_region = mount_live_region("ev-roi-status", politeness="polite")
    alert_live_region = mount_live_region("ev-alert-status", politeness="assertive")

    with st.spinner("Loading PennDOT traffic volumes, Multi-Unit Dwelling records, and grid telemetry..."):
        candidate_df, chargers_df, trans_df, dataset_status = load_data()

    if dataset_status.get("error"):
        st.error(dataset_status["error"])
        st.info(
            "Verify that the bundled geospatial datasets are present in the repository root "
            "(see README.md for setup instructions), then click **Retry Data Load**."
        )
        st.button("🔄 Retry Data Load", on_click=_retry_data_load, key="retry_fatal_data_load")

    for warning_msg in dataset_status.get("tract_warnings", []):
        st.warning(f"⚠️ **Census-Tract Verification Warning:** {warning_msg}")

    chargers_status = dataset_status["chargers"]
    hud_status = dataset_status["hud_muds"]
    traffic_status = dataset_status["traffic"]
    trans_status = dataset_status["transmission"]
    manifest_meta = dataset_status.get("manifest", {})

    traffic_unavailable = _is_source_unavailable(traffic_status)
    hud_unavailable = _is_source_unavailable(hud_status)
    chargers_unavailable = _is_source_unavailable(chargers_status)
    trans_unavailable = _is_source_unavailable(trans_status)

    unavailable_sources = [
        name
        for name, is_unavail in [
            ("PennDOT Traffic", traffic_unavailable),
            ("HUD Multi-Unit Dwellings", hud_unavailable),
            ("NREL Fast-Charging Hubs", chargers_unavailable),
            ("Transmission Lines", trans_unavailable),
        ]
        if is_unavail
    ]
    if unavailable_sources and not dataset_status.get("error"):
        st.warning(
            f"⚠️ **Degraded Data Sources ({', '.join(unavailable_sources)}):** "
            "One or more upstream datasets are currently unavailable. Affected metrics are marked as "
            "`Unavailable` or incomplete rather than substituted with placeholder constants."
        )

    # ---------------------------------------------------------
    # Sidebar Controls & Dataset Provenance
    # ---------------------------------------------------------
    render_heading("Visual Engine Modes", level=2, emoji="🕹️", sidebar=True)
    visual_mode = st.sidebar.radio(
        "3D Map Visualization Mode",
        VISUAL_MODES,
        help="Switch between distance to the nearest fast charger and the unified 0 to 100 Grid Stress Index.",
    )

    st.sidebar.markdown("---")
    render_heading("Equity & Policy Filters", level=2, emoji="⚖️", sidebar=True)
    j40_filter = st.sidebar.checkbox(
        "Isolate Justice40 Disadvantaged Community Sites",
        value=False,
        key="j40_filter",
        help="Filter the map to candidate sites located within verified Justice40 Disadvantaged Communities.",
    )

    st.sidebar.markdown("---")
    render_heading("Dataset Provenance", level=2, emoji="📡", sidebar=True)
    manifest_ts = manifest_meta.get("generated_at")
    if manifest_meta.get("available") and manifest_ts:
        st.sidebar.caption(f"Data refresh snapshot: `{str(manifest_ts)[:19].replace('T', ' ')} UTC`")
    else:
        st.sidebar.caption("Data manifest unavailable (showing runtime status only)")

    st.sidebar.markdown(f"* **PennDOT Traffic:** {_format_provenance_badge(traffic_status)}")
    st.sidebar.markdown(f"* **HUD Multi-Unit Dwellings:** {_format_provenance_badge(hud_status)}")
    st.sidebar.markdown(f"* **Fast-Charging Hubs:** {_format_provenance_badge(chargers_status)}")
    st.sidebar.markdown(f"* **Transmission Lines:** {_format_provenance_badge(trans_status)}")

    if chargers_status["source"] == "bundled_fallback":
        st.sidebar.info(
            f"Live charger API fallback active ({chargers_status['detail']}). "
            f"Using bundled offline snapshot ({chargers_status['count']} stations)."
        )

    if dataset_status.get("warnings"):
        for warn_msg in dataset_status.get("warnings", []):
            st.sidebar.warning(warn_msg)
        st.sidebar.caption(
            "Setup hint: Configure optional API and database credentials locally "
            "(see README.md) to enable live telemetry."
        )
    if (unavailable_sources or dataset_status.get("warnings")) and not dataset_status.get("error"):
        st.sidebar.button(
            "🔄 Retry Data Load",
            on_click=_retry_data_load,
            key="retry_sidebar_data_load",
            use_container_width=True,
        )

    with st.sidebar.expander("Methodology & Data Sources", expanded=True):
        for heading, bullets in SHARED_METHODOLOGY_SECTIONS:
            render_heading(heading, level=3)
            render_semantic_list(bullets)

        render_heading("Regional Data Sources & Fallback Handling", level=3)
        render_semantic_list([
            "**Fast-Charging Network (NREL):** Queries live Pennsylvania fast-charging stations and falls back to a bundled offline snapshot when unreachable.",
            "**Multi-Unit Dwelling Density (HUD):** Links local apartment and multifamily property locations and residential unit counts to estimate home-charging demand.",
            "**Roadway Traffic Volumes (PennDOT):** Joins Average Annual Daily Traffic volume and commercial truck share across Allegheny and Beaver counties.",
            "**High-Voltage Transmission Lines:** Measures physical distance to nearby transmission corridors, using a clearly labeled fallback distance when the transmission database is offline.",
            "**Verified Census-Tract Eligibility:** Evaluates Justice40 Disadvantaged Communities and IRS Section 30C eligibility using official 2020 Census Tract boundaries; unverified sites default to $0 credit.",
        ])

    st.sidebar.markdown("---")
    render_heading("Spatial Parameters", level=2, emoji="📐", sidebar=True)
    show_arcs = st.sidebar.checkbox(CONTROL_SHOW_ARCS, value=True)
    camera_pitch = st.sidebar.slider("Camera Pitch", min_value=30, max_value=60, value=52, step=1)
    camera_bearing = st.sidebar.slider("Camera Rotation", min_value=-180, max_value=180, value=-22, step=2)

    j40_emptied = False
    if j40_filter and not candidate_df.empty:
        candidate_df = candidate_df[candidate_df["is_j40_dac"] == True].copy()  # noqa: E712
        if candidate_df.empty:
            j40_emptied = True

    if j40_emptied:
        st.warning(
            "⚖️ **No Candidate Sites Match the Justice40 DAC Filter:** "
            "Zero candidate conversion sites qualify under the active Justice40 filter. "
            "Clear the filter to restore all candidate sites."
        )
        st.button("Clear Justice40 Filter", on_click=_clear_j40_filter, key="clear_j40_filter_btn")

    # ---------------------------------------------------------
    # Unified Mode Scoring & Styling
    # ---------------------------------------------------------
    is_stress_mode = visual_mode == MODE_STRESS_INDEX

    if is_stress_mode:
        if trans_unavailable:
            st.markdown(
                "Transmission line data is **Unavailable** — Grid Stress Index (0-100) metrics are incomplete."
            )
        else:
            st.markdown(
                f"Extruding candidate sites by **Grid Stress Index (0-100)** combining the "
                f"{BASELINE_REGION_LOAD_PCT:.1f}% baseline regional load with measured transmission line distance."
            )
        if not candidate_df.empty:
            candidate_df = candidate_df.copy()
            candidate_df["elevation"] = (candidate_df["real_grid_stress"] * 4.0).clip(40, 400).fillna(60.0)

            def _apply_stress_tier(row):
                score = row["real_grid_stress"]
                trans = row["trans_dist_miles"]
                if pd.isna(score) or pd.isna(trans):
                    return pd.Series([
                        "Stress Unavailable (Transmission Offline)",
                        "Transmission line data is unavailable.",
                        [139, 148, 158, 210],
                        [139, 148, 158, 150],
                    ])
                tier = classify_stress_tier(score, trans)
                return pd.Series([tier.status, tier.insight, tier.pillar_color, tier.arc_color])

            candidate_df[["status", "insight", "pillar_color", "arc_color"]] = candidate_df.apply(
                _apply_stress_tier, axis=1
            )
        metric_label = KPI_CRITICAL_STRESS_SITES
        if trans_unavailable:
            metric_val = None
        else:
            metric_val = (
                int((candidate_df["real_grid_stress"] >= STRESS_CRITICAL_THRESHOLD).sum())
                if not candidate_df.empty
                else 0
            )
    else:
        if chargers_unavailable:
            st.markdown(
                "Active fast-charging station data is **Unavailable** — charger distance metrics are incomplete."
            )
        else:
            st.markdown(
                "Extruding candidate conversion sites into **height-scaled columns** based on "
                "distance to the nearest active fast-charging hub."
            )
        if not candidate_df.empty:
            candidate_df = candidate_df.copy()
            candidate_df["elevation"] = (candidate_df["dist_miles"] * 80.0).clip(40, 400).fillna(60.0)

            def _apply_distance_tier(row):
                dist = row["dist_miles"]
                if pd.isna(dist):
                    return pd.Series([
                        "Distance Unavailable (Chargers Offline)",
                        "Fast-charging station data is unavailable.",
                        [139, 148, 158, 210],
                        [139, 148, 158, 150],
                    ])
                tier = classify_distance_tier(dist)
                return pd.Series([tier.status, tier.insight, tier.pillar_color, tier.arc_color])

            candidate_df[["status", "insight", "pillar_color", "arc_color"]] = candidate_df.apply(
                _apply_distance_tier, axis=1
            )
        metric_label = KPI_EV_DESERT_SITES
        if chargers_unavailable:
            metric_val = None
        else:
            metric_val = (
                int((candidate_df["dist_miles"] >= 2.0).sum())
                if not candidate_df.empty
                else 0
            )

    if not candidate_df.empty:
        candidate_df["arc_target_color"] = [list(ARC_TARGET_RGBA)] * len(candidate_df)

    if not chargers_df.empty:
        chargers_df = chargers_df.copy()
        chargers_df["color_core"] = [list(HUB_CORE_RGBA)] * len(chargers_df)
        chargers_df["color_halo"] = [list(HUB_HALO_RGBA)] * len(chargers_df)

    # ---------------------------------------------------------
    # Executive KPI Metrics
    # ---------------------------------------------------------
    col1, col2, col3, col4, col5 = st.columns(5)
    j40_eligible_count = (
        int((candidate_df["is_j40_dac"] == True).sum()) if not candidate_df.empty else 0  # noqa: E712
    )
    irs_30c_eligible_count = (
        int((candidate_df["is_30c_eligible"] == True).sum()) if not candidate_df.empty else 0  # noqa: E712
    )
    valid_aadt = (
        candidate_df["aadt_index"].dropna()
        if not candidate_df.empty and "aadt_index" in candidate_df.columns
        else pd.Series(dtype=float)
    )
    avg_aadt_val = int(valid_aadt.mean()) if (not traffic_unavailable and not valid_aadt.empty) else None

    col1.metric("Total Candidate Sites", f"{len(candidate_df):,}")
    col2.metric(
        metric_label,
        "Unavailable" if metric_val is None else f"{metric_val:,}",
        delta="Incomplete (source unavailable)" if metric_val is None else None,
        delta_color="off" if metric_val is None else "inverse",
    )
    if is_stress_mode:
        avg_stress = (
            candidate_df["real_grid_stress"].dropna().mean()
            if (not trans_unavailable and not candidate_df.empty)
            else float("nan")
        )
        col3_val = "Unavailable" if (trans_unavailable or pd.isna(avg_stress)) else format_stress_index(avg_stress)
    else:
        avg_dist = (
            candidate_df["dist_miles"].dropna().mean()
            if (not chargers_unavailable and not candidate_df.empty)
            else float("nan")
        )
        col3_val = "Unavailable" if (chargers_unavailable or pd.isna(avg_dist)) else f"{format_distance(avg_dist)} mi"
    col3.metric(
        KPI_AVG_STRESS_INDEX if is_stress_mode else KPI_AVG_CHARGER_DISTANCE,
        col3_val,
    )
    col4.metric("Justice40 / IRS 30C Sites", f"{j40_eligible_count:,} / {irs_30c_eligible_count:,}")

    if traffic_unavailable or avg_aadt_val is None:
        col5.metric(
            KPI_AVG_TRAFFIC_FALLBACK,
            "Unavailable",
            delta="Traffic geometry unavailable",
            delta_color="off",
            help=traffic_status["detail"],
        )
    else:
        aadt_delta = (
            f"{traffic_status.get('label')} ({str(traffic_status.get('refreshed_at'))[:10]})"
            if traffic_status.get("refreshed_at")
            else traffic_status.get("label", "PennDOT Empirical")
        )
        col5.metric(
            KPI_AVG_TRAFFIC_EMPIRICAL,
            f"{avg_aadt_val:,}",
            delta=aadt_delta,
            delta_color="off",
        )

    st.caption(
        f"Data Provenance — Traffic: **{traffic_status.get('label')}** | "
        f"HUD Multi-Unit Dwellings: **{hud_status.get('label')}** | "
        f"Chargers: **{chargers_status.get('label')}** | "
        f"Transmission: **{trans_status.get('label')}**"
    )

    aadt_summary_text = f"{avg_aadt_val:,} vehicles/day" if avg_aadt_val is not None else "Unavailable"
    metric_summary_text = f"{metric_val:,}" if metric_val is not None else "Unavailable"

    if candidate_df.empty:
        alert_live_region.announce("No candidate sites match the current filter settings.")
        kpi_live_region.clear()
    else:
        alert_live_region.clear()
        j40_note = ", Justice40 filter active" if j40_filter else ""
        kpi_live_region.announce(
            f"KPI summary updated ({visual_mode}{j40_note}): "
            f"{len(candidate_df):,} candidate sites, {metric_summary_text} {metric_label.lower()}, "
            f"{j40_eligible_count:,} Justice40 sites, {irs_30c_eligible_count:,} IRS 30C eligible, "
            f"average daily traffic {aadt_summary_text}."
        )

    # ---------------------------------------------------------
    # PyDeck Layers, Persistent Legend & View
    # ---------------------------------------------------------
    layers = []

    if not trans_df.empty:
        layers.append(
            pdk.Layer(
                "PathLayer",
                id="transmission_lines_layer",
                data=trans_df,
                get_path="path",
                get_color="color",
                width_units="pixels",
                width_scale=1,
                width_min_pixels=2,
                get_width="width",
                pickable=False,
            )
        )

    if show_arcs and not candidate_df.empty:
        layers.append(
            pdk.Layer(
                "ArcLayer",
                id="charger_distance_arcs",
                data=candidate_df,
                get_source_position=["source_lon", "source_lat"],
                get_target_position=["target_lon", "target_lat"],
                get_source_color="arc_color",
                get_target_color="arc_target_color",
                get_width=2.5,
                get_tilt=12,
                pickable=False,
            )
        )

    if not candidate_df.empty:
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                id="candidate_sites",
                data=candidate_df,
                get_position=["source_lon", "source_lat"],
                get_elevation="elevation",
                elevation_scale=1,
                radius=130,
                get_fill_color="pillar_color",
                extruded=True,
                pickable=True,
                auto_highlight=True,
            )
        )

    if not chargers_df.empty:
        layers.extend([
            pdk.Layer(
                "ScatterplotLayer",
                id="charger_halo",
                data=chargers_df,
                get_position=["lon", "lat"],
                filled=False,
                stroked=True,
                get_line_color="color_halo",
                get_line_width=60,
                line_width_min_pixels=2.5,
                get_radius=700,
                pickable=False,
            ),
            pdk.Layer(
                "ColumnLayer",
                id="charger_core",
                data=chargers_df,
                get_position=["lon", "lat"],
                get_elevation=15,
                elevation_scale=1,
                radius=250,
                get_fill_color="color_core",
                extruded=True,
                pickable=True,
                auto_highlight=True,
            ),
        ])

    default_lat = float(candidate_df["source_lat"].mean()) if not candidate_df.empty else 40.4406
    default_lon = float(candidate_df["source_lon"].mean()) if not candidate_df.empty else -79.9959
    default_zoom = 9.8

    map_lat, map_lon, map_zoom = render_map_navigation_controls(
        key_prefix="ev_grid_map_view",
        default_lat=default_lat,
        default_lon=default_lon,
        default_zoom=default_zoom,
        min_zoom=4.0,
        max_zoom=16.0,
        zoom_step=1.0,
        label="3D Map Navigation (Keyboard & Single-Pointer)",
    )

    view_state = pdk.ViewState(
        latitude=map_lat,
        longitude=map_lon,
        zoom=map_zoom,
        pitch=camera_pitch,
        bearing=camera_bearing,
    )

    tooltip = {
        "html": build_tooltip_html(include_iso_telemetry=False),
        "style": get_pydeck_tooltip_style(),
    }

    deck = pdk.Deck(
        map_style="dark",
        layers=layers,
        initial_view_state=view_state,
        tooltip=tooltip,
    )

    # Shared persistent map legend
    st.markdown(
        build_map_legend_html(is_stress_mode=is_stress_mode, show_arcs=show_arcs),
        unsafe_allow_html=True,
    )

    map_selection = st.pydeck_chart(
        deck,
        width="stretch",
        height=600,
        on_select="rerun",
        selection_mode="single-object",
        key="ev_grid_map",
    )

    # ---------------------------------------------------------
    # Accessible Visualization Summary & Companion Data Tables
    # ---------------------------------------------------------
    if not candidate_df.empty:
        if is_stress_mode:
            top_row = candidate_df.sort_values("real_grid_stress", ascending=False).iloc[0]
            top_highlight = (
                f"Highest Grid Stress site: {top_row['site_title']} "
                f"(Index {format_stress_index(top_row['real_grid_stress'])}, "
                f"transmission distance {format_distance(top_row['trans_dist_miles'])} mi)."
            )
        else:
            top_row = candidate_df.sort_values("dist_miles", ascending=False).iloc[0]
            top_highlight = (
                f"Largest charger gap site: {top_row['site_title']} "
                f"({format_distance(top_row['dist_miles'])} mi to nearest fast charger, status: {top_row['status']})."
            )
    else:
        top_highlight = "No candidate conversion sites match the active filters."

    map_summary_text = (
        f"Mode: {visual_mode}. Justice40 filter: {'Enabled' if j40_filter else 'Disabled'}. "
        f"Charger distance connections: {'Shown' if show_arcs else 'Hidden'}. "
        f"Displaying {len(candidate_df):,} candidate conversion sites ({metric_label}: {metric_summary_text}; "
        f"Justice40 eligible: {j40_eligible_count:,}; IRS 30C eligible: {irs_30c_eligible_count:,}; "
        f"average PennDOT daily traffic: {aadt_summary_text}), "
        f"{len(chargers_df):,} active fast-charging hubs, and {len(trans_df):,} transmission line segments. "
        f"{top_highlight}"
    )
    render_viz_summary(
        "3D EV Grid Map Summary",
        map_summary_text,
        region_label="3D EV Grid Map Summary",
    )

    tab_candidates, tab_chargers = st.tabs([
        f"Candidate Conversion Sites ({len(candidate_df):,})",
        f"Active Fast-Charging Hubs ({len(chargers_df):,})",
    ])
    with tab_candidates:
        sorted_candidates = (
            candidate_df.sort_values(
                "real_grid_stress" if is_stress_mode else "dist_miles", ascending=False
            )
            if not candidate_df.empty
            else candidate_df
        )
        render_accessible_table(
            sorted_candidates,
            caption="Filtered Candidate Gas Station Conversion Sites",
            columns=[
                "site_title",
                "status",
                "dist_miles",
                "trans_dist_miles",
                "real_grid_stress",
                "feeder_headroom_pct",
                "aadt_index",
                "trk_pct",
                "nearest_mud_name",
                "nearest_mud_units",
                "tract_geoid",
                "j40_status",
                "section_30c_status",
            ],
            column_labels={
                "site_title": "Site Name",
                "status": "Classification",
                "dist_miles": "Nearest Charger (mi)",
                "trans_dist_miles": "Transmission Distance (mi)",
                "real_grid_stress": "Grid Stress Index (0-100)",
                "feeder_headroom_pct": "Feeder Headroom (%)",
                "aadt_index": "Average Annual Daily Traffic",
                "trk_pct": "Truck Share (%)",
                "nearest_mud_name": "Nearest Multi-Unit Dwelling",
                "nearest_mud_units": "Dwelling Units",
                "tract_geoid": "Census Tract",
                "j40_status": "Justice40 Status",
                "section_30c_status": "IRS Section 30C",
            },
            formatters={
                "dist_miles": format_distance,
                "trans_dist_miles": format_distance,
                "real_grid_stress": format_stress_index,
                "aadt_index": lambda v: f"{int(v):,}" if pd.notna(v) else "N/A",
                "nearest_mud_units": lambda v: f"{int(v):,}" if pd.notna(v) else "0",
                "trk_pct": lambda v: f"{float(v):.1f}%" if pd.notna(v) else "N/A",
                "feeder_headroom_pct": lambda v: f"{float(v):.1f}%" if pd.notna(v) else "N/A",
            },
            page_size=15,
            key_prefix="ev_candidates_table",
            empty_message="No candidate conversion sites match the current filters.",
        )

    with tab_chargers:
        render_accessible_table(
            chargers_df,
            caption="Active DC Fast-Charging Anchor Hubs",
            columns=["site_title", "ev_network", "ev_dc_fast_num", "lat", "lon"],
            column_labels={
                "site_title": "Station Name",
                "ev_network": "Operating Network",
                "ev_dc_fast_num": "DC Fast Ports",
                "lat": "Latitude",
                "lon": "Longitude",
            },
            formatters={
                "lat": lambda v: f"{float(v):.5f}" if pd.notna(v) else "N/A",
                "lon": lambda v: f"{float(v):.5f}" if pd.notna(v) else "N/A",
            },
            page_size=15,
            key_prefix="ev_chargers_table",
            empty_message="No active fast-charging hubs loaded in the current session.",
        )

    # ---------------------------------------------------------
    # Synchronized Keyboard & Pointer Site Catalog
    # ---------------------------------------------------------
    site_catalog = {}
    site_labels = {}
    site_coords = {}

    if not candidate_df.empty:
        for idx, row in candidate_df.reset_index(drop=True).iterrows():
            sid = f"candidate:{idx}"
            rec = row.to_dict()
            lat_val = float(rec.get("source_lat", 0.0))
            lon_val = float(rec.get("source_lon", 0.0))
            site_catalog[sid] = ("candidate", rec)
            site_labels[sid] = (
                f"[Candidate] {rec.get('site_title', 'Candidate Site')} — "
                f"{rec.get('status', 'Candidate')} ({lat_val:.4f}, {lon_val:.4f})"
            )
            site_coords[sid] = (lat_val, lon_val)

    if not chargers_df.empty:
        for idx, row in chargers_df.reset_index(drop=True).iterrows():
            sid = f"charger:{idx}"
            rec = row.to_dict()
            lat_val = float(rec.get("lat", 0.0))
            lon_val = float(rec.get("lon", 0.0))
            site_catalog[sid] = ("charger", rec)
            site_labels[sid] = (
                f"[Active Charger Hub] {rec.get('site_title', 'Fast-Charging Hub')} — "
                f"{rec.get('ev_network', 'Unknown Network')} ({lat_val:.4f}, {lon_val:.4f})"
            )
            site_coords[sid] = (lat_val, lon_val)

    def _match_clicked_site_id(clicked_obj, expected_type):
        title = clicked_obj.get("site_title")
        c_lat = float(clicked_obj.get("source_lat", clicked_obj.get("lat", 0.0)))
        c_lon = float(clicked_obj.get("source_lon", clicked_obj.get("lon", 0.0)))
        best_id = None
        best_dist = float("inf")
        for sid, (stype, rec) in site_catalog.items():
            if stype != expected_type:
                continue
            r_lat, r_lon = site_coords[sid]
            dist = abs(r_lat - c_lat) + abs(r_lon - c_lon)
            if rec.get("site_title") == title and dist < 1e-3:
                return sid
            if dist < best_dist:
                best_dist = dist
                best_id = sid
        return best_id if best_dist < 1e-3 else None

    map_raw_site = None
    map_raw_type = None
    map_selected_id = None

    if map_selection and getattr(map_selection, "selection", None):
        sel_objects = map_selection.selection.get("objects", {})
        if sel_objects.get("candidate_sites"):
            map_raw_site = sel_objects["candidate_sites"][0]
            map_raw_type = "candidate"
            map_selected_id = _match_clicked_site_id(map_raw_site, "candidate")
        elif sel_objects.get("charger_core"):
            map_raw_site = sel_objects["charger_core"][0]
            map_raw_type = "charger"
            map_selected_id = _match_clicked_site_id(map_raw_site, "charger")

    active_site_id = sync_selection_from_map(
        state_prefix="ev_site",
        selector_key="ev_site_selector",
        map_selected_id=map_selected_id,
        valid_ids=site_catalog.keys(),
        allow_none=True,
    )

    # ---------------------------------------------------------
    # Dynamic Bottom Drawer: Site Due Diligence Dossier & CAPEX Calculator
    # ---------------------------------------------------------
    st.markdown("---")
    render_heading("Site Due Diligence Dossier & CAPEX Calculator", level=2, emoji="📋")

    chosen_site_id = render_synced_selectbox(
        label="Site Selector (Search Candidate Gas Stations & Active Charger Hubs)",
        options=list(site_catalog.keys()),
        format_func=lambda sid: site_labels.get(sid, str(sid)),
        state_prefix="ev_site",
        selector_key="ev_site_selector",
        placeholder="Type to search or select any candidate site or active charger hub...",
        help_text="Keyboard-accessible alternative to selecting sites on the map. Selecting a site updates the dossier and centers the map.",
        center_lookup=site_coords,
        map_key_prefix="ev_grid_map_view",
        focus_min_zoom=12.5,
    )

    selected_site = None
    site_type = None
    effective_site_id = chosen_site_id or active_site_id
    if effective_site_id and effective_site_id in site_catalog:
        site_type, selected_site = site_catalog[effective_site_id]
    elif map_raw_site is not None and st.session_state.get("ev_site_source") != "selector":
        selected_site = map_raw_site
        site_type = map_raw_type

    if selected_site:
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            render_heading(selected_site.get("site_title", "Unknown Site"), level=3)
            if site_type == "candidate":
                aadt_text, trk_text = format_traffic_display(selected_site, traffic_status)
                dist_val = selected_site.get("dist_miles")
                if chargers_unavailable or dist_val is None or pd.isna(dist_val):
                    charger_display = "`Unavailable`"
                else:
                    charger_display = (
                        f"`{selected_site.get('station_name', 'Unknown')}` "
                        f"(`{format_distance(dist_val)} mi`)"
                    )
                st.markdown(f"**Classification:** {selected_site.get('status', 'N/A')}")
                st.markdown(
                    f"**Coordinates:** `{selected_site.get('source_lat', 0):.5f}, {selected_site.get('source_lon', 0):.5f}`"
                )
                st.markdown(
                    f"**Average Annual Daily Traffic:** `{aadt_text}` `[{traffic_status.get('label')}]`"
                )
                st.markdown(f"**Commercial Truck Share:** `{trk_text}` `[{traffic_status.get('label')}]`")
                st.markdown(
                    f"**Nearest Fast Charger:** {charger_display} `[{chargers_status.get('label')}]`"
                )
            else:
                charger_label = (
                    f"Offline Snapshot Fast-Charging Hub [{chargers_status.get('label')}]"
                    if chargers_status["source"] == "bundled_fallback"
                    else "Active Live Fast-Charging Hub"
                )
                st.markdown(f"**Classification:** {charger_label}")
                st.markdown(f"**Operating Network:** `{selected_site.get('ev_network', 'Unknown')}`")
                st.markdown(
                    f"**Coordinates:** `{selected_site.get('lat', 0):.5f}, {selected_site.get('lon', 0):.5f}`"
                )

        with col_b:
            if site_type == "candidate":
                render_heading("Grid Stress & Multi-Unit Dwelling Telemetry", level=4, emoji="⚡")
                raw_stress = selected_site.get("real_grid_stress")
                stress_available = not trans_unavailable and raw_stress is not None and not pd.isna(raw_stress)
                stress_val = float(raw_stress) if stress_available else None
                trans_val = selected_site.get("trans_dist_miles")
                trans_display = (
                    "`Unavailable`"
                    if (trans_unavailable or trans_val is None or pd.isna(trans_val))
                    else f"`{format_distance(trans_val)} mi`"
                )
                headroom_val = selected_site.get("feeder_headroom_pct")
                headroom_display = (
                    "`Unavailable`"
                    if (trans_unavailable or headroom_val is None or pd.isna(headroom_val))
                    else f"`{float(headroom_val):.1f}%`"
                )
                mud_dist = selected_site.get("mud_dist_miles")
                mud_units = selected_site.get("nearest_mud_units")
                if hud_unavailable or mud_dist is None or pd.isna(mud_dist):
                    mud_display = "`Unavailable`"
                else:
                    units_str = (
                        f"{int(mud_units):,} units"
                        if (mud_units is not None and not pd.isna(mud_units))
                        else "Unavailable units"
                    )
                    mud_display = (
                        f"`{selected_site.get('nearest_mud_name', 'Unavailable')}` "
                        f"(`{units_str}`, `{format_distance(mud_dist)} mi`)"
                    )

                st.markdown(
                    f"**Grid Stress Index (0-100):** "
                    f"`{format_stress_index(stress_val) if stress_available else 'Unavailable'}`"
                )
                st.markdown(
                    f"**Regional Load Basis:** `{BASELINE_REGION_LOAD_PCT:.1f}%` (Documented Baseline Load)"
                )
                st.markdown(
                    f"**Distance to Nearest Transmission Line:** "
                    f"{trans_display} `[{trans_status.get('label')}]`"
                )
                st.markdown(f"**Feeder Thermal Headroom:** {headroom_display}")
                st.markdown(
                    f"**Nearest Multi-Unit Dwelling:** {mud_display} `[{hud_status.get('label')}]`"
                )
                st.markdown(f"**Census Tract GEOID:** `{selected_site.get('tract_geoid', 'Unverified')}`")
                st.markdown(f"**Justice40 Status:** `{selected_site.get('j40_status', 'Unverified')}`")
                st.markdown(f"**IRS Section 30C Status:** `{selected_site.get('section_30c_status', 'Unverified')}`")
                st.markdown(f"**Dataset Vintage:** `{selected_site.get('dataset_vintage', DEFAULT_VINTAGE)}`")

                if not selected_site.get("tract_verified", False):
                    st.warning(
                        "Census-tract eligibility is unverified for this site. "
                        "IRS Section 30C planning credits are set to $0."
                    )

                if not stress_available:
                    st.warning("Grid Stress Assessment Incomplete: Transmission line data is unavailable.")
                elif stress_val >= STRESS_CRITICAL_THRESHOLD:
                    st.error("Critical Transmission Constraint: Utility Make-Ready upgrades required.")
                elif stress_val >= 65.0:
                    st.warning("Moderate Upgrade Needed: Transformer and interconnection support recommended.")
                else:
                    st.success("Prime Interconnection: High-voltage corridor is close and stable.")
            else:
                render_heading("Operating Grid Anchor Telemetry", level=4, emoji="⚡")
                if chargers_status["source"] == "bundled_fallback":
                    st.info("Offline Snapshot Node: Loaded from bundled offline charger snapshot.")
                else:
                    st.success("Active Load Verified: Fully operational DC Fast-Charging hub.")
                st.markdown("**Charger Distance Gap:** `0.00 mi` (Active Hub)")

        with col_c:
            render_heading("Unified CAPEX & Section 30C Calculator", level=4, emoji="⚙️")
            if site_type == "candidate":
                ports = st.number_input("Active Ports", min_value=2, max_value=20, value=4, step=2)
                power = st.selectbox("Power per Port", POWER_OPTIONS)
                arch = st.selectbox("Infrastructure Architecture", ARCHITECTURES)
                pwa_met = st.checkbox(
                    "Prevailing Wage & Apprenticeship (PWA) Met?",
                    value=True,
                    help="Unlocks 30% tax credit rate versus 6% base rate for eligible tracts.",
                )

                kw_val = int(power.replace("kW", ""))
                tract_verified = bool(selected_site.get("tract_verified", False))
                is_30c_eligible = bool(selected_site.get("is_30c_eligible", False))
                raw_stress_capex = selected_site.get("real_grid_stress")
                stress_verified = (
                    not trans_unavailable
                    and raw_stress_capex is not None
                    and not pd.isna(raw_stress_capex)
                )
                breakdown = calculate_capex(
                    ports=int(ports),
                    power_kw=kw_val,
                    stress_score=float(raw_stress_capex) if stress_verified else 50.0,
                    architecture=arch,
                    pwa_met=bool(pwa_met),
                    is_30c_eligible=is_30c_eligible,
                    tract_verified=tract_verified,
                )
                mr_mult_label = (
                    f"{breakdown.make_ready_multiplier}x"
                    if stress_verified
                    else "1.0x — Unverified (Transmission Unavailable)"
                )

                st.markdown("---")
                st.markdown(f"**Site Peak Load:** `{breakdown.total_mw:.2f} MW`")
                st.markdown(f"🚧 **Civil & Trenching:** `${int(breakdown.civil_cost):,}`")
                st.markdown(
                    f"🔌 **Make-Ready (Grid Mult: {mr_mult_label}):** "
                    f"`${int(breakdown.make_ready_cost):,}`"
                )
                st.markdown(f"🔋 **DC Fast-Charging Hardware:** `${int(breakdown.hardware_cost):,}`")
                st.markdown(f"**Gross CAPEX:** `${int(breakdown.gross_capex):,}`")
                st.markdown(
                    f"{decorative_icon('🏛️')} **Section 30C Credit (Planning Estimate):** "
                    f"`- ${int(breakdown.tax_credit):,}`",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"{decorative_icon('💰')} **Net Project CAPEX (Est.):** "
                    f"**`${int(breakdown.net_capex):,}`**",
                    unsafe_allow_html=True,
                )
                if not stress_verified:
                    st.warning(
                        "Transmission stress multiplier is unverified (set to 1.0x baseline) "
                        "because transmission line telemetry is unavailable."
                    )
                if not tract_verified:
                    st.warning("Section 30C credit set to $0 because census-tract eligibility is unverified.")
                elif not is_30c_eligible:
                    st.info("Site tract is not IRS Section 30C eligible (planning credit = $0).")
                st.caption(
                    "Planning estimate based on published IRS census-tract guidance "
                    f"({selected_site.get('dataset_vintage', DEFAULT_VINTAGE)}). "
                    "Not formal tax or legal advice."
                )

                # Inline Utilization & 5-Year Payback Estimator
                st.markdown("---")
                st.markdown("**📈 Utilization & 5-Year Payback Estimator** *(Editable Heuristic)*")

                site_widget_key = str(effective_site_id or selected_site.get("site_title", "site"))
                default_util = estimate_local_utilization(
                    aadt_index=selected_site.get("aadt_index", DEFAULT_FALLBACK_AADT),
                    trk_pct=selected_site.get("trk_pct", DEFAULT_FALLBACK_TRK_PCT),
                    nearest_mud_units=selected_site.get("nearest_mud_units", 0),
                    mud_dist_miles=selected_site.get("mud_dist_miles", DEFAULT_FALLBACK_MUD_DIST_MILES),
                    dist_miles=selected_site.get("dist_miles", DEFAULT_FALLBACK_CHARGER_DIST_MILES),
                )

                util_pct = st.number_input(
                    "Port Utilization (% — Editable Heuristic Estimate)",
                    min_value=1.0,
                    max_value=100.0,
                    value=float(default_util),
                    step=0.5,
                    key=f"ev_util_pct_{site_widget_key}",
                    help=(
                        f"Pre-filled heuristic baseline ({default_util:.1f}%) derived from PennDOT traffic, "
                        "truck share, HUD Multi-Unit Dwelling density, and nearest-charger gap."
                    ),
                )
                in_col1, in_col2 = st.columns(2)
                with in_col1:
                    retail_price = st.number_input(
                        "Retail Price ($/kWh)",
                        min_value=0.05,
                        max_value=2.00,
                        value=float(DEFAULT_RETAIL_PRICE_KWH),
                        step=0.01,
                        format="%.2f",
                        key=f"ev_retail_price_{site_widget_key}",
                    )
                with in_col2:
                    utility_cost = st.number_input(
                        "Utility Cost ($/kWh)",
                        min_value=0.01,
                        max_value=1.50,
                        value=float(DEFAULT_LOCAL_UTILITY_RATE_KWH),
                        step=0.01,
                        format="%.2f",
                        key=f"ev_utility_cost_{site_widget_key}",
                        help="Blended commercial energy rate (default $0.15/kWh for Duquesne Light / PJM).",
                    )
                monthly_om = st.number_input(
                    "Monthly O&M per Port ($/mo)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=float(DEFAULT_MONTHLY_OM_PER_PORT),
                    step=25.0,
                    key=f"ev_monthly_om_{site_widget_key}",
                )

                payback = calculate_payback_metrics(
                    ports=int(ports),
                    power_kw=float(kw_val),
                    net_capex=float(breakdown.net_capex),
                    utilization_pct=float(util_pct),
                    retail_price_kwh=float(retail_price),
                    utility_cost_kwh=float(utility_cost),
                    monthly_om_per_port=float(monthly_om),
                )

                payback_str = (
                    f"{payback['simple_payback_years']:.2f} yrs"
                    if payback["is_viable"] and payback["simple_payback_years"] is not None
                    else "Not viable"
                )
                roi_5yr_str = (
                    f"{payback['five_year_roi_pct']:+.1f}%"
                    if payback["five_year_roi_pct"] is not None
                    else "N/A"
                )

                st.markdown(f"**Annual Energy Dispensed:** `{int(round(payback['annual_kwh'])):,} kWh/yr`")
                st.markdown(f"**Gross Annual Revenue:** `${int(round(payback['annual_revenue'])):,}/yr`")
                st.markdown(
                    f"**Annual Utility & O&M Costs:** `${int(round(payback['annual_operating_cost'])):,}/yr` "
                    f"(`Energy ${int(round(payback['annual_energy_cost'])):,}` + `O&M ${int(round(payback['annual_om_cost'])):,}`)"
                )
                st.markdown(f"**Annual Net Operating Income (NOI):** **`${int(round(payback['annual_noi'])):,}/yr`**")
                st.markdown(f"**Simple Payback Period:** **`{payback_str}`**")
                st.markdown(f"**5-Year Cumulative ROI:** **`{roi_5yr_str}`**")

                if not payback["is_viable"]:
                    if retail_price <= utility_cost:
                        st.warning(
                            f"⚠️ **Not viable:** Retail charging price (`${retail_price:.2f}/kWh`) is at or below "
                            f"blended utility energy cost (`${utility_cost:.2f}/kWh`), producing an annual NOI of "
                            f"`${int(round(payback['annual_noi'])):,}/yr`."
                        )
                    else:
                        st.warning(
                            f"⚠️ **Not viable:** Annual NOI is `${int(round(payback['annual_noi'])):,}/yr` "
                            "(gross charging margin does not cover annual O&M expenses)."
                        )

                cap_aadt = int(_safe_float(selected_site.get("aadt_index"), DEFAULT_FALLBACK_AADT))
                cap_trk = _safe_float(selected_site.get("trk_pct"), DEFAULT_FALLBACK_TRK_PCT)
                cap_mud_units = int(_safe_float(selected_site.get("nearest_mud_units"), 0.0))
                cap_mud_dist = _safe_float(selected_site.get("mud_dist_miles"), DEFAULT_FALLBACK_MUD_DIST_MILES)
                cap_gap = _safe_float(selected_site.get("dist_miles"), DEFAULT_FALLBACK_CHARGER_DIST_MILES)
                st.caption(
                    f"Assumptions: {int(ports)} × {kw_val}kW ports at {util_pct:.1f}% utilization "
                    f"(heuristic baseline {default_util:.1f}% from traffic={cap_aadt:,}, "
                    f"truck={cap_trk:.1f}%, multifamily={cap_mud_units:,} units @ {cap_mud_dist:.2f} mi, "
                    f"charger gap={cap_gap:.2f} mi). "
                    "Editable heuristic estimate (not an empirically calibrated forecast); "
                    "excludes DCF discounting and peak demand charges."
                )

                roi_live_region.announce(
                    f"CAPEX and payback estimate updated for {selected_site.get('site_title', 'Unknown Site')} "
                    f"({ports} ports at {power}, {util_pct:.1f}% utilization): Gross CAPEX ${int(breakdown.gross_capex):,}, "
                    f"Section 30C credit ${int(breakdown.tax_credit):,}, "
                    f"Net CAPEX ${int(breakdown.net_capex):,}, "
                    f"annual NOI ${int(round(payback['annual_noi'])):,}, simple payback {payback_str}, "
                    f"5-year ROI {roi_5yr_str}."
                )
            else:
                st.markdown(
                    f"{decorative_icon('✅')} **Grid Capacity:** Verified active load profile.",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"{decorative_icon('✅')} **Site Permitting:** Complete and Operational.",
                    unsafe_allow_html=True,
                )
                roi_live_region.announce(
                    f"Active charging hub selected: {selected_site.get('site_title', 'Unknown Site')}."
                )
    else:
        roi_live_region.clear()
        st.info(
            "Select any candidate gas station site or active fast-charging hub on the map above, "
            "or choose a site using the keyboard-accessible **Site Selector**, "
            "to load its Site Due Diligence Dossier and CAPEX breakdown here."
        )


if __name__ == "__main__":
    render_app()
