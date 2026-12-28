import json
import logging
import os
import json
import logging
import os
import json
import logging
import os
"""EV Grid Command & Empirical Analytics Terminal (Duquesne Light Company Footprint)."""

from __future__ import annotations

import json
import logging
import os
import warnings

import os
import json
import logging
import os
import sys
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import psycopg2
import pydeck as pdk
import streamlit as st
import requests
import streamlit as st
from shapely import wkt
from shapely.geometry import shape

from a11y_controls import (
    render_map_navigation_controls,
    render_synced_selectbox,
    sync_selection_from_map,
from shapely import wkt
from shapely.geometry import shape
import streamlit as st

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
from data_loader import (
    DEFAULT_FALLBACK_AADT,
    DEFAULT_FALLBACK_CHARGER_DIST_MILES,
    DEFAULT_FALLBACK_MUD_DIST_MILES,
    DEFAULT_FALLBACK_TRK_PCT,
from data_loader import compute_site_metrics, load_manifest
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
from a11y_controls import (
    render_map_navigation_controls,
    render_synced_selectbox,
    sync_selection_from_map,
from data_loader import (
    DataEnvelope,
    DataStatus,
    compute_site_metrics,
    load_chargers,
    load_hud_muds,
    load_manifest,
    load_traffic,
)
from tract_eligibility import (
    DEFAULT_VINTAGE,
    calculate_section_30c_credit,
    load_tract_dataset,
)
from ui_theme import get_pydeck_tooltip_style, inject_accessible_theme

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

CACHE_TTL_SECONDS = 900
NREL_NEAREST_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1/nearest.json"
NREL_ALL_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1.json"

# Financial & Heuristic Utilization Constants
MIN_UTILIZATION_PCT = 5.0
MAX_UTILIZATION_PCT = 35.0
HOURS_PER_YEAR = 8760.0
DEFAULT_LOCAL_UTILITY_RATE_KWH = 0.15  # DLC / PJM commercial blended default ($/kWh)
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
    """
    Deterministic heuristic estimator mapping local PennDOT traffic, HUD MUD density,
    and charger gap signals to a bounded baseline port utilization percentage (5%–35%).

    Returns an editable planning estimate rather than an empirically calibrated forecast.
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
    """
    Calculate annual energy dispensed, revenue, utility + O&M expenses,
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
if not logger.handlers:
    _stderr_handler = logging.StreamHandler(sys.stderr)
    _stderr_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_stderr_handler)
logger.setLevel(logging.INFO)

warnings.filterwarnings("ignore")

CACHE_TTL_SECONDS = 3600
NREL_NEAREST_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1/nearest.json"
NREL_ALL_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1.json"


def _get_secret(key: str, default: str | None = None) -> str | None:
    """Safely read Streamlit secrets or environment variables without failing when secrets.toml is absent."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Streamlit secret lookup skipped for %s: %s", key, exc)
    return os.environ.get(key, default)
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return default


def _get_nrel_api_key() -> str | None:
    """Return configured NREL API key from st.secrets or environment, or None."""
    val = _get_secret("NREL_API_KEY")
    if val is None:
        return None
    cleaned = str(val).strip()
    return cleaned if cleaned else None


def _is_source_unavailable(status_dict: dict) -> bool:
    status_val = status_dict.get("status")
    if status_val == DataStatus.UNAVAILABLE.value:
        return True
    return status_dict.get("mode") in ("unavailable", "fallback")


def _get_nrel_api_key() -> str | None:
    """Return configured NREL API key from st.secrets or environment, or None."""
    raw_val = _get_secret("NREL_API_KEY")
    if raw_val is not None:
        cleaned = str(raw_val).strip()
        if cleaned:
            return cleaned
    return None


def _get_nrel_api_key() -> str | None:
    """Return configured NREL API key from st.secrets or environment, or None."""
    raw = _get_secret("NREL_API_KEY")
    if raw is not None:
        cleaned = str(raw).strip()
        if cleaned:
            return cleaned
    return None


def _format_provenance_badge(status: dict) -> str:
    mode = status.get("mode", "fallback")
    label = status.get("label", "Unknown")
    status_val = status.get("status")
    mode = status.get("mode", "unavailable")
    label = status.get("label", "Unavailable")
    rows = status.get("row_count", status.get("count", 0))
    refreshed_at = status.get("refreshed_at")
    date_suffix = f" · {str(refreshed_at)[:10]}" if refreshed_at else ""
    if status_val == DataStatus.LIVE.value or mode in ("live", "empirical"):
        return f"🟢 **{label}** ({rows:,} rows{date_suffix})"
    if status_val == DataStatus.DEGRADED.value or mode == "offline_fallback":
        return f"🟡 **{label}** ({rows:,} rows)"
    return f"🔴 **{label}** (unavailable)"




def _normalize_status(status: dict, *, fallback_source: str = "missing") -> dict:
    """Ensure provenance status dicts expose both schema conventions (mode/row_count and source/is_fallback/count)."""
    normalized = dict(status)
    mode = normalized.get("mode", "fallback")
    row_count = int(normalized.get("row_count", normalized.get("count", 0)) or 0)
    normalized["row_count"] = row_count
    normalized["count"] = row_count
    if "source" not in normalized:
        if mode == "live":
            normalized["source"] = "live"
        elif mode == "empirical":
            normalized["source"] = "bundled"
        elif mode == "offline_fallback":
            normalized["source"] = "bundled_fallback"
        else:
            normalized["source"] = fallback_source
    if "is_fallback" not in normalized:
        normalized["is_fallback"] = mode in ("fallback", "offline_fallback")
    if "detail" not in normalized:
        normalized["detail"] = normalized.get("warning") or normalized.get("label", "")
    return normalized


def _load_hud_muds(parquet_path="dlc_hud_muds.parquet", csv_path="dlc_hud_muds.csv"):
    """Load HUD multi-unit dwellings from Parquet (via LAT/LON) with GeoParquet/CSV fallback."""
def _default_dataset_status() -> dict:
    return {
        "manifest": {"available": False, "generated_at": None, "datasets": {}, "warning": None},
        "warnings": [],
        "tract_warnings": [],
        "tract_meta": {},
        "chargers": {
            "source": "missing",
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": "NREL Fast-Charging Network",
            "refreshed_at": None,
            "count": 0,
            "row_count": 0,
            "is_fallback": True,
            "detail": "Not loaded",
            "warning": None,
        },
        "transmission": {
            "source": "missing",
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": "High-Voltage Transmission Line Database",
            "refreshed_at": None,
            "count": 0,
            "row_count": 0,
            "is_fallback": True,
            "detail": "Not loaded",
            "warning": None,
        },
        "traffic": {
            "source": "missing",
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": "PennDOT Roadway Traffic Volumes",
            "refreshed_at": None,
            "count": 0,
            "row_count": 0,
            "is_fallback": True,
            "detail": "Not loaded",
            "warning": None,
        },
        "hud_muds": {
            "source": "missing",
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": "HUD Multi-Unit Dwelling Properties",
            "refreshed_at": None,
            "count": 0,
            "row_count": 0,
            "is_fallback": True,
            "detail": "Not loaded",
            "warning": None,
        },
    }
# ---------------------------------------------------------
# Grid Terminal CSS Styling
# ---------------------------------------------------------
st.set_page_config(layout="wide", page_title="EV Grid Command Terminal")

inject_accessible_theme()
inject_a11y_styles(theme="dark")

render_heading(
    "EV Grid Command & Empirical Analytics Terminal (DLC Footprint)", level=1, emoji="⚡"
)
kpi_live_region = mount_live_region("ev-kpi-status", politeness="polite")
roi_live_region = mount_live_region("ev-roi-status", politeness="polite")
alert_live_region = mount_live_region("ev-alert-status", politeness="assertive")

# ---------------------------------------------------------
# Sidebar Controls & Education
# ---------------------------------------------------------
render_heading("Visual Engine Modes", level=2, emoji="🕹️", sidebar=True)

visual_mode = st.sidebar.radio(
    "3D Telemetry Mapping Mode",
    ["Spatial Distance (Grid Deficit)", "Provable Transmission Stress Index"],
    help="Switch between physical distance deficit visualization and the real transmission line distance stress model.",
)

st.sidebar.markdown("---")
render_heading("Equity & Policy Filters", level=2, emoji="⚖️", sidebar=True)
j40_filter = st.sidebar.checkbox(
    "Isolate Justice40 DAC Sites",
    value=False,
    help="Filter the map to candidate sites located within Disadvantaged Communities.",
)

with st.sidebar.expander("Methodology & Critical Context", expanded=True):
    render_heading(
        "Map Features: Candidate Gas Stations & Active DCFC Hubs", level=3, visual_level="compact"
    )
    render_semantic_list(
        [
            "**Active DC Fast-Charging (DCFC) Hubs:** Existing operational charging anchors with a grid deficit of zero (shown as flat core markers with stroked coverage rings in the map legend).",
            "**Candidate Gas Station Conversion Sites:** Existing fuel stations evaluated for brownfield EV conversion, possessing paved lanes, canopies, and retail amenities (shown as height-scaled columns reflecting distance deficit or transmission stress).",
        ]
    )
def _enrich_status(status: dict, *, source_map: dict[str, str] | None = None) -> dict:
    """Ensure provenance status dicts expose both data_loader and legacy keys consistently."""
    enriched = dict(status)
    mode = enriched.get("mode", "fallback")
    default_source = (source_map or {}).get(
        mode,
        "live"
        if mode == "live"
        else ("bundled" if mode == "empirical" else ("bundled_fallback" if mode == "offline_fallback" else "missing")),
    )
    enriched.setdefault("source", default_source)
    enriched.setdefault("is_fallback", mode in ("fallback", "offline_fallback"))
    row_count = int(enriched.get("row_count", enriched.get("count", 0)))
    enriched["row_count"] = row_count
    enriched["count"] = row_count
    enriched.setdefault("detail", enriched.get("warning") or enriched.get("label", ""))
    return enriched


def _load_bundled_chargers(parquet_path="chargers.parquet"):
    """Load bundled offline DCFC snapshot from chargers.parquet."""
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
        chargers_gdf["station_name"] = (
            chargers_gdf["station_name"].fillna("DC Fast Charger")
            if "station_name" in chargers_gdf.columns
            else "DC Fast Charger"
        )
        chargers_gdf["ev_network"] = (
            chargers_gdf["ev_network"].fillna("Unknown Network")
            if "ev_network" in chargers_gdf.columns
            else "Unknown Network"
        )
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
                return gpd.GeoDataFrame(), f"No valid LAT/LON coordinates in {parquet_path}"
                return gpd.GeoDataFrame(), "No valid coordinates found in HUD Multi-Unit Dwelling dataset"
            mud_gdf = gpd.GeoDataFrame(
                mud_df,
                geometry=gpd.points_from_xy(mud_df["LON"], mud_df["LAT"]),
                crs="EPSG:4326",
            )
            return mud_gdf, f"Loaded {len(mud_gdf)} HUD MUD records from {parquet_path}"
        mud_gdf = gpd.read_parquet(parquet_path)
        if not mud_gdf.empty and mud_gdf.crs is None:
            mud_gdf = mud_gdf.set_crs("EPSG:4326")
        return mud_gdf, f"Loaded {len(mud_gdf)} HUD MUD records from {parquet_path}"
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
                return gpd.GeoDataFrame(), f"No valid LAT/LON coordinates in {csv_path}"
                return gpd.GeoDataFrame(), "No valid coordinates found in HUD Multi-Unit Dwelling dataset"
            mud_gdf = gpd.GeoDataFrame(
                mud_df,
                geometry=gpd.points_from_xy(mud_df["LON"], mud_df["LAT"]),
                crs="EPSG:4326",
            )
            return mud_gdf, f"Loaded {len(mud_gdf)} HUD MUD records from {csv_path}"
        except Exception as exc:
            return gpd.GeoDataFrame(), f"HUD MUD dataset unavailable ({type(exc).__name__})"


def _load_traffic(parquet_path="dlc_traffic.parquet", csv_path="dlc_traffic.csv"):
    """Load PennDOT traffic GeoParquet when geometry is present, else return empty GeoDataFrame."""
    try:
        traffic_gdf = gpd.read_parquet(parquet_path)
        if not traffic_gdf.empty and traffic_gdf.crs is None:
            traffic_gdf = traffic_gdf.set_crs("EPSG:4326")
        if not traffic_gdf.empty and traffic_gdf.geometry is not None and not traffic_gdf.geometry.isna().all():
            return traffic_gdf, f"Loaded {len(traffic_gdf)} PennDOT roadway segments from {parquet_path}"
        return gpd.GeoDataFrame(), f"Traffic geometry unavailable in {parquet_path}"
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
                    return traffic_gdf, f"Loaded {len(traffic_gdf)} PennDOT roadway segments from {csv_path}"
        except Exception:
            pass
        return gpd.GeoDataFrame(), f"Traffic geometry unavailable in {parquet_path}"
            return mud_gdf, f"Loaded {len(mud_gdf)} HUD Multi-Unit Dwelling records"
        except Exception as exc:
            return gpd.GeoDataFrame(), f"HUD Multi-Unit Dwelling dataset unavailable ({type(exc).__name__})"
    render_heading("Why a 2.0 Mile Threshold?", level=3, visual_level="compact")
    render_semantic_list(
        [
            "In urban topologies like Allegheny County, a 2-mile spatial gap is a structural barrier. For the 30%+ of residents in multi-unit dwellings (MUDs) who cannot charge at home, driving over 2 miles is infeasible.",
        ]
    )

    render_heading("Grid Thermal Limits & Make-Ready Upgrades", level=3, visual_level="compact")
    render_semantic_list(
        [
            "A 4-port 150kW DCFC station demands 600kW of instantaneous power. Feeding this through older commercial infrastructure causes thermal overload. Sites classified as **Critical Transmission Constraint** require utility Make-Ready upgrades.",
        ]
    )

    render_heading(
        "Justice40 & IRS Section 30C Tract Verification", level=3, visual_level="compact"
    )
    render_semantic_list(
        [
            "**Justice40 Disadvantaged Communities (CEJST v1.0, Nov 2022):** Candidate sites are spatially joined via GeoPandas point-in-polygon against official 2020 Census Tracts mapped to CEJST v1.0 designations (`is_j40_dac`).",
            "**IRS Section 30C Eligible Tracts (IRS Notice 2024-20 / ANL 30C Portal, 2020 Tracts):** Evaluated independently (`is_30c_eligible`) for Low-Income Community (NMTC) or Non-Urban tract criteria.",
            "**No Synthetic Fallbacks:** If tract boundaries are missing or a site falls outside verified coverage, eligibility is marked *Unverified* and Section 30C credit estimates are forced to `$0`.",
        ]
    )
def _load_hud_muds(parquet_path="dlc_hud_muds.parquet", csv_path="dlc_hud_muds.csv"):
    """Load HUD multi-unit dwellings from Parquet (via LAT/LON) with GeoParquet/CSV fallback."""
    try:
        mud_df = pd.read_parquet(parquet_path)
        if "LAT" in mud_df.columns and "LON" in mud_df.columns:
            mud_df = mud_df.copy()
            mud_df["LAT"] = pd.to_numeric(mud_df["LAT"], errors="coerce")
            mud_df["LON"] = pd.to_numeric(mud_df["LON"], errors="coerce")
            mud_df = mud_df.dropna(subset=["LAT", "LON"])
            if mud_df.empty:
                return gpd.GeoDataFrame(), f"No valid LAT/LON coordinates in {parquet_path}"
            mud_gdf = gpd.GeoDataFrame(
                mud_df,
                geometry=gpd.points_from_xy(mud_df["LON"], mud_df["LAT"]),
                crs="EPSG:4326",
            )
            return mud_gdf, f"Loaded {len(mud_gdf)} HUD MUD records from {parquet_path}"
        mud_gdf = gpd.read_parquet(parquet_path)
        if not mud_gdf.empty and mud_gdf.crs is None:
            mud_gdf = mud_gdf.set_crs("EPSG:4326")
        return mud_gdf, f"Loaded {len(mud_gdf)} HUD MUD records from {parquet_path}"
    except Exception:
        try:
            mud_df = pd.read_csv(csv_path)
            mud_df = mud_df.copy()
            mud_df["LAT"] = pd.to_numeric(mud_df["LAT"], errors="coerce")
            mud_df["LON"] = pd.to_numeric(mud_df["LON"], errors="coerce")
            mud_df = mud_df.dropna(subset=["LAT", "LON"])
            if mud_df.empty:
                return gpd.GeoDataFrame(), f"No valid LAT/LON coordinates in {csv_path}"
            mud_gdf = gpd.GeoDataFrame(
                mud_df,
                geometry=gpd.points_from_xy(mud_df["LON"], mud_df["LAT"]),
                crs="EPSG:4326",
            )
            return mud_gdf, f"Loaded {len(mud_gdf)} HUD MUD records from {csv_path}"
        except Exception as exc:
            return gpd.GeoDataFrame(), f"HUD MUD dataset unavailable ({type(exc).__name__})"


def _load_traffic(parquet_path="dlc_traffic.parquet", csv_path="dlc_traffic.csv"):
    """Load PennDOT traffic GeoParquet when geometry is present, else return empty GeoDataFrame."""
    try:
        traffic_gdf = gpd.read_parquet(parquet_path)
        if not traffic_gdf.empty and traffic_gdf.crs is None:
            traffic_gdf = traffic_gdf.set_crs("EPSG:4326")
        if not traffic_gdf.empty and traffic_gdf.geometry is not None and not traffic_gdf.geometry.isna().all():
            return traffic_gdf, f"Loaded {len(traffic_gdf)} PennDOT roadway segments from {parquet_path}"
        return gpd.GeoDataFrame(), f"Traffic geometry unavailable in {parquet_path}"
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
                    return traffic_gdf, f"Loaded {len(traffic_gdf)} PennDOT roadway segments from {csv_path}"
        except Exception:
            pass
        return gpd.GeoDataFrame(), f"Traffic geometry unavailable in {parquet_path}"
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
    render_heading("Empirical Data Integration & Live Provenance", level=3, visual_level="compact")
    render_semantic_list(
        [
            "**PennDOT AADT (`dlc_traffic.parquet`):** Spatially joins verified traffic volume (`CUR_AADT`) and truck percentages (`TRK_PCT`) across Allegheny and Beaver counties.",
            "**HUD MUD Density (`dlc_hud_muds.parquet`):** Links multi-unit dwelling unit counts (`TOTAL_UNIT_COUNT`) to evaluate apartment charging demand.",
            "**NREL/NLR DCFC Network (`chargers.parquet` fallback):** Queries live PA DCFC hubs with automatic fallback to the bundled offline snapshot when unreachable.",
            "**Supabase PostGIS Transmission:** Calculates physical distances to high-voltage transmission lines.",
            "**Section 30C Planning Estimates:** Credit calculations are planning estimates based on published IRS census-tract guidance (`IRS Notice 2024-20`) and do **not** constitute formal tax or legal advice.",
        ]
    )
    provenance_sidebar_placeholder = st.empty()

st.sidebar.markdown("---")
render_heading("Spatial Parameters", level=2, emoji="📐", sidebar=True)
show_arcs = st.sidebar.checkbox("Render Kinetic Deficit Arcs", value=True)
camera_pitch = st.sidebar.slider("Camera Pitch", min_value=30, max_value=60, value=52, step=1)
camera_bearing = st.sidebar.slider(
    "Camera Rotation", min_value=-180, max_value=180, value=-22, step=2
)

def _load_hud_muds(parquet_path="dlc_hud_muds.parquet", csv_path="dlc_hud_muds.csv"):
    """Load HUD multi-unit dwellings from Parquet (via LAT/LON) with CSV fallback."""
    mud_gdf, status = load_hud_muds(parquet_path)
    if not mud_gdf.empty:
        return mud_gdf, status.get("detail", f"Loaded {len(mud_gdf)} HUD MUD records from {parquet_path}")
    try:
        mud_df = pd.read_csv(csv_path)
        mud_df = mud_df.copy()
        mud_df["LAT"] = pd.to_numeric(mud_df["LAT"], errors="coerce")
        mud_df["LON"] = pd.to_numeric(mud_df["LON"], errors="coerce")
        mud_df = mud_df.dropna(subset=["LAT", "LON"])
        if mud_df.empty:
            return gpd.GeoDataFrame(), f"No valid LAT/LON coordinates in {csv_path}"
        mud_gdf = gpd.GeoDataFrame(
            mud_df,
            geometry=gpd.points_from_xy(mud_df["LON"], mud_df["LAT"]),
            crs="EPSG:4326",
        )
        return mud_gdf, f"Loaded {len(mud_gdf)} HUD MUD records from {csv_path}"
    except Exception:
        return gpd.GeoDataFrame(), status.get("detail", "HUD MUD dataset unavailable")


def _load_traffic(parquet_path="dlc_traffic.parquet", csv_path="dlc_traffic.csv"):
    """Load PennDOT traffic GeoParquet when geometry is present, else return empty GeoDataFrame."""
    traffic_gdf, status = load_traffic(parquet_path)
    if not traffic_gdf.empty:
        return traffic_gdf, status.get("detail", f"Loaded {len(traffic_gdf)} PennDOT roadway segments")
    try:
        secret_val = st.secrets.get("NREL_API_KEY")
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Streamlit secret lookup skipped for NREL_API_KEY: %s", exc)
        secret_val = None
        traffic_df = pd.read_csv(csv_path)
        if "geometry" in traffic_df.columns:
            traffic_gdf = gpd.GeoDataFrame(
                traffic_df,
                geometry=traffic_df["geometry"].apply(wkt.loads),
                crs="EPSG:4326",
            )
            if not traffic_gdf.empty:
                return traffic_gdf, f"Loaded {len(traffic_gdf)} PennDOT roadway segments from {csv_path}"
    except Exception:
        pass
    return gpd.GeoDataFrame(), status.get("detail", f"Traffic geometry unavailable in {parquet_path}")


def format_traffic_display(selected_site, traffic_status):
    """Format AADT and truck mix display strings for the site dossier."""
    is_fallback = traffic_status.get("is_fallback", traffic_status.get("mode") != "empirical")
    aadt_val = selected_site.get("aadt_index") if selected_site else None
    trk_val = selected_site.get("trk_pct") if selected_site else None

    if is_fallback or aadt_val is None or pd.isna(aadt_val):
        aadt_text = "N/A (Traffic geometry unavailable)"
    else:
        aadt_text = f"{int(aadt_val):,} vehicles/day"

    if is_fallback or trk_val is None or pd.isna(trk_val):
        trk_text = "N/A (Traffic geometry unavailable)"

    if is_fallback or trk_val is None or pd.isna(trk_val):
        trk_text = "N/A (Traffic geometry unavailable)"
    is_unavailable = _is_source_unavailable(traffic_status) or traffic_status.get("is_fallback", False)
    aadt_val = selected_site.get("aadt_index") if selected_site else None
    trk_val = selected_site.get("trk_pct") if selected_site else None

    return aadt_text, trk_text
    return None
    if is_unavailable or aadt_val is None or pd.isna(aadt_val):
        aadt_text = "Unavailable (Traffic geometry unavailable)"
    else:
        aadt_text = f"{int(aadt_val):,} vehicles/day"

    if is_unavailable or trk_val is None or pd.isna(trk_val):
        trk_text = "Unavailable (Traffic geometry unavailable)"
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
def _default_unavailable_status(source_name: str) -> dict:
    return DataEnvelope(
        status=DataStatus.UNAVAILABLE,
        data=None,
        message=f"{source_name} is currently unavailable.",
        source="missing",
        mode="unavailable",
        label="Unavailable",
        source_name=source_name,
        refreshed_at=None,
        row_count=0,
        warning=None,
    ).to_status_dict()


def _load_transmission_envelope() -> DataEnvelope[tuple[gpd.GeoDataFrame, pd.DataFrame]]:
    """Query Supabase PostGIS for transmission lines and wrap result in a typed DataEnvelope."""
    empty_gdf = gpd.GeoDataFrame(columns=["voltage", "geometry"], crs="EPSG:4326")
    empty_df = pd.DataFrame()
    redacted_msg = (
        "Transmission line data is temporarily unavailable. "
        "Transmission distance and stress metrics will display as Unavailable."
    )
    db_url = _get_secret("DATABASE_URL")
    if not db_url:
        logger.warning("Supabase transmission query failed: database URL not configured")
        return DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=(empty_gdf, empty_df),
            message=redacted_msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name="Supabase PostGIS Transmission Lines",
            refreshed_at=None,
            row_count=0,
            warning=redacted_msg,
        )

    try:
        conn = psycopg2.connect(db_url, connect_timeout=5)
        try:
            trans_query = """
            SELECT COALESCE("VOLTAGE", 0) AS voltage,
                   ST_AsGeoJSON(ST_Intersection(geometry, ST_MakeEnvelope(-81.0, 39.8, -79.0, 41.5, 4326))) AS geojson
            FROM transmission_lines
            WHERE ST_Intersects(geometry, ST_MakeEnvelope(-81.0, 39.8, -79.0, 41.5, 4326));
            """
            cur = conn.cursor()
            try:
                cur.execute(trans_query)
                rows = cur.fetchall()
            finally:
                cur.close()
        finally:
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
            def get_voltage_color(val):
                if val >= 500:
                    return [255, 107, 158, 240]
                if val >= 230:
                    return [245, 166, 35, 235]
                return [86, 180, 233, 230]

            def get_voltage_width(val):
                if val >= 500:
                    return 7.0
                if val >= 230:
                    return 4.5
                return 2.5

            trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
            trans_df["width"] = trans_df["voltage"].apply(get_voltage_width)

        if trans_geoms:
            transmission_gdf = gpd.GeoDataFrame({"voltage": voltages}, geometry=trans_geoms, crs="EPSG:4326")
            return DataEnvelope(
                status=DataStatus.LIVE,
                data=(transmission_gdf, trans_df),
                message="Live PostGIS transmission line geometries.",
                source="live",
                mode="live",
                label="PostGIS Live",
                source_name="Supabase PostGIS Transmission Lines",
                refreshed_at=None,
                row_count=int(len(transmission_gdf)),
                warning=None,
            )

        empty_msg = "Supabase PostGIS returned zero transmission lines; transmission stress metrics are Unavailable."
        return DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=(empty_gdf, empty_df),
            message=empty_msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name="Supabase PostGIS Transmission Lines",
            refreshed_at=None,
            row_count=0,
            warning=empty_msg,
        )
    except Exception:
        logger.warning("Supabase transmission query failed", exc_info=True)
        return DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=(empty_gdf, empty_df),
            message=redacted_msg,
            source="missing",
            mode="unavailable",
            label="Unavailable",
            source_name="Supabase PostGIS Transmission Lines",
            refreshed_at=None,
            row_count=0,
            warning=redacted_msg,
        )


@st.cache_data(ttl=3600)
def load_data():
    manifest = load_manifest("data_manifest.json")
    provenance = {
        "manifest": manifest,
        "warnings": [],
        "chargers": _default_unavailable_status("NREL AFDC DCFC Network"),
        "transmission": _default_unavailable_status("Supabase PostGIS Transmission Lines"),
        "traffic": _default_unavailable_status("PennDOT Roadway Traffic Volumes"),
        "hud_muds": _default_unavailable_status("HUD Multifamily Assisted Properties"),
    }
    if manifest.get("warning"):
        provenance["warnings"].append(manifest["warning"])

    try:
        county_boundaries = gpd.read_parquet("county_boundaries.parquet")
        if county_boundaries.crs is None:
            county_boundaries = county_boundaries.set_crs("EPSG:4326")
    except Exception:
        logger.error("Failed to load county boundaries dataset", exc_info=True)
        msg = "Unable to load county boundary data. Please try again later."
        provenance["error"] = msg
        provenance["fatal_error"] = msg
        dataset_status["error"] = msg
        dataset_status["fatal_error"] = msg
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), dataset_status

        provenance["fatal_error"] = "Unable to load county boundary data. Please try again later."
        msg = "Unable to load county boundary data. Click Retry Data Load to try again."
        provenance["fatal_error"] = msg
        provenance["error"] = msg
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), provenance

    try:
        gas_stations_gdf = gpd.read_parquet("gas_stations.parquet")
        if gas_stations_gdf.crs is None:
            gas_stations_gdf = gas_stations_gdf.set_crs("EPSG:4326")
    except Exception:
        logger.error("Failed to load gas stations dataset", exc_info=True)
        msg = "Unable to load candidate site data. Please try again later."
        provenance["error"] = msg
        provenance["fatal_error"] = msg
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
                "source": "missing",
                "mode": "fallback",
                "label": "Fallback Constant",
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
        "Using default transmission distance estimates."
    )
        provenance["fatal_error"] = "Unable to load candidate site data. Please try again later."
        msg = "Unable to load candidate site data. Click Retry Data Load to try again."
        provenance["fatal_error"] = msg
        provenance["error"] = msg
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), provenance

    # 1. Fetch NREL Chargers with automatic bundled chargers.parquet offline fallback
    api_key = _get_nrel_api_key()
    nlr_url, nlr_params = build_nrel_request(api_key or "", county_boundaries)
    nlr_params.pop("api_key", None)
    session = requests.Session()
    session.trust_env = False
    http_session = requests.Session()
    http_session.trust_env = False
    local_chargers_gdf, chargers_status = load_chargers(
        county_boundaries=county_boundaries,
        api_key=api_key,
        fallback_path="chargers.parquet",
        manifest=manifest,
        session=session,
        session=http_session,
        nlr_url=nlr_url,
        nlr_params=nlr_params,
        nlr_headers={"X-Api-Key": api_key} if api_key else None,
    )
    provenance["chargers"] = _normalize_status(chargers_status)
    if provenance["chargers"].get("warning"):
        provenance["warnings"].append(provenance["chargers"]["warning"])
    provenance["chargers"] = _enrich_status(chargers_status)
    if chargers_status.get("warning"):
        provenance["warnings"].append(chargers_status["warning"])

    # 2. Query Supabase PostGIS for Real Transmission Lines
    trans_df = pd.DataFrame()
    transmission_gdf = gpd.GeoDataFrame(columns=["voltage", "geometry"], crs="EPSG:4326")
    db_url = _get_secret("DATABASE_URL")
    if not db_url:
        logger.warning("Supabase transmission query failed: database URL not configured")
        provenance["transmission"] = _normalize_status(
        provenance["transmission"] = _enrich_status(
            {
                "mode": "fallback",
                "label": "Fallback Constant",
                "source_name": "Supabase PostGIS Transmission Lines",
                "refreshed_at": None,
                "row_count": 0,
                "warning": "Transmission line data is temporarily unavailable. Using default transmission distance estimates.",
            }
        )
        provenance["warnings"].append(provenance["transmission"]["warning"])
        dataset_status["transmission"] = {
            "source": "missing",
            "mode": "fallback",
            "label": "Fallback Constant",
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
                                if len(pt) >= 2
                                and -81.0 <= pt[0] <= -79.0
                                and 39.8 <= pt[1] <= 41.5
                                if len(pt) >= 2 and -81.0 <= pt[0] <= -79.0 and 39.8 <= pt[1] <= 41.5
                            ]
                            if len(clean_coords) >= 2:
                                paths.append({"path": clean_coords, "voltage": v})
                        elif geom_dict.get("type") == "MultiLineString":
                            for line_coords in coords:
                                clean_line_coords = [
                                    [pt[0], pt[1]]
                                    for pt in line_coords
                                    if len(pt) >= 2
                                    and -81.0 <= pt[0] <= -79.0
                                    and 39.8 <= pt[1] <= 41.5
                                    if len(pt) >= 2 and -81.0 <= pt[0] <= -79.0 and 39.8 <= pt[1] <= 41.5
                                ]
                                if len(clean_line_coords) >= 2:
                                    paths.append({"path": clean_line_coords, "voltage": v})

            trans_df = pd.DataFrame(paths)
            if not trans_df.empty:

                def get_voltage_color(val):
                    if val >= 500:
                        return [255, 107, 158, 240]
                    elif val >= 230:
                        return [245, 166, 35, 235]
                    else:
                        return [86, 180, 233, 230]
                    if val >= 230:
                        return [245, 166, 35, 235]
                    return [86, 180, 233, 230]

                def get_voltage_width(val):
                    if val >= 500:
                        return 7.0
                    elif val >= 230:
                        return 4.5
                    else:
                        return 2.5
                    if val >= 230:
                        return 4.5
                    return 2.5

                trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
                trans_df["width"] = trans_df["voltage"].apply(get_voltage_width)

            if trans_geoms:
                transmission_gdf = gpd.GeoDataFrame(
                    {"voltage": voltages}, geometry=trans_geoms, crs="EPSG:4326"
                )
                provenance["transmission"] = _normalize_status(
                provenance["transmission"] = {
                provenance["transmission"] = _enrich_status(
                    {
                        "mode": "live",
                        "label": "PostGIS Live",
                        "source_name": "Supabase PostGIS Transmission Lines",
                        "refreshed_at": None,
                        "row_count": int(len(transmission_gdf)),
                        "warning": None,
                    }
                )
            else:
                provenance["transmission"] = _normalize_status(
                    {
                        "mode": "fallback",
                        "label": "Fallback Constant",
                        "source_name": "Supabase PostGIS Transmission Lines",
                        "refreshed_at": None,
                        "row_count": 0,
                        "warning": "Supabase PostGIS returned zero transmission lines; using fallback 1.5-mile gap.",
                    }
                )
                provenance["warnings"].append(provenance["transmission"]["warning"])
        except Exception:
            logger.warning("Supabase transmission query failed", exc_info=True)
            provenance["transmission"] = _normalize_status(
                {
            else:
                provenance["transmission"] = _enrich_status(
                    {
                        "mode": "fallback",
                        "label": "Fallback Constant",
                        "source_name": "Supabase PostGIS Transmission Lines",
                        "refreshed_at": None,
                        "row_count": 0,
                        "warning": "Supabase PostGIS returned zero transmission lines; using fallback 1.5-mile gap.",
                    }
                )
                provenance["warnings"].append(provenance["transmission"]["warning"])
        except Exception:
            logger.warning("Supabase transmission query failed", exc_info=True)
            provenance["transmission"] = _enrich_status(
                {
                dataset_status["transmission"] = {
                    "source": "live",
                    "mode": "live",
                    "label": "Live Transmission Database",
                    "source_name": "High-Voltage Transmission Line Database",
                    "refreshed_at": None,
                    "row_count": len(transmission_gdf),
                    "count": int(len(transmission_gdf)),
                    "row_count": int(len(transmission_gdf)),
                    "is_fallback": False,
                    "detail": "Live transmission corridor geometries",
                    "warning": None,
                }
            else:
                dataset_status["transmission"] = {
                    "source": "missing",
                    "mode": "fallback",
                    "label": "Fallback Constant",
                    "source_name": "High-Voltage Transmission Line Database",
                    "refreshed_at": None,
                    "count": 0,
                    "row_count": 0,
                    "warning": "Transmission line data is temporarily unavailable. Using default transmission distance estimates.",
                }
            )
                    "is_fallback": True,
                    "detail": redacted_trans_warning,
                    "warning": redacted_trans_warning,
                }
                dataset_status["warnings"].append(redacted_trans_warning)
        except Exception:
            logger.warning("Supabase transmission query failed", exc_info=True)
            dataset_status["transmission"] = {
                "source": "missing",
                "mode": "fallback",
                "label": "Fallback Constant",
                "source_name": "High-Voltage Transmission Line Database",
                "refreshed_at": None,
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
            "Using fallback defaults rather than empirical roadway measurements."
        )
        dataset_status["traffic"] = {
            "source": "missing",
            "mode": "fallback",
            "label": "Fallback Constant",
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
            "source": "missing",
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": hud_meta.get("source_name", "HUD Multi-Unit Dwelling Properties"),
            "refreshed_at": hud_meta.get("refreshed_at"),
            "count": 0,
            "row_count": 0,
            "is_fallback": True,
            "detail": mud_detail,
            "warning": mud_detail,
        }
        dataset_status["warnings"].append(mud_detail)
                "warning": "Transmission line data is temporarily unavailable. Using default transmission distance estimates.",
            }
            provenance["warnings"].append(provenance["transmission"]["warning"])

    # 3. Load PennDOT Traffic & HUD MUD Datasets with Explicit Provenance Flags
    trans_envelope = _load_transmission_envelope()
    transmission_gdf, trans_df = trans_envelope.data
    trans_status = trans_envelope.to_status_dict()
    provenance["transmission"] = trans_status
    if trans_status.get("warning"):
        provenance["warnings"].append(trans_status["warning"])

    # 3. Load PennDOT Traffic & HUD MUD Datasets with Explicit Status Envelopes
    traffic_gdf, traffic_status = load_traffic("dlc_traffic.parquet", manifest=manifest)
    provenance["traffic"] = _normalize_status(traffic_status)
    if provenance["traffic"].get("warning"):
        provenance["warnings"].append(provenance["traffic"]["warning"])

    mud_gdf, mud_status = load_hud_muds("dlc_hud_muds.parquet", manifest=manifest)
    provenance["hud_muds"] = _normalize_status(mud_status)
    if provenance["hud_muds"].get("warning"):
        provenance["warnings"].append(provenance["hud_muds"]["warning"])
    provenance["traffic"] = _enrich_status(traffic_status)
    if traffic_status.get("warning"):
        provenance["warnings"].append(traffic_status["warning"])

    mud_gdf, mud_status = load_hud_muds("dlc_hud_muds.parquet", manifest=manifest)
    provenance["hud_muds"] = _enrich_status(mud_status)
    if mud_status.get("warning"):
        provenance["warnings"].append(mud_status["warning"])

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

    for warning_msg in dataset_status.get("tract_warnings", []):
        st.warning(f"⚠️ **Census-Tract Verification Warning:** {warning_msg}")

    chargers_status = dataset_status["chargers"]
    hud_status = dataset_status["hud_muds"]
    traffic_status = dataset_status["traffic"]
    trans_status = dataset_status["transmission"]
    manifest_meta = dataset_status.get("manifest", {})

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

    for warn_msg in dataset_status.get("warnings", []):
        st.sidebar.warning(warn_msg)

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

    if j40_filter and not candidate_df.empty:
        candidate_df = candidate_df[candidate_df["is_j40_dac"] == True]  # noqa: E712

    # ---------------------------------------------------------
    # Unified Mode Scoring & Styling
    # ---------------------------------------------------------
    is_stress_mode = visual_mode == MODE_STRESS_INDEX

    if is_stress_mode:
        if trans_status["is_fallback"]:
            st.markdown(
                f"Extruding candidate sites by **Grid Stress Index (0-100)** using the "
                f"{BASELINE_REGION_LOAD_PCT:.1f}% documented baseline regional load and fallback transmission distance."
            )
        else:
            st.markdown(
                f"Extruding candidate sites by **Grid Stress Index (0-100)** combining the "
                f"{BASELINE_REGION_LOAD_PCT:.1f}% baseline regional load with measured transmission line distance."
            )
        if not candidate_df.empty:
            candidate_df = candidate_df.copy()
            candidate_df["elevation"] = (candidate_df["real_grid_stress"] * 4.0).clip(40, 400)

            def _apply_stress_tier(row):
                tier = classify_stress_tier(row["real_grid_stress"], row["trans_dist_miles"])
                return pd.Series([tier.status, tier.insight, tier.pillar_color, tier.arc_color])

            candidate_df[["status", "insight", "pillar_color", "arc_color"]] = candidate_df.apply(
                _apply_stress_tier, axis=1
            )
        metric_label = KPI_CRITICAL_STRESS_SITES
        metric_val = (
            int((candidate_df["real_grid_stress"] >= STRESS_CRITICAL_THRESHOLD).sum())
            if not candidate_df.empty
            else 0
        )
    else:
        st.markdown(
            "Extruding candidate conversion sites into **height-scaled columns** based on "
            "distance to the nearest active fast-charging hub."
        )
        if not candidate_df.empty:
            candidate_df = candidate_df.copy()
            candidate_df["elevation"] = (candidate_df["dist_miles"] * 80.0).clip(40, 400)

            def _apply_distance_tier(row):
                tier = classify_distance_tier(row["dist_miles"])
                return pd.Series([tier.status, tier.insight, tier.pillar_color, tier.arc_color])

            candidate_df[["status", "insight", "pillar_color", "arc_color"]] = candidate_df.apply(
                _apply_distance_tier, axis=1
            )
        metric_label = KPI_EV_DESERT_SITES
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
    avg_aadt_val = int(valid_aadt.mean()) if not valid_aadt.empty else 0

    col1.metric("Total Candidate Sites", f"{len(candidate_df):,}")
    col2.metric(metric_label, f"{metric_val:,}", delta_color="inverse")
    col3.metric(
        KPI_AVG_STRESS_INDEX if is_stress_mode else KPI_AVG_CHARGER_DISTANCE,
        (
            format_stress_index(candidate_df["real_grid_stress"].mean())
            if (is_stress_mode and not candidate_df.empty)
            else ("N/A" if candidate_df.empty else f"{format_distance(candidate_df['dist_miles'].mean())} mi")
        ),
    )
    col4.metric("Justice40 / IRS 30C Sites", f"{j40_eligible_count:,} / {irs_30c_eligible_count:,}")

    if traffic_status["is_fallback"]:
        col5.metric(
            KPI_AVG_TRAFFIC_FALLBACK,
            f"{avg_aadt_val:,}" if not valid_aadt.empty else "N/A",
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
            f"{avg_aadt_val:,}" if not valid_aadt.empty else "N/A",
            delta=aadt_delta,
            delta_color="off",
        )

    st.caption(
        f"Data Provenance — Traffic: **{traffic_status.get('label')}** | "
        f"HUD Multi-Unit Dwellings: **{hud_status.get('label')}** | "
        f"Chargers: **{chargers_status.get('label')}** | "
        f"Transmission: **{trans_status.get('label')}**"
    )

    if candidate_df.empty:
        alert_live_region.announce("No candidate sites match the current filter settings.")
        kpi_live_region.clear()
    else:
        alert_live_region.clear()
        j40_note = ", Justice40 filter active" if j40_filter else ""
        kpi_live_region.announce(
            f"KPI summary updated ({visual_mode}{j40_note}): "
            f"{len(candidate_df):,} candidate sites, {metric_val:,} {metric_label.lower()}, "
            f"{j40_eligible_count:,} Justice40 sites, {irs_30c_eligible_count:,} IRS 30C eligible, "
            f"average daily traffic {avg_aadt_val:,} vehicles per day."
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
    return candidate_df, chargers_final_df, trans_df, provenance


def render_app():
    # ---------------------------------------------------------
    # Grid Terminal Accessible Dark Theme & Layout
    # ---------------------------------------------------------
    st.set_page_config(layout="wide", page_title="EV Grid Command Terminal")

    inject_accessible_theme()
    inject_a11y_styles(theme="dark")

    render_heading("EV Grid Command & Empirical Analytics Terminal (DLC Footprint)", level=1, emoji="⚡")
    kpi_live_region = mount_live_region("ev-kpi-status", politeness="polite")
    roi_live_region = mount_live_region("ev-roi-status", politeness="polite")
    alert_live_region = mount_live_region("ev-alert-status", politeness="assertive")

    # ---------------------------------------------------------
    # Sidebar Controls & Education
    # ---------------------------------------------------------
    render_heading("Visual Engine Modes", level=2, emoji="🕹️", sidebar=True)

    visual_mode = st.sidebar.radio(
        "3D Telemetry Mapping Mode",
        ["Spatial Distance (Grid Deficit)", "Provable Transmission Stress Index"],
        help="Switch between physical distance deficit visualization and the real transmission line distance stress model.",
    )

    st.sidebar.markdown("---")
    render_heading("Equity & Policy Filters", level=2, emoji="⚖️", sidebar=True)
    j40_filter = st.sidebar.checkbox(
        "Isolate Justice40 DAC Sites",
        value=False,
        help="Filter the map to candidate sites located within Disadvantaged Communities.",
    )


def render_app():
    # ---------------------------------------------------------
    # Grid Terminal CSS Styling
    # ---------------------------------------------------------
    st.set_page_config(layout="wide", page_title="EV Grid Command Terminal")

def _clear_j40_filter():
    st.session_state["j40_filter"] = False


def _retry_data_load():
    load_data.clear()
    st.cache_data.clear()


# ---------------------------------------------------------
# Grid Terminal CSS Styling
# ---------------------------------------------------------
st.set_page_config(layout="wide", page_title="EV Grid Command Terminal")

inject_accessible_theme()
inject_a11y_styles(theme="dark")

render_heading("EV Grid Command & Empirical Analytics Terminal (DLC Footprint)", level=1, emoji="⚡")
kpi_live_region = mount_live_region("ev-kpi-status", politeness="polite")
roi_live_region = mount_live_region("ev-roi-status", politeness="polite")
alert_live_region = mount_live_region("ev-alert-status", politeness="assertive")

# ---------------------------------------------------------
# Sidebar Controls & Education
# ---------------------------------------------------------
render_heading("Visual Engine Modes", level=2, emoji="🕹️", sidebar=True)

visual_mode = st.sidebar.radio(
    "3D Telemetry Mapping Mode",
    ["Spatial Distance (Grid Deficit)", "Provable Transmission Stress Index"],
    help="Switch between physical distance deficit visualization and the real transmission line distance stress model.",
)

st.sidebar.markdown("---")
render_heading("Equity & Policy Filters", level=2, emoji="⚖️", sidebar=True)
j40_filter = st.sidebar.checkbox(
    "Isolate Justice40 DAC Sites",
    value=False,
    key="j40_filter",
    help="Filter the map to candidate sites located within Disadvantaged Communities.",
)

with st.sidebar.expander("Methodology & Critical Context", expanded=True):
    render_heading("Map Features: Candidate Gas Stations & Active DCFC Hubs", level=3, visual_level="compact")
    render_semantic_list([
        "**Active DC Fast-Charging (DCFC) Hubs:** Existing operational charging anchors with a grid deficit of zero (shown as flat core markers with stroked coverage rings in the map legend).",
        "**Candidate Gas Station Conversion Sites:** Existing fuel stations evaluated for brownfield EV conversion, possessing paved lanes, canopies, and retail amenities (shown as height-scaled columns reflecting distance deficit or transmission stress).",
    ])

    render_heading("Why a 2.0 Mile Threshold?", level=3, visual_level="compact")
    render_semantic_list([
        "In urban topologies like Allegheny County, a 2-mile spatial gap is a structural barrier. For the 30%+ of residents in multi-unit dwellings (MUDs) who cannot charge at home, driving over 2 miles is infeasible.",
    ])

    render_heading("Grid Thermal Limits & Make-Ready Upgrades", level=3, visual_level="compact")
    render_semantic_list([
        "A 4-port 150kW DCFC station demands 600kW of instantaneous power. Feeding this through older commercial infrastructure causes thermal overload. Sites classified as **Critical Transmission Constraint** require utility Make-Ready upgrades.",
    ])

    render_heading("Justice40 & IRS Section 30C Tract Verification", level=3, visual_level="compact")
    render_semantic_list([
        "**Justice40 Disadvantaged Communities (CEJST v1.0, Nov 2022):** Candidate sites are spatially joined via GeoPandas point-in-polygon against official 2020 Census Tracts mapped to CEJST v1.0 designations (`is_j40_dac`).",
        "**IRS Section 30C Eligible Tracts (IRS Notice 2024-20 / ANL 30C Portal, 2020 Tracts):** Evaluated independently (`is_30c_eligible`) for Low-Income Community (NMTC) or Non-Urban tract criteria.",
        "**No Synthetic Fallbacks:** If tract boundaries are missing or a site falls outside verified coverage, eligibility is marked *Unverified* and Section 30C credit estimates are forced to `$0`.",
    ])

    render_heading("Empirical Data Integration & Live Provenance", level=3, visual_level="compact")
    render_semantic_list([
        "**PennDOT AADT (`dlc_traffic.parquet`):** Spatially joins verified traffic volume (`CUR_AADT`) and truck percentages (`TRK_PCT`) across Allegheny and Beaver counties; renders *Unavailable* if missing.",
        "**HUD MUD Density (`dlc_hud_muds.parquet`):** Links multi-unit dwelling unit counts (`TOTAL_UNIT_COUNT`) to evaluate apartment charging demand; renders *Unavailable* if missing.",
        "**NREL/NLR DCFC Network (`chargers.parquet` fallback):** Queries live PA DCFC hubs with automatic fallback to the bundled offline snapshot when unreachable.",
        "**Supabase PostGIS Transmission:** Calculates physical distances to high-voltage transmission lines; marks transmission stress incomplete when offline.",
        "**Section 30C Planning Estimates:** Credit calculations are planning estimates based on published IRS census-tract guidance (`IRS Notice 2024-20`) and do **not** constitute formal tax or legal advice.",
    ])
    provenance_sidebar_placeholder = st.empty()

st.sidebar.markdown("---")
render_heading("Spatial Parameters", level=2, emoji="📐", sidebar=True)
show_arcs = st.sidebar.checkbox("Render Kinetic Deficit Arcs", value=True)
camera_pitch = st.sidebar.slider("Camera Pitch", min_value=30, max_value=60, value=52, step=1)
camera_bearing = st.sidebar.slider("Camera Rotation", min_value=-180, max_value=180, value=-22, step=2)


with st.spinner(
    "Loading empirical PennDOT traffic data, HUD MUD records, verified census tracts, and Supabase grid telemetry..."
):
# ---------------------------------------------------------
# Load Datasets & Render Status Banners
# ---------------------------------------------------------
with st.spinner("Loading empirical PennDOT traffic data, HUD MUD records, verified census tracts, and Supabase grid telemetry..."):
    candidate_df, chargers_df, trans_df, provenance = load_data()

if provenance.get("fatal_error"):
    st.error(provenance["fatal_error"])
    st.info(
        "Verify that the bundled geospatial datasets are present in the repository root "
        "(see README.md for setup instructions), then click **Retry Data Load**."
    )
    st.button("🔄 Retry Data Load", on_click=_retry_data_load, key="retry_fatal_data_load")

    inject_accessible_theme()
    inject_a11y_styles(theme="dark")

    render_heading("EV Grid Command & Empirical Analytics Terminal (DLC Footprint)", level=1, emoji="⚡")
    kpi_live_region = mount_live_region("ev-kpi-status", politeness="polite")
    roi_live_region = mount_live_region("ev-roi-status", politeness="polite")
    alert_live_region = mount_live_region("ev-alert-status", politeness="assertive")

    # ---------------------------------------------------------
    # Sidebar Controls & Education
    # ---------------------------------------------------------
    render_heading("Visual Engine Modes", level=2, emoji="🕹️", sidebar=True)

    visual_mode = st.sidebar.radio(
        "3D Telemetry Mapping Mode",
        ["Spatial Distance (Grid Deficit)", "Provable Transmission Stress Index"],
        help="Switch between physical distance deficit visualization and the real transmission line distance stress model.",
    )

    st.sidebar.markdown("---")
    render_heading("Equity & Policy Filters", level=2, emoji="⚖️", sidebar=True)
    j40_filter = st.sidebar.checkbox(
        "Isolate Justice40 DAC Sites",
        value=False,
        help="Filter the map to candidate sites located within Disadvantaged Communities.",
    )
traffic_prov = provenance.get("traffic", _default_unavailable_status("PennDOT Roadway Traffic Volumes"))
hud_prov = provenance.get("hud_muds", _default_unavailable_status("HUD Multifamily Assisted Properties"))
chargers_prov = provenance.get("chargers", _default_unavailable_status("NREL AFDC DCFC Network"))
trans_prov = provenance.get("transmission", _default_unavailable_status("Supabase PostGIS Transmission Lines"))
manifest_meta = provenance.get("manifest", {})

traffic_unavailable = _is_source_unavailable(traffic_prov)
hud_unavailable = _is_source_unavailable(hud_prov)
chargers_unavailable = _is_source_unavailable(chargers_prov)
trans_unavailable = _is_source_unavailable(trans_prov)

# Render dataset provenance & freshness inside the sidebar methodology expander
with provenance_sidebar_placeholder.container():
    st.markdown("---")
    st.markdown("**Dataset Provenance & Freshness**")
    manifest_ts = manifest_meta.get("generated_at")
    if manifest_meta.get("available") and manifest_ts:
        st.caption(f"Manifest snapshot: `{str(manifest_ts)[:19].replace('T', ' ')} UTC`")
    else:
        st.caption("Manifest: `data_manifest.json` unavailable (runtime status only)")
    st.markdown(f"* **PennDOT Traffic:** {_format_provenance_badge(traffic_prov)}")
    st.markdown(f"* **HUD MUDs:** {_format_provenance_badge(hud_prov)}")
    st.markdown(f"* **DCFC Chargers:** {_format_provenance_badge(chargers_prov)}")
    st.markdown(f"* **Transmission:** {_format_provenance_badge(trans_prov)}")

if chargers_prov.get("source") == "bundled_fallback":
    st.sidebar.info(
        f"NREL API offline fallback active. Using bundled offline snapshot `chargers.parquet` "
        f"({chargers_prov.get('row_count', 0)} stations)."
    )

if provenance.get("warnings"):
    for warn_msg in provenance.get("warnings", []):
        st.sidebar.warning(f"⚠️ {warn_msg}")
    st.sidebar.caption(
        "Setup hint: Configure optional API and PostGIS credentials locally (see README.md) to enable live telemetry."
    )

unavailable_sources = [
    name
    for name, is_unavail in [
        ("PennDOT Traffic", traffic_unavailable),
        ("HUD MUDs", hud_unavailable),
        ("NREL/DCFC Chargers", chargers_unavailable),
        ("PostGIS Transmission Lines", trans_unavailable),
    ]
    if is_unavail
]
if unavailable_sources and not provenance.get("fatal_error"):
    st.warning(
        f"⚠️ **Degraded Data Sources ({', '.join(unavailable_sources)}):** "
        "One or more upstream datasets are currently unavailable. Affected metrics are marked as "
        "`Unavailable` or incomplete rather than substituted with placeholder constants."
    )
if (unavailable_sources or provenance.get("warnings")) and not provenance.get("fatal_error"):
    st.sidebar.button(
        "🔄 Retry Data Load",
        on_click=_retry_data_load,
        key="retry_sidebar_data_load",
        use_container_width=True,
    )

j40_emptied = False
if j40_filter and not candidate_df.empty:
    candidate_df = candidate_df[candidate_df["is_j40_dac"].eq(True)]
    candidate_df = candidate_df[candidate_df["is_j40_dac"] == True].copy()  # noqa: E712
    if candidate_df.empty:
        j40_emptied = True

if j40_emptied:
    st.warning(
        "⚖️ **No Candidate Sites Match the Justice40 DAC Filter:** "
        "Zero candidate conversion sites qualify under the active Justice40 DAC filter. "
        "Clear the filter to restore all candidate sites."
    )
    st.button("Clear Justice40 Filter", on_click=_clear_j40_filter, key="clear_j40_filter_btn")

    with st.sidebar.expander("Methodology & Critical Context", expanded=True):
        render_heading("Map Features: Candidate Gas Stations & Active DCFC Hubs", level=3, visual_level="compact")
        render_semantic_list([
            "**Active DC Fast-Charging (DCFC) Hubs:** Existing operational charging anchors with a grid deficit of zero (shown as flat core markers with stroked coverage rings in the map legend).",
            "**Candidate Gas Station Conversion Sites:** Existing fuel stations evaluated for brownfield EV conversion, possessing paved lanes, canopies, and retail amenities (shown as height-scaled columns reflecting distance deficit or transmission stress).",
        ])

        render_heading("Why a 2.0 Mile Threshold?", level=3, visual_level="compact")
        render_semantic_list([
            "In urban topologies like Allegheny County, a 2-mile spatial gap is a structural barrier. For the 30%+ of residents in multi-unit dwellings (MUDs) who cannot charge at home, driving over 2 miles is infeasible.",
        ])

        render_heading("Grid Thermal Limits & Make-Ready Upgrades", level=3, visual_level="compact")
        render_semantic_list([
            "A 4-port 150kW DCFC station demands 600kW of instantaneous power. Feeding this through older commercial infrastructure causes thermal overload. Sites classified as **Critical Transmission Constraint** require utility Make-Ready upgrades.",
        ])

        render_heading("Justice40 & IRS Section 30C Tract Verification", level=3, visual_level="compact")
        render_semantic_list([
            "**Justice40 Disadvantaged Communities (CEJST v1.0, Nov 2022):** Candidate sites are spatially joined via GeoPandas point-in-polygon against official 2020 Census Tracts mapped to CEJST v1.0 designations (`is_j40_dac`).",
            "**IRS Section 30C Eligible Tracts (IRS Notice 2024-20 / ANL 30C Portal, 2020 Tracts):** Evaluated independently (`is_30c_eligible`) for Low-Income Community (NMTC) or Non-Urban tract criteria.",
            "**No Synthetic Fallbacks:** If tract boundaries are missing or a site falls outside verified coverage, eligibility is marked *Unverified* and Section 30C credit estimates are forced to `$0`.",
        ])

        render_heading("Empirical Data Integration & Live Provenance", level=3, visual_level="compact")
        render_semantic_list([
            "**PennDOT AADT (`dlc_traffic.parquet`):** Spatially joins verified traffic volume (`CUR_AADT`) and truck percentages (`TRK_PCT`) across Allegheny and Beaver counties.",
            "**HUD MUD Density (`dlc_hud_muds.parquet`):** Links multi-unit dwelling unit counts (`TOTAL_UNIT_COUNT`) to evaluate apartment charging demand.",
            "**NREL/NLR DCFC Network (`chargers.parquet` fallback):** Queries live PA DCFC hubs with automatic fallback to the bundled offline snapshot when unreachable.",
            "**Supabase PostGIS Transmission:** Calculates physical distances to high-voltage transmission lines.",
            "**Section 30C Planning Estimates:** Credit calculations are planning estimates based on published IRS census-tract guidance (`IRS Notice 2024-20`) and do **not** constitute formal tax or legal advice.",
        ])
        provenance_sidebar_placeholder = st.empty()

    st.sidebar.markdown("---")
    render_heading("Spatial Parameters", level=2, emoji="📐", sidebar=True)
    show_arcs = st.sidebar.checkbox("Render Kinetic Deficit Arcs", value=True)
    camera_pitch = st.sidebar.slider("Camera Pitch", min_value=30, max_value=60, value=52, step=1)
    camera_bearing = st.sidebar.slider("Camera Rotation", min_value=-180, max_value=180, value=-22, step=2)

    with st.spinner("Loading empirical PennDOT traffic data, HUD MUD records, verified census tracts, and Supabase grid telemetry..."):
        candidate_df, chargers_df, trans_df, provenance = load_data()

    if provenance.get("fatal_error"):
        st.error(provenance["fatal_error"])
        st.info(
            "Verify that the bundled geospatial datasets are present in the repository root "
            "(see README.md for setup instructions), then click **Retry Data Load**."
        )
        if st.button("Retry Data Load", key="retry_fatal_data_load"):
            st.cache_data.clear()
            st.rerun()

    for warning_msg in provenance.get("tract_warnings", []):
        st.warning(f"⚠️ **Census-Tract Verification Warning:** {warning_msg}")

    traffic_prov = provenance.get("traffic", {"mode": "fallback", "label": "Fallback Constant"})
    hud_prov = provenance.get("hud_muds", {"mode": "fallback", "label": "Fallback Constant"})
    chargers_prov = provenance.get("chargers", {"mode": "fallback", "label": "Fallback Constant"})
    trans_prov = provenance.get("transmission", {"mode": "fallback", "label": "Fallback Constant"})
    traffic_prov = provenance.get("traffic", _enrich_status({"mode": "fallback", "label": "Fallback Constant"}))
    hud_prov = provenance.get("hud_muds", _enrich_status({"mode": "fallback", "label": "Fallback Constant"}))
    chargers_prov = provenance.get("chargers", _enrich_status({"mode": "fallback", "label": "Fallback Constant"}))
    trans_prov = provenance.get("transmission", _enrich_status({"mode": "fallback", "label": "Fallback Constant"}))
    manifest_meta = provenance.get("manifest", {})

    # Render dataset provenance & freshness inside the sidebar methodology expander
    with provenance_sidebar_placeholder.container():
        st.markdown("---")
        st.markdown("**Dataset Provenance & Freshness**")
        manifest_ts = manifest_meta.get("generated_at")
        if manifest_meta.get("available") and manifest_ts:
            st.caption(f"Manifest snapshot: `{str(manifest_ts)[:19].replace('T', ' ')} UTC`")
        else:
            st.caption("Manifest: `data_manifest.json` unavailable (runtime status only)")
        st.markdown(f"* **PennDOT Traffic:** {_format_provenance_badge(traffic_prov)}")
        st.markdown(f"* **HUD MUDs:** {_format_provenance_badge(hud_prov)}")
        st.markdown(f"* **DCFC Chargers:** {_format_provenance_badge(chargers_prov)}")
        st.markdown(f"* **Transmission:** {_format_provenance_badge(trans_prov)}")

    if chargers_prov.get("source") == "bundled_fallback":
        st.sidebar.info(
            f"NREL API fallback active ({chargers_prov.get('detail', 'offline')}). "
            f"Using bundled offline snapshot `chargers.parquet` ({chargers_prov.get('count', len(chargers_df))} stations)."
        )

    if provenance.get("warnings"):
        for warn_msg in provenance.get("warnings", []):
            st.sidebar.warning(f"⚠️ {warn_msg}")
        st.sidebar.caption(
            "Setup hint: Configure optional API and PostGIS credentials locally (see README.md) to enable live telemetry."
        )
        if st.sidebar.button("Retry Live Feeds", key="retry_live_feeds", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

            f"NREL API fallback active ({chargers_prov.get('detail')}). "
            f"Using bundled offline snapshot `chargers.parquet` ({chargers_prov.get('count', 0)} stations)."
        )

    if provenance.get("warnings"):
        for warn_msg in provenance.get("warnings", []):
            st.sidebar.warning(f"⚠️ {warn_msg}")
        st.sidebar.caption(
            "Setup hint: Configure optional API and PostGIS credentials locally (see README.md) to enable live telemetry."
        )
        if st.sidebar.button("Retry Live Feeds", key="retry_live_feeds", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    if j40_filter and not candidate_df.empty:
        candidate_df = candidate_df[candidate_df["is_j40_dac"] == True]  # noqa: E712

    # ---------------------------------------------------------
    # Dynamic Mode Physics & Layer Preparation
    # ---------------------------------------------------------
    is_composite_mode = "Stress" in visual_mode

    if is_composite_mode:
if is_composite_mode:
    st.markdown(
        "Extruding candidate sites based on **Provable Transmission Stress Index** derived from real Supabase PostGIS transmission line distances."
    )
    if not candidate_df.empty:
        candidate_df["elevation"] = (candidate_df["trans_dist_miles"] * 80).clip(40, 400)
    if trans_unavailable:
        st.markdown(
            "Transmission line data is **Unavailable** — composite transmission stress metrics are incomplete."
        )
    else:
        st.markdown(
            "Extruding candidate sites based on **Provable Transmission Stress Index** "
            "derived from real Supabase PostGIS transmission line distances."
        )
        if not candidate_df.empty:
            candidate_df = candidate_df.copy()
            candidate_df["elevation"] = (candidate_df["trans_dist_miles"] * 80).clip(40, 400)

            def evaluate_composite(row):
                score = row["real_grid_stress"]
                trans = row["trans_dist_miles"]
                if score >= 80.0 or trans > 2.0:
                    return pd.Series(["Critical Transmission Constraint", [255, 107, 158, 255], [255, 107, 158, 210]])
                if score >= 65.0:
                    return pd.Series(["Moderate Upgrade Needed", [245, 166, 35, 245], [245, 166, 35, 205]])
                return pd.Series(["Prime Interconnection", [86, 180, 233, 235], [86, 180, 233, 200]])

            candidate_df[["status", "pillar_color", "arc_color"]] = candidate_df.apply(evaluate_composite, axis=1)
        metric_label = "Critical Transmission Nodes (Stress > 80)"
        metric_val = len(candidate_df[candidate_df["real_grid_stress"] >= 80.0]) if not candidate_df.empty else 0
    else:
        st.markdown(
            "Extruding candidate brownfield sites into **height-scaled deficit columns** "
            "based on radial distance to nearest active DCFC hub."
        )
        if not candidate_df.empty:
            candidate_df = candidate_df.copy()
            candidate_df["elevation"] = (candidate_df["dist_miles"] * 80).clip(40, 400)

            def evaluate_distance(row):
                dist = row["dist_miles"]
                if dist >= 2.0:
                    return pd.Series(["EV Desert (>2.0 mi)", [255, 107, 158, 255], [255, 107, 158, 210]])
                if dist >= 1.0:
                    return pd.Series(["Moderate Gap (1.0-2.0 mi)", [245, 166, 35, 245], [245, 166, 35, 205]])
                return pd.Series(["Well-Served (<1.0 mi)", [86, 180, 233, 235], [86, 180, 233, 200]])

            candidate_df[["status", "pillar_color", "arc_color"]] = candidate_df.apply(evaluate_distance, axis=1)
        metric_label = "Critical EV Deserts (>2.0 mi)"
        metric_val = len(candidate_df[candidate_df["dist_miles"] >= 2.0]) if not candidate_df.empty else 0

    if not candidate_df.empty:
        candidate_df["arc_target_color"] = [[86, 227, 159, 210]] * len(candidate_df)

    if not chargers_df.empty:
        chargers_df = chargers_df.copy()
        chargers_df["color_core"] = chargers_df.apply(lambda _: [86, 227, 159, 255], axis=1)
        chargers_df["color_halo"] = chargers_df.apply(lambda _: [86, 227, 159, 200], axis=1)

    # ---------------------------------------------------------
    # Executive KPI Metrics
    # ---------------------------------------------------------
    col1, col2, col3, col4, col5 = st.columns(5)
    j40_eligible_count = len(candidate_df[candidate_df["is_j40_dac"] == True]) if not candidate_df.empty else 0  # noqa: E712
    irs_30c_eligible_count = len(candidate_df[candidate_df["is_30c_eligible"] == True]) if not candidate_df.empty else 0  # noqa: E712
    avg_aadt_val = int(candidate_df["aadt_index"].mean()) if not candidate_df.empty else 0

    col1.metric("Total Candidate Sites", f"{len(candidate_df):,}")
    with col2:
        if metric_val > 0:
            with st.container(key="critical_kpi_alert"):
                st.metric(
                    metric_label,
                    f"{metric_val:,}",
                    delta="Action required",
                    delta_color="inverse",
                )
        else:
            st.metric(metric_label, f"{metric_val:,}", delta="Clear", delta_color="off")
    col3.metric("Justice40 DAC Sites (CEJST)", f"{j40_eligible_count:,}")
    col4.metric("IRS 30C Eligible Sites", f"{irs_30c_eligible_count:,}")
    aadt_label = (
        "Avg PennDOT AADT"
        if traffic_prov.get("mode") == "empirical"
        else "Avg AADT (Fallback Constant)"
    )
    aadt_delta = (
        f"{traffic_prov.get('label')} ({str(traffic_prov.get('refreshed_at'))[:10]})"
        if traffic_prov.get("mode") == "empirical" and traffic_prov.get("refreshed_at")
        else traffic_prov.get("label", "Fallback Constant")
    )
    col5.metric(
        aadt_label,
        f"{avg_aadt_val:,}",
        delta=aadt_delta,
        delta_color="off",
    )

    st.caption(
        f"Data Provenance — Traffic: **{traffic_prov.get('label')}** | "
        f"HUD MUDs: **{hud_prov.get('label')}** | "
        f"Chargers: **{chargers_prov.get('label')}** | "
        f"Transmission: **{trans_prov.get('label')}**"
    )

    if candidate_df.empty:
        alert_live_region.announce("No candidate sites match the current filter settings.")
        kpi_live_region.clear()
    else:
        alert_live_region.clear()
        j40_note = ", Justice40 filter active" if j40_filter else ""
        kpi_live_region.announce(
            f"KPI summary updated ({visual_mode}{j40_note}): "
            f"{len(candidate_df):,} candidate sites, {metric_val:,} {metric_label.lower()}, "
            f"{j40_eligible_count:,} Justice40 DAC, {irs_30c_eligible_count:,} IRS 30C eligible, "
            f"average AADT {avg_aadt_val:,}."
        )
    if not candidate_df.empty:
        candidate_df = candidate_df.copy()
        candidate_df["elevation"] = (candidate_df["trans_dist_miles"] * 80).clip(40, 400).fillna(60.0)

        def evaluate_composite(row):
            score = row["real_grid_stress"]
            trans = row["trans_dist_miles"]
            if score >= 80.0 or trans > 2.0:
                return pd.Series(
                    ["Critical Transmission Constraint", [255, 107, 158, 255], [255, 107, 158, 210]]
                )
            elif score >= 65.0:
                return pd.Series(
                    ["Moderate Upgrade Needed", [245, 166, 35, 245], [245, 166, 35, 205]]
                )
            else:
                return pd.Series(
                    ["Prime Interconnection", [86, 180, 233, 235], [86, 180, 233, 200]]
                )

        candidate_df[["status", "pillar_color", "arc_color"]] = candidate_df.apply(
            evaluate_composite, axis=1
        )
    metric_label = "Critical Transmission Nodes (Stress > 80)"
    metric_val = (
        len(candidate_df[candidate_df["real_grid_stress"] >= 80.0]) if not candidate_df.empty else 0
    )
else:
    st.markdown(
        "Extruding candidate brownfield sites into **height-scaled deficit columns** based on radial distance to nearest active DCFC hub."
    )
    if not candidate_df.empty:
        candidate_df["elevation"] = (candidate_df["dist_miles"] * 80).clip(40, 400)

        def evaluate_distance(row):
            dist = row["dist_miles"]
            if dist >= 2.0:
                return pd.Series(
                    ["EV Desert (>2.0 mi)", [255, 107, 158, 255], [255, 107, 158, 210]]
                )
            elif dist >= 1.0:
                return pd.Series(
                    ["Moderate Gap (1.0-2.0 mi)", [245, 166, 35, 245], [245, 166, 35, 205]]
                )
            else:
                return pd.Series(
                    ["Well-Served (<1.0 mi)", [86, 180, 233, 235], [86, 180, 233, 200]]
                )

        candidate_df[["status", "pillar_color", "arc_color"]] = candidate_df.apply(
            evaluate_distance, axis=1
        )
    metric_label = "Critical EV Deserts (>2.0 mi)"
    metric_val = (
        len(candidate_df[candidate_df["dist_miles"] >= 2.0]) if not candidate_df.empty else 0
    )
            if pd.isna(score) or pd.isna(trans):
                return pd.Series([
                    "Stress Unavailable (Transmission Offline)",
                    [139, 148, 158, 210],
                    [139, 148, 158, 150],
                ])
            if score >= 80.0 or trans > 2.0:
                return pd.Series([
                    "Critical Transmission Constraint",
                    [255, 107, 158, 255],
                    [255, 107, 158, 210],
                ])
            if score >= 65.0:
                return pd.Series([
                    "Moderate Upgrade Needed",
                    [245, 166, 35, 245],
                    [245, 166, 35, 205],
                ])
            return pd.Series([
                "Prime Interconnection",
                [86, 180, 233, 235],
                [86, 180, 233, 200],
            ])

        candidate_df[["status", "pillar_color", "arc_color"]] = candidate_df.apply(evaluate_composite, axis=1)
    metric_label = "Critical Transmission Nodes (Stress > 80)"
    if trans_unavailable:
        metric_val = None
    else:
        metric_val = (
            int((candidate_df["real_grid_stress"] >= 80.0).sum())
            if not candidate_df.empty
            else 0
        )
else:
    if chargers_unavailable:
        st.markdown(
            "Active DCFC charger data is **Unavailable** — spatial deficit distances are incomplete."
        )
    else:
        st.markdown(
            "Extruding candidate brownfield sites into **height-scaled deficit columns** "
            "based on radial distance to nearest active DCFC hub."
        )
    if not candidate_df.empty:
        candidate_df = candidate_df.copy()
        candidate_df["elevation"] = (candidate_df["dist_miles"] * 80).clip(40, 400).fillna(60.0)

        def evaluate_distance(row):
            dist = row["dist_miles"]
            if pd.isna(dist):
                return pd.Series([
                    "Deficit Unavailable (Chargers Offline)",
                    [139, 148, 158, 210],
                    [139, 148, 158, 150],
                ])
            if dist >= 2.0:
                return pd.Series(["EV Desert (>2.0 mi)", [255, 107, 158, 255], [255, 107, 158, 210]])
            if dist >= 1.0:
                return pd.Series(["Moderate Gap (1.0-2.0 mi)", [245, 166, 35, 245], [245, 166, 35, 205]])
            return pd.Series(["Well-Served (<1.0 mi)", [86, 180, 233, 235], [86, 180, 233, 200]])

        candidate_df[["status", "pillar_color", "arc_color"]] = candidate_df.apply(evaluate_distance, axis=1)
    metric_label = "Critical EV Deserts (>2.0 mi)"
    if chargers_unavailable:
        metric_val = None
    else:
        metric_val = (
            int((candidate_df["dist_miles"] >= 2.0).sum())
            if not candidate_df.empty
            else 0
        )

if not candidate_df.empty:
    candidate_df["arc_target_color"] = [[86, 227, 159, 210]] * len(candidate_df)

if not chargers_df.empty:
    chargers_df["color_core"] = chargers_df.apply(lambda x: [86, 227, 159, 255], axis=1)
    chargers_df["color_halo"] = chargers_df.apply(lambda x: [86, 227, 159, 200], axis=1)
    chargers_df = chargers_df.copy()
    chargers_df["color_core"] = chargers_df.apply(lambda _: [86, 227, 159, 255], axis=1)
    chargers_df["color_halo"] = chargers_df.apply(lambda _: [86, 227, 159, 200], axis=1)

# ---------------------------------------------------------
# Executive KPI Metrics
# ---------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)
j40_eligible_count = (
    len(candidate_df[candidate_df["is_j40_dac"].eq(True)]) if not candidate_df.empty else 0
)
irs_30c_eligible_count = (
    len(candidate_df[candidate_df["is_30c_eligible"].eq(True)]) if not candidate_df.empty else 0
)
avg_aadt_val = int(candidate_df["aadt_index"].mean()) if not candidate_df.empty else 0
col1.metric("Total Candidate Sites", f"{len(candidate_df):,}")
col2.metric(metric_label, f"{metric_val:,}", delta_color="inverse")
col3.metric("Justice40 DAC Sites (CEJST)", f"{j40_eligible_count:,}")
col4.metric("IRS 30C Eligible Sites", f"{irs_30c_eligible_count:,}")
aadt_label = (
    "Avg PennDOT AADT"
    if traffic_prov.get("mode") == "empirical"
    else "Avg AADT (Fallback Constant)"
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
col3.metric("Justice40 DAC Sites (CEJST)", f"{j40_eligible_count:,}")
col4.metric("IRS 30C Eligible Sites", f"{irs_30c_eligible_count:,}")

if traffic_unavailable or avg_aadt_val is None:
    col5.metric(
        "Avg PennDOT AADT",
        "Unavailable",
        delta="Traffic data unavailable",
        delta_color="off",
    )
else:
    aadt_delta = (
        f"{traffic_prov.get('label')} ({str(traffic_prov.get('refreshed_at'))[:10]})"
        if traffic_prov.get("refreshed_at")
        else traffic_prov.get("label", "PennDOT Empirical")
    )
    col5.metric(
        "Avg PennDOT AADT",
        f"{avg_aadt_val:,}",
        delta=aadt_delta,
        delta_color="off",
    )

            candidate_df[["status", "pillar_color", "arc_color"]] = candidate_df.apply(evaluate_composite, axis=1)
        metric_label = "Critical Transmission Nodes (Stress > 80)"
        metric_val = len(candidate_df[candidate_df["real_grid_stress"] >= 80.0]) if not candidate_df.empty else 0
    else:
        st.markdown(
            "Extruding candidate brownfield sites into **height-scaled deficit columns** "
            "based on radial distance to nearest active DCFC hub."
        )
        if not candidate_df.empty:
            candidate_df = candidate_df.copy()
            candidate_df["elevation"] = (candidate_df["dist_miles"] * 80).clip(40, 400)

            def evaluate_distance(row):
                dist = row["dist_miles"]
                if dist >= 2.0:
                    return pd.Series(["EV Desert (>2.0 mi)", [255, 107, 158, 255], [255, 107, 158, 210]])
                if dist >= 1.0:
                    return pd.Series(["Moderate Gap (1.0-2.0 mi)", [245, 166, 35, 245], [245, 166, 35, 205]])
                return pd.Series(["Well-Served (<1.0 mi)", [86, 180, 233, 235], [86, 180, 233, 200]])

            candidate_df[["status", "pillar_color", "arc_color"]] = candidate_df.apply(evaluate_distance, axis=1)
        metric_label = "Critical EV Deserts (>2.0 mi)"
        metric_val = len(candidate_df[candidate_df["dist_miles"] >= 2.0]) if not candidate_df.empty else 0

    if not candidate_df.empty:
        candidate_df["arc_target_color"] = [[86, 227, 159, 210]] * len(candidate_df)

    if not chargers_df.empty:
        chargers_df = chargers_df.copy()
        chargers_df["color_core"] = chargers_df.apply(lambda _: [86, 227, 159, 255], axis=1)
        chargers_df["color_halo"] = chargers_df.apply(lambda _: [86, 227, 159, 200], axis=1)

    # ---------------------------------------------------------
    # Executive KPI Metrics
    # ---------------------------------------------------------
    col1, col2, col3, col4, col5 = st.columns(5)
    j40_eligible_count = len(candidate_df[candidate_df["is_j40_dac"] == True]) if not candidate_df.empty else 0  # noqa: E712
    irs_30c_eligible_count = len(candidate_df[candidate_df["is_30c_eligible"] == True]) if not candidate_df.empty else 0  # noqa: E712
    avg_aadt_val = int(candidate_df["aadt_index"].mean()) if not candidate_df.empty else 0
    col1.metric("Total Candidate Sites", f"{len(candidate_df):,}")
    col2.metric(metric_label, f"{metric_val:,}", delta_color="inverse")
    col3.metric("Justice40 DAC Sites (CEJST)", f"{j40_eligible_count:,}")
    col4.metric("IRS 30C Eligible Sites", f"{irs_30c_eligible_count:,}")
    aadt_label = (
        "Avg PennDOT AADT"
        if traffic_prov.get("mode") == "empirical"
        else "Avg AADT (Fallback Constant)"
    )
    aadt_delta = (
        f"{traffic_prov.get('label')} ({str(traffic_prov.get('refreshed_at'))[:10]})"
        if traffic_prov.get("mode") == "empirical" and traffic_prov.get("refreshed_at")
        else traffic_prov.get("label", "Fallback Constant")
    )
    col5.metric(
        aadt_label,
        f"{avg_aadt_val:,}",
        delta=aadt_delta,
        delta_color="off",
    )

    st.caption(
        f"Data Provenance — Traffic: **{traffic_prov.get('label')}** | "
        f"HUD MUDs: **{hud_prov.get('label')}** | "
        f"Chargers: **{chargers_prov.get('label')}** | "
        f"Transmission: **{trans_prov.get('label')}**"
    )

    if candidate_df.empty:
        alert_live_region.announce("No candidate sites match the current filter settings.")
        kpi_live_region.clear()
    else:
        alert_live_region.clear()
        j40_note = ", Justice40 filter active" if j40_filter else ""
        kpi_live_region.announce(
            f"KPI summary updated ({visual_mode}{j40_note}): "
            f"{len(candidate_df):,} candidate sites, {metric_val:,} {metric_label.lower()}, "
            f"{j40_eligible_count:,} Justice40 DAC, {irs_30c_eligible_count:,} IRS 30C eligible, "
            f"average AADT {avg_aadt_val:,}."
        )
if candidate_df.empty:
    alert_live_region.announce("No candidate sites match the current filter settings.")
    kpi_live_region.clear()
else:
    alert_live_region.clear()
    j40_note = ", Justice40 filter active" if j40_filter else ""
    aadt_summary = f"{avg_aadt_val:,}" if avg_aadt_val is not None else "Unavailable"
    metric_summary = f"{metric_val:,}" if metric_val is not None else "Unavailable"
    kpi_live_region.announce(
        f"KPI summary updated ({visual_mode}{j40_note}): "
        f"{len(candidate_df):,} candidate sites, {metric_summary} {metric_label.lower()}, "
        f"{j40_eligible_count:,} Justice40 DAC, {irs_30c_eligible_count:,} IRS 30C eligible, "
        f"average AADT {aadt_summary}."
    )

# ---------------------------------------------------------
# PyDeck Layers & View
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
    arc_df = candidate_df.dropna(subset=["target_lon", "target_lat"])
    if not arc_df.empty:
        layers.append(
            pdk.Layer(
                "ArcLayer",
                id="kinetic_arcs",
                data=arc_df,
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
            "ArcLayer",
            id="kinetic_arcs",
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
    layers.extend(
        [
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
        ]
    )
        ),
    ])

    # ---------------------------------------------------------
    # PyDeck Layers & View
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
                id="kinetic_arcs",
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
view_state = pdk.ViewState(
    latitude=map_lat, longitude=map_lon, zoom=map_zoom, pitch=camera_pitch, bearing=camera_bearing
    latitude=map_lat,
    longitude=map_lon,
    zoom=map_zoom,
    pitch=camera_pitch,
    bearing=camera_bearing,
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
tooltip = {
    "html": (
        "<b>{site_title}</b><br/>"
        "Census Tract GEOID: <code>{tract_geoid}</code><br/>"
        "Justice40 DAC: <b>{j40_status}</b><br/>"
        "IRS Section 30C: <b>{section_30c_status}</b><br/>"
        "Basis: {qualification_basis}<br/>"
        "Vintage: {dataset_vintage}<br/>"
        "<i>Click or use the Site Selector below to load Empirical Site Dossier</i>"
    ),
    "style": get_pydeck_tooltip_style(),
}

r = pdk.Deck(map_style="dark", layers=layers, initial_view_state=view_state, tooltip=tooltip)

# Explicit On-Screen Map Legend (Color + Width / Height / Marker Type)
if is_composite_mode:
    site_legend_items = [
        ("#FF6B9E", "Critical Transmission Constraint (Tall column; Make-Ready required)"),
        ("#F5A623", "Moderate Upgrade Needed (Medium column)"),
        ("#56B4E9", "Prime Interconnection (Short column)"),
    ]
else:
    site_legend_items = [
        ("#FF6B9E", "EV Desert (>= 2.0 mi — Tall column)"),
        ("#F5A623", "Moderate Gap (1.0-2.0 mi — Medium column)"),
        ("#56B4E9", "Well-Served (< 1.0 mi — Short column)"),
    ]
r = pdk.Deck(
    map_style="dark",
    layers=layers,
    initial_view_state=view_state,
    tooltip=tooltip,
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
        label="3D Telemetry Map Navigation (Keyboard & Single-Pointer)",
    )

    view_state = pdk.ViewState(
        latitude=map_lat,
        longitude=map_lon,
        zoom=map_zoom,
        pitch=camera_pitch,
        bearing=camera_bearing,
    )

    tooltip = {
        "html": (
            "<b>{site_title}</b><br/>"
            "Census Tract GEOID: <code style=\"font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;\">{tract_geoid}</code><br/>"
            "Justice40 DAC: <b>{j40_status}</b><br/>"
            "IRS Section 30C: <b>{section_30c_status}</b><br/>"
            "Basis: {qualification_basis}<br/>"
            "Vintage: {dataset_vintage}<br/>"
            "<i>Click or use the Site Selector below to load Empirical Site Dossier</i>"
        ),
        "style": get_pydeck_tooltip_style(),
    }

    r = pdk.Deck(
        map_style="dark",
        layers=layers,
        initial_view_state=view_state,
        tooltip=tooltip,
    )

    # Explicit On-Screen Map Legend (Color + Width / Height / Marker Type)
    if is_composite_mode:
        site_legend_items = [
            ("#FF6B9E", "Critical Transmission Constraint (Tall column; Make-Ready required)"),
            ("#F5A623", "Moderate Upgrade Needed (Medium column)"),
            ("#56B4E9", "Prime Interconnection (Short column)"),
        ]
    else:
        site_legend_items = [
            ("#FF6B9E", "EV Desert (>= 2.0 mi — Tall column)"),
            ("#F5A623", "Moderate Gap (1.0–2.0 mi — Medium column)"),
            ("#56B4E9", "Well-Served (< 1.0 mi — Short column)"),
        ]

    site_legend_html = "".join(
        f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0;'>"
        f"<span style='display:inline-block;width:14px;height:14px;background:{hex_c};border:1px solid #f0f6fc;border-radius:2px;flex-shrink:0;'></span>"
        f"<span>{label}</span></div>"
        for hex_c, label in site_legend_items
    )

    st.markdown(
        f"""
<div role="region" aria-label="Map Legend" style="background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px 16px;margin-bottom:10px;color:#f0f6fc;font-size:0.875rem;">

    view_state = pdk.ViewState(
        latitude=map_lat,
        longitude=map_lon,
        zoom=map_zoom,
        pitch=camera_pitch,
        bearing=camera_bearing,
    )

    tooltip = {
        "html": (
            "<b>{site_title}</b><br/>"
            "Census Tract GEOID: <code>{tract_geoid}</code><br/>"
            "Justice40 DAC: <b>{j40_status}</b><br/>"
            "IRS Section 30C: <b>{section_30c_status}</b><br/>"
            "Basis: {qualification_basis}<br/>"
            "Vintage: {dataset_vintage}<br/>"
            "<i>Click or use the Site Selector below to load Empirical Site Dossier</i>"
        ),
        "style": get_pydeck_tooltip_style(),
    }

    r = pdk.Deck(
        map_style="dark",
        layers=layers,
        initial_view_state=view_state,
        tooltip=tooltip,
    )

    # Explicit On-Screen Map Legend (Color + Width / Height / Marker Type)
    if is_composite_mode:
        site_legend_items = [
            ("#FF6B9E", "Critical Transmission Constraint (Tall column; Make-Ready required)"),
            ("#F5A623", "Moderate Upgrade Needed (Medium column)"),
            ("#56B4E9", "Prime Interconnection (Short column)"),
        ]
    else:
        site_legend_items = [
            ("#FF6B9E", "EV Desert (>= 2.0 mi — Tall column)"),
            ("#F5A623", "Moderate Gap (1.0–2.0 mi — Medium column)"),
            ("#56B4E9", "Well-Served (< 1.0 mi — Short column)"),
        ]

    site_legend_html = "".join(
        f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0;'>"
        f"<span style='display:inline-block;width:14px;height:14px;background:{hex_c};"
        f"border:1px solid #f0f6fc;border-radius:2px;flex-shrink:0;'></span>"
        f"<span>{label}</span></div>"
        for hex_c, label in site_legend_items
    )

    st.markdown(
        f"""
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
        f"Displaying {len(candidate_df):,} candidate conversion sites ({metric_label}: {metric_val:,}; "
        f"Justice40 eligible: {j40_eligible_count:,}; IRS 30C eligible: {irs_30c_eligible_count:,}; "
        f"average PennDOT daily traffic: {avg_aadt_val:,} vehicles/day), "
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
                st.markdown(f"**Classification:** {selected_site.get('status', 'N/A')}")
                st.markdown(
                    f"**Coordinates:** `{selected_site.get('source_lat', 0):.5f}, {selected_site.get('source_lon', 0):.5f}`"
                )
                st.markdown(
                    f"**Average Annual Daily Traffic:** `{aadt_text}` `[{traffic_status.get('label')}]`"
                )
                st.markdown(f"**Commercial Truck Share:** `{trk_text}` `[{traffic_status.get('label')}]`")
                st.markdown(
                    f"**Nearest Fast Charger:** `{selected_site.get('station_name', 'None')}` "
                    f"(`{format_distance(selected_site.get('dist_miles'))} mi`) `[{chargers_status.get('label')}]`"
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
                stress_val = float(selected_site.get("real_grid_stress", 0.0))
                st.markdown(f"**Grid Stress Index (0-100):** `{format_stress_index(stress_val)}`")
                st.markdown(
                    f"**Regional Load Basis:** `{BASELINE_REGION_LOAD_PCT:.1f}%` (Documented Baseline Load)"
                )
                st.markdown(
                    f"**Distance to Nearest Transmission Line:** "
                    f"`{format_distance(selected_site.get('trans_dist_miles'))} mi` `[{trans_status.get('label')}]`"
                )
                st.markdown(f"**Feeder Thermal Headroom:** `{selected_site.get('feeder_headroom_pct', 0.0)}%`")
                st.markdown(
                    f"**Nearest Multi-Unit Dwelling:** `{selected_site.get('nearest_mud_name', 'None')}` "
                    f"(`{selected_site.get('nearest_mud_units', 0):,} units`, "
                    f"`{format_distance(selected_site.get('mud_dist_miles'))} mi`) `[{hud_status.get('label')}]`"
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

                if stress_val >= STRESS_CRITICAL_THRESHOLD:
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
                breakdown = calculate_capex(
                    ports=int(ports),
                    power_kw=kw_val,
                    stress_score=float(selected_site.get("real_grid_stress", 50.0)),
                    architecture=arch,
                    pwa_met=bool(pwa_met),
                    is_30c_eligible=is_30c_eligible,
                    tract_verified=tract_verified,
                )

                st.markdown("---")
                st.markdown(f"**Site Peak Load:** `{breakdown.total_mw:.2f} MW`")
                st.markdown(f"🚧 **Civil & Trenching:** `${int(breakdown.civil_cost):,}`")
                st.markdown(
                    f"🔌 **Make-Ready (Grid Mult: {breakdown.make_ready_multiplier}x):** "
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
                if not tract_verified:
                    st.warning("Section 30C credit set to $0 because census-tract eligibility is unverified.")
                elif not is_30c_eligible:
                    st.info("Site tract is not IRS Section 30C eligible (planning credit = $0).")
                st.caption(
                    "Planning estimate based on published IRS census-tract guidance "
                    f"({selected_site.get('dataset_vintage', DEFAULT_VINTAGE)}). "
                    "Not formal tax or legal advice."
                )
                roi_live_region.announce(
                    f"CAPEX estimate updated for {selected_site.get('site_title', 'Unknown Site')} "
                    f"({ports} ports at {power}): Gross CAPEX ${int(breakdown.gross_capex):,}, "
                    f"Section 30C credit ${int(breakdown.tax_credit):,}, "
                    f"Net CAPEX ${int(breakdown.net_capex):,}."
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
site_legend_html = "".join(
    f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0;'>"
    f"<span style='display:inline-block;width:14px;height:14px;background:{hex_c};"
    f"border:1px solid #f0f6fc;border-radius:2px;flex-shrink:0;'></span>"
    f"<span>{label}</span></div>"
    for hex_c, label in site_legend_items
)

st.markdown(
    f"""
<div role="region" aria-label="Map Legend" style="background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px 16px;margin-bottom:10px;color:#f0f6fc;font-size:0.8125rem;">
  <div style="font-weight:700;margin-bottom:8px;letter-spacing:0.4px;">Map Legend — Encodings by Color, Line Width &amp; Marker Type</div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;">
    <div>
      <div style="font-weight:600;color:#c9d1d9;margin-bottom:4px;">Transmission Voltage Tiers (Line Width)</div>
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;"><span style="display:inline-block;width:30px;height:7px;background:#FF6B9E;border-radius:2px;flex-shrink:0;"></span><span>&gt;= 500 kV (7 px thick line)</span></div>
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;"><span style="display:inline-block;width:30px;height:4.5px;background:#F5A623;border-radius:2px;flex-shrink:0;"></span><span>230-499 kV (4.5 px medium line)</span></div>
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;"><span style="display:inline-block;width:30px;height:2.5px;background:#56B4E9;border-radius:2px;flex-shrink:0;"></span><span>&lt; 230 kV (2.5 px thin line)</span></div>
    </div>
    <div>
      <div style="font-weight:600;color:#c9d1d9;margin-bottom:4px;">Candidate Gas Station Sites (Column Height)</div>
      {site_legend_html}
    </div>
    <div>
      <div style="font-weight:600;color:#c9d1d9;margin-bottom:4px;">Active DCFC Hubs &amp; Kinetic Arcs</div>
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;"><span style="display:inline-block;width:16px;height:16px;border:2.5px solid #56E39F;border-radius:50%;position:relative;flex-shrink:0;box-sizing:border-box;"><span style="display:block;width:6px;height:6px;background:#56E39F;border-radius:50%;margin:2.5px auto;"></span></span><span>Active DCFC Anchor Hub (flat core + stroked coverage ring)</span></div>
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;"><span style="display:inline-block;width:30px;height:3px;background:linear-gradient(90deg,#FF6B9E,#56E39F);border-radius:2px;flex-shrink:0;"></span><span>Kinetic Deficit Arc (candidate site to nearest active DCFC hub)</span></div>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    map_selection = st.pydeck_chart(
        r,
        width="stretch",
        height=600,
        on_select="rerun",
        selection_mode="single-object",
        key="ev_grid_map",
    )

    # ---------------------------------------------------------
    # Accessible Visualization Summary & Companion Data Tables
    # ---------------------------------------------------------
    j40_count = int((candidate_df["is_j40_dac"] == True).sum()) if not candidate_df.empty else 0  # noqa: E712
    irs_30c_count = int((candidate_df["is_30c_eligible"] == True).sum()) if not candidate_df.empty else 0  # noqa: E712
    avg_aadt = int(candidate_df["aadt_index"].mean()) if not candidate_df.empty else 0
    if not candidate_df.empty:
        if is_composite_mode:
            top_row = candidate_df.sort_values("real_grid_stress", ascending=False).iloc[0]

    map_selection = st.pydeck_chart(
        r,
        width="stretch",
        height=600,
        on_select="rerun",
        selection_mode="single-object",
        key="ev_grid_map",
    )

    # ---------------------------------------------------------
    # Accessible Visualization Summary & Companion Data Tables
    # ---------------------------------------------------------
    j40_count = int((candidate_df["is_j40_dac"] == True).sum()) if not candidate_df.empty else 0  # noqa: E712
    irs_30c_count = int((candidate_df["is_30c_eligible"] == True).sum()) if not candidate_df.empty else 0  # noqa: E712
    avg_aadt = int(candidate_df["aadt_index"].mean()) if not candidate_df.empty else 0
    if not candidate_df.empty:
        if is_composite_mode:
            top_row = candidate_df.sort_values("real_grid_stress", ascending=False).iloc[0]
    unsafe_allow_html=True,
)

map_selection = st.pydeck_chart(
    r,
    width="stretch",
    height=600,
    on_select="rerun",
    selection_mode="single-object",
    key="ev_grid_map",
)

# ---------------------------------------------------------
# Accessible Visualization Summary & Companion Data Tables
# ---------------------------------------------------------
j40_count = int(candidate_df["is_j40_dac"].eq(True).sum()) if not candidate_df.empty else 0
irs_30c_count = int(candidate_df["is_30c_eligible"].eq(True).sum()) if not candidate_df.empty else 0
avg_aadt = int(candidate_df["aadt_index"].mean()) if not candidate_df.empty else 0
if not candidate_df.empty:
    if is_composite_mode:
        valid_stress = candidate_df.dropna(subset=["real_grid_stress"])
        if not valid_stress.empty:
            top_row = valid_stress.sort_values("real_grid_stress", ascending=False).iloc[0]
            top_highlight = (
                f"Highest transmission stress site: {top_row['site_title']} "
                f"(stress {top_row['real_grid_stress']}, transmission gap {top_row['trans_dist_miles']} mi)."
            )
        else:
            top_row = candidate_df.sort_values("dist_miles", ascending=False).iloc[0]
            top_highlight = (
                f"Largest EV deficit site: {top_row['site_title']} "
                f"({top_row['dist_miles']} mi to nearest DCFC, status: {top_row['status']})."
            )
    else:
        top_highlight = "No candidate conversion sites match the active filters."

    map_summary_text = (
        f"Mode: {visual_mode}. Justice40 DAC filter: {'Enabled' if j40_filter else 'Disabled'}. "
        f"Kinetic arcs: {'Shown' if show_arcs else 'Hidden'}. "
        f"Displaying {len(candidate_df):,} candidate conversion sites ({metric_label}: {metric_val:,}; "
        f"Justice40 DAC: {j40_count:,}; IRS 30C eligible: {irs_30c_count:,}; average PennDOT AADT: {avg_aadt:,} vehicles/day), "
        f"{len(chargers_df):,} active DC fast-charging hubs, and {len(trans_df):,} transmission line segments. "
        f"{top_highlight}"
    )
    render_viz_summary(
        "3D EV Grid Telemetry Map Summary",
        map_summary_text,
        region_label="3D EV Grid Telemetry Map Summary",
    )

    tab_candidates, tab_chargers = st.tabs([
        f"Candidate Conversion Sites ({len(candidate_df):,})",
        f"Active DCFC Hubs ({len(chargers_df):,})",
    ])
    with tab_candidates:
        sorted_candidates = (
            candidate_df.sort_values("real_grid_stress" if is_composite_mode else "dist_miles", ascending=False)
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
                "dist_miles": "Nearest DCFC (mi)",
                "trans_dist_miles": "Transmission Gap (mi)",
                "real_grid_stress": "Grid Stress",
                "feeder_headroom_pct": "Feeder Headroom (%)",
                "aadt_index": "PennDOT AADT",
                "trk_pct": "Truck Mix (%)",
                "nearest_mud_name": "Nearest HUD MUD",
                "nearest_mud_units": "MUD Units",
                "tract_geoid": "Census Tract",
                "j40_status": "Justice40 DAC",
                "section_30c_status": "IRS Section 30C",
            },
            formatters={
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
            empty_message="No active DC fast-charging hubs loaded in the current session.",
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
                f"[Active Charger Hub] {rec.get('site_title', 'DCFC Hub')} — "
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
    # Dynamic Bottom Drawer: Empirical Site Dossier & ROI Engine
    # ---------------------------------------------------------
    st.markdown("---")
    render_heading("Empirical Site Due Diligence Dossier & ROI Engine", level=2, emoji="📋")

    chosen_site_id = render_synced_selectbox(
        label="Site Selector (Search Candidate Gas Stations & Active Charger Hubs)",
        options=list(site_catalog.keys()),
        format_func=lambda sid: site_labels.get(sid, str(sid)),
        state_prefix="ev_site",
        selector_key="ev_site_selector",
        placeholder="Type to search or select any candidate site or active charger hub...",
        help_text="Keyboard-accessible alternative to selecting candidate gas station sites or active DCFC hubs on the map. Selecting a site updates the dossier and centers the map.",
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
                aadt_text, trk_text = format_traffic_display(selected_site, traffic_prov)
                st.markdown(f"**Classification:** {selected_site.get('status', 'N/A')}")
                st.markdown(
                    f"**Coordinates:** `{selected_site.get('source_lat', 0):.5f}, {selected_site.get('source_lon', 0):.5f}`"
                )
                st.markdown(f"**PennDOT AADT Volume:** `{aadt_text}` `[{traffic_prov.get('label')}]`")
                st.markdown(f"**Commercial Truck Mix:** `{trk_text}` `[{traffic_prov.get('label')}]`")
                st.markdown(
                    f"**Nearest DCFC Hub:** `{selected_site.get('station_name', 'None')}` "
                    f"(~`{selected_site.get('dist_miles', 0.0)}` miles) `[{chargers_prov.get('label')}]`"
                )
            else:
                charger_class = (
                    "Active Live DCFC Anchor Hub"
                    if chargers_prov.get("mode") == "live"
                    else f"Bundled Offline DCFC Hub [{chargers_prov.get('label')}]"
                )
                st.markdown(f"**Classification:** {charger_class}")
                st.markdown(f"**Operating Network:** `{selected_site.get('ev_network', 'Unknown')}`")
                st.markdown(
                    f"**Coordinates:** `{selected_site.get('lat', 0):.5f}, {selected_site.get('lon', 0):.5f}`"
                )

        with col_b:
            if site_type == "candidate":
                render_heading("Grid & MUD Density Telemetry", level=4, emoji="⚡")
                st.markdown(
                    f"**Transmission Gap:** `~{selected_site.get('trans_dist_miles', 0.0)} miles` "
                    f"`[{trans_prov.get('label')}]`"
                )
                st.markdown(f"**Feeder Thermal Headroom:** `{selected_site.get('feeder_headroom_pct', 0.0)}%`")
                st.markdown(
                    f"**Nearest HUD MUD:** `{selected_site.get('nearest_mud_name', 'None')}` "
                    f"(`{selected_site.get('nearest_mud_units', 0):,} units`, "
                    f"~`{selected_site.get('mud_dist_miles', 0.0)}` miles) `[{hud_prov.get('label')}]`"
                )
                st.markdown(f"**Census Tract GEOID:** `{selected_site.get('tract_geoid', 'Unverified')}`")
                st.markdown(f"**Justice40 DAC Status:** `{selected_site.get('j40_status', 'Unverified')}`")
                st.markdown(f"**Justice40 Basis:** `{selected_site.get('j40_basis', 'Unverified')}`")
                st.markdown(f"**IRS Section 30C Status:** `{selected_site.get('section_30c_status', 'Unverified')}`")
                st.markdown(f"**Section 30C Basis:** `{selected_site.get('section_30c_basis', 'Unverified')}`")
                st.markdown(f"**Dataset Vintage:** `{selected_site.get('dataset_vintage', DEFAULT_VINTAGE)}`")
                if not selected_site.get("tract_verified", False):
                    st.warning("Tract eligibility is unverified for this site. IRS Section 30C planning credits are disabled ($0).")

                headroom = selected_site.get("feeder_headroom_pct", 50.0)
                if headroom < 40.0:
                    st.error("Feeder Constraint: High risk of thermal overload. Substation reinforcement required.")
                elif headroom < 70.0:
                    st.warning("Moderate Headroom: Transformer buffering recommended.")
                else:
                    st.success("Stable Feeder Capacity: High hosting capacity available.")
            else:
                render_heading("Operating Grid Anchor Telemetry", level=4, emoji="⚡")
                st.success("Active Load Verified: Fully operational DC Fast Charging hub.")
                st.markdown("**Grid Deficit:** `0.00 miles` (System Baseline Node)")

        with col_c:
            render_heading("Section 30C Tax Credit & ROI Calculator", level=4, emoji="⚙️")
            if site_type == "candidate":
                ports = st.number_input("Active Ports", min_value=2, max_value=20, value=4, step=2)
                power = st.selectbox("Power per Port", ["150kW", "350kW"])
                pwa_met = st.checkbox(
                    "Prevailing Wage & Apprenticeship (PWA) Met?",
                    value=True,
                    help="Unlocks 30% tax credit rate vs 6% base rate.",
                )

                kw_val = int(power.replace("kW", ""))
                total_mw = (ports * kw_val) / 1000.0

                hw_unit = 55000 if kw_val == 150 else 115000
                tot_hw = ports * hw_unit
                civil_base = 25000 + (ports * 10500)

                stress_score = selected_site.get("real_grid_stress", 50.0)
                mr_base = 35000 + (total_mw * 1000 * 110)
                mr_mult = 1.85 if stress_score >= 80.0 else (1.35 if stress_score >= 65.0 else 1.0)
                tot_mr = mr_base * mr_mult

                gross_capex = tot_hw + tot_mr + civil_base

                # Section 30C Planning Estimate (strictly gated on verified is_30c_eligible)
                tract_verified = bool(selected_site.get("tract_verified", False))
                is_30c_eligible = bool(selected_site.get("is_30c_eligible", False))
                tax_credit = calculate_section_30c_credit(
                    gross_capex=gross_capex,
                    ports=int(ports),
                    pwa_met=bool(pwa_met),
                    is_30c_eligible=is_30c_eligible,
                    tract_verified=tract_verified,
                )

                net_capex = gross_capex - tax_credit

                st.markdown("---")
                st.markdown(f"**Gross CAPEX:** `${int(gross_capex):,}`")
                st.markdown(
                    f"{decorative_icon('🏛️')} **Section 30C Credit (Planning Estimate):** `- ${int(tax_credit):,}`",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"{decorative_icon('💰')} **Net Project CAPEX (Est.):** **`${int(net_capex):,}`**",
                    unsafe_allow_html=True,
                )
                if not tract_verified:
                    st.warning("Section 30C credit forced to $0 because census-tract eligibility is unverified.")
                elif not is_30c_eligible:
                    st.info("Site tract is not IRS Section 30C eligible (planning credit = $0).")
                st.caption(
                    "Planning estimate based on published IRS census-tract guidance "
                    f"({selected_site.get('dataset_vintage', DEFAULT_VINTAGE)}). "
                    "Not formal tax or legal advice."
                )
                roi_live_region.announce(
                    f"Section 30C ROI planning estimate updated for {selected_site.get('site_title', 'Unknown Site')} "
                    f"({ports} ports at {power}): Gross CAPEX ${int(gross_capex):,}, "
                    f"credit planning estimate ${int(tax_credit):,}, net CAPEX ${int(net_capex):,}."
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
            "Select any candidate gas station site or active DCFC hub on the map above, "
            "or choose a site using the keyboard-accessible **Site Selector**, "
            "to load its empirical due diligence dossier here."
        )


if __name__ == "__main__":
    render_app()
    else:
        top_highlight = "No candidate conversion sites match the active filters."

    map_summary_text = (
        f"Mode: {visual_mode}. Justice40 DAC filter: {'Enabled' if j40_filter else 'Disabled'}. "
        f"Kinetic arcs: {'Shown' if show_arcs else 'Hidden'}. "
        f"Displaying {len(candidate_df):,} candidate conversion sites ({metric_label}: {metric_val:,}; "
        f"Justice40 DAC: {j40_count:,}; IRS 30C eligible: {irs_30c_count:,}; average PennDOT AADT: {avg_aadt:,} vehicles/day), "
        f"{len(chargers_df):,} active DC fast-charging hubs, and {len(trans_df):,} transmission line segments. "
        f"{top_highlight}"
    )
    render_viz_summary(
        "3D EV Grid Telemetry Map Summary",
        map_summary_text,
        region_label="3D EV Grid Telemetry Map Summary",
    )

    tab_candidates, tab_chargers = st.tabs([
        f"Candidate Conversion Sites ({len(candidate_df):,})",
        f"Active DCFC Hubs ({len(chargers_df):,})",
    ])
    with tab_candidates:
        sorted_candidates = (
            candidate_df.sort_values("real_grid_stress" if is_composite_mode else "dist_miles", ascending=False)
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
                "dist_miles": "Nearest DCFC (mi)",
                "trans_dist_miles": "Transmission Gap (mi)",
                "real_grid_stress": "Grid Stress",
                "feeder_headroom_pct": "Feeder Headroom (%)",
                "aadt_index": "PennDOT AADT",
                "trk_pct": "Truck Mix (%)",
                "nearest_mud_name": "Nearest HUD MUD",
                "nearest_mud_units": "MUD Units",
                "tract_geoid": "Census Tract",
                "j40_status": "Justice40 DAC",
                "section_30c_status": "IRS Section 30C",
            },
            formatters={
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
            empty_message="No active DC fast-charging hubs loaded in the current session.",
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
                f"[Active Charger Hub] {rec.get('site_title', 'DCFC Hub')} — "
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
    # Dynamic Bottom Drawer: Empirical Site Dossier & ROI Engine
    # ---------------------------------------------------------
    st.markdown("---")
    render_heading("Empirical Site Due Diligence Dossier & ROI Engine", level=2, emoji="📋")

    chosen_site_id = render_synced_selectbox(
        label="Site Selector (Search Candidate Gas Stations & Active Charger Hubs)",
        options=list(site_catalog.keys()),
        format_func=lambda sid: site_labels.get(sid, str(sid)),
        state_prefix="ev_site",
        selector_key="ev_site_selector",
        placeholder="Type to search or select any candidate site or active charger hub...",
        help_text="Keyboard-accessible alternative to selecting candidate gas station sites or active DCFC hubs on the map. Selecting a site updates the dossier and centers the map.",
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
                st.markdown(f"**Classification:** {selected_site.get('status', 'N/A')}")
                st.markdown(
                    f"**Coordinates:** `{selected_site.get('source_lat', 0):.5f}, {selected_site.get('source_lon', 0):.5f}`"
                )
                st.markdown(
                    f"**PennDOT AADT Volume:** `{int(selected_site.get('aadt_index', DEFAULT_FALLBACK_AADT)):,} vehicles/day` `[{traffic_prov.get('label')}]`"
                )
                st.markdown(
                    f"**Commercial Truck Mix:** `{selected_site.get('trk_pct', DEFAULT_FALLBACK_TRK_PCT)}%` `[{traffic_prov.get('label')}]`"
                )
                st.markdown(
                    f"**Nearest DCFC Hub:** `{selected_site.get('station_name', 'None')}` "
                    f"(~`{selected_site.get('dist_miles', 0.0)}` miles) `[{chargers_prov.get('label')}]`"
                )
            else:
                charger_class = (
                    "Active Live DCFC Anchor Hub"
                    if chargers_prov.get("mode") == "live"
                    else f"Bundled Offline DCFC Hub [{chargers_prov.get('label')}]"
                )
                st.markdown(f"**Classification:** {charger_class}")
                st.markdown(f"**Operating Network:** `{selected_site.get('ev_network', 'Unknown')}`")
                st.markdown(
                    f"**Coordinates:** `{selected_site.get('lat', 0):.5f}, {selected_site.get('lon', 0):.5f}`"
                )

        with col_b:
            if site_type == "candidate":
                render_heading("Grid & MUD Density Telemetry", level=4, emoji="⚡")
                st.markdown(
                    f"**Transmission Gap:** `~{selected_site.get('trans_dist_miles', 0.0)} miles` `[{trans_prov.get('label')}]`"
                )
                st.markdown(f"**Feeder Thermal Headroom:** `{selected_site.get('feeder_headroom_pct', 0.0)}%`")
                st.markdown(
                    f"**Nearest HUD MUD:** `{selected_site.get('nearest_mud_name', 'None')}` "
                    f"(`{selected_site.get('nearest_mud_units', 0):,} units`, "
                    f"~`{selected_site.get('mud_dist_miles', 0.0)}` miles) `[{hud_prov.get('label')}]`"
                )
                st.markdown(f"**Census Tract GEOID:** `{selected_site.get('tract_geoid', 'Unverified')}`")
                st.markdown(f"**Justice40 DAC Status:** `{selected_site.get('j40_status', 'Unverified')}`")
                st.markdown(f"**Justice40 Basis:** `{selected_site.get('j40_basis', 'Unverified')}`")
                st.markdown(f"**IRS Section 30C Status:** `{selected_site.get('section_30c_status', 'Unverified')}`")
                st.markdown(f"**Section 30C Basis:** `{selected_site.get('section_30c_basis', 'Unverified')}`")
                st.markdown(f"**Dataset Vintage:** `{selected_site.get('dataset_vintage', DEFAULT_VINTAGE)}`")
                if not selected_site.get("tract_verified", False):
                    st.warning("Tract eligibility is unverified for this site. IRS Section 30C planning credits are disabled ($0).")

                headroom = selected_site.get("feeder_headroom_pct", 50.0)
                if headroom < 40.0:
                    st.error("Feeder Constraint: High risk of thermal overload. Substation reinforcement required.")
                elif headroom < 70.0:
                    st.warning("Moderate Headroom: Transformer buffering recommended.")
                else:
                    st.success("Stable Feeder Capacity: High hosting capacity available.")
            else:
                render_heading("Operating Grid Anchor Telemetry", level=4, emoji="⚡")
                st.success("Active Load Verified: Fully operational DC Fast Charging hub.")
                st.markdown("**Grid Deficit:** `0.00 miles` (System Baseline Node)")

        with col_c:
            render_heading("Section 30C Tax Credit & ROI Calculator", level=4, emoji="⚙️")
            if site_type == "candidate":
                site_widget_key = (
                    effective_site_id
                    or f"{selected_site.get('site_title', 'site')}_{selected_site.get('source_lat', 0):.4f}_{selected_site.get('source_lon', 0):.4f}"
                )

                ports = st.number_input("Active Ports", min_value=2, max_value=20, value=4, step=2)
                power = st.selectbox("Power per Port", ["150kW", "350kW"])
                pwa_met = st.checkbox(
                    "Prevailing Wage & Apprenticeship (PWA) Met?",
                    value=True,
                    help="Unlocks 30% tax credit rate vs 6% base rate.",
                )

                kw_val = int(power.replace("kW", ""))
                total_mw = (ports * kw_val) / 1000.0

                hw_unit = 55000 if kw_val == 150 else 115000
                tot_hw = ports * hw_unit
                civil_base = 25000 + (ports * 10500)

                stress_score = selected_site.get("real_grid_stress", 50.0)
                mr_base = 35000 + (total_mw * 1000 * 110)
                mr_mult = 1.85 if stress_score >= 80.0 else (1.35 if stress_score >= 65.0 else 1.0)
                tot_mr = mr_base * mr_mult

                gross_capex = tot_hw + tot_mr + civil_base

                # Section 30C Planning Estimate (strictly gated on verified is_30c_eligible)
                tract_verified = bool(selected_site.get("tract_verified", False))
                is_30c_eligible = bool(selected_site.get("is_30c_eligible", False))
                tax_credit = calculate_section_30c_credit(
                    gross_capex=gross_capex,
                    ports=int(ports),
                    pwa_met=bool(pwa_met),
                    is_30c_eligible=is_30c_eligible,
                    tract_verified=tract_verified,
                )

                net_capex = gross_capex - tax_credit

                st.markdown("---")
                st.markdown(f"**Gross CAPEX:** `${int(gross_capex):,}`")
                st.markdown(
                    f"{decorative_icon('🏛️')} **Section 30C Credit (Planning Estimate):** `- ${int(tax_credit):,}`",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"{decorative_icon('💰')} **Net Project CAPEX (Est.):** **`${int(net_capex):,}`**",
                    unsafe_allow_html=True,
                )
                if not tract_verified:
                    st.warning("Section 30C credit forced to $0 because census-tract eligibility is unverified.")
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
                        f"Pre-filled heuristic baseline ({default_util:.1f}%) derived from PennDOT AADT, "
                        "truck mix, HUD MUD density, and nearest-charger gap. Adjust to test scenarios."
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
                        help="Blended commercial energy rate (default $0.15/kWh for DLC/PJM).",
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
                    net_capex=float(net_capex),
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

                st.caption(
                    f"Assumptions: {int(ports)} × {kw_val}kW ports at {util_pct:.1f}% utilization "
                    f"(heuristic baseline {default_util:.1f}% from AADT={int(selected_site.get('aadt_index', DEFAULT_FALLBACK_AADT)):,}, "
                    f"truck={float(selected_site.get('trk_pct', DEFAULT_FALLBACK_TRK_PCT)):.1f}%, "
                    f"MUD={int(selected_site.get('nearest_mud_units', 0)):,} units @ {float(selected_site.get('mud_dist_miles', DEFAULT_FALLBACK_MUD_DIST_MILES)):.1f} mi, "
                    f"charger gap={float(selected_site.get('dist_miles', DEFAULT_FALLBACK_CHARGER_DIST_MILES)):.1f} mi). "
                    "Editable heuristic estimate (not an empirically calibrated forecast); excludes DCF discounting and peak demand charges."
                )

                roi_live_region.announce(
                    f"Section 30C ROI and payback estimate updated for {selected_site.get('site_title', 'Unknown Site')} "
                    f"({ports} ports at {power}, {util_pct:.1f}% utilization): Gross CAPEX ${int(gross_capex):,}, "
                    f"credit planning estimate ${int(tax_credit):,}, net CAPEX ${int(net_capex):,}, "
                    f"annual NOI ${int(round(payback['annual_noi'])):,}, simple payback {payback_str}, "
                    f"5-year ROI {roi_5yr_str}."
                )
            else:
                st.markdown(f"{decorative_icon('✅')} **Grid Capacity:** Verified active load profile.", unsafe_allow_html=True)
                st.markdown(f"{decorative_icon('✅')} **Site Permitting:** Complete and Operational.", unsafe_allow_html=True)
                roi_live_region.announce(
                    f"Active charging hub selected: {selected_site.get('site_title', 'Unknown Site')}."
                )
    else:
        roi_live_region.clear()
        st.info(
            "Select any candidate gas station site or active DCFC hub on the map above, "
            "or choose a site using the keyboard-accessible **Site Selector**, "
            "to load its empirical due diligence dossier here."
        )


if __name__ == "__main__":
    render_app()
            top_highlight = "Transmission stress scores are unavailable because PostGIS transmission data is offline."
    else:
        valid_dist = candidate_df.dropna(subset=["dist_miles"])
        if not valid_dist.empty:
            top_row = valid_dist.sort_values("dist_miles", ascending=False).iloc[0]
            top_highlight = (
                f"Largest EV deficit site: {top_row['site_title']} "
                f"({top_row['dist_miles']} mi to nearest DCFC, status: {top_row['status']})."
            )
        else:
            top_highlight = "EV deficit distances are unavailable because DCFC charger data is offline."
else:
    top_highlight = "No candidate conversion sites match the active filters."

aadt_summary_text = f"{avg_aadt_val:,} vehicles/day" if avg_aadt_val is not None else "Unavailable"
metric_summary_text = f"{metric_val:,}" if metric_val is not None else "Unavailable"

map_summary_text = (
    f"Mode: {visual_mode}. Justice40 DAC filter: {'Enabled' if j40_filter else 'Disabled'}. "
    f"Kinetic arcs: {'Shown' if show_arcs else 'Hidden'}. "
    f"Displaying {len(candidate_df):,} candidate conversion sites ({metric_label}: {metric_summary_text}; "
    f"Justice40 DAC: {j40_eligible_count:,}; IRS 30C eligible: {irs_30c_eligible_count:,}; "
    f"average PennDOT AADT: {aadt_summary_text}), "
    f"{len(chargers_df):,} active DC fast-charging hubs, and {len(trans_df):,} transmission line segments. "
    f"{top_highlight}"
)
render_viz_summary(
    "3D EV Grid Telemetry Map Summary",
    map_summary_text,
    region_label="3D EV Grid Telemetry Map Summary",
)

tab_candidates, tab_chargers = st.tabs(
    [
        f"Candidate Conversion Sites ({len(candidate_df):,})",
        f"Active DCFC Hubs ({len(chargers_df):,})",
    ]
)
with tab_candidates:
    sorted_candidates = (
        candidate_df.sort_values(
            "real_grid_stress" if is_composite_mode else "dist_miles", ascending=False
            "real_grid_stress" if is_composite_mode else "dist_miles",
            ascending=False,
            na_position="last",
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
            "dist_miles": "Nearest DCFC (mi)",
            "trans_dist_miles": "Transmission Gap (mi)",
            "real_grid_stress": "Grid Stress",
            "feeder_headroom_pct": "Feeder Headroom (%)",
            "aadt_index": "PennDOT AADT",
            "trk_pct": "Truck Mix (%)",
            "nearest_mud_name": "Nearest HUD MUD",
            "nearest_mud_units": "MUD Units",
            "tract_geoid": "Census Tract",
            "j40_status": "Justice40 DAC",
            "section_30c_status": "IRS Section 30C",
        },
        formatters={
            "dist_miles": lambda v: f"{float(v):.2f}" if pd.notna(v) else "Unavailable",
            "trans_dist_miles": lambda v: f"{float(v):.2f}" if pd.notna(v) else "Unavailable",
            "real_grid_stress": lambda v: f"{float(v):.1f}" if pd.notna(v) else "Unavailable",
            "aadt_index": lambda v: f"{int(v):,}" if pd.notna(v) else "Unavailable",
            "nearest_mud_units": lambda v: f"{int(v):,}" if pd.notna(v) else "Unavailable",
            "trk_pct": lambda v: f"{float(v):.1f}%" if pd.notna(v) else "Unavailable",
            "feeder_headroom_pct": lambda v: f"{float(v):.1f}%" if pd.notna(v) else "Unavailable",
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
            "lat": lambda v: f"{float(v):.5f}" if pd.notna(v) else "Unavailable",
            "lon": lambda v: f"{float(v):.5f}" if pd.notna(v) else "Unavailable",
        },
        page_size=15,
        key_prefix="ev_chargers_table",
        empty_message="No active DC fast-charging hubs loaded in the current session.",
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
            f"[Candidate] {rec.get('site_title', 'Candidate Site')} — {rec.get('status', 'Candidate')} ({lat_val:.4f}, {lon_val:.4f})"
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
            f"[Active Charger Hub] {rec.get('site_title', 'DCFC Hub')} — {rec.get('ev_network', 'Unknown Network')} ({lat_val:.4f}, {lon_val:.4f})"
            f"[Active Charger Hub] {rec.get('site_title', 'DCFC Hub')} — "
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
# Dynamic Bottom Drawer: Empirical Site Dossier & ROI Engine
# ---------------------------------------------------------
st.markdown("---")
render_heading(
    "Empirical Site Due Diligence Dossier & ROI Engine", level=2, visual_level=3, emoji="📋"
)
render_heading("Empirical Site Due Diligence Dossier & ROI Engine", level=2, emoji="📋")

chosen_site_id = render_synced_selectbox(
    label="Site Selector (Search Candidate Gas Stations & Active Charger Hubs)",
    options=list(site_catalog.keys()),
    format_func=lambda sid: site_labels.get(sid, str(sid)),
    state_prefix="ev_site",
    selector_key="ev_site_selector",
    placeholder="Type to search or select any candidate site or active charger hub...",
    help_text="Keyboard-accessible alternative to selecting candidate gas station sites or active DCFC hubs on the map. Selecting a site updates the dossier and centers the map.",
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
            aadt_text, trk_text = format_traffic_display(selected_site, traffic_prov)
            dist_val = selected_site.get("dist_miles")
            if chargers_unavailable or dist_val is None or pd.isna(dist_val):
                dcfc_display = "`Unavailable`"
            else:
                dcfc_display = f"`{selected_site.get('station_name', 'Unknown')}` (~`{float(dist_val):.2f}` miles)"

            st.markdown(f"**Classification:** {selected_site.get('status', 'N/A')}")
            st.markdown(
                f"**Coordinates:** `{selected_site.get('source_lat', 0):.5f}, {selected_site.get('source_lon', 0):.5f}`"
            )
            st.markdown(
                f"**PennDOT AADT Volume:** `{int(selected_site.get('aadt_index', 5500)):,} vehicles/day` `[{traffic_prov.get('label')}]`"
            )
            st.markdown(
                f"**Commercial Truck Mix:** `{selected_site.get('trk_pct', 6.0)}%` `[{traffic_prov.get('label')}]`"
            )
            st.markdown(
                f"**Nearest DCFC Hub:** `{selected_site.get('station_name', 'None')}` (~`{selected_site.get('dist_miles', 0.0)}` miles) `[{chargers_prov.get('label')}]`"
            )
            st.markdown(f"**PennDOT AADT Volume:** `{aadt_text}` `[{traffic_prov.get('label')}]`")
            st.markdown(f"**Commercial Truck Mix:** `{trk_text}` `[{traffic_prov.get('label')}]`")
            st.markdown(f"**Nearest DCFC Hub:** {dcfc_display} `[{chargers_prov.get('label')}]`")
        else:
            charger_class = (
                "Active Live DCFC Anchor Hub"
                if chargers_prov.get("mode") == "live"
                else f"Bundled Offline DCFC Hub [{chargers_prov.get('label')}]"
            )
            st.markdown(f"**Classification:** {charger_class}")
            st.markdown(f"**Operating Network:** `{selected_site.get('ev_network', 'Unknown')}`")
            st.markdown(
                f"**Coordinates:** `{selected_site.get('lat', 0):.5f}, {selected_site.get('lon', 0):.5f}`"
            )

    with col_b:
        if site_type == "candidate":
            render_heading("Grid & MUD Density Telemetry", level=4, emoji="⚡")
            st.markdown(
                f"**Transmission Gap:** `~{selected_site.get('trans_dist_miles', 0.0)} miles` `[{trans_prov.get('label')}]`"
            )
            st.markdown(
                f"**Feeder Thermal Headroom:** `{selected_site.get('feeder_headroom_pct', 0.0)}%`"
            )
            st.markdown(
                f"**Nearest HUD MUD:** `{selected_site.get('nearest_mud_name', 'None')}` (`{selected_site.get('nearest_mud_units', 0):,} units`, ~`{selected_site.get('mud_dist_miles', 0.0)}` miles) `[{hud_prov.get('label')}]`"
            )
            st.markdown(
                f"**Census Tract GEOID:** `{selected_site.get('tract_geoid', 'Unverified')}`"
            )
            st.markdown(
                f"**Justice40 DAC Status:** `{selected_site.get('j40_status', 'Unverified')}`"
            )
            trans_val = selected_site.get("trans_dist_miles")
            if trans_unavailable or trans_val is None or pd.isna(trans_val):
                trans_display = "`Unavailable`"
            else:
                trans_display = f"`~{float(trans_val):.2f} miles`"

            headroom_val = selected_site.get("feeder_headroom_pct")
            headroom_available = not trans_unavailable and headroom_val is not None and not pd.isna(headroom_val)
            headroom_display = f"`{float(headroom_val):.1f}%`" if headroom_available else "`Unavailable`"

            mud_dist = selected_site.get("mud_dist_miles")
            mud_units = selected_site.get("nearest_mud_units")
            if hud_unavailable or mud_dist is None or pd.isna(mud_dist):
                mud_display = "`Unavailable`"
            else:
                units_str = f"{int(mud_units):,} units" if (mud_units is not None and not pd.isna(mud_units)) else "Unavailable units"
                mud_display = f"`{selected_site.get('nearest_mud_name', 'Unavailable')}` (`{units_str}`, ~`{float(mud_dist):.2f}` miles)"

            st.markdown(f"**Transmission Gap:** {trans_display} `[{trans_prov.get('label')}]`")
            st.markdown(f"**Feeder Thermal Headroom:** {headroom_display}")
            st.markdown(f"**Nearest HUD MUD:** {mud_display} `[{hud_prov.get('label')}]`")
            st.markdown(f"**Census Tract GEOID:** `{selected_site.get('tract_geoid', 'Unverified')}`")
            st.markdown(f"**Justice40 DAC Status:** `{selected_site.get('j40_status', 'Unverified')}`")
            st.markdown(f"**Justice40 Basis:** `{selected_site.get('j40_basis', 'Unverified')}`")
            st.markdown(
                f"**IRS Section 30C Status:** `{selected_site.get('section_30c_status', 'Unverified')}`"
            )
            st.markdown(
                f"**Section 30C Basis:** `{selected_site.get('section_30c_basis', 'Unverified')}`"
            )
            st.markdown(
                f"**Dataset Vintage:** `{selected_site.get('dataset_vintage', DEFAULT_VINTAGE)}`"
            )
            if not selected_site.get("tract_verified", False):
                st.warning(
                    "Tract eligibility is unverified for this site. IRS Section 30C planning credits are disabled ($0)."
                )

            headroom = selected_site.get("feeder_headroom_pct", 50.0)
            if headroom < 40.0:
                st.error(
                    "Feeder Constraint: High risk of thermal overload. Substation reinforcement required."
                )
            elif headroom < 70.0:
                st.warning("Tract eligibility is unverified for this site. IRS Section 30C planning credits are disabled ($0).")

            if not headroom_available:
                st.warning("Feeder Thermal Assessment Incomplete: Transmission line data is unavailable.")
            elif float(headroom_val) < 40.0:
                st.error("Feeder Constraint: High risk of thermal overload. Substation reinforcement required.")
            elif float(headroom_val) < 70.0:
                st.warning("Moderate Headroom: Transformer buffering recommended.")
            else:
                st.success("Stable Feeder Capacity: High hosting capacity available.")
        else:
            render_heading("Operating Grid Anchor Telemetry", level=4, emoji="⚡")
            st.success("Active Load Verified: Fully operational DC Fast Charging hub.")
            st.markdown("**Grid Deficit:** `0.00 miles` (System Baseline Node)")

    with col_c:
        render_heading("Section 30C Tax Credit & ROI Calculator", level=4, emoji="⚙️")
        if site_type == "candidate":
            ports = st.number_input("Active Ports", min_value=2, max_value=20, value=4, step=2)
            power = st.selectbox("Power per Port", ["150kW", "350kW"])
            pwa_met = st.checkbox(
                "Prevailing Wage & Apprenticeship (PWA) Met?",
                value=True,
                help="Unlocks 30% tax credit rate vs 6% base rate.",
            )

            kw_val = int(power.replace("kW", ""))
            total_mw = (ports * kw_val) / 1000.0

            hw_unit = 55000 if kw_val == 150 else 115000
            tot_hw = ports * hw_unit
            civil_base = 25000 + (ports * 10500)

            stress_score = selected_site.get("real_grid_stress", 50.0)
            stress_score = selected_site.get("real_grid_stress")
            stress_verified = not trans_unavailable and stress_score is not None and not pd.isna(stress_score)
            mr_base = 35000 + (total_mw * 1000 * 110)
            if not stress_verified:
                mr_mult = 1.0
                mr_mult_label = "1.0x — Unverified (Transmission Unavailable)"
            elif float(stress_score) >= 80.0:
                mr_mult = 1.85
                mr_mult_label = "1.85x"
            elif float(stress_score) >= 65.0:
                mr_mult = 1.35
                mr_mult_label = "1.35x"
            else:
                mr_mult = 1.0
                mr_mult_label = "1.0x"
            tot_mr = mr_base * mr_mult

            gross_capex = tot_hw + tot_mr + civil_base

            # Section 30C Planning Estimate (strictly gated on verified is_30c_eligible)
            tract_verified = bool(selected_site.get("tract_verified", False))
            is_30c_eligible = bool(selected_site.get("is_30c_eligible", False))
            tax_credit = calculate_section_30c_credit(
                gross_capex=gross_capex,
                ports=int(ports),
                pwa_met=bool(pwa_met),
                is_30c_eligible=is_30c_eligible,
                tract_verified=tract_verified,
            )

            net_capex = gross_capex - tax_credit

            st.markdown("---")
            st.markdown(f"**Make-Ready Multiplier:** `{mr_mult_label}`")
            st.markdown(f"**Gross CAPEX:** `${int(gross_capex):,}`")
            st.markdown(
                f"{decorative_icon('🏛️')} **Section 30C Credit (Planning Estimate):** `- ${int(tax_credit):,}`",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"{decorative_icon('💰')} **Net Project CAPEX (Est.):** **`${int(net_capex):,}`**",
                unsafe_allow_html=True,
            )
            if not stress_verified:
                st.warning(
                    "Transmission stress multiplier is unverified (set to 1.0x baseline) "
                    "because transmission line telemetry is unavailable."
                )
            if not tract_verified:
                st.warning(
                    "Section 30C credit forced to $0 because census-tract eligibility is unverified."
                )
            elif not is_30c_eligible:
                st.info("Site tract is not IRS Section 30C eligible (planning credit = $0).")
            st.caption(
                "Planning estimate based on published IRS census-tract guidance "
                f"({selected_site.get('dataset_vintage', DEFAULT_VINTAGE)}). "
                "Not formal tax or legal advice."
            )
            roi_live_region.announce(
                f"Section 30C ROI planning estimate updated for {selected_site.get('site_title', 'Unknown Site')} "
                f"({ports} ports at {power}): Gross CAPEX ${int(gross_capex):,}, "
                f"credit planning estimate ${int(tax_credit):,}, net CAPEX ${int(net_capex):,}."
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
        "Select any candidate gas station site or active DCFC hub on the map above, or choose a site using the keyboard-accessible **Site Selector**, to load its empirical due diligence dossier here."
        "Select any candidate gas station site or active DCFC hub on the map above, "
        "or choose a site using the keyboard-accessible **Site Selector**, "
        "to load its empirical due diligence dossier here."
    )
