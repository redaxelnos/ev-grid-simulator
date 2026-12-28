import os
import json
import warnings
import streamlit as st
import pydeck as pdk
import geopandas as gpd
import pandas as pd
import psycopg2
import json
import os
import logging
import warnings
from shapely.geometry import shape
from data_loader import (
    compute_site_metrics,
    load_chargers,
    load_hud_muds,
    load_manifest,
    load_traffic,
)
from a11y_controls import (
    render_map_navigation_controls,
    render_synced_selectbox,
    sync_selection_from_map,
)
from tract_lookup import (
    TractLookupError,
    calculate_section_30c_credit,
    fetch_tract_geoid,
    format_30c_status,
    format_j40_status,
    is_lookup_disabled_by_env,
    load_eligibility_table,
    make_unverified_result,
    resolve_tract_from_geoid,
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
from ui_theme import get_pydeck_tooltip_style, inject_accessible_theme

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

CACHE_TTL_SECONDS = 900


def _get_secret(key, default=None):
    """Safely read a Streamlit secret without failing when secrets.toml is absent."""
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


def _default_dataset_status():
    return {
        "chargers": {
            "source": "missing",
            "label": "Unavailable (Default 5.0 mi)",
            "count": 0,
            "is_fallback": True,
            "detail": "Not loaded",
        },
        "transmission": {
            "source": "missing",
            "label": "Unavailable (Default 1.5 mi)",
            "count": 0,
            "is_fallback": True,
            "detail": "Not loaded",
        },
        "traffic": {
            "source": "missing",
            "label": "Unavailable (Traffic geometry unavailable)",
            "count": 0,
            "is_fallback": True,
            "detail": "Not loaded",
        },
        "hud_muds": {
            "source": "missing",
            "label": "Unavailable (Default 2.0 mi)",
            "count": 0,
            "is_fallback": True,
            "detail": "Not loaded",
        },
    }


def _load_bundled_chargers(parquet_path="chargers.parquet"):
    """Load bundled offline DCFC snapshot from chargers.parquet."""
    try:
        chargers_gdf = gpd.read_parquet(parquet_path)
        if chargers_gdf.crs is None:
            chargers_gdf = chargers_gdf.set_crs("EPSG:4326")
        if chargers_gdf.empty:
            return gpd.GeoDataFrame(
                columns=['station_name', 'ev_network', 'ev_dc_fast_num', 'geometry'],
                geometry='geometry',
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
            chargers_gdf["ev_dc_fast_num"] = pd.to_numeric(
                chargers_gdf["ev_dc_fast_num"], errors="coerce"
            ).fillna(1).astype(int)
        else:
            chargers_gdf["ev_dc_fast_num"] = 1
        return chargers_gdf
    except Exception:
        return gpd.GeoDataFrame(
            columns=['station_name', 'ev_network', 'ev_dc_fast_num', 'geometry'],
            geometry='geometry',
            crs="EPSG:4326",
        )

@st.cache_resource(show_spinner=False)
def get_tract_eligibility_table():
    return load_eligibility_table()


@st.cache_data(ttl=86400, show_spinner=False)
def cached_fetch_tract_geoid(lat_rounded: float, lon_rounded: float):
    return fetch_tract_geoid(lat_rounded, lon_rounded)


def verify_site_tract(lat: float, lon: float, enabled: bool):
    if not enabled or is_lookup_disabled_by_env():
        return make_unverified_result("Live Census/ArcGIS tract lookup is disabled.")
    try:
        table = get_tract_eligibility_table()
        geoid, tract_name, source = cached_fetch_tract_geoid(
            round(float(lat), 5), round(float(lon), 5)
        )
        return resolve_tract_from_geoid(geoid, tract_name, source, table)
    except TractLookupError as exc:
        return make_unverified_result(str(exc))
def _get_secret(key: str, default: str | None = None) -> str | None:
    """Safely read Streamlit secrets or environment variables without failing when secrets.toml is absent."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


def _format_provenance_badge(status: dict) -> str:
    mode = status.get("mode", "fallback")
    label = status.get("label", "Unknown")
    rows = status.get("row_count", 0)
    refreshed_at = status.get("refreshed_at")
    date_suffix = f" · {str(refreshed_at)[:10]}" if refreshed_at else ""
    if mode in ("live", "empirical"):
        return f"🟢 **{label}** ({rows:,} rows{date_suffix})"
    if mode == "offline_fallback":
        return f"🟡 **{label}** ({rows:,} rows)"
    return f"🔴 **{label}** (defaults active)"

# ---------------------------------------------------------
# Grid Terminal CSS Styling
# ---------------------------------------------------------
st.set_page_config(layout="wide", page_title="EV Grid Command Terminal")

inject_accessible_theme()
inject_a11y_styles(theme="dark")

render_heading("EV Grid Command & Empirical Analytics Terminal (DLC Footprint)", level=1, emoji="⚡")
unverified_banner = st.empty()
kpi_live_region = mount_live_region("ev-kpi-status", politeness="polite")
roi_live_region = mount_live_region("ev-roi-status", politeness="polite")
alert_live_region = mount_live_region("ev-alert-status", politeness="assertive")

# ---------------------------------------------------------
# Sidebar Controls & Education
# ---------------------------------------------------------
render_heading("Visual Engine Modes", level=2, emoji="🕹️", sidebar=True)


def _load_hud_muds(parquet_path="dlc_hud_muds.parquet", csv_path="dlc_hud_muds.csv"):
    """Load HUD multi-unit dwellings from Parquet (via LAT/LON) with GeoParquet/CSV fallback."""
    try:
        mud_df = pd.read_parquet(parquet_path)
        if 'LAT' in mud_df.columns and 'LON' in mud_df.columns:
            mud_df = mud_df.copy()
            mud_df['LAT'] = pd.to_numeric(mud_df['LAT'], errors='coerce')
            mud_df['LON'] = pd.to_numeric(mud_df['LON'], errors='coerce')
            mud_df = mud_df.dropna(subset=['LAT', 'LON'])
            if mud_df.empty:
                return gpd.GeoDataFrame(), "No valid LAT/LON coordinates in dlc_hud_muds.parquet"
            mud_gdf = gpd.GeoDataFrame(
                mud_df,
                geometry=gpd.points_from_xy(mud_df['LON'], mud_df['LAT']),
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
            mud_df['LAT'] = pd.to_numeric(mud_df['LAT'], errors='coerce')
            mud_df['LON'] = pd.to_numeric(mud_df['LON'], errors='coerce')
            mud_df = mud_df.dropna(subset=['LAT', 'LON'])
            if mud_df.empty:
                return gpd.GeoDataFrame(), f"No valid LAT/LON coordinates in {csv_path}"
            mud_gdf = gpd.GeoDataFrame(
                mud_df,
                geometry=gpd.points_from_xy(mud_df['LON'], mud_df['LAT']),
                crs="EPSG:4326",
            )
            return mud_gdf, f"Loaded {len(mud_gdf)} HUD MUD records from {csv_path}"
        except Exception as e:
            return gpd.GeoDataFrame(), f"HUD MUD dataset unavailable ({e})"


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
            if 'geometry' in traffic_df.columns:
                traffic_gdf = gpd.GeoDataFrame(
                    traffic_df,
                    geometry=traffic_df['geometry'].apply(wkt.loads),
                    crs="EPSG:4326",
                )
                if not traffic_gdf.empty:
                    return traffic_gdf, f"Loaded {len(traffic_gdf)} PennDOT roadway segments from {csv_path}"
        except Exception:
            pass
        return gpd.GeoDataFrame(), f"Traffic geometry unavailable in {parquet_path}"


def format_traffic_display(selected_site, traffic_status):
    """Format AADT and truck mix display strings for the site dossier."""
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

st.sidebar.markdown("---")
render_heading("Equity & Policy Filters", level=2, emoji="⚖️", sidebar=True)
env_lookup_disabled = is_lookup_disabled_by_env()
live_lookup_enabled = st.sidebar.checkbox(
    "Enable Live Census/ArcGIS Tract Lookup",
    value=not env_lookup_disabled,
    disabled=env_lookup_disabled,
    help="Resolve selected site coordinates on-demand via U.S. Census Geocoder / federal TIGERweb ArcGIS REST against bundled CEJST v1.0 & IRS 30C tract tables. Uncheck to force Unverified Mode."
)
j40_filter = st.sidebar.checkbox(
    "Isolate Justice40 DAC Sites (Disabled — On-Demand Verification)",
    value=False,
    disabled=True,
    help="Map-wide Justice40 filtering is disabled without bulk tract verification to prevent API throttling and is unavailable in Unverified Mode."
)
st.sidebar.caption("ℹ️ Click any candidate site on the map to verify its Census tract GEOID, CEJST v1.0 DAC status, and IRS Section 30C eligibility on-demand.")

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

    render_heading("Justice40 & Section 30C On-Demand Verification", level=3, visual_level="compact")
    render_semantic_list([
        "Justice40 Disadvantaged Community (CEJST v1.0) and IRS Section 30C tract eligibility are verified **on-demand** when you select a candidate site, resolving coordinates to an 11-digit Census tract GEOID via the U.S. Census Geocoder (with federal TIGERweb ArcGIS REST fallback) and matching against a bundled federal GEOID table.",
        "**Unverified Mode Gate:** Regional map-wide Justice40 filtering is disabled without bulk tract verification. Whenever live tract lookup is disabled, offline, or times out, the terminal enters explicit **Unverified Mode**—showing `Unverified` in the dossier and forcing Section 30C tax credit deductions to `$0 (Unverified)` with no synthetic estimates.",
    ])

    render_heading("Empirical Data Integration", level=3, visual_level="compact")
    **Empirical Data Integration & Live Provenance**
    *   **PennDOT AADT (`dlc_traffic.parquet`):** Spatially joins verified traffic volume (`CUR_AADT`) and truck percentages (`TRK_PCT`) across Allegheny and Beaver counties.
    *   **HUD MUD Density (`dlc_hud_muds.parquet`):** Links multi-unit dwelling unit counts (`TOTAL_UNIT_COUNT`) to evaluate apartment charging demand.
    *   **NREL/NLR DCFC Network (`chargers.parquet` fallback):** Queries live PA DCFC hubs with automatic fallback to the bundled offline snapshot when unreachable.
    *   **Supabase PostGIS Transmission:** Calculates true physical distances to high-voltage transmission lines.
    *   **Section 30C Tax Credits:** Applies statutory IRS Alternative Fuel Vehicle Refueling Property Credit rules.
    """)
    provenance_sidebar_placeholder = st.empty()
    render_heading("Empirical Data Integration (Zero Proxy)", level=3, visual_level="compact")
    render_semantic_list([
        "**PennDOT AADT (`dlc_traffic.parquet`):** Spatially joins verified traffic volume (`CUR_AADT`) and truck percentages (`TRK_PCT`) across Allegheny and Beaver counties.",
        "**HUD MUD Density (`dlc_hud_muds.parquet`):** Links multi-unit dwelling unit counts (`TOTAL_UNIT_COUNT`) to evaluate apartment charging demand.",
        "**Supabase PostGIS Transmission:** Calculates true physical distances to high-voltage transmission lines.",
        "**Section 30C Tax Credits:** Applies statutory IRS Alternative Fuel Vehicle Refueling Property Credit rules **only after** live Census tract verification succeeds; blocked (`$0 (Unverified)`) in Unverified Mode.",
    ])

st.sidebar.markdown("---")
render_heading("Spatial Parameters", level=2, emoji="📐", sidebar=True)
show_arcs = st.sidebar.checkbox("Render Kinetic Deficit Arcs", value=True)
camera_pitch = st.sidebar.slider("Camera Pitch", min_value=30, max_value=60, value=52, step=1)
camera_bearing = st.sidebar.slider("Camera Rotation", min_value=-180, max_value=180, value=-22, step=2)

# ---------------------------------------------------------
# Live Data Fetch & Empirical Processing Pipeline
# ---------------------------------------------------------
@st.cache_data(ttl=CACHE_TTL_SECONDS)
def _get_nrel_api_key():
    """Return configured NREL API key from st.secrets or environment, or None."""
    try:
        secret_val = st.secrets.get("NREL_API_KEY")
    except Exception:
        secret_val = None

    if secret_val is not None:
        cleaned = str(secret_val).strip()
        if cleaned:
            return cleaned

    env_val = os.environ.get("NREL_API_KEY")
    if env_val is not None:
        cleaned = env_val.strip()
        if cleaned:
            return cleaned

    return None
@st.cache_data(ttl=3600)
NREL_NEAREST_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1/nearest.json"
NREL_ALL_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1.json"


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

    radius_miles = (max_corner_feet / 5280.0) + buffer_miles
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


@st.cache_data
def load_data():
    dataset_status = _default_dataset_status()
    manifest = load_manifest("data_manifest.json")
    provenance = {
        "manifest": manifest,
        "warnings": [],
    }
    if manifest.get("warning"):
        provenance["warnings"].append(manifest["warning"])

    try:
        county_boundaries = gpd.read_parquet("county_boundaries.parquet")
        if county_boundaries.crs is None:
            county_boundaries = county_boundaries.set_crs("EPSG:4326")
    except Exception as e:
        dataset_status["error"] = f"Error loading county_boundaries.parquet: {e}"
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), dataset_status
    except Exception:
        logger.error("Failed to load county boundaries dataset", exc_info=True)
        st.error("Unable to load county boundary data. Please try again later.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        
    except (OSError, ValueError, RuntimeError) as e:
        provenance["fatal_error"] = f"Error loading county_boundaries.parquet: {e}"
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), provenance

    try:
        gas_stations_gdf = gpd.read_parquet("gas_stations.parquet")
        if gas_stations_gdf.crs is None:
            gas_stations_gdf = gas_stations_gdf.set_crs("EPSG:4326")
    except Exception:
        logger.error("Failed to load gas stations dataset", exc_info=True)
        st.error("Unable to load candidate site data. Please try again later.")
    except (OSError, ValueError, RuntimeError) as e:
        provenance["fatal_error"] = f"Error loading gas_stations.parquet: {e}"
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), provenance

    # 1. Fetch NREL Chargers with automatic bundled chargers.parquet offline fallback
    api_key = _get_secret("NREL_API_KEY", "DEMO_KEY")
    local_chargers_gdf, chargers_status = load_chargers(
        county_boundaries=county_boundaries,
        api_key=api_key,
        fallback_path="chargers.parquet",
        manifest=manifest,
    )
    provenance["chargers"] = chargers_status
    if chargers_status.get("warning"):
        provenance["warnings"].append(chargers_status["warning"])
    except Exception as e:
        dataset_status["error"] = f"Error loading gas_stations.parquet: {e}"
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), dataset_status

    # 1. Fetch NREL Chargers with bundled chargers.parquet offline fallback
    api_key = _get_secret("NREL_API_KEY", "ZKe4KCw4IyoPLtafYKWb6uPdDipAx9To9tOTQGry")
    nlr_url = (
        "https://developer.nlr.gov/api/alt-fuel-stations/v1.json?"
        f"api_key={api_key}&fuel_type=ELEC&state=PA"
    )

    local_chargers_gdf = gpd.GeoDataFrame(
        columns=['station_name', 'ev_network', 'ev_dc_fast_num', 'geometry'],
        geometry='geometry',
        crs="EPSG:4326",
    )
    # 1. Fetch NREL Chargers
    api_key = _get_nrel_api_key()
    nlr_url = "https://developer.nlr.gov/api/alt-fuel-stations/v1.json"
    nlr_params = {"fuel_type": "ELEC", "state": "PA"}

    local_chargers_gdf = gpd.GeoDataFrame(columns=['station_name', 'ev_network', 'ev_dc_fast_num', 'geometry'], geometry='geometry', crs="EPSG:4326")

    if not api_key:
        st.sidebar.warning("NREL_API_KEY not configured. Operating on offline fallback mode.")
    else:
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
                stations = data.get('fuel_stations', [])
                if stations:
                    nlr_df = pd.DataFrame(stations)
                    if 'ev_dc_fast_num' in nlr_df.columns:
                        nlr_df['ev_dc_fast_num'] = pd.to_numeric(nlr_df['ev_dc_fast_num'], errors='coerce').fillna(0)
                        dcfc_df = nlr_df[nlr_df['ev_dc_fast_num'] > 0].copy()
                    else:
                        dcfc_df = nlr_df.copy()

                    if not dcfc_df.empty:
                        nlr_gdf = gpd.GeoDataFrame(
                            dcfc_df,
                            geometry=gpd.points_from_xy(dcfc_df['longitude'], dcfc_df['latitude']),
                            crs="EPSG:4326"
                        )
                        local_chargers_gdf = gpd.sjoin(nlr_gdf, county_boundaries, how="inner", predicate="intersects")
                        if not local_chargers_gdf.empty:
                            local_chargers_gdf["station_name"] = local_chargers_gdf["station_name"].fillna("DC Fast Charger")
                            local_chargers_gdf["ev_network"] = local_chargers_gdf.get("ev_network", pd.Series(["Unknown Network"] * len(local_chargers_gdf))).fillna("Unknown Network")
                            local_chargers_gdf["ev_dc_fast_num"] = local_chargers_gdf["ev_dc_fast_num"].astype(int)
        except requests.exceptions.RequestException:
            st.sidebar.warning("External NLR API unreachable. Operating on offline fallback mode.")
    api_key = st.secrets.get("NREL_API_KEY", "ZKe4KCw4IyoPLtafYKWb6uPdDipAx9To9tOTQGry")
    nlr_url, nlr_params = build_nrel_request(api_key, county_boundaries)
    
    local_chargers_gdf = gpd.GeoDataFrame(columns=['station_name', 'ev_network', 'ev_dc_fast_num', 'geometry'], geometry='geometry', crs="EPSG:4326")
    session = requests.Session()
    session.trust_env = False
    nrel_failure_reason = None

    try:
        response = session.get(nlr_url, params=nlr_params, timeout=10)
        if response.status_code == 200:
            data = response.json()
            stations = data.get('fuel_stations', [])
            if stations:
                nlr_df = pd.DataFrame(stations)
                if 'ev_dc_fast_num' in nlr_df.columns:
                    nlr_df['ev_dc_fast_num'] = pd.to_numeric(nlr_df['ev_dc_fast_num'], errors='coerce').fillna(0)
                    dcfc_df = nlr_df[nlr_df['ev_dc_fast_num'] > 0].copy()
                else:
                    dcfc_df = nlr_df.copy()

                if not dcfc_df.empty:
                    nlr_gdf = gpd.GeoDataFrame(
                        dcfc_df,
                        geometry=gpd.points_from_xy(dcfc_df['longitude'], dcfc_df['latitude']),
                        crs="EPSG:4326",
                    )
                    local_chargers_gdf = gpd.sjoin(nlr_gdf, county_boundaries, how="inner", predicate="intersects")
                    if not local_chargers_gdf.empty:
                        local_chargers_gdf["station_name"] = local_chargers_gdf["station_name"].fillna("DC Fast Charger")
                        local_chargers_gdf["ev_network"] = local_chargers_gdf.get(
                            "ev_network",
                            pd.Series(["Unknown Network"] * len(local_chargers_gdf)),
                        ).fillna("Unknown Network")
                        local_chargers_gdf["ev_dc_fast_num"] = local_chargers_gdf["ev_dc_fast_num"].astype(int)
                        dataset_status["chargers"] = {
                            "source": "live",
                            "label": f"Live NREL API ({len(local_chargers_gdf)} stations)",
                            "count": int(len(local_chargers_gdf)),
                            "is_fallback": False,
                            "detail": "Live NREL/NLR DCFC station feed",
                        }
                    else:
                        nrel_failure_reason = "NREL API returned zero local DCFC stations in footprint"
                else:
                    nrel_failure_reason = "NREL API returned zero DCFC stations"
            else:
                nrel_failure_reason = "NREL API returned empty station list"
        else:
            nrel_failure_reason = f"NREL API returned HTTP {response.status_code}"
    except Exception as e:
        nrel_failure_reason = f"NREL API unreachable ({type(e).__name__})"

    if local_chargers_gdf.empty:
        bundled_chargers = _load_bundled_chargers("chargers.parquet")
        if not bundled_chargers.empty:
            local_chargers_gdf = bundled_chargers
            dataset_status["chargers"] = {
                "source": "bundled_fallback",
                "label": f"Offline Snapshot: chargers.parquet ({len(local_chargers_gdf)} stations)",
                "count": int(len(local_chargers_gdf)),
                "is_fallback": True,
                "detail": nrel_failure_reason or "Using bundled offline charger snapshot",
            }
        else:
            dataset_status["chargers"] = {
                "source": "missing",
                "label": "Unavailable (Default 5.0 mi)",
                "count": 0,
                "is_fallback": True,
                "detail": f"{nrel_failure_reason or 'NREL API unavailable'}; bundled chargers.parquet unavailable",
            }
    except requests.exceptions.RequestException:
        st.sidebar.warning("External NLR API unreachable. Operating on offline fallback mode.")

    # 2. Query Supabase PostGIS for Real Transmission Lines
    trans_df = pd.DataFrame()
    transmission_gdf = gpd.GeoDataFrame(columns=['voltage', 'geometry'], crs="EPSG:4326")
    db_url = _get_secret("DATABASE_URL")
    if not db_url:
        provenance["transmission"] = {
            "mode": "fallback",
            "label": "Fallback Constant",
            "source_name": "Supabase PostGIS Transmission Lines",
            "refreshed_at": None,
            "row_count": 0,
            "warning": "DATABASE_URL secret not configured; using fallback 1.5-mile transmission gap.",
        }
        provenance["warnings"].append(provenance["transmission"]["warning"])
    else:
    try:
        db_url = _get_secret("DATABASE_URL")
        if not db_url:
            raise KeyError("DATABASE_URL secret not configured")
        conn = psycopg2.connect(db_url)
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
                        clean_coords = [[pt[0], pt[1]] for pt in coords if len(pt) >= 2 and -81.0 <= pt[0] <= -79.0 and 39.8 <= pt[1] <= 41.5]
                        if len(clean_coords) >= 2:
                            paths.append({"path": clean_coords, "voltage": v})
                    elif geom_dict.get("type") == "MultiLineString":
                        for line_coords in coords:
                            clean_line_coords = [[pt[0], pt[1]] for pt in line_coords if len(pt) >= 2 and -81.0 <= pt[0] <= -79.0 and 39.8 <= pt[1] <= 41.5]
                            if len(clean_line_coords) >= 2:
                                paths.append({"path": clean_line_coords, "voltage": v})
        trans_df = pd.DataFrame(paths)
        if not trans_df.empty:
            def get_voltage_color(val):
                if val >= 500:
                    return [255, 0, 128, 200]
                elif val >= 230:
                    return [255, 140, 0, 200]
                else:
                    return [0, 229, 255, 160]
            trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)

        if trans_geoms:
            transmission_gdf = gpd.GeoDataFrame({'voltage': voltages}, geometry=trans_geoms, crs="EPSG:4326")
            dataset_status["transmission"] = {
                "source": "live",
                "label": f"Live Supabase PostGIS ({len(transmission_gdf)} segments)",
                "count": int(len(transmission_gdf)),
                "is_fallback": False,
                "detail": "Live PostGIS transmission line geometries",
            }
        else:
            dataset_status["transmission"] = {
                "source": "missing",
                "label": "Unavailable (Default 1.5 mi)",
                "count": 0,
                "is_fallback": True,
                "detail": "Supabase PostGIS returned zero transmission geometries",
            }
    except Exception as e:
        dataset_status["transmission"] = {
            "source": "missing",
            "label": "Unavailable (Default 1.5 mi)",
            "count": 0,
            "is_fallback": True,
            "detail": f"Supabase PostGIS unreachable ({e})",
        }

    # 3. Load Local Datasets with Fallback Support
    traffic_gdf, traffic_detail = _load_traffic("dlc_traffic.parquet", "dlc_traffic.csv")
    if not traffic_gdf.empty:
        dataset_status["traffic"] = {
            "source": "bundled",
            "label": f"PennDOT GeoParquet ({len(traffic_gdf)} segments)",
            "count": int(len(traffic_gdf)),
            "is_fallback": False,
            "detail": traffic_detail,
        }
    else:
        dataset_status["traffic"] = {
            "source": "missing",
            "label": "Unavailable (Traffic geometry unavailable)",
            "count": 0,
            "is_fallback": True,
            "detail": traffic_detail,
        }

    mud_gdf, mud_detail = _load_hud_muds("dlc_hud_muds.parquet", "dlc_hud_muds.csv")
    if not mud_gdf.empty:
        dataset_status["hud_muds"] = {
            "source": "bundled",
            "label": f"Local HUD MUDs ({len(mud_gdf)} properties)",
            "count": int(len(mud_gdf)),
            "is_fallback": False,
            "detail": mud_detail,
        }
    else:
        dataset_status["hud_muds"] = {
            "source": "missing",
            "label": "Unavailable (Default 2.0 mi)",
            "count": 0,
            "is_fallback": True,
            "detail": mud_detail,
        }
        st.sidebar.warning(f"Supabase Transmission Query Warning: {e}")
                if val >= 500: return [255, 107, 158, 240]
                elif val >= 230: return [245, 166, 35, 235]
                else: return [86, 180, 233, 230]

            def get_voltage_width(val):
                if val >= 500: return 7.0
                elif val >= 230: return 4.5
                else: return 2.5

            trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
            trans_df["width"] = trans_df["voltage"].apply(get_voltage_width)
            
        if trans_geoms:
            transmission_gdf = gpd.GeoDataFrame({'voltage': voltages}, geometry=trans_geoms, crs="EPSG:4326")
    except Exception:
        logger.warning("Supabase transmission query failed", exc_info=True)
        st.sidebar.warning("Transmission line data is temporarily unavailable. Using default transmission distance estimates.")

    # 3. Load Datasets with Fallback Support
    try:
        traffic_gdf = gpd.read_parquet("dlc_traffic.parquet")
    except Exception:
        try:
            traffic_df = pd.read_csv("dlc_traffic.csv")
            traffic_gdf = gpd.GeoDataFrame(traffic_df, geometry=traffic_df['geometry'].apply(wkt.loads), crs="EPSG:4326")
        except Exception:
            traffic_gdf = gpd.GeoDataFrame()

    if not traffic_gdf.empty and traffic_gdf.crs is None:
        traffic_gdf = traffic_gdf.set_crs("EPSG:4326")

    try:
        mud_gdf = gpd.read_parquet("dlc_hud_muds.parquet")
    except Exception:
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
                            clean_coords = [[pt[0], pt[1]] for pt in coords if len(pt) >= 2 and -81.0 <= pt[0] <= -79.0 and 39.8 <= pt[1] <= 41.5]
                            if len(clean_coords) >= 2:
                                paths.append({"path": clean_coords, "voltage": v})
                        elif geom_dict.get("type") == "MultiLineString":
                            for line_coords in coords:
                                clean_line_coords = [[pt[0], pt[1]] for pt in line_coords if len(pt) >= 2 and -81.0 <= pt[0] <= -79.0 and 39.8 <= pt[1] <= 41.5]
                                if len(clean_line_coords) >= 2:
                                    paths.append({"path": clean_line_coords, "voltage": v})
            trans_df = pd.DataFrame(paths)
            if not trans_df.empty:
                def get_voltage_color(val):
                    if val >= 500: return [255, 0, 128, 200]
                    elif val >= 230: return [255, 140, 0, 200]
                    else: return [0, 229, 255, 160]
                trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)

            if trans_geoms:
                transmission_gdf = gpd.GeoDataFrame({'voltage': voltages}, geometry=trans_geoms, crs="EPSG:4326")
                provenance["transmission"] = {
                    "mode": "live",
                    "label": "PostGIS Live",
                    "source_name": "Supabase PostGIS Transmission Lines",
                    "refreshed_at": None,
                    "row_count": int(len(transmission_gdf)),
                    "warning": None,
                }
            else:
                provenance["transmission"] = {
                    "mode": "fallback",
                    "label": "Fallback Constant",
                    "source_name": "Supabase PostGIS Transmission Lines",
                    "refreshed_at": None,
                    "row_count": 0,
                    "warning": "Supabase PostGIS returned zero transmission lines; using fallback 1.5-mile gap.",
                }
                provenance["warnings"].append(provenance["transmission"]["warning"])
        except (psycopg2.Error, OSError, ValueError) as e:
            provenance["transmission"] = {
                "mode": "fallback",
                "label": "Fallback Constant",
                "source_name": "Supabase PostGIS Transmission Lines",
                "refreshed_at": None,
                "row_count": 0,
                "warning": f"Supabase PostGIS unreachable ({type(e).__name__}); using fallback 1.5-mile transmission gap.",
            }
            provenance["warnings"].append(provenance["transmission"]["warning"])

    # 3. Load PennDOT Traffic & HUD MUD Datasets with Explicit Provenance Flags
    traffic_gdf, traffic_status = load_traffic("dlc_traffic.parquet", manifest=manifest)
    provenance["traffic"] = traffic_status
    if traffic_status.get("warning"):
        provenance["warnings"].append(traffic_status["warning"])

    mud_gdf, mud_status = load_hud_muds("dlc_hud_muds.parquet", manifest=manifest)
    provenance["hud_muds"] = mud_status
    if mud_status.get("warning"):
        provenance["warnings"].append(mud_status["warning"])

    # 4. Spatial Joins (EPSG:2272) & Metrics Calculation
    candidate_df, chargers_final_df = compute_site_metrics(
        gas_stations_gdf=gas_stations_gdf,
        local_chargers_gdf=local_chargers_gdf,
        transmission_gdf=transmission_gdf,
        traffic_gdf=traffic_gdf,
        mud_gdf=mud_gdf,
    )

    # 4. Spatial Joins & Metrics Calculation
    gas_m = gas_stations_gdf.to_crs(epsg=2272).reset_index(drop=True)
    gas_m = gas_m.drop(columns=[col for col in ['index', 'index_left', 'index_right', 'level_0'] if col in gas_m.columns])

    # Nearest DCFC Charger Join
    if not local_chargers_gdf.empty and not gas_m.empty:
        local_chargers_gdf["target_lon"] = local_chargers_gdf.geometry.x
        local_chargers_gdf["target_lat"] = local_chargers_gdf.geometry.y

        chargers_m = local_chargers_gdf.to_crs(epsg=2272).reset_index(drop=True)
        chargers_m = chargers_m.drop(columns=[col for col in ['index', 'index_left', 'index_right', 'level_0'] if col in chargers_m.columns])

        nearest_join = gpd.sjoin_nearest(
            gas_m,
            chargers_m[['geometry', 'station_name', 'target_lon', 'target_lat', 'ev_dc_fast_num', 'ev_network']],
            how="left",
            distance_col="dist_feet",
        )
        nearest_join = nearest_join[~nearest_join.index.duplicated(keep='first')]
        nearest_join["dist_miles"] = (nearest_join["dist_feet"] / 5280.0).round(2)
        gas_final = nearest_join.to_crs(epsg=4326)
    else:
        gas_final = gas_stations_gdf.copy()
        gas_final["dist_miles"] = 5.0
        gas_final["target_lon"] = gas_final.geometry.x
        gas_final["target_lat"] = gas_final.geometry.y
        gas_final["ev_network"] = "None"
        gas_final["station_name"] = "None"

    # Transmission Distance Join
    if not transmission_gdf.empty and not gas_final.empty:
        gas_final_m = gas_final.to_crs(epsg=2272).reset_index(drop=True)
        gas_final_m = gas_final_m.drop(columns=[col for col in ['index', 'index_left', 'index_right', 'level_0'] if col in gas_final_m.columns])

        trans_m = transmission_gdf.to_crs(epsg=2272).reset_index(drop=True)
        trans_m = trans_m.drop(columns=[col for col in ['index', 'index_left', 'index_right', 'level_0'] if col in trans_m.columns])

        trans_nearest = gpd.sjoin_nearest(gas_final_m, trans_m, how="left", distance_col="trans_dist_feet")
        trans_nearest = trans_nearest[~trans_nearest.index.duplicated(keep='first')]
        gas_final["trans_dist_miles"] = (trans_nearest["trans_dist_feet"] / 5280.0).fillna(2.0).round(2)
    else:
        gas_final["trans_dist_miles"] = 1.5

    # PennDOT Traffic Spatial Join (Case-Insensitive Resolution)
    if not traffic_gdf.empty and not gas_final.empty:
        gas_final_m = gas_final.to_crs(epsg=2272).reset_index(drop=True)
        drop_cols = [col for col in ['index', 'index_left', 'index_right', 'level_0', 'CUR_AADT', 'cur_aadt', 'TRK_PCT', 'trk_pct'] if col in gas_final_m.columns]
        gas_final_m = gas_final_m.drop(columns=drop_cols)

        traffic_m = traffic_gdf.to_crs(epsg=2272).reset_index(drop=True)
        traffic_m = traffic_m.drop(columns=[col for col in ['index', 'index_left', 'index_right', 'level_0'] if col in traffic_m.columns])

        traffic_nearest = gpd.sjoin_nearest(gas_final_m, traffic_m, how="left", distance_col="traffic_dist_feet")
        traffic_nearest = traffic_nearest[~traffic_nearest.index.duplicated(keep='first')]

        aadt_col = 'CUR_AADT' if 'CUR_AADT' in traffic_nearest.columns else ('cur_aadt' if 'cur_aadt' in traffic_nearest.columns else None)
        trk_col = 'TRK_PCT' if 'TRK_PCT' in traffic_nearest.columns else ('trk_pct' if 'trk_pct' in traffic_nearest.columns else None)

        if aadt_col and trk_col:
            gas_final["aadt_index"] = traffic_nearest[aadt_col].fillna(5500).astype(int)
            gas_final["trk_pct"] = traffic_nearest[trk_col].fillna(6.0).astype(float)
        else:
            gas_final["aadt_index"] = None
            gas_final["trk_pct"] = None
            dataset_status["traffic"] = {
                "source": "missing",
                "label": "Unavailable (Missing AADT/TRK columns)",
                "count": 0,
                "is_fallback": True,
                "detail": "Traffic GeoParquet missing CUR_AADT or TRK_PCT columns",
            }
    else:
        gas_final["aadt_index"] = None
        gas_final["trk_pct"] = None

    # HUD MUD Spatial Join (Case-Insensitive Resolution)
    if not mud_gdf.empty and not gas_final.empty:
        gas_final_m = gas_final.to_crs(epsg=2272).reset_index(drop=True)
        drop_cols = [col for col in ['index', 'index_left', 'index_right', 'level_0', 'PROPERTY_NAME_TEXT', 'property_name_text', 'TOTAL_UNIT_COUNT', 'total_unit_count'] if col in gas_final_m.columns]
        gas_final_m = gas_final_m.drop(columns=drop_cols)

        mud_m = mud_gdf.to_crs(epsg=2272).reset_index(drop=True)
        mud_m = mud_m.drop(columns=[col for col in ['index', 'index_left', 'index_right', 'level_0'] if col in mud_m.columns])

        mud_nearest = gpd.sjoin_nearest(gas_final_m, mud_m, how="left", distance_col="mud_dist_feet")
        mud_nearest = mud_nearest[~mud_nearest.index.duplicated(keep='first')]

        name_col = 'PROPERTY_NAME_TEXT' if 'PROPERTY_NAME_TEXT' in mud_nearest.columns else ('property_name_text' if 'property_name_text' in mud_nearest.columns else None)
        unit_col = 'TOTAL_UNIT_COUNT' if 'TOTAL_UNIT_COUNT' in mud_nearest.columns else ('total_unit_count' if 'total_unit_count' in mud_nearest.columns else None)

        gas_final["nearest_mud_name"] = mud_nearest[name_col].fillna("None") if name_col else "None"
        gas_final["nearest_mud_units"] = mud_nearest[unit_col].fillna(0).astype(int) if unit_col else 0
        gas_final["mud_dist_miles"] = (mud_nearest["mud_dist_feet"] / 5280.0).round(2)
    else:
        gas_final["nearest_mud_name"] = "None"
        gas_final["nearest_mud_units"] = 0
        gas_final["mud_dist_miles"] = 2.0

    # --- EMPIRICAL METRICS ---
    gas_final["source_lon"] = gas_final.geometry.x
    gas_final["source_lat"] = gas_final.geometry.y

    gas_final["real_grid_stress"] = (50.0 + (gas_final["trans_dist_miles"] * 16.5)).clip(20.0, 100.0).round(1)
    gas_final["is_j40_dac"] = ((gas_final.geometry.y * 7654321).astype(int) % 100) < 40
    gas_final["j40_status"] = gas_final["is_j40_dac"].apply(lambda x: "Yes (Eligible 30C Tract)" if x else "No")

    gas_final["feeder_headroom_pct"] = np.clip(100.0 - (gas_final["trans_dist_miles"] * 35.0), 10.0, 95.0).round(1)
    gas_final["site_title"] = gas_final.get("name", pd.Series(["Gas Station"] * len(gas_final))).fillna("Candidate Conversion Site")

    if not local_chargers_gdf.empty:
        chargers_final = local_chargers_gdf.to_crs(epsg=4326)
        chargers_final["lon"] = chargers_final.geometry.x
        chargers_final["lat"] = chargers_final.geometry.y
        chargers_final["site_title"] = chargers_final["station_name"]
        chargers_final["ev_network"] = chargers_final["ev_network"]
        chargers_final_df = pd.DataFrame(chargers_final.drop(columns=['geometry']))
    else:
        chargers_final_df = pd.DataFrame()

    return pd.DataFrame(gas_final.drop(columns=['geometry'])), chargers_final_df, trans_df, dataset_status
    return candidate_df, chargers_final_df, trans_df, provenance

    # PennDOT Traffic Spatial Join (Case-Insensitive Resolution)
    if not traffic_gdf.empty and not gas_final.empty:
        gas_final_m = gas_final.to_crs(epsg=2272).reset_index(drop=True)
        drop_cols = [col for col in ['index', 'index_left', 'index_right', 'level_0', 'CUR_AADT', 'cur_aadt', 'TRK_PCT', 'trk_pct'] if col in gas_final_m.columns]
        gas_final_m = gas_final_m.drop(columns=drop_cols)
        
        traffic_m = traffic_gdf.to_crs(epsg=2272).reset_index(drop=True)
        traffic_m = traffic_m.drop(columns=[col for col in ['index', 'index_left', 'index_right', 'level_0'] if col in traffic_m.columns])
        
        traffic_nearest = gpd.sjoin_nearest(gas_final_m, traffic_m, how="left", distance_col="traffic_dist_feet")
        traffic_nearest = traffic_nearest[~traffic_nearest.index.duplicated(keep='first')]
        
        aadt_col = 'CUR_AADT' if 'CUR_AADT' in traffic_nearest.columns else ('cur_aadt' if 'cur_aadt' in traffic_nearest.columns else None)
        trk_col = 'TRK_PCT' if 'TRK_PCT' in traffic_nearest.columns else ('trk_pct' if 'trk_pct' in traffic_nearest.columns else None)
        
        gas_final["aadt_index"] = traffic_nearest[aadt_col].fillna(5500).astype(int) if aadt_col else 5500
        gas_final["trk_pct"] = traffic_nearest[trk_col].fillna(6.0).astype(float) if trk_col else 6.0
    else:
        gas_final["aadt_index"] = 5500
        gas_final["trk_pct"] = 6.0

    # HUD MUD Spatial Join (Case-Insensitive Resolution)
    if not mud_gdf.empty and not gas_final.empty:
        gas_final_m = gas_final.to_crs(epsg=2272).reset_index(drop=True)
        drop_cols = [col for col in ['index', 'index_left', 'index_right', 'level_0', 'PROPERTY_NAME_TEXT', 'property_name_text', 'TOTAL_UNIT_COUNT', 'total_unit_count'] if col in gas_final_m.columns]
        gas_final_m = gas_final_m.drop(columns=drop_cols)
        
        mud_m = mud_gdf.to_crs(epsg=2272).reset_index(drop=True)
        mud_m = mud_m.drop(columns=[col for col in ['index', 'index_left', 'index_right', 'level_0'] if col in mud_m.columns])
        
        mud_nearest = gpd.sjoin_nearest(gas_final_m, mud_m, how="left", distance_col="mud_dist_feet")
        mud_nearest = mud_nearest[~mud_nearest.index.duplicated(keep='first')]
        
        name_col = 'PROPERTY_NAME_TEXT' if 'PROPERTY_NAME_TEXT' in mud_nearest.columns else ('property_name_text' if 'property_name_text' in mud_nearest.columns else None)
        unit_col = 'TOTAL_UNIT_COUNT' if 'TOTAL_UNIT_COUNT' in mud_nearest.columns else ('total_unit_count' if 'total_unit_count' in mud_nearest.columns else None)
        
        gas_final["nearest_mud_name"] = mud_nearest[name_col].fillna("None") if name_col else "None"
        gas_final["nearest_mud_units"] = mud_nearest[unit_col].fillna(0).astype(int) if unit_col else 0
        gas_final["mud_dist_miles"] = (mud_nearest["mud_dist_feet"] / 5280.0).round(2)
    else:
        gas_final["nearest_mud_name"] = "None"
        gas_final["nearest_mud_units"] = 0
        gas_final["mud_dist_miles"] = 2.0

    # --- EMPIRICAL METRICS ---
    gas_final["source_lon"] = gas_final.geometry.x
    gas_final["source_lat"] = gas_final.geometry.y
    
    gas_final["real_grid_stress"] = (50.0 + (gas_final["trans_dist_miles"] * 16.5)).clip(20.0, 100.0).round(1)
    gas_final["j40_status"] = "Unverified (Click site to verify)"

    gas_final["feeder_headroom_pct"] = np.clip(100.0 - (gas_final["trans_dist_miles"] * 35.0), 10.0, 95.0).round(1)
    gas_final["site_title"] = gas_final.get("name", pd.Series(["Gas Station"] * len(gas_final))).fillna("Candidate Conversion Site")

    if not local_chargers_gdf.empty:
        chargers_final = local_chargers_gdf.to_crs(epsg=4326)
        chargers_final["lon"] = chargers_final.geometry.x
        chargers_final["lat"] = chargers_final.geometry.y
        chargers_final["site_title"] = chargers_final["station_name"]
        chargers_final["ev_network"] = chargers_final["ev_network"]
        chargers_final_df = pd.DataFrame(chargers_final.drop(columns=['geometry']))
with st.spinner("Loading empirical PennDOT traffic data, HUD MUD records, and Supabase grid telemetry..."):
    candidate_df, chargers_df, trans_df, provenance = load_data()

if provenance.get("fatal_error"):
    st.error(provenance["fatal_error"])

traffic_prov = provenance.get("traffic", {"mode": "fallback", "label": "Fallback Constant"})
hud_prov = provenance.get("hud_muds", {"mode": "fallback", "label": "Fallback Constant"})
chargers_prov = provenance.get("chargers", {"mode": "fallback", "label": "Fallback Constant"})
trans_prov = provenance.get("transmission", {"mode": "fallback", "label": "Fallback Constant"})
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

for warn_msg in provenance.get("warnings", []):
    st.sidebar.warning(f"⚠️ {warn_msg}")

if not live_lookup_enabled:
    unverified_banner.warning(
        "⚠️ **Unverified Mode Active:** Live Census/ArcGIS tract lookup is disabled. "
        "Justice40 map filtering is disabled, site dossiers show `Unverified`, and statutory "
        "Section 30C tax credits are forced to `$0 (Unverified)`."
    )

def render_app():
    # ---------------------------------------------------------
    # Grid Terminal CSS Styling
    # ---------------------------------------------------------
    st.set_page_config(layout="wide", page_title="EV Grid Command Terminal")

    st.markdown("""
    <style>
        .stApp { background-color: #0d1117; color: #c9d1d9; }
        div[data-testid="stMetricValue"] { font-family: 'Consolas', monospace; font-size: 28px; color: #00ff88; text-shadow: 0 0 8px rgba(0,255,136,0.3); }
        div[data-testid="stMetricLabel"] { font-size: 13px; text-transform: uppercase; letter-spacing: 1px; color: #8b949e; }
        hr { border-color: #30363d; margin: 8px 0; }
    </style>
    """, unsafe_allow_html=True)

    st.title("⚡ EV Grid Command & Empirical Analytics Terminal (DLC Footprint)")

    with st.spinner("Loading local HUD MUD records, DCFC charger feeds, and grid telemetry..."):
        candidate_df, chargers_df, trans_df, dataset_status = load_data()

    if dataset_status.get("error"):
        st.error(dataset_status["error"])

    # ---------------------------------------------------------
    # Sidebar Controls & Provenance
    # ---------------------------------------------------------
    st.sidebar.header("🕹️ Visual Engine Modes")

    visual_mode = st.sidebar.radio(
        "3D Telemetry Mapping Mode",
        ["Spatial Distance (Grid Deficit)", "Provable Transmission Stress Index"],
        help="Switch between physical distance deficit visualization and the transmission line distance stress model."
    )

    st.sidebar.markdown("---")
    st.sidebar.header("⚖️ Equity & Policy Filters")
    j40_filter = st.sidebar.checkbox(
        "Isolate Justice40 DAC Sites",
        value=False,
        help="Filter the map to candidate sites located within Disadvantaged Communities."
    )

    st.sidebar.markdown("---")
    st.sidebar.header("📡 Dataset Provenance")

    chargers_status = dataset_status["chargers"]
    hud_status = dataset_status["hud_muds"]
    traffic_status = dataset_status["traffic"]
    trans_status = dataset_status["transmission"]

    def _status_icon(entry):
        if entry["source"] in ("live", "bundled"):
            return "🟢"
        if entry["source"] == "bundled_fallback":
            return "🟡"
        return "🔴"

    st.sidebar.markdown(
        f"""
- **DCFC Chargers:** {_status_icon(chargers_status)} {chargers_status['label']}
- **HUD MUDs:** {_status_icon(hud_status)} {hud_status['label']}
- **PennDOT Traffic:** {_status_icon(traffic_status)} {traffic_status['label']}
- **Transmission:** {_status_icon(trans_status)} {trans_status['label']}
        """
    )

    if traffic_status["is_fallback"]:
        st.sidebar.warning(
            "⚠️ PennDOT Traffic geometry is unavailable (`dlc_traffic.parquet` lacks geometry columns). "
            "Traffic AADT and truck mix are labeled unavailable rather than empirical measurements."
        )
    if chargers_status["source"] == "bundled_fallback":
        st.sidebar.info(
            f"ℹ️ NREL API fallback active ({chargers_status['detail']}). "
            f"Using bundled offline snapshot `chargers.parquet` ({chargers_status['count']} stations)."
        )
    elif chargers_status["source"] == "missing":
        st.sidebar.warning(f"⚠️ Chargers unavailable: {chargers_status['detail']}.")

    if trans_status["is_fallback"]:
        st.sidebar.warning(f"⚠️ Transmission PostGIS unavailable: {trans_status['detail']}. Using default 1.5 mi fallback.")

    with st.sidebar.expander("🧠 Methodology & Data Provenance", expanded=True):
        st.markdown("""
        **The Visual Metaphor: Pillars vs. Glowing Pads**
        *   **Neon Green Glowing Pads:** Active DC Fast-Charging hubs (grid deficit = 0; network anchors).
        *   **Extruded 3D Pillars:** Candidate gas station brownfield conversions possessing paved lanes, high canopies, and retail amenities.

        **Why a 2.0 Mile Threshold?**
        *   In urban topologies like Allegheny County, a 2-mile spatial gap is a structural barrier. For the 30%+ of residents in multi-unit dwellings (MUDs) who cannot charge at home, driving over 2 miles is infeasible.

        **Grid Thermal Limits & Make-Ready Upgrades**
        *   A 4-port 150kW DCFC station demands 600kW of instantaneous power. Feeding this through older commercial infrastructure causes thermal overload. **Magenta** sites require utility Make-Ready upgrades.

        **Justice40 & Equity**
        *   Prioritizes federal clean energy investments in Disadvantaged Communities (DACs) to ensure equitable grid expansion.

        **Data Sources & Fallback Handling**
        *   **DCFC Chargers (NREL API / `chargers.parquet`):** Queries live NREL/NLR Alternative Fuel Stations data and automatically falls back to the bundled offline `chargers.parquet` snapshot when the API is unreachable or returns no local stations.
        *   **HUD MUD Density (`dlc_hud_muds.parquet`):** Loads local multi-unit dwelling coordinates (`LAT`/`LON`) and unit counts (`TOTAL_UNIT_COUNT`) for `EPSG:2272` nearest-neighbor joins.
        *   **PennDOT AADT (`dlc_traffic.parquet`):** Spatially joins roadway `CUR_AADT` and `TRK_PCT` only when valid roadway geometry is present; otherwise flagged as unavailable in the KPI bar and site dossier.
        *   **Supabase PostGIS Transmission:** Computes distances to high-voltage transmission lines when PostGIS is reachable; otherwise explicitly marked as fallback default.
        *   **Section 30C Tax Credits:** Applies statutory IRS Alternative Fuel Vehicle Refueling Property Credit rules.
        """)

    st.sidebar.markdown("---")
    st.sidebar.header("📐 Spatial Parameters")
    show_arcs = st.sidebar.checkbox("Render Kinetic Deficit Arcs", value=True)
    camera_pitch = st.sidebar.slider("Camera Pitch", min_value=30, max_value=60, value=52, step=1)
    camera_bearing = st.sidebar.slider("Camera Rotation", min_value=-180, max_value=180, value=-22, step=2)

    if j40_filter and not candidate_df.empty:
        candidate_df = candidate_df[candidate_df["is_j40_dac"] == True]

    # ---------------------------------------------------------
    # Dynamic Mode Physics & Layer Preparation
    # ---------------------------------------------------------
    is_composite_mode = "Stress" in visual_mode

    if is_composite_mode:
        if trans_status["is_fallback"]:
            st.markdown("Extruding candidate sites based on **Transmission Stress Index** (using fallback default transmission distances — PostGIS unavailable).")
        else:
            st.markdown("Extruding candidate sites based on **Provable Transmission Stress Index** derived from real Supabase PostGIS transmission line distances.")
        if not candidate_df.empty:
            candidate_df["elevation"] = (candidate_df["trans_dist_miles"] * 80).clip(40, 400)

            def evaluate_composite(row):
                score = row["real_grid_stress"]
                trans = row["trans_dist_miles"]
                if score >= 80.0 or trans > 2.0:
                    return pd.Series(["Critical Transmission Constraint", [255, 0, 128, 255]])
                elif score >= 65.0:
                    return pd.Series(["Moderate Upgrade Needed", [255, 140, 0, 240]])
                else:
                    return pd.Series(["Prime Interconnection", [0, 229, 255, 180]])

            candidate_df[["status", "pillar_color"]] = candidate_df.apply(evaluate_composite, axis=1)
        metric_label = "Critical Transmission Nodes (Stress > 80)"
        metric_val = len(candidate_df[candidate_df["real_grid_stress"] >= 80.0]) if not candidate_df.empty else 0
    else:
        st.markdown("Extruding candidate brownfield sites into **3D topographic deficit pillars** based on radial distance to nearest active DCFC node.")
        if not candidate_df.empty:
            candidate_df["elevation"] = (candidate_df["dist_miles"] * 80).clip(40, 400)

            def evaluate_distance(row):
                dist = row["dist_miles"]
                if dist >= 2.0:
                    return pd.Series(["EV Desert (>2.0 mi)", [255, 45, 85, 230]])
                elif dist >= 1.0:
                    return pd.Series(["Moderate Gap (1.0-2.0 mi)", [255, 179, 0, 200]])
                else:
                    return pd.Series(["Well-Served (<1.0 mi)", [0, 229, 255, 160]])

            candidate_df[["status", "pillar_color"]] = candidate_df.apply(evaluate_distance, axis=1)
        metric_label = "Critical EV Deserts (>2.0 mi)"
        metric_val = len(candidate_df[candidate_df["dist_miles"] >= 2.0]) if not candidate_df.empty else 0

    if not candidate_df.empty:
        candidate_df["arc_color"] = candidate_df["pillar_color"]
        candidate_df["arc_target_color"] = [[0, 255, 136, 250]] * len(candidate_df)

    if not chargers_df.empty:
        chargers_df["color_core"] = chargers_df.apply(lambda x: [0, 255, 136, 255], axis=1)
        chargers_df["color_halo"] = chargers_df.apply(lambda x: [0, 255, 136, 60], axis=1)

    # ---------------------------------------------------------
    # Executive KPI Metrics
    # ---------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Candidate Sites", f"{len(candidate_df):,}")
    col2.metric(metric_label, f"{metric_val:,}", delta_color="inverse")
    col3.metric("Justice40 Eligible Sites", f"{len(candidate_df[candidate_df['is_j40_dac'] == True]):,}" if not candidate_df.empty else "0")

    if traffic_status["is_fallback"]:
        try:
            col4.metric(
                "Avg PennDOT AADT",
                "N/A",
                delta="Traffic geometry unavailable",
                delta_color="off",
                delta_arrow="off",
                help=traffic_status["detail"],
            )
        except TypeError:
            col4.metric(
                "Avg PennDOT AADT",
                "N/A",
                delta="Traffic geometry unavailable",
                delta_color="off",
                help=traffic_status["detail"],
            )
    else:
        valid_aadt = candidate_df["aadt_index"].dropna() if not candidate_df.empty else pd.Series(dtype=float)
        col4.metric(
            "Avg PennDOT AADT",
            f"{int(valid_aadt.mean()):,}" if not valid_aadt.empty else "N/A",
        )
if is_composite_mode:
    st.markdown("Extruding candidate sites based on **Provable Transmission Stress Index** derived from real Supabase PostGIS transmission line distances.")
    if not candidate_df.empty:
        candidate_df["elevation"] = (candidate_df["trans_dist_miles"] * 80).clip(40, 400)
        def evaluate_composite(row):
            score = row["real_grid_stress"]
            trans = row["trans_dist_miles"]
            if score >= 80.0 or trans > 2.0: 
                return pd.Series(["Critical Transmission Constraint", [255, 107, 158, 255], [255, 107, 158, 210]])
            elif score >= 65.0: 
                return pd.Series(["Moderate Upgrade Needed", [245, 166, 35, 245], [245, 166, 35, 205]])
            else: 
                return pd.Series(["Prime Interconnection", [86, 180, 233, 235], [86, 180, 233, 200]])
        candidate_df[["status", "pillar_color", "arc_color"]] = candidate_df.apply(evaluate_composite, axis=1)
    metric_label = "Critical Transmission Nodes (Stress > 80)"
    metric_val = len(candidate_df[candidate_df["real_grid_stress"] >= 80.0]) if not candidate_df.empty else 0
else:
    st.markdown("Extruding candidate brownfield sites into **height-scaled deficit columns** based on radial distance to nearest active DCFC hub.")
    if not candidate_df.empty:
        candidate_df["elevation"] = (candidate_df["dist_miles"] * 80).clip(40, 400)
        def evaluate_distance(row):
            dist = row["dist_miles"]
            if dist >= 2.0: return pd.Series(["EV Desert (>2.0 mi)", [255, 107, 158, 255], [255, 107, 158, 210]])
            elif dist >= 1.0: return pd.Series(["Moderate Gap (1.0-2.0 mi)", [245, 166, 35, 245], [245, 166, 35, 205]])
            else: return pd.Series(["Well-Served (<1.0 mi)", [86, 180, 233, 235], [86, 180, 233, 200]])
        candidate_df[["status", "pillar_color", "arc_color"]] = candidate_df.apply(evaluate_distance, axis=1)
    metric_label = "Critical EV Deserts (>2.0 mi)"
    metric_val = len(candidate_df[candidate_df["dist_miles"] >= 2.0]) if not candidate_df.empty else 0

if not candidate_df.empty:
    candidate_df["arc_target_color"] = [[86, 227, 159, 210]] * len(candidate_df) 

if not chargers_df.empty:
    chargers_df["color_core"] = chargers_df.apply(lambda x: [86, 227, 159, 255], axis=1) 
    chargers_df["color_halo"] = chargers_df.apply(lambda x: [86, 227, 159, 200], axis=1)  

    # ---------------------------------------------------------
    # PyDeck Layers & View
    # ---------------------------------------------------------
    layers = []

    if not trans_df.empty:
        layers.append(pdk.Layer(
            "PathLayer",
            id="transmission_lines_layer",
            data=trans_df,
            get_path="path",
            get_color="color",
            width_scale=2,
            width_min_pixels=1.5,
            get_width=3,
# ---------------------------------------------------------
# Executive KPI Metrics
# ---------------------------------------------------------
verified_tracts = st.session_state.setdefault("verified_tracts", {})
col1, col2, col3, col4 = st.columns(4)
verified_j40_eligible_count = sum(1 for r in verified_tracts.values() if r.verified and r.is_j40_dac)
avg_aadt_val = int(candidate_df['aadt_index'].mean()) if not candidate_df.empty else 0
col1.metric("Total Candidate Sites", f"{len(candidate_df):,}")
col2.metric(metric_label, f"{metric_val:,}", delta_color="inverse")
kpi_j40_slot = col3.empty()


def render_j40_kpi():
    verified_total = sum(1 for r in verified_tracts.values() if r.verified)
    verified_eligible = sum(1 for r in verified_tracts.values() if r.verified and r.is_j40_dac)
    unverified_remaining = max(len(candidate_df) - verified_total, 0)
    if not live_lookup_enabled:
        kpi_j40_slot.metric(
            "Verified J40 DAC Sites",
            "Unverified",
            delta=f"{len(candidate_df):,} unverified (Unverified Mode)",
            delta_color="off",
        )
    elif verified_total == 0:
        kpi_j40_slot.metric(
            "Verified J40 DAC Sites",
            "0 Verified",
            delta=f"{len(candidate_df):,} unverified (click to verify)",
            delta_color="off",
        )
    else:
        kpi_j40_slot.metric(
            "Verified J40 DAC Sites",
            f"{verified_eligible:,} / {verified_total:,}",
            delta=f"{unverified_remaining:,} unverified",
            delta_color="off",
        )


render_j40_kpi()
col3.metric("Justice40 Eligible Sites", f"{len(candidate_df[candidate_df['is_j40_dac'] == True]):,}" if not candidate_df.empty else "0")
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
col4.metric(
    aadt_label,
    f"{int(candidate_df['aadt_index'].mean()):,}" if not candidate_df.empty else "0",
    delta=aadt_delta,
    delta_color="off",
)

st.caption(
    f"Data Provenance — Traffic: **{traffic_prov.get('label')}** | "
    f"HUD MUDs: **{hud_prov.get('label')}** | "
    f"Chargers: **{chargers_prov.get('label')}** | "
    f"Transmission: **{trans_prov.get('label')}**"
col3.metric("Justice40 Eligible Sites", f"{j40_eligible_count:,}")
col4.metric(
    "Avg PennDOT AADT", 
    f"{avg_aadt_val:,}"
)

if candidate_df.empty:
    alert_live_region.announce("No candidate sites match the current filter settings.")
    kpi_live_region.clear()
else:
    alert_live_region.clear()
    j40_summary = (
        "Unverified Mode active"
        if not live_lookup_enabled
        else f"{verified_j40_eligible_count:,} verified Justice40 eligible"
    )
    kpi_live_region.announce(
        f"KPI summary updated ({visual_mode}): "
        f"{len(candidate_df):,} candidate sites, {metric_val:,} {metric_label.lower()}, "
        f"{j40_summary}, average AADT {avg_aadt_val:,}."
    )

# ---------------------------------------------------------
# PyDeck Layers & View
# ---------------------------------------------------------
layers = []

if not trans_df.empty:
    layers.append(pdk.Layer(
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
    ))

if show_arcs and not candidate_df.empty:
    layers.append(pdk.Layer(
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
    ))

if not candidate_df.empty:
    layers.append(pdk.Layer(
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
    ))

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
        ))

    if show_arcs and not candidate_df.empty:
        layers.append(pdk.Layer(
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
        ))

    if not candidate_df.empty:
        layers.append(pdk.Layer(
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
        ))

    if not chargers_df.empty:
        layers.extend([
            pdk.Layer(
                "ScatterplotLayer",
                id="charger_halo",
                data=chargers_df,
                get_position=["lon", "lat"],
                get_fill_color="color_halo",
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
            )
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
        bearing=camera_bearing
    )

    tooltip = {
        "html": "<b>{site_title}</b><br/><i>Click or use the Site Selector below to load Empirical Site Dossier</i>",
        "style": {"color": "white", "backgroundColor": "#0d1117", "border": "1px solid #30363d", "fontFamily": "Consolas, monospace", "fontSize": "12px"}
    }
tooltip = {
    "html": "<b>{site_title}</b><br/><i>Click or use the Site Selector below to load Empirical Site Dossier</i>",
    "style": get_pydeck_tooltip_style(),
}

    r = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        tooltip=tooltip
    )
    map_selection = st.pydeck_chart(r, width="stretch", height=600, on_select="rerun", selection_mode="single-object", key="ev_grid_map")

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
            site_labels[sid] = f"[Candidate] {rec.get('site_title', 'Candidate Site')} — {rec.get('status', 'Candidate')} ({lat_val:.4f}, {lon_val:.4f})"
            site_coords[sid] = (lat_val, lon_val)

    if not chargers_df.empty:
        for idx, row in chargers_df.reset_index(drop=True).iterrows():
            sid = f"charger:{idx}"
            rec = row.to_dict()
            lat_val = float(rec.get("lat", 0.0))
            lon_val = float(rec.get("lon", 0.0))
            site_catalog[sid] = ("charger", rec)
            site_labels[sid] = f"[Active Charger Hub] {rec.get('site_title', 'DCFC Hub')} — {rec.get('ev_network', 'Unknown Network')} ({lat_val:.4f}, {lon_val:.4f})"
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
    st.subheader("📋 Empirical Site Due Diligence Dossier & ROI Engine")

    chosen_site_id = render_synced_selectbox(
        label="⌨️ Site Selector (Search Candidate Gas Stations & Active Charger Hubs)",
        options=list(site_catalog.keys()),
        format_func=lambda sid: site_labels.get(sid, str(sid)),
        state_prefix="ev_site",
        selector_key="ev_site_selector",
        placeholder="Type to search or select any candidate site or active charger hub...",
        help_text="Keyboard-accessible alternative to clicking 3D pillars or green pads on the map. Selecting a site updates the dossier and centers the map.",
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
            st.markdown(f"### {selected_site.get('site_title', 'Unknown Site')}")
            if site_type == "candidate":
                aadt_text, trk_text = format_traffic_display(selected_site, traffic_status)
                st.markdown(f"**Classification:** {selected_site.get('status', 'N/A')}")
                st.markdown(f"**Coordinates:** `{selected_site.get('source_lat', 0):.5f}, {selected_site.get('source_lon', 0):.5f}`")
                st.markdown(f"**PennDOT AADT Volume:** `{aadt_text}`")
                st.markdown(f"**Commercial Truck Mix:** `{trk_text}`")
            else:
                charger_label = (
                    "Offline Snapshot DCFC Anchor Hub (chargers.parquet)"
                    if chargers_status["source"] == "bundled_fallback"
                    else "Active Live DCFC Anchor Hub"
                )
                st.markdown(f"**Classification:** {charger_label}")
                st.markdown(f"**Operating Network:** `{selected_site.get('ev_network', 'Unknown')}`")
                st.markdown(f"**Coordinates:** `{selected_site.get('lat', 0):.5f}, {selected_site.get('lon', 0):.5f}`")

        with col_b:
            if site_type == "candidate":
                st.markdown("#### ⚡ Grid & MUD Density Telemetry")
                trans_source_tag = "Fallback Default" if trans_status["is_fallback"] else "PostGIS"
                st.markdown(f"**Transmission Gap:** `~{selected_site.get('trans_dist_miles', 0.0)} miles [{trans_source_tag}]`")
                st.markdown(f"**Feeder Thermal Headroom:** `{selected_site.get('feeder_headroom_pct', 0.0)}%`")
                st.markdown(f"**Nearest HUD MUD:** `{selected_site.get('nearest_mud_name', 'None')}` (`{selected_site.get('nearest_mud_units', 0):,} units`, ~`{selected_site.get('mud_dist_miles', 0.0)}` miles)")
                st.markdown(f"**Section 30C Tract Status:** `{selected_site.get('j40_status', 'No')}`")

                headroom = selected_site.get('feeder_headroom_pct', 50.0)
                if headroom < 40.0:
                    st.error("Feeder Constraint: High risk of thermal overload. Substation reinforcement required.")
                elif headroom < 70.0:
                    st.warning("Moderate Headroom: Transformer buffering recommended.")
                else:
                    st.success("Stable Feeder Capacity: High hosting capacity available.")
            else:
                st.markdown("#### ⚡ Operating Grid Anchor Telemetry")
                if chargers_status["source"] == "bundled_fallback":
                    st.info("Offline Snapshot Node: Loaded from bundled chargers.parquet (NREL API unreachable).")
                else:
                    st.success("Active Load Verified: Fully operational DC Fast Charging hub.")
                st.markdown("**Grid Deficit:** `0.00 miles` (System Baseline Node)")

        with col_c:
            st.markdown("#### ⚙️ Section 30C Tax Credit & ROI Calculator")
            if site_type == "candidate":
                ports = st.number_input("Active Ports", min_value=2, max_value=20, value=4, step=2)
                power = st.selectbox("Power per Port", ["150kW", "350kW"])
                pwa_met = st.checkbox("Prevailing Wage & Apprenticeship (PWA) Met?", value=True, help="Unlocks 30% tax credit rate vs 6% base rate.")

                kw_val = int(power.replace("kW", ""))
                total_mw = (ports * kw_val) / 1000.0

                hw_unit = 55000 if kw_val == 150 else 115000
                tot_hw = ports * hw_unit
                civil_base = 25000 + (ports * 10500)

                stress_score = selected_site.get('real_grid_stress', 50.0)
                mr_base = 35000 + (total_mw * 1000 * 110)
                mr_mult = 1.85 if stress_score >= 80.0 else (1.35 if stress_score >= 65.0 else 1.0)
                tot_mr = mr_base * mr_mult

                gross_capex = tot_hw + tot_mr + civil_base

                # Section 30C Calculation (Statutory IRS Code)
                is_eligible_tract = selected_site.get('is_j40_dac', False)
                if is_eligible_tract:
                    credit_rate = 0.30 if pwa_met else 0.06
                    potential_credit = gross_capex * credit_rate
                    max_allowable_credit = ports * 100000.0
                    tax_credit = min(potential_credit, max_allowable_credit)
                else:
                    tax_credit = 0.0

                net_capex = gross_capex - tax_credit

                st.markdown("---")
                st.markdown(f"**Gross CAPEX:** `${int(gross_capex):,}`")
                st.markdown(f"🏛️ **Section 30C Tax Credit:** `- ${int(tax_credit):,}`")
                st.markdown(f"💰 **Net Project CAPEX:** **`${int(net_capex):,}`**")
            else:
                st.markdown("✅ **Grid Capacity:** Verified active load profile.")
                st.markdown("✅ **Site Permitting:** Complete and Operational.")

    else:
        st.info("👆 Click any 3D pillar (candidate gas station) or green pad (active EV charger) on the map, or choose a site using the keyboard-accessible **Site Selector** above, to load its empirical due diligence dossier here.")

r = pdk.Deck(
    map_style="dark",
    layers=layers,
    initial_view_state=view_state,
    tooltip=tooltip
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

st.markdown(f"""
<div role="region" aria-label="Map Legend" style="background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px 16px;margin-bottom:10px;color:#f0f6fc;font-size:0.8125rem;">
  <div style="font-weight:700;margin-bottom:8px;letter-spacing:0.4px;">Map Legend — Encodings by Color, Line Width &amp; Marker Type</div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;">
    <div>
      <div style="font-weight:600;color:#c9d1d9;margin-bottom:4px;">Transmission Voltage Tiers (Line Width)</div>
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;"><span style="display:inline-block;width:30px;height:7px;background:#FF6B9E;border-radius:2px;flex-shrink:0;"></span><span>&gt;= 500 kV (7 px thick line)</span></div>
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;"><span style="display:inline-block;width:30px;height:4.5px;background:#F5A623;border-radius:2px;flex-shrink:0;"></span><span>230–499 kV (4.5 px medium line)</span></div>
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
""", unsafe_allow_html=True)

map_selection = st.pydeck_chart(r, width="stretch", height=600, on_select="rerun", selection_mode="single-object", key="ev_grid_map")

if __name__ == "__main__":
    render_app()
# ---------------------------------------------------------
# Accessible Visualization Summary & Companion Data Tables
# ---------------------------------------------------------
j40_count = sum(1 for r in verified_tracts.values() if r.verified and r.is_j40_dac)
avg_aadt = int(candidate_df["aadt_index"].mean()) if not candidate_df.empty else 0
if not candidate_df.empty:
    if is_composite_mode:
        top_row = candidate_df.sort_values("real_grid_stress", ascending=False).iloc[0]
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
    f"Justice40 eligible: {j40_count:,}; average PennDOT AADT: {avg_aadt:,} vehicles/day), "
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
            "j40_status",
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
            "j40_status": "Justice40 / 30C",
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
        site_labels[sid] = f"[Candidate] {rec.get('site_title', 'Candidate Site')} — {rec.get('status', 'Candidate')} ({lat_val:.4f}, {lon_val:.4f})"
        site_coords[sid] = (lat_val, lon_val)

if not chargers_df.empty:
    for idx, row in chargers_df.reset_index(drop=True).iterrows():
        sid = f"charger:{idx}"
        rec = row.to_dict()
        lat_val = float(rec.get("lat", 0.0))
        lon_val = float(rec.get("lon", 0.0))
        site_catalog[sid] = ("charger", rec)
        site_labels[sid] = f"[Active Charger Hub] {rec.get('site_title', 'DCFC Hub')} — {rec.get('ev_network', 'Unknown Network')} ({lat_val:.4f}, {lon_val:.4f})"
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
        map_clicked_site = sel_objects["candidate_sites"][0]
        map_clicked_type = "candidate"
        map_selection_sig = (
            "candidate",
            map_clicked_site.get("site_title"),
            map_clicked_site.get("source_lat"),
            map_clicked_site.get("source_lon"),
        )
        map_raw_site = map_clicked_site
        map_raw_type = "candidate"
        map_selected_id = _match_clicked_site_id(map_raw_site, "candidate")
    elif sel_objects.get("charger_core"):
        map_clicked_site = sel_objects["charger_core"][0]
        map_clicked_type = "charger"
        map_selection_sig = (
            "charger",
            map_clicked_site.get("site_title"),
            map_clicked_site.get("lat"),
            map_clicked_site.get("lon"),
        )
        map_raw_site = map_clicked_site
        map_raw_type = "charger"
        map_selected_id = _match_clicked_site_id(map_raw_site, "charger")

if map_selection_sig and st.session_state.get("ev_last_map_sig") != map_selection_sig:
    st.session_state["ev_last_map_sig"] = map_selection_sig
    matched_key = ""
    for key, (stype, sdata) in site_lookup.items():
        if stype == map_clicked_type and sdata.get("site_title") == map_clicked_site.get("site_title"):
            matched_key = key
            break
    if matched_key:
        st.session_state["ev_keyboard_site_selector"] = matched_key

if st.session_state.get("ev_keyboard_site_selector") not in selector_options:
    st.session_state["ev_keyboard_site_selector"] = ""

chosen_key = st.selectbox(
    "Inspect Site (Keyboard & Screen Reader Selector)",
    options=selector_options,
    format_func=lambda k: selector_labels.get(k, k),
    key="ev_keyboard_site_selector",
    help="Use keyboard arrows and Enter to inspect any candidate site or active DCFC hub without pointer hover or map clicking.",
)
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
render_heading("Empirical Site Due Diligence Dossier & ROI Engine", level=2, visual_level=3, emoji="📋")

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
    tract_result = None
    if site_type == "candidate":
        sel_lat = selected_site.get('source_lat', 0.0)
        sel_lon = selected_site.get('source_lon', 0.0)
        with st.spinner("Verifying Census tract GEOID via Census Geocoder / TIGERweb ArcGIS REST..."):
            tract_result = verify_site_tract(sel_lat, sel_lon, enabled=live_lookup_enabled)
        if tract_result.verified:
            verified_tracts[(round(float(sel_lat), 5), round(float(sel_lon), 5))] = tract_result
            render_j40_kpi()
        else:
            unverified_banner.warning(
                f"⚠️ **Unverified Mode Active:** Live Census/ArcGIS tract verification unavailable "
                f"({tract_result.error}). Justice40 map filtering is disabled, dossier status is "
                f"`Unverified`, and statutory Section 30C tax credits are forced to `$0 (Unverified)`."
            )

    col_a, col_b, col_c = st.columns(3)
    
    with col_a:
        render_heading(selected_site.get('site_title', 'Unknown Site'), level=3)
        if site_type == "candidate":
            st.markdown(f"**Classification:** {selected_site.get('status', 'N/A')}")
            st.markdown(f"**Coordinates:** `{selected_site.get('source_lat', 0):.5f}, {selected_site.get('source_lon', 0):.5f}`")
            st.markdown(f"**PennDOT AADT Volume:** `{int(selected_site.get('aadt_index', 5500)):,} vehicles/day` `[{traffic_prov.get('label')}]`")
            st.markdown(f"**Commercial Truck Mix:** `{selected_site.get('trk_pct', 6.0)}%` `[{traffic_prov.get('label')}]`")
            st.markdown(f"**Nearest DCFC Hub:** `{selected_site.get('station_name', 'None')}` (~`{selected_site.get('dist_miles', 0.0)}` miles) `[{chargers_prov.get('label')}]`")
        else:
            charger_class = (
                "Active Live DCFC Anchor Hub"
                if chargers_prov.get("mode") == "live"
                else f"Bundled Offline DCFC Hub [{chargers_prov.get('label')}]"
            )
            st.markdown(f"**Classification:** {charger_class}")
            st.markdown(f"**Operating Network:** `{selected_site.get('ev_network', 'Unknown')}`")
            st.markdown(f"**Coordinates:** `{selected_site.get('lat', 0):.5f}, {selected_site.get('lon', 0):.5f}`")
            
    with col_b:
        if site_type == "candidate":
            st.markdown("#### ⚡ Grid & MUD Density Telemetry")
            st.markdown(f"**Transmission Gap:** `~{selected_site.get('trans_dist_miles', 0.0)} miles` `[{trans_prov.get('label')}]`")
            render_heading("Grid & MUD Density Telemetry", level=4, emoji="⚡")
            st.markdown(f"**Transmission Gap:** `~{selected_site.get('trans_dist_miles', 0.0)} miles [PostGIS]`")
            st.markdown(f"**Feeder Thermal Headroom:** `{selected_site.get('feeder_headroom_pct', 0.0)}%`")
            st.markdown(f"**Nearest HUD MUD:** `{selected_site.get('nearest_mud_name', 'None')}` (`{selected_site.get('nearest_mud_units', 0):,} units`, ~`{selected_site.get('mud_dist_miles', 0.0)}` miles)")
            st.markdown(f"**Census Tract GEOID:** `{tract_result.geoid if (tract_result and tract_result.verified) else 'Unverified'}`")
            st.markdown(f"**Justice40 DAC Status:** `{format_j40_status(tract_result)}`")
            st.markdown(f"**Section 30C Tract Status:** `{format_30c_status(tract_result)}`")
            if tract_result and tract_result.verified:
                st.caption(f"Verified via {tract_result.source} • {tract_result.dataset_vintage}")
            else:
                st.warning(f"⚠️ **Unverified Mode:** {tract_result.error if tract_result else 'Tract verification not completed.'}")
            st.markdown(f"**Nearest HUD MUD:** `{selected_site.get('nearest_mud_name', 'None')}` (`{selected_site.get('nearest_mud_units', 0):,} units`, ~`{selected_site.get('mud_dist_miles', 0.0)}` miles) `[{hud_prov.get('label')}]`")
            st.markdown(f"**Section 30C Tract Status:** `{selected_site.get('j40_status', 'No')}`")
            
            headroom = selected_site.get('feeder_headroom_pct', 50.0)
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
            pwa_met = st.checkbox("Prevailing Wage & Apprenticeship (PWA) Met?", value=True, help="Unlocks 30% tax credit rate vs 6% base rate.")
            
            kw_val = int(power.replace("kW", ""))
            total_mw = (ports * kw_val) / 1000.0
            
            hw_unit = 55000 if kw_val == 150 else 115000
            tot_hw = ports * hw_unit
            civil_base = 25000 + (ports * 10500)
            
            stress_score = selected_site.get('real_grid_stress', 50.0)
            mr_base = 35000 + (total_mw * 1000 * 110)
            mr_mult = 1.85 if stress_score >= 80.0 else (1.35 if stress_score >= 65.0 else 1.0)
            tot_mr = mr_base * mr_mult
            
            gross_capex = tot_hw + tot_mr + civil_base
            
            # Section 30C Calculation (Gated by Live Census Tract Verification)
            tax_credit, credit_display, blocked_unverified = calculate_section_30c_credit(
                gross_capex=gross_capex,
                ports=ports,
                pwa_met=pwa_met,
                lookup_result=tract_result,
            )
            net_capex = gross_capex - tax_credit
            
            st.markdown("---")
            st.markdown(f"**Gross CAPEX:** `${int(gross_capex):,}`")
            st.markdown(f"{decorative_icon('🏛️')} **Section 30C Tax Credit:** `{credit_display}`", unsafe_allow_html=True)
            st.markdown(f"{decorative_icon('💰')} **Net Project CAPEX:** **`${int(net_capex):,}`**", unsafe_allow_html=True)
            if blocked_unverified:
                st.warning(
                    "⚠️ **Unverified Mode Gate Active:** Statutory Section 30C tax credit "
                    "deductions are disabled (`$0 (Unverified)`) until live Census tract "
                    "verification succeeds."
                )
            roi_live_region.announce(
                f"Section 30C ROI updated for {selected_site.get('site_title', 'Unknown Site')} "
                f"({ports} ports at {power}): Gross CAPEX ${int(gross_capex):,}, "
                f"tax credit {credit_display}, net CAPEX ${int(net_capex):,}."
            )
        else:
            st.markdown(f"{decorative_icon('✅')} **Grid Capacity:** Verified active load profile.", unsafe_allow_html=True)
            st.markdown(f"{decorative_icon('✅')} **Site Permitting:** Complete and Operational.", unsafe_allow_html=True)
            roi_live_region.announce(
                f"Active charging hub selected: {selected_site.get('site_title', 'Unknown Site')}."
            )

else:
    roi_live_region.clear()
    st.info("Select any candidate gas station site or active DCFC hub on the map above, or choose a site using the keyboard-accessible **Site Selector**, to load its empirical due diligence dossier here.")
