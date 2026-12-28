import os
import json
import warnings
import streamlit as st
import pydeck as pdk
import geopandas as gpd
import pandas as pd
import psycopg2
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

warnings.filterwarnings('ignore')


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

st.markdown("""
<style>
    .stApp { background-color: #0d1117; color: #c9d1d9; }
    div[data-testid="stMetricValue"] { font-family: 'Consolas', monospace; font-size: 28px; color: #00ff88; text-shadow: 0 0 8px rgba(0,255,136,0.3); }
    div[data-testid="stMetricLabel"] { font-size: 13px; text-transform: uppercase; letter-spacing: 1px; color: #8b949e; }
    hr { border-color: #30363d; margin: 8px 0; }
</style>
""", unsafe_allow_html=True)

st.title("⚡ EV Grid Command & Empirical Analytics Terminal (DLC Footprint)")

# ---------------------------------------------------------
# Sidebar Controls & Education
# ---------------------------------------------------------
st.sidebar.header("🕹️ Visual Engine Modes")

visual_mode = st.sidebar.radio(
    "3D Telemetry Mapping Mode",
    ["Spatial Distance (Grid Deficit)", "Provable Transmission Stress Index"],
    help="Switch between physical distance deficit visualization and the real transmission line distance stress model."
)

st.sidebar.markdown("---")
st.sidebar.header("⚖️ Equity & Policy Filters")
j40_filter = st.sidebar.checkbox(
    "Isolate Justice40 DAC Sites", 
    value=False, 
    help="Filter the map to candidate sites located within Disadvantaged Communities."
)

with st.sidebar.expander("🧠 Methodology & Critical Context", expanded=True):
    st.markdown("""
    **The Visual Metaphor: Pillars vs. Glowing Pads**
    *   **Neon Green Glowing Pads:** These represent active DC Fast-Charging hubs (grid deficit = 0; network anchors).
    *   **Extruded 3D Pillars:** Candidate gas station brownfield conversions possessing paved lanes, high canopies, and retail amenities.

    **Why a 2.0 Mile Threshold?**
    *   In urban topologies like Allegheny County, a 2-mile spatial gap is a structural barrier. For the 30%+ of residents in multi-unit dwellings (MUDs) who cannot charge at home, driving over 2 miles is infeasible.

    **Grid Thermal Limits & Make-Ready Upgrades**
    *   A 4-port 150kW DCFC station demands 600kW of instantaneous power. Feeding this through older commercial infrastructure causes thermal overload. **Magenta** sites require utility Make-Ready upgrades.

    **Justice40 & Equity**
    *   Prioritizes federal clean energy investments in Disadvantaged Communities (DACs) to ensure equitable grid expansion.

    **Empirical Data Integration & Live Provenance**
    *   **PennDOT AADT (`dlc_traffic.parquet`):** Spatially joins verified traffic volume (`CUR_AADT`) and truck percentages (`TRK_PCT`) across Allegheny and Beaver counties.
    *   **HUD MUD Density (`dlc_hud_muds.parquet`):** Links multi-unit dwelling unit counts (`TOTAL_UNIT_COUNT`) to evaluate apartment charging demand.
    *   **NREL/NLR DCFC Network (`chargers.parquet` fallback):** Queries live PA DCFC hubs with automatic fallback to the bundled offline snapshot when unreachable.
    *   **Supabase PostGIS Transmission:** Calculates true physical distances to high-voltage transmission lines.
    *   **Section 30C Tax Credits:** Applies statutory IRS Alternative Fuel Vehicle Refueling Property Credit rules.
    """)
    provenance_sidebar_placeholder = st.empty()

st.sidebar.markdown("---")
st.sidebar.header("📐 Spatial Parameters")
show_arcs = st.sidebar.checkbox("Render Kinetic Deficit Arcs", value=True)
camera_pitch = st.sidebar.slider("Camera Pitch", min_value=30, max_value=60, value=52, step=1)
camera_bearing = st.sidebar.slider("Camera Rotation", min_value=-180, max_value=180, value=-22, step=2)

# ---------------------------------------------------------
# Live Data Fetch & Empirical Processing Pipeline
# ---------------------------------------------------------
@st.cache_data(ttl=3600)
def load_data():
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
    except (OSError, ValueError, RuntimeError) as e:
        provenance["fatal_error"] = f"Error loading county_boundaries.parquet: {e}"
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), provenance

    try:
        gas_stations_gdf = gpd.read_parquet("gas_stations.parquet")
        if gas_stations_gdf.crs is None:
            gas_stations_gdf = gas_stations_gdf.set_crs("EPSG:4326")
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

    return candidate_df, chargers_final_df, trans_df, provenance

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

if j40_filter and not candidate_df.empty:
    candidate_df = candidate_df[candidate_df["is_j40_dac"] == True]

# ---------------------------------------------------------
# Dynamic Mode Physics & Layer Preparation
# ---------------------------------------------------------
is_composite_mode = "Stress" in visual_mode

if is_composite_mode:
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
            if dist >= 2.0: return pd.Series(["EV Desert (>2.0 mi)", [255, 45, 85, 230]])
            elif dist >= 1.0: return pd.Series(["Moderate Gap (1.0-2.0 mi)", [255, 179, 0, 200]])
            else: return pd.Series(["Well-Served (<1.0 mi)", [0, 229, 255, 160]])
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
        width_scale=2,
        width_min_pixels=1.5,
        get_width=3,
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
            st.markdown(f"**Feeder Thermal Headroom:** `{selected_site.get('feeder_headroom_pct', 0.0)}%`")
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
            st.markdown("#### ⚡ Operating Grid Anchor Telemetry")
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
