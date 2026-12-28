import ast
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import geopandas as gpd
import pandas as pd
import pytest
import requests
from shapely.geometry import LineString
from streamlit.testing.v1 import AppTest

import grid_simulator

REPO_DIR = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def clear_streamlit_cache_and_cwd(monkeypatch):
    monkeypatch.chdir(REPO_DIR)
    grid_simulator.load_data.clear()
    yield
    grid_simulator.load_data.clear()


def test_load_data_has_cache_ttl():
    """@st.cache_data on load_data() must configure a positive ttl."""
    source = (REPO_DIR / "grid_simulator.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    load_data_node = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "load_data"
    )
    cache_decorators = [
        dec
        for dec in load_data_node.decorator_list
        if isinstance(dec, ast.Call)
        and isinstance(dec.func, ast.Attribute)
        and dec.func.attr == "cache_data"
    ]
    assert cache_decorators, "load_data() must be decorated with @st.cache_data(...)"
    ttl_kw = next((kw for kw in cache_decorators[0].keywords if kw.arg == "ttl"), None)
    assert ttl_kw is not None, "@st.cache_data must specify a ttl parameter"
    assert grid_simulator.CACHE_TTL_SECONDS > 0


def test_load_hud_muds_loads_all_85_rows():
    """All 85 HUD MUD rows load from dlc_hud_muds.parquet with EPSG:4326 point geometry."""
    mud_gdf, detail = grid_simulator._load_hud_muds("dlc_hud_muds.parquet")
    assert len(mud_gdf) == 85
    assert mud_gdf.crs is not None and mud_gdf.crs.to_epsg() == 4326
    assert not mud_gdf.geometry.isna().any()
    assert "85" in detail


def test_load_hud_muds_drops_null_lat_lon(tmp_path):
    """Rows with null LAT or LON are dropped before constructing point geometry."""
    sample_df = pd.DataFrame(
        {
            "PROPERTY_NAME_TEXT": ["Valid Apt", "Missing Lat", "Missing Lon"],
            "TOTAL_UNIT_COUNT": [120, 50, 80],
            "LAT": [40.4406, None, 40.45],
            "LON": [-79.9959, -79.99, None],
        }
    )
    parquet_path = tmp_path / "hud_test.parquet"
    sample_df.to_parquet(parquet_path)

    mud_gdf, _ = grid_simulator._load_hud_muds(str(parquet_path))
    assert len(mud_gdf) == 1
    assert mud_gdf.iloc[0]["PROPERTY_NAME_TEXT"] == "Valid Apt"
    assert mud_gdf.crs.to_epsg() == 4326


@pytest.mark.parametrize(
    "mock_behavior",
    ["exception", "non_200", "zero_local_dcfc"],
)
def test_offline_charger_fallback_and_hud_join(mock_behavior):
    """When NREL API fails, returns non-200, or has 0 local DCFCs, load_data() falls back to chargers.parquet."""
    mock_session = MagicMock()
    if mock_behavior == "exception":
        mock_session.get.side_effect = requests.exceptions.ConnectionError("NREL offline")
    elif mock_behavior == "non_200":
        resp = MagicMock()
        resp.status_code = 503
        mock_session.get.return_value = resp
    elif mock_behavior == "zero_local_dcfc":
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "fuel_stations": [
                {
                    "station_name": "Far Away Charger",
                    "ev_network": "TestNet",
                    "ev_dc_fast_num": 4,
                    "latitude": 39.9526,  # Philadelphia (outside Allegheny/Beaver)
                    "longitude": -75.1652,
                }
            ]
        }
        mock_session.get.return_value = resp

    with (
        patch("grid_simulator.requests.Session", return_value=mock_session),
        patch(
            "grid_simulator._get_secret",
            side_effect=lambda k, d=None: (
                "test-nrel-key" if k == "NREL_API_KEY" else (None if k == "DATABASE_URL" else d)
            ),
        ),
    ):
        candidate_df, chargers_df, trans_df, dataset_status = grid_simulator.load_data()

    # Offline charger fallback checks
    assert len(chargers_df) == 5
    assert dataset_status["chargers"]["source"] == "bundled_fallback"
    assert dataset_status["chargers"]["is_fallback"] is True
    assert dataset_status["chargers"]["count"] == 5
    assert candidate_df["dist_miles"].nunique() > 1
    assert not (candidate_df["dist_miles"] == 5.0).all()

    # HUD MUD join checks
    assert dataset_status["hud_muds"]["source"] == "bundled"
    assert dataset_status["hud_muds"]["is_fallback"] is False
    assert dataset_status["hud_muds"]["count"] == 85
    assert candidate_df["nearest_mud_name"].nunique() > 1
    assert candidate_df["nearest_mud_units"].nunique() > 1
    assert candidate_df["mud_dist_miles"].nunique() > 1
    assert not (candidate_df["nearest_mud_name"] == "None").all()

    # Traffic provenance checks (upgraded dlc_traffic.parquet on main includes roadway geometry)
    assert dataset_status["traffic"]["source"] == "bundled"
    assert dataset_status["traffic"]["is_fallback"] is False
    assert dataset_status["traffic"]["count"] > 0
    assert candidate_df["aadt_index"].nunique() > 1
    assert candidate_df["trk_pct"].nunique() > 1

    # Transmission provenance checks (no DATABASE_URL configured)
    assert dataset_status["transmission"]["source"] == "missing"
    assert dataset_status["transmission"]["is_fallback"] is True
    assert trans_df.empty


def test_live_nrel_api_success():
    """When NREL API returns local DCFC stations, chargers are marked live."""
    mock_session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "fuel_stations": [
            {
                "station_name": "Live Pittsburgh DCFC",
                "ev_network": "Electrify America",
                "ev_dc_fast_num": 6,
                "latitude": 40.4406,
                "longitude": -79.9959,
            }
        ]
    }
    mock_session.get.return_value = resp

    with (
        patch("grid_simulator.requests.Session", return_value=mock_session),
        patch(
            "grid_simulator._get_secret",
            side_effect=lambda k, d=None: (
                "test-nrel-key" if k == "NREL_API_KEY" else (None if k == "DATABASE_URL" else d)
            ),
        ),
    ):
        candidate_df, chargers_df, _, dataset_status = grid_simulator.load_data()

    assert len(chargers_df) == 1
    assert dataset_status["chargers"]["source"] == "live"
    assert dataset_status["chargers"]["is_fallback"] is False
    assert (candidate_df["station_name"] == "Live Pittsburgh DCFC").all()


def test_valid_geoparquet_traffic_spatial_join_compatible(tmp_path, monkeypatch):
    """If a valid GeoParquet dlc_traffic.parquet is dropped in later, the EPSG:2272 spatial join works."""
    for fname in [
        "county_boundaries.parquet",
        "gas_stations.parquet",
        "chargers.parquet",
        "dlc_hud_muds.parquet",
    ]:
        shutil.copy(REPO_DIR / fname, tmp_path / fname)

    valid_traffic = gpd.GeoDataFrame(
        {
            "CUR_AADT": [18500, 9200],
            "TRK_PCT": [8.5, 3.2],
        },
        geometry=[
            LineString([(-80.02, 40.43), (-79.95, 40.45)]),
            LineString([(-80.10, 40.50), (-79.90, 40.55)]),
        ],
        crs="EPSG:4326",
    )
    valid_traffic.to_parquet(tmp_path / "dlc_traffic.parquet")
    monkeypatch.chdir(tmp_path)

    mock_session = MagicMock()
    mock_session.get.side_effect = requests.exceptions.ConnectionError("offline")

    with (
        patch("grid_simulator.requests.Session", return_value=mock_session),
        patch(
            "grid_simulator._get_secret",
            side_effect=lambda k, d=None: None if k == "DATABASE_URL" else d,
        ),
    ):
        candidate_df, _, _, dataset_status = grid_simulator.load_data()

    assert dataset_status["traffic"]["source"] == "bundled"
    assert dataset_status["traffic"]["is_fallback"] is False
    assert dataset_status["traffic"]["count"] == 2
    assert set(candidate_df["aadt_index"].unique()).issubset({18500, 9200})
    assert candidate_df["aadt_index"].nunique() == 2


def test_format_traffic_display_fallback_vs_empirical():
    """Site dossier formatting shows N/A when traffic is fallback and empirical values when available."""
    aadt_na, trk_na = grid_simulator.format_traffic_display(
        {"aadt_index": None, "trk_pct": None},
        {"is_fallback": True},
    )
    assert "Traffic geometry unavailable" in aadt_na
    assert "Traffic geometry unavailable" in trk_na

    aadt_ok, trk_ok = grid_simulator.format_traffic_display(
        {"aadt_index": 18500, "trk_pct": 8.5},
        {"is_fallback": False},
    )
    assert aadt_ok == "18,500 vehicles/day"
    assert trk_ok == "8.5%"


def test_missing_traffic_geometry_sets_fallback_status(tmp_path, monkeypatch):
    """When dlc_traffic.parquet lacks geometry, load_data() flags traffic as fallback."""
    for fname in [
        "county_boundaries.parquet",
        "gas_stations.parquet",
        "chargers.parquet",
        "dlc_hud_muds.parquet",
    ]:
        shutil.copy(REPO_DIR / fname, tmp_path / fname)

    pd.DataFrame({"CUR_AADT": [12000], "TRK_PCT": [5.0]}).to_parquet(
        tmp_path / "dlc_traffic.parquet"
    )
    monkeypatch.chdir(tmp_path)

    mock_session = MagicMock()
    mock_session.get.side_effect = requests.exceptions.ConnectionError("offline")

    with (
        patch("grid_simulator.requests.Session", return_value=mock_session),
        patch(
            "grid_simulator._get_secret",
            side_effect=lambda k, d=None: None if k == "DATABASE_URL" else d,
        ),
    ):
        _, _, _, dataset_status = grid_simulator.load_data()

    assert dataset_status["traffic"]["source"] == "missing"
    assert dataset_status["traffic"]["is_fallback"] is True


def test_streamlit_ui_provenance_and_fallback_labels():
    """Streamlit UI surfaces empirical traffic provenance, offline charger snapshot, and removes Zero Proxy claims."""
    mock_session = MagicMock()
    mock_session.get.side_effect = requests.exceptions.ConnectionError("NREL offline")

    with patch("requests.Session", return_value=mock_session):
        at = AppTest.from_file(str(REPO_DIR / "grid_simulator.py"), default_timeout=30).run()

    assert not at.exception, f"App raised unexpected exception: {at.exception}"

    # Verify KPI bar displays empirical Average Annual Daily Traffic instead of fallback constant 5,500
    aadt_metric = next(m for m in at.metric if "Average Annual Daily Traffic" in m.label)
    assert aadt_metric.value != "5,500"
    assert "PennDOT Empirical" in (aadt_metric.delta or "")

    # Verify sidebar offline charger indicator and removal of Zero Proxy claim
    sidebar_infos = " ".join(i.value for i in at.sidebar.info)
    sidebar_markdowns = " ".join(m.value for m in at.sidebar.markdown)

    assert "offline snapshot" in sidebar_infos.lower() or "Offline Snapshot" in sidebar_markdowns
    assert "Zero Proxy" not in sidebar_markdowns
