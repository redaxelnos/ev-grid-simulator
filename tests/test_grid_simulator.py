import importlib
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import geopandas as gpd
import pytest
import requests
import streamlit as st
from shapely.geometry import Point


REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def grid_simulator_module():
    """Import grid_simulator once with external network/DB calls mocked out."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"fuel_stations": []}

    original_cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        with (
            patch.object(st, "secrets", {"NREL_API_KEY": "TEST_KEY"}),
            patch("requests.Session.get", return_value=mock_response),
            patch("psycopg2.connect", side_effect=RuntimeError("offline test")),
        ):
            if "grid_simulator" in sys.modules:
                module = importlib.reload(sys.modules["grid_simulator"])
            else:
                module = importlib.import_module("grid_simulator")
    finally:
        os.chdir(original_cwd)
    return module


def test_compute_footprint_search_circle_covers_county_boundaries(grid_simulator_module):
    county_boundaries = gpd.read_parquet(REPO_ROOT / "county_boundaries.parquet")
    circle = grid_simulator_module.compute_footprint_search_circle(county_boundaries)

    assert circle is not None
    lat, lon, radius = circle

    # Centroid should fall inside the Allegheny/Beaver bounding box
    minx, miny, maxx, maxy = county_boundaries.to_crs("EPSG:4326").total_bounds
    assert miny < lat < maxy
    assert minx < lon < maxx

    # Radius should include the 5-mile buffer beyond the farthest corner (~33.63 mi + 5 mi)
    assert radius > 35.0
    assert radius < 50.0


def test_build_nrel_request_uses_nearest_endpoint_with_dcfc_and_geo_filters(grid_simulator_module):
    county_boundaries = gpd.read_parquet(REPO_ROOT / "county_boundaries.parquet")
    url, params = grid_simulator_module.build_nrel_request("TEST_KEY", county_boundaries)

    assert url == "https://developer.nlr.gov/api/alt-fuel-stations/v1/nearest.json"
    assert params["api_key"] == "TEST_KEY"
    assert params["fuel_type"] == "ELEC"
    assert params["ev_charging_level"] == "dc_fast"
    assert params["status"] == "E"
    assert params["limit"] == "all"
    assert "latitude" in params
    assert "longitude" in params
    assert params["radius"] > 35.0
    assert "state" not in params


@pytest.mark.parametrize(
    "bad_boundaries",
    [
        gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326"),
        gpd.GeoDataFrame(geometry=[Point(-80.0, 40.44)], crs="EPSG:4326"),
    ],
)
def test_build_nrel_request_falls_back_to_statewide_v1_on_empty_or_invalid_radius(
    grid_simulator_module, bad_boundaries
):
    url, params = grid_simulator_module.build_nrel_request("TEST_KEY", bad_boundaries)

    assert url == "https://developer.nlr.gov/api/alt-fuel-stations/v1.json"
    assert params == {
        "api_key": "TEST_KEY",
        "fuel_type": "ELEC",
        "state": "PA",
        "ev_charging_level": "dc_fast",
        "status": "E",
    }


def test_load_data_sends_server_filters_and_clips_to_county_polygons(
    grid_simulator_module, monkeypatch
):
    monkeypatch.chdir(REPO_ROOT)

    # 1) Active DCFC inside Allegheny County (Downtown Pittsburgh) -> kept
    # 2) Non-DCFC (Level 2 only) inside Allegheny County -> dropped by ev_dc_fast_num > 0
    # 3) Active DCFC inside the ~38.6 mi search circle, but outside Allegheny/Beaver
    #    (Washington, PA ~23 mi SW of centroid) -> dropped by gpd.sjoin
    sample_stations = [
        {
            "station_name": "Downtown Pittsburgh DCFC",
            "ev_network": "Electrify America",
            "ev_dc_fast_num": 6,
            "latitude": 40.4406,
            "longitude": -79.9959,
        },
        {
            "station_name": "Pittsburgh Level 2 Only",
            "ev_network": "ChargePoint",
            "ev_dc_fast_num": 0,
            "latitude": 40.4450,
            "longitude": -79.9900,
        },
        {
            "station_name": "Washington County Outside Footprint DCFC",
            "ev_network": "EVgo",
            "ev_dc_fast_num": 4,
            "latitude": 40.1740,
            "longitude": -80.2462,
        },
    ]

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"fuel_stations": sample_stations}

    with (
        patch.object(st, "secrets", {"NREL_API_KEY": "TEST_KEY"}),
        patch("requests.Session.get", return_value=mock_response) as mock_get,
        patch("psycopg2.connect", side_effect=RuntimeError("offline test")),
    ):
        candidate_df, chargers_df, *_ = grid_simulator_module.load_data.__wrapped__()

    mock_get.assert_called_once()
    called_url = mock_get.call_args.args[0]
    called_kwargs = mock_get.call_args.kwargs
    assert called_url == "https://developer.nlr.gov/api/alt-fuel-stations/v1/nearest.json"
    assert called_kwargs["timeout"] == 10
    params = called_kwargs["params"]
    assert params["fuel_type"] == "ELEC"
    assert params["ev_charging_level"] == "dc_fast"
    assert params["status"] == "E"
    assert params["limit"] == "all"
    assert params["radius"] > 35.0

    # Only the in-footprint DCFC station survives ev_dc_fast_num > 0 and gpd.sjoin
    assert list(chargers_df["station_name"]) == ["Downtown Pittsburgh DCFC"]
    assert list(chargers_df["ev_dc_fast_num"]) == [6]
    assert not candidate_df.empty
    assert (candidate_df["station_name"] == "Downtown Pittsburgh DCFC").all()


def test_load_data_handles_empty_nrel_response(grid_simulator_module, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"fuel_stations": []}

    with (
        patch.object(st, "secrets", {"NREL_API_KEY": "TEST_KEY"}),
        patch("requests.Session.get", return_value=mock_response),
        patch("psycopg2.connect", side_effect=RuntimeError("offline test")),
    ):
        candidate_df, chargers_df, *_ = grid_simulator_module.load_data.__wrapped__()

    assert chargers_df.empty
    assert not candidate_df.empty
    assert (candidate_df["dist_miles"] == 5.0).all()
    assert (candidate_df["station_name"] == "None").all()
    assert (candidate_df["ev_network"] == "None").all()


def test_load_data_falls_back_offline_on_request_exception(grid_simulator_module, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)

    with (
        patch.object(st, "secrets", {"NREL_API_KEY": "TEST_KEY"}),
        patch(
            "requests.Session.get",
            side_effect=requests.exceptions.Timeout("NREL timed out"),
        ),
        patch("psycopg2.connect", side_effect=RuntimeError("offline test")),
        patch.object(grid_simulator_module.st.sidebar, "warning") as mock_warning,
    ):
        candidate_df, chargers_df, *_ = grid_simulator_module.load_data.__wrapped__()

    assert chargers_df.empty
    assert not candidate_df.empty
    assert (candidate_df["dist_miles"] == 5.0).all()
    assert (candidate_df["station_name"] == "None").all()
    assert (candidate_df["ev_network"] == "None").all()
    assert any(
        "External NLR API unreachable" in str(call.args[0])
        for call in mock_warning.call_args_list
    )
