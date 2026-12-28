"""Automated tests for Parquet loaders, offline charger fallback, PennDOT ETL, and manifest UI rendering."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import geopandas as gpd
import pandas as pd
import pytest
import requests
from shapely.geometry import LineString, Point
from streamlit.testing.v1 import AppTest

from data_loader import (
    compute_site_metrics,
    join_nearest_miles,
    load_chargers,
    load_hud_muds,
    load_manifest,
    load_traffic,
)
from scripts.refresh_datasets import (
    build_manifest,
    fetch_penndot_traffic,
    validate_traffic_gdf,
    write_traffic_geoparquet,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_hud_muds_loads_all_85_rows_and_builds_points():
    manifest = load_manifest(REPO_ROOT / "data_manifest.json")
    mud_gdf, status = load_hud_muds(REPO_ROOT / "dlc_hud_muds.parquet", manifest=manifest)

    assert len(mud_gdf) == 85
    assert status["mode"] == "empirical"
    assert status["row_count"] == 85
    assert status["warning"] is None
    assert mud_gdf.crs is not None and mud_gdf.crs.to_epsg() == 4326
    assert (mud_gdf.geometry.geom_type == "Point").all()
    assert not mud_gdf.geometry.isna().any()


def test_load_hud_muds_drops_missing_lat_lon(tmp_path: Path):
    sample = pd.DataFrame(
        {
            "PROPERTY_NAME_TEXT": ["Valid Apt", "Missing Lat", "Missing Lon"],
            "TOTAL_UNIT_COUNT": [120, 50, 80],
            "LAT": [40.44, None, 40.45],
            "LON": [-79.99, -79.98, None],
        }
    )
    parquet_path = tmp_path / "muds.parquet"
    sample.to_parquet(parquet_path, index=False)

    mud_gdf, status = load_hud_muds(parquet_path)
    assert len(mud_gdf) == 1
    assert mud_gdf.iloc[0]["PROPERTY_NAME_TEXT"] == "Valid Apt"
    assert status["mode"] == "empirical"


def test_load_traffic_reads_geoparquet_with_valid_columns():
    manifest = load_manifest(REPO_ROOT / "data_manifest.json")
    traffic_gdf, status = load_traffic(REPO_ROOT / "dlc_traffic.parquet", manifest=manifest)

    assert not traffic_gdf.empty
    assert status["mode"] == "empirical"
    assert status["warning"] is None
    assert traffic_gdf.crs is not None and traffic_gdf.crs.to_epsg() == 4326
    assert "CUR_AADT" in traffic_gdf.columns
    assert "TRK_PCT" in traffic_gdf.columns
    assert traffic_gdf["CUR_AADT"].nunique() > 10
    assert traffic_gdf["TRK_PCT"].nunique() > 3
    assert not traffic_gdf.geometry.isna().any()
    assert not traffic_gdf.geometry.is_empty.any()


@pytest.mark.parametrize("failure_mode", ["exception", "http_500", "empty_stations"])
def test_load_chargers_falls_back_to_bundled_parquet(failure_mode: str):
    county_boundaries = gpd.read_parquet(REPO_ROOT / "county_boundaries.parquet")
    manifest = load_manifest(REPO_ROOT / "data_manifest.json")

    mock_session = MagicMock()
    if failure_mode == "exception":
        mock_session.get.side_effect = requests.exceptions.ConnectionError("NREL unreachable")
    elif failure_mode == "http_500":
        resp = MagicMock()
        resp.status_code = 500
        mock_session.get.return_value = resp
    elif failure_mode == "empty_stations":
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"fuel_stations": []}
        mock_session.get.return_value = resp

    chargers_gdf, status = load_chargers(
        county_boundaries=county_boundaries,
        api_key="TEST_KEY",
        fallback_path=REPO_ROOT / "chargers.parquet",
        manifest=manifest,
        session=mock_session,
    )

    assert len(chargers_gdf) == 5
    assert status["mode"] == "offline_fallback"
    assert "Offline Snapshot" in status["label"]
    assert status["row_count"] == 5
    assert status["warning"] is not None


def test_compute_site_metrics_produces_distinct_empirical_values():
    gas_stations_gdf = gpd.read_parquet(REPO_ROOT / "gas_stations.parquet")
    chargers_gdf = gpd.read_parquet(REPO_ROOT / "chargers.parquet")
    traffic_gdf, _ = load_traffic(REPO_ROOT / "dlc_traffic.parquet")
    mud_gdf, _ = load_hud_muds(REPO_ROOT / "dlc_hud_muds.parquet")
    empty_trans = gpd.GeoDataFrame(columns=["voltage", "geometry"], crs="EPSG:4326")

    candidate_df, chargers_df = compute_site_metrics(
        gas_stations_gdf=gas_stations_gdf,
        local_chargers_gdf=chargers_gdf,
        transmission_gdf=empty_trans,
        traffic_gdf=traffic_gdf,
        mud_gdf=mud_gdf,
    )

    assert len(candidate_df) == len(gas_stations_gdf)
    assert len(chargers_df) == 5
    # Distinct charger distances (not constant 5.0)
    assert candidate_df["dist_miles"].nunique() > 5
    assert not (candidate_df["dist_miles"] == 5.0).all()
    # Distinct HUD MUD matches (not constant None / 0 / 2.0)
    assert candidate_df["nearest_mud_name"].nunique() > 5
    assert candidate_df["nearest_mud_units"].max() > 0
    assert candidate_df["mud_dist_miles"].nunique() > 5
    # Distinct PennDOT traffic values (not constant 5500 / 6.0)
    assert candidate_df["aadt_index"].nunique() > 10
    assert candidate_df["trk_pct"].nunique() > 3


def test_join_nearest_miles_converts_feet_strips_index_cols_and_deduplicates_equidistant():
    base_2272 = gpd.GeoDataFrame(
        {
            "index": [10],
            "index_left": [20],
            "index_right": [30],
            "level_0": [40],
        },
        geometry=[Point(0.0, 0.0)],
        crs="EPSG:2272",
    )
    # Two equidistant targets exactly 5280 feet (1.0 mile) away along +/- X
    target_2272 = gpd.GeoDataFrame(
        {
            "label": ["first_match", "second_match"],
            "index": [1, 2],
            "index_left": [3, 4],
            "index_right": [5, 6],
            "level_0": [7, 8],
        },
        geometry=[Point(5280.0, 0.0), Point(-5280.0, 0.0)],
        crs="EPSG:2272",
    ).to_crs(epsg=4326)

    result = join_nearest_miles(
        base_2272,
        target_2272,
        distance_col="dist_miles",
        extra_cols=["label"],
    )

    assert list(result.columns) == ["dist_miles", "label"]
    assert len(result) == 1
    assert result.loc[0, "dist_miles"] == pytest.approx(1.0, abs=1e-4)
    assert result.loc[0, "label"] == "first_match"


def test_join_nearest_miles_handles_empty_inputs():
    empty_base = gpd.GeoDataFrame(geometry=[], crs="EPSG:2272")
    non_empty_target = gpd.GeoDataFrame(
        {"label": ["a"]},
        geometry=[Point(-80.0, 40.44)],
        crs="EPSG:4326",
    )
    res_empty_base = join_nearest_miles(
        empty_base, non_empty_target, "dist_miles", extra_cols=["label"]
    )
    assert res_empty_base.empty
    assert list(res_empty_base.columns) == ["dist_miles", "label"]

    base_2272 = gpd.GeoDataFrame(geometry=[Point(0.0, 0.0)], crs="EPSG:2272")
    empty_target = gpd.GeoDataFrame(
        {"label": pd.Series(dtype="object")}, geometry=[], crs="EPSG:4326"
    )
    res_empty_target = join_nearest_miles(
        base_2272, empty_target, "dist_miles", extra_cols=["label"]
    )
    assert len(res_empty_target) == 1
    assert pd.isna(res_empty_target.loc[0, "dist_miles"])
    assert pd.isna(res_empty_target.loc[0, "label"])


def test_compute_site_metrics_reprojects_gas_once_and_preserves_fallbacks():
    gas_stations_gdf = gpd.read_parquet(REPO_ROOT / "gas_stations.parquet")
    chargers_gdf = gpd.read_parquet(REPO_ROOT / "chargers.parquet")
    traffic_gdf, _ = load_traffic(REPO_ROOT / "dlc_traffic.parquet")
    mud_gdf, _ = load_hud_muds(REPO_ROOT / "dlc_hud_muds.parquet")
    synth_trans = gpd.GeoDataFrame(
        {"voltage": [138]},
        geometry=[LineString([(-80.05, 40.42), (-79.95, 40.46)])],
        crs="EPSG:4326",
    )

    # Verify gas_stations_gdf is only reprojected to EPSG:2272 once across all 4 joins
    epsg_2272_calls_for_gas = 0
    orig_to_crs = gpd.GeoDataFrame.to_crs

    def _counting_to_crs(self, *args, **kwargs):
        nonlocal epsg_2272_calls_for_gas
        epsg = kwargs.get("epsg") if "epsg" in kwargs else (args[0] if args else None)
        if epsg == 2272 and len(self) == len(gas_stations_gdf):
            epsg_2272_calls_for_gas += 1
        return orig_to_crs(self, *args, **kwargs)

    with patch.object(gpd.GeoDataFrame, "to_crs", _counting_to_crs):
        cand_df, _ = compute_site_metrics(
            gas_stations_gdf=gas_stations_gdf,
            local_chargers_gdf=chargers_gdf,
            transmission_gdf=synth_trans,
            traffic_gdf=traffic_gdf,
            mud_gdf=mud_gdf,
        )

    assert epsg_2272_calls_for_gas == 1
    assert cand_df["trans_dist_miles"].nunique() > 5

    # Verify unavailable/NaN values when all optional target GeoDataFrames are empty
    empty_gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    fallback_df, fallback_ch_df = compute_site_metrics(
        gas_stations_gdf=gas_stations_gdf.iloc[:3].copy(),
        local_chargers_gdf=empty_gdf,
        transmission_gdf=empty_gdf,
        traffic_gdf=empty_gdf,
        mud_gdf=empty_gdf,
    )
    assert fallback_ch_df.empty
    assert fallback_df["dist_miles"].isna().all()
    assert fallback_df["target_lon"].isna().all()
    assert fallback_df["target_lat"].isna().all()
    assert (fallback_df["ev_network"] == "Unavailable").all()
    assert (fallback_df["station_name"] == "Unavailable").all()
    assert fallback_df["trans_dist_miles"].isna().all()
    assert fallback_df["aadt_index"].isna().all()
    assert fallback_df["trk_pct"].isna().all()
    assert fallback_df["mud_dist_miles"].isna().all()
    assert (fallback_df["nearest_mud_name"] == "Unavailable").all()
    assert fallback_df["nearest_mud_units"].isna().all()


def test_penndot_etl_fetch_validate_write_and_manifest(tmp_path: Path):
    fake_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "ST_RT_NO": "0376",
                    "CUR_AADT": 42000,
                    "TRK_PCT": 9,
                    "SEG_LNGTH_FEET": 2500.0,
                    "CTY_CODE": "02",
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.0, 40.44], [-79.99, 40.445]],
                },
            },
            {
                "type": "Feature",
                "properties": {
                    "ST_RT_NO": "0051",
                    "CUR_AADT": 15500,
                    "TRK_PCT": 5,
                    "SEG_LNGTH_FEET": 1800.0,
                    "CTY_CODE": "04",
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.25, 40.68], [-80.24, 40.69]],
                },
            },
        ],
    }
    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.json.return_value = fake_geojson
    mock_resp.raise_for_status.return_value = None
    mock_session.get.return_value = mock_resp

    fetched = fetch_penndot_traffic(session=mock_session)
    assert len(fetched) == 2

    out_parquet = tmp_path / "dlc_traffic.parquet"
    write_traffic_geoparquet(fetched, out_parquet)

    reloaded = gpd.read_parquet(out_parquet)
    assert len(reloaded) == 2
    assert list(reloaded["CUR_AADT"]) == [42000, 15500]
    assert reloaded.crs.to_epsg() == 4326

    manifest = build_manifest(tmp_path, refreshed_datasets={"traffic"})
    assert manifest["datasets"]["traffic"]["geoparquet_valid"] is True
    assert manifest["datasets"]["traffic"]["row_count"] == 2
    assert "api_key" not in json.dumps(manifest).lower()


def test_validate_traffic_gdf_rejects_missing_columns():
    bad_gdf = gpd.GeoDataFrame(
        {"ST_RT_NO": ["0001"]},
        geometry=[LineString([(-80.0, 40.4), (-79.9, 40.5)])],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="missing required columns"):
        validate_traffic_gdf(bad_gdf)


def test_grid_simulator_cache_data_has_finite_ttl():
    source = (REPO_ROOT / "grid_simulator.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    load_data_node = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "load_data"
    )
    ttl_values = []
    for dec in load_data_node.decorator_list:
        if isinstance(dec, ast.Call):
            ttl_values.extend(
                kw.value.value
                for kw in dec.keywords
                if kw.arg == "ttl" and isinstance(kw.value, ast.Constant)
            )
    assert ttl_values, "@st.cache_data on load_data() must configure a ttl parameter"
    assert isinstance(ttl_values[0], (int, float)) and ttl_values[0] > 0


def test_streamlit_app_renders_provenance_and_offline_fallback(monkeypatch):
    import streamlit as st

    st.cache_data.clear()
    monkeypatch.chdir(REPO_ROOT)

    def _fail_get(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Simulated NREL outage")

    with patch("requests.Session.get", side_effect=_fail_get):
        at = AppTest.from_file(str(REPO_ROOT / "grid_simulator.py"), default_timeout=30)
        at.run()

    assert not at.exception
    # KPI metric for Avg PennDOT Average Annual Daily Traffic should not be fallback constant 5,500
    aadt_metrics = [m for m in at.metric if "Average Annual Daily Traffic" in m.label]
    assert aadt_metrics
    assert aadt_metrics[0].label == "Avg PennDOT Average Annual Daily Traffic"
    assert aadt_metrics[0].value != "5,500"

    # Provenance caption and sidebar should reflect Offline Snapshot and manifest
    captions = " ".join(c.value for c in at.caption)
    assert "Offline Snapshot" in captions
    assert "PennDOT Empirical" in captions
    assert "HUD Empirical" in captions


def test_streamlit_app_starts_cleanly_without_manifest(monkeypatch, tmp_path: Path):
    import streamlit as st

    st.cache_data.clear()
    # Copy parquet files without data_manifest.json into tmp_path
    for fname in [
        "county_boundaries.parquet",
        "gas_stations.parquet",
        "chargers.parquet",
        "dlc_traffic.parquet",
        "dlc_hud_muds.parquet",
    ]:
        (tmp_path / fname).write_bytes((REPO_ROOT / fname).read_bytes())

    monkeypatch.chdir(tmp_path)

    def _fail_get(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Simulated NREL outage")

    with patch("requests.Session.get", side_effect=_fail_get):
        at = AppTest.from_file(str(REPO_ROOT / "grid_simulator.py"), default_timeout=30)
        at.run()

    assert not at.exception
    sidebar_warnings = " ".join(w.value for w in at.sidebar.warning)
    assert "data_manifest.json" in sidebar_warnings


def test_streamlit_app_shows_explicit_fallback_label_when_traffic_missing(
    monkeypatch, tmp_path: Path
):
    import streamlit as st

    st.cache_data.clear()
    # Copy all parquet files EXCEPT dlc_traffic.parquet
    for fname in [
        "county_boundaries.parquet",
        "gas_stations.parquet",
        "chargers.parquet",
        "dlc_hud_muds.parquet",
    ]:
        (tmp_path / fname).write_bytes((REPO_ROOT / fname).read_bytes())

    monkeypatch.chdir(tmp_path)

    def _fail_get(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Simulated NREL outage")

    with patch("requests.Session.get", side_effect=_fail_get):
        at = AppTest.from_file(str(REPO_ROOT / "grid_simulator.py"), default_timeout=30)
        at.run()

    assert not at.exception
    aadt_metrics = [m for m in at.metric if "Average Annual Daily Traffic" in m.label]
    assert aadt_metrics
    assert aadt_metrics[0].value == "Unavailable"
    assert "unavailable" in (aadt_metrics[0].delta or "").lower()
    sidebar_warnings = " ".join(w.value for w in at.sidebar.warning)
    assert "PennDOT roadway traffic" in sidebar_warnings
    assert "dlc_traffic.parquet" not in sidebar_warnings
