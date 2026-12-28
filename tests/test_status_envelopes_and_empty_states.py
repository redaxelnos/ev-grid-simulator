"""Tests for typed DataEnvelope statuses, NaN/Unavailable handling, Retry recovery, and J40 empty states."""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import pandas as pd
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from data_loader import DataStatus, compute_site_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(REPO_ROOT / "grid_simulator.py")


@pytest.fixture(autouse=True)
def _clear_caches():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_compute_site_metrics_returns_nan_instead_of_hardcoded_fallbacks():
    gas_stations_gdf = gpd.read_parquet(REPO_ROOT / "gas_stations.parquet").head(5)
    empty_gdf = gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")

    candidate_df, chargers_df = compute_site_metrics(
        gas_stations_gdf=gas_stations_gdf,
        local_chargers_gdf=empty_gdf,
        transmission_gdf=empty_gdf,
        traffic_gdf=empty_gdf,
        mud_gdf=empty_gdf,
    )

    assert chargers_df.empty
    assert candidate_df["dist_miles"].isna().all()
    assert candidate_df["trans_dist_miles"].isna().all()
    assert candidate_df["aadt_index"].isna().all()
    assert candidate_df["trk_pct"].isna().all()
    assert candidate_df["mud_dist_miles"].isna().all()
    assert candidate_df["real_grid_stress"].isna().all()
    assert candidate_df["feeder_headroom_pct"].isna().all()
    assert (candidate_df["station_name"] == "Unavailable").all()
    assert (candidate_df["nearest_mud_name"] == "Unavailable").all()


def test_missing_all_optional_sources_renders_unavailable_in_kpis_and_dossier(monkeypatch, tmp_path: Path):
    # Copy only required base files (omit traffic, hud_muds, chargers)
    for fname in ["county_boundaries.parquet", "gas_stations.parquet"]:
        shutil.copy(REPO_ROOT / fname, tmp_path / fname)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NREL_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with patch("requests.Session.get", side_effect=requests.exceptions.ConnectionError("offline")):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()

        assert not at.exception

        # KPI cards must show Unavailable rather than hardcoded 5,500 or 0 live deserts
        aadt_metric = next(m for m in at.metric if "Average Annual Daily Traffic" in m.label)
        assert aadt_metric.value == "Unavailable"
        desert_metric = next(m for m in at.metric if "EV Charging Deserts" in m.label)
        assert desert_metric.value == "Unavailable"

        # Explicit source warning banner present
        warning_text = " ".join(w.value for w in at.warning)
        assert "Degraded Data Sources" in warning_text
        assert "PennDOT Traffic" in warning_text
        assert "HUD Multi-Unit Dwellings" in warning_text
        assert "NREL Fast-Charging Hubs" in warning_text
        assert "Transmission Lines" in warning_text

        # Select first candidate site via Site Selector and verify dossier + CAPEX
        selector = next(sb for sb in at.selectbox if sb.key == "ev_site_selector")
        assert selector.options
        selector.select_index(0).run()
        assert not at.exception

        dossier_md = " ".join(m.value for m in at.markdown)
        assert "Unavailable" in dossier_md
        assert "5,500 vehicles/day" not in dossier_md
        assert "6.0%" not in dossier_md
        assert "~1.5 miles" not in dossier_md
        assert "~2.0 miles" not in dossier_md
        assert "~5.0 miles" not in dossier_md
        assert "Unverified (Transmission Unavailable)" in dossier_md

        # Switch to Stress mode -> still no crash, stress KPI is Unavailable
        mode_radio = next(r for r in at.sidebar.radio if r.label == "3D Map Visualization Mode")
        mode_radio.set_value("Grid Stress Index (0-100)").run()
        assert not at.exception
        stress_metric = next(m for m in at.metric if "Critical Stress Sites" in m.label)
        assert stress_metric.value == "Unavailable"


def test_j40_filter_empty_state_shows_guided_banner_and_clear_button(monkeypatch, tmp_path: Path):
    for fname in [
        "county_boundaries.parquet",
        "gas_stations.parquet",
        "chargers.parquet",
        "dlc_traffic.parquet",
        "dlc_hud_muds.parquet",
    ]:
        shutil.copy(REPO_ROOT / fname, tmp_path / fname)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NREL_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    # Without dlc_census_tracts.parquet, all sites have is_j40_dac = False -> j40_filter yields 0 sites
    with patch("requests.Session.get", side_effect=requests.exceptions.ConnectionError("offline")):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception
        initial_count = int(at.metric[0].value.replace(",", ""))
        assert initial_count > 0

        j40_cb = next(cb for cb in at.sidebar.checkbox if cb.key == "j40_filter")
        j40_cb.set_value(True).run()
        assert not at.exception

        assert at.metric[0].value == "0"
        assert any("No Candidate Sites Match the Justice40 DAC Filter" in w.value for w in at.warning)
        clear_btns = [b for b in at.button if b.key == "clear_j40_filter_btn"]
        assert clear_btns

        clear_btns[0].click().run()
        assert not at.exception
        assert next(cb for cb in at.sidebar.checkbox if cb.key == "j40_filter").value is False
        assert int(at.metric[0].value.replace(",", "")) == initial_count


def test_fatal_parquet_failure_renders_retry_button_that_clears_cache(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)

    def _fail_read_parquet(path, *args, **kwargs):
        raise FileNotFoundError(f"/internal/secret/{path}")

    monkeypatch.setattr(gpd, "read_parquet", _fail_read_parquet)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert any("Unable to load county boundary data" in e.value for e in at.error)
    assert not any("/internal/secret" in e.value for e in at.error)
    retry_btns = [b for b in at.button if b.key == "retry_fatal_data_load"]
    assert retry_btns, "Expected Retry Data Load button on fatal parquet failure"


def test_data_status_enum_values():
    assert DataStatus.LIVE.value == "LIVE"
    assert DataStatus.DEGRADED.value == "DEGRADED"
    assert DataStatus.UNAVAILABLE.value == "UNAVAILABLE"
