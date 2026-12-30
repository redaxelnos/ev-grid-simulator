"""Regression tests for parallel cold-start I/O, offline gating, and HTTP session cleanup."""

from __future__ import annotations

import concurrent.futures
import importlib
import os
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import geopandas as gpd
import pandas as pd
import pytest
import streamlit as st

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


@pytest.fixture(autouse=True)
def _reset_cwd_and_cache(monkeypatch, grid_simulator_module):
    monkeypatch.chdir(REPO_ROOT)
    grid_simulator_module.load_data.clear()
    yield
    grid_simulator_module.load_data.clear()


def test_load_data_parallelizes_independent_io_and_preserves_warning_order(grid_simulator_module):
    """Independent NREL, PostGIS, and local Parquet loads must overlap concurrently."""
    nrel_delay = 0.45
    postgis_delay = 0.40
    parquet_delay = 0.30

    orig_read_parquet = gpd.read_parquet
    active_lock = threading.Lock()
    active_stages = 0
    max_concurrent_stages = 0

    def _track_enter():
        nonlocal active_stages, max_concurrent_stages
        with active_lock:
            active_stages += 1
            if active_stages > max_concurrent_stages:
                max_concurrent_stages = active_stages

    def _track_exit():
        nonlocal active_stages
        with active_lock:
            active_stages -= 1

    def _slow_read_parquet(path, *args, **kwargs):
        if "dlc_traffic.parquet" in str(path):
            _track_enter()
            try:
                time.sleep(parquet_delay)
            finally:
                _track_exit()
        return orig_read_parquet(path, *args, **kwargs)

    def _slow_nrel_get(*args, **kwargs):
        _track_enter()
        try:
            time.sleep(nrel_delay)
        finally:
            _track_exit()
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"fuel_stations": []}
        return resp

    def _slow_psycopg2_connect(*args, **kwargs):
        _track_enter()
        try:
            time.sleep(postgis_delay)
        finally:
            _track_exit()
        raise RuntimeError("simulated PostGIS timeout")

    mock_session = MagicMock()
    mock_session.get.side_effect = _slow_nrel_get

    observed_max_workers: list[int | None] = []
    real_executor = concurrent.futures.ThreadPoolExecutor

    def _spy_executor(*args, **kwargs):
        observed_max_workers.append(kwargs.get("max_workers"))
        return real_executor(*args, **kwargs)

    dummy_cand = pd.DataFrame({"site": ["A"]})
    dummy_ch = pd.DataFrame({"station_name": ["S1"]})

    with (
        patch.object(
            grid_simulator_module.concurrent.futures,
            "ThreadPoolExecutor",
            side_effect=_spy_executor,
        ),
        patch("geopandas.read_parquet", side_effect=_slow_read_parquet),
        patch.object(grid_simulator_module.requests, "Session", return_value=mock_session),
        patch.object(grid_simulator_module.psycopg2, "connect", side_effect=_slow_psycopg2_connect),
        patch.object(
            grid_simulator_module,
            "_get_secret",
            side_effect=lambda k, d=None: (
                "test-nrel-key"
                if k == "NREL_API_KEY"
                else ("postgres://fake" if k == "DATABASE_URL" else d)
            ),
        ),
        patch.object(
            grid_simulator_module, "compute_site_metrics", return_value=(dummy_cand, dummy_ch)
        ),
    ):
        start = time.perf_counter()
        cand_df, ch_df, trans_df, provenance = grid_simulator_module.load_data.__wrapped__()
        elapsed = time.perf_counter() - start

    serial_sum = nrel_delay + postgis_delay + parquet_delay  # 1.15s
    assert observed_max_workers == [6]
    assert max_concurrent_stages >= 2, "Expected independent I/O stages to overlap concurrently"
    assert elapsed < serial_sum * 0.75, (
        f"load_data() took {elapsed:.3f}s, too close to serial sum {serial_sum:.3f}s"
    )

    assert cand_df.equals(dummy_cand)
    assert ch_df.equals(dummy_ch)
    assert trans_df.empty
    assert len(provenance["warnings"]) == 2
    assert "NREL/NLR" in provenance["warnings"][0]
    assert "Transmission line data" in provenance["warnings"][1]


def test_offline_cold_start_without_nrel_api_key_skips_footprint_math_and_session(
    grid_simulator_module, monkeypatch
):
    """When NREL_API_KEY is unset, compute_footprint_search_circle() and requests.Session are never called."""
    monkeypatch.delenv("NREL_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with (
        patch.object(grid_simulator_module, "_get_secret", return_value=None),
        patch("data_loader.compute_footprint_search_circle") as mock_circle,
        patch.object(grid_simulator_module, "build_nrel_request") as mock_build_req,
        patch.object(grid_simulator_module.requests, "Session") as mock_grid_session,
        patch("data_loader.requests.Session") as mock_loader_session,
    ):
        cand_df, chargers_df, trans_df, provenance = grid_simulator_module.load_data.__wrapped__()

    mock_circle.assert_not_called()
    mock_build_req.assert_not_called()
    mock_grid_session.assert_not_called()
    mock_loader_session.assert_not_called()

    assert not cand_df.empty
    assert len(chargers_df) == 5
    assert trans_df.empty
    assert provenance["chargers"]["mode"] == "offline_fallback"


@pytest.mark.parametrize("outcome", ["return_live", "return_fallback", "raise_exception"])
def test_load_data_closes_requests_session_when_nrel_key_set(grid_simulator_module, outcome: str):
    """The requests.Session created in load_data() must always be closed on return or exception."""
    mock_session = MagicMock()
    if outcome == "return_live":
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
    elif outcome == "return_fallback":
        resp = MagicMock()
        resp.status_code = 503
        mock_session.get.return_value = resp
    else:
        mock_session.get.side_effect = RuntimeError("unexpected transport crash")

    with (
        patch.object(grid_simulator_module.requests, "Session", return_value=mock_session),
        patch.object(
            grid_simulator_module,
            "_get_secret",
            side_effect=lambda k, d=None: "test-nrel-key" if k == "NREL_API_KEY" else None,
        ),
    ):
        if outcome == "raise_exception":
            with pytest.raises(RuntimeError, match="unexpected transport crash"):
                grid_simulator_module.load_data.__wrapped__()
        else:
            grid_simulator_module.load_data.__wrapped__()

    mock_session.close.assert_called_once()


@pytest.mark.parametrize("outcome", ["return", "raise"])
def test_load_chargers_closes_internal_session_when_session_arg_is_none(
    grid_simulator_module, outcome: str
):
    """Direct load_chargers() calls with session=None must close their internally created Session."""
    import data_loader

    county_boundaries = gpd.read_parquet(REPO_ROOT / "county_boundaries.parquet")
    mock_session = MagicMock()
    if outcome == "return":
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"fuel_stations": []}
        mock_session.get.return_value = resp
    else:
        mock_session.get.side_effect = RuntimeError("unexpected failure")

    with patch("data_loader.requests.Session", return_value=mock_session):
        if outcome == "raise":
            with pytest.raises(RuntimeError, match="unexpected failure"):
                data_loader.load_chargers(
                    county_boundaries=county_boundaries,
                    api_key="test-nrel-key",
                    fallback_path=REPO_ROOT / "chargers.parquet",
                    session=None,
                )
        else:
            data_loader.load_chargers(
                county_boundaries=county_boundaries,
                api_key="test-nrel-key",
                fallback_path=REPO_ROOT / "chargers.parquet",
                session=None,
            )

    mock_session.close.assert_called_once()


def test_secrets_resolved_only_on_main_thread(grid_simulator_module):
    """_get_secret must only be called on the main thread; worker threads receive db_url directly."""
    main_thread_id = threading.get_ident()
    secret_caller_threads: list[tuple[str, int]] = []

    def _recording_get_secret(key: str, default=None):
        secret_caller_threads.append((key, threading.get_ident()))
        return None

    with patch.object(grid_simulator_module, "_get_secret", side_effect=_recording_get_secret):
        grid_simulator_module.load_data.__wrapped__()

    keys_called = [k for k, _ in secret_caller_threads]
    assert "NREL_API_KEY" in keys_called
    assert "DATABASE_URL" in keys_called
    assert all(tid == main_thread_id for _, tid in secret_caller_threads)


def test_load_transmission_envelope_skips_get_secret_when_db_url_passed(grid_simulator_module):
    """Passing db_url=None explicitly to _load_transmission_envelope() must not read st.secrets."""
    with patch.object(grid_simulator_module, "_get_secret") as mock_get_secret:
        envelope = grid_simulator_module._load_transmission_envelope(db_url=None)

    mock_get_secret.assert_not_called()
    assert envelope.status.value == "UNAVAILABLE"


def test_fatal_error_precedence_county_before_gas_stations(grid_simulator_module):
    """Missing county_boundaries.parquet must report its fatal error before missing gas_stations.parquet."""
    orig_read_parquet = gpd.read_parquet

    def _fail_both(path, *args, **kwargs):
        if "county_boundaries.parquet" in str(path) or "gas_stations.parquet" in str(path):
            raise FileNotFoundError(f"missing {path}")
        return orig_read_parquet(path, *args, **kwargs)

    with (
        patch("geopandas.read_parquet", side_effect=_fail_both),
        patch.object(grid_simulator_module, "_get_secret", return_value=None),
    ):
        cand_df, ch_df, trans_df, provenance = grid_simulator_module.load_data.__wrapped__()

    assert cand_df.empty and ch_df.empty and trans_df.empty
    assert "Unable to load county boundary data" in provenance["fatal_error"]

    def _fail_gas_only(path, *args, **kwargs):
        if "gas_stations.parquet" in str(path):
            raise FileNotFoundError(f"missing {path}")
        return orig_read_parquet(path, *args, **kwargs)

    with (
        patch("geopandas.read_parquet", side_effect=_fail_gas_only),
        patch.object(grid_simulator_module, "_get_secret", return_value=None),
    ):
        cand_df, ch_df, trans_df, provenance = grid_simulator_module.load_data.__wrapped__()

    assert cand_df.empty and ch_df.empty and trans_df.empty
    assert "Unable to load candidate site data" in provenance["fatal_error"]
