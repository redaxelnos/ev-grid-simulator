import logging
import socket
from pathlib import Path

import geopandas as gpd
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = str(REPO_ROOT / "grid_simulator.py")


def _get_closed_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(autouse=True)
def _isolate_app_environment(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    st.cache_data.clear()

    def _offline_get(*args, **kwargs):
        raise requests.exceptions.ConnectionError("offline test stub")

    monkeypatch.setattr(requests.Session, "get", _offline_get)
    yield
    st.cache_data.clear()


def test_sidebar_warning_redacts_database_connection_error(caplog):
    closed_port = _get_closed_loopback_port()
    caplog.set_level(logging.WARNING)

    at = AppTest.from_file(SCRIPT_PATH, default_timeout=30)
    at.secrets["DATABASE_URL"] = (
        f"postgresql://testuser:secretpass@127.0.0.1:{closed_port}/testdb"
    )
    at.run()

    assert not at.exception
    warnings = [w.value for w in at.sidebar.warning]
    assert any(
        "Transmission line data is temporarily unavailable. "
        "Using default transmission distance estimates." in w
        for w in warnings
    )
    assert not any(
        "127.0.0.1" in w
        or str(closed_port) in w
        or "Connection refused" in w
        or "psycopg2" in w
        or "secretpass" in w
        or "DATABASE_URL" in w
        for w in warnings
    )
    assert any(
        record.levelno == logging.WARNING
        and "Supabase transmission query failed" in record.getMessage()
        and "secretpass" not in record.getMessage()
        for record in caplog.records
    )


def test_sidebar_warning_redacts_missing_database_url_secret(caplog):
    caplog.set_level(logging.WARNING)

    at = AppTest.from_file(SCRIPT_PATH, default_timeout=30)
    at.secrets["NREL_API_KEY"] = "test-placeholder-key"
    at.run()

    assert not at.exception
    warnings = [w.value for w in at.sidebar.warning]
    assert any(
        "Transmission line data is temporarily unavailable. "
        "Using default transmission distance estimates." in w
        for w in warnings
    )
    assert not any(
        "DATABASE_URL" in w or "KeyError" in w or "secrets.toml" in w
        for w in warnings
    )
    assert any(
        record.levelno == logging.WARNING
        and "Supabase transmission query failed" in record.getMessage()
        for record in caplog.records
    )


def test_error_redacts_county_boundaries_parquet_failure(monkeypatch, caplog):
    caplog.set_level(logging.ERROR)

    def _fail_read_parquet(path, *args, **kwargs):
        raise FileNotFoundError(f"/srv/internal/data/{path}")

    monkeypatch.setattr(gpd, "read_parquet", _fail_read_parquet)

    at = AppTest.from_file(SCRIPT_PATH, default_timeout=30)
    at.secrets["NREL_API_KEY"] = "test-placeholder-key"
    at.run()

    assert not at.exception
    errors = [e.value for e in at.error]
    assert any("Unable to load county boundary data." in e for e in errors)
    assert not any(
        "/srv/internal/data" in e
        or "county_boundaries.parquet" in e
        or "FileNotFoundError" in e
        for e in errors
    )
    assert any(
        record.levelno == logging.ERROR
        and "Failed to load county boundaries dataset" in record.getMessage()
        for record in caplog.records
    )


def test_error_redacts_gas_stations_parquet_failure(monkeypatch, caplog):
    caplog.set_level(logging.ERROR)
    real_read_parquet = gpd.read_parquet

    def _fail_on_gas_stations(path, *args, **kwargs):
        if "gas_stations.parquet" in str(path):
            raise OSError(f"/srv/internal/data/{path}: permission denied")
        return real_read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(gpd, "read_parquet", _fail_on_gas_stations)

    at = AppTest.from_file(SCRIPT_PATH, default_timeout=30)
    at.secrets["NREL_API_KEY"] = "test-placeholder-key"
    at.run()

    assert not at.exception
    errors = [e.value for e in at.error]
    assert any("Unable to load candidate site data." in e for e in errors)
    assert not any(
        "/srv/internal/data" in e
        or "gas_stations.parquet" in e
        or "permission denied" in e
        for e in errors
    )
    assert any(
        record.levelno == logging.ERROR
        and "Failed to load gas stations dataset" in record.getMessage()
        for record in caplog.records
    )
