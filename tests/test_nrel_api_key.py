from pathlib import Path
from urllib.parse import parse_qs, urlparse

import psycopg2
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "grid_simulator.py"


class _DummyResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {"fuel_stations": []}

    def json(self):
        return self._payload


def _extract_api_key_info(url, params=None, headers=None):
    parsed = urlparse(url)
    query_params = parse_qs(parsed.query)
    key = None
    if "api_key" in query_params and query_params["api_key"]:
        key = query_params["api_key"][0]
    elif params and params.get("api_key"):
        key = str(params["api_key"])
    elif headers:
        for header_name, header_val in headers.items():
            if header_name.lower() == "x-api-key" and header_val:
                key = str(header_val)
                break

    placeholder_values = {"", "demo_key", "your_api_key", "changeme", "placeholder"}
    return {
        "url": url,
        "params": params,
        "headers": headers,
        "has_api_key": bool(key),
        "api_key_len": len(key) if key else 0,
        "api_key_is_placeholder": (key.lower() in placeholder_values) if key else True,
    }


def _stub_psycopg2_connect(*args, **kwargs):
    raise psycopg2.OperationalError("Stubbed DB connection in unit test")


@pytest.fixture(autouse=True)
def _test_environment(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_missing_nrel_api_key_skips_request_and_uses_offline_mode(monkeypatch):
    monkeypatch.delenv("NREL_API_KEY", raising=False)
    captured_requests = []

    def stub_session_get(self, url, *args, **kwargs):
        captured_requests.append(
            _extract_api_key_info(
                url,
                params=kwargs.get("params"),
                headers=kwargs.get("headers"),
            )
        )
        return _DummyResponse()

    monkeypatch.setattr(requests.Session, "get", stub_session_get)
    monkeypatch.setattr(psycopg2, "connect", _stub_psycopg2_connect)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert not any(
        req["has_api_key"] and req["api_key_len"] >= 20 and not req["api_key_is_placeholder"]
        for req in captured_requests
    )
    assert captured_requests == []
    sidebar_warnings = [w.value for w in at.sidebar.warning]
    assert any("NREL_API_KEY" in msg and "offline" in msg.lower() for msg in sidebar_warnings)


def test_blank_nrel_api_key_treated_as_missing(monkeypatch):
    monkeypatch.setenv("NREL_API_KEY", "   ")
    captured_requests = []

    def stub_session_get(self, url, *args, **kwargs):
        captured_requests.append(
            _extract_api_key_info(
                url,
                params=kwargs.get("params"),
                headers=kwargs.get("headers"),
            )
        )
        return _DummyResponse()

    monkeypatch.setattr(requests.Session, "get", stub_session_get)
    monkeypatch.setattr(psycopg2, "connect", _stub_psycopg2_connect)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert captured_requests == []
    sidebar_warnings = [w.value for w in at.sidebar.warning]
    assert any("NREL_API_KEY" in msg for msg in sidebar_warnings)


def test_configured_nrel_api_key_passed_via_header_not_url(monkeypatch):
    test_key = "test-configured-nrel-key-1234567890"
    monkeypatch.setenv("NREL_API_KEY", test_key)
    captured_requests = []

    def stub_session_get(self, url, *args, **kwargs):
        captured_requests.append(
            _extract_api_key_info(
                url,
                params=kwargs.get("params"),
                headers=kwargs.get("headers"),
            )
        )
        return _DummyResponse(status_code=200, payload={"fuel_stations": []})

    monkeypatch.setattr(requests.Session, "get", stub_session_get)
    monkeypatch.setattr(psycopg2, "connect", _stub_psycopg2_connect)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req["url"] == "https://developer.nlr.gov/api/alt-fuel-stations/v1/nearest.json"
    assert test_key not in req["url"]
    assert "api_key" not in (req["params"] or {})
    assert req["params"]["fuel_type"] == "ELEC"
    assert req["params"]["ev_charging_level"] == "dc_fast"
    assert req["headers"] == {"X-Api-Key": test_key}


def test_secrets_nrel_api_key_takes_precedence_over_env(monkeypatch):
    env_key = "env-fallback-key-1234567890"
    secret_key = "secrets-priority-key-1234567890"
    monkeypatch.setenv("NREL_API_KEY", env_key)
    captured_requests = []

    def stub_session_get(self, url, *args, **kwargs):
        captured_requests.append(
            _extract_api_key_info(
                url,
                params=kwargs.get("params"),
                headers=kwargs.get("headers"),
            )
        )
        return _DummyResponse(status_code=200, payload={"fuel_stations": []})

    monkeypatch.setattr(requests.Session, "get", stub_session_get)
    monkeypatch.setattr(psycopg2, "connect", _stub_psycopg2_connect)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.secrets["NREL_API_KEY"] = secret_key
    at.run()

    assert not at.exception
    assert len(captured_requests) == 1
    assert captured_requests[0]["headers"] == {"X-Api-Key": secret_key}
