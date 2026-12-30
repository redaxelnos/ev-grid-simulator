"""Tests for collapsed methodology, absence of synthetic proxy hashes, and manual Section 30C scenario toggle."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "grid_simulator.py"


def test_grid_simulator_collapses_methodology_and_avoids_synthetic_proxies() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    assert "7654321" not in source
    assert "% 100) < 40" not in source
    assert "Zero Proxy" not in source

    expander_expanded_values = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "expander"
        ):
            expander_expanded_values.extend(
                kw.value.value
                for kw in node.keywords
                if kw.arg == "expanded" and isinstance(kw.value, ast.Constant)
            )
    assert expander_expanded_values == [False]


def test_section_30c_defaults_to_zero_and_requires_manual_opt_in(monkeypatch) -> None:
    st.cache_data.clear()
    monkeypatch.chdir(REPO_ROOT)

    def _fail_get(*args, **kwargs):
        raise requests.exceptions.ConnectionError("offline test")

    with patch("requests.Session.get", side_effect=_fail_get):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.run()
        assert not at.exception

        # Confirm j40_filter checkbox is backed by verified CEJST tracts and defaults to False
        j40_cb = next(cb for cb in at.sidebar.checkbox if "Justice40" in cb.label)
        assert j40_cb.value is False

        # Select the first candidate site via the synced site selector
        site_selector = at.selectbox(key="ev_site_selector")
        first_candidate = next(
            opt for opt in site_selector.options if str(opt).startswith("[Candidate]")
        )
        site_selector.select(first_candidate).run()
        assert not at.exception

        # Manual Section 30C checkbox must exist and default to False
        scenario_cb = next(
            cb for cb in at.checkbox if "Assume Section 30C Eligible Tract" in cb.label
        )
        assert scenario_cb.value is False

        # By default, credit must be $0 and Net CAPEX equals Gross CAPEX
        markdown_text = "\n".join(m.value for m in at.markdown)
        assert "- $0" in markdown_text
        assert "Manual Scenario Off" in markdown_text

        # Opt-in to manual Section 30C scenario
        scenario_cb.set_value(True).run()
        assert not at.exception

        markdown_after = "\n".join(m.value for m in at.markdown)
        assert "Unverified Scenario Estimate" in markdown_after
        assert "- $0" not in markdown_after
        assert any("Unverified Scenario Estimate" in w.value for w in at.warning)
