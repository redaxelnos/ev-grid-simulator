import math
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import grid_simulator  # noqa: E402

APP_PATH = REPO_ROOT / "grid_simulator.py"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_estimate_local_utilization_bounds_and_sensitivity():
    low = grid_simulator.estimate_local_utilization(
        aadt_index=0, trk_pct=0.0, nearest_mud_units=0, mud_dist_miles=10.0, dist_miles=0.0
    )
    high = grid_simulator.estimate_local_utilization(
        aadt_index=100000, trk_pct=40.0, nearest_mud_units=1000, mud_dist_miles=0.0, dist_miles=20.0
    )
    assert 5.0 <= low <= 35.0
    assert 5.0 <= high <= 35.0
    assert high > low

    base = grid_simulator.estimate_local_utilization(
        aadt_index=10000, trk_pct=5.0, nearest_mud_units=100, mud_dist_miles=1.0, dist_miles=2.0
    )
    assert (
        grid_simulator.estimate_local_utilization(
            aadt_index=20000, trk_pct=5.0, nearest_mud_units=100, mud_dist_miles=1.0, dist_miles=2.0
        )
        > base
    )
    assert (
        grid_simulator.estimate_local_utilization(
            aadt_index=10000,
            trk_pct=15.0,
            nearest_mud_units=100,
            mud_dist_miles=1.0,
            dist_miles=2.0,
        )
        > base
    )
    assert (
        grid_simulator.estimate_local_utilization(
            aadt_index=10000, trk_pct=5.0, nearest_mud_units=250, mud_dist_miles=1.0, dist_miles=2.0
        )
        > base
    )
    assert (
        grid_simulator.estimate_local_utilization(
            aadt_index=10000, trk_pct=5.0, nearest_mud_units=100, mud_dist_miles=0.2, dist_miles=2.0
        )
        > base
    )
    assert (
        grid_simulator.estimate_local_utilization(
            aadt_index=10000, trk_pct=5.0, nearest_mud_units=100, mud_dist_miles=1.0, dist_miles=4.5
        )
        > base
    )


def test_estimate_local_utilization_fallback_defaults_for_missing_values():
    explicit_fallback = grid_simulator.estimate_local_utilization(
        aadt_index=5500, trk_pct=6.0, nearest_mud_units=0, mud_dist_miles=2.0, dist_miles=5.0
    )
    missing_vals = grid_simulator.estimate_local_utilization(
        aadt_index=None,
        trk_pct=float("nan"),
        nearest_mud_units=None,
        mud_dist_miles=float("inf"),
        dist_miles=None,
    )
    assert missing_vals == explicit_fallback
    assert 5.0 <= missing_vals <= 35.0


def test_calculate_payback_metrics_viable_site():
    res = grid_simulator.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=400000.0,
        utilization_pct=15.0,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
    )
    expected_kwh = 4 * 150.0 * 8760.0 * 0.15
    assert math.isclose(res["annual_kwh"], expected_kwh, rel_tol=1e-9)
    assert math.isclose(res["annual_revenue"], expected_kwh * 0.45, rel_tol=1e-9)
    assert math.isclose(res["annual_energy_cost"], expected_kwh * 0.15, rel_tol=1e-9)
    assert math.isclose(res["annual_om_cost"], 4 * 250.0 * 12.0, rel_tol=1e-9)
    expected_noi = expected_kwh * (0.45 - 0.15) - 12000.0
    assert math.isclose(res["annual_noi"], expected_noi, rel_tol=1e-9)
    assert res["is_viable"] is True
    assert math.isclose(res["simple_payback_years"], 400000.0 / expected_noi, rel_tol=1e-9)
    expected_roi = (((5.0 * expected_noi) - 400000.0) / 400000.0) * 100.0
    assert math.isclose(res["five_year_roi_pct"], expected_roi, rel_tol=1e-9)


def test_calculate_payback_metrics_non_viable_and_zero_noi():
    neg = grid_simulator.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=400000.0,
        utilization_pct=15.0,
        retail_price_kwh=0.10,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
    )
    assert neg["annual_noi"] < 0
    assert neg["is_viable"] is False
    assert neg["simple_payback_years"] is None

    zero_noi = grid_simulator.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=400000.0,
        utilization_pct=15.0,
        retail_price_kwh=0.15,
        utility_cost_kwh=0.15,
        monthly_om_per_port=0.0,
    )
    assert zero_noi["annual_noi"] == 0.0
    assert zero_noi["is_viable"] is False
    assert zero_noi["simple_payback_years"] is None


def test_streamlit_drawer_candidate_payback_and_non_viable_warning():
    def _offline_get(*args, **kwargs):
        raise requests.exceptions.ConnectionError("offline")

    with patch("requests.Session.get", side_effect=_offline_get):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.run()
        assert not at.exception

        # Select the first candidate site via the synced site selector
        selector = at.selectbox(key="ev_site_selector")
        candidate_idx = next(
            i for i, opt in enumerate(selector.options) if "[Candidate]" in str(opt)
        )
        selector.select_index(candidate_idx).run()
        assert not at.exception

        all_markdown = "\n".join(m.value for m in at.markdown)
        assert "Utilization & 5-Year Payback Estimator" in all_markdown
        assert "Annual Energy Dispensed:" in all_markdown
        assert "Gross Annual Revenue:" in all_markdown
        assert "Annual Utility & O&M Costs:" in all_markdown
        assert "Annual Net Operating Income (NOI):" in all_markdown
        assert "Simple Payback Period:" in all_markdown
        assert "5-Year Cumulative ROI:" in all_markdown

        all_captions = "\n".join(c.value for c in at.caption)
        assert "Editable heuristic estimate" in all_captions

        # Modify ports, power, pwa_met, utilization, utility cost, and O&M without errors
        ports_input = next(n for n in at.number_input if n.label == "Active Ports")
        ports_input.set_value(8).run()
        assert not at.exception

        power_select = next(s for s in at.selectbox if s.label == "Power per Port")
        power_select.select("350kW").run()
        assert not at.exception

        pwa_checkbox = next(c for c in at.checkbox if "Prevailing Wage" in c.label)
        pwa_checkbox.set_value(False).run()
        assert not at.exception

        util_input = next(n for n in at.number_input if "Port Utilization" in n.label)
        util_input.set_value(20.0).run()
        assert not at.exception

        om_input = next(n for n in at.number_input if "Monthly O&M" in n.label)
        om_input.set_value(300.0).run()
        assert not at.exception

        # Adjust retail price below blended utility cost -> triggers Not viable warning
        retail_input = next(n for n in at.number_input if "Retail Price" in n.label)
        retail_input.set_value(0.08).run()
        assert not at.exception

        all_markdown_after = "\n".join(m.value for m in at.markdown)
        assert "Not viable" in all_markdown_after
        warnings_text = "\n".join(w.value for w in at.warning)
        assert "Not viable" in warnings_text

        # Switch to an active charger anchor hub -> existing operational panel remains intact
        selector = at.selectbox(key="ev_site_selector")
        charger_idx = next(
            i for i, opt in enumerate(selector.options) if "[Active Charger Hub]" in str(opt)
        )
        selector.select_index(charger_idx).run()
        assert not at.exception

        charger_markdown = "\n".join(m.value for m in at.markdown)
        assert "Verified active load profile" in charger_markdown
        assert "Annual Energy Dispensed:" not in charger_markdown
