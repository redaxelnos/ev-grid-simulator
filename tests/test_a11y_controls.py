"""Tests for keyboard-accessible site selection and single-pointer map controls."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import a11y_controls  # noqa: E402


def test_apply_navigation_action_pan_zoom_and_reset():
    lat, lon, zoom = 40.4406, -79.9959, 9.8
    step = a11y_controls.compute_pan_step(zoom)
    assert step > 0

    n_lat, n_lon, n_zoom = a11y_controls.apply_navigation_action(
        lat, lon, zoom, "pan_north", lat, lon, zoom
    )
    assert n_lat > lat and n_lon == lon and n_zoom == zoom

    s_lat, s_lon, _ = a11y_controls.apply_navigation_action(
        lat, lon, zoom, "pan_south", lat, lon, zoom
    )
    assert s_lat < lat and s_lon == lon

    e_lat, e_lon, _ = a11y_controls.apply_navigation_action(
        lat, lon, zoom, "pan_east", lat, lon, zoom
    )
    assert e_lon > lon and e_lat == lat

    w_lat, w_lon, _ = a11y_controls.apply_navigation_action(
        lat, lon, zoom, "pan_west", lat, lon, zoom
    )
    assert w_lon < lon and w_lat == lat

    _, _, zi = a11y_controls.apply_navigation_action(
        lat, lon, zoom, "zoom_in", lat, lon, zoom, max_zoom=16.0
    )
    assert zi == pytest.approx(10.8)

    _, _, zo = a11y_controls.apply_navigation_action(
        lat, lon, zoom, "zoom_out", lat, lon, zoom, min_zoom=4.0
    )
    assert zo == pytest.approx(8.8)

    r_lat, r_lon, r_zoom = a11y_controls.apply_navigation_action(
        41.0, -78.0, 14.0, "reset", lat, lon, zoom
    )
    assert (r_lat, r_lon, r_zoom) == (lat, lon, zoom)


def test_sync_selection_from_map_avoids_overwriting_newer_keyboard_selection():
    fake_state = {}
    valid_ids = ["candidate:0", "candidate:1", "charger:0"]

    with patch.object(a11y_controls.st, "session_state", fake_state):
        # 1. Pointer click selects candidate:0
        selected = a11y_controls.sync_selection_from_map(
            state_prefix="ev_site",
            selector_key="ev_site_selector",
            map_selected_id="candidate:0",
            valid_ids=valid_ids,
        )
        assert selected == "candidate:0"
        assert fake_state["ev_site_selector"] == "candidate:0"
        assert fake_state["ev_site_source"] == "map"

        # 2. Keyboard user switches selector to charger:0
        fake_state["ev_site_selected_id"] = "charger:0"
        fake_state["ev_site_selector"] = "charger:0"
        fake_state["ev_site_source"] = "selector"

        # 3. On next rerun, PyDeck still reports stale map_selected_id="candidate:0"
        selected_after = a11y_controls.sync_selection_from_map(
            state_prefix="ev_site",
            selector_key="ev_site_selector",
            map_selected_id="candidate:0",
            valid_ids=valid_ids,
        )
        assert selected_after == "charger:0"
        assert fake_state["ev_site_selector"] == "charger:0"

        # 4. A genuinely new map click on candidate:1 updates both state and selector
        selected_new = a11y_controls.sync_selection_from_map(
            state_prefix="ev_site",
            selector_key="ev_site_selector",
            map_selected_id="candidate:1",
            valid_ids=valid_ids,
        )
        assert selected_new == "candidate:1"
        assert fake_state["ev_site_selector"] == "candidate:1"
        assert fake_state["ev_site_source"] == "map"


def test_focus_map_on_updates_center_and_enforces_min_zoom():
    fake_state = {
        "ev_grid_map_view_lat": 40.0,
        "ev_grid_map_view_lon": -80.0,
        "ev_grid_map_view_zoom": 9.8,
    }
    with patch.object(a11y_controls.st, "session_state", fake_state):
        a11y_controls.focus_map_on("ev_grid_map_view", 40.45, -79.95, min_zoom=12.5)
    assert fake_state["ev_grid_map_view_lat"] == pytest.approx(40.45)
    assert fake_state["ev_grid_map_view_lon"] == pytest.approx(-79.95)
    assert fake_state["ev_grid_map_view_zoom"] == pytest.approx(12.5)


def test_grid_simulator_contains_keyboard_selector_and_nav_controls():
    source = (REPO_ROOT / "grid_simulator.py").read_text(encoding="utf-8")
    assert "render_map_navigation_controls" in source
    assert "render_synced_selectbox" in source
    assert "sync_selection_from_map" in source
    assert "Site Selector" in source


def test_map_navigation_controls_live_region_and_plain_labels():
    source = (REPO_ROOT / "a11y_controls.py").read_text(encoding="utf-8")
    assert "queue_live_announcement(" in source
    assert "flush_live_announcement(" in source
    assert "mount_live_region(" in source
    for emoji in ('"🧭 ', '"\u2795 ', '"\u2796 ', '"🔄 ', '"⬆️ ', '"⬇️ ', '"⬅️ ', '"➡️ '):
        assert emoji not in source
