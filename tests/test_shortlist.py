"""Tests for ranked candidate shortlist scoring, CSV/GeoJSON export, and Streamlit UI integration."""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

from shortlist_utils import (
    DEFAULT_WEIGHTS,
    INTERNAL_RENDER_COLUMNS,
    compute_suitability_scores,
    export_shortlist_csv,
    export_shortlist_geojson,
    min_max_normalize,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_candidates() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "site_title": "Alpha Station",
                "status": "EV Desert (>2.0 mi)",
                "dist_miles": 4.2,
                "trans_dist_miles": 0.4,
                "real_grid_stress": 55.0,
                "is_j40_dac": True,
                "j40_status": "Yes (CEJST v1.0 DAC)",
                "source_lat": 40.4406,
                "source_lon": -79.9959,
                "aadt_index": 24000,
                "trk_pct": 8.5,
                "nearest_mud_name": "Riverview Apts",
                "nearest_mud_units": 220,
                "mud_dist_miles": 0.3,
                "feeder_headroom_pct": 82.0,
                "tract_geoid": "42003020100",
                "section_30c_status": "Eligible",
                "pillar_color": [255, 107, 158, 255],
                "arc_color": [255, 107, 158, 210],
                "arc_target_color": [86, 227, 159, 210],
                "elevation": 336.0,
            },
            {
                "site_title": "Beta Station",
                "status": "Well-Served (<1.0 mi)",
                "dist_miles": 0.5,
                "trans_dist_miles": 2.8,
                "real_grid_stress": 92.0,
                "is_j40_dac": False,
                "j40_status": "No",
                "source_lat": 40.4510,
                "source_lon": -79.9800,
                "aadt_index": 6000,
                "trk_pct": 3.0,
                "nearest_mud_name": "Small Court",
                "nearest_mud_units": 20,
                "mud_dist_miles": 1.8,
                "feeder_headroom_pct": 25.0,
                "tract_geoid": "42003020200",
                "section_30c_status": "Not Eligible",
                "pillar_color": [86, 180, 233, 235],
                "arc_color": [86, 180, 233, 200],
                "arc_target_color": [86, 227, 159, 210],
                "elevation": 40.0,
            },
            {
                "site_title": "Gamma Station",
                "status": "Moderate Gap (1.0-2.0 mi)",
                "dist_miles": 1.8,
                "trans_dist_miles": 1.2,
                "real_grid_stress": 70.0,
                "is_j40_dac": True,
                "j40_status": "Yes (CEJST v1.0 DAC)",
                "source_lat": 40.4600,
                "source_lon": -80.0100,
                "aadt_index": 15000,
                "trk_pct": 5.5,
                "nearest_mud_name": "Oak Towers",
                "nearest_mud_units": 120,
                "mud_dist_miles": 0.7,
                "feeder_headroom_pct": 60.0,
                "tract_geoid": "42003020300",
                "section_30c_status": "Eligible",
                "pillar_color": [245, 166, 35, 245],
                "arc_color": [245, 166, 35, 205],
                "arc_target_color": [86, 227, 159, 210],
                "elevation": 144.0,
            },
        ]
    )


def test_min_max_normalize_handles_constant_single_row_and_nans():
    # Single row -> neutral 0.5, no ZeroDivisionError
    single = min_max_normalize(pd.Series([42.0]))
    assert list(single) == [0.5]

    # Constant column -> neutral 0.5
    const = min_max_normalize(pd.Series([5.0, 5.0, 5.0]), invert=True)
    assert list(const) == [0.5, 0.5, 0.5]

    # All NaN -> neutral 0.5
    all_nan = min_max_normalize(pd.Series([np.nan, np.nan]))
    assert list(all_nan) == [0.5, 0.5]

    # Standard ascending and inverted
    asc = min_max_normalize(pd.Series([10.0, 20.0, 30.0]), invert=False)
    assert pytest.approx(list(asc)) == [0.0, 0.5, 1.0]
    inv = min_max_normalize(pd.Series([10.0, 20.0, 30.0]), invert=True)
    assert pytest.approx(list(inv)) == [1.0, 0.5, 0.0]


def test_suitability_scoring_is_deterministic_and_bounded():
    df = _sample_candidates()
    first = compute_suitability_scores(df, DEFAULT_WEIGHTS)
    second = compute_suitability_scores(df.sample(frac=1.0, random_state=7), DEFAULT_WEIGHTS)

    assert list(first["site_title"]) == list(second["site_title"])
    assert list(first["suitability_score"]) == list(second["suitability_score"])
    assert list(first["rank"]) == [1, 2, 3]
    assert first["suitability_score"].between(0.0, 100.0).all()
    assert first.iloc[0]["site_title"] == "Alpha Station"
    assert first.iloc[-1]["site_title"] == "Beta Station"


def test_suitability_scoring_responds_to_weight_changes_and_zero_weights():
    df = _sample_candidates()
    df.loc[df["site_title"] == "Beta Station", "aadt_index"] = 99999

    traffic_only = dict.fromkeys(DEFAULT_WEIGHTS, 0.0)
    traffic_only["traffic_aadt"] = 100.0
    ranked_traffic = compute_suitability_scores(df, traffic_only)
    assert ranked_traffic.iloc[0]["site_title"] == "Beta Station"

    all_zero = dict.fromkeys(DEFAULT_WEIGHTS, 0.0)
    ranked_zero = compute_suitability_scores(df, all_zero)
    assert (ranked_zero["suitability_score"] == 0.0).all()
    # Deterministic alphabetical tie-breaker
    assert list(ranked_zero["site_title"]) == ["Alpha Station", "Beta Station", "Gamma Station"]


def test_csv_export_has_human_readable_headers_and_excludes_render_columns():
    ranked = compute_suitability_scores(_sample_candidates(), DEFAULT_WEIGHTS)
    csv_bytes = export_shortlist_csv(ranked)
    text = csv_bytes.decode("utf-8")

    reader = csv.DictReader(io.StringIO(text))
    headers = reader.fieldnames or []
    rows = list(reader)

    assert len(rows) == 3
    assert "Rank" in headers
    assert "Site Name" in headers
    assert "Suitability Score (0-100)" in headers
    for forbidden in INTERNAL_RENDER_COLUMNS:
        assert forbidden not in headers
        assert forbidden.replace("_", " ").title() not in headers
    assert rows[0]["Rank"] == "1"
    assert rows[0]["Site Name"] == "Alpha Station"


def test_geojson_export_is_valid_rfc7946_feature_collection():
    ranked = compute_suitability_scores(_sample_candidates(), DEFAULT_WEIGHTS)
    geojson_bytes = export_shortlist_geojson(ranked)
    fc = json.loads(geojson_bytes.decode("utf-8"))

    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 3

    first = fc["features"][0]
    assert first["type"] == "Feature"
    assert first["geometry"]["type"] == "Point"
    assert first["geometry"]["coordinates"] == [-79.9959, 40.4406]
    props = first["properties"]
    assert props["rank"] == 1
    assert props["site_title"] == "Alpha Station"
    assert "suitability_score" in props
    assert "aadt_index" in props
    for forbidden in INTERNAL_RENDER_COLUMNS:
        assert forbidden not in props


def test_empty_dataframe_handling():
    empty_df = pd.DataFrame(columns=list(_sample_candidates().columns))
    ranked = compute_suitability_scores(empty_df, DEFAULT_WEIGHTS)
    assert ranked.empty
    assert export_shortlist_csv(ranked) == b""
    fc = json.loads(export_shortlist_geojson(ranked).decode("utf-8"))
    assert fc == {"type": "FeatureCollection", "features": []}


def test_performance_1000_rows_under_500ms():
    rng = np.random.default_rng(42)
    n = 1000
    large_df = pd.DataFrame(
        {
            "site_title": [f"Site {i:04d}" for i in range(n)],
            "status": ["EV Desert (>2.0 mi)"] * n,
            "dist_miles": rng.uniform(0.1, 8.0, n),
            "trans_dist_miles": rng.uniform(0.1, 5.0, n),
            "real_grid_stress": rng.uniform(30.0, 100.0, n),
            "is_j40_dac": rng.choice([True, False], n),
            "j40_status": ["Yes"] * n,
            "source_lat": rng.uniform(40.2, 40.7, n),
            "source_lon": rng.uniform(-80.3, -79.7, n),
            "aadt_index": rng.integers(2000, 45000, n),
            "trk_pct": rng.uniform(1.0, 15.0, n),
            "nearest_mud_name": ["MUD A"] * n,
            "nearest_mud_units": rng.integers(0, 400, n),
            "mud_dist_miles": rng.uniform(0.1, 4.0, n),
            "feeder_headroom_pct": rng.uniform(10.0, 95.0, n),
            "pillar_color": [[255, 107, 158, 255]] * n,
            "arc_color": [[255, 107, 158, 210]] * n,
            "arc_target_color": [[86, 227, 159, 210]] * n,
            "elevation": rng.uniform(40.0, 400.0, n),
        }
    )

    start = time.perf_counter()
    ranked = compute_suitability_scores(large_df, DEFAULT_WEIGHTS)
    csv_bytes = export_shortlist_csv(ranked)
    geojson_bytes = export_shortlist_geojson(ranked)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert len(ranked) == n
    assert len(csv_bytes) > 0
    assert len(geojson_bytes) > 0
    assert elapsed_ms < 500.0, f"Scoring + export took {elapsed_ms:.1f} ms (>= 500 ms budget)"


def test_streamlit_shortlist_table_and_downloads_render(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.delenv("NREL_API_KEY", raising=False)
    mock_session = MagicMock()
    mock_session.get.side_effect = requests.exceptions.ConnectionError("offline")

    with patch("requests.Session", return_value=mock_session):
        at = AppTest.from_file(str(REPO_ROOT / "grid_simulator.py"), default_timeout=30).run()

    assert not at.exception, f"App raised unexpected exception: {at.exception}"
    assert len(at.dataframe) >= 1
    df_widget = at.dataframe[0].value
    assert "rank" in df_widget.columns
    assert "suitability_score" in df_widget.columns
    assert "site_title" in df_widget.columns
    assert len(df_widget) > 0
