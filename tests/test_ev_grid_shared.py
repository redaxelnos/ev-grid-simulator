"""Unit tests for the shared ev_grid_shared package."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest
from ev_grid_shared import (
    THEME_TOKENS,
    CapexBreakdown,
    __version__,
    build_candidate_sites_layer,
    build_charger_layers,
    build_kinetic_arcs_layer,
    build_pydeck_layers,
    build_transmission_layer,
    calculate_capex,
    extract_transmission_paths,
    get_accessible_css,
    get_pydeck_tooltip_style,
    get_voltage_color,
    get_voltage_width,
    parse_map_selection,
)


def test_package_version_is_semver():
    parts = __version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)


@pytest.mark.parametrize(
    ("voltage", "expected_color", "expected_width"),
    [
        (500, [255, 107, 158, 240], 7.0),
        (765, [255, 107, 158, 240], 7.0),
        (345, [245, 166, 35, 235], 4.5),
        (230, [245, 166, 35, 235], 4.5),
        (138, [86, 180, 233, 230], 2.5),
        (0, [86, 180, 233, 230], 2.5),
        (None, [86, 180, 233, 230], 2.5),
    ],
)
def test_voltage_color_and_width_mapping(voltage, expected_color, expected_width):
    assert get_voltage_color(voltage) == expected_color
    assert get_voltage_width(voltage) == expected_width


def test_extract_transmission_paths_linestring_and_multilinestring():
    rows = [
        (
            500,
            json.dumps(
                {
                    "type": "LineString",
                    "coordinates": [[-80.1, 40.4], [-79.9, 40.5]],
                }
            ),
        ),
        (
            230,
            json.dumps(
                {
                    "type": "MultiLineString",
                    "coordinates": [
                        [[-80.2, 40.3], [-80.0, 40.4]],
                        [[-79.8, 40.5], [-79.7, 40.6]],
                    ],
                }
            ),
        ),
        (138, None),
        (138, "not-valid-json"),
    ]

    trans_df = extract_transmission_paths(rows)
    assert len(trans_df) == 3
    assert list(trans_df["voltage"]) == [500, 230, 230]
    assert trans_df.iloc[0]["color"] == [255, 107, 158, 240]
    assert trans_df.iloc[0]["width"] == 7.0
    assert trans_df.iloc[1]["color"] == [245, 166, 35, 235]
    assert trans_df.iloc[1]["width"] == 4.5


def test_extract_transmission_paths_with_bounds_and_geometries():
    rows = [
        (
            500,
            json.dumps(
                {
                    "type": "LineString",
                    "coordinates": [[-82.0, 40.4], [-80.5, 40.4], [-79.5, 40.5]],
                }
            ),
        ),
        (
            138,
            json.dumps(
                {
                    "type": "LineString",
                    "coordinates": [[-85.0, 35.0], [-84.0, 36.0]],
                }
            ),
        ),
    ]

    trans_df, geoms, voltages = extract_transmission_paths(
        rows,
        bounds=(-81.0, 39.8, -79.0, 41.5),
        include_geometries=True,
    )
    assert len(trans_df) == 1
    assert trans_df.iloc[0]["path"] == [[-80.5, 40.4], [-79.5, 40.5]]
    assert len(geoms) == 2
    assert voltages == [500, 138]


def test_extract_transmission_paths_empty_input():
    trans_df = extract_transmission_paths([])
    assert trans_df.empty


def test_build_pydeck_layers_includes_expected_ids_including_charger_core():
    trans_df = pd.DataFrame(
        [
            {
                "path": [[-80.0, 40.4], [-79.9, 40.5]],
                "voltage": 500,
                "color": [255, 107, 158, 240],
                "width": 7.0,
            }
        ]
    )
    candidates_df = pd.DataFrame(
        [
            {
                "source_lon": -80.0,
                "source_lat": 40.44,
                "target_lon": -79.99,
                "target_lat": 40.45,
                "elevation": 120.0,
                "pillar_color": [255, 107, 158, 255],
                "arc_color": [255, 107, 158, 210],
                "arc_target_color": [86, 227, 159, 210],
            }
        ]
    )
    chargers_df = pd.DataFrame(
        [
            {
                "lon": -79.99,
                "lat": 40.45,
                "color_core": [86, 227, 159, 255],
                "color_halo": [86, 227, 159, 200],
            }
        ]
    )

    layers = build_pydeck_layers(
        trans_df=trans_df,
        candidates_df=candidates_df,
        chargers_df=chargers_df,
        show_transmission=True,
        show_arcs=True,
        show_candidates=True,
        show_chargers=True,
    )
    layer_ids = [layer.id for layer in layers]
    assert layer_ids == [
        "transmission_lines_layer",
        "kinetic_arcs",
        "candidate_sites",
        "charger_halo",
        "charger_core",
    ]
    core_layer = next(layer for layer in layers if layer.id == "charger_core")
    assert core_layer.type == "ColumnLayer"
    assert core_layer.pickable is True


def test_build_pydeck_layers_respects_visibility_flags():
    candidates_df = pd.DataFrame([{"source_lon": -80.0, "source_lat": 40.44}])
    chargers_df = pd.DataFrame([{"lon": -79.99, "lat": 40.45}])

    layers = build_pydeck_layers(
        trans_df=pd.DataFrame(),
        candidates_df=candidates_df,
        chargers_df=chargers_df,
        show_transmission=False,
        show_arcs=False,
        show_candidates=False,
        show_chargers=True,
        charger_core_elevation=40,
        charger_halo_stroked=False,
    )
    assert [layer.id for layer in layers] == ["charger_halo", "charger_core"]


def test_individual_layer_builders():
    df = pd.DataFrame([{"x": 1}])
    trans_layer = build_transmission_layer(df)
    assert trans_layer.id == "transmission_lines_layer"
    trans_cfg = json.loads(trans_layer.to_json())
    assert "pixels" in str(trans_cfg["widthUnits"])
    assert trans_cfg["widthMaxPixels"] == 8
    assert trans_cfg["jointRounded"] is True
    assert trans_cfg["capRounded"] is True

    assert build_kinetic_arcs_layer(df).id == "kinetic_arcs"
    assert build_candidate_sites_layer(df).id == "candidate_sites"
    halo, core = build_charger_layers(df)
    assert halo.id == "charger_halo"
    assert core.id == "charger_core"


def test_parse_map_selection_candidate_charger_and_empty():
    candidate_event = SimpleNamespace(
        selection={"objects": {"candidate_sites": [{"site_title": "Gas A"}]}}
    )
    assert parse_map_selection(candidate_event) == ({"site_title": "Gas A"}, "candidate")

    charger_event = SimpleNamespace(
        selection={"objects": {"charger_core": [{"site_title": "DCFC Hub 1"}]}}
    )
    assert parse_map_selection(charger_event) == ({"site_title": "DCFC Hub 1"}, "charger")

    dict_event = {"selection": {"objects": {"charger_core": [{"site_title": "Dict Hub"}]}}}
    assert parse_map_selection(dict_event) == ({"site_title": "Dict Hub"}, "charger")

    assert parse_map_selection(None) == (None, None)
    assert parse_map_selection(SimpleNamespace(selection=None)) == (None, None)
    assert parse_map_selection(SimpleNamespace(selection={"objects": {}})) == (None, None)


def test_calculate_capex_regional_and_national_scenarios():
    # Regional modular 4x150kW at high stress (>= 80.0)
    regional = calculate_capex(
        ports=4,
        power="150kW",
        stress_score=85.0,
        prefabricated=False,
        high_stress_threshold=80.0,
        moderate_stress_threshold=65.0,
    )
    assert isinstance(regional, CapexBreakdown)
    assert regional.power_kw == 150
    assert regional.total_mw == pytest.approx(0.6)
    assert regional.hardware_cost == pytest.approx(220000.0)
    assert regional.civil_cost == pytest.approx(67000.0)
    assert regional.make_ready_multiplier == 1.85
    assert regional.make_ready_cost == pytest.approx(101000.0 * 1.85)
    assert regional.total_capex == pytest.approx(220000.0 + 67000.0 + 101000.0 * 1.85)

    # National prefabricated 4x150kW at score 85.0 (moderate under 95/80 thresholds)
    national_prefab = calculate_capex(
        ports=4,
        power=150,
        stress_score=85.0,
        prefabricated=True,
        high_stress_threshold=95.0,
        moderate_stress_threshold=80.0,
    )
    assert national_prefab.hardware_cost == pytest.approx(220000.0 * 0.65)
    assert national_prefab.civil_cost == pytest.approx(67000.0 * 0.40)
    assert national_prefab.make_ready_multiplier == 1.35
    assert national_prefab.make_ready_cost == pytest.approx(101000.0 * 1.35)

    # 350kW low stress
    fast_low = calculate_capex(ports=6, power="350kW", stress_score=50.0)
    assert fast_low.power_kw == 350
    assert fast_low.total_mw == pytest.approx(2.1)
    assert fast_low.hardware_cost == pytest.approx(6 * 115000.0)
    assert fast_low.make_ready_multiplier == 1.0


def test_theme_css_helpers():
    css_default = get_accessible_css()
    assert ".stApp" not in css_default
    assert ".iso-badge" not in css_default

    css_national = get_accessible_css(include_iso_badge=True, include_stapp=True)
    assert ".stApp" in css_national
    assert ".iso-badge" in css_national

    tooltip_style = get_pydeck_tooltip_style()
    assert tooltip_style["backgroundColor"] == THEME_TOKENS["bg_primary"]


def test_version_is_0_2_0_and_exports_all_consolidated_submodules():
    import ev_grid_shared

    assert ev_grid_shared.__version__ == "0.2.0"
    for name in (
        "capex",
        "copy",
        "metrics",
        "legends",
        "iso",
        "tract_lookup",
        "shortlist",
        "a11y_controls",
    ):
        assert hasattr(ev_grid_shared, name)


def test_reconciled_capex_supports_both_legacy_and_section_30c_apis():
    from ev_grid_shared.capex import (
        ARCHITECTURE_MODULAR,
        ARCHITECTURE_PREFAB,
        ARCHITECTURES,
        POWER_OPTIONS,
        calculate_section_30c_credit,
    )

    assert len(ARCHITECTURES) == 2
    assert POWER_OPTIONS == ["150kW", "350kW"]

    res_domain = calculate_capex(
        ports=4,
        power_kw=150,
        stress_score=85.0,
        architecture=ARCHITECTURE_PREFAB,
        pwa_met=True,
        is_30c_eligible=True,
        tract_verified=True,
    )
    res_legacy = calculate_capex(
        ports=4,
        power="150kW",
        stress_score=85.0,
        prefabricated=True,
    )
    assert res_domain.gross_capex == res_domain.total_capex == res_legacy.total_capex
    assert res_domain.make_ready_base == res_legacy.make_ready_base
    assert res_domain.tax_credit == calculate_section_30c_credit(
        res_domain.gross_capex, ports=4, pwa_met=True, is_30c_eligible=True, tract_verified=True
    )
    assert res_domain.net_capex == pytest.approx(res_domain.gross_capex - res_domain.tax_credit)
    assert res_legacy.architecture == ARCHITECTURE_PREFAB
    assert calculate_capex(ports=4, power=150).architecture == ARCHITECTURE_MODULAR


def test_legends_and_transmission_share_single_voltage_definition_without_duplicate_rows():
    from ev_grid_shared import legends, transmission

    assert transmission.get_voltage_color is legends.get_voltage_color
    assert transmission.get_voltage_width is legends.get_voltage_width

    for is_stress_mode in (False, True):
        html = legends.build_map_legend_html(is_stress_mode=is_stress_mode, show_arcs=True)
        assert "230\u2013499 kV" in html
        assert "230-499 kV" not in html
        assert "65-79" not in html
        assert "1.00-1.99" not in html


def test_iso_strtree_batch_and_pooled_session():
    from ev_grid_shared import iso

    batch = iso.resolve_site_isos([-79.9959, -104.9903], [40.4406, 39.7392])
    assert batch[0][0] == "PJM"
    assert batch[1] == (iso.UNMAPPED_ISO_CODE, iso.UNMAPPED_ISO_NAME)

    session = iso.create_eia_http_session(pool_size=4)
    try:
        assert session.get_adapter("https://api.eia.gov")._pool_maxsize >= 4
    finally:
        session.close()


def test_tract_lookup_package_data_and_explicit_path(tmp_path):
    from ev_grid_shared import tract_lookup

    table = tract_lookup.load_eligibility_table()
    assert len(table) > 50000

    custom_csv = tmp_path / "custom_tracts.csv"
    custom_csv.write_text(
        "geoid,is_j40_dac,is_30c_eligible,dataset_vintage\n42003020100,1,1,TestVintage\n",
        encoding="utf-8",
    )
    custom_table = tract_lookup.load_eligibility_table(path=custom_csv)
    assert "42003020100" in custom_table
    assert custom_table["42003020100"]["dataset_vintage"] == "TestVintage"


def test_shortlist_parameterized_pa_and_national_defaults():
    from ev_grid_shared import shortlist

    df = pd.DataFrame(
        [
            {
                "site_title": "Site A",
                "dist_miles": 3.0,
                "trans_dist_miles": 0.5,
                "real_grid_stress": 60.0,
                "is_j40_dac": True,
                "source_lat": 40.44,
                "source_lon": -79.99,
                "nearest_charger": "Hub 1",
                "pillar_color": [255, 0, 0, 255],
            },
            {
                "site_title": "Site B",
                "dist_miles": 0.5,
                "trans_dist_miles": 2.5,
                "real_grid_stress": 85.0,
                "is_j40_dac": False,
                "source_lat": 40.45,
                "source_lon": -79.98,
                "nearest_charger": "Hub 2",
                "pillar_color": [0, 255, 0, 255],
            },
        ]
    )
    ranked = shortlist.compute_suitability_scores(df, weights=shortlist.NATIONAL_DEFAULT_WEIGHTS)
    assert ranked.iloc[0]["site_title"] == "Site A"
    csv_text = shortlist.export_shortlist_csv(
        ranked,
        display_columns=shortlist.NATIONAL_SHORTLIST_DISPLAY_COLUMNS,
        export_labels=shortlist.NATIONAL_EXPORT_COLUMN_LABELS,
    ).decode("utf-8")
    assert "Nearest Active DCFC Hub" in csv_text
    assert "pillar_color" not in csv_text


def test_a11y_controls_uses_stretch_width_and_valid_syntax():
    import inspect

    from ev_grid_shared import a11y_controls

    src = inspect.getsource(a11y_controls)
    assert src.count('width="stretch"') == 3
    assert "use_container_width" not in src
    assert "zip(cols, actions, strict=True)" in src
    poly, err = a11y_controls.build_bounding_box_polygon(40.6, 40.2, -79.7, -80.3)
    assert err is None and poly is not None
