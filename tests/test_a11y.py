import ast
import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

a11y_helpers = importlib.import_module("a11y_helpers")


def test_build_heading_html_decouples_semantic_and_visual_levels():
    html_out = a11y_helpers.build_heading_html("Section <Title>", level=2, visual_level=3)
    assert html_out == '<h2 class="a11y-heading a11y-h3">Section &lt;Title&gt;</h2>'

    compact_out = a11y_helpers.build_heading_html("Methodology", level=3, visual_level="compact")
    assert compact_out == '<h3 class="a11y-heading a11y-h-compact">Methodology</h3>'


@pytest.mark.parametrize("bad_level", [0, 7, -1, "2"])
def test_build_heading_html_validates_level(bad_level):
    with pytest.raises(ValueError):
        a11y_helpers.build_heading_html("Bad", level=bad_level)


def test_format_markdown_list_strips_unicode_bullets():
    md = a11y_helpers.format_markdown_list(
        ["• **First:** value", "▪ Second item", "Third item"],
        intro="**Summary:**",
    )
    assert "•" not in md
    assert "▪" not in md
    assert md == "**Summary:**\n\n- **First:** value\n- Second item\n- Third item"


def test_build_live_region_html_aria_attributes():
    polite = a11y_helpers.build_live_region_html(
        "kpi-status", "12 sites <ready>", politeness="polite"
    )
    assert 'role="status"' in polite
    assert 'aria-live="polite"' in polite
    assert 'aria-atomic="true"' in polite
    assert "12 sites &lt;ready&gt;" in polite

    alert = a11y_helpers.build_live_region_html(
        "alert-status", "No results", politeness="assertive"
    )
    assert 'role="alert"' in alert
    assert 'aria-live="assertive"' in alert
    assert 'aria-atomic="true"' in alert


def test_live_region_updates_stable_placeholder_in_place():
    fake_placeholder = MagicMock()
    fake_container = MagicMock()
    fake_container.empty.return_value = fake_placeholder

    region = a11y_helpers.mount_live_region(
        "ev-kpi-status", politeness="polite", container=fake_container
    )
    fake_container.empty.assert_called_once()
    assert fake_placeholder.markdown.call_count == 1

    region.announce("Updated   KPI   summary")
    assert region.last_message == "Updated KPI summary"
    assert fake_placeholder.markdown.call_count == 2
    rendered_html = fake_placeholder.markdown.call_args.args[0]
    assert 'id="ev-kpi-status"' in rendered_html
    assert 'role="status"' in rendered_html
    assert "Updated KPI summary" in rendered_html

    region.clear()
    assert region.last_message == ""


def test_grid_simulator_uses_shared_helpers_and_valid_heading_outline():
    source = (REPO_ROOT / "grid_simulator.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    assert "from a11y_helpers import" in source
    assert "st.subheader(" not in source
    assert 'mount_live_region("ev-kpi-status"' in source
    assert 'mount_live_region("ev-roi-status"' in source
    assert 'mount_live_region("ev-alert-status"' in source

    heading_levels = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "render_heading"
        ):
            heading_levels.extend(
                kw.value.value
                for kw in node.keywords
                if kw.arg == "level" and isinstance(kw.value, ast.Constant)
            )
    assert 2 in heading_levels
    assert 3 in heading_levels
    assert 4 in heading_levels


def test_decorative_icon_hides_emoji_from_assistive_tech():
    rendered = a11y_helpers.decorative_icon("⚡")
    assert 'aria-hidden="true"' in rendered
    assert "⚡" in rendered


def test_build_summary_html_has_region_live_and_escapes_html():
    markup = a11y_helpers.build_summary_html(
        "Map <Summary>",
        "Showing 5 sites & <script>alert(1)</script>",
        region_label="EV Grid Map Summary",
    )
    assert 'role="region"' in markup
    assert 'aria-live="polite"' in markup
    assert 'aria-label="EV Grid Map Summary"' in markup
    assert "<script>" not in markup
    assert "&lt;script&gt;" in markup


def test_build_accessible_table_html_renders_semantic_table():
    df = pd.DataFrame(
        [
            {"site_title": "Station <A>", "status": "EV Desert", "dist_miles": 2.4},
            {"site_title": "Station B", "status": "Well-Served", "dist_miles": 0.5},
        ]
    )
    markup = a11y_helpers.build_accessible_table_html(
        df,
        caption="Candidate Sites",
        columns=["site_title", "status", "dist_miles"],
        column_labels={
            "site_title": "Site Name",
            "status": "Classification",
            "dist_miles": "Nearest DCFC (mi)",
        },
    )
    assert '<table class="a11y-data-table">' in markup
    assert "<caption>Candidate Sites</caption>" in markup
    assert '<th scope="col">Site Name</th>' in markup
    assert '<th scope="col">Classification</th>' in markup
    assert "Station &lt;A&gt;" in markup
    assert 'tabindex="0"' in markup


def test_build_accessible_table_html_handles_empty_dataframe():
    markup = a11y_helpers.build_accessible_table_html(
        pd.DataFrame(),
        caption="Empty Table",
        empty_message="No sites found.",
    )
    assert "<caption>Empty Table</caption>" in markup
    assert "No sites found." in markup
