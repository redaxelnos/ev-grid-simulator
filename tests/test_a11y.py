import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import a11y_helpers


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
        column_labels={"site_title": "Site Name", "status": "Classification", "dist_miles": "Nearest DCFC (mi)"},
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
