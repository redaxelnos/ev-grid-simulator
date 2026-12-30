"""Thin compatibility shim binding Pennsylvania defaults to ``ev_grid_shared.shortlist``."""

from __future__ import annotations

from typing import Any

from ev_grid_shared import shortlist as _impl

INTERNAL_RENDER_COLUMNS = _impl.INTERNAL_RENDER_COLUMNS
DEFAULT_WEIGHTS = _impl.PA_DEFAULT_WEIGHTS
SHORTLIST_DISPLAY_COLUMNS = _impl.PA_SHORTLIST_DISPLAY_COLUMNS
EXPORT_COLUMN_LABELS = _impl.PA_EXPORT_COLUMN_LABELS
min_max_normalize = _impl.min_max_normalize


def compute_suitability_scores(df: Any, weights: Any = None) -> Any:
    return _impl.compute_suitability_scores(df, DEFAULT_WEIGHTS if weights is None else weights)


def prepare_export_dataframe(ranked_df: Any, display_columns: Any = None) -> Any:
    cols = SHORTLIST_DISPLAY_COLUMNS if display_columns is None else display_columns
    return _impl.prepare_export_dataframe(ranked_df, display_columns=cols)


def export_shortlist_csv(
    ranked_df: Any, display_columns: Any = None, export_labels: Any = None
) -> bytes:
    cols = SHORTLIST_DISPLAY_COLUMNS if display_columns is None else display_columns
    labels = EXPORT_COLUMN_LABELS if export_labels is None else export_labels
    return _impl.export_shortlist_csv(ranked_df, display_columns=cols, export_labels=labels)


def export_shortlist_geojson(ranked_df: Any, display_columns: Any = None) -> bytes:
    cols = SHORTLIST_DISPLAY_COLUMNS if display_columns is None else display_columns
    return _impl.export_shortlist_geojson(ranked_df, display_columns=cols)
