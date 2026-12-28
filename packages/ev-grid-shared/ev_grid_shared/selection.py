"""Shared PyDeck map click selection parser."""

from __future__ import annotations

from typing import Any


def parse_map_selection(map_selection: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Extract ``(selected_site, site_type)`` from a Streamlit PyDeck selection event.

    Returns ``(site_dict, "candidate")`` for ``candidate_sites`` clicks,
    ``(site_dict, "charger")`` for ``charger_core`` clicks, or ``(None, None)``.
    """
    if not map_selection:
        return None, None

    selection = getattr(map_selection, "selection", None)
    if selection is None and isinstance(map_selection, dict):
        selection = map_selection.get("selection")
    if not isinstance(selection, dict):
        return None, None

    sel_objects = selection.get("objects") or {}
    if sel_objects.get("candidate_sites"):
        return sel_objects["candidate_sites"][0], "candidate"
    if sel_objects.get("charger_core"):
        return sel_objects["charger_core"][0], "charger"
    return None, None
