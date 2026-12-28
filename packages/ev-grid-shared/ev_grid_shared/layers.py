"""Shared PyDeck layer builders for EV Grid Simulators."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pydeck as pdk


def build_transmission_layer(trans_df: pd.DataFrame) -> pdk.Layer:
    """Build the high-voltage transmission PathLayer."""
    return pdk.Layer(
        "PathLayer",
        id="transmission_lines_layer",
        data=trans_df,
        get_path="path",
        get_color="color",
        width_units="pixels",
        width_scale=1,
        width_min_pixels=2,
        get_width="width",
        pickable=False,
    )


def build_kinetic_arcs_layer(candidates_df: pd.DataFrame) -> pdk.Layer:
    """Build the kinetic deficit ArcLayer connecting candidates to nearest chargers."""
    return pdk.Layer(
        "ArcLayer",
        id="kinetic_arcs",
        data=candidates_df,
        get_source_position=["source_lon", "source_lat"],
        get_target_position=["target_lon", "target_lat"],
        get_source_color="arc_color",
        get_target_color="arc_target_color",
        get_width=2.5,
        get_tilt=12,
        pickable=False,
    )


def build_candidate_sites_layer(candidates_df: pd.DataFrame) -> pdk.Layer:
    """Build the 3D ColumnLayer for candidate brownfield conversion sites."""
    return pdk.Layer(
        "ColumnLayer",
        id="candidate_sites",
        data=candidates_df,
        get_position=["source_lon", "source_lat"],
        get_elevation="elevation",
        elevation_scale=1,
        radius=130,
        get_fill_color="pillar_color",
        extruded=True,
        pickable=True,
        auto_highlight=True,
    )


def build_charger_layers(
    chargers_df: pd.DataFrame,
    *,
    core_elevation: float = 15,
    halo_stroked: bool = True,
) -> list[pdk.Layer]:
    """Build the ScatterplotLayer halo and ColumnLayer core (id='charger_core') for active DCFC hubs."""
    halo_kwargs: dict[str, Any] = {
        "id": "charger_halo",
        "data": chargers_df,
        "get_position": ["lon", "lat"],
        "get_radius": 700,
        "pickable": False,
    }
    if halo_stroked:
        halo_kwargs.update(
            {
                "filled": False,
                "stroked": True,
                "get_line_color": "color_halo",
                "get_line_width": 60,
                "line_width_min_pixels": 2.5,
            }
        )
    else:
        halo_kwargs["get_fill_color"] = "color_halo"

    layer_hub_halo = pdk.Layer("ScatterplotLayer", **halo_kwargs)
    layer_hub_core = pdk.Layer(
        "ColumnLayer",
        id="charger_core",
        data=chargers_df,
        get_position=["lon", "lat"],
        get_elevation=core_elevation,
        elevation_scale=1,
        radius=250,
        get_fill_color="color_core",
        extruded=True,
        pickable=True,
        auto_highlight=True,
    )
    return [layer_hub_halo, layer_hub_core]


def build_pydeck_layers(
    *,
    trans_df: pd.DataFrame | None = None,
    candidates_df: pd.DataFrame | None = None,
    chargers_df: pd.DataFrame | None = None,
    show_transmission: bool = True,
    show_arcs: bool = True,
    show_candidates: bool = True,
    show_chargers: bool = True,
    charger_core_elevation: float = 15,
    charger_halo_stroked: bool = True,
) -> list[pdk.Layer]:
    """Assemble the complete PyDeck layer stack with consistent layer IDs."""
    layers: list[pdk.Layer] = []

    if show_transmission and trans_df is not None and not trans_df.empty:
        layers.append(build_transmission_layer(trans_df))

    if show_arcs and show_candidates and candidates_df is not None and not candidates_df.empty:
        if {"target_lon", "target_lat"}.issubset(candidates_df.columns):
            arc_df = candidates_df.dropna(subset=["target_lon", "target_lat"])
        else:
            arc_df = candidates_df
        if not arc_df.empty:
            layers.append(build_kinetic_arcs_layer(arc_df))

    if show_candidates and candidates_df is not None and not candidates_df.empty:
        layers.append(build_candidate_sites_layer(candidates_df))

    if show_chargers and chargers_df is not None and not chargers_df.empty:
        layers.extend(
            build_charger_layers(
                chargers_df,
                core_elevation=charger_core_elevation,
                halo_stroked=charger_halo_stroked,
            )
        )

    return layers
