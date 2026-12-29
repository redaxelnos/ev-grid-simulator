"""Transmission corridor GeoJSON parsing and voltage visual encoding helpers."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

import pandas as pd
from shapely.geometry import shape


def get_voltage_color(voltage: float | int | None) -> list[int]:
    """Map transmission line voltage (kV) to an accessible RGBA color."""
    val = float(voltage or 0)
    if val >= 500:
        return [255, 107, 158, 240]
    if val >= 230:
        return [245, 166, 35, 235]
    return [86, 180, 233, 230]


def get_voltage_width(voltage: float | int | None) -> float:
    """Map transmission line voltage (kV) to a pixel line width."""
    val = float(voltage or 0)
    if val >= 500:
        return 7.0
    if val >= 230:
        return 4.5
    return 2.5


def _filter_coords(
    coords: list[Any],
    bounds: tuple[float, float, float, float] | None,
) -> list[list[float]]:
    if bounds is None:
        return [[pt[0], pt[1]] for pt in coords if len(pt) >= 2]
    min_lon, min_lat, max_lon, max_lat = bounds
    return [
        [pt[0], pt[1]]
        for pt in coords
        if len(pt) >= 2 and min_lon <= pt[0] <= max_lon and min_lat <= pt[1] <= max_lat
    ]


def extract_transmission_paths(
    rows: Iterable[tuple[Any, str | None]],
    bounds: tuple[float, float, float, float] | None = None,
    include_geometries: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list[Any], list[Any]]:
    """Extract PyDeck path records from PostGIS ``(voltage, geojson)`` rows.

    Parameters
    ----------
    rows:
        Iterable of ``(voltage, geojson_str)`` tuples returned by PostGIS.
    bounds:
        Optional ``(min_lon, min_lat, max_lon, max_lat)`` bounding box used to
        clip individual vertices.
    include_geometries:
        When ``True``, also return ``(trans_df, geometries, voltages)`` with
        Shapely geometries suitable for constructing a GeoDataFrame.
    """
    paths: list[dict[str, Any]] = []
    geometries: list[Any] = []
    voltages: list[Any] = []

    for row in rows:
        voltage = row[0] if row[0] is not None else 0
        geojson_str = row[1]
        if not geojson_str:
            continue
        try:
            geom_dict = json.loads(geojson_str) if isinstance(geojson_str, str) else geojson_str
        except (TypeError, ValueError):
            continue
        if not isinstance(geom_dict, dict):
            continue

        geom_type = geom_dict.get("type")
        coords = geom_dict.get("coordinates", [])

        if include_geometries:
            shp = shape(geom_dict)
            if shp.is_empty:
                continue
            geometries.append(shp)
            voltages.append(voltage)

        if geom_type == "LineString":
            clean_coords = _filter_coords(coords, bounds)
            if len(clean_coords) >= 2:
                paths.append({"path": clean_coords, "voltage": voltage})
        elif geom_type == "MultiLineString":
            for line_coords in coords:
                clean_line_coords = _filter_coords(line_coords, bounds)
                if len(clean_line_coords) >= 2:
                    paths.append({"path": clean_line_coords, "voltage": voltage})

    trans_df = pd.DataFrame(paths)
    if not trans_df.empty:
        trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
        trans_df["width"] = trans_df["voltage"].apply(get_voltage_width)

    if include_geometries:
        return trans_df, geometries, voltages
    return trans_df
