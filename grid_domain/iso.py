"""Non-overlapping U.S. balancing authority (ISO) polygons and EIA-930 telemetry helpers."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from typing import Any

import requests
from shapely.geometry import Point, Polygon

logger = logging.getLogger(__name__)

UNMAPPED_ISO_CODE = "UNMAPPED"
UNMAPPED_ISO_NAME = "Unmapped Balancing Authority"
BASELINE_REGION_LOAD_PCT = 70.0
EIA_CACHE_TTL_SECONDS = 3600


def _build_region(
    name: str,
    code: str,
    coords: list[tuple[float, float]],
    center: tuple[float, float],
) -> dict[str, Any]:
    polygon = Polygon(coords)
    return {
        "name": name,
        "code": code,
        "polygon": polygon,
        "bounds": polygon.bounds,
        "center": center,
    }


ISO_FOOTPRINTS: dict[str, dict[str, Any]] = {
    "PJM": _build_region(
        name="PJM Interconnection (Mid-Atlantic / East)",
        code="PJM",
        coords=[
            (-84.82, 36.55),
            (-73.9, 36.55),
            (-73.9, 40.5),
            (-74.25, 40.5),
            (-74.25, 41.0),
            (-75.35, 42.0),
            (-84.82, 42.0),
        ],
        center=(40.0, -79.5),
    ),
    "MISO": _build_region(
        name="MISO (Midwest ISO)",
        code="MISO",
        coords=[
            (-94.6, 28.9),
            (-88.5, 28.9),
            (-88.5, 34.98),
            (-90.3, 34.98),
            (-90.3, 36.68),
            (-84.82, 36.68),
            (-84.82, 42.0),
            (-82.4, 42.0),
            (-82.4, 48.0),
            (-96.5, 48.0),
            (-96.5, 43.5),
            (-94.6, 43.5),
        ],
        center=(41.5, -89.5),
    ),
    "CISO": _build_region(
        name="CAISO (California ISO)",
        code="CISO",
        coords=[
            (-124.5, 32.5),
            (-114.6, 32.5),
            (-114.6, 35.0),
            (-120.0, 39.0),
            (-120.0, 42.0),
            (-124.5, 42.0),
        ],
        center=(37.2, -119.5),
    ),
    "ERCOT": _build_region(
        name="ERCOT (Texas Reliability Entity)",
        code="ERCO",
        coords=[
            (-106.6, 25.8),
            (-94.6, 25.8),
            (-94.6, 33.6),
            (-100.0, 33.6),
            (-100.0, 36.5),
            (-103.0, 36.5),
            (-103.0, 32.0),
            (-106.6, 32.0),
        ],
        center=(31.5, -99.3),
    ),
    "SPP": _build_region(
        name="SPP (Southwest Power Pool)",
        code="SWPP",
        coords=[
            (-100.0, 33.6),
            (-94.6, 33.6),
            (-94.6, 43.5),
            (-96.5, 43.5),
            (-96.5, 49.0),
            (-104.0, 49.0),
            (-104.0, 44.3),
            (-103.0, 44.3),
            (-103.0, 36.5),
            (-100.0, 36.5),
        ],
        center=(38.5, -98.0),
    ),
    "NYISO": _build_region(
        name="NYISO (New York ISO)",
        code="NYIS",
        coords=[
            (-79.76, 42.0),
            (-75.35, 42.0),
            (-74.25, 41.0),
            (-74.25, 40.5),
            (-73.5, 40.5),
            (-73.5, 45.0),
            (-79.76, 45.0),
        ],
        center=(43.0, -75.5),
    ),
    "ISNE": _build_region(
        name="ISO-NE (New England ISO)",
        code="ISNE",
        coords=[
            (-73.5, 41.0),
            (-66.9, 41.0),
            (-66.9, 47.5),
            (-73.5, 47.5),
        ],
        center=(42.3, -71.5),
    ),
    "NW_BPAT": _build_region(
        name="Northwest - Bonneville Power Administration (WA / OR / ID)",
        code="BPAT",
        coords=[
            (-124.8, 42.0),
            (-111.0, 42.0),
            (-111.0, 44.3),
            (-116.0, 44.3),
            (-116.0, 49.0),
            (-124.8, 49.0),
        ],
        center=(45.5, -120.5),
    ),
    "NW_NWMT": _build_region(
        name="Northwest - NorthWestern Energy (Montana)",
        code="NWMT",
        coords=[
            (-116.0, 44.3),
            (-104.0, 44.3),
            (-104.0, 49.0),
            (-116.0, 49.0),
        ],
        center=(47.0, -110.0),
    ),
    "SW_AZPS": _build_region(
        name="Southwest - Arizona Public Service (AZ / NM)",
        code="AZPS",
        coords=[
            (-114.6, 31.3),
            (-106.6, 31.3),
            (-106.6, 32.0),
            (-103.0, 32.0),
            (-103.0, 37.0),
            (-114.6, 37.0),
        ],
        center=(34.2, -111.5),
    ),
    "SE_SOCO": _build_region(
        name="Southeast - Southern Company",
        code="SOCO",
        coords=[
            (-88.5, 31.0),
            (-80.8, 31.0),
            (-80.8, 32.05),
            (-83.35, 34.98),
            (-88.5, 34.98),
        ],
        center=(33.2, -85.0),
    ),
    "CAR_DUK": _build_region(
        name="Carolinas - Duke Energy",
        code="DUK",
        coords=[
            (-80.8, 32.05),
            (-75.4, 32.05),
            (-75.4, 36.55),
            (-81.65, 36.55),
            (-83.35, 34.98),
        ],
        center=(35.2, -80.5),
    ),
    "FLA_FPL": _build_region(
        name="Florida - Florida Power & Light",
        code="FPL",
        coords=[
            (-87.6, 24.5),
            (-79.8, 24.5),
            (-79.8, 31.0),
            (-87.6, 31.0),
        ],
        center=(27.8, -81.5),
    ),
    "TVA": _build_region(
        name="Tennessee Valley Authority (TVA)",
        code="TVA",
        coords=[
            (-90.3, 34.98),
            (-83.35, 34.98),
            (-81.65, 36.55),
            (-84.82, 36.55),
            (-84.82, 36.68),
            (-90.3, 36.68),
        ],
        center=(35.8, -86.3),
    ),
}


def is_unmapped_iso(iso_code: str | None) -> bool:
    """Return True if the balancing authority code represents an unmapped area."""
    return not iso_code or str(iso_code).upper() == UNMAPPED_ISO_CODE


def resolve_site_iso(lon: float, lat: float) -> tuple[str, str]:
    """Resolve a single (lon, lat) point to its non-overlapping balancing authority.

    Returns (UNMAPPED_ISO_CODE, UNMAPPED_ISO_NAME) when the point falls outside all
    mapped balancing authority polygons instead of silently assigning MISO.
    """
    try:
        pt = Point(float(lon), float(lat))
    except (TypeError, ValueError):
        return (UNMAPPED_ISO_CODE, UNMAPPED_ISO_NAME)

    for data in ISO_FOOTPRINTS.values():
        if data["polygon"].covers(pt):
            return (data["code"], data["name"])

    return (UNMAPPED_ISO_CODE, UNMAPPED_ISO_NAME)


def get_iso_for_point(lon: float, lat: float) -> list[tuple[str, str]]:
    """Return a single-element list containing the governing balancing authority for (lon, lat)."""
    return [resolve_site_iso(lon, lat)]


def fetch_eia_region_load(
    respondent: str,
    api_key: str | None,
    session: requests.Session | None = None,
    timeout: int = 10,
) -> tuple[float, bool, str]:
    """Fetch live EIA-930 demand-to-forecast load percentage for a balancing authority.

    Returns (load_pct, is_live, source_label). Always falls back cleanly to
    BASELINE_REGION_LOAD_PCT with an explicit label when offline, unconfigured, or unmapped.
    """
    if is_unmapped_iso(respondent):
        return (
            BASELINE_REGION_LOAD_PCT,
            False,
            f"Baseline Load ({UNMAPPED_ISO_NAME})",
        )

    clean_key = str(api_key).strip() if api_key else ""
    if not clean_key:
        return (
            BASELINE_REGION_LOAD_PCT,
            False,
            f"Baseline Fallback ({respondent}, EIA-930 key unavailable)",
        )

    url = (
        "https://api.eia.gov/v2/electricity/rto/region-data/data/"
        f"?api_key={clean_key}&facets[respondent][][]={respondent}&frequency=hourly"
        "&data[0]=value&sort[0][column]=period&sort[0][direction]=desc&length=4"
    )
    http = session or requests
    try:
        response = http.get(url, timeout=timeout)
        if getattr(response, "status_code", 200) != 200:
            return (
                BASELINE_REGION_LOAD_PCT,
                False,
                f"Baseline Fallback ({respondent}, EIA-930 unavailable)",
            )
        data = response.json()
        records = data.get("response", {}).get("data", [])
        if not records:
            return (
                BASELINE_REGION_LOAD_PCT,
                False,
                f"Baseline Fallback ({respondent}, no EIA-930 data)",
            )

        actual_demand = next(
            (
                float(r["value"])
                for r in records
                if r.get("type") == "D" and r.get("value") is not None
            ),
            None,
        )
        forecast_demand = next(
            (
                float(r["value"])
                for r in records
                if r.get("type") == "DF" and r.get("value") is not None
            ),
            None,
        )
        if actual_demand is not None and forecast_demand and forecast_demand > 0:
            load_pct = round((actual_demand / forecast_demand) * 100.0, 1)
            return (load_pct, True, f"Live EIA-930 ({respondent})")
    except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError) as exc:
        logger.debug("EIA-930 telemetry lookup failed for %s: %s", respondent, exc)
    except (requests.RequestException, ValueError, TypeError, KeyError):
        return (
            BASELINE_REGION_LOAD_PCT,
            False,
            f"Baseline Fallback ({respondent}, EIA-930 offline)",
        )
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        import logging

        logging.getLogger(__name__).debug("EIA-930 fetch failed for %s: %s", respondent, exc)

    return (
        BASELINE_REGION_LOAD_PCT,
        False,
        f"Baseline Fallback ({respondent}, EIA-930 offline)",
    )


def fetch_loads_for_iso_codes(
    iso_codes: Iterable[str],
    fetch_fn: Callable[[str], tuple[float, bool, str]],
) -> dict[str, tuple[float, bool, str]]:
    """Deduplicate unique ISO codes and fetch telemetry at most once per mapped balancing authority."""
    results: dict[str, tuple[float, bool, str]] = {}
    for code in dict.fromkeys(iso_codes):
        if is_unmapped_iso(code):
            results[UNMAPPED_ISO_CODE] = (
                BASELINE_REGION_LOAD_PCT,
                False,
                f"Baseline Load ({UNMAPPED_ISO_NAME})",
            )
        else:
            results[code] = fetch_fn(code)
    return results
