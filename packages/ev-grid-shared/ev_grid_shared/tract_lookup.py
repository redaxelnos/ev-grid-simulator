"""Live Census tract GEOID lookup and federal CEJST / IRS Section 30C eligibility verification."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd
import requests

CENSUS_GEOCODER_URL = "https://geocoding.geo.census.gov/geocoder/geographies/coordinates"
TIGERWEB_TRACT_QUERY_URL = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts_Blocks/MapServer/0/query"
)
DEFAULT_DATASET_VINTAGE = "CEJST v1.0 (2022) / IRS 30C Notice 2024-20 (2020 Tracts)"
DEFAULT_LOOKUP_PATH = Path(__file__).resolve().parent / "data" / "tract_eligibility.csv.gz"


class TractLookupError(RuntimeError):
    """Raised when live Census tract resolution or local lookup table loading fails."""


@dataclass(frozen=True)
class TractLookupResult:
    """Result of an on-demand coordinate-to-tract federal eligibility lookup."""

    verified: bool
    unverified_mode: bool
    geoid: Optional[str]
    tract_name: Optional[str]
    is_j40_dac: Optional[bool]
    is_30c_eligible: Optional[bool]
    dataset_vintage: str
    source: str
    error: Optional[str] = None


def is_lookup_disabled_by_env() -> bool:
    """Return True if live tract lookups are explicitly disabled via environment variable."""
    return os.environ.get("TRACT_LOOKUP_DISABLED", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _normalize_geoid(raw_geoid: Any) -> str:
    geoid = str(raw_geoid or "").strip().zfill(11)
    if len(geoid) != 11 or not geoid.isdigit():
        raise TractLookupError(f"Invalid 11-digit Census tract GEOID: {raw_geoid!r}")
    return geoid


def load_eligibility_table(
    path: Optional[Union[str, Path]] = None,
) -> dict[str, dict[str, Any]]:
    """Load the bundled compact CEJST Justice40 and IRS Section 30C tract table."""
    table_path = Path(path) if path is not None else DEFAULT_LOOKUP_PATH
    if not table_path.exists():
        raise TractLookupError(f"Bundled tract eligibility table not found at {table_path}")

    try:
        df = pd.read_csv(table_path, dtype={"geoid": str})
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as exc:
        raise TractLookupError(f"Failed to read tract eligibility table: {exc}") from exc

    required = {"geoid", "is_j40_dac", "is_30c_eligible", "dataset_vintage"}
    missing = required - set(df.columns)
    if missing:
        raise TractLookupError(f"Tract eligibility table missing columns: {sorted(missing)}")

    table: dict[str, dict[str, Any]] = {}
    for row in df.itertuples(index=False):
        geoid = str(row.geoid).strip().zfill(11)
        if len(geoid) == 11 and geoid.isdigit():
            table[geoid] = {
                "is_j40_dac": bool(row.is_j40_dac),
                "is_30c_eligible": bool(row.is_30c_eligible),
                "dataset_vintage": str(row.dataset_vintage or DEFAULT_DATASET_VINTAGE),
            }
    return table


def _get_session(session: Optional[requests.Session]) -> tuple[requests.Session, bool]:
    if session is not None:
        return session, False
    created = requests.Session()
    created.trust_env = False
    return created, True


def fetch_tract_geoid_census(
    lat: float,
    lon: float,
    timeout: float = 4.0,
    session: Optional[requests.Session] = None,
) -> tuple[str, str]:
    """Resolve (lat, lon) to an 11-digit Census tract GEOID using the U.S. Census Geocoder."""
    http, should_close = _get_session(session)
    try:
        response = http.get(
            CENSUS_GEOCODER_URL,
            params={
                "x": f"{lon:.6f}",
                "y": f"{lat:.6f}",
                "benchmark": "Public_AR_Current",
                "vintage": "Current_Current",
                "layers": "Census Tracts",
                "format": "json",
            },
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.exceptions.RequestException, ValueError) as exc:
        raise TractLookupError(f"Census Geocoder request failed: {exc}") from exc
    finally:
        if should_close:
            http.close()

    geographies = payload.get("result", {}).get("geographies", {})
    tracts = geographies.get("Census Tracts") or []
    if not tracts:
        raise TractLookupError("Census Geocoder returned no Census Tract for coordinates.")

    tract = tracts[0]
    geoid = _normalize_geoid(tract.get("GEOID"))
    tract_name = str(tract.get("NAME") or f"Census Tract {geoid[5:]}")
    return geoid, tract_name


def fetch_tract_geoid_tigerweb(
    lat: float,
    lon: float,
    timeout: float = 4.0,
    session: Optional[requests.Session] = None,
) -> tuple[str, str]:
    """Resolve (lat, lon) to an 11-digit Census tract GEOID via federal TIGERweb ArcGIS REST."""
    http, should_close = _get_session(session)
    try:
        response = http.get(
            TIGERWEB_TRACT_QUERY_URL,
            params={
                "geometry": f"{lon:.6f},{lat:.6f}",
                "geometryType": "esriGeometryPoint",
                "inSR": "4326",
                "spatialRel": "esriSpatialRelIntersects",
                "outFields": "GEOID,NAME",
                "returnGeometry": "false",
                "f": "json",
            },
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.exceptions.RequestException, ValueError) as exc:
        raise TractLookupError(f"TIGERweb ArcGIS REST request failed: {exc}") from exc
    finally:
        if should_close:
            http.close()

    features = payload.get("features") or []
    if not features:
        raise TractLookupError("TIGERweb ArcGIS REST returned no Census Tract for coordinates.")

    attrs = features[0].get("attributes") or {}
    geoid = _normalize_geoid(attrs.get("GEOID"))
    tract_name = str(attrs.get("NAME") or f"Census Tract {geoid[5:]}")
    return geoid, tract_name


def fetch_tract_geoid(
    lat: float,
    lon: float,
    timeout: float = 4.0,
    session: Optional[requests.Session] = None,
) -> tuple[str, str, str]:
    """Resolve coordinates via Census Geocoder, falling back to federal TIGERweb ArcGIS REST."""
    if not (
        isinstance(lat, (int, float))
        and isinstance(lon, (int, float))
        and math.isfinite(lat)
        and math.isfinite(lon)
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    ):
        raise TractLookupError(f"Invalid coordinates: lat={lat!r}, lon={lon!r}")

    errors: list[str] = []
    try:
        geoid, tract_name = fetch_tract_geoid_census(lat, lon, timeout=timeout, session=session)
        return geoid, tract_name, "U.S. Census Geocoder"
    except TractLookupError as exc:
        errors.append(str(exc))

    try:
        geoid, tract_name = fetch_tract_geoid_tigerweb(lat, lon, timeout=timeout, session=session)
        return geoid, tract_name, "Federal TIGERweb ArcGIS REST"
    except TractLookupError as exc:
        errors.append(str(exc))

    raise TractLookupError("; ".join(errors))


def resolve_tract_from_geoid(
    geoid: str,
    tract_name: Optional[str],
    source: str,
    eligibility_table: dict[str, dict[str, Any]],
) -> TractLookupResult:
    """Look up a verified 11-digit Census tract GEOID against the bundled federal table."""
    normalized = _normalize_geoid(geoid)
    record = eligibility_table.get(normalized)
    if record is not None:
        return TractLookupResult(
            verified=True,
            unverified_mode=False,
            geoid=normalized,
            tract_name=tract_name,
            is_j40_dac=bool(record["is_j40_dac"]),
            is_30c_eligible=bool(record["is_30c_eligible"]),
            dataset_vintage=str(record.get("dataset_vintage", DEFAULT_DATASET_VINTAGE)),
            source=source,
            error=None,
        )

    return TractLookupResult(
        verified=True,
        unverified_mode=False,
        geoid=normalized,
        tract_name=tract_name,
        is_j40_dac=False,
        is_30c_eligible=False,
        dataset_vintage=DEFAULT_DATASET_VINTAGE,
        source=source,
        error=None,
    )


def make_unverified_result(reason: str, source: str = "Unverified Mode") -> TractLookupResult:
    """Create an explicit Unverified Mode result when tract lookup is unavailable or disabled."""
    return TractLookupResult(
        verified=False,
        unverified_mode=True,
        geoid=None,
        tract_name=None,
        is_j40_dac=None,
        is_30c_eligible=None,
        dataset_vintage=DEFAULT_DATASET_VINTAGE,
        source=source,
        error=reason,
    )


def lookup_tract_eligibility(
    lat: float,
    lon: float,
    enabled: bool = True,
    timeout: float = 4.0,
    eligibility_table: Optional[dict[str, dict[str, Any]]] = None,
    table_path: Optional[Union[str, Path]] = None,
    session: Optional[requests.Session] = None,
    path: Optional[Union[str, Path]] = None,
) -> TractLookupResult:
    """Perform an on-demand coordinate-to-tract lookup with an explicit Unverified Mode gate."""
    if not enabled or is_lookup_disabled_by_env():
        return make_unverified_result("Live Census/ArcGIS tract lookup is disabled.")

    effective_path = path if path is not None else table_path
    try:
        table = (
            eligibility_table
            if eligibility_table is not None
            else load_eligibility_table(effective_path)
        )
        geoid, tract_name, source = fetch_tract_geoid(lat, lon, timeout=timeout, session=session)
        return resolve_tract_from_geoid(geoid, tract_name, source, table)
    except TractLookupError as exc:
        return make_unverified_result(str(exc))


def calculate_section_30c_credit(
    gross_capex: float,
    ports: int,
    pwa_met: bool,
    lookup_result: Optional[TractLookupResult],
) -> tuple[float, str, bool]:
    """Compute statutory IRS Section 30C tax credit, blocking deductions in Unverified Mode.

    Returns (credit_dollars, formatted_display, blocked_by_unverified_mode).
    """
    if lookup_result is None or not lookup_result.verified or lookup_result.unverified_mode:
        return 0.0, "$0 (Unverified)", True

    if lookup_result.is_30c_eligible:
        credit_rate = 0.30 if pwa_met else 0.06
        potential_credit = gross_capex * credit_rate
        max_allowable_credit = ports * 100000.0
        tax_credit = min(potential_credit, max_allowable_credit)
        return tax_credit, f"- ${int(tax_credit):,}", False

    return 0.0, "$0 (Ineligible Tract)", False


def format_j40_status(lookup_result: Optional[TractLookupResult]) -> str:
    """Format verified or unverified Justice40 Disadvantaged Community status."""
    if lookup_result is None or not lookup_result.verified or lookup_result.unverified_mode:
        return "Unverified"
    if lookup_result.is_j40_dac:
        return "Yes (CEJST v1.0 DAC)"
    return "No (Not CEJST v1.0 DAC)"


def format_30c_status(lookup_result: Optional[TractLookupResult]) -> str:
    """Format verified or unverified IRS Section 30C tract eligibility status."""
    if lookup_result is None or not lookup_result.verified or lookup_result.unverified_mode:
        return "Unverified"
    if lookup_result.is_30c_eligible:
        return "Yes (Eligible 30C Tract)"
    return "No (Ineligible Tract)"
