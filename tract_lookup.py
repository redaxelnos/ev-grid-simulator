"""Thin compatibility shim delegating ``tract_lookup`` to ``ev_grid_shared.tract_lookup``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

from ev_grid_shared import tract_lookup as _impl

DEFAULT_LOOKUP_PATH = Path(__file__).resolve().parent / "data" / "tract_eligibility.csv.gz"


def load_eligibility_table(path: Optional[Union[str, Path]] = None) -> dict[str, dict[str, Any]]:
    return _impl.load_eligibility_table(DEFAULT_LOOKUP_PATH if path is None else path)


def lookup_tract_eligibility(lat: float, lon: float, **kwargs: Any) -> _impl.TractLookupResult:
    if (
        kwargs.get("eligibility_table") is None
        and kwargs.get("table_path") is None
        and kwargs.get("path") is None
    ):
        kwargs["path"] = DEFAULT_LOOKUP_PATH
    return _impl.lookup_tract_eligibility(lat, lon, **kwargs)


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
