"""Thin compatibility shim delegating ``grid_domain.legends`` to ``ev_grid_shared.legends``."""

from __future__ import annotations

from typing import Any

from ev_grid_shared import legends as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
