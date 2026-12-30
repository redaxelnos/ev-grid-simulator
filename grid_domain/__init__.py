"""Thin compatibility shim delegating ``grid_domain`` exports to ``ev_grid_shared``."""

from __future__ import annotations

from typing import Any

from ev_grid_shared import capex, copy, iso, legends, metrics

_SUBMODULES = (capex, copy, iso, legends, metrics)


def __getattr__(name: str) -> Any:
    for module in _SUBMODULES:
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module 'grid_domain' has no attribute {name!r}")


def __dir__() -> list[str]:
    names = set(globals())
    for module in _SUBMODULES:
        names.update(dir(module))
    return sorted(names)
