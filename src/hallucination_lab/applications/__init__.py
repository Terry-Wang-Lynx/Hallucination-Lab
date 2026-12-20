"""Domain-specific applications built on top of the Hallucination Lab engine.

Application packages depend on the public engine interfaces; core engine modules
never import from ``hallucination_lab.applications``.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["binder", "denovo", "ligand_binder", "multichain", "pocket", "sbp", "vhh"]

_APPS = frozenset(__all__)


def __getattr__(name: str) -> Any:
    if name in _APPS:
        mod = importlib.import_module(f"hallucination_lab.applications.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
