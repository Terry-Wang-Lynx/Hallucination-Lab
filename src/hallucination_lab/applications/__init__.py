"""Domain-specific applications built on top of the Hallucination Lab engine.

Application packages depend on the public engine interfaces; core engine modules
never import from ``hallucination_lab.applications``.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["sbp"]


def __getattr__(name: str) -> Any:
    if name == "sbp":
        mod = importlib.import_module("hallucination_lab.applications.sbp")
        globals()["sbp"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
