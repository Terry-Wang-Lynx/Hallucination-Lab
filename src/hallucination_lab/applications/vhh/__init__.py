"""VHH CDR Redesign application (lazy exports; never eagerly imports JAX/NumPy/AF3)."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AVAILABLE_PRESETS",
    "DEFAULT_PRESET_ID",
    "VHH_LOSS_ID",
    "VHH_LOSS_LOCATOR",
    "VHH_LOSS_VERSION",
    "VhhDesignLoss",
    "batch",
    "build_vhh_batch_config",
    "build_vhh_config",
    "build_vhh_loss",
    "check",
    "checkpoint",
    "default_extensions",
    "default_named_extensions",
    "export",
    "get_preset_digest",
    "load_preset_data",
    "main",
    "normalize_vhh_loss_params",
    "resume",
    "run",
    "score",
    "status",
    "stop",
]

_LAZY: dict[str, tuple[str, str]] = {
    "AVAILABLE_PRESETS": ("hallucination_lab.applications.vhh.defaults", "AVAILABLE_PRESETS"),
    "DEFAULT_PRESET_ID": ("hallucination_lab.applications.vhh.defaults", "DEFAULT_PRESET_ID"),
    "VHH_LOSS_ID": ("hallucination_lab.applications.vhh.defaults", "VHH_LOSS_ID"),
    "VHH_LOSS_LOCATOR": ("hallucination_lab.applications.vhh.defaults", "VHH_LOSS_LOCATOR"),
    "VHH_LOSS_VERSION": ("hallucination_lab.applications.vhh.defaults", "VHH_LOSS_VERSION"),
    "build_vhh_config": ("hallucination_lab.applications.vhh.defaults", "build_vhh_config"),
    "get_preset_digest": ("hallucination_lab.applications.vhh.defaults", "get_preset_digest"),
    "load_preset_data": ("hallucination_lab.applications.vhh.defaults", "load_preset_data"),
    "VhhDesignLoss": ("hallucination_lab.applications.vhh.loss", "VhhDesignLoss"),
    "build_vhh_loss": ("hallucination_lab.applications.vhh.loss", "build_vhh_loss"),
    "normalize_vhh_loss_params": ("hallucination_lab.applications.vhh.loss", "normalize_vhh_loss_params"),
    "batch": ("hallucination_lab.applications.vhh.api", "batch"),
    "build_vhh_batch_config": ("hallucination_lab.applications.vhh.api", "build_vhh_batch_config"),
    "check": ("hallucination_lab.applications.vhh.api", "check"),
    "checkpoint": ("hallucination_lab.applications.vhh.api", "checkpoint"),
    "default_extensions": ("hallucination_lab.applications.vhh.api", "default_extensions"),
    "default_named_extensions": ("hallucination_lab.applications.vhh.api", "default_named_extensions"),
    "export": ("hallucination_lab.applications.vhh.api", "export"),
    "resume": ("hallucination_lab.applications.vhh.api", "resume"),
    "run": ("hallucination_lab.applications.vhh.api", "run"),
    "score": ("hallucination_lab.applications.vhh.api", "score"),
    "status": ("hallucination_lab.applications.vhh.api", "status"),
    "stop": ("hallucination_lab.applications.vhh.api", "stop"),
    "main": ("hallucination_lab.applications.vhh.cli", "main"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = val
    return val
