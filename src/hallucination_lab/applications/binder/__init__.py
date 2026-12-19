"""Protein Binder Design application (lazy exports; never eagerly imports JAX/NumPy/AF3)."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AVAILABLE_PRESETS",
    "BINDER_LOSS_ID",
    "BINDER_LOSS_LOCATOR",
    "BINDER_LOSS_VERSION",
    "BinderDesignLoss",
    "DEFAULT_PRESET_ID",
    "batch",
    "build_binder_batch_config",
    "build_binder_config",
    "build_binder_loss",
    "check",
    "checkpoint",
    "default_extensions",
    "default_named_extensions",
    "export",
    "get_preset_digest",
    "load_preset_data",
    "main",
    "normalize_binder_loss_params",
    "resume",
    "run",
    "score",
    "status",
    "stop",
]

_LAZY: dict[str, tuple[str, str]] = {
    "AVAILABLE_PRESETS": ("hallucination_lab.applications.binder.defaults", "AVAILABLE_PRESETS"),
    "DEFAULT_PRESET_ID": ("hallucination_lab.applications.binder.defaults", "DEFAULT_PRESET_ID"),
    "BINDER_LOSS_ID": ("hallucination_lab.applications.binder.defaults", "BINDER_LOSS_ID"),
    "BINDER_LOSS_LOCATOR": ("hallucination_lab.applications.binder.defaults", "BINDER_LOSS_LOCATOR"),
    "BINDER_LOSS_VERSION": ("hallucination_lab.applications.binder.defaults", "BINDER_LOSS_VERSION"),
    "build_binder_config": ("hallucination_lab.applications.binder.defaults", "build_binder_config"),
    "get_preset_digest": ("hallucination_lab.applications.binder.defaults", "get_preset_digest"),
    "load_preset_data": ("hallucination_lab.applications.binder.defaults", "load_preset_data"),
    "BinderDesignLoss": ("hallucination_lab.applications.binder.loss", "BinderDesignLoss"),
    "build_binder_loss": ("hallucination_lab.applications.binder.loss", "build_binder_loss"),
    "normalize_binder_loss_params": ("hallucination_lab.applications.binder.loss", "normalize_binder_loss_params"),
    "batch": ("hallucination_lab.applications.binder.api", "batch"),
    "build_binder_batch_config": ("hallucination_lab.applications.binder.api", "build_binder_batch_config"),
    "check": ("hallucination_lab.applications.binder.api", "check"),
    "checkpoint": ("hallucination_lab.applications.binder.api", "checkpoint"),
    "default_extensions": ("hallucination_lab.applications.binder.api", "default_extensions"),
    "default_named_extensions": ("hallucination_lab.applications.binder.api", "default_named_extensions"),
    "export": ("hallucination_lab.applications.binder.api", "export"),
    "resume": ("hallucination_lab.applications.binder.api", "resume"),
    "run": ("hallucination_lab.applications.binder.api", "run"),
    "score": ("hallucination_lab.applications.binder.api", "score"),
    "status": ("hallucination_lab.applications.binder.api", "status"),
    "stop": ("hallucination_lab.applications.binder.api", "stop"),
    "main": ("hallucination_lab.applications.binder.cli", "main"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = val
    return val
