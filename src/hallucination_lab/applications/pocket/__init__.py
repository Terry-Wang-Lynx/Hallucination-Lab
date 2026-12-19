"""Pocket Design application (lazy exports; never eagerly imports JAX/NumPy/AF3)."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AVAILABLE_PRESETS",
    "DEFAULT_PRESET_ID",
    "POCKET_LOSS_ID",
    "POCKET_LOSS_LOCATOR",
    "POCKET_LOSS_VERSION",
    "PocketDesignLoss",
    "batch",
    "build_pocket_batch_config",
    "build_pocket_config",
    "build_pocket_loss",
    "check",
    "checkpoint",
    "default_extensions",
    "default_named_extensions",
    "export",
    "extract_reference_scaffold_pairs",
    "get_preset_digest",
    "load_preset_data",
    "main",
    "normalize_pocket_loss_params",
    "resume",
    "run",
    "score",
    "status",
    "stop",
]

_LAZY: dict[str, tuple[str, str]] = {
    "AVAILABLE_PRESETS": ("hallucination_lab.applications.pocket.defaults", "AVAILABLE_PRESETS"),
    "DEFAULT_PRESET_ID": ("hallucination_lab.applications.pocket.defaults", "DEFAULT_PRESET_ID"),
    "POCKET_LOSS_ID": ("hallucination_lab.applications.pocket.defaults", "POCKET_LOSS_ID"),
    "POCKET_LOSS_LOCATOR": ("hallucination_lab.applications.pocket.defaults", "POCKET_LOSS_LOCATOR"),
    "POCKET_LOSS_VERSION": ("hallucination_lab.applications.pocket.defaults", "POCKET_LOSS_VERSION"),
    "build_pocket_config": ("hallucination_lab.applications.pocket.defaults", "build_pocket_config"),
    "get_preset_digest": ("hallucination_lab.applications.pocket.defaults", "get_preset_digest"),
    "load_preset_data": ("hallucination_lab.applications.pocket.defaults", "load_preset_data"),
    "PocketDesignLoss": ("hallucination_lab.applications.pocket.loss", "PocketDesignLoss"),
    "build_pocket_loss": ("hallucination_lab.applications.pocket.loss", "build_pocket_loss"),
    "normalize_pocket_loss_params": ("hallucination_lab.applications.pocket.loss", "normalize_pocket_loss_params"),
    "extract_reference_scaffold_pairs": ("hallucination_lab.applications.pocket.structure", "extract_reference_scaffold_pairs"),
    "batch": ("hallucination_lab.applications.pocket.api", "batch"),
    "build_pocket_batch_config": ("hallucination_lab.applications.pocket.api", "build_pocket_batch_config"),
    "check": ("hallucination_lab.applications.pocket.api", "check"),
    "checkpoint": ("hallucination_lab.applications.pocket.api", "checkpoint"),
    "default_extensions": ("hallucination_lab.applications.pocket.api", "default_extensions"),
    "default_named_extensions": ("hallucination_lab.applications.pocket.api", "default_named_extensions"),
    "export": ("hallucination_lab.applications.pocket.api", "export"),
    "resume": ("hallucination_lab.applications.pocket.api", "resume"),
    "run": ("hallucination_lab.applications.pocket.api", "run"),
    "score": ("hallucination_lab.applications.pocket.api", "score"),
    "status": ("hallucination_lab.applications.pocket.api", "status"),
    "stop": ("hallucination_lab.applications.pocket.api", "stop"),
    "main": ("hallucination_lab.applications.pocket.cli", "main"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = val
    return val
