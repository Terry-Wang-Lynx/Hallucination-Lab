"""De novo Design application (lazy exports; never eagerly imports JAX/NumPy/AF3)."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AVAILABLE_PRESETS",
    "DEFAULT_PRESET_ID",
    "DENOVO_DEFAULT_LOSS_REF",
    "DENOVO_LOSS_ID",
    "DENOVO_LOSS_LOCATOR",
    "DENOVO_LOSS_VERSION",
    "DenovoDesignLoss",
    "batch",
    "build_denovo_batch_config",
    "build_denovo_config",
    "build_denovo_loss",
    "check",
    "checkpoint",
    "default_extensions",
    "default_named_extensions",
    "export",
    "get_preset_digest",
    "load_preset_data",
    "main",
    "normalize_denovo_loss_params",
    "resume",
    "run",
    "score",
    "status",
    "stop",
    "validate_merged_denovo_config",
]

_LAZY: dict[str, tuple[str, str]] = {
    "AVAILABLE_PRESETS": ("hallucination_lab.applications.denovo.defaults", "AVAILABLE_PRESETS"),
    "DEFAULT_PRESET_ID": ("hallucination_lab.applications.denovo.defaults", "DEFAULT_PRESET_ID"),
    "DENOVO_DEFAULT_LOSS_REF": ("hallucination_lab.applications.denovo.defaults", "DENOVO_DEFAULT_LOSS_REF"),
    "DENOVO_LOSS_ID": ("hallucination_lab.applications.denovo.defaults", "DENOVO_LOSS_ID"),
    "DENOVO_LOSS_LOCATOR": ("hallucination_lab.applications.denovo.defaults", "DENOVO_LOSS_LOCATOR"),
    "DENOVO_LOSS_VERSION": ("hallucination_lab.applications.denovo.defaults", "DENOVO_LOSS_VERSION"),
    "build_denovo_config": ("hallucination_lab.applications.denovo.defaults", "build_denovo_config"),
    "get_preset_digest": ("hallucination_lab.applications.denovo.defaults", "get_preset_digest"),
    "load_preset_data": ("hallucination_lab.applications.denovo.defaults", "load_preset_data"),
    "DenovoDesignLoss": ("hallucination_lab.applications.denovo.loss", "DenovoDesignLoss"),
    "build_denovo_loss": ("hallucination_lab.applications.denovo.loss", "build_denovo_loss"),
    "normalize_denovo_loss_params": ("hallucination_lab.applications.denovo.loss", "normalize_denovo_loss_params"),
    "validate_merged_denovo_config": ("hallucination_lab.applications.denovo.loss", "validate_merged_denovo_config"),
    "batch": ("hallucination_lab.applications.denovo.api", "batch"),
    "build_denovo_batch_config": ("hallucination_lab.applications.denovo.api", "build_denovo_batch_config"),
    "check": ("hallucination_lab.applications.denovo.api", "check"),
    "checkpoint": ("hallucination_lab.applications.denovo.api", "checkpoint"),
    "default_extensions": ("hallucination_lab.applications.denovo.api", "default_extensions"),
    "default_named_extensions": ("hallucination_lab.applications.denovo.api", "default_named_extensions"),
    "export": ("hallucination_lab.applications.denovo.api", "export"),
    "resume": ("hallucination_lab.applications.denovo.api", "resume"),
    "run": ("hallucination_lab.applications.denovo.api", "run"),
    "score": ("hallucination_lab.applications.denovo.api", "score"),
    "status": ("hallucination_lab.applications.denovo.api", "status"),
    "stop": ("hallucination_lab.applications.denovo.api", "stop"),
    "main": ("hallucination_lab.applications.denovo.cli", "main"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = val
    return val
