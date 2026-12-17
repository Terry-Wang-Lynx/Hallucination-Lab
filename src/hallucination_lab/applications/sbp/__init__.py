"""SBP Hallucination application built on the public Hallucination Lab engine.

Uses lazy exports so importing ``hallucination_lab.applications.sbp`` never
imports NumPy, JAX, or AlphaFold 3.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AVAILABLE_PRESETS",
    "DEFAULT_PRESET_ID",
    "SBP_LOSS_ID",
    "SBP_LOSS_LOCATOR",
    "SBP_LOSS_VERSION",
    "SbpDesignLoss",
    "batch",
    "build_sbp_3stage_schedule",
    "build_sbp_batch_config",
    "build_sbp_config",
    "build_sbp_loss",
    "build_wt_noisy_init_vars",
    "check",
    "checkpoint",
    "default_extensions",
    "default_named_extensions",
    "export",
    "get_preset_digest",
    "load_preset_data",
    "main",
    "normalize_sbp_loss_params",
    "resume",
    "run",
    "score",
    "status",
    "stop",
]

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "AVAILABLE_PRESETS": ("hallucination_lab.applications.sbp.defaults", "AVAILABLE_PRESETS"),
    "DEFAULT_PRESET_ID": ("hallucination_lab.applications.sbp.defaults", "DEFAULT_PRESET_ID"),
    "SBP_LOSS_ID": ("hallucination_lab.applications.sbp.defaults", "SBP_LOSS_ID"),
    "SBP_LOSS_LOCATOR": ("hallucination_lab.applications.sbp.defaults", "SBP_LOSS_LOCATOR"),
    "SBP_LOSS_VERSION": ("hallucination_lab.applications.sbp.defaults", "SBP_LOSS_VERSION"),
    "build_sbp_3stage_schedule": ("hallucination_lab.applications.sbp.defaults", "build_sbp_3stage_schedule"),
    "build_sbp_batch_config": ("hallucination_lab.applications.sbp.defaults", "build_sbp_batch_config"),
    "build_sbp_config": ("hallucination_lab.applications.sbp.defaults", "build_sbp_config"),
    "build_wt_noisy_init_vars": ("hallucination_lab.applications.sbp.defaults", "build_wt_noisy_init_vars"),
    "get_preset_digest": ("hallucination_lab.applications.sbp.defaults", "get_preset_digest"),
    "load_preset_data": ("hallucination_lab.applications.sbp.defaults", "load_preset_data"),
    "SbpDesignLoss": ("hallucination_lab.applications.sbp.loss", "SbpDesignLoss"),
    "build_sbp_loss": ("hallucination_lab.applications.sbp.loss", "build_sbp_loss"),
    "normalize_sbp_loss_params": ("hallucination_lab.applications.sbp.loss", "normalize_sbp_loss_params"),
    "batch": ("hallucination_lab.applications.sbp.api", "batch"),
    "check": ("hallucination_lab.applications.sbp.api", "check"),
    "checkpoint": ("hallucination_lab.applications.sbp.api", "checkpoint"),
    "default_extensions": ("hallucination_lab.applications.sbp.api", "default_extensions"),
    "default_named_extensions": ("hallucination_lab.applications.sbp.api", "default_named_extensions"),
    "export": ("hallucination_lab.applications.sbp.api", "export"),
    "resume": ("hallucination_lab.applications.sbp.api", "resume"),
    "run": ("hallucination_lab.applications.sbp.api", "run"),
    "score": ("hallucination_lab.applications.sbp.api", "score"),
    "status": ("hallucination_lab.applications.sbp.api", "status"),
    "stop": ("hallucination_lab.applications.sbp.api", "stop"),
    "main": ("hallucination_lab.applications.sbp.cli", "main"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val
