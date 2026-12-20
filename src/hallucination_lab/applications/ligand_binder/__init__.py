"""Ligand Binder Design application (lazy exports; never eagerly imports JAX/NumPy/AF3)."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AVAILABLE_PRESETS",
    "DEFAULT_PRESET_ID",
    "LIGAND_BINDER_DEFAULT_LOSS_REF",
    "LIGAND_BINDER_LOSS_ID",
    "LIGAND_BINDER_LOSS_LOCATOR",
    "LIGAND_BINDER_LOSS_VERSION",
    "LigandBinderDesignLoss",
    "batch",
    "build_ligand_binder_batch_config",
    "build_ligand_binder_config",
    "build_ligand_binder_loss",
    "check",
    "checkpoint",
    "default_extensions",
    "default_named_extensions",
    "export",
    "get_preset_digest",
    "load_preset_data",
    "main",
    "normalize_ligand_binder_loss_params",
    "resume",
    "run",
    "score",
    "status",
    "stop",
    "validate_merged_ligand_binder_config",
]

_LAZY: dict[str, tuple[str, str]] = {
    "AVAILABLE_PRESETS": ("hallucination_lab.applications.ligand_binder.defaults", "AVAILABLE_PRESETS"),
    "DEFAULT_PRESET_ID": ("hallucination_lab.applications.ligand_binder.defaults", "DEFAULT_PRESET_ID"),
    "LIGAND_BINDER_DEFAULT_LOSS_REF": ("hallucination_lab.applications.ligand_binder.defaults", "LIGAND_BINDER_DEFAULT_LOSS_REF"),
    "LIGAND_BINDER_LOSS_ID": ("hallucination_lab.applications.ligand_binder.defaults", "LIGAND_BINDER_LOSS_ID"),
    "LIGAND_BINDER_LOSS_LOCATOR": ("hallucination_lab.applications.ligand_binder.defaults", "LIGAND_BINDER_LOSS_LOCATOR"),
    "LIGAND_BINDER_LOSS_VERSION": ("hallucination_lab.applications.ligand_binder.defaults", "LIGAND_BINDER_LOSS_VERSION"),
    "build_ligand_binder_config": ("hallucination_lab.applications.ligand_binder.defaults", "build_ligand_binder_config"),
    "get_preset_digest": ("hallucination_lab.applications.ligand_binder.defaults", "get_preset_digest"),
    "load_preset_data": ("hallucination_lab.applications.ligand_binder.defaults", "load_preset_data"),
    "LigandBinderDesignLoss": ("hallucination_lab.applications.ligand_binder.loss", "LigandBinderDesignLoss"),
    "build_ligand_binder_loss": ("hallucination_lab.applications.ligand_binder.loss", "build_ligand_binder_loss"),
    "normalize_ligand_binder_loss_params": ("hallucination_lab.applications.ligand_binder.loss", "normalize_ligand_binder_loss_params"),
    "validate_merged_ligand_binder_config": ("hallucination_lab.applications.ligand_binder.loss", "validate_merged_ligand_binder_config"),
    "batch": ("hallucination_lab.applications.ligand_binder.api", "batch"),
    "build_ligand_binder_batch_config": ("hallucination_lab.applications.ligand_binder.api", "build_ligand_binder_batch_config"),
    "check": ("hallucination_lab.applications.ligand_binder.api", "check"),
    "checkpoint": ("hallucination_lab.applications.ligand_binder.api", "checkpoint"),
    "default_extensions": ("hallucination_lab.applications.ligand_binder.api", "default_extensions"),
    "default_named_extensions": ("hallucination_lab.applications.ligand_binder.api", "default_named_extensions"),
    "export": ("hallucination_lab.applications.ligand_binder.api", "export"),
    "resume": ("hallucination_lab.applications.ligand_binder.api", "resume"),
    "run": ("hallucination_lab.applications.ligand_binder.api", "run"),
    "score": ("hallucination_lab.applications.ligand_binder.api", "score"),
    "status": ("hallucination_lab.applications.ligand_binder.api", "status"),
    "stop": ("hallucination_lab.applications.ligand_binder.api", "stop"),
    "main": ("hallucination_lab.applications.ligand_binder.cli", "main"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = val
    return val
