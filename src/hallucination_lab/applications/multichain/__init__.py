"""Multi-chain Design application (lazy exports; never eagerly imports JAX/NumPy/AF3)."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AVAILABLE_PRESETS",
    "DEFAULT_PRESET_ID",
    "MULTICHAIN_LOSS_ID",
    "MULTICHAIN_LOSS_LOCATOR",
    "MULTICHAIN_LOSS_VERSION",
    "MultichainDesignLoss",
    "SUPPORTED_SYMMETRY_TYPES",
    "batch",
    "build_multichain_batch_config",
    "build_multichain_config",
    "build_multichain_loss",
    "build_symmetry_block_classes",
    "check",
    "checkpoint",
    "compute_cyclic_distogram_symmetry_loss",
    "default_extensions",
    "default_named_extensions",
    "export",
    "get_preset_digest",
    "load_preset_data",
    "main",
    "normalize_multichain_loss_params",
    "normalize_symmetry_spec",
    "resume",
    "run",
    "score",
    "status",
    "stop",
    "validate_interaction_graph",
    "validate_merged_multichain_config",
]

_LAZY: dict[str, tuple[str, str]] = {
    "AVAILABLE_PRESETS": ("hallucination_lab.applications.multichain.defaults", "AVAILABLE_PRESETS"),
    "DEFAULT_PRESET_ID": ("hallucination_lab.applications.multichain.defaults", "DEFAULT_PRESET_ID"),
    "MULTICHAIN_LOSS_ID": ("hallucination_lab.applications.multichain.defaults", "MULTICHAIN_LOSS_ID"),
    "MULTICHAIN_LOSS_LOCATOR": ("hallucination_lab.applications.multichain.defaults", "MULTICHAIN_LOSS_LOCATOR"),
    "MULTICHAIN_LOSS_VERSION": ("hallucination_lab.applications.multichain.defaults", "MULTICHAIN_LOSS_VERSION"),
    "build_multichain_config": ("hallucination_lab.applications.multichain.defaults", "build_multichain_config"),
    "get_preset_digest": ("hallucination_lab.applications.multichain.defaults", "get_preset_digest"),
    "load_preset_data": ("hallucination_lab.applications.multichain.defaults", "load_preset_data"),
    "MultichainDesignLoss": ("hallucination_lab.applications.multichain.loss", "MultichainDesignLoss"),
    "build_multichain_loss": ("hallucination_lab.applications.multichain.loss", "build_multichain_loss"),
    "normalize_multichain_loss_params": ("hallucination_lab.applications.multichain.loss", "normalize_multichain_loss_params"),
    "validate_interaction_graph": ("hallucination_lab.applications.multichain.loss", "validate_interaction_graph"),
    "validate_merged_multichain_config": ("hallucination_lab.applications.multichain.loss", "validate_merged_multichain_config"),
    "SUPPORTED_SYMMETRY_TYPES": ("hallucination_lab.applications.multichain.symmetry", "SUPPORTED_SYMMETRY_TYPES"),
    "build_symmetry_block_classes": ("hallucination_lab.applications.multichain.symmetry", "build_symmetry_block_classes"),
    "compute_cyclic_distogram_symmetry_loss": ("hallucination_lab.applications.multichain.symmetry", "compute_cyclic_distogram_symmetry_loss"),
    "normalize_symmetry_spec": ("hallucination_lab.applications.multichain.symmetry", "normalize_symmetry_spec"),
    "batch": ("hallucination_lab.applications.multichain.api", "batch"),
    "build_multichain_batch_config": ("hallucination_lab.applications.multichain.api", "build_multichain_batch_config"),
    "check": ("hallucination_lab.applications.multichain.api", "check"),
    "checkpoint": ("hallucination_lab.applications.multichain.api", "checkpoint"),
    "default_extensions": ("hallucination_lab.applications.multichain.api", "default_extensions"),
    "default_named_extensions": ("hallucination_lab.applications.multichain.api", "default_named_extensions"),
    "export": ("hallucination_lab.applications.multichain.api", "export"),
    "resume": ("hallucination_lab.applications.multichain.api", "resume"),
    "run": ("hallucination_lab.applications.multichain.api", "run"),
    "score": ("hallucination_lab.applications.multichain.api", "score"),
    "status": ("hallucination_lab.applications.multichain.api", "status"),
    "stop": ("hallucination_lab.applications.multichain.api", "stop"),
    "main": ("hallucination_lab.applications.multichain.cli", "main"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = val
    return val
