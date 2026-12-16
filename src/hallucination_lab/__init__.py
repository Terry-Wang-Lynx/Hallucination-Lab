"""Public names are loaded on first use so inspecting a request never starts JAX."""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version
from typing import Any

try:
    __version__: str = _distribution_version("hallucination-lab")
except PackageNotFoundError:
    __version__ = "0.2.0.dev0"

del PackageNotFoundError
del _distribution_version

_EXPORTS: dict[str, tuple[str, str]] = {
    # Operations (api)
    "check": ("hallucination_lab.api", "check"),
    "score": ("hallucination_lab.api", "score"),
    "run": ("hallucination_lab.api", "run"),
    "status": ("hallucination_lab.api", "status"),
    "checkpoint": ("hallucination_lab.api", "checkpoint"),
    "resume": ("hallucination_lab.api", "resume"),
    "stop": ("hallucination_lab.api", "stop"),
    "export": ("hallucination_lab.api", "export"),
    "batch": ("hallucination_lab.api", "batch"),
    "execute": ("hallucination_lab.api", "execute"),
    "ResidentRuntime": ("hallucination_lab.core.resident_runtime", "ResidentRuntime"),
    # Records, Enums, Errors, Extension refs (contracts)
    "Request": ("hallucination_lab.contracts", "Request"),
    "Receipt": ("hallucination_lab.contracts", "Receipt"),
    "ResolvedConfig": ("hallucination_lab.contracts", "ResolvedConfig"),
    "RunRecord": ("hallucination_lab.contracts", "RunRecord"),
    "Snapshot": ("hallucination_lab.contracts", "Snapshot"),
    "Result": ("hallucination_lab.contracts", "Result"),
    "Diagnostic": ("hallucination_lab.contracts", "Diagnostic"),
    "ErrorCode": ("hallucination_lab.contracts", "ErrorCode"),
    "ERROR_EXIT_CODES": ("hallucination_lab.contracts", "ERROR_EXIT_CODES"),
    "RunStatus": ("hallucination_lab.contracts", "RunStatus"),
    "RequestStatus": ("hallucination_lab.contracts", "RequestStatus"),
    "HallucinationLabError": ("hallucination_lab.contracts", "HallucinationLabError"),
    "ParameterSpec": ("hallucination_lab.contracts", "ParameterSpec"),
    "ExtensionRef": ("hallucination_lab.contracts", "ExtensionRef"),
    "ExtensionBindings": ("hallucination_lab.contracts", "ExtensionBindings"),
    "ExtensionIdentity": ("hallucination_lab.contracts", "ExtensionIdentity"),
    "ControlRequestRecord": ("hallucination_lab.contracts", "ControlRequestRecord"),
    "receipt_to_dict": ("hallucination_lab.contracts", "receipt_to_dict"),
    "diagnostic_to_dict": ("hallucination_lab.contracts", "diagnostic_to_dict"),
    # Config helpers (config)
    "CONFIG_SCHEMA": ("hallucination_lab.config", "CONFIG_SCHEMA"),
    "load_toml_config": ("hallucination_lab.config", "load_toml_config"),
    "resolve_config": ("hallucination_lab.config", "resolve_config"),
}

__all__ = ["__version__", *tuple(_EXPORTS.keys())]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
