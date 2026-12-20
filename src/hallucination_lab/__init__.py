"""Public names are loaded on first use so inspecting a request never starts JAX."""

from __future__ import annotations

import importlib
from typing import Any


def _resolve_version() -> str:
    """Resolve package version from source-tree pyproject.toml or installed metadata."""
    from importlib import metadata
    from pathlib import Path
    import tomllib

    pkg_dir = Path(__file__).resolve().parent
    pyproject = pkg_dir.parent.parent / "pyproject.toml"
    if pkg_dir.parent.name == "src" and pyproject.is_file():
        try:
            project = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project")
        except (OSError, UnicodeError, tomllib.TOMLDecodeError):
            project = None
        if isinstance(project, dict) and project.get("name") == "hallucination-lab":
            ver = project.get("version")
            if isinstance(ver, str) and ver.strip():
                return ver.strip()
    return metadata.version("hallucination-lab")


__version__: str = _resolve_version()

_EXPORTS: dict[str, tuple[str, str]] = {
    "Task": ("hallucination_lab.api.task", "Task"),
    "load": ("hallucination_lab.api.task", "load"),
    "open_run": ("hallucination_lab.results.run", "open_run"),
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
    "ResidentRuntime": ("hallucination_lab.backends.resident_runtime", "ResidentRuntime"),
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
