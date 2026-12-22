"""One path from either TOML or keyword arguments to an engine configuration."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from difflib import get_close_matches
from importlib import import_module
from inspect import signature
from pathlib import Path
import tomllib

from .. import environment

TASKS = {
    "denovo": "De novo Design",
    "binder": "Protein Binder Design",
    "vhh": "VHH Design",
    "ligand_binder": "Ligand Binder Design",
    "pocket": "Pocket Design",
    "multichain": "Multi-chain Design",
    "sbp": "Multi-state Design",
}
BACKENDS = ("auto", "native", "cuda", "balanced_cuda", "balanced_jax", "fast")


def application(task):
    if not isinstance(task, str) or task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. Choose one of {', '.join(TASKS)}.")
    return import_module(f"hallucination_lab.applications.{task}")


def builtin(section):
    key = section.get("id", "") if isinstance(section, dict) else ""
    if isinstance(key, str):
        for task in TASKS:
            if key.startswith(f"hallucination_lab.applications.{task}.") and application(task).LOSS_ID == key:
                return task


def read_task(path: Path):
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except (UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path}: invalid UTF-8 TOML. {exc}") from exc
    if "task" not in data:
        data["task"] = builtin(data.get("loss")) or "engine"
    if "base_dir" in data:
        raise ValueError("Relative paths use the task file's directory. Remove base_dir.")
    return data


def compact(task, options, base_dir, files):
    from .task_inputs import INPUT_FIELDS, normalize_inputs

    builder = application(task).build_config
    params = signature(builder).parameters.keys()
    fields = params | INPUT_FIELDS[task] | {"input"}
    unknown = sorted(options.keys() - fields)
    if unknown:
        field = unknown[0]
        close = get_close_matches(field, fields, n=1)
        hint = f"Did you mean {close[0]!r}?" if close else f"Remove it or choose a field for {task!r}."
        raise ValueError(f"Unknown field {field!r}. {hint}")
    normalize_inputs(task, options, base_dir, files, params)
    if "state_id" in params:
        options.setdefault("state_id", "main")
    return builder(**options)


def build_task(task, options, *, base_dir, backend, adapter=None, files=None, callbacks=None, probe=None):
    from ..config import resolve_config
    from ..contracts import (
        CUDA_IMPLEMENTATIONS,
        find_fast_cuda_config_incompatibility,
        tier_for_implementation,
    )

    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}. Choose one of {', '.join(BACKENDS)}.")
    config = deepcopy(options)
    if task != "engine":
        application(task)
        if "problem" not in config:
            config = compact(task, config, base_dir, files if files is not None else [])
        if builtin(config.get("loss")) not in (None, task):
            raise ValueError(f"Task {task!r} conflicts with loss.id.")
    model = config.setdefault("model", {})
    precision = config.setdefault("precision", {})
    if not isinstance(precision, dict) or not isinstance(model, dict):
        raise ValueError("model and precision must be TOML tables.")
    if adapter is None and model.get("weights_path") is None and (local := environment.weights_path()):
        model["weights_path"] = str(Path(local).expanduser().resolve())
    explicit = (
        backend != "auto"
        or model.get("implementation") is not None
        or "tier" in precision
        or model.get("cuda_grad_precision") is not None
    )
    if backend != "auto":
        impl = "balanced_cuda" if backend == "cuda" else backend
        if model.get("implementation") not in (None, impl):
            # Resolved files include defaults derived from the previous backend.
            model.pop("compute_backend", None)
            model.pop("cuda_grad_precision", None)
        model["implementation"] = impl
        precision["tier"] = tier_for_implementation(impl)
    elif adapter is not None and not explicit and not model.get("compute_backend"):
        model["implementation"] = getattr(adapter, "implementation", None) or "native"

    from .callbacks import bind_task

    config, bindings = bind_task(config, callbacks or {})

    def resolve():
        return resolve_config(config=config, base_dir=base_dir, operation="run")

    resolved = resolve()
    cfg = resolved.effective
    selected = cfg["model"]
    impl = selected["implementation"]
    if impl in CUDA_IMPLEMENTATIONS:
        reason = find_fast_cuda_config_incompatibility(cfg)
        if (
            not reason
            and adapter is None
            and not (probe or environment.probe)(selected.get("weights_path"), selected.get("model_name")).cuda
        ):
            reason = (
                "Run hl doctor to check GPU support, CUDA components and the single uncompressed weights file"
            )
        if reason:
            if explicit or adapter is not None:
                raise ValueError(f"Cannot use {impl}: {reason}. Choose backend='native' or fix the settings.")
            model["implementation"] = "native"
            resolved = replace(resolve(), fallback_reason=reason)
            impl = "native"
    return resolved, bindings, "cuda" if impl == "balanced_cuda" else impl
