"""Translate compact tasks or full version 1 files to the existing engine schema."""

from __future__ import annotations

from copy import deepcopy
from difflib import get_close_matches
from importlib import import_module
from inspect import signature
from pathlib import Path
import tomllib

from hallucination_lab import environment
from hallucination_lab.config import resolve_config
from hallucination_lab.contracts import (
    AF3AdapterProtocol,
    CUDA_IMPLEMENTATIONS,
    ExtensionBindings,
    find_fast_cuda_config_incompatibility,
    tier_for_implementation,
)

TASKS = {
    "denovo": "De novo Design",
    "binder": "Protein Binder Design",
    "vhh": "VHH Design",
    "ligand_binder": "Ligand Binder Design",
    "pocket": "Pocket Design",
    "multichain": "Multi-chain Design",
    "sbp": "Multi-state Design (SBP)",
}
BACKENDS = ("auto", "native", "cuda", "balanced_cuda", "balanced_jax", "fast")


def _application(task):
    if not isinstance(task, str) or task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. Choose one of {', '.join(TASKS)}.")
    return import_module(f"hallucination_lab.applications.{task}")


def _builtin_loss(section: dict) -> str | None:
    """Only consult known package constants. Config files never supply import paths."""
    if not isinstance(section, dict):
        return None
    loss_id = section.get("id")
    if isinstance(loss_id, str):
        for task in TASKS:
            if loss_id.startswith(f"hallucination_lab.applications.{task}."):
                if loss_id == getattr(_application(task), f"{task.upper()}_LOSS_ID"):
                    return task
    return None


def read_task(path: str | Path) -> dict:
    path = Path(path).expanduser()
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except (UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path}: invalid UTF-8 TOML. {exc}") from exc
    if "task" not in data:
        inferred = _builtin_loss(data.get("loss"))
        if inferred is None:
            raise ValueError(f"{path}: specify task. Choose one of {', '.join(TASKS)}.")
        data["task"] = inferred
    return data


def _app_spec(task):
    api = import_module(f"hallucination_lab.applications.{task}.api")
    return getattr(api, f"{task.upper()}_APP_SPEC", None)


def _validate_task_losses(config, bindings):
    """Run existing application checks on the losses selected by Python or TOML."""
    from hallucination_lab.api.callbacks import _SumLoss
    from hallucination_lab.applications._common import _resolve_role_binding, _validate_effective_losses

    opt = bindings.opt_loss
    if isinstance(opt, _SumLoss):
        # A combined callback wraps both components under a new ID. Validate
        # each original loss against the same problem, and the evaluation once.
        params = config["loss"]["params"]
        extra = {**config, "loss": params["extra_loss"], "eval": {}}
        _validate_task_losses(extra, ExtensionBindings(opt_loss=opt.extra))
        config = {**config, "loss": params["loss"]}
        opt = opt.base
    roles = (_builtin_loss(config.get("loss")), _builtin_loss(config.get("eval", {}).get("loss")))
    for task in dict.fromkeys(roles):
        spec = _app_spec(task) if task else None
        if spec is None or spec.validate_merged_config is None:
            continue
        _validate_effective_losses(
            spec, config, phase="api.task", need_opt_loss=True,
            opt_binding=_resolve_role_binding(opt, None, spec.loss_locator, allow_equal_spec=True),
            eval_binding=_resolve_role_binding(bindings.eval_loss, None, spec.loss_locator, allow_equal_spec=True),
        )


def _compact_config(task, app, options, base_dir, files):
    from hallucination_lab.api.task_inputs import INPUT_FIELDS, normalize_inputs

    spec = _app_spec(task)
    # Defer loss checks until the caller's replacements have been bound.
    builder = getattr(spec, "build_runtime_config", None) or getattr(app, f"build_{task}_config")
    builder_fields = signature(builder).parameters.keys()
    fields = builder_fields | INPUT_FIELDS[task] | {"input"}
    unknown = sorted(options.keys() - fields)
    if unknown:
        field = unknown[0]
        close = get_close_matches(field, fields, n=1)
        hint = f"Did you mean {close[0]!r}?" if close else f"Remove {field!r} or choose a field for {task!r}."
        raise ValueError(f"Unknown field {field!r} for task {task!r}. {hint}")
    normalize_inputs(task, options, base_dir, files, builder_fields)
    if "state_id" in fields:
        options.setdefault("state_id", "main")
    return builder(**options)


def _select_backend(config: dict, base_dir: Path, backend: str, adapter: AF3AdapterProtocol | None) -> str:
    """Keep advanced engine settings. Only an implicit Balanced CUDA choice can fall back."""
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}. Choose one of {', '.join(BACKENDS)}.")
    model, precision = config["model"], config.setdefault("precision", {})
    if not isinstance(precision, dict):
        raise ValueError("precision must be a TOML table.")
    explicit = (
        backend != "auto" or "implementation" in model or "tier" in precision
        or model.get("cuda_grad_precision") is not None
    )
    if backend != "auto":
        implementation = "balanced_cuda" if backend == "cuda" else backend
        model["implementation"] = implementation
        precision["tier"] = tier_for_implementation(implementation)
    elif adapter is not None and not explicit and model.get("compute_backend") is None:
        # Supplied adapters own execution. Do not probe the host GPU for a test double.
        model["implementation"] = getattr(adapter, "implementation", None) or "native"
    # Use engine defaults for omitted fields, including recycle and MSA options.
    effective = resolve_config(
        config=config, base_dir=base_dir, operation="run",
        allow_missing_loss=True, allow_missing_optimizer=True,
    ).effective
    implementation = effective["model"]["implementation"]
    if implementation in CUDA_IMPLEMENTATIONS:
        reason = find_fast_cuda_config_incompatibility(effective)
        selected = effective["model"]
        if not reason and adapter is None and not environment.cuda_available(
            selected.get("weights_path"), selected.get("model_name")
        ):
            reason = (
                "the project CUDA components require a compatible installation and one uncompressed "
                "weights file. Check model.weights_path and model.model_name, then run hl doctor"
            )
        if reason:
            if explicit or adapter is not None:
                raise ValueError(f"Cannot use {implementation}: {reason}. Choose backend='native' or fix the settings.")
            model["implementation"] = "native"
            return "native"
    return "cuda" if implementation == "balanced_cuda" else implementation


def build_task(
    task: str, options: dict, *, base_dir: Path, backend: str, adapter: AF3AdapterProtocol | None = None,
    files: list[Path] | None = None, callbacks: dict | None = None,
) -> tuple[dict, ExtensionBindings, str]:
    """Build one application with its installed defaults or keep a full engine configuration."""
    app = _application(task)
    config = deepcopy(options)
    if "version" not in config and "problem" not in config:
        config = _compact_config(task, app, config, base_dir, files if files is not None else [])
    model = config.setdefault("model", {})
    if not isinstance(model, dict):
        raise ValueError("model must be a TOML table.")
    if adapter is None and "weights_path" not in model:
        local = environment.weights_path()
        if local:
            model["weights_path"] = str(Path(local).expanduser().resolve())
    selected = _select_backend(config, base_dir, backend, adapter)
    opt = _builtin_loss(config.get("loss"))
    if opt is not None and opt != task:
        raise ValueError(f"task {task!r} conflicts with loss.id. Use task = {opt!r} for this file.")
    evaluation = _builtin_loss(config.get("eval", {}).get("loss"))
    bindings = ExtensionBindings(
        opt_loss=app.default_extensions().opt_loss if opt else None,
        eval_loss=_application(evaluation).default_extensions().opt_loss if evaluation else None,
    )
    if callbacks:
        from hallucination_lab.api.callbacks import bind_callbacks

        config, bindings = bind_callbacks(config, bindings, **callbacks)
    _validate_task_losses(config, bindings)
    return config, bindings, selected
