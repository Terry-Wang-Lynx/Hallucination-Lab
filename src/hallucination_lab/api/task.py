"""Public Task API shared by Python and the hl command line."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hallucination_lab.api import operations as ops
from hallucination_lab.api.inputs import (
    _build_schedule,
    _collect_problem_external_read_paths,
    _make_pre_merged_read_hook,
    _thaw_api,
    _validate_default_af3_precision_policy,
)
from hallucination_lab.api.task_runtime import Destination, NoMatchingRun as NoMatchingRun, destination
from hallucination_lab.config import RunConfig, resolve_config
from hallucination_lab.contracts import (
    ACCELERATED_COMPUTE_BACKENDS,
    AF3AdapterProtocol,
    Request,
    ResolvedConfig,
    build_execution_backend_preview,
    configure_deterministic_xla_flags,
    sha256_canonical_json,
)
from hallucination_lab.runtime import execute_run

if TYPE_CHECKING:
    from hallucination_lab.results.run import RunResult


def load(path: str | Path) -> Task:
    """Read TOML once. Keep inputs relative to its location even after chdir."""
    from hallucination_lab.api.task_config import read_task

    path = Path(path).expanduser().resolve()
    data = read_task(path)
    if "base_dir" in data:
        raise ValueError(f"{path}: remove base_dir. Relative paths use the TOML file's directory.")
    if "task" not in data:
        raise ValueError(f"{path}: specify the task field.")
    task = Task(**data, base_dir=path.parent)
    task.source = path
    return task


class Task:
    """Create a task in Python using the same fields and defaults as TOML."""

    def __init__(
        self, task: str, name: str | None = None, *, base_dir: str | Path | None = None,
        backend: str = "auto", **options: Any,
    ):
        self.task = task
        self.name = task if name is None else name
        self.backend = backend
        self.base_dir = Path.cwd() if base_dir is None else Path(base_dir).expanduser().resolve()
        self.source: Path | None = None
        self.options = options

    @property
    def name(self) -> str:
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        if (
            not isinstance(value, str) or not value.strip() or value in (".", "..")
            or any(c in value for c in "/\\\x00\r\n")
        ):
            raise ValueError("Use a non-empty name without path separators or line breaks.")
        self._name = value

    def check(
        self, *, save: bool = True, backend: str | None = None,
        resume: bool | str | Path = False, **kwargs: Any,
    ) -> dict:
        """Validate inputs and preview the run without creating files or loading weights."""
        return self._perform(False, save, backend, resume, **kwargs)

    def run(
        self, *, save: bool = True, backend: str | None = None, resume: bool | str | Path = False,
        loss=None, extra_loss=None, eval_loss=None, optimizer=None, adapter: AF3AdapterProtocol | None = None,
        _on_checked: Callable[[dict], None] | None = None,
    ) -> RunResult:
        """Run a checked task. Pass resume=True or a specific saved directory to continue."""
        return self._perform(
            True, save, backend, resume, adapter=adapter, loss=loss, extra_loss=extra_loss,
            eval_loss=eval_loss, optimizer=optimizer, _on_checked=_on_checked,
        )

    def _perform(self, execute, save, backend, resume, *, adapter=None, _on_checked=None, **callbacks):
        from hallucination_lab.api.task_config import build_task

        if not isinstance(save, bool):
            raise TypeError("save must be True or False.")
        if not isinstance(resume, (bool, str, Path)):
            raise TypeError("resume must be True, False or a saved directory.")
        if not save and resume is not False:
            raise ValueError("Resuming a saved run requires save=True.")
        # A preview can import JAX before a later run in this process.
        configure_deterministic_xla_flags()
        files: list[Path] = []
        config, bindings, selected = build_task(
            self.task, self.options, base_dir=self.base_dir, adapter=adapter, files=files, callbacks=callbacks,
            backend=self.backend if backend is None else backend,
        )
        resolved = resolve_config(
            config=config, base_dir=self.base_dir, operation="run",
            _pre_merged_read_hook=_make_pre_merged_read_hook(check_weights_path=adapter is None),
        )
        effective = resolved.effective
        if adapter is None:
            _validate_default_af3_precision_policy(resolved.precision_policy)
        with ops._precision_x64_context(resolved.precision_policy):
            missing_module = None
            try:
                parts = ops._prepare_run_components(
                    resolved=resolved, inputs={}, extensions=bindings, adapter=adapter, phase="api.task",
                )
            except ModuleNotFoundError as exc:
                if resume is not False or exc.name not in ("alphafold3", "jax", "numpy"):
                    raise
                # An installation with just the CLI can still validate the static file.
                parts = None
                missing_module = exc.name
            if resume is not False and not parts.resumable:
                raise ValueError("Use importable ExtensionRefs for resume. Live callbacks cannot identify saved runs.")
            info = {"task": self.task, "name": self.name, "backend": selected}
            identity = {
                **info, "source": str(self.source) if self.source else None,
                "digest": _identity_digest(resolved, parts, adapter) if save and parts else None,
            }
            target = destination(identity, resume) if save else None
            plan = _check_plan(info, target, effective, parts, adapter, files, missing_module)
            if not execute:
                return plan
            if _on_checked is not None:
                _on_checked(deepcopy(plan))
            if not plan["ready"]:
                raise RuntimeError(plan["message"])
            if target is not None:
                return _run_saved(target, identity, info, resolved, parts, bindings, adapter)
            return _run_fresh(resolved, parts, adapter, info)


def _check_plan(info, target, effective, parts, adapter, files, missing_module) -> dict:
    from hallucination_lab import environment

    # destination() verifies artifacts and snapshots. Restoring tensors and
    # verifying device compatibility belong to actual execution in ops.resume.
    schedule = parts.schedule if parts else _build_schedule(effective)[0]
    preview = build_execution_backend_preview(effective)
    action = target.action if target else "run"
    if action == "skip":
        ready, message = True, "This run is already complete."
    elif adapter is not None:
        ready, message = True, "Using the supplied adapter."
    else:
        model = effective["model"]
        readiness = environment.doctor(model.get("weights_path"), model.get("model_name"))
        ready, message = readiness["native"], readiness["message"]
    if not parts:
        hint = message if adapter is None else "Check your Python environment."
        ready, message = False, f"Static checks only. Python module {missing_module!r} is missing. {hint}"
    if preview["config_fallback_reason"]:
        message += f" JAX fallback: {preview['config_fallback_reason']}."
    inputs = [str(p) for p in files] + [str(p) for _, p in _collect_problem_external_read_paths(effective)]
    return {
        **info, "output_dir": str(target.directory) if target else None,
        "inputs": list(dict.fromkeys(inputs)),
        "total_steps": schedule.total_steps, "execution_preview": preview,
        "resumable": bool(target and parts and parts.resumable),
        "action": action, "attempt": target.attempt if target else None,
        "resume_from_step": target.resume_from_step if target else None,
        "message": message, "ready": ready,
    }


def _identity_digest(resolved: ResolvedConfig, parts: ops._RunComponents, adapter) -> str:
    from hallucination_lab.runtime.provenance import _collect_adapter_identity

    return sha256_canonical_json({
        "config": resolved.config_digest,
        "problem": parts.prepared.problem_digest,
        "extensions": {k: v.identity_digest for k, v in parts.extensions_identities.items()},
        "adapter": _collect_adapter_identity(adapter) if adapter is not None else None,
        "adapter_digest": getattr(adapter, "adapter_digest", None),
    })


def _run_saved(target: Destination, identity, info, resolved, parts, bindings, adapter) -> RunResult:
    from hallucination_lab.results.run import finish_run, open_run

    recorded = False

    def started(run_id, _directory):
        nonlocal recorded
        target.record(identity, run_id)
        recorded = True

    def publish():
        return finish_run(
            target.directory, **info, internal_dir=target.internal_dir, config=_thaw_api(resolved.effective),
        )

    if target.action == "skip":
        # The previous process may have exited after the final engine commit
        # but before publishing the user files for that attempt.
        previous = open_run(target.directory)
        return previous if previous.report_path is not None else publish()
    try:
        if target.action == "resume":
            ops.resume(
                Request(operation="resume", inputs=target.resume_inputs),
                extensions=bindings, adapter=adapter, on_run_started=started, _checkpoint_on_interrupt=True,
            )
        else:
            _run_fresh(resolved, parts, adapter, info, target=target, started=started)
    except Exception as exc:
        if recorded:
            try:
                publish()
            except Exception as publish_error:
                exc.add_note(f"Could not publish partial results: {publish_error}")
        raise
    return publish()


def _run_fresh(resolved, parts, adapter, info, *, target=None, started=None):
    active = ops._load_or_validate_adapter(
        resolved_config=resolved, adapter=adapter, load_weights=True, phase="api.task",
    )
    try:
        if target is not None:
            if target.action == "run":
                target.directory.mkdir(parents=True)
            execute_run(
                output_dir=target.internal_dir, resolved_config=resolved, adapter=active,
                on_run_started=started, checkpoint_on_interrupt=True, **parts._asdict(),
            )
            return
        from hallucination_lab.results.run import memory_result

        result = ops.run_in_memory(
            parts.prepared, schedule=parts.schedule, opt_loss_fn=parts.opt_loss_fn,
            eval_loss_fn=parts.eval_loss_fn, optimizer=parts.optimizer, adapter=active,
            eval_protocol=parts.eval_protocol, config=_memory_config(resolved),
        )
        return memory_result(result, **info)
    finally:
        ops._safe_close_owned_adapter(active, caller_supplied=adapter is not None)


def _memory_config(resolved: ResolvedConfig) -> RunConfig:
    """Use the resolved file settings, including values whose memory defaults differ."""
    run, model, evaluation = (resolved.effective[key] for key in ("run", "model", "eval"))
    implicit_native = (
        model["compute_backend"] in ACCELERATED_COMPUTE_BACKENDS
        and model["implementation"] == "native"
        and resolved.sources["precision.tier"] == resolved.sources["model.implementation"] == "default"
    )
    return RunConfig(
        root_seed=run["root_seed"], eval_seed=run.get("eval_seed"), vjp_mode=run["vjp_mode"],
        return_aux_embeddings=run["return_aux_embeddings"], retain_distograms=run["retain_distograms"],
        precision_policy=None if implicit_native else resolved.precision_policy,
        _precision_defaults=resolved.precision_policy if implicit_native else None,
        implementation=None if implicit_native else model["implementation"],
        num_msa=model["num_msa"], msa_sampling=model["msa_sampling"], execution_mode=model["execution_mode"],
        compute_backend=model["compute_backend"], cuda_grad_precision=model.get("cuda_grad_precision"),
        remat_pairformer=model["remat_pairformer"], remat_recycle=model["remat_recycle"],
        eval_atomic_feature_mode=evaluation["atomic_feature_mode"], eval_recycle_count=evaluation["recycle_count"],
        eval_rng_policy=evaluation["rng_policy"], model_weights_path=model.get("weights_path"),
        model_name=model.get("model_name"),
    )
