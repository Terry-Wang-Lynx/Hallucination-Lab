"""One task for Python callers and the command line."""

from __future__ import annotations

from contextlib import ExitStack
from functools import cache
from itertools import count
from pathlib import Path

from .. import environment
from ..contracts import (
    ExtensionRef,
    build_execution_backend_preview,
    configure_deterministic_xla_flags,
    find_af3_precision_policy_violation,
    sha256_canonical_json,
    thaw_json_value,
)
from ..storage import active, read_json
from .task_config import application, builtin, build_task, read_task


class NoMatchingRun(ValueError):
    """No prior run matches this task and its inputs."""


def load(path):
    path = Path(path).expanduser().resolve()
    task = Task(**read_task(path), base_dir=path.parent)
    task.source = path
    return task


def destination(name, identity, resume):
    runs = Path.cwd() / "runs"
    if runs.exists() and not runs.is_dir():
        raise NotADirectoryError(str(runs))
    if resume is False:
        for index in count():
            path = runs / (name if index == 0 else f"{name}-{index}")
            if not path.exists() and not path.is_symlink():
                return path, "run", 1, None
    candidates = runs.iterdir() if resume is True and runs.is_dir() else []
    if resume is not True:
        candidates = [Path(resume).expanduser().resolve()]
    matches = []
    for path in candidates:
        meta = path / "task.json"
        if not meta.is_file():
            continue
        try:
            saved = read_json(meta)
        except (OSError, ValueError):
            if resume is not True:
                raise
            continue
        if isinstance(saved, dict) and saved.get("identity") == identity:
            matches.append(path)
    if not matches:
        raise NoMatchingRun(f"No matching saved run for {name}. Check the file and inputs.")
    if len(matches) > 1:
        raise ValueError(f"Multiple runs for {name}. Choose one with --resume DIR.")
    path = matches[0]
    if active(path):
        raise RuntimeError(f"A run is active in {path}.")
    summary = read_json(path / "summary.json")
    if not summary["resumable"]:
        raise ValueError("This task used a live Python callback. Start a new run.")
    if summary["status"] == "COMPLETED":
        return path, "skip", summary["attempt"], None
    checkpoint = path / "checkpoint.npz"
    attempt = summary["attempt"] + 1
    if not checkpoint.exists():
        return path, "restart", attempt, None
    import numpy as np

    with np.load(checkpoint, allow_pickle=False) as data:
        return path, "resume", attempt, int(data["step"])


def _validate_losses(task, config, opt=None, evaluate=None):
    section = config["loss"]
    if section["id"] == "hallucination_lab.sum":
        section = section["params"]["loss"]
        opt = getattr(opt, "base", opt)
    for loss, provider in ((section, opt), (config["eval"].get("loss"), evaluate)):
        if not loss:
            continue
        name = builtin(loss) or task
        if name == "engine":
            continue
        app = application(name)
        if validate := getattr(app, "validate_config", None):
            # Parameter semantics belong to the provider, even with a shared ID.
            if provider is not None and not isinstance(provider, app.build_loss):
                loss = {}
            validate({**config, "loss": loss}, provider)


class Task:
    """Use task-file fields directly, or pass a full configuration with task='engine'."""

    def __init__(self, task, name=None, *, base_dir=None, backend="auto", **options):
        self.task = task
        self.name = task if name is None else name
        self.backend = backend
        self.base_dir = Path(base_dir or ".").expanduser().resolve()
        self.options = options
        self.source = None

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, name):
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in (".", "..")
            or any(c in name for c in "/\\\x00\r\n")
        ):
            raise ValueError("Use a non-empty name without path separators or line breaks.")
        self._name = name

    def check(self, **options):
        """Validate inputs and return the plan without writing any files."""
        return self._perform(False, **options)

    def run(
        self,
        *,
        save=True,
        backend=None,
        resume=False,
        loss=None,
        extra_loss=None,
        eval_loss=None,
        optimizer=None,
        adapter=None,
        _on_checked=None,
        runtime=None,
    ):
        """Run in memory with save=False, or save reports and a restart point."""
        return self._perform(
            True,
            save=save,
            backend=backend,
            resume=resume,
            adapter=adapter,
            _on_checked=_on_checked,
            runtime=runtime,
            loss=loss,
            extra_loss=extra_loss,
            eval_loss=eval_loss,
            optimizer=optimizer,
        )

    def score(self, sequences, **options):
        """Evaluate one set of variable sequences without running the optimizer."""
        if not isinstance(sequences, dict):
            raise TypeError("Supply a mapping from variable names to sequences.")
        return self._perform(True, save=False, sequences=sequences, **options)

    def _perform(
        self,
        execute,
        *,
        save=True,
        backend=None,
        resume=False,
        adapter=None,
        _on_checked=None,
        runtime=None,
        sequences=None,
        **options,
    ):
        if adapter is not None and runtime is not None:
            raise ValueError("Choose either adapter or runtime.")
        if not isinstance(save, bool) or not isinstance(resume, (bool, str, Path)):
            raise TypeError("Use a boolean for save and a boolean or directory for resume.")
        if not save and resume is not False:
            raise ValueError("Resuming a saved run requires save=True.")
        configure_deterministic_xla_flags()
        files = []
        callbacks = {key: val for key, val in options.items() if val is not None}
        probe = cache(environment.probe)  # Shared by selection and readiness for this task only.
        resolved, bindings, selected = build_task(
            self.task,
            self.options,
            base_dir=self.base_dir,
            adapter=adapter,
            files=files,
            callbacks=callbacks,
            backend=self.backend if backend is None else backend,
            probe=probe,
        )
        cfg = thaw_json_value(resolved.effective)
        policy = resolved.precision_policy
        if adapter is None and (error := find_af3_precision_policy_violation(policy)):
            raise ValueError(error[1])
        with ExitStack() as stack:
            info = dict(task=self.task, name=self.name, backend=selected)
            prepared = schedule = protocol = opt = evaluate = optimizer = None
            try:
                from . import inputs

                schedule = inputs.schedule(cfg, policy)
                spec = inputs.problem(cfg, policy, files, fixed=sequences is not None)
                import jax

                if "float64" in vars(policy).values():
                    stack.enter_context(jax.enable_x64(True))
                from ..engine.inputs import prepare_problem
                from .callbacks import components

                prepared = prepare_problem(spec)
                opt, evaluate, optimizer = components(cfg, bindings, score_only=sequences is not None)
                _validate_losses(self.task, cfg, opt, evaluate)
                protocol = inputs.protocol(cfg, policy, evaluate)
            except ModuleNotFoundError as exc:
                if (exc.name or "").split(".", 1)[0] not in ("alphafold3", "jax", "numpy"):
                    raise
                _validate_losses(self.task, cfg)
                ready, message = False, f"Static checks only. Python module {exc.name!r} is missing."
            else:
                model = cfg["model"]
                if adapter is None:
                    resources = probe(model.get("weights_path"), model.get("model_name"))
                    check = environment.report(resources)
                    ready, message = check["native"], check["message"]
                else:
                    from ..engine import adapter_checks
                    adapter_checks.validate_adapter_execution_policy(adapter, model)
                    adapter_checks.validate_adapter_msa_config(adapter, model["msa_sampling"], model["num_msa"])
                    adapter_checks.validate_adapter_precision_policy(adapter, policy)
                    ready, message = True, "Using the supplied adapter."
            resumable = save and all(isinstance(v, (str, ExtensionRef)) for v in callbacks.values())
            identity = None
            directory, action, attempt, step = None, "run", None, None
            if save:
                adapter_key = None
                if adapter is None:
                    weights = environment.weight_key(model) if protocol and resources.layout else ()
                else:
                    params = getattr(adapter, "loaded_params", adapter)
                    weights = getattr(params, "weights_digest", None) or getattr(adapter, "weights_digest", None)
                    adapter_key = getattr(adapter, "adapter_digest", None) or getattr(params, "model_digest", None)
                    if not (adapter_key and weights):
                        resumable = False
                        message += " Resume requires an adapter ID and a weights ID."
                if not resumable and resume is not False:
                    raise ValueError("Resume requires ExtensionRefs for callbacks and stable adapter and weight IDs.")
                if resumable:
                    payload = {
                        **info,
                        "config": cfg,
                        "loss_params": opt.metadata.params if protocol else None,
                        "optimizer": vars(optimizer.metadata) if protocol else None,
                        "problem": getattr(prepared, "problem_digest", None),
                        "evaluation": protocol.eval_protocol_digest if protocol else None,
                        "extensions": {k: getattr(v, "spec", v) for k, v in callbacks.items()},
                        "weights": weights,
                        "adapter": adapter_key,
                    }
                    if protocol and evaluate is not opt and ("loss" in callbacks or "extra_loss" in callbacks):
                        # Built-ins are fully determined by config; a separate custom optimization
                        # callback may carry default metadata outside config.
                        meta = opt.metadata
                        payload["opt_loss"] = (
                            meta.loss_id, meta.loss_version, meta.direction,
                            meta.comparability_scope, vars(meta.diff_declaration),
                        )
                    identity = sha256_canonical_json(payload)
                directory, action, attempt, step = destination(self.name, identity, resume)
            if action == "resume" and not execute:
                message += " The checkpoint history is verified when the run starts."
            if action == "skip":
                ready, message = True, "This run is already complete."
            plan = dict(
                **info,
                output_dir=str(directory) if directory else None,
                total_steps=schedule.total_steps if schedule else None,
                inputs=list(dict.fromkeys(map(str, files))),
                execution_preview=build_execution_backend_preview(cfg),
                resumable=resumable,
                action=action,
                attempt=attempt,
                resume_from_step=step,
                ready=ready,
                message=message,
            )
            if resolved.fallback_reason:
                plan["execution_preview"]["config_fallback_reason"] = resolved.fallback_reason
            if not execute:
                return plan
            if _on_checked:
                _on_checked(plan.copy())
            if not ready:
                raise RuntimeError(message)
            if sequences is not None:
                from ..runtime import score, use_adapter

                with use_adapter(adapter, runtime, resolved, prepared) as active:
                    return score(prepared, sequences, protocol, evaluate, active, cfg["run"])
            from ..runtime import run

            return run(
                plan,
                identity,
                resolved,
                adapter,
                runtime,
                prepared,
                schedule,
                opt,
                evaluate,
                optimizer,
                protocol,
                expected_weights=weights if save and adapter is None else None,
            )
