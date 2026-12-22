"""Execute the same loop for in-memory and saved tasks."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import replace
from pathlib import Path
import signal
from threading import current_thread, main_thread
from uuid import uuid4

from . import __version__, environment
from .contracts import ACCELERATED_COMPUTE_BACKENDS, resolve_execution_plan, thaw_json_value
from .contracts.env import _inspect_config_recycles, resolve_eval_seed
from .results import RunResult, _summary, check_updates, open_run, publish, record
from .storage import link_or_copy, owner, pack, read_json, unpack, write, write_json


class Progress:
    """Publish complete steps. The checkpoint is the sole source for resume."""

    def __init__(self, plan, directory):
        self.directory = directory
        self.info = {k: plan[k] for k in ("task", "name", "backend", "attempt", "total_steps", "resumable")}
        self.info.update(run_dir=directory, software_version=__version__, run_id=uuid4().hex)
        self.state = None
        self.events = []
        self.updates = []
        self.stop = False
        self.adapter = None
        self.before = {}
        self.previous = {}
        self.restored_events = 0
        self.config_reason = plan.get("execution_preview", {}).get("config_fallback_reason")

    def restore(self, prepared, policy, schedule, seed, protocol, step):
        from .engine.loop import resume_state

        data = unpack((self.directory / "checkpoint.npz").read_bytes())
        if data["run_id"] != self.info["run_id"]:
            raise ValueError("Checkpoint belongs to a different run.")
        self.previous = data["execution"]
        state = data["state"]
        if state.step_index != step:
            raise ValueError("Checkpoint step differs from the resume preview.")
        self.events = data["events"]
        self.restored_events = len(self.events)
        self.updates = data["updates"]
        check_updates(self.updates, step)
        if "optimizer" in data:
            restored = self.optimizer.deserialize_state(data["optimizer"], prepared.design_space, policy)
            state = replace(state, optimizer_state=restored)
        self.state = resume_state(
            state, self.events, prepared, self.optimizer, policy, schedule, seed, protocol
        )

    def checkpoint(self):
        if not self.info["resumable"] or self.state is None:
            return
        data = dict(run_id=self.info["run_id"], state=self.state, events=self.events, updates=self.updates)
        data["execution"] = self.execution()
        if callable(getattr(self.optimizer, "serialize_state", None)):
            data["optimizer"] = self.optimizer.serialize_state(self.state.optimizer_state)
            data["state"] = replace(self.state, optimizer_state=None)
        write(self.directory / "checkpoint.npz", pack(data, step=self.state.step_index))

    def on_commit(self, state, evaluation, *, opt_loss, opt_terms):
        if self.directory and evaluation.distogram_refs:
            file = f"distograms-{evaluation.commit_seq}.npz"
            path = self.directory / file
            cached = next(iter(evaluation.distogram_refs.values()))
            if isinstance(cached, str):
                link_or_copy(self.directory / cached, path)
            else:
                write(path, pack(evaluation.distogram_refs))
            evaluation = replace(
                evaluation, distogram_refs={name: file for name in evaluation.distogram_refs}
            )
        self.events.append(evaluation)
        if opt_loss is not None:
            self.updates.append(
                dict(source_step=state.step_index - 1, opt_loss=opt_loss, opt_terms=dict(opt_terms))
            )
        self.state = replace(state, final_eval=evaluation, best_eval=self.events[state.best_eval.commit_seq])
        if self.directory:
            if (self.directory / ".checkpoint").exists():
                (self.directory / ".checkpoint").unlink(missing_ok=True)
                self.checkpoint()
            self.running()
        return evaluation

    def running(self):
        write_json(self.directory / "summary.json", _summary(self.result("RUNNING", brief=True)))

    def poll_control(self, state):
        if self.stop or (self.directory and (self.directory / ".stop").exists()):
            return "stop"
        return "continue"

    def stats(self):
        fn = getattr(self.adapter, "fast_cuda_execution_stats", None)
        return fn() if fn else {}

    def execution(self):
        """Report the entire run, keeping calls from earlier checkpoints."""
        if self.adapter is None:
            return self.previous
        stats = self.stats()
        cuda = stats.get("cuda_calls", 0) > self.before.get("cuda_calls", 0)
        fallback = stats.get("runtime_jax_fallback_calls", 0) > self.before.get(
            "runtime_jax_fallback_calls", 0
        )
        implementation = getattr(self.adapter, "implementation", None) or self.info["backend"]
        init_reason = stats.get("init_fallback_reason")
        if not (cuda or fallback) and (len(self.events) == self.restored_events or stats.get("fast_cuda_configured")):
            return self.previous
        previous = self.previous.get("actual_backend")
        backend = "hl_cuda_r10" if cuda else "jax"
        if (cuda and fallback) or previous not in (None, backend):
            backend = implementation = "mixed"
        elif fallback or init_reason:
            implementation = "jax"
        prior = self.before.get("runtime_fallback_counts", {})
        reasons = [self.previous.get("fallback_reason"), self.config_reason, init_reason]
        reasons.extend(
            key
            for key, count in stats.get("runtime_fallback_counts", {}).items()
            if count > prior.get(key, 0)
        )
        return dict(
            actual_backend=backend,
            actual_implementation=implementation,
            fallback_reason=", ".join(dict.fromkeys(filter(None, reasons))) or None,
        )

    def result(self, status, *, brief=False, error=None, reason=None):
        info = {**self.info, **self.execution()}
        history = tuple(map(record, self.events[-1:] if brief else self.events))
        return RunResult(
            **info,
            status=status,
            history=history,
            opt_steps=() if brief else tuple(self.updates),
            final=history[-1] if history else None,
            best=record(self.state.best_eval) if self.state else None,
            stopped_early=status == "STOPPED",
            stop_reason=reason,
            error=error,
        )


@contextmanager
def _interrupts(progress):
    if current_thread() is not main_thread():
        yield
        return

    def stop(signum, frame):
        progress.stop = True

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def use_adapter(adapter, runtime, resolved, prepared):
    if adapter is not None:
        yield adapter
        return

    from .backends.resident_runtime import ResidentRuntime

    with ExitStack() as stack:
        session = runtime or stack.enter_context(ResidentRuntime())
        adapter = session.acquire_adapter(resolved)
        shape = dict(
            max_token_bucket=max(s.token_bucket for s in prepared.state_statics.values()),
            max_recycles=_inspect_config_recycles(resolved.effective)[0],
        )
        session.prepare_for_task(**shape)
        try:
            yield adapter
        except BaseException as error:
            try:
                session.finish_task(**shape, failed=True, exc=error)
            except Exception as cleanup:
                error.add_note(f"Cleanup failed: {cleanup}")
            raise
        else:
            session.finish_task(**shape, failed=False, exc=None)


def run(
    plan, identity, resolved, adapter, runtime, prepared, schedule, opt, evaluate, optimizer, protocol,
    *, expected_weights=None,
):
    directory = Path(plan["output_dir"]) if plan["output_dir"] else None
    progress = Progress(plan, directory)
    progress.optimizer = optimizer
    config = thaw_json_value(resolved.effective)
    with ExitStack() as stack:
        if directory:
            if plan["action"] == "run":
                directory.mkdir(parents=True)
            lock = stack.enter_context(owner(directory))
            if plan["action"] == "run":
                progress.running()
                write_json(directory / "task.json", {"identity": identity, "run_id": progress.info["run_id"]})
            else:
                info = read_json(directory / "task.json")
                progress.info["run_id"] = info["run_id"]
                if info["identity"] != identity:
                    raise ValueError("Task inputs changed before resuming.")
                previous = open_run(directory)
                if previous.run_id != info["run_id"]:
                    raise ValueError("The summary belongs to a different run.")
                if previous.status == "COMPLETED":
                    return publish(previous, config, reports_only=True)
                action = "resume" if (directory / "checkpoint.npz").exists() else "restart"
                if plan["action"] != action or plan["attempt"] != previous.attempt + 1:
                    raise ValueError("The run changed after the resume check. Retry to use its latest state.")
                if plan["action"] == "resume":
                    progress.restore(
                        prepared,
                        resolved.precision_policy,
                        schedule,
                        config["run"]["root_seed"],
                        protocol,
                        plan["resume_from_step"],
                    )
                for control in (".stop", ".checkpoint"):
                    (directory / control).unlink(missing_ok=True)
                progress.running()
            lock.write("ready")
            lock.flush()
        try:
            stack.enter_context(_interrupts(progress))
            with use_adapter(adapter, runtime, resolved, prepared) as active:
                if expected_weights and environment.weight_key(config["model"]) != expected_weights:
                    raise ValueError("The weights changed while loading the task. Retry with the intended weights.")
                progress.adapter = active
                progress.before = progress.stats()
                outcome = _execute(config, prepared, schedule, opt, evaluate, optimizer, protocol, progress)
        except BaseException as exc:
            if directory:
                progress.checkpoint()
                status = "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED"
                publish(progress.result(status, error=str(exc)), config)
            raise

        status = outcome.run_status.value
        if status == "STOPPED" and progress.stop:
            status = "INTERRUPTED"
        result = progress.result(status, reason=outcome.stop_reason)
        if not directory:
            return result
        if status in ("STOPPED", "INTERRUPTED"):
            progress.checkpoint()
        result = publish(result, config)
        if result.status == "COMPLETED" and progress.stop:
            raise KeyboardInterrupt
        return result


def _execute(config, prepared, schedule, opt, evaluate, optimizer, protocol, progress):
    from .engine.backward import BackwardEngine
    from .engine.features import FeatureStrategy
    from .engine.loop import run_loop
    from .engine.multistate import MultistateBinder
    from .engine.representation import SequenceRepresentation

    model, settings = config["model"], config["run"]
    backend = model["compute_backend"]
    execution = resolve_execution_plan(
        precision_tier=protocol.precision_policy.tier,
        implementation=model["implementation"],
        execution_mode=model["execution_mode"],
        explicit_compute_backend=backend,
        cuda_grad_precision=model.get("cuda_grad_precision"),
        num_states=len(prepared.state_statics),
        vjp_mode=settings["vjp_mode"],
    )
    return run_loop(
        prepared=prepared,
        schedule=schedule,
        representation=SequenceRepresentation(prepared.design_space),
        binder=MultistateBinder(),
        backward=BackwardEngine(),
        adapter=progress.adapter,
        feature_strategy=FeatureStrategy(accelerate_ref_conformers=backend in ACCELERATED_COMPUTE_BACKENDS),
        opt_loss_fn=opt,
        eval_loss_fn=evaluate,
        optimizer=optimizer,
        eval_protocol=protocol,
        precision_policy=protocol.precision_policy,
        root_seed=settings["root_seed"],
        eval_seed=settings.get("eval_seed"),
        vjp_mode=execution["effective_vjp_mode"],
        hooks=progress,
        initial_loop_state=progress.state,
        parent_history=progress.events,
        return_aux_embeddings=settings["return_aux_embeddings"],
        retain_distograms=progress.directory is not None and settings["retain_distograms"],
    )


def score(prepared, sequences, protocol, loss, adapter, settings):
    from .engine.alphabet import encode_sequence
    from .engine.features import FeatureStrategy
    from .contracts import HardDecision
    from .engine.adapter_checks import validate_adapter_msa_sampling, validate_adapter_precision_policy
    from .engine.loop import evaluate_hard_candidate, validate_eval_loss_matches_protocol
    from .engine.multistate import MultistateBinder
    from .engine.representation import _materialize_discrete_candidate

    validate_eval_loss_matches_protocol(loss, protocol)
    validate_adapter_precision_policy(adapter, protocol.precision_policy)
    validate_adapter_msa_sampling(prepared, adapter)
    space = prepared.design_space
    if sequences.keys() != space.vars.keys():
        raise ValueError(f"Supply sequences for {sorted(space.vars)}.")
    ids = {key: encode_sequence(seq, space.aa_alphabet) for key, seq in sequences.items()}
    candidate = _materialize_discrete_candidate(ids, space, prepared.state_statics, prepared.topology_maps)
    return record(
        evaluate_hard_candidate(
            prepared=prepared,
            hard_decision=HardDecision(
                step_index=0, var_hard_aa_ids=ids, discrete_candidate=candidate,
                projection_mode="logits_argmax",
            ),
            eval_protocol=protocol,
            eval_loss_fn=loss,
            binder=MultistateBinder(),
            feature_strategy=FeatureStrategy(),
            adapter=adapter,
            eval_seed=resolve_eval_seed(settings["root_seed"], settings["eval_seed"]),
            return_aux_embeddings=settings["return_aux_embeddings"],
        )
    )
