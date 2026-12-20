"""Connect the optimization loop to a persistent run directory.

execute_run starts a new job. prepare_and_verify_resume_state validates
a parent before execute_resume copies its confirmed history into a child.
Both delegate to the shared lifecycle driver ``_execute_managed_run`` and call
``engine.loop.run_loop`` with ``RuntimeLoopHooks``. The hooks publish each
commit, handle checkpoint and stop requests at safe boundaries, and publish
final and best results. Any failure or signal takes a single shared path
through ``_finalize_execution_exception`` to preserve the last confirmed state.

Diagnostic sanitization lives in ``runtime.diagnostics`` and provenance /
compatibility logic lives in ``runtime.provenance``.
"""

from __future__ import annotations

import contextlib
import dataclasses
from enum import Enum
import math
import os
from pathlib import Path
import signal
import subprocess as subprocess  # Shared stdlib module reference for test monkeypatching
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, NoReturn, Sequence

from hallucination_lab.runtime.diagnostics import (
    is_trusted_exception,
    sanitize_public_diagnostic,
)
from hallucination_lab.runtime.provenance import (
    _detect_git_commit,
    _finalize_provenance_metrics,
    _thaw_json,
    _verify_compatibility_dict,
    build_snapshot_compatibility as _build_snapshot_compatibility_impl,
    collect_required_environment_identity,
    collect_runtime_provenance as _collect_runtime_provenance_impl,
    compute_package_source_digest,
    resolve_effective_model_options,
    snapshot_fast_cuda_execution,
    summarize_fast_cuda_execution,
)
from hallucination_lab.storage.codecs import (
    _ALLOWED_NUMPY_DTYPE_NAMES,
    _u16_bfloat16_all_finite,
)
from hallucination_lab.contracts import (
    ACCELERATED_COMPUTE_BACKENDS,
    AF3AdapterProtocol,
    CandidateEval,
    Diagnostic,
    ErrorCode,
    EvalProtocol,
    ExtensionIdentity,
    GradRecord,
    HallucinationLabError,
    LoopState,
    LossProtocol,
    OptimizerProtocol,
    PreparedProblem,
    Receipt,
    RequestStatus,
    ResolvedConfig,
    RunStatus,
    SCHEMA_VERSION,
    ScheduleProtocol,
    ScheduleState,
    configure_deterministic_xla_flags,
    resolve_eval_seed,
    resolve_execution_plan,
    validate_persisted_rng_state_strict,
    validate_persisted_schedule_state_strict,
)
from hallucination_lab.results import ResultTracker
from hallucination_lab.storage import (
    JobStore,
    LoadedSnapshotBundle,
    candidate_eval_to_dict,
    eval_protocol_to_dict,
    load_and_verify_opt_steps_prefix,
    load_verified_problem_blobs,
    new_id,
    parse_problem_blob_relpath,
    read_json_strict,
    result_to_dict,
    utc_now_iso,
)


# ---------------------------------------------------------------------------
# Provenance / Compatibility Wrappers (forward module hooks for test patches)
# ---------------------------------------------------------------------------

def collect_runtime_provenance(
    *,
    resolved_config: ResolvedConfig,
    prepared: PreparedProblem,
    eval_protocol: EvalProtocol,
    schedule_spec_digest: str,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    root_seed: int,
    eval_seed: int,
    include_jax_devices: bool = True,
    from_saved_snapshot: bool = False,
) -> dict[str, Any]:
    """Collect honest provenance and explicit evidence gaps."""
    return _collect_runtime_provenance_impl(
        resolved_config=resolved_config,
        prepared=prepared,
        eval_protocol=eval_protocol,
        schedule_spec_digest=schedule_spec_digest,
        adapter=adapter,
        extensions_identities=extensions_identities,
        root_seed=root_seed,
        eval_seed=eval_seed,
        include_jax_devices=include_jax_devices,
        from_saved_snapshot=from_saved_snapshot,
        detect_git_commit_fn=_detect_git_commit,
        compute_source_digest_fn=compute_package_source_digest,
        collect_env_identity_fn=collect_required_environment_identity,
    )


def build_snapshot_compatibility(
    *,
    resolved_config: ResolvedConfig,
    prepared: PreparedProblem,
    eval_protocol: EvalProtocol,
    schedule: ScheduleProtocol,
    schedule_spec_digest: str,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    root_seed: int,
    eval_seed: int,
) -> dict[str, Any]:
    """Build strict compatibility metadata stored in every confirmed Snapshot."""
    return _build_snapshot_compatibility_impl(
        resolved_config=resolved_config,
        prepared=prepared,
        eval_protocol=eval_protocol,
        schedule=schedule,
        schedule_spec_digest=schedule_spec_digest,
        adapter=adapter,
        extensions_identities=extensions_identities,
        root_seed=root_seed,
        eval_seed=eval_seed,
        compute_source_digest_fn=compute_package_source_digest,
        collect_env_identity_fn=collect_required_environment_identity,
    )


# ---------------------------------------------------------------------------
# Signals & Host / Snapshot Array Serialization Helpers
# ---------------------------------------------------------------------------

class _SignalInterrupted(BaseException):
    """Internal exception raised when SIGINT/SIGTERM interrupts an active job."""

    def __init__(self, signum: int) -> None:
        self.signum = signum
        try:
            self.sig_name = signal.Signals(signum).name
        except ValueError:
            self.sig_name = f"SIG_{signum}"
        super().__init__(f"Interrupted by {self.sig_name}")


_ALLOWED_OPTIMIZER_ARRAY_DTYPES: frozenset[str] = _ALLOWED_NUMPY_DTYPE_NAMES | frozenset({"bfloat16"})


def _preserve_optimizer_host_tree(
    value: Any,
    *,
    require_root_mapping: bool = False,
    _field: str = "optimizer_state",
) -> Any:
    """Validate and preserve custom optimizer host state losslessly before snapshot writes."""
    if require_root_mapping and not isinstance(value, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="runtime.checkpoint",
                field=_field,
                impact="Custom optimizer serialized state root must be a mapping.",
                message=f"Optimizer serialized state must be a mapping, got {type(value).__name__}.",
            )
        )

    def _walk(node: Any, path: str) -> Any:
        if isinstance(node, Enum):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="runtime.checkpoint",
                    field=path,
                    impact="Custom optimizer serialized state contains an unsupported Enum value.",
                    message=f"Unsupported optimizer_state leaf type {type(node).__name__}.",
                )
            )
        if node is None or type(node) in (bool, int, str):
            return node
        if isinstance(node, float):
            if not math.isfinite(node):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.EXECUTION,
                        phase="runtime.checkpoint",
                        field=path,
                        impact="Non-finite float in optimizer state cannot be persisted.",
                        message="Optimizer state contains non-finite float.",
                    )
                )
            return float(node)
        if (
            not isinstance(node, (type, bool, int, float, str, bytes, bytearray))
            and hasattr(node, "dtype")
            and hasattr(node, "shape")
        ):
            raw_shape = getattr(node, "shape", None)
            if not isinstance(raw_shape, tuple) or not all(
                isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in raw_shape
            ):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="runtime.checkpoint",
                        field=path,
                        impact="Custom optimizer serialized state contains a malformed array-like leaf.",
                        message=f"Unsupported optimizer_state leaf type {type(node).__name__}.",
                    )
                )
            dname = str(getattr(node, "dtype", ""))
            if dname not in _ALLOWED_OPTIMIZER_ARRAY_DTYPES:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="runtime.checkpoint",
                        field=_field,
                        impact="Custom optimizer serialized state contains an array with unsupported dtype.",
                        message="Unsupported optimizer_state array dtype.",
                    )
                )
            import numpy as np  # noqa: PLC0415

            if dname == "bfloat16":
                np_bf = np.asarray(node)
                if np_bf.ndim > 0:
                    np_bf = np.ascontiguousarray(np_bf)
                raw_u16 = (
                    np_bf.view(np.uint16)
                    if str(np_bf.dtype) == "bfloat16"
                    else np.asarray(node.view(np.uint16), dtype=np.uint16)
                )
                if not _u16_bfloat16_all_finite(raw_u16):
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.EXECUTION,
                            phase="runtime.checkpoint",
                            field=path,
                            impact="Non-finite bfloat16 array in optimizer state cannot be persisted.",
                            message="Optimizer state contains non-finite bfloat16 array values.",
                        )
                    )
            else:
                arr = np.asarray(node)
                if str(arr.dtype) not in _ALLOWED_OPTIMIZER_ARRAY_DTYPES:
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase="runtime.checkpoint",
                            field=_field,
                            impact="Custom optimizer serialized state contains an array with unsupported dtype.",
                            message="Unsupported optimizer_state array dtype.",
                        )
                    )
                if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.EXECUTION,
                            phase="runtime.checkpoint",
                            field=path,
                            impact="Non-finite floating array in optimizer state cannot be persisted.",
                            message="Optimizer state contains non-finite array values.",
                        )
                    )
            return node
        if isinstance(node, Mapping):
            for k in node.keys():
                if type(k) is not str:
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase="runtime.checkpoint",
                            field=_field,
                            impact="Custom optimizer serialized state mapping contains a non-string key.",
                            message=f"Optimizer state mapping keys must be str, got {type(k).__name__}.",
                        )
                    )
            return {k: _walk(node[k], _field) for k in sorted(node.keys())}
        if type(node) is tuple:
            return tuple(_walk(v, _field) for v in node)
        if type(node) is list:
            return [_walk(v, _field) for v in node]
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="runtime.checkpoint",
                field=path,
                impact="Custom optimizer serialized state contains an unsupported non-serializable type.",
                message=f"Unsupported optimizer_state leaf type {type(node).__name__}.",
            )
        )

    return _walk(value, _field)


def _restore_array_with_dtype(raw_arr: Any, expected_dtype_name: str) -> Any:
    """Restore a JAX array with exact dtype, supporting restored bfloat16 and raw uint16 bit encoding."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    raw_dtype_name = str(getattr(raw_arr, "dtype", ""))
    if expected_dtype_name == "bfloat16":
        if raw_dtype_name == "bfloat16":
            arr = jnp.asarray(raw_arr, dtype=jnp.bfloat16)
        elif raw_dtype_name == "uint16":
            u16 = jnp.asarray(raw_arr, dtype=jnp.uint16)
            arr = jax.lax.bitcast_convert_type(u16, jnp.bfloat16)
        else:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field="array.dtype",
                    impact="Snapshot bfloat16 array has incompatible storage dtype.",
                    message="Expected bfloat16 or raw uint16 bits for snapshot bfloat16 array.",
                )
            )
        if not bool(jnp.all(jnp.isfinite(arr))):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field="array.finite",
                    impact="Snapshot bfloat16 array contains non-finite values.",
                    message="Restored bfloat16 array contains NaN or Inf.",
                )
            )
        return arr
    dtype_map = {
        "float32": jnp.float32,
        "float64": jnp.float64,
        "int32": jnp.int32,
        "int64": jnp.int64,
        "uint16": jnp.uint16,
        "uint32": jnp.uint32,
        "bool": jnp.bool_,
    }
    if expected_dtype_name not in dtype_map:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field="array.dtype",
                impact="Unsupported restored array dtype in snapshot.",
                message=f"Unsupported snapshot array dtype {expected_dtype_name!r}.",
            )
        )
    arr = jnp.asarray(raw_arr, dtype=dtype_map[expected_dtype_name])
    if jnp.issubdtype(arr.dtype, jnp.floating) and not bool(jnp.all(jnp.isfinite(arr))):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field="array.finite",
                impact="Snapshot floating-point array contains non-finite values.",
                message="Restored floating-point array contains NaN or Inf.",
            )
        )
    return arr


def _extract_schedule_extra_arrays(sched_state: Any) -> dict[str, Any]:
    """Extract optional non-JSON schedule arrays/mappings (aa_bias / allowed_aa_mask) for lossless resume."""
    extras: dict[str, Any] = {}
    rep = sched_state.rep_params
    for attr in ("aa_bias", "allowed_aa_mask"):
        val = getattr(rep, attr, None)
        if val is not None:
            extras[attr] = (
                {str(k): v for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
                if isinstance(val, Mapping)
                else val
            )
    return extras


def _restore_schedule_extra_leaf(
    raw_arr: Any,
    *,
    field: str,
    expected_kind: Literal["bias", "mask"],
    fallback_dtype_name: str | None = None,
) -> Any:
    """Validate and restore one schedule extra array leaf as a read-only host NumPy array."""
    import numpy as np  # noqa: PLC0415

    if isinstance(raw_arr, Mapping) or not hasattr(raw_arr, "dtype"):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field=field,
                impact="Snapshot schedule extra array leaf has invalid type.",
                message=f"Expected array leaf for {field}, got {type(raw_arr).__name__}.",
            )
        )
    raw_dtype_name = str(getattr(raw_arr, "dtype", ""))
    target_dtype_name = (
        fallback_dtype_name
        if (fallback_dtype_name == "bfloat16" and raw_dtype_name == "uint16")
        else raw_dtype_name
    )

    if expected_kind == "mask":
        if target_dtype_name != "bool":
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field=field,
                    impact="Snapshot allowed_aa_mask leaf must have bool dtype.",
                    message=f"Expected bool dtype for {field}.",
                )
            )
        arr = np.array(raw_arr, dtype=np.bool_, copy=True)
        arr.setflags(write=False)
        return arr

    if target_dtype_name == "bfloat16":
        if raw_dtype_name == "uint16":
            try:
                import ml_dtypes  # noqa: PLC0415

                arr = np.asarray(raw_arr, dtype=np.uint16).view(ml_dtypes.bfloat16).copy()
            except Exception as exc:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.resume",
                        field=field,
                        impact="Cannot restore bfloat16 schedule array without ml_dtypes.",
                        message=f"Failed to restore bfloat16 array for {field}: {type(exc).__name__}.",
                    )
                ) from exc
        else:
            arr = np.array(raw_arr, copy=True)
        if not bool(np.all(np.isfinite(arr.astype(np.float32)))):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field=field,
                    impact="Snapshot bfloat16 schedule array contains non-finite values.",
                    message=f"Restored bfloat16 schedule array for {field} contains NaN or Inf.",
                )
            )
        arr.setflags(write=False)
        return arr

    allowed_bias_dtypes = {
        "float32": np.float32,
        "float64": np.float64,
        "int32": np.int32,
        "int64": np.int64,
    }
    if target_dtype_name not in allowed_bias_dtypes:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field=field,
                impact="Snapshot aa_bias array has unsupported dtype.",
                message=f"Unsupported aa_bias dtype for {field}.",
            )
        )
    arr = np.array(raw_arr, dtype=allowed_bias_dtypes[target_dtype_name], copy=True)
    if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field=field,
                impact="Snapshot aa_bias array contains non-finite values.",
                message=f"Restored aa_bias array for {field} contains NaN or Inf.",
            )
        )
    arr.setflags(write=False)
    return arr


def _grad_record_to_dict(grad_record: GradRecord) -> dict[str, Any]:
    return {
        "version": grad_record.version,
        "diff_status": grad_record.diff_status,
        "surrogate_sources": list(grad_record.surrogate_sources),
        "detached_branches": list(grad_record.detached_branches),
        "finite_ok": bool(grad_record.finite_ok),
        "vjp_mode": grad_record.vjp_mode,
        "grad_norms": {str(k): float(v) for k, v in sorted(grad_record.grad_norms.items())},
    }


def _filter_run_control_requests(
    raw_requests: Sequence[Mapping[str, Any]],
    *,
    run_id: str,
) -> list[dict[str, Any]]:
    """Return mutable copies of control requests belonging to ``run_id`` (reject cross-run contamination)."""
    out: list[dict[str, Any]] = []
    for item in raw_requests:
        if not isinstance(item, Mapping):
            continue
        item_rid = item.get("run_id")
        if item_rid is not None and str(item_rid) != run_id:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.control",
                    field="control.requests.run_id",
                    impact="Control request file contains a record belonging to a different run.",
                    message="Control request run_id disagrees with active job run_id.",
                )
            )
        out.append(dict(item))
    return out


# ---------------------------------------------------------------------------
# Commit, Checkpoint, and Terminal Publication
# ---------------------------------------------------------------------------

class RuntimeLoopHooks:
    """``LoopHooksProtocol`` implementation persisting commits, snapshots, and control state."""

    def __init__(
        self,
        *,
        store: JobStore,
        tracker: ResultTracker,
        optimizer: OptimizerProtocol,
        prepared: PreparedProblem,
        eval_protocol: EvalProtocol,
        config_digest: str,
        input_digest: str,
        provenance: dict[str, Any],
        compatibility: Mapping[str, Any],
        resumable: bool,
        non_resumable_reasons: Sequence[str],
        parent_ref: Mapping[str, Any] | None,
        commit_distogram_refs: dict[int, dict[str, dict[str, Any]]],
        t0_wall: float,
        initial_schedule_state: ScheduleState | None = None,
        planned_total_steps: int | None = None,
    ) -> None:
        self.store = store
        self.tracker = tracker
        self.optimizer = optimizer
        self.prepared = prepared
        self.eval_protocol = eval_protocol
        self.config_digest = config_digest
        self.input_digest = input_digest
        self.provenance = provenance
        self.compatibility = dict(compatibility)
        self.resumable = bool(resumable)
        self.non_resumable_reasons = tuple(non_resumable_reasons)
        self.parent_ref = None if parent_ref is None else dict(parent_ref)
        self.commit_distogram_refs = commit_distogram_refs
        self.t0_wall = float(t0_wall)
        self.planned_total_steps = planned_total_steps

        self.expected_state_ids = tuple(sorted(prepared.state_statics.keys()))
        self.stop_reason_from_control: str | None = None
        self.checkpoint_on_interrupt = False
        self._checkpoint_state: LoopState | None = None
        self._active_checkpoint_req_ids: list[str] = []
        self._checkpointed_commits_in_session: set[int] = set()
        self._num_opt_steps: int = len(tracker.opt_history)
        # Retain the schedule that produced the update. The next commit already carries S_{t+1}.
        # (S_0 captured on commit_seq=0 for new runs; S_k seeded from snapshot for resumed runs).
        self._last_schedule_state: ScheduleState | None = initial_schedule_state

    def publish_results(
        self,
        *,
        final_status: RunStatus,
        final_loop_state: LoopState,
        stop_reason: str | None,
        adapter: AF3AdapterProtocol,
        fast_cuda_start: Mapping[str, Any] | None,
    ) -> tuple[RunStatus, dict[str, Any]]:
        """Publish final and best from confirmed commits of a new or resumed run."""
        store = self.store
        run_id = store.run_id
        tracker = self.tracker
        commit_distogram_refs = self.commit_distogram_refs
        parent_ref = self.parent_ref
        final_res, best_res, res_diag = tracker.build_results(
            final_status,
            run_id=run_id,
            has_pending_evals=False,
            expected_last_commit_seq=final_loop_state.commit_seq,
        )
        final_dict = (
            result_to_dict(final_res, distogram_file_refs=commit_distogram_refs[final_res.commit_seq])
            if final_res is not None
            else None
        )
        best_dict = (
            result_to_dict(best_res, distogram_file_refs=commit_distogram_refs[best_res.commit_seq])
            if best_res is not None
            else None
        )
        is_stopped = final_status == RunStatus.STOPPED
        exportable = bool(
            res_diag is None
            and final_dict is not None
            and best_dict is not None
            and final_dict.get("available") is True
            and best_dict.get("available") is True
        )
        if res_diag is not None:
            status_note = res_diag.message
        elif parent_ref is not None:
            status_note = (
                "Resumed run stopped early with complete confirmed final and best results."
                if is_stopped
                else "Resumed run completed full scheduled trajectory with verified final and best results."
            )
        else:
            status_note = (
                "Stopped early with complete confirmed final and best results."
                if is_stopped
                else "Completed full scheduled trajectory with verified final and best results."
            )
        elapsed = time.perf_counter() - self.t0_wall
        fast_cuda_exec = summarize_fast_cuda_execution(adapter, fast_cuda_start)
        final_prov = _finalize_provenance_metrics(
            self.provenance, elapsed_seconds=elapsed, fast_cuda_execution=fast_cuda_exec
        )

        store.append_event(
            f"terminal_{final_status.value.lower()}",
            {
                "commit_seq": final_loop_state.commit_seq,
                "stopped_early": is_stopped,
                "stop_reason": stop_reason,
                "exportable": exportable,
            },
        )
        with store.control_lock():
            reqs = _filter_run_control_requests(
                store.read_control_requests_unlocked(),
                run_id=run_id,
            )
            now = utc_now_iso()
            next_rev = store.revision + 1
            for r in reqs:
                if r.get("status") != RequestStatus.ACCEPTED.value:
                    continue
                r["resolved_at_utc"] = now
                r["updated_at_utc"] = now
                r["manifest_revision"] = next_rev
                if final_status == RunStatus.COMPLETED:
                    r["status"] = RequestStatus.REJECTED.value
                    r["reason"] = "run_completed_before_control"
                elif r.get("kind") == "stop":
                    r["status"] = RequestStatus.DONE.value
                    r["commit_seq"] = final_loop_state.commit_seq
                else:
                    r["status"] = RequestStatus.REJECTED.value
                    r["reason"] = "run_stopped_before_checkpoint"
            rev, msha = store.publish_revision(
                run_status=final_status,
                config_digest=self.config_digest,
                input_digest=self.input_digest,
                eval_protocol_digest=self.eval_protocol.eval_protocol_digest,
                provenance=final_prov,
                resumable=self.resumable,
                non_resumable_reasons=self.non_resumable_reasons,
                parent_ref=parent_ref,
                latest_commit_seq=final_loop_state.commit_seq,
                num_commits=len(tracker.history),
                num_opt_steps=self._num_opt_steps,
                final_result=final_dict,
                best_result=best_dict,
                results_status_note=status_note,
                stopped_early=is_stopped,
                stop_reason=stop_reason,
                exportable=exportable,
                elapsed_seconds=elapsed,
                diagnostic=res_diag,
                control_requests=reqs,
                planned_total_steps=self.planned_total_steps,
            )
            store.write_control_requests_unlocked(reqs)

        return final_status, _build_run_payload(
            store=store,
            revision=rev,
            manifest_sha256=msha,
            run_status=final_status,
            stopped_early=is_stopped,
            stop_reason=stop_reason,
            parent_ref=parent_ref,
            config_digest=self.config_digest,
            problem_digest=self.input_digest,
            eval_protocol_digest=self.eval_protocol.eval_protocol_digest,
            num_commits=len(tracker.history),
            num_opt_steps=self._num_opt_steps,
            final_result=final_dict,
            best_result=best_dict,
            results_status_note=status_note,
            exportable=exportable,
            elapsed_seconds=elapsed,
            fast_cuda_execution=fast_cuda_exec,
        )

    def _publish_running(
        self,
        *,
        latest_commit_seq: int | None,
        control_requests: Sequence[Mapping[str, Any]] | None = None,
        num_commits: int | None = None,
        num_opt_steps: int | None = None,
        results_status_note: str = "Run is still in progress; final results are not published until completion.",
    ) -> None:
        self.store.publish_revision(
            run_status=RunStatus.RUNNING,
            config_digest=self.config_digest,
            input_digest=self.input_digest,
            eval_protocol_digest=self.eval_protocol.eval_protocol_digest,
            provenance=self.provenance,
            resumable=self.resumable,
            non_resumable_reasons=self.non_resumable_reasons,
            parent_ref=self.parent_ref,
            latest_commit_seq=latest_commit_seq,
            num_commits=len(self.tracker.history) if num_commits is None else num_commits,
            num_opt_steps=self._num_opt_steps if num_opt_steps is None else num_opt_steps,
            final_result=None,
            best_result=None,
            results_status_note=results_status_note,
            stopped_early=False,
            stop_reason=None,
            exportable=False,
            elapsed_seconds=time.perf_counter() - self.t0_wall,
            diagnostic=None,
            control_requests=control_requests,
            planned_total_steps=self.planned_total_steps,
        )

    def _resolve_pending_checkpoints_and_publish(
        self,
        *,
        reqs: list[dict[str, Any]],
        commit_seq: int,
        status: RequestStatus,
        reason: str | None = None,
        snapshot_id: str | None = None,
        target_ids: set[str] | None = None,
    ) -> None:
        """Update matching pending checkpoint requests and publish RUNNING revision before mirroring."""
        now = utc_now_iso()
        next_rev = self.store.revision + 1
        for r in reqs:
            if (
                r.get("kind") == "checkpoint"
                and r.get("status") == RequestStatus.ACCEPTED.value
                and (not target_ids or str(r.get("request_id")) in target_ids)
            ):
                r["status"] = status.value
                r["resolved_at_utc"] = now
                r["updated_at_utc"] = now
                r["manifest_revision"] = next_rev
                if reason is not None:
                    r["reason"] = reason
                if snapshot_id is not None:
                    r["snapshot_id"] = snapshot_id
                    r["commit_seq"] = commit_seq
        self._publish_running(
            latest_commit_seq=commit_seq,
            control_requests=reqs,
        )
        self.store.write_control_requests_unlocked(reqs)

    def on_commit(
        self,
        loop_state: LoopState,
        candidate_eval: CandidateEval,
        *,
        opt_loss: float | None = None,
        opt_terms: Mapping[str, float] | None = None,
        grad_record: GradRecord | None = None,
    ) -> None:
        """Persist Distograms, commit JSON, and opt_step BEFORE updating tracker & current.json."""
        # Never snapshot a half-written commit. Only poll_control sees a fully
        # confirmed state and can mark it safe for an interrupt during computation.
        self._checkpoint_state = None
        drefs: dict[str, dict[str, Any]] = {}
        for sid in self.expected_state_ids:
            disto = candidate_eval.distogram_refs.get(sid)
            if disto is None or not hasattr(disto, "logits"):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.EXECUTION,
                        phase="runtime.commit",
                        field="distogram_refs",
                        impact="Confirmed candidate is missing required per-state Distogram output.",
                        message=f"Commit {candidate_eval.commit_seq} lacks required per-state DistogramOutput.",
                    )
                )
            drefs[sid] = self.store.save_distogram_artifact(
                sid,
                disto,
                seq_digest=candidate_eval.candidate.seq_digest,
                eval_protocol_digest=self.eval_protocol.eval_protocol_digest,
            )

        self.store.write_commit(candidate_eval, distogram_file_refs=drefs)
        opt_step_idx: int | None = None
        if opt_loss is not None:
            opt_step_idx = int(candidate_eval.source_step) - 1
            exec_sched = self._last_schedule_state
            if opt_step_idx < 0 or exec_sched is None or int(exec_sched.step_index) != opt_step_idx:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.commit",
                        field="schedule_state",
                        impact="Actual executed schedule state S_t is missing or misaligned with source_step.",
                        message=(
                            f"Expected cached schedule_state for step {opt_step_idx}, "
                            f"got {None if exec_sched is None else exec_sched.step_index!r}."
                        ),
                    )
                )
            opt_payload: dict[str, Any] = {
                "version": SCHEMA_VERSION,
                "source_step": opt_step_idx,
                "commit_seq": candidate_eval.commit_seq,
                "opt_loss": float(opt_loss),
                "opt_terms": {str(k): float(v) for k, v in sorted((opt_terms or {}).items())},
                "phase_id": exec_sched.phase_id,
                "seq_rep_mode": exec_sched.rep_params.mode,
                "atomic_feature_mode": exec_sched.atomic_feature_mode,
                "recycle_count": int(exec_sched.recycle_count),
                "grad_record": None if grad_record is None else _grad_record_to_dict(grad_record),
            }
            self.store.write_opt_step(opt_step_idx, opt_payload)

        next_num_commits = len(self.tracker.history) + 1
        next_num_opt_steps = self._num_opt_steps + (1 if opt_loss is not None and opt_step_idx is not None else 0)
        with self.store.control_lock():
            self.store.append_event(
                "commit_confirmed",
                {
                    "commit_seq": candidate_eval.commit_seq,
                    "source_step": candidate_eval.source_step,
                    "eval_score": float(candidate_eval.eval_score),
                    "seq_digest": candidate_eval.candidate.seq_digest,
                },
            )
            reqs = _filter_run_control_requests(
                self.store.read_control_requests_unlocked(),
                run_id=self.store.run_id,
            )
            self._publish_running(
                latest_commit_seq=candidate_eval.commit_seq,
                control_requests=reqs,
                num_commits=next_num_commits,
                num_opt_steps=next_num_opt_steps,
            )
        self.commit_distogram_refs[candidate_eval.commit_seq] = drefs
        self.tracker.record_commit(candidate_eval)
        if opt_loss is not None and opt_step_idx is not None:
            self.tracker.record_opt_step(
                source_step=opt_step_idx,
                opt_loss=float(opt_loss),
                opt_terms=dict(opt_terms or {}),
                diff_status=grad_record.diff_status if grad_record is not None else "exact",
            )
            self._num_opt_steps += 1
        self._last_schedule_state = loop_state.schedule_state

    def poll_control(self, loop_state: LoopState) -> str:
        """Poll linearized control queue: completion > checkpoint > stop."""
        if self.checkpoint_on_interrupt and self.resumable and not loop_state.schedule_state.is_terminal:
            self._checkpoint_state = loop_state
        with self.store.control_lock():
            reqs = _filter_run_control_requests(
                self.store.read_control_requests_unlocked(),
                run_id=self.store.run_id,
            )
            pending_cp = [
                r for r in reqs
                if r.get("kind") == "checkpoint" and r.get("status") == RequestStatus.ACCEPTED.value
            ]
            pending_stop = [
                r for r in reqs
                if r.get("kind") == "stop" and r.get("status") == RequestStatus.ACCEPTED.value
            ]

            if not pending_cp and not pending_stop:
                return "continue"

            # Normal completion takes priority over late pending control requests.
            if loop_state.schedule_state.is_terminal:
                return "continue"

            # Checkpoint ALWAYS precedes stop when both are pending.
            if pending_cp:
                if not self.resumable:
                    reason = "; ".join(self.non_resumable_reasons) or "Run uses non-locatable in-process extensions."
                    self._resolve_pending_checkpoints_and_publish(
                        reqs=reqs,
                        commit_seq=int(loop_state.commit_seq),
                        status=RequestStatus.REJECTED,
                        reason=reason,
                    )
                    if pending_stop:
                        self.stop_reason_from_control = "stop_requested"
                        return "stop"
                    return "continue"

                existing_snap = next(
                    (s for s in self.store.snapshots if int(s["commit_seq"]) == int(loop_state.commit_seq)),
                    None,
                )
                if existing_snap is not None:
                    self._resolve_pending_checkpoints_and_publish(
                        reqs=reqs,
                        commit_seq=int(loop_state.commit_seq),
                        status=RequestStatus.DONE,
                        snapshot_id=str(existing_snap["snapshot_id"]),
                    )
                    if pending_stop:
                        self.stop_reason_from_control = "stop_requested"
                        return "stop"
                    return "continue"

                self._active_checkpoint_req_ids = [str(r["request_id"]) for r in pending_cp]
                return "checkpoint"

            if pending_stop:
                self.stop_reason_from_control = "stop_requested"
                return "stop"

            return "continue"

    def on_checkpoint(self, loop_state: LoopState) -> None:
        """Persist complete verified Snapshot and publish RUNNING + DONE atomically."""
        self._checkpoint_state = None
        from hallucination_lab.engine.schedule import serialize_schedule_state  # noqa: PLC0415

        if not self.resumable:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="runtime.checkpoint",
                    field="extensions",
                    impact="Cannot confirm cross-process snapshot for non-locatable in-process extensions.",
                    message="Run uses in-process-only extensions and cannot confirm a resumable snapshot.",
                )
            )

        commit_seq = int(loop_state.commit_seq)
        existing_snap = next(
            (s for s in self.store.snapshots if int(s["commit_seq"]) == commit_seq),
            None,
        )
        if existing_snap is not None:
            snap_entry = existing_snap
        else:
            if not self.tracker.has_complete_coverage(commit_seq):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.checkpoint",
                        field="history",
                        impact="Cannot confirm snapshot with incomplete hard evaluation history.",
                        message=f"Incomplete hard evaluation history up to commit_seq={commit_seq}.",
                    )
                )
            if loop_state.final_eval is None or loop_state.best_eval is None:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.checkpoint",
                        field="loop_state",
                        impact="Cannot confirm snapshot without confirmed final_eval and best_eval.",
                        message="LoopState missing final_eval or best_eval at checkpoint.",
                    )
                )

            opt_state_host = _preserve_optimizer_host_tree(
                self.optimizer.serialize_state(loop_state.optimizer_state),
                require_root_mapping=True,
            )
            sched_state_host = _thaw_json(serialize_schedule_state(loop_state.schedule_state))
            sched_extras = _extract_schedule_extra_arrays(loop_state.schedule_state)
            rng_state_host = _thaw_json(loop_state.rng_state)

            parent_history_dicts = [
                candidate_eval_to_dict(
                    ev,
                    distogram_file_refs=self.commit_distogram_refs[ev.commit_seq],
                )
                for ev in self.tracker.history
            ]
            final_eval_dict = candidate_eval_to_dict(
                loop_state.final_eval,
                distogram_file_refs=self.commit_distogram_refs[loop_state.final_eval.commit_seq],
            )
            best_eval_dict = candidate_eval_to_dict(
                loop_state.best_eval,
                distogram_file_refs=self.commit_distogram_refs[loop_state.best_eval.commit_seq],
            )

            snap_entry = self.store.write_snapshot(
                commit_seq=commit_seq,
                step_index=int(loop_state.step_index),
                design_vars=loop_state.design_vars,
                optimizer_state_host=opt_state_host,
                schedule_state_host=sched_state_host,
                schedule_extra_arrays=sched_extras or None,
                rng_state=rng_state_host,
                hard_decision=loop_state.hard_decision,
                parent_history_dicts=parent_history_dicts,
                final_eval_dict=final_eval_dict,
                best_eval_dict=best_eval_dict,
                compatibility=self.compatibility,
                eval_protocol_digest=self.eval_protocol.eval_protocol_digest,
                alphabet_digest=self.prepared.design_space.alphabet_digest,
                precision_policy_digest=self.eval_protocol.precision_policy.policy_digest,
            )
            self.store.append_event(
                "snapshot_confirmed",
                {
                    "snapshot_id": snap_entry["snapshot_id"],
                    "commit_seq": commit_seq,
                    "step_index": int(loop_state.step_index),
                    "integrity_digest": snap_entry["integrity_digest"],
                },
            )

        self._checkpointed_commits_in_session.add(commit_seq)

        with self.store.control_lock():
            reqs = _filter_run_control_requests(
                self.store.read_control_requests_unlocked(),
                run_id=self.store.run_id,
            )
            target_ids = set(self._active_checkpoint_req_ids)
            self._active_checkpoint_req_ids = []
            self._resolve_pending_checkpoints_and_publish(
                reqs=reqs,
                commit_seq=commit_seq,
                status=RequestStatus.DONE,
                snapshot_id=str(snap_entry["snapshot_id"]),
                target_ids=target_ids or None,
            )


# ---------------------------------------------------------------------------
# Resume Pre-Verification (strictly read-only, runs BEFORE output_dir claim!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class VerifiedResumeContext:
    """Validated read-only resume state ready for ``execute_resume``."""

    snapshot_bundle: LoadedSnapshotBundle
    initial_loop_state: LoopState
    parent_history: tuple[CandidateEval, ...]
    schedule_spec_digest: str
    parent_ref: Mapping[str, Any]
    compatibility: Mapping[str, Any]
    parent_commit_distograms: Mapping[int, Mapping[str, Mapping[str, Any]]]
    parent_opt_steps: tuple[tuple[int, Mapping[str, Any]], ...] = ()
    parent_input_blobs: Mapping[str, bytes] = dataclasses.field(default_factory=lambda: MappingProxyType({}))


def prepare_and_verify_resume_state(
    *,
    snapshot_bundle: LoadedSnapshotBundle,
    resolved_config: ResolvedConfig,
    prepared: PreparedProblem,
    schedule: ScheduleProtocol,
    eval_protocol: EvalProtocol,
    optimizer: OptimizerProtocol,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    root_seed: int,
    eval_seed: int,
) -> VerifiedResumeContext:
    """Reconstruct and strictly verify ``V_k, O_k, S_k, K_k, H_k`` read-only before claiming output_dir.

    Guarantees error ordering: ``CONTRACT -> INTEGRITY -> DESTINATION``.
    """
    from hallucination_lab.engine.loop import (  # noqa: PLC0415
        _adapter_execution_identity_digest,
        _validate_resumed_state,
    )
    from hallucination_lab.engine.schedule import (  # noqa: PLC0415
        deserialize_schedule_state,
        get_schedule_spec_digest,
    )

    schedule_spec_digest = get_schedule_spec_digest(schedule, phase="runtime.resume") or ""
    active_compat = build_snapshot_compatibility(
        resolved_config=resolved_config,
        prepared=prepared,
        eval_protocol=eval_protocol,
        schedule=schedule,
        schedule_spec_digest=schedule_spec_digest,
        adapter=adapter,
        extensions_identities=extensions_identities,
        root_seed=root_seed,
        eval_seed=eval_seed,
    )
    saved_compat = snapshot_bundle.snapshot_doc.get("compatibility")
    if not isinstance(saved_compat, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume.compatibility",
                field="snapshot.compatibility",
                impact="Snapshot is missing required compatibility metadata.",
                message="Snapshot manifest missing compatibility block.",
            )
        )
    _verify_compatibility_dict(saved_compat, active_compat)

    # 1. Restore exact DesignVars (including bfloat16 bit-exact restoration)
    expected_vars = sorted(prepared.design_space.vars.keys())
    if sorted(snapshot_bundle.design_vars_arrays.keys()) != expected_vars:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field="snapshot.design_vars",
                impact="Snapshot DesignVars keys disagree with DesignSpace.",
                message="Snapshot design_vars variable set mismatch.",
            )
        )
    restored_vars: dict[str, Any] = {}
    for vid in expected_vars:
        meta = snapshot_bundle.design_vars_meta.get(vid, {})
        expected_dtype = str(meta.get("dtype", resolved_config.precision_policy.param_dtype))
        restored_vars[vid] = _restore_array_with_dtype(
            snapshot_bundle.design_vars_arrays[vid],
            expected_dtype,
        )

    # 2. Restore OptimizerState via OptimizerProtocol.deserialize_state
    restored_opt_state = optimizer.deserialize_state(
        snapshot_bundle.optimizer_state_host,
        prepared.design_space,
        resolved_config.precision_policy,
    )

    # 3. Restore ScheduleState (including optional global/per-var aa_bias & per-var allowed_aa_mask)
    sched_extras_meta = snapshot_bundle.snapshot_doc.get("schedule_arrays_meta") or {}
    aa_bias_val: Any = None
    allowed_aa_mask_val: Any = None
    if "aa_bias" in snapshot_bundle.schedule_extra_arrays:
        raw_bias = snapshot_bundle.schedule_extra_arrays["aa_bias"]
        if isinstance(raw_bias, Mapping):
            aa_bias_val = {
                str(vid): _restore_schedule_extra_leaf(
                    arr,
                    field="schedule_extra_arrays.aa_bias",
                    expected_kind="bias",
                )
                for vid, arr in sorted(raw_bias.items(), key=lambda kv: str(kv[0]))
            }
        else:
            legacy_bias_dtype = (
                str(sched_extras_meta.get("aa_bias", {}).get("dtype", ""))
                if isinstance(sched_extras_meta, Mapping) and isinstance(sched_extras_meta.get("aa_bias"), Mapping)
                else None
            )
            aa_bias_val = _restore_schedule_extra_leaf(
                raw_bias,
                field="schedule_extra_arrays.aa_bias",
                expected_kind="bias",
                fallback_dtype_name=legacy_bias_dtype or None,
            )
    if "allowed_aa_mask" in snapshot_bundle.schedule_extra_arrays:
        raw_mask = snapshot_bundle.schedule_extra_arrays["allowed_aa_mask"]
        if not isinstance(raw_mask, Mapping):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field="schedule_extra_arrays.allowed_aa_mask",
                    impact="Snapshot allowed_aa_mask must be a Mapping[VarId, BoolArray].",
                    message=f"Expected Mapping for allowed_aa_mask, got {type(raw_mask).__name__}.",
                )
            )
        allowed_aa_mask_val = {
            str(vid): _restore_schedule_extra_leaf(
                arr,
                field="schedule_extra_arrays.allowed_aa_mask",
                expected_kind="mask",
            )
            for vid, arr in sorted(raw_mask.items(), key=lambda kv: str(kv[0]))
        }

    raw_k = snapshot_bundle.snapshot_doc.get("step_index")
    raw_c = snapshot_bundle.snapshot_doc.get("commit_seq")
    if type(raw_k) is not int or raw_k < 0:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field="step_index",
                impact="Snapshot step_index must be a non-negative integer.",
                message="Snapshot step_index has invalid non-integer type or negative value.",
            )
        )
    if type(raw_c) is not int or raw_c < 0:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field="commit_seq",
                impact="Snapshot commit_seq must be a non-negative integer.",
                message="Snapshot commit_seq has invalid non-integer type or negative value.",
            )
        )
    k = raw_k
    c = raw_c

    has_sched_extras = bool(
        aa_bias_val is not None
        or allowed_aa_mask_val is not None
        or snapshot_bundle.snapshot_doc.get("schedule_arrays_relpath")
        or snapshot_bundle.snapshot_doc.get("schedule_arrays_layout")
    )
    validated_sched_host = validate_persisted_schedule_state_strict(
        snapshot_bundle.schedule_state_host,
        expected_step_index=k,
        expected_total_steps=int(schedule.total_steps),
        expected_schedule_digest=snapshot_bundle.hard_decision.schedule_digest,
        has_schedule_extra_arrays=has_sched_extras,
        field="schedule_state",
        phase="runtime.resume",
    )
    validated_rng_state = validate_persisted_rng_state_strict(
        snapshot_bundle.rng_state,
        expected_root_seed=root_seed,
        expected_step_index=k,
        expected_rep_key_digest=snapshot_bundle.hard_decision.rng_key_digest,
        field="rng_state",
        phase="runtime.resume",
    )
    restored_sched_state = deserialize_schedule_state(
        validated_sched_host,
        aa_bias=aa_bias_val,
        allowed_aa_mask=allowed_aa_mask_val,
    )

    initial_loop_state = LoopState(
        step_index=k,
        commit_seq=c,
        design_vars=MappingProxyType(restored_vars),
        optimizer_state=restored_opt_state,
        schedule_state=restored_sched_state,
        rng_state=MappingProxyType(validated_rng_state),
        hard_decision=snapshot_bundle.hard_decision,
        best_eval=snapshot_bundle.snapshot_best_eval,
        final_eval=snapshot_bundle.snapshot_final_eval,
        schedule_spec_digest=schedule_spec_digest,
        problem_digest=prepared.problem_digest,
        msa_sampling=str(resolved_config.effective.get("model", {}).get("msa_sampling", "af3")),  # type: ignore[arg-type]
        adapter_identity_digest=_adapter_execution_identity_digest(adapter),
    )

    # 4. Verify the loop state before creating any child files
    state_ids = tuple(sorted(prepared.state_statics.keys()))
    _validate_resumed_state(
        initial_loop_state=initial_loop_state,
        parent_history=snapshot_bundle.parent_history,
        prepared=prepared,
        schedule=schedule,
        eval_protocol=eval_protocol,
        precision_policy=resolved_config.precision_policy,
        optimizer=optimizer,
        root_seed=root_seed,
        state_ids=state_ids,
    )

    # 5. Verify every parent commit has complete per-state Distogram references
    parent_commit_distograms: dict[int, dict[str, dict[str, Any]]] = {}
    for ev in snapshot_bundle.parent_history:
        drefs_c: dict[str, dict[str, Any]] = {}
        for sid in state_ids:
            ref_info = ev.distogram_refs.get(sid)
            if not isinstance(ref_info, Mapping) or "relpath" not in ref_info or "sha256" not in ref_info:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.resume",
                        field=f"parent_history[{ev.commit_seq}].distogram_refs",
                        impact="Parent history commit lacks verified per-state Distogram reference.",
                        message=f"Parent commit {ev.commit_seq} missing required per-state Distogram reference.",
                    )
                )
            drefs_c[sid] = _thaw_json(ref_info)
        parent_commit_distograms[ev.commit_seq] = drefs_c

    # 6. Verify parent opt_steps [0..k-1] and input blobs BEFORE output_dir claim
    raw_file_hashes = snapshot_bundle.snapshot_doc.get("file_hashes")
    verified_parent_opt_steps = load_and_verify_opt_steps_prefix(
        snapshot_bundle.parent_run_dir,
        snapshot_bundle.parent_state.manifest,
        step_index=k,
        file_hashes=raw_file_hashes if isinstance(raw_file_hashes, Mapping) else None,
        phase="runtime.resume",
    )

    if not isinstance(raw_file_hashes, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field="snapshot.file_hashes",
                impact="Snapshot is missing file_hashes for original problem blob verification.",
                message="Snapshot manifest missing file_hashes mapping.",
            )
        )
    required_blob_rels: list[str] = []
    init_vars_blob_rel = snapshot_bundle.problem_spec_doc.get("init_vars_blob_rel")
    if init_vars_blob_rel is not None:
        if not isinstance(init_vars_blob_rel, str):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field="problem_spec.init_vars_blob_rel",
                    impact="Parent problem_spec init_vars_blob_rel must be a canonical path string or null.",
                    message="Parent problem_spec.json has non-string init_vars_blob_rel.",
                )
            )
        parse_problem_blob_relpath(
            init_vars_blob_rel,
            field="problem_spec.init_vars_blob_rel",
            phase="runtime.resume",
        )
        required_blob_rels.append(init_vars_blob_rel)

    parent_artifacts = snapshot_bundle.parent_state.manifest.get("artifacts")
    parent_static = (
        parent_artifacts.get("static_files")
        if isinstance(parent_artifacts, Mapping) and isinstance(parent_artifacts.get("static_files"), Mapping)
        else {}
    )
    for req_rel in required_blob_rels:
        if req_rel in parent_static and str(parent_static[req_rel]) != str(raw_file_hashes.get(req_rel, "")):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field="inputs",
                    impact="Parent manifest static_files disagrees with snapshot hash for original input blob.",
                    message="Hash mismatch between parent manifest and snapshot for original problem input blob.",
                )
            )
    verified_parent_blobs = load_verified_problem_blobs(
        snapshot_bundle.parent_run_dir,
        raw_file_hashes,
        required_relpaths=required_blob_rels,
        phase="runtime.resume",
    )

    parent_ref = {
        "parent_run_id": snapshot_bundle.parent_state.run_id,
        "parent_run_dir": str(snapshot_bundle.parent_run_dir),
        "parent_snapshot_id": snapshot_bundle.snapshot_id,
        "parent_snapshot_relpath": snapshot_bundle.snapshot_manifest_relpath,
        "parent_snapshot_sha256": snapshot_bundle.snapshot_manifest_sha256,
        "parent_integrity_digest": str(snapshot_bundle.snapshot_doc["integrity_digest"]),
        "parent_commit_seq": c,
        "parent_step_index": k,
        "parent_manifest_revision": snapshot_bundle.parent_state.revision,
        "parent_manifest_sha256": snapshot_bundle.parent_state.manifest_sha256,
    }

    return VerifiedResumeContext(
        snapshot_bundle=snapshot_bundle,
        initial_loop_state=initial_loop_state,
        parent_history=snapshot_bundle.parent_history,
        schedule_spec_digest=schedule_spec_digest,
        parent_ref=MappingProxyType(parent_ref),
        compatibility=MappingProxyType(active_compat),
        parent_commit_distograms=MappingProxyType(parent_commit_distograms),
        parent_opt_steps=tuple((s_i, MappingProxyType(obj)) for s_i, obj in verified_parent_opt_steps),
        parent_input_blobs=MappingProxyType(dict(verified_parent_blobs)),
    )


# ---------------------------------------------------------------------------
# Shared Signal-Safe Execution Lifecycle & Abnormal Termination Cleanup
# ---------------------------------------------------------------------------

def _install_signal_handlers() -> dict[int, Any]:
    """Install SIGINT/SIGTERM handlers if running on the main thread."""
    prev: dict[int, Any] = {}
    if threading.current_thread() is not threading.main_thread():
        return prev

    def _handler(signum: int, _frame: Any) -> None:
        raise _SignalInterrupted(signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            prev[sig] = signal.getsignal(sig)
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            pass
    return prev


def _restore_signal_handlers(prev: Mapping[int, Any]) -> None:
    if not prev:
        return
    for sig, handler in prev.items():
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass


def _build_run_payload(
    *,
    store: JobStore,
    revision: int,
    manifest_sha256: str,
    run_status: RunStatus,
    stopped_early: bool,
    stop_reason: str | None,
    parent_ref: Mapping[str, Any] | None,
    config_digest: str,
    problem_digest: str,
    eval_protocol_digest: str,
    num_commits: int,
    num_opt_steps: int,
    final_result: dict[str, Any] | None,
    best_result: dict[str, Any] | None,
    results_status_note: str | None,
    exportable: bool,
    elapsed_seconds: float,
    fast_cuda_execution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    out = {
        "run_id": store.run_id,
        "run_dir": str(store.run_dir),
        "revision": revision,
        "manifest_sha256": manifest_sha256,
        "run_status": run_status.value,
        "stopped_early": bool(stopped_early),
        "stop_reason": stop_reason,
        "parent_ref": None if parent_ref is None else _thaw_json(parent_ref),
        "config_digest": config_digest,
        "problem_digest": problem_digest,
        "eval_protocol_digest": eval_protocol_digest,
        "num_commits": int(num_commits),
        "num_opt_steps": int(num_opt_steps),
        "final": final_result,
        "best": best_result,
        "results_status_note": results_status_note,
        "exportable": bool(exportable),
        "snapshots": [dict(s) for s in store.snapshots],
        "elapsed_seconds": float(elapsed_seconds),
    }
    if fast_cuda_execution is not None:
        out["fast_cuda_execution"] = _thaw_json(fast_cuda_execution)
    return out


def _read_committed_control_requests_fallback(store: JobStore) -> list[dict[str, Any]]:
    """Read committed control requests from the authoritative latest committed immutable manifest."""
    committed = store.committed_state
    rev = committed.revision if committed is not None else store.revision
    if rev <= 0:
        return []
    man_rel = committed.manifest_relpath if committed is not None else f"revisions/manifest_r{rev:06d}.json"
    man_path = store.run_dir / man_rel
    try:
        man_obj, _ = read_json_strict(man_path, field=man_path.name, phase="runtime.abnormal_terminal")
    except (OSError, HallucinationLabError):
        return []
    raw_ctrl = man_obj.get("control_requests") if isinstance(man_obj, Mapping) else None
    if not isinstance(raw_ctrl, list):
        return []
    return _filter_run_control_requests(raw_ctrl, run_id=store.run_id)


def _settle_abnormal_control_requests(
    *,
    store: JobStore,
    run_status: RunStatus,
) -> list[dict[str, Any]]:
    """Preserve confirmed DONE/REJECTED/FAILED requests and settle pending ACCEPTED requests."""
    with contextlib.suppress(OSError, HallucinationLabError):
        store.sync_committed_state_from_disk()

    committed_reqs = _read_committed_control_requests_fallback(store)
    try:
        live_reqs = _filter_run_control_requests(
            store.read_control_requests_unlocked(),
            run_id=store.run_id,
        )
    except (OSError, HallucinationLabError):
        live_reqs = []

    resolved_statuses = {
        RequestStatus.DONE.value,
        RequestStatus.REJECTED.value,
        RequestStatus.FAILED.value,
    }
    by_id: dict[str, dict[str, Any]] = {}
    for entry in committed_reqs:
        rid = str(entry["request_id"])
        by_id[rid] = dict(entry)
    for entry in live_reqs:
        rid = str(entry["request_id"])
        existing = by_id.get(rid)
        if existing is not None and existing.get("status") in resolved_statuses:
            continue
        if existing is None and entry.get("status") == RequestStatus.ACCEPTED.value:
            by_id[rid] = dict(entry)

    now = utc_now_iso()
    settle_reason = (
        "run_interrupted_before_control"
        if run_status == RunStatus.INTERRUPTED
        else "run_failed_before_control"
    )
    for rec in by_id.values():
        if rec.get("status") == RequestStatus.ACCEPTED.value:
            rec["status"] = RequestStatus.FAILED.value
            rec["resolved_at_utc"] = now
            rec["updated_at_utc"] = now
            rec["reason"] = settle_reason
            rec.pop("manifest_revision", None)

    return sorted(
        by_id.values(),
        key=lambda r: (str(r.get("created_at_utc", "")), str(r.get("request_id", ""))),
    )


def _raise_post_terminal_error(
    *,
    operation: str,
    run_id: str,
    committed_terminal: tuple[RunStatus, int, str],
    diagnostic: Diagnostic,
    cause: BaseException,
) -> NoReturn:
    """Raise an error after a terminal manifest was already committed without publishing a second terminal state."""
    committed_status, committed_rev, committed_sha = committed_terminal
    rel = dict(diagnostic.related_ids)
    rel["run_id"] = run_id
    rel["committed_run_status"] = committed_status.value
    rel["committed_revision"] = committed_rev
    rel["committed_manifest_sha256"] = committed_sha
    enriched_diag = Diagnostic(
        code=diagnostic.code,
        phase=diagnostic.phase,
        field=diagnostic.field,
        impact=(
            f"{diagnostic.impact} Authoritative terminal state {committed_status.value} "
            f"(revision {committed_rev}) remains committed on disk."
        ),
        message=diagnostic.message,
        related_ids=rel,
    )
    receipt = Receipt(
        version=SCHEMA_VERSION,
        operation=operation,  # type: ignore[arg-type]
        request_id="pending",
        run_id=run_id,
        request_status=RequestStatus.FAILED,
        run_status=committed_status,
        payload=None,
        error=enriched_diag,
    )
    err = HallucinationLabError(enriched_diag, receipt=receipt)
    err._hl_sanitized = True  # type: ignore[attr-defined]
    raise err from cause


def _publish_abnormal_terminal(
    *,
    store: JobStore,
    run_status: RunStatus,
    diagnostic: Diagnostic,
    config_digest: str,
    input_digest: str,
    eval_protocol_digest: str,
    provenance: dict[str, Any],
    resumable: bool,
    non_resumable_reasons: Sequence[str],
    parent_ref: Mapping[str, Any] | None,
    tracker: ResultTracker,
    num_opt_steps: int,
    t0_wall: float,
    planned_total_steps: int | None = None,
    fast_cuda_execution: Mapping[str, Any] | None = None,
) -> tuple[int, str]:
    """Publish terminal INTERRUPTED or FAILED after reconciling staged indices to last confirmed revision."""
    del tracker, num_opt_steps  # Authoritative counts come from reconciled committed state
    elapsed = time.perf_counter() - t0_wall
    final_prov = _finalize_provenance_metrics(
        provenance, elapsed_seconds=elapsed, fast_cuda_execution=fast_cuda_execution
    )
    note = (
        "Run abnormally interrupted; preserved snapshots remain inspectable but no final results published."
        if run_status == RunStatus.INTERRUPTED
        else "Run failed; preserved confirmed history remains inspectable but no final results published."
    )
    with store.control_lock():
        reconciled = store.reconcile_staged_artifacts_to_committed()
        store.append_event(
            f"terminal_{run_status.value.lower()}",
            {"code": diagnostic.code.value, "phase": diagnostic.phase, "field": diagnostic.field},
        )
        reqs = _settle_abnormal_control_requests(store=store, run_status=run_status)
        rev, msha = store.publish_revision(
            run_status=run_status,
            config_digest=config_digest,
            input_digest=input_digest,
            eval_protocol_digest=eval_protocol_digest,
            provenance=final_prov,
            resumable=resumable,
            non_resumable_reasons=non_resumable_reasons,
            parent_ref=parent_ref,
            latest_commit_seq=reconciled.latest_commit_seq,
            num_commits=reconciled.num_commits,
            num_opt_steps=reconciled.num_opt_steps,
            final_result=None,
            best_result=None,
            results_status_note=note,
            stopped_early=False,
            stop_reason=None,
            exportable=False,
            elapsed_seconds=elapsed,
            diagnostic=diagnostic,
            control_requests=reqs,
            planned_total_steps=planned_total_steps,
        )
        for rec in reqs:
            if rec.get("status") == RequestStatus.FAILED.value and "manifest_revision" not in rec:
                rec["manifest_revision"] = rev
        with contextlib.suppress(OSError, HallucinationLabError):
            store.write_control_requests_unlocked(reqs)
        return rev, msha


def _finalize_execution_exception(
    *,
    operation: Literal["run", "resume"],
    store: JobStore,
    run_id: str,
    target_abnormal_status: RunStatus,
    diagnostic: Diagnostic,
    cause: BaseException,
    config_digest: str,
    input_digest: str,
    eval_protocol_digest: str,
    provenance: dict[str, Any],
    resumable: bool,
    non_resumable_reasons: Sequence[str],
    parent_ref: Mapping[str, Any] | None,
    tracker: ResultTracker,
    num_opt_steps: int,
    t0_wall: float,
    planned_total_steps: int | None = None,
    fast_cuda_execution: Mapping[str, Any] | None = None,
) -> NoReturn:
    """Handle run/resume exceptions strictly from verified on-disk committed state."""
    committed_before, probe_diag_before = store.inspect_authoritative_committed_state()
    if committed_before is not None and committed_before.is_terminal:
        _raise_post_terminal_error(
            operation=operation,
            run_id=run_id,
            committed_terminal=(
                committed_before.run_status,
                committed_before.revision,
                committed_before.manifest_sha256,
            ),
            diagnostic=diagnostic,
            cause=cause,
        )

    publish_exc: BaseException | None = None
    if probe_diag_before is None:
        try:
            _publish_abnormal_terminal(
                store=store,
                run_status=target_abnormal_status,
                diagnostic=diagnostic,
                config_digest=config_digest,
                input_digest=input_digest,
                eval_protocol_digest=eval_protocol_digest,
                provenance=provenance,
                resumable=resumable,
                non_resumable_reasons=non_resumable_reasons,
                parent_ref=parent_ref,
                tracker=tracker,
                num_opt_steps=num_opt_steps,
                t0_wall=t0_wall,
                planned_total_steps=planned_total_steps,
                fast_cuda_execution=fast_cuda_execution,
            )
        except (_SignalInterrupted, KeyboardInterrupt, Exception) as sec_exc:
            publish_exc = sec_exc

    committed_after, probe_diag_after = store.inspect_authoritative_committed_state()
    rel = dict(diagnostic.related_ids)
    rel["run_id"] = run_id
    impact = diagnostic.impact
    effective_run_status: RunStatus | None

    if committed_after is not None:
        effective_run_status = committed_after.run_status
        rel["committed_run_status"] = committed_after.run_status.value
        rel["committed_revision"] = committed_after.revision
        rel["committed_manifest_sha256"] = committed_after.manifest_sha256
    else:
        effective_run_status = None
        rel.pop("committed_run_status", None)
        rel.pop("committed_revision", None)
        rel.pop("committed_manifest_sha256", None)

    if committed_after is None or not committed_after.is_terminal:
        if publish_exc is not None or probe_diag_before is not None or probe_diag_after is not None:
            rel["terminal_publish_confirmed"] = "false"
            if committed_after is not None:
                impact = (
                    f"{impact} Abnormal terminal manifest publication did not complete; "
                    f"authoritative committed state on disk remains {committed_after.run_status.value} "
                    f"(revision {committed_after.revision})."
                )
            else:
                impact = (
                    f"{impact} Abnormal terminal manifest publication did not complete; "
                    f"no committed manifest revision is confirmed on disk."
                )

    final_diag = Diagnostic(
        code=diagnostic.code,
        phase=diagnostic.phase,
        field=diagnostic.field,
        impact=impact,
        message=diagnostic.message,
        related_ids=rel,
    )
    receipt = Receipt(
        version=SCHEMA_VERSION,
        operation=operation,
        request_id="pending",
        run_id=run_id,
        request_status=RequestStatus.FAILED,
        run_status=effective_run_status,
        payload=None,
        error=final_diag,
    )
    err = HallucinationLabError(final_diag, receipt=receipt)
    err._hl_sanitized = True  # type: ignore[attr-defined]
    raise err from cause


def _write_static_job_files(
    *,
    store: JobStore,
    resolved_config: ResolvedConfig,
    problem_spec_doc: Mapping[str, Any],
    schedule_spec_doc: Mapping[str, Any],
    eval_protocol: EvalProtocol,
    input_blobs: Mapping[str, bytes] | None = None,
    problem_digest: str | None = None,
) -> None:
    if input_blobs:
        for _key, raw_bytes in sorted(input_blobs.items()):
            store.write_problem_blob(raw_bytes)
    store.write_static_json(
        "config/resolved_config.json",
        {
            "version": resolved_config.version,
            "config_digest": resolved_config.config_digest,
            "raw": _thaw_json(resolved_config.raw),
            "effective": _thaw_json(resolved_config.effective),
            "sources": dict(sorted(resolved_config.sources.items())),
        },
    )
    persisted_problem_spec = _thaw_json(problem_spec_doc)
    if problem_digest is not None:
        existing_pd = persisted_problem_spec.get("problem_digest")
        if existing_pd is not None and existing_pd != problem_digest:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.init",
                    field="input_digest",
                    impact="Problem specification digest disagrees with prepared problem_digest.",
                    message="problem_spec_doc problem_digest disagrees with prepared problem_digest.",
                )
            )
        persisted_problem_spec["problem_digest"] = problem_digest
    store.write_static_json("config/problem_spec.json", persisted_problem_spec)
    store.write_static_json("config/schedule_spec.json", _thaw_json(schedule_spec_doc))
    store.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(eval_protocol))


def _seed_child_store_from_parent(
    *,
    store: JobStore,
    tracker: ResultTracker,
    hooks: RuntimeLoopHooks,
    commit_distogram_refs: dict[int, dict[str, dict[str, Any]]],
    resume_ctx: VerifiedResumeContext,
) -> None:
    """Copy verified parent commits, Distograms, and opt_steps into the new child directory."""
    parent_run_dir = resume_ctx.snapshot_bundle.parent_run_dir
    for ev in resume_ctx.parent_history:
        src_drefs = resume_ctx.parent_commit_distograms[ev.commit_seq]
        copied_drefs: dict[str, dict[str, Any]] = {}
        for sid, ref_info in sorted(src_drefs.items()):
            copied_drefs[sid] = store.copy_verified_distogram_from_parent(parent_run_dir, ref_info)
        store.write_commit(ev, distogram_file_refs=copied_drefs)
        commit_distogram_refs[ev.commit_seq] = copied_drefs
        tracker.record_commit(ev)

    # Re-read and strictly verify all required parent opt_steps [0..k-1] immediately before copying
    resume_snap_hashes = resume_ctx.snapshot_bundle.snapshot_doc.get("file_hashes")
    verified_opt_steps = load_and_verify_opt_steps_prefix(
        parent_run_dir,
        resume_ctx.snapshot_bundle.parent_state.manifest,
        step_index=int(resume_ctx.initial_loop_state.step_index),
        file_hashes=resume_snap_hashes if isinstance(resume_snap_hashes, Mapping) else None,
        phase="runtime.resume",
    )
    for s_idx, opt_obj in verified_opt_steps:
        store.write_opt_step(s_idx, opt_obj)
        hooks._num_opt_steps += 1


def _handle_zero_commit_early_stop(
    *,
    store: JobStore,
    run_id: str,
    resolved_config: ResolvedConfig,
    prepared: PreparedProblem,
    eval_protocol: EvalProtocol,
    provenance: dict[str, Any],
    resumable: bool,
    non_resumable_reasons: Sequence[str],
    planned_total_steps: int,
    t0_wall: float,
    adapter: AF3AdapterProtocol,
    fast_cuda_start: Mapping[str, Any] | None,
) -> tuple[RunStatus, dict[str, Any]] | None:
    """Handle a stop control request arriving before commit 0 on a fresh run."""
    with store.control_lock():
        reqs = _filter_run_control_requests(
            store.read_control_requests_unlocked(),
            run_id=run_id,
        )
        pending_stop = [
            r for r in reqs
            if r.get("kind") == "stop" and r.get("status") == RequestStatus.ACCEPTED.value
        ]
        if not pending_stop:
            return None
        now = utc_now_iso()
        next_rev = store.revision + 1
        for r in reqs:
            if r.get("status") != RequestStatus.ACCEPTED.value:
                continue
            r["resolved_at_utc"] = now
            r["updated_at_utc"] = now
            r["manifest_revision"] = next_rev
            if r.get("kind") == "stop":
                r["status"] = RequestStatus.DONE.value
                r["note"] = "stopped_before_commit_0"
            elif r.get("kind") == "checkpoint":
                r["status"] = RequestStatus.REJECTED.value
                r["reason"] = "no_confirmed_commit_before_stop"
        elapsed = time.perf_counter() - t0_wall
        fast_cuda_exec_zero = summarize_fast_cuda_execution(adapter, fast_cuda_start)
        final_prov = _finalize_provenance_metrics(
            provenance, elapsed_seconds=elapsed, fast_cuda_execution=fast_cuda_exec_zero
        )
        note = "No completed results available before early stop."
        store.append_event("terminal_stopped_zero_commits", {"stop_reason": "stop_requested_before_first_commit"})
        rev, msha = store.publish_revision(
            run_status=RunStatus.STOPPED,
            config_digest=resolved_config.config_digest,
            input_digest=prepared.problem_digest,
            eval_protocol_digest=eval_protocol.eval_protocol_digest,
            provenance=final_prov,
            resumable=resumable,
            non_resumable_reasons=non_resumable_reasons,
            parent_ref=None,
            latest_commit_seq=None,
            num_commits=0,
            num_opt_steps=0,
            final_result=None,
            best_result=None,
            results_status_note=note,
            stopped_early=True,
            stop_reason="stop_requested_before_first_commit",
            exportable=False,
            elapsed_seconds=elapsed,
            diagnostic=None,
            control_requests=reqs,
            planned_total_steps=planned_total_steps,
        )
        store.write_control_requests_unlocked(reqs)
        return RunStatus.STOPPED, _build_run_payload(
            store=store,
            revision=rev,
            manifest_sha256=msha,
            run_status=RunStatus.STOPPED,
            stopped_early=True,
            stop_reason="stop_requested_before_first_commit",
            parent_ref=None,
            config_digest=resolved_config.config_digest,
            problem_digest=prepared.problem_digest,
            eval_protocol_digest=eval_protocol.eval_protocol_digest,
            num_commits=0,
            num_opt_steps=0,
            final_result=None,
            best_result=None,
            results_status_note=note,
            exportable=False,
            elapsed_seconds=elapsed,
        )


def _poll_pre_step_resume_controls(hooks: RuntimeLoopHooks, initial_loop_state: LoopState) -> bool:
    """Honor pending checkpoint/stop arriving right after start on a non-terminal resumed run."""
    if initial_loop_state.schedule_state.is_terminal:
        return False
    while True:
        action = hooks.poll_control(initial_loop_state)
        if action == "checkpoint":
            hooks.on_checkpoint(initial_loop_state)
            continue
        return action == "stop"


def _classify_managed_run_exception(
    exc: BaseException,
    *,
    operation: Literal["run", "resume"],
    run_id: str,
) -> tuple[RunStatus, Diagnostic]:
    """Map an uncaught run/resume exception to its target abnormal status and sanitized Diagnostic."""
    is_resume = operation == "resume"
    default_phase = "runtime.resume" if is_resume else "runtime.execute"

    if isinstance(exc, (_SignalInterrupted, KeyboardInterrupt)):
        sig_label = exc.sig_name if isinstance(exc, _SignalInterrupted) else "SIGINT"
        return (
            RunStatus.INTERRUPTED,
            Diagnostic(
                code=ErrorCode.EXECUTION,
                phase="runtime.signal",
                field="signal",
                impact=(
                    "Resumed job was abnormally interrupted before completion."
                    if is_resume
                    else "Job was abnormally interrupted before reaching a clean terminal state."
                ),
                message=f"{'Resumed job' if is_resume else 'Job'} interrupted by {sig_label}.",
                related_ids={"run_id": run_id, "signal": sig_label},
            ),
        )

    if isinstance(exc, HallucinationLabError):
        safe_base = sanitize_public_diagnostic(
            exc.diagnostic,
            source_trusted=is_trusted_exception(exc),
            default_phase=default_phase,
            known_run_id=run_id,
        )
        rel = dict(safe_base.related_ids)
        rel["run_id"] = run_id
        return (
            RunStatus.FAILED,
            Diagnostic(
                code=safe_base.code,
                phase=safe_base.phase,
                field=safe_base.field,
                impact=safe_base.impact,
                message=safe_base.message,
                related_ids=rel,
            ),
        )

    return (
        RunStatus.FAILED,
        Diagnostic(
            code=ErrorCode.INTERNAL,
            phase=default_phase,
            field=None,
            impact=(
                "Unexpected internal error terminated resumed job execution."
                if is_resume
                else "Unexpected internal error terminated job execution."
            ),
            message=f"Unexpected internal failure: {type(exc).__name__}.",
            related_ids={"run_id": run_id},
        ),
    )


def _execute_managed_run(
    *,
    operation: Literal["run", "resume"],
    output_dir: str | os.PathLike[str],
    resolved_config: ResolvedConfig,
    problem_spec_doc: Mapping[str, Any],
    schedule_spec_doc: Mapping[str, Any],
    prepared: PreparedProblem,
    schedule: ScheduleProtocol,
    eval_protocol: EvalProtocol,
    opt_loss_fn: LossProtocol,
    eval_loss_fn: LossProtocol,
    optimizer: OptimizerProtocol,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    resumable: bool,
    non_resumable_reasons: Sequence[str],
    input_blobs: Mapping[str, bytes] | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
    checkpoint_on_interrupt: bool = False,
    resume_ctx: VerifiedResumeContext | None = None,
) -> tuple[RunStatus, dict[str, Any]]:
    """Shared persistent lifecycle driver for ``execute_run`` and ``execute_resume``."""
    configure_deterministic_xla_flags()
    from hallucination_lab.engine.backward import BackwardEngine  # noqa: PLC0415
    from hallucination_lab.engine.loop import run_loop  # noqa: PLC0415
    from hallucination_lab.engine.features import FeatureStrategy  # noqa: PLC0415
    from hallucination_lab.engine.multistate import MultistateBinder  # noqa: PLC0415
    from hallucination_lab.engine.representation import SequenceRepresentation  # noqa: PLC0415
    from hallucination_lab.engine.schedule import get_schedule_spec_digest  # noqa: PLC0415

    is_resume = resume_ctx is not None
    t0_wall = time.perf_counter()
    run_cfg = resolved_config.effective["run"]
    model_cfg_eff = resolved_config.effective.get("model", {})
    root_seed = int(run_cfg["root_seed"])
    eval_seed = resolve_eval_seed(root_seed, run_cfg.get("eval_seed"))

    eff_impl, eff_cgp = resolve_effective_model_options(
        resolved_config,
        adapter=adapter if is_resume else None,
        from_saved_snapshot=is_resume,
        prefer_adapter_defaults=is_resume,
        default_fresh_cgp=False,
    )
    eff_cb = model_cfg_eff.get("compute_backend")
    vjp_mode = str(
        resolve_execution_plan(
            precision_tier=resolved_config.precision_policy.tier,
            execution_mode=str(model_cfg_eff.get("execution_mode", "auto")),  # type: ignore[arg-type]
            implementation=eff_impl,  # type: ignore[arg-type]
            explicit_compute_backend=(None if eff_cb is None else str(eff_cb)),  # type: ignore[arg-type]
            explicit_precision_tier=(resolved_config.sources.get("precision.tier") in ("config", "override")),
            explicit_implementation=(resolved_config.sources.get("model.implementation") in ("config", "override")),
            cuda_grad_precision=eff_cgp,
            num_states=len(prepared.state_statics),
            vjp_mode=str(run_cfg["vjp_mode"]),  # type: ignore[arg-type]
        )["effective_vjp_mode"]
    )
    return_aux_embeddings = bool(run_cfg["return_aux_embeddings"])
    retain_distograms = bool(run_cfg["retain_distograms"])
    planned_total_steps = int(schedule.total_steps)

    if resume_ctx is not None:
        schedule_spec_digest = resume_ctx.schedule_spec_digest
        compatibility: Mapping[str, Any] = resume_ctx.compatibility
        parent_ref: dict[str, Any] | None = dict(resume_ctx.parent_ref)
        forbidden_source_dirs: tuple[Path, ...] = (resume_ctx.snapshot_bundle.parent_run_dir,)
        initial_loop_state: LoopState | None = resume_ctx.initial_loop_state
        parent_history: tuple[CandidateEval, ...] | None = resume_ctx.parent_history
        effective_input_blobs = resume_ctx.parent_input_blobs if input_blobs is None else input_blobs
        eff_resumable = True
        eff_non_resumable_reasons: Sequence[str] = ()
    else:
        schedule_spec_digest = get_schedule_spec_digest(schedule, phase="runtime.init") or ""
        compatibility = build_snapshot_compatibility(
            resolved_config=resolved_config,
            prepared=prepared,
            eval_protocol=eval_protocol,
            schedule=schedule,
            schedule_spec_digest=schedule_spec_digest,
            adapter=adapter,
            extensions_identities=extensions_identities,
            root_seed=root_seed,
            eval_seed=eval_seed,
        )
        parent_ref = None
        forbidden_source_dirs = ()
        initial_loop_state = None
        parent_history = None
        effective_input_blobs = input_blobs
        eff_resumable = resumable
        eff_non_resumable_reasons = non_resumable_reasons

    fast_cuda_start = snapshot_fast_cuda_execution(adapter)
    provenance = collect_runtime_provenance(
        resolved_config=resolved_config,
        prepared=prepared,
        eval_protocol=eval_protocol,
        schedule_spec_digest=schedule_spec_digest,
        adapter=adapter,
        extensions_identities=extensions_identities,
        root_seed=root_seed,
        eval_seed=eval_seed,
        include_jax_devices=True,
        from_saved_snapshot=is_resume,
    )

    run_id = new_id("run")
    store = JobStore.create_exclusive(
        output_dir,
        run_id,
        forbidden_source_dirs=forbidden_source_dirs,
    )
    tracker = ResultTracker(
        eval_protocol,
        alphabet_digest=prepared.design_space.alphabet_digest,
        expected_state_ids=tuple(sorted(prepared.state_statics.keys())),
    )
    commit_distogram_refs: dict[int, dict[str, dict[str, Any]]] = {}
    hooks = RuntimeLoopHooks(
        store=store,
        tracker=tracker,
        optimizer=optimizer,
        prepared=prepared,
        eval_protocol=eval_protocol,
        config_digest=resolved_config.config_digest,
        input_digest=prepared.problem_digest,
        provenance=provenance,
        compatibility=compatibility,
        resumable=eff_resumable,
        non_resumable_reasons=eff_non_resumable_reasons,
        parent_ref=parent_ref,
        commit_distogram_refs=commit_distogram_refs,
        t0_wall=t0_wall,
        initial_schedule_state=(None if initial_loop_state is None else initial_loop_state.schedule_state),
        planned_total_steps=planned_total_steps,
    )

    hooks.checkpoint_on_interrupt = checkpoint_on_interrupt
    prev_signals = _install_signal_handlers()
    try:
        _write_static_job_files(
            store=store,
            resolved_config=resolved_config,
            problem_spec_doc=problem_spec_doc,
            schedule_spec_doc=schedule_spec_doc,
            eval_protocol=eval_protocol,
            input_blobs=effective_input_blobs,
            problem_digest=prepared.problem_digest,
        )

        if resume_ctx is not None:
            _seed_child_store_from_parent(
                store=store,
                tracker=tracker,
                hooks=hooks,
                commit_distogram_refs=commit_distogram_refs,
                resume_ctx=resume_ctx,
            )
            store.append_event("run_resumed", {"run_id": run_id, "parent_ref": parent_ref})
            start_commit_seq: int | None = int(resume_ctx.initial_loop_state.commit_seq)
            start_note = "Resumed run in progress; final results are not published until completion."
        else:
            store.append_event("run_started", {"run_id": run_id})
            start_commit_seq = None
            start_note = "Run started; no commits confirmed yet."

        with store.control_lock():
            hooks._publish_running(
                latest_commit_seq=start_commit_seq,
                control_requests=[],
                results_status_note=start_note,
            )

        if on_run_started is not None:
            on_run_started(run_id, store.run_dir)

        stopped_before_loop = False
        if initial_loop_state is None:
            early_stopped = _handle_zero_commit_early_stop(
                store=store,
                run_id=run_id,
                resolved_config=resolved_config,
                prepared=prepared,
                eval_protocol=eval_protocol,
                provenance=provenance,
                resumable=eff_resumable,
                non_resumable_reasons=eff_non_resumable_reasons,
                planned_total_steps=planned_total_steps,
                t0_wall=t0_wall,
                adapter=adapter,
                fast_cuda_start=fast_cuda_start,
            )
            if early_stopped is not None:
                return early_stopped
        else:
            stopped_before_loop = _poll_pre_step_resume_controls(hooks, initial_loop_state)

        if stopped_before_loop and initial_loop_state is not None:
            final_status = RunStatus.STOPPED
            final_loop_state = initial_loop_state
            stop_reason: str | None = hooks.stop_reason_from_control or "stop_requested"
        else:
            loop_kwargs: dict[str, Any] = {
                "prepared": prepared,
                "schedule": schedule,
                "representation": SequenceRepresentation(),
                "binder": MultistateBinder(),
                "feature_strategy": FeatureStrategy(
                    accelerate_ref_conformers=(getattr(adapter, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS)
                ),
                "adapter": adapter,
                "opt_loss_fn": opt_loss_fn,
                "eval_loss_fn": eval_loss_fn,
                "optimizer": optimizer,
                "backward": BackwardEngine(),
                "eval_protocol": eval_protocol,
                "precision_policy": resolved_config.precision_policy,
                "root_seed": root_seed,
                "eval_seed": eval_seed,
                "hooks": hooks,
                "vjp_mode": vjp_mode,
                "return_aux_embeddings": return_aux_embeddings,
                "retain_distograms": retain_distograms,
            }
            if initial_loop_state is not None:
                loop_kwargs["initial_loop_state"] = initial_loop_state
                loop_kwargs["parent_history"] = parent_history
            engine_res = run_loop(**loop_kwargs)
            final_status = engine_res.run_status
            final_loop_state = engine_res.final_loop_state
            stop_reason = (
                (hooks.stop_reason_from_control or engine_res.stop_reason)
                if final_status == RunStatus.STOPPED
                else None
            )

        if final_status == RunStatus.STOPPED and checkpoint_on_interrupt and eff_resumable:
            hooks.on_checkpoint(final_loop_state)
        return hooks.publish_results(
            final_status=final_status,
            final_loop_state=final_loop_state,
            stop_reason=stop_reason,
            adapter=adapter,
            fast_cuda_start=fast_cuda_start,
        )

    except (_SignalInterrupted, KeyboardInterrupt, Exception) as exc:
        target_status, diag = _classify_managed_run_exception(
            exc,
            operation=operation,
            run_id=run_id,
        )
        if target_status == RunStatus.INTERRUPTED and hooks._checkpoint_state is not None:
            try:
                hooks.on_checkpoint(hooks._checkpoint_state)
            except (_SignalInterrupted, KeyboardInterrupt, Exception) as checkpoint_error:
                diag = dataclasses.replace(
                    diag, message=f"{diag.message} Checkpoint failed ({type(checkpoint_error).__name__})."
                )
        _finalize_execution_exception(
            operation=operation,
            store=store,
            run_id=run_id,
            target_abnormal_status=target_status,
            diagnostic=diag,
            cause=exc,
            config_digest=resolved_config.config_digest,
            input_digest=prepared.problem_digest,
            eval_protocol_digest=eval_protocol.eval_protocol_digest,
            provenance=provenance,
            resumable=eff_resumable,
            non_resumable_reasons=eff_non_resumable_reasons,
            parent_ref=parent_ref,
            tracker=tracker,
            num_opt_steps=hooks._num_opt_steps,
            t0_wall=t0_wall,
            planned_total_steps=planned_total_steps,
            fast_cuda_execution=summarize_fast_cuda_execution(adapter, fast_cuda_start),
        )

    finally:
        _restore_signal_handlers(prev_signals)
        store.close()


# ---------------------------------------------------------------------------
# Public Runtime Drivers: execute_run & execute_resume
# ---------------------------------------------------------------------------

def execute_run(
    *,
    output_dir: str | os.PathLike[str],
    resolved_config: ResolvedConfig,
    problem_spec_doc: Mapping[str, Any],
    schedule_spec_doc: Mapping[str, Any],
    prepared: PreparedProblem,
    schedule: ScheduleProtocol,
    eval_protocol: EvalProtocol,
    opt_loss_fn: LossProtocol,
    eval_loss_fn: LossProtocol,
    optimizer: OptimizerProtocol,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    resumable: bool,
    non_resumable_reasons: Sequence[str],
    input_blobs: Mapping[str, bytes] | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
    checkpoint_on_interrupt: bool = False,
) -> tuple[RunStatus, dict[str, Any]]:
    """Execute a persistent optimization run inside an exclusive new directory."""
    return _execute_managed_run(
        operation="run",
        output_dir=output_dir,
        resolved_config=resolved_config,
        problem_spec_doc=problem_spec_doc,
        schedule_spec_doc=schedule_spec_doc,
        prepared=prepared,
        schedule=schedule,
        eval_protocol=eval_protocol,
        opt_loss_fn=opt_loss_fn,
        eval_loss_fn=eval_loss_fn,
        optimizer=optimizer,
        adapter=adapter,
        extensions_identities=extensions_identities,
        resumable=resumable,
        non_resumable_reasons=non_resumable_reasons,
        input_blobs=input_blobs,
        on_run_started=on_run_started,
        checkpoint_on_interrupt=checkpoint_on_interrupt,
    )


def execute_resume(
    *,
    output_dir: str | os.PathLike[str],
    resume_ctx: VerifiedResumeContext,
    resolved_config: ResolvedConfig,
    problem_spec_doc: Mapping[str, Any],
    schedule_spec_doc: Mapping[str, Any],
    prepared: PreparedProblem,
    schedule: ScheduleProtocol,
    eval_protocol: EvalProtocol,
    opt_loss_fn: LossProtocol,
    eval_loss_fn: LossProtocol,
    optimizer: OptimizerProtocol,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    input_blobs: Mapping[str, bytes] | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
    checkpoint_on_interrupt: bool = False,
) -> tuple[RunStatus, dict[str, Any]]:
    """Execute a verified cross-process resumed job into an exclusive new directory (parent strictly read-only)."""
    return _execute_managed_run(
        operation="resume",
        output_dir=output_dir,
        resolved_config=resolved_config,
        problem_spec_doc=problem_spec_doc,
        schedule_spec_doc=schedule_spec_doc,
        prepared=prepared,
        schedule=schedule,
        eval_protocol=eval_protocol,
        opt_loss_fn=opt_loss_fn,
        eval_loss_fn=eval_loss_fn,
        optimizer=optimizer,
        adapter=adapter,
        extensions_identities=extensions_identities,
        resumable=True,
        non_resumable_reasons=(),
        input_blobs=input_blobs,
        on_run_started=on_run_started,
        checkpoint_on_interrupt=checkpoint_on_interrupt,
        resume_ctx=resume_ctx,
    )
