"""Public Python operations and the shared CLI request dispatcher.

Start at execute for dispatch or run for one persistent job. check uses the
same configuration and input validation without creating a job. run loads
extensions and passes the prepared problem to runtime.execute_run. resume
checks the saved configuration and history before creating a child run.
batch delegates queue handling to _batch and reuses run and resume.

For callers managing their own storage, check_problem, score_candidate and
run_in_memory accept objects directly. Backend imports stay inside operations.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import tomllib
import types
from types import MappingProxyType
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence
import uuid

from hallucination_lab.config import (
    BUILTIN_OPTIMIZER_IDS,
    _is_int_str_digits_limit_error,
    RunConfig,
    check_path_readable,
    nest_dotted_overrides,
    parse_override_assignment,
    read_bytes_strict,
    resolve_config,
    resolve_run_config,
    safe_schema_location,
    validate_builtin_optimizer_precision,
    validate_export_format,
    validate_init_vars_mapping,
    validate_reference_atom_mask,
    validate_reference_coordinates,
    validate_request_version,
)
from hallucination_lab.contracts import (
    ACCELERATED_COMPUTE_BACKENDS,
    AF3AdapterProtocol,
    ExecutionMode,
    PrecisionTier,
    CUDA_IMPLEMENTATIONS,
    LEGACY_DEFAULT_CUDA_GRAD_PRECISION,
    VALID_CUDA_GRAD_PRECISIONS,
    VALID_EXECUTION_MODES,
    VALID_IMPLEMENTATIONS,
    VALID_PRECISION_TIERS,
    configure_deterministic_xla_flags,
    default_implementation_for_tier,
    legacy_default_implementation_for_tier,
    tier_for_implementation,
    resolve_execution_plan,
    BackwardProtocol,
    CandidateEval,
    ChainId,
    DesignBinding,
    Diagnostic,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    ExtensionBindings,
    ExtensionIdentity,
    ExtensionRef,
    FeatureStrategyProtocol,
    HallucinationLabError,
    LigandSpec,
    LoopHooksProtocol,
    LoopState,
    LossMetadata,
    LossProtocol,
    MultistateBinderProtocol,
    OptimizerMetadata,
    OptimizerProtocol,
    PrecisionPolicy,
    PreparedProblem,
    Receipt,
    ReferenceStructure,
    RepresentationProtocol,
    Request,
    RequestStatus,
    ResolvedConfig,
    Result,
    RunStatus,
    SCHEMA_VERSION,
    ScheduleProtocol,
    SeqRepresentationParams,
    StateForwardOutput,
    StateId,
    TERMINAL_RUN_STATUSES,
    VALID_OPERATION_SET,
    ValidatedCandidateInput,
    VarId,
    build_af3_effective_kernel_policy_from_precision,
    build_execution_backend_preview,
    find_fast_cuda_config_incompatibility,
    canonical_typed_json_equal,
    extract_msa_selection_digests,
    find_af3_precision_policy_violation,
    freeze_json_value,
    sha256_canonical_json,
    validate_aa_bias_shapes,
    validate_allowed_aa_mask_shapes,
    validate_candidate_input_contract,
    validate_candidate_version_contract,
    validate_path_value,
    verify_candidate_integrity,
)
from hallucination_lab.reports import export_run_bundle, verify_exportable_run
from hallucination_lab.results import (
    HardEvalDedupCache,
    ResultTracker,
    validate_candidate_eval,
)
from hallucination_lab.runtime import (
    VerifiedResumeContext,
    execute_resume,
    execute_run,
    is_trusted_m4_exception,
    prepare_and_verify_resume_state,
    sanitize_public_diagnostic,
    sanitize_status_diagnostic_dict,
)
from hallucination_lab.storage import (
    LoadedRunState,
    LoadedSnapshotBundle,
    load_and_verify_snapshot,
    load_arrays_npz_strict,
    load_run_state,
    precheck_new_destination_readonly,
    problem_blob_relpath,
    submit_control_request,
    verify_manifest_artifacts,
)


# ---------------------------------------------------------------------------
# Candidate materialization helpers (standalone pure-hard scoring)
# ---------------------------------------------------------------------------

def build_candidate_from_var_seqs(
    prepared: PreparedProblem,
    var_seqs: Mapping[VarId, str],
) -> DiscreteCandidate:
    """Materialize a verified ``DiscreteCandidate`` from explicit editable ``var_seqs``.

    Keep the prepared fixed residues and ligand digests. For a standalone
    score with no editable residues, pass an empty ``var_seqs`` mapping.
    """
    from hallucination_lab.core.multistate import resolve_state_binding_indices
    import numpy as np

    space = prepared.design_space
    space.verify_digest()

    if any(not isinstance(k, str) for k in var_seqs.keys()) or set(var_seqs.keys()) != set(space.vars.keys()):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="api.candidate",
                field="var_seqs",
                impact="Provided var_seqs keys disagree with DesignSpace.",
                message=(
                    f"Provided var_seqs keys disagree with configured DesignSpace "
                    f"(expected {len(space.vars)} variable(s), got {len(var_seqs)})."
                ),
            )
        )
    valid_aa = set(space.aa_alphabet)
    clean_var_seqs: dict[VarId, str] = {}
    for vid, length in space.vars.items():
        seq = var_seqs[vid]
        if not isinstance(seq, str):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="api.candidate",
                    field="var_seqs",
                    impact="Variable sequence must be a string matching DesignSpace length.",
                    message=f"Candidate variable sequence must be a string of length {length}.",
                )
            )
        if len(seq) != length:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="api.candidate",
                    field="var_seqs",
                    impact="Variable sequence must be a string matching DesignSpace length.",
                    message=f"Candidate variable sequence has invalid length (expected {length}, got {len(seq)}).",
                )
            )
        bad = set(seq) - valid_aa
        if bad:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="api.candidate",
                    field="var_seqs",
                    impact="Variable sequence contains invalid amino acids.",
                    message=(
                        f"Candidate variable sequence contains {len(bad)} invalid character(s) "
                        "outside the configured amino-acid alphabet."
                    ),
                )
            )
        clean_var_seqs[vid] = seq

    aa_alphabet = space.aa_alphabet
    state_chain_seqs: dict[StateId, dict[ChainId, str]] = {}
    ligand_digests: dict[StateId, dict[ChainId, str]] = {}

    for sid in sorted(prepared.topology_maps.keys()):
        topo = prepared.topology_maps[sid]
        static_s = prepared.state_statics[sid]
        masks_s = prepared.static_masks[sid]
        fixed_mask = np.asarray(masks_s.fixed_residue_mask, dtype=bool)
        fixed_aa = np.asarray(static_s.fixed_protein_aa, dtype=np.int64)

        chars: list[str] = [""] * topo.num_residues
        for r_idx in range(topo.num_residues):
            if fixed_mask[r_idx]:
                chars[r_idx] = aa_alphabet[int(fixed_aa[r_idx])]

        resolved = resolve_state_binding_indices(topo, masks_s, static_s, space.vars)
        for vid, var_idxs, global_idxs in resolved:
            vseq = clean_var_seqs[vid]
            for v_i, g_i in zip(var_idxs.tolist(), global_idxs.tolist()):
                chars[g_i] = vseq[v_i]

        chain_seqs: dict[ChainId, str] = {}
        lig_digs: dict[ChainId, str] = {}
        for chain in topo.chains:
            if chain.kind == "protein":
                assert chain.residue_span is not None
                s0, s1 = chain.residue_span
                chain_seqs[chain.chain_id] = "".join(chars[s0:s1])
            else:
                assert chain.ligand_spec is not None
                lig_digs[chain.chain_id] = chain.ligand_spec.verify_digest()
        state_chain_seqs[sid] = chain_seqs
        ligand_digests[sid] = lig_digs

    return DiscreteCandidate(
        var_seqs=clean_var_seqs,
        state_chain_seqs=state_chain_seqs,
        ligand_digests=ligand_digests,
        alphabet_digest=space.alphabet_digest,
    )


def build_fixed_candidate(prepared: PreparedProblem) -> DiscreteCandidate:
    """Materialize the unique ``DiscreteCandidate`` for a zero-editable-variable problem."""
    if prepared.design_space.vars:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="api.candidate",
                field="design_space.vars",
                impact="Cannot construct fixed-only candidate when editable variables exist.",
                message=(
                    f"Problem defines {len(prepared.design_space.vars)} editable design variable(s); "
                    "pass an explicit DiscreteCandidate or use build_candidate_from_var_seqs."
                ),
            )
        )
    return build_candidate_from_var_seqs(prepared, {})


def _ensure_prepared_problem(problem: Any) -> PreparedProblem:
    if isinstance(problem, PreparedProblem):
        return problem
    from hallucination_lab.core.inputs import InputPrepare, ProblemInputSpec

    if isinstance(problem, ProblemInputSpec):
        return InputPrepare().prepare(problem)
    raise HallucinationLabError(
        Diagnostic(
            code=ErrorCode.USAGE,
            phase="api.problem",
            field="problem",
            impact="Unsupported problem input type.",
            message=f"Expected PreparedProblem or ProblemInputSpec, got {type(problem).__name__}.",
        )
    )


def _new_request_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# In-memory result types
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class CheckProblemResult:
    """Read-only pre-flight check result returned by ``check_problem``."""

    ok: bool
    operation: Literal["run", "score"]
    resolved_config: ResolvedConfig
    prepared: PreparedProblem
    eval_protocol: EvalProtocol | None
    summary: Mapping[str, Any]
    receipt: Receipt


@dataclasses.dataclass(frozen=True, kw_only=True)
class ScoreCandidateResult:
    """Standalone pure-hard scoring result returned by ``score_candidate``."""

    candidate_eval: CandidateEval
    eval_protocol: EvalProtocol
    resolved_config: ResolvedConfig
    forward_outputs: Mapping[StateId, StateForwardOutput]
    receipt: Receipt


@dataclasses.dataclass(frozen=True, kw_only=True)
class InMemoryRunResult:
    """In-memory optimization result returned by ``run_in_memory``."""

    run_id: str
    run_status: RunStatus
    resolved_config: ResolvedConfig
    eval_protocol: EvalProtocol
    engine_result: Any
    final_result: Result
    best_result: Result
    final_eval: CandidateEval
    best_eval: CandidateEval
    commit_history: tuple[CandidateEval, ...]
    opt_history: tuple[Any, ...]
    receipt: Receipt


# ---------------------------------------------------------------------------
# In-memory operations
# ---------------------------------------------------------------------------

def check_problem(
    problem: PreparedProblem | Any,
    *,
    config: RunConfig | Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
    operation: Literal["run", "score"] = "run",
    opt_loss_fn: LossProtocol | None = None,
    eval_loss_fn: LossProtocol | None = None,
    optimizer: OptimizerProtocol | None = None,
    schedule: ScheduleProtocol | None = None,
    eval_protocol: EvalProtocol | None = None,
    adapter: AF3AdapterProtocol | None = None,
) -> CheckProblemResult:
    """Read-only pre-flight validation of inputs, config, schedule, losses, and optimizer.

    Never executes AF3 forward/backward passes, never writes files, and never
    modifies existing runs.

    Loss direction semantics: ``LossMetadata.direction`` declares the evaluation
    direction of a loss's returned scalar. ``opt_loss_fn`` strictly requires
    ``direction == "minimize"`` (wrap ``-F`` explicitly as ``"minimize"`` to
    maximize ``F``); ``eval_loss_fn`` may independently use ``"minimize"`` or
    ``"maximize"``.
    """
    if operation not in ("run", "score"):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.USAGE,
                phase="api.check",
                field="operation",
                impact="Unsupported check target operation.",
                message="operation must be 'run' or 'score'.",
            )
        )

    run_cfg, resolved_cfg = resolve_run_config(config, overrides=overrides)
    prepared = _ensure_prepared_problem(problem)

    try:
        prepared.design_space.verify_digest()
    except ValueError as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="api.check",
                field="design_space.space_digest",
                impact="DesignSpace digest verification failed.",
                message=str(exc),
            )
        ) from exc

    if not prepared.topology_maps:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="api.check",
                field="states",
                impact="Problem contains zero states.",
                message="At least one state is required.",
            )
        )
    state_ids = tuple(sorted(prepared.topology_maps.keys()))
    if (
        set(prepared.state_statics.keys()) != set(state_ids)
        or set(prepared.static_masks.keys()) != set(state_ids)
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="api.check",
                field="states",
                impact="State maps disagree across PreparedProblem.",
                message="state_statics, topology_maps, and static_masks must share identical state_ids.",
            )
        )

    if operation == "run" and not prepared.design_space.vars:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="api.check",
                field="design_space.vars",
                impact="Optimization run requires at least one editable design variable.",
                message="design_space.vars is empty; use operation='score' for fixed-only scoring.",
            )
        )

    from hallucination_lab.core.loss import (
        validate_adapter_precision_policy,
        validate_loss_protocol,
    )

    if opt_loss_fn is not None:
        from hallucination_lab.core.engine import validate_opt_loss_for_optimization

        validate_opt_loss_for_optimization(opt_loss_fn, phase="api.check")

    resolved_eval_protocol = eval_protocol
    if eval_loss_fn is not None:
        eval_meta = validate_loss_protocol(eval_loss_fn)
        if resolved_eval_protocol is None:
            resolved_eval_protocol = run_cfg.build_eval_protocol(eval_meta)
        else:
            from hallucination_lab.core.engine import validate_eval_loss_matches_protocol

            validate_eval_loss_matches_protocol(
                eval_loss_fn, resolved_eval_protocol, phase="api.check"
            )
    elif resolved_eval_protocol is not None:
        try:
            resolved_eval_protocol.verify_digest()
        except ValueError as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="api.check",
                    field="eval_protocol",
                    impact="EvalProtocol digest mismatch.",
                    message=str(exc),
                )
            ) from exc

    if (
        operation == "run"
        and resolved_eval_protocol is not None
        and resolved_eval_protocol.precision_policy.policy_digest
        != run_cfg.precision_policy.policy_digest
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="api.check",
                field="eval_protocol.precision_policy",
                impact="Single-adapter run cannot execute conflicting optimization and evaluation precision policies.",
                message=(
                    f"eval_protocol.precision_policy ({resolved_eval_protocol.precision_policy.policy_digest[:12]}) "
                    f"!= run precision_policy ({run_cfg.precision_policy.policy_digest[:12]})."
                ),
            )
        )

    from hallucination_lab.core.loss import (  # noqa: PLC0415
        validate_adapter_compute_backend,
        validate_adapter_cuda_grad_precision,
        validate_adapter_execution_mode,
        validate_adapter_implementation,
        validate_adapter_msa_sampling,
    )

    if adapter is not None:
        target_policy = (
            resolved_eval_protocol.precision_policy
            if operation == "score" and resolved_eval_protocol is not None
            else run_cfg.precision_policy
        )
        validate_adapter_precision_policy(adapter, target_policy, phase="api.check")
        validate_adapter_compute_backend(
            adapter,
            expected_compute_backend=run_cfg.compute_backend,
            phase="api.check",
        )
        validate_adapter_execution_mode(
            adapter,
            expected_execution_mode=run_cfg.execution_mode,
            phase="api.check",
        )
        validate_adapter_implementation(
            adapter,
            expected_implementation=run_cfg.implementation,
            phase="api.check",
        )
        validate_adapter_cuda_grad_precision(
            adapter,
            expected_implementation=run_cfg.implementation,
            expected_cuda_grad_precision=run_cfg.cuda_grad_precision,
            phase="api.check",
        )
    validate_adapter_msa_sampling(
        prepared,
        adapter,
        expected_msa_sampling=run_cfg.msa_sampling,
        expected_num_msa=run_cfg.num_msa,
        phase="api.check",
        check_layout=True,
    )

    if optimizer is not None:
        from hallucination_lab.core.optimizer import validate_optimizer_protocol

        validate_optimizer_protocol(optimizer)

    schedule_summary: dict[str, Any] | None = None
    if schedule is not None:
        if schedule.total_steps < 0:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONFIG,
                    phase="api.check",
                    field="schedule.total_steps",
                    impact="Schedule total_steps must be >= 0.",
                    message=f"schedule.total_steps={schedule.total_steps} < 0.",
                )
            )
        s0 = schedule.initial_state()
        if s0.step_index != 0 or s0.total_steps != schedule.total_steps:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="api.check",
                    field="schedule.initial_state",
                    impact="Schedule initial state violates closed interval [0, N].",
                    message=f"initial_state returned step_index={s0.step_index}, total_steps={s0.total_steps}.",
                )
            )
        schedule_summary = {
            "total_steps": schedule.total_steps,
            "initial_phase_id": s0.phase_id,
            "initial_seq_rep_mode": s0.rep_params.mode,
            "initial_atomic_feature_mode": s0.atomic_feature_mode,
        }

    summary: dict[str, Any] = {
        "operation": operation,
        "problem_digest": prepared.problem_digest,
        "space_digest": prepared.design_space.space_digest,
        "alphabet_digest": prepared.design_space.alphabet_digest,
        "design_vars": dict(prepared.design_space.vars),
        "states": {
            sid: {
                "num_residues": prepared.topology_maps[sid].num_residues,
                "num_tokens": prepared.topology_maps[sid].num_tokens,
                "token_bucket": prepared.state_statics[sid].token_bucket,
                "atom_bucket": prepared.state_statics[sid].atom_bucket,
                "chain_ids": [c.chain_id for c in prepared.topology_maps[sid].chains],
                "topology_digest": prepared.topology_maps[sid].topology_digest,
                "msa_sampling": getattr(prepared.state_statics[sid].background_msa, "msa_sampling", "af3"),
                "msa_selection_digest": getattr(prepared.state_statics[sid].background_msa, "msa_selection_digest", None),
            }
            for sid in state_ids
        },
        "msa_sampling": run_cfg.msa_sampling,
        "config_digest": resolved_cfg.config_digest,
        "precision_policy_digest": resolved_cfg.precision_policy.policy_digest,
        "eval_protocol_digest": (
            None if resolved_eval_protocol is None else resolved_eval_protocol.eval_protocol_digest
        ),
        "schedule": schedule_summary,
    }
    receipt = Receipt(
        version=SCHEMA_VERSION,
        operation="check",
        request_id=_new_request_id("chk"),
        run_id=None,
        request_status=RequestStatus.DONE,
        run_status=None,
        payload=freeze_json_value(summary),
        error=None,
    )
    return CheckProblemResult(
        ok=True,
        operation=operation,
        resolved_config=resolved_cfg,
        prepared=prepared,
        eval_protocol=resolved_eval_protocol,
        summary=MappingProxyType(summary),
        receipt=receipt,
    )


def score_candidate(
    problem: PreparedProblem | Any,
    *,
    candidate: DiscreteCandidate | None = None,
    eval_loss_fn: LossProtocol,
    adapter: AF3AdapterProtocol,
    eval_protocol: EvalProtocol | None = None,
    config: RunConfig | Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
    binder: MultistateBinderProtocol | None = None,
    feature_strategy: FeatureStrategyProtocol | None = None,
    atom_map_cache: Any | None = None,
    hard_eval_cache: Any | None = None,
    eval_seed: int | None = None,
    retain_distograms: bool = True,
    return_aux_embeddings: bool | None = None,
) -> ScoreCandidateResult:
    """Standalone pure-hard candidate scoring (zero optimization state, no final/best).

    Shares the exact same ``core.engine.evaluate_hard_candidate`` primitive as
    optimization runs. Supports zero editable variables and accepts both
    ``"minimize"`` and ``"maximize"`` ``eval_loss_fn`` directions.

    Caching behavior: ``score_candidate`` always populates full
    ``forward_outputs`` on its return record, so it intentionally recomputes
    forward passes rather than serving from ``hard_eval_cache`` (an immutable
    cache payload cannot substitute full ``StateForwardOutput``). When
    ``hard_eval_cache`` is supplied under ``eval_rng_policy == "fixed"``, the
    recomputed pure-hard payload is still populated into the cache for
    subsequent payload-only callers (e.g., ``run_in_memory`` or
    ``evaluate_hard_candidate(..., forward_outputs_out=None)``).
    """
    configure_deterministic_xla_flags()
    from hallucination_lab.core.engine import evaluate_hard_candidate
    from hallucination_lab.core.loss import (
        validate_adapter_precision_policy,
        validate_loss_protocol,
    )
    from hallucination_lab.core.multistate import MultistateBinder

    run_cfg, resolved_cfg = resolve_run_config(config, overrides=overrides)
    prepared = _ensure_prepared_problem(problem)
    eval_meta = validate_loss_protocol(eval_loss_fn)
    active_protocol = (
        run_cfg.build_eval_protocol(eval_meta) if eval_protocol is None else eval_protocol
    )
    from hallucination_lab.core.loss import (  # noqa: PLC0415
        validate_adapter_compute_backend,
        validate_adapter_cuda_grad_precision,
        validate_adapter_execution_mode,
        validate_adapter_implementation,
        validate_adapter_msa_sampling,
    )

    validate_adapter_precision_policy(
        adapter,
        active_protocol.precision_policy,
        phase="api.score",
    )
    validate_adapter_compute_backend(
        adapter,
        expected_compute_backend=run_cfg.compute_backend,
        phase="api.score",
    )
    validate_adapter_execution_mode(
        adapter,
        expected_execution_mode=run_cfg.execution_mode,
        phase="api.score",
    )
    validate_adapter_implementation(
        adapter,
        expected_implementation=run_cfg.implementation,
        phase="api.score",
    )
    validate_adapter_cuda_grad_precision(
        adapter,
        expected_implementation=run_cfg.implementation,
        expected_cuda_grad_precision=run_cfg.cuda_grad_precision,
        phase="api.score",
    )
    validate_adapter_msa_sampling(
        prepared,
        adapter,
        expected_msa_sampling=run_cfg.msa_sampling,
        expected_num_msa=run_cfg.num_msa,
        phase="api.score",
        check_layout=True,
    )

    if candidate is None:
        if prepared.design_space.vars:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.USAGE,
                    phase="api.score",
                    field="candidate",
                    impact="Standalone score requires an explicit DiscreteCandidate when editable variables exist.",
                    message=(
                        "Provide candidate=DiscreteCandidate(...) (or build_candidate_from_var_seqs); "
                        "score_candidate never reads continuous DesignVars."
                    ),
                )
            )
        active_candidate = build_fixed_candidate(prepared)
    else:
        active_candidate = candidate

    active_binder = MultistateBinder() if binder is None else binder
    if feature_strategy is None:
        from hallucination_lab.core.features import FeatureStrategy

        active_features: FeatureStrategyProtocol = FeatureStrategy(
            accelerate_ref_conformers=(getattr(adapter, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS)
        )
    else:
        active_features = feature_strategy

    effective_eval_seed = (
        eval_seed
        if eval_seed is not None
        else (run_cfg.eval_seed if run_cfg.eval_seed is not None else run_cfg.root_seed)
    )
    effective_aux = (
        run_cfg.return_aux_embeddings
        if return_aux_embeddings is None
        else bool(return_aux_embeddings)
    )

    from hallucination_lab.runtime import (  # noqa: PLC0415
        build_execution_summary,
        snapshot_fast_cuda_execution,
        summarize_fast_cuda_execution,
    )

    fast_cuda_start = snapshot_fast_cuda_execution(adapter)
    fwd_outputs: dict[StateId, StateForwardOutput] = {}
    cand_eval = evaluate_hard_candidate(
        prepared=prepared,
        candidate=active_candidate,
        eval_protocol=active_protocol,
        eval_loss_fn=eval_loss_fn,
        binder=active_binder,
        feature_strategy=active_features,
        adapter=adapter,
        commit_seq=0,
        source_step=0,
        eval_seed=effective_eval_seed,
        atom_map_cache=atom_map_cache,
        hard_eval_cache=hard_eval_cache,
        return_aux_embeddings=effective_aux,
        retain_distograms=retain_distograms,
        forward_outputs_out=fwd_outputs,
    )
    validate_candidate_eval(
        cand_eval,
        active_protocol,
        expected_alphabet_digest=prepared.design_space.alphabet_digest,
        expected_state_ids=prepared.state_statics.keys(),
        phase="api.score",
    )
    fast_cuda_exec = summarize_fast_cuda_execution(adapter, fast_cuda_start)
    exec_summary = build_execution_summary(
        precision_tier=run_cfg.precision_policy.tier,
        requested_implementation=str(run_cfg.implementation),
        execution_mode=run_cfg.execution_mode,
        adapter=adapter,
        fast_cuda_execution=fast_cuda_exec,
        requested_cuda_grad_precision=run_cfg.cuda_grad_precision,
    )
    score_payload: dict[str, Any] = {
        "eval_score": cand_eval.eval_score,
        "eval_terms": dict(cand_eval.eval_terms),
        "eval_direction": cand_eval.eval_direction,
        "eval_protocol_digest": cand_eval.eval_protocol_digest,
        "msa_sampling": run_cfg.msa_sampling,
        "msa_selection_digests": extract_msa_selection_digests(prepared),
        "seq_digest": cand_eval.candidate.seq_digest,
        "topology_digests": dict(cand_eval.topology_digests),
        "atom_map_digests": dict(cand_eval.atom_map_digests),
        "identity_digests": dict(cand_eval.identity_digests),
        "cache_hit": cand_eval.cache_hit,
        "execution": exec_summary,
    }
    if fast_cuda_exec is not None:
        score_payload["fast_cuda_execution"] = fast_cuda_exec

    receipt = Receipt(
        version=SCHEMA_VERSION,
        operation="score",
        request_id=_new_request_id("scr"),
        run_id=None,
        request_status=RequestStatus.DONE,
        run_status=None,
        payload=MappingProxyType(score_payload),
        error=None,
    )
    return ScoreCandidateResult(
        candidate_eval=cand_eval,
        eval_protocol=active_protocol,
        resolved_config=resolved_cfg,
        forward_outputs=MappingProxyType(fwd_outputs),
        receipt=receipt,
    )


def run_in_memory(
    problem: PreparedProblem | Any,
    *,
    schedule: ScheduleProtocol,
    opt_loss_fn: LossProtocol,
    optimizer: OptimizerProtocol,
    adapter: AF3AdapterProtocol,
    eval_loss_fn: LossProtocol | None = None,
    eval_protocol: EvalProtocol | None = None,
    config: RunConfig | Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
    representation: RepresentationProtocol | None = None,
    binder: MultistateBinderProtocol | None = None,
    feature_strategy: FeatureStrategyProtocol | None = None,
    backward: BackwardProtocol | None = None,
    hooks: LoopHooksProtocol | None = None,
    atom_map_cache: Any | None = None,
    hard_eval_cache: Any | None = None,
    initial_loop_state: LoopState | None = None,
    parent_history: Sequence[CandidateEval] = (),
    run_id: str | None = None,
) -> InMemoryRunResult:
    """Run closed-interval ``0..N`` hallucination optimization in memory.

    Memory and disk runs share core.engine.run_loop and results.ResultTracker.
    Only the hooks and storage differ.

    Loss direction semantics: ``opt_loss_fn`` MUST declare
    ``metadata.direction == "minimize"`` (rejected with ``CONTRACT`` before any
    model call otherwise; to maximize ``F``, pass an explicit ``-F`` wrapper
    marked ``"minimize"`` with explicit identity/params/terms). Pure-hard
    ``eval_loss_fn`` / ``EvalProtocol`` may independently return ``F`` with
    ``direction == "maximize"``. Custom optimizers receive exact raw gradients
    and retain full update freedom (no forced per-step-descent guard).

    Resume semantics: passing ``initial_loop_state`` strictly requires complete
    contiguous verified ``parent_history`` covering ``commit_seq = 0..k`` (an
    unchecked snapshot ``final_eval``/``best_eval`` is never accepted alone).
    """
    configure_deterministic_xla_flags()
    from hallucination_lab.core.backward import BackwardEngine
    from hallucination_lab.core.engine import (
        InMemoryHooks,
        run_loop,
        validate_opt_loss_for_optimization,
    )
    from hallucination_lab.core.loss import (
        validate_adapter_precision_policy,
        validate_loss_protocol,
    )
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.core.representation import SequenceRepresentation

    run_cfg, resolved_cfg = resolve_run_config(config, overrides=overrides)
    prepared = _ensure_prepared_problem(problem)
    validate_opt_loss_for_optimization(opt_loss_fn, phase="api.run")

    active_eval_loss = opt_loss_fn if eval_loss_fn is None else eval_loss_fn
    eval_meta = validate_loss_protocol(active_eval_loss)
    active_protocol = (
        run_cfg.build_eval_protocol(eval_meta) if eval_protocol is None else eval_protocol
    )
    if (
        active_protocol.precision_policy.policy_digest
        != run_cfg.precision_policy.policy_digest
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="api.run",
                field="eval_protocol.precision_policy",
                impact="Single-adapter run cannot execute conflicting optimization and evaluation precision policies.",
                message=(
                    f"eval_protocol.precision_policy ({active_protocol.precision_policy.policy_digest[:12]}) "
                    f"!= run precision_policy ({run_cfg.precision_policy.policy_digest[:12]})."
                ),
            )
        )
    from hallucination_lab.core.loss import (  # noqa: PLC0415
        validate_adapter_compute_backend,
        validate_adapter_cuda_grad_precision,
        validate_adapter_execution_mode,
        validate_adapter_implementation,
        validate_adapter_msa_sampling,
    )

    validate_adapter_precision_policy(
        adapter,
        run_cfg.precision_policy,
        phase="api.run",
    )
    validate_adapter_compute_backend(
        adapter,
        expected_compute_backend=run_cfg.compute_backend,
        phase="api.resume" if initial_loop_state is not None else "api.run",
        mismatch_code=ErrorCode.INTEGRITY if initial_loop_state is not None else ErrorCode.CONTRACT,
    )
    validate_adapter_execution_mode(
        adapter,
        expected_execution_mode=run_cfg.execution_mode,
        phase="api.resume" if initial_loop_state is not None else "api.run",
        mismatch_code=ErrorCode.INTEGRITY if initial_loop_state is not None else ErrorCode.CONTRACT,
    )
    validate_adapter_implementation(
        adapter,
        expected_implementation=run_cfg.implementation,
        phase="api.resume" if initial_loop_state is not None else "api.run",
        mismatch_code=ErrorCode.INTEGRITY if initial_loop_state is not None else ErrorCode.CONTRACT,
    )
    validate_adapter_cuda_grad_precision(
        adapter,
        expected_implementation=run_cfg.implementation,
        expected_cuda_grad_precision=run_cfg.cuda_grad_precision,
        phase="api.resume" if initial_loop_state is not None else "api.run",
        mismatch_code=ErrorCode.INTEGRITY if initial_loop_state is not None else ErrorCode.CONTRACT,
    )
    validate_adapter_msa_sampling(
        prepared,
        adapter,
        expected_msa_sampling=run_cfg.msa_sampling,
        expected_num_msa=run_cfg.num_msa,
        phase="api.resume" if initial_loop_state is not None else "api.run",
        mismatch_code=ErrorCode.INTEGRITY if initial_loop_state is not None else ErrorCode.CONTRACT,
        check_layout=True,
    )

    active_rep = (
        SequenceRepresentation(prepared.design_space)
        if representation is None
        else representation
    )
    active_binder = MultistateBinder() if binder is None else binder
    if feature_strategy is None:
        from hallucination_lab.core.features import FeatureStrategy, StepAtomMapCache

        active_features: FeatureStrategyProtocol = FeatureStrategy(
            accelerate_ref_conformers=(getattr(adapter, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS)
        )
        active_atom_cache = StepAtomMapCache() if atom_map_cache is None else atom_map_cache
    else:
        active_features = feature_strategy
        active_atom_cache = {} if atom_map_cache is None else atom_map_cache

    active_backward = BackwardEngine() if backward is None else backward
    active_hooks = InMemoryHooks() if hooks is None else hooks
    active_eval_cache = HardEvalDedupCache() if hard_eval_cache is None else hard_eval_cache
    effective_run_id = run_id or _new_request_id("run")

    from hallucination_lab.runtime import (  # noqa: PLC0415
        build_execution_summary,
        snapshot_fast_cuda_execution,
        summarize_fast_cuda_execution,
    )

    fast_cuda_start = snapshot_fast_cuda_execution(adapter)

    engine_result = run_loop(
        prepared=prepared,
        schedule=schedule,
        representation=active_rep,
        binder=active_binder,
        feature_strategy=active_features,
        adapter=adapter,
        opt_loss_fn=opt_loss_fn,
        eval_loss_fn=active_eval_loss,
        optimizer=optimizer,
        backward=active_backward,
        eval_protocol=active_protocol,
        precision_policy=run_cfg.precision_policy,
        root_seed=run_cfg.root_seed,
        eval_seed=run_cfg.eval_seed,
        hooks=active_hooks,
        vjp_mode=resolve_execution_plan(
            precision_tier=run_cfg.precision_policy.tier,
            execution_mode=run_cfg.execution_mode,
            implementation=run_cfg.implementation,
            explicit_compute_backend=run_cfg.compute_backend,
            explicit_precision_tier=bool(getattr(run_cfg, "_explicit_precision_policy", False)),
            explicit_implementation=bool(getattr(run_cfg, "_explicit_implementation", False)),
            cuda_grad_precision=run_cfg.cuda_grad_precision,
            num_states=len(prepared.state_statics),
            vjp_mode=run_cfg.vjp_mode,
        )["effective_vjp_mode"],
        atom_map_cache=active_atom_cache,
        hard_eval_cache=active_eval_cache,
        initial_loop_state=initial_loop_state,
        parent_history=parent_history,
        return_aux_embeddings=run_cfg.return_aux_embeddings,
        retain_distograms=run_cfg.retain_distograms,
    )

    tracker = ResultTracker(
        active_protocol,
        alphabet_digest=prepared.design_space.alphabet_digest,
        parent_history=parent_history,
        expected_parent_last_commit=(
            None if initial_loop_state is None else initial_loop_state.commit_seq
        ),
        expected_state_ids=prepared.state_statics.keys(),
        snapshot_final_eval=(
            None if initial_loop_state is None else initial_loop_state.final_eval
        ),
        snapshot_best_eval=(
            None if initial_loop_state is None else initial_loop_state.best_eval
        ),
    )
    start_idx = len(parent_history)
    for ev in engine_result.commit_history[start_idx:]:
        tracker.record_commit(ev)
    for opt_rec in engine_result.opt_history:
        tracker.record_opt_step(
            source_step=opt_rec.source_step,
            opt_loss=opt_rec.opt_loss,
            opt_terms=opt_rec.opt_terms,
            diff_status=opt_rec.grad_record.diff_status,
        )
    final_res_opt, best_res_opt, diag = tracker.build_results(
        engine_result.run_status,
        run_id=effective_run_id,
        has_pending_evals=False,
        expected_last_commit_seq=engine_result.final_loop_state.commit_seq,
    )
    if diag is not None or final_res_opt is None or best_res_opt is None:
        raise HallucinationLabError(
            diag
            or Diagnostic(
                code=ErrorCode.EXECUTION,
                phase="api.run",
                field="results",
                impact="Failed to finalize authoritative final/best results.",
                message="ResultTracker did not produce complete final and best results.",
            )
        )
    final_res, best_res = final_res_opt, best_res_opt
    assert final_res.commit_seq == engine_result.final_eval.commit_seq
    assert best_res.commit_seq == engine_result.best_eval.commit_seq

    fast_cuda_exec = summarize_fast_cuda_execution(adapter, fast_cuda_start)
    exec_summary = build_execution_summary(
        precision_tier=run_cfg.precision_policy.tier,
        requested_implementation=str(run_cfg.implementation),
        execution_mode=run_cfg.execution_mode,
        adapter=adapter,
        fast_cuda_execution=fast_cuda_exec,
        requested_cuda_grad_precision=run_cfg.cuda_grad_precision,
    )
    run_payload: dict[str, Any] = {
        "run_id": effective_run_id,
        "run_status": engine_result.run_status.value,
        "final_commit_seq": final_res.commit_seq,
        "best_commit_seq": best_res.commit_seq,
        "final_eval_score": final_res.candidate_eval.eval_score,
        "best_eval_score": best_res.candidate_eval.eval_score,
        "eval_protocol_digest": active_protocol.eval_protocol_digest,
        "config_digest": resolved_cfg.config_digest,
        "msa_sampling": run_cfg.msa_sampling,
        "msa_selection_digests": extract_msa_selection_digests(prepared),
        "num_commits": len(engine_result.commit_history),
        "num_opt_steps": len(engine_result.opt_history),
        "stop_reason": engine_result.stop_reason,
        "elapsed_seconds": engine_result.elapsed_seconds,
        "execution": exec_summary,
    }
    if fast_cuda_exec is not None:
        run_payload["fast_cuda_execution"] = fast_cuda_exec

    receipt = Receipt(
        version=SCHEMA_VERSION,
        operation="run" if initial_loop_state is None else "resume",
        request_id=_new_request_id("req"),
        run_id=effective_run_id,
        request_status=RequestStatus.DONE,
        run_status=engine_result.run_status,
        payload=MappingProxyType(run_payload),
        error=None,
    )
    return InMemoryRunResult(
        run_id=effective_run_id,
        run_status=engine_result.run_status,
        resolved_config=resolved_cfg,
        eval_protocol=active_protocol,
        engine_result=engine_result,
        final_result=final_res,
        best_result=best_res,
        final_eval=final_res.candidate_eval,
        best_eval=best_res.candidate_eval,
        commit_history=engine_result.commit_history,
        opt_history=engine_result.opt_history,
        receipt=receipt,
    )


# ===========================================================================
# Public request validation
# ===========================================================================

_CHECK_TARGETS = frozenset({"run", "score", "resume", "status", "checkpoint", "stop", "export", "batch"})

_ALLOWED_INPUT_KEYS: Mapping[str, frozenset[str]] = MappingProxyType({
    "run": frozenset({"output_dir", "config_path", "base_dir", "precision_tier", "implementation", "execution_mode", "cuda_grad_precision", "loss_impl", "eval_loss_impl", "optimizer_impl"}),
    "score": frozenset({"config_path", "candidate", "candidate_path", "base_dir", "precision_tier", "implementation", "execution_mode", "cuda_grad_precision", "loss_impl", "eval_loss_impl"}),
    "resume": frozenset({"output_dir", "snapshot_ref", "run_dir", "snapshot_id", "loss_impl", "eval_loss_impl", "optimizer_impl"}),
    "status": frozenset({"run_dir"}),
    "checkpoint": frozenset({"run_dir"}),
    "stop": frozenset({"run_dir"}),
    "export": frozenset({"run_dir", "output_dir", "format"}),
    "batch": frozenset({
        "output_dir",
        "batch_config_path",
        "config_path",
        "base_dir",
        "seeds",
        "resume_mode",
        "continue_on_error",
        "retry_failed",
        "precision_tier",
        "implementation",
        "execution_mode",
        "cuda_grad_precision",
        "loss_impl",
        "eval_loss_impl",
        "optimizer_impl",
        "loss_bindings",
        "eval_loss_bindings",
        "optimizer_bindings",
    }),
})

_BUILTIN_OPTIMIZER_LOCATORS: Mapping[str, str] = MappingProxyType({
    "hallucination_lab.sgd": "hallucination_lab.core.optimizer:SGDOptimizer",
    "hallucination_lab.adam": "hallucination_lab.core.optimizer:AdamOptimizer",
})


def _usage_err(field: str, message: str, *, phase: str = "api.usage") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.USAGE,
            phase=phase,
            field=field,
            impact="Invalid request structure or arguments.",
            message=message,
        )
    )


def _config_err(field: str, message: str, *, phase: str = "api.config") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONFIG,
            phase=phase,
            field=field,
            impact="Invalid configuration value.",
            message=message,
        )
    )


def _contract_err(field: str, message: str, *, phase: str = "api.contract") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONTRACT,
            phase=phase,
            field=field,
            impact="Contract or extension declaration requirement violated.",
            message=message,
        )
    )


def _integrity_err(field: str, message: str, *, phase: str = "api.integrity") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.INTEGRITY,
            phase=phase,
            field=field,
            impact="Stored manifest, snapshot, or identity failed integrity verification.",
            message=message,
        )
    )


def _thaw_api(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _thaw_api(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_thaw_api(v) for v in value]
    return value


def _strict_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def _path_usage_error_message(field: str, err_kind: str) -> str:
    if err_kind == "type":
        return f"Path argument {field!r} must be a str or PathLike."
    if err_kind == "empty":
        return f"Path argument {field!r} must be a non-empty path."
    if err_kind == "nul":
        return f"Path argument {field!r} must not contain NUL bytes."
    return f"Path argument {field!r} contains characters not representable as a filesystem path."


def _validate_path_arg(val: Any, field: str, *, allow_none: bool = False) -> Path | None:
    if val is None:
        if allow_none:
            return None
        raise _usage_err(field, f"Required path argument {field!r} is missing.")
    raw, err_kind = validate_path_value(val)
    if err_kind is not None or raw is None:
        raise _usage_err(field, _path_usage_error_message(field, err_kind or "type"))
    return Path(raw)


def _coerce_extension_ref(val: Any, field: str) -> ExtensionRef:
    if isinstance(val, ExtensionRef):
        return val
    if isinstance(val, str):
        try:
            return ExtensionRef(val)
        except ValueError as exc:
            raise _usage_err(
                field,
                f"Invalid extension locator syntax for {field!r}; expected 'pkg.mod:attr'.",
            ) from exc
    raise _usage_err(field, f"Extension locator {field!r} must be an ExtensionRef or 'pkg.mod:attr' string.")


def _check_path_arg_usage(
    val: Any,
    field: str,
    errs: list[tuple[str, str]],
    *,
    allow_none: bool = False,
) -> None:
    """Validate a path argument at Stage 1 USAGE via shared contracts.validate_path_value."""
    if val is None:
        if allow_none:
            return
        errs.append((field, f"Required path argument {field!r} is missing."))
        return
    raw, err_kind = validate_path_value(val)
    if err_kind is not None or raw is None:
        errs.append((field, _path_usage_error_message(field, err_kind or "type")))
        return


def _check_extension_declarations_usage(
    target_op: str,
    inputs: Mapping[str, Any],
    extensions: ExtensionBindings | None,
    errs: list[tuple[str, str]],
    *,
    check_extensions_type: bool = True,
) -> None:
    """Validate request-intrinsic extension declarations & same-role conflicts at Stage 1 USAGE."""
    if check_extensions_type and extensions is not None and not isinstance(extensions, ExtensionBindings):
        errs.append((
            "extensions",
            f"extensions must be ExtensionBindings or None, got {type(extensions).__name__}.",
        ))

    if target_op in ("run", "resume", "batch"):
        role_pairs: tuple[tuple[str, str], ...] = (
            ("eval_loss", "eval_loss_impl"),
            ("opt_loss", "loss_impl"),
            ("optimizer", "optimizer_impl"),
        )
    elif target_op == "score":
        role_pairs = (
            ("eval_loss", "eval_loss_impl"),
            ("opt_loss", "loss_impl"),
        )
    else:
        role_pairs = ()

    valid_bindings = extensions if isinstance(extensions, ExtensionBindings) else None
    for role, input_key in role_pairs:
        i_val = inputs.get(input_key)
        i_ref: ExtensionRef | None = None
        if i_val is not None:
            try:
                i_ref = _coerce_extension_ref(i_val, f"inputs.{input_key}")
            except HallucinationLabError as exc:
                errs.append((exc.diagnostic.field or f"inputs.{input_key}", exc.diagnostic.message))

        b_val = getattr(valid_bindings, role, None) if valid_bindings is not None else None
        b_ref: ExtensionRef | None = None
        b_syntax_err = False
        if isinstance(b_val, ExtensionRef):
            b_ref = b_val
        elif isinstance(b_val, str):
            try:
                b_ref = _coerce_extension_ref(b_val, f"extensions.{role}")
            except HallucinationLabError as exc:
                b_syntax_err = True
                errs.append((exc.diagnostic.field or f"extensions.{role}", exc.diagnostic.message))

        if b_val is not None and i_ref is not None and not b_syntax_err:
            b_spec = b_ref.spec if b_ref is not None else None
            if b_spec != i_ref.spec:
                errs.append((
                    f"inputs.{input_key}",
                    f"Conflicting extension providers supplied for {role!r} via both extensions and inputs.{input_key}.",
                ))


def _make_usage_diag(field: str, message: str, *, phase: str = "usage") -> Diagnostic:
    return Diagnostic(
        code=ErrorCode.USAGE,
        phase=phase,
        field=field,
        impact="Invalid request structure or arguments; operation was not executed.",
        message=message,
    )


def _merge_request_tier_and_mode_overrides(
    inputs: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Merge validated ``inputs.precision_tier`` / ``inputs.implementation`` / ``inputs.execution_mode`` / ``inputs.cuda_grad_precision`` into overrides."""
    pt = inputs.get("precision_tier")
    impl = inputs.get("implementation")
    em = inputs.get("execution_mode")
    cgp = inputs.get("cuda_grad_precision")
    if pt is None and impl is None and em is None and cgp is None:
        return dict(overrides) if len(overrides) > 0 else None
    merged: dict[str, Any] = _thaw_api(overrides) if len(overrides) > 0 else {}
    if pt is not None:
        p_sec = dict(merged.get("precision", {})) if isinstance(merged.get("precision"), Mapping) else {}
        p_sec["tier"] = pt
        merged["precision"] = p_sec
    if impl is not None or em is not None or cgp is not None:
        m_sec = dict(merged.get("model", {})) if isinstance(merged.get("model"), Mapping) else {}
        if impl is not None:
            m_sec["implementation"] = impl
        if em is not None:
            m_sec["execution_mode"] = em
        if cgp is not None:
            m_sec["cuda_grad_precision"] = cgp
        merged["model"] = m_sec
    return merged


def _resolve_run_request(
    request: Request,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
    adapter: AF3AdapterProtocol | None,
    *,
    phase: str,
) -> ResolvedConfig:
    """Use identical config precedence and read checks for check --operation run and run."""
    eff_overrides = _merge_request_tier_and_mode_overrides(inputs, overrides)
    resolved = resolve_config(
        config_path=inputs.get("config_path"),
        config=config if inputs.get("config_path") is None else None,
        overrides=eff_overrides,
        base_dir=inputs.get("base_dir"),
        operation="run",
        request_version=request.version,
        _pre_merged_read_hook=_make_pre_merged_read_hook(check_weights_path=adapter is None),
        _extra_merged_check_hook=_make_extra_merged_check_hook(require_default_af3=adapter is None),
    )
    # Report missing inputs before precision errors, without loading weights.
    if adapter is None:
        _load_or_validate_adapter(
            resolved_config=resolved,
            adapter=None,
            load_weights=False,
            phase=phase,
            precheck_problem_reads=True,
        )
    return resolved


def _notify_prepared_shape(
    callback: Callable[[int, int], None] | None,
    prepared: PreparedProblem,
    resolved: ResolvedConfig,
) -> None:
    """A batch can release unused scratch space once the real token buckets are known."""
    if callback is None:
        return
    from hallucination_lab._batch import extract_schedule_max_recycles

    max_tokens = max((int(state.token_bucket) for state in prepared.state_statics.values()), default=0)
    callback(max_tokens, extract_schedule_max_recycles(resolved.effective))


def _validate_request_version(request: Request) -> None:
    """Validate Request.version == SCHEMA_VERSION via shared config helper."""
    validate_request_version(request.version, field="version", phase="config.version")


def _precheck_declared_top_level_reads(target_op: str, inputs: Mapping[str, Any]) -> None:
    """Validate all declared top-level source input paths in lexicographic field-path order."""
    checks: list[tuple[str, Any, bool, bool, str]] = []
    if target_op == "run":
        if inputs.get("config_path") is not None:
            checks.append(("inputs.config_path", inputs["config_path"], False, False, "read.config"))
    elif target_op == "score":
        if inputs.get("candidate_path") is not None:
            checks.append(("inputs.candidate_path", inputs["candidate_path"], False, False, "read.candidate"))
        if inputs.get("config_path") is not None:
            checks.append(("inputs.config_path", inputs["config_path"], False, False, "read.config"))
    elif target_op in ("status", "checkpoint", "stop", "export"):
        if inputs.get("run_dir") is not None:
            checks.append(("inputs.run_dir", inputs["run_dir"], True, False, "read.run_dir"))
    elif target_op == "resume":
        if inputs.get("snapshot_ref") is not None:
            checks.append(("inputs.snapshot_ref", inputs["snapshot_ref"], False, True, "read.snapshot"))
        elif inputs.get("run_dir") is not None:
            checks.append(("inputs.run_dir", inputs["run_dir"], True, False, "read.run_dir"))
    elif target_op == "batch":
        if inputs.get("batch_config_path") is not None:
            checks.append(("inputs.batch_config_path", inputs["batch_config_path"], False, False, "read.batch_config"))
        if inputs.get("config_path") is not None:
            checks.append(("inputs.config_path", inputs["config_path"], False, False, "read.config"))

    for field_path, raw_path, expect_dir, allow_dir_or_file, phase in sorted(checks, key=lambda item: item[0]):
        check_path_readable(
            raw_path,
            field=field_path,
            expect_dir=expect_dir,
            allow_dir_or_file=allow_dir_or_file,
            phase=phase,
        )


def _collect_operation_input_usage_errors(
    target_op: str,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
    *,
    is_check: bool = False,
    extensions: ExtensionBindings | None = None,
    config_is_mapping: bool = True,
    overrides_is_mapping: bool = True,
    check_extensions_type: bool = True,
) -> list[tuple[str, Diagnostic]]:
    """Collect all Stage 1 USAGE errors as ``(sort_key, Diagnostic)`` without raising."""
    # Unknown string keys sort by internal ``inputs.<k>`` while exposing safe display field ``inputs``.
    keyed_errs: list[tuple[str, Diagnostic]] = []
    errs: list[tuple[str, str]] = []

    allowed_keys = set(_ALLOWED_INPUT_KEYS[target_op])
    if is_check:
        allowed_keys.add("target_operation")
    has_non_str_key = False
    unknown_str_keys: list[str] = []
    for k in inputs.keys():
        if not isinstance(k, str):
            has_non_str_key = True
        elif k not in allowed_keys:
            unknown_str_keys.append(k)
    if has_non_str_key:
        # Parent inputs type error; never call repr()/str() on arbitrary non-string key objects.
        keyed_errs.append(("inputs", _make_usage_diag("inputs", "Request.inputs keys must be strings.")))
    for k in sorted(unknown_str_keys):
        keyed_errs.append((
            f"inputs.{k}",
            _make_usage_diag("inputs", f"Unsupported input field for operation {target_op!r}."),
        ))

    allows_cfg = target_op in ("run", "score", "batch")
    if not allows_cfg:
        if config_is_mapping and len(config) > 0:
            errs.append(("config", f"Field 'config' is not applicable to operation {target_op!r} and must be omitted."))
        if overrides_is_mapping and len(overrides) > 0:
            errs.append(("overrides", f"Field 'overrides' is not applicable to operation {target_op!r} and must be omitted."))

    if allows_cfg:
        raw_pt = inputs.get("precision_tier")
        if raw_pt is not None:
            if not isinstance(raw_pt, str) or raw_pt not in VALID_PRECISION_TIERS:
                errs.append((
                    "inputs.precision_tier",
                    f"inputs.precision_tier must be one of {sorted(VALID_PRECISION_TIERS)}.",
                ))
            elif overrides_is_mapping and "precision" in overrides:
                ov_p = overrides.get("precision")
                if not isinstance(ov_p, Mapping) or "tier" in ov_p:
                    errs.append((
                        "inputs.precision_tier",
                        "Conflicting precision tier specification: provide either inputs.precision_tier (--precision) or overrides precision.tier, not both.",
                    ))
        raw_impl = inputs.get("implementation")
        if raw_impl is not None:
            if not isinstance(raw_impl, str) or raw_impl not in VALID_IMPLEMENTATIONS:
                errs.append((
                    "inputs.implementation",
                    f"inputs.implementation must be one of {sorted(VALID_IMPLEMENTATIONS)}.",
                ))
            else:
                if overrides_is_mapping and "model" in overrides:
                    ov_m = overrides.get("model")
                    if not isinstance(ov_m, Mapping) or "implementation" in ov_m:
                        errs.append((
                            "inputs.implementation",
                            "Conflicting implementation specification: provide either inputs.implementation (--implementation) or overrides model.implementation, not both.",
                        ))
                if isinstance(raw_pt, str) and raw_pt in VALID_PRECISION_TIERS:
                    if tier_for_implementation(raw_impl) != raw_pt:
                        errs.append((
                            "inputs.implementation",
                            f"Conflicting inputs.precision_tier={raw_pt!r} and inputs.implementation={raw_impl!r}.",
                        ))
                elif overrides_is_mapping and isinstance(overrides.get("precision"), Mapping):
                    ov_tier = overrides["precision"].get("tier")
                    if isinstance(ov_tier, str) and ov_tier in VALID_PRECISION_TIERS and tier_for_implementation(raw_impl) != ov_tier:
                        errs.append((
                            "inputs.implementation",
                            f"Conflicting overrides precision.tier={ov_tier!r} and inputs.implementation={raw_impl!r}.",
                        ))
        raw_em = inputs.get("execution_mode")
        if raw_em is not None:
            if not isinstance(raw_em, str) or raw_em not in VALID_EXECUTION_MODES:
                errs.append((
                    "inputs.execution_mode",
                    f"inputs.execution_mode must be one of {sorted(VALID_EXECUTION_MODES)}.",
                ))
            elif overrides_is_mapping and "model" in overrides:
                ov_m = overrides.get("model")
                if not isinstance(ov_m, Mapping) or "execution_mode" in ov_m:
                    errs.append((
                        "inputs.execution_mode",
                        "Conflicting execution mode specification: provide either inputs.execution_mode (--execution-mode) or overrides model.execution_mode, not both.",
                    ))
        raw_cgp = inputs.get("cuda_grad_precision")
        if raw_cgp is not None:
            if not isinstance(raw_cgp, str) or raw_cgp not in VALID_CUDA_GRAD_PRECISIONS:
                errs.append((
                    "inputs.cuda_grad_precision",
                    f"inputs.cuda_grad_precision must be one of {sorted(VALID_CUDA_GRAD_PRECISIONS)}.",
                ))
            elif overrides_is_mapping and "model" in overrides:
                ov_m = overrides.get("model")
                if not isinstance(ov_m, Mapping) or "cuda_grad_precision" in ov_m:
                    errs.append((
                        "inputs.cuda_grad_precision",
                        "Conflicting CUDA grad precision specification: provide either inputs.cuda_grad_precision (--cuda-grad-precision) or overrides model.cuda_grad_precision, not both.",
                    ))

    if target_op in ("status", "checkpoint", "stop"):
        _check_path_arg_usage(inputs.get("run_dir"), "inputs.run_dir", errs)
    elif target_op == "export":
        _check_path_arg_usage(inputs.get("output_dir"), "inputs.output_dir", errs, allow_none=is_check)
        _check_path_arg_usage(inputs.get("run_dir"), "inputs.run_dir", errs)
        # Note: invalid format value is deliberately rejected in CONFIG stage (after READ).
    elif target_op == "run":
        if "base_dir" in inputs and inputs["base_dir"] is not None:
            _check_path_arg_usage(inputs["base_dir"], "inputs.base_dir", errs)
        if "config_path" in inputs and inputs["config_path"] is not None:
            _check_path_arg_usage(inputs["config_path"], "inputs.config_path", errs)
        _check_path_arg_usage(inputs.get("output_dir"), "inputs.output_dir", errs, allow_none=is_check)
        has_path = inputs.get("config_path") is not None
        if config_is_mapping:
            has_map = len(config) > 0
            if has_path and has_map:
                errs.append(("config", "Provide at most one base configuration source (config_path or config, not both)."))
            if not has_path and not has_map:
                errs.append(("config", "Operation 'run' requires either inputs.config_path or Request.config."))
    elif target_op == "score":
        if "base_dir" in inputs and inputs["base_dir"] is not None:
            _check_path_arg_usage(inputs["base_dir"], "inputs.base_dir", errs)
        has_cand = inputs.get("candidate") is not None
        has_cand_path = inputs.get("candidate_path") is not None
        if has_cand and has_cand_path:
            errs.append(("inputs.candidate", "Provide at most one of inputs.candidate or inputs.candidate_path."))
        if has_cand_path:
            _check_path_arg_usage(inputs["candidate_path"], "inputs.candidate_path", errs)
        if "config_path" in inputs and inputs["config_path"] is not None:
            _check_path_arg_usage(inputs["config_path"], "inputs.config_path", errs)
        has_path = inputs.get("config_path") is not None
        if config_is_mapping:
            has_map = len(config) > 0
            if has_path and has_map:
                errs.append(("config", "Provide at most one base configuration source (config_path or config, not both)."))
            if not has_path and not has_map:
                errs.append(("config", "Operation 'score' requires either inputs.config_path or Request.config."))
    elif target_op == "resume":
        _check_path_arg_usage(inputs.get("output_dir"), "inputs.output_dir", errs, allow_none=is_check)
        has_snap_ref = inputs.get("snapshot_ref") is not None
        has_run_dir = inputs.get("run_dir") is not None
        has_snap_id = inputs.get("snapshot_id") is not None
        if has_snap_ref and (has_run_dir or has_snap_id):
            errs.append((
                "inputs.snapshot_ref",
                "Provide either inputs.snapshot_ref OR (inputs.run_dir + inputs.snapshot_id), not both.",
            ))
        elif not has_snap_ref and not (has_run_dir and has_snap_id):
            errs.append((
                "inputs.snapshot_ref",
                "Operation 'resume' requires inputs.snapshot_ref or both inputs.run_dir and inputs.snapshot_id.",
            ))
        if has_snap_ref:
            _check_path_arg_usage(inputs["snapshot_ref"], "inputs.snapshot_ref", errs)
        if has_run_dir:
            _check_path_arg_usage(inputs["run_dir"], "inputs.run_dir", errs)
        if has_snap_id:
            sid = inputs.get("snapshot_id")
            if not isinstance(sid, str):
                errs.append(("inputs.snapshot_id", "inputs.snapshot_id must be a non-empty string."))
            else:
                _, sid_err = validate_path_value(sid)
                if sid_err == "empty":
                    errs.append(("inputs.snapshot_id", "inputs.snapshot_id must be a non-empty string."))
                elif sid_err == "nul":
                    errs.append(("inputs.snapshot_id", "inputs.snapshot_id must not contain NUL bytes."))
                elif sid_err is not None:
                    errs.append((
                        "inputs.snapshot_id",
                        "inputs.snapshot_id contains characters not representable as a filesystem path.",
                    ))
    elif target_op == "batch":
        if "base_dir" in inputs and inputs["base_dir"] is not None:
            _check_path_arg_usage(inputs["base_dir"], "inputs.base_dir", errs)
        if "batch_config_path" in inputs and inputs["batch_config_path"] is not None:
            _check_path_arg_usage(inputs["batch_config_path"], "inputs.batch_config_path", errs)
        if "config_path" in inputs and inputs["config_path"] is not None:
            _check_path_arg_usage(inputs["config_path"], "inputs.config_path", errs)
        _check_path_arg_usage(inputs.get("output_dir"), "inputs.output_dir", errs, allow_none=is_check)
        has_bpath = inputs.get("batch_config_path") is not None
        has_cpath = inputs.get("config_path") is not None
        has_seeds = inputs.get("seeds") is not None
        has_cmap = config_is_mapping and len(config) > 0
        raw_rm = inputs.get("resume_mode")
        if raw_rm is not None:
            if not isinstance(raw_rm, str) or raw_rm not in ("fresh", "auto", "skip_completed"):
                errs.append(("inputs.resume_mode", "inputs.resume_mode must be one of ['auto', 'fresh', 'skip_completed']."))
        for bflag in ("continue_on_error", "retry_failed"):
            bv = inputs.get(bflag)
            if bv is not None and not isinstance(bv, bool):
                if not (isinstance(bv, str) and bv.strip().lower() in ("true", "false", "1", "0", "yes", "no")):
                    errs.append((f"inputs.{bflag}", f"inputs.{bflag} must be a boolean ('true' or 'false')."))
        if has_bpath and has_cpath:
            errs.append(("inputs.batch_config_path", "Provide either inputs.batch_config_path or inputs.config_path, not both."))
        if has_bpath and has_cmap:
            errs.append(("config", "Provide either inputs.batch_config_path or Request.config, not both."))
        if has_cpath and has_cmap:
            errs.append(("config", "Provide at most one base configuration source (config_path or config, not both)."))
        if has_bpath and has_seeds:
            errs.append(("inputs.seeds", "inputs.seeds cannot be combined with inputs.batch_config_path."))
        if has_cpath and not has_seeds:
            errs.append(("inputs.seeds", "Using inputs.config_path with operation 'batch' requires inputs.seeds."))
        if has_seeds:
            from hallucination_lab._batch import parse_seeds_arg  # noqa: PLC0415

            try:
                parse_seeds_arg(inputs["seeds"], field="inputs.seeds")
            except HallucinationLabError as exc:
                errs.append((exc.diagnostic.field or "inputs.seeds", exc.diagnostic.message))
        for bm_key in ("loss_bindings", "eval_loss_bindings", "optimizer_bindings"):
            if inputs.get(bm_key) is not None:
                from hallucination_lab._batch import _normalize_cli_binding_map  # noqa: PLC0415

                try:
                    _normalize_cli_binding_map(inputs[bm_key], f"inputs.{bm_key}")
                except HallucinationLabError as exc:
                    errs.append((exc.diagnostic.field or f"inputs.{bm_key}", exc.diagnostic.message))
        is_resume_only = raw_rm in ("auto", "skip_completed") and not (has_bpath or has_cpath or has_cmap or has_seeds)
        if not is_resume_only and not has_bpath and not (has_cmap and ("tasks" in config or has_seeds)) and not (has_cpath and has_seeds):
            errs.append((
                "inputs",
                "Operation 'batch' requires inputs.batch_config_path, Request.config with 'tasks', "
                "(inputs.config_path / Request.config) + inputs.seeds, or existing batch output_dir with resume_mode='auto'|'skip_completed'.",
            ))

    _check_extension_declarations_usage(
        target_op,
        inputs,
        extensions,
        errs,
        check_extensions_type=check_extensions_type,
    )

    for fld, msg in errs:
        keyed_errs.append((fld, _make_usage_diag(fld, msg)))
    keyed_errs.sort(key=lambda item: (item[0], item[1].field or "", item[1].message))
    return keyed_errs


def collect_request_usage_errors(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    expected_operation: str | None = None,
) -> list[tuple[str, Diagnostic]]:
    """Return all Stage 1 USAGE errors as sorted ``(sort_key, safe_diagnostic)`` without raising.

    Shared by execute and the CLI. Collects independent input errors without
    early-returning on unrelated container errors, never fabricates dependent errors for
    uninspectable containers (non-Request, non-Mapping inputs, invalid/mismatched operation,
    invalid check target_operation), never inspects/echoes keys or values inside ``request.config``
    or ``request.overrides``, performs zero filesystem I/O, and imports zero scientific libraries.
    """
    errs: list[tuple[str, Diagnostic]] = []
    if extensions is not None and not isinstance(extensions, ExtensionBindings):
        errs.append((
            "extensions",
            _make_usage_diag(
                "extensions",
                f"extensions must be ExtensionBindings or None, got {type(extensions).__name__}.",
            ),
        ))
    if not isinstance(request, Request):
        errs.append((
            "request",
            _make_usage_diag("request", f"Expected Request instance, got {type(request).__name__}."),
        ))
        errs.sort(key=lambda item: (item[0], item[1].field or "", item[1].message))
        return errs

    config_is_mapping = isinstance(request.config, Mapping)
    inputs_is_mapping = isinstance(request.inputs, Mapping)
    overrides_is_mapping = isinstance(request.overrides, Mapping)

    if not config_is_mapping:
        errs.append(("config", _make_usage_diag("config", "Request.config must be a Mapping.")))
    if not inputs_is_mapping:
        errs.append(("inputs", _make_usage_diag("inputs", "Request.inputs must be a Mapping.")))

    op = request.operation
    op_usable = True
    if not isinstance(op, str) or op not in VALID_OPERATION_SET:
        op_usable = False
        errs.append(("operation", _make_usage_diag("operation", "Unsupported or invalid operation name.")))
    elif expected_operation is not None and op != expected_operation:
        op_usable = False
        errs.append((
            "operation",
            _make_usage_diag(
                "operation",
                f"Request.operation {op!r} does not match entrypoint {expected_operation!r}.",
            ),
        ))

    if not overrides_is_mapping:
        errs.append(("overrides", _make_usage_diag("overrides", "Request.overrides must be a Mapping.")))

    if op_usable:
        if inputs_is_mapping:
            if op == "check":
                target_op = request.inputs.get("target_operation")
                if not isinstance(target_op, str) or target_op not in _CHECK_TARGETS:
                    if any(not isinstance(k, str) for k in request.inputs.keys()):
                        errs.append(("inputs", _make_usage_diag("inputs", "Request.inputs keys must be strings.")))
                    errs.append((
                        "inputs.target_operation",
                        _make_usage_diag(
                            "inputs.target_operation",
                            f"check requires inputs.target_operation in {sorted(_CHECK_TARGETS)}.",
                        ),
                    ))
                else:
                    errs.extend(
                        _collect_operation_input_usage_errors(
                            target_op,
                            request.inputs,
                            request.config if config_is_mapping else {},
                            request.overrides if overrides_is_mapping else {},
                            is_check=True,
                            extensions=extensions,
                            config_is_mapping=config_is_mapping,
                            overrides_is_mapping=overrides_is_mapping,
                            check_extensions_type=False,
                        )
                    )
            else:
                errs.extend(
                    _collect_operation_input_usage_errors(
                        op,
                        request.inputs,
                        request.config if config_is_mapping else {},
                        request.overrides if overrides_is_mapping else {},
                        is_check=False,
                        extensions=extensions,
                        config_is_mapping=config_is_mapping,
                        overrides_is_mapping=overrides_is_mapping,
                        check_extensions_type=False,
                    )
                )
        elif op not in ("run", "score", "check", "batch"):
            if config_is_mapping and len(request.config) > 0:
                errs.append((
                    "config",
                    _make_usage_diag(
                        "config",
                        f"Field 'config' is not applicable to operation {op!r} and must be omitted.",
                    ),
                ))
            if overrides_is_mapping and len(request.overrides) > 0:
                errs.append((
                    "overrides",
                    _make_usage_diag(
                        "overrides",
                        f"Field 'overrides' is not applicable to operation {op!r} and must be omitted.",
                    ),
                ))
    elif inputs_is_mapping:
        if any(not isinstance(k, str) for k in request.inputs.keys()):
            errs.append(("inputs", _make_usage_diag("inputs", "Request.inputs keys must be strings.")))

    errs.sort(key=lambda item: (item[0], item[1].field or "", item[1].message))
    return errs


def _validate_request_stage1(
    request: Any,
    *,
    expected_operation: str | None = None,
    extensions: ExtensionBindings | None = None,
) -> tuple[str, Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    """Enforce unified Stage 1 USAGE validation via ``collect_request_usage_errors``."""
    errs = collect_request_usage_errors(
        request,
        extensions=extensions,
        expected_operation=expected_operation,
    )
    if errs:
        raise HallucinationLabError(errs[0][1])
    assert isinstance(request, Request)
    return request.operation, request.inputs, request.config, request.overrides


def _wrap_receipt_error(
    *,
    operation: str,
    request_id: str,
    exc: BaseException,
    run_id: str | None = None,
    run_status: RunStatus | None = None,
) -> HallucinationLabError:
    """Attach a sanitized structured error Receipt (preserving private __cause__ on Python raise)."""
    safe_op = operation if (isinstance(operation, str) and operation in VALID_OPERATION_SET) else "execute"
    if isinstance(exc, HallucinationLabError):
        trusted = is_trusted_m4_exception(exc)
        eff_run_id = run_id
        if eff_run_id is None and trusted:
            if exc.receipt is not None and isinstance(exc.receipt.run_id, str) and exc.receipt.run_id:
                eff_run_id = exc.receipt.run_id
            elif isinstance(exc.diagnostic.related_ids.get("run_id"), str):
                eff_run_id = exc.diagnostic.related_ids.get("run_id")
        safe_diag = sanitize_public_diagnostic(
            exc.diagnostic,
            source_trusted=trusted,
            default_phase=f"api.{safe_op}",
            field_projector=safe_schema_location,
            known_run_id=eff_run_id,
        )
        eff_run_status = run_status
        if eff_run_status is None and trusted and exc.receipt is not None:
            eff_run_status = exc.receipt.run_status
        err_receipt = Receipt(
            version=SCHEMA_VERSION,
            operation=safe_op,
            request_id=request_id,
            run_id=eff_run_id,
            request_status=RequestStatus.FAILED,
            run_status=eff_run_status,
            payload=None,
            error=safe_diag,
        )
        wrapped = HallucinationLabError(safe_diag, receipt=err_receipt)
        wrapped._hl_sanitized = True  # type: ignore[attr-defined]
        return wrapped

    diag = Diagnostic(
        code=ErrorCode.INTERNAL,
        phase=f"api.{safe_op}",
        field=None,
        impact="Unexpected internal error prevented completing the request.",
        message=f"Unexpected internal failure: {type(exc).__name__}.",
        related_ids={} if run_id is None else {"run_id": run_id},
    )
    err_receipt = Receipt(
        version=SCHEMA_VERSION,
        operation=safe_op,
        request_id=request_id,
        run_id=run_id,
        request_status=RequestStatus.FAILED,
        run_status=run_status,
        payload=None,
        error=diag,
    )
    wrapped = HallucinationLabError(diag, receipt=err_receipt)
    wrapped._hl_sanitized = True  # type: ignore[attr-defined]
    return wrapped


# ---------------------------------------------------------------------------
# Explicit Local Extension Resolution & Strict Verification
# ---------------------------------------------------------------------------

def _merge_extension_provider(
    *,
    role: Literal["opt_loss", "eval_loss", "optimizer"],
    bindings: ExtensionBindings | None,
    inputs: Mapping[str, Any],
    input_key: str,
) -> Any:
    """Merge Python ``ExtensionBindings`` with ``inputs[input_key]`` (rejecting conflicts)."""
    if bindings is not None and not isinstance(bindings, ExtensionBindings):
        raise _usage_err("extensions", f"extensions must be ExtensionBindings or None, got {type(bindings).__name__}.")
    b_val = getattr(bindings, role, None) if bindings is not None else None
    i_val = inputs.get(input_key)
    if i_val is not None:
        i_ref = _coerce_extension_ref(i_val, f"inputs.{input_key}")
    else:
        i_ref = None

    b_coerced: Any = b_val
    if isinstance(b_val, str):
        b_coerced = _coerce_extension_ref(b_val, f"extensions.{role}")

    if b_coerced is not None and i_ref is not None:
        if isinstance(b_coerced, ExtensionRef) and b_coerced.spec == i_ref.spec:
            return i_ref
        raise _usage_err(
            f"inputs.{input_key}",
            f"Conflicting extension providers supplied for {role!r} via both extensions and inputs.{input_key}.",
        )
    if b_coerced is not None:
        return b_coerced
    return i_ref


def _find_independent_module_spec(
    name: str,
    search_path: list[str] | None,
) -> Any:
    """Resolve a module spec along normal local lookup paths without consulting sys.modules."""
    import importlib.machinery  # noqa: PLC0415

    try:
        spec = importlib.machinery.PathFinder.find_spec(name, search_path)
    except Exception:
        spec = None
    if spec is not None:
        return spec

    for finder in sys.meta_path:
        if finder is importlib.machinery.PathFinder:
            continue
        find_spec = getattr(finder, "find_spec", None)
        if not callable(find_spec):
            continue
        try:
            spec = find_spec(name, search_path, None)
        except TypeError:
            try:
                spec = find_spec(name, search_path)
            except Exception:
                spec = None
        except Exception:
            spec = None
        if spec is not None:
            return spec
    return None


def _specs_match_independent_origin(
    found_spec: Any,
    loaded_spec: Any,
    *,
    allow_namespace: bool,
) -> bool:
    """Verify that a loaded ModuleSpec matches an independently discovered spec on local paths."""
    import importlib.machinery  # noqa: PLC0415

    if found_spec is None or loaded_spec is None:
        return False
    if getattr(found_spec, "name", None) != getattr(loaded_spec, "name", None):
        return False
    found_origin = getattr(found_spec, "origin", None)
    loaded_origin = getattr(loaded_spec, "origin", None)

    if found_origin is None or found_origin == "namespace":
        if not allow_namespace:
            return False
        if loaded_origin not in (None, "namespace"):
            return False
        found_locs = getattr(found_spec, "submodule_search_locations", None)
        if found_locs is None:
            return False
        found_loc_list = [str(p) for p in found_locs]
        if not found_loc_list:
            return False
        loaded_locs = getattr(loaded_spec, "submodule_search_locations", None)
        if loaded_locs is not None:
            try:
                f_set = {Path(p).resolve() for p in found_loc_list}
                l_set = {Path(str(p)).resolve() for p in loaded_locs}
            except OSError:
                return False
            if not l_set or not (f_set & l_set):
                return False
        return True

    if found_origin in ("built-in", "frozen"):
        return (
            loaded_origin == found_origin
            and getattr(found_spec, "loader", None) is not None
            and getattr(loaded_spec, "loader", None) is not None
        )

    if not isinstance(found_origin, str) or not found_origin:
        return False
    if not isinstance(loaded_origin, str) or loaded_origin in ("", "built-in", "frozen", "namespace"):
        return False
    found_loader = getattr(found_spec, "loader", None)
    loaded_loader = getattr(loaded_spec, "loader", None)
    if found_loader is None or loaded_loader is None:
        return False
    try:
        p_found = Path(found_origin).resolve()
        p_loaded = Path(loaded_origin).resolve()
    except OSError:
        return False
    if p_found != p_loaded:
        return False
    file_loaders = (
        importlib.machinery.SourceFileLoader,
        importlib.machinery.SourcelessFileLoader,
        importlib.machinery.ExtensionFileLoader,
    )
    if isinstance(found_loader, file_loaders) and not p_found.is_file():
        return False
    return True


def _is_module_cross_process_locatable(module_name: str, mod: Any) -> bool:
    """Return True iff ``module_name`` resolves independently along local lookup paths."""
    if not isinstance(module_name, str) or not module_name:
        return False
    if module_name == "__main__" or module_name.startswith("__main__."):
        return False
    mod_spec = getattr(mod, "__spec__", None)
    if mod_spec is None or getattr(mod_spec, "name", None) != module_name:
        return False
    parts = module_name.split(".")
    if any(not p for p in parts):
        return False
    search_path: list[str] | None = None
    for i in range(len(parts)):
        prefix = ".".join(parts[: i + 1])
        is_leaf = i == len(parts) - 1
        found_spec = _find_independent_module_spec(prefix, search_path)
        if found_spec is None:
            return False
        if not is_leaf:
            locs = getattr(found_spec, "submodule_search_locations", None)
            if locs is None:
                return False
            loc_list = [str(p) for p in locs]
            if not loc_list:
                return False
            parent_mod = sys.modules.get(prefix)
            if parent_mod is not None:
                parent_spec = getattr(parent_mod, "__spec__", None)
                if not _specs_match_independent_origin(found_spec, parent_spec, allow_namespace=True):
                    return False
            search_path = loc_list
        else:
            return _specs_match_independent_origin(found_spec, mod_spec, allow_namespace=False)
    return False


_CLEAN_LOCATOR_PROBE_TIMEOUT_S: float = 15.0
_CLEAN_LOCATOR_PROBE_SCRIPT: str = (
    "import functools, importlib, json, pathlib, sys, types\n"
    "_orig_out = sys.stdout\n"
    "sys.stdout = sys.stderr\n"
    "payload = json.loads(sys.stdin.read())\n"
    "sys.path[:] = payload['sys_path']\n"
    "sys.path_importer_cache.clear()\n"
    "importlib.invalidate_caches()\n"
    "specs = payload['specs']\n"
    "out = {}\n"
    "for spec_str in specs:\n"
    "    mod_name, attr_path = spec_str.split(':', 1)\n"
    "    try:\n"
    "        mod = importlib.import_module(mod_name)\n"
    "        ms = getattr(mod, '__spec__', None)\n"
    "        origin = getattr(ms, 'origin', None)\n"
    "        if isinstance(origin, str) and origin not in ('built-in', 'frozen', 'namespace'):\n"
    "            origin = str(pathlib.Path(origin).resolve())\n"
    "        elif origin not in ('built-in', 'frozen'):\n"
    "            origin = None\n"
    "        obj = mod\n"
    "        for part in attr_path.split('.'):\n"
    "            obj = getattr(obj, part)\n"
    "        kind = ('module' if isinstance(obj, types.ModuleType) else "
    "('type' if isinstance(obj, type) else ('callable' if callable(obj) else 'instance')))\n"
    "        fn_mod = getattr(obj, '__module__', None)\n"
    "        fn_qn = getattr(obj, '__qualname__', None)\n"
    "        p_mod = getattr(obj.func, '__module__', None) if isinstance(obj, functools.partial) else None\n"
    "        p_qn = getattr(obj.func, '__qualname__', None) if isinstance(obj, functools.partial) else None\n"
    "        out[spec_str] = {\n"
    "            'ok': True,\n"
    "            'origin': origin,\n"
    "            'kind': kind,\n"
    "            'module': fn_mod if isinstance(fn_mod, str) else None,\n"
    "            'qualname': fn_qn if isinstance(fn_qn, str) else None,\n"
    "            'type_module': type(obj).__module__,\n"
    "            'type_qualname': type(obj).__qualname__,\n"
    "            'partial_module': p_mod if isinstance(p_mod, str) else None,\n"
    "            'partial_qualname': p_qn if isinstance(p_qn, str) else None,\n"
    "        }\n"
    "    except Exception as exc:\n"
    "        out[spec_str] = {'ok': False, 'error_type': type(exc).__name__}\n"
    "print(json.dumps(out), file=_orig_out, flush=True)\n"
)


def _extract_target_locator_descriptor(mod: Any, target: Any) -> dict[str, Any]:
    """Build compact stable descriptor for parent vs clean-subprocess locator comparison."""
    ms = getattr(mod, "__spec__", None)
    origin = getattr(ms, "origin", None)
    if isinstance(origin, str) and origin not in ("built-in", "frozen", "namespace"):
        try:
            origin = str(Path(origin).resolve())
        except OSError:
            origin = None
    elif origin not in ("built-in", "frozen"):
        origin = None
    kind = (
        "module"
        if isinstance(target, types.ModuleType)
        else ("type" if isinstance(target, type) else ("callable" if callable(target) else "instance"))
    )
    fn_mod = getattr(target, "__module__", None)
    fn_qn = getattr(target, "__qualname__", None)
    p_mod = getattr(target.func, "__module__", None) if isinstance(target, functools.partial) else None
    p_qn = getattr(target.func, "__qualname__", None) if isinstance(target, functools.partial) else None
    return {
        "ok": True,
        "origin": origin,
        "kind": kind,
        "module": fn_mod if isinstance(fn_mod, str) else None,
        "qualname": fn_qn if isinstance(fn_qn, str) else None,
        "type_module": type(target).__module__,
        "type_qualname": type(target).__qualname__,
        "partial_module": p_mod if isinstance(p_mod, str) else None,
        "partial_qualname": p_qn if isinstance(p_qn, str) else None,
    }


def _should_probe_extension_module(module_name: str) -> bool:
    """Cheap pre-filter rejecting only obviously non-locatable module names before batch probe.

    Avoids multi-level ``PathFinder.find_spec`` traversal (whose ``_NamespacePath`` raises
    ``KeyError`` on nested PEP 420 namespace packages before parent modules are in
    ``sys.modules``). The clean child subprocess is authoritative for nested package,
    PEP 420 namespace, module, and attribute-chain verification.
    """
    if not isinstance(module_name, str) or not module_name:
        return False
    if module_name == "__main__" or module_name.startswith("__main__."):
        return False
    parts = module_name.split(".")
    if any(not p for p in parts):
        return False
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        loaded_spec = getattr(loaded, "__spec__", None)
        if loaded_spec is None or getattr(loaded_spec, "name", None) != module_name:
            return False
    # Top-level name has no parent module, so find_spec never consults sys.modules for parent
    # namespace __path__, while still skipping subprocesses for isolated top-level aliases.
    if _find_independent_module_spec(parts[0], None) is None:
        return False
    return True


def _collect_normalized_sys_path() -> list[str]:
    """Normalize parent ``sys.path`` string entries in exact original order.

    Resolves ``""`` to parent ``cwd`` ONLY when ``""`` is actually present in parent ``sys.path``,
    absolutizes relative entries against parent ``cwd``, and preserves full ordering across stdlib,
    ``site-packages``, and post-``site-packages`` entries without dropping or elevating paths.
    """
    cwd = os.getcwd()
    seen: set[str] = set()
    out: list[str] = []
    for entry in sys.path:
        if not isinstance(entry, str) or "\x00" in entry:
            continue
        try:
            os.fsencode(entry)
        except (UnicodeEncodeError, ValueError):
            continue
        if entry == "":
            norm = os.path.abspath(cwd)
        elif os.path.isabs(entry):
            norm = os.path.abspath(entry)
        else:
            norm = os.path.abspath(os.path.join(cwd, entry))
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _probe_extension_refs_in_clean_subprocess(
    refs: Sequence[ExtensionRef],
) -> dict[str, dict[str, Any]]:
    """Verify explicit ExtensionRef attribute chains in a single clean child process (no sys.modules copy).

    Uses ``-P`` so ``-c`` never spuriously injects ``cwd`` at ``sys.path[0]``, passes the parent's
    normalized ``sys.path`` in exact original order via JSON payload, inherits caller environment
    and ``cwd`` verbatim (only setting ``PYTHONDONTWRITEBYTECODE=1``, no forced CPU override, no
    ``PYTHONPATH`` rewrite), performs zero cross-request caching, and never invokes constructors.
    """
    unique_specs: list[str] = []
    seen: set[str] = set()
    for r in refs:
        if r.spec not in seen and _should_probe_extension_module(r.module_name):
            seen.add(r.spec)
            unique_specs.append(r.spec)
    if not unique_specs:
        return {}
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe_payload = {
        "sys_path": _collect_normalized_sys_path(),
        "specs": unique_specs,
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-P", "-c", _CLEAN_LOCATOR_PROBE_SCRIPT],
            input=json.dumps(probe_payload),
            cwd=os.getcwd(),
            env=env,
            capture_output=True,
            text=True,
            timeout=_CLEAN_LOCATOR_PROBE_TIMEOUT_S,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return {s: {"ok": False, "error_type": "ProbeError"} for s in unique_specs}
    if proc.returncode != 0:
        return {s: {"ok": False, "error_type": "ProbeNonZeroExit"} for s in unique_specs}
    try:
        parsed = json.loads(proc.stdout.strip())
    except (json.JSONDecodeError, ValueError):
        return {s: {"ok": False, "error_type": "ProbeDecodeError"} for s in unique_specs}
    if not isinstance(parsed, dict):
        return {s: {"ok": False, "error_type": "ProbeFormatError"} for s in unique_specs}
    out: dict[str, dict[str, Any]] = {}
    for s in unique_specs:
        entry = parsed.get(s)
        out[s] = entry if isinstance(entry, dict) else {"ok": False, "error_type": "ProbeMissing"}
    return out


def _import_and_instantiate_ref(
    ref: ExtensionRef,
    *,
    params: Mapping[str, Any],
    role: Literal["opt_loss", "eval_loss", "optimizer"],
    probe_results: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[Any, bool]:
    """Import explicit local ``pkg.mod:attr`` (no auto-scan, no remote fetch) and instantiate with ``**params``."""
    try:
        mod = importlib.import_module(ref.module_name)
    except Exception as exc:
        raise _contract_err(
            f"extensions.{role}",
            f"Failed to import extension module for {role!r}: {type(exc).__name__}.",
            phase="extensions.import",
        ) from exc
    target: Any = mod
    target_chain: list[Any] = []
    for part in ref.attr_path.split("."):
        if not hasattr(target, part):
            raise _contract_err(
                f"extensions.{role}",
                f"Extension symbol for {role!r} not found in imported module.",
                phase="extensions.import",
            )
        target = getattr(target, part)
        target_chain.append(target)
    def _is_main_mod(name: Any) -> bool:
        return isinstance(name, str) and (name == "__main__" or name.startswith("__main__."))

    mod_spec = getattr(mod, "__spec__", None)
    is_locatable = (
        isinstance(ref.module_name, str)
        and bool(ref.module_name)
        and not _is_main_mod(ref.module_name)
        and mod_spec is not None
        and getattr(mod_spec, "name", None) == ref.module_name
        and not any(
            isinstance(obj, types.ModuleType) and _is_main_mod(getattr(obj, "__name__", None))
            for obj in target_chain
        )
    )
    if is_locatable:
        parent_desc = _extract_target_locator_descriptor(mod, target)
        if (
            parent_desc.get("origin") is None
            or _is_main_mod(parent_desc.get("module"))
            or _is_main_mod(parent_desc.get("type_module"))
            or _is_main_mod(parent_desc.get("partial_module"))
        ):
            is_locatable = False
        else:
            res_map = (
                _probe_extension_refs_in_clean_subprocess([ref])
                if probe_results is None
                else probe_results
            )
            child_desc = res_map.get(ref.spec)
            if (
                not isinstance(child_desc, Mapping)
                or child_desc.get("ok") is not True
                or child_desc.get("origin") is None
                or dict(child_desc) != parent_desc
            ):
                is_locatable = False

    # Distinguish already-instantiated protocol objects from factories / classes
    is_live_loss = hasattr(target, "metadata") and callable(getattr(target, "compute", None)) and not isinstance(target, type)
    is_live_opt = (
        hasattr(target, "metadata")
        and callable(getattr(target, "init", None))
        and callable(getattr(target, "step", None))
        and not isinstance(target, type)
    )
    if (role in ("opt_loss", "eval_loss") and is_live_loss) or (role == "optimizer" and is_live_opt):
        return target, is_locatable

    if not callable(target):
        raise _contract_err(
            f"extensions.{role}",
            f"Extension target for {role!r} is neither a protocol instance nor callable.",
            phase="extensions.instantiate",
        )
    try:
        return target(**_thaw_api(params)), is_locatable
    except HallucinationLabError:
        raise
    except Exception as exc:
        raise _contract_err(
            f"extensions.{role}",
            f"Failed to instantiate extension {role!r} with declared params: {type(exc).__name__}.",
            phase="extensions.instantiate",
        ) from exc


def _verify_and_build_loss_identity(
    instance: Any,
    *,
    role: Literal["opt_loss", "eval_loss"],
    cfg: Mapping[str, Any],
    locator: str | None,
    cross_process_locatable: bool,
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
) -> tuple[LossProtocol, ExtensionIdentity]:
    from hallucination_lab.core.engine import validate_opt_loss_for_optimization  # noqa: PLC0415
    from hallucination_lab.core.loss import validate_loss_protocol  # noqa: PLC0415

    meta: LossMetadata = validate_loss_protocol(instance)
    if role == "opt_loss":
        validate_opt_loss_for_optimization(instance, phase="extensions.verify")

    cfg_id = str(cfg["id"])
    cfg_ver = str(cfg["version"])
    cfg_params = _thaw_api(cfg.get("params", {}))
    meta_params = _thaw_api(meta.params)

    err_fn = _integrity_err if mismatch_code == ErrorCode.INTEGRITY else _contract_err
    if meta.loss_id != cfg_id:
        raise err_fn(
            f"{'loss' if role == 'opt_loss' else 'eval.loss'}.id",
            f"Resolved {role} metadata.loss_id disagrees with configured id.",
            phase="extensions.verify",
        )
    if meta.loss_version != cfg_ver:
        raise err_fn(
            f"{'loss' if role == 'opt_loss' else 'eval.loss'}.version",
            f"Resolved {role} metadata.loss_version disagrees with configured version.",
            phase="extensions.verify",
        )
    if not canonical_typed_json_equal(meta_params, cfg_params):
        raise err_fn(
            f"{'loss' if role == 'opt_loss' else 'eval.loss'}.params",
            f"Resolved {role} metadata.params disagrees with configured params.",
            phase="extensions.verify",
        )
    if cfg.get("direction") is not None and meta.direction != cfg["direction"]:
        raise err_fn(
            f"{'loss' if role == 'opt_loss' else 'eval.loss'}.direction",
            f"Resolved {role} metadata.direction disagrees with configured direction.",
            phase="extensions.verify",
        )
    if cfg.get("comparability_scope") is not None and meta.comparability_scope != cfg["comparability_scope"]:
        raise err_fn(
            f"{'loss' if role == 'opt_loss' else 'eval.loss'}.comparability_scope",
            f"Resolved {role} metadata.comparability_scope disagrees with configured comparability_scope.",
            phase="extensions.verify",
        )

    try:
        ident = ExtensionIdentity(
            role=role,
            extension_id=meta.loss_id,
            extension_version=meta.loss_version,
            params=meta_params,
            cross_process_locatable=cross_process_locatable,
            locator=locator if cross_process_locatable else None,
            direction=meta.direction,
            comparability_scope=meta.comparability_scope,
            term_descriptions=dict(meta.term_descriptions),
        )
    except (TypeError, ValueError) as exc:
        raise err_fn(
            f"extensions.{role}",
            f"Resolved {role} metadata failed extension identity contract validation.",
            phase="extensions.verify",
        ) from exc
    return instance, ident


def _is_loaded_builtin_optimizer_instance(inst: Any, opt_id: Any) -> bool:
    """Return True iff ``inst`` is an exact already-loaded built-in optimizer instance (zero new imports)."""
    opt_mod = sys.modules.get("hallucination_lab.core.optimizer")
    if opt_mod is None:
        return False
    if opt_id == "hallucination_lab.sgd":
        cls = getattr(opt_mod, "SGDOptimizer", None)
        return cls is not None and type(inst) is cls
    if opt_id == "hallucination_lab.adam":
        cls = getattr(opt_mod, "AdamOptimizer", None)
        return cls is not None and type(inst) is cls
    return False


def _resolve_extensions(
    *,
    effective_cfg: Mapping[str, Any],
    inputs: Mapping[str, Any],
    bindings: ExtensionBindings | None,
    need_opt_loss: bool,
    need_optimizer: bool,
    require_cross_process_locatable: bool = False,
) -> tuple[
    LossProtocol | None,
    LossProtocol,
    OptimizerProtocol | None,
    dict[str, ExtensionIdentity],
    bool,
    tuple[str, ...],
]:
    """Resolve and strictly verify opt_loss, eval_loss, and optimizer."""
    # 0. Collect Stage 1 USAGE provider/syntax/conflict errors across all roles in lexical order (direct callers).
    usage_errs: list[tuple[str, Diagnostic]] = []
    valid_bindings: ExtensionBindings | None = bindings if isinstance(bindings, ExtensionBindings) else None
    if bindings is not None and valid_bindings is None:
        usage_errs.append((
            "extensions",
            _usage_err(
                "extensions",
                f"extensions must be ExtensionBindings or None, got {type(bindings).__name__}.",
            ).diagnostic,
        ))
    merged_provs: dict[str, Any] = {}
    for role_name, in_key in (
        ("eval_loss", "eval_loss_impl"),
        ("opt_loss", "loss_impl"),
        ("optimizer", "optimizer_impl"),
    ):
        try:
            merged_provs[role_name] = _merge_extension_provider(
                role=role_name,  # type: ignore[arg-type]
                bindings=valid_bindings,
                inputs=inputs,
                input_key=in_key,
            )
        except HallucinationLabError as exc:
            usage_errs.append((exc.diagnostic.field or f"inputs.{in_key}", exc.diagnostic))
    if usage_errs:
        usage_errs.sort(key=lambda item: (item[0], item[1].field or "", item[1].message))
        raise HallucinationLabError(usage_errs[0][1])

    opt_loss_prov = merged_provs["opt_loss"]
    eval_loss_prov = merged_provs["eval_loss"]
    opt_prov = merged_provs["optimizer"]

    identities: dict[str, ExtensionIdentity] = {}
    non_resumable_reasons: list[str] = []
    mismatch_code = ErrorCode.INTEGRITY if require_cross_process_locatable else ErrorCode.CONTRACT

    loss_cfg = effective_cfg.get("loss")
    eval_section = effective_cfg.get("eval")
    eval_loss_cfg_explicit = eval_section.get("loss") if isinstance(eval_section, Mapping) else None
    eval_loss_cfg = eval_loss_cfg_explicit if eval_loss_cfg_explicit is not None else loss_cfg
    opt_cfg = effective_cfg.get("optimizer")

    # 1. Pure-host declaration / missing-implementation / in-process-instance precheck (zero imports, zero probes).
    resolve_errs: list[tuple[str, Diagnostic]] = []
    if need_opt_loss:
        if not isinstance(loss_cfg, Mapping):
            resolve_errs.append((
                "loss",
                _contract_err(
                    "loss",
                    "Optimization requires a [loss] configuration section.",
                    phase="extensions.resolve",
                ).diagnostic,
            ))
        elif opt_loss_prov is None:
            resolve_errs.append((
                "loss",
                _contract_err(
                    "loss",
                    "Optimization requires an explicit local Loss implementation (--loss-impl or ExtensionBindings.opt_loss).",
                    phase="extensions.resolve",
                ).diagnostic,
            ))
        elif require_cross_process_locatable and not isinstance(opt_loss_prov, ExtensionRef):
            resolve_errs.append((
                "extensions.opt_loss",
                _contract_err(
                    "extensions.opt_loss",
                    "In-process-only opt_loss instance cannot be used for cross-process resume; supply ExtensionRef / --loss-impl.",
                    phase="extensions.resolve",
                ).diagnostic,
            ))

    if eval_loss_cfg_explicit is not None:
        # Explicit [eval.loss] is independent of opt_loss.
        if not isinstance(eval_loss_cfg_explicit, Mapping):
            resolve_errs.append((
                "eval.loss",
                _contract_err(
                    "eval.loss",
                    "Evaluation requires a [loss] or [eval.loss] configuration section.",
                    phase="extensions.resolve",
                ).diagnostic,
            ))
        elif eval_loss_prov is None:
            resolve_errs.append((
                "eval.loss",
                _contract_err(
                    "eval.loss",
                    "Evaluation requires an explicit local Loss implementation (--eval-loss-impl / --loss-impl or ExtensionBindings).",
                    phase="extensions.resolve",
                ).diagnostic,
            ))
        elif require_cross_process_locatable and not isinstance(eval_loss_prov, ExtensionRef):
            resolve_errs.append((
                "extensions.eval_loss",
                _contract_err(
                    "extensions.eval_loss",
                    "In-process-only eval_loss instance cannot be used for cross-process resume; supply ExtensionRef / --eval-loss-impl.",
                    phase="extensions.resolve",
                ).diagnostic,
            ))
    else:
        # Default reuse of [loss] / opt_loss when [eval.loss] is omitted.
        if not isinstance(loss_cfg, Mapping):
            if not need_opt_loss:
                resolve_errs.append((
                    "eval.loss",
                    _contract_err(
                        "eval.loss",
                        "Evaluation requires a [loss] or [eval.loss] configuration section.",
                        phase="extensions.resolve",
                    ).diagnostic,
                ))
        elif eval_loss_prov is not None:
            if require_cross_process_locatable and not isinstance(eval_loss_prov, ExtensionRef):
                resolve_errs.append((
                    "extensions.eval_loss",
                    _contract_err(
                        "extensions.eval_loss",
                        "In-process-only eval_loss instance cannot be used for cross-process resume; supply ExtensionRef / --eval-loss-impl.",
                        phase="extensions.resolve",
                    ).diagnostic,
                ))
        elif not need_opt_loss:
            if opt_loss_prov is None:
                resolve_errs.append((
                    "eval.loss",
                    _contract_err(
                        "eval.loss",
                        "Evaluation requires an explicit local Loss implementation (--eval-loss-impl / --loss-impl or ExtensionBindings).",
                        phase="extensions.resolve",
                    ).diagnostic,
                ))
            elif require_cross_process_locatable and not isinstance(opt_loss_prov, ExtensionRef):
                resolve_errs.append((
                    "extensions.eval_loss",
                    _contract_err(
                        "extensions.eval_loss",
                        "In-process-only eval_loss instance cannot be used for cross-process resume.",
                        phase="extensions.resolve",
                    ).diagnostic,
                ))

    if need_optimizer:
        if not isinstance(opt_cfg, Mapping):
            resolve_errs.append((
                "optimizer",
                _contract_err(
                    "optimizer",
                    "Optimization requires an [optimizer] configuration section.",
                    phase="extensions.resolve",
                ).diagnostic,
            ))
        else:
            opt_id_raw = opt_cfg.get("id")
            if opt_prov is None:
                if opt_id_raw not in ("hallucination_lab.sgd", "hallucination_lab.adam"):
                    resolve_errs.append((
                        "optimizer",
                        _contract_err(
                            "optimizer",
                            "Custom optimizer requires an explicit local implementation (--optimizer-impl or ExtensionBindings.optimizer).",
                            phase="extensions.resolve",
                        ).diagnostic,
                    ))
            elif require_cross_process_locatable and not isinstance(opt_prov, ExtensionRef):
                if not _is_loaded_builtin_optimizer_instance(opt_prov, opt_id_raw):
                    resolve_errs.append((
                        "extensions.optimizer",
                        _contract_err(
                            "extensions.optimizer",
                            "In-process-only optimizer instance cannot be used for cross-process resume; supply ExtensionRef / --optimizer-impl.",
                            phase="extensions.resolve",
                        ).diagnostic,
                    ))

    if resolve_errs:
        resolve_errs.sort(key=lambda item: (item[0], item[1].field or "", item[1].message))
        raise HallucinationLabError(resolve_errs[0][1])

    # 2. Batch-probe all explicit ExtensionRefs for this request in a single clean subprocess.
    batch_refs: list[ExtensionRef] = []
    if need_opt_loss and isinstance(opt_loss_prov, ExtensionRef):
        batch_refs.append(opt_loss_prov)
    if isinstance(eval_loss_prov, ExtensionRef):
        batch_refs.append(eval_loss_prov)
    elif eval_loss_prov is None and not need_opt_loss and eval_loss_cfg_explicit is None and isinstance(opt_loss_prov, ExtensionRef):
        batch_refs.append(opt_loss_prov)
    if need_optimizer and isinstance(opt_prov, ExtensionRef):
        batch_refs.append(opt_prov)
    probe_results = _probe_extension_refs_in_clean_subprocess(batch_refs)

    def _resolve_single_loss(
        prov: Any,
        cfg_map: Mapping[str, Any],
        role: Literal["opt_loss", "eval_loss"],
    ) -> tuple[LossProtocol, ExtensionIdentity]:
        if isinstance(prov, ExtensionRef):
            inst, is_loc = _import_and_instantiate_ref(
                prov, params=cfg_map.get("params", {}), role=role, probe_results=probe_results
            )
            if not is_loc and require_cross_process_locatable:
                raise _contract_err(
                    f"extensions.{role}",
                    f"In-process-only {role} reference cannot be used for cross-process resume; supply an importable module locator.",
                    phase="extensions.resolve",
                )
            obj, ident = _verify_and_build_loss_identity(
                inst,
                role=role,
                cfg=cfg_map,
                locator=prov.spec if is_loc else None,
                cross_process_locatable=is_loc,
                mismatch_code=mismatch_code,
            )
            if not is_loc:
                non_resumable_reasons.append(f"{role} uses an in-process-only reference without a cross-process locator.")
            return obj, ident
        obj, ident = _verify_and_build_loss_identity(
            prov,
            role=role,
            cfg=cfg_map,
            locator=None,
            cross_process_locatable=False,
            mismatch_code=mismatch_code,
        )
        non_resumable_reasons.append(f"{role} is an in-process-only instance without a cross-process locator.")
        return obj, ident

    # 3. Resolve losses in lexical/dependency order (independent eval_loss before opt_loss; default reuse clones opt_loss).
    opt_loss_obj: LossProtocol | None = None
    opt_loss_ident: ExtensionIdentity | None = None
    eval_loss_obj: LossProtocol
    eval_loss_ident: ExtensionIdentity
    eval_reuses_opt_loss = need_opt_loss and eval_loss_cfg_explicit is None and eval_loss_prov is None

    if eval_reuses_opt_loss:
        assert isinstance(loss_cfg, Mapping)
        opt_loss_obj, opt_loss_ident = _resolve_single_loss(opt_loss_prov, loss_cfg, "opt_loss")
        identities["opt_loss"] = opt_loss_ident
        eval_loss_obj = opt_loss_obj
        eval_loss_ident = ExtensionIdentity(
            role="eval_loss",
            extension_id=opt_loss_ident.extension_id,
            extension_version=opt_loss_ident.extension_version,
            params=dict(opt_loss_ident.params),
            cross_process_locatable=opt_loss_ident.cross_process_locatable,
            locator=opt_loss_ident.locator,
            direction=opt_loss_ident.direction,
            comparability_scope=opt_loss_ident.comparability_scope,
            term_descriptions=(
                None if opt_loss_ident.term_descriptions is None else dict(opt_loss_ident.term_descriptions)
            ),
        )
        identities["eval_loss"] = eval_loss_ident
    else:
        assert isinstance(eval_loss_cfg, Mapping)
        eff_eval_prov = eval_loss_prov if eval_loss_prov is not None else opt_loss_prov
        eval_loss_obj, eval_loss_ident = _resolve_single_loss(eff_eval_prov, eval_loss_cfg, "eval_loss")
        identities["eval_loss"] = eval_loss_ident
        if need_opt_loss:
            assert isinstance(loss_cfg, Mapping)
            opt_loss_obj, opt_loss_ident = _resolve_single_loss(opt_loss_prov, loss_cfg, "opt_loss")
            identities["opt_loss"] = opt_loss_ident

    # 3. Optimizer (if needed)
    optimizer_obj: OptimizerProtocol | None = None
    if need_optimizer:
        from hallucination_lab.core.optimizer import (  # noqa: PLC0415
            AdamOptimizer,
            SGDOptimizer,
            validate_optimizer_protocol,
        )

        opt_cfg = effective_cfg.get("optimizer")
        if not isinstance(opt_cfg, Mapping):
            raise _contract_err("optimizer", "Optimization requires an [optimizer] configuration section.")
        opt_id = str(opt_cfg["id"])
        opt_ver = str(opt_cfg["version"])
        opt_params = _thaw_api(opt_cfg.get("params", {}))

        if opt_prov is None:
            if opt_id == "hallucination_lab.sgd":
                inst = SGDOptimizer(**opt_params)
                loc = _BUILTIN_OPTIMIZER_LOCATORS[opt_id]
                locatable = True
            elif opt_id == "hallucination_lab.adam":
                inst = AdamOptimizer(**opt_params)
                loc = _BUILTIN_OPTIMIZER_LOCATORS[opt_id]
                locatable = True
            else:
                raise _contract_err(
                    "optimizer",
                    "Custom optimizer requires an explicit local implementation (--optimizer-impl or ExtensionBindings.optimizer).",
                    phase="extensions.resolve",
                )
        elif isinstance(opt_prov, ExtensionRef):
            inst, is_loc = _import_and_instantiate_ref(
                opt_prov, params=opt_params, role="optimizer", probe_results=probe_results
            )
            if not is_loc and require_cross_process_locatable:
                raise _contract_err(
                    "extensions.optimizer",
                    "In-process-only optimizer reference cannot be used for cross-process resume; supply an importable module locator.",
                    phase="extensions.resolve",
                )
            loc = opt_prov.spec if is_loc else None
            locatable = is_loc
            if not is_loc:
                non_resumable_reasons.append("optimizer uses an in-process-only reference without a cross-process locator.")
        else:
            inst = opt_prov
            if type(inst) is SGDOptimizer and opt_id == "hallucination_lab.sgd":
                loc = _BUILTIN_OPTIMIZER_LOCATORS[opt_id]
                locatable = True
            elif type(inst) is AdamOptimizer and opt_id == "hallucination_lab.adam":
                loc = _BUILTIN_OPTIMIZER_LOCATORS[opt_id]
                locatable = True
            else:
                if require_cross_process_locatable:
                    raise _contract_err(
                        "extensions.optimizer",
                        "In-process-only optimizer instance cannot be used for cross-process resume; supply ExtensionRef / --optimizer-impl.",
                        phase="extensions.resolve",
                    )
                loc = None
                locatable = False
                non_resumable_reasons.append("optimizer is an in-process-only instance without a cross-process locator.")

        opt_meta: OptimizerMetadata = validate_optimizer_protocol(inst)
        opt_err_fn = _integrity_err if mismatch_code == ErrorCode.INTEGRITY else _contract_err
        if opt_meta.optimizer_id != opt_id:
            raise opt_err_fn(
                "optimizer.id",
                "Resolved optimizer metadata.optimizer_id disagrees with configured id.",
                phase="extensions.verify",
            )
        if opt_meta.optimizer_version != opt_ver:
            raise opt_err_fn(
                "optimizer.version",
                "Resolved optimizer metadata.optimizer_version disagrees with configured version.",
                phase="extensions.verify",
            )
        if not canonical_typed_json_equal(opt_meta.params, opt_params):
            raise opt_err_fn(
                "optimizer.params",
                "Resolved optimizer metadata.params disagrees with configured params.",
                phase="extensions.verify",
            )
        if type(opt_meta.state_version) is not int or opt_meta.state_version < 1:
            raise opt_err_fn(
                "optimizer.state_version",
                "Resolved optimizer metadata.state_version must be an integer >= 1 (not bool).",
                phase="extensions.verify",
            )
        if opt_cfg.get("state_version") is not None and (
            type(opt_cfg["state_version"]) is not int or opt_meta.state_version != opt_cfg["state_version"]
        ):
            raise opt_err_fn(
                "optimizer.state_version",
                "Resolved optimizer metadata.state_version disagrees with configured state_version.",
                phase="extensions.verify",
            )
        if not isinstance(opt_meta.restore_compatibility, str) or not opt_meta.restore_compatibility.strip():
            raise opt_err_fn(
                "optimizer.restore_compatibility",
                "Resolved optimizer metadata.restore_compatibility must be a non-empty string.",
                phase="extensions.verify",
            )
        if (
            opt_cfg.get("restore_compatibility") is not None
            and opt_meta.restore_compatibility != opt_cfg["restore_compatibility"]
        ):
            raise opt_err_fn(
                "optimizer.restore_compatibility",
                "Resolved optimizer metadata.restore_compatibility disagrees with configured restore_compatibility.",
                phase="extensions.verify",
            )

        try:
            opt_ident = ExtensionIdentity(
                role="optimizer",
                extension_id=opt_meta.optimizer_id,
                extension_version=opt_meta.optimizer_version,
                params=_thaw_api(opt_meta.params),
                cross_process_locatable=locatable,
                locator=loc if locatable else None,
                state_version=opt_meta.state_version,
                restore_compatibility=opt_meta.restore_compatibility,
            )
        except (TypeError, ValueError) as exc:
            raise opt_err_fn(
                "extensions.optimizer",
                "Resolved optimizer metadata failed extension identity contract validation.",
                phase="extensions.verify",
            ) from exc
        identities["optimizer"] = opt_ident
        optimizer_obj = inst

    resumable = len(non_resumable_reasons) == 0
    return (
        opt_loss_obj,
        eval_loss_obj,
        optimizer_obj,
        identities,
        resumable,
        tuple(non_resumable_reasons),
    )


# ---------------------------------------------------------------------------
# Config -> Core Builders (ProblemInputSpec, ScheduleProtocol, EvalProtocol, AF3Adapter)
# ---------------------------------------------------------------------------

def _read_utf8_text_input(path: str | Path, *, field: str) -> tuple[str, bytes]:
    raw_bytes = read_bytes_strict(path, field=field, phase="read.inputs")
    try:
        return raw_bytes.decode("utf-8", errors="strict"), raw_bytes
    except UnicodeDecodeError as exc:
        raise _config_err(
            field,
            f"Input text file for {field} is not valid UTF-8.",
            phase="config.decode",
        ) from exc


_SAFE_NUMPY_DTYPE_RE = re.compile(
    r"^(?:[|<>]?[bBiIuUfFcCmMOSUV][0-9]{1,3}|bool|object|str|bytes|void|"
    r"bfloat16|float(?:16|32|64|128)|u?int(?:8|16|32|64)|complex(?:64|128|256))$"
)


def _safe_npz_config_error_message(raw_msg: str, *, field: str) -> str:
    """Build a safe Stage 3 CONFIG message from NPZ loader diagnostics without leaking paths/keys."""
    if "Non-finite" in raw_msg:
        return f"NPZ array input for {field} contains non-finite numeric values."
    marker = "Disallowed array dtype '"
    if marker in raw_msg:
        rest = raw_msg.split(marker, 1)[1]
        dtype_tok = rest.split("'", 1)[0]
        if _SAFE_NUMPY_DTYPE_RE.fullmatch(dtype_tok):
            return (
                f"NPZ array input for {field} uses unsupported dtype {dtype_tok!r}; "
                "supply a standard numeric NPZ, Hallucination-Lab encoded bfloat16 NPZ, or JSON array file."
            )
        return (
            f"NPZ array input for {field} uses an unsupported array dtype; "
            "supply a standard numeric NPZ, Hallucination-Lab encoded bfloat16 NPZ, or JSON array file."
        )
    return f"Failed to decode pickle-free numeric NPZ array file for {field}."


class _DuplicateJsonKeyError(ValueError):
    """Raised by strict JSON object_pairs_hook on duplicate keys (never carries raw key text)."""


def _strict_json_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _DuplicateJsonKeyError("Duplicate JSON key is not allowed.")
        out[k] = v
    return out


def _contains_python_bool(val: Any) -> bool:
    """Detect Python bool scalars inside nested lists/tuples before NumPy promotes them to float."""
    if isinstance(val, bool):
        return True
    if isinstance(val, (list, tuple)):
        return any(_contains_python_bool(x) for x in val)
    return False


def _all_python_bool(val: Any) -> bool:
    """Return True iff every leaf inside nested Python lists/tuples is a strict Python bool."""
    if isinstance(val, bool):
        return True
    if isinstance(val, (list, tuple)):
        return all(_all_python_bool(x) for x in val)
    return False


def _array_to_json_list(val: Any, *, field: str, allow_bool: bool = True) -> Any:
    """Convert a numeric/bool array to plain finite JSON-safe Python lists/primitives.

    Widens ``bfloat16`` (and other floating dtypes) explicitly through ``np.float64`` before
    ``.tolist()`` so every finite ``bfloat16`` bit pattern (all 65,280 values) embeds
    bit-for-bit losslessly into Python ``float`` without depending on ``ml_dtypes``
    scalar ``.tolist()`` behavior across versions.
    """
    import numpy as np  # noqa: PLC0415

    if not allow_bool and _contains_python_bool(val):
        raise _config_err(
            field,
            f"Boolean values are not allowed in numeric input for {field}.",
            phase="config.inputs",
        )
    try:
        arr = np.asarray(val)
    except (TypeError, ValueError) as exc:
        raise _config_err(
            field,
            f"Malformed array shape or element type in input for {field}.",
            phase="config.inputs",
        ) from exc

    dname = str(arr.dtype)
    if dname == "bfloat16":
        np_bf = np.ascontiguousarray(arr) if arr.ndim > 0 else arr
        raw_u16 = np_bf.view(np.uint16)
        if not bool(np.all((raw_u16 & np.uint16(0x7F80)) != np.uint16(0x7F80))):
            raise _config_err(
                field,
                f"Array input for {field} contains non-finite bfloat16 values.",
                phase="config.inputs",
            )
        return np_bf.astype(np.float64).tolist()
    if np.issubdtype(arr.dtype, np.floating):
        if not bool(np.all(np.isfinite(arr))):
            raise _config_err(
                field,
                f"Array input for {field} contains non-finite floating-point values.",
                phase="config.inputs",
            )
        return arr.astype(np.float64).tolist()
    if np.issubdtype(arr.dtype, np.bool_):
        if not allow_bool:
            raise _config_err(
                field,
                f"Boolean array dtype is not allowed in numeric input for {field}.",
                phase="config.inputs",
            )
        return arr.tolist()
    if np.issubdtype(arr.dtype, np.integer):
        return arr.tolist()
    msg = (
        f"Unsupported array dtype {dname!r} in input for {field}."
        if _SAFE_NUMPY_DTYPE_RE.fullmatch(dname)
        else f"Unsupported array dtype in input for {field}."
    )
    raise _config_err(field, msg, phase="config.inputs")


def _load_structured_array_file(path: Path, *, field: str) -> tuple[dict[str, Any], bytes, bool]:
    """Read an explicit .npz (allow_pickle=False) or strict UTF-8 .json array map (no duplicate keys)."""
    raw_bytes = read_bytes_strict(path, field=field, phase="read.inputs")
    suffix = path.suffix.lower()
    if suffix == ".npz":
        try:
            arrays = load_arrays_npz_strict(path, field=field, phase="config.inputs")
        except HallucinationLabError as exc:
            if exc.diagnostic.code == ErrorCode.INTEGRITY:
                err = _config_err(
                    field,
                    _safe_npz_config_error_message(exc.diagnostic.message, field=field),
                    phase="config.inputs",
                )
                err._hl_sanitized = True  # type: ignore[attr-defined]
                raise err from exc
            raise
        return arrays, raw_bytes, True
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
        parsed = json.loads(
            text,
            parse_constant=_strict_json_constant,
            object_pairs_hook=_strict_json_object_pairs,
        )
    except _DuplicateJsonKeyError as exc:
        raise _config_err(
            field,
            f"Duplicate JSON key in array file for {field}.",
            phase="config.inputs",
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise _config_err(
            field,
            f"Failed to parse JSON array file for {field}: {type(exc).__name__}.",
            phase="config.inputs",
        ) from exc
    if not isinstance(parsed, dict):
        raise _config_err(field, f"Expected top-level mapping in {field}.", phase="config.inputs")
    return parsed, raw_bytes, False


def _collect_problem_external_read_paths(
    effective_cfg: Mapping[str, Any],
) -> list[tuple[str, Any]]:
    """Collect all declared problem-level external file paths in lexicographic field order (pure stdlib)."""
    prob_cfg = effective_cfg.get("problem")
    if not isinstance(prob_cfg, Mapping):
        return []
    checks: list[tuple[str, Any]] = []
    if prob_cfg.get("init_vars_path") is not None:
        checks.append(("problem.init_vars_path", prob_cfg["init_vars_path"]))
    states = prob_cfg.get("states")
    if not isinstance(states, (list, tuple)):
        states = ()
    for si, st in enumerate(states):
        if not isinstance(st, Mapping):
            continue
        if st.get("user_ccd_path") is not None:
            checks.append((f"problem.states[{si}].user_ccd_path", st["user_ccd_path"]))
        chains = st.get("chains")
        if not isinstance(chains, (list, tuple)):
            chains = ()
        for ci, ch in enumerate(chains):
            if not isinstance(ch, Mapping):
                continue
            ch_kind = ch.get("kind")
            if ch_kind == "protein":
                for pk in ("paired_msa_path", "unpaired_msa_path"):
                    if ch.get(pk) is not None:
                        checks.append((f"problem.states[{si}].chains[{ci}].{pk}", ch[pk]))
                templates = ch.get("templates")
                if isinstance(templates, (list, tuple)):
                    for ti, tpl in enumerate(templates):
                        if isinstance(tpl, Mapping) and tpl.get("mmcif_path") is not None:
                            checks.append(
                                (f"problem.states[{si}].chains[{ci}].templates[{ti}].mmcif_path", tpl["mmcif_path"])
                            )
            elif ch_kind == "ligand":
                if ch.get("user_ccd_path") is not None:
                    checks.append((f"problem.states[{si}].chains[{ci}].user_ccd_path", ch["user_ccd_path"]))
        refs = st.get("reference_structures")
        if isinstance(refs, Mapping):
            for _rname, rspec in sorted(refs.items()):
                if isinstance(rspec, Mapping) and rspec.get("coordinates_path") is not None:
                    checks.append(
                        (f"problem.states[{si}].reference_structures.<name>.coordinates_path", rspec["coordinates_path"])
                    )
    return sorted(checks, key=lambda item: item[0])


def _path_is_blocked_by_structure_error(field_path: str, blockers: tuple[str, ...]) -> bool:
    """Return True iff ``field_path`` equals a blocker or lies inside a blocked container subtree."""
    for b in blockers:
        if field_path == b:
            return True
        if field_path.startswith(b) and field_path[len(b)] in (".", "["):
            return True
    return False


def _precheck_problem_external_reads(
    effective_cfg: Mapping[str, Any],
    *,
    blocked_paths: tuple[str, ...] = (),
) -> None:
    """Precheck determinable problem-level external file paths in lexicographic field-path order."""
    for field_path, raw_p in _collect_problem_external_read_paths(effective_cfg):
        if blocked_paths and _path_is_blocked_by_structure_error(field_path, blocked_paths):
            continue
        check_path_readable(raw_p, field=field_path, phase="read.inputs")


def _make_pre_merged_read_hook(*, check_weights_path: bool) -> Callable[..., None]:
    """Build a pure-stdlib READ hook run after path parsing/merge and before unrelated CONFIG checks."""

    def _hook(
        effective_cfg: Mapping[str, Any],
        *,
        blocked_paths: tuple[str, ...] = (),
    ) -> None:
        active_blockers = (
            blocked_paths
            if check_weights_path
            else tuple(b for b in blocked_paths if b != "model.weights_path")
        )
        if check_weights_path:
            model_cfg = effective_cfg.get("model")
            wpath = model_cfg.get("weights_path") if isinstance(model_cfg, Mapping) else None
            if wpath is not None and not _path_is_blocked_by_structure_error("model.weights_path", active_blockers):
                check_path_readable(
                    wpath,
                    field="model.weights_path",
                    allow_dir_or_file=True,
                    phase="read.weights",
                )
        _precheck_problem_external_reads(effective_cfg, blocked_paths=active_blockers)

    return _hook


def _make_extra_merged_check_hook(
    *,
    require_default_af3: bool,
    candidate_raw: Any = None,
    validate_candidate: bool = False,
    parsed_candidate_out: list[ValidatedCandidateInput | None] | None = None,
) -> Callable[[Mapping[str, Any], PrecisionPolicy | None, Any], None]:
    """Build a pure-stdlib hook collecting adapter-scoped & candidate CONFIG checks into merged_errs in lexical order."""

    def _hook(
        effective_cfg: Mapping[str, Any],
        precision_policy: PrecisionPolicy | None,
        merged_errs: Any,
    ) -> None:
        if validate_candidate:
            try:
                parsed = validate_candidate_input_contract(candidate_raw)
                if parsed_candidate_out is not None:
                    parsed_candidate_out[0] = parsed
            except HallucinationLabError as exc:
                if exc.diagnostic.code == ErrorCode.CONFIG and exc.diagnostic.phase == "config.version":
                    raise
                merged_errs.add_error(exc)
        if require_default_af3:
            model_cfg = effective_cfg.get("model")
            wpath = model_cfg.get("weights_path") if isinstance(model_cfg, Mapping) else None
            if wpath is None:
                merged_errs.add(
                    "model.weights_path",
                    "Official AF3 weights_path is required when no adapter instance is provided.",
                )
            if precision_policy is not None:
                violation = find_af3_precision_policy_violation(precision_policy)
                if violation is not None:
                    merged_errs.add(violation[0], violation[1])

    return _hook


def _build_problem_input_spec(
    effective_cfg: Mapping[str, Any],
    *,
    precision_policy: PrecisionPolicy,
    allow_zero_design_vars: bool = False,
    from_snapshot_problem_doc: Mapping[str, Any] | None = None,
    parent_run_dir: Path | None = None,
) -> tuple[Any, dict[str, Any], dict[str, bytes]]:
    """Build ``core.inputs.ProblemInputSpec`` and a self-contained ``problem_spec_doc``."""
    import numpy as np  # noqa: PLC0415
    from hallucination_lab.core.inputs import (  # noqa: PLC0415
        LigandChainInput,
        ProblemInputSpec,
        ProteinChainInput,
        StateInputSpec,
        TemplateInputSpec,
    )

    input_blobs: dict[str, bytes] = {}

    if from_snapshot_problem_doc is not None:
        prob_doc = _thaw_api(from_snapshot_problem_doc)
    else:
        prob_cfg = _thaw_api(effective_cfg["problem"])
        run_cfg = effective_cfg["run"]

        # Precheck all declared problem-level external file paths in lexicographic field-path order (READ)
        _precheck_problem_external_reads(effective_cfg)

        # Resolve any external files NOW (strict READ classification before CONTRACT/DESTINATION)
        resolved_init_vars: dict[str, Any] | None = None
        init_vars_blob_rel: str | None = None
        if prob_cfg.get("init_vars_path") is not None:
            iv_path = Path(prob_cfg["init_vars_path"])
            iv_map, raw_b, iv_is_npz = _load_structured_array_file(iv_path, field="problem.init_vars_path")
            b_sha = hashlib.sha256(raw_b).hexdigest()
            input_blobs[b_sha] = raw_b
            init_vars_blob_rel = problem_blob_relpath(b_sha)
            if iv_is_npz:
                iv_plain = {
                    k: _array_to_json_list(v, field="problem.init_vars_path", allow_bool=False)
                    for k, v in sorted(iv_map.items(), key=lambda kv: str(kv[0]))
                }
            else:
                iv_plain = iv_map
            active_iv_dtype = (
                precision_policy.param_dtype
                if prob_cfg.get("init_mode") == "explicit" and bool(prob_cfg.get("design_vars"))
                else None
            )
            resolved_init_vars = validate_init_vars_mapping(
                iv_plain,
                field="problem.init_vars_path",
                phase="config.inputs",
                param_dtype=active_iv_dtype,
            )
        elif prob_cfg.get("init_vars") is not None:
            resolved_init_vars = _thaw_api(prob_cfg["init_vars"])

        resolved_states: list[dict[str, Any]] = []
        for si, st in enumerate(prob_cfg["states"]):
            st_copy = dict(st)
            if st.get("user_ccd_path") is not None:
                txt, raw_b = _read_utf8_text_input(
                    st["user_ccd_path"], field=f"problem.states[{si}].user_ccd_path"
                )
                input_blobs[hashlib.sha256(raw_b).hexdigest()] = raw_b
                st_copy["user_ccd_mmcif"] = txt
                st_copy["user_ccd_path"] = None

            new_chains: list[dict[str, Any]] = []
            for ci, ch in enumerate(st["chains"]):
                ch_copy = dict(ch)
                if ch["kind"] == "protein":
                    for msa_k in ("unpaired_msa", "paired_msa"):
                        pk = f"{msa_k}_path"
                        if ch.get(pk) is not None:
                            txt, raw_b = _read_utf8_text_input(
                                ch[pk], field=f"problem.states[{si}].chains[{ci}].{pk}"
                            )
                            input_blobs[hashlib.sha256(raw_b).hexdigest()] = raw_b
                            ch_copy[msa_k] = txt
                            ch_copy[pk] = None
                    new_tpls: list[dict[str, Any]] = []
                    for ti, tpl in enumerate(ch.get("templates", [])):
                        tpl_copy = dict(tpl)
                        if tpl.get("mmcif_path") is not None:
                            txt, raw_b = _read_utf8_text_input(
                                tpl["mmcif_path"],
                                field=f"problem.states[{si}].chains[{ci}].templates[{ti}].mmcif_path",
                            )
                            input_blobs[hashlib.sha256(raw_b).hexdigest()] = raw_b
                            tpl_copy["mmcif"] = txt
                            tpl_copy["mmcif_path"] = None
                        new_tpls.append(tpl_copy)
                    ch_copy["templates"] = new_tpls
                else:
                    if ch.get("user_ccd_path") is not None:
                        txt, raw_b = _read_utf8_text_input(
                            ch["user_ccd_path"],
                            field=f"problem.states[{si}].chains[{ci}].user_ccd_path",
                        )
                        input_blobs[hashlib.sha256(raw_b).hexdigest()] = raw_b
                        ch_copy["user_ccd_mmcif"] = txt
                        ch_copy["user_ccd_path"] = None
                new_chains.append(ch_copy)
            st_copy["chains"] = new_chains

            new_refs: dict[str, dict[str, Any]] = {}
            for rname, rspec in sorted(st.get("reference_structures", {}).items()):
                r_copy = dict(rspec)
                if rspec.get("coordinates_path") is not None:
                    coords_field = f"problem.states[{si}].reference_structures.<name>.coordinates_path"
                    mask_field = f"problem.states[{si}].reference_structures.<name>.atom_mask"
                    r_map, raw_b, r_is_npz = _load_structured_array_file(
                        Path(rspec["coordinates_path"]),
                        field=coords_field,
                    )
                    input_blobs[hashlib.sha256(raw_b).hexdigest()] = raw_b
                    if "coordinates" not in r_map:
                        raise _config_err(
                            coords_field,
                            "Reference structure file must contain 'coordinates'.",
                        )
                    raw_coords = (
                        _array_to_json_list(r_map["coordinates"], field=coords_field, allow_bool=False)
                        if r_is_npz
                        else r_map["coordinates"]
                    )
                    norm_coords, coords_shape = validate_reference_coordinates(
                        raw_coords,
                        field=coords_field,
                        phase="config.inputs",
                    )
                    r_copy["coordinates"] = norm_coords
                    if r_copy.get("atom_mask") is None:
                        if "atom_mask" not in r_map:
                            raise _config_err(
                                mask_field,
                                "Reference structure file requires 'atom_mask'.",
                            )
                        raw_mask = (
                            _array_to_json_list(r_map["atom_mask"], field=mask_field, allow_bool=True)
                            if r_is_npz
                            else r_map["atom_mask"]
                        )
                    else:
                        raw_mask = r_copy["atom_mask"]
                    norm_mask, _ = validate_reference_atom_mask(
                        raw_mask,
                        expected_shape=coords_shape[:-1],
                        field=mask_field,
                        phase="config.inputs",
                    )
                    r_copy["atom_mask"] = norm_mask
                    r_copy["coordinates_path"] = None
                new_refs[str(rname)] = r_copy
            st_copy["reference_structures"] = new_refs
            resolved_states.append(st_copy)

        model_cfg = effective_cfg.get("model", {})
        prob_doc = {
            "version": SCHEMA_VERSION,
            "aa_alphabet": list(prob_cfg["aa_alphabet"]),
            "root_seed": int(run_cfg["root_seed"]),
            "msa_sampling": str(model_cfg.get("msa_sampling", "af3")),
            "msa_num_msa": int(model_cfg.get("num_msa", 1024)),
            "init_mode": str(prob_cfg["init_mode"]),
            "init_std": float(prob_cfg["init_std"]),
            "init_sequence_logit": float(prob_cfg["init_sequence_logit"]),
            "init_sequences": prob_cfg.get("init_sequences"),
            "init_vars": resolved_init_vars,
            "init_vars_blob_rel": init_vars_blob_rel,
            "design_vars": {str(k): int(v) for k, v in sorted(prob_cfg.get("design_vars", {}).items())},
            "states": resolved_states,
            "allow_zero_design_vars": bool(allow_zero_design_vars),
        }

    # Materialize core dataclasses from self-contained prob_doc
    state_specs: list[StateInputSpec] = []
    for si, st in enumerate(prob_doc["states"]):
        chain_objs: list[ProteinChainInput | LigandChainInput] = []
        for ch in st["chains"]:
            if ch["kind"] == "protein":
                fixed_map = (
                    None
                    if ch.get("fixed_residues") is None
                    else {int(k): str(v) for k, v in ch["fixed_residues"].items()}
                )
                tpl_objs: list[TemplateInputSpec] = []
                for tpl in ch.get("templates", []):
                    if "query_to_template_map" in tpl and tpl["query_to_template_map"] is not None:
                        q2t = {int(k): int(v) for k, v in tpl["query_to_template_map"].items()}
                    else:
                        q2t = {int(q): int(t) for q, t in zip(tpl["query_indices"], tpl["template_indices"])}
                    tpl_objs.append(TemplateInputSpec(mmcif=str(tpl["mmcif"]), query_to_template_map=q2t))
                chain_objs.append(
                    ProteinChainInput(
                        chain_id=str(ch["chain_id"]),
                        business_entity_id=ch.get("business_entity_id"),
                        copy_index=int(ch.get("copy_index", 1)),
                        sequence=ch.get("sequence"),
                        length=None if ch.get("length") is None else int(ch["length"]),
                        fixed_residues=fixed_map,
                        unpaired_msa=str(ch.get("unpaired_msa", "")),
                        paired_msa=str(ch.get("paired_msa", "")),
                        homolog_site_mask=ch.get("homolog_site_mask"),
                        templates=tuple(tpl_objs),
                        ptms=(),
                    )
                )
            else:
                lig_spec = LigandSpec(
                    kind=ch["ligand_kind"],
                    ccd_ids=tuple(ch.get("ccd_ids", ())),
                    smiles=ch.get("smiles"),
                    user_ccd_mmcif=ch.get("user_ccd_mmcif"),
                    description=ch.get("description"),
                )
                chain_objs.append(
                    LigandChainInput(
                        chain_id=str(ch["chain_id"]),
                        ligand_spec=lig_spec,
                        business_entity_id=ch.get("business_entity_id"),
                        copy_index=int(ch.get("copy_index", 1)),
                    )
                )

        binding_objs = tuple(
            DesignBinding(
                var_id=str(b["var_id"]),
                var_indices=tuple(int(i) for i in b["var_indices"]),
                chain_id=str(b["chain_id"]),
                residue_indices=tuple(int(i) for i in b["residue_indices"]),
            )
            for b in st.get("design_bindings", [])
        )
        bonded_objs = tuple(
            (
                (str(pair[0][0]), int(pair[0][1]), str(pair[0][2])),
                (str(pair[1][0]), int(pair[1][1]), str(pair[1][2])),
            )
            for pair in st.get("bonded_atom_pairs", [])
        )
        ref_objs: dict[str, ReferenceStructure] = {}
        for rname, rspec in sorted(st.get("reference_structures", {}).items()):
            try:
                norm_coords, coords_shape = validate_reference_coordinates(
                    rspec["coordinates"],
                    field=f"problem.states[{si}].reference_structures.<name>.coordinates",
                    phase="config.inputs",
                )
                norm_mask, _ = validate_reference_atom_mask(
                    rspec["atom_mask"],
                    expected_shape=coords_shape[:-1],
                    field=f"problem.states[{si}].reference_structures.<name>.atom_mask",
                    phase="config.inputs",
                )
            except (KeyError, HallucinationLabError) as exc:
                if from_snapshot_problem_doc is not None:
                    raise _integrity_err(
                        "config/problem_spec.json",
                        "Parent problem_spec.json contains invalid reference structure coordinates or atom_mask.",
                        phase="resume.integrity",
                    ) from exc
                if isinstance(exc, HallucinationLabError):
                    raise
                raise _config_err(
                    f"problem.states[{si}].reference_structures.<name>.coordinates",
                    "Reference structure is missing required coordinates or atom_mask.",
                    phase="config.inputs",
                ) from exc
            coords_arr = np.asarray(norm_coords, dtype=np.float32)
            mask_arr = np.asarray(norm_mask, dtype=np.bool_)
            ref_objs[str(rname)] = ReferenceStructure(
                name=str(rname),
                coordinates=coords_arr,
                atom_mask=mask_arr,
                token_indices=(
                    None if rspec.get("token_indices") is None else tuple(int(x) for x in rspec["token_indices"])
                ),
                metadata=dict(rspec.get("metadata", {})),
            )

        state_specs.append(
            StateInputSpec(
                state_id=str(st["state_id"]),
                chains=tuple(chain_objs),
                design_bindings=binding_objs,
                bonded_atom_pairs=bonded_objs,
                user_ccd_mmcif=st.get("user_ccd_mmcif"),
                reference_structures=ref_objs,
                need_msa_pairing=st.get("need_msa_pairing"),
                resolve_msa_overlaps=bool(st.get("resolve_msa_overlaps", True)),
                max_templates=int(st.get("max_templates", 4)),
                msa_crop_size=int(st.get("msa_crop_size", 16384)),
                max_paired_sequence_per_species=int(st.get("max_paired_sequence_per_species", 600)),
                token_buckets=(
                    None if st.get("token_buckets") is None else tuple(int(b) for b in st["token_buckets"])
                ),
                feature_seed=st.get("feature_seed"),
                conformer_max_iterations=st.get("conformer_max_iterations"),
                ref_max_modified_date=st.get("ref_max_modified_date"),
                drop_ligand_leaving_atoms=bool(st.get("drop_ligand_leaving_atoms", True)),
                fix_standalone_glycans=bool(st.get("fix_standalone_glycans", False)),
            )
        )

    if prob_doc.get("init_vars") is None:
        init_vars_np = None
    else:
        try:
            active_doc_iv_dtype = (
                precision_policy.param_dtype
                if prob_doc.get("init_mode") == "explicit" and bool(prob_doc.get("design_vars"))
                else None
            )
            validated_init = validate_init_vars_mapping(
                prob_doc["init_vars"],
                field="problem.init_vars",
                phase="config.inputs",
                param_dtype=active_doc_iv_dtype,
            )
        except HallucinationLabError as exc:
            if from_snapshot_problem_doc is not None:
                raise _integrity_err(
                    "config/problem_spec.json",
                    "Parent problem_spec.json contains invalid init_vars.",
                    phase="resume.integrity",
                ) from exc
            raise
        init_vars_np = {str(k): np.asarray(v, dtype=np.float64) for k, v in validated_init.items()}
    raw_init_seqs = prob_doc.get("init_sequences")
    if raw_init_seqs is not None:
        if not isinstance(raw_init_seqs, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in raw_init_seqs.items()
        ):
            if from_snapshot_problem_doc is not None:
                raise _integrity_err(
                    "config/problem_spec.json",
                    "Parent problem_spec.json contains malformed init_sequences.",
                    phase="resume.integrity",
                )
            raise _config_err(
                "problem.init_sequences",
                "problem.init_sequences must map string var_id to string sequence.",
                phase="config.inputs",
            )
        declared_dv = set(prob_doc["design_vars"].keys())
        if any(k not in declared_dv for k in raw_init_seqs.keys()):
            if from_snapshot_problem_doc is not None:
                raise _integrity_err(
                    "config/problem_spec.json",
                    "Parent problem_spec.json init_sequences references undeclared design variable.",
                    phase="resume.integrity",
                )
            raise _config_err(
                "problem.init_sequences",
                "problem.init_sequences contains undeclared design variable key.",
                phase="config.merged",
            )
    model_eff_for_spec = effective_cfg.get("model", {}) if isinstance(effective_cfg, Mapping) else {}
    eff_msa_sampling = str(prob_doc.get("msa_sampling", model_eff_for_spec.get("msa_sampling", "af3")))
    eff_msa_num_msa = int(prob_doc.get("msa_num_msa", model_eff_for_spec.get("num_msa", 1024)))
    spec = ProblemInputSpec(
        states=tuple(state_specs),
        design_vars=dict(prob_doc["design_vars"]),
        aa_alphabet=tuple(prob_doc["aa_alphabet"]),
        root_seed=int(prob_doc["root_seed"]),
        init_mode=prob_doc["init_mode"],
        init_vars=init_vars_np,
        init_sequences=prob_doc.get("init_sequences"),
        init_std=float(prob_doc["init_std"]),
        init_sequence_logit=float(prob_doc["init_sequence_logit"]),
        precision_policy=precision_policy,
        allow_zero_design_vars=bool(allow_zero_design_vars),
        msa_sampling=eff_msa_sampling,  # type: ignore[arg-type]
        msa_num_msa=eff_msa_num_msa,
    )
    return spec, prob_doc, input_blobs


def _validate_prepared_init_vars_finite(
    prepared: PreparedProblem,
    *,
    phase: str = "config.inputs",
    code: ErrorCode = ErrorCode.CONFIG,
) -> None:
    """Verify actual prepared.init_vars contain strictly finite values under active param_dtype."""
    if not prepared.init_vars:
        return
    import numpy as np  # noqa: PLC0415

    for _vid, arr in sorted(prepared.init_vars.items(), key=lambda kv: str(kv[0])):
        np_arr = np.asarray(arr)
        if str(np_arr.dtype) == "bfloat16":
            raw_u16 = np.ascontiguousarray(np_arr).view(np.uint16)
            all_finite = bool(np.all((raw_u16 & np.uint16(0x7F80)) != np.uint16(0x7F80)))
        else:
            all_finite = bool(np.all(np.isfinite(np_arr)))
        if not all_finite:
            raise HallucinationLabError(
                Diagnostic(
                    code=code,
                    phase=phase,
                    field="problem.init_vars",
                    impact="Initialized design variables contain non-finite values under active precision policy.",
                    message="Prepared initial design variables contain non-finite values.",
                )
            )


def _to_param_curve_or_val(val: Any) -> Any:
    if isinstance(val, Mapping):
        from hallucination_lab.core.schedule import ParamCurve  # noqa: PLC0415

        return ParamCurve(
            start=float(val["start"]),
            end=float(val["end"]),
            curve=val["curve"],
            endpoint_convention=val["endpoint_convention"],
        )
    return val


def _resolve_bias_numpy_dtype(
    *,
    precision_policy: PrecisionPolicy | None = None,
    param_dtype_name: str | None = None,
) -> Any:
    """Choose host NumPy float dtype for aa_bias respecting explicit precision policy (never truncate float64)."""
    import numpy as np  # noqa: PLC0415

    eff_name = precision_policy.param_dtype if precision_policy is not None else param_dtype_name
    if eff_name is None or eff_name == "float64":
        return np.float64
    # core/schedule.py:_canonicalize_for_digest requires .tolist() to emit standard Python floats
    # (ml_dtypes.bfloat16 is not a Python float). float32 is exact for float32 and lossless for bfloat16,
    # and core/pytree.py:normalize_aa_bias casts explicitly to PrecisionPolicy.param_dtype.
    if eff_name in ("float32", "bfloat16"):
        return np.float32
    return np.float64


def _coerce_aa_bias(
    val: Any,
    *,
    precision_policy: PrecisionPolicy | None = None,
    param_dtype_name: str | None = None,
) -> Any:
    """Coerce global (20,) or per-VarId Mapping[VarId, (L_v, 20)] aa_bias respecting precision policy."""
    if val is None:
        return None
    import numpy as np  # noqa: PLC0415

    target_dtype = _resolve_bias_numpy_dtype(
        precision_policy=precision_policy,
        param_dtype_name=param_dtype_name,
    )

    def _to_arr(item: Any, field_name: str) -> Any:
        if _contains_python_bool(item):
            raise _config_err(
                field_name,
                f"{field_name} must be a finite numeric array (booleans are not allowed).",
                phase="config.schedule",
            )
        try:
            raw_arr = np.asarray(item)
        except (TypeError, ValueError) as exc:
            raise _config_err(
                field_name,
                f"Invalid numeric array for {field_name} ({type(exc).__name__}).",
                phase="config.schedule",
            ) from exc
        raw_dname = str(raw_arr.dtype)
        if (
            raw_arr.dtype == object
            or np.issubdtype(raw_arr.dtype, np.bool_)
            or not (
                raw_dname == "bfloat16"
                or np.issubdtype(raw_arr.dtype, np.floating)
                or np.issubdtype(raw_arr.dtype, np.integer)
            )
        ):
            raise _config_err(
                field_name,
                f"{field_name} must be a finite numeric array (got non-numeric dtype).",
                phase="config.schedule",
            )
        arr = raw_arr.astype(target_dtype, copy=False)
        if not bool(np.all(np.isfinite(arr))):
            raise _config_err(
                field_name,
                f"{field_name} must contain only finite numeric values.",
                phase="config.schedule",
            )
        return arr

    if isinstance(val, Mapping):
        return {
            str(k): _to_arr(v, "aa_bias")
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    return _to_arr(val, "aa_bias")


def _coerce_allowed_aa_mask(val: Any) -> Any:
    """Coerce per-VarId Mapping[VarId, BoolArray] allowed_aa_mask (rejects non-mapping values)."""
    if val is None:
        return None
    import numpy as np  # noqa: PLC0415

    if not isinstance(val, Mapping):
        raise _config_err(
            "allowed_aa_mask",
            "allowed_aa_mask must be a mapping from var_id to boolean mask arrays.",
            phase="config.schedule",
        )
    out: dict[str, Any] = {}
    for k, v in sorted(val.items(), key=lambda kv: str(kv[0])):
        if isinstance(v, (list, tuple)) and not _all_python_bool(v):
            raise _config_err(
                "allowed_aa_mask",
                "allowed_aa_mask entries must contain strict booleans only.",
                phase="config.schedule",
            )
        try:
            arr = np.asarray(v)
        except (TypeError, ValueError) as exc:
            raise _config_err(
                "allowed_aa_mask",
                f"Invalid boolean mask for allowed_aa_mask ({type(exc).__name__}).",
                phase="config.schedule",
            ) from exc
        if arr.dtype != np.bool_:
            raise _config_err(
                "allowed_aa_mask",
                "allowed_aa_mask entries must have bool dtype.",
                phase="config.schedule",
            )
        out[str(k)] = arr
    return out


def _build_schedule_phase_spec(
    raw: Mapping[str, Any],
    *,
    precision_policy: PrecisionPolicy | None = None,
    param_dtype_name: str | None = None,
) -> Any:
    from hallucination_lab.core.schedule import SchedulePhaseSpec  # noqa: PLC0415

    return SchedulePhaseSpec(
        phase_id=str(raw["phase_id"]),
        steps=int(raw.get("steps", 1)),
        mode=raw.get("mode", "auto"),
        alpha=_to_param_curve_or_val(raw.get("alpha", 2.0)),
        temperature=_to_param_curve_or_val(raw.get("temperature", 1.0)),
        soft_weight=_to_param_curve_or_val(raw.get("soft_weight", 1.0)),
        hard_weight=_to_param_curve_or_val(raw.get("hard_weight", 0.0)),
        atomic_feature_mode=raw.get("atomic_feature_mode", "dynamic_argmax"),
        recycle_count=_to_param_curve_or_val(raw.get("recycle_count", 0)),
        recycle_grad_mode=raw.get("recycle_grad_mode", "full"),
        bias_placement=raw.get("bias_placement", "pre_temp"),
        discrete_projection_mode=raw.get("discrete_projection_mode", "logits_argmax"),
        ste_backend=raw.get("ste_backend", "softmax"),
        logits_mask_zero=bool(raw.get("logits_mask_zero", True)),
        token_seq_source=raw.get("token_seq_source", "pseudo"),
        msa_query_source=raw.get("msa_query_source", "pseudo"),
        profile_source=raw.get("profile_source", "pseudo"),
        msa_query_grad=bool(raw.get("msa_query_grad", True)),
        profile_grad=bool(raw.get("profile_grad", True)),
        aa_bias=_coerce_aa_bias(
            raw.get("aa_bias"),
            precision_policy=precision_policy,
            param_dtype_name=param_dtype_name,
        ),
        allowed_aa_mask=_coerce_allowed_aa_mask(raw.get("allowed_aa_mask")),
        learning_rate=_to_param_curve_or_val(raw.get("learning_rate")),
        step_scale=_to_param_curve_or_val(raw.get("step_scale", 1.0)),
        temp_lr_scaling=bool(raw.get("temp_lr_scaling", False)),
        loss_params=_thaw_api(raw.get("loss_params", {})),
        opt_params=_thaw_api(raw.get("opt_params", {})),
    )


def _validate_schedule_rep_constraints(
    schedule: ScheduleProtocol,
    prepared: PreparedProblem,
) -> None:
    """Cross-check schedule aa_bias and allowed_aa_mask against DesignSpace BEFORE destination claim/weights load."""
    import numpy as np  # noqa: PLC0415

    checks: list[tuple[str, Any, Any]] = []
    base = getattr(schedule, "_base", schedule)
    phases = getattr(base, "phases", None)
    if phases is not None:
        for idx, ph in enumerate(phases):
            checks.append(
                (
                    f"schedule.phases[{idx}]",
                    getattr(ph, "aa_bias", None),
                    getattr(ph, "allowed_aa_mask", None),
                )
            )
        term_spec = getattr(base, "terminal_spec", None)
        if term_spec is not None:
            checks.append(
                (
                    "schedule.terminal_spec",
                    getattr(term_spec, "aa_bias", None),
                    getattr(term_spec, "allowed_aa_mask", None),
                )
            )
    init_state = schedule.initial_state()
    checks.append(
        (
            "schedule.initial_state",
            init_state.rep_params.aa_bias,
            init_state.rep_params.allowed_aa_mask,
        )
    )

    for prefix, aa_bias, allowed_aa_mask in checks:
        if aa_bias is not None:
            try:
                validate_aa_bias_shapes(aa_bias, prepared.design_space)
            except (ValueError, TypeError) as exc:
                raise _contract_err(
                    f"{prefix}.aa_bias",
                    "Schedule aa_bias keys or array shape disagree with configured DesignSpace.",
                    phase="api.contract.schedule",
                ) from exc
        if allowed_aa_mask is not None:
            try:
                validate_allowed_aa_mask_shapes(allowed_aa_mask, prepared.design_space)
            except (ValueError, TypeError) as exc:
                raise _contract_err(
                    f"{prefix}.allowed_aa_mask",
                    "Schedule allowed_aa_mask keys or array shape disagree with configured DesignSpace.",
                    phase="api.contract.schedule",
                ) from exc
            for _vid, mask in sorted(allowed_aa_mask.items(), key=lambda kv: str(kv[0])):
                arr = np.asarray(mask, dtype=np.bool_)
                if not bool(np.all(np.any(arr, axis=-1))):
                    raise _contract_err(
                        f"{prefix}.allowed_aa_mask",
                        "Schedule allowed_aa_mask has at least one position with zero allowed amino acids.",
                        phase="api.contract.schedule",
                    )


def _build_schedule(
    effective_cfg: Mapping[str, Any],
    *,
    precision_policy: PrecisionPolicy | None = None,
) -> tuple[ScheduleProtocol, dict[str, Any]]:
    """Build ``ScheduleProtocol`` from resolved ``[schedule]`` configuration."""
    from hallucination_lab.core.schedule import (  # noqa: PLC0415
        AdaptivePlateauSchedule,
        PhasedSchedule,
        bindcraft2_3stage_schedule,
        colabdesign_3stage_schedule,
        constant_schedule,
        switchcraft_4stage_schedule,
    )

    prec_cfg = effective_cfg.get("precision")
    param_dtype_name = (
        str(prec_cfg["param_dtype"])
        if precision_policy is None and isinstance(prec_cfg, Mapping) and "param_dtype" in prec_cfg
        else None
    )
    sched_cfg = _thaw_api(effective_cfg["schedule"])
    kind = str(sched_cfg.get("kind", "phased"))

    if kind == "phased":
        phases = tuple(
            _build_schedule_phase_spec(
                p,
                precision_policy=precision_policy,
                param_dtype_name=param_dtype_name,
            )
            for p in sched_cfg.get("phases", [])
        )
        term_raw = sched_cfg.get("terminal_spec")
        term_spec = (
            None
            if term_raw is None
            else _build_schedule_phase_spec(
                term_raw,
                precision_policy=precision_policy,
                param_dtype_name=param_dtype_name,
            )
        )
        base_sched: ScheduleProtocol = PhasedSchedule(
            phases=phases,
            terminal_rule=sched_cfg.get("terminal_rule", "last_phase_end"),
            terminal_spec=term_spec,
        )
    elif kind == "constant":
        rp_kwargs: dict[str, Any] = {}
        for rk in (
            "mode", "alpha", "temperature", "soft_weight", "hard_weight",
            "bias_placement", "discrete_projection_mode", "ste_backend",
            "logits_mask_zero", "token_seq_source", "msa_query_source",
            "profile_source", "msa_query_grad", "profile_grad",
        ):
            if rk in sched_cfg:
                rp_kwargs[rk] = sched_cfg[rk]
        if "aa_bias" in sched_cfg:
            rp_kwargs["aa_bias"] = _coerce_aa_bias(
                sched_cfg["aa_bias"],
                precision_policy=precision_policy,
                param_dtype_name=param_dtype_name,
            )
        if "allowed_aa_mask" in sched_cfg:
            rp_kwargs["allowed_aa_mask"] = _coerce_allowed_aa_mask(sched_cfg["allowed_aa_mask"])
        rp = SeqRepresentationParams(**rp_kwargs)
        base_sched = constant_schedule(
            total_steps=int(sched_cfg["total_steps"]),
            rep_params=rp,
            atomic_feature_mode=sched_cfg.get("atomic_feature_mode", "dynamic_argmax"),
            recycle_count=int(sched_cfg.get("recycle_count", 0)),
            recycle_grad_mode=sched_cfg.get("recycle_grad_mode", "full"),
            learning_rate=sched_cfg.get("learning_rate"),
            loss_params=sched_cfg.get("loss_params"),
            opt_params=sched_cfg.get("opt_params"),
            phase_id=str(sched_cfg.get("phase_id", "constant")),
        )
    elif kind == "colabdesign_3stage":
        kw = {
            k: v for k, v in sched_cfg.items()
            if k not in ("kind", "adaptive_plateau", "aa_bias", "allowed_aa_mask")
        }
        if "aa_bias" in sched_cfg:
            kw["aa_bias"] = _coerce_aa_bias(
                sched_cfg["aa_bias"],
                precision_policy=precision_policy,
                param_dtype_name=param_dtype_name,
            )
        if "allowed_aa_mask" in sched_cfg:
            kw["allowed_aa_mask"] = _coerce_allowed_aa_mask(sched_cfg["allowed_aa_mask"])
        base_sched = colabdesign_3stage_schedule(**kw)
    elif kind == "bindcraft2_3stage":
        kw = {
            k: v for k, v in sched_cfg.items()
            if k not in ("kind", "adaptive_plateau", "aa_bias", "allowed_aa_mask")
        }
        if "aa_bias" in sched_cfg:
            kw["aa_bias"] = _coerce_aa_bias(
                sched_cfg["aa_bias"],
                precision_policy=precision_policy,
                param_dtype_name=param_dtype_name,
            )
        if "allowed_aa_mask" in sched_cfg:
            kw["allowed_aa_mask"] = _coerce_allowed_aa_mask(sched_cfg["allowed_aa_mask"])
        base_sched = bindcraft2_3stage_schedule(**kw)
    elif kind == "switchcraft_4stage":
        kw = {
            k: v for k, v in sched_cfg.items()
            if k not in ("kind", "adaptive_plateau", "aa_bias", "allowed_aa_mask")
        }
        if "aa_bias" in sched_cfg:
            kw["aa_bias"] = _coerce_aa_bias(
                sched_cfg["aa_bias"],
                precision_policy=precision_policy,
                param_dtype_name=param_dtype_name,
            )
        if "allowed_aa_mask" in sched_cfg:
            kw["allowed_aa_mask"] = _coerce_allowed_aa_mask(sched_cfg["allowed_aa_mask"])
        base_sched = switchcraft_4stage_schedule(**kw)
    else:
        raise _config_err("schedule.kind", "Unsupported schedule.kind.")

    ap = sched_cfg.get("adaptive_plateau")
    if isinstance(ap, Mapping) and ap.get("enabled", True):
        sched: ScheduleProtocol = AdaptivePlateauSchedule(
            base_schedule=base_sched,
            patience=int(ap.get("patience", 3)),
            decay_factor=float(ap.get("decay_factor", 0.5)),
            min_lr_multiplier=float(ap.get("min_lr_multiplier", 0.05)),
            min_delta=float(ap.get("min_delta", 1e-6)),
        )
    else:
        sched = base_sched
    from hallucination_lab.core.schedule import get_schedule_spec_digest  # noqa: PLC0415

    sched_dig = get_schedule_spec_digest(sched, phase="schedule.spec_digest") or ""
    return sched, {
        "version": SCHEMA_VERSION,
        **sched_cfg,
        "planned_total_steps": int(sched.total_steps),
        "schedule_spec_digest": sched_dig,
    }


def _build_eval_protocol_from_cfg(
    resolved_config: ResolvedConfig,
    eval_loss_fn: LossProtocol,
) -> EvalProtocol:
    eval_cfg = resolved_config.effective["eval"]
    meta = eval_loss_fn.metadata
    return EvalProtocol(
        atomic_feature_mode=eval_cfg["atomic_feature_mode"],
        recycle_count=int(eval_cfg["recycle_count"]),
        eval_rng_policy=eval_cfg["rng_policy"],
        eval_direction=meta.direction,
        precision_policy=resolved_config.precision_policy,
        loss_id=meta.loss_id,
        loss_version=meta.loss_version,
        loss_params=_thaw_api(meta.params),
        comparability_scope=meta.comparability_scope,
    )


def _validate_default_af3_precision_policy(
    precision_policy: PrecisionPolicy,
    *,
    phase: str = "config.merged",
) -> None:
    """Validate default official AF3 adapter precision capability (stdlib-only, zero weights/JAX)."""
    violation = find_af3_precision_policy_violation(precision_policy)
    if violation is not None:
        field, message = violation
        raise _config_err(field, message, phase=phase)


def _resolve_model_impl_and_cgp(
    resolved_config: ResolvedConfig,
    *,
    from_saved_snapshot: bool = False,
) -> tuple[str, str | None]:
    """Resolve (implementation, cuda_grad_precision) preserving legacy saved snapshot semantics."""
    model_cfg = resolved_config.effective["model"]
    fallback_impl = (
        legacy_default_implementation_for_tier(resolved_config.precision_policy.tier)
        if from_saved_snapshot
        else default_implementation_for_tier(resolved_config.precision_policy.tier)
    )
    impl = str(model_cfg.get("implementation") or fallback_impl)
    if impl not in CUDA_IMPLEMENTATIONS:
        return impl, None
    raw_cgp = model_cfg.get("cuda_grad_precision")
    if raw_cgp is None and from_saved_snapshot:
        # Older snapshots omitted or nulled cuda_grad_precision to mean BF16.
        return impl, LEGACY_DEFAULT_CUDA_GRAD_PRECISION
    return impl, (None if raw_cgp is None else str(raw_cgp))


def _load_or_validate_adapter(
    *,
    resolved_config: ResolvedConfig,
    adapter: AF3AdapterProtocol | None,
    load_weights: bool,
    phase: str = "precision",
    check_msa_sampling_match: bool = True,
    precheck_problem_reads: bool = False,
    from_saved_snapshot: bool = False,
) -> AF3AdapterProtocol | None:
    """Validate injected adapter PrecisionPolicy/MSA strategy (CONTRACT) or default AF3 READ (weights/problem) -> CONFIG (weights/precision) & load."""
    model_cfg = resolved_config.effective["model"]
    cfg_msa_sampling = str(model_cfg.get("msa_sampling", "af3"))
    cfg_num_msa = int(model_cfg["num_msa"])
    cfg_compute_backend = str(model_cfg.get("compute_backend", "native"))
    cfg_execution_mode = str(model_cfg.get("execution_mode", "auto"))
    cfg_implementation, cfg_cuda_grad_precision = _resolve_model_impl_and_cgp(
        resolved_config, from_saved_snapshot=from_saved_snapshot
    )
    if adapter is not None:
        from hallucination_lab.core.loss import (  # noqa: PLC0415
            validate_adapter_compute_backend,
            validate_adapter_cuda_grad_precision,
            validate_adapter_execution_mode,
            validate_adapter_implementation,
            validate_adapter_msa_config,
            validate_adapter_precision_policy,
        )

        validate_adapter_precision_policy(
            adapter,
            resolved_config.precision_policy,
            phase=phase,
        )
        validate_adapter_msa_config(
            adapter,
            expected_msa_sampling=cfg_msa_sampling,  # type: ignore[arg-type]
            expected_num_msa=cfg_num_msa,
            phase=phase,
            check_match=check_msa_sampling_match,
        )
        validate_adapter_compute_backend(
            adapter,
            expected_compute_backend=cfg_compute_backend,  # type: ignore[arg-type]
            phase=phase,
            check_match=check_msa_sampling_match,
        )
        validate_adapter_execution_mode(
            adapter,
            expected_execution_mode=cfg_execution_mode,  # type: ignore[arg-type]
            phase=phase,
            check_match=check_msa_sampling_match,
        )
        validate_adapter_implementation(
            adapter,
            expected_implementation=cfg_implementation,  # type: ignore[arg-type]
            phase=phase,
            check_match=check_msa_sampling_match,
        )
        validate_adapter_cuda_grad_precision(
            adapter,
            expected_implementation=cfg_implementation,  # type: ignore[arg-type]
            expected_cuda_grad_precision=cfg_cuda_grad_precision,
            phase=phase,
            check_match=check_msa_sampling_match,
        )
        return adapter
    wpath = model_cfg.get("weights_path")
    # Error order: READ (model.weights_path < problem.*) before CONFIG (model.weights_path None < precision.*)
    if wpath is not None:
        check_path_readable(wpath, field="model.weights_path", allow_dir_or_file=True, phase="read.weights")
    if precheck_problem_reads:
        _precheck_problem_external_reads(resolved_config.effective)
    if wpath is None:
        raise _config_err(
            "model.weights_path",
            "Official AF3 weights_path is required when no adapter instance is provided.",
            phase="config.merged",
        )
    _validate_default_af3_precision_policy(
        resolved_config.precision_policy,
        phase="config.merged",
    )
    if not load_weights:
        return None
    configure_deterministic_xla_flags()
    from hallucination_lab.core.af3_adapter import AF3Adapter  # noqa: PLC0415

    fast_cuda_disable_reason: str | None = None
    if cfg_implementation in CUDA_IMPLEMENTATIONS and cfg_compute_backend == "pr2_m2":

        fast_cuda_disable_reason = find_fast_cuda_config_incompatibility(resolved_config.effective)

    cfg_explicit_tier = (
        resolved_config.sources.get("precision.tier", "default") in ("config", "override")
    )
    cfg_explicit_impl = (
        resolved_config.sources.get("model.implementation", "default") in ("config", "override")
    )
    return AF3Adapter.from_weights(
        wpath,
        resolved_config.precision_policy,
        model_name=model_cfg.get("model_name"),
        num_msa=cfg_num_msa,
        msa_sampling=cfg_msa_sampling,  # type: ignore[arg-type]
        remat_pairformer=bool(model_cfg["remat_pairformer"]),
        remat_recycle=bool(model_cfg["remat_recycle"]),
        compute_backend=cfg_compute_backend,  # type: ignore[arg-type]
        execution_mode=cfg_execution_mode,  # type: ignore[arg-type]
        implementation=cfg_implementation,  # type: ignore[arg-type]
        cuda_grad_precision=cfg_cuda_grad_precision,
        fast_cuda_disable_reason=fast_cuda_disable_reason,
        _explicit_precision_tier=cfg_explicit_tier,
        _explicit_implementation=cfg_explicit_impl,
    )


def _decode_and_parse_candidate_file(
    cand_path: Any,
    *,
    config_path: Any = None,
) -> Any:
    """Stage 3a decode -> syntax for ``inputs.candidate_path`` (ordered lexically with ``inputs.config_path``)."""
    p = Path(os.fspath(cand_path))
    raw_bytes = read_bytes_strict(p, field="inputs.candidate_path", phase="read.candidate")
    try:
        cand_text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise _config_err(
            "inputs.candidate_path",
            "Candidate file is not valid UTF-8.",
            phase="config.decode",
        ) from exc
    # Ensure config_path UTF-8 decode errors also precede candidate_path syntax errors
    if config_path is not None:
        cfg_bytes = read_bytes_strict(Path(os.fspath(config_path)), field="inputs.config_path", phase="read.config")
        try:
            cfg_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise _config_err(
                "inputs.config_path",
                f"Configuration file is not valid UTF-8 (byte offset {exc.start}).",
                phase="config.decode",
            ) from exc
    if p.suffix.lower() == ".toml":
        try:
            return tomllib.loads(cand_text)
        except tomllib.TOMLDecodeError as exc:
            raise _config_err(
                "inputs.candidate_path",
                f"Candidate TOML syntax error: {type(exc).__name__}.",
                phase="config.syntax",
            ) from exc
        except ValueError as exc:
            if not _is_int_str_digits_limit_error(exc):
                raise
            raise _config_err(
                "inputs.candidate_path",
                "Candidate TOML file contains an integer exceeding the supported decimal digit limit.",
                phase="config.syntax",
            ) from exc
    try:
        return json.loads(
            cand_text,
            parse_constant=_strict_json_constant,
            object_pairs_hook=_strict_json_object_pairs,
        )
    except _DuplicateJsonKeyError as exc:
        raise _config_err(
            "inputs.candidate_path",
            "Candidate JSON syntax error: duplicate key is not allowed.",
            phase="config.syntax",
        ) from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raise _config_err(
            "inputs.candidate_path",
            f"Candidate JSON syntax error: {type(exc).__name__}.",
            phase="config.syntax",
        ) from exc


def _bind_candidate_to_problem(
    *,
    parsed_candidate: ValidatedCandidateInput | None,
    prepared: PreparedProblem,
    required: bool,
) -> DiscreteCandidate | None:
    """Stage 4 CONTRACT/INTEGRITY semantic binding of pre-parsed candidate against ``PreparedProblem``."""
    from hallucination_lab.core.engine import validate_discrete_candidate_against_problem  # noqa: PLC0415

    if parsed_candidate is None:
        if not prepared.design_space.vars:
            return build_fixed_candidate(prepared)
        if required:
            raise _usage_err(
                "inputs.candidate",
                "Operation 'score' requires inputs.candidate or inputs.candidate_path when design_vars is non-empty.",
            )
        return None

    if parsed_candidate.form == "typed":
        assert parsed_candidate.candidate is not None
        verify_candidate_integrity(parsed_candidate.candidate, phase="api.score.candidate")
        cand = parsed_candidate.candidate
    elif parsed_candidate.form == "full_mapping":
        assert parsed_candidate.state_chain_seqs is not None
        assert parsed_candidate.ligand_digests is not None
        assert parsed_candidate.alphabet_digest is not None
        assert parsed_candidate.seq_digest is not None
        try:
            cand = DiscreteCandidate(
                version=parsed_candidate.version,
                var_seqs=parsed_candidate.var_seqs,
                state_chain_seqs=parsed_candidate.state_chain_seqs,
                ligand_digests=parsed_candidate.ligand_digests,
                alphabet_digest=parsed_candidate.alphabet_digest,
                seq_digest=parsed_candidate.seq_digest,
            )
            cand.verify_digest()
        except ValueError as exc:
            raise _integrity_err(
                "candidate.seq_digest",
                "Candidate payload disagrees with its declared seq_digest.",
                phase="api.score.candidate",
            ) from exc
    else:
        cand = build_candidate_from_var_seqs(prepared, parsed_candidate.var_seqs)
    validate_discrete_candidate_against_problem(cand, prepared, phase="api.score.candidate")
    return cand

def _reconstruct_resolved_config_from_doc(doc: Mapping[str, Any]) -> ResolvedConfig:
    try:
        if not isinstance(doc, Mapping):
            raise TypeError("resolved_config doc must be a mapping")
        raw_ver = doc.get("version")
        if type(raw_ver) is not int or raw_ver != SCHEMA_VERSION:
            raise ValueError("invalid resolved_config version")
        effective = doc["effective"]
        if not isinstance(effective, Mapping):
            raise TypeError("effective must be a mapping")
        raw = doc.get("raw", {})
        sources = doc.get("sources", {})
        if not isinstance(raw, Mapping) or not isinstance(sources, Mapping):
            raise TypeError("raw/sources must be mappings")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in sources.items()):
            raise TypeError("sources must map str -> str")
        raw_cfg_dig = doc["config_digest"]
        if not isinstance(raw_cfg_dig, str) or not raw_cfg_dig.strip():
            raise ValueError("invalid config_digest")
        prec_raw = effective["precision"]
        if not isinstance(prec_raw, Mapping):
            raise TypeError("precision must be a mapping")
        if "version" in prec_raw and (type(prec_raw["version"]) is not int or prec_raw["version"] != SCHEMA_VERSION):
            raise ValueError("invalid precision version")
        prec_dict = dict(prec_raw)
        prec_dict.pop("policy_digest", None)
        prec_dict.pop("version", None)
        precision_policy = PrecisionPolicy(**prec_dict)
        resolved = ResolvedConfig(
            raw=freeze_json_value(raw),
            effective=freeze_json_value(effective),
            sources=MappingProxyType({k: v for k, v in sources.items()}),
            precision_policy=precision_policy,
            config_digest=raw_cfg_dig,
            version=raw_ver,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise _integrity_err(
            "config/resolved_config.json",
            f"Corrupt resolved_config.json in parent run: {type(exc).__name__}.",
            phase="resume.integrity",
        ) from exc
    expected_dig = sha256_canonical_json(resolved.effective)
    if expected_dig != resolved.config_digest:
        raise _integrity_err(
            "config/resolved_config.json",
            "Parent resolved_config.json digest mismatch.",
            phase="resume.integrity",
        )
    return resolved


def _policy_requires_x64(policy: PrecisionPolicy) -> bool:
    return "float64" in (
        policy.param_dtype,
        policy.model_weights_storage_dtype,
        policy.model_compute_dtype,
        policy.output_dtype,
        policy.loss_dtype,
    )


@contextlib.contextmanager
def _precision_x64_context(policy: PrecisionPolicy) -> Iterator[None]:
    """Enable JAX x64 strictly for the duration of an explicitly configured float64 operation."""
    if not _policy_requires_x64(policy):
        yield
        return
    configure_deterministic_xla_flags()
    import jax  # noqa: PLC0415

    with jax.enable_x64(True):
        yield


def _require_manifest_bool(
    manifest: Mapping[str, Any],
    key: str,
    *,
    default: bool | None = None,
    phase: str = "api.integrity",
) -> bool:
    if key not in manifest:
        if default is not None:
            return default
        raise _integrity_err(key, f"Manifest is missing required boolean field {key!r}.", phase=phase)
    val = manifest[key]
    if not isinstance(val, bool):
        raise _integrity_err(key, f"Manifest field {key!r} must be a boolean.", phase=phase)
    return val


def _require_manifest_int(
    manifest: Mapping[str, Any],
    key: str,
    *,
    allow_none: bool = False,
    default: int | None = None,
    phase: str = "api.integrity",
) -> int | None:
    if key not in manifest:
        if allow_none or default is not None:
            return default
        raise _integrity_err(key, f"Manifest is missing required integer field {key!r}.", phase=phase)
    val = manifest[key]
    if val is None and allow_none:
        return None
    if type(val) is not int:
        raise _integrity_err(key, f"Manifest field {key!r} must be an integer.", phase=phase)
    return val


def _load_verified_status_state(run_dir: Any, *, field: str = "inputs.run_dir") -> LoadedRunState:
    """Strictly read-only status inspection verifying semantic & indexed artifact integrity."""
    loaded = load_run_state(run_dir, verify_artifacts=True, field=field)
    is_exportable = _require_manifest_bool(loaded.manifest, "exportable", default=False)
    if loaded.run_status == RunStatus.COMPLETED or is_exportable:
        verify_exportable_run(
            run_dir=loaded.run_dir,
            manifest=loaded.manifest,
            export_format="json",
        )
    return loaded


def _validate_score_inputs_and_contracts(
    *,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
    extensions: ExtensionBindings | None,
    adapter: AF3AdapterProtocol | None,
    request_version: Any = SCHEMA_VERSION,
) -> tuple[
    ResolvedConfig,
    PreparedProblem,
    DiscreteCandidate,
    LossProtocol,
    dict[str, ExtensionIdentity],
    EvalProtocol,
]:
    """Shared read-only validation pipeline for both ``check(score)`` and ``score()``.

    Executes zero forward passes and enforces identical error ordering:
    READ (candidate_path/config_path) -> CONFIG (decode -> syntax -> version -> container/path structure) ->
    READ (determinable default weights & problem external files) -> CONFIG (base -> overrides -> merged & candidate structure) ->
    CONTRACT (problem -> candidate bind -> extensions) -> EvalProtocol.
    """
    _precheck_declared_top_level_reads("score", inputs)

    cand_path = inputs.get("candidate_path")
    cand_raw = inputs.get("candidate")
    if cand_path is not None:
        cand_raw = _decode_and_parse_candidate_file(
            cand_path,
            config_path=inputs.get("config_path"),
        )

    parsed_candidate_box: list[ValidatedCandidateInput | None] = [None]
    eff_overrides = _merge_request_tier_and_mode_overrides(inputs, overrides)
    try:
        resolved = resolve_config(
            config_path=inputs.get("config_path"),
            config=config if inputs.get("config_path") is None else None,
            overrides=eff_overrides,
            base_dir=inputs.get("base_dir"),
            operation="score",
            request_version=request_version,
            _pre_merged_read_hook=_make_pre_merged_read_hook(check_weights_path=adapter is None),
            _extra_merged_check_hook=_make_extra_merged_check_hook(
                require_default_af3=adapter is None,
                candidate_raw=cand_raw,
                validate_candidate=True,
                parsed_candidate_out=parsed_candidate_box,
            ),
        )
    except HallucinationLabError as exc:
        if exc.diagnostic.code == ErrorCode.CONFIG and exc.diagnostic.phase in (
            "config.base",
            "config.overrides",
            "config.merged",
            "config.candidate",
            "config",
        ):
            validate_candidate_version_contract(cand_raw)
        raise
    parsed_candidate = parsed_candidate_box[0]

    if adapter is None:
        _load_or_validate_adapter(
            resolved_config=resolved,
            adapter=None,
            load_weights=False,
            phase="api.score",
            precheck_problem_reads=True,
        )

    with _precision_x64_context(resolved.precision_policy):
        from hallucination_lab.core.inputs import prepare_problem  # noqa: PLC0415

        prob_spec, _prob_doc, _blobs = _build_problem_input_spec(
            resolved.effective,
            precision_policy=resolved.precision_policy,
            allow_zero_design_vars=True,
        )
        if adapter is not None:
            _load_or_validate_adapter(
                resolved_config=resolved, adapter=adapter, load_weights=False, phase="api.score"
            )
        prepared = prepare_problem(prob_spec)
        _validate_prepared_init_vars_finite(prepared, phase="config.inputs", code=ErrorCode.CONFIG)
        candidate = _bind_candidate_to_problem(
            parsed_candidate=parsed_candidate,
            prepared=prepared,
            required=True,
        )
        assert candidate is not None

        _opt_loss, eval_loss_fn, _opt, ext_ids, _resumable, _reasons = _resolve_extensions(
            effective_cfg=resolved.effective,
            inputs=inputs,
            bindings=extensions,
            need_opt_loss=False,
            need_optimizer=False,
            require_cross_process_locatable=False,
        )
        eval_protocol = _build_eval_protocol_from_cfg(resolved, eval_loss_fn)
    return resolved, prepared, candidate, eval_loss_fn, ext_ids, eval_protocol


_ALLOWED_STOP_REASONS: frozenset[str] = frozenset({
    "user_stop_request",
    "stop_requested",
    "stop_requested_before_first_commit",
    "hook_requested_stop",
    "signal",
    "stopped_early",
})

_ALLOWED_CONTROL_REASON_CODES: frozenset[str] = frozenset({
    "run_completed_before_control",
    "run_stopped_before_control",
    "run_interrupted_before_control",
    "run_failed_before_control",
    "no_confirmed_commit_before_stop",
    "run_stopped_before_checkpoint",
    "already_terminal",
    "duplicate_request",
    "settled",
})

_ALLOWED_NON_RESUMABLE_REASONS: frozenset[str] = frozenset({
    "opt_loss is an in-process-only instance without a cross-process locator.",
    "eval_loss is an in-process-only instance without a cross-process locator.",
    "optimizer is an in-process-only instance without a cross-process locator.",
    "opt_loss uses an in-process-only reference without a cross-process locator.",
    "eval_loss uses an in-process-only reference without a cross-process locator.",
    "optimizer uses an in-process-only reference without a cross-process locator.",
})

_ALLOWED_RESULTS_STATUS_NOTES: frozenset[str] = frozenset({
    "Run in progress; no terminal results published yet.",
    "Run completed with verified final and best results.",
    "Run stopped early with verified final and best results.",
    "Run stopped early with no completed commits; final and best are null.",
    "Run stopped early with completed commits but no comparable best; best is null.",
    "Run abnormally interrupted; preserved snapshots remain inspectable but no final results published.",
    "Run failed; preserved confirmed history remains inspectable but no final results published.",
})


def _safe_results_status_note(m: Mapping[str, Any], run_status: RunStatus) -> str | None:
    raw = m.get("results_status_note")
    if raw is None:
        return None
    if isinstance(raw, str) and raw in _ALLOWED_RESULTS_STATUS_NOTES:
        return raw
    if run_status == RunStatus.RUNNING:
        return "Run in progress; no terminal results published yet."
    if run_status == RunStatus.COMPLETED:
        return "Run completed with verified final and best results."
    if run_status == RunStatus.STOPPED:
        if m.get("final_result") is None:
            return "Run stopped early with no completed commits; final and best are null."
        if m.get("best_result") is None:
            return "Run stopped early with completed commits but no comparable best; best is null."
        return "Run stopped early with verified final and best results."
    if run_status == RunStatus.INTERRUPTED:
        return "Run abnormally interrupted; preserved snapshots remain inspectable but no final results published."
    return "Run failed; preserved confirmed history remains inspectable but no final results published."


def _sanitize_control_requests_for_status(raw_reqs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for rec in raw_reqs:
        d = _thaw_api(rec)
        if isinstance(d, dict) and "reason" in d and d["reason"] is not None:
            if not isinstance(d["reason"], str) or d["reason"] not in _ALLOWED_CONTROL_REASON_CODES:
                d["reason"] = "settled"
        sanitized.append(d)
    return sanitized


def _loaded_run_to_status_payload(loaded: LoadedRunState) -> dict[str, Any]:
    m = loaded.manifest
    artifacts = m.get("artifacts") if isinstance(m.get("artifacts"), Mapping) else {}
    snaps = list(artifacts.get("snapshots", [])) if isinstance(artifacts.get("snapshots"), Sequence) else []
    known_snap_ids = frozenset(
        str(s["snapshot_id"]) for s in snaps if isinstance(s, Mapping) and isinstance(s.get("snapshot_id"), str)
    )
    known_ctl_ids = frozenset(
        str(r["request_id"]) for r in loaded.control_requests if isinstance(r, Mapping) and isinstance(r.get("request_id"), str)
    )
    raw_stop_reason = m.get("stop_reason")
    if raw_stop_reason is None:
        safe_stop_reason: str | None = None
    elif isinstance(raw_stop_reason, str) and raw_stop_reason in _ALLOWED_STOP_REASONS:
        safe_stop_reason = raw_stop_reason
    else:
        safe_stop_reason = "stopped_early"

    raw_nrr = m.get("non_resumable_reasons", [])
    safe_nrr: list[str] = []
    if isinstance(raw_nrr, Sequence) and not isinstance(raw_nrr, (str, bytes)):
        for item in raw_nrr:
            if isinstance(item, str) and item in _ALLOWED_NON_RESUMABLE_REASONS:
                safe_nrr.append(item)
            else:
                safe_nrr.append("Run uses non-locatable in-process extension(s).")

    safe_diag = sanitize_status_diagnostic_dict(
        m.get("diagnostic"),
        known_run_id=loaded.run_id,
        known_snapshot_ids=known_snap_ids,
        known_manifest_sha256=loaded.manifest_sha256,
        known_control_request_ids=known_ctl_ids,
        field_projector=safe_schema_location,
    )
    return {
        "run_id": loaded.run_id,
        "run_dir": str(loaded.run_dir),
        "revision": loaded.revision,
        "manifest_sha256": loaded.manifest_sha256,
        "run_status": loaded.run_status.value,
        "is_terminal": loaded.is_terminal,
        "liveness": loaded.liveness,
        "owner_alive": loaded.owner_alive,
        "stopped_early": _require_manifest_bool(m, "stopped_early", default=False),
        "stop_reason": safe_stop_reason,
        "parent_ref": _thaw_api(m.get("parent_ref")),
        "config_digest": str(m.get("config_digest", "")),
        "eval_protocol_digest": str(m.get("eval_protocol_digest", "")),
        "resumable": _require_manifest_bool(m, "resumable", default=False),
        "non_resumable_reasons": safe_nrr,
        "latest_commit_seq": _require_manifest_int(m, "latest_commit_seq", allow_none=True),
        "num_commits": _require_manifest_int(m, "num_commits", default=0),
        "num_opt_steps": _require_manifest_int(m, "num_opt_steps", default=0),
        "final": _thaw_api(m.get("final_result")),
        "best": _thaw_api(m.get("best_result")),
        "results_status_note": _safe_results_status_note(m, loaded.run_status),
        "exportable": _require_manifest_bool(m, "exportable", default=False),
        "snapshots": [_thaw_api(s) for s in snaps],
        "control_requests": _sanitize_control_requests_for_status(loaded.control_requests),
        "diagnostic": safe_diag,
    }


def _check_export_readonly(
    *,
    run_dir: Path,
    export_format: Any,
    output_dir: Path | None,
) -> tuple[dict[str, Any], bool]:
    """Strictly read-only preflight validation of an export request (zero writes)."""
    check_path_readable(run_dir, field="inputs.run_dir", expect_dir=True, phase="read.run_dir")
    fmt = validate_export_format(export_format, field="format")
    loaded = load_run_state(run_dir, verify_artifacts=False, field="inputs.run_dir")
    verify_exportable_run(
        run_dir=loaded.run_dir,
        manifest=loaded.manifest,
        export_format=fmt,
    )
    verify_manifest_artifacts(loaded.run_dir, loaded.manifest, phase="export.integrity")
    dest_checked = False
    if output_dir is not None:
        precheck_new_destination_readonly(
            output_dir,
            field="inputs.output_dir",
            forbidden_source_dirs=(loaded.run_dir,),
        )
        dest_checked = True
    summary = _loaded_run_to_status_payload(loaded)
    summary["export_format"] = fmt
    return summary, dest_checked


# ---------------------------------------------------------------------------
# Public operations and request dispatch
# ---------------------------------------------------------------------------

def check(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    adapter: AF3AdapterProtocol | None = None,
) -> Receipt:
    """Strictly read-only preflight check for any target operation (creates zero files/dirs)."""
    req_id = _new_request_id("req")
    try:
        _, inputs, config, overrides = _validate_request_stage1(
            request,
            expected_operation="check",
            extensions=extensions,
        )
        target_op = inputs["target_operation"]
        _precheck_declared_top_level_reads(target_op, inputs)
        if target_op not in ("run", "score", "batch"):
            _validate_request_version(request)

        if target_op == "batch":
            from hallucination_lab._batch import check_batch_request  # noqa: PLC0415

            b_preview = check_batch_request(
                inputs=inputs,
                config=config,
                overrides=overrides,
                request_version=request.version,
                extensions=extensions,
                task_extensions=task_extensions,
                named_extensions=named_extensions,
            )
            return Receipt(
                version=SCHEMA_VERSION,
                operation="check",
                request_id=req_id,
                run_id=None,
                request_status=RequestStatus.DONE,
                run_status=None,
                payload=freeze_json_value({
                    "target_operation": "batch",
                    "batch_preview": b_preview,
                }),
                error=None,
            )

        if target_op in ("run", "score"):
            sched_summary: dict[str, Any] | None = None
            resumable: bool | None = None
            non_resumable_reasons: Sequence[str] = ()
            dest_checked = False

            if target_op == "score":
                resolved, prepared, _candidate, _eval_loss_fn, ext_ids, eval_protocol = (
                    _validate_score_inputs_and_contracts(
                        inputs=inputs,
                        config=config,
                        overrides=overrides,
                        extensions=extensions,
                        adapter=adapter,
                        request_version=request.version,
                    )
                )
            else:
                if inputs.get("config_path") is not None:
                    check_path_readable(inputs["config_path"], field="inputs.config_path", phase="read.config")

                resolved = _resolve_run_request(request, inputs, config, overrides, adapter, phase="api.check")

                with _precision_x64_context(resolved.precision_policy):
                    # Build & validate problem (also reads external MSA/template/user_ccd/reference files at READ)
                    from hallucination_lab.core.inputs import prepare_problem  # noqa: PLC0415

                    prob_spec, _prob_doc, _blobs = _build_problem_input_spec(
                        resolved.effective,
                        precision_policy=resolved.precision_policy,
                        allow_zero_design_vars=False,
                    )
                    if adapter is not None:
                        _load_or_validate_adapter(
                            resolved_config=resolved, adapter=adapter, load_weights=False, phase="api.check"
                        )
                    prepared = prepare_problem(prob_spec)
                    _validate_prepared_init_vars_finite(prepared, phase="config.inputs", code=ErrorCode.CONFIG)

                    _opt_loss, eval_loss_fn, _opt, ext_ids, resumable, non_resumable_reasons = _resolve_extensions(
                        effective_cfg=resolved.effective,
                        inputs=inputs,
                        bindings=extensions,
                        need_opt_loss=True,
                        need_optimizer=True,
                        require_cross_process_locatable=False,
                    )
                    eval_protocol = _build_eval_protocol_from_cfg(resolved, eval_loss_fn)

                    from hallucination_lab.core.schedule import get_schedule_spec_digest  # noqa: PLC0415

                    schedule, _sched_doc = _build_schedule(
                        resolved.effective,
                        precision_policy=resolved.precision_policy,
                    )
                    _validate_schedule_rep_constraints(schedule, prepared)
                    sched_dig = get_schedule_spec_digest(schedule, phase="check.schedule") or ""
                    sched_summary = {
                        "kind": str(resolved.effective["schedule"].get("kind", "phased")),
                        "total_steps": int(schedule.total_steps),
                        "schedule_spec_digest": sched_dig,
                    }

                if inputs.get("output_dir") is not None:
                    precheck_new_destination_readonly(Path(os.fspath(inputs["output_dir"])), field="inputs.output_dir")
                    dest_checked = True

            payload: dict[str, Any] = {
                "ok": True,
                "target_operation": target_op,
                "resolved_config": {
                    "version": resolved.version,
                    "config_digest": resolved.config_digest,
                    "effective": _thaw_api(resolved.effective),
                    "sources": dict(sorted(resolved.sources.items())),
                },
                "problem_summary": {
                    "problem_digest": prepared.problem_digest,
                    "space_digest": prepared.design_space.space_digest,
                    "alphabet_digest": prepared.design_space.alphabet_digest,
                    "state_ids": list(sorted(prepared.state_statics.keys())),
                    "design_vars": dict(sorted(prepared.design_space.vars.items())),
                    "msa_sampling": str(resolved.effective["model"].get("msa_sampling", "af3")),
                    "msa_selection_digests": extract_msa_selection_digests(prepared),
                },
                "execution_preview": build_execution_backend_preview(resolved.effective),
                "eval_protocol_digest": eval_protocol.eval_protocol_digest,
                "schedule_summary": sched_summary,
                "extensions": {k: v.to_mapping() for k, v in sorted(ext_ids.items())},
                "resumable": resumable if target_op == "run" else None,
                "non_resumable_reasons": list(non_resumable_reasons) if target_op == "run" else [],
                "destination_checked": dest_checked,
                "run_summary": None,
            }
            return Receipt(
                version=SCHEMA_VERSION,
                operation="check",
                request_id=req_id,
                run_id=None,
                request_status=RequestStatus.DONE,
                run_status=None,
                payload=freeze_json_value(payload),
                error=None,
            )

        if target_op == "resume":
            bundle, resolved, prepared, schedule, eval_protocol, _opt_loss, _eval_loss, _opt, ext_ids, resume_ctx = (
                _prepare_resume_components(
                    inputs=inputs,
                    extensions=extensions,
                    adapter=adapter,
                    load_weights=False,
                )
            )
            dest_checked = False
            if inputs.get("output_dir") is not None:
                precheck_new_destination_readonly(
                    Path(os.fspath(inputs["output_dir"])),
                    field="inputs.output_dir",
                    forbidden_source_dirs=(bundle.parent_run_dir,),
                )
                dest_checked = True
            payload = {
                "ok": True,
                "target_operation": "resume",
                "resolved_config": {
                    "version": resolved.version,
                    "config_digest": resolved.config_digest,
                    "effective": _thaw_api(resolved.effective),
                    "sources": dict(sorted(resolved.sources.items())),
                },
                "problem_summary": {
                    "problem_digest": prepared.problem_digest,
                    "space_digest": prepared.design_space.space_digest,
                    "alphabet_digest": prepared.design_space.alphabet_digest,
                    "state_ids": list(sorted(prepared.state_statics.keys())),
                    "design_vars": dict(sorted(prepared.design_space.vars.items())),
                    "msa_sampling": str(resolved.effective["model"].get("msa_sampling", "af3")),
                    "msa_selection_digests": extract_msa_selection_digests(prepared),
                },
                "execution_preview": build_execution_backend_preview(resolved.effective),
                "eval_protocol_digest": eval_protocol.eval_protocol_digest,
                "schedule_summary": {
                    "total_steps": int(schedule.total_steps),
                    "resume_from_step": int(resume_ctx.initial_loop_state.step_index),
                    "schedule_spec_digest": resume_ctx.schedule_spec_digest,
                },
                "extensions": {k: v.to_mapping() for k, v in sorted(ext_ids.items())},
                "resumable": True,
                "non_resumable_reasons": [],
                "destination_checked": dest_checked,
                "run_summary": {
                    "parent_ref": _thaw_api(resume_ctx.parent_ref),
                    "snapshot_id": bundle.snapshot_id,
                },
            }
            return Receipt(
                version=SCHEMA_VERSION,
                operation="check",
                request_id=req_id,
                run_id=None,
                request_status=RequestStatus.DONE,
                run_status=None,
                payload=freeze_json_value(payload),
                error=None,
            )

        if target_op == "status":
            loaded = _load_verified_status_state(inputs["run_dir"], field="inputs.run_dir")
            run_summary = _loaded_run_to_status_payload(loaded)
            payload = {
                "ok": True,
                "target_operation": "status",
                "resolved_config": None,
                "problem_summary": None,
                "eval_protocol_digest": run_summary["eval_protocol_digest"],
                "schedule_summary": None,
                "extensions": None,
                "resumable": run_summary["resumable"],
                "non_resumable_reasons": run_summary["non_resumable_reasons"],
                "destination_checked": False,
                "run_summary": run_summary,
            }
            return Receipt(
                version=SCHEMA_VERSION,
                operation="check",
                request_id=req_id,
                run_id=None,
                request_status=RequestStatus.DONE,
                run_status=None,
                payload=freeze_json_value(payload),
                error=None,
            )

        if target_op == "checkpoint":
            loaded = load_run_state(inputs["run_dir"], verify_artifacts=False, field="inputs.run_dir")
            if loaded.is_terminal:
                raise _contract_err(
                    "run_status",
                    f"Cannot checkpoint job already in terminal status {loaded.run_status.value!r}.",
                    phase="check.checkpoint",
                )
            if loaded.liveness != "alive":
                raise _contract_err(
                    "run_status",
                    f"Cannot checkpoint job whose owner is not active (liveness={loaded.liveness!r}).",
                    phase="check.checkpoint",
                )
            if not _require_manifest_bool(loaded.manifest, "resumable", default=False, phase="check.checkpoint"):
                raise _contract_err(
                    "checkpoint",
                    "Run uses non-locatable in-process extensions and cannot create a cross-process snapshot.",
                    phase="check.checkpoint",
                )
            verify_manifest_artifacts(loaded.run_dir, loaded.manifest, phase="check.checkpoint")
            payload = {
                "ok": True,
                "target_operation": "checkpoint",
                "resolved_config": None,
                "problem_summary": None,
                "eval_protocol_digest": str(loaded.manifest.get("eval_protocol_digest", "")),
                "schedule_summary": None,
                "extensions": None,
                "resumable": True,
                "non_resumable_reasons": [],
                "destination_checked": False,
                "run_summary": _loaded_run_to_status_payload(loaded),
            }
            return Receipt(
                version=SCHEMA_VERSION,
                operation="check",
                request_id=req_id,
                run_id=None,
                request_status=RequestStatus.DONE,
                run_status=None,
                payload=freeze_json_value(payload),
                error=None,
            )

        if target_op == "stop":
            loaded = load_run_state(inputs["run_dir"], verify_artifacts=False, field="inputs.run_dir")
            if not loaded.is_terminal and loaded.liveness != "alive":
                raise _contract_err(
                    "run_status",
                    f"Cannot stop job whose owner is not active (liveness={loaded.liveness!r}).",
                    phase="check.stop",
                )
            verify_manifest_artifacts(loaded.run_dir, loaded.manifest, phase="check.stop")
            if loaded.run_status == RunStatus.COMPLETED or _require_manifest_bool(loaded.manifest, "exportable", default=False, phase="check.stop"):
                verify_exportable_run(
                    run_dir=loaded.run_dir,
                    manifest=loaded.manifest,
                    export_format="json",
                )
            run_summary = _loaded_run_to_status_payload(loaded)
            payload = {
                "ok": True,
                "target_operation": "stop",
                "resolved_config": None,
                "problem_summary": None,
                "eval_protocol_digest": run_summary["eval_protocol_digest"],
                "schedule_summary": None,
                "extensions": None,
                "resumable": run_summary["resumable"],
                "non_resumable_reasons": run_summary["non_resumable_reasons"],
                "destination_checked": False,
                "run_summary": run_summary,
            }
            return Receipt(
                version=SCHEMA_VERSION,
                operation="check",
                request_id=req_id,
                run_id=None,
                request_status=RequestStatus.DONE,
                run_status=None,
                payload=freeze_json_value(payload),
                error=None,
            )

        # target_op == "export"
        out_dir = None if inputs.get("output_dir") is None else Path(os.fspath(inputs["output_dir"]))
        run_summary, dest_checked = _check_export_readonly(
            run_dir=Path(os.fspath(inputs["run_dir"])),
            export_format=inputs.get("format", "json"),
            output_dir=out_dir,
        )
        payload = {
            "ok": True,
            "target_operation": "export",
            "resolved_config": None,
            "problem_summary": None,
            "eval_protocol_digest": run_summary["eval_protocol_digest"],
            "schedule_summary": None,
            "extensions": None,
            "resumable": run_summary["resumable"],
            "non_resumable_reasons": run_summary["non_resumable_reasons"],
            "destination_checked": dest_checked,
            "run_summary": run_summary,
        }
        return Receipt(
            version=SCHEMA_VERSION,
            operation="check",
            request_id=req_id,
            run_id=None,
            request_status=RequestStatus.DONE,
            run_status=None,
            payload=freeze_json_value(payload),
            error=None,
        )
    except Exception as exc:
        raise _wrap_receipt_error(operation="check", request_id=req_id, exc=exc) from exc


def score(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    adapter: AF3AdapterProtocol | None = None,
) -> Receipt:
    """Standalone pure-hard candidate scoring (no job directory, no final/best)."""
    req_id = _new_request_id("req")
    t0 = time.perf_counter()
    try:
        _, inputs, config, overrides = _validate_request_stage1(
            request,
            expected_operation="score",
            extensions=extensions,
        )
        _precheck_declared_top_level_reads("score", inputs)

        # Configure deterministic XLA flags strictly before _validate_score_inputs_and_contracts
        # imports core.inputs / user extension modules that may trigger first `import jax`.
        configure_deterministic_xla_flags()
        resolved, prepared, candidate, eval_loss_fn, ext_ids, eval_protocol = (
            _validate_score_inputs_and_contracts(
                inputs=inputs,
                config=config,
                overrides=overrides,
                extensions=extensions,
                adapter=adapter,
                request_version=request.version,
            )
        )
        from hallucination_lab.core.multistate import MultistateBinder  # noqa: PLC0415
        from hallucination_lab.core.engine import evaluate_hard_candidate  # noqa: PLC0415
        from hallucination_lab.core.features import FeatureStrategy  # noqa: PLC0415

        with _precision_x64_context(resolved.precision_policy):
            active_adapter = _load_or_validate_adapter(
                resolved_config=resolved, adapter=adapter, load_weights=True, phase="api.score"
            )
            assert active_adapter is not None
            try:
                from hallucination_lab.runtime import (  # noqa: PLC0415
                    build_execution_summary,
                    snapshot_fast_cuda_execution,
                    summarize_fast_cuda_execution,
                )

                fast_cuda_start = snapshot_fast_cuda_execution(active_adapter)

                run_cfg = resolved.effective["run"]
                root_seed = int(run_cfg["root_seed"])
                eval_seed = root_seed if run_cfg.get("eval_seed") is None else int(run_cfg["eval_seed"])
                retain_distos = bool(run_cfg.get("retain_distograms", True))
                return_aux = bool(run_cfg.get("return_aux_embeddings", False))

                cand_eval = evaluate_hard_candidate(
                    prepared=prepared,
                    candidate=candidate,
                    eval_protocol=eval_protocol,
                    eval_loss_fn=eval_loss_fn,
                    binder=MultistateBinder(),
                    feature_strategy=FeatureStrategy(
                        accelerate_ref_conformers=(getattr(active_adapter, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS)
                    ),
                    adapter=active_adapter,
                    commit_seq=0,
                    source_step=0,
                    eval_seed=eval_seed,
                    return_aux_embeddings=return_aux,
                    retain_distograms=retain_distos,
                )
                fast_cuda_exec = summarize_fast_cuda_execution(active_adapter, fast_cuda_start)
                model_eff_score = resolved.effective["model"]
                score_req_impl = str(
                    model_eff_score.get("implementation")
                    or default_implementation_for_tier(resolved.precision_policy.tier)
                )
                score_exec_summary = build_execution_summary(
                    precision_tier=resolved.precision_policy.tier,
                    requested_implementation=score_req_impl,
                    execution_mode=str(model_eff_score.get("execution_mode", "auto")),
                    adapter=active_adapter,
                    fast_cuda_execution=fast_cuda_exec,
                    requested_cuda_grad_precision=model_eff_score.get("cuda_grad_precision"),
                )
            finally:
                _safe_close_owned_adapter(active_adapter, caller_supplied=adapter is not None)

        disto_summary: dict[str, Any] = {}
        for sid, d_obj in sorted(cand_eval.distogram_refs.items()):
            if hasattr(d_obj, "logits"):
                disto_summary[sid] = {
                    "logits_shape": [int(x) for x in d_obj.logits.shape],
                    "probs_shape": [int(x) for x in d_obj.probs.shape],
                    "contact_probs_shape": [int(x) for x in d_obj.contact_probs.shape],
                    "dtype": str(d_obj.logits.dtype),
                    "topology_digest": d_obj.topology_digest,
                    "atom_map_digest": d_obj.atom_map_digest,
                    "identity_digest": d_obj.identity_digest,
                    "bin_endpoint_convention": d_obj.bin_endpoint_convention,
                }

        payload = {
            "eval_score": float(cand_eval.eval_score),
            "eval_terms": {str(k): float(v) for k, v in sorted(cand_eval.eval_terms.items())},
            "eval_direction": cand_eval.eval_direction,
            "eval_protocol_digest": cand_eval.eval_protocol_digest,
            "config_digest": resolved.config_digest,
            "problem_digest": prepared.problem_digest,
            "msa_sampling": str(resolved.effective["model"].get("msa_sampling", "af3")),
            "msa_selection_digests": extract_msa_selection_digests(prepared),
            "seq_digest": cand_eval.candidate.seq_digest,
            "candidate": {
                "var_seqs": dict(sorted(cand_eval.candidate.var_seqs.items())),
                "state_chain_seqs": {
                    s: dict(sorted(cm.items()))
                    for s, cm in sorted(cand_eval.candidate.state_chain_seqs.items())
                },
                "ligand_digests": {
                    s: dict(sorted(lm.items()))
                    for s, lm in sorted(cand_eval.candidate.ligand_digests.items())
                },
                "alphabet_digest": cand_eval.candidate.alphabet_digest,
                "seq_digest": cand_eval.candidate.seq_digest,
            },
            "topology_digests": dict(sorted(cand_eval.topology_digests.items())),
            "atom_map_digests": dict(sorted(cand_eval.atom_map_digests.items())),
            "identity_digests": dict(sorted(cand_eval.identity_digests.items())),
            "distogram_summary": disto_summary,
            "extensions": {k: v.to_mapping() for k, v in sorted(ext_ids.items())},
            "cache_hit": bool(cand_eval.cache_hit),
            "elapsed_seconds": float(time.perf_counter() - t0),
        }
        payload["execution"] = score_exec_summary
        if fast_cuda_exec is not None:
            payload["fast_cuda_execution"] = fast_cuda_exec
        return Receipt(
            version=SCHEMA_VERSION,
            operation="score",
            request_id=req_id,
            run_id=None,
            request_status=RequestStatus.DONE,
            run_status=None,
            payload=freeze_json_value(payload),
            error=None,
        )
    except Exception as exc:
        raise _wrap_receipt_error(operation="score", request_id=req_id, exc=exc) from exc


def run(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
    _on_prepared_shape: Callable[[int, int], None] | None = None,
) -> Receipt:
    """Execute a persistent optimization run inside an exclusive new output directory."""
    req_id = _new_request_id("req")
    try:
        _, inputs, config, overrides = _validate_request_stage1(
            request,
            expected_operation="run",
            extensions=extensions,
        )
        _precheck_declared_top_level_reads("run", inputs)
        output_dir = Path(os.fspath(inputs["output_dir"]))

        resolved = _resolve_run_request(request, inputs, config, overrides, adapter, phase="api.run")

        # Configure deterministic XLA flags strictly before x64 context, core.inputs, or
        # user extension modules trigger the first `import jax` in this process.
        configure_deterministic_xla_flags()
        with _precision_x64_context(resolved.precision_policy):
            # Build & validate problem, schedule, extensions, EvalProtocol (READ inputs -> CONTRACT)
            from hallucination_lab.core.inputs import prepare_problem  # noqa: PLC0415

            prob_spec, prob_doc, input_blobs = _build_problem_input_spec(
                resolved.effective,
                precision_policy=resolved.precision_policy,
                allow_zero_design_vars=False,
            )
            if adapter is not None:
                _load_or_validate_adapter(
                    resolved_config=resolved, adapter=adapter, load_weights=False, phase="api.run"
                )
            prepared = prepare_problem(prob_spec)
            _validate_prepared_init_vars_finite(prepared, phase="config.inputs", code=ErrorCode.CONFIG)
            prob_doc["problem_digest"] = prepared.problem_digest

            opt_loss_fn, eval_loss_fn, optimizer, ext_ids, resumable, non_resumable_reasons = _resolve_extensions(
                effective_cfg=resolved.effective,
                inputs=inputs,
                bindings=extensions,
                need_opt_loss=True,
                need_optimizer=True,
                require_cross_process_locatable=False,
            )
            assert opt_loss_fn is not None and optimizer is not None
            eval_protocol = _build_eval_protocol_from_cfg(resolved, eval_loss_fn)
            schedule, sched_doc = _build_schedule(
                resolved.effective,
                precision_policy=resolved.precision_policy,
            )
            _validate_schedule_rep_constraints(schedule, prepared)

            # Reject an occupied directory before loading model weights.
            precheck_new_destination_readonly(output_dir, field="inputs.output_dir")

            active_adapter = _load_or_validate_adapter(
                resolved_config=resolved, adapter=adapter, load_weights=True, phase="api.run"
            )
            assert active_adapter is not None
            try:
                _notify_prepared_shape(_on_prepared_shape, prepared, resolved)

                final_status, payload = execute_run(
                    output_dir=output_dir,
                    resolved_config=resolved,
                    problem_spec_doc=prob_doc,
                    schedule_spec_doc=sched_doc,
                    prepared=prepared,
                    schedule=schedule,
                    eval_protocol=eval_protocol,
                    opt_loss_fn=opt_loss_fn,
                    eval_loss_fn=eval_loss_fn,
                    optimizer=optimizer,
                    adapter=active_adapter,
                    extensions_identities=ext_ids,
                    resumable=resumable,
                    non_resumable_reasons=non_resumable_reasons,
                    input_blobs=input_blobs,
                    on_run_started=on_run_started,
                )
            finally:
                _safe_close_owned_adapter(active_adapter, caller_supplied=adapter is not None)
        return Receipt(
            version=SCHEMA_VERSION,
            operation="run",
            request_id=req_id,
            run_id=str(payload["run_id"]),
            request_status=RequestStatus.DONE,
            run_status=final_status,
            payload=freeze_json_value(payload),
            error=None,
        )
    except Exception as exc:
        run_status_hint = _infer_error_run_status(exc)
        raise _wrap_receipt_error(
            operation="run",
            request_id=req_id,
            exc=exc,
            run_status=run_status_hint,
        ) from exc


def _safe_close_owned_adapter(adapter_obj: Any, *, caller_supplied: bool) -> None:
    if caller_supplied or adapter_obj is None:
        return
    close_fn = getattr(adapter_obj, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _infer_error_run_status(exc: BaseException) -> RunStatus | None:
    """Return ONLY authoritative on-disk committed run_status (never guess FAILED/INTERRUPTED)."""
    if not isinstance(exc, HallucinationLabError):
        return None
    if exc.receipt is not None and exc.receipt.run_status is not None:
        return exc.receipt.run_status
    committed_raw = exc.diagnostic.related_ids.get("committed_run_status")
    if isinstance(committed_raw, str) and committed_raw:
        try:
            return RunStatus(committed_raw)
        except ValueError:
            pass
    return None


def status(request: Request) -> Receipt:
    """Strictly read-only status inspection of a persistent job directory."""
    req_id = _new_request_id("req")
    try:
        _, inputs, config, overrides = _validate_request_stage1(request, expected_operation="status")
        _precheck_declared_top_level_reads("status", inputs)
        _validate_request_version(request)
        loaded = _load_verified_status_state(inputs["run_dir"], field="inputs.run_dir")
        payload = _loaded_run_to_status_payload(loaded)
        return Receipt(
            version=SCHEMA_VERSION,
            operation="status",
            request_id=req_id,
            run_id=loaded.run_id,
            request_status=RequestStatus.DONE,
            run_status=loaded.run_status,
            payload=freeze_json_value(payload),
            error=None,
        )
    except Exception as exc:
        raise _wrap_receipt_error(operation="status", request_id=req_id, exc=exc) from exc


def checkpoint(request: Request) -> Receipt:
    """Submit an idempotent checkpoint request to an active, resumable job."""
    req_id = _new_request_id("req")
    try:
        _, inputs, config, overrides = _validate_request_stage1(request, expected_operation="checkpoint")
        _precheck_declared_top_level_reads("checkpoint", inputs)
        _validate_request_version(request)
        res = submit_control_request(inputs["run_dir"], "checkpoint")
        payload = {
            "run_id": res["run_id"],
            "run_dir": res["run_dir"],
            "control_request_id": res["control_request_id"],
            "control_kind": "checkpoint",
            "control_status": res["control_status"].value,
            "deduplicated": bool(res["deduplicated"]),
            "message": (
                "Reused existing pending checkpoint request; verify completion via status."
                if res["deduplicated"]
                else "Checkpoint request accepted; verify confirmed snapshot via status."
            ),
        }
        return Receipt(
            version=SCHEMA_VERSION,
            operation="checkpoint",
            request_id=req_id,
            run_id=str(res["run_id"]),
            request_status=res["control_status"],
            run_status=res["run_status"],
            payload=freeze_json_value(payload),
            error=None,
        )
    except Exception as exc:
        raise _wrap_receipt_error(operation="checkpoint", request_id=req_id, exc=exc) from exc


def stop(request: Request) -> Receipt:
    """Submit an idempotent graceful stop request (or return existing terminal status read-only)."""
    req_id = _new_request_id("req")
    try:
        _, inputs, config, overrides = _validate_request_stage1(request, expected_operation="stop")
        _precheck_declared_top_level_reads("stop", inputs)
        _validate_request_version(request)
        res = submit_control_request(inputs["run_dir"], "stop")
        already_term = bool(res["already_terminal"])
        if already_term:
            _load_verified_status_state(inputs["run_dir"], field="inputs.run_dir")
        payload = {
            "run_id": res["run_id"],
            "run_dir": res["run_dir"],
            "already_terminal": already_term,
            "control_request_id": res["control_request_id"],
            "control_kind": "stop",
            "control_status": res["control_status"].value,
            "deduplicated": bool(res["deduplicated"]),
            "message": (
                f"Run already ended with status {res['run_status'].value}; terminal state preserved without mutation."
                if already_term
                else (
                    "Reused existing pending stop request; verify terminal state via status."
                    if res["deduplicated"]
                    else "Stop request accepted; verify terminal state via status."
                )
            ),
        }
        return Receipt(
            version=SCHEMA_VERSION,
            operation="stop",
            request_id=req_id,
            run_id=str(res["run_id"]),
            request_status=res["control_status"],
            run_status=res["run_status"],
            payload=freeze_json_value(payload),
            error=None,
        )
    except Exception as exc:
        raise _wrap_receipt_error(operation="stop", request_id=req_id, exc=exc) from exc


def _prepare_resume_components(
    *,
    inputs: Mapping[str, Any],
    extensions: ExtensionBindings | None,
    adapter: AF3AdapterProtocol | None,
    load_weights: bool,
) -> tuple[
    LoadedSnapshotBundle,
    ResolvedConfig,
    PreparedProblem,
    ScheduleProtocol,
    EvalProtocol,
    LossProtocol,
    LossProtocol,
    OptimizerProtocol,
    dict[str, ExtensionIdentity],
    VerifiedResumeContext,
]:
    """Load, reconstruct, and verify a complete snapshot strictly read-only BEFORE output_dir claim."""
    bundle = load_and_verify_snapshot(
        snapshot_ref=inputs.get("snapshot_ref"),
        run_dir=inputs.get("run_dir"),
        snapshot_id=inputs.get("snapshot_id"),
    )
    resolved = _reconstruct_resolved_config_from_doc(bundle.resolved_config_doc)
    if adapter is None:
        wpath = resolved.effective["model"].get("weights_path")
        if wpath is not None:
            check_path_readable(wpath, field="model.weights_path", allow_dir_or_file=True, phase="read.weights")
        else:
            raise _config_err(
                "model.weights_path",
                "Official AF3 weights_path is required when no adapter instance is provided.",
                phase="config.merged",
            )
    validate_builtin_optimizer_precision(resolved.effective, phase="config.merged")
    if adapter is None:
        _load_or_validate_adapter(
            resolved_config=resolved,
            adapter=None,
            load_weights=False,
            phase="api.resume",
            from_saved_snapshot=True,
        )

    # Verify saved extensions are cross-process locatable (CONTRACT) before importing caller extensions
    saved_compat = bundle.snapshot_doc.get("compatibility")
    if not isinstance(saved_compat, Mapping):
        raise _integrity_err("snapshot.compatibility", "Snapshot missing compatibility metadata.")
    saved_exts = saved_compat.get("extensions")
    if isinstance(saved_exts, Mapping):
        allowed_ext_roles = ("eval_loss", "opt_loss", "optimizer")
        allowed_ext_role_set = frozenset(allowed_ext_roles)
        for raw_role in saved_exts.keys():
            if not isinstance(raw_role, str) or raw_role not in allowed_ext_role_set:
                raise _integrity_err(
                    "snapshot.compatibility.extensions",
                    "Snapshot compatibility contains an unrecognized extension role.",
                    phase="resume.integrity",
                )
        for role in allowed_ext_roles:
            if role not in saved_exts:
                continue
            se = saved_exts[role]
            if not isinstance(se, Mapping):
                raise _integrity_err(
                    f"snapshot.compatibility.extensions.{role}",
                    f"Malformed snapshot extension metadata for {role!r}.",
                    phase="resume.integrity",
                )
            se_loc = se.get("locator")
            se_is_main = isinstance(se_loc, str) and (
                se_loc.split(":", 1)[0] == "__main__" or se_loc.split(":", 1)[0].startswith("__main__.")
            )
            if se.get("cross_process_locatable") is not True or se_is_main:
                raise _contract_err(
                    f"snapshot.compatibility.extensions.{role}",
                    f"Snapshot extension {role!r} is not cross-process locatable and cannot be resumed.",
                    phase="resume.contract",
                )

    with _precision_x64_context(resolved.precision_policy):
        opt_loss_fn, eval_loss_fn, optimizer, ext_ids, _resumable, _reasons = _resolve_extensions(
            effective_cfg=resolved.effective,
            inputs=inputs,
            bindings=extensions,
            need_opt_loss=True,
            need_optimizer=True,
            require_cross_process_locatable=True,
        )
        assert opt_loss_fn is not None and optimizer is not None

        from hallucination_lab.core.inputs import prepare_problem  # noqa: PLC0415

        prob_spec, _prob_doc, _blobs = _build_problem_input_spec(
            resolved.effective,
            precision_policy=resolved.precision_policy,
            allow_zero_design_vars=False,
            from_snapshot_problem_doc=bundle.problem_spec_doc,
            parent_run_dir=bundle.parent_run_dir,
        )
        prepared = prepare_problem(prob_spec)
        _validate_prepared_init_vars_finite(prepared, phase="resume.integrity", code=ErrorCode.INTEGRITY)
        saved_problem_digest = bundle.problem_spec_doc.get("problem_digest")
        if saved_problem_digest is not None and saved_problem_digest != prepared.problem_digest:
            raise _integrity_err(
                "input_digest",
                "Reconstructed problem_digest disagrees with snapshot problem_spec.json problem_digest.",
                phase="resume.integrity",
            )
        schedule, _sched_doc = _build_schedule(
            resolved.effective,
            precision_policy=resolved.precision_policy,
        )
        _validate_schedule_rep_constraints(schedule, prepared)
        eval_protocol = _build_eval_protocol_from_cfg(resolved, eval_loss_fn)

        if eval_protocol.eval_protocol_digest != bundle.eval_protocol.eval_protocol_digest:
            raise _integrity_err(
                "eval_protocol_digest",
                "Reconstructed EvalProtocol disagrees with snapshot eval_protocol_digest.",
                phase="resume.integrity",
            )

        # Check non-adapter compatibility BEFORE loading multi-GB weights so extension/config mismatches fail fast!
        active_adapter: AF3AdapterProtocol | None = adapter
        if active_adapter is None:
            if load_weights:
                active_adapter = _load_or_validate_adapter(
                    resolved_config=resolved,
                    adapter=None,
                    load_weights=True,
                    phase="api.resume",
                    from_saved_snapshot=True,
                )
        else:
            active_adapter = _load_or_validate_adapter(
                resolved_config=resolved,
                adapter=active_adapter,
                load_weights=False,
                phase="api.resume",
                check_msa_sampling_match=False,
                from_saved_snapshot=True,
            )

        run_cfg = resolved.effective["run"]
        root_seed = int(run_cfg["root_seed"])
        eval_seed = root_seed if run_cfg.get("eval_seed") is None else int(run_cfg["eval_seed"])

        # If adapter is still None (only possible if load_weights=False), require valid non-empty saved model identity
        if active_adapter is None:
            saved_model = saved_compat.get("model", {}) if isinstance(saved_compat, Mapping) else {}
            s_md = saved_model.get("model_digest")
            s_wd = saved_model.get("weights_digest")
            if not isinstance(s_md, str) or not s_md.strip():
                raise _integrity_err("snapshot.compatibility.model.model_digest", "Snapshot is missing non-empty model_digest.")
            if not isinstance(s_wd, str) or not s_wd.strip():
                raise _integrity_err("snapshot.compatibility.model.weights_digest", "Snapshot is missing non-empty weights_digest.")

            probe_exec_mode = str(resolved.effective["model"].get("execution_mode", "auto"))
            probe_cb = str(resolved.effective["model"].get("compute_backend", "native"))
            probe_impl, probe_cgp = _resolve_model_impl_and_cgp(
                resolved, from_saved_snapshot=True
            )
            probe_fast_cuda_info: dict[str, Any] | None = None
            if probe_impl in CUDA_IMPLEMENTATIONS and probe_cb == "pr2_m2":
                from hallucination_lab.core.sbp_cuda_fast import (  # noqa: PLC0415
                    build_fast_cuda_policy_info,
                    cuda_profile_for_implementation,
                    resolve_fast_cuda_policy_info,
                )

                probe_profile = cuda_profile_for_implementation(
                    probe_impl,
                    grad_precision=probe_cgp,
                    deterministic=True,
                )
                probe_incompat = find_fast_cuda_config_incompatibility(resolved.effective)
                if probe_incompat is not None:
                    probe_fast_cuda_info = build_fast_cuda_policy_info(
                        None, fallback_reason=probe_incompat
                    )
                else:
                    probe_fast_cuda_info = resolve_fast_cuda_policy_info(
                        resolved.effective["model"].get("weights_path"),
                        model_name=resolved.effective["model"].get("model_name"),
                        deterministic=True,
                        profile=probe_profile,
                    )
            derived_ekp: dict[str, Any] = build_af3_effective_kernel_policy_from_precision(
                resolved.precision_policy,
                compute_backend=probe_cb,  # type: ignore[arg-type]
                execution_mode=probe_exec_mode,  # type: ignore[arg-type]
                implementation=probe_impl,  # type: ignore[arg-type]
                fast_cuda_info=probe_fast_cuda_info,
            )

            class _SavedModelProbe:
                model_digest = s_md.strip()
                weights_digest = s_wd.strip()
                msa_sampling = str(resolved.effective["model"].get("msa_sampling", "af3"))
                num_msa = int(resolved.effective["model"].get("num_msa", 1024))
                precision_tier = resolved.precision_policy.tier
                implementation = probe_impl
                execution_mode = probe_exec_mode
                compute_backend = str(resolved.effective["model"].get("compute_backend", "native"))
                cuda_grad_precision = probe_cgp
                effective_kernel_policy = derived_ekp

            probe_adapter: Any = _SavedModelProbe()
        else:
            probe_adapter = active_adapter

        resume_ctx = prepare_and_verify_resume_state(
            snapshot_bundle=bundle,
            resolved_config=resolved,
            prepared=prepared,
            schedule=schedule,
            eval_protocol=eval_protocol,
            optimizer=optimizer,
            adapter=probe_adapter,
            extensions_identities=ext_ids,
            root_seed=root_seed,
            eval_seed=eval_seed,
        )
    return (
        bundle,
        resolved,
        prepared,
        schedule,
        eval_protocol,
        opt_loss_fn,
        eval_loss_fn,
        optimizer,
        ext_ids,
        resume_ctx,
    )


def resume(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
    _on_prepared_shape: Callable[[int, int], None] | None = None,
) -> Receipt:
    """Resume from a verified confirmed Snapshot into an exclusive new output directory."""
    req_id = _new_request_id("req")
    try:
        _, inputs, config, overrides = _validate_request_stage1(
            request,
            expected_operation="resume",
            extensions=extensions,
        )
        _precheck_declared_top_level_reads("resume", inputs)
        _validate_request_version(request)
        output_dir = Path(os.fspath(inputs["output_dir"]))

        # Configure deterministic XLA flags strictly before _prepare_resume_components
        # imports core.inputs / user extension modules that may trigger first `import jax`.
        configure_deterministic_xla_flags()
        # Validate the saved run and its parent history before claiming the child directory.
        (
            bundle,
            resolved,
            prepared,
            schedule,
            eval_protocol,
            opt_loss_fn,
            eval_loss_fn,
            optimizer,
            ext_ids,
            resume_ctx,
        ) = _prepare_resume_components(
            inputs=inputs,
            extensions=extensions,
            adapter=adapter,
            load_weights=False,
        )

        with _precision_x64_context(resolved.precision_policy):
            # If caller supplied a real AF3 weights path without injected adapter, load weights and
            # verify model/weights digest BEFORE checking output_dir so weights mismatch beats DESTINATION!
            active_adapter = adapter
            try:
                if active_adapter is None:
                    active_adapter = _load_or_validate_adapter(
                        resolved_config=resolved,
                        adapter=None,
                        load_weights=True,
                        phase="api.resume",
                        from_saved_snapshot=True,
                    )
                    assert active_adapter is not None
                    run_cfg = resolved.effective["run"]
                    root_seed = int(run_cfg["root_seed"])
                    eval_seed = root_seed if run_cfg.get("eval_seed") is None else int(run_cfg["eval_seed"])
                    resume_ctx = prepare_and_verify_resume_state(
                        snapshot_bundle=bundle,
                        resolved_config=resolved,
                        prepared=prepared,
                        schedule=schedule,
                        eval_protocol=eval_protocol,
                        optimizer=optimizer,
                        adapter=active_adapter,
                        extensions_identities=ext_ids,
                        root_seed=root_seed,
                        eval_seed=eval_seed,
                    )

                precheck_new_destination_readonly(
                    output_dir,
                    field="inputs.output_dir",
                    forbidden_source_dirs=(bundle.parent_run_dir,),
                )

                _notify_prepared_shape(_on_prepared_shape, prepared, resolved)

                final_status, payload = execute_resume(
                    output_dir=output_dir,
                    resume_ctx=resume_ctx,
                    resolved_config=resolved,
                    problem_spec_doc=bundle.problem_spec_doc,
                    schedule_spec_doc=bundle.schedule_spec_doc,
                    prepared=prepared,
                    schedule=schedule,
                    eval_protocol=eval_protocol,
                    opt_loss_fn=opt_loss_fn,
                    eval_loss_fn=eval_loss_fn,
                    optimizer=optimizer,
                    adapter=active_adapter,
                    extensions_identities=ext_ids,
                    input_blobs=resume_ctx.parent_input_blobs,
                    on_run_started=on_run_started,
                )
            finally:
                _safe_close_owned_adapter(active_adapter, caller_supplied=adapter is not None)
        return Receipt(
            version=SCHEMA_VERSION,
            operation="resume",
            request_id=req_id,
            run_id=str(payload["run_id"]),
            request_status=RequestStatus.DONE,
            run_status=final_status,
            payload=freeze_json_value(payload),
            error=None,
        )
    except Exception as exc:
        run_status_hint = _infer_error_run_status(exc)
        raise _wrap_receipt_error(
            operation="resume",
            request_id=req_id,
            exc=exc,
            run_status=run_status_hint,
        ) from exc


def export(request: Request) -> Receipt:
    """Strictly read-only verified export of a complete run into an exclusive new directory."""
    req_id = _new_request_id("req")
    try:
        _, inputs, config, overrides = _validate_request_stage1(request, expected_operation="export")
        run_dir = Path(os.fspath(inputs["run_dir"]))
        output_dir = Path(os.fspath(inputs["output_dir"]))
        raw_format = inputs.get("format", "json")

        # Error order: USAGE -> READ (run_dir) -> CONFIG (version, format) -> CONTRACT/INTEGRITY -> DESTINATION
        _precheck_declared_top_level_reads("export", inputs)
        _validate_request_version(request)
        fmt = validate_export_format(raw_format, field="format")

        loaded = load_run_state(run_dir, verify_artifacts=False, field="inputs.run_dir")
        verify_exportable_run(
            run_dir=loaded.run_dir,
            manifest=loaded.manifest,
            export_format=fmt,
        )
        verify_manifest_artifacts(loaded.run_dir, loaded.manifest, phase="export.integrity")
        payload = export_run_bundle(
            run_dir=loaded.run_dir,
            manifest=loaded.manifest,
            manifest_sha256=loaded.manifest_sha256,
            output_dir=output_dir,
            export_format=fmt,
        )
        return Receipt(
            version=SCHEMA_VERSION,
            operation="export",
            request_id=req_id,
            run_id=loaded.run_id,
            request_status=RequestStatus.DONE,
            run_status=loaded.run_status,
            payload=freeze_json_value(payload),
            error=None,
        )
    except Exception as exc:
        raise _wrap_receipt_error(operation="export", request_id=req_id, exc=exc) from exc


def batch(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_task_event: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> Receipt:
    """Execute a sequential single-GPU resident batch with per-task isolation, manifest, and resume."""
    req_id = _new_request_id("req")
    try:
        _, inputs, config, overrides = _validate_request_stage1(
            request,
            expected_operation="batch",
            extensions=extensions,
        )
        _precheck_declared_top_level_reads("batch", inputs)
        from hallucination_lab._batch import execute_batch  # noqa: PLC0415

        final_status, summary = execute_batch(
            inputs=inputs,
            config=config,
            overrides=overrides,
            request_version=request.version,
            run_task_fn=run,
            resume_task_fn=resume,
            reconstruct_resolved_config_fn=_reconstruct_resolved_config_from_doc,
            extensions=extensions,
            task_extensions=task_extensions,
            named_extensions=named_extensions,
            adapter=adapter,
            on_task_event=on_task_event,
        )
        return Receipt(
            version=SCHEMA_VERSION,
            operation="batch",
            request_id=req_id,
            run_id=str(summary["batch_id"]),
            request_status=RequestStatus.DONE,
            run_status=final_status,
            payload=freeze_json_value(summary),
            error=None,
        )
    except Exception as exc:
        run_status_hint = _infer_error_run_status(exc)
        if run_status_hint is None and isinstance(exc, HallucinationLabError) and exc.diagnostic.phase == "batch.interrupt":
            run_status_hint = RunStatus.INTERRUPTED
        raise _wrap_receipt_error(
            operation="batch",
            request_id=req_id,
            exc=exc,
            run_status=run_status_hint,
        ) from exc


def execute(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
    on_task_event: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> Receipt:
    """Unified Request dispatcher across all public operations (check/score/run/status/checkpoint/resume/stop/export/batch)."""
    req_id = _new_request_id("req")
    try:
        op, _inputs, _config, _overrides = _validate_request_stage1(request, extensions=extensions)
    except Exception as exc:
        op_name = (
            request.operation
            if isinstance(request, Request)
            and isinstance(request.operation, str)
            and request.operation in VALID_OPERATION_SET
            else "execute"
        )
        raise _wrap_receipt_error(operation=op_name, request_id=req_id, exc=exc) from exc

    if op == "check":
        return check(
            request,
            extensions=extensions,
            task_extensions=task_extensions,
            named_extensions=named_extensions,
            adapter=adapter,
        )
    if op == "score":
        return score(request, extensions=extensions, adapter=adapter)
    if op == "run":
        return run(request, extensions=extensions, adapter=adapter, on_run_started=on_run_started)
    if op == "status":
        return status(request)
    if op == "checkpoint":
        return checkpoint(request)
    if op == "resume":
        return resume(request, extensions=extensions, adapter=adapter, on_run_started=on_run_started)
    if op == "stop":
        return stop(request)
    if op == "export":
        return export(request)
    if op == "batch":
        return batch(
            request,
            extensions=extensions,
            task_extensions=task_extensions,
            named_extensions=named_extensions,
            adapter=adapter,
            on_task_event=on_task_event,
        )
    raise _wrap_receipt_error(
        operation=op,
        request_id=req_id,
        exc=_usage_err("operation", "Unsupported operation."),
    )
