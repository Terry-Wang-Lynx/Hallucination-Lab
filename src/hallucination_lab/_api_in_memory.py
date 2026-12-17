"""In-memory Python API operations (``check_problem``, ``score_candidate``, ``run_in_memory``).

For callers managing their own storage and passing Python objects directly.
Dependencies: stdlib, ``contracts``, ``config``, ``results``, and ``_api_inputs``
(compute modules under ``core`` and ``runtime`` are imported lazily inside functions).
"""

from __future__ import annotations

import dataclasses
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence
import uuid

from hallucination_lab._api_inputs import (
    _ensure_prepared_problem,
    build_fixed_candidate,
)
from hallucination_lab.config import RunConfig, resolve_run_config
from hallucination_lab.contracts import (
    ACCELERATED_COMPUTE_BACKENDS,
    AF3AdapterProtocol,
    BackwardProtocol,
    CandidateEval,
    Diagnostic,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    FeatureStrategyProtocol,
    HallucinationLabError,
    LoopHooksProtocol,
    LoopState,
    LossProtocol,
    MultistateBinderProtocol,
    OptimizerProtocol,
    PrecisionPolicy,
    PreparedProblem,
    Receipt,
    RepresentationProtocol,
    RequestStatus,
    ResolvedConfig,
    Result,
    RunStatus,
    SCHEMA_VERSION,
    ScheduleProtocol,
    StateForwardOutput,
    StateId,
    configure_deterministic_xla_flags,
    extract_msa_selection_digests,
    freeze_json_value,
    resolve_eval_seed,
    resolve_execution_plan,
)
from hallucination_lab.results import (
    HardEvalDedupCache,
    ResultTracker,
    validate_candidate_eval,
)


def _new_request_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _validate_in_memory_adapter(
    *,
    prepared: PreparedProblem,
    adapter: AF3AdapterProtocol | None,
    run_cfg: RunConfig,
    target_policy: PrecisionPolicy,
    precision_phase: str,
    policy_phase: str,
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
    allow_none_adapter: bool = False,
) -> None:
    """Validate adapter precision/backend/execution/implementation/MSA contracts against ``RunConfig``."""
    from hallucination_lab.core.loss import (  # noqa: PLC0415
        validate_adapter_compute_backend,
        validate_adapter_cuda_grad_precision,
        validate_adapter_execution_mode,
        validate_adapter_implementation,
        validate_adapter_msa_sampling,
        validate_adapter_precision_policy,
    )

    if not allow_none_adapter or adapter is not None:
        validate_adapter_precision_policy(adapter, target_policy, phase=precision_phase)
        validate_adapter_compute_backend(
            adapter,
            expected_compute_backend=run_cfg.compute_backend,
            phase=policy_phase,
            mismatch_code=mismatch_code,
        )
        validate_adapter_execution_mode(
            adapter,
            expected_execution_mode=run_cfg.execution_mode,
            phase=policy_phase,
            mismatch_code=mismatch_code,
        )
        validate_adapter_implementation(
            adapter,
            expected_implementation=run_cfg.implementation,
            phase=policy_phase,
            mismatch_code=mismatch_code,
        )
        validate_adapter_cuda_grad_precision(
            adapter,
            expected_implementation=run_cfg.implementation,
            expected_cuda_grad_precision=run_cfg.cuda_grad_precision,
            phase=policy_phase,
            mismatch_code=mismatch_code,
        )
    validate_adapter_msa_sampling(
        prepared,
        adapter,
        expected_msa_sampling=run_cfg.msa_sampling,
        expected_num_msa=run_cfg.num_msa,
        phase=policy_phase,
        mismatch_code=mismatch_code,
        check_layout=True,
    )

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

    from hallucination_lab.core.loss import validate_loss_protocol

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

    target_policy = (
        resolved_eval_protocol.precision_policy
        if operation == "score" and resolved_eval_protocol is not None
        else run_cfg.precision_policy
    )
    _validate_in_memory_adapter(
        prepared=prepared,
        adapter=adapter,
        run_cfg=run_cfg,
        target_policy=target_policy,
        precision_phase="api.check",
        policy_phase="api.check",
        allow_none_adapter=True,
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
    from hallucination_lab.core.loss import validate_loss_protocol
    from hallucination_lab.core.multistate import MultistateBinder

    run_cfg, resolved_cfg = resolve_run_config(config, overrides=overrides)
    prepared = _ensure_prepared_problem(problem)
    eval_meta = validate_loss_protocol(eval_loss_fn)
    active_protocol = (
        run_cfg.build_eval_protocol(eval_meta) if eval_protocol is None else eval_protocol
    )
    _validate_in_memory_adapter(
        prepared=prepared,
        adapter=adapter,
        run_cfg=run_cfg,
        target_policy=active_protocol.precision_policy,
        precision_phase="api.score",
        policy_phase="api.score",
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
        else resolve_eval_seed(run_cfg.root_seed, run_cfg.eval_seed)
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
    from hallucination_lab.core.loss import validate_loss_protocol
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
    is_resume = initial_loop_state is not None
    _validate_in_memory_adapter(
        prepared=prepared,
        adapter=adapter,
        run_cfg=run_cfg,
        target_policy=run_cfg.precision_policy,
        precision_phase="api.run",
        policy_phase="api.resume" if is_resume else "api.run",
        mismatch_code=ErrorCode.INTEGRITY if is_resume else ErrorCode.CONTRACT,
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
