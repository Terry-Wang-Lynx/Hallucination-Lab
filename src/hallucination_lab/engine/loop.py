"""Evaluate discrete candidates and publish one complete state after each update."""

from __future__ import annotations

import dataclasses
import hashlib
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from hallucination_lab.contracts import (
    ACCELERATED_COMPUTE_BACKENDS,
    AF3AdapterProtocol,
    AtomicFeatureMode,
    BackwardProtocol,
    CandidateEval,
    DesignSpace,
    DiffDeclaration,
    DiscreteCandidate,
    DistogramOutput,
    ErrorCode,
    EvalProtocol,
    FeatureStrategyProtocol,
    HardDecision,
    LoopHooksProtocol,
    LoopState,
    LossMetadata,
    LossProtocol,
    ModelIdentityFeatures,
    MultistateBinderProtocol,
    MultistateVjpMode,
    OptimizerProtocol,
    PrecisionPolicy,
    PreparedProblem,
    RepresentationProtocol,
    RunStatus,
    ScheduleProtocol,
    SeqRepresentation,
    StateId,
    StateLossView,
    StateStaticInput,
    StateTopologyMap,
    StepAtomMap,
    StepObs,
    VarId,
    canonical_typed_json_equal,
    is_better_candidate,
    resolve_eval_seed,
)
from hallucination_lab.contracts.base import make_error
from hallucination_lab.engine.adapter_checks import (
    validate_adapter_msa_sampling,
    validate_adapter_precision_policy,
    validate_forward_precision_policy,
)
from hallucination_lab.engine.alphabet import AF3_NUM_STANDARD_AA, encode_sequence
from hallucination_lab.engine.backward import (
    BackwardEngine,
    _check_forward_outputs_finite,
    can_pack,
)
from hallucination_lab.engine.features import make_step_masks
from hallucination_lab.engine.loss import (
    build_pure_hard_loss_input,
    compute_loss,
    extract_host_loss_scalars,
    validate_loss_protocol,
)
from hallucination_lab.engine.optimizer import (
    check_optimizer_state,
    checked_optimizer_step,
    checked_variables,
)
from hallucination_lab.engine.pytree import (
    dtype_from_name,
)
from hallucination_lab.engine.representation import _materialize_discrete_candidate


def _derive_u32_seed(domain: str, *parts: int | str) -> int:
    """Derive a deterministic unsigned 32-bit seed via SHA-256."""
    payload = "|".join([domain, *(str(p) for p in parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big", signed=False)


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepRngBundle:
    """Non-overlapping PRNG keys ``K_k`` for logical state point ``k``."""

    root_seed: int
    step_index: int
    rep_key: jax.Array
    model_keys: Mapping[StateId, jax.Array]
    opt_key: jax.Array


def derive_step_rng_bundle(root_seed: int, step_index: int, state_ids: Sequence[StateId]) -> StepRngBundle:
    """Derive keys from logical time so a resumed run can reconstruct the last step."""

    def key(domain, *parts):
        return jax.random.PRNGKey(_derive_u32_seed(domain, root_seed, step_index, *parts))

    return StepRngBundle(
        root_seed=root_seed,
        step_index=step_index,
        rep_key=key("rep_v1"),
        opt_key=key("opt_v1"),
        model_keys={sid: key("model_v1", sid) for sid in sorted(state_ids)},
    )


def _evaluation_keys(seed: int, protocol: EvalProtocol, commit: int, state_ids: Sequence[StateId]):
    # The protocol digest is part of the numerical definition of the key.
    parts = (seed, protocol.eval_protocol_digest)
    if protocol.eval_rng_policy == "fixed":
        domain = "eval_fixed_v1"
    elif protocol.eval_rng_policy == "per_step":
        domain = "eval_per_step_v1"
        parts += (commit,)
    else:
        raise ValueError(f"Unknown eval_rng_policy: {protocol.eval_rng_policy!r}")
    return {sid: jax.random.PRNGKey(_derive_u32_seed(domain, *parts, sid)) for sid in state_ids}


def validate_opt_loss_for_optimization(
    opt_loss_fn: LossProtocol,
    *,
    phase: str = "engine.init",
) -> LossMetadata:
    """Require an optimization loss whose scalar is minimized.

    To maximize F, supply a loss that returns -F and declares its own
    identity, parameters and terms. The independent evaluation loss can
    return F and rank higher scores first. A custom optimizer receives
    the raw gradient and chooses its own update rule.
    """
    meta = validate_loss_protocol(opt_loss_fn)

    if meta.direction != "minimize":
        raise make_error(
            ErrorCode.CONTRACT,
            phase,
            "opt_loss_fn.metadata.direction",
            "The optimization loss must minimize. To maximize F, minimize -F and evaluate F separately.",
        )
    return meta


def validate_eval_loss_matches_protocol(
    eval_loss_fn: LossProtocol,
    eval_protocol: EvalProtocol,
    *,
    phase: str = "engine.eval.contract",
) -> LossMetadata:
    """Verify ``eval_loss_fn.metadata`` strictly matches frozen ``EvalProtocol``."""
    meta = validate_loss_protocol(eval_loss_fn)

    for name in ("loss_id", "loss_version", "comparability_scope"):
        if getattr(meta, name) != getattr(eval_protocol, name):
            raise make_error(ErrorCode.CONTRACT, phase, "eval_loss_fn", f"{name} mismatch.")
    if meta.direction != eval_protocol.eval_direction:
        raise make_error(ErrorCode.CONTRACT, phase, "eval_loss_fn", "direction mismatch.")
    if not canonical_typed_json_equal(meta.params, eval_protocol.loss_params):
        raise make_error(ErrorCode.CONTRACT, phase, "eval_loss_fn", "loss_params mismatch.")
    return meta


def _resume_candidate(candidate: DiscreteCandidate, prepared: PreparedProblem):
    """A saved candidate must still match all fixed positions and bindings."""
    phase = "engine.resume"
    space = prepared.design_space
    if set(candidate.var_seqs) != set(space.vars):
        raise make_error(
            ErrorCode.CONTRACT, phase, "candidate", "Candidate variables do not match the problem."
        )
    ids = {vid: encode_sequence(seq, space.aa_alphabet) for vid, seq in candidate.var_seqs.items()}
    expected = _materialize_discrete_candidate(ids, space, prepared.state_statics, prepared.topology_maps)
    if candidate != expected:
        raise make_error(
            ErrorCode.CONTRACT,
            phase,
            "candidate",
            "Candidate sequences or ligands disagree with the problem.",
        )
    return ids


def _readonly_host_array(value: Any, *, dtype: Any | None = None) -> np.ndarray:
    """Return an independent, read-only host NumPy copy (never aliases input buffers)."""
    arr = np.array(value, dtype=dtype, copy=True)
    arr.setflags(write=False)
    return arr


def _detach_distogram_to_host(dgram: DistogramOutput) -> DistogramOutput:
    """Keep host copies independent of the adapter's output buffers."""
    return DistogramOutput(
        logits=_readonly_host_array(dgram.logits),
        probs=_readonly_host_array(dgram.probs),
        bin_edges=_readonly_host_array(dgram.bin_edges),
        contact_probs=_readonly_host_array(dgram.contact_probs),
        pair_valid_mask=_readonly_host_array(dgram.pair_valid_mask, dtype=bool),
        topology_digest=dgram.topology_digest,
        atom_map_digest=dgram.atom_map_digest,
        identity_digest=dgram.identity_digest,
        bin_endpoint_convention=dgram.bin_endpoint_convention,
        version=dgram.version,
    )


def build_pure_hard_representation(
    hard_decision: HardDecision,
    design_space: DesignSpace,
    param_dtype: jnp.dtype,
) -> SeqRepresentation:
    """Build a strictly discrete one-hot ``SeqRepresentation`` from ``HardDecision`` ONLY.

    Has no dependence on continuous ``DesignVars``, soft probabilities,
    temperature, or schedule soft/hard blending weights. All three
    injected channels (``token_seq``, ``msa_query_seq``, ``profile_seq``) equal
    the exact stop-gradient one-hot encoding of ``hard_decision.var_hard_aa_ids``.
    """
    ids_map: dict[VarId, jax.Array] = {}
    oh_map: dict[VarId, jax.Array] = {}
    for vid in sorted(design_space.vars.keys()):
        ids = jnp.asarray(hard_decision.var_hard_aa_ids[vid], dtype=jnp.int32)
        one_hot = jax.lax.stop_gradient(jax.nn.one_hot(ids, AF3_NUM_STANDARD_AA, dtype=param_dtype))
        ids_map[vid] = ids
        oh_map[vid] = one_hot

    return SeqRepresentation(
        mode="hard",
        continuous_seq=oh_map,
        probs=oh_map,
        pssm=oh_map,
        hard_one_hot=oh_map,
        hard_aa_ids=ids_map,
        token_seq=oh_map,
        msa_query_seq=oh_map,
        profile_seq=oh_map,
        diff_declaration=DiffDeclaration(
            diff_kind="detached",
            detached_branches=(
                "seq_rep_hard_stop",
                "msa_query_grad_disabled",
                "profile_grad_disabled",
            ),
        ),
    )


def _prepare_discrete_features(
    static: StateStaticInput,
    topology: StateTopologyMap,
    decision: HardDecision,
    mode: AtomicFeatureMode,
    *,
    feature_strategy: FeatureStrategyProtocol,
    adapter: AF3AdapterProtocol,
    cache: Any,
) -> tuple[ModelIdentityFeatures, StepAtomMap]:
    """Use the same atom-map policy for optimization and hard evaluation."""
    identity = feature_strategy.build_model_identity(static, topology, decision)
    # Custom strategies need only support the base protocol.
    options = {}
    if getattr(adapter, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS and hasattr(
        feature_strategy, "accelerate_ref_conformers"
    ):
        options["accelerate_ref_conformers"] = True
    atom_map = feature_strategy.prepare_atom_map(static, topology, decision, mode, cache=cache, **options)
    return identity, atom_map


def evaluate_hard_candidate(
    *,
    prepared: PreparedProblem,
    hard_decision: HardDecision,
    eval_protocol: EvalProtocol,
    eval_loss_fn: LossProtocol,
    binder: MultistateBinderProtocol,
    feature_strategy: FeatureStrategyProtocol,
    adapter: AF3AdapterProtocol,
    commit_seq: int = 0,
    source_step: int = 0,
    eval_seed: int = 0,
    atom_map_cache: Any | None = None,
    hard_eval_cache: Any | None = None,
    return_aux_embeddings: bool = False,
    retain_distograms: bool = False,
) -> CandidateEval:
    """Score without continuous variables. A fixed-key cache is local to a single run."""
    candidate = hard_decision.discrete_candidate
    cacheable = hard_eval_cache is not None and eval_protocol.eval_rng_policy == "fixed"
    if cacheable and candidate.sequence_key in hard_eval_cache:
        return dataclasses.replace(
            hard_eval_cache[candidate.sequence_key],
            commit_seq=commit_seq,
            source_step=source_step,
            candidate=candidate,
            cache_hit=True,
        )
    aa_alphabet = prepared.design_space.aa_alphabet
    state_ids = tuple(sorted(prepared.topology_maps))
    model_keys = _evaluation_keys(eval_seed, eval_protocol, commit_seq, state_ids)
    param_dtype = dtype_from_name(eval_protocol.precision_policy.param_dtype)
    # Validate loss_dtype up front (including float64/x64 preconditions).
    dtype_from_name(eval_protocol.precision_policy.loss_dtype)
    pure_hard_rep_params = eval_protocol.pure_hard_rep_params()
    pure_hard_rep = build_pure_hard_representation(
        hard_decision,
        prepared.design_space,
        param_dtype,
    )

    state_views: dict[StateId, StateLossView] = {}
    distogram_refs: dict[StateId, DistogramOutput] = {}

    for sid in state_ids:
        static_s = prepared.state_statics[sid]
        topo_s = prepared.topology_maps[sid]
        masks_s = prepared.static_masks[sid]

        identity_s, atom_map_s = _prepare_discrete_features(
            static_s,
            topo_s,
            hard_decision,
            eval_protocol.atomic_feature_mode,
            feature_strategy=feature_strategy,
            adapter=adapter,
            cache=atom_map_cache,
        )
        binding_s = binder.bind_state_seq(pure_hard_rep, static_s, topo_s, masks_s)
        if not prepared.design_space.vars and jnp.asarray(binding_s.token_seq).dtype != param_dtype:
            binding_s = dataclasses.replace(
                binding_s,
                continuous_seq=jax.lax.stop_gradient(
                    jnp.asarray(binding_s.continuous_seq, dtype=param_dtype)
                ),
                probs=jax.lax.stop_gradient(jnp.asarray(binding_s.probs, dtype=param_dtype)),
                pssm=jax.lax.stop_gradient(jnp.asarray(binding_s.pssm, dtype=param_dtype)),
                token_seq=jax.lax.stop_gradient(jnp.asarray(binding_s.token_seq, dtype=param_dtype)),
                msa_query_seq=jax.lax.stop_gradient(
                    jnp.asarray(binding_s.msa_query_seq, dtype=param_dtype)
                ),
                profile_seq=jax.lax.stop_gradient(jnp.asarray(binding_s.profile_seq, dtype=param_dtype)),
            )
        use_unified_pretrunk = can_pack(adapter, binder, feature_strategy)
        # Pure hard evaluation computes forward outputs only (no VJP / design gradients).
        # Forward values for recycle_grad_mode="last_only" and "full" are identical; using
        # "last_only" when R > 0 on an active Fast CUDA adapter prevents a spurious JAX fallback
        # while keeping JAX compile keys unchanged and leaving gradient-pass "full" semantics intact.
        eval_recycle_grad_mode: str = (
            "last_only"
            if (eval_protocol.recycle_count > 0 and bool(getattr(adapter, "fast_cuda_active", False)))
            else "full"
        )
        if use_unified_pretrunk:
            fwd_s = BackwardEngine.eval_state_forward_accelerated(
                sid=sid,
                static_s=static_s,
                topo_s=topo_s,
                static_masks_s=masks_s,
                atom_s=atom_map_s,
                ident_s=identity_s,
                binding_s=binding_s,
                aa_alphabet=aa_alphabet,
                atomic_feature_mode=eval_protocol.atomic_feature_mode,
                rep_params=pure_hard_rep_params,
                recycles=eval_protocol.recycle_count,
                model_key_s=model_keys[sid],
                recycle_grad_mode=eval_recycle_grad_mode,
                adapter=adapter,
                return_aux_embeddings=return_aux_embeddings,
            )
        else:
            feats_s = feature_strategy.assemble_step_features(
                static_s,
                topo_s,
                masks_s,
                atom_map_s,
                identity_s,
                binding_s,
                aa_alphabet,
                eval_protocol.atomic_feature_mode,
                pure_hard_rep_params,
            )
            fwd_s = adapter.forward(
                feats_s,
                atom_map_s,
                identity_s,
                eval_protocol.recycle_count,
                model_keys[sid],
                recycle_grad_mode=eval_recycle_grad_mode,  # type: ignore[arg-type]
                return_aux_embeddings=return_aux_embeddings,
            )
        validate_forward_precision_policy(
            fwd_s,
            eval_protocol.precision_policy,
            phase="engine.eval.forward",
        )
        _check_forward_outputs_finite({sid: fwd_s}, adapter)

        step_masks = make_step_masks(masks_s, atom_map_s)

        state_views[sid] = StateLossView(
            state_id=sid,
            forward_out=fwd_s,
            distogram=fwd_s.distogram,
            topology_map=topo_s,
            atom_map=atom_map_s,
            identity_features=identity_s,
            masks=step_masks,
            seq_binding=binding_s,
            static_context=static_s,
            reference_structures=static_s.reference_structures,
        )
        if retain_distograms:
            distogram_refs[sid] = _detach_distogram_to_host(fwd_s.distogram)

    loss_input = build_pure_hard_loss_input(
        states=MappingProxyType(state_views),
        loss_cfg=eval_protocol.loss_params,
    )
    loss_out = compute_loss(
        eval_loss_fn,
        loss_input,
        expected_dtype=eval_protocol.precision_policy.loss_dtype,
    )
    eval_score, eval_terms = extract_host_loss_scalars(loss_out)

    candidate_eval = CandidateEval(
        commit_seq=commit_seq,
        source_step=source_step,
        candidate=candidate,
        eval_score=eval_score,
        eval_terms=MappingProxyType(dict(eval_terms)),
        eval_direction=eval_protocol.eval_direction,
        distogram_refs=MappingProxyType(dict(distogram_refs)),
        cache_hit=False,
    )

    if cacheable:
        hard_eval_cache[candidate.sequence_key] = candidate_eval
    return candidate_eval


@dataclasses.dataclass(frozen=True)
class LoopOutcome:
    """The caller already owns the committed state and history."""

    run_status: RunStatus
    stop_reason: str | None = None


def resume_state(
    state: LoopState,
    history: Sequence[CandidateEval],
    prepared: PreparedProblem,
    optimizer: OptimizerProtocol,
    policy: PrecisionPolicy,
    schedule: ScheduleProtocol,
    seed: int,
    protocol: EvalProtocol,
):
    """Check the stored boundary before advancing. Task and backend matching are handled by storage."""
    step = state.step_index
    if (
        state.commit_seq != step
        or state.schedule_state.step_index != step
        or state.schedule_state.total_steps != schedule.total_steps
        or state.hard_decision.step_index != step
        or state.rng_state.get("root_seed") != seed
        or len(history) != step + 1
    ):
        raise make_error(
            ErrorCode.INTEGRITY,
            "engine.resume",
            "step",
            "Inconsistent checkpoint step, schedule or random seed.",
        )
    best = history[0]
    for index, item in enumerate(history):
        if (
            item.commit_seq != index
            or item.source_step != index
            or item.eval_direction != protocol.eval_direction
        ):
            raise make_error(
                ErrorCode.INTEGRITY, "engine.resume", "history", "Inconsistent evaluation history."
            )
        if is_better_candidate(item, best):
            best = item
    for saved, expected in ((state.final_eval, history[-1]), (state.best_eval, best)):
        if (
            saved is None
            or saved.commit_seq != expected.commit_seq
            or saved.eval_score != expected.eval_score
            or saved.candidate != expected.candidate
        ):
            raise make_error(
                ErrorCode.INTEGRITY, "engine.resume", "history", "Inconsistent final or best evaluation."
            )

    ids = _resume_candidate(history[-1].candidate, prepared)
    if (
        state.hard_decision.discrete_candidate != history[-1].candidate
        or state.hard_decision.var_hard_aa_ids != ids
    ):
        raise make_error(
            ErrorCode.INTEGRITY,
            "engine.resume",
            "hard_decision",
            "Checkpoint decision differs from last evaluation.",
        )
    check_optimizer_state(state.optimizer_state, optimizer.metadata, step)
    variables = checked_variables(state.design_vars, prepared.design_space, policy, "design_vars")
    return dataclasses.replace(
        state, design_vars=MappingProxyType(variables), best_eval=best, final_eval=history[-1]
    )


def run_loop(
    *,
    prepared: PreparedProblem,
    schedule: ScheduleProtocol,
    representation: RepresentationProtocol,
    binder: MultistateBinderProtocol,
    feature_strategy: FeatureStrategyProtocol,
    adapter: AF3AdapterProtocol,
    opt_loss_fn: LossProtocol,
    eval_loss_fn: LossProtocol,
    optimizer: OptimizerProtocol,
    backward: BackwardProtocol,
    eval_protocol: EvalProtocol,
    precision_policy: PrecisionPolicy,
    root_seed: int,
    eval_seed: int | None = None,
    hooks: LoopHooksProtocol,
    vjp_mode: MultistateVjpMode = "auto",
    atom_map_cache: Any | None = None,
    initial_loop_state: LoopState | None = None,
    parent_history: Sequence[CandidateEval] = (),
    return_aux_embeddings: bool = False,
    retain_distograms: bool = False,
) -> LoopOutcome:
    """Run updates 0 to N-1, evaluating each discrete candidate from 0 to N.

    The optimizer consumes the derivative of a loss to minimize. To maximize
    a function F, minimize -F and use F as the separate evaluation score.
    Ranking only sees the discrete candidate, never the optimizer's variables.
    """

    if type(root_seed) is not int or (eval_seed is not None and type(eval_seed) is not int):
        raise ValueError("Seeds must be integers.")
    eval_seed = resolve_eval_seed(root_seed, eval_seed)
    state_ids = tuple(sorted(prepared.topology_maps))
    space = prepared.design_space
    if not space.vars or not state_ids:
        raise ValueError("Optimization requires at least one state and variable.")
    if eval_protocol.precision_policy != precision_policy:
        raise ValueError("Optimization and evaluation must use the same precision policy.")
    validate_adapter_precision_policy(adapter, precision_policy)
    validate_adapter_msa_sampling(prepared, adapter)
    validate_opt_loss_for_optimization(opt_loss_fn)
    validate_eval_loss_matches_protocol(eval_loss_fn, eval_protocol)
    meta = optimizer.metadata
    total_steps = schedule.total_steps

    hard_eval_cache = {} if eval_protocol.eval_rng_policy == "fixed" else None
    if atom_map_cache is None:
        atom_map_cache = {}
    loop_state = initial_loop_state
    if loop_state is None:
        if parent_history:
            raise ValueError("Fresh runs cannot attach an earlier evaluation history.")
        variables = checked_variables(prepared.init_vars, space, precision_policy, "init_vars")
        opt_state = optimizer.init(variables, space, precision_policy)
        check_optimizer_state(opt_state, meta, 0)
        sched = schedule.initial_state()
        first_step = 0
    else:
        if hard_eval_cache is not None:
            # Reuse the first evaluation just as an uninterrupted run would.
            for item in parent_history:
                hard_eval_cache.setdefault(item.candidate.sequence_key, item)
        first_step = loop_state.step_index + 1

    for step in range(first_step, total_steps + 1):
        opt_loss = opt_terms = None
        if loop_state is not None:
            t = step - 1
            previous = loop_state.schedule_state
            keys = derive_step_rng_bundle(root_seed, t, state_ids)
            identities, atom_maps = {}, {}
            for sid in state_ids:
                identities[sid], atom_maps[sid] = _prepare_discrete_features(
                    prepared.state_statics[sid],
                    prepared.topology_maps[sid],
                    loop_state.hard_decision,
                    previous.atomic_feature_mode,
                    feature_strategy=feature_strategy,
                    adapter=adapter,
                    cache=atom_map_cache,
                )
            loss, grads, _, outputs = backward.value_and_grad(
                loop_state.design_vars,
                prepared=prepared,
                sched_state=previous,
                hard_decision=loop_state.hard_decision,
                atom_maps=atom_maps,
                identities=identities,
                model_keys=keys.model_keys,
                rep_key=keys.rep_key,
                representation=representation,
                binder=binder,
                feature_strategy=feature_strategy,
                adapter=adapter,
                loss_fn=opt_loss_fn,
                vjp_mode=vjp_mode,
                precision_policy=precision_policy,
                return_aux_embeddings=return_aux_embeddings,
            )
            del outputs
            opt_loss, opt_terms = extract_host_loss_scalars(loss)
            obs = StepObs(step_index=t, total_loss=opt_loss, terms=MappingProxyType(opt_terms))
            variables, opt_state, _ = checked_optimizer_step(
                optimizer,
                loop_state.design_vars,
                grads,
                loop_state.optimizer_state,
                previous.opt_params,
                keys.opt_key,
                design_space=space,
                precision_policy=precision_policy,
                obs=obs,
            )
            sched = schedule.advance(previous, obs=obs)

        if sched.step_index != step or sched.total_steps != total_steps:
            raise make_error(
                ErrorCode.CONTRACT, "engine.schedule", "step", "Schedule returned an unexpected step."
            )
        keys = derive_step_rng_bundle(root_seed, step, state_ids)
        decision = representation.project_hard(
            variables, space, prepared.state_statics, prepared.topology_maps, sched, keys.rep_key
        )
        evaluation = evaluate_hard_candidate(
            prepared=prepared,
            hard_decision=decision,
            eval_protocol=eval_protocol,
            eval_loss_fn=eval_loss_fn,
            binder=binder,
            feature_strategy=feature_strategy,
            adapter=adapter,
            commit_seq=step,
            source_step=step,
            eval_seed=eval_seed,
            atom_map_cache=atom_map_cache,
            hard_eval_cache=hard_eval_cache,
            return_aux_embeddings=return_aux_embeddings,
            retain_distograms=retain_distograms,
        )
        best = (
            evaluation
            if loop_state is None or is_better_candidate(evaluation, loop_state.best_eval)
            else loop_state.best_eval
        )
        loop_state = LoopState(
            step_index=step,
            commit_seq=step,
            design_vars=MappingProxyType(dict(variables)),
            optimizer_state=opt_state,
            schedule_state=sched,
            rng_state={"root_seed": root_seed},
            hard_decision=decision,
            best_eval=best,
            final_eval=evaluation,
        )
        saved = hooks.on_commit(
            loop_state, evaluation, opt_loss=opt_loss, opt_terms=opt_terms
        )
        # A persistent commit may replace host arrays with file references.
        if saved is not None and saved is not evaluation:
            if best is evaluation:
                best = saved
            evaluation = saved
            loop_state = dataclasses.replace(loop_state, final_eval=saved, best_eval=best)
            if hard_eval_cache is not None:
                hard_eval_cache[saved.candidate.sequence_key] = saved
        if not sched.is_terminal and hooks.poll_control(loop_state) == "stop":
            return LoopOutcome(RunStatus.STOPPED, "hook_requested_stop")

    return LoopOutcome(RunStatus.COMPLETED)
