"""Differentiate a loss across one or several model states.

BackwardEngine.value_and_grad selects a joint or two-pass vector-Jacobian
product (VJP). A VJP multiplies an output gradient by the transpose of the
local Jacobian. The joint path differentiates the whole objective at once.
The two-pass path first collects state outputs, then applies the loss VJP
and pulls gradients back one state at a time. The accelerated path consumes
the last state's saved pullback first to avoid two live sets of activations.

For design variables x, representation R(x), state binding B_s(R), and
model output Y_s = F_s(B_s), write L_z for the partial derivative of the
loss with respect to each explicit input z. The total gradient is

    dL/dx = L_x + J_R.T @ (L_R + sum_s J_Bs.T @ (L_Bs + J_Fs.T @ L_Ys))

Y_s includes the distogram and all differentiable auxiliary outputs.
Dropping direct terms or auxiliary gradients would change custom losses.
Only numeric PyTrees cross the JAX trace. Metadata stays on the host.
"""

from __future__ import annotations

from collections import OrderedDict
from types import MappingProxyType
from typing import Any, Mapping

import jax
import jax.numpy as jnp

from hallucination_lab.contracts import (
    ACCELERATED_COMPUTE_BACKENDS,
    AF3AdapterProtocol,
    BackwardProtocol,
    DesignGrads,
    DesignVars,
    Diagnostic,
    DiffDeclaration,
    ErrorCode,
    FeatureStrategyProtocol,
    GradRecord,
    HallucinationLabError,
    HardDecision,
    LossInput,
    LossMetadata,
    LossOutput,
    LossProtocol,
    ModelIdentityFeatures,
    MultistateBinderProtocol,
    MultistateVjpMode,
    PrecisionPolicy,
    PreparedProblem,
    RepresentationProtocol,
    ScheduleState,
    StateForwardOutput,
    StateId,
    StateLossView,
    StateMasks,
    StepAtomMap,
    VarId,
    aggregate_diff_declarations,
)
from hallucination_lab.core.features import make_step_masks
from hallucination_lab.core.loss import (
    compute_loss,
    resolve_adapter_precision_policy,
    validate_adapter_msa_sampling,
    validate_adapter_precision_policy,
    validate_forward_precision_policy,
    validate_loss_output,
    validate_loss_protocol,
)
from hallucination_lab.core.pytree import (
    AtomFeaturesNumeric,
    ForwardOutputMeta,
    ForwardOutputNonDiff,
    ForwardOutputNumeric,
    IdentityNumeric,
    SeqBindingMeta,
    SeqBindingNumeric,
    SeqRepMeta,
    StepFeaturesDiff,
    add_pytrees,
    dtype_from_name,
    is_pytree_finite,
    pack_forward_output,
    pack_seq_binding,
    pack_seq_rep,
    unpack_forward_output,
    unpack_seq_binding,
    unpack_seq_rep,
    validate_design_vars,
)


@jax.jit
def _all_output_cotangents_strict_zero(ct_y: ForwardOutputNumeric) -> jax.Array:
    """Return scalar True iff every leaf in ``ct_y`` (logits, probs, contact_probs, aux_diff) is strictly zero.

    Inspects IEEE-754 non-sign bits via ``lax.bitcast_convert_type`` for floating-point leaves so that
    only exact ``+0.0`` / ``-0.0`` pass (immune to hardware FTZ/DAZ subnormal flushing; returns False
    for any non-zero normal, subnormal, NaN, or +/-Inf leaf) without transferring full tensors to host.
    """
    leaves = jax.tree_util.tree_leaves(ct_y)
    if not leaves:
        return jnp.asarray(True)
    checks = []
    for leaf in leaves:
        dt = leaf.dtype
        if dt in (jnp.float16, jnp.bfloat16):
            bits = jax.lax.bitcast_convert_type(leaf, jnp.uint16)
            checks.append(jnp.all(jnp.equal(jnp.bitwise_and(bits, jnp.uint16(0x7FFF)), jnp.uint16(0))))
        elif dt == jnp.float32:
            bits = jax.lax.bitcast_convert_type(leaf, jnp.uint32)
            checks.append(jnp.all(jnp.equal(jnp.bitwise_and(bits, jnp.uint32(0x7FFFFFFF)), jnp.uint32(0))))
        elif dt == jnp.float64:
            bits = jax.lax.bitcast_convert_type(leaf, jnp.uint64)
            checks.append(
                jnp.all(jnp.equal(jnp.bitwise_and(bits, jnp.uint64(0x7FFFFFFFFFFFFFFF)), jnp.uint64(0)))
            )
        else:
            checks.append(jnp.all(jnp.equal(leaf, jnp.zeros((), dtype=dt))))
    return jnp.all(jnp.stack(checks))


def _is_verified_builtin_af3_adapter(adapter: Any) -> bool:
    """Return True ONLY for the verified built-in AF3Adapter (never arbitrary custom adapters)."""
    return (
        type(adapter).__name__ == "AF3Adapter"
        and type(adapter).__module__ == "hallucination_lab.core.af3_adapter"
    )


def _resolve_vjp_mode(vjp_mode: MultistateVjpMode, num_states: int) -> MultistateVjpMode:
    if vjp_mode == "auto":
        return "joint" if num_states <= 1 else "two_pass"
    if vjp_mode in ("joint", "two_pass"):
        return vjp_mode
    raise HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONFIG,
            phase="backward",
            field="vjp_mode",
            impact="Unsupported multistate VJP mode.",
            message=f"vjp_mode must be 'auto', 'joint', or 'two_pass', got {vjp_mode!r}.",
        )
    )


def _check_forward_outputs_finite(
    forward_outs: Mapping[StateId, StateForwardOutput],
) -> None:
    for sid in sorted(forward_outs.keys()):
        fwd = forward_outs[sid]
        flag_ok = bool(jnp.asarray(fwd.finite_ok))
        diff_num, _, _ = pack_forward_output(fwd)
        leaves_ok = bool(is_pytree_finite(diff_num))
        if not (flag_ok and leaves_ok):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.EXECUTION,
                    phase="forward",
                    field=f"states.{sid}",
                    impact="Non-finite forward output detected on host; silent continuation is forbidden.",
                    message=(
                        f"Non-finite forward output in state {sid!r} "
                        f"(finite_ok={flag_ok}, leaves_finite={leaves_ok})."
                    ),
                )
            )


def _check_grads_finite_and_norms(
    grads: Mapping[VarId, jax.Array],
    reference_vars: Mapping[VarId, jax.Array],
) -> tuple[dict[VarId, jax.Array], dict[VarId, float]]:
    if set(grads.keys()) != set(reference_vars.keys()):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.EXECUTION,
                phase="backward",
                field="design_grads",
                impact="Gradient PyTree keys disagree with DesignVars.",
                message=f"grad keys {sorted(grads.keys())} != var keys {sorted(reference_vars.keys())}.",
            )
        )
    checked: dict[VarId, jax.Array] = {}
    norms: dict[VarId, float] = {}
    for vid in sorted(reference_vars.keys()):
        g = jnp.asarray(grads[vid])
        ref = reference_vars[vid]
        if g.shape != ref.shape or g.dtype != ref.dtype:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.EXECUTION,
                    phase="backward",
                    field=f"design_grads.{vid}",
                    impact="Gradient shape or dtype disagrees with DesignVars.",
                    message=(
                        f"design_grads[{vid!r}] has shape={g.shape}, dtype={g.dtype}; "
                        f"expected shape={ref.shape}, dtype={ref.dtype}."
                    ),
                )
            )
        if not bool(jnp.all(jnp.isfinite(g))):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.EXECUTION,
                    phase="backward",
                    field=f"design_grads.{vid}",
                    impact="Non-finite gradient detected on host; silent zeroing is forbidden.",
                    message=f"Non-finite gradient in design_vars[{vid!r}] during backward pass.",
                )
            )
        checked[vid] = g
        norms[vid] = float(jnp.linalg.norm(g))
    return checked, norms


def _ws_wh_mode(w: float) -> int:
    if w == 0.0:
        return 0
    if w == 1.0:
        return 1
    return 2


def _lru_store(cache: OrderedDict[Any, Any], key: Any, value: Any, maxsize: int = 32) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > maxsize:
        cache.popitem(last=False)


def _get_cuda_traced_runtime(adapter: Any) -> Any | None:
    rt = getattr(adapter, "_fast_cuda_runtime", None)
    if (
        rt is not None
        and callable(getattr(rt, "track_traced_ctx_scope", None))
        and callable(getattr(rt, "release_traced_ctx_ids", None))
    ):
        return rt
    return None


def _sync_traced_ctx_arrays(*values: Any) -> None:
    """Wait for the device before releasing a host callback context.

    JAX can return before a pure_callback has consumed its inputs. Each
    context ID keeps host state and the saved CUDA generation available
    for backward. Synchronize outputs before copying or releasing IDs.
    Two-pass evaluation consumes the last state's saved activations
    first so earlier states can reuse that memory during recomputation.
    """
    for val in values:
        if val is not None:
            jax.block_until_ready(val)
    effects_barrier = getattr(jax, "effects_barrier", None)
    if callable(effects_barrier):
        try:
            effects_barrier()
        except Exception:
            pass


def _get_adapter_caches(
    adapter: Any,
) -> tuple[OrderedDict[Any, Any], OrderedDict[Any, Any], OrderedDict[Any, Any]]:
    """Bounded LRU caches stored on adapter so repeated run_in_memory passes stay compile-free."""
    caches = getattr(adapter, "_backward_caches", None)
    if caches is None:
        caches = (OrderedDict(), OrderedDict(), OrderedDict())
        setattr(adapter, "_backward_caches", caches)
    return caches


class BackwardEngine(BackwardProtocol):
    """Exact total-VJP engine supporting Joint baseline and memory-bounded Two-Pass Multistate."""

    def value_and_grad(
        self,
        design_vars: DesignVars,
        *,
        prepared: PreparedProblem,
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        atom_maps: Mapping[StateId, StepAtomMap],
        identities: Mapping[StateId, ModelIdentityFeatures],
        model_keys: Mapping[StateId, Any],
        rep_key: Any | None = None,
        representation: RepresentationProtocol,
        binder: MultistateBinderProtocol,
        feature_strategy: FeatureStrategyProtocol,
        adapter: AF3AdapterProtocol,
        loss_fn: LossProtocol,
        vjp_mode: MultistateVjpMode = "auto",
        precision_policy: PrecisionPolicy | None = None,
        return_aux_embeddings: bool = False,
    ) -> tuple[LossOutput, DesignGrads, GradRecord, Mapping[StateId, StateForwardOutput]]:
        if not isinstance(return_aux_embeddings, bool):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="backward",
                    field="return_aux_embeddings",
                    impact="return_aux_embeddings must be a boolean flag.",
                    message=(
                        "Expected bool for return_aux_embeddings, "
                        f"got {type(return_aux_embeddings).__name__}."
                    ),
                )
            )

        loss_meta = validate_loss_protocol(loss_fn)

        # Verify actual adapter precision policy BEFORE any model call (never infer from array dtype).
        if precision_policy is None:
            active_policy = resolve_adapter_precision_policy(
                adapter, phase="backward.precision"
            )
        else:
            active_policy = validate_adapter_precision_policy(
                adapter, precision_policy, phase="backward.precision"
            )
        validate_adapter_msa_sampling(prepared, adapter, phase="backward")
        try:
            expected_param_dtype = dtype_from_name(active_policy.param_dtype)
        except ValueError as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="backward.precision",
                    field="precision_policy.param_dtype",
                    impact="PrecisionPolicy.param_dtype is unavailable in the active JAX runtime.",
                    message=str(exc),
                )
            ) from exc

        try:
            hard_decision.verify_digest()
        except ValueError as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="backward",
                    field="hard_decision",
                    impact="HardDecision integrity verification failed.",
                    message=str(exc),
                )
            ) from exc

        try:
            dv_dict = validate_design_vars(
                design_vars,
                prepared.design_space,
                expected_dtype=expected_param_dtype,
            )
        except ValueError as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="backward",
                    field="design_vars",
                    impact="Invalid DesignVars passed to Backward.value_and_grad.",
                    message=str(exc),
                )
            ) from exc

        for vid, arr in dv_dict.items():
            if not bool(jnp.all(jnp.isfinite(arr))):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.EXECUTION,
                        phase="backward.input",
                        field=f"design_vars.{vid}",
                        impact="Non-finite DesignVars passed to backward pass.",
                        message=f"design_vars[{vid!r}] contains NaN or Inf.",
                    )
                )

        state_ids = tuple(sorted(prepared.topology_maps.keys()))
        if not state_ids:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="backward",
                    field="states",
                    impact="At least one state is required.",
                    message="PreparedProblem contains zero states.",
                )
            )
        state_set = set(state_ids)
        for name, mapping in (
            ("state_statics", prepared.state_statics),
            ("static_masks", prepared.static_masks),
            ("atom_maps", atom_maps),
            ("identities", identities),
            ("model_keys", model_keys),
        ):
            if set(mapping.keys()) != state_set:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="backward",
                        field=name,
                        impact="Per-state mappings disagree with PreparedProblem state IDs.",
                        message=f"{name} keys {sorted(mapping.keys())} != {list(state_ids)}.",
                    )
                )

        # Build concrete read-only step masks before differentiation so traced arrays are never converted to NumPy.
        step_masks: dict[StateId, StateMasks] = {
            sid: make_step_masks(prepared.static_masks[sid], atom_maps[sid])
            for sid in state_ids
        }

        resolved_mode = _resolve_vjp_mode(vjp_mode, len(state_ids))
        aa_alphabet = prepared.design_space.aa_alphabet

        compute_backend = getattr(adapter, "compute_backend", "native")
        use_unified_pretrunk = (
            compute_backend in ACCELERATED_COMPUTE_BACKENDS
            or self._is_builtin_pretrunk_eligible(
                representation=representation,
                binder=binder,
                feature_strategy=feature_strategy,
                adapter=adapter,
            )
        )
        if use_unified_pretrunk:
            if resolved_mode == "joint":
                loss_out, raw_grads, forward_outs, diff_decls = self._run_joint_accelerated(
                    dv_dict=dv_dict,
                    state_ids=state_ids,
                    aa_alphabet=aa_alphabet,
                    prepared=prepared,
                    step_masks=step_masks,
                    sched_state=sched_state,
                    hard_decision=hard_decision,
                    atom_maps=atom_maps,
                    identities=identities,
                    model_keys=model_keys,
                    rep_key=rep_key,
                    representation=representation,
                    binder=binder,
                    feature_strategy=feature_strategy,
                    adapter=adapter,
                    loss_fn=loss_fn,
                    active_policy=active_policy,
                    return_aux_embeddings=return_aux_embeddings,
                )
            else:
                loss_out, raw_grads, forward_outs, diff_decls = self._run_two_pass_accelerated(
                    dv_dict=dv_dict,
                    state_ids=state_ids,
                    aa_alphabet=aa_alphabet,
                    prepared=prepared,
                    step_masks=step_masks,
                    sched_state=sched_state,
                    hard_decision=hard_decision,
                    atom_maps=atom_maps,
                    identities=identities,
                    model_keys=model_keys,
                    rep_key=rep_key,
                    representation=representation,
                    binder=binder,
                    feature_strategy=feature_strategy,
                    adapter=adapter,
                    loss_fn=loss_fn,
                    active_policy=active_policy,
                    return_aux_embeddings=return_aux_embeddings,
                )
        elif resolved_mode == "joint":
            loss_out, raw_grads, forward_outs, diff_decls = self._run_joint(
                dv_dict=dv_dict,
                state_ids=state_ids,
                aa_alphabet=aa_alphabet,
                prepared=prepared,
                step_masks=step_masks,
                sched_state=sched_state,
                hard_decision=hard_decision,
                atom_maps=atom_maps,
                identities=identities,
                model_keys=model_keys,
                rep_key=rep_key,
                representation=representation,
                binder=binder,
                feature_strategy=feature_strategy,
                adapter=adapter,
                loss_fn=loss_fn,
                active_policy=active_policy,
                return_aux_embeddings=return_aux_embeddings,
            )
        else:
            loss_out, raw_grads, forward_outs, diff_decls = self._run_two_pass(
                dv_dict=dv_dict,
                state_ids=state_ids,
                aa_alphabet=aa_alphabet,
                prepared=prepared,
                step_masks=step_masks,
                sched_state=sched_state,
                hard_decision=hard_decision,
                atom_maps=atom_maps,
                identities=identities,
                model_keys=model_keys,
                rep_key=rep_key,
                representation=representation,
                binder=binder,
                feature_strategy=feature_strategy,
                adapter=adapter,
                loss_fn=loss_fn,
                active_policy=active_policy,
                return_aux_embeddings=return_aux_embeddings,
            )

        # Validate finiteness and provenance on the host rather than silently zeroing invalid values.
        _check_forward_outputs_finite(forward_outs)
        validate_loss_output(
            loss_out,
            expected_metadata=loss_meta,
            expected_dtype=active_policy.loss_dtype,
            check_finite=True,
        )
        checked_grads, grad_norms = _check_grads_finite_and_norms(raw_grads, dv_dict)

        agg_decl = aggregate_diff_declarations(diff_decls)
        grad_record = GradRecord(
            diff_status=agg_decl.diff_kind,
            surrogate_sources=agg_decl.surrogate_sources,
            detached_branches=agg_decl.detached_branches,
            finite_ok=True,
            vjp_mode=resolved_mode,
            grad_norms=grad_norms,
        )
        return loss_out, checked_grads, grad_record, forward_outs

    @staticmethod
    def _eval_state_forward(
        *,
        static_s: Any,
        topo_s: Any,
        masks_s: StateMasks,
        atom_s: StepAtomMap,
        ident_s: ModelIdentityFeatures,
        binding_s: Any,
        aa_alphabet: tuple[str, ...],
        sched_state: ScheduleState,
        model_key_s: Any,
        feature_strategy: FeatureStrategyProtocol,
        adapter: AF3AdapterProtocol,
        active_policy: PrecisionPolicy,
        return_aux_embeddings: bool,
    ) -> tuple[Any, StateForwardOutput]:
        """Single shared per-state feature assembly, adapter forward, and precision check."""
        feats_s = feature_strategy.assemble_step_features(
            static_s,
            topo_s,
            masks_s,
            atom_s,
            ident_s,
            binding_s,
            aa_alphabet,
            sched_state.atomic_feature_mode,
            sched_state.rep_params,
        )
        fwd_s = adapter.forward(
            feats_s,
            atom_s,
            ident_s,
            sched_state.recycle_count,
            model_key_s,
            recycle_grad_mode=sched_state.recycle_grad_mode,
            return_aux_embeddings=return_aux_embeddings,
        )
        validate_forward_precision_policy(
            fwd_s, active_policy, phase="backward.forward"
        )
        return feats_s, fwd_s

    def _run_joint(
        self,
        *,
        dv_dict: dict[VarId, jax.Array],
        state_ids: tuple[StateId, ...],
        aa_alphabet: tuple[str, ...],
        prepared: PreparedProblem,
        step_masks: Mapping[StateId, StateMasks],
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        atom_maps: Mapping[StateId, StepAtomMap],
        identities: Mapping[StateId, ModelIdentityFeatures],
        model_keys: Mapping[StateId, Any],
        rep_key: Any | None,
        representation: RepresentationProtocol,
        binder: MultistateBinderProtocol,
        feature_strategy: FeatureStrategyProtocol,
        adapter: AF3AdapterProtocol,
        loss_fn: LossProtocol,
        active_policy: PrecisionPolicy,
        return_aux_embeddings: bool,
    ) -> tuple[LossOutput, dict[VarId, jax.Array], dict[StateId, StateForwardOutput], list[DiffDeclaration]]:
        # Pure host metadata captured without any JAX tracers.
        host_meta_box: dict[str, Any] = {}

        def _obj_fn(dv: dict[VarId, jax.Array]):
            seq_rep = representation.apply(dv, sched_state, hard_decision, rep_key=rep_key)
            decls: list[DiffDeclaration] = [seq_rep.diff_declaration]
            views: dict[StateId, StateLossView] = {}
            fwd_numeric_pack: dict[StateId, tuple[ForwardOutputNumeric, ForwardOutputNonDiff]] = {}
            fwd_metas: dict[StateId, ForwardOutputMeta] = {}

            for sid in state_ids:
                static_s = prepared.state_statics[sid]
                topo_s = prepared.topology_maps[sid]
                masks_s = step_masks[sid]
                atom_s = atom_maps[sid]
                ident_s = identities[sid]

                binding_s = binder.bind_state_seq(seq_rep, static_s, topo_s, masks_s)
                feats_s, fwd_s = self._eval_state_forward(
                    static_s=static_s,
                    topo_s=topo_s,
                    masks_s=masks_s,
                    atom_s=atom_s,
                    ident_s=ident_s,
                    binding_s=binding_s,
                    aa_alphabet=aa_alphabet,
                    sched_state=sched_state,
                    model_key_s=model_keys[sid],
                    feature_strategy=feature_strategy,
                    adapter=adapter,
                    active_policy=active_policy,
                    return_aux_embeddings=return_aux_embeddings,
                )
                decls.append(binding_s.diff_declaration)
                decls.append(feats_s.diff_declaration)
                decls.append(fwd_s.diff_declaration)

                y_diff_s, y_nondiff_s, y_meta_s = pack_forward_output(fwd_s)
                fwd_numeric_pack[sid] = (y_diff_s, y_nondiff_s)
                fwd_metas[sid] = y_meta_s
                views[sid] = StateLossView(
                    state_id=sid,
                    forward_out=fwd_s,
                    distogram=fwd_s.distogram,
                    topology_map=topo_s,
                    atom_map=atom_s,
                    identity_features=ident_s,
                    masks=masks_s,
                    seq_binding=binding_s,
                    static_context=static_s,
                    reference_structures=static_s.reference_structures,
                )

            loss_input = LossInput(
                states=views,
                design_vars=dv,
                seq_rep=seq_rep,
                sched_params=sched_state.loss_params,
                loss_cfg=loss_fn.metadata.params,
            )
            loss_out = compute_loss(
                loss_fn,
                loss_input,
                expected_dtype=active_policy.loss_dtype,
                check_finite=False,
            )
            decls.append(loss_out.metadata.diff_declaration)

            # Store strictly non-tracer host metadata; return ONLY registered numeric PyTrees in aux!
            host_meta_box["loss_metadata"] = loss_out.metadata
            host_meta_box["loss_version"] = loss_out.version
            host_meta_box["fwd_metas"] = fwd_metas
            host_meta_box["decls"] = decls
            terms_dict = {k: jnp.asarray(v) for k, v in loss_out.terms.items()}
            return loss_out.total_loss, (terms_dict, fwd_numeric_pack)

        cuda_rt = _get_cuda_traced_runtime(adapter)
        if cuda_rt is not None:
            with cuda_rt.track_traced_ctx_scope() as joint_cids:
                out_to_sync: Any = None
                try:
                    (total_loss, (terms_primal, fwd_numeric_primal)), grads = jax.value_and_grad(
                        _obj_fn, argnums=0, has_aux=True
                    )(dv_dict)
                    out_to_sync = (total_loss, terms_primal, fwd_numeric_primal, grads)
                finally:
                    _sync_traced_ctx_arrays(out_to_sync)
                    if joint_cids:
                        cuda_rt.release_traced_ctx_ids(joint_cids)
        else:
            (total_loss, (terms_primal, fwd_numeric_primal)), grads = jax.value_and_grad(
                _obj_fn, argnums=0, has_aux=True
            )(dv_dict)

        loss_metadata: LossMetadata = host_meta_box["loss_metadata"]
        loss_out = LossOutput(
            total_loss=total_loss,
            terms=terms_primal,
            metadata=loss_metadata,
            version=host_meta_box["loss_version"],
        )
        fwd_metas: dict[StateId, ForwardOutputMeta] = host_meta_box["fwd_metas"]
        fwd_outs: dict[StateId, StateForwardOutput] = {
            sid: unpack_forward_output(
                fwd_numeric_primal[sid][0],
                fwd_numeric_primal[sid][1],
                fwd_metas[sid],
            )
            for sid in state_ids
        }
        return loss_out, grads, fwd_outs, host_meta_box["decls"]

    def _run_two_pass(
        self,
        *,
        dv_dict: dict[VarId, jax.Array],
        state_ids: tuple[StateId, ...],
        aa_alphabet: tuple[str, ...],
        prepared: PreparedProblem,
        step_masks: Mapping[StateId, StateMasks],
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        atom_maps: Mapping[StateId, StepAtomMap],
        identities: Mapping[StateId, ModelIdentityFeatures],
        model_keys: Mapping[StateId, Any],
        rep_key: Any | None,
        representation: RepresentationProtocol,
        binder: MultistateBinderProtocol,
        feature_strategy: FeatureStrategyProtocol,
        adapter: AF3AdapterProtocol,
        loss_fn: LossProtocol,
        active_policy: PrecisionPolicy,
        return_aux_embeddings: bool,
    ) -> tuple[LossOutput, dict[VarId, jax.Array], dict[StateId, StateForwardOutput], list[DiffDeclaration]]:
        # Pass 1a: Differentiable Representation + per-state Binding (registered pure-numeric PyTrees)
        rb_meta_box: dict[str, Any] = {}

        def _rep_and_bind(dv: dict[VarId, jax.Array]):
            seq_rep = representation.apply(dv, sched_state, hard_decision, rep_key=rep_key)
            rep_num, rep_meta = pack_seq_rep(seq_rep)
            bind_nums: dict[StateId, SeqBindingNumeric] = {}
            bind_metas: dict[StateId, SeqBindingMeta] = {}
            for sid in state_ids:
                b_s = binder.bind_state_seq(
                    seq_rep,
                    prepared.state_statics[sid],
                    prepared.topology_maps[sid],
                    step_masks[sid],
                )
                b_num, b_meta = pack_seq_binding(b_s)
                bind_nums[sid] = b_num
                bind_metas[sid] = b_meta
            rb_meta_box["rep_meta"] = rep_meta
            rb_meta_box["bind_metas"] = bind_metas
            return rep_num, bind_nums

        (rep_num_prim, bind_nums_prim), vjp_rep_bind = jax.vjp(_rep_and_bind, dv_dict)
        rep_meta = rb_meta_box["rep_meta"]
        bind_metas: dict[StateId, SeqBindingMeta] = rb_meta_box["bind_metas"]

        def _make_state_forward_fn(
            sid: StateId,
            *,
            meta_box: dict[str, Any] | None = None,
        ):
            static_s = prepared.state_statics[sid]
            topo_s = prepared.topology_maps[sid]
            masks_s = step_masks[sid]
            atom_s = atom_maps[sid]
            ident_s = identities[sid]
            b_meta_s = bind_metas[sid]
            m_key_s = model_keys[sid]

            def _state_forward_fn(
                b_num: SeqBindingNumeric,
            ) -> tuple[ForwardOutputNumeric, ForwardOutputNonDiff]:
                b_s = unpack_seq_binding(b_num, b_meta_s)
                feats_s, fwd_s = self._eval_state_forward(
                    static_s=static_s,
                    topo_s=topo_s,
                    masks_s=masks_s,
                    atom_s=atom_s,
                    ident_s=ident_s,
                    binding_s=b_s,
                    aa_alphabet=aa_alphabet,
                    sched_state=sched_state,
                    model_key_s=m_key_s,
                    feature_strategy=feature_strategy,
                    adapter=adapter,
                    active_policy=active_policy,
                    return_aux_embeddings=return_aux_embeddings,
                )
                y_diff_s, y_nondiff_s, y_meta_s = pack_forward_output(fwd_s)
                if meta_box is not None:
                    meta_box["feats_decl"] = feats_s.diff_declaration
                    meta_box["fwd_decl"] = fwd_s.diff_declaration
                    meta_box["y_meta"] = y_meta_s
                return y_diff_s, y_nondiff_s

            return _state_forward_fn

        # Pass 1b: Per-state AD-primal forward using the exact same _make_state_forward_fn
        # and jax.vjp(..., has_aux=True) setup as Pass 2b so retained COMPLETE Y_s
        # (distogram + full aux_outputs) is evaluated at the identical AD-primal point
        # differentiated in Pass 2b.
        #
        # Memory lifecycle: during each state `sid`, jax.vjp temporarily allocates
        # O(1 state) AD residuals (subject to adapter remat settings); we immediately
        # discard the pullback closure and synchronize retained outputs before moving
        # to the next state so residuals never accumulate across all S states.
        forward_outs: dict[StateId, StateForwardOutput] = {}
        y_diffs_prim: dict[StateId, ForwardOutputNumeric] = {}
        y_nondiffs: dict[StateId, ForwardOutputNonDiff] = {}
        y_metas: dict[StateId, ForwardOutputMeta] = {}
        decls: list[DiffDeclaration] = [rep_meta.diff_declaration]

        cuda_rt = _get_cuda_traced_runtime(adapter)
        for sid in state_ids:
            state_meta_box: dict[str, Any] = {}
            state_fwd_fn = _make_state_forward_fn(sid, meta_box=state_meta_box)
            if cuda_rt is not None:
                with cuda_rt.track_traced_ctx_scope() as sc_tmp:
                    out_to_sync: Any = None
                    try:
                        y_diff_s, vjp_state_tmp, y_nondiff_s = jax.vjp(
                            state_fwd_fn, bind_nums_prim[sid], has_aux=True
                        )
                        del vjp_state_tmp, state_fwd_fn
                        out_to_sync = (y_diff_s, y_nondiff_s)
                    finally:
                        _sync_traced_ctx_arrays(out_to_sync)
                        if sc_tmp:
                            cuda_rt.release_traced_ctx_ids(sc_tmp)
            else:
                y_diff_s, vjp_state_tmp, y_nondiff_s = jax.vjp(
                    state_fwd_fn, bind_nums_prim[sid], has_aux=True
                )
                del vjp_state_tmp, state_fwd_fn
                jax.block_until_ready((y_diff_s, y_nondiff_s))

            y_meta_s: ForwardOutputMeta = state_meta_box["y_meta"]
            fwd_s = unpack_forward_output(y_diff_s, y_nondiff_s, y_meta_s)
            forward_outs[sid] = fwd_s
            y_diffs_prim[sid] = y_diff_s
            y_nondiffs[sid] = y_nondiff_s
            y_metas[sid] = y_meta_s
            decls.append(bind_metas[sid].diff_declaration)
            decls.append(state_meta_box["feats_decl"])
            decls.append(state_meta_box["fwd_decl"])

        # Pass 2a: Exact Loss VJP wrt (design_vars, seq_rep, {seq_binding_s}, {Y_s})
        # Keep arrays in a plain dictionary so no tracer escapes the loss VJP.
        loss_meta_box: dict[str, Any] = {}

        def _loss_stage(
            dv: dict[VarId, jax.Array],
            rep_num: Any,
            bind_nums: Mapping[StateId, SeqBindingNumeric],
            y_diffs: Mapping[StateId, ForwardOutputNumeric],
        ):
            seq_rep = unpack_seq_rep(rep_num, rep_meta)
            views: dict[StateId, StateLossView] = {}
            for sid in state_ids:
                b_s = unpack_seq_binding(bind_nums[sid], bind_metas[sid])
                fwd_s = unpack_forward_output(y_diffs[sid], y_nondiffs[sid], y_metas[sid])
                views[sid] = StateLossView(
                    state_id=sid,
                    forward_out=fwd_s,
                    distogram=fwd_s.distogram,
                    topology_map=prepared.topology_maps[sid],
                    atom_map=atom_maps[sid],
                    identity_features=identities[sid],
                    masks=step_masks[sid],
                    seq_binding=b_s,
                    static_context=prepared.state_statics[sid],
                    reference_structures=prepared.state_statics[sid].reference_structures,
                )
            loss_input = LossInput(
                states=views,
                design_vars=dv,
                seq_rep=seq_rep,
                sched_params=sched_state.loss_params,
                loss_cfg=loss_fn.metadata.params,
            )
            loss_out_local = compute_loss(
                loss_fn,
                loss_input,
                expected_dtype=active_policy.loss_dtype,
                check_finite=False,
            )
            loss_meta_box["metadata"] = loss_out_local.metadata
            loss_meta_box["version"] = loss_out_local.version
            terms_dict = {k: jnp.asarray(v) for k, v in loss_out_local.terms.items()}
            return loss_out_local.total_loss, terms_dict

        total_loss, vjp_loss, terms_primal = jax.vjp(
            _loss_stage, dv_dict, rep_num_prim, bind_nums_prim, y_diffs_prim, has_aux=True
        )
        loss_out = LossOutput(
            total_loss=total_loss,
            terms=terms_primal,
            metadata=loss_meta_box["metadata"],
            version=loss_meta_box["version"],
        )
        decls.append(loss_out.metadata.diff_declaration)
        ct_vars_dir, ct_rep_dir, ct_binds_dir, ct_ys = vjp_loss(
            jnp.ones((), dtype=jnp.asarray(total_loss).dtype)
        )
        del vjp_loss

        # Pass 2b: Per-state forward VJP using the exact same _make_state_forward_fn
        # and jax.vjp(..., has_aux=True) setup as Pass 1b (one state active in memory
        # at a time; same model_keys[sid], masks, identities, and schedule settings).
        ct_binds_total: dict[StateId, SeqBindingNumeric] = {}
        for sid in state_ids:
            state_fwd_fn = _make_state_forward_fn(sid)
            if cuda_rt is not None:
                with cuda_rt.track_traced_ctx_scope() as sc_recomp:
                    out_to_sync: Any = None
                    try:
                        y_diff_unused, vjp_state, y_nondiff_unused = jax.vjp(
                            state_fwd_fn, bind_nums_prim[sid], has_aux=True
                        )
                        del y_diff_unused, y_nondiff_unused, state_fwd_fn
                        (ct_bind_from_f,) = vjp_state(ct_ys[sid])
                        del vjp_state
                        out_to_sync = ct_bind_from_f
                    finally:
                        _sync_traced_ctx_arrays(out_to_sync)
                        if sc_recomp:
                            cuda_rt.release_traced_ctx_ids(sc_recomp)
            else:
                y_diff_unused, vjp_state, y_nondiff_unused = jax.vjp(
                    state_fwd_fn, bind_nums_prim[sid], has_aux=True
                )
                del y_diff_unused, y_nondiff_unused, state_fwd_fn
                (ct_bind_from_f,) = vjp_state(ct_ys[sid])
                del vjp_state
            ct_binds_total[sid] = add_pytrees(ct_binds_dir[sid], ct_bind_from_f)
            del ct_bind_from_f
            jax.block_until_ready(ct_binds_total[sid])

        # Pass 2c: Unified pullback through Representation + Multistate bindings + direct vars grad
        (ct_vars_from_rb,) = vjp_rep_bind((ct_rep_dir, ct_binds_total))
        total_grads = add_pytrees(ct_vars_dir, ct_vars_from_rb)
        return loss_out, total_grads, forward_outs, decls


    # -----------------------------------------------------------------------
    # Accelerated paths keep the requested precision:
    # compiled representation, binding, and feature assembly; device-cached
    # static, atom, and identity packing; and live native compute_loss using
    # current-step metadata rather than cached compile-time metadata.
    # -----------------------------------------------------------------------

    @staticmethod
    def _is_builtin_pretrunk_eligible(
        *,
        representation: RepresentationProtocol,
        binder: MultistateBinderProtocol,
        feature_strategy: FeatureStrategyProtocol,
        adapter: AF3AdapterProtocol,
    ) -> bool:
        """Return True when all pre-trunk components are built-in implementations supported by the accelerated path."""
        from hallucination_lab.core.features import FeatureStrategy  # noqa: PLC0415
        from hallucination_lab.core.multistate import MultistateBinder  # noqa: PLC0415
        from hallucination_lab.core.representation import SequenceRepresentation  # noqa: PLC0415

        return (
            type(representation) is SequenceRepresentation
            and type(binder) is MultistateBinder
            and type(feature_strategy) is FeatureStrategy
            and hasattr(adapter, "_forward_prepacked_diff")
            and hasattr(adapter, "_pack_aux_cached_from_static")
            and hasattr(adapter, "_pack_atom_cached")
            and hasattr(adapter, "_pack_identity_cached")
        )

    def _validate_accelerated_protocols(
        self,
        *,
        representation: RepresentationProtocol,
        binder: MultistateBinderProtocol,
        feature_strategy: FeatureStrategyProtocol,
        adapter: AF3AdapterProtocol,
    ) -> None:
        from hallucination_lab.core.features import FeatureStrategy  # noqa: PLC0415
        from hallucination_lab.core.multistate import MultistateBinder  # noqa: PLC0415
        from hallucination_lab.core.representation import SequenceRepresentation  # noqa: PLC0415

        backend_name = getattr(adapter, "compute_backend", "pr2_m1")
        if (
            type(representation) is not SequenceRepresentation
            or type(binder) is not MultistateBinder
            or type(feature_strategy) is not FeatureStrategy
            or not hasattr(adapter, "_forward_prepacked_diff")
        ):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="backward.compute_backend",
                    field="compute_backend",
                    impact=f"compute_backend={backend_name!r} refuses silent fallback to native.",
                    message=(
                        f"compute_backend={backend_name!r} requires built-in SequenceRepresentation, "
                        "MultistateBinder, FeatureStrategy, and a compatible adapter "
                        f"(got representation={type(representation).__name__}, "
                        f"binder={type(binder).__name__}, "
                        f"feature_strategy={type(feature_strategy).__name__}, "
                        f"adapter={type(adapter).__name__}). Use compute_backend='native' "
                        "for custom protocol overrides."
                    ),
                )
            )

    def _get_editable_token_mask_np(
        self,
        ed_cache: OrderedDict[Any, Any],
        static_s: Any,
        topo_s: Any,
        static_masks_s: Any,
    ) -> Any:
        import numpy as np  # noqa: PLC0415

        ckey = (topo_s.topology_digest, static_s.static_digest, int(static_s.token_bucket))
        hit = ed_cache.get(ckey)
        if hit is not None:
            ed_cache.move_to_end(ckey)
            return hit
        editable_token_mask_np = np.zeros((int(static_s.token_bucket),), dtype=bool)
        if topo_s.num_residues > 0:
            res_to_tok_np = np.asarray(topo_s.residue_to_token, dtype=np.int32)
            editable_res_np = np.asarray(static_masks_s.editable_residue_mask, dtype=bool)
            editable_token_mask_np[res_to_tok_np] = editable_res_np
        editable_token_mask_np.setflags(write=False)
        _lru_store(ed_cache, ckey, editable_token_mask_np, maxsize=32)
        return editable_token_mask_np

    def _get_or_compile_rep_and_bind(
        self,
        *,
        rb_cache: OrderedDict[Any, Any],
        prepared: PreparedProblem,
        state_ids: tuple[StateId, ...],
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        dv_dict: dict[VarId, jax.Array],
        representation: RepresentationProtocol,
        binder: MultistateBinderProtocol,
    ):
        from hallucination_lab.core.representation import (  # noqa: PLC0415
            _build_active_diff_declaration,
            normalize_aa_bias,
            normalize_allowed_aa_mask,
        )

        rep_params = sched_state.rep_params
        space = prepared.design_space
        first_dtype = next(iter(dv_dict.values())).dtype if dv_dict else jnp.float32
        bias_map = normalize_aa_bias(rep_params.aa_bias, space, first_dtype)
        mask_map = normalize_allowed_aa_mask(rep_params.allowed_aa_mask, space)
        ws_mode = _ws_wh_mode(float(rep_params.soft_weight))
        wh_mode = _ws_wh_mode(float(rep_params.hard_weight))
        has_bias = bias_map is not None
        has_mask = mask_map is not None

        # All non-traced metadata captured in meta_box (SeqRepMeta, SeqBindingMeta) is
        # 100% determined by this key; all per-step dynamic tensors/scalars are passed as args.
        rb_key = (
            prepared.problem_digest,
            state_ids,
            tuple(prepared.topology_maps[s].topology_digest for s in state_ids),
            tuple(prepared.state_statics[s].static_digest for s in state_ids),
            str(first_dtype),
            rep_params.mode,
            ws_mode,
            wh_mode,
            rep_params.bias_placement,
            rep_params.ste_backend,
            bool(rep_params.logits_mask_zero),
            rep_params.token_seq_source,
            rep_params.msa_query_source,
            rep_params.profile_source,
            bool(rep_params.msa_query_grad),
            bool(rep_params.profile_grad),
            has_bias,
            has_mask,
        )
        entry = rb_cache.get(rb_key)
        if entry is None:
            meta_box: dict[str, Any] = {}
            static_rep_params = rep_params
            static_rep_impl = representation
            static_binder_impl = binder

            @jax.jit
            def _jit_rb(
                dv_in: dict[VarId, jax.Array],
                hard_ids_in: dict[VarId, jax.Array],
                alpha_arr: jax.Array,
                temp_arr: jax.Array,
                ws_arr: jax.Array,
                wh_arr: jax.Array,
                bias_in: Any,
                mask_in: Any,
            ):
                seq_rep = static_rep_impl._apply_traced_numeric(  # type: ignore[attr-defined]
                    dv_in,
                    hard_ids_in,
                    alpha_arr=alpha_arr,
                    temp_arr=temp_arr,
                    ws_arr=ws_arr,
                    wh_arr=wh_arr,
                    ws_mode=ws_mode,
                    wh_mode=wh_mode,
                    bias_map=bias_in if has_bias else None,
                    mask_map=mask_in if has_mask else None,
                    rep_params=static_rep_params,
                )
                rep_num, rep_meta = pack_seq_rep(seq_rep)
                bind_nums: dict[StateId, SeqBindingNumeric] = {}
                bind_hard_ids: dict[StateId, jax.Array] = {}
                bind_static_metas: dict[StateId, tuple[StateId, DiffDeclaration, int]] = {}
                for sid in state_ids:
                    b_s = static_binder_impl.bind_state_seq(
                        seq_rep,
                        prepared.state_statics[sid],
                        prepared.topology_maps[sid],
                        prepared.static_masks[sid],
                    )
                    b_num, b_meta = pack_seq_binding(b_s)
                    bind_nums[sid] = b_num
                    bind_hard_ids[sid] = b_s.hard_aa_ids
                    bind_static_metas[sid] = (
                        b_meta.state_id,
                        b_meta.diff_declaration,
                        b_meta.version,
                    )
                # Store static non-array metadata only, without JAX arrays or tracers.
                meta_box["rep_static_meta"] = (
                    rep_meta.mode,
                    rep_meta.diff_declaration,
                    rep_meta.version,
                )
                meta_box["bind_static_metas"] = bind_static_metas
                rep_hard_ids = {
                    vid: seq_rep.hard_aa_ids[vid] for vid in sorted(seq_rep.hard_aa_ids.keys())
                }
                return rep_num, bind_nums, rep_hard_ids, bind_hard_ids

            entry = (_jit_rb, meta_box)
            _lru_store(rb_cache, rb_key, entry, maxsize=32)
        else:
            rb_cache.move_to_end(rb_key)

        jit_rb, meta_box = entry
        hard_ids_in = {
            vid: jnp.asarray(hard_decision.var_hard_aa_ids[vid], dtype=jnp.int32)
            for vid in sorted(space.vars.keys())
        }
        alpha_arr = jnp.asarray(float(rep_params.alpha), dtype=first_dtype)
        temp_arr = jnp.asarray(float(rep_params.temperature), dtype=first_dtype)
        ws_arr = jnp.asarray(float(rep_params.soft_weight), dtype=first_dtype)
        wh_arr = jnp.asarray(float(rep_params.hard_weight), dtype=first_dtype)
        bias_in = bias_map if has_bias else ()
        mask_in = mask_map if has_mask else ()
        rep_decl = _build_active_diff_declaration(rep_params)
        return jit_rb, meta_box, (hard_ids_in, alpha_arr, temp_arr, ws_arr, wh_arr, bias_in, mask_in), rep_decl

    @staticmethod
    def _build_live_rb_metas(
        meta_box: Mapping[str, Any],
        rep_hard_ids: Mapping[VarId, jax.Array],
        bind_hard_ids: Mapping[StateId, jax.Array],
    ) -> tuple[SeqRepMeta, dict[StateId, SeqBindingMeta]]:
        mode, rep_decl, rep_ver = meta_box["rep_static_meta"]
        rep_meta = SeqRepMeta(
            mode=mode,
            hard_aa_ids=MappingProxyType(dict(rep_hard_ids)),
            diff_declaration=rep_decl,
            version=rep_ver,
        )
        bind_metas = {
            sid: SeqBindingMeta(
                state_id=st_id,
                hard_aa_ids=bind_hard_ids[sid],
                diff_declaration=b_decl,
                version=b_ver,
            )
            for sid, (st_id, b_decl, b_ver) in meta_box["bind_static_metas"].items()
        }
        return rep_meta, bind_metas

    def _get_or_compile_assemble_diff(
        self,
        *,
        asm_cache: OrderedDict[Any, Any],
        sid: StateId,
        static_s: Any,
        topo_s: Any,
        static_masks_s: Any,
        atom_s: StepAtomMap,
        ident_s: ModelIdentityFeatures,
        bind_meta_s: SeqBindingMeta,
        aa_alphabet: tuple[str, ...],
        sched_state: ScheduleState | None = None,
        atomic_feature_mode: Any | None = None,
        rep_params: Any | None = None,
        feature_strategy: FeatureStrategyProtocol,
        seq_dtype: Any,
    ):
        eff_mode = sched_state.atomic_feature_mode if atomic_feature_mode is None else atomic_feature_mode
        eff_rp = sched_state.rep_params if rep_params is None else rep_params
        # Validate live step atom_map / identity static bucket & mode contracts on every step.
        if atom_s.atomic_feature_mode != eff_mode:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="features.assemble",
                    field="atomic_feature_mode",
                    impact="StepAtomMap atomic_feature_mode mismatch.",
                    message=(
                        f"StepAtomMap.atomic_feature_mode={atom_s.atomic_feature_mode!r} != "
                        f"requested mode={eff_mode!r}."
                    ),
                )
            )
        if not (static_s.token_bucket == atom_s.token_bucket == ident_s.token_bucket):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="features.assemble",
                    field="token_bucket",
                    impact="Step token_bucket mismatch.",
                    message=(
                        f"token_bucket mismatch: static={static_s.token_bucket}, "
                        f"atom_map={atom_s.token_bucket}, identity={ident_s.token_bucket}."
                    ),
                )
            )

        # FeatureStrategy.assemble_step_features computes (aatype_feat, msa_query_seq_32, profile)
        # and diff_declaration solely from (static_s, topo_s, static_masks_s, b_s, aa_alphabet,
        # atomic_feature_mode, rep_params.{msa_query_grad, profile_grad}); no dynamic atom/identity
        # arrays or digests affect these outputs. Live atom_s & ident_s are passed directly to
        # adapter._forward_prepacked_diff and live StateLossView.
        asm_key = (
            sid,
            topo_s.topology_digest,
            static_s.static_digest,
            aa_alphabet,
            eff_mode,
            eff_rp.mode,
            bool(eff_rp.msa_query_grad),
            bool(eff_rp.profile_grad),
            bind_meta_s.diff_declaration,
            str(seq_dtype),
        )
        entry = asm_cache.get(asm_key)
        if entry is None:
            meta_box: dict[str, Any] = {}
            captured_atom = atom_s
            captured_ident = ident_s
            captured_mode = eff_mode
            rep_params = eff_rp
            import numpy as np  # noqa: PLC0415

            captured_rp = rep_params
            # FeatureStrategy.assemble_step_features never reads binding_s.hard_aa_ids;
            # use a static dummy numpy array so _jit_asm never captures dynamic JAX arrays.
            dummy_hard = np.zeros((int(topo_s.num_residues),), dtype=np.int32)
            dummy_hard.setflags(write=False)
            captured_bmeta = SeqBindingMeta(
                state_id=bind_meta_s.state_id,
                hard_aa_ids=dummy_hard,
                diff_declaration=bind_meta_s.diff_declaration,
                version=bind_meta_s.version,
            )
            static_fs = feature_strategy

            @jax.jit
            def _jit_asm(b_num: SeqBindingNumeric) -> StepFeaturesDiff:
                b_s = unpack_seq_binding(b_num, captured_bmeta)
                fs = static_fs.assemble_step_features(
                    static_s,
                    topo_s,
                    static_masks_s,
                    captured_atom,
                    captured_ident,
                    b_s,
                    aa_alphabet,
                    captured_mode,
                    captured_rp,
                )
                meta_box["feats_decl"] = fs.diff_declaration
                return StepFeaturesDiff(
                    aatype_feat=jnp.asarray(fs.aatype_feat),
                    msa_query_seq_32=jnp.asarray(fs.msa_query_seq_32),
                    profile=jnp.asarray(fs.profile),
                )

            entry = (_jit_asm, meta_box)
            _lru_store(asm_cache, asm_key, entry, maxsize=32)
        else:
            asm_cache.move_to_end(asm_key)
        return entry

    @classmethod
    def eval_state_forward_accelerated(
        cls,
        *,
        sid: StateId,
        static_s: Any,
        topo_s: Any,
        static_masks_s: StateMasks,
        atom_s: StepAtomMap,
        ident_s: ModelIdentityFeatures,
        binding_s: Any,
        aa_alphabet: tuple[str, ...],
        atomic_feature_mode: Any,
        rep_params: Any,
        recycles: int,
        model_key_s: Any,
        recycle_grad_mode: Any,
        feature_strategy: FeatureStrategyProtocol,
        adapter: AF3AdapterProtocol,
        active_policy: PrecisionPolicy,
        return_aux_embeddings: bool,
        phase: str = "engine.eval.forward",
    ) -> StateForwardOutput:
        """Unified accelerated per-state feature assembly & AF3 forward.

        Reuses the exact same ``_jit_asm`` + device-cached packing + ``_forward_prepacked_diff``
        execution body as ``BackwardEngine._run_joint_accelerated`` / ``_run_two_pass_accelerated`` so
        scoring and optimization feed bit-identical ``StepFeaturesDiff`` tensors into AF3.
        """
        helper = cls()
        _, asm_cache, ed_cache = _get_adapter_caches(adapter)
        b_num, b_meta = pack_seq_binding(binding_s)
        seq_dtype = jnp.asarray(binding_s.token_seq).dtype
        jit_asm, asm_meta_box = helper._get_or_compile_assemble_diff(
            asm_cache=asm_cache,
            sid=sid,
            static_s=static_s,
            topo_s=topo_s,
            static_masks_s=static_masks_s,
            atom_s=atom_s,
            ident_s=ident_s,
            bind_meta_s=b_meta,
            aa_alphabet=aa_alphabet,
            atomic_feature_mode=atomic_feature_mode,
            rep_params=rep_params,
            feature_strategy=feature_strategy,
            seq_dtype=seq_dtype,
        )
        diff_s = jit_asm(b_num)
        feats_decl = asm_meta_box["feats_decl"]

        ed_mask_np = helper._get_editable_token_mask_np(ed_cache, static_s, topo_s, static_masks_s)
        aux_p = adapter._pack_aux_cached_from_static(  # type: ignore[attr-defined]
            static_s=static_s,
            topo_s=topo_s,
            editable_token_mask_np=ed_mask_np,
        )
        atom_p = adapter._pack_atom_cached(atom_s)  # type: ignore[attr-defined]
        ident_p = adapter._pack_identity_cached(ident_s)  # type: ignore[attr-defined]

        out_diff, out_nondiff, fwd_meta = adapter._forward_prepacked_diff(  # type: ignore[attr-defined]
            diff=diff_s,
            aux=aux_p,
            atoms=atom_p,
            identity=ident_p,
            static_s=static_s,
            topo_s=topo_s,
            atom_map_s=atom_s,
            identity_s=ident_s,
            msa_query_grad=bool(rep_params.msa_query_grad),
            feats_diff_declaration=feats_decl,
            recycles=int(recycles),
            rng_key=model_key_s,
            recycle_grad_mode=recycle_grad_mode,
            return_aux_embeddings=return_aux_embeddings,
        )
        if fwd_meta.precision_policy_digest != active_policy.policy_digest:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field="precision_policy",
                    impact="Forward output precision policy digest disagrees with active PrecisionPolicy.",
                    message=(
                        f"Forward precision_policy_digest={fwd_meta.precision_policy_digest!r} != "
                        f"active {active_policy.policy_digest!r}."
                    ),
                )
            )
        return unpack_forward_output(out_diff, out_nondiff, fwd_meta)

    def eval_forward(
        self,
        design_vars: Mapping[VarId, jax.Array],
        *,
        prepared: PreparedProblem,
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        atom_maps: Mapping[StateId, StepAtomMap],
        identities: Mapping[StateId, ModelIdentityFeatures],
        model_keys: Mapping[StateId, Any],
        representation: RepresentationProtocol,
        binder: MultistateBinderProtocol,
        feature_strategy: FeatureStrategyProtocol,
        adapter: AF3AdapterProtocol,
        precision_policy: PrecisionPolicy | None = None,
        return_aux_embeddings: bool = False,
        rep_key: Any | None = None,
    ) -> dict[StateId, StateForwardOutput]:
        """Forward-only evaluation sharing the exact pre-trunk execution body with ``value_and_grad``.

        For built-in ``SequenceRepresentation`` + ``MultistateBinder`` + ``FeatureStrategy`` +
        compatible adapters (both ``native`` and accelerated backends), executes the exact same
        ``_jit_rb`` + ``_jit_asm`` + device-cached packing + ``_forward_prepacked_diff`` path as
        ``value_and_grad``, eliminating pre-trunk ``StepFeaturesDiff`` drift across backends and
        between scoring and differentiation. Custom user protocol extensions under ``native``
        retain the eager reference path; accelerated backends strictly enforce built-in protocols.
        """
        active_policy = precision_policy or getattr(adapter, "precision_policy", None) or PrecisionPolicy.native_af3()
        state_ids = tuple(sorted(prepared.topology_maps.keys()))
        aa_alphabet = prepared.design_space.aa_alphabet
        dv_dict = {vid: jnp.asarray(design_vars[vid]) for vid in sorted(design_vars.keys())}
        compute_backend = getattr(adapter, "compute_backend", "native")

        use_unified_pretrunk = (
            compute_backend in ACCELERATED_COMPUTE_BACKENDS
            or self._is_builtin_pretrunk_eligible(
                representation=representation,
                binder=binder,
                feature_strategy=feature_strategy,
                adapter=adapter,
            )
        )
        if use_unified_pretrunk:
            self._validate_accelerated_protocols(
                representation=representation,
                binder=binder,
                feature_strategy=feature_strategy,
                adapter=adapter,
            )
            rb_cache, asm_cache, ed_cache = _get_adapter_caches(adapter)
            jit_rb, rb_meta_box, rb_dyn_args, _ = self._get_or_compile_rep_and_bind(
                rb_cache=rb_cache,
                prepared=prepared,
                state_ids=state_ids,
                sched_state=sched_state,
                hard_decision=hard_decision,
                dv_dict=dv_dict,
                representation=representation,
                binder=binder,
            )
            hard_ids_in, alpha_arr, temp_arr, ws_arr, wh_arr, bias_in, mask_in = rb_dyn_args
            _, bind_nums, rep_hard_ids, bind_hard_ids = jit_rb(
                dv_dict, hard_ids_in, alpha_arr, temp_arr, ws_arr, wh_arr, bias_in, mask_in
            )
            _, bind_metas = self._build_live_rb_metas(rb_meta_box, rep_hard_ids, bind_hard_ids)
            first_dtype = next(iter(dv_dict.values())).dtype if dv_dict else jnp.float32
            out_map: dict[StateId, StateForwardOutput] = {}
            for sid in state_ids:
                static_s = prepared.state_statics[sid]
                topo_s = prepared.topology_maps[sid]
                jit_asm, asm_meta_box = self._get_or_compile_assemble_diff(
                    asm_cache=asm_cache,
                    sid=sid,
                    static_s=static_s,
                    topo_s=topo_s,
                    static_masks_s=prepared.static_masks[sid],
                    atom_s=atom_maps[sid],
                    ident_s=identities[sid],
                    bind_meta_s=bind_metas[sid],
                    aa_alphabet=aa_alphabet,
                    sched_state=sched_state,
                    feature_strategy=feature_strategy,
                    seq_dtype=first_dtype,
                )
                diff_s = jit_asm(bind_nums[sid])
                feats_decl = asm_meta_box["feats_decl"]
                ed_mask_np = self._get_editable_token_mask_np(
                    ed_cache, static_s, topo_s, prepared.static_masks[sid]
                )
                aux_p = adapter._pack_aux_cached_from_static(  # type: ignore[attr-defined]
                    static_s=static_s,
                    topo_s=topo_s,
                    editable_token_mask_np=ed_mask_np,
                )
                atom_p = adapter._pack_atom_cached(atom_maps[sid])  # type: ignore[attr-defined]
                ident_p = adapter._pack_identity_cached(identities[sid])  # type: ignore[attr-defined]
                out_diff, out_nondiff, fwd_meta = adapter._forward_prepacked_diff(  # type: ignore[attr-defined]
                    diff=diff_s,
                    aux=aux_p,
                    atoms=atom_p,
                    identity=ident_p,
                    static_s=static_s,
                    topo_s=topo_s,
                    atom_map_s=atom_maps[sid],
                    identity_s=identities[sid],
                    msa_query_grad=bool(sched_state.rep_params.msa_query_grad),
                    feats_diff_declaration=feats_decl,
                    recycles=sched_state.recycle_count,
                    rng_key=model_keys[sid],
                    recycle_grad_mode=sched_state.recycle_grad_mode,
                    return_aux_embeddings=return_aux_embeddings,
                )
                if fwd_meta.precision_policy_digest != active_policy.policy_digest:
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase="backward.eval_forward",
                            field="precision_policy",
                            impact="Forward output precision policy digest disagrees with active PrecisionPolicy.",
                            message=(
                                f"Forward precision_policy_digest={fwd_meta.precision_policy_digest!r} != "
                                f"active {active_policy.policy_digest!r}."
                            ),
                        )
                    )
                out_map[sid] = unpack_forward_output(out_diff, out_nondiff, fwd_meta)
            return out_map

        # Native eager path for custom extensions (aligned with value_and_grad rep_key & step_masks)
        step_masks = {
            sid: make_step_masks(prepared.static_masks[sid], atom_maps[sid])
            for sid in state_ids
        }
        seq_rep = representation.apply(dv_dict, sched_state, hard_decision, rep_key=rep_key)
        out_map = {}
        for sid in state_ids:
            static_s = prepared.state_statics[sid]
            topo_s = prepared.topology_maps[sid]
            binding_s = binder.bind_state_seq(seq_rep, static_s, topo_s, step_masks[sid])
            _, fwd_s = self._eval_state_forward(
                static_s=static_s,
                topo_s=topo_s,
                masks_s=step_masks[sid],
                atom_s=atom_maps[sid],
                ident_s=identities[sid],
                binding_s=binding_s,
                aa_alphabet=aa_alphabet,
                sched_state=sched_state,
                model_key_s=model_keys[sid],
                feature_strategy=feature_strategy,
                adapter=adapter,
                active_policy=active_policy,
                return_aux_embeddings=return_aux_embeddings,
            )
            out_map[sid] = fwd_s
        return out_map

    def _run_joint_accelerated(
        self,
        *,
        dv_dict: dict[VarId, jax.Array],
        state_ids: tuple[StateId, ...],
        aa_alphabet: tuple[str, ...],
        prepared: PreparedProblem,
        step_masks: Mapping[StateId, StateMasks],
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        atom_maps: Mapping[StateId, StepAtomMap],
        identities: Mapping[StateId, ModelIdentityFeatures],
        model_keys: Mapping[StateId, Any],
        rep_key: Any | None,
        representation: RepresentationProtocol,
        binder: MultistateBinderProtocol,
        feature_strategy: FeatureStrategyProtocol,
        adapter: AF3AdapterProtocol,
        loss_fn: LossProtocol,
        active_policy: PrecisionPolicy,
        return_aux_embeddings: bool,
    ) -> tuple[LossOutput, dict[VarId, jax.Array], dict[StateId, StateForwardOutput], list[DiffDeclaration]]:
        self._validate_accelerated_protocols(
            representation=representation,
            binder=binder,
            feature_strategy=feature_strategy,
            adapter=adapter,
        )
        rb_cache, asm_cache, ed_cache = _get_adapter_caches(adapter)
        jit_rb, rb_meta_box, rb_dyn_args, rep_decl = self._get_or_compile_rep_and_bind(
            rb_cache=rb_cache,
            prepared=prepared,
            state_ids=state_ids,
            sched_state=sched_state,
            hard_decision=hard_decision,
            dv_dict=dv_dict,
            representation=representation,
            binder=binder,
        )
        hard_ids_in, alpha_arr, temp_arr, ws_arr, wh_arr, bias_in, mask_in = rb_dyn_args

        # Pre-pack cached static, atom, and identity arrays outside the autodiff trace to avoid per-step host-to-device copies.
        aux_packed: dict[StateId, Any] = {}
        atom_packed: dict[StateId, AtomFeaturesNumeric] = {}
        ident_packed: dict[StateId, IdentityNumeric] = {}
        for sid in state_ids:
            static_s = prepared.state_statics[sid]
            topo_s = prepared.topology_maps[sid]
            ed_mask_np = self._get_editable_token_mask_np(
                ed_cache, static_s, topo_s, prepared.static_masks[sid]
            )
            aux_packed[sid] = adapter._pack_aux_cached_from_static(  # type: ignore[attr-defined]
                static_s=static_s,
                topo_s=topo_s,
                editable_token_mask_np=ed_mask_np,
            )
            atom_packed[sid] = adapter._pack_atom_cached(atom_maps[sid])  # type: ignore[attr-defined]
            ident_packed[sid] = adapter._pack_identity_cached(identities[sid])  # type: ignore[attr-defined]

        first_dtype = next(iter(dv_dict.values())).dtype if dv_dict else jnp.float32
        loss_meta = validate_loss_protocol(loss_fn)
        host_meta_box: dict[str, Any] = {}

        def _obj_fn(dv: dict[VarId, jax.Array]):
            rep_num, bind_nums, rep_hard_ids, bind_hard_ids = jit_rb(
                dv, hard_ids_in, alpha_arr, temp_arr, ws_arr, wh_arr, bias_in, mask_in
            )
            rep_meta, bind_metas = self._build_live_rb_metas(
                rb_meta_box, rep_hard_ids, bind_hard_ids
            )
            seq_rep = unpack_seq_rep(rep_num, rep_meta)
            decls: list[DiffDeclaration] = [rep_decl]

            views: dict[StateId, StateLossView] = {}
            y_metas: dict[StateId, ForwardOutputMeta] = {}
            fwd_numeric_pack: dict[StateId, tuple[ForwardOutputNumeric, ForwardOutputNonDiff]] = {}

            for sid in state_ids:
                static_s = prepared.state_statics[sid]
                topo_s = prepared.topology_maps[sid]
                decls.append(bind_metas[sid].diff_declaration)
                jit_asm, asm_meta_box = self._get_or_compile_assemble_diff(
                    asm_cache=asm_cache,
                    sid=sid,
                    static_s=static_s,
                    topo_s=topo_s,
                    static_masks_s=prepared.static_masks[sid],
                    atom_s=atom_maps[sid],
                    ident_s=identities[sid],
                    bind_meta_s=bind_metas[sid],
                    aa_alphabet=aa_alphabet,
                    sched_state=sched_state,
                    feature_strategy=feature_strategy,
                    seq_dtype=first_dtype,
                )
                diff_s = jit_asm(bind_nums[sid])
                feats_decl = asm_meta_box["feats_decl"]
                decls.append(feats_decl)

                out_diff, out_nondiff, fwd_meta = adapter._forward_prepacked_diff(  # type: ignore[attr-defined]
                    diff=diff_s,
                    aux=aux_packed[sid],
                    atoms=atom_packed[sid],
                    identity=ident_packed[sid],
                    static_s=static_s,
                    topo_s=topo_s,
                    atom_map_s=atom_maps[sid],
                    identity_s=identities[sid],
                    msa_query_grad=bool(sched_state.rep_params.msa_query_grad),
                    feats_diff_declaration=feats_decl,
                    recycles=sched_state.recycle_count,
                    rng_key=model_keys[sid],
                    recycle_grad_mode=sched_state.recycle_grad_mode,
                    return_aux_embeddings=return_aux_embeddings,
                )
                if fwd_meta.precision_policy_digest != active_policy.policy_digest:
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase="backward.forward",
                            field="precision_policy",
                            impact="Forward output precision policy digest disagrees with active PrecisionPolicy.",
                            message=(
                                f"Forward precision_policy_digest={fwd_meta.precision_policy_digest!r} != "
                                f"active {active_policy.policy_digest!r}."
                            ),
                        )
                    )
                decls.append(fwd_meta.diff_declaration)
                y_metas[sid] = fwd_meta
                fwd_numeric_pack[sid] = (out_diff, out_nondiff)
                fwd_s = unpack_forward_output(out_diff, out_nondiff, fwd_meta)
                binding_s = unpack_seq_binding(bind_nums[sid], bind_metas[sid])
                # Live native StateLossView construction: preserves 100% of dynamic
                # StepAtomMap / ModelIdentityFeatures / StateMasks / ForwardOutput metadata
                # for arbitrary user LossProtocol implementations.
                views[sid] = StateLossView(
                    state_id=sid,
                    forward_out=fwd_s,
                    distogram=fwd_s.distogram,
                    topology_map=topo_s,
                    atom_map=atom_maps[sid],
                    identity_features=identities[sid],
                    masks=step_masks[sid],
                    seq_binding=binding_s,
                    static_context=static_s,
                    reference_structures=static_s.reference_structures,
                )

            loss_input = LossInput(
                states=views,
                design_vars=dv,
                seq_rep=seq_rep,
                sched_params=sched_state.loss_params,
                loss_cfg=loss_meta.params,
            )
            lo = compute_loss(
                loss_fn,
                loss_input,
                expected_dtype=active_policy.loss_dtype,
                check_finite=False,
            )
            decls.append(lo.metadata.diff_declaration)
            host_meta_box["loss_metadata"] = lo.metadata
            host_meta_box["loss_version"] = lo.version
            host_meta_box["fwd_metas"] = y_metas
            host_meta_box["decls"] = decls
            terms_dict = {k: jnp.asarray(v) for k, v in lo.terms.items()}
            return lo.total_loss, (terms_dict, fwd_numeric_pack)

        cuda_rt = _get_cuda_traced_runtime(adapter)
        if cuda_rt is not None:
            with cuda_rt.track_traced_ctx_scope() as joint_cids:
                out_to_sync: Any = None
                try:
                    (total_loss, (terms_primal, fwd_numeric_primal)), grads = jax.value_and_grad(
                        _obj_fn, argnums=0, has_aux=True
                    )(dv_dict)
                    out_to_sync = (total_loss, terms_primal, fwd_numeric_primal, grads)
                finally:
                    _sync_traced_ctx_arrays(out_to_sync)
                    if joint_cids:
                        cuda_rt.release_traced_ctx_ids(joint_cids)
        else:
            (total_loss, (terms_primal, fwd_numeric_primal)), grads = jax.value_and_grad(
                _obj_fn, argnums=0, has_aux=True
            )(dv_dict)

        loss_out = LossOutput(
            total_loss=total_loss,
            terms=terms_primal,
            metadata=host_meta_box["loss_metadata"],
            version=host_meta_box["loss_version"],
        )
        fwd_metas: dict[StateId, ForwardOutputMeta] = host_meta_box["fwd_metas"]
        fwd_outs: dict[StateId, StateForwardOutput] = {
            sid: unpack_forward_output(
                fwd_numeric_primal[sid][0],
                fwd_numeric_primal[sid][1],
                fwd_metas[sid],
            )
            for sid in state_ids
        }
        return loss_out, grads, fwd_outs, host_meta_box["decls"]

    def _run_two_pass_accelerated(
        self,
        *,
        dv_dict: dict[VarId, jax.Array],
        state_ids: tuple[StateId, ...],
        aa_alphabet: tuple[str, ...],
        prepared: PreparedProblem,
        step_masks: Mapping[StateId, StateMasks],
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        atom_maps: Mapping[StateId, StepAtomMap],
        identities: Mapping[StateId, ModelIdentityFeatures],
        model_keys: Mapping[StateId, Any],
        rep_key: Any | None,
        representation: RepresentationProtocol,
        binder: MultistateBinderProtocol,
        feature_strategy: FeatureStrategyProtocol,
        adapter: AF3AdapterProtocol,
        loss_fn: LossProtocol,
        active_policy: PrecisionPolicy,
        return_aux_embeddings: bool,
    ) -> tuple[LossOutput, dict[VarId, jax.Array], dict[StateId, StateForwardOutput], list[DiffDeclaration]]:
        self._validate_accelerated_protocols(
            representation=representation,
            binder=binder,
            feature_strategy=feature_strategy,
            adapter=adapter,
        )
        rb_cache, asm_cache, ed_cache = _get_adapter_caches(adapter)
        jit_rb, rb_meta_box, rb_dyn_args, rep_decl = self._get_or_compile_rep_and_bind(
            rb_cache=rb_cache,
            prepared=prepared,
            state_ids=state_ids,
            sched_state=sched_state,
            hard_decision=hard_decision,
            dv_dict=dv_dict,
            representation=representation,
            binder=binder,
        )
        hard_ids_in, alpha_arr, temp_arr, ws_arr, wh_arr, bias_in, mask_in = rb_dyn_args

        # Pass 1a: JIT-compiled Representation + per-state Binding VJP (hard_aa_ids as non-diff aux)
        def _rep_and_bind(dv: dict[VarId, jax.Array]):
            rep_num, bind_nums, rep_hard_ids, bind_hard_ids = jit_rb(
                dv, hard_ids_in, alpha_arr, temp_arr, ws_arr, wh_arr, bias_in, mask_in
            )
            return (rep_num, bind_nums), (rep_hard_ids, bind_hard_ids)

        (rep_num_prim, bind_nums_prim), vjp_rep_bind, (rep_hard_ids_prim, bind_hard_ids_prim) = (
            jax.vjp(_rep_and_bind, dv_dict, has_aux=True)
        )
        rep_meta, bind_metas = self._build_live_rb_metas(
            rb_meta_box, rep_hard_ids_prim, bind_hard_ids_prim
        )
        first_dtype = next(iter(dv_dict.values())).dtype if dv_dict else jnp.float32

        aux_packed: dict[StateId, Any] = {}
        atom_packed: dict[StateId, AtomFeaturesNumeric] = {}
        ident_packed: dict[StateId, IdentityNumeric] = {}
        asm_entries: dict[StateId, Any] = {}
        for sid in state_ids:
            static_s = prepared.state_statics[sid]
            topo_s = prepared.topology_maps[sid]
            ed_mask_np = self._get_editable_token_mask_np(
                ed_cache, static_s, topo_s, prepared.static_masks[sid]
            )
            aux_packed[sid] = adapter._pack_aux_cached_from_static(  # type: ignore[attr-defined]
                static_s=static_s,
                topo_s=topo_s,
                editable_token_mask_np=ed_mask_np,
            )
            atom_packed[sid] = adapter._pack_atom_cached(atom_maps[sid])  # type: ignore[attr-defined]
            ident_packed[sid] = adapter._pack_identity_cached(identities[sid])  # type: ignore[attr-defined]
            asm_entries[sid] = self._get_or_compile_assemble_diff(
                asm_cache=asm_cache,
                sid=sid,
                static_s=static_s,
                topo_s=topo_s,
                static_masks_s=prepared.static_masks[sid],
                atom_s=atom_maps[sid],
                ident_s=identities[sid],
                bind_meta_s=bind_metas[sid],
                aa_alphabet=aa_alphabet,
                sched_state=sched_state,
                feature_strategy=feature_strategy,
                seq_dtype=first_dtype,
            )

        is_accelerated_backend = (
            getattr(adapter, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS
        )
        is_builtin_af3 = _is_verified_builtin_af3_adapter(adapter)
        retain_last_vjp = is_accelerated_backend
        can_prune_zero_ct = is_accelerated_backend and is_builtin_af3
        can_reuse_detached_prefix = (
            is_accelerated_backend
            and is_builtin_af3
            and bool(getattr(adapter, "use_canonical_vjp_forward", True))
            and sched_state.recycle_count > 0
            and sched_state.recycle_grad_mode == "last_only"
        )

        def _make_state_forward_fn(
            sid: StateId,
            *,
            meta_box: dict[str, Any] | None = None,
            detached_prefix_in: tuple[jax.Array, jax.Array, jax.Array] | None = None,
            detached_prefix_out: dict[str, Any] | None = None,
        ):
            static_s = prepared.state_statics[sid]
            topo_s = prepared.topology_maps[sid]
            jit_asm, asm_meta_box = asm_entries[sid]

            def _state_forward_fn(b_num: SeqBindingNumeric):
                diff_s = jit_asm(b_num)
                feats_decl = asm_meta_box["feats_decl"]
                extra_kwargs: dict[str, Any] = {}
                if detached_prefix_in is not None:
                    extra_kwargs["detached_prefix_in"] = detached_prefix_in
                if detached_prefix_out is not None:
                    extra_kwargs["detached_prefix_out"] = detached_prefix_out
                out_diff, out_nondiff, fwd_meta = adapter._forward_prepacked_diff(  # type: ignore[attr-defined]
                    diff=diff_s,
                    aux=aux_packed[sid],
                    atoms=atom_packed[sid],
                    identity=ident_packed[sid],
                    static_s=static_s,
                    topo_s=topo_s,
                    atom_map_s=atom_maps[sid],
                    identity_s=identities[sid],
                    msa_query_grad=bool(sched_state.rep_params.msa_query_grad),
                    feats_diff_declaration=feats_decl,
                    recycles=sched_state.recycle_count,
                    rng_key=model_keys[sid],
                    recycle_grad_mode=sched_state.recycle_grad_mode,
                    return_aux_embeddings=return_aux_embeddings,
                    **extra_kwargs,
                )
                if fwd_meta.precision_policy_digest != active_policy.policy_digest:
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase="backward.forward",
                            field="precision_policy",
                            impact="Forward output precision policy digest disagrees with active PrecisionPolicy.",
                            message=(
                                f"Forward precision_policy_digest={fwd_meta.precision_policy_digest!r} != "
                                f"active {active_policy.policy_digest!r}."
                            ),
                        )
                    )
                if meta_box is not None:
                    meta_box["feats_decl"] = feats_decl
                    meta_box["fwd_decl"] = fwd_meta.diff_declaration
                    meta_box["y_meta"] = fwd_meta
                return out_diff, out_nondiff

            return _state_forward_fn

        # Pass 1b: Per-state forward primal (one state active in memory at a time).
        # Under accelerated backends, retain ONLY the last state's VJP closure for immediate
        # first consumption in Pass 2b, and optionally retain lightweight detached prefix
        # boundaries for non-last states under last_only recycles > 0.
        y_diffs_prim: dict[StateId, ForwardOutputNumeric] = {}
        y_nondiffs: dict[StateId, ForwardOutputNonDiff] = {}
        y_metas: dict[StateId, ForwardOutputMeta] = {}
        forward_outs: dict[StateId, StateForwardOutput] = {}
        decls: list[DiffDeclaration] = [rep_decl]

        cuda_rt = _get_cuda_traced_runtime(adapter)
        retained_sid: StateId | None = state_ids[-1] if retain_last_vjp else None
        retained_vjp: Any = None
        retained_cids: set[int] = set()
        detached_prefixes: dict[StateId, tuple[jax.Array, jax.Array, jax.Array]] = {}

        try:
            for sid in state_ids:
                state_meta_box: dict[str, Any] = {}
                prefix_box: dict[str, Any] | None = (
                    {} if (can_reuse_detached_prefix and sid != retained_sid) else None
                )
                state_fwd_fn = _make_state_forward_fn(
                    sid, meta_box=state_meta_box, detached_prefix_out=prefix_box
                )
                if sid == retained_sid:
                    if cuda_rt is not None:
                        with cuda_rt.track_traced_ctx_scope() as sc_ret:
                            out_to_sync: Any = None
                            try:
                                y_diff_s, retained_vjp, y_nondiff_s = jax.vjp(
                                    state_fwd_fn, bind_nums_prim[sid], has_aux=True
                                )
                                out_to_sync = (y_diff_s, y_nondiff_s)
                            finally:
                                _sync_traced_ctx_arrays(out_to_sync)
                                retained_cids.update(sc_ret)
                    else:
                        y_diff_s, retained_vjp, y_nondiff_s = jax.vjp(
                            state_fwd_fn, bind_nums_prim[sid], has_aux=True
                        )
                        jax.block_until_ready((y_diff_s, y_nondiff_s))
                    del state_fwd_fn
                elif can_prune_zero_ct and bool(getattr(adapter, "use_canonical_vjp_forward", True)):
                    # Built-in AF3 canonical VJP stages already execute the exact _shared_vjp_fwd
                    # XLA executable on primal calls, avoiding wasted last-recycle VJP residual
                    # allocation across head_fn and guaranteeing concrete prefix boundary arrays.
                    y_diff_s, y_nondiff_s = state_fwd_fn(bind_nums_prim[sid])
                    del state_fwd_fn
                    jax.block_until_ready((y_diff_s, y_nondiff_s))
                else:
                    if cuda_rt is not None:
                        with cuda_rt.track_traced_ctx_scope() as sc_tmp:
                            out_to_sync = None
                            try:
                                y_diff_s, vjp_state_tmp, y_nondiff_s = jax.vjp(
                                    state_fwd_fn, bind_nums_prim[sid], has_aux=True
                                )
                                del vjp_state_tmp
                                out_to_sync = (y_diff_s, y_nondiff_s)
                            finally:
                                _sync_traced_ctx_arrays(out_to_sync)
                                if sc_tmp:
                                    cuda_rt.release_traced_ctx_ids(sc_tmp)
                    else:
                        y_diff_s, vjp_state_tmp, y_nondiff_s = jax.vjp(
                            state_fwd_fn, bind_nums_prim[sid], has_aux=True
                        )
                        del vjp_state_tmp
                        jax.block_until_ready((y_diff_s, y_nondiff_s))
                    del state_fwd_fn
                if prefix_box is not None:
                    if "prefix" in prefix_box:
                        detached_prefixes[sid] = prefix_box.pop("prefix")
                    prefix_box = None
                y_diffs_prim[sid] = y_diff_s
                y_nondiffs[sid] = y_nondiff_s
                y_metas[sid] = state_meta_box["y_meta"]
                forward_outs[sid] = unpack_forward_output(y_diff_s, y_nondiff_s, y_metas[sid])
                decls.append(bind_metas[sid].diff_declaration)
                decls.append(state_meta_box["feats_decl"])
                decls.append(state_meta_box["fwd_decl"])

            # Pass 2a: Exact live native compute_loss VJP (preserves 100% of dynamic step metadata)
            loss_meta = validate_loss_protocol(loss_fn)
            loss_meta_box: dict[str, Any] = {}

            def _loss_stage(dv_in, rep_num_in, bind_nums_in, y_diffs_in):
                seq_rep = unpack_seq_rep(rep_num_in, rep_meta)
                views: dict[StateId, StateLossView] = {}
                for sid in state_ids:
                    b_s = unpack_seq_binding(bind_nums_in[sid], bind_metas[sid])
                    fwd_s = unpack_forward_output(y_diffs_in[sid], y_nondiffs[sid], y_metas[sid])
                    views[sid] = StateLossView(
                        state_id=sid,
                        forward_out=fwd_s,
                        distogram=fwd_s.distogram,
                        topology_map=prepared.topology_maps[sid],
                        atom_map=atom_maps[sid],
                        identity_features=identities[sid],
                        masks=step_masks[sid],
                        seq_binding=b_s,
                        static_context=prepared.state_statics[sid],
                        reference_structures=prepared.state_statics[sid].reference_structures,
                    )
                loss_input = LossInput(
                    states=views,
                    design_vars=dv_in,
                    seq_rep=seq_rep,
                    sched_params=sched_state.loss_params,
                    loss_cfg=loss_meta.params,
                )
                lo = compute_loss(
                    loss_fn,
                    loss_input,
                    expected_dtype=active_policy.loss_dtype,
                    check_finite=False,
                )
                loss_meta_box["metadata"] = lo.metadata
                loss_meta_box["version"] = lo.version
                terms_dict = {k: jnp.asarray(v) for k, v in lo.terms.items()}
                return lo.total_loss, terms_dict

            total_loss, vjp_loss, terms_primal = jax.vjp(
                _loss_stage, dv_dict, rep_num_prim, bind_nums_prim, y_diffs_prim, has_aux=True
            )
            loss_out = LossOutput(
                total_loss=total_loss,
                terms=terms_primal,
                metadata=loss_meta_box["metadata"],
                version=loss_meta_box["version"],
            )
            decls.append(loss_out.metadata.diff_declaration)
            ct_vars_dir, ct_rep_dir, ct_binds_dir, ct_ys = vjp_loss(
                jnp.ones((), dtype=jnp.asarray(total_loss).dtype)
            )
            del vjp_loss

            # Pass 2b: Per-state forward VJP (one state active in memory at a time).
            # Consume & release retained_sid FIRST before recomputing any earlier state so
            # two states' VJP residuals never coexist in device memory.
            pass2b_order: tuple[StateId, ...] = (
                (retained_sid,) + tuple(s for s in state_ids if s != retained_sid)
                if retained_sid is not None
                else state_ids
            )
            ct_binds_total: dict[StateId, SeqBindingNumeric] = {}
            for sid in pass2b_order:
                skip_model_vjp = (
                    can_prune_zero_ct
                    and bool(y_nondiffs[sid].finite_ok)
                    and bool(_all_output_cotangents_strict_zero(ct_ys[sid]))
                )
                if skip_model_vjp:
                    if sid == retained_sid:
                        retained_vjp = None
                        if cuda_rt is not None and retained_cids:
                            cuda_rt.release_traced_ctx_ids(retained_cids)
                            retained_cids.clear()
                    else:
                        detached_prefixes.pop(sid, None)
                    ct_binds_total[sid] = ct_binds_dir[sid]
                    jax.block_until_ready(ct_binds_total[sid])
                    continue

                if sid == retained_sid:
                    assert retained_vjp is not None
                    vjp_retained_cur = retained_vjp
                    retained_vjp = None
                    out_to_sync_ret: Any = None
                    try:
                        (ct_bind_from_model,) = vjp_retained_cur(ct_ys[sid])
                        out_to_sync_ret = ct_bind_from_model
                    finally:
                        del vjp_retained_cur
                        if cuda_rt is not None and retained_cids:
                            _sync_traced_ctx_arrays(out_to_sync_ret)
                            cuda_rt.release_traced_ctx_ids(retained_cids)
                            retained_cids.clear()
                else:
                    pref_in = detached_prefixes.pop(sid, None)
                    state_fwd_fn = _make_state_forward_fn(sid, detached_prefix_in=pref_in)
                    if cuda_rt is not None:
                        with cuda_rt.track_traced_ctx_scope() as sc_recomp:
                            out_to_sync_rec: Any = None
                            try:
                                _y_recomp, vjp_state, _nondiff = jax.vjp(
                                    state_fwd_fn, bind_nums_prim[sid], has_aux=True
                                )
                                del _y_recomp, _nondiff, state_fwd_fn, pref_in
                                (ct_bind_from_model,) = vjp_state(ct_ys[sid])
                                del vjp_state
                                out_to_sync_rec = ct_bind_from_model
                            finally:
                                _sync_traced_ctx_arrays(out_to_sync_rec)
                                if sc_recomp:
                                    cuda_rt.release_traced_ctx_ids(sc_recomp)
                    else:
                        _y_recomp, vjp_state, _nondiff = jax.vjp(
                            state_fwd_fn, bind_nums_prim[sid], has_aux=True
                        )
                        del _y_recomp, _nondiff, state_fwd_fn, pref_in
                        (ct_bind_from_model,) = vjp_state(ct_ys[sid])
                        del vjp_state
                ct_binds_total[sid] = add_pytrees(ct_binds_dir[sid], ct_bind_from_model)
                del ct_bind_from_model
                jax.block_until_ready(ct_binds_total[sid])
        finally:
            retained_vjp = None
            if cuda_rt is not None and retained_cids:
                _sync_traced_ctx_arrays()
                cuda_rt.release_traced_ctx_ids(retained_cids)
                retained_cids.clear()
            detached_prefixes.clear()

        # Pass 2c: Unified pullback through Representation + Binding + direct vars grad
        # Restore canonical sorted state_ids dict key order to match bind_nums_prim PyTree.
        ct_binds_ordered = {sid: ct_binds_total[sid] for sid in state_ids}
        (grads_via_rep_bind,) = vjp_rep_bind((ct_rep_dir, ct_binds_ordered))
        del vjp_rep_bind
        total_grads = {
            vid: jnp.add(grads_via_rep_bind[vid], ct_vars_dir[vid])
            for vid in sorted(dv_dict.keys())
        }
        return loss_out, total_grads, forward_outs, decls
