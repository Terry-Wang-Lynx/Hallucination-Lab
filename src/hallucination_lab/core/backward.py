"""Total reverse-mode VJP engine (Joint baseline & exact Two-Pass Multistate VJP).

Implements ``BackwardProtocol`` for both exact Joint VJP and memory-bounded
Two-Pass Multistate VJP over full differentiable state outputs (distogram plus
auxiliary outputs) and direct parameter/representation/binding loss terms.

Exact total derivative identity:
    dL/dtheta = dL/dtheta_direct
              + (dR/dtheta)^T [ dL/dR_direct
                              + sum_{s in S} (dB_s/dR)^T ( dL/dB_{s,direct}
                                                         + (dF_s/dB_s)^T (dL/dY_s) ) ]

where ``Y_s`` is ``ForwardOutputNumeric`` (``distogram.{logits,probs,contact_probs}``
PLUS every differentiable leaf inside ``StateForwardOutput.aux_outputs``, per r1a #3).
All values crossing JAX ``value_and_grad`` / ``vjp`` boundaries are pure-numeric
registered PyTrees from ``core.pytree`` so NO ``GradTracer`` ever escapes into
non-registered ``contracts.py`` dataclasses.
"""

from __future__ import annotations

from typing import Any, Mapping

import jax
import jax.numpy as jnp

from hallucination_lab.contracts import (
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
    ForwardOutputMeta,
    ForwardOutputNonDiff,
    ForwardOutputNumeric,
    SeqBindingMeta,
    SeqBindingNumeric,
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

        # Build step-dependent concrete read-only masks BEFORE differentiation (zero tracer->numpy).
        step_masks: dict[StateId, StateMasks] = {
            sid: make_step_masks(prepared.static_masks[sid], atom_maps[sid])
            for sid in state_ids
        }

        resolved_mode = _resolve_vjp_mode(vjp_mode, len(state_ids))
        aa_alphabet = prepared.design_space.aa_alphabet

        if resolved_mode == "joint":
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

        # Host-side finiteness & provenance validation (NEVER silent zeroing!)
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

        for sid in state_ids:
            state_meta_box: dict[str, Any] = {}
            state_fwd_fn = _make_state_forward_fn(sid, meta_box=state_meta_box)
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
        # Aux is strictly a plain dict of JAX arrays so JAX unwraps all GradTracers!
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
