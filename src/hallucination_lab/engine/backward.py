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

import sys
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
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
    DiffDeclaration,
    ErrorCode,
    FeatureStrategyProtocol,
    GradRecord,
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
from hallucination_lab.contracts.base import make_error
from hallucination_lab.engine.adapter_checks import validate_forward_precision_policy
from hallucination_lab.engine.features import (
    check_step_layout, editable_token_mask, make_step_masks, sequence_features,
)
from hallucination_lab.engine.loss import compute_loss
from hallucination_lab.engine.pytree import (
    ForwardOutputMeta,
    ForwardOutputNonDiff,
    ForwardOutputNumeric,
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
    """Ignore only the sign bit. A floating-point comparison can flush subnormals to zero."""
    checks = []
    for x in jax.tree_util.tree_leaves(ct_y):
        if x.dtype in (jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64):
            uint = {2: jnp.uint16, 4: jnp.uint32, 8: jnp.uint64}[x.dtype.itemsize]
            bits = jax.lax.bitcast_convert_type(x, uint)
            magnitude = uint(jnp.iinfo(uint).max >> 1)
            checks.append(jnp.all((bits & magnitude) == 0))
        else:
            checks.append(jnp.all(x == 0))
    return jnp.all(jnp.stack(checks)) if checks else jnp.asarray(True)


def _is_builtin_af3(adapter: Any) -> bool:
    # Custom adapters work without installing AF3. Avoid importing it here.
    module = sys.modules.get("hallucination_lab.backends.af3_adapter")
    return type(adapter) is getattr(module, "AF3Adapter", None)


def _resolve_vjp_mode(vjp_mode: MultistateVjpMode, num_states: int) -> MultistateVjpMode:
    if vjp_mode == "auto":
        return "joint" if num_states <= 1 else "two_pass"
    if vjp_mode in ("joint", "two_pass"):
        return vjp_mode
    raise make_error(
        ErrorCode.CONFIG,
        "backward",
        "vjp_mode",
        f"vjp_mode must be 'auto', 'joint', or 'two_pass', got {vjp_mode!r}.",
        impact="Unsupported multistate VJP mode.",
    )


def _validate_forward_meta_precision(
    fwd_meta: ForwardOutputMeta, active_policy: PrecisionPolicy, *, phase: str
) -> None:
    if fwd_meta.precision_policy_digest != active_policy.policy_digest:
        raise make_error(
            ErrorCode.CONTRACT,
            phase,
            "precision_policy",
            (
                f"Forward precision_policy_digest={fwd_meta.precision_policy_digest!r} != "
                f"active {active_policy.policy_digest!r}."
            ),
            impact="Forward output precision policy digest disagrees with active PrecisionPolicy.",
        )


def _check_forward_outputs_finite(
    forward_outs: Mapping[StateId, StateForwardOutput], adapter: Any,
) -> None:
    # Both built-in heads already reduce every differentiable output, including embeddings.
    builtin = _is_builtin_af3(adapter)
    for sid, fwd in forward_outs.items():
        finite = fwd.finite_ok
        if not builtin:
            numeric, _, _ = pack_forward_output(fwd)
            finite = jnp.logical_and(finite, is_pytree_finite(numeric))
        if not bool(finite):
            raise make_error(
                ErrorCode.EXECUTION, "forward", f"states.{sid}",
                f"Non-finite forward output in state {sid!r}.",
            )


def _check_grads(grads: DesignGrads, reference_vars: DesignVars) -> DesignGrads:
    if grads.keys() != reference_vars.keys():
        raise make_error(
            ErrorCode.EXECUTION, "backward", "design_grads", "Gradient keys do not match design variables."
        )
    checked = {}
    for vid, ref in reference_vars.items():
        g = jnp.asarray(grads[vid])
        if g.shape != ref.shape or g.dtype != ref.dtype:
            raise make_error(
                ErrorCode.EXECUTION, "backward", f"design_grads.{vid}",
                f"Expected shape {ref.shape} and dtype {ref.dtype}, got {g.shape} and {g.dtype}.",
            )
        if not bool(jnp.all(jnp.isfinite(g))):
            raise make_error(
                ErrorCode.EXECUTION, "backward", f"design_grads.{vid}", f"Non-finite gradient for {vid!r}."
            )
        checked[vid] = g
    return checked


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


@contextmanager
def _trace_scope(runtime, retain=None):
    """Keep host callbacks alive until their device work has completed."""
    if runtime is None:
        yield
        return

    with runtime.track_traced_ctx_scope() as ids:
        try:
            yield
        finally:
            try:
                jax.effects_barrier()
            finally:
                if retain is not None:
                    retain.update(ids)
                elif ids:
                    runtime.release_traced_ctx_ids(ids)


def _get_adapter_caches(
    adapter: Any,
) -> tuple[OrderedDict[Any, Any], OrderedDict[Any, Any], OrderedDict[Any, Any]]:
    """Bounded LRU caches stored on adapter so repeated runs stay compile-free."""
    caches = getattr(adapter, "_backward_caches", None)
    if caches is None:
        caches = (OrderedDict(), OrderedDict(), OrderedDict())
        setattr(adapter, "_backward_caches", caches)
    return caches


def can_pack(adapter, binder, feature_strategy):
    """The packed interface supports the built-in binder and feature strategy."""
    from .features import FeatureStrategy
    from .multistate import MultistateBinder

    return (
        type(binder) is MultistateBinder
        and type(feature_strategy) is FeatureStrategy
        # A subclass can override forward without opting in to the private packed path.
        and "_forward_prepacked_diff" in vars(type(adapter))
        and hasattr(adapter, "_pack_aux_cached_from_static")
        and hasattr(adapter, "_pack_atom_cached")
        and hasattr(adapter, "_pack_identity_cached")
    )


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
        from .representation import SequenceRepresentation

        # The run checks the adapter and its fixed inputs before the first step.
        active_policy = precision_policy or adapter.precision_policy
        dv_dict = validate_design_vars(
            design_vars, prepared.design_space, dtype_from_name(active_policy.param_dtype)
        )
        state_ids = tuple(sorted(prepared.topology_maps))
        resolved_mode = _resolve_vjp_mode(vjp_mode, len(state_ids))
        packed = type(representation) is SequenceRepresentation and can_pack(
            adapter, binder, feature_strategy
        )
        if getattr(adapter, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS and not packed:
            raise make_error(
                ErrorCode.CONTRACT,
                "backward",
                "compute_backend",
                "Accelerated execution requires built-in feature, binding and representation support.",
            )
        step_masks = {sid: make_step_masks(prepared.static_masks[sid], atom_maps[sid]) for sid in state_ids}
        step = _Step(
            engine=self,
            packed=packed,
            aa_alphabet=prepared.design_space.aa_alphabet,
            state_ids=state_ids,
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

        run = step.joint if resolved_mode == "joint" else step.two_pass
        loss_out, raw_grads, forward_outs, diff_decls = run(dv_dict)
        _check_forward_outputs_finite(forward_outs, adapter)
        # The loop reads and checks each scalar once before applying the update.
        checked_grads = _check_grads(raw_grads, dv_dict)

        agg_decl = aggregate_diff_declarations(diff_decls)
        grad_record = GradRecord(
            diff_status=agg_decl.diff_kind,
            surrogate_sources=agg_decl.surrogate_sources,
            detached_branches=agg_decl.detached_branches,
            vjp_mode=resolved_mode,
        )
        return loss_out, checked_grads, grad_record, forward_outs

    def _get_editable_token_mask_np(
        self,
        ed_cache: OrderedDict[Any, Any],
        static_s: Any,
        topo_s: Any,
        static_masks_s: Any,
    ) -> Any:
        ckey = (topo_s.topology_digest, static_s.static_digest, int(static_s.token_bucket))
        hit = ed_cache.get(ckey)
        if hit is not None:
            ed_cache.move_to_end(ckey)
            return hit
        editable_token_mask_np = editable_token_mask(static_s, topo_s, static_masks_s)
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
        from hallucination_lab.engine.representation import (  # noqa: PLC0415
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
                rep_hard_ids = {vid: seq_rep.hard_aa_ids[vid] for vid in sorted(seq_rep.hard_aa_ids.keys())}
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
        return (
            jit_rb,
            meta_box,
            (hard_ids_in, alpha_arr, temp_arr, ws_arr, wh_arr, bias_in, mask_in),
            rep_decl,
        )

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
        atomic_feature_mode,
        rep_params,
        seq_dtype: Any,
    ):
        check_step_layout(static_s, atom_s, ident_s, atomic_feature_mode, topo_s, bind_meta_s.state_id)
        # Only the static layout enters this graph. Live atom and identity packs go to the adapter.
        asm_key = (
            sid,
            topo_s.topology_digest,
            static_s.static_digest,
            aa_alphabet,
            atomic_feature_mode,
            rep_params.mode,
            bool(rep_params.msa_query_grad),
            bool(rep_params.profile_grad),
            bind_meta_s.diff_declaration,
            str(seq_dtype),
        )
        entry = asm_cache.get(asm_key)
        if entry is None:
            meta_box: dict[str, Any] = {}
            binding_decl = bind_meta_s.diff_declaration

            @jax.jit
            def _jit_asm(b_num: SeqBindingNumeric) -> StepFeaturesDiff:
                diff, decl = sequence_features(
                    static_s, topo_s, static_masks_s, b_num, aa_alphabet, atomic_feature_mode, rep_params
                )
                meta_box["feats_decl"] = aggregate_diff_declarations([binding_decl, decl])
                return diff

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
        adapter: AF3AdapterProtocol,
        return_aux_embeddings: bool,
    ) -> StateForwardOutput:
        """Unified accelerated per-state feature assembly & AF3 forward.

        Reuses the exact same ``_jit_asm`` + device-cached packing + ``_forward_prepacked_diff``
        execution body as the packed backward paths so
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
        return unpack_forward_output(out_diff, out_nondiff, fwd_meta)


@dataclass(kw_only=True)
class _Step:
    """Inputs shared by the joint and two-pass traces at a single logical step."""

    engine: BackwardEngine
    packed: bool
    state_ids: tuple[StateId, ...]
    aa_alphabet: tuple[str, ...]
    prepared: PreparedProblem
    step_masks: Mapping[StateId, StateMasks]
    sched_state: ScheduleState
    hard_decision: HardDecision
    atom_maps: Mapping[StateId, StepAtomMap]
    identities: Mapping[StateId, ModelIdentityFeatures]
    model_keys: Mapping[StateId, Any]
    rep_key: Any | None
    representation: RepresentationProtocol
    binder: MultistateBinderProtocol
    feature_strategy: FeatureStrategyProtocol
    adapter: AF3AdapterProtocol
    loss_fn: LossProtocol
    active_policy: PrecisionPolicy
    return_aux_embeddings: bool

    def _bind(self, rep, sid):
        return self.binder.bind_state_seq(
            rep, self.prepared.state_statics[sid], self.prepared.topology_maps[sid], self.step_masks[sid]
        )

    def _native_forward(self, sid, binding):
        atom = self.atom_maps[sid]
        identity = self.identities[sid]
        sched = self.sched_state
        features = self.feature_strategy.assemble_step_features(
            self.prepared.state_statics[sid],
            self.prepared.topology_maps[sid],
            self.step_masks[sid],
            atom,
            identity,
            binding,
            self.aa_alphabet,
            sched.atomic_feature_mode,
            sched.rep_params,
        )
        output = self.adapter.forward(
            features,
            atom,
            identity,
            sched.recycle_count,
            self.model_keys[sid],
            recycle_grad_mode=sched.recycle_grad_mode,
            return_aux_embeddings=self.return_aux_embeddings,
        )
        validate_forward_precision_policy(output, self.active_policy, phase="backward.forward")
        return output, features.diff_declaration

    def _compiled_bind(self, variables):
        rb_cache, _, _ = _get_adapter_caches(self.adapter)
        return self.engine._get_or_compile_rep_and_bind(
            rb_cache=rb_cache,
            prepared=self.prepared,
            state_ids=self.state_ids,
            sched_state=self.sched_state,
            hard_decision=self.hard_decision,
            dv_dict=variables,
            representation=self.representation,
            binder=self.binder,
        )

    def _pack(self, sid):
        """Place the static arrays on device before entering the model trace."""
        _, _, ed_cache = _get_adapter_caches(self.adapter)
        static = self.prepared.state_statics[sid]
        topology = self.prepared.topology_maps[sid]
        mask = self.engine._get_editable_token_mask_np(
            ed_cache, static, topology, self.prepared.static_masks[sid]
        )
        return (
            self.adapter._pack_aux_cached_from_static(
                static_s=static, topo_s=topology, editable_token_mask_np=mask
            ),
            self.adapter._pack_atom_cached(self.atom_maps[sid]),
            self.adapter._pack_identity_cached(self.identities[sid]),
        )

    def _assembly(self, sid, meta, dtype):
        _, cache, _ = _get_adapter_caches(self.adapter)
        return self.engine._get_or_compile_assemble_diff(
            asm_cache=cache,
            sid=sid,
            static_s=self.prepared.state_statics[sid],
            topo_s=self.prepared.topology_maps[sid],
            static_masks_s=self.prepared.static_masks[sid],
            atom_s=self.atom_maps[sid],
            ident_s=self.identities[sid],
            bind_meta_s=meta,
            aa_alphabet=self.aa_alphabet,
            atomic_feature_mode=self.sched_state.atomic_feature_mode,
            rep_params=self.sched_state.rep_params,
            seq_dtype=dtype,
        )

    def _packed_forward(self, sid, binding, packed, assembly, **options):
        aux, atoms, identity = packed
        assemble, metadata = assembly
        diff = assemble(binding)
        declaration = metadata["feats_decl"]
        sched = self.sched_state
        y, aux_out, meta = self.adapter._forward_prepacked_diff(
            diff=diff,
            aux=aux,
            atoms=atoms,
            identity=identity,
            static_s=self.prepared.state_statics[sid],
            topo_s=self.prepared.topology_maps[sid],
            atom_map_s=self.atom_maps[sid],
            identity_s=self.identities[sid],
            msa_query_grad=bool(sched.rep_params.msa_query_grad),
            feats_diff_declaration=declaration,
            recycles=sched.recycle_count,
            rng_key=self.model_keys[sid],
            recycle_grad_mode=sched.recycle_grad_mode,
            return_aux_embeddings=self.return_aux_embeddings,
            **options,
        )
        _validate_forward_meta_precision(meta, self.active_policy, phase="backward.forward")
        return y, aux_out, meta, declaration

    def _view(self, sid, binding, output):
        static = self.prepared.state_statics[sid]
        return StateLossView(
            state_id=sid,
            forward_out=output,
            distogram=output.distogram,
            topology_map=self.prepared.topology_maps[sid],
            atom_map=self.atom_maps[sid],
            identity_features=self.identities[sid],
            masks=self.step_masks[sid],
            seq_binding=binding,
            static_context=static,
            reference_structures=static.reference_structures,
        )

    def _loss(self, dv, rep, views):
        inputs = LossInput(
            states=views,
            design_vars=dv,
            seq_rep=rep,
            sched_params=self.sched_state.loss_params,
            step_index=self.sched_state.step_index,
            loss_cfg=self.loss_fn.metadata.params,
        )
        return compute_loss(self.loss_fn, inputs, expected_dtype=self.active_policy.loss_dtype)

    def joint(self, dv_dict):
        """One trace for the full objective. Keep only static metadata outside the trace."""
        host_meta_box = {}
        state_ids = self.state_ids
        if self.packed:
            jit_rb, box, args, rep_decl = self._compiled_bind(dv_dict)
            packed = {sid: self._pack(sid) for sid in state_ids}
            dtype = next(iter(dv_dict.values())).dtype if dv_dict else jnp.float32

        def _obj_fn(dv):
            if self.packed:
                rep_num, bind_nums, rep_ids, bind_ids = jit_rb(dv, *args)
                rep_meta, bind_metas = self.engine._build_live_rb_metas(box, rep_ids, bind_ids)
                rep = unpack_seq_rep(rep_num, rep_meta)
                decls = [rep_decl]
            else:
                rep = self.representation.apply(
                    dv, self.sched_state, self.hard_decision, rep_key=self.rep_key
                )
                decls = [rep.diff_declaration]

            views = {}
            fwd_metas = {}
            fwd_numeric_pack = {}
            for sid in state_ids:
                if self.packed:
                    assembly = self._assembly(sid, bind_metas[sid], dtype)
                    y, aux, meta, declaration = self._packed_forward(
                        sid, bind_nums[sid], packed[sid], assembly
                    )
                    output = unpack_forward_output(y, aux, meta)
                    binding = unpack_seq_binding(bind_nums[sid], bind_metas[sid])
                else:
                    binding = self._bind(rep, sid)
                    output, declaration = self._native_forward(sid, binding)
                    y, aux, meta = pack_forward_output(output)

                decls.extend((binding.diff_declaration, declaration, output.diff_declaration))
                fwd_metas[sid] = meta
                fwd_numeric_pack[sid] = (y, aux)
                views[sid] = self._view(sid, binding, output)
            loss_out = self._loss(dv, rep, views)
            decls.append(loss_out.metadata.diff_declaration)
            # Store strictly non-tracer host metadata; return ONLY registered numeric PyTrees in aux!
            host_meta_box["loss_metadata"] = loss_out.metadata
            host_meta_box["loss_version"] = loss_out.version
            host_meta_box["fwd_metas"] = fwd_metas
            host_meta_box["decls"] = decls
            terms_dict = {k: jnp.asarray(v) for k, v in loss_out.terms.items()}
            return loss_out.total_loss, (terms_dict, fwd_numeric_pack)

        cuda_rt = _get_cuda_traced_runtime(self.adapter)
        with _trace_scope(cuda_rt):
            result = jax.value_and_grad(_obj_fn, has_aux=True)(dv_dict)
            if cuda_rt is not None:
                jax.block_until_ready(result)
        (total_loss, (terms_primal, fwd_numeric_primal)), grads = result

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

    def two_pass(self, dv_dict):
        """Differentiate representation once, then replay each state's forward as needed."""
        state_ids = self.state_ids
        adapter = self.adapter
        sched_state = self.sched_state
        if self.packed:
            jit_rb, box, args, rep_decl = self._compiled_bind(dv_dict)

            def packed_bind(dv):
                rep, bindings, rep_ids, bind_ids = jit_rb(dv, *args)
                return (rep, bindings), (rep_ids, bind_ids)

            (rep_num_prim, bind_nums_prim), vjp_rep_bind, ids = jax.vjp(packed_bind, dv_dict, has_aux=True)
            rep_meta, bind_metas = self.engine._build_live_rb_metas(box, *ids)
            dtype = next(iter(dv_dict.values())).dtype if dv_dict else jnp.float32
            packed = {}
            assemblies = {}
            for sid in state_ids:
                packed[sid] = self._pack(sid)
                assemblies[sid] = self._assembly(sid, bind_metas[sid], dtype)
        else:
            metadata = {}
            bind_metas = {}

            def native_bind(dv):
                rep = self.representation.apply(dv, sched_state, self.hard_decision, rep_key=self.rep_key)
                rep_num, metadata["rep"] = pack_seq_rep(rep)
                bindings = {}
                for sid in state_ids:
                    bindings[sid], bind_metas[sid] = pack_seq_binding(self._bind(rep, sid))
                return rep_num, bindings

            (rep_num_prim, bind_nums_prim), vjp_rep_bind = jax.vjp(native_bind, dv_dict)
            rep_meta = metadata["rep"]
            rep_decl = rep_meta.diff_declaration

        is_accelerated_backend = (
            getattr(adapter, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS
        )
        retain_last_vjp = is_accelerated_backend
        accelerated_af3 = is_accelerated_backend and _is_builtin_af3(adapter)
        can_reuse_detached_prefix = (
            accelerated_af3
            and sched_state.recycle_count > 0
            and sched_state.recycle_grad_mode == "last_only"
        )

        def _make_state_forward_fn(
            sid, *, meta_box=None, detached_prefix_in=None, detached_prefix_out=None
        ):
            def forward(binding):
                if self.packed:
                    options = {}
                    if detached_prefix_in is not None:
                        options["detached_prefix_in"] = detached_prefix_in
                    if detached_prefix_out is not None:
                        options["detached_prefix_out"] = detached_prefix_out
                    y, aux, meta, decl = self._packed_forward(
                        sid, binding, packed[sid], assemblies[sid], **options
                    )
                else:
                    bound = unpack_seq_binding(binding, bind_metas[sid])
                    output, decl = self._native_forward(sid, bound)
                    y, aux, meta = pack_forward_output(output)
                if meta_box is not None:
                    meta_box.update(feats_decl=decl, fwd_decl=meta.diff_declaration, y_meta=meta)
                return y, aux

            return forward

        # Pass 1b: Per-state forward primal (one state active in memory at a time).
        # Under accelerated backends, retain ONLY the last state's VJP closure for immediate
        # first consumption in Pass 2b, and optionally retain lightweight detached prefix
        # boundaries for non-last states under last_only recycles > 0.
        y_diffs_prim: dict[StateId, ForwardOutputNumeric] = {}
        y_nondiffs: dict[StateId, ForwardOutputNonDiff] = {}
        y_metas: dict[StateId, ForwardOutputMeta] = {}
        forward_outs: dict[StateId, StateForwardOutput] = {}
        decls: list[DiffDeclaration] = [rep_decl]

        cuda_rt = _get_cuda_traced_runtime(self.adapter)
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
                if accelerated_af3 and sid != retained_sid:
                    # Only the last state needs a live pullback during the first pass.
                    y_diff_s, y_nondiff_s = state_fwd_fn(bind_nums_prim[sid])
                    jax.block_until_ready((y_diff_s, y_nondiff_s))
                else:
                    keep = retained_cids if sid == retained_sid else None
                    with _trace_scope(cuda_rt, keep):
                        y_diff_s, pullback, y_nondiff_s = jax.vjp(
                            state_fwd_fn, bind_nums_prim[sid], has_aux=True
                        )
                        if sid == retained_sid:
                            retained_vjp = pullback
                        del pullback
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

            # Keep the direct loss dependencies on the variables, representation and bindings.
            loss_meta_box = {}

            def _loss_stage(dv, rep_num, bind_nums, y_diffs):
                rep = unpack_seq_rep(rep_num, rep_meta)
                views = {}
                for sid in state_ids:
                    binding = unpack_seq_binding(bind_nums[sid], bind_metas[sid])
                    output = unpack_forward_output(y_diffs[sid], y_nondiffs[sid], y_metas[sid])
                    views[sid] = self._view(sid, binding, output)
                lo = self._loss(dv, rep, views)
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
                    accelerated_af3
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
                    (ct_bind_from_model,) = retained_vjp(ct_ys[sid])
                    retained_vjp = None
                    if cuda_rt is not None and retained_cids:
                        jax.block_until_ready(ct_bind_from_model)
                        cuda_rt.release_traced_ctx_ids(retained_cids)
                        retained_cids.clear()
                else:
                    pref_in = detached_prefixes.pop(sid, None)
                    state_fwd_fn = _make_state_forward_fn(sid, detached_prefix_in=pref_in)
                    with _trace_scope(cuda_rt):
                        primal, pullback, aux = jax.vjp(state_fwd_fn, bind_nums_prim[sid], has_aux=True)
                        del primal, aux, state_fwd_fn, pref_in
                        (ct_bind_from_model,) = pullback(ct_ys[sid])
                        del pullback
                        if cuda_rt is not None:
                            jax.block_until_ready(ct_bind_from_model)
                ct_binds_total[sid] = add_pytrees(ct_binds_dir[sid], ct_bind_from_model)
                del ct_bind_from_model
                jax.block_until_ready(ct_binds_total[sid])
        finally:
            retained_vjp = None
            if cuda_rt is not None and retained_cids:
                cuda_rt.release_traced_ctx_ids(retained_cids)
                retained_cids.clear()
            detached_prefixes.clear()

        (via_binding,) = vjp_rep_bind((ct_rep_dir, ct_binds_total))
        return loss_out, add_pytrees(ct_vars_dir, via_binding), forward_outs, decls
