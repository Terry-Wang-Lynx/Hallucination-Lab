"""CPU unit tests for exact two-pass VJP optimizations, prefix reuse, and static bond contact matrices."""
from __future__ import annotations

from dataclasses import dataclass
import gc
from typing import Any, Mapping
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab.contracts import (
    DesignBinding,
    DiffDeclaration,
    DistogramOutput,
    ErrorCode,
    HallucinationLabError,
    LossInput,
    LossMetadata,
    LossOutput,
    PrecisionPolicy,
    ScheduleState,
    SeqRepresentationParams,
    StateForwardOutput,
    build_af3_effective_kernel_policy_from_precision,
)
from hallucination_lab.core.pytree import (
    ForwardOutputNumeric,
    StepFeaturesDiff,
    pack_forward_output,
)
from hallucination_lab.core.af3_adapter import (
    AF3Adapter,
    _wrap_head_no_atoms_with_canonical_vjp,
    _wrap_one_recycle_no_atoms_with_canonical_vjp,
)
from hallucination_lab.core.backward import (
    BackwardEngine,
    _all_output_cotangents_strict_zero,
    _is_verified_builtin_af3_adapter,
)
from hallucination_lab.core.engine import derive_step_rng_bundle
from hallucination_lab.core.features import FeatureStrategy, StepAtomMapCache
from hallucination_lab.core.inputs import (
    ProblemInputSpec,
    ProteinChainInput,
    StateInputSpec,
    prepare_problem,
)
from hallucination_lab.core.multistate import MultistateBinder
from hallucination_lab.core.representation import SequenceRepresentation


def _make_multistate_problem(num_states: int):
    states = []
    for i in range(num_states):
        seq = "ACDEFGH" if i % 2 == 0 else "ACDEFG"
        states.append(
            StateInputSpec(
                state_id=f"s{i}",
                chains=[
                    ProteinChainInput(
                        chain_id="A",
                        sequence=seq,
                        unpaired_msa=f">q\n{seq}\n",
                        paired_msa="",
                        templates=[],
                    )
                ],
                design_bindings=[
                    DesignBinding(
                        var_id="v0",
                        var_indices=(0, 1, 2),
                        chain_id="A",
                        residue_indices=(1, 2, 3),
                    )
                ],
                token_buckets=(8,),
                max_templates=0,
                msa_crop_size=8,
                feature_seed=11 + i,
            )
        )
    spec = ProblemInputSpec(
        root_seed=101,
        design_vars={"v0": 3},
        init_mode="sequence",
        init_sequences={"v0": "CDE"},
        init_sequence_logit=2.5,
        states=states,
        msa_num_msa=2,
        msa_sampling="fixed",
    )
    return prepare_problem(spec)


def _make_step_inputs(prepared, *, recycles: int = 2, recycle_grad_mode: str = "last_only"):
    policy = PrecisionPolicy.native_af3()
    sched = ScheduleState(
        step_index=0,
        total_steps=10,
        is_terminal=False,
        phase_id="p0",
        rep_params=SeqRepresentationParams(
            mode="soft",
            soft_weight=1.0,
            hard_weight=0.0,
            temperature=1.0,
            msa_query_grad=True,
        ),
        loss_params={"w_s0": 1.0, "w_s1": 1.0, "w_s2": 1.0},
        opt_params={"lr": 0.1},
        recycle_count=recycles,
        recycle_grad_mode=recycle_grad_mode,
        atomic_feature_mode="dynamic_argmax",
        schedule_digest="test_sched_digest",
    )
    dv = {"v0": jnp.asarray(np.linspace(-0.7, 0.9, 3 * 20, dtype=np.float32).reshape(3, 20))}
    rng = derive_step_rng_bundle(101, 0, tuple(sorted(prepared.state_statics.keys())))
    rep = SequenceRepresentation()
    hard_decision = rep.project_hard(
        dv,
        prepared.design_space,
        prepared.state_statics,
        prepared.topology_maps,
        sched,
        rng.rep_key,
        "rep_digest_test",
    )
    fs = FeatureStrategy(accelerate_ref_conformers=True)
    atom_cache = StepAtomMapCache()
    atom_maps = {}
    identities = {}
    for sid in tuple(sorted(prepared.state_statics.keys())):
        atom_maps[sid] = fs.prepare_atom_map(
            prepared.state_statics[sid],
            prepared.topology_maps[sid],
            hard_decision,
            sched.atomic_feature_mode,
            cache=atom_cache,
        )
        identities[sid] = fs.build_model_identity(
            prepared.state_statics[sid],
            prepared.topology_maps[sid],
            hard_decision,
        )
    return policy, sched, dv, rng, hard_decision, fs, atom_maps, identities


@jax.tree_util.register_pytree_node_class
class _ResidualSentinel:
    """Weakrefable empty PyTree aux sentinel that lives strictly as long as its owning VJP closure."""

    def __init__(self, tag: str) -> None:
        self.tag = tag

    def tree_flatten(self):
        return (), (self,)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return aux_data[0]


class _InstrumentedPretrunkAdapter:
    """Custom pretrunk-eligible adapter (NOT built-in AF3Adapter) for call-count & negative controls."""

    def __init__(
        self,
        policy: PrecisionPolicy,
        *,
        compute_backend: str = "pr2_m2",
        nan_bwd_on_state: str | None = None,
    ) -> None:
        self.precision_policy = policy
        self.compute_backend = compute_backend
        self.use_canonical_vjp_forward = True
        self.msa_sampling = "fixed"
        self.num_msa = 2
        self.nan_bwd_on_state = nan_bwd_on_state
        self.calls: list[dict[str, Any]] = []
        self.live_vjp_states: list[str] = []
        self.peak_live_vjp_count: int = 0
        self.bwd_order: list[str] = []
        self.retained_vjp_released_before_recompute: list[bool] = []
        self._last_vjp_residual_ref: weakref.ReferenceType[Any] | None = None

    def _pack_aux_cached_from_static(self, static_s, topo_s, **kwargs):
        return {"state_id": static_s.state_id, "num_tokens": int(topo_s.num_tokens)}

    def _pack_atom_cached(self, atom_map_s, **kwargs):
        return {"atom_bucket": int(atom_map_s.atom_bucket)}

    def _pack_identity_cached(self, identity_s, **kwargs):
        return {"asym": jnp.asarray(identity_s.asym_id, dtype=jnp.int32)}

    def _forward_prepacked_diff(
        self,
        *,
        diff: StepFeaturesDiff,
        aux: Any,
        atoms: Any,
        identity: Any,
        static_s: Any,
        topo_s: Any,
        atom_map_s: Any,
        identity_s: Any,
        msa_query_grad: bool,
        feats_diff_declaration: DiffDeclaration,
        recycles: int,
        rng_key: jax.Array,
        recycle_grad_mode: str = "last_only",
        return_aux_embeddings: bool = False,
        detached_prefix_in: Any = None,
        detached_prefix_out: dict[str, Any] | None = None,
    ):
        sid = static_s.state_id
        n = int(topo_s.num_tokens)
        self.calls.append(
            {
                "sid": sid,
                "has_prefix_in": detached_prefix_in is not None,
                "wants_prefix_out": detached_prefix_out is not None,
            }
        )
        scale = 1.0 + 0.13 * (hash(sid) % 7)
        adapter_ref = self

        @jax.custom_vjp
        def _tracked_op(aa_in, prof_in, msa_q_in):
            aa_s = aa_in[:n]
            prof_s = prof_in[:n]
            mq_s = msa_q_in[:n] if msa_query_grad else jax.lax.stop_gradient(msa_q_in[:n])
            base = (
                jnp.einsum("ia,ja->ij", aa_s, prof_s)
                + 0.25 * jnp.einsum("ia,ja->ij", mq_s, mq_s)
            ) * scale
            logits = base[..., None] * jnp.linspace(0.5, 1.5, 4, dtype=jnp.float32)
            probs = jax.nn.softmax(logits, axis=-1)
            contact = probs[..., 0] + probs[..., 1]
            return logits, probs, contact

        def _fwd(aa_in, prof_in, msa_q_in):
            out = _tracked_op(aa_in, prof_in, msa_q_in)
            # If we are now in Pass 2b recomputing an earlier state after the retained last state
            # ran its backward, verify via weakref that NO alias (e.g. stale vjp_state_tmp) keeps
            # the retained VJP closure's residual alive!
            if adapter_ref._last_vjp_residual_ref is not None and adapter_ref.bwd_order:
                gc.collect()
                adapter_ref.retained_vjp_released_before_recompute.append(
                    adapter_ref._last_vjp_residual_ref() is None
                )
            adapter_ref.live_vjp_states.append(sid)
            adapter_ref.peak_live_vjp_count = max(
                adapter_ref.peak_live_vjp_count, len(adapter_ref.live_vjp_states)
            )
            sentinel = _ResidualSentinel(sid)
            if not adapter_ref.bwd_order:
                adapter_ref._last_vjp_residual_ref = weakref.ref(sentinel)
            return out, (aa_in, prof_in, msa_q_in, sentinel)

        def _bwd(res, ct_out):
            adapter_ref.bwd_order.append(sid)
            if sid in adapter_ref.live_vjp_states:
                adapter_ref.live_vjp_states.remove(sid)
            aa_in, prof_in, msa_q_in, _sentinel = res
            if adapter_ref.nan_bwd_on_state == sid:
                return (
                    jnp.full_like(aa_in, jnp.nan),
                    jnp.full_like(prof_in, jnp.nan),
                    jnp.full_like(msa_q_in, jnp.nan),
                )

            def _plain(a, p, m):
                aa_s = a[:n]
                prof_s = p[:n]
                mq_s = m[:n] if msa_query_grad else jax.lax.stop_gradient(m[:n])
                base = (
                    jnp.einsum("ia,ja->ij", aa_s, prof_s)
                    + 0.25 * jnp.einsum("ia,ja->ij", mq_s, mq_s)
                ) * scale
                logits = base[..., None] * jnp.linspace(0.5, 1.5, 4, dtype=jnp.float32)
                probs = jax.nn.softmax(logits, axis=-1)
                contact = probs[..., 0] + probs[..., 1]
                return logits, probs, contact

            _, vjp_plain = jax.vjp(_plain, aa_in, prof_in, msa_q_in)
            return vjp_plain(ct_out)

        _tracked_op.defvjp(_fwd, _bwd)
        logits, probs, contact = _tracked_op(diff.aatype_feat, diff.profile, diff.msa_query_seq_32)

        aux_outputs = {"pair_emb": logits[..., :2] * 0.5} if return_aux_embeddings else {}
        fwd_out = StateForwardOutput(
            state_id=sid,
            distogram=DistogramOutput(
                logits=logits,
                probs=probs,
                bin_edges=jnp.asarray([2.0, 6.0, 10.0], dtype=jnp.float32),
                pair_valid_mask=jnp.ones((n, n), dtype=jnp.bool_),
                contact_probs=contact,
                topology_digest=topo_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                bin_endpoint_convention="upper",
            ),
            recycle_count=int(recycles),
            recycle_grad_mode=recycle_grad_mode,
            model_digest="test_model",
            weights_digest="test_weights",
            topology_digest=topo_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            precision_policy_digest=self.precision_policy.policy_digest,
            finite_ok=jnp.asarray(True),
            aux_outputs=aux_outputs,
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
        return pack_forward_output(fwd_out)


class _CoupledDirectLoss:
    """Loss exercising coupled states, optional zero-weight state, direct vars/rep/binding, and aux_diff."""

    def __init__(
        self,
        state_weights: Mapping[str, float],
        *,
        direct_bind_state: str = "s0",
        aux_weight_state: str | None = None,
    ) -> None:
        self._weights = dict(state_weights)
        self._direct_bind_state = direct_bind_state
        self._aux_weight_state = aux_weight_state
        term_descs = {f"model_{sid}": f"model term for {sid}" for sid in sorted(self._weights.keys())}
        if self._aux_weight_state is not None:
            term_descs[f"aux_{self._aux_weight_state}"] = "aux embedding term"
        if sum(1 for w in self._weights.values() if float(w) != 0.0) >= 2:
            term_descs["coupled"] = "pairwise coupled term"
        term_descs["dir_vars"] = "direct design vars"
        term_descs["dir_rep"] = "direct seq_rep"
        term_descs["dir_bind"] = "direct seq_binding"
        self.metadata = LossMetadata(
            loss_id="two_pass_coupled_direct",
            loss_version="1.0",
            params={"state_weights": self._weights},
            term_descriptions=term_descs,
            direction="minimize",
            comparability_scope="two_pass_unit_test",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    def compute(self, loss_input: LossInput) -> LossOutput:
        terms: dict[str, jax.Array] = {}
        total = jnp.asarray(0.0, dtype=jnp.float32)
        active_means = []
        for sid in sorted(self._weights.keys()):
            w = float(self._weights[sid])
            st = loss_input.states[sid]
            m = jnp.mean(st.distogram.contact_probs) + 0.1 * jnp.mean(st.distogram.logits ** 2)
            t = jnp.asarray(w, dtype=jnp.float32) * m
            terms[f"model_{sid}"] = t
            total = total + t
            if w != 0.0:
                active_means.append(m)
            if self._aux_weight_state == sid and "pair_emb" in st.forward_out.aux_outputs:
                aux_term = 0.3 * jnp.mean(st.forward_out.aux_outputs["pair_emb"] ** 2)
                terms[f"aux_{sid}"] = aux_term
                total = total + aux_term

        if len(active_means) >= 2:
            coupled = 0.5 * (active_means[0] - active_means[1]) ** 2
            terms["coupled"] = coupled
            total = total + coupled

        # Direct channels: design_vars, seq_rep, and direct binding on direct_bind_state (even if its model weight==0!)
        dir_vars = 0.05 * jnp.mean(loss_input.design_vars["v0"] ** 2)
        dir_rep = 0.07 * jnp.mean(loss_input.seq_rep.probs["v0"] ** 2)
        dir_bind = 0.09 * jnp.mean(loss_input.states[self._direct_bind_state].seq_binding.token_seq ** 2)
        terms["dir_vars"] = dir_vars
        terms["dir_rep"] = dir_rep
        terms["dir_bind"] = dir_bind
        total = total + dir_vars + dir_rep + dir_bind

        return LossOutput(
            total_loss=total,
            terms=terms,
            metadata=self.metadata,
        )


def test_strict_zero_cotangent_predicate_edges() -> None:
    """_all_output_cotangents_strict_zero must be True ONLY for strictly zero finite leaves."""
    z = jnp.zeros((4, 4, 4), dtype=jnp.float32)
    z2 = jnp.zeros((4, 4), dtype=jnp.float32)
    neg_zero = jnp.asarray(-0.0, dtype=jnp.float32) * jnp.ones((4, 4), dtype=jnp.float32)

    ct_zero = ForwardOutputNumeric(logits=z, probs=z, contact_probs=neg_zero, aux_diff={})
    assert bool(_all_output_cotangents_strict_zero(ct_zero)) is True

    ct_zero_aux = ForwardOutputNumeric(
        logits=z, probs=z, contact_probs=z2, aux_diff={"pair_emb": jnp.zeros((4, 4, 2), dtype=jnp.float32)}
    )
    assert bool(_all_output_cotangents_strict_zero(ct_zero_aux)) is True

    # Tiny non-zero, NaN, +Inf, -Inf, or non-zero aux_diff MUST all return False!
    for bad_val in (1e-30, -1e-38, float("nan"), float("inf"), float("-inf")):
        bad_logits = z.at[0, 0, 0].set(jnp.asarray(bad_val, dtype=jnp.float32))
        assert bool(_all_output_cotangents_strict_zero(
            ForwardOutputNumeric(logits=bad_logits, probs=z, contact_probs=z2, aux_diff={})
        )) is False

        bad_aux = jnp.zeros((4, 4, 2), dtype=jnp.float32).at[1, 2, 0].set(jnp.asarray(bad_val, dtype=jnp.float32))
        assert bool(_all_output_cotangents_strict_zero(
            ForwardOutputNumeric(logits=z, probs=z, contact_probs=z2, aux_diff={"pair_emb": bad_aux})
        )) is False


def test_verified_builtin_af3_adapter_gate() -> None:
    """Only exact hallucination_lab.core.af3_adapter.AF3Adapter passes zero-prune gate."""
    policy = PrecisionPolicy.native_af3()
    custom = _InstrumentedPretrunkAdapter(policy)
    assert _is_verified_builtin_af3_adapter(custom) is False

    class AF3AdapterSubclass(AF3Adapter):
        pass

    sub_inst = object.__new__(AF3AdapterSubclass)
    assert _is_verified_builtin_af3_adapter(sub_inst) is False

    # Same class name in another module MUST also fail
    FakeAF3 = type("AF3Adapter", (), {})
    assert _is_verified_builtin_af3_adapter(FakeAF3()) is False

    builtin_inst = object.__new__(AF3Adapter)
    assert _is_verified_builtin_af3_adapter(builtin_inst) is True


@pytest.mark.parametrize("num_states", [1, 2, 3])
def test_two_pass_retain_last_vjp_call_counts_and_parity(num_states: int) -> None:
    """Accelerated two_pass retains ONLY last state's VJP, consumes it FIRST, and matches joint bit-identically."""
    prepared = _make_multistate_problem(num_states)
    policy, sched, dv, rng, hard_decision, fs, atom_maps, identities = _make_step_inputs(prepared)
    weights = {f"s{i}": 1.0 + 0.2 * i for i in range(num_states)}
    loss_fn = _CoupledDirectLoss(weights, direct_bind_state="s0")

    engine = BackwardEngine()
    rep = SequenceRepresentation()
    binder = MultistateBinder()

    # 1. Accelerated two_pass
    ad_tp = _InstrumentedPretrunkAdapter(policy, compute_backend="pr2_m2")
    lo_tp, g_tp, rec_tp, fw_tp = engine.value_and_grad(
        dv,
        prepared=prepared,
        sched_state=sched,
        hard_decision=hard_decision,
        atom_maps=atom_maps,
        identities=identities,
        model_keys=rng.model_keys,
        rep_key=rng.rep_key,
        representation=rep,
        binder=binder,
        feature_strategy=fs,
        adapter=ad_tp,
        loss_fn=loss_fn,
        vjp_mode="two_pass",
        precision_policy=policy,
    )
    assert rec_tp.vjp_mode == "two_pass"
    # Total calls = 2*N - 1; last state called ONCE (never recomputed!)
    assert len(ad_tp.calls) == 2 * num_states - 1
    last_sid = tuple(sorted(prepared.state_statics.keys()))[-1]
    assert sum(1 for c in ad_tp.calls if c["sid"] == last_sid) == 1
    # Last state backward runs FIRST (and releases before any earlier state recomputes)
    assert ad_tp.bwd_order[0] == last_sid
    # Wait: in Pass 1b, non-last states run jax.vjp and immediately del vjp_state_tmp (custom_vjp _fwd runs
    # without _bwd); during Pass 2b, retained last state runs _bwd BEFORE any earlier state runs _fwd!
    expected_bwd_order = [last_sid] + list(tuple(sorted(prepared.state_statics.keys()))[:-1])
    assert ad_tp.bwd_order == expected_bwd_order
    if num_states >= 2:
        # Proves retained_vjp closure had ZERO dangling aliases (e.g. stale vjp_state_tmp)
        # and was garbage-collected BEFORE any earlier state began recomputation in Pass 2b.
        assert ad_tp.retained_vjp_released_before_recompute == [True] * (num_states - 1)

    # 2. Joint reference
    ad_jt = _InstrumentedPretrunkAdapter(policy, compute_backend="pr2_m2")
    lo_jt, g_jt, _, fw_jt = engine.value_and_grad(
        dv,
        prepared=prepared,
        sched_state=sched,
        hard_decision=hard_decision,
        atom_maps=atom_maps,
        identities=identities,
        model_keys=rng.model_keys,
        rep_key=rng.rep_key,
        representation=rep,
        binder=binder,
        feature_strategy=fs,
        adapter=ad_jt,
        loss_fn=loss_fn,
        vjp_mode="joint",
        precision_policy=policy,
    )
    assert float(jnp.max(jnp.abs(lo_tp.total_loss - lo_jt.total_loss))) == 0.0
    assert float(jnp.max(jnp.abs(g_tp["v0"] - g_jt["v0"]))) == 0.0
    for sid in tuple(sorted(prepared.state_statics.keys())):
        assert float(jnp.max(jnp.abs(fw_tp[sid].distogram.logits - fw_jt[sid].distogram.logits))) == 0.0

    # 3. Native two_pass MUST remain 100% invariant (2*N calls, original state order)
    ad_nat = _InstrumentedPretrunkAdapter(policy, compute_backend="native")
    lo_nat, g_nat, _, _ = engine.value_and_grad(
        dv,
        prepared=prepared,
        sched_state=sched,
        hard_decision=hard_decision,
        atom_maps=atom_maps,
        identities=identities,
        model_keys=rng.model_keys,
        rep_key=rng.rep_key,
        representation=rep,
        binder=binder,
        feature_strategy=fs,
        adapter=ad_nat,
        loss_fn=loss_fn,
        vjp_mode="two_pass",
        precision_policy=policy,
    )
    assert len(ad_nat.calls) == 2 * num_states
    assert ad_nat.bwd_order == list(tuple(sorted(prepared.state_statics.keys())))
    assert float(jnp.max(jnp.abs(g_tp["v0"] - g_nat["v0"]))) == 0.0


def test_custom_adapter_zero_cotangent_never_pruned_preserves_nan_failure() -> None:
    """Negative control: custom adapter returning NaN on zero cotangent MUST NOT be pruned."""
    prepared = _make_multistate_problem(2)
    policy, sched, dv, rng, hard_decision, fs, atom_maps, identities = _make_step_inputs(prepared)
    # s0 has zero model weight (ct_ys['s0'] == 0), s1 active
    loss_fn = _CoupledDirectLoss({"s0": 0.0, "s1": 1.0}, direct_bind_state="s0")
    ad_bad = _InstrumentedPretrunkAdapter(policy, compute_backend="pr2_m2", nan_bwd_on_state="s0")

    engine = BackwardEngine()
    with pytest.raises(HallucinationLabError) as exc_info:
        engine.value_and_grad(
            dv,
            prepared=prepared,
            sched_state=sched,
            hard_decision=hard_decision,
            atom_maps=atom_maps,
            identities=identities,
            model_keys=rng.model_keys,
            rep_key=rng.rep_key,
            representation=SequenceRepresentation(),
            binder=MultistateBinder(),
            feature_strategy=fs,
            adapter=ad_bad,
            loss_fn=loss_fn,
            vjp_mode="two_pass",
            precision_policy=policy,
        )
    assert exc_info.value.diagnostic.code == ErrorCode.EXECUTION
    assert "s0" in ad_bad.bwd_order


def test_builtin_af3_zero_prune_and_detached_prefix_reuse_preserve_all_channels(monkeypatch) -> None:
    """Built-in AF3Adapter prunes strictly-zero ct_y, reuses detached prefix, and preserves all direct/coupled/aux channels."""
    prepared = _make_multistate_problem(3)
    policy, sched, dv, rng, hard_decision, fs, atom_maps, identities = _make_step_inputs(
        prepared, recycles=2, recycle_grad_mode="last_only"
    )
    engine = BackwardEngine()
    rep = SequenceRepresentation()
    binder = MultistateBinder()

    def _make_stub_builtin_af3():
        stub = object.__new__(AF3Adapter)
        stub.precision_policy = policy
        stub.compute_backend = "pr2_m2"
        stub.use_canonical_vjp_forward = True
        stub.msa_sampling = "fixed"
        stub.num_msa = 2
        stub._calls = []

        def _pack_aux(static_s, topo_s, **kwargs):
            return {"state_id": static_s.state_id, "num_tokens": int(topo_s.num_tokens)}

        def _pack_atom(atom_map_s, **kwargs):
            return {"atom_bucket": int(atom_map_s.atom_bucket)}

        def _pack_ident(identity_s, **kwargs):
            return {"asym": jnp.asarray(identity_s.asym_id, dtype=jnp.int32)}

        def _fwd_prepacked(
            *,
            diff: StepFeaturesDiff,
            aux: Any,
            atoms: Any,
            identity: Any,
            static_s: Any,
            topo_s: Any,
            atom_map_s: Any,
            identity_s: Any,
            msa_query_grad: bool,
            feats_diff_declaration: DiffDeclaration,
            recycles: int,
            rng_key: jax.Array,
            recycle_grad_mode: str = "last_only",
            return_aux_embeddings: bool = False,
            detached_prefix_in: Any = None,
            detached_prefix_out: dict[str, Any] | None = None,
        ):
            sid = static_s.state_id
            n = int(topo_s.num_tokens)
            stub._calls.append(
                {
                    "sid": sid,
                    "used_prefix_in": detached_prefix_in is not None,
                    "wrote_prefix_out": False,
                }
            )
            scale = 1.0 + 0.17 * int(sid[1:])
            aa_s = diff.aatype_feat[:n]
            prof_s = diff.profile[:n]
            mq_s = diff.msa_query_seq_32[:n]

            # Mimic last_only recycles: detached prefix accumulates pair_c, final recycle adds live terms
            if detached_prefix_in is not None:
                pair_c, single_c, key_state = detached_prefix_in
                pair_c = jax.lax.stop_gradient(pair_c)
                single_c = jax.lax.stop_gradient(single_c)
            else:
                key_state = rng_key
                pair_c = jnp.zeros((n, n), dtype=jnp.float32)
                single_c = jnp.zeros((n,), dtype=jnp.float32)
                for _ in range(recycles):
                    key_state, _sk = jax.random.split(key_state)
                    pair_c = jax.lax.stop_gradient(
                        pair_c + 0.1 * jnp.einsum("ia,ja->ij", jax.lax.stop_gradient(aa_s), jax.lax.stop_gradient(prof_s))
                    )
                    single_c = jax.lax.stop_gradient(single_c + 0.05 * jnp.sum(jax.lax.stop_gradient(mq_s), axis=-1))
                if detached_prefix_out is not None and not isinstance(pair_c, jax.core.Tracer):
                    detached_prefix_out["prefix"] = (pair_c, single_c, key_state)
                    stub._calls[-1]["wrote_prefix_out"] = True

            # Final live recycle
            base = (
                pair_c
                + single_c[:, None]
                + jnp.einsum("ia,ja->ij", aa_s, prof_s)
                + 0.25 * jnp.einsum("ia,ja->ij", mq_s, mq_s)
            ) * scale
            logits = base[..., None] * jnp.linspace(0.4, 1.6, 4, dtype=jnp.float32)
            probs = jax.nn.softmax(logits, axis=-1)
            contact = probs[..., 0] + probs[..., 1]
            aux_outputs = {"pair_emb": logits[..., :2] * 0.5} if return_aux_embeddings else {}
            fwd_out = StateForwardOutput(
                state_id=sid,
                distogram=DistogramOutput(
                    logits=logits,
                    probs=probs,
                    bin_edges=jnp.asarray([2.0, 6.0, 10.0], dtype=jnp.float32),
                    pair_valid_mask=jnp.ones((n, n), dtype=jnp.bool_),
                    contact_probs=contact,
                    topology_digest=topo_s.topology_digest,
                    atom_map_digest=atom_map_s.atom_map_digest,
                    identity_digest=identity_s.identity_digest,
                    bin_endpoint_convention="upper",
                ),
                recycle_count=int(recycles),
                recycle_grad_mode=recycle_grad_mode,
                model_digest="test_model",
                weights_digest="test_weights",
                topology_digest=topo_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=policy.policy_digest,
                finite_ok=jnp.asarray(True),
                aux_outputs=aux_outputs,
                diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )
            return pack_forward_output(fwd_out)

        monkeypatch.setattr(stub, "_pack_aux_cached_from_static", _pack_aux, raising=False)
        monkeypatch.setattr(stub, "_pack_atom_cached", _pack_atom, raising=False)
        monkeypatch.setattr(stub, "_pack_identity_cached", _pack_ident, raising=False)
        monkeypatch.setattr(stub, "_forward_prepacked_diff", _fwd_prepacked, raising=False)
        return stub

    # Case A: s0 model weight == 0 (pruned!), s1 active (uses detached prefix!), s2 retained (no recompute!),
    # direct binding channel ON s0 (pruned state) MUST remain exact!
    loss_a = _CoupledDirectLoss({"s0": 0.0, "s1": 1.2, "s2": 0.8}, direct_bind_state="s0")
    ad_tp = _make_stub_builtin_af3()
    ad_jt = _make_stub_builtin_af3()
    lo_tp, g_tp, _, _ = engine.value_and_grad(
        dv,
        prepared=prepared,
        sched_state=sched,
        hard_decision=hard_decision,
        atom_maps=atom_maps,
        identities=identities,
        model_keys=rng.model_keys,
        rep_key=rng.rep_key,
        representation=rep,
        binder=binder,
        feature_strategy=fs,
        adapter=ad_tp,
        loss_fn=loss_a,
        vjp_mode="two_pass",
        precision_policy=policy,
    )
    lo_jt, g_jt, _, _ = engine.value_and_grad(
        dv,
        prepared=prepared,
        sched_state=sched,
        hard_decision=hard_decision,
        atom_maps=atom_maps,
        identities=identities,
        model_keys=rng.model_keys,
        rep_key=rng.rep_key,
        representation=rep,
        binder=binder,
        feature_strategy=fs,
        adapter=ad_jt,
        loss_fn=loss_a,
        vjp_mode="joint",
        precision_policy=policy,
    )
    assert float(jnp.max(jnp.abs(lo_tp.total_loss - lo_jt.total_loss))) == 0.0
    assert float(jnp.max(jnp.abs(g_tp["v0"] - g_jt["v0"]))) == 0.0
    # s0 called ONCE (Pass 1b only; pruned in Pass 2b), s1 called TWICE (Pass 1b writes prefix, Pass 2b reuses it),
    # s2 called ONCE (retained VJP)!
    s0_calls = [c for c in ad_tp._calls if c["sid"] == "s0"]
    s1_calls = [c for c in ad_tp._calls if c["sid"] == "s1"]
    s2_calls = [c for c in ad_tp._calls if c["sid"] == "s2"]
    assert len(s0_calls) == 1 and s0_calls[0]["wrote_prefix_out"] is True
    assert len(s1_calls) == 2 and s1_calls[0]["wrote_prefix_out"] is True and s1_calls[1]["used_prefix_in"] is True
    assert len(s2_calls) == 1 and s2_calls[0]["wrote_prefix_out"] is False

    # Case B: s0 distogram weight == 0, BUT aux_diff['pair_emb'] weight != 0 -> MUST NOT prune s0!
    loss_b = _CoupledDirectLoss(
        {"s0": 0.0, "s1": 0.0, "s2": 1.0}, direct_bind_state="s0", aux_weight_state="s0"
    )
    ad_tp_b = _make_stub_builtin_af3()
    ad_jt_b = _make_stub_builtin_af3()
    _, g_tp_b, _, _ = engine.value_and_grad(
        dv,
        prepared=prepared,
        sched_state=sched,
        hard_decision=hard_decision,
        atom_maps=atom_maps,
        identities=identities,
        model_keys=rng.model_keys,
        rep_key=rng.rep_key,
        representation=rep,
        binder=binder,
        feature_strategy=fs,
        adapter=ad_tp_b,
        loss_fn=loss_b,
        vjp_mode="two_pass",
        precision_policy=policy,
        return_aux_embeddings=True,
    )
    _, g_jt_b, _, _ = engine.value_and_grad(
        dv,
        prepared=prepared,
        sched_state=sched,
        hard_decision=hard_decision,
        atom_maps=atom_maps,
        identities=identities,
        model_keys=rng.model_keys,
        rep_key=rng.rep_key,
        representation=rep,
        binder=binder,
        feature_strategy=fs,
        adapter=ad_jt_b,
        loss_fn=loss_b,
        vjp_mode="joint",
        precision_policy=policy,
        return_aux_embeddings=True,
    )
    assert float(jnp.max(jnp.abs(g_tp_b["v0"] - g_jt_b["v0"]))) == 0.0
    # s0 NOT pruned (2 calls, uses prefix), s1 pruned (1 call), s2 retained (1 call)
    assert sum(1 for c in ad_tp_b._calls if c["sid"] == "s0") == 2
    assert sum(1 for c in ad_tp_b._calls if c["sid"] == "s1") == 1
    assert sum(1 for c in ad_tp_b._calls if c["sid"] == "s2") == 1

    # Case C: ALL model weights == 0 (including retained s2) -> direct channels ONLY, 0 recomputes!
    loss_c = _CoupledDirectLoss({"s0": 0.0, "s1": 0.0, "s2": 0.0}, direct_bind_state="s2")
    ad_tp_c = _make_stub_builtin_af3()
    ad_jt_c = _make_stub_builtin_af3()
    _, g_tp_c, _, _ = engine.value_and_grad(
        dv,
        prepared=prepared,
        sched_state=sched,
        hard_decision=hard_decision,
        atom_maps=atom_maps,
        identities=identities,
        model_keys=rng.model_keys,
        rep_key=rng.rep_key,
        representation=rep,
        binder=binder,
        feature_strategy=fs,
        adapter=ad_tp_c,
        loss_fn=loss_c,
        vjp_mode="two_pass",
        precision_policy=policy,
    )
    _, g_jt_c, _, _ = engine.value_and_grad(
        dv,
        prepared=prepared,
        sched_state=sched,
        hard_decision=hard_decision,
        atom_maps=atom_maps,
        identities=identities,
        model_keys=rng.model_keys,
        rep_key=rng.rep_key,
        representation=rep,
        binder=binder,
        feature_strategy=fs,
        adapter=ad_jt_c,
        loss_fn=loss_c,
        vjp_mode="joint",
        precision_policy=policy,
    )
    assert float(jnp.max(jnp.abs(g_tp_c["v0"] - g_jt_c["v0"]))) == 0.0
    assert len(ad_tp_c._calls) == 3  # 1 pass per state, zero Pass 2b recomputes


def test_no_atoms_canonical_vjp_wrappers_and_kernel_policy_flags() -> None:
    """Verify no-atoms canonical VJP wrappers match plain JAX VJP and kernel policy flags stay off for native."""
    @jax.jit
    def _raw_rec(pp, ps, mq, tf, aux, ident, sk):
        return pp + jnp.outer(tf, tf) + aux["c"], ps + mq + ident["c"]

    save_res, remat = _wrap_one_recycle_no_atoms_with_canonical_vjp(_raw_rec)
    pp = jnp.ones((4, 4), dtype=jnp.float32)
    ps = jnp.ones((4,), dtype=jnp.float32)
    mq = jnp.linspace(0.1, 0.4, 4, dtype=jnp.float32)
    tf = jnp.linspace(0.2, 0.5, 4, dtype=jnp.float32)
    aux = {"c": jnp.asarray(0.5, dtype=jnp.float32)}
    ident = {"c": jnp.asarray(0.25, dtype=jnp.float32)}
    sk = jax.random.PRNGKey(0)

    def _f_plain(a, b, c, d):
        o1, o2 = _raw_rec(a, b, c, d, aux, ident, sk)
        return jnp.sum(o1 ** 2) + jnp.sum(o2 ** 2)

    def _f_save(a, b, c, d):
        o1, o2 = save_res(a, b, c, d, aux, ident, sk)
        return jnp.sum(o1 ** 2) + jnp.sum(o2 ** 2)

    def _f_remat(a, b, c, d):
        o1, o2 = remat(a, b, c, d, aux, ident, sk)
        return jnp.sum(o1 ** 2) + jnp.sum(o2 ** 2)

    g_plain = jax.grad(_f_plain, argnums=(0, 1, 2, 3))(pp, ps, mq, tf)
    g_save = jax.grad(_f_save, argnums=(0, 1, 2, 3))(pp, ps, mq, tf)
    g_remat = jax.grad(_f_remat, argnums=(0, 1, 2, 3))(pp, ps, mq, tf)
    for gp, gs, gr in zip(g_plain, g_save, g_remat):
        assert float(jnp.max(jnp.abs(gp - gs))) == 0.0
        assert float(jnp.max(jnp.abs(gp - gr))) == 0.0

    @jax.jit
    def _raw_head(ep, es, aux, ident):
        return ep * 2.0 + es[:, None], {"flag": aux["c"] + ident["c"]}

    head_wrap = _wrap_head_no_atoms_with_canonical_vjp(_raw_head)
    g_hp = jax.grad(lambda e, s: jnp.sum(_raw_head(e, s, aux, ident)[0] ** 2), argnums=(0, 1))(pp, ps)
    g_hw = jax.grad(lambda e, s: jnp.sum(head_wrap(e, s, aux, ident)[0] ** 2), argnums=(0, 1))(pp, ps)
    for a, b in zip(g_hp, g_hw):
        assert float(jnp.max(jnp.abs(a - b))) == 0.0

    pol = PrecisionPolicy.native_af3()
    ekp_nat = build_af3_effective_kernel_policy_from_precision(pol, compute_backend="native")
    assert "compute_backend" not in ekp_nat
    for cb in ("pr2_m1", "pr2_m2"):
        ekp = build_af3_effective_kernel_policy_from_precision(pol, compute_backend=cb)
        cb_info = ekp["compute_backend"]
        assert cb_info["shared_recycle_executable_no_atoms"] is True
        assert cb_info["two_pass_last_state_vjp_reuse"] is True
        assert cb_info["two_pass_strict_zero_cotangent_prune"] is True
        assert cb_info["two_pass_last_only_prefix_boundary_reuse"] is True
        assert cb_info["cross_step_last_only_prefix_boundary_reuse"] is True


def test_cross_step_detached_prefix_strict_predicates_and_policy():
    """Verify strict IEEE-754 finite/bit-exact predicates, tracer unwrapping, and Native isolation."""
    from types import SimpleNamespace

    from hallucination_lab.core.af3_adapter import (
        AF3Adapter,
        _diff_and_rng_strict_finite_and_bit_equal,
        _pytrees_strict_finite_and_bit_equal,
        _unwrap_concrete_pytree,
    )
    from hallucination_lab.core.pytree import StepFeaturesDiff

    def _mk_diff(val: float) -> StepFeaturesDiff:
        return StepFeaturesDiff(
            aatype_feat=jnp.asarray([val, 1.0], dtype=jnp.float32),
            profile=jnp.asarray([[val, 0.5]], dtype=jnp.float32),
            msa_query_seq_32=jnp.asarray([[0.0, val]], dtype=jnp.float32),
        )

    d0 = _mk_diff(0.0)
    d0_copy = _mk_diff(0.0)
    d_neg0 = _mk_diff(-0.0)
    d_sub = _mk_diff(-1e-38)
    d_nan = _mk_diff(float("nan"))
    d_inf = _mk_diff(float("inf"))
    k0 = jax.random.PRNGKey(7)
    k1 = jax.random.PRNGKey(8)

    assert bool(_diff_and_rng_strict_finite_and_bit_equal(d0, d0_copy, k0, k0)) is True
    assert bool(_diff_and_rng_strict_finite_and_bit_equal(d0, d_neg0, k0, k0)) is False
    assert bool(_diff_and_rng_strict_finite_and_bit_equal(d0, d_sub, k0, k0)) is False
    assert bool(_diff_and_rng_strict_finite_and_bit_equal(d_nan, d_nan, k0, k0)) is False
    assert bool(_diff_and_rng_strict_finite_and_bit_equal(d_inf, d_inf, k0, k0)) is False
    assert bool(_diff_and_rng_strict_finite_and_bit_equal(d0, d0_copy, k0, k1)) is False

    # Typed PRNG key_data check
    tk0 = jax.random.key_data(jax.random.key(7))
    tk1 = jax.random.key_data(jax.random.key(8))
    assert bool(_diff_and_rng_strict_finite_and_bit_equal(d0, d0_copy, tk0, tk0)) is True
    assert bool(_diff_and_rng_strict_finite_and_bit_equal(d0, d0_copy, tk0, tk1)) is False

    # PyTree strict equality for aux/atoms/identity (both O(1) identity & fresh copies)
    t_a = {"x": jnp.asarray([1.0, 2.0], dtype=jnp.float32), "m": jnp.asarray([True, False])}
    t_b = {"x": jnp.asarray([1.0, 2.0], dtype=jnp.float32), "m": jnp.asarray([True, False])}
    t_c = {"x": jnp.asarray([1.0, 2.0001], dtype=jnp.float32), "m": jnp.asarray([True, False])}
    t_nan = {"x": jnp.asarray([1.0, float("nan")], dtype=jnp.float32), "m": jnp.asarray([True, False])}
    assert _pytrees_strict_finite_and_bit_equal(t_a, t_a) is True
    assert _pytrees_strict_finite_and_bit_equal(t_a, t_b) is True
    assert _pytrees_strict_finite_and_bit_equal(t_a, t_c) is False
    assert _pytrees_strict_finite_and_bit_equal(t_nan, t_nan) is False

    # Concrete unwrapping inside eager jax.vjp vs inside @jax.jit
    raw_arr = jnp.asarray([3.0], dtype=jnp.float32)
    same_obj, ok = _unwrap_concrete_pytree(raw_arr)
    assert ok is True and same_obj is raw_arr

    seen_in_vjp: dict[str, Any] = {}

    def _vjp_body(x):
        unw, is_c = _unwrap_concrete_pytree(x)
        seen_in_vjp["is_concrete"] = is_c
        seen_in_vjp["is_tracer"] = isinstance(unw, jax.core.Tracer)
        return jnp.sum(x * 2.5)

    _, pb = jax.vjp(_vjp_body, raw_arr)
    assert seen_in_vjp == {"is_concrete": True, "is_tracer": False}
    assert float(pb(jnp.asarray(1.0, dtype=jnp.float32))[0][0]) == 2.5

    seen_in_jit: dict[str, Any] = {}

    @jax.jit
    def _jit_body(x):
        _, is_c = _unwrap_concrete_pytree(x)
        seen_in_jit["is_concrete"] = is_c
        return x * 2.0

    _jit_body(raw_arr)
    assert seen_in_jit["is_concrete"] is False

    # Lightweight AF3Adapter instance exercising _run_compiled_with_optional_cross_step_prefix directly
    def _make_stub_adapter(compute_backend: str) -> AF3Adapter:
        inst = object.__new__(AF3Adapter)
        inst.compute_backend = compute_backend
        inst.use_canonical_vjp_forward = True
        inst.enable_cross_step_detached_prefix_reuse = compute_backend in ("pr2_m1", "pr2_m2")
        inst.loaded_params = SimpleNamespace(
            model_digest="m_dig", weights_digest="w_dig", params={"w": 1}
        )
        inst._last_detached_prefix_cache = {}
        inst._detached_prefix_stats = {
            "hits": 0,
            "misses": 0,
            "stores": 0,
            "same_step_bypasses": 0,
            "non_concrete_bypasses": 0,
            "non_finite_rejects": 0,
        }
        return inst

    prefix_calls: list[bool] = []

    def _fake_compiled(diff, aux, atoms, identity, rng_key, *, detached_prefix_in=None, detached_prefix_out=None):
        used_cached = detached_prefix_in is not None
        prefix_calls.append(used_cached)
        if not used_cached and detached_prefix_out is not None:
            detached_prefix_out["prefix"] = (
                jnp.asarray([1.0], dtype=jnp.float32),
                jnp.asarray([2.0], dtype=jnp.float32),
                jax.lax.stop_gradient(rng_key),
            )
        return jnp.sum(diff.aatype_feat) + (0.0 if used_cached else 0.0), None

    aux1 = {"a": jnp.asarray([1.0], dtype=jnp.float32)}
    atoms1 = {"p": jnp.asarray([2.0], dtype=jnp.float32)}
    ident1 = {"i": jnp.asarray([3], dtype=jnp.int32)}
    ckey = ("k", True, False)

    # Native NEVER caches or hits
    ad_nat = _make_stub_adapter("native")
    assert ad_nat.enable_cross_step_detached_prefix_reuse is False
    ad_nat._run_compiled_with_optional_cross_step_prefix(
        compiled_fn=_fake_compiled,
        compile_key=ckey,
        state_id="s0",
        topology_digest="t0",
        atom_map_digest="a0",
        identity_digest="i0",
        msa_selection_digest=None,
        recycles=2,
        recycle_grad_mode="last_only",
        diff=d0,
        aux=aux1,
        atoms=atoms1,
        identity=ident1,
        rng_key=k0,
    )
    assert ad_nat.detached_prefix_cache_stats["hits"] == 0
    assert ad_nat.detached_prefix_cache_stats["stores"] == 0

    # Accelerated last_only: miss+store, hit, then miss on every single mutation
    ad = _make_stub_adapter("pr2_m2")
    common = dict(
        compiled_fn=_fake_compiled,
        compile_key=ckey,
        state_id="s0",
        topology_digest="t0",
        atom_map_digest="a0",
        identity_digest="i0",
        msa_selection_digest=None,
        recycles=2,
        recycle_grad_mode="last_only",
        diff=d0,
        aux=aux1,
        atoms=atoms1,
        identity=ident1,
        rng_key=k0,
    )
    ad._run_compiled_with_optional_cross_step_prefix(**common)
    assert ad.detached_prefix_cache_stats["misses"] == 1
    assert ad.detached_prefix_cache_stats["stores"] == 1
    assert ad.detached_prefix_cache_stats["hits"] == 0

    # Exact identical inputs inside eager jax.vjp -> HIT + live grad preserved!
    def _via_vjp(aa):
        d_live = StepFeaturesDiff(
            aatype_feat=aa,
            profile=d0.profile,
            msa_query_seq_32=d0.msa_query_seq_32,
        )
        out, _ = ad._run_compiled_with_optional_cross_step_prefix(**{**common, "diff": d_live})
        return out

    val, pb2 = jax.vjp(_via_vjp, d0.aatype_feat)
    g2 = pb2(jnp.asarray(1.0, dtype=jnp.float32))[0]
    assert float(val) == 1.0 and jnp.allclose(g2, jnp.ones_like(g2))
    assert ad.detached_prefix_cache_stats["hits"] == 1
    assert prefix_calls[-1] is True

    # Mutate RNG -> MISS
    ad._run_compiled_with_optional_cross_step_prefix(**{**common, "rng_key": k1})
    assert ad.detached_prefix_cache_stats["hits"] == 1
    assert ad.detached_prefix_cache_stats["misses"] == 2
    assert prefix_calls[-1] is False

    # Restore k0 -> MISS (single slot replaced by k1)
    ad._run_compiled_with_optional_cross_step_prefix(**common)
    assert ad.detached_prefix_cache_stats["misses"] == 3

    # Mutate compile_key (e.g. msa_query_grad False) -> MISS
    ad._run_compiled_with_optional_cross_step_prefix(**{**common, "compile_key": ("k", False, False)})
    assert ad.detached_prefix_cache_stats["misses"] == 4
    assert ad.detached_prefix_cache_stats["hits"] == 1

    # Restore common -> MISS, then mutate aux -> MISS
    ad._run_compiled_with_optional_cross_step_prefix(**common)
    ad._run_compiled_with_optional_cross_step_prefix(
        **{**common, "aux": {"a": jnp.asarray([1.5], dtype=jnp.float32)}}
    )
    assert ad.detached_prefix_cache_stats["misses"] == 6
    assert ad.detached_prefix_cache_stats["hits"] == 1

    # recycle_grad_mode="full" -> bypass (neither hit nor miss)
    ad._run_compiled_with_optional_cross_step_prefix(**{**common, "recycle_grad_mode": "full"})
    assert ad.detached_prefix_cache_stats["hits"] == 1
    assert ad.detached_prefix_cache_stats["misses"] == 6

    # Non-finite diff -> rejected and evicts cached state
    ad._run_compiled_with_optional_cross_step_prefix(**common)
    assert "s0" in ad.detached_prefix_cache_stats["cached_states"]
    ad._run_compiled_with_optional_cross_step_prefix(**{**common, "diff": d_nan})
    assert ad.detached_prefix_cache_stats["non_finite_rejects"] == 1
    assert ad.detached_prefix_cache_stats["cached_states"] == []

    # clear_detached_prefix_cache empties cache
    ad._run_compiled_with_optional_cross_step_prefix(**common)
    assert ad.detached_prefix_cache_stats["cached_states"] == ["s0"]
    ad.clear_detached_prefix_cache()
    assert ad.detached_prefix_cache_stats["cached_states"] == []


@pytest.mark.parametrize(
    "case_name,n,pl_idx,pl_msk,ll_idx,ll_msk",
    [
        ("empty_bonds", 16, np.zeros((0, 2), np.int32), np.zeros((0, 2), bool), np.zeros((0, 2), np.int32), np.zeros((0, 2), bool)),
        ("all_masked_padding", 16, np.array([[1, 2], [3, 4]], np.int32), np.array([[True, False], [False, False]], bool), np.array([[5, 6]], np.int32), np.array([[False, True]], bool)),
        ("dup_and_zero_zero_clear", 16, np.array([[0, 0], [2, 5], [2, 5]], np.int32), np.array([[True, True], [True, True], [True, True]], bool), np.array([[5, 2], [0, 3]], np.int32), np.array([[True, True], [True, True]], bool)),
        ("partial_mask_mixed", 16, np.array([[1, 4], [7, 8], [2, 9]], np.int32), np.array([[True, True], [True, False], [True, True]], bool), np.array([[10, 11], [12, 13]], np.int32), np.array([[True, True], [False, True]], bool)),
        ("negative_and_oob_drop", 16, np.array([[-1, 2], [-17, 3], [16, 1], [3, -2]], np.int32), np.ones((4, 2), bool), np.array([[4, 100], [5, 6]], np.int32), np.ones((2, 2), bool)),
        ("zero_tokens", 0, np.zeros((0, 2), np.int32), np.zeros((0, 2), bool), np.zeros((0, 2), np.int32), np.zeros((0, 2), bool)),
    ],
)
def test_static_bond_contact_matrix_matches_jax_scatter(
    case_name, n, pl_idx, pl_msk, ll_idx, ll_msk
):
    from hallucination_lab.core.af3_adapter import AF3Adapter
    from hallucination_lab.core.pytree import GatherInfoNumeric

    poly = GatherInfoNumeric(gather_idxs=pl_idx, gather_mask=pl_msk, input_shape=(n,))
    lig = GatherInfoNumeric(gather_idxs=ll_idx, gather_mask=ll_msk, input_shape=(n,))

    cm_np = AF3Adapter._compute_static_bond_contact_matrix_np(n, poly, lig)
    assert cm_np is not None
    assert cm_np.shape == (n, n) and cm_np.dtype == np.float32

    if n == 0:
        assert cm_np.size == 0
        return
    # Exact JAX _embed_bonds scatter reference
    cm_jax = jnp.zeros((n, n), dtype=jnp.float32)
    j_pl = jnp.asarray(pl_idx) * jnp.asarray(pl_msk).prod(axis=1).astype(pl_idx.dtype)[:, None]
    j_ll = jnp.asarray(ll_idx) * jnp.asarray(ll_msk).prod(axis=1).astype(ll_idx.dtype)[:, None]
    j_all = jnp.concatenate([j_pl, j_ll], axis=0)
    cm_jax = cm_jax.at[j_all[:, 0], j_all[:, 1]].set(1.0)
    cm_jax = cm_jax.at[0, 0].set(0.0)
    np.testing.assert_array_equal(cm_np, np.asarray(cm_jax, dtype=np.float32))


def test_static_bond_contact_matrix_tracer_fallback_and_pytree_compat():
    import dataclasses
    from hallucination_lab.core.af3_adapter import AF3Adapter
    from hallucination_lab.core.pytree import (
        GatherInfoNumeric,
        StepFeaturesAux,
        StepFeaturesDiff,
        StepFeaturesMeta,
        unpack_step_features,
    )
    from hallucination_lab.contracts import DiffDeclaration

    # 1) Tracer inputs return None so traced callers fall back to JAX scatter
    seen = []

    def _traced(idx, msk):
        g = GatherInfoNumeric(gather_idxs=idx, gather_mask=msk, input_shape=(8,))
        seen.append(AF3Adapter._compute_static_bond_contact_matrix_np(8, g, g))
        return jnp.sum(idx)

    jax.jit(_traced)(jnp.array([[1, 2]], dtype=jnp.int32), jnp.array([[True, True]]))
    assert seen == [None]

    # 2) StepFeaturesAux PyTree leaf count: None keeps exact 19 leaves (Native invariant), array -> 20
    n = 8
    g_np = GatherInfoNumeric(
        gather_idxs=np.array([[1, 2]], dtype=np.int32),
        gather_mask=np.array([[True, True]], dtype=bool),
        input_shape=(n,),
    )
    aux_none = StepFeaturesAux(
        residue_index=jnp.arange(n, dtype=jnp.int32),
        token_index=jnp.arange(n, dtype=jnp.int32),
        token_mask=jnp.ones((n,), dtype=bool),
        editable_token_mask=jnp.ones((n,), dtype=bool),
        msa_static_rows=jnp.zeros((2, n), dtype=jnp.int32),
        msa_mask=jnp.ones((2, n), dtype=bool),
        deletion_matrix=jnp.zeros((2, n), dtype=jnp.float32),
        is_query_cell=jnp.zeros((2, n), dtype=bool),
        deletion_mean=jnp.zeros((n,), dtype=jnp.float32),
        num_alignments=jnp.asarray(2, dtype=jnp.int32),
        template_aatype=jnp.zeros((1, n), dtype=jnp.int32),
        template_atom_positions=jnp.zeros((1, n, 3), dtype=jnp.float32),
        template_atom_mask=jnp.zeros((1, n), dtype=bool),
        tokens_to_polymer_ligand_bonds=g_np,
        tokens_to_ligand_ligand_bonds=g_np,
    )
    assert aux_none.bond_contact_matrix is None
    assert len(jax.tree_util.tree_leaves(aux_none)) == 19

    cm = jnp.asarray(AF3Adapter._compute_static_bond_contact_matrix_np(n, g_np, g_np))
    aux_set = dataclasses.replace(aux_none, bond_contact_matrix=cm)
    assert len(jax.tree_util.tree_leaves(aux_set)) == 20

    # unpack_step_features round-trip remains lossless with bond_contact_matrix set
    diff = StepFeaturesDiff(
        aatype_feat=jnp.zeros((n, 31), dtype=jnp.float32),
        msa_query_seq_32=jnp.zeros((n, 32), dtype=jnp.float32),
        profile=jnp.zeros((n, 31), dtype=jnp.float32),
    )
    meta = StepFeaturesMeta(
        state_id="s0",
        num_tokens=n,
        token_bucket=n,
        topology_digest="topo",
        atom_map_digest="am",
        identity_digest="id",
        atomic_feature_mode="dynamic_argmax",
        seq_rep_mode="soft",
        msa_query_grad=True,
        profile_grad=True,
        diff_declaration=DiffDeclaration(diff_kind="analytic"),
    )
    unpacked = unpack_step_features(diff, aux_set, meta)
    assert unpacked.num_tokens == n
    np.testing.assert_array_equal(
        np.asarray(unpacked.bonds.tokens_to_polymer_ligand_bonds.gather_idxs),
        g_np.gather_idxs,
    )


def test_bond_precompute_aux_cache_invalidation_and_cross_step_miss():
    import dataclasses
    import types
    from hallucination_lab.core.af3_adapter import AF3Adapter
    from hallucination_lab.core.pytree import GatherInfoNumeric, StepFeaturesAux, StepFeaturesDiff

    def _ro(arr: np.ndarray) -> np.ndarray:
        a = np.array(arr, copy=True)
        a.setflags(write=False)
        return a

    def _make_ro_tuple(n: int, b_idx: np.ndarray):
        pl_i = _ro(b_idx)
        pl_m = _ro(np.ones_like(b_idx, dtype=bool))
        ll_i = _ro(np.zeros((1, 2), dtype=np.int32))
        ll_m = _ro(np.zeros((1, 2), dtype=bool))
        ro = (
            _ro(np.arange(n, dtype=np.int32)),
            _ro(np.arange(n, dtype=np.int32)),
            _ro(np.ones((n,), dtype=bool)),
            _ro(np.zeros((2, n), dtype=np.int32)),
            _ro(np.ones((2, n), dtype=bool)),
            _ro(np.zeros((2, n), dtype=np.float32)),
            _ro(np.zeros((2, n), dtype=bool)),
            _ro(np.zeros((n,), dtype=np.float32)),
            _ro(np.asarray(2, dtype=np.int32)),
            _ro(np.zeros((1, n), dtype=jnp.int32)),
            _ro(np.zeros((1, n, 3), dtype=np.float32)),
            _ro(np.zeros((1, n), dtype=bool)),
            pl_i,
            pl_m,
            ll_i,
            ll_m,
        )
        poly = GatherInfoNumeric(gather_idxs=pl_i, gather_mask=pl_m, input_shape=(n,))
        lig = GatherInfoNumeric(gather_idxs=ll_i, gather_mask=ll_m, input_shape=(n,))
        return ro, poly, lig

    ed8 = _ro(np.ones((8,), dtype=bool))
    ro_a, poly_a, lig_a = _make_ro_tuple(8, np.array([[1, 2]], dtype=np.int32))
    ro_b, poly_b, lig_b = _make_ro_tuple(8, np.array([[1, 3]], dtype=np.int32))
    ro_n12, poly_n12, lig_n12 = _make_ro_tuple(12, np.array([[1, 2]], dtype=np.int32))

    k_acc = AF3Adapter._build_unified_aux_cache_key(
        topology_digest="t", msa_sampling="fixed", msa_selection_digest="m",
        token_bucket=8, editable_token_mask=ed8, static_ro_arrs=ro_a,
        poly_bonds=poly_a, lig_bonds=lig_a, precompute_bond_contact_matrix=True,
    )
    k_nat = AF3Adapter._build_unified_aux_cache_key(
        topology_digest="t", msa_sampling="fixed", msa_selection_digest="m",
        token_bucket=8, editable_token_mask=ed8, static_ro_arrs=ro_a,
        poly_bonds=poly_a, lig_bonds=lig_a, precompute_bond_contact_matrix=False,
    )
    k_mut_bond = AF3Adapter._build_unified_aux_cache_key(
        topology_digest="t", msa_sampling="fixed", msa_selection_digest="m",
        token_bucket=8, editable_token_mask=ed8, static_ro_arrs=ro_b,
        poly_bonds=poly_b, lig_bonds=lig_b, precompute_bond_contact_matrix=True,
    )
    k_diff_tok = AF3Adapter._build_unified_aux_cache_key(
        topology_digest="t", msa_sampling="fixed", msa_selection_digest="m",
        token_bucket=12, editable_token_mask=_ro(np.ones((12,), dtype=bool)), static_ro_arrs=ro_n12,
        poly_bonds=poly_n12, lig_bonds=lig_n12, precompute_bond_contact_matrix=True,
    )
    assert k_acc is not None and k_nat is not None
    assert k_acc != k_nat
    assert k_acc != k_mut_bond
    assert k_acc != k_diff_tok

    # Writeable bond array bypasses cache completely
    ro_wr = list(ro_a)
    ro_wr[12] = np.array([[1, 2]], dtype=np.int32)  # writeable=True
    assert AF3Adapter._build_unified_aux_cache_key(
        topology_digest="t", msa_sampling="fixed", msa_selection_digest="m",
        token_bucket=8, editable_token_mask=ed8, static_ro_arrs=tuple(ro_wr),
        poly_bonds=poly_a, lig_bonds=lig_a, precompute_bond_contact_matrix=True,
    ) is None

    # Cross-step prefix cache: mutating ONLY aux.bond_contact_matrix must MISS
    ad = AF3Adapter.__new__(AF3Adapter)
    ad.compute_backend = "pr2_m2"
    ad.use_canonical_vjp_forward = True
    ad.enable_cross_step_detached_prefix_reuse = True
    ad.loaded_params = types.SimpleNamespace(model_digest="md", weights_digest="wd", params={"w": 1})
    ad._last_detached_prefix_cache = {}
    ad._detached_prefix_stats = {
        "hits": 0, "misses": 0, "stores": 0,
        "same_step_bypasses": 0, "non_concrete_bypasses": 0, "non_finite_rejects": 0,
    }

    def _compiled(diff, aux, atoms, identity, rng_key, *, detached_prefix_in=None, detached_prefix_out=None):
        if detached_prefix_in is None and detached_prefix_out is not None:
            detached_prefix_out["prefix"] = (
                jnp.ones((2,), dtype=jnp.float32),
                jnp.ones((2,), dtype=jnp.float32),
                rng_key,
            )
        return jnp.sum(diff.aatype_feat), {}

    d0 = StepFeaturesDiff(
        aatype_feat=jnp.ones((2, 2), dtype=jnp.float32),
        profile=jnp.zeros((2, 2), dtype=jnp.float32),
        msa_query_seq_32=jnp.zeros((2, 2), dtype=jnp.float32),
    )
    g0 = GatherInfoNumeric(
        gather_idxs=jnp.array([[1, 2]], dtype=jnp.int32),
        gather_mask=jnp.array([[True, True]]),
        input_shape=(4,),
    )
    cm0 = jnp.zeros((4, 4), dtype=jnp.float32).at[1, 2].set(1.0)
    cm1 = jnp.zeros((4, 4), dtype=jnp.float32).at[1, 3].set(1.0)
    aux0 = StepFeaturesAux(
        residue_index=jnp.arange(4, dtype=jnp.int32),
        token_index=jnp.arange(4, dtype=jnp.int32),
        token_mask=jnp.ones((4,), dtype=bool),
        editable_token_mask=jnp.ones((4,), dtype=bool),
        msa_static_rows=jnp.zeros((2, 4), dtype=jnp.int32),
        msa_mask=jnp.ones((2, 4), dtype=bool),
        deletion_matrix=jnp.zeros((2, 4), dtype=jnp.float32),
        is_query_cell=jnp.zeros((2, 4), dtype=bool),
        deletion_mean=jnp.zeros((4,), dtype=jnp.float32),
        num_alignments=jnp.asarray(2, dtype=jnp.int32),
        template_aatype=jnp.zeros((1, 4), dtype=jnp.int32),
        template_atom_positions=jnp.zeros((1, 4, 3), dtype=jnp.float32),
        template_atom_mask=jnp.zeros((1, 4), dtype=bool),
        tokens_to_polymer_ligand_bonds=g0,
        tokens_to_ligand_ligand_bonds=g0,
        bond_contact_matrix=cm0,
    )
    aux1 = dataclasses.replace(aux0, bond_contact_matrix=cm1)
    common = dict(
        compiled_fn=_compiled, compile_key=("k", True), state_id="s0",
        topology_digest="td", atom_map_digest="ad", identity_digest="id",
        msa_selection_digest="ms", recycles=2, recycle_grad_mode="last_only",
        diff=d0, aux=aux0, atoms={"x": jnp.ones((1,), dtype=jnp.float32)},
        identity={"i": jnp.ones((1,), dtype=jnp.int32)}, rng_key=jax.random.PRNGKey(0),
    )
    ad._run_compiled_with_optional_cross_step_prefix(**common)
    assert ad.detached_prefix_cache_stats["misses"] == 1
    ad._run_compiled_with_optional_cross_step_prefix(**common)
    assert ad.detached_prefix_cache_stats["hits"] == 1
    ad._run_compiled_with_optional_cross_step_prefix(**{**common, "aux": aux1})
    assert ad.detached_prefix_cache_stats["hits"] == 1
    assert ad.detached_prefix_cache_stats["misses"] == 2
