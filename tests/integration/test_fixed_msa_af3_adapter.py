"""Device-portable (CPU/GPU) regression tests for production AF3Adapter fixed-MSA sampling.

Exact scope (no overclaim): compact randomly initialized AF3 Trunk + Distogram (no real
``af3.bin`` weights, no biological sequence optimization/design, no duplicated resume loop).
Runs identically on CPU or GPU under ``PrecisionPolicy.fp32_verification()`` (XLA attention):
1. Preparation-time layout guard (``validate_adapter_msa_sampling(..., check_layout=True)``)
   rejects padding rows preceding valid rows, and ``AF3Adapter.forward`` O(1) guards reject
   strategy mismatch, bucket != num_msa overflow, and missing ``msa_selection_digest``.
2. Production ``AF3Adapter.forward`` -> ``_DifferentiableEvoformer._embed_process_msa``:
   - ``fixed``: forward logits & input grads stay invariant across keys for recycles=0,1 while
     dynamic Query/profile changes still propagate non-zero outputs and editable-only grads.
   - ``af3`` (positive control): forward logits & input grads vary across keys on over-budget MSA.
"""
from __future__ import annotations

import dataclasses

from absl import flags as absl_flags
from alphafold3.model import model_config as af3_model_config
from alphafold3.model.network import distogram_head, evoformer as af3_evoformer
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab.contracts import (
    DesignBinding,
    ErrorCode,
    HallucinationLabError,
    PrecisionPolicy,
    SeqRepresentationParams,
)
from hallucination_lab.core import af3_adapter
from hallucination_lab.core.alphabet import AA_ALPHABET_AF3
from hallucination_lab.core.features import FeatureStrategy, make_step_masks
from hallucination_lab.core.inputs import ProblemInputSpec, ProteinChainInput, StateInputSpec, prepare_problem
from hallucination_lab.core.loss import validate_adapter_msa_sampling
from hallucination_lab.core.pytree import pack_atom_features, pack_identity, pack_step_features
from tests.unit.test_feature_strategies import _make_hard_decision, _make_one_hot_binding

_SEQ, _NUM_MSA, _MSA_CROP = "ACDEFG", 4, 12  # Synthetic 6-aa non-biological placeholder.
_EDIT_IDX, _FIXED_IDX = [1, 4], [0, 2, 3, 5]
_REP_P = SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0, msa_query_grad=True, profile_grad=True)


def _synthetic_overbudget_a3m(seq: str = _SEQ, n_hom: int = 9) -> str:
    aa = "ACDEFGHIKLMNPQRSTVWY"
    rows = [">q", seq]
    for i in range(n_hom):
        r = "".join(aa[(i * 3 + j * 5) % 20] if (i + j) % 2 == 0 else ("-" if (i + j) % 5 == 0 else seq[j]) for j in range(len(seq)))
        rows.extend([f">h{i}", r])
    return "\n".join(rows) + "\n"


def _prepare_pair(policy: PrecisionPolicy):
    a3m = _synthetic_overbudget_a3m()

    def _prep(mode: str, seed: int):
        return prepare_problem(ProblemInputSpec(
            states=[StateInputSpec(
                state_id="s0", chains=[ProteinChainInput(chain_id="A", sequence=_SEQ, unpaired_msa=a3m)],
                design_bindings=[DesignBinding(var_id="v0", var_indices=(0, 1), chain_id="A", residue_indices=tuple(_EDIT_IDX))],
                token_buckets=(8,), msa_crop_size=_MSA_CROP, feature_seed=7,
            )],
            design_vars={"v0": 2}, precision_policy=policy, root_seed=seed, msa_sampling=mode, msa_num_msa=_NUM_MSA,
        ))

    # Pick deterministic seed keeping query row in fixed subset so msa_query_grad is active.
    prep_f = next(p for s in range(32) if np.any((p := _prep("fixed", s)).state_statics["s0"].background_msa.is_query_cell))
    prep_a = _prep("af3", 0)
    bg_f = prep_f.state_statics["s0"].background_msa
    assert _NUM_MSA < int(bg_f.source_num_alignments or 0) <= _MSA_CROP and bg_f.num_alignments == _NUM_MSA
    return prep_f, prep_a


def _build_ctx(fs: FeatureStrategy, prep, hd):
    st, topo = prep.state_statics["s0"], prep.topology_maps["s0"]
    am = fs.prepare_atom_map(st, topo, hd, mode="fixed_x")
    return st, topo, make_step_masks(prep.static_masks["s0"], am), am, fs.build_model_identity(st, topo, hd)


def _mini_af3_configs(num_msa: int = _NUM_MSA):
    """Smallest valid AF3 Evoformer + DistogramHead config for fast CPU/GPU sampling checks."""
    evo = af3_evoformer.Evoformer.Config(num_msa=num_msa, msa_channel=8, pair_channel=8, seq_channel=16)
    evo.pairformer.num_layer = evo.msa_stack.num_layer = evo.template.template_stack.num_layer = 1
    evo.pairformer.pair_attention.num_head = evo.pairformer.single_attention.num_head = 2
    evo.pairformer.pair_transition.num_intermediate_factor = evo.pairformer.single_transition.num_intermediate_factor = 1
    evo.msa_stack.msa_attention.num_head = evo.msa_stack.pair_attention.num_head = 2
    evo.msa_stack.outer_product_mean.num_outer_channel = 4
    evo.msa_stack.msa_transition.num_intermediate_factor = evo.msa_stack.pair_transition.num_intermediate_factor = 1
    evo.template.num_channels = 8
    evo.template.template_stack.pair_attention.num_head = 2
    evo.template.template_stack.pair_transition.num_intermediate_factor = 1
    pac = evo.per_atom_conditioning
    pac.per_token_channels, pac.per_atom_channels, pac.per_atom_pair_channels = 16, 8, 4
    pac.atom_transformer.num_blocks = pac.atom_transformer.num_intermediate_factor = 1
    pac.atom_transformer.attention.num_head = 2
    pac.atom_transformer.attention.key_dim = pac.atom_transformer.attention.value_dim = 8
    af3_adapter._set_use_glu_kernel_recursive(evo, False)
    return evo, distogram_head.DistogramHead.Config(num_bins=16), af3_model_config.GlobalConfig(bfloat16="none", flash_attention_implementation="xla")


def _init_mini_adapters(feats_sample, atom_map, identity, policy: PrecisionPolicy):
    """Build fixed & af3 AF3Adapters sharing non-degenerate random weights (no real af3.bin)."""
    if not absl_flags.FLAGS.is_parsed():
        absl_flags.FLAGS(["pytest"], known_only=True)  # Guard tokamax lazy flag read under pytest argv.
    evo, disto, glob = _mini_af3_configs(_NUM_MSA)
    diff0, aux0, meta0 = pack_step_features(feats_sample)

    def _init_fn(d, a, at, idn):
        return af3_adapter._AF3DistogramModule(
            evo_config=evo, disto_config=disto, global_config=glob, num_tokens=meta0.num_tokens,
            recycles=0, recycle_grad_mode="full", msa_query_grad=True, remat_pairformer=False,
            remat_recycle=False, output_dtype=jnp.float32, return_aux_embeddings=False,
            msa_sampling="fixed", name="diffuser",
        )(d, a, at, idn)

    raw = jax.jit(hk.transform(_init_fn).init)(jax.random.PRNGKey(0), diff0, aux0, pack_atom_features(atom_map), pack_identity(identity))
    # Replace AF3 zero-initialized final layers so MSA row choice & query grads have non-zero signal.
    leaves, td = jax.tree_util.tree_flatten(raw)
    params = jax.tree_util.tree_unflatten(td, [
        jax.random.normal(k, x.shape, dtype=x.dtype) * 0.15 if float(jnp.max(jnp.abs(x))) == 0.0 else x
        for k, x in zip(jax.random.split(jax.random.PRNGKey(13), len(leaves)), leaves)
    ])
    loaded = af3_adapter.LoadedAF3Params(
        params=params, scope_count=len(params), tensor_count=len(leaves), dtype_histogram={"float32": len(leaves)},
        identifier_hex="mini_rand_fixed_msa", weights_digest="0" * 64, model_digest="1" * 64, precision_policy=policy,
    )
    out = {}
    for mode in ("fixed", "af3"):
        ad = af3_adapter.AF3Adapter(loaded, num_msa=_NUM_MSA, msa_sampling=mode, remat_pairformer=False, remat_recycle=False)
        ad._evo_cfg, ad._disto_cfg, ad._global_cfg = evo, disto, glob
        out[mode] = ad
    return out["fixed"], out["af3"]


def test_fixed_msa_layout_and_forward_guards() -> None:
    """Verify prep-time check_layout=True padding guard and O(1) AF3Adapter.forward rejections."""
    policy = PrecisionPolicy.fp32_verification()
    prep_f, prep_a = _prepare_pair(policy)
    fs = FeatureStrategy()
    hd = _make_hard_decision(step_index=0, var_seqs={"v0": _SEQ[1] + _SEQ[4]}, state_chain_seqs={"s0": {"A": _SEQ}})
    bind0 = _make_one_hot_binding(state_id="s0", full_protein_seq=_SEQ, dtype=jnp.float32)
    ctx_f, ctx_a = _build_ctx(fs, prep_f, hd), _build_ctx(fs, prep_a, hd)
    f0 = fs.assemble_step_features(*ctx_f, bind0, AA_ALPHABET_AF3, "fixed_x", _REP_P)
    a0 = fs.assemble_step_features(*ctx_a, bind0, AA_ALPHABET_AF3, "fixed_x", _REP_P)

    stub = af3_adapter.LoadedAF3Params(
        params={}, scope_count=0, tensor_count=0, dtype_histogram={},
        identifier_hex="guard_stub", weights_digest="0" * 64, model_digest="1" * 64, precision_policy=policy,
    )
    ad_fixed = af3_adapter.AF3Adapter(stub, num_msa=_NUM_MSA, msa_sampling="fixed")
    ad_af3 = af3_adapter.AF3Adapter(stub, num_msa=_NUM_MSA, msa_sampling="af3")

    # Preparation-time one-time layout scan: valid passes; padding before valid row is rejected.
    assert validate_adapter_msa_sampling(prep_f, ad_fixed, check_layout=True) == "fixed"
    st_f = prep_f.state_statics["s0"]
    gap_mask = np.asarray(st_f.background_msa.msa_mask, dtype=bool).copy()
    gap_mask[0, :] = False
    bad_prep = dataclasses.replace(
        prep_f, state_statics={"s0": dataclasses.replace(st_f, background_msa=dataclasses.replace(st_f.background_msa, msa_mask=gap_mask))}
    )
    with pytest.raises(HallucinationLabError, match="padding rows preceding valid rows") as exc_info:
        validate_adapter_msa_sampling(bad_prep, ad_fixed, check_layout=True)
    diag = exc_info.value.diagnostic
    assert diag.code == ErrorCode.INTEGRITY and diag.field == "model.msa_sampling" and diag.related_ids.get("state_id") == "s0"

    # O(1) AF3Adapter.forward guards: strategy mismatch, bucket != num_msa, missing selection digest.
    for ad, feat, ctx, msg in (
        (ad_af3, f0, ctx_f, "msa_sampling"),
        (ad_fixed, a0, ctx_a, "msa_sampling"),
        (ad_fixed, dataclasses.replace(f0, msa_static_rows=np.zeros((_NUM_MSA + 1, f0.token_bucket), dtype=np.int32), msa_mask=np.ones((_NUM_MSA + 1, f0.token_bucket), dtype=bool), deletion_matrix=np.zeros((_NUM_MSA + 1, f0.token_bucket), dtype=np.float32), is_query_cell=np.zeros((_NUM_MSA + 1, f0.token_bucket), dtype=bool)), ctx_f, "msa_bucket==num_msa"),
        (ad_fixed, dataclasses.replace(f0, msa_selection_digest=None), ctx_f, "msa_selection_digest"),
        (ad_fixed, dataclasses.replace(f0, msa_selection_digest="   "), ctx_f, "msa_selection_digest"),
    ):
        with pytest.raises(ValueError, match=msg):
            ad.forward(feat, ctx[3], ctx[4], recycles=0, rng_key=jax.random.PRNGKey(0))


def test_af3_adapter_fixed_msa_key_recycle_invariance_and_af3_positive_control() -> None:
    """Verify actual AF3Adapter sampling entry: fixed invariance, query grad, and af3 control."""
    policy = PrecisionPolicy.fp32_verification()
    prep_f, prep_a = _prepare_pair(policy)
    fs = FeatureStrategy()
    hd = _make_hard_decision(step_index=0, var_seqs={"v0": _SEQ[1] + _SEQ[4]}, state_chain_seqs={"s0": {"A": _SEQ}})
    bind0 = _make_one_hot_binding(state_id="s0", full_protein_seq=_SEQ, dtype=jnp.float32)
    ctx_f, ctx_a = _build_ctx(fs, prep_f, hd), _build_ctx(fs, prep_a, hd)
    f0 = fs.assemble_step_features(*ctx_f, bind0, AA_ALPHABET_AF3, "fixed_x", _REP_P)
    ad_fixed, ad_af3 = _init_mini_adapters(f0, ctx_f[3], ctx_f[4], policy)

    def _fwd_and_grad(adapter, ctx, seq_arr, recycles: int, key_int: int):
        st, topo, masks, am, ident = ctx
        def _loss(x):
            b = dataclasses.replace(bind0, continuous_seq=x, probs=x, pssm=x, token_seq=x, msa_query_seq=x, profile_seq=x)
            f = fs.assemble_step_features(st, topo, masks, am, ident, b, AA_ALPHABET_AF3, "fixed_x", _REP_P)
            out = adapter.forward(f, am, ident, recycles=recycles, rng_key=jax.random.PRNGKey(key_int))
            return jnp.mean(out.distogram.logits ** 2), out.distogram.logits
        (_, logits), grad = jax.value_and_grad(_loss, has_aux=True)(seq_arr)
        return np.asarray(logits), np.asarray(grad)

    x0, lg_r0 = bind0.continuous_seq, None
    for rec in (0, 1):
        lg_f1, g_f1 = _fwd_and_grad(ad_fixed, ctx_f, x0, rec, 101)
        lg_f2, g_f2 = _fwd_and_grad(ad_fixed, ctx_f, x0, rec, 202)
        if rec == 0:
            lg_r0 = lg_f1
        np.testing.assert_allclose(lg_f1, lg_f2, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(g_f1, g_f2, atol=1e-5, rtol=1e-5)
        assert float(np.linalg.norm(g_f1[_EDIT_IDX])) > 1e-4 and float(np.max(np.abs(g_f1[_FIXED_IDX]))) == 0.0

        lg_a1, g_a1 = _fwd_and_grad(ad_af3, ctx_a, x0, rec, 101)
        lg_a2, g_a2 = _fwd_and_grad(ad_af3, ctx_a, x0, rec, 202)
        assert float(np.max(np.abs(lg_a1 - lg_a2))) > 1e-3 and float(np.max(np.abs(g_a1 - g_a2))) > 1e-4

    # Dynamic Query/profile path stays active under fixed mode without spurious recompile.
    lg_shift, _ = _fwd_and_grad(ad_fixed, ctx_f, jnp.roll(x0, shift=1, axis=-1), 0, 101)
    assert lg_r0 is not None and float(np.max(np.abs(lg_shift - lg_r0))) > 1e-3 and ad_fixed.compile_key_count == 2
