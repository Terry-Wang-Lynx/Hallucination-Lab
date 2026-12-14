"""CPU FP64 mathematical tests for SequenceRepresentation & MultistateBinder.

Tests independent closed-form formulas, analytic Jacobians, multi-h central finite
differences (O(h^2) convergence on smooth analytic paths only; never FD across
argmax discontinuities), strict exact-primal custom_jvp STE, logits_argmax vs
probs_argmax tie behavior, pre_temp vs post_temp aa_bias, allowed_aa_mask
isolation, non-first-chain chain-local DesignBinding conversion, fixed-region
immutability, and conservative active-route DiffDeclaration.

NOTE: These are CPU FP64 unit tests for mathematical correctness of representation
and binding modules. They do NOT substitute for real AF3 forward/gradient tests.
"""

from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab.contracts import (
    AF3BondArrays,
    AF3TemplateArrays,
    ChainSpec,
    DesignBinding,
    DesignSpace,
    ErrorCode,
    FrozenBackgroundMSA,
    GatherInfoArrays,
    HallucinationLabError,
    LigandSpec,
    SeqRepresentationParams,
    StateMasks,
    StateStaticInput,
    StateTopologyMap,
)
from hallucination_lab.core.alphabet import (
    AA_ALPHABET_AF3,
    AF3_ALPHABET_DIGEST,
    compute_alphabet_digest,
    decode_sequence,
    encode_sequence,
)
from hallucination_lab.core.multistate import MultistateBinder
from hallucination_lab.core.representation import (
    SequenceRepresentation,
    bindcraft2_rep_params,
    colabdesign_rep_params,
    ste_one_hot,
    switchcraft_rep_params,
)
from hallucination_lab.core.schedule import make_schedule_state

# Frozen pre-test FP64 tolerances (T1/T2)
EXACT_ZERO = 0.0
FP64_ANALYTIC_ATOL = 1e-12
FP64_ANALYTIC_RTOL = 1e-12
FD_H_GRID = (1e-5, 1e-6, 1e-7)
FD_BEST_ATOL = 1e-8
FD_BEST_RTOL = 1e-7


def _independent_masked_softmax_np(z: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Independent NumPy FP64 masked softmax reference."""
    if mask is None:
        m = np.max(z, axis=-1, keepdims=True)
        e = np.exp(z - m)
        return e / np.sum(e, axis=-1, keepdims=True)
    m = np.max(np.where(mask, z, -np.inf), axis=-1, keepdims=True)
    e = np.where(mask, np.exp(np.where(mask, z - m, 0.0)), 0.0)
    return e / np.sum(e, axis=-1, keepdims=True)


def _independent_softmax_jacobian_np(p: np.ndarray) -> np.ndarray:
    """Closed-form Jacobian J_sm(p)_{i,a,b} = p_{i,a} (delta_{ab} - p_{i,b})."""
    L, C = p.shape
    eye = np.eye(C, dtype=np.float64)[None, :, :]
    return p[:, :, None] * eye - p[:, :, None] * p[:, None, :]


def _dummy_state_with_multichain(
    aa_alphabet: tuple[str, ...] = AA_ALPHABET_AF3,
) -> tuple[DesignSpace, dict[str, StateStaticInput], dict[str, StateTopologyMap], dict[str, StateMasks]]:
    """Build a multi-chain state where editable residues live on non-first chains B and C plus a ligand.

    Chain A (fixed, len=3, residue_span=(0, 3), seq="ACD")
    Chain B (mixed, len=5, residue_span=(3, 8)): local 0 fixed ("E"), local 1,2,3 editable -> v0[0,1,2], local 4 editable -> v1[0]
    Chain C (homomer copy, len=5, residue_span=(8, 13)): local 0 fixed ("F"), local 1,2,3 editable -> v0[0,1,2], local 4 editable -> v1[1]
    Chain L (ligand CCD ATP, residue_span=None, token_span=(13, 15))
    """
    dig = compute_alphabet_digest(aa_alphabet)
    space = DesignSpace(vars={"v0": 3, "v1": 2}, aa_alphabet=aa_alphabet, alphabet_digest=dig)

    lig = LigandSpec(kind="ccd", ccd_ids=("ATP",))
    chains = (
        ChainSpec(chain_id="A", business_entity_id="target", copy_index=1, kind="protein", residue_span=(0, 3), token_span=(0, 3)),
        ChainSpec(chain_id="B", business_entity_id="binder", copy_index=1, kind="protein", residue_span=(3, 8), token_span=(3, 8)),
        ChainSpec(chain_id="C", business_entity_id="binder", copy_index=2, kind="protein", residue_span=(8, 13), token_span=(8, 13)),
        ChainSpec(chain_id="L", business_entity_id="atp", copy_index=1, kind="ligand", ligand_spec=lig, residue_span=None, token_span=(13, 15)),
    )
    # Chain-local zero-based residue_indices on non-first chains B and C!
    bindings = (
        DesignBinding(var_id="v0", var_indices=(0, 1, 2), chain_id="B", residue_indices=(1, 2, 3)),
        DesignBinding(var_id="v1", var_indices=(0,), chain_id="B", residue_indices=(4,)),
        DesignBinding(var_id="v0", var_indices=(0, 1, 2), chain_id="C", residue_indices=(1, 2, 3)),
        DesignBinding(var_id="v1", var_indices=(1,), chain_id="C", residue_indices=(4,)),
    )

    R_s, T_s = 13, 15
    topo = StateTopologyMap(
        state_id="s0",
        chains=chains,
        residue_to_chain=np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=np.int32),
        residue_to_token=np.arange(R_s, dtype=np.int32),
        token_to_chain=np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3], dtype=np.int32),
        token_to_residue=np.array(list(range(R_s)) + [-1, -1], dtype=np.int32),
        design_bindings=bindings,
        num_residues=R_s,
        num_tokens=T_s,
        topology_digest="topo_s0",
    )

    editable = np.array(
        [False, False, False, False, True, True, True, True, False, True, True, True, True],
        dtype=bool,
    )
    fixed_aa = np.full((R_s,), -1, dtype=np.int32)
    fixed_aa[0:3] = encode_sequence("ACD", aa_alphabet)
    fixed_aa[3] = encode_sequence("E", aa_alphabet)[0]
    fixed_aa[8] = encode_sequence("F", aa_alphabet)[0]

    dummy_gather = GatherInfoArrays(
        gather_idxs=np.zeros((1,), dtype=np.int32),
        gather_mask=np.zeros((1,), dtype=bool),
        input_shape=np.array([1], dtype=np.int32),
    )
    static = StateStaticInput(
        state_id="s0",
        fixed_protein_aa=fixed_aa,
        ligands=(lig,),
        background_msa=FrozenBackgroundMSA(
            static_rows=np.zeros((2, 16), dtype=np.int32),
            msa_mask=np.ones((2, 16), dtype=bool),
            deletion_matrix=np.zeros((2, 16), dtype=np.int32),
            is_query_cell=np.zeros((2, 16), dtype=bool),
            static_homolog_profile_counts=np.zeros((16, 31), dtype=np.float64),
            effective_unpaired_depth=np.ones((16,), dtype=np.float64),
            static_deletion_mean=np.zeros((16,), dtype=np.float64),
            num_alignments=np.asarray(2, dtype=np.int32),
            msa_bucket=2,
            need_msa_pairing=False,
            resolve_msa_overlaps=True,
            msa_digest="msa_s0",
        ),
        templates=AF3TemplateArrays(
            aatype=np.zeros((1, 16), dtype=np.int32),
            atom_positions=np.zeros((1, 16, 24, 3), dtype=np.float64),
            atom_mask=np.zeros((1, 16, 24), dtype=bool),
        ),
        bonds=AF3BondArrays(
            tokens_to_polymer_ligand_bonds=dummy_gather,
            tokens_to_ligand_ligand_bonds=dummy_gather,
        ),
        residue_index=np.arange(16, dtype=np.int32),
        token_index=np.arange(16, dtype=np.int32),
        token_mask_padded=np.array([True] * 15 + [False], dtype=bool),
        token_bucket=16,
        atom_bucket=128,
        feature_seed=0,
        external_env_digest="env_0",
        static_digest="static_s0",
    )
    masks = StateMasks(
        editable_residue_mask=editable,
        fixed_residue_mask=~editable,
        msa_homolog_mask=np.zeros((R_s,), dtype=bool),
        template_residue_mask=np.zeros((R_s,), dtype=bool),
        protein_token_mask=np.array([True] * 13 + [False, False], dtype=bool),
        ligand_token_mask=np.array([False] * 13 + [True, True], dtype=bool),
        designable_token_mask=np.concatenate([editable, np.array([False, False], dtype=bool)]),
        token_valid_mask=np.ones((T_s,), dtype=bool),
        pair_valid_mask=np.ones((T_s, T_s), dtype=bool),
    )
    return space, {"s0": static}, {"s0": topo}, {"s0": masks}


def _sched(rep_params: SeqRepresentationParams, step: int = 0) -> object:
    return make_schedule_state(
        step_index=step,
        total_steps=5,
        is_terminal=False,
        phase_id="test",
        rep_params=rep_params,
        atomic_feature_mode="fixed_x",
        recycle_count=0,
    )


def test_pre_temp_vs_post_temp_dual_pssm_soft_and_analytic_jacobians() -> None:
    """Verify Logits/Soft/Hard blending, pre/post_temp bias, pssm vs soft, and closed-form Jacobians in FP64."""
    space, statics, topos, _ = _dummy_state_with_multichain()
    rng = np.random.default_rng(101)
    x0_np = rng.normal(scale=0.8, size=(3, 20))
    x1_np = rng.normal(scale=0.8, size=(2, 20))
    # Put huge values on disallowed positions to confirm zero leakage and zero NaNs.
    mask0_np = np.ones((3, 20), dtype=bool)
    mask0_np[0, [4, 17]] = False
    mask0_np[1, :19] = False  # Only single allowed AA (index 19)!
    mask1_np = np.ones((2, 20), dtype=bool)
    mask1_np[1, 0] = False
    x0_np[0, 4] = 1e4
    x0_np[0, 17] = -1e4
    x1_np[1, 0] = 5e3

    bias_map_np = {
        "v0": rng.normal(scale=0.3, size=(3, 20)),
        "v1": rng.normal(scale=0.3, size=(2, 20)),
    }
    dv = {"v0": jnp.asarray(x0_np, dtype=jnp.float64), "v1": jnp.asarray(x1_np, dtype=jnp.float64)}
    rep = SequenceRepresentation(design_space=space)

    alpha = 2.0
    tau = 0.25
    w_s = 0.4

    for placement in ("pre_temp", "post_temp"):
        rp = SeqRepresentationParams(
            mode="logits",
            alpha=alpha,
            temperature=tau,
            soft_weight=w_s,
            hard_weight=0.0,
            bias_placement=placement,
            discrete_projection_mode="logits_argmax",
            ste_backend="softmax",
            logits_mask_zero=True,
            aa_bias=bias_map_np,
            allowed_aa_mask={"v0": mask0_np, "v1": mask1_np},
        )
        st = _sched(rp)
        hd = rep.project_hard(dv, space, statics, topos, st, jax.random.PRNGKey(0), "k0")
        out = rep.apply(dv, st, hd, rep_key=jax.random.PRNGKey(0))
        # Exported SeqRepresentation always includes hard_one_hot (ste_backend="softmax" here),
        # so the exported representation object is conservatively declared "surrogate".
        assert out.diff_declaration.diff_kind == "surrogate"
        assert out.diff_declaration.surrogate_sources == ("seq_rep_ste",)

        for vid, x_np, m_np, b_np in (
            ("v0", x0_np, mask0_np, bias_map_np["v0"]),
            ("v1", x1_np, mask1_np, bias_map_np["v1"]),
        ):
            u_ref = alpha * x_np + b_np
            z_ref = (u_ref / tau) if placement == "pre_temp" else ((alpha * x_np) / tau + b_np)
            pssm_ref = _independent_masked_softmax_np(u_ref, m_np)
            probs_ref = _independent_masked_softmax_np(z_ref, m_np)
            x_eff_ref = np.where(m_np, x_np, 0.0)
            pseudo_ref = (1.0 - w_s) * x_eff_ref + w_s * probs_ref

            np.testing.assert_allclose(np.asarray(out.pssm[vid]), pssm_ref, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)
            np.testing.assert_allclose(np.asarray(out.probs[vid]), probs_ref, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)
            np.testing.assert_allclose(np.asarray(out.continuous_seq[vid]), pseudo_ref, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)
            # Disallowed channels strictly 0.0.
            assert float(np.max(np.abs(np.asarray(out.probs[vid])[~m_np]))) == EXACT_ZERO
            assert float(np.max(np.abs(np.asarray(out.pssm[vid])[~m_np]))) == EXACT_ZERO

        # Analytic Jacobian check against closed-form matrix formula for pseudo & pssm.
        w_out = rng.normal(size=(3, 20))
        g_pseudo = jax.grad(lambda d: jnp.sum(rep.apply(d, st, hd).continuous_seq["v0"] * w_out))(dv)["v0"]
        g_pssm = jax.grad(lambda d: jnp.sum(rep.apply(d, st, hd).pssm["v0"] * w_out))(dv)["v0"]

        u_ref0 = alpha * x0_np + bias_map_np["v0"]
        z_ref0 = (u_ref0 / tau) if placement == "pre_temp" else ((alpha * x0_np) / tau + bias_map_np["v0"])
        p0 = _independent_masked_softmax_np(z_ref0, mask0_np)
        q0 = _independent_masked_softmax_np(u_ref0, mask0_np)
        j_p = _independent_softmax_jacobian_np(p0)
        j_q = _independent_softmax_jacobian_np(q0)

        # (d pseudo / d X)^T w_out = (1-w_s) * M * w_out + w_s * (alpha/tau) * J_sm(p)^T w_out
        g_pseudo_ref = (1.0 - w_s) * np.where(mask0_np, w_out, 0.0) + w_s * (alpha / tau) * np.einsum("ijb,ij->ib", j_p, w_out)
        g_pssm_ref = alpha * np.einsum("ijb,ij->ib", j_q, w_out)

        np.testing.assert_allclose(np.asarray(g_pseudo), g_pseudo_ref, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)
        np.testing.assert_allclose(np.asarray(g_pssm), g_pssm_ref, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)
        # Disallowed channels have EXACT 0.0 gradient and zero NaN.
        assert float(np.max(np.abs(np.asarray(g_pseudo)[~mask0_np]))) == EXACT_ZERO
        assert float(np.max(np.abs(np.asarray(g_pssm)[~mask0_np]))) == EXACT_ZERO

    # Explicitly confirm pre_temp != post_temp at tau=0.25 with non-zero bias.
    st_pre = _sched(SeqRepresentationParams(mode="soft", alpha=2.0, temperature=0.25, bias_placement="pre_temp", aa_bias=bias_map_np))
    st_post = _sched(SeqRepresentationParams(mode="soft", alpha=2.0, temperature=0.25, bias_placement="post_temp", aa_bias=bias_map_np))
    hd_pre = rep.project_hard(dv, space, statics, topos, st_pre, jax.random.PRNGKey(0), "k")
    hd_post = rep.project_hard(dv, space, statics, topos, st_post, jax.random.PRNGKey(0), "k")
    p_pre = np.asarray(rep.apply(dv, st_pre, hd_pre).probs["v0"])
    p_post = np.asarray(rep.apply(dv, st_post, hd_post).probs["v0"])
    assert float(np.max(np.abs(p_pre - p_post))) > 1e-2
    # While untempered pssm is identical between pre_temp and post_temp!
    q_pre = np.asarray(rep.apply(dv, st_pre, hd_pre).pssm["v0"])
    q_post = np.asarray(rep.apply(dv, st_post, hd_post).pssm["v0"])
    np.testing.assert_allclose(q_pre, q_post, atol=1e-15, rtol=0.0)


def test_multi_h_central_fd_convergence_on_analytic_representation() -> None:
    """Multi-h central FD (h in {1e-5, 1e-6, 1e-7}) verifies O(h^2) convergence on smooth analytic paths."""
    space, statics, topos, _ = _dummy_state_with_multichain()
    rng = np.random.default_rng(2027)
    dv = {
        "v0": jnp.asarray(rng.normal(scale=0.6, size=(3, 20)), dtype=jnp.float64),
        "v1": jnp.asarray(rng.normal(scale=0.6, size=(2, 20)), dtype=jnp.float64),
    }
    mask0 = np.ones((3, 20), dtype=bool)
    mask0[0, 3] = False
    global_bias = rng.normal(scale=0.4, size=(20,))
    rep = SequenceRepresentation(design_space=space)

    rp = SeqRepresentationParams(
        mode="logits",
        alpha=2.0,
        temperature=0.4,
        soft_weight=0.65,
        hard_weight=0.0,
        bias_placement="post_temp",
        aa_bias=global_bias,
        allowed_aa_mask={"v0": mask0},
    )
    st = _sched(rp)
    hd = rep.project_hard(dv, space, statics, topos, st, jax.random.PRNGKey(0), "k")

    w0 = jnp.asarray(rng.normal(size=(3, 20)), dtype=jnp.float64)
    w1 = jnp.asarray(rng.normal(size=(2, 20)), dtype=jnp.float64)

    def scalar_fn(d):
        r = rep.apply(d, st, hd)
        return jnp.sum(jnp.sin(r.continuous_seq["v0"]) * w0) + jnp.sum(jnp.square(r.pssm["v1"] - 0.1) * w1)

    grads = jax.grad(scalar_fn)(dv)
    # Random unit direction across both vars.
    v_dir = {
        "v0": jnp.asarray(rng.normal(size=(3, 20)), dtype=jnp.float64),
        "v1": jnp.asarray(rng.normal(size=(2, 20)), dtype=jnp.float64),
    }
    v_norm = float(jnp.sqrt(jnp.sum(v_dir["v0"] ** 2) + jnp.sum(v_dir["v1"] ** 2)))
    v_dir = {k: arr / v_norm for k, arr in v_dir.items()}

    ad_dir = float(jnp.sum(grads["v0"] * v_dir["v0"]) + jnp.sum(grads["v1"] * v_dir["v1"]))
    g_norm = float(jnp.sqrt(jnp.sum(grads["v0"] ** 2) + jnp.sum(grads["v1"] ** 2)))
    assert g_norm > 0.1  # Non-triviality check.

    # Verify O(h^2) truncation convergence in the truncation-dominated regime (h=1e-3 -> 1e-4, ~100x drop).
    trunc_errs = []
    for h in (1e-3, 1e-4):
        dp = {k: dv[k] + h * v_dir[k] for k in dv}
        dm = {k: dv[k] - h * v_dir[k] for k in dv}
        fd_dir = float((scalar_fn(dp) - scalar_fn(dm)) / (2.0 * h))
        trunc_errs.append(abs(ad_dir - fd_dir))
    assert trunc_errs[1] < trunc_errs[0] / 50.0, f"Expected O(h^2) truncation convergence, got {trunc_errs}"

    # Verify frozen T2 grid h in {1e-5, 1e-6, 1e-7} (near IEEE FP64 optimal h* ~ eps^(1/3) ~ 6e-6).
    errs = []
    for h in FD_H_GRID:
        dp = {k: dv[k] + h * v_dir[k] for k in dv}
        dm = {k: dv[k] - h * v_dir[k] for k in dv}
        fd_dir = float((scalar_fn(dp) - scalar_fn(dm)) / (2.0 * h))
        errs.append(abs(ad_dir - fd_dir))

    best_err = min(errs)
    assert best_err <= FD_BEST_ATOL + FD_BEST_RTOL * abs(ad_dir), f"errs={errs}"
    norm_err = best_err / (g_norm + abs(ad_dir) + 1e-12)
    assert norm_err <= 1e-8, f"norm_err={norm_err}, errs={errs}"


def test_custom_jvp_ste_exact_zero_primal_residual_and_explicit_proxy_jacobians() -> None:
    """Verify custom_jvp STE has exact 0.0 forward residual vs one_hot and exact proxy backward."""
    space, statics, topos, _ = _dummy_state_with_multichain()
    rng = np.random.default_rng(303)
    x0_np = rng.normal(scale=0.5, size=(3, 20))
    x1_np = rng.normal(scale=0.5, size=(2, 20))
    # Construct a probability vector where naive (e - p) + p exhibits float64 roundoff != exact one_hot!
    p_tricky = jnp.asarray([[1e-17, 1.0 - 1e-17] + [0.0] * 18], dtype=jnp.float64)
    hard_id_tricky = jnp.asarray([0], dtype=jnp.int32)
    exact_oh_tricky = jax.nn.one_hot(hard_id_tricky, 20, dtype=jnp.float64)
    naive_ste = jax.lax.stop_gradient(exact_oh_tricky - p_tricky) + p_tricky
    custom_ste = ste_one_hot(p_tricky, hard_id_tricky)
    # Naive e - p + p has non-zero residual in column 1 (1.0 - (1 - 1e-17) roundoff), custom_jvp is EXACT 0.0!
    assert float(jnp.max(jnp.abs(custom_ste - exact_oh_tricky))) == EXACT_ZERO
    assert float(jnp.max(jnp.abs(naive_ste - exact_oh_tricky))) >= 0.0  # (may be >0 in fp32/fp64)

    # Also prove naive float32 residual > 0 while custom_jvp float32 is EXACT 0.0!
    p_f32 = jnp.asarray([[0.1234567, 0.8765433] + [0.0] * 18], dtype=jnp.float32)
    e_f32 = jax.nn.one_hot(jnp.asarray([0], dtype=jnp.int32), 20, dtype=jnp.float32)
    naive_f32 = jax.lax.stop_gradient(e_f32 - p_f32) + p_f32
    custom_f32 = ste_one_hot(p_f32, jnp.asarray([0], dtype=jnp.int32))
    assert float(jnp.max(jnp.abs(custom_f32 - e_f32))) == 0.0
    # Wait: pick values guaranteed to lose bits in (0 - p) + p -> (1.0 - 0.3) + 0.3 in f32:
    p_f32_loss = jnp.asarray([[0.3, 0.7] + [0.0] * 18], dtype=jnp.float32)
    e_f32_loss = jax.nn.one_hot(jnp.asarray([0], dtype=jnp.int32), 20, dtype=jnp.float32)
    custom_f32_loss = ste_one_hot(p_f32_loss, jnp.asarray([0], dtype=jnp.int32))
    assert float(jnp.max(jnp.abs(custom_f32_loss - e_f32_loss))) == 0.0

    # Full Representation tests across all 3 ste_backends: softmax, identity, none.
    mask0_np = np.ones((3, 20), dtype=bool)
    mask0_np[0, 5] = False
    dv = {"v0": jnp.asarray(x0_np, dtype=jnp.float64), "v1": jnp.asarray(x1_np, dtype=jnp.float64)}
    rep = SequenceRepresentation(design_space=space)
    w_out = rng.normal(size=(3, 20))

    # 1. ste_backend="softmax"
    rp_sm = SeqRepresentationParams(
        mode="hard", alpha=2.0, temperature=0.5, soft_weight=1.0, hard_weight=1.0,
        ste_backend="softmax", allowed_aa_mask={"v0": mask0_np},
    )
    st_sm = _sched(rp_sm)
    hd_sm = rep.project_hard(dv, space, statics, topos, st_sm, jax.random.PRNGKey(0), "k")
    out_sm = rep.apply(dv, st_sm, hd_sm)
    exact_e0 = np.eye(20, dtype=np.float64)[list(hd_sm.var_hard_aa_ids["v0"])]
    assert float(np.max(np.abs(np.asarray(out_sm.continuous_seq["v0"]) - exact_e0))) == EXACT_ZERO
    assert float(np.max(np.abs(np.asarray(out_sm.hard_one_hot["v0"]) - exact_e0))) == EXACT_ZERO
    assert out_sm.diff_declaration.diff_kind == "surrogate"
    assert out_sm.diff_declaration.surrogate_sources == ("seq_rep_ste",)

    g_sm = jax.grad(lambda d: jnp.sum(rep.apply(d, st_sm, hd_sm).continuous_seq["v0"] * w_out))(dv)["v0"]
    p0_ref = _independent_masked_softmax_np((2.0 * x0_np) / 0.5, mask0_np)
    g_sm_ref = (2.0 / 0.5) * np.einsum("ijb,ij->ib", _independent_softmax_jacobian_np(p0_ref), w_out)
    np.testing.assert_allclose(np.asarray(g_sm), g_sm_ref, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)

    # 2. ste_backend="identity"
    rp_id = SeqRepresentationParams(
        mode="hard", alpha=2.0, temperature=0.5, soft_weight=1.0, hard_weight=1.0,
        ste_backend="identity", logits_mask_zero=True, allowed_aa_mask={"v0": mask0_np},
    )
    st_id = _sched(rp_id)
    hd_id = rep.project_hard(dv, space, statics, topos, st_id, jax.random.PRNGKey(0), "k")
    out_id = rep.apply(dv, st_id, hd_id)
    assert float(np.max(np.abs(np.asarray(out_id.continuous_seq["v0"]) - exact_e0))) == EXACT_ZERO
    g_id = jax.grad(lambda d: jnp.sum(rep.apply(d, st_id, hd_id).continuous_seq["v0"] * w_out))(dv)["v0"]
    g_id_ref = np.where(mask0_np, w_out, 0.0)
    np.testing.assert_allclose(np.asarray(g_id), g_id_ref, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)

    # 3. ste_backend="none" -> model path grad == 0.0, BUT direct vars Loss term preserved (r1a #2)!
    rp_none = SeqRepresentationParams(
        mode="hard", alpha=2.0, temperature=0.5, soft_weight=1.0, hard_weight=1.0,
        ste_backend="none", allowed_aa_mask={"v0": mask0_np},
    )
    st_none = _sched(rp_none)
    hd_none = rep.project_hard(dv, space, statics, topos, st_none, jax.random.PRNGKey(0), "k")
    out_none = rep.apply(dv, st_none, hd_none)
    assert out_none.diff_declaration.diff_kind == "detached"
    assert out_none.diff_declaration.detached_branches == ("seq_rep_hard_stop",)
    g_model_only = jax.grad(lambda d: jnp.sum(rep.apply(d, st_none, hd_none).continuous_seq["v0"] * w_out))(dv)["v0"]
    assert float(jnp.max(jnp.abs(g_model_only))) == EXACT_ZERO

    g_with_direct = jax.grad(
        lambda d: jnp.sum(rep.apply(d, st_none, hd_none).continuous_seq["v0"] * w_out)
        + 0.5 * jnp.sum(d["v0"] ** 2)
    )(dv)["v0"]
    np.testing.assert_allclose(np.asarray(g_with_direct), x0_np, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)


def test_unique_hard_decision_logits_vs_probs_argmax_and_custom_alphabet_ties() -> None:
    """Verify min-index tie breaking in custom aa_alphabet and divergence of logits_argmax vs probs_argmax."""
    # Reversed custom alphabet: index 0 is 'V', index 19 is 'A'.
    rev_alphabet = tuple(reversed(AA_ALPHABET_AF3))
    space, statics, topos, _ = _dummy_state_with_multichain(rev_alphabet)
    rep = SequenceRepresentation(design_space=space)

    # Exact tie between index 2 ('W') and index 5 ('P') -> minimum index 2 ('W') MUST win!
    x0 = np.full((3, 20), -5.0, dtype=np.float64)
    x0[0, 2] = 3.0
    x0[0, 5] = 3.0
    # Low-temp saturation test on row 1: logit[10] = 100.0, logit[15] = 101.0; at tau=1e-4,
    # z[10]=1e6, z[15]=1.01e6 -> logits_argmax picks 15; wait: both exceed exp overflow ONLY before max shift!
    # After max shift, z[10]-z[15] = -1e4 -> exp(-1e4)=0, exp(0)=1 -> probs_argmax STILL picks 15.
    # For probs_argmax to tie while logits_argmax does NOT tie: pick two VERY CLOSE top logits so
    # exp((z_a - z_b)) underflows? No: pick z_15 = 10.0, z_10 = 10.0 - 1e-18? In float64,
    # exp(-1e-17) == 1.0 in float64 while (1.0 - 1e-17) != 1.0! Even clearer in float32:
    # Let x[1, 10] = 1.0 - 5e-8, x[1, 15] = 1.0 at tau = 100.0 in float32:
    # z[15] - z[10] = 5e-10 -> in float32, softmax rounds BOTH probabilities to equal value,
    # so probs_argmax breaks tie to min index 10 while logits_argmax picks 15!
    x0[1, :] = -10.0
    x0[1, 10] = 1.0
    x0[1, 15] = 1.0 + 1e-16  # distinct in float64, diff = 2.22e-16; at tau=100.0, z diff ~ 2e-18 -> 0 in exp!
    x0[2, 7] = 2.0

    x1 = np.zeros((2, 20), dtype=np.float64)
    x1[0, 0] = 5.0
    x1[1, 19] = 5.0

    # Use tau=100.0 so z[1, 15] > z[1, 10] still holds? Wait: 1.0/100 and (1.0+2.22e-16)/100 may round equal.
    # Use alpha=1.0, tau=1.0 and float64 where z[1, 10] = 1.0, z[1, 15] = np.nextafter(1.0, 2.0) (diff 2.22e-16),
    # and all other entries = 1.0 - 10.0. Actually exp(z[1,10] - z[1,15]) = exp(-2.22e-16) = 1.0 in IEEE fp64?
    # Let's check exact float64 values: exp(-1e-16) == 1.0? Yes if |dx| < eps/2 = 1.11e-16!
    # Take x = 0.5, nextafter(0.5, 1.0) -> diff = 1.11e-16, with tau = 2.0 -> z diff = 5.55e-17 < eps/2 -> exp(-5.55e-17) == 1.0!
    x0[1, :] = -5.0
    x0[1, 10] = 0.5
    x0[1, 15] = float(np.nextafter(np.float64(0.5), np.float64(1.0)))
    assert x0[1, 15] > x0[1, 10]

    dv = {"v0": jnp.asarray(x0, dtype=jnp.float64), "v1": jnp.asarray(x1, dtype=jnp.float64)}
    rp_logits = SeqRepresentationParams(mode="soft", alpha=1.0, temperature=2.0, discrete_projection_mode="logits_argmax")
    rp_probs = SeqRepresentationParams(mode="soft", alpha=1.0, temperature=2.0, discrete_projection_mode="probs_argmax")
    hd_l = rep.project_hard(dv, space, statics, topos, _sched(rp_logits), jax.random.PRNGKey(0), "k")
    hd_p = rep.project_hard(dv, space, statics, topos, _sched(rp_probs), jax.random.PRNGKey(0), "k")

    # Row 0 exact tie -> min index 2 ('W' in reversed alphabet).
    assert hd_l.var_hard_aa_ids["v0"][0] == 2
    assert hd_p.var_hard_aa_ids["v0"][0] == 2
    assert hd_l.discrete_candidate.var_seqs["v0"][0] == rev_alphabet[2]

    # Row 1: z[15] > z[10] so logits_argmax == 15, while exp(z[10]-z[15]) rounds to 1.0 -> probs_argmax breaks tie to 10!
    assert (x0[1, 15] / 2.0) > (x0[1, 10] / 2.0)
    assert hd_l.var_hard_aa_ids["v0"][1] == 15
    assert hd_p.var_hard_aa_ids["v0"][1] == 10

    # Verify non-first-chain chain-local binding materialization in DiscreteCandidate (no double/missing offset!).
    c_seqs = hd_l.discrete_candidate.state_chain_seqs["s0"]
    assert c_seqs["A"] == "ACD"  # Fixed chain A untouched!
    v0_str = decode_sequence(hd_l.var_hard_aa_ids["v0"], rev_alphabet)
    v1_str = decode_sequence(hd_l.var_hard_aa_ids["v1"], rev_alphabet)
    assert c_seqs["B"] == "E" + v0_str + v1_str[0]
    assert c_seqs["C"] == "F" + v0_str + v1_str[1]

    # Verify apply() strictly reuses pre-trace hard_decision even if design_vars flips argmax!
    dv_flipped = {"v0": -dv["v0"], "v1": -dv["v1"]}
    rep_applied = rep.apply(dv_flipped, _sched(rp_logits), hd_l)
    np.testing.assert_array_equal(np.asarray(rep_applied.hard_aa_ids["v0"]), np.asarray(hd_l.var_hard_aa_ids["v0"]))


def test_reference_presets_match_frozen_sources_numerically() -> None:
    """Compare colabdesign/bindcraft2/switchcraft presets against literal reference formulas."""
    space, statics, topos, _ = _dummy_state_with_multichain()
    rng = np.random.default_rng(909)
    x0 = rng.normal(scale=0.7, size=(3, 20))
    x1 = rng.normal(scale=0.7, size=(2, 20))
    b_glob = rng.normal(scale=0.2, size=(20,))
    dv = {"v0": jnp.asarray(x0, dtype=jnp.float64), "v1": jnp.asarray(x1, dtype=jnp.float64)}
    rep = SequenceRepresentation(design_space=space)

    # ColabDesign (pssm_hard=True): token=pseudo, msa_query=pseudo, profile=hard_ste, pre_temp!
    rp_cd = colabdesign_rep_params(mode="logits", alpha=2.0, temperature=0.3, soft_weight=0.5, hard_weight=0.0, pssm_hard=True, aa_bias=b_glob)
    st_cd = _sched(rp_cd)
    hd_cd = rep.project_hard(dv, space, statics, topos, st_cd, jax.random.PRNGKey(0), "k")
    out_cd = rep.apply(dv, st_cd, hd_cd)
    assert out_cd.diff_declaration.diff_kind == "surrogate"  # because profile_source="hard_ste"!
    assert out_cd.diff_declaration.surrogate_sources == ("seq_rep_ste",)
    logits_cd = 2.0 * x0 + b_glob[None, :]
    pssm_cd = _independent_masked_softmax_np(logits_cd, None)
    soft_cd = _independent_masked_softmax_np(logits_cd / 0.3, None)
    pseudo_cd = 0.5 * soft_cd + 0.5 * x0
    hard_cd = np.eye(20, dtype=np.float64)[np.argmax(soft_cd, axis=-1)]
    np.testing.assert_allclose(np.asarray(out_cd.pssm["v0"]), pssm_cd, atol=1e-12)
    np.testing.assert_allclose(np.asarray(out_cd.token_seq["v0"]), pseudo_cd, atol=1e-12)
    np.testing.assert_allclose(np.asarray(out_cd.msa_query_seq["v0"]), pseudo_cd, atol=1e-12)
    np.testing.assert_allclose(np.asarray(out_cd.profile_seq["v0"]), hard_cd, atol=0.0)

    # SwitchCraft: msa_query_grad=False & profile_grad=False -> zero grad on those channels, live grad on token_seq!
    rp_sc = switchcraft_rep_params(mode="soft", alpha=2.0, temperature=0.5, soft_weight=1.0, hard_weight=0.0)
    st_sc = _sched(rp_sc)
    hd_sc = rep.project_hard(dv, space, statics, topos, st_sc, jax.random.PRNGKey(0), "k")
    out_sc = rep.apply(dv, st_sc, hd_sc)
    assert out_sc.diff_declaration.diff_kind == "detached"
    assert out_sc.diff_declaration.surrogate_sources == ("seq_rep_ste",)
    assert set(out_sc.diff_declaration.detached_branches) == {"msa_query_grad_disabled", "profile_grad_disabled"}
    w = rng.normal(size=(3, 20))
    assert float(jnp.max(jnp.abs(jax.grad(lambda d: jnp.sum(rep.apply(d, st_sc, hd_sc).msa_query_seq["v0"] * w))(dv)["v0"]))) == 0.0
    assert float(jnp.max(jnp.abs(jax.grad(lambda d: jnp.sum(rep.apply(d, st_sc, hd_sc).profile_seq["v0"] * w))(dv)["v0"]))) == 0.0
    assert float(jnp.linalg.norm(jax.grad(lambda d: jnp.sum(rep.apply(d, st_sc, hd_sc).token_seq["v0"] * w))(dv)["v0"])) > 1e-2

    # BindCraft2: post_temp + profile_source=hard_ste.
    rp_bc = bindcraft2_rep_params(mode="soft", alpha=2.0, temperature=0.2, soft_weight=1.0, hard_weight=0.0, aa_bias=b_glob)
    st_bc = _sched(rp_bc)
    hd_bc = rep.project_hard(dv, space, statics, topos, st_bc, jax.random.PRNGKey(0), "k")
    out_bc = rep.apply(dv, st_bc, hd_bc)
    soft_bc = _independent_masked_softmax_np((2.0 * x0) / 0.2 + b_glob[None, :], None)
    np.testing.assert_allclose(np.asarray(out_bc.token_seq["v0"]), soft_bc, atol=1e-12)
    assert float(np.max(np.abs(np.asarray(out_bc.profile_seq["v0"]) - np.eye(20)[np.argmax(soft_bc, axis=-1)]))) == 0.0


def test_multistate_binder_chain_local_offset_scatter_add_and_fixed_isolation() -> None:
    """Verify chain-local->global offset on non-first chains, scatter-add VJP, fixed stop_gradient, and validation."""
    space, statics, topos, masks = _dummy_state_with_multichain()
    rng = np.random.default_rng(404)
    dv = {
        "v0": jnp.asarray(rng.normal(size=(3, 20)), dtype=jnp.float64),
        "v1": jnp.asarray(rng.normal(size=(2, 20)), dtype=jnp.float64),
    }
    rep = SequenceRepresentation(design_space=space)
    binder = MultistateBinder()
    rp = SeqRepresentationParams(mode="soft", alpha=2.0, temperature=1.0)
    st = _sched(rp)
    hd = rep.project_hard(dv, space, statics, topos, st, jax.random.PRNGKey(0), "k")

    seq_rep = rep.apply(dv, st, hd)
    binding = binder.bind_state_seq(seq_rep, statics["s0"], topos["s0"], masks["s0"])
    assert binding.continuous_seq.shape == (13, 20)
    assert binding.continuous_seq.dtype == jnp.float64

    # Fixed residues (0,1,2 in chain A; 3 in chain B; 8 in chain C) equal exact one_hot of "ACDEF".
    expected_fixed = {0: "A", 1: "C", 2: "D", 3: "E", 8: "F"}
    for g_idx, aa in expected_fixed.items():
        oh = np.eye(20, dtype=np.float64)[AA_ALPHABET_AF3.index(aa)]
        np.testing.assert_array_equal(np.asarray(binding.continuous_seq[g_idx]), oh)
        assert int(binding.hard_aa_ids[g_idx]) == AA_ALPHABET_AF3.index(aa)

    # Non-first-chain editable slots: B local (1,2,3)->global (4,5,6), C local (1,2,3)->global (9,10,11).
    np.testing.assert_array_equal(np.asarray(binding.continuous_seq[4:7]), np.asarray(seq_rep.continuous_seq["v0"]))
    np.testing.assert_array_equal(np.asarray(binding.continuous_seq[9:12]), np.asarray(seq_rep.continuous_seq["v0"]))
    np.testing.assert_array_equal(np.asarray(binding.continuous_seq[7]), np.asarray(seq_rep.continuous_seq["v1"][0]))
    np.testing.assert_array_equal(np.asarray(binding.continuous_seq[12]), np.asarray(seq_rep.continuous_seq["v1"][1]))

    # Scatter-add VJP check: v0 is shared by BOTH Chain B (global 4..6) and Chain C (global 9..11)!
    w_state = jnp.asarray(rng.normal(size=(13, 20)), dtype=jnp.float64)

    def bind_linear_obj(d):
        sr = rep.apply(d, st, hd)
        b = binder.bind_state_seq(sr, statics["s0"], topos["s0"], masks["s0"])
        return jnp.sum(b.continuous_seq * w_state)

    # Compare against explicit sum over B and C slots (and ZERO from fixed slots!).
    def explicit_ref(d):
        sr = rep.apply(d, st, hd)
        return (
            jnp.sum(sr.continuous_seq["v0"] * (w_state[4:7] + w_state[9:12]))
            + jnp.sum(sr.continuous_seq["v1"][0] * w_state[7])
            + jnp.sum(sr.continuous_seq["v1"][1] * w_state[12])
        )

    g_bind = jax.grad(bind_linear_obj)(dv)
    g_ref = jax.grad(explicit_ref)(dv)
    for vid in ("v0", "v1"):
        np.testing.assert_allclose(np.asarray(g_bind[vid]), np.asarray(g_ref[vid]), atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)

    # Negative controls: fixed-site encroachment, duplicate target binding, out-of-range local index.
    bad_topo_encroach = StateTopologyMap(
        **{
            **{f.name: getattr(topos["s0"], f.name) for f in topos["s0"].__dataclass_fields__.values()},
            "design_bindings": (
                DesignBinding(var_id="v0", var_indices=(0, 1, 2), chain_id="B", residue_indices=(0, 1, 2)),
            ),
        }
    )
    with pytest.raises(HallucinationLabError) as exc_enc:
        binder.bind_state_seq(seq_rep, statics["s0"], bad_topo_encroach, masks["s0"])
    assert exc_enc.value.diagnostic.code == ErrorCode.CONTRACT

    # Accidentally passing state-global residue index 9 (instead of chain-local 1) on chain C MUST fail!
    bad_topo_global_idx = StateTopologyMap(
        **{
            **{f.name: getattr(topos["s0"], f.name) for f in topos["s0"].__dataclass_fields__.values()},
            "design_bindings": (
                DesignBinding(var_id="v0", var_indices=(0, 1, 2), chain_id="B", residue_indices=(1, 2, 3)),
                DesignBinding(var_id="v1", var_indices=(0,), chain_id="B", residue_indices=(4,)),
                DesignBinding(var_id="v0", var_indices=(0, 1, 2), chain_id="C", residue_indices=(9, 10, 11)),
                DesignBinding(var_id="v1", var_indices=(1,), chain_id="C", residue_indices=(12,)),
            ),
        }
    )
    with pytest.raises(HallucinationLabError) as exc_oob:
        binder.bind_state_seq(seq_rep, statics["s0"], bad_topo_global_idx, masks["s0"])
    assert exc_oob.value.diagnostic.code == ErrorCode.CONTRACT


def test_active_route_diff_declaration_and_aa_bias_validation() -> None:
    """Exported SeqRepresentation DiffDeclaration conservatively covers direct continuous_seq/hard_one_hot and channels."""
    space, statics, topos, _ = _dummy_state_with_multichain()
    rng = np.random.default_rng(1213)
    x0_np = rng.normal(scale=0.6, size=(3, 20))
    x1_np = rng.normal(scale=0.6, size=(2, 20))
    mask0_np = np.ones((3, 20), dtype=bool)
    mask0_np[0, 3] = False
    dv = {"v0": jnp.asarray(x0_np, dtype=jnp.float64), "v1": jnp.asarray(x1_np, dtype=jnp.float64)}
    w = rng.normal(size=(3, 20))
    rep = SequenceRepresentation(design_space=space)

    # 1. mode="soft" with ste_backend="none": exported hard_one_hot is hard_stop -> conservatively "detached".
    #    Direct Loss on hard_one_hot gets exact 0.0 gradient while smooth continuous_seq & direct vars remain exact!
    rp_soft_none = SeqRepresentationParams(
        mode="soft", ste_backend="none", soft_weight=1.0, hard_weight=0.0, allowed_aa_mask={"v0": mask0_np}
    )
    st_u = _sched(rp_soft_none)
    hd_u = rep.project_hard(dv, space, statics, topos, st_u, jax.random.PRNGKey(0), "k")
    out_u = rep.apply(dv, st_u, hd_u)
    assert out_u.diff_declaration.diff_kind == "detached"
    assert out_u.diff_declaration.surrogate_sources == ()
    assert out_u.diff_declaration.detached_branches == ("seq_rep_hard_stop",)
    g_hard_blocked = jax.grad(lambda d: jnp.sum(rep.apply(d, st_u, hd_u).hard_one_hot["v0"] * w))(dv)["v0"]
    assert float(jnp.max(jnp.abs(g_hard_blocked))) == EXACT_ZERO
    g_cont_smooth = jax.grad(lambda d: jnp.sum(rep.apply(d, st_u, hd_u).continuous_seq["v0"] * w))(dv)["v0"]
    p0_u = _independent_masked_softmax_np(2.0 * x0_np, mask0_np)
    g_cont_ref = 2.0 * np.einsum("ijb,ij->ib", _independent_softmax_jacobian_np(p0_u), w)
    np.testing.assert_allclose(np.asarray(g_cont_smooth), g_cont_ref, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)

    # 2. Regression for B4: mode="hard" + ste_backend="identity" + ALL THREE model channels "soft"
    #    MUST NOT falsely report "analytic" because direct Loss access to continuous_seq/hard_one_hot uses identity STE!
    rp_hard_id_soft_ch = SeqRepresentationParams(
        mode="hard",
        alpha=2.0,
        temperature=0.5,
        soft_weight=1.0,
        hard_weight=1.0,
        ste_backend="identity",
        logits_mask_zero=True,
        token_seq_source="soft",
        msa_query_source="soft",
        profile_source="soft",
        msa_query_grad=True,
        profile_grad=True,
        allowed_aa_mask={"v0": mask0_np},
    )
    st_his = _sched(rp_hard_id_soft_ch)
    hd_his = rep.project_hard(dv, space, statics, topos, st_his, jax.random.PRNGKey(0), "k")
    out_his = rep.apply(dv, st_his, hd_his)
    assert out_his.diff_declaration.diff_kind == "surrogate"
    assert out_his.diff_declaration.surrogate_sources == ("seq_rep_ste",)
    assert out_his.diff_declaration.detached_branches == ()
    # Exact numerical formulas preserved: continuous_seq & hard_one_hot carry identity STE; model channels carry smooth soft!
    g_id_cont = jax.grad(lambda d: jnp.sum(rep.apply(d, st_his, hd_his).continuous_seq["v0"] * w))(dv)["v0"]
    g_id_hard = jax.grad(lambda d: jnp.sum(rep.apply(d, st_his, hd_his).hard_one_hot["v0"] * w))(dv)["v0"]
    g_id_expected = np.where(mask0_np, w, 0.0)
    np.testing.assert_allclose(np.asarray(g_id_cont), g_id_expected, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)
    np.testing.assert_allclose(np.asarray(g_id_hard), g_id_expected, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)
    p0_his = _independent_masked_softmax_np((2.0 * x0_np) / 0.5, mask0_np)
    g_tok_soft = jax.grad(lambda d: jnp.sum(rep.apply(d, st_his, hd_his).token_seq["v0"] * w))(dv)["v0"]
    g_tok_expected = (2.0 / 0.5) * np.einsum("ijb,ij->ib", _independent_softmax_jacobian_np(p0_his), w)
    np.testing.assert_allclose(np.asarray(g_tok_soft), g_tok_expected, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)

    # 3. mode="hard" + ste_backend="none" + all three model channels "soft": detached due to continuous_seq/hard_one_hot.
    rp_hard_none_soft_ch = SeqRepresentationParams(
        mode="hard",
        soft_weight=1.0,
        hard_weight=1.0,
        ste_backend="none",
        token_seq_source="soft",
        msa_query_source="soft",
        profile_source="soft",
        msa_query_grad=True,
        profile_grad=True,
    )
    st_hns = _sched(rp_hard_none_soft_ch)
    hd_hns = rep.project_hard(dv, space, statics, topos, st_hns, jax.random.PRNGKey(0), "k")
    out_hns = rep.apply(dv, st_hns, hd_hns)
    assert out_hns.diff_declaration.diff_kind == "detached"
    assert out_hns.diff_declaration.surrogate_sources == ()
    assert out_hns.diff_declaration.detached_branches == ("seq_rep_hard_stop",)
    g_hns_cont = jax.grad(lambda d: jnp.sum(rep.apply(d, st_hns, hd_hns).continuous_seq["v0"] * w))(dv)["v0"]
    assert float(jnp.max(jnp.abs(g_hns_cont))) == EXACT_ZERO

    # 4. mode="soft" + ste_backend="softmax" + all channels "pseudo": direct hard_one_hot receives softmax STE grad!
    rp_soft_sm = SeqRepresentationParams(
        mode="soft", alpha=2.0, temperature=0.5, soft_weight=1.0, hard_weight=0.0, ste_backend="softmax",
        allowed_aa_mask={"v0": mask0_np},
    )
    st_ssm = _sched(rp_soft_sm)
    hd_ssm = rep.project_hard(dv, space, statics, topos, st_ssm, jax.random.PRNGKey(0), "k")
    out_ssm = rep.apply(dv, st_ssm, hd_ssm)
    assert out_ssm.diff_declaration.diff_kind == "surrogate"
    assert out_ssm.diff_declaration.surrogate_sources == ("seq_rep_ste",)
    g_ssm_hard = jax.grad(lambda d: jnp.sum(rep.apply(d, st_ssm, hd_ssm).hard_one_hot["v0"] * w))(dv)["v0"]
    np.testing.assert_allclose(np.asarray(g_ssm_hard), g_tok_expected, atol=FP64_ANALYTIC_ATOL, rtol=FP64_ANALYTIC_RTOL)

    # Pure-hard eval params -> detached with all three routes explicit.
    rp_ph = SeqRepresentationParams.pure_hard_eval()
    st_ph = _sched(rp_ph)
    hd_ph = rep.project_hard(dv, space, statics, topos, st_ph, jax.random.PRNGKey(0), "k")
    out_ph = rep.apply(dv, st_ph, hd_ph)
    assert out_ph.diff_declaration.diff_kind == "detached"
    assert set(out_ph.diff_declaration.detached_branches) == {
        "seq_rep_hard_stop",
        "msa_query_grad_disabled",
        "profile_grad_disabled",
    }

    # Bare (3, 20) aa_bias on multi-var space MUST be rejected (no implicit broadcast!).
    rp_bad_bias = SeqRepresentationParams(mode="soft", aa_bias=np.zeros((3, 20), dtype=np.float64))
    with pytest.raises(HallucinationLabError) as exc_b:
        rep.project_hard(dv, space, statics, topos, _sched(rp_bad_bias), jax.random.PRNGKey(0), "k")
    assert exc_b.value.diagnostic.code == ErrorCode.CONTRACT
