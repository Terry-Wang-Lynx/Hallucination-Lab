"""SBP presets, initialization, boundary conditions and independent CPU math checks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from hallucination_lab.applications import sbp
from hallucination_lab.applications._common import (
    AF3_CANONICAL_AA,
    AF3_DISTOGRAM_EDGES_A,
    AF3_DISTOGRAM_NUM_BINS,
)
from hallucination_lab.applications.sbp.defaults import (
    build_sbp_3stage_schedule,
    build_wt_noisy_init_vars,
    load_preset_data,
)
from hallucination_lab.applications.sbp.loss import SbpDesignLoss, normalize_sbp_loss_params
from hallucination_lab.contracts import (
    ChainSpec,
    DiffDeclaration,
    ErrorCode,
    HallucinationLabError,
    LigandSpec,
    LossInput,
    SeqRepresentation,
)


def test_default_config_resolves_and_matches_sbp_defaults() -> None:
    from hallucination_lab.config import resolve_config

    cfg = sbp.build_config(root_seed=7)
    eff = resolve_config(config=cfg, operation="run").effective
    assert eff["model"]["implementation"] == "balanced_cuda"
    assert eff["model"]["cuda_grad_precision"] == "tf32"

    assert eff["model"]["execution_mode"] == "auto"
    assert eff["model"]["num_msa"] == 2
    assert eff["model"]["msa_sampling"] == "fixed"
    assert eff["eval"]["recycle_count"] == 10
    assert eff["loss"]["id"] == sbp.LOSS_ID
    assert eff["optimizer"]["id"] == "hallucination_lab.sgd"
    assert eff["optimizer"]["params"]["norm_seq_grad"] is True
    assert eff["optimizer"]["params"]["grad_norm_eps"] == pytest.approx(1e-7)

    phases = eff["schedule"]["phases"]
    assert [p["steps"] for p in phases] == [40, 40, 20]
    assert [p["phase_id"] for p in phases] == ["raw_to_soft", "anneal", "hard_ste"]
    assert [p["learning_rate"] for p in phases] == [0.12, 0.10, 0.05]
    assert [p["loss_params"]["hard"] for p in phases] == [0.0, 0.0, 1.0]
    assert all(p["recycle_count"] == 10 and p["recycle_grad_mode"] == "last_only" for p in phases)
    assert all(p["temp_lr_scaling"] is True for p in phases)
    assert [st["feature_seed"] for st in eff["problem"]["states"]] == [101, 101]
    # User override and explicit None clear work cleanly
    cfg_fs202 = sbp.build_config(feature_seed=202)
    assert [st["feature_seed"] for st in cfg_fs202["problem"]["states"]] == [202, 202]
    cfg_fsnone = sbp.build_config(feature_seed=None)
    assert all("feature_seed" not in st for st in cfg_fsnone["problem"]["states"])


def test_wt_noisy_init_determinism_and_seed_coupling() -> None:
    data, _ = load_preset_data()
    seq = data["scaffold"]["sequence"]
    mut = data["scaffold"]["mutable_residues_1based"]

    init_s0 = np.asarray(build_wt_noisy_init_vars(seq, mut, seed=0), dtype=np.float32)
    init_s0_b = np.asarray(build_wt_noisy_init_vars(seq, mut, seed=0), dtype=np.float32)
    init_s9 = np.asarray(build_wt_noisy_init_vars(seq, mut, seed=9), dtype=np.float32)
    assert init_s0.shape == (100, 20)
    assert np.array_equal(init_s0, init_s0_b)
    assert not np.array_equal(init_s0, init_s9)

    decoded = "".join(AF3_CANONICAL_AA[i] for i in np.argmax(init_s0, axis=-1))
    expected_wt = "".join(seq[r - 1] for r in mut)
    assert decoded == expected_wt

    cfg_a = sbp.build_config(overrides={"run.root_seed": 9})
    cfg_b = sbp.build_config(root_seed=9)
    assert cfg_a["problem"]["init_vars"] == cfg_b["problem"]["init_vars"]


def test_full_customization_and_scaffold_swap_safety() -> None:
    custom_cfg = sbp.build_config(
        preset=None,
        sequence="ACDEFGHIKLMNPQRSTVWY",
        mutable_residues_1based=[2, 4, 6, 8, 10],
        hinge_residues_1based=[4, 8],
        ligand={"kind": "smiles", "chain_id": "L", "smiles": "CCO"},
        apo_layers=[
            {
                "name": "custom_layer",
                "width_A": 5.5,
                "ceiling": 0.05,
                "coverage_scale": 0.1,
                "weight": 1.0,
                "pairs_1based": [[2, 12], [3, 13], [4, 14]],
            }
        ],
        holo_windows=[
            {"name": "w1", "sites": [{"residue_1based": 6, "distance_cap_A": 6.0}]},
            {"name": "w2", "sites": [{"residue_1based": 10, "distance_cap_A": 7.0}]},
        ],
        schedule=build_sbp_3stage_schedule(soft_steps=2, anneal_steps=0, hard_steps=1, recycle_count=1),
        optimizer={"id": "hallucination_lab.adam", "version": "1.0.0", "params": {"learning_rate": 0.05}},
        eval_recycle_count=1,
    )
    assert custom_cfg["optimizer"]["id"] == "hallucination_lab.adam"
    assert [p["phase_id"] for p in custom_cfg["schedule"]["phases"]] == ["raw_to_soft", "hard_ste"]
    holo_st = custom_cfg["problem"]["states"][1]
    assert holo_st["chains"][1]["ligand_kind"] == "smiles"
    assert holo_st.get("token_buckets") is None
    assert holo_st.get("feature_seed") is None

    with pytest.raises(HallucinationLabError) as exc_info:
        sbp.build_config(sequence="ACDEFGHIKLMNPQRSTVWY")
    assert exc_info.value.diagnostic.code == ErrorCode.CONFIG

    rbsb_smiles = sbp.build_config(ligand={"kind": "smiles", "chain_id": "C", "smiles": "CC(=O)O"})
    assert "token_buckets" not in rbsb_smiles["problem"]["states"][1]


def _numpy_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _independent_sbp_loss_numpy(
    *,
    apo_logits: np.ndarray | None,
    holo_logits: np.ndarray | None,
    seq_probs: np.ndarray | None,
    seq_hard: np.ndarray | None,
    tok_seq: np.ndarray | None,
    eval_mode: bool,
    hard_mix: float,
    runtime_spec: dict[str, Any],
    apo_p0: int = 0,
    holo_p0: int = 0,
    lig_0: int = 0,
    lig_1: int = 0,
    ref_r0: int = 0,
) -> dict[str, float]:
    """Independent pure-NumPy reference implementation directly from the SBP opening/contact/hinge equations."""
    edges = np.asarray(AF3_DISTOGRAM_EDGES_A, dtype=np.float64)

    apo_loss = 0.0
    apo_max_viol = 0.0
    if runtime_spec["apo_enabled"]:
        assert apo_logits is not None
        tau = float(runtime_spec["apo_tau"])
        for lay in runtime_spec["apo_layers"]:
            cutoff = float(lay["width_A"])
            cdf = np.zeros(AF3_DISTOGRAM_NUM_BINS, dtype=np.float64)
            k = int(np.searchsorted(edges, cutoff, side="right")) - 1
            if k < 0:
                cdf[0] = cutoff / edges[0]
            else:
                cdf[: k + 1] = 1.0
                if k + 1 < len(edges):
                    cdf[k + 1] = (cutoff - edges[k]) / (edges[k + 1] - edges[k])

            pairs = np.asarray(lay["pairs_1based"], dtype=np.int64) - 1
            z = apo_logits[apo_p0 + pairs[:, 0], apo_p0 + pairs[:, 1], :].astype(np.float64)
            q = np.sum(_numpy_softmax(z) * cdf[None, :], axis=-1)

            obs = 0.0
            for col in (0, 1):
                sites = sorted(set(int(s) for s in pairs[:, col]))
                lme_vals = []
                for s in sites:
                    qs = q[pairs[:, col] == s] / tau
                    pk = float(np.max(qs))
                    lme_vals.append(tau * (pk + np.log(np.sum(np.exp(qs - pk))) - np.log(len(qs))))
                obs += 0.5 * float(np.mean(lme_vals))
            gap = max(0.0, (obs - float(lay["ceiling"])) / float(lay["coverage_scale"]))
            apo_loss += float(lay["weight"]) * (gap ** 2)
            apo_max_viol = max(apo_max_viol, gap)

    holo_unscaled = 0.0
    holo_loss = 0.0
    holo_max_viol = 0.0
    if runtime_spec["holo_enabled"]:
        assert holo_logits is not None
        first_bin = 1 if runtime_spec["holo_exclude_first_bin"] else 0
        tau_h = float(runtime_spec["holo_tau"])
        deficits = []
        for win in runtime_spec["holo_windows"]:
            best_q = -1.0
            for site in win["sites"]:
                r0 = int(site["residue_1based"]) - 1
                cap = float(site["distance_cap_A"])
                last_bin = int(np.searchsorted(edges, cap + 1e-9, side="right")) - 1
                z = holo_logits[holo_p0 + r0, lig_0:lig_1, :].astype(np.float64)
                p = _numpy_softmax(z)
                q_a = np.sum(p[:, first_bin : last_bin + 1], axis=-1)
                best_q = max(best_q, float(np.max(q_a)))
            deficits.append(max(0.0, tau_h - best_q))
        d_arr = np.asarray(deficits, dtype=np.float64)
        holo_unscaled = float(np.mean(d_arr ** 2))
        holo_loss = float(runtime_spec["holo_weight"]) * holo_unscaled
        holo_max_viol = float(np.max(d_arr)) / tau_h

    hinge_prior = 0.0
    if runtime_spec["hinge_enabled"]:
        aa_to_idx = {aa: i for i, aa in enumerate(runtime_spec["aa_alphabet"])}
        mut_map = {r: i for i, r in enumerate(runtime_spec["mutable_residues_1based"])}
        h_res_0 = [r - 1 for r in runtime_spec["hinge_residues_1based"]]
        h_var = [mut_map[r] for r in runtime_spec["hinge_residues_1based"]]
        h_wt = [aa_to_idx[aa] for aa in runtime_spec["hinge_wt_aas"]]
        coeff = float(runtime_spec["hinge_coefficient"])
        if eval_mode:
            assert tok_seq is not None
            vals = [1.0 - float(tok_seq[ref_r0 + r0, wi]) for r0, wi in zip(h_res_0, h_wt)]
            hinge_prior = coeff * float(np.mean(vals))
        else:
            assert seq_probs is not None and seq_hard is not None
            soft_v = float(np.mean([1.0 - float(seq_probs[vi, wi]) for vi, wi in zip(h_var, h_wt)]))
            hard_v = float(np.mean([1.0 - float(seq_hard[vi, wi]) for vi, wi in zip(h_var, h_wt)]))
            hinge_prior = coeff * ((1.0 - hard_mix) * soft_v + hard_mix * hard_v)

    total = apo_loss + holo_loss + hinge_prior
    return {
        "total_loss": total,
        "apo_loss": apo_loss,
        "holo_loss": holo_loss,
        "holo_unscaled": holo_unscaled,
        "hinge_prior": hinge_prior,
        "apo_max_violation": apo_max_viol,
        "holo_max_violation": holo_max_viol,
        "maximum_violation": max(apo_max_viol, holo_max_viol),
    }


def _make_state_view(
    state_id: str,
    logits: Any,
    *,
    protein_len: int,
    protein_chain_id: str = "A",
    ligand_chain_id: str | None = None,
    ligand_atoms: int = 0,
    ligand_first: bool = False,
    tok_seq: Any | None = None,
) -> Any:
    import jax.numpy as jnp

    chains: list[ChainSpec] = []
    if ligand_chain_id is not None and ligand_first:
        chains.append(
            ChainSpec(
                chain_id=ligand_chain_id,
                business_entity_id="lig",
                copy_index=1,
                kind="ligand",
                ligand_spec=LigandSpec(kind="ccd", ccd_ids=("HCY",)),
                residue_span=None,
                token_span=(0, ligand_atoms),
            )
        )
        p_span = (ligand_atoms, ligand_atoms + protein_len)
    else:
        p_span = (0, protein_len)
    chains.append(
        ChainSpec(
            chain_id=protein_chain_id,
            business_entity_id="prot",
            copy_index=1,
            kind="protein",
            ligand_spec=None,
            residue_span=(0, protein_len),
            token_span=p_span,
        )
    )
    if ligand_chain_id is not None and not ligand_first:
        chains.append(
            ChainSpec(
                chain_id=ligand_chain_id,
                business_entity_id="lig",
                copy_index=1,
                kind="ligand",
                ligand_spec=LigandSpec(kind="ccd", ccd_ids=("HCY",)),
                residue_span=None,
                token_span=(protein_len, protein_len + ligand_atoms),
            )
        )

    if tok_seq is None:
        tok_seq = jnp.zeros((protein_len, 20), dtype=logits.dtype)
    return SimpleNamespace(
        state_id=state_id,
        distogram=SimpleNamespace(logits=logits),
        topology_map=SimpleNamespace(chains=tuple(chains)),
        seq_binding=SimpleNamespace(token_seq=tok_seq),
    )


def _make_seq_rep(var_id: str, probs: Any, hard_oh: Any) -> SeqRepresentation:
    import jax.numpy as jnp

    return SeqRepresentation(
        mode="soft",
        continuous_seq={var_id: probs},
        probs={var_id: probs},
        pssm={var_id: probs},
        hard_one_hot={var_id: hard_oh},
        hard_aa_ids={var_id: jnp.argmax(hard_oh, axis=-1).astype(jnp.int32)},
        token_seq={var_id: probs},
        msa_query_seq={var_id: probs},
        profile_seq={var_id: probs},
        diff_declaration=DiffDeclaration(diff_kind="analytic"),
    )


def test_independent_math_rbsb_preset_fp64_and_fp32() -> None:
    import jax
    prev_x64 = bool(jax.config.x64_enabled)
    with jax.enable_x64():
        _run_independent_math_rbsb_preset(jax)
    assert bool(jax.config.x64_enabled) == prev_x64


def _run_independent_math_rbsb_preset(jax: Any) -> None:
    import jax.numpy as jnp

    loss_fn = sbp.build_loss(preset="rbsb_cortisol")
    _, rspec = normalize_sbp_loss_params(preset="rbsb_cortisol")

    rng = np.random.default_rng(123)
    apo_np = rng.normal(0.0, 1.2, size=(271, 271, 64))
    apo_np[:, :, :15] += 2.2
    holo_np = rng.normal(0.0, 1.2, size=(271 + 26, 271 + 26, 64))
    holo_np[:, :, 25:] += 2.0
    probs_np = _numpy_softmax(rng.normal(0.0, 1.0, size=(100, 20)))
    hard_np = np.eye(20, dtype=np.float64)[rng.integers(0, 20, size=100)]
    tok_np = np.eye(20, dtype=np.float64)[rng.integers(0, 20, size=271)]

    for dtype_np, dtype_j, tol in ((np.float64, jnp.float64, 1e-12), (np.float32, jnp.float32, 2e-5)):
        for eval_mode, hard_mix in ((False, 0.0), (False, 1.0), (False, 0.35), (True, 0.0)):
            apo_v = _make_state_view("sbp_apo", jnp.asarray(apo_np.astype(dtype_np), dtype=dtype_j), protein_len=271, tok_seq=jnp.asarray(tok_np.astype(dtype_np), dtype=dtype_j))
            holo_v = _make_state_view("sbp_holo", jnp.asarray(holo_np.astype(dtype_np), dtype=dtype_j), protein_len=271, ligand_chain_id="C", ligand_atoms=26, tok_seq=jnp.asarray(tok_np.astype(dtype_np), dtype=dtype_j))
            seq_rep = None if eval_mode else _make_seq_rep("sbp_site", jnp.asarray(probs_np.astype(dtype_np), dtype=dtype_j), jnp.asarray(hard_np.astype(dtype_np), dtype=dtype_j))
            inp = LossInput(
                states={"sbp_apo": apo_v, "sbp_holo": holo_v},
                design_vars=None,
                seq_rep=seq_rep,
                sched_params={} if eval_mode else {"hard": hard_mix},
                loss_cfg=loss_fn.metadata.params,
            )
            out = loss_fn.compute(inp)
            ref = _independent_sbp_loss_numpy(
                apo_logits=apo_np,
                holo_logits=holo_np,
                seq_probs=probs_np,
                seq_hard=hard_np,
                tok_seq=tok_np,
                eval_mode=eval_mode,
                hard_mix=hard_mix,
                runtime_spec=rspec,
                lig_0=271,
                lig_1=271 + 26,
            )
            assert abs(float(out.total_loss) - ref["total_loss"]) < tol
            assert ref["apo_loss"] > 0.0 and ref["holo_loss"] > 0.0 and ref["hinge_prior"] > 0.0
            for k, rv in ref.items():
                if k == "total_loss":
                    continue
                assert abs(float(out.terms[k]) - rv) < tol, f"Mismatch on {k}: {float(out.terms[k])} vs {rv}"


def test_finite_difference_gradients_and_pocket_tie_and_chain_order() -> None:
    import jax
    prev_x64 = bool(jax.config.x64_enabled)
    with jax.enable_x64():
        _run_finite_difference_gradients_and_pocket_tie(jax)
    assert bool(jax.config.x64_enabled) == prev_x64


def _run_finite_difference_gradients_and_pocket_tie(jax: Any) -> None:
    import jax.numpy as jnp

    params = dict(
        preset=None,
        apo_layers=[
            {
                "name": "l0",
                "width_A": 5.0,
                "ceiling": 0.02,
                "coverage_scale": 0.08,
                "weight": 0.4,
                "pairs_1based": [[1, 5], [1, 6], [2, 6], [3, 7]],
            },
            {
                "name": "l1",
                "width_A": 7.2,
                "ceiling": 0.05,
                "coverage_scale": 0.15,
                "weight": 0.6,
                "pairs_1based": [[2, 7], [3, 8]],
            },
        ],
        holo_windows=[
            {"name": "w0", "sites": [{"residue_1based": 2, "distance_cap_A": 5.4375}, {"residue_1based": 3, "distance_cap_A": 6.0625}]},
            {"name": "w1", "sites": [{"residue_1based": 5, "distance_cap_A": 6.6875}]},
        ],
        mutable_residues_1based=[2, 4, 6, 8],
        hinge_residues_1based=[2, 8],
        hinge_wt_aas="AV",
        hinge_coefficient=0.05,
        loss_dtype="float64",
    )
    loss_fn = SbpDesignLoss(**params)
    _, rspec = normalize_sbp_loss_params(**params)

    rng = np.random.default_rng(77)
    apo_np = rng.normal(0.0, 0.8, size=(8, 8, 64))
    apo_np[:, :, :14] += 2.0
    holo_np = rng.normal(0.0, 0.8, size=(3 + 8, 3 + 8, 64))
    holo_np[:, :, 25:] += 2.0
    probs_np = _numpy_softmax(rng.normal(0.0, 0.7, size=(4, 20)))
    hard_np = rng.normal(0.0, 0.5, size=(4, 20))
    tok_np = np.eye(20, dtype=np.float64)[rng.integers(0, 20, size=8)]

    def _eval_scalar(apo_l: Any, holo_l: Any, sp: Any, sh: Any) -> Any:
        apo_v = _make_state_view("sbp_apo", apo_l, protein_len=8, tok_seq=jnp.asarray(tok_np))
        holo_v = _make_state_view("sbp_holo", holo_l, protein_len=8, ligand_chain_id="C", ligand_atoms=3, ligand_first=True, tok_seq=jnp.asarray(tok_np))
        rep = _make_seq_rep("sbp_site", sp, sh)
        return loss_fn.compute(
            LossInput(states={"sbp_apo": apo_v, "sbp_holo": holo_v}, design_vars=None, seq_rep=rep, sched_params={"hard": 0.4}, loss_cfg=loss_fn.metadata.params)
        ).total_loss

    val = float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np), jnp.asarray(probs_np), jnp.asarray(hard_np)))
    ref = _independent_sbp_loss_numpy(
        apo_logits=apo_np,
        holo_logits=holo_np,
        seq_probs=probs_np,
        seq_hard=hard_np,
        tok_seq=tok_np,
        eval_mode=False,
        hard_mix=0.4,
        runtime_spec=rspec,
        apo_p0=0,
        holo_p0=3,
        lig_0=0,
        lig_1=3,
    )
    assert abs(val - ref["total_loss"]) < 1e-12

    g_apo, g_holo, g_sp, g_sh = jax.grad(_eval_scalar, argnums=(0, 1, 2, 3))(
        jnp.asarray(apo_np), jnp.asarray(holo_np), jnp.asarray(probs_np), jnp.asarray(hard_np)
    )
    eps = 1e-6
    for idx_tuple in ((0, 4, 3), (1, 5, 12), (2, 7, 25)):
        d = np.zeros_like(apo_np)
        d[idx_tuple] = eps
        fd = (
            float(_eval_scalar(jnp.asarray(apo_np + d), jnp.asarray(holo_np), jnp.asarray(probs_np), jnp.asarray(hard_np)))
            - float(_eval_scalar(jnp.asarray(apo_np - d), jnp.asarray(holo_np), jnp.asarray(probs_np), jnp.asarray(hard_np)))
        ) / (2.0 * eps)
        assert abs(float(g_apo[idx_tuple]) - fd) < 1e-6

    # Bin 0 stays in softmax denominator -> non-zero finite-diff match at bin 0 as well as active bins!
    for idx_tuple in ((3 + 1, 0, 0), (3 + 1, 1, 5), (3 + 4, 2, 10)):
        d = np.zeros_like(holo_np)
        d[idx_tuple] = eps
        fd = (
            float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np + d), jnp.asarray(probs_np), jnp.asarray(hard_np)))
            - float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np - d), jnp.asarray(probs_np), jnp.asarray(hard_np)))
        ) / (2.0 * eps)
        assert abs(float(g_holo[idx_tuple]) - fd) < 1e-6

    for idx_tuple in ((0, 0), (3, 19)):
        d = np.zeros_like(probs_np)
        d[idx_tuple] = eps
        fd_p = (
            float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np), jnp.asarray(probs_np + d), jnp.asarray(hard_np)))
            - float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np), jnp.asarray(probs_np - d), jnp.asarray(hard_np)))
        ) / (2.0 * eps)
        fd_h = (
            float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np), jnp.asarray(probs_np), jnp.asarray(hard_np + d)))
            - float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np), jnp.asarray(probs_np), jnp.asarray(hard_np - d)))
        ) / (2.0 * eps)
        assert abs(float(g_sp[idx_tuple]) - fd_p) < 1e-8
        assert abs(float(g_sh[idx_tuple]) - fd_h) < 1e-8

    # Explicit pocket-window tie-splitting test: uniform 1/4 subgradient across 2 sites x 2 atoms
    tie_loss = SbpDesignLoss(
        preset=None,
        apo_enabled=False,
        hinge_enabled=False,
        holo_windows=[
            {"name": "w_tie", "sites": [{"residue_1based": 1, "distance_cap_A": 5.4375}, {"residue_1based": 2, "distance_cap_A": 5.4375}]}
        ],
        loss_dtype="float64",
    )
    tie_logits = np.zeros((4, 4, 64), dtype=np.float64)
    tie_logits[:, :, 20:] = 2.0

    def _tie_fn(h_l: Any) -> Any:
        hv = _make_state_view("sbp_holo", h_l, protein_len=2, ligand_chain_id="C", ligand_atoms=2)
        return tie_loss.compute(
            LossInput(states={"sbp_holo": hv}, design_vars=None, seq_rep=None, sched_params={}, loss_cfg={})
        ).total_loss

    g_tie = np.asarray(jax.grad(_tie_fn)(jnp.asarray(tie_logits)))
    slices = [g_tie[r, a] for r in (0, 1) for a in (2, 3)]
    assert np.linalg.norm(slices[0]) > 1e-6
    for s in slices[1:]:
        assert np.allclose(s, slices[0], atol=1e-12)


def test_loss_error_paths_no_nameerror() -> None:
    """Out-of-range residue/mutable indices raise clean CONTRACT errors (never NameError)."""
    import jax.numpy as jnp

    loss_apo = SbpDesignLoss(
        preset=None,
        holo_enabled=False,
        hinge_enabled=False,
        apo_layers=[{"name": "l", "width_A": 5.0, "ceiling": 0.02, "coverage_scale": 0.1, "weight": 1.0, "pairs_1based": [[1, 10]]}],
    )
    av = _make_state_view("sbp_apo", jnp.zeros((5, 5, 64)), protein_len=5)
    with pytest.raises(HallucinationLabError) as e1:
        loss_apo.compute(LossInput(states={"sbp_apo": av}, design_vars=None, seq_rep=None, sched_params={}, loss_cfg={}))
    assert e1.value.diagnostic.code == ErrorCode.CONTRACT

    loss_holo = SbpDesignLoss(
        preset=None,
        apo_enabled=False,
        hinge_enabled=False,
        holo_windows=[{"name": "w", "sites": [{"residue_1based": 10, "distance_cap_A": 5.4375}]}],
    )
    hv = _make_state_view("sbp_holo", jnp.zeros((7, 7, 64)), protein_len=5, ligand_chain_id="C", ligand_atoms=2)
    with pytest.raises(HallucinationLabError) as e2:
        loss_holo.compute(LossInput(states={"sbp_holo": hv}, design_vars=None, seq_rep=None, sched_params={}, loss_cfg={}))
    assert e2.value.diagnostic.code == ErrorCode.CONTRACT

    loss_h = SbpDesignLoss(
        preset=None,
        apo_enabled=False,
        holo_enabled=False,
        hinge_enabled=True,
        mutable_residues_1based=[1, 2, 10],
        hinge_residues_1based=[10],
        hinge_wt_aas="A",
    )
    with pytest.raises(HallucinationLabError) as e3:
        loss_h.compute(LossInput(states={"sbp_apo": av}, design_vars=None, seq_rep=None, sched_params={}, loss_cfg={}))
    assert e3.value.diagnostic.code == ErrorCode.CONTRACT

    short_rep = _make_seq_rep("sbp_site", jnp.full((2, 20), 0.05), jnp.zeros((2, 20)))
    with pytest.raises(HallucinationLabError) as e4:
        loss_h.compute(LossInput(states={"sbp_apo": av}, design_vars=None, seq_rep=short_rep, sched_params={}, loss_cfg={}))
    assert e4.value.diagnostic.code == ErrorCode.CONTRACT


def test_sbp_init_overrides_inference_conflicts_none(tmp_path: Path) -> None:
    """Verify SBP init override inference, conflict checks, None handling, sequence+manual, full_length_rng, and batch."""
    from hallucination_lab.config import resolve_config

    data, _ = load_preset_data()
    seq = data["scaffold"]["sequence"]
    mut = data["scaffold"]["mutable_residues_1based"]
    var_id = "sbp_site"
    n_mut = len(mut)
    wt_mut_seq = "".join(seq[r - 1] for r in mut)

    zero_vars = {var_id: [[0.0] * 20 for _ in range(n_mut)]}
    iv_file = tmp_path / "sbp_init.json"
    iv_file.write_text(json.dumps(zero_vars), encoding="utf-8")
    custom_seq = {var_id: "A" * n_mut}

    # 1. Default wt_noisy preserves SBP full_length_rng sampler, same-seed bit-exact, different-seed distinct
    cfg_s0_a = sbp.build_config(root_seed=0)
    cfg_s0_b = sbp.build_config(overrides={"run.root_seed": 0})
    cfg_s7 = sbp.build_config(overrides={"run.root_seed": 7})
    cfg_short_rng = sbp.build_config(root_seed=0, full_length_rng=False)
    ref_full = build_wt_noisy_init_vars(seq, mut, seed=0, full_length_rng=True)
    assert cfg_s0_a["problem"]["init_mode"] == "explicit"
    assert cfg_s0_a["problem"]["init_vars"][var_id] == ref_full
    assert cfg_s0_a["problem"]["init_vars"] == cfg_s0_b["problem"]["init_vars"]
    assert cfg_s0_a["problem"]["init_vars"] != cfg_s7["problem"]["init_vars"]
    assert cfg_s0_a["problem"]["init_vars"] != cfg_short_rng["problem"]["init_vars"]

    # 2. Manual 3 sources alone infer explicit / explicit / sequence (from default wt_noisy, sequence, and random)
    for base_mode in ("wt_noisy", "sequence", "random"):
        cfg_iv = sbp.build_config(init_mode=base_mode, overrides={"problem.init_vars": zero_vars})
        eff_iv = resolve_config(config=cfg_iv, operation="run").effective["problem"]
        assert eff_iv["init_mode"] == "explicit", base_mode
        assert eff_iv["init_vars"][var_id][0][0] == 0.0, base_mode
        assert eff_iv["init_sequences"] is None, base_mode

        cfg_ivp = sbp.build_config(init_mode=base_mode, overrides={"problem.init_vars_path": str(iv_file)})
        eff_ivp = resolve_config(config=cfg_ivp, operation="run").effective["problem"]
        assert eff_ivp["init_mode"] == "explicit", base_mode
        assert eff_ivp["init_vars"] is None, base_mode
        assert eff_ivp["init_vars_path"] == str(iv_file), base_mode
        assert eff_ivp["init_sequences"] is None, base_mode

        cfg_iseq = sbp.build_config(init_mode=base_mode, overrides={"problem.init_sequences": custom_seq})
        eff_iseq = resolve_config(config=cfg_iseq, operation="run").effective["problem"]
        assert eff_iseq["init_mode"] == "sequence", base_mode
        assert eff_iseq["init_sequences"] == custom_seq, base_mode
        assert eff_iseq["init_vars"] is None, base_mode

    # 3. Explicit problem.init_mode overrides follow core semantics
    eff_rand = resolve_config(
        config=sbp.build_config(init_mode="sequence", overrides={"problem.init_mode": "random"}),
        operation="run",
    ).effective["problem"]
    assert eff_rand["init_mode"] == "random"
    assert eff_rand["init_vars"] is None and eff_rand["init_sequences"] is None

    eff_seq_auto = resolve_config(
        config=sbp.build_config(overrides={"problem.init_mode": "sequence"}),
        operation="run",
    ).effective["problem"]
    assert eff_seq_auto["init_mode"] == "sequence"
    assert eff_seq_auto["init_sequences"] == {var_id: wt_mut_seq}
    assert eff_seq_auto["init_vars"] is None

    eff_seq_to_exp = resolve_config(
        config=sbp.build_config(
            init_mode="sequence",
            overrides={"problem": {"init_mode": "explicit", "init_vars": zero_vars}},
        ),
        operation="run",
    ).effective["problem"]
    assert eff_seq_to_exp["init_mode"] == "explicit"
    assert eff_seq_to_exp["init_sequences"] is None
    assert eff_seq_to_exp["init_vars"][var_id][0][0] == 0.0

    # Explicit invalid core init_mode="wt_noisy" in overrides still rejected by core
    cfg_bad_mode = sbp.build_config(overrides={"problem.init_mode": "wt_noisy"})
    with pytest.raises(HallucinationLabError) as exc_wt:
        resolve_config(config=cfg_bad_mode, operation="run")
    assert exc_wt.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_wt.value.diagnostic.field == "problem.init_mode"

    # 4. Conflicting manual sources / modes rejected with ErrorCode.CONFIG
    with pytest.raises(HallucinationLabError) as exc_both:
        sbp.build_config(
            overrides={"problem": {"init_vars": zero_vars, "init_vars_path": str(iv_file)}},
        )
    assert exc_both.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_both.value.diagnostic.field == "problem.init_vars"

    for bad_prob in (
        {"init_vars": zero_vars, "init_sequences": custom_seq},
        {"init_vars_path": str(iv_file), "init_sequences": custom_seq},
        {"init_mode": "sequence", "init_vars": zero_vars},
        {"init_mode": "sequence", "init_vars_path": str(iv_file)},
        {"init_mode": "explicit", "init_sequences": custom_seq},
        {"init_mode": "random", "init_vars": zero_vars},
        {"init_mode": "random", "init_vars_path": str(iv_file)},
        {"init_mode": "random", "init_sequences": custom_seq},
    ):
        with pytest.raises(HallucinationLabError) as exc_conf:
            sbp.build_config(overrides={"problem": bad_prob})
        assert exc_conf.value.diagnostic.code == ErrorCode.CONFIG, bad_prob
        assert exc_conf.value.diagnostic.field == "problem.init_mode", bad_prob

    # 5. None values are not misjudged as active manual overrides
    for none_key in ("init_vars_path", "init_sequences"):
        cfg_none = sbp.build_config(overrides={f"problem.{none_key}": None})
        eff_none = resolve_config(config=cfg_none, operation="run").effective["problem"]
        assert eff_none["init_mode"] == "explicit", none_key
        assert eff_none["init_vars"] is not None, none_key

    eff_none_ivp = resolve_config(
        config=sbp.build_config(overrides={"problem": {"init_vars": None, "init_vars_path": str(iv_file)}}),
        operation="run",
    ).effective["problem"]
    assert eff_none_ivp["init_mode"] == "explicit"
    assert eff_none_ivp["init_vars"] is None
    assert eff_none_ivp["init_vars_path"] == str(iv_file)

    eff_none_iseq = resolve_config(
        config=sbp.build_config(overrides={"problem": {"init_vars": None, "init_sequences": custom_seq}}),
        operation="run",
    ).effective["problem"]
    assert eff_none_iseq["init_mode"] == "sequence"
    assert eff_none_iseq["init_sequences"] == custom_seq

    eff_seq_none_iv = resolve_config(
        config=sbp.build_config(init_mode="sequence", overrides={"problem.init_vars": None}),
        operation="run",
    ).effective["problem"]
    assert eff_seq_none_iv["init_mode"] == "sequence"
    assert eff_seq_none_iv["init_sequences"] == {var_id: wt_mut_seq}

    cfg_clear_iv = sbp.build_config(overrides={"problem.init_vars": None})
    assert cfg_clear_iv["problem"]["init_mode"] == "explicit"
    with pytest.raises(HallucinationLabError) as exc_clear:
        resolve_config(config=cfg_clear_iv, operation="run")
    assert exc_clear.value.diagnostic.code == ErrorCode.CONFIG
    assert "requires" in exc_clear.value.diagnostic.message

    # 6. Parsed manual-source overrides
    manual = sbp.build_config(
        overrides=[f"problem.init_vars_path={json.dumps(str(iv_file))}"],
    )
    assert manual["problem"]["init_mode"] == "explicit"
    assert manual["problem"]["init_vars_path"] == str(iv_file)
    assert "init_vars" not in manual["problem"]


def test_sbp_out_of_range_mutable_residues_gives_config_error_not_index_error(tmp_path: Path) -> None:
    """Out-of-range/empty mutable_residues_1based must raise CONFIG (never raw IndexError) across init modes."""
    from hallucination_lab.config import resolve_config

    data, _ = load_preset_data()
    seq = data["scaffold"]["sequence"]
    oob = len(seq) + 1
    iv_file = tmp_path / "sbp_init_1.json"
    iv_file.write_text(json.dumps({"sbp_site": [[0.0] * 20]}), encoding="utf-8")

    # 1. Default wt_noisy, sequence, and override init_mode='sequence' raise CONFIG on mutable_residues_1based
    for bad_mut in ([oob], [0], [-1], []):
        for kwargs in (
            {},
            {"init_mode": "sequence"},
            {"overrides": {"problem.init_mode": "sequence"}},
        ):
            with pytest.raises(HallucinationLabError) as exc:
                sbp.build_config(mutable_residues_1based=bad_mut, **kwargs)
            assert exc.value.diagnostic.code == ErrorCode.CONFIG, (bad_mut, kwargs)
            assert exc.value.diagnostic.field == "mutable_residues_1based", (bad_mut, kwargs)

    # 2. Non-wt_noisy/non-sequence paths also raise CONFIG (matching v3, never raw IndexError)
    for kwargs in (
        {"init_mode": "random"},
        {"overrides": {"problem.init_mode": "random"}},
        {"overrides": {"problem.init_vars_path": str(iv_file)}},
        {"overrides": {"problem.init_vars": {"sbp_site": [[0.0] * 20]}}},
        {"overrides": {"problem.init_sequences": {"sbp_site": "A"}}},
    ):
        with pytest.raises(HallucinationLabError) as exc_other:
            sbp.build_config(mutable_residues_1based=[oob], **kwargs)
        assert exc_other.value.diagnostic.code == ErrorCode.CONFIG, kwargs

    # 3. Custom-loss + hinge_enabled=False avoids IndexError; negative 0-based index caught by resolve_config (CONFIG)
    cfg_custom_zero = sbp.build_config(
        mutable_residues_1based=[0],
        hinge_enabled=False,
        init_mode="random",
        loss={"id": "custom.loss", "version": "1.0.0", "direction": "minimize", "params": {}},
    )
    with pytest.raises(HallucinationLabError) as exc_core:
        resolve_config(config=cfg_custom_zero, operation="run")
    assert exc_core.value.diagnostic.code == ErrorCode.CONFIG

    cfg_custom_oob = sbp.build_config(
        mutable_residues_1based=[oob],
        hinge_enabled=False,
        init_mode="random",
        loss={"id": "custom.loss", "version": "1.0.0", "direction": "minimize", "params": {}},
    )
    assert cfg_custom_oob["problem"]["states"][0]["design_bindings"][0]["residue_indices"] == [len(seq)]


    # 6. A parsed init_mode override still derives WT mutable sequence.
    seq_doc = sbp.build_config(overrides=['problem.init_mode="sequence"'])
    assert seq_doc["problem"]["init_mode"] == "sequence"
    wt_mut_seq = "".join(seq[r - 1] for r in data["scaffold"]["mutable_residues_1based"])
    assert seq_doc["problem"]["init_sequences"] == {"sbp_site": wt_mut_seq}


def test_sbp_hinge_residues_bounds_and_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Out-of-range/zero/negative hinge_residues_1based must raise CONFIG on hinge_residues_1based before indexing, while preserving valid, disabled, empty, and custom-loss semantics."""
    from hallucination_lab.config import resolve_config

    from hallucination_lab.applications.sbp import loss as sbp_loss

    data, _ = load_preset_data()
    seq = data["scaffold"]["sequence"]
    n = len(seq)
    oob = n + 1

    # 1. Upper OOB, zero, negative, and mixed illegal hinge residues raise CONFIG on hinge_residues_1based
    #    before normalize_sbp_loss_params is invoked (no IndexError and no Python negative-index wraparound).
    norm_calls: list[dict[str, object]] = []
    orig_norm = sbp_loss.normalize_sbp_loss_params

    def _spy_norm(*args: object, **kwargs: object) -> object:
        norm_calls.append(dict(kwargs))
        return orig_norm(*args, **kwargs)

    monkeypatch.setattr(sbp_loss, "normalize_sbp_loss_params", _spy_norm)
    for bad_hinge in ([oob], [0], [-1], [-oob], [102, 0], [102, oob]):
        for kwargs in (
            {},
            {"init_mode": "random"},
            {"init_mode": "sequence"},
        ):
            norm_calls.clear()
            with pytest.raises(HallucinationLabError) as exc:
                sbp.build_config(hinge_residues_1based=bad_hinge, **kwargs)
            assert exc.value.diagnostic.code == ErrorCode.CONFIG, (bad_hinge, kwargs)
            assert exc.value.diagnostic.field == "hinge_residues_1based", (bad_hinge, kwargs)
            assert not norm_calls, f"normalize_sbp_loss_params called before bounds check for {bad_hinge}"

    # Random init with matching OOB mutable + hinge also raises CONFIG on hinge_residues_1based (never IndexError)
    norm_calls.clear()
    with pytest.raises(HallucinationLabError) as exc_rand_mut:
        sbp.build_config(
            mutable_residues_1based=[oob],
            hinge_residues_1based=[oob],
            init_mode="random",
        )
    assert exc_rand_mut.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_rand_mut.value.diagnostic.field == "hinge_residues_1based"
    assert not norm_calls

    # Custom scaffold OOB / zero / negative hinge raises CONFIG on hinge_residues_1based
    custom_seq = "ACDEFGHIKL"
    custom_lig = {"kind": "smiles", "chain_id": "L", "smiles": "CCO"}
    for bad_hinge in ([len(custom_seq) + 1], [0], [-1]):
        norm_calls.clear()
        with pytest.raises(HallucinationLabError) as exc_cust:
            sbp.build_config(
                preset=None,
                sequence=custom_seq,
                mutable_residues_1based=[1, 5, 10],
                hinge_residues_1based=bad_hinge,
                ligand=custom_lig,
                apo_enabled=False,
                holo_enabled=False,
            )
        assert exc_cust.value.diagnostic.code == ErrorCode.CONFIG, bad_hinge
        assert exc_cust.value.diagnostic.field == "hinge_residues_1based", bad_hinge
        assert not norm_calls


    monkeypatch.undo()

    # 2. Valid custom hinge sites (preset subset and custom scaffold exact 1..N boundaries)
    cfg_valid_subset = sbp.build_config(hinge_residues_1based=[102, 237])
    lp = cfg_valid_subset["loss"]["params"]
    assert lp["hinge_enabled"] is True
    assert lp["hinge_residues_1based"] == [102, 237]
    assert lp["hinge_wt_aas"] == seq[101] + seq[236]
    resolve_config(config=cfg_valid_subset, operation="run")

    cfg_valid_bounds = sbp.build_config(
        preset=None,
        sequence=custom_seq,
        mutable_residues_1based=[1, 5, 10],
        hinge_residues_1based=[1, 10],
        ligand=custom_lig,
        apo_enabled=False,
        holo_enabled=False,
    )
    lp_b = cfg_valid_bounds["loss"]["params"]
    assert lp_b["hinge_enabled"] is True
    assert lp_b["hinge_residues_1based"] == [1, 10]
    assert lp_b["hinge_wt_aas"] == "AL"
    resolve_config(config=cfg_valid_bounds, operation="run")

    # 3. Empty hinge list and hinge_enabled=False preserve existing semantics
    cfg_empty_auto = sbp.build_config(hinge_residues_1based=[])
    assert cfg_empty_auto["loss"]["params"]["hinge_enabled"] is False
    assert cfg_empty_auto["loss"]["params"]["hinge_residues_1based"] == []
    assert "hinge_wt_aas" not in cfg_empty_auto["loss"]["params"]

    cfg_empty_explicit = sbp.build_config(hinge_residues_1based=[], hinge_enabled=True)
    assert cfg_empty_explicit["loss"]["params"]["hinge_enabled"] is True
    assert cfg_empty_explicit["loss"]["params"]["hinge_residues_1based"] == []
    assert "hinge_wt_aas" not in cfg_empty_explicit["loss"]["params"]

    for dis_hinge in ([102, 103], [oob]):
        cfg_dis = sbp.build_config(hinge_residues_1based=dis_hinge, hinge_enabled=False)
        assert cfg_dis["loss"]["params"]["hinge_enabled"] is False
        assert "hinge_wt_aas" not in cfg_dis["loss"]["params"]

    with pytest.raises(HallucinationLabError) as exc_dis_zero:
        sbp.build_config(hinge_residues_1based=[0], hinge_enabled=False)
    assert exc_dis_zero.value.diagnostic.code == ErrorCode.CONFIG

    # 4. Custom loss ignores built-in hinge sites even when OOB/zero/negative
    custom_loss = {"id": "custom.loss", "version": "1.0.0", "direction": "minimize", "params": {}}
    for ignored_hinge in ([oob], [0], [-1], []):
        cfg_cl = sbp.build_config(
            hinge_residues_1based=ignored_hinge,
            hinge_enabled=True,
            loss=custom_loss,
        )
        assert cfg_cl["loss"] == custom_loss


def test_custom_loss_replacement_not_overridden():
    from hallucination_lab.api.callbacks import bind_task

    custom = {"id": "examples.custom_loss", "version": "1.0.0", "params": {}, "direction": "minimize"}
    config, bindings = bind_task(sbp.build_config(loss=custom), {})
    assert bindings.opt_loss is None
    assert config["loss"] == custom
    _, defaults = bind_task(sbp.build_config(), {})
    assert isinstance(defaults.opt_loss, SbpDesignLoss)


def test_default_and_example_model_flags_and_loss_id_override_reset():
    config = sbp.build_config()
    assert not config["model"].keys() & {"implementation", "cuda_grad_precision", "compute_backend"}
    for params in ({"alpha": 0.5}, {}):
        custom = sbp.build_config(overrides={"loss.id": "my.custom_loss", "loss.params": params})
        assert custom["loss"]["id"] == "my.custom_loss"
        assert custom["loss"]["params"] == params
        assert "comparability_scope" not in custom["loss"]

    changed = sbp.build_config(overrides={"loss.id": sbp.LOSS_ID, "loss.params.holo_weight": 1.25})
    assert changed["loss"]["params"]["holo_weight"] == 1.25
    assert changed["loss"]["params"]["apo_enabled"] is True


def test_illegal_seeds_and_root_seed_rejected():
    for seed, text in ((True, "true"), (3.75, "3.75"), (-1, "-1")):
        for options in (
            {"root_seed": seed},
            {"overrides": {"run.root_seed": seed}},
            {"overrides": [f"run.root_seed={text}"]},
        ):
            with pytest.raises(HallucinationLabError) as exc:
                sbp.build_config(**options)
            assert exc.value.diagnostic.code == ErrorCode.CONFIG
