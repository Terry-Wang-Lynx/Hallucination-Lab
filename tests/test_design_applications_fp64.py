"""Isolated FP64 math parity, finite-difference gradient, NaN safety, and chain-order tests for VHH, Binder, and Pocket losses.

Run in a separate Python process from default-precision suites per AGENTS.md;
each test also scopes ``jax.enable_x64()`` cleanly so x64 never leaks.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hallucination_lab.applications import binder, denovo, ligand_binder, multichain, pocket, vhh
from hallucination_lab.applications._common import AF3_DISTOGRAM_EDGES_A
from hallucination_lab.contracts import (
    ChainSpec,
    DistogramOutput,
    LigandSpec,
    LossInput,
    StateLossView,
    StateTopologyMap,
)


def _make_synthetic_loss_input(
    state_id: str,
    chains: list[tuple[str, str, int]],
    logits_np: np.ndarray,
    *,
    pair_valid_mask_np: np.ndarray | None = None,
) -> LossInput:
    """Build a synthetic LossInput from [(chain_id, kind, num_tokens), ...] and logits."""
    import jax
    import jax.numpy as jnp

    n_tok = int(logits_np.shape[0])
    dtype = jnp.float64 if logits_np.dtype == np.float64 else jnp.float32
    chain_specs: list[ChainSpec] = []
    t_cur = 0
    r_cur = 0
    for cid, kind, length in chains:
        if kind == "protein":
            cs = ChainSpec(
                chain_id=cid,
                kind="protein",
                business_entity_id=f"ent_{cid}",
                copy_index=1,
                token_span=(t_cur, t_cur + length),
                residue_span=(r_cur, r_cur + length),
            )
            r_cur += length
        else:
            cs = ChainSpec(
                chain_id=cid,
                kind="ligand",
                business_entity_id=f"ent_{cid}",
                copy_index=1,
                token_span=(t_cur, t_cur + length),
                residue_span=None,
                ligand_spec=LigandSpec(kind="ccd", ccd_ids=("HCY",)),
            )
        t_cur += length
        chain_specs.append(cs)
    assert t_cur == n_tok

    logits = jnp.asarray(logits_np, dtype=dtype)
    probs = jax.nn.softmax(logits, axis=-1)
    pvm = jnp.ones((n_tok, n_tok), dtype=jnp.bool_) if pair_valid_mask_np is None else jnp.asarray(pair_valid_mask_np, dtype=jnp.bool_)
    dgram = DistogramOutput(
        logits=logits,
        probs=probs,
        bin_edges=jnp.asarray(AF3_DISTOGRAM_EDGES_A, dtype=dtype),
        contact_probs=jnp.sum(probs[..., :19], axis=-1),
        pair_valid_mask=pvm,
        topology_digest="topo_syn",
        atom_map_digest="atom_syn",
        identity_digest="id_syn",
    )
    res_to_chain = tuple(c.chain_id for c in chain_specs if c.kind == "protein" for _ in range(c.token_span[1] - c.token_span[0]))
    res_to_tok = tuple(t for c in chain_specs if c.kind == "protein" for t in range(c.token_span[0], c.token_span[1]))
    tok_to_chain = tuple(c.chain_id for c in chain_specs for _ in range(c.token_span[1] - c.token_span[0]))
    tok_to_res = tuple((r_idx if c.kind == "protein" else -1) for c in chain_specs for r_idx in range(c.token_span[1] - c.token_span[0]))
    topo = StateTopologyMap(
        state_id=state_id,
        chains=tuple(chain_specs),
        residue_to_chain=res_to_chain,
        residue_to_token=res_to_tok,
        token_to_chain=tok_to_chain,
        token_to_residue=tok_to_res,
        design_bindings=(),
        num_residues=r_cur,
        num_tokens=n_tok,
        topology_digest="topo_syn",
    )
    view = StateLossView(
        state_id=state_id,
        forward_out=None,  # type: ignore[arg-type]
        distogram=dgram,
        topology_map=topo,
        atom_map=None,  # type: ignore[arg-type]
        identity_features=None,  # type: ignore[arg-type]
        masks=None,  # type: ignore[arg-type]
        seq_binding=None,
        static_context={},
        reference_structures={},
    )
    return LossInput(states={state_id: view}, seq_rep=None, design_vars={}, sched_params={}, loss_cfg={})


def _np_softmax(z: np.ndarray) -> np.ndarray:
    m = np.max(z, axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _np_binary_nll(z: np.ndarray, bin_mask: np.ndarray) -> np.ndarray:
    p = _np_softmax(z)
    return -np.log(np.sum(p * bin_mask, axis=-1) + 1e-8)


def _np_smallest_mean(vals: np.ndarray, mask: np.ndarray, k: int, axis: int = -1) -> np.ndarray:
    masked = np.where(mask, vals, np.inf)
    s = np.sort(masked, axis=axis)
    k_eff = min(max(k, 1), s.shape[axis])
    sel = np.take(s, np.arange(k_eff), axis=axis)
    valid = np.isfinite(sel)
    return np.sum(np.where(valid, sel, 0.0), axis=axis) / (np.sum(valid, axis=axis) + 1e-8)


def _np_masked_mean(vals: np.ndarray, mask: np.ndarray) -> float:
    return float(np.sum(np.where(mask, vals, 0.0)) / (np.sum(mask) + 1e-8))


def _np_norm_entropy(z: np.ndarray) -> np.ndarray:
    m = np.max(z, axis=-1, keepdims=True)
    lse = m + np.log(np.sum(np.exp(z - m), axis=-1, keepdims=True))
    p = np.exp(z - lse)
    logp = z - lse
    return -np.sum(p * logp, axis=-1) / math.log(z.shape[-1])


def test_vhh_hdc_loss_fp64_parity_gradients_and_invariance() -> None:
    jax = pytest.importorskip("jax")
    prev_x64 = bool(jax.config.x64_enabled)
    with jax.enable_x64():
        _run_vhh_hdc_fp64(jax)
    assert bool(jax.config.x64_enabled) == prev_x64


def _run_vhh_hdc_fp64(jax: Any) -> None:
    import jax.numpy as jnp

    rng = np.random.default_rng(101)
    n_tgt, n_vhh = 18, 24
    n_tok = n_tgt + n_vhh
    logits = rng.normal(0.0, 0.8, size=(n_tok, n_tok, 64)).astype(np.float64)
    cdr_1b = [4, 5, 6, 10, 11, 12, 17, 18, 19, 20]
    hotspots_1b = [3, 8, 12, 15]

    loss_fn = vhh.build_vhh_loss(
        state_id="vhh_hel",
        vhh_chain_id="B",
        target_chain_ids=["A"],
        cdr_residues_1based=cdr_1b,
        hotspot_residues_1based={"A": hotspots_1b},
        loss_dtype="float64",
    )
    li = _make_synthetic_loss_input("vhh_hel", [("A", "protein", n_tgt), ("B", "protein", n_vhh)], logits)
    out = loss_fn.compute(li)

    lower = np.concatenate([[0.0], np.asarray(AF3_DISTOGRAM_EDGES_A, dtype=np.float64)])
    valid = ~np.eye(n_tok, dtype=bool)
    tgt = np.zeros(n_tok, dtype=bool); tgt[:n_tgt] = True
    vhh_m = np.zeros(n_tok, dtype=bool); vhh_m[n_tgt:] = True
    cdr_m = np.zeros(n_tok, dtype=bool)
    for r in cdr_1b:
        cdr_m[n_tgt + r - 1] = True
    fr_m = vhh_m & (~cdr_m)
    hot_m = np.zeros(n_tok, dtype=bool)
    for r in hotspots_1b:
        hot_m[r - 1] = True
    pos = np.zeros(n_tok, dtype=np.int32)
    pos[n_tgt:] = np.arange(n_vhh)

    c14 = _np_binary_nll(logits, (lower < 14.0).astype(np.float64))
    intra_pairs = vhh_m[:, None] & vhh_m[None, :] & (np.abs(pos[:, None] - pos[None, :]) >= 9) & valid
    intra_nll = _np_masked_mean(_np_smallest_mean(c14, intra_pairs, 2), vhh_m & np.any(intra_pairs, axis=-1))

    c20 = _np_binary_nll(logits, (lower < 20.0).astype(np.float64))
    hot_pairs = hot_m[:, None] & cdr_m[None, :] & valid
    hot_nll = _np_masked_mean(_np_smallest_mean(c20, hot_pairs, 10), hot_m & np.any(hot_pairs, axis=-1))

    fr_pairs = tgt[:, None] & fr_m[None, :] & valid
    fr_contact = _np_masked_mean(_np_smallest_mean(c20, fr_pairs, 10), tgt & np.any(fr_pairs, axis=-1))
    fr_avoid = max(0.0, 1.0 - fr_contact)

    ln64 = math.log(64.0)
    exp_total = 0.50 * (hot_nll / ln64) + 0.30 * (fr_avoid / ln64) + 0.20 * (intra_nll / ln64)
    assert abs(float(out.total_loss) - exp_total) < 1e-12
    assert abs(float(out.terms["patch_contact"]) - hot_nll / ln64) < 1e-12
    assert abs(float(out.terms["cdr_localization"]) - fr_avoid / ln64) < 1e-12
    assert abs(float(out.terms["intra_consistency"]) - intra_nll / ln64) < 1e-12

    perm = list(range(n_tgt, n_tok)) + list(range(0, n_tgt))
    logits_swapped = logits[np.ix_(perm, perm, np.arange(64))]
    li_swapped = _make_synthetic_loss_input("vhh_hel", [("B", "protein", n_vhh), ("A", "protein", n_tgt)], logits_swapped)
    out_swapped = loss_fn.compute(li_swapped)
    assert abs(float(out_swapped.total_loss) - float(out.total_loss)) < 1e-12

    def scalar_fn(z_jax):
        st = li.states["vhh_hel"]; dg = st.distogram
        new_dg = DistogramOutput(
            logits=z_jax, probs=jax.nn.softmax(z_jax, axis=-1), bin_edges=dg.bin_edges,
            contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
            topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest, identity_digest=dg.identity_digest,
        )
        return loss_fn.compute(LossInput(states={"vhh_hel": StateLossView(state_id="vhh_hel", forward_out=None, distogram=new_dg, topology_map=st.topology_map, atom_map=None, identity_features=None, masks=None, seq_binding=None, static_context={}, reference_structures={})}, seq_rep=None, design_vars={}, sched_params={}, loss_cfg={})).total_loss

    g = np.asarray(jax.grad(scalar_fn)(jnp.asarray(logits)))
    assert np.all(np.isfinite(g))
    eps = 1e-6
    for idx_t in [(2, n_tgt + 4, 10), (n_tgt + 1, n_tgt + 15, 25), (0, n_tgt + 1, 5)]:
        zp = logits.copy(); zp[idx_t] += eps
        zm = logits.copy(); zm[idx_t] -= eps
        fd = (float(scalar_fn(jnp.asarray(zp))) - float(scalar_fn(jnp.asarray(zm)))) / (2 * eps)
        assert abs(g[idx_t] - fd) < 1e-5, f"Grad mismatch at {idx_t}: analytic={g[idx_t]} fd={fd}"

    loss_small = vhh.build_vhh_loss(
        state_id="vhh_hel", vhh_chain_id="B", target_chain_ids=["A"],
        cdr_residues_1based=[2, 3, 4], hotspot_residues_1based={"A": [1]},
        intra_seqsep=99, loss_dtype="float64",
    )
    li_s = _make_synthetic_loss_input("vhh_hel", [("A", "protein", 4), ("B", "protein", 6)], np.zeros((10, 10, 64), dtype=np.float64))

    def small_fn(z_jax):
        st = li_s.states["vhh_hel"]; dg = st.distogram
        new_dg = DistogramOutput(logits=z_jax, probs=jax.nn.softmax(z_jax, axis=-1), bin_edges=dg.bin_edges,
            contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
            topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest, identity_digest=dg.identity_digest)
        return loss_small.compute(LossInput(states={"vhh_hel": StateLossView(state_id="vhh_hel", forward_out=None, distogram=new_dg, topology_map=st.topology_map, atom_map=None, identity_features=None, masks=None, seq_binding=None, static_context={}, reference_structures={})}, seq_rep=None, design_vars={}, sched_params={}, loss_cfg={})).total_loss

    z_small = jnp.asarray(rng.normal(0.0, 0.5, size=(10, 10, 64)), dtype=jnp.float64)
    val_s, grad_s = jax.value_and_grad(small_fn)(z_small)
    assert np.isfinite(float(val_s)) and np.all(np.isfinite(np.asarray(grad_s)))


def test_binder_loss_fp64_parity_and_gradients() -> None:
    jax = pytest.importorskip("jax")
    prev_x64 = bool(jax.config.x64_enabled)
    with jax.enable_x64():
        _run_binder_fp64(jax)
    assert bool(jax.config.x64_enabled) == prev_x64


def _run_binder_fp64(jax: Any) -> None:
    import jax.numpy as jnp

    rng = np.random.default_rng(202)
    n_t1, n_t2, n_b = 10, 8, 16
    n_tok = n_t1 + n_t2 + n_b
    logits = rng.normal(0.0, 0.7, size=(n_tok, n_tok, 64)).astype(np.float64)
    lower = np.concatenate([[0.0], np.asarray(AF3_DISTOGRAM_EDGES_A, dtype=np.float64)])
    valid = ~np.eye(n_tok, dtype=bool)
    ln64 = math.log(64.0)

    for hotspots in ({"A": [2, 5], "C": [3, 7]}, None):
        loss_fn = binder.build_binder_loss(
            state_id="binder_st", binder_chain_id="B", target_chain_ids=["A", "C"],
            hotspot_residues_1based=hotspots, loss_dtype="float64",
        )
        li = _make_synthetic_loss_input("binder_st", [("A", "protein", n_t1), ("C", "protein", n_t2), ("B", "protein", n_b)], logits)
        out = loss_fn.compute(li)

        tgt = np.zeros(n_tok, dtype=bool); tgt[: n_t1 + n_t2] = True
        bm = np.zeros(n_tok, dtype=bool); bm[n_t1 + n_t2 :] = True
        site = np.zeros(n_tok, dtype=bool)
        if hotspots is None:
            site = tgt.copy()
        else:
            for r in hotspots["A"]:
                site[r - 1] = True
            for r in hotspots["C"]:
                site[n_t1 + r - 1] = True
        pos = np.zeros(n_tok, dtype=np.int32)
        pos[n_t1 + n_t2 :] = np.arange(n_b)

        c14 = _np_binary_nll(logits, (lower < 14.0).astype(np.float64))
        if hotspots is not None:
            ip = site[:, None] & bm[None, :] & valid
            iface_nll = _np_masked_mean(_np_smallest_mean(c14, ip, 8), site & np.any(ip, axis=-1))
        else:
            bt = bm[:, None] & tgt[None, :] & valid
            per_b = _np_smallest_mean(c14, bt, 2)
            iface_nll = float(_np_smallest_mean(per_b, bm & np.any(bt, axis=-1), 12, axis=0))

        intra_p = bm[:, None] & bm[None, :] & (np.abs(pos[:, None] - pos[None, :]) >= 9) & valid
        intra_nll = _np_masked_mean(_np_smallest_mean(c14, intra_p, 2), bm & np.any(intra_p, axis=-1))
        ent = _np_norm_entropy(logits)
        iface_ent = _np_masked_mean(ent, site[:, None] & bm[None, :] & valid)
        exp_tot = 0.50 * (iface_nll / ln64) + 0.30 * (intra_nll / ln64) + 0.20 * iface_ent
        assert abs(float(out.total_loss) - exp_tot) < 1e-12

        def scalar_fn(z_jax):
            st = li.states["binder_st"]; dg = st.distogram
            new_dg = DistogramOutput(logits=z_jax, probs=jax.nn.softmax(z_jax, axis=-1), bin_edges=dg.bin_edges,
                contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
                topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest, identity_digest=dg.identity_digest)
            return loss_fn.compute(LossInput(states={"binder_st": StateLossView(state_id="binder_st", forward_out=None, distogram=new_dg, topology_map=st.topology_map, atom_map=None, identity_features=None, masks=None, seq_binding=None, static_context={}, reference_structures={})}, seq_rep=None, design_vars={}, sched_params={}, loss_cfg={})).total_loss

        g = np.asarray(jax.grad(scalar_fn)(jnp.asarray(logits)))
        assert np.all(np.isfinite(g))
        eps = 1e-6
        for idx_t in ((1, n_t1 + n_t2 + 2, 8), (n_t1 + n_t2 + 1, n_t1 + n_t2 + 12, 15)):
            zp = logits.copy(); zp[idx_t] += eps
            zm = logits.copy(); zm[idx_t] -= eps
            fd = (float(scalar_fn(jnp.asarray(zp))) - float(scalar_fn(jnp.asarray(zm)))) / (2 * eps)
            assert abs(g[idx_t] - fd) < 1e-5


def test_pocket_loss_fp64_parity_and_gradients(tmp_path: Path) -> None:
    jax = pytest.importorskip("jax")
    prev_x64 = bool(jax.config.x64_enabled)
    with jax.enable_x64():
        _run_pocket_fp64(jax, tmp_path)
    assert bool(jax.config.x64_enabled) == prev_x64


def _run_pocket_fp64(jax: Any, tmp_path: Path) -> None:
    import jax.numpy as jnp

    pdb_p = tmp_path / "mini.pdb"
    aa1to3 = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL"}
    lines = []
    atom_id = 1
    for ch, seq, x0 in (("A", "ACDEFGHIK", 0.0), ("B", "LMNPQRSTV", 6.0)):
        for r1, aa in enumerate(seq, start=1):
            x, y, z = x0, float(r1) * 1.5, 0.0
            aname = "CA" if aa == "G" else "CB"
            lines.append(f"ATOM  {atom_id:5d}  {aname:<3s} {aa1to3[aa]} {ch}{r1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C\n")
            atom_id += 1
    pdb_p.write_text("".join(lines), encoding="utf-8")
    pairs = pocket.extract_reference_scaffold_pairs(
        pdb_p, {"A": "ACDEFGHIK", "B": "LMNPQRSTV"}, excluded_residues_by_chain_1based={"A": [2, 3, 5], "B": [4, 6]}
    )

    rng = np.random.default_rng(303)
    chains = [("A", "protein", 9), ("B", "protein", 9), ("C", "ligand", 5), ("D", "ligand", 4)]
    n_tok = 27
    logits = rng.normal(0.0, 0.7, size=(n_tok, n_tok, 64)).astype(np.float64)
    lower = np.concatenate([[0.0], np.asarray(AF3_DISTOGRAM_EDGES_A, dtype=np.float64)])
    valid = ~np.eye(n_tok, dtype=bool)
    ln64 = math.log(64.0)
    c_mask = ((lower >= 2.3125) & (lower < 8.0)).astype(np.float64)
    assert c_mask[0] == 0.0 and c_mask[1] == 1.0

    for ref_pairs in (pairs[:12], []):
        loss_fn = pocket.build_pocket_loss(
            state_id="pk_st",
            pocket_residues_1based={"A": [2, 3, 5], "B": [4, 6]},
            ligand_chain_ids=["C", "D"],
            ligand_pocket_map={"C": {"A": [2, 3], "B": [4]}, "D": {"A": [5], "B": [6]}},
            reference_scaffold_pairs=ref_pairs,
            scaffold_weight=0.25 if ref_pairs else 0.0,
            loss_dtype="float64",
        )
        li = _make_synthetic_loss_input("pk_st", chains, logits)
        out = loss_fn.compute(li)

        c_nll = _np_binary_nll(logits, c_mask)
        ent = _np_norm_entropy(logits)
        sub_defs = [([1, 2, 9 + 3], list(range(18, 23))), ([4, 9 + 5], list(range(23, 27)))]
        pc_list, lc_list, pe_list = [], [], []
        for p_idxs, l_idxs in sub_defs:
            pm = np.zeros(n_tok, dtype=bool); pm[p_idxs] = True
            lm = np.zeros(n_tok, dtype=bool); lm[l_idxs] = True
            pl = pm[:, None] & lm[None, :] & valid
            lp = lm[:, None] & pm[None, :] & valid
            pc_list.append(_np_masked_mean(_np_smallest_mean(c_nll, pl, 3), pm & np.any(pl, axis=-1)))
            lc_list.append(_np_masked_mean(_np_smallest_mean(c_nll, lp, 2), lm & np.any(lp, axis=-1)))
            pe_list.append(_np_masked_mean(ent, pl))
        pc_ref = float(np.mean(pc_list)) / ln64
        lc_ref = float(np.mean(lc_list)) / ln64
        pe_ref = float(np.mean(pe_list))
        if ref_pairs:
            offsets = {"A": 0, "B": 9}
            ce_vals = []
            for c1, r1, c2, r2, b in ref_pairs:
                i, j = offsets[c1] + r1 - 1, offsets[c2] + r2 - 1
                z = logits[i, j]
                lse = np.max(z) + np.log(np.sum(np.exp(z - np.max(z))))
                ce_vals.append(-(z[b] - lse))
            sc_ref = _np_masked_mean(np.asarray(ce_vals, dtype=np.float64), np.ones(len(ce_vals), dtype=bool)) / ln64
        else:
            sc_ref = 0.0
            assert float(out.terms["scaffold_preservation"]) == 0.0
        exp_tot = 0.45 * pc_ref + 0.35 * lc_ref + 0.20 * pe_ref + (0.25 * sc_ref if ref_pairs else 0.0)
        assert abs(float(out.total_loss) - exp_tot) < 1e-12

        def scalar_fn(z_jax):
            st = li.states["pk_st"]; dg = st.distogram
            new_dg = DistogramOutput(logits=z_jax, probs=jax.nn.softmax(z_jax, axis=-1), bin_edges=dg.bin_edges,
                contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
                topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest, identity_digest=dg.identity_digest)
            return loss_fn.compute(LossInput(states={"pk_st": StateLossView(state_id="pk_st", forward_out=None, distogram=new_dg, topology_map=st.topology_map, atom_map=None, identity_features=None, masks=None, seq_binding=None, static_context={}, reference_structures={})}, seq_rep=None, design_vars={}, sched_params={}, loss_cfg={})).total_loss

        g = np.asarray(jax.grad(scalar_fn)(jnp.asarray(logits)))
        assert np.all(np.isfinite(g))
        eps = 1e-6
        for idx_t in ((1, 19, 5), (20, 1, 0), (24, 14, 10)):
            zp = logits.copy(); zp[idx_t] += eps
            zm = logits.copy(); zm[idx_t] -= eps
            fd = (float(scalar_fn(jnp.asarray(zp))) - float(scalar_fn(jnp.asarray(zm)))) / (2 * eps)
            assert abs(g[idx_t] - fd) < 1e-5

    # Verify jax.jit traceability and exact eager parity when bin_edges is a dynamic JAX tracer
    li_jit_base = _make_synthetic_loss_input("pk_st", chains, logits)
    loss_jit_fn = pocket.build_pocket_loss(
        state_id="pk_st",
        pocket_residues_1based={"A": [2, 3, 5], "B": [4, 6]},
        ligand_chain_ids=["C", "D"],
        ligand_pocket_map={"C": {"A": [2, 3], "B": [4]}, "D": {"A": [5], "B": [6]}},
        reference_scaffold_pairs=pairs[:12],
        scaffold_weight=0.25,
        loss_dtype="float64",
    )

    def _eval_with_dynamic_edges(z_jax, edges_jax):
        st = li_jit_base.states["pk_st"]
        dg = st.distogram
        new_dg = DistogramOutput(
            logits=z_jax,
            probs=jax.nn.softmax(z_jax, axis=-1),
            bin_edges=edges_jax,
            contact_probs=dg.contact_probs,
            pair_valid_mask=dg.pair_valid_mask,
            topology_digest=dg.topology_digest,
            atom_map_digest=dg.atom_map_digest,
            identity_digest=dg.identity_digest,
        )
        return loss_jit_fn.compute(
            LossInput(
                states={
                    "pk_st": StateLossView(
                        state_id="pk_st",
                        forward_out=None,
                        distogram=new_dg,
                        topology_map=st.topology_map,
                        atom_map=None,
                        identity_features=None,
                        masks=None,
                        seq_binding=None,
                        static_context={},
                        reference_structures={},
                    )
                },
                seq_rep=None,
                design_vars={},
                sched_params={},
                loss_cfg={},
            )
        ).total_loss

    z_j = jnp.asarray(logits, dtype=jnp.float64)
    e_j = jnp.asarray(AF3_DISTOGRAM_EDGES_A, dtype=jnp.float64)
    eager_val, eager_grad = jax.value_and_grad(_eval_with_dynamic_edges)(z_j, e_j)
    jit_val, jit_grad = jax.jit(jax.value_and_grad(_eval_with_dynamic_edges))(z_j, e_j)
    assert abs(float(jit_val) - float(eager_val)) < 1e-12
    assert float(jnp.max(jnp.abs(jit_grad - eager_grad))) < 1e-12

    # Runtime topology contract validation on direct PocketDesignLoss with mismatched chain / out-of-range residue
    from hallucination_lab.contracts import ErrorCode, HallucinationLabError

    li_base = _make_synthetic_loss_input("pk_st", chains, logits)
    bad_chain_loss = pocket.build_pocket_loss(
        state_id="pk_st",
        pocket_residues_1based={"A": [2, 3]},
        ligand_chain_ids=["C"],
        reference_scaffold_pairs=[["Z", 1, "A", 8, 10]],
        loss_dtype="float64",
    )
    with pytest.raises(HallucinationLabError) as exc_rt_chain:
        bad_chain_loss.compute(li_base)
    assert exc_rt_chain.value.diagnostic.code == ErrorCode.CONTRACT
    assert exc_rt_chain.value.diagnostic.field == "reference_scaffold_pairs"

    bad_oob_loss = pocket.build_pocket_loss(
        state_id="pk_st",
        pocket_residues_1based={"A": [2, 3]},
        ligand_chain_ids=["C"],
        reference_scaffold_pairs=[["A", 1, "A", 99, 10]],
        loss_dtype="float64",
    )
    with pytest.raises(HallucinationLabError) as exc_rt_oob:
        bad_oob_loss.compute(li_base)
    assert exc_rt_oob.value.diagnostic.code == ErrorCode.CONTRACT
    assert exc_rt_oob.value.diagnostic.field == "reference_scaffold_pairs"


def _independent_np_multichain_ref(
    logits: np.ndarray,
    spans: dict[str, tuple[int, int]],
    chain_ids: list[str],
    interactions: list[list[str]],
    *,
    pair_valid_mask: np.ndarray,
    lower_edges: np.ndarray,
    inter_weight: float = 0.50,
    intra_weight: float = 0.30,
    entropy_weight: float = 0.20,
    interaction_weights: list[float] | None = None,
    inter_cutoff_A: float = 14.0,
    inter_top_k: int = 2,
    inter_patch_size: int = 12,
    intra_cutoff_A: float = 14.0,
    intra_top_k: int = 2,
    intra_seqsep: int = 9,
) -> tuple[float, dict[str, float]]:
    """Independent pure-NumPy FP64 reference directly from the Multi-chain Design specification."""
    n_tok, _, n_bins = logits.shape
    assert n_bins == 64
    ln64 = math.log(64.0)

    # Numerically stable softmax & log_softmax from scratch
    z_max = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - z_max
    exp_z = np.exp(shifted)
    sum_exp = np.sum(exp_z, axis=-1, keepdims=True)
    probs = exp_z / sum_exp
    log_probs = shifted - np.log(sum_exp)

    ent_mat = -np.sum(probs * log_probs, axis=-1) / ln64
    inter_bin_mask = (lower_edges < inter_cutoff_A).astype(np.float64)
    intra_bin_mask = (lower_edges < intra_cutoff_A).astype(np.float64)
    c_inter = -np.log(np.sum(probs * inter_bin_mask, axis=-1) + 1e-8)
    c_intra = -np.log(np.sum(probs * intra_bin_mask, axis=-1) + 1e-8)

    valid = pair_valid_mask.astype(bool) & (~np.eye(n_tok, dtype=bool))

    def _dir_patch_nll(src: str, dst: str) -> tuple[float, bool]:
        s0, s1 = spans[src]
        d0, d1 = spans[dst]
        per_res_vals: list[float] = []
        for i in range(s0, s1):
            row_vals = [float(c_inter[i, j]) for j in range(d0, d1) if valid[i, j]]
            if not row_vals:
                continue
            row_vals.sort()
            chosen = row_vals[:inter_top_k]
            per_res_vals.append(sum(chosen) / (len(chosen) + 1e-8))
        if not per_res_vals:
            return 0.0, False
        per_res_vals.sort()
        patch = per_res_vals[:inter_patch_size]
        return sum(patch) / (len(patch) + 1e-8), True

    terms: dict[str, float] = {}
    edge_nlls: list[float] = []
    edge_ents: list[float] = []
    edge_active: list[bool] = []
    for u, v in interactions:
        nll_uv, has_uv = _dir_patch_nll(u, v)
        nll_vu, has_vu = _dir_patch_nll(v, u)
        cnt = int(has_uv) + int(has_vu)
        e_nll = ((nll_uv if has_uv else 0.0) + (nll_vu if has_vu else 0.0)) / cnt if cnt > 0 else 0.0

        u0, u1 = spans[u]
        v0, v1 = spans[v]
        ent_vals = [float(ent_mat[i, j]) for i in range(u0, u1) for j in range(v0, v1) if valid[i, j]]
        ent_vals += [float(ent_mat[j, i]) for j in range(v0, v1) for i in range(u0, u1) if valid[j, i]]
        e_ent = sum(ent_vals) / (len(ent_vals) + 1e-8) if ent_vals else 0.0

        edge_nlls.append(e_nll)
        edge_ents.append(e_ent)
        edge_active.append(has_uv or has_vu)
        terms[f"inter_contact:{u}-{v}"] = e_nll / ln64
        terms[f"interface_entropy:{u}-{v}"] = e_ent

    if interaction_weights is None:
        ew = [1.0 / len(interactions)] * len(interactions)
    else:
        s_iw = sum(interaction_weights)
        ew = [w / s_iw for w in interaction_weights]
    active_w_sum = sum(w for w, ok in zip(ew, edge_active) if ok)
    inter_nll = sum(w * x for w, x, ok in zip(ew, edge_nlls, edge_active) if ok) / active_w_sum if active_w_sum > 0 else 0.0
    iface_ent = sum(w * x for w, x, ok in zip(ew, edge_ents, edge_active) if ok) / active_w_sum if active_w_sum > 0 else 0.0

    chain_nlls: list[float] = []
    chain_active: list[bool] = []
    for cid in chain_ids:
        c0, c1 = spans[cid]
        res_vals: list[float] = []
        for local_i, i in enumerate(range(c0, c1)):
            row_vals = [
                float(c_intra[i, j])
                for local_j, j in enumerate(range(c0, c1))
                if abs(local_i - local_j) >= intra_seqsep and valid[i, j]
            ]
            if not row_vals:
                continue
            row_vals.sort()
            chosen = row_vals[:intra_top_k]
            res_vals.append(sum(chosen) / (len(chosen) + 1e-8))
        c_nll = sum(res_vals) / (len(res_vals) + 1e-8) if res_vals else 0.0
        chain_nlls.append(c_nll)
        chain_active.append(bool(res_vals))
        terms[f"intra_contact:{cid}"] = c_nll / ln64

    n_valid_chains = sum(1 for ok in chain_active if ok)
    intra_nll = sum(x for x, ok in zip(chain_nlls, chain_active) if ok) / n_valid_chains if n_valid_chains > 0 else 0.0

    terms["inter_contact_nll"] = inter_nll
    terms["intra_contact_nll"] = intra_nll
    terms["inter_contact"] = inter_nll / ln64
    terms["intra_contact"] = intra_nll / ln64
    terms["interface_entropy"] = iface_ent
    total = inter_weight * terms["inter_contact"] + intra_weight * terms["intra_contact"] + entropy_weight * iface_ent
    return total, terms


def test_multichain_loss_fp64_parity_gradients_and_invariants() -> None:
    jax = pytest.importorskip("jax")
    prev_x64 = bool(jax.config.x64_enabled)
    with jax.enable_x64():
        _run_multichain_fp64(jax)
    assert bool(jax.config.x64_enabled) == prev_x64


def _run_multichain_fp64(jax: Any) -> None:
    import jax.numpy as jnp
    from hallucination_lab.contracts import ErrorCode, HallucinationLabError

    rng = np.random.default_rng(505)
    # 4 chains (including one short chain < inter_patch_size=12 and < intra_seqsep=9? Let us test both normal + short + padding!)
    # First test: 4-chain A2B2-like topology with 15, 11, 14, 16 residues + 6 padding tokens (total 62 tokens)
    chain_defs = [("A", "protein", 15), ("C", "protein", 11), ("B", "protein", 14), ("D", "protein", 16)]
    n_real = sum(x[2] for x in chain_defs)
    n_pad = 6
    n_tok = n_real + n_pad
    spans = {"A": (0, 15), "C": (15, 26), "B": (26, 40), "D": (40, 56)}

    # Intentionally ASYMMETRIC logits to test bidirectional averaging and undirected entropy rigorously
    logits = rng.normal(0.0, 0.75, size=(n_tok, n_tok, 64)).astype(np.float64)
    pvm = np.ones((n_tok, n_tok), dtype=bool)
    # Mask out all padding tokens AND a few internal residues to verify original seqsep & masking
    pvm[n_real:, :] = False
    pvm[:, n_real:] = False
    pvm[4, :] = False
    pvm[:, 4] = False
    pvm[15 + 3, 26 + 5] = False  # single asymmetric entry masked out

    lower = np.concatenate([[0.0], np.asarray(AF3_DISTOGRAM_EDGES_A, dtype=np.float64)])
    interactions = [["A", "B"], ["A", "D"], ["C", "B"], ["C", "D"]]

    def _build_padded_li(cdefs, z_np, mask_np, state_id="mc_fp64"):
        chain_specs: list[ChainSpec] = []
        t_cur = 0
        for cid, kind, length in cdefs:
            chain_specs.append(
                ChainSpec(
                    chain_id=cid,
                    kind="protein",
                    business_entity_id=f"ent_{cid}",
                    copy_index=1,
                    token_span=(t_cur, t_cur + length),
                    residue_span=(t_cur, t_cur + length),
                )
            )
            t_cur += length
        z_j = jnp.asarray(z_np, dtype=jnp.float64)
        p_j = jax.nn.softmax(z_j, axis=-1)
        dg = DistogramOutput(
            logits=z_j,
            probs=p_j,
            bin_edges=jnp.asarray(AF3_DISTOGRAM_EDGES_A, dtype=jnp.float64),
            contact_probs=jnp.sum(p_j[..., :19], axis=-1),
            pair_valid_mask=jnp.asarray(mask_np, dtype=jnp.bool_),
            topology_digest="topo_mc",
            atom_map_digest="atom_mc",
            identity_digest="id_mc",
        )
        topo = StateTopologyMap(
            state_id=state_id,
            chains=tuple(chain_specs),
            residue_to_chain=tuple(c.chain_id for c in chain_specs for _ in range(c.token_span[1] - c.token_span[0])),
            residue_to_token=tuple(t for c in chain_specs for t in range(c.token_span[0], c.token_span[1])),
            token_to_chain=tuple(c.chain_id for c in chain_specs for _ in range(c.token_span[1] - c.token_span[0])),
            token_to_residue=tuple(r for c in chain_specs for r in range(c.token_span[1] - c.token_span[0])),
            design_bindings=(),
            num_residues=t_cur,
            num_tokens=t_cur,
            topology_digest="topo_mc",
        )
        view = StateLossView(
            state_id=state_id,
            forward_out=None,  # type: ignore[arg-type]
            distogram=dg,
            topology_map=topo,
            atom_map=None,  # type: ignore[arg-type]
            identity_features=None,  # type: ignore[arg-type]
            masks=None,  # type: ignore[arg-type]
            seq_binding=None,
            static_context={},
            reference_structures={},
        )
        return LossInput(states={state_id: view}, seq_rep=None, design_vars={}, sched_params={}, loss_cfg={})

    loss_fn = multichain.build_multichain_loss(
        state_id="mc_fp64",
        chain_ids=["A", "C", "B", "D"],
        interactions=interactions,
        loss_dtype="float64",
    )
    li = _build_padded_li(chain_defs, logits, pvm)
    out = loss_fn.compute(li)

    ref_total, ref_terms = _independent_np_multichain_ref(
        logits, spans, ["A", "C", "B", "D"], interactions, pair_valid_mask=pvm, lower_edges=lower
    )
    assert abs(float(out.total_loss) - ref_total) < 1e-12
    assert set(out.terms.keys()) == set(ref_terms.keys())
    for k, exp_v in ref_terms.items():
        assert abs(float(out.terms[k]) - exp_v) < 1e-12, f"Term {k}: got {float(out.terms[k])} vs ref {exp_v}"

    # 1. Modifying UNSPECIFIED edges (A,C)/(C,A) and (B,D)/(D,B) + padding tokens must have ZERO effect!
    logits_pert = logits.copy()
    logits_pert[0:15, 15:26, :] += 7.5
    logits_pert[15:26, 0:15, :] -= 4.2
    logits_pert[26:40, 40:56, :] += 9.1
    logits_pert[40:56, 26:40, :] -= 3.3
    logits_pert[n_real:, :, :] += 100.0
    logits_pert[:, n_real:, :] -= 100.0
    out_pert = loss_fn.compute(_build_padded_li(chain_defs, logits_pert, pvm))
    assert float(out_pert.total_loss) == float(out.total_loss)
    for k in ref_terms:
        assert float(out_pert.terms[k]) == float(out.terms[k]), k

    # 2. Central finite-difference gradient check + exact zero gradient on unspecified edges and padding
    def scalar_fn(z_jax, edges_jax=None, mask_jax=None):
        st = li.states["mc_fp64"]
        dg = st.distogram
        new_dg = DistogramOutput(
            logits=z_jax,
            probs=jax.nn.softmax(z_jax, axis=-1),
            bin_edges=dg.bin_edges if edges_jax is None else edges_jax,
            contact_probs=dg.contact_probs,
            pair_valid_mask=dg.pair_valid_mask if mask_jax is None else mask_jax,
            topology_digest=dg.topology_digest,
            atom_map_digest=dg.atom_map_digest,
            identity_digest=dg.identity_digest,
        )
        return loss_fn.compute(
            LossInput(
                states={
                    "mc_fp64": StateLossView(
                        state_id="mc_fp64",
                        forward_out=None,
                        distogram=new_dg,
                        topology_map=st.topology_map,
                        atom_map=None,
                        identity_features=None,
                        masks=None,
                        seq_binding=None,
                        static_context={},
                        reference_structures={},
                    )
                },
                seq_rep=None,
                design_vars={},
                sched_params={},
                loss_cfg={},
            )
        ).total_loss

    g = np.asarray(jax.grad(scalar_fn)(jnp.asarray(logits)))
    assert np.all(np.isfinite(g))
    # Exact zero gradients on unspecified edges (A,C), (B,D), padding, and masked residue 4
    assert np.all(g[0:15, 15:26, :] == 0.0)
    assert np.all(g[15:26, 0:15, :] == 0.0)
    assert np.all(g[26:40, 40:56, :] == 0.0)
    assert np.all(g[40:56, 26:40, :] == 0.0)
    assert np.all(g[n_real:, :, :] == 0.0)
    assert np.all(g[:, n_real:, :] == 0.0)
    assert np.all(g[4, :, :] == 0.0)
    assert np.all(g[:, 4, :] == 0.0)

    eps = 1e-6
    for idx_t in (
        (1, 26 + 3, 10),   # A -> B (specified inter)
        (26 + 3, 1, 12),   # B -> A (reverse specified inter)
        (15 + 2, 40 + 5, 20),  # C -> D (specified inter)
        (0, 12, 8),        # A intra long-range (seqsep=12 >= 9)
        (26 + 1, 26 + 11, 15),  # B intra long-range (seqsep=10 >= 9)
        (0, 5, 10),        # A intra short-range (seqsep=5 < 9 -> zero grad)
        (2, 15 + 2, 10),   # A -> C unspecified -> zero grad
    ):
        zp = logits.copy(); zp[idx_t] += eps
        zm = logits.copy(); zm[idx_t] -= eps
        fd = (float(scalar_fn(jnp.asarray(zp))) - float(scalar_fn(jnp.asarray(zm)))) / (2 * eps)
        assert abs(g[idx_t] - fd) < 1e-5, f"Grad mismatch at {idx_t}: analytic={g[idx_t]} fd={fd}"

    # 3. Edge orientation invariance: reversing (A,B)->(B,A) and (C,D)->(D,C) gives identical loss & gradients
    loss_rev = multichain.build_multichain_loss(
        state_id="mc_fp64",
        chain_ids=["A", "C", "B", "D"],
        interactions=[["B", "A"], ["A", "D"], ["C", "B"], ["D", "C"]],
        loss_dtype="float64",
    )
    out_rev = loss_rev.compute(li)
    assert abs(float(out_rev.total_loss) - float(out.total_loss)) < 1e-12
    assert abs(float(out_rev.terms["inter_contact:B-A"]) - float(out.terms["inter_contact:A-B"])) < 1e-12
    assert abs(float(out_rev.terms["interface_entropy:B-A"]) - float(out.terms["interface_entropy:A-B"])) < 1e-12

    # 4. Chain-order permutation invariance
    perm_defs = [("D", "protein", 16), ("A", "protein", 15), ("B", "protein", 14), ("C", "protein", 11)]
    perm_idx = list(range(40, 56)) + list(range(0, 15)) + list(range(26, 40)) + list(range(15, 26)) + list(range(n_real, n_tok))
    z_perm = logits[np.ix_(perm_idx, perm_idx, np.arange(64))]
    m_perm = pvm[np.ix_(perm_idx, perm_idx)]
    out_perm = loss_fn.compute(_build_padded_li(perm_defs, z_perm, m_perm))
    assert abs(float(out_perm.total_loss) - float(out.total_loss)) < 1e-12

    # 5. Custom weights, interaction_weights, distinct cutoffs + JIT parity with dynamic bin_edges & pair_valid_mask
    loss_custom = multichain.build_multichain_loss(
        state_id="mc_fp64",
        chain_ids=["A", "C", "B", "D"],
        interactions=interactions,
        interaction_weights=[2.0, 1.0, 1.0, 4.0],
        inter_contact_weight=0.60,
        intra_contact_weight=0.25,
        interface_entropy_weight=0.15,
        inter_cutoff_A=10.0,
        inter_top_k=3,
        inter_patch_size=6,
        intra_cutoff_A=12.0,
        intra_top_k=3,
        intra_seqsep=6,
        loss_dtype="float64",
    )
    out_cust = loss_custom.compute(li)
    ref_cust, _ = _independent_np_multichain_ref(
        logits, spans, ["A", "C", "B", "D"], interactions,
        pair_valid_mask=pvm, lower_edges=lower,
        inter_weight=0.60, intra_weight=0.25, entropy_weight=0.15,
        interaction_weights=[2.0, 1.0, 1.0, 4.0],
        inter_cutoff_A=10.0, inter_top_k=3, inter_patch_size=6,
        intra_cutoff_A=12.0, intra_top_k=3, intra_seqsep=6,
    )
    assert abs(float(out_cust.total_loss) - ref_cust) < 1e-12

    z_j = jnp.asarray(logits, dtype=jnp.float64)
    e_j = jnp.asarray(AF3_DISTOGRAM_EDGES_A, dtype=jnp.float64)
    m_j = jnp.asarray(pvm, dtype=jnp.bool_)
    ev, eg = jax.value_and_grad(scalar_fn)(z_j, e_j, m_j)
    jv, jg = jax.jit(jax.value_and_grad(scalar_fn))(z_j, e_j, m_j)
    assert abs(float(jv) - float(ev)) < 1e-12
    assert float(jnp.max(jnp.abs(jg - eg))) < 1e-12

    # 6. Short-chain (< intra_seqsep) and all-masked edge/chain NaN-free safety
    short_defs = [("A", "protein", 14), ("B", "protein", 6)]
    z_short = rng.normal(0.0, 0.5, size=(20, 20, 64)).astype(np.float64)
    loss_short = multichain.build_multichain_loss(
        state_id="mc_short", chain_ids=["A", "B"], interactions=[["A", "B"]], loss_dtype="float64"
    )
    li_short = _build_padded_li(short_defs, z_short, np.ones((20, 20), dtype=bool), state_id="mc_short")
    out_short = loss_short.compute(li_short)
    ref_short, ref_short_terms = _independent_np_multichain_ref(
        z_short, {"A": (0, 14), "B": (14, 20)}, ["A", "B"], [["A", "B"]],
        pair_valid_mask=np.ones((20, 20), dtype=bool), lower_edges=lower,
    )
    assert abs(float(out_short.total_loss) - ref_short) < 1e-12
    assert float(out_short.terms["intra_contact:B"]) == 0.0
    assert abs(float(out_short.terms["intra_contact"]) - float(out_short.terms["intra_contact:A"])) < 1e-12

    # Completely masked pair_valid_mask -> finite 0 loss and finite 0 gradients
    li_zero = _build_padded_li(short_defs, z_short, np.zeros((20, 20), dtype=bool), state_id="mc_short")

    def zero_fn(z_jax):
        st = li_zero.states["mc_short"]; dg = st.distogram
        new_dg = DistogramOutput(logits=z_jax, probs=jax.nn.softmax(z_jax, axis=-1), bin_edges=dg.bin_edges,
            contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
            topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest, identity_digest=dg.identity_digest)
        return loss_short.compute(LossInput(states={"mc_short": StateLossView(state_id="mc_short", forward_out=None, distogram=new_dg, topology_map=st.topology_map, atom_map=None, identity_features=None, masks=None, seq_binding=None, static_context={}, reference_structures={})}, seq_rep=None, design_vars={}, sched_params={}, loss_cfg={})).total_loss

    zv, zg = jax.value_and_grad(zero_fn)(jnp.asarray(z_short))
    assert float(zv) == 0.0 and np.all(np.isfinite(np.asarray(zg))) and np.all(np.asarray(zg) == 0.0)

    # 7. Runtime topology contract: uncovered chain in state raises CONTRACT
    loss_uncov = multichain.build_multichain_loss(
        state_id="mc_fp64", chain_ids=["A", "B"], interactions=[["A", "B"]], loss_dtype="float64"
    )
    with pytest.raises(HallucinationLabError) as exc_uncov:
        loss_uncov.compute(li)
    assert exc_uncov.value.diagnostic.code == ErrorCode.CONTRACT
    assert exc_uncov.value.diagnostic.field == "chain_ids"

    # 8. Shared-variable gradient accumulation across repeated copies (scatter-add exact parity)
    w_proj = jnp.asarray(rng.normal(0.0, 0.4, size=(20, 64)), dtype=jnp.float64)

    def _run_from_chain_seqs(seq_a, seq_c, seq_b, seq_d):
        full = jnp.concatenate([seq_a, seq_c, seq_b, seq_d], axis=0)  # (56, 20)
        p = full @ w_proj
        z_sub = p[:, None, :] + 0.5 * p[None, :, :]
        z_pad = jnp.zeros((n_tok, n_tok, 64), dtype=jnp.float64).at[:n_real, :n_real, :].set(z_sub)
        return scalar_fn(z_pad)

    va = jnp.asarray(rng.normal(0.0, 0.3, size=(15, 20)), dtype=jnp.float64)
    vb = jnp.asarray(rng.normal(0.0, 0.3, size=(14, 20)), dtype=jnp.float64)
    # Two chains A and C sharing variable va (equal length 15 -> adjust spans for equal-length copy test)
    eq_defs = [("A", "protein", 12), ("C", "protein", 12), ("B", "protein", 12), ("D", "protein", 12)]
    li_eq = _build_padded_li(eq_defs, np.zeros((48, 48, 64), dtype=np.float64), np.ones((48, 48), dtype=bool), state_id="mc_eq")
    loss_eq = multichain.build_multichain_loss(
        state_id="mc_eq", chain_ids=["A", "C", "B", "D"], interactions=interactions, loss_dtype="float64"
    )

    def _eq_from_four(sa, sc, sb, sd):
        full = jnp.concatenate([sa, sc, sb, sd], axis=0)
        p = full @ w_proj
        z = p[:, None, :] + 0.5 * p[None, :, :]
        st = li_eq.states["mc_eq"]; dg = st.distogram
        new_dg = DistogramOutput(logits=z, probs=jax.nn.softmax(z, axis=-1), bin_edges=dg.bin_edges,
            contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
            topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest, identity_digest=dg.identity_digest)
        return loss_eq.compute(LossInput(states={"mc_eq": StateLossView(state_id="mc_eq", forward_out=None, distogram=new_dg, topology_map=st.topology_map, atom_map=None, identity_features=None, masks=None, seq_binding=None, static_context={}, reference_structures={})}, seq_rep=None, design_vars={}, sched_params={}, loss_cfg={})).total_loss

    va12 = jnp.asarray(rng.normal(0.0, 0.3, size=(12, 20)), dtype=jnp.float64)
    vb12 = jnp.asarray(rng.normal(0.0, 0.3, size=(12, 20)), dtype=jnp.float64)
    g_shared_a, g_shared_b = jax.grad(lambda a, b: _eq_from_four(a, a, b, b), argnums=(0, 1))(va12, vb12)
    ga, gc, gb, gd = jax.grad(_eq_from_four, argnums=(0, 1, 2, 3))(va12, va12, vb12, vb12)
    assert float(jnp.max(jnp.abs(g_shared_a - (ga + gc)))) < 1e-12
    assert float(jnp.max(jnp.abs(g_shared_b - (gb + gd)))) < 1e-12


def _independent_np_symmetry_ref(
    logits: np.ndarray,
    spans: dict[str, tuple[int, int]],
    units: list[list[str]],
    pair_valid_mask: np.ndarray,
) -> tuple[float, int, int]:
    """Independent NumPy FP64 reference implementation of cyclic C_n distogram symmetry JSD."""
    z = np.asarray(logits, dtype=np.float64)
    n_tok = int(z.shape[0])
    pvm = np.asarray(pair_valid_mask, dtype=bool)
    diag_excl = np.arange(n_tok)[:, None] != np.arange(n_tok)[None, :]
    m_raw = pvm & diag_excl
    m_undir = m_raw & m_raw.T

    p_raw = _np_softmax(z)
    p_undir = 0.5 * (p_raw + np.swapaxes(p_raw, 0, 1))

    order = len(units)
    n_roles = len(units[0])
    tok_meta: dict[int, tuple[int, int, int]] = {}
    chain_spans_local: dict[tuple[int, int], tuple[int, int]] = {}
    tok_to_cid: dict[int, str] = {}
    for g in range(order):
        for r in range(n_roles):
            cid = units[g][r]
            s0, e0 = spans[cid]
            chain_spans_local[(g, r)] = (s0, e0)
            for local_i, t in enumerate(range(s0, e0)):
                tok_meta[t] = (g, r, local_i)
                tok_to_cid[t] = cid

    def _rot_tok(tok: int, shift: int) -> int:
        g, r, local_i = tok_meta[tok]
        s0, _ = chain_spans_local[((g + shift) % order, r)]
        return s0 + local_i

    def _rot_chain(cid: str, shift: int) -> str:
        for g in range(order):
            for r in range(n_roles):
                if units[g][r] == cid:
                    return units[(g + shift) % order][r]
        raise KeyError(cid)

    def _chain_pair_class_key(c1: str, c2: str) -> tuple[tuple[str, str], ...]:
        orb = {
            tuple(sorted((_rot_chain(c1, s), _rot_chain(c2, s))))
            for s in range(order)
        }
        return tuple(sorted(orb))

    all_toks = sorted(tok_meta.keys())
    seen_orbits: set[tuple[tuple[int, int], ...]] = set()
    class_orbit_vals: dict[tuple[tuple[str, str], ...], list[float]] = {}

    for idx_a, p in enumerate(all_toks):
        for q in all_toks[idx_a + 1 :]:
            orb_pairs = sorted({
                tuple(sorted((_rot_tok(p, s), _rot_tok(q, s))))
                for s in range(order)
            })
            orb_key = tuple(orb_pairs)
            if orb_key in seen_orbits:
                continue
            seen_orbits.add(orb_key)
            k = len(orb_pairs)
            if k < 2:
                continue
            if not all(m_undir[a, b] for a, b in orb_pairs):
                continue
            ps = np.stack([p_undir[a, b] for a, b in orb_pairs], axis=0)
            pbar = np.mean(ps, axis=0)
            kls = []
            for pa in ps:
                nz = pa > 0.0
                kls.append(float(np.sum(pa[nz] * (np.log(pa[nz]) - np.log(pbar[nz])))))
            jsd = float(np.mean(kls)) / math.log(float(k))
            cls_key = _chain_pair_class_key(tok_to_cid[p], tok_to_cid[q])
            class_orbit_vals.setdefault(cls_key, []).append(jsd)

    if not class_orbit_vals:
        return 0.0, 0, 0
    cls_means = [float(np.mean(vs)) for vs in class_orbit_vals.values()]
    total_valid = sum(len(vs) for vs in class_orbit_vals.values())
    return float(np.mean(cls_means)), int(total_valid), int(len(cls_means))


def test_multichain_symmetry_fp64_reference_gradients_and_invariances() -> None:
    """Exhaustive FP64 reference parity, finite differences, C2/C3/C4 edge cases, masking, and zero-weight path."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    rng = np.random.default_rng(20261220)
    with jax.enable_x64():
        cases = [
            (
                "C2_homodimer",
                "C2",
                [("A", "protein", 7), ("B", "protein", 7)],
                [["A"], ["B"]],
                [["A", "B"]],
            ),
            (
                "C2_A2B2_unequal",
                "C2",
                [("A", "protein", 10), ("B", "protein", 4), ("C", "protein", 10), ("D", "protein", 4)],
                [["A", "B"], ["C", "D"]],
                [["A", "B"], ["A", "D"], ["C", "B"], ["C", "D"]],
            ),
            (
                "C3_homotrimer",
                "C3",
                [("A", "protein", 6), ("B", "protein", 6), ("C", "protein", 6)],
                [["A"], ["B"], ["C"]],
                [["A", "B"], ["B", "C"], ["C", "A"]],
            ),
            (
                "C4_homotetramer",
                "C4",
                [("A", "protein", 5), ("B", "protein", 5), ("C", "protein", 5), ("D", "protein", 5)],
                [["A"], ["B"], ["C"], ["D"]],
                [["A", "B"], ["B", "C"], ["C", "D"], ["D", "A"]],
            ),
            (
                "C3_heterohexamer",
                "C3",
                [
                    ("A1", "protein", 5), ("B1", "protein", 3),
                    ("A2", "protein", 5), ("B2", "protein", 3),
                    ("A3", "protein", 5), ("B3", "protein", 3),
                ],
                [["A1", "B1"], ["A2", "B2"], ["A3", "B3"]],
                [["A1", "B1"], ["A2", "B2"], ["A3", "B3"], ["A1", "B2"], ["A2", "B3"], ["A3", "B1"]],
            ),
        ]

        for name, stype, cdefs, units, edges in cases:
            n_tok = sum(l for _, _, l in cdefs)
            z_asym = rng.normal(0.0, 1.3, size=(n_tok, n_tok, 64)).astype(np.float64)
            pvm = np.ones((n_tok, n_tok), dtype=bool)
            pvm[1, 2] = False
            pvm[n_tok - 1, :] = False
            pvm[:, n_tok - 1] = False

            li = _make_synthetic_loss_input(name, cdefs, z_asym, pair_valid_mask_np=pvm)
            spans = {c.chain_id: c.token_span for c in li.states[name].topology_map.chains}
            cids = [c[0] for c in cdefs]

            ref_sym, ref_orbits, ref_classes = _independent_np_symmetry_ref(z_asym, spans, units, pvm)
            loss_fn = multichain.build_multichain_loss(
                state_id=name,
                chain_ids=cids,
                interactions=edges,
                symmetry={"type": stype, "units": units, "weight": 0.75},
                loss_dtype="float64",
            )
            out = loss_fn.compute(li)
            assert abs(float(out.terms["symmetry"]) - ref_sym) < 1e-12, f"{name}: {float(out.terms['symmetry'])} vs {ref_sym}"
            assert int(round(float(out.terms["symmetry_valid_comparisons"]))) == ref_orbits, name
            assert int(round(float(out.terms["symmetry_valid_block_classes"]))) == ref_classes, name
            assert abs(float(out.terms["symmetry_weighted"]) - 0.75 * ref_sym) < 1e-12
            assert abs(float(out.total_loss) - (float(out.terms["base_loss"]) + 0.75 * ref_sym)) < 1e-12

            loss_no_sym = multichain.build_multichain_loss(
                state_id=name, chain_ids=cids, interactions=edges, loss_dtype="float64"
            )
            out_no_sym = loss_no_sym.compute(li)
            assert abs(float(out.terms["base_loss"]) - float(out_no_sym.total_loss)) < 1e-12

            loss_zero_sym = multichain.build_multichain_loss(
                state_id=name,
                chain_ids=cids,
                interactions=edges,
                symmetry={"type": stype, "units": units, "weight": 0.0},
                loss_dtype="float64",
            )
            out_zero_sym = loss_zero_sym.compute(li)
            assert set(out_zero_sym.terms.keys()) == set(out_no_sym.terms.keys())
            assert float(out_zero_sym.total_loss) == float(out_no_sym.total_loss)
            sym_meta_recorded = out_zero_sym.metadata.params["symmetry"]
            assert sym_meta_recorded["type"] == stype
            assert [list(u) for u in sym_meta_recorded["units"]] == units
            assert sym_meta_recorded["weight"] == 0.0

        # 2. C2 non-trivial constraint: symmetric Z with Z[A_i, B_j] != Z[A_j, B_i] MUST give L_sym > 0
        c2_defs = [("A", "protein", 5), ("B", "protein", 5)]
        z_c2 = np.zeros((10, 10, 64), dtype=np.float64)
        z_intra = rng.normal(0.0, 0.8, size=(5, 5, 64))
        z_intra = 0.5 * (z_intra + np.swapaxes(z_intra, 0, 1))
        z_c2[0:5, 0:5] = z_intra
        z_c2[5:10, 5:10] = z_intra
        z_ab = rng.normal(0.0, 1.2, size=(5, 5, 64))
        z_c2[0:5, 5:10] = z_ab
        z_c2[5:10, 0:5] = np.swapaxes(z_ab, 0, 1)
        assert np.allclose(z_c2, np.swapaxes(z_c2, 0, 1))

        loss_c2_only = multichain.build_multichain_loss(
            state_id="c2_nontriv",
            chain_ids=["A", "B"],
            interactions=[["A", "B"]],
            inter_contact_weight=0.0,
            intra_contact_weight=0.0,
            interface_entropy_weight=0.0,
            symmetry={"type": "C2", "units": [["A"], ["B"]], "weight": 1.0},
            loss_dtype="float64",
        )
        li_c2 = _make_synthetic_loss_input("c2_nontriv", c2_defs, z_c2)
        out_c2 = loss_c2_only.compute(li_c2)
        assert float(out_c2.terms["symmetry"]) > 0.05
        assert int(round(float(out_c2.terms["symmetry_valid_comparisons"]))) == 20

        def _c2_scalar(z_j):
            st = li_c2.states["c2_nontriv"]
            dg = st.distogram
            ndg = DistogramOutput(
                logits=z_j, probs=jax.nn.softmax(z_j, axis=-1), bin_edges=dg.bin_edges,
                contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
                topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest,
                identity_digest=dg.identity_digest,
            )
            return loss_c2_only.compute(LossInput(
                states={"c2_nontriv": StateLossView(
                    state_id="c2_nontriv", forward_out=None, distogram=ndg, topology_map=st.topology_map,
                    atom_map=None, identity_features=None, masks=None, seq_binding=None,
                    static_context={}, reference_structures={},
                )},
                seq_rep=None, design_vars={}, sched_params={}, loss_cfg={},
            )).total_loss

        g_c2 = np.asarray(jax.grad(_c2_scalar)(jnp.asarray(z_c2)))
        for i in range(5):
            assert np.all(g_c2[i, 5 + i, :] == 0.0)
            assert np.all(g_c2[5 + i, i, :] == 0.0)
        assert float(np.max(np.abs(g_c2[0, 6, :]))) > 1e-4
        eps = 1e-6
        for idx_t in ((0, 6, 3), (6, 0, 3), (1, 5, 7), (5, 1, 7)):
            zp = z_c2.copy(); zp[idx_t] += eps
            zm = z_c2.copy(); zm[idx_t] -= eps
            fd = (float(_c2_scalar(jnp.asarray(zp))) - float(_c2_scalar(jnp.asarray(zm)))) / (2 * eps)
            assert abs(g_c2[idx_t] - fd) < 1e-6, f"C2 FD mismatch at {idx_t}: {g_c2[idx_t]} vs {fd}"

        z_c2_sym = z_c2.copy()
        z_ab_sym = 0.5 * (z_ab + np.swapaxes(z_ab, 0, 1))
        z_c2_sym[0:5, 5:10] = z_ab_sym
        z_c2_sym[5:10, 0:5] = z_ab_sym
        out_c2_sym = loss_c2_only.compute(_make_synthetic_loss_input("c2_nontriv", c2_defs, z_c2_sym))
        assert abs(float(out_c2_sym.terms["symmetry"])) < 1e-14

        # 3. Exact C4 symmetry == 0, single-interface perturbation > 0, and C4 FD gradients (k=2 diag & k=4 off-diag)
        c4_defs = [("A", "protein", 5), ("B", "protein", 5), ("C", "protein", 5), ("D", "protein", 5)]
        z_c4_sym = np.zeros((20, 20, 64), dtype=np.float64)
        blk_intra = rng.normal(0.0, 0.7, size=(5, 5, 64))
        blk_intra = 0.5 * (blk_intra + np.swapaxes(blk_intra, 0, 1))
        blk_adj = rng.normal(0.0, 0.7, size=(5, 5, 64))
        blk_opp = rng.normal(0.0, 0.7, size=(5, 5, 64))
        blk_opp = 0.5 * (blk_opp + np.swapaxes(blk_opp, 0, 1))
        for g in range(4):
            s = 5 * g
            sn = 5 * ((g + 1) % 4)
            so = 5 * ((g + 2) % 4)
            z_c4_sym[s : s + 5, s : s + 5] = blk_intra
            z_c4_sym[s : s + 5, sn : sn + 5] = blk_adj
            z_c4_sym[sn : sn + 5, s : s + 5] = np.swapaxes(blk_adj, 0, 1)
            z_c4_sym[s : s + 5, so : so + 5] = blk_opp

        loss_c4 = multichain.build_multichain_loss(
            state_id="c4_test",
            chain_ids=["A", "B", "C", "D"],
            interactions=[["A", "B"], ["B", "C"], ["C", "D"], ["D", "A"]],
            symmetry={"type": "C4", "units": [["A"], ["B"], ["C"], ["D"]], "weight": 1.0},
            loss_dtype="float64",
        )
        out_c4_sym = loss_c4.compute(_make_synthetic_loss_input("c4_test", c4_defs, z_c4_sym))
        assert abs(float(out_c4_sym.terms["symmetry"])) < 1e-14

        z_c4_pert = z_c4_sym.copy()
        z_c4_pert[0:5, 5:10] += rng.normal(0.0, 0.9, size=(5, 5, 64))
        z_c4_pert[5:10, 0:5] = np.swapaxes(z_c4_pert[0:5, 5:10], 0, 1)
        out_c4_pert = loss_c4.compute(_make_synthetic_loss_input("c4_test", c4_defs, z_c4_pert))
        assert float(out_c4_pert.terms["symmetry"]) > 0.01

        z_c4_rand = rng.normal(0.0, 1.1, size=(20, 20, 64)).astype(np.float64)
        pvm_c4 = np.ones((20, 20), dtype=bool)
        pvm_c4[0, 10] = False
        li_c4_rand = _make_synthetic_loss_input("c4_test", c4_defs, z_c4_rand, pair_valid_mask_np=pvm_c4)

        def _c4_scalar(z_j):
            st = li_c4_rand.states["c4_test"]
            dg = st.distogram
            ndg = DistogramOutput(
                logits=z_j, probs=jax.nn.softmax(z_j, axis=-1), bin_edges=dg.bin_edges,
                contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
                topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest,
                identity_digest=dg.identity_digest,
            )
            return loss_c4.compute(LossInput(
                states={"c4_test": StateLossView(
                    state_id="c4_test", forward_out=None, distogram=ndg, topology_map=st.topology_map,
                    atom_map=None, identity_features=None, masks=None, seq_binding=None,
                    static_context={}, reference_structures={},
                )},
                seq_rep=None, design_vars={}, sched_params={}, loss_cfg={},
            )).total_loss

        ev, g_c4 = jax.value_and_grad(_c4_scalar)(jnp.asarray(z_c4_rand))
        jv, jg_c4 = jax.jit(jax.value_and_grad(_c4_scalar))(jnp.asarray(z_c4_rand))
        assert abs(float(ev) - float(jv)) < 1e-12
        assert float(jnp.max(jnp.abs(g_c4 - jg_c4))) < 1e-12
        g_c4_np = np.asarray(g_c4)
        assert np.all(g_c4_np[0, 10, :] == 0.0)
        assert np.all(g_c4_np[10, 0, :] == 0.0)
        assert np.all(g_c4_np[5, 15, :] == 0.0)
        assert np.all(g_c4_np[15, 5, :] == 0.0)

        for idx_t in (
            (0, 2, 5),
            (1, 6, 11),
            (1, 11, 17),
            (1, 12, 23),
            (12, 1, 23),
        ):
            zp = z_c4_rand.copy(); zp[idx_t] += eps
            zm = z_c4_rand.copy(); zm[idx_t] -= eps
            fd = (float(_c4_scalar(jnp.asarray(zp))) - float(_c4_scalar(jnp.asarray(zm)))) / (2 * eps)
            assert abs(g_c4_np[idx_t] - fd) < 1e-5, f"C4 FD mismatch at {idx_t}: {g_c4_np[idx_t]} vs {fd}"

        # 4. Renumbering / chain-order / cyclic-shift / unit-reversal invariance (C3)
        c3_defs = [("A", "protein", 6), ("B", "protein", 6), ("C", "protein", 6)]
        z_c3 = rng.normal(0.0, 1.0, size=(18, 18, 64)).astype(np.float64)
        pvm_c3 = np.ones((18, 18), dtype=bool)
        pvm_c3[2, 8] = False; pvm_c3[8, 2] = False
        loss_c3 = multichain.build_multichain_loss(
            state_id="c3_inv", chain_ids=["A", "B", "C"],
            interactions=[["A", "B"], ["B", "C"], ["C", "A"]],
            symmetry={"type": "C3", "units": [["A"], ["B"], ["C"]], "weight": 1.0},
            loss_dtype="float64",
        )
        out_c3 = loss_c3.compute(_make_synthetic_loss_input("c3_inv", c3_defs, z_c3, pair_valid_mask_np=pvm_c3))

        perm = list(range(12, 18)) + list(range(0, 6)) + list(range(6, 12))
        out_c3_perm = loss_c3.compute(
            _make_synthetic_loss_input(
                "c3_inv",
                [("C", "protein", 6), ("A", "protein", 6), ("B", "protein", 6)],
                z_c3[np.ix_(perm, perm, np.arange(64))],
                pair_valid_mask_np=pvm_c3[np.ix_(perm, perm)],
            )
        )
        assert abs(float(out_c3_perm.terms["symmetry"]) - float(out_c3.terms["symmetry"])) < 1e-12

        for alt_units in ([["B"], ["C"], ["A"]], [["A"], ["C"], ["B"]]):
            loss_alt = multichain.build_multichain_loss(
                state_id="c3_inv", chain_ids=["A", "B", "C"],
                interactions=[["A", "B"], ["B", "C"], ["C", "A"]],
                symmetry={"type": "C3", "units": alt_units, "weight": 1.0},
                loss_dtype="float64",
            )
            out_alt = loss_alt.compute(_make_synthetic_loss_input("c3_inv", c3_defs, z_c3, pair_valid_mask_np=pvm_c3))
            assert abs(float(out_alt.terms["symmetry"]) - float(out_c3.terms["symmetry"])) < 1e-12

        # 5. Extreme logits (zero softmax prob), empty block classes, and zero valid comparisons
        z_ext = np.full((18, 18, 64), -1000.0, dtype=np.float64)
        z_ext[0:6, 0:6, 0] = 0.0
        z_ext[6:12, 6:12, 1] = 0.0
        z_ext[12:18, 12:18, 2] = 0.0
        z_ext[0:6, 6:12, 3] = 0.0; z_ext[6:12, 0:6, 3] = 0.0
        z_ext[6:12, 12:18, 4] = 0.0; z_ext[12:18, 6:12, 4] = 0.0
        z_ext[12:18, 0:6, 5] = 0.0; z_ext[0:6, 12:18, 5] = 0.0
        li_ext = _make_synthetic_loss_input("c3_ext", c3_defs, z_ext)
        loss_c3_sym_only = multichain.build_multichain_loss(
            state_id="c3_ext", chain_ids=["A", "B", "C"],
            interactions=[["A", "B"], ["B", "C"], ["C", "A"]],
            inter_contact_weight=0.0, intra_contact_weight=0.0, interface_entropy_weight=0.0,
            symmetry={"type": "C3", "units": [["A"], ["B"], ["C"]], "weight": 1.0},
            loss_dtype="float64",
        )

        def _ext_scalar(z_j):
            st = li_ext.states["c3_ext"]; dg = st.distogram
            ndg = DistogramOutput(
                logits=z_j, probs=jax.nn.softmax(z_j, axis=-1), bin_edges=dg.bin_edges,
                contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
                topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest,
                identity_digest=dg.identity_digest,
            )
            return loss_c3_sym_only.compute(LossInput(
                states={"c3_ext": StateLossView(
                    state_id="c3_ext", forward_out=None, distogram=ndg, topology_map=st.topology_map,
                    atom_map=None, identity_features=None, masks=None, seq_binding=None,
                    static_context={}, reference_structures={},
                )},
                seq_rep=None, design_vars={}, sched_params={}, loss_cfg={},
            )).total_loss

        ext_val, ext_grad = jax.value_and_grad(_ext_scalar)(jnp.asarray(z_ext))
        assert abs(float(ext_val) - 1.0) < 1e-12
        assert np.all(np.isfinite(np.asarray(ext_grad)))

        # Entire intra block class masked out -> only inter block class active
        pvm_only_inter = np.ones((18, 18), dtype=bool)
        pvm_only_inter[0:6, 0:6] = False
        pvm_only_inter[6:12, 6:12] = False
        pvm_only_inter[12:18, 12:18] = False
        out_oi = loss_c3_sym_only.compute(_make_synthetic_loss_input("c3_ext", c3_defs, z_c3, pair_valid_mask_np=pvm_only_inter))
        ref_oi, ref_oi_orbs, ref_oi_cls = _independent_np_symmetry_ref(
            z_c3, {"A": (0, 6), "B": (6, 12), "C": (12, 18)}, [["A"], ["B"], ["C"]], pvm_only_inter
        )
        assert abs(float(out_oi.terms["symmetry"]) - ref_oi) < 1e-12
        assert int(round(float(out_oi.terms["symmetry_valid_block_classes"]))) == 1 == ref_oi_cls
        assert int(round(float(out_oi.terms["symmetry_valid_comparisons"]))) == 36 == ref_oi_orbs

        # Zero valid comparisons: 1-residue C2 dimer AND all-masked C3
        li_1res = _make_synthetic_loss_input("c2_1res", [("A", "protein", 1), ("B", "protein", 1)], rng.normal(0.0, 1.0, (2, 2, 64)))
        loss_1res = multichain.build_multichain_loss(
            state_id="c2_1res", chain_ids=["A", "B"], interactions=[["A", "B"]],
            inter_contact_weight=0.0, intra_contact_weight=0.0, interface_entropy_weight=0.0,
            symmetry={"type": "C2", "units": [["A"], ["B"]], "weight": 1.0},
            loss_dtype="float64",
        )
        out_1res = loss_1res.compute(li_1res)
        assert float(out_1res.terms["symmetry"]) == 0.0
        assert float(out_1res.terms["symmetry_valid_comparisons"]) == 0.0
        assert float(out_1res.terms["symmetry_valid_block_classes"]) == 0.0

        li_allmask = _make_synthetic_loss_input("c3_ext", c3_defs, z_c3, pair_valid_mask_np=np.zeros((18, 18), dtype=bool))
        def _allmask_scalar(z_j):
            st = li_allmask.states["c3_ext"]; dg = st.distogram
            ndg = DistogramOutput(
                logits=z_j, probs=jax.nn.softmax(z_j, axis=-1), bin_edges=dg.bin_edges,
                contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
                topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest,
                identity_digest=dg.identity_digest,
            )
            return loss_c3_sym_only.compute(LossInput(
                states={"c3_ext": StateLossView(
                    state_id="c3_ext", forward_out=None, distogram=ndg, topology_map=st.topology_map,
                    atom_map=None, identity_features=None, masks=None, seq_binding=None,
                    static_context={}, reference_structures={},
                )},
                seq_rep=None, design_vars={}, sched_params={}, loss_cfg={},
            )).total_loss

        mv, mg = jax.value_and_grad(_allmask_scalar)(jnp.asarray(z_c3))
        assert float(mv) == 0.0 and np.all(np.isfinite(np.asarray(mg))) and np.all(np.asarray(mg) == 0.0)

        # 6. Shared-variable gradient parity for symmetry loss (scatter-add across all C3 chains + FD!)
        w_a = jnp.asarray(rng.normal(0.0, 0.4, size=(20, 64)), dtype=jnp.float64)
        w_b = jnp.asarray(rng.normal(0.0, 0.4, size=(20, 64)), dtype=jnp.float64)
        w_c = jnp.asarray(rng.normal(0.0, 0.4, size=(20, 64)), dtype=jnp.float64)
        li_c3_sv = _make_synthetic_loss_input("c3_ext", c3_defs, np.zeros((18, 18, 64), dtype=np.float64))

        def _c3_from_three(sa, sb, sc):
            pa = sa @ w_a
            pb = sb @ w_b
            pc = sc @ w_c
            p = jnp.concatenate([pa, pb, pc], axis=0)
            half = p[:, None, :] + 0.5 * p[None, :, :]
            z = half + jnp.swapaxes(half, 0, 1)
            st = li_c3_sv.states["c3_ext"]; dg = st.distogram
            ndg = DistogramOutput(
                logits=z, probs=jax.nn.softmax(z, axis=-1), bin_edges=dg.bin_edges,
                contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
                topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest,
                identity_digest=dg.identity_digest,
            )
            return loss_c3_sym_only.compute(LossInput(
                states={"c3_ext": StateLossView(
                    state_id="c3_ext", forward_out=None, distogram=ndg, topology_map=st.topology_map,
                    atom_map=None, identity_features=None, masks=None, seq_binding=None,
                    static_context={}, reference_structures={},
                )},
                seq_rep=None, design_vars={}, sched_params={}, loss_cfg={},
            )).total_loss

        v_sh = jnp.asarray(rng.normal(0.0, 0.3, size=(6, 20)), dtype=jnp.float64)
        g_sh = jax.grad(lambda v: _c3_from_three(v, v, v))(v_sh)
        ga, gb, gc = jax.grad(_c3_from_three, argnums=(0, 1, 2))(v_sh, v_sh, v_sh)
        assert float(jnp.max(jnp.abs(g_sh))) > 1e-4
        assert float(jnp.max(jnp.abs(g_sh - (ga + gb + gc)))) < 1e-12
        v_np = np.asarray(v_sh)
        g_sh_np = np.asarray(g_sh)
        for pos_idx in ((0, 3), (2, 11), (5, 19)):
            vp = v_np.copy(); vp[pos_idx] += eps
            vm = v_np.copy(); vm[pos_idx] -= eps
            fd = (float(_c3_from_three(jnp.asarray(vp), jnp.asarray(vp), jnp.asarray(vp)))
                  - float(_c3_from_three(jnp.asarray(vm), jnp.asarray(vm), jnp.asarray(vm)))) / (2 * eps)
            assert abs(g_sh_np[pos_idx] - fd) < 1e-6, f"Shared-var FD mismatch at {pos_idx}: {g_sh_np[pos_idx]} vs {fd}"


# =============================================================================
# De novo Design & Ligand Binder Design isolated FP64 parity & gradients
# =============================================================================


def _np_segment_helix_prob(
    logits: np.ndarray,
    valid_pair: np.ndarray,
    helix_bin_mask: np.ndarray,
    seg0: int,
    seg1: int,
) -> tuple[float, bool]:
    if seg1 - seg0 < 4:
        return 0.0, False
    i_idx = np.arange(seg0, seg1 - 3, dtype=np.int32)
    j_idx = i_idx + 3
    rows = np.concatenate([i_idx, j_idx])
    cols = np.concatenate([j_idx, i_idx])
    probs = _np_softmax(logits[rows, cols, :])
    p_c = np.sum(probs * helix_bin_mask, axis=-1)
    m = valid_pair[rows, cols]
    return _np_masked_mean(p_c, m), bool(np.any(m))


def _np_chain_folding(
    logits: np.ndarray,
    valid_pair: np.ndarray,
    spans: dict[str, tuple[int, int]],
    prot_cids: list[str],
    *,
    intra_cutoff_A: float = 14.0,
    intra_top_k: int = 2,
    intra_seqsep: int = 9,
    w_ic: float = 0.80,
    w_ie: float = 0.20,
) -> dict[str, float]:
    lower = np.concatenate([[0.0], np.asarray(AF3_DISTOGRAM_EDGES_A, dtype=np.float64)])
    c_intra = _np_binary_nll(logits, (lower < intra_cutoff_A).astype(np.float64))
    ent = _np_norm_entropy(logits)
    ln64 = math.log(64.0)

    nlls, ents, has_l = [], [], []
    out: dict[str, float] = {}
    for cid in prot_cids:
        c0, c1 = spans[cid]
        pos = np.arange(c1 - c0)
        sep = np.abs(pos[:, None] - pos[None, :]) >= intra_seqsep
        m_cc = valid_pair[c0:c1, c0:c1] & sep
        per_r = _np_smallest_mean(c_intra[c0:c1, c0:c1], m_cc, intra_top_k, axis=-1)
        act_r = np.any(m_cc, axis=-1)
        cnll = _np_masked_mean(per_r, act_r)
        cent = _np_masked_mean(ent[c0:c1, c0:c1], m_cc)
        out[f"intra_contact:{cid}"] = cnll / ln64
        out[f"intra_entropy:{cid}"] = cent
        out[f"folding:{cid}"] = w_ic * (cnll / ln64) + w_ie * cent
        nlls.append(cnll)
        ents.append(cent)
        has_l.append(bool(np.any(act_r)))

    active_idx = [i for i, h in enumerate(has_l) if h]
    if active_idx:
        merged_nll = float(np.mean([nlls[i] for i in active_idx]))
        merged_ent = float(np.mean([ents[i] for i in active_idx]))
    else:
        merged_nll = 0.0
        merged_ent = 0.0
    out["intra_contact_nll"] = merged_nll
    out["intra_contact"] = merged_nll / ln64
    out["intra_entropy"] = merged_ent
    out["folding"] = w_ic * (merged_nll / ln64) + w_ie * merged_ent
    return out


def test_denovo_loss_fp64_parity_gradients_and_helix_bias() -> None:
    jax = pytest.importorskip("jax")
    prev_x64 = bool(jax.config.x64_enabled)
    with jax.enable_x64():
        _run_denovo_fp64(jax)
    assert bool(jax.config.x64_enabled) == prev_x64


def _run_denovo_fp64(jax: Any) -> None:
    import jax.numpy as jnp

    rng = np.random.default_rng(601)
    n_tok = 18
    logits = rng.normal(0.0, 0.7, size=(n_tok, n_tok, 64)).astype(np.float64)
    pvm = np.ones((n_tok, n_tok), dtype=bool)
    pvm[16:, :] = False
    pvm[:, 16:] = False  # Simulate 2 padded/invalid tail tokens
    valid_pair = pvm & (~np.eye(n_tok, dtype=bool))
    lower = np.concatenate([[0.0], np.asarray(AF3_DISTOGRAM_EDGES_A, dtype=np.float64)])
    h_mask = (lower < 6.0).astype(np.float64)
    li = _make_synthetic_loss_input("dn_st", [("A", "protein", n_tok)], logits, pair_valid_mask_np=pvm)

    def _scalar(loss_obj, z_j):
        st = li.states["dn_st"]
        dg = st.distogram
        ndg = DistogramOutput(
            logits=z_j, probs=jax.nn.softmax(z_j, axis=-1), bin_edges=dg.bin_edges,
            contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
            topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest,
            identity_digest=dg.identity_digest,
        )
        return loss_obj.compute(LossInput(
            states={"dn_st": StateLossView(
                state_id="dn_st", forward_out=None, distogram=ndg, topology_map=st.topology_map,
                atom_map=None, identity_features=None, masks=None, seq_binding=None,
                static_context={}, reference_structures={},
            )},
            seq_rep=None, design_vars={}, sched_params={}, loss_cfg={},
        )).total_loss

    # 1. Base folding F = 0.80 intra_contact + 0.20 intra_entropy + zero-bias equivalence
    ref_fold = _np_chain_folding(logits, valid_pair, {"A": (0, n_tok)}, ["A"])
    loss_base = denovo.build_denovo_loss(state_id="dn_st", chain_id="A", loss_dtype="float64")
    loss_zero_reg = denovo.build_denovo_loss(
        state_id="dn_st",
        chain_id="A",
        helix_bias=0.0,
        helix_bias_regions=[{"chain_id": "A", "start_1based": 2, "end_1based": 10, "bias": 0.0}],
        loss_dtype="float64",
    )
    out_base = loss_base.compute(li)
    out_zreg = loss_zero_reg.compute(li)
    assert abs(float(out_base.total_loss) - ref_fold["folding"]) < 1e-12
    assert abs(float(out_base.terms["base_loss"]) - ref_fold["folding"]) < 1e-12
    assert abs(float(out_base.terms["intra_contact"]) - ref_fold["intra_contact"]) < 1e-12
    assert abs(float(out_base.terms["intra_entropy"]) - ref_fold["intra_entropy"]) < 1e-12
    assert float(out_base.terms["helix_bias_loss"]) == 0.0
    assert float(out_zreg.total_loss) == float(out_base.total_loss)
    g_base = np.asarray(jax.grad(lambda z: _scalar(loss_base, z))(jnp.asarray(logits)))
    g_zreg = np.asarray(jax.grad(lambda z: _scalar(loss_zero_reg, z))(jnp.asarray(logits)))
    assert np.array_equal(g_base, g_zreg)
    # Padded tail tokens must receive strictly zero gradient
    assert np.all(g_base[16:, :, :] == 0.0) and np.all(g_base[:, 16:, :] == 0.0)

    # 2. Global positive vs negative helix bias (bounded linear -bias * mean(P))
    p_glob, _ = _np_segment_helix_prob(logits, valid_pair, h_mask, 0, n_tok)
    loss_pos = denovo.build_denovo_loss(state_id="dn_st", chain_id="A", helix_bias=0.5, loss_dtype="float64")
    loss_neg = denovo.build_denovo_loss(state_id="dn_st", chain_id="A", helix_bias=-0.5, loss_dtype="float64")
    out_pos = loss_pos.compute(li)
    out_neg = loss_neg.compute(li)
    assert abs(float(out_pos.terms["base_loss"]) - ref_fold["folding"]) < 1e-12
    assert abs(float(out_neg.terms["base_loss"]) - ref_fold["folding"]) < 1e-12
    assert abs(float(out_pos.terms["helix_contact_prob"]) - p_glob) < 1e-12
    assert abs(float(out_pos.total_loss) - (ref_fold["folding"] - 0.5 * p_glob)) < 1e-12
    assert abs(float(out_neg.total_loss) - (ref_fold["folding"] + 0.5 * p_glob)) < 1e-12
    assert float(out_pos.total_loss) < float(out_base.total_loss) < float(out_neg.total_loss)

    # 3. Local helix bias regions: strictly intra-segment, zero cross-boundary gradient
    regs = [
        {"chain_id": "A", "start_1based": 2, "end_1based": 7, "bias": 0.4},
        {"chain_id": "A", "start_1based": 10, "end_1based": 15, "bias": -0.3},
    ]
    p_r0, _ = _np_segment_helix_prob(logits, valid_pair, h_mask, 1, 7)
    p_r1, _ = _np_segment_helix_prob(logits, valid_pair, h_mask, 9, 15)
    loss_loc = denovo.build_denovo_loss(
        state_id="dn_st", chain_id="A", helix_bias=0.0, helix_bias_regions=regs, loss_dtype="float64"
    )
    out_loc = loss_loc.compute(li)
    exp_loc_h = -0.4 * p_r0 + 0.3 * p_r1
    assert abs(float(out_loc.terms["helix_bias_loss"]) - exp_loc_h) < 1e-12
    assert abs(float(out_loc.total_loss) - (ref_fold["folding"] + exp_loc_h)) < 1e-12
    # Pure helix local loss must have ZERO gradient on cross-boundary pair (6, 9) and (7, 10)
    loss_loc_only = denovo.build_denovo_loss(
        state_id="dn_st", chain_id="A", intra_contact_weight=0.0, intra_entropy_weight=0.0,
        helix_bias_regions=regs, loss_dtype="float64",
    )
    g_loc_only = np.asarray(jax.grad(lambda z: _scalar(loss_loc_only, z))(jnp.asarray(logits)))
    assert np.all(g_loc_only[6, 9, :] == 0.0) and np.all(g_loc_only[9, 6, :] == 0.0)
    assert np.all(g_loc_only[7, 10, :] == 0.0) and np.all(g_loc_only[0, 3, :] == 0.0)
    assert np.max(np.abs(g_loc_only[1, 4, :])) > 1e-6
    assert np.max(np.abs(g_loc_only[9, 12, :])) > 1e-6

    # 4. Central finite-difference gradients on combined folding + global + local helix bias
    loss_full = denovo.build_denovo_loss(
        state_id="dn_st", chain_id="A", helix_bias=0.25, helix_bias_regions=regs, loss_dtype="float64"
    )
    g_full = np.asarray(jax.grad(lambda z: _scalar(loss_full, z))(jnp.asarray(logits)))
    assert np.all(np.isfinite(g_full))
    eps = 1e-6
    for idx_t in ((1, 13, 10), (1, 4, 5), (10, 13, 8), (6, 9, 4), (16, 2, 3)):
        zp = logits.copy(); zp[idx_t] += eps
        zm = logits.copy(); zm[idx_t] -= eps
        fd = (float(_scalar(loss_full, jnp.asarray(zp))) - float(_scalar(loss_full, jnp.asarray(zm)))) / (2 * eps)
        assert abs(g_full[idx_t] - fd) < 1e-5, f"Denovo FD mismatch at {idx_t}: {g_full[idx_t]} vs {fd}"

    # 5. Short chain (< 4 aa) and all-masked safe 0 with finite 0 gradients + jit traceability
    li_short = _make_synthetic_loss_input("dn_s", [("A", "protein", 3)], rng.normal(0.0, 0.5, (3, 3, 64)))
    loss_short = denovo.build_denovo_loss(state_id="dn_s", chain_id="A", helix_bias=0.5, loss_dtype="float64")

    def _short_fn(z_j, e_j):
        st = li_short.states["dn_s"]; dg = st.distogram
        ndg = DistogramOutput(
            logits=z_j, probs=jax.nn.softmax(z_j, axis=-1), bin_edges=e_j,
            contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
            topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest,
            identity_digest=dg.identity_digest,
        )
        return loss_short.compute(LossInput(
            states={"dn_s": StateLossView(
                state_id="dn_s", forward_out=None, distogram=ndg, topology_map=st.topology_map,
                atom_map=None, identity_features=None, masks=None, seq_binding=None,
                static_context={}, reference_structures={},
            )},
            seq_rep=None, design_vars={}, sched_params={}, loss_cfg={},
        )).total_loss

    sv, sg = jax.jit(jax.value_and_grad(_short_fn))(
        li_short.states["dn_s"].distogram.logits, li_short.states["dn_s"].distogram.bin_edges
    )
    assert float(sv) == 0.0 and np.all(np.isfinite(np.asarray(sg))) and np.all(np.asarray(sg) == 0.0)


def _np_select_top_k_mask(scores: np.ndarray, valid_mask: np.ndarray, k: int) -> np.ndarray:
    n = scores.shape[0]
    ranked = np.where(valid_mask, scores, np.inf)
    order = np.argsort(ranked, kind="stable")
    k_eff = min(max(k, 1), n)
    n_valid = int(np.sum(valid_mask))
    sel = np.zeros(n, dtype=bool)
    for slot in range(min(k_eff, n_valid)):
        sel[order[slot]] = True
    return sel


def _independent_np_ligand_binder_ref(
    logits: np.ndarray,
    valid_pair: np.ndarray,
    prot_spans: dict[str, tuple[int, int]],
    lig_spans: dict[str, tuple[int, int]],
    *,
    prot_cids: list[str],
    lig_cids: list[str],
    interactions: list[list[str]] | None = None,
    interaction_weights: list[float] | None = None,
    ligand_weights: list[float] | None = None,
    ligand_pockets: dict[str, dict[str, Any]] | None = None,
    folding_weight: float | None = None,
    assembly_weight: float | None = None,
    binding_weight: float | None = None,
    pocket_size: int = 12,
    pocket_top_k: int = 3,
    ligand_top_k: int = 2,
    helix_bias: float = 0.0,
    helix_bias_regions: list[dict[str, Any]] | None = None,
    symmetry: dict[str, Any] | None = None,
) -> dict[str, float]:
    n_tok = logits.shape[0]
    lower = np.concatenate([[0.0], np.asarray(AF3_DISTOGRAM_EDGES_A, dtype=np.float64)])
    ln64 = math.log(64.0)
    is_mc = len(prot_cids) >= 2
    w_fold = (0.30 if is_mc else 0.40) if folding_weight is None else folding_weight
    w_asm = (0.20 if is_mc else 0.0) if assembly_weight is None else assembly_weight
    w_bind = (0.50 if is_mc else 0.60) if binding_weight is None else binding_weight

    fold = _np_chain_folding(logits, valid_pair, prot_spans, prot_cids)
    out = dict(fold)

    ent = _np_norm_entropy(logits)
    asm = 0.0
    if is_mc:
        assert interactions is not None
        c14 = _np_binary_nll(logits, (lower < 14.0).astype(np.float64))
        e_nlls, e_ents, e_has = [], [], []
        for u, v in interactions:
            u0, u1 = prot_spans[u]; v0, v1 = prot_spans[v]
            m_uv = valid_pair[u0:u1, v0:v1]; m_vu = valid_pair[v0:v1, u0:u1]
            per_u = _np_smallest_mean(c14[u0:u1, v0:v1], m_uv, 2, axis=-1)
            u_h = np.any(m_uv, axis=-1); has_uv = bool(np.any(u_h))
            nll_uv = float(_np_smallest_mean(per_u, u_h, 12, axis=0))
            per_v = _np_smallest_mean(c14[v0:v1, u0:u1], m_vu, 2, axis=-1)
            v_h = np.any(m_vu, axis=-1); has_vu = bool(np.any(v_h))
            nll_vu = float(_np_smallest_mean(per_v, v_h, 12, axis=0))
            dcnt = int(has_uv) + int(has_vu)
            enll = ((nll_uv if has_uv else 0.0) + (nll_vu if has_vu else 0.0)) / dcnt if dcnt > 0 else 0.0
            eent = _np_masked_mean(
                np.concatenate([ent[u0:u1, v0:v1].reshape(-1), ent[v0:v1, u0:u1].reshape(-1)]),
                np.concatenate([m_uv.reshape(-1), m_vu.reshape(-1)]),
            )
            e_nlls.append(enll); e_ents.append(eent); e_has.append(has_uv or has_vu)
        ew = [1.0 / len(e_nlls)] * len(e_nlls) if interaction_weights is None else [w / sum(interaction_weights) for w in interaction_weights]
        act = [i for i, h in enumerate(e_has) if h]
        if act:
            denom = sum(ew[i] for i in act)
            ic_nll = sum(ew[i] * e_nlls[i] for i in act) / denom
            ie_val = sum(ew[i] * e_ents[i] for i in act) / denom
        else:
            ic_nll = ie_val = 0.0
        asm = (5.0 / 7.0) * (ic_nll / ln64) + (2.0 / 7.0) * ie_val
        out["inter_contact"] = ic_nll / ln64
        out["interface_entropy"] = ie_val
        out["assembly"] = asm

    lig_mask_bins = ((lower >= 2.3125) & (lower < 8.0)).astype(np.float64)
    c_lig = _np_binary_nll(logits, lig_mask_bins)
    pc_nlls, lc_nlls, pe_vals, l_has = [], [], [], []
    for lcid in lig_cids:
        l0, l1 = lig_spans[lcid]
        lm = np.zeros(n_tok, dtype=bool); lm[l0:l1] = True
        pspec = (ligand_pockets or {}).get(lcid, {})
        c_chains = pspec.get("chain_ids")
        res_m = pspec.get("residues_1based") or {}
        rng_m = pspec.get("residue_ranges_1based") or {}
        if c_chains is None:
            rkeys = set(res_m) | set(rng_m)
            c_chains = [c for c in prot_cids if c in rkeys] if rkeys else list(prot_cids)
        cmasks = {}
        ucand = np.zeros(n_tok, dtype=bool)
        for cid in c_chains:
            c0, c1 = prot_spans[cid]
            cm = np.zeros(n_tok, dtype=bool)
            if cid in res_m:
                for r1 in res_m[cid]:
                    cm[c0 + r1 - 1] = True
            elif cid in rng_m:
                for s1, e1 in rng_m[cid]:
                    cm[c0 + s1 - 1 : c0 + e1] = True
            else:
                cm[c0:c1] = True
            cmasks[cid] = cm
            ucand |= cm
        pl_c = ucand[:, None] & lm[None, :] & valid_pair
        per_r = _np_smallest_mean(c_lig, pl_c, pocket_top_k, axis=-1)
        r_has = np.any(pl_c, axis=-1)
        if pspec.get("shared_chains", False):
            k_pc = math.ceil(pocket_size / len(c_chains))
            sel_u = np.zeros(n_tok, dtype=bool)
            c_pcs = []
            for cid in c_chains:
                sc = _np_select_top_k_mask(per_r, cmasks[cid] & r_has, k_pc)
                if np.any(sc):
                    c_pcs.append(_np_masked_mean(per_r, sc))
                sel_u |= sc
            pc_nll = float(np.mean(c_pcs)) if c_pcs else 0.0
        else:
            sel_u = _np_select_top_k_mask(per_r, ucand & r_has, pocket_size)
            pc_nll = _np_masked_mean(per_r, sel_u)
        lp_s = lm[:, None] & sel_u[None, :] & valid_pair
        per_a = _np_smallest_mean(c_lig, lp_s, ligand_top_k, axis=-1)
        lc_nll = _np_masked_mean(per_a, lm & np.any(lp_s, axis=-1))
        pe_v = _np_masked_mean(ent, sel_u[:, None] & lm[None, :] & valid_pair)
        out[f"pocket_contact:{lcid}"] = pc_nll / ln64
        out[f"ligand_coverage:{lcid}"] = lc_nll / ln64
        out[f"pocket_entropy:{lcid}"] = pe_v
        out[f"ligand_binding:{lcid}"] = 0.45 * (pc_nll / ln64) + 0.35 * (lc_nll / ln64) + 0.20 * pe_v
        out[f"selected_pocket_size:{lcid}"] = float(np.sum(sel_u))
        pc_nlls.append(pc_nll); lc_nlls.append(lc_nll); pe_vals.append(pe_v); l_has.append(bool(np.any(sel_u)))

    lw = [1.0 / len(lig_cids)] * len(lig_cids) if ligand_weights is None else [w / sum(ligand_weights) for w in ligand_weights]
    act_l = [i for i, h in enumerate(l_has) if h]
    if act_l:
        ld = sum(lw[i] for i in act_l)
        m_pc = sum(lw[i] * pc_nlls[i] for i in act_l) / ld
        m_lc = sum(lw[i] * lc_nlls[i] for i in act_l) / ld
        m_pe = sum(lw[i] * pe_vals[i] for i in act_l) / ld
    else:
        m_pc = m_lc = m_pe = 0.0
    bind = 0.45 * (m_pc / ln64) + 0.35 * (m_lc / ln64) + 0.20 * m_pe
    out["ligand_binding"] = bind
    base = w_fold * fold["folding"] + (w_asm * asm if is_mc else 0.0) + w_bind * bind
    out["base_loss"] = base

    h_loss = 0.0
    h_mask = (lower < 6.0).astype(np.float64)
    if helix_bias != 0.0:
        hp = []
        for cid in prot_cids:
            c0, c1 = prot_spans[cid]
            pv, ha = _np_segment_helix_prob(logits, valid_pair, h_mask, c0, c1)
            if ha:
                hp.append(pv)
        h_loss += -helix_bias * (float(np.mean(hp)) if hp else 0.0)
    for reg in (helix_bias_regions or ()):
        cid = reg["chain_id"]
        c0, c1 = prot_spans[cid]
        seg0 = c0 + reg["start_1based"] - 1 if "start_1based" in reg else c0
        seg1 = c0 + reg["end_1based"] if "end_1based" in reg else c1
        pv, _ = _np_segment_helix_prob(logits, valid_pair, h_mask, seg0, seg1)
        h_loss += -float(reg["bias"]) * pv
    out["helix_bias_loss"] = h_loss

    sym_w = 0.0
    if symmetry is not None and float(symmetry["weight"]) > 0.0:
        sval, _, _ = _independent_np_symmetry_ref(logits, prot_spans, symmetry["units"], valid_pair)
        out["symmetry"] = sval
        sym_w = float(symmetry["weight"]) * sval
    out["total_loss"] = base + h_loss + sym_w
    return out


def test_ligand_binder_loss_fp64_parity_gradients_dynamic_pocket_and_symmetry() -> None:
    jax = pytest.importorskip("jax")
    prev_x64 = bool(jax.config.x64_enabled)
    with jax.enable_x64():
        _run_ligand_binder_fp64(jax)
    assert bool(jax.config.x64_enabled) == prev_x64


def _run_ligand_binder_fp64(jax: Any) -> None:
    import jax.numpy as jnp

    rng = np.random.default_rng(602)
    eps = 1e-6

    def _eval_scalar(loss_obj, li_obj, sid, z_j, e_j=None):
        st = li_obj.states[sid]; dg = st.distogram
        ndg = DistogramOutput(
            logits=z_j, probs=jax.nn.softmax(z_j, axis=-1),
            bin_edges=dg.bin_edges if e_j is None else e_j,
            contact_probs=dg.contact_probs, pair_valid_mask=dg.pair_valid_mask,
            topology_digest=dg.topology_digest, atom_map_digest=dg.atom_map_digest,
            identity_digest=dg.identity_digest,
        )
        return loss_obj.compute(LossInput(
            states={sid: StateLossView(
                state_id=sid, forward_out=None, distogram=ndg, topology_map=st.topology_map,
                atom_map=None, identity_features=None, masks=None, seq_binding=None,
                static_context={}, reference_structures={},
            )},
            seq_rep=None, design_vars={}, sched_params={}, loss_cfg={},
        )).total_loss

    # --- A. Single-chain + single ligand: 0.40 F + 0.60 B, chain-order invariance, dynamic pocket switch ---
    n_p, n_l = 16, 5
    z_sc = rng.normal(0.0, 0.7, size=(n_p + n_l, n_p + n_l, 64)).astype(np.float64)
    li_sc = _make_synthetic_loss_input("lb_sc", [("A", "protein", n_p), ("L", "ligand", n_l)], z_sc)
    loss_sc = ligand_binder.build_ligand_binder_loss(
        state_id="lb_sc", protein_chain_ids=["A"], ligand_chain_ids=["L"], loss_dtype="float64"
    )
    out_sc = loss_sc.compute(li_sc)
    valid_sc = ~np.eye(n_p + n_l, dtype=bool)
    ref_sc = _independent_np_ligand_binder_ref(
        z_sc, valid_sc, {"A": (0, n_p)}, {"L": (n_p, n_p + n_l)}, prot_cids=["A"], lig_cids=["L"]
    )
    assert abs(float(out_sc.total_loss) - ref_sc["total_loss"]) < 1e-12
    assert abs(float(out_sc.terms["base_loss"]) - ref_sc["base_loss"]) < 1e-12
    assert abs(float(out_sc.terms["folding"]) - ref_sc["folding"]) < 1e-12
    assert abs(float(out_sc.terms["ligand_binding"]) - ref_sc["ligand_binding"]) < 1e-12
    assert float(out_sc.terms["selected_pocket_size:L"]) == 12.0

    # Chain-order invariance: [L, A] must match [A, L]
    perm = list(range(n_p, n_p + n_l)) + list(range(0, n_p))
    li_sc_sw = _make_synthetic_loss_input(
        "lb_sc", [("L", "ligand", n_l), ("A", "protein", n_p)], z_sc[np.ix_(perm, perm, np.arange(64))]
    )
    assert abs(float(loss_sc.compute(li_sc_sw).total_loss) - float(out_sc.total_loss)) < 1e-12

    # Dynamic pocket re-selection (动态换位) + stop-grad on indices (pure B, pocket_size=4)
    loss_dyn = ligand_binder.build_ligand_binder_loss(
        state_id="lb_sc", protein_chain_ids=["A"], ligand_chain_ids=["L"],
        folding_weight=0.0, binding_weight=1.0, pocket_size=4, loss_dtype="float64",
    )
    z_d1 = rng.normal(0.0, 0.2, size=(n_p + n_l, n_p + n_l, 64)).astype(np.float64)
    # Strongly pull residues 0..3 into [2.3125, 8) A (bins 1..19)
    z_d1[0:4, n_p:, 5] += 5.0
    z_d1[n_p:, 0:4, 5] += 5.0
    g_d1 = np.asarray(jax.grad(lambda z: _eval_scalar(loss_dyn, li_sc, "lb_sc", z))(jnp.asarray(z_d1)))
    assert np.max(np.abs(g_d1[0:4, n_p:, :])) > 1e-4
    assert np.all(g_d1[4:n_p, n_p:, :] == 0.0) and np.all(g_d1[n_p:, 4:n_p, :] == 0.0)
    # Verify FD on a selected residue & an unselected residue
    for idx_t in ((1, n_p + 2, 5), (2, n_p + 1, 0), (10, n_p + 1, 5)):
        zp = z_d1.copy(); zp[idx_t] += eps
        zm = z_d1.copy(); zm[idx_t] -= eps
        fd = (float(_eval_scalar(loss_dyn, li_sc, "lb_sc", jnp.asarray(zp))) - float(_eval_scalar(loss_dyn, li_sc, "lb_sc", jnp.asarray(zm)))) / (2 * eps)
        assert abs(g_d1[idx_t] - fd) < 1e-5

    # Shift logits so residues 8..11 become closest -> pocket switches dynamically!
    z_d2 = rng.normal(0.0, 0.2, size=(n_p + n_l, n_p + n_l, 64)).astype(np.float64)
    z_d2[8:12, n_p:, 5] += 5.0
    z_d2[n_p:, 8:12, 5] += 5.0
    g_d2 = np.asarray(jax.grad(lambda z: _eval_scalar(loss_dyn, li_sc, "lb_sc", z))(jnp.asarray(z_d2)))
    assert np.max(np.abs(g_d2[8:12, n_p:, :])) > 1e-4
    assert np.all(g_d2[0:8, n_p:, :] == 0.0) and np.all(g_d2[12:n_p, n_p:, :] == 0.0)

    # --- B. Short sets, padding mask, multi-ligand copies, residue range, cross-ligand weights, shared residues ---
    # Protein length 6 (< pocket_size=12), L1 has 2 heavy atoms (< pocket_top_k=3), L2 has 4 atoms (restricted to 3..6)
    z_sh = rng.normal(0.0, 0.6, size=(12, 12, 64)).astype(np.float64)
    pvm_sh = np.ones((12, 12), dtype=bool)
    pvm_sh[5, :] = False; pvm_sh[:, 5] = False  # Pad residue 6 of chain A
    li_sh = _make_synthetic_loss_input(
        "lb_sh", [("A", "protein", 6), ("L1", "ligand", 2), ("L2", "ligand", 4)], z_sh, pair_valid_mask_np=pvm_sh
    )
    loss_sh = ligand_binder.build_ligand_binder_loss(
        state_id="lb_sh",
        protein_chain_ids=["A"],
        ligand_chain_ids=["L1", "L2"],
        ligand_weights=[1.0, 3.0],
        ligand_pockets={"L2": {"residue_ranges_1based": {"A": [[3, 6]]}}},
        loss_dtype="float64",
    )
    out_sh = loss_sh.compute(li_sh)
    ref_sh = _independent_np_ligand_binder_ref(
        z_sh, pvm_sh & (~np.eye(12, dtype=bool)), {"A": (0, 6)}, {"L1": (6, 8), "L2": (8, 12)},
        prot_cids=["A"], lig_cids=["L1", "L2"], ligand_weights=[1.0, 3.0],
        ligand_pockets={"L2": {"residue_ranges_1based": {"A": [[3, 6]]}}},
    )
    assert abs(float(out_sh.total_loss) - ref_sh["total_loss"]) < 1e-12
    assert float(out_sh.terms["selected_pocket_size:L1"]) == 5.0  # 6 - 1 padded
    assert float(out_sh.terms["selected_pocket_size:L2"]) == 3.0  # {3,4,5}; pos 6 padded
    assert abs(
        float(out_sh.terms["ligand_binding"])
        - (0.25 * float(out_sh.terms["ligand_binding:L1"]) + 0.75 * float(out_sh.terms["ligand_binding:L2"]))
    ) < 1e-12

    # --- C. Multi-chain (C3 trimer) + assembly I (5:2) + joint shared_chains pocket (ceil(12/3)=4)
    #        + unequal candidate counts + multi-ligand + local helix bias + C3 symmetry switch ---
    mc_chains = [("A", "protein", 10), ("B", "protein", 10), ("C", "protein", 10), ("L1", "ligand", 4), ("L2", "ligand", 3)]
    n_mc = 37
    z_mc = rng.normal(0.0, 0.7, size=(n_mc, n_mc, 64)).astype(np.float64)
    # Mask 8 residues of chain C so chain C only has 2 valid residues (< ceil(12/3)=4),
    # verifying per-chain average then equal-weight average across chains A, B, C!
    pvm_mc = np.ones((n_mc, n_mc), dtype=bool)
    pvm_mc[22:30, 30:34] = False  # Chain C residues 3..10 invalid vs L1
    pvm_mc[30:34, 22:30] = False
    li_mc = _make_synthetic_loss_input("lb_mc", mc_chains, z_mc, pair_valid_mask_np=pvm_mc)

    mc_edges = [["A", "B"], ["B", "C"], ["C", "A"]]
    mc_pockets = {
        "L1": {"chain_ids": ["A", "B", "C"], "shared_chains": True},
        "L2": {"chain_ids": ["B"], "residues_1based": {"B": [2, 3, 4, 5, 6]}},
    }
    mc_hregs = [{"chain_id": "A", "start_1based": 2, "end_1based": 8, "bias": 0.35}]
    sym_zero = {"type": "C3", "units": [["A"], ["B"], ["C"]], "weight": 0.0}
    sym_on = {"type": "C3", "units": [["A"], ["B"], ["C"]], "weight": 0.25}

    loss_mc_nosym = ligand_binder.build_ligand_binder_loss(
        state_id="lb_mc", protein_chain_ids=["A", "B", "C"], ligand_chain_ids=["L1", "L2"],
        interactions=mc_edges, interaction_weights=[1.0, 2.0, 1.0], ligand_weights=[2.0, 1.0],
        ligand_pockets=mc_pockets, helix_bias=0.0, symmetry=None, loss_dtype="float64",
    )
    loss_mc_zsym = ligand_binder.build_ligand_binder_loss(
        state_id="lb_mc", protein_chain_ids=["A", "B", "C"], ligand_chain_ids=["L1", "L2"],
        interactions=mc_edges, interaction_weights=[1.0, 2.0, 1.0], ligand_weights=[2.0, 1.0],
        ligand_pockets=mc_pockets, helix_bias=0.0, symmetry=sym_zero, loss_dtype="float64",
    )
    loss_mc_full = ligand_binder.build_ligand_binder_loss(
        state_id="lb_mc", protein_chain_ids=["A", "B", "C"], ligand_chain_ids=["L1", "L2"],
        interactions=mc_edges, interaction_weights=[1.0, 2.0, 1.0], ligand_weights=[2.0, 1.0],
        ligand_pockets=mc_pockets, helix_bias=-0.15, helix_bias_regions=mc_hregs,
        symmetry=sym_on, loss_dtype="float64",
    )

    out_nosym = loss_mc_nosym.compute(li_mc)
    out_zsym = loss_mc_zsym.compute(li_mc)
    out_full = loss_mc_full.compute(li_mc)
    assert float(out_zsym.total_loss) == float(out_nosym.total_loss)
    assert abs(float(out_full.terms["base_loss"]) - float(out_nosym.terms["base_loss"])) < 1e-12
    assert float(out_full.terms["selected_pocket_size:L1"]) == 10.0  # 4 (A) + 4 (B) + 2 (C)
    assert float(out_full.terms["selected_pocket_size:L2"]) == 5.0

    ref_full = _independent_np_ligand_binder_ref(
        z_mc, pvm_mc & (~np.eye(n_mc, dtype=bool)),
        {"A": (0, 10), "B": (10, 20), "C": (20, 30)}, {"L1": (30, 34), "L2": (34, 37)},
        prot_cids=["A", "B", "C"], lig_cids=["L1", "L2"],
        interactions=mc_edges, interaction_weights=[1.0, 2.0, 1.0], ligand_weights=[2.0, 1.0],
        ligand_pockets=mc_pockets, helix_bias=-0.15, helix_bias_regions=mc_hregs, symmetry=sym_on,
    )
    assert abs(float(out_full.total_loss) - ref_full["total_loss"]) < 1e-12
    assert abs(float(out_full.terms["base_loss"]) - ref_full["base_loss"]) < 1e-12
    assert abs(float(out_full.terms["assembly"]) - ref_full["assembly"]) < 1e-12
    assert abs(float(out_full.terms["ligand_binding"]) - ref_full["ligand_binding"]) < 1e-12
    assert abs(float(out_full.terms["helix_bias_loss"]) - ref_full["helix_bias_loss"]) < 1e-12
    assert abs(float(out_full.terms["symmetry"]) - ref_full["symmetry"]) < 1e-12

    # Symmetry affects proteins ONLY: perturbing ligand-ligand or protein-ligand logits cannot change symmetry term
    z_mc_lig_pert = z_mc.copy()
    z_mc_lig_pert[30:, :, :] += 2.5
    z_mc_lig_pert[:, 30:, :] += 2.5
    li_mc_lp = _make_synthetic_loss_input("lb_mc", mc_chains, z_mc_lig_pert, pair_valid_mask_np=pvm_mc)
    assert abs(float(loss_mc_full.compute(li_mc_lp).terms["symmetry"]) - float(out_full.terms["symmetry"])) < 1e-12

    # FD gradient verification + jit with dynamic bin_edges on full multi-chain multi-ligand objective
    g_mc = np.asarray(jax.grad(lambda z: _eval_scalar(loss_mc_full, li_mc, "lb_mc", z))(jnp.asarray(z_mc)))
    assert np.all(np.isfinite(g_mc))
    for idx_t in ((0, 9, 10), (2, 13, 12), (20, 31, 6), (12, 35, 8), (1, 4, 3)):
        zp = z_mc.copy(); zp[idx_t] += eps
        zm = z_mc.copy(); zm[idx_t] -= eps
        fd = (float(_eval_scalar(loss_mc_full, li_mc, "lb_mc", jnp.asarray(zp))) - float(_eval_scalar(loss_mc_full, li_mc, "lb_mc", jnp.asarray(zm)))) / (2 * eps)
        assert abs(g_mc[idx_t] - fd) < 1e-5, f"LigandBinder MC FD mismatch at {idx_t}: {g_mc[idx_t]} vs {fd}"

    jit_val = float(jax.jit(lambda z, e: _eval_scalar(loss_mc_full, li_mc, "lb_mc", z, e))(
        li_mc.states["lb_mc"].distogram.logits, li_mc.states["lb_mc"].distogram.bin_edges
    ))
    assert abs(jit_val - float(out_full.total_loss)) < 1e-12

    # All-masked ligand safe 0 with finite 0 gradients
    li_zero = _make_synthetic_loss_input("lb_sc", [("A", "protein", n_p), ("L", "ligand", n_l)], z_sc, pair_valid_mask_np=np.zeros((n_p + n_l, n_p + n_l), dtype=bool))
    zv, zg = jax.value_and_grad(lambda z: _eval_scalar(loss_sc, li_zero, "lb_sc", z))(jnp.asarray(z_sc))
    assert float(zv) == 0.0 and np.all(np.isfinite(np.asarray(zg))) and np.all(np.asarray(zg) == 0.0)
