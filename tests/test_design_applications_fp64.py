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

from hallucination_lab.applications import binder, pocket, vhh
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
