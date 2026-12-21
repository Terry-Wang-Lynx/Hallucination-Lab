"""Coordinate-free distogram objective for single-chain and multi-chain Ligand Binder Design.

Base objective (minimize):
- Single protein chain: ``0.40 F + 0.60 B``
- Multi-chain protein:  ``0.30 F + 0.20 I + 0.50 B``

where:
- ``F`` (folding): per-chain ``0.80 intra_contact + 0.20 intra_entropy`` (14 A, |i-j| >= 9,
  top-2 per residue, normalized by ln(64)), equal-weight averaged across physical protein chains.
- ``I`` (assembly, multi-chain only): bidirectional inter-chain contact (14 A, top-2 per
  residue, best 12 residues per side) and undirected interface entropy at normalized 5:2 ratio,
  weighted-averaged across explicitly specified undirected protein-chain interaction edges.
- ``B`` (ligand binding): per physical ligand ``0.45 pocket_contact + 0.35 ligand_coverage +
  0.20 pocket_entropy`` over dynamically selected pockets, averaged by ligand weight.
  The default window [2.3125, 8) A applies to bin lower edges. Gradients flow through
  selected entries but not their indices.

Optional global/local helix bias and cyclic protein symmetry (C2 / C3 / C4) are added
independently on top of ``base_loss`` without altering base weights.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .._checks import loss_state, protein_lengths, check_copies, check_ids
from .._common import (
    loss_metadata,
    AF3_DISTOGRAM_EDGES_A,
    cfg_err,
    contract_err,
    nonneg_float,
    nonneg_int,
    pos_float,
    positive_weights,
    pos_int,
    unique_pos_ints,
)
from .._distogram import (
    LN_64,
    binary_contact_nll,
    build_helix_region_keys,
    compute_chain_folding_terms,
    compute_helix_bias_terms,
    find_chain,
    lower_bin_edges,
    masked_mean,
    normalize_helix_bias_params,
    normalized_entropy,
    resolve_dtype,
    resolve_state_view,
    select_top_k_mask,
    smallest_mean,
    validate_helix_regions_against_chain_lengths,
)
from .defaults import LOSS_ID
from ..multichain.loss import (
    validate_interaction_graph,
)
from ..multichain.symmetry import (
    compute_cyclic_distogram_symmetry_loss,
    normalize_symmetry_spec,
)
from hallucination_lab.contracts import (
    LossInput,
    LossOutput,
)

_PHASE = "ligand_binder.loss.config"
_COMP_PHASE = "ligand_binder.loss.compute"

_POCKET_SPEC_ALLOWED_KEYS: frozenset[str] = frozenset({
    "chain_ids",
    "residues_1based",
    "residue_ranges_1based",
    "shared_chains",
})

def _norm_unique_chain_ids(raw: Any, field: str, phase: str) -> list[str]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        raise cfg_err(phase, field, f"{field} must be a non-empty list of unique physical chain IDs.")
    out: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise cfg_err(phase, f"{field}[{idx}]", f"{field}[{idx}] must be a non-empty string, got {item!r}.")
        cid = item.strip()
        if cid in seen:
            raise cfg_err(phase, f"{field}[{idx}]", f"Duplicate chain_id {cid!r} in {field}.")
        seen.add(cid)
        out.append(cid)
    return out


def _normalize_single_ligand_pocket_spec(
    raw_spec: Any,
    *,
    protein_chain_ids: Sequence[str],
    phase: str,
    field: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(raw_spec, Mapping):
        raise cfg_err(phase, field, f"{field} must be a mapping.")
    unknown = sorted(str(k) for k in raw_spec.keys() if str(k) not in _POCKET_SPEC_ALLOWED_KEYS)
    if unknown:
        raise cfg_err(
            phase,
            f"{field}.{unknown[0]}",
            f"Unknown candidate pocket key(s): {unknown}; allowed: {sorted(_POCKET_SPEC_ALLOWED_KEYS)}.",
        )

    prot_set = set(protein_chain_ids)

    raw_shared = raw_spec.get("shared_chains", False)
    if not isinstance(raw_shared, bool):
        raise cfg_err(phase, f"{field}.shared_chains", f"{field}.shared_chains must be a boolean, got {raw_shared!r}.")
    shared_chains = raw_shared

    norm_cids: list[str] | None = None
    if raw_spec.get("chain_ids") is not None:
        norm_cids = _norm_unique_chain_ids(raw_spec["chain_ids"], f"{field}.chain_ids", phase)
        bad_cids = [c for c in norm_cids if c not in prot_set]
        if bad_cids:
            raise cfg_err(
                phase,
                f"{field}.chain_ids",
                f"Unknown protein chain_id(s) {bad_cids} in {field}.chain_ids; known protein chains: {list(protein_chain_ids)}.",
            )

    norm_res: dict[str, list[int]] | None = None
    if raw_spec.get("residues_1based") is not None:
        raw_res = raw_spec["residues_1based"]
        if not isinstance(raw_res, Mapping) or not raw_res:
            raise cfg_err(phase, f"{field}.residues_1based", f"{field}.residues_1based must be a non-empty {{chain_id: [1-based ints]}} mapping.")
        norm_res = {}
        for raw_cid, idxs in raw_res.items():
            cid = str(raw_cid).strip()
            if cid not in prot_set:
                raise cfg_err(
                    phase,
                    f"{field}.residues_1based.{cid}",
                    f"Unknown protein chain_id {cid!r}; known protein chains: {list(protein_chain_ids)}.",
                )
            norm_res[cid] = sorted(unique_pos_ints(idxs, f"{field}.residues_1based.{cid}", phase))

    norm_ranges: dict[str, list[list[int]]] | None = None
    if raw_spec.get("residue_ranges_1based") is not None:
        raw_rng = raw_spec["residue_ranges_1based"]
        if not isinstance(raw_rng, Mapping) or not raw_rng:
            raise cfg_err(
                phase,
                f"{field}.residue_ranges_1based",
                f"{field}.residue_ranges_1based must be a non-empty {{chain_id: [[start, end], ...]}} mapping.",
            )
        norm_ranges = {}
        for raw_cid, ranges in raw_rng.items():
            cid = str(raw_cid).strip()
            if cid not in prot_set:
                raise cfg_err(
                    phase,
                    f"{field}.residue_ranges_1based.{cid}",
                    f"Unknown protein chain_id {cid!r}; known protein chains: {list(protein_chain_ids)}.",
                )
            if not isinstance(ranges, Sequence) or isinstance(ranges, (str, bytes)) or not ranges:
                raise cfg_err(
                    phase,
                    f"{field}.residue_ranges_1based.{cid}",
                    f"{field}.residue_ranges_1based.{cid} must be a non-empty list of [start_1based, end_1based] pairs.",
                )
            parsed_ranges: list[list[int]] = []
            for r_idx, pair in enumerate(ranges):
                p_field = f"{field}.residue_ranges_1based.{cid}[{r_idx}]"
                if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)) or len(pair) != 2:
                    raise cfg_err(phase, p_field, f"{p_field} must be a 2-element [start_1based, end_1based] list.")
                s1 = pos_int(pair[0], f"{p_field}[0]", phase)
                e1 = pos_int(pair[1], f"{p_field}[1]", phase)
                if e1 < s1:
                    raise cfg_err(phase, p_field, f"{p_field} end ({e1}) must be >= start ({s1}).")
                parsed_ranges.append([s1, e1])
            norm_ranges[cid] = parsed_ranges

    if norm_res is not None and norm_ranges is not None:
        overlap_c = sorted(set(norm_res.keys()) & set(norm_ranges.keys()))
        if overlap_c:
            raise cfg_err(
                phase,
                f"{field}.residue_ranges_1based.{overlap_c[0]}",
                f"Cannot specify both residues_1based and residue_ranges_1based for chain {overlap_c[0]!r} in {field}.",
            )

    res_cids = set(norm_res.keys() if norm_res else ()) | set(norm_ranges.keys() if norm_ranges else ())
    if norm_cids is not None:
        outside = sorted(res_cids - set(norm_cids))
        if outside:
            raise cfg_err(
                phase,
                f"{field}.chain_ids",
                f"Residue restriction chain(s) {outside} are not included in {field}.chain_ids={norm_cids}.",
            )
        eff_chains = list(norm_cids)
    elif res_cids:
        eff_chains = [c for c in protein_chain_ids if c in res_cids]
    else:
        eff_chains = list(protein_chain_ids)

    if shared_chains and len(eff_chains) < 2:
        raise cfg_err(
            phase,
            f"{field}.shared_chains",
            f"{field}.shared_chains=True requires at least 2 candidate protein chains, got {eff_chains}.",
        )

    meta_entry: dict[str, Any] = {}
    if norm_cids is not None:
        meta_entry["chain_ids"] = norm_cids
    if norm_res is not None:
        meta_entry["residues_1based"] = norm_res
    if norm_ranges is not None:
        meta_entry["residue_ranges_1based"] = norm_ranges
    if shared_chains:
        meta_entry["shared_chains"] = True

    rt_entry: dict[str, Any] = {
        "eff_chains": eff_chains,
        "residues_1based": norm_res or {},
        "residue_ranges_1based": norm_ranges or {},
        "shared_chains": shared_chains,
    }
    return meta_entry, rt_entry


def _build_term_keys_and_descriptions(
    protein_chain_ids: Sequence[str],
    ligand_chain_ids: Sequence[str],
    interactions: Sequence[Sequence[str]] | None,
    *,
    helix_bias: float,
    helix_bias_regions: Sequence[Mapping[str, Any]] | None,
    region_keys: Sequence[tuple[str, str]],
    symmetry_active: bool,
) -> tuple[list[tuple[str, str, str]], dict[str, str]]:
    descs: dict[str, str] = {
        "base_loss": "Base Ligand Binder objective excluding optional helix bias and symmetry.",
        "folding": "Equal-weight average folding score F across physical protein chains.",
        "intra_contact": "Equal-weight average long-range intra-chain contact NLL / ln(64).",
        "intra_entropy": "Equal-weight average normalized long-range intra-chain Shannon entropy.",
        "intra_contact_nll": "Unnormalized equal-weight average long-range intra-chain contact NLL.",
        "ligand_binding": "Weighted average per-ligand binding score B across physical ligands.",
        "pocket_contact": "Weighted average per-ligand dynamic candidate pocket contact NLL / ln(64).",
        "ligand_coverage": "Weighted average per-ligand heavy-atom coverage NLL / ln(64).",
        "pocket_entropy": "Weighted average per-ligand normalized Shannon entropy over selected pocket-ligand cross pairs.",
        "pocket_contact_nll": "Unnormalized weighted average per-ligand pocket contact NLL.",
        "ligand_coverage_nll": "Unnormalized weighted average per-ligand heavy-atom coverage NLL.",
        "helix_bias_loss": "Total bounded linear helix bias term added to base_loss (0 when disabled).",
    }

    for cid in protein_chain_ids:
        descs[f"folding:{cid}"] = f"Folding score F for physical protein chain {cid!r}."
        descs[f"intra_contact:{cid}"] = f"Long-range intra-chain contact NLL / ln(64) for physical protein chain {cid!r}."
        descs[f"intra_entropy:{cid}"] = f"Normalized long-range intra-chain Shannon entropy for physical protein chain {cid!r}."

    edge_keys: list[tuple[str, str, str]] = []
    if interactions:
        descs["assembly"] = "Weighted average assembly score I across specified undirected protein interfaces."
        descs["inter_contact"] = "Weighted average bidirectional inter-chain contact NLL / ln(64) across specified edges."
        descs["interface_entropy"] = "Weighted average undirected interface Shannon entropy across specified edges."
        descs["inter_contact_nll"] = "Unnormalized weighted average bidirectional inter-chain contact NLL."
        raw_labels = [f"{u}-{v}" for u, v in interactions]
        use_indexed = len(set(raw_labels)) != len(raw_labels)
        for idx, (u, v) in enumerate(interactions):
            lbl = f"edge{idx}_{u}_{v}" if use_indexed else f"{u}-{v}"
            ak = f"assembly:{lbl}"
            ik = f"inter_contact:{lbl}"
            ek = f"interface_entropy:{lbl}"
            edge_keys.append((ak, ik, ek))
            descs[ak] = f"Normalized 5:2 assembly score I for specified protein pair ({u!r}, {v!r})."
            descs[ik] = f"Bidirectional inter-chain contact NLL / ln(64) for specified protein pair ({u!r}, {v!r})."
            descs[ek] = f"Normalized undirected interface Shannon entropy for specified protein pair ({u!r}, {v!r})."

    for lcid in ligand_chain_ids:
        descs[f"ligand_binding:{lcid}"] = f"Binding score B for physical ligand {lcid!r}."
        descs[f"pocket_contact:{lcid}"] = f"Dynamic candidate pocket contact NLL / ln(64) for physical ligand {lcid!r}."
        descs[f"ligand_coverage:{lcid}"] = f"Heavy-atom coverage NLL / ln(64) over selected pocket union for physical ligand {lcid!r}."
        descs[f"pocket_entropy:{lcid}"] = f"Normalized Shannon entropy over selected pocket-ligand cross pairs for physical ligand {lcid!r}."
        descs[f"selected_pocket_size:{lcid}"] = f"Number of protein residues dynamically selected into candidate pocket for ligand {lcid!r}."

    if float(helix_bias) != 0.0:
        descs["helix_contact_prob"] = "Equal-weight average intra-chain (i, i+3) contact probability (< helix_cutoff_A)."
    if helix_bias_regions:
        for reg, (pk, lk) in zip(helix_bias_regions, region_keys, strict=True):
            span_txt = (
                f"{reg['chain_id']}:{reg['start_1based']}-{reg['end_1based']}"
                if "start_1based" in reg
                else str(reg["chain_id"])
            )
            descs[pk] = f"Mean intra-segment (i, i+3) contact probability (< helix_cutoff_A) for region {span_txt}."
            descs[lk] = f"Weighted bounded linear helix bias (-bias * mean(P)) for region {span_txt}."

    if symmetry_active:
        descs["symmetry"] = "Cyclic distogram symmetry JSD across protein chain equivalence block classes."
        descs["symmetry_weighted"] = "Configured symmetry weight multiplied by the cyclic distogram symmetry JSD term."
        descs["symmetry_valid_comparisons"] = "Total valid undirected protein residue-pair symmetry orbits (orbit size >= 2)."
        descs["symmetry_valid_block_classes"] = "Count of protein chain-pair block classes with at least one valid symmetry orbit."

    return edge_keys, descs


def normalize_ligand_binder_loss_params(
    *,
    state_id: str | None = None,
    protein_chain_ids: Sequence[str],
    ligand_chain_ids: Sequence[str],
    interactions: Sequence[Sequence[str]] | None = None,
    interaction_weights: Sequence[float] | None = None,
    ligand_weights: Sequence[float] | None = None,
    ligand_pockets: Mapping[str, Mapping[str, Any]] | None = None,
    folding_weight: float | None = None,
    assembly_weight: float | None = None,
    binding_weight: float | None = None,
    intra_contact_weight: float = 0.80,
    intra_entropy_weight: float = 0.20,
    intra_cutoff_A: float = 14.0,
    intra_top_k: int = 2,
    intra_seqsep: int = 9,
    inter_contact_weight: float = 5.0,
    interface_entropy_weight: float = 2.0,
    inter_cutoff_A: float = 14.0,
    inter_top_k: int = 2,
    inter_patch_size: int = 12,
    pocket_contact_weight: float = 0.45,
    ligand_coverage_weight: float = 0.35,
    pocket_entropy_weight: float = 0.20,
    contact_cutoff_A: float = 8.0,
    clash_cutoff_A: float = 2.3125,
    pocket_top_k: int = 3,
    pocket_size: int = 12,
    ligand_top_k: int = 2,
    helix_bias: float = 0.0,
    helix_bias_regions: Sequence[Mapping[str, Any]] | None = None,
    helix_cutoff_A: float = 6.0,
    symmetry: Mapping[str, Any] | None = None,
    loss_dtype: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    norm_prot = _norm_unique_chain_ids(protein_chain_ids, "protein_chain_ids", _PHASE)
    norm_lig = _norm_unique_chain_ids(ligand_chain_ids, "ligand_chain_ids", _PHASE)
    overlap_pl = sorted(set(norm_prot) & set(norm_lig))
    if overlap_pl:
        raise cfg_err(
            _PHASE,
            "ligand_chain_ids",
            f"protein_chain_ids and ligand_chain_ids must be disjoint; overlapping ID(s): {overlap_pl}.",
        )

    is_multichain = len(norm_prot) >= 2

    norm_edges: list[list[str]] | None = None
    norm_iw: list[float] | None = None
    sym_meta: dict[str, Any] | None = None
    sym_runtime: dict[str, Any] | None = None

    if is_multichain:
        _, norm_edges = validate_interaction_graph(
            norm_prot,
            interactions,
            phase=_PHASE,
            chain_field="protein_chain_ids",
            interactions_field="interactions",
        )
        norm_iw = positive_weights(interaction_weights, len(norm_edges), "interaction_weights", _PHASE)
        sym_meta, sym_runtime = normalize_symmetry_spec(
            symmetry,
            chain_ids=norm_prot,
            interactions=norm_edges,
            phase=_PHASE,
            field_prefix="symmetry",
            interactions_field="interactions",
        )
    else:
        if interactions is not None:
            raise cfg_err(_PHASE, "interactions", "interactions is only valid for multi-chain protein complexes (>= 2 protein chains).")
        if interaction_weights is not None:
            raise cfg_err(_PHASE, "interaction_weights", "interaction_weights requires interactions (>= 2 protein chains).")
        if symmetry is not None:
            raise cfg_err(_PHASE, "symmetry", "Cyclic symmetry requires at least 2 physical protein chains.")

    norm_lw = positive_weights(ligand_weights, len(norm_lig), "ligand_weights", _PHASE)

    meta_pockets: dict[str, dict[str, Any]] | None = None
    rt_pockets: dict[str, dict[str, Any]] = {
        lcid: {
            "eff_chains": list(norm_prot),
            "residues_1based": {},
            "residue_ranges_1based": {},
            "shared_chains": False,
        }
        for lcid in norm_lig
    }
    if ligand_pockets is not None:
        if not isinstance(ligand_pockets, Mapping):
            raise cfg_err(_PHASE, "ligand_pockets", "ligand_pockets must be a mapping of ligand_chain_id -> pocket_spec.")
        lig_set = set(norm_lig)
        meta_pockets = {}
        for raw_lcid, raw_pspec in ligand_pockets.items():
            lcid = str(raw_lcid).strip()
            if lcid not in lig_set:
                raise cfg_err(
                    _PHASE,
                    f"ligand_pockets.{lcid}",
                    f"Unknown ligand_chain_id {lcid!r} in ligand_pockets; known ligands: {norm_lig}.",
                )
            m_entry, r_entry = _normalize_single_ligand_pocket_spec(
                raw_pspec,
                protein_chain_ids=norm_prot,
                phase=_PHASE,
                field=f"ligand_pockets.{lcid}",
            )
            if m_entry:
                meta_pockets[lcid] = m_entry
            rt_pockets[lcid] = r_entry
        if not meta_pockets:
            meta_pockets = None

    w_fold = nonneg_float(
        (0.30 if is_multichain else 0.40) if folding_weight is None else folding_weight,
        "folding_weight",
        _PHASE,
    )
    if not is_multichain:
        w_asm = nonneg_float(0.0 if assembly_weight is None else assembly_weight, "assembly_weight", _PHASE)
        if w_asm > 0.0:
            raise cfg_err(_PHASE, "assembly_weight", "assembly_weight must be 0.0 for single-chain Ligand Binder design.")
    else:
        w_asm = nonneg_float(0.20 if assembly_weight is None else assembly_weight, "assembly_weight", _PHASE)
    w_bind = nonneg_float(
        (0.50 if is_multichain else 0.60) if binding_weight is None else binding_weight,
        "binding_weight",
        _PHASE,
    )

    w_intra_c = nonneg_float(intra_contact_weight, "intra_contact_weight", _PHASE)
    w_intra_e = nonneg_float(intra_entropy_weight, "intra_entropy_weight", _PHASE)
    if w_fold > 0.0 and (w_intra_c + w_intra_e) <= 0.0:
        raise cfg_err(_PHASE, "intra_contact_weight", "intra_contact_weight + intra_entropy_weight must be > 0 when folding_weight > 0.")

    w_inter_c = nonneg_float(inter_contact_weight, "inter_contact_weight", _PHASE)
    w_inter_e = nonneg_float(interface_entropy_weight, "interface_entropy_weight", _PHASE)
    if is_multichain and (w_inter_c + w_inter_e) <= 0.0:
        raise cfg_err(_PHASE, "inter_contact_weight", "inter_contact_weight + interface_entropy_weight must be > 0 in multi-chain mode.")

    w_pc = nonneg_float(pocket_contact_weight, "pocket_contact_weight", _PHASE)
    w_lc = nonneg_float(ligand_coverage_weight, "ligand_coverage_weight", _PHASE)
    w_pe = nonneg_float(pocket_entropy_weight, "pocket_entropy_weight", _PHASE)
    if w_bind > 0.0 and (w_pc + w_lc + w_pe) <= 0.0:
        raise cfg_err(_PHASE, "pocket_contact_weight", "pocket_contact_weight + ligand_coverage_weight + pocket_entropy_weight must be > 0 when binding_weight > 0.")

    intra_cut = pos_float(intra_cutoff_A, "intra_cutoff_A", _PHASE)
    inter_cut = pos_float(inter_cutoff_A, "inter_cutoff_A", _PHASE)
    c_cut = pos_float(contact_cutoff_A, "contact_cutoff_A", _PHASE)
    clash_cut = nonneg_float(clash_cutoff_A, "clash_cutoff_A", _PHASE)
    if clash_cut >= c_cut:
        raise cfg_err(_PHASE, "clash_cutoff_A", f"clash_cutoff_A ({clash_cut}) must be < contact_cutoff_A ({c_cut}).")
    if not any(clash_cut <= edge < c_cut for edge in (0.0, *AF3_DISTOGRAM_EDGES_A)):
        raise cfg_err(_PHASE, "contact_cutoff_A", f"No AF3 distogram bins fall in [{clash_cut}, {c_cut}).")

    norm_hb, norm_regions, norm_hcut = normalize_helix_bias_params(
        helix_bias,
        helix_bias_regions,
        helix_cutoff_A,
        protein_chain_ids=norm_prot,
        phase=_PHASE,
    )
    helix_mag = abs(norm_hb) + sum(abs(float(r["bias"])) for r in (norm_regions or ()))
    w_sym = 0.0 if sym_runtime is None else float(sym_runtime["weight"])
    if (w_fold + w_asm + w_bind + helix_mag + w_sym) <= 0.0:
        raise cfg_err(_PHASE, "loss", "At least one Ligand Binder loss weight or bias must be non-zero.")

    if loss_dtype not in (None, "float32", "float64"):
        raise cfg_err(_PHASE, "loss_dtype", f"Unsupported loss_dtype {loss_dtype!r}.")

    common: dict[str, Any] = {
        "state_id": None if state_id is None else str(state_id),
        "protein_chain_ids": norm_prot,
        "ligand_chain_ids": norm_lig,
        "interactions": norm_edges,
        "interaction_weights": norm_iw,
        "ligand_weights": norm_lw,
        "folding_weight": w_fold,
        "binding_weight": w_bind,
        "intra_contact_weight": w_intra_c,
        "intra_entropy_weight": w_intra_e,
        "intra_cutoff_A": intra_cut,
        "intra_top_k": pos_int(intra_top_k, "intra_top_k", _PHASE),
        "intra_seqsep": nonneg_int(intra_seqsep, "intra_seqsep", _PHASE),
        "pocket_contact_weight": w_pc,
        "ligand_coverage_weight": w_lc,
        "pocket_entropy_weight": w_pe,
        "contact_cutoff_A": c_cut,
        "clash_cutoff_A": clash_cut,
        "pocket_top_k": pos_int(pocket_top_k, "pocket_top_k", _PHASE),
        "pocket_size": pos_int(pocket_size, "pocket_size", _PHASE),
        "ligand_top_k": pos_int(ligand_top_k, "ligand_top_k", _PHASE),
        "helix_bias": norm_hb,
        "helix_bias_regions": norm_regions,
        "helix_cutoff_A": norm_hcut,
        "loss_dtype": loss_dtype,
    }
    multichain_fields: dict[str, Any] = {
        "assembly_weight": w_asm,
        "inter_contact_weight": w_inter_c,
        "interface_entropy_weight": w_inter_e,
        "inter_cutoff_A": inter_cut,
        "inter_top_k": pos_int(inter_top_k, "inter_top_k", _PHASE),
        "inter_patch_size": pos_int(inter_patch_size, "inter_patch_size", _PHASE),
    }

    meta_spec: dict[str, Any] = {
        **common,
        **(multichain_fields if is_multichain else {}),
        "ligand_pockets": meta_pockets,
        "symmetry": sym_meta,
    }
    runtime_spec: dict[str, Any] = {
        **common,
        **multichain_fields,
        "is_multichain": is_multichain,
        "ligand_pockets": rt_pockets,
        "symmetry": sym_runtime,
    }
    return meta_spec, runtime_spec


class LigandBinderDesignLoss:
    """Coordinate-free distogram loss for Ligand Binder Design implementing LossProtocol."""

    def __init__(self, **kwargs: Any) -> None:
        _, spec = normalize_ligand_binder_loss_params(**kwargs)
        self._spec = spec
        sym_spec = spec.get("symmetry")
        self._symmetry_active = sym_spec is not None and float(sym_spec["weight"]) > 0.0
        self._region_keys = build_helix_region_keys(spec["helix_bias_regions"])
        edge_keys, term_descs = _build_term_keys_and_descriptions(
            spec["protein_chain_ids"],
            spec["ligand_chain_ids"],
            spec["interactions"],
            helix_bias=spec["helix_bias"],
            helix_bias_regions=spec["helix_bias_regions"],
            region_keys=self._region_keys,
            symmetry_active=self._symmetry_active,
        )
        self._edge_keys = edge_keys
        self.metadata = loss_metadata(LOSS_ID, kwargs, term_descs)

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        spec = self._spec
        view = resolve_state_view(loss_input.states, spec["state_id"], phase=_COMP_PHASE)
        dg = view.distogram
        n_tokens, _, n_bins = dg.logits.shape
        _, dtype = resolve_dtype(dg.logits, spec["loss_dtype"])

        prot_spans: dict[str, tuple[int, int]] = {}
        for cid in spec["protein_chain_ids"]:
            ch = find_chain(view, kind="protein", chain_id=cid, phase=_COMP_PHASE, field="protein_chain_ids")
            prot_spans[cid] = ch.token_span

        lig_spans: dict[str, tuple[int, int]] = {}
        for lcid in spec["ligand_chain_ids"]:
            lch = find_chain(view, kind="ligand", chain_id=lcid, phase=_COMP_PHASE, field="ligand_chain_ids")
            lig_spans[lcid] = lch.token_span

        uncovered_prot = [c.chain_id for c in view.topology_map.chains if c.kind == "protein" and c.chain_id not in prot_spans]
        if uncovered_prot:
            raise contract_err(
                _COMP_PHASE,
                "protein_chain_ids",
                f"protein_chain_ids {spec['protein_chain_ids']} must cover all protein chains in state {view.state_id!r}; uncovered: {uncovered_prot}.",
            )
        uncovered_lig = [c.chain_id for c in view.topology_map.chains if c.kind == "ligand" and c.chain_id not in lig_spans]
        if uncovered_lig:
            raise contract_err(
                _COMP_PHASE,
                "ligand_chain_ids",
                f"ligand_chain_ids {spec['ligand_chain_ids']} must cover all ligand chains in state {view.state_id!r}; uncovered: {uncovered_lig}.",
            )

        logits = jnp.asarray(dg.logits, dtype=dtype)
        bins = lower_bin_edges(dg.bin_edges, n_bins, dtype=dtype)
        diag_excl = jnp.arange(n_tokens)[:, None] != jnp.arange(n_tokens)[None, :]
        valid_pair = jnp.asarray(dg.pair_valid_mask, dtype=bool) & diag_excl

        contact_intra = binary_contact_nll(logits, (bins < spec["intra_cutoff_A"]).astype(dtype), dtype=dtype)
        ent_mat = normalized_entropy(logits, dtype=dtype)

        norm = jnp.asarray(LN_64, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)

        terms: dict[str, Any] = {}

        # 1. Folding F (per-chain 0.80 intra_contact + 0.20 intra_entropy, equal-weight across chains)
        folding, intra_contact, intra_entropy, intra_contact_nll, per_chain_terms = compute_chain_folding_terms(
            contact_intra,
            ent_mat,
            valid_pair,
            prot_spans,
            spec["protein_chain_ids"],
            intra_top_k=spec["intra_top_k"],
            intra_seqsep=spec["intra_seqsep"],
            intra_contact_weight=spec["intra_contact_weight"],
            intra_entropy_weight=spec["intra_entropy_weight"],
            dtype=dtype,
        )
        terms["folding"] = folding
        terms["intra_contact"] = intra_contact
        terms["intra_entropy"] = intra_entropy
        terms["intra_contact_nll"] = intra_contact_nll
        terms.update(per_chain_terms)

        # 2. Assembly I (multi-chain only; bidirectional inter-chain contact & undirected interface entropy at 5:2 normalized)
        assembly = zero
        if spec["is_multichain"]:
            if spec["inter_cutoff_A"] == spec["intra_cutoff_A"]:
                contact_inter = contact_intra
            else:
                contact_inter = binary_contact_nll(logits, (bins < spec["inter_cutoff_A"]).astype(dtype), dtype=dtype)

            inter_sum = float(spec["inter_contact_weight"]) + float(spec["interface_entropy_weight"])
            w_ic_norm = jnp.asarray(float(spec["inter_contact_weight"]) / inter_sum, dtype=dtype)
            w_ie_norm = jnp.asarray(float(spec["interface_entropy_weight"]) / inter_sum, dtype=dtype)

            edge_nlls: list[Any] = []
            edge_ents: list[Any] = []
            edge_has_list: list[Any] = []

            for (u, v), (ak, ik, ek) in zip(spec["interactions"], self._edge_keys, strict=True):
                u0, u1 = prot_spans[u]
                v0, v1 = prot_spans[v]

                c_uv = contact_inter[u0:u1, v0:v1]
                m_uv = valid_pair[u0:u1, v0:v1]
                per_u = smallest_mean(c_uv, m_uv, spec["inter_top_k"], axis=-1, dtype=dtype)
                u_has = jnp.any(m_uv, axis=-1)
                nll_uv = smallest_mean(per_u, u_has, spec["inter_patch_size"], axis=0, dtype=dtype)
                has_uv = jnp.any(u_has)

                c_vu = contact_inter[v0:v1, u0:u1]
                m_vu = valid_pair[v0:v1, u0:u1]
                per_v = smallest_mean(c_vu, m_vu, spec["inter_top_k"], axis=-1, dtype=dtype)
                v_has = jnp.any(m_vu, axis=-1)
                nll_vu = smallest_mean(per_v, v_has, spec["inter_patch_size"], axis=0, dtype=dtype)
                has_vu = jnp.any(v_has)

                dir_cnt = has_uv.astype(dtype) + has_vu.astype(dtype)
                safe_dir = jnp.where(dir_cnt > zero, dir_cnt, one)
                edge_nll = jnp.where(
                    dir_cnt > zero,
                    (jnp.where(has_uv, nll_uv, zero) + jnp.where(has_vu, nll_vu, zero)) / safe_dir,
                    zero,
                )
                edge_contact = edge_nll / norm

                ent_uv = ent_mat[u0:u1, v0:v1]
                ent_vu = ent_mat[v0:v1, u0:u1]
                edge_ent = masked_mean(
                    jnp.concatenate([ent_uv.reshape(-1), ent_vu.reshape(-1)]),
                    jnp.concatenate([m_uv.reshape(-1), m_vu.reshape(-1)]),
                    dtype=dtype,
                )
                edge_asm = w_ic_norm * edge_contact + w_ie_norm * edge_ent

                edge_nlls.append(edge_nll)
                edge_ents.append(edge_ent)
                edge_has_list.append(has_uv | has_vu)
                terms[ak] = edge_asm
                terms[ik] = edge_contact
                terms[ek] = edge_ent

            if spec["interaction_weights"] is None:
                raw_ew = [1.0 / float(len(edge_nlls))] * len(edge_nlls)
            else:
                iw_sum = float(sum(spec["interaction_weights"]))
                raw_ew = [float(w) / iw_sum for w in spec["interaction_weights"]]
            edge_w_arr = jnp.asarray(raw_ew, dtype=dtype)
            edge_has_arr = jnp.stack(edge_has_list)
            active_ew = jnp.where(edge_has_arr, edge_w_arr, zero)
            e_denom = jnp.sum(active_ew)
            safe_e_denom = jnp.where(e_denom > zero, e_denom, one)

            inter_contact_nll = jnp.where(
                e_denom > zero,
                jnp.sum(active_ew * jnp.stack(edge_nlls)) / safe_e_denom,
                zero,
            )
            inter_contact = inter_contact_nll / norm
            interface_entropy = jnp.where(
                e_denom > zero,
                jnp.sum(active_ew * jnp.stack(edge_ents)) / safe_e_denom,
                zero,
            )
            assembly = w_ic_norm * inter_contact + w_ie_norm * interface_entropy

            terms["assembly"] = assembly
            terms["inter_contact"] = inter_contact
            terms["interface_entropy"] = interface_entropy
            terms["inter_contact_nll"] = inter_contact_nll

        # 3. Ligand binding uses a half-open interval on bin lower edges.
        lig_bin_mask = ((bins >= spec["clash_cutoff_A"]) & (bins < spec["contact_cutoff_A"])).astype(dtype)
        contact_lig = binary_contact_nll(logits, lig_bin_mask, dtype=dtype)

        w_pc = jnp.asarray(spec["pocket_contact_weight"], dtype=dtype)
        w_lc = jnp.asarray(spec["ligand_coverage_weight"], dtype=dtype)
        w_pe = jnp.asarray(spec["pocket_entropy_weight"], dtype=dtype)

        lig_pc_nlls: list[Any] = []
        lig_lc_nlls: list[Any] = []
        lig_pe_vals: list[Any] = []
        lig_has_list: list[Any] = []

        for lcid in spec["ligand_chain_ids"]:
            l0, l1 = lig_spans[lcid]
            lmask_np = np.zeros(n_tokens, dtype=bool)
            lmask_np[l0:l1] = True
            lmask = jnp.asarray(lmask_np, dtype=bool)

            pspec = spec["ligand_pockets"][lcid]
            cand_chains: Sequence[str] = pspec["eff_chains"]
            res_map: Mapping[str, Sequence[int]] = pspec["residues_1based"]
            rng_map: Mapping[str, Sequence[Sequence[int]]] = pspec["residue_ranges_1based"]

            cand_masks_np: dict[str, Any] = {}
            union_cand_np = np.zeros(n_tokens, dtype=bool)
            for cid in cand_chains:
                c0, c1 = prot_spans[cid]
                clen = c1 - c0
                cmask = np.zeros(n_tokens, dtype=bool)
                if cid in res_map:
                    for r1 in res_map[cid]:
                        if r1 < 1 or r1 > clen:
                            raise contract_err(
                                _COMP_PHASE,
                                f"ligand_pockets.{lcid}.residues_1based.{cid}",
                                f"Candidate residue {r1} on chain {cid!r} out of range [1, {clen}].",
                            )
                        cmask[c0 + r1 - 1] = True
                elif cid in rng_map:
                    for s1, e1 in rng_map[cid]:
                        if s1 < 1 or e1 > clen:
                            raise contract_err(
                                _COMP_PHASE,
                                f"ligand_pockets.{lcid}.residue_ranges_1based.{cid}",
                                f"Candidate range [{s1}, {e1}] on chain {cid!r} out of range [1, {clen}].",
                            )
                        cmask[c0 + s1 - 1 : c0 + e1] = True
                else:
                    cmask[c0:c1] = True
                cand_masks_np[cid] = cmask
                union_cand_np |= cmask

            cand_mask = jnp.asarray(union_cand_np, dtype=bool)
            pl_cand_pairs = cand_mask[:, None] & lmask[None, :] & valid_pair
            per_res_nll = smallest_mean(contact_lig, pl_cand_pairs, spec["pocket_top_k"], axis=-1, dtype=dtype)
            res_has_lig = jnp.any(pl_cand_pairs, axis=-1)

            if pspec["shared_chains"]:
                m_chains = len(cand_chains)
                k_per_chain = math.ceil(spec["pocket_size"] / m_chains)
                sel_union = jnp.zeros((n_tokens,), dtype=jnp.bool_)
                pc_chain_nlls: list[Any] = []
                pc_chain_has: list[Any] = []
                for cid in cand_chains:
                    cmask_j = jnp.asarray(cand_masks_np[cid], dtype=bool)
                    valid_c = cmask_j & res_has_lig
                    sel_c = select_top_k_mask(per_res_nll, valid_c, k_per_chain)
                    pc_chain_nlls.append(masked_mean(per_res_nll, sel_c, dtype=dtype))
                    pc_chain_has.append(jnp.any(sel_c))
                    sel_union = sel_union | sel_c
                active_m = jnp.stack(pc_chain_has).astype(dtype)
                m_cnt = jnp.sum(active_m)
                safe_m = jnp.where(m_cnt > zero, m_cnt, one)
                pc_nll_l = jnp.where(
                    m_cnt > zero,
                    jnp.sum(active_m * jnp.stack(pc_chain_nlls)) / safe_m,
                    zero,
                )
            else:
                sel_union = select_top_k_mask(per_res_nll, cand_mask & res_has_lig, spec["pocket_size"])
                pc_nll_l = masked_mean(per_res_nll, sel_union, dtype=dtype)

            # Ligand coverage over selected pocket union
            lp_sel_pairs = lmask[:, None] & sel_union[None, :] & valid_pair
            per_atom = smallest_mean(contact_lig, lp_sel_pairs, spec["ligand_top_k"], axis=-1, dtype=dtype)
            lc_nll_l = masked_mean(per_atom, lmask & jnp.any(lp_sel_pairs, axis=-1), dtype=dtype)

            # Pocket entropy over selected pocket union x ligand valid cross pairs
            pl_sel_pairs = sel_union[:, None] & lmask[None, :] & valid_pair
            pe_l = masked_mean(ent_mat, pl_sel_pairs, dtype=dtype)

            pc_l = pc_nll_l / norm
            lc_l = lc_nll_l / norm
            b_l = w_pc * pc_l + w_lc * lc_l + w_pe * pe_l

            lig_pc_nlls.append(pc_nll_l)
            lig_lc_nlls.append(lc_nll_l)
            lig_pe_vals.append(pe_l)
            lig_has_list.append(jnp.any(sel_union))

            terms[f"ligand_binding:{lcid}"] = b_l
            terms[f"pocket_contact:{lcid}"] = pc_l
            terms[f"ligand_coverage:{lcid}"] = lc_l
            terms[f"pocket_entropy:{lcid}"] = pe_l
            terms[f"selected_pocket_size:{lcid}"] = jnp.sum(sel_union.astype(dtype))

        if spec["ligand_weights"] is None:
            raw_lw = [1.0 / float(len(lig_pc_nlls))] * len(lig_pc_nlls)
        else:
            lw_sum = float(sum(spec["ligand_weights"]))
            raw_lw = [float(w) / lw_sum for w in spec["ligand_weights"]]
        lig_w_arr = jnp.asarray(raw_lw, dtype=dtype)
        lig_has_arr = jnp.stack(lig_has_list)
        active_lw = jnp.where(lig_has_arr, lig_w_arr, zero)
        l_denom = jnp.sum(active_lw)
        safe_l_denom = jnp.where(l_denom > zero, l_denom, one)

        pocket_contact_nll = jnp.where(
            l_denom > zero,
            jnp.sum(active_lw * jnp.stack(lig_pc_nlls)) / safe_l_denom,
            zero,
        )
        ligand_coverage_nll = jnp.where(
            l_denom > zero,
            jnp.sum(active_lw * jnp.stack(lig_lc_nlls)) / safe_l_denom,
            zero,
        )
        pocket_entropy = jnp.where(
            l_denom > zero,
            jnp.sum(active_lw * jnp.stack(lig_pe_vals)) / safe_l_denom,
            zero,
        )
        pocket_contact = pocket_contact_nll / norm
        ligand_coverage = ligand_coverage_nll / norm
        ligand_binding = w_pc * pocket_contact + w_lc * ligand_coverage + w_pe * pocket_entropy

        terms["ligand_binding"] = ligand_binding
        terms["pocket_contact"] = pocket_contact
        terms["ligand_coverage"] = ligand_coverage
        terms["pocket_entropy"] = pocket_entropy
        terms["pocket_contact_nll"] = pocket_contact_nll
        terms["ligand_coverage_nll"] = ligand_coverage_nll

        # Base total
        base_total = (
            jnp.asarray(spec["folding_weight"], dtype=dtype) * folding
            + jnp.asarray(spec["binding_weight"], dtype=dtype) * ligand_binding
        )
        if spec["is_multichain"]:
            base_total = base_total + jnp.asarray(spec["assembly_weight"], dtype=dtype) * assembly
        terms["base_loss"] = base_total

        # 4. Optional Helix Bias (protein chains only)
        helix_loss, helix_active, helix_terms = compute_helix_bias_terms(
            logits,
            valid_pair,
            bins,
            prot_spans,
            spec["protein_chain_ids"],
            helix_bias=spec["helix_bias"],
            helix_bias_regions=spec["helix_bias_regions"],
            helix_cutoff_A=spec["helix_cutoff_A"],
            region_keys=self._region_keys,
            dtype=dtype,
            phase=_COMP_PHASE,
        )
        terms.update(helix_terms)

        total = base_total + helix_loss if helix_active else base_total

        # 5. Optional Cyclic Symmetry (protein chains only)
        if self._symmetry_active:
            sym_spec = spec["symmetry"]
            sym_val, sym_valid_orbits, sym_valid_classes = compute_cyclic_distogram_symmetry_loss(
                logits,
                valid_pair,
                prot_spans,
                sym_spec,
                dtype=dtype,
            )
            sym_weighted = jnp.asarray(sym_spec["weight"], dtype=dtype) * sym_val
            terms["symmetry"] = sym_val
            terms["symmetry_weighted"] = sym_weighted
            terms["symmetry_valid_comparisons"] = sym_valid_orbits
            terms["symmetry_valid_block_classes"] = sym_valid_classes
            total = total + sym_weighted

        return LossOutput(total_loss=total, terms=terms, metadata=self.metadata)


def validate_config(config: Mapping[str, Any], loss=None) -> None:
    """Check the active loss on the merged problem."""
    if config["loss"].get("id") != LOSS_ID:
        check_copies(config, _PHASE)
        return
    norm_spec, state = loss_state(config, normalize_ligand_binder_loss_params, _PHASE, loss)
    prot_lengths = protein_lengths(state)
    ligand_ids = [c["chain_id"] for c in state["chains"] if c["kind"] == "ligand"]
    check_ids(prot_lengths, norm_spec["protein_chain_ids"], "protein_chain_ids", _PHASE)
    check_ids(ligand_ids, norm_spec["ligand_chain_ids"], "ligand_chain_ids", _PHASE)

    # Validate candidate pocket residue/range bounds against actual protein chain lengths
    for lcid, pspec in norm_spec["ligand_pockets"].items():
        for cid, res_list in pspec["residues_1based"].items():
            clen = prot_lengths.get(cid)
            if clen is not None and max(res_list) > clen:
                raise cfg_err(
                    _PHASE,
                    f"loss.params.ligand_pockets.{lcid}.residues_1based.{cid}",
                    f"Candidate pocket residue {max(res_list)} on chain {cid!r} exceeds chain length {clen}.",
                )
        for cid, ranges in pspec["residue_ranges_1based"].items():
            clen = prot_lengths.get(cid)
            if clen is not None:
                for r_idx, (s1, e1) in enumerate(ranges):
                    if e1 > clen:
                        raise cfg_err(
                            _PHASE,
                            f"loss.params.ligand_pockets.{lcid}.residue_ranges_1based.{cid}[{r_idx}]",
                            f"Candidate pocket range [{s1}, {e1}] on chain {cid!r} exceeds chain length {clen}.",
                        )

    # Validate helix bias region bounds against actual protein chain lengths
    validate_helix_regions_against_chain_lengths(
        norm_spec["helix_bias_regions"],
        prot_lengths,
        phase=_PHASE,
        field_prefix="loss.params.helix_bias_regions",
    )

    check_copies(config, _PHASE, state, norm_spec.get("symmetry"))
