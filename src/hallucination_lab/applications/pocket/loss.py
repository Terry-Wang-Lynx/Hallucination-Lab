"""Coordinate-free distogram objective for Pocket Design.

Supports single- or multi-chain pockets, one or multiple given ligands, and
optional fixed-scaffold reference distogram supervision (omitted for new-pocket
design without a reference structure). Contact terms integrate distogram
probability over the bounded distance window [clash_cutoff_A, contact_cutoff_A),
excluding bins below clash_cutoff_A; this is a distogram-level distance window
only and does not guarantee all-atom clash absence or experimental binding.
Default weights and cutoffs are configurable starting defaults.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from hallucination_lab.applications._common import (
    AF3_DISTOGRAM_EDGES_A,
    AF3_DISTOGRAM_NUM_BINS,
    cfg_err,
    contract_err,
    nonneg_float,
    pos_float,
    pos_int,
    unique_pos_ints,
)
from hallucination_lab.applications._distogram import (
    LN_64,
    binary_contact_nll,
    find_chain,
    lower_bin_edges,
    masked_mean,
    normalized_entropy,
    residue_map_to_token_mask_np,
    resolve_dtype,
    resolve_state_view,
    smallest_mean,
)
from hallucination_lab.applications.pocket.defaults import (
    AVAILABLE_PRESETS,
    POCKET_LOSS_COMPARABILITY_SCOPE,
    POCKET_LOSS_ID,
    POCKET_LOSS_VERSION,
    load_preset_data,
)
from hallucination_lab.contracts import (
    DiffDeclaration,
    LossInput,
    LossMetadata,
    LossOutput,
)

_PHASE = "pocket.loss.config"
_COMP_PHASE = "pocket.loss.compute"

_TERM_DESCRIPTIONS: dict[str, str] = {
    "pocket_contact": "Mean per-ligand distance-windowed [clash_cutoff_A, contact_cutoff_A) pocket-residue to ligand-atom top-k contact NLL / ln(64).",
    "ligand_coverage": "Mean per-ligand distance-windowed [clash_cutoff_A, contact_cutoff_A) ligand-atom to pocket-residue top-k contact NLL / ln(64).",
    "pocket_entropy": "Mean per-ligand normalized distogram Shannon entropy across pocket-ligand pairs.",
    "scaffold_preservation": "Optional fixed-scaffold reference Cbeta-Cbeta distogram cross-entropy / ln(64) (0 when no reference).",
    "pocket_contact_nll": "Unnormalized pocket-residue to ligand-atom contact NLL.",
    "ligand_coverage_nll": "Unnormalized ligand-atom to pocket-residue contact NLL.",
    "scaffold_nll": "Unnormalized fixed-scaffold reference cross-entropy (0 when no reference).",
}


def _norm_chain_res_map(raw: Any, field: str) -> dict[str, list[int]]:
    if not isinstance(raw, Mapping) or not raw:
        raise cfg_err(_PHASE, field, f"{field} must be a non-empty mapping of chain_id -> [1-based residues].")
    out: dict[str, list[int]] = {}
    for cid, rs in raw.items():
        cids = str(cid).strip()
        if not cids:
            raise cfg_err(_PHASE, field, f"Empty chain_id in {field}.")
        out[cids] = sorted(unique_pos_ints(rs, f"{field}.{cids}", _PHASE))
    return out


def _norm_ref_pairs(raw: Any) -> list[list[Any]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise cfg_err(_PHASE, "reference_scaffold_pairs", "reference_scaffold_pairs must be a list of [c1, r1, c2, r2, bin].")
    out: list[list[Any]] = []
    for i, item in enumerate(raw):
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 5:
            raise cfg_err(_PHASE, f"reference_scaffold_pairs[{i}]", "Each reference pair must be [chain1, res1_1b, chain2, res2_1b, bin_idx].")
        c1, c2 = str(item[0]).strip(), str(item[2]).strip()
        if not c1 or not c2:
            raise cfg_err(_PHASE, f"reference_scaffold_pairs[{i}]", "Reference pair chain IDs must be non-empty.")
        r1 = pos_int(item[1], f"reference_scaffold_pairs[{i}][1]", _PHASE)
        r2 = pos_int(item[3], f"reference_scaffold_pairs[{i}][3]", _PHASE)
        b = item[4]
        if isinstance(b, bool) or not isinstance(b, int) or b < 0 or b >= AF3_DISTOGRAM_NUM_BINS:
            raise cfg_err(_PHASE, f"reference_scaffold_pairs[{i}][4]", f"bin_idx must be in [0, {AF3_DISTOGRAM_NUM_BINS - 1}], got {b!r}.")
        if c1 == c2 and r1 == r2:
            raise cfg_err(_PHASE, f"reference_scaffold_pairs[{i}]", f"Reference pair ({c1}:{r1}, {c2}:{r2}) cannot be a self-pair.")
        out.append([c1, r1, c2, r2, int(b)])
    return out


def normalize_pocket_loss_params(
    *,
    preset: str | None = None,
    preset_digest: str | None = None,
    state_id: str | None = None,
    pocket_residues_1based: Mapping[str, Sequence[int]],
    ligand_chain_ids: Sequence[str] = ("C",),
    ligand_pocket_map: Mapping[str, Mapping[str, Sequence[int]]] | None = None,
    reference_scaffold_pairs: Sequence[Sequence[Any]] | None = None,
    pocket_contact_weight: float = 0.45,
    ligand_coverage_weight: float = 0.35,
    pocket_entropy_weight: float = 0.20,
    scaffold_weight: float = 0.25,
    contact_cutoff_A: float = 8.0,
    clash_cutoff_A: float = 2.3125,
    pocket_top_k: int = 3,
    ligand_top_k: int = 2,
    loss_dtype: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    preset_data: dict[str, Any] | None = None
    resolved_digest: str | None = None
    if preset is not None:
        if preset not in AVAILABLE_PRESETS:
            raise cfg_err(_PHASE, "preset", f"Unknown Pocket preset {preset!r}.")
        preset_data, resolved_digest = load_preset_data(preset)
        if preset_digest is not None and str(preset_digest) != resolved_digest:
            raise cfg_err(_PHASE, "preset_digest", f"preset_digest {preset_digest!r} disagrees with built-in {preset!r}.")
    elif preset_digest is not None:
        raise cfg_err(_PHASE, "preset_digest", "preset_digest requires preset.")

    pocket_map = _norm_chain_res_map(pocket_residues_1based, "pocket_residues_1based")
    if not isinstance(ligand_chain_ids, Sequence) or isinstance(ligand_chain_ids, (str, bytes)) or not ligand_chain_ids:
        raise cfg_err(_PHASE, "ligand_chain_ids", "ligand_chain_ids must be a non-empty list of ligand chain IDs.")
    lig_cids = [str(c).strip() for c in ligand_chain_ids]
    if any(not c for c in lig_cids) or len(set(lig_cids)) != len(lig_cids):
        raise cfg_err(_PHASE, "ligand_chain_ids", "ligand_chain_ids must contain unique non-empty chain IDs.")

    norm_lpm: dict[str, dict[str, list[int]]] | None = None
    if ligand_pocket_map is not None:
        if not isinstance(ligand_pocket_map, Mapping):
            raise cfg_err(_PHASE, "ligand_pocket_map", "ligand_pocket_map must be a mapping of ligand_chain_id -> {protein_chain_id: [residues]}.")
        norm_lpm = {}
        for lcid, pmap in ligand_pocket_map.items():
            lcids = str(lcid).strip()
            if lcids not in lig_cids:
                raise cfg_err(_PHASE, f"ligand_pocket_map.{lcids}", f"Unknown ligand chain {lcids!r}; expected one of {lig_cids}.")
            norm_lpm[lcids] = _norm_chain_res_map(pmap, f"ligand_pocket_map.{lcids}")

    editable_sites = {(cid, r) for cid, rs in pocket_map.items() for r in rs}
    meta_ref = _norm_ref_pairs(reference_scaffold_pairs) if reference_scaffold_pairs is not None else None
    if meta_ref is not None:
        for i, (c1, r1, c2, r2, _b) in enumerate(meta_ref):
            if (c1, r1) in editable_sites or (c2, r2) in editable_sites:
                raise cfg_err(
                    _PHASE,
                    f"reference_scaffold_pairs[{i}]",
                    f"Reference scaffold pair ({c1}:{r1}, {c2}:{r2}) overlaps editable pocket residue; "
                    "reference_scaffold_pairs must constrain fixed scaffold residues only.",
                )
        eff_ref = meta_ref
    elif preset_data is not None:
        preset_cid = str(preset_data["scaffold"]["chain_id"]).strip()
        if len(pocket_map) == 1:
            target_cid = next(iter(pocket_map.keys()))
        elif preset_cid in pocket_map:
            target_cid = preset_cid
        else:
            raise cfg_err(
                _PHASE,
                "pocket_residues_1based",
                f"Built-in preset {preset!r} reference scaffold expects a single scaffold chain or chain {preset_cid!r}, "
                f"got {sorted(pocket_map)}.",
            )
        raw_preset_ref = _norm_ref_pairs(preset_data.get("reference_scaffold_pairs") or [])
        eff_ref = []
        for c1, r1, c2, r2, b in raw_preset_ref:
            mc1 = target_cid if c1 == preset_cid else c1
            mc2 = target_cid if c2 == preset_cid else c2
            if (mc1, r1) in editable_sites or (mc2, r2) in editable_sites:
                continue
            eff_ref.append([mc1, r1, mc2, r2, b])
    else:
        eff_ref = []

    c_cut = pos_float(contact_cutoff_A, "contact_cutoff_A", _PHASE)
    clash_cut = nonneg_float(clash_cutoff_A, "clash_cutoff_A", _PHASE)
    if clash_cut >= c_cut:
        raise cfg_err(_PHASE, "clash_cutoff_A", f"clash_cutoff_A ({clash_cut}) must be < contact_cutoff_A ({c_cut}).")
    if not any(clash_cut <= edge < c_cut for edge in (0.0, *AF3_DISTOGRAM_EDGES_A)):
        raise cfg_err(
            _PHASE,
            "contact_cutoff_A",
            f"No AF3 distogram bins fall in [{clash_cut}, {c_cut}).",
        )

    w_pc = nonneg_float(pocket_contact_weight, "pocket_contact_weight", _PHASE)
    w_lc = nonneg_float(ligand_coverage_weight, "ligand_coverage_weight", _PHASE)
    w_pe = nonneg_float(pocket_entropy_weight, "pocket_entropy_weight", _PHASE)
    w_sc = nonneg_float(scaffold_weight, "scaffold_weight", _PHASE)
    if (w_pc + w_lc + w_pe + (w_sc if eff_ref else 0.0)) <= 0.0:
        raise cfg_err(_PHASE, "loss", "At least one active Pocket loss weight must be > 0.")
    if loss_dtype not in (None, "float32", "float64"):
        raise cfg_err(_PHASE, "loss_dtype", f"Unsupported loss_dtype {loss_dtype!r}.")

    meta = {
        "preset": preset,
        "preset_digest": resolved_digest,
        "state_id": None if state_id is None else str(state_id),
        "pocket_residues_1based": pocket_map,
        "ligand_chain_ids": lig_cids,
        "ligand_pocket_map": norm_lpm,
        "reference_scaffold_pairs": meta_ref,
        "pocket_contact_weight": w_pc,
        "ligand_coverage_weight": w_lc,
        "pocket_entropy_weight": w_pe,
        "scaffold_weight": w_sc,
        "contact_cutoff_A": c_cut,
        "clash_cutoff_A": clash_cut,
        "pocket_top_k": pos_int(pocket_top_k, "pocket_top_k", _PHASE),
        "ligand_top_k": pos_int(ligand_top_k, "ligand_top_k", _PHASE),
        "loss_dtype": loss_dtype,
    }
    runtime = dict(meta)
    runtime["reference_scaffold_pairs"] = eff_ref
    return meta, runtime


class PocketDesignLoss:
    """Coordinate-free distogram loss for Pocket Design implementing LossProtocol."""

    def __init__(self, **kwargs: Any) -> None:
        _, spec = normalize_pocket_loss_params(**kwargs)
        self._spec = spec
        self._metadata = LossMetadata(
            loss_id=POCKET_LOSS_ID,
            loss_version=POCKET_LOSS_VERSION,
            params=dict(kwargs),
            term_descriptions=_TERM_DESCRIPTIONS,
            direction="minimize",
            comparability_scope=POCKET_LOSS_COMPARABILITY_SCOPE,
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        spec = self._spec
        view = resolve_state_view(loss_input.states, spec["state_id"], phase=_COMP_PHASE)
        dg = view.distogram
        n_tokens, _, n_bins = dg.logits.shape
        _, dtype = resolve_dtype(dg.logits, spec["loss_dtype"])

        logits = jnp.asarray(dg.logits, dtype=dtype)
        bins = lower_bin_edges(dg.bin_edges, n_bins, dtype=dtype)
        contact_bin_mask = ((bins >= spec["clash_cutoff_A"]) & (bins < spec["contact_cutoff_A"])).astype(dtype)

        diag_excl = jnp.arange(n_tokens)[:, None] != jnp.arange(n_tokens)[None, :]
        valid_pair = jnp.asarray(dg.pair_valid_mask, dtype=bool) & diag_excl
        contact_nll_mat = binary_contact_nll(logits, contact_bin_mask, dtype=dtype)
        ent_mat = normalized_entropy(logits, dtype=dtype)

        default_pocket_mask_np = residue_map_to_token_mask_np(
            view, spec["pocket_residues_1based"], n_tokens=n_tokens, phase=_COMP_PHASE, field="pocket_residues_1based"
        )
        lpm = spec["ligand_pocket_map"] or {}

        pc_nlls: list[Any] = []
        lc_nlls: list[Any] = []
        pe_vals: list[Any] = []
        for lcid in spec["ligand_chain_ids"]:
            lchain = find_chain(view, kind="ligand", chain_id=lcid, phase=_COMP_PHASE, field="ligand_chain_ids")
            l0, l1 = lchain.token_span
            lig_mask_np = np.zeros(n_tokens, dtype=bool)
            lig_mask_np[l0:l1] = True
            if lcid in lpm:
                pmask_np = residue_map_to_token_mask_np(
                    view, lpm[lcid], n_tokens=n_tokens, phase=_COMP_PHASE, field=f"ligand_pocket_map.{lcid}"
                )
            else:
                pmask_np = default_pocket_mask_np

            pmask = jnp.asarray(pmask_np, dtype=bool)
            lmask = jnp.asarray(lig_mask_np, dtype=bool)
            pl_pairs = pmask[:, None] & lmask[None, :] & valid_pair

            per_res = smallest_mean(contact_nll_mat, pl_pairs, spec["pocket_top_k"], axis=-1, dtype=dtype)
            pc_nlls.append(masked_mean(per_res, pmask & jnp.any(pl_pairs, axis=-1), dtype=dtype))

            lp_pairs = lmask[:, None] & pmask[None, :] & valid_pair
            per_atom = smallest_mean(contact_nll_mat, lp_pairs, spec["ligand_top_k"], axis=-1, dtype=dtype)
            lc_nlls.append(masked_mean(per_atom, lmask & jnp.any(lp_pairs, axis=-1), dtype=dtype))

            pe_vals.append(masked_mean(ent_mat, pl_pairs, dtype=dtype))

        n_lig = jnp.asarray(float(len(spec["ligand_chain_ids"])), dtype=dtype)
        pocket_contact_nll = sum(pc_nlls) / n_lig
        ligand_coverage_nll = sum(lc_nlls) / n_lig
        pocket_entropy = sum(pe_vals) / n_lig

        norm = jnp.asarray(LN_64, dtype=dtype)
        pocket_contact = pocket_contact_nll / norm
        ligand_coverage = ligand_coverage_nll / norm

        # Optional fixed-scaffold reference distogram cross-entropy (0 when omitted)
        ref_pairs = spec["reference_scaffold_pairs"]
        if ref_pairs:
            prot_spans = {c.chain_id: c.token_span for c in view.topology_map.chains if c.kind == "protein"}
            i_list: list[int] = []
            j_list: list[int] = []
            b_list: list[int] = []
            for c1, r1, c2, r2, bidx in ref_pairs:
                if c1 not in prot_spans or c2 not in prot_spans:
                    raise contract_err(_COMP_PHASE, "reference_scaffold_pairs", f"Reference pair chain ({c1!r}, {c2!r}) missing in protein chains {sorted(prot_spans)}.")
                t1_0, t1_1 = prot_spans[c1]
                t2_0, t2_1 = prot_spans[c2]
                if r1 > (t1_1 - t1_0) or r2 > (t2_1 - t2_0):
                    raise contract_err(_COMP_PHASE, "reference_scaffold_pairs", f"Reference pair ({c1}:{r1}, {c2}:{r2}) exceeds chain length.")
                i_list.append(t1_0 + r1 - 1)
                j_list.append(t2_0 + r2 - 1)
                b_list.append(bidx)
            i_arr = jnp.asarray(i_list, dtype=jnp.int32)
            j_arr = jnp.asarray(j_list, dtype=jnp.int32)
            b_arr = jnp.asarray(b_list, dtype=jnp.int32)
            pair_logits = logits[i_arr, j_arr, :]
            pair_valid = valid_pair[i_arr, j_arr]
            log_probs = jax.nn.log_softmax(pair_logits, axis=-1)
            ce = -log_probs[jnp.arange(len(b_list)), b_arr]
            scaffold_nll = masked_mean(ce, pair_valid, dtype=dtype)
            scaffold_preservation = scaffold_nll / norm
        else:
            scaffold_nll = jnp.asarray(0.0, dtype=dtype)
            scaffold_preservation = jnp.asarray(0.0, dtype=dtype)

        total = (
            jnp.asarray(spec["pocket_contact_weight"], dtype=dtype) * pocket_contact
            + jnp.asarray(spec["ligand_coverage_weight"], dtype=dtype) * ligand_coverage
            + jnp.asarray(spec["pocket_entropy_weight"], dtype=dtype) * pocket_entropy
            + jnp.asarray(spec["scaffold_weight"], dtype=dtype) * scaffold_preservation
        )
        return LossOutput(
            total_loss=total,
            terms={
                "pocket_contact": pocket_contact,
                "ligand_coverage": ligand_coverage,
                "pocket_entropy": pocket_entropy,
                "scaffold_preservation": scaffold_preservation,
                "pocket_contact_nll": pocket_contact_nll,
                "ligand_coverage_nll": ligand_coverage_nll,
                "scaffold_nll": scaffold_nll,
            },
            metadata=self._metadata,
        )


def build_pocket_loss(**params: Any) -> PocketDesignLoss:
    return PocketDesignLoss(**params)
