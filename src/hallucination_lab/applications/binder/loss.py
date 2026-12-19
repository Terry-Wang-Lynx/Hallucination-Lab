"""Independent coordinate-free distogram objective for Protein Binder Design.

No CDR or antibody annotations required. Supports de novo or redesigned binders
against single-chain or multi-chain fixed protein targets, with or without
target hotspots. Default weights and cutoffs are configurable starting defaults
and do not constitute experimental binding guarantees.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from hallucination_lab.applications._common import (
    cfg_err,
    nonneg_float,
    nonneg_int,
    pos_float,
    pos_int,
    unique_pos_ints,
)
from hallucination_lab.applications._distogram import (
    LN_64,
    binary_contact_nll,
    chains_to_token_mask_np,
    find_chain,
    lower_bin_edges,
    masked_mean,
    normalized_entropy,
    residue_map_to_token_mask_np,
    resolve_dtype,
    resolve_state_view,
    smallest_mean,
)
from hallucination_lab.applications.binder.defaults import (
    BINDER_LOSS_COMPARABILITY_SCOPE,
    BINDER_LOSS_ID,
    BINDER_LOSS_VERSION,
)
from hallucination_lab.contracts import (
    DiffDeclaration,
    LossInput,
    LossMetadata,
    LossOutput,
)

_PHASE = "binder.loss.config"
_COMP_PHASE = "binder.loss.compute"

_TERM_DESCRIPTIONS: dict[str, str] = {
    "interface_contact": "Target-binder interface contact NLL (hotspot-anchored or best-patch) divided by ln(64).",
    "binder_folding": "Intra-binder long-range contact NLL divided by ln(64).",
    "interface_entropy": "Mean normalized distogram Shannon entropy across active target-binder pairs.",
    "interface_contact_nll": "Unnormalized target-binder interface contact NLL.",
    "binder_folding_nll": "Unnormalized intra-binder long-range contact NLL.",
    "binder_entropy": "Diagnostic mean normalized distogram Shannon entropy across intra-binder long-range pairs.",
}


def normalize_binder_loss_params(
    *,
    state_id: str | None = None,
    binder_chain_id: str = "B",
    target_chain_ids: Sequence[str] = ("A",),
    hotspot_residues_1based: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
    interface_contact_weight: float = 0.50,
    binder_folding_weight: float = 0.30,
    interface_entropy_weight: float = 0.20,
    interface_cutoff_A: float = 14.0,
    interface_top_k: int = 8,
    binder_target_top_k: int = 2,
    interface_patch_size: int = 12,
    intra_cutoff_A: float = 14.0,
    intra_top_k: int = 2,
    intra_seqsep: int = 9,
    loss_dtype: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    bind_cid = str(binder_chain_id).strip()
    if not bind_cid:
        raise cfg_err(_PHASE, "binder_chain_id", "binder_chain_id must be non-empty.")
    if not isinstance(target_chain_ids, Sequence) or isinstance(target_chain_ids, (str, bytes)) or not target_chain_ids:
        raise cfg_err(_PHASE, "target_chain_ids", "target_chain_ids must be a non-empty list of chain IDs.")
    tgt_cids = [str(c).strip() for c in target_chain_ids]
    if any(not c for c in tgt_cids) or len(set(tgt_cids)) != len(tgt_cids):
        raise cfg_err(_PHASE, "target_chain_ids", "target_chain_ids must contain unique non-empty chain IDs.")
    if bind_cid in tgt_cids:
        raise cfg_err(_PHASE, "binder_chain_id", f"binder_chain_id {bind_cid!r} cannot also be in target_chain_ids.")

    norm_hotspots: dict[str, list[int]] | None = None
    if hotspot_residues_1based is not None:
        if isinstance(hotspot_residues_1based, Mapping):
            if hotspot_residues_1based:
                norm_hotspots = {}
                for cid, res in hotspot_residues_1based.items():
                    cids = str(cid).strip()
                    if cids not in tgt_cids:
                        raise cfg_err(_PHASE, f"hotspot_residues_1based.{cids}", f"Hotspot chain {cids!r} not in target_chain_ids {tgt_cids}.")
                    norm_hotspots[cids] = sorted(unique_pos_ints(res, f"hotspot_residues_1based.{cids}", _PHASE))
        else:
            if len(tgt_cids) != 1:
                raise cfg_err(_PHASE, "hotspot_residues_1based", "Use {chain_id: [1-based residues]} for multi-chain targets.")
            vals = unique_pos_ints(hotspot_residues_1based, "hotspot_residues_1based", _PHASE, allow_empty=True)
            if vals:
                norm_hotspots = {tgt_cids[0]: sorted(vals)}

    w_iface = nonneg_float(interface_contact_weight, "interface_contact_weight", _PHASE)
    w_fold = nonneg_float(binder_folding_weight, "binder_folding_weight", _PHASE)
    w_ent = nonneg_float(interface_entropy_weight, "interface_entropy_weight", _PHASE)
    if w_iface + w_fold + w_ent <= 0.0:
        raise cfg_err(_PHASE, "loss", "At least one Binder loss weight must be > 0.")
    if loss_dtype not in (None, "float32", "float64"):
        raise cfg_err(_PHASE, "loss_dtype", f"Unsupported loss_dtype {loss_dtype!r}.")

    spec = {
        "state_id": None if state_id is None else str(state_id),
        "binder_chain_id": bind_cid,
        "target_chain_ids": tgt_cids,
        "hotspot_residues_1based": norm_hotspots,
        "interface_contact_weight": w_iface,
        "binder_folding_weight": w_fold,
        "interface_entropy_weight": w_ent,
        "interface_cutoff_A": pos_float(interface_cutoff_A, "interface_cutoff_A", _PHASE),
        "interface_top_k": pos_int(interface_top_k, "interface_top_k", _PHASE),
        "binder_target_top_k": pos_int(binder_target_top_k, "binder_target_top_k", _PHASE),
        "interface_patch_size": pos_int(interface_patch_size, "interface_patch_size", _PHASE),
        "intra_cutoff_A": pos_float(intra_cutoff_A, "intra_cutoff_A", _PHASE),
        "intra_top_k": pos_int(intra_top_k, "intra_top_k", _PHASE),
        "intra_seqsep": nonneg_int(intra_seqsep, "intra_seqsep", _PHASE),
        "loss_dtype": loss_dtype,
    }
    return dict(spec), dict(spec)


class BinderDesignLoss:
    """Coordinate-free distogram loss for Protein Binder Design implementing LossProtocol."""

    def __init__(self, **kwargs: Any) -> None:
        _, spec = normalize_binder_loss_params(**kwargs)
        self._spec = spec
        self._metadata = LossMetadata(
            loss_id=BINDER_LOSS_ID,
            loss_version=BINDER_LOSS_VERSION,
            params=dict(kwargs),
            term_descriptions=_TERM_DESCRIPTIONS,
            direction="minimize",
            comparability_scope=BINDER_LOSS_COMPARABILITY_SCOPE,
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        spec = self._spec
        view = resolve_state_view(loss_input.states, spec["state_id"], phase=_COMP_PHASE)
        dg = view.distogram
        n_tokens, _, n_bins = dg.logits.shape
        _, dtype = resolve_dtype(dg.logits, spec["loss_dtype"])

        bind_chain = find_chain(view, kind="protein", chain_id=spec["binder_chain_id"], phase=_COMP_PHASE, field="binder_chain_id")
        b0, b1 = bind_chain.token_span
        b_len = b1 - b0
        binder_mask_np = np.zeros(n_tokens, dtype=bool)
        binder_mask_np[b0:b1] = True

        target_mask_np = chains_to_token_mask_np(
            view, spec["target_chain_ids"], kind="protein", n_tokens=n_tokens, phase=_COMP_PHASE, field="target_chain_ids"
        )
        has_hotspots = spec["hotspot_residues_1based"] is not None
        if has_hotspots:
            site_mask_np = residue_map_to_token_mask_np(
                view, spec["hotspot_residues_1based"], n_tokens=n_tokens, phase=_COMP_PHASE, field="hotspot_residues_1based"
            )
        else:
            site_mask_np = target_mask_np.copy()

        b_pos_np = np.zeros(n_tokens, dtype=np.int32)
        b_pos_np[b0:b1] = np.arange(b_len, dtype=np.int32)

        logits = jnp.asarray(dg.logits, dtype=dtype)
        bins = lower_bin_edges(dg.bin_edges, n_bins, dtype=dtype)
        diag_excl = jnp.arange(n_tokens)[:, None] != jnp.arange(n_tokens)[None, :]
        valid_pair = jnp.asarray(dg.pair_valid_mask, dtype=bool) & diag_excl

        binder = jnp.asarray(binder_mask_np, dtype=bool)
        target = jnp.asarray(target_mask_np, dtype=bool)
        site = jnp.asarray(site_mask_np, dtype=bool)
        b_pos = jnp.asarray(b_pos_np, dtype=jnp.int32)

        # 1. Interface contact NLL
        contact_iface = binary_contact_nll(logits, (bins < spec["interface_cutoff_A"]).astype(dtype), dtype=dtype)
        if has_hotspots:
            iface_pairs = site[:, None] & binder[None, :] & valid_pair
            per_hot = smallest_mean(contact_iface, iface_pairs, spec["interface_top_k"], axis=-1, dtype=dtype)
            iface_nll = masked_mean(per_hot, site & jnp.any(iface_pairs, axis=-1), dtype=dtype)
        else:
            bt_pairs = binder[:, None] & target[None, :] & valid_pair
            per_binder = smallest_mean(contact_iface, bt_pairs, spec["binder_target_top_k"], axis=-1, dtype=dtype)
            binder_valid = binder & jnp.any(bt_pairs, axis=-1)
            iface_nll = smallest_mean(per_binder, binder_valid, spec["interface_patch_size"], axis=0, dtype=dtype)

        # 2. Intra-binder folding compactness
        if spec["intra_cutoff_A"] == spec["interface_cutoff_A"]:
            contact_intra = contact_iface
        else:
            contact_intra = binary_contact_nll(logits, (bins < spec["intra_cutoff_A"]).astype(dtype), dtype=dtype)
        sep = jnp.abs(b_pos[:, None] - b_pos[None, :]) >= spec["intra_seqsep"]
        intra_pairs = binder[:, None] & binder[None, :] & sep & valid_pair
        intra_per_res = smallest_mean(contact_intra, intra_pairs, spec["intra_top_k"], axis=-1, dtype=dtype)
        intra_nll = masked_mean(intra_per_res, binder & jnp.any(intra_pairs, axis=-1), dtype=dtype)

        # 3. Interface sharpness (normalized Shannon entropy)
        ent_mat = normalized_entropy(logits, dtype=dtype)
        ent_iface_pairs = site[:, None] & binder[None, :] & valid_pair
        iface_ent = masked_mean(ent_mat, ent_iface_pairs, dtype=dtype)
        binder_ent = masked_mean(ent_mat, intra_pairs, dtype=dtype)

        norm = jnp.asarray(LN_64, dtype=dtype)
        interface_contact = iface_nll / norm
        binder_folding = intra_nll / norm

        total = (
            jnp.asarray(spec["interface_contact_weight"], dtype=dtype) * interface_contact
            + jnp.asarray(spec["binder_folding_weight"], dtype=dtype) * binder_folding
            + jnp.asarray(spec["interface_entropy_weight"], dtype=dtype) * iface_ent
        )
        return LossOutput(
            total_loss=total,
            terms={
                "interface_contact": interface_contact,
                "binder_folding": binder_folding,
                "interface_entropy": iface_ent,
                "interface_contact_nll": iface_nll,
                "binder_folding_nll": intra_nll,
                "binder_entropy": binder_ent,
            },
            metadata=self._metadata,
        )


def build_binder_loss(**params: Any) -> BinderDesignLoss:
    return BinderDesignLoss(**params)
