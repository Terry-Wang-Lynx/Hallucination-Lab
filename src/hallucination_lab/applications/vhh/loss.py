"""Three-term HDC coordinate-free distogram objective for VHH CDR Redesign.

Implements the three-term HDC distogram product loss:
    total = 0.50 * patch_contact + 0.30 * cdr_localization + 0.20 * intra_consistency
where every NLL term is normalized by ln(64). Generalized via StateLossView
topology maps to support single-chain or multi-chain fixed targets and arbitrary
chain order.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from hallucination_lab.applications._common import (
    cfg_err,
    contract_err,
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
    residue_map_to_token_mask_np,
    resolve_dtype,
    resolve_state_view,
    smallest_mean,
)
from hallucination_lab.applications.vhh.defaults import (
    VHH_LOSS_COMPARABILITY_SCOPE,
    VHH_LOSS_ID,
    VHH_LOSS_VERSION,
)
from hallucination_lab.contracts import (
    DiffDeclaration,
    LossInput,
    LossMetadata,
    LossOutput,
)

_PHASE = "vhh.loss.config"
_COMP_PHASE = "vhh.loss.compute"

_TERM_DESCRIPTIONS: dict[str, str] = {
    "patch_contact": "Target hotspot (or target) to VHH CDR top-k contact NLL divided by ln(64).",
    "cdr_localization": "Framework contact avoidance hinge relu(margin - target_to_fr_nll) divided by ln(64).",
    "intra_consistency": "Intra-VHH long-range (seqsep >= intra_seqsep) top-k contact NLL divided by ln(64).",
    "hotspot_cdr_nll": "Unnormalized target hotspot to VHH CDR top-k contact NLL.",
    "framework_contact_nll": "Unnormalized target to VHH framework top-k contact NLL.",
    "framework_avoid_nll": "Unnormalized framework avoidance hinge relu(margin - framework_contact_nll).",
    "intra_nll": "Unnormalized intra-VHH long-range contact NLL.",
}


def normalize_vhh_loss_params(
    *,
    state_id: str | None = None,
    vhh_chain_id: str = "B",
    target_chain_ids: Sequence[str] = ("A",),
    cdr_residues_1based: Sequence[int],
    hotspot_residues_1based: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
    patch_contact_weight: float = 0.50,
    cdr_localization_weight: float = 0.30,
    intra_consistency_weight: float = 0.20,
    hotspot_cutoff_A: float = 20.0,
    hotspot_top_k: int = 10,
    framework_cutoff_A: float = 20.0,
    framework_top_k: int = 10,
    framework_margin: float = 1.0,
    intra_cutoff_A: float = 14.0,
    intra_top_k: int = 2,
    intra_seqsep: int = 9,
    loss_dtype: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    vhh_cid = str(vhh_chain_id).strip()
    if not vhh_cid:
        raise cfg_err(_PHASE, "vhh_chain_id", "vhh_chain_id must be non-empty.")
    if not isinstance(target_chain_ids, Sequence) or isinstance(target_chain_ids, (str, bytes)) or not target_chain_ids:
        raise cfg_err(_PHASE, "target_chain_ids", "target_chain_ids must be a non-empty list of chain IDs.")
    tgt_cids = [str(c).strip() for c in target_chain_ids]
    if any(not c for c in tgt_cids) or len(set(tgt_cids)) != len(tgt_cids):
        raise cfg_err(_PHASE, "target_chain_ids", "target_chain_ids must contain unique non-empty chain IDs.")
    if vhh_cid in tgt_cids:
        raise cfg_err(_PHASE, "vhh_chain_id", f"vhh_chain_id {vhh_cid!r} cannot also be in target_chain_ids.")

    cdrs = sorted(unique_pos_ints(cdr_residues_1based, "cdr_residues_1based", _PHASE))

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

    w_patch = nonneg_float(patch_contact_weight, "patch_contact_weight", _PHASE)
    w_loc = nonneg_float(cdr_localization_weight, "cdr_localization_weight", _PHASE)
    w_intra = nonneg_float(intra_consistency_weight, "intra_consistency_weight", _PHASE)
    if w_patch + w_loc + w_intra <= 0.0:
        raise cfg_err(_PHASE, "loss", "At least one VHH HDC weight must be > 0.")
    if loss_dtype not in (None, "float32", "float64"):
        raise cfg_err(_PHASE, "loss_dtype", f"Unsupported loss_dtype {loss_dtype!r}.")

    spec = {
        "state_id": None if state_id is None else str(state_id),
        "vhh_chain_id": vhh_cid,
        "target_chain_ids": tgt_cids,
        "cdr_residues_1based": cdrs,
        "hotspot_residues_1based": norm_hotspots,
        "patch_contact_weight": w_patch,
        "cdr_localization_weight": w_loc,
        "intra_consistency_weight": w_intra,
        "hotspot_cutoff_A": pos_float(hotspot_cutoff_A, "hotspot_cutoff_A", _PHASE),
        "hotspot_top_k": pos_int(hotspot_top_k, "hotspot_top_k", _PHASE),
        "framework_cutoff_A": pos_float(framework_cutoff_A, "framework_cutoff_A", _PHASE),
        "framework_top_k": pos_int(framework_top_k, "framework_top_k", _PHASE),
        "framework_margin": nonneg_float(framework_margin, "framework_margin", _PHASE),
        "intra_cutoff_A": pos_float(intra_cutoff_A, "intra_cutoff_A", _PHASE),
        "intra_top_k": pos_int(intra_top_k, "intra_top_k", _PHASE),
        "intra_seqsep": nonneg_int(intra_seqsep, "intra_seqsep", _PHASE),
        "loss_dtype": loss_dtype,
    }
    return dict(spec), dict(spec)


class VhhDesignLoss:
    """Three-term HDC distogram loss for VHH CDR Redesign implementing LossProtocol."""

    def __init__(self, **kwargs: Any) -> None:
        _, spec = normalize_vhh_loss_params(**kwargs)
        self._spec = spec
        self._metadata = LossMetadata(
            loss_id=VHH_LOSS_ID,
            loss_version=VHH_LOSS_VERSION,
            params=dict(kwargs),
            term_descriptions=_TERM_DESCRIPTIONS,
            direction="minimize",
            comparability_scope=VHH_LOSS_COMPARABILITY_SCOPE,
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

        vhh_chain = find_chain(view, kind="protein", chain_id=spec["vhh_chain_id"], phase=_COMP_PHASE, field="vhh_chain_id")
        v0, v1 = vhh_chain.token_span
        vhh_len = v1 - v0
        vhh_mask_np = np.zeros(n_tokens, dtype=bool)
        vhh_mask_np[v0:v1] = True

        cdr_mask_np = residue_map_to_token_mask_np(
            view,
            {spec["vhh_chain_id"]: spec["cdr_residues_1based"]},
            n_tokens=n_tokens,
            phase=_COMP_PHASE,
            field="cdr_residues_1based",
        )
        fr_mask_np = vhh_mask_np & (~cdr_mask_np)
        if not np.any(fr_mask_np):
            raise contract_err(_COMP_PHASE, "cdr_residues_1based", f"VHH chain {spec['vhh_chain_id']!r} (len {vhh_len}) has no framework residues outside CDRs.")

        target_mask_np = chains_to_token_mask_np(
            view, spec["target_chain_ids"], kind="protein", n_tokens=n_tokens, phase=_COMP_PHASE, field="target_chain_ids"
        )
        if spec["hotspot_residues_1based"] is not None:
            hotspot_mask_np = residue_map_to_token_mask_np(
                view, spec["hotspot_residues_1based"], n_tokens=n_tokens, phase=_COMP_PHASE, field="hotspot_residues_1based"
            )
        else:
            hotspot_mask_np = target_mask_np.copy()

        # Within-chain residue positions on the VHH chain (chain-order invariant).
        vhh_pos_np = np.zeros(n_tokens, dtype=np.int32)
        vhh_pos_np[v0:v1] = np.arange(vhh_len, dtype=np.int32)

        logits = jnp.asarray(dg.logits, dtype=dtype)
        bins = lower_bin_edges(dg.bin_edges, n_bins, dtype=dtype)
        diag_excl = jnp.arange(n_tokens)[:, None] != jnp.arange(n_tokens)[None, :]
        valid_pair = jnp.asarray(dg.pair_valid_mask, dtype=bool) & diag_excl

        vhh = jnp.asarray(vhh_mask_np, dtype=bool)
        cdr = jnp.asarray(cdr_mask_np, dtype=bool)
        fr = jnp.asarray(fr_mask_np, dtype=bool)
        target = jnp.asarray(target_mask_np, dtype=bool)
        hotspot = jnp.asarray(hotspot_mask_np, dtype=bool)
        vhh_pos = jnp.asarray(vhh_pos_np, dtype=jnp.int32)

        # 1. Intra-VHH consistency (14 A, top-2, seqsep >= 9)
        contact_intra = binary_contact_nll(logits, (bins < spec["intra_cutoff_A"]).astype(dtype), dtype=dtype)
        sep = jnp.abs(vhh_pos[:, None] - vhh_pos[None, :]) >= spec["intra_seqsep"]
        intra_pairs = vhh[:, None] & vhh[None, :] & sep & valid_pair
        intra_per_res = smallest_mean(contact_intra, intra_pairs, spec["intra_top_k"], axis=-1, dtype=dtype)
        intra_nll = masked_mean(intra_per_res, vhh & jnp.any(intra_pairs, axis=-1), dtype=dtype)

        # 2. Hotspot-to-CDR patch contact (20 A, top-10)
        contact_hot = binary_contact_nll(logits, (bins < spec["hotspot_cutoff_A"]).astype(dtype), dtype=dtype)
        hot_pairs = hotspot[:, None] & cdr[None, :] & valid_pair
        hot_per_res = smallest_mean(contact_hot, hot_pairs, spec["hotspot_top_k"], axis=-1, dtype=dtype)
        hotspot_cdr_nll = masked_mean(hot_per_res, hotspot & jnp.any(hot_pairs, axis=-1), dtype=dtype)

        # 3. Framework contact avoidance / CDR localization (20 A, top-10, margin 1.0)
        if spec["framework_cutoff_A"] == spec["hotspot_cutoff_A"]:
            contact_fr = contact_hot
        else:
            contact_fr = binary_contact_nll(logits, (bins < spec["framework_cutoff_A"]).astype(dtype), dtype=dtype)
        fr_pairs = target[:, None] & fr[None, :] & valid_pair
        fr_best = smallest_mean(contact_fr, fr_pairs, spec["framework_top_k"], axis=-1, dtype=dtype)
        framework_contact_nll = masked_mean(fr_best, target & jnp.any(fr_pairs, axis=-1), dtype=dtype)
        framework_avoid_nll = jax.nn.relu(jnp.asarray(spec["framework_margin"], dtype=dtype) - framework_contact_nll)

        norm = jnp.asarray(LN_64, dtype=dtype)
        patch_contact = hotspot_cdr_nll / norm
        cdr_localization = framework_avoid_nll / norm
        intra_consistency = intra_nll / norm

        total = (
            jnp.asarray(spec["patch_contact_weight"], dtype=dtype) * patch_contact
            + jnp.asarray(spec["cdr_localization_weight"], dtype=dtype) * cdr_localization
            + jnp.asarray(spec["intra_consistency_weight"], dtype=dtype) * intra_consistency
        )
        return LossOutput(
            total_loss=total,
            terms={
                "patch_contact": patch_contact,
                "cdr_localization": cdr_localization,
                "intra_consistency": intra_consistency,
                "hotspot_cdr_nll": hotspot_cdr_nll,
                "framework_contact_nll": framework_contact_nll,
                "framework_avoid_nll": framework_avoid_nll,
                "intra_nll": intra_nll,
            },
            metadata=self._metadata,
        )


def build_vhh_loss(**params: Any) -> VhhDesignLoss:
    return VhhDesignLoss(**params)
