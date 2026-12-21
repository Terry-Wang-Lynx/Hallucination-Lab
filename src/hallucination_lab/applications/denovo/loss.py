"""Coordinate-free distogram objective for single-chain De novo Design.

Optimizes single-chain folding F = 0.80 intra_contact + 0.20 intra_entropy
(14 A long-range contacts with |i - j| >= 9, top-2 per residue, normalized by
ln(64), plus normalized Shannon entropy across all valid long-range pairs),
with optional global or contiguous-region bounded linear helix bias
``-bias * mean(P(i, i+3 < 6 A))`` added independently on top of ``base_loss``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .._checks import loss_state, protein_lengths
from .._common import (
    loss_metadata,
    AF3_DISTOGRAM_EDGES_A,
    cfg_err,
    contract_err,
    nonneg_float,
    nonneg_int,
    pos_float,
    pos_int,
)
from .._distogram import (
    binary_contact_nll,
    build_helix_region_keys,
    compute_chain_folding_terms,
    compute_helix_bias_terms,
    find_chain,
    lower_bin_edges,
    normalize_helix_bias_params,
    normalized_entropy,
    resolve_dtype,
    resolve_state_view,
    validate_helix_regions_against_chain_lengths,
)
from .defaults import LOSS_ID
from hallucination_lab.contracts import (
    LossInput,
    LossOutput,
)

_PHASE = "denovo.loss.config"
_COMP_PHASE = "denovo.loss.compute"

def _build_term_descriptions(
    chain_id: str,
    *,
    helix_bias: float,
    helix_bias_regions: Sequence[Mapping[str, Any]] | None,
    region_keys: Sequence[tuple[str, str]],
) -> dict[str, str]:
    descs: dict[str, str] = {
        "base_loss": "Base single-chain folding objective F (intra_contact + intra_entropy) excluding helix bias.",
        "folding": "Single-chain folding score F = intra_contact_weight * intra_contact + intra_entropy_weight * intra_entropy.",
        "intra_contact": "Long-range intra-chain contact NLL divided by ln(64).",
        "intra_entropy": "Normalized distogram Shannon entropy across valid long-range intra-chain pairs.",
        "intra_contact_nll": "Unnormalized long-range intra-chain contact NLL.",
        f"folding:{chain_id}": f"Folding score F for physical chain {chain_id!r}.",
        f"intra_contact:{chain_id}": f"Long-range intra-chain contact NLL / ln(64) for physical chain {chain_id!r}.",
        f"intra_entropy:{chain_id}": f"Normalized long-range intra-chain Shannon entropy for physical chain {chain_id!r}.",
        "helix_bias_loss": "Total bounded linear helix bias term added to base_loss (0 when disabled).",
    }
    if float(helix_bias) != 0.0:
        descs["helix_contact_prob"] = (
            f"Mean intra-chain (i, i+3) contact probability (< helix_cutoff_A) for physical chain {chain_id!r}."
        )
    if helix_bias_regions:
        for reg, (pk, lk) in zip(helix_bias_regions, region_keys, strict=True):
            span_txt = (
                f"{reg['chain_id']}:{reg['start_1based']}-{reg['end_1based']}"
                if "start_1based" in reg
                else str(reg["chain_id"])
            )
            descs[pk] = f"Mean intra-segment (i, i+3) contact probability (< helix_cutoff_A) for region {span_txt}."
            descs[lk] = f"Weighted bounded linear helix bias (-bias * mean(P)) for region {span_txt}."
    return descs


def normalize_denovo_loss_params(
    *,
    state_id: str | None = None,
    chain_id: str = "A",
    intra_contact_weight: float = 0.80,
    intra_entropy_weight: float = 0.20,
    intra_cutoff_A: float = 14.0,
    intra_top_k: int = 2,
    intra_seqsep: int = 9,
    helix_bias: float = 0.0,
    helix_bias_regions: Sequence[Mapping[str, Any]] | None = None,
    helix_cutoff_A: float = 6.0,
    loss_dtype: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(chain_id, str) or not chain_id.strip():
        raise cfg_err(_PHASE, "chain_id", f"chain_id must be a non-empty string, got {chain_id!r}.")
    norm_cid = chain_id.strip()

    w_ic = nonneg_float(intra_contact_weight, "intra_contact_weight", _PHASE)
    w_ie = nonneg_float(intra_entropy_weight, "intra_entropy_weight", _PHASE)
    i_cut = pos_float(intra_cutoff_A, "intra_cutoff_A", _PHASE)
    if not any(edge < i_cut for edge in (0.0, *AF3_DISTOGRAM_EDGES_A)):
        raise cfg_err(_PHASE, "intra_cutoff_A", f"No AF3 distogram bins fall below intra_cutoff_A={i_cut}.")

    norm_hb, norm_regions, norm_hcut = normalize_helix_bias_params(
        helix_bias,
        helix_bias_regions,
        helix_cutoff_A,
        protein_chain_ids=[norm_cid],
        phase=_PHASE,
    )
    helix_weight_mag = abs(norm_hb) + sum(abs(float(r["bias"])) for r in (norm_regions or ()))
    if w_ic + w_ie + helix_weight_mag <= 0.0:
        raise cfg_err(_PHASE, "loss", "At least one De novo loss weight or helix bias must be non-zero.")

    if loss_dtype not in (None, "float32", "float64"):
        raise cfg_err(_PHASE, "loss_dtype", f"Unsupported loss_dtype {loss_dtype!r}.")

    spec: dict[str, Any] = {
        "state_id": None if state_id is None else str(state_id),
        "chain_id": norm_cid,
        "intra_contact_weight": w_ic,
        "intra_entropy_weight": w_ie,
        "intra_cutoff_A": i_cut,
        "intra_top_k": pos_int(intra_top_k, "intra_top_k", _PHASE),
        "intra_seqsep": nonneg_int(intra_seqsep, "intra_seqsep", _PHASE),
        "helix_bias": norm_hb,
        "helix_bias_regions": norm_regions,
        "helix_cutoff_A": norm_hcut,
        "loss_dtype": loss_dtype,
    }
    return spec, spec


class DenovoDesignLoss:
    """Coordinate-free distogram loss for single-chain De novo Design implementing LossProtocol."""

    def __init__(self, **kwargs: Any) -> None:
        _, spec = normalize_denovo_loss_params(**kwargs)
        self._spec = spec
        self._region_keys = build_helix_region_keys(spec["helix_bias_regions"])
        term_descs = _build_term_descriptions(
            spec["chain_id"],
            helix_bias=spec["helix_bias"],
            helix_bias_regions=spec["helix_bias_regions"],
            region_keys=self._region_keys,
        )
        self.metadata = loss_metadata(LOSS_ID, kwargs, term_descs)

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp  # noqa: PLC0415

        spec = self._spec
        view = resolve_state_view(loss_input.states, spec["state_id"], phase=_COMP_PHASE)
        dg = view.distogram
        n_tokens, _, n_bins = dg.logits.shape
        _, dtype = resolve_dtype(dg.logits, spec["loss_dtype"])

        cid = spec["chain_id"]
        chain = find_chain(view, kind="protein", chain_id=cid, phase=_COMP_PHASE, field="chain_id")
        if len(view.topology_map.chains) != 1:
            other = [c.chain_id for c in view.topology_map.chains if c.chain_id != cid]
            raise contract_err(
                _COMP_PHASE,
                "chain_id",
                f"De novo design expects a single protein chain {cid!r} in state {view.state_id!r}; extra chain(s): {other}.",
            )
        spans = {cid: chain.token_span}

        logits = jnp.asarray(dg.logits, dtype=dtype)
        bins = lower_bin_edges(dg.bin_edges, n_bins, dtype=dtype)
        diag_excl = jnp.arange(n_tokens)[:, None] != jnp.arange(n_tokens)[None, :]
        valid_pair = jnp.asarray(dg.pair_valid_mask, dtype=bool) & diag_excl

        contact_intra = binary_contact_nll(logits, (bins < spec["intra_cutoff_A"]).astype(dtype), dtype=dtype)
        ent_mat = normalized_entropy(logits, dtype=dtype)

        folding, intra_contact, intra_entropy, intra_contact_nll, per_chain_terms = compute_chain_folding_terms(
            contact_intra,
            ent_mat,
            valid_pair,
            spans,
            [cid],
            intra_top_k=spec["intra_top_k"],
            intra_seqsep=spec["intra_seqsep"],
            intra_contact_weight=spec["intra_contact_weight"],
            intra_entropy_weight=spec["intra_entropy_weight"],
            dtype=dtype,
        )

        helix_loss, helix_active, helix_terms = compute_helix_bias_terms(
            logits,
            valid_pair,
            bins,
            spans,
            [cid],
            helix_bias=spec["helix_bias"],
            helix_bias_regions=spec["helix_bias_regions"],
            helix_cutoff_A=spec["helix_cutoff_A"],
            region_keys=self._region_keys,
            dtype=dtype,
            phase=_COMP_PHASE,
        )

        base_total = folding
        total = base_total + helix_loss if helix_active else base_total
        terms: dict[str, Any] = {
            "base_loss": base_total,
            "folding": folding,
            "intra_contact": intra_contact,
            "intra_entropy": intra_entropy,
            "intra_contact_nll": intra_contact_nll,
            **per_chain_terms,
            **helix_terms,
        }
        return LossOutput(total_loss=total, terms=terms, metadata=self.metadata)


def validate_config(config: Mapping[str, Any], loss=None) -> None:
    """Check the active loss on the merged problem."""
    if config["loss"].get("id") != LOSS_ID:
        return
    norm_spec, state = loss_state(config, normalize_denovo_loss_params, _PHASE, loss)
    prot_lengths = protein_lengths(state)
    loss_cid = norm_spec["chain_id"]
    if loss_cid not in prot_lengths or len(state["chains"]) != 1:
        raise cfg_err(
            _PHASE, "loss.params.chain_id",
            f"De novo design requires one protein chain {loss_cid!r} in state {state['state_id']!r}.",
        )

    validate_helix_regions_against_chain_lengths(
        norm_spec["helix_bias_regions"],
        prot_lengths,
        phase=_PHASE,
        field_prefix="loss.params.helix_bias_regions",
    )

    clen = prot_lengths.get(loss_cid)
    if clen is not None:
        folding_on = norm_spec["intra_contact_weight"] > 0.0 or norm_spec["intra_entropy_weight"] > 0.0
        min_fold_len = max(norm_spec["intra_seqsep"], 1) + 1
        has_fold = folding_on and clen >= min_fold_len
        regions = norm_spec["helix_bias_regions"] or ()
        helix_on = norm_spec["helix_bias"] != 0.0 or any(r["bias"] != 0.0 for r in regions)
        has_helix = (norm_spec["helix_bias"] != 0.0 and clen >= 4) or any(
            r["bias"] != 0.0 and ("start_1based" in r or clen >= 4) for r in regions
        )
        if not (has_fold or has_helix):
            field = "loss.params.intra_seqsep" if (folding_on and not helix_on) else "loss.params"
            raise cfg_err(
                _PHASE,
                field,
                f"No usable residue pairs for enabled De novo loss terms on chain {loss_cid!r} "
                f"(length={clen}; folding needs length >= {min_fold_len} for intra_seqsep={norm_spec['intra_seqsep']}, "
                "helix bias needs span >= 4).",
            )
