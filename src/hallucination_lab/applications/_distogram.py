"""Shared distogram primitives and chain/token mapping helpers.

Pure standard library at import time: NumPy and JAX are imported lazily inside
compute functions.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from hallucination_lab.applications._common import (
    AF3_DISTOGRAM_EDGES_A,
    cfg_err,
    contract_err,
    finite_float,
    pos_float,
    pos_int,
)
from hallucination_lab.contracts import ChainSpec, StateLossView

LN_64: float = math.log(64.0)
_HELIX_REGION_ALLOWED_KEYS: frozenset[str] = frozenset({"chain_id", "start_1based", "end_1based", "bias"})


def resolve_state_view(states: Mapping[str, StateLossView], state_id: str | None, *, phase: str) -> StateLossView:
    if state_id is not None:
        if state_id not in states:
            raise contract_err(phase, "states", f"Missing required state {state_id!r}; available: {sorted(states.keys())}.")
        return states[state_id]
    if len(states) != 1:
        raise contract_err(phase, "state_id", f"state_id is required when multiple states exist ({sorted(states.keys())}).")
    return next(iter(states.values()))


def find_chain(
    view: StateLossView,
    *,
    kind: str,
    chain_id: str,
    phase: str,
    field: str,
) -> ChainSpec:
    matched = [c for c in view.topology_map.chains if c.kind == kind and c.chain_id == chain_id]
    if len(matched) != 1:
        raise contract_err(phase, field, f"State {view.state_id!r} missing {kind} chain {chain_id!r}.")
    return matched[0]


def residue_map_to_token_mask_np(
    view: StateLossView,
    residues_by_chain_1based: Mapping[str, Sequence[int]],
    *,
    n_tokens: int,
    phase: str,
    field: str,
) -> Any:
    """Convert {chain_id: [1-based residues]} into a boolean [n_tokens] NumPy mask."""
    import numpy as np  # noqa: PLC0415

    mask = np.zeros(n_tokens, dtype=bool)
    for cid, res_list in residues_by_chain_1based.items():
        chain = find_chain(view, kind="protein", chain_id=cid, phase=phase, field=field)
        t0, t1 = chain.token_span
        clen = t1 - t0
        for r1 in res_list:
            r0 = int(r1) - 1
            if r0 < 0 or r0 >= clen:
                raise contract_err(
                    phase,
                    field,
                    f"Residue {r1} on chain {cid!r} out of range [1, {clen}].",
                )
            mask[t0 + r0] = True
    return mask


def chains_to_token_mask_np(
    view: StateLossView,
    chain_ids: Sequence[str],
    *,
    kind: str,
    n_tokens: int,
    phase: str,
    field: str,
) -> Any:
    import numpy as np  # noqa: PLC0415

    mask = np.zeros(n_tokens, dtype=bool)
    for cid in chain_ids:
        chain = find_chain(view, kind=kind, chain_id=cid, phase=phase, field=field)
        t0, t1 = chain.token_span
        mask[t0:t1] = True
    return mask


def lower_bin_edges(bin_edges: Any, n_bins: int, *, dtype: Any) -> Any:
    import jax.numpy as jnp  # noqa: PLC0415

    edges = jnp.asarray(bin_edges, dtype=dtype)
    if edges.shape[-1] == n_bins:
        return edges
    if edges.shape[-1] == n_bins - 1:
        return jnp.concatenate([jnp.zeros((1,), dtype=dtype), edges])
    raise ValueError(f"Expected {n_bins} lower edges or {n_bins - 1} breaks, got {edges.shape}.")


def binary_contact_nll(logits: Any, bin_mask: Any, *, dtype: Any) -> Any:
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    probs = jax.nn.softmax(jnp.asarray(logits, dtype=dtype), axis=-1)
    contact_prob = jnp.sum(probs * jnp.asarray(bin_mask, dtype=dtype), axis=-1)
    return -jnp.log(contact_prob + jnp.asarray(1e-8, dtype=dtype))


def masked_mean(values: Any, mask: Any, *, dtype: Any) -> Any:
    import jax.numpy as jnp  # noqa: PLC0415

    vals = jnp.asarray(values, dtype=dtype)
    m = jnp.asarray(mask, dtype=bool)
    zero = jnp.asarray(0.0, dtype=dtype)
    denom = jnp.sum(m.astype(dtype)) + jnp.asarray(1e-8, dtype=dtype)
    return jnp.sum(jnp.where(m, vals, zero)) / denom


def smallest_mean(values: Any, mask: Any, k: int, *, axis: int = -1, dtype: Any) -> Any:
    """Mean of up to k smallest valid masked values with NaN-free finite-sentinel backward."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    vals = jnp.asarray(values, dtype=dtype)
    m = jnp.asarray(mask, dtype=bool)
    zero = jnp.asarray(0.0, dtype=dtype)
    # Finite sentinel strictly above all valid values avoids 0 * inf = NaN in reverse-mode AD.
    max_valid = jax.lax.stop_gradient(jnp.max(jnp.where(m, vals, zero)))
    sentinel = max_valid + jnp.asarray(1e6, dtype=dtype)
    masked = jnp.where(m, vals, sentinel)
    sorted_vals = jnp.sort(masked, axis=axis)
    size = sorted_vals.shape[axis]
    k_eff = min(max(int(k), 1), size)
    selected = jnp.take(sorted_vals, jnp.arange(k_eff), axis=axis)

    norm_axis = axis if axis >= 0 else vals.ndim + axis
    count = jnp.sum(m.astype(jnp.int32), axis=norm_axis, keepdims=True)
    idx_shape = [1] * vals.ndim
    idx_shape[norm_axis] = k_eff
    valid = jnp.arange(k_eff, dtype=jnp.int32).reshape(idx_shape) < count
    denom = jnp.sum(valid.astype(dtype), axis=norm_axis) + jnp.asarray(1e-8, dtype=dtype)
    return jnp.sum(jnp.where(valid, selected, zero), axis=norm_axis) / denom


def select_top_k_mask(scores: Any, valid_mask: Any, k: int) -> Any:
    """Select up to k valid 1-D indices with smallest scores as a stop-gradient boolean mask.

    Selection indices never receive gradients; callers apply the returned boolean mask
    to differentiable tensors so selected entries retain exact gradients.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    s_sg = jax.lax.stop_gradient(scores)
    m_sg = jax.lax.stop_gradient(jnp.asarray(valid_mask, dtype=bool))
    n = int(s_sg.shape[0])
    if n == 0:
        return jnp.zeros((0,), dtype=jnp.bool_)
    ranked = jnp.where(m_sg, s_sg, jnp.asarray(jnp.inf, dtype=s_sg.dtype))
    order = jnp.argsort(ranked, stable=True)
    k_eff = min(max(int(k), 1), n)
    top_idx = order[:k_eff]
    n_valid = jnp.sum(m_sg.astype(jnp.int32))
    slot_valid = jnp.arange(k_eff, dtype=jnp.int32) < n_valid
    sel_mask = jnp.zeros((n,), dtype=jnp.bool_).at[top_idx].set(slot_valid)
    return jax.lax.stop_gradient(sel_mask)


def normalized_entropy(logits: Any, *, dtype: Any) -> Any:
    """Normalized Shannon entropy H(p) / ln(B) in [0, 1], analytic and smooth."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    z = jnp.asarray(logits, dtype=dtype)
    n_bins = int(z.shape[-1])
    probs = jax.nn.softmax(z, axis=-1)
    log_probs = jax.nn.log_softmax(z, axis=-1)
    ent = -jnp.sum(probs * log_probs, axis=-1)
    return ent / jnp.asarray(math.log(float(n_bins)), dtype=dtype)


def resolve_dtype(sample_array: Any, loss_dtype: str | None) -> tuple[str, Any]:
    import jax.numpy as jnp  # noqa: PLC0415

    if loss_dtype is not None:
        name = loss_dtype
    else:
        name = "float64" if str(getattr(sample_array, "dtype", "")) == "float64" else "float32"
    return name, (jnp.float64 if name == "float64" else jnp.float32)


def compute_chain_folding_terms(
    contact_intra: Any,
    ent_mat: Any,
    valid_pair: Any,
    spans: Mapping[str, tuple[int, int]],
    protein_chain_ids: Sequence[str],
    *,
    intra_top_k: int,
    intra_seqsep: int,
    intra_contact_weight: float,
    intra_entropy_weight: float,
    dtype: Any,
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Compute per-chain and equal-weight-merged folding F = w_c * intra_contact + w_e * intra_entropy."""
    import jax.numpy as jnp  # noqa: PLC0415

    norm = jnp.asarray(LN_64, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    w_ic = jnp.asarray(intra_contact_weight, dtype=dtype)
    w_ie = jnp.asarray(intra_entropy_weight, dtype=dtype)

    chain_nlls: list[Any] = []
    chain_ents: list[Any] = []
    chain_has_list: list[Any] = []
    per_chain_terms: dict[str, Any] = {}

    for cid in protein_chain_ids:
        c0, c1 = spans[cid]
        c_len = c1 - c0
        pos = jnp.arange(c_len, dtype=jnp.int32)
        sep = jnp.abs(pos[:, None] - pos[None, :]) >= intra_seqsep
        m_cc = valid_pair[c0:c1, c0:c1] & sep
        c_cc = contact_intra[c0:c1, c0:c1]
        per_res = smallest_mean(c_cc, m_cc, intra_top_k, axis=-1, dtype=dtype)
        active_res = jnp.any(m_cc, axis=-1)
        chain_nll = masked_mean(per_res, active_res, dtype=dtype)
        chain_contact = chain_nll / norm
        chain_ent = masked_mean(ent_mat[c0:c1, c0:c1], m_cc, dtype=dtype)
        chain_folding = w_ic * chain_contact + w_ie * chain_ent

        chain_nlls.append(chain_nll)
        chain_ents.append(chain_ent)
        chain_has_list.append(jnp.any(active_res))
        per_chain_terms[f"folding:{cid}"] = chain_folding
        per_chain_terms[f"intra_contact:{cid}"] = chain_contact
        per_chain_terms[f"intra_entropy:{cid}"] = chain_ent

    n_chains = len(chain_nlls)
    chain_w_arr = jnp.full((n_chains,), 1.0 / float(n_chains), dtype=dtype)
    chain_has_arr = jnp.stack(chain_has_list)
    active_cw = jnp.where(chain_has_arr, chain_w_arr, zero)
    c_denom = jnp.sum(active_cw)
    safe_c_denom = jnp.where(c_denom > zero, c_denom, one)

    intra_contact_nll = jnp.where(
        c_denom > zero,
        jnp.sum(active_cw * jnp.stack(chain_nlls)) / safe_c_denom,
        zero,
    )
    intra_contact = intra_contact_nll / norm
    intra_entropy = jnp.where(
        c_denom > zero,
        jnp.sum(active_cw * jnp.stack(chain_ents)) / safe_c_denom,
        zero,
    )
    folding = w_ic * intra_contact + w_ie * intra_entropy
    return folding, intra_contact, intra_entropy, intra_contact_nll, per_chain_terms


def normalize_helix_bias_params(
    helix_bias: Any,
    helix_bias_regions: Any,
    helix_cutoff_A: Any,
    *,
    protein_chain_ids: Sequence[str],
    phase: str,
) -> tuple[float, list[dict[str, Any]] | None, float]:
    """Validate and normalize global and per-chain contiguous-interval helix bias parameters."""
    norm_bias = finite_float(helix_bias, "helix_bias", phase)
    norm_cutoff = pos_float(helix_cutoff_A, "helix_cutoff_A", phase)
    if not any(edge < norm_cutoff for edge in (0.0, *AF3_DISTOGRAM_EDGES_A)):
        raise cfg_err(phase, "helix_cutoff_A", f"No AF3 distogram bins fall below helix_cutoff_A={norm_cutoff}.")

    if helix_bias_regions is None:
        return norm_bias, None, norm_cutoff

    if not isinstance(helix_bias_regions, Sequence) or isinstance(helix_bias_regions, (str, bytes)):
        raise cfg_err(phase, "helix_bias_regions", "helix_bias_regions must be a list of region mappings.")

    chain_set = set(protein_chain_ids)
    norm_regions: list[dict[str, Any]] = []
    for idx, raw_reg in enumerate(helix_bias_regions):
        r_field = f"helix_bias_regions[{idx}]"
        if not isinstance(raw_reg, Mapping):
            raise cfg_err(phase, r_field, f"{r_field} must be a mapping.")
        unknown = sorted(str(k) for k in raw_reg.keys() if str(k) not in _HELIX_REGION_ALLOWED_KEYS)
        if unknown:
            raise cfg_err(
                phase,
                f"{r_field}.{unknown[0]}",
                f"Unknown helix bias region key(s): {unknown}; allowed: {sorted(_HELIX_REGION_ALLOWED_KEYS)}.",
            )
        if "bias" not in raw_reg or raw_reg["bias"] is None:
            raise cfg_err(phase, f"{r_field}.bias", f"{r_field}.bias is required.")
        reg_bias = finite_float(raw_reg["bias"], f"{r_field}.bias", phase)

        raw_cid = raw_reg.get("chain_id")
        if raw_cid is None:
            if len(protein_chain_ids) == 1:
                cid = protein_chain_ids[0]
            else:
                raise cfg_err(
                    phase,
                    f"{r_field}.chain_id",
                    f"{r_field}.chain_id is required when multiple protein chains exist ({list(protein_chain_ids)}).",
                )
        else:
            if not isinstance(raw_cid, str) or not raw_cid.strip():
                raise cfg_err(phase, f"{r_field}.chain_id", f"{r_field}.chain_id must be a non-empty string.")
            cid = raw_cid.strip()
            if cid not in chain_set:
                raise cfg_err(
                    phase,
                    f"{r_field}.chain_id",
                    f"Unknown protein chain_id {cid!r} in {r_field}.chain_id; known protein chains: {list(protein_chain_ids)}.",
                )

        has_start = "start_1based" in raw_reg and raw_reg["start_1based"] is not None
        has_end = "end_1based" in raw_reg and raw_reg["end_1based"] is not None
        if has_start != has_end:
            raise cfg_err(
                phase,
                r_field,
                f"{r_field} must specify both start_1based and end_1based, or omit both to cover full chain {cid!r}.",
            )

        entry: dict[str, Any] = {"chain_id": cid, "bias": reg_bias}
        if has_start and has_end:
            s1 = pos_int(raw_reg["start_1based"], f"{r_field}.start_1based", phase)
            e1 = pos_int(raw_reg["end_1based"], f"{r_field}.end_1based", phase)
            if e1 - s1 < 3:
                raise cfg_err(
                    phase,
                    f"{r_field}.end_1based",
                    f"{r_field} interval [{s1}, {e1}] must span at least 4 residues (end_1based >= start_1based + 3) "
                    "to contain an intra-segment (i, i+3) pair.",
                )
            entry["start_1based"] = s1
            entry["end_1based"] = e1
        norm_regions.append(entry)

    return norm_bias, norm_regions, norm_cutoff


def validate_helix_regions_against_chain_lengths(
    regions: Sequence[Mapping[str, Any]] | None,
    chain_lengths: Mapping[str, int],
    *,
    phase: str,
    field_prefix: str = "helix_bias_regions",
) -> None:
    if not regions:
        return
    for idx, reg in enumerate(regions):
        cid = str(reg["chain_id"])
        clen = chain_lengths.get(cid)
        if clen is None:
            continue
        if "end_1based" in reg and int(reg["end_1based"]) > clen:
            raise cfg_err(
                phase,
                f"{field_prefix}[{idx}].end_1based",
                f"Helix bias region [{reg['start_1based']}, {reg['end_1based']}] on chain {cid!r} "
                f"exceeds chain length {clen}.",
            )


def build_helix_region_keys(regions: Sequence[Mapping[str, Any]] | None) -> list[tuple[str, str]]:
    if not regions:
        return []
    raw_labels = [
        f"{r['chain_id']}:{r['start_1based']}-{r['end_1based']}" if "start_1based" in r else str(r["chain_id"])
        for r in regions
    ]
    use_indexed = len(set(raw_labels)) != len(raw_labels)
    out: list[tuple[str, str]] = []
    for idx, lbl in enumerate(raw_labels):
        tag = f"region{idx}_{lbl}" if use_indexed else lbl
        out.append((f"helix_contact_prob:{tag}", f"helix_bias_loss:{tag}"))
    return out


def segment_helix_contact_prob(
    logits: Any,
    valid_pair: Any,
    helix_bin_mask: Any,
    seg_start: int,
    seg_end: int,
    *,
    dtype: Any,
) -> tuple[Any, Any]:
    """Mean P(d < helix_cutoff_A) over valid (i, i+3) and (i+3, i) pairs strictly inside [seg_start, seg_end)."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    zero = jnp.asarray(0.0, dtype=dtype)
    if seg_end - seg_start < 4:
        return zero, jnp.asarray(False)
    i_idx = jnp.arange(seg_start, seg_end - 3, dtype=jnp.int32)
    j_idx = i_idx + 3
    rows = jnp.concatenate([i_idx, j_idx])
    cols = jnp.concatenate([j_idx, i_idx])
    pair_logits = logits[rows, cols, :]
    pair_mask = valid_pair[rows, cols]
    probs = jax.nn.softmax(pair_logits, axis=-1)
    p_contact = jnp.sum(probs * helix_bin_mask, axis=-1)
    return masked_mean(p_contact, pair_mask, dtype=dtype), jnp.any(pair_mask)


def compute_helix_bias_terms(
    logits: Any,
    valid_pair: Any,
    bins: Any,
    spans: Mapping[str, tuple[int, int]],
    protein_chain_ids: Sequence[str],
    *,
    helix_bias: float,
    helix_bias_regions: Sequence[Mapping[str, Any]] | None,
    helix_cutoff_A: float,
    region_keys: Sequence[tuple[str, str]],
    dtype: Any,
    phase: str,
) -> tuple[Any, bool, dict[str, Any]]:
    """Compute bounded linear helix bias -bias * mean(P(i,i+3 < cutoff)) within chains/segments."""
    import jax.numpy as jnp  # noqa: PLC0415

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    global_active = float(helix_bias) != 0.0
    has_regions = bool(helix_bias_regions)
    if not global_active and not has_regions:
        return zero, False, {"helix_bias_loss": zero}

    helix_bin_mask = (bins < helix_cutoff_A).astype(dtype)
    terms: dict[str, Any] = {}
    total_helix_loss = zero
    any_active = False

    if global_active:
        p_list: list[Any] = []
        has_list: list[Any] = []
        for cid in protein_chain_ids:
            c0, c1 = spans[cid]
            p_c, has_c = segment_helix_contact_prob(logits, valid_pair, helix_bin_mask, c0, c1, dtype=dtype)
            p_list.append(p_c)
            has_list.append(has_c)
        n_c = len(protein_chain_ids)
        w_arr = jnp.full((n_c,), 1.0 / float(n_c), dtype=dtype)
        has_arr = jnp.stack(has_list)
        active_w = jnp.where(has_arr, w_arr, zero)
        denom = jnp.sum(active_w)
        safe_denom = jnp.where(denom > zero, denom, one)
        global_prob = jnp.where(denom > zero, jnp.sum(active_w * jnp.stack(p_list)) / safe_denom, zero)
        terms["helix_contact_prob"] = global_prob
        total_helix_loss = total_helix_loss + (-jnp.asarray(helix_bias, dtype=dtype) * global_prob)
        any_active = True

    if has_regions:
        assert helix_bias_regions is not None
        for reg, (pk, lk) in zip(helix_bias_regions, region_keys, strict=True):
            cid = str(reg["chain_id"])
            c0, c1 = spans[cid]
            c_len = c1 - c0
            if "start_1based" in reg:
                s1 = int(reg["start_1based"])
                e1 = int(reg["end_1based"])
                if e1 > c_len:
                    raise contract_err(
                        phase,
                        "helix_bias_regions",
                        f"Helix bias region [{s1}, {e1}] on chain {cid!r} exceeds chain length {c_len}.",
                    )
                seg0, seg1 = c0 + s1 - 1, c0 + e1
            else:
                seg0, seg1 = c0, c1
            reg_prob, _ = segment_helix_contact_prob(logits, valid_pair, helix_bin_mask, seg0, seg1, dtype=dtype)
            b = float(reg["bias"])
            if b != 0.0:
                reg_loss = -jnp.asarray(b, dtype=dtype) * reg_prob
                total_helix_loss = total_helix_loss + reg_loss
                any_active = True
            else:
                reg_loss = zero
            terms[pk] = reg_prob
            terms[lk] = reg_loss

    terms["helix_bias_loss"] = total_helix_loss
    return total_helix_loss, any_active, terms
