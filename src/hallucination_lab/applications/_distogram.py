"""Shared distogram primitives and chain/token mapping helpers.

Pure standard library at import time: NumPy and JAX are imported lazily inside
compute functions.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from hallucination_lab.applications._common import contract_err
from hallucination_lab.contracts import ChainSpec, StateLossView

LN_64: float = math.log(64.0)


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
