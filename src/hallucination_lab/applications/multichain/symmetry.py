"""Optional cyclic (C2 / C3 / C4) distogram symmetry term for Multi-chain Design.

Pure standard library at import time: JAX is imported lazily inside
``compute_cyclic_distogram_symmetry_loss`` so non-compute config/CLI paths never
pull heavy numerical dependencies.
"""

from __future__ import annotations

from enum import Enum
import math
from typing import Any, Final, Mapping, Sequence

from hallucination_lab.applications._common import cfg_err, contract_err, nonneg_float

SUPPORTED_SYMMETRY_TYPES: Final[dict[str, int]] = {"C2": 2, "C3": 3, "C4": 4}
_SYMMETRY_REQUIRED_KEYS: Final[tuple[str, ...]] = ("type", "units", "weight")
_SYMMETRY_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(_SYMMETRY_REQUIRED_KEYS)

_PHASE = "multichain.symmetry.config"
_COMP_PHASE = "multichain.symmetry.compute"


def normalize_symmetry_spec(
    symmetry: Any,
    *,
    chain_ids: Sequence[str],
    interactions: Sequence[Sequence[str]],
    phase: str = _PHASE,
    field_prefix: str = "symmetry",
    interactions_field: str = "interactions",
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Validate and normalize optional ``loss.params.symmetry`` table.

    Returns ``(meta_spec, runtime_spec)`` where ``meta_spec`` contains the
    JSON-serializable user fields ``(type, units, weight)`` and ``runtime_spec``
    additionally includes ``order``. Returns ``(None, None)`` when ``symmetry``
    is ``None``.
    """
    if symmetry is None:
        return None, None

    if not isinstance(symmetry, Mapping):
        raise cfg_err(
            phase,
            field_prefix,
            f"{field_prefix} must be a mapping with keys {list(_SYMMETRY_REQUIRED_KEYS)}, got {type(symmetry).__name__}.",
        )

    unknown = sorted(str(k) for k in symmetry.keys() if str(k) not in _SYMMETRY_ALLOWED_KEYS)
    if unknown:
        raise cfg_err(
            phase,
            f"{field_prefix}.{unknown[0]}",
            f"Unknown {field_prefix} parameter(s): {unknown}; allowed keys: {list(_SYMMETRY_REQUIRED_KEYS)}.",
        )

    for req_key in _SYMMETRY_REQUIRED_KEYS:
        if req_key not in symmetry or symmetry[req_key] is None:
            raise cfg_err(
                phase,
                f"{field_prefix}.{req_key}",
                f"{field_prefix}.{req_key} is required when {field_prefix} is provided.",
            )

    raw_type = symmetry["type"]
    if not isinstance(raw_type, str) or isinstance(raw_type, Enum) or raw_type not in SUPPORTED_SYMMETRY_TYPES:
        raise cfg_err(
            phase,
            f"{field_prefix}.type",
            f"Unsupported {field_prefix}.type {raw_type!r}; expected one of {tuple(SUPPORTED_SYMMETRY_TYPES.keys())}.",
        )
    order = SUPPORTED_SYMMETRY_TYPES[raw_type]

    weight = nonneg_float(symmetry["weight"], f"{field_prefix}.weight", phase)

    raw_units = symmetry["units"]
    if not isinstance(raw_units, Sequence) or isinstance(raw_units, (str, bytes)):
        raise cfg_err(
            phase,
            f"{field_prefix}.units",
            f"{field_prefix}.units must be a list of {order} ordered asymmetric units (each a list of chain IDs).",
        )
    if len(raw_units) != order:
        raise cfg_err(
            phase,
            f"{field_prefix}.units",
            f"{raw_type} symmetry requires exactly {order} units in {field_prefix}.units, got {len(raw_units)}.",
        )

    chain_set = set(chain_ids)
    norm_units: list[list[str]] = []
    seen_chains: set[str] = set()
    unit_len: int | None = None

    for u_idx, raw_unit in enumerate(raw_units):
        u_field = f"{field_prefix}.units[{u_idx}]"
        if not isinstance(raw_unit, Sequence) or isinstance(raw_unit, (str, bytes)) or not raw_unit:
            raise cfg_err(
                phase,
                u_field,
                f"{u_field} must be a non-empty list of physical chain IDs.",
            )
        if unit_len is None:
            unit_len = len(raw_unit)
        elif len(raw_unit) != unit_len:
            raise cfg_err(
                phase,
                u_field,
                f"All units in {field_prefix}.units must have the same number of chains "
                f"(unit 0 has {unit_len}, unit {u_idx} has {len(raw_unit)}).",
            )
        cur_unit: list[str] = []
        for r_idx, raw_cid in enumerate(raw_unit):
            c_field = f"{u_field}[{r_idx}]"
            if not isinstance(raw_cid, str) or isinstance(raw_cid, Enum) or not raw_cid.strip():
                raise cfg_err(
                    phase,
                    c_field,
                    f"{c_field} must be a non-empty physical chain ID string, got {raw_cid!r}.",
                )
            cid = raw_cid.strip()
            if cid not in chain_set:
                raise cfg_err(
                    phase,
                    c_field,
                    f"Unknown physical chain_id {cid!r} in {c_field}; known chains: {list(chain_ids)}.",
                )
            if cid in seen_chains:
                raise cfg_err(
                    phase,
                    c_field,
                    f"Physical chain_id {cid!r} appears more than once in {field_prefix}.units; "
                    f"every physical protein chain must appear exactly once.",
                )
            seen_chains.add(cid)
            cur_unit.append(cid)
        norm_units.append(cur_unit)

    uncovered = [c for c in chain_ids if c not in seen_chains]
    if uncovered:
        raise cfg_err(
            phase,
            f"{field_prefix}.units",
            f"{field_prefix}.units must cover all physical chains exactly once; missing chain(s): {uncovered}.",
        )

    # Verify interaction graph is closed under the cyclic chain permutation sigma(u_g[r]) = u_{(g+1)%n}[r].
    sigma: dict[str, str] = {}
    assert unit_len is not None
    for u_idx in range(order):
        nxt_idx = (u_idx + 1) % order
        for r_idx in range(unit_len):
            sigma[norm_units[u_idx][r_idx]] = norm_units[nxt_idx][r_idx]

    edge_set = {(u, v) if u < v else (v, u) for u, v in interactions}
    for e_idx, (u, v) in enumerate(interactions):
        su, sv = sigma[u], sigma[v]
        mapped_key = (su, sv) if su < sv else (sv, su)
        if mapped_key not in edge_set:
            raise cfg_err(
                phase,
                f"{interactions_field}[{e_idx}]",
                f"Interaction graph is not closed under {raw_type} cyclic permutation of {field_prefix}.units: "
                f"edge ({u!r}, {v!r}) maps to missing edge ({su!r}, {sv!r}).",
            )

    meta_spec = {
        "type": raw_type,
        "units": norm_units,
        "weight": weight,
    }
    runtime_spec = {
        "type": raw_type,
        "order": order,
        "units": norm_units,
        "weight": weight,
    }
    return meta_spec, runtime_spec


def build_symmetry_block_classes(units: Sequence[Sequence[str]]) -> list[dict[str, Any]]:
    """Partition all undirected physical chain pairs into C_n equivalence block classes.

    Every undirected physical residue pair (excluding diagonal i == j on the same chain)
    belongs to at most one orbit, with orbit size k equal to the number of distinct
    undirected physical residue pairs in that orbit (k == 1 orbits are excluded).
    """
    order = len(units)
    if order not in (2, 3, 4):
        raise ValueError(f"Unsupported cyclic order {order}; expected 2, 3, or 4.")
    n_roles = len(units[0])
    classes: list[dict[str, Any]] = []

    # 1. Intra-chain block classes: one per role r.
    for r in range(n_roles):
        classes.append({
            "kind": "intra",
            "role": r,
            "chains": [units[g][r] for g in range(order)],
        })

    # 2. Same-unit inter-chain block classes (when m >= 2): r1 < r2.
    for r1 in range(n_roles):
        for r2 in range(r1 + 1, n_roles):
            classes.append({
                "kind": "inter_full",
                "roles": (r1, r2),
                "pairs": [(units[g][r1], units[g][r2]) for g in range(order)],
            })

    # 3. Cross-unit different-role inter-chain block classes: r1 < r2, delta in 1..order-1.
    for r1 in range(n_roles):
        for r2 in range(r1 + 1, n_roles):
            for delta in range(1, order):
                classes.append({
                    "kind": "inter_full",
                    "roles": (r1, r2),
                    "pairs": [(units[g][r1], units[(g + delta) % order][r2]) for g in range(order)],
                })

    # 4. Cross-unit same-role inter-chain block classes: delta in 1..floor(order/2).
    for r in range(n_roles):
        for delta in range(1, (order // 2) + 1):
            if 2 * delta < order:
                classes.append({
                    "kind": "inter_full",
                    "roles": (r, r),
                    "pairs": [(units[g][r], units[(g + delta) % order][r]) for g in range(order)],
                })
            else:
                # Half-turn (2 * delta == order): C2 delta=1 (1 pair) or C4 delta=2 (2 pairs).
                half = order // 2
                classes.append({
                    "kind": "inter_half_turn",
                    "role": r,
                    "pairs": [(units[g][r], units[g + half][r]) for g in range(half)],
                })

    return classes


def compute_cyclic_distogram_symmetry_loss(
    logits: Any,
    pair_valid_mask: Any,
    spans: Mapping[str, tuple[int, int]],
    sym_spec: Mapping[str, Any],
    *,
    dtype: Any,
) -> tuple[Any, Any, Any]:
    """Compute cyclic C_n distogram JSD symmetry loss in JAX.

    Parameters
    ----------
    logits:
        Raw distogram logits ``[N, N, B]`` (NOT projected across C_n).
    pair_valid_mask:
        Boolean pair validity mask ``[N, N]``.
    spans:
        Mapping ``chain_id -> (start_tok, end_tok)`` for all physical chains.
    sym_spec:
        Normalized runtime symmetry spec with keys ``order`` and ``units``.
    dtype:
        JAX floating dtype (``jnp.float32`` or ``jnp.float64``).

    Returns
    -------
    ``(sym_loss, valid_comparisons, valid_block_classes)`` as 0-D JAX scalars of ``dtype``.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    units: Sequence[Sequence[str]] = sym_spec["units"]
    order = int(sym_spec["order"])
    n_roles = len(units[0])

    # Verify per-role physical chain token lengths match across all units.
    role_lengths: list[int] = []
    for r in range(n_roles):
        c0_id = units[0][r]
        s0, e0 = spans[c0_id]
        ref_len = e0 - s0
        for g in range(1, order):
            cg_id = units[g][r]
            sg, eg = spans[cg_id]
            cur_len = eg - sg
            if cur_len != ref_len:
                raise contract_err(
                    _COMP_PHASE,
                    "symmetry.units",
                    f"Chains {c0_id!r} (unit 0, role {r}) and {cg_id!r} (unit {g}, role {r}) "
                    f"have mismatched token lengths ({ref_len} vs {cur_len}).",
                )
        role_lengths.append(ref_len)

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    ln2 = jnp.asarray(math.log(2.0), dtype=dtype)

    z = jnp.asarray(logits, dtype=dtype)
    n_tokens = int(z.shape[0])
    diag_excl = jnp.arange(n_tokens)[:, None] != jnp.arange(n_tokens)[None, :]
    valid_raw = jnp.asarray(pair_valid_mask, dtype=bool) & diag_excl
    valid_undir = valid_raw & valid_raw.T

    # Single undirected physical residue-pair distribution:
    # P_{ij} = 0.5 * (softmax(Z_ij) + softmax(Z_ji)), computed stably in log-space.
    safe_z = jnp.where(valid_undir[..., None], z, zero)
    log_p_raw = jax.nn.log_softmax(safe_z, axis=-1)
    log_p_undir = jnp.logaddexp(log_p_raw, jnp.swapaxes(log_p_raw, 0, 1)) - ln2

    def _orbit_jsd_and_valid(log_p_stack: Any, mask_stack: Any, k: int) -> tuple[Any, Any]:
        orbit_valid = jnp.all(mask_stack, axis=-1)
        safe_log_p = jnp.where(orbit_valid[..., None, None], log_p_stack, zero)
        ln_k = jnp.asarray(math.log(float(k)), dtype=dtype)
        # Pbar is intentionally NOT detached so all participating branches receive full gradients.
        log_pbar = jax.scipy.special.logsumexp(safe_log_p, axis=-2, keepdims=True) - ln_k
        p_a = jnp.exp(safe_log_p)
        kl_a = jnp.sum(p_a * (safe_log_p - log_pbar), axis=-1)
        jsd = jnp.mean(kl_a, axis=-1) / ln_k
        return jnp.where(orbit_valid, jsd, zero), orbit_valid

    block_classes = build_symmetry_block_classes(units)
    class_means: list[Any] = []
    class_has_list: list[Any] = []
    total_valid_orbits = zero

    for cls in block_classes:
        kind = cls["kind"]
        cls_sum = zero
        cls_cnt = zero

        if kind == "intra":
            c_len = role_lengths[cls["role"]]
            if c_len >= 2:
                triu_i, triu_j = jnp.triu_indices(c_len, k=1)
                c_spans = [spans[cid] for cid in cls["chains"]]
                log_p_stack = jnp.stack(
                    [log_p_undir[s0 + triu_i, s0 + triu_j] for s0, _ in c_spans],
                    axis=-2,
                )
                mask_stack = jnp.stack(
                    [valid_undir[s0 + triu_i, s0 + triu_j] for s0, _ in c_spans],
                    axis=-1,
                )
                jsd, valid = _orbit_jsd_and_valid(log_p_stack, mask_stack, order)
                cls_sum = jnp.sum(jsd)
                cls_cnt = jnp.sum(valid.astype(dtype))

        elif kind == "inter_full":
            p_spans = [(spans[u], spans[v]) for u, v in cls["pairs"]]
            log_p_stack = jnp.stack(
                [log_p_undir[u0:u1, v0:v1] for (u0, u1), (v0, v1) in p_spans],
                axis=-2,
            )
            mask_stack = jnp.stack(
                [valid_undir[u0:u1, v0:v1] for (u0, u1), (v0, v1) in p_spans],
                axis=-1,
            )
            jsd, valid = _orbit_jsd_and_valid(log_p_stack, mask_stack, order)
            cls_sum = jnp.sum(jsd)
            cls_cnt = jnp.sum(valid.astype(dtype))

        elif kind == "inter_half_turn":
            c_len = role_lengths[cls["role"]]
            p_spans = [(spans[u], spans[v]) for u, v in cls["pairs"]]
            half = len(p_spans)

            # Off-diagonal pairs (i < j): k = 2 * half = order (e.g. C2 compares {A_i,B_j} vs {B_i,A_j}).
            if c_len >= 2:
                triu_i, triu_j = jnp.triu_indices(c_len, k=1)
                log_p_members = [
                    log_p_undir[u0 + triu_i, v0 + triu_j] for (u0, _), (v0, _) in p_spans
                ] + [
                    log_p_undir[u0 + triu_j, v0 + triu_i] for (u0, _), (v0, _) in p_spans
                ]
                mask_members = [
                    valid_undir[u0 + triu_i, v0 + triu_j] for (u0, _), (v0, _) in p_spans
                ] + [
                    valid_undir[u0 + triu_j, v0 + triu_i] for (u0, _), (v0, _) in p_spans
                ]
                jsd_off, valid_off = _orbit_jsd_and_valid(
                    jnp.stack(log_p_members, axis=-2),
                    jnp.stack(mask_members, axis=-1),
                    order,
                )
                cls_sum = cls_sum + jnp.sum(jsd_off)
                cls_cnt = cls_cnt + jnp.sum(valid_off.astype(dtype))

            # Diagonal pairs (i == j): k = half. Skip when k == 1 (C2); include with k = 2 for C4.
            if half >= 2 and c_len >= 1:
                diag_idx = jnp.arange(c_len, dtype=jnp.int32)
                log_p_diag = jnp.stack(
                    [log_p_undir[u0 + diag_idx, v0 + diag_idx] for (u0, _), (v0, _) in p_spans],
                    axis=-2,
                )
                mask_diag = jnp.stack(
                    [valid_undir[u0 + diag_idx, v0 + diag_idx] for (u0, _), (v0, _) in p_spans],
                    axis=-1,
                )
                jsd_diag, valid_diag = _orbit_jsd_and_valid(log_p_diag, mask_diag, half)
                cls_sum = cls_sum + jnp.sum(jsd_diag)
                cls_cnt = cls_cnt + jnp.sum(valid_diag.astype(dtype))

        cls_has = cls_cnt > zero
        safe_cnt = jnp.where(cls_has, cls_cnt, one)
        cls_mean = jnp.where(cls_has, cls_sum / safe_cnt, zero)
        class_means.append(cls_mean)
        class_has_list.append(cls_has)
        total_valid_orbits = total_valid_orbits + cls_cnt

    if not class_means:
        return zero, zero, zero

    means_arr = jnp.stack(class_means)
    has_arr = jnp.stack(class_has_list)
    n_valid_classes = jnp.sum(has_arr.astype(dtype))
    safe_n_classes = jnp.where(n_valid_classes > zero, n_valid_classes, one)
    sym_loss = jnp.where(
        n_valid_classes > zero,
        jnp.sum(jnp.where(has_arr, means_arr, zero)) / safe_n_classes,
        zero,
    )
    return sym_loss, total_valid_orbits, n_valid_classes
