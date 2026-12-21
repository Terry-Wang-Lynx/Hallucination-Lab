"""Coordinate-free distogram objective for Multi-chain Design.

Optimizes an entire multi-chain protein complex in a single AF3 forward pass
with an explicit undirected chain interaction graph. Only specified chain pairs
receive inter-chain contact and interface entropy terms; unspecified chain pairs
remain free (no negative design). Optional cyclic (C2 / C3 / C4) distogram
symmetry consistency can be enabled via ``loss.params.symmetry`` without adding
contact attraction to unspecified pairs. Default weights and cutoffs are
configurable starting defaults and do not guarantee experimental assembly.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Mapping, Sequence

from .._checks import loss_state, protein_lengths, check_copies, check_ids
from .._common import (
    loss_metadata,
    cfg_err,
    contract_err,
    nonneg_float,
    nonneg_int,
    pos_float,
    positive_weights,
    pos_int,
)
from .._distogram import (
    LN_64,
    binary_contact_nll,
    find_chain,
    lower_bin_edges,
    masked_mean,
    normalized_entropy,
    resolve_dtype,
    resolve_state_view,
    smallest_mean,
)
from .defaults import LOSS_ID
from ..multichain.symmetry import (
    compute_cyclic_distogram_symmetry_loss,
    normalize_symmetry_spec,
)
from hallucination_lab.contracts import (
    LossInput,
    LossOutput,
)

_PHASE = "multichain.loss.config"
_COMP_PHASE = "multichain.loss.compute"


def validate_interaction_graph(
    chain_ids: Any,
    interactions: Any,
    *,
    phase: str = _PHASE,
    chain_field: str = "chain_ids",
    interactions_field: str = "interactions",
) -> tuple[list[str], list[list[str]]]:
    """Validate physical chain IDs and an explicit, covering, connected undirected interaction graph."""
    if not isinstance(chain_ids, Sequence) or isinstance(chain_ids, (str, bytes)) or not chain_ids:
        raise cfg_err(phase, chain_field, f"{chain_field} must be a non-empty list of unique physical chain IDs.")

    norm_chains: list[str] = []
    seen_chains: set[str] = set()
    for idx, raw_cid in enumerate(chain_ids):
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            raise cfg_err(phase, f"{chain_field}[{idx}]", f"{chain_field}[{idx}] must be a non-empty string, got {raw_cid!r}.")
        cid = raw_cid.strip()
        if cid in seen_chains:
            raise cfg_err(phase, f"{chain_field}[{idx}]", f"Duplicate physical chain_id {cid!r} in {chain_field}.")
        seen_chains.add(cid)
        norm_chains.append(cid)

    if len(norm_chains) < 2:
        raise cfg_err(phase, chain_field, f"Multi-chain design requires at least 2 physical chains, got {norm_chains!r}.")

    if interactions is None:
        raise cfg_err(
            phase,
            interactions_field,
            f"{interactions_field} must be explicitly provided as a non-empty list of [chain_u, chain_v] pairs.",
        )
    if not isinstance(interactions, Sequence) or isinstance(interactions, (str, bytes)) or not interactions:
        raise cfg_err(
            phase,
            interactions_field,
            f"{interactions_field} must be a non-empty list of [chain_u, chain_v] physical chain pairs.",
        )

    norm_edges: list[list[str]] = []
    seen_undirected: set[tuple[str, str]] = set()
    adj: dict[str, set[str]] = {c: set() for c in norm_chains}

    for idx, raw_edge in enumerate(interactions):
        edge_field = f"{interactions_field}[{idx}]"
        if not isinstance(raw_edge, Sequence) or isinstance(raw_edge, (str, bytes)) or len(raw_edge) != 2:
            raise cfg_err(phase, edge_field, f"{edge_field} must be a 2-element [chain_u, chain_v] pair, got {raw_edge!r}.")
        u_raw, v_raw = raw_edge[0], raw_edge[1]
        if not isinstance(u_raw, str) or not u_raw.strip() or not isinstance(v_raw, str) or not v_raw.strip():
            raise cfg_err(phase, edge_field, f"{edge_field} endpoints must be non-empty chain ID strings, got {raw_edge!r}.")
        u, v = u_raw.strip(), v_raw.strip()
        if u not in seen_chains:
            raise cfg_err(phase, edge_field, f"Unknown chain_id {u!r} in {edge_field}; known physical chains: {norm_chains}.")
        if v not in seen_chains:
            raise cfg_err(phase, edge_field, f"Unknown chain_id {v!r} in {edge_field}; known physical chains: {norm_chains}.")
        if u == v:
            raise cfg_err(phase, edge_field, f"Self-interaction ({u!r}, {v!r}) is not allowed in {edge_field}.")
        undirected_key = (u, v) if u < v else (v, u)
        if undirected_key in seen_undirected:
            raise cfg_err(phase, edge_field, f"Duplicate undirected interaction ({u!r}, {v!r}) in {edge_field}.")
        seen_undirected.add(undirected_key)
        adj[u].add(v)
        adj[v].add(u)
        norm_edges.append([u, v])

    uncovered = [c for c in norm_chains if not adj[c]]
    if uncovered:
        raise cfg_err(
            phase,
            interactions_field,
            f"Interaction graph must cover all physical chains; uncovered chain(s): {uncovered}.",
        )

    # Check connectivity across all physical chains via BFS.
    visited: set[str] = set()
    components: list[list[str]] = []
    for start in norm_chains:
        if start in visited:
            continue
        comp: list[str] = []
        queue: deque[str] = deque([start])
        visited.add(start)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nb in norm_chains:
                if nb in adj[cur] and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        components.append(comp)

    if len(components) > 1:
        raise cfg_err(
            phase,
            interactions_field,
            f"Interaction graph must be connected across all physical chains; disconnected components: {components}.",
        )

    return norm_chains, norm_edges


def _build_term_keys_and_descriptions(
    chain_ids: Sequence[str],
    interactions: Sequence[Sequence[str]],
    *,
    symmetry_active: bool = False,
) -> tuple[dict[str, str], list[tuple[str, str]], dict[str, str]]:
    """Construct collision-free per-chain and per-interface term keys and descriptions."""
    descriptions: dict[str, str] = {
        "inter_contact": "Merged per-interface bidirectional contact NLL divided by ln(64) across specified chain pairs.",
        "intra_contact": "Mean per-chain long-range intra-chain contact NLL divided by ln(64) across physical chains.",
        "interface_entropy": "Merged per-interface normalized distogram Shannon entropy across specified chain pairs.",
        "inter_contact_nll": "Unnormalized merged bidirectional inter-chain contact NLL across specified chain pairs.",
        "intra_contact_nll": "Unnormalized merged per-chain long-range intra-chain contact NLL across physical chains.",
    }

    chain_keys: dict[str, str] = {}
    for cid in chain_ids:
        key = f"intra_contact:{cid}"
        chain_keys[cid] = key
        descriptions[key] = f"Intra-chain long-range contact NLL / ln(64) for physical chain {cid!r}."

    raw_labels = [f"{u}-{v}" for u, v in interactions]
    use_indexed = len(set(raw_labels)) != len(raw_labels)

    edge_keys: list[tuple[str, str]] = []
    for idx, (u, v) in enumerate(interactions):
        label = f"edge{idx}_{u}_{v}" if use_indexed else f"{u}-{v}"
        ik = f"inter_contact:{label}"
        ek = f"interface_entropy:{label}"
        edge_keys.append((ik, ek))
        descriptions[ik] = f"Bidirectional inter-chain contact NLL / ln(64) for specified pair ({u!r}, {v!r})."
        descriptions[ek] = f"Normalized distogram Shannon entropy across valid entries of specified pair ({u!r}, {v!r})."

    if symmetry_active:
        descriptions["base_loss"] = (
            "Weighted base Multi-chain objective (inter_contact + intra_contact + interface_entropy) excluding symmetry."
        )
        descriptions["symmetry"] = (
            "Cyclic distogram symmetry JSD averaged over valid residue-pair orbits per chain-pair block class "
            "and equal-weighted across valid block classes."
        )
        descriptions["symmetry_weighted"] = (
            "Configured symmetry weight multiplied by the cyclic distogram symmetry JSD term."
        )
        descriptions["symmetry_valid_comparisons"] = (
            "Total count of valid undirected physical residue-pair symmetry orbits (orbit size >= 2)."
        )
        descriptions["symmetry_valid_block_classes"] = (
            "Count of undirected chain-pair block equivalence classes with at least one valid symmetry orbit."
        )

    return chain_keys, edge_keys, descriptions


def normalize_multichain_loss_params(
    *,
    state_id: str | None = None,
    chain_ids: Sequence[str] | None = None,
    interactions: Sequence[Sequence[str]] | None = None,
    interaction_weights: Sequence[float] | None = None,
    inter_contact_weight: float = 0.50,
    intra_contact_weight: float = 0.30,
    interface_entropy_weight: float = 0.20,
    inter_cutoff_A: float = 14.0,
    inter_top_k: int = 2,
    inter_patch_size: int = 12,
    intra_cutoff_A: float = 14.0,
    intra_top_k: int = 2,
    intra_seqsep: int = 9,
    symmetry: Mapping[str, Any] | None = None,
    loss_dtype: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    norm_chains, norm_edges = validate_interaction_graph(
        chain_ids,
        interactions,
        phase=_PHASE,
        chain_field="chain_ids",
        interactions_field="interactions",
    )

    norm_iw = positive_weights(interaction_weights, len(norm_edges), "interaction_weights", _PHASE)
    sym_meta, sym_runtime = normalize_symmetry_spec(
        symmetry,
        chain_ids=norm_chains,
        interactions=norm_edges,
        phase=_PHASE,
        field_prefix="symmetry",
        interactions_field="interactions",
    )

    w_inter = nonneg_float(inter_contact_weight, "inter_contact_weight", _PHASE)
    w_intra = nonneg_float(intra_contact_weight, "intra_contact_weight", _PHASE)
    w_ent = nonneg_float(interface_entropy_weight, "interface_entropy_weight", _PHASE)
    w_sym = 0.0 if sym_runtime is None else float(sym_runtime["weight"])
    if w_inter + w_intra + w_ent + w_sym <= 0.0:
        raise cfg_err(_PHASE, "loss", "At least one Multi-chain loss weight must be > 0.")
    if loss_dtype not in (None, "float32", "float64"):
        raise cfg_err(_PHASE, "loss_dtype", f"Unsupported loss_dtype {loss_dtype!r}.")

    common_spec = {
        "state_id": None if state_id is None else str(state_id),
        "chain_ids": norm_chains,
        "interactions": norm_edges,
        "interaction_weights": norm_iw,
        "inter_contact_weight": w_inter,
        "intra_contact_weight": w_intra,
        "interface_entropy_weight": w_ent,
        "inter_cutoff_A": pos_float(inter_cutoff_A, "inter_cutoff_A", _PHASE),
        "inter_top_k": pos_int(inter_top_k, "inter_top_k", _PHASE),
        "inter_patch_size": pos_int(inter_patch_size, "inter_patch_size", _PHASE),
        "intra_cutoff_A": pos_float(intra_cutoff_A, "intra_cutoff_A", _PHASE),
        "intra_top_k": pos_int(intra_top_k, "intra_top_k", _PHASE),
        "intra_seqsep": nonneg_int(intra_seqsep, "intra_seqsep", _PHASE),
        "loss_dtype": loss_dtype,
    }
    meta_spec = {**common_spec, "symmetry": sym_meta}
    runtime_spec = {**common_spec, "symmetry": sym_runtime}
    return meta_spec, runtime_spec


class MultichainDesignLoss:
    """Coordinate-free distogram loss for Multi-chain Design implementing LossProtocol."""

    def __init__(self, **kwargs: Any) -> None:
        _, spec = normalize_multichain_loss_params(**kwargs)
        self._spec = spec
        sym_spec = spec.get("symmetry")
        self._symmetry_active = sym_spec is not None and float(sym_spec["weight"]) > 0.0
        chain_keys, edge_keys, term_descs = _build_term_keys_and_descriptions(
            spec["chain_ids"],
            spec["interactions"],
            symmetry_active=self._symmetry_active,
        )
        self._chain_keys = chain_keys
        self._edge_keys = edge_keys
        self.metadata = loss_metadata(LOSS_ID, kwargs, term_descs)

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp  # noqa: PLC0415

        spec = self._spec
        view = resolve_state_view(loss_input.states, spec["state_id"], phase=_COMP_PHASE)
        dg = view.distogram
        n_tokens, _, n_bins = dg.logits.shape
        _, dtype = resolve_dtype(dg.logits, spec["loss_dtype"])

        spans: dict[str, tuple[int, int]] = {}
        for cid in spec["chain_ids"]:
            chain = find_chain(view, kind="protein", chain_id=cid, phase=_COMP_PHASE, field="chain_ids")
            spans[cid] = chain.token_span

        state_cids = [c.chain_id for c in view.topology_map.chains]
        uncovered_state = [cid for cid in state_cids if cid not in spans]
        if uncovered_state:
            raise contract_err(
                _COMP_PHASE,
                "chain_ids",
                f"Loss chain_ids {spec['chain_ids']} must cover all chains in state {view.state_id!r}; uncovered: {uncovered_state}.",
            )

        logits = jnp.asarray(dg.logits, dtype=dtype)
        bins = lower_bin_edges(dg.bin_edges, n_bins, dtype=dtype)
        diag_excl = jnp.arange(n_tokens)[:, None] != jnp.arange(n_tokens)[None, :]
        valid_pair = jnp.asarray(dg.pair_valid_mask, dtype=bool) & diag_excl

        contact_inter = binary_contact_nll(logits, (bins < spec["inter_cutoff_A"]).astype(dtype), dtype=dtype)
        if spec["intra_cutoff_A"] == spec["inter_cutoff_A"]:
            contact_intra = contact_inter
        else:
            contact_intra = binary_contact_nll(logits, (bins < spec["intra_cutoff_A"]).astype(dtype), dtype=dtype)
        ent_mat = normalized_entropy(logits, dtype=dtype)

        norm = jnp.asarray(LN_64, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)

        terms: dict[str, Any] = {}

        # 1. Inter-chain bidirectional contact NLL and interface entropy per specified undirected edge
        edge_nlls: list[Any] = []
        edge_ents: list[Any] = []
        edge_has_list: list[Any] = []

        for (u, v), (ik, ek) in zip(spec["interactions"], self._edge_keys, strict=True):
            u0, u1 = spans[u]
            v0, v1 = spans[v]

            # u -> v
            c_uv = contact_inter[u0:u1, v0:v1]
            m_uv = valid_pair[u0:u1, v0:v1]
            per_u = smallest_mean(c_uv, m_uv, spec["inter_top_k"], axis=-1, dtype=dtype)
            u_has = jnp.any(m_uv, axis=-1)
            nll_uv = smallest_mean(per_u, u_has, spec["inter_patch_size"], axis=0, dtype=dtype)
            has_uv = jnp.any(u_has)

            # v -> u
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

            # Undirected interface entropy across all valid entries of {u, v} (both (u,v) and (v,u))
            ent_uv = ent_mat[u0:u1, v0:v1]
            ent_vu = ent_mat[v0:v1, u0:u1]
            edge_ent = masked_mean(
                jnp.concatenate([ent_uv.reshape(-1), ent_vu.reshape(-1)]),
                jnp.concatenate([m_uv.reshape(-1), m_vu.reshape(-1)]),
                dtype=dtype,
            )

            edge_nlls.append(edge_nll)
            edge_ents.append(edge_ent)
            edge_has_list.append(has_uv | has_vu)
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

        # 2. Intra-chain folding compactness per physical chain (original chain-local sequence positions)
        chain_nlls: list[Any] = []
        chain_has_list: list[Any] = []

        for cid in spec["chain_ids"]:
            c0, c1 = spans[cid]
            c_len = c1 - c0
            pos = jnp.arange(c_len, dtype=jnp.int32)
            sep = jnp.abs(pos[:, None] - pos[None, :]) >= spec["intra_seqsep"]
            m_cc = valid_pair[c0:c1, c0:c1] & sep
            c_cc = contact_intra[c0:c1, c0:c1]
            per_res = smallest_mean(c_cc, m_cc, spec["intra_top_k"], axis=-1, dtype=dtype)
            active_res = jnp.any(m_cc, axis=-1)
            chain_nll = masked_mean(per_res, active_res, dtype=dtype)
            chain_contact = chain_nll / norm

            chain_nlls.append(chain_nll)
            chain_has_list.append(jnp.any(active_res))
            terms[self._chain_keys[cid]] = chain_contact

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

        terms["inter_contact"] = inter_contact
        terms["intra_contact"] = intra_contact
        terms["interface_entropy"] = interface_entropy
        terms["inter_contact_nll"] = inter_contact_nll
        terms["intra_contact_nll"] = intra_contact_nll

        base_total = (
            jnp.asarray(spec["inter_contact_weight"], dtype=dtype) * inter_contact
            + jnp.asarray(spec["intra_contact_weight"], dtype=dtype) * intra_contact
            + jnp.asarray(spec["interface_entropy_weight"], dtype=dtype) * interface_entropy
        )
        if self._symmetry_active:
            sym_spec = spec["symmetry"]
            sym_val, sym_valid_orbits, sym_valid_classes = compute_cyclic_distogram_symmetry_loss(
                logits,
                valid_pair,
                spans,
                sym_spec,
                dtype=dtype,
            )
            sym_weighted = jnp.asarray(sym_spec["weight"], dtype=dtype) * sym_val
            terms["base_loss"] = base_total
            terms["symmetry"] = sym_val
            terms["symmetry_weighted"] = sym_weighted
            terms["symmetry_valid_comparisons"] = sym_valid_orbits
            terms["symmetry_valid_block_classes"] = sym_valid_classes
            total = base_total + sym_weighted
        else:
            total = base_total
        return LossOutput(
            total_loss=total,
            terms=terms,
            metadata=self.metadata,
        )


def validate_config(config: Mapping[str, Any], loss=None) -> None:
    """Check the active loss on the merged problem."""
    if config["loss"].get("id") != LOSS_ID:
        check_copies(config, _PHASE)
        return
    norm_spec, state = loss_state(config, normalize_multichain_loss_params, _PHASE, loss)
    prot_lengths = protein_lengths(state)
    check_ids(prot_lengths, norm_spec["chain_ids"], "chain_ids", _PHASE)
    if len(prot_lengths) != len(state["chains"]):
        raise cfg_err(_PHASE, "loss.params.chain_ids", "Multi-chain loss requires all chains to be proteins.")
    check_copies(config, _PHASE, state, norm_spec.get("symmetry"))
