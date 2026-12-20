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

from hallucination_lab.applications._common import (
    AF3_AA_SET,
    cfg_err,
    contract_err,
    nonneg_float,
    nonneg_int,
    pos_float,
    pos_int,
)
from hallucination_lab.applications._distogram import (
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
from hallucination_lab.applications.multichain.defaults import (
    MULTICHAIN_LOSS_COMPARABILITY_SCOPE,
    MULTICHAIN_LOSS_ID,
    MULTICHAIN_LOSS_VERSION,
)
from hallucination_lab.applications.multichain.symmetry import (
    compute_cyclic_distogram_symmetry_loss,
    normalize_symmetry_spec,
)
from hallucination_lab.contracts import (
    DiffDeclaration,
    ErrorCode,
    HallucinationLabError,
    LossInput,
    LossMetadata,
    LossOutput,
    SCHEMA_VERSION,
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

    norm_iw: list[float] | None = None
    if interaction_weights is not None:
        if not isinstance(interaction_weights, Sequence) or isinstance(interaction_weights, (str, bytes)):
            raise cfg_err(_PHASE, "interaction_weights", "interaction_weights must be a list of positive finite numbers.")
        if len(interaction_weights) != len(norm_edges):
            raise cfg_err(
                _PHASE,
                "interaction_weights",
                f"interaction_weights length ({len(interaction_weights)}) must match interactions length ({len(norm_edges)}).",
            )
        norm_iw = [pos_float(w, f"interaction_weights[{i}]", _PHASE) for i, w in enumerate(interaction_weights)]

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
        self._metadata = LossMetadata(
            loss_id=MULTICHAIN_LOSS_ID,
            loss_version=MULTICHAIN_LOSS_VERSION,
            params=dict(kwargs),
            term_descriptions=term_descs,
            direction="minimize",
            comparability_scope=MULTICHAIN_LOSS_COMPARABILITY_SCOPE,
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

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
            metadata=self._metadata,
        )



_MULTICHAIN_LOSS_PARAM_KEYS: frozenset[str] = frozenset({
    "state_id",
    "chain_ids",
    "interactions",
    "interaction_weights",
    "inter_contact_weight",
    "intra_contact_weight",
    "interface_entropy_weight",
    "inter_cutoff_A",
    "inter_top_k",
    "inter_patch_size",
    "intra_cutoff_A",
    "intra_top_k",
    "intra_seqsep",
    "symmetry",
    "loss_dtype",
})


def _prefix_loss_param_field(section_prefix: str, field: str | None) -> str:
    if not field or field == "loss":
        return section_prefix
    if field.startswith(f"{section_prefix}."):
        return field
    return f"{section_prefix}.params.{field}"


def _validate_single_multichain_loss_section(
    merged_cfg: Mapping[str, Any],
    loss_tbl: Any,
    *,
    section_prefix: str,
    phase: str,
    params_override: Mapping[str, Any] | None = None,
) -> None:
    if params_override is None:
        if not isinstance(loss_tbl, Mapping) or loss_tbl.get("id") != MULTICHAIN_LOSS_ID:
            return
        params = loss_tbl.get("params")
    else:
        params = params_override
    if not isinstance(params, Mapping):
        raise cfg_err(phase, f"{section_prefix}.params", f"{section_prefix}.params must be a mapping.")

    unknown_keys = sorted(str(k) for k in params.keys() if str(k) not in _MULTICHAIN_LOSS_PARAM_KEYS)
    if unknown_keys:
        raise cfg_err(
            phase,
            f"{section_prefix}.params.{unknown_keys[0]}",
            f"Unknown Multi-chain loss parameter(s): {unknown_keys}.",
        )

    try:
        _, norm_spec = normalize_multichain_loss_params(**{str(k): v for k, v in params.items()})
    except HallucinationLabError as exc:
        if exc.diagnostic.code == ErrorCode.CONFIG:
            raise cfg_err(
                phase,
                _prefix_loss_param_field(section_prefix, exc.diagnostic.field),
                exc.diagnostic.message,
            ) from exc
        raise

    # Cross-check against the selected state's actual physical chains when problem.states is structurally available.
    problem = merged_cfg.get("problem")
    if not isinstance(problem, Mapping):
        return
    states = problem.get("states")
    if not isinstance(states, Sequence) or isinstance(states, (str, bytes)) or not states:
        return
    if not all(isinstance(s, Mapping) for s in states):
        return

    req_sid = norm_spec["state_id"]
    selected_state: Mapping[str, Any] | None = None
    selected_st_idx = 0
    if req_sid is None:
        if len(states) != 1:
            raise cfg_err(
                phase,
                f"{section_prefix}.params.state_id",
                f"Multiple states present; set {section_prefix}.params.state_id explicitly.",
            )
        selected_state = states[0]
        selected_st_idx = 0
        eff_sid = str(selected_state.get("state_id") or "state[0]")
    else:
        available_sids: list[str] = []
        for idx_s, s in enumerate(states):
            sid = s.get("state_id")
            if isinstance(sid, str):
                available_sids.append(sid)
                if sid == req_sid:
                    selected_state = s
                    selected_st_idx = idx_s
        if selected_state is None:
            raise cfg_err(
                phase,
                f"{section_prefix}.params.state_id",
                f"Unknown state_id {req_sid!r} in {section_prefix}.params.state_id; available states: {available_sids}.",
            )
        eff_sid = req_sid

    raw_chains = selected_state.get("chains")
    if not isinstance(raw_chains, Sequence) or isinstance(raw_chains, (str, bytes)) or not raw_chains:
        return
    if not all(isinstance(c, Mapping) for c in raw_chains):
        return

    # If a chain has an invalid/missing core kind (not 'protein'/'ligand') or missing chain_id, let core report it.
    state_all_ids: list[str] = []
    state_protein_ids: list[str] = []
    chain_by_id: dict[str, tuple[int, str, Mapping[str, Any]]] = {}
    dup_state_cid = False
    for c_idx, c in enumerate(raw_chains):
        kind = c.get("kind")
        cid = c.get("chain_id")
        if kind not in ("protein", "ligand") or not isinstance(cid, str) or not cid.strip():
            return
        cid_s = cid.strip()
        if cid_s in chain_by_id:
            dup_state_cid = True
        else:
            chain_by_id[cid_s] = (c_idx, cid, c)
        state_all_ids.append(cid_s)
        if kind == "protein":
            state_protein_ids.append(cid_s)

    loss_cids: list[str] = norm_spec["chain_ids"]
    loss_set = set(loss_cids)
    prot_set = set(state_protein_ids)

    non_prot_or_unknown = [c for c in loss_cids if c not in prot_set]
    if non_prot_or_unknown:
        raise cfg_err(
            phase,
            f"{section_prefix}.params.chain_ids",
            f"{section_prefix}.params.chain_ids contains chain(s) not present as protein chains in state "
            f"{eff_sid!r}: {non_prot_or_unknown}; state protein chains: {state_protein_ids}.",
        )

    uncovered_state = [c for c in state_all_ids if c not in loss_set]
    if uncovered_state:
        raise cfg_err(
            phase,
            f"{section_prefix}.params.chain_ids",
            f"{section_prefix}.params.chain_ids {loss_cids} must cover all physical chains in state "
            f"{eff_sid!r}; missing chain(s): {uncovered_state}.",
        )

    # Cross-check symmetry roles across units on the final merged state: identical length & symbolic sequence.
    sym_spec = norm_spec.get("symmetry")
    if sym_spec is not None and not dup_state_cid:
        bindings_by_chain = _extract_state_bindings_map(selected_state)
        if bindings_by_chain is not None:
            sym_units = sym_spec["units"]
            sym_type = sym_spec["type"]
            n_roles = len(sym_units[0])
            for r_idx in range(n_roles):
                role_grp = [chain_by_id[u[r_idx]] for u in sym_units]
                _validate_chain_group_symbolic_parity(
                    role_grp,
                    st_idx=selected_st_idx,
                    sid=eff_sid,
                    bindings_by_chain=bindings_by_chain,
                    group_label=f"{sym_type} symmetry role {r_idx} ({section_prefix}.params.symmetry.units)",
                    parity_reason="symmetry-equivalent role chains across units must share identical length, fixed residues, and (var_id, var_index) bindings",
                    phase=phase,
                )


def _parse_strict_nonneg_int_key(raw_key: Any) -> int | None:
    if isinstance(raw_key, bool):
        return None
    if isinstance(raw_key, int):
        return raw_key if raw_key >= 0 else None
    if isinstance(raw_key, str) and raw_key.isascii() and raw_key.isdigit():
        try:
            return int(raw_key)
        except ValueError:
            return None
    return None


def _extract_state_bindings_map(
    state: Mapping[str, Any],
) -> dict[str, dict[int, tuple[str, int, int]]] | None:
    """Extract {chain_id: {local_res: (var_id, var_idx, binding_idx)}}, or None if core-malformed."""
    raw_bindings = state.get("design_bindings")
    bindings_by_chain: dict[str, dict[int, tuple[str, int, int]]] = {}
    if raw_bindings is None:
        return bindings_by_chain
    if not isinstance(raw_bindings, Sequence) or isinstance(raw_bindings, (str, bytes)):
        return None
    for b_idx, b in enumerate(raw_bindings):
        if not isinstance(b, Mapping):
            return None
        vid = b.get("var_id")
        bcid = b.get("chain_id")
        v_idxs = b.get("var_indices")
        r_idxs = b.get("residue_indices")
        if (
            not isinstance(vid, str) or not vid.strip()
            or not isinstance(bcid, str) or not bcid.strip()
            or not isinstance(v_idxs, Sequence) or isinstance(v_idxs, (str, bytes))
            or not isinstance(r_idxs, Sequence) or isinstance(r_idxs, (str, bytes))
            or len(v_idxs) != len(r_idxs)
        ):
            return None
        cmap = bindings_by_chain.setdefault(bcid.strip(), {})
        for vi, ri in zip(v_idxs, r_idxs):
            if isinstance(vi, bool) or not isinstance(vi, int) or vi < 0:
                return None
            if isinstance(ri, bool) or not isinstance(ri, int) or ri < 0:
                return None
            if ri in cmap:
                # Duplicate binding on same residue -> leave to core validation
                return None
            cmap[ri] = (vid, vi, b_idx)
    return bindings_by_chain


def _validate_chain_group_symbolic_parity(
    grp: Sequence[tuple[int, str, Mapping[str, Any]]],
    *,
    st_idx: int,
    sid: str,
    bindings_by_chain: Mapping[str, Mapping[int, tuple[str, int, int]]],
    group_label: str,
    parity_reason: str,
    phase: str,
) -> None:
    """Verify chains in ``grp`` share identical length and per-position symbolic sequence."""
    copy_info: list[tuple[int, str, int, str | None, dict[int, str]]] = []
    for c_idx, cid, ch in grp:
        seq = ch.get("sequence")
        raw_len = ch.get("length")
        if seq is not None:
            if not isinstance(seq, str) or not seq or (set(seq) - AF3_AA_SET):
                return
            if raw_len is not None:
                if isinstance(raw_len, bool) or not isinstance(raw_len, int) or raw_len != len(seq):
                    return
            eff_len = len(seq)
        else:
            if isinstance(raw_len, bool) or not isinstance(raw_len, int) or raw_len < 1:
                return
            eff_len = raw_len

        explicit_fr: dict[int, str] = {}
        raw_fr = ch.get("fixed_residues")
        if raw_fr is not None:
            if not isinstance(raw_fr, Mapping):
                return
            for k, v in raw_fr.items():
                pos = _parse_strict_nonneg_int_key(k)
                if pos is None or pos >= eff_len or not isinstance(v, str) or v not in AF3_AA_SET:
                    return
                if pos in explicit_fr:
                    raise cfg_err(
                        phase,
                        f"problem.states[{st_idx}].chains[{c_idx}].fixed_residues",
                        f"Duplicate residue index {pos} in fixed_residues for chain {cid!r}.",
                    )
                if seq is not None and seq[pos] != v:
                    # Conflicting fixed_residues vs sequence -> leave to core config validation
                    return
                explicit_fr[pos] = v

        copy_info.append((c_idx, cid.strip(), eff_len, seq, explicit_fr))

    if len(copy_info) < 2:
        return

    ref_c_idx, ref_cid, ref_len, ref_seq, ref_fr = copy_info[0]
    ref_bmap = bindings_by_chain.get(ref_cid, {})

    for c_idx, cid, eff_len, _, _ in copy_info[1:]:
        if eff_len != ref_len:
            raise cfg_err(
                phase,
                f"problem.states[{st_idx}].chains[{c_idx}]",
                f"Chains {ref_cid!r} and {cid!r} in {group_label} (state {sid!r}) "
                f"have different lengths ({ref_len} vs {eff_len}); {parity_reason}.",
            )

    def _symbolic_seq(cid_s: str, seq_s: str | None, fr_s: Mapping[int, str]) -> list[tuple[Any, ...]]:
        bmap = bindings_by_chain.get(cid_s, {})
        out: list[tuple[Any, ...]] = []
        for pos in range(ref_len):
            if pos in bmap:
                vid_p, vi_p, _ = bmap[pos]
                out.append(("var", vid_p, vi_p))
            elif pos in fr_s:
                out.append(("fixed", fr_s[pos]))
            elif seq_s is not None:
                out.append(("fixed", seq_s[pos]))
            else:
                out.append(("fixed", None))
        return out

    ref_sym = _symbolic_seq(ref_cid, ref_seq, ref_fr)
    for c_idx, cid, _, seq_s, fr_s in copy_info[1:]:
        cur_bmap = bindings_by_chain.get(cid, {})
        cur_sym = _symbolic_seq(cid, seq_s, fr_s)
        for pos in range(ref_len):
            if cur_sym[pos] != ref_sym[pos]:
                if cur_sym[pos][0] == "var" or ref_sym[pos][0] == "var":
                    if pos in cur_bmap:
                        b_field = f"problem.states[{st_idx}].design_bindings[{cur_bmap[pos][2]}]"
                    elif pos in ref_bmap:
                        b_field = f"problem.states[{st_idx}].design_bindings[{ref_bmap[pos][2]}]"
                    else:
                        b_field = f"problem.states[{st_idx}].design_bindings"
                    raise cfg_err(
                        phase,
                        b_field,
                        f"Chains {ref_cid!r} and {cid!r} in {group_label} (state {sid!r}) "
                        f"have conflicting editable binding at 0-based position {pos}: "
                        f"{ref_sym[pos]!r} vs {cur_sym[pos]!r}; {parity_reason}.",
                    )
                fixed_field = (
                    f"problem.states[{st_idx}].chains[{c_idx}].fixed_residues"
                    if (pos in fr_s or pos in ref_fr)
                    else f"problem.states[{st_idx}].chains[{c_idx}].sequence"
                )
                raise cfg_err(
                    phase,
                    fixed_field,
                    f"Chains {ref_cid!r} and {cid!r} in {group_label} (state {sid!r}) "
                    f"have conflicting effective fixed residue at 0-based position {pos}: "
                    f"{ref_sym[pos][1]!r} vs {cur_sym[pos][1]!r}; {parity_reason}.",
                )


def _validate_shared_entity_copy_parity(
    merged_cfg: Mapping[str, Any],
    *,
    phase: str,
) -> None:
    """Ensure protein chains sharing a non-empty business_entity_id in a state have identical symbolic sequences.

    Compares effective chain length, per-residue editable (var_id, var_index) bindings,
    and per-residue effective fixed letters across physical copies of each repeated
    business_entity_id. Distinct business_entity_id chains are never forced to match,
    and malformed core fields are left to core config validation.
    """
    problem = merged_cfg.get("problem")
    if not isinstance(problem, Mapping):
        return
    states = problem.get("states")
    if not isinstance(states, Sequence) or isinstance(states, (str, bytes)) or not states:
        return

    for st_idx, state in enumerate(states):
        if not isinstance(state, Mapping):
            continue
        raw_chains = state.get("chains")
        if not isinstance(raw_chains, Sequence) or isinstance(raw_chains, (str, bytes)) or not raw_chains:
            continue
        if not all(isinstance(c, Mapping) for c in raw_chains):
            continue

        sid = str(state.get("state_id") or f"state[{st_idx}]")

        # Group physical protein chains by explicit non-empty business_entity_id
        seen_cids: set[str] = set()
        dup_cid = False
        entity_groups: dict[str, list[tuple[int, str, Mapping[str, Any]]]] = {}
        for c_idx, ch in enumerate(raw_chains):
            cid = ch.get("chain_id")
            if isinstance(cid, str) and cid.strip():
                if cid in seen_cids:
                    dup_cid = True
                    break
                seen_cids.add(cid)
            if ch.get("kind") != "protein":
                continue
            beid = ch.get("business_entity_id")
            if not isinstance(cid, str) or not cid.strip():
                continue
            if not isinstance(beid, str) or not beid.strip():
                continue
            entity_groups.setdefault(beid, []).append((c_idx, cid, ch))
        if dup_cid:
            continue

        repeated = [(beid, grp) for beid, grp in entity_groups.items() if len(grp) >= 2]
        if not repeated:
            continue

        bindings_by_chain = _extract_state_bindings_map(state)
        if bindings_by_chain is None:
            return
        for beid, grp in repeated:
            _validate_chain_group_symbolic_parity(
                grp,
                st_idx=st_idx,
                sid=sid,
                bindings_by_chain=bindings_by_chain,
                group_label=f"business_entity_id={beid!r}",
                parity_reason="homomer copies must share identical length, fixed residues, and (var_id, var_index) bindings",
                phase=phase,
            )

def validate_merged_multichain_config(
    merged_cfg: Mapping[str, Any],
    *,
    phase: str = _PHASE,
    check_opt: bool = True,
    check_eval: bool = True,
    opt_params_override: Mapping[str, Any] | None = None,
    eval_params_override: Mapping[str, Any] | None = None,
) -> None:
    """Validate post-merge built-in Multi-chain loss parameters and shared-entity copy parity."""
    if not isinstance(merged_cfg, Mapping):
        return
    ver = merged_cfg.get("version")
    if ver is not None and ver != SCHEMA_VERSION:
        return
    if check_opt:
        _validate_single_multichain_loss_section(
            merged_cfg,
            merged_cfg.get("loss"),
            section_prefix="loss",
            phase=phase,
            params_override=opt_params_override,
        )
    if check_eval:
        eval_tbl = merged_cfg.get("eval")
        eval_loss_tbl = eval_tbl.get("loss") if isinstance(eval_tbl, Mapping) else None
        if isinstance(eval_loss_tbl, Mapping):
            _validate_single_multichain_loss_section(
                merged_cfg,
                eval_loss_tbl,
                section_prefix="eval.loss",
                phase=phase,
                params_override=eval_params_override,
            )
        elif eval_loss_tbl is None and (not check_opt or eval_params_override is not None):
            _validate_single_multichain_loss_section(
                merged_cfg,
                merged_cfg.get("loss"),
                section_prefix="loss",
                phase=phase,
                params_override=eval_params_override,
            )
    _validate_shared_entity_copy_parity(merged_cfg, phase=phase)


def build_multichain_loss(**params: Any) -> MultichainDesignLoss:
    return MultichainDesignLoss(**params)
