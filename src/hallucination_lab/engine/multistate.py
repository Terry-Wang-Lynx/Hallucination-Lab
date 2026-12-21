"""Map shared sequence variables to the residue positions in each state.

A chain-local index becomes a state index by adding the chain's start.
Each editable residue has one source. A source can appear at multiple
sites or in multiple states, so the backward pass adds their gradients.
Fixed positions use constant one-hot rows in the design alphabet and
contribute no gradient.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from hallucination_lab.contracts import (
    DiffDeclaration,
    ErrorCode,
    MultistateBinderProtocol,
    SeqRepresentation,
    StateMasks,
    StateSeqBinding,
    StateStaticInput,
    StateTopologyMap,
    VarId,
)
from hallucination_lab.contracts.base import make_error
from hallucination_lab.engine.alphabet import AF3_NUM_STANDARD_AA

_binding_error = partial(make_error, ErrorCode.CONTRACT, "multistate.bind")


def resolve_state_binding_indices(
    topo_s: StateTopologyMap,
    masks_s: StateMasks,
    static_s: StateStaticInput,
    var_lengths: Mapping[VarId, int],
) -> tuple[tuple[VarId, np.ndarray, np.ndarray], ...]:
    """Convert chain-local positions into state indices grouped by variable."""
    field = f"states.{topo_s.state_id}.design_bindings"
    editable = np.asarray(masks_s.editable_residue_mask, dtype=bool)
    fixed = np.asarray(masks_s.fixed_residue_mask, dtype=bool)
    ids = np.asarray(static_s.fixed_protein_aa)
    if (
        editable.shape != (topo_s.num_residues,)
        or ids.shape != editable.shape
        or not np.array_equal(fixed, ~editable)
    ):
        raise _binding_error(field, "Inconsistent fixed and editable residue masks.")
    if np.any((ids[fixed] < 0) | (ids[fixed] >= AF3_NUM_STANDARD_AA)):
        raise _binding_error(field, "Invalid fixed amino acid index.")

    spans = {c.chain_id: c.residue_span for c in topo_s.chains if c.kind == "protein"}
    grouped: dict[VarId, tuple[list[int], list[int]]] = {}
    remaining = set(np.flatnonzero(editable))
    for binding in topo_s.design_bindings:
        vid = binding.var_id
        if vid not in var_lengths or binding.chain_id not in spans:
            raise _binding_error(field, f"Unknown variable or protein chain in {binding}.")
        start, end = spans[binding.chain_id]
        source, target = grouped.setdefault(vid, ([], []))
        for index, local in zip(binding.var_indices, binding.residue_indices, strict=True):
            if not 0 <= index < var_lengths[vid] or not 0 <= local < end - start:
                raise _binding_error(field, f"Out-of-bounds variable or residue index in {binding}.")
            position = start + local
            if position not in remaining:
                raise _binding_error(field, f"Duplicate or fixed residue {position} in {binding}.")
            remaining.remove(position)
            source.append(index)
            target.append(position)
    if remaining:
        raise _binding_error(field, f"Unbound editable residues {sorted(remaining)}.")
    return tuple(
        (
            vid,
            np.asarray(v_idxs, dtype=np.int32),
            np.asarray(g_idxs, dtype=np.int32),
        )
        for vid, (v_idxs, g_idxs) in sorted(grouped.items())
    )


class MultistateBinder(MultistateBinderProtocol):
    """Reference multistate binder with strict fixed-region ``stop_gradient`` isolation."""

    def bind_state_seq(
        self,
        seq_rep: SeqRepresentation,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        masks_s: StateMasks,
    ) -> StateSeqBinding:
        if static_s.state_id != topo_s.state_id:
            raise _binding_error(
                "state_id",
                f"state_id mismatch: {static_s.state_id!r} != {topo_s.state_id!r}.",
                impact="StateStaticInput and StateTopologyMap belong to different states.",
            )

        var_lengths = {vid: int(jnp.asarray(arr).shape[0]) for vid, arr in seq_rep.continuous_seq.items()}
        resolved = resolve_state_binding_indices(topo_s, masks_s, static_s, var_lengths)

        r_s = topo_s.num_residues
        if seq_rep.continuous_seq:
            dtype = jnp.asarray(next(iter(seq_rep.continuous_seq.values()))).dtype
        else:
            dtype = jnp.float32

        if r_s == 0:
            empty_f = jnp.zeros((0, AF3_NUM_STANDARD_AA), dtype=dtype)
            empty_i = jnp.zeros((0,), dtype=jnp.int32)
            return StateSeqBinding(
                state_id=topo_s.state_id,
                continuous_seq=empty_f,
                probs=empty_f,
                pssm=empty_f,
                token_seq=empty_f,
                msa_query_seq=empty_f,
                profile_seq=empty_f,
                hard_aa_ids=empty_i,
                diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )

        fixed_mask = jnp.asarray(masks_s.fixed_residue_mask, dtype=jnp.bool_)
        fixed_aa = jnp.asarray(static_s.fixed_protein_aa, dtype=jnp.int32)
        safe_fixed_aa = jnp.where(fixed_mask, fixed_aa, jnp.zeros((), dtype=jnp.int32))
        fixed_oh = jax.lax.stop_gradient(
            jnp.where(
                fixed_mask[:, None],
                jax.nn.one_hot(safe_fixed_aa, AF3_NUM_STANDARD_AA, dtype=dtype),
                jnp.zeros((r_s, AF3_NUM_STANDARD_AA), dtype=dtype),
            )
        )

        # Convert static host index arrays to JAX int32 indices once.
        jax_bindings = [
            (vid, jnp.asarray(v_idxs, dtype=jnp.int32), jnp.asarray(g_idxs, dtype=jnp.int32))
            for vid, v_idxs, g_idxs in resolved
        ]

        def _bind_channel(channel_map: Mapping[VarId, Any]) -> jax.Array:
            out = fixed_oh
            for vid, v_idxs, g_idxs in jax_bindings:
                gathered = jnp.asarray(channel_map[vid], dtype=dtype)[v_idxs]
                out = out.at[g_idxs].set(gathered)
            return out

        hard_state = jnp.where(fixed_mask, fixed_aa, jnp.zeros((), dtype=jnp.int32))
        for vid, v_idxs, g_idxs in jax_bindings:
            gathered_ids = jnp.asarray(seq_rep.hard_aa_ids[vid], dtype=jnp.int32)[v_idxs]
            hard_state = hard_state.at[g_idxs].set(gathered_ids)
        hard_state = jax.lax.stop_gradient(hard_state)

        return StateSeqBinding(
            state_id=topo_s.state_id,
            continuous_seq=_bind_channel(seq_rep.continuous_seq),
            probs=_bind_channel(seq_rep.probs),
            pssm=_bind_channel(seq_rep.pssm),
            token_seq=_bind_channel(seq_rep.token_seq),
            msa_query_seq=_bind_channel(seq_rep.msa_query_seq),
            profile_seq=_bind_channel(seq_rep.profile_seq),
            hard_aa_ids=hard_state,
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
