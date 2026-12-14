"""Multistate sequence binder mapping global ``SeqRepresentation`` onto each state's residue axis.

Implements ``MultistateBinderProtocol`` with chain-local binding resolution,
fixed-residue stop-gradient isolation, and exact scatter-add VJP accumulation
across repeated bindings and states.

Key invariants:
1. ``DesignBinding.residue_indices`` are zero-based CHAIN-LOCAL indices converted ONCE
   to the state-global residue axis ``[0, R_s)`` via ``chain.residue_span[0]``.
2. ``StateStaticInput.fixed_protein_aa`` valid entries (``0..19``) are in
   ``DesignSpace.aa_alphabet`` order (``-1`` sentinel at editable sites); fixed sites
   receive constant one-hot encodings wrapped in ``jax.lax.stop_gradient``.
3. Target residue uniqueness: every editable residue in ``[0, R_s)`` is bound by
   EXACTLY ONE ``(var_id, var_idx)`` slot, and fixed residues are NEVER overwritten.
4. Repeated source slot bindings ``(var_id, var_idx)`` across multiple target residues
   (same chain, homomer copies, or multiple states) automatically accumulate exact
   scatter-add cotangents through JAX VJP of gather/scatter.
5. Zero tracer-to-host conversions inside ``bind_state_seq`` (safe inside ``jit``/``vjp``).
"""

from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np

from hallucination_lab.contracts import (
    Diagnostic,
    DiffDeclaration,
    ErrorCode,
    HallucinationLabError,
    MultistateBinderProtocol,
    SeqRepresentation,
    StateMasks,
    StateSeqBinding,
    StateStaticInput,
    StateTopologyMap,
    VarId,
)
from hallucination_lab.core.alphabet import AF3_NUM_STANDARD_AA


def resolve_state_binding_indices(
    topo_s: StateTopologyMap,
    masks_s: StateMasks,
    static_s: StateStaticInput,
    var_lengths: Mapping[VarId, int],
) -> tuple[tuple[VarId, np.ndarray, np.ndarray], ...]:
    """Validate bindings and convert chain-local ``residue_indices`` to state-global indices ONCE.

    Returns a tuple of ``(var_id, var_indices_int32, global_residue_indices_int32)``
    with strict verification that:
    - All ``fixed_residue_mask == ~editable_residue_mask``,
    - Every target residue is within its protein chain bounds,
    - No target residue is bound more than once,
    - Bound target residues equal ``editable_residue_mask`` identically (zero fixed encroachment,
      zero unbound editable sites).
    """
    r_s = topo_s.num_residues
    editable_np = np.asarray(masks_s.editable_residue_mask, dtype=bool)
    fixed_np = np.asarray(masks_s.fixed_residue_mask, dtype=bool)
    fixed_aa_np = np.asarray(static_s.fixed_protein_aa, dtype=np.int64)

    if editable_np.shape != (r_s,) or fixed_np.shape != (r_s,) or fixed_aa_np.shape != (r_s,):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="multistate.bind",
                field=f"states.{topo_s.state_id}.masks",
                impact="Residue mask or fixed_protein_aa length disagrees with StateTopologyMap.num_residues.",
                message=(
                    f"state {topo_s.state_id!r}: expected shape ({r_s},), got "
                    f"editable={editable_np.shape}, fixed={fixed_np.shape}, fixed_aa={fixed_aa_np.shape}."
                ),
            )
        )
    if not np.array_equal(fixed_np, ~editable_np):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="multistate.bind",
                field=f"states.{topo_s.state_id}.masks",
                impact="fixed_residue_mask must be the exact logical complement of editable_residue_mask.",
                message=f"state {topo_s.state_id!r}: fixed_residue_mask != ~editable_residue_mask.",
            )
        )

    chain_by_id = {c.chain_id: c for c in topo_s.chains}
    seen_global: set[int] = set()
    grouped: dict[VarId, tuple[list[int], list[int]]] = {}

    for binding in topo_s.design_bindings:
        if binding.chain_id not in chain_by_id:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="multistate.bind",
                    field=f"states.{topo_s.state_id}.design_bindings",
                    impact="DesignBinding references unknown chain_id.",
                    message=f"Unknown chain_id {binding.chain_id!r} in state {topo_s.state_id!r}.",
                )
            )
        chain = chain_by_id[binding.chain_id]
        if chain.kind != "protein" or chain.residue_span is None:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="multistate.bind",
                    field=f"states.{topo_s.state_id}.design_bindings",
                    impact="DesignBinding cannot target ligand chain.",
                    message=f"Chain {binding.chain_id!r} in state {topo_s.state_id!r} is not a protein chain.",
                )
            )
        if binding.var_id not in var_lengths:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="multistate.bind",
                    field=f"states.{topo_s.state_id}.design_bindings",
                    impact="DesignBinding references missing design variable.",
                    message=f"Unknown var_id {binding.var_id!r} in state {topo_s.state_id!r}.",
                )
            )
        span_start, span_end = chain.residue_span
        chain_len = span_end - span_start
        var_len = var_lengths[binding.var_id]

        var_idx_list, global_r_list = grouped.setdefault(binding.var_id, ([], []))
        for var_idx, local_r in zip(binding.var_indices, binding.residue_indices):
            if not (0 <= var_idx < var_len):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="multistate.bind",
                        field=f"states.{topo_s.state_id}.design_bindings",
                        impact="DesignBinding var_index out of bounds.",
                        message=f"var_idx={var_idx} out of [0, {var_len}) for var {binding.var_id!r}.",
                    )
                )
            if not (0 <= local_r < chain_len):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="multistate.bind",
                        field=f"states.{topo_s.state_id}.design_bindings",
                        impact="Chain-local residue_index out of chain bounds (must be 0-based chain-local).",
                        message=(
                            f"Chain-local residue_index={local_r} out of [0, {chain_len}) "
                            f"for chain {binding.chain_id!r} (span {chain.residue_span}) in state {topo_s.state_id!r}."
                        ),
                    )
                )
            global_r = span_start + local_r
            if global_r in seen_global:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="multistate.bind",
                        field=f"states.{topo_s.state_id}.design_bindings",
                        impact="Target residue bound more than once.",
                        message=(
                            f"Duplicate binding to state-global residue {global_r} "
                            f"(chain {binding.chain_id!r}, local {local_r}) in state {topo_s.state_id!r}."
                        ),
                    )
                )
            if not bool(editable_np[global_r]):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="multistate.bind",
                        field=f"states.{topo_s.state_id}.design_bindings",
                        impact="DesignBinding encroaches into fixed protein region.",
                        message=(
                            f"Target residue {global_r} (chain {binding.chain_id!r}, local {local_r}) "
                            f"in state {topo_s.state_id!r} is marked fixed."
                        ),
                    )
                )
            seen_global.add(global_r)
            var_idx_list.append(int(var_idx))
            global_r_list.append(int(global_r))

    expected_editable = set(int(i) for i in np.where(editable_np)[0].tolist())
    if seen_global != expected_editable:
        missing = sorted(expected_editable - seen_global)
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="multistate.bind",
                field=f"states.{topo_s.state_id}.design_bindings",
                impact="Design bindings do not exactly cover editable_residue_mask.",
                message=f"Unbound editable residues in state {topo_s.state_id!r}: {missing}.",
            )
        )

    # Verify fixed sites carry valid alphabet indices in [0, 19].
    fixed_positions = np.where(fixed_np)[0]
    if fixed_positions.size > 0:
        fixed_vals = fixed_aa_np[fixed_positions]
        if np.any((fixed_vals < 0) | (fixed_vals >= AF3_NUM_STANDARD_AA)):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="multistate.bind",
                    field=f"states.{topo_s.state_id}.fixed_protein_aa",
                    impact="Fixed protein residues must carry valid alphabet indices in [0, 19].",
                    message=f"Invalid fixed_protein_aa index on fixed positions in state {topo_s.state_id!r}.",
                )
            )

    return tuple(
        (
            vid,
            np.asarray(v_idxs, dtype=np.int32),
            np.asarray(g_idxs, dtype=np.int32),
        )
        for vid, (v_idxs, g_idxs) in sorted(grouped.items())
    )


class MultistateBinder(MultistateBinderProtocol):
    """Reference PR1 multistate binder with strict fixed-region ``stop_gradient`` isolation."""

    def bind_state_seq(
        self,
        seq_rep: SeqRepresentation,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        masks_s: StateMasks,
    ) -> StateSeqBinding:
        if static_s.state_id != topo_s.state_id:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="multistate.bind",
                    field="state_id",
                    impact="StateStaticInput and StateTopologyMap belong to different states.",
                    message=f"state_id mismatch: {static_s.state_id!r} != {topo_s.state_id!r}.",
                )
            )

        var_lengths = {
            vid: int(jnp.asarray(arr).shape[0])
            for vid, arr in seq_rep.continuous_seq.items()
        }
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
