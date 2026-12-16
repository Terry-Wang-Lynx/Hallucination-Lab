"""Build differentiable sequence channels from the current design variables.

For a variable of length L, x has shape (L, 20). The bias b may be shared
across sites or have the same shape as x. The untempered logits are
U = alpha*x + b. With temperature T, pre_temp gives Z = U/T and post_temp
gives Z = alpha*x/T + b. The two distributions are pssm = softmax(U) and
probs = softmax(Z), with disallowed residues masked before normalization.

project_hard chooses a discrete sequence once per step. Argmax over logits
can differ from argmax over rounded probabilities. For a hard channel, the
forward value is exactly one-hot. The straight-through estimator uses the
chosen softmax or identity derivative, or zero when disabled. apply also
controls whether gradients flow through the MSA query and profile channels.
"""

from __future__ import annotations

from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from hallucination_lab.contracts import (
    BiasPlacement,
    BoolArray,
    DesignSpace,
    DesignVars,
    Diagnostic,
    DiffDeclaration,
    DiscreteCandidate,
    DiscreteProjectionMode,
    ErrorCode,
    FloatArray,
    HallucinationLabError,
    HardDecision,
    RepresentationProtocol,
    ScheduleState,
    SeqChannelSource,
    SeqRepMode,
    SeqRepresentation,
    SeqRepresentationParams,
    StateId,
    StateStaticInput,
    StateTopologyMap,
    SteBackend,
    VarId,
)
from hallucination_lab.core.alphabet import (
    AA_ALPHABET_AF3,
    AF3_ALPHABET_DIGEST,
    AF3_NUM_STANDARD_AA,
    decode_sequence,
)
from hallucination_lab.core.pytree import (
    normalize_aa_bias,
    normalize_allowed_aa_mask,
    validate_design_vars,
)


def _masked_softmax(logits: jax.Array, mask: jax.Array | None) -> jax.Array:
    """Numerically safe masked softmax with exact 0.0 probs and exact 0.0 grads on False entries.

    Never passes ``-inf`` into ``exp`` or ``sub``, preventing ``0 * inf = NaN`` in VJP/JVP.
    """
    if mask is None:
        return jax.nn.softmax(logits, axis=-1)
    neg_inf = jnp.asarray(-jnp.inf, dtype=logits.dtype)
    row_max = jax.lax.stop_gradient(
        jnp.max(jnp.where(mask, logits, neg_inf), axis=-1, keepdims=True)
    )
    zero = jnp.zeros((), dtype=logits.dtype)
    shifted = jnp.where(mask, logits - row_max, zero)
    unnorm = jnp.where(mask, jnp.exp(shifted), zero)
    denom = jnp.sum(unnorm, axis=-1, keepdims=True)
    return unnorm / denom


@jax.custom_jvp
def ste_one_hot(proxy: jax.Array, hard_aa_ids: jax.Array) -> jax.Array:
    """Strict exact-primal Straight-Through Estimator via ``jax.custom_jvp``.

    - Primal forward output is exact ``jax.nn.one_hot(hard_aa_ids, 20, dtype=proxy.dtype)``
      (exact ``0.0``/``1.0``, ZERO floating-point residual).
    - JVP / VJP backward propagates through ``proxy`` with identity Jacobian ``d(out)/d(proxy) = I``.
    """
    return jax.nn.one_hot(hard_aa_ids, AF3_NUM_STANDARD_AA, dtype=proxy.dtype)


@ste_one_hot.defjvp
def _ste_one_hot_jvp(
    primals: tuple[jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    proxy, hard_aa_ids = primals
    proxy_dot, _ = tangents
    primal_out = jax.nn.one_hot(hard_aa_ids, AF3_NUM_STANDARD_AA, dtype=proxy.dtype)
    return primal_out, proxy_dot


def _compute_scaled_logits(
    x: jax.Array,
    *,
    alpha: float,
    temperature: float,
    bias_placement: BiasPlacement,
    bias: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    """Compute untempered ``U`` and temperature-scaled ``Z`` preserving ``x.dtype``."""
    dtype = x.dtype
    alpha_arr = jnp.asarray(alpha, dtype=dtype)
    tau_arr = jnp.asarray(temperature, dtype=dtype)
    ax = alpha_arr * x
    u = ax if bias is None else (ax + bias)
    if bias_placement == "pre_temp":
        z = u / tau_arr
    elif bias_placement == "post_temp":
        z_base = ax / tau_arr
        z = z_base if bias is None else (z_base + bias)
    else:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONFIG,
                phase="representation",
                field="bias_placement",
                impact="Unsupported bias_placement mode.",
                message=f"bias_placement must be 'pre_temp' or 'post_temp', got {bias_placement!r}.",
            )
        )
    return u, z


def _build_active_diff_declaration(rep_params: SeqRepresentationParams) -> DiffDeclaration:
    """Compute conservative ``DiffDeclaration`` covering the entire exported ``SeqRepresentation``.

    User ``LossProtocol`` implementations receive the full ``SeqRepresentation``
    (including ``continuous_seq`` and ``hard_one_hot``) as well as per-state
    ``StateSeqBinding.continuous_seq`` and model channels (``token_seq``,
    ``msa_query_seq``, ``profile_seq``). Rather than adding a dynamic loss
    dependency-tracing framework, this declaration conservatively classifies
    EVERY exported sequence tensor:

    - ``probs`` and ``pssm`` are smooth analytic functions of ``design_vars``.
    - ``continuous_seq`` (``pseudo``) is smooth analytic when ``hard_weight == 0.0``;
      when ``hard_weight > 0.0`` it inherits ``ste_backend`` semantics
      (``"seq_rep_ste"`` for ``softmax``/``identity``, ``"seq_rep_hard_stop"`` for ``none``).
    - ``hard_one_hot`` is always exported on ``SeqRepresentation`` with exact
      one-hot primal and ``ste_backend`` backward semantics (surrogate
      ``"seq_rep_ste"`` for ``softmax``/``identity``, or detached
      ``"seq_rep_hard_stop"`` for ``none``).
    - Model channels additionally record ``"msa_query_grad_disabled"`` /
      ``"profile_grad_disabled"`` when their gradient flags are False, and
      ``"seq_rep_hard_stop"`` when selecting ``"hard_stop"``.

    Because ``hard_one_hot`` is unconditionally exported with either STE
    surrogate or stop-gradient backward semantics, the exported
    ``SeqRepresentation`` object is conservatively declared ``"surrogate"``
    (or ``"detached"`` when any detached branch is present) even when all three
    model channels and ``continuous_seq`` are smooth (e.g., ``mode="soft"`` or
    ``mode="hard"`` with ``"soft"`` channels). Actual smooth channel formulas
    and direct ``Loss(design_vars)`` gradients are preserved unchanged.
    """
    surrogates: list[str] = []
    detached: list[str] = []

    def _add_unique(target: list[str], item: str) -> None:
        if item not in target:
            target.append(item)

    def _classify_source(source: SeqChannelSource) -> None:
        if source == "hard_stop":
            _add_unique(detached, "seq_rep_hard_stop")
        elif source == "hard_ste":
            if rep_params.ste_backend in ("softmax", "identity"):
                _add_unique(surrogates, "seq_rep_ste")
            else:
                _add_unique(detached, "seq_rep_hard_stop")
        elif source == "pseudo":
            if rep_params.hard_weight > 0.0:
                if rep_params.ste_backend in ("softmax", "identity"):
                    _add_unique(surrogates, "seq_rep_ste")
                else:
                    _add_unique(detached, "seq_rep_hard_stop")
        # "soft" and "pssm" are smooth analytic functions of design_vars.

    # 1. Direct-Loss exported representation fields (continuous_seq & hard_one_hot).
    _classify_source("pseudo")
    _classify_source("hard_ste")

    # 2. Exported model channels (token_seq, msa_query_seq, profile_seq).
    channels: tuple[tuple[str, SeqChannelSource, bool], ...] = (
        ("token", rep_params.token_seq_source, True),
        ("msa_query", rep_params.msa_query_source, rep_params.msa_query_grad),
        ("profile", rep_params.profile_source, rep_params.profile_grad),
    )
    for chan_name, source, grad_enabled in channels:
        if not grad_enabled:
            if chan_name == "msa_query":
                _add_unique(detached, "msa_query_grad_disabled")
            elif chan_name == "profile":
                _add_unique(detached, "profile_grad_disabled")
            continue
        _classify_source(source)

    if detached:
        return DiffDeclaration(
            diff_kind="detached",
            surrogate_sources=tuple(surrogates),
            detached_branches=tuple(detached),
        )
    if surrogates:
        return DiffDeclaration(
            diff_kind="surrogate",
            surrogate_sources=tuple(surrogates),
            detached_branches=(),
        )
    return DiffDeclaration(diff_kind="analytic")


def _materialize_discrete_candidate(
    var_hard_aa_ids: Mapping[VarId, tuple[int, ...]],
    design_space: DesignSpace,
    state_statics: Mapping[StateId, StateStaticInput],
    topology_maps: Mapping[StateId, StateTopologyMap],
) -> DiscreteCandidate:
    """Materialize complete host ``DiscreteCandidate`` from unique ``var_hard_aa_ids``.

    Applies zero-based CHAIN-LOCAL -> state-global conversion ONCE via ``chain.residue_span[0]``
    and enforces fixed-residue immutability (never overwrites non-editable residues).
    """
    var_seqs: dict[VarId, str] = {}
    for var_id in sorted(design_space.vars.keys()):
        ids = var_hard_aa_ids[var_id]
        if len(ids) != design_space.vars[var_id]:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="representation.project_hard",
                    field=f"var_hard_aa_ids.{var_id}",
                    impact="Projected hard sequence length disagrees with DesignSpace.",
                    message=f"Expected length {design_space.vars[var_id]} for {var_id!r}, got {len(ids)}.",
                )
            )
        var_seqs[var_id] = decode_sequence(ids, design_space.aa_alphabet)

    state_chain_seqs: dict[StateId, dict[str, str]] = {}
    ligand_digests: dict[StateId, dict[str, str]] = {}

    if set(state_statics.keys()) != set(topology_maps.keys()):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="representation.project_hard",
                field="states",
                impact="state_statics and topology_maps have mismatched state IDs.",
                message=(
                    f"state_statics={sorted(state_statics.keys())} != "
                    f"topology_maps={sorted(topology_maps.keys())}."
                ),
            )
        )

    for sid in sorted(topology_maps.keys()):
        topo_s = topology_maps[sid]
        static_s = state_statics[sid]
        fixed_aa_np = np.asarray(static_s.fixed_protein_aa, dtype=np.int64)
        if fixed_aa_np.shape != (topo_s.num_residues,):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="representation.project_hard",
                    field=f"states.{sid}.fixed_protein_aa",
                    impact="fixed_protein_aa length disagrees with StateTopologyMap.num_residues.",
                    message=(
                        f"state {sid!r}: fixed_protein_aa shape {fixed_aa_np.shape} != "
                        f"({topo_s.num_residues},)."
                    ),
                )
            )
        state_aa = fixed_aa_np.copy()
        chain_by_id = {c.chain_id: c for c in topo_s.chains}
        bound_global: set[int] = set()

        for binding in topo_s.design_bindings:
            if binding.chain_id not in chain_by_id:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="representation.project_hard",
                        field=f"states.{sid}.design_bindings",
                        impact="DesignBinding references unknown chain_id.",
                        message=f"Unknown chain_id {binding.chain_id!r} in state {sid!r}.",
                    )
                )
            chain = chain_by_id[binding.chain_id]
            if chain.kind != "protein" or chain.residue_span is None:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="representation.project_hard",
                        field=f"states.{sid}.design_bindings",
                        impact="DesignBinding cannot target non-protein ligand chain.",
                        message=f"Chain {binding.chain_id!r} in state {sid!r} is not a protein chain.",
                    )
                )
            span_start, span_end = chain.residue_span
            chain_len = span_end - span_start
            if binding.var_id not in var_hard_aa_ids:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="representation.project_hard",
                        field=f"states.{sid}.design_bindings",
                        impact="DesignBinding references unknown var_id.",
                        message=f"Unknown var_id {binding.var_id!r} in state {sid!r}.",
                    )
                )
            var_ids_tuple = var_hard_aa_ids[binding.var_id]
            var_len = len(var_ids_tuple)

            for var_idx, local_r in zip(binding.var_indices, binding.residue_indices):
                if not (0 <= var_idx < var_len):
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase="representation.project_hard",
                            field=f"states.{sid}.design_bindings",
                            impact="var_index out of bounds.",
                            message=f"var_idx={var_idx} out of [0, {var_len}) for var {binding.var_id!r}.",
                        )
                    )
                if not (0 <= local_r < chain_len):
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase="representation.project_hard",
                            field=f"states.{sid}.design_bindings",
                            impact="Chain-local residue index out of chain bounds.",
                            message=(
                                f"Chain-local residue_index={local_r} out of [0, {chain_len}) "
                                f"for chain {binding.chain_id!r} in state {sid!r}."
                            ),
                        )
                    )
                global_r = span_start + local_r
                if global_r in bound_global:
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase="representation.project_hard",
                            field=f"states.{sid}.design_bindings",
                            impact="Target residue bound multiple times violates uniqueness invariant.",
                            message=(
                                f"Duplicate binding to state-global residue {global_r} "
                                f"(chain {binding.chain_id!r}, local {local_r}) in state {sid!r}."
                            ),
                        )
                    )
                if fixed_aa_np[global_r] != -1:
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase="representation.project_hard",
                            field=f"states.{sid}.design_bindings",
                            impact="DesignBinding encroaches into fixed protein residue.",
                            message=(
                                f"Target residue {global_r} (chain {binding.chain_id!r}, local {local_r}) "
                                f"in state {sid!r} is fixed (fixed_protein_aa={int(fixed_aa_np[global_r])})."
                            ),
                        )
                    )
                bound_global.add(global_r)
                state_aa[global_r] = var_ids_tuple[var_idx]

        unbound_editable = np.where(state_aa == -1)[0]
        if unbound_editable.size > 0:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="representation.project_hard",
                    field=f"states.{sid}.design_bindings",
                    impact="Editable residue left unbound (dangling -1 sentinel).",
                    message=f"Unbound editable residues in state {sid!r}: {unbound_editable.tolist()}.",
                )
            )

        chain_seqs: dict[str, str] = {}
        lig_digs: dict[str, str] = {}
        for chain in topo_s.chains:
            if chain.kind == "protein":
                assert chain.residue_span is not None
                s0, s1 = chain.residue_span
                chain_seqs[chain.chain_id] = decode_sequence(
                    [int(x) for x in state_aa[s0:s1]],
                    design_space.aa_alphabet,
                )
            else:
                assert chain.ligand_spec is not None
                lig_digs[chain.chain_id] = chain.ligand_spec.verify_digest()
        state_chain_seqs[sid] = chain_seqs
        ligand_digests[sid] = lig_digs

    return DiscreteCandidate(
        var_seqs=var_seqs,
        state_chain_seqs=state_chain_seqs,
        ligand_digests=ligand_digests,
        alphabet_digest=design_space.alphabet_digest,
    )


class SequenceRepresentation(RepresentationProtocol):
    """Reference sequence representation (Logits / Soft / Hard + custom_jvp STE)."""

    def __init__(self, design_space: DesignSpace | None = None) -> None:
        self._design_space = design_space

    def _resolve_space_for_shapes(
        self,
        design_vars: DesignVars,
        hard_decision: HardDecision,
    ) -> DesignSpace:
        if self._design_space is not None:
            return self._design_space
        var_lengths: dict[VarId, int] = {}
        for vid in sorted(design_vars.keys()):
            shape = getattr(design_vars[vid], "shape", None)
            if shape is None or len(shape) != 2 or shape[1] != AF3_NUM_STANDARD_AA:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="representation.apply",
                        field=f"design_vars.{vid}",
                        impact="DesignVars leaf must have shape (L_v, 20).",
                        message=f"design_vars[{vid!r}] has invalid shape {shape!r}.",
                    )
                )
            var_lengths[vid] = int(shape[0])
        if set(var_lengths.keys()) != set(hard_decision.var_hard_aa_ids.keys()):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="representation.apply",
                    field="hard_decision",
                    impact="HardDecision keys disagree with DesignVars.",
                    message=(
                        f"hard_decision keys {sorted(hard_decision.var_hard_aa_ids.keys())} != "
                        f"design_vars keys {sorted(var_lengths.keys())}."
                    ),
                )
            )
        return DesignSpace(
            vars=var_lengths,
            aa_alphabet=AA_ALPHABET_AF3,
            alphabet_digest=AF3_ALPHABET_DIGEST,
        )

    def project_hard(
        self,
        design_vars: DesignVars,
        design_space: DesignSpace,
        state_statics: Mapping[StateId, StateStaticInput],
        topology_maps: Mapping[StateId, StateTopologyMap],
        sched_state: ScheduleState,
        rep_key: Any,
        rng_key_digest: str,
    ) -> HardDecision:
        """Compute unique pre-trace discrete decision ``H_k`` ONCE at logical state point ``k``."""
        del rep_key  # Deterministic projection; shared rep_key accepted for interface parity.
        try:
            validated_vars = validate_design_vars(design_vars, design_space)
        except ValueError as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="representation.project_hard",
                    field="design_vars",
                    impact="Invalid DesignVars for discrete projection.",
                    message=str(exc),
                )
            ) from exc

        for vid, arr in validated_vars.items():
            if not bool(jnp.all(jnp.isfinite(arr))):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.EXECUTION,
                        phase="representation.project_hard",
                        field=f"design_vars.{vid}",
                        impact="Non-finite DesignVars cannot be projected to a discrete candidate.",
                        message=f"design_vars[{vid!r}] contains NaN or Inf.",
                    )
                )

        rep_params = sched_state.rep_params
        first_dtype = next(iter(validated_vars.values())).dtype if validated_vars else jnp.float32
        try:
            bias_map = normalize_aa_bias(rep_params.aa_bias, design_space, first_dtype)
            mask_map = normalize_allowed_aa_mask(rep_params.allowed_aa_mask, design_space)
        except ValueError as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="representation.project_hard",
                    field="rep_params",
                    impact="Invalid aa_bias or allowed_aa_mask specification.",
                    message=str(exc),
                )
            ) from exc

        var_hard_aa_ids: dict[VarId, tuple[int, ...]] = {}
        for vid in sorted(design_space.vars.keys()):
            x = validated_vars[vid]
            b = None if bias_map is None else bias_map[vid].astype(x.dtype)
            m = None if mask_map is None else mask_map[vid]
            _, z = _compute_scaled_logits(
                x,
                alpha=rep_params.alpha,
                temperature=rep_params.temperature,
                bias_placement=rep_params.bias_placement,
                bias=b,
            )
            if rep_params.discrete_projection_mode == "logits_argmax":
                neg_inf = jnp.asarray(-jnp.inf, dtype=x.dtype)
                score = z if m is None else jnp.where(m, z, neg_inf)
                hard_ids = jnp.argmax(score, axis=-1)
            elif rep_params.discrete_projection_mode == "probs_argmax":
                probs = _masked_softmax(z, m)
                neg_one = jnp.asarray(-1.0, dtype=x.dtype)
                score = probs if m is None else jnp.where(m, probs, neg_one)
                hard_ids = jnp.argmax(score, axis=-1)
            else:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONFIG,
                        phase="representation.project_hard",
                        field="discrete_projection_mode",
                        impact="Unknown discrete projection mode.",
                        message=f"Unsupported discrete_projection_mode: {rep_params.discrete_projection_mode!r}.",
                    )
                )
            ids_tuple = tuple(int(v) for v in np.asarray(hard_ids).tolist())
            var_hard_aa_ids[vid] = ids_tuple

        candidate = _materialize_discrete_candidate(
            var_hard_aa_ids,
            design_space,
            state_statics,
            topology_maps,
        )
        return HardDecision(
            step_index=sched_state.step_index,
            var_hard_aa_ids=var_hard_aa_ids,
            discrete_candidate=candidate,
            projection_mode=rep_params.discrete_projection_mode,
            schedule_digest=sched_state.schedule_digest,
            rng_key_digest=rng_key_digest,
        )

    def apply(
        self,
        design_vars: DesignVars,
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        rep_key: Any | None = None,
    ) -> SeqRepresentation:
        """Build differentiable ``SeqRepresentation`` inside trace using unique pre-trace ``H_k``.

        NEVER recomputes ``argmax`` or resamples discrete decisions; preserves exact
        ``param_dtype``; enforces strict exact-primal ``custom_jvp`` STE; owns
        ``msa_query_grad`` / ``profile_grad`` stop-gradient on exported channels.
        """
        del rep_key  # Accepted for deterministic/stochastic parity.
        try:
            hard_decision.verify_digest()
        except ValueError as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="representation.apply",
                    field="hard_decision",
                    impact="HardDecision digest verification failed.",
                    message=str(exc),
                )
            ) from exc

        space = self._resolve_space_for_shapes(design_vars, hard_decision)
        try:
            validated_vars = validate_design_vars(design_vars, space)
        except ValueError as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="representation.apply",
                    field="design_vars",
                    impact="DesignVars disagree with DesignSpace shapes/dtypes.",
                    message=str(exc),
                )
            ) from exc

        rep_params = sched_state.rep_params
        first_dtype = next(iter(validated_vars.values())).dtype if validated_vars else jnp.float32
        try:
            bias_map = normalize_aa_bias(rep_params.aa_bias, space, first_dtype)
            mask_map = normalize_allowed_aa_mask(rep_params.allowed_aa_mask, space)
        except ValueError as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="representation.apply",
                    field="rep_params",
                    impact="Invalid aa_bias or allowed_aa_mask specification.",
                    message=str(exc),
                )
            ) from exc

        continuous_seq: dict[VarId, jax.Array] = {}
        probs_map: dict[VarId, jax.Array] = {}
        pssm_map: dict[VarId, jax.Array] = {}
        hard_oh_map: dict[VarId, jax.Array] = {}
        hard_ids_map: dict[VarId, jax.Array] = {}
        token_seq_map: dict[VarId, jax.Array] = {}
        msa_query_seq_map: dict[VarId, jax.Array] = {}
        profile_seq_map: dict[VarId, jax.Array] = {}

        w_s = float(rep_params.soft_weight)
        w_h = float(rep_params.hard_weight)

        for vid in sorted(space.vars.keys()):
            x = validated_vars[vid]
            dtype = x.dtype
            b = None if bias_map is None else bias_map[vid].astype(dtype)
            m = None if mask_map is None else mask_map[vid]

            ids_tuple = hard_decision.var_hard_aa_ids[vid]
            if len(ids_tuple) != space.vars[vid]:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="representation.apply",
                        field=f"hard_decision.var_hard_aa_ids.{vid}",
                        impact="HardDecision length disagrees with DesignVars.",
                        message=f"Expected length {space.vars[vid]} for {vid!r}, got {len(ids_tuple)}.",
                    )
                )
            hard_ids_arr = jnp.asarray(ids_tuple, dtype=jnp.int32)
            hard_ids_map[vid] = hard_ids_arr

            # 1. Scaled logits U (untempered) and Z (temperature-scaled)
            u, z = _compute_scaled_logits(
                x,
                alpha=rep_params.alpha,
                temperature=rep_params.temperature,
                bias_placement=rep_params.bias_placement,
                bias=b,
            )

            # 2. Compute pssm before temperature scaling and soft probabilities after it.
            pssm = _masked_softmax(u, m)
            probs = _masked_softmax(z, m)
            pssm_map[vid] = pssm
            probs_map[vid] = probs

            # 3. Effective logits X_eff (masked channels zeroed when logits_mask_zero=True)
            if m is not None and rep_params.logits_mask_zero:
                x_eff = jnp.where(m, x, jnp.zeros((), dtype=dtype))
            else:
                x_eff = x

            # 4. Strict exact-primal hard one-hot & STE
            hard_stop = jax.lax.stop_gradient(
                jax.nn.one_hot(hard_ids_arr, AF3_NUM_STANDARD_AA, dtype=dtype)
            )
            if rep_params.ste_backend == "softmax":
                hard_oh = ste_one_hot(probs, hard_ids_arr)
            elif rep_params.ste_backend == "identity":
                hard_oh = ste_one_hot(x_eff, hard_ids_arr)
            elif rep_params.ste_backend == "none":
                hard_oh = hard_stop
            else:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONFIG,
                        phase="representation.apply",
                        field="ste_backend",
                        impact="Unsupported ste_backend.",
                        message=f"ste_backend must be 'softmax', 'identity', or 'none', got {rep_params.ste_backend!r}.",
                    )
                )
            hard_oh_map[vid] = hard_oh

            # 5. Convex blend pseudo = (1 - w_h) * ((1 - w_s) * x_eff + w_s * probs) + w_h * hard_oh
            if w_s == 0.0:
                s_cont = x_eff
            elif w_s == 1.0:
                s_cont = probs
            else:
                ws_arr = jnp.asarray(w_s, dtype=dtype)
                s_cont = (jnp.asarray(1.0, dtype=dtype) - ws_arr) * x_eff + ws_arr * probs

            if w_h == 0.0:
                pseudo = s_cont
            elif w_h == 1.0:
                pseudo = hard_oh
            else:
                wh_arr = jnp.asarray(w_h, dtype=dtype)
                pseudo = (jnp.asarray(1.0, dtype=dtype) - wh_arr) * s_cont + wh_arr * hard_oh
            continuous_seq[vid] = pseudo

            # 6. Per-channel source selection and explicit stop-gradient ownership on exported channels
            sources = {
                "pseudo": pseudo,
                "soft": probs,
                "pssm": pssm,
                "hard_ste": hard_oh,
                "hard_stop": hard_stop,
            }
            token_seq_map[vid] = sources[rep_params.token_seq_source]
            msa_q_raw = sources[rep_params.msa_query_source]
            msa_query_seq_map[vid] = (
                msa_q_raw if rep_params.msa_query_grad else jax.lax.stop_gradient(msa_q_raw)
            )
            prof_raw = sources[rep_params.profile_source]
            profile_seq_map[vid] = (
                prof_raw if rep_params.profile_grad else jax.lax.stop_gradient(prof_raw)
            )

        diff_decl = _build_active_diff_declaration(rep_params)
        return SeqRepresentation(
            mode=rep_params.mode,
            continuous_seq=continuous_seq,
            probs=probs_map,
            pssm=pssm_map,
            hard_one_hot=hard_oh_map,
            hard_aa_ids=hard_ids_map,
            token_seq=token_seq_map,
            msa_query_seq=msa_query_seq_map,
            profile_seq=profile_seq_map,
            diff_declaration=diff_decl,
        )

    def _apply_traced_numeric(
        self,
        validated_vars: Mapping[VarId, jax.Array],
        hard_ids_map: Mapping[VarId, jax.Array],
        *,
        alpha_arr: jax.Array,
        temp_arr: jax.Array,
        ws_arr: jax.Array,
        wh_arr: jax.Array,
        ws_mode: int,
        wh_mode: int,
        bias_map: Mapping[VarId, jax.Array] | None,
        mask_map: Mapping[VarId, jax.Array] | None,
        rep_params: SeqRepresentationParams,
    ) -> SeqRepresentation:
        """Exact trace-safe equivalent of ``apply()`` accepting dynamic step scalars as JAX arrays."""
        continuous_seq: dict[VarId, jax.Array] = {}
        probs_map: dict[VarId, jax.Array] = {}
        pssm_map: dict[VarId, jax.Array] = {}
        hard_oh_map: dict[VarId, jax.Array] = {}
        hard_ids_out: dict[VarId, jax.Array] = {}
        token_seq_map: dict[VarId, jax.Array] = {}
        msa_query_seq_map: dict[VarId, jax.Array] = {}
        profile_seq_map: dict[VarId, jax.Array] = {}

        for vid in sorted(validated_vars.keys()):
            x = validated_vars[vid]
            dtype = x.dtype
            b = None if bias_map is None else bias_map[vid].astype(dtype)
            m = None if mask_map is None else mask_map[vid]
            hard_ids_arr = hard_ids_map[vid]
            hard_ids_out[vid] = hard_ids_arr

            u, z = _compute_scaled_logits(
                x,
                alpha=alpha_arr,  # type: ignore[arg-type]
                temperature=temp_arr,  # type: ignore[arg-type]
                bias_placement=rep_params.bias_placement,
                bias=b,
            )
            pssm = _masked_softmax(u, m)
            probs = _masked_softmax(z, m)
            pssm_map[vid] = pssm
            probs_map[vid] = probs

            if m is not None and rep_params.logits_mask_zero:
                x_eff = jnp.where(m, x, jnp.zeros((), dtype=dtype))
            else:
                x_eff = x

            hard_stop = jax.lax.stop_gradient(
                jax.nn.one_hot(hard_ids_arr, AF3_NUM_STANDARD_AA, dtype=dtype)
            )
            if rep_params.ste_backend == "softmax":
                hard_oh = ste_one_hot(probs, hard_ids_arr)
            elif rep_params.ste_backend == "identity":
                hard_oh = ste_one_hot(x_eff, hard_ids_arr)
            elif rep_params.ste_backend == "none":
                hard_oh = hard_stop
            else:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONFIG,
                        phase="representation.apply",
                        field="ste_backend",
                        impact="Unsupported ste_backend.",
                        message=f"ste_backend must be 'softmax', 'identity', or 'none', got {rep_params.ste_backend!r}.",
                    )
                )
            hard_oh_map[vid] = hard_oh

            if ws_mode == 0:
                s_cont = x_eff
            elif ws_mode == 1:
                s_cont = probs
            else:
                ws_d = ws_arr.astype(dtype)
                s_cont = (jnp.asarray(1.0, dtype=dtype) - ws_d) * x_eff + ws_d * probs

            if wh_mode == 0:
                pseudo = s_cont
            elif wh_mode == 1:
                pseudo = hard_oh
            else:
                wh_d = wh_arr.astype(dtype)
                pseudo = (jnp.asarray(1.0, dtype=dtype) - wh_d) * s_cont + wh_d * hard_oh
            continuous_seq[vid] = pseudo

            sources = {
                "pseudo": pseudo,
                "soft": probs,
                "pssm": pssm,
                "hard_ste": hard_oh,
                "hard_stop": hard_stop,
            }
            token_seq_map[vid] = sources[rep_params.token_seq_source]
            msa_q_raw = sources[rep_params.msa_query_source]
            msa_query_seq_map[vid] = (
                msa_q_raw if rep_params.msa_query_grad else jax.lax.stop_gradient(msa_q_raw)
            )
            prof_raw = sources[rep_params.profile_source]
            profile_seq_map[vid] = (
                prof_raw if rep_params.profile_grad else jax.lax.stop_gradient(prof_raw)
            )

        diff_decl = _build_active_diff_declaration(rep_params)
        return SeqRepresentation(
            mode=rep_params.mode,
            continuous_seq=continuous_seq,
            probs=probs_map,
            pssm=pssm_map,
            hard_one_hot=hard_oh_map,
            hard_aa_ids=hard_ids_out,
            token_seq=token_seq_map,
            msa_query_seq=msa_query_seq_map,
            profile_seq=profile_seq_map,
            diff_declaration=diff_decl,
        )


# ---------------------------------------------------------------------------
# Reference-compatible SeqRepresentationParams presets (frozen commits cited)
# ---------------------------------------------------------------------------

def colabdesign_rep_params(
    *,
    mode: SeqRepMode = "soft",
    alpha: float = 2.0,
    temperature: float = 1.0,
    soft_weight: float = 1.0,
    hard_weight: float = 0.0,
    pssm_hard: bool = False,
    aa_bias: FloatArray | Mapping[VarId, FloatArray] | None = None,
    allowed_aa_mask: Mapping[VarId, BoolArray] | None = None,
) -> SeqRepresentationParams:
    """Representation preset matching ``ColabDesign@8fd167d`` (``shared/model.py:194-223``, ``af/model.py:158-167``)."""
    return SeqRepresentationParams(
        mode=mode,
        alpha=alpha,
        temperature=temperature,
        soft_weight=soft_weight,
        hard_weight=hard_weight,
        bias_placement="pre_temp",
        discrete_projection_mode="probs_argmax",
        ste_backend="softmax",
        logits_mask_zero=True,
        token_seq_source="pseudo",
        msa_query_source="pseudo",
        profile_source="hard_ste" if pssm_hard else "pseudo",
        msa_query_grad=True,
        profile_grad=True,
        aa_bias=aa_bias,
        allowed_aa_mask=allowed_aa_mask,
    )


def bindcraft2_rep_params(
    *,
    mode: SeqRepMode = "soft",
    alpha: float = 2.0,
    temperature: float = 1.0,
    soft_weight: float = 1.0,
    hard_weight: float = 0.0,
    aa_bias: FloatArray | Mapping[VarId, FloatArray] | None = None,
    allowed_aa_mask: Mapping[VarId, BoolArray] | None = None,
) -> SeqRepresentationParams:
    """Representation preset matching ``BindCraft2@b972681`` (``sequence_optimization.py:38-52``, ``af2.py:98-103,191``)."""
    return SeqRepresentationParams(
        mode=mode,
        alpha=alpha,
        temperature=temperature,
        soft_weight=soft_weight,
        hard_weight=hard_weight,
        bias_placement="post_temp",
        discrete_projection_mode="probs_argmax",
        ste_backend="softmax",
        logits_mask_zero=True,
        token_seq_source="pseudo",
        msa_query_source="pseudo",
        profile_source="hard_ste",
        msa_query_grad=True,
        profile_grad=True,
        aa_bias=aa_bias,
        allowed_aa_mask=allowed_aa_mask,
    )


def switchcraft_rep_params(
    *,
    mode: SeqRepMode = "soft",
    alpha: float = 2.0,
    temperature: float = 1.0,
    soft_weight: float = 1.0,
    hard_weight: float = 0.0,
    aa_bias: FloatArray | Mapping[VarId, FloatArray] | None = None,
    allowed_aa_mask: Mapping[VarId, BoolArray] | None = None,
) -> SeqRepresentationParams:
    """Representation preset matching ``switchcraft@67ffc0d`` (``designer.py:229-270``)."""
    return SeqRepresentationParams(
        mode=mode,
        alpha=alpha,
        temperature=temperature,
        soft_weight=soft_weight,
        hard_weight=hard_weight,
        bias_placement="pre_temp",
        discrete_projection_mode="probs_argmax",
        ste_backend="softmax",
        logits_mask_zero=True,
        token_seq_source="pseudo",
        msa_query_source="pseudo",
        profile_source="pseudo",
        msa_query_grad=False,
        profile_grad=False,
        aa_bias=aa_bias,
        allowed_aa_mask=allowed_aa_mask,
    )
