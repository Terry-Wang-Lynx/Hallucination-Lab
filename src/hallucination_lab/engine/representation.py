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

from functools import partial
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from hallucination_lab.contracts import (
    BiasPlacement,
    DesignSpace,
    DesignVars,
    DiffDeclaration,
    DiscreteCandidate,
    ErrorCode,
    HardDecision,
    RepresentationProtocol,
    ScheduleState,
    SeqChannelSource,
    SeqRepresentation,
    SeqRepresentationParams,
    StateId,
    StateStaticInput,
    StateTopologyMap,
    VarId,
)
from hallucination_lab.contracts.base import make_error
from hallucination_lab.engine.alphabet import (
    AA_ALPHABET_AF3,
    AF3_ALPHABET_DIGEST,
    AF3_NUM_STANDARD_AA,
    decode_sequence,
)
from hallucination_lab.engine.pytree import (
    normalize_aa_bias,
    normalize_allowed_aa_mask,
    validate_design_vars,
)

_projection_error = partial(make_error, ErrorCode.CONTRACT, "representation.project_hard")
_representation_error = partial(make_error, ErrorCode.CONTRACT, "representation.apply")


def _masked_softmax(logits: jax.Array, mask: jax.Array | None) -> jax.Array:
    """Numerically safe masked softmax with exact 0.0 probs and exact 0.0 grads on False entries.

    Never passes ``-inf`` into ``exp`` or ``sub``, preventing ``0 * inf = NaN`` in VJP/JVP.
    """
    if mask is None:
        return jax.nn.softmax(logits, axis=-1)
    neg_inf = jnp.asarray(-jnp.inf, dtype=logits.dtype)
    row_max = jax.lax.stop_gradient(jnp.max(jnp.where(mask, logits, neg_inf), axis=-1, keepdims=True))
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
    alpha: float | jax.Array,
    temperature: float | jax.Array,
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
        raise make_error(
            ErrorCode.CONFIG,
            "representation",
            "bias_placement",
            f"bias_placement must be 'pre_temp' or 'post_temp', got {bias_placement!r}.",
            impact="Unsupported bias_placement mode.",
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
            raise _projection_error(
                f"var_hard_aa_ids.{var_id}",
                f"Expected length {design_space.vars[var_id]} for {var_id!r}, got {len(ids)}.",
                impact="Projected hard sequence length disagrees with DesignSpace.",
            )
        var_seqs[var_id] = decode_sequence(ids, design_space.aa_alphabet)

    state_chain_seqs: dict[StateId, dict[str, str]] = {}
    ligand_digests: dict[StateId, dict[str, str]] = {}

    for sid, topology in topology_maps.items():
        # The input layer has validated chain spans and source indices.
        state_aa = np.asarray(state_statics[sid].fixed_protein_aa, dtype=np.int64).copy()
        starts = {c.chain_id: c.residue_span[0] for c in topology.chains if c.kind == "protein"}
        for binding in topology.design_bindings:
            start = starts[binding.chain_id]
            ids = var_hard_aa_ids[binding.var_id]
            for index, local in zip(binding.var_indices, binding.residue_indices, strict=True):
                pos = start + local
                if state_aa[pos] != -1:
                    raise _projection_error(sid, f"Duplicate or fixed residue {pos}.")
                state_aa[pos] = ids[index]
        if np.any(state_aa < 0):
            raise _projection_error(sid, "Unbound editable residues.")
        state_chain_seqs[sid] = {
            c.chain_id: decode_sequence(state_aa[slice(*c.residue_span)].tolist(), design_space.aa_alphabet)
            for c in topology.chains
            if c.kind == "protein"
        }
        ligand_digests[sid] = {
            c.chain_id: c.ligand_spec.ligand_digest for c in topology.chains if c.kind == "ligand"
        }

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
                raise _representation_error(
                    f"design_vars.{vid}",
                    f"design_vars[{vid!r}] has invalid shape {shape!r}.",
                    impact="DesignVars leaf must have shape (L_v, 20).",
                )
            var_lengths[vid] = int(shape[0])
        if set(var_lengths.keys()) != set(hard_decision.var_hard_aa_ids.keys()):
            raise _representation_error(
                "hard_decision",
                (
                    f"hard_decision keys {sorted(hard_decision.var_hard_aa_ids.keys())} != "
                    f"design_vars keys {sorted(var_lengths.keys())}."
                ),
                impact="HardDecision keys disagree with DesignVars.",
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
    ) -> HardDecision:
        """Compute unique pre-trace discrete decision ``H_k`` ONCE at logical state point ``k``."""
        del rep_key  # Deterministic projection; shared rep_key accepted for interface parity.
        try:
            validated_vars = validate_design_vars(design_vars, design_space)
        except ValueError as exc:
            raise _projection_error(
                "design_vars",
                str(exc),
                impact="Invalid DesignVars for discrete projection.",
            ) from exc

        rep_params = sched_state.rep_params
        first_dtype = next(iter(validated_vars.values())).dtype if validated_vars else jnp.float32
        try:
            bias_map = normalize_aa_bias(rep_params.aa_bias, design_space, first_dtype)
            mask_map = normalize_allowed_aa_mask(rep_params.allowed_aa_mask, design_space)
        except ValueError as exc:
            raise _projection_error(
                "rep_params",
                str(exc),
                impact="Invalid aa_bias or allowed_aa_mask specification.",
            ) from exc

        var_hard_aa_ids: dict[VarId, tuple[int, ...]] = {}
        for vid in sorted(design_space.vars.keys()):
            x = validated_vars[vid]
            b = None if bias_map is None else bias_map[vid].astype(x.dtype)
            m = None if mask_map is None else mask_map[vid]
            u, z = _compute_scaled_logits(
                x,
                alpha=rep_params.alpha,
                temperature=rep_params.temperature,
                bias_placement=rep_params.bias_placement,
                bias=b,
            )
            # If all allowed logits overflow to -inf, argmax can break the
            # tie in favor of a forbidden entry. Validate before masking.
            finite = jnp.isfinite(u) & jnp.isfinite(z)
            if m is not None:
                finite = finite | ~m
            if not bool(jnp.all(jnp.isfinite(x) & finite)):
                raise make_error(
                    ErrorCode.EXECUTION,
                    "representation.project_hard",
                    f"design_vars.{vid}",
                    f"design_vars[{vid!r}] or its allowed scaled logits contain NaN or Inf.",
                    impact="Non-finite values cannot be projected to a discrete candidate.",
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
                raise make_error(
                    ErrorCode.CONFIG,
                    "representation.project_hard",
                    "discrete_projection_mode",
                    f"Unsupported discrete_projection_mode: {rep_params.discrete_projection_mode!r}.",
                    impact="Unknown discrete projection mode.",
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
        space = self._resolve_space_for_shapes(design_vars, hard_decision)
        try:
            validated_vars = validate_design_vars(design_vars, space)
        except ValueError as exc:
            raise _representation_error(
                "design_vars",
                str(exc),
                impact="DesignVars disagree with DesignSpace shapes/dtypes.",
            ) from exc

        rep_params = sched_state.rep_params
        first_dtype = next(iter(validated_vars.values())).dtype if validated_vars else jnp.float32
        try:
            bias_map = normalize_aa_bias(rep_params.aa_bias, space, first_dtype)
            mask_map = normalize_allowed_aa_mask(rep_params.allowed_aa_mask, space)
        except ValueError as exc:
            raise _representation_error(
                "rep_params",
                str(exc),
                impact="Invalid aa_bias or allowed_aa_mask specification.",
            ) from exc

        hard_ids_map: dict[VarId, jax.Array] = {}
        for vid in sorted(space.vars):
            ids_tuple = hard_decision.var_hard_aa_ids[vid]
            if len(ids_tuple) != space.vars[vid]:
                raise _representation_error(
                    f"hard_decision.var_hard_aa_ids.{vid}",
                    f"Expected length {space.vars[vid]} for {vid!r}, got {len(ids_tuple)}.",
                    impact="HardDecision length disagrees with DesignVars.",
                )
            hard_ids_map[vid] = jnp.asarray(ids_tuple, dtype=jnp.int32)

        return self._apply_traced_numeric(
            validated_vars,
            hard_ids_map,
            alpha_arr=rep_params.alpha,
            temp_arr=rep_params.temperature,
            ws_arr=rep_params.soft_weight,
            wh_arr=rep_params.hard_weight,
            bias_map=bias_map,
            mask_map=mask_map,
            rep_params=rep_params,
        )

    def _apply_traced_numeric(
        self,
        validated_vars: Mapping[VarId, jax.Array],
        hard_ids_map: Mapping[VarId, jax.Array],
        *,
        alpha_arr: float | jax.Array,
        temp_arr: float | jax.Array,
        ws_arr: float | jax.Array,
        wh_arr: float | jax.Array,
        bias_map: Mapping[VarId, jax.Array] | None,
        mask_map: Mapping[VarId, jax.Array] | None,
        rep_params: SeqRepresentationParams,
    ) -> SeqRepresentation:
        """Shared eager and JIT formulas. The JIT cache key distinguishes
        zero, interior and unit weights. Only interior values vary inside
        a compiled branch, so they must come from the dynamic arguments.
        """
        continuous_seq: dict[VarId, jax.Array] = {}
        probs_map: dict[VarId, jax.Array] = {}
        pssm_map: dict[VarId, jax.Array] = {}
        hard_oh_map: dict[VarId, jax.Array] = {}
        token_seq_map: dict[VarId, jax.Array] = {}
        msa_query_seq_map: dict[VarId, jax.Array] = {}
        profile_seq_map: dict[VarId, jax.Array] = {}

        for vid in sorted(validated_vars.keys()):
            x = validated_vars[vid]
            dtype = x.dtype
            b = None if bias_map is None else bias_map[vid].astype(dtype)
            m = None if mask_map is None else mask_map[vid]
            hard_ids_arr = hard_ids_map[vid]

            u, z = _compute_scaled_logits(
                x,
                alpha=alpha_arr,
                temperature=temp_arr,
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
                raise make_error(
                    ErrorCode.CONFIG,
                    "representation.apply",
                    "ste_backend",
                    f"ste_backend must be 'softmax', 'identity', or 'none', got {rep_params.ste_backend!r}.",
                    impact="Unsupported ste_backend.",
                )
            hard_oh_map[vid] = hard_oh

            if rep_params.soft_weight == 0.0:
                s_cont = x_eff
            elif rep_params.soft_weight == 1.0:
                s_cont = probs
            else:
                ws_d = jnp.asarray(ws_arr, dtype=dtype)
                s_cont = (jnp.asarray(1.0, dtype=dtype) - ws_d) * x_eff + ws_d * probs

            if rep_params.hard_weight == 0.0:
                pseudo = s_cont
            elif rep_params.hard_weight == 1.0:
                pseudo = hard_oh
            else:
                wh_d = jnp.asarray(wh_arr, dtype=dtype)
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
            profile_seq_map[vid] = prof_raw if rep_params.profile_grad else jax.lax.stop_gradient(prof_raw)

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


# Reference-compatible SeqRepresentationParams presets (frozen commits cited)
