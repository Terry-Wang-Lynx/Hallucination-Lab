"""Run sequence updates and evaluate the discrete candidate at each step.

Start at run_loop. Each LoopState holds design variables V, optimizer
state O, schedule S, random keys K and a discrete decision H. At step t,
derive K from the seed and t. Project H once and reuse it for evaluation,
feature preparation and the next update. Resuming restores that decision.

BackwardEngine.value_and_grad computes the optimization loss and gradients.
The optimizer updates V and O, then the schedule advances. A separate call
to evaluate_hard_candidate scores the new discrete candidate for ranking.
With N updates there are N + 1 evaluations, including the initial one.
The hooks receive each evaluation before processing checkpoint or stop
requests. With fixed evaluation keys, a cache hit can reuse the score,
but the new commit always has its own position in the history.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from hallucination_lab.contracts import (
    ACCELERATED_COMPUTE_BACKENDS,
    AF3AdapterProtocol,
    AtomicFeatureMode,
    CUDA_IMPLEMENTATIONS,
    BackwardProtocol,
    CandidateEval,
    DesignGrads,
    DesignSpace,
    DesignVars,
    Diagnostic,
    DiffDeclaration,
    DiscreteCandidate,
    DistogramOutput,
    ErrorCode,
    EvalProtocol,
    FeatureStrategyProtocol,
    GradRecord,
    HallucinationLabError,
    HardDecision,
    HardEvalDedupCache,
    HardEvalPayload,
    LoopHooksProtocol,
    LoopState,
    LossMetadata,
    LossProtocol,
    ModelIdentityFeatures,
    MsaSamplingMode,
    MultistateBinderProtocol,
    MultistateVjpMode,
    OptimizerProtocol,
    OptimizerState,
    PrecisionPolicy,
    PreparedProblem,
    RepresentationProtocol,
    RunStatus,
    SCHEMA_VERSION,
    ScheduleProtocol,
    ScheduleState,
    SeqRepresentation,
    StateForwardOutput,
    StateId,
    StateLossView,
    StateStaticInput,
    StateTopologyMap,
    StepAtomMap,
    StepObs,
    VarId,
    canonical_typed_json_equal,
    is_better_candidate,
    resolve_adapter_cuda_grad_precision,
    resolve_eval_seed,
    sha256_canonical_json,
    validate_candidate_eval,
    validate_resume_parent_history,
    verify_candidate_integrity,
    verify_eval_protocol_integrity,
)
from hallucination_lab.engine.adapter_checks import (
    validate_adapter_msa_sampling,
    validate_adapter_precision_policy,
    validate_forward_precision_policy,
)
from hallucination_lab.engine.alphabet import AF3_NUM_STANDARD_AA, encode_sequence
from hallucination_lab.engine.features import make_step_masks
from hallucination_lab.engine.loss import (
    build_pure_hard_loss_input,
    compute_loss,
    extract_host_loss_scalars,
    validate_loss_protocol,
)
from hallucination_lab.engine.multistate import resolve_state_binding_indices
from hallucination_lab.engine.optimizer import (
    checked_optimizer_step,
    validate_optimizer_protocol,
)
from hallucination_lab.engine.pytree import (
    dtype_from_name,
    is_pytree_finite,
    pack_forward_output,
    validate_design_vars,
)
from hallucination_lab.engine.schedule import (
    get_schedule_spec_digest,
    validate_resumed_schedule_state,
    verify_schedule_state_digest,
)


# ---------------------------------------------------------------------------
# Functional deterministic PRNG derivation (pure function of root_seed & k)
# ---------------------------------------------------------------------------

_PRNG_DERIVATION_TAG = "sha256_prng_v1"


def _require_int_seed(name: str, value: Any, *, phase: str = "engine.rng") -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONFIG,
                phase=phase,
                field=name,
                impact="Deterministic PRNG requires an explicit integer seed.",
                message=f"{name} must be an int (not bool), got {value!r}.",
            )
        )
    return int(value)


def _derive_u32_seed(domain: str, *parts: int | str) -> int:
    """Derive a deterministic unsigned 32-bit seed via SHA-256."""
    payload = "|".join([domain, *(str(p) for p in parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big", signed=False)


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepRngBundle:
    """Non-overlapping PRNG keys ``K_k`` for logical state point ``k``."""

    root_seed: int
    step_index: int
    rep_key: jax.Array
    rep_key_digest: str
    model_keys: Mapping[StateId, jax.Array]
    opt_key: jax.Array
    rng_state: Mapping[str, Any]


@dataclasses.dataclass(frozen=True, kw_only=True)
class EvalRngBundle:
    """Deterministic PRNG keys and provenance identity for pure-hard evaluation."""

    eval_seed: int
    eval_rng_identity: str
    model_keys: Mapping[StateId, jax.Array]


def derive_step_rng_bundle(
    root_seed: int,
    step_index: int,
    state_ids: Sequence[StateId],
) -> StepRngBundle:
    """Purely derive non-overlapping ``(rep_key, model_keys[s], opt_key)`` for ``(root_seed, k)``.

    Uses ``jax.random.PRNGKey`` for full compatibility with Haiku 0.0.16 / AF3 b2f3d45.
    ``rng_state`` is strictly JSON-serializable host metadata (no JAX arrays).
    """
    seed_i = _require_int_seed("root_seed", root_seed)
    if not isinstance(step_index, int) or isinstance(step_index, bool) or step_index < 0:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="engine.rng",
                field="step_index",
                impact="Logical step index must be >= 0.",
                message=f"step_index must be int >= 0, got {step_index!r}.",
            )
        )
    rep_u32 = _derive_u32_seed("rep_v1", seed_i, step_index)
    opt_u32 = _derive_u32_seed("opt_v1", seed_i, step_index)
    rep_key_digest = sha256_canonical_json({
        "derivation": _PRNG_DERIVATION_TAG,
        "domain": "rep_v1",
        "root_seed": seed_i,
        "step_index": step_index,
        "seed_u32": rep_u32,
    })
    model_keys = {
        sid: jax.random.PRNGKey(_derive_u32_seed("model_v1", seed_i, step_index, sid))
        for sid in sorted(state_ids)
    }
    rng_state = MappingProxyType({
        "version": SCHEMA_VERSION,
        "derivation": _PRNG_DERIVATION_TAG,
        "root_seed": seed_i,
        "step_index": step_index,
        "rep_key_digest": rep_key_digest,
    })
    return StepRngBundle(
        root_seed=seed_i,
        step_index=step_index,
        rep_key=jax.random.PRNGKey(rep_u32),
        rep_key_digest=rep_key_digest,
        model_keys=MappingProxyType(model_keys),
        opt_key=jax.random.PRNGKey(opt_u32),
        rng_state=rng_state,
    )


def derive_eval_rng_bundle(
    eval_seed: int,
    eval_protocol: EvalProtocol,
    state_ids: Sequence[StateId],
    *,
    commit_seq: int,
) -> EvalRngBundle:
    """Derive deterministic evaluation keys honoring ``EvalProtocol.eval_rng_policy``.

    - ``"fixed"``: independent of ``commit_seq`` (allows payload-only dedup cache).
    - ``"per_step"``: varies with ``commit_seq`` (cross-step cache strictly forbidden).
    """
    seed_i = _require_int_seed("eval_seed", eval_seed, phase="engine.eval.rng")
    if not isinstance(commit_seq, int) or isinstance(commit_seq, bool) or commit_seq < 0:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="engine.eval.rng",
                field="commit_seq",
                impact="Invalid commit sequence number for evaluation RNG.",
                message=f"commit_seq must be int >= 0, got {commit_seq!r}.",
            )
        )
    proto_digest = verify_eval_protocol_integrity(eval_protocol, phase="engine.eval.rng")
    if eval_protocol.eval_rng_policy == "fixed":
        eval_rng_identity = sha256_canonical_json({
            "derivation": _PRNG_DERIVATION_TAG,
            "policy": "fixed",
            "eval_seed": seed_i,
            "eval_protocol_digest": proto_digest,
        })
        model_keys = {
            sid: jax.random.PRNGKey(_derive_u32_seed("eval_fixed_v1", seed_i, proto_digest, sid))
            for sid in sorted(state_ids)
        }
    elif eval_protocol.eval_rng_policy == "per_step":
        eval_rng_identity = sha256_canonical_json({
            "derivation": _PRNG_DERIVATION_TAG,
            "policy": "per_step",
            "eval_seed": seed_i,
            "eval_protocol_digest": proto_digest,
            "commit_seq": commit_seq,
        })
        model_keys = {
            sid: jax.random.PRNGKey(
                _derive_u32_seed("eval_per_step_v1", seed_i, proto_digest, commit_seq, sid)
            )
            for sid in sorted(state_ids)
        }
    else:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONFIG,
                phase="engine.eval.rng",
                field="eval_rng_policy",
                impact="Unsupported evaluation RNG policy.",
                message=f"Unsupported eval_rng_policy: {eval_protocol.eval_rng_policy!r}.",
            )
        )
    return EvalRngBundle(
        eval_seed=seed_i,
        eval_rng_identity=eval_rng_identity,
        model_keys=MappingProxyType(model_keys),
    )


# Backwards-compatible names for the shared payload cache and comparator.
CoreHardEvalPayload = HardEvalPayload
CoreHardEvalCache = HardEvalDedupCache
is_better_candidate_eval = is_better_candidate


# ---------------------------------------------------------------------------
# Engine-specific validation, integrity, and host-detachment helpers
# ---------------------------------------------------------------------------

def _verify_hard_decision(hard_decision: HardDecision, *, phase: str) -> str:
    if not isinstance(hard_decision, HardDecision):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="hard_decision",
                impact="Invalid HardDecision object.",
                message=f"Expected HardDecision, got {type(hard_decision).__name__}.",
            )
        )
    try:
        return hard_decision.verify_digest()
    except ValueError as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="hard_decision.decision_digest",
                impact="HardDecision digest verification failed.",
                message=str(exc),
            )
        ) from exc


def validate_opt_loss_for_optimization(
    opt_loss_fn: LossProtocol,
    *,
    phase: str = "engine.init",
) -> LossMetadata:
    """Require an optimization loss whose scalar is minimized.

    To maximize F, supply a loss that returns -F and declares its own
    identity, parameters and terms. The independent evaluation loss can
    return F and rank higher scores first. A custom optimizer receives
    the raw gradient and chooses its own update rule.
    """
    meta = validate_loss_protocol(opt_loss_fn)
    if meta.direction != "minimize":
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="opt_loss_fn.metadata.direction",
                impact="The optimizer receives the gradient of total_loss without a sign change.",
                message=(
                    f"opt_loss_fn.metadata.direction must be 'minimize', got {meta.direction!r}. "
                    "To maximize an objective F, return -F as an explicit optimization loss "
                    "wrapper marked direction='minimize' (with explicit identity/params/terms); "
                    "pure-hard eval_loss_fn / EvalProtocol may independently return F with "
                    "direction='maximize'."
                ),
            )
        )
    return meta


def validate_eval_loss_matches_protocol(
    eval_loss_fn: LossProtocol,
    eval_protocol: EvalProtocol,
    *,
    phase: str = "engine.eval.contract",
) -> LossMetadata:
    """Verify ``eval_loss_fn.metadata`` strictly matches frozen ``EvalProtocol``."""
    meta = validate_loss_protocol(eval_loss_fn)
    verify_eval_protocol_integrity(eval_protocol, phase=phase)
    mismatches: list[str] = []
    if meta.loss_id != eval_protocol.loss_id:
        mismatches.append(f"loss_id={meta.loss_id!r} != {eval_protocol.loss_id!r}")
    if meta.loss_version != eval_protocol.loss_version:
        mismatches.append(f"loss_version={meta.loss_version!r} != {eval_protocol.loss_version!r}")
    if meta.direction != eval_protocol.eval_direction:
        mismatches.append(f"direction={meta.direction!r} != {eval_protocol.eval_direction!r}")
    if meta.comparability_scope != eval_protocol.comparability_scope:
        mismatches.append(
            f"comparability_scope={meta.comparability_scope!r} != {eval_protocol.comparability_scope!r}"
        )
    if not canonical_typed_json_equal(meta.params, eval_protocol.loss_params):
        mismatches.append("loss_params mismatch")
    if mismatches:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="eval_loss_fn",
                impact="Evaluation loss does not match frozen EvalProtocol.",
                message="eval_loss_fn disagrees with EvalProtocol: " + "; ".join(mismatches),
            )
        )
    return meta


def validate_discrete_candidate_against_problem(
    candidate: DiscreteCandidate,
    prepared: PreparedProblem,
    *,
    phase: str = "engine.candidate",
) -> None:
    """Verify candidate alphabet, variable lengths, bindings, fixed residues, and ligands."""
    verify_candidate_integrity(candidate, phase=phase)
    try:
        prepared.design_space.verify_digest()
    except ValueError as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="design_space.space_digest",
                impact="DesignSpace digest verification failed.",
                message=str(exc),
            )
        ) from exc

    space = prepared.design_space
    if candidate.alphabet_digest != space.alphabet_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="candidate.alphabet_digest",
                impact="Candidate alphabet disagrees with PreparedProblem design space.",
                message=(
                    f"alphabet_digest mismatch: {candidate.alphabet_digest!r} != "
                    f"{space.alphabet_digest!r}."
                ),
            )
        )

    expected_vars = set(space.vars.keys())
    actual_vars = set(candidate.var_seqs.keys())
    if actual_vars != expected_vars:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="candidate.var_seqs",
                impact="Candidate design variable keys disagree with DesignSpace.",
                message=f"var_seqs keys {sorted(actual_vars)} != {sorted(expected_vars)}.",
            )
        )
    valid_letters = set(space.aa_alphabet)
    for vid, length in space.vars.items():
        seq = candidate.var_seqs[vid]
        if len(seq) != length:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field=f"candidate.var_seqs.{vid}",
                    impact="Candidate variable sequence length disagrees with DesignSpace.",
                    message=f"var_seqs[{vid!r}] length {len(seq)} != {length}.",
                )
            )
        invalid = sorted(set(seq) - valid_letters)
        if invalid:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field=f"candidate.var_seqs.{vid}",
                    impact="Candidate variable sequence contains non-alphabet characters.",
                    message=f"var_seqs[{vid!r}] contains invalid amino acids {invalid}.",
                )
            )

    expected_states = set(prepared.topology_maps.keys())
    if set(candidate.state_chain_seqs.keys()) != expected_states:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="candidate.state_chain_seqs",
                impact="Candidate state keys disagree with PreparedProblem.",
                message=(
                    f"state_chain_seqs keys {sorted(candidate.state_chain_seqs.keys())} != "
                    f"{sorted(expected_states)}."
                ),
            )
        )

    aa_alphabet = space.aa_alphabet
    for sid in sorted(expected_states):
        topo = prepared.topology_maps[sid]
        static_s = prepared.state_statics[sid]
        masks_s = prepared.static_masks[sid]
        fixed_mask = np.asarray(masks_s.fixed_residue_mask, dtype=bool)
        fixed_aa = np.asarray(static_s.fixed_protein_aa, dtype=np.int64)

        state_seqs = candidate.state_chain_seqs[sid]
        state_ligs = candidate.ligand_digests.get(sid, {})
        protein_chains = [c for c in topo.chains if c.kind == "protein"]
        ligand_chains = [c for c in topo.chains if c.kind == "ligand"]

        expected_protein_ids = {c.chain_id for c in protein_chains}
        if set(state_seqs.keys()) != expected_protein_ids:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field=f"candidate.state_chain_seqs.{sid}",
                    impact="Candidate protein chain keys disagree with StateTopologyMap.",
                    message=(
                        f"state {sid!r} protein chains {sorted(state_seqs.keys())} != "
                        f"{sorted(expected_protein_ids)}."
                    ),
                )
            )

        global_chars: list[str] = [""] * topo.num_residues
        for chain in protein_chains:
            assert chain.residue_span is not None
            start, end = chain.residue_span
            seq = state_seqs[chain.chain_id]
            if len(seq) != end - start:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase=phase,
                        field=f"candidate.state_chain_seqs.{sid}.{chain.chain_id}",
                        impact="Candidate chain length disagrees with ChainSpec.residue_span.",
                        message=(
                            f"state {sid!r} chain {chain.chain_id!r} length {len(seq)} != "
                            f"{end - start}."
                        ),
                    )
                )
            invalid = sorted(set(seq) - valid_letters)
            if invalid:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase=phase,
                        field=f"candidate.state_chain_seqs.{sid}.{chain.chain_id}",
                        impact="Candidate chain contains characters outside aa_alphabet.",
                        message=f"Invalid characters {invalid} in {sid}/{chain.chain_id}.",
                    )
                )
            for offset, ch in enumerate(seq):
                global_chars[start + offset] = ch

        for r_idx in range(topo.num_residues):
            if fixed_mask[r_idx]:
                expected_ch = aa_alphabet[int(fixed_aa[r_idx])]
                if global_chars[r_idx] != expected_ch:
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase=phase,
                            field=f"candidate.state_chain_seqs.{sid}",
                            impact="Fixed protein residue was altered in DiscreteCandidate.",
                            message=(
                                f"Fixed residue drift in state {sid!r} at global residue {r_idx}: "
                                f"got {global_chars[r_idx]!r}, expected {expected_ch!r}."
                            ),
                        )
                    )

        resolved = resolve_state_binding_indices(topo, masks_s, static_s, space.vars)
        for vid, var_idxs, global_idxs in resolved:
            vseq = candidate.var_seqs[vid]
            for v_i, g_i in zip(var_idxs.tolist(), global_idxs.tolist()):
                if global_chars[g_i] != vseq[v_i]:
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase=phase,
                            field=f"candidate.state_chain_seqs.{sid}",
                            impact="Editable residue in state_chain_seqs disagrees with bound var_seqs.",
                            message=(
                                f"Binding mismatch in state {sid!r} at global residue {g_i}: "
                                f"chain has {global_chars[g_i]!r}, var {vid!r}[{v_i}] has {vseq[v_i]!r}."
                            ),
                        )
                    )

        expected_lig_ids = {c.chain_id for c in ligand_chains}
        if set(state_ligs.keys()) != expected_lig_ids:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field=f"candidate.ligand_digests.{sid}",
                    impact="Candidate ligand digest keys disagree with StateTopologyMap.",
                    message=(
                        f"state {sid!r} ligands {sorted(state_ligs.keys())} != "
                        f"{sorted(expected_lig_ids)}."
                    ),
                )
            )
        for chain in ligand_chains:
            assert chain.ligand_spec is not None
            expected_dig = chain.ligand_spec.verify_digest()
            if state_ligs[chain.chain_id] != expected_dig:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase=phase,
                        field=f"candidate.ligand_digests.{sid}.{chain.chain_id}",
                        impact="Ligand digest mismatch in DiscreteCandidate.",
                        message=(
                            f"state {sid!r} ligand {chain.chain_id!r} digest mismatch: "
                            f"{state_ligs[chain.chain_id]!r} != {expected_dig!r}."
                        ),
                    )
                )


def _readonly_host_array(value: Any, *, dtype: Any | None = None) -> np.ndarray:
    """Return an independent, read-only host NumPy copy (never aliases input buffers)."""
    arr = np.array(value, dtype=dtype, copy=True)
    arr.setflags(write=False)
    return arr


def _detach_distogram_to_host(dgram: DistogramOutput) -> DistogramOutput:
    """Copy a DistogramOutput onto independent read-only host NumPy arrays.

    The pure-stdlib shared cache leaves opaque frozen dataclasses unchanged;
    creating independent read-only copies here at the engine numerical boundary
    ensures neither caller/adapter buffer mutations nor mutations through
    returned history records can poison cached payloads or prior commits.
    """
    return DistogramOutput(
        logits=_readonly_host_array(dgram.logits),
        probs=_readonly_host_array(dgram.probs),
        bin_edges=_readonly_host_array(dgram.bin_edges),
        contact_probs=_readonly_host_array(dgram.contact_probs),
        pair_valid_mask=_readonly_host_array(dgram.pair_valid_mask, dtype=bool),
        topology_digest=dgram.topology_digest,
        atom_map_digest=dgram.atom_map_digest,
        identity_digest=dgram.identity_digest,
        bin_endpoint_convention=dgram.bin_endpoint_convention,
        version=dgram.version,
    )


def _check_forward_output_finite(
    sid: StateId,
    fwd: StateForwardOutput,
    *,
    phase: str,
    step_index: int | None = None,
) -> None:
    flag_ok = bool(jnp.asarray(fwd.finite_ok))
    diff_num, _, _ = pack_forward_output(fwd)
    leaves_ok = bool(is_pytree_finite(diff_num))
    if not (flag_ok and leaves_ok):
        related = {"state_id": sid, "stage": "forward"}
        if step_index is not None:
            related["step_index"] = str(step_index)
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.EXECUTION,
                phase=phase,
                field=f"states.{sid}",
                impact="Non-finite forward output detected on host; silent continuation is forbidden.",
                message=(
                    f"Non-finite forward output in state {sid!r} "
                    f"(finite_ok={flag_ok}, leaves_finite={leaves_ok})."
                ),
                related_ids=related,
            )
        )


def _check_vars_or_grads_finite(
    mapping: Mapping[VarId, Any],
    design_space: DesignSpace,
    expected_dtype: jnp.dtype,
    *,
    phase: str,
    field_prefix: str,
    stage: str,
    step_index: int | None = None,
) -> dict[VarId, jax.Array]:
    try:
        validated = validate_design_vars(mapping, design_space, expected_dtype=expected_dtype)
    except ValueError as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field=field_prefix,
                impact=f"Invalid {field_prefix} structure or dtype.",
                message=str(exc),
            )
        ) from exc
    for vid in sorted(validated.keys()):
        if not bool(jnp.all(jnp.isfinite(validated[vid]))):
            related = {"var_id": vid, "stage": stage}
            if step_index is not None:
                related["step_index"] = str(step_index)
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.EXECUTION,
                    phase=phase,
                    field=f"{field_prefix}.{vid}",
                    impact=f"Non-finite tensor detected in {field_prefix}[{vid!r}]; silent zeroing is forbidden.",
                    message=f"Non-finite value in {field_prefix}[{vid!r}] at stage {stage!r}.",
                    related_ids=related,
                )
            )
    return validated


def _extract_adapter_policy_digest(adapter: Any) -> str:
    """Extract verified precision_policy_digest exposed by an adapter (empty if absent)."""
    pol = getattr(adapter, "precision_policy", None)
    if isinstance(pol, PrecisionPolicy):
        return pol.verify_digest()
    loaded = getattr(adapter, "loaded_params", None)
    if loaded is not None:
        loaded_pol = getattr(loaded, "precision_policy", None)
        if isinstance(loaded_pol, PrecisionPolicy):
            return loaded_pol.verify_digest()
    raw_dig = getattr(adapter, "precision_policy_digest", None)
    if isinstance(raw_dig, str) and raw_dig:
        return raw_dig
    return ""


def _adapter_provenance_key(adapter: Any) -> dict[str, Any]:
    """Build canonical adapter provenance for hard-eval dedup cache keys.

    Captures actual model/weight/config identity — including ``num_msa``,
    actual adapter ``precision_policy_digest``, and rematerialization flags —
    so adapters with different MSA budgets, precision policies, weights, or
    remat settings never collide in a shared hard-eval dedup cache.
    """
    loaded = getattr(adapter, "loaded_params", None)
    raw_num_msa = getattr(adapter, "num_msa", None)
    num_msa_val = None if raw_num_msa is None else int(raw_num_msa)
    raw_msa_sampling = getattr(adapter, "msa_sampling", None)
    msa_sampling_val = "af3" if raw_msa_sampling is None else str(raw_msa_sampling)
    policy_digest = _extract_adapter_policy_digest(adapter)
    remat_pf = getattr(adapter, "remat_pairformer", None)
    remat_rec = getattr(adapter, "remat_recycle", None)
    raw_cb = getattr(adapter, "compute_backend", None)
    cb_val = "native" if raw_cb is None else str(raw_cb)
    raw_remat_msa = getattr(adapter, "remat_msa_stack", None)
    raw_remat_tpl = getattr(adapter, "remat_template", None)
    remat_msa_val = bool(raw_remat_msa) if raw_remat_msa is not None else False
    remat_tpl_val = bool(raw_remat_tpl) if raw_remat_tpl is not None else False
    if loaded is not None:
        prov: dict[str, Any] = {
            "adapter_type": f"{type(adapter).__module__}.{type(adapter).__qualname__}",
            "model_digest": str(getattr(loaded, "model_digest", "")),
            "weights_digest": str(getattr(loaded, "weights_digest", "")),
            "precision_policy_digest": policy_digest,
            "num_msa": num_msa_val,
            "msa_sampling": msa_sampling_val,
            "remat_pairformer": bool(remat_pf) if remat_pf is not None else False,
            "remat_recycle": bool(remat_rec) if remat_rec is not None else False,
        }
    else:
        prov = {
            "adapter_type": f"{type(adapter).__module__}.{type(adapter).__qualname__}",
            "adapter_id": str(
                getattr(adapter, "adapter_digest", getattr(adapter, "model_digest", f"instance:{id(adapter)}"))
            ),
            "model_digest": str(getattr(adapter, "model_digest", "")),
            "weights_digest": str(getattr(adapter, "weights_digest", "")),
            "precision_policy_digest": policy_digest,
            "num_msa": num_msa_val,
            "msa_sampling": msa_sampling_val,
            "remat_pairformer": bool(remat_pf) if remat_pf is not None else False,
            "remat_recycle": bool(remat_rec) if remat_rec is not None else False,
        }
    if cb_val != "native" or remat_msa_val or remat_tpl_val:
        prov["compute_backend"] = cb_val
        prov["remat_msa_stack"] = remat_msa_val
        prov["remat_template"] = remat_tpl_val
    raw_tier = getattr(adapter, "precision_tier", None)
    if raw_tier is None:
        raw_pol = getattr(adapter, "precision_policy", None)
        raw_tier = getattr(raw_pol, "tier", None)
    tier_val = "native" if raw_tier is None else str(raw_tier)
    raw_em = getattr(adapter, "execution_mode", None)
    em_val = "auto" if raw_em is None else str(raw_em)
    raw_impl = getattr(adapter, "implementation", None)
    impl_val = None if raw_impl is None else str(raw_impl)
    if tier_val != "native" or em_val != "auto" or (impl_val is not None and impl_val != "native"):
        prov["precision_tier"] = tier_val
        prov["execution_mode"] = em_val
        if impl_val is not None:
            prov["implementation"] = impl_val
    raw_active = getattr(adapter, "fast_cuda_active", None)
    rt = getattr(adapter, "_fast_cuda_runtime", None) if raw_active else None
    if raw_active and rt is not None and hasattr(rt, "fwd_precision"):
        prov["cuda_active"] = True
        prov["cuda_prefix_precision"] = str(getattr(rt.fwd_precision, "name", rt.fwd_precision))
        prov["cuda_grad_precision"] = str(getattr(rt.grad_precision, "name", rt.grad_precision))
        prov["cuda_allow_graph"] = bool(getattr(rt, "allow_cuda_graph", False))
        prov["cuda_template_gradient"] = bool(getattr(rt, "template_gradient", False))
    else:
        # Delegate precision & effective-implementation resolution to the single source of truth
        # in contracts.resolve_adapter_cuda_grad_precision (covers omitted-implementation Fast
        # fallback adapters and EKP-declared active adapters without parallel derivation logic).
        try:
            resolved_cgp = resolve_adapter_cuda_grad_precision(adapter)
        except ValueError:
            resolved_cgp = None
        if raw_active is not None:
            eff_cuda_active = bool(raw_active)
        else:
            raw_ekp_act = getattr(adapter, "effective_kernel_policy", None)
            if callable(raw_ekp_act):
                raw_ekp_act = raw_ekp_act()
            ekp_cb = (
                raw_ekp_act.get("compute_backend")
                if isinstance(raw_ekp_act, Mapping)
                else None
            )
            eff_cuda_active = bool(isinstance(ekp_cb, Mapping) and ekp_cb.get("fast_cuda_active"))
        if eff_cuda_active:
            prov["cuda_active"] = True
            if resolved_cgp is not None:
                prov["cuda_grad_precision"] = resolved_cgp.upper()
        elif resolved_cgp is not None:
            # Explicitly record requested CUDA precision on init-fallback adapters
            # without claiming cuda_active=True (keeps None == implementation default).
            prov["requested_cuda_grad_precision"] = resolved_cgp
    raw_canon = getattr(adapter, "use_canonical_vjp_forward", None)
    fwd_exec: str | None = None
    if raw_canon is not None:
        fwd_exec = "canonical_shared_vjp" if bool(raw_canon) else "legacy_plain"
    else:
        raw_ekp = getattr(adapter, "effective_kernel_policy", None)
        if isinstance(raw_ekp, Mapping) and isinstance(raw_ekp.get("forward_execution"), str):
            fwd_exec = str(raw_ekp["forward_execution"])
    if fwd_exec is not None and fwd_exec != "canonical_shared_vjp":
        prov["forward_execution"] = fwd_exec
    return prov


def _adapter_execution_identity_digest(adapter: Any) -> str:
    """Canonical digest of actual adapter execution identity for in-memory resume isolation."""
    ident = dict(_adapter_provenance_key(adapter))
    raw_cb = getattr(adapter, "compute_backend", None)
    if isinstance(raw_cb, str) and raw_cb != "native":
        ident["compute_backend"] = raw_cb
    if "cuda_active" not in ident:
        try:
            has_cuda_prec = resolve_adapter_cuda_grad_precision(adapter) is not None
        except ValueError:
            has_cuda_prec = False
        raw_impl = getattr(adapter, "implementation", None)
        if has_cuda_prec or (isinstance(raw_impl, str) and raw_impl in CUDA_IMPLEMENTATIONS):
            ident["cuda_active"] = False
    return sha256_canonical_json(ident)


# ---------------------------------------------------------------------------
# Discrete sequence evaluation
# ---------------------------------------------------------------------------

def build_pure_hard_representation(
    hard_decision: HardDecision,
    design_space: DesignSpace,
    param_dtype: jnp.dtype,
) -> SeqRepresentation:
    """Build a strictly discrete one-hot ``SeqRepresentation`` from ``HardDecision`` ONLY.

    Has no dependence on continuous ``DesignVars``, soft probabilities,
    temperature, or schedule soft/hard blending weights. All three
    injected channels (``token_seq``, ``msa_query_seq``, ``profile_seq``) equal
    the exact stop-gradient one-hot encoding of ``hard_decision.var_hard_aa_ids``.
    """
    ids_map: dict[VarId, jax.Array] = {}
    oh_map: dict[VarId, jax.Array] = {}
    for vid in sorted(design_space.vars.keys()):
        if vid not in hard_decision.var_hard_aa_ids:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="engine.eval.rep",
                    field=f"hard_decision.var_hard_aa_ids.{vid}",
                    impact="HardDecision is missing a design variable.",
                    message=f"Missing var_id {vid!r} in HardDecision.var_hard_aa_ids.",
                )
            )
        ids = jnp.asarray(hard_decision.var_hard_aa_ids[vid], dtype=jnp.int32)
        expected_len = design_space.vars[vid]
        if ids.shape != (expected_len,):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="engine.eval.rep",
                    field=f"hard_decision.var_hard_aa_ids.{vid}",
                    impact="HardDecision variable length disagrees with DesignSpace.",
                    message=f"var {vid!r}: expected shape ({expected_len},), got {ids.shape}.",
                )
            )
        one_hot = jax.lax.stop_gradient(
            jax.nn.one_hot(ids, AF3_NUM_STANDARD_AA, dtype=param_dtype)
        )
        ids_map[vid] = ids
        oh_map[vid] = one_hot

    return SeqRepresentation(
        mode="hard",
        continuous_seq=oh_map,
        probs=oh_map,
        pssm=oh_map,
        hard_one_hot=oh_map,
        hard_aa_ids=ids_map,
        token_seq=oh_map,
        msa_query_seq=oh_map,
        profile_seq=oh_map,
        diff_declaration=DiffDeclaration(
            diff_kind="detached",
            detached_branches=(
                "seq_rep_hard_stop",
                "msa_query_grad_disabled",
                "profile_grad_disabled",
            ),
        ),
    )


def _prepare_discrete_features(
    static: StateStaticInput,
    topology: StateTopologyMap,
    decision: HardDecision,
    mode: AtomicFeatureMode,
    *,
    feature_strategy: FeatureStrategyProtocol,
    adapter: AF3AdapterProtocol,
    cache: Any,
) -> tuple[ModelIdentityFeatures, StepAtomMap]:
    """Use the same atom-map policy for optimization and hard evaluation."""
    identity = feature_strategy.build_model_identity(static, topology, decision)
    # Custom strategies need only support the base protocol.
    options = {}
    if (
        getattr(adapter, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS
        and hasattr(feature_strategy, "accelerate_ref_conformers")
    ):
        options["accelerate_ref_conformers"] = True
    atom_map = feature_strategy.prepare_atom_map(
        static, topology, decision, mode, cache=cache, **options
    )
    return identity, atom_map


def evaluate_hard_candidate(
    *,
    prepared: PreparedProblem,
    candidate: DiscreteCandidate,
    eval_protocol: EvalProtocol,
    eval_loss_fn: LossProtocol,
    binder: MultistateBinderProtocol,
    feature_strategy: FeatureStrategyProtocol,
    adapter: AF3AdapterProtocol,
    commit_seq: int = 0,
    source_step: int = 0,
    eval_seed: int = 0,
    hard_decision: HardDecision | None = None,
    atom_map_cache: Any | None = None,
    hard_eval_cache: Any | None = None,
    return_aux_embeddings: bool = False,
    retain_distograms: bool = False,
    forward_outputs_out: dict[StateId, StateForwardOutput] | None = None,
) -> CandidateEval:
    """Evaluate a discrete candidate strictly under frozen pure-hard ``EvalProtocol``.

    Shared by standalone ``score_candidate`` (allows 0 editable variables),
    ``run_loop`` (``commit_seq = 0..N``), and ``api.score``/``run``/``resume``.

    Pure-hard isolation guarantees:
    - Does NOT accept or read continuous ``DesignVars`` or ``ScheduleState``.
    - Forces ``EvalProtocol.pure_hard_rep_params()`` (``hard_stop`` across token,
      MSA query, and MSA profile channels; ``ste_backend='none'``).
    - Supplies ``LossInput(states=..., design_vars=None, seq_rep=None,
      sched_params={}, loss_cfg=eval_protocol.loss_params)``.
    - Out-of-trace dedup cache reuses ONLY verified immutable payloads under
      ``eval_rng_policy == "fixed"``, binding fresh ``commit_seq`` / ``source_step``.
    """
    proto_digest = verify_eval_protocol_integrity(eval_protocol, phase="engine.eval")
    validate_eval_loss_matches_protocol(eval_loss_fn, eval_protocol, phase="engine.eval")
    validate_adapter_precision_policy(
        adapter,
        eval_protocol.precision_policy,
        phase="engine.eval",
    )
    validate_adapter_msa_sampling(prepared, adapter, phase="engine.eval")
    validate_discrete_candidate_against_problem(candidate, prepared, phase="engine.eval")

    state_ids = tuple(sorted(prepared.topology_maps.keys()))
    if not state_ids:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="engine.eval",
                field="states",
                impact="Cannot evaluate a problem with zero states.",
                message="PreparedProblem contains zero states.",
            )
        )

    eval_rng = derive_eval_rng_bundle(
        eval_seed,
        eval_protocol,
        state_ids,
        commit_seq=commit_seq,
    )

    aa_alphabet = prepared.design_space.aa_alphabet
    if hard_decision is None:
        var_hard_ids = {
            vid: encode_sequence(candidate.var_seqs[vid], aa_alphabet)
            for vid in sorted(prepared.design_space.vars.keys())
        }
        active_decision = HardDecision(
            step_index=source_step,
            var_hard_aa_ids=var_hard_ids,
            discrete_candidate=candidate,
            projection_mode="logits_argmax",
            schedule_digest="pure_hard_eval",
            rng_key_digest=eval_rng.eval_rng_identity,
        )
    else:
        _verify_hard_decision(hard_decision, phase="engine.eval")
        if hard_decision.discrete_candidate.verify_digest() != candidate.seq_digest:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="engine.eval",
                    field="hard_decision.discrete_candidate",
                    impact="HardDecision discrete_candidate disagrees with candidate being evaluated.",
                    message=(
                        f"seq_digest mismatch: {hard_decision.discrete_candidate.seq_digest!r} != "
                        f"{candidate.seq_digest!r}."
                    ),
                )
            )
        for vid in sorted(prepared.design_space.vars.keys()):
            expected_ids = encode_sequence(candidate.var_seqs[vid], aa_alphabet)
            if hard_decision.var_hard_aa_ids.get(vid) != expected_ids:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="engine.eval",
                        field=f"hard_decision.var_hard_aa_ids.{vid}",
                        impact="HardDecision var_hard_aa_ids disagrees with candidate.var_seqs.",
                        message=f"var_hard_aa_ids mismatch for var {vid!r}.",
                    )
                )
        active_decision = hard_decision

    tier0_key = sha256_canonical_json({
        "problem_digest": prepared.problem_digest,
        "precision_policy_digest": eval_protocol.precision_policy.policy_digest,
        "adapter": _adapter_provenance_key(adapter),
        "return_aux_embeddings": bool(return_aux_embeddings),
        "retain_distograms": bool(retain_distograms),
    })

    if (
        hard_eval_cache is not None
        and forward_outputs_out is None
        and eval_protocol.eval_rng_policy == "fixed"
    ):
        cached = hard_eval_cache.get(
            tier0_key=tier0_key,
            eval_protocol=eval_protocol,
            eval_rng_identity=eval_rng.eval_rng_identity,
            candidate=candidate,
        )
        if cached is not None:
            if isinstance(hard_eval_cache, HardEvalDedupCache):
                return hard_eval_cache.materialize_candidate_eval(
                    cached,
                    commit_seq=commit_seq,
                    source_step=source_step,
                    candidate=candidate,
                    eval_protocol=eval_protocol,
                    expected_alphabet_digest=prepared.design_space.alphabet_digest,
                    expected_state_ids=state_ids,
                    phase="engine.eval.cache",
                )
            materialized = hard_eval_cache.materialize_candidate_eval(
                cached,
                commit_seq=commit_seq,
                source_step=source_step,
                candidate=candidate,
                eval_protocol=eval_protocol,
            )
            validate_candidate_eval(
                materialized,
                eval_protocol,
                expected_alphabet_digest=prepared.design_space.alphabet_digest,
                expected_state_ids=state_ids,
                phase="engine.eval.cache",
            )
            return materialized

    param_dtype = dtype_from_name(eval_protocol.precision_policy.param_dtype)
    # Validate loss_dtype up front (including float64/x64 preconditions).
    dtype_from_name(eval_protocol.precision_policy.loss_dtype)
    pure_hard_rep_params = eval_protocol.pure_hard_rep_params()
    pure_hard_rep = build_pure_hard_representation(
        active_decision,
        prepared.design_space,
        param_dtype,
    )

    state_views: dict[StateId, StateLossView] = {}
    topo_digests: dict[StateId, str] = {}
    atom_digests: dict[StateId, str] = {}
    ident_digests: dict[StateId, str] = {}
    distogram_refs: dict[StateId, DistogramOutput] = {}

    for sid in state_ids:
        static_s = prepared.state_statics[sid]
        topo_s = prepared.topology_maps[sid]
        masks_s = prepared.static_masks[sid]

        identity_s, atom_map_s = _prepare_discrete_features(
            static_s, topo_s, active_decision, eval_protocol.atomic_feature_mode,
            feature_strategy=feature_strategy, adapter=adapter, cache=atom_map_cache,
        )
        binding_s = binder.bind_state_seq(pure_hard_rep, static_s, topo_s, masks_s)
        if not prepared.design_space.vars and jnp.asarray(binding_s.token_seq).dtype != param_dtype:
            binding_s = dataclasses.replace(
                binding_s,
                continuous_seq=jax.lax.stop_gradient(jnp.asarray(binding_s.continuous_seq, dtype=param_dtype)),
                probs=jax.lax.stop_gradient(jnp.asarray(binding_s.probs, dtype=param_dtype)),
                pssm=jax.lax.stop_gradient(jnp.asarray(binding_s.pssm, dtype=param_dtype)),
                token_seq=jax.lax.stop_gradient(jnp.asarray(binding_s.token_seq, dtype=param_dtype)),
                msa_query_seq=jax.lax.stop_gradient(jnp.asarray(binding_s.msa_query_seq, dtype=param_dtype)),
                profile_seq=jax.lax.stop_gradient(jnp.asarray(binding_s.profile_seq, dtype=param_dtype)),
            )
        use_unified_pretrunk = (
            hasattr(adapter, "_forward_prepacked_diff")
            and hasattr(adapter, "_pack_aux_cached_from_static")
            and hasattr(adapter, "_pack_atom_cached")
            and hasattr(adapter, "_pack_identity_cached")
            and type(feature_strategy).__name__ == "FeatureStrategy"
            and type(feature_strategy).__module__ == "hallucination_lab.engine.features"
            and type(binder).__name__ == "MultistateBinder"
            and type(binder).__module__ == "hallucination_lab.engine.multistate"
        )
        # Pure hard evaluation computes forward outputs only (no VJP / design gradients).
        # Forward values for recycle_grad_mode="last_only" and "full" are identical; using
        # "last_only" when R > 0 on an active Fast CUDA adapter prevents a spurious JAX fallback
        # while keeping JAX compile keys unchanged and leaving gradient-pass "full" semantics intact.
        eval_recycle_grad_mode: str = (
            "last_only"
            if (eval_protocol.recycle_count > 0 and bool(getattr(adapter, "fast_cuda_active", False)))
            else "full"
        )
        if use_unified_pretrunk:
            from hallucination_lab.engine.backward import BackwardEngine  # noqa: PLC0415

            fwd_s = BackwardEngine.eval_state_forward_accelerated(
                sid=sid,
                static_s=static_s,
                topo_s=topo_s,
                static_masks_s=masks_s,
                atom_s=atom_map_s,
                ident_s=identity_s,
                binding_s=binding_s,
                aa_alphabet=aa_alphabet,
                atomic_feature_mode=eval_protocol.atomic_feature_mode,
                rep_params=pure_hard_rep_params,
                recycles=eval_protocol.recycle_count,
                model_key_s=eval_rng.model_keys[sid],
                recycle_grad_mode=eval_recycle_grad_mode,
                feature_strategy=feature_strategy,
                adapter=adapter,
                active_policy=eval_protocol.precision_policy,
                return_aux_embeddings=return_aux_embeddings,
                phase="engine.eval.forward",
            )
        else:
            feats_s = feature_strategy.assemble_step_features(
                static_s,
                topo_s,
                masks_s,
                atom_map_s,
                identity_s,
                binding_s,
                aa_alphabet,
                eval_protocol.atomic_feature_mode,
                pure_hard_rep_params,
            )
            fwd_s = adapter.forward(
                feats_s,
                atom_map_s,
                identity_s,
                eval_protocol.recycle_count,
                eval_rng.model_keys[sid],
                recycle_grad_mode=eval_recycle_grad_mode,  # type: ignore[arg-type]
                return_aux_embeddings=return_aux_embeddings,
            )
        validate_forward_precision_policy(
            fwd_s,
            eval_protocol.precision_policy,
            phase="engine.eval.forward",
        )
        _check_forward_output_finite(sid, fwd_s, phase="engine.eval.forward", step_index=source_step)
        if forward_outputs_out is not None:
            forward_outputs_out[sid] = fwd_s

        step_masks = make_step_masks(masks_s, atom_map_s)

        state_views[sid] = StateLossView(
            state_id=sid,
            forward_out=fwd_s,
            distogram=fwd_s.distogram,
            topology_map=topo_s,
            atom_map=atom_map_s,
            identity_features=identity_s,
            masks=step_masks,
            seq_binding=binding_s,
            static_context=static_s,
            reference_structures=static_s.reference_structures,
        )
        topo_digests[sid] = topo_s.topology_digest
        atom_digests[sid] = atom_map_s.atom_map_digest
        ident_digests[sid] = identity_s.identity_digest
        if retain_distograms:
            distogram_refs[sid] = _detach_distogram_to_host(fwd_s.distogram)

    loss_input = build_pure_hard_loss_input(
        states=MappingProxyType(state_views),
        loss_cfg=eval_protocol.loss_params,
    )
    loss_out = compute_loss(
        eval_loss_fn,
        loss_input,
        expected_dtype=eval_protocol.precision_policy.loss_dtype,
        check_finite=True,
    )
    eval_score, eval_terms = extract_host_loss_scalars(loss_out)

    candidate_eval = CandidateEval(
        commit_seq=commit_seq,
        source_step=source_step,
        candidate=candidate,
        eval_score=eval_score,
        eval_terms=MappingProxyType(dict(eval_terms)),
        eval_direction=eval_protocol.eval_direction,
        eval_protocol_digest=proto_digest,
        topology_digests=MappingProxyType(dict(topo_digests)),
        atom_map_digests=MappingProxyType(dict(atom_digests)),
        identity_digests=MappingProxyType(dict(ident_digests)),
        distogram_refs=MappingProxyType(dict(distogram_refs)),
        cache_hit=False,
    )
    validate_candidate_eval(
        candidate_eval,
        eval_protocol,
        expected_alphabet_digest=prepared.design_space.alphabet_digest,
        expected_state_ids=state_ids,
        phase="engine.eval",
    )

    if hard_eval_cache is not None and eval_protocol.eval_rng_policy == "fixed":
        payload = HardEvalPayload(
            eval_score=eval_score,
            eval_terms=eval_terms,
            topology_digests=topo_digests,
            atom_map_digests=atom_digests,
            identity_digests=ident_digests,
            distogram_refs=distogram_refs,
        )
        hard_eval_cache.put(
            tier0_key=tier0_key,
            eval_protocol=eval_protocol,
            eval_rng_identity=eval_rng.eval_rng_identity,
            candidate=candidate,
            payload=payload,
        )

    return candidate_eval


# ---------------------------------------------------------------------------
# Optimization step records, in-memory hooks, and run result
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class OptStepSummary:
    """Host-detached optimization step observation for ``source_step = t`` (pre-update ``V_t``).

    Strictly separated from hard ``CandidateEval``; NEVER participates in ``best``.
    """

    source_step: int
    opt_loss: float
    opt_terms: Mapping[str, float]
    grad_record: GradRecord
    opt_meta: Mapping[str, Any]
    phase_id: str
    seq_rep_mode: str
    atomic_feature_mode: str
    recycle_count: int
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "opt_terms",
            MappingProxyType({str(k): float(v) for k, v in self.opt_terms.items()}),
        )
        object.__setattr__(self, "opt_meta", MappingProxyType(dict(self.opt_meta)))


@dataclasses.dataclass(frozen=True, kw_only=True)
class EngineRunResult:
    """Complete output returned by ``run_loop``."""

    run_status: RunStatus
    final_loop_state: LoopState
    final_eval: CandidateEval
    best_eval: CandidateEval
    commit_history: tuple[CandidateEval, ...]
    opt_history: tuple[OptStepSummary, ...]
    checkpoint_commits: tuple[int, ...] = ()
    stop_reason: str | None = None
    elapsed_seconds: float = 0.0
    eval_protocol_digest: str = ""
    version: int = SCHEMA_VERSION


class InMemoryHooks(LoopHooksProtocol):
    """Default in-memory ``LoopHooksProtocol`` (no disk, CLI, or results coupling).

    Supports deterministic checkpoint and early-stop testing, including
    simultaneous checkpoint-then-stop precedence.
    """

    def __init__(
        self,
        *,
        stop_after_commit: int | None = None,
        checkpoint_at_commits: Sequence[int] = (),
    ) -> None:
        self.stop_after_commit = stop_after_commit
        self._pending_checkpoints: set[int] = set(int(c) for c in checkpoint_at_commits)
        self.commits: list[CandidateEval] = []
        self.loop_states: list[LoopState] = []
        self.opt_observations: list[tuple[int, float | None, dict[str, float] | None, GradRecord | None]] = []
        self.checkpoint_states: list[LoopState] = []

    def on_commit(
        self,
        loop_state: LoopState,
        candidate_eval: CandidateEval,
        opt_loss: float | None = None,
        opt_terms: Mapping[str, float] | None = None,
        grad_record: GradRecord | None = None,
    ) -> None:
        self.loop_states.append(loop_state)
        self.commits.append(candidate_eval)
        self.opt_observations.append((
            candidate_eval.commit_seq,
            None if opt_loss is None else float(opt_loss),
            None if opt_terms is None else {str(k): float(v) for k, v in opt_terms.items()},
            grad_record,
        ))

    def on_checkpoint(self, loop_state: LoopState) -> None:
        """Optional hook called by ``run_loop`` when ``poll_control`` returns ``'checkpoint'``."""
        self.checkpoint_states.append(loop_state)

    def poll_control(self, loop_state: LoopState) -> Literal["continue", "checkpoint", "stop"]:
        if loop_state.commit_seq in self._pending_checkpoints:
            self._pending_checkpoints.remove(loop_state.commit_seq)
            return "checkpoint"
        if self.stop_after_commit is not None and loop_state.commit_seq >= self.stop_after_commit:
            return "stop"
        return "continue"


def _handle_hooks_control(
    hooks: LoopHooksProtocol,
    loop_state: LoopState,
    checkpoint_commits: list[int],
) -> bool:
    """Poll ``hooks.poll_control`` honoring checkpoint-before-stop precedence."""
    while True:
        action = hooks.poll_control(loop_state)
        if action == "continue":
            return False
        if action == "stop":
            return True
        if action == "checkpoint":
            checkpoint_commits.append(loop_state.commit_seq)
            on_cp = getattr(hooks, "on_checkpoint", None)
            if callable(on_cp):
                on_cp(loop_state)
            if checkpoint_commits.count(loop_state.commit_seq) >= 2:
                return False
            continue
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="engine.hooks",
                field="poll_control",
                impact="LoopHooks.poll_control returned an unknown control signal.",
                message=f"Expected 'continue', 'checkpoint', or 'stop', got {action!r}.",
            )
        )


# ---------------------------------------------------------------------------
# Resume validation and optimization loop
# ---------------------------------------------------------------------------

def _validate_resumed_state(
    *,
    initial_loop_state: LoopState,
    parent_history: Sequence[CandidateEval],
    prepared: PreparedProblem,
    schedule: ScheduleProtocol,
    eval_protocol: EvalProtocol,
    precision_policy: PrecisionPolicy,
    optimizer: OptimizerProtocol,
    root_seed: int,
    state_ids: tuple[StateId, ...],
    active_adapter_identity_digest: str = "",
    require_adapter_identity: bool = False,
) -> tuple[dict[VarId, jax.Array], CandidateEval, CandidateEval, list[CandidateEval], str]:
    """Validate snapshot/resume invariants without re-advancing S_k or re-projecting H_k."""
    verify_eval_protocol_integrity(eval_protocol, phase="engine.resume")
    param_dtype = dtype_from_name(precision_policy.param_dtype)
    k = initial_loop_state.step_index
    c = initial_loop_state.commit_seq

    if k < 0 or k > schedule.total_steps:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.resume",
                field="initial_loop_state.step_index",
                impact="Resumed step_index lies outside schedule closed interval [0, total_steps].",
                message=f"step_index={k} outside [0, {schedule.total_steps}].",
            )
        )
    if c != k:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.resume",
                field="initial_loop_state.commit_seq",
                impact="Canonical closed-interval timeline requires commit_seq == step_index on resume.",
                message=f"LoopState commit_seq={c} != step_index={k}.",
            )
        )
    _, verified_schedule_spec_digest = validate_resumed_schedule_state(
        schedule,
        initial_loop_state.schedule_state,
        saved_schedule_spec_digest=initial_loop_state.schedule_spec_digest,
        expected_step_index=k,
        hard_decision=initial_loop_state.hard_decision,
        phase="engine.resume",
    )

    opt_meta = validate_optimizer_protocol(optimizer)
    opt_k = initial_loop_state.optimizer_state
    if (
        opt_k.optimizer_id != opt_meta.optimizer_id
        or opt_k.optimizer_version != opt_meta.optimizer_version
        or opt_k.state_version != opt_meta.state_version
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.resume",
                field="initial_loop_state.optimizer_state",
                impact="Resumed OptimizerState identity disagrees with active optimizer.",
                message=(
                    f"OptimizerState({opt_k.optimizer_id}, {opt_k.optimizer_version}, v{opt_k.state_version}) "
                    f"!= Optimizer({opt_meta.optimizer_id}, {opt_meta.optimizer_version}, v{opt_meta.state_version})."
                ),
            )
        )
    if opt_k.step != k:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.resume",
                field="initial_loop_state.optimizer_state.step",
                impact="Resumed OptimizerState.step disagrees with LoopState.step_index.",
                message=f"OptimizerState.step={opt_k.step} != LoopState.step_index={k}.",
            )
        )

    expected_rng = derive_step_rng_bundle(root_seed, k, state_ids)
    saved_rng = initial_loop_state.rng_state
    if (
        saved_rng.get("root_seed") != root_seed
        or saved_rng.get("step_index") != k
        or saved_rng.get("rep_key_digest") != expected_rng.rep_key_digest
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.resume",
                field="initial_loop_state.rng_state",
                impact="Resumed RNG state disagrees with (root_seed, step_index).",
                message=f"rng_state mismatch at step {k}: saved={dict(saved_rng)!r}.",
            )
        )

    _verify_hard_decision(initial_loop_state.hard_decision, phase="engine.resume")
    if initial_loop_state.hard_decision.step_index != k:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.resume",
                field="initial_loop_state.hard_decision.step_index",
                impact="Retained HardDecision step_index disagrees with LoopState.step_index.",
                message=(
                    f"HardDecision.step_index={initial_loop_state.hard_decision.step_index} != {k}."
                ),
            )
        )
    if initial_loop_state.hard_decision.rng_key_digest != expected_rng.rep_key_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.resume",
                field="initial_loop_state.hard_decision.rng_key_digest",
                impact="Retained HardDecision RNG digest disagrees with K_k.",
                message="HardDecision.rng_key_digest mismatch on resume.",
            )
        )

    validate_discrete_candidate_against_problem(
        initial_loop_state.hard_decision.discrete_candidate,
        prepared,
        phase="engine.resume",
    )

    validated_vars = _check_vars_or_grads_finite(
        initial_loop_state.design_vars,
        prepared.design_space,
        param_dtype,
        phase="engine.resume",
        field_prefix="design_vars",
        stage="resume",
        step_index=k,
    )

    if initial_loop_state.final_eval is None or initial_loop_state.best_eval is None:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.resume",
                field="initial_loop_state",
                impact="Resumed snapshot must carry confirmed final_eval and best_eval up to commit_seq.",
                message="initial_loop_state.final_eval and best_eval must be non-null on resume.",
            )
        )

    final_parent, best_parent, verified_history = validate_resume_parent_history(
        parent_history,
        eval_protocol,
        expected_last_commit_seq=c,
        expected_alphabet_digest=prepared.design_space.alphabet_digest,
        expected_state_ids=state_ids,
        snapshot_final_eval=initial_loop_state.final_eval,
        snapshot_best_eval=initial_loop_state.best_eval,
        phase="engine.resume",
    )
    if (
        final_parent.candidate.seq_digest
        != initial_loop_state.hard_decision.discrete_candidate.seq_digest
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.resume",
                field="initial_loop_state.final_eval",
                impact="Resumed final_eval candidate disagrees with retained HardDecision H_k.",
                message=(
                    f"final_eval seq_digest={final_parent.candidate.seq_digest[:12]} != "
                    f"hard_decision seq_digest="
                    f"{initial_loop_state.hard_decision.discrete_candidate.seq_digest[:12]}."
                ),
            )
        )
    active_msa_mode = validate_adapter_msa_sampling(
        prepared, phase="engine.resume", mismatch_code=ErrorCode.INTEGRITY, check_layout=True
    )
    # Legacy in-memory LoopState without msa_sampling represents default "af3" and
    # MUST NOT silently resume into "fixed" mode.
    saved_msa_mode = initial_loop_state.msa_sampling if initial_loop_state.msa_sampling is not None else "af3"
    if saved_msa_mode != active_msa_mode:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.resume",
                field="model.msa_sampling",
                impact="Resumed LoopState msa_sampling disagrees with active PreparedProblem.",
                message=(
                    f"Resumed msa_sampling={saved_msa_mode!r} != "
                    f"active msa_sampling={active_msa_mode!r}; refusing silent strategy switch on resume."
                ),
            )
        )
    if active_msa_mode == "fixed" and not initial_loop_state.problem_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.resume",
                field="problem_digest",
                impact="Resumed fixed-MSA LoopState is missing required problem_digest identity.",
                message="Fixed-MSA resume requires LoopState.problem_digest binding.",
            )
        )
    if active_adapter_identity_digest:
        saved_ad_digest = initial_loop_state.adapter_identity_digest
        if saved_ad_digest:
            if saved_ad_digest != active_adapter_identity_digest:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="engine.resume",
                        field="initial_loop_state.adapter_identity_digest",
                        impact="Resumed LoopState adapter execution identity disagrees with active adapter.",
                        message=(
                            f"Resumed adapter_identity_digest={saved_ad_digest[:12]} != "
                            f"active {active_adapter_identity_digest[:12]}; refusing cross-implementation "
                            "or cross-backend in-memory resume."
                        ),
                    )
                )
        elif require_adapter_identity:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="engine.resume",
                    field="initial_loop_state.adapter_identity_digest",
                    impact="Resumed LoopState is missing required adapter execution identity.",
                    message=(
                        "In-memory resume with non-native implementation/backend requires "
                        "LoopState.adapter_identity_digest binding."
                    ),
                )
            )
    if initial_loop_state.problem_digest and initial_loop_state.problem_digest != prepared.problem_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.resume",
                field="problem_digest",
                impact="Resumed LoopState problem_digest disagrees with active PreparedProblem.",
                message=(
                    f"Resumed problem_digest={initial_loop_state.problem_digest[:12]} != "
                    f"active problem_digest={prepared.problem_digest[:12]}; cannot resume across changed inputs/MSA strategy."
                ),
            )
        )
    for item in verified_history:
        validate_discrete_candidate_against_problem(
            item.candidate,
            prepared,
            phase="engine.resume",
        )
    return validated_vars, final_parent, best_parent, list(verified_history), verified_schedule_spec_digest


def _validate_loop_protocols(
    *,
    prepared: PreparedProblem,
    eval_protocol: EvalProtocol,
    precision_policy: PrecisionPolicy,
    adapter: AF3AdapterProtocol,
    opt_loss_fn: LossProtocol,
    eval_loss_fn: LossProtocol,
    optimizer: OptimizerProtocol,
    resuming: bool,
) -> tuple[str, MsaSamplingMode]:
    """Check the two loss protocols and the shared adapter before starting either path."""
    if not prepared.design_space.vars:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="engine.init",
                field="design_space.vars",
                impact="Optimization run requires at least one editable design variable.",
                message="PreparedProblem.design_space.vars is empty; use evaluate_hard_candidate for fixed scoring.",
            )
        )
    try:
        prepared.design_space.verify_digest()
        precision_policy.verify_digest()
    except ValueError as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.init",
                field="digests",
                impact="DesignSpace or PrecisionPolicy digest verification failed.",
                message=str(exc),
            )
        ) from exc

    proto_digest = verify_eval_protocol_integrity(eval_protocol, phase="engine.init")
    if eval_protocol.precision_policy.policy_digest != precision_policy.policy_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="engine.init",
                field="eval_protocol.precision_policy",
                impact="Single-adapter engine cannot execute conflicting optimization and evaluation precision policies.",
                message=(
                    f"eval_protocol.precision_policy ({eval_protocol.precision_policy.policy_digest[:12]}) "
                    f"!= run precision_policy ({precision_policy.policy_digest[:12]}). "
                    "Use matching precision policies or separate matching executors."
                ),
            )
        )
    validate_adapter_precision_policy(adapter, precision_policy, phase="engine.init")
    active_msa_sampling = validate_adapter_msa_sampling(
        prepared,
        adapter,
        phase="engine.resume" if resuming else "engine.init",
        mismatch_code=ErrorCode.INTEGRITY if resuming else ErrorCode.CONTRACT,
        check_layout=True,
    )
    validate_opt_loss_for_optimization(opt_loss_fn, phase="engine.init")
    validate_eval_loss_matches_protocol(eval_loss_fn, eval_protocol, phase="engine.init")
    validate_optimizer_protocol(optimizer)
    return proto_digest, active_msa_sampling


def _restore_loop_state(
    initial_loop_state: LoopState,
    parent_history: Sequence[CandidateEval],
    *,
    prepared: PreparedProblem,
    schedule: ScheduleProtocol,
    eval_protocol: EvalProtocol,
    precision_policy: PrecisionPolicy,
    optimizer: OptimizerProtocol,
    root_seed: int,
    state_ids: tuple[StateId, ...],
    adapter: AF3AdapterProtocol,
    msa_sampling: MsaSamplingMode,
) -> tuple[LoopState, list[CandidateEval]]:
    """Restore verified history and live execution identity without replaying a commit."""
    adapter_digest = _adapter_execution_identity_digest(adapter)
    implementation = getattr(adapter, "implementation", None)
    require_identity = bool(
        (isinstance(implementation, str) and implementation != "native")
        or getattr(adapter, "fast_cuda_active", False)
        or precision_policy.tier != "native"
    )
    variables, final, best, history, schedule_spec_digest = _validate_resumed_state(
        initial_loop_state=initial_loop_state,
        parent_history=parent_history,
        prepared=prepared,
        schedule=schedule,
        eval_protocol=eval_protocol,
        precision_policy=precision_policy,
        optimizer=optimizer,
        root_seed=root_seed,
        state_ids=state_ids,
        active_adapter_identity_digest=adapter_digest,
        require_adapter_identity=require_identity,
    )
    loop_state = LoopState(
        step_index=initial_loop_state.step_index,
        commit_seq=initial_loop_state.commit_seq,
        design_vars=MappingProxyType(dict(variables)),
        optimizer_state=initial_loop_state.optimizer_state,
        schedule_state=initial_loop_state.schedule_state,
        rng_state=MappingProxyType(dict(initial_loop_state.rng_state)),
        hard_decision=initial_loop_state.hard_decision,
        best_eval=best,
        final_eval=final,
        schedule_spec_digest=schedule_spec_digest,
        problem_digest=prepared.problem_digest,
        msa_sampling=msa_sampling,
        adapter_identity_digest=adapter_digest,
    )
    return loop_state, history


def _initialize_optimization(
    prepared: PreparedProblem,
    optimizer: OptimizerProtocol,
    schedule: ScheduleProtocol,
    precision_policy: PrecisionPolicy,
    param_dtype: jnp.dtype,
    parent_history: Sequence[CandidateEval],
) -> tuple[DesignVars, OptimizerState, str, ScheduleState]:
    if parent_history:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="engine.init",
                field="parent_history",
                impact="Fresh run cannot attach orphaned parent_history without initial_loop_state.",
                message="parent_history must be empty when initial_loop_state is None.",
            )
        )
    vars_0 = _check_vars_or_grads_finite(
        prepared.init_vars,
        prepared.design_space,
        param_dtype,
        phase="engine.init",
        field_prefix="init_vars",
        stage="init",
        step_index=0,
    )
    opt_state_0 = optimizer.init(vars_0, prepared.design_space, precision_policy)
    if opt_state_0.step != 0:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="engine.init",
                field="optimizer_state.step",
                impact="Fresh Optimizer.init must return step == 0.",
                message=f"Expected optimizer_state.step == 0, got {opt_state_0.step}.",
            )
        )
    schedule_spec_digest = get_schedule_spec_digest(schedule, phase="engine.init") or ""
    sched_0 = schedule.initial_state()
    return vars_0, opt_state_0, schedule_spec_digest, sched_0


def _check_schedule_point(state: ScheduleState, *, step: int, total_steps: int) -> None:
    """Both initial_state and advance must stay on the same closed interval [0, N]."""
    initial = step == 0
    verify_schedule_state_digest(state, phase="engine.init" if initial else "engine.step")
    if (
        state.step_index != step
        or state.total_steps != total_steps
        or state.is_terminal != (step == total_steps)
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="engine.init" if initial else "engine.schedule",
                field="schedule.initial_state" if initial else "schedule.advance",
                impact=(
                    "Schedule.initial_state violated closed-interval [0, N] contract."
                    if initial else "Schedule.advance violated closed-interval [0, N] state transition."
                ),
                message=(
                    f"Expected step_index={step}, total_steps={total_steps}, "
                    f"is_terminal={step == total_steps}; got {state}."
                ),
            )
        )


def _project_candidate(
    representation: RepresentationProtocol,
    prepared: PreparedProblem,
    variables: DesignVars,
    schedule_state: ScheduleState,
    rng: StepRngBundle,
    step: int,
) -> HardDecision:
    phase = "engine.init" if step == 0 else "engine.project"
    decision = representation.project_hard(
        variables,
        prepared.design_space,
        prepared.state_statics,
        prepared.topology_maps,
        schedule_state,
        rng.rep_key,
        rng.rep_key_digest,
    )
    _verify_hard_decision(decision, phase=phase)
    if decision.step_index != step:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="hard_decision.step_index",
                impact="The projected candidate belongs to the wrong step.",
                message=f"Expected step {step}, got {decision.step_index}.",
            )
        )
    return decision


def _step_gradients(
    loop_state: LoopState,
    rng: StepRngBundle,
    *,
    prepared: PreparedProblem,
    state_ids: tuple[StateId, ...],
    feature_strategy: FeatureStrategyProtocol,
    adapter: AF3AdapterProtocol,
    atom_map_cache: Any,
    backward: BackwardProtocol,
    representation: RepresentationProtocol,
    binder: MultistateBinderProtocol,
    opt_loss_fn: LossProtocol,
    vjp_mode: MultistateVjpMode,
    precision_policy: PrecisionPolicy,
    param_dtype: jnp.dtype,
    return_aux_embeddings: bool,
) -> tuple[DesignGrads, float, dict[str, float], GradRecord]:
    """Differentiate at the retained decision. Validate all states before updating."""
    t = loop_state.step_index
    S_t = loop_state.schedule_state
    H_t = loop_state.hard_decision
    if (
        H_t.step_index != t
        or H_t.rng_key_digest != rng.rep_key_digest
        or H_t.schedule_digest != S_t.schedule_digest
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="engine.step",
                field="hard_decision",
                impact="Retained H_t disagrees with current logical state point (t, K_t).",
                message=f"H_t mismatch at step {t}.",
            )
        )

    identities_t: dict[StateId, ModelIdentityFeatures] = {}
    atom_maps_t: dict[StateId, StepAtomMap] = {}
    for sid in state_ids:
        identities_t[sid], atom_maps_t[sid] = _prepare_discrete_features(
            prepared.state_statics[sid], prepared.topology_maps[sid], H_t,
            S_t.atomic_feature_mode, feature_strategy=feature_strategy,
            adapter=adapter, cache=atom_map_cache,
        )

    # The backward engine assembles differentiable features for all states,
    # calls the adapter and loss, then returns gradients in design-variable order.
    loss_out_t, grads_t, grad_record_t, fwd_outs_t = backward.value_and_grad(
        loop_state.design_vars,
        prepared=prepared,
        sched_state=S_t,
        hard_decision=H_t,
        atom_maps=atom_maps_t,
        identities=identities_t,
        model_keys=rng.model_keys,
        rep_key=rng.rep_key,
        representation=representation,
        binder=binder,
        feature_strategy=feature_strategy,
        adapter=adapter,
        loss_fn=opt_loss_fn,
        vjp_mode=vjp_mode,
        precision_policy=precision_policy,
        return_aux_embeddings=return_aux_embeddings,
    )

    for sid in state_ids:
        validate_forward_precision_policy(
            fwd_outs_t[sid],
            precision_policy,
            phase="engine.forward",
        )
        _check_forward_output_finite(
            sid, fwd_outs_t[sid], phase="engine.forward", step_index=t
        )
    opt_loss_val, opt_terms_vals = extract_host_loss_scalars(loss_out_t)
    if not grad_record_t.finite_ok:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.EXECUTION,
                phase="engine.backward",
                field="grad_record.finite_ok",
                impact="GradRecord reported non-finite gradients.",
                message=f"Non-finite gradient reported at step {t}.",
                related_ids={"step_index": str(t), "stage": "backward"},
            )
        )
    checked_grads_t = _check_vars_or_grads_finite(
        grads_t,
        prepared.design_space,
        param_dtype,
        phase="engine.backward",
        field_prefix="grads",
        stage="backward",
        step_index=t,
    )
    return checked_grads_t, opt_loss_val, opt_terms_vals, grad_record_t


def run_loop(
    *,
    prepared: PreparedProblem,
    schedule: ScheduleProtocol,
    representation: RepresentationProtocol,
    binder: MultistateBinderProtocol,
    feature_strategy: FeatureStrategyProtocol,
    adapter: AF3AdapterProtocol,
    opt_loss_fn: LossProtocol,
    eval_loss_fn: LossProtocol,
    optimizer: OptimizerProtocol,
    backward: BackwardProtocol,
    eval_protocol: EvalProtocol,
    precision_policy: PrecisionPolicy,
    root_seed: int,
    eval_seed: int | None = None,
    hooks: LoopHooksProtocol | None = None,
    vjp_mode: MultistateVjpMode = "auto",
    atom_map_cache: Any | None = None,
    hard_eval_cache: Any | None = None,
    initial_loop_state: LoopState | None = None,
    parent_history: Sequence[CandidateEval] = (),
    return_aux_embeddings: bool = False,
    retain_distograms: bool = False,
) -> EngineRunResult:
    """Run updates 0 to N-1, evaluating each discrete candidate from 0 to N.

    The optimizer consumes the derivative of a loss to minimize. To maximize
    a function F, minimize -F and use F as the separate evaluation score.
    Ranking only sees the discrete candidate, never the optimizer's variables.
    """
    t0_wall = time.perf_counter()
    proto_digest, msa_sampling = _validate_loop_protocols(
        prepared=prepared, eval_protocol=eval_protocol, precision_policy=precision_policy,
        adapter=adapter, opt_loss_fn=opt_loss_fn, eval_loss_fn=eval_loss_fn, optimizer=optimizer,
        resuming=initial_loop_state is not None,
    )
    seed = _require_int_seed("root_seed", root_seed, phase="engine.init")
    eval_seed = resolve_eval_seed(
        seed,
        None if eval_seed is None else _require_int_seed("eval_seed", eval_seed, phase="engine.init"),
    )

    state_ids = tuple(sorted(prepared.topology_maps.keys()))
    if not state_ids:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="engine.init",
                field="states",
                impact="Optimization requires at least one state.",
                message="PreparedProblem contains zero states.",
            )
        )

    hooks = InMemoryHooks() if hooks is None else hooks
    hard_eval_cache = HardEvalDedupCache() if hard_eval_cache is None else hard_eval_cache
    atom_map_cache = {} if atom_map_cache is None else atom_map_cache
    param_dtype = dtype_from_name(precision_policy.param_dtype)
    total_steps = int(schedule.total_steps)
    if total_steps < 0:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONFIG,
                phase="engine.init",
                field="schedule.total_steps",
                impact="Schedule total_steps must be >= 0.",
                message=f"schedule.total_steps must be >= 0, got {total_steps}.",
            )
        )

    commit_history: list[CandidateEval] = []
    opt_history: list[OptStepSummary] = []
    checkpoint_commits: list[int] = []
    stop_reason: str | None = None

    # A restored commit has already been evaluated and published by its parent.
    loop_state = None
    if initial_loop_state is not None:
        loop_state, commit_history = _restore_loop_state(
            initial_loop_state, parent_history, prepared=prepared, schedule=schedule,
            eval_protocol=eval_protocol, precision_policy=precision_policy,
            optimizer=optimizer, root_seed=seed, state_ids=state_ids,
            adapter=adapter, msa_sampling=msa_sampling,
        )
        schedule_spec_digest = loop_state.schedule_spec_digest
        adapter_digest = loop_state.adapter_identity_digest

    while loop_state is None or not loop_state.schedule_state.is_terminal:
        if loop_state is None:
            # Commit zero exists even for a zero-update schedule.
            step = 0
            variables, opt_state, schedule_spec_digest, sched = _initialize_optimization(
                prepared, optimizer, schedule, precision_policy, param_dtype, parent_history,
            )
            opt_loss = opt_terms = grad_record = None
        else:
            t = loop_state.step_index
            previous = loop_state.schedule_state
            # Recreate the keys for t and check them against the retained projection.
            keys = derive_step_rng_bundle(seed, t, state_ids)
            grads, opt_loss, opt_terms, grad_record = _step_gradients(
                loop_state, keys, prepared=prepared, state_ids=state_ids,
                feature_strategy=feature_strategy, adapter=adapter, atom_map_cache=atom_map_cache,
                backward=backward, representation=representation, binder=binder,
                opt_loss_fn=opt_loss_fn, vjp_mode=vjp_mode, precision_policy=precision_policy,
                param_dtype=param_dtype, return_aux_embeddings=return_aux_embeddings,
            )
            obs = StepObs(step_index=t, total_loss=opt_loss, terms=MappingProxyType(dict(opt_terms)))
            variables, opt_state, opt_meta = checked_optimizer_step(
                optimizer, loop_state.design_vars, grads, loop_state.optimizer_state,
                previous.opt_params, keys.opt_key, design_space=prepared.design_space,
                precision_policy=precision_policy, obs=obs,
            )
            step = t + 1
            sched = schedule.advance(previous, obs=obs)

        # Project once per new state. The next update or resume reuses this decision.
        _check_schedule_point(sched, step=step, total_steps=total_steps)
        commit_seq = 0 if loop_state is None else loop_state.commit_seq + 1
        rng = derive_step_rng_bundle(seed, step, state_ids)
        decision = _project_candidate(representation, prepared, variables, sched, rng, step)
        evaluation = evaluate_hard_candidate(
            prepared=prepared,
            candidate=decision.discrete_candidate,
            hard_decision=decision,
            eval_protocol=eval_protocol,
            eval_loss_fn=eval_loss_fn,
            binder=binder,
            feature_strategy=feature_strategy,
            adapter=adapter,
            commit_seq=commit_seq,
            source_step=step,
            eval_seed=eval_seed,
            atom_map_cache=atom_map_cache,
            hard_eval_cache=hard_eval_cache,
            return_aux_embeddings=return_aux_embeddings,
            retain_distograms=retain_distograms,
        )

        # Only the discrete score at step t+1 competes with Best. The optimization
        # observation describes step t and is recorded separately.
        if loop_state is None:
            adapter_digest = _adapter_execution_identity_digest(adapter)
            best = evaluation
        else:
            best = loop_state.best_eval
            assert best is not None
            if is_better_candidate(evaluation, best, phase="engine.compare"):
                best = evaluation
            opt_history.append(
                OptStepSummary(
                    source_step=t, opt_loss=opt_loss, opt_terms=opt_terms,
                    grad_record=grad_record, opt_meta=opt_meta, phase_id=previous.phase_id,
                    seq_rep_mode=previous.rep_params.mode,
                    atomic_feature_mode=previous.atomic_feature_mode,
                    recycle_count=previous.recycle_count,
                )
            )

        commit_history.append(evaluation)
        loop_state = LoopState(
            step_index=step,
            commit_seq=commit_seq,
            design_vars=MappingProxyType(dict(variables)),
            optimizer_state=opt_state,
            schedule_state=sched,
            rng_state=rng.rng_state,
            hard_decision=decision,
            best_eval=best,
            final_eval=evaluation,
            schedule_spec_digest=schedule_spec_digest,
            problem_digest=prepared.problem_digest,
            msa_sampling=msa_sampling,
            adapter_identity_digest=adapter_digest,
        )
        # Checkpoints see the evaluated state. Completion wins over a late stop.
        hooks.on_commit(
            loop_state, evaluation, opt_loss=opt_loss, opt_terms=opt_terms, grad_record=grad_record,
        )
        stop = _handle_hooks_control(hooks, loop_state, checkpoint_commits)
        if stop and not loop_state.schedule_state.is_terminal:
            stop_reason = "hook_requested_stop"
            break

    assert loop_state.final_eval is not None and loop_state.best_eval is not None
    return EngineRunResult(
        run_status=RunStatus.STOPPED if stop_reason else RunStatus.COMPLETED,
        final_loop_state=loop_state,
        final_eval=loop_state.final_eval,
        best_eval=loop_state.best_eval,
        commit_history=tuple(commit_history),
        opt_history=tuple(opt_history),
        checkpoint_commits=tuple(checkpoint_commits),
        stop_reason=stop_reason,
        elapsed_seconds=time.perf_counter() - t0_wall,
        eval_protocol_digest=proto_digest,
    )
