"""Pure-stdlib strict JSON parsing and persisted record schema validation.

Owns strict JSON loading, strict persisted record reconstruction (EvalProtocol,
CandidateEval, Result, HardDecision), candidate input contract validation, and
opt-step/RNG/schedule/commit-prefix/compatibility validators. Depends only on
stdlib, contracts.base, and contracts.selection.
"""

from __future__ import annotations

import dataclasses
from functools import partial
import hashlib
import json
from typing import Any, Collection, Final, Literal, Mapping, Sequence

from hallucination_lab.contracts.base import (
    CandidateEval,
    Diagnostic,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    HardDecision,
    PrecisionPolicy,
    Result,
    SCHEMA_VERSION,
    VALID_MSA_SAMPLING_MODES,
    VALID_PRECISION_TIERS,
    _integrity_error,
    _is_finite_real_strict,
    _is_nonbool_int,
    _is_nonempty_plain_str,
    _is_plain_str,
    _is_strict_finite_real,
    _is_strict_int,
    _is_valid_sha256_hex_str,
    _validate_hard_aa_ids_sequence,
    canonical_typed_json_equal,
    sha256_canonical_json,
    thaw_json_value,
    validate_canonical_json_mapping,
)
from hallucination_lab.contracts.selection import select_final_and_best


# ---------------------------------------------------------------------------
# Strict JSON parsing
# ---------------------------------------------------------------------------

def _strict_json_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("Duplicate JSON object key.")
        out[k] = v
    return out


def _strict_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {token}.")


def loads_json_strict(
    text: str,
    *,
    field: str,
    phase: str = "integrity",
    error_code: ErrorCode = ErrorCode.INTEGRITY,
    impact: str | None = None,
    message_prefix: str = "Corrupt, duplicate-key, or non-finite JSON",
) -> Any:
    """Parse strict JSON rejecting duplicate keys and non-finite constants (NaN/Infinity).

    Shared across storage, reports, and optional config/API JSON loaders. Never echoes raw
    duplicate key names, raw JSON text, or arbitrary host paths in diagnostics.
    """
    eff_impact = (
        impact
        if impact is not None
        else (
            "Stored JSON record could not be parsed cleanly."
            if error_code == ErrorCode.INTEGRITY
            else "Input JSON document could not be parsed cleanly."
        )
    )
    if not isinstance(text, str):
        raise HallucinationLabError(
            Diagnostic(
                code=error_code,
                phase=phase,
                field=field,
                impact=eff_impact,
                message=f"{message_prefix} in {field} (TypeError).",
            )
        )
    try:
        return json.loads(
            text,
            object_pairs_hook=_strict_json_object_pairs_hook,
            parse_constant=_strict_json_constant,
        )
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=error_code,
                phase=phase,
                field=field,
                impact=eff_impact,
                message=f"{message_prefix} in {field} ({type(exc).__name__}).",
            )
        ) from exc


# ---------------------------------------------------------------------------
# Strict persisted record reconstruction
# ---------------------------------------------------------------------------

def reconstruct_eval_protocol_strict(
    doc: Mapping[str, Any],
    *,
    field: str = "config/eval_protocol.json",
    phase: str = "integrity",
) -> EvalProtocol:
    """Strictly reconstruct frozen ``EvalProtocol`` from JSON without ``bool->int`` or ``str()`` coercions."""
    def _err(sub_field: str, message: str) -> HallucinationLabError:
        return _integrity_error(phase, sub_field, "Persisted EvalProtocol record is invalid or tampered.", message)

    if not isinstance(doc, Mapping):
        raise _err(field, f"{field} must be a JSON object.")

    ver = doc.get("version")
    if not _is_nonbool_int(ver) or ver != SCHEMA_VERSION:
        raise _err(f"{field}.version", f"Invalid {field}.version ({ver!r}); expected {SCHEMA_VERSION}.")

    rec_cnt = doc.get("recycle_count")
    if not _is_nonbool_int(rec_cnt) or rec_cnt < 0:
        raise _err(f"{field}.recycle_count", f"Invalid {field}.recycle_count ({rec_cnt!r}).")

    pp_raw = doc.get("precision_policy")
    if not isinstance(pp_raw, Mapping):
        raise _err(f"{field}.precision_policy", f"{field}.precision_policy must be a mapping.")
    pp_ver = pp_raw.get("version", SCHEMA_VERSION)
    if not _is_nonbool_int(pp_ver) or pp_ver != SCHEMA_VERSION:
        raise _err(f"{field}.precision_policy.version", f"Invalid precision_policy.version ({pp_ver!r}).")
    if not isinstance(pp_raw.get("use_glu_kernel"), bool):
        raise _err(f"{field}.precision_policy.use_glu_kernel", "precision_policy.use_glu_kernel must be bool.")
    pp_tier_raw = pp_raw.get("tier", "native")
    if not isinstance(pp_tier_raw, str) or pp_tier_raw not in VALID_PRECISION_TIERS:
        raise _err(f"{field}.precision_policy.tier", f"Invalid precision_policy.tier ({pp_tier_raw!r}).")
    for pp_str_key in (
        "param_dtype",
        "model_weights_storage_dtype",
        "model_compute_dtype",
        "output_dtype",
        "loss_dtype",
        "matmul_precision",
        "flash_attention_implementation",
        "index_dtype",
        "mask_dtype",
        "policy_digest",
    ):
        pv = pp_raw.get(pp_str_key)
        if not isinstance(pv, str) or not pv.strip():
            raise _err(f"{field}.precision_policy.{pp_str_key}", f"Invalid precision_policy.{pp_str_key}.")

    for str_key in (
        "atomic_feature_mode",
        "eval_rng_policy",
        "eval_direction",
        "loss_id",
        "loss_version",
        "comparability_scope",
        "eval_protocol_digest",
    ):
        sv = doc.get(str_key)
        if not isinstance(sv, str) or not sv.strip():
            raise _err(f"{field}.{str_key}", f"Invalid {field}.{str_key}.")

    loss_params_raw = doc.get("loss_params", {})
    if not isinstance(loss_params_raw, Mapping):
        raise _err(f"{field}.loss_params", f"{field}.loss_params must be a mapping.")

    try:
        pp = PrecisionPolicy(
            tier=pp_tier_raw,  # type: ignore[arg-type]
            param_dtype=pp_raw["param_dtype"],
            model_weights_storage_dtype=pp_raw["model_weights_storage_dtype"],
            model_compute_dtype=pp_raw["model_compute_dtype"],
            output_dtype=pp_raw["output_dtype"],
            loss_dtype=pp_raw["loss_dtype"],
            matmul_precision=pp_raw["matmul_precision"],
            flash_attention_implementation=pp_raw["flash_attention_implementation"],
            use_glu_kernel=pp_raw["use_glu_kernel"],
            index_dtype=pp_raw["index_dtype"],
            mask_dtype=pp_raw["mask_dtype"],
            policy_digest=pp_raw["policy_digest"],
            version=pp_ver,
        )
        pp.verify_digest()
        plain_loss_params = validate_canonical_json_mapping(
            loss_params_raw,
            field=f"{field}.loss_params",
        )
        proto = EvalProtocol(
            atomic_feature_mode=doc["atomic_feature_mode"],
            recycle_count=rec_cnt,
            eval_rng_policy=doc["eval_rng_policy"],
            eval_direction=doc["eval_direction"],
            precision_policy=pp,
            loss_id=doc["loss_id"],
            loss_version=doc["loss_version"],
            loss_params=plain_loss_params,
            comparability_scope=doc["comparability_scope"],
            eval_protocol_digest=doc["eval_protocol_digest"],
            version=ver,
        )
        proto.verify_digest()
        return proto
    except HallucinationLabError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise _err(field, f"Invalid or tampered EvalProtocol record ({type(exc).__name__}).") from exc


def reconstruct_candidate_eval_strict(
    doc: Mapping[str, Any],
    *,
    field: str = "candidate_eval",
    phase: str = "integrity",
) -> CandidateEval:
    """Strictly reconstruct ``CandidateEval`` from JSON rejecting ``bool`` ints/reals and loose coercions."""
    def _err(sub_field: str, message: str) -> HallucinationLabError:
        return _integrity_error(phase, sub_field, "Persisted CandidateEval record is invalid or tampered.", message)

    if not isinstance(doc, Mapping):
        raise _err(field, f"{field} must be a JSON object.")

    ver = doc.get("version")
    if not _is_nonbool_int(ver) or ver != SCHEMA_VERSION:
        raise _err(f"{field}.version", f"Invalid {field}.version ({ver!r}); expected {SCHEMA_VERSION}.")

    cseq = doc.get("commit_seq")
    sstep = doc.get("source_step")
    if not _is_nonbool_int(cseq) or cseq < 0:
        raise _err(f"{field}.commit_seq", f"Invalid {field}.commit_seq ({cseq!r}).")
    if not _is_nonbool_int(sstep) or sstep < 0:
        raise _err(f"{field}.source_step", f"Invalid {field}.source_step ({sstep!r}).")

    cd = doc.get("candidate")
    if not isinstance(cd, Mapping):
        raise _err(f"{field}.candidate", f"{field}.candidate must be a mapping.")
    cand_ver = cd.get("version", SCHEMA_VERSION)
    if not _is_nonbool_int(cand_ver) or cand_ver != SCHEMA_VERSION:
        raise _err(f"{field}.candidate.version", f"Invalid candidate.version ({cand_ver!r}).")

    def _require_str_map(m: Any, sub_field: str, *, allow_empty_val: bool = False) -> dict[str, str]:
        if not isinstance(m, Mapping):
            raise _err(sub_field, f"{sub_field} must be a mapping.")
        out: dict[str, str] = {}
        for k, v in m.items():
            if not isinstance(k, str) or not k.strip():
                raise _err(sub_field, f"{sub_field} contains invalid key.")
            if not isinstance(v, str) or (not allow_empty_val and not v.strip()):
                raise _err(sub_field, f"{sub_field}[{k!r}] must be a string.")
            out[k] = v
        return out

    def _require_nested_str_map(m: Any, sub_field: str) -> dict[str, dict[str, str]]:
        if not isinstance(m, Mapping):
            raise _err(sub_field, f"{sub_field} must be a mapping.")
        out: dict[str, dict[str, str]] = {}
        for k, sub in m.items():
            if not isinstance(k, str) or not k.strip():
                raise _err(sub_field, f"{sub_field} contains invalid state key.")
            out[k] = _require_str_map(sub, f"{sub_field}.{k}", allow_empty_val=True)
        return out

    var_seqs = _require_str_map(cd.get("var_seqs"), f"{field}.candidate.var_seqs", allow_empty_val=True)
    state_chain_seqs = _require_nested_str_map(cd.get("state_chain_seqs"), f"{field}.candidate.state_chain_seqs")
    ligand_digests = _require_nested_str_map(cd.get("ligand_digests"), f"{field}.candidate.ligand_digests")
    alpha_dig = cd.get("alphabet_digest")
    seq_dig = cd.get("seq_digest")
    if not isinstance(alpha_dig, str) or not alpha_dig.strip():
        raise _err(f"{field}.candidate.alphabet_digest", "candidate.alphabet_digest must be a non-empty string.")
    if not isinstance(seq_dig, str) or not seq_dig.strip():
        raise _err(f"{field}.candidate.seq_digest", "candidate.seq_digest must be a non-empty string.")

    eval_score_raw = doc.get("eval_score")
    if not _is_finite_real_strict(eval_score_raw):
        raise _err(f"{field}.eval_score", f"{field}.eval_score must be a finite non-bool number.")

    raw_terms = doc.get("eval_terms")
    if not isinstance(raw_terms, Mapping):
        raise _err(f"{field}.eval_terms", f"{field}.eval_terms must be a mapping.")
    eval_terms: dict[str, float] = {}
    for tk, tv in raw_terms.items():
        if not isinstance(tk, str) or not tk.strip() or not _is_finite_real_strict(tv):
            raise _err(f"{field}.eval_terms", f"{field}.eval_terms has invalid key or non-finite/bool value.")
        eval_terms[tk] = float(tv)

    eval_direction = doc.get("eval_direction")
    if not isinstance(eval_direction, str) or eval_direction not in ("minimize", "maximize"):
        raise _err(f"{field}.eval_direction", f"Invalid {field}.eval_direction ({eval_direction!r}).")

    ep_dig = doc.get("eval_protocol_digest")
    if not isinstance(ep_dig, str) or not ep_dig.strip():
        raise _err(f"{field}.eval_protocol_digest", f"{field}.eval_protocol_digest must be a non-empty string.")

    topo_digs = _require_str_map(doc.get("topology_digests"), f"{field}.topology_digests")
    atom_digs = _require_str_map(doc.get("atom_map_digests"), f"{field}.atom_map_digests")
    ident_digs = _require_str_map(doc.get("identity_digests"), f"{field}.identity_digests")

    raw_drefs = doc.get("distogram_refs", {})
    if not isinstance(raw_drefs, Mapping):
        raise _err(f"{field}.distogram_refs", f"{field}.distogram_refs must be a mapping.")
    distogram_refs: dict[str, Any] = {}
    for sid, dval in raw_drefs.items():
        if not isinstance(sid, str) or not sid.strip():
            raise _err(f"{field}.distogram_refs", f"{field}.distogram_refs contains invalid state key.")
        if not isinstance(dval, Mapping):
            raise _err(f"{field}.distogram_refs.{sid}", f"{field}.distogram_refs.{sid} must be a mapping.")
        distogram_refs[sid] = validate_canonical_json_mapping(dval, field=f"{field}.distogram_refs.{sid}")

    if "cache_hit" in doc:
        cache_hit = doc.get("cache_hit")
        if not isinstance(cache_hit, bool):
            raise _err(f"{field}.cache_hit", f"{field}.cache_hit must be a boolean.")
    else:
        cache_hit = False

    try:
        cand = DiscreteCandidate(
            var_seqs=var_seqs,
            state_chain_seqs=state_chain_seqs,
            ligand_digests=ligand_digests,
            alphabet_digest=alpha_dig,
            seq_digest=seq_dig,
            version=cand_ver,
        )
        cand.verify_digest()
        return CandidateEval(
            commit_seq=cseq,
            source_step=sstep,
            candidate=cand,
            eval_score=float(eval_score_raw),
            eval_terms=eval_terms,
            eval_direction=eval_direction,
            eval_protocol_digest=ep_dig,
            topology_digests=topo_digs,
            atom_map_digests=atom_digs,
            identity_digests=ident_digs,
            distogram_refs=distogram_refs,
            cache_hit=cache_hit,
            version=ver,
        )
    except HallucinationLabError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise _err(field, f"Invalid or tampered CandidateEval record ({type(exc).__name__}).") from exc


def reconstruct_result_strict(
    doc: Mapping[str, Any],
    *,
    field: str = "result",
    phase: str = "integrity",
) -> Result:
    """Strictly reconstruct ``Result`` from JSON rejecting ``bool`` ints and loose coercions."""
    def _err(sub_field: str, message: str) -> HallucinationLabError:
        return _integrity_error(phase, sub_field, "Persisted Result record is invalid or tampered.", message)

    if not isinstance(doc, Mapping):
        raise _err(field, f"{field} must be a JSON object.")

    ver = doc.get("version")
    if not _is_nonbool_int(ver) or ver != SCHEMA_VERSION:
        raise _err(f"{field}.version", f"Invalid {field}.version ({ver!r}); expected {SCHEMA_VERSION}.")

    rid = doc.get("result_id")
    if not isinstance(rid, str) or not rid.strip():
        raise _err(f"{field}.result_id", f"{field}.result_id must be a non-empty string.")

    role = doc.get("role")
    if not isinstance(role, str) or role not in ("final", "best"):
        raise _err(f"{field}.role", f"Invalid {field}.role ({role!r}).")

    cseq = doc.get("commit_seq")
    if not _is_nonbool_int(cseq) or cseq < 0:
        raise _err(f"{field}.commit_seq", f"Invalid {field}.commit_seq ({cseq!r}).")

    comp_scope = doc.get("comparability_scope")
    if not isinstance(comp_scope, str) or not comp_scope.strip():
        raise _err(f"{field}.comparability_scope", f"{field}.comparability_scope must be a non-empty string.")

    avail = doc.get("available")
    if not isinstance(avail, bool):
        raise _err(f"{field}.available", f"{field}.available must be a boolean.")

    vscope = doc.get("valid_scope")
    if not isinstance(vscope, str) or not vscope.strip():
        raise _err(f"{field}.valid_scope", f"{field}.valid_scope must be a non-empty string.")

    ce_raw = doc.get("candidate_eval")
    if not isinstance(ce_raw, Mapping):
        raise _err(f"{field}.candidate_eval", f"{field}.candidate_eval must be a mapping.")
    ev = reconstruct_candidate_eval_strict(ce_raw, field=f"{field}.candidate_eval", phase=phase)
    if ev.commit_seq != cseq:
        raise _err(
            f"{field}.candidate_eval.commit_seq",
            f"{field}.candidate_eval.commit_seq ({ev.commit_seq}) disagrees with {field}.commit_seq ({cseq}).",
        )
    try:
        return Result(
            version=ver,
            result_id=rid,
            role=role,
            commit_seq=cseq,
            candidate_eval=ev,
            comparability_scope=comp_scope,
            available=avail,
            valid_scope=vscope,
        )
    except (TypeError, ValueError) as exc:
        raise _err(field, f"Invalid or tampered Result record ({type(exc).__name__}).") from exc


def reconstruct_hard_decision_strict(
    doc: Mapping[str, Any],
    *,
    field: str = "hard_decision",
    phase: str = "integrity",
) -> HardDecision:
    """Strictly reconstruct ``HardDecision`` from persisted JSON without lossy ``int()``/``str()`` casts."""
    def _err(sub_field: str, message: str) -> HallucinationLabError:
        return _integrity_error(phase, sub_field, "Persisted HardDecision record is invalid or tampered.", message)

    if not isinstance(doc, Mapping):
        raise _err(field, f"{field} must be a JSON object.")

    ver = doc.get("version")
    if not _is_strict_int(ver) or ver != SCHEMA_VERSION:
        raise _err(f"{field}.version", f"Invalid {field}.version ({ver!r}); expected integer {SCHEMA_VERSION}.")

    step_idx = doc.get("step_index")
    if not _is_strict_int(step_idx) or step_idx < 0:
        raise _err(f"{field}.step_index", f"Invalid {field}.step_index ({step_idx!r}); expected non-negative integer.")

    raw_ids = doc.get("var_hard_aa_ids")
    if not isinstance(raw_ids, Mapping):
        raise _err(f"{field}.var_hard_aa_ids", f"{field}.var_hard_aa_ids must be a mapping.")
    parsed_ids: dict[str, tuple[int, ...]] = {}
    for k, v in raw_ids.items():
        if not _is_nonempty_plain_str(k):
            raise _err(f"{field}.var_hard_aa_ids", f"{field}.var_hard_aa_ids keys must be non-empty strings.")
        try:
            parsed_ids[k] = _validate_hard_aa_ids_sequence(v, var_id=k, allow_array_like=False)
        except ValueError as exc:
            raise _err(f"{field}.var_hard_aa_ids.{k}", f"Invalid integer sequence in {field}.var_hard_aa_ids.") from exc

    cand_raw = doc.get("discrete_candidate")
    validated_cand = validate_candidate_input_contract(
        cand_raw,
        field_prefix=f"{field}.discrete_candidate",
        phase_version=phase,
        phase_schema=phase,
        error_code=ErrorCode.INTEGRITY,
        require_version_key=True,
        require_full_record=True,
    )
    if validated_cand is None or validated_cand.form != "full_mapping":
        raise _err(f"{field}.discrete_candidate", f"{field}.discrete_candidate must be a full candidate mapping.")
    try:
        cand = DiscreteCandidate(
            version=validated_cand.version,
            var_seqs=validated_cand.var_seqs,
            state_chain_seqs=validated_cand.state_chain_seqs or {},
            ligand_digests=validated_cand.ligand_digests or {},
            alphabet_digest=validated_cand.alphabet_digest or "",
            seq_digest=validated_cand.seq_digest or "",
        )
        cand.verify_digest()
    except (TypeError, ValueError) as exc:
        raise _err(
            f"{field}.discrete_candidate",
            f"Invalid or tampered discrete_candidate in {field} ({type(exc).__name__}).",
        ) from exc

    proj_mode = doc.get("projection_mode")
    if not _is_plain_str(proj_mode) or proj_mode not in ("logits_argmax", "probs_argmax"):
        raise _err(f"{field}.projection_mode", f"Invalid {field}.projection_mode.")

    sched_dig = doc.get("schedule_digest")
    if not _is_nonempty_plain_str(sched_dig):
        raise _err(f"{field}.schedule_digest", f"{field}.schedule_digest must be a non-empty string.")
    rng_dig = doc.get("rng_key_digest")
    if not _is_nonempty_plain_str(rng_dig):
        raise _err(f"{field}.rng_key_digest", f"{field}.rng_key_digest must be a non-empty string.")
    dec_dig = doc.get("decision_digest")
    if not _is_nonempty_plain_str(dec_dig):
        raise _err(f"{field}.decision_digest", f"{field}.decision_digest must be a non-empty string.")

    try:
        hd = HardDecision(
            version=ver,
            step_index=step_idx,
            var_hard_aa_ids=parsed_ids,
            discrete_candidate=cand,
            projection_mode=proj_mode,  # type: ignore[arg-type]
            schedule_digest=sched_dig,
            rng_key_digest=rng_dig,
            decision_digest=dec_dig,
        )
        hd.verify_digest()
        return hd
    except (TypeError, ValueError) as exc:
        raise _err(field, f"Invalid or tampered HardDecision ({type(exc).__name__}).") from exc


# ---------------------------------------------------------------------------
# Candidate input contract validation
# ---------------------------------------------------------------------------

_PURE_CANDIDATE_KEYS: Final[frozenset[str]] = frozenset({"version", "var_seqs"})

_FULL_CANDIDATE_REQUIRED_KEYS: Final[frozenset[str]] = frozenset({
    "var_seqs",
    "state_chain_seqs",
    "ligand_digests",
    "alphabet_digest",
    "seq_digest",
})
_FULL_CANDIDATE_ALLOWED_KEYS: Final[frozenset[str]] = _FULL_CANDIDATE_REQUIRED_KEYS | frozenset({"version"})


@dataclasses.dataclass(frozen=True, kw_only=True)
class ValidatedCandidateInput:
    """Result of pure-contract candidate validation (typed object or raw mapping)."""

    form: Literal["typed", "full_mapping", "var_seqs"]
    version: int
    candidate: DiscreteCandidate | None = None
    var_seqs: Mapping[str, str] = dataclasses.field(default_factory=dict)
    state_chain_seqs: Mapping[str, Mapping[str, str]] | None = None
    ligand_digests: Mapping[str, Mapping[str, str]] | None = None
    alphabet_digest: str | None = None
    seq_digest: str | None = None


def validate_candidate_version_contract(
    cand_raw: Any,
    *,
    field_prefix: str = "inputs.candidate",
    phase: str = "config.version",
    error_code: ErrorCode = ErrorCode.CONFIG,
) -> int:
    """Validate candidate ``version`` consistently across ``DiscreteCandidate`` and raw mappings.

    Enforces strict non-bool ``int == SCHEMA_VERSION`` (rejecting ``True``, ``1.0``, ``"1"``, etc.).
    Returns ``SCHEMA_VERSION`` when ``cand_raw`` is ``None``, a mapping without ``"version"``,
    or a non-mapping/non-candidate value (handled during structural candidate validation).
    """
    if cand_raw is None:
        return SCHEMA_VERSION
    if isinstance(cand_raw, DiscreteCandidate):
        raw_ver = cand_raw.version
    elif isinstance(cand_raw, Mapping) and "version" in cand_raw:
        raw_ver = cand_raw["version"]
    else:
        return SCHEMA_VERSION
    if not _is_strict_int(raw_ver) or raw_ver != SCHEMA_VERSION:
        raise HallucinationLabError(
            Diagnostic(
                code=error_code,
                phase=phase,
                field=f"{field_prefix}.version",
                impact="Unsupported or malformed candidate schema version.",
                message=f"Unsupported candidate schema version; expected integer {SCHEMA_VERSION}.",
            )
        )
    return raw_ver


def validate_candidate_input_contract(
    cand_raw: Any,
    *,
    field_prefix: str = "inputs.candidate",
    phase_version: str = "config.version",
    phase_schema: str = "config.candidate",
    error_code: ErrorCode = ErrorCode.CONFIG,
    require_version_key: bool = False,
    require_full_record: bool = False,
) -> ValidatedCandidateInput | None:
    """Single shared pure-contract validator for ``DiscreteCandidate`` objects and raw mappings.

    Enforces identical version and deterministic alphabetical multi-field validation order
    (``alphabet_digest`` < ``ligand_digests`` < ``seq_digest`` < ``state_chain_seqs`` < ``var_seqs``)
    across typed and mapping inputs, including post-init mutated ``DiscreteCandidate`` objects.
    Does not perform cryptographic ``seq_digest`` comparison (performed later during integrity validation).
    """
    if cand_raw is None:
        return None

    def _err(field: str, message: str, *, phase: str = phase_schema) -> HallucinationLabError:
        return HallucinationLabError(
            Diagnostic(
                code=error_code,
                phase=phase,
                field=field,
                impact="Candidate input violates contract schema or declared types.",
                message=message,
            )
        )

    def _val_str_map(raw: Any, field: str) -> dict[str, str]:
        if not isinstance(raw, Mapping):
            raise _err(field, f"Candidate field {field} must be a string-to-string mapping.")
        out: dict[str, str] = {}
        for k, v in raw.items():
            if not _is_plain_str(k) or not _is_plain_str(v):
                raise _err(field, f"Candidate field {field} must map string keys to string values.")
            out[k] = v
        return out

    def _val_nested_str_map(raw: Any, field: str) -> dict[str, dict[str, str]]:
        if not isinstance(raw, Mapping):
            raise _err(field, f"Candidate field {field} must be a nested state-to-chain string mapping.")
        out: dict[str, dict[str, str]] = {}
        for s_id, inner in raw.items():
            if not _is_plain_str(s_id) or not isinstance(inner, Mapping):
                raise _err(field, f"Candidate field {field} must map string state_id to chain string mapping.")
            inner_out: dict[str, str] = {}
            for c_id, val in inner.items():
                if not _is_plain_str(c_id) or not _is_plain_str(val):
                    raise _err(field, f"Candidate field {field} inner entries must map string chain_id to string value.")
                inner_out[c_id] = val
            out[s_id] = inner_out
        return out

    if isinstance(cand_raw, DiscreteCandidate):
        cand_ver = validate_candidate_version_contract(
            cand_raw,
            field_prefix=field_prefix,
            phase=phase_version,
            error_code=error_code,
        )
        # Strict alphabetical multi-field order matching mapping path
        alpha_dig = cand_raw.alphabet_digest
        if not _is_nonempty_plain_str(alpha_dig):
            raise _err(f"{field_prefix}.alphabet_digest", "Candidate alphabet_digest must be a non-empty string.")
        ligand_digests = _val_nested_str_map(cand_raw.ligand_digests, f"{field_prefix}.ligand_digests")
        seq_dig = cand_raw.seq_digest
        if not _is_nonempty_plain_str(seq_dig):
            raise _err(f"{field_prefix}.seq_digest", "Candidate seq_digest must be a non-empty string.")
        state_chain_seqs = _val_nested_str_map(cand_raw.state_chain_seqs, f"{field_prefix}.state_chain_seqs")
        var_seqs = _val_str_map(cand_raw.var_seqs, f"{field_prefix}.var_seqs")
        return ValidatedCandidateInput(
            form="typed",
            version=cand_ver,
            candidate=cand_raw,
            var_seqs=var_seqs,
            state_chain_seqs=state_chain_seqs,
            ligand_digests=ligand_digests,
            alphabet_digest=alpha_dig,
            seq_digest=seq_dig,
        )

    if not isinstance(cand_raw, Mapping):
        raise _err(field_prefix, "Candidate must be a DiscreteCandidate or mapping containing 'var_seqs'.")
    if any(not _is_plain_str(k) for k in cand_raw.keys()):
        raise _err(field_prefix, "Candidate mapping keys must be strings.")

    if require_version_key and "version" not in cand_raw:
        raise _err(
            f"{field_prefix}.version",
            f"Candidate record missing required version ({SCHEMA_VERSION}).",
            phase=phase_version,
        )
    cand_ver = validate_candidate_version_contract(
        cand_raw,
        field_prefix=field_prefix,
        phase=phase_version,
        error_code=error_code,
    )
    keys = frozenset(cand_raw.keys())
    if not keys.issubset(_FULL_CANDIDATE_ALLOWED_KEYS):
        raise _err(field_prefix, "Candidate mapping contains unsupported fields.")

    if not require_full_record and keys.issubset(_PURE_CANDIDATE_KEYS):
        if "var_seqs" not in cand_raw:
            raise _err(field_prefix, "Candidate mapping must contain a 'var_seqs' table mapping var_id -> AA sequence.")
        var_seqs = _val_str_map(cand_raw["var_seqs"], f"{field_prefix}.var_seqs")
        return ValidatedCandidateInput(
            form="var_seqs",
            version=cand_ver,
            candidate=None,
            var_seqs=var_seqs,
        )

    if not _FULL_CANDIDATE_REQUIRED_KEYS.issubset(keys):
        raise _err(field_prefix, "Full candidate record is missing required identity fields.")

    # Strict alphabetical multi-field order: alphabet_digest < ligand_digests < seq_digest < state_chain_seqs < var_seqs
    alpha_dig = cand_raw["alphabet_digest"]
    if not _is_nonempty_plain_str(alpha_dig):
        raise _err(f"{field_prefix}.alphabet_digest", "Candidate alphabet_digest must be a non-empty string.")
    ligand_digests = _val_nested_str_map(cand_raw["ligand_digests"], f"{field_prefix}.ligand_digests")
    seq_dig = cand_raw["seq_digest"]
    if not _is_nonempty_plain_str(seq_dig):
        raise _err(f"{field_prefix}.seq_digest", "Candidate seq_digest must be a non-empty string.")
    state_chain_seqs = _val_nested_str_map(cand_raw["state_chain_seqs"], f"{field_prefix}.state_chain_seqs")
    var_seqs = _val_str_map(cand_raw["var_seqs"], f"{field_prefix}.var_seqs")
    return ValidatedCandidateInput(
        form="full_mapping",
        version=cand_ver,
        candidate=None,
        var_seqs=var_seqs,
        state_chain_seqs=state_chain_seqs,
        ligand_digests=ligand_digests,
        alphabet_digest=alpha_dig,
        seq_digest=seq_dig,
    )


# ---------------------------------------------------------------------------
# Optimization step, RNG state, schedule state, commit prefix, and compatibility checks
# ---------------------------------------------------------------------------

def validate_opt_step_record(
    step_obj: Any,
    *,
    expected_source_step: int,
    field: str,
    phase: str = "integrity",
) -> dict[str, Any]:
    """Single shared pure-contract validator for one persisted ``opt_steps/step_XXXXXX.json`` record.

    Reused across ``results/reports.py``, ``storage/`` (write/verify/snapshot), and ``runtime/lifecycle.py`` (resume).
    """
    def _err(message: str) -> HallucinationLabError:
        return _integrity_error(
            phase,
            field,
            "Persisted optimization step record is missing required fields or tampered.",
            message,
        )

    if not _is_nonbool_int(expected_source_step) or expected_source_step < 0:
        raise _err(f"Invalid expected_source_step ({expected_source_step!r}).")
    if not isinstance(step_obj, Mapping):
        raise _err(f"Optimization step record {field} must be a JSON object.")

    step_ver = step_obj.get("version")
    if not _is_nonbool_int(step_ver) or step_ver != SCHEMA_VERSION:
        raise _err(f"Optimization step record {field} has invalid version ({step_ver!r}); expected {SCHEMA_VERSION}.")

    disk_step = step_obj.get("source_step")
    if not _is_nonbool_int(disk_step) or disk_step != expected_source_step:
        raise _err(
            f"Optimization step record {field} source_step ({disk_step!r}) disagrees with expected step {expected_source_step}."
        )

    disk_cseq = step_obj.get("commit_seq")
    if not _is_nonbool_int(disk_cseq) or disk_cseq != expected_source_step + 1:
        raise _err(
            f"Optimization step record {field} commit_seq ({disk_cseq!r}) must equal resulting commit {expected_source_step + 1}."
        )

    if not _is_finite_real_strict(step_obj.get("opt_loss")):
        raise _err(f"Optimization step record {field} has invalid or non-finite opt_loss.")

    raw_terms = step_obj.get("opt_terms")
    if not isinstance(raw_terms, Mapping) or any(
        not isinstance(tk, str) or not tk.strip() or not _is_finite_real_strict(tv)
        for tk, tv in raw_terms.items()
    ):
        raise _err(f"Optimization step record {field} has invalid opt_terms mapping.")

    for req_str_key in ("phase_id", "seq_rep_mode", "atomic_feature_mode"):
        sval = step_obj.get(req_str_key)
        if not isinstance(sval, str) or not sval.strip():
            raise _err(f"Optimization step record {field} is missing valid non-empty {req_str_key}.")

    rec_cnt = step_obj.get("recycle_count")
    if not _is_nonbool_int(rec_cnt) or rec_cnt < 0:
        raise _err(f"Optimization step record {field} has invalid recycle_count ({rec_cnt!r}).")

    grec = step_obj.get("grad_record")
    if grec is not None and not isinstance(grec, Mapping):
        raise _err(f"Optimization step record {field} has invalid grad_record.")

    return thaw_json_value(step_obj)


PRNG_DERIVATION_TAG: Final[str] = "sha256_prng_v1"

_RNG_STATE_REQUIRED_KEYS: Final[frozenset[str]] = frozenset({
    "version",
    "derivation",
    "root_seed",
    "step_index",
    "rep_key_digest",
})

_SCHEDULE_STATE_REQUIRED_KEYS: Final[frozenset[str]] = frozenset({
    "version",
    "step_index",
    "total_steps",
    "is_terminal",
    "phase_id",
    "rep_params",
    "atomic_feature_mode",
    "recycle_count",
    "recycle_grad_mode",
    "loss_params",
    "opt_params",
    "internal_state",
    "schedule_digest",
})

_SCHEDULE_REP_PARAMS_REQUIRED_KEYS: Final[frozenset[str]] = frozenset({
    "mode",
    "alpha",
    "temperature",
    "soft_weight",
    "hard_weight",
    "bias_placement",
    "discrete_projection_mode",
    "ste_backend",
    "logits_mask_zero",
    "token_seq_source",
    "msa_query_source",
    "profile_source",
    "msa_query_grad",
    "profile_grad",
})

_SCHEDULE_ADAPTIVE_PLATEAU_KEYS: Final[frozenset[str]] = frozenset({
    "best_opt_loss",
    "plateau_count",
    "lr_multiplier",
    "last_obs_step",
})
_VALID_SEQ_REP_MODES: Final[frozenset[str]] = frozenset({"logits", "soft", "hard"})
_VALID_ATOMIC_FEATURE_MODES: Final[frozenset[str]] = frozenset({"dynamic_argmax", "fixed_x"})
_VALID_RECYCLE_GRAD_MODES: Final[frozenset[str]] = frozenset({"full", "last_only"})
_VALID_BIAS_PLACEMENTS: Final[frozenset[str]] = frozenset({"pre_temp", "post_temp"})
_VALID_PROJECTION_MODES: Final[frozenset[str]] = frozenset({"logits_argmax", "probs_argmax"})
_VALID_STE_BACKENDS: Final[frozenset[str]] = frozenset({"softmax", "identity", "none"})

_VALID_SEQ_CHANNEL_SOURCES: Final[frozenset[str]] = frozenset({
    "pseudo",
    "soft",
    "pssm",
    "hard_ste",
    "hard_stop",
})
_VALID_TERMINAL_RULES: Final[frozenset[str]] = frozenset({"explicit", "last_phase_end"})


def compute_step_rep_key_digest(root_seed: int, step_index: int) -> str:
    """Pure-stdlib canonical ``rep_key_digest`` for ``(root_seed, step_index)`` matching ``engine/loop.py``."""
    if not _is_strict_int(root_seed):
        raise ValueError(f"root_seed must be a non-bool int, got {type(root_seed).__name__}.")
    if not _is_strict_int(step_index) or step_index < 0:
        raise ValueError(f"step_index must be a non-bool int >= 0, got {type(step_index).__name__}.")
    raw_payload = f"rep_v1|{root_seed}|{step_index}".encode("utf-8")
    rep_u32 = int.from_bytes(hashlib.sha256(raw_payload).digest()[:4], "big", signed=False)
    return sha256_canonical_json({
        "derivation": PRNG_DERIVATION_TAG,
        "domain": "rep_v1",
        "root_seed": root_seed,
        "step_index": step_index,
        "seed_u32": rep_u32,
    })


def validate_persisted_rng_state_strict(
    doc: Any,
    *,
    expected_root_seed: int | None = None,
    expected_step_index: int | None = None,
    expected_rep_key_digest: str | None = None,
    field: str = "rng_state",
    phase: str = "integrity",
) -> dict[str, Any]:
    """Strictly validate persisted v1 ``rng_state.json`` without implicit bool/float/str coercions.

    Shared pure-stdlib contract rule for ``storage/`` (publish/write, disk verify, snapshot load)
    and ``runtime/lifecycle.py`` (resume pre-verification before entering locked ``engine/loop.py``).
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(doc, Mapping):
        raise _err(field, "Persisted rng_state must be a JSON object.", f"{field} must be a mapping.")

    for k in doc.keys():
        if not _is_plain_str(k) or k not in _RNG_STATE_REQUIRED_KEYS:
            raise _err(
                field,
                "Persisted rng_state contains unknown or non-string keys.",
                f"{field} contains unexpected key(s) outside the v1 RNG state schema.",
            )

    ver = doc.get("version")
    if not _is_strict_int(ver) or ver != SCHEMA_VERSION:
        raise _err(
            f"{field}.version",
            "Persisted rng_state has missing, non-integer, or unsupported version.",
            f"{field}.version must be integer {SCHEMA_VERSION}.",
        )

    deriv = doc.get("derivation")
    if not _is_plain_str(deriv) or deriv != PRNG_DERIVATION_TAG:
        raise _err(
            f"{field}.derivation",
            "Persisted rng_state has missing or unsupported PRNG derivation tag.",
            f"{field}.derivation must equal {PRNG_DERIVATION_TAG!r}.",
        )

    rseed = doc.get("root_seed")
    if not _is_strict_int(rseed):
        raise _err(
            f"{field}.root_seed",
            "Persisted rng_state root_seed must be a non-bool integer.",
            f"{field}.root_seed must be a strict non-bool integer.",
        )
    if expected_root_seed is not None:
        if not _is_strict_int(expected_root_seed) or rseed != expected_root_seed:
            raise _err(
                f"{field}.root_seed",
                "Persisted rng_state root_seed disagrees with job root_seed.",
                f"{field}.root_seed disagrees with expected root_seed.",
            )

    sidx = doc.get("step_index")
    if not _is_strict_int(sidx) or sidx < 0:
        raise _err(
            f"{field}.step_index",
            "Persisted rng_state step_index must be a non-negative non-bool integer.",
            f"{field}.step_index must be a non-negative integer.",
        )
    if expected_step_index is not None:
        if not _is_strict_int(expected_step_index) or sidx != expected_step_index:
            raise _err(
                f"{field}.step_index",
                "Persisted rng_state step_index disagrees with snapshot step_index.",
                f"{field}.step_index ({sidx}) disagrees with expected step_index ({expected_step_index}).",
            )

    rdig = doc.get("rep_key_digest")
    if not _is_valid_sha256_hex_str(rdig):
        raise _err(
            f"{field}.rep_key_digest",
            "Persisted rng_state rep_key_digest must be a 64-hex SHA-256 digest.",
            f"{field}.rep_key_digest is missing or malformed.",
        )
    expected_derived = compute_step_rep_key_digest(rseed, sidx)
    if rdig != expected_derived:
        raise _err(
            f"{field}.rep_key_digest",
            "Persisted rng_state rep_key_digest disagrees with canonical PRNG derivation.",
            f"{field}.rep_key_digest does not match canonical sha256_prng_v1 derivation.",
        )
    if expected_rep_key_digest is not None and rdig != expected_rep_key_digest:
        raise _err(
            f"{field}.rep_key_digest",
            "Persisted rng_state rep_key_digest disagrees with snapshot HardDecision rng_key_digest.",
            f"{field}.rep_key_digest disagrees with HardDecision rng_key_digest.",
        )

    return {
        "version": ver,
        "derivation": deriv,
        "root_seed": rseed,
        "step_index": sidx,
        "rep_key_digest": rdig,
    }


def validate_persisted_schedule_state_strict(
    doc: Any,
    *,
    expected_step_index: int | None = None,
    expected_total_steps: int | None = None,
    expected_schedule_digest: str | None = None,
    has_schedule_extra_arrays: bool = False,
    field: str = "schedule_state",
    phase: str = "integrity",
) -> dict[str, Any]:
    """Strictly validate persisted v1 ``schedule_state.json`` without implicit int/bool/float coercions.

    Shared pure-stdlib contract rule for ``storage/`` (publish/write, disk verify, snapshot load)
    and ``runtime/lifecycle.py`` (resume pre-verification before entering locked ``engine/schedule.py``).
    Preserves custom ``loss_params`` / ``opt_params`` / non-built-in ``internal_state`` finite JSON
    values, ``total_steps == 0``, early snapshots ``0 <= step_index < total_steps``, phased/explicit
    terminal rules, and ``adaptive_plateau`` nullable fields.
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(doc, Mapping):
        raise _err(field, "Persisted schedule_state must be a JSON object.", f"{field} must be a mapping.")

    for k in doc.keys():
        if not _is_plain_str(k) or k not in _SCHEDULE_STATE_REQUIRED_KEYS:
            raise _err(
                field,
                "Persisted schedule_state contains unknown or non-string keys.",
                f"{field} contains unexpected key(s) outside the v1 ScheduleState schema.",
            )

    ver = doc.get("version")
    if not _is_strict_int(ver) or ver != SCHEMA_VERSION:
        raise _err(
            f"{field}.version",
            "Persisted schedule_state has missing, non-integer, or unsupported version.",
            f"{field}.version must be integer {SCHEMA_VERSION}.",
        )

    total_steps = doc.get("total_steps")
    if not _is_strict_int(total_steps) or total_steps < 0:
        raise _err(
            f"{field}.total_steps",
            "Persisted schedule_state total_steps must be a non-negative non-bool integer.",
            f"{field}.total_steps must be a non-negative integer.",
        )
    if expected_total_steps is not None:
        if not _is_strict_int(expected_total_steps) or total_steps != expected_total_steps:
            raise _err(
                f"{field}.total_steps",
                "Persisted schedule_state total_steps disagrees with configured schedule budget.",
                f"{field}.total_steps ({total_steps}) disagrees with expected total_steps ({expected_total_steps}).",
            )

    step_index = doc.get("step_index")
    if not _is_strict_int(step_index) or not (0 <= step_index <= total_steps):
        raise _err(
            f"{field}.step_index",
            "Persisted schedule_state step_index must be an integer in closed interval [0, total_steps].",
            f"{field}.step_index must be an integer in [0, {total_steps}].",
        )
    if expected_step_index is not None:
        if not _is_strict_int(expected_step_index) or step_index != expected_step_index:
            raise _err(
                f"{field}.step_index",
                "Persisted schedule_state step_index disagrees with snapshot step_index.",
                f"{field}.step_index ({step_index}) disagrees with expected step_index ({expected_step_index}).",
            )

    is_terminal = doc.get("is_terminal")
    expected_terminal = step_index == total_steps
    if not isinstance(is_terminal, bool) or is_terminal is not expected_terminal:
        raise _err(
            f"{field}.is_terminal",
            "Persisted schedule_state is_terminal must be a boolean matching (step_index == total_steps).",
            f"{field}.is_terminal must be boolean {expected_terminal!r} for step_index={step_index}, total_steps={total_steps}.",
        )

    phase_id = doc.get("phase_id")
    if not _is_nonempty_plain_str(phase_id):
        raise _err(
            f"{field}.phase_id",
            "Persisted schedule_state phase_id must be a non-empty string.",
            f"{field}.phase_id must be a non-empty plain string.",
        )

    afm = doc.get("atomic_feature_mode")
    if not _is_plain_str(afm) or afm not in _VALID_ATOMIC_FEATURE_MODES:
        raise _err(
            f"{field}.atomic_feature_mode",
            "Persisted schedule_state has unsupported atomic_feature_mode.",
            f"{field}.atomic_feature_mode must be one of {sorted(_VALID_ATOMIC_FEATURE_MODES)}.",
        )

    rec_count = doc.get("recycle_count")
    if not _is_strict_int(rec_count) or rec_count < 0:
        raise _err(
            f"{field}.recycle_count",
            "Persisted schedule_state recycle_count must be a non-negative non-bool integer.",
            f"{field}.recycle_count must be a non-negative integer.",
        )

    rec_grad = doc.get("recycle_grad_mode")
    if not _is_plain_str(rec_grad) or rec_grad not in _VALID_RECYCLE_GRAD_MODES:
        raise _err(
            f"{field}.recycle_grad_mode",
            "Persisted schedule_state has unsupported recycle_grad_mode.",
            f"{field}.recycle_grad_mode must be one of {sorted(_VALID_RECYCLE_GRAD_MODES)}.",
        )

    rp_raw = doc.get("rep_params")
    if not isinstance(rp_raw, Mapping):
        raise _err(
            f"{field}.rep_params",
            "Persisted schedule_state rep_params must be a JSON object.",
            f"{field}.rep_params must be a mapping.",
        )
    for rk in rp_raw.keys():
        if not _is_plain_str(rk) or rk not in _SCHEDULE_REP_PARAMS_REQUIRED_KEYS:
            raise _err(
                f"{field}.rep_params",
                "Persisted schedule_state rep_params contains unknown or non-string keys.",
                f"{field}.rep_params contains unexpected key(s) outside the v1 schema.",
            )

    rp_mode = rp_raw.get("mode")
    if not _is_plain_str(rp_mode) or rp_mode not in _VALID_SEQ_REP_MODES:
        raise _err(
            f"{field}.rep_params.mode",
            "Persisted schedule_state rep_params.mode is missing or unsupported.",
            f"{field}.rep_params.mode must be one of {sorted(_VALID_SEQ_REP_MODES)}.",
        )

    rp_alpha = rp_raw.get("alpha")
    if not _is_strict_finite_real(rp_alpha) or float(rp_alpha) <= 0.0:
        raise _err(
            f"{field}.rep_params.alpha",
            "Persisted schedule_state rep_params.alpha must be a finite positive real number.",
            f"{field}.rep_params.alpha must be a finite number > 0.",
        )

    rp_temp = rp_raw.get("temperature")
    if not _is_strict_finite_real(rp_temp) or float(rp_temp) <= 0.0:
        raise _err(
            f"{field}.rep_params.temperature",
            "Persisted schedule_state rep_params.temperature must be a finite positive real number.",
            f"{field}.rep_params.temperature must be a finite number > 0.",
        )

    rp_soft = rp_raw.get("soft_weight")
    if not _is_strict_finite_real(rp_soft) or not (0.0 <= float(rp_soft) <= 1.0):
        raise _err(
            f"{field}.rep_params.soft_weight",
            "Persisted schedule_state rep_params.soft_weight must be a finite real number in [0, 1].",
            f"{field}.rep_params.soft_weight must be a finite number in [0, 1].",
        )

    rp_hard = rp_raw.get("hard_weight")
    if not _is_strict_finite_real(rp_hard) or not (0.0 <= float(rp_hard) <= 1.0):
        raise _err(
            f"{field}.rep_params.hard_weight",
            "Persisted schedule_state rep_params.hard_weight must be a finite real number in [0, 1].",
            f"{field}.rep_params.hard_weight must be a finite number in [0, 1].",
        )

    soft_f = float(rp_soft)
    hard_f = float(rp_hard)
    if rp_mode == "logits" and (hard_f != 0.0 or soft_f >= 1.0):
        raise _err(
            f"{field}.rep_params",
            "Persisted rep_params weights are inconsistent with mode=logits.",
            f"{field}.rep_params mode=logits requires hard_weight==0 and soft_weight<1.",
        )
    if rp_mode == "soft" and (soft_f != 1.0 or hard_f != 0.0):
        raise _err(
            f"{field}.rep_params",
            "Persisted rep_params weights are inconsistent with mode=soft.",
            f"{field}.rep_params mode=soft requires soft_weight==1 and hard_weight==0.",
        )
    if rp_mode == "hard" and hard_f <= 0.0:
        raise _err(
            f"{field}.rep_params",
            "Persisted rep_params weights are inconsistent with mode=hard.",
            f"{field}.rep_params mode=hard requires hard_weight>0.",
        )

    rp_bias = rp_raw.get("bias_placement")
    if not _is_plain_str(rp_bias) or rp_bias not in _VALID_BIAS_PLACEMENTS:
        raise _err(
            f"{field}.rep_params.bias_placement",
            "Persisted schedule_state rep_params.bias_placement is invalid.",
            f"{field}.rep_params.bias_placement must be one of {sorted(_VALID_BIAS_PLACEMENTS)}.",
        )

    rp_proj = rp_raw.get("discrete_projection_mode")
    if not _is_plain_str(rp_proj) or rp_proj not in _VALID_PROJECTION_MODES:
        raise _err(
            f"{field}.rep_params.discrete_projection_mode",
            "Persisted schedule_state rep_params.discrete_projection_mode is invalid.",
            f"{field}.rep_params.discrete_projection_mode must be one of {sorted(_VALID_PROJECTION_MODES)}.",
        )

    rp_ste = rp_raw.get("ste_backend")
    if not _is_plain_str(rp_ste) or rp_ste not in _VALID_STE_BACKENDS:
        raise _err(
            f"{field}.rep_params.ste_backend",
            "Persisted schedule_state rep_params.ste_backend is invalid.",
            f"{field}.rep_params.ste_backend must be one of {sorted(_VALID_STE_BACKENDS)}.",
        )

    rp_lmz = rp_raw.get("logits_mask_zero")
    if not isinstance(rp_lmz, bool):
        raise _err(
            f"{field}.rep_params.logits_mask_zero",
            "Persisted schedule_state rep_params.logits_mask_zero must be a boolean.",
            f"{field}.rep_params.logits_mask_zero must be bool.",
        )

    for src_key in ("token_seq_source", "msa_query_source", "profile_source"):
        sval = rp_raw.get(src_key)
        if not _is_plain_str(sval) or sval not in _VALID_SEQ_CHANNEL_SOURCES:
            raise _err(
                f"{field}.rep_params.{src_key}",
                f"Persisted schedule_state rep_params.{src_key} is invalid.",
                f"{field}.rep_params.{src_key} must be one of {sorted(_VALID_SEQ_CHANNEL_SOURCES)}.",
            )

    for grad_key in ("msa_query_grad", "profile_grad"):
        gval = rp_raw.get(grad_key)
        if not isinstance(gval, bool):
            raise _err(
                f"{field}.rep_params.{grad_key}",
                f"Persisted schedule_state rep_params.{grad_key} must be a boolean.",
                f"{field}.rep_params.{grad_key} must be bool.",
            )

    def _require_json_map(key: str) -> dict[str, Any]:
        sub_field = f"{field}.{key}"
        if key not in doc:
            raise _err(sub_field, f"Persisted schedule_state missing {key}.", f"{field} missing {key}.")
        try:
            return validate_canonical_json_mapping(doc[key], field=sub_field)
        except (TypeError, ValueError) as exc:
            raise _err(
                sub_field,
                f"Persisted schedule_state {key} must be a finite canonical JSON mapping.",
                f"{sub_field} is not a valid finite JSON mapping.",
            ) from exc

    plain_loss_params = _require_json_map("loss_params")
    plain_opt_params = _require_json_map("opt_params")
    plain_internal_state = _require_json_map("internal_state")

    if "terminal_rule" in plain_internal_state:
        tr = plain_internal_state["terminal_rule"]
        if not _is_plain_str(tr) or tr not in _VALID_TERMINAL_RULES:
            raise _err(
                f"{field}.internal_state.terminal_rule",
                "Persisted schedule_state internal_state.terminal_rule is invalid.",
                f"{field}.internal_state.terminal_rule must be one of {sorted(_VALID_TERMINAL_RULES)}.",
            )

    if "adaptive_plateau" in plain_internal_state:
        ap = plain_internal_state["adaptive_plateau"]
        if not isinstance(ap, Mapping) or set(ap.keys()) != _SCHEDULE_ADAPTIVE_PLATEAU_KEYS:
            raise _err(
                f"{field}.internal_state.adaptive_plateau",
                "Persisted schedule_state adaptive_plateau state has missing or unexpected keys.",
                f"{field}.internal_state.adaptive_plateau must contain exact v1 adaptive plateau keys.",
            )
        best_opt_loss = ap["best_opt_loss"]
        if best_opt_loss is not None and not _is_strict_finite_real(best_opt_loss):
            raise _err(
                f"{field}.internal_state.adaptive_plateau.best_opt_loss",
                "Persisted adaptive_plateau best_opt_loss must be null or a finite number.",
                f"{field}.internal_state.adaptive_plateau.best_opt_loss must be null or finite real.",
            )
        pcount = ap["plateau_count"]
        if not _is_strict_int(pcount) or pcount < 0:
            raise _err(
                f"{field}.internal_state.adaptive_plateau.plateau_count",
                "Persisted adaptive_plateau plateau_count must be a non-negative integer.",
                f"{field}.internal_state.adaptive_plateau.plateau_count must be a non-negative integer.",
            )
        lrm = ap["lr_multiplier"]
        if not _is_strict_finite_real(lrm) or float(lrm) <= 0.0 or float(lrm) > 1.0 + 1e-12:
            raise _err(
                f"{field}.internal_state.adaptive_plateau.lr_multiplier",
                "Persisted adaptive_plateau lr_multiplier must be a finite number in (0, 1].",
                f"{field}.internal_state.adaptive_plateau.lr_multiplier lies outside (0, 1].",
            )
        last_obs = ap["last_obs_step"]
        if last_obs is not None and (
            not _is_strict_int(last_obs) or step_index == 0 or not (0 <= last_obs < step_index)
        ):
            raise _err(
                f"{field}.internal_state.adaptive_plateau.last_obs_step",
                "Persisted adaptive_plateau last_obs_step violates causal integer bounds [0, step_index).",
                f"{field}.internal_state.adaptive_plateau.last_obs_step is invalid for step_index={step_index}.",
            )

    sdig = doc.get("schedule_digest")
    if not _is_valid_sha256_hex_str(sdig):
        raise _err(
            f"{field}.schedule_digest",
            "Persisted schedule_state schedule_digest must be a 64-hex SHA-256 digest.",
            f"{field}.schedule_digest is missing or malformed.",
        )

    rep_params_clean: dict[str, Any] = {
        "mode": rp_mode,
        "alpha": float(rp_alpha),
        "temperature": float(rp_temp),
        "soft_weight": soft_f,
        "hard_weight": hard_f,
        "bias_placement": rp_bias,
        "discrete_projection_mode": rp_proj,
        "ste_backend": rp_ste,
        "logits_mask_zero": rp_lmz,
        "token_seq_source": rp_raw["token_seq_source"],
        "msa_query_source": rp_raw["msa_query_source"],
        "profile_source": rp_raw["profile_source"],
        "msa_query_grad": rp_raw["msa_query_grad"],
        "profile_grad": rp_raw["profile_grad"],
    }

    if not has_schedule_extra_arrays:
        recomputed_sdig = sha256_canonical_json({
            "version": ver,
            "step_index": step_index,
            "total_steps": total_steps,
            "is_terminal": is_terminal,
            "phase_id": phase_id,
            "rep_params": {
                **rep_params_clean,
                "aa_bias": None,
                "allowed_aa_mask": None,
            },
            "atomic_feature_mode": afm,
            "recycle_count": rec_count,
            "recycle_grad_mode": rec_grad,
            "loss_params": plain_loss_params,
            "opt_params": plain_opt_params,
            "internal_state": plain_internal_state,
        })
        if sdig != recomputed_sdig:
            raise _err(
                f"{field}.schedule_digest",
                "Persisted schedule_state schedule_digest disagrees with recomputed canonical digest.",
                f"{field}.schedule_digest mismatch against persisted ScheduleState fields.",
            )

    if expected_schedule_digest is not None and sdig != expected_schedule_digest:
        raise _err(
            f"{field}.schedule_digest",
            "Persisted schedule_state schedule_digest disagrees with snapshot HardDecision schedule_digest.",
            f"{field}.schedule_digest disagrees with HardDecision schedule_digest.",
        )

    return {
        "version": ver,
        "step_index": step_index,
        "total_steps": total_steps,
        "is_terminal": is_terminal,
        "phase_id": phase_id,
        "rep_params": rep_params_clean,
        "atomic_feature_mode": afm,
        "recycle_count": rec_count,
        "recycle_grad_mode": rec_grad,
        "loss_params": plain_loss_params,
        "opt_params": plain_opt_params,
        "internal_state": plain_internal_state,
        "schedule_digest": sdig,
    }


def validate_commit_and_opt_prefix(
    *,
    commit_docs: Sequence[Mapping[str, Any]],
    opt_step_docs: Sequence[Mapping[str, Any]],
    eval_protocol: EvalProtocol,
    expected_last_commit_seq: int,
    require_opt_steps: bool = True,
    expected_state_ids: Collection[str] | None = None,
    expected_final_doc: Mapping[str, Any] | None = None,
    expected_best_doc: Mapping[str, Any] | None = None,
    parent_history_docs: Sequence[Mapping[str, Any]] | None = None,
    commit_fields: Sequence[str] | None = None,
    opt_step_fields: Sequence[str] | None = None,
    phase: str = "integrity",
) -> tuple[tuple[CandidateEval, ...], CandidateEval, CandidateEval]:
    """Single shared pure-contract verifier for contiguous confirmed commits ``[0..k]`` and ``opt_steps``.

    Reused across ``reports._load_and_verify_full_history``, ``storage.verify_manifest_artifacts``,
    and ``storage.load_and_verify_snapshot`` / ``storage.verify_confirmed_snapshot_files``.
    Never performs I/O and never uses ordinary Python ``dict ==`` (uses ``canonical_typed_json_equal``).
    """
    _err = partial(_integrity_error, phase)

    if not _is_nonbool_int(expected_last_commit_seq) or expected_last_commit_seq < 0:
        raise _err("history", "Invalid expected_last_commit_seq.", f"Invalid expected_last_commit_seq ({expected_last_commit_seq!r}).")

    expected_num_commits = expected_last_commit_seq + 1
    if len(commit_docs) != expected_num_commits:
        raise _err(
            "history",
            "Confirmed commit prefix length disagrees with expected_last_commit_seq + 1.",
            f"Expected {expected_num_commits} contiguous commits [0..{expected_last_commit_seq}], got {len(commit_docs)}.",
        )

    if parent_history_docs is not None and len(parent_history_docs) != expected_num_commits:
        raise _err(
            "parent_history",
            "Snapshot parent_history commit count disagrees with confirmed prefix [0..k].",
            f"Expected {expected_num_commits} commits in parent_history, got {len(parent_history_docs)}.",
        )

    commit_evals: list[CandidateEval] = []
    for seq, c_doc in enumerate(commit_docs):
        c_field = (
            commit_fields[seq]
            if commit_fields is not None and seq < len(commit_fields)
            else f"commits/commit_{seq:06d}.json"
        )
        ev = reconstruct_candidate_eval_strict(c_doc, field=c_field, phase=phase)
        if ev.commit_seq != seq or ev.source_step != seq:
            raise _err(
                c_field,
                "Committed record sequence or source_step disagrees with contiguous index.",
                f"Committed record {c_field} has (commit_seq={ev.commit_seq}, source_step={ev.source_step}), expected ({seq}, {seq}).",
            )
        if parent_history_docs is not None:
            ph_doc = parent_history_docs[seq]
            reconstruct_candidate_eval_strict(
                ph_doc,
                field=f"parent_history.commits[{seq}]",
                phase=phase,
            )
            if not canonical_typed_json_equal(ph_doc, c_doc):
                raise _err(
                    c_field,
                    "Snapshot parent_history record disagrees with confirmed parent commit file.",
                    f"Snapshot parent_history.commits[{seq}] disagrees with confirmed commit record {c_field}.",
                )
        commit_evals.append(ev)

    auth_final, auth_best = select_final_and_best(
        commit_evals,
        eval_protocol,
        expected_alphabet_digest=commit_evals[0].candidate.alphabet_digest,
        expected_state_ids=expected_state_ids,
        require_zero_start=True,
        phase=phase,
    )

    if expected_final_doc is not None:
        reconstruct_candidate_eval_strict(expected_final_doc, field="final.candidate_eval", phase=phase)
        if not canonical_typed_json_equal(expected_final_doc, commit_docs[auth_final.commit_seq]):
            raise _err(
                "final.candidate_eval",
                "Declared final candidate_eval disagrees with authoritative committed record.",
                f"Declared final candidate_eval disagrees with committed record {auth_final.commit_seq}.",
            )

    if expected_best_doc is not None:
        reconstruct_candidate_eval_strict(expected_best_doc, field="best.candidate_eval", phase=phase)
        if not canonical_typed_json_equal(expected_best_doc, commit_docs[auth_best.commit_seq]):
            raise _err(
                "best.candidate_eval",
                "Declared best candidate_eval disagrees with authoritative committed record.",
                f"Declared best candidate_eval disagrees with committed record {auth_best.commit_seq}.",
            )

    if require_opt_steps:
        if len(opt_step_docs) != expected_last_commit_seq:
            raise _err(
                "artifacts.opt_steps",
                "Optimization step prefix length disagrees with confirmed commit count.",
                f"Expected exactly {expected_last_commit_seq} opt_steps for prefix [0..{expected_last_commit_seq}], got {len(opt_step_docs)}.",
            )
    elif len(opt_step_docs) > expected_num_commits:
        raise _err(
            "artifacts.opt_steps",
            "Optimization step prefix length exceeds confirmed commit count.",
            f"opt_steps count ({len(opt_step_docs)}) cannot exceed commit count ({expected_num_commits}).",
        )

    for idx, step_doc in enumerate(opt_step_docs):
        o_field = (
            opt_step_fields[idx]
            if opt_step_fields is not None and idx < len(opt_step_fields)
            else f"opt_steps/step_{idx:06d}.json"
        )
        validate_opt_step_record(
            step_doc,
            expected_source_step=idx,
            field=o_field,
            phase=phase,
        )

    return tuple(commit_evals), auth_final, auth_best


def validate_compatibility_scalars_strict(
    compat: Any,
    *,
    field_prefix: str = "snapshot.compatibility",
    phase: str = "runtime.resume.compatibility",
) -> None:
    """Validate declared scalar/container types of a snapshot compatibility dictionary strictly.

    Must be called BEFORE ``canonical_typed_json_equal`` (which intentionally treats ``1 == 1.0``
    as legal JSON numeric equality for scientific fields and therefore must not replace declared
    integer-domain checks).
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(compat, Mapping):
        raise _err(field_prefix, "Compatibility metadata must be a mapping.", f"{field_prefix} must be a mapping.")

    for int_key in ("schema_version", "total_steps", "root_seed", "eval_seed"):
        val = compat.get(int_key)
        if not _is_strict_int(val):
            raise _err(
                f"{field_prefix}.{int_key}",
                "Declared integer compatibility field has non-integer type.",
                f"Compatibility field {int_key!r} must be an integer (not bool or float).",
            )
        if int_key == "schema_version" and val != SCHEMA_VERSION:
            raise _err(
                f"{field_prefix}.schema_version",
                "Unsupported compatibility schema_version.",
                f"Compatibility schema_version must equal {SCHEMA_VERSION}.",
            )
        if int_key == "total_steps" and val < 0:
            raise _err(
                f"{field_prefix}.total_steps",
                "Compatibility total_steps must be non-negative.",
                "Compatibility total_steps must be >= 0.",
            )

    for str_key in (
        "package_version",
        "code_digest",
        "config_digest",
        "problem_digest",
        "space_digest",
        "alphabet_digest",
        "precision_policy_digest",
        "eval_protocol_digest",
        "schedule_spec_digest",
    ):
        if not _is_nonempty_plain_str(compat.get(str_key)):
            raise _err(
                f"{field_prefix}.{str_key}",
                "Required compatibility identity field is missing or empty.",
                f"Missing or invalid required compatibility field {str_key!r}.",
            )

    env = compat.get("environment")
    if not isinstance(env, Mapping):
        raise _err(
            f"{field_prefix}.environment",
            "Compatibility metadata is missing required runtime environment block.",
            "Missing required environment identity block.",
        )
    if not isinstance(env.get("jax_enable_x64"), bool):
        raise _err(
            f"{field_prefix}.environment.jax_enable_x64",
            "Malformed boolean environment identity field.",
            "Compatibility environment.jax_enable_x64 must be bool.",
        )
    for ek in ("python_major_minor", "jax_version", "numpy_version", "device_platform"):
        if not _is_nonempty_plain_str(env.get(ek)):
            raise _err(
                f"{field_prefix}.environment.{ek}",
                "Required environment identity field is missing or empty.",
                f"Missing or invalid environment.{ek}.",
            )

    model = compat.get("model")
    if not isinstance(model, Mapping):
        raise _err(
            f"{field_prefix}.model",
            "Compatibility metadata is missing required model identity block.",
            "Missing required model identity block.",
        )
    for mk in ("backend", "model_digest", "weights_digest"):
        if not _is_nonempty_plain_str(model.get(mk)):
            raise _err(
                f"{field_prefix}.model.{mk}",
                "Model or weights identity is missing or empty.",
                f"Missing or invalid model.{mk}.",
            )
    m_name = model.get("model_name")
    if m_name is not None and not _is_plain_str(m_name):
        raise _err(
            f"{field_prefix}.model.model_name",
            "Compatibility model.model_name must be a string or null.",
            "Malformed model.model_name in compatibility metadata.",
        )
    if "msa_sampling" in model:
        m_msa = model.get("msa_sampling")
        if not _is_plain_str(m_msa) or m_msa not in VALID_MSA_SAMPLING_MODES:
            raise _err(
                f"{field_prefix}.model.msa_sampling",
                "Compatibility model.msa_sampling must be 'af3' or 'fixed'.",
                "Malformed model.msa_sampling in compatibility metadata.",
            )
    if "num_msa" in model:
        m_nmsa = model.get("num_msa")
        if not _is_strict_int(m_nmsa) or m_nmsa < 1:
            raise _err(
                f"{field_prefix}.model.num_msa",
                "Compatibility model.num_msa must be a positive integer.",
                "Malformed model.num_msa in compatibility metadata.",
            )
    if "msa_selection_digests" in model:
        m_seld = model.get("msa_selection_digests")
        if not isinstance(m_seld, Mapping) or any(
            not _is_nonempty_plain_str(sk)
            or (sv is not None and not _is_valid_sha256_hex_str(sv))
            for sk, sv in m_seld.items()
        ):
            raise _err(
                f"{field_prefix}.model.msa_selection_digests",
                "Compatibility model.msa_selection_digests must map state_id to sha256 hex or null.",
                "Malformed model.msa_selection_digests in compatibility metadata.",
            )
    if "effective_kernel_policy" in model:
        m_ekp = model.get("effective_kernel_policy")
        if m_ekp is not None:
            try:
                validate_canonical_json_mapping(
                    m_ekp,
                    field=f"{field_prefix}.model.effective_kernel_policy",
                )
            except (TypeError, ValueError) as exc:
                raise _err(
                    f"{field_prefix}.model.effective_kernel_policy",
                    "Compatibility model.effective_kernel_policy must be a finite canonical JSON mapping or null.",
                    f"Malformed model.effective_kernel_policy in compatibility metadata ({type(exc).__name__}).",
                ) from exc

    exts = compat.get("extensions")
    if not isinstance(exts, Mapping) or any(not _is_plain_str(k) for k in exts.keys()):
        raise _err(
            f"{field_prefix}.extensions",
            "Compatibility extensions block must be a string-keyed mapping.",
            "Malformed extensions block in compatibility metadata.",
        )


def validate_commit_index_entry_against_doc(
    entry: Mapping[str, Any],
    commit_doc: Mapping[str, Any],
    *,
    expected_seq: int,
    field_prefix: str,
    phase: str = "integrity",
) -> None:
    """Cross-check manifest ``artifacts.commits[seq]`` index fields against on-disk commit record.

    Shared by ``storage.verify_manifest_artifacts`` and ``reports._load_and_verify_full_history``.
    Preserves legal scientific ``int -> float`` equivalence for ``eval_score`` while rejecting
    ``bool``/non-finite/mismatched values and mismatched ``seq_digest`` or ``distogram_refs``.
    """
    def _err(field: str, message: str) -> HallucinationLabError:
        return _integrity_error(
            phase,
            field,
            "Persisted manifest commit index entry disagrees with on-disk commit record.",
            message,
        )

    if not isinstance(entry, Mapping) or not isinstance(commit_doc, Mapping):
        raise _err(field_prefix, f"{field_prefix} and commit record must be mappings.")
    cseq = entry.get("commit_seq")
    if not _is_strict_int(cseq) or cseq != expected_seq:
        raise _err(f"{field_prefix}.commit_seq", f"{field_prefix}.commit_seq must equal {expected_seq}.")
    if "source_step" in entry:
        sstep = entry.get("source_step")
        if not _is_strict_int(sstep) or sstep != expected_seq:
            raise _err(f"{field_prefix}.source_step", f"{field_prefix}.source_step must equal {expected_seq}.")

    if "eval_score" in entry:
        idx_score = entry.get("eval_score")
        doc_score = commit_doc.get("eval_score")
        if not _is_strict_finite_real(idx_score):
            raise _err(f"{field_prefix}.eval_score", f"{field_prefix}.eval_score must be a finite real number.")
        if not _is_strict_finite_real(doc_score) or float(idx_score) != float(doc_score):
            raise _err(
                f"{field_prefix}.eval_score",
                f"Manifest commit index eval_score disagrees with committed record {expected_seq}.",
            )

    if "seq_digest" in entry:
        idx_seq = entry.get("seq_digest")
        cand_doc = commit_doc.get("candidate")
        doc_seq = cand_doc.get("seq_digest") if isinstance(cand_doc, Mapping) else None
        if not _is_valid_sha256_hex_str(idx_seq) or idx_seq != doc_seq:
            raise _err(
                f"{field_prefix}.seq_digest",
                f"Manifest commit index seq_digest disagrees with committed record {expected_seq}.",
            )

    if "distogram_refs" in entry:
        if not canonical_typed_json_equal(entry["distogram_refs"], commit_doc.get("distogram_refs")):
            raise _err(
                f"{field_prefix}.distogram_refs",
                f"Manifest commit index distogram_refs disagrees with committed record {expected_seq}.",
            )
