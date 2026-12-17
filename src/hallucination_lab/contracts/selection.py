"""Pure-stdlib candidate evaluation validation, best/final selection, and dedup cache.

Shared by results/tracker.py, core/engine.py, and persisted-record validators through explicit
one-way imports. Depends only on stdlib and contracts.base.
"""

from __future__ import annotations

import dataclasses
import math
from types import MappingProxyType
from typing import Any, Collection, Mapping, Sequence

from hallucination_lab.contracts.base import (
    CandidateEval,
    Diagnostic,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    StateId,
    _contract_error,
    _integrity_error,
)


# ---------------------------------------------------------------------------
# Candidate and protocol integrity checks
# ---------------------------------------------------------------------------

def _require_finite_result_float(name: str, value: Any, *, phase: str = "results") -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.EXECUTION,
                phase=phase,
                field=name,
                impact="Non-finite numeric value cannot be cached, recorded, or ranked.",
                message=f"{name} must be a finite real number, got {value!r}.",
            )
        )
    return float(value)


def _require_non_negative_int(name: str, value: Any, *, phase: str = "results") -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise _contract_error(
            phase,
            name,
            "Sequence or step index must be a non-negative integer.",
            f"{name} must be an int >= 0, got {value!r}.",
        )
    return value


def _freeze_cache_ref_value(value: Any) -> Any:
    """Freeze mutable stdlib containers (Mapping/list/set/bytearray/tuple) only.

    Opaque objects (e.g. DistogramOutput) are returned unchanged and are NOT
    copied or inspected for internal mutable arrays; callers must supply
    immutable/read-only opaque references.
    """
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_cache_ref_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_cache_ref_value(v) for v in value)
    if isinstance(value, set):
        return frozenset(_freeze_cache_ref_value(v) for v in value)
    if isinstance(value, bytearray):
        return bytes(value)
    if type(value) is tuple:
        return tuple(_freeze_cache_ref_value(v) for v in value)
    return value


def _candidate_state_ids(candidate: DiscreteCandidate, *, phase: str = "results") -> set[str]:
    state_ids = set(candidate.state_chain_seqs.keys()) | set(candidate.ligand_digests.keys())
    if not state_ids:
        raise _contract_error(
            phase,
            "candidate.state_chain_seqs",
            "DiscreteCandidate must define at least one state.",
            "DiscreteCandidate has empty state_chain_seqs and ligand_digests.",
        )
    return state_ids


def _validate_expected_state_ids(
    topo_keys: set[str],
    expected_state_ids: Collection[StateId],
    *,
    phase: str,
    record_label: str,
) -> None:
    expected_set = set(expected_state_ids)
    if not expected_set or any(not isinstance(s, str) or not s for s in expected_set):
        raise _contract_error(
            phase,
            "expected_state_ids",
            "expected_state_ids must be a non-empty collection of state IDs.",
            f"Invalid expected_state_ids: {expected_state_ids!r}.",
        )
    if topo_keys != expected_set:
        raise _integrity_error(
            phase,
            "state_digests",
            f"{record_label} state digest set disagrees with expected problem states.",
            (
                f"State digest set mismatch on {record_label}: "
                f"got {sorted(topo_keys)}, expected {sorted(expected_set)}."
            ),
        )


def _validate_and_freeze_state_digests(
    *,
    topology_digests: Mapping[StateId, str],
    atom_map_digests: Mapping[StateId, str],
    identity_digests: Mapping[StateId, str],
    distogram_refs: Mapping[StateId, Any],
    expected_state_ids: Collection[StateId] | None = None,
    phase: str = "results",
    record_label: str = "CandidateEval",
) -> tuple[
    Mapping[StateId, str],
    Mapping[StateId, str],
    Mapping[StateId, str],
    Mapping[StateId, Any],
]:
    frozen_maps: dict[str, Mapping[StateId, str]] = {}
    key_sets: dict[str, set[str]] = {}
    for map_name, mapping in (
        ("topology_digests", topology_digests),
        ("atom_map_digests", atom_map_digests),
        ("identity_digests", identity_digests),
    ):
        if not isinstance(mapping, Mapping):
            raise _contract_error(
                phase,
                map_name,
                f"{record_label} state digest field must be a mapping.",
                f"{map_name} must be a Mapping[StateId, str], got {type(mapping).__name__}.",
            )
        copied: dict[StateId, str] = {}
        for sid, dig in mapping.items():
            if not isinstance(sid, str) or not sid:
                raise _contract_error(
                    phase,
                    map_name,
                    "State digest keys must be non-empty state IDs.",
                    f"{map_name} contains invalid state_id key {sid!r}.",
                )
            if not isinstance(dig, str) or not dig:
                raise _contract_error(
                    phase,
                    f"{map_name}.{sid}",
                    f"Missing provenance digest on {record_label}.",
                    f"{map_name}[{sid!r}] must be a non-empty string.",
                )
            copied[sid] = dig
        frozen_maps[map_name] = MappingProxyType(copied)
        key_sets[map_name] = set(copied.keys())

    topo_keys = key_sets["topology_digests"]
    atom_keys = key_sets["atom_map_digests"]
    ident_keys = key_sets["identity_digests"]
    if not topo_keys or topo_keys != atom_keys or topo_keys != ident_keys:
        raise _contract_error(
            phase,
            "state_digests",
            f"{record_label} must bind non-empty matching topology, atom-map, and identity digests per state.",
            (
                f"State digest key mismatch on {record_label}: "
                f"topology={sorted(topo_keys)}, atom_map={sorted(atom_keys)}, "
                f"identity={sorted(ident_keys)}."
            ),
        )

    if expected_state_ids is not None:
        _validate_expected_state_ids(
            topo_keys,
            expected_state_ids,
            phase=phase,
            record_label=record_label,
        )

    if not isinstance(distogram_refs, Mapping):
        raise _contract_error(
            phase,
            "distogram_refs",
            f"{record_label}.distogram_refs must be a mapping.",
            f"distogram_refs must be a Mapping, got {type(distogram_refs).__name__}.",
        )
    frozen_drefs: dict[StateId, Any] = {}
    for sid, ref in distogram_refs.items():
        if not isinstance(sid, str) or sid not in topo_keys:
            raise _contract_error(
                phase,
                "distogram_refs",
                "distogram_refs contains unknown state ID not present in state digests.",
                f"distogram_refs key {sid!r} is not in state digest keys {sorted(topo_keys)}.",
            )
        frozen_drefs[sid] = _freeze_cache_ref_value(ref)

    return (
        frozen_maps["topology_digests"],
        frozen_maps["atom_map_digests"],
        frozen_maps["identity_digests"],
        MappingProxyType(frozen_drefs),
    )


def verify_candidate_integrity(candidate: DiscreteCandidate, *, phase: str = "results") -> str:
    """Verify ``candidate.seq_digest`` via canonical ``DiscreteCandidate.verify_digest()``."""
    if not isinstance(candidate, DiscreteCandidate):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="candidate",
                impact="Expected DiscreteCandidate record.",
                message=f"Expected DiscreteCandidate, got {type(candidate).__name__}.",
            )
        )
    try:
        return candidate.verify_digest()
    except ValueError as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="candidate.seq_digest",
                impact="Candidate payload disagrees with its declared seq_digest.",
                message=str(exc),
            )
        ) from exc


def verify_eval_protocol_integrity(eval_protocol: EvalProtocol, *, phase: str = "results") -> str:
    """Verify ``eval_protocol.eval_protocol_digest`` via canonical ``EvalProtocol.verify_digest()``."""
    if not isinstance(eval_protocol, EvalProtocol):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="eval_protocol",
                impact="Expected EvalProtocol record.",
                message=f"Expected EvalProtocol, got {type(eval_protocol).__name__}.",
            )
        )
    try:
        return eval_protocol.verify_digest()
    except ValueError as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="eval_protocol_digest",
                impact="EvalProtocol payload disagrees with its declared eval_protocol_digest.",
                message=str(exc),
            )
        ) from exc


# ---------------------------------------------------------------------------
# Candidate evaluation validation, ranking, selection, and dedup cache
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class HardEvalPayload:
    """Immutable reusable pure-hard evaluation payload (strictly excludes ``commit_seq``).

    Validates numeric finiteness and state-digest consistency and freezes mutable
    stdlib containers (Mapping/list/set/bytearray/tuple) on construction.
    Opaque values in ``distogram_refs`` (such as ``DistogramOutput``) are passed
    through without copying internal numeric arrays; callers must guarantee that
    any opaque reference is immutable/read-only.
    """

    eval_score: float
    eval_terms: Mapping[str, float]
    topology_digests: Mapping[StateId, str]
    atom_map_digests: Mapping[StateId, str]
    identity_digests: Mapping[StateId, str]
    distogram_refs: Mapping[StateId, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        score = _require_finite_result_float("payload.eval_score", self.eval_score, phase="results.cache")
        if not isinstance(self.eval_terms, Mapping):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="results.cache",
                    field="payload.eval_terms",
                    impact="Cached evaluation terms must be a mapping of term name to finite float.",
                    message=f"payload.eval_terms must be a Mapping, got {type(self.eval_terms).__name__}.",
                )
            )
        frozen_terms: dict[str, float] = {}
        for key, val in self.eval_terms.items():
            if not isinstance(key, str) or not key:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="results.cache",
                        field="payload.eval_terms",
                        impact="Evaluation term keys must be non-empty strings.",
                        message=f"Invalid eval_terms key {key!r}.",
                    )
                )
            frozen_terms[key] = _require_finite_result_float(
                f"payload.eval_terms.{key}",
                val,
                phase="results.cache",
            )
        frozen_topo, frozen_atom, frozen_ident, frozen_drefs = _validate_and_freeze_state_digests(
            topology_digests=self.topology_digests,
            atom_map_digests=self.atom_map_digests,
            identity_digests=self.identity_digests,
            distogram_refs=self.distogram_refs,
            phase="results.cache",
            record_label="HardEvalPayload",
        )
        object.__setattr__(self, "eval_score", score)
        object.__setattr__(self, "eval_terms", MappingProxyType(frozen_terms))
        object.__setattr__(self, "topology_digests", frozen_topo)
        object.__setattr__(self, "atom_map_digests", frozen_atom)
        object.__setattr__(self, "identity_digests", frozen_ident)
        object.__setattr__(self, "distogram_refs", frozen_drefs)


def _coerce_hard_eval_payload(payload: Any, *, phase: str = "results.cache") -> HardEvalPayload:
    """Validate and freeze ``HardEvalPayload`` (or duck-typed 6-field payload) into an isolated copy."""
    required_attrs = (
        "eval_score",
        "eval_terms",
        "topology_digests",
        "atom_map_digests",
        "identity_digests",
        "distogram_refs",
    )
    missing = [attr for attr in required_attrs if not hasattr(payload, attr)]
    if missing:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="payload",
                impact="Invalid hard-evaluation cache payload.",
                message=f"HardEvalPayload missing required attributes {missing}.",
            )
        )
    return HardEvalPayload(
        eval_score=payload.eval_score,
        eval_terms=payload.eval_terms,
        topology_digests=payload.topology_digests,
        atom_map_digests=payload.atom_map_digests,
        identity_digests=payload.identity_digests,
        distogram_refs=payload.distogram_refs,
    )


def validate_candidate_eval(
    candidate_eval: CandidateEval,
    eval_protocol: EvalProtocol,
    *,
    expected_alphabet_digest: str | None = None,
    expected_state_ids: Collection[StateId] | None = None,
    phase: str = "results",
) -> None:
    """Single authoritative validator for structural, numeric, integrity, and protocol invariants of ``CandidateEval``."""
    if not isinstance(candidate_eval, CandidateEval):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="candidate_eval",
                impact="Invalid candidate evaluation object.",
                message=f"Expected CandidateEval, got {type(candidate_eval).__name__}.",
            )
        )
    expected_proto_digest = verify_eval_protocol_integrity(eval_protocol, phase=phase)
    verify_candidate_integrity(candidate_eval.candidate, phase=phase)

    commit_seq = _require_non_negative_int("commit_seq", candidate_eval.commit_seq, phase=phase)
    _require_non_negative_int("source_step", candidate_eval.source_step, phase=phase)

    if candidate_eval.eval_protocol_digest != expected_proto_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="eval_protocol_digest",
                impact="Incomparable candidate evaluations cannot be mixed in one trajectory.",
                message=(
                    f"eval_protocol_digest mismatch at commit_seq={commit_seq}: "
                    f"got {candidate_eval.eval_protocol_digest!r}, expected "
                    f"{expected_proto_digest!r}."
                ),
            )
        )
    if candidate_eval.eval_direction != eval_protocol.eval_direction:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="eval_direction",
                impact="Evaluation direction disagrees with frozen EvalProtocol.",
                message=(
                    f"eval_direction mismatch at commit_seq={commit_seq}: "
                    f"got {candidate_eval.eval_direction!r}, expected {eval_protocol.eval_direction!r}."
                ),
            )
        )
    if (
        expected_alphabet_digest is not None
        and candidate_eval.candidate.alphabet_digest != expected_alphabet_digest
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="candidate.alphabet_digest",
                impact="Alphabet ordering mismatch invalidates discrete candidate identity.",
                message=(
                    f"alphabet_digest mismatch at commit_seq={commit_seq}: "
                    f"got {candidate_eval.candidate.alphabet_digest!r}, expected "
                    f"{expected_alphabet_digest!r}."
                ),
            )
        )

    _require_finite_result_float(
        f"commit[{commit_seq}].eval_score",
        candidate_eval.eval_score,
        phase=phase,
    )
    if not isinstance(candidate_eval.eval_terms, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="eval_terms",
                impact="CandidateEval.eval_terms must be a mapping of term name to finite float.",
                message=f"eval_terms must be a Mapping, got {type(candidate_eval.eval_terms).__name__}.",
            )
        )
    for term_name, term_val in candidate_eval.eval_terms.items():
        if not isinstance(term_name, str) or not term_name:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field="eval_terms",
                    impact="Evaluation term keys must be non-empty strings.",
                    message=f"Invalid eval_terms key {term_name!r} at commit_seq={commit_seq}.",
                )
            )
        _require_finite_result_float(
            f"commit[{commit_seq}].eval_terms.{term_name}",
            term_val,
            phase=phase,
        )

    cand_states = _candidate_state_ids(candidate_eval.candidate, phase=phase)
    record_label = f"CandidateEval(commit_seq={commit_seq})"
    frozen_topo, _, _, _ = _validate_and_freeze_state_digests(
        topology_digests=candidate_eval.topology_digests,
        atom_map_digests=candidate_eval.atom_map_digests,
        identity_digests=candidate_eval.identity_digests,
        distogram_refs=candidate_eval.distogram_refs,
        expected_state_ids=cand_states,
        phase=phase,
        record_label=record_label,
    )
    if expected_state_ids is not None:
        _validate_expected_state_ids(
            set(frozen_topo.keys()),
            expected_state_ids,
            phase=phase,
            record_label=record_label,
        )


def is_better_candidate(
    candidate: CandidateEval,
    incumbent: CandidateEval,
    *,
    phase: str = "results.compare",
) -> bool:
    """Single authoritative ``CandidateEval`` comparator under a frozen ``EvalProtocol``.

    Strict tie-breaking rule: on exact score tie, the record
    with the strictly smaller ``commit_seq`` (earliest confirmed commit) wins.
    """
    if not isinstance(candidate, CandidateEval) or not isinstance(incumbent, CandidateEval):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="candidate_eval",
                impact="Comparator requires two CandidateEval records.",
                message=(
                    f"Expected (CandidateEval, CandidateEval), got "
                    f"({type(candidate).__name__}, {type(incumbent).__name__})."
                ),
            )
        )
    if candidate.eval_protocol_digest != incumbent.eval_protocol_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="eval_protocol_digest",
                impact="Cannot rank candidates evaluated under different EvalProtocols.",
                message=(
                    f"Incomparable eval_protocol_digest: {candidate.eval_protocol_digest!r} "
                    f"vs {incumbent.eval_protocol_digest!r}."
                ),
            )
        )
    if candidate.eval_direction != incumbent.eval_direction:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="eval_direction",
                impact="Cannot rank candidates with conflicting eval_direction.",
                message=(
                    f"Incomparable eval_direction: {candidate.eval_direction!r} "
                    f"vs {incumbent.eval_direction!r}."
                ),
            )
        )

    cand_seq = _require_non_negative_int("candidate.commit_seq", candidate.commit_seq, phase=phase)
    inc_seq = _require_non_negative_int("incumbent.commit_seq", incumbent.commit_seq, phase=phase)
    cand_score = _require_finite_result_float("candidate.eval_score", candidate.eval_score, phase=phase)
    inc_score = _require_finite_result_float("incumbent.eval_score", incumbent.eval_score, phase=phase)

    if candidate.eval_direction == "minimize":
        if cand_score < inc_score:
            return True
        if cand_score > inc_score:
            return False
    elif candidate.eval_direction == "maximize":
        if cand_score > inc_score:
            return True
        if cand_score < inc_score:
            return False
    else:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="eval_direction",
                impact="Unknown evaluation direction.",
                message=f"Unsupported eval_direction: {candidate.eval_direction!r}.",
            )
        )

    return cand_seq < inc_seq


def select_final_and_best(
    history: Sequence[CandidateEval],
    eval_protocol: EvalProtocol,
    *,
    expected_alphabet_digest: str | None = None,
    expected_state_ids: Collection[StateId] | None = None,
    require_zero_start: bool = True,
    phase: str = "results",
) -> tuple[CandidateEval, CandidateEval]:
    """Validate a contiguous hard-evaluated history and reduce atomic ``(final_eval, best_eval)``."""
    if not history:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="history",
                impact="Cannot determine final/best without any confirmed candidate evaluation.",
                message="history must be non-empty.",
            )
        )

    verify_eval_protocol_integrity(eval_protocol, phase=phase)
    first_seq = _require_non_negative_int("history[0].commit_seq", history[0].commit_seq, phase=phase)
    expected_seq = 0 if require_zero_start else first_seq
    best_eval: CandidateEval | None = None

    for item in history:
        validate_candidate_eval(
            item,
            eval_protocol,
            expected_alphabet_digest=expected_alphabet_digest,
            expected_state_ids=expected_state_ids,
            phase=phase,
        )
        if item.commit_seq != expected_seq:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="commit_seq",
                    impact="History has missing, out-of-order, or duplicate commit_seq.",
                    message=(
                        f"Expected contiguous commit_seq={expected_seq}, got {item.commit_seq}."
                    ),
                )
            )
        if require_zero_start and item.source_step != item.commit_seq:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="source_step",
                    impact=(
                        "Canonical 0..N commit history requires source_step == commit_seq "
                        "on every CandidateEval."
                    ),
                    message=(
                        f"Canonical history mismatch at commit_seq={item.commit_seq}: "
                        f"source_step={item.source_step} != commit_seq={item.commit_seq}."
                    ),
                )
            )
        if best_eval is None or is_better_candidate(item, best_eval, phase=phase):
            best_eval = item
        expected_seq += 1

    final_eval = history[-1]
    assert best_eval is not None
    return final_eval, best_eval


def _eval_records_match(a: CandidateEval, b: CandidateEval) -> bool:
    return (
        a.commit_seq == b.commit_seq
        and a.source_step == b.source_step
        and a.candidate.seq_digest == b.candidate.seq_digest
        and a.candidate.alphabet_digest == b.candidate.alphabet_digest
        and float(a.eval_score) == float(b.eval_score)
        and dict(a.eval_terms) == dict(b.eval_terms)
        and a.eval_direction == b.eval_direction
        and a.eval_protocol_digest == b.eval_protocol_digest
        and dict(a.topology_digests) == dict(b.topology_digests)
        and dict(a.atom_map_digests) == dict(b.atom_map_digests)
        and dict(a.identity_digests) == dict(b.identity_digests)
    )


def validate_resume_parent_history(
    parent_history: Sequence[CandidateEval],
    eval_protocol: EvalProtocol,
    *,
    expected_last_commit_seq: int,
    expected_alphabet_digest: str | None = None,
    expected_state_ids: Collection[StateId] | None = None,
    snapshot_final_eval: CandidateEval | None = None,
    snapshot_best_eval: CandidateEval | None = None,
    phase: str = "results.resume",
) -> tuple[CandidateEval, CandidateEval, tuple[CandidateEval, ...]]:
    """Authoritative resume parent-history validator.

    Requires complete contiguous ``parent_history`` covering ``commit_seq = 0..expected_last_commit_seq``
    and rejects missing, truncated, gapped, or corrupted history rather than trusting an
    unchecked snapshot ``best_eval``/``final_eval``.
    """
    expected_last = _require_non_negative_int(
        "expected_last_commit_seq",
        expected_last_commit_seq,
        phase=phase,
    )
    verify_eval_protocol_integrity(eval_protocol, phase=phase)

    if not parent_history:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="parent_history",
                impact="Resume requires complete verified parent CandidateEval history covering [0..commit_seq].",
                message=(
                    f"Resume expects complete parent_history covering commit_seq 0..{expected_last}, "
                    "but parent_history is empty."
                ),
            )
        )

    final_parent, best_parent = select_final_and_best(
        parent_history,
        eval_protocol,
        expected_alphabet_digest=expected_alphabet_digest,
        expected_state_ids=expected_state_ids,
        require_zero_start=True,
        phase=phase,
    )
    if final_parent.commit_seq != expected_last or len(parent_history) != expected_last + 1:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="parent_history",
                impact="Parent history tail disagrees with resumed commit_seq.",
                message=(
                    f"Expected complete parent_history ending at commit_seq={expected_last} "
                    f"(length {expected_last + 1}), got end={final_parent.commit_seq} "
                    f"(length {len(parent_history)})."
                ),
            )
        )

    if snapshot_final_eval is not None:
        validate_candidate_eval(
            snapshot_final_eval,
            eval_protocol,
            expected_alphabet_digest=expected_alphabet_digest,
            expected_state_ids=expected_state_ids,
            phase=phase,
        )
        if not _eval_records_match(snapshot_final_eval, final_parent):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="snapshot_final_eval",
                    impact="Snapshot final_eval disagrees with authoritative parent_history tail.",
                    message=(
                        f"snapshot_final_eval (commit_seq={snapshot_final_eval.commit_seq}, "
                        f"seq_digest={snapshot_final_eval.candidate.seq_digest[:12]}, "
                        f"score={snapshot_final_eval.eval_score}) disagrees with parent_history tail "
                        f"(commit_seq={final_parent.commit_seq}, "
                        f"seq_digest={final_parent.candidate.seq_digest[:12]}, "
                        f"score={final_parent.eval_score})."
                    ),
                )
            )

    if snapshot_best_eval is not None:
        validate_candidate_eval(
            snapshot_best_eval,
            eval_protocol,
            expected_alphabet_digest=expected_alphabet_digest,
            expected_state_ids=expected_state_ids,
            phase=phase,
        )
        if not _eval_records_match(snapshot_best_eval, best_parent):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="snapshot_best_eval",
                    impact="Snapshot best_eval disagrees with authoritative parent_history best.",
                    message=(
                        f"snapshot_best_eval (commit_seq={snapshot_best_eval.commit_seq}, "
                        f"seq_digest={snapshot_best_eval.candidate.seq_digest[:12]}, "
                        f"score={snapshot_best_eval.eval_score}) disagrees with authoritative "
                        f"parent_history best (commit_seq={best_parent.commit_seq}, "
                        f"seq_digest={best_parent.candidate.seq_digest[:12]}, "
                        f"score={best_parent.eval_score})."
                    ),
                )
            )

    return final_parent, best_parent, tuple(parent_history)


class HardEvalDedupCache:
    """Single authoritative out-of-trace dedup cache for pure-hard ``EvalProtocol`` evaluations.

    The cache key combines four identities.
        ``(tier0_key, eval_protocol_digest, eval_rng_identity, seq_digest)``

    Enforces:
    - Digest re-verification of both ``eval_protocol`` and ``candidate`` on every lookup/insert.
    - Cross-step caching strictly disabled whenever ``eval_rng_policy != "fixed"``.
    - Freezes stdlib containers in cached ``HardEvalPayload``; opaque objects in
      ``distogram_refs`` (e.g. ``DistogramOutput``) are not copied and must be
      supplied in immutable/read-only form by the caller.
    - Fresh ``commit_seq`` / ``source_step`` binding and full ``validate_candidate_eval`` on
      every ``materialize_candidate_eval`` call (never reuses an old ``commit_seq``).
    """

    def __init__(self) -> None:
        self._store: dict[tuple[str, str, str, str], HardEvalPayload] = {}
        self.hits: int = 0
        self.misses: int = 0

    @staticmethod
    def is_cacheable(eval_protocol: EvalProtocol) -> bool:
        """Per-step RNG policies are strictly forbidden from cross-step dedup."""
        return eval_protocol.eval_rng_policy == "fixed"

    @staticmethod
    def make_key(
        tier0_key: str,
        eval_protocol: EvalProtocol,
        eval_rng_identity: str,
        candidate: DiscreteCandidate,
        *,
        phase: str = "results.cache",
    ) -> tuple[str, str, str, str]:
        if (
            not isinstance(tier0_key, str)
            or not tier0_key
            or not isinstance(eval_rng_identity, str)
            or not eval_rng_identity
        ):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field="cache_key",
                    impact="Cannot construct unambiguous hard-eval cache key.",
                    message="tier0_key and eval_rng_identity must be non-empty strings.",
                )
            )
        proto_digest = verify_eval_protocol_integrity(eval_protocol, phase=phase)
        seq_digest = verify_candidate_integrity(candidate, phase=phase)
        return (tier0_key, proto_digest, eval_rng_identity, seq_digest)

    def get(
        self,
        *,
        tier0_key: str,
        eval_protocol: EvalProtocol,
        eval_rng_identity: str,
        candidate: DiscreteCandidate,
        phase: str = "results.cache",
    ) -> HardEvalPayload | None:
        key = self.make_key(tier0_key, eval_protocol, eval_rng_identity, candidate, phase=phase)
        if not self.is_cacheable(eval_protocol):
            self.misses += 1
            return None
        payload = self._store.get(key)
        if payload is None:
            self.misses += 1
            return None
        self.hits += 1
        return payload

    def put(
        self,
        *,
        tier0_key: str,
        eval_protocol: EvalProtocol,
        eval_rng_identity: str,
        candidate: DiscreteCandidate,
        payload: HardEvalPayload,
        phase: str = "results.cache",
    ) -> None:
        key = self.make_key(tier0_key, eval_protocol, eval_rng_identity, candidate, phase=phase)
        frozen_payload = _coerce_hard_eval_payload(payload, phase=phase)
        cand_states = _candidate_state_ids(candidate, phase=phase)
        if set(frozen_payload.topology_digests.keys()) != cand_states:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="payload.state_digests",
                    impact="Cached payload state digest set disagrees with DiscreteCandidate states.",
                    message=(
                        f"Payload state digest keys {sorted(frozen_payload.topology_digests.keys())} "
                        f"do not match candidate states {sorted(cand_states)}."
                    ),
                )
            )
        if not self.is_cacheable(eval_protocol):
            return
        self._store[key] = frozen_payload

    @staticmethod
    def materialize_candidate_eval(
        payload: HardEvalPayload,
        *,
        commit_seq: int,
        source_step: int,
        candidate: DiscreteCandidate,
        eval_protocol: EvalProtocol,
        expected_alphabet_digest: str | None = None,
        expected_state_ids: Collection[StateId] | None = None,
        phase: str = "results.cache",
    ) -> CandidateEval:
        """Bind an isolated cached payload to a fresh ``commit_seq`` (never reuses old ``commit_seq``)."""
        proto_digest = verify_eval_protocol_integrity(eval_protocol, phase=phase)
        verify_candidate_integrity(candidate, phase=phase)
        fresh_commit_seq = _require_non_negative_int("commit_seq", commit_seq, phase=phase)
        fresh_source_step = _require_non_negative_int("source_step", source_step, phase=phase)
        frozen_payload = _coerce_hard_eval_payload(payload, phase=phase)

        materialized = CandidateEval(
            commit_seq=fresh_commit_seq,
            source_step=fresh_source_step,
            candidate=candidate,
            eval_score=frozen_payload.eval_score,
            eval_terms=frozen_payload.eval_terms,
            eval_direction=eval_protocol.eval_direction,
            eval_protocol_digest=proto_digest,
            topology_digests=frozen_payload.topology_digests,
            atom_map_digests=frozen_payload.atom_map_digests,
            identity_digests=frozen_payload.identity_digests,
            distogram_refs=frozen_payload.distogram_refs,
            cache_hit=True,
        )
        validate_candidate_eval(
            materialized,
            eval_protocol,
            expected_alphabet_digest=expected_alphabet_digest,
            expected_state_ids=expected_state_ids,
            phase=phase,
        )
        return materialized
