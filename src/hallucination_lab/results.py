"""Result semantics, trajectory tracking, final/best selection, and hard-eval dedup cache.

Strict architectural boundaries (M1 §1, M1-core-contracts §1/§4):
- Depends ONLY on Python standard library and ``hallucination_lab.contracts``.
- ZERO JAX, NumPy, or AF3 imports.
- Single source of truth for result validation, comparison, contiguous history reduction,
  resume parent-history verification, and hard-evaluation dedup caching: delegates directly
  to and re-exports the pure-stdlib implementations in ``hallucination_lab.contracts``.
- Keeps ``OptStepRecord`` and ``ResultTracker`` (public result/state assembly) here while
  preserving backward compatibility for existing callers.
"""

from __future__ import annotations

import dataclasses
import math
from types import MappingProxyType
from typing import Any, Collection, Mapping, Sequence

from hallucination_lab.contracts import (
    CandidateEval,
    Diagnostic,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    HardEvalDedupCache,
    HardEvalPayload,
    Result,
    RunStatus,
    SCHEMA_VERSION,
    StateId,
    is_better_candidate,
    select_final_and_best,
    sha256_canonical_json,
    validate_candidate_eval,
    validate_resume_parent_history,
    verify_candidate_integrity,
    verify_eval_protocol_integrity,
)

__all__ = [
    "HardEvalDedupCache",
    "HardEvalPayload",
    "OptStepRecord",
    "ResultTracker",
    "is_better_candidate",
    "select_final_and_best",
    "validate_candidate_eval",
    "validate_resume_parent_history",
    "verify_candidate_integrity",
    "verify_eval_protocol_integrity",
]


def _require_finite_opt_float(name: str, value: Any, *, phase: str = "results") -> float:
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
                impact="Non-finite numeric value cannot be recorded.",
                message=f"{name} must be a finite real number, got {value!r}.",
            )
        )
    return float(value)


@dataclasses.dataclass(frozen=True, kw_only=True)
class OptStepRecord:
    """Optimization-trajectory observation separated from hard ``CandidateEval``.

    ``opt_loss`` belongs to ``source_step = t`` (evaluated on ``V_t`` before
    update) and MUST NEVER be mixed into ``best`` selection.
    """

    source_step: int
    opt_loss: float
    opt_terms: Mapping[str, float]
    diff_status: str | None = None
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if (
            not isinstance(self.source_step, int)
            or isinstance(self.source_step, bool)
            or self.source_step < 0
        ):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="results",
                    field="source_step",
                    impact="Invalid optimization step index.",
                    message=f"source_step must be an int >= 0, got {self.source_step!r}.",
                )
            )
        loss_val = _require_finite_opt_float("opt_loss", self.opt_loss, phase="results")
        if not isinstance(self.opt_terms, Mapping):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="results",
                    field="opt_terms",
                    impact="Optimization terms must be a mapping of term name to finite float.",
                    message=f"opt_terms must be a Mapping, got {type(self.opt_terms).__name__}.",
                )
            )
        frozen_terms = MappingProxyType(
            {
                str(key): _require_finite_opt_float(f"opt_terms.{key}", val, phase="results")
                for key, val in self.opt_terms.items()
            }
        )
        object.__setattr__(self, "opt_loss", loss_val)
        object.__setattr__(self, "opt_terms", frozen_terms)


def _make_result_id(run_id: str, role: str, candidate_eval: CandidateEval) -> str:
    digest = sha256_canonical_json({
        "run_id": run_id,
        "role": role,
        "commit_seq": candidate_eval.commit_seq,
        "seq_digest": candidate_eval.candidate.seq_digest,
        "eval_protocol_digest": candidate_eval.eval_protocol_digest,
    })
    return f"{role}:{candidate_eval.commit_seq}:{digest[:12]}"


class ResultTracker:
    """Full-trajectory hard-evaluation result tracker supporting verified resume inheritance.

    Invariants:
    - Every confirmed commit ``0, 1, ..., k`` (including start ``0`` and last step ``N``)
      is validated and ranked via the shared pure-stdlib rules in ``hallucination_lab.contracts``.
    - Soft optimization observations (``record_opt_step``) are stored separately and
      never influence ``best_eval``.
    - Resume requires complete verified ``parent_history`` covering ``[0..k]`` under the
      exact same protocol digest (never trusts an unchecked snapshot ``best_eval``).
    """

    def __init__(
        self,
        eval_protocol: EvalProtocol,
        *,
        alphabet_digest: str,
        parent_history: Sequence[CandidateEval] = (),
        expected_parent_last_commit: int | None = None,
        expected_state_ids: Collection[StateId] | None = None,
        snapshot_final_eval: CandidateEval | None = None,
        snapshot_best_eval: CandidateEval | None = None,
    ) -> None:
        if not isinstance(alphabet_digest, str) or not alphabet_digest:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="results",
                    field="alphabet_digest",
                    impact="ResultTracker requires an explicit alphabet_digest.",
                    message="alphabet_digest must be a non-empty string.",
                )
            )
        verify_eval_protocol_integrity(eval_protocol, phase="results")
        self._eval_protocol = eval_protocol
        self._alphabet_digest = alphabet_digest
        self._expected_state_ids: frozenset[StateId] | None = (
            frozenset(expected_state_ids) if expected_state_ids is not None else None
        )
        self._history: list[CandidateEval] = []
        self._opt_history: list[OptStepRecord] = []
        self._final_eval: CandidateEval | None = None
        self._best_eval: CandidateEval | None = None

        is_resuming = (
            bool(parent_history)
            or expected_parent_last_commit is not None
            or snapshot_final_eval is not None
            or snapshot_best_eval is not None
        )
        if is_resuming:
            if expected_parent_last_commit is not None:
                expected_last = expected_parent_last_commit
            elif parent_history:
                expected_last = len(parent_history) - 1
            elif snapshot_final_eval is not None and isinstance(snapshot_final_eval.commit_seq, int) and not isinstance(snapshot_final_eval.commit_seq, bool) and snapshot_final_eval.commit_seq >= 0:
                expected_last = snapshot_final_eval.commit_seq
            else:
                expected_last = 0

            final_parent, best_parent, verified_history = validate_resume_parent_history(
                parent_history,
                eval_protocol,
                expected_last_commit_seq=expected_last,
                expected_alphabet_digest=alphabet_digest,
                expected_state_ids=self._expected_state_ids,
                snapshot_final_eval=snapshot_final_eval,
                snapshot_best_eval=snapshot_best_eval,
                phase="results.resume",
            )
            self._history.extend(verified_history)
            self._final_eval = final_parent
            self._best_eval = best_parent

    @property
    def eval_protocol(self) -> EvalProtocol:
        return self._eval_protocol

    @property
    def alphabet_digest(self) -> str:
        return self._alphabet_digest

    @property
    def expected_state_ids(self) -> frozenset[StateId] | None:
        return self._expected_state_ids

    @property
    def history(self) -> tuple[CandidateEval, ...]:
        return tuple(self._history)

    @property
    def opt_history(self) -> tuple[OptStepRecord, ...]:
        return tuple(self._opt_history)

    @property
    def next_commit_seq(self) -> int:
        return len(self._history)

    @property
    def final_eval(self) -> CandidateEval | None:
        return self._final_eval

    @property
    def best_eval(self) -> CandidateEval | None:
        return self._best_eval

    def record_commit(self, candidate_eval: CandidateEval) -> CandidateEval:
        """Record the next contiguous hard-evaluated candidate commit."""
        validate_candidate_eval(
            candidate_eval,
            self._eval_protocol,
            expected_alphabet_digest=self._alphabet_digest,
            expected_state_ids=self._expected_state_ids,
            phase="results",
        )
        expected = self.next_commit_seq
        if candidate_eval.commit_seq != expected:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="results",
                    field="commit_seq",
                    impact="Candidates must be committed contiguously without gaps or reuse.",
                    message=f"Expected next commit_seq={expected}, got {candidate_eval.commit_seq}.",
                )
            )
        self._history.append(candidate_eval)
        self._final_eval = candidate_eval
        if self._best_eval is None or is_better_candidate(candidate_eval, self._best_eval):
            self._best_eval = candidate_eval
        return candidate_eval

    def record_opt_step(
        self,
        *,
        source_step: int,
        opt_loss: float,
        opt_terms: Mapping[str, float],
        diff_status: str | None = None,
    ) -> OptStepRecord:
        """Record a soft/surrogate optimization step observation (never affects ``best``)."""
        rec = OptStepRecord(
            source_step=source_step,
            opt_loss=float(opt_loss),
            opt_terms={k: float(v) for k, v in opt_terms.items()},
            diff_status=diff_status,
        )
        self._opt_history.append(rec)
        return rec

    def has_complete_coverage(self, expected_last_commit_seq: int) -> bool:
        """Check whether commits ``0..expected_last_commit_seq`` are all present."""
        if expected_last_commit_seq < 0:
            return False
        return (
            len(self._history) == expected_last_commit_seq + 1
            and self._history[0].commit_seq == 0
            and self._history[-1].commit_seq == expected_last_commit_seq
        )

    def build_results(
        self,
        run_status: RunStatus,
        *,
        run_id: str = "run",
        has_pending_evals: bool = False,
        expected_last_commit_seq: int | None = None,
    ) -> tuple[Result | None, Result | None, Diagnostic | None]:
        """Construct ``(final_result, best_result, diagnostic)`` obeying M1 §4–§5 rules."""
        missing_expected = (
            expected_last_commit_seq is not None
            and not self.has_complete_coverage(expected_last_commit_seq)
        )
        incomplete_evals = has_pending_evals or missing_expected

        if run_status == RunStatus.COMPLETED:
            if self._final_eval is None or self._best_eval is None or incomplete_evals:
                diag = Diagnostic(
                    code=ErrorCode.EXECUTION,
                    phase="results.finalize",
                    field="best",
                    impact="Cannot declare COMPLETED or publish full-trajectory best with incomplete hard evaluations.",
                    message="Pending or missing hard evaluations prevent publishing complete COMPLETED results.",
                )
                final_partial = (
                    Result(
                        result_id=_make_result_id(run_id, "final", self._final_eval),
                        role="final",
                        commit_seq=self._final_eval.commit_seq,
                        candidate_eval=self._final_eval,
                        comparability_scope=self._eval_protocol.comparability_scope,
                        available=False,
                        valid_scope="incomplete_unconfirmed",
                    )
                    if self._final_eval is not None
                    else None
                )
                return final_partial, None, diag

            final_res = Result(
                result_id=_make_result_id(run_id, "final", self._final_eval),
                role="final",
                commit_seq=self._final_eval.commit_seq,
                candidate_eval=self._final_eval,
                comparability_scope=self._eval_protocol.comparability_scope,
                available=True,
                valid_scope=f"completed_full_trajectory[0..{self._final_eval.commit_seq}]",
            )
            best_res = Result(
                result_id=_make_result_id(run_id, "best", self._best_eval),
                role="best",
                commit_seq=self._best_eval.commit_seq,
                candidate_eval=self._best_eval,
                comparability_scope=self._eval_protocol.comparability_scope,
                available=True,
                valid_scope=f"completed_full_trajectory[0..{self._final_eval.commit_seq}]",
            )
            return final_res, best_res, None

        if run_status == RunStatus.STOPPED:
            if self._final_eval is None or self._best_eval is None:
                return (
                    None,
                    None,
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="results.finalize",
                        field="results",
                        impact="Stopped early with no completed candidate commits.",
                        message="No completed results available before early stop.",
                    ),
                )
            if incomplete_evals:
                final_res = Result(
                    result_id=_make_result_id(run_id, "final", self._final_eval),
                    role="final",
                    commit_seq=self._final_eval.commit_seq,
                    candidate_eval=self._final_eval,
                    comparability_scope=self._eval_protocol.comparability_scope,
                    available=False,
                    valid_scope="stopped_early_incomplete_evals",
                )
                return (
                    final_res,
                    None,
                    Diagnostic(
                        code=ErrorCode.EXECUTION,
                        phase="results.finalize",
                        field="best",
                        impact="Pending hard evaluations prevent publishing full-trajectory best on early stop.",
                        message="Stopped early with uncompleted hard evaluations; best is null and not exportable.",
                    ),
                )
            scope = f"stopped_early_partial_trajectory[0..{self._final_eval.commit_seq}]"
            final_res = Result(
                result_id=_make_result_id(run_id, "final", self._final_eval),
                role="final",
                commit_seq=self._final_eval.commit_seq,
                candidate_eval=self._final_eval,
                comparability_scope=self._eval_protocol.comparability_scope,
                available=True,
                valid_scope=scope,
            )
            best_res = Result(
                result_id=_make_result_id(run_id, "best", self._best_eval),
                role="best",
                commit_seq=self._best_eval.commit_seq,
                candidate_eval=self._best_eval,
                comparability_scope=self._eval_protocol.comparability_scope,
                available=True,
                valid_scope=scope,
            )
            return final_res, best_res, None

        return (
            None,
            None,
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="results.finalize",
                field="run_status",
                impact=f"Run status {run_status.value} does not have finalized exportable results.",
                message=f"Results are unavailable for non-exportable run status {run_status.value}.",
            ),
        )
