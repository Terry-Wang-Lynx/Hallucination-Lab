"""Rank discrete evaluations in one run."""

from .base import CandidateEval


def is_better_candidate(
    candidate: CandidateEval, incumbent: CandidateEval, *, phase: str = "results.compare"
) -> bool:
    """Exact ties go to the earliest committed evaluation."""
    if candidate.eval_direction != incumbent.eval_direction:
        raise ValueError(f"{phase} cannot compare opposite evaluation directions.")
    if candidate.eval_score == incumbent.eval_score:
        return candidate.commit_seq < incumbent.commit_seq
    if candidate.eval_direction == "minimize":
        return candidate.eval_score < incumbent.eval_score
    return candidate.eval_score > incumbent.eval_score
