"""Public Python API operations and in-memory execution entrypoints."""

from __future__ import annotations

from hallucination_lab.api.in_memory import (
    CheckProblemResult,
    InMemoryRunResult,
    ScoreCandidateResult,
    check_problem,
    run_in_memory,
    score_candidate,
)
from hallucination_lab.api.inputs import (
    build_candidate_from_var_seqs,
    build_fixed_candidate,
)
from hallucination_lab.api.operations import (
    batch,
    check,
    checkpoint,
    collect_request_usage_errors,
    execute,
    export,
    resume,
    run,
    score,
    status,
    stop,
)
from hallucination_lab.config import (
    nest_dotted_overrides,
    parse_override_assignment,
)

__all__ = [
    "CheckProblemResult",
    "InMemoryRunResult",
    "ScoreCandidateResult",
    "batch",
    "build_candidate_from_var_seqs",
    "build_fixed_candidate",
    "check",
    "check_problem",
    "checkpoint",
    "collect_request_usage_errors",
    "execute",
    "export",
    "nest_dotted_overrides",
    "parse_override_assignment",
    "resume",
    "run",
    "run_in_memory",
    "score",
    "score_candidate",
    "status",
    "stop",
]
