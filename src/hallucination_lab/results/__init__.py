"""Run result tracking, candidate selection, and report export public API."""

from __future__ import annotations

from hallucination_lab.contracts.selection import (
    HardEvalDedupCache,
    HardEvalPayload,
    is_better_candidate,
    select_final_and_best,
    validate_candidate_eval,
    validate_resume_parent_history,
    verify_candidate_integrity,
    verify_eval_protocol_integrity,
)
from hallucination_lab.results.reports import (
    ExportFormat,
    export_run_bundle,
    render_markdown_report,
    verify_exportable_run,
)
from hallucination_lab.results.tracker import (
    OptStepRecord,
    ResultTracker,
)

__all__ = [
    "ExportFormat",
    "HardEvalDedupCache",
    "HardEvalPayload",
    "OptStepRecord",
    "ResultTracker",
    "export_run_bundle",
    "is_better_candidate",
    "render_markdown_report",
    "select_final_and_best",
    "validate_candidate_eval",
    "validate_resume_parent_history",
    "verify_candidate_integrity",
    "verify_eval_protocol_integrity",
    "verify_exportable_run",
]
