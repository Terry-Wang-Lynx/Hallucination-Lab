"""Managed job lifecycle, diagnostics sanitization, and provenance public API."""

from __future__ import annotations

from hallucination_lab.contracts.env import configure_deterministic_xla_flags
from hallucination_lab.runtime.diagnostics import (
    is_trusted_exception,
    sanitize_public_diagnostic,
    sanitize_status_diagnostic_dict,
)
from hallucination_lab.runtime.lifecycle import (
    RuntimeLoopHooks,
    VerifiedResumeContext,
    build_snapshot_compatibility,
    collect_runtime_provenance,
    execute_resume,
    execute_run,
    prepare_and_verify_resume_state,
)
from hallucination_lab.runtime.provenance import (
    build_execution_summary,
    collect_required_environment_identity,
    compute_package_source_digest,
    resolve_effective_model_options,
    snapshot_fast_cuda_execution,
    summarize_fast_cuda_execution,
)

__all__ = [
    "RuntimeLoopHooks",
    "VerifiedResumeContext",
    "build_execution_summary",
    "build_snapshot_compatibility",
    "collect_required_environment_identity",
    "collect_runtime_provenance",
    "compute_package_source_digest",
    "configure_deterministic_xla_flags",
    "execute_resume",
    "execute_run",
    "is_trusted_exception",
    "prepare_and_verify_resume_state",
    "resolve_effective_model_options",
    "sanitize_public_diagnostic",
    "sanitize_status_diagnostic_dict",
    "snapshot_fast_cuda_execution",
    "summarize_fast_cuda_execution",
]
