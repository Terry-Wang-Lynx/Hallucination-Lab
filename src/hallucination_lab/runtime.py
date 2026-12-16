"""Connect the optimization loop to a persistent run directory.

execute_run starts a new job. prepare_and_verify_resume_state validates
a parent before execute_resume copies its confirmed history into a child.
Both call core.engine.run_loop with RuntimeLoopHooks. The hooks publish
each commit, handle checkpoint and stop requests at safe boundaries and
publish final and best results. A failure or signal takes a separate path
through _finalize_execution_exception to preserve the last confirmed state.
"""

from __future__ import annotations

import contextlib
import dataclasses
from enum import Enum
from importlib import metadata as importlib_metadata
import hashlib
import math
import os
from pathlib import Path
import platform
import re
import resource
import signal
import subprocess
import sys
import threading
import time
import tomllib
from types import MappingProxyType
from typing import Any, Callable, Final, Literal, Mapping, NoReturn, Sequence

from hallucination_lab.contracts import (
    ACCELERATED_COMPUTE_BACKENDS,
    AF3AdapterProtocol,
    CandidateEval,
    DesignSpace,
    Diagnostic,
    ErrorCode,
    EvalProtocol,
    ExtensionIdentity,
    GradRecord,
    HallucinationLabError,
    HardDecision,
    LoopHooksProtocol,
    LoopState,
    LossProtocol,
    OptimizerProtocol,
    PrecisionPolicy,
    PreparedProblem,
    Receipt,
    RequestStatus,
    ResolvedConfig,
    RunStatus,
    SCHEMA_VERSION,
    ScheduleProtocol,
    ScheduleState,
    CUDA_IMPLEMENTATIONS,
    LEGACY_DEFAULT_CUDA_GRAD_PRECISION,
    TERMINAL_RUN_STATUSES,
    VALID_CUDA_GRAD_PRECISIONS,
    VALID_IMPLEMENTATIONS,
    canonical_typed_json_equal,
    default_cuda_grad_precision_for_implementation,
    default_implementation_for_tier,
    legacy_default_implementation_for_tier,
    configure_deterministic_xla_flags,
    extract_msa_selection_digests,
    inspect_xla_determinism_state,
    resolve_adapter_cuda_grad_precision,
    resolve_execution_plan,
    summarize_prepared_msa_selection,
    diagnostic_to_dict,
    freeze_json_value,
    sha256_canonical_json,
    validate_canonical_json_mapping,
    validate_compatibility_scalars_strict,
    validate_persisted_rng_state_strict,
    validate_persisted_schedule_state_strict,
)
from hallucination_lab.results import ResultTracker
from hallucination_lab.storage import (
    CommittedRevisionState,
    JobStore,
    LoadedSnapshotBundle,
    candidate_eval_to_dict,
    eval_protocol_to_dict,
    load_and_verify_opt_steps_prefix,
    load_verified_problem_blobs,
    new_id,
    parse_problem_blob_relpath,
    result_to_dict,
    utc_now_iso,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Holistic Public Diagnostic Sanitizer
# Pure stdlib + contracts only; ZERO config or api imports.
# ---------------------------------------------------------------------------

# Only audited static-summary modules are trusted to pass free text; storage and reports
# interpolate on-disk/manifest values and are structurally projected to static summaries
# at the public boundary (direct storage/reports tests remain untouched).
_TRUSTED_M4_DIAGNOSTIC_MODULES: Final[frozenset[str]] = frozenset({
    "hallucination_lab.config",
    "hallucination_lab.runtime",
    "hallucination_lab.api",
    "hallucination_lab.cli",
})

_EXACT_KNOWN_PHASES: Final[frozenset[str]] = frozenset({
    "api.batch",
    "api.candidate",
    "api.check",
    "api.checkpoint",
    "api.config",
    "api.contract",
    "api.contract.schedule",
    "api.execute",
    "api.export",
    "api.integrity",
    "api.problem",
    "api.resume",
    "api.run",
    "api.score",
    "api.score.candidate",
    "api.status",
    "api.stop",
    "api.usage",
    "backward",
    "backward.forward",
    "batch.config",
    "batch.config.expanded_task_id",
    "batch.config.non_executable",
    "batch.conflict",
    "batch.contract",
    "batch.destination",
    "batch.execute",
    "batch.integrity",
    "batch.interrupt",
    "batch.read",
    "batch.usage",
    "backward.input",
    "backward.precision",
    "check.checkpoint",
    "check.export",
    "check.schedule",
    "check.status",
    "check.stop",
    "cli.internal",
    "cli.usage",
    "config",
    "config.base",
    "config.candidate",
    "config.decode",
    "config.export",
    "config.export_format",
    "config.inputs",
    "config.merged",
    "config.overrides",
    "config.schedule",
    "config.syntax",
    "config.version",
    "control.checkpoint",
    "control.stop",
    "destination.isolation",
    "engine.backward",
    "engine.candidate",
    "engine.compare",
    "engine.eval",
    "engine.eval.cache",
    "engine.eval.contract",
    "engine.eval.forward",
    "engine.eval.rep",
    "engine.eval.rng",
    "engine.forward",
    "engine.hooks",
    "engine.init",
    "engine.project",
    "engine.resume",
    "engine.rng",
    "engine.schedule",
    "engine.step",
    "export.integrity",
    "extension.error",
    "extensions.bind",
    "extensions.import",
    "extensions.instantiate",
    "extensions.resolve",
    "extensions.verify",
    "features.assemble",
    "features.identity",
    "features.masks",
    "features.prepare_atom_map",
    "features.validate",
    "forward",
    "input_prepare",
    "input_prepare.alphabet",
    "input_prepare.binding",
    "input_prepare.bonds",
    "input_prepare.bucketing",
    "input_prepare.chain",
    "input_prepare.design_space",
    "input_prepare.init_vars",
    "input_prepare.ligand",
    "input_prepare.msa",
    "input_prepare.reference_structure",
    "input_prepare.seed",
    "input_prepare.state",
    "input_prepare.state_static",
    "input_prepare.structure",
    "input_prepare.template",
    "input_prepare.templates",
    "input_prepare.topology",
    "input_prepare.user_ccd",
    "integrity",
    "loss.metadata",
    "loss.output",
    "loss.protocol",
    "multistate.bind",
    "optimizer",
    "optimizer.deserialize",
    "optimizer.init",
    "optimizer.postcheck",
    "optimizer.protocol",
    "optimizer.serialize",
    "optimizer.step",
    "precision",
    "read",
    "read.candidate",
    "read.config",
    "read.inputs",
    "read.run_dir",
    "read.snapshot",
    "read.weights",
    "resident.config",
    "reports.config",
    "reports.contract",
    "reports.destination",
    "reports.integrity",
    "representation",
    "representation.apply",
    "representation.project_hard",
    "results",
    "results.cache",
    "results.compare",
    "results.finalize",
    "results.resume",
    "resume.contract",
    "resume.integrity",
    "runtime.abnormal_terminal",
    "runtime.checkpoint",
    "runtime.commit",
    "runtime.control",
    "runtime.execute",
    "runtime.identity",
    "runtime.init",
    "runtime.resume",
    "runtime.resume.compatibility",
    "runtime.serialize",
    "runtime.signal",
    "schedule",
    "schedule.advance",
    "schedule.deserialize",
    "schedule.digest",
    "schedule.resume",
    "schedule.spec_digest",
    "schedule.state",
    "storage.blob",
    "storage.contract",
    "storage.control",
    "storage.destination",
    "storage.integrity",
    "storage.npz",
    "storage.publish",
    "storage.read",
    "storage.reconcile",
    "storage.resume",
    "storage.serialize",
    "storage.snapshot",
    "usage",
    "usage.overrides",
})

_COMPAT_EXT_ROLES: Final[tuple[str, ...]] = ("opt_loss", "eval_loss", "optimizer")
_COMPAT_EXT_FIELDS: Final[tuple[str, ...]] = (
    "role",
    "id",
    "extension_version",
    "params",
    "locator",
    "direction",
    "comparability_scope",
    "term_descriptions",
    "state_version",
    "restore_compatibility",
    "identity_digest",
)
_COMPAT_ENV_FIELDS: Final[tuple[str, ...]] = (
    "python_major_minor",
    "python_version",
    "jax_version",
    "jaxlib_version",
    "numpy_version",
    "jax_enable_x64",
    "device_platform",
    "platform",
)

def _build_exact_safe_fields() -> frozenset[str]:
    fields: set[str] = {
        "request",
        "operation",
        "version",
        "config",
        "overrides",
        "extensions",
        "extensions.opt_loss",
        "extensions.eval_loss",
        "extensions.optimizer",
        "inputs",
        "inputs.output_dir",
        "inputs.config_path",
        "inputs.base_dir",
        "inputs.loss_impl",
        "inputs.eval_loss_impl",
        "inputs.optimizer_impl",
        "inputs.candidate",
        "inputs.candidate_path",
        "inputs.candidate.version",
        "inputs.candidate.var_seqs",
        "inputs.candidate.state_chain_seqs",
        "inputs.candidate.ligand_digests",
        "inputs.candidate.alphabet_digest",
        "inputs.candidate.seq_digest",
        "inputs.snapshot_ref",
        "inputs.run_dir",
        "inputs.snapshot_id",
        "inputs.format",
        "inputs.target_operation",
        "inputs.precision_tier",
        "inputs.implementation",
        "inputs.execution_mode",
        "inputs.cuda_grad_precision",
        "config_path",
        "candidate_path",
        "base_dir",
        "loss_impl",
        "eval_loss_impl",
        "optimizer_impl",
        "format",
        "cli",
        "var_seqs",
        "candidate",
        "candidate.seq_digest",
        "candidate.alphabet_digest",
        "candidate.var_seqs",
        "candidate.state_chain_seqs",
        "candidate.ligand_digests",
        "adapter.precision_policy",
        "design_space",
        "design_space.vars",
        "design_vars",
        "design_grads",
        "states",
        "distogram_refs",
        "aa_bias",
        "allowed_aa_mask",
        "schedule_state",
        "schedule_state.version",
        "schedule_state.step_index",
        "schedule_state.total_steps",
        "schedule_state.is_terminal",
        "schedule_state.phase_id",
        "schedule_state.rep_params",
        "schedule_state.rep_params.mode",
        "schedule_state.rep_params.alpha",
        "schedule_state.rep_params.temperature",
        "schedule_state.rep_params.soft_weight",
        "schedule_state.rep_params.hard_weight",
        "schedule_state.rep_params.bias_placement",
        "schedule_state.rep_params.discrete_projection_mode",
        "schedule_state.rep_params.ste_backend",
        "schedule_state.rep_params.logits_mask_zero",
        "schedule_state.rep_params.token_seq_source",
        "schedule_state.rep_params.msa_query_source",
        "schedule_state.rep_params.profile_source",
        "schedule_state.rep_params.msa_query_grad",
        "schedule_state.rep_params.profile_grad",
        "schedule_state.atomic_feature_mode",
        "schedule_state.recycle_count",
        "schedule_state.recycle_grad_mode",
        "schedule_state.loss_params",
        "schedule_state.opt_params",
        "schedule_state.internal_state",
        "schedule_state.internal_state.terminal_rule",
        "schedule_state.internal_state.adaptive_plateau",
        "schedule_state.internal_state.adaptive_plateau.best_opt_loss",
        "schedule_state.internal_state.adaptive_plateau.plateau_count",
        "schedule_state.internal_state.adaptive_plateau.lr_multiplier",
        "schedule_state.internal_state.adaptive_plateau.last_obs_step",
        "schedule_state.schedule_digest",
        "rng_state",
        "rng_state.version",
        "rng_state.derivation",
        "rng_state.root_seed",
        "rng_state.step_index",
        "rng_state.rep_key_digest",
        "schedule_digest",
        "schedule_extra_arrays.aa_bias",
        "schedule_extra_arrays.allowed_aa_mask",
        "config_digest",
        "input_digest",
        "provenance",
        "provenance.digests",
        "provenance.digests.problem_digest",
        "provenance.evidence_gaps",
        "eval_protocol",
        "eval_protocol_digest",
        "eval_protocol.precision_policy",
        "problem",
        "run_dir",
        "run_status",
        "output_dir",
        "snapshot_ref",
        "snapshot",
        "snapshot_id",
        "snapshot.integrity_digest",
        "snapshot.manifest_relpath",
        "snapshot.optimizer_arrays_relpath",
        "snapshot.schedule_arrays_relpath",
        "snapshot.commit_seq",
        "snapshot.state_ref",
        "snapshot.distogram_refs",
        "snapshot.compatibility",
        "snapshot_final_eval",
        "snapshot_best_eval",
        "current.json",
        "events.jsonl",
        "manifest",
        "parent_manifest",
        "parent_history",
        "control",
        "control/requests.json",
        "checkpoint",
        "stop",
        "export",
        "history",
        "opt_steps",
        "commits",
        "distograms",
        "static_files",
        "artifacts",
        "artifacts.static_files",
        "artifacts.commits",
        "artifacts.opt_steps",
        "artifacts.distograms",
        "artifacts.snapshots",
        "num_commits",
        "num_opt_steps",
        "latest_commit_seq",
        "final_result",
        "best_result",
        "resumable",
        "exportable",
        "stopped_early",
        "is_terminal",
        "revision",
        "run_id",
        "config/resolved_config.json",
        "config/problem_spec.json",
        "config/schedule_spec.json",
        "optimizer_state",
        "code_digest",
        "signal",
        "array.dtype",
        "source_step",
        "commit_seq",
        "total_loss",
        "total_loss.dtype",
        "params",
        "metadata.params",
        "state_version",
        "restore_compatibility",
        "loss",
        "loss.id",
        "loss.version",
        "loss.params",
        "loss.direction",
        "loss.comparability_scope",
        "eval.loss",
        "eval.loss.id",
        "eval.loss.version",
        "eval.loss.params",
        "eval.loss.direction",
        "eval.loss.comparability_scope",
        "optimizer",
        "optimizer.id",
        "optimizer.version",
        "optimizer.params",
        "optimizer.state_version",
        "optimizer.restore_compatibility",
        "model.weights_path",
        "model.model_digest",
        "model.weights_digest",
        "model.num_msa",
        "model.msa_sampling",
        "model.msa_selection_digests",
        "model.precision_tier",
        "model.implementation",
        "model.execution_mode",
        "model.compute_backend",
        "model.cuda_grad_precision",
        "model.effective_kernel_policy",
        "adapter.msa_sampling",
        "adapter.num_msa",
        "adapter.compute_backend",
        "adapter.execution_mode",
        "adapter.implementation",
        "adapter.cuda_grad_precision",
        "precision",
        "precision_policy",
        "schedule",
        "schedule.kind",
        "schedule.aa_bias",
        "schedule.allowed_aa_mask",
        "schedule.terminal_spec.aa_bias",
        "schedule.terminal_spec.allowed_aa_mask",
        "eval_direction",
        "vjp_mode",
        "return_aux_embeddings",
        "step_index",
        "payload.state_digests",
        "term_descriptions",
        "loss_id",
        "loss_version",
        "optimizer_id",
        "optimizer_version",
        "direction",
        "comparability_scope",
    }
    for prefix in ("snapshot.compatibility", "active.compatibility"):
        fields.add(prefix)
        for leaf in (
            "schema_version",
            "package_version",
            "code_digest",
            "config_digest",
            "input_digest",
            "problem_digest",
            "space_digest",
            "alphabet_digest",
            "precision_policy_digest",
            "eval_protocol_digest",
            "schedule_spec_digest",
            "total_steps",
            "root_seed",
            "eval_seed",
            "model",
            "model.backend",
            "model.model_name",
            "model.model_digest",
            "model.weights_digest",
            "model.num_msa",
            "model.msa_sampling",
            "model.msa_selection_digests",
            "model.precision_tier",
            "model.implementation",
            "model.execution_mode",
            "model.compute_backend",
            "model.cuda_grad_precision",
            "model.effective_kernel_policy",
            "environment",
            "extensions",
        ):
            fields.add(f"{prefix}.{leaf}")
        for ek in _COMPAT_ENV_FIELDS:
            fields.add(f"{prefix}.environment.{ek}")
        for role in _COMPAT_EXT_ROLES:
            fields.add(f"{prefix}.extensions.{role}")
            for ef in _COMPAT_EXT_FIELDS:
                fields.add(f"{prefix}.extensions.{role}.{ef}")
    return frozenset(fields)


_EXACT_SAFE_FIELDS: Final[frozenset[str]] = _build_exact_safe_fields()

_FIXED_ARTIFACT_OR_INDEXED_RE: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"^tasks\[[0-9]{1,8}\]\.task_id$"),
    re.compile(r"^revisions/manifest_r[0-9]{6}\.json$"),
    re.compile(r"^history/commits/commit_[0-9]{6}\.json$"),
    re.compile(r"^history/opt_steps/step_[0-9]{6}\.json$"),
    re.compile(
        r"^snapshots/snap_[0-9]{6}/"
        r"(snapshot\.json|design_vars\.npz|optimizer_arrays\.npz|"
        r"schedule_arrays\.npz|optimizer_state\.json|schedule_state\.json|rng_state\.json)$"
    ),
    re.compile(r"^distograms/[0-9a-f]{64}\.npz$"),
    re.compile(r"^commits/commit_[0-9]{6}\.json$"),
    re.compile(r"^commits/commit_[0-9]{6}\.json\.distogram_refs$"),
    re.compile(r"^commits\[[0-9]{1,8}\]\.distogram_refs$"),
    re.compile(r"^parent_history\[[0-9]{1,8}\]\.distogram_refs$"),
    re.compile(r"^parent_manifest\.artifacts\.opt_steps\[[0-9]{1,8}\]$"),
    re.compile(r"^schedule\.phases\[[0-9]{1,6}\]\.(aa_bias|allowed_aa_mask)$"),
)

_PARENT_HIST_DISTO_RE: Final[re.Pattern[str]] = re.compile(
    r"^(parent_history\[[0-9]{1,8}\]\.distogram_refs)\..+$"
)
_COMMIT_DISTO_RE: Final[re.Pattern[str]] = re.compile(
    r"^(commits\[[0-9]{1,8}\]\.distogram_refs|commits/commit_[0-9]{6}\.json\.distogram_refs)\..+$"
)

_SAFE_CONTAINER_PREFIXES: Final[tuple[str, ...]] = (
    "inputs",
    "var_seqs",
    "design_grads",
    "design_vars",
    "states",
    "distogram_refs",
    "aa_bias",
    "allowed_aa_mask",
    "optimizer_state",
)

_ALLOWED_SIGNALS: Final[frozenset[str]] = frozenset({"SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT"})
_ALLOWED_STAGES: Final[frozenset[str]] = frozenset({"forward", "backward", "eval", "step"})
_ALLOWED_REASON_ENUMS: Final[frozenset[str]] = frozenset({
    "missing",
    "permission",
    "not_a_file",
    "not_a_directory",
    "io_error",
    "run_completed_before_control",
    "run_stopped_before_control",
    "run_interrupted_before_control",
    "run_failed_before_control",
    "already_terminal",
    "duplicate_request",
})
_ALLOWED_RUN_STATUS_VALUES: Final[frozenset[str]] = frozenset(rs.value for rs in RunStatus)
_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_SNAP_ID_RE: Final[re.Pattern[str]] = re.compile(r"^snap_[0-9]{6}$")


def is_trusted_m4_exception(exc: BaseException) -> bool:
    """Check the origin of every unsanitized library error in the cause chain.

    An extension may wrap its own exception in a library error. Check the
    frame that raised it before including any message in a public receipt.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if getattr(cur, "_hl_sanitized", False) is True:
            # Already neutralized at a public boundary; do not traverse into private __cause__.
            return True
        if isinstance(cur, HallucinationLabError):
            tb = cur.__traceback__
            if tb is None:
                return False
            while tb.tb_next is not None:
                tb = tb.tb_next
            mod_name = tb.tb_frame.f_globals.get("__name__")
            if mod_name not in _TRUSTED_M4_DIAGNOSTIC_MODULES:
                return False
        nxt = cur.__cause__
        if nxt is None and not getattr(cur, "__suppress_context__", False):
            nxt = cur.__context__
        cur = nxt
    return isinstance(exc, HallucinationLabError)


def _project_safe_field(
    raw_field: Any,
    *,
    field_projector: Callable[[str], tuple[str, bool]] | None = None,
) -> str | None:
    """Resolve ``raw_field`` strictly against fixed safe locations or an injected schema projector."""
    if not isinstance(raw_field, str) or not raw_field:
        return None
    # Never echo arbitrary filenames under inputs/<anything>
    if raw_field.startswith("inputs/"):
        return "inputs"
    if raw_field.startswith("artifacts/distograms/"):
        return "artifacts.distograms"
    if raw_field.startswith("snapshot.distogram_refs."):
        return "snapshot.distogram_refs"
    if raw_field in _EXACT_SAFE_FIELDS:
        return raw_field
    for pat in _FIXED_ARTIFACT_OR_INDEXED_RE:
        if pat.fullmatch(raw_field):
            return raw_field
    m_ph = _PARENT_HIST_DISTO_RE.fullmatch(raw_field)
    if m_ph is not None:
        return m_ph.group(1)
    m_cd = _COMMIT_DISTO_RE.fullmatch(raw_field)
    if m_cd is not None:
        return m_cd.group(1)
    if field_projector is not None:
        proj, is_exact = field_projector(raw_field)
        if is_exact and proj:
            return proj
        if proj and (proj != "config" or raw_field == "config" or raw_field.startswith("config.")):
            return proj
    for pref in _SAFE_CONTAINER_PREFIXES:
        if raw_field.startswith(pref + "."):
            return pref
    return None


def _project_safe_related_ids(
    raw_rel: Any,
    *,
    source_trusted: bool,
    known_run_id: str | None = None,
    known_snapshot_ids: frozenset[str] = frozenset(),
    known_manifest_sha256: str | None = None,
    known_control_request_ids: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Keep ONLY exact typed or context-verified related_ids (never trust token-shaped unknowns)."""
    if not isinstance(raw_rel, Mapping):
        return {}
    out: dict[str, str] = {}
    for k, v in raw_rel.items():
        if not isinstance(k, str):
            continue
        if isinstance(v, bool):
            sv = "true" if v else "false"
        elif isinstance(v, int):
            sv = str(v)
        elif isinstance(v, str):
            sv = v
        else:
            continue

        if k == "run_id":
            if known_run_id is not None:
                if sv == known_run_id:
                    out[k] = known_run_id
            elif source_trusted and (sv.startswith("run-") or sv.startswith("run_")) and len(sv) <= 64 and sv.isascii() and all(
                c.isalnum() or c in ("_", "-") for c in sv
            ):
                out[k] = sv
        elif k == "snapshot_id":
            if known_snapshot_ids:
                if sv in known_snapshot_ids:
                    out[k] = sv
            elif source_trusted and _SNAP_ID_RE.fullmatch(sv):
                out[k] = sv
        elif k == "committed_manifest_sha256":
            if _SHA256_HEX_RE.fullmatch(sv) and (
                (known_manifest_sha256 is not None and sv == known_manifest_sha256)
                or (source_trusted and known_manifest_sha256 is None)
            ):
                out[k] = sv
        elif k == "committed_run_status":
            if sv in _ALLOWED_RUN_STATUS_VALUES:
                out[k] = sv
        elif k in ("committed_revision", "commit_seq", "source_step", "step_index", "expected_version"):
            if sv.isascii() and sv.isdigit() and len(sv) <= 10:
                out[k] = sv
        elif k == "terminal_publish_confirmed":
            if sv in ("true", "false"):
                out[k] = sv
        elif k == "signal":
            if sv in _ALLOWED_SIGNALS:
                out[k] = sv
        elif k == "stage":
            if sv in _ALLOWED_STAGES:
                out[k] = sv
        elif k == "reason":
            if sv in _ALLOWED_REASON_ENUMS:
                out[k] = sv
        elif k == "control_request_id":
            if sv in known_control_request_ids:
                out[k] = sv
    return out


def _static_diagnostic_summary(
    code: ErrorCode,
    phase: str,
    field: str | None,
    related_ids: Mapping[str, str],
) -> tuple[str, str]:
    """Deterministic static (impact, message) for untrusted, relayed, or on-disk diagnostics."""
    if phase == "runtime.signal":
        sig = related_ids.get("signal")
        msg = f"Job interrupted by {sig}." if sig in _ALLOWED_SIGNALS else "Job was abnormally interrupted by a signal."
        return ("Job was abnormally interrupted before reaching a clean terminal state.", msg)
    if phase == "batch.config.expanded_task_id":
        return (
            "The expanded task_id is too long to resume safely.",
            "Shorten task_id so that it fits within 128 characters including the seed suffix (_s<seed>).",
        )
    if phase == "batch.interrupt":
        return (
            "Batch execution was interrupted by a signal before completing all tasks.",
            "Batch interrupted by signal; state saved for resume.",
        )
    if phase in ("forward", "backward.forward", "engine.forward", "engine.eval.forward"):
        return (
            "Model forward pass failed execution checks.",
            "Non-finite or invalid forward model output detected.",
        )
    if phase in ("backward", "backward.input", "backward.precision", "engine.backward"):
        return (
            "Backward gradient computation failed execution checks.",
            "Non-finite or incompatible gradient detected during backward pass.",
        )
    if phase.startswith("input_prepare"):
        return (
            "Problem input preparation failed contract validation.",
            "Configured problem specification failed input preparation checks.",
        )
    if phase in ("api.candidate", "api.score.candidate", "engine.candidate"):
        return (
            "Candidate failed contract validation against the prepared problem.",
            "Provided candidate disagrees with the configured DesignSpace or problem contract.",
        )
    if phase in ("loss.metadata", "loss.protocol"):
        return (
            "Loss extension metadata failed contract validation.",
            "Loss extension metadata or protocol declaration is invalid.",
        )
    if phase == "loss.output":
        return (
            "Loss evaluation produced invalid output.",
            "Loss computation returned non-finite or malformed scalar output.",
        )
    if phase in ("optimizer.protocol", "optimizer.init", "optimizer.serialize"):
        return (
            "Optimizer extension failed contract validation.",
            "Optimizer extension metadata, state, or protocol validation failed.",
        )
    if phase == "optimizer.deserialize":
        return (
            "Serialized optimizer state failed integrity verification.",
            "Serialized optimizer state header or payload is incompatible or corrupt.",
        )
    if phase in ("optimizer.step", "optimizer.postcheck"):
        return (
            "Optimizer step failed execution checks.",
            "Optimizer parameter update produced non-finite or invalid state.",
        )
    if phase.startswith("schedule"):
        return (
            "Schedule specification or state failed validation.",
            "Schedule definition or state transition violated contract constraints.",
        )
    if phase.startswith("features."):
        return (
            "Model feature construction failed validation.",
            "Prepared state features violated structural or contract invariants.",
        )
    if phase == "extension.error":
        return (
            "Extension raised an error during processing.",
            "Custom extension failed with a structured error.",
        )

    if code == ErrorCode.READ:
        reason = related_ids.get("reason")
        if reason == "missing":
            return (
                "Required input source does not exist.",
                f"Missing required input source for {field}." if field else "Required input source is missing.",
            )
        if reason == "permission":
            return (
                "Required input source is not readable due to permissions.",
                f"Permission denied reading {field}." if field else "Permission denied reading required input source.",
            )
        if reason == "not_a_file":
            return (
                "Expected a readable file path.",
                f"Expected a file for {field}, but path is a directory." if field else "Expected a file, but path is a directory.",
            )
        if reason == "not_a_directory":
            return (
                "Expected a readable directory path.",
                f"Expected a directory for {field}, but path is not a directory." if field else "Expected a directory, but path is not a directory.",
            )
    if code == ErrorCode.CONFIG and phase in ("reports.config", "config.export", "config.export_format"):
        return (
            "Unsupported export format requested.",
            "Unsupported export format; expected 'json' or 'markdown'.",
        )
    if code == ErrorCode.CONTRACT and phase in ("control.checkpoint", "storage.control"):
        return (
            "Checkpoint request cannot be accepted for the current job state.",
            "Cannot accept checkpoint request for the current job state.",
        )
    if code == ErrorCode.CONTRACT and phase == "control.stop":
        return (
            "Stop request cannot be accepted for the current job state.",
            "Cannot accept stop request for the current job state.",
        )
    if code == ErrorCode.CONTRACT and phase == "reports.contract":
        return (
            "Run cannot be exported in its current state.",
            "Run is not exportable in its current state.",
        )

    by_code: dict[ErrorCode, tuple[str, str]] = {
        ErrorCode.USAGE: (
            "Invalid invocation arguments or request shape.",
            "Request usage validation failed.",
        ),
        ErrorCode.READ: (
            "Required input source could not be read.",
            f"Cannot read required input source for {field}." if field else "Input source is missing or unreadable.",
        ),
        ErrorCode.CONFIG: (
            "Configuration validation failed.",
            f"Invalid configuration for {field}." if field else "Configuration failed validation.",
        ),
        ErrorCode.CONTRACT: (
            "Operation violated contract requirements.",
            f"Contract validation failed for {field}." if field else "Contract validation failed.",
        ),
        ErrorCode.INTEGRITY: (
            "Artifact or identity integrity verification failed.",
            f"Integrity verification failed for {field}." if field else "Manifest or artifact integrity verification failed.",
        ),
        ErrorCode.DESTINATION: (
            "Destination path or atomic publication failed.",
            f"Destination conflict, isolation violation, or write failure for {field}."
            if field
            else "Destination conflict, isolation violation, or write failure.",
        ),
        ErrorCode.EXECUTION: (
            "Run execution failed.",
            "Execution aborted due to a runtime or numerical failure.",
        ),
        ErrorCode.INTERNAL: (
            "Unexpected internal error prevented completing the request.",
            "Unexpected internal failure.",
        ),
    }
    return by_code.get(code, ("Operation failed.", "Request failed."))


def sanitize_public_diagnostic(
    diag: Diagnostic,
    *,
    source_trusted: bool,
    default_phase: str = "extension.error",
    field_projector: Callable[[str], tuple[str, bool]] | None = None,
    known_run_id: str | None = None,
    known_snapshot_ids: frozenset[str] = frozenset(),
    known_manifest_sha256: str | None = None,
    known_control_request_ids: frozenset[str] = frozenset(),
) -> Diagnostic:
    """Project any Diagnostic through the structural public safety boundary (idempotent)."""
    safe_default = default_phase if default_phase in _EXACT_KNOWN_PHASES else "extension.error"
    safe_phase = diag.phase if (isinstance(diag.phase, str) and diag.phase in _EXACT_KNOWN_PHASES) else safe_default
    safe_field = _project_safe_field(diag.field, field_projector=field_projector)
    safe_rel = _project_safe_related_ids(
        diag.related_ids,
        source_trusted=source_trusted,
        known_run_id=known_run_id,
        known_snapshot_ids=known_snapshot_ids,
        known_manifest_sha256=known_manifest_sha256,
        known_control_request_ids=known_control_request_ids,
    )
    if source_trusted:
        impact = diag.impact if isinstance(diag.impact, str) else ""
        message = diag.message if isinstance(diag.message, str) else ""
    else:
        impact, message = _static_diagnostic_summary(diag.code, safe_phase, safe_field, safe_rel)
    return Diagnostic(
        code=diag.code,
        phase=safe_phase,
        field=safe_field,
        impact=impact,
        message=message,
        related_ids=safe_rel,
    )


def sanitize_status_diagnostic_dict(
    raw_diag: Any,
    *,
    known_run_id: str | None = None,
    known_snapshot_ids: frozenset[str] = frozenset(),
    known_manifest_sha256: str | None = None,
    known_control_request_ids: frozenset[str] = frozenset(),
    field_projector: Callable[[str], tuple[str, bool]] | None = None,
) -> dict[str, Any] | None:
    """Sanitize an on-disk manifest['diagnostic'] mapping for successful status/check payloads."""
    if raw_diag is None:
        return None
    if not isinstance(raw_diag, Mapping):
        safe_d = sanitize_public_diagnostic(
            Diagnostic(code=ErrorCode.INTERNAL, phase="runtime.execute"),
            source_trusted=False,
            default_phase="runtime.execute",
            field_projector=field_projector,
            known_run_id=known_run_id,
            known_snapshot_ids=known_snapshot_ids,
            known_manifest_sha256=known_manifest_sha256,
            known_control_request_ids=known_control_request_ids,
        )
    else:
        raw_code = raw_diag.get("code")
        try:
            code = ErrorCode(raw_code) if isinstance(raw_code, str) else ErrorCode.INTERNAL
        except ValueError:
            code = ErrorCode.INTERNAL
        raw_phase = raw_diag.get("phase")
        raw_field = raw_diag.get("field")
        raw_rel = raw_diag.get("related_ids")
        probe = Diagnostic(
            code=code,
            phase=raw_phase if isinstance(raw_phase, str) else "runtime.execute",
            field=raw_field if isinstance(raw_field, str) else None,
            impact="",
            message="",
            related_ids=raw_rel if isinstance(raw_rel, Mapping) else {},
        )
        safe_d = sanitize_public_diagnostic(
            probe,
            source_trusted=False,
            default_phase="runtime.execute",
            field_projector=field_projector,
            known_run_id=known_run_id,
            known_snapshot_ids=known_snapshot_ids,
            known_manifest_sha256=known_manifest_sha256,
            known_control_request_ids=known_control_request_ids,
        )
    return {
        "code": safe_d.code.value,
        "phase": safe_d.phase,
        "field": safe_d.field,
        "impact": safe_d.impact,
        "message": safe_d.message,
        "related_ids": dict(sorted(safe_d.related_ids.items())),
    }


class _SignalInterrupted(BaseException):
    """Internal exception raised when SIGINT/SIGTERM interrupts an active job."""

    def __init__(self, signum: int) -> None:
        self.signum = signum
        try:
            self.sig_name = signal.Signals(signum).name
        except ValueError:
            self.sig_name = f"SIG_{signum}"
        super().__init__(f"Interrupted by {self.sig_name}")


def _thaw_json(value: Any) -> Any:
    """Recursively convert frozen mappings/tuples to plain JSON-serializable structures."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.EXECUTION,
                    phase="runtime.serialize",
                    field="value",
                    impact="Non-finite float cannot be persisted in job records.",
                    message="Encountered non-finite floating-point value during serialization.",
                )
            )
        return value
    if isinstance(value, Mapping):
        return {str(k): _thaw_json(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_thaw_json(v) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _thaw_json(dataclasses.asdict(value))
    raise HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONTRACT,
            phase="runtime.serialize",
            field="value",
            impact="Non-JSON-serializable value cannot be coerced silently.",
            message=f"Unsupported value type {type(value).__name__} for JSON record.",
        )
    )


_ALLOWED_OPTIMIZER_ARRAY_DTYPES: frozenset[str] = frozenset({
    "bfloat16",
    "float16",
    "float32",
    "float64",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "bool",
})


def _preserve_optimizer_host_tree(
    value: Any,
    *,
    require_root_mapping: bool = False,
    _field: str = "optimizer_state",
) -> Any:
    """Validate and preserve custom optimizer host state losslessly before snapshot writes.

    Matches ``storage._encode_optimizer_state_host`` / ``_decode_optimizer_state_host``:
    - Enforces root ``Mapping`` when ``require_root_mapping=True``.
    - Preserves exact ``tuple`` vs ``list`` container distinction (rejecting subclasses such as
      ``NamedTuple`` that cannot round-trip without type loss).
    - Preserves ``Mapping`` entries (including ``MappingProxyType``) strictly with ``str`` keys
      only (rejecting non-``str`` keys rather than silently coercing/colliding via ``str(k)``).
    - Validates numeric array leaves (including 0-D ``shape=()`` and ``bfloat16``) for allowed
      dtypes (``CONTRACT``) and finiteness (``EXECUTION``) before any snapshot file is written.
    """
    if require_root_mapping and not isinstance(value, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="runtime.checkpoint",
                field=_field,
                impact="Custom optimizer serialized state root must be a mapping.",
                message=f"Optimizer serialized state must be a mapping, got {type(value).__name__}.",
            )
        )

    def _walk(node: Any, path: str) -> Any:
        if isinstance(node, Enum):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="runtime.checkpoint",
                    field=path,
                    impact="Custom optimizer serialized state contains an unsupported Enum value.",
                    message=f"Unsupported optimizer_state leaf type {type(node).__name__}.",
                )
            )
        if node is None or type(node) in (bool, int, str):
            return node
        if isinstance(node, float):
            if not math.isfinite(node):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.EXECUTION,
                        phase="runtime.checkpoint",
                        field=path,
                        impact="Non-finite float in optimizer state cannot be persisted.",
                        message="Optimizer state contains non-finite float.",
                    )
                )
            return float(node)
        if (
            not isinstance(node, (type, bool, int, float, str, bytes, bytearray))
            and hasattr(node, "dtype")
            and hasattr(node, "shape")
        ):
            raw_shape = getattr(node, "shape", None)
            if not isinstance(raw_shape, tuple) or not all(
                isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in raw_shape
            ):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="runtime.checkpoint",
                        field=path,
                        impact="Custom optimizer serialized state contains a malformed array-like leaf.",
                        message=f"Unsupported optimizer_state leaf type {type(node).__name__}.",
                    )
                )
            dname = str(getattr(node, "dtype", ""))
            if dname not in _ALLOWED_OPTIMIZER_ARRAY_DTYPES:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="runtime.checkpoint",
                        field=_field,
                        impact="Custom optimizer serialized state contains an array with unsupported dtype.",
                        message="Unsupported optimizer_state array dtype.",
                    )
                )
            import numpy as np  # noqa: PLC0415

            if dname == "bfloat16":
                np_bf = np.asarray(node)
                if np_bf.ndim > 0:
                    np_bf = np.ascontiguousarray(np_bf)
                if str(np_bf.dtype) == "bfloat16":
                    raw_u16 = np_bf.view(np.uint16)
                else:
                    raw_u16 = np.asarray(node.view(np.uint16), dtype=np.uint16)
                if not bool(np.all((raw_u16 & np.uint16(0x7F80)) != np.uint16(0x7F80))):
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.EXECUTION,
                            phase="runtime.checkpoint",
                            field=path,
                            impact="Non-finite bfloat16 array in optimizer state cannot be persisted.",
                            message="Optimizer state contains non-finite bfloat16 array values.",
                        )
                    )
            else:
                arr = np.asarray(node)
                if str(arr.dtype) not in _ALLOWED_OPTIMIZER_ARRAY_DTYPES:
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase="runtime.checkpoint",
                            field=_field,
                            impact="Custom optimizer serialized state contains an array with unsupported dtype.",
                            message="Unsupported optimizer_state array dtype.",
                        )
                    )
                if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.EXECUTION,
                            phase="runtime.checkpoint",
                            field=path,
                            impact="Non-finite floating array in optimizer state cannot be persisted.",
                            message="Optimizer state contains non-finite array values.",
                        )
                    )
            return node
        if isinstance(node, Mapping):
            for k in node.keys():
                if type(k) is not str:
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONTRACT,
                            phase="runtime.checkpoint",
                            field=_field,
                            impact="Custom optimizer serialized state mapping contains a non-string key.",
                            message=f"Optimizer state mapping keys must be str, got {type(k).__name__}.",
                        )
                    )
            out_map: dict[str, Any] = {}
            for k in sorted(node.keys()):
                out_map[k] = _walk(node[k], _field)
            return out_map
        if type(node) is tuple:
            return tuple(_walk(v, _field) for v in node)
        if type(node) is list:
            return [_walk(v, _field) for v in node]
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="runtime.checkpoint",
                field=path,
                impact="Custom optimizer serialized state contains an unsupported non-serializable type.",
                message=f"Unsupported optimizer_state leaf type {type(node).__name__}.",
            )
        )

    return _walk(value, _field)


def _extension_identity_to_dict(ext: ExtensionIdentity) -> dict[str, Any]:
    ext.verify_digest()
    return ext.to_mapping()


_GIT_SHA40_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{40}$")
_GIT_TIMEOUT_SECONDS: Final[float] = 5.0
_GIT_PROD_PATHS: Final[tuple[str, ...]] = ("src/hallucination_lab", "pyproject.toml")
_GIT_GAP_NOT_CHECKOUT: Final[str] = "Installed package is not in a verified source git checkout; use source_tree_digest for code identity."
_GIT_GAP_UNAVAILABLE: Final[str] = "Git commit could not be verified (git unavailable, timed out, or no valid HEAD); use source_tree_digest for code identity."
_GIT_GAP_DIRTY: Final[str] = "Source git checkout has uncommitted production changes; git_commit omitted; use source_tree_digest for code identity."


def _detect_git_commit(package_root: Path | None = None) -> tuple[str | None, str | None]:
    """Return verified git HEAD SHA only for a clean checkout of this package."""
    try:
        pkg_root = Path(__file__).resolve().parent if package_root is None else Path(package_root).resolve()
        repo_root = pkg_root.parent.parent
        pyproject_path = repo_root / "pyproject.toml"
        if pkg_root.name != "hallucination_lab" or pkg_root.parent.name != "src" or not pyproject_path.is_file() or not (repo_root / ".git").exists():
            return None, _GIT_GAP_NOT_CHECKOUT
        project = tomllib.loads(pyproject_path.read_text(encoding="utf-8")).get("project")
        if not isinstance(project, Mapping) or project.get("name") != "hallucination-lab":
            return None, _GIT_GAP_NOT_CHECKOUT
    except (OSError, ValueError):
        return None, _GIT_GAP_NOT_CHECKOUT

    git_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    git_env.update({"LC_ALL": "C", "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"})
    if repo_root.parent != repo_root:
        git_env["GIT_CEILING_DIRECTORIES"] = str(repo_root.parent)

    def _git(*args: str) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                ["git", "--no-optional-locks", "-C", str(repo_root), *args],
                capture_output=True, text=True, env=git_env, timeout=_GIT_TIMEOUT_SECONDS, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None

    rev = _git("rev-parse", "--show-toplevel", "HEAD^{commit}")
    rev_lines = rev.stdout.splitlines() if rev and rev.returncode == 0 else []
    if len(rev_lines) != 2 or not _GIT_SHA40_RE.fullmatch(commit := rev_lines[1].strip().lower()):
        return None, _GIT_GAP_UNAVAILABLE
    try:
        if Path(rev_lines[0]).resolve() != repo_root:
            return None, _GIT_GAP_NOT_CHECKOUT
    except OSError:
        return None, _GIT_GAP_NOT_CHECKOUT

    tree = _git("ls-tree", "-r", "--name-only", "-z", commit, "--", *_GIT_PROD_PATHS)
    if tree is None or tree.returncode != 0:
        return None, _GIT_GAP_UNAVAILABLE
    head_files = {item for item in tree.stdout.split("\0") if item}
    if "src/hallucination_lab/runtime.py" not in head_files or "pyproject.toml" not in head_files:
        return None, _GIT_GAP_NOT_CHECKOUT

    try:
        disk_py = {f"src/hallucination_lab/{p.relative_to(pkg_root).as_posix()}" for p in pkg_root.rglob("*.py") if "__pycache__" not in p.parts}
    except OSError:
        return None, _GIT_GAP_UNAVAILABLE
    if disk_py != {p for p in head_files if p.startswith("src/hallucination_lab/") and p.endswith(".py")}:
        return None, _GIT_GAP_DIRTY

    diff = _git("diff", "--quiet", "--no-ext-diff", commit, "--", *_GIT_PROD_PATHS)
    if diff is None or diff.returncode not in (0, 1):
        return None, _GIT_GAP_UNAVAILABLE
    return (None, _GIT_GAP_DIRTY) if diff.returncode == 1 else (commit, None)


def _get_package_version() -> str:
    try:
        return importlib_metadata.version("hallucination-lab")
    except importlib_metadata.PackageNotFoundError:
        return "0.2.0.dev0"


def _is_non_empty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def compute_package_source_digest() -> str:
    """Compute path-independent SHA-256 over all installed ``hallucination_lab`` Python sources."""
    pkg_root = Path(__file__).resolve().parent
    file_hashes: dict[str, str] = {}
    for py_path in sorted(pkg_root.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel_posix = py_path.relative_to(pkg_root).as_posix()
        try:
            file_hashes[rel_posix] = hashlib.sha256(py_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.identity",
                    field="code_digest",
                    impact="Cannot compute authoritative package source identity.",
                    message=f"Failed reading package source file for code identity: {type(exc).__name__}.",
                )
            ) from exc
    if not file_hashes:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.identity",
                field="code_digest",
                impact="No Python source files found for package code identity.",
                message="Unable to compute non-empty package source_tree_digest.",
            )
        )
    return sha256_canonical_json(file_hashes)


def collect_required_environment_identity() -> dict[str, Any]:
    """Collect required numerical runtime environment identity (lazy JAX/NumPy import)."""
    try:
        import jax  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        devices = list(jax.devices())
        env = {
            "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
            "jax_version": str(getattr(jax, "__version__", "") or "").strip(),
            "numpy_version": str(getattr(np, "__version__", "") or "").strip(),
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
            "device_platform": str(devices[0].platform).strip() if devices else "",
        }
    except (ImportError, OSError, RuntimeError) as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.identity",
                field="environment",
                impact="Cannot determine required runtime environment identity.",
                message=f"Failed to inspect required runtime environment: {type(exc).__name__}.",
            )
        ) from exc

    for req_k in ("python_major_minor", "jax_version", "numpy_version", "device_platform"):
        if not _is_non_empty_str(env.get(req_k)):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.identity",
                    field=f"environment.{req_k}",
                    impact="Required environment identity field is empty; refusing unverified compatibility.",
                    message=f"Missing required environment identity field {req_k!r}.",
                )
            )
    return env


def _collect_adapter_identity(adapter: AF3AdapterProtocol) -> dict[str, Any]:
    """Extract model/weights digests and optional effective kernel policy from ``adapter``."""
    loaded = getattr(adapter, "loaded_params", None)
    raw_model = getattr(loaded, "model_digest", None) if loaded is not None else None
    if not _is_non_empty_str(raw_model):
        raw_model = getattr(adapter, "model_digest", None)
    raw_weights = getattr(loaded, "weights_digest", None) if loaded is not None else None
    if not _is_non_empty_str(raw_weights):
        raw_weights = getattr(adapter, "weights_digest", None)
    ident_hex = getattr(loaded, "identifier_hex", None) if loaded is not None else None
    out: dict[str, Any] = {
        "adapter_class": f"{type(adapter).__module__}.{type(adapter).__qualname__}",
        "model_digest": str(raw_model).strip() if _is_non_empty_str(raw_model) else "",
        "weights_digest": str(raw_weights).strip() if _is_non_empty_str(raw_weights) else "",
        "identifier_hex": str(ident_hex).strip() if _is_non_empty_str(ident_hex) else None,
    }
    raw_tier = getattr(adapter, "precision_tier", None)
    if raw_tier is None:
        raw_pol = getattr(adapter, "precision_policy", None)
        raw_tier = getattr(raw_pol, "tier", None)
    if isinstance(raw_tier, str) and raw_tier != "native":
        out["precision_tier"] = raw_tier
    raw_impl = getattr(adapter, "implementation", None)
    if isinstance(raw_impl, str) and raw_impl != "native":
        out["implementation"] = raw_impl
    raw_em = getattr(adapter, "execution_mode", None)
    if isinstance(raw_em, str) and raw_em != "auto":
        out["execution_mode"] = raw_em
    raw_cb = getattr(adapter, "compute_backend", None)
    if isinstance(raw_cb, str) and raw_cb != "native":
        out["compute_backend"] = raw_cb
    try:
        resolved_cgp = resolve_adapter_cuda_grad_precision(adapter)
    except ValueError as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.identity",
                field="model.cuda_grad_precision",
                impact="Adapter exposed invalid or inconsistent cuda_grad_precision metadata.",
                message="Adapter model.cuda_grad_precision must be one of ['bf16', 'fp32', 'tf32'] or null.",
            )
        ) from exc
    if isinstance(resolved_cgp, str):
        out["cuda_grad_precision"] = resolved_cgp
    raw_ekp = getattr(adapter, "effective_kernel_policy", None)
    if raw_ekp is not None:
        try:
            out["effective_kernel_policy"] = validate_canonical_json_mapping(
                raw_ekp,
                field="model.effective_kernel_policy",
            )
        except (TypeError, ValueError) as exc:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.identity",
                    field="model.effective_kernel_policy",
                    impact="Adapter exposed malformed or non-canonical effective_kernel_policy metadata.",
                    message=f"Adapter effective_kernel_policy must be a finite canonical JSON mapping ({type(exc).__name__}).",
                )
            ) from exc
    return out


def collect_runtime_provenance(
    *,
    resolved_config: ResolvedConfig,
    prepared: PreparedProblem,
    eval_protocol: EvalProtocol,
    schedule_spec_digest: str,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    root_seed: int,
    eval_seed: int,
    include_jax_devices: bool = True,
    from_saved_snapshot: bool = False,
) -> dict[str, Any]:
    """Collect honest provenance and explicit evidence gaps."""
    evidence_gaps: dict[str, str] = {}
    git_commit, git_gap = _detect_git_commit()
    if git_gap is not None:
        evidence_gaps["git_commit"] = git_gap

    jax_info: dict[str, Any] = {
        "jax_version": None,
        "platform": None,
        "device_count": None,
        "device_kinds": [],
        "xla_determinism": inspect_xla_determinism_state(),
    }
    peak_gpu_bytes: int | None = None

    if include_jax_devices:
        try:
            import jax  # noqa: PLC0415

            devices = list(jax.devices())
            jax_info["jax_version"] = str(getattr(jax, "__version__", "unknown"))
            jax_info["platform"] = str(devices[0].platform) if devices else None
            jax_info["device_count"] = len(devices)
            jax_info["device_kinds"] = [str(getattr(d, "device_kind", d.platform)) for d in devices]
            if devices and devices[0].platform in ("gpu", "cuda", "rocm"):
                try:
                    mstats = devices[0].memory_stats()
                    if isinstance(mstats, Mapping) and "peak_bytes_in_use" in mstats:
                        peak_gpu_bytes = int(mstats["peak_bytes_in_use"])
                    else:
                        evidence_gaps["peak_gpu_memory_bytes"] = "Device memory_stats did not report peak_bytes_in_use."
                except Exception:
                    evidence_gaps["peak_gpu_memory_bytes"] = "Device memory_stats unavailable."
            else:
                evidence_gaps["peak_gpu_memory_bytes"] = "Not applicable on non-GPU backend."
        except Exception:
            evidence_gaps["jax_runtime"] = "JAX device metadata unavailable."
    else:
        evidence_gaps["jax_runtime"] = "Deferred in read-only preflight check."
        evidence_gaps["peak_gpu_memory_bytes"] = "Not executed in preflight check."

    model_cfg = resolved_config.effective.get("model", {})
    adapter_id = _collect_adapter_identity(adapter)
    if not adapter_id["model_digest"]:
        evidence_gaps["model_digest"] = "Adapter did not expose a non-empty model_digest."
    if not adapter_id["weights_digest"]:
        evidence_gaps["weights_digest"] = "Adapter did not expose a non-empty weights_digest."

    raw_impl = model_cfg.get("implementation")
    if raw_impl is not None:
        eff_req_impl = str(raw_impl)
    elif from_saved_snapshot:
        eff_req_impl = legacy_default_implementation_for_tier(resolved_config.precision_policy.tier)
    else:
        eff_req_impl = default_implementation_for_tier(resolved_config.precision_policy.tier)
    if eff_req_impl in CUDA_IMPLEMENTATIONS:
        raw_cgp = model_cfg.get("cuda_grad_precision")
        if raw_cgp is not None:
            eff_req_cgp: str | None = str(raw_cgp)
        elif from_saved_snapshot:
            eff_req_cgp = LEGACY_DEFAULT_CUDA_GRAD_PRECISION
        else:
            eff_req_cgp = default_cuda_grad_precision_for_implementation(eff_req_impl)
    else:
        eff_req_cgp = None

    code_digest = compute_package_source_digest()
    env_identity = collect_required_environment_identity() if include_jax_devices else None
    return {
        "package_version": _get_package_version(),
        "source_tree_digest": code_digest,
        "environment": env_identity,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_commit": git_commit,
        "jax": jax_info,
        "model": {
            "backend": str(model_cfg.get("backend", "af3")),
            "model_name": model_cfg.get("model_name"),
            "num_msa": int(model_cfg.get("num_msa", 1024)),
            "msa_sampling": str(model_cfg.get("msa_sampling", "af3")),
            "precision_tier": resolved_config.precision_policy.tier,
            "requested_tier": resolved_config.precision_policy.tier,
            "actual_tier": resolved_config.precision_policy.tier,
            "implementation": eff_req_impl,
            "requested_implementation": eff_req_impl,
            "actual_implementation": str(
                (adapter_id.get("effective_kernel_policy") or {}).get("execution", {}).get(
                    "actual_implementation",
                    eff_req_impl,
                )
            ),
            "execution_mode": str(model_cfg.get("execution_mode", "auto")),
            "requested_execution_mode": str(model_cfg.get("execution_mode", "auto")),
            "actual_execution_mode": str(model_cfg.get("execution_mode", "auto")),
            "requested_backend": str(
                (adapter_id.get("effective_kernel_policy") or {}).get("execution", {}).get(
                    "requested_backend",
                    "sbp_cuda_r10"
                    if eff_req_impl in CUDA_IMPLEMENTATIONS
                    else "jax_xla_tokamax_triton_cublas",
                )
            ),
            "actual_backend": str(
                (adapter_id.get("effective_kernel_policy") or {}).get("execution", {}).get(
                    "actual_backend",
                    "jax_xla_tokamax_triton_cublas",
                )
            ),
            "fallback_occurred": bool(
                (adapter_id.get("effective_kernel_policy") or {}).get("execution", {}).get(
                    "fallback_occurred", False
                )
            ),
            "fallback_reason": (adapter_id.get("effective_kernel_policy") or {}).get("execution", {}).get(
                "fallback_reason", None
            ),
            "requested_cuda_grad_precision": eff_req_cgp,
            # Actual execution precision starts as None until observed CUDA calls run
            # (synced by _finalize_provenance_metrics; configured precision lives in effective_kernel_policy).
            "actual_cuda_grad_precision": None,
            "msa_selection": summarize_prepared_msa_selection(
                prepared,
                num_msa=int(model_cfg.get("num_msa", 1024)),
            ),
            **adapter_id,
        },
        "extensions": {
            k: _extension_identity_to_dict(v)
            for k, v in sorted(extensions_identities.items())
        },
        "digests": {
            "config_digest": resolved_config.config_digest,
            "problem_digest": prepared.problem_digest,
            "space_digest": prepared.design_space.space_digest,
            "alphabet_digest": prepared.design_space.alphabet_digest,
            "precision_policy_digest": resolved_config.precision_policy.policy_digest,
            "eval_protocol_digest": eval_protocol.eval_protocol_digest,
            "schedule_spec_digest": schedule_spec_digest,
        },
        "randomness": {
            "root_seed": int(root_seed),
            "eval_seed": int(eval_seed),
            "eval_rng_policy": eval_protocol.eval_rng_policy,
        },
        "resource_metrics": {
            "wall_seconds": None,
            "max_rss_kb": None,
            "peak_gpu_memory_bytes": peak_gpu_bytes,
        },
        "evidence_gaps": evidence_gaps,
    }


def snapshot_fast_cuda_execution(adapter: Any) -> dict[str, Any] | None:
    """Capture pre-run Fast CUDA call counters so reused adapters emit exact per-run deltas."""
    fn = getattr(adapter, "fast_cuda_execution_stats", None)
    if not callable(fn):
        return None
    raw = fn()
    if not isinstance(raw, Mapping):
        return None
    out_snap: dict[str, Any] = {
        "fast_cuda_configured": bool(raw.get("fast_cuda_configured", False)),
        "requested_implementation": str(
            raw.get("requested_implementation")
            or getattr(adapter, "implementation", "native")
        ),
        "init_fallback_reason": raw.get("init_fallback_reason"),
        "cuda_calls": int(raw.get("cuda_calls", 0)),
        "runtime_jax_fallback_calls": int(raw.get("runtime_jax_fallback_calls", 0)),
        "runtime_fallback_counts": {
            str(k): int(v) for k, v in (raw.get("runtime_fallback_counts") or {}).items()
        },
    }
    if "cuda_backward_calls" in raw:
        out_snap["cuda_backward_calls"] = int(raw["cuda_backward_calls"])
    if "cuda_template_backward_ran_calls" in raw:
        out_snap["cuda_template_backward_ran_calls"] = int(raw["cuda_template_backward_ran_calls"])
    for k in (
        "requested_cuda_grad_precision",
        "cuda_prefix_precision",
        "cuda_grad_precision",
        "cuda_allow_graph",
        "cuda_template_gradient",
    ):
        if k in raw:
            out_snap[k] = raw[k]
    return out_snap


def summarize_fast_cuda_execution(
    adapter: Any,
    start_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Summarize actual per-run CUDA vs JAX fallback execution without mutating model identity."""
    end = snapshot_fast_cuda_execution(adapter)
    if end is None:
        return None
    s_cuda = int(start_snapshot.get("cuda_calls", 0)) if isinstance(start_snapshot, Mapping) else 0
    s_fb = int(start_snapshot.get("runtime_jax_fallback_calls", 0)) if isinstance(start_snapshot, Mapping) else 0
    s_counts = (
        dict(start_snapshot.get("runtime_fallback_counts") or {})
        if isinstance(start_snapshot, Mapping)
        else {}
    )
    cuda_calls = max(0, int(end["cuda_calls"]) - s_cuda)
    fb_calls = max(0, int(end["runtime_jax_fallback_calls"]) - s_fb)
    delta_counts: dict[str, int] = {}
    for reason, cnt in sorted(end["runtime_fallback_counts"].items()):
        d = int(cnt) - int(s_counts.get(reason, 0))
        if d > 0:
            delta_counts[reason] = d
    configured = bool(end["fast_cuda_configured"])
    req_impl = str(end.get("requested_implementation") or "native")
    init_fb = end.get("init_fallback_reason")
    if not configured and cuda_calls == 0 and fb_calls == 0 and req_impl not in CUDA_IMPLEMENTATIONS:
        return None
    if not configured:
        eff_backend = "jax_fallback"
    elif cuda_calls > 0 and fb_calls == 0:
        eff_backend = "sbp_cuda_r10"
    elif cuda_calls == 0 and fb_calls > 0:
        eff_backend = "jax_fallback"
    elif cuda_calls > 0 and fb_calls > 0:
        eff_backend = "mixed_cuda_and_jax_fallback"
    else:
        eff_backend = "configured_cuda_no_calls"
    fallback_occurred = bool((not configured) or fb_calls > 0)
    if req_impl == "balanced_cuda":
        actual_impl = "balanced_jax" if fallback_occurred else "balanced_cuda"
    elif req_impl == "fast":
        actual_impl = "fast_jax_fallback" if fallback_occurred else "fast"
    else:
        actual_impl = req_impl
    all_reasons = list(delta_counts.keys())
    if init_fb is not None and str(init_fb) not in all_reasons:
        all_reasons.insert(0, str(init_fb))
    summary: dict[str, Any] = {
        "fast_cuda_configured": configured,
        "requested_implementation": req_impl,
        "actual_implementation": actual_impl,
        "fallback_occurred": fallback_occurred,
        "init_fallback_reason": None if init_fb is None else str(init_fb),
        "effective_runtime_backend": eff_backend,
        "cuda_calls": cuda_calls,
        "runtime_jax_fallback_calls": fb_calls,
        "runtime_fallback_reasons": all_reasons,
        "runtime_fallback_counts": delta_counts,
    }
    if "cuda_backward_calls" in end:
        s_bwd = int(start_snapshot.get("cuda_backward_calls", 0)) if isinstance(start_snapshot, Mapping) else 0
        summary["cuda_backward_calls"] = max(0, int(end["cuda_backward_calls"]) - s_bwd)
    if "cuda_template_backward_ran_calls" in end:
        s_tbwd = int(start_snapshot.get("cuda_template_backward_ran_calls", 0)) if isinstance(start_snapshot, Mapping) else 0
        summary["cuda_template_backward_ran_calls"] = max(0, int(end["cuda_template_backward_ran_calls"]) - s_tbwd)
    raw_req_cgp = end.get("requested_cuda_grad_precision")
    if raw_req_cgp is None and req_impl in CUDA_IMPLEMENTATIONS:
        try:
            raw_req_cgp = resolve_adapter_cuda_grad_precision(
                adapter,
                implementation=req_impl,  # type: ignore[arg-type]
            )
        except ValueError:
            raw_req_cgp = None
    if raw_req_cgp is None and req_impl in CUDA_IMPLEMENTATIONS:
        raw_req_cgp = (
            str(end["cuda_grad_precision"]).lower()
            if end.get("cuda_grad_precision") is not None
            else default_cuda_grad_precision_for_implementation(req_impl)
        )
    req_cgp_norm = None if raw_req_cgp is None else str(raw_req_cgp).lower()
    raw_end_cgp = end.get("cuda_grad_precision")
    end_cgp_norm = None if raw_end_cgp is None else str(raw_end_cgp).lower()
    if (
        eff_backend in ("jax_fallback", "configured_cuda_no_calls")
        or not configured
        or cuda_calls == 0
    ):
        actual_cgp: str | None = None
    elif eff_backend == "mixed_cuda_and_jax_fallback":
        base_cgp = end_cgp_norm or req_cgp_norm or default_cuda_grad_precision_for_implementation(req_impl)
        actual_cgp = f"mixed_{base_cgp}_and_jax_fallback"
    else:
        actual_cgp = end_cgp_norm or req_cgp_norm
    summary["requested_cuda_grad_precision"] = req_cgp_norm
    summary["actual_cuda_grad_precision"] = actual_cgp
    for k in ("cuda_prefix_precision", "cuda_grad_precision", "cuda_allow_graph", "cuda_template_gradient"):
        if k in end:
            # Never claim an actual CUDA grad precision when zero CUDA calls executed.
            if k == "cuda_grad_precision" and (
                eff_backend in ("jax_fallback", "configured_cuda_no_calls") or cuda_calls == 0
            ):
                continue
            summary[k] = end[k]
    return summary


def build_execution_summary(
    *,
    precision_tier: str,
    requested_implementation: str,
    execution_mode: str,
    adapter: Any,
    fast_cuda_execution: Mapping[str, Any] | None = None,
    requested_cuda_grad_precision: str | None = None,
) -> dict[str, Any]:
    """Build unified requested/actual tier, implementation, mode, backend, and fallback summary."""
    ekp_exec: Mapping[str, Any] = {}
    ekp_cb: Mapping[str, Any] = {}
    raw_ekp = getattr(adapter, "effective_kernel_policy", None)
    if callable(raw_ekp):
        raw_ekp = raw_ekp()
    if isinstance(raw_ekp, Mapping):
        if isinstance(raw_ekp.get("execution"), Mapping):
            ekp_exec = raw_ekp["execution"]
        if isinstance(raw_ekp.get("compute_backend"), Mapping):
            ekp_cb = raw_ekp["compute_backend"]

    req_tier = str(precision_tier)
    req_impl = str(requested_implementation)
    req_mode = str(execution_mode)
    req_backend = str(
        ekp_exec.get(
            "requested_backend",
            "sbp_cuda_r10" if req_impl in CUDA_IMPLEMENTATIONS else "jax_xla_tokamax_triton_cublas",
        )
    )
    act_impl = str(ekp_exec.get("actual_implementation", req_impl))
    act_backend = str(ekp_exec.get("actual_backend", "jax_xla_tokamax_triton_cublas"))
    fb_occurred = bool(ekp_exec.get("fallback_occurred", False))
    fb_reason = ekp_exec.get("fallback_reason", None)
    fb_reason_str = None if fb_reason is None else str(fb_reason)

    if fast_cuda_execution is not None:
        act_impl = str(fast_cuda_execution.get("actual_implementation", act_impl))
        fb_occurred = bool(fast_cuda_execution.get("fallback_occurred", fb_occurred))
        eff_rt_backend = str(fast_cuda_execution.get("effective_runtime_backend", act_backend))
        if fb_occurred:
            act_backend = eff_rt_backend
            reasons = fast_cuda_execution.get("runtime_fallback_reasons")
            if isinstance(reasons, (list, tuple)) and len(reasons) > 0:
                fb_reason_str = str(reasons[0])
            elif fast_cuda_execution.get("init_fallback_reason") is not None:
                fb_reason_str = str(fast_cuda_execution["init_fallback_reason"])
        else:
            if eff_rt_backend == "sbp_cuda_r10":
                act_backend = "sbp_cuda_r10"
            elif eff_rt_backend == "configured_cuda_no_calls" and bool(
                fast_cuda_execution.get("fast_cuda_configured", False)
            ):
                act_backend = "sbp_cuda_r10"
            fb_reason_str = None

    req_cgp: str | None = None
    act_cgp: str | None = None
    if req_impl in CUDA_IMPLEMENTATIONS:
        raw_req_cgp = requested_cuda_grad_precision
        if raw_req_cgp is None and fast_cuda_execution is not None:
            raw_req_cgp = fast_cuda_execution.get("requested_cuda_grad_precision")
        if raw_req_cgp is None:
            try:
                raw_req_cgp = resolve_adapter_cuda_grad_precision(
                    adapter,
                    implementation=req_impl,  # type: ignore[arg-type]
                )
            except ValueError:
                raw_req_cgp = None
        if raw_req_cgp is None and ekp_cb.get("cuda_grad_precision") is not None:
            raw_req_cgp = str(ekp_cb["cuda_grad_precision"]).lower()
        req_cgp = (
            default_cuda_grad_precision_for_implementation(req_impl)
            if raw_req_cgp is None
            else str(raw_req_cgp).lower()
        )
        if fast_cuda_execution is not None and "actual_cuda_grad_precision" in fast_cuda_execution:
            raw_act_cgp = fast_cuda_execution["actual_cuda_grad_precision"]
            act_cgp = None if raw_act_cgp is None else str(raw_act_cgp).lower()
        elif fast_cuda_execution is not None:
            eff_rt_backend = str(fast_cuda_execution.get("effective_runtime_backend", act_backend))
            obs_cuda_calls = int(fast_cuda_execution.get("cuda_calls", 0))
            if (
                eff_rt_backend in ("jax_fallback", "configured_cuda_no_calls")
                or not bool(fast_cuda_execution.get("fast_cuda_configured", False))
                or obs_cuda_calls == 0
            ):
                act_cgp = None
            elif eff_rt_backend == "mixed_cuda_and_jax_fallback":
                raw_base = fast_cuda_execution.get("cuda_grad_precision") or ekp_cb.get("cuda_grad_precision") or req_cgp
                act_cgp = f"mixed_{str(raw_base).lower()}_and_jax_fallback"
            else:
                raw_base = fast_cuda_execution.get("cuda_grad_precision") or ekp_cb.get("cuda_grad_precision") or req_cgp
                act_cgp = str(raw_base).lower()
        else:
            # Without runtime call counters, zero CUDA calls are proven; keep actual precision None.
            act_cgp = None

    return {
        "requested_tier": req_tier,
        "actual_tier": req_tier,
        "requested_implementation": req_impl,
        "actual_implementation": act_impl,
        "requested_execution_mode": req_mode,
        "actual_execution_mode": req_mode,
        "requested_backend": req_backend,
        "actual_backend": act_backend,
        "requested_cuda_grad_precision": req_cgp,
        "actual_cuda_grad_precision": act_cgp,
        "fallback_occurred": fb_occurred,
        "fallback_reason": fb_reason_str,
    }


def _finalize_provenance_metrics(
    provenance: dict[str, Any],
    *,
    elapsed_seconds: float,
    fast_cuda_execution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    out = _thaw_json(provenance)
    rm = dict(out.get("resource_metrics", {}))
    rm["wall_seconds"] = float(elapsed_seconds)
    try:
        # On Linux ru_maxrss is in KiB; on macOS it is bytes.
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        rm["max_rss_kb"] = rss if sys.platform != "darwin" else rss // 1024
    except Exception:
        rm["max_rss_kb"] = None
        out.setdefault("evidence_gaps", {})["max_rss_kb"] = "OS rusage unavailable."
    try:
        if "jax" in sys.modules:
            import jax  # noqa: PLC0415

            devices = list(jax.devices())
            if devices and devices[0].platform in ("gpu", "cuda", "rocm"):
                mstats = devices[0].memory_stats()
                if isinstance(mstats, Mapping) and "peak_bytes_in_use" in mstats:
                    rm["peak_gpu_memory_bytes"] = int(mstats["peak_bytes_in_use"])
                    out.get("evidence_gaps", {}).pop("peak_gpu_memory_bytes", None)
    except Exception:
        pass
    out["resource_metrics"] = rm
    if fast_cuda_execution is not None:
        fce = _thaw_json(fast_cuda_execution)
        out["fast_cuda_execution"] = fce
        # Sync top-level provenance.model actual execution fields from real runtime counts
        # while keeping static model.effective_kernel_policy untouched for resume identity.
        model_meta = out.get("model")
        if isinstance(model_meta, dict):
            model_meta["actual_implementation"] = str(
                fce.get("actual_implementation", model_meta.get("actual_implementation", ""))
            )
            fb_occ = bool(fce.get("fallback_occurred", False))
            model_meta["fallback_occurred"] = fb_occ
            eff_rt_backend = str(fce.get("effective_runtime_backend", ""))
            if fb_occ:
                if eff_rt_backend:
                    model_meta["actual_backend"] = eff_rt_backend
                reasons = fce.get("runtime_fallback_reasons")
                if isinstance(reasons, list) and reasons:
                    model_meta["fallback_reason"] = str(reasons[0])
                elif fce.get("init_fallback_reason") is not None:
                    model_meta["fallback_reason"] = str(fce["init_fallback_reason"])
            else:
                if eff_rt_backend in ("sbp_cuda_r10", "configured_cuda_no_calls") and bool(
                    fce.get("fast_cuda_configured", False)
                ):
                    model_meta["actual_backend"] = "sbp_cuda_r10"
                model_meta["fallback_reason"] = None
            if "requested_cuda_grad_precision" in fce:
                model_meta["requested_cuda_grad_precision"] = fce["requested_cuda_grad_precision"]
            if "actual_cuda_grad_precision" in fce:
                model_meta["actual_cuda_grad_precision"] = fce["actual_cuda_grad_precision"]
    return out


def build_snapshot_compatibility(
    *,
    resolved_config: ResolvedConfig,
    prepared: PreparedProblem,
    eval_protocol: EvalProtocol,
    schedule: ScheduleProtocol,
    schedule_spec_digest: str,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    root_seed: int,
    eval_seed: int,
) -> dict[str, Any]:
    """Build strict compatibility metadata stored in every confirmed Snapshot."""
    model_cfg = resolved_config.effective.get("model", {})
    adapter_id = _collect_adapter_identity(adapter)
    pkg_ver = _get_package_version().strip()
    if not pkg_ver:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.identity",
                field="package_version",
                impact="Cannot establish package version identity.",
                message="Missing non-empty package_version.",
            )
        )
    if not _is_non_empty_str(adapter_id.get("model_digest")):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.identity",
                field="model.model_digest",
                impact="Adapter did not provide a verifiable non-empty model_digest.",
                message="Adapter model_digest is missing or empty; refusing unverified compatibility identity.",
            )
        )
    if not _is_non_empty_str(adapter_id.get("weights_digest")):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.identity",
                field="model.weights_digest",
                impact="Adapter did not provide a verifiable non-empty weights_digest.",
                message="Adapter weights_digest is missing or empty; refusing unverified compatibility identity.",
            )
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "package_version": pkg_ver,
        "code_digest": compute_package_source_digest(),
        "environment": collect_required_environment_identity(),
        "config_digest": resolved_config.config_digest,
        "problem_digest": prepared.problem_digest,
        "space_digest": prepared.design_space.space_digest,
        "alphabet_digest": prepared.design_space.alphabet_digest,
        "precision_policy_digest": resolved_config.precision_policy.policy_digest,
        "eval_protocol_digest": eval_protocol.eval_protocol_digest,
        "schedule_spec_digest": schedule_spec_digest,
        "total_steps": int(schedule.total_steps),
        "root_seed": int(root_seed),
        "eval_seed": int(eval_seed),
        "model": {
            "backend": str(model_cfg.get("backend", "af3")),
            "model_name": model_cfg.get("model_name"),
            "num_msa": (
                int(getattr(adapter, "num_msa"))
                if getattr(adapter, "msa_sampling", None) is not None
                and isinstance(getattr(adapter, "num_msa", None), int)
                and not isinstance(getattr(adapter, "num_msa", None), bool)
                else int(model_cfg.get("num_msa", 1024))
            ),
            # Adapters without msa_sampling default strictly to "af3" so they cannot
            # silently resume a "fixed" snapshot.
            "msa_sampling": (
                getattr(adapter, "msa_sampling")
                if getattr(adapter, "msa_sampling", None) is not None
                else "af3"
            ),
            "msa_selection_digests": extract_msa_selection_digests(prepared),
            **(
                {"implementation": str(model_cfg["implementation"])}
                if isinstance(model_cfg.get("implementation"), str)
                and model_cfg.get("implementation") != "native"
                else {}
            ),
            **adapter_id,
        },
        "extensions": {
            k: _extension_identity_to_dict(v)
            for k, v in sorted(extensions_identities.items())
        },
    }


def _restore_array_with_dtype(raw_arr: Any, expected_dtype_name: str) -> Any:
    """Restore a JAX array with exact dtype, supporting restored bfloat16 and raw uint16 bit encoding."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    raw_dtype_name = str(getattr(raw_arr, "dtype", ""))
    if expected_dtype_name == "bfloat16":
        if raw_dtype_name == "bfloat16":
            arr = jnp.asarray(raw_arr, dtype=jnp.bfloat16)
        elif raw_dtype_name == "uint16":
            u16 = jnp.asarray(raw_arr, dtype=jnp.uint16)
            arr = jax.lax.bitcast_convert_type(u16, jnp.bfloat16)
        else:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field="array.dtype",
                    impact="Snapshot bfloat16 array has incompatible storage dtype.",
                    message="Expected bfloat16 or raw uint16 bits for snapshot bfloat16 array.",
                )
            )
        if not bool(jnp.all(jnp.isfinite(arr))):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field="array.finite",
                    impact="Snapshot bfloat16 array contains non-finite values.",
                    message="Restored bfloat16 array contains NaN or Inf.",
                )
            )
        return arr
    dtype_map = {
        "float32": jnp.float32,
        "float64": jnp.float64,
        "int32": jnp.int32,
        "int64": jnp.int64,
        "uint16": jnp.uint16,
        "uint32": jnp.uint32,
        "bool": jnp.bool_,
    }
    if expected_dtype_name not in dtype_map:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field="array.dtype",
                impact="Unsupported restored array dtype in snapshot.",
                message=f"Unsupported snapshot array dtype {expected_dtype_name!r}.",
            )
        )
    arr = jnp.asarray(raw_arr, dtype=dtype_map[expected_dtype_name])
    if jnp.issubdtype(arr.dtype, jnp.floating) and not bool(jnp.all(jnp.isfinite(arr))):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field="array.finite",
                impact="Snapshot floating-point array contains non-finite values.",
                message="Restored floating-point array contains NaN or Inf.",
            )
        )
    return arr


def _extract_schedule_extra_arrays(sched_state: Any) -> dict[str, Any]:
    """Extract optional non-JSON schedule arrays/mappings (aa_bias / allowed_aa_mask) for lossless resume."""
    extras: dict[str, Any] = {}
    rep = sched_state.rep_params
    if rep.aa_bias is not None:
        if isinstance(rep.aa_bias, Mapping):
            extras["aa_bias"] = {
                str(k): v for k, v in sorted(rep.aa_bias.items(), key=lambda kv: str(kv[0]))
            }
        else:
            extras["aa_bias"] = rep.aa_bias
    if rep.allowed_aa_mask is not None:
        if isinstance(rep.allowed_aa_mask, Mapping):
            extras["allowed_aa_mask"] = {
                str(k): v for k, v in sorted(rep.allowed_aa_mask.items(), key=lambda kv: str(kv[0]))
            }
        else:
            extras["allowed_aa_mask"] = rep.allowed_aa_mask
    return extras


def _restore_schedule_extra_leaf(
    raw_arr: Any,
    *,
    field: str,
    expected_kind: Literal["bias", "mask"],
    fallback_dtype_name: str | None = None,
) -> Any:
    """Validate and restore one schedule extra array leaf as a read-only host NumPy array.

    Preserves exact saved dtype (float64/float32/bfloat16/bool/int) without truncating float64
    under JAX x64=False so ScheduleState.schedule_digest verification is lossless.
    """
    import numpy as np  # noqa: PLC0415

    if isinstance(raw_arr, Mapping) or not hasattr(raw_arr, "dtype") or not hasattr(raw_arr, "shape"):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field=field,
                impact="Snapshot schedule extra array leaf has invalid type.",
                message=f"Expected array leaf for {field}, got {type(raw_arr).__name__}.",
            )
        )
    raw_dtype_name = str(getattr(raw_arr, "dtype", ""))
    target_dtype_name = (
        fallback_dtype_name
        if (fallback_dtype_name == "bfloat16" and raw_dtype_name == "uint16")
        else raw_dtype_name
    )

    if expected_kind == "mask":
        if target_dtype_name != "bool":
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field=field,
                    impact="Snapshot allowed_aa_mask leaf must have bool dtype.",
                    message=f"Expected bool dtype for {field}.",
                )
            )
        arr = np.array(raw_arr, dtype=np.bool_, copy=True)
        arr.setflags(write=False)
        return arr

    # expected_kind == "bias"
    if target_dtype_name == "bfloat16":
        if raw_dtype_name == "uint16":
            try:
                import ml_dtypes  # noqa: PLC0415

                arr = np.asarray(raw_arr, dtype=np.uint16).view(ml_dtypes.bfloat16).copy()
            except Exception as exc:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.resume",
                        field=field,
                        impact="Cannot restore bfloat16 schedule array without ml_dtypes.",
                        message=f"Failed to restore bfloat16 array for {field}: {type(exc).__name__}.",
                    )
                ) from exc
        else:
            arr = np.array(raw_arr, copy=True)
        if not bool(np.all(np.isfinite(arr.astype(np.float32)))):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field=field,
                    impact="Snapshot bfloat16 schedule array contains non-finite values.",
                    message=f"Restored bfloat16 schedule array for {field} contains NaN or Inf.",
                )
            )
        arr.setflags(write=False)
        return arr

    allowed_bias_dtypes = {
        "float32": np.float32,
        "float64": np.float64,
        "int32": np.int32,
        "int64": np.int64,
    }
    if target_dtype_name not in allowed_bias_dtypes:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field=field,
                impact="Snapshot aa_bias array has unsupported dtype.",
                message=f"Unsupported aa_bias dtype for {field}.",
            )
        )
    arr = np.array(raw_arr, dtype=allowed_bias_dtypes[target_dtype_name], copy=True)
    if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field=field,
                impact="Snapshot aa_bias array contains non-finite values.",
                message=f"Restored aa_bias array for {field} contains NaN or Inf.",
            )
        )
    arr.setflags(write=False)
    return arr


def _grad_record_to_dict(grad_record: GradRecord) -> dict[str, Any]:
    return {
        "version": grad_record.version,
        "diff_status": grad_record.diff_status,
        "surrogate_sources": list(grad_record.surrogate_sources),
        "detached_branches": list(grad_record.detached_branches),
        "finite_ok": bool(grad_record.finite_ok),
        "vjp_mode": grad_record.vjp_mode,
        "grad_norms": {str(k): float(v) for k, v in sorted(grad_record.grad_norms.items())},
    }


def _filter_run_control_requests(
    raw_requests: Sequence[Mapping[str, Any]],
    *,
    run_id: str,
) -> list[dict[str, Any]]:
    """Return mutable copies of control requests belonging to ``run_id`` (reject cross-run contamination)."""
    out: list[dict[str, Any]] = []
    for item in raw_requests:
        if not isinstance(item, Mapping):
            continue
        item_rid = item.get("run_id")
        if item_rid is not None and str(item_rid) != run_id:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.control",
                    field="control.requests.run_id",
                    impact="Control request file contains a record belonging to a different run.",
                    message="Control request run_id disagrees with active job run_id.",
                )
            )
        out.append(dict(item))
    return out


# ---------------------------------------------------------------------------
# Commit, checkpoint and terminal publication
# ---------------------------------------------------------------------------

class RuntimeLoopHooks:
    """``LoopHooksProtocol`` implementation persisting commits, snapshots, and control state."""

    def __init__(
        self,
        *,
        store: JobStore,
        tracker: ResultTracker,
        optimizer: OptimizerProtocol,
        prepared: PreparedProblem,
        eval_protocol: EvalProtocol,
        config_digest: str,
        input_digest: str,
        provenance: dict[str, Any],
        compatibility: Mapping[str, Any],
        resumable: bool,
        non_resumable_reasons: Sequence[str],
        parent_ref: Mapping[str, Any] | None,
        commit_distogram_refs: dict[int, dict[str, dict[str, Any]]],
        t0_wall: float,
        initial_schedule_state: ScheduleState | None = None,
        planned_total_steps: int | None = None,
    ) -> None:
        self.store = store
        self.tracker = tracker
        self.optimizer = optimizer
        self.prepared = prepared
        self.eval_protocol = eval_protocol
        self.config_digest = config_digest
        self.input_digest = input_digest
        self.provenance = provenance
        self.compatibility = dict(compatibility)
        self.resumable = bool(resumable)
        self.non_resumable_reasons = tuple(non_resumable_reasons)
        self.parent_ref = None if parent_ref is None else dict(parent_ref)
        self.commit_distogram_refs = commit_distogram_refs
        self.t0_wall = float(t0_wall)
        self.planned_total_steps = planned_total_steps

        self.expected_state_ids = tuple(sorted(prepared.state_statics.keys()))
        self.stop_reason_from_control: str | None = None
        self._active_checkpoint_req_ids: list[str] = []
        self._checkpointed_commits_in_session: set[int] = set()
        self._num_opt_steps: int = len(tracker.opt_history)
        # Retain the schedule that produced the update. The next commit already carries S_{t+1}.
        # (S_0 captured on commit_seq=0 for new runs; S_k seeded from snapshot for resumed runs).
        self._last_schedule_state: ScheduleState | None = initial_schedule_state

    def publish_results(
        self,
        *,
        final_status: RunStatus,
        final_loop_state: LoopState,
        stop_reason: str | None,
        adapter: AF3AdapterProtocol,
        fast_cuda_start: Mapping[str, Any] | None,
    ) -> tuple[RunStatus, dict[str, Any]]:
        """Publish final and best from confirmed commits of a new or resumed run.

        A stop before the first commit is handled separately by execute_run.
        Settle pending requests under the same lock as the terminal revision.
        Only update their live mirror after the revision is durable.
        """
        store = self.store
        run_id = store.run_id
        tracker = self.tracker
        commit_distogram_refs = self.commit_distogram_refs
        parent_ref = self.parent_ref
        final_res, best_res, res_diag = tracker.build_results(
            final_status,
            run_id=run_id,
            has_pending_evals=False,
            expected_last_commit_seq=final_loop_state.commit_seq,
        )
        final_dict = (
            result_to_dict(final_res, distogram_file_refs=commit_distogram_refs[final_res.commit_seq])
            if final_res is not None
            else None
        )
        best_dict = (
            result_to_dict(best_res, distogram_file_refs=commit_distogram_refs[best_res.commit_seq])
            if best_res is not None
            else None
        )
        is_stopped = final_status == RunStatus.STOPPED
        exportable = bool(
            res_diag is None
            and final_dict is not None
            and best_dict is not None
            and final_dict.get("available") is True
            and best_dict.get("available") is True
        )
        if res_diag is not None:
            status_note = res_diag.message
        elif parent_ref is not None:
            status_note = (
                "Resumed run stopped early with complete confirmed final and best results."
                if is_stopped
                else "Resumed run completed full scheduled trajectory with verified final and best results."
            )
        else:
            status_note = (
                "Stopped early with complete confirmed final and best results."
                if is_stopped
                else "Completed full scheduled trajectory with verified final and best results."
            )
        elapsed = time.perf_counter() - self.t0_wall
        fast_cuda_exec = summarize_fast_cuda_execution(adapter, fast_cuda_start)
        final_prov = _finalize_provenance_metrics(
            self.provenance, elapsed_seconds=elapsed, fast_cuda_execution=fast_cuda_exec
        )

        store.append_event(
            f"terminal_{final_status.value.lower()}",
            {
                "commit_seq": final_loop_state.commit_seq,
                "stopped_early": is_stopped,
                "stop_reason": stop_reason,
                "exportable": exportable,
            },
        )
        with store.control_lock():
            reqs = _filter_run_control_requests(
                store.read_control_requests_unlocked(),
                run_id=run_id,
            )
            now = utc_now_iso()
            next_rev = store.revision + 1
            for r in reqs:
                if r.get("status") != RequestStatus.ACCEPTED.value:
                    continue
                r["resolved_at_utc"] = now
                r["updated_at_utc"] = now
                r["manifest_revision"] = next_rev
                if final_status == RunStatus.COMPLETED:
                    r["status"] = RequestStatus.REJECTED.value
                    r["reason"] = "run_completed_before_control"
                elif r.get("kind") == "stop":
                    r["status"] = RequestStatus.DONE.value
                    r["commit_seq"] = final_loop_state.commit_seq
                else:
                    r["status"] = RequestStatus.REJECTED.value
                    r["reason"] = "run_stopped_before_checkpoint"
            rev, msha = store.publish_revision(
                run_status=final_status,
                config_digest=self.config_digest,
                input_digest=self.input_digest,
                eval_protocol_digest=self.eval_protocol.eval_protocol_digest,
                provenance=final_prov,
                resumable=self.resumable,
                non_resumable_reasons=self.non_resumable_reasons,
                parent_ref=parent_ref,
                latest_commit_seq=final_loop_state.commit_seq,
                num_commits=len(tracker.history),
                num_opt_steps=self._num_opt_steps,
                final_result=final_dict,
                best_result=best_dict,
                results_status_note=status_note,
                stopped_early=is_stopped,
                stop_reason=stop_reason,
                exportable=exportable,
                elapsed_seconds=elapsed,
                diagnostic=res_diag,
                control_requests=reqs,
                planned_total_steps=self.planned_total_steps,
            )
            store.write_control_requests_unlocked(reqs)

        return final_status, _build_run_payload(
            store=store,
            revision=rev,
            manifest_sha256=msha,
            run_status=final_status,
            stopped_early=is_stopped,
            stop_reason=stop_reason,
            parent_ref=parent_ref,
            config_digest=self.config_digest,
            problem_digest=self.input_digest,
            eval_protocol_digest=self.eval_protocol.eval_protocol_digest,
            num_commits=len(tracker.history),
            num_opt_steps=self._num_opt_steps,
            final_result=final_dict,
            best_result=best_dict,
            results_status_note=status_note,
            exportable=exportable,
            elapsed_seconds=elapsed,
            fast_cuda_execution=fast_cuda_exec,
        )

    def _publish_running(
        self,
        *,
        latest_commit_seq: int | None,
        control_requests: Sequence[Mapping[str, Any]] | None = None,
        num_commits: int | None = None,
        num_opt_steps: int | None = None,
    ) -> None:
        self.store.publish_revision(
            run_status=RunStatus.RUNNING,
            config_digest=self.config_digest,
            input_digest=self.input_digest,
            eval_protocol_digest=self.eval_protocol.eval_protocol_digest,
            provenance=self.provenance,
            resumable=self.resumable,
            non_resumable_reasons=self.non_resumable_reasons,
            parent_ref=self.parent_ref,
            latest_commit_seq=latest_commit_seq,
            num_commits=len(self.tracker.history) if num_commits is None else num_commits,
            num_opt_steps=self._num_opt_steps if num_opt_steps is None else num_opt_steps,
            final_result=None,
            best_result=None,
            results_status_note="Run is still in progress; final results are not published until completion.",
            stopped_early=False,
            stop_reason=None,
            exportable=False,
            elapsed_seconds=time.perf_counter() - self.t0_wall,
            diagnostic=None,
            control_requests=control_requests,
            planned_total_steps=self.planned_total_steps,
        )

    def on_commit(
        self,
        loop_state: LoopState,
        candidate_eval: CandidateEval,
        *,
        opt_loss: float | None = None,
        opt_terms: Mapping[str, float] | None = None,
        grad_record: GradRecord | None = None,
    ) -> None:
        """Persist Distograms, commit JSON, and opt_step BEFORE updating tracker & current.json."""
        # 1. Persist every state's Distogram artifact for THIS commit (never skip by seq_digest)
        drefs: dict[str, dict[str, Any]] = {}
        for sid in self.expected_state_ids:
            disto = candidate_eval.distogram_refs.get(sid)
            if disto is None or not hasattr(disto, "logits"):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.EXECUTION,
                        phase="runtime.commit",
                        field="distogram_refs",
                        impact="Confirmed candidate is missing required per-state Distogram output.",
                        message=f"Commit {candidate_eval.commit_seq} lacks required per-state DistogramOutput.",
                    )
                )
            drefs[sid] = self.store.save_distogram_artifact(
                sid,
                disto,
                seq_digest=candidate_eval.candidate.seq_digest,
                eval_protocol_digest=self.eval_protocol.eval_protocol_digest,
            )

        # 2. Persist commit JSON & optional opt_step JSON BEFORE mutating in-memory tracker
        self.store.write_commit(candidate_eval, distogram_file_refs=drefs)
        opt_step_idx: int | None = None
        if opt_loss is not None:
            opt_step_idx = int(candidate_eval.source_step) - 1
            exec_sched = self._last_schedule_state
            if opt_step_idx < 0 or exec_sched is None or int(exec_sched.step_index) != opt_step_idx:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.commit",
                        field="schedule_state",
                        impact="Actual executed schedule state S_t is missing or misaligned with source_step.",
                        message=(
                            f"Expected cached schedule_state for step {opt_step_idx}, "
                            f"got {None if exec_sched is None else exec_sched.step_index!r}."
                        ),
                    )
                )
            opt_payload: dict[str, Any] = {
                "version": SCHEMA_VERSION,
                "source_step": opt_step_idx,
                "commit_seq": candidate_eval.commit_seq,
                "opt_loss": float(opt_loss),
                "opt_terms": {str(k): float(v) for k, v in sorted((opt_terms or {}).items())},
                "phase_id": exec_sched.phase_id,
                "seq_rep_mode": exec_sched.rep_params.mode,
                "atomic_feature_mode": exec_sched.atomic_feature_mode,
                "recycle_count": int(exec_sched.recycle_count),
                "grad_record": None if grad_record is None else _grad_record_to_dict(grad_record),
            }
            self.store.write_opt_step(opt_step_idx, opt_payload)

        # 3. Publish authoritative RUNNING revision before updating the in-memory tracker and counters.
        next_num_commits = len(self.tracker.history) + 1
        next_num_opt_steps = self._num_opt_steps + (1 if opt_loss is not None and opt_step_idx is not None else 0)
        with self.store.control_lock():
            self.store.append_event(
                "commit_confirmed",
                {
                    "commit_seq": candidate_eval.commit_seq,
                    "source_step": candidate_eval.source_step,
                    "eval_score": float(candidate_eval.eval_score),
                    "seq_digest": candidate_eval.candidate.seq_digest,
                },
            )
            reqs = _filter_run_control_requests(
                self.store.read_control_requests_unlocked(),
                run_id=self.store.run_id,
            )
            self._publish_running(
                latest_commit_seq=candidate_eval.commit_seq,
                control_requests=reqs,
                num_commits=next_num_commits,
                num_opt_steps=next_num_opt_steps,
            )
        # 4. Revision is confirmed on disk; advance in-memory tracker, counters, and cached S_{t+1}.
        self.commit_distogram_refs[candidate_eval.commit_seq] = drefs
        self.tracker.record_commit(candidate_eval)
        if opt_loss is not None and opt_step_idx is not None:
            self.tracker.record_opt_step(
                source_step=opt_step_idx,
                opt_loss=float(opt_loss),
                opt_terms=dict(opt_terms or {}),
                diff_status=(
                    grad_record.diff_status
                    if grad_record is not None
                    else "exact"
                ),
            )
            self._num_opt_steps += 1
        self._last_schedule_state = loop_state.schedule_state

    def poll_control(self, loop_state: LoopState) -> str:
        """Poll linearized control queue: completion > checkpoint > stop."""
        with self.store.control_lock():
            reqs = _filter_run_control_requests(
                self.store.read_control_requests_unlocked(),
                run_id=self.store.run_id,
            )
            pending_cp = [
                r for r in reqs
                if r.get("kind") == "checkpoint" and r.get("status") == RequestStatus.ACCEPTED.value
            ]
            pending_stop = [
                r for r in reqs
                if r.get("kind") == "stop" and r.get("status") == RequestStatus.ACCEPTED.value
            ]

            if not pending_cp and not pending_stop:
                return "continue"

            # Normal completion takes priority over late pending control requests.
            if loop_state.schedule_state.is_terminal:
                return "continue"

            # Checkpoint ALWAYS precedes stop when both are pending.
            if pending_cp:
                if not self.resumable:
                    reason = "; ".join(self.non_resumable_reasons) or "Run uses non-locatable in-process extensions."
                    now = utc_now_iso()
                    next_rev = self.store.revision + 1
                    for r in reqs:
                        if r.get("kind") == "checkpoint" and r.get("status") == RequestStatus.ACCEPTED.value:
                            r["status"] = RequestStatus.REJECTED.value
                            r["resolved_at_utc"] = now
                            r["updated_at_utc"] = now
                            r["reason"] = reason
                            r["manifest_revision"] = next_rev
                    self._publish_running(
                        latest_commit_seq=loop_state.commit_seq,
                        control_requests=reqs,
                    )
                    self.store.write_control_requests_unlocked(reqs)
                    if pending_stop:
                        self.stop_reason_from_control = "stop_requested"
                        return "stop"
                    return "continue"

                # If an identical snapshot was already confirmed at this exact commit_seq,
                # reuse it atomically without overwriting files or repeating on_checkpoint.
                existing_snap = next(
                    (s for s in self.store.snapshots if int(s["commit_seq"]) == int(loop_state.commit_seq)),
                    None,
                )
                if existing_snap is not None:
                    now = utc_now_iso()
                    next_rev = self.store.revision + 1
                    for r in reqs:
                        if r.get("kind") == "checkpoint" and r.get("status") == RequestStatus.ACCEPTED.value:
                            r["status"] = RequestStatus.DONE.value
                            r["resolved_at_utc"] = now
                            r["updated_at_utc"] = now
                            r["snapshot_id"] = existing_snap["snapshot_id"]
                            r["commit_seq"] = int(loop_state.commit_seq)
                            r["manifest_revision"] = next_rev
                    self._publish_running(
                        latest_commit_seq=loop_state.commit_seq,
                        control_requests=reqs,
                    )
                    self.store.write_control_requests_unlocked(reqs)
                    if pending_stop:
                        self.stop_reason_from_control = "stop_requested"
                        return "stop"
                    return "continue"

                self._active_checkpoint_req_ids = [str(r["request_id"]) for r in pending_cp]
                return "checkpoint"

            if pending_stop:
                self.stop_reason_from_control = "stop_requested"
                return "stop"

            return "continue"

    def on_checkpoint(self, loop_state: LoopState) -> None:
        """Persist complete verified Snapshot and publish RUNNING + DONE atomically."""
        from hallucination_lab.core.schedule import serialize_schedule_state  # noqa: PLC0415

        if not self.resumable:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="runtime.checkpoint",
                    field="extensions",
                    impact="Cannot confirm cross-process snapshot for non-locatable in-process extensions.",
                    message="Run uses in-process-only extensions and cannot confirm a resumable snapshot.",
                )
            )

        commit_seq = int(loop_state.commit_seq)
        existing_snap = next(
            (s for s in self.store.snapshots if int(s["commit_seq"]) == commit_seq),
            None,
        )
        if existing_snap is not None:
            snap_entry = existing_snap
        else:
            # Verify complete hard evaluation coverage up to commit_seq before confirming snapshot
            if not self.tracker.has_complete_coverage(commit_seq):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.checkpoint",
                        field="history",
                        impact="Cannot confirm snapshot with incomplete hard evaluation history.",
                        message=f"Incomplete hard evaluation history up to commit_seq={commit_seq}.",
                    )
                )
            if loop_state.final_eval is None or loop_state.best_eval is None:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.checkpoint",
                        field="loop_state",
                        impact="Cannot confirm snapshot without confirmed final_eval and best_eval.",
                        message="LoopState missing final_eval or best_eval at checkpoint.",
                    )
                )

            opt_state_host = _preserve_optimizer_host_tree(
                self.optimizer.serialize_state(loop_state.optimizer_state),
                require_root_mapping=True,
            )
            sched_state_host = _thaw_json(serialize_schedule_state(loop_state.schedule_state))
            sched_extras = _extract_schedule_extra_arrays(loop_state.schedule_state)
            rng_state_host = _thaw_json(loop_state.rng_state)

            parent_history_dicts = [
                candidate_eval_to_dict(
                    ev,
                    distogram_file_refs=self.commit_distogram_refs[ev.commit_seq],
                )
                for ev in self.tracker.history
            ]
            final_eval_dict = candidate_eval_to_dict(
                loop_state.final_eval,
                distogram_file_refs=self.commit_distogram_refs[loop_state.final_eval.commit_seq],
            )
            best_eval_dict = candidate_eval_to_dict(
                loop_state.best_eval,
                distogram_file_refs=self.commit_distogram_refs[loop_state.best_eval.commit_seq],
            )

            snap_entry = self.store.write_snapshot(
                commit_seq=commit_seq,
                step_index=int(loop_state.step_index),
                design_vars=loop_state.design_vars,
                optimizer_state_host=opt_state_host,
                schedule_state_host=sched_state_host,
                schedule_extra_arrays=sched_extras or None,
                rng_state=rng_state_host,
                hard_decision=loop_state.hard_decision,
                parent_history_dicts=parent_history_dicts,
                final_eval_dict=final_eval_dict,
                best_eval_dict=best_eval_dict,
                compatibility=self.compatibility,
                eval_protocol_digest=self.eval_protocol.eval_protocol_digest,
                alphabet_digest=self.prepared.design_space.alphabet_digest,
                precision_policy_digest=self.eval_protocol.precision_policy.policy_digest,
            )
            self.store.append_event(
                "snapshot_confirmed",
                {
                    "snapshot_id": snap_entry["snapshot_id"],
                    "commit_seq": commit_seq,
                    "step_index": int(loop_state.step_index),
                    "integrity_digest": snap_entry["integrity_digest"],
                },
            )

        self._checkpointed_commits_in_session.add(commit_seq)

        # Atomically publish RUNNING revision with snapshot + DONE BEFORE updating live control file!
        with self.store.control_lock():
            reqs = _filter_run_control_requests(
                self.store.read_control_requests_unlocked(),
                run_id=self.store.run_id,
            )
            now = utc_now_iso()
            next_rev = self.store.revision + 1
            target_ids = set(self._active_checkpoint_req_ids)
            for r in reqs:
                if (
                    r.get("kind") == "checkpoint"
                    and r.get("status") == RequestStatus.ACCEPTED.value
                    and (not target_ids or str(r.get("request_id")) in target_ids)
                ):
                    r["status"] = RequestStatus.DONE.value
                    r["resolved_at_utc"] = now
                    r["updated_at_utc"] = now
                    r["snapshot_id"] = snap_entry["snapshot_id"]
                    r["commit_seq"] = commit_seq
                    r["manifest_revision"] = next_rev
            self._active_checkpoint_req_ids = []
            self._publish_running(
                latest_commit_seq=commit_seq,
                control_requests=reqs,
            )
            self.store.write_control_requests_unlocked(reqs)


# ---------------------------------------------------------------------------
# Resume Pre-Verification (strictly read-only, runs BEFORE output_dir claim!)
# ---------------------------------------------------------------------------

def _is_valid_sha256_hex(val: Any) -> bool:
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(ch in "0123456789abcdef" for ch in val)
    )


def _load_verified_parent_opt_steps(
    parent_run_dir: Path,
    parent_manifest: Mapping[str, Any],
    *,
    step_index: int,
    file_hashes: Mapping[str, str] | None = None,
) -> tuple[tuple[int, dict[str, Any]], ...]:
    """Read and strictly verify parent opt_steps ``0..step_index-1`` via shared storage/contracts validator."""
    return load_and_verify_opt_steps_prefix(
        parent_run_dir,
        parent_manifest,
        step_index=step_index,
        file_hashes=file_hashes,
        phase="runtime.resume",
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class VerifiedResumeContext:
    """Validated read-only resume state ready for ``execute_resume``."""

    snapshot_bundle: LoadedSnapshotBundle
    initial_loop_state: LoopState
    parent_history: tuple[CandidateEval, ...]
    schedule_spec_digest: str
    parent_ref: Mapping[str, Any]
    compatibility: Mapping[str, Any]
    parent_commit_distograms: Mapping[int, Mapping[str, Mapping[str, Any]]]
    parent_opt_steps: tuple[tuple[int, Mapping[str, Any]], ...] = ()
    parent_input_blobs: Mapping[str, bytes] = dataclasses.field(default_factory=lambda: MappingProxyType({}))


def _verify_compatibility_dict(
    saved: Mapping[str, Any],
    active: Mapping[str, Any],
    *,
    field_prefix: str = "snapshot.compatibility",
) -> None:
    """Verify every required business/model/extension compatibility field matches strictly."""
    validate_compatibility_scalars_strict(
        saved,
        field_prefix=field_prefix,
        phase="runtime.resume.compatibility",
    )
    validate_compatibility_scalars_strict(
        active,
        field_prefix="active.compatibility",
        phase="runtime.resume.compatibility",
    )
    scalar_keys = (
        "schema_version",
        "package_version",
        "code_digest",
        "config_digest",
        "problem_digest",
        "space_digest",
        "alphabet_digest",
        "precision_policy_digest",
        "eval_protocol_digest",
        "schedule_spec_digest",
        "total_steps",
        "root_seed",
        "eval_seed",
    )
    non_empty_str_keys = frozenset({
        "package_version",
        "code_digest",
        "config_digest",
        "problem_digest",
        "space_digest",
        "alphabet_digest",
        "precision_policy_digest",
        "eval_protocol_digest",
        "schedule_spec_digest",
    })
    int_scalar_keys = frozenset({"schema_version", "total_steps", "root_seed", "eval_seed"})
    for k in scalar_keys:
        sv = saved.get(k)
        av = active.get(k)
        if k in int_scalar_keys:
            if type(sv) is not int or type(av) is not int:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.resume.compatibility",
                        field=f"{field_prefix}.{k}",
                        impact="Declared integer compatibility field has invalid non-integer type.",
                        message=f"Compatibility field {k!r} must be an integer (not bool or float).",
                    )
                )
        if k in non_empty_str_keys and (not _is_non_empty_str(sv) or not _is_non_empty_str(av)):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.{k}",
                    impact="Required compatibility identity field is missing or empty.",
                    message=f"Missing or empty required compatibility field {k!r}; refusing unverified resume.",
                )
            )
        if not canonical_typed_json_equal(sv, av):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.{k}",
                    impact="Snapshot compatibility identity disagrees with active resume configuration.",
                    message=f"Snapshot {k} mismatch; cannot resume incompatible run.",
                )
            )

    saved_env = saved.get("environment")
    active_env = active.get("environment")
    if not isinstance(saved_env, Mapping) or not isinstance(active_env, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume.compatibility",
                field=f"{field_prefix}.environment",
                impact="Snapshot is missing required runtime environment identity.",
                message="Snapshot missing required environment identity block.",
            )
        )
    for ek in ("python_major_minor", "jax_version", "numpy_version", "jax_enable_x64", "device_platform"):
        sv = saved_env.get(ek)
        av = active_env.get(ek)
        if ek == "jax_enable_x64":
            if not isinstance(sv, bool) or not isinstance(av, bool):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.resume.compatibility",
                        field=f"{field_prefix}.environment.{ek}",
                        impact="Malformed boolean environment identity field.",
                        message="Snapshot environment.jax_enable_x64 must be bool.",
                    )
                )
        elif not _is_non_empty_str(sv) or not _is_non_empty_str(av):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.environment.{ek}",
                    impact="Required environment identity field is missing or empty.",
                    message=f"Missing or empty environment.{ek}; refusing unverified resume.",
                )
            )
        if not canonical_typed_json_equal(sv, av):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.environment.{ek}",
                    impact="Active runtime environment disagrees with snapshot environment.",
                    message=f"Runtime environment.{ek} mismatch; cannot resume across incompatible runtime.",
                )
            )

    saved_model = saved.get("model") if isinstance(saved.get("model"), Mapping) else {}
    active_model = active.get("model") if isinstance(active.get("model"), Mapping) else {}
    for mk in ("backend", "model_digest", "weights_digest"):
        if not _is_non_empty_str(saved_model.get(mk)) or not _is_non_empty_str(active_model.get(mk)):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.model.{mk}",
                    impact="Model or weights identity is missing or empty; cannot verify resume identity.",
                    message=f"Missing or empty model.{mk}; refusing unverified resume.",
                )
            )
    for mk in ("backend", "model_name", "model_digest", "weights_digest"):
        sm_v = saved_model.get(mk)
        am_v = active_model.get(mk)
        if mk == "model_name" and ((sm_v is not None and not isinstance(sm_v, str)) or (am_v is not None and not isinstance(am_v, str))):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.model.model_name",
                    impact="Snapshot model_name must be a string or null.",
                    message="Malformed model.model_name in snapshot compatibility.",
                )
            )
        if not canonical_typed_json_equal(sm_v, am_v):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.model.{mk}",
                    impact="Snapshot model or weights identity disagrees with active adapter.",
                    message=f"Snapshot model.{mk} mismatch; cannot resume under different model/weights.",
                )
            )
    # Enforce MSA sampling strategy & fixed-selection compatibility strictly on resume.
    # Legacy snapshots without model.msa_sampling were created under default "af3" mode,
    # so attempting to resume them under "fixed" is rejected.
    saved_msa_sampling = saved_model.get("msa_sampling", "af3")
    active_msa_sampling = active_model.get("msa_sampling", "af3")
    if saved_msa_sampling != active_msa_sampling:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume.compatibility",
                field=f"{field_prefix}.model.msa_sampling",
                impact="Snapshot MSA sampling strategy disagrees with active resume configuration/adapter.",
                message=(
                    f"Snapshot model.msa_sampling ({saved_msa_sampling!r}) disagrees with "
                    f"active ({active_msa_sampling!r}); refusing silent strategy switch on resume."
                ),
            )
        )
    if ("num_msa" in saved_model and "num_msa" in active_model) or active_msa_sampling == "fixed":
        sm_nmsa, am_nmsa = saved_model.get("num_msa"), active_model.get("num_msa")
        if sm_nmsa is None or am_nmsa is None or sm_nmsa != am_nmsa:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.model.num_msa",
                    impact="Snapshot model.num_msa disagrees with active resume configuration/adapter.",
                    message=(
                        f"Snapshot model.num_msa ({sm_nmsa!r}) disagrees with active ({am_nmsa!r}); "
                        "cannot resume under different MSA budget."
                    ),
                )
            )
    if ("msa_selection_digests" in saved_model and "msa_selection_digests" in active_model) or active_msa_sampling == "fixed":
        sm_seld, am_seld = saved_model.get("msa_selection_digests"), active_model.get("msa_selection_digests")
        fixed_incomplete = active_msa_sampling == "fixed" and (
            not sm_seld or not am_seld or any(v is None for v in sm_seld.values()) or any(v is None for v in am_seld.values())
        )
        if sm_seld is None or am_seld is None or fixed_incomplete or not canonical_typed_json_equal(sm_seld, am_seld):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.model.msa_selection_digests",
                    impact="Snapshot fixed-MSA row selection is incomplete or disagrees with reconstructed problem.",
                    message="Snapshot model.msa_selection_digests missing or mismatched; cannot resume.",
                )
            )
    # Enforce precision_tier & execution_mode compatibility explicitly on resume even when
    # custom/test adapters omit optional effective_kernel_policy metadata.
    saved_tier = saved_model.get("precision_tier", "native")
    active_tier = active_model.get("precision_tier", "native")
    if (
        not isinstance(saved_tier, str)
        or not isinstance(active_tier, str)
        or saved_tier != active_tier
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume.compatibility",
                field=f"{field_prefix}.model.precision_tier",
                impact="Snapshot precision_tier disagrees with active resume configuration/adapter.",
                message=(
                    f"Snapshot model.precision_tier ({saved_tier!r}) disagrees with "
                    f"active ({active_tier!r}); refusing silent precision tier switch on resume."
                ),
            )
        )
    saved_impl = saved_model.get(
        "implementation",
        legacy_default_implementation_for_tier(saved_tier) if saved_tier in ("native", "balanced", "fast") else "native",
    )
    active_impl = active_model.get(
        "implementation",
        legacy_default_implementation_for_tier(active_tier) if active_tier in ("native", "balanced", "fast") else "native",
    )
    if (
        not isinstance(saved_impl, str)
        or not isinstance(active_impl, str)
        or saved_impl != active_impl
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume.compatibility",
                field=f"{field_prefix}.model.implementation",
                impact="Snapshot implementation disagrees with active resume configuration/adapter.",
                message=(
                    f"Snapshot model.implementation ({saved_impl!r}) disagrees with "
                    f"active ({active_impl!r}); refusing silent implementation switch on resume."
                ),
            )
        )
    saved_exec_mode = saved_model.get("execution_mode", "auto")
    active_exec_mode = active_model.get("execution_mode", "auto")
    if (
        not isinstance(saved_exec_mode, str)
        or not isinstance(active_exec_mode, str)
        or saved_exec_mode != active_exec_mode
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume.compatibility",
                field=f"{field_prefix}.model.execution_mode",
                impact="Snapshot execution_mode disagrees with active resume configuration/adapter.",
                message=(
                    f"Snapshot model.execution_mode ({saved_exec_mode!r}) disagrees with "
                    f"active ({active_exec_mode!r}); refusing silent execution mode switch on resume."
                ),
            )
        )
    # Enforce compute_backend compatibility explicitly on resume even when custom/test
    # adapters omit optional effective_kernel_policy metadata (default "native").
    saved_compute_backend = saved_model.get("compute_backend", "native")
    active_compute_backend = active_model.get("compute_backend", "native")
    if (
        not isinstance(saved_compute_backend, str)
        or not isinstance(active_compute_backend, str)
        or saved_compute_backend != active_compute_backend
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume.compatibility",
                field=f"{field_prefix}.model.compute_backend",
                impact="Snapshot compute_backend disagrees with active resume configuration/adapter.",
                message=(
                    f"Snapshot model.compute_backend ({saved_compute_backend!r}) disagrees with "
                    f"active ({active_compute_backend!r}); refusing silent backend switch on resume."
                ),
            )
        )
    saved_ekp = saved_model.get("effective_kernel_policy")
    active_ekp = active_model.get("effective_kernel_policy")
    if saved_ekp is not None:
        if active_ekp is None:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.model.effective_kernel_policy",
                    impact="Snapshot declares effective_kernel_policy, but active adapter omitted it.",
                    message="Missing active model.effective_kernel_policy; refusing unverified resume against snapshot.",
                )
            )
        if not canonical_typed_json_equal(saved_ekp, active_ekp):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.model.effective_kernel_policy",
                    impact="Snapshot effective kernel policy disagrees with active adapter.",
                    message="Snapshot model.effective_kernel_policy mismatch; cannot resume under different kernel policy.",
                )
            )
    def _parse_compat_cuda_grad_precision(
        model_meta: Mapping[str, Any],
        *,
        is_cuda_impl: bool,
    ) -> str | None:
        if "cuda_grad_precision" not in model_meta or model_meta["cuda_grad_precision"] is None:
            if not is_cuda_impl:
                return None
            # Older snapshots omitted or nulled model.cuda_grad_precision to mean BF16.
            # Never misinterpret omitted/null legacy CUDA snapshots under the new TF32 default.
            ekp = model_meta.get("effective_kernel_policy")
            if isinstance(ekp, Mapping):
                ekp_cb = ekp.get("compute_backend")
                if isinstance(ekp_cb, Mapping) and ekp_cb.get("cuda_grad_precision") is not None:
                    ekp_cgp = str(ekp_cb["cuda_grad_precision"]).strip().lower()
                    if ekp_cgp in VALID_CUDA_GRAD_PRECISIONS and ekp_cgp != LEGACY_DEFAULT_CUDA_GRAD_PRECISION:
                        raise HallucinationLabError(
                            Diagnostic(
                                code=ErrorCode.INTEGRITY,
                                phase="runtime.resume.compatibility",
                                field=f"{field_prefix}.model.cuda_grad_precision",
                                impact="Compatibility metadata omitted model.cuda_grad_precision while effective_kernel_policy declared non-legacy precision.",
                                message="Inconsistent omitted model.cuda_grad_precision vs effective_kernel_policy; refusing ambiguous resume.",
                            )
                        )
            return LEGACY_DEFAULT_CUDA_GRAD_PRECISION
        raw_val = model_meta["cuda_grad_precision"]
        if type(raw_val) is not str or raw_val not in VALID_CUDA_GRAD_PRECISIONS:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.model.cuda_grad_precision",
                    impact="Compatibility metadata contains an invalid model.cuda_grad_precision value.",
                    message="Malformed model.cuda_grad_precision; expected one of ['bf16', 'fp32', 'tf32'] or null.",
                )
            )
        if not is_cuda_impl:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.model.cuda_grad_precision",
                    impact="Non-CUDA compatibility metadata cannot specify model.cuda_grad_precision.",
                    message="Snapshot model.cuda_grad_precision is only valid for CUDA implementations.",
                )
            )
        return raw_val

    is_cuda_impl = saved_impl in CUDA_IMPLEMENTATIONS
    saved_cgp = _parse_compat_cuda_grad_precision(saved_model, is_cuda_impl=is_cuda_impl)
    active_cgp = _parse_compat_cuda_grad_precision(active_model, is_cuda_impl=is_cuda_impl)
    if saved_cgp != active_cgp:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume.compatibility",
                field=f"{field_prefix}.model.cuda_grad_precision",
                impact="Snapshot cuda_grad_precision disagrees with active resume configuration/adapter.",
                message="Snapshot model.cuda_grad_precision disagrees with active configuration; refusing silent CUDA precision switch on resume.",
            )
        )

    saved_exts = saved.get("extensions") if isinstance(saved.get("extensions"), Mapping) else {}
    active_exts = active.get("extensions") if isinstance(active.get("extensions"), Mapping) else {}
    if any(not isinstance(k, str) for k in saved_exts.keys()) or set(saved_exts.keys()) != set(active_exts.keys()):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume.compatibility",
                field=f"{field_prefix}.extensions",
                impact="Snapshot extension set disagrees with active resume extensions.",
                message="Extension roles mismatch between snapshot and active resume request.",
            )
        )
    for role in sorted(saved_exts.keys()):
        se = saved_exts[role]
        ae = active_exts[role]
        if not isinstance(se, Mapping) or not isinstance(ae, Mapping):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.extensions.{role}",
                    impact="Malformed extension identity in snapshot.",
                    message=f"Malformed extension identity for {role!r}.",
                )
            )
        se_loc = se.get("locator")
        se_is_main = isinstance(se_loc, str) and (
            se_loc.split(":", 1)[0] == "__main__" or se_loc.split(":", 1)[0].startswith("__main__.")
        )
        if se.get("cross_process_locatable") is not True or se_is_main:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.extensions.{role}",
                    impact="Snapshot references an in-process-only extension that cannot be resumed cross-process.",
                    message=f"Extension {role!r} in snapshot is not cross-process locatable.",
                )
            )
        if ae.get("cross_process_locatable") is not True:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="runtime.resume.compatibility",
                    field=f"{field_prefix}.extensions.{role}",
                    impact="Resume requires cross-process locatable extension implementations.",
                    message=f"Active extension {role!r} is not cross-process locatable.",
                )
            )
        for ek in (
            "role",
            "id",
            "extension_version",
            "params",
            "locator",
            "direction",
            "comparability_scope",
            "term_descriptions",
            "state_version",
            "restore_compatibility",
            "identity_digest",
        ):
            sv = se.get(ek)
            av = ae.get(ek)
            if ek in ("params", "term_descriptions"):
                same = canonical_typed_json_equal(sv, av)
            elif ek == "state_version":
                same = (type(sv) is type(av)) and (sv == av)
            else:
                same = (type(sv) is type(av)) and (sv == av)
            if not same:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.resume.compatibility",
                        field=f"{field_prefix}.extensions.{role}.{ek}",
                        impact="Active extension identity disagrees with snapshot extension identity.",
                        message=f"Extension {role!r} field {ek!r} mismatch on resume.",
                    )
                )


def prepare_and_verify_resume_state(
    *,
    snapshot_bundle: LoadedSnapshotBundle,
    resolved_config: ResolvedConfig,
    prepared: PreparedProblem,
    schedule: ScheduleProtocol,
    eval_protocol: EvalProtocol,
    optimizer: OptimizerProtocol,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    root_seed: int,
    eval_seed: int,
) -> VerifiedResumeContext:
    """Reconstruct and strictly verify ``V_k, O_k, S_k, K_k, H_k`` read-only before claiming output_dir.

    Guarantees error ordering: ``CONTRACT -> INTEGRITY -> DESTINATION``.
    """
    from hallucination_lab.core.engine import _validate_resumed_state  # noqa: PLC0415
    from hallucination_lab.core.schedule import (  # noqa: PLC0415
        deserialize_schedule_state,
        get_schedule_spec_digest,
    )

    schedule_spec_digest = get_schedule_spec_digest(schedule, phase="runtime.resume") or ""
    active_compat = build_snapshot_compatibility(
        resolved_config=resolved_config,
        prepared=prepared,
        eval_protocol=eval_protocol,
        schedule=schedule,
        schedule_spec_digest=schedule_spec_digest,
        adapter=adapter,
        extensions_identities=extensions_identities,
        root_seed=root_seed,
        eval_seed=eval_seed,
    )
    saved_compat = snapshot_bundle.snapshot_doc.get("compatibility")
    if not isinstance(saved_compat, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume.compatibility",
                field="snapshot.compatibility",
                impact="Snapshot is missing required compatibility metadata.",
                message="Snapshot manifest missing compatibility block.",
            )
        )
    _verify_compatibility_dict(saved_compat, active_compat)

    # 1. Restore exact DesignVars (including bfloat16 bit-exact restoration)
    expected_vars = sorted(prepared.design_space.vars.keys())
    if sorted(snapshot_bundle.design_vars_arrays.keys()) != expected_vars:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field="snapshot.design_vars",
                impact="Snapshot DesignVars keys disagree with DesignSpace.",
                message="Snapshot design_vars variable set mismatch.",
            )
        )
    restored_vars: dict[str, Any] = {}
    for vid in expected_vars:
        meta = snapshot_bundle.design_vars_meta.get(vid, {})
        expected_dtype = str(meta.get("dtype", resolved_config.precision_policy.param_dtype))
        restored_vars[vid] = _restore_array_with_dtype(
            snapshot_bundle.design_vars_arrays[vid],
            expected_dtype,
        )

    # 2. Restore OptimizerState via OptimizerProtocol.deserialize_state
    restored_opt_state = optimizer.deserialize_state(
        snapshot_bundle.optimizer_state_host,
        prepared.design_space,
        resolved_config.precision_policy,
    )

    # 3. Restore ScheduleState (including optional global/per-var aa_bias & per-var allowed_aa_mask)
    sched_extras_meta = snapshot_bundle.snapshot_doc.get("schedule_arrays_meta") or {}
    aa_bias_val: Any = None
    allowed_aa_mask_val: Any = None
    if "aa_bias" in snapshot_bundle.schedule_extra_arrays:
        raw_bias = snapshot_bundle.schedule_extra_arrays["aa_bias"]
        if isinstance(raw_bias, Mapping):
            aa_bias_val = {
                str(vid): _restore_schedule_extra_leaf(
                    arr,
                    field="schedule_extra_arrays.aa_bias",
                    expected_kind="bias",
                )
                for vid, arr in sorted(raw_bias.items(), key=lambda kv: str(kv[0]))
            }
        else:
            legacy_bias_dtype = (
                str(sched_extras_meta.get("aa_bias", {}).get("dtype", ""))
                if isinstance(sched_extras_meta, Mapping) and isinstance(sched_extras_meta.get("aa_bias"), Mapping)
                else None
            )
            aa_bias_val = _restore_schedule_extra_leaf(
                raw_bias,
                field="schedule_extra_arrays.aa_bias",
                expected_kind="bias",
                fallback_dtype_name=legacy_bias_dtype or None,
            )
    if "allowed_aa_mask" in snapshot_bundle.schedule_extra_arrays:
        raw_mask = snapshot_bundle.schedule_extra_arrays["allowed_aa_mask"]
        if not isinstance(raw_mask, Mapping):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field="schedule_extra_arrays.allowed_aa_mask",
                    impact="Snapshot allowed_aa_mask must be a Mapping[VarId, BoolArray].",
                    message=f"Expected Mapping for allowed_aa_mask, got {type(raw_mask).__name__}.",
                )
            )
        allowed_aa_mask_val = {
            str(vid): _restore_schedule_extra_leaf(
                arr,
                field="schedule_extra_arrays.allowed_aa_mask",
                expected_kind="mask",
            )
            for vid, arr in sorted(raw_mask.items(), key=lambda kv: str(kv[0]))
        }
    raw_k = snapshot_bundle.snapshot_doc.get("step_index")
    raw_c = snapshot_bundle.snapshot_doc.get("commit_seq")
    if type(raw_k) is not int or raw_k < 0:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field="step_index",
                impact="Snapshot step_index must be a non-negative integer.",
                message="Snapshot step_index has invalid non-integer type or negative value.",
            )
        )
    if type(raw_c) is not int or raw_c < 0:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field="commit_seq",
                impact="Snapshot commit_seq must be a non-negative integer.",
                message="Snapshot commit_seq has invalid non-integer type or negative value.",
            )
        )
    k = raw_k
    c = raw_c

    has_sched_extras = bool(
        aa_bias_val is not None
        or allowed_aa_mask_val is not None
        or snapshot_bundle.snapshot_doc.get("schedule_arrays_relpath")
        or snapshot_bundle.snapshot_doc.get("schedule_arrays_layout")
    )
    validated_sched_host = validate_persisted_schedule_state_strict(
        snapshot_bundle.schedule_state_host,
        expected_step_index=k,
        expected_total_steps=int(schedule.total_steps),
        expected_schedule_digest=snapshot_bundle.hard_decision.schedule_digest,
        has_schedule_extra_arrays=has_sched_extras,
        field="schedule_state",
        phase="runtime.resume",
    )
    validated_rng_state = validate_persisted_rng_state_strict(
        snapshot_bundle.rng_state,
        expected_root_seed=root_seed,
        expected_step_index=k,
        expected_rep_key_digest=snapshot_bundle.hard_decision.rng_key_digest,
        field="rng_state",
        phase="runtime.resume",
    )
    restored_sched_state = deserialize_schedule_state(
        validated_sched_host,
        aa_bias=aa_bias_val,
        allowed_aa_mask=allowed_aa_mask_val,
    )
    from hallucination_lab.core.engine import _adapter_execution_identity_digest  # noqa: PLC0415

    initial_loop_state = LoopState(
        step_index=k,
        commit_seq=c,
        design_vars=MappingProxyType(restored_vars),
        optimizer_state=restored_opt_state,
        schedule_state=restored_sched_state,
        rng_state=MappingProxyType(validated_rng_state),
        hard_decision=snapshot_bundle.hard_decision,
        best_eval=snapshot_bundle.snapshot_best_eval,
        final_eval=snapshot_bundle.snapshot_final_eval,
        schedule_spec_digest=schedule_spec_digest,
        problem_digest=prepared.problem_digest,
        msa_sampling=str(resolved_config.effective.get("model", {}).get("msa_sampling", "af3")),  # type: ignore[arg-type]
        adapter_identity_digest=_adapter_execution_identity_digest(adapter),
    )

    # Verify the loop state before creating any child files.
    state_ids = tuple(sorted(prepared.state_statics.keys()))
    _validate_resumed_state(
        initial_loop_state=initial_loop_state,
        parent_history=snapshot_bundle.parent_history,
        prepared=prepared,
        schedule=schedule,
        eval_protocol=eval_protocol,
        precision_policy=resolved_config.precision_policy,
        optimizer=optimizer,
        root_seed=root_seed,
        state_ids=state_ids,
    )

    # 5. Verify every parent commit has complete per-state Distogram references
    parent_commit_distograms: dict[int, dict[str, dict[str, Any]]] = {}
    for ev in snapshot_bundle.parent_history:
        drefs_c: dict[str, dict[str, Any]] = {}
        for sid in state_ids:
            ref_info = ev.distogram_refs.get(sid)
            if not isinstance(ref_info, Mapping) or "relpath" not in ref_info or "sha256" not in ref_info:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="runtime.resume",
                        field=f"parent_history[{ev.commit_seq}].distogram_refs",
                        impact="Parent history commit lacks verified per-state Distogram reference.",
                        message=f"Parent commit {ev.commit_seq} missing required per-state Distogram reference.",
                    )
                )
            drefs_c[sid] = _thaw_json(ref_info)
        parent_commit_distograms[ev.commit_seq] = drefs_c

    # 6. Verify parent opt_steps [0..k-1] via shared strict prefix validator BEFORE output_dir claim!
    snap_file_hashes_raw = snapshot_bundle.snapshot_doc.get("file_hashes")
    verified_parent_opt_steps = _load_verified_parent_opt_steps(
        snapshot_bundle.parent_run_dir,
        snapshot_bundle.parent_state.manifest,
        step_index=k,
        file_hashes=snap_file_hashes_raw if isinstance(snap_file_hashes_raw, Mapping) else None,
    )

    # Recheck hashes of parent inputs before creating the child directory.
    raw_file_hashes = snapshot_bundle.snapshot_doc.get("file_hashes")
    if not isinstance(raw_file_hashes, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="runtime.resume",
                field="snapshot.file_hashes",
                impact="Snapshot is missing file_hashes for original problem blob verification.",
                message="Snapshot manifest missing file_hashes mapping.",
            )
        )
    required_blob_rels: list[str] = []
    init_vars_blob_rel = snapshot_bundle.problem_spec_doc.get("init_vars_blob_rel")
    if init_vars_blob_rel is not None:
        if not isinstance(init_vars_blob_rel, str):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field="problem_spec.init_vars_blob_rel",
                    impact="Parent problem_spec init_vars_blob_rel must be a canonical path string or null.",
                    message="Parent problem_spec.json has non-string init_vars_blob_rel.",
                )
            )
        parse_problem_blob_relpath(
            init_vars_blob_rel,
            field="problem_spec.init_vars_blob_rel",
            phase="runtime.resume",
        )
        required_blob_rels.append(init_vars_blob_rel)

    parent_artifacts = snapshot_bundle.parent_state.manifest.get("artifacts")
    parent_static = (
        parent_artifacts.get("static_files")
        if isinstance(parent_artifacts, Mapping) and isinstance(parent_artifacts.get("static_files"), Mapping)
        else {}
    )
    for req_rel in required_blob_rels:
        if req_rel in parent_static and str(parent_static[req_rel]) != str(raw_file_hashes.get(req_rel, "")):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.resume",
                    field="inputs",
                    impact="Parent manifest static_files disagrees with snapshot hash for original input blob.",
                    message="Hash mismatch between parent manifest and snapshot for original problem input blob.",
                )
            )
    verified_parent_blobs = load_verified_problem_blobs(
        snapshot_bundle.parent_run_dir,
        raw_file_hashes,
        required_relpaths=required_blob_rels,
        phase="runtime.resume",
    )

    parent_ref = {
        "parent_run_id": snapshot_bundle.parent_state.run_id,
        "parent_run_dir": str(snapshot_bundle.parent_run_dir),
        "parent_snapshot_id": snapshot_bundle.snapshot_id,
        "parent_snapshot_relpath": snapshot_bundle.snapshot_manifest_relpath,
        "parent_snapshot_sha256": snapshot_bundle.snapshot_manifest_sha256,
        "parent_integrity_digest": str(snapshot_bundle.snapshot_doc["integrity_digest"]),
        "parent_commit_seq": c,
        "parent_step_index": k,
        "parent_manifest_revision": snapshot_bundle.parent_state.revision,
        "parent_manifest_sha256": snapshot_bundle.parent_state.manifest_sha256,
    }

    return VerifiedResumeContext(
        snapshot_bundle=snapshot_bundle,
        initial_loop_state=initial_loop_state,
        parent_history=snapshot_bundle.parent_history,
        schedule_spec_digest=schedule_spec_digest,
        parent_ref=MappingProxyType(parent_ref),
        compatibility=MappingProxyType(active_compat),
        parent_commit_distograms=MappingProxyType(parent_commit_distograms),
        parent_opt_steps=tuple((s_i, MappingProxyType(obj)) for s_i, obj in verified_parent_opt_steps),
        parent_input_blobs=MappingProxyType(dict(verified_parent_blobs)),
    )


# ---------------------------------------------------------------------------
# Shared Signal-Safe Execution Driver (used by execute_run & execute_resume)
# ---------------------------------------------------------------------------

def _install_signal_handlers() -> dict[int, Any]:
    """Install SIGINT/SIGTERM handlers if running on the main thread."""
    prev: dict[int, Any] = {}
    if threading.current_thread() is not threading.main_thread():
        return prev

    def _handler(signum: int, _frame: Any) -> None:
        raise _SignalInterrupted(signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            prev[sig] = signal.getsignal(sig)
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            pass
    return prev


def _restore_signal_handlers(prev: Mapping[int, Any]) -> None:
    if not prev:
        return
    for sig, handler in prev.items():
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass


def _build_run_payload(
    *,
    store: JobStore,
    revision: int,
    manifest_sha256: str,
    run_status: RunStatus,
    stopped_early: bool,
    stop_reason: str | None,
    parent_ref: Mapping[str, Any] | None,
    config_digest: str,
    problem_digest: str,
    eval_protocol_digest: str,
    num_commits: int,
    num_opt_steps: int,
    final_result: dict[str, Any] | None,
    best_result: dict[str, Any] | None,
    results_status_note: str | None,
    exportable: bool,
    elapsed_seconds: float,
    fast_cuda_execution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    out = {
        "run_id": store.run_id,
        "run_dir": str(store.run_dir),
        "revision": revision,
        "manifest_sha256": manifest_sha256,
        "run_status": run_status.value,
        "stopped_early": bool(stopped_early),
        "stop_reason": stop_reason,
        "parent_ref": None if parent_ref is None else _thaw_json(parent_ref),
        "config_digest": config_digest,
        "problem_digest": problem_digest,
        "eval_protocol_digest": eval_protocol_digest,
        "num_commits": int(num_commits),
        "num_opt_steps": int(num_opt_steps),
        "final": final_result,
        "best": best_result,
        "results_status_note": results_status_note,
        "exportable": bool(exportable),
        "snapshots": [dict(s) for s in store.snapshots],
        "elapsed_seconds": float(elapsed_seconds),
    }
    if fast_cuda_execution is not None:
        out["fast_cuda_execution"] = _thaw_json(fast_cuda_execution)
    return out


def _read_committed_control_requests_fallback(store: JobStore) -> list[dict[str, Any]]:
    """Read committed control requests from the authoritative latest committed immutable manifest."""
    committed = store.committed_state
    rev = committed.revision if committed is not None else store.revision
    if rev <= 0:
        return []
    from hallucination_lab.storage import read_json_strict  # noqa: PLC0415

    man_rel = committed.manifest_relpath if committed is not None else f"revisions/manifest_r{rev:06d}.json"
    man_path = store.run_dir / man_rel
    try:
        man_obj, _ = read_json_strict(man_path, field=man_path.name, phase="runtime.abnormal_terminal")
    except (OSError, HallucinationLabError):
        return []
    raw_ctrl = man_obj.get("control_requests") if isinstance(man_obj, Mapping) else None
    if not isinstance(raw_ctrl, list):
        return []
    return _filter_run_control_requests(raw_ctrl, run_id=store.run_id)


def _settle_abnormal_control_requests(
    *,
    store: JobStore,
    run_status: RunStatus,
) -> list[dict[str, Any]]:
    """Preserve confirmed DONE/REJECTED/FAILED requests and settle pending ACCEPTED requests with reason (A3)."""
    with contextlib.suppress(OSError, HallucinationLabError):
        store.sync_committed_state_from_disk()

    committed_reqs = _read_committed_control_requests_fallback(store)
    try:
        live_reqs = _filter_run_control_requests(
            store.read_control_requests_unlocked(),
            run_id=store.run_id,
        )
    except (OSError, HallucinationLabError):
        live_reqs = []

    resolved_statuses = {
        RequestStatus.DONE.value,
        RequestStatus.REJECTED.value,
        RequestStatus.FAILED.value,
    }
    by_id: dict[str, dict[str, Any]] = {}
    for entry in committed_reqs:
        rid = str(entry["request_id"])
        by_id[rid] = dict(entry)
    for entry in live_reqs:
        rid = str(entry["request_id"])
        existing = by_id.get(rid)
        if existing is not None and existing.get("status") in resolved_statuses:
            # Never regress or mutate an already-committed DONE/REJECTED/FAILED control request.
            continue
        if existing is None and entry.get("status") == RequestStatus.ACCEPTED.value:
            by_id[rid] = dict(entry)

    now = utc_now_iso()
    settle_reason = (
        "run_interrupted_before_control"
        if run_status == RunStatus.INTERRUPTED
        else "run_failed_before_control"
    )
    for rec in by_id.values():
        if rec.get("status") == RequestStatus.ACCEPTED.value:
            rec["status"] = RequestStatus.FAILED.value
            rec["resolved_at_utc"] = now
            rec["updated_at_utc"] = now
            rec["reason"] = settle_reason
            rec.pop("manifest_revision", None)

    return sorted(
        by_id.values(),
        key=lambda r: (str(r.get("created_at_utc", "")), str(r.get("request_id", ""))),
    )


def _raise_post_terminal_error(
    *,
    operation: str,
    run_id: str,
    committed_terminal: tuple[RunStatus, int, str],
    diagnostic: Diagnostic,
    cause: BaseException,
) -> NoReturn:
    """Raise an error after a terminal manifest was already committed without publishing a second terminal state."""
    committed_status, committed_rev, committed_sha = committed_terminal
    rel = dict(diagnostic.related_ids)
    rel["run_id"] = run_id
    rel["committed_run_status"] = committed_status.value
    rel["committed_revision"] = committed_rev
    rel["committed_manifest_sha256"] = committed_sha
    enriched_diag = Diagnostic(
        code=diagnostic.code,
        phase=diagnostic.phase,
        field=diagnostic.field,
        impact=(
            f"{diagnostic.impact} Authoritative terminal state {committed_status.value} "
            f"(revision {committed_rev}) remains committed on disk."
        ),
        message=diagnostic.message,
        related_ids=rel,
    )
    receipt = Receipt(
        version=SCHEMA_VERSION,
        operation=operation,  # type: ignore[arg-type]
        request_id="pending",
        run_id=run_id,
        request_status=RequestStatus.FAILED,
        run_status=committed_status,
        payload=None,
        error=enriched_diag,
    )
    err = HallucinationLabError(enriched_diag, receipt=receipt)
    err._hl_sanitized = True  # type: ignore[attr-defined]
    raise err from cause


def _publish_abnormal_terminal(
    *,
    store: JobStore,
    run_status: RunStatus,
    diagnostic: Diagnostic,
    config_digest: str,
    input_digest: str,
    eval_protocol_digest: str,
    provenance: dict[str, Any],
    resumable: bool,
    non_resumable_reasons: Sequence[str],
    parent_ref: Mapping[str, Any] | None,
    tracker: ResultTracker,
    num_opt_steps: int,
    t0_wall: float,
    planned_total_steps: int | None = None,
    fast_cuda_execution: Mapping[str, Any] | None = None,
) -> tuple[int, str]:
    """Publish terminal INTERRUPTED or FAILED after reconciling staged indices to last confirmed revision."""
    elapsed = time.perf_counter() - t0_wall
    final_prov = _finalize_provenance_metrics(
        provenance, elapsed_seconds=elapsed, fast_cuda_execution=fast_cuda_execution
    )
    note = (
        "Run abnormally interrupted; preserved snapshots remain inspectable but no final results published."
        if run_status == RunStatus.INTERRUPTED
        else "Run failed; preserved confirmed history remains inspectable but no final results published."
    )
    with store.control_lock():
        reconciled = store.reconcile_staged_artifacts_to_committed()
        store.append_event(
            f"terminal_{run_status.value.lower()}",
            {"code": diagnostic.code.value, "phase": diagnostic.phase, "field": diagnostic.field},
        )
        reqs = _settle_abnormal_control_requests(store=store, run_status=run_status)
        rev, msha = store.publish_revision(
            run_status=run_status,
            config_digest=config_digest,
            input_digest=input_digest,
            eval_protocol_digest=eval_protocol_digest,
            provenance=final_prov,
            resumable=resumable,
            non_resumable_reasons=non_resumable_reasons,
            parent_ref=parent_ref,
            latest_commit_seq=reconciled.latest_commit_seq,
            num_commits=reconciled.num_commits,
            num_opt_steps=reconciled.num_opt_steps,
            final_result=None,
            best_result=None,
            results_status_note=note,
            stopped_early=False,
            stop_reason=None,
            exportable=False,
            elapsed_seconds=elapsed,
            diagnostic=diagnostic,
            control_requests=reqs,
            planned_total_steps=planned_total_steps,
        )
        # Best-effort mirror of settled control requests; manifest revision is already authoritative.
        for rec in reqs:
            if rec.get("status") == RequestStatus.FAILED.value and "manifest_revision" not in rec:
                rec["manifest_revision"] = rev
        with contextlib.suppress(OSError, HallucinationLabError):
            store.write_control_requests_unlocked(reqs)
        return rev, msha


def _finalize_execution_exception(
    *,
    operation: Literal["run", "resume"],
    store: JobStore,
    run_id: str,
    target_abnormal_status: RunStatus,
    diagnostic: Diagnostic,
    cause: BaseException,
    config_digest: str,
    input_digest: str,
    eval_protocol_digest: str,
    provenance: dict[str, Any],
    resumable: bool,
    non_resumable_reasons: Sequence[str],
    parent_ref: Mapping[str, Any] | None,
    tracker: ResultTracker,
    num_opt_steps: int,
    t0_wall: float,
    planned_total_steps: int | None = None,
    fast_cuda_execution: Mapping[str, Any] | None = None,
) -> NoReturn:
    """Handle run/resume exceptions strictly from verified on-disk committed state (A2 & A3)."""
    committed_before, probe_diag_before = store.inspect_authoritative_committed_state()
    if committed_before is not None and committed_before.is_terminal:
        _raise_post_terminal_error(
            operation=operation,
            run_id=run_id,
            committed_terminal=(
                committed_before.run_status,
                committed_before.revision,
                committed_before.manifest_sha256,
            ),
            diagnostic=diagnostic,
            cause=cause,
        )

    publish_exc: BaseException | None = None
    if probe_diag_before is None:
        try:
            _publish_abnormal_terminal(
                store=store,
                run_status=target_abnormal_status,
                diagnostic=diagnostic,
                config_digest=config_digest,
                input_digest=input_digest,
                eval_protocol_digest=eval_protocol_digest,
                provenance=provenance,
                resumable=resumable,
                non_resumable_reasons=non_resumable_reasons,
                parent_ref=parent_ref,
                tracker=tracker,
                num_opt_steps=num_opt_steps,
                t0_wall=t0_wall,
                planned_total_steps=planned_total_steps,
                fast_cuda_execution=fast_cuda_execution,
            )
        except (_SignalInterrupted, KeyboardInterrupt, Exception) as sec_exc:
            publish_exc = sec_exc

    committed_after, probe_diag_after = store.inspect_authoritative_committed_state()
    rel = dict(diagnostic.related_ids)
    rel["run_id"] = run_id
    impact = diagnostic.impact
    effective_run_status: RunStatus | None

    if committed_after is not None:
        effective_run_status = committed_after.run_status
        rel["committed_run_status"] = committed_after.run_status.value
        rel["committed_revision"] = committed_after.revision
        rel["committed_manifest_sha256"] = committed_after.manifest_sha256
    else:
        effective_run_status = None
        rel.pop("committed_run_status", None)
        rel.pop("committed_revision", None)
        rel.pop("committed_manifest_sha256", None)

    if committed_after is None or not committed_after.is_terminal:
        if publish_exc is not None or probe_diag_before is not None or probe_diag_after is not None:
            rel["terminal_publish_confirmed"] = "false"
            if committed_after is not None:
                impact = (
                    f"{impact} Abnormal terminal manifest publication did not complete; "
                    f"authoritative committed state on disk remains {committed_after.run_status.value} "
                    f"(revision {committed_after.revision})."
                )
            else:
                impact = (
                    f"{impact} Abnormal terminal manifest publication did not complete; "
                    f"no committed manifest revision is confirmed on disk."
                )

    final_diag = Diagnostic(
        code=diagnostic.code,
        phase=diagnostic.phase,
        field=diagnostic.field,
        impact=impact,
        message=diagnostic.message,
        related_ids=rel,
    )
    receipt = Receipt(
        version=SCHEMA_VERSION,
        operation=operation,
        request_id="pending",
        run_id=run_id,
        request_status=RequestStatus.FAILED,
        run_status=effective_run_status,
        payload=None,
        error=final_diag,
    )
    err = HallucinationLabError(final_diag, receipt=receipt)
    err._hl_sanitized = True  # type: ignore[attr-defined]
    raise err from cause


def _write_static_job_files(
    *,
    store: JobStore,
    resolved_config: ResolvedConfig,
    problem_spec_doc: Mapping[str, Any],
    schedule_spec_doc: Mapping[str, Any],
    eval_protocol: EvalProtocol,
    input_blobs: Mapping[str, bytes] | None = None,
    problem_digest: str | None = None,
) -> None:
    if input_blobs:
        for _key, raw_bytes in sorted(input_blobs.items()):
            store.write_problem_blob(raw_bytes)
    store.write_static_json(
        "config/resolved_config.json",
        {
            "version": resolved_config.version,
            "config_digest": resolved_config.config_digest,
            "raw": _thaw_json(resolved_config.raw),
            "effective": _thaw_json(resolved_config.effective),
            "sources": dict(sorted(resolved_config.sources.items())),
        },
    )
    persisted_problem_spec = _thaw_json(problem_spec_doc)
    if problem_digest is not None:
        existing_pd = persisted_problem_spec.get("problem_digest")
        if existing_pd is not None and existing_pd != problem_digest:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="runtime.init",
                    field="input_digest",
                    impact="Problem specification digest disagrees with prepared problem_digest.",
                    message="problem_spec_doc problem_digest disagrees with prepared problem_digest.",
                )
            )
        persisted_problem_spec["problem_digest"] = problem_digest
    store.write_static_json("config/problem_spec.json", persisted_problem_spec)
    store.write_static_json("config/schedule_spec.json", _thaw_json(schedule_spec_doc))
    store.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(eval_protocol))


# ---------------------------------------------------------------------------
# Public Runtime Drivers: execute_run & execute_resume
# ---------------------------------------------------------------------------

def execute_run(
    *,
    output_dir: str | os.PathLike[str],
    resolved_config: ResolvedConfig,
    problem_spec_doc: Mapping[str, Any],
    schedule_spec_doc: Mapping[str, Any],
    prepared: PreparedProblem,
    schedule: ScheduleProtocol,
    eval_protocol: EvalProtocol,
    opt_loss_fn: LossProtocol,
    eval_loss_fn: LossProtocol,
    optimizer: OptimizerProtocol,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    resumable: bool,
    non_resumable_reasons: Sequence[str],
    input_blobs: Mapping[str, bytes] | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
) -> tuple[RunStatus, dict[str, Any]]:
    """Execute a persistent optimization run inside an exclusive new directory."""
    configure_deterministic_xla_flags()
    from hallucination_lab.core.backward import BackwardEngine  # noqa: PLC0415
    from hallucination_lab.core.multistate import MultistateBinder  # noqa: PLC0415
    from hallucination_lab.core.engine import run_loop  # noqa: PLC0415
    from hallucination_lab.core.features import FeatureStrategy  # noqa: PLC0415
    from hallucination_lab.core.representation import SequenceRepresentation  # noqa: PLC0415
    from hallucination_lab.core.schedule import get_schedule_spec_digest  # noqa: PLC0415

    t0_wall = time.perf_counter()
    run_cfg = resolved_config.effective["run"]
    model_cfg_eff = resolved_config.effective.get("model", {})
    root_seed = int(run_cfg["root_seed"])
    eval_seed = root_seed if run_cfg.get("eval_seed") is None else int(run_cfg["eval_seed"])
    eff_impl = model_cfg_eff.get("implementation")
    if eff_impl is None:
        eff_impl = default_implementation_for_tier(resolved_config.precision_policy.tier)
    eff_cb = model_cfg_eff.get("compute_backend")
    eff_cgp = model_cfg_eff.get("cuda_grad_precision") if str(eff_impl) in CUDA_IMPLEMENTATIONS else None
    vjp_mode = str(
        resolve_execution_plan(
            precision_tier=resolved_config.precision_policy.tier,
            execution_mode=str(model_cfg_eff.get("execution_mode", "auto")),  # type: ignore[arg-type]
            implementation=str(eff_impl),  # type: ignore[arg-type]
            explicit_compute_backend=(None if eff_cb is None else str(eff_cb)),  # type: ignore[arg-type]
            explicit_precision_tier=(resolved_config.sources.get("precision.tier") in ("config", "override")),
            explicit_implementation=(resolved_config.sources.get("model.implementation") in ("config", "override")),
            cuda_grad_precision=eff_cgp,
            num_states=len(prepared.state_statics),
            vjp_mode=str(run_cfg["vjp_mode"]),  # type: ignore[arg-type]
        )["effective_vjp_mode"]
    )
    return_aux_embeddings = bool(run_cfg["return_aux_embeddings"])
    retain_distograms = bool(run_cfg["retain_distograms"])

    schedule_spec_digest = get_schedule_spec_digest(schedule, phase="runtime.init") or ""
    fast_cuda_start = snapshot_fast_cuda_execution(adapter)
    provenance = collect_runtime_provenance(
        resolved_config=resolved_config,
        prepared=prepared,
        eval_protocol=eval_protocol,
        schedule_spec_digest=schedule_spec_digest,
        adapter=adapter,
        extensions_identities=extensions_identities,
        root_seed=root_seed,
        eval_seed=eval_seed,
        include_jax_devices=True,
    )
    compatibility = build_snapshot_compatibility(
        resolved_config=resolved_config,
        prepared=prepared,
        eval_protocol=eval_protocol,
        schedule=schedule,
        schedule_spec_digest=schedule_spec_digest,
        adapter=adapter,
        extensions_identities=extensions_identities,
        root_seed=root_seed,
        eval_seed=eval_seed,
    )

    run_id = new_id("run")
    store = JobStore.create_exclusive(output_dir, run_id)
    tracker = ResultTracker(
        eval_protocol,
        alphabet_digest=prepared.design_space.alphabet_digest,
        expected_state_ids=tuple(sorted(prepared.state_statics.keys())),
    )
    commit_distogram_refs: dict[int, dict[str, dict[str, Any]]] = {}
    hooks = RuntimeLoopHooks(
        store=store,
        tracker=tracker,
        optimizer=optimizer,
        prepared=prepared,
        eval_protocol=eval_protocol,
        config_digest=resolved_config.config_digest,
        input_digest=prepared.problem_digest,
        provenance=provenance,
        compatibility=compatibility,
        resumable=resumable,
        non_resumable_reasons=non_resumable_reasons,
        parent_ref=None,
        commit_distogram_refs=commit_distogram_refs,
        t0_wall=t0_wall,
        initial_schedule_state=None,
        planned_total_steps=int(schedule.total_steps),
    )

    prev_signals = _install_signal_handlers()
    try:
        _write_static_job_files(
            store=store,
            resolved_config=resolved_config,
            problem_spec_doc=problem_spec_doc,
            schedule_spec_doc=schedule_spec_doc,
            eval_protocol=eval_protocol,
            input_blobs=input_blobs,
            problem_digest=prepared.problem_digest,
        )
        store.append_event("run_started", {"run_id": run_id})
        with store.control_lock():
            store.publish_revision(
                run_status=RunStatus.RUNNING,
                config_digest=resolved_config.config_digest,
                input_digest=prepared.problem_digest,
                eval_protocol_digest=eval_protocol.eval_protocol_digest,
                provenance=provenance,
                resumable=resumable,
                non_resumable_reasons=non_resumable_reasons,
                parent_ref=None,
                latest_commit_seq=None,
                num_commits=0,
                num_opt_steps=0,
                final_result=None,
                best_result=None,
                results_status_note="Run started; no commits confirmed yet.",
                stopped_early=False,
                stop_reason=None,
                exportable=False,
                elapsed_seconds=time.perf_counter() - t0_wall,
                diagnostic=None,
                control_requests=[],
                planned_total_steps=int(schedule.total_steps),
            )

        if on_run_started is not None:
            on_run_started(run_id, store.run_dir)

        # Check for 0-commit early stop BEFORE entering core.engine.run_loop
        with store.control_lock():
            reqs = _filter_run_control_requests(
                store.read_control_requests_unlocked(),
                run_id=run_id,
            )
            pending_stop = [
                r for r in reqs
                if r.get("kind") == "stop" and r.get("status") == RequestStatus.ACCEPTED.value
            ]
            if pending_stop:
                now = utc_now_iso()
                next_rev = store.revision + 1
                for r in reqs:
                    if r.get("status") == RequestStatus.ACCEPTED.value:
                        if r.get("kind") == "stop":
                            r["status"] = RequestStatus.DONE.value
                            r["resolved_at_utc"] = now
                            r["updated_at_utc"] = now
                            r["manifest_revision"] = next_rev
                            r["note"] = "stopped_before_commit_0"
                        elif r.get("kind") == "checkpoint":
                            r["status"] = RequestStatus.REJECTED.value
                            r["resolved_at_utc"] = now
                            r["updated_at_utc"] = now
                            r["manifest_revision"] = next_rev
                            r["reason"] = "no_confirmed_commit_before_stop"
                elapsed = time.perf_counter() - t0_wall
                fast_cuda_exec_zero = summarize_fast_cuda_execution(adapter, fast_cuda_start)
                final_prov = _finalize_provenance_metrics(
                    provenance, elapsed_seconds=elapsed, fast_cuda_execution=fast_cuda_exec_zero
                )
                note = "No completed results available before early stop."
                store.append_event("terminal_stopped_zero_commits", {"stop_reason": "stop_requested_before_first_commit"})
                rev, msha = store.publish_revision(
                    run_status=RunStatus.STOPPED,
                    config_digest=resolved_config.config_digest,
                    input_digest=prepared.problem_digest,
                    eval_protocol_digest=eval_protocol.eval_protocol_digest,
                    provenance=final_prov,
                    resumable=resumable,
                    non_resumable_reasons=non_resumable_reasons,
                    parent_ref=None,
                    latest_commit_seq=None,
                    num_commits=0,
                    num_opt_steps=0,
                    final_result=None,
                    best_result=None,
                    results_status_note=note,
                    stopped_early=True,
                    stop_reason="stop_requested_before_first_commit",
                    exportable=False,
                    elapsed_seconds=elapsed,
                    diagnostic=None,
                    control_requests=reqs,
                    planned_total_steps=int(schedule.total_steps),
                )
                store.write_control_requests_unlocked(reqs)
                return RunStatus.STOPPED, _build_run_payload(
                    store=store,
                    revision=rev,
                    manifest_sha256=msha,
                    run_status=RunStatus.STOPPED,
                    stopped_early=True,
                    stop_reason="stop_requested_before_first_commit",
                    parent_ref=None,
                    config_digest=resolved_config.config_digest,
                    problem_digest=prepared.problem_digest,
                    eval_protocol_digest=eval_protocol.eval_protocol_digest,
                    num_commits=0,
                    num_opt_steps=0,
                    final_result=None,
                    best_result=None,
                    results_status_note=note,
                    exportable=False,
                    elapsed_seconds=elapsed,
                )

        engine_res = run_loop(
            prepared=prepared,
            schedule=schedule,
            representation=SequenceRepresentation(),
            binder=MultistateBinder(),
            feature_strategy=FeatureStrategy(
                accelerate_ref_conformers=(getattr(adapter, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS)
            ),
            adapter=adapter,
            opt_loss_fn=opt_loss_fn,
            eval_loss_fn=eval_loss_fn,
            optimizer=optimizer,
            backward=BackwardEngine(),
            eval_protocol=eval_protocol,
            precision_policy=resolved_config.precision_policy,
            root_seed=root_seed,
            eval_seed=eval_seed,
            hooks=hooks,
            vjp_mode=vjp_mode,  # type: ignore[arg-type]
            return_aux_embeddings=return_aux_embeddings,
            retain_distograms=retain_distograms,
        )

        final_status = engine_res.run_status
        final_loop_state = engine_res.final_loop_state
        stop_reason = (
            (hooks.stop_reason_from_control or engine_res.stop_reason)
            if final_status == RunStatus.STOPPED
            else None
        )
        return hooks.publish_results(
            final_status=final_status,
            final_loop_state=final_loop_state,
            stop_reason=stop_reason,
            adapter=adapter,
            fast_cuda_start=fast_cuda_start,
        )

    except (_SignalInterrupted, KeyboardInterrupt) as exc:
        sig_label = exc.sig_name if isinstance(exc, _SignalInterrupted) else "SIGINT"
        diag = Diagnostic(
            code=ErrorCode.EXECUTION,
            phase="runtime.signal",
            field="signal",
            impact="Job was abnormally interrupted before reaching a clean terminal state.",
            message=f"Job interrupted by {sig_label}.",
            related_ids={"run_id": run_id, "signal": sig_label},
        )
        _finalize_execution_exception(
            operation="run",
            store=store,
            run_id=run_id,
            target_abnormal_status=RunStatus.INTERRUPTED,
            diagnostic=diag,
            cause=exc,
            config_digest=resolved_config.config_digest,
            input_digest=prepared.problem_digest,
            eval_protocol_digest=eval_protocol.eval_protocol_digest,
            provenance=provenance,
            resumable=resumable,
            non_resumable_reasons=non_resumable_reasons,
            parent_ref=None,
            tracker=tracker,
            num_opt_steps=hooks._num_opt_steps,
            t0_wall=t0_wall,
            planned_total_steps=int(schedule.total_steps),
            fast_cuda_execution=summarize_fast_cuda_execution(adapter, fast_cuda_start),
        )

    except HallucinationLabError as exc:
        safe_base = sanitize_public_diagnostic(
            exc.diagnostic,
            source_trusted=is_trusted_m4_exception(exc),
            default_phase="runtime.execute",
            known_run_id=run_id,
        )
        rel = dict(safe_base.related_ids)
        rel["run_id"] = run_id
        diag = Diagnostic(
            code=safe_base.code,
            phase=safe_base.phase,
            field=safe_base.field,
            impact=safe_base.impact,
            message=safe_base.message,
            related_ids=rel,
        )
        _finalize_execution_exception(
            operation="run",
            store=store,
            run_id=run_id,
            target_abnormal_status=RunStatus.FAILED,
            diagnostic=diag,
            cause=exc,
            config_digest=resolved_config.config_digest,
            input_digest=prepared.problem_digest,
            eval_protocol_digest=eval_protocol.eval_protocol_digest,
            provenance=provenance,
            resumable=resumable,
            non_resumable_reasons=non_resumable_reasons,
            parent_ref=None,
            tracker=tracker,
            num_opt_steps=hooks._num_opt_steps,
            t0_wall=t0_wall,
            planned_total_steps=int(schedule.total_steps),
            fast_cuda_execution=summarize_fast_cuda_execution(adapter, fast_cuda_start),
        )

    except Exception as exc:
        diag = Diagnostic(
            code=ErrorCode.INTERNAL,
            phase="runtime.execute",
            field=None,
            impact="Unexpected internal error terminated job execution.",
            message=f"Unexpected internal failure: {type(exc).__name__}.",
            related_ids={"run_id": run_id},
        )
        _finalize_execution_exception(
            operation="run",
            store=store,
            run_id=run_id,
            target_abnormal_status=RunStatus.FAILED,
            diagnostic=diag,
            cause=exc,
            config_digest=resolved_config.config_digest,
            input_digest=prepared.problem_digest,
            eval_protocol_digest=eval_protocol.eval_protocol_digest,
            provenance=provenance,
            resumable=resumable,
            non_resumable_reasons=non_resumable_reasons,
            parent_ref=None,
            tracker=tracker,
            num_opt_steps=hooks._num_opt_steps,
            t0_wall=t0_wall,
            planned_total_steps=int(schedule.total_steps),
            fast_cuda_execution=summarize_fast_cuda_execution(adapter, fast_cuda_start),
        )

    finally:
        _restore_signal_handlers(prev_signals)
        store.close()


def execute_resume(
    *,
    output_dir: str | os.PathLike[str],
    resume_ctx: VerifiedResumeContext,
    resolved_config: ResolvedConfig,
    problem_spec_doc: Mapping[str, Any],
    schedule_spec_doc: Mapping[str, Any],
    prepared: PreparedProblem,
    schedule: ScheduleProtocol,
    eval_protocol: EvalProtocol,
    opt_loss_fn: LossProtocol,
    eval_loss_fn: LossProtocol,
    optimizer: OptimizerProtocol,
    adapter: AF3AdapterProtocol,
    extensions_identities: Mapping[str, ExtensionIdentity],
    input_blobs: Mapping[str, bytes] | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
) -> tuple[RunStatus, dict[str, Any]]:
    """Execute a verified cross-process resumed job into an exclusive new directory (parent strictly read-only)."""
    configure_deterministic_xla_flags()
    from hallucination_lab.core.backward import BackwardEngine  # noqa: PLC0415
    from hallucination_lab.core.multistate import MultistateBinder  # noqa: PLC0415
    from hallucination_lab.core.engine import run_loop  # noqa: PLC0415
    from hallucination_lab.core.features import FeatureStrategy  # noqa: PLC0415
    from hallucination_lab.core.representation import SequenceRepresentation  # noqa: PLC0415

    t0_wall = time.perf_counter()
    run_cfg = resolved_config.effective["run"]
    model_cfg_eff = resolved_config.effective.get("model", {})
    root_seed = int(run_cfg["root_seed"])
    eval_seed = root_seed if run_cfg.get("eval_seed") is None else int(run_cfg["eval_seed"])
    raw_resume_impl = model_cfg_eff.get("implementation")
    if raw_resume_impl is not None:
        resume_impl = str(raw_resume_impl)
    else:
        ad_impl = getattr(adapter, "implementation", None)
        if isinstance(ad_impl, str) and ad_impl in VALID_IMPLEMENTATIONS:
            resume_impl = ad_impl
        else:
            resume_impl = legacy_default_implementation_for_tier(resolved_config.precision_policy.tier)
    resume_cb = model_cfg_eff.get("compute_backend")
    if resume_impl in CUDA_IMPLEMENTATIONS:
        raw_resume_cgp = model_cfg_eff.get("cuda_grad_precision")
        if raw_resume_cgp is None:
            ad_cgp = getattr(adapter, "cuda_grad_precision", None)
            resume_cgp = (
                ad_cgp
                if isinstance(ad_cgp, str) and ad_cgp in VALID_CUDA_GRAD_PRECISIONS
                else LEGACY_DEFAULT_CUDA_GRAD_PRECISION
            )
        else:
            resume_cgp = str(raw_resume_cgp)
    else:
        resume_cgp = None
    vjp_mode = str(
        resolve_execution_plan(
            precision_tier=resolved_config.precision_policy.tier,
            execution_mode=str(model_cfg_eff.get("execution_mode", "auto")),  # type: ignore[arg-type]
            implementation=resume_impl,  # type: ignore[arg-type]
            explicit_compute_backend=(None if resume_cb is None else str(resume_cb)),  # type: ignore[arg-type]
            explicit_precision_tier=(resolved_config.sources.get("precision.tier") in ("config", "override")),
            explicit_implementation=(resolved_config.sources.get("model.implementation") in ("config", "override")),
            cuda_grad_precision=resume_cgp,
            num_states=len(prepared.state_statics),
            vjp_mode=str(run_cfg["vjp_mode"]),  # type: ignore[arg-type]
        )["effective_vjp_mode"]
    )
    return_aux_embeddings = bool(run_cfg["return_aux_embeddings"])
    retain_distograms = bool(run_cfg["retain_distograms"])

    fast_cuda_start = snapshot_fast_cuda_execution(adapter)
    provenance = collect_runtime_provenance(
        resolved_config=resolved_config,
        prepared=prepared,
        eval_protocol=eval_protocol,
        schedule_spec_digest=resume_ctx.schedule_spec_digest,
        adapter=adapter,
        extensions_identities=extensions_identities,
        root_seed=root_seed,
        eval_seed=eval_seed,
        include_jax_devices=True,
        from_saved_snapshot=True,
    )
    parent_ref = dict(resume_ctx.parent_ref)
    parent_run_dir = resume_ctx.snapshot_bundle.parent_run_dir
    initial_loop_state = resume_ctx.initial_loop_state
    parent_history = resume_ctx.parent_history

    run_id = new_id("run")
    store = JobStore.create_exclusive(
        output_dir,
        run_id,
        forbidden_source_dirs=(parent_run_dir,),
    )
    tracker = ResultTracker(
        eval_protocol,
        alphabet_digest=prepared.design_space.alphabet_digest,
        expected_state_ids=tuple(sorted(prepared.state_statics.keys())),
    )
    commit_distogram_refs: dict[int, dict[str, dict[str, Any]]] = {}
    hooks = RuntimeLoopHooks(
        store=store,
        tracker=tracker,
        optimizer=optimizer,
        prepared=prepared,
        eval_protocol=eval_protocol,
        config_digest=resolved_config.config_digest,
        input_digest=prepared.problem_digest,
        provenance=provenance,
        compatibility=resume_ctx.compatibility,
        resumable=True,
        non_resumable_reasons=(),
        parent_ref=parent_ref,
        commit_distogram_refs=commit_distogram_refs,
        t0_wall=t0_wall,
        initial_schedule_state=initial_loop_state.schedule_state,
        planned_total_steps=int(schedule.total_steps),
    )

    effective_input_blobs = resume_ctx.parent_input_blobs if input_blobs is None else input_blobs
    prev_signals = _install_signal_handlers()
    try:
        _write_static_job_files(
            store=store,
            resolved_config=resolved_config,
            problem_spec_doc=problem_spec_doc,
            schedule_spec_doc=schedule_spec_doc,
            eval_protocol=eval_protocol,
            input_blobs=effective_input_blobs,
            problem_digest=prepared.problem_digest,
        )

        # Copy verified parent commits [0..k] and Distograms into child store (parent read-only)
        for ev in parent_history:
            src_drefs = resume_ctx.parent_commit_distograms[ev.commit_seq]
            copied_drefs: dict[str, dict[str, Any]] = {}
            for sid, ref_info in sorted(src_drefs.items()):
                copied_drefs[sid] = store.copy_verified_distogram_from_parent(parent_run_dir, ref_info)
            store.write_commit(ev, distogram_file_refs=copied_drefs)
            commit_distogram_refs[ev.commit_seq] = copied_drefs
            tracker.record_commit(ev)

        # Re-read and strictly verify all required parent opt_steps [0..k-1] immediately before copying
        resume_snap_hashes = resume_ctx.snapshot_bundle.snapshot_doc.get("file_hashes")
        verified_opt_steps = _load_verified_parent_opt_steps(
            parent_run_dir,
            resume_ctx.snapshot_bundle.parent_state.manifest,
            step_index=int(initial_loop_state.step_index),
            file_hashes=resume_snap_hashes if isinstance(resume_snap_hashes, Mapping) else None,
        )
        for s_idx, opt_obj in verified_opt_steps:
            store.write_opt_step(s_idx, opt_obj)
            hooks._num_opt_steps += 1

        store.append_event("run_resumed", {"run_id": run_id, "parent_ref": parent_ref})
        with store.control_lock():
            store.publish_revision(
                run_status=RunStatus.RUNNING,
                config_digest=resolved_config.config_digest,
                input_digest=prepared.problem_digest,
                eval_protocol_digest=eval_protocol.eval_protocol_digest,
                provenance=provenance,
                resumable=True,
                non_resumable_reasons=(),
                parent_ref=parent_ref,
                latest_commit_seq=int(initial_loop_state.commit_seq),
                num_commits=len(tracker.history),
                num_opt_steps=hooks._num_opt_steps,
                final_result=None,
                best_result=None,
                results_status_note="Resumed run in progress; final results are not published until completion.",
                stopped_early=False,
                stop_reason=None,
                exportable=False,
                elapsed_seconds=time.perf_counter() - t0_wall,
                diagnostic=None,
                control_requests=[],
                planned_total_steps=int(schedule.total_steps),
            )

        if on_run_started is not None:
            on_run_started(run_id, store.run_dir)

        # Honor pending checkpoint/stop arriving right after start on a non-terminal resumed run
        stopped_before_next_step = False
        if not initial_loop_state.schedule_state.is_terminal:
            while True:
                action = hooks.poll_control(initial_loop_state)
                if action == "checkpoint":
                    hooks.on_checkpoint(initial_loop_state)
                    continue
                if action == "stop":
                    stopped_before_next_step = True
                    break
                break

        if stopped_before_next_step:
            final_status = RunStatus.STOPPED
            final_loop_state = initial_loop_state
            stop_reason = hooks.stop_reason_from_control or "stop_requested"
        else:
            engine_res = run_loop(
                prepared=prepared,
                schedule=schedule,
                representation=SequenceRepresentation(),
                binder=MultistateBinder(),
                feature_strategy=FeatureStrategy(
                    accelerate_ref_conformers=(getattr(adapter, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS)
                ),
                adapter=adapter,
                opt_loss_fn=opt_loss_fn,
                eval_loss_fn=eval_loss_fn,
                optimizer=optimizer,
                backward=BackwardEngine(),
                eval_protocol=eval_protocol,
                precision_policy=resolved_config.precision_policy,
                root_seed=root_seed,
                eval_seed=eval_seed,
                hooks=hooks,
                vjp_mode=vjp_mode,  # type: ignore[arg-type]
                initial_loop_state=initial_loop_state,
                parent_history=parent_history,
                return_aux_embeddings=return_aux_embeddings,
                retain_distograms=retain_distograms,
            )
            final_status = engine_res.run_status
            final_loop_state = engine_res.final_loop_state
            stop_reason = (
                (hooks.stop_reason_from_control or engine_res.stop_reason)
                if final_status == RunStatus.STOPPED
                else None
            )

        return hooks.publish_results(
            final_status=final_status,
            final_loop_state=final_loop_state,
            stop_reason=stop_reason,
            adapter=adapter,
            fast_cuda_start=fast_cuda_start,
        )

    except (_SignalInterrupted, KeyboardInterrupt) as exc:
        sig_label = exc.sig_name if isinstance(exc, _SignalInterrupted) else "SIGINT"
        diag = Diagnostic(
            code=ErrorCode.EXECUTION,
            phase="runtime.signal",
            field="signal",
            impact="Resumed job was abnormally interrupted before completion.",
            message=f"Resumed job interrupted by {sig_label}.",
            related_ids={"run_id": run_id, "signal": sig_label},
        )
        _finalize_execution_exception(
            operation="resume",
            store=store,
            run_id=run_id,
            target_abnormal_status=RunStatus.INTERRUPTED,
            diagnostic=diag,
            cause=exc,
            config_digest=resolved_config.config_digest,
            input_digest=prepared.problem_digest,
            eval_protocol_digest=eval_protocol.eval_protocol_digest,
            provenance=provenance,
            resumable=True,
            non_resumable_reasons=(),
            parent_ref=parent_ref,
            tracker=tracker,
            num_opt_steps=hooks._num_opt_steps,
            t0_wall=t0_wall,
            planned_total_steps=int(schedule.total_steps),
            fast_cuda_execution=summarize_fast_cuda_execution(adapter, fast_cuda_start),
        )

    except HallucinationLabError as exc:
        safe_base = sanitize_public_diagnostic(
            exc.diagnostic,
            source_trusted=is_trusted_m4_exception(exc),
            default_phase="runtime.resume",
            known_run_id=run_id,
        )
        rel = dict(safe_base.related_ids)
        rel["run_id"] = run_id
        diag = Diagnostic(
            code=safe_base.code,
            phase=safe_base.phase,
            field=safe_base.field,
            impact=safe_base.impact,
            message=safe_base.message,
            related_ids=rel,
        )
        _finalize_execution_exception(
            operation="resume",
            store=store,
            run_id=run_id,
            target_abnormal_status=RunStatus.FAILED,
            diagnostic=diag,
            cause=exc,
            config_digest=resolved_config.config_digest,
            input_digest=prepared.problem_digest,
            eval_protocol_digest=eval_protocol.eval_protocol_digest,
            provenance=provenance,
            resumable=True,
            non_resumable_reasons=(),
            parent_ref=parent_ref,
            tracker=tracker,
            num_opt_steps=hooks._num_opt_steps,
            t0_wall=t0_wall,
            planned_total_steps=int(schedule.total_steps),
            fast_cuda_execution=summarize_fast_cuda_execution(adapter, fast_cuda_start),
        )

    except Exception as exc:
        diag = Diagnostic(
            code=ErrorCode.INTERNAL,
            phase="runtime.resume",
            field=None,
            impact="Unexpected internal error terminated resumed job execution.",
            message=f"Unexpected internal failure: {type(exc).__name__}.",
            related_ids={"run_id": run_id},
        )
        _finalize_execution_exception(
            operation="resume",
            store=store,
            run_id=run_id,
            target_abnormal_status=RunStatus.FAILED,
            diagnostic=diag,
            cause=exc,
            config_digest=resolved_config.config_digest,
            input_digest=prepared.problem_digest,
            eval_protocol_digest=eval_protocol.eval_protocol_digest,
            provenance=provenance,
            resumable=True,
            non_resumable_reasons=(),
            parent_ref=parent_ref,
            tracker=tracker,
            num_opt_steps=hooks._num_opt_steps,
            t0_wall=t0_wall,
            planned_total_steps=int(schedule.total_steps),
            fast_cuda_execution=summarize_fast_cuda_execution(adapter, fast_cuda_start),
        )

    finally:
        _restore_signal_handlers(prev_signals)
        store.close()
