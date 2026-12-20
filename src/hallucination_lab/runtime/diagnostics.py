"""Public diagnostic sanitization and trust-boundary projection.

Pure stdlib and ``contracts`` only (no ``config``, ``storage``, ``api``, or
numerical backend imports). Ensures diagnostics crossing public API/CLI
boundaries only expose allowlisted phases, safe field locations, verified IDs,
and static summaries for untrusted origins.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Final, Mapping

from hallucination_lab.contracts import (
    Diagnostic,
    ErrorCode,
    HallucinationLabError,
    RunStatus,
)


# Only modules that emit static diagnostic summaries may pass free text across the public
# boundary; storage and reports interpolate on-disk or manifest values and are projected
# to static summaries when leaving the public API.
_TRUSTED_DIAGNOSTIC_MODULES: Final[frozenset[str]] = frozenset({
    "hallucination_lab.config",
    "hallucination_lab.config.resolve",
    "hallucination_lab.config.schema",
    "hallucination_lab.config.validation",
    "hallucination_lab.runtime",
    "hallucination_lab.runtime.diagnostics",
    "hallucination_lab.runtime.lifecycle",
    "hallucination_lab.runtime.provenance",
    "hallucination_lab.api",
    "hallucination_lab.api.extensions",
    "hallucination_lab.api.in_memory",
    "hallucination_lab.api.inputs",
    "hallucination_lab.api.operations",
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
        "inputs.batch_config_path",
        "inputs.seeds",
        "inputs.resume_mode",
        "inputs.continue_on_error",
        "inputs.retry_failed",
        "inputs.loss_bindings",
        "inputs.eval_loss_bindings",
        "inputs.optimizer_bindings",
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
    re.compile(r"^(?:history/)?opt_steps/step_[0-9]{6}\.json$"),
    re.compile(
        r"^snapshots/snap_[0-9]{6}/"
        r"(snapshot\.json|design_vars\.npz|design_vars_meta\.json|"
        r"optimizer_state_arrays\.npz|optimizer_arrays\.npz|"
        r"schedule_arrays\.npz|optimizer_state\.json|schedule_state\.json|"
        r"rng_state\.json|hard_decision\.json|parent_history\.json)$"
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


def is_trusted_exception(exc: BaseException) -> bool:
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
            if mod_name not in _TRUSTED_DIAGNOSTIC_MODULES:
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
