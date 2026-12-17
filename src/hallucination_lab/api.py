"""Public Python operations and the shared CLI request dispatcher.

Request entrypoints & processing order
--------------------------------------
Start at ``execute`` for unified dispatch or any public operation directly
(``check``, ``score``, ``run``, ``status``, ``checkpoint``, ``stop``,
``resume``, ``export``, ``batch``). Every public operation follows the same
order:
1. Request usage validation (``_validate_request_stage1``).
2. Declared top-level source-path ``READ`` prechecks.
3. Config/version validation (``resolve_config`` or ``validate_request_version``).
4. Problem, schedule, candidate, extension, and adapter preparation.
5. Execution (delegated to ``runtime``, ``reports``, ``storage``, or ``_batch``)
   and sanitized ``Receipt`` construction or error wrapping.

Dedicated private modules
-------------------------
* ``_api_extensions``: explicit local extension loading, cross-process
  locatability checks, and loss/optimizer metadata verification.
* ``_api_inputs``: strict file/array parsing, problem & schedule builders, and
  candidate file decoding/binding.
* ``_api_in_memory``: direct Python object operations (``check_problem``,
  ``score_candidate``, ``run_in_memory``).

Backend compute imports stay lazy inside operations so importing ``api`` never
initializes JAX, NumPy, or accelerators.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import subprocess  # noqa: F401 - preserved for stdlib singleton patching (api.subprocess.run)
import time
import tomllib  # noqa: F401 - preserved for stdlib singleton patching (api.tomllib.loads)
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping, Sequence

from hallucination_lab._api_extensions import (
    _BUILTIN_OPTIMIZER_LOCATORS as _BUILTIN_OPTIMIZER_LOCATORS,
    _coerce_extension_ref,
    _collect_normalized_sys_path as _collect_normalized_sys_path,
    _import_and_instantiate_ref as _import_and_instantiate_ref,
    _is_module_cross_process_locatable as _is_module_cross_process_locatable,
    _merge_extension_provider as _merge_extension_provider,
    _resolve_extensions,
    _verify_and_build_loss_identity as _verify_and_build_loss_identity,
)
from hallucination_lab._api_in_memory import (
    CheckProblemResult as CheckProblemResult,
    InMemoryRunResult as InMemoryRunResult,
    ScoreCandidateResult as ScoreCandidateResult,
    _new_request_id,
    check_problem as check_problem,
    run_in_memory as run_in_memory,
    score_candidate as score_candidate,
)
from hallucination_lab._api_inputs import (
    _array_to_json_list as _array_to_json_list,
    _config_err,
    _contract_err,
    _integrity_err,
    _thaw_api,
    _usage_err,
    _bind_candidate_to_problem,
    _build_eval_protocol_from_cfg,
    _build_problem_input_spec,
    _build_schedule,
    _coerce_aa_bias as _coerce_aa_bias,
    _coerce_allowed_aa_mask as _coerce_allowed_aa_mask,
    _decode_and_parse_candidate_file,
    _make_extra_merged_check_hook,
    _make_pre_merged_read_hook,
    _precheck_problem_external_reads,
    _validate_default_af3_precision_policy,
    _validate_prepared_init_vars_finite,
    _validate_schedule_rep_constraints,
    build_candidate_from_var_seqs as build_candidate_from_var_seqs,
    build_fixed_candidate as build_fixed_candidate,
)
from hallucination_lab.config import (
    _schema_default,
    check_path_readable,
    nest_dotted_overrides as nest_dotted_overrides,
    parse_override_assignment as parse_override_assignment,
    resolve_config,
    safe_schema_location,
    validate_builtin_optimizer_precision,
    validate_export_format,
    validate_request_version,
)
from hallucination_lab.contracts import (
    ACCELERATED_COMPUTE_BACKENDS,
    AF3AdapterProtocol,
    CUDA_IMPLEMENTATIONS,
    Diagnostic,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    ExtensionBindings,
    ExtensionIdentity,
    ExtensionRef,
    HallucinationLabError,
    LEGACY_DEFAULT_CUDA_GRAD_PRECISION,
    LossProtocol,
    OptimizerProtocol,
    PrecisionPolicy,
    PreparedProblem,
    Receipt,
    Request,
    RequestStatus,
    ResolvedConfig,
    RunStatus,
    SCHEMA_VERSION,
    ScheduleProtocol,
    VALID_CUDA_GRAD_PRECISIONS,
    VALID_EXECUTION_MODES,
    VALID_IMPLEMENTATIONS,
    VALID_OPERATION_SET,
    VALID_PRECISION_TIERS,
    ValidatedCandidateInput,
    build_af3_effective_kernel_policy_from_precision,
    build_execution_backend_preview,
    configure_deterministic_xla_flags,
    default_implementation_for_tier,
    extract_msa_selection_digests,
    find_fast_cuda_config_incompatibility,
    freeze_json_value,
    legacy_default_implementation_for_tier,
    sha256_canonical_json,
    tier_for_implementation,
    validate_candidate_version_contract,
    validate_path_value,
)
from hallucination_lab.reports import export_run_bundle, verify_exportable_run
from hallucination_lab.runtime import (
    VerifiedResumeContext,
    execute_resume,
    execute_run,
    is_trusted_exception,
    prepare_and_verify_resume_state,
    sanitize_public_diagnostic,
    sanitize_status_diagnostic_dict,
)
from hallucination_lab.storage import (
    LoadedRunState,
    LoadedSnapshotBundle,
    load_and_verify_snapshot,
    load_run_state,
    precheck_new_destination_readonly,
    submit_control_request,
    verify_manifest_artifacts,
)

# ---------------------------------------------------------------------------
# Request usage validation, read prechecks & error receipt wrapping
# ---------------------------------------------------------------------------

_CHECK_TARGETS = frozenset({"run", "score", "resume", "status", "checkpoint", "stop", "export", "batch"})

_ALLOWED_INPUT_KEYS: Mapping[str, frozenset[str]] = MappingProxyType({
    "run": frozenset({"output_dir", "config_path", "base_dir", "precision_tier", "implementation", "execution_mode", "cuda_grad_precision", "loss_impl", "eval_loss_impl", "optimizer_impl"}),
    "score": frozenset({"config_path", "candidate", "candidate_path", "base_dir", "precision_tier", "implementation", "execution_mode", "cuda_grad_precision", "loss_impl", "eval_loss_impl"}),
    "resume": frozenset({"output_dir", "snapshot_ref", "run_dir", "snapshot_id", "loss_impl", "eval_loss_impl", "optimizer_impl"}),
    "status": frozenset({"run_dir"}),
    "checkpoint": frozenset({"run_dir"}),
    "stop": frozenset({"run_dir"}),
    "export": frozenset({"run_dir", "output_dir", "format"}),
    "batch": frozenset({
        "output_dir",
        "batch_config_path",
        "config_path",
        "base_dir",
        "seeds",
        "resume_mode",
        "continue_on_error",
        "retry_failed",
        "precision_tier",
        "implementation",
        "execution_mode",
        "cuda_grad_precision",
        "loss_impl",
        "eval_loss_impl",
        "optimizer_impl",
        "loss_bindings",
        "eval_loss_bindings",
        "optimizer_bindings",
    }),
})


def _path_usage_error_message(field: str, err_kind: str) -> str:
    if err_kind == "type":
        return f"Path argument {field!r} must be a str or PathLike."
    if err_kind == "empty":
        return f"Path argument {field!r} must be a non-empty path."
    if err_kind == "nul":
        return f"Path argument {field!r} must not contain NUL bytes."
    return f"Path argument {field!r} contains characters not representable as a filesystem path."


def _check_path_arg_usage(
    val: Any,
    field: str,
    errs: list[tuple[str, str]],
    *,
    allow_none: bool = False,
) -> None:
    """Validate a path argument during request usage validation via contracts.validate_path_value."""
    if val is None:
        if allow_none:
            return
        errs.append((field, f"Required path argument {field!r} is missing."))
        return
    raw, err_kind = validate_path_value(val)
    if err_kind is not None or raw is None:
        errs.append((field, _path_usage_error_message(field, err_kind or "type")))
        return


def _check_extension_declarations_usage(
    target_op: str,
    inputs: Mapping[str, Any],
    extensions: ExtensionBindings | None,
    errs: list[tuple[str, str]],
    *,
    check_extensions_type: bool = True,
) -> None:
    """Validate request-intrinsic extension declarations and same-role conflicts during request usage validation."""
    if check_extensions_type and extensions is not None and not isinstance(extensions, ExtensionBindings):
        errs.append((
            "extensions",
            f"extensions must be ExtensionBindings or None, got {type(extensions).__name__}.",
        ))

    if target_op in ("run", "resume", "batch"):
        role_pairs: tuple[tuple[str, str], ...] = (
            ("eval_loss", "eval_loss_impl"),
            ("opt_loss", "loss_impl"),
            ("optimizer", "optimizer_impl"),
        )
    elif target_op == "score":
        role_pairs = (
            ("eval_loss", "eval_loss_impl"),
            ("opt_loss", "loss_impl"),
        )
    else:
        role_pairs = ()

    valid_bindings = extensions if isinstance(extensions, ExtensionBindings) else None
    for role, input_key in role_pairs:
        i_val = inputs.get(input_key)
        i_ref: ExtensionRef | None = None
        if i_val is not None:
            try:
                i_ref = _coerce_extension_ref(i_val, f"inputs.{input_key}")
            except HallucinationLabError as exc:
                errs.append((exc.diagnostic.field or f"inputs.{input_key}", exc.diagnostic.message))

        b_val = getattr(valid_bindings, role, None) if valid_bindings is not None else None
        b_ref: ExtensionRef | None = None
        b_syntax_err = False
        if isinstance(b_val, ExtensionRef):
            b_ref = b_val
        elif isinstance(b_val, str):
            try:
                b_ref = _coerce_extension_ref(b_val, f"extensions.{role}")
            except HallucinationLabError as exc:
                b_syntax_err = True
                errs.append((exc.diagnostic.field or f"extensions.{role}", exc.diagnostic.message))

        if b_val is not None and i_ref is not None and not b_syntax_err:
            b_spec = b_ref.spec if b_ref is not None else None
            if b_spec != i_ref.spec:
                errs.append((
                    f"inputs.{input_key}",
                    f"Conflicting extension providers supplied for {role!r} via both extensions and inputs.{input_key}.",
                ))


def _make_usage_diag(field: str, message: str, *, phase: str = "usage") -> Diagnostic:
    return Diagnostic(
        code=ErrorCode.USAGE,
        phase=phase,
        field=field,
        impact="Invalid request structure or arguments; operation was not executed.",
        message=message,
    )


def _merge_request_tier_and_mode_overrides(
    inputs: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Merge validated ``inputs.precision_tier`` / ``inputs.implementation`` / ``inputs.execution_mode`` / ``inputs.cuda_grad_precision`` into overrides."""
    pt = inputs.get("precision_tier")
    impl = inputs.get("implementation")
    em = inputs.get("execution_mode")
    cgp = inputs.get("cuda_grad_precision")
    if pt is None and impl is None and em is None and cgp is None:
        return dict(overrides) if len(overrides) > 0 else None
    merged: dict[str, Any] = _thaw_api(overrides) if len(overrides) > 0 else {}
    if pt is not None:
        p_sec = dict(merged.get("precision", {})) if isinstance(merged.get("precision"), Mapping) else {}
        p_sec["tier"] = pt
        merged["precision"] = p_sec
    if impl is not None or em is not None or cgp is not None:
        m_sec = dict(merged.get("model", {})) if isinstance(merged.get("model"), Mapping) else {}
        if impl is not None:
            m_sec["implementation"] = impl
        if em is not None:
            m_sec["execution_mode"] = em
        if cgp is not None:
            m_sec["cuda_grad_precision"] = cgp
        merged["model"] = m_sec
    return merged


def _resolve_run_request(
    request: Request,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
    adapter: AF3AdapterProtocol | None,
    *,
    phase: str,
) -> ResolvedConfig:
    """Use identical config precedence and read checks for check --operation run and run."""
    eff_overrides = _merge_request_tier_and_mode_overrides(inputs, overrides)
    resolved = resolve_config(
        config_path=inputs.get("config_path"),
        config=config if inputs.get("config_path") is None else None,
        overrides=eff_overrides,
        base_dir=inputs.get("base_dir"),
        operation="run",
        request_version=request.version,
        _pre_merged_read_hook=_make_pre_merged_read_hook(check_weights_path=adapter is None),
        _extra_merged_check_hook=_make_extra_merged_check_hook(require_default_af3=adapter is None),
    )
    # Report missing inputs before precision errors, without loading weights.
    if adapter is None:
        _load_or_validate_adapter(
            resolved_config=resolved,
            adapter=None,
            load_weights=False,
            phase=phase,
            precheck_problem_reads=True,
        )
    return resolved


def _notify_prepared_shape(
    callback: Callable[[int, int], None] | None,
    prepared: PreparedProblem,
    resolved: ResolvedConfig,
) -> None:
    """A batch can release unused scratch space once the real token buckets are known."""
    if callback is None:
        return
    from hallucination_lab._batch import extract_schedule_max_recycles

    max_tokens = max((int(state.token_bucket) for state in prepared.state_statics.values()), default=0)
    callback(max_tokens, extract_schedule_max_recycles(resolved.effective))


def _precheck_declared_top_level_reads(target_op: str, inputs: Mapping[str, Any]) -> None:
    """Validate all declared top-level source input paths in lexicographic field-path order."""
    checks: list[tuple[str, Any, bool, bool, str]] = []
    if target_op == "run":
        if inputs.get("config_path") is not None:
            checks.append(("inputs.config_path", inputs["config_path"], False, False, "read.config"))
    elif target_op == "score":
        if inputs.get("candidate_path") is not None:
            checks.append(("inputs.candidate_path", inputs["candidate_path"], False, False, "read.candidate"))
        if inputs.get("config_path") is not None:
            checks.append(("inputs.config_path", inputs["config_path"], False, False, "read.config"))
    elif target_op in ("status", "checkpoint", "stop", "export"):
        if inputs.get("run_dir") is not None:
            checks.append(("inputs.run_dir", inputs["run_dir"], True, False, "read.run_dir"))
    elif target_op == "resume":
        if inputs.get("snapshot_ref") is not None:
            checks.append(("inputs.snapshot_ref", inputs["snapshot_ref"], False, True, "read.snapshot"))
        elif inputs.get("run_dir") is not None:
            checks.append(("inputs.run_dir", inputs["run_dir"], True, False, "read.run_dir"))
    elif target_op == "batch":
        if inputs.get("batch_config_path") is not None:
            checks.append(("inputs.batch_config_path", inputs["batch_config_path"], False, False, "read.batch_config"))
        if inputs.get("config_path") is not None:
            checks.append(("inputs.config_path", inputs["config_path"], False, False, "read.config"))

    for field_path, raw_path, expect_dir, allow_dir_or_file, phase in sorted(checks, key=lambda item: item[0]):
        check_path_readable(
            raw_path,
            field=field_path,
            expect_dir=expect_dir,
            allow_dir_or_file=allow_dir_or_file,
            phase=phase,
        )


def _collect_operation_input_usage_errors(
    target_op: str,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
    *,
    is_check: bool = False,
    extensions: ExtensionBindings | None = None,
    config_is_mapping: bool = True,
    overrides_is_mapping: bool = True,
    check_extensions_type: bool = True,
) -> list[tuple[str, Diagnostic]]:
    """Collect all request usage errors as ``(sort_key, Diagnostic)`` without raising."""
    # Unknown string keys sort by internal ``inputs.<k>`` while exposing safe display field ``inputs``.
    keyed_errs: list[tuple[str, Diagnostic]] = []
    errs: list[tuple[str, str]] = []

    allowed_keys = set(_ALLOWED_INPUT_KEYS[target_op])
    if is_check:
        allowed_keys.add("target_operation")
    has_non_str_key = False
    unknown_str_keys: list[str] = []
    for k in inputs.keys():
        if not isinstance(k, str):
            has_non_str_key = True
        elif k not in allowed_keys:
            unknown_str_keys.append(k)
    if has_non_str_key:
        # Parent inputs type error; never call repr()/str() on arbitrary non-string key objects.
        keyed_errs.append(("inputs", _make_usage_diag("inputs", "Request.inputs keys must be strings.")))
    for k in sorted(unknown_str_keys):
        keyed_errs.append((
            f"inputs.{k}",
            _make_usage_diag("inputs", f"Unsupported input field for operation {target_op!r}."),
        ))

    allows_cfg = target_op in ("run", "score", "batch")
    if not allows_cfg:
        if config_is_mapping and len(config) > 0:
            errs.append(("config", f"Field 'config' is not applicable to operation {target_op!r} and must be omitted."))
        if overrides_is_mapping and len(overrides) > 0:
            errs.append(("overrides", f"Field 'overrides' is not applicable to operation {target_op!r} and must be omitted."))

    if allows_cfg:
        raw_pt = inputs.get("precision_tier")
        if raw_pt is not None:
            if not isinstance(raw_pt, str) or raw_pt not in VALID_PRECISION_TIERS:
                errs.append((
                    "inputs.precision_tier",
                    f"inputs.precision_tier must be one of {sorted(VALID_PRECISION_TIERS)}.",
                ))
            elif overrides_is_mapping and "precision" in overrides:
                ov_p = overrides.get("precision")
                if not isinstance(ov_p, Mapping) or "tier" in ov_p:
                    errs.append((
                        "inputs.precision_tier",
                        "Conflicting precision tier specification: provide either inputs.precision_tier (--precision) or overrides precision.tier, not both.",
                    ))
        raw_impl = inputs.get("implementation")
        if raw_impl is not None:
            if not isinstance(raw_impl, str) or raw_impl not in VALID_IMPLEMENTATIONS:
                errs.append((
                    "inputs.implementation",
                    f"inputs.implementation must be one of {sorted(VALID_IMPLEMENTATIONS)}.",
                ))
            else:
                if overrides_is_mapping and "model" in overrides:
                    ov_m = overrides.get("model")
                    if not isinstance(ov_m, Mapping) or "implementation" in ov_m:
                        errs.append((
                            "inputs.implementation",
                            "Conflicting implementation specification: provide either inputs.implementation (--implementation) or overrides model.implementation, not both.",
                        ))
                if isinstance(raw_pt, str) and raw_pt in VALID_PRECISION_TIERS:
                    if tier_for_implementation(raw_impl) != raw_pt:
                        errs.append((
                            "inputs.implementation",
                            f"Conflicting inputs.precision_tier={raw_pt!r} and inputs.implementation={raw_impl!r}.",
                        ))
                elif overrides_is_mapping and isinstance(overrides.get("precision"), Mapping):
                    ov_tier = overrides["precision"].get("tier")
                    if isinstance(ov_tier, str) and ov_tier in VALID_PRECISION_TIERS and tier_for_implementation(raw_impl) != ov_tier:
                        errs.append((
                            "inputs.implementation",
                            f"Conflicting overrides precision.tier={ov_tier!r} and inputs.implementation={raw_impl!r}.",
                        ))
        raw_em = inputs.get("execution_mode")
        if raw_em is not None:
            if not isinstance(raw_em, str) or raw_em not in VALID_EXECUTION_MODES:
                errs.append((
                    "inputs.execution_mode",
                    f"inputs.execution_mode must be one of {sorted(VALID_EXECUTION_MODES)}.",
                ))
            elif overrides_is_mapping and "model" in overrides:
                ov_m = overrides.get("model")
                if not isinstance(ov_m, Mapping) or "execution_mode" in ov_m:
                    errs.append((
                        "inputs.execution_mode",
                        "Conflicting execution mode specification: provide either inputs.execution_mode (--execution-mode) or overrides model.execution_mode, not both.",
                    ))
        raw_cgp = inputs.get("cuda_grad_precision")
        if raw_cgp is not None:
            if not isinstance(raw_cgp, str) or raw_cgp not in VALID_CUDA_GRAD_PRECISIONS:
                errs.append((
                    "inputs.cuda_grad_precision",
                    f"inputs.cuda_grad_precision must be one of {sorted(VALID_CUDA_GRAD_PRECISIONS)}.",
                ))
            elif overrides_is_mapping and "model" in overrides:
                ov_m = overrides.get("model")
                if not isinstance(ov_m, Mapping) or "cuda_grad_precision" in ov_m:
                    errs.append((
                        "inputs.cuda_grad_precision",
                        "Conflicting CUDA grad precision specification: provide either inputs.cuda_grad_precision (--cuda-grad-precision) or overrides model.cuda_grad_precision, not both.",
                    ))

    if target_op in ("status", "checkpoint", "stop"):
        _check_path_arg_usage(inputs.get("run_dir"), "inputs.run_dir", errs)
    elif target_op == "export":
        _check_path_arg_usage(inputs.get("output_dir"), "inputs.output_dir", errs, allow_none=is_check)
        _check_path_arg_usage(inputs.get("run_dir"), "inputs.run_dir", errs)
        # Note: invalid format value is deliberately rejected in CONFIG stage (after READ).
    elif target_op == "run":
        if "base_dir" in inputs and inputs["base_dir"] is not None:
            _check_path_arg_usage(inputs["base_dir"], "inputs.base_dir", errs)
        if "config_path" in inputs and inputs["config_path"] is not None:
            _check_path_arg_usage(inputs["config_path"], "inputs.config_path", errs)
        _check_path_arg_usage(inputs.get("output_dir"), "inputs.output_dir", errs, allow_none=is_check)
        has_path = inputs.get("config_path") is not None
        if config_is_mapping:
            has_map = len(config) > 0
            if has_path and has_map:
                errs.append(("config", "Provide at most one base configuration source (config_path or config, not both)."))
            if not has_path and not has_map:
                errs.append(("config", "Operation 'run' requires either inputs.config_path or Request.config."))
    elif target_op == "score":
        if "base_dir" in inputs and inputs["base_dir"] is not None:
            _check_path_arg_usage(inputs["base_dir"], "inputs.base_dir", errs)
        has_cand = inputs.get("candidate") is not None
        has_cand_path = inputs.get("candidate_path") is not None
        if has_cand and has_cand_path:
            errs.append(("inputs.candidate", "Provide at most one of inputs.candidate or inputs.candidate_path."))
        if has_cand_path:
            _check_path_arg_usage(inputs["candidate_path"], "inputs.candidate_path", errs)
        if "config_path" in inputs and inputs["config_path"] is not None:
            _check_path_arg_usage(inputs["config_path"], "inputs.config_path", errs)
        has_path = inputs.get("config_path") is not None
        if config_is_mapping:
            has_map = len(config) > 0
            if has_path and has_map:
                errs.append(("config", "Provide at most one base configuration source (config_path or config, not both)."))
            if not has_path and not has_map:
                errs.append(("config", "Operation 'score' requires either inputs.config_path or Request.config."))
    elif target_op == "resume":
        _check_path_arg_usage(inputs.get("output_dir"), "inputs.output_dir", errs, allow_none=is_check)
        has_snap_ref = inputs.get("snapshot_ref") is not None
        has_run_dir = inputs.get("run_dir") is not None
        has_snap_id = inputs.get("snapshot_id") is not None
        if has_snap_ref and (has_run_dir or has_snap_id):
            errs.append((
                "inputs.snapshot_ref",
                "Provide either inputs.snapshot_ref OR (inputs.run_dir + inputs.snapshot_id), not both.",
            ))
        elif not has_snap_ref and not (has_run_dir and has_snap_id):
            errs.append((
                "inputs.snapshot_ref",
                "Operation 'resume' requires inputs.snapshot_ref or both inputs.run_dir and inputs.snapshot_id.",
            ))
        if has_snap_ref:
            _check_path_arg_usage(inputs["snapshot_ref"], "inputs.snapshot_ref", errs)
        if has_run_dir:
            _check_path_arg_usage(inputs["run_dir"], "inputs.run_dir", errs)
        if has_snap_id:
            sid = inputs.get("snapshot_id")
            if not isinstance(sid, str):
                errs.append(("inputs.snapshot_id", "inputs.snapshot_id must be a non-empty string."))
            else:
                _, sid_err = validate_path_value(sid)
                if sid_err == "empty":
                    errs.append(("inputs.snapshot_id", "inputs.snapshot_id must be a non-empty string."))
                elif sid_err == "nul":
                    errs.append(("inputs.snapshot_id", "inputs.snapshot_id must not contain NUL bytes."))
                elif sid_err is not None:
                    errs.append((
                        "inputs.snapshot_id",
                        "inputs.snapshot_id contains characters not representable as a filesystem path.",
                    ))
    elif target_op == "batch":
        if "base_dir" in inputs and inputs["base_dir"] is not None:
            _check_path_arg_usage(inputs["base_dir"], "inputs.base_dir", errs)
        if "batch_config_path" in inputs and inputs["batch_config_path"] is not None:
            _check_path_arg_usage(inputs["batch_config_path"], "inputs.batch_config_path", errs)
        if "config_path" in inputs and inputs["config_path"] is not None:
            _check_path_arg_usage(inputs["config_path"], "inputs.config_path", errs)
        _check_path_arg_usage(inputs.get("output_dir"), "inputs.output_dir", errs, allow_none=is_check)
        has_bpath = inputs.get("batch_config_path") is not None
        has_cpath = inputs.get("config_path") is not None
        has_seeds = inputs.get("seeds") is not None
        has_cmap = config_is_mapping and len(config) > 0
        raw_rm = inputs.get("resume_mode")
        if raw_rm is not None:
            if not isinstance(raw_rm, str) or raw_rm not in ("fresh", "auto", "skip_completed"):
                errs.append(("inputs.resume_mode", "inputs.resume_mode must be one of ['auto', 'fresh', 'skip_completed']."))
        for bflag in ("continue_on_error", "retry_failed"):
            bv = inputs.get(bflag)
            if bv is not None and not isinstance(bv, bool):
                if not (isinstance(bv, str) and bv.strip().lower() in ("true", "false", "1", "0", "yes", "no")):
                    errs.append((f"inputs.{bflag}", f"inputs.{bflag} must be a boolean ('true' or 'false')."))
        if has_bpath and has_cpath:
            errs.append(("inputs.batch_config_path", "Provide either inputs.batch_config_path or inputs.config_path, not both."))
        if has_bpath and has_cmap:
            errs.append(("config", "Provide either inputs.batch_config_path or Request.config, not both."))
        if has_cpath and has_cmap:
            errs.append(("config", "Provide at most one base configuration source (config_path or config, not both)."))
        if has_bpath and has_seeds:
            errs.append(("inputs.seeds", "inputs.seeds cannot be combined with inputs.batch_config_path."))
        if has_cpath and not has_seeds:
            errs.append(("inputs.seeds", "Using inputs.config_path with operation 'batch' requires inputs.seeds."))
        if has_seeds:
            from hallucination_lab._batch import parse_seeds_arg  # noqa: PLC0415

            try:
                parse_seeds_arg(inputs["seeds"], field="inputs.seeds")
            except HallucinationLabError as exc:
                errs.append((exc.diagnostic.field or "inputs.seeds", exc.diagnostic.message))
        for bm_key in ("loss_bindings", "eval_loss_bindings", "optimizer_bindings"):
            if inputs.get(bm_key) is not None:
                from hallucination_lab._batch import _normalize_cli_binding_map  # noqa: PLC0415

                try:
                    _normalize_cli_binding_map(inputs[bm_key], f"inputs.{bm_key}")
                except HallucinationLabError as exc:
                    errs.append((exc.diagnostic.field or f"inputs.{bm_key}", exc.diagnostic.message))
        is_resume_only = raw_rm in ("auto", "skip_completed") and not (has_bpath or has_cpath or has_cmap or has_seeds)
        if not is_resume_only and not has_bpath and not (has_cmap and ("tasks" in config or has_seeds)) and not (has_cpath and has_seeds):
            errs.append((
                "inputs",
                "Operation 'batch' requires inputs.batch_config_path, Request.config with 'tasks', "
                "(inputs.config_path / Request.config) + inputs.seeds, or existing batch output_dir with resume_mode='auto'|'skip_completed'.",
            ))

    _check_extension_declarations_usage(
        target_op,
        inputs,
        extensions,
        errs,
        check_extensions_type=check_extensions_type,
    )

    for fld, msg in errs:
        keyed_errs.append((fld, _make_usage_diag(fld, msg)))
    keyed_errs.sort(key=lambda item: (item[0], item[1].field or "", item[1].message))
    return keyed_errs


def collect_request_usage_errors(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    expected_operation: str | None = None,
) -> list[tuple[str, Diagnostic]]:
    """Return all request usage errors as sorted ``(sort_key, safe_diagnostic)`` without raising.

    Shared by execute and the CLI. Collects independent input errors without
    early-returning on unrelated container errors, never fabricates dependent errors for
    uninspectable containers (non-Request, non-Mapping inputs, invalid/mismatched operation,
    invalid check target_operation), never inspects/echoes keys or values inside ``request.config``
    or ``request.overrides``, performs no filesystem I/O, and imports no scientific libraries.
    """
    errs: list[tuple[str, Diagnostic]] = []
    if extensions is not None and not isinstance(extensions, ExtensionBindings):
        errs.append((
            "extensions",
            _make_usage_diag(
                "extensions",
                f"extensions must be ExtensionBindings or None, got {type(extensions).__name__}.",
            ),
        ))
    if not isinstance(request, Request):
        errs.append((
            "request",
            _make_usage_diag("request", f"Expected Request instance, got {type(request).__name__}."),
        ))
        errs.sort(key=lambda item: (item[0], item[1].field or "", item[1].message))
        return errs

    config_is_mapping = isinstance(request.config, Mapping)
    inputs_is_mapping = isinstance(request.inputs, Mapping)
    overrides_is_mapping = isinstance(request.overrides, Mapping)

    if not config_is_mapping:
        errs.append(("config", _make_usage_diag("config", "Request.config must be a Mapping.")))
    if not inputs_is_mapping:
        errs.append(("inputs", _make_usage_diag("inputs", "Request.inputs must be a Mapping.")))

    op = request.operation
    op_usable = True
    if not isinstance(op, str) or op not in VALID_OPERATION_SET:
        op_usable = False
        errs.append(("operation", _make_usage_diag("operation", "Unsupported or invalid operation name.")))
    elif expected_operation is not None and op != expected_operation:
        op_usable = False
        errs.append((
            "operation",
            _make_usage_diag(
                "operation",
                f"Request.operation {op!r} does not match entrypoint {expected_operation!r}.",
            ),
        ))

    if not overrides_is_mapping:
        errs.append(("overrides", _make_usage_diag("overrides", "Request.overrides must be a Mapping.")))

    if op_usable:
        if inputs_is_mapping:
            if op == "check":
                target_op = request.inputs.get("target_operation")
                if not isinstance(target_op, str) or target_op not in _CHECK_TARGETS:
                    if any(not isinstance(k, str) for k in request.inputs.keys()):
                        errs.append(("inputs", _make_usage_diag("inputs", "Request.inputs keys must be strings.")))
                    errs.append((
                        "inputs.target_operation",
                        _make_usage_diag(
                            "inputs.target_operation",
                            f"check requires inputs.target_operation in {sorted(_CHECK_TARGETS)}.",
                        ),
                    ))
                else:
                    errs.extend(
                        _collect_operation_input_usage_errors(
                            target_op,
                            request.inputs,
                            request.config if config_is_mapping else {},
                            request.overrides if overrides_is_mapping else {},
                            is_check=True,
                            extensions=extensions,
                            config_is_mapping=config_is_mapping,
                            overrides_is_mapping=overrides_is_mapping,
                            check_extensions_type=False,
                        )
                    )
            else:
                errs.extend(
                    _collect_operation_input_usage_errors(
                        op,
                        request.inputs,
                        request.config if config_is_mapping else {},
                        request.overrides if overrides_is_mapping else {},
                        is_check=False,
                        extensions=extensions,
                        config_is_mapping=config_is_mapping,
                        overrides_is_mapping=overrides_is_mapping,
                        check_extensions_type=False,
                    )
                )
        elif op not in ("run", "score", "check", "batch"):
            if config_is_mapping and len(request.config) > 0:
                errs.append((
                    "config",
                    _make_usage_diag(
                        "config",
                        f"Field 'config' is not applicable to operation {op!r} and must be omitted.",
                    ),
                ))
            if overrides_is_mapping and len(request.overrides) > 0:
                errs.append((
                    "overrides",
                    _make_usage_diag(
                        "overrides",
                        f"Field 'overrides' is not applicable to operation {op!r} and must be omitted.",
                    ),
                ))
    elif inputs_is_mapping:
        if any(not isinstance(k, str) for k in request.inputs.keys()):
            errs.append(("inputs", _make_usage_diag("inputs", "Request.inputs keys must be strings.")))

    errs.sort(key=lambda item: (item[0], item[1].field or "", item[1].message))
    return errs


def _validate_request_stage1(
    request: Any,
    *,
    expected_operation: str | None = None,
    extensions: ExtensionBindings | None = None,
) -> tuple[str, Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    """Enforce unified request usage validation via ``collect_request_usage_errors``."""
    errs = collect_request_usage_errors(
        request,
        extensions=extensions,
        expected_operation=expected_operation,
    )
    if errs:
        raise HallucinationLabError(errs[0][1])
    assert isinstance(request, Request)
    return request.operation, request.inputs, request.config, request.overrides


def _wrap_receipt_error(
    *,
    operation: str,
    request_id: str,
    exc: BaseException,
    run_id: str | None = None,
    run_status: RunStatus | None = None,
) -> HallucinationLabError:
    """Attach a sanitized structured error Receipt (preserving private __cause__ on Python raise)."""
    safe_op = operation if (isinstance(operation, str) and operation in VALID_OPERATION_SET) else "execute"
    if isinstance(exc, HallucinationLabError):
        trusted = is_trusted_exception(exc)
        eff_run_id = run_id
        if eff_run_id is None and trusted:
            if exc.receipt is not None and isinstance(exc.receipt.run_id, str) and exc.receipt.run_id:
                eff_run_id = exc.receipt.run_id
            elif isinstance(exc.diagnostic.related_ids.get("run_id"), str):
                eff_run_id = exc.diagnostic.related_ids.get("run_id")
        safe_diag = sanitize_public_diagnostic(
            exc.diagnostic,
            source_trusted=trusted,
            default_phase=f"api.{safe_op}",
            field_projector=safe_schema_location,
            known_run_id=eff_run_id,
        )
        eff_run_status = run_status
        if eff_run_status is None and trusted and exc.receipt is not None:
            eff_run_status = exc.receipt.run_status
        err_receipt = Receipt(
            version=SCHEMA_VERSION,
            operation=safe_op,
            request_id=request_id,
            run_id=eff_run_id,
            request_status=RequestStatus.FAILED,
            run_status=eff_run_status,
            payload=None,
            error=safe_diag,
        )
        wrapped = HallucinationLabError(safe_diag, receipt=err_receipt)
        wrapped._hl_sanitized = True  # type: ignore[attr-defined]
        return wrapped

    diag = Diagnostic(
        code=ErrorCode.INTERNAL,
        phase=f"api.{safe_op}",
        field=None,
        impact="Unexpected internal error prevented completing the request.",
        message=f"Unexpected internal failure: {type(exc).__name__}.",
        related_ids={} if run_id is None else {"run_id": run_id},
    )
    err_receipt = Receipt(
        version=SCHEMA_VERSION,
        operation=safe_op,
        request_id=request_id,
        run_id=run_id,
        request_status=RequestStatus.FAILED,
        run_status=run_status,
        payload=None,
        error=diag,
    )
    wrapped = HallucinationLabError(diag, receipt=err_receipt)
    wrapped._hl_sanitized = True  # type: ignore[attr-defined]
    return wrapped


# ---------------------------------------------------------------------------
# Adapter validation/loading, config reconstruction & status sanitization
# ---------------------------------------------------------------------------

def _resolve_model_impl_and_cgp(
    resolved_config: ResolvedConfig,
    *,
    from_saved_snapshot: bool = False,
) -> tuple[str, str | None]:
    """Resolve (implementation, cuda_grad_precision) preserving legacy saved snapshot semantics."""
    model_cfg = resolved_config.effective["model"]
    fallback_impl = (
        legacy_default_implementation_for_tier(resolved_config.precision_policy.tier)
        if from_saved_snapshot
        else default_implementation_for_tier(resolved_config.precision_policy.tier)
    )
    impl = str(model_cfg.get("implementation") or fallback_impl)
    if impl not in CUDA_IMPLEMENTATIONS:
        return impl, None
    raw_cgp = model_cfg.get("cuda_grad_precision")
    if raw_cgp is None and from_saved_snapshot:
        # Older snapshots omitted or nulled cuda_grad_precision to mean BF16.
        return impl, LEGACY_DEFAULT_CUDA_GRAD_PRECISION
    return impl, (None if raw_cgp is None else str(raw_cgp))


def _load_or_validate_adapter(
    *,
    resolved_config: ResolvedConfig,
    adapter: AF3AdapterProtocol | None,
    load_weights: bool,
    phase: str = "precision",
    check_msa_sampling_match: bool = True,
    precheck_problem_reads: bool = False,
    from_saved_snapshot: bool = False,
) -> AF3AdapterProtocol | None:
    """Validate injected adapter PrecisionPolicy/MSA strategy (CONTRACT) or default AF3 READ (weights/problem) -> CONFIG (weights/precision) & load."""
    model_cfg = resolved_config.effective["model"]
    cfg_msa_sampling = str(model_cfg.get("msa_sampling", _schema_default("model.msa_sampling")))
    cfg_num_msa = int(model_cfg["num_msa"])
    cfg_compute_backend = str(model_cfg.get("compute_backend", "native"))
    cfg_execution_mode = str(model_cfg.get("execution_mode", _schema_default("model.execution_mode")))
    cfg_implementation, cfg_cuda_grad_precision = _resolve_model_impl_and_cgp(
        resolved_config, from_saved_snapshot=from_saved_snapshot
    )
    if adapter is not None:
        from hallucination_lab.core.loss import (  # noqa: PLC0415
            validate_adapter_compute_backend,
            validate_adapter_cuda_grad_precision,
            validate_adapter_execution_mode,
            validate_adapter_implementation,
            validate_adapter_msa_config,
            validate_adapter_precision_policy,
        )

        validate_adapter_precision_policy(
            adapter,
            resolved_config.precision_policy,
            phase=phase,
        )
        validate_adapter_msa_config(
            adapter,
            expected_msa_sampling=cfg_msa_sampling,  # type: ignore[arg-type]
            expected_num_msa=cfg_num_msa,
            phase=phase,
            check_match=check_msa_sampling_match,
        )
        validate_adapter_compute_backend(
            adapter,
            expected_compute_backend=cfg_compute_backend,  # type: ignore[arg-type]
            phase=phase,
            check_match=check_msa_sampling_match,
        )
        validate_adapter_execution_mode(
            adapter,
            expected_execution_mode=cfg_execution_mode,  # type: ignore[arg-type]
            phase=phase,
            check_match=check_msa_sampling_match,
        )
        validate_adapter_implementation(
            adapter,
            expected_implementation=cfg_implementation,  # type: ignore[arg-type]
            phase=phase,
            check_match=check_msa_sampling_match,
        )
        validate_adapter_cuda_grad_precision(
            adapter,
            expected_implementation=cfg_implementation,  # type: ignore[arg-type]
            expected_cuda_grad_precision=cfg_cuda_grad_precision,
            phase=phase,
            check_match=check_msa_sampling_match,
        )
        return adapter
    wpath = model_cfg.get("weights_path")
    # Error order: READ (model.weights_path < problem.*) before CONFIG (model.weights_path None < precision.*)
    if wpath is not None:
        check_path_readable(wpath, field="model.weights_path", allow_dir_or_file=True, phase="read.weights")
    if precheck_problem_reads:
        _precheck_problem_external_reads(resolved_config.effective)
    if wpath is None:
        raise _config_err(
            "model.weights_path",
            "Official AF3 weights_path is required when no adapter instance is provided.",
            phase="config.merged",
        )
    _validate_default_af3_precision_policy(
        resolved_config.precision_policy,
        phase="config.merged",
    )
    if not load_weights:
        return None
    configure_deterministic_xla_flags()
    from hallucination_lab.core.af3_adapter import AF3Adapter  # noqa: PLC0415

    fast_cuda_disable_reason: str | None = None
    if cfg_implementation in CUDA_IMPLEMENTATIONS and cfg_compute_backend == "pr2_m2":

        fast_cuda_disable_reason = find_fast_cuda_config_incompatibility(resolved_config.effective)

    cfg_explicit_tier = (
        resolved_config.sources.get("precision.tier", "default") in ("config", "override")
    )
    cfg_explicit_impl = (
        resolved_config.sources.get("model.implementation", "default") in ("config", "override")
    )
    return AF3Adapter.from_weights(
        wpath,
        resolved_config.precision_policy,
        model_name=model_cfg.get("model_name"),
        num_msa=cfg_num_msa,
        msa_sampling=cfg_msa_sampling,  # type: ignore[arg-type]
        remat_pairformer=bool(model_cfg["remat_pairformer"]),
        remat_recycle=bool(model_cfg["remat_recycle"]),
        compute_backend=cfg_compute_backend,  # type: ignore[arg-type]
        execution_mode=cfg_execution_mode,  # type: ignore[arg-type]
        implementation=cfg_implementation,  # type: ignore[arg-type]
        cuda_grad_precision=cfg_cuda_grad_precision,
        fast_cuda_disable_reason=fast_cuda_disable_reason,
        _explicit_precision_tier=cfg_explicit_tier,
        _explicit_implementation=cfg_explicit_impl,
    )


def _reconstruct_resolved_config_from_doc(doc: Mapping[str, Any]) -> ResolvedConfig:
    try:
        if not isinstance(doc, Mapping):
            raise TypeError("resolved_config doc must be a mapping")
        raw_ver = doc.get("version")
        if type(raw_ver) is not int or raw_ver != SCHEMA_VERSION:
            raise ValueError("invalid resolved_config version")
        effective = doc["effective"]
        if not isinstance(effective, Mapping):
            raise TypeError("effective must be a mapping")
        raw = doc.get("raw", {})
        sources = doc.get("sources", {})
        if not isinstance(raw, Mapping) or not isinstance(sources, Mapping):
            raise TypeError("raw/sources must be mappings")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in sources.items()):
            raise TypeError("sources must map str -> str")
        raw_cfg_dig = doc["config_digest"]
        if not isinstance(raw_cfg_dig, str) or not raw_cfg_dig.strip():
            raise ValueError("invalid config_digest")
        prec_raw = effective["precision"]
        if not isinstance(prec_raw, Mapping):
            raise TypeError("precision must be a mapping")
        if "version" in prec_raw and (type(prec_raw["version"]) is not int or prec_raw["version"] != SCHEMA_VERSION):
            raise ValueError("invalid precision version")
        prec_dict = dict(prec_raw)
        prec_dict.pop("policy_digest", None)
        prec_dict.pop("version", None)
        precision_policy = PrecisionPolicy(**prec_dict)
        resolved = ResolvedConfig(
            raw=freeze_json_value(raw),
            effective=freeze_json_value(effective),
            sources=MappingProxyType({k: v for k, v in sources.items()}),
            precision_policy=precision_policy,
            config_digest=raw_cfg_dig,
            version=raw_ver,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise _integrity_err(
            "config/resolved_config.json",
            f"Corrupt resolved_config.json in parent run: {type(exc).__name__}.",
            phase="resume.integrity",
        ) from exc
    expected_dig = sha256_canonical_json(resolved.effective)
    if expected_dig != resolved.config_digest:
        raise _integrity_err(
            "config/resolved_config.json",
            "Parent resolved_config.json digest mismatch.",
            phase="resume.integrity",
        )
    return resolved


def _policy_requires_x64(policy: PrecisionPolicy) -> bool:
    return "float64" in (
        policy.param_dtype,
        policy.model_weights_storage_dtype,
        policy.model_compute_dtype,
        policy.output_dtype,
        policy.loss_dtype,
    )


@contextlib.contextmanager
def _precision_x64_context(policy: PrecisionPolicy) -> Iterator[None]:
    """Enable JAX x64 strictly for the duration of an explicitly configured float64 operation."""
    if not _policy_requires_x64(policy):
        yield
        return
    configure_deterministic_xla_flags()
    import jax  # noqa: PLC0415

    with jax.enable_x64(True):
        yield


def _require_manifest_bool(
    manifest: Mapping[str, Any],
    key: str,
    *,
    default: bool | None = None,
    phase: str = "api.integrity",
) -> bool:
    if key not in manifest:
        if default is not None:
            return default
        raise _integrity_err(key, f"Manifest is missing required boolean field {key!r}.", phase=phase)
    val = manifest[key]
    if not isinstance(val, bool):
        raise _integrity_err(key, f"Manifest field {key!r} must be a boolean.", phase=phase)
    return val


def _require_manifest_int(
    manifest: Mapping[str, Any],
    key: str,
    *,
    allow_none: bool = False,
    default: int | None = None,
    phase: str = "api.integrity",
) -> int | None:
    if key not in manifest:
        if allow_none or default is not None:
            return default
        raise _integrity_err(key, f"Manifest is missing required integer field {key!r}.", phase=phase)
    val = manifest[key]
    if val is None and allow_none:
        return None
    if type(val) is not int:
        raise _integrity_err(key, f"Manifest field {key!r} must be an integer.", phase=phase)
    return val


def _load_verified_status_state(run_dir: Any, *, field: str = "inputs.run_dir") -> LoadedRunState:
    """Strictly read-only status inspection verifying semantic & indexed artifact integrity."""
    loaded = load_run_state(run_dir, verify_artifacts=True, field=field)
    is_exportable = _require_manifest_bool(loaded.manifest, "exportable", default=False)
    if loaded.run_status == RunStatus.COMPLETED or is_exportable:
        verify_exportable_run(
            run_dir=loaded.run_dir,
            manifest=loaded.manifest,
            export_format="json",
        )
    return loaded


_ALLOWED_STOP_REASONS: frozenset[str] = frozenset({
    "user_stop_request",
    "stop_requested",
    "stop_requested_before_first_commit",
    "hook_requested_stop",
    "signal",
    "stopped_early",
})

_ALLOWED_CONTROL_REASON_CODES: frozenset[str] = frozenset({
    "run_completed_before_control",
    "run_stopped_before_control",
    "run_interrupted_before_control",
    "run_failed_before_control",
    "no_confirmed_commit_before_stop",
    "run_stopped_before_checkpoint",
    "already_terminal",
    "duplicate_request",
    "settled",
})

_ALLOWED_NON_RESUMABLE_REASONS: frozenset[str] = frozenset({
    "opt_loss is an in-process-only instance without a cross-process locator.",
    "eval_loss is an in-process-only instance without a cross-process locator.",
    "optimizer is an in-process-only instance without a cross-process locator.",
    "opt_loss uses an in-process-only reference without a cross-process locator.",
    "eval_loss uses an in-process-only reference without a cross-process locator.",
    "optimizer uses an in-process-only reference without a cross-process locator.",
})

_ALLOWED_RESULTS_STATUS_NOTES: frozenset[str] = frozenset({
    "Run in progress; no terminal results published yet.",
    "Run completed with verified final and best results.",
    "Run stopped early with verified final and best results.",
    "Run stopped early with no completed commits; final and best are null.",
    "Run stopped early with completed commits but no comparable best; best is null.",
    "Run abnormally interrupted; preserved snapshots remain inspectable but no final results published.",
    "Run failed; preserved confirmed history remains inspectable but no final results published.",
})


def _safe_results_status_note(m: Mapping[str, Any], run_status: RunStatus) -> str | None:
    raw = m.get("results_status_note")
    if raw is None:
        return None
    if isinstance(raw, str) and raw in _ALLOWED_RESULTS_STATUS_NOTES:
        return raw
    if run_status == RunStatus.RUNNING:
        return "Run in progress; no terminal results published yet."
    if run_status == RunStatus.COMPLETED:
        return "Run completed with verified final and best results."
    if run_status == RunStatus.STOPPED:
        if m.get("final_result") is None:
            return "Run stopped early with no completed commits; final and best are null."
        if m.get("best_result") is None:
            return "Run stopped early with completed commits but no comparable best; best is null."
        return "Run stopped early with verified final and best results."
    if run_status == RunStatus.INTERRUPTED:
        return "Run abnormally interrupted; preserved snapshots remain inspectable but no final results published."
    return "Run failed; preserved confirmed history remains inspectable but no final results published."


def _sanitize_control_requests_for_status(raw_reqs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for rec in raw_reqs:
        d = _thaw_api(rec)
        if isinstance(d, dict) and "reason" in d and d["reason"] is not None:
            if not isinstance(d["reason"], str) or d["reason"] not in _ALLOWED_CONTROL_REASON_CODES:
                d["reason"] = "settled"
        sanitized.append(d)
    return sanitized


def _loaded_run_to_status_payload(loaded: LoadedRunState) -> dict[str, Any]:
    m = loaded.manifest
    artifacts = m.get("artifacts") if isinstance(m.get("artifacts"), Mapping) else {}
    snaps = list(artifacts.get("snapshots", [])) if isinstance(artifacts.get("snapshots"), Sequence) else []
    known_snap_ids = frozenset(
        str(s["snapshot_id"]) for s in snaps if isinstance(s, Mapping) and isinstance(s.get("snapshot_id"), str)
    )
    known_ctl_ids = frozenset(
        str(r["request_id"]) for r in loaded.control_requests if isinstance(r, Mapping) and isinstance(r.get("request_id"), str)
    )
    raw_stop_reason = m.get("stop_reason")
    if raw_stop_reason is None:
        safe_stop_reason: str | None = None
    elif isinstance(raw_stop_reason, str) and raw_stop_reason in _ALLOWED_STOP_REASONS:
        safe_stop_reason = raw_stop_reason
    else:
        safe_stop_reason = "stopped_early"

    raw_nrr = m.get("non_resumable_reasons", [])
    safe_nrr: list[str] = []
    if isinstance(raw_nrr, Sequence) and not isinstance(raw_nrr, (str, bytes)):
        for item in raw_nrr:
            if isinstance(item, str) and item in _ALLOWED_NON_RESUMABLE_REASONS:
                safe_nrr.append(item)
            else:
                safe_nrr.append("Run uses non-locatable in-process extension(s).")

    safe_diag = sanitize_status_diagnostic_dict(
        m.get("diagnostic"),
        known_run_id=loaded.run_id,
        known_snapshot_ids=known_snap_ids,
        known_manifest_sha256=loaded.manifest_sha256,
        known_control_request_ids=known_ctl_ids,
        field_projector=safe_schema_location,
    )
    return {
        "run_id": loaded.run_id,
        "run_dir": str(loaded.run_dir),
        "revision": loaded.revision,
        "manifest_sha256": loaded.manifest_sha256,
        "run_status": loaded.run_status.value,
        "is_terminal": loaded.is_terminal,
        "liveness": loaded.liveness,
        "owner_alive": loaded.owner_alive,
        "stopped_early": _require_manifest_bool(m, "stopped_early", default=False),
        "stop_reason": safe_stop_reason,
        "parent_ref": _thaw_api(m.get("parent_ref")),
        "config_digest": str(m.get("config_digest", "")),
        "eval_protocol_digest": str(m.get("eval_protocol_digest", "")),
        "resumable": _require_manifest_bool(m, "resumable", default=False),
        "non_resumable_reasons": safe_nrr,
        "latest_commit_seq": _require_manifest_int(m, "latest_commit_seq", allow_none=True),
        "num_commits": _require_manifest_int(m, "num_commits", default=0),
        "num_opt_steps": _require_manifest_int(m, "num_opt_steps", default=0),
        "final": _thaw_api(m.get("final_result")),
        "best": _thaw_api(m.get("best_result")),
        "results_status_note": _safe_results_status_note(m, loaded.run_status),
        "exportable": _require_manifest_bool(m, "exportable", default=False),
        "snapshots": [_thaw_api(s) for s in snaps],
        "control_requests": _sanitize_control_requests_for_status(loaded.control_requests),
        "diagnostic": safe_diag,
    }


def _check_export_readonly(
    *,
    run_dir: Path,
    export_format: Any,
    output_dir: Path | None,
) -> tuple[dict[str, Any], bool]:
    """Strictly read-only preflight validation of an export request (performs no writes)."""
    check_path_readable(run_dir, field="inputs.run_dir", expect_dir=True, phase="read.run_dir")
    fmt = validate_export_format(export_format, field="format")
    loaded = load_run_state(run_dir, verify_artifacts=False, field="inputs.run_dir")
    verify_exportable_run(
        run_dir=loaded.run_dir,
        manifest=loaded.manifest,
        export_format=fmt,
    )
    verify_manifest_artifacts(loaded.run_dir, loaded.manifest, phase="export.integrity")
    dest_checked = False
    if output_dir is not None:
        precheck_new_destination_readonly(
            output_dir,
            field="inputs.output_dir",
            forbidden_source_dirs=(loaded.run_dir,),
        )
        dest_checked = True
    summary = _loaded_run_to_status_payload(loaded)
    summary["export_format"] = fmt
    return summary, dest_checked



# ---------------------------------------------------------------------------
# Shared receipt & preparation pipelines (used by check, score, run, resume)
# ---------------------------------------------------------------------------

def _make_receipt(
    *,
    operation: str,
    request_id: str,
    payload: Mapping[str, Any],
    run_id: str | None = None,
    run_status: RunStatus | None = None,
    request_status: RequestStatus = RequestStatus.DONE,
) -> Receipt:
    return Receipt(
        version=SCHEMA_VERSION,
        operation=operation,
        request_id=request_id,
        run_id=run_id,
        request_status=request_status,
        run_status=run_status,
        payload=freeze_json_value(payload),
        error=None,
    )


def _safe_close_owned_adapter(adapter_obj: Any, *, caller_supplied: bool) -> None:
    if caller_supplied or adapter_obj is None:
        return
    close_fn = getattr(adapter_obj, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _infer_error_run_status(exc: BaseException) -> RunStatus | None:
    """Infer truthful run_status on failure from trusted error receipts or committed manifest status."""
    if not isinstance(exc, HallucinationLabError):
        return None
    if exc.receipt is not None and exc.receipt.run_status is not None:
        return exc.receipt.run_status
    committed_raw = exc.diagnostic.related_ids.get("committed_run_status")
    if isinstance(committed_raw, str) and committed_raw:
        try:
            return RunStatus(committed_raw)
        except ValueError:
            pass
    return None


def _build_check_resolved_summary(
    resolved: ResolvedConfig,
    prepared: PreparedProblem,
) -> dict[str, Any]:
    """Shared config/problem/execution summary fields for ``check`` on run, score, and resume."""
    return {
        "resolved_config": {
            "version": resolved.version,
            "config_digest": resolved.config_digest,
            "effective": _thaw_api(resolved.effective),
            "sources": dict(sorted(resolved.sources.items())),
        },
        "problem_summary": {
            "problem_digest": prepared.problem_digest,
            "space_digest": prepared.design_space.space_digest,
            "alphabet_digest": prepared.design_space.alphabet_digest,
            "state_ids": list(sorted(prepared.state_statics.keys())),
            "design_vars": dict(sorted(prepared.design_space.vars.items())),
            "msa_sampling": str(
                resolved.effective["model"].get("msa_sampling", _schema_default("model.msa_sampling"))
            ),
            "msa_selection_digests": extract_msa_selection_digests(prepared),
        },
        "execution_preview": build_execution_backend_preview(resolved.effective),
    }


def _build_check_run_summary_payload(
    target_op: str,
    run_summary: dict[str, Any],
    *,
    resumable: bool | None = None,
    non_resumable_reasons: Sequence[str] | None = None,
    destination_checked: bool = False,
) -> dict[str, Any]:
    """Shared payload skeleton for ``check`` targeting status/checkpoint/stop/export."""
    return {
        "ok": True,
        "target_operation": target_op,
        "resolved_config": None,
        "problem_summary": None,
        "eval_protocol_digest": run_summary["eval_protocol_digest"],
        "schedule_summary": None,
        "extensions": None,
        "resumable": run_summary["resumable"] if resumable is None else resumable,
        "non_resumable_reasons": (
            run_summary["non_resumable_reasons"]
            if non_resumable_reasons is None
            else list(non_resumable_reasons)
        ),
        "destination_checked": destination_checked,
        "run_summary": run_summary,
    }


def _prepare_run_components(
    *,
    resolved: ResolvedConfig,
    inputs: Mapping[str, Any],
    extensions: ExtensionBindings | None,
    adapter: AF3AdapterProtocol | None,
    phase: str,
) -> tuple[
    PreparedProblem,
    dict[str, Any],
    dict[str, bytes],
    LossProtocol,
    LossProtocol,
    OptimizerProtocol,
    dict[str, ExtensionIdentity],
    bool,
    tuple[str, ...],
    EvalProtocol,
    ScheduleProtocol,
    dict[str, Any],
]:
    """Shared read-only preparation pipeline for ``check(run)`` and ``run()``.

    Caller is responsible for entering ``_precision_x64_context(resolved.precision_policy)``
    (and ``configure_deterministic_xla_flags()`` for execution paths).
    """
    from hallucination_lab.core.inputs import prepare_problem  # noqa: PLC0415

    prob_spec, prob_doc, input_blobs = _build_problem_input_spec(
        resolved.effective,
        precision_policy=resolved.precision_policy,
        allow_zero_design_vars=False,
    )
    if adapter is not None:
        _load_or_validate_adapter(
            resolved_config=resolved, adapter=adapter, load_weights=False, phase=phase
        )
    prepared = prepare_problem(prob_spec)
    _validate_prepared_init_vars_finite(prepared, phase="config.inputs", code=ErrorCode.CONFIG)
    prob_doc["problem_digest"] = prepared.problem_digest

    opt_loss_fn, eval_loss_fn, optimizer, ext_ids, resumable, non_resumable_reasons = _resolve_extensions(
        effective_cfg=resolved.effective,
        inputs=inputs,
        bindings=extensions,
        need_opt_loss=True,
        need_optimizer=True,
        require_cross_process_locatable=False,
    )
    assert opt_loss_fn is not None and optimizer is not None
    eval_protocol = _build_eval_protocol_from_cfg(resolved, eval_loss_fn)
    schedule, sched_doc = _build_schedule(
        resolved.effective,
        precision_policy=resolved.precision_policy,
    )
    _validate_schedule_rep_constraints(schedule, prepared)
    return (
        prepared,
        prob_doc,
        input_blobs,
        opt_loss_fn,
        eval_loss_fn,
        optimizer,
        ext_ids,
        resumable,
        non_resumable_reasons,
        eval_protocol,
        schedule,
        sched_doc,
    )


def _validate_score_inputs_and_contracts(
    *,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
    extensions: ExtensionBindings | None,
    adapter: AF3AdapterProtocol | None,
    request_version: Any = SCHEMA_VERSION,
    precheck_reads: bool = True,
) -> tuple[
    ResolvedConfig,
    PreparedProblem,
    DiscreteCandidate,
    LossProtocol,
    dict[str, ExtensionIdentity],
    EvalProtocol,
]:
    """Shared read-only validation pipeline for both ``check(score)`` and ``score()``.

    Enforces error order: READ (candidate_path/config_path) -> CONFIG
    (decode -> syntax -> version -> container/path structure) -> READ (default
    weights & problem external files) -> CONFIG (base -> overrides -> merged &
    candidate structure) -> CONTRACT (problem -> candidate bind -> extensions).
    """
    if precheck_reads:
        _precheck_declared_top_level_reads("score", inputs)

    cand_path = inputs.get("candidate_path")
    cand_raw = inputs.get("candidate")
    if cand_path is not None:
        cand_raw = _decode_and_parse_candidate_file(
            cand_path,
            config_path=inputs.get("config_path"),
        )

    parsed_candidate_box: list[ValidatedCandidateInput | None] = [None]
    eff_overrides = _merge_request_tier_and_mode_overrides(inputs, overrides)
    try:
        resolved = resolve_config(
            config_path=inputs.get("config_path"),
            config=config if inputs.get("config_path") is None else None,
            overrides=eff_overrides,
            base_dir=inputs.get("base_dir"),
            operation="score",
            request_version=request_version,
            _pre_merged_read_hook=_make_pre_merged_read_hook(check_weights_path=adapter is None),
            _extra_merged_check_hook=_make_extra_merged_check_hook(
                require_default_af3=adapter is None,
                candidate_raw=cand_raw,
                validate_candidate=True,
                parsed_candidate_out=parsed_candidate_box,
            ),
        )
    except HallucinationLabError as exc:
        if exc.diagnostic.code == ErrorCode.CONFIG and exc.diagnostic.phase in (
            "config.base",
            "config.overrides",
            "config.merged",
            "config.candidate",
            "config",
        ):
            validate_candidate_version_contract(cand_raw)
        raise
    parsed_candidate = parsed_candidate_box[0]

    if adapter is None:
        _load_or_validate_adapter(
            resolved_config=resolved,
            adapter=None,
            load_weights=False,
            phase="api.score",
            precheck_problem_reads=True,
        )

    with _precision_x64_context(resolved.precision_policy):
        from hallucination_lab.core.inputs import prepare_problem  # noqa: PLC0415

        prob_spec, _prob_doc, _blobs = _build_problem_input_spec(
            resolved.effective,
            precision_policy=resolved.precision_policy,
            allow_zero_design_vars=True,
        )
        if adapter is not None:
            _load_or_validate_adapter(
                resolved_config=resolved, adapter=adapter, load_weights=False, phase="api.score"
            )
        prepared = prepare_problem(prob_spec)
        _validate_prepared_init_vars_finite(prepared, phase="config.inputs", code=ErrorCode.CONFIG)
        candidate = _bind_candidate_to_problem(
            parsed_candidate=parsed_candidate,
            prepared=prepared,
            required=True,
        )
        assert candidate is not None

        _opt_loss, eval_loss_fn, _opt, ext_ids, _resumable, _reasons = _resolve_extensions(
            effective_cfg=resolved.effective,
            inputs=inputs,
            bindings=extensions,
            need_opt_loss=False,
            need_optimizer=False,
            require_cross_process_locatable=False,
        )
        eval_protocol = _build_eval_protocol_from_cfg(resolved, eval_loss_fn)
    return resolved, prepared, candidate, eval_loss_fn, ext_ids, eval_protocol


def _verify_saved_snapshot_extensions_locatable(saved_compat: Mapping[str, Any]) -> None:
    """Reject snapshots whose recorded extensions are malformed or not cross-process locatable."""
    saved_exts = saved_compat.get("extensions")
    if not isinstance(saved_exts, Mapping):
        return
    allowed_ext_roles = ("eval_loss", "opt_loss", "optimizer")
    allowed_ext_role_set = frozenset(allowed_ext_roles)
    for raw_role in saved_exts.keys():
        if not isinstance(raw_role, str) or raw_role not in allowed_ext_role_set:
            raise _integrity_err(
                "snapshot.compatibility.extensions",
                "Snapshot compatibility contains an unrecognized extension role.",
                phase="resume.integrity",
            )
    for role in allowed_ext_roles:
        if role not in saved_exts:
            continue
        se = saved_exts[role]
        if not isinstance(se, Mapping):
            raise _integrity_err(
                f"snapshot.compatibility.extensions.{role}",
                f"Malformed snapshot extension metadata for {role!r}.",
                phase="resume.integrity",
            )
        se_loc = se.get("locator")
        se_is_main = isinstance(se_loc, str) and (
            se_loc.split(":", 1)[0] == "__main__" or se_loc.split(":", 1)[0].startswith("__main__.")
        )
        if se.get("cross_process_locatable") is not True or se_is_main:
            raise _contract_err(
                f"snapshot.compatibility.extensions.{role}",
                f"Snapshot extension {role!r} is not cross-process locatable and cannot be resumed.",
                phase="resume.contract",
            )


def _build_saved_model_probe(
    resolved: ResolvedConfig,
    saved_compat: Mapping[str, Any],
) -> Any:
    """Build a lightweight adapter identity probe from saved snapshot metadata without loading weights."""
    saved_model = saved_compat.get("model", {}) if isinstance(saved_compat, Mapping) else {}
    s_md = saved_model.get("model_digest")
    s_wd = saved_model.get("weights_digest")
    if not isinstance(s_md, str) or not s_md.strip():
        raise _integrity_err(
            "snapshot.compatibility.model.model_digest",
            "Snapshot is missing non-empty model_digest.",
        )
    if not isinstance(s_wd, str) or not s_wd.strip():
        raise _integrity_err(
            "snapshot.compatibility.model.weights_digest",
            "Snapshot is missing non-empty weights_digest.",
        )

    model_eff = resolved.effective["model"]
    probe_exec_mode = str(model_eff.get("execution_mode", _schema_default("model.execution_mode")))
    probe_cb = str(model_eff.get("compute_backend", "native"))
    probe_impl, probe_cgp = _resolve_model_impl_and_cgp(resolved, from_saved_snapshot=True)
    probe_fast_cuda_info: dict[str, Any] | None = None
    if probe_impl in CUDA_IMPLEMENTATIONS and probe_cb == "pr2_m2":
        from hallucination_lab.core.cuda_runtime import (  # noqa: PLC0415
            build_fast_cuda_policy_info,
            cuda_profile_for_implementation,
            resolve_fast_cuda_policy_info,
        )

        probe_profile = cuda_profile_for_implementation(
            probe_impl,
            grad_precision=probe_cgp,
            deterministic=True,
        )
        probe_incompat = find_fast_cuda_config_incompatibility(resolved.effective)
        if probe_incompat is not None:
            probe_fast_cuda_info = build_fast_cuda_policy_info(None, fallback_reason=probe_incompat)
        else:
            probe_fast_cuda_info = resolve_fast_cuda_policy_info(
                model_eff.get("weights_path"),
                model_name=model_eff.get("model_name"),
                deterministic=True,
                profile=probe_profile,
            )
    derived_ekp: dict[str, Any] = build_af3_effective_kernel_policy_from_precision(
        resolved.precision_policy,
        compute_backend=probe_cb,  # type: ignore[arg-type]
        execution_mode=probe_exec_mode,  # type: ignore[arg-type]
        implementation=probe_impl,  # type: ignore[arg-type]
        fast_cuda_info=probe_fast_cuda_info,
    )

    class _SavedModelProbe:
        model_digest = s_md.strip()
        weights_digest = s_wd.strip()
        msa_sampling = str(model_eff.get("msa_sampling", _schema_default("model.msa_sampling")))
        num_msa = int(model_eff.get("num_msa", _schema_default("model.num_msa")))
        precision_tier = resolved.precision_policy.tier
        implementation = probe_impl
        execution_mode = probe_exec_mode
        compute_backend = probe_cb
        cuda_grad_precision = probe_cgp
        effective_kernel_policy = derived_ekp

    return _SavedModelProbe()


def _prepare_resume_components(
    *,
    inputs: Mapping[str, Any],
    extensions: ExtensionBindings | None,
    adapter: AF3AdapterProtocol | None,
    load_weights: bool,
) -> tuple[
    LoadedSnapshotBundle,
    ResolvedConfig,
    PreparedProblem,
    ScheduleProtocol,
    EvalProtocol,
    LossProtocol,
    LossProtocol,
    OptimizerProtocol,
    dict[str, ExtensionIdentity],
    VerifiedResumeContext,
]:
    """Load, reconstruct, and verify a complete snapshot strictly read-only BEFORE output_dir claim."""
    bundle = load_and_verify_snapshot(
        snapshot_ref=inputs.get("snapshot_ref"),
        run_dir=inputs.get("run_dir"),
        snapshot_id=inputs.get("snapshot_id"),
    )
    resolved = _reconstruct_resolved_config_from_doc(bundle.resolved_config_doc)
    if adapter is None:
        wpath = resolved.effective["model"].get("weights_path")
        if wpath is not None:
            check_path_readable(wpath, field="model.weights_path", allow_dir_or_file=True, phase="read.weights")
        else:
            raise _config_err(
                "model.weights_path",
                "Official AF3 weights_path is required when no adapter instance is provided.",
                phase="config.merged",
            )
    validate_builtin_optimizer_precision(resolved.effective, phase="config.merged")
    if adapter is None:
        _load_or_validate_adapter(
            resolved_config=resolved,
            adapter=None,
            load_weights=False,
            phase="api.resume",
            from_saved_snapshot=True,
        )

    saved_compat = bundle.snapshot_doc.get("compatibility")
    if not isinstance(saved_compat, Mapping):
        raise _integrity_err("snapshot.compatibility", "Snapshot missing compatibility metadata.")
    _verify_saved_snapshot_extensions_locatable(saved_compat)

    with _precision_x64_context(resolved.precision_policy):
        opt_loss_fn, eval_loss_fn, optimizer, ext_ids, _resumable, _reasons = _resolve_extensions(
            effective_cfg=resolved.effective,
            inputs=inputs,
            bindings=extensions,
            need_opt_loss=True,
            need_optimizer=True,
            require_cross_process_locatable=True,
        )
        assert opt_loss_fn is not None and optimizer is not None

        from hallucination_lab.core.inputs import prepare_problem  # noqa: PLC0415

        prob_spec, _prob_doc, _blobs = _build_problem_input_spec(
            resolved.effective,
            precision_policy=resolved.precision_policy,
            allow_zero_design_vars=False,
            from_snapshot_problem_doc=bundle.problem_spec_doc,
            parent_run_dir=bundle.parent_run_dir,
        )
        prepared = prepare_problem(prob_spec)
        _validate_prepared_init_vars_finite(prepared, phase="resume.integrity", code=ErrorCode.INTEGRITY)
        saved_problem_digest = bundle.problem_spec_doc.get("problem_digest")
        if saved_problem_digest is not None and saved_problem_digest != prepared.problem_digest:
            raise _integrity_err(
                "input_digest",
                "Reconstructed problem_digest disagrees with snapshot problem_spec.json problem_digest.",
                phase="resume.integrity",
            )
        schedule, _sched_doc = _build_schedule(
            resolved.effective,
            precision_policy=resolved.precision_policy,
        )
        _validate_schedule_rep_constraints(schedule, prepared)
        eval_protocol = _build_eval_protocol_from_cfg(resolved, eval_loss_fn)

        if eval_protocol.eval_protocol_digest != bundle.eval_protocol.eval_protocol_digest:
            raise _integrity_err(
                "eval_protocol_digest",
                "Reconstructed EvalProtocol disagrees with snapshot eval_protocol_digest.",
                phase="resume.integrity",
            )

        active_adapter: AF3AdapterProtocol | None = adapter
        if active_adapter is None:
            if load_weights:
                active_adapter = _load_or_validate_adapter(
                    resolved_config=resolved,
                    adapter=None,
                    load_weights=True,
                    phase="api.resume",
                    from_saved_snapshot=True,
                )
        else:
            active_adapter = _load_or_validate_adapter(
                resolved_config=resolved,
                adapter=active_adapter,
                load_weights=False,
                phase="api.resume",
                check_msa_sampling_match=False,
                from_saved_snapshot=True,
            )

        run_cfg = resolved.effective["run"]
        root_seed = int(run_cfg["root_seed"])
        eval_seed = root_seed if run_cfg.get("eval_seed") is None else int(run_cfg["eval_seed"])
        probe_adapter = (
            _build_saved_model_probe(resolved, saved_compat) if active_adapter is None else active_adapter
        )
        resume_ctx = prepare_and_verify_resume_state(
            snapshot_bundle=bundle,
            resolved_config=resolved,
            prepared=prepared,
            schedule=schedule,
            eval_protocol=eval_protocol,
            optimizer=optimizer,
            adapter=probe_adapter,
            extensions_identities=ext_ids,
            root_seed=root_seed,
            eval_seed=eval_seed,
        )
    return (
        bundle,
        resolved,
        prepared,
        schedule,
        eval_protocol,
        opt_loss_fn,
        eval_loss_fn,
        optimizer,
        ext_ids,
        resume_ctx,
    )


# ---------------------------------------------------------------------------
# Per-target preflight handlers for check()
# ---------------------------------------------------------------------------

def _check_run_or_score_payload(
    *,
    target_op: str,
    request: Request,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
    extensions: ExtensionBindings | None,
    adapter: AF3AdapterProtocol | None,
) -> dict[str, Any]:
    sched_summary: dict[str, Any] | None = None
    resumable: bool | None = None
    non_resumable_reasons: Sequence[str] = ()
    dest_checked = False

    if target_op == "score":
        resolved, prepared, _candidate, _eval_loss_fn, ext_ids, eval_protocol = (
            _validate_score_inputs_and_contracts(
                inputs=inputs,
                config=config,
                overrides=overrides,
                extensions=extensions,
                adapter=adapter,
                request_version=request.version,
                precheck_reads=False,
            )
        )
    else:
        resolved = _resolve_run_request(request, inputs, config, overrides, adapter, phase="api.check")
        with _precision_x64_context(resolved.precision_policy):
            (
                prepared,
                _prob_doc,
                _blobs,
                _opt_loss,
                _eval_loss,
                _opt,
                ext_ids,
                resumable,
                non_resumable_reasons,
                eval_protocol,
                schedule,
                sched_doc,
            ) = _prepare_run_components(
                resolved=resolved,
                inputs=inputs,
                extensions=extensions,
                adapter=adapter,
                phase="api.check",
            )
            sched_summary = {
                "kind": str(resolved.effective["schedule"].get("kind", _schema_default("schedule.kind"))),
                "total_steps": int(schedule.total_steps),
                "schedule_spec_digest": str(sched_doc.get("schedule_spec_digest", "")),
            }
        if inputs.get("output_dir") is not None:
            precheck_new_destination_readonly(Path(os.fspath(inputs["output_dir"])), field="inputs.output_dir")
            dest_checked = True

    return {
        "ok": True,
        "target_operation": target_op,
        **_build_check_resolved_summary(resolved, prepared),
        "eval_protocol_digest": eval_protocol.eval_protocol_digest,
        "schedule_summary": sched_summary,
        "extensions": {k: v.to_mapping() for k, v in sorted(ext_ids.items())},
        "resumable": resumable if target_op == "run" else None,
        "non_resumable_reasons": list(non_resumable_reasons) if target_op == "run" else [],
        "destination_checked": dest_checked,
        "run_summary": None,
    }


def _check_resume_payload(
    *,
    inputs: Mapping[str, Any],
    extensions: ExtensionBindings | None,
    adapter: AF3AdapterProtocol | None,
) -> dict[str, Any]:
    bundle, resolved, prepared, schedule, eval_protocol, _ol, _el, _opt, ext_ids, resume_ctx = (
        _prepare_resume_components(
            inputs=inputs,
            extensions=extensions,
            adapter=adapter,
            load_weights=False,
        )
    )
    dest_checked = False
    if inputs.get("output_dir") is not None:
        precheck_new_destination_readonly(
            Path(os.fspath(inputs["output_dir"])),
            field="inputs.output_dir",
            forbidden_source_dirs=(bundle.parent_run_dir,),
        )
        dest_checked = True
    return {
        "ok": True,
        "target_operation": "resume",
        **_build_check_resolved_summary(resolved, prepared),
        "eval_protocol_digest": eval_protocol.eval_protocol_digest,
        "schedule_summary": {
            "total_steps": int(schedule.total_steps),
            "resume_from_step": int(resume_ctx.initial_loop_state.step_index),
            "schedule_spec_digest": resume_ctx.schedule_spec_digest,
        },
        "extensions": {k: v.to_mapping() for k, v in sorted(ext_ids.items())},
        "resumable": True,
        "non_resumable_reasons": [],
        "destination_checked": dest_checked,
        "run_summary": {
            "parent_ref": _thaw_api(resume_ctx.parent_ref),
            "snapshot_id": bundle.snapshot_id,
        },
    }


def _check_existing_run_payload(target_op: str, inputs: Mapping[str, Any]) -> dict[str, Any]:
    if target_op == "status":
        loaded = _load_verified_status_state(inputs["run_dir"], field="inputs.run_dir")
        return _build_check_run_summary_payload("status", _loaded_run_to_status_payload(loaded))

    if target_op == "checkpoint":
        loaded = load_run_state(inputs["run_dir"], verify_artifacts=False, field="inputs.run_dir")
        if loaded.is_terminal:
            raise _contract_err(
                "run_status",
                f"Cannot checkpoint job already in terminal status {loaded.run_status.value!r}.",
                phase="check.checkpoint",
            )
        if loaded.liveness != "alive":
            raise _contract_err(
                "run_status",
                f"Cannot checkpoint job whose owner is not active (liveness={loaded.liveness!r}).",
                phase="check.checkpoint",
            )
        if not _require_manifest_bool(loaded.manifest, "resumable", default=False, phase="check.checkpoint"):
            raise _contract_err(
                "checkpoint",
                "Run uses non-locatable in-process extensions and cannot create a cross-process snapshot.",
                phase="check.checkpoint",
            )
        verify_manifest_artifacts(loaded.run_dir, loaded.manifest, phase="check.checkpoint")
        return _build_check_run_summary_payload(
            "checkpoint",
            _loaded_run_to_status_payload(loaded),
            resumable=True,
            non_resumable_reasons=(),
        )

    if target_op == "stop":
        loaded = load_run_state(inputs["run_dir"], verify_artifacts=False, field="inputs.run_dir")
        if not loaded.is_terminal and loaded.liveness != "alive":
            raise _contract_err(
                "run_status",
                f"Cannot stop job whose owner is not active (liveness={loaded.liveness!r}).",
                phase="check.stop",
            )
        verify_manifest_artifacts(loaded.run_dir, loaded.manifest, phase="check.stop")
        if loaded.run_status == RunStatus.COMPLETED or _require_manifest_bool(
            loaded.manifest, "exportable", default=False, phase="check.stop"
        ):
            verify_exportable_run(run_dir=loaded.run_dir, manifest=loaded.manifest, export_format="json")
        return _build_check_run_summary_payload("stop", _loaded_run_to_status_payload(loaded))

    # target_op == "export"
    out_dir = None if inputs.get("output_dir") is None else Path(os.fspath(inputs["output_dir"]))
    run_summary, dest_checked = _check_export_readonly(
        run_dir=Path(os.fspath(inputs["run_dir"])),
        export_format=inputs.get("format", "json"),
        output_dir=out_dir,
    )
    return _build_check_run_summary_payload("export", run_summary, destination_checked=dest_checked)


# ---------------------------------------------------------------------------
# Public operations and request dispatch
# ---------------------------------------------------------------------------

def check(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    adapter: AF3AdapterProtocol | None = None,
) -> Receipt:
    """Strictly read-only preflight check for any target operation (creates no files or directories)."""
    req_id = _new_request_id("req")
    try:
        _, inputs, config, overrides = _validate_request_stage1(
            request, expected_operation="check", extensions=extensions
        )
        target_op = inputs["target_operation"]
        _precheck_declared_top_level_reads(target_op, inputs)
        if target_op not in ("run", "score", "batch"):
            validate_request_version(request.version)

        if target_op == "batch":
            from hallucination_lab._batch import check_batch_request  # noqa: PLC0415

            b_preview = check_batch_request(
                inputs=inputs,
                config=config,
                overrides=overrides,
                request_version=request.version,
                extensions=extensions,
                task_extensions=task_extensions,
                named_extensions=named_extensions,
            )
            payload: dict[str, Any] = {"target_operation": "batch", "batch_preview": b_preview}
        elif target_op in ("run", "score"):
            payload = _check_run_or_score_payload(
                target_op=target_op,
                request=request,
                inputs=inputs,
                config=config,
                overrides=overrides,
                extensions=extensions,
                adapter=adapter,
            )
        elif target_op == "resume":
            payload = _check_resume_payload(inputs=inputs, extensions=extensions, adapter=adapter)
        else:
            payload = _check_existing_run_payload(target_op, inputs)

        return _make_receipt(operation="check", request_id=req_id, payload=payload)
    except Exception as exc:
        raise _wrap_receipt_error(operation="check", request_id=req_id, exc=exc) from exc


def score(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    adapter: AF3AdapterProtocol | None = None,
) -> Receipt:
    """Standalone pure-hard candidate scoring (no job directory, no final/best)."""
    req_id = _new_request_id("req")
    t0 = time.perf_counter()
    try:
        _, inputs, config, overrides = _validate_request_stage1(
            request, expected_operation="score", extensions=extensions
        )
        _precheck_declared_top_level_reads("score", inputs)

        # Configure deterministic XLA flags strictly before core/extension imports may load JAX.
        configure_deterministic_xla_flags()
        resolved, prepared, candidate, eval_loss_fn, ext_ids, eval_protocol = (
            _validate_score_inputs_and_contracts(
                inputs=inputs,
                config=config,
                overrides=overrides,
                extensions=extensions,
                adapter=adapter,
                request_version=request.version,
                precheck_reads=False,
            )
        )
        from hallucination_lab.core.engine import evaluate_hard_candidate  # noqa: PLC0415
        from hallucination_lab.core.features import FeatureStrategy  # noqa: PLC0415
        from hallucination_lab.core.multistate import MultistateBinder  # noqa: PLC0415

        with _precision_x64_context(resolved.precision_policy):
            active_adapter = _load_or_validate_adapter(
                resolved_config=resolved, adapter=adapter, load_weights=True, phase="api.score"
            )
            assert active_adapter is not None
            try:
                from hallucination_lab.runtime import (  # noqa: PLC0415
                    build_execution_summary,
                    snapshot_fast_cuda_execution,
                    summarize_fast_cuda_execution,
                )

                fast_cuda_start = snapshot_fast_cuda_execution(active_adapter)
                run_cfg = resolved.effective["run"]
                root_seed = int(run_cfg["root_seed"])
                eval_seed = root_seed if run_cfg.get("eval_seed") is None else int(run_cfg["eval_seed"])
                retain_distos = bool(run_cfg.get("retain_distograms", _schema_default("run.retain_distograms")))
                return_aux = bool(run_cfg.get("return_aux_embeddings", _schema_default("run.return_aux_embeddings")))

                cand_eval = evaluate_hard_candidate(
                    prepared=prepared,
                    candidate=candidate,
                    eval_protocol=eval_protocol,
                    eval_loss_fn=eval_loss_fn,
                    binder=MultistateBinder(),
                    feature_strategy=FeatureStrategy(
                        accelerate_ref_conformers=(
                            getattr(active_adapter, "compute_backend", "native") in ACCELERATED_COMPUTE_BACKENDS
                        )
                    ),
                    adapter=active_adapter,
                    commit_seq=0,
                    source_step=0,
                    eval_seed=eval_seed,
                    return_aux_embeddings=return_aux,
                    retain_distograms=retain_distos,
                )
                fast_cuda_exec = summarize_fast_cuda_execution(active_adapter, fast_cuda_start)
                model_eff = resolved.effective["model"]
                score_req_impl = str(
                    model_eff.get("implementation")
                    or default_implementation_for_tier(resolved.precision_policy.tier)
                )
                score_exec_summary = build_execution_summary(
                    precision_tier=resolved.precision_policy.tier,
                    requested_implementation=score_req_impl,
                    execution_mode=str(model_eff.get("execution_mode", _schema_default("model.execution_mode"))),
                    adapter=active_adapter,
                    fast_cuda_execution=fast_cuda_exec,
                    requested_cuda_grad_precision=model_eff.get("cuda_grad_precision"),
                )
            finally:
                _safe_close_owned_adapter(active_adapter, caller_supplied=adapter is not None)

        disto_summary: dict[str, Any] = {}
        for sid, d_obj in sorted(cand_eval.distogram_refs.items()):
            if hasattr(d_obj, "logits"):
                disto_summary[sid] = {
                    "logits_shape": [int(x) for x in d_obj.logits.shape],
                    "probs_shape": [int(x) for x in d_obj.probs.shape],
                    "contact_probs_shape": [int(x) for x in d_obj.contact_probs.shape],
                    "dtype": str(d_obj.logits.dtype),
                    "topology_digest": d_obj.topology_digest,
                    "atom_map_digest": d_obj.atom_map_digest,
                    "identity_digest": d_obj.identity_digest,
                    "bin_endpoint_convention": d_obj.bin_endpoint_convention,
                }

        payload: dict[str, Any] = {
            "eval_score": float(cand_eval.eval_score),
            "eval_terms": {str(k): float(v) for k, v in sorted(cand_eval.eval_terms.items())},
            "eval_direction": cand_eval.eval_direction,
            "eval_protocol_digest": cand_eval.eval_protocol_digest,
            "config_digest": resolved.config_digest,
            "problem_digest": prepared.problem_digest,
            "msa_sampling": str(
                resolved.effective["model"].get("msa_sampling", _schema_default("model.msa_sampling"))
            ),
            "msa_selection_digests": extract_msa_selection_digests(prepared),
            "seq_digest": cand_eval.candidate.seq_digest,
            "candidate": {
                "var_seqs": dict(sorted(cand_eval.candidate.var_seqs.items())),
                "state_chain_seqs": {
                    s: dict(sorted(cm.items()))
                    for s, cm in sorted(cand_eval.candidate.state_chain_seqs.items())
                },
                "ligand_digests": {
                    s: dict(sorted(lm.items()))
                    for s, lm in sorted(cand_eval.candidate.ligand_digests.items())
                },
                "alphabet_digest": cand_eval.candidate.alphabet_digest,
                "seq_digest": cand_eval.candidate.seq_digest,
            },
            "topology_digests": dict(sorted(cand_eval.topology_digests.items())),
            "atom_map_digests": dict(sorted(cand_eval.atom_map_digests.items())),
            "identity_digests": dict(sorted(cand_eval.identity_digests.items())),
            "distogram_summary": disto_summary,
            "extensions": {k: v.to_mapping() for k, v in sorted(ext_ids.items())},
            "cache_hit": bool(cand_eval.cache_hit),
            "elapsed_seconds": float(time.perf_counter() - t0),
            "execution": score_exec_summary,
        }
        if fast_cuda_exec is not None:
            payload["fast_cuda_execution"] = fast_cuda_exec
        return _make_receipt(operation="score", request_id=req_id, payload=payload)
    except Exception as exc:
        raise _wrap_receipt_error(operation="score", request_id=req_id, exc=exc) from exc


def run(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
    _on_prepared_shape: Callable[[int, int], None] | None = None,
) -> Receipt:
    """Execute a persistent optimization run inside an exclusive new output directory."""
    req_id = _new_request_id("req")
    try:
        _, inputs, config, overrides = _validate_request_stage1(
            request, expected_operation="run", extensions=extensions
        )
        _precheck_declared_top_level_reads("run", inputs)
        output_dir = Path(os.fspath(inputs["output_dir"]))
        resolved = _resolve_run_request(request, inputs, config, overrides, adapter, phase="api.run")

        # Configure deterministic XLA flags strictly before x64/core/extension imports may load JAX.
        configure_deterministic_xla_flags()
        with _precision_x64_context(resolved.precision_policy):
            (
                prepared,
                prob_doc,
                input_blobs,
                opt_loss_fn,
                eval_loss_fn,
                optimizer,
                ext_ids,
                resumable,
                non_resumable_reasons,
                eval_protocol,
                schedule,
                sched_doc,
            ) = _prepare_run_components(
                resolved=resolved,
                inputs=inputs,
                extensions=extensions,
                adapter=adapter,
                phase="api.run",
            )

            # Reject an occupied directory before loading model weights.
            precheck_new_destination_readonly(output_dir, field="inputs.output_dir")

            active_adapter = _load_or_validate_adapter(
                resolved_config=resolved, adapter=adapter, load_weights=True, phase="api.run"
            )
            assert active_adapter is not None
            try:
                _notify_prepared_shape(_on_prepared_shape, prepared, resolved)
                final_status, payload = execute_run(
                    output_dir=output_dir,
                    resolved_config=resolved,
                    problem_spec_doc=prob_doc,
                    schedule_spec_doc=sched_doc,
                    prepared=prepared,
                    schedule=schedule,
                    eval_protocol=eval_protocol,
                    opt_loss_fn=opt_loss_fn,
                    eval_loss_fn=eval_loss_fn,
                    optimizer=optimizer,
                    adapter=active_adapter,
                    extensions_identities=ext_ids,
                    resumable=resumable,
                    non_resumable_reasons=non_resumable_reasons,
                    input_blobs=input_blobs,
                    on_run_started=on_run_started,
                )
            finally:
                _safe_close_owned_adapter(active_adapter, caller_supplied=adapter is not None)
        return _make_receipt(
            operation="run",
            request_id=req_id,
            run_id=str(payload["run_id"]),
            run_status=final_status,
            payload=payload,
        )
    except Exception as exc:
        raise _wrap_receipt_error(
            operation="run",
            request_id=req_id,
            exc=exc,
            run_status=_infer_error_run_status(exc),
        ) from exc


def status(request: Request) -> Receipt:
    """Strictly read-only status inspection of a persistent job directory."""
    req_id = _new_request_id("req")
    try:
        _, inputs, _config, _overrides = _validate_request_stage1(request, expected_operation="status")
        _precheck_declared_top_level_reads("status", inputs)
        validate_request_version(request.version)
        loaded = _load_verified_status_state(inputs["run_dir"], field="inputs.run_dir")
        return _make_receipt(
            operation="status",
            request_id=req_id,
            run_id=loaded.run_id,
            run_status=loaded.run_status,
            payload=_loaded_run_to_status_payload(loaded),
        )
    except Exception as exc:
        raise _wrap_receipt_error(operation="status", request_id=req_id, exc=exc) from exc


def checkpoint(request: Request) -> Receipt:
    """Submit an idempotent checkpoint request to an active, resumable job."""
    req_id = _new_request_id("req")
    try:
        _, inputs, _config, _overrides = _validate_request_stage1(request, expected_operation="checkpoint")
        _precheck_declared_top_level_reads("checkpoint", inputs)
        validate_request_version(request.version)
        res = submit_control_request(inputs["run_dir"], "checkpoint")
        payload = {
            "run_id": res["run_id"],
            "run_dir": res["run_dir"],
            "control_request_id": res["control_request_id"],
            "control_kind": "checkpoint",
            "control_status": res["control_status"].value,
            "deduplicated": bool(res["deduplicated"]),
            "message": (
                "Reused existing pending checkpoint request; verify completion via status."
                if res["deduplicated"]
                else "Checkpoint request accepted; verify confirmed snapshot via status."
            ),
        }
        return _make_receipt(
            operation="checkpoint",
            request_id=req_id,
            run_id=str(res["run_id"]),
            request_status=res["control_status"],
            run_status=res["run_status"],
            payload=payload,
        )
    except Exception as exc:
        raise _wrap_receipt_error(operation="checkpoint", request_id=req_id, exc=exc) from exc


def stop(request: Request) -> Receipt:
    """Submit an idempotent graceful stop request (or return existing terminal status read-only)."""
    req_id = _new_request_id("req")
    try:
        _, inputs, _config, _overrides = _validate_request_stage1(request, expected_operation="stop")
        _precheck_declared_top_level_reads("stop", inputs)
        validate_request_version(request.version)
        res = submit_control_request(inputs["run_dir"], "stop")
        already_term = bool(res["already_terminal"])
        if already_term:
            _load_verified_status_state(inputs["run_dir"], field="inputs.run_dir")
        payload = {
            "run_id": res["run_id"],
            "run_dir": res["run_dir"],
            "already_terminal": already_term,
            "control_request_id": res["control_request_id"],
            "control_kind": "stop",
            "control_status": res["control_status"].value,
            "deduplicated": bool(res["deduplicated"]),
            "message": (
                f"Run already ended with status {res['run_status'].value}; terminal state preserved without mutation."
                if already_term
                else (
                    "Reused existing pending stop request; verify terminal state via status."
                    if res["deduplicated"]
                    else "Stop request accepted; verify terminal state via status."
                )
            ),
        }
        return _make_receipt(
            operation="stop",
            request_id=req_id,
            run_id=str(res["run_id"]),
            request_status=res["control_status"],
            run_status=res["run_status"],
            payload=payload,
        )
    except Exception as exc:
        raise _wrap_receipt_error(operation="stop", request_id=req_id, exc=exc) from exc


def resume(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
    _on_prepared_shape: Callable[[int, int], None] | None = None,
) -> Receipt:
    """Resume from a verified confirmed Snapshot into an exclusive new output directory."""
    req_id = _new_request_id("req")
    try:
        _, inputs, _config, _overrides = _validate_request_stage1(
            request, expected_operation="resume", extensions=extensions
        )
        _precheck_declared_top_level_reads("resume", inputs)
        validate_request_version(request.version)
        output_dir = Path(os.fspath(inputs["output_dir"]))

        configure_deterministic_xla_flags()
        (
            bundle,
            resolved,
            prepared,
            schedule,
            eval_protocol,
            opt_loss_fn,
            eval_loss_fn,
            optimizer,
            ext_ids,
            resume_ctx,
        ) = _prepare_resume_components(
            inputs=inputs,
            extensions=extensions,
            adapter=adapter,
            load_weights=False,
        )

        with _precision_x64_context(resolved.precision_policy):
            active_adapter = adapter
            try:
                if active_adapter is None:
                    active_adapter = _load_or_validate_adapter(
                        resolved_config=resolved,
                        adapter=None,
                        load_weights=True,
                        phase="api.resume",
                        from_saved_snapshot=True,
                    )
                    assert active_adapter is not None
                    run_cfg = resolved.effective["run"]
                    root_seed = int(run_cfg["root_seed"])
                    eval_seed = root_seed if run_cfg.get("eval_seed") is None else int(run_cfg["eval_seed"])
                    resume_ctx = prepare_and_verify_resume_state(
                        snapshot_bundle=bundle,
                        resolved_config=resolved,
                        prepared=prepared,
                        schedule=schedule,
                        eval_protocol=eval_protocol,
                        optimizer=optimizer,
                        adapter=active_adapter,
                        extensions_identities=ext_ids,
                        root_seed=root_seed,
                        eval_seed=eval_seed,
                    )

                precheck_new_destination_readonly(
                    output_dir,
                    field="inputs.output_dir",
                    forbidden_source_dirs=(bundle.parent_run_dir,),
                )
                _notify_prepared_shape(_on_prepared_shape, prepared, resolved)
                final_status, payload = execute_resume(
                    output_dir=output_dir,
                    resume_ctx=resume_ctx,
                    resolved_config=resolved,
                    problem_spec_doc=bundle.problem_spec_doc,
                    schedule_spec_doc=bundle.schedule_spec_doc,
                    prepared=prepared,
                    schedule=schedule,
                    eval_protocol=eval_protocol,
                    opt_loss_fn=opt_loss_fn,
                    eval_loss_fn=eval_loss_fn,
                    optimizer=optimizer,
                    adapter=active_adapter,
                    extensions_identities=ext_ids,
                    input_blobs=resume_ctx.parent_input_blobs,
                    on_run_started=on_run_started,
                )
            finally:
                _safe_close_owned_adapter(active_adapter, caller_supplied=adapter is not None)
        return _make_receipt(
            operation="resume",
            request_id=req_id,
            run_id=str(payload["run_id"]),
            run_status=final_status,
            payload=payload,
        )
    except Exception as exc:
        raise _wrap_receipt_error(
            operation="resume",
            request_id=req_id,
            exc=exc,
            run_status=_infer_error_run_status(exc),
        ) from exc


def export(request: Request) -> Receipt:
    """Verify a complete run read-only and write the export bundle to a new output directory."""
    req_id = _new_request_id("req")
    try:
        _, inputs, _config, _overrides = _validate_request_stage1(request, expected_operation="export")
        run_dir = Path(os.fspath(inputs["run_dir"]))
        output_dir = Path(os.fspath(inputs["output_dir"]))
        raw_format = inputs.get("format", "json")

        # Error order: USAGE -> READ (run_dir) -> CONFIG (version, format) -> CONTRACT/INTEGRITY -> DESTINATION
        _precheck_declared_top_level_reads("export", inputs)
        validate_request_version(request.version)
        fmt = validate_export_format(raw_format, field="format")

        loaded = load_run_state(run_dir, verify_artifacts=False, field="inputs.run_dir")
        verify_exportable_run(run_dir=loaded.run_dir, manifest=loaded.manifest, export_format=fmt)
        verify_manifest_artifacts(loaded.run_dir, loaded.manifest, phase="export.integrity")
        payload = export_run_bundle(
            run_dir=loaded.run_dir,
            manifest=loaded.manifest,
            manifest_sha256=loaded.manifest_sha256,
            output_dir=output_dir,
            export_format=fmt,
        )
        return _make_receipt(
            operation="export",
            request_id=req_id,
            run_id=loaded.run_id,
            run_status=loaded.run_status,
            payload=payload,
        )
    except Exception as exc:
        raise _wrap_receipt_error(operation="export", request_id=req_id, exc=exc) from exc


def batch(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_task_event: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> Receipt:
    """Execute a sequential single-GPU resident batch with per-task isolation, manifest, and resume."""
    req_id = _new_request_id("req")
    try:
        _, inputs, config, overrides = _validate_request_stage1(
            request, expected_operation="batch", extensions=extensions
        )
        _precheck_declared_top_level_reads("batch", inputs)
        from hallucination_lab._batch import execute_batch  # noqa: PLC0415

        final_status, summary = execute_batch(
            inputs=inputs,
            config=config,
            overrides=overrides,
            request_version=request.version,
            run_task_fn=run,
            resume_task_fn=resume,
            reconstruct_resolved_config_fn=_reconstruct_resolved_config_from_doc,
            extensions=extensions,
            task_extensions=task_extensions,
            named_extensions=named_extensions,
            adapter=adapter,
            on_task_event=on_task_event,
        )
        return _make_receipt(
            operation="batch",
            request_id=req_id,
            run_id=str(summary["batch_id"]),
            run_status=final_status,
            payload=summary,
        )
    except Exception as exc:
        run_status_hint = _infer_error_run_status(exc)
        if run_status_hint is None and isinstance(exc, HallucinationLabError) and exc.diagnostic.phase == "batch.interrupt":
            run_status_hint = RunStatus.INTERRUPTED
        raise _wrap_receipt_error(
            operation="batch",
            request_id=req_id,
            exc=exc,
            run_status=run_status_hint,
        ) from exc


def execute(
    request: Request,
    *,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
    on_task_event: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> Receipt:
    """Unified Request dispatcher across all public operations (check/score/run/status/checkpoint/resume/stop/export/batch)."""
    req_id = _new_request_id("req")
    try:
        op, _inputs, _config, _overrides = _validate_request_stage1(request, extensions=extensions)
    except Exception as exc:
        op_name = (
            request.operation
            if isinstance(request, Request)
            and isinstance(request.operation, str)
            and request.operation in VALID_OPERATION_SET
            else "execute"
        )
        raise _wrap_receipt_error(operation=op_name, request_id=req_id, exc=exc) from exc

    simple_ops: Mapping[str, Callable[[Request], Receipt]] = {
        "status": status,
        "checkpoint": checkpoint,
        "stop": stop,
        "export": export,
    }
    if op in simple_ops:
        return simple_ops[op](request)
    if op == "check":
        return check(
            request,
            extensions=extensions,
            task_extensions=task_extensions,
            named_extensions=named_extensions,
            adapter=adapter,
        )
    if op == "score":
        return score(request, extensions=extensions, adapter=adapter)
    if op == "run":
        return run(request, extensions=extensions, adapter=adapter, on_run_started=on_run_started)
    if op == "resume":
        return resume(request, extensions=extensions, adapter=adapter, on_run_started=on_run_started)
    if op == "batch":
        return batch(
            request,
            extensions=extensions,
            task_extensions=task_extensions,
            named_extensions=named_extensions,
            adapter=adapter,
            on_task_event=on_task_event,
        )
    raise _wrap_receipt_error(
        operation=op,
        request_id=req_id,
        exc=_usage_err("operation", "Unsupported operation."),
    )
