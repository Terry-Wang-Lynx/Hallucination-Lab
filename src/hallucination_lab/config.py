"""Resolve one TOML file, Python mapping, or in-memory RunConfig into a ResolvedConfig.

Architecture & single sources of truth
--------------------------------------
* Parameter schema & defaults live once in ``_config_schema.CONFIG_SCHEMA``.
  File, CLI, and Python ``RunConfig`` entrypoints derive shared defaults from it.
* Primitive, section, and built-in optimizer precision validators live in
  ``_config_validation``.
* This module owns file loading, CLI ``--set`` override parsing/nesting,
  strict precedence & merge orchestration (``resolve_config``), and the typed
  in-memory ``RunConfig`` / ``resolve_run_config`` entrypoint.

Precedence order in ``resolve_config``
--------------------------------------
1. Usage checks (source mutual exclusion, ``base_dir`` path syntax).
2. Read & parse base TOML (or verify mapping) -> strict UTF-8 decode -> TOML syntax.
3. Request & document ``version`` check (v1 only; no implicit migration).
4. Validate raw base sections (a bad base field still fails even if overridden).
5. Decode deferred CLI ``--set`` literals, reject immutable overrides, validate
   override sections.
6. Merge ``defaults < base < overrides`` with per-field provenance (clearing
   mutually-exclusive siblings cleanly).
7. Optional pre-merged external source-file ``READ`` hook, then raise any
   collected ``config.base`` error before ``config.overrides`` errors.
8. Compute policy & ``PrecisionPolicy`` resolution, then merged cross-field
   finalization (``eval.loss``, ``loss``, ``optimizer``, ``problem``, ``run``,
   ``schedule``, fixed-MSA crop checks, built-in optimizer precision guard).
9. Freeze canonical ``ResolvedConfig`` and compute ``config_digest``.

Paths in a TOML file are relative to its parent. A mapping or an override uses
``base_dir``, or the working directory if ``base_dir`` is omitted. Checking
config never initializes a model or device.
"""

from __future__ import annotations

import dataclasses
import datetime
import os
from pathlib import Path
import tomllib
from types import MappingProxyType
from typing import Any, Callable, Final, Literal, Mapping, Sequence

from hallucination_lab._config_schema import (
    BUILTIN_OPTIMIZER_IDS,
    CONFIG_SCHEMA as CONFIG_SCHEMA,
    IMMUTABLE_OVERRIDE_PATHS,
    _ALLOWED_ATOMIC_MODES,
    _ALLOWED_EVAL_RNG_POLICIES,
    _ALLOWED_EXPORT_FORMATS,
    _ALLOWED_VJP_MODES,
    _BUILTIN_ADAM_DEFAULTS,
    _BUILTIN_SGD_DEFAULTS,
    _IMMUTABLE_PARENT_PATHS,
    _PHASE_CURVE_BOUNDS,
    _append_source_index,
    _append_source_key,
    _default_config_tree,
    _invalid_path_message,
    _prune_source_descendants,
    _schema_default,
    _schema_defaults_map,
    safe_schema_location,
)
from hallucination_lab._config_validation import (
    _INVALID,
    _ErrorCollector,
    _canonicalize_raw,
    _check_last_phase_end_consistency,
    _check_phase_mode_consistency,
    _collect_builtin_optimizer_precision_errors,
    _config_error,
    _converts_nonfinite_in_param_dtype,
    _exceeds_int_str_digits_limit,
    _is_int,
    _is_int_str_digits_limit_error,
    _materialize_and_validate_curve,
    _read_error,
    _rounds_to_one_in_param_dtype as _rounds_to_one_in_param_dtype,
    _safe_sorted_items,
    _safe_to_finite_float,
    _underflows_to_zero_in_param_dtype as _underflows_to_zero_in_param_dtype,
    _usage_error,
    _validate_document_sections,
    validate_builtin_optimizer_precision as validate_builtin_optimizer_precision,
    validate_init_vars_mapping as validate_init_vars_mapping,
    validate_reference_atom_mask as validate_reference_atom_mask,
    validate_reference_coordinates as validate_reference_coordinates,
)
from hallucination_lab.contracts import (
    AtomicFeatureMode,
    CUDA_IMPLEMENTATIONS,
    ComputeBackend,
    CudaGradPrecision,
    DEFAULT_PRECISION_TIER,
    EvalProtocol,
    EvalRngPolicy,
    ExecutionMode,
    HallucinationLabError,
    Implementation,
    LossMetadata,
    MsaSamplingMode,
    MultistateVjpMode,
    PrecisionPolicy,
    PrecisionTier,
    ResolvedConfig,
    SCHEMA_VERSION,
    VALID_COMPUTE_BACKENDS,
    VALID_CUDA_GRAD_PRECISIONS,
    VALID_EXECUTION_MODES,
    VALID_IMPLEMENTATIONS,
    VALID_MSA_SAMPLING_MODES,
    default_implementation_for_tier,
    freeze_json_value,
    resolve_default_precision_tier,
    resolve_execution_plan,
    resolve_tier_and_implementation,
    sha256_canonical_json,
    thaw_json_value,
    tier_for_implementation,
    validate_path_value,
)


# ---------------------------------------------------------------------------
# Strict file reading, TOML loading & simple standalone validators
# ---------------------------------------------------------------------------

def read_bytes_strict(
    path: str | os.PathLike[str],
    *,
    field: str,
    phase: str = "read",
) -> bytes:
    """Read raw file bytes with ``READ`` reason classification (missing vs permission)."""
    raw, reason = validate_path_value(path)
    if reason is not None or raw is None:
        raise _usage_error(field, _invalid_path_message(field, path, reason or "type"))
    p = Path(raw)
    try:
        if p.exists() and p.is_dir():
            raise _read_error(
                field,
                f"Expected file for {field}, but path is a directory.",
                reason="not_a_file",
                phase=phase,
            )
        return p.read_bytes()
    except ValueError as exc:
        raise _usage_error(field, f"{field} is not a valid OS path.") from exc
    except FileNotFoundError as exc:
        raise _read_error(
            field,
            f"Source file for {field} does not exist.",
            reason="missing",
            phase=phase,
        ) from exc
    except PermissionError as exc:
        raise _read_error(
            field,
            f"Permission denied reading source file for {field}.",
            reason="permission",
            phase=phase,
        ) from exc
    except IsADirectoryError as exc:
        raise _read_error(
            field,
            f"Expected file for {field}, but path is a directory.",
            reason="not_a_file",
            phase=phase,
        ) from exc
    except OSError as exc:
        raise _read_error(
            field,
            f"Failed to read source file for {field}: {type(exc).__name__}.",
            reason="io_error",
            phase=phase,
        ) from exc


def check_path_readable(
    path: str | os.PathLike[str],
    *,
    field: str,
    expect_dir: bool = False,
    allow_dir_or_file: bool = False,
    phase: str = "read",
) -> Path:
    """Verify a path exists and is readable without modifying it."""
    raw, reason = validate_path_value(path)
    if reason is not None or raw is None:
        raise _usage_error(field, _invalid_path_message(field, path, reason or "type"))
    p = Path(raw)
    try:
        p.stat()
    except ValueError as exc:
        raise _usage_error(field, f"{field} is not a valid OS path.") from exc
    except FileNotFoundError as exc:
        raise _read_error(
            field,
            f"Source path for {field} does not exist.",
            reason="missing",
            phase=phase,
        ) from exc
    except PermissionError as exc:
        raise _read_error(
            field,
            f"Permission denied accessing source path for {field}.",
            reason="permission",
            phase=phase,
        ) from exc
    except OSError as exc:
        raise _read_error(
            field,
            f"Cannot access source path for {field}: {type(exc).__name__}.",
            reason="io_error",
            phase=phase,
        ) from exc
    if not allow_dir_or_file:
        if expect_dir and not p.is_dir():
            raise _read_error(
                field,
                f"Expected directory for {field}, but found a non-directory.",
                reason="not_a_directory",
                phase=phase,
            )
        if not expect_dir and p.is_dir():
            raise _read_error(
                field,
                f"Expected file for {field}, but found a directory.",
                reason="not_a_file",
                phase=phase,
            )
    if p.is_dir():
        try:
            os.listdir(p)
        except PermissionError as exc:
            raise _read_error(
                field,
                f"Permission denied listing directory for {field}.",
                reason="permission",
                phase=phase,
            ) from exc
        except OSError as exc:
            raise _read_error(
                field,
                f"Cannot read directory for {field}: {type(exc).__name__}.",
                reason="io_error",
                phase=phase,
            ) from exc
    else:
        try:
            with p.open("rb"):
                pass
        except PermissionError as exc:
            raise _read_error(
                field,
                f"Permission denied reading file for {field}.",
                reason="permission",
                phase=phase,
            ) from exc
        except OSError as exc:
            raise _read_error(
                field,
                f"Cannot open file for {field}: {type(exc).__name__}.",
                reason="io_error",
                phase=phase,
            ) from exc
    return p


def load_toml_config(
    path: str | os.PathLike[str],
    *,
    field: str = "config_path",
) -> tuple[dict[str, Any], Path]:
    """Load and parse a UTF-8 TOML config file (READ -> decode -> syntax)."""
    raw_str, reason = validate_path_value(path)
    if reason is not None or raw_str is None:
        raise _usage_error(field, _invalid_path_message(field, path, reason or "type"))
    raw_bytes = read_bytes_strict(raw_str, field=field, phase="read.config")
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise _config_error(
            field,
            f"Configuration file is not valid UTF-8 (byte offset {exc.start}).",
            phase="config.decode",
        ) from exc
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise _config_error(
            field,
            "Configuration file contains a TOML syntax error.",
            phase="config.syntax",
        ) from exc
    except ValueError as exc:
        if not _is_int_str_digits_limit_error(exc):
            raise
        raise _config_error(
            field,
            "Configuration file contains an integer exceeding the supported decimal digit limit.",
            phase="config.syntax",
        ) from exc
    if not isinstance(parsed, dict):
        raise _config_error(field, "TOML document root must be a table.", phase="config.syntax")
    return parsed, Path(raw_str).resolve().parent


def validate_export_format(value: Any, *, field: str = "format") -> Literal["json", "markdown"]:
    """Validate export format at CONFIG phase."""
    if not isinstance(value, str) or value not in _ALLOWED_EXPORT_FORMATS:
        raise _config_error(
            field,
            f"Unsupported export format; expected one of {sorted(_ALLOWED_EXPORT_FORMATS)}.",
            phase="config.export",
        )
    return value  # type: ignore[return-value]


def validate_request_version(
    request_version: Any,
    *,
    field: str = "version",
    phase: str = "config.version",
) -> None:
    """Validate ``Request.version == SCHEMA_VERSION`` during ``config.version`` checks.

    Shared by ``resolve_config(..., request_version=...)`` (strictly after config
    ``READ -> decode -> syntax``) and non-config API entrypoints after input ``READ`` checks.
    """
    if (
        isinstance(request_version, bool)
        or not isinstance(request_version, int)
        or request_version != SCHEMA_VERSION
    ):
        raise _config_error(
            field,
            f"Unsupported Request version; only version {SCHEMA_VERSION} is supported.",
            phase=phase,
        )


# ---------------------------------------------------------------------------
# Override string parsing & dotted-path nesting (CLI --set helper, no eval)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class DeferredOverrideLiteral:
    """Deferred CLI ``--set`` value literal decoded during override validation (``config.overrides``).

    Preserves error precedence so a broken TOML value literal in ``--set``
    never raises ``CONFIG (2)`` before usage validation, file reads, or
    earlier config checks (decode, syntax, version, and raw base fields).
    """

    key: str
    raw_value: str


def _safe_override_field_and_label(key: str) -> tuple[str, str]:
    """Return ``(safe_field, safe_context_phrase)`` without echoing unknown keys."""
    safe_loc, is_exact = safe_schema_location(key, fallback="overrides")
    if is_exact:
        return safe_loc, f"for '{safe_loc}'"
    return safe_loc, f"under '{safe_loc}'"


def _parse_override_value_literal(key: str, raw_val: str) -> Any:
    safe_field, label = _safe_override_field_and_label(key)
    if raw_val.lstrip(" \t").startswith(("\n", "\r")):
        raise _config_error(
            safe_field,
            f"Override {label} must start its value on the same line (leading newlines or trailing statements are not allowed).",
            phase="config.overrides",
        )
    val_stripped = raw_val.strip()
    if val_stripped == "null":
        return None
    if val_stripped == "":
        return ""
    try:
        doc = tomllib.loads(f"v = {val_stripped}")
    except tomllib.TOMLDecodeError as exc:
        if (
            val_stripped[0] in ('"', "'", "[", "{")
            or "\n" in val_stripped
            or "\r" in val_stripped
            or "\x00" in val_stripped
        ):
            raise _config_error(
                safe_field,
                f"Invalid TOML literal in override {label}.",
                phase="config.overrides",
            ) from exc
        return val_stripped
    except ValueError as exc:
        if not _is_int_str_digits_limit_error(exc):
            raise
        raise _config_error(
            safe_field,
            f"Integer literal in override {label} exceeds the supported decimal digit limit.",
            phase="config.overrides",
        ) from exc
    if len(doc) != 1 or "v" not in doc:
        raise _config_error(
            safe_field,
            f"Override {label} must contain exactly one TOML value (trailing fields or statements are not allowed).",
            phase="config.overrides",
        )
    parsed = doc["v"]
    if isinstance(parsed, (datetime.datetime, datetime.date, datetime.time)):
        return parsed.isoformat()
    return parsed


def _has_invalid_dotted_segments(segs: Sequence[str]) -> bool:
    return any(
        not seg or seg != seg.strip() or "\n" in seg or "\r" in seg or "\x00" in seg
        for seg in segs
    )


def parse_override_assignment(
    assignment: str,
    *,
    field: str = "overrides",
    defer_value_parse: bool = False,
) -> tuple[str, Any]:
    """Parse ``dotted.key=value`` using safe TOML literal parsing (without eval).

    When ``defer_value_parse=True``, usage checks (``KEY=VALUE`` form and valid
    dotted key syntax) run immediately while the raw literal value is wrapped in
    ``DeferredOverrideLiteral`` for override decoding in ``resolve_config``.
    """
    if not isinstance(assignment, str) or "=" not in assignment:
        raise _usage_error(field, f"Override must have form KEY=VALUE (got invalid {type(assignment).__name__}).")
    key, raw_val = assignment.split("=", 1)
    key = key.strip()
    segs = key.split(".")
    if not key or _has_invalid_dotted_segments(segs):
        raise _usage_error(field, "Invalid dotted override key syntax.")
    if defer_value_parse:
        return key, DeferredOverrideLiteral(key=key, raw_value=raw_val)
    return key, _parse_override_value_literal(key, raw_val)


def _source_path_blocker_for_override_path(raw_key: str, safe_field: str) -> str | None:
    """Return the blocked source-path prefix iff an override decode failure affects source paths."""
    for candidate in (raw_key, safe_field):
        if candidate in ("model", "model.weights_path"):
            return "model.weights_path"
        if candidate == "problem":
            return "problem"
        if candidate == "problem.init_vars_path":
            return "problem.init_vars_path"
        if candidate == "problem.states" or candidate.startswith(("problem.states[", "problem.states.")):
            return "problem.states"
    return None


def _materialize_deferred_overrides(
    mapping: Mapping[Any, Any],
    errs: _ErrorCollector,
    *,
    prefix: str = "",
) -> tuple[dict[Any, Any], bool]:
    """Decode ``DeferredOverrideLiteral`` leaves during override validation (``config.overrides``)."""
    out: dict[Any, Any] = {}
    had_failure = False
    for k, v in _safe_sorted_items(mapping):
        path = f"{prefix}.{k}" if (prefix and isinstance(k, str)) else (k if isinstance(k, str) else prefix)
        if isinstance(v, DeferredOverrideLiteral):
            raw_key = v.key or path
            try:
                out[k] = _parse_override_value_literal(raw_key, v.raw_value)
            except HallucinationLabError as exc:
                safe_f = exc.diagnostic.field or safe_schema_location(raw_key, fallback="overrides")[0]
                errs.add(
                    safe_f,
                    exc.diagnostic.message,
                    sort_key=raw_key,
                    cause=exc.__cause__,
                )
                blocker = _source_path_blocker_for_override_path(raw_key, safe_f)
                if blocker is not None:
                    errs.mark_source_path_blocker(blocker)
                had_failure = True
        elif isinstance(v, Mapping):
            child_out, child_failed = _materialize_deferred_overrides(v, errs, prefix=path)
            if child_failed:
                had_failure = True
            if len(v) == 0 or len(child_out) > 0:
                out[k] = child_out
        else:
            out[k] = v
    return out, had_failure


def nest_dotted_overrides(
    pairs: Sequence[tuple[str, Any]],
    *,
    field: str = "overrides",
) -> dict[str, Any]:
    """Convert dotted ``(key, value)`` pairs into a nested dict, collecting all USAGE collisions deterministically."""
    root: dict[str, Any] = {}
    seen_keys: set[str] = set()
    usage_errs: list[tuple[str, str, HallucinationLabError]] = []

    def _add_usage(sort_key: str, diag_field: str, msg: str) -> None:
        usage_errs.append((sort_key, msg, _usage_error(diag_field, msg, phase="usage.overrides")))

    def _conflict_msg(safe_loc: str, is_known: bool) -> str:
        return (
            f"Conflicting parent/child overrides under '{safe_loc}'."
            if is_known
            else "Conflicting parent/child override keys."
        )

    for dotted_key, val in pairs:
        if not isinstance(dotted_key, str) or not dotted_key:
            _add_usage(field, field, "Override key must be a non-empty dotted string.")
            continue
        parts = dotted_key.split(".")
        if _has_invalid_dotted_segments(parts):
            _add_usage(dotted_key, field, "Invalid dotted override key syntax.")
            continue
        safe_key_field, key_is_known = safe_schema_location(dotted_key, fallback=field)
        if dotted_key in seen_keys:
            msg = (
                f"Duplicate override option for key '{safe_key_field}'."
                if key_is_known
                else "Duplicate override option key."
            )
            _add_usage(dotted_key, safe_key_field, msg)
            continue

        ancestor_conflict: str | None = None
        for idx in range(1, len(parts)):
            prefix = ".".join(parts[:idx])
            if prefix in seen_keys:
                ancestor_conflict = prefix
                break
        if ancestor_conflict is not None:
            safe_pref, pref_is_known = safe_schema_location(ancestor_conflict, fallback=field)
            _add_usage(ancestor_conflict, safe_pref, _conflict_msg(safe_pref, pref_is_known))
            continue

        cursor = root
        conflict_hit = False
        for idx, part in enumerate(parts[:-1]):
            if part not in cursor:
                nxt: dict[str, Any] = {}
                cursor[part] = nxt
                cursor = nxt
            elif isinstance(cursor[part], dict):
                cursor = cursor[part]
            else:
                prefix = ".".join(parts[: idx + 1])
                safe_pref, pref_is_known = safe_schema_location(prefix, fallback=field)
                _add_usage(prefix, safe_pref, _conflict_msg(safe_pref, pref_is_known))
                conflict_hit = True
                break
        if conflict_hit:
            continue
        leaf = parts[-1]
        if leaf in cursor:
            _add_usage(dotted_key, safe_key_field, _conflict_msg(safe_key_field, key_is_known))
            continue
        seen_keys.add(dotted_key)
        cursor[leaf] = val

    if usage_errs:
        usage_errs.sort(key=lambda item: (item[0], item[1]))
        raise usage_errs[0][2]
    return root


# ---------------------------------------------------------------------------
# Override immutability, defaults < base < overrides merge & provenance
# ---------------------------------------------------------------------------

def _check_immutable_overrides(
    overrides: Mapping[Any, Any],
    errs: _ErrorCollector,
) -> tuple[frozenset[str], bool]:
    """Record all immutable leaf & parent-replacement/clearing override violations in ``errs``.

    Returns ``(skip_top_sections, skip_eval_loss)`` so section validators do not emit
    duplicate errors on already-flagged non-mapping parent overrides.
    """
    skip_top: set[str] = set()
    skip_eval_loss = False

    def _walk(node: Mapping[Any, Any], prefix: str) -> None:
        nonlocal skip_eval_loss
        for k, v in _safe_sorted_items(node):
            if not isinstance(k, str) or not k:
                continue
            path = _append_source_key(prefix, k)
            if path in IMMUTABLE_OVERRIDE_PATHS:
                errs.add(
                    path,
                    f"Field '{path}' is a version or identity field and cannot be changed via overrides.",
                )
                continue
            if path in _IMMUTABLE_PARENT_PATHS and not isinstance(v, Mapping):
                errs.add(
                    path,
                    f"Field '{path}' contains version or identity fields and cannot be cleared or replaced via overrides.",
                )
                if path == "model":
                    errs.mark_source_path_blocker("model.weights_path")
                elif path == "problem":
                    errs.mark_source_path_blocker("problem")
                if not prefix:
                    skip_top.add(k)
                elif path == "eval.loss":
                    skip_eval_loss = True
                continue
            if isinstance(v, Mapping):
                _walk(v, path)

    _walk(overrides, "")
    return frozenset(skip_top), skip_eval_loss


def _deep_merge_with_sources(
    defaults: Mapping[str, Any],
    base: Mapping[str, Any],
    overrides: Mapping[str, Any],
    *,
    prefix: str = "",
    sources: dict[str, str],
) -> dict[str, Any]:
    """Merge dicts with strict ``overrides > base > defaults`` precedence and per-field provenance."""
    all_keys = sorted(set(defaults.keys()) | set(base.keys()) | set(overrides.keys()))
    merged: dict[str, Any] = {}
    for k in all_keys:
        path = _append_source_key(prefix, k)
        in_ov = k in overrides
        in_base = k in base
        in_def = k in defaults
        ov_v = overrides.get(k)
        base_v = base.get(k)
        def_v = defaults.get(k)

        if (
            isinstance(ov_v, Mapping)
            or (not in_ov and isinstance(base_v, Mapping))
            or (not in_ov and not in_base and isinstance(def_v, Mapping))
        ):
            if (in_ov and ov_v is None) or (not in_ov and in_base and base_v is None):
                merged[k] = None
                sources[path] = "override" if in_ov else "config"
            else:
                child = _deep_merge_with_sources(
                    def_v if isinstance(def_v, Mapping) else {},
                    base_v if isinstance(base_v, Mapping) else {},
                    ov_v if isinstance(ov_v, Mapping) else {},
                    prefix=path,
                    sources=sources,
                )
                merged[k] = child
                if not child:
                    if in_ov:
                        sources[path] = "override"
                    elif in_base:
                        sources[path] = "config"
                    elif in_def:
                        sources[path] = "default"
        elif in_ov:
            merged[k] = thaw_json_value(ov_v)
            sources[path] = "override"
        elif in_base:
            merged[k] = thaw_json_value(base_v)
            sources[path] = "config"
        elif in_def:
            merged[k] = thaw_json_value(def_v)
            sources[path] = "default"
    return merged


def _clear_mutually_exclusive_field(
    parent_map: dict[str, Any],
    key: str,
    full_path: str,
    sources: dict[str, str],
) -> None:
    """Clear a mutually-exclusive sibling field due to an override, pruning ghost descendants."""
    ghost_keys = _prune_source_descendants(sources, full_path)
    was_active = parent_map.get(key) is not None or bool(ghost_keys)
    parent_map[key] = None
    if was_active:
        sources[full_path] = "override"


def _record_curve_or_leaf_sources(
    raw_val: Any,
    eff_val: Any,
    path: str,
    src_tag: str,
    sources: dict[str, str],
) -> None:
    if isinstance(eff_val, Mapping) and isinstance(raw_val, Mapping):
        if not eff_val:
            sources[path] = src_tag
            return
        for k in sorted(eff_val.keys()):
            child_path = _append_source_key(path, k)
            if k in raw_val:
                _record_curve_or_leaf_sources(raw_val[k], eff_val[k], child_path, src_tag, sources)
            else:
                sources[child_path] = "default"
    else:
        sources[path] = src_tag


def _record_phase_nested_sources(
    raw_phase: Mapping[Any, Any],
    eff_phase: Mapping[str, Any],
    prefix: str,
    src_tag: str,
    sources: dict[str, str],
) -> None:
    for k in sorted(eff_phase.keys()):
        child_path = _append_source_key(prefix, k)
        if k in raw_phase:
            _record_curve_or_leaf_sources(raw_phase[k], eff_phase[k], child_path, src_tag, sources)
        else:
            sources[child_path] = "default"


def _record_states_nested_sources(
    raw_states: Sequence[Mapping[Any, Any]],
    eff_states: Sequence[Mapping[str, Any]],
    src_tag: str,
    sources: dict[str, str],
) -> None:
    for i, (raw_s, eff_s) in enumerate(zip(raw_states, eff_states)):
        sp = _append_source_index("problem.states", i)
        for k in sorted(eff_s.keys()):
            sk_path = _append_source_key(sp, k)
            if k == "chains":
                sources[sk_path] = src_tag if "chains" in raw_s else "default"
                raw_chains = raw_s.get("chains", [])
                for j, (raw_c, eff_c) in enumerate(zip(raw_chains, eff_s["chains"])):
                    cp = _append_source_index(sk_path, j)
                    for ck in sorted(eff_c.keys()):
                        ck_path = _append_source_key(cp, ck)
                        if ck == "templates":
                            sources[ck_path] = src_tag if "templates" in raw_c else "default"
                            raw_tpls = raw_c.get("templates", [])
                            for t_idx, (raw_t, eff_t) in enumerate(zip(raw_tpls, eff_c["templates"])):
                                tp = _append_source_index(ck_path, t_idx)
                                for tk in sorted(eff_t.keys()):
                                    sources[_append_source_key(tp, tk)] = src_tag if tk in raw_t else "default"
                        else:
                            sources[ck_path] = src_tag if ck in raw_c else "default"
            elif k == "design_bindings":
                sources[sk_path] = src_tag if "design_bindings" in raw_s else "default"
                raw_bs = raw_s.get("design_bindings", [])
                for b_idx, (raw_b, eff_b) in enumerate(zip(raw_bs, eff_s["design_bindings"])):
                    bp = _append_source_index(sk_path, b_idx)
                    for bk in sorted(eff_b.keys()):
                        sources[_append_source_key(bp, bk)] = src_tag if bk in raw_b else "default"
            elif k == "reference_structures":
                sources[sk_path] = src_tag if "reference_structures" in raw_s else "default"
                raw_refs = raw_s.get("reference_structures", {})
                for rname, eff_r in sorted(eff_s["reference_structures"].items()):
                    raw_r = raw_refs.get(rname, {}) if isinstance(raw_refs, Mapping) else {}
                    rp = _append_source_key(sk_path, rname)
                    for rk in sorted(eff_r.keys()):
                        rk_path = _append_source_key(rp, rk)
                        if rk in raw_r:
                            _record_curve_or_leaf_sources(raw_r[rk], eff_r[rk], rk_path, src_tag, sources)
                        else:
                            sources[rk_path] = "default"
            else:
                sources[sk_path] = src_tag if k in raw_s else "default"


# ---------------------------------------------------------------------------
# Compute policy resolution & merged section finalizers for resolve_config
# ---------------------------------------------------------------------------

def _precision_policy_for_tier(tier: PrecisionTier) -> PrecisionPolicy:
    """Return the canonical default ``PrecisionPolicy`` for ``tier``."""
    if tier == "native":
        return PrecisionPolicy.native_af3()
    if tier == "fast":
        return PrecisionPolicy.fast_af3()
    return PrecisionPolicy.balanced_af3()


def _resolve_compute_policy(
    effective: dict[str, Any],
    sources: dict[str, str],
    merged_errs: _ErrorCollector,
) -> PrecisionPolicy | None:
    """Apply compute defaults in place and record where the chosen tier came from.

    An explicit implementation determines its tier. Conflicts are recorded in
    ``merged_errs`` for normal field-ordered reporting instead of failing early.
    """
    model_eff = effective["model"]
    prec_eff = effective["precision"]
    tier_source = sources.get("precision.tier", "default")
    implementation_source = sources.get("model.implementation", "default")
    explicit_tier = tier_source in ("config", "override")
    explicit_impl = implementation_source in ("config", "override")
    has_explicit_cuda_precision = sources.get("model.cuda_grad_precision", "default") in ("config", "override")
    explicit_backend = (
        model_eff.get("compute_backend")
        if sources.get("model.compute_backend") in ("config", "override")
        else None
    )
    default_tier = resolve_default_precision_tier(
        explicit_precision_tier=explicit_tier,
        explicit_implementation=explicit_impl,
        explicit_cuda_grad_precision=has_explicit_cuda_precision,
        explicit_compute_backend=explicit_backend,
    )
    # Legacy backend-only and high-precision configurations keep their native defaults.
    if (
        not explicit_tier
        and not explicit_impl
        and not has_explicit_cuda_precision
        and (
            default_tier == "native"
            or prec_eff.get("model_compute_dtype", _schema_default("precision.model_compute_dtype")) != "bfloat16"
            or prec_eff.get(
                "model_weights_storage_dtype", _schema_default("precision.model_weights_storage_dtype")
            )
            == "float64"
        )
    ):
        prec_eff["tier"] = "native"

    if explicit_impl:
        raw_impl = model_eff["implementation"]
        derived_tier = tier_for_implementation(raw_impl)
        if implementation_source == "override" and tier_source != "override":
            prec_eff["tier"] = derived_tier
            sources["precision.tier"] = "override"
            explicit_tier = True
        elif not explicit_tier:
            prec_eff["tier"] = derived_tier
            sources["precision.tier"] = implementation_source
            explicit_tier = True
        elif prec_eff.get("tier") != derived_tier:
            merged_errs.add(
                "model.implementation",
                f"Conflicting precision.tier={prec_eff.get('tier')!r} and "
                f"model.implementation={raw_impl!r}: {raw_impl!r} requires precision.tier={derived_tier!r}.",
            )
    else:
        model_eff["implementation"] = default_implementation_for_tier(
            prec_eff.get("tier", DEFAULT_PRECISION_TIER)
        )

    precision_policy: PrecisionPolicy | None = None
    try:
        precision_policy = PrecisionPolicy(**dict(prec_eff))
    except (TypeError, ValueError) as exc:
        merged_errs.add("precision", f"Invalid precision policy ({type(exc).__name__}).", cause=exc)

    if precision_policy is not None:
        cuda_precision = (
            model_eff.get("cuda_grad_precision")
            if sources.get("model.cuda_grad_precision") in ("config", "override")
            else None
        )
        states_eff = (
            effective["problem"].get("states")
            if isinstance(effective.get("problem"), Mapping)
            else None
        )
        num_states_eff = len(states_eff) if isinstance(states_eff, list) and states_eff else None
        max_bucket_eff: int | None = None
        if isinstance(states_eff, list):
            buckets = [
                int(b)
                for st in states_eff
                if isinstance(st, Mapping) and isinstance(st.get("token_buckets"), list)
                for b in st["token_buckets"]
                if isinstance(b, int) and not isinstance(b, bool)
            ]
            if buckets:
                max_bucket_eff = max(buckets)
        if tier_for_implementation(model_eff["implementation"]) == precision_policy.tier:
            cuda_precision_valid = True
            if cuda_precision is not None and model_eff["implementation"] not in CUDA_IMPLEMENTATIONS:
                cuda_precision_valid = False
                merged_errs.add(
                    "model.cuda_grad_precision",
                    "model.cuda_grad_precision is only valid for CUDA implementations ['balanced_cuda', 'fast'].",
                )
            try:
                exec_plan = resolve_execution_plan(
                    precision_tier=precision_policy.tier,
                    execution_mode=model_eff.get("execution_mode", _schema_default("model.execution_mode")),
                    implementation=model_eff["implementation"],
                    explicit_compute_backend=explicit_backend,
                    explicit_precision_tier=explicit_tier,
                    explicit_implementation=explicit_impl,
                    cuda_grad_precision=cuda_precision if cuda_precision_valid else None,
                    num_states=num_states_eff,
                    max_token_bucket=max_bucket_eff,
                    vjp_mode=effective["run"].get("vjp_mode", _schema_default("run.vjp_mode")),
                )
                model_eff["compute_backend"] = exec_plan["effective_compute_backend"]
                model_eff["implementation"] = exec_plan["implementation"]
                # Store the implementation-specific default explicitly so a snapshot
                # retains the same precision when loaded by a later release.
                model_eff["cuda_grad_precision"] = exec_plan["effective_cuda_grad_precision"]
            except ValueError as exc:
                merged_errs.add("model.compute_backend", str(exc), cause=exc)
    return precision_policy


def _resolve_base_source(
    *,
    config_path: str | os.PathLike[str] | None,
    config: Mapping[str, Any] | None,
    base_dir: str | os.PathLike[str] | None,
    operation: Literal["run", "score"],
    request_version: Any,
) -> tuple[dict[str, Any], Path, Path]:
    """Validate source selection, resolve ``base_dir``, load/decode base, and check version."""
    if operation not in ("run", "score"):
        raise _usage_error("operation", "Unsupported config target operation; expected 'run' or 'score'.")
    has_path = config_path is not None
    has_map = config is not None and (not isinstance(config, Mapping) or len(config) > 0)
    if has_path and has_map:
        raise _usage_error(
            "config",
            "Provide at most one base configuration source (either config_path or config mapping, not both).",
        )
    if not has_path and config is None:
        raise _usage_error(
            "config",
            "A base configuration source (config_path or config mapping) is required.",
        )

    if base_dir is not None:
        raw_base_dir, base_dir_reason = validate_path_value(base_dir)
        if base_dir_reason is not None or raw_base_dir is None:
            raise _usage_error("base_dir", _invalid_path_message("base_dir", base_dir, base_dir_reason or "type"))
        try:
            override_origin_dir = Path(raw_base_dir).resolve()
        except ValueError as exc:
            raise _usage_error("base_dir", "base_dir is not a valid OS path.") from exc
        except (OSError, RuntimeError) as exc:
            raise _read_error(
                "base_dir",
                f"Cannot resolve base_dir: {type(exc).__name__}.",
                reason="io_error",
                phase="read.config",
            ) from exc
    else:
        override_origin_dir = Path.cwd().resolve()

    if has_path:
        assert config_path is not None
        raw_base_map, base_origin_dir = load_toml_config(config_path, field="config_path")
    else:
        if not isinstance(config, Mapping):
            raise _config_error("config", f"config must be a Mapping, got {type(config).__name__}.", phase="config.base")
        raw_base_map = dict(config)
        base_origin_dir = override_origin_dir

    # Version checks run strictly after READ, decode, and TOML syntax.
    validate_request_version(request_version, field="version", phase="config.version")
    if "version" not in raw_base_map:
        raise _config_error(
            "version",
            f"Missing required configuration field 'version'; expected {SCHEMA_VERSION}.",
            phase="config.version",
        )
    raw_ver = raw_base_map["version"]
    if not _is_int(raw_ver) or raw_ver != SCHEMA_VERSION:
        raise _config_error(
            "version",
            f"Unsupported configuration version; only version {SCHEMA_VERSION} is supported (no implicit migration).",
            phase="config.version",
        )
    return raw_base_map, base_origin_dir, override_origin_dir


def _validate_and_materialize_overrides(
    *,
    overrides: Mapping[str, Any] | None,
    validated_base: Mapping[str, Any],
    override_origin_dir: Path,
    operation: Literal["run", "score"],
    base_errs: _ErrorCollector,
    defer_raise: bool,
) -> tuple[dict[str, Any], dict[Any, Any], _ErrorCollector | None]:
    """Decode deferred literals, enforce immutability, and validate override sections."""
    if overrides is None:
        return {}, {}, None
    if not isinstance(overrides, Mapping):
        base_errs.raise_first()
        raise _config_error(
            "overrides",
            f"overrides must be a Mapping, got {type(overrides).__name__}.",
            phase="config.overrides",
        )
    if not overrides:
        return {}, {}, None

    effective_base_opt_id = (
        validated_base["optimizer"]["id"]
        if isinstance(validated_base.get("optimizer"), Mapping) and "id" in validated_base["optimizer"]
        else str(_schema_default("optimizer.id"))
    )

    ov_errs = _ErrorCollector("config.overrides")
    materialized_overrides, _had_deferred_err = _materialize_deferred_overrides(overrides, ov_errs)
    skip_top, skip_eval_loss = _check_immutable_overrides(materialized_overrides, ov_errs)
    ov_for_val = dict(materialized_overrides)
    injected_sched_kind = False
    if (
        "schedule" in ov_for_val
        and isinstance(ov_for_val["schedule"], Mapping)
        and "kind" not in ov_for_val["schedule"]
    ):
        base_sched_kind = (
            validated_base.get("schedule", {}).get("kind", _schema_default("schedule.kind"))
            if isinstance(validated_base.get("schedule"), Mapping)
            else _schema_default("schedule.kind")
        )
        ov_for_val["schedule"] = {"kind": base_sched_kind, **dict(ov_for_val["schedule"])}
        injected_sched_kind = True

    validated_overrides = _validate_document_sections(
        ov_for_val,
        override_origin_dir,
        ov_errs,
        operation=operation,
        effective_opt_id=effective_base_opt_id,
        skip_sections=skip_top,
        skip_eval_loss=skip_eval_loss,
        is_override=True,
    )
    if injected_sched_kind and "schedule" in validated_overrides:
        validated_overrides["schedule"].pop("kind", None)
    if not defer_raise:
        ov_errs.raise_first()
    return validated_overrides, materialized_overrides, ov_errs


def _finalize_loss_table(
    table: dict[str, Any],
    prefix: str,
    sources: dict[str, str],
    merged_errs: _ErrorCollector,
) -> None:
    """Enforce required keys and materialize CONFIG_SCHEMA defaults for ``[loss]`` or ``[eval.loss]``."""
    for req_k in ("id", "version"):
        if req_k not in table:
            merged_errs.add(f"{prefix}.{req_k}", f"[{prefix}] requires '{req_k}'.")
    for opt_k in ("params", "direction", "comparability_scope"):
        if opt_k not in table:
            table[opt_k] = _schema_default(f"{prefix}.{opt_k}")
            sources.setdefault(_append_source_key(prefix, opt_k), "default")
    if table:
        sources.pop(prefix, None)


def _finalize_loss_and_optimizer_sections(
    effective: dict[str, Any],
    sources: dict[str, str],
    merged_errs: _ErrorCollector,
    *,
    operation: Literal["run", "score"],
    allow_missing_loss: bool,
    allow_missing_optimizer: bool,
) -> None:
    eval_loss_cfg = effective["eval"].get("loss")
    if eval_loss_cfg is not None:
        _finalize_loss_table(eval_loss_cfg, "eval.loss", sources, merged_errs)

    if "loss" in effective and isinstance(effective["loss"], Mapping):
        _finalize_loss_table(effective["loss"], "loss", sources, merged_errs)
    elif not allow_missing_loss and (operation == "run" or eval_loss_cfg is None):
        merged_errs.add("loss", "Configuration requires a [loss] section (or [eval.loss] for score).")

    if "optimizer" in effective and isinstance(effective["optimizer"], Mapping):
        opt_cfg = effective["optimizer"]
        for req_k in ("id", "version"):
            if req_k not in opt_cfg:
                merged_errs.add(f"optimizer.{req_k}", f"[optimizer] requires '{req_k}'.")
        if "params" not in opt_cfg:
            opt_cfg["params"] = _schema_default("optimizer.params")
            sources.setdefault("optimizer.params", "default")
        if opt_cfg.get("id") in BUILTIN_OPTIMIZER_IDS:
            opt_id = opt_cfg["id"]
            if opt_cfg.get("version") != "1.0.0":
                merged_errs.add(
                    "optimizer.version",
                    f"Built-in optimizer '{opt_id}' only supports version '1.0.0'.",
                )
            if opt_cfg.get("state_version") is not None and opt_cfg["state_version"] != 1:
                merged_errs.add(
                    "optimizer.state_version",
                    f"Built-in optimizer '{opt_id}' requires state_version=1.",
                )
            defaults_map = _BUILTIN_SGD_DEFAULTS if opt_id == "hallucination_lab.sgd" else _BUILTIN_ADAM_DEFAULTS
            merged_opt_params = dict(opt_cfg["params"])
            for pk, pdef in sorted(defaults_map.items()):
                if pk not in merged_opt_params:
                    merged_opt_params[pk] = thaw_json_value(pdef)
                    sources.setdefault(_append_source_key("optimizer.params", pk), "default")
            if merged_opt_params:
                sources.pop("optimizer.params", None)
            if (
                opt_id == "hallucination_lab.sgd"
                and merged_opt_params.get("nesterov")
                and merged_opt_params.get("momentum") == 0.0
            ):
                merged_errs.add(
                    "optimizer.params.nesterov",
                    "SGDOptimizer nesterov=True requires momentum > 0.",
                )
            opt_cfg["params"] = merged_opt_params
    elif not allow_missing_optimizer and operation == "run":
        merged_errs.add("optimizer", "Configuration requires an [optimizer] section.")


def _finalize_problem_section(
    effective: dict[str, Any],
    precision_policy: PrecisionPolicy | None,
    merged_errs: _ErrorCollector,
) -> None:
    prob_eff = effective["problem"]
    declared_dv = prob_eff.get("design_vars")
    declared_var_set = set(declared_dv.keys()) if isinstance(declared_dv, Mapping) else set()
    init_seqs_eff = prob_eff.get("init_sequences")
    if isinstance(init_seqs_eff, Mapping):
        unknown_init_seq_vids = sorted(k for k in init_seqs_eff.keys() if k not in declared_var_set)
        if unknown_init_seq_vids:
            merged_errs.add(
                "problem.init_sequences",
                "problem.init_sequences contains unknown design variable identifier(s) not declared in problem.design_vars.",
                sort_key=f"problem.init_sequences.{unknown_init_seq_vids[0]}",
            )

    init_mode_eff = prob_eff["init_mode"]
    if init_mode_eff == "explicit":
        if prob_eff.get("init_vars") is None and prob_eff.get("init_vars_path") is None:
            merged_errs.add(
                "problem.init_vars",
                "problem.init_mode='explicit' requires 'problem.init_vars' or 'problem.init_vars_path'.",
            )

    # Active initial-variable coefficient pre-cast param_dtype finiteness & domain check
    if precision_policy is not None and declared_var_set:
        p_dtype = precision_policy.param_dtype
        if init_mode_eff == "explicit":
            inline_iv = prob_eff.get("init_vars")
            if isinstance(inline_iv, Mapping):
                for vid, rows in _safe_sorted_items(inline_iv):
                    if not isinstance(rows, (list, tuple)):
                        continue
                    for r_idx, row in enumerate(rows):
                        if not isinstance(row, (list, tuple)):
                            continue
                        for c_idx, elem in enumerate(row):
                            if _converts_nonfinite_in_param_dtype(elem, p_dtype):
                                merged_errs.add(
                                    "problem.init_vars",
                                    (
                                        f"problem.init_vars entry at [{r_idx}][{c_idx}] overflows to non-finite in "
                                        f"precision.param_dtype={p_dtype!r}; use finite representable values "
                                        f"or higher precision (e.g. 'float32'/'float64')."
                                    ),
                                    sort_key=f"problem.init_vars.{vid}[{r_idx}][{c_idx}]",
                                )
        elif init_mode_eff == "sequence":
            logit_v = _safe_to_finite_float(prob_eff.get("init_sequence_logit"))
            if logit_v is None or _converts_nonfinite_in_param_dtype(logit_v, p_dtype):
                merged_errs.add(
                    "problem.init_sequence_logit",
                    (
                        f"problem.init_sequence_logit overflows to non-finite when cast to "
                        f"precision.param_dtype={p_dtype!r}; use a finite representable value "
                        f"or higher precision (e.g. 'float32'/'float64')."
                    ),
                )
        elif init_mode_eff == "random":
            std_v = _safe_to_finite_float(prob_eff.get("init_std"))
            if std_v is None or std_v < 0.0 or _converts_nonfinite_in_param_dtype(std_v, p_dtype):
                merged_errs.add(
                    "problem.init_std",
                    (
                        f"problem.init_std is not finite/non-negative when cast to "
                        f"precision.param_dtype={p_dtype!r}; use a finite representable value >= 0 "
                        f"or higher precision (e.g. 'float32'/'float64')."
                    ),
                )

    if "states" not in prob_eff or not prob_eff["states"]:
        merged_errs.add("problem.states", "Configuration requires non-empty 'problem.states'.")

    # Fixed MSA strategy requires msa_crop_size >= model.num_msa for every state.
    model_eff = effective.get("model")
    if (
        isinstance(model_eff, Mapping)
        and model_eff.get("msa_sampling") == "fixed"
        and _is_int(model_eff.get("num_msa"))
    ):
        eff_num_msa = int(model_eff["num_msa"])
        prob_states_eff = prob_eff.get("states", [])
        if isinstance(prob_states_eff, list):
            for si, st in enumerate(prob_states_eff):
                if not isinstance(st, Mapping):
                    continue
                crop_sz = st.get("msa_crop_size")
                if _is_int(crop_sz) and crop_sz < eff_num_msa:
                    merged_errs.add(
                        f"problem.states[{si}].msa_crop_size",
                        (
                            f"problem.states[{si}].msa_crop_size ({crop_sz}) must be >= model.num_msa "
                            f"({eff_num_msa}) when model.msa_sampling='fixed'."
                        ),
                    )


_PRESET_ITER_KEYS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType({
    "colabdesign_3stage": ("soft_iters", "temp_iters", "hard_iters"),
    "bindcraft2_3stage": ("logit_iters", "anneal_iters", "hard_iters"),
    "switchcraft_4stage": ("warmup_iters", "explore_iters", "anneal_iters", "hard_iters"),
})


def _finalize_schedule_section(
    effective: dict[str, Any],
    sources: dict[str, str],
    merged_errs: _ErrorCollector,
    *,
    raw_base_map: Mapping[str, Any],
    validated_overrides: Mapping[str, Any],
    materialized_overrides: Mapping[Any, Any],
    operation: Literal["run", "score"],
) -> None:
    if "schedule" not in effective or not isinstance(effective["schedule"], Mapping):
        if operation == "run":
            merged_errs.add("schedule", "Optimization run requires a [schedule] section.")
        return

    sched = effective["schedule"]
    model_eff = effective["model"]
    is_cuda_impl = isinstance(model_eff, Mapping) and model_eff.get("implementation") in CUDA_IMPLEMENTATIONS

    if "kind" not in sched:
        sched["kind"] = _schema_default("schedule.kind")
        sources.setdefault("schedule.kind", "default")
    sched_kind = sched["kind"]

    if sched.get("adaptive_plateau") is not None and isinstance(sched["adaptive_plateau"], Mapping):
        ap = sched["adaptive_plateau"]
        for ak, adef in sorted(_schema_defaults_map("schedule.adaptive_plateau").items()):
            if ak not in ap:
                ap[ak] = adef
                sources.setdefault(_append_source_key("schedule.adaptive_plateau", ak), "default")
        if ap:
            sources.pop("schedule.adaptive_plateau", None)

    if sched_kind == "phased":
        if "terminal_rule" not in sched:
            sched["terminal_rule"] = _schema_default("schedule.terminal_rule")
            sources.setdefault("schedule.terminal_rule", "default")
        phases = sched.get("phases", [])
        term_spec = sched.get("terminal_spec")
        if isinstance(phases, list):
            if "phases" in validated_overrides.get("schedule", {}):
                raw_phases_src = materialized_overrides["schedule"]["phases"]  # type: ignore[index]
                phases_tag = "override"
            else:
                raw_phases_src = raw_base_map.get("schedule", {}).get("phases", [])
                phases_tag = "config"
            if isinstance(raw_phases_src, (list, tuple)):
                for i, (rp, ep) in enumerate(zip(raw_phases_src, phases)):
                    if isinstance(rp, Mapping) and isinstance(ep, Mapping):
                        _record_phase_nested_sources(
                            rp, ep, _append_source_index("schedule.phases", i), phases_tag, sources
                        )
        if isinstance(term_spec, dict):
            if "phase_id" not in term_spec:
                merged_errs.add("schedule.terminal_spec.phase_id", "schedule.terminal_spec requires non-empty 'phase_id'.")
            for pk, pdef in sorted(_schema_defaults_map("schedule.phases[]").items()):
                if pk not in term_spec:
                    term_spec[pk] = pdef
                    sources.setdefault(_append_source_key("schedule.terminal_spec", pk), "default")
            for ck in sorted(_PHASE_CURVE_BOUNDS.keys()):
                cval = term_spec.get(ck)
                if isinstance(cval, dict):
                    mat_curve = _materialize_and_validate_curve(
                        cval,
                        _append_source_key("schedule.terminal_spec", ck),
                        merged_errs,
                        sources=sources,
                    )
                    if mat_curve is not _INVALID:
                        term_spec[ck] = mat_curve
            if term_spec:
                sources.pop("schedule.terminal_spec", None)
            _check_phase_mode_consistency(term_spec, "schedule.terminal_spec", merged_errs, terminal_only=True)
        if is_cuda_impl:
            if isinstance(phases, list):
                for i, ep in enumerate(phases):
                    if isinstance(ep, dict):
                        rgm_key = _append_source_key(_append_source_index("schedule.phases", i), "recycle_grad_mode")
                        if sources.get(rgm_key) == "default":
                            ep["recycle_grad_mode"] = "last_only"
            if isinstance(term_spec, dict) and sources.get("schedule.terminal_spec.recycle_grad_mode") == "default":
                term_spec["recycle_grad_mode"] = "last_only"
        _check_last_phase_end_consistency(sched, merged_errs)
        if operation == "run":
            if not phases and term_spec is None:
                merged_errs.add(
                    "schedule.phases",
                    "Phased schedule requires non-empty 'schedule.phases' or explicit 'schedule.terminal_spec'.",
                )
            if sched["terminal_rule"] == "explicit" and term_spec is None:
                merged_errs.add(
                    "schedule.terminal_spec",
                    "schedule.terminal_rule='explicit' requires 'schedule.terminal_spec'.",
                )
    else:
        if sched_kind == "constant" and operation == "run" and "total_steps" not in sched:
            merged_errs.add("schedule.total_steps", "constant schedule requires 'schedule.total_steps'.")
        for pk, pdef in sorted(_schema_defaults_map(f"schedule.{sched_kind}").items()):
            if pk not in sched:
                sched[pk] = pdef
                sources.setdefault(_append_source_key("schedule", pk), "default")
        if is_cuda_impl and sources.get("schedule.recycle_grad_mode") == "default":
            sched["recycle_grad_mode"] = "last_only"
        if sched_kind == "constant":
            _check_phase_mode_consistency(sched, "schedule", merged_errs, terminal_only=True)

    if sched:
        sources.pop("schedule", None)
        if operation == "run":
            iter_keys = _PRESET_ITER_KEYS.get(sched_kind)
            if iter_keys is not None:
                total_preset_iters = sum(
                    int(sched.get(ik, 0)) for ik in iter_keys if _is_int(sched.get(ik, 0))
                )
                if total_preset_iters <= 0:
                    merged_errs.add(
                        "schedule",
                        (
                            f"schedule.kind='{sched_kind}' requires at least one stage with iters > 0 "
                            f"(use kind='constant' with total_steps=0 or kind='phased' with "
                            f"terminal_spec for 0-step evaluation)."
                        ),
                    )


def resolve_config(
    *,
    config_path: str | os.PathLike[str] | None = None,
    config: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
    base_dir: str | os.PathLike[str] | None = None,
    operation: Literal["run", "score"] = "run",
    allow_missing_loss: bool = False,
    allow_missing_optimizer: bool = False,
    request_version: Any = SCHEMA_VERSION,
    _pre_merged_read_hook: Callable[..., None] | None = None,
    _extra_merged_check_hook: Callable[[Mapping[str, Any], PrecisionPolicy | None, _ErrorCollector], None] | None = None,
) -> ResolvedConfig:
    """Resolve and validate a full v1 configuration (UTF-8 TOML or typed mapping)."""
    # 1. Source selection, base_dir, READ -> decode -> syntax -> version
    raw_base_map, base_origin_dir, override_origin_dir = _resolve_base_source(
        config_path=config_path,
        config=config,
        base_dir=base_dir,
        operation=operation,
        request_version=request_version,
    )

    # 2. Validate raw base sections (collect errors without early raise when a READ hook is supplied)
    base_errs = _ErrorCollector("config.base")
    validated_base = _validate_document_sections(
        raw_base_map,
        base_origin_dir,
        base_errs,
        operation=operation,
    )
    if _pre_merged_read_hook is None:
        base_errs.raise_first()

    # 3. Validate overrides (deferred literal decode, immutability, section schema checks)
    validated_overrides, materialized_overrides, ov_errs = _validate_and_materialize_overrides(
        overrides=overrides,
        validated_base=validated_base,
        override_origin_dir=override_origin_dir,
        operation=operation,
        base_errs=base_errs,
        defer_raise=_pre_merged_read_hook is not None,
    )

    # 4. Merge defaults < base < overrides with per-field provenance
    defaults = _default_config_tree()
    sources: dict[str, str] = {}
    base_for_merge = dict(validated_base)
    if (
        isinstance(validated_overrides.get("schedule"), Mapping)
        and "kind" in validated_overrides["schedule"]
        and isinstance(validated_base.get("schedule"), Mapping)
        and validated_base["schedule"].get("kind", _schema_default("schedule.kind"))
        != validated_overrides["schedule"]["kind"]
    ):
        base_for_merge.pop("schedule", None)
    effective = _deep_merge_with_sources(defaults, base_for_merge, validated_overrides, sources=sources)

    # Clear mutually-exclusive problem.init_vars / init_vars_path siblings overridden from the opposite side
    prob_ov = validated_overrides.get("problem", {})
    if "init_vars" in prob_ov and prob_ov["init_vars"] is not None:
        _clear_mutually_exclusive_field(effective["problem"], "init_vars_path", "problem.init_vars_path", sources)
    if "init_vars_path" in prob_ov and prob_ov["init_vars_path"] is not None:
        _clear_mutually_exclusive_field(effective["problem"], "init_vars", "problem.init_vars", sources)
    if (
        ov_errs is not None
        and effective.get("problem", {}).get("init_vars_path") is not None
        and isinstance(overrides, Mapping)
        and isinstance(overrides.get("problem"), Mapping)
        and "init_vars" in overrides["problem"]
        and overrides["problem"]["init_vars"] is not None
        and "init_vars" not in prob_ov
    ):
        ov_errs.mark_source_path_blocker("problem.init_vars_path")

    # 5. Pre-merged source-file READ hook, then raise strict base -> overrides precedence
    if _pre_merged_read_hook is not None:
        blockers = base_errs.source_path_blockers + (ov_errs.source_path_blockers if ov_errs is not None else ())
        _pre_merged_read_hook(effective, blocked_paths=blockers)
    base_errs.raise_first()
    if ov_errs is not None:
        ov_errs.raise_first()

    # Record nested per-field provenance for problem.states once base & overrides are valid
    if "states" in effective.get("problem", {}) and isinstance(effective["problem"]["states"], list):
        if "states" in prob_ov:
            raw_states_src = materialized_overrides["problem"]["states"]  # type: ignore[index]
            states_tag = "override"
        else:
            raw_states_src = raw_base_map.get("problem", {}).get("states", [])
            states_tag = "config"
        if isinstance(raw_states_src, (list, tuple)):
            _record_states_nested_sources(raw_states_src, effective["problem"]["states"], states_tag, sources)

    # 6. Merged cross-field finalization, compute policy & built-in optimizer precision guard
    merged_errs = _ErrorCollector("config.merged")
    _finalize_loss_and_optimizer_sections(
        effective,
        sources,
        merged_errs,
        operation=operation,
        allow_missing_loss=allow_missing_loss,
        allow_missing_optimizer=allow_missing_optimizer,
    )
    precision_policy = _resolve_compute_policy(effective, sources, merged_errs)
    _finalize_problem_section(effective, precision_policy, merged_errs)
    if operation == "run" and not effective["run"]["retain_distograms"]:
        merged_errs.add(
            "run.retain_distograms",
            "Persistent run requires run.retain_distograms=true so final and best always preserve per-state Distograms.",
        )
    _finalize_schedule_section(
        effective,
        sources,
        merged_errs,
        raw_base_map=raw_base_map,
        validated_overrides=validated_overrides,
        materialized_overrides=materialized_overrides,
        operation=operation,
    )
    if operation == "run" and precision_policy is not None:
        _collect_builtin_optimizer_precision_errors(effective, merged_errs)
    if _extra_merged_check_hook is not None:
        _extra_merged_check_hook(effective, precision_policy, merged_errs)

    merged_errs.raise_first()
    assert precision_policy is not None

    # 7. Freeze canonical ResolvedConfig & compute config_digest
    effective["precision"] = _precision_policy_to_dict(precision_policy, include_default_tier=True)
    raw_snapshot = _canonicalize_raw(raw_base_map)
    effective_frozen = freeze_json_value(effective)
    return ResolvedConfig(
        raw=freeze_json_value(raw_snapshot),
        effective=effective_frozen,
        sources=MappingProxyType(dict(sorted(sources.items()))),
        precision_policy=precision_policy,
        config_digest=sha256_canonical_json(effective_frozen),
        version=SCHEMA_VERSION,
    )


# ---------------------------------------------------------------------------
# Typed configuration for the in-memory API (shares CONFIG_SCHEMA defaults)
# ---------------------------------------------------------------------------

_RUN_CONFIG_FIELDS: Final[tuple[str, ...]] = (
    "version",
    "root_seed",
    "eval_seed",
    "precision_policy",
    "eval_atomic_feature_mode",
    "eval_recycle_count",
    "eval_rng_policy",
    "vjp_mode",
    "return_aux_embeddings",
    "retain_distograms",
    "remat_pairformer",
    "remat_recycle",
    "msa_sampling",
    "num_msa",
    "implementation",
    "execution_mode",
    "cuda_grad_precision",
    "compute_backend",
    "model_weights_path",
    "model_name",
)
_RUN_CONFIG_FIELD_SET: Final[frozenset[str]] = frozenset(_RUN_CONFIG_FIELDS)
_IMMUTABLE_OVERRIDE_FIELDS: Final[frozenset[str]] = frozenset({"version", "model_name"})

# Table-driven field validation specs for RunConfig (sharing allowed sets with CONFIG_SCHEMA).
# Enum spec: (allowed_values, nullable, include_got_repr)
_RUN_CONFIG_ENUM_SPECS: Final[Mapping[str, tuple[frozenset[str], bool, bool]]] = MappingProxyType({
    "eval_atomic_feature_mode": (_ALLOWED_ATOMIC_MODES, False, False),
    "eval_rng_policy": (_ALLOWED_EVAL_RNG_POLICIES, False, False),
    "vjp_mode": (_ALLOWED_VJP_MODES, False, False),
    "msa_sampling": (VALID_MSA_SAMPLING_MODES, False, True),
    "implementation": (VALID_IMPLEMENTATIONS, True, True),
    "execution_mode": (VALID_EXECUTION_MODES, False, True),
    "cuda_grad_precision": (VALID_CUDA_GRAD_PRECISIONS, True, False),
    "compute_backend": (VALID_COMPUTE_BACKENDS, True, True),
})
_RUN_CONFIG_BOOL_FIELDS: Final[frozenset[str]] = frozenset({
    "return_aux_embeddings",
    "retain_distograms",
    "remat_pairformer",
    "remat_recycle",
})


def _precision_policy_to_dict(
    policy: PrecisionPolicy,
    *,
    include_default_tier: bool = False,
) -> dict[str, Any]:
    policy.verify_digest()
    out = {
        "version": policy.version,
        "param_dtype": policy.param_dtype,
        "model_weights_storage_dtype": policy.model_weights_storage_dtype,
        "model_compute_dtype": policy.model_compute_dtype,
        "output_dtype": policy.output_dtype,
        "loss_dtype": policy.loss_dtype,
        "matmul_precision": policy.matmul_precision,
        "flash_attention_implementation": policy.flash_attention_implementation,
        "use_glu_kernel": policy.use_glu_kernel,
        "index_dtype": policy.index_dtype,
        "mask_dtype": policy.mask_dtype,
        "policy_digest": policy.policy_digest,
    }
    if include_default_tier or policy.tier != "native":
        out["tier"] = policy.tier
    return out


def _coerce_precision_policy(value: Any, *, field: str = "precision_policy") -> PrecisionPolicy:
    if isinstance(value, PrecisionPolicy):
        try:
            value.verify_digest()
        except ValueError as exc:
            raise _config_error(field, f"Invalid PrecisionPolicy ({type(exc).__name__}).") from exc
        return value
    if isinstance(value, Mapping):
        allowed = {f.name for f in dataclasses.fields(PrecisionPolicy)}
        unknown = sorted(str(k) for k in value.keys() if not isinstance(k, str) or k not in allowed)
        if unknown:
            raise _config_error(field, f"Unknown PrecisionPolicy key in '{field}'.")
        if "version" in value and (isinstance(value["version"], bool) or value["version"] != SCHEMA_VERSION):
            raise _config_error(
                f"{field}.version",
                f"Unsupported PrecisionPolicy version; expected {SCHEMA_VERSION}.",
            )
        try:
            return PrecisionPolicy(**dict(value))
        except (TypeError, ValueError) as exc:
            raise _config_error(field, f"Invalid PrecisionPolicy ({type(exc).__name__}).") from exc
    raise _config_error(
        field,
        f"precision_policy must be a PrecisionPolicy or Mapping, got {type(value).__name__}.",
    )


def _validate_field_value(name: str, value: Any, *, phase: str = "config") -> Any:
    if name == "version":
        if not _is_int(value) or value != SCHEMA_VERSION:
            raise _config_error(
                "version",
                f"Unsupported config version; only version {SCHEMA_VERSION} is supported.",
                phase=phase,
            )
        return value
    if name == "precision_policy":
        return _coerce_precision_policy(value, field=name)
    if name in _RUN_CONFIG_BOOL_FIELDS:
        if not isinstance(value, bool):
            raise _config_error(name, f"{name} must be bool, got {type(value).__name__}.", phase=phase)
        return value
    enum_spec = _RUN_CONFIG_ENUM_SPECS.get(name)
    if enum_spec is not None:
        allowed, nullable, include_got = enum_spec
        if nullable and value is None:
            return None
        if not isinstance(value, str) or value not in allowed:
            if name == "cuda_grad_precision":
                msg = f"{name} must be one of {sorted(allowed)} or None."
            elif include_got:
                msg = f"{name} must be one of {sorted(allowed)}, got {value!r}."
            else:
                msg = f"{name} must be one of {sorted(allowed)}."
            raise _config_error(name, msg, phase=phase)
        return value
    if name == "root_seed":
        if not _is_int(value):
            raise _config_error(name, f"root_seed must be int, got {type(value).__name__}.", phase=phase)
        iv = int(value)
        if _exceeds_int_str_digits_limit(iv):
            raise _config_error(name, f"{name} exceeds the supported integer decimal digit limit.", phase=phase)
        return iv
    if name == "eval_seed":
        if value is None:
            return None
        if not _is_int(value):
            raise _config_error(name, f"eval_seed must be int or None, got {type(value).__name__}.", phase=phase)
        iv = int(value)
        if _exceeds_int_str_digits_limit(iv):
            raise _config_error(name, f"{name} exceeds the supported integer decimal digit limit.", phase=phase)
        return iv
    if name == "eval_recycle_count":
        if not _is_int(value) or value < 0:
            raise _config_error(name, "eval_recycle_count must be int >= 0.", phase=phase)
        iv = int(value)
        if _exceeds_int_str_digits_limit(iv):
            raise _config_error(name, f"{name} exceeds the supported integer decimal digit limit.", phase=phase)
        return iv
    if name == "num_msa":
        if value is None:
            return None
        if not _is_int(value) or value < 1:
            raise _config_error(name, f"num_msa must be int >= 1 or None, got {value!r}.", phase=phase)
        iv = int(value)
        if _exceeds_int_str_digits_limit(iv):
            raise _config_error(name, f"{name} exceeds the supported integer decimal digit limit.", phase=phase)
        return iv
    if name == "model_weights_path":
        if value is None:
            return None
        raw, reason = validate_path_value(value)
        if reason is not None or raw is None:
            raise _config_error(name, _invalid_path_message(name, value, reason or "type"), phase=phase)
        return raw
    if name == "model_name":
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise _config_error(name, f"{name} must be a non-empty str or None.", phase=phase)
        return value
    raise _config_error("config", "Unknown configuration field in 'config'.", phase=phase)


def _validate_mapping_fields(
    mapping: Mapping[Any, Any],
    *,
    phase: str,
    forbid_immutable: bool = False,
) -> dict[str, Any]:
    if not isinstance(mapping, Mapping):
        raise _config_error(
            phase,
            f"Configuration source must be a Mapping, got {type(mapping).__name__}.",
            phase=phase,
        )
    if not forbid_immutable and "version" in mapping:
        _validate_field_value("version", mapping["version"], phase="config.version")
    errs = _ErrorCollector(phase)
    validated: dict[str, Any] = {}
    for key, val in _safe_sorted_items(mapping):
        if not isinstance(key, str) or not key:
            errs.add(phase, f"{phase} keys must be non-empty strings, got {type(key).__name__}.")
            continue
        if forbid_immutable and key in _IMMUTABLE_OVERRIDE_FIELDS:
            errs.add(key, f"Field '{key}' cannot be changed via overrides.")
            continue
        if key not in _RUN_CONFIG_FIELD_SET:
            safe_loc = "overrides" if phase == "config.overrides" else "config"
            errs.add(safe_loc, f"Unknown configuration field in '{safe_loc}'.", sort_key=key)
            continue
        try:
            validated[key] = _validate_field_value(key, val, phase=phase)
        except HallucinationLabError as exc:
            errs.add(exc.diagnostic.field, exc.diagnostic.message, cause=exc.__cause__)
    errs.raise_first()
    return validated


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunConfig:
    """Typed configuration for ``check_problem``, ``score_candidate``, and ``run_in_memory``.

    Shared defaults come directly from ``CONFIG_SCHEMA`` (``_config_schema.py``).
    Intentional in-memory differences:
    * ``retain_distograms`` defaults to ``False`` (persistent runs require ``True``).
    * ``num_msa`` defaults to ``None`` (in-memory callers may supply a pre-built problem).
    * ``precision_policy``, ``implementation``, ``cuda_grad_precision``, and
      ``compute_backend`` default to ``None`` so ``__post_init__`` derives them
      from the shared ``contracts`` execution-plan rules.
    """

    version: int = SCHEMA_VERSION
    root_seed: int = _schema_default("run.root_seed")
    eval_seed: int | None = _schema_default("run.eval_seed")
    precision_policy: PrecisionPolicy | None = None
    eval_atomic_feature_mode: AtomicFeatureMode = _schema_default("eval.atomic_feature_mode")
    eval_recycle_count: int = _schema_default("eval.recycle_count")
    eval_rng_policy: EvalRngPolicy = _schema_default("eval.rng_policy")
    vjp_mode: MultistateVjpMode = _schema_default("run.vjp_mode")
    return_aux_embeddings: bool = _schema_default("run.return_aux_embeddings")
    retain_distograms: bool = False
    remat_pairformer: bool = _schema_default("model.remat_pairformer")
    remat_recycle: bool = _schema_default("model.remat_recycle")
    msa_sampling: MsaSamplingMode = _schema_default("model.msa_sampling")
    num_msa: int | None = None
    implementation: Implementation | None = None
    execution_mode: ExecutionMode = _schema_default("model.execution_mode")
    # Forward and backward use the same final-pass precision. If omitted,
    # balanced_cuda selects TF32 and fast selects BF16. Only CUDA paths
    # accept an explicit value (tf32, bf16 or fp32).
    cuda_grad_precision: CudaGradPrecision | None = _schema_default("model.cuda_grad_precision")
    compute_backend: ComputeBackend | None = None
    model_weights_path: str | None = _schema_default("model.weights_path")
    model_name: str | None = _schema_default("model.model_name")

    def __post_init__(self) -> None:
        raw_pp = self.precision_policy
        raw_impl = _validate_field_value("implementation", self.implementation)
        raw_cgp = _validate_field_value("cuda_grad_precision", self.cuda_grad_precision)
        raw_cb = _validate_field_value("compute_backend", self.compute_backend)
        object.__setattr__(self, "_explicit_precision_policy", raw_pp is not None)
        object.__setattr__(self, "_explicit_implementation", raw_impl is not None)
        object.__setattr__(self, "_explicit_cuda_grad_precision", raw_cgp is not None)
        object.__setattr__(self, "_explicit_compute_backend", raw_cb is not None)
        object.__setattr__(self, "implementation", raw_impl)
        if raw_pp is None:
            if raw_impl is not None:
                resolved_tier: PrecisionTier = tier_for_implementation(raw_impl)
            else:
                resolved_tier = resolve_default_precision_tier(
                    explicit_precision_tier=False,
                    explicit_implementation=False,
                    explicit_cuda_grad_precision=(raw_cgp is not None),
                    explicit_compute_backend=raw_cb,
                )
            object.__setattr__(self, "precision_policy", _precision_policy_for_tier(resolved_tier))
        for field_name in _RUN_CONFIG_FIELDS:
            coerced = _validate_field_value(field_name, getattr(self, field_name))
            object.__setattr__(self, field_name, coerced)
        try:
            _, eff_impl = resolve_tier_and_implementation(
                precision_tier=self.precision_policy.tier,
                implementation=self.implementation,
            )
        except ValueError as exc:
            raise _config_error("implementation", str(exc)) from exc
        object.__setattr__(self, "implementation", eff_impl)
        if raw_cgp is not None and eff_impl not in CUDA_IMPLEMENTATIONS:
            raise _config_error(
                "cuda_grad_precision",
                "cuda_grad_precision is only valid for CUDA implementations ['balanced_cuda', 'fast'].",
            )
        try:
            plan = resolve_execution_plan(
                precision_tier=self.precision_policy.tier,
                execution_mode=self.execution_mode,
                implementation=eff_impl,
                explicit_compute_backend=self.compute_backend,
                explicit_precision_tier=(raw_pp is not None),
                explicit_implementation=(raw_impl is not None),
                cuda_grad_precision=raw_cgp,
                vjp_mode=self.vjp_mode,
            )
        except ValueError as exc:
            raise _config_error("compute_backend", str(exc)) from exc
        object.__setattr__(self, "compute_backend", plan["effective_compute_backend"])
        object.__setattr__(self, "cuda_grad_precision", plan["effective_cuda_grad_precision"])

    @property
    def precision_tier(self) -> PrecisionTier:
        return self.precision_policy.tier

    def to_mapping(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible mapping."""
        out: dict[str, Any] = {
            "version": self.version,
            "root_seed": self.root_seed,
            "eval_seed": self.eval_seed,
            "precision_policy": _precision_policy_to_dict(self.precision_policy),
            "eval_atomic_feature_mode": self.eval_atomic_feature_mode,
            "eval_recycle_count": self.eval_recycle_count,
            "eval_rng_policy": self.eval_rng_policy,
            "vjp_mode": self.vjp_mode,
            "return_aux_embeddings": self.return_aux_embeddings,
            "retain_distograms": self.retain_distograms,
            "remat_pairformer": self.remat_pairformer,
            "remat_recycle": self.remat_recycle,
            "msa_sampling": self.msa_sampling,
            "num_msa": self.num_msa,
            "compute_backend": self.compute_backend,
            "model_weights_path": self.model_weights_path,
            "model_name": self.model_name,
        }
        if self.execution_mode != "auto":
            out["execution_mode"] = self.execution_mode
        if self.implementation != "native":
            out["implementation"] = self.implementation
        # Always emit explicit cuda_grad_precision for CUDA implementations so new configs/snapshots
        # unambiguously carry their resolved precision (None and explicit default still share digest).
        if self.cuda_grad_precision is not None:
            out["cuda_grad_precision"] = self.cuda_grad_precision
        return out

    def build_eval_protocol(self, eval_loss_metadata: LossMetadata) -> EvalProtocol:
        """Build a frozen pure-hard ``EvalProtocol`` from this config and ``LossMetadata``."""
        if not isinstance(eval_loss_metadata, LossMetadata):
            raise _config_error(
                "eval_loss_metadata",
                f"Expected LossMetadata, got {type(eval_loss_metadata).__name__}.",
            )
        return EvalProtocol(
            atomic_feature_mode=self.eval_atomic_feature_mode,
            recycle_count=self.eval_recycle_count,
            eval_rng_policy=self.eval_rng_policy,
            eval_direction=eval_loss_metadata.direction,
            precision_policy=self.precision_policy,
            loss_id=eval_loss_metadata.loss_id,
            loss_version=eval_loss_metadata.loss_version,
            loss_params=dict(eval_loss_metadata.params),
            comparability_scope=eval_loss_metadata.comparability_scope,
        )


def resolve_run_config(
    base: RunConfig | Mapping[str, Any] | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> tuple[RunConfig, ResolvedConfig]:
    """Validate and resolve a ``RunConfig`` with ``defaults < base < overrides`` precedence."""
    defaults = RunConfig()
    default_values = {f: getattr(defaults, f) for f in _RUN_CONFIG_FIELDS}

    raw_snapshot: dict[str, Any] = {}
    base_values: dict[str, Any] = {}
    if base is None:
        pass
    elif isinstance(base, RunConfig):
        raw_snapshot = base.to_mapping()
        base_values = {f: getattr(base, f) for f in _RUN_CONFIG_FIELDS}
    elif isinstance(base, Mapping):
        base_values = _validate_mapping_fields(base, phase="config.base")
        raw_snapshot = {
            k: (_precision_policy_to_dict(v) if isinstance(v, PrecisionPolicy) else v)
            for k, v in base_values.items()
        }
    else:
        raise _config_error(
            "config",
            f"config must be RunConfig, Mapping, or None; got {type(base).__name__}.",
        )

    override_values: dict[str, Any] = {}
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise _config_error(
                "overrides",
                f"overrides must be a Mapping or None; got {type(overrides).__name__}.",
                phase="config.overrides",
            )
        override_values = _validate_mapping_fields(overrides, phase="config.overrides", forbid_immutable=True)

    _AUTO_DERIVED_FIELDS = ("compute_backend", "cuda_grad_precision", "implementation", "precision_policy")
    effective_kwargs: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for field_name in _RUN_CONFIG_FIELDS:
        if field_name in override_values:
            effective_kwargs[field_name] = override_values[field_name]
            sources[field_name] = "override"
        elif field_name in base_values:
            effective_kwargs[field_name] = base_values[field_name]
            sources[field_name] = "config"
        else:
            effective_kwargs[field_name] = None if field_name in _AUTO_DERIVED_FIELDS else default_values[field_name]
            sources[field_name] = "default"

    # Preserve whether base explicitly pinned auto-derived compute fields (reset derived defaults to None).
    if isinstance(base, RunConfig):
        base_explicit_flags = {
            "precision_policy": bool(getattr(base, "_explicit_precision_policy", False)),
            "implementation": bool(
                getattr(base, "_explicit_implementation", False)
                or base.implementation != default_implementation_for_tier(base.precision_policy.tier)
            ),
            "compute_backend": bool(getattr(base, "_explicit_compute_backend", False)),
            "cuda_grad_precision": bool(getattr(base, "_explicit_cuda_grad_precision", False)),
        }
        for fn, is_explicit in base_explicit_flags.items():
            if not is_explicit and fn not in override_values:
                effective_kwargs[fn] = None
                sources[fn] = "default"
        base_explicit_impl = base_explicit_flags["implementation"]
    else:
        base_explicit_impl = "implementation" in base_values and base_values["implementation"] is not None

    # Cross-tier compute override rules (aligned with resolve_config):
    # 1) Overriding precision_policy across tiers clears an unpinned base implementation.
    if (
        "implementation" not in override_values
        and "precision_policy" in override_values
        and override_values["precision_policy"] is not None
    ):
        cur_impl = effective_kwargs.get("implementation")
        new_tier = override_values["precision_policy"].tier
        if cur_impl is not None and tier_for_implementation(cur_impl) != new_tier and not base_explicit_impl:
            effective_kwargs["implementation"] = None
    # 2) Overriding implementation across tiers supersedes base precision_policy so RunConfig derives the matching tier.
    if (
        "precision_policy" not in override_values
        and "implementation" in override_values
        and override_values["implementation"] is not None
    ):
        cur_pp = effective_kwargs.get("precision_policy")
        ov_tier = tier_for_implementation(override_values["implementation"])
        if cur_pp is not None and cur_pp.tier != ov_tier:
            effective_kwargs["precision_policy"] = None

    effective_cfg = RunConfig(**effective_kwargs)
    effective_map = effective_cfg.to_mapping()
    resolved = ResolvedConfig(
        raw=freeze_json_value(raw_snapshot),
        effective=freeze_json_value(effective_map),
        sources=MappingProxyType(sources),
        precision_policy=effective_cfg.precision_policy,
        config_digest=sha256_canonical_json(effective_map),
        version=SCHEMA_VERSION,
    )
    return effective_cfg, resolved
