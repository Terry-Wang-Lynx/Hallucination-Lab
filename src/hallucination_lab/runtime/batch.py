"""Run independent tasks sequentially in one resident session.

normalize_batch_spec expands seeds and computes the identity of each task.
The manifest stores those immutable inputs. The state file records attempts,
and the summary describes just this invocation. check_batch_request only
previews the plan. execute_batch owns the session and calls the single-run
API via callbacks, so extensions always come from the caller, never from disk.
"""
from __future__ import annotations

import contextlib
import copy
import fcntl
from functools import partial
import hashlib
import os
from pathlib import Path
import re
import signal
import time
import tomllib
from typing import Any, Callable, Iterator, Mapping, Sequence

from hallucination_lab.config import (
    DeferredOverrideLiteral,
    resolve_config,
    validate_request_version,
)
from hallucination_lab.config.resolve import _parse_override_value_literal, read_bytes_strict
from hallucination_lab.contracts import (
    CUDA_IMPLEMENTATIONS,
    SCHEMA_VERSION,
    Diagnostic,
    ErrorCode,
    ExtensionBindings,
    HallucinationLabError,
    Request,
    ResolvedConfig,
    RunStatus,
    build_execution_backend_preview,
    configure_deterministic_xla_flags,
    configure_jax_client_allocator,
    inspect_jax_client_allocator_state,
    loads_json_strict,
    sha256_canonical_json,
    thaw_json_value,
)
from hallucination_lab.contracts.env import _max_schedule_int
from hallucination_lab.backends.resident_runtime import ResidentRuntime
from hallucination_lab.storage import atomic_write_json, load_run_state, read_json_strict, utc_now_iso


BATCH_SCHEMA_VERSION = 1
VALID_BATCH_RESUME_MODES: frozenset[str] = frozenset({"fresh", "auto", "skip_completed"})
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_FORBIDDEN_EXECUTABLE_CFG_KEYS: frozenset[str] = frozenset({
    "loss_impl",
    "eval_loss_impl",
    "optimizer_impl",
})
_ALLOWED_BATCH_TOP_KEYS: frozenset[str] = frozenset({"version", "batch", "defaults", "tasks"})
_ALLOWED_DEFAULTS_KEYS: frozenset[str] = frozenset({
    "config_path",
    "config",
    "overrides",
    "loss_ref",
    "eval_loss_ref",
    "optimizer_ref",
    "base_dir",
})
_ALLOWED_BATCH_OPT_KEYS: frozenset[str] = frozenset({
    "continue_on_error",
    "resume_mode",
    "retry_failed",
    "max_retries",
    "adapter_cache_maxsize",
    "compiled_cache_maxsize",
    "pack_cache_maxsize",
    "large_token_threshold",
    "trim_cuda_mempool",
    "release_fwd_on_r0_large",
})
_ALLOWED_TASK_KEYS: frozenset[str] = frozenset({
    "task_id",
    "config_path",
    "config",
    "overrides",
    "output_dir",
    "seeds",
    "loss_ref",
    "eval_loss_ref",
    "optimizer_ref",
    "base_dir",
    "metadata",
})


class _BatchInitInterrupted(KeyboardInterrupt):
    """Raised when SIGINT/SIGTERM arrives during pre-compute initialization."""


def _usage_err(field: str, message: str, *, phase: str = "batch.usage") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(code=ErrorCode.USAGE, phase=phase, field=field, impact=message, message=message)
    )


def _config_err(field: str, message: str, *, phase: str = "batch.config") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(code=ErrorCode.CONFIG, phase=phase, field=field, impact=message, message=message)
    )


def _contract_err(field: str, message: str, *, phase: str = "extensions.bind") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(code=ErrorCode.CONTRACT, phase=phase, field=field, impact=message, message=message)
    )


def _conflict_err(field: str, message: str, *, phase: str = "batch.destination") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(code=ErrorCode.DESTINATION, phase=phase, field=field, impact=message, message=message)
    )


def _integrity_err(field: str, message: str, *, phase: str = "batch.integrity") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(code=ErrorCode.INTEGRITY, phase=phase, field=field, impact=message, message=message)
    )


def _deep_merge_dicts(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    out = thaw_json_value(base)
    for k, v in patch.items():
        v_thaw = thaw_json_value(v)
        if isinstance(v_thaw, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_dicts(out[k], v_thaw)
        else:
            out[k] = v_thaw
    return out


def _thaw_override_value(value: Any, *, key_path: str = "") -> Any:
    """Decode deferred CLI ``--set`` literals and return fresh JSON-compatible copies."""
    if isinstance(value, DeferredOverrideLiteral):
        raw_key = value.key or key_path or "overrides"
        return copy.deepcopy(thaw_json_value(_parse_override_value_literal(raw_key, value.raw_value)))
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for mk, mv in value.items():
            if not isinstance(mk, str) or not mk.strip():
                raise _config_err("overrides", "Override keys must be non-empty strings.")
            child_path = f"{key_path}.{mk}" if key_path else mk
            out[mk] = _thaw_override_value(mv, key_path=child_path)
        return out
    if isinstance(value, (list, tuple)):
        return [_thaw_override_value(item, key_path=key_path) for item in value]
    return thaw_json_value(value)


def _expand_dotted_overrides(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Allow either nested dicts or dotted keys like {'run.root_seed': 101}."""
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise _config_err("overrides", "Override keys must be non-empty strings.")
        v_thaw = _thaw_override_value(v, key_path=k)
        if "." in k:
            parts = [p for p in k.split(".") if p]
            if not parts or any(not p.strip() for p in parts):
                raise _config_err("overrides", f"Invalid dotted override key: {k!r}.")
            cur = out
            for part in parts[:-1]:
                nxt = cur.get(part)
                if nxt is None:
                    nxt = {}
                    cur[part] = nxt
                elif not isinstance(nxt, dict):
                    raise _config_err("overrides", f"Conflicting override nesting at {k!r}.")
                cur = nxt
            leaf = parts[-1]
            if isinstance(v_thaw, dict) and isinstance(cur.get(leaf), dict):
                cur[leaf] = _deep_merge_dicts(cur[leaf], v_thaw)
            else:
                cur[leaf] = v_thaw
        else:
            if isinstance(v_thaw, dict) and isinstance(out.get(k), dict):
                out[k] = _deep_merge_dicts(out[k], v_thaw)
            else:
                out[k] = v_thaw
    return out


def parse_seeds_arg(raw: Any, *, field: str = "inputs.seeds") -> list[int]:
    """Parse explicit seed list from CLI comma string or Python sequence of ints."""
    if isinstance(raw, str):
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
        if not tokens:
            raise _usage_err(field, f"{field} must contain at least one integer seed.")
        seeds: list[int] = []
        for tok in tokens:
            try:
                val = int(tok, 10)
            except ValueError as exc:
                raise _usage_err(field, f"{field} contains non-integer seed token {tok!r}.") from exc
            if val < 0:
                raise _usage_err(field, f"{field} seeds must be non-negative integers, got {val}.")
            seeds.append(val)
    elif isinstance(raw, (list, tuple)):
        if len(raw) == 0:
            raise _usage_err(field, f"{field} must be a non-empty list of non-negative integers.")
        seeds = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise _usage_err(field, f"{field} entries must be non-negative integers, got {item!r}.")
            seeds.append(int(item))
    else:
        raise _usage_err(field, f"{field} must be a comma-separated string or list of integers.")
    if len(set(seeds)) != len(seeds):
        raise _usage_err(field, f"{field} contains duplicate seeds: {seeds!r}.")
    return seeds


def _parse_bool_flag(raw: Any, field: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise _usage_err(field, f"{field} must be a boolean ('true' or 'false'), got {raw!r}.")


def _resolve_optional_path(raw: Any, base_dir: Path, field: str) -> str:
    if not isinstance(raw, (str, os.PathLike)):
        raise _config_err(field, f"{field} must be a filesystem path string.")
    s = os.fspath(raw)
    if not s or "\x00" in s:
        raise _config_err(field, f"{field} must be a non-empty path without NUL bytes.")
    p = Path(s)
    if not p.is_absolute():
        p = base_dir / p
    return str(p.resolve())


def _hash_file_if_readable(path_str: str) -> str | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return None


def _quantile_r7(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    n = len(xs)
    if n == 1:
        return xs[0]
    h = (n - 1) * q
    lo = int(h)
    hi = min(lo + 1, n - 1)
    frac = h - lo
    return xs[lo] + frac * (xs[hi] - xs[lo])


def extract_schedule_max_recycles(effective_cfg: Mapping[str, Any]) -> int:
    """Compute exact max recycle count across eval, schedule phases, curves, and terminal_spec."""
    max_rec = 0
    eval_cfg = effective_cfg.get("eval")
    if isinstance(eval_cfg, Mapping):
        max_rec = max(max_rec, _max_schedule_int(eval_cfg.get("recycle_count")))
    sched = effective_cfg.get("schedule")
    if isinstance(sched, Mapping):
        max_rec = max(max_rec, _max_schedule_int(sched.get("recycle_count")))
        phases = sched.get("phases")
        if isinstance(phases, Sequence) and not isinstance(phases, (str, bytes)):
            for ph in phases:
                if isinstance(ph, Mapping):
                    max_rec = max(max_rec, _max_schedule_int(ph.get("recycle_count")))
        term = sched.get("terminal_spec")
        if isinstance(term, Mapping):
            max_rec = max(max_rec, _max_schedule_int(term.get("recycle_count")))
    return max_rec


def estimate_workload_shape(resolved_cfg: ResolvedConfig) -> tuple[int, int]:
    """Conservative fallback shape estimate (used only if prepared hook is bypassed)."""
    eff = resolved_cfg.effective
    max_tok = 0
    prob = eff.get("problem", {})
    for st in prob.get("states", ()) or ():
        buckets = st.get("token_buckets") or ()
        if buckets:
            max_tok = max(max_tok, max(int(b) for b in buckets))
        else:
            est = 0
            for ch in st.get("chains", ()) or ():
                if not isinstance(ch, Mapping):
                    continue
                seq = ch.get("sequence")
                length = ch.get("length")
                if isinstance(seq, str) and seq:
                    est += len(seq)
                elif isinstance(length, int) and length > 0:
                    est += int(length)
                elif str(ch.get("kind", "")).lower() == "ligand":
                    # Conservative non-zero count until prepare_problem supplies exact atom/token count.
                    ccd_ids = ch.get("ccd_ids")
                    if isinstance(ccd_ids, (list, tuple)) and ccd_ids:
                        est += len(ccd_ids) * 16
                    else:
                        est += 16
            max_tok = max(max_tok, est)
    return max_tok, extract_schedule_max_recycles(eff)


def _normalize_overrides_mapping(raw: Any, field: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise _config_err(field, f"{field} must be a mapping.")
    return _expand_dotted_overrides(raw)


def _reject_executable_config_keys(src: Mapping[str, Any], prefix: str) -> None:
    for key in sorted(_FORBIDDEN_EXECUTABLE_CFG_KEYS):
        if key in src and src[key] is not None:
            raise _config_err(
                f"{prefix}.{key}",
                f"Executable module locator {key!r} is forbidden in batch configuration files. "
                "Bind implementations explicitly via CLI flags (--loss-impl / --bind-loss / --bind-eval-loss / --bind-optimizer) "
                "or Python API (extensions / task_extensions / named_extensions) and reference them with non-executable *_ref names.",
                phase="batch.config.non_executable",
            )


def _extract_extension_refs(src: Mapping[str, Any], prefix: str) -> dict[str, str | None]:
    _reject_executable_config_keys(src, prefix)
    out: dict[str, str | None] = {}
    for key in ("loss_ref", "eval_loss_ref", "optimizer_ref"):
        val = src.get(key)
        if val is not None:
            if not isinstance(val, str) or not val.strip():
                raise _config_err(f"{prefix}.{key}", f"{prefix}.{key} must be a non-empty reference identifier string.")
            s = val.strip()
            if ":" in s or "/" in s or "\\" in s or not _SAFE_IDENT_RE.match(s):
                raise _config_err(
                    f"{prefix}.{key}",
                    f"{prefix}.{key} must be a plain non-executable binding name matching [A-Za-z0-9][A-Za-z0-9._-]{{0,127}}, "
                    f"not an import locator or path (got {val!r}).",
                    phase="batch.config.non_executable",
                )
            out[key] = s
        else:
            out[key] = None
    return out


def _normalize_cli_binding_map(raw: Any, field: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise _usage_err(field, f"{field} must be a mapping of binding name -> module:attr locator.")
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not _SAFE_IDENT_RE.match(k.strip()):
            raise _usage_err(field, f"{field} key must match [A-Za-z0-9][A-Za-z0-9._-]{{0,127}}, got {k!r}.")
        if not isinstance(v, str) or not v.strip() or ":" not in v:
            raise _usage_err(field, f"{field}[{k!r}] must be a non-empty 'module:attr' locator string.")
        out[k.strip()] = v.strip()
    return out


def _load_batch_file(path: Path) -> dict[str, Any]:
    raw_bytes = read_bytes_strict(path, field="inputs.batch_config_path", phase="batch.read")
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _config_err(
            "inputs.batch_config_path",
            "Batch config file is not valid UTF-8.",
            phase="config.decode",
        ) from exc
    suf = path.suffix.lower()
    if suf == ".json":
        doc = loads_json_strict(
            raw_text,
            field="inputs.batch_config_path",
            phase="batch.config",
            error_code=ErrorCode.CONFIG,
            message_prefix="Invalid JSON batch config",
        )
    else:
        try:
            doc = tomllib.loads(raw_text)
        except Exception as exc:
            raise _config_err("inputs.batch_config_path", f"Invalid TOML batch config: {exc}") from exc
    if not isinstance(doc, dict):
        raise _config_err("inputs.batch_config_path", "Batch config root must be a table/object.")
    return doc


def _validate_manifest_non_executable(manifest: Mapping[str, Any]) -> None:
    """Reject any disk manifest attempting to smuggle executable module locators."""
    for idx, t in enumerate(manifest.get("tasks") or ()):
        if not isinstance(t, Mapping):
            raise _integrity_err(f"tasks[{idx}]", "Corrupted batch_manifest.json task entry.")
        for bad in _FORBIDDEN_EXECUTABLE_CFG_KEYS:
            if bad in t and t[bad] is not None:
                raise _integrity_err(
                    f"tasks[{idx}].{bad}",
                    f"batch_manifest.json contains forbidden executable locator key {bad!r}.",
                )
        legacy_ext = t.get("extensions")
        if isinstance(legacy_ext, Mapping):
            for bad in _FORBIDDEN_EXECUTABLE_CFG_KEYS:
                if legacy_ext.get(bad) is not None:
                    raise _integrity_err(
                        f"tasks[{idx}].extensions.{bad}",
                        f"batch_manifest.json contains forbidden executable locator {bad!r}.",
                    )


def _compute_task_identity_digest(
    *,
    task_id: str,
    task_dir: str,
    base_dir: str,
    config_identity: Mapping[str, Any],
    overrides: Mapping[str, Any],
    extension_refs: Mapping[str, Any],
) -> str:
    return sha256_canonical_json({
        "task_id": task_id,
        "task_dir": task_dir,
        "base_dir": base_dir,
        "config_identity": config_identity,
        "overrides": overrides,
        "extension_refs": extension_refs,
    })


def _compute_queue_digest(
    tasks: Sequence[Mapping[str, Any]],
    *,
    schema_version: int = BATCH_SCHEMA_VERSION,
) -> str:
    return sha256_canonical_json({
        "schema_version": schema_version,
        "tasks": [
            {
                "task_id": t["task_id"],
                "task_identity_digest": t["task_identity_digest"],
            }
            for t in tasks
        ],
    })


def _verify_manifest_integrity(manifest: Any) -> None:
    """Verify disk batch_manifest.json is non-executable and its digests match actual task fields."""
    if not isinstance(manifest, Mapping):
        raise _integrity_err("batch_manifest", "batch_manifest.json root must be a JSON object.")
    _validate_manifest_non_executable(manifest)

    schema_ver = manifest.get("schema_version")
    if isinstance(schema_ver, bool) or schema_ver != BATCH_SCHEMA_VERSION:
        raise _integrity_err(
            "batch_manifest.schema_version",
            f"Unsupported or corrupted batch_manifest.json schema_version: {schema_ver!r}.",
        )
    batch_id = manifest.get("batch_id")
    if not isinstance(batch_id, str) or not batch_id.strip():
        raise _integrity_err("batch_manifest.batch_id", "batch_manifest.json is missing a valid batch_id.")
    raw_tasks = manifest.get("tasks")
    if not isinstance(raw_tasks, list) or len(raw_tasks) == 0:
        raise _integrity_err("batch_manifest.tasks", "batch_manifest.json tasks must be a non-empty list.")

    seen_tids: set[str] = set()
    seen_dirs: set[str] = set()
    for idx, t in enumerate(raw_tasks):
        if not isinstance(t, Mapping):
            raise _integrity_err(f"tasks[{idx}]", "Corrupted batch_manifest.json task entry.")
        tid = t.get("task_id")
        if not isinstance(tid, str) or not _SAFE_IDENT_RE.fullmatch(tid):
            raise _integrity_err(f"tasks[{idx}].task_id", f"Corrupted batch_manifest.json task_id: {tid!r}.")
        if tid in seen_tids:
            raise _integrity_err(f"tasks.{tid}.task_id", f"Duplicate task_id {tid!r} in batch_manifest.json.")
        seen_tids.add(tid)

        task_dir = t.get("task_dir")
        base_dir = t.get("base_dir")
        if not isinstance(task_dir, str) or not task_dir.strip():
            raise _integrity_err(f"tasks.{tid}.task_dir", f"Task {tid!r} is missing a valid task_dir.")
        if task_dir in seen_dirs:
            raise _integrity_err(f"tasks.{tid}.task_dir", f"Duplicate task_dir {task_dir!r} in batch_manifest.json.")
        seen_dirs.add(task_dir)
        if not isinstance(base_dir, str) or not base_dir.strip():
            raise _integrity_err(f"tasks.{tid}.base_dir", f"Task {tid!r} is missing a valid base_dir.")

        ci = t.get("config_identity")
        if not isinstance(ci, Mapping):
            raise _integrity_err(
                f"tasks.{tid}.config_identity",
                f"Batch manifest task {tid!r} is missing required config_identity binding.",
            )
        ci_kind = ci.get("kind")
        if ci_kind == "file":
            cfg_path = t.get("config_path")
            if not isinstance(cfg_path, str) or not cfg_path.strip():
                raise _integrity_err(f"tasks.{tid}.config_path", f"File-backed task {tid!r} is missing config_path.")
            if ci.get("path") != cfg_path:
                ci_path = ci.get("path")
                raise _integrity_err(
                    f"tasks.{tid}.config_path",
                    f"Manifest config_path {cfg_path!r} disagrees with config_identity.path {ci_path!r} for task {tid!r}.",
                )
            if t.get("config") is not None:
                raise _integrity_err(
                    f"tasks.{tid}.config",
                    f"File-backed task {tid!r} unexpectedly contains inline config in batch_manifest.json.",
                )
            ci_sha = ci.get("sha256")
            if ci_sha is not None and not isinstance(ci_sha, str):
                raise _integrity_err(f"tasks.{tid}.config_identity", f"Invalid config_identity.sha256 for task {tid!r}.")
        elif ci_kind == "inline":
            if t.get("config_path") is not None or ci.get("path") is not None:
                raise _integrity_err(
                    f"tasks.{tid}.config_path",
                    f"Inline task {tid!r} unexpectedly specifies config_path in batch_manifest.json.",
                )
            t_cfg = t.get("config")
            if not isinstance(t_cfg, Mapping):
                raise _integrity_err(f"tasks.{tid}.config", f"Inline task {tid!r} is missing inline config mapping.")
            try:
                actual_inline_sha = sha256_canonical_json(t_cfg)
            except (TypeError, ValueError) as exc:
                raise _integrity_err(
                    f"tasks.{tid}.config",
                    f"Inline config for task {tid!r} is not canonical JSON: {exc}",
                ) from exc
            if ci.get("sha256") != actual_inline_sha:
                rec_sha = ci.get("sha256")
                raise _integrity_err(
                    f"tasks.{tid}.config",
                    f"Inline config for task {tid!r} disagrees with config_identity.sha256 in batch_manifest.json "
                    f"(expected {rec_sha!r}, computed {actual_inline_sha!r}).",
                )
        else:
            raise _integrity_err(
                f"tasks.{tid}.config_identity",
                f"Unsupported config_identity.kind {ci_kind!r} for task {tid!r}.",
            )

        t_overrides = t.get("overrides")
        if not isinstance(t_overrides, Mapping):
            raise _integrity_err(f"tasks.{tid}.overrides", f"Task {tid!r} overrides must be a mapping.")

        t_refs = t.get("extension_refs")
        if not isinstance(t_refs, Mapping):
            raise _integrity_err(f"tasks.{tid}.extension_refs", f"Task {tid!r} extension_refs must be a mapping.")
        for ref_k, ref_v in t_refs.items():
            if ref_k in _FORBIDDEN_EXECUTABLE_CFG_KEYS:
                raise _integrity_err(
                    f"tasks.{tid}.extension_refs.{ref_k}",
                    f"batch_manifest.json extension_refs contains forbidden executable key {ref_k!r}.",
                )
            if ref_v is not None:
                if (
                    not isinstance(ref_v, str)
                    or ":" in ref_v
                    or "/" in ref_v
                    or "\\" in ref_v
                    or not _SAFE_IDENT_RE.match(ref_v)
                ):
                    raise _integrity_err(
                        f"tasks.{tid}.extension_refs.{ref_k}",
                        f"Invalid non-executable extension reference {ref_v!r} for task {tid!r}.",
                    )

        try:
            expected_tid_digest = _compute_task_identity_digest(
                task_id=tid,
                task_dir=task_dir,
                base_dir=base_dir,
                config_identity=ci,
                overrides=t_overrides,
                extension_refs=t_refs,
            )
        except (TypeError, ValueError) as exc:
            raise _integrity_err(
                f"tasks.{tid}.task_identity_digest",
                f"Failed to recompute task_identity_digest for task {tid!r}: {exc}",
            ) from exc

        stored_tid_digest = t.get("task_identity_digest")
        if stored_tid_digest != expected_tid_digest:
            raise _integrity_err(
                f"tasks.{tid}.task_identity_digest",
                f"Manifest task {tid!r} fields disagree with recorded task_identity_digest "
                f"(recorded={stored_tid_digest!r}, recomputed={expected_tid_digest!r}).",
            )

    expected_queue_digest = _compute_queue_digest(raw_tasks, schema_version=schema_ver)
    stored_queue_digest = manifest.get("queue_digest")
    if stored_queue_digest != expected_queue_digest:
        raise _integrity_err(
            "batch_manifest.queue_digest",
            f"batch_manifest.json queue_digest disagrees with task identities "
            f"(recorded={stored_queue_digest!r}, recomputed={expected_queue_digest!r}).",
        )


def _reject_pure_manifest_resume_compute_overrides(
    *,
    inputs: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> None:
    """Reject new compute overrides on pure disk manifest resume (run-control flags remain allowed)."""
    compute_fields: list[str] = []
    if isinstance(overrides, Mapping) and len(overrides) > 0:
        compute_fields.append("overrides")
    for key in ("precision_tier", "implementation", "execution_mode", "cuda_grad_precision"):
        if inputs.get(key) is not None:
            compute_fields.append(f"inputs.{key}")
    if compute_fields:
        joined = ", ".join(compute_fields)
        raise _usage_err(
            compute_fields[0],
            "Pure manifest resume (without batch_config_path/config/seeds) does not accept new compute overrides "
            f"({joined}); omit them to resume the saved batch configuration, or use a new output_dir.",
            phase="batch.usage",
        )


def _batch_options(raw_doc: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Request flags take precedence over the batch file."""
    raw_bopt = raw_doc.get("batch") or {}
    if not isinstance(raw_bopt, Mapping):
        raise _config_err("batch", "Batch [batch] options must be a mapping.")
    unknown_bopt = sorted(str(k) for k in raw_bopt.keys() if str(k) not in _ALLOWED_BATCH_OPT_KEYS)
    if unknown_bopt:
        raise _config_err(f"batch.{unknown_bopt[0]}", f"Unsupported batch option: {unknown_bopt[0]!r}.")

    continue_on_error = _parse_bool_flag(raw_bopt.get("continue_on_error", True), "batch.continue_on_error")
    if inputs.get("continue_on_error") is not None:
        continue_on_error = _parse_bool_flag(inputs["continue_on_error"], "inputs.continue_on_error")

    resume_mode = str(raw_bopt.get("resume_mode", "fresh"))
    if inputs.get("resume_mode") is not None:
        resume_mode = str(inputs["resume_mode"])
    if resume_mode not in VALID_BATCH_RESUME_MODES:
        raise _config_err(
            "batch.resume_mode",
            f"resume_mode must be one of {sorted(VALID_BATCH_RESUME_MODES)}, got {resume_mode!r}.",
        )

    retry_failed = _parse_bool_flag(raw_bopt.get("retry_failed", False), "batch.retry_failed")
    if inputs.get("retry_failed") is not None:
        retry_failed = _parse_bool_flag(inputs["retry_failed"], "inputs.retry_failed")

    max_retries = raw_bopt.get("max_retries", 0)
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0 or max_retries > 10:
        raise _config_err("batch.max_retries", "batch.max_retries must be an integer in [0, 10].")
    if retry_failed and max_retries == 0:
        max_retries = 1

    def _pos_int_opt(name: str, default_val: int) -> int:
        v = raw_bopt.get(name, default_val)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise _config_err(f"batch.{name}", f"batch.{name} must be an integer >= 1.")
        return int(v)

    return {
        "continue_on_error": continue_on_error,
        "resume_mode": resume_mode,
        "retry_failed": retry_failed,
        "max_retries": int(max_retries),
        "adapter_cache_maxsize": _pos_int_opt("adapter_cache_maxsize", 8),
        "compiled_cache_maxsize": _pos_int_opt("compiled_cache_maxsize", 16),
        "pack_cache_maxsize": _pos_int_opt("pack_cache_maxsize", 8),
        "large_token_threshold": _pos_int_opt("large_token_threshold", 384),
        "trim_cuda_mempool": _parse_bool_flag(raw_bopt.get("trim_cuda_mempool", True), "batch.trim_cuda_mempool"),
        "release_fwd_on_r0_large": _parse_bool_flag(
            raw_bopt.get("release_fwd_on_r0_large", True), "batch.release_fwd_on_r0_large"
        ),
    }


def _request_overrides(inputs: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Check conflicts after expanding dotted keys from the API or --set."""
    merged = _normalize_overrides_mapping(overrides, "overrides")
    for name, section, key, flag, label in (
        ("precision_tier", "precision", "tier", "--precision", "precision tier"),
        ("implementation", "model", "implementation", "--implementation", "implementation"),
        ("execution_mode", "model", "execution_mode", "--execution-mode", "execution mode"),
        ("cuda_grad_precision", "model", "cuda_grad_precision", "--cuda-grad-precision", "CUDA grad precision"),
    ):
        if inputs.get(name) is None:
            continue
        target = merged.setdefault(section, {})
        if not isinstance(target, Mapping) or key in target:
            raise _usage_err(
                f"inputs.{name}",
                f"Conflicting {label} specification: provide either inputs.{name} ({flag}) "
                f"or overrides {section}.{key}, not both.",
            )
        target[key] = inputs[name]
    return merged


def _expand_task_seeds(
    task_id: str,
    seeds: Sequence[int] | None,
    overrides: dict[str, Any],
    field: str,
) -> list[tuple[str, dict[str, Any]]]:
    """Give each seed its own directory name and independent run settings."""
    if seeds is None:
        return [(task_id, overrides)]

    run = overrides.get("run")
    if run is not None and not isinstance(run, Mapping):
        raise _config_err("overrides.run", "overrides.run must be a mapping.")

    expanded = []
    for seed in seeds:
        suffix = f"_{seed}" if task_id == "seed" else f"_s{seed}"
        expanded_id = task_id + suffix
        # Resume validates the stored ID, including the suffix.
        if not _SAFE_IDENT_RE.fullmatch(expanded_id):
            raise _config_err(
                field,
                f"Expanded task_id exceeds 128 characters with seed suffix {suffix!r}. "
                "Shorten the task_id to leave room for the suffix.",
                phase="batch.config.expanded_task_id",
            )
        patch = {"root_seed": seed}
        if run is None or "eval_seed" not in run:
            patch["eval_seed"] = seed
        expanded.append((expanded_id, _deep_merge_dicts(overrides, {"run": patch})))
    return expanded


def normalize_batch_spec(
    *,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
    request_version: int,
) -> dict[str, Any]:
    """Validate and normalize any supported batch invocation into a canonical non-executable manifest."""
    validate_request_version(request_version, field="version", phase="config.version")

    output_dir = Path(os.fspath(inputs["output_dir"])).resolve()
    base_dir_in = (
        Path(os.fspath(inputs["base_dir"])).resolve()
        if inputs.get("base_dir") is not None
        else Path.cwd().resolve()
    )

    has_batch_cfg_path = inputs.get("batch_config_path") is not None
    has_single_cfg_path = inputs.get("config_path") is not None
    has_seeds = inputs.get("seeds") is not None
    has_inline_cfg = isinstance(config, Mapping) and len(config) > 0

    raw_doc: dict[str, Any]
    spec_base_dir: Path = base_dir_in
    source_kind: str
    source_path_str: str | None = None

    if has_batch_cfg_path:
        bpath = Path(os.fspath(inputs["batch_config_path"]))
        if not bpath.is_absolute():
            bpath = base_dir_in / bpath
        bpath = bpath.resolve()
        raw_doc = _load_batch_file(bpath)
        spec_base_dir = bpath.parent
        source_kind = "batch_config_path"
        source_path_str = str(bpath)
    elif has_inline_cfg and "tasks" in config:
        raw_doc = thaw_json_value(config)
        source_kind = "inline_batch_config"
    elif has_single_cfg_path or has_inline_cfg:
        if not has_seeds:
            raise _usage_err(
                "inputs.seeds",
                "Single-config batch mode requires explicit inputs.seeds (e.g. --seeds 101,102,103).",
            )
        seeds = parse_seeds_arg(inputs["seeds"], field="inputs.seeds")
        base_task: dict[str, Any] = {"task_id": "seed", "seeds": seeds}
        if has_single_cfg_path:
            cpath = Path(os.fspath(inputs["config_path"]))
            if not cpath.is_absolute():
                cpath = base_dir_in / cpath
            cpath = cpath.resolve()
            base_task["config_path"] = str(cpath)
            spec_base_dir = cpath.parent
            source_kind = "single_config_seeds"
            source_path_str = str(cpath)
        else:
            base_task["config"] = thaw_json_value(config)
            source_kind = "inline_single_config_seeds"
        raw_doc = {"version": BATCH_SCHEMA_VERSION, "tasks": [base_task]}
    else:
        raise _usage_err(
            "inputs",
            "Batch operation requires batch_config_path, inline batch config with 'tasks', or single config + seeds.",
        )

    unknown_top = sorted(str(k) for k in raw_doc.keys() if str(k) not in _ALLOWED_BATCH_TOP_KEYS)
    if unknown_top:
        raise _config_err(unknown_top[0], f"Unsupported batch config top-level key: {unknown_top[0]!r}.")

    ver = raw_doc.get("version", BATCH_SCHEMA_VERSION)
    if isinstance(ver, bool) or ver != BATCH_SCHEMA_VERSION:
        raise _config_err("version", f"Batch config version must be {BATCH_SCHEMA_VERSION}, got {ver!r}.")

    raw_defaults = raw_doc.get("defaults") or {}
    if not isinstance(raw_defaults, Mapping):
        raise _config_err("defaults", "Batch [defaults] must be a mapping.")
    _reject_executable_config_keys(raw_defaults, "defaults")
    unknown_def = sorted(str(k) for k in raw_defaults.keys() if str(k) not in _ALLOWED_DEFAULTS_KEYS)
    if unknown_def:
        raise _config_err(f"defaults.{unknown_def[0]}", f"Unsupported batch defaults key: {unknown_def[0]!r}.")

    defaults_base_dir = (
        Path(_resolve_optional_path(raw_defaults["base_dir"], spec_base_dir, "defaults.base_dir"))
        if raw_defaults.get("base_dir") is not None
        else spec_base_dir
    )
    default_cfg_path = (
        _resolve_optional_path(raw_defaults["config_path"], defaults_base_dir, "defaults.config_path")
        if raw_defaults.get("config_path") is not None
        else None
    )
    default_cfg_inline = (
        thaw_json_value(raw_defaults["config"])
        if raw_defaults.get("config") is not None
        else None
    )
    if default_cfg_path is not None and default_cfg_inline is not None:
        raise _config_err("defaults", "Batch [defaults] cannot set both config_path and inline config.")
    if default_cfg_inline is not None and not isinstance(default_cfg_inline, Mapping):
        raise _config_err("defaults.config", "Batch defaults.config must be a mapping.")

    default_overrides = _normalize_overrides_mapping(raw_defaults.get("overrides"), "defaults.overrides")
    default_refs = _extract_extension_refs(raw_defaults, "defaults")

    batch_opts = _batch_options(raw_doc, inputs)
    req_overrides = _request_overrides(inputs, overrides)

    raw_tasks = raw_doc.get("tasks")
    if not isinstance(raw_tasks, list) or len(raw_tasks) == 0:
        raise _config_err("tasks", "Batch spec requires a non-empty [[tasks]] list.")

    if has_seeds and source_kind in ("batch_config_path", "inline_batch_config"):
        raise _usage_err(
            "inputs.seeds",
            "inputs.seeds cannot be combined with batch_config_path or inline 'tasks'; specify seeds inside [[tasks]].",
        )

    normalized_tasks: list[dict[str, Any]] = []
    seen_task_ids: set[str] = set()
    seen_task_dirs: set[str] = set()

    for idx, raw_t in enumerate(raw_tasks):
        t_field = f"tasks[{idx}]"
        if not isinstance(raw_t, Mapping):
            raise _config_err(t_field, f"{t_field} must be a mapping.")
        _reject_executable_config_keys(raw_t, t_field)
        unknown_t = sorted(str(k) for k in raw_t.keys() if str(k) not in _ALLOWED_TASK_KEYS)
        if unknown_t:
            raise _config_err(f"{t_field}.{unknown_t[0]}", f"Unsupported task key: {unknown_t[0]!r}.")
        base_tid = raw_t.get("task_id")
        if not isinstance(base_tid, str) or not _SAFE_IDENT_RE.fullmatch(base_tid):
            raise _config_err(
                f"{t_field}.task_id",
                "task_id must be a safe non-empty identifier matching [A-Za-z0-9][A-Za-z0-9._-]{0,127}.",
            )
        if raw_t.get("config_path") is not None and raw_t.get("config") is not None:
            raise _config_err(t_field, "Task cannot provide both config_path and inline config.")

        t_base_dir = (
            Path(_resolve_optional_path(raw_t["base_dir"], spec_base_dir, f"{t_field}.base_dir"))
            if raw_t.get("base_dir") is not None
            else defaults_base_dir
        )
        if raw_t.get("config_path") is not None:
            t_cfg_path = _resolve_optional_path(raw_t["config_path"], t_base_dir, f"{t_field}.config_path")
            t_cfg_inline = None
        elif raw_t.get("config") is not None:
            if not isinstance(raw_t["config"], Mapping):
                raise _config_err(f"{t_field}.config", f"{t_field}.config must be a mapping.")
            t_cfg_path = None
            t_cfg_inline = thaw_json_value(raw_t["config"])
        else:
            t_cfg_path = default_cfg_path
            t_cfg_inline = copy.deepcopy(default_cfg_inline) if default_cfg_inline is not None else None

        if t_cfg_path is None and t_cfg_inline is None:
            raise _config_err(
                t_field,
                "Each task must specify config_path/config or inherit defaults.config_path/defaults.config.",
            )

        t_overrides = _normalize_overrides_mapping(raw_t.get("overrides"), f"{t_field}.overrides")
        t_refs = _extract_extension_refs(raw_t, t_field)
        merged_refs = {
            k: (t_refs[k] if t_refs[k] is not None else default_refs[k])
            for k in ("loss_ref", "eval_loss_ref", "optimizer_ref")
        }
        t_meta = thaw_json_value(raw_t["metadata"]) if raw_t.get("metadata") is not None else {}
        if not isinstance(t_meta, Mapping):
            raise _config_err(f"{t_field}.metadata", f"{t_field}.metadata must be a mapping.")

        task_seeds = (
            parse_seeds_arg(raw_t["seeds"], field=f"{t_field}.seeds")
            if raw_t.get("seeds") is not None
            else None
        )
        if task_seeds is not None and raw_t.get("output_dir") is not None:
            raise _config_err(
                f"{t_field}.output_dir",
                "Explicit task output_dir cannot be combined with seeds expansion; omit output_dir so each seed gets its own directory.",
            )


        # Precedence is defaults < task < request < seed (except explicit eval_seed).
        merged = _deep_merge_dicts(default_overrides, t_overrides)
        merged = _deep_merge_dicts(merged, req_overrides)
        for tid, merged_ov in _expand_task_seeds(base_tid, task_seeds, merged, f"{t_field}.task_id"):
            if tid in seen_task_ids:
                raise _config_err(f"{t_field}.task_id", f"Duplicate expanded task_id {tid!r} in batch.")
            seen_task_ids.add(tid)

            if raw_t.get("output_dir") is not None:
                task_dir = Path(_resolve_optional_path(raw_t["output_dir"], output_dir, f"{t_field}.output_dir"))
                custom_out = True
            else:
                task_dir = (output_dir / "tasks" / tid).resolve()
                custom_out = False

            td_str = str(task_dir)
            if td_str in seen_task_dirs:
                raise _config_err(f"{t_field}.output_dir", f"Two batch tasks resolve to the same output directory: {td_str}")
            seen_task_dirs.add(td_str)

            if t_cfg_path is not None:
                cfg_ident: dict[str, Any] = {
                    "kind": "file",
                    "path": t_cfg_path,
                    "sha256": _hash_file_if_readable(t_cfg_path),
                }
            else:
                cfg_ident = {
                    "kind": "inline",
                    "path": None,
                    "sha256": sha256_canonical_json(t_cfg_inline),
                }

            task_identity_digest = _compute_task_identity_digest(
                task_id=tid,
                task_dir=td_str,
                base_dir=str(t_base_dir),
                config_identity=cfg_ident,
                overrides=merged_ov,
                extension_refs=merged_refs,
            )

            normalized_tasks.append({
                "index": len(normalized_tasks),
                "task_id": tid,
                "task_dir": td_str,
                "custom_output_dir": custom_out,
                "base_dir": str(t_base_dir),
                "config_path": t_cfg_path,
                "config": t_cfg_inline,
                "config_identity": cfg_ident,
                "overrides": merged_ov,
                "extension_refs": merged_refs,
                "task_identity_digest": task_identity_digest,
                "metadata": dict(t_meta),
            })

    queue_digest = _compute_queue_digest(normalized_tasks, schema_version=BATCH_SCHEMA_VERSION)

    return {
        "schema_version": BATCH_SCHEMA_VERSION,
        "source_kind": source_kind,
        "source_path": source_path_str,
        "output_dir": str(output_dir),
        "queue_digest": queue_digest,
        "batch_options": batch_opts,
        "tasks": normalized_tasks,
    }


def _verify_task_config_file_unchanged(t_spec: Mapping[str, Any]) -> None:
    """Detect any in-place edit to a task's config_path file since the manifest was frozen."""
    tid = str(t_spec.get("task_id", "?"))
    ci = t_spec.get("config_identity")
    if not isinstance(ci, Mapping):
        raise _integrity_err(
            f"tasks.{tid}.config_identity",
            f"Batch manifest task {tid!r} is missing required config_identity binding.",
        )
    if ci.get("kind") == "file":
        cpath = str(ci.get("path") or t_spec.get("config_path") or "")
        expected_sha = ci.get("sha256")
        actual_sha = _hash_file_if_readable(cpath)
        if actual_sha != expected_sha:
            raise _integrity_err(
                f"tasks.{tid}.config_path",
                f"Config file for task {tid!r} changed on disk since batch manifest was created "
                f"(expected sha256={expected_sha!r}, actual={actual_sha!r}, path={cpath!r}).",
            )


def _verify_manifest_config_files_unchanged(manifest: Mapping[str, Any]) -> None:
    """Detect any in-place edit to a config_path TOML file since the manifest was frozen."""
    for t in manifest.get("tasks") or ():
        _verify_task_config_file_unchanged(t)


def _classify_resolved_task_backend(resolved: ResolvedConfig) -> dict[str, Any]:
    """Classify a resolved task's planned execution family ('cuda' vs 'jax') via shared contracts."""
    eff = resolved.effective
    preview = build_execution_backend_preview(eff)
    model_cfg = eff.get("model") if isinstance(eff.get("model"), Mapping) else {}
    impl = str(preview["requested_implementation"])
    compute_backend = str(model_cfg.get("compute_backend", "native"))
    incompat = preview.get("config_fallback_reason")
    if impl in CUDA_IMPLEMENTATIONS and compute_backend == "pr2_m2" and incompat is None:
        backend_family = "cuda"
        planned_backend = "hl_cuda_r10"
        fallback_reason: str | None = None
    else:
        backend_family = "jax"
        if impl in CUDA_IMPLEMENTATIONS:
            planned_backend = "jax_fallback"
            fallback_reason = str(incompat) if incompat is not None else f"compute_backend_{compute_backend}"
        else:
            planned_backend = "jax"
            fallback_reason = None
    return {
        "backend_family": backend_family,
        "planned_backend": planned_backend,
        "precision_tier": str(resolved.precision_policy.tier),
        "implementation": impl,
        "compute_backend": compute_backend,
        "fallback_reason": fallback_reason,
    }


def _plan_batch_backend_allocator(
    *,
    tasks: Sequence[Mapping[str, Any]],
    fail_fast_on_config_error: bool,
) -> dict[str, Any]:
    """Resolve planned task backends on CPU without importing JAX or touching the GPU."""
    t0 = time.perf_counter()
    cuda_task_ids: list[str] = []
    jax_task_ids: list[str] = []
    jax_fallback_reasons: dict[str, str] = {}
    unresolved_task_ids: list[str] = []
    task_backends: dict[str, dict[str, Any]] = {}

    for t_spec in tasks:
        tid = str(t_spec["task_id"])
        try:
            resolved = resolve_config(
                config_path=t_spec.get("config_path"),
                config=t_spec.get("config") if t_spec.get("config_path") is None else None,
                overrides=t_spec.get("overrides") or None,
                base_dir=t_spec.get("base_dir"),
                operation="run",
                request_version=SCHEMA_VERSION,
            )
        except HallucinationLabError:
            if fail_fast_on_config_error:
                raise
            unresolved_task_ids.append(tid)
            continue

        cls = _classify_resolved_task_backend(resolved)
        task_backends[tid] = cls
        if cls["backend_family"] == "cuda":
            cuda_task_ids.append(tid)
        else:
            jax_task_ids.append(tid)
            if cls["fallback_reason"] is not None:
                jax_fallback_reasons[tid] = str(cls["fallback_reason"])

    dt = time.perf_counter() - t0
    has_cuda = len(cuda_task_ids) > 0
    has_jax = len(jax_task_ids) > 0
    mixed = has_cuda and has_jax
    if mixed:
        queue_backend_mode = "mixed_jax_and_cuda"
        allocator_reason = f"mixed_queue_cuda({len(cuda_task_ids)})_and_jax({len(jax_task_ids)})"
    elif has_cuda:
        queue_backend_mode = "cuda_only"
        allocator_reason = f"cuda_only({len(cuda_task_ids)})_default_unchanged"
    elif has_jax:
        queue_backend_mode = "jax_only"
        allocator_reason = f"jax_only({len(jax_task_ids)})_default_unchanged"
    else:
        queue_backend_mode = "unresolved"
        allocator_reason = "no_resolvable_tasks"

    return {
        "queue_backend_mode": queue_backend_mode,
        "mixed_jax_and_cuda": mixed,
        "cuda_task_count": len(cuda_task_ids),
        "jax_task_count": len(jax_task_ids),
        "resolved_task_count": len(task_backends),
        "unresolved_task_count": len(unresolved_task_ids),
        "cuda_task_ids": cuda_task_ids,
        "jax_task_ids": jax_task_ids,
        "jax_fallback_reasons": jax_fallback_reasons,
        "unresolved_task_ids": unresolved_task_ids,
        "allocator_reason": allocator_reason,
        "preprocessing_seconds": round(float(dt), 6),
        "tasks": task_backends,
    }


def _inspect_existing_run_dir(run_dir: Path) -> dict[str, Any]:
    """Read-only inspection of a batch-tracked run directory's status, identity, and confirmed snapshot."""
    info: dict[str, Any] = {
        "exists": run_dir.is_dir(),
        "run_id": None,
        "run_status": None,
        "config_digest": None,
        "verified_completed": False,
        "latest_snapshot_id": None,
        "best": None,
        "final": None,
        "execution": None,
    }
    if not (run_dir / "current.json").is_file():
        # A task can fail before publishing its first revision.
        return info

    loaded = load_run_state(run_dir)
    man = loaded.manifest
    info["run_id"] = loaded.run_id
    info["run_status"] = loaded.run_status.value
    info["config_digest"] = man.get("config_digest")
    cfg_path = run_dir / "config" / "resolved_config.json"
    if not cfg_path.is_file():
        cfg_path = run_dir / "resolved_config.json"
    if cfg_path.is_file():
        cfg_doc, _ = read_json_strict(cfg_path, field="resolved_config.json")
        if not isinstance(cfg_doc, Mapping) or cfg_doc.get("config_digest") != info["config_digest"]:
            raise _integrity_err("resolved_config.json", f"Config digest disagrees with the manifest in {run_dir}.")

    prov = man["provenance"]
    if isinstance(prov.get("execution"), Mapping):
        info["execution"] = copy.deepcopy(dict(prov["execution"]))
    elif isinstance(prov.get("fast_cuda_execution"), Mapping):
        info["execution"] = copy.deepcopy(dict(prov["fast_cuda_execution"]))

    def _extract_slot(slot_obj: Any) -> dict[str, Any] | None:
        if not isinstance(slot_obj, Mapping) or not slot_obj.get("available"):
            return None
        ce = slot_obj.get("candidate_eval") if isinstance(slot_obj.get("candidate_eval"), Mapping) else {}
        cand = ce.get("candidate") if isinstance(ce.get("candidate"), Mapping) else {}
        return {
            "commit_seq": slot_obj.get("commit_seq"),
            "eval_score": ce.get("eval_score"),
            "seq_digest": cand.get("seq_digest"),
            "var_seqs": copy.deepcopy(dict(cand["var_seqs"])) if isinstance(cand.get("var_seqs"), Mapping) else None,
        }

    best_slot = _extract_slot(man.get("best_result"))
    final_slot = _extract_slot(man.get("final_result"))
    info["best"] = best_slot
    info["final"] = final_slot

    art = man.get("artifacts") if isinstance(man.get("artifacts"), Mapping) else {}
    snaps = art.get("snapshots") if isinstance(art, Mapping) else None
    if not isinstance(snaps, list):
        snaps = man.get("snapshots")
    if isinstance(snaps, list) and snaps:
        valid_snaps = [
            s for s in snaps if isinstance(s, Mapping) and isinstance(s.get("snapshot_id"), str)
        ]
        if valid_snaps:
            valid_snaps.sort(key=lambda s: (int(s.get("step_index", -1)), str(s["snapshot_id"])))
            latest = valid_snaps[-1]
            snap_id = str(latest["snapshot_id"])
            snap_json = run_dir / "snapshots" / snap_id / "snapshot.json"
            if snap_json.is_file():
                info["latest_snapshot_id"] = snap_id

    if loaded.run_status == RunStatus.COMPLETED and best_slot is not None and final_slot is not None:
        info["verified_completed"] = True
    return info


def _inspect_tracked_run(t_state: Mapping[str, Any]) -> dict[str, Any]:
    """A directory alone cannot establish ownership of a result or snapshot."""
    tid = t_state["task_id"]
    tracked = t_state.get("active_run_dir")
    attempt = next((a for a in reversed(t_state["attempts"]) if a.get("output_dir")), {})
    if tracked != attempt.get("output_dir") or (
        tracked is not None and (not isinstance(tracked, str) or Path(tracked).parent != Path(t_state["task_dir"]))
    ):
        raise _integrity_err(f"tasks.{tid}.active_run_dir", f"Run directory {tracked} disagrees with attempt history.")

    insp = _inspect_existing_run_dir(Path(tracked)) if tracked else {}
    if t_state["status"] == "COMPLETED" and not insp.get("verified_completed"):
        raise _integrity_err(f"tasks.{tid}", f"Cannot verify the recorded completion of task {tid!r} in {tracked}.")
    if not insp.get("run_id"):
        return insp
    for key, disk_key in (("run_id", "run_id"), ("resolved_config_digest", "config_digest")):
        expected = t_state.get(key)
        if not expected or expected != attempt.get(key) or expected != insp.get(disk_key):
            raise _integrity_err(
                f"tasks.{tid}.{key}",
                f"Run directory {tracked} has {disk_key}={insp.get(disk_key)!r}, expected batch-recorded {expected!r}.",
            )
    return insp


def _next_attempt_dir(task_dir: Path, attempts: list[Mapping[str, Any]], *, is_resume: bool) -> Path:
    if not attempts and not (task_dir / "run").exists():
        return task_dir / "run"
    idx = len(attempts) + 1
    suffix = "_resume" if is_resume else ""
    while True:
        cand = task_dir / f"attempt_{idx:04d}{suffix}"
        if not cand.exists():
            return cand
        idx += 1


def _diag_summary_dict(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, HallucinationLabError):
        d = exc.diagnostic
        return {
            "code": d.code.value,
            "phase": d.phase,
            "field": d.field,
            "message": d.message,
            "impact": d.impact,
        }
    return {
        "code": ErrorCode.EXECUTION.value,
        "phase": "batch.task",
        "field": None,
        "message": f"{type(exc).__name__}: {exc}",
        "impact": "Task failed with an unexpected exception.",
    }


def _binding_resolver(
    inputs: Mapping[str, Any],
    extensions: ExtensionBindings | None,
    task_extensions: Mapping[str, ExtensionBindings] | None,
    named_extensions: Mapping[str, ExtensionBindings] | None,
) -> Callable[[Mapping[str, Any]], tuple[dict[str, str], ExtensionBindings | None]]:
    """Parse the CLI once. The preview and each attempt use the same binding rules."""
    cli_binding_maps = {
        key: _normalize_cli_binding_map(inputs.get(key), f"inputs.{key}")
        for key in ("loss_bindings", "eval_loss_bindings", "optimizer_bindings")
    }
    default_inputs_ext = {
        k: (str(inputs[k]).strip() if inputs.get(k) is not None else None)
        for k in ("loss_impl", "eval_loss_impl", "optimizer_impl")
    }
    return partial(
        _resolve_task_extension_bindings,
        default_inputs_ext=default_inputs_ext,
        cli_binding_maps=cli_binding_maps,
        default_bindings=extensions,
        task_extensions=task_extensions,
        named_extensions=named_extensions,
    )


def _resolve_task_extension_bindings(
    task: Mapping[str, Any],
    *,
    default_inputs_ext: Mapping[str, str | None],
    cli_binding_maps: Mapping[str, Mapping[str, str]],
    default_bindings: ExtensionBindings | None,
    task_extensions: Mapping[str, ExtensionBindings] | None,
    named_extensions: Mapping[str, ExtensionBindings] | None,
) -> tuple[dict[str, str], ExtensionBindings | None]:
    """Resolve per-task extensions strictly from explicit caller bindings without importing from config files."""
    task_id = task["task_id"]
    task_refs = task.get("extension_refs") or {}
    role_specs = (
        ("opt_loss", "loss_ref", "loss_impl", "loss_bindings"),
        ("eval_loss", "eval_loss_ref", "eval_loss_impl", "eval_loss_bindings"),
        ("optimizer", "optimizer_ref", "optimizer_impl", "optimizer_bindings"),
    )
    inputs_ext: dict[str, str] = {}
    py_kwargs: dict[str, Any] = {"opt_loss": None, "eval_loss": None, "optimizer": None}

    py_task = task_extensions.get(task_id) if task_extensions is not None else None

    for role, ref_key, impl_key, map_key in role_specs:
        ref_name = task_refs.get(ref_key)
        cli_map = cli_binding_maps.get(map_key) or {}

        # 1. Explicit per-task binding by task_id
        py_task_val = getattr(py_task, role, None) if py_task is not None else None
        cli_task_val = cli_map.get(task_id)
        if py_task_val is not None and cli_task_val is not None:
            raise _usage_err(
                f"tasks.{task_id}.{role}",
                f"Conflicting explicit bindings for task {task_id!r} role {role!r}: both Python task_extensions and CLI {map_key} provided.",
            )
        if py_task_val is not None:
            py_kwargs[role] = py_task_val
            continue
        if cli_task_val is not None:
            inputs_ext[impl_key] = cli_task_val
            continue

        # 2. Explicit non-executable reference name declared in task config/manifest
        if ref_name is not None:
            py_named_obj = named_extensions.get(ref_name) if named_extensions is not None else None
            py_named_val = getattr(py_named_obj, role, None) if py_named_obj is not None else None
            cli_named_val = cli_map.get(ref_name)
            if py_named_val is not None and cli_named_val is not None:
                raise _usage_err(
                    f"tasks.{task_id}.{ref_key}",
                    f"Conflicting explicit bindings for reference {ref_name!r} role {role!r}: both Python named_extensions and CLI {map_key} provided.",
                )
            if py_named_val is not None:
                py_kwargs[role] = py_named_val
                continue
            if cli_named_val is not None:
                inputs_ext[impl_key] = cli_named_val
                continue
            raise _contract_err(
                f"tasks.{task_id}.{ref_key}",
                f"Task {task_id!r} references unbound {ref_key}={ref_name!r}. "
                f"Bind {ref_name!r} via --bind-{ref_key.removesuffix('_ref').replace('_', '-')} {ref_name}=pkg.mod:attr "
                "or Python API (named_extensions / task_extensions).",
                phase="extensions.bind",
            )

        # 3. Caller default binding (only when no task-specific binding or *_ref was declared)
        py_def_val = getattr(default_bindings, role, None) if default_bindings is not None else None
        cli_def_val = default_inputs_ext.get(impl_key)
        if py_def_val is not None:
            py_kwargs[role] = py_def_val
        elif cli_def_val is not None:
            inputs_ext[impl_key] = cli_def_val

    py_bind = ExtensionBindings(**py_kwargs) if any(v is not None for v in py_kwargs.values()) else None
    return inputs_ext, py_bind


def _build_batch_summary(
    *,
    batch_id: str,
    batch_dir: Path,
    manifest: Mapping[str, Any],
    state: Mapping[str, Any],
    batch_wall_seconds: float,
    runtime_stats: Mapping[str, Any],
    interrupted: bool,
    aborted_early: bool,
    executed_task_ids: set[str] | None = None,
    backend_plan: Mapping[str, Any] | None = None,
    jax_allocator: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    task_states = state["tasks"]
    total = len(task_states)
    completed = sum(1 for t in task_states if t["status"] == "COMPLETED")
    stopped = sum(1 for t in task_states if t["status"] == "STOPPED")
    failed = sum(1 for t in task_states if t["status"] == "FAILED")
    interrupted_cnt = sum(1 for t in task_states if t["status"] == "INTERRUPTED")
    pending = sum(1 for t in task_states if t["status"] == "PENDING")

    # An unvisited task can still carry an interruption from a previous call.
    if interrupted or (interrupted_cnt > 0 and not aborted_early):
        batch_status = "INTERRUPTED"
    elif aborted_early:
        batch_status = "FAILED"
    elif failed > 0:
        batch_status = "COMPLETED_WITH_FAILURES"
    elif stopped > 0:
        batch_status = "STOPPED"
    elif completed == total:
        batch_status = "COMPLETED"
    else:
        batch_status = "INCOMPLETE"

    newly_completed = skipped_completed = resumed = 0
    exec_walls: list[float] = []
    all_executed_walls: list[float] = []
    for task in task_states:
        if task.get("skipped_completed"):
            if task["status"] == "COMPLETED":
                skipped_completed += 1
            continue
        if executed_task_ids is not None and str(task.get("task_id")) not in executed_task_ids:
            continue

        # The attempt records the mode even on failure. Task-level snapshot
        # fields can still describe a previous invocation.
        attempts = task.get("attempts")
        if attempts and attempts[-1].get("mode") == "resume":
            resumed += 1
        if task["status"] == "COMPLETED":
            newly_completed += 1
        if task.get("wall_seconds") is not None:
            wall = float(task["wall_seconds"])
            all_executed_walls.append(wall)
            if task["status"] == "COMPLETED":
                exec_walls.append(wall)

    gpu_active_s = sum(all_executed_walls, 0.0)
    cold_wall = exec_walls[0] if exec_walls else None
    warm_walls = exec_walls[1:]
    tph_new = (
        (newly_completed / (batch_wall_seconds / 3600.0))
        if batch_wall_seconds > 0 and newly_completed > 0
        else 0.0
    )

    p50 = _quantile_r7(exec_walls, 0.50)
    p95 = _quantile_r7(exec_walls, 0.95)
    wp50 = _quantile_r7(warm_walls, 0.50)
    wp95 = _quantile_r7(warm_walls, 0.95)

    return {
        "schema_version": BATCH_SCHEMA_VERSION,
        "batch_id": batch_id,
        "batch_status": batch_status,
        "batch_dir": str(batch_dir),
        "queue_digest": manifest["queue_digest"],
        "manifest_relpath": "batch_manifest.json",
        "state_relpath": "batch_state.json",
        "summary_relpath": "batch_summary.json",
        "updated_utc": utc_now_iso(),
        "counts": {
            "total_tasks": total,
            "completed_tasks": completed,
            "newly_completed_tasks": newly_completed,
            "skipped_completed_tasks": skipped_completed,
            "resumed_tasks": resumed,
            "stopped_tasks": stopped,
            "failed_tasks": failed,
            "interrupted_tasks": interrupted_cnt,
            "pending_tasks": pending,
        },
        "timing": {
            "batch_wall_seconds": round(float(batch_wall_seconds), 6),
            "gpu_active_seconds": round(gpu_active_s, 6),
            "throughput_newly_completed_tasks_per_hour": round(tph_new, 4),
            "cold_first_task_wall_seconds": None if cold_wall is None else round(cold_wall, 6),
            "task_wall_p50_seconds": None if p50 is None else round(float(p50), 6),
            "task_wall_p95_seconds": None if p95 is None else round(float(p95), 6),
            "warm_tasks_wall_p50_seconds": None if wp50 is None else round(float(wp50), 6),
            "warm_tasks_wall_p95_seconds": None if wp95 is None else round(float(wp95), 6),
        },
        "backend_plan": copy.deepcopy(dict(backend_plan)) if backend_plan is not None else None,
        "jax_allocator": copy.deepcopy(dict(jax_allocator)) if jax_allocator is not None else None,
        "runtime_stats": dict(runtime_stats),
        "tasks": [copy.deepcopy(t) for t in task_states],
    }


def _reconcile_resume_state(
    *,
    manifest: Mapping[str, Any],
    existing_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Strictly verify and map existing batch_state.json tasks by task_id & identity digest."""
    if existing_state.get("batch_id") != manifest.get("batch_id"):
        raise _integrity_err(
            "batch_state.batch_id",
            f"batch_state.json batch_id={existing_state.get('batch_id')!r} disagrees with manifest {manifest.get('batch_id')!r}.",
        )
    if (
        existing_state.get("queue_digest") is not None
        and existing_state.get("queue_digest") != manifest.get("queue_digest")
    ):
        raise _integrity_err(
            "batch_state.queue_digest",
            "batch_state.json queue_digest disagrees with batch_manifest.json queue_digest.",
        )

    raw_state_tasks = existing_state.get("tasks")
    if not isinstance(raw_state_tasks, list):
        raise _integrity_err("batch_state.tasks", "batch_state.json tasks field must be a list.")

    state_by_id: dict[str, dict[str, Any]] = {}
    for idx, st in enumerate(raw_state_tasks):
        if not isinstance(st, Mapping) or not isinstance(st.get("task_id"), str):
            raise _integrity_err(f"batch_state.tasks[{idx}]", "Malformed task entry in batch_state.json.")
        tid = st["task_id"]
        if tid in state_by_id:
            raise _integrity_err(f"batch_state.tasks[{idx}]", f"Duplicate task_id {tid!r} in batch_state.json.")
        state_by_id[tid] = copy.deepcopy(dict(st))

    manifest_tasks = manifest["tasks"]
    manifest_ids = [t["task_id"] for t in manifest_tasks]
    if set(state_by_id.keys()) != set(manifest_ids):
        raise _integrity_err(
            "batch_state.tasks",
            f"batch_state.json task_ids {sorted(state_by_id.keys())} do not match manifest task_ids {sorted(manifest_ids)}.",
        )

    ordered_tasks: list[dict[str, Any]] = []
    for m_t in manifest_tasks:
        tid = m_t["task_id"]
        st = state_by_id[tid]
        if st.get("task_dir") != m_t["task_dir"]:
            raise _integrity_err(
                f"tasks.{tid}.task_dir",
                f"State task_dir {st.get('task_dir')!r} disagrees with manifest {m_t['task_dir']!r}.",
            )
        if st.get("task_identity_digest") != m_t["task_identity_digest"]:
            raise _integrity_err(
                f"tasks.{tid}.task_identity_digest",
                f"State task_identity_digest {st.get('task_identity_digest')!r} disagrees with manifest {m_t['task_identity_digest']!r}.",
            )
        attempts = st.get("attempts")
        if not isinstance(attempts, list) or any(not isinstance(a, Mapping) for a in attempts):
            raise _integrity_err(f"tasks.{tid}.attempts", "Invalid attempt history in batch_state.json.")
        if st["status"] == "RUNNING":
            # The previous writer exited before recording this attempt. The live
            # path was for monitoring only. Recover the last recorded outcome.
            st["status"] = attempts[-1]["status"] if attempts else "PENDING"
            previous = next((a for a in reversed(attempts) if a.get("output_dir")), {})
            st["active_run_dir"] = previous.get("output_dir")
            st["run_id"] = previous.get("run_id")
            st["resolved_config_digest"] = previous.get("resolved_config_digest")
            st["error"] = attempts[-1].get("error") if attempts else None
        if st["status"] == "COMPLETED":
            # Reject corrupt completions before changing any batch files.
            _inspect_tracked_run(st)
        # A skip belongs to one invocation, which may end before visiting this task.
        st["skipped_completed"] = False
        ordered_tasks.append(st)

    reconciled = copy.deepcopy(dict(existing_state))
    reconciled["tasks"] = ordered_tasks
    return reconciled


def _read_resume_manifest(
    path: Path,
    *,
    expected_digest: str | None = None,
) -> dict[str, Any]:
    """Check the queue and the files it refers to before reusing any state."""
    manifest, _ = read_json_strict(path, field="batch_manifest.json")
    _verify_manifest_integrity(manifest)
    if manifest.get("output_dir") != str(path.parent):
        raise _conflict_err(
            "batch_manifest.output_dir",
            f"Saved batch output_dir {manifest.get('output_dir')!r} differs from {path.parent}. "
            "Resume from the original batch directory.",
        )
    if expected_digest is not None and manifest["queue_digest"] != expected_digest:
        raise _conflict_err(
            "batch_manifest.json",
            "Existing batch_manifest.json queue_digest disagrees with current batch specification or config file content. "
            "Use a new output directory for modified queues/configs.",
        )
    _verify_manifest_config_files_unchanged(manifest)
    return manifest


def _resume_without_spec(
    output_dir: Path | None,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
    request_version: int,
) -> dict[str, Any] | None:
    """Only an explicit resume with no new task specification can adopt a saved queue."""
    resume_mode = str(inputs.get("resume_mode", "fresh"))
    has_spec = (
        inputs.get("batch_config_path") is not None
        or inputs.get("config_path") is not None
        or (isinstance(config, Mapping) and len(config) > 0)
        or inputs.get("seeds") is not None
    )
    if has_spec or output_dir is None or resume_mode not in ("auto", "skip_completed"):
        return None
    path = output_dir / "batch_manifest.json"
    if not path.is_file():
        return None
    _reject_pure_manifest_resume_compute_overrides(inputs=inputs, overrides=overrides)
    validate_request_version(request_version, field="version", phase="config.version")
    return _read_resume_manifest(path)


def check_batch_request(
    *,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
    request_version: int,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
) -> dict[str, Any]:
    """Strictly read-only preflight validation of a batch specification, bindings, and destination."""
    output_dir = Path(os.fspath(inputs["output_dir"])).resolve() if inputs.get("output_dir") is not None else None
    resolve_bindings = _binding_resolver(inputs, extensions, task_extensions, named_extensions)
    manifest = _resume_without_spec(output_dir, inputs, config, overrides, request_version)
    if manifest is not None:
        for task in manifest["tasks"]:
            resolve_bindings(task)
        backend_plan = _plan_batch_backend_allocator(
            tasks=manifest.get("tasks") or (),
            fail_fast_on_config_error=True,
        )
        jax_allocator = inspect_jax_client_allocator_state(
            mixed_jax_and_cuda=backend_plan["mixed_jax_and_cuda"],
            reason=backend_plan["allocator_reason"],
        )
        return {
            "schema_version": BATCH_SCHEMA_VERSION,
            "mode": "resume_existing_manifest",
            "queue_digest": manifest.get("queue_digest"),
            "task_count": len(manifest.get("tasks", [])),
            "output_dir": str(output_dir),
            "task_ids": [t.get("task_id") for t in manifest.get("tasks", [])],
            "backend_plan": backend_plan,
            "jax_allocator": jax_allocator,
        }

    norm_inputs = dict(inputs)
    if norm_inputs.get("output_dir") is None:
        norm_inputs["output_dir"] = str((Path.cwd() / "__check_batch_preview__").resolve())
    spec = normalize_batch_spec(
        inputs=norm_inputs,
        config=config,
        overrides=overrides,
        request_version=request_version,
    )
    for task in spec["tasks"]:
        resolve_bindings(task)

    dest_exists = output_dir is not None and output_dir.exists()
    if dest_exists and not output_dir.is_dir():
        raise _conflict_err(
            "inputs.output_dir",
            f"Batch output_dir exists and is not a directory: {output_dir}",
        )
    manifest_exists = output_dir is not None and (output_dir / "batch_manifest.json").is_file()
    if dest_exists and spec["batch_options"]["resume_mode"] == "fresh":
        if any(output_dir.iterdir()):
            raise _conflict_err(
                "inputs.output_dir",
                f"Batch output_dir already exists and is non-empty ({output_dir}); use resume_mode='auto' or a fresh directory.",
            )
    if manifest_exists and spec["batch_options"]["resume_mode"] in ("auto", "skip_completed"):
        _read_resume_manifest(output_dir / "batch_manifest.json", expected_digest=spec["queue_digest"])

    backend_plan = _plan_batch_backend_allocator(
        tasks=spec["tasks"],
        fail_fast_on_config_error=True,
    )
    jax_allocator = inspect_jax_client_allocator_state(
        mixed_jax_and_cuda=backend_plan["mixed_jax_and_cuda"],
        reason=backend_plan["allocator_reason"],
    )

    return {
        "schema_version": BATCH_SCHEMA_VERSION,
        "mode": spec["source_kind"],
        "queue_digest": spec["queue_digest"],
        "task_count": len(spec["tasks"]),
        "batch_options": spec["batch_options"],
        "output_dir": None if output_dir is None else str(output_dir),
        "destination_exists": dest_exists,
        "manifest_exists": manifest_exists,
        "task_ids": [t["task_id"] for t in spec["tasks"]],
        "task_identity_digests": {t["task_id"]: t["task_identity_digest"] for t in spec["tasks"]},
        "backend_plan": backend_plan,
        "jax_allocator": jax_allocator,
    }


def _prepare_manifest(
    output_dir: Path,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
    request_version: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Choose a new or verified queue and this invocation's retry/resume options."""
    manifest = _resume_without_spec(output_dir, inputs, config, overrides, request_version)
    if manifest is not None:
        raw_bopts = manifest.get("batch_options")
        if not isinstance(raw_bopts, Mapping):
            raise _integrity_err("batch_manifest.batch_options", "batch_manifest.json is missing required batch_options mapping.")
        batch_opts = dict(raw_bopts)
        batch_opts["resume_mode"] = str(inputs["resume_mode"])
        if inputs.get("continue_on_error") is not None:
            batch_opts["continue_on_error"] = _parse_bool_flag(inputs["continue_on_error"], "inputs.continue_on_error")
        if inputs.get("retry_failed") is not None:
            batch_opts["retry_failed"] = _parse_bool_flag(inputs["retry_failed"], "inputs.retry_failed")
            if batch_opts["retry_failed"] and int(batch_opts.get("max_retries", 0)) == 0:
                batch_opts["max_retries"] = 1
        return manifest, batch_opts

    manifest_path = output_dir / "batch_manifest.json"
    spec = normalize_batch_spec(
        inputs=inputs,
        config=config,
        overrides=overrides,
        request_version=request_version,
    )
    batch_opts = spec["batch_options"]
    resume_mode = batch_opts["resume_mode"]

    if output_dir.exists() and not output_dir.is_dir():
        raise _conflict_err(
            "inputs.output_dir",
            f"Batch output_dir exists and is not a directory: {output_dir}",
        )
    if manifest_path.is_file():
        if resume_mode == "fresh":
            raise _conflict_err(
                "inputs.output_dir",
                f"Batch output directory already contains batch_manifest.json ({output_dir}); use resume_mode='auto' or a new directory.",
            )
        return _read_resume_manifest(manifest_path, expected_digest=spec["queue_digest"]), batch_opts

    if output_dir.exists() and any(output_dir.iterdir()):
        raise _conflict_err(
            "inputs.output_dir",
            f"Batch output directory already exists and is non-empty without batch_manifest.json: {output_dir}",
        )
    batch_id = f"batch-{spec['queue_digest'][:12]}"
    manifest = {
        **spec,
        "batch_id": batch_id,
        "created_utc": utc_now_iso(),
    }
    return manifest, batch_opts


def _load_or_create_state(state_path: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the manifest immutable. Only this separate state file tracks progress."""
    if state_path.is_file():
        existing_state, _ = read_json_strict(state_path, field="batch_state.json")
        return _reconcile_resume_state(manifest=manifest, existing_state=existing_state)
    return {
        "schema_version": BATCH_SCHEMA_VERSION,
        "batch_id": str(manifest["batch_id"]),
        "queue_digest": manifest["queue_digest"],
        "created_utc": utc_now_iso(),
        "updated_utc": utc_now_iso(),
        "tasks": [
            {
                "index": t["index"],
                "task_id": t["task_id"],
                "task_dir": t["task_dir"],
                "task_identity_digest": t["task_identity_digest"],
                "status": "PENDING",
                "run_id": None,
                "resolved_config_digest": None,
                "active_run_dir": None,
                "resumed_from_run_dir": None,
                "resumed_from_snapshot_id": None,
                "skipped_completed": False,
                "wall_seconds": None,
                "best": None,
                "final": None,
                "execution": None,
                "error": None,
                "attempts": [],
            }
            for t in manifest["tasks"]
        ],
    }


def _finish_task(
    session: ResidentRuntime | None,
    adapter: Any,
    shape: tuple[int, int],
    exc: BaseException | None = None,
) -> None:
    """A supplied adapter remains caller-owned. Only the resident session releases pooled resources."""
    if session is not None and adapter is not None:
        session.finish_task(
            adapter=adapter,
            max_token_bucket=shape[0],
            max_recycles=shape[1],
            failed=exc is not None,
            exc=exc,
        )
    elif callable(getattr(adapter, "clear_detached_prefix_cache", None)):
        adapter.clear_detached_prefix_cache()


def execute_batch(
    *,
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
    request_version: int,
    run_task_fn: Callable[..., Any],
    resume_task_fn: Callable[..., Any],
    reconstruct_resolved_config_fn: Callable[[Mapping[str, Any]], ResolvedConfig],
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    adapter: Any | None = None,
    on_task_event: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> tuple[RunStatus, dict[str, Any]]:
    """Execute a sequential single-GPU resident batch with strict isolation, identity checks, and resume."""
    t_batch_start = time.perf_counter()
    output_dir = Path(os.fspath(inputs["output_dir"])).resolve()
    manifest_path = output_dir / "batch_manifest.json"
    resolve_bindings = _binding_resolver(inputs, extensions, task_extensions, named_extensions)

    def _prepare() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        manifest, batch_opts = _prepare_manifest(output_dir, inputs, config, overrides, request_version)
        for task in manifest["tasks"]:
            resolve_bindings(task)
        backend_plan = _plan_batch_backend_allocator(
            tasks=manifest["tasks"],
            fail_fast_on_config_error=not bool(batch_opts["continue_on_error"]),
        )
        return manifest, batch_opts, backend_plan

    # Validate new requests before mkdir. Lock an existing directory before
    # reading its manifest, and keep ownership through the final state write.
    prepared = None
    if not output_dir.exists():
        prepared = _prepare()
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise _conflict_err(
                "inputs.output_dir",
                f"Cannot create batch output directory {output_dir}: {type(exc).__name__}.",
            ) from exc
    try:
        fd = os.open(output_dir, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as exc:
        raise _conflict_err(
            "inputs.output_dir",
            f"Cannot open batch output directory {output_dir}: {type(exc).__name__}.",
        ) from exc
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise _conflict_err("inputs.output_dir", f"Another writer owns batch directory {output_dir}.") from exc
        if prepared is not None and any(output_dir.iterdir()):
            raise _conflict_err("inputs.output_dir", f"Batch directory changed during validation: {output_dir}.")
        manifest, batch_opts, backend_plan = prepared or _prepare()
        if not manifest_path.is_file():
            atomic_write_json(manifest_path, manifest, allow_overwrite=False)
        return _execute_batch_locked(
            output_dir, manifest, batch_opts, backend_plan, t_batch_start,
            resolve_bindings, run_task_fn, resume_task_fn, reconstruct_resolved_config_fn,
            adapter, on_task_event,
        )
    finally:
        os.close(fd)


@contextlib.contextmanager
def _capture_batch_signals() -> Iterator[list[int]]:
    """Record SIGINT/SIGTERM while a batch runs and restore prior handlers on exit."""
    interrupted_sig: list[int] = []
    prev_sigint: Any = None
    prev_sigterm: Any = None

    def _handler(signum: int, _frame: Any) -> None:
        interrupted_sig.append(int(signum))

    try:
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)
    except ValueError:
        prev_sigint = prev_sigterm = None
    try:
        yield interrupted_sig
    finally:
        if prev_sigint is not None:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            except ValueError:
                pass


def _start_batch_session(
    adapter: Any | None,
    backend_plan: Mapping[str, Any],
    batch_opts: Mapping[str, Any],
) -> tuple[ResidentRuntime | None, dict[str, Any]]:
    """Initialize JAX allocator settings and the resident session when no adapter is injected."""
    if adapter is not None:
        jax_allocator_state = inspect_jax_client_allocator_state(
            mixed_jax_and_cuda=backend_plan["mixed_jax_and_cuda"],
            reason=backend_plan["allocator_reason"],
        )
        jax_allocator_state["injected_adapter"] = True
        return None, jax_allocator_state

    if backend_plan["resolved_task_count"] > 0:
        jax_allocator_state = configure_jax_client_allocator(
            mixed_jax_and_cuda=backend_plan["mixed_jax_and_cuda"],
            reason=backend_plan["allocator_reason"],
        )
        configure_deterministic_xla_flags()
        session = ResidentRuntime(
            adapter_cache_maxsize=int(batch_opts["adapter_cache_maxsize"]),
            compiled_cache_maxsize=int(batch_opts["compiled_cache_maxsize"]),
            pack_cache_maxsize=int(batch_opts["pack_cache_maxsize"]),
            large_token_threshold=int(batch_opts["large_token_threshold"]),
            trim_cuda_mempool=bool(batch_opts["trim_cuda_mempool"]),
            release_fwd_on_r0_large=bool(batch_opts["release_fwd_on_r0_large"]),
        )
        return session, jax_allocator_state

    return None, inspect_jax_client_allocator_state(mixed_jax_and_cuda=False, reason="no_resolvable_tasks")


def _plan_task_action(
    t_state: dict[str, Any],
    *,
    resume_mode: str,
    retry_failed: bool,
    max_retries: int,
) -> tuple[str, Path | None, str | None]:
    """Decide whether to preserve a failure, skip a verified completion, resume, or run fresh."""
    if resume_mode in ("auto", "skip_completed"):
        # Check FAILED preservation & bounded retry first (even when no attempt_dir was created).
        if t_state["status"] == "FAILED":
            failed_attempts = sum(1 for a in t_state["attempts"] if a.get("status") == "FAILED")
            if (not retry_failed) or failed_attempts >= (1 + max_retries):
                return "preserve_failed", None, None

        insp = _inspect_tracked_run(t_state)
        if insp.get("run_id"):
            candidate_dir = Path(t_state["active_run_dir"])
            if insp["verified_completed"]:
                t_state["status"] = "COMPLETED"
                t_state["skipped_completed"] = True
                t_state["run_id"] = insp.get("run_id")
                t_state["active_run_dir"] = str(candidate_dir)
                t_state["wall_seconds"] = 0.0
                t_state["best"] = insp.get("best")
                t_state["final"] = insp.get("final")
                t_state["execution"] = insp.get("execution")
                t_state["error"] = None
                return "skip_completed", None, None

            if (
                resume_mode == "auto"
                and insp.get("run_status") in ("INTERRUPTED", "STOPPED")
                and insp.get("latest_snapshot_id") is not None
            ):
                return "resume", candidate_dir, str(insp["latest_snapshot_id"])
    elif t_state["status"] == "COMPLETED":
        t_state["skipped_completed"] = True
        t_state["wall_seconds"] = 0.0
        return "skip_completed_silent", None, None

    return "run", None, None


def _dispatch_task_attempt(
    *,
    t_spec: Mapping[str, Any],
    attempt: dict[str, Any],
    session: ResidentRuntime | None,
    interrupted_sig: Sequence[int],
    resolve_bindings: Callable[[Mapping[str, Any]], tuple[dict[str, str], ExtensionBindings | None]],
    run_task_fn: Callable[..., Any],
    resume_task_fn: Callable[..., Any],
    reconstruct_resolved_config_fn: Callable[[Mapping[str, Any]], ResolvedConfig],
) -> Any:
    """Resolve config, acquire/prepare the adapter, and invoke the single-task run or resume callback."""
    resume_parent_dir: Path | None = attempt["resume_parent_dir"]
    resume_snapshot_id: str | None = attempt["resume_snapshot_id"]
    attempt_dir: Path = attempt["dir"]
    attempt_is_resume = resume_parent_dir is not None and resume_snapshot_id is not None
    inputs_ext, py_bindings = resolve_bindings(t_spec)

    def _on_prepared_shape(actual_max_tok: int, actual_max_rec: int) -> None:
        attempt["observed_shape"] = (int(actual_max_tok), int(actual_max_rec))
        if interrupted_sig:
            raise _BatchInitInterrupted(f"Signal {interrupted_sig[-1]} received before GPU execution.")
        active = attempt["adapter"]
        if session is not None and active is not None:
            session.prepare_for_task(
                adapter=active,
                max_token_bucket=int(actual_max_tok),
                max_recycles=int(actual_max_rec),
            )

    if attempt_is_resume:
        assert resume_parent_dir is not None and resume_snapshot_id is not None
        parent_cfg_path = resume_parent_dir / "config" / "resolved_config.json"
        if not parent_cfg_path.is_file():
            parent_cfg_path = resume_parent_dir / "resolved_config.json"
        parent_cfg_doc, _ = read_json_strict(parent_cfg_path, field="resolved_config.json")
        resolved_for_pool = reconstruct_resolved_config_fn(parent_cfg_doc)
    else:
        resolved_for_pool = resolve_config(
            config_path=t_spec["config_path"],
            config=t_spec["config"] if t_spec["config_path"] is None else None,
            overrides=t_spec["overrides"] or None,
            base_dir=t_spec["base_dir"],
            operation="run",
            request_version=SCHEMA_VERSION,
        )

    # Both paths select the adapter from the effective config. Resume
    # also has to honor the precision defaults of older snapshots.
    attempt["resolved_cfg_digest"] = resolved_for_pool.config_digest
    attempt["observed_shape"] = estimate_workload_shape(resolved_for_pool)
    if session is not None:
        active_adapter = session.acquire_adapter(resolved_for_pool, from_saved_snapshot=attempt_is_resume)
        attempt["adapter"] = active_adapter
        session.clear_pre_task_caches(active_adapter)
    else:
        active_adapter = attempt["adapter"]
        if active_adapter is not None and callable(getattr(active_adapter, "clear_detached_prefix_cache", None)):
            active_adapter.clear_detached_prefix_cache()

    if interrupted_sig:
        phase = "resume" if attempt_is_resume else "task"
        raise _BatchInitInterrupted(f"Signal {interrupted_sig[-1]} received during {phase} initialization.")

    if attempt_is_resume:
        req_inputs: dict[str, Any] = {
            "run_dir": str(resume_parent_dir),
            "snapshot_id": resume_snapshot_id,
            "output_dir": str(attempt_dir),
            **inputs_ext,
        }
        return resume_task_fn(
            Request(operation="resume", version=SCHEMA_VERSION, inputs=req_inputs),
            extensions=py_bindings,
            adapter=active_adapter,
            _on_prepared_shape=_on_prepared_shape,
        )

    req_inputs = {"output_dir": str(attempt_dir), "base_dir": t_spec["base_dir"], **inputs_ext}
    if t_spec["config_path"] is not None:
        req_inputs["config_path"] = t_spec["config_path"]
    return run_task_fn(
        Request(
            operation="run",
            version=SCHEMA_VERSION,
            inputs=req_inputs,
            config=t_spec["config"] if t_spec["config_path"] is None else {},
            overrides=t_spec["overrides"],
        ),
        extensions=py_bindings,
        adapter=active_adapter,
        _on_prepared_shape=_on_prepared_shape,
    )


def _record_attempt_outcome(
    t_state: dict[str, Any],
    attempt: Mapping[str, Any],
    *,
    dir_recorded: bool,
    wall_seconds: float,
    status: str,
    run_id: str | None,
    insp: Mapping[str, Any],
    execution: Any,
    error: dict[str, Any] | None,
    update_resume_origin: bool = False,
) -> None:
    """Append one attempt record and update task state for either completion or failure."""
    resume_parent_dir: Path | None = attempt["resume_parent_dir"]
    resume_snapshot_id: str | None = attempt["resume_snapshot_id"]
    attempt_dir: Path | None = attempt["dir"]
    attempt_is_resume = resume_parent_dir is not None and resume_snapshot_id is not None
    effective_cfg_digest = insp.get("config_digest") or attempt["resolved_cfg_digest"]
    wall_rounded = round(wall_seconds, 6)
    output_dir_str = str(attempt_dir) if (dir_recorded and attempt_dir is not None) else None

    t_state["attempts"].append({
        "attempt_index": attempt["index"],
        "mode": "resume" if attempt_is_resume else "run",
        "output_dir": output_dir_str,
        "run_id": run_id,
        "resolved_config_digest": effective_cfg_digest,
        "status": status,
        "resumed_from_run_dir": str(resume_parent_dir) if attempt_is_resume else None,
        "resumed_from_snapshot_id": resume_snapshot_id if attempt_is_resume else None,
        "latest_snapshot_id": insp.get("latest_snapshot_id"),
        "started_utc": attempt["started_utc"],
        "ended_utc": utc_now_iso(),
        "wall_seconds": wall_rounded,
        "error": error,
        "execution": execution,
    })
    t_state["status"] = status
    if dir_recorded:
        t_state["run_id"] = run_id
        t_state["resolved_config_digest"] = effective_cfg_digest
        t_state["active_run_dir"] = output_dir_str
        t_state["best"] = insp.get("best")
        t_state["final"] = insp.get("final")
    else:
        prev_active_run_dir, prev_run_id, prev_cfg_digest = attempt["prior_run_refs"]
        t_state["run_id"] = prev_run_id
        t_state["resolved_config_digest"] = prev_cfg_digest
        t_state["active_run_dir"] = prev_active_run_dir
        t_state["best"] = t_state.get("best")
        t_state["final"] = t_state.get("final")
    if update_resume_origin and attempt_is_resume:
        t_state["resumed_from_run_dir"] = str(resume_parent_dir)
        t_state["resumed_from_snapshot_id"] = resume_snapshot_id
    t_state["wall_seconds"] = wall_rounded
    t_state["execution"] = execution
    t_state["error"] = error


def _record_task_completion(
    rec: Any,
    *,
    t_state: dict[str, Any],
    attempt: Mapping[str, Any],
    wall_seconds: float,
) -> str:
    """Inspect a finished attempt directory, update task state, and return its terminal status."""
    insp_done = _inspect_existing_run_dir(attempt["dir"])
    payload_dict = thaw_json_value(rec.payload) if rec.payload is not None else {}
    exec_s = (
        copy.deepcopy(payload_dict["execution"])
        if isinstance(payload_dict, Mapping) and isinstance(payload_dict.get("execution"), Mapping)
        else insp_done.get("execution")
    )
    status_final = rec.run_status.value if rec.run_status is not None else "COMPLETED"
    _record_attempt_outcome(
        t_state,
        attempt,
        dir_recorded=True,
        wall_seconds=wall_seconds,
        status=status_final,
        run_id=rec.run_id,
        insp=insp_done,
        execution=exec_s,
        error=None,
        update_resume_origin=True,
    )
    return status_final


def _handle_task_error(
    exc: BaseException,
    *,
    t_state: dict[str, Any],
    attempt: Mapping[str, Any],
    wall_seconds: float,
    interrupted_sig: Sequence[int],
) -> bool:
    """Classify a task exception, safely inspect any created run dir, and record the attempt.

    Returns True when the exception represents an interruption so the batch loop stops immediately.
    """
    is_interrupted = False
    run_id_err: str | None = None
    if isinstance(exc, KeyboardInterrupt) or interrupted_sig:
        is_interrupted = True
    elif isinstance(exc, HallucinationLabError):
        if exc.receipt is not None and exc.receipt.run_status == RunStatus.INTERRUPTED:
            is_interrupted = True
        if exc.receipt is not None and exc.receipt.run_id:
            run_id_err = exc.receipt.run_id
        elif exc.diagnostic.related_ids.get("run_id"):
            run_id_err = str(exc.diagnostic.related_ids["run_id"])

    attempt_dir: Path | None = attempt["dir"]
    dir_created = attempt_dir is not None and attempt_dir.exists()
    try:
        insp_err = _inspect_existing_run_dir(attempt_dir) if attempt_dir is not None and dir_created else {}
    except HallucinationLabError:
        # A broken partial write must not mask the original failure.
        insp_err = {}
    if insp_err.get("run_status") == "INTERRUPTED":
        is_interrupted = True
    if run_id_err is None and insp_err.get("run_id"):
        run_id_err = str(insp_err["run_id"])

    _record_attempt_outcome(
        t_state,
        attempt,
        dir_recorded=dir_created,
        wall_seconds=wall_seconds,
        status="INTERRUPTED" if is_interrupted else "FAILED",
        run_id=run_id_err,
        insp=insp_err,
        execution=insp_err.get("execution"),
        error=_diag_summary_dict(exc),
        update_resume_origin=False,
    )
    return is_interrupted


def _execute_batch_locked(
    output_dir: Path,
    manifest: Mapping[str, Any],
    batch_opts: Mapping[str, Any],
    backend_plan: Mapping[str, Any],
    t_batch_start: float,
    resolve_bindings: Callable[[Mapping[str, Any]], tuple[dict[str, str], ExtensionBindings | None]],
    run_task_fn: Callable[..., Any],
    resume_task_fn: Callable[..., Any],
    reconstruct_resolved_config_fn: Callable[[Mapping[str, Any]], ResolvedConfig],
    adapter: Any | None,
    on_task_event: Callable[[str, Mapping[str, Any]], None] | None,
) -> tuple[RunStatus, dict[str, Any]]:
    """Run queued tasks under the directory lock, persisting state and summary across outcomes."""
    batch_id = str(manifest["batch_id"])
    state_path = output_dir / "batch_state.json"
    summary_path = output_dir / "batch_summary.json"
    state = _load_or_create_state(state_path, manifest)

    def _persist_state() -> None:
        state["updated_utc"] = utc_now_iso()
        atomic_write_json(state_path, state)

    def _emit(event: str, t_state: Mapping[str, Any]) -> None:
        if on_task_event is not None:
            on_task_event(event, t_state)

    _persist_state()

    resume_mode = str(batch_opts["resume_mode"])
    continue_on_error = bool(batch_opts["continue_on_error"])
    retry_failed = bool(batch_opts["retry_failed"])
    max_retries = int(batch_opts["max_retries"])
    aborted_early = False
    first_abort_exc: BaseException | None = None
    interrupt_exc: BaseException | None = None
    executed_task_ids: set[str] = set()

    # Phase 1: Capture SIGINT/SIGTERM and start the resident session (if no adapter was injected).
    with contextlib.ExitStack() as signals:
        interrupted_sig = signals.enter_context(_capture_batch_signals())
        session, jax_allocator_state = _start_batch_session(adapter, backend_plan, batch_opts)

        # Phase 2: Execute tasks sequentially; skipped or preserved tasks stay outside executed_task_ids.
        try:
            for t_spec, t_state in zip(manifest["tasks"], state["tasks"]):
                if interrupted_sig:
                    break

                tid = t_spec["task_id"]
                assert t_state["task_id"] == tid and t_state["task_identity_digest"] == t_spec["task_identity_digest"]
                _verify_task_config_file_unchanged(t_spec)
                task_dir = Path(t_spec["task_dir"])

                action, resume_parent_dir, resume_snapshot_id = _plan_task_action(
                    t_state, resume_mode=resume_mode, retry_failed=retry_failed, max_retries=max_retries,
                )
                if action == "preserve_failed":
                    _persist_state()
                    _emit("task_preserved_failed", t_state)
                    continue
                if action in ("skip_completed", "skip_completed_silent"):
                    _persist_state()
                    if action == "skip_completed":
                        _emit("task_skipped_completed", t_state)
                    continue

                attempt_index = len(t_state["attempts"]) + 1
                started_utc = utc_now_iso()
                t_task_start = time.perf_counter()
                attempt: dict[str, Any] = {
                    "index": attempt_index,
                    "started_utc": started_utc,
                    "dir": None,
                    "resume_parent_dir": resume_parent_dir,
                    "resume_snapshot_id": resume_snapshot_id,
                    "adapter": adapter,
                    "observed_shape": (0, 0),
                    "resolved_cfg_digest": None,
                    "prior_run_refs": (
                        t_state.get("active_run_dir"),
                        t_state.get("run_id"),
                        t_state.get("resolved_config_digest"),
                    ),
                }

                executed_task_ids.add(tid)
                t_state["status"] = "RUNNING"
                t_state["error"] = None
                _persist_state()
                _emit("task_started", t_state)

                try:
                    task_dir.mkdir(parents=True, exist_ok=True)
                    attempt_dir = _next_attempt_dir(task_dir, t_state["attempts"], is_resume=(action == "resume"))
                    attempt["dir"] = attempt_dir
                    t_state["active_run_dir"] = str(attempt_dir)
                    t_state["run_id"] = None
                    t_state["resolved_config_digest"] = None
                    _persist_state()

                    rec = _dispatch_task_attempt(
                        t_spec=t_spec,
                        attempt=attempt,
                        session=session,
                        interrupted_sig=interrupted_sig,
                        resolve_bindings=resolve_bindings,
                        run_task_fn=run_task_fn,
                        resume_task_fn=resume_task_fn,
                        reconstruct_resolved_config_fn=reconstruct_resolved_config_fn,
                    )
                    dt_task = time.perf_counter() - t_task_start
                    _finish_task(session, attempt["adapter"], attempt["observed_shape"])

                    status_final = _record_task_completion(
                        rec, t_state=t_state, attempt=attempt, wall_seconds=dt_task,
                    )
                    _persist_state()
                    _emit("task_stopped" if status_final == "STOPPED" else "task_completed", t_state)

                except BaseException as exc:
                    dt_task = time.perf_counter() - t_task_start
                    _finish_task(session, attempt["adapter"], attempt["observed_shape"], exc)
                    is_interrupted = _handle_task_error(
                        exc, t_state=t_state, attempt=attempt, wall_seconds=dt_task, interrupted_sig=interrupted_sig,
                    )
                    _persist_state()

                    if is_interrupted:
                        interrupt_exc = exc
                        _emit("task_interrupted", t_state)
                        break
                    _emit("task_failed", t_state)
                    if not continue_on_error:
                        aborted_early = True
                        first_abort_exc = exc
                        break

        # Restore the original handlers before measuring batch time and publishing the result.
        finally:
            runtime_stats = (
                session.stats()
                if session is not None
                else ({"injected_adapter": True} if adapter is not None else {"resident_runtime_not_started": True})
            )
            if session is not None:
                session.close()
            signals.close()
            batch_wall = time.perf_counter() - t_batch_start
            summary = _build_batch_summary(
                batch_id=batch_id,
                batch_dir=output_dir,
                manifest=manifest,
                state=state,
                batch_wall_seconds=batch_wall,
                runtime_stats=runtime_stats,
                interrupted=bool(interrupted_sig or interrupt_exc is not None),
                aborted_early=aborted_early,
                executed_task_ids=executed_task_ids,
                backend_plan=backend_plan,
                jax_allocator=jax_allocator_state,
            )
            atomic_write_json(summary_path, summary)
            _persist_state()

    # Phase 4: Surface terminal interrupt/abort errors or map batch_status to RunStatus.
    if interrupted_sig or interrupt_exc is not None:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.EXECUTION,
                phase="batch.interrupt",
                field=None,
                impact="Batch execution interrupted before completing all tasks; state saved for resume.",
                message="Batch interrupted by signal; re-run with resume_mode='auto' to skip completed tasks and resume incomplete items.",
                related_ids={"batch_id": batch_id},
            )
        ) from interrupt_exc

    if aborted_early:
        if isinstance(first_abort_exc, HallucinationLabError):
            raise first_abort_exc
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.EXECUTION,
                phase="batch.execute",
                field=None,
                impact="Batch aborted early because continue_on_error=false and a task failed.",
                message=f"Batch aborted on task failure: {first_abort_exc}",
                related_ids={"batch_id": batch_id},
            )
        ) from first_abort_exc

    final_run_status = {
        "COMPLETED": RunStatus.COMPLETED,
        "STOPPED": RunStatus.STOPPED,
        "INTERRUPTED": RunStatus.INTERRUPTED,
    }.get(summary["batch_status"], RunStatus.FAILED)
    return final_run_status, summary
