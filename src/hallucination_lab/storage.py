"""Atomic job storage, immutable revisions, snapshots, control requests, and integrity verification.

Strict architectural boundaries (M1 §1, §4, §5):
- In-package dependency: ONLY ``hallucination_lab.contracts`` (plus Python stdlib).
- ZERO JAX or AF3 imports anywhere in this module.
- ZERO eager NumPy import at module load; numeric tensor archives use mature
  ``numpy.savez`` / ``numpy.load(..., allow_pickle=False)`` imported lazily
  inside array serialization helpers only (zero ``pickle``, zero ``eval``).
- Enforces:
  - Exclusive job directory claim via atomic ``os.mkdir`` + ``.owner.lock`` (``flock``).
  - Immutable revision manifests ``revisions/manifest_rXXXXXX.json`` atomically
    referenced by ``current.json`` (write -> fsync -> ``os.replace`` -> dir fsync).
  - Owner-only publication of commits, snapshots, and a single terminal transition.
  - Content-addressed Distogram persistence (keyed by actual tensor content + full
    evaluation identity so ``per_step`` distinct outputs for the same sequence never alias).
  - Lossless pickle-free tensor codec preserving 0-D ``shape=()``, ``bfloat16``
    finiteness + dtype restoration (without importing JAX), arbitrary valid keys
    (including ``'file'``), and reversible custom optimizer host state trees.
  - Strictly read-only ``load_run_state`` and ``load_and_verify_snapshot`` (never
    mutates source directories; verifies exact confirmed ``manifest_relpath`` and all
    artifacts; detects lost/dead owners via non-blocking ``LOCK_SH``).
  - Linearized control requests (``control/requests.json`` protected by ``control/.control.lock``)
    with strict ``version``/``run_id`` validation, idempotent duplicate reuse,
    checkpoint-before-stop support, and committed-manifest binding for ``DONE``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
from enum import Enum
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
from types import MappingProxyType
from typing import Any, Callable, Final, Iterator, Literal, Mapping, Sequence
import uuid

from hallucination_lab.contracts import (
    CandidateEval,
    ControlRequestRecord,
    Diagnostic,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    HardDecision,
    PROBLEM_BLOB_DIR_RELPATH,
    PrecisionPolicy,
    REQUIRED_STATIC_CONFIG_RELPATHS,
    RequestStatus,
    ResolvedConfig,
    Result,
    RunRecord,
    RunStatus,
    SCHEMA_VERSION,
    Snapshot,
    TERMINAL_RUN_STATUSES,
    canonical_typed_json_equal,
    compute_distogram_key_digest,
    diagnostic_to_dict,
    distogram_meta_relpath,
    expected_distogram_relpaths,
    iter_manifest_indexed_artifacts,
    iter_snapshot_indexed_artifacts,
    loads_json_strict,
    parse_problem_blob_relpath,
    problem_blob_relpath,
    reconstruct_candidate_eval_strict,
    reconstruct_eval_protocol_strict,
    reconstruct_hard_decision_strict,
    reconstruct_result_strict,
    resolve_distogram_ref_paths,
    sha256_canonical_json,
    validate_candidate_input_contract,
    validate_commit_and_opt_prefix,
    validate_commit_index_entry_against_doc,
    validate_committed_manifest_semantics,
    validate_confirmed_snapshot_index,
    validate_destination_outside_sources,
    validate_distogram_ref_binding,
    validate_done_checkpoint_snapshot_binding,
    validate_opt_step_record,
    validate_path_value,
    validate_persisted_rng_state_strict,
    validate_persisted_schedule_state_strict,
    validate_safe_relative_posix_path,
    validate_static_config_docs,
)

# Standard fixed-width numeric dtypes allowed in pickle-free NPZ archives.
# bfloat16 is stored as IEEE-754 uint16 raw bits and restored via ml_dtypes.bfloat16.
_ALLOWED_NUMPY_DTYPE_NAMES: frozenset[str] = frozenset({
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

# Bijective internal NPZ key prefixes preventing collisions with np.savez(file=...)
# or path separators while also tagging bfloat16 tensors self-descriptively.
_NPZ_KEY_PREFIX: str = "__hlk_"
_NPZ_BF16_PREFIX: str = "__hlbf_"

# Reversible optimizer_state_host leaf envelope tag (escaped cleanly if user dict uses it).
_OPT_LEAF_TAG: str = "__hl_opt_leaf__"

# Canonical content-addressed relative directory for immutable problem input blobs.
_HEX_CHARS: Final[frozenset[str]] = frozenset("0123456789abcdef")


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _dest_error(field: str, message: str, *, phase: str = "storage.destination") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.DESTINATION,
            phase=phase,
            field=field,
            impact="Destination conflict, permission failure, or atomic publish error.",
            message=message,
        )
    )


def _read_error(field: str, message: str, *, reason: str, phase: str = "storage.read") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.READ,
            phase=phase,
            field=field,
            impact="Required source path is missing or unreadable.",
            message=message,
            related_ids={"reason": reason},
        )
    )


def _integrity_error(field: str, message: str, *, phase: str = "storage.integrity") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.INTEGRITY,
            phase=phase,
            field=field,
            impact="Stored manifest, artifact, or snapshot failed integrity verification.",
            message=message,
        )
    )


def _contract_error(field: str, message: str, *, phase: str = "storage.contract") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONTRACT,
            phase=phase,
            field=field,
            impact="Operation conflicts with job state or contract.",
            message=message,
        )
    )


def _execution_error(field: str, message: str, *, phase: str = "storage.serialize") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.EXECUTION,
            phase=phase,
            field=field,
            impact="Record contains non-finite or unpersistable numerical values.",
            message=message,
        )
    )


def _is_valid_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def load_verified_problem_blobs(
    parent_run_dir: Path,
    file_hashes: Mapping[str, str],
    *,
    required_relpaths: Sequence[str] = (),
    phase: str = "storage.resume",
) -> dict[str, bytes]:
    """Strictly read-only load & SHA-256 verify parent problem blobs for lossless resume.

    Returns ``{sha256_hex: raw_bytes}`` suitable for passing directly as ``input_blobs`` to
    ``execute_resume``. Verifies canonical path format, containment inside ``parent_run_dir``,
    presence of all ``required_relpaths`` in ``file_hashes``, and exact byte-level SHA-256 match
    against both filename and ``file_hashes``.
    """
    parent_resolved = Path(parent_run_dir).resolve()
    if not isinstance(file_hashes, Mapping):
        raise _integrity_error(
            "snapshot.file_hashes",
            "Missing file_hashes mapping for problem blob verification.",
            phase=phase,
        )
    prefix = f"{PROBLEM_BLOB_DIR_RELPATH}/"
    blob_rels: set[str] = set()
    for rel in file_hashes:
        if isinstance(rel, str) and (rel == PROBLEM_BLOB_DIR_RELPATH or rel.startswith(prefix)):
            parse_problem_blob_relpath(rel, field=rel, phase=phase)
            blob_rels.add(rel)
    for req in required_relpaths:
        if not isinstance(req, str) or not req:
            raise _integrity_error(
                "problem_blob",
                "Required problem blob relpath must be a non-empty string.",
                phase=phase,
            )
        parse_problem_blob_relpath(req, field=req, phase=phase)
        if req not in file_hashes:
            raise _integrity_error(
                req,
                "Required problem blob is missing from snapshot file_hashes.",
                phase=phase,
            )
        blob_rels.add(req)

    out: dict[str, bytes] = {}
    for rel in sorted(blob_rels):
        fname_sha = parse_problem_blob_relpath(rel, field=rel, phase=phase)
        recorded_sha = file_hashes.get(rel)
        if not isinstance(recorded_sha, str) or recorded_sha != fname_sha:
            raise _integrity_error(
                rel,
                "Problem blob recorded SHA-256 disagrees with canonical blob filename digest.",
                phase=phase,
            )
        src = (parent_resolved / rel).resolve()
        if not src.is_relative_to(parent_resolved):
            raise _integrity_error(rel, "Problem blob path escapes parent job directory.", phase=phase)
        if not src.is_file():
            raise _integrity_error(rel, f"Referenced problem blob is missing: {src.name}.", phase=phase)
        try:
            raw = src.read_bytes()
        except OSError as exc:
            raise _integrity_error(
                rel,
                f"Cannot read parent problem blob {src.name} ({type(exc).__name__}).",
                phase=phase,
            ) from exc
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != fname_sha:
            raise _integrity_error(
                rel,
                f"Parent problem blob SHA-256 mismatch for {src.name}: got {actual_sha[:12]}, expected {fname_sha[:12]}.",
                phase=phase,
            )
        out[fname_sha] = raw
    return out


# ---------------------------------------------------------------------------
# Recursive JSON thawing (handles nested MappingProxyType / tuple safely)
# ---------------------------------------------------------------------------

def _thaw_json_value(
    value: Any,
    *,
    field: str = "payload",
    phase: str = "storage.serialize",
) -> Any:
    """Recursively convert frozen mappings/tuples/enums into plain finite JSON structures."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _execution_error(field, f"Non-finite floating-point value in {field}.", phase=phase)
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in sorted(value.items(), key=lambda kv: (str(kv[0]), type(kv[0]).__name__)):
            if not isinstance(k, str):
                raise _contract_error(
                    field,
                    f"Mapping keys for JSON record {field} must be str, got {type(k).__name__}.",
                    phase=phase,
                )
            out[k] = _thaw_json_value(v, field=f"{field}.{k}", phase=phase)
        return out
    if isinstance(value, (list, tuple)):
        return [_thaw_json_value(v, field=f"{field}[{i}]", phase=phase) for i, v in enumerate(value)]
    raise _contract_error(
        field,
        f"Unsupported non-JSON value type {type(value).__name__} in {field}.",
        phase=phase,
    )


# ---------------------------------------------------------------------------
# Low-level atomic file I/O & SHA-256 helpers (pure stdlib)
# ---------------------------------------------------------------------------

def sha256_file(path: Path, *, field: str = "artifact", phase: str = "storage.integrity") -> str:
    try:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except FileNotFoundError as exc:
        raise _integrity_error(field, f"Referenced file is missing: {path.name}.", phase=phase) from exc
    except OSError as exc:
        raise _integrity_error(
            field,
            f"Cannot hash referenced file {path.name} ({type(exc).__name__}).",
            phase=phase,
        ) from exc


def _fsync_dir(dir_path: Path) -> None:
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        # Some filesystems do not support fsync on directories; file fsync already succeeded.
        pass


def atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    tmp_dir: Path | None = None,
    field: str = "destination",
    allow_overwrite: bool = True,
    on_replaced: Callable[[str], None] | None = None,
) -> str:
    """Write ``data`` atomically via write -> fsync -> os.replace/os.link -> dir fsync. Returns SHA-256.

    When ``allow_overwrite=False``, uses POSIX atomic ``os.link`` + ``unlink`` so existing immutable
    records are never overwritten (raises ``ErrorCode.INTEGRITY`` if target already exists).
    When ``on_replaced`` is supplied, it is invoked immediately after ``os.replace``/``os.link``
    commits on disk (before ``_fsync_dir``).
    """
    parent = target.parent
    staging_dir = tmp_dir if tmp_dir is not None else parent
    tmp_path = staging_dir / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    digest = hashlib.sha256(data).hexdigest()
    committed_to_target = False
    try:
        staging_dir.mkdir(parents=True, exist_ok=True)
        parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise
        if allow_overwrite:
            os.replace(str(tmp_path), str(target))
            committed_to_target = True
        else:
            try:
                os.link(str(tmp_path), str(target))
                committed_to_target = True
            except FileExistsError as exc:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
                raise _integrity_error(
                    field,
                    f"Refusing to overwrite immutable record {target.name}.",
                    phase="storage.publish",
                ) from exc
            finally:
                if committed_to_target:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink()
        if on_replaced is not None:
            on_replaced(digest)
        _fsync_dir(parent)
    except HallucinationLabError:
        raise
    except OSError as exc:
        if not committed_to_target:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise _dest_error(field, f"Atomic write failed for {target.name} ({type(exc).__name__}).") from exc
    return digest


def atomic_write_json(
    target: Path,
    payload: Any,
    *,
    tmp_dir: Path | None = None,
    field: str = "destination",
    allow_overwrite: bool = True,
    on_replaced: Callable[[str], None] | None = None,
) -> str:
    """Serialize canonical JSON (``allow_nan=False``) and write atomically. Returns file SHA-256."""
    thawed = _thaw_json_value(payload, field=field, phase="storage.serialize")
    try:
        encoded = (
            json.dumps(thawed, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise _execution_error(
            field,
            f"Failed to serialize JSON for {target.name} ({type(exc).__name__}).",
            phase="storage.serialize",
        ) from exc
    return atomic_write_bytes(
        target,
        encoded,
        tmp_dir=tmp_dir,
        field=field,
        allow_overwrite=allow_overwrite,
        on_replaced=on_replaced,
    )


def read_json_strict(
    path: Path,
    *,
    field: str,
    missing_code: ErrorCode = ErrorCode.INTEGRITY,
    phase: str = "storage.read",
) -> tuple[Any, str]:
    """Read and parse strict UTF-8 JSON file, returning ``(data, file_sha256)``."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        if missing_code == ErrorCode.READ:
            raise _read_error(field, f"Missing file for {field}.", reason="missing", phase=phase) from exc
        raise _integrity_error(field, f"Missing stored record {path.name}.", phase=phase) from exc
    except PermissionError as exc:
        raise _read_error(field, f"Permission denied reading {field}.", reason="permission", phase=phase) from exc
    except OSError as exc:
        if missing_code == ErrorCode.READ:
            raise _read_error(
                field,
                f"Cannot read {field} ({type(exc).__name__}).",
                reason="io_error",
                phase=phase,
            ) from exc
        raise _integrity_error(
            field,
            f"Cannot read stored record {path.name} ({type(exc).__name__}).",
            phase=phase,
        ) from exc

    file_sha = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise _integrity_error(
            field,
            f"Corrupt UTF-8 JSON in {path.name} ({type(exc).__name__}).",
            phase=phase,
        ) from exc
    data = loads_json_strict(
        text,
        field=field,
        phase=phase,
        error_code=ErrorCode.INTEGRITY,
    )
    return data, file_sha


# ---------------------------------------------------------------------------
# Lazy-NumPy .npz tensor archive helpers (allow_pickle=False, zero eager NumPy)
# ---------------------------------------------------------------------------

def _encode_npz_key(key: str, *, is_bfloat16: bool) -> str:
    prefix = _NPZ_BF16_PREFIX if is_bfloat16 else _NPZ_KEY_PREFIX
    return prefix + key.encode("utf-8").hex()


def _decode_npz_key(raw_key: str) -> tuple[str, bool] | None:
    if raw_key.startswith(_NPZ_BF16_PREFIX):
        hex_part = raw_key[len(_NPZ_BF16_PREFIX):]
        is_bf16 = True
    elif raw_key.startswith(_NPZ_KEY_PREFIX):
        hex_part = raw_key[len(_NPZ_KEY_PREFIX):]
        is_bf16 = False
    else:
        return None
    try:
        return bytes.fromhex(hex_part).decode("utf-8"), is_bf16
    except ValueError:
        return None


def _u16_bfloat16_all_finite(u16_arr: Any) -> bool:
    """IEEE-754 bfloat16 finiteness check on raw uint16 bits (Inf/NaN iff exponent == 0xFF)."""
    import numpy as np  # noqa: PLC0415

    return bool(np.all((u16_arr & np.uint16(0x7F80)) != np.uint16(0x7F80)))


def _restore_bfloat16_from_u16(u16_arr: Any, *, field: str, phase: str) -> Any:
    """Verify IEEE-754 bfloat16 finiteness and restore ``ml_dtypes.bfloat16`` without importing JAX."""
    import numpy as np  # noqa: PLC0415

    if str(u16_arr.dtype) != "uint16":
        raise _integrity_error(
            field,
            f"Expected uint16 storage for bfloat16 array {field}, got {str(u16_arr.dtype)!r}.",
            phase=phase,
        )
    if not _u16_bfloat16_all_finite(u16_arr):
        raise _integrity_error(field, f"Non-finite bfloat16 values detected in {field}.", phase=phase)
    try:
        import ml_dtypes  # noqa: PLC0415
    except ImportError as exc:
        raise _integrity_error(
            field,
            "Cannot restore bfloat16 dtype because ml_dtypes is unavailable.",
            phase=phase,
        ) from exc
    u16_copy = np.array(u16_arr, dtype=np.uint16, copy=True)
    if u16_copy.ndim > 0:
        u16_copy = np.ascontiguousarray(u16_copy)
    bf_arr = u16_copy.view(ml_dtypes.bfloat16)
    bf_arr.setflags(write=False)
    return bf_arr


def _prepare_arrays_for_npz(
    arrays: Mapping[str, Any],
    *,
    field: str = "artifact",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str]:
    """Validate arrays, preserve exact 0-D shapes & bfloat16 bits, and compute content digest.

    Returns ``(encoded_npz_dict, user_meta_dict, content_digest)`` without touching disk.
    """
    import numpy as np  # noqa: PLC0415

    meta: dict[str, dict[str, Any]] = {}
    encoded_dict: dict[str, np.ndarray] = {}
    digest_items: list[dict[str, Any]] = []

    for key in sorted(arrays.keys(), key=lambda k: (str(k), type(k).__name__)):
        if not isinstance(key, str):
            raise _contract_error(
                field,
                f"Array mapping keys must be str, got {type(key).__name__}.",
                phase="storage.npz",
            )
        val = arrays[key]
        orig_dtype_name = str(getattr(val, "dtype", ""))

        if orig_dtype_name == "bfloat16":
            np_bf = np.asarray(val)
            if np_bf.ndim > 0:
                np_bf = np.ascontiguousarray(np_bf)
            if str(np_bf.dtype) == "bfloat16":
                raw_u16 = np_bf.view(np.uint16)
            else:
                # Fallback if array exposes .view(np.uint16) directly
                raw_u16 = np.asarray(val.view(np.uint16), dtype=np.uint16)
                if raw_u16.ndim > 0:
                    raw_u16 = np.ascontiguousarray(raw_u16)
            if not _u16_bfloat16_all_finite(raw_u16):
                raise _execution_error(
                    f"{field}.{key}",
                    f"Array '{key}' contains non-finite bfloat16 values (NaN or Inf).",
                    phase="storage.npz",
                )
            enc_key = _encode_npz_key(key, is_bfloat16=True)
            encoded_dict[enc_key] = raw_u16
            shape_list = [int(x) for x in raw_u16.shape]
            meta[key] = {
                "shape": shape_list,
                "dtype": "bfloat16",
                "stored_dtype": "uint16",
            }
            bytes_sha = hashlib.sha256(raw_u16.tobytes(order="C")).hexdigest()
            digest_items.append({
                "key": key,
                "shape": shape_list,
                "dtype": "bfloat16",
                "stored_dtype": "uint16",
                "bytes_sha256": bytes_sha,
            })
        else:
            arr = np.asarray(val)
            if arr.ndim > 0:
                arr = np.ascontiguousarray(arr)
            dname = str(arr.dtype)
            if dname not in _ALLOWED_NUMPY_DTYPE_NAMES:
                raise _contract_error(
                    f"{field}.{key}",
                    f"Unsupported array dtype '{dname}' for '{key}'.",
                    phase="storage.npz",
                )
            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                raise _execution_error(
                    f"{field}.{key}",
                    f"Array '{key}' contains NaN or Inf.",
                    phase="storage.npz",
                )
            enc_key = _encode_npz_key(key, is_bfloat16=False)
            encoded_dict[enc_key] = arr
            shape_list = [int(x) for x in arr.shape]
            meta[key] = {
                "shape": shape_list,
                "dtype": dname,
                "stored_dtype": dname,
            }
            bytes_sha = hashlib.sha256(arr.tobytes(order="C")).hexdigest()
            digest_items.append({
                "key": key,
                "shape": shape_list,
                "dtype": dname,
                "stored_dtype": dname,
                "bytes_sha256": bytes_sha,
            })

    content_digest = sha256_canonical_json(digest_items)
    return encoded_dict, meta, content_digest


def save_arrays_npz_atomic(
    target: Path,
    arrays: Mapping[str, Any],
    *,
    tmp_dir: Path | None = None,
    field: str = "artifact",
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Save numeric arrays to ``.npz`` atomically using lazy NumPy (zero pickle).

    - Preserves exact 0-D scalar ``shape=()`` (never promotes to ``(1,)``).
    - Validates finiteness for all floating dtypes including ``bfloat16`` (raw IEEE-754
      ``uint16`` exponent check) and stores ``bfloat16`` with explicit metadata so
      ``load_arrays_npz_strict`` restores ``bfloat16`` dtype without importing JAX.
    - Uses bijective internal key encoding so any legal user key (including ``'file'``)
      never conflicts with ``numpy.savez(file, **kwds)``.
    """
    import io  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    encoded_dict, meta, _ = _prepare_arrays_for_npz(arrays, field=field)
    buf = io.BytesIO()
    np.savez(buf, **encoded_dict)
    file_sha = atomic_write_bytes(target, buf.getvalue(), tmp_dir=tmp_dir, field=field)
    return file_sha, meta


def load_arrays_npz_strict(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_meta: Mapping[str, Mapping[str, Any]] | None = None,
    field: str = "artifact",
    phase: str = "storage.integrity",
) -> dict[str, Any]:
    """Load numeric arrays from ``.npz`` with ``allow_pickle=False`` and strict SHA/dtype/finiteness checks."""
    import numpy as np  # noqa: PLC0415

    actual_sha = sha256_file(path, field=field, phase=phase)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise _integrity_error(
            field,
            f"SHA-256 mismatch for {path.name}: got {actual_sha[:12]}, expected {expected_sha256[:12]}.",
            phase=phase,
        )

    loaded: dict[str, Any] = {}
    encoded_bf16_keys: set[str] = set()
    try:
        with np.load(str(path), allow_pickle=False) as archive:
            raw_keys = sorted(archive.files)
            has_encoded = any(
                k.startswith(_NPZ_KEY_PREFIX) or k.startswith(_NPZ_BF16_PREFIX) for k in raw_keys
            )
            all_encoded = all(
                k.startswith(_NPZ_KEY_PREFIX) or k.startswith(_NPZ_BF16_PREFIX) for k in raw_keys
            )
            if has_encoded and not all_encoded:
                raise _integrity_error(
                    field,
                    f"Archive {path.name} mixes encoded and unencoded array keys.",
                    phase=phase,
                )

            for raw_k in raw_keys:
                if all_encoded and raw_keys:
                    decoded = _decode_npz_key(raw_k)
                    if decoded is None:
                        raise _integrity_error(
                            field,
                            f"Archive {path.name} contains malformed encoded array key.",
                            phase=phase,
                        )
                    user_k, is_bf16 = decoded
                    if user_k in loaded:
                        raise _integrity_error(
                            field,
                            f"Archive {path.name} contains duplicate decoded array key '{user_k}'.",
                            phase=phase,
                        )
                    if is_bf16:
                        encoded_bf16_keys.add(user_k)
                else:
                    user_k = raw_k
                    is_bf16 = False

                arr = np.array(archive[raw_k], copy=True)
                dname = str(arr.dtype)
                if dname not in _ALLOWED_NUMPY_DTYPE_NAMES:
                    raise _integrity_error(
                        field,
                        f"Disallowed array dtype '{dname}' in {path.name}['{user_k}'].",
                        phase=phase,
                    )
                if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                    raise _integrity_error(
                        field,
                        f"Non-finite values in {path.name}['{user_k}'].",
                        phase=phase,
                    )
                if is_bf16:
                    arr = _restore_bfloat16_from_u16(arr, field=f"{field}.{user_k}", phase=phase)
                else:
                    arr.setflags(write=False)
                loaded[user_k] = arr
    except HallucinationLabError:
        raise
    except Exception as exc:
        raise _integrity_error(
            field,
            f"Failed to load pickle-free numeric archive {path.name} ({type(exc).__name__}).",
            phase=phase,
        ) from exc

    if expected_meta is not None:
        if set(loaded.keys()) != set(expected_meta.keys()):
            raise _integrity_error(
                field,
                f"Archive keys {sorted(loaded.keys())} != expected {sorted(expected_meta.keys())}.",
                phase=phase,
            )
        for k, em in sorted(expected_meta.items()):
            arr = loaded[k]
            if list(arr.shape) != list(em["shape"]):
                raise _integrity_error(
                    f"{field}.{k}",
                    f"Array shape {list(arr.shape)} != expected {list(em['shape'])}.",
                    phase=phase,
                )
            expected_logical = str(em["dtype"])
            expected_stored = str(em.get("stored_dtype", expected_logical))
            if expected_logical == "bfloat16":
                if expected_stored != "uint16":
                    raise _integrity_error(
                        f"{field}.{k}",
                        f"Invalid bfloat16 metadata stored_dtype '{expected_stored}'.",
                        phase=phase,
                    )
                if k in encoded_bf16_keys:
                    # Already checked finiteness and restored to ml_dtypes.bfloat16
                    if str(arr.dtype) != "bfloat16":
                        raise _integrity_error(
                            f"{field}.{k}",
                            f"Failed to restore bfloat16 dtype for '{k}'.",
                            phase=phase,
                        )
                else:
                    # Unencoded archive (e.g. raw uint16 + expected_meta declaring bfloat16)
                    if str(arr.dtype) != "uint16":
                        raise _integrity_error(
                            f"{field}.{k}",
                            f"Array stored dtype '{str(arr.dtype)}' != expected 'uint16' for bfloat16.",
                            phase=phase,
                        )
                    loaded[k] = _restore_bfloat16_from_u16(arr, field=f"{field}.{k}", phase=phase)
            else:
                if k in encoded_bf16_keys:
                    raise _integrity_error(
                        f"{field}.{k}",
                        f"Archive stores '{k}' as bfloat16, conflicting with expected dtype '{expected_logical}'.",
                        phase=phase,
                    )
                if str(arr.dtype) != expected_stored or str(arr.dtype) != expected_logical:
                    raise _integrity_error(
                        f"{field}.{k}",
                        f"Array dtype '{str(arr.dtype)}' != expected '{expected_logical}'.",
                        phase=phase,
                    )
    return loaded


# ---------------------------------------------------------------------------
# Reversible custom OptimizerState host tree codec (zero pickle)
# ---------------------------------------------------------------------------

def _is_array_like_leaf(val: Any) -> bool:
    """Detect numeric array or NumPy scalar leaves (excluding Python primitives and types)."""
    if isinstance(val, (type, bool, int, float, str, bytes, bytearray)):
        return False
    return hasattr(val, "dtype") and hasattr(val, "shape")


def _encode_optimizer_state_host(
    host_state: Mapping[str, Any],
    *,
    field: str = "optimizer_state",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split arbitrary custom optimizer host state into canonical JSON + extracted numeric arrays.

    Supports arbitrary nested mappings (including MappingProxyType), lists, tuples, finite JSON
    primitives, and valid numeric arrays (including 0-D ``shape=()`` and ``bfloat16``).
    Escapes user dicts containing ``__hl_opt_leaf__`` so round-trip is strictly bijective.
    """
    if not isinstance(host_state, Mapping):
        raise _contract_error(
            field,
            f"{field} must be a mapping, got {type(host_state).__name__}.",
            phase="storage.snapshot",
        )
    extracted_arrays: dict[str, Any] = {}

    def _walk(val: Any, path: str) -> Any:
        if val is None or isinstance(val, (bool, int, str)):
            return val
        if isinstance(val, float):
            if not math.isfinite(val):
                raise _execution_error(path, f"Non-finite float in {path}.", phase="storage.snapshot")
            return val
        if isinstance(val, Enum):
            return val.value
        if _is_array_like_leaf(val):
            arr_key = f"arr_{len(extracted_arrays):06d}"
            # Validate via shared array helper conventions (shape/dtype/finiteness checked by save_arrays_npz_atomic)
            orig_dtype = str(getattr(val, "dtype", ""))
            if orig_dtype != "bfloat16" and orig_dtype not in _ALLOWED_NUMPY_DTYPE_NAMES:
                raise _contract_error(
                    path,
                    f"Unsupported optimizer state array dtype '{orig_dtype}' at {path}.",
                    phase="storage.snapshot",
                )
            extracted_arrays[arr_key] = val
            return {
                _OPT_LEAF_TAG: "ndarray",
                "array_key": arr_key,
                "shape": [int(x) for x in getattr(val, "shape")],
                "dtype": orig_dtype,
            }
        if isinstance(val, Mapping):
            entries: dict[str, Any] = {}
            for k, v in sorted(val.items(), key=lambda kv: (str(kv[0]), type(kv[0]).__name__)):
                if not isinstance(k, str):
                    raise _contract_error(
                        path,
                        f"Optimizer state mapping keys must be str, got {type(k).__name__}.",
                        phase="storage.snapshot",
                    )
                entries[k] = _walk(v, f"{path}.{k}")
            if _OPT_LEAF_TAG in entries:
                return {_OPT_LEAF_TAG: "escaped_mapping", "entries": entries}
            return entries
        if isinstance(val, tuple):
            return {
                _OPT_LEAF_TAG: "tuple",
                "items": [_walk(v, f"{path}[{i}]") for i, v in enumerate(val)],
            }
        if isinstance(val, list):
            return [_walk(v, f"{path}[{i}]") for i, v in enumerate(val)]
        raise _contract_error(
            path,
            f"Unsupported leaf type {type(val).__name__} in custom optimizer state at {path}.",
            phase="storage.snapshot",
        )

    encoded_root = _walk(host_state, field)
    assert isinstance(encoded_root, dict)
    return encoded_root, extracted_arrays


def _decode_optimizer_state_host(
    encoded_doc: Any,
    arrays: Mapping[str, Any],
    *,
    field: str = "optimizer_state",
    phase: str = "storage.resume",
) -> dict[str, Any]:
    """Reversibly decode ``optimizer_state.json`` + optional ``optimizer_state_arrays.npz``."""
    if not isinstance(encoded_doc, Mapping):
        raise _integrity_error(field, "optimizer_state.json root must be a JSON object.", phase=phase)
    used_array_keys: set[str] = set()

    def _walk(val: Any, path: str) -> Any:
        if val is None or isinstance(val, (bool, int, float, str)):
            return val
        if isinstance(val, list):
            return [_walk(v, f"{path}[{i}]") for i, v in enumerate(val)]
        if isinstance(val, Mapping):
            if _OPT_LEAF_TAG in val:
                tag = val.get(_OPT_LEAF_TAG)
                if tag == "ndarray":
                    arr_key = val.get("array_key")
                    if not isinstance(arr_key, str) or arr_key not in arrays:
                        raise _integrity_error(
                            path,
                            f"Optimizer state references missing array key at {path}.",
                            phase=phase,
                        )
                    arr = arrays[arr_key]
                    exp_shape = val.get("shape")
                    exp_dtype = val.get("dtype")
                    if not isinstance(exp_shape, list) or list(arr.shape) != exp_shape:
                        raise _integrity_error(
                            path,
                            f"Optimizer state array shape mismatch at {path}.",
                            phase=phase,
                        )
                    if str(arr.dtype) != str(exp_dtype):
                        raise _integrity_error(
                            path,
                            f"Optimizer state array dtype mismatch at {path}.",
                            phase=phase,
                        )
                    used_array_keys.add(arr_key)
                    return arr
                if tag == "escaped_mapping":
                    inner = val.get("entries")
                    if not isinstance(inner, Mapping):
                        raise _integrity_error(path, f"Malformed escaped optimizer mapping at {path}.", phase=phase)
                    return {str(k): _walk(v, f"{path}.{k}") for k, v in inner.items()}
                if tag == "tuple":
                    items = val.get("items")
                    if not isinstance(items, list):
                        raise _integrity_error(path, f"Malformed encoded optimizer tuple at {path}.", phase=phase)
                    return tuple(_walk(v, f"{path}[{i}]") for i, v in enumerate(items))
                raise _integrity_error(path, f"Unknown optimizer state leaf tag at {path}.", phase=phase)
            return {str(k): _walk(v, f"{path}.{k}") for k, v in val.items()}
        raise _integrity_error(path, f"Unexpected value type in optimizer_state.json at {path}.", phase=phase)

    decoded = _walk(encoded_doc, field)
    if not isinstance(decoded, dict):
        raise _integrity_error(field, "Decoded optimizer_state_host must be a mapping.", phase=phase)
    if used_array_keys != set(arrays.keys()):
        raise _integrity_error(
            field,
            "optimizer_state_arrays.npz contains unreferenced or mismatched array entries.",
            phase=phase,
        )
    return decoded


# ---------------------------------------------------------------------------
# Reversible schedule_extra_arrays codec (single arrays & per-VarId mappings, zero pickle)
# ---------------------------------------------------------------------------

def encode_schedule_extra_arrays(
    schedule_extra_arrays: Mapping[str, Any],
    *,
    field: str = "schedule_extra_arrays",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Encode ``schedule_extra_arrays`` into ``(layout_doc, flat_arrays)`` without pickle.

    Explicitly distinguishes single-array entries (``kind='array'``, e.g. global ``aa_bias`` of
    shape ``(20,)``) from per-variable mappings (``kind='mapping'``, e.g. per-var ``aa_bias`` or
    ``allowed_aa_mask`` ``Mapping[VarId, Array]``). Uses opaque internal NPZ keys
    (``sched_000000``, ...) so ANY legal ``VarId`` string (including ``'file'``, ``'kind'``,
    ``'entries'``, ``'__hlk_...'``, slashes, dots, Unicode) round-trips losslessly.
    Preserves exact array dtypes (``float32``, ``float64``, ``bfloat16``, ``bool``, ints) and
    shapes (including 0-D ``shape=()``).
    """
    if not isinstance(schedule_extra_arrays, Mapping):
        raise _contract_error(
            field,
            f"{field} must be a mapping, got {type(schedule_extra_arrays).__name__}.",
            phase="storage.snapshot",
        )
    flat_arrays: dict[str, Any] = {}

    def _walk(val: Any, path: str) -> dict[str, Any]:
        if _is_array_like_leaf(val):
            orig_dtype = str(getattr(val, "dtype", ""))
            if orig_dtype != "bfloat16" and orig_dtype not in _ALLOWED_NUMPY_DTYPE_NAMES:
                raise _contract_error(
                    path,
                    f"Unsupported schedule array dtype '{orig_dtype}' at {path}.",
                    phase="storage.snapshot",
                )
            arr_key = f"sched_{len(flat_arrays):06d}"
            flat_arrays[arr_key] = val
            return {
                "kind": "array",
                "array_key": arr_key,
                "shape": [int(x) for x in getattr(val, "shape")],
                "dtype": orig_dtype,
                "stored_dtype": "uint16" if orig_dtype == "bfloat16" else orig_dtype,
            }
        if isinstance(val, Mapping):
            entries: dict[str, Any] = {}
            for k, v in sorted(val.items(), key=lambda kv: (str(kv[0]), type(kv[0]).__name__)):
                if not isinstance(k, str):
                    raise _contract_error(
                        path,
                        f"Schedule array mapping keys must be str, got {type(k).__name__}.",
                        phase="storage.snapshot",
                    )
                entries[k] = _walk(v, f"{path}.{k}")
            return {
                "kind": "mapping",
                "entries": entries,
            }
        raise _contract_error(
            path,
            f"Schedule extra value at {path} must be an ArrayLike or Mapping of arrays, got {type(val).__name__}.",
            phase="storage.snapshot",
        )

    layout_doc: dict[str, Any] = {}
    for top_k, top_v in sorted(
        schedule_extra_arrays.items(),
        key=lambda kv: (str(kv[0]), type(kv[0]).__name__),
    ):
        if not isinstance(top_k, str):
            raise _contract_error(
                field,
                f"Schedule extra top-level keys must be str, got {type(top_k).__name__}.",
                phase="storage.snapshot",
            )
        layout_doc[top_k] = _walk(top_v, f"{field}.{top_k}")
    return layout_doc, flat_arrays


def decode_schedule_extra_arrays(
    layout_doc: Mapping[str, Any],
    flat_arrays: Mapping[str, Any],
    *,
    field: str = "schedule_extra_arrays",
    phase: str = "storage.resume",
) -> Mapping[str, Any]:
    """Strictly decode ``(layout_doc, flat_arrays)`` into immutable ``MappingProxyType``."""
    if not isinstance(layout_doc, Mapping):
        raise _integrity_error(field, "schedule_arrays_layout must be a JSON object.", phase=phase)
    used_keys: set[str] = set()

    def _walk(node: Any, path: str) -> Any:
        if not isinstance(node, Mapping):
            raise _integrity_error(path, f"Malformed schedule array layout node at {path}.", phase=phase)
        kind = node.get("kind")
        if kind == "array":
            arr_key = node.get("array_key")
            if not isinstance(arr_key, str) or arr_key not in flat_arrays:
                raise _integrity_error(
                    path,
                    f"Schedule array layout references missing array key at {path}.",
                    phase=phase,
                )
            if arr_key in used_keys:
                raise _integrity_error(
                    path,
                    f"Schedule array layout references duplicate array key '{arr_key}' at {path}.",
                    phase=phase,
                )
            arr = flat_arrays[arr_key]
            exp_shape = node.get("shape")
            exp_dtype = node.get("dtype")
            if not isinstance(exp_shape, list) or list(arr.shape) != exp_shape:
                raise _integrity_error(
                    path,
                    f"Schedule array shape mismatch at {path}.",
                    phase=phase,
                )
            if not isinstance(exp_dtype, str) or str(arr.dtype) != exp_dtype:
                raise _integrity_error(
                    path,
                    f"Schedule array dtype mismatch at {path}.",
                    phase=phase,
                )
            used_keys.add(arr_key)
            return arr
        if kind == "mapping":
            entries = node.get("entries")
            if not isinstance(entries, Mapping):
                raise _integrity_error(path, f"Malformed schedule mapping entries at {path}.", phase=phase)
            out_map: dict[str, Any] = {}
            for k, v in sorted(entries.items(), key=lambda kv: str(kv[0])):
                if not isinstance(k, str):
                    raise _integrity_error(path, f"Schedule mapping key must be str at {path}.", phase=phase)
                out_map[k] = _walk(v, f"{path}.{k}")
            return MappingProxyType(out_map)
        raise _integrity_error(path, f"Unknown schedule array layout kind at {path}.", phase=phase)

    decoded: dict[str, Any] = {}
    for top_k, top_node in sorted(layout_doc.items(), key=lambda kv: str(kv[0])):
        if not isinstance(top_k, str):
            raise _integrity_error(field, "Schedule layout top-level keys must be str.", phase=phase)
        decoded[top_k] = _walk(top_node, f"{field}.{top_k}")

    if used_keys != set(flat_arrays.keys()):
        raise _integrity_error(
            field,
            "schedule_arrays.npz contains unreferenced or mismatched array entries.",
            phase=phase,
        )
    return MappingProxyType(decoded)


# ---------------------------------------------------------------------------
# Serialization of core M1/M3 records to/from canonical JSON dicts
# ---------------------------------------------------------------------------

def candidate_to_dict(candidate: DiscreteCandidate) -> dict[str, Any]:
    candidate.verify_digest()
    return {
        "version": candidate.version,
        "var_seqs": {str(k): str(v) for k, v in sorted(candidate.var_seqs.items())},
        "state_chain_seqs": {
            str(s): {str(c): str(seq) for c, seq in sorted(chains.items())}
            for s, chains in sorted(candidate.state_chain_seqs.items())
        },
        "ligand_digests": {
            str(s): {str(c): str(d) for c, d in sorted(digs.items())}
            for s, digs in sorted(candidate.ligand_digests.items())
        },
        "alphabet_digest": candidate.alphabet_digest,
        "seq_digest": candidate.seq_digest,
    }


def candidate_from_dict(data: Mapping[str, Any], *, field: str = "candidate") -> DiscreteCandidate:
    validated = validate_candidate_input_contract(
        data,
        field_prefix=field,
        phase_version="storage.integrity",
        phase_schema="storage.integrity",
        error_code=ErrorCode.INTEGRITY,
        require_version_key=True,
        require_full_record=True,
    )
    if validated is None or validated.form != "full_mapping":
        raise _integrity_error(field, "Invalid or incomplete DiscreteCandidate record.")
    try:
        cand = DiscreteCandidate(
            version=validated.version,
            var_seqs=validated.var_seqs,
            state_chain_seqs=validated.state_chain_seqs or {},
            ligand_digests=validated.ligand_digests or {},
            alphabet_digest=validated.alphabet_digest or "",
            seq_digest=validated.seq_digest or "",
        )
        cand.verify_digest()
        return cand
    except Exception as exc:
        raise _integrity_error(field, f"Invalid or tampered DiscreteCandidate ({type(exc).__name__}).") from exc


def hard_decision_to_dict(hd: HardDecision) -> dict[str, Any]:
    hd.verify_digest()
    return {
        "version": hd.version,
        "step_index": hd.step_index,
        "var_hard_aa_ids": {str(k): list(v) for k, v in sorted(hd.var_hard_aa_ids.items())},
        "discrete_candidate": candidate_to_dict(hd.discrete_candidate),
        "projection_mode": hd.projection_mode,
        "schedule_digest": hd.schedule_digest,
        "rng_key_digest": hd.rng_key_digest,
        "decision_digest": hd.decision_digest,
    }


def hard_decision_from_dict(data: Mapping[str, Any], *, field: str = "hard_decision") -> HardDecision:
    return reconstruct_hard_decision_strict(data, field=field, phase="storage.integrity")


def eval_protocol_to_dict(proto: EvalProtocol) -> dict[str, Any]:
    proto.verify_digest()
    p = proto.precision_policy
    p.verify_digest()
    return {
        "version": proto.version,
        "atomic_feature_mode": proto.atomic_feature_mode,
        "recycle_count": proto.recycle_count,
        "eval_rng_policy": proto.eval_rng_policy,
        "eval_direction": proto.eval_direction,
        "precision_policy": {
            "version": p.version,
            "param_dtype": p.param_dtype,
            "model_weights_storage_dtype": p.model_weights_storage_dtype,
            "model_compute_dtype": p.model_compute_dtype,
            "output_dtype": p.output_dtype,
            "loss_dtype": p.loss_dtype,
            "matmul_precision": p.matmul_precision,
            "flash_attention_implementation": p.flash_attention_implementation,
            "use_glu_kernel": p.use_glu_kernel,
            "index_dtype": p.index_dtype,
            "mask_dtype": p.mask_dtype,
            "policy_digest": p.policy_digest,
        },
        "loss_id": proto.loss_id,
        "loss_version": proto.loss_version,
        "loss_params": _thaw_json_value(proto.loss_params, field="eval_protocol.loss_params"),
        "comparability_scope": proto.comparability_scope,
        "eval_protocol_digest": proto.eval_protocol_digest,
    }


def eval_protocol_from_dict(data: Mapping[str, Any], *, field: str = "eval_protocol") -> EvalProtocol:
    return reconstruct_eval_protocol_strict(data, field=field, phase="storage.integrity")


def candidate_eval_to_dict(
    ev: CandidateEval,
    *,
    distogram_file_refs: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "version": ev.version,
        "commit_seq": ev.commit_seq,
        "source_step": ev.source_step,
        "candidate": candidate_to_dict(ev.candidate),
        "eval_score": float(ev.eval_score),
        "eval_terms": {str(k): float(v) for k, v in sorted(ev.eval_terms.items())},
        "eval_direction": ev.eval_direction,
        "eval_protocol_digest": ev.eval_protocol_digest,
        "topology_digests": {str(k): str(v) for k, v in sorted(ev.topology_digests.items())},
        "atom_map_digests": {str(k): str(v) for k, v in sorted(ev.atom_map_digests.items())},
        "identity_digests": {str(k): str(v) for k, v in sorted(ev.identity_digests.items())},
        "distogram_refs": (
            {
                str(s): _thaw_json_value(info, field=f"distogram_refs.{s}")
                for s, info in sorted(distogram_file_refs.items())
            }
            if distogram_file_refs is not None
            else {
                str(s): _thaw_json_value(info, field=f"distogram_refs.{s}")
                for s, info in sorted(ev.distogram_refs.items())
                if isinstance(info, Mapping)
            }
        ),
        "cache_hit": bool(ev.cache_hit),
    }


def candidate_eval_from_dict(data: Mapping[str, Any], *, field: str = "candidate_eval") -> CandidateEval:
    return reconstruct_candidate_eval_strict(data, field=field, phase="storage.integrity")


def result_to_dict(
    res: Result,
    *,
    distogram_file_refs: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "version": res.version,
        "result_id": res.result_id,
        "role": res.role,
        "commit_seq": res.commit_seq,
        "comparability_scope": res.comparability_scope,
        "available": res.available,
        "valid_scope": res.valid_scope,
        "candidate_eval": candidate_eval_to_dict(
            res.candidate_eval,
            distogram_file_refs=distogram_file_refs,
        ),
    }


def result_from_dict(data: Mapping[str, Any], *, field: str = "result") -> Result:
    return reconstruct_result_strict(data, field=field, phase="storage.integrity")


def control_request_from_dict(data: Mapping[str, Any], *, field: str = "control_request") -> ControlRequestRecord:
    if not isinstance(data, Mapping):
        raise _integrity_error(field, "ControlRequestRecord must be a JSON object.")
    ver = data.get("version", SCHEMA_VERSION)
    if isinstance(ver, (bool, Enum)) or not isinstance(ver, int) or ver != SCHEMA_VERSION:
        raise _integrity_error(f"{field}.version", f"Invalid ControlRequestRecord version ({ver!r}).")
    rid = data.get("request_id")
    if not isinstance(rid, str) or isinstance(rid, Enum) or not rid.strip():
        raise _integrity_error(f"{field}.request_id", "ControlRequestRecord request_id must be a non-empty string.")
    kind = data.get("kind")
    if not isinstance(kind, str) or isinstance(kind, Enum) or kind not in ("checkpoint", "stop"):
        raise _integrity_error(f"{field}.kind", "ControlRequestRecord has unsupported kind.")
    status_raw = data.get("status")
    if not isinstance(status_raw, str) or isinstance(status_raw, Enum):
        raise _integrity_error(f"{field}.status", "ControlRequestRecord status must be a string.")
    try:
        status_enum = RequestStatus(status_raw)
    except ValueError as exc:
        raise _integrity_error(f"{field}.status", "ControlRequestRecord has unsupported status.") from exc
    created_at = data.get("created_at_utc")
    updated_at = data.get("updated_at_utc")
    if (
        not isinstance(created_at, str)
        or isinstance(created_at, Enum)
        or not isinstance(updated_at, str)
        or isinstance(updated_at, Enum)
    ):
        raise _integrity_error(field, "ControlRequestRecord timestamps must be strings.")
    reason = data.get("reason")
    if reason is not None and (not isinstance(reason, str) or isinstance(reason, Enum)):
        raise _integrity_error(f"{field}.reason", "ControlRequestRecord reason must be a string or null.")
    snapshot_id = data.get("snapshot_id")
    if snapshot_id is not None and (not isinstance(snapshot_id, str) or isinstance(snapshot_id, Enum)):
        raise _integrity_error(f"{field}.snapshot_id", "ControlRequestRecord snapshot_id must be a string or null.")
    cseq = data.get("commit_seq")
    if cseq is not None and (isinstance(cseq, (bool, Enum)) or not isinstance(cseq, int) or cseq < 0):
        raise _integrity_error(f"{field}.commit_seq", "ControlRequestRecord commit_seq must be a non-negative integer or null.")
    try:
        return ControlRequestRecord(
            version=ver,
            request_id=rid,
            kind=kind,  # type: ignore[arg-type]
            status=status_enum,
            created_at_utc=created_at,
            updated_at_utc=updated_at,
            reason=reason,
            snapshot_id=snapshot_id,
            commit_seq=cseq,
        )
    except Exception as exc:
        raise _integrity_error(field, f"Invalid ControlRequestRecord ({type(exc).__name__}).") from exc


# ---------------------------------------------------------------------------
# Strict Control Request Document Validation
# ---------------------------------------------------------------------------

def _validate_control_request_entry(
    entry: Any,
    *,
    expected_run_id: str,
    field: str,
    phase: str,
    confirmed_snap_commit_seq: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise _integrity_error(field, f"{field} entry must be a JSON object.", phase=phase)
    rid = entry.get("request_id")
    if not isinstance(rid, str) or not rid.strip():
        raise _integrity_error(field, f"{field} entry missing valid request_id.", phase=phase)
    kind = entry.get("kind")
    if kind not in ("checkpoint", "stop"):
        raise _integrity_error(field, f"{field} entry has unsupported kind.", phase=phase)
    status_raw = entry.get("status")
    if not isinstance(status_raw, str) or isinstance(status_raw, Enum):
        raise _integrity_error(field, f"{field} entry has unsupported status.", phase=phase)
    try:
        RequestStatus(status_raw)
    except Exception as exc:
        raise _integrity_error(field, f"{field} entry has unsupported status.", phase=phase) from exc
    if "version" in entry:
        ver_e = entry["version"]
        if isinstance(ver_e, (bool, Enum)) or not isinstance(ver_e, int) or ver_e != SCHEMA_VERSION:
            raise _integrity_error(field, f"{field} entry has unsupported schema version.", phase=phase)
    if "manifest_revision" in entry and entry["manifest_revision"] is not None:
        mrev_e = entry["manifest_revision"]
        if isinstance(mrev_e, (bool, Enum)) or not isinstance(mrev_e, int) or mrev_e < 1:
            raise _integrity_error(field, f"{field} entry has invalid manifest_revision.", phase=phase)
    if "commit_seq" in entry and entry["commit_seq"] is not None:
        cseq_e = entry["commit_seq"]
        if isinstance(cseq_e, (bool, Enum)) or not isinstance(cseq_e, int) or cseq_e < 0:
            raise _integrity_error(field, f"{field} entry has invalid commit_seq.", phase=phase)
    if "run_id" in entry and entry["run_id"] is not None:
        if not isinstance(entry["run_id"], str) or isinstance(entry["run_id"], Enum) or entry["run_id"] != expected_run_id:
            raise _integrity_error(
                field,
                f"{field} entry run_id disagrees with job run_id.",
                phase=phase,
            )
    thawed = _thaw_json_value(entry, field=field, phase=phase)
    if confirmed_snap_commit_seq is not None:
        validate_done_checkpoint_snapshot_binding(
            thawed,
            confirmed_snap_commit_seq=confirmed_snap_commit_seq,
            field=field,
            phase=phase,
        )
    return thawed


def _read_control_requests_file_strict(
    req_path: Path,
    *,
    expected_run_id: str,
    field: str = "control/requests.json",
    phase: str = "storage.integrity",
) -> list[dict[str, Any]]:
    """Read and strictly validate ``control/requests.json`` against ``SCHEMA_VERSION`` and ``run_id``."""
    doc, _ = read_json_strict(req_path, field=field, phase=phase)
    if not isinstance(doc, Mapping):
        raise _integrity_error(field, "control/requests.json must be a JSON object.", phase=phase)
    ver = doc.get("version")
    if isinstance(ver, (bool, Enum)) or not isinstance(ver, int) or ver != SCHEMA_VERSION:
        raise _integrity_error(
            field,
            f"Unsupported control/requests.json version; expected {SCHEMA_VERSION}.",
            phase=phase,
        )
    doc_run_id = doc.get("run_id")
    if not isinstance(doc_run_id, str) or doc_run_id != expected_run_id:
        raise _integrity_error(
            field,
            "control/requests.json run_id disagrees with committed job run_id.",
            phase=phase,
        )
    raw_reqs = doc.get("requests")
    if not isinstance(raw_reqs, list):
        raise _integrity_error(field, "control/requests.json 'requests' must be a list.", phase=phase)
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for i, entry in enumerate(raw_reqs):
        validated = _validate_control_request_entry(
            entry,
            expected_run_id=expected_run_id,
            field=f"{field}.requests[{i}]",
            phase=phase,
        )
        rid = validated["request_id"]
        if rid in seen_ids:
            raise _integrity_error(field, f"Duplicate control request_id '{rid}' in control/requests.json.", phase=phase)
        seen_ids.add(rid)
        out.append(validated)
    return out


_RESOLVED_CONTROL_STATUSES: frozenset[str] = frozenset({
    RequestStatus.DONE.value,
    RequestStatus.REJECTED.value,
    RequestStatus.FAILED.value,
})


def _merge_committed_and_live_control_requests(
    committed_requests: Sequence[Mapping[str, Any]],
    live_requests: Sequence[Mapping[str, Any]],
    *,
    is_terminal: bool,
) -> list[dict[str, Any]]:
    """Single authoritative control-request merge rule shared by owner and read-only readers.

    - Committed manifest records are ALWAYS authoritative and are NEVER overwritten or
      regressed by ``control/requests.json`` (including if refreshing ``control/requests.json``
      failed after a committed checkpoint ``DONE``).
    - While non-terminal (RUNNING), live ``control/requests.json`` ONLY supplements new
      pending ``ACCEPTED`` requests not yet present in the committed manifest.
    - Live ``DONE``/``REJECTED``/``FAILED`` entries are NEVER synthesized over an older manifest.
    """
    by_id: dict[str, dict[str, Any]] = {}
    for entry in committed_requests:
        rid = str(entry["request_id"])
        by_id[rid] = dict(entry)
    if not is_terminal:
        for entry in live_requests:
            rid = str(entry["request_id"])
            if rid not in by_id and entry.get("status") == RequestStatus.ACCEPTED.value:
                by_id[rid] = dict(entry)
    return sorted(
        by_id.values(),
        key=lambda r: (str(r.get("created_at_utc", "")), str(r.get("request_id", ""))),
    )


# ---------------------------------------------------------------------------
# Owner Lock & Read-Only Liveness Probe
# ---------------------------------------------------------------------------

def probe_owner_liveness(
    run_dir: Path,
    run_status: RunStatus,
) -> tuple[Literal["alive", "ended", "lost", "unconfirmed"], bool | None]:
    """Strictly read-only liveness check via non-blocking ``LOCK_SH`` on ``.owner.lock``."""
    if run_status in TERMINAL_RUN_STATUSES:
        return "ended", False
    lock_path = run_dir / ".owner.lock"
    if not lock_path.exists():
        return "lost", False
    try:
        fd = os.open(str(lock_path), os.O_RDONLY)
    except OSError:
        return "unconfirmed", None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return "alive", True
        else:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            # No active LOCK_EX held on this host. Check owner metadata hostname via strict JSON parser.
            try:
                raw = lock_path.read_text(encoding="utf-8")
                meta = (
                    loads_json_strict(raw, field=".owner.lock", phase="storage.integrity")
                    if raw.strip()
                    else {}
                )
                if not isinstance(meta, Mapping):
                    return "unconfirmed", None
                owner_host = meta.get("hostname")
                if owner_host is None:
                    return "lost", False
                if not isinstance(owner_host, str) or isinstance(owner_host, Enum):
                    return "unconfirmed", None
                if owner_host == socket.gethostname():
                    return "lost", False
                return "unconfirmed", None
            except (HallucinationLabError, UnicodeDecodeError, OSError):
                return "unconfirmed", None
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Read-Only Destination Pre-Check (for check() without creating anything)
# ---------------------------------------------------------------------------

def _resolve_current_pointer_manifest_path(
    root_dir: Path,
    pointer: Mapping[str, Any],
    *,
    phase: str = "storage.integrity",
) -> tuple[str, Path, str]:
    """Validate ``current.json`` manifest_relpath/manifest_sha256 before filesystem resolution."""
    raw_rel = pointer.get("manifest_relpath")
    expected_sha = pointer.get("manifest_sha256")
    if (
        not isinstance(raw_rel, str)
        or isinstance(raw_rel, Enum)
        or not raw_rel
        or not isinstance(expected_sha, str)
        or isinstance(expected_sha, Enum)
        or not expected_sha
    ):
        raise _integrity_error(
            "current.json",
            "current.json missing manifest_relpath or manifest_sha256.",
            phase=phase,
        )
    manifest_rel = validate_safe_relative_posix_path(
        raw_rel,
        field="current.json",
        phase=phase,
    )
    try:
        root_resolved = root_dir.resolve()
        manifest_path = (root_dir / manifest_rel).resolve()
    except (OSError, ValueError, UnicodeEncodeError) as exc:
        raise _integrity_error(
            "current.json",
            f"Invalid current.json manifest_relpath ({type(exc).__name__}).",
            phase=phase,
        ) from exc
    if not manifest_path.is_relative_to(root_resolved):
        raise _integrity_error("current.json", "manifest_relpath escapes job directory.", phase=phase)
    return manifest_rel, manifest_path, expected_sha


def _verify_evals_distogram_bindings(
    root_resolved: Path,
    commit_evals: Sequence[CandidateEval],
    *,
    problem_state_ids: Sequence[str],
    indexed_hashes: Mapping[str, Any],
    verified_sha_by_rel: Mapping[str, str] | None = None,
    phase: str = "storage.integrity",
) -> None:
    """Shared pure-stdlib Distogram atomic binding verifier across manifest, snapshot, and publish gates."""
    has_distograms = any(
        isinstance(k, str) and k.startswith("artifacts/distograms/") for k in indexed_hashes.keys()
    ) or any(bool(ev.distogram_refs) for ev in commit_evals)
    meta_cache: dict[str, Mapping[str, Any]] = {}
    for ev in commit_evals:
        commit_field = f"commits/commit_{ev.commit_seq:06d}.json"
        if has_distograms:
            for sid in problem_state_ids:
                if sid not in ev.distogram_refs:
                    raise _integrity_error(
                        commit_field,
                        f"Commit {ev.commit_seq} is missing distogram_refs for state '{sid}'.",
                        phase=phase,
                    )
        for sid, d_ref in sorted(ev.distogram_refs.items()):
            ref_field = f"{commit_field}.distogram_refs.{sid}"
            if sid not in ev.topology_digests or sid not in ev.atom_map_digests or sid not in ev.identity_digests:
                raise _integrity_error(
                    ref_field,
                    f"Commit {ev.commit_seq} distogram ref references unknown state '{sid}'.",
                    phase=phase,
                )
            npz_rel, npz_sha, meta_rel, meta_sha = resolve_distogram_ref_paths(
                d_ref,
                indexed_hashes=indexed_hashes,
                field=ref_field,
                phase=phase,
            )
            if verified_sha_by_rel is not None:
                if verified_sha_by_rel.get(npz_rel) != npz_sha:
                    raise _integrity_error(
                        npz_rel,
                        f"Commit {ev.commit_seq} distogram NPZ for state '{sid}' disagrees with verified SHA-256.",
                        phase=phase,
                    )
                if verified_sha_by_rel.get(meta_rel) != meta_sha:
                    raise _integrity_error(
                        meta_rel,
                        f"Commit {ev.commit_seq} distogram sidecar for state '{sid}' disagrees with verified SHA-256.",
                        phase=phase,
                    )
            meta_doc = meta_cache.get(meta_rel)
            if meta_doc is None:
                meta_path = (root_resolved / meta_rel).resolve()
                if not meta_path.is_relative_to(root_resolved):
                    raise _integrity_error(
                        meta_rel,
                        f"Distogram sidecar path '{meta_rel}' escapes job directory.",
                        phase=phase,
                    )
                loaded_meta, actual_meta_sha = read_json_strict(meta_path, field=meta_rel, phase=phase)
                if actual_meta_sha != meta_sha or not isinstance(loaded_meta, Mapping):
                    raise _integrity_error(
                        meta_rel,
                        f"Distogram sidecar {meta_rel} is malformed or SHA-256 disagrees with verified index.",
                        phase=phase,
                    )
                meta_doc = loaded_meta
                meta_cache[meta_rel] = meta_doc
            validate_distogram_ref_binding(
                d_ref,
                state_id=sid,
                seq_digest=ev.candidate.seq_digest,
                eval_protocol_digest=ev.eval_protocol_digest,
                expected_topology_digest=ev.topology_digests[sid],
                expected_atom_map_digest=ev.atom_map_digests[sid],
                expected_identity_digest=ev.identity_digests[sid],
                indexed_hashes=indexed_hashes,
                meta_doc=meta_doc,
                require_meta_doc=True,
                field=ref_field,
                phase=phase,
            )


def _validate_current_pointer_and_manifest_header(
    pointer: Any,
    manifest: Any,
    *,
    manifest_rel: str,
    expected_run_id: str | None = None,
    phase: str = "storage.integrity",
) -> tuple[str, int, RunStatus]:
    """Strictly validate ``current.json`` pointer and committed manifest header agreement."""
    if not isinstance(pointer, Mapping):
        raise _integrity_error("current.json", "Unsupported or malformed current.json pointer.", phase=phase)
    ptr_ver = pointer.get("version")
    if isinstance(ptr_ver, (bool, Enum)) or not isinstance(ptr_ver, int) or ptr_ver != SCHEMA_VERSION:
        raise _integrity_error("current.json", "Unsupported or malformed current.json pointer version.", phase=phase)
    if not isinstance(manifest, Mapping):
        raise _integrity_error(manifest_rel, "Unsupported or malformed committed manifest.", phase=phase)
    man_ver = manifest.get("version")
    if isinstance(man_ver, (bool, Enum)) or not isinstance(man_ver, int) or man_ver != SCHEMA_VERSION:
        raise _integrity_error(manifest_rel, "Unsupported or malformed committed manifest version.", phase=phase)

    try:
        raw_status = manifest["run_status"]
        if not isinstance(raw_status, str) or isinstance(raw_status, Enum):
            raise ValueError("Invalid run_status")
        disk_run_status = RunStatus(raw_status)
        disk_run_id = manifest["run_id"]
        if not isinstance(disk_run_id, str) or isinstance(disk_run_id, Enum) or not disk_run_id.strip():
            raise ValueError("Invalid run_id")
        if expected_run_id is not None and disk_run_id != expected_run_id:
            raise ValueError("run_id mismatch")
        disk_rev = manifest["revision"]
        if isinstance(disk_rev, (bool, Enum)) or not isinstance(disk_rev, int) or disk_rev < 1:
            raise ValueError("Invalid revision")
    except Exception as exc:
        raise _integrity_error(
            manifest_rel,
            f"Invalid run metadata in committed manifest ({type(exc).__name__}).",
            phase=phase,
        ) from exc

    ptr_run_id = pointer.get("run_id")
    ptr_rev = pointer.get("revision")
    ptr_status = pointer.get("run_status")
    if (
        not isinstance(ptr_run_id, str)
        or isinstance(ptr_run_id, Enum)
        or ptr_run_id != disk_run_id
        or isinstance(ptr_rev, (bool, Enum))
        or not isinstance(ptr_rev, int)
        or ptr_rev != disk_rev
    ):
        raise _integrity_error(
            "current.json",
            "current.json pointer disagrees with committed manifest run_id/revision.",
            phase=phase,
        )
    if (
        not isinstance(ptr_status, str)
        or isinstance(ptr_status, Enum)
        or ptr_status != disk_run_status.value
    ):
        raise _integrity_error(
            "current.json",
            "current.json pointer run_status disagrees with committed manifest run_status.",
            phase=phase,
        )
    return disk_run_id, disk_rev, disk_run_status


def _resolve_destination_path(output_dir: str | os.PathLike[str], *, field: str) -> Path:
    return validate_destination_outside_sources(
        output_dir,
        (),
        field=field,
        phase="storage.destination",
    )


def precheck_new_destination_readonly(
    output_dir: Path,
    *,
    field: str = "output_dir",
    forbidden_source_dirs: Sequence[str | os.PathLike[str]] = (),
) -> None:
    """Strictly read-only check that ``output_dir`` is isolated from sources, does not exist, and is writable."""
    resolved = (
        validate_destination_outside_sources(
            output_dir,
            forbidden_source_dirs,
            field=field,
            phase="storage.destination",
        )
        if forbidden_source_dirs
        else _resolve_destination_path(output_dir, field=field)
    )
    raw_target = Path(os.path.abspath(os.fspath(output_dir)))
    if raw_target.exists() or raw_target.is_symlink() or resolved.exists() or resolved.is_symlink():
        raise _dest_error(field, f"Destination already exists and will not be overwritten: {raw_target.name}.")
    ancestor = resolved.parent
    while not ancestor.exists():
        if ancestor == ancestor.parent:
            raise _dest_error(field, "Destination parent hierarchy is not accessible.")
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise _dest_error(field, f"Destination parent {ancestor.name} is not a directory.")
    if not os.access(str(ancestor), os.W_OK | os.X_OK):
        raise _dest_error(field, "Destination parent directory is not writable.")


# ---------------------------------------------------------------------------
# Authoritative On-Disk Revision State & Owner JobStore
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class CommittedRevisionState:
    """Verified on-disk committed manifest revision pointed to by ``current.json``."""

    run_id: str
    revision: int
    manifest_relpath: str
    manifest_sha256: str
    run_status: RunStatus
    is_terminal: bool


@dataclasses.dataclass(frozen=True, kw_only=True)
class StagedArtifactsReconciliation:
    """Summary of aligning in-memory ``JobStore`` staged indices to the last verified committed revision."""

    committed_revision: int | None
    committed_run_status: RunStatus | None
    latest_commit_seq: int | None
    num_commits: int
    num_opt_steps: int
    discarded_commit_seqs: tuple[int, ...]
    discarded_opt_steps: tuple[int, ...]
    discarded_snapshot_ids: tuple[str, ...]
    discarded_distogram_relpaths: tuple[str, ...]


class JobStore:
    """Owner-side durable storage manager for a single run directory."""

    def __init__(
        self,
        run_dir: Path,
        run_id: str,
        *,
        owner_lock_fd: int,
    ) -> None:
        self.run_dir = run_dir.resolve()
        self.run_id = run_id
        self._owner_lock_fd: int | None = owner_lock_fd
        self._revision: int = 0
        self._last_manifest_sha256: str | None = None
        self._committed_manifest_relpath: str | None = None
        self._committed_run_status: RunStatus | None = None
        self._terminal_committed: bool = False
        self._commit_files: dict[int, dict[str, Any]] = {}
        self._opt_step_files: dict[int, dict[str, Any]] = {}
        self._distogram_files: dict[str, str] = {}  # relpath -> sha256
        self._distogram_content_digests: dict[str, str] = {}  # relpath -> content_digest
        self._distogram_key_digests: dict[str, str] = {}  # relpath -> key_dig
        self._static_files: dict[str, str] = {}     # relpath -> sha256
        self._snapshots: list[dict[str, Any]] = []
        self._events: list[dict[str, Any]] = []
        self._committed_control_requests: list[dict[str, Any]] = []

    @classmethod
    def create_exclusive(
        cls,
        output_dir: Path,
        run_id: str,
        *,
        forbidden_source_dirs: Sequence[str | os.PathLike[str]] = (),
    ) -> JobStore:
        """Atomically claim a brand-new job directory via ``os.mkdir`` + exclusive ``flock``."""
        resolved = (
            validate_destination_outside_sources(
                output_dir,
                forbidden_source_dirs,
                field="output_dir",
                phase="storage.destination",
            )
            if forbidden_source_dirs
            else _resolve_destination_path(output_dir, field="output_dir")
        )
        raw_target = Path(os.path.abspath(os.fspath(output_dir)))
        if raw_target.exists() or raw_target.is_symlink() or resolved.exists() or resolved.is_symlink():
            raise _dest_error("output_dir", f"Output directory already exists: {raw_target.name}.")
        target = resolved
        try:
            parent = target.parent
            if not parent.exists():
                parent.mkdir(parents=True, exist_ok=True)
            if not parent.is_dir():
                raise _dest_error("output_dir", "Output directory parent is not a directory.")
            os.mkdir(str(target), 0o755)
        except FileExistsError as exc:
            raise _dest_error(
                "output_dir",
                f"Output directory already exists (concurrent claim): {target.name}.",
            ) from exc
        except OSError as exc:
            raise _dest_error(
                "output_dir",
                f"Failed to create output directory ({type(exc).__name__}).",
            ) from exc

        lock_fd: int | None = None
        try:
            for sub in (
                "config",
                "revisions",
                "commits",
                "opt_steps",
                "artifacts/distograms",
                "artifacts/problem_blobs",
                "snapshots",
                "control",
                ".tmp",
            ):
                (target / sub).mkdir(parents=True, exist_ok=True)

            lock_path = target / ".owner.lock"
            lock_fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            owner_meta = json.dumps(
                {
                    "version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "started_at_utc": utc_now_iso(),
                    "owner_token": uuid.uuid4().hex,
                },
                sort_keys=True,
                indent=2,
            ).encode("utf-8")
            os.write(lock_fd, owner_meta)
            os.fsync(lock_fd)

            # Initialize empty control/requests.json
            atomic_write_json(
                target / "control" / "requests.json",
                {"version": SCHEMA_VERSION, "run_id": run_id, "requests": []},
                tmp_dir=target / ".tmp",
                field="control.requests",
            )
            _fsync_dir(target)
        except Exception as exc:
            if lock_fd is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    os.close(lock_fd)
            if isinstance(exc, HallucinationLabError):
                raise
            raise _dest_error(
                "output_dir",
                f"Failed to initialize job directory ({type(exc).__name__}).",
            ) from exc

        return cls(target, run_id, owner_lock_fd=lock_fd)

    def _ensure_owner(self) -> None:
        if self._owner_lock_fd is None:
            raise _contract_error("owner", "JobStore no longer holds the owner lock.")

    @property
    def tmp_dir(self) -> Path:
        return self.run_dir / ".tmp"

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def last_manifest_sha256(self) -> str | None:
        return self._last_manifest_sha256

    @property
    def terminal_committed(self) -> bool:
        return self._terminal_committed

    @property
    def committed_state(self) -> CommittedRevisionState | None:
        if self._revision <= 0 or self._last_manifest_sha256 is None or self._committed_run_status is None:
            return None
        rel = self._committed_manifest_relpath or f"revisions/manifest_r{self._revision:06d}.json"
        return CommittedRevisionState(
            run_id=self.run_id,
            revision=self._revision,
            manifest_relpath=rel,
            manifest_sha256=self._last_manifest_sha256,
            run_status=self._committed_run_status,
            is_terminal=self._committed_run_status in TERMINAL_RUN_STATUSES,
        )

    @property
    def snapshots(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._snapshots)

    def close(self) -> None:
        if self._owner_lock_fd is not None:
            fd = self._owner_lock_fd
            self._owner_lock_fd = None
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)

    @contextlib.contextmanager
    def control_lock(self) -> Iterator[None]:
        self._ensure_owner()
        lock_path = self.run_dir / "control" / ".control.lock"
        try:
            fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
        except OSError as exc:
            raise _dest_error("control", f"Cannot open control lock ({type(exc).__name__}).") from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def write_static_json(self, relpath: str, payload: Any) -> str:
        self._ensure_owner()
        target = self.run_dir / relpath
        sha = atomic_write_json(target, payload, tmp_dir=self.tmp_dir, field=relpath)
        self._static_files[relpath] = sha
        return sha

    def write_problem_blob(self, raw_bytes: bytes) -> tuple[str, str]:
        """Store an immutable content-addressed input blob (init_vars/MSA/template/userCCD/ref) inside job dir."""
        self._ensure_owner()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        relpath = problem_blob_relpath(sha)
        target = self.run_dir / relpath
        if not target.exists():
            atomic_write_bytes(target, raw_bytes, tmp_dir=self.tmp_dir, field=relpath)
        self._static_files[relpath] = sha
        return relpath, sha

    def copy_verified_problem_blob_from_parent(
        self,
        parent_run_dir: Path,
        relpath: str,
        expected_sha256: str,
    ) -> tuple[str, str]:
        """Copy an already-verified immutable problem blob from a parent run (parent stays read-only)."""
        self._ensure_owner()
        fname_sha = parse_problem_blob_relpath(relpath, field=relpath, phase="storage.resume")
        if fname_sha != expected_sha256:
            raise _integrity_error(
                relpath,
                "Parent problem blob expected SHA-256 disagrees with canonical blob filename digest.",
                phase="storage.resume",
            )
        parent_resolved = Path(parent_run_dir).resolve()
        src = (parent_resolved / relpath).resolve()
        if not src.is_relative_to(parent_resolved):
            raise _integrity_error(relpath, "Parent problem blob path escapes parent job directory.", phase="storage.resume")
        try:
            raw = src.read_bytes()
        except OSError as exc:
            raise _integrity_error(
                relpath,
                f"Cannot read parent problem blob {src.name} ({type(exc).__name__}).",
                phase="storage.resume",
            ) from exc
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha256:
            raise _integrity_error(
                relpath,
                f"Parent problem blob SHA-256 mismatch for {src.name}.",
                phase="storage.resume",
            )
        return self.write_problem_blob(raw)

    def save_distogram_artifact(
        self,
        state_id: str,
        distogram: Any,
        *,
        seq_digest: str,
        eval_protocol_digest: str,
    ) -> dict[str, Any]:
        """Persist a per-state ``DistogramOutput`` content-addressed as ``.npz`` (``allow_pickle=False``).

        Keys artifacts by BOTH full evaluation metadata AND the cryptographic hash of all
        actual array contents (shapes, dtypes, raw IEEE-754 bytes). Thus ``per_step``
        evaluations producing distinct logits/probs for the same hard sequence NEVER alias,
        while bit-identical outputs deduplicate cleanly without overwriting existing files.
        """
        import io  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        self._ensure_owner()
        arrays_payload = {
            "logits": distogram.logits,
            "probs": distogram.probs,
            "bin_edges": distogram.bin_edges,
            "contact_probs": distogram.contact_probs,
            "pair_valid_mask": distogram.pair_valid_mask,
        }
        encoded_dict, arr_meta, content_digest = _prepare_arrays_for_npz(
            arrays_payload,
            field=f"artifacts.distograms.{state_id}",
        )
        key_dig = compute_distogram_key_digest(
            state_id=state_id,
            seq_digest=seq_digest,
            eval_protocol_digest=eval_protocol_digest,
            topology_digest=distogram.topology_digest,
            atom_map_digest=distogram.atom_map_digest,
            identity_digest=distogram.identity_digest,
            bin_endpoint_convention=distogram.bin_endpoint_convention,
            content_digest=content_digest,
        )
        short_rel, full_rel = expected_distogram_relpaths(state_id, key_dig)
        relpath = short_rel

        # Guard even against a hypothetical 64-bit prefix collision with different content/key
        if (
            (relpath in self._distogram_key_digests and self._distogram_key_digests[relpath] != key_dig)
            or (
                relpath in self._distogram_content_digests
                and self._distogram_content_digests[relpath] != content_digest
            )
        ):
            relpath = full_rel
        meta_relpath = distogram_meta_relpath(relpath, field=f"artifacts.distograms.{state_id}", phase="storage.write")

        target = self.run_dir / relpath
        meta_target = self.run_dir / meta_relpath

        if (
            target.exists()
            and meta_target.exists()
            and relpath in self._distogram_files
            and meta_relpath in self._distogram_files
            and self._distogram_content_digests.get(relpath) == content_digest
            and (relpath not in self._distogram_key_digests or self._distogram_key_digests[relpath] == key_dig)
        ):
            meta_obj, meta_act_sha = read_json_strict(meta_target, field=meta_relpath)
            expected_existing_ref = {
                "version": SCHEMA_VERSION,
                "state_id": state_id,
                "relpath": relpath,
                "sha256": self._distogram_files[relpath],
                "content_digest": content_digest,
                "arrays": arr_meta,
                "topology_digest": distogram.topology_digest,
                "atom_map_digest": distogram.atom_map_digest,
                "identity_digest": distogram.identity_digest,
                "bin_endpoint_convention": distogram.bin_endpoint_convention,
            }
            if (
                isinstance(meta_obj, Mapping)
                and meta_act_sha == self._distogram_files[meta_relpath]
                and canonical_typed_json_equal(expected_existing_ref, meta_obj)
            ):
                self._distogram_key_digests[relpath] = key_dig
                return dict(meta_obj)

        buf = io.BytesIO()
        np.savez(buf, **encoded_dict)
        file_sha = atomic_write_bytes(target, buf.getvalue(), tmp_dir=self.tmp_dir, field=relpath)
        ref_info = {
            "version": SCHEMA_VERSION,
            "state_id": state_id,
            "relpath": relpath,
            "sha256": file_sha,
            "content_digest": content_digest,
            "arrays": arr_meta,
            "topology_digest": distogram.topology_digest,
            "atom_map_digest": distogram.atom_map_digest,
            "identity_digest": distogram.identity_digest,
            "bin_endpoint_convention": distogram.bin_endpoint_convention,
        }
        meta_sha = atomic_write_json(meta_target, ref_info, tmp_dir=self.tmp_dir, field=meta_relpath)
        self._distogram_files[relpath] = file_sha
        self._distogram_files[meta_relpath] = meta_sha
        self._distogram_content_digests[relpath] = content_digest
        self._distogram_key_digests[relpath] = key_dig
        return ref_info

    def copy_verified_distogram_from_parent(
        self,
        parent_run_dir: Path,
        ref_info: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Copy an already-verified immutable distogram ``.npz`` and ``.meta.json`` from a parent run."""
        self._ensure_owner()
        relpath, expected_sha, meta_rel, _ = resolve_distogram_ref_paths(
            ref_info,
            indexed_hashes=None,
            field="distogram_refs",
            phase="storage.resume",
        )
        parent_resolved = parent_run_dir.resolve()
        src = (parent_run_dir / relpath).resolve()
        if not src.is_relative_to(parent_resolved):
            raise _integrity_error(relpath, "Parent distogram path escapes parent job directory.", phase="storage.resume")
        try:
            raw = src.read_bytes()
        except OSError as exc:
            raise _integrity_error(
                relpath,
                f"Cannot read parent distogram {src.name} ({type(exc).__name__}).",
                phase="storage.resume",
            ) from exc
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha:
            raise _integrity_error(relpath, f"Parent distogram SHA-256 mismatch for {src.name}.", phase="storage.resume")

        meta_src = (parent_run_dir / meta_rel).resolve()
        if not meta_src.is_relative_to(parent_resolved):
            raise _integrity_error(meta_rel, "Parent distogram sidecar path escapes parent job directory.", phase="storage.resume")
        parent_meta_doc, parent_meta_sha = read_json_strict(meta_src, field=meta_rel, phase="storage.resume")
        if not isinstance(parent_meta_doc, Mapping) or not canonical_typed_json_equal(ref_info, parent_meta_doc):
            raise _integrity_error(
                meta_rel,
                f"Parent distogram sidecar {meta_rel} disagrees with verified commit reference.",
                phase="storage.resume",
            )
        try:
            parent_meta_raw = meta_src.read_bytes()
        except OSError as exc:
            raise _integrity_error(
                meta_rel,
                f"Cannot read parent distogram sidecar {meta_src.name} ({type(exc).__name__}).",
                phase="storage.resume",
            ) from exc
        if hashlib.sha256(parent_meta_raw).hexdigest() != parent_meta_sha:
            raise _integrity_error(
                meta_rel,
                f"Parent distogram sidecar {meta_src.name} changed during read.",
                phase="storage.resume",
            )

        dst = (self.run_dir / relpath).resolve()
        if not dst.is_relative_to(self.run_dir):
            raise _integrity_error(relpath, "Distogram destination path escapes job directory.", phase="storage.resume")
        if not dst.exists():
            atomic_write_bytes(dst, raw, tmp_dir=self.tmp_dir, field=relpath)
        else:
            existing_sha = sha256_file(dst, field=relpath, phase="storage.resume")
            if existing_sha != expected_sha:
                raise _integrity_error(relpath, "Existing distogram NPZ disagrees with parent SHA-256.", phase="storage.resume")
        self._distogram_files[relpath] = expected_sha
        if "content_digest" in ref_info and isinstance(ref_info["content_digest"], str):
            self._distogram_content_digests[relpath] = ref_info["content_digest"]

        meta_dst = (self.run_dir / meta_rel).resolve()
        if not meta_dst.is_relative_to(self.run_dir):
            raise _integrity_error(meta_rel, "Distogram sidecar destination path escapes job directory.", phase="storage.resume")
        if not meta_dst.exists():
            copied_meta_sha = atomic_write_bytes(meta_dst, parent_meta_raw, tmp_dir=self.tmp_dir, field=meta_rel)
            self._distogram_files[meta_rel] = copied_meta_sha
        else:
            existing_meta_doc, existing_meta_sha = read_json_strict(meta_dst, field=meta_rel, phase="storage.resume")
            if not isinstance(existing_meta_doc, Mapping) or not canonical_typed_json_equal(ref_info, existing_meta_doc):
                raise _integrity_error(meta_rel, "Existing distogram sidecar disagrees with parent reference.", phase="storage.resume")
            self._distogram_files[meta_rel] = existing_meta_sha
        return _thaw_json_value(ref_info, field=meta_rel)

    def write_commit(
        self,
        candidate_eval: CandidateEval,
        *,
        distogram_file_refs: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        self._ensure_owner()
        relpath = f"commits/commit_{candidate_eval.commit_seq:06d}.json"
        if not isinstance(distogram_file_refs, Mapping):
            raise _integrity_error(
                f"{relpath}.distogram_refs",
                "distogram_file_refs must be a mapping.",
                phase="storage.write",
            )
        if distogram_file_refs:
            expected_sids = sorted(candidate_eval.topology_digests.keys())
            actual_sids = sorted(str(k) for k in distogram_file_refs.keys())
            if actual_sids != expected_sids:
                raise _integrity_error(
                    f"{relpath}.distogram_refs",
                    f"Commit {candidate_eval.commit_seq} distogram_file_refs states {actual_sids} != candidate states {expected_sids}.",
                    phase="storage.write",
                )
            for sid, d_ref in sorted(distogram_file_refs.items()):
                ref_field = f"{relpath}.distogram_refs.{sid}"
                npz_rel, npz_sha, meta_rel, meta_sha = resolve_distogram_ref_paths(
                    d_ref,
                    indexed_hashes=self._distogram_files,
                    field=ref_field,
                    phase="storage.write",
                )
                npz_path = (self.run_dir / npz_rel).resolve()
                if not npz_path.is_relative_to(self.run_dir) or not npz_path.is_file():
                    raise _integrity_error(
                        npz_rel,
                        f"Staged distogram NPZ {npz_rel} is missing on disk.",
                        phase="storage.write",
                    )
                meta_path = (self.run_dir / meta_rel).resolve()
                if not meta_path.is_relative_to(self.run_dir):
                    raise _integrity_error(
                        meta_rel,
                        f"Staged distogram sidecar {meta_rel} escapes job directory.",
                        phase="storage.write",
                    )
                meta_doc, meta_act_sha = read_json_strict(meta_path, field=meta_rel, phase="storage.write")
                if meta_act_sha != meta_sha or not isinstance(meta_doc, Mapping):
                    raise _integrity_error(
                        meta_rel,
                        f"Staged distogram sidecar {meta_rel} disagrees with indexed SHA-256.",
                        phase="storage.write",
                    )
                validate_distogram_ref_binding(
                    d_ref,
                    state_id=sid,
                    seq_digest=candidate_eval.candidate.seq_digest,
                    eval_protocol_digest=candidate_eval.eval_protocol_digest,
                    expected_topology_digest=candidate_eval.topology_digests[sid],
                    expected_atom_map_digest=candidate_eval.atom_map_digests[sid],
                    expected_identity_digest=candidate_eval.identity_digests[sid],
                    indexed_hashes=self._distogram_files,
                    meta_doc=meta_doc,
                    require_meta_doc=True,
                    field=ref_field,
                    phase="storage.write",
                )
        payload = candidate_eval_to_dict(candidate_eval, distogram_file_refs=distogram_file_refs)
        sha = atomic_write_json(self.run_dir / relpath, payload, tmp_dir=self.tmp_dir, field=relpath)
        entry = {
            "commit_seq": candidate_eval.commit_seq,
            "source_step": candidate_eval.source_step,
            "seq_digest": candidate_eval.candidate.seq_digest,
            "eval_score": float(candidate_eval.eval_score),
            "relpath": relpath,
            "sha256": sha,
            "distogram_refs": {
                s: _thaw_json_value(v, field=f"distogram_refs.{s}")
                for s, v in sorted(distogram_file_refs.items())
            },
        }
        self._commit_files[candidate_eval.commit_seq] = entry
        return entry

    def write_opt_step(self, source_step: int, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._ensure_owner()
        if isinstance(source_step, bool) or not isinstance(source_step, int) or source_step < 0:
            raise _integrity_error("opt_steps", f"Invalid source_step ({source_step!r}).", phase="storage.write")
        relpath = f"opt_steps/step_{source_step:06d}.json"
        validated = validate_opt_step_record(
            payload,
            expected_source_step=source_step,
            field=relpath,
            phase="storage.write",
        )
        sha = atomic_write_json(
            self.run_dir / relpath,
            _thaw_json_value(validated, field=relpath),
            tmp_dir=self.tmp_dir,
            field=relpath,
        )
        entry = {
            "source_step": source_step,
            "commit_seq": validated["commit_seq"],
            "relpath": relpath,
            "sha256": sha,
        }
        self._opt_step_files[source_step] = entry
        return entry

    def write_snapshot(
        self,
        *,
        commit_seq: int,
        step_index: int,
        design_vars: Mapping[str, Any],
        optimizer_state_host: Mapping[str, Any],
        schedule_state_host: Mapping[str, Any],
        schedule_extra_arrays: Mapping[str, Any] | None,
        rng_state: Mapping[str, Any],
        hard_decision: HardDecision,
        parent_history_dicts: Sequence[Mapping[str, Any]],
        final_eval_dict: Mapping[str, Any],
        best_eval_dict: Mapping[str, Any],
        compatibility: Mapping[str, Any],
        eval_protocol_digest: str,
        alphabet_digest: str,
        precision_policy_digest: str,
    ) -> dict[str, Any]:
        """Write a complete, self-verifiable immutable Snapshot directory and return its summary entry.

        If a confirmed snapshot already exists for this exact ``commit_seq`` with matching state
        identity, returns the existing immutable summary entry WITHOUT rewriting any files on disk.
        """
        self._ensure_owner()
        snap_id = f"snap_{commit_seq:06d}"

        # Guard against overwriting an already confirmed snapshot at this commit_seq.
        existing = next((s for s in self._snapshots if int(s["commit_seq"]) == int(commit_seq)), None)
        if existing is not None:
            if (
                int(existing["step_index"]) != int(step_index)
                or existing["eval_protocol_digest"] != eval_protocol_digest
                or existing["alphabet_digest"] != alphabet_digest
                or existing["precision_policy_digest"] != precision_policy_digest
            ):
                raise _integrity_error(
                    "snapshot",
                    f"Conflicting snapshot state supplied for already-confirmed commit_seq={commit_seq}.",
                    phase="storage.snapshot",
                )
            existing_manifest_path = self.run_dir / str(existing["manifest_relpath"])
            actual_sha = sha256_file(
                existing_manifest_path,
                field=str(existing["manifest_relpath"]),
                phase="storage.snapshot",
            )
            if actual_sha != str(existing["manifest_sha256"]):
                raise _integrity_error(
                    str(existing["manifest_relpath"]),
                    f"Confirmed snapshot {snap_id} manifest SHA-256 changed on disk.",
                    phase="storage.snapshot",
                )
            # Also verify hard_decision digest matches the existing snapshot
            existing_hd_path = self.run_dir / str(existing["state_ref"]) / "hard_decision.json"
            hd_doc, _ = read_json_strict(existing_hd_path, field="hard_decision", phase="storage.snapshot")
            hard_decision.verify_digest()
            if hd_doc.get("decision_digest") != hard_decision.decision_digest:
                raise _integrity_error(
                    "snapshot.hard_decision",
                    f"Conflicting HardDecision for already-confirmed commit_seq={commit_seq}.",
                    phase="storage.snapshot",
                )
            self._verify_snapshot_entry_on_disk(existing, phase="storage.snapshot")
            return dict(existing)

        snap_rel_dir = f"snapshots/{snap_id}"
        snap_dir = self.run_dir / snap_rel_dir
        snap_dir.mkdir(parents=True, exist_ok=True)

        file_hashes: dict[str, str] = {}

        # 1. Exact IEEE-754 DesignVars (.npz, allow_pickle=False)
        dv_rel = f"{snap_rel_dir}/design_vars.npz"
        dv_sha, dv_meta = save_arrays_npz_atomic(
            self.run_dir / dv_rel,
            design_vars,
            tmp_dir=self.tmp_dir,
            field=dv_rel,
        )
        file_hashes[dv_rel] = dv_sha
        dv_meta_rel = f"{snap_rel_dir}/design_vars_meta.json"
        file_hashes[dv_meta_rel] = atomic_write_json(
            self.run_dir / dv_meta_rel,
            {"version": SCHEMA_VERSION, "arrays": dv_meta},
            tmp_dir=self.tmp_dir,
            field=dv_meta_rel,
        )

        # 2. Optimizer host state (supports full custom trees with numeric arrays / 0-D / bfloat16)
        encoded_opt_doc, opt_extracted_arrays = _encode_optimizer_state_host(
            optimizer_state_host,
            field="optimizer_state",
        )
        opt_rel = f"{snap_rel_dir}/optimizer_state.json"
        file_hashes[opt_rel] = atomic_write_json(
            self.run_dir / opt_rel,
            encoded_opt_doc,
            tmp_dir=self.tmp_dir,
            field=opt_rel,
        )
        opt_arr_rel: str | None = None
        opt_arr_meta: dict[str, Any] = {}
        if opt_extracted_arrays:
            opt_arr_rel = f"{snap_rel_dir}/optimizer_state_arrays.npz"
            oa_sha, opt_arr_meta = save_arrays_npz_atomic(
                self.run_dir / opt_arr_rel,
                opt_extracted_arrays,
                tmp_dir=self.tmp_dir,
                field=opt_arr_rel,
            )
            file_hashes[opt_arr_rel] = oa_sha

        # 3. Schedule state (+ optional aa_bias / allowed_aa_mask arrays)
        compat_total_steps = (
            compatibility.get("total_steps")
            if isinstance(compatibility, Mapping)
            and isinstance(compatibility.get("total_steps"), int)
            and not isinstance(compatibility.get("total_steps"), bool)
            else None
        )
        compat_root_seed = (
            compatibility.get("root_seed")
            if isinstance(compatibility, Mapping)
            and isinstance(compatibility.get("root_seed"), int)
            and not isinstance(compatibility.get("root_seed"), bool)
            else None
        )
        validated_sched_state = validate_persisted_schedule_state_strict(
            schedule_state_host,
            expected_step_index=step_index,
            expected_total_steps=compat_total_steps,
            expected_schedule_digest=hard_decision.schedule_digest,
            has_schedule_extra_arrays=bool(schedule_extra_arrays),
            field="schedule_state",
            phase="storage.snapshot",
        )
        sched_rel = f"{snap_rel_dir}/schedule_state.json"
        file_hashes[sched_rel] = atomic_write_json(
            self.run_dir / sched_rel,
            validated_sched_state,
            tmp_dir=self.tmp_dir,
            field=sched_rel,
        )
        sched_arr_rel: str | None = None
        sched_arr_meta: dict[str, Any] = {}
        sched_arr_layout: dict[str, Any] = {}
        if schedule_extra_arrays:
            sched_arr_layout, sched_flat_arrays = encode_schedule_extra_arrays(
                schedule_extra_arrays,
                field="schedule_extra_arrays",
            )
            if sched_flat_arrays:
                sched_arr_rel = f"{snap_rel_dir}/schedule_arrays.npz"
                sa_sha, sched_arr_meta = save_arrays_npz_atomic(
                    self.run_dir / sched_arr_rel,
                    sched_flat_arrays,
                    tmp_dir=self.tmp_dir,
                    field=sched_arr_rel,
                )
                file_hashes[sched_arr_rel] = sa_sha

        # 4. RNG state
        validated_rng_state = validate_persisted_rng_state_strict(
            rng_state,
            expected_root_seed=compat_root_seed,
            expected_step_index=step_index,
            expected_rep_key_digest=hard_decision.rng_key_digest,
            field="rng_state",
            phase="storage.snapshot",
        )
        rng_rel = f"{snap_rel_dir}/rng_state.json"
        file_hashes[rng_rel] = atomic_write_json(
            self.run_dir / rng_rel,
            validated_rng_state,
            tmp_dir=self.tmp_dir,
            field=rng_rel,
        )

        # 5. Retained HardDecision H_k
        hd_rel = f"{snap_rel_dir}/hard_decision.json"
        file_hashes[hd_rel] = atomic_write_json(
            self.run_dir / hd_rel,
            hard_decision_to_dict(hard_decision),
            tmp_dir=self.tmp_dir,
            field=hd_rel,
        )

        # 6. Complete self-contained parent history [0..k] + verified final/best
        hist_rel = f"{snap_rel_dir}/parent_history.json"
        file_hashes[hist_rel] = atomic_write_json(
            self.run_dir / hist_rel,
            {
                "version": SCHEMA_VERSION,
                "commit_seq": commit_seq,
                "commits": [_thaw_json_value(c, field=f"{hist_rel}.commits") for c in parent_history_dicts],
                "final_eval": _thaw_json_value(final_eval_dict, field=f"{hist_rel}.final_eval"),
                "best_eval": _thaw_json_value(best_eval_dict, field=f"{hist_rel}.best_eval"),
            },
            tmp_dir=self.tmp_dir,
            field=hist_rel,
        )

        # Include hashes of static job config/problem/schedule/eval_protocol files + commits [0..k] + distograms
        for s_rel, s_sha in sorted(self._static_files.items()):
            file_hashes[s_rel] = s_sha
        for c_seq in range(commit_seq + 1):
            c_entry = self._commit_files.get(c_seq)
            if c_entry is None:
                raise _integrity_error(
                    "snapshot.history",
                    f"Cannot confirm snapshot at commit_seq={commit_seq}: missing commit {c_seq}.",
                )
            file_hashes[c_entry["relpath"]] = c_entry["sha256"]
            for sid, d_info in sorted(c_entry.get("distogram_refs", {}).items()):
                npz_rel, npz_sha, meta_rel, meta_sha = resolve_distogram_ref_paths(
                    d_info,
                    indexed_hashes=self._distogram_files,
                    field=f"snapshot.distogram_refs.{sid}",
                    phase="storage.snapshot",
                )
                file_hashes[npz_rel] = npz_sha
                file_hashes[meta_rel] = meta_sha
        for s_idx in range(step_index):
            o_entry = self._opt_step_files.get(s_idx)
            if o_entry is None:
                raise _integrity_error(
                    "snapshot.history",
                    f"Cannot confirm snapshot at step_index={step_index}: missing opt_step {s_idx}.",
                    phase="storage.snapshot",
                )
            file_hashes[o_entry["relpath"]] = o_entry["sha256"]

        snap_body = {
            "version": SCHEMA_VERSION,
            "snapshot_id": snap_id,
            "run_id": self.run_id,
            "commit_seq": commit_seq,
            "step_index": step_index,
            "created_at_utc": utc_now_iso(),
            "state_ref": snap_rel_dir,
            "eval_protocol_digest": eval_protocol_digest,
            "alphabet_digest": alphabet_digest,
            "precision_policy_digest": precision_policy_digest,
            "compatibility": _thaw_json_value(compatibility, field="snapshot.compatibility"),
            "optimizer_arrays_relpath": opt_arr_rel,
            "optimizer_arrays_meta": opt_arr_meta,
            "schedule_arrays_relpath": sched_arr_rel,
            "schedule_arrays_meta": sched_arr_meta,
            "schedule_arrays_layout": sched_arr_layout,
            "file_hashes": dict(sorted(file_hashes.items())),
        }
        integrity_digest = sha256_canonical_json(snap_body)
        snap_doc = dict(snap_body)
        snap_doc["integrity_digest"] = integrity_digest

        snap_json_rel = f"{snap_rel_dir}/snapshot.json"
        snap_json_sha = atomic_write_json(
            self.run_dir / snap_json_rel,
            snap_doc,
            tmp_dir=self.tmp_dir,
            field=snap_json_rel,
        )
        entry = {
            "snapshot_id": snap_id,
            "run_id": self.run_id,
            "commit_seq": commit_seq,
            "step_index": step_index,
            "state_ref": snap_rel_dir,
            "manifest_relpath": snap_json_rel,
            "manifest_sha256": snap_json_sha,
            "integrity_digest": integrity_digest,
            "eval_protocol_digest": eval_protocol_digest,
            "alphabet_digest": alphabet_digest,
            "precision_policy_digest": precision_policy_digest,
            "created_at_utc": snap_body["created_at_utc"],
        }
        try:
            self._verify_snapshot_entry_on_disk(entry, phase="storage.snapshot")
        except BaseException:
            with contextlib.suppress(OSError):
                (self.run_dir / snap_json_rel).unlink()
            raise
        self._snapshots.append(entry)
        return dict(entry)

    def _verify_snapshot_entry_on_disk(
        self,
        snap_entry: Mapping[str, Any],
        *,
        phase: str = "storage.snapshot",
    ) -> None:
        """Verify all required snapshot files on disk before confirming without reading ``current.json``."""
        rc_rel = "config/resolved_config.json"
        ps_rel = "config/problem_spec.json"
        rc_sha = self._static_files.get(rc_rel)
        ps_sha = self._static_files.get(ps_rel)
        if not _is_valid_sha256_hex(rc_sha) or not _is_valid_sha256_hex(ps_sha):
            raise _integrity_error(
                "artifacts.static_files",
                "Cannot confirm snapshot without staged static config files.",
                phase=phase,
            )
        rc_doc, rc_act = read_json_strict(self.run_dir / rc_rel, field=rc_rel, phase=phase)
        if rc_act != rc_sha or not isinstance(rc_doc, Mapping):
            raise _integrity_error(rc_rel, "Static config resolved_config.json disagrees with staged SHA-256.", phase=phase)
        ps_doc, ps_act = read_json_strict(self.run_dir / ps_rel, field=ps_rel, phase=phase)
        if ps_act != ps_sha or not isinstance(ps_doc, Mapping):
            raise _integrity_error(ps_rel, "Static config problem_spec.json disagrees with staged SHA-256.", phase=phase)

        staged_manifest_ctx: dict[str, Any] = {
            "run_id": self.run_id,
            "config_digest": rc_doc.get("config_digest"),
            "input_digest": ps_doc.get("problem_digest"),
            "eval_protocol_digest": snap_entry.get("eval_protocol_digest"),
            "artifacts": {
                "static_files": dict(sorted(self._static_files.items())),
                "commits": [self._commit_files[k] for k in sorted(self._commit_files.keys())],
                "opt_steps": [self._opt_step_files[k] for k in sorted(self._opt_step_files.keys())],
                "distograms": dict(sorted(self._distogram_files.items())),
                "snapshots": [dict(snap_entry)],
            },
        }
        verify_confirmed_snapshot_files(
            self.run_dir,
            staged_manifest_ctx,
            snap_entry,
            phase=phase,
        )

    def _read_verified_disk_committed_manifest(
        self,
        *,
        phase: str = "storage.publish",
    ) -> tuple[CommittedRevisionState, list[dict[str, Any]], dict[str, Any]] | None:
        current_path = self.run_dir / "current.json"
        try:
            current_path.stat()
        except FileNotFoundError:
            return None
        except PermissionError as exc:
            raise _read_error(
                "current.json",
                "Permission denied reading current.json.",
                reason="permission",
                phase=phase,
            ) from exc
        except OSError as exc:
            raise _integrity_error(
                "current.json",
                f"Cannot stat current.json ({type(exc).__name__}).",
                phase=phase,
            ) from exc

        pointer, _ = read_json_strict(current_path, field="current.json", phase=phase)
        if not isinstance(pointer, Mapping):
            raise _integrity_error("current.json", "Unsupported or malformed current.json pointer.", phase=phase)
        ptr_ver = pointer.get("version")
        if isinstance(ptr_ver, (bool, Enum)) or not isinstance(ptr_ver, int) or ptr_ver != SCHEMA_VERSION:
            raise _integrity_error("current.json", "Unsupported or malformed current.json pointer.", phase=phase)
        manifest_rel, manifest_path, expected_sha = _resolve_current_pointer_manifest_path(
            self.run_dir,
            pointer,
            phase=phase,
        )
        manifest, actual_sha = read_json_strict(manifest_path, field=manifest_rel, phase=phase)
        if actual_sha != expected_sha:
            raise _integrity_error(
                manifest_rel,
                f"Committed manifest SHA-256 mismatch: got {actual_sha[:12]}, expected {expected_sha[:12]}.",
                phase=phase,
            )
        _disk_run_id, disk_rev, disk_run_status = _validate_current_pointer_and_manifest_header(
            pointer,
            manifest,
            manifest_rel=manifest_rel,
            expected_run_id=self.run_id,
            phase=phase,
        )
        validate_committed_manifest_semantics(manifest, phase=phase)
        confirmed_snap_commit_seq = validate_confirmed_snapshot_index(
            manifest.get("artifacts", {}).get("snapshots", []) if isinstance(manifest.get("artifacts"), Mapping) else [],
            num_commits=manifest["num_commits"],
            latest_commit_seq=manifest["latest_commit_seq"],
            phase=phase,
        )
        raw_ctrl = manifest.get("control_requests", [])
        if not isinstance(raw_ctrl, list):
            raise _integrity_error(manifest_rel, "Committed manifest control_requests must be a list.", phase=phase)
        validated_ctrl = [
            _validate_control_request_entry(
                entry,
                expected_run_id=self.run_id,
                field=f"{manifest_rel}.control_requests[{i}]",
                phase=phase,
                confirmed_snap_commit_seq=confirmed_snap_commit_seq,
            )
            for i, entry in enumerate(raw_ctrl)
        ]
        state = CommittedRevisionState(
            run_id=self.run_id,
            revision=disk_rev,
            manifest_relpath=manifest_rel,
            manifest_sha256=actual_sha,
            run_status=disk_run_status,
            is_terminal=(disk_run_status in TERMINAL_RUN_STATUSES),
        )
        return state, validated_ctrl, dict(manifest)

    def sync_committed_state_from_disk(self) -> CommittedRevisionState | None:
        """Reconcile owner in-memory commit state against verified on-disk ``current.json``."""
        disk_res = self._read_verified_disk_committed_manifest(phase="storage.publish")
        if disk_res is None:
            if self._revision > 0:
                raise _integrity_error(
                    "current.json",
                    "Committed current.json pointer is missing from disk.",
                    phase="storage.publish",
                )
            return None
        state, disk_ctrl, _manifest = disk_res
        if state.revision < self._revision:
            raise _integrity_error(
                "current.json",
                "On-disk current.json revision regressed behind committed owner revision.",
                phase="storage.publish",
            )
        if (
            state.revision == self._revision
            and self._last_manifest_sha256 is not None
            and state.manifest_sha256 != self._last_manifest_sha256
        ):
            raise _integrity_error(
                "current.json",
                "On-disk current.json manifest SHA-256 disagrees with committed owner revision.",
                phase="storage.publish",
            )
        if state.revision > self._revision or self._committed_run_status is None:
            self._revision = state.revision
            self._last_manifest_sha256 = state.manifest_sha256
            self._committed_manifest_relpath = state.manifest_relpath
            self._committed_run_status = state.run_status
            self._committed_control_requests = [dict(r) for r in disk_ctrl]
            if state.is_terminal:
                self._terminal_committed = True
        elif state.is_terminal:
            self._terminal_committed = True
        return state

    def inspect_authoritative_committed_state(
        self,
    ) -> tuple[CommittedRevisionState | None, Diagnostic | None]:
        """Exception-handler safe verification of authoritative on-disk committed state.

        Returns:
          - ``(CommittedRevisionState, None)`` when a verified revision exists on disk.
          - ``(None, None)`` when no revision has been committed to ``current.json`` yet.
          - ``(None, Diagnostic)`` when disk state cannot be verified (I/O or integrity error).
        """
        try:
            return self.sync_committed_state_from_disk(), None
        except HallucinationLabError as exc:
            return None, exc.diagnostic
        except OSError as exc:
            return None, Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="storage.publish",
                field="current.json",
                impact="Unable to verify committed run state on disk.",
                message=f"Failed to verify committed run state on disk ({type(exc).__name__}).",
            )

    def reconcile_staged_artifacts_to_committed(self) -> StagedArtifactsReconciliation:
        """Align in-memory staged artifact indices to the last verified committed revision on disk.

        Intended for abnormal-termination handling (e.g. failure/interruption between
        ``write_commit`` / ``write_opt_step`` / ``write_snapshot`` and ``publish_revision``):
        - Never deletes orphan artifacts already written to disk.
        - Never mutates any prior immutable revision or ``current.json``.
        - Never weakens committed-manifest validation or fakes success on unreadable disk state.
        """
        self._ensure_owner()
        disk_res = self._read_verified_disk_committed_manifest(phase="storage.reconcile")
        if disk_res is None:
            if self._revision > 0:
                raise _integrity_error(
                    "current.json",
                    "Committed current.json pointer is missing from disk.",
                    phase="storage.reconcile",
                )
            discarded_commits = tuple(sorted(self._commit_files.keys()))
            discarded_opts = tuple(sorted(self._opt_step_files.keys()))
            discarded_snaps = tuple(str(s.get("snapshot_id", "")) for s in self._snapshots)
            discarded_distos = tuple(sorted(self._distogram_files.keys()))
            self._commit_files = {}
            self._opt_step_files = {}
            self._snapshots = []
            self._distogram_files = {}
            self._distogram_content_digests = {}
            self._distogram_key_digests = {}
            return StagedArtifactsReconciliation(
                committed_revision=None,
                committed_run_status=None,
                latest_commit_seq=None,
                num_commits=0,
                num_opt_steps=0,
                discarded_commit_seqs=discarded_commits,
                discarded_opt_steps=discarded_opts,
                discarded_snapshot_ids=discarded_snaps,
                discarded_distogram_relpaths=discarded_distos,
            )

        state, disk_ctrl, manifest = disk_res
        if state.revision < self._revision:
            raise _integrity_error(
                "current.json",
                "On-disk current.json revision regressed behind committed owner revision.",
                phase="storage.reconcile",
            )
        if (
            state.revision == self._revision
            and self._last_manifest_sha256 is not None
            and state.manifest_sha256 != self._last_manifest_sha256
        ):
            raise _integrity_error(
                "current.json",
                "On-disk current.json manifest SHA-256 disagrees with committed owner revision.",
                phase="storage.reconcile",
            )
        if state.revision > self._revision or self._committed_run_status is None:
            self._revision = state.revision
            self._last_manifest_sha256 = state.manifest_sha256
            self._committed_manifest_relpath = state.manifest_relpath
            self._committed_run_status = state.run_status
            self._committed_control_requests = [dict(r) for r in disk_ctrl]
            if state.is_terminal:
                self._terminal_committed = True
        elif state.is_terminal:
            self._terminal_committed = True

        artifacts = manifest["artifacts"]
        committed_commits: dict[int, dict[str, Any]] = {
            int(c["commit_seq"]): _thaw_json_value(c, field="reconcile.commits")
            for c in artifacts["commits"]
        }
        committed_opts: dict[int, dict[str, Any]] = {
            int(o["source_step"]): _thaw_json_value(o, field="reconcile.opt_steps")
            for o in artifacts["opt_steps"]
        }
        committed_snaps: list[dict[str, Any]] = [
            _thaw_json_value(s, field="reconcile.snapshots")
            for s in artifacts["snapshots"]
        ]
        committed_snap_ids = {str(s["snapshot_id"]) for s in committed_snaps}
        committed_distos: dict[str, str] = {
            str(k): str(v) for k, v in artifacts["distograms"].items()
        }
        committed_static: dict[str, str] = {
            str(k): str(v) for k, v in artifacts["static_files"].items()
        }
        committed_events: list[dict[str, Any]] = [
            _thaw_json_value(ev, field="reconcile.events")
            for ev in manifest.get("events", [])
            if isinstance(ev, Mapping)
        ]

        discarded_commits = tuple(
            sorted(k for k in self._commit_files.keys() if k not in committed_commits)
        )
        discarded_opts = tuple(
            sorted(k for k in self._opt_step_files.keys() if k not in committed_opts)
        )
        discarded_snaps = tuple(
            str(s.get("snapshot_id", ""))
            for s in self._snapshots
            if str(s.get("snapshot_id", "")) not in committed_snap_ids
        )
        discarded_distos = tuple(
            sorted(k for k in self._distogram_files.keys() if k not in committed_distos)
        )

        self._commit_files = committed_commits
        self._opt_step_files = committed_opts
        self._snapshots = committed_snaps
        self._distogram_files = committed_distos
        self._distogram_content_digests = {
            k: v for k, v in self._distogram_content_digests.items() if k in committed_distos
        }
        self._distogram_key_digests = {
            k: v for k, v in self._distogram_key_digests.items() if k in committed_distos
        }
        self._static_files = committed_static
        self._events = committed_events

        latest_cseq = manifest.get("latest_commit_seq")
        return StagedArtifactsReconciliation(
            committed_revision=state.revision,
            committed_run_status=state.run_status,
            latest_commit_seq=None if latest_cseq is None else int(latest_cseq),
            num_commits=int(manifest["num_commits"]),
            num_opt_steps=int(manifest["num_opt_steps"]),
            discarded_commit_seqs=discarded_commits,
            discarded_opt_steps=discarded_opts,
            discarded_snapshot_ids=discarded_snaps,
            discarded_distogram_relpaths=discarded_distos,
        )

    def _max_existing_manifest_revision(self) -> int:
        rev_dir = self.run_dir / "revisions"
        max_rev = self._revision
        try:
            entries = list(rev_dir.iterdir())
        except OSError:
            return max_rev
        for entry in entries:
            name = entry.name
            if name.startswith("manifest_r") and name.endswith(".json"):
                num_part = name[len("manifest_r"):-len(".json")]
                if num_part.isdigit():
                    val = int(num_part)
                    if val > max_rev:
                        max_rev = val
        return max_rev

    def read_control_requests_unlocked(self) -> list[dict[str, Any]]:
        self.sync_committed_state_from_disk()
        req_path = self.run_dir / "control" / "requests.json"
        live_reqs: list[dict[str, Any]] = []
        if req_path.exists():
            live_reqs = _read_control_requests_file_strict(
                req_path,
                expected_run_id=self.run_id,
                field="control/requests.json",
                phase="storage.control",
            )
        return _merge_committed_and_live_control_requests(
            self._committed_control_requests,
            live_reqs,
            is_terminal=self._terminal_committed,
        )

    def write_control_requests_unlocked(self, requests_list: Sequence[Mapping[str, Any]]) -> str:
        self._ensure_owner()
        validated = [
            _validate_control_request_entry(
                r,
                expected_run_id=self.run_id,
                field=f"control.requests[{i}]",
                phase="storage.control",
            )
            for i, r in enumerate(requests_list)
        ]
        return atomic_write_json(
            self.run_dir / "control" / "requests.json",
            {"version": SCHEMA_VERSION, "run_id": self.run_id, "requests": validated},
            tmp_dir=self.tmp_dir,
            field="control.requests",
        )

    def append_event(self, kind: str, details: Mapping[str, Any] | None = None) -> None:
        self._events.append({
            "timestamp_utc": utc_now_iso(),
            "kind": kind,
            "details": _thaw_json_value(details or {}, field="event.details"),
        })

    def publish_revision(
        self,
        *,
        run_status: RunStatus,
        config_digest: str,
        input_digest: str,
        eval_protocol_digest: str,
        provenance: Mapping[str, Any],
        resumable: bool,
        non_resumable_reasons: Sequence[str],
        parent_ref: Mapping[str, Any] | None = None,
        latest_commit_seq: int | None = None,
        num_commits: int = 0,
        num_opt_steps: int = 0,
        final_result: dict[str, Any] | None = None,
        best_result: dict[str, Any] | None = None,
        results_status_note: str | None = None,
        stopped_early: bool | None = None,
        stop_reason: str | None = None,
        exportable: bool = False,
        elapsed_seconds: float = 0.0,
        diagnostic: Diagnostic | None = None,
        control_requests: Sequence[Mapping[str, Any]] | None = None,
        planned_total_steps: int | None = None,
    ) -> tuple[int, str]:
        """Publish an immutable RunRecord revision and atomically advance ``current.json``."""
        self._ensure_owner()
        self.sync_committed_state_from_disk()
        if self._terminal_committed:
            raise _contract_error(
                "run_status",
                "Cannot publish another revision after terminal status was committed.",
                phase="storage.publish",
            )
        next_rev = max(self._revision, self._max_existing_manifest_revision()) + 1
        manifest_rel = f"revisions/manifest_r{next_rev:06d}.json"
        raw_ctrl = (
            [
                _validate_control_request_entry(
                    r,
                    expected_run_id=self.run_id,
                    field=f"control_requests[{i}]",
                    phase="storage.publish",
                )
                for i, r in enumerate(control_requests)
            ]
            if control_requests is not None
            else self.read_control_requests_unlocked()
        )

        prev_resolved_by_id = {
            str(r["request_id"]): r
            for r in self._committed_control_requests
            if r.get("status") in _RESOLVED_CONTROL_STATUSES
        }
        valid_commit_bounds = (
            isinstance(num_commits, int)
            and not isinstance(num_commits, bool)
            and num_commits >= 0
            and (
                latest_commit_seq is None
                or (isinstance(latest_commit_seq, int) and not isinstance(latest_commit_seq, bool))
            )
        )
        confirmed_snap_commit_seq = (
            validate_confirmed_snapshot_index(
                self._snapshots,
                num_commits=num_commits,
                latest_commit_seq=latest_commit_seq,
                phase="storage.publish",
            )
            if valid_commit_bounds
            else {}
        )
        ctrl_by_id: dict[str, dict[str, Any]] = {}
        for entry in raw_ctrl:
            rec = dict(entry)
            rid = str(rec["request_id"])
            prev = prev_resolved_by_id.get(rid)
            if prev is not None:
                if (
                    rec.get("kind") != prev.get("kind")
                    or rec.get("status") != prev.get("status")
                    or rec.get("snapshot_id") != prev.get("snapshot_id")
                    or rec.get("commit_seq") != prev.get("commit_seq")
                ):
                    raise _integrity_error(
                        "control_requests",
                        f"Cannot regress or alter already-committed control request '{rid}'.",
                        phase="storage.publish",
                    )
            validate_done_checkpoint_snapshot_binding(
                rec,
                confirmed_snap_commit_seq=confirmed_snap_commit_seq,
                field="control_requests",
                phase="storage.publish",
            )
            if rec.get("status") == RequestStatus.DONE.value:
                rec["manifest_revision"] = next_rev if prev is None else prev.get("manifest_revision", next_rev)
            elif prev is None and rec.get("status") in _RESOLVED_CONTROL_STATUSES:
                rec["manifest_revision"] = next_rev
            ctrl_by_id[rid] = rec
        # Never drop a previously committed resolved control request from subsequent revisions
        for rid, prev in prev_resolved_by_id.items():
            if rid not in ctrl_by_id:
                ctrl_by_id[rid] = dict(prev)
        ctrl_list = sorted(
            ctrl_by_id.values(),
            key=lambda r: (str(r.get("created_at_utc", "")), str(r.get("request_id", ""))),
        )

        artifacts: dict[str, Any] = {
            "static_files": dict(sorted(self._static_files.items())),
            "commits": [
                self._commit_files[k] for k in sorted(self._commit_files.keys())
            ],
            "opt_steps": [
                self._opt_step_files[k] for k in sorted(self._opt_step_files.keys())
            ],
            "distograms": dict(sorted(self._distogram_files.items())),
            "snapshots": [dict(s) for s in self._snapshots],
        }

        effective_stopped_early: Any = (
            (run_status == RunStatus.STOPPED) if stopped_early is None else stopped_early
        )
        manifest_payload = {
            "version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "revision": next_rev,
            "previous_manifest_sha256": self._last_manifest_sha256,
            "published_at_utc": utc_now_iso(),
            "run_status": run_status.value,
            "is_terminal": run_status in TERMINAL_RUN_STATUSES,
            "stopped_early": effective_stopped_early,
            "stop_reason": stop_reason,
            "config_digest": config_digest,
            "input_digest": input_digest,
            "eval_protocol_digest": eval_protocol_digest,
            "resumable": bool(resumable),
            "non_resumable_reasons": list(non_resumable_reasons),
            "provenance": _thaw_json_value(provenance, field="provenance"),
            "parent_ref": None if parent_ref is None else _thaw_json_value(parent_ref, field="parent_ref"),
            "latest_commit_seq": latest_commit_seq,
            "num_commits": num_commits,
            "num_opt_steps": num_opt_steps,
            "final_result": None if final_result is None else _thaw_json_value(final_result, field="final_result"),
            "best_result": None if best_result is None else _thaw_json_value(best_result, field="best_result"),
            "results_status_note": results_status_note,
            "exportable": exportable,
            "elapsed_seconds": float(elapsed_seconds),
            "diagnostic": None if diagnostic is None else diagnostic_to_dict(diagnostic),
            "control_requests": ctrl_list,
            "events": list(self._events),
            "artifacts": artifacts,
        }
        if planned_total_steps is not None and (
            isinstance(planned_total_steps, bool)
            or not isinstance(planned_total_steps, int)
            or planned_total_steps < 0
        ):
            raise _integrity_error(
                "config/schedule_spec.json",
                f"Invalid planned_total_steps ({planned_total_steps!r}).",
                phase="storage.publish",
            )
        effective_planned_steps = planned_total_steps
        static_map = artifacts["static_files"]
        has_all_required_static = all(rel in static_map for rel in REQUIRED_STATIC_CONFIG_RELPATHS)
        require_static_now = (
            run_status in (RunStatus.COMPLETED, RunStatus.STOPPED, RunStatus.RUNNING)
            or exportable is True
            or (isinstance(num_commits, int) and not isinstance(num_commits, bool) and num_commits >= 1)
            or len(self._snapshots) > 0
            or next_rev >= 2
            or ("config/eval_protocol.json" in static_map)
        )
        if has_all_required_static:
            static_docs: dict[str, dict[str, Any]] = {}
            for req_rel in REQUIRED_STATIC_CONFIG_RELPATHS:
                req_sha = static_map[req_rel]
                doc_obj, actual_req_sha = read_json_strict(
                    self.run_dir / req_rel,
                    field=req_rel,
                    phase="storage.publish",
                )
                if actual_req_sha != req_sha or not isinstance(doc_obj, Mapping):
                    raise _integrity_error(
                        req_rel,
                        f"Static config file {req_rel} on disk disagrees with staged SHA-256.",
                        phase="storage.publish",
                    )
                static_docs[req_rel] = dict(doc_obj)
            _pub_ep, resolved_n = validate_static_config_docs(
                manifest=manifest_payload,
                resolved_config_doc=static_docs["config/resolved_config.json"],
                problem_spec_doc=static_docs["config/problem_spec.json"],
                schedule_spec_doc=static_docs["config/schedule_spec.json"],
                eval_protocol_doc=static_docs["config/eval_protocol.json"],
                phase="storage.publish",
            )
            if effective_planned_steps is not None and effective_planned_steps != resolved_n:
                raise _integrity_error(
                    "config/schedule_spec.json",
                    f"Supplied planned_total_steps ({effective_planned_steps}) disagrees with schedule_spec.json ({resolved_n}).",
                    phase="storage.publish",
                )
            effective_planned_steps = resolved_n
        validate_committed_manifest_semantics(
            manifest_payload,
            planned_total_steps=effective_planned_steps,
            require_static_config_index=require_static_now,
            phase="storage.publish",
        )
        if run_status == RunStatus.COMPLETED or (
            run_status == RunStatus.STOPPED and exportable is True
        ):
            verify_manifest_artifacts(
                self.run_dir,
                manifest_payload,
                phase="storage.publish",
            )
        manifest_sha = atomic_write_json(
            self.run_dir / manifest_rel,
            manifest_payload,
            tmp_dir=self.tmp_dir,
            field=manifest_rel,
            allow_overwrite=False,
        )
        pointer_payload = {
            "version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "revision": next_rev,
            "run_status": run_status.value,
            "manifest_relpath": manifest_rel,
            "manifest_sha256": manifest_sha,
            "updated_at_utc": manifest_payload["published_at_utc"],
        }
        commit_applied = False

        def _on_pointer_replaced(_ptr_sha: str) -> None:
            nonlocal commit_applied
            self._revision = next_rev
            self._last_manifest_sha256 = manifest_sha
            self._committed_manifest_relpath = manifest_rel
            self._committed_run_status = run_status
            self._committed_control_requests = [dict(r) for r in ctrl_list]
            if run_status in TERMINAL_RUN_STATUSES:
                self._terminal_committed = True
            commit_applied = True

        try:
            atomic_write_json(
                self.run_dir / "current.json",
                pointer_payload,
                tmp_dir=self.tmp_dir,
                field="current.json",
                on_replaced=_on_pointer_replaced,
            )
        except BaseException:
            if not commit_applied:
                try:
                    disk_state = self.sync_committed_state_from_disk()
                except (HallucinationLabError, OSError):
                    disk_state = None
                    disk_verified = False
                else:
                    disk_verified = True
                if (
                    disk_verified
                    and (
                        disk_state is None
                        or (disk_state.revision < next_rev and disk_state.manifest_relpath != manifest_rel)
                    )
                ):
                    with contextlib.suppress(OSError):
                        (self.run_dir / manifest_rel).unlink()
            raise
        if not commit_applied:
            _on_pointer_replaced("")
        return next_rev, manifest_sha


# ---------------------------------------------------------------------------
# External Read-Only Job Inspection & Control Submission
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class LoadedRunState:
    """Verified read-only snapshot of a job's committed manifest and live status."""

    run_dir: Path
    run_id: str
    revision: int
    manifest_sha256: str
    run_status: RunStatus
    is_terminal: bool
    liveness: Literal["alive", "ended", "lost", "unconfirmed"]
    owner_alive: bool | None
    manifest: Mapping[str, Any]
    control_requests: tuple[dict[str, Any], ...]


def load_run_state(
    run_dir: str | os.PathLike[str],
    *,
    verify_artifacts: bool = False,
    field: str = "run_dir",
) -> LoadedRunState:
    """Strictly read-only inspection and integrity verification of a job directory."""
    p = Path(run_dir)
    try:
        p.stat()
    except FileNotFoundError as exc:
        raise _read_error(field, "Job directory does not exist.", reason="missing", phase="storage.read") from exc
    except PermissionError as exc:
        raise _read_error(
            field,
            "Permission denied accessing job directory.",
            reason="permission",
            phase="storage.read",
        ) from exc
    except OSError as exc:
        raise _read_error(
            field,
            f"Cannot access job directory ({type(exc).__name__}).",
            reason="io_error",
            phase="storage.read",
        ) from exc
    if not p.is_dir():
        raise _read_error(field, "Job path is not a directory.", reason="not_a_directory", phase="storage.read")

    current_path = p / "current.json"
    if not current_path.exists():
        raise _integrity_error(
            "current.json",
            "No committed run manifest pointer (current.json) found; directory may hold only uncommitted or partial files.",
            phase="storage.integrity",
        )
    pointer, _ = read_json_strict(current_path, field="current.json", phase="storage.integrity")
    if not isinstance(pointer, Mapping):
        raise _integrity_error("current.json", "Unsupported or malformed current.json pointer.", phase="storage.integrity")
    ptr_ver = pointer.get("version")
    if isinstance(ptr_ver, (bool, Enum)) or not isinstance(ptr_ver, int) or ptr_ver != SCHEMA_VERSION:
        raise _integrity_error("current.json", "Unsupported or malformed current.json pointer.", phase="storage.integrity")
    manifest_rel, manifest_path, expected_sha = _resolve_current_pointer_manifest_path(
        p,
        pointer,
        phase="storage.integrity",
    )

    manifest, actual_sha = read_json_strict(manifest_path, field=manifest_rel, phase="storage.integrity")
    if actual_sha != expected_sha:
        raise _integrity_error(
            manifest_rel,
            f"Committed manifest SHA-256 mismatch: got {actual_sha[:12]}, expected {expected_sha[:12]}.",
            phase="storage.integrity",
        )
    run_id, revision, run_status = _validate_current_pointer_and_manifest_header(
        pointer,
        manifest,
        manifest_rel=manifest_rel,
        expected_run_id=None,
        phase="storage.integrity",
    )

    validate_committed_manifest_semantics(manifest, phase="storage.integrity")

    liveness, owner_alive = probe_owner_liveness(p, run_status)

    # Validate committed control_requests in manifest and bind DONE checkpoints to confirmed snapshots.
    confirmed_snap_commit_seq = validate_confirmed_snapshot_index(
        manifest.get("artifacts", {}).get("snapshots", []) if isinstance(manifest.get("artifacts"), Mapping) else [],
        num_commits=manifest["num_commits"],
        latest_commit_seq=manifest["latest_commit_seq"],
        phase="storage.integrity",
    )

    raw_manifest_ctrl = manifest.get("control_requests", [])
    if not isinstance(raw_manifest_ctrl, list):
        raise _integrity_error(manifest_rel, "Committed manifest control_requests must be a list.", phase="storage.integrity")

    ctrl_by_id: dict[str, dict[str, Any]] = {}
    for i, entry in enumerate(raw_manifest_ctrl):
        validated = _validate_control_request_entry(
            entry,
            expected_run_id=run_id,
            field=f"{manifest_rel}.control_requests[{i}]",
            phase="storage.integrity",
            confirmed_snap_commit_seq=confirmed_snap_commit_seq,
        )
        if validated["status"] == RequestStatus.DONE.value:
            mrev = validated.get("manifest_revision")
            if mrev is not None and (isinstance(mrev, bool) or not isinstance(mrev, int) or mrev > revision):
                raise _integrity_error(
                    f"{manifest_rel}.control_requests[{i}]",
                    "Committed DONE control request references a future manifest_revision.",
                    phase="storage.integrity",
                )
        ctrl_by_id[validated["request_id"]] = validated

    # Strictly validate live control/requests.json (version + run_id ALWAYS checked)
    # and merge via the shared authoritative rule (committed manifest wins; live only supplements ACCEPTED).
    ctrl_path = p / "control" / "requests.json"
    live_reqs: list[dict[str, Any]] = []
    if ctrl_path.exists():
        live_reqs = _read_control_requests_file_strict(
            ctrl_path,
            expected_run_id=run_id,
            field="control/requests.json",
            phase="storage.integrity",
        )
    ordered_ctrl = tuple(
        _merge_committed_and_live_control_requests(
            list(ctrl_by_id.values()),
            live_reqs,
            is_terminal=(run_status in TERMINAL_RUN_STATUSES),
        )
    )

    if verify_artifacts:
        _verify_manifest_artifacts(p, manifest)

    return LoadedRunState(
        run_dir=p.resolve(),
        run_id=run_id,
        revision=revision,
        manifest_sha256=actual_sha,
        run_status=run_status,
        is_terminal=run_status in TERMINAL_RUN_STATUSES,
        liveness=liveness,
        owner_alive=owner_alive,
        manifest=MappingProxyType(dict(manifest)),
        control_requests=ordered_ctrl,
    )


def _validate_safe_relpath(
    relpath: Any,
    *,
    field: str,
    phase: str,
) -> str:
    """Validate that ``relpath`` is an OS-encodable clean relative POSIX path before filesystem resolution."""
    return validate_safe_relative_posix_path(relpath, field=field, phase=phase)


def verify_confirmed_snapshot_files(
    run_dir: str | os.PathLike[str],
    manifest: Mapping[str, Any],
    snap_entry: Mapping[str, Any],
    *,
    expected_snap_path: Path | None = None,
    phase: str = "storage.integrity",
    verified_sha_by_rel: dict[str, str] | None = None,
) -> tuple[dict[str, Any], str, str]:
    """Strictly read-only, pure-stdlib recursive verification of one confirmed snapshot entry.

    Delegates all pure-contract snapshot metadata, ``integrity_digest``, required-file, safe-path,
    and canonical problem-blob checks to ``contracts.iter_snapshot_indexed_artifacts`` (shared with
    ``reports.verify_exportable_run``), then verifies actual on-disk containment and SHA-256 digests.
    Never imports NumPy/JAX and never mutates disk.
    Returns ``(snap_doc, expected_snap_rel, actual_snap_sha)``.
    """
    root_resolved = Path(run_dir).resolve()
    manifest_run_id = manifest.get("run_id") if isinstance(manifest, Mapping) else None
    if not isinstance(manifest_run_id, str) or not manifest_run_id.strip():
        raise _integrity_error("manifest.run_id", "Committed manifest is missing a valid run_id.", phase=phase)

    if not isinstance(snap_entry, Mapping):
        raise _integrity_error("snapshot", "Confirmed snapshot manifest entry must be a mapping.", phase=phase)

    snap_id = snap_entry.get("snapshot_id")
    if (
        not isinstance(snap_id, str)
        or not snap_id.strip()
        or "/" in snap_id
        or "\\" in snap_id
        or "\x00" in snap_id
        or snap_id in (".", "..")
    ):
        raise _integrity_error("snapshot.snapshot_id", "Confirmed snapshot entry has invalid snapshot_id.", phase=phase)

    expected_state_ref = _validate_safe_relpath(
        snap_entry.get("state_ref"),
        field="snapshot.state_ref",
        phase=phase,
    )
    if expected_state_ref != f"snapshots/{snap_id}":
        raise _integrity_error(
            "snapshot.state_ref",
            "Confirmed snapshot state_ref must equal 'snapshots/<snapshot_id>'.",
            phase=phase,
        )
    expected_snap_rel = _validate_safe_relpath(
        snap_entry.get("manifest_relpath"),
        field="snapshot.manifest_relpath",
        phase=phase,
    )
    if expected_snap_rel != f"{expected_state_ref}/snapshot.json":
        raise _integrity_error(
            "snapshot.manifest_relpath",
            "Confirmed snapshot manifest_relpath must equal '<state_ref>/snapshot.json'.",
            phase=phase,
        )
    expected_snap_sha = snap_entry.get("manifest_sha256")
    if not _is_valid_sha256_hex(expected_snap_sha):
        raise _integrity_error(
            "snapshot.manifest_relpath",
            "Confirmed snapshot entry lacks a valid 64-hex manifest_sha256 digest.",
            phase=phase,
        )

    state_dir_resolved = (root_resolved / expected_state_ref).resolve()
    if not state_dir_resolved.is_relative_to(root_resolved):
        raise _integrity_error("snapshot.state_ref", "Snapshot state_ref escapes job directory.", phase=phase)

    expected_snap_resolved = (root_resolved / expected_snap_rel).resolve()
    if not expected_snap_resolved.is_relative_to(root_resolved):
        raise _integrity_error(
            "snapshot.manifest_relpath",
            "Confirmed snapshot manifest_relpath escapes job directory.",
            phase=phase,
        )
    if expected_snap_resolved.name != "snapshot.json" or expected_snap_resolved.parent != state_dir_resolved:
        raise _integrity_error(
            expected_snap_rel,
            "Confirmed snapshot manifest path does not resolve to '<state_ref>/snapshot.json'.",
            phase=phase,
        )
    if expected_snap_path is not None and Path(expected_snap_path).resolve() != expected_snap_resolved:
        raise _integrity_error(
            expected_snap_rel,
            "Snapshot reference does not match the exact confirmed manifest_relpath in parent manifest.",
            phase=phase,
        )
    if not expected_snap_resolved.is_file():
        raise _integrity_error(
            expected_snap_rel,
            "Confirmed snapshot manifest file is missing from job directory.",
            phase=phase,
        )

    snap_doc, actual_snap_sha = read_json_strict(expected_snap_resolved, field=expected_snap_rel, phase=phase)
    if actual_snap_sha != str(expected_snap_sha):
        raise _integrity_error(
            expected_snap_rel,
            f"Snapshot manifest SHA-256 mismatch against committed manifest: {actual_snap_sha[:12]} != {str(expected_snap_sha)[:12]}.",
            phase=phase,
        )
    if verified_sha_by_rel is not None:
        prev_snap_sha = verified_sha_by_rel.get(expected_snap_rel)
        if prev_snap_sha is not None and prev_snap_sha != actual_snap_sha:
            raise _integrity_error(
                expected_snap_rel,
                "Snapshot manifest SHA-256 conflicts with committed manifest index.",
                phase=phase,
            )
        verified_sha_by_rel[expected_snap_rel] = actual_snap_sha

    # Single authoritative pure-contract rule (shared with reports.verify_exportable_run).
    indexed_files = iter_snapshot_indexed_artifacts(
        snap_doc,
        snap_entry=snap_entry,
        expected_run_id=manifest_run_id,
        phase=phase,
    )

    manifest_expected_sha_by_rel: dict[str, str] | None = None
    if verified_sha_by_rel is None and isinstance(manifest.get("artifacts"), Mapping):
        manifest_expected_sha_by_rel = {
            m_rel: m_sha
            for m_rel, m_sha, _m_lbl in iter_manifest_indexed_artifacts(manifest, phase=phase)
        }

    for v_rel, v_sha, _label in indexed_files:
        fpath = (root_resolved / v_rel).resolve()
        if not fpath.is_relative_to(root_resolved):
            raise _integrity_error("snapshot.file_hashes", "Snapshot file path escapes job directory.", phase=phase)
        if manifest_expected_sha_by_rel is not None:
            m_sha = manifest_expected_sha_by_rel.get(v_rel)
            if m_sha is not None and m_sha != v_sha:
                raise _integrity_error(
                    v_rel,
                    f"Snapshot artifact SHA-256 for {fpath.name} conflicts with committed manifest index.",
                    phase=phase,
                )
        if verified_sha_by_rel is not None and v_rel in verified_sha_by_rel:
            if verified_sha_by_rel[v_rel] != v_sha:
                raise _integrity_error(
                    v_rel,
                    f"Snapshot artifact SHA-256 for {fpath.name} conflicts with committed manifest/snapshot index.",
                    phase=phase,
                )
            continue
        act_sha = sha256_file(fpath, field=v_rel, phase=phase)
        if act_sha != v_sha:
            raise _integrity_error(
                v_rel,
                f"Snapshot artifact SHA-256 mismatch for {fpath.name}: got {act_sha[:12]}, expected {v_sha[:12]}.",
                phase=phase,
            )
        if verified_sha_by_rel is not None:
            verified_sha_by_rel[v_rel] = act_sha

    # Pure-stdlib semantic prefix verification for this snapshot [0..k] (ZERO files after k required!).
    snap_file_hashes = snap_doc["file_hashes"]
    snap_commit_seq = int(snap_doc["commit_seq"])
    snap_step_index = int(snap_doc["step_index"])

    snap_static_docs: dict[str, dict[str, Any]] = {}
    for req_rel in REQUIRED_STATIC_CONFIG_RELPATHS:
        s_doc_obj, s_act_sha = read_json_strict(
            root_resolved / req_rel,
            field=req_rel,
            phase=phase,
        )
        if s_act_sha != str(snap_file_hashes[req_rel]) or not isinstance(s_doc_obj, Mapping):
            raise _integrity_error(
                req_rel,
                f"Static config file {req_rel} disagrees with snapshot file_hashes.",
                phase=phase,
            )
        snap_static_docs[req_rel] = dict(s_doc_obj)

    snap_eval_protocol, snap_planned_total_steps = validate_static_config_docs(
        manifest=manifest,
        resolved_config_doc=snap_static_docs["config/resolved_config.json"],
        problem_spec_doc=snap_static_docs["config/problem_spec.json"],
        schedule_spec_doc=snap_static_docs["config/schedule_spec.json"],
        eval_protocol_doc=snap_static_docs["config/eval_protocol.json"],
        phase=phase,
    )
    if snap_eval_protocol.eval_protocol_digest != snap_doc.get("eval_protocol_digest"):
        raise _integrity_error(
            "eval_protocol_digest",
            "Parent eval_protocol.json disagrees with snapshot.json.",
            phase=phase,
        )
    if snap_commit_seq > snap_planned_total_steps:
        raise _integrity_error(
            "snapshot.commit_seq",
            f"Snapshot commit_seq ({snap_commit_seq}) exceeds planned schedule budget N ({snap_planned_total_steps}).",
            phase=phase,
        )
    sched_spec_dig = snap_static_docs["config/schedule_spec.json"].get("schedule_spec_digest")
    snap_compat = snap_doc.get("compatibility")
    if (
        isinstance(sched_spec_dig, str)
        and sched_spec_dig.strip()
        and isinstance(snap_compat, Mapping)
        and isinstance(snap_compat.get("schedule_spec_digest"), str)
        and snap_compat["schedule_spec_digest"].strip()
        and snap_compat["schedule_spec_digest"] != sched_spec_dig
    ):
        raise _integrity_error(
            "snapshot.compatibility",
            "Snapshot compatibility schedule_spec_digest disagrees with config/schedule_spec.json.",
            phase=phase,
        )

    snap_root_seed = int(snap_static_docs["config/problem_spec.json"]["root_seed"])
    if (
        isinstance(snap_compat, Mapping)
        and snap_compat.get("root_seed") is not None
        and (
            isinstance(snap_compat.get("root_seed"), bool)
            or not isinstance(snap_compat.get("root_seed"), int)
            or snap_compat["root_seed"] != snap_root_seed
        )
    ):
        raise _integrity_error(
            "snapshot.compatibility.root_seed",
            "Snapshot compatibility root_seed disagrees with config/problem_spec.json.",
            phase=phase,
        )

    hd_rel = f"{expected_state_ref}/hard_decision.json"
    hd_doc, hd_act_sha = read_json_strict(root_resolved / hd_rel, field=hd_rel, phase=phase)
    if hd_act_sha != str(snap_file_hashes[hd_rel]) or not isinstance(hd_doc, Mapping):
        raise _integrity_error(hd_rel, "Snapshot hard_decision.json is malformed or SHA mismatch.", phase=phase)
    verified_hd = reconstruct_hard_decision_strict(hd_doc, field=hd_rel, phase=phase)
    if verified_hd.step_index != snap_step_index:
        raise _integrity_error(
            f"{hd_rel}.step_index",
            f"Snapshot hard_decision.json step_index ({verified_hd.step_index}) disagrees with snapshot ({snap_step_index}).",
            phase=phase,
        )

    sched_rel = f"{expected_state_ref}/schedule_state.json"
    sched_doc, sched_act_sha = read_json_strict(root_resolved / sched_rel, field="schedule_state", phase=phase)
    if sched_act_sha != str(snap_file_hashes[sched_rel]) or not isinstance(sched_doc, Mapping):
        raise _integrity_error("schedule_state", "Snapshot schedule_state.json is malformed or SHA mismatch.", phase=phase)
    has_sched_extras = bool(snap_doc.get("schedule_arrays_relpath") or snap_doc.get("schedule_arrays_layout"))
    validate_persisted_schedule_state_strict(
        sched_doc,
        expected_step_index=snap_step_index,
        expected_total_steps=snap_planned_total_steps,
        expected_schedule_digest=verified_hd.schedule_digest,
        has_schedule_extra_arrays=has_sched_extras,
        field="schedule_state",
        phase=phase,
    )

    rng_rel = f"{expected_state_ref}/rng_state.json"
    rng_doc, rng_act_sha = read_json_strict(root_resolved / rng_rel, field="rng_state", phase=phase)
    if rng_act_sha != str(snap_file_hashes[rng_rel]) or not isinstance(rng_doc, Mapping):
        raise _integrity_error("rng_state", "Snapshot rng_state.json is malformed or SHA mismatch.", phase=phase)
    validate_persisted_rng_state_strict(
        rng_doc,
        expected_root_seed=snap_root_seed,
        expected_step_index=snap_step_index,
        expected_rep_key_digest=verified_hd.rng_key_digest,
        field="rng_state",
        phase=phase,
    )

    hist_rel = f"{expected_state_ref}/parent_history.json"
    hist_doc, hist_act_sha = read_json_strict(root_resolved / hist_rel, field="parent_history", phase=phase)
    if hist_act_sha != str(snap_file_hashes[hist_rel]) or not isinstance(hist_doc, Mapping):
        raise _integrity_error("parent_history", "Snapshot parent_history.json is malformed or SHA mismatch.", phase=phase)
    hist_ver = hist_doc.get("version")
    if isinstance(hist_ver, bool) or not isinstance(hist_ver, int) or hist_ver != SCHEMA_VERSION:
        raise _integrity_error("parent_history", "Snapshot parent_history.json has invalid version.", phase=phase)
    hist_cseq = hist_doc.get("commit_seq")
    if isinstance(hist_cseq, bool) or not isinstance(hist_cseq, int) or hist_cseq != snap_commit_seq:
        raise _integrity_error(
            "parent_history",
            "Snapshot parent_history.json commit_seq disagrees with snapshot.json.",
            phase=phase,
        )
    ph_commits_raw = hist_doc.get("commits")
    if not isinstance(ph_commits_raw, list) or not ph_commits_raw:
        raise _integrity_error("parent_history", "Snapshot parent_history.json has empty or missing commits.", phase=phase)
    if not isinstance(hist_doc.get("final_eval"), Mapping) or not isinstance(hist_doc.get("best_eval"), Mapping):
        raise _integrity_error(
            "parent_history",
            "Snapshot parent_history.json is missing valid final_eval or best_eval mapping.",
            phase=phase,
        )

    snap_disk_commits: list[dict[str, Any]] = []
    snap_commit_fields: list[str] = []
    for c_seq in range(snap_commit_seq + 1):
        c_rel = f"commits/commit_{c_seq:06d}.json"
        c_doc, c_act_sha = read_json_strict(root_resolved / c_rel, field=c_rel, phase=phase)
        if c_act_sha != str(snap_file_hashes[c_rel]) or not isinstance(c_doc, Mapping):
            raise _integrity_error(c_rel, f"Parent commit {c_rel} disagrees with snapshot file_hashes.", phase=phase)
        snap_disk_commits.append(dict(c_doc))
        snap_commit_fields.append(c_rel)

    snap_disk_opt_steps: list[dict[str, Any]] = []
    snap_opt_fields: list[str] = []
    for s_idx in range(snap_step_index):
        o_rel = f"opt_steps/step_{s_idx:06d}.json"
        o_doc, o_act_sha = read_json_strict(root_resolved / o_rel, field=o_rel, phase=phase)
        if o_act_sha != str(snap_file_hashes[o_rel]) or not isinstance(o_doc, Mapping):
            raise _integrity_error(o_rel, f"Parent opt_step {o_rel} disagrees with snapshot file_hashes.", phase=phase)
        snap_disk_opt_steps.append(dict(o_doc))
        snap_opt_fields.append(o_rel)

    snap_problem_state_ids = sorted(
        str(st["state_id"]) for st in snap_static_docs["config/problem_spec.json"]["states"]
    )
    snap_evals, _snap_auth_final, _snap_auth_best = validate_commit_and_opt_prefix(
        commit_docs=snap_disk_commits,
        opt_step_docs=snap_disk_opt_steps,
        eval_protocol=snap_eval_protocol,
        expected_last_commit_seq=snap_commit_seq,
        require_opt_steps=True,
        expected_state_ids=snap_problem_state_ids,
        expected_final_doc=hist_doc["final_eval"],
        expected_best_doc=hist_doc["best_eval"],
        parent_history_docs=ph_commits_raw,
        commit_fields=snap_commit_fields,
        opt_step_fields=snap_opt_fields,
        phase=phase,
    )
    _verify_evals_distogram_bindings(
        root_resolved,
        snap_evals,
        problem_state_ids=snap_problem_state_ids,
        indexed_hashes=snap_file_hashes,
        verified_sha_by_rel=verified_sha_by_rel,
        phase=phase,
    )

    return dict(snap_doc), expected_snap_rel, actual_snap_sha


def verify_all_confirmed_snapshots(
    run_dir: str | os.PathLike[str],
    manifest: Mapping[str, Any],
    *,
    phase: str = "storage.integrity",
    verified_sha_by_rel: dict[str, str] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Strictly read-only, pure-stdlib recursive verification of every confirmed snapshot in ``manifest``."""
    artifacts = manifest.get("artifacts") if isinstance(manifest, Mapping) else None
    if not isinstance(artifacts, Mapping):
        raise _integrity_error("artifacts", "Manifest missing artifacts index.", phase=phase)
    snapshots = artifacts.get("snapshots")
    if not isinstance(snapshots, (list, tuple)):
        raise _integrity_error("artifacts.snapshots", "Manifest has malformed snapshots index.", phase=phase)

    shared_verified = verified_sha_by_rel if verified_sha_by_rel is not None else {}
    seen_ids: set[str] = set()
    docs: list[dict[str, Any]] = []
    for i, snap_entry in enumerate(snapshots):
        if not isinstance(snap_entry, Mapping):
            raise _integrity_error(
                f"artifacts.snapshots[{i}]",
                "Confirmed snapshot entry must be a mapping.",
                phase=phase,
            )
        sid = snap_entry.get("snapshot_id")
        if isinstance(sid, str) and sid in seen_ids:
            raise _integrity_error(
                "artifacts.snapshots",
                f"Manifest contains duplicate confirmed snapshot_id '{sid}'.",
                phase=phase,
            )
        snap_doc, _rel, _sha = verify_confirmed_snapshot_files(
            run_dir,
            manifest,
            snap_entry,
            phase=phase,
            verified_sha_by_rel=shared_verified,
        )
        seen_ids.add(str(snap_doc["snapshot_id"]))
        docs.append(snap_doc)
    return tuple(docs)


def verify_manifest_artifacts(
    run_dir: str | os.PathLike[str],
    manifest: Mapping[str, Any],
    *,
    phase: str = "storage.integrity",
) -> dict[str, str]:
    """Verify SHA-256 of every manifest-indexed artifact AND recursively every confirmed snapshot internal file.

    Strictly read-only and pure stdlib (zero NumPy/JAX imports). Shared source of truth across
    ``load_run_state(verify_artifacts=True)``, ``submit_control_request``, and public ``api`` checks.
    """
    root_resolved = Path(run_dir).resolve()
    verified_sha_by_rel: dict[str, str] = {}
    for relpath, expected_sha, label in iter_manifest_indexed_artifacts(
        manifest,
        phase=phase,
    ):
        prev = verified_sha_by_rel.get(relpath)
        if prev is not None:
            if prev != expected_sha:
                raise _integrity_error(
                    label,
                    f"Conflicting SHA-256 digests recorded for {label}.",
                    phase=phase,
                )
            continue
        fpath = (root_resolved / relpath).resolve()
        if not fpath.is_relative_to(root_resolved):
            raise _integrity_error(label, f"Artifact path '{label}' escapes job directory.", phase=phase)
        actual = sha256_file(fpath, field=label, phase=phase)
        if actual != expected_sha:
            raise _integrity_error(
                label,
                f"Artifact SHA-256 mismatch for {fpath.name}: got {actual[:12]}, expected {expected_sha[:12]}.",
                phase=phase,
            )
        verified_sha_by_rel[relpath] = actual

    verify_all_confirmed_snapshots(
        root_resolved,
        manifest,
        phase=phase,
        verified_sha_by_rel=verified_sha_by_rel,
    )

    run_status = validate_committed_manifest_semantics(manifest, phase=phase)
    artifacts = manifest["artifacts"]
    static_files = artifacts["static_files"]
    commits_idx = artifacts["commits"]
    opt_steps_idx = artifacts["opt_steps"]
    distograms_idx = artifacts["distograms"]
    snapshots_idx = artifacts["snapshots"]
    rev = int(manifest["revision"])
    num_commits = int(manifest["num_commits"])
    num_opt_steps = int(manifest["num_opt_steps"])

    must_verify_static = (
        run_status in (RunStatus.COMPLETED, RunStatus.STOPPED, RunStatus.RUNNING)
        or num_commits >= 1
        or len(snapshots_idx) > 0
        or rev >= 2
        or ("config/eval_protocol.json" in static_files)
    )
    if must_verify_static:
        static_docs: dict[str, dict[str, Any]] = {}
        for req_rel in REQUIRED_STATIC_CONFIG_RELPATHS:
            req_sha = static_files.get(req_rel)
            if not _is_valid_sha256_hex(req_sha):
                raise _integrity_error(
                    "artifacts.static_files",
                    f"Manifest artifacts.static_files is missing valid SHA-256 for required {req_rel}.",
                    phase=phase,
                )
            doc_obj, act_sha = read_json_strict(root_resolved / req_rel, field=req_rel, phase=phase)
            if act_sha != req_sha or not isinstance(doc_obj, Mapping):
                raise _integrity_error(
                    req_rel,
                    f"Static config file {req_rel} disagrees with manifest SHA-256.",
                    phase=phase,
                )
            static_docs[req_rel] = dict(doc_obj)

        eval_protocol, planned_total_steps = validate_static_config_docs(
            manifest=manifest,
            resolved_config_doc=static_docs["config/resolved_config.json"],
            problem_spec_doc=static_docs["config/problem_spec.json"],
            schedule_spec_doc=static_docs["config/schedule_spec.json"],
            eval_protocol_doc=static_docs["config/eval_protocol.json"],
            phase=phase,
        )
        validate_committed_manifest_semantics(
            manifest,
            planned_total_steps=planned_total_steps,
            require_static_config_index=True,
            phase=phase,
        )

        if num_commits >= 1:
            problem_state_ids = sorted(
                str(st["state_id"]) for st in static_docs["config/problem_spec.json"]["states"]
            )
            disk_commits: list[dict[str, Any]] = []
            commit_fields: list[str] = []
            for seq, c_entry in enumerate(commits_idx):
                c_rel = str(c_entry["relpath"])
                c_sha = str(c_entry["sha256"])
                c_doc, c_act = read_json_strict(root_resolved / c_rel, field=c_rel, phase=phase)
                if c_act != c_sha or not isinstance(c_doc, Mapping):
                    raise _integrity_error(c_rel, f"Commit file {c_rel} disagrees with manifest SHA-256.", phase=phase)
                validate_commit_index_entry_against_doc(
                    c_entry,
                    c_doc,
                    expected_seq=seq,
                    field_prefix=f"artifacts.commits[{seq}]",
                    phase=phase,
                )
                disk_commits.append(dict(c_doc))
                commit_fields.append(c_rel)

            disk_opt_steps: list[dict[str, Any]] = []
            opt_fields: list[str] = []
            for idx, o_entry in enumerate(opt_steps_idx):
                o_rel = str(o_entry["relpath"])
                o_sha = str(o_entry["sha256"])
                o_doc, o_act = read_json_strict(root_resolved / o_rel, field=o_rel, phase=phase)
                if o_act != o_sha or not isinstance(o_doc, Mapping):
                    raise _integrity_error(o_rel, f"Optimization step file {o_rel} disagrees with manifest SHA-256.", phase=phase)
                disk_opt_steps.append(dict(o_doc))
                opt_fields.append(o_rel)

            final_res = manifest.get("final_result")
            best_res = manifest.get("best_result")
            requires_complete = (run_status == RunStatus.COMPLETED) or (
                run_status == RunStatus.STOPPED and manifest.get("exportable") is True
            )
            commit_evals, auth_final, auth_best = validate_commit_and_opt_prefix(
                commit_docs=disk_commits,
                opt_step_docs=disk_opt_steps,
                eval_protocol=eval_protocol,
                expected_last_commit_seq=num_commits - 1,
                require_opt_steps=requires_complete,
                expected_state_ids=problem_state_ids,
                expected_final_doc=(
                    final_res["candidate_eval"] if isinstance(final_res, Mapping) else None
                ),
                expected_best_doc=(
                    best_res["candidate_eval"] if isinstance(best_res, Mapping) else None
                ),
                commit_fields=commit_fields,
                opt_step_fields=opt_fields,
                phase=phase,
            )
            for role_name, role_res, auth_ev in (
                ("final_result", final_res, auth_final),
                ("best_result", best_res, auth_best),
            ):
                if isinstance(role_res, Mapping):
                    if int(role_res["commit_seq"]) != auth_ev.commit_seq:
                        raise _integrity_error(
                            f"{role_name}.commit_seq",
                            f"Manifest {role_name}.commit_seq ({role_res['commit_seq']}) disagrees with authoritative selection ({auth_ev.commit_seq}).",
                            phase=phase,
                        )
                    if role_res.get("comparability_scope") != eval_protocol.comparability_scope:
                        raise _integrity_error(
                            f"{role_name}.comparability_scope",
                            f"Manifest {role_name}.comparability_scope disagrees with EvalProtocol.",
                            phase=phase,
                        )

            _verify_evals_distogram_bindings(
                root_resolved,
                commit_evals,
                problem_state_ids=problem_state_ids,
                indexed_hashes=distograms_idx,
                verified_sha_by_rel=verified_sha_by_rel,
                phase=phase,
            )

    return verified_sha_by_rel


def load_and_verify_opt_steps_prefix(
    run_dir: str | os.PathLike[str],
    manifest: Mapping[str, Any] | None,
    *,
    step_index: int,
    file_hashes: Mapping[str, str] | None = None,
    phase: str = "storage.resume",
) -> tuple[tuple[int, dict[str, Any]], ...]:
    """Strictly read-only loader & validator for contiguous ``opt_steps/step_000000..step_{k-1}.json``.

    Shared by ``runtime.py`` (resume preflight & copy) and ``storage.py`` using the exact same
    ``contracts.validate_opt_step_record`` rule as ``reports.py``.
    When ``file_hashes`` (from verified ``snapshot.json``) is supplied, verifies strictly against
    ``file_hashes`` without requiring parent records after ``step_index - 1`` to exist on disk.
    """
    if isinstance(step_index, bool) or not isinstance(step_index, int) or step_index < 0:
        raise _integrity_error(
            "opt_steps",
            f"Invalid requested opt_steps prefix length ({step_index!r}).",
            phase=phase,
        )
    if step_index == 0:
        return ()

    root_resolved = Path(run_dir).resolve()
    manifest_opt_by_step: dict[int, Mapping[str, Any]] = {}
    if isinstance(manifest, Mapping):
        artifacts = manifest.get("artifacts")
        if isinstance(artifacts, Mapping):
            raw_opt = artifacts.get("opt_steps")
            if raw_opt is not None:
                if not isinstance(raw_opt, (list, tuple)):
                    raise _integrity_error(
                        "artifacts.opt_steps",
                        "Parent manifest artifacts.opt_steps must be a list.",
                        phase=phase,
                    )
                for idx, entry in enumerate(raw_opt):
                    if not isinstance(entry, Mapping):
                        if file_hashes is None or idx < step_index:
                            raise _integrity_error(
                                f"artifacts.opt_steps[{idx}]",
                                "Malformed opt_steps entry in parent manifest.",
                                phase=phase,
                            )
                        continue
                    s_val = entry.get("source_step")
                    if isinstance(s_val, bool) or not isinstance(s_val, int) or s_val != idx:
                        if file_hashes is None or idx < step_index:
                            raise _integrity_error(
                                f"artifacts.opt_steps[{idx}].source_step",
                                f"Parent manifest opt_steps[{idx}] source_step ({s_val!r}) must equal {idx}.",
                                phase=phase,
                            )
                        continue
                    if "commit_seq" in entry:
                        c_val = entry.get("commit_seq")
                        if isinstance(c_val, bool) or not isinstance(c_val, int) or c_val != idx + 1:
                            if file_hashes is None or idx < step_index:
                                raise _integrity_error(
                                    f"artifacts.opt_steps[{idx}].commit_seq",
                                    f"Parent manifest opt_steps[{idx}] commit_seq ({c_val!r}) must equal {idx + 1}.",
                                    phase=phase,
                                )
                    manifest_opt_by_step[idx] = entry

    seen_rels: set[str] = set()
    verified: list[tuple[int, dict[str, Any]]] = []
    for s_idx in range(step_index):
        canonical_rel = f"opt_steps/step_{s_idx:06d}.json"
        if file_hashes is not None:
            exp_sha = file_hashes.get(canonical_rel)
            if not _is_valid_sha256_hex(exp_sha):
                raise _integrity_error(
                    canonical_rel,
                    f"Snapshot file_hashes is missing valid SHA-256 for required {canonical_rel}.",
                    phase=phase,
                )
            rel = canonical_rel
            m_entry = manifest_opt_by_step.get(s_idx)
            if m_entry is not None:
                m_rel = m_entry.get("relpath")
                m_sha = m_entry.get("sha256")
                if m_rel != rel or not _is_valid_sha256_hex(m_sha) or str(m_sha) != str(exp_sha):
                    raise _integrity_error(
                        canonical_rel,
                        f"Parent manifest opt_steps[{s_idx}] disagrees with snapshot file_hashes.",
                        phase=phase,
                    )
        else:
            m_entry = manifest_opt_by_step.get(s_idx)
            if m_entry is None:
                raise _integrity_error(
                    canonical_rel,
                    f"Parent manifest is missing required opt_step record {s_idx} (needed for prefix [0..{step_index - 1}]).",
                    phase=phase,
                )
            rel = _validate_safe_relpath(
                m_entry.get("relpath"),
                field=f"artifacts.opt_steps[{s_idx}].relpath",
                phase=phase,
            )
            exp_sha = m_entry.get("sha256")
            if not _is_valid_sha256_hex(exp_sha):
                raise _integrity_error(
                    rel,
                    f"Parent manifest opt_steps[{s_idx}] is missing valid SHA-256 digest.",
                    phase=phase,
                )

        if rel in seen_rels:
            raise _integrity_error(rel, f"Duplicate opt_step relpath {rel}.", phase=phase)
        seen_rels.add(rel)

        fpath = (root_resolved / rel).resolve()
        if not fpath.is_relative_to(root_resolved):
            raise _integrity_error(rel, f"Parent opt_step path '{rel}' escapes parent job directory.", phase=phase)
        step_obj, actual_sha = read_json_strict(fpath, field=rel, phase=phase)
        if actual_sha != str(exp_sha):
            raise _integrity_error(
                rel,
                f"Parent opt_step {fpath.name} SHA-256 mismatch: got {actual_sha[:12]}, expected {str(exp_sha)[:12]}.",
                phase=phase,
            )
        validated = validate_opt_step_record(
            step_obj,
            expected_source_step=s_idx,
            field=rel,
            phase=phase,
        )
        verified.append((s_idx, validated))

    return tuple(verified)


def _verify_manifest_artifacts(run_dir: Path, manifest: Mapping[str, Any]) -> None:
    """Backward-compatible wrapper delegating to ``verify_manifest_artifacts``."""
    verify_manifest_artifacts(run_dir, manifest, phase="storage.integrity")


def submit_control_request(
    run_dir: str | os.PathLike[str],
    kind: Literal["checkpoint", "stop"],
) -> dict[str, Any]:
    """Atomically enqueue or deduplicate a ``checkpoint`` or ``stop`` control request (M1 §3).

    Linearized via ``control/.control.lock`` with the owner's terminal commit.
    Preserves M1 §5 CONTRACT > INTEGRITY precedence and verifies all manifest + confirmed
    snapshot artifacts before claiming terminal DONE or accepting a new control request.
    """
    # Step 1: Read-only existence/readability & manifest verification BEFORE touching lock.
    pre_state = load_run_state(run_dir, verify_artifacts=False, field="run_dir")
    p = pre_state.run_dir

    # Fast path for already-terminal jobs (strictly read-only, zero lock mutation!)
    if pre_state.is_terminal:
        if kind == "stop":
            verify_manifest_artifacts(p, pre_state.manifest, phase="control.stop")
            return {
                "run_id": pre_state.run_id,
                "run_dir": str(p),
                "run_status": pre_state.run_status,
                "already_terminal": True,
                "control_request_id": None,
                "control_kind": "stop",
                "control_status": RequestStatus.DONE,
                "deduplicated": False,
                "reason": f"Run already ended with status {pre_state.run_status.value}.",
            }
        raise _contract_error(
            "run_status",
            f"Cannot request checkpoint on non-running job (status={pre_state.run_status.value}).",
            phase="control.checkpoint",
        )

    lock_path = p / "control" / ".control.lock"
    try:
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:
        raise _dest_error("control", f"Cannot acquire control lock ({type(exc).__name__}).") from exc

    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        # Re-read under lock to eliminate TOCTOU with owner terminal publish!
        state = load_run_state(p, verify_artifacts=False, field="run_dir")
        if state.is_terminal:
            if kind == "stop":
                verify_manifest_artifacts(p, state.manifest, phase="control.stop")
                return {
                    "run_id": state.run_id,
                    "run_dir": str(p),
                    "run_status": state.run_status,
                    "already_terminal": True,
                    "control_request_id": None,
                    "control_kind": "stop",
                    "control_status": RequestStatus.DONE,
                    "deduplicated": False,
                    "reason": f"Run already ended with status {state.run_status.value}.",
                }
            raise _contract_error(
                "run_status",
                f"Cannot request checkpoint on non-running job (status={state.run_status.value}).",
                phase="control.checkpoint",
            )

        if state.liveness != "alive":
            raise _contract_error(
                "run_status",
                f"Run owner is not active (liveness={state.liveness}); cannot accept {kind} request on lost/unconfirmed job.",
                phase=f"control.{kind}",
            )

        if kind == "checkpoint" and not bool(state.manifest.get("resumable", False)):
            reasons = state.manifest.get("non_resumable_reasons", [])
            raise _contract_error(
                "checkpoint",
                f"Cannot create restorable snapshot for non-resumable run ({len(reasons)} reason(s)).",
                phase="control.checkpoint",
            )

        verify_manifest_artifacts(p, state.manifest, phase=f"control.{kind}")

        req_path = p / "control" / "requests.json"
        # state.control_requests already validated control/requests.json (version+run_id)
        # and merged committed manifest resolutions over any stale live entries.
        reqs = [dict(r) for r in state.control_requests]

        # Idempotent duplicate reuse for pending ACCEPTED request of same kind
        for existing in reqs:
            if existing.get("kind") == kind and existing.get("status") == RequestStatus.ACCEPTED.value:
                return {
                    "run_id": state.run_id,
                    "run_dir": str(p),
                    "run_status": state.run_status,
                    "already_terminal": False,
                    "control_request_id": str(existing["request_id"]),
                    "control_kind": kind,
                    "control_status": RequestStatus.ACCEPTED,
                    "deduplicated": True,
                    "reason": None,
                }

        now = utc_now_iso()
        req_id = new_id("ctl")
        new_rec = ControlRequestRecord(
            request_id=req_id,
            kind=kind,
            status=RequestStatus.ACCEPTED,
            created_at_utc=now,
            updated_at_utc=now,
        )
        reqs.append(new_rec.to_mapping())
        atomic_write_json(
            req_path,
            {"version": SCHEMA_VERSION, "run_id": state.run_id, "requests": reqs},
            tmp_dir=p / ".tmp",
            field="control/requests.json",
        )
        return {
            "run_id": state.run_id,
            "run_dir": str(p),
            "run_status": state.run_status,
            "already_terminal": False,
            "control_request_id": req_id,
            "control_kind": kind,
            "control_status": RequestStatus.ACCEPTED,
            "deduplicated": False,
            "reason": None,
        }
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# ---------------------------------------------------------------------------
# Read-Only Verified Snapshot Loader (for check(resume) and resume())
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class LoadedSnapshotBundle:
    """Fully verified read-only snapshot bundle loaded from a parent job directory."""

    parent_run_dir: Path
    parent_state: LoadedRunState
    snapshot_id: str
    snapshot_manifest_relpath: str
    snapshot_manifest_sha256: str
    snapshot_doc: Mapping[str, Any]
    resolved_config_doc: Mapping[str, Any]
    problem_spec_doc: Mapping[str, Any]
    schedule_spec_doc: Mapping[str, Any]
    eval_protocol: EvalProtocol
    design_vars_arrays: Mapping[str, Any]
    design_vars_meta: Mapping[str, Mapping[str, Any]]
    optimizer_state_host: Mapping[str, Any]
    schedule_state_host: Mapping[str, Any]
    schedule_extra_arrays: Mapping[str, Any]
    rng_state: Mapping[str, Any]
    hard_decision: HardDecision
    parent_history: tuple[CandidateEval, ...]
    snapshot_final_eval: CandidateEval
    snapshot_best_eval: CandidateEval
    problem_blob_hashes: Mapping[str, str] = dataclasses.field(
        default_factory=lambda: MappingProxyType({})
    )


def resolve_snapshot_location(
    *,
    snapshot_ref: str | os.PathLike[str] | None = None,
    run_dir: str | os.PathLike[str] | None = None,
    snapshot_id: str | None = None,
) -> tuple[Path, Path, str]:
    """Resolve ``(parent_run_dir, snapshot_json_path, snapshot_id)`` with strict READ classification."""
    if snapshot_ref is not None:
        ref_path = Path(snapshot_ref)
        try:
            ref_path.stat()
        except FileNotFoundError as exc:
            raise _read_error("snapshot_ref", "Snapshot reference does not exist.", reason="missing") from exc
        except PermissionError as exc:
            raise _read_error("snapshot_ref", "Permission denied accessing snapshot reference.", reason="permission") from exc
        except OSError as exc:
            raise _read_error(
                "snapshot_ref",
                f"Cannot access snapshot reference ({type(exc).__name__}).",
                reason="io_error",
            ) from exc

        if ref_path.is_dir():
            snap_dir = ref_path.resolve()
            snap_json = snap_dir / "snapshot.json"
            if not snap_json.is_file():
                raise _integrity_error("snapshot_ref", "Snapshot directory is missing confirmed snapshot.json.")
        else:
            if ref_path.name != "snapshot.json":
                raise _integrity_error(
                    "snapshot_ref",
                    "Snapshot file reference must point to the confirmed snapshot.json manifest.",
                    phase="storage.resume",
                )
            snap_json = ref_path.resolve()
            snap_dir = snap_json.parent
        # Expected layout: <parent_run_dir>/snapshots/<snap_id>/snapshot.json
        if snap_dir.parent.name != "snapshots":
            raise _integrity_error("snapshot_ref", "Snapshot is not inside a valid job snapshots/ directory.")
        parent_run_dir = snap_dir.parent.parent
        return parent_run_dir, snap_json, snap_dir.name

    assert run_dir is not None and snapshot_id is not None
    _snap_id_str, _snap_id_err = validate_path_value(snapshot_id)
    if (
        not isinstance(snapshot_id, str)
        or _snap_id_err is not None
        or "/" in snapshot_id
        or "\\" in snapshot_id
        or snapshot_id in (".", "..")
    ):
        raise _integrity_error("snapshot_id", "Invalid snapshot_id format.", phase="storage.resume")
    parent_p = Path(run_dir)
    try:
        parent_p.stat()
    except FileNotFoundError as exc:
        raise _read_error("run_dir", "Parent job directory does not exist.", reason="missing") from exc
    except PermissionError as exc:
        raise _read_error("run_dir", "Permission denied accessing parent job directory.", reason="permission") from exc
    except OSError as exc:
        raise _read_error("run_dir", f"Cannot access parent job directory ({type(exc).__name__}).", reason="io_error") from exc
    if not parent_p.is_dir():
        raise _read_error("run_dir", "Parent run_dir is not a directory.", reason="not_a_directory")
    parent_resolved = parent_p.resolve()
    snap_json = (parent_resolved / "snapshots" / snapshot_id / "snapshot.json").resolve()
    if not snap_json.is_relative_to(parent_resolved / "snapshots"):
        raise _integrity_error("snapshot_id", "snapshot_id escapes snapshots/ directory.", phase="storage.resume")
    if not snap_json.is_file():
        raise _read_error("snapshot_id", "Requested snapshot not found in parent job.", reason="missing")
    return parent_resolved, snap_json, snapshot_id


def load_and_verify_snapshot(
    *,
    snapshot_ref: str | os.PathLike[str] | None = None,
    run_dir: str | os.PathLike[str] | None = None,
    snapshot_id: str | None = None,
) -> LoadedSnapshotBundle:
    """Strictly read-only full verification & loading of a confirmed parent Snapshot."""
    parent_run_dir, snap_json_path, snap_id = resolve_snapshot_location(
        snapshot_ref=snapshot_ref,
        run_dir=run_dir,
        snapshot_id=snapshot_id,
    )
    parent_resolved = parent_run_dir.resolve()

    # 1. Verify parent committed manifest exists & is intact (never trust unconfirmed snapshot dirs!).
    parent_state = load_run_state(parent_run_dir, verify_artifacts=False, field="parent_run_dir")
    confirmed_snaps = parent_state.manifest.get("artifacts", {}).get("snapshots", [])
    if not isinstance(confirmed_snaps, list):
        raise _integrity_error("snapshots", "Parent manifest has malformed snapshots index.", phase="storage.resume")
    matching = [s for s in confirmed_snaps if isinstance(s, Mapping) and s.get("snapshot_id") == snap_id]
    if not matching:
        raise _integrity_error(
            "snapshot",
            f"Snapshot '{snap_id}' is NOT confirmed in parent job's committed manifest (unconfirmed snapshots cannot be resumed).",
            phase="storage.resume",
        )
    if len(matching) != 1:
        raise _integrity_error(
            "snapshot",
            f"Parent manifest contains duplicate snapshot entries for '{snap_id}'.",
            phase="storage.resume",
        )
    snap_entry = matching[0]

    # 2-3. Delegate exact path binding, snapshot.json schema/integrity_digest, required_rels,
    #      and recursive file_hashes disk SHA-256 verification to the shared single source of truth.
    snap_doc, expected_snap_rel, actual_snap_sha = verify_confirmed_snapshot_files(
        parent_resolved,
        parent_state.manifest,
        snap_entry,
        expected_snap_path=snap_json_path,
        phase="storage.resume",
    )
    file_hashes = snap_doc["file_hashes"]
    state_ref = str(snap_doc["state_ref"])

    # 4. Load & validate all snapshot components
    dv_meta_doc, _ = read_json_strict(
        parent_resolved / f"{state_ref}/design_vars_meta.json",
        field="design_vars_meta",
        phase="storage.resume",
    )
    dv_meta = dv_meta_doc.get("arrays", {})
    dv_rel = f"{state_ref}/design_vars.npz"
    dv_arrays = load_arrays_npz_strict(
        parent_resolved / dv_rel,
        expected_sha256=str(file_hashes[dv_rel]),
        expected_meta=dv_meta,
        field=dv_rel,
        phase="storage.resume",
    )

    opt_state_raw, _ = read_json_strict(
        parent_resolved / f"{state_ref}/optimizer_state.json",
        field="optimizer_state",
        phase="storage.resume",
    )
    opt_arrays: dict[str, Any] = {}
    if snap_doc.get("optimizer_arrays_relpath"):
        oa_rel = str(snap_doc["optimizer_arrays_relpath"])
        opt_arrays = load_arrays_npz_strict(
            parent_resolved / oa_rel,
            expected_sha256=str(file_hashes[oa_rel]),
            expected_meta=snap_doc.get("optimizer_arrays_meta"),
            field=oa_rel,
            phase="storage.resume",
        )
    opt_state_host = _decode_optimizer_state_host(
        opt_state_raw,
        opt_arrays,
        field="optimizer_state",
        phase="storage.resume",
    )

    sched_state_host, _ = read_json_strict(
        parent_resolved / f"{state_ref}/schedule_state.json",
        field="schedule_state",
        phase="storage.resume",
    )
    rng_state, _ = read_json_strict(
        parent_resolved / f"{state_ref}/rng_state.json",
        field="rng_state",
        phase="storage.resume",
    )
    hd_doc, _ = read_json_strict(
        parent_resolved / f"{state_ref}/hard_decision.json",
        field="hard_decision",
        phase="storage.resume",
    )
    hard_decision = hard_decision_from_dict(hd_doc, field="snapshot.hard_decision")

    sched_flat_arrays: dict[str, Any] = {}
    if snap_doc.get("schedule_arrays_relpath"):
        sa_rel = str(snap_doc["schedule_arrays_relpath"])
        sched_flat_arrays = load_arrays_npz_strict(
            parent_resolved / sa_rel,
            expected_sha256=str(file_hashes[sa_rel]),
            expected_meta=snap_doc.get("schedule_arrays_meta"),
            field=sa_rel,
            phase="storage.resume",
        )
    raw_sched_layout = snap_doc.get("schedule_arrays_layout")
    if raw_sched_layout is not None:
        if not isinstance(raw_sched_layout, Mapping):
            raise _integrity_error(
                "snapshot.schedule_arrays_layout",
                "Snapshot schedule_arrays_layout must be a JSON object.",
                phase="storage.resume",
            )
        if raw_sched_layout:
            sched_extra_arrays: Mapping[str, Any] = decode_schedule_extra_arrays(
                raw_sched_layout,
                sched_flat_arrays,
                field="schedule_extra_arrays",
                phase="storage.resume",
            )
        else:
            if sched_flat_arrays:
                raise _integrity_error(
                    "snapshot.schedule_arrays_layout",
                    "Snapshot has schedule_arrays.npz entries with empty schedule_arrays_layout.",
                    phase="storage.resume",
                )
            sched_extra_arrays = MappingProxyType({})
    else:
        # Backward-compatible fallback for legacy v4 snapshots without schedule_arrays_layout
        sched_extra_arrays = MappingProxyType(dict(sched_flat_arrays))

    resolved_cfg_doc, _ = read_json_strict(
        parent_resolved / "config/resolved_config.json",
        field="config/resolved_config.json",
        phase="storage.resume",
    )
    problem_spec_doc, _ = read_json_strict(
        parent_resolved / "config/problem_spec.json",
        field="config/problem_spec.json",
        phase="storage.resume",
    )

    # Verify all problem blobs recorded in snapshot file_hashes and bind init_vars_blob_rel
    problem_blob_hashes: dict[str, str] = {}
    blob_prefix = f"{PROBLEM_BLOB_DIR_RELPATH}/"
    for rel, exp_sha in sorted(file_hashes.items()):
        if isinstance(rel, str) and (rel == PROBLEM_BLOB_DIR_RELPATH or rel.startswith(blob_prefix)):
            fname_sha = parse_problem_blob_relpath(rel, field=rel, phase="storage.resume")
            if str(exp_sha) != fname_sha:
                raise _integrity_error(
                    rel,
                    "Snapshot file_hashes problem blob SHA-256 disagrees with canonical filename digest.",
                    phase="storage.resume",
                )
            problem_blob_hashes[rel] = fname_sha
    if isinstance(problem_spec_doc, Mapping) and problem_spec_doc.get("init_vars_blob_rel") is not None:
        iv_blob_rel = problem_spec_doc.get("init_vars_blob_rel")
        iv_sha = parse_problem_blob_relpath(
            iv_blob_rel,
            field="config/problem_spec.json.init_vars_blob_rel",
            phase="storage.resume",
        )
        if iv_blob_rel not in file_hashes or str(file_hashes[iv_blob_rel]) != iv_sha:
            raise _integrity_error(
                "config/problem_spec.json.init_vars_blob_rel",
                "Referenced init_vars_blob_rel is missing from or mismatched in snapshot file_hashes.",
                phase="storage.resume",
            )
        parent_static = parent_state.manifest.get("artifacts", {}).get("static_files")
        if not isinstance(parent_static, Mapping) or str(parent_static.get(iv_blob_rel)) != iv_sha:
            raise _integrity_error(
                "config/problem_spec.json.init_vars_blob_rel",
                "Referenced init_vars_blob_rel is missing from or mismatched in parent manifest static_files.",
                phase="storage.resume",
            )
    schedule_spec_doc, _ = read_json_strict(
        parent_resolved / "config/schedule_spec.json",
        field="config/schedule_spec.json",
        phase="storage.resume",
    )
    eval_proto_doc, _ = read_json_strict(
        parent_resolved / "config/eval_protocol.json",
        field="config/eval_protocol.json",
        phase="storage.resume",
    )
    eval_protocol, planned_total_steps = validate_static_config_docs(
        manifest=parent_state.manifest,
        resolved_config_doc=resolved_cfg_doc,
        problem_spec_doc=problem_spec_doc,
        schedule_spec_doc=schedule_spec_doc,
        eval_protocol_doc=eval_proto_doc,
        phase="storage.resume",
    )

    if eval_protocol.eval_protocol_digest != snap_doc.get("eval_protocol_digest"):
        raise _integrity_error(
            "eval_protocol_digest",
            "Parent eval_protocol.json disagrees with snapshot.json.",
            phase="storage.resume",
        )

    sched_state_host = validate_persisted_schedule_state_strict(
        sched_state_host,
        expected_step_index=int(snap_doc["step_index"]),
        expected_total_steps=planned_total_steps,
        expected_schedule_digest=hard_decision.schedule_digest,
        has_schedule_extra_arrays=bool(snap_doc.get("schedule_arrays_relpath") or snap_doc.get("schedule_arrays_layout")),
        field="schedule_state",
        phase="storage.resume",
    )
    rng_state = validate_persisted_rng_state_strict(
        rng_state,
        expected_root_seed=int(problem_spec_doc["root_seed"]),
        expected_step_index=int(snap_doc["step_index"]),
        expected_rep_key_digest=hard_decision.rng_key_digest,
        field="rng_state",
        phase="storage.resume",
    )

    hist_doc, _ = read_json_strict(
        parent_resolved / f"{state_ref}/parent_history.json",
        field="parent_history",
        phase="storage.resume",
    )
    commits_raw = hist_doc.get("commits")
    if not isinstance(commits_raw, list) or not commits_raw:
        raise _integrity_error(
            "parent_history",
            "Snapshot parent_history.json has empty or missing commits.",
            phase="storage.resume",
        )
    parent_history = tuple(
        candidate_eval_from_dict(c, field=f"parent_history.commits[{i}]")
        for i, c in enumerate(commits_raw)
    )
    snap_commit_seq = int(snap_doc["commit_seq"])
    if [ev.commit_seq for ev in parent_history] != list(range(snap_commit_seq + 1)):
        raise _integrity_error(
            "parent_history",
            f"Snapshot parent_history commits do not cover contiguous [0..{snap_commit_seq}].",
            phase="storage.resume",
        )
    snap_final = candidate_eval_from_dict(hist_doc["final_eval"], field="parent_history.final_eval")
    snap_best = candidate_eval_from_dict(hist_doc["best_eval"], field="parent_history.best_eval")
    if snap_final.commit_seq != snap_commit_seq:
        raise _integrity_error(
            "parent_history.final_eval",
            "Snapshot final_eval commit_seq disagrees with snapshot commit_seq.",
            phase="storage.resume",
        )

    # Full-prefix semantic cross-check (parent_history vs disk commits [0..k], authoritative final/best,
    # and opt_steps [0..k-1]) was already enforced in verify_confirmed_snapshot_files; verify exact typed
    # alignment against returned parent_history objects as well (never requiring records after k).
    snap_step_index = int(snap_doc["step_index"])
    disk_commit_docs: list[dict[str, Any]] = []
    for c_seq in range(snap_commit_seq + 1):
        c_rel = f"commits/commit_{c_seq:06d}.json"
        c_doc, _ = read_json_strict(parent_resolved / c_rel, field=c_rel, phase="storage.resume")
        disk_commit_docs.append(dict(c_doc))
    verified_opt_pairs = load_and_verify_opt_steps_prefix(
        parent_resolved,
        parent_state.manifest,
        step_index=snap_step_index,
        file_hashes=file_hashes,
        phase="storage.resume",
    )
    validate_commit_and_opt_prefix(
        commit_docs=disk_commit_docs,
        opt_step_docs=[o for _idx, o in verified_opt_pairs],
        eval_protocol=eval_protocol,
        expected_last_commit_seq=snap_commit_seq,
        require_opt_steps=True,
        expected_state_ids=sorted(str(st["state_id"]) for st in problem_spec_doc["states"]),
        expected_final_doc=hist_doc["final_eval"],
        expected_best_doc=hist_doc["best_eval"],
        parent_history_docs=commits_raw,
        phase="storage.resume",
    )

    return LoadedSnapshotBundle(
        parent_run_dir=parent_resolved,
        parent_state=parent_state,
        snapshot_id=snap_id,
        snapshot_manifest_relpath=expected_snap_rel,
        snapshot_manifest_sha256=actual_snap_sha,
        snapshot_doc=MappingProxyType(dict(snap_doc)),
        resolved_config_doc=MappingProxyType(dict(resolved_cfg_doc)),
        problem_spec_doc=MappingProxyType(dict(problem_spec_doc)),
        schedule_spec_doc=MappingProxyType(dict(schedule_spec_doc)),
        eval_protocol=eval_protocol,
        design_vars_arrays=MappingProxyType(dict(dv_arrays)),
        design_vars_meta=MappingProxyType({k: MappingProxyType(dict(v)) for k, v in dv_meta.items()}),
        optimizer_state_host=MappingProxyType(dict(opt_state_host)),
        schedule_state_host=MappingProxyType(dict(sched_state_host)),
        schedule_extra_arrays=sched_extra_arrays,
        rng_state=MappingProxyType(dict(rng_state)),
        hard_decision=hard_decision,
        parent_history=parent_history,
        snapshot_final_eval=snap_final,
        snapshot_best_eval=snap_best,
        problem_blob_hashes=MappingProxyType(problem_blob_hashes),
    )
