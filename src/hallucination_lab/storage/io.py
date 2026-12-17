"""Shared atomic file I/O, directory sync, strict JSON, and path checks.

Pure stdlib plus ``contracts`` — never imports NumPy, JAX, or AlphaFold 3.
Used by ``storage``, ``storage.codecs``, ``storage.verify``, ``results.reports``, and ``runtime``
so file-write durability, directory fsync, destination isolation, and verified file reads
live in one place.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Final, Mapping, Sequence
import uuid

from hallucination_lab.contracts import (
    Diagnostic,
    ErrorCode,
    HallucinationLabError,
    loads_json_strict,
    validate_destination_outside_sources,
    validate_safe_relative_posix_path,
)

_HEX_CHARS: Final[frozenset[str]] = frozenset("0123456789abcdef")

_DEFAULT_DEST_IMPACT = "Destination conflict, permission failure, or atomic publish error."
_DEFAULT_INTEGRITY_IMPACT = "Stored manifest, artifact, or snapshot failed integrity verification."
_DEFAULT_CONTRACT_IMPACT = "Operation conflicts with job state or contract."
_DEFAULT_EXECUTION_IMPACT = "Record contains non-finite or unpersistable numerical values."


def _utc_now_iso(*, timespec: str = "milliseconds") -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec=timespec).replace("+00:00", "Z")


def utc_now_iso() -> str:
    return _utc_now_iso(timespec="milliseconds")


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def is_valid_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def is_nonbool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def dest_error(
    field: str,
    message: str,
    *,
    phase: str = "storage.destination",
    impact: str = _DEFAULT_DEST_IMPACT,
) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.DESTINATION,
            phase=phase,
            field=field,
            impact=impact,
            message=message,
        )
    )


def read_error(
    field: str,
    message: str,
    *,
    reason: str,
    phase: str = "storage.read",
) -> HallucinationLabError:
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


def integrity_error(
    field: str,
    message: str,
    *,
    phase: str = "storage.integrity",
    impact: str = _DEFAULT_INTEGRITY_IMPACT,
) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.INTEGRITY,
            phase=phase,
            field=field,
            impact=impact,
            message=message,
        )
    )


def contract_error(
    field: str,
    message: str,
    *,
    phase: str = "storage.contract",
    impact: str = _DEFAULT_CONTRACT_IMPACT,
) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONTRACT,
            phase=phase,
            field=field,
            impact=impact,
            message=message,
        )
    )


def execution_error(
    field: str,
    message: str,
    *,
    phase: str = "storage.serialize",
    impact: str = _DEFAULT_EXECUTION_IMPACT,
) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.EXECUTION,
            phase=phase,
            field=field,
            impact=impact,
            message=message,
        )
    )


def thaw_json_value(
    value: Any,
    *,
    field: str = "payload",
    phase: str = "storage.serialize",
    non_finite_code: ErrorCode = ErrorCode.EXECUTION,
    bad_type_code: ErrorCode = ErrorCode.CONTRACT,
    require_str_keys: bool = True,
    allow_enum: bool = True,
    allow_dataclass: bool = False,
) -> Any:
    """Recursively convert frozen mappings/tuples/enums into plain finite JSON structures."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HallucinationLabError(
                Diagnostic(
                    code=non_finite_code,
                    phase=phase,
                    field=field,
                    impact=(
                        _DEFAULT_INTEGRITY_IMPACT
                        if non_finite_code == ErrorCode.INTEGRITY
                        else _DEFAULT_EXECUTION_IMPACT
                    ),
                    message=f"Non-finite floating-point value in {field}.",
                )
            )
        return value
    if allow_enum and isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in sorted(value.items(), key=lambda kv: (str(kv[0]), type(kv[0]).__name__)):
            if require_str_keys and not isinstance(k, str):
                raise HallucinationLabError(
                    Diagnostic(
                        code=bad_type_code,
                        phase=phase,
                        field=field,
                        impact=_DEFAULT_CONTRACT_IMPACT,
                        message=f"Mapping keys for JSON record {field} must be str, got {type(k).__name__}.",
                    )
                )
            key_str = k if isinstance(k, str) else str(k)
            out[key_str] = thaw_json_value(
                v,
                field=f"{field}.{key_str}" if require_str_keys else field,
                phase=phase,
                non_finite_code=non_finite_code,
                bad_type_code=bad_type_code,
                require_str_keys=require_str_keys,
                allow_enum=allow_enum,
                allow_dataclass=allow_dataclass,
            )
        return out
    if isinstance(value, (list, tuple)):
        return [
            thaw_json_value(
                v,
                field=f"{field}[{i}]" if require_str_keys else field,
                phase=phase,
                non_finite_code=non_finite_code,
                bad_type_code=bad_type_code,
                require_str_keys=require_str_keys,
                allow_enum=allow_enum,
                allow_dataclass=allow_dataclass,
            )
            for i, v in enumerate(value)
        ]
    if allow_dataclass and dataclasses.is_dataclass(value) and not isinstance(value, type):
        return thaw_json_value(
            dataclasses.asdict(value),
            field=field,
            phase=phase,
            non_finite_code=non_finite_code,
            bad_type_code=bad_type_code,
            require_str_keys=require_str_keys,
            allow_enum=allow_enum,
            allow_dataclass=allow_dataclass,
        )
    raise HallucinationLabError(
        Diagnostic(
            code=bad_type_code,
            phase=phase,
            field=field,
            impact=(
                _DEFAULT_INTEGRITY_IMPACT
                if bad_type_code == ErrorCode.INTEGRITY
                else _DEFAULT_CONTRACT_IMPACT
            ),
            message=f"Unsupported non-JSON value type {type(value).__name__} in {field}.",
        )
    )


def fsync_dir(dir_path: Path) -> None:
    """Best-effort fsync of a directory entry table after rename/link or directory creation."""
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        # Some filesystems do not support fsync on directories; file fsync already succeeded.
        pass


def write_all_fd(fd: int, data: bytes, *, field: str) -> None:
    """Write all bytes to ``fd``, retrying partial writes and failing on zero-progress writes."""
    view = memoryview(data)
    written_total = 0
    total_len = len(view)
    while written_total < total_len:
        n = os.write(fd, view[written_total:])
        if n <= 0 or written_total + n > total_len:
            raise OSError(f"Incomplete or zero-progress write ({n}) for {field}")
        written_total += n


def atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    tmp_dir: Path | None = None,
    field: str = "destination",
    allow_overwrite: bool = True,
    on_replaced: Callable[[str], None] | None = None,
    fsync_dir_fn: Callable[[Path], None] | None = None,
    error_phase: str = "storage.destination",
    error_impact: str = _DEFAULT_DEST_IMPACT,
) -> str:
    """Write ``data`` atomically via write -> fsync -> os.replace/os.link -> dir fsync. Returns SHA-256.

    When ``allow_overwrite=False``, uses POSIX atomic ``os.link`` + ``unlink`` so existing immutable
    records are never overwritten (raises ``ErrorCode.INTEGRITY`` if target already exists).
    When ``on_replaced`` is supplied, it is invoked immediately after ``os.replace``/``os.link``
    commits on disk (before directory fsync).
    """
    parent = target.parent
    staging_dir = tmp_dir if tmp_dir is not None else parent
    tmp_path = staging_dir / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    digest = hashlib.sha256(data).hexdigest()
    committed_to_target = False
    sync_dir = fsync_dir if fsync_dir_fn is None else fsync_dir_fn
    try:
        staging_dir.mkdir(parents=True, exist_ok=True)
        parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            try:
                write_all_fd(fd, data, field=field)
                os.fsync(fd)
            finally:
                os.close(fd)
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
                raise integrity_error(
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
        sync_dir(parent)
    except HallucinationLabError:
        raise
    except OSError as exc:
        if not committed_to_target:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise dest_error(
            field,
            f"Atomic write failed for {target.name} ({type(exc).__name__}).",
            phase=error_phase,
            impact=error_impact,
        ) from exc
    return digest


def atomic_write_json(
    target: Path,
    payload: Any,
    *,
    tmp_dir: Path | None = None,
    field: str = "destination",
    allow_overwrite: bool = True,
    on_replaced: Callable[[str], None] | None = None,
    fsync_dir_fn: Callable[[Path], None] | None = None,
    error_phase: str = "storage.destination",
    error_impact: str = _DEFAULT_DEST_IMPACT,
    serialize_phase: str = "storage.serialize",
    non_finite_code: ErrorCode = ErrorCode.EXECUTION,
    bad_type_code: ErrorCode = ErrorCode.CONTRACT,
    require_str_keys: bool = True,
    allow_enum: bool = True,
) -> str:
    """Serialize canonical JSON (``allow_nan=False``) and write atomically. Returns file SHA-256."""
    thawed = thaw_json_value(
        payload,
        field=field,
        phase=serialize_phase,
        non_finite_code=non_finite_code,
        bad_type_code=bad_type_code,
        require_str_keys=require_str_keys,
        allow_enum=allow_enum,
    )
    try:
        encoded = (
            json.dumps(thawed, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise execution_error(
            field,
            f"Failed to serialize JSON for {target.name} ({type(exc).__name__}).",
            phase=serialize_phase,
        ) from exc
    return atomic_write_bytes(
        target,
        encoded,
        tmp_dir=tmp_dir,
        field=field,
        allow_overwrite=allow_overwrite,
        on_replaced=on_replaced,
        fsync_dir_fn=fsync_dir_fn,
        error_phase=error_phase,
        error_impact=error_impact,
    )


def _sha256_file(
    path: Path,
    *,
    field: str = "artifact",
    phase: str = "storage.integrity",
    impact: str = _DEFAULT_INTEGRITY_IMPACT,
) -> str:
    try:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except FileNotFoundError as exc:
        raise integrity_error(
            field,
            f"Referenced file is missing: {path.name}.",
            phase=phase,
            impact=impact,
        ) from exc
    except OSError as exc:
        raise integrity_error(
            field,
            f"Cannot hash referenced file {path.name} ({type(exc).__name__}).",
            phase=phase,
            impact=impact,
        ) from exc


def sha256_file(
    path: Path,
    *,
    field: str = "artifact",
    phase: str = "storage.integrity",
) -> str:
    return _sha256_file(path, field=field, phase=phase)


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
            raise read_error(field, f"Missing file for {field}.", reason="missing", phase=phase) from exc
        raise integrity_error(field, f"Missing stored record {path.name}.", phase=phase) from exc
    except PermissionError as exc:
        raise read_error(field, f"Permission denied reading {field}.", reason="permission", phase=phase) from exc
    except OSError as exc:
        if missing_code == ErrorCode.READ:
            raise read_error(
                field,
                f"Cannot read {field} ({type(exc).__name__}).",
                reason="io_error",
                phase=phase,
            ) from exc
        raise integrity_error(
            field,
            f"Cannot read stored record {path.name} ({type(exc).__name__}).",
            phase=phase,
        ) from exc

    file_sha = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise integrity_error(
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


def resolve_contained_path(
    root_resolved: Path,
    relpath: str,
    *,
    field: str,
    phase: str = "storage.integrity",
    impact: str = _DEFAULT_INTEGRITY_IMPACT,
    escape_message: str | None = None,
    validate_posix: bool = False,
) -> tuple[str, Path]:
    """Resolve ``root_resolved / relpath`` and guarantee containment inside ``root_resolved``."""
    clean_rel = (
        validate_safe_relative_posix_path(relpath, field=field, phase=phase)
        if validate_posix
        else relpath
    )
    try:
        target = (root_resolved / clean_rel).resolve()
    except (OSError, ValueError, UnicodeEncodeError) as exc:
        raise integrity_error(
            field,
            f"Invalid artifact path for {field} ({type(exc).__name__}).",
            phase=phase,
            impact=impact,
        ) from exc
    if not target.is_relative_to(root_resolved):
        raise integrity_error(
            field,
            escape_message or f"Artifact reference for {field} escapes source directory.",
            phase=phase,
            impact=impact,
        )
    return clean_rel, target


def read_verified_bytes(
    root_resolved: Path,
    relpath: str,
    *,
    expected_sha256: str,
    field: str,
    phase: str = "storage.integrity",
    impact: str = _DEFAULT_INTEGRITY_IMPACT,
    cache: dict[str, tuple[bytes, str]] | None = None,
    validate_posix: bool = False,
) -> tuple[bytes, str]:
    """Read a file strictly inside ``root_resolved`` and verify exact SHA-256."""
    if not is_valid_sha256_hex(expected_sha256):
        raise integrity_error(
            field,
            f"Manifest is missing a valid SHA-256 digest for {field}.",
            phase=phase,
            impact=impact,
        )
    clean_rel, target = resolve_contained_path(
        root_resolved,
        relpath,
        field=field,
        phase=phase,
        impact=impact,
        validate_posix=validate_posix,
    )
    if cache is not None and clean_rel in cache:
        cached_bytes, cached_sha = cache[clean_rel]
        if cached_sha != expected_sha256:
            raise integrity_error(
                field,
                f"SHA-256 mismatch for {field}: got {cached_sha[:12]}, expected {expected_sha256[:12]}.",
                phase=phase,
                impact=impact,
            )
        return cached_bytes, cached_sha
    if not target.exists() or not target.is_file():
        raise integrity_error(
            field,
            f"Referenced source artifact for {field} is missing.",
            phase=phase,
            impact=impact,
        )
    try:
        data = target.read_bytes()
    except OSError as exc:
        raise integrity_error(
            field,
            f"Cannot read referenced source artifact for {field}: {type(exc).__name__}.",
            phase=phase,
            impact=impact,
        ) from exc
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != expected_sha256:
        raise integrity_error(
            field,
            f"SHA-256 mismatch for {field}: got {actual_sha[:12]}, expected {expected_sha256[:12]}.",
            phase=phase,
            impact=impact,
        )
    if cache is not None:
        cache[clean_rel] = (data, actual_sha)
    return data, actual_sha


def verify_file_sha256(
    root_resolved: Path,
    relpath: str,
    *,
    expected_sha256: str,
    field: str,
    phase: str = "storage.integrity",
    impact: str = _DEFAULT_INTEGRITY_IMPACT,
    cache: dict[str, tuple[bytes, str]] | None = None,
    keep_bytes: bool = False,
    validate_posix: bool = False,
) -> str:
    """Verify an indexed file strictly inside ``root_resolved`` matches ``expected_sha256``."""
    if keep_bytes or (cache is not None and relpath in cache):
        _, actual_sha = read_verified_bytes(
            root_resolved,
            relpath,
            expected_sha256=expected_sha256,
            field=field,
            phase=phase,
            impact=impact,
            cache=cache,
            validate_posix=validate_posix,
        )
        return actual_sha
    if not is_valid_sha256_hex(expected_sha256):
        raise integrity_error(
            field,
            f"Manifest is missing a valid SHA-256 digest for {field}.",
            phase=phase,
            impact=impact,
        )
    _, target = resolve_contained_path(
        root_resolved,
        relpath,
        field=field,
        phase=phase,
        impact=impact,
        validate_posix=validate_posix,
    )
    if not target.exists() or not target.is_file():
        raise integrity_error(
            field,
            f"Referenced source artifact for {field} is missing.",
            phase=phase,
            impact=impact,
        )
    actual_sha = _sha256_file(target, field=field, phase=phase, impact=impact)
    if actual_sha != expected_sha256:
        raise integrity_error(
            field,
            f"SHA-256 mismatch for {field}: got {actual_sha[:12]}, expected {expected_sha256[:12]}.",
            phase=phase,
            impact=impact,
        )
    return actual_sha


def read_verified_json(
    root_resolved: Path,
    relpath: str,
    *,
    expected_sha256: str,
    field: str,
    phase: str = "storage.integrity",
    impact: str = _DEFAULT_INTEGRITY_IMPACT,
    cache: dict[str, tuple[bytes, str]] | None = None,
    validate_posix: bool = False,
) -> tuple[dict[str, Any], str]:
    """Read, SHA-256 verify, and strictly parse a JSON object inside ``root_resolved``."""
    raw_bytes, actual_sha = read_verified_bytes(
        root_resolved,
        relpath,
        expected_sha256=expected_sha256,
        field=field,
        phase=phase,
        impact=impact,
        cache=cache,
        validate_posix=validate_posix,
    )
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise integrity_error(
            field,
            f"Corrupt UTF-8 JSON in {field}: {type(exc).__name__}.",
            phase=phase,
            impact=impact,
        ) from exc
    obj = loads_json_strict(
        text,
        field=field,
        phase=phase,
        error_code=ErrorCode.INTEGRITY,
    )
    if not isinstance(obj, dict):
        raise integrity_error(field, f"Expected JSON object in {field}.", phase=phase, impact=impact)
    return obj, actual_sha


def require_readable_dir(
    path: str | os.PathLike[str],
    *,
    field: str,
    label: str = "Job directory",
    phase: str = "storage.read",
) -> Path:
    """Verify ``path`` exists, is accessible, and is a directory (strict READ errors)."""
    p = Path(path)
    try:
        p.stat()
    except FileNotFoundError as exc:
        raise read_error(field, f"{label} does not exist.", reason="missing", phase=phase) from exc
    except PermissionError as exc:
        raise read_error(field, f"Permission denied accessing {label.lower()}.", reason="permission", phase=phase) from exc
    except OSError as exc:
        raise read_error(
            field,
            f"Cannot access {label.lower()} ({type(exc).__name__}).",
            reason="io_error",
            phase=phase,
        ) from exc
    if not p.is_dir():
        raise read_error(field, f"{label} path is not a directory.", reason="not_a_directory", phase=phase)
    return p


def validate_new_destination_readonly(
    output_dir: str | os.PathLike[str],
    *,
    field: str = "output_dir",
    forbidden_source_dirs: Sequence[str | os.PathLike[str]] = (),
    phase: str = "storage.destination",
    impact: str = _DEFAULT_DEST_IMPACT,
    check_ancestor_writable: bool = True,
) -> Path:
    """Strictly read-only check that ``output_dir`` is isolated from sources, does not exist, and is writable."""
    resolved = validate_destination_outside_sources(
        output_dir,
        forbidden_source_dirs,
        field=field,
        phase=phase,
    )
    raw_target = Path(os.path.abspath(os.fspath(output_dir)))
    if raw_target.exists() or raw_target.is_symlink() or resolved.exists() or resolved.is_symlink():
        raise dest_error(
            field,
            f"Destination already exists and will not be overwritten: {raw_target.name}.",
            phase=phase,
            impact=impact,
        )
    if check_ancestor_writable:
        ancestor = resolved.parent
        while not ancestor.exists():
            if ancestor == ancestor.parent:
                raise dest_error(
                    field,
                    "Destination parent hierarchy is not accessible.",
                    phase=phase,
                    impact=impact,
                )
            ancestor = ancestor.parent
        if not ancestor.is_dir():
            raise dest_error(
                field,
                f"Destination parent {ancestor.name} is not a directory.",
                phase=phase,
                impact=impact,
            )
        if not os.access(str(ancestor), os.W_OK | os.X_OK):
            raise dest_error(
                field,
                "Destination parent directory is not writable.",
                phase=phase,
                impact=impact,
            )
    return resolved


def create_exclusive_directory(
    output_dir: str | os.PathLike[str],
    *,
    field: str = "output_dir",
    forbidden_source_dirs: Sequence[str | os.PathLike[str]] = (),
    phase: str = "storage.destination",
    impact: str = _DEFAULT_DEST_IMPACT,
    check_ancestor_writable: bool = True,
) -> Path:
    """Validate and atomically claim a brand-new exclusive directory via ``os.mkdir``."""
    target = validate_new_destination_readonly(
        output_dir,
        field=field,
        forbidden_source_dirs=forbidden_source_dirs,
        phase=phase,
        impact=impact,
        check_ancestor_writable=check_ancestor_writable,
    )
    try:
        parent = target.parent
        if not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
        if not parent.is_dir():
            raise dest_error(
                field,
                "Output directory parent is not a directory.",
                phase=phase,
                impact=impact,
            )
        os.mkdir(str(target), 0o755)
    except HallucinationLabError:
        raise
    except FileExistsError as exc:
        raise dest_error(
            field,
            f"Destination already exists (concurrent claim): {target.name}.",
            phase=phase,
            impact=impact,
        ) from exc
    except PermissionError as exc:
        raise dest_error(
            field,
            f"Permission denied creating {field}.",
            phase=phase,
            impact=impact,
        ) from exc
    except OSError as exc:
        raise dest_error(
            field,
            f"Failed to create {field} ({type(exc).__name__}).",
            phase=phase,
            impact=impact,
        ) from exc
    return target
