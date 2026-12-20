"""Pickle-free tensor archive codecs and canonical record converters.

Handles data conversion between in-memory contract/host objects and on-disk JSON/NPZ
representations. NumPy and ``ml_dtypes`` are imported lazily inside tensor functions only.
"""

from __future__ import annotations

from enum import Enum
import hashlib
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping

from hallucination_lab.storage.io import (
    atomic_write_bytes,
    contract_error,
    execution_error,
    integrity_error,
    sha256_file,
    thaw_json_value,
)
from hallucination_lab.contracts import (
    CandidateEval,
    ControlRequestRecord,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    HardDecision,
    RequestStatus,
    Result,
    SCHEMA_VERSION,
    reconstruct_candidate_eval_strict,
    reconstruct_eval_protocol_strict,
    reconstruct_hard_decision_strict,
    reconstruct_result_strict,
    sha256_canonical_json,
    validate_candidate_input_contract,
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


# ---------------------------------------------------------------------------
# Lazy-NumPy .npz tensor archive codec (allow_pickle=False)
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
        raise integrity_error(
            field,
            f"Expected uint16 storage for bfloat16 array {field}, got {str(u16_arr.dtype)!r}.",
            phase=phase,
        )
    if not _u16_bfloat16_all_finite(u16_arr):
        raise integrity_error(field, f"Non-finite bfloat16 values detected in {field}.", phase=phase)
    try:
        import ml_dtypes  # noqa: PLC0415
    except ImportError as exc:
        raise integrity_error(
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
            raise contract_error(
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
                stored_arr = np_bf.view(np.uint16)
            else:
                stored_arr = np.asarray(val.view(np.uint16), dtype=np.uint16)
                if stored_arr.ndim > 0:
                    stored_arr = np.ascontiguousarray(stored_arr)
            if not _u16_bfloat16_all_finite(stored_arr):
                raise execution_error(
                    f"{field}.{key}",
                    f"Array '{key}' contains non-finite bfloat16 values (NaN or Inf).",
                    phase="storage.npz",
                )
            logical_dtype, stored_dtype, is_bf16 = "bfloat16", "uint16", True
        else:
            stored_arr = np.asarray(val)
            if stored_arr.ndim > 0:
                stored_arr = np.ascontiguousarray(stored_arr)
            dname = str(stored_arr.dtype)
            if dname not in _ALLOWED_NUMPY_DTYPE_NAMES:
                raise contract_error(
                    f"{field}.{key}",
                    f"Unsupported array dtype '{dname}' for '{key}'.",
                    phase="storage.npz",
                )
            if np.issubdtype(stored_arr.dtype, np.floating) and not np.all(np.isfinite(stored_arr)):
                raise execution_error(
                    f"{field}.{key}",
                    f"Array '{key}' contains NaN or Inf.",
                    phase="storage.npz",
                )
            logical_dtype, stored_dtype, is_bf16 = dname, dname, False

        encoded_dict[_encode_npz_key(key, is_bfloat16=is_bf16)] = stored_arr
        shape_list = [int(x) for x in stored_arr.shape]
        meta[key] = {
            "shape": shape_list,
            "dtype": logical_dtype,
            "stored_dtype": stored_dtype,
        }
        digest_items.append({
            "key": key,
            "shape": shape_list,
            "dtype": logical_dtype,
            "stored_dtype": stored_dtype,
            "bytes_sha256": hashlib.sha256(stored_arr.tobytes(order="C")).hexdigest(),
        })

    content_digest = sha256_canonical_json(digest_items)
    return encoded_dict, meta, content_digest


def save_arrays_npz_atomic(
    target: Path,
    arrays: Mapping[str, Any],
    *,
    tmp_dir: Path | None = None,
    field: str = "artifact",
    fsync_dir_fn: Callable[[Path], None] | None = None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Save numeric arrays to ``.npz`` atomically using lazy NumPy (without pickle)."""
    import io  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    encoded_dict, meta, _ = _prepare_arrays_for_npz(arrays, field=field)
    buf = io.BytesIO()
    np.savez(buf, **encoded_dict)
    file_sha = atomic_write_bytes(
        target,
        buf.getvalue(),
        tmp_dir=tmp_dir,
        field=field,
        fsync_dir_fn=fsync_dir_fn,
    )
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
        raise integrity_error(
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
                raise integrity_error(
                    field,
                    f"Archive {path.name} mixes encoded and unencoded array keys.",
                    phase=phase,
                )

            for raw_k in raw_keys:
                if all_encoded and raw_keys:
                    decoded = _decode_npz_key(raw_k)
                    if decoded is None:
                        raise integrity_error(
                            field,
                            f"Archive {path.name} contains malformed encoded array key.",
                            phase=phase,
                        )
                    user_k, is_bf16 = decoded
                    if user_k in loaded:
                        raise integrity_error(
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
                    raise integrity_error(
                        field,
                        f"Disallowed array dtype '{dname}' in {path.name}['{user_k}'].",
                        phase=phase,
                    )
                if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                    raise integrity_error(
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
        raise integrity_error(
            field,
            f"Failed to load pickle-free numeric archive {path.name} ({type(exc).__name__}).",
            phase=phase,
        ) from exc

    if expected_meta is not None:
        if set(loaded.keys()) != set(expected_meta.keys()):
            raise integrity_error(
                field,
                f"Archive keys {sorted(loaded.keys())} != expected {sorted(expected_meta.keys())}.",
                phase=phase,
            )
        for k, em in sorted(expected_meta.items()):
            arr = loaded[k]
            if list(arr.shape) != list(em["shape"]):
                raise integrity_error(
                    f"{field}.{k}",
                    f"Array shape {list(arr.shape)} != expected {list(em['shape'])}.",
                    phase=phase,
                )
            expected_logical = str(em["dtype"])
            expected_stored = str(em.get("stored_dtype", expected_logical))
            if expected_logical == "bfloat16":
                if expected_stored != "uint16":
                    raise integrity_error(
                        f"{field}.{k}",
                        f"Invalid bfloat16 metadata stored_dtype '{expected_stored}'.",
                        phase=phase,
                    )
                if k in encoded_bf16_keys:
                    if str(arr.dtype) != "bfloat16":
                        raise integrity_error(
                            f"{field}.{k}",
                            f"Failed to restore bfloat16 dtype for '{k}'.",
                            phase=phase,
                        )
                else:
                    if str(arr.dtype) != "uint16":
                        raise integrity_error(
                            f"{field}.{k}",
                            f"Array stored dtype '{str(arr.dtype)}' != expected 'uint16' for bfloat16.",
                            phase=phase,
                        )
                    loaded[k] = _restore_bfloat16_from_u16(arr, field=f"{field}.{k}", phase=phase)
            else:
                if k in encoded_bf16_keys:
                    raise integrity_error(
                        f"{field}.{k}",
                        f"Archive stores '{k}' as bfloat16, conflicting with expected dtype '{expected_logical}'.",
                        phase=phase,
                    )
                if str(arr.dtype) != expected_stored or str(arr.dtype) != expected_logical:
                    raise integrity_error(
                        f"{field}.{k}",
                        f"Array dtype '{str(arr.dtype)}' != expected '{expected_logical}'.",
                        phase=phase,
                    )
    return loaded


# ---------------------------------------------------------------------------
# Reversible custom OptimizerState host tree codec (without pickle)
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
    """Split arbitrary custom optimizer host state into canonical JSON + extracted numeric arrays."""
    if not isinstance(host_state, Mapping):
        raise contract_error(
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
                raise execution_error(path, f"Non-finite float in {path}.", phase="storage.snapshot")
            return val
        if isinstance(val, Enum):
            return _walk(val.value, path)
        if _is_array_like_leaf(val):
            arr_key = f"arr_{len(extracted_arrays):06d}"
            orig_dtype = str(getattr(val, "dtype", ""))
            if orig_dtype != "bfloat16" and orig_dtype not in _ALLOWED_NUMPY_DTYPE_NAMES:
                raise contract_error(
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
                    raise contract_error(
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
        raise contract_error(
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
        raise integrity_error(field, "optimizer_state.json root must be a JSON object.", phase=phase)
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
                        raise integrity_error(
                            path,
                            f"Optimizer state references missing array key at {path}.",
                            phase=phase,
                        )
                    arr = arrays[arr_key]
                    exp_shape = val.get("shape")
                    exp_dtype = val.get("dtype")
                    if not isinstance(exp_shape, list) or list(arr.shape) != exp_shape:
                        raise integrity_error(
                            path,
                            f"Optimizer state array shape mismatch at {path}.",
                            phase=phase,
                        )
                    if str(arr.dtype) != str(exp_dtype):
                        raise integrity_error(
                            path,
                            f"Optimizer state array dtype mismatch at {path}.",
                            phase=phase,
                        )
                    used_array_keys.add(arr_key)
                    return arr
                if tag == "escaped_mapping":
                    inner = val.get("entries")
                    if not isinstance(inner, Mapping):
                        raise integrity_error(path, f"Malformed escaped optimizer mapping at {path}.", phase=phase)
                    return {str(k): _walk(v, f"{path}.{k}") for k, v in inner.items()}
                if tag == "tuple":
                    items = val.get("items")
                    if not isinstance(items, list):
                        raise integrity_error(path, f"Malformed encoded optimizer tuple at {path}.", phase=phase)
                    return tuple(_walk(v, f"{path}[{i}]") for i, v in enumerate(items))
                raise integrity_error(path, f"Unknown optimizer state leaf tag at {path}.", phase=phase)
            return {str(k): _walk(v, f"{path}.{k}") for k, v in val.items()}
        raise integrity_error(path, f"Unexpected value type in optimizer_state.json at {path}.", phase=phase)

    decoded = _walk(encoded_doc, field)
    if not isinstance(decoded, dict):
        raise integrity_error(field, "Decoded optimizer_state_host must be a mapping.", phase=phase)
    if used_array_keys != set(arrays.keys()):
        raise integrity_error(
            field,
            "optimizer_state_arrays.npz contains unreferenced or mismatched array entries.",
            phase=phase,
        )
    return decoded


# ---------------------------------------------------------------------------
# Reversible schedule_extra_arrays codec (single arrays and per-VarId mappings)
# ---------------------------------------------------------------------------

def encode_schedule_extra_arrays(
    schedule_extra_arrays: Mapping[str, Any],
    *,
    field: str = "schedule_extra_arrays",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Encode ``schedule_extra_arrays`` into ``(layout_doc, flat_arrays)`` without pickle."""
    if not isinstance(schedule_extra_arrays, Mapping):
        raise contract_error(
            field,
            f"{field} must be a mapping, got {type(schedule_extra_arrays).__name__}.",
            phase="storage.snapshot",
        )
    flat_arrays: dict[str, Any] = {}

    def _walk(val: Any, path: str) -> dict[str, Any]:
        if _is_array_like_leaf(val):
            orig_dtype = str(getattr(val, "dtype", ""))
            if orig_dtype != "bfloat16" and orig_dtype not in _ALLOWED_NUMPY_DTYPE_NAMES:
                raise contract_error(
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
                    raise contract_error(
                        path,
                        f"Schedule array mapping keys must be str, got {type(k).__name__}.",
                        phase="storage.snapshot",
                    )
                entries[k] = _walk(v, f"{path}.{k}")
            return {"kind": "mapping", "entries": entries}
        raise contract_error(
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
            raise contract_error(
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
        raise integrity_error(field, "schedule_arrays_layout must be a JSON object.", phase=phase)
    used_keys: set[str] = set()

    def _walk(node: Any, path: str) -> Any:
        if not isinstance(node, Mapping):
            raise integrity_error(path, f"Malformed schedule array layout node at {path}.", phase=phase)
        kind = node.get("kind")
        if kind == "array":
            arr_key = node.get("array_key")
            if not isinstance(arr_key, str) or arr_key not in flat_arrays:
                raise integrity_error(
                    path,
                    f"Schedule array layout references missing array key at {path}.",
                    phase=phase,
                )
            if arr_key in used_keys:
                raise integrity_error(
                    path,
                    f"Schedule array layout references duplicate array key '{arr_key}' at {path}.",
                    phase=phase,
                )
            arr = flat_arrays[arr_key]
            exp_shape = node.get("shape")
            exp_dtype = node.get("dtype")
            if not isinstance(exp_shape, list) or list(arr.shape) != exp_shape:
                raise integrity_error(path, f"Schedule array shape mismatch at {path}.", phase=phase)
            if not isinstance(exp_dtype, str) or str(arr.dtype) != exp_dtype:
                raise integrity_error(path, f"Schedule array dtype mismatch at {path}.", phase=phase)
            used_keys.add(arr_key)
            return arr
        if kind == "mapping":
            entries = node.get("entries")
            if not isinstance(entries, Mapping):
                raise integrity_error(path, f"Malformed schedule mapping entries at {path}.", phase=phase)
            out_map: dict[str, Any] = {}
            for k, v in sorted(entries.items(), key=lambda kv: str(kv[0])):
                if not isinstance(k, str):
                    raise integrity_error(path, f"Schedule mapping key must be str at {path}.", phase=phase)
                out_map[k] = _walk(v, f"{path}.{k}")
            return MappingProxyType(out_map)
        raise integrity_error(path, f"Unknown schedule array layout kind at {path}.", phase=phase)

    decoded: dict[str, Any] = {}
    for top_k, top_node in sorted(layout_doc.items(), key=lambda kv: str(kv[0])):
        if not isinstance(top_k, str):
            raise integrity_error(field, "Schedule layout top-level keys must be str.", phase=phase)
        decoded[top_k] = _walk(top_node, f"{field}.{top_k}")

    if used_keys != set(flat_arrays.keys()):
        raise integrity_error(
            field,
            "schedule_arrays.npz contains unreferenced or mismatched array entries.",
            phase=phase,
        )
    return MappingProxyType(decoded)


# ---------------------------------------------------------------------------
# Serialization of core contract records to/from canonical JSON dicts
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
        raise integrity_error(field, "Invalid or incomplete DiscreteCandidate record.")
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
        raise integrity_error(field, f"Invalid or tampered DiscreteCandidate ({type(exc).__name__}).") from exc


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
    pp_doc: dict[str, Any] = {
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
    }
    if p.tier != "native":
        pp_doc["tier"] = p.tier
    return {
        "version": proto.version,
        "atomic_feature_mode": proto.atomic_feature_mode,
        "recycle_count": proto.recycle_count,
        "eval_rng_policy": proto.eval_rng_policy,
        "eval_direction": proto.eval_direction,
        "precision_policy": pp_doc,
        "loss_id": proto.loss_id,
        "loss_version": proto.loss_version,
        "loss_params": thaw_json_value(proto.loss_params, field="eval_protocol.loss_params"),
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
                str(s): thaw_json_value(info, field=f"distogram_refs.{s}")
                for s, info in sorted(distogram_file_refs.items())
            }
            if distogram_file_refs is not None
            else {
                str(s): thaw_json_value(info, field=f"distogram_refs.{s}")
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
        raise integrity_error(field, "ControlRequestRecord must be a JSON object.")
    ver = data.get("version", SCHEMA_VERSION)
    if isinstance(ver, (bool, Enum)) or not isinstance(ver, int) or ver != SCHEMA_VERSION:
        raise integrity_error(f"{field}.version", f"Invalid ControlRequestRecord version ({ver!r}).")
    rid = data.get("request_id")
    if not isinstance(rid, str) or isinstance(rid, Enum) or not rid.strip():
        raise integrity_error(f"{field}.request_id", "ControlRequestRecord request_id must be a non-empty string.")
    kind = data.get("kind")
    if not isinstance(kind, str) or isinstance(kind, Enum) or kind not in ("checkpoint", "stop"):
        raise integrity_error(f"{field}.kind", "ControlRequestRecord has unsupported kind.")
    status_raw = data.get("status")
    if not isinstance(status_raw, str) or isinstance(status_raw, Enum):
        raise integrity_error(f"{field}.status", "ControlRequestRecord status must be a string.")
    try:
        status_enum = RequestStatus(status_raw)
    except ValueError as exc:
        raise integrity_error(f"{field}.status", "ControlRequestRecord has unsupported status.") from exc
    created_at = data.get("created_at_utc")
    updated_at = data.get("updated_at_utc")
    if (
        not isinstance(created_at, str)
        or isinstance(created_at, Enum)
        or not isinstance(updated_at, str)
        or isinstance(updated_at, Enum)
    ):
        raise integrity_error(field, "ControlRequestRecord timestamps must be strings.")
    reason = data.get("reason")
    if reason is not None and (not isinstance(reason, str) or isinstance(reason, Enum)):
        raise integrity_error(f"{field}.reason", "ControlRequestRecord reason must be a string or null.")
    snapshot_id = data.get("snapshot_id")
    if snapshot_id is not None and (not isinstance(snapshot_id, str) or isinstance(snapshot_id, Enum)):
        raise integrity_error(f"{field}.snapshot_id", "ControlRequestRecord snapshot_id must be a string or null.")
    cseq = data.get("commit_seq")
    if cseq is not None and (isinstance(cseq, (bool, Enum)) or not isinstance(cseq, int) or cseq < 0):
        raise integrity_error(
            f"{field}.commit_seq",
            "ControlRequestRecord commit_seq must be a non-negative integer or null.",
        )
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
        raise integrity_error(field, f"Invalid ControlRequestRecord ({type(exc).__name__}).") from exc
