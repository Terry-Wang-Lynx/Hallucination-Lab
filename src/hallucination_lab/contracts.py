"""Data shared by the public API, computation and storage.

The module uses only the standard library, so even checking a saved run works
without loading a numerical backend. Look for Request and Receipt at the API
boundary, PreparedProblem and LoopState in the engine, and CandidateEval and
Result in the exported history. Component protocols describe extension points.
Validation lives beside the records so readers and writers apply the same rules.
"""

from __future__ import annotations

import dataclasses
import datetime
from enum import Enum
from functools import partial
import hashlib
import json
import math
import os
import sys
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Collection, Final, Literal, Mapping, Protocol, Sequence, TypeAlias, runtime_checkable

# ---------------------------------------------------------------------------
# Fundamental aliases and array Protocols (zero backend coupling)
# ---------------------------------------------------------------------------

SCHEMA_VERSION: Final[int] = 1
DISTOGRAM_BIN_ENDPOINT_CONVENTION: Final[str] = "left_open_right_closed_project_convention"

VarId: TypeAlias = str
StateId: TypeAlias = str
ChainId: TypeAlias = str
BusinessEntityId: TypeAlias = str
PyTree: TypeAlias = Any


@runtime_checkable
class ArrayLike(Protocol):
    """Lightweight backend-agnostic array Protocol."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> Any: ...


FloatArray: TypeAlias = ArrayLike
IntArray: TypeAlias = ArrayLike
BoolArray: TypeAlias = ArrayLike
DesignVars: TypeAlias = Mapping[VarId, FloatArray]
DesignGrads: TypeAlias = Mapping[VarId, FloatArray]


def _to_canonical_jsonable(value: Any) -> Any:
    """Convert nested Mapping/MappingProxyType/tuple values into canonical JSON data."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(k): _to_canonical_jsonable(value[k]) for k in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_to_canonical_jsonable(v) for v in value]
    raise TypeError(f"Value of type {type(value).__name__} is not canonical-JSON serializable.")


def freeze_json_value(value: Any) -> Any:
    """Recursively freeze Mapping/list payloads into immutable MappingProxyType/tuple."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): freeze_json_value(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(freeze_json_value(v) for v in value)
    raise TypeError(f"Cannot freeze non-JSON-compatible value of type {type(value).__name__}.")


def thaw_json_value(value: Any) -> Any:
    """Recursively thaw frozen MappingProxyType/tuple or plain JSON values into fresh mutable dict/list copies."""
    active_ids: set[int] = set()

    def _walk(v: Any) -> Any:
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        if isinstance(v, Enum):
            return v
        if isinstance(v, Mapping):
            obj_id = id(v)
            if obj_id in active_ids:
                raise ValueError("Cyclic mapping cannot be thawed.")
            active_ids.add(obj_id)
            try:
                return {str(k): _walk(val) for k, val in v.items()}
            finally:
                active_ids.discard(obj_id)
        if isinstance(v, (tuple, list)):
            obj_id = id(v)
            if obj_id in active_ids:
                raise ValueError("Cyclic sequence cannot be thawed.")
            active_ids.add(obj_id)
            try:
                return [_walk(item) for item in v]
            finally:
                active_ids.discard(obj_id)
        raise TypeError(f"Cannot thaw non-JSON-compatible value of type {type(v).__name__}.")

    return _walk(value)


def validate_path_value(
    value: Any,
) -> tuple[str | None, Literal["type", "empty", "nul", "encoding"] | None]:
    """Validate OS path-value legality without arbitrary character blacklists.

    Preserves ``str``, ``os.PathLike`` (yielding ``str``), Unicode, spaces, and OS-legal
    ``surrogateescape`` bytes; rejects non-path types, empty/whitespace-only strings,
    embedded NUL bytes, and OS-unencodable strings.
    """
    if isinstance(value, bool) or not isinstance(value, (str, os.PathLike)):
        return None, "type"
    try:
        raw = os.fspath(value)
    except UnicodeEncodeError:
        return None, "encoding"
    except (TypeError, ValueError):
        return None, "type"
    if not isinstance(raw, str):
        return None, "type"
    if not raw.strip():
        return None, "empty"
    if "\x00" in raw:
        return None, "nul"
    try:
        os.fsencode(raw)
    except (UnicodeEncodeError, ValueError):
        return None, "encoding"
    return raw, None


def freeze_shallow_mapping(mapping: Mapping[Any, Any]) -> Mapping[Any, Any]:
    """Return an immutable shallow copy of a mapping via MappingProxyType."""
    return MappingProxyType(dict(mapping))


def sha256_canonical_json(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest from canonical JSON-serializable data."""
    canonical = _to_canonical_jsonable(payload)
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def to_canonical_json_value(
    value: Any,
    *,
    allow_enum: bool = False,
    strict_keys: bool = True,
) -> Any:
    """Recursively convert & validate a finite canonical JSON value without mutating input.

    Accepts nested ``Mapping``/``MappingProxyType`` (converted to sorted-key ``dict``) and
    ``tuple``/``list`` (converted to ``list``), preserving deep immutability of the source.
    Handles arbitrary-precision Python ``int`` without ``float()`` overflow and detects reference
    cycles cleanly. Exception messages are strictly type-level/static (zero raw key/value echo).
    """
    active_ids: set[int] = set()

    def _walk(v: Any) -> Any:
        if v is None or isinstance(v, bool):
            return v
        if isinstance(v, Enum):
            if not allow_enum:
                raise TypeError("Enum values are not permitted in strict canonical JSON metadata.")
            return _walk(v.value)
        if isinstance(v, int):
            return v
        if isinstance(v, float):
            if not math.isfinite(v):
                raise ValueError("Non-finite float value is not valid canonical JSON.")
            return v
        if isinstance(v, str):
            return v
        if isinstance(v, Mapping):
            obj_id = id(v)
            if obj_id in active_ids:
                raise ValueError("Cyclic mapping is not valid canonical JSON.")
            active_ids.add(obj_id)
            try:
                raw_items = list(v.items())
                if strict_keys:
                    for k, _ in raw_items:
                        if not isinstance(k, str) or isinstance(k, Enum):
                            raise TypeError(
                                f"Canonical JSON mapping keys must be plain str, got {type(k).__name__}."
                            )
                    raw_items.sort(key=lambda kv: kv[0])
                    return {k: _walk(val) for k, val in raw_items}
                raw_items.sort(key=lambda kv: (str(kv[0]), type(kv[0]).__name__))
                return {str(k): _walk(val) for k, val in raw_items}
            finally:
                active_ids.discard(obj_id)
        if isinstance(v, (tuple, list)):
            obj_id = id(v)
            if obj_id in active_ids:
                raise ValueError("Cyclic sequence is not valid canonical JSON.")
            active_ids.add(obj_id)
            try:
                return [_walk(item) for item in v]
            finally:
                active_ids.discard(obj_id)
        raise TypeError(f"Value of type {type(v).__name__} is not canonical-JSON serializable.")

    return _walk(value)


def validate_canonical_json_mapping(
    mapping: Any,
    *,
    field: str = "params",
    allow_enum: bool = False,
) -> dict[str, Any]:
    """Validate a deep finite canonical JSON mapping and return a fresh plain ``dict``.

    Shared authoritative validator for ``contracts.py`` metadata records and ``core/loss.py`` /
    ``core/optimizer.py`` host validators. Accepts nested ``MappingProxyType`` and ``tuple``
    values without mutating the input. Raises ``TypeError`` or ``ValueError`` with static
    type-level messages (no raw user keys or secret values echoed).
    """
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{field} must be a mapping, got {type(mapping).__name__}.")
    plain = to_canonical_json_value(mapping, allow_enum=allow_enum, strict_keys=True)
    assert isinstance(plain, dict)
    try:
        json.dumps(
            plain,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} is not finite canonical JSON ({type(exc).__name__}).") from exc
    return plain


def canonical_typed_json_equal(left: Any, right: Any) -> bool:
    """Canonical JSON-typed equality separating ``bool`` strictly from numeric ``int``/``float``.

    Disjoint JSON domains: ``None`` | ``bool`` | finite number (``int``/``float``) | plain ``str`` |
    array (``list``/``tuple``) | object (``Mapping`` with plain ``str`` keys). Cycle-safe and
    overflow-safe on arbitrary-precision Python ``int``. Never mutates inputs.
    """
    active_left: set[int] = set()
    active_right: set[int] = set()

    def _eq(a: Any, b: Any) -> bool:
        if isinstance(a, Enum) or isinstance(b, Enum):
            return False
        if a is None or b is None:
            return a is None and b is None
        if isinstance(a, bool) or isinstance(b, bool):
            return isinstance(a, bool) and isinstance(b, bool) and (a is b)
        if isinstance(a, (int, float)) or isinstance(b, (int, float)):
            if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
                return False
            if isinstance(a, float) and not math.isfinite(a):
                return False
            if isinstance(b, float) and not math.isfinite(b):
                return False
            return bool(a == b)
        if isinstance(a, str) or isinstance(b, str):
            return isinstance(a, str) and isinstance(b, str) and (a == b)
        if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
            if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))):
                return False
            if len(a) != len(b):
                return False
            id_a, id_b = id(a), id(b)
            if id_a in active_left or id_b in active_right:
                return False
            active_left.add(id_a)
            active_right.add(id_b)
            try:
                return all(_eq(x, y) for x, y in zip(a, b))
            finally:
                active_left.discard(id_a)
                active_right.discard(id_b)
        if isinstance(a, Mapping) or isinstance(b, Mapping):
            if not (isinstance(a, Mapping) and isinstance(b, Mapping)):
                return False
            if len(a) != len(b):
                return False
            id_a, id_b = id(a), id(b)
            if id_a in active_left or id_b in active_right:
                return False
            active_left.add(id_a)
            active_right.add(id_b)
            try:
                keys_a: set[str] = set()
                for k in a.keys():
                    if not isinstance(k, str) or isinstance(k, Enum):
                        return False
                    keys_a.add(k)
                keys_b: set[str] = set()
                for k in b.keys():
                    if not isinstance(k, str) or isinstance(k, Enum):
                        return False
                    keys_b.add(k)
                if keys_a != keys_b:
                    return False
                return all(_eq(a[k], b[k]) for k in keys_a)
            finally:
                active_left.discard(id_a)
                active_right.discard(id_b)
        return False

    return _eq(left, right)


# Persisted schema scalars must be plain JSON values. General numeric
# checks below also accept scalar subclasses, but never count True as 1.
def _is_plain_str(value: Any) -> bool:
    return isinstance(value, str) and not isinstance(value, Enum)


def _is_nonempty_plain_str(value: Any) -> bool:
    return _is_plain_str(value) and bool(value.strip())


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and not isinstance(value, Enum)


def _is_strict_finite_real(value: Any) -> bool:
    return (
        not isinstance(value, (bool, Enum))
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _is_nonbool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real_strict(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _validate_hard_aa_ids_sequence(
    raw_seq: Any,
    *,
    var_id: str,
    allow_array_like: bool = True,
) -> tuple[int, ...]:
    """Validate 1D hard AA id sequence without importing NumPy/JAX or per-element GPU sync.

    - Real 1D integer arrays (``np.ndarray`` / ``jax.Array`` with ``.dtype`` & ``.ndim``):
      validated via ``dtype.kind in ("i", "u")`` and ``ndim == 1``, then converted once via
      ``.tolist()`` (rejecting ``bool``/``np.bool_`` ``kind=='b'``, floats ``kind=='f'``,
      bfloat16 ``kind=='V'``, strings/objects, and non-1D arrays).
    - Python/JSON sequences: elementwise strict non-bool ``int`` check (rejecting ``bool``,
      ``np.bool_``, ``float``, ``str``, ``Enum``; accepting 0-D integer array scalars when
      ``allow_array_like=True``).
    """
    if allow_array_like and hasattr(raw_seq, "dtype") and hasattr(raw_seq, "ndim"):
        ndim = getattr(raw_seq, "ndim", None)
        if not _is_strict_int(ndim) or ndim != 1:
            raise ValueError(
                f"HardDecision.var_hard_aa_ids[{var_id!r}] array must be 1D, got ndim={ndim!r}."
            )
        dtype = getattr(raw_seq, "dtype", None)
        kind = getattr(dtype, "kind", None)
        if kind not in ("i", "u"):
            raise ValueError(
                f"HardDecision.var_hard_aa_ids[{var_id!r}] array must have integer dtype, got {dtype!r}."
            )
        tolist_fn = getattr(raw_seq, "tolist", None)
        if not callable(tolist_fn):
            raise ValueError(
                f"HardDecision.var_hard_aa_ids[{var_id!r}] array lacks tolist()."
            )
        raw_list = tolist_fn()
        if not isinstance(raw_list, list):
            raise ValueError(
                f"HardDecision.var_hard_aa_ids[{var_id!r}] array tolist() did not yield a 1D list."
            )
        return tuple(raw_list)

    if isinstance(raw_seq, (str, bytes, bytearray, Mapping)) or not isinstance(raw_seq, Sequence):
        raise ValueError(
            f"HardDecision.var_hard_aa_ids[{var_id!r}] must be a 1D integer sequence, got {type(raw_seq).__name__}."
        )
    out: list[int] = []
    for elem in raw_seq:
        if _is_strict_int(elem):
            out.append(elem)
        elif allow_array_like and hasattr(elem, "dtype") and hasattr(elem, "ndim"):
            e_ndim = getattr(elem, "ndim", None)
            e_dtype = getattr(elem, "dtype", None)
            e_kind = getattr(e_dtype, "kind", None)
            if not _is_strict_int(e_ndim) or e_ndim != 0 or e_kind not in ("i", "u"):
                raise ValueError(
                    f"HardDecision.var_hard_aa_ids[{var_id!r}] elements must be strict integers (not bool/float), got {e_dtype!r}."
                )
            item_fn = getattr(elem, "item", None)
            if not callable(item_fn):
                raise ValueError(
                    f"HardDecision.var_hard_aa_ids[{var_id!r}] scalar lacks item()."
                )
            scalar_val = item_fn()
            if not _is_strict_int(scalar_val):
                raise ValueError(
                    f"HardDecision.var_hard_aa_ids[{var_id!r}] scalar did not yield strict int."
                )
            out.append(scalar_val)
        else:
            raise ValueError(
                f"HardDecision.var_hard_aa_ids[{var_id!r}] elements must be strict integers (not bool/float/str), got {type(elem).__name__}."
            )
    return tuple(out)


_VALID_SCOPE_COMPLETED_RE = re.compile(r"^completed_full_trajectory\[0\.\.(\d+)\]$")
_VALID_SCOPE_STOPPED_PARTIAL_RE = re.compile(r"^stopped_early_partial_trajectory\[0\.\.(\d+)\]$")


def _parse_known_production_valid_scope(vscope: str) -> tuple[str, int | None] | None:
    """Recognize ONLY the 4 known ``results.py`` production coverage markers (non-allowlist).

    Arbitrary custom non-empty ``valid_scope`` strings return ``None`` and remain accepted.
    """
    m_comp = _VALID_SCOPE_COMPLETED_RE.match(vscope)
    if m_comp is not None:
        return ("completed_full", int(m_comp.group(1)))
    m_stop = _VALID_SCOPE_STOPPED_PARTIAL_RE.match(vscope)
    if m_stop is not None:
        return ("stopped_partial", int(m_stop.group(1)))
    if vscope == "stopped_early_incomplete_evals":
        return ("stopped_incomplete", None)
    if vscope == "incomplete_unconfirmed":
        return ("incomplete_unconfirmed", None)
    return None


def _require_non_empty_str(name: str, value: Any) -> None:
    if not isinstance(value, str) or isinstance(value, Enum) or not value.strip():
        raise ValueError(f"{name} must be a non-empty non-blank str.")


def _validate_and_freeze_term_descriptions(term_descriptions: Any) -> Mapping[str, str]:
    if not isinstance(term_descriptions, Mapping):
        raise TypeError(
            f"term_descriptions must be a mapping, got {type(term_descriptions).__name__}."
        )
    frozen: dict[str, str] = {}
    for k, v in term_descriptions.items():
        if not isinstance(k, str) or isinstance(k, Enum) or not k.strip():
            raise ValueError("term_descriptions keys must be non-empty non-blank str.")
        if not isinstance(v, str) or isinstance(v, Enum) or not v.strip():
            raise ValueError("term_descriptions values must be non-empty non-blank str.")
        frozen[k] = v
    return MappingProxyType(frozen)


def _require_finite_positive(name: str, value: float) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}.")


def _require_unit_interval(name: str, value: float) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or not (0.0 <= float(value) <= 1.0)
    ):
        raise ValueError(f"{name} must be a finite float in [0, 1], got {value!r}.")


def _verify_or_set_digest(obj: Any, field_name: str, expected: str) -> None:
    provided = getattr(obj, field_name)
    if not provided:
        object.__setattr__(obj, field_name, expected)
    elif provided != expected:
        raise ValueError(
            f"{type(obj).__name__}.{field_name} mismatch: got {provided!r}, expected {expected!r}."
        )


# ---------------------------------------------------------------------------
# Enums, Literals, Errors, and Diagnostics
# ---------------------------------------------------------------------------

class ErrorCode(str, Enum):
    """Canonical error categories matching precedence order."""

    USAGE = "USAGE"
    READ = "READ"
    CONFIG = "CONFIG"
    CONTRACT = "CONTRACT"
    INTEGRITY = "INTEGRITY"
    DESTINATION = "DESTINATION"
    EXECUTION = "EXECUTION"
    INTERNAL = "INTERNAL"


ERROR_EXIT_CODES: Final[dict[ErrorCode, int]] = {
    ErrorCode.USAGE: 2,
    ErrorCode.READ: 3,
    ErrorCode.CONFIG: 2,
    ErrorCode.CONTRACT: 4,
    ErrorCode.INTEGRITY: 4,
    ErrorCode.DESTINATION: 3,
    ErrorCode.EXECUTION: 5,
    ErrorCode.INTERNAL: 1,
}


class RunStatus(str, Enum):
    """Canonical job lifecycle states."""

    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    STOPPED = "STOPPED"
    INTERRUPTED = "INTERRUPTED"
    FAILED = "FAILED"


class RequestStatus(str, Enum):
    """Canonical operation request states."""

    ACCEPTED = "ACCEPTED"
    DONE = "DONE"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


DiffKind: TypeAlias = Literal["analytic", "surrogate", "detached"]
AtomicFeatureMode: TypeAlias = Literal["dynamic_argmax", "fixed_x"]
SeqRepMode: TypeAlias = Literal["logits", "soft", "hard"]
RecycleGradMode: TypeAlias = Literal["full", "last_only"]
BiasPlacement: TypeAlias = Literal["pre_temp", "post_temp"]
DiscreteProjectionMode: TypeAlias = Literal["logits_argmax", "probs_argmax"]
SteBackend: TypeAlias = Literal["softmax", "identity", "none"]
SeqChannelSource: TypeAlias = Literal["pseudo", "soft", "pssm", "hard_ste", "hard_stop"]
EvalDirection: TypeAlias = Literal["minimize", "maximize"]
EvalRngPolicy: TypeAlias = Literal["fixed", "per_step"]
MultistateVjpMode: TypeAlias = Literal["auto", "joint", "two_pass"]
ModelWeightsStorageDtype: TypeAlias = Literal["native_mixed_bf16_fp32", "float32", "float64"]
ModelComputeDtype: TypeAlias = Literal["bfloat16", "float32", "float64"]
FloatDtypeName: TypeAlias = Literal["float32", "float64", "bfloat16"]
MatmulPrecision: TypeAlias = Literal["default", "highest"]
FlashAttentionImpl: TypeAlias = Literal["triton", "xla"]
MsaSamplingMode: TypeAlias = Literal["af3", "fixed"]
VALID_MSA_SAMPLING_MODES: Final[frozenset[str]] = frozenset({"af3", "fixed"})
ComputeBackend: TypeAlias = Literal["native", "pr2_m1", "pr2_m2"]
VALID_COMPUTE_BACKENDS: Final[frozenset[str]] = frozenset({"native", "pr2_m1", "pr2_m2"})
ACCELERATED_COMPUTE_BACKENDS: Final[frozenset[str]] = frozenset({"pr2_m1", "pr2_m2"})
PrecisionTier: TypeAlias = Literal["native", "balanced", "fast"]
VALID_PRECISION_TIERS: Final[frozenset[str]] = frozenset({"native", "balanced", "fast"})
Implementation: TypeAlias = Literal["native", "balanced_jax", "balanced_cuda", "fast"]
VALID_IMPLEMENTATIONS: Final[frozenset[str]] = frozenset({
    "native", "balanced_jax", "balanced_cuda", "fast"
})
CUDA_IMPLEMENTATIONS: Final[frozenset[str]] = frozenset({"balanced_cuda", "fast"})
# Omitting both tier and implementation selects balanced_cuda + TF32 + Auto
# (FP16/BF16 non-diff recycle prefix, TF32 diff last-recycle fwd/bwd, FP32 vars/loss/optimizer).
DEFAULT_PRECISION_TIER: Final[PrecisionTier] = "balanced"
DEFAULT_IMPLEMENTATION: Final[Implementation] = "balanced_cuda"
# Explicit precision switch for the differentiable / last-recycle SBP CUDA trunk pass
# (libsbp_af3_grad_r10.so). Controls BOTH forward and backward precision of that CUDA
# pass (not backward-only). Valid only for CUDA implementations ('balanced_cuda', 'fast');
# None selects 'tf32' on balanced_cuda and 'bf16' on advanced fast.
CudaGradPrecision: TypeAlias = Literal["bf16", "tf32", "fp32"]
VALID_CUDA_GRAD_PRECISIONS: Final[frozenset[str]] = frozenset({"bf16", "tf32", "fp32"})
DEFAULT_CUDA_GRAD_PRECISION: Final[CudaGradPrecision] = "tf32"
LEGACY_DEFAULT_CUDA_GRAD_PRECISION: Final[CudaGradPrecision] = "bf16"
ExecutionMode: TypeAlias = Literal["auto", "speed", "memory"]
VALID_EXECUTION_MODES: Final[frozenset[str]] = frozenset({"auto", "speed", "memory"})


def default_cuda_grad_precision_for_implementation(
    implementation: Implementation | str | None,
) -> CudaGradPrecision | None:
    """Return the canonical default CUDA differentiable-pass precision for an implementation."""
    if implementation == "balanced_cuda":
        return "tf32"
    if implementation == "fast":
        return "bf16"
    return None


def normalize_cuda_grad_precision(
    raw: Any,
    *,
    implementation: Implementation | None = None,
    strict_lower: bool = False,
) -> CudaGradPrecision | None:
    """Validate and normalize explicit CUDA differentiable/last-recycle precision.

    Controls BOTH forward and backward precision of the SBP CUDA differentiable pass.
    Returns ``None`` when ``raw is None``; rejects non-``None`` values on non-CUDA
    implementations (``native``, ``balanced_jax``) when ``implementation`` is given.
    """
    if raw is None:
        return None
    val = getattr(raw, "name", raw) if not strict_lower and not isinstance(raw, str) else raw
    if not isinstance(val, str):
        raise ValueError(
            f"cuda_grad_precision must be one of {sorted(VALID_CUDA_GRAD_PRECISIONS)} or None, got {raw!r}."
        )
    norm = val if strict_lower else val.strip().lower()
    if norm not in VALID_CUDA_GRAD_PRECISIONS:
        raise ValueError(
            f"cuda_grad_precision must be one of {sorted(VALID_CUDA_GRAD_PRECISIONS)} or None, got {raw!r}."
        )
    if implementation is not None and implementation not in CUDA_IMPLEMENTATIONS:
        raise ValueError(
            f"cuda_grad_precision={norm!r} is only valid for CUDA implementations "
            f"{sorted(CUDA_IMPLEMENTATIONS)}, not implementation={implementation!r}."
        )
    return norm  # type: ignore[return-value]


def resolve_adapter_cuda_grad_precision(
    adapter: Any,
    *,
    implementation: Implementation | None = None,
) -> CudaGradPrecision | None:
    """Resolve an adapter's canonical CUDA grad precision uniformly across all entrypoints.

    Single source of truth shared by ``core/loss.py``, ``core/engine.py``, ``runtime.py``,
    and ``api.py`` so live runtimes, injected adapters, init-fallback adapters, and
    no-weights resume probes agree on precision identity.
    """
    raw_ekp = getattr(adapter, "effective_kernel_policy", None)
    if callable(raw_ekp):
        raw_ekp = raw_ekp()

    eff_impl: Implementation | None = implementation
    if eff_impl is None:
        raw_impl = getattr(adapter, "implementation", None)
        if isinstance(raw_impl, str) and raw_impl in VALID_IMPLEMENTATIONS:
            eff_impl = raw_impl  # type: ignore[assignment]
        else:
            ekp_impl = (
                raw_ekp.get("execution", {}).get("implementation")
                if isinstance(raw_ekp, Mapping) and isinstance(raw_ekp.get("execution"), Mapping)
                else None
            )
            if isinstance(ekp_impl, str) and ekp_impl in VALID_IMPLEMENTATIONS:
                eff_impl = ekp_impl  # type: ignore[assignment]
            else:
                raw_tier = getattr(adapter, "precision_tier", None)
                if raw_tier is None:
                    raw_pol = getattr(adapter, "precision_policy", None)
                    raw_tier = getattr(raw_pol, "tier", None)
                if isinstance(raw_tier, str) and raw_tier in VALID_PRECISION_TIERS:
                    eff_impl = default_implementation_for_tier(raw_tier)  # type: ignore[arg-type]

    # Check explicit public attribute first (preserved even for non-CUDA so callers can reject it).
    raw_attr = getattr(adapter, "cuda_grad_precision", None)
    attr_norm: CudaGradPrecision | None = (
        normalize_cuda_grad_precision(raw_attr) if raw_attr is not None else None
    )

    ekp_norm: CudaGradPrecision | None = None
    if isinstance(raw_ekp, Mapping):
        ekp_cb = raw_ekp.get("compute_backend")
        if isinstance(ekp_cb, Mapping) and ekp_cb.get("cuda_grad_precision") is not None:
            ekp_norm = normalize_cuda_grad_precision(ekp_cb["cuda_grad_precision"])
        else:
            ekp_exec = raw_ekp.get("execution")
            if isinstance(ekp_exec, Mapping) and ekp_exec.get("actual_cuda_grad_precision") is not None:
                ekp_norm = normalize_cuda_grad_precision(ekp_exec["actual_cuda_grad_precision"])

    if attr_norm is not None:
        if ekp_norm is not None and ekp_norm != attr_norm:
            raise ValueError(
                "Adapter cuda_grad_precision disagrees with effective_kernel_policy CUDA grad precision."
            )
        return attr_norm

    if eff_impl is not None and eff_impl not in CUDA_IMPLEMENTATIONS:
        return None

    rt = getattr(adapter, "_fast_cuda_runtime", None)
    if rt is not None and getattr(rt, "grad_precision", None) is not None:
        rt_norm = normalize_cuda_grad_precision(rt.grad_precision)
        if ekp_norm is not None and ekp_norm != rt_norm:
            raise ValueError(
                "Adapter runtime grad_precision disagrees with effective_kernel_policy CUDA grad precision."
            )
        return rt_norm

    prof = getattr(adapter, "_cuda_profile", None)
    if prof is not None and getattr(prof, "grad_precision", None) is not None:
        prof_norm = normalize_cuda_grad_precision(prof.grad_precision)
        if ekp_norm is not None and ekp_norm != prof_norm:
            raise ValueError(
                "Adapter profile grad_precision disagrees with effective_kernel_policy CUDA grad precision."
            )
        return prof_norm

    if ekp_norm is not None:
        return ekp_norm

    if eff_impl in CUDA_IMPLEMENTATIONS:
        return default_cuda_grad_precision_for_implementation(eff_impl)
    return None


def default_implementation_for_tier(tier: PrecisionTier) -> Implementation:
    """Return the default implementation for a precision tier."""
    if tier == "native":
        return "native"
    if tier == "balanced":
        return "balanced_cuda"
    if tier == "fast":
        return "fast"
    raise ValueError(f"precision_tier must be one of {sorted(VALID_PRECISION_TIERS)}, got {tier!r}.")


def legacy_default_implementation_for_tier(tier: PrecisionTier) -> Implementation:
    """Resolve an older snapshot that omits model.implementation."""
    if tier == "native":
        return "native"
    if tier == "balanced":
        return "balanced_jax"
    if tier == "fast":
        return "fast"
    raise ValueError(f"precision_tier must be one of {sorted(VALID_PRECISION_TIERS)}, got {tier!r}.")


def tier_for_implementation(implementation: Implementation) -> PrecisionTier:
    """Return the precision tier corresponding to an implementation identifier."""
    if implementation == "native":
        return "native"
    if implementation in ("balanced_jax", "balanced_cuda"):
        return "balanced"
    if implementation == "fast":
        return "fast"
    raise ValueError(
        f"implementation must be one of {sorted(VALID_IMPLEMENTATIONS)}, got {implementation!r}."
    )


def resolve_tier_and_implementation(
    *,
    precision_tier: PrecisionTier | None = None,
    implementation: Implementation | None = None,
) -> tuple[PrecisionTier, Implementation]:
    """Validate and resolve ``(precision_tier, implementation)`` with zero silent overrides."""
    if precision_tier is not None and (
        not isinstance(precision_tier, str) or precision_tier not in VALID_PRECISION_TIERS
    ):
        raise ValueError(
            f"precision_tier must be one of {sorted(VALID_PRECISION_TIERS)}, got {precision_tier!r}."
        )
    if implementation is not None and (
        not isinstance(implementation, str) or implementation not in VALID_IMPLEMENTATIONS
    ):
        raise ValueError(
            f"implementation must be one of {sorted(VALID_IMPLEMENTATIONS)}, got {implementation!r}."
        )
    if implementation is None:
        eff_tier: PrecisionTier = DEFAULT_PRECISION_TIER if precision_tier is None else precision_tier
        return eff_tier, default_implementation_for_tier(eff_tier)
    expected_tier = tier_for_implementation(implementation)
    if precision_tier is not None and precision_tier != expected_tier:
        raise ValueError(
            f"Conflicting precision_tier={precision_tier!r} and implementation={implementation!r}: "
            f"implementation={implementation!r} belongs to precision tier {expected_tier!r}."
        )
    return expected_tier, implementation

# XLA flags for deterministic compilation across fresh processes
# - xla_allow_excess_precision=false: removes BF16 excess-precision rounding drift across graphs.
# - xla_gpu_autotune_level=0 + xla_gpu_deterministic_ops=true: removes autotuning nondeterminism
#   across independent empty-cache cold compilations.
# - xla_gpu_enable_triton_gemm=false: avoids un-tuned Triton GEMM slowdown under autotune_level=0.
DETERMINISTIC_XLA_FLAGS: Final[tuple[str, ...]] = (
    "--xla_allow_excess_precision=false",
    "--xla_gpu_autotune_level=0",
    "--xla_gpu_deterministic_ops=true",
    "--xla_gpu_enable_triton_gemm=false",
)
_XLA_DETERMINISM_CONFIGURED_BEFORE_JAX: bool = False
_XLA_DETERMINISM_CONFIGURE_ATTEMPTED: bool = False
_XLA_DETERMINISM_JAX_LOADED_AT_CONFIG: bool = False


def _parse_xla_flag_map(raw_flags: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for tok in raw_flags.split():
        if tok.startswith("--"):
            if "=" in tok:
                k, v = tok.split("=", 1)
                parsed[k] = v
            else:
                parsed[tok] = ""
    return parsed


def configure_deterministic_xla_flags() -> dict[str, Any]:
    """Request deterministic XLA flags in ``XLA_FLAGS`` strictly before first ``import jax``.

    Pure stdlib helper:
    - Never mutates ``HOME``, ``home``, ``CODEX_HOME``, or cache env vars.
    - Respects any user-supplied flag of the same name already present in ``XLA_FLAGS``
      and flags conflicts honestly rather than silently overwriting or claiming determinism.
    - If ``jax`` is already imported, does NOT mutate ``XLA_FLAGS`` and honestly marks
      runtime verification status as unknown (since XLA parses env flags before backend init).
    """
    global _XLA_DETERMINISM_CONFIGURED_BEFORE_JAX
    global _XLA_DETERMINISM_CONFIGURE_ATTEMPTED
    global _XLA_DETERMINISM_JAX_LOADED_AT_CONFIG
    _XLA_DETERMINISM_CONFIGURE_ATTEMPTED = True
    jax_loaded = "jax" in sys.modules
    current = os.environ.get("XLA_FLAGS", "").strip()
    existing_map = _parse_xla_flag_map(current)
    added: list[str] = []
    if not jax_loaded:
        missing = [
            flag for flag in DETERMINISTIC_XLA_FLAGS
            if flag.split("=", 1)[0] not in existing_map
        ]
        if missing:
            parts = [current] if current else []
            parts.extend(missing)
            os.environ["XLA_FLAGS"] = " ".join(parts)
            added = missing
        _XLA_DETERMINISM_CONFIGURED_BEFORE_JAX = True
    elif not _XLA_DETERMINISM_CONFIGURED_BEFORE_JAX:
        _XLA_DETERMINISM_JAX_LOADED_AT_CONFIG = True
    state = inspect_xla_determinism_state()
    state["added_flags"] = added
    return state


def inspect_xla_determinism_state() -> dict[str, Any]:
    """Honest pure-stdlib inspection of ``XLA_FLAGS`` request vs verified pre-JAX activation.

    ``os.environ['XLA_FLAGS']`` is only an environment request: if ``jax`` was already
    imported before configuration, XLA runtime activation cannot be inferred from ``XLA_FLAGS``
    alone and ``effective_state_verified`` is reported as ``False`` with an explicit warning.
    """
    current = os.environ.get("XLA_FLAGS", "").strip()
    env_map = _parse_xla_flag_map(current)
    requested_match: dict[str, bool] = {}
    conflicting: dict[str, str] = {}
    for flag in DETERMINISTIC_XLA_FLAGS:
        k, expected_v = flag.split("=", 1)
        if k in env_map:
            if env_map[k] == expected_v:
                requested_match[flag] = True
            else:
                requested_match[flag] = False
                conflicting[k] = env_map[k]
        else:
            requested_match[flag] = False

    jax_loaded = "jax" in sys.modules
    all_env_match = all(requested_match.values())
    if conflicting:
        status = "conflicting_user_xla_flags"
        verified = False
        warning: str | None = (
            "User XLA_FLAGS overrides conflict with deterministic compilation flags; "
            "cold-compile determinism is NOT guaranteed."
        )
    elif _XLA_DETERMINISM_CONFIGURED_BEFORE_JAX and all_env_match:
        status = "configured_before_jax_import"
        verified = True
        warning = None
    elif jax_loaded and not _XLA_DETERMINISM_CONFIGURED_BEFORE_JAX:
        status = "unknown_jax_imported_before_configuration"
        verified = False
        warning = (
            "JAX was already imported before configure_deterministic_xla_flags(); "
            "XLA_FLAGS env alone cannot prove backend deterministic flags took effect."
        )
    else:
        status = "not_configured"
        verified = False
        warning = "Deterministic XLA flags have not been configured before JAX import."

    return {
        "status": status,
        "configured_before_jax_import": bool(_XLA_DETERMINISM_CONFIGURED_BEFORE_JAX),
        "configure_attempted": bool(_XLA_DETERMINISM_CONFIGURE_ATTEMPTED),
        "jax_already_imported": jax_loaded,
        "required_flags": list(DETERMINISTIC_XLA_FLAGS),
        "requested_in_env_flags": requested_match,
        "requested_in_env_all_match": all_env_match,
        "conflicting_flags": conflicting,
        "effective_state_verified": verified,
        "warning": warning,
        "requested_xla_flags_env": current,
    }


JAX_ALLOCATOR_ENV_VAR: Final[str] = "XLA_PYTHON_CLIENT_ALLOCATOR"
JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR: Final[str] = "platform"
_JAX_ALLOCATOR_CONFIGURED_BEFORE_JAX: bool = False
_JAX_ALLOCATOR_CONFIGURED_VALUE: str | None = None
_JAX_ALLOCATOR_CONFIGURED_SOURCE: str | None = None


def _is_jax_runtime_imported() -> bool:
    return ("jax" in sys.modules) or ("jaxlib" in sys.modules)


def inspect_jax_client_allocator_state(
    *,
    mixed_jax_and_cuda: bool = False,
    reason: str | None = None,
) -> dict[str, Any]:
    """Honest pure-stdlib inspection of ``XLA_PYTHON_CLIENT_ALLOCATOR`` vs JAX import state.

    Never mutates ``os.environ`` and never imports ``jax``.
    """
    jax_loaded = _is_jax_runtime_imported()
    raw_env = os.environ.get(JAX_ALLOCATOR_ENV_VAR)
    env_val = raw_env.strip() if isinstance(raw_env, str) and raw_env.strip() else None
    env_norm = env_val.lower() if env_val is not None else None
    preallocate_env = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE")

    latched_pre_jax = bool(
        _JAX_ALLOCATOR_CONFIGURED_BEFORE_JAX
        and _JAX_ALLOCATOR_CONFIGURED_VALUE is not None
        and (jax_loaded or env_norm == _JAX_ALLOCATOR_CONFIGURED_VALUE)
    )
    latched_val = _JAX_ALLOCATOR_CONFIGURED_VALUE if latched_pre_jax else None
    latched_src = _JAX_ALLOCATOR_CONFIGURED_SOURCE if latched_pre_jax else None

    warning: str | None = None
    if not mixed_jax_and_cuda:
        if env_norm is not None:
            if (
                latched_pre_jax
                and latched_val == env_norm
                and latched_src == "batch_mixed_backend_default"
            ):
                source = "batch_mixed_backend_default"
                status = "prior_batch_platform_active"
            else:
                source = "caller_env"
                status = "caller_env_preserved"
            effective_allocator = env_norm
            verified = bool(not jax_loaded or (latched_pre_jax and latched_val == env_norm))
        elif latched_pre_jax and latched_val is not None and jax_loaded:
            effective_allocator = latched_val
            source = latched_src or "prior_pre_jax_config"
            status = "prior_pre_jax_allocator_active"
            verified = True
        else:
            effective_allocator = "default_bfc"
            source = "jax_default"
            status = "default_unchanged"
            verified = not jax_loaded
    else:
        if (
            latched_pre_jax
            and latched_val == JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR
            and (jax_loaded or env_norm == JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR)
        ):
            effective_allocator = JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR
            source = latched_src or "batch_mixed_backend_default"
            status = (
                "configured_platform_before_jax_import"
                if source == "batch_mixed_backend_default"
                else "caller_env_platform_before_jax_import"
            )
            verified = True
        elif env_norm is not None:
            source = "caller_env"
            if env_norm == JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR:
                effective_allocator = JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR
                if not jax_loaded:
                    status = "caller_env_platform_before_jax_import"
                    verified = True
                else:
                    status = "caller_env_platform_jax_already_imported"
                    verified = False
                    warning = (
                        "XLA_PYTHON_CLIENT_ALLOCATOR='platform' is set in os.environ, "
                        "but JAX was already imported before batch startup; cannot verify it "
                        "took effect before JAX client initialization. Start a fresh process "
                        "or set XLA_PYTHON_CLIENT_ALLOCATOR=platform before importing jax."
                    )
            else:
                effective_allocator = env_norm
                status = "caller_override_preserved"
                verified = bool(not jax_loaded or (latched_pre_jax and latched_val == env_norm))
                warning = (
                    f"Caller explicitly set XLA_PYTHON_CLIENT_ALLOCATOR={env_val!r}; "
                    "batch preserved caller setting and did not override to 'platform'. "
                    "Mixed JAX+CUDA VRAM headroom is not guaranteed under non-platform allocators."
                )
        else:
            if not jax_loaded:
                effective_allocator = "default_bfc"
                source = "pending_batch_mixed_backend_default"
                status = "will_configure_platform_before_jax_import"
                verified = False
            else:
                effective_allocator = "unchanged_jax_already_initialized"
                source = "jax_already_initialized"
                status = "jax_already_initialized_cannot_switch"
                verified = False
                warning = (
                    "JAX was already imported/initialized before batch startup, so "
                    "XLA_PYTHON_CLIENT_ALLOCATOR=platform cannot be safely enabled in this "
                    "process. Start a fresh process or set XLA_PYTHON_CLIENT_ALLOCATOR=platform "
                    "before importing jax for mixed JAX+CUDA batches."
                )

    applied_by_batch = bool(
        latched_pre_jax
        and latched_src == "batch_mixed_backend_default"
        and latched_val == JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR
    )
    return {
        "env_var": JAX_ALLOCATOR_ENV_VAR,
        "env_value": env_val,
        "preallocate_env_value": preallocate_env,
        "mixed_jax_and_cuda": bool(mixed_jax_and_cuda),
        "recommended_allocator": (
            JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR if mixed_jax_and_cuda else "default_bfc"
        ),
        "effective_allocator": effective_allocator,
        "source": source,
        "status": status,
        "applied_by_batch": applied_by_batch,
        "jax_already_imported": jax_loaded,
        "configured_before_jax_import": latched_pre_jax,
        "effective_state_verified": bool(verified),
        "reason": reason,
        "warning": warning,
    }


def configure_jax_client_allocator(
    *,
    mixed_jax_and_cuda: bool,
    reason: str | None = None,
) -> dict[str, Any]:
    """Configure ``XLA_PYTHON_CLIENT_ALLOCATOR=platform`` strictly before first ``import jax``
    ONLY for batches that mix JAX (Native/balanced_jax/fallback) and native CUDA tasks.

    Pure stdlib helper:
    - Pure-CUDA and pure-JAX/Native batches are strict no-ops (never mutates ``os.environ``).
    - Respects any explicit caller-supplied ``XLA_PYTHON_CLIENT_ALLOCATOR`` setting without
      silently overwriting it.
    - If ``jax``/``jaxlib`` is already imported, never mutates ``os.environ`` and honestly
      reports that switching requires a fresh process or pre-import configuration.
    """
    global _JAX_ALLOCATOR_CONFIGURED_BEFORE_JAX
    global _JAX_ALLOCATOR_CONFIGURED_VALUE
    global _JAX_ALLOCATOR_CONFIGURED_SOURCE

    jax_loaded = _is_jax_runtime_imported()
    raw_env = os.environ.get(JAX_ALLOCATOR_ENV_VAR)
    env_val = raw_env.strip() if isinstance(raw_env, str) and raw_env.strip() else None

    if not mixed_jax_and_cuda:
        if not jax_loaded and env_val is None:
            _JAX_ALLOCATOR_CONFIGURED_BEFORE_JAX = False
            _JAX_ALLOCATOR_CONFIGURED_VALUE = None
            _JAX_ALLOCATOR_CONFIGURED_SOURCE = None
        return inspect_jax_client_allocator_state(mixed_jax_and_cuda=False, reason=reason)

    if env_val is not None:
        if not jax_loaded:
            _JAX_ALLOCATOR_CONFIGURED_BEFORE_JAX = True
            _JAX_ALLOCATOR_CONFIGURED_VALUE = env_val.lower()
            _JAX_ALLOCATOR_CONFIGURED_SOURCE = (
                "batch_mixed_backend_default"
                if (
                    _JAX_ALLOCATOR_CONFIGURED_SOURCE == "batch_mixed_backend_default"
                    and env_val.lower() == JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR
                )
                else "caller_env"
            )
    elif not jax_loaded:
        os.environ[JAX_ALLOCATOR_ENV_VAR] = JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR
        _JAX_ALLOCATOR_CONFIGURED_BEFORE_JAX = True
        _JAX_ALLOCATOR_CONFIGURED_VALUE = JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR
        _JAX_ALLOCATOR_CONFIGURED_SOURCE = "batch_mixed_backend_default"

    return inspect_jax_client_allocator_state(mixed_jax_and_cuda=True, reason=reason)


def resolve_default_precision_tier(
    *,
    explicit_precision_tier: bool,
    explicit_implementation: bool,
    explicit_cuda_grad_precision: bool,
    explicit_compute_backend: ComputeBackend | None,
) -> PrecisionTier:
    """Resolve omitted precision_tier uniformly across config, RunConfig, AF3Adapter, and resolve_execution_plan.

    Legacy backend-only callers that specify ``compute_backend`` (native | pr2_m1 | pr2_m2)
    while omitting ``precision_tier``, ``implementation``, and ``cuda_grad_precision`` keep the
    historical implicit ``native`` tier + requested backend instead of failing or silently
    switching ``pr2_m2`` onto CUDA TF32.
    """
    if (
        not explicit_precision_tier
        and not explicit_implementation
        and not explicit_cuda_grad_precision
        and explicit_compute_backend is not None
    ):
        return "native"
    return DEFAULT_PRECISION_TIER


def resolve_execution_plan(
    *,
    precision_tier: PrecisionTier | None = None,
    execution_mode: ExecutionMode = "auto",
    implementation: Implementation | None = None,
    explicit_compute_backend: ComputeBackend | None = None,
    explicit_precision_tier: bool = False,
    explicit_implementation: bool = False,
    cuda_grad_precision: Any = None,
    num_states: int | None = None,
    max_token_bucket: int | None = None,
    vjp_mode: MultistateVjpMode = "auto",
) -> dict[str, Any]:
    """Deterministically resolve ``(precision_tier, execution_mode)`` into concrete execution settings.

    Native keeps the AF3 reference path. For accelerated jobs with automatic
    gradients, speed uses a joint pass and memory uses two passes when
    there are multiple states. Auto uses a joint pass through two states and
    switches to two passes for three or more. An explicit vjp_mode wins.

    Older configs can select a low-level backend without specifying a tier.
    Keep that choice distinct from an explicitly requested native tier.
    """
    if precision_tier is None:
        if implementation is not None:
            if not isinstance(implementation, str) or implementation not in VALID_IMPLEMENTATIONS:
                raise ValueError(
                    f"implementation must be one of {sorted(VALID_IMPLEMENTATIONS)}, got {implementation!r}."
                )
            precision_tier = tier_for_implementation(implementation)
        else:
            precision_tier = resolve_default_precision_tier(
                explicit_precision_tier=bool(explicit_precision_tier),
                explicit_implementation=bool(explicit_implementation),
                explicit_cuda_grad_precision=(cuda_grad_precision is not None),
                explicit_compute_backend=explicit_compute_backend,
            )
    if not isinstance(precision_tier, str) or precision_tier not in VALID_PRECISION_TIERS:
        raise ValueError(
            f"precision_tier must be one of {sorted(VALID_PRECISION_TIERS)}, got {precision_tier!r}."
        )
    if not isinstance(execution_mode, str) or execution_mode not in VALID_EXECUTION_MODES:
        raise ValueError(
            f"execution_mode must be one of {sorted(VALID_EXECUTION_MODES)}, got {execution_mode!r}."
        )
    if explicit_compute_backend is not None and (
        not isinstance(explicit_compute_backend, str)
        or explicit_compute_backend not in VALID_COMPUTE_BACKENDS
    ):
        raise ValueError(
            f"compute_backend must be one of {sorted(VALID_COMPUTE_BACKENDS)}, got {explicit_compute_backend!r}."
        )
    _, eff_impl = resolve_tier_and_implementation(
        precision_tier=precision_tier,
        implementation=implementation,
    )
    norm_cgp = normalize_cuda_grad_precision(
        cuda_grad_precision,
        implementation=eff_impl,
    )
    eff_cgp: CudaGradPrecision | None = (
        (norm_cgp or default_cuda_grad_precision_for_implementation(eff_impl))
        if eff_impl in CUDA_IMPLEMENTATIONS
        else None
    )

    if precision_tier == "native":
        if explicit_compute_backend in ACCELERATED_COMPUTE_BACKENDS:
            if explicit_precision_tier or explicit_implementation:
                raise ValueError(
                    f"Explicit precision_tier='native' preserves the native reference path "
                    f"unchanged and cannot be combined with compute_backend={explicit_compute_backend!r}."
                )
            if execution_mode != "auto":
                raise ValueError(
                    f"precision_tier='native' with execution_mode={execution_mode!r} cannot be combined "
                    f"with explicit compute_backend={explicit_compute_backend!r}; Native mode keeps the "
                    "native path invariant under execution_mode."
                )
            eff_cb: ComputeBackend = explicit_compute_backend
            return {
                "precision_tier": precision_tier,
                "implementation": eff_impl,
                "execution_mode": execution_mode,
                "effective_compute_backend": eff_cb,
                "effective_cuda_grad_precision": eff_cgp,
                "remat_msa_stack": eff_cb == "pr2_m2",
                "remat_template": eff_cb == "pr2_m2",
                "effective_vjp_mode": vjp_mode,
                "accelerate_ref_conformers": True,
                "native_mode_compute_invariant": False,
                "auto_rule": "legacy_implicit_tier_explicit_compute_backend",
            }
        return {
            "precision_tier": precision_tier,
            "implementation": eff_impl,
            "execution_mode": execution_mode,
            "effective_compute_backend": "native",
            "effective_cuda_grad_precision": eff_cgp,
            "remat_msa_stack": False,
            "remat_template": False,
            "effective_vjp_mode": vjp_mode,
            "accelerate_ref_conformers": False,
            "native_mode_compute_invariant": True,
            "auto_rule": "native_pr1_invariant",
        }

    # precision_tier in ("balanced", "fast")
    if explicit_compute_backend == "native":
        raise ValueError(
            f"precision_tier={precision_tier!r} cannot be combined with explicit "
            "compute_backend='native'; refusing silent downgrade to native."
        )
    if execution_mode == "speed":
        mode_cb: ComputeBackend = "pr2_m2"
        eff_vjp: MultistateVjpMode = "joint" if vjp_mode == "auto" else vjp_mode
        auto_rule = "speed_pr2_m2_joint_vjp"
    elif execution_mode == "memory":
        mode_cb = "pr2_m2"
        if vjp_mode == "auto":
            eff_vjp = ("two_pass" if num_states >= 2 else "joint") if num_states is not None else "auto"
        else:
            eff_vjp = vjp_mode
        auto_rule = "memory_pr2_m2_two_pass_multistate"
    else:
        # auto: pr2_m2 single-level template+MSA remat; joint up to 2 states and two_pass for >=3 states.
        mode_cb = "pr2_m2"
        if vjp_mode == "auto":
            eff_vjp = ("two_pass" if num_states >= 3 else "joint") if num_states is not None else "auto"
        else:
            eff_vjp = vjp_mode
        auto_rule = "auto_pr2_m2_joint_up_to_2_states_else_two_pass"

    if explicit_compute_backend is not None:
        if execution_mode != "auto" and explicit_compute_backend != mode_cb:
            raise ValueError(
                f"execution_mode={execution_mode!r} requires compute_backend={mode_cb!r}, "
                f"contradicting explicit compute_backend={explicit_compute_backend!r}."
            )
        if eff_impl in CUDA_IMPLEMENTATIONS and explicit_compute_backend == "pr2_m1":
            raise ValueError(
                f"implementation={eff_impl!r} requires compute_backend='pr2_m2'; "
                "refusing silent downgrade to compute_backend='pr2_m1'."
            )
        mode_cb = explicit_compute_backend
        if execution_mode == "auto":
            auto_rule = "explicit_compute_backend_under_auto"

    return {
        "precision_tier": precision_tier,
        "implementation": eff_impl,
        "execution_mode": execution_mode,
        "effective_compute_backend": mode_cb,
        "effective_cuda_grad_precision": eff_cgp,
        "remat_msa_stack": mode_cb == "pr2_m2",
        "remat_template": mode_cb == "pr2_m2",
        "effective_vjp_mode": eff_vjp,
        "accelerate_ref_conformers": True,
        "native_mode_compute_invariant": False,
        "auto_rule": auto_rule,
    }
FIXED_MSA_SELECTION_DERIVATION: Final[str] = "sha256_pcg64_fixed_msa_v1"


def derive_fixed_msa_seed(root_seed: int, state_id: StateId) -> int:
    """Deterministically derive an unsigned 64-bit seed from ``(root_seed, state_id)``.

    Uses canonical JSON SHA-256 so arbitrary ``state_id`` strings cannot collide with
    ``root_seed`` or other PRNG domains (e.g. ``feature_seed`` or per-step keys).
    """
    if not isinstance(root_seed, int) or isinstance(root_seed, bool):
        raise ValueError(f"root_seed must be an int (not bool), got {root_seed!r}.")
    if not isinstance(state_id, str) or not state_id.strip():
        raise ValueError(f"state_id must be a non-empty str, got {state_id!r}.")
    payload = json.dumps(
        {
            "derivation": FIXED_MSA_SELECTION_DERIVATION,
            "root_seed": int(root_seed),
            "state_id": state_id,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def extract_msa_selection_digests(prepared: Any) -> dict[StateId, str | None]:
    """Return sorted ``{state_id: msa_selection_digest}`` for all states in ``prepared``."""
    return {
        sid: getattr(prepared.state_statics[sid].background_msa, "msa_selection_digest", None)
        for sid in sorted(prepared.state_statics.keys())
    }


def summarize_prepared_msa_selection(
    prepared: Any,
    *,
    num_msa: int | None = None,
) -> dict[StateId, dict[str, Any]]:
    """Return per-state MSA selection provenance summary for manifests and reports.

    In ``"fixed"`` mode, ``selected_num_alignments`` is the fixed retained valid row count
    ``K = min(V, budget)`` and ``source_num_alignments`` is the merged valid count ``V``.
    In ``"af3"`` mode, AF3 resamples up to ``num_msa`` rows per recycle from the full
    preprocessed pool (``pool_num_alignments = V``), so ``selected_num_alignments`` is
    ``None`` rather than mislabeling the full pool depth as selected.
    """
    out: dict[StateId, dict[str, Any]] = {}
    for sid in sorted(prepared.state_statics.keys()):
        bg = prepared.state_statics[sid].background_msa
        raw_n = bg.num_alignments
        n_val = int(raw_n.item()) if hasattr(raw_n, "item") else int(raw_n)
        mode = str(getattr(bg, "msa_sampling", "af3"))
        if mode == "fixed":
            out[sid] = {
                "msa_sampling": "fixed",
                "msa_budget": getattr(bg, "msa_budget", num_msa),
                "source_num_alignments": getattr(bg, "source_num_alignments", None),
                "selected_num_alignments": n_val,
                "msa_selection_seed": getattr(bg, "msa_selection_seed", None),
                "msa_selection_digest": getattr(bg, "msa_selection_digest", None),
            }
        else:
            out[sid] = {
                "msa_sampling": "af3",
                "msa_budget": None if num_msa is None else int(num_msa),
                "pool_num_alignments": n_val,
                "selected_num_alignments": None,
                "msa_selection_seed": None,
                "msa_selection_digest": None,
            }
    return out


@dataclasses.dataclass(frozen=True, kw_only=True)
class Diagnostic:
    """Structured error/warning diagnostic record."""

    code: ErrorCode
    phase: str
    field: str | None = None
    impact: str = ""
    message: str = ""
    related_ids: Mapping[str, str] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "related_ids",
            MappingProxyType({str(k): str(v) for k, v in self.related_ids.items()}),
        )

    @property
    def exit_code(self) -> int:
        return ERROR_EXIT_CODES[self.code]


class HallucinationLabError(Exception):
    """Base structured exception carrying an immutable ``Diagnostic`` and optional ``Receipt``."""

    def __init__(self, diagnostic: Diagnostic, *, receipt: Receipt | None = None):
        self.diagnostic = diagnostic
        self.receipt = receipt
        super().__init__(f"[{diagnostic.code.value}] ({diagnostic.phase}) {diagnostic.message}")


def _integrity_error(phase: str, field: str, impact: str, message: str) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(code=ErrorCode.INTEGRITY, phase=phase, field=field, impact=impact, message=message)
    )


def _resolve_path_strict_false(
    path: str | os.PathLike[str],
    *,
    field: str,
    phase: str,
) -> Path:
    try:
        raw = os.fspath(path)
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("Path must be a non-empty string.")
        return Path(raw).resolve(strict=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.DESTINATION,
                phase=phase,
                field=field,
                impact="Destination or source path cannot be resolved safely.",
                message=f"Unable to resolve path safely ({type(exc).__name__}).",
            )
        ) from exc


def is_path_within_directory(
    candidate: str | os.PathLike[str],
    root: str | os.PathLike[str],
) -> bool:
    """Resolve symlinks and ``..`` on both paths; return True iff candidate == root or inside root."""
    cand_resolved = Path(os.fspath(candidate)).resolve(strict=False)
    root_resolved = Path(os.fspath(root)).resolve(strict=False)
    return cand_resolved == root_resolved or cand_resolved.is_relative_to(root_resolved)


def validate_destination_outside_sources(
    destination: str | os.PathLike[str],
    source_dirs: Sequence[str | os.PathLike[str]],
    *,
    field: str = "output_dir",
    phase: str = "destination.isolation",
) -> Path:
    """Resolve symlinks/``..`` and reject if ``destination`` is any source dir or inside its subtree.

    Strictly read-only (performs zero filesystem writes) and depends only on Python stdlib so
    ``storage``, ``reports``, ``runtime``, and ``api`` share one authoritative path constraint
    without violating the dependency DAG.

    Returns the resolved destination ``Path``. Raises ``HallucinationLabError(ErrorCode.DESTINATION)``
    with a safe diagnostic message (never embedding full paths) on containment violation or
    unresolvable paths (e.g. symlink loops).
    """
    if isinstance(source_dirs, (str, bytes, os.PathLike)):
        raise TypeError(
            "source_dirs must be a sequence of path-like items (e.g. (source_dir,)), not a bare path."
        )
    dest_resolved = _resolve_path_strict_false(destination, field=field, phase=phase)
    for src in source_dirs:
        src_resolved = _resolve_path_strict_false(src, field=field, phase=phase)
        if dest_resolved == src_resolved or dest_resolved.is_relative_to(src_resolved):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.DESTINATION,
                    phase=phase,
                    field=field,
                    impact="Destination conflicts with a read-only source job directory.",
                    message="Destination must be a new directory outside the source job tree.",
                )
            )
    return dest_resolved


_MANIFEST_SHA256_HEX_CHARS: Final[frozenset[str]] = frozenset("0123456789abcdef")
PROBLEM_BLOB_DIR_RELPATH: Final[str] = "artifacts/problem_blobs"
_PROBLEM_BLOB_DIR_PREFIX: Final[str] = PROBLEM_BLOB_DIR_RELPATH


def problem_blob_relpath(sha256_hex: str) -> str:
    """Return canonical job-relative blob path ``artifacts/problem_blobs/<sha256>.bin``."""
    if not _is_valid_sha256_hex_str(sha256_hex):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="storage.blob",
                field="problem_blob",
                impact="Problem blob path requires a valid 64-hex SHA-256 digest.",
                message="Problem blob SHA-256 digest must be a 64-character lowercase hex string.",
            )
        )
    return f"{PROBLEM_BLOB_DIR_RELPATH}/{sha256_hex}.bin"


def parse_problem_blob_relpath(
    relpath: str,
    *,
    field: str = "problem_blob",
    phase: str = "storage.integrity",
) -> str:
    """Validate canonical ``artifacts/problem_blobs/<64-hex>.bin`` path and return its SHA-256 hex."""
    if not isinstance(relpath, str):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Problem blob relative path must be a canonical path string.",
                message="Problem blob relative path must be a string.",
            )
        )
    prefix = f"{PROBLEM_BLOB_DIR_RELPATH}/"
    if not relpath.startswith(prefix) or not relpath.endswith(".bin"):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Problem blob relative path disagrees with canonical artifacts/problem_blobs/<sha256>.bin layout.",
                message="Problem blob relative path does not match canonical artifacts/problem_blobs/<sha256>.bin layout.",
            )
        )
    sha_part = relpath[len(prefix):-4]
    if not _is_valid_sha256_hex_str(sha_part):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Problem blob filename does not contain a valid 64-hex SHA-256 digest.",
                message="Problem blob filename does not contain a valid 64-hex SHA-256 digest.",
            )
        )
    return sha_part


def _is_valid_sha256_hex_str(value: Any) -> bool:
    return (
        isinstance(value, str)
        and not isinstance(value, Enum)
        and len(value) == 64
        and all(ch in _MANIFEST_SHA256_HEX_CHARS for ch in value)
    )


def validate_safe_relative_posix_path(
    relpath: Any,
    *,
    field: str,
    phase: str = "integrity",
) -> str:
    """Validate that ``relpath`` is an OS-encodable, canonical relative POSIX path.

    Rejects non-strings, empty/whitespace strings, NUL bytes, OS-unencodable strings
    (e.g. lone high surrogates ``\ud800``), leading ``/`` or ``\\``, backslashes,
    and empty/``.``/``..`` segments with ``ErrorCode.INTEGRITY``. Preserves legal
    POSIX ``surrogateescape`` filenames (``\udc80.. \udcff``), Unicode, and spaces.
    """
    if not isinstance(relpath, str) or isinstance(relpath, Enum):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Stored relative path is missing or has invalid type.",
                message=f"Relative path for {field} must be a string.",
            )
        )
    checked, path_err = validate_path_value(relpath)
    if path_err is not None or checked is None:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact=f"Stored relative path is invalid for filesystem resolution ({path_err}).",
                message=f"Relative path for {field} is invalid ({path_err}).",
            )
        )
    if checked.startswith("/") or checked.startswith("\\") or "\\" in checked:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Stored path must be a safe relative POSIX path.",
                message=f"Relative path for {field} must be a safe POSIX relative path.",
            )
        )
    parts = checked.split("/")
    if any(seg in ("", ".", "..") for seg in parts):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Stored relative path contains illegal traversal or empty segments.",
                message=f"Relative path for {field} contains illegal path segments.",
            )
        )
    return checked


def _validate_safe_manifest_relpath(
    relpath: Any,
    *,
    label: str,
    phase: str,
) -> str:
    return validate_safe_relative_posix_path(relpath, field=label, phase=phase)


DISTOGRAM_REQUIRED_ARRAY_KEYS: Final[tuple[str, ...]] = (
    "logits",
    "probs",
    "bin_edges",
    "contact_probs",
    "pair_valid_mask",
)


def compute_distogram_key_digest(
    *,
    state_id: str,
    seq_digest: str,
    eval_protocol_digest: str,
    topology_digest: str,
    atom_map_digest: str,
    identity_digest: str,
    bin_endpoint_convention: str,
    content_digest: str,
) -> str:
    """Compute the authoritative content-addressed Distogram artifact key digest."""
    return sha256_canonical_json({
        "state_id": state_id,
        "seq_digest": seq_digest,
        "eval_protocol_digest": eval_protocol_digest,
        "topology_digest": topology_digest,
        "atom_map_digest": atom_map_digest,
        "identity_digest": identity_digest,
        "bin_endpoint_convention": bin_endpoint_convention,
        "content_digest": content_digest,
    })


def expected_distogram_relpaths(state_id: str, key_digest: str) -> tuple[str, str]:
    """Return canonical short (16-hex) and full (64-hex collision fallback) Distogram ``.npz`` relpaths."""
    safe_sid = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in state_id)
    return (
        f"artifacts/distograms/{safe_sid}_{key_digest[:16]}.npz",
        f"artifacts/distograms/{safe_sid}_{key_digest}.npz",
    )


def distogram_meta_relpath(
    npz_relpath: Any,
    *,
    field: str = "distogram_refs",
    phase: str = "integrity",
) -> str:
    """Validate canonical Distogram ``.npz`` relpath and return its paired ``.meta.json`` sidecar relpath."""
    rel = validate_safe_relative_posix_path(npz_relpath, field=field, phase=phase)
    if (
        not rel.startswith("artifacts/distograms/")
        or not rel.endswith(".npz")
        or len(rel) <= len("artifacts/distograms/.npz")
        or rel.count("/") != 2
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Distogram artifact relpath violates canonical artifacts/distograms/<name>.npz layout.",
                message=f"Distogram relpath for {field} must lie directly under artifacts/distograms/*.npz.",
            )
        )
    return rel[:-4] + ".meta.json"


def resolve_distogram_ref_paths(
    ref_info: Any,
    *,
    indexed_hashes: Mapping[str, Any] | None = None,
    field: str = "distogram_refs",
    phase: str = "integrity",
) -> tuple[str, str, str, str]:
    """Validate Distogram ref path/SHA fields and paired ``.meta.json`` index entry.

    Returns ``(npz_relpath, npz_sha256, meta_relpath, meta_sha256)``. When
    ``indexed_hashes`` is ``None``, ``meta_sha256`` is returned as ``""``.
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(ref_info, Mapping):
        raise _err(field, "Malformed Distogram reference entry.", f"Distogram reference for {field} must be a mapping.")
    npz_rel = validate_safe_relative_posix_path(ref_info.get("relpath"), field=f"{field}.relpath", phase=phase)
    meta_rel = distogram_meta_relpath(npz_rel, field=f"{field}.relpath", phase=phase)
    npz_sha = ref_info.get("sha256")
    if not _is_valid_sha256_hex_str(npz_sha):
        raise _err(
            f"{field}.sha256",
            "Distogram reference lacks a valid 64-hex lowercase SHA-256 digest.",
            f"Distogram reference for {field} has invalid sha256.",
        )

    meta_sha = ""
    if indexed_hashes is not None:
        if not isinstance(indexed_hashes, Mapping):
            raise _err(
                "artifacts.distograms",
                "Distogram SHA-256 index is missing or malformed.",
                "Distogram artifact index must be a mapping.",
            )
        idx_npz = indexed_hashes.get(npz_rel)
        if not _is_valid_sha256_hex_str(idx_npz) or idx_npz != npz_sha:
            raise _err(
                field,
                "Distogram reference NPZ relpath/SHA disagrees with verified artifact index.",
                f"Distogram NPZ {npz_rel} for {field} is missing or mismatched in artifact index.",
            )
        idx_meta = indexed_hashes.get(meta_rel)
        if not _is_valid_sha256_hex_str(idx_meta):
            raise _err(
                f"{field}.meta",
                "Distogram sidecar metadata (.meta.json) is missing or has invalid SHA-256 in artifact index.",
                f"Distogram sidecar {meta_rel} for {field} is missing or mismatched in artifact index.",
            )
        meta_sha = str(idx_meta)
    return npz_rel, str(npz_sha), meta_rel, meta_sha


def validate_distogram_ref_binding(
    ref_info: Any,
    *,
    state_id: str,
    seq_digest: str,
    eval_protocol_digest: str,
    expected_topology_digest: str,
    expected_atom_map_digest: str,
    expected_identity_digest: str,
    indexed_hashes: Mapping[str, Any] | None = None,
    meta_doc: Mapping[str, Any] | None = None,
    require_meta_doc: bool = True,
    field: str = "distogram_refs",
    phase: str = "integrity",
) -> tuple[str, str, str, str]:
    """Pure-contract atomic binding check for a persisted Distogram reference and its ``.meta.json`` sidecar.

    Enforces atomic binding without decoding NPZ files in stdlib:
    - Exact schema version, ``state_id``, 64-hex ``sha256`` & ``content_digest``, and required
      5-array descriptor structure (``logits``, ``probs``, ``bin_edges``, ``contact_probs``,
      ``pair_valid_mask``).
    - Exact agreement of ``topology_digest``, ``atom_map_digest``, and ``identity_digest`` with
      the parent commit's ``CandidateEval``.
    - Content-addressed ``relpath`` consistency against recomputed ``compute_distogram_key_digest``
      binding ``(state_id, seq_digest, eval_protocol_digest, topology_digest, atom_map_digest,
      identity_digest, bin_endpoint_convention, content_digest)``.
    - Indexed ``.npz`` and ``.meta.json`` SHA-256 verification when ``indexed_hashes`` is supplied.
    - Exact typed JSON equality between ``ref_info`` and the SHA-verified ``meta_doc`` sidecar.
    """
    _err = partial(_integrity_error, phase)

    npz_rel, npz_sha, meta_rel, meta_sha = resolve_distogram_ref_paths(
        ref_info,
        indexed_hashes=indexed_hashes,
        field=field,
        phase=phase,
    )
    assert isinstance(ref_info, Mapping)

    ver = ref_info.get("version")
    if not _is_strict_int(ver) or ver != SCHEMA_VERSION:
        raise _err(
            f"{field}.version",
            "Distogram reference has missing or unsupported schema version.",
            f"Distogram reference for {field} has invalid version ({ver!r}).",
        )
    ref_sid = ref_info.get("state_id")
    if not _is_plain_str(ref_sid) or ref_sid != state_id:
        raise _err(
            f"{field}.state_id",
            "Distogram reference state_id disagrees with commit state.",
            f"Distogram reference state_id ({ref_sid!r}) disagrees with state {state_id!r}.",
        )
    content_digest = ref_info.get("content_digest")
    if not _is_valid_sha256_hex_str(content_digest):
        raise _err(
            f"{field}.content_digest",
            "Distogram reference lacks a valid 64-hex lowercase SHA-256 content_digest.",
            f"Distogram reference for {field} has invalid content_digest.",
        )
    bin_conv = ref_info.get("bin_endpoint_convention")
    if not _is_nonempty_plain_str(bin_conv):
        raise _err(
            f"{field}.bin_endpoint_convention",
            "Distogram reference is missing a valid bin_endpoint_convention.",
            f"Distogram reference for {field} has invalid bin_endpoint_convention.",
        )

    for d_key, exp_val in (
        ("topology_digest", expected_topology_digest),
        ("atom_map_digest", expected_atom_map_digest),
        ("identity_digest", expected_identity_digest),
    ):
        got_val = ref_info.get(d_key)
        if not _is_nonempty_plain_str(got_val) or not _is_nonempty_plain_str(exp_val) or got_val != exp_val:
            raise _err(
                f"{field}.{d_key}",
                f"Distogram {d_key} disagrees with commit CandidateEval for state {state_id!r}.",
                f"Distogram {d_key} mismatch for {field}.",
            )

    arrays_meta = ref_info.get("arrays")
    if not isinstance(arrays_meta, Mapping) or set(arrays_meta.keys()) != set(DISTOGRAM_REQUIRED_ARRAY_KEYS):
        raise _err(
            f"{field}.arrays",
            "Distogram reference arrays descriptor is missing required Distogram array entries.",
            f"Distogram reference for {field} has invalid arrays metadata.",
        )
    for ak in DISTOGRAM_REQUIRED_ARRAY_KEYS:
        am = arrays_meta.get(ak)
        if not isinstance(am, Mapping):
            raise _err(
                f"{field}.arrays",
                f"Distogram array descriptor '{ak}' must be a mapping.",
                f"Distogram reference for {field} has malformed arrays.{ak}.",
            )
        adtype = am.get("dtype")
        sdtype = am.get("stored_dtype")
        ashape = am.get("shape")
        if (
            not _is_nonempty_plain_str(adtype)
            or (sdtype is not None and not _is_nonempty_plain_str(sdtype))
            or not isinstance(ashape, (list, tuple))
            or any(not _is_strict_int(dim) or dim < 0 for dim in ashape)
        ):
            raise _err(
                f"{field}.arrays",
                f"Distogram array descriptor '{ak}' has invalid dtype or shape.",
                f"Distogram reference for {field} has invalid arrays.{ak} shape/dtype.",
            )

    if not _is_nonempty_plain_str(seq_digest) or not _is_nonempty_plain_str(eval_protocol_digest):
        raise _err(
            field,
            "Commit record lacks valid seq_digest or eval_protocol_digest for Distogram binding.",
            f"Missing seq_digest or eval_protocol_digest while binding {field}.",
        )
    expected_key_dig = compute_distogram_key_digest(
        state_id=state_id,
        seq_digest=seq_digest,
        eval_protocol_digest=eval_protocol_digest,
        topology_digest=expected_topology_digest,
        atom_map_digest=expected_atom_map_digest,
        identity_digest=expected_identity_digest,
        bin_endpoint_convention=bin_conv,
        content_digest=content_digest,
    )
    short_rel, full_rel = expected_distogram_relpaths(state_id, expected_key_dig)
    if npz_rel not in (short_rel, full_rel):
        raise _err(
            f"{field}.relpath",
            "Distogram reference relpath disagrees with content-addressed commit/state/sequence/eval/content key.",
            f"Distogram relpath {npz_rel!r} disagrees with expected content-addressed binding for state {state_id!r}.",
        )

    if require_meta_doc or meta_doc is not None:
        if not isinstance(meta_doc, Mapping):
            raise _err(
                f"{field}.meta",
                "Distogram sidecar metadata (.meta.json) is missing or malformed.",
                f"Distogram sidecar metadata for {field} must be a JSON object.",
            )
        if not canonical_typed_json_equal(ref_info, meta_doc):
            raise _err(
                f"{field}.meta",
                "Distogram reference disagrees with verified on-disk .meta.json sidecar.",
                f"Distogram reference for {field} disagrees with verified sidecar {meta_rel}.",
            )

    return npz_rel, npz_sha, meta_rel, meta_sha


def _validate_manifest_relpath_and_sha(
    relpath: Any,
    sha256_hex: Any,
    *,
    label: str,
    phase: str,
) -> tuple[str, str]:
    relpath = _validate_safe_manifest_relpath(relpath, label=label, phase=phase)
    if not _is_valid_sha256_hex_str(sha256_hex):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=label,
                impact="Manifest artifact index entry lacks a valid 64-hex SHA-256 digest.",
                message=f"Artifact index entry for {label} has invalid SHA-256 digest.",
            )
        )
    if relpath == PROBLEM_BLOB_DIR_RELPATH or relpath.startswith(f"{PROBLEM_BLOB_DIR_RELPATH}/"):
        fname_sha = parse_problem_blob_relpath(relpath, field=label, phase=phase)
        if fname_sha != sha256_hex:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field=label,
                    impact="Problem blob relative path disagrees with canonical artifacts/problem_blobs/<sha256>.bin layout.",
                    message=f"Problem blob index entry for {label} disagrees with recorded SHA-256.",
                )
            )
    return relpath, sha256_hex


REQUIRED_STATIC_CONFIG_RELPATHS: Final[tuple[str, ...]] = (
    "config/resolved_config.json",
    "config/problem_spec.json",
    "config/schedule_spec.json",
    "config/eval_protocol.json",
)
SCHEDULE_SPEC_METADATA_KEYS: Final[frozenset[str]] = frozenset(
    {"version", "planned_total_steps", "schedule_spec_digest"}
)


def compute_schedule_total_steps(
    schedule_cfg: Mapping[str, Any],
    *,
    field: str = "schedule",
    phase: str = "integrity",
) -> int:
    """Single pure-host authoritative schedule planned-step budget matching ``core/schedule.py``.

    Supports all 5 built-in schedule kinds (``constant``, ``phased`` incl. ``terminal_spec`` and
    empty ``phases``, ``colabdesign_3stage``, ``bindcraft2_3stage``, ``switchcraft_4stage``) plus
    the ``AdaptivePlateauSchedule`` wrapper (which preserves ``base_schedule.total_steps``).
    Zero I/O and zero NumPy/JAX imports; reusable across ``contracts``, ``storage``, ``reports``,
    ``config``, and ``api``.
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(schedule_cfg, Mapping):
        raise _err(field, "Schedule configuration must be a JSON object.", f"{field} must be a mapping.")

    ap = schedule_cfg.get("adaptive_plateau")
    if ap is not None:
        if not isinstance(ap, Mapping):
            raise _err(
                f"{field}.adaptive_plateau",
                "Schedule adaptive_plateau must be a mapping or null.",
                f"{field}.adaptive_plateau must be a mapping or null.",
            )
        if "enabled" in ap and not isinstance(ap.get("enabled"), bool):
            raise _err(
                f"{field}.adaptive_plateau.enabled",
                "Schedule adaptive_plateau.enabled must be a boolean.",
                f"{field}.adaptive_plateau.enabled must be bool.",
            )

    raw_kind = schedule_cfg.get("kind", "phased")
    if not isinstance(raw_kind, str) or not raw_kind.strip():
        raise _err(f"{field}.kind", "Schedule kind must be a non-empty string.", f"Invalid {field}.kind.")
    kind = raw_kind

    if kind == "constant":
        if "total_steps" not in schedule_cfg:
            raise _err(
                f"{field}.total_steps",
                "Constant schedule requires total_steps.",
                f"Missing {field}.total_steps for constant schedule.",
            )
        ts = schedule_cfg.get("total_steps")
        if not _is_nonbool_int(ts) or ts < 0:
            raise _err(
                f"{field}.total_steps",
                "Constant schedule total_steps must be a non-negative non-bool integer.",
                f"Invalid {field}.total_steps ({ts!r}).",
            )
        return int(ts)

    if kind == "phased":
        phases = schedule_cfg.get("phases")
        if not isinstance(phases, (list, tuple)):
            raise _err(
                f"{field}.phases",
                "Phased schedule requires a phases list.",
                f"{field}.phases must be a list.",
            )
        total = 0
        for idx, ph in enumerate(phases):
            if not isinstance(ph, Mapping):
                raise _err(
                    f"{field}.phases[{idx}]",
                    "Phased schedule entry must be a mapping.",
                    f"{field}.phases[{idx}] must be a mapping.",
                )
            steps = ph.get("steps")
            if not _is_nonbool_int(steps) or steps < 1:
                raise _err(
                    f"{field}.phases[{idx}].steps",
                    "Each schedule phase requires steps >= 1 (non-bool int).",
                    f"{field}.phases[{idx}].steps must be a positive integer.",
                )
            total += int(steps)

        terminal_rule = schedule_cfg.get("terminal_rule", "last_phase_end")
        if not isinstance(terminal_rule, str) or terminal_rule not in ("last_phase_end", "explicit"):
            raise _err(
                f"{field}.terminal_rule",
                "Unsupported phased schedule terminal_rule.",
                f"{field}.terminal_rule must be 'last_phase_end' or 'explicit'.",
            )
        term_spec = schedule_cfg.get("terminal_spec")
        if term_spec is not None and not isinstance(term_spec, Mapping):
            raise _err(
                f"{field}.terminal_spec",
                "Schedule terminal_spec must be a mapping or null.",
                f"{field}.terminal_spec must be a mapping or null.",
            )
        if total == 0 and term_spec is None:
            raise _err(
                f"{field}.terminal_spec",
                "Zero-step phased schedule requires an explicit terminal_spec.",
                f"{field} with empty phases requires non-null terminal_spec.",
            )
        if total > 0 and terminal_rule == "explicit" and term_spec is None:
            raise _err(
                f"{field}.terminal_spec",
                "Explicit terminal_rule requires a non-null terminal_spec.",
                f"{field} with terminal_rule='explicit' requires terminal_spec.",
            )
        return total

    preset_iter_defaults: dict[str, tuple[tuple[str, int], ...]] = {
        "colabdesign_3stage": (("soft_iters", 300), ("temp_iters", 100), ("hard_iters", 10)),
        "bindcraft2_3stage": (("logit_iters", 75), ("anneal_iters", 45), ("hard_iters", 15)),
        "switchcraft_4stage": (
            ("warmup_iters", 30),
            ("explore_iters", 100),
            ("anneal_iters", 100),
            ("hard_iters", 10),
        ),
    }
    if kind in preset_iter_defaults:
        total = 0
        for key, default_val in preset_iter_defaults[kind]:
            val = schedule_cfg.get(key, default_val)
            if not _is_nonbool_int(val) or val < 0:
                raise _err(
                    f"{field}.{key}",
                    f"Preset schedule {key} must be a non-negative non-bool integer.",
                    f"Invalid {field}.{key} ({val!r}).",
                )
            total += int(val)
        if total < 1:
            raise _err(
                field,
                f"Preset schedule {kind!r} requires total planned steps >= 1.",
                f"{field} ({kind!r}) has zero total planned steps.",
            )
        return total

    raise _err(f"{field}.kind", "Unsupported schedule.kind.", f"Unsupported schedule.kind: {kind!r}.")


def resolve_planned_total_steps(
    schedule_spec_doc: Mapping[str, Any],
    *,
    effective_schedule_cfg: Mapping[str, Any] | None = None,
    field: str = "config/schedule_spec.json",
    phase: str = "integrity",
) -> int:
    """Resolve and strictly cross-check the global planned update budget ``N`` from ``schedule_spec.json``.

    Validates ``version == SCHEMA_VERSION``, strips ``SCHEDULE_SPEC_METADATA_KEYS`` to verify exact
    typed equality with ``effective_schedule_cfg`` when provided, computes ``N`` via
    ``compute_schedule_total_steps``, and checks consistency with optional ``planned_total_steps``
    and ``schedule_spec_digest`` metadata recorded from the constructed ``core`` schedule.
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(schedule_spec_doc, Mapping):
        raise _err(field, "schedule_spec.json must be a JSON object.", f"{field} must be a mapping.")
    ver = schedule_spec_doc.get("version")
    if not _is_nonbool_int(ver) or ver != SCHEMA_VERSION:
        raise _err(
            f"{field}.version",
            "schedule_spec.json has missing or unsupported version.",
            f"Invalid {field}.version ({ver!r}); expected {SCHEMA_VERSION}.",
        )

    spec_body = {
        k: v for k, v in schedule_spec_doc.items() if k not in SCHEDULE_SPEC_METADATA_KEYS
    }
    if effective_schedule_cfg is not None:
        if not isinstance(effective_schedule_cfg, Mapping):
            raise _err(
                "config/resolved_config.json",
                "resolved_config.json effective.schedule must be a mapping.",
                "resolved_config.json effective.schedule must be a mapping.",
            )
        if not canonical_typed_json_equal(spec_body, effective_schedule_cfg):
            raise _err(
                field,
                "schedule_spec.json disagrees with resolved_config.json effective.schedule.",
                "Persisted schedule_spec.json does not match resolved_config.json effective.schedule.",
            )

    computed = compute_schedule_total_steps(spec_body, field=field, phase=phase)

    if "planned_total_steps" in schedule_spec_doc:
        recorded = schedule_spec_doc.get("planned_total_steps")
        if not _is_nonbool_int(recorded) or recorded < 0:
            raise _err(
                f"{field}.planned_total_steps",
                "schedule_spec.json planned_total_steps must be a non-negative non-bool integer.",
                f"Invalid {field}.planned_total_steps ({recorded!r}).",
            )
        if recorded != computed:
            raise _err(
                f"{field}.planned_total_steps",
                "schedule_spec.json planned_total_steps disagrees with schedule specification.",
                f"{field}.planned_total_steps ({recorded}) != computed schedule budget ({computed}).",
            )

    if "schedule_spec_digest" in schedule_spec_doc:
        sdig = schedule_spec_doc.get("schedule_spec_digest")
        if sdig is not None and (not isinstance(sdig, str) or not sdig.strip()):
            raise _err(
                f"{field}.schedule_spec_digest",
                "schedule_spec.json schedule_spec_digest must be a non-empty string or null.",
                f"Invalid {field}.schedule_spec_digest.",
            )

    return computed


def iter_manifest_indexed_artifacts(
    manifest: Mapping[str, Any],
    *,
    phase: str = "integrity",
) -> tuple[tuple[str, str, str], ...]:
    """Enumerate all confirmed indexed artifact references ``(relpath, sha256, label)`` in a manifest.

    Single authoritative pure-contract rule shared by ``storage._verify_manifest_artifacts`` (``status``)
    and ``reports.verify_exportable_run`` (``export`` / ``check(export)``) without violating the DAG.
    Covers: ``static_files``, ``commits`` (+ commit ``distogram_refs``), ``opt_steps``, ``distograms``,
    ``snapshots``, and ``final_result`` / ``best_result`` ``distogram_refs``.

    Pure stdlib (zero filesystem I/O): validates container types, safe relative paths, 64-char lowercase
    hex SHA-256 strings, canonical ``artifacts/problem_blobs/<sha>.bin`` naming, and cross-section SHA
    consistency for duplicate ``relpath`` references. Raises ``HallucinationLabError(ErrorCode.INTEGRITY)``
    on any missing, malformed, or conflicting index entry.
    """
    artifacts = manifest.get("artifacts") if isinstance(manifest, Mapping) else None
    if not isinstance(artifacts, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="artifacts",
                impact="Manifest is missing required artifacts index.",
                message="Manifest missing artifacts index.",
            )
        )

    static_files = artifacts.get("static_files")
    commits_idx = artifacts.get("commits")
    opt_steps_idx = artifacts.get("opt_steps")
    distograms_idx = artifacts.get("distograms")
    snapshots_idx = artifacts.get("snapshots")
    if (
        not isinstance(static_files, Mapping)
        or not isinstance(commits_idx, (list, tuple))
        or not isinstance(opt_steps_idx, (list, tuple))
        or not isinstance(distograms_idx, Mapping)
        or not isinstance(snapshots_idx, (list, tuple))
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="artifacts",
                impact="Manifest artifacts index has missing or malformed container types.",
                message="Manifest artifacts index has missing or malformed container types.",
            )
        )

    out: list[tuple[str, str, str]] = []
    seen_sha_by_rel: dict[str, str] = {}

    def _record(rel: Any, sha: Any, label: str) -> None:
        v_rel, v_sha = _validate_manifest_relpath_and_sha(rel, sha, label=label, phase=phase)
        prev = seen_sha_by_rel.get(v_rel)
        if prev is not None and prev != v_sha:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field=label,
                    impact="Manifest records conflicting SHA-256 digests for the same artifact path.",
                    message=f"Conflicting SHA-256 digests recorded in manifest for {label}.",
                )
            )
        seen_sha_by_rel[v_rel] = v_sha
        out.append((v_rel, v_sha, label))

    def _require_pair(entry: Any, rel_key: str, sha_key: str, label: str) -> tuple[str, str]:
        if not isinstance(entry, Mapping):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field=label,
                    impact="Malformed artifact index entry in manifest.",
                    message=f"Malformed artifact index entry for {label}.",
                )
            )
        return _validate_manifest_relpath_and_sha(
            entry.get(rel_key),
            entry.get(sha_key),
            label=label,
            phase=phase,
        )

    for rel, sha in sorted(static_files.items(), key=lambda kv: (str(kv[0]), type(kv[0]).__name__)):
        lbl = rel if isinstance(rel, str) and rel else "artifacts.static_files"
        _record(rel, sha, lbl)

    for i, c_entry in enumerate(commits_idx):
        c_label = f"artifacts.commits[{i}]"
        c_rel, c_sha = _require_pair(c_entry, "relpath", "sha256", c_label)
        _record(c_rel, c_sha, c_rel)
        drefs = c_entry.get("distogram_refs", {})
        if drefs is not None:
            if not isinstance(drefs, Mapping):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase=phase,
                        field=f"{c_rel}.distogram_refs",
                        impact="Commit artifact entry has malformed distogram_refs.",
                        message=f"Malformed distogram_refs for {c_rel}.",
                    )
                )
            for sid, d_info in sorted(drefs.items(), key=lambda kv: str(kv[0])):
                if isinstance(d_info, Mapping) and ("relpath" in d_info or "sha256" in d_info):
                    d_rel, d_sha = _require_pair(
                        d_info, "relpath", "sha256", f"{c_rel}.distogram_refs.{sid}"
                    )
                    _record(d_rel, d_sha, d_rel)

    for i, o_entry in enumerate(opt_steps_idx):
        o_rel, o_sha = _require_pair(o_entry, "relpath", "sha256", f"artifacts.opt_steps[{i}]")
        _record(o_rel, o_sha, o_rel)

    for rel, sha in sorted(distograms_idx.items(), key=lambda kv: (str(kv[0]), type(kv[0]).__name__)):
        lbl = rel if isinstance(rel, str) and rel else "artifacts.distograms"
        _record(rel, sha, lbl)

    for i, snap in enumerate(snapshots_idx):
        s_rel, s_sha = _require_pair(snap, "manifest_relpath", "manifest_sha256", f"artifacts.snapshots[{i}]")
        _record(s_rel, s_sha, s_rel)

    for role_key in ("final_result", "best_result"):
        res_obj = manifest.get(role_key)
        if isinstance(res_obj, Mapping):
            ce = res_obj.get("candidate_eval")
            if isinstance(ce, Mapping) and isinstance(ce.get("distogram_refs"), Mapping):
                for sid, d_info in sorted(ce["distogram_refs"].items(), key=lambda kv: str(kv[0])):
                    if isinstance(d_info, Mapping) and ("relpath" in d_info or "sha256" in d_info):
                        d_rel, d_sha = _require_pair(
                            d_info, "relpath", "sha256", f"{role_key}.distogram_refs.{sid}"
                        )
                        _record(d_rel, d_sha, d_rel)

    return tuple(out)


def iter_snapshot_indexed_artifacts(
    snap_doc: Mapping[str, Any],
    *,
    snap_entry: Mapping[str, Any],
    expected_run_id: str,
    phase: str = "integrity",
) -> tuple[tuple[str, str, str], ...]:
    """Validate confirmed snapshot metadata/completeness and enumerate ``(relpath, sha256, label)``.

    Single authoritative pure-contract, zero-I/O rule shared by ``storage.verify_confirmed_snapshot_files``
    (``status`` / ``control`` / ``resume``) and ``reports.verify_exportable_run`` (standalone ``export`` /
    ``check(export)``) without violating the one-way DAG.

    Validates:
    - ``snap_entry`` identity, canonical ``state_ref == 'snapshots/<snapshot_id>'`` and
      ``manifest_relpath == '<state_ref>/snapshot.json'`` binding, non-bool integer ``commit_seq`` /
      ``step_index``, and digest fields.
    - ``snap_doc`` ``version == SCHEMA_VERSION``, exact metadata agreement with ``expected_run_id``
      and ``snap_entry``, and recomputed ``integrity_digest``.
    - Complete required ``file_hashes`` coverage: 7 snapshot internal files, 4 ``config/*.json``
      static files, contiguous ``commits/commit_{0..commit_seq:06d}.json``, and optional
      ``optimizer_arrays_relpath`` / ``schedule_arrays_relpath`` (rejecting non-empty ``*_arrays_meta``
      when the corresponding relpath is ``None``).
    - Every ``(relpath, sha256)`` in ``file_hashes``: safe POSIX relative path, 64-hex lowercase
      SHA-256, and canonical ``artifacts/problem_blobs/<sha256>.bin`` naming.

    Raises ``HallucinationLabError(ErrorCode.INTEGRITY, phase=phase, field=...)`` on any violation.
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(expected_run_id, str) or not expected_run_id.strip():
        raise _err(
            "manifest.run_id",
            "Committed manifest is missing a valid run_id.",
            "Committed manifest is missing a valid run_id.",
        )
    if not isinstance(snap_entry, Mapping):
        raise _err(
            "snapshot",
            "Confirmed snapshot manifest entry must be a mapping.",
            "Confirmed snapshot manifest entry must be a mapping.",
        )

    snap_id = snap_entry.get("snapshot_id")
    if (
        not isinstance(snap_id, str)
        or not snap_id.strip()
        or "/" in snap_id
        or "\\" in snap_id
        or "\x00" in snap_id
        or snap_id in (".", "..")
    ):
        raise _err(
            "snapshot.snapshot_id",
            "Confirmed snapshot entry has an invalid snapshot_id.",
            "Confirmed snapshot entry has invalid snapshot_id.",
        )

    entry_run_id = snap_entry.get("run_id")
    if entry_run_id is not None and entry_run_id != expected_run_id:
        raise _err(
            "snapshot.run_id",
            "Confirmed snapshot entry run_id disagrees with committed manifest.",
            "Confirmed snapshot entry run_id disagrees with manifest.",
        )

    entry_commit_seq = snap_entry.get("commit_seq")
    entry_step_index = snap_entry.get("step_index")
    if isinstance(entry_commit_seq, bool) or not isinstance(entry_commit_seq, int) or entry_commit_seq < 0:
        raise _err(
            "snapshot.commit_seq",
            "Confirmed snapshot entry has an invalid commit_seq.",
            "Confirmed snapshot entry has invalid commit_seq.",
        )
    if (
        isinstance(entry_step_index, bool)
        or not isinstance(entry_step_index, int)
        or entry_step_index < 0
        or entry_step_index != entry_commit_seq
    ):
        raise _err(
            "snapshot.step_index",
            "Confirmed snapshot entry step_index is invalid or disagrees with commit_seq.",
            f"Confirmed snapshot entry step_index ({entry_step_index!r}) must equal commit_seq ({entry_commit_seq}).",
        )

    entry_eval_proto = snap_entry.get("eval_protocol_digest")
    entry_alpha = snap_entry.get("alphabet_digest")
    entry_prec = snap_entry.get("precision_policy_digest")
    entry_integrity = snap_entry.get("integrity_digest")
    if (
        not isinstance(entry_eval_proto, str)
        or not entry_eval_proto
        or not isinstance(entry_alpha, str)
        or not entry_alpha
        or not isinstance(entry_prec, str)
        or not entry_prec
        or not _is_valid_sha256_hex_str(entry_integrity)
    ):
        raise _err(
            "snapshot",
            "Confirmed snapshot entry is missing required digest metadata.",
            "Confirmed snapshot entry is missing required digest metadata.",
        )

    expected_state_ref = _validate_safe_manifest_relpath(
        snap_entry.get("state_ref"),
        label="snapshot.state_ref",
        phase=phase,
    )
    if expected_state_ref != f"snapshots/{snap_id}":
        raise _err(
            "snapshot.state_ref",
            "Confirmed snapshot state_ref does not match canonical snapshots/<snapshot_id> layout.",
            "Confirmed snapshot state_ref must equal 'snapshots/<snapshot_id>'.",
        )
    expected_snap_rel, _expected_snap_sha = _validate_manifest_relpath_and_sha(
        snap_entry.get("manifest_relpath"),
        snap_entry.get("manifest_sha256"),
        label="snapshot.manifest_relpath",
        phase=phase,
    )
    if expected_snap_rel != f"{expected_state_ref}/snapshot.json":
        raise _err(
            "snapshot.manifest_relpath",
            "Confirmed snapshot manifest_relpath does not match '<state_ref>/snapshot.json'.",
            "Confirmed snapshot manifest_relpath must equal '<state_ref>/snapshot.json'.",
        )

    snap_ver = snap_doc.get("version") if isinstance(snap_doc, Mapping) else None
    if (
        not isinstance(snap_doc, Mapping)
        or not _is_strict_int(snap_ver)
        or snap_ver != SCHEMA_VERSION
    ):
        raise _err(
            "snapshot.version",
            "Unsupported or malformed snapshot.json schema version.",
            "Unsupported or malformed snapshot.json version.",
        )

    snap_commit_seq = snap_doc.get("commit_seq")
    snap_step_index = snap_doc.get("step_index")
    if (
        snap_doc.get("run_id") != expected_run_id
        or snap_doc.get("snapshot_id") != snap_id
        or snap_doc.get("state_ref") != expected_state_ref
        or not _is_strict_int(snap_commit_seq)
        or snap_commit_seq != entry_commit_seq
        or not _is_strict_int(snap_step_index)
        or snap_step_index != entry_step_index
        or snap_doc.get("eval_protocol_digest") != entry_eval_proto
        or snap_doc.get("alphabet_digest") != entry_alpha
        or snap_doc.get("precision_policy_digest") != entry_prec
    ):
        raise _err(
            "snapshot",
            "Snapshot manifest metadata disagrees with committed run manifest.",
            "Snapshot metadata disagrees with committed manifest.",
        )

    claimed_digest = snap_doc.get("integrity_digest")
    body_without_digest = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    recomputed_digest = sha256_canonical_json(body_without_digest)
    if (
        not _is_valid_sha256_hex_str(claimed_digest)
        or claimed_digest != recomputed_digest
        or claimed_digest != entry_integrity
    ):
        raise _err(
            "snapshot.integrity_digest",
            "Snapshot integrity_digest does not match canonical snapshot body or committed manifest.",
            "Snapshot integrity_digest mismatch (snapshot manifest tampered).",
        )

    file_hashes = snap_doc.get("file_hashes")
    if not isinstance(file_hashes, Mapping) or not file_hashes:
        raise _err(
            "snapshot.file_hashes",
            "Snapshot manifest is missing required file_hashes index.",
            "Snapshot missing file_hashes.",
        )

    required_rels = [
        f"{expected_state_ref}/design_vars.npz",
        f"{expected_state_ref}/design_vars_meta.json",
        f"{expected_state_ref}/optimizer_state.json",
        f"{expected_state_ref}/schedule_state.json",
        f"{expected_state_ref}/rng_state.json",
        f"{expected_state_ref}/hard_decision.json",
        f"{expected_state_ref}/parent_history.json",
        "config/resolved_config.json",
        "config/problem_spec.json",
        "config/schedule_spec.json",
        "config/eval_protocol.json",
    ]
    for c_seq in range(entry_commit_seq + 1):
        required_rels.append(f"commits/commit_{c_seq:06d}.json")
    for s_idx in range(entry_step_index):
        required_rels.append(f"opt_steps/step_{s_idx:06d}.json")

    opt_arr_rel = snap_doc.get("optimizer_arrays_relpath")
    if opt_arr_rel is not None:
        required_rels.append(
            _validate_safe_manifest_relpath(
                opt_arr_rel,
                label="snapshot.optimizer_arrays_relpath",
                phase=phase,
            )
        )
    elif snap_doc.get("optimizer_arrays_meta"):
        raise _err(
            "snapshot.optimizer_arrays_relpath",
            "Snapshot declares optimizer_arrays_meta without optimizer_arrays_relpath.",
            "Snapshot declares optimizer_arrays_meta without optimizer_arrays_relpath.",
        )

    sched_arr_rel = snap_doc.get("schedule_arrays_relpath")
    if sched_arr_rel is not None:
        required_rels.append(
            _validate_safe_manifest_relpath(
                sched_arr_rel,
                label="snapshot.schedule_arrays_relpath",
                phase=phase,
            )
        )
    elif snap_doc.get("schedule_arrays_meta"):
        raise _err(
            "snapshot.schedule_arrays_relpath",
            "Snapshot declares schedule_arrays_meta without schedule_arrays_relpath.",
            "Snapshot declares schedule_arrays_relpath missing despite non-empty schedule_arrays_meta.",
        )

    for req_rel in required_rels:
        if req_rel not in file_hashes:
            raise _err(
                req_rel,
                "Snapshot file_hashes omits a required snapshot or committed history artifact.",
                f"Snapshot file_hashes is missing required artifact '{req_rel}'.",
            )

    out: list[tuple[str, str, str]] = []
    for rel, exp_sha in sorted(file_hashes.items(), key=lambda kv: (str(kv[0]), type(kv[0]).__name__)):
        lbl = rel if isinstance(rel, str) and rel else "snapshot.file_hashes"
        v_rel, v_sha = _validate_manifest_relpath_and_sha(rel, exp_sha, label=lbl, phase=phase)
        out.append((v_rel, v_sha, v_rel))

    return tuple(out)


def validate_confirmed_snapshot_index(
    snapshots_idx: Any,
    *,
    num_commits: int,
    latest_commit_seq: int | None,
    phase: str = "integrity",
) -> dict[str, int]:
    """Validate manifest ``artifacts.snapshots`` index entries and map ``snapshot_id -> commit_seq``."""
    _err = partial(_integrity_error, phase)

    if not isinstance(snapshots_idx, (list, tuple)):
        raise _err(
            "artifacts.snapshots",
            "Committed manifest artifacts.snapshots must be a list.",
            "Manifest artifacts.snapshots must be a list.",
        )
    if num_commits == 0:
        if len(snapshots_idx) != 0:
            raise _err(
                "artifacts.snapshots",
                "Zero-commit manifest cannot contain confirmed snapshot entries.",
                "Manifest artifacts.snapshots must be empty when num_commits is 0.",
            )
        return {}

    confirmed: dict[str, int] = {}
    for si, s_entry in enumerate(snapshots_idx):
        s_field = f"artifacts.snapshots[{si}]"
        if not isinstance(s_entry, Mapping):
            raise _err(s_field, "Malformed snapshot index entry.", f"{s_field} must be a mapping.")
        sid = s_entry.get("snapshot_id")
        if not _is_nonempty_plain_str(sid):
            raise _err(
                f"{s_field}.snapshot_id",
                "Confirmed snapshot entry has missing or invalid snapshot_id.",
                f"{s_field} has invalid snapshot_id.",
            )
        if sid in confirmed:
            raise _err(
                "artifacts.snapshots",
                "Committed manifest contains duplicate confirmed snapshot_id.",
                f"{s_field} duplicates an earlier confirmed snapshot_id.",
            )
        scseq = s_entry.get("commit_seq")
        if (
            not _is_strict_int(scseq)
            or scseq < 0
            or (latest_commit_seq is not None and scseq > latest_commit_seq)
        ):
            raise _err(
                f"{s_field}.commit_seq",
                "Confirmed snapshot entry commit_seq is invalid or outside confirmed commit range.",
                f"{s_field}.commit_seq is invalid for confirmed commit history.",
            )
        if "step_index" in s_entry:
            sstep = s_entry.get("step_index")
            if not _is_strict_int(sstep) or sstep != scseq:
                raise _err(
                    f"{s_field}.step_index",
                    "Confirmed snapshot entry step_index disagrees with commit_seq.",
                    f"{s_field}.step_index must equal commit_seq ({scseq}).",
                )
        confirmed[sid] = scseq
    return confirmed


def validate_done_checkpoint_snapshot_binding(
    entry: Mapping[str, Any],
    *,
    confirmed_snap_commit_seq: Mapping[str, int],
    field: str = "control_requests",
    phase: str = "integrity",
) -> None:
    """Verify that a committed DONE checkpoint request binds to an existing snapshot and matching commit_seq.

    Preserves optional ``commit_seq`` (absent or ``None``) while enforcing exact equality with the
    bound snapshot's ``commit_seq`` whenever ``commit_seq`` is recorded (not forcing equality with
    ``latest_commit_seq`` so historical snapshots remain valid under subsequent commits).
    """
    c_kind = entry.get("kind")
    c_status = entry.get("status")
    if c_kind != "checkpoint" or c_status not in (RequestStatus.DONE.value, RequestStatus.DONE):
        return
    c_sid = entry.get("snapshot_id")
    if not _is_nonempty_plain_str(c_sid) or c_sid not in confirmed_snap_commit_seq:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=f"{field}.snapshot_id",
                impact="Committed DONE checkpoint request is not bound to a confirmed snapshot.",
                message=f"{field} DONE checkpoint lacks matching confirmed snapshot in manifest.",
            )
        )
    c_cseq = entry.get("commit_seq")
    if c_cseq is not None:
        snap_cseq = confirmed_snap_commit_seq[c_sid]
        if not _is_strict_int(c_cseq):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field=f"{field}.commit_seq",
                    impact="Committed DONE checkpoint request has non-integer commit_seq.",
                    message=f"{field} DONE checkpoint commit_seq must be an integer.",
                )
            )
        if c_cseq != snap_cseq:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field=f"{field}.commit_seq",
                    impact="Committed DONE checkpoint request commit_seq disagrees with its bound snapshot commit_seq.",
                    message=(
                        f"{field} DONE checkpoint commit_seq ({c_cseq}) disagrees with "
                        f"bound snapshot commit_seq ({snap_cseq})."
                    ),
                )
            )


def validate_committed_manifest_semantics(
    manifest: Mapping[str, Any],
    *,
    planned_total_steps: int | None = None,
    require_static_config_index: bool = False,
    phase: str = "integrity",
) -> RunStatus:
    """Check the in-memory manifest before writing, reading or exporting a run.

    Commit 0 is the initial evaluation. A complete run with N updates therefore
    needs N + 1 contiguous commits and two available results. Interrupted runs
    may have no commits at all. Check the timeline before trusting references
    into it, including checkpoint requests, final and best.
    """
    run_status = _validate_manifest_header(manifest, phase)
    requires_complete_results = run_status == RunStatus.COMPLETED or (
        run_status == RunStatus.STOPPED and manifest["exportable"]
    )
    _validate_manifest_history(
        manifest, run_status, phase,
        planned_total_steps=planned_total_steps,
        require_static_config_index=require_static_config_index,
        requires_complete_results=requires_complete_results,
    )
    _validate_parent_ref(manifest, planned_total_steps, phase)
    if "final_result" not in manifest or "best_result" not in manifest:
        raise _integrity_error(
            phase,
            "results",
            "Committed manifest must explicitly declare final_result and best_result fields.",
            "Committed manifest is missing final_result or best_result.",
        )
    _validate_manifest_controls(manifest, run_status, phase)
    _validate_manifest_results(manifest, run_status, phase, requires_complete_results=requires_complete_results)
    return run_status


def _validate_manifest_header(manifest: Mapping[str, Any], phase: str) -> RunStatus:
    """Check the run identity, lifecycle flags and the link to the input digest."""
    _err = partial(_integrity_error, phase)
    if not isinstance(manifest, Mapping):
        raise _err("manifest", "Committed manifest must be a JSON object.", "Committed manifest must be a mapping.")

    ver = manifest.get("version")
    if not _is_nonbool_int(ver) or ver != SCHEMA_VERSION:
        raise _err("version", "Unsupported or malformed committed manifest version.", "Committed manifest has invalid version.")

    run_id = manifest.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise _err("run_id", "Committed manifest is missing a valid run_id.", "Committed manifest has invalid run_id.")

    rev = manifest.get("revision")
    if not _is_nonbool_int(rev) or rev < 1:
        raise _err("revision", "Committed manifest has an invalid revision number.", "Committed manifest has invalid revision.")

    raw_status = manifest.get("run_status")
    if not isinstance(raw_status, str):
        raise _err("run_status", "Committed manifest is missing a valid run_status.", "Committed manifest has invalid run_status.")
    try:
        run_status = RunStatus(raw_status)
    except ValueError as exc:
        raise _err("run_status", "Committed manifest contains an unrecognized run_status.", "Unrecognized run_status in committed manifest.") from exc

    expected_terminal = run_status in TERMINAL_RUN_STATUSES
    is_terminal = manifest.get("is_terminal")
    if not isinstance(is_terminal, bool) or is_terminal is not expected_terminal:
        raise _err(
            "is_terminal",
            "Committed manifest is_terminal flag is missing or disagrees with run_status.",
            f"Committed manifest is_terminal must be {expected_terminal!r} for run_status={run_status.value}.",
        )

    stopped_early = manifest.get("stopped_early")
    if not isinstance(stopped_early, bool):
        raise _err(
            "stopped_early",
            "Committed manifest is missing a boolean stopped_early flag.",
            "Committed manifest stopped_early must be a boolean.",
        )
    if run_status == RunStatus.STOPPED and stopped_early is not True:
        raise _err(
            "stopped_early",
            "STOPPED manifest must explicitly declare stopped_early=true.",
            "STOPPED run manifest must record stopped_early=true.",
        )
    if run_status != RunStatus.STOPPED and stopped_early is not False:
        raise _err(
            "stopped_early",
            f"{run_status.value} manifest cannot declare stopped_early=true.",
            f"{run_status.value} run manifest must record stopped_early=false.",
        )

    exportable = manifest.get("exportable")
    if not isinstance(exportable, bool):
        raise _err(
            "exportable",
            "Committed manifest is missing a boolean exportable flag.",
            "Committed manifest exportable must be a boolean.",
        )
    if run_status == RunStatus.COMPLETED and exportable is not True:
        raise _err(
            "exportable",
            "COMPLETED manifest cannot claim exportable=false; complete runs must carry verifiable exportable results.",
            "COMPLETED run manifest must record exportable=true.",
        )
    if run_status in (RunStatus.RUNNING, RunStatus.INTERRUPTED, RunStatus.FAILED) and exportable is not False:
        raise _err(
            "exportable",
            f"{run_status.value} manifest cannot claim exportable=true.",
            f"{run_status.value} run manifest must record exportable=false.",
        )

    resumable_raw = manifest.get("resumable")
    if not isinstance(resumable_raw, bool):
        raise _err(
            "resumable",
            "Committed manifest is missing a boolean resumable flag.",
            "Committed manifest resumable must be a boolean.",
        )

    if "non_resumable_reasons" in manifest:
        nrr = manifest.get("non_resumable_reasons")
        if not isinstance(nrr, (list, tuple)) or any(not _is_plain_str(r) for r in nrr):
            raise _err(
                "non_resumable_reasons",
                "Committed manifest non_resumable_reasons must be a list of strings.",
                "Committed manifest non_resumable_reasons must be a list of strings.",
            )

    if "elapsed_seconds" in manifest:
        el_sec = manifest.get("elapsed_seconds")
        if not _is_strict_finite_real(el_sec) or float(el_sec) < 0.0:
            raise _err(
                "elapsed_seconds",
                "Committed manifest elapsed_seconds must be a non-negative finite number.",
                "Committed manifest elapsed_seconds must be a non-negative finite number (not bool).",
            )

    if "stop_reason" in manifest and manifest.get("stop_reason") is not None:
        if not _is_nonempty_plain_str(manifest.get("stop_reason")):
            raise _err(
                "stop_reason",
                "Committed manifest stop_reason must be a non-empty string or null.",
                "Committed manifest stop_reason must be a non-empty string or null.",
            )

    raw_input_digest = manifest.get("input_digest")
    if "input_digest" not in manifest or not _is_valid_sha256_hex_str(raw_input_digest):
        raise _err(
            "input_digest",
            "Committed manifest is missing a valid 64-hex lowercase SHA-256 input_digest.",
            "Committed manifest input_digest must be a 64-character lowercase hexadecimal SHA-256 digest.",
        )
    manifest_input_digest = str(raw_input_digest)

    if "provenance" not in manifest:
        raise _err(
            "provenance",
            "Committed manifest is missing required provenance mapping.",
            "Committed manifest is missing required provenance.",
        )
    raw_provenance = manifest.get("provenance")
    if not isinstance(raw_provenance, Mapping) or len(raw_provenance) == 0:
        raise _err(
            "provenance",
            "Committed manifest provenance must be a non-empty JSON object.",
            "Committed manifest provenance must be a non-empty mapping.",
        )
    try:
        plain_provenance = validate_canonical_json_mapping(raw_provenance, field="provenance")
    except (TypeError, ValueError) as exc:
        raise _err(
            "provenance",
            "Committed manifest provenance is not valid finite canonical JSON.",
            f"Committed manifest provenance is invalid ({type(exc).__name__}).",
        ) from exc
    prov_digests = plain_provenance.get("digests")
    if isinstance(prov_digests, Mapping) and "problem_digest" in prov_digests:
        prov_prob_digest = prov_digests.get("problem_digest")
        if not _is_valid_sha256_hex_str(prov_prob_digest) or prov_prob_digest != manifest_input_digest:
            raise _err(
                "provenance.digests.problem_digest",
                "Manifest provenance.digests.problem_digest is invalid or disagrees with input_digest.",
                "Manifest provenance.digests.problem_digest disagrees with manifest input_digest.",
            )

    return run_status


def _validate_manifest_history(
    manifest: Mapping[str, Any],
    run_status: RunStatus,
    phase: str,
    *,
    planned_total_steps: int | None,
    require_static_config_index: bool,
    requires_complete_results: bool,
) -> None:
    """Check the schedule budget and the indexes of commits and updates."""
    _err = partial(_integrity_error, phase)
    exportable = manifest["exportable"]
    rev = manifest["revision"]
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise _err("artifacts", "Committed manifest is missing required artifacts index.", "Manifest missing artifacts index.")
    static_files_idx = artifacts.get("static_files")
    commits_idx = artifacts.get("commits")
    opt_steps_idx = artifacts.get("opt_steps")
    snapshots_idx = artifacts.get("snapshots")
    if (
        not isinstance(static_files_idx, Mapping)
        or not isinstance(commits_idx, (list, tuple))
        or not isinstance(opt_steps_idx, (list, tuple))
        or not isinstance(artifacts.get("distograms"), Mapping)
        or not isinstance(snapshots_idx, (list, tuple))
    ):
        raise _err(
            "artifacts",
            "Committed manifest artifacts index has missing or malformed container types.",
            "Manifest artifacts index has malformed container types.",
        )
    if planned_total_steps is not None:
        if not _is_nonbool_int(planned_total_steps) or planned_total_steps < 0:
            raise _err(
                "config/schedule_spec.json",
                "Planned total_steps budget must be a non-negative non-bool integer.",
                f"Invalid planned_total_steps ({planned_total_steps!r}).",
            )

    num_commits = manifest.get("num_commits")
    if not _is_nonbool_int(num_commits) or num_commits < 0:
        raise _err("num_commits", "Committed manifest has missing or invalid num_commits.", "Manifest num_commits must be a non-negative integer.")
    if "latest_commit_seq" not in manifest:
        raise _err("latest_commit_seq", "Committed manifest is missing latest_commit_seq.", "Manifest missing latest_commit_seq.")
    latest_commit_seq = manifest.get("latest_commit_seq")

    num_opt_steps = manifest.get("num_opt_steps")
    if not _is_nonbool_int(num_opt_steps) or num_opt_steps < 0:
        raise _err("num_opt_steps", "Committed manifest has missing or invalid num_opt_steps.", "Manifest num_opt_steps must be a non-negative integer.")

    must_index_static_configs = (
        require_static_config_index
        or requires_complete_results
        or run_status in (RunStatus.RUNNING, RunStatus.STOPPED)
        or num_commits >= 1
        or len(snapshots_idx) > 0
        or rev >= 2
        or ("config/eval_protocol.json" in static_files_idx)
    )
    if must_index_static_configs:
        for req_static_rel in REQUIRED_STATIC_CONFIG_RELPATHS:
            req_sha = static_files_idx.get(req_static_rel)
            if not _is_valid_sha256_hex_str(req_sha):
                raise _err(
                    "artifacts.static_files",
                    f"Committed manifest is missing required static artifact index entry for {req_static_rel}.",
                    f"Manifest artifacts.static_files is missing valid SHA-256 for required {req_static_rel}.",
                )

    if planned_total_steps is not None:
        if run_status == RunStatus.COMPLETED:
            if num_opt_steps != planned_total_steps:
                raise _err(
                    "num_opt_steps",
                    "COMPLETED run manifest update count disagrees with planned schedule budget N.",
                    f"COMPLETED manifest records num_opt_steps={num_opt_steps}, but planned schedule budget requires N={planned_total_steps}.",
                )
            if num_commits != planned_total_steps + 1:
                raise _err(
                    "num_commits",
                    "COMPLETED run manifest commit count disagrees with planned schedule budget N + 1.",
                    f"COMPLETED manifest records num_commits={num_commits}, but planned schedule budget requires N + 1 = {planned_total_steps + 1}.",
                )
        else:
            if num_opt_steps > planned_total_steps:
                raise _err(
                    "num_opt_steps",
                    f"{run_status.value} run manifest update count exceeds planned schedule budget N.",
                    f"{run_status.value} manifest num_opt_steps ({num_opt_steps}) exceeds planned budget N ({planned_total_steps}).",
                )
            if num_commits > planned_total_steps + 1:
                raise _err(
                    "num_commits",
                    f"{run_status.value} run manifest commit count exceeds planned schedule budget N + 1.",
                    f"{run_status.value} manifest num_commits ({num_commits}) exceeds planned budget N + 1 ({planned_total_steps + 1}).",
                )

    if num_commits == 0:
        if requires_complete_results:
            raise _err(
                "num_commits",
                f"{run_status.value} manifest requires at least one confirmed commit.",
                f"Cannot declare {run_status.value} (exportable={exportable}) with zero confirmed commits.",
            )
        if latest_commit_seq is not None:
            raise _err(
                "latest_commit_seq",
                "Zero-commit manifest must record latest_commit_seq=null.",
                "Manifest latest_commit_seq must be null when num_commits is 0.",
            )
        if len(commits_idx) != 0:
            raise _err(
                "artifacts.commits",
                "Zero-commit manifest cannot contain commit index entries.",
                "Manifest artifacts.commits length disagrees with num_commits=0.",
            )
        if num_opt_steps != 0 or len(opt_steps_idx) != 0:
            raise _err(
                "num_opt_steps",
                "Zero-commit manifest cannot contain optimization step records.",
                "Manifest num_opt_steps and artifacts.opt_steps must be empty when num_commits is 0.",
            )
        return

    if not _is_nonbool_int(latest_commit_seq) or latest_commit_seq != num_commits - 1:
        raise _err(
            "latest_commit_seq",
            "Manifest latest_commit_seq disagrees with num_commits.",
            f"Manifest latest_commit_seq must equal num_commits - 1 ({num_commits - 1}).",
        )
    if len(commits_idx) != num_commits:
        raise _err(
            "artifacts.commits",
            "Manifest artifacts.commits length disagrees with num_commits.",
            f"Manifest artifacts.commits must contain exactly {num_commits} contiguous entries.",
        )
    seen_commit_rels: set[str] = set()
    for seq, c_entry in enumerate(commits_idx):
        if not isinstance(c_entry, Mapping):
            raise _err(f"artifacts.commits[{seq}]", "Malformed commit index entry.", f"artifacts.commits[{seq}] must be a mapping.")
        cseq = c_entry.get("commit_seq")
        if not _is_nonbool_int(cseq) or cseq != seq:
            raise _err(
                f"artifacts.commits[{seq}].commit_seq",
                "Commit index sequence is non-contiguous or out of order.",
                f"artifacts.commits[{seq}].commit_seq must equal {seq}.",
            )
        if "source_step" in c_entry:
            cstep = c_entry.get("source_step")
            if not _is_nonbool_int(cstep) or cstep != seq:
                raise _err(
                    f"artifacts.commits[{seq}].source_step",
                    "Commit index source_step disagrees with commit_seq.",
                    f"artifacts.commits[{seq}].source_step must equal {seq}.",
                )
        crel = c_entry.get("relpath")
        if not isinstance(crel, str) or not crel or crel in seen_commit_rels:
            raise _err(
                f"artifacts.commits[{seq}].relpath",
                "Commit index entry has missing or duplicate relpath.",
                f"artifacts.commits[{seq}] must have a unique non-empty relpath.",
            )
        seen_commit_rels.add(crel)
        if "eval_score" in c_entry and not _is_strict_finite_real(c_entry.get("eval_score")):
            raise _err(
                f"artifacts.commits[{seq}].eval_score",
                "Commit index eval_score must be a finite real number (not bool).",
                f"artifacts.commits[{seq}].eval_score must be a finite non-bool number.",
            )
        if "seq_digest" in c_entry and not _is_valid_sha256_hex_str(c_entry.get("seq_digest")):
            raise _err(
                f"artifacts.commits[{seq}].seq_digest",
                "Commit index seq_digest must be a valid 64-hex SHA-256 digest.",
                f"artifacts.commits[{seq}].seq_digest must be a 64-hex lowercase SHA-256 string.",
            )

    if len(opt_steps_idx) != num_opt_steps:
        raise _err(
            "artifacts.opt_steps",
            "Manifest artifacts.opt_steps length disagrees with num_opt_steps.",
            f"Manifest artifacts.opt_steps must contain exactly {num_opt_steps} entries.",
        )
    if requires_complete_results:
        if num_opt_steps != num_commits - 1:
            raise _err(
                "num_opt_steps",
                "Complete trajectory manifest must record exactly num_commits - 1 optimization steps.",
                f"Manifest num_opt_steps ({num_opt_steps}) must equal num_commits - 1 ({num_commits - 1}).",
            )
    elif num_opt_steps > num_commits:
        raise _err(
            "num_opt_steps",
            "Manifest num_opt_steps exceeds possible step count for confirmed commits.",
            f"Manifest num_opt_steps ({num_opt_steps}) cannot exceed num_commits ({num_commits}).",
        )

    seen_opt_rels: set[str] = set()
    for idx, o_entry in enumerate(opt_steps_idx):
        if not isinstance(o_entry, Mapping):
            raise _err(f"artifacts.opt_steps[{idx}]", "Malformed opt_steps entry.", f"artifacts.opt_steps[{idx}] must be a mapping.")
        ostep = o_entry.get("source_step")
        if not _is_nonbool_int(ostep) or ostep != idx:
            raise _err(
                f"artifacts.opt_steps[{idx}].source_step",
                "Optimization step index is non-contiguous, duplicated, or out of order.",
                f"artifacts.opt_steps[{idx}].source_step must equal {idx}.",
            )
        if "commit_seq" in o_entry:
            ocseq = o_entry.get("commit_seq")
            if not _is_nonbool_int(ocseq) or ocseq != idx + 1:
                raise _err(
                    f"artifacts.opt_steps[{idx}].commit_seq",
                    "Optimization step commit_seq binding disagrees with resulting commit.",
                    f"artifacts.opt_steps[{idx}].commit_seq must equal {idx + 1}.",
                )
        orel = o_entry.get("relpath")
        if not isinstance(orel, str) or not orel or orel in seen_opt_rels:
            raise _err(
                f"artifacts.opt_steps[{idx}].relpath",
                "Optimization step entry has missing or duplicate relpath.",
                f"artifacts.opt_steps[{idx}] must have a unique non-empty relpath.",
            )
        seen_opt_rels.add(orel)


def _validate_parent_ref(
    manifest: Mapping[str, Any], planned_total_steps: int | None, phase: str
) -> None:
    """A resumed run inherits the parent's global step number."""
    _err = partial(_integrity_error, phase)
    num_commits = manifest["num_commits"]
    latest_commit_seq = manifest["latest_commit_seq"]
    parent_ref = manifest.get("parent_ref")
    if parent_ref is None:
        return
    if not isinstance(parent_ref, Mapping):
        raise _err("parent_ref", "Manifest parent_ref must be a mapping or null.", "Manifest parent_ref must be a mapping or null.")
    p_run_id = parent_ref.get("parent_run_id")
    p_snap_id = parent_ref.get("parent_snapshot_id")
    p_cseq = parent_ref.get("parent_commit_seq")
    p_step = parent_ref.get("parent_step_index")
    if not isinstance(p_run_id, str) or not p_run_id.strip():
        raise _err("parent_ref.parent_run_id", "Manifest parent_ref is missing valid parent_run_id.", "Invalid parent_ref.parent_run_id.")
    if not isinstance(p_snap_id, str) or not p_snap_id.strip():
        raise _err("parent_ref.parent_snapshot_id", "Manifest parent_ref is missing valid parent_snapshot_id.", "Invalid parent_ref.parent_snapshot_id.")
    if not _is_nonbool_int(p_cseq) or p_cseq < 0:
        raise _err("parent_ref.parent_commit_seq", "Manifest parent_ref.parent_commit_seq must be a non-negative integer.", "Invalid parent_ref.parent_commit_seq.")
    if not _is_nonbool_int(p_step) or p_step != p_cseq:
        raise _err("parent_ref.parent_step_index", "Manifest parent_ref.parent_step_index disagrees with parent_commit_seq.", "Invalid parent_ref.parent_step_index.")
    if num_commits >= 1 and p_cseq > latest_commit_seq:
        raise _err("parent_ref.parent_commit_seq", "Manifest parent_ref.parent_commit_seq exceeds latest_commit_seq.", "parent_ref.parent_commit_seq exceeds latest_commit_seq.")
    if planned_total_steps is not None and p_cseq > planned_total_steps:
        raise _err("parent_ref.parent_commit_seq", "Manifest parent_ref.parent_commit_seq exceeds planned schedule budget N.", f"parent_ref.parent_commit_seq ({p_cseq}) exceeds global planned budget N ({planned_total_steps}).")


def _validate_manifest_controls(manifest: Mapping[str, Any], run_status: RunStatus, phase: str) -> None:
    """Bind completed checkpoints to confirmed snapshots and stop requests to terminal state."""
    _err = partial(_integrity_error, phase)
    run_id = manifest["run_id"]
    rev = manifest["revision"]
    num_commits = manifest["num_commits"]
    latest_commit_seq = manifest["latest_commit_seq"]
    snapshots_idx = manifest["artifacts"]["snapshots"]
    confirmed_snap_commit_seq = validate_confirmed_snapshot_index(
        snapshots_idx,
        num_commits=num_commits,
        latest_commit_seq=latest_commit_seq,
        phase=phase,
    )

    if "control_requests" not in manifest:
        return
    ctrl_raw = manifest.get("control_requests")
    if not isinstance(ctrl_raw, (list, tuple)):
        raise _err(
            "control_requests",
            "Committed manifest control_requests must be a list.",
            "Committed manifest control_requests must be a list.",
        )
    seen_ctrl_ids: set[str] = set()
    for ci, c_rec in enumerate(ctrl_raw):
        c_field = f"control_requests[{ci}]"
        if not isinstance(c_rec, Mapping):
            raise _err(c_field, "Control request entry must be a mapping.", f"{c_field} must be a mapping.")
        c_rid = c_rec.get("request_id")
        if not _is_nonempty_plain_str(c_rid) or c_rid in seen_ctrl_ids:
            raise _err(
                f"{c_field}.request_id",
                "Control request entry has missing, invalid, or duplicate request_id.",
                f"{c_field} has invalid or duplicate request_id.",
            )
        seen_ctrl_ids.add(c_rid)
        c_kind = c_rec.get("kind")
        if not _is_plain_str(c_kind) or c_kind not in ("checkpoint", "stop"):
            raise _err(f"{c_field}.kind", "Control request entry has unsupported kind.", f"{c_field} has invalid kind.")
        c_status_raw = c_rec.get("status")
        if not _is_plain_str(c_status_raw):
            raise _err(f"{c_field}.status", "Control request entry has invalid status.", f"{c_field} has invalid status.")
        try:
            c_status = RequestStatus(c_status_raw)
        except ValueError as exc:
            raise _err(f"{c_field}.status", "Control request entry has unrecognized status.", f"{c_field} has invalid status.") from exc
        if "version" in c_rec:
            c_ver = c_rec.get("version")
            if not _is_strict_int(c_ver) or c_ver != SCHEMA_VERSION:
                raise _err(f"{c_field}.version", "Control request entry has invalid schema version.", f"{c_field}.version must equal {SCHEMA_VERSION}.")
        if "run_id" in c_rec and c_rec.get("run_id") is not None:
            if not _is_plain_str(c_rec.get("run_id")) or c_rec.get("run_id") != run_id:
                raise _err(f"{c_field}.run_id", "Control request entry run_id disagrees with manifest run_id.", f"{c_field}.run_id disagrees with manifest.")
        if "manifest_revision" in c_rec and c_rec.get("manifest_revision") is not None:
            c_mrev = c_rec.get("manifest_revision")
            if not _is_strict_int(c_mrev) or c_mrev < 1 or c_mrev > rev:
                raise _err(
                    f"{c_field}.manifest_revision",
                    "Control request manifest_revision is invalid or exceeds manifest revision.",
                    f"{c_field}.manifest_revision must be an integer in [1, {rev}].",
                )
        if "commit_seq" in c_rec and c_rec.get("commit_seq") is not None:
            c_cseq = c_rec.get("commit_seq")
            if (
                not _is_strict_int(c_cseq)
                or c_cseq < 0
                or num_commits == 0
                or (latest_commit_seq is not None and c_cseq > latest_commit_seq)
            ):
                raise _err(
                    f"{c_field}.commit_seq",
                    "Control request commit_seq is invalid or outside confirmed commit range.",
                    f"{c_field}.commit_seq is invalid for confirmed commit history.",
                )
        if c_status == RequestStatus.ACCEPTED and run_status in TERMINAL_RUN_STATUSES:
            raise _err(
                f"{c_field}.status",
                f"Terminal {run_status.value} manifest cannot retain unsettled ACCEPTED control request.",
                f"{c_field} cannot remain ACCEPTED in terminal {run_status.value} manifest.",
            )
        if c_kind == "stop" and c_status == RequestStatus.DONE and run_status != RunStatus.STOPPED:
            raise _err(
                f"{c_field}.status",
                f"{run_status.value} manifest cannot record a fulfilled DONE stop request.",
                f"{c_field} stop=DONE contradicts run_status={run_status.value}.",
            )
        validate_done_checkpoint_snapshot_binding(
            c_rec,
            confirmed_snap_commit_seq=confirmed_snap_commit_seq,
            field=c_field,
            phase=phase,
        )


def _validate_manifest_results(
    manifest: Mapping[str, Any],
    run_status: RunStatus,
    phase: str,
    *,
    requires_complete_results: bool,
) -> None:
    """An available best must have an available final from the same evaluation scope."""
    _err = partial(_integrity_error, phase)
    stopped_early = manifest["stopped_early"]
    exportable = manifest["exportable"]
    latest_commit_seq = manifest["latest_commit_seq"]
    final_res = manifest.get("final_result")
    best_res = manifest.get("best_result")

    def _validate_result_entry(
        res_obj: Any,
        *,
        role: Literal["final", "best"],
        field_name: str,
        require_available: bool,
    ) -> tuple[bool, tuple[str, int | None] | None]:
        if not isinstance(res_obj, Mapping):
            raise _err(field_name, f"Manifest {field_name} must be a valid Result object.", f"Manifest {field_name} is missing or malformed.")
        if "version" in res_obj:
            rver = res_obj.get("version")
            if not _is_nonbool_int(rver) or rver != SCHEMA_VERSION:
                raise _err(f"{field_name}.version", f"Manifest {field_name} has invalid schema version.", f"Invalid {field_name}.version.")
        if res_obj.get("role") != role:
            raise _err(f"{field_name}.role", f"Manifest {field_name} role disagrees with expected {role!r}.", f"Manifest {field_name}.role must be {role!r}.")
        rid = res_obj.get("result_id")
        if not isinstance(rid, str) or not rid.strip():
            raise _err(f"{field_name}.result_id", f"Manifest {field_name} is missing a valid result_id.", f"Manifest {field_name} requires a non-empty result_id.")
        avail = res_obj.get("available")
        if not isinstance(avail, bool):
            raise _err(f"{field_name}.available", f"Manifest {field_name}.available must be a boolean.", f"Manifest {field_name}.available must be bool.")
        if require_available and avail is not True:
            raise _err(
                f"{field_name}.available",
                f"{run_status.value} manifest requires an available {role} result.",
                f"Manifest {field_name} must have available=true for {run_status.value}.",
            )
        rcseq = res_obj.get("commit_seq")
        if not _is_nonbool_int(rcseq) or rcseq < 0 or (latest_commit_seq is not None and rcseq > latest_commit_seq):
            raise _err(
                f"{field_name}.commit_seq",
                f"Manifest {field_name}.commit_seq lies outside confirmed commit range.",
                f"Invalid {field_name}.commit_seq for confirmed commit history.",
            )
        if role == "final" and latest_commit_seq is not None and rcseq != latest_commit_seq:
            raise _err(
                f"{field_name}.commit_seq",
                "Manifest final_result.commit_seq must reference the latest confirmed commit.",
                f"Manifest final_result.commit_seq ({rcseq}) must equal latest_commit_seq ({latest_commit_seq}).",
            )
        reconstructed = reconstruct_result_strict(res_obj, field=field_name, phase=phase)
        if reconstructed.candidate_eval.source_step != rcseq:
            raise _err(
                f"{field_name}.candidate_eval.source_step",
                f"Manifest {field_name}.candidate_eval.source_step disagrees with {field_name}.commit_seq.",
                f"Manifest {field_name}.candidate_eval.source_step ({reconstructed.candidate_eval.source_step}) != commit_seq ({rcseq}).",
            )
        manifest_ep_dig = manifest.get("eval_protocol_digest")
        if (
            isinstance(manifest_ep_dig, str)
            and manifest_ep_dig
            and reconstructed.candidate_eval.eval_protocol_digest != manifest_ep_dig
        ):
            raise _err(
                f"{field_name}.candidate_eval.eval_protocol_digest",
                f"Manifest {field_name} eval_protocol_digest disagrees with run manifest eval_protocol_digest.",
                f"Manifest {field_name} eval_protocol_digest disagrees with run manifest.",
            )
        known_scope = _parse_known_production_valid_scope(reconstructed.valid_scope)
        if known_scope is not None:
            skind, sk_end = known_scope
            if skind == "completed_full":
                if (
                    run_status != RunStatus.COMPLETED
                    or stopped_early is not False
                    or avail is not True
                    or exportable is not True
                    or latest_commit_seq is None
                    or sk_end != latest_commit_seq
                ):
                    raise _err(
                        f"{field_name}.valid_scope",
                        f"Manifest {field_name}.valid_scope contradicts terminal state or confirmed trajectory range.",
                        f"Manifest {field_name}.valid_scope={reconstructed.valid_scope!r} contradicts run_status={run_status.value}/latest_commit_seq={latest_commit_seq}.",
                    )
            elif skind == "stopped_partial":
                if (
                    run_status != RunStatus.STOPPED
                    or stopped_early is not True
                    or avail is not True
                    or latest_commit_seq is None
                    or sk_end != latest_commit_seq
                ):
                    raise _err(
                        f"{field_name}.valid_scope",
                        f"Manifest {field_name}.valid_scope contradicts early-stop state or confirmed trajectory range.",
                        f"Manifest {field_name}.valid_scope={reconstructed.valid_scope!r} contradicts run_status={run_status.value}/latest_commit_seq={latest_commit_seq}.",
                    )
            elif skind == "stopped_incomplete":
                if (
                    run_status != RunStatus.STOPPED
                    or stopped_early is not True
                    or avail is not False
                    or exportable is not False
                ):
                    raise _err(
                        f"{field_name}.valid_scope",
                        f"Manifest {field_name}.valid_scope contradicts incomplete early-stop availability.",
                        f"Manifest {field_name}.valid_scope={reconstructed.valid_scope!r} contradicts run_status={run_status.value}/available={avail}/exportable={exportable}.",
                    )
            elif skind == "incomplete_unconfirmed":
                if (
                    run_status == RunStatus.COMPLETED
                    or avail is not False
                    or exportable is not False
                ):
                    raise _err(
                        f"{field_name}.valid_scope",
                        f"Manifest {field_name}.valid_scope contradicts confirmed/exportable result state.",
                        f"Manifest {field_name}.valid_scope={reconstructed.valid_scope!r} contradicts run_status={run_status.value}/available={avail}/exportable={exportable}.",
                    )
        return avail, known_scope

    if run_status in (RunStatus.RUNNING, RunStatus.INTERRUPTED, RunStatus.FAILED):
        if final_res is not None or best_res is not None:
            raise _err(
                "results",
                f"{run_status.value} manifest must not publish formal final_result or best_result.",
                f"{run_status.value} run manifest must keep final_result and best_result null.",
            )
        return
    if manifest["num_commits"] == 0:
        if final_res is not None or best_res is not None:
            raise _err(
                "results",
                "Zero-commit STOPPED manifest must keep final_result and best_result null.",
                "Zero-commit STOPPED manifest cannot populate final_result or best_result.",
            )
        return

    # A stopped, non-exportable run can have incomplete or absent results.
    final_avail, final_scope = False, None
    best_avail, best_scope = False, None
    if requires_complete_results or final_res is not None:
        final_avail, final_scope = _validate_result_entry(
            final_res, role="final", field_name="final_result", require_available=requires_complete_results
        )
    if requires_complete_results or best_res is not None:
        best_avail, best_scope = _validate_result_entry(
            best_res, role="best", field_name="best_result", require_available=requires_complete_results
        )
    if best_avail and not final_avail:
        raise _err(
            "best_result",
            "Manifest cannot publish an available best_result when final_result is missing or unavailable.",
            "Manifest best_result cannot be available without an available final_result.",
        )
    if final_scope is not None and best_scope is not None and final_scope != best_scope:
        raise _err(
            "results.valid_scope",
            "Manifest final_result and best_result declare contradictory production valid_scope markers.",
            "final_result.valid_scope and best_result.valid_scope disagree.",
        )


# ---------------------------------------------------------------------------
# Differentiation semantics declaration & conservative aggregation
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class DiffDeclaration:
    """Explicit backward-pass semantics declared by each pipeline stage."""

    diff_kind: DiffKind
    surrogate_sources: tuple[str, ...] = ()
    detached_branches: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.diff_kind == "analytic" and (self.surrogate_sources or self.detached_branches):
            raise ValueError(
                "analytic DiffDeclaration cannot carry surrogate_sources or detached_branches."
            )
        if self.diff_kind == "surrogate" and not self.surrogate_sources:
            raise ValueError("surrogate DiffDeclaration must declare non-empty surrogate_sources.")
        if self.diff_kind == "detached" and not self.detached_branches and not self.surrogate_sources:
            raise ValueError("detached DiffDeclaration must declare non-empty detached_branches.")


def aggregate_diff_declarations(declarations: Sequence[DiffDeclaration]) -> DiffDeclaration:
    """Combine differentiation declarations from all contributing stages.

    If any contributing path contains a surrogate or detached branch, the
    aggregated status MUST NOT be ``analytic``.
    """
    surrogates: list[str] = []
    detached: list[str] = []
    for decl in declarations:
        for s in decl.surrogate_sources:
            if s not in surrogates:
                surrogates.append(s)
        for d in decl.detached_branches:
            if d not in detached:
                detached.append(d)
    if detached:
        return DiffDeclaration(
            diff_kind="detached",
            surrogate_sources=tuple(surrogates),
            detached_branches=tuple(detached),
        )
    if surrogates:
        return DiffDeclaration(
            diff_kind="surrogate",
            surrogate_sources=tuple(surrogates),
            detached_branches=(),
        )
    return DiffDeclaration(diff_kind="analytic")


# ---------------------------------------------------------------------------
# Precision policy for storage and computation
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class PrecisionPolicy:
    """Explicit numerical precision contract (v=1).

    Distinguishes design parameter dtype, AF3 weight storage dtype on device,
    trunk compute dtype, distogram output dtype, loss dtype, and matmul/kernel
    settings so no silent precision cast or unstated bf16 storage occurs.

    Compute dtype (e.g. ``float32`` vs ``bfloat16``) and kernel fusion are
    independent facts: ``use_glu_kernel`` controls AF3 ``Evoformer.Config``
    exposed ``BaseConfig`` switches (``pairformer`` / ``msa_stack`` /
    ``template``) only; official unmodified AF3 ``atom_cross_att_encoder``
    (``diffusion_transformer.transition_block``) fixes ``use_glu_kernel=True``
    with ``tokamax.gated_linear_unit`` default dispatch (``implementation=None``).
    """

    tier: PrecisionTier = "native"
    param_dtype: FloatDtypeName = "float32"
    model_weights_storage_dtype: ModelWeightsStorageDtype = "native_mixed_bf16_fp32"
    model_compute_dtype: ModelComputeDtype = "bfloat16"
    output_dtype: FloatDtypeName = "float32"
    loss_dtype: FloatDtypeName = "float32"
    matmul_precision: MatmulPrecision = "default"
    flash_attention_implementation: FlashAttentionImpl = "triton"
    use_glu_kernel: bool = True
    index_dtype: Literal["int32"] = "int32"
    mask_dtype: Literal["bool"] = "bool"
    version: int = SCHEMA_VERSION
    policy_digest: str = ""

    def __post_init__(self) -> None:
        if not _is_strict_int(self.version) or self.version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported PrecisionPolicy version: {self.version!r}.")
        if not isinstance(self.tier, str) or self.tier not in VALID_PRECISION_TIERS:
            raise ValueError(
                f"PrecisionPolicy.tier must be one of {sorted(VALID_PRECISION_TIERS)}, got {self.tier!r}."
            )
        if (
            self.model_compute_dtype == "float32"
            and self.model_weights_storage_dtype == "native_mixed_bf16_fp32"
        ):
            raise ValueError(
                "model_compute_dtype='float32' requires model_weights_storage_dtype='float32' "
                "so af3.bin bfloat16 weights are explicitly upcast with zero hidden mixed-precision."
            )
        if self.model_compute_dtype == "bfloat16" and self.model_weights_storage_dtype == "float64":
            raise ValueError("Incompatible float64 storage with bfloat16 compute.")
        if self.tier in ("balanced", "fast"):
            if self.model_compute_dtype != "bfloat16":
                raise ValueError(
                    f"PrecisionPolicy.tier={self.tier!r} currently supports empirically measured "
                    f"model_compute_dtype='bfloat16' only, got {self.model_compute_dtype!r} "
                    "(use tier='native' for float32 verification or float64 unit tests)."
                )
            if self.model_weights_storage_dtype == "float64":
                raise ValueError(
                    f"Incompatible float64 storage with PrecisionPolicy.tier={self.tier!r}."
                )
        _verify_or_set_digest(self, "policy_digest", self.compute_digest())

    def compute_digest(self) -> str:
        payload: dict[str, Any] = {
            "version": self.version,
            "param_dtype": self.param_dtype,
            "model_weights_storage_dtype": self.model_weights_storage_dtype,
            "model_compute_dtype": self.model_compute_dtype,
            "output_dtype": self.output_dtype,
            "loss_dtype": self.loss_dtype,
            "matmul_precision": self.matmul_precision,
            "flash_attention_implementation": self.flash_attention_implementation,
            "use_glu_kernel": self.use_glu_kernel,
            "index_dtype": self.index_dtype,
            "mask_dtype": self.mask_dtype,
        }
        # Keep the policy digest of saved native runs stable. Non-native tiers
        # include tier explicitly so Native/Balanced/Fast never collide in caches/resumes.
        if self.tier != "native":
            payload["tier"] = self.tier
        return sha256_canonical_json(payload)

    def verify_digest(self) -> str:
        expected = self.compute_digest()
        if self.policy_digest != expected:
            raise ValueError(
                f"PrecisionPolicy.policy_digest mismatch: got {self.policy_digest!r}, expected {expected!r}."
            )
        return expected

    @classmethod
    def native_af3(
        cls,
        *,
        flash_attention_implementation: FlashAttentionImpl = "triton",
        use_glu_kernel: bool = True,
    ) -> PrecisionPolicy:
        """Official AF3 b2f3d45 native mixed-precision profile (bf16+fp32 weights, bf16 trunk)."""
        return cls(
            tier="native",
            param_dtype="float32",
            model_weights_storage_dtype="native_mixed_bf16_fp32",
            model_compute_dtype="bfloat16",
            output_dtype="float32",
            loss_dtype="float32",
            matmul_precision="default",
            flash_attention_implementation=flash_attention_implementation,
            use_glu_kernel=use_glu_kernel,
        )

    @classmethod
    def balanced_af3(
        cls,
        *,
        flash_attention_implementation: FlashAttentionImpl = "triton",
        use_glu_kernel: bool = True,
    ) -> PrecisionPolicy:
        """Balanced policy. The CUDA profile sets prefix and final pass precision separately."""
        return cls(
            tier="balanced",
            param_dtype="float32",
            model_weights_storage_dtype="native_mixed_bf16_fp32",
            model_compute_dtype="bfloat16",
            output_dtype="float32",
            loss_dtype="float32",
            matmul_precision="default",
            flash_attention_implementation=flash_attention_implementation,
            use_glu_kernel=use_glu_kernel,
        )

    @classmethod
    def fast_af3(
        cls,
        *,
        flash_attention_implementation: FlashAttentionImpl = "triton",
        use_glu_kernel: bool = True,
    ) -> PrecisionPolicy:
        """Fast policy. The CUDA profile sets prefix and final pass precision separately."""
        return cls(
            tier="fast",
            param_dtype="float32",
            model_weights_storage_dtype="native_mixed_bf16_fp32",
            model_compute_dtype="bfloat16",
            output_dtype="float32",
            loss_dtype="float32",
            matmul_precision="default",
            flash_attention_implementation=flash_attention_implementation,
            use_glu_kernel=use_glu_kernel,
        )

    @classmethod
    def for_tier(
        cls,
        tier: PrecisionTier,
        *,
        flash_attention_implementation: FlashAttentionImpl = "triton",
        use_glu_kernel: bool = True,
    ) -> PrecisionPolicy:
        """Construct the canonical AF3 PrecisionPolicy for a named precision tier."""
        if tier == "native":
            return cls.native_af3(
                flash_attention_implementation=flash_attention_implementation,
                use_glu_kernel=use_glu_kernel,
            )
        if tier == "balanced":
            return cls.balanced_af3(
                flash_attention_implementation=flash_attention_implementation,
                use_glu_kernel=use_glu_kernel,
            )
        if tier == "fast":
            return cls.fast_af3(
                flash_attention_implementation=flash_attention_implementation,
                use_glu_kernel=use_glu_kernel,
            )
        raise ValueError(
            f"Unsupported precision tier: {tier!r}; expected one of {sorted(VALID_PRECISION_TIERS)}."
        )

    @classmethod
    def fp32_verification(cls) -> PrecisionPolicy:
        """IEEE float32 AF3 verification profile (upcast weights, xla attention, highest matmul, Evoformer use_glu_kernel=False).

        Note: ``use_glu_kernel=False`` disables GLU kernels on AF3 ``Evoformer.Config``
        exposed switches; official ``atom_cross_att_encoder`` retains fixed
        ``use_glu_kernel=True`` via tokamax default dispatch in ``float32``.
        """
        return cls(
            param_dtype="float32",
            model_weights_storage_dtype="float32",
            model_compute_dtype="float32",
            output_dtype="float32",
            loss_dtype="float32",
            matmul_precision="highest",
            flash_attention_implementation="xla",
            use_glu_kernel=False,
        )

    @classmethod
    def fp64_unit(cls) -> PrecisionPolicy:
        """Pure IEEE float64 profile for independent algebraic/FD unit tests (non-AF3)."""
        return cls(
            param_dtype="float64",
            model_weights_storage_dtype="float64",
            model_compute_dtype="float64",
            output_dtype="float64",
            loss_dtype="float64",
            matmul_precision="highest",
            flash_attention_implementation="xla",
            use_glu_kernel=False,
        )


STOCK_PAIR_ATTENTION_CHUNK_SIZE: Final[tuple[tuple[int | None, int], ...]] = (
    (1536, 128),
    (None, 32),
)
BALANCED_PAIR_ATTENTION_CHUNK_SIZE: Final[tuple[tuple[int | None, int], ...]] = (
    (192, 128),
    (384, 512),
    (1536, 128),
    (None, 32),
)


AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS: Final[tuple[str, ...]] = (
    "evoformer.msa_stack.msa_transition.use_glu_kernel",
    "evoformer.msa_stack.pair_transition.use_glu_kernel",
    "evoformer.msa_stack.triangle_multiplication_incoming.use_glu_kernel",
    "evoformer.msa_stack.triangle_multiplication_outgoing.use_glu_kernel",
    "evoformer.pairformer.pair_transition.use_glu_kernel",
    "evoformer.pairformer.single_transition.use_glu_kernel",
    "evoformer.pairformer.triangle_multiplication_incoming.use_glu_kernel",
    "evoformer.pairformer.triangle_multiplication_outgoing.use_glu_kernel",
    "evoformer.template.template_stack.pair_transition.use_glu_kernel",
    "evoformer.template.template_stack.triangle_multiplication_incoming.use_glu_kernel",
    "evoformer.template.template_stack.triangle_multiplication_outgoing.use_glu_kernel",
)


def find_af3_precision_policy_violation(
    precision_policy: PrecisionPolicy,
) -> tuple[str, str] | None:
    """Return ``(field_path, message)`` for the lexicographically first AF3 trunk precision violation, or ``None``.

    Stdlib-only single source of truth shared by ``validate_af3_precision_policy_contract``,
    ``AF3Adapter`` runtime validation, and default-AF3 API preflight checks.
    """
    precision_policy.verify_digest()
    if precision_policy.model_compute_dtype not in ("bfloat16", "float32"):
        return (
            "precision.model_compute_dtype",
            f"AF3Adapter does not support model_compute_dtype={precision_policy.model_compute_dtype!r}; "
            "supported AF3 trunk compute dtypes are 'bfloat16' and 'float32' "
            "(float64 is reserved for independent algebraic unit tests).",
        )
    if precision_policy.model_weights_storage_dtype not in ("native_mixed_bf16_fp32", "float32"):
        return (
            "precision.model_weights_storage_dtype",
            f"AF3Adapter does not support model_weights_storage_dtype="
            f"{precision_policy.model_weights_storage_dtype!r}; supported storage modes are "
            "'native_mixed_bf16_fp32' and 'float32'.",
        )
    if (
        precision_policy.model_compute_dtype == "float32"
        and precision_policy.model_weights_storage_dtype != "float32"
    ):
        return (
            "precision.model_weights_storage_dtype",
            "AF3Adapter float32 compute requires model_weights_storage_dtype='float32'.",
        )
    if precision_policy.output_dtype not in ("float32", "bfloat16"):
        return (
            "precision.output_dtype",
            f"AF3Adapter does not support output_dtype={precision_policy.output_dtype!r}; "
            "supported AF3 output dtypes are 'float32' and 'bfloat16'.",
        )
    if precision_policy.param_dtype not in ("float32", "bfloat16"):
        return (
            "precision.param_dtype",
            f"AF3Adapter does not support param_dtype={precision_policy.param_dtype!r}; "
            "supported AF3 input param dtypes are 'float32' and 'bfloat16'.",
        )
    return None


def validate_af3_precision_policy_contract(precision_policy: PrecisionPolicy) -> None:
    """Stdlib-only AF3 trunk precision contract validation shared across adapter and preflight."""
    violation = find_af3_precision_policy_violation(precision_policy)
    if violation is not None:
        raise ValueError(violation[1])


def build_af3_effective_kernel_policy_from_precision(
    precision_policy: PrecisionPolicy,
    *,
    evoformer_config_fields: Mapping[str, bool] | None = None,
    compute_backend: ComputeBackend = "native",
    execution_mode: ExecutionMode = "auto",
    implementation: Implementation | None = None,
    use_canonical_vjp_forward: bool = True,
    fast_cuda_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Stdlib-only canonical builder for AF3 trunk effective kernel & precision metadata.

    Shared by ``AF3Adapter.effective_kernel_policy`` and no-weights ``check(resume)`` /
    pre-load ``resume`` probes so both derive identical pure-host metadata strictly from
    the real active ``PrecisionPolicy`` without copying saved snapshot values or importing
    JAX/AF3.
    """
    validate_af3_precision_policy_contract(precision_policy)
    if not isinstance(compute_backend, str) or compute_backend not in VALID_COMPUTE_BACKENDS:
        raise ValueError(
            f"compute_backend must be one of {sorted(VALID_COMPUTE_BACKENDS)}, got {compute_backend!r}."
        )
    if not isinstance(execution_mode, str) or execution_mode not in VALID_EXECUTION_MODES:
        raise ValueError(
            f"execution_mode must be one of {sorted(VALID_EXECUTION_MODES)}, got {execution_mode!r}."
        )
    _, eff_impl = resolve_tier_and_implementation(
        precision_tier=precision_policy.tier,
        implementation=implementation,
    )
    use_glu = bool(precision_policy.use_glu_kernel)
    if evoformer_config_fields is None:
        evo_fields = {k: use_glu for k in AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS}
    else:
        evo_fields = {str(k): bool(v) for k, v in sorted(evoformer_config_fields.items())}
    out: dict[str, Any] = {
        "policy_digest": precision_policy.policy_digest,
        "forward_execution": (
            "canonical_shared_vjp" if use_canonical_vjp_forward else "legacy_plain"
        ),
        "model_compute_dtype": precision_policy.model_compute_dtype,
        "model_weights_storage_dtype": precision_policy.model_weights_storage_dtype,
        "matmul_precision": precision_policy.matmul_precision,
        "attention": {
            "scope": "evoformer_grid_self_attention",
            "flash_attention_implementation": precision_policy.flash_attention_implementation,
        },
        "glu": {
            "requested_use_glu_kernel": use_glu,
            "evoformer_config_scope": "evoformer_base_config_fields_only",
            "evoformer_use_glu_kernel": use_glu,
            "evoformer_config_fields": evo_fields,
            "atom_encoder_transition_block_use_glu_kernel": True,
            "atom_encoder_glu_dispatch": "tokamax_default_dispatch",
            "atom_encoder_glu_implementation_arg": None,
            "atom_encoder_has_differentiable_design_var_path": False,
            "note": (
                "PrecisionPolicy.use_glu_kernel controls AF3 Evoformer.Config exposed "
                "BaseConfig fields only; unmodified official atom_cross_att_encoder "
                "(diffusion_transformer.transition_block) fixes use_glu_kernel=True with "
                "tokamax.gated_linear_unit default dispatch (implementation=None), "
                "independent of model_compute_dtype. Within a single step, atom_cross_att_encoder "
                "has no differentiable path from DesignVars (StepFeaturesDiff), though per-step "
                "discrete selection (e.g. dynamic_argmax) can change atom inputs across steps."
            ),
        },
    }
    if compute_backend != "native":
        cb_info: dict[str, Any] = {
            "name": compute_backend,
            "af3_trunk_backend": "jax_xla_tokamax_triton_cublas",
            "pretrunk_jit": True,
            "device_cached_static_packing": True,
            "bit_exact_ref_conformer_reuse": True,
            "precision_semantics": "strict_same_precision_native_parity",
        }
        if compute_backend == "pr2_m2":
            cb_info["precision_semantics"] = "native_dtypes_rematerialized_graph"
            cb_info["remat_msa_stack"] = True
            cb_info["remat_template"] = True
            cb_info["template_remat_structure"] = "single_level_per_template"
            cb_info["deduplicated_aux_pack_cache"] = True
        cb_info["shared_recycle_executable_no_atoms"] = True
        cb_info["explicit_params_jit"] = True
        _chunk_spec = (
            BALANCED_PAIR_ATTENTION_CHUNK_SIZE
            if precision_policy.tier == "balanced"
            else STOCK_PAIR_ATTENTION_CHUNK_SIZE
        )
        cb_info["pair_attention_chunk_size"] = [[u, c] for u, c in _chunk_spec]
        cb_info["two_pass_last_state_vjp_reuse"] = True
        cb_info["two_pass_strict_zero_cotangent_prune"] = True
        cb_info["two_pass_last_only_prefix_boundary_reuse"] = True
        cb_info["cross_step_last_only_prefix_boundary_reuse"] = True
        cuda_active = bool(fast_cuda_info.get("active", False)) if fast_cuda_info is not None else False
        cuda_fwd_prec = (
            str(fast_cuda_info.get("fwd_precision", "FAST_FP8"))
            if fast_cuda_info is not None
            else "FAST_FP8"
        )
        default_ekp_grad_prec = "TF32" if eff_impl == "balanced_cuda" else "BF16"
        cuda_grad_prec = (
            str(fast_cuda_info.get("grad_precision", default_ekp_grad_prec))
            if fast_cuda_info is not None
            else default_ekp_grad_prec
        )
        cuda_allow_graph = (
            bool(fast_cuda_info.get("allow_cuda_graph", False))
            if fast_cuda_info is not None
            else False
        )
        cuda_template_gradient = (
            bool(fast_cuda_info.get("template_gradient", False))
            if fast_cuda_info is not None
            else False
        )
        if fast_cuda_info is not None:
            if cuda_active:
                fwd_slug = cuda_fwd_prec.lower()
                grad_slug = cuda_grad_prec.lower()
                cb_info["af3_trunk_backend"] = f"sbp_cuda_r10_{grad_slug}_last_{fwd_slug}_prefix"
                cb_info["precision_semantics"] = f"mixed_cuda_{grad_slug}_last_{fwd_slug}_prefix"
                cb_info["fast_cuda_active"] = True
                cb_info["fast_cuda_deterministic"] = bool(fast_cuda_info.get("deterministic", True))
                cb_info["fast_cuda_runtime_dependency"] = "nvidia_driver>=580,cuda13_sbp_bundle"
                cb_info["fast_cuda_bundle_manifest_sha256"] = str(fast_cuda_info["manifest_sha256"])
                cb_info["fast_cuda_grad_lib_sha256"] = str(fast_cuda_info["grad_lib_sha256"])
                cb_info["fast_cuda_fwd_lib_sha256"] = str(fast_cuda_info["fwd_lib_sha256"])
                cb_info["cross_backend_1e4_applicable"] = False
                if (
                    eff_impl == "balanced_cuda"
                    or "fwd_precision" in fast_cuda_info
                    or "grad_precision" in fast_cuda_info
                    or "allow_cuda_graph" in fast_cuda_info
                    or "template_gradient" in fast_cuda_info
                ):
                    cb_info["cuda_prefix_precision"] = cuda_fwd_prec
                    cb_info["cuda_grad_precision"] = cuda_grad_prec
                    cb_info["cuda_allow_graph"] = cuda_allow_graph
                    cb_info["cuda_template_gradient"] = cuda_template_gradient
            else:
                cb_info["fast_cuda_active"] = False
                cb_info["fast_cuda_fallback_reason"] = str(
                    fast_cuda_info.get("fallback_reason", "fast_cuda_unavailable")
                )
        out["compute_backend"] = cb_info
    else:
        cuda_active = False
        cuda_fwd_prec = "FAST_FP8"
        cuda_grad_prec = "BF16"
        cuda_allow_graph = False
        cuda_template_gradient = False
    if precision_policy.tier != "native" or execution_mode != "auto" or eff_impl != "native":
        is_empirical_bf16_m2 = (
            precision_policy.tier in ("balanced", "fast")
            and compute_backend == "pr2_m2"
            and use_canonical_vjp_forward
            and precision_policy.model_weights_storage_dtype == "native_mixed_bf16_fp32"
            and precision_policy.model_compute_dtype == "bfloat16"
            and precision_policy.output_dtype == "float32"
            and precision_policy.param_dtype == "float32"
            and precision_policy.loss_dtype == "float32"
            and precision_policy.matmul_precision == "default"
            and precision_policy.flash_attention_implementation == "triton"
            and bool(precision_policy.use_glu_kernel)
        )
        if precision_policy.tier == "native":
            if compute_backend == "native":
                dtype_profile = f"native_{precision_policy.model_compute_dtype}"
                tier_status = "native_pr1_reference"
                verified_scope = (
                    "rtx4090_24gb_single_and_dual_state"
                    if precision_policy.model_compute_dtype in ("bfloat16", "float32")
                    else "unverified_custom_override"
                )
            else:
                dtype_profile = f"explicit_{precision_policy.model_compute_dtype}_{compute_backend}"
                tier_status = "explicit_compute_backend_override"
                verified_scope = (
                    "rtx4090_24gb_single_and_dual_state"
                    if (compute_backend == "pr2_m2" and precision_policy.model_compute_dtype in ("bfloat16", "float32"))
                    else "explicit_override_outside_m3_default_matrix"
                )
        elif fast_cuda_info is not None and cuda_active:
            fwd_slug = cuda_fwd_prec.lower()
            grad_slug = cuda_grad_prec.lower()
            if eff_impl == "balanced_cuda":
                dtype_profile = f"balanced_cuda_{grad_slug}_last_{fwd_slug}_prefix_rtx4090"
                tier_status = "balanced_cuda_sbp_r10_verified_bundle"
            else:
                dtype_profile = f"fast_cuda_{grad_slug}_last_{fwd_slug}_prefix_rtx4090"
                tier_status = "fast_cuda_sbp_r10_verified_bundle"
            verified_scope = "rtx4090_24gb_driver580_cuda13_single_and_multistate"
        elif fast_cuda_info is not None and not cuda_active:
            dtype_profile = "empirical_bf16_pr2_m2_rtx4090"
            tier_status = (
                "balanced_cuda_jax_pr2_m2_fallback"
                if eff_impl == "balanced_cuda"
                else "fast_tier_jax_pr2_m2_fallback"
            )
            verified_scope = "rtx4090_24gb_single_and_dual_state"
        elif is_empirical_bf16_m2:
            dtype_profile = "empirical_bf16_pr2_m2_rtx4090"
            tier_status = "empirical_bf16_selected_fp16_pareto_dominated"
            verified_scope = "rtx4090_24gb_single_and_dual_state"
        else:
            dtype_profile = f"explicit_{precision_policy.model_compute_dtype}_{compute_backend}"
            tier_status = "explicit_override_non_default_tier_backend"
            verified_scope = "explicit_override_outside_m3_default_matrix"

        fallback_occurred = bool(
            eff_impl in CUDA_IMPLEMENTATIONS and fast_cuda_info is not None and not cuda_active
        )
        fallback_reason = (
            str(fast_cuda_info.get("fallback_reason", "cuda_unavailable"))
            if fallback_occurred and fast_cuda_info is not None
            else None
        )
        if eff_impl == "balanced_cuda" and not cuda_active:
            actual_impl = "balanced_jax"
        elif eff_impl == "fast" and fallback_occurred:
            actual_impl = "fast_jax_fallback"
        else:
            actual_impl = eff_impl
        req_backend = "sbp_cuda_r10" if eff_impl in CUDA_IMPLEMENTATIONS else "jax_xla_tokamax_triton_cublas"
        act_backend = "sbp_cuda_r10" if cuda_active else "jax_xla_tokamax_triton_cublas"
        recycle_carry = "float32"
        if cuda_active:
            recycle_carry = (
                "float32_host_float32_device"
                if cuda_fwd_prec in ("FP16_PAIR32", "TF32", "FP32")
                else "float32_host_bf16_device"
            )
        out["execution"] = {
            "precision_tier": precision_policy.tier,
            "requested_tier": precision_policy.tier,
            "actual_tier": precision_policy.tier,
            "implementation": eff_impl,
            "requested_implementation": eff_impl,
            "actual_implementation": actual_impl,
            "execution_mode": execution_mode,
            "requested_execution_mode": execution_mode,
            "actual_execution_mode": execution_mode,
            "effective_compute_backend": compute_backend,
            "requested_backend": req_backend,
            "actual_backend": act_backend,
            "fallback_occurred": fallback_occurred,
            "fallback_reason": fallback_reason,
            **(
                {"actual_cuda_grad_precision": (cuda_grad_prec.lower() if cuda_active else None)}
                if eff_impl in CUDA_IMPLEMENTATIONS
                else {}
            ),
            "native_mode_compute_invariant": (
                precision_policy.tier == "native" and compute_backend == "native"
            ),
            "provisional": False,
            "dtype_profile": dtype_profile,
            "tier_validation_status": tier_status,
            "module_dtypes": {
                "weights_storage": precision_policy.model_weights_storage_dtype,
                "trunk_compute": (
                    f"{cuda_grad_prec.lower()}_last_recycle_and_{cuda_fwd_prec.lower()}_prefix_cuda"
                    if cuda_active
                    else precision_policy.model_compute_dtype
                ),
                "recycle_carry": recycle_carry,
                "distogram_output": precision_policy.output_dtype,
                "param_dtype": precision_policy.param_dtype,
                "loss_dtype": precision_policy.loss_dtype,
                "matmul_precision": precision_policy.matmul_precision,
                "linear_layout": "row_major_hm_linear" if use_canonical_vjp_forward else "unconstrained",
            },
            "verified_scope": verified_scope,
        }
    return out


# ---------------------------------------------------------------------------
# Immutable topology and per-step model identity
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class LigandSpec:
    """Immutable specification of a given small-molecule ligand (AF3-compatible)."""

    kind: Literal["ccd", "smiles", "user_ccd"]
    ccd_ids: tuple[str, ...] = ()
    smiles: str | None = None
    user_ccd_mmcif: str | None = None
    description: str | None = None
    ligand_digest: str = ""

    def __post_init__(self) -> None:
        if self.kind == "ccd" and (not self.ccd_ids or self.smiles is not None):
            raise ValueError("CCD ligand requires non-empty ccd_ids and smiles=None.")
        if self.kind == "smiles" and (not self.smiles or self.ccd_ids):
            raise ValueError("SMILES ligand requires non-empty smiles and empty ccd_ids.")
        if self.kind == "user_ccd" and (not self.ccd_ids or not self.user_ccd_mmcif):
            raise ValueError("user_ccd ligand requires non-empty ccd_ids and user_ccd_mmcif.")
        object.__setattr__(self, "ccd_ids", tuple(self.ccd_ids))
        _verify_or_set_digest(self, "ligand_digest", self.compute_digest())

    def compute_digest(self) -> str:
        return sha256_canonical_json({
            "kind": self.kind,
            "ccd_ids": list(self.ccd_ids),
            "smiles": self.smiles,
            "user_ccd_mmcif": self.user_ccd_mmcif,
        })

    def verify_digest(self) -> str:
        expected = self.compute_digest()
        if self.ligand_digest != expected:
            raise ValueError(
                f"LigandSpec.ligand_digest mismatch: got {self.ligand_digest!r}, expected {expected!r}."
            )
        return expected


@dataclasses.dataclass(frozen=True, kw_only=True)
class ChainSpec:
    """Static business chain metadata in ``StateTopologyMap``.

    ``business_entity_id`` and ``copy_index`` are permanent business identifiers
    (never altered by sequence mutations), strictly separated from per-step AF3
    ``ModelIdentityFeatures``. ``af3_chain_id`` optionally records the canonical
    AF3 internal chain label (e.g. ``'A'``, ``'B'``) assigned in state order.
    """

    chain_id: ChainId
    business_entity_id: BusinessEntityId
    copy_index: int
    kind: Literal["protein", "ligand"]
    ligand_spec: LigandSpec | None = None
    residue_span: tuple[int, int] | None = None
    token_span: tuple[int, int] = (0, 0)
    af3_chain_id: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str("chain_id", self.chain_id)
        _require_non_empty_str("business_entity_id", self.business_entity_id)
        if self.af3_chain_id is not None:
            _require_non_empty_str("af3_chain_id", self.af3_chain_id)
        if self.copy_index < 1:
            raise ValueError(f"copy_index must be >= 1, got {self.copy_index}.")
        if self.kind == "protein":
            if self.ligand_spec is not None:
                raise ValueError("Protein chain cannot carry ligand_spec.")
            if self.residue_span is None or self.residue_span[1] <= self.residue_span[0]:
                raise ValueError(
                    f"Protein chain requires non-empty residue_span, got {self.residue_span}."
                )
        else:
            if self.ligand_spec is None:
                raise ValueError("Ligand chain requires ligand_spec.")
            if self.residue_span is not None:
                raise ValueError(
                    "Ligand chain must not occupy protein residue axis (residue_span must be None)."
                )
        if self.token_span[1] <= self.token_span[0]:
            raise ValueError(f"Chain requires non-empty token_span, got {self.token_span}.")


@dataclasses.dataclass(frozen=True, kw_only=True)
class DesignBinding:
    """Mapping from global design variable slots to editable protein residues in a state."""

    var_id: VarId
    var_indices: tuple[int, ...]
    chain_id: ChainId
    residue_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        _require_non_empty_str("var_id", self.var_id)
        _require_non_empty_str("chain_id", self.chain_id)
        object.__setattr__(self, "var_indices", tuple(int(i) for i in self.var_indices))
        object.__setattr__(self, "residue_indices", tuple(int(i) for i in self.residue_indices))
        if not self.var_indices or len(self.var_indices) != len(self.residue_indices):
            raise ValueError(
                "DesignBinding requires non-empty equal-length var_indices and residue_indices."
            )
        if len(set(self.residue_indices)) != len(self.residue_indices):
            raise ValueError("Duplicate target residue_indices inside a single DesignBinding.")


@dataclasses.dataclass(frozen=True, kw_only=True)
class DesignSpace:
    """Global design variable space and explicit 20-AA alphabet metadata (v=1)."""

    vars: Mapping[VarId, int]
    aa_alphabet: tuple[str, ...]
    alphabet_digest: str
    space_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not _is_strict_int(self.version) or self.version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported DesignSpace version: {self.version!r}.")
        aa_tuple = tuple(self.aa_alphabet)
        if len(aa_tuple) != 20 or len(set(aa_tuple)) != 20:
            raise ValueError("DesignSpace.aa_alphabet must have 20 unique standard amino acid letters.")
        object.__setattr__(self, "aa_alphabet", aa_tuple)
        _require_non_empty_str("alphabet_digest", self.alphabet_digest)
        frozen_vars: dict[VarId, int] = {}
        for var_id, length in self.vars.items():
            _require_non_empty_str("var_id", var_id)
            if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
                raise ValueError(f"DesignSpace var {var_id!r} must have length > 0, got {length!r}.")
            frozen_vars[var_id] = length
        object.__setattr__(self, "vars", MappingProxyType(frozen_vars))
        _verify_or_set_digest(self, "space_digest", self.compute_digest())

    def compute_digest(self) -> str:
        return sha256_canonical_json({
            "version": self.version,
            "vars": {k: self.vars[k] for k in sorted(self.vars)},
            "aa_alphabet": list(self.aa_alphabet),
            "alphabet_digest": self.alphabet_digest,
        })

    def verify_digest(self) -> str:
        expected = self.compute_digest()
        if self.space_digest != expected:
            raise ValueError(
                f"DesignSpace.space_digest mismatch: got {self.space_digest!r}, expected {expected!r}."
            )
        return expected


def validate_aa_bias_shapes(
    aa_bias: FloatArray | Mapping[VarId, FloatArray] | None,
    design_space: DesignSpace,
) -> None:
    """Pre-trace structural validation for global ``(20,)`` or per-var ``(L_v, 20)`` bias.

    Explicitly rejects ambiguous or implicitly-broadcastable shapes such as
    bare ``(L_v, 20)``, ``(1, 20)``, ``(20, 1)``, unknown ``VarId`` keys, or
    per-var arrays whose leading length does not equal ``design_space.vars[v]``.
    """
    if aa_bias is None:
        return
    if isinstance(aa_bias, Mapping):
        for var_id, arr in aa_bias.items():
            if var_id not in design_space.vars:
                raise ValueError(
                    f"aa_bias contains unknown var_id {var_id!r}; "
                    f"expected subset of {sorted(design_space.vars)}."
                )
            if not hasattr(arr, "shape"):
                raise TypeError(f"aa_bias[{var_id!r}] must be an ArrayLike, got {type(arr).__name__}.")
            expected_shape = (design_space.vars[var_id], 20)
            if tuple(arr.shape) != expected_shape:
                raise ValueError(
                    f"aa_bias[{var_id!r}] must have exact shape {expected_shape}, got {tuple(arr.shape)}."
                )
        return
    if not hasattr(aa_bias, "shape"):
        raise TypeError(
            f"Global aa_bias must be an ArrayLike of shape (20,) or Mapping[VarId, ArrayLike], "
            f"got {type(aa_bias).__name__}."
        )
    if tuple(aa_bias.shape) != (20,):
        raise ValueError(
            f"Global aa_bias must have exact shape (20,) (use Mapping[VarId, (L_v, 20)] "
            f"for position-specific bias); got {tuple(aa_bias.shape)}."
        )


def validate_allowed_aa_mask_shapes(
    allowed_aa_mask: Mapping[VarId, BoolArray] | None,
    design_space: DesignSpace,
) -> None:
    """Pre-trace structural validation for per-var ``allowed_aa_mask`` ``(L_v, 20)``."""
    if allowed_aa_mask is None:
        return
    if not isinstance(allowed_aa_mask, Mapping):
        raise TypeError(
            f"allowed_aa_mask must be Mapping[VarId, BoolArray] | None, got {type(allowed_aa_mask).__name__}."
        )
    for var_id, mask in allowed_aa_mask.items():
        if var_id not in design_space.vars:
            raise ValueError(
                f"allowed_aa_mask contains unknown var_id {var_id!r}; "
                f"expected subset of {sorted(design_space.vars)}."
            )
        if not hasattr(mask, "shape"):
            raise TypeError(
                f"allowed_aa_mask[{var_id!r}] must be an ArrayLike, got {type(mask).__name__}."
            )
        expected_shape = (design_space.vars[var_id], 20)
        if tuple(mask.shape) != expected_shape:
            raise ValueError(
                f"allowed_aa_mask[{var_id!r}] must have exact shape {expected_shape}, "
                f"got {tuple(mask.shape)}."
            )


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateTopologyMap:
    """Run-static chain, residue, and token topology for one state (v=1).

    Contains NO mutable atom indices and NO mutable AF3 entity_id/sym_id.
    """

    state_id: StateId
    chains: tuple[ChainSpec, ...]
    residue_to_chain: IntArray
    residue_to_token: IntArray
    token_to_chain: IntArray
    token_to_residue: IntArray
    design_bindings: tuple[DesignBinding, ...]
    num_residues: int
    num_tokens: int
    topology_digest: str
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_non_empty_str("state_id", self.state_id)
        _require_non_empty_str("topology_digest", self.topology_digest)
        object.__setattr__(self, "chains", tuple(self.chains))
        object.__setattr__(self, "design_bindings", tuple(self.design_bindings))
        if self.num_residues < 0 or self.num_tokens <= 0 or self.num_tokens < self.num_residues:
            raise ValueError(
                f"Invalid topology counts: num_residues={self.num_residues}, num_tokens={self.num_tokens}."
            )


@dataclasses.dataclass(frozen=True, kw_only=True)
class ModelIdentityFeatures:
    """Per-step AF3 model identity arrays derived from the full discrete chain sequences.

    Strictly separated from run-static ``StateTopologyMap`` business identities.
    Passed as traced arrays to ``AF3Adapter``; ``identity_digest`` MUST NOT enter
    Tier 1b JIT compilation keys.
    """

    asym_id: IntArray       # int32[(token_bucket,)]
    entity_id: IntArray     # int32[(token_bucket,)]
    sym_id: IntArray        # int32[(token_bucket,)]
    token_bucket: int
    identity_digest: str
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_non_empty_str("identity_digest", self.identity_digest)
        if self.token_bucket <= 0:
            raise ValueError(f"token_bucket must be > 0, got {self.token_bucket}.")


@dataclasses.dataclass(frozen=True, kw_only=True)
class GatherInfoArrays:
    """Backend-agnostic mirror of AF3 ``atom_layout.GatherInfo`` arrays."""

    gather_idxs: IntArray
    gather_mask: BoolArray
    input_shape: IntArray


@dataclasses.dataclass(frozen=True, kw_only=True)
class AF3AtomFeatures:
    """Concrete AF3 atomic-level input arrays for ``evoformer_conditioning``."""

    ref_pos: FloatArray               # float32[(token_bucket, 24, 3)]
    ref_mask: BoolArray               # bool[(token_bucket, 24)]
    ref_element: IntArray             # int32[(token_bucket, 24)]
    ref_charge: FloatArray            # float32[(token_bucket, 24)]
    ref_atom_name_chars: IntArray     # int32[(token_bucket, 24, 4)]
    ref_space_uid: IntArray           # int32[(token_bucket, 24)]
    pred_dense_atom_mask: BoolArray   # bool[(token_bucket, 24)]
    token_atoms_to_queries: GatherInfoArrays
    tokens_to_queries: GatherInfoArrays
    tokens_to_keys: GatherInfoArrays
    queries_to_keys: GatherInfoArrays
    queries_to_token_atoms: GatherInfoArrays


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepAtomMap:
    """Per-build atom-axis layout and AF3 reference-conformer arrays (Tier 1a, v=1).

    Under ``fixed_x``, binds the static UNK backbone carrier (independent of real
    hard candidate identity). Under ``dynamic_argmax``, binds the single pre-trace
    hard decision and sequential ``feature_seed`` conformer build; never reused
    across mutated hard sequences.

    Axis & storage contract:
    - ``num_active_atoms`` is the logical active heavy-atom count (``0 <= num_active_atoms <= atom_bucket``).
    - ``atom_to_token`` has padded shape ``(atom_bucket,)`` (``int32``, inactive padded slots ``-1``)
      so all numeric arrays remain shape-stable within ``(token_bucket, atom_bucket)``.
    - ``token_atom_spans`` has logical shape ``(T_s, 2)`` with half-open ``[start, end)``
      ranges inside ``[0, num_active_atoms)``.
    - Neither ``num_active_atoms`` nor ``atom_map_digest`` may enter Tier 1b JIT compile keys.
    """

    atom_to_token: IntArray
    token_atom_spans: IntArray
    chain_atom_spans: Mapping[ChainId, tuple[int, int]]
    token_bucket: int
    atom_bucket: int
    atomic_feature_mode: AtomicFeatureMode
    feature_seed: int
    external_env_digest: str
    atom_map_digest: str
    af3_atom_features: AF3AtomFeatures
    num_active_atoms: int = 0
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_non_empty_str("atom_map_digest", self.atom_map_digest)
        _require_non_empty_str("external_env_digest", self.external_env_digest)
        if self.token_bucket <= 0 or self.atom_bucket <= 0:
            raise ValueError("token_bucket and atom_bucket must be > 0.")
        if (
            not isinstance(self.num_active_atoms, int)
            or isinstance(self.num_active_atoms, bool)
            or not (0 <= self.num_active_atoms <= self.atom_bucket)
        ):
            raise ValueError(
                f"num_active_atoms must be int in [0, {self.atom_bucket}], got {self.num_active_atoms!r}."
            )
        if hasattr(self.atom_to_token, "shape") and tuple(self.atom_to_token.shape) != (self.atom_bucket,):
            raise ValueError(
                f"atom_to_token must have padded shape ({self.atom_bucket},), "
                f"got {tuple(self.atom_to_token.shape)}."
            )
        object.__setattr__(
            self,
            "chain_atom_spans",
            MappingProxyType({
                str(k): (int(v[0]), int(v[1])) for k, v in self.chain_atom_spans.items()
            }),
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class AF3TemplateArrays:
    """Run-static AF3 template arrays for one state (padded to ``token_bucket``)."""

    aatype: IntArray            # int32[(num_templates, token_bucket)]
    atom_positions: FloatArray  # float32[(num_templates, token_bucket, 24, 3)]
    atom_mask: BoolArray        # bool[(num_templates, token_bucket, 24)]


@dataclasses.dataclass(frozen=True, kw_only=True)
class AF3BondArrays:
    """Run-static AF3 covalent bond GatherInfo arrays for ``_embed_bonds``."""

    tokens_to_polymer_ligand_bonds: GatherInfoArrays
    tokens_to_ligand_ligand_bonds: GatherInfoArrays


@dataclasses.dataclass(frozen=True, kw_only=True)
class ReferenceStructure:
    """Isolated reference structure for loss evaluation / comparison ONLY.

    MUST NEVER enter AF3 template channels.
    """

    name: str
    coordinates: FloatArray
    atom_mask: BoolArray
    token_indices: IntArray | None = None
    metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    reference_digest: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_str("name", self.name)
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata))


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateMasks:
    """Explicit boolean masks on residue, token, pair, and atom axes (v=1)."""

    editable_residue_mask: BoolArray   # bool[(R_s,)]
    fixed_residue_mask: BoolArray      # bool[(R_s,)] == ~editable_residue_mask
    msa_homolog_mask: BoolArray        # bool[(R_s,)] orthogonal to editable_residue_mask
    template_residue_mask: BoolArray   # bool[(R_s,)]
    protein_token_mask: BoolArray      # bool[(T_s,)]
    ligand_token_mask: BoolArray       # bool[(T_s,)]
    designable_token_mask: BoolArray   # bool[(T_s,)]
    token_valid_mask: BoolArray        # bool[(T_s,)] (logical unpadded)
    pair_valid_mask: BoolArray         # bool[(T_s, T_s)]
    atom_valid_mask: BoolArray | None = None  # bool[(A_s,)] populated per StepAtomMap
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class FrozenBackgroundMSA:
    """Run-static frozen background MSA arrays and exact query-cell provenance."""

    static_rows: IntArray                      # int8/int32[(msa_bucket, token_bucket)]
    msa_mask: BoolArray                        # bool[(msa_bucket, token_bucket)]
    deletion_matrix: IntArray                  # int8/int32[(msa_bucket, token_bucket)]
    is_query_cell: BoolArray                   # bool[(msa_bucket, token_bucket)]
    static_homolog_profile_counts: FloatArray  # float32[(token_bucket, 31)] non-query counts
    effective_unpaired_depth: FloatArray       # float32[(token_bucket,)] N_c (>=1); 1 for masked/query-only
    static_deletion_mean: FloatArray           # float32[(token_bucket,)] sum(del)/N_c (query row included)
    num_alignments: IntArray                   # int32[()]
    msa_bucket: int
    need_msa_pairing: bool
    resolve_msa_overlaps: bool
    msa_digest: str
    # Fixed-MSA selection provenance (all default to AF3 mode / None for full backward compatibility).
    msa_sampling: MsaSamplingMode = "af3"
    msa_budget: int | None = None
    source_num_alignments: int | None = None
    selected_row_indices: IntArray | None = None
    msa_selection_seed: int | None = None
    msa_selection_digest: str | None = None


_ALLOWED_AF3_PIPELINE_OPTION_KEYS: Final[frozenset[str]] = frozenset({
    "conformer_max_iterations",
    "ref_max_modified_date",
    "drop_ligand_leaving_atoms",
    "fix_standalone_glycans",
})


def _validate_and_freeze_bonded_atom_pairs(
    pairs: Sequence[tuple[tuple[str, int, str], tuple[str, int, str]]],
) -> tuple[tuple[tuple[str, int, str], tuple[str, int, str]], ...]:
    normalized: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []
    for idx, pair in enumerate(pairs):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(
                f"bonded_atom_pairs[{idx}] must be a 2-tuple of (chain_id, res_id, atom_name) endpoints."
            )
        endpoints: list[tuple[str, int, str]] = []
        for end_i, ep in enumerate(pair):
            if not isinstance(ep, (tuple, list)) or len(ep) != 3:
                raise ValueError(
                    f"bonded_atom_pairs[{idx}][{end_i}] must be a 3-tuple (chain_id, res_id, atom_name)."
                )
            cid, rid, aname = ep
            _require_non_empty_str(f"bonded_atom_pairs[{idx}][{end_i}].chain_id", cid)
            if not isinstance(rid, int) or isinstance(rid, bool) or rid < 1:
                raise ValueError(
                    f"bonded_atom_pairs[{idx}][{end_i}].res_id must be 1-based positive int, got {rid!r}."
                )
            _require_non_empty_str(f"bonded_atom_pairs[{idx}][{end_i}].atom_name", aname)
            endpoints.append((cid, rid, aname))
        normalized.append((endpoints[0], endpoints[1]))
    return tuple(normalized)


def _validate_and_freeze_af3_pipeline_options(
    options: Mapping[str, Any],
) -> Mapping[str, Any]:
    if not isinstance(options, Mapping):
        raise TypeError(
            f"af3_pipeline_options must be a Mapping, got {type(options).__name__}."
        )
    unknown = set(options.keys()) - _ALLOWED_AF3_PIPELINE_OPTION_KEYS
    if unknown:
        raise ValueError(
            f"Unknown af3_pipeline_options keys: {sorted(unknown)}; "
            f"allowed keys are {sorted(_ALLOWED_AF3_PIPELINE_OPTION_KEYS)}."
        )
    validated: dict[str, Any] = {}
    if "conformer_max_iterations" in options:
        val = options["conformer_max_iterations"]
        if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val <= 0):
            raise ValueError(
                f"af3_pipeline_options[conformer_max_iterations] must be positive int or None, got {val!r}."
            )
        validated["conformer_max_iterations"] = val
    if "ref_max_modified_date" in options:
        val = options["ref_max_modified_date"]
        if isinstance(val, datetime.date) and not isinstance(val, datetime.datetime):
            val = val.isoformat()
        if val is not None:
            if not isinstance(val, str):
                raise ValueError(
                    f"af3_pipeline_options[ref_max_modified_date] must be ISO date str or None, got {val!r}."
                )
            datetime.date.fromisoformat(val)
        validated["ref_max_modified_date"] = val
    for bool_key in ("drop_ligand_leaving_atoms", "fix_standalone_glycans"):
        if bool_key in options:
            val = options[bool_key]
            if not isinstance(val, bool):
                raise ValueError(
                    f"af3_pipeline_options[{bool_key!r}] must be bool, got {val!r}."
                )
            validated[bool_key] = val
    return freeze_json_value(validated)


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateStaticInput:
    """Run-static per-state data container (Tier 0, read-only, v=1).

    ``fixed_protein_aa`` is indexed in ``DesignSpace.aa_alphabet`` order
    (``0..19`` at fixed protein residues, sentinel ``-1`` at editable residues).
    ``bonded_atom_pairs`` preserves raw user covalent bonds in business
    ``(chain_id, 1-based res_id, atom_name)`` coordinates for step atom-map
    reconstruction; ``af3_pipeline_options`` stores strictly validated known
    AF3 preprocessing flags. Both are bound into ``static_digest``.
    """

    state_id: StateId
    fixed_protein_aa: IntArray         # int32[(R_s,)] in DesignSpace.aa_alphabet order; -1 at editable
    ligands: tuple[LigandSpec, ...]
    background_msa: FrozenBackgroundMSA
    templates: AF3TemplateArrays
    bonds: AF3BondArrays
    residue_index: IntArray            # int32[(token_bucket,)]
    token_index: IntArray              # int32[(token_bucket,)]
    token_mask_padded: BoolArray       # bool[(token_bucket,)]
    token_bucket: int
    atom_bucket: int
    feature_seed: int
    external_env_digest: str
    alphabet_digest: str = ""
    reference_structures: Mapping[str, ReferenceStructure] = dataclasses.field(default_factory=dict)
    user_ccd_mmcif: str | None = None
    bonded_atom_pairs: tuple[tuple[tuple[str, int, str], tuple[str, int, str]], ...] = ()
    af3_pipeline_options: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    static_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_non_empty_str("state_id", self.state_id)
        object.__setattr__(self, "ligands", tuple(self.ligands))
        object.__setattr__(self, "reference_structures", freeze_shallow_mapping(self.reference_structures))
        object.__setattr__(
            self,
            "bonded_atom_pairs",
            _validate_and_freeze_bonded_atom_pairs(self.bonded_atom_pairs),
        )
        object.__setattr__(
            self,
            "af3_pipeline_options",
            _validate_and_freeze_af3_pipeline_options(self.af3_pipeline_options),
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class PreparedProblem:
    """Immutable output of ``InputPrepare.prepare`` (Tier 0)."""

    design_space: DesignSpace
    init_vars: DesignVars
    state_statics: Mapping[StateId, StateStaticInput]
    topology_maps: Mapping[StateId, StateTopologyMap]
    static_masks: Mapping[StateId, StateMasks]
    problem_digest: str
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "init_vars", freeze_shallow_mapping(self.init_vars))
        object.__setattr__(self, "state_statics", freeze_shallow_mapping(self.state_statics))
        object.__setattr__(self, "topology_maps", freeze_shallow_mapping(self.topology_maps))
        object.__setattr__(self, "static_masks", freeze_shallow_mapping(self.static_masks))


# ---------------------------------------------------------------------------
# Sequence representation, discrete decision, binding, and step features
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class DiscreteCandidate:
    """Pure standard-library host discrete sequence candidate (v=1).

    Deep-freezes all mappings on construction and strictly rejects any
    mismatched externally supplied ``seq_digest``.
    """

    var_seqs: Mapping[VarId, str]
    state_chain_seqs: Mapping[StateId, Mapping[ChainId, str]]
    ligand_digests: Mapping[StateId, Mapping[ChainId, str]]
    alphabet_digest: str
    seq_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not _is_strict_int(self.version) or self.version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported DiscreteCandidate version: {self.version!r}.")
        _require_non_empty_str("alphabet_digest", self.alphabet_digest)
        if not _is_plain_str(self.seq_digest):
            raise ValueError(f"DiscreteCandidate.seq_digest must be a string, got {type(self.seq_digest).__name__}.")
        if not isinstance(self.var_seqs, Mapping):
            raise ValueError("DiscreteCandidate.var_seqs must be a mapping.")
        frozen_var_dict: dict[str, str] = {}
        for k, v in self.var_seqs.items():
            if not _is_plain_str(k) or not _is_plain_str(v):
                raise ValueError("DiscreteCandidate.var_seqs must map string keys to string values.")
            frozen_var_dict[k] = v
        if not isinstance(self.state_chain_seqs, Mapping):
            raise ValueError("DiscreteCandidate.state_chain_seqs must be a mapping.")
        frozen_state_dict: dict[str, Mapping[str, str]] = {}
        for s, chains in self.state_chain_seqs.items():
            if not _is_plain_str(s) or not isinstance(chains, Mapping):
                raise ValueError("DiscreteCandidate.state_chain_seqs must map string state_id to chain string mapping.")
            inner_c: dict[str, str] = {}
            for c, seq in chains.items():
                if not _is_plain_str(c) or not _is_plain_str(seq):
                    raise ValueError("DiscreteCandidate.state_chain_seqs inner entries must map string keys to string values.")
                inner_c[c] = seq
            frozen_state_dict[s] = MappingProxyType(inner_c)
        if not isinstance(self.ligand_digests, Mapping):
            raise ValueError("DiscreteCandidate.ligand_digests must be a mapping.")
        frozen_lig_dict: dict[str, Mapping[str, str]] = {}
        for s, digs in self.ligand_digests.items():
            if not _is_plain_str(s) or not isinstance(digs, Mapping):
                raise ValueError("DiscreteCandidate.ligand_digests must map string state_id to chain string mapping.")
            inner_d: dict[str, str] = {}
            for c, dig in digs.items():
                if not _is_plain_str(c) or not _is_plain_str(dig):
                    raise ValueError("DiscreteCandidate.ligand_digests inner entries must map string keys to string values.")
                inner_d[c] = dig
            frozen_lig_dict[s] = MappingProxyType(inner_d)
        object.__setattr__(self, "var_seqs", MappingProxyType(frozen_var_dict))
        object.__setattr__(self, "state_chain_seqs", MappingProxyType(frozen_state_dict))
        object.__setattr__(self, "ligand_digests", MappingProxyType(frozen_lig_dict))
        _verify_or_set_digest(self, "seq_digest", self.compute_digest())

    def compute_digest(self) -> str:
        return sha256_canonical_json({
            "version": self.version,
            "alphabet_digest": self.alphabet_digest,
            "var_seqs": self.var_seqs,
            "state_chain_seqs": self.state_chain_seqs,
            "ligand_digests": self.ligand_digests,
        })

    def verify_digest(self) -> str:
        if not _is_strict_int(self.version) or self.version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported DiscreteCandidate version: {self.version!r}.")
        _require_non_empty_str("alphabet_digest", self.alphabet_digest)
        if not _is_nonempty_plain_str(self.seq_digest):
            raise ValueError("DiscreteCandidate.seq_digest must be a non-empty string.")
        if not isinstance(self.var_seqs, Mapping) or any(
            not _is_plain_str(k) or not _is_plain_str(v) for k, v in self.var_seqs.items()
        ):
            raise ValueError("DiscreteCandidate.var_seqs has invalid key/value types.")
        for name, nested in (("state_chain_seqs", self.state_chain_seqs), ("ligand_digests", self.ligand_digests)):
            if not isinstance(nested, Mapping):
                raise ValueError(f"DiscreteCandidate.{name} must be a mapping.")
            for s, inner in nested.items():
                if not _is_plain_str(s) or not isinstance(inner, Mapping) or any(
                    not _is_plain_str(c) or not _is_plain_str(val) for c, val in inner.items()
                ):
                    raise ValueError(f"DiscreteCandidate.{name} has invalid nested mapping types.")
        expected = self.compute_digest()
        if self.seq_digest != expected:
            raise ValueError(
                f"DiscreteCandidate.seq_digest mismatch: got {self.seq_digest!r}, expected {expected!r}."
            )
        return expected


@dataclasses.dataclass(frozen=True, kw_only=True)
class HardDecision:
    """Unique discrete projection ``H_k`` computed once at step ``k``.

    Deep-freezes ``var_hard_aa_ids`` and verifies both ``discrete_candidate``
    and ``decision_digest`` on construction.
    """

    step_index: int
    var_hard_aa_ids: Mapping[VarId, tuple[int, ...]]
    discrete_candidate: DiscreteCandidate
    projection_mode: DiscreteProjectionMode
    schedule_digest: str
    rng_key_digest: str
    decision_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not _is_strict_int(self.version) or self.version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported HardDecision version: {self.version!r}.")
        if not _is_strict_int(self.step_index) or self.step_index < 0:
            raise ValueError(f"step_index must be a non-negative integer, got {self.step_index!r}.")
        if not isinstance(self.var_hard_aa_ids, Mapping):
            raise ValueError("HardDecision.var_hard_aa_ids must be a mapping.")
        frozen_map: dict[str, tuple[int, ...]] = {}
        for k, v in self.var_hard_aa_ids.items():
            if not _is_nonempty_plain_str(k):
                raise ValueError(f"HardDecision.var_hard_aa_ids keys must be non-empty strings, got {k!r}.")
            frozen_map[k] = _validate_hard_aa_ids_sequence(v, var_id=k, allow_array_like=True)
        if not isinstance(self.discrete_candidate, DiscreteCandidate):
            raise ValueError("HardDecision.discrete_candidate must be a DiscreteCandidate.")
        if not _is_plain_str(self.projection_mode) or self.projection_mode not in ("logits_argmax", "probs_argmax"):
            raise ValueError(f"Unsupported HardDecision.projection_mode: {self.projection_mode!r}.")
        _require_non_empty_str("schedule_digest", self.schedule_digest)
        _require_non_empty_str("rng_key_digest", self.rng_key_digest)
        if not _is_plain_str(self.decision_digest):
            raise ValueError(f"HardDecision.decision_digest must be a string, got {type(self.decision_digest).__name__}.")
        object.__setattr__(self, "var_hard_aa_ids", MappingProxyType(frozen_map))
        self.discrete_candidate.verify_digest()
        _verify_or_set_digest(self, "decision_digest", self.compute_digest())

    def compute_digest(self) -> str:
        return sha256_canonical_json({
            "version": self.version,
            "step_index": self.step_index,
            "var_hard_aa_ids": {
                k: list(self.var_hard_aa_ids[k]) for k in sorted(self.var_hard_aa_ids)
            },
            "seq_digest": self.discrete_candidate.verify_digest(),
            "projection_mode": self.projection_mode,
            "schedule_digest": self.schedule_digest,
            "rng_key_digest": self.rng_key_digest,
        })

    def verify_digest(self) -> str:
        if not _is_strict_int(self.version) or self.version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported HardDecision version: {self.version!r}.")
        if not _is_strict_int(self.step_index) or self.step_index < 0:
            raise ValueError(f"step_index must be a non-negative integer, got {self.step_index!r}.")
        if not isinstance(self.var_hard_aa_ids, Mapping):
            raise ValueError("HardDecision.var_hard_aa_ids must be a mapping.")
        for k, v in self.var_hard_aa_ids.items():
            if not _is_nonempty_plain_str(k):
                raise ValueError(f"HardDecision.var_hard_aa_ids keys must be non-empty strings, got {k!r}.")
            _validate_hard_aa_ids_sequence(v, var_id=k, allow_array_like=False)
        if not isinstance(self.discrete_candidate, DiscreteCandidate):
            raise ValueError("HardDecision.discrete_candidate must be a DiscreteCandidate.")
        if not _is_plain_str(self.projection_mode) or self.projection_mode not in ("logits_argmax", "probs_argmax"):
            raise ValueError(f"Unsupported HardDecision.projection_mode: {self.projection_mode!r}.")
        _require_non_empty_str("schedule_digest", self.schedule_digest)
        _require_non_empty_str("rng_key_digest", self.rng_key_digest)
        if not _is_nonempty_plain_str(self.decision_digest):
            raise ValueError("HardDecision.decision_digest must be a non-empty string.")
        expected = self.compute_digest()
        if self.decision_digest != expected:
            raise ValueError(
                f"HardDecision.decision_digest mismatch: got {self.decision_digest!r}, expected {expected!r}."
            )
        return expected


@dataclasses.dataclass(frozen=True, kw_only=True)
class SeqRepresentationParams:
    """Parameters for projecting variables and building sequence channels."""

    mode: SeqRepMode = "soft"
    alpha: float = 2.0
    temperature: float = 1.0
    soft_weight: float = 1.0
    hard_weight: float = 0.0
    bias_placement: BiasPlacement = "pre_temp"
    discrete_projection_mode: DiscreteProjectionMode = "logits_argmax"
    ste_backend: SteBackend = "softmax"
    logits_mask_zero: bool = True
    token_seq_source: SeqChannelSource = "pseudo"
    msa_query_source: SeqChannelSource = "pseudo"
    profile_source: SeqChannelSource = "pseudo"
    msa_query_grad: bool = True
    profile_grad: bool = True
    aa_bias: FloatArray | Mapping[VarId, FloatArray] | None = None
    allowed_aa_mask: Mapping[VarId, BoolArray] | None = None

    def __post_init__(self) -> None:
        _require_finite_positive("alpha", self.alpha)
        _require_finite_positive("temperature", self.temperature)
        _require_unit_interval("soft_weight", self.soft_weight)
        _require_unit_interval("hard_weight", self.hard_weight)
        if self.mode == "logits" and (self.hard_weight != 0.0 or self.soft_weight >= 1.0):
            raise ValueError(
                f"mode='logits' requires hard_weight==0 and soft_weight<1, "
                f"got soft_weight={self.soft_weight}, hard_weight={self.hard_weight}."
            )
        if self.mode == "soft" and (self.hard_weight != 0.0 or self.soft_weight != 1.0):
            raise ValueError(
                f"mode='soft' requires soft_weight==1 and hard_weight==0, "
                f"got soft_weight={self.soft_weight}, hard_weight={self.hard_weight}."
            )
        if self.mode == "hard" and self.hard_weight <= 0.0:
            raise ValueError(f"mode='hard' requires hard_weight>0, got {self.hard_weight}.")
        if isinstance(self.aa_bias, Mapping):
            object.__setattr__(self, "aa_bias", freeze_shallow_mapping(self.aa_bias))
        if self.allowed_aa_mask is not None:
            object.__setattr__(self, "allowed_aa_mask", freeze_shallow_mapping(self.allowed_aa_mask))

    @classmethod
    def pure_hard_eval(
        cls,
        *,
        discrete_projection_mode: DiscreteProjectionMode = "logits_argmax",
        bias_placement: BiasPlacement = "pre_temp",
        alpha: float = 1.0,
        temperature: float = 1.0,
        aa_bias: FloatArray | Mapping[VarId, FloatArray] | None = None,
        allowed_aa_mask: Mapping[VarId, BoolArray] | None = None,
    ) -> SeqRepresentationParams:
        """Canonical pure-hard EvalProtocol parameters.

        Forces token, MSA query, and MSA profile channels to depend strictly on
        the discrete hard candidate (``hard_stop``) with ``ste_backend='none'``.
        """
        return cls(
            mode="hard",
            alpha=alpha,
            temperature=temperature,
            soft_weight=1.0,
            hard_weight=1.0,
            bias_placement=bias_placement,
            discrete_projection_mode=discrete_projection_mode,
            ste_backend="none",
            logits_mask_zero=True,
            token_seq_source="hard_stop",
            msa_query_source="hard_stop",
            profile_source="hard_stop",
            msa_query_grad=False,
            profile_grad=False,
            aa_bias=aa_bias,
            allowed_aa_mask=allowed_aa_mask,
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class SeqRepresentation:
    """In-trace sequence representation over global design variables (v=1).

    Retains temperature-scaled ``probs`` (soft) and unscaled ``pssm``
    alongside ``continuous_seq`` (pseudo) and per-channel
    injected tensors. All 20-AA axes are in ``DesignSpace.aa_alphabet`` order.
    """

    mode: SeqRepMode
    continuous_seq: Mapping[VarId, FloatArray]   # pseudo: (L_v, 20) param_dtype
    probs: Mapping[VarId, FloatArray]            # temp-scaled soft: (L_v, 20)
    pssm: Mapping[VarId, FloatArray]             # unscaled softmax(alpha*X+b): (L_v, 20)
    hard_one_hot: Mapping[VarId, FloatArray]     # exact one-hot (or custom_jvp STE)
    hard_aa_ids: Mapping[VarId, IntArray]        # int32[(L_v,)] from unique H_k
    token_seq: Mapping[VarId, FloatArray]        # selected channel tensor for token aatype
    msa_query_seq: Mapping[VarId, FloatArray]    # selected channel tensor for MSA query cells
    profile_seq: Mapping[VarId, FloatArray]      # selected channel tensor for MSA profile
    diff_declaration: DiffDeclaration
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateSeqBinding:
    """Full protein residue-axis ``R_s`` sequence binding for one state (v=1).

    All 20-AA axes remain in ``DesignSpace.aa_alphabet`` order; permutation to
    AF3 canonical 20-AA order happens once in ``FeatureStrategy.assemble_step_features``.
    """

    state_id: StateId
    continuous_seq: FloatArray      # Float[(R_s, 20)]
    probs: FloatArray               # Float[(R_s, 20)]
    pssm: FloatArray                # Float[(R_s, 20)]
    token_seq: FloatArray           # Float[(R_s, 20)]
    msa_query_seq: FloatArray       # Float[(R_s, 20)]
    profile_seq: FloatArray         # Float[(R_s, 20)]
    hard_aa_ids: IntArray           # Int[(R_s,)]
    diff_declaration: DiffDeclaration
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateStepFeatures:
    """In-trace AF3 Trunk+Distogram input tensors assembled for one state (v=1).

    Passed alongside ``StepAtomMap`` and ``ModelIdentityFeatures`` into
    ``AF3Adapter.forward``. Use ``core.pytree.pack_step_features`` when crossing
    JAX ``jit``/``vjp`` boundaries so dynamic digests never enter compile keys.
    """

    state_id: StateId
    # Token-level features (padded to token_bucket, AF3 canonical 31-channel order)
    aatype_feat: FloatArray          # Float[(token_bucket, 31)]
    residue_index: IntArray          # Int[(token_bucket,)]
    token_index: IntArray            # Int[(token_bucket,)]
    token_mask: BoolArray            # Bool[(token_bucket,)]
    editable_token_mask: BoolArray   # Bool[(token_bucket,)]
    num_tokens: int                  # logical unpadded T_s
    token_bucket: int
    # MSA features (padded to msa_bucket x token_bucket)
    msa_static_rows: IntArray        # Int[(msa_bucket, token_bucket)]
    msa_mask: BoolArray              # Bool[(msa_bucket, token_bucket)]
    deletion_matrix: IntArray        # Int[(msa_bucket, token_bucket)]
    is_query_cell: BoolArray         # Bool[(msa_bucket, token_bucket)]
    msa_query_seq_32: FloatArray     # Float[(token_bucket, 32)]
    profile: FloatArray              # Float[(token_bucket, 31)]
    deletion_mean: FloatArray        # Float[(token_bucket,)]
    num_alignments: IntArray         # Int[()]
    # Static templates & bonds
    templates: AF3TemplateArrays
    bonds: AF3BondArrays
    # Provenance & semantics (host-only metadata; never in JIT compile keys)
    topology_digest: str
    atom_map_digest: str
    identity_digest: str
    atomic_feature_mode: AtomicFeatureMode
    seq_rep_mode: SeqRepMode
    msa_query_grad: bool = True
    profile_grad: bool = True
    msa_sampling: MsaSamplingMode = "af3"
    msa_selection_digest: str | None = None
    diff_declaration: DiffDeclaration = dataclasses.field(
        default_factory=lambda: DiffDeclaration(diff_kind="analytic")
    )
    version: int = SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Distogram, Forward, Loss, Backward, Schedule, Optimizer, Eval, Timeline
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class DistogramOutput:
    """Logical-slice AF3 Distogram head output (v=1)."""

    logits: FloatArray               # Float[(T_s, T_s, 64)] output_dtype
    probs: FloatArray                # Float[(T_s, T_s, 64)] output_dtype
    bin_edges: FloatArray            # Float[(63,)] output_dtype
    contact_probs: FloatArray        # Float[(T_s, T_s)] output_dtype
    pair_valid_mask: BoolArray       # Bool[(T_s, T_s)]
    topology_digest: str
    atom_map_digest: str
    identity_digest: str
    bin_endpoint_convention: str = DISTOGRAM_BIN_ENDPOINT_CONVENTION
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateForwardOutput:
    """Single-state AF3 Trunk + Distogram output (ZERO Diffusion, v=1).

    In Two-Pass VJP, ``core.pytree.pack_forward_output`` extracts ALL
    differentiable leaves (``distogram.{logits,probs,contact_probs}`` plus any
    differentiable tensors inside ``aux_outputs``) so Loss cotangents are never
    dropped.
    """

    state_id: StateId
    distogram: DistogramOutput
    aux_outputs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    recycle_count: int = 0
    recycle_grad_mode: RecycleGradMode = "full"
    model_digest: str = ""
    weights_digest: str = ""
    topology_digest: str = ""
    atom_map_digest: str = ""
    identity_digest: str = ""
    precision_policy_digest: str = ""
    finite_ok: BoolArray | bool = True
    diff_declaration: DiffDeclaration = dataclasses.field(
        default_factory=lambda: DiffDeclaration(diff_kind="analytic")
    )
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateLossView:
    """Read-only inputs to a loss function for a single model state."""

    state_id: StateId
    forward_out: StateForwardOutput
    distogram: DistogramOutput
    topology_map: StateTopologyMap
    atom_map: StepAtomMap
    identity_features: ModelIdentityFeatures
    masks: StateMasks
    seq_binding: StateSeqBinding
    static_context: StateStaticInput
    reference_structures: Mapping[str, ReferenceStructure]


@dataclasses.dataclass(frozen=True, kw_only=True)
class LossMetadata:
    """Mandatory extension identity & comparability metadata for every Loss."""

    loss_id: str
    loss_version: str
    params: Mapping[str, Any]
    term_descriptions: Mapping[str, str]
    direction: EvalDirection
    comparability_scope: str
    diff_declaration: DiffDeclaration = dataclasses.field(
        default_factory=lambda: DiffDeclaration(diff_kind="analytic")
    )

    def __post_init__(self) -> None:
        _require_non_empty_str("loss_id", self.loss_id)
        _require_non_empty_str("loss_version", self.loss_version)
        _require_non_empty_str("comparability_scope", self.comparability_scope)
        if self.direction not in ("minimize", "maximize"):
            raise ValueError("LossMetadata.direction must be 'minimize' or 'maximize'.")
        if not isinstance(self.diff_declaration, DiffDeclaration):
            raise TypeError(
                f"LossMetadata.diff_declaration must be DiffDeclaration, got {type(self.diff_declaration).__name__}."
            )
        plain_params = validate_canonical_json_mapping(self.params, field="params")
        object.__setattr__(self, "params", freeze_json_value(plain_params))
        object.__setattr__(
            self,
            "term_descriptions",
            _validate_and_freeze_term_descriptions(self.term_descriptions),
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class LossInput:
    """Input bundle to ``Loss.compute`` (supports multistate & direct dependencies)."""

    states: Mapping[StateId, StateLossView]
    design_vars: DesignVars | None
    seq_rep: SeqRepresentation | None
    sched_params: Mapping[str, Any]
    loss_cfg: Mapping[str, Any]


@dataclasses.dataclass(frozen=True, kw_only=True)
class LossOutput:
    """Scalar differentiable objective and per-term breakdown."""

    total_loss: FloatArray           # Float[()] loss_dtype
    terms: Mapping[str, FloatArray]  # each Float[()]
    metadata: LossMetadata
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class GradRecord:
    """Gradient diagnostics and conservatively aggregated backward semantics (v=1)."""

    diff_status: DiffKind
    surrogate_sources: tuple[str, ...] = ()
    detached_branches: tuple[str, ...] = ()
    finite_ok: bool = True
    vjp_mode: MultistateVjpMode = "joint"
    grad_norms: Mapping[VarId, float] = dataclasses.field(default_factory=dict)
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class ScheduleState:
    """Schedule state defined on closed interval ``[0, total_steps]``."""

    step_index: int
    total_steps: int
    is_terminal: bool
    phase_id: str
    rep_params: SeqRepresentationParams
    atomic_feature_mode: AtomicFeatureMode
    recycle_count: int
    recycle_grad_mode: RecycleGradMode = "full"
    loss_params: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    opt_params: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    internal_state: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    schedule_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.total_steps < 0:
            raise ValueError(f"total_steps must be >= 0, got {self.total_steps}.")
        if not (0 <= self.step_index <= self.total_steps):
            raise ValueError(
                f"step_index={self.step_index} outside closed interval [0, {self.total_steps}]."
            )
        if self.is_terminal != (self.step_index == self.total_steps):
            raise ValueError(
                f"is_terminal={self.is_terminal} inconsistent with step_index={self.step_index}, "
                f"total_steps={self.total_steps}."
            )
        if self.recycle_count < 0:
            raise ValueError(f"recycle_count must be >= 0, got {self.recycle_count}.")
        _require_non_empty_str("phase_id", self.phase_id)


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepObs:
    """Optional read-only scalar observation passed into ``Optimizer.step`` / adaptive schedule."""

    step_index: int
    total_loss: float
    terms: Mapping[str, float]


@dataclasses.dataclass(frozen=True, kw_only=True)
class OptimizerMetadata:
    """Mandatory extension identity & state compatibility metadata for every Optimizer."""

    optimizer_id: str
    optimizer_version: str
    state_version: int
    params: Mapping[str, Any]
    restore_compatibility: str

    def __post_init__(self) -> None:
        _require_non_empty_str("optimizer_id", self.optimizer_id)
        _require_non_empty_str("optimizer_version", self.optimizer_version)
        if isinstance(self.state_version, bool) or not isinstance(self.state_version, int) or self.state_version < 1:
            raise ValueError("OptimizerMetadata.state_version must be a non-bool int >= 1.")
        _require_non_empty_str("restore_compatibility", self.restore_compatibility)
        plain_params = validate_canonical_json_mapping(self.params, field="params")
        object.__setattr__(self, "params", freeze_json_value(plain_params))


@dataclasses.dataclass(frozen=True, kw_only=True)
class OptimizerState:
    """Opaque optimizer state owned exclusively by the active Optimizer (v=1)."""

    optimizer_id: str
    optimizer_version: str
    state_version: int
    step: int
    payload: PyTree


@dataclasses.dataclass(frozen=True, kw_only=True)
class EvalProtocol:
    """Frozen pure-hard evaluation protocol shared by ``score``, ``run``, and ``resume`` (v=1).

    Deep-freezes ``loss_params``, verifies ``precision_policy`` and
    ``eval_protocol_digest`` on construction, and unconditionally
    enforces pure-hard three-channel evaluation via ``pure_hard_rep_params()``.
    """

    atomic_feature_mode: AtomicFeatureMode
    recycle_count: int
    eval_rng_policy: EvalRngPolicy
    eval_direction: EvalDirection
    precision_policy: PrecisionPolicy
    loss_id: str
    loss_version: str
    loss_params: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    comparability_scope: str = "default"
    eval_protocol_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported EvalProtocol version: {self.version!r}.")
        if isinstance(self.recycle_count, bool) or not isinstance(self.recycle_count, int) or self.recycle_count < 0:
            raise ValueError(f"recycle_count must be a non-bool int >= 0, got {self.recycle_count!r}.")
        _require_non_empty_str("loss_id", self.loss_id)
        _require_non_empty_str("loss_version", self.loss_version)
        _require_non_empty_str("comparability_scope", self.comparability_scope)
        self.precision_policy.verify_digest()
        plain_loss_params = validate_canonical_json_mapping(self.loss_params, field="loss_params")
        object.__setattr__(self, "loss_params", freeze_json_value(plain_loss_params))
        _verify_or_set_digest(self, "eval_protocol_digest", self.compute_digest())

    def compute_digest(self) -> str:
        return sha256_canonical_json({
            "version": self.version,
            "atomic_feature_mode": self.atomic_feature_mode,
            "recycle_count": self.recycle_count,
            "eval_rng_policy": self.eval_rng_policy,
            "eval_direction": self.eval_direction,
            "precision_policy_digest": self.precision_policy.verify_digest(),
            "loss_id": self.loss_id,
            "loss_version": self.loss_version,
            "loss_params": self.loss_params,
            "comparability_scope": self.comparability_scope,
            "hard_eval_channels": "all_hard_stop",
        })

    def verify_digest(self) -> str:
        expected = self.compute_digest()
        if self.eval_protocol_digest != expected:
            raise ValueError(
                f"EvalProtocol.eval_protocol_digest mismatch: "
                f"got {self.eval_protocol_digest!r}, expected {expected!r}."
            )
        return expected

    def pure_hard_rep_params(self) -> SeqRepresentationParams:
        """Return pure-hard representation params enforcing discrete token/query/profile."""
        return SeqRepresentationParams.pure_hard_eval()


@dataclasses.dataclass(frozen=True, kw_only=True)
class CandidateEval:
    """Atomic binding of a committed discrete candidate and its pure-hard evaluation."""

    commit_seq: int
    source_step: int
    candidate: DiscreteCandidate
    eval_score: float
    eval_terms: Mapping[str, float]
    eval_direction: EvalDirection
    eval_protocol_digest: str
    topology_digests: Mapping[StateId, str]
    atom_map_digests: Mapping[StateId, str]
    identity_digests: Mapping[StateId, str]
    distogram_refs: Mapping[StateId, Any] = dataclasses.field(default_factory=dict)
    cache_hit: bool = False
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.candidate.verify_digest()
        object.__setattr__(
            self,
            "eval_terms",
            MappingProxyType({str(k): float(v) for k, v in self.eval_terms.items()}),
        )
        object.__setattr__(
            self,
            "topology_digests",
            MappingProxyType({str(k): str(v) for k, v in self.topology_digests.items()}),
        )
        object.__setattr__(
            self,
            "atom_map_digests",
            MappingProxyType({str(k): str(v) for k, v in self.atom_map_digests.items()}),
        )
        object.__setattr__(
            self,
            "identity_digests",
            MappingProxyType({str(k): str(v) for k, v in self.identity_digests.items()}),
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class LoopState:
    """Exact logical state point ``k`` tuple ``(V_k, O_k, S_k, K_k, H_k)``."""

    step_index: int
    commit_seq: int
    design_vars: DesignVars
    optimizer_state: OptimizerState
    schedule_state: ScheduleState
    rng_state: Mapping[str, Any]
    hard_decision: HardDecision
    best_eval: CandidateEval | None = None
    final_eval: CandidateEval | None = None
    schedule_spec_digest: str = ""
    problem_digest: str = ""
    msa_sampling: MsaSamplingMode | None = None
    adapter_identity_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.schedule_spec_digest, str):
            raise ValueError(
                "LoopState.schedule_spec_digest must be a str, "
                f"got {type(self.schedule_spec_digest).__name__}."
            )
        if not isinstance(self.problem_digest, str):
            raise ValueError(
                "LoopState.problem_digest must be a str, "
                f"got {type(self.problem_digest).__name__}."
            )
        if self.msa_sampling is not None and (
            not isinstance(self.msa_sampling, str)
            or self.msa_sampling not in VALID_MSA_SAMPLING_MODES
        ):
            raise ValueError(
                f"LoopState.msa_sampling must be one of {sorted(VALID_MSA_SAMPLING_MODES)} or None, "
                f"got {self.msa_sampling!r}."
            )
        if not isinstance(self.adapter_identity_digest, str):
            raise ValueError(
                "LoopState.adapter_identity_digest must be a str, "
                f"got {type(self.adapter_identity_digest).__name__}."
            )


# ---------------------------------------------------------------------------
# Public API, runtime and storage records
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class Request:
    """Public operation request record."""

    operation: str
    version: int = SCHEMA_VERSION
    inputs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    config: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    overrides: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedConfig:
    """Immutable resolved configuration record with per-field provenance."""

    raw: Mapping[str, Any]
    effective: Mapping[str, Any]
    sources: Mapping[str, str]
    precision_policy: PrecisionPolicy
    config_digest: str
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class Receipt:
    """Immutable public operation receipt."""

    version: int
    operation: str
    request_id: str
    run_id: str | None
    request_status: RequestStatus
    run_status: RunStatus | None
    payload: Mapping[str, Any] | None
    error: Diagnostic | None

    def __post_init__(self) -> None:
        if (self.payload is None) == (self.error is None):
            raise ValueError("Receipt payload and error are strictly mutually exclusive.")
        if self.payload is not None:
            if not isinstance(self.payload, Mapping):
                raise TypeError(
                    f"Receipt.payload must be a Mapping or None, got {type(self.payload).__name__}."
                )
            object.__setattr__(self, "payload", freeze_json_value(self.payload))


@dataclasses.dataclass(frozen=True, kw_only=True)
class Result:
    """Confirmed result role record for ``final`` or ``best``."""

    result_id: str
    role: Literal["final", "best"]
    commit_seq: int
    candidate_eval: CandidateEval
    comparability_scope: str
    available: bool
    valid_scope: str
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class Snapshot:
    """Confirmed restorable snapshot metadata."""

    run_id: str
    commit_seq: int
    step_index: int
    compatibility: Mapping[str, Any]
    integrity_digest: str
    state_ref: str
    eval_protocol_digest: str
    alphabet_digest: str
    precision_policy_digest: str
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunRecord:
    """Authoritative committed job manifest record."""

    run_id: str
    revision: int
    run_status: RunStatus
    config_digest: str
    input_digest: str
    provenance: Mapping[str, Any]
    parent_ref: Mapping[str, Any] | None = None
    events: tuple[Mapping[str, Any], ...] = ()
    artifacts: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    version: int = SCHEMA_VERSION


VALID_OPERATIONS: Final[tuple[str, ...]] = (
    "check",
    "score",
    "run",
    "status",
    "checkpoint",
    "resume",
    "stop",
    "export",
    "batch",
)
VALID_OPERATION_SET: Final[frozenset[str]] = frozenset(VALID_OPERATIONS)
TERMINAL_RUN_STATUSES: Final[frozenset[RunStatus]] = frozenset({
    RunStatus.COMPLETED,
    RunStatus.STOPPED,
    RunStatus.INTERRUPTED,
    RunStatus.FAILED,
})


@dataclasses.dataclass(frozen=True, kw_only=True)
class ParameterSpec:
    """Single authoritative declaration for a configurable field."""

    path: str
    type_name: str
    required: bool = False
    default: Any = None
    has_default: bool = True
    unit: str | None = None
    constraints: str = ""
    description: str = ""
    nullable: bool = False
    is_path: bool = False
    immutable_override: bool = False

    def __post_init__(self) -> None:
        _require_non_empty_str("path", self.path)
        _require_non_empty_str("type_name", self.type_name)
        plain_default = to_canonical_json_value(
            self.default,
            allow_enum=False,
            strict_keys=True,
        )
        object.__setattr__(self, "default", freeze_json_value(plain_default))


def _validate_extension_spec_str(spec: str) -> tuple[str, str]:
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError(
            f"ExtensionRef spec must be dotted.module:attribute, got {spec!r}."
        )
    parts = spec.split(":")
    if len(parts) != 2:
        raise ValueError(
            f"ExtensionRef spec must contain exactly one :, got {spec!r}."
        )
    mod_name, attr_name = parts
    if not mod_name or not attr_name:
        raise ValueError(
            f"ExtensionRef spec requires non-empty module and attribute, got {spec!r}."
        )
    if any(not seg.isidentifier() for seg in mod_name.split(".")):
        raise ValueError(
            f"ExtensionRef module path must be valid dotted Python identifiers, got {mod_name!r}."
        )
    if any(not seg.isidentifier() for seg in attr_name.split(".")):
        raise ValueError(
            f"ExtensionRef attribute path must be valid Python identifier(s), got {attr_name!r}."
        )
    return mod_name, attr_name


@dataclasses.dataclass(frozen=True)
class ExtensionRef:
    """Explicit local Python import reference (pkg.mod:callable_or_cls) for extensions."""

    spec: str

    def __post_init__(self) -> None:
        _validate_extension_spec_str(self.spec)

    @property
    def module_name(self) -> str:
        return self.spec.split(":", 1)[0]

    @property
    def attr_path(self) -> str:
        return self.spec.split(":", 1)[1]


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExtensionBindings:
    """Caller-supplied custom Loss / Optimizer implementations or explicit local refs."""

    opt_loss: LossProtocol | ExtensionRef | str | None = None
    eval_loss: LossProtocol | ExtensionRef | str | None = None
    optimizer: OptimizerProtocol | ExtensionRef | str | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExtensionIdentity:
    """Verified extension identity & cross-process locatability record."""

    role: Literal["opt_loss", "eval_loss", "optimizer"]
    extension_id: str
    extension_version: str
    params: Mapping[str, Any]
    cross_process_locatable: bool
    locator: str | None = None
    direction: EvalDirection | None = None
    comparability_scope: str | None = None
    term_descriptions: Mapping[str, str] | None = None
    state_version: int | None = None
    restore_compatibility: str | None = None
    identity_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported ExtensionIdentity version: {self.version!r}.")
        if self.role not in ("opt_loss", "eval_loss", "optimizer"):
            raise ValueError("ExtensionIdentity.role must be 'opt_loss', 'eval_loss', or 'optimizer'.")
        _require_non_empty_str("extension_id", self.extension_id)
        _require_non_empty_str("extension_version", self.extension_version)
        if not isinstance(self.cross_process_locatable, bool):
            raise ValueError("cross_process_locatable must be bool.")
        if self.cross_process_locatable:
            _require_non_empty_str("locator", self.locator)
            loc_mod = str(self.locator).split(":", 1)[0]
            if loc_mod == "__main__" or loc_mod.startswith("__main__."):
                raise ValueError("cross_process_locatable=True cannot reference '__main__'.")
        else:
            if self.locator is not None:
                raise ValueError("cross_process_locatable=False requires locator=None.")
        if self.direction is not None and self.direction not in ("minimize", "maximize"):
            raise ValueError("ExtensionIdentity.direction must be 'minimize', 'maximize', or None.")
        if self.comparability_scope is not None:
            _require_non_empty_str("comparability_scope", self.comparability_scope)
        if self.role == "optimizer":
            if isinstance(self.state_version, bool) or not isinstance(self.state_version, int) or self.state_version < 1:
                raise ValueError("ExtensionIdentity(role='optimizer') requires non-bool int state_version >= 1.")
            _require_non_empty_str("restore_compatibility", self.restore_compatibility)
        else:
            if self.state_version is not None and (
                isinstance(self.state_version, bool) or not isinstance(self.state_version, int) or self.state_version < 1
            ):
                raise ValueError("ExtensionIdentity.state_version must be a non-bool int >= 1 or None.")
            if self.restore_compatibility is not None:
                _require_non_empty_str("restore_compatibility", self.restore_compatibility)
        plain_params = validate_canonical_json_mapping(self.params, field="params")
        object.__setattr__(self, "params", freeze_json_value(plain_params))
        if self.term_descriptions is not None:
            object.__setattr__(
                self,
                "term_descriptions",
                _validate_and_freeze_term_descriptions(self.term_descriptions),
            )
        _verify_or_set_digest(self, "identity_digest", self.compute_digest())

    def to_mapping(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "role": self.role,
            "id": self.extension_id,
            "extension_version": self.extension_version,
            "params": _to_canonical_jsonable(self.params),
            "cross_process_locatable": self.cross_process_locatable,
            "locator": self.locator,
            "direction": self.direction,
            "comparability_scope": self.comparability_scope,
            "term_descriptions": (
                None if self.term_descriptions is None else dict(self.term_descriptions)
            ),
            "state_version": self.state_version,
            "restore_compatibility": self.restore_compatibility,
            "identity_digest": self.identity_digest,
        }

    def compute_digest(self) -> str:
        return sha256_canonical_json({
            "version": self.version,
            "role": self.role,
            "id": self.extension_id,
            "extension_version": self.extension_version,
            "params": self.params,
            "cross_process_locatable": self.cross_process_locatable,
            "locator": self.locator,
            "direction": self.direction,
            "comparability_scope": self.comparability_scope,
            "term_descriptions": (
                None if self.term_descriptions is None else dict(self.term_descriptions)
            ),
            "state_version": self.state_version,
            "restore_compatibility": self.restore_compatibility,
        })

    def verify_digest(self) -> str:
        expected = self.compute_digest()
        if self.identity_digest != expected:
            raise ValueError(
                f"ExtensionIdentity.identity_digest mismatch: got {self.identity_digest!r}, "
                f"expected {expected!r}."
            )
        return expected


@dataclasses.dataclass(frozen=True, kw_only=True)
class ControlRequestRecord:
    """Durable record of a checkpoint/stop control request on a job."""

    request_id: str
    kind: Literal["checkpoint", "stop"]
    status: RequestStatus
    created_at_utc: str
    updated_at_utc: str
    reason: str | None = None
    snapshot_id: str | None = None
    commit_seq: int | None = None
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported ControlRequestRecord version: {self.version!r}.")
        _require_non_empty_str("request_id", self.request_id)
        if self.kind not in ("checkpoint", "stop"):
            raise ValueError(f"Unsupported control request kind: {self.kind!r}.")
        if not isinstance(self.status, RequestStatus):
            raise ValueError(f"ControlRequestRecord.status must be RequestStatus, got {self.status!r}.")
        _require_non_empty_str("created_at_utc", self.created_at_utc)
        _require_non_empty_str("updated_at_utc", self.updated_at_utc)
        if self.commit_seq is not None and (
            isinstance(self.commit_seq, bool) or not isinstance(self.commit_seq, int) or self.commit_seq < 0
        ):
            raise ValueError("ControlRequestRecord.commit_seq must be a non-bool int >= 0 or None.")

    def to_mapping(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "request_id": self.request_id,
            "kind": self.kind,
            "status": self.status.value,
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
            "reason": self.reason,
            "snapshot_id": self.snapshot_id,
            "commit_seq": self.commit_seq,
        }


def diagnostic_to_dict(diagnostic: Diagnostic) -> dict[str, Any]:
    """Serialize a ``Diagnostic`` to canonical JSON-compatible dictionary."""
    return {
        "code": diagnostic.code.value,
        "exit_code": diagnostic.exit_code,
        "phase": diagnostic.phase,
        "field": diagnostic.field,
        "impact": diagnostic.impact,
        "message": diagnostic.message,
        "related_ids": {str(k): str(v) for k, v in sorted(diagnostic.related_ids.items())},
    }


def receipt_to_dict(receipt: Receipt) -> dict[str, Any]:
    """Serialize a ``Receipt`` to canonical JSON-compatible dictionary."""
    return {
        "version": receipt.version,
        "operation": receipt.operation,
        "request_id": receipt.request_id,
        "run_id": receipt.run_id,
        "request_status": receipt.request_status.value,
        "run_status": None if receipt.run_status is None else receipt.run_status.value,
        "payload": None if receipt.payload is None else _to_canonical_jsonable(receipt.payload),
        "error": None if receipt.error is None else diagnostic_to_dict(receipt.error),
    }


# ---------------------------------------------------------------------------
# Core Component Protocols
# ---------------------------------------------------------------------------

@runtime_checkable
class RepresentationProtocol(Protocol):
    """Maps DesignVars + ScheduleState + unique pre-trace H_k + rep_key to SeqRepresentation."""

    def project_hard(
        self,
        design_vars: DesignVars,
        design_space: DesignSpace,
        state_statics: Mapping[StateId, StateStaticInput],
        topology_maps: Mapping[StateId, StateTopologyMap],
        sched_state: ScheduleState,
        rep_key: Any,
        rng_key_digest: str,
    ) -> HardDecision: ...

    def apply(
        self,
        design_vars: DesignVars,
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        rep_key: Any | None = None,
    ) -> SeqRepresentation: ...


@runtime_checkable
class MultistateBinderProtocol(Protocol):
    """Binds global SeqRepresentation onto one state's protein residue axis."""

    def bind_state_seq(
        self,
        seq_rep: SeqRepresentation,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        masks_s: StateMasks,
    ) -> StateSeqBinding: ...


@runtime_checkable
class FeatureStrategyProtocol(Protocol):
    """Builds pre-trace StepAtomMap/ModelIdentityFeatures and in-trace StateStepFeatures."""

    def build_model_identity(
        self,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        hard_decision: HardDecision,
    ) -> ModelIdentityFeatures: ...

    def prepare_atom_map(
        self,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        hard_decision: HardDecision,
        mode: AtomicFeatureMode,
        cache: Any | None = None,
    ) -> StepAtomMap: ...

    def assemble_step_features(
        self,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        masks_s: StateMasks,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        binding_s: StateSeqBinding,
        aa_alphabet: tuple[str, ...],
        mode: AtomicFeatureMode,
        rep_params: SeqRepresentationParams,
    ) -> StateStepFeatures: ...


@runtime_checkable
class AF3AdapterProtocol(Protocol):
    """Locked AF3 b2f3d45 Trunk + Distogram forward adapter (zero Diffusion)."""

    def forward(
        self,
        feats_s: StateStepFeatures,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        recycles: int,
        rng_key: Any,
        *,
        recycle_grad_mode: RecycleGradMode = "full",
        return_aux_embeddings: bool = False,
    ) -> StateForwardOutput: ...


@runtime_checkable
class LossProtocol(Protocol):
    """User-replaceable Loss protocol."""

    @property
    def metadata(self) -> LossMetadata: ...

    def compute(self, loss_input: LossInput) -> LossOutput: ...


@runtime_checkable
class BackwardProtocol(Protocol):
    """Total VJP differentiation engine (Joint & Two-Pass Multistate)."""

    def value_and_grad(
        self,
        design_vars: DesignVars,
        *,
        prepared: PreparedProblem,
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        atom_maps: Mapping[StateId, StepAtomMap],
        identities: Mapping[StateId, ModelIdentityFeatures],
        model_keys: Mapping[StateId, Any],
        rep_key: Any | None = None,
        representation: RepresentationProtocol,
        binder: MultistateBinderProtocol,
        feature_strategy: FeatureStrategyProtocol,
        adapter: AF3AdapterProtocol,
        loss_fn: LossProtocol,
        vjp_mode: MultistateVjpMode = "auto",
        precision_policy: PrecisionPolicy | None = None,
        return_aux_embeddings: bool = False,
    ) -> tuple[LossOutput, DesignGrads, GradRecord, Mapping[StateId, StateForwardOutput]]: ...


@runtime_checkable
class ScheduleProtocol(Protocol):
    """Closed-interval ``[0, total_steps]`` schedule protocol."""

    @property
    def total_steps(self) -> int: ...

    def initial_state(self) -> ScheduleState: ...

    def advance(self, prev_state: ScheduleState, obs: StepObs | None = None) -> ScheduleState: ...


@runtime_checkable
class OptimizerProtocol(Protocol):
    """User-replaceable Optimizer protocol with JAX-free host serialization."""

    @property
    def metadata(self) -> OptimizerMetadata: ...

    def init(
        self,
        design_vars: DesignVars,
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState: ...

    def step(
        self,
        design_vars: DesignVars,
        grads: DesignGrads,
        state: OptimizerState,
        sched_opt_params: Mapping[str, Any],
        rng_key: Any,
        obs: StepObs | None = None,
    ) -> tuple[DesignVars, OptimizerState, Mapping[str, Any]]: ...

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]: ...

    def deserialize_state(
        self,
        host_payload: Mapping[str, Any],
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState: ...


@runtime_checkable
class LoopHooksProtocol(Protocol):
    """Lifecycle hooks shared between in-memory and persistent runs."""

    def on_commit(
        self,
        loop_state: LoopState,
        candidate_eval: CandidateEval,
        opt_loss: float | None = None,
        opt_terms: Mapping[str, float] | None = None,
        grad_record: GradRecord | None = None,
    ) -> None: ...

    def poll_control(self, loop_state: LoopState) -> Literal["continue", "checkpoint", "stop"]: ...


# ---------------------------------------------------------------------------
# Result validation, comparison, resume and evaluation cache
# (Single pure-stdlib source of truth shared by results.py and core/engine.py
#  while preserving the unidirectional DAG.)
# ---------------------------------------------------------------------------


def _require_finite_result_float(name: str, value: Any, *, phase: str = "results") -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.EXECUTION,
                phase=phase,
                field=name,
                impact="Non-finite numeric value cannot be cached, recorded, or ranked.",
                message=f"{name} must be a finite real number, got {value!r}.",
            )
        )
    return float(value)


def _require_non_negative_int(name: str, value: Any, *, phase: str = "results") -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field=name,
                impact="Sequence or step index must be a non-negative integer.",
                message=f"{name} must be an int >= 0, got {value!r}.",
            )
        )
    return value


def _freeze_cache_ref_value(value: Any) -> Any:
    """Freeze mutable stdlib containers (Mapping/list/set/bytearray/tuple) only.

    Opaque objects (e.g. DistogramOutput) are returned unchanged and are NOT
    copied or inspected for internal mutable arrays; callers must supply
    immutable/read-only opaque references.
    """
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_cache_ref_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_cache_ref_value(v) for v in value)
    if isinstance(value, set):
        return frozenset(_freeze_cache_ref_value(v) for v in value)
    if isinstance(value, bytearray):
        return bytes(value)
    if type(value) is tuple:
        return tuple(_freeze_cache_ref_value(v) for v in value)
    return value


def _candidate_state_ids(candidate: DiscreteCandidate, *, phase: str = "results") -> set[str]:
    state_ids = set(candidate.state_chain_seqs.keys()) | set(candidate.ligand_digests.keys())
    if not state_ids:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="candidate.state_chain_seqs",
                impact="DiscreteCandidate must define at least one state.",
                message="DiscreteCandidate has empty state_chain_seqs and ligand_digests.",
            )
        )
    return state_ids


def _validate_and_freeze_state_digests(
    *,
    topology_digests: Mapping[StateId, str],
    atom_map_digests: Mapping[StateId, str],
    identity_digests: Mapping[StateId, str],
    distogram_refs: Mapping[StateId, Any],
    expected_state_ids: Collection[StateId] | None = None,
    phase: str = "results",
    record_label: str = "CandidateEval",
) -> tuple[
    Mapping[StateId, str],
    Mapping[StateId, str],
    Mapping[StateId, str],
    Mapping[StateId, Any],
]:
    frozen_maps: dict[str, Mapping[StateId, str]] = {}
    key_sets: dict[str, set[str]] = {}
    for map_name, mapping in (
        ("topology_digests", topology_digests),
        ("atom_map_digests", atom_map_digests),
        ("identity_digests", identity_digests),
    ):
        if not isinstance(mapping, Mapping):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field=map_name,
                    impact=f"{record_label} state digest field must be a mapping.",
                    message=f"{map_name} must be a Mapping[StateId, str], got {type(mapping).__name__}.",
                )
            )
        copied: dict[StateId, str] = {}
        for sid, dig in mapping.items():
            if not isinstance(sid, str) or not sid:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase=phase,
                        field=map_name,
                        impact="State digest keys must be non-empty state IDs.",
                        message=f"{map_name} contains invalid state_id key {sid!r}.",
                    )
                )
            if not isinstance(dig, str) or not dig:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase=phase,
                        field=f"{map_name}.{sid}",
                        impact=f"Missing provenance digest on {record_label}.",
                        message=f"{map_name}[{sid!r}] must be a non-empty string.",
                    )
                )
            copied[sid] = dig
        frozen_maps[map_name] = MappingProxyType(copied)
        key_sets[map_name] = set(copied.keys())

    topo_keys = key_sets["topology_digests"]
    atom_keys = key_sets["atom_map_digests"]
    ident_keys = key_sets["identity_digests"]
    if not topo_keys or topo_keys != atom_keys or topo_keys != ident_keys:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="state_digests",
                impact=f"{record_label} must bind non-empty matching topology, atom-map, and identity digests per state.",
                message=(
                    f"State digest key mismatch on {record_label}: "
                    f"topology={sorted(topo_keys)}, atom_map={sorted(atom_keys)}, "
                    f"identity={sorted(ident_keys)}."
                ),
            )
        )

    if expected_state_ids is not None:
        expected_set = set(expected_state_ids)
        if not expected_set or any(not isinstance(s, str) or not s for s in expected_set):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field="expected_state_ids",
                    impact="expected_state_ids must be a non-empty collection of state IDs.",
                    message=f"Invalid expected_state_ids: {expected_state_ids!r}.",
                )
            )
        if topo_keys != expected_set:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="state_digests",
                    impact=f"{record_label} state digest set disagrees with expected problem states.",
                    message=(
                        f"State digest set mismatch on {record_label}: "
                        f"got {sorted(topo_keys)}, expected {sorted(expected_set)}."
                    ),
                )
            )

    if not isinstance(distogram_refs, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="distogram_refs",
                impact=f"{record_label}.distogram_refs must be a mapping.",
                message=f"distogram_refs must be a Mapping, got {type(distogram_refs).__name__}.",
            )
        )
    frozen_drefs: dict[StateId, Any] = {}
    for sid, ref in distogram_refs.items():
        if not isinstance(sid, str) or sid not in topo_keys:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field="distogram_refs",
                    impact="distogram_refs contains unknown state ID not present in state digests.",
                    message=(
                        f"distogram_refs key {sid!r} is not in state digest keys {sorted(topo_keys)}."
                    ),
                )
            )
        frozen_drefs[sid] = _freeze_cache_ref_value(ref)

    return (
        frozen_maps["topology_digests"],
        frozen_maps["atom_map_digests"],
        frozen_maps["identity_digests"],
        MappingProxyType(frozen_drefs),
    )


def verify_candidate_integrity(candidate: DiscreteCandidate, *, phase: str = "results") -> str:
    """Verify ``candidate.seq_digest`` via canonical ``DiscreteCandidate.verify_digest()``."""
    if not isinstance(candidate, DiscreteCandidate):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="candidate",
                impact="Expected DiscreteCandidate record.",
                message=f"Expected DiscreteCandidate, got {type(candidate).__name__}.",
            )
        )
    try:
        return candidate.verify_digest()
    except ValueError as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="candidate.seq_digest",
                impact="Candidate payload disagrees with its declared seq_digest.",
                message=str(exc),
            )
        ) from exc


def verify_eval_protocol_integrity(eval_protocol: EvalProtocol, *, phase: str = "results") -> str:
    """Verify ``eval_protocol.eval_protocol_digest`` via canonical ``EvalProtocol.verify_digest()``."""
    if not isinstance(eval_protocol, EvalProtocol):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="eval_protocol",
                impact="Expected EvalProtocol record.",
                message=f"Expected EvalProtocol, got {type(eval_protocol).__name__}.",
            )
        )
    try:
        return eval_protocol.verify_digest()
    except ValueError as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="eval_protocol_digest",
                impact="EvalProtocol payload disagrees with its declared eval_protocol_digest.",
                message=str(exc),
            )
        ) from exc


@dataclasses.dataclass(frozen=True, kw_only=True)
class HardEvalPayload:
    """Immutable reusable pure-hard evaluation payload (strictly excludes ``commit_seq``).

    Validates numeric finiteness and state-digest consistency and freezes mutable
    stdlib containers (Mapping/list/set/bytearray/tuple) on construction.
    Opaque values in ``distogram_refs`` (such as ``DistogramOutput``) are passed
    through without copying internal numeric arrays; callers must guarantee that
    any opaque reference is immutable/read-only.
    """

    eval_score: float
    eval_terms: Mapping[str, float]
    topology_digests: Mapping[StateId, str]
    atom_map_digests: Mapping[StateId, str]
    identity_digests: Mapping[StateId, str]
    distogram_refs: Mapping[StateId, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        score = _require_finite_result_float("payload.eval_score", self.eval_score, phase="results.cache")
        if not isinstance(self.eval_terms, Mapping):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="results.cache",
                    field="payload.eval_terms",
                    impact="Cached evaluation terms must be a mapping of term name to finite float.",
                    message=f"payload.eval_terms must be a Mapping, got {type(self.eval_terms).__name__}.",
                )
            )
        frozen_terms: dict[str, float] = {}
        for key, val in self.eval_terms.items():
            if not isinstance(key, str) or not key:
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.CONTRACT,
                        phase="results.cache",
                        field="payload.eval_terms",
                        impact="Evaluation term keys must be non-empty strings.",
                        message=f"Invalid eval_terms key {key!r}.",
                    )
                )
            frozen_terms[key] = _require_finite_result_float(
                f"payload.eval_terms.{key}",
                val,
                phase="results.cache",
            )
        frozen_topo, frozen_atom, frozen_ident, frozen_drefs = _validate_and_freeze_state_digests(
            topology_digests=self.topology_digests,
            atom_map_digests=self.atom_map_digests,
            identity_digests=self.identity_digests,
            distogram_refs=self.distogram_refs,
            phase="results.cache",
            record_label="HardEvalPayload",
        )
        object.__setattr__(self, "eval_score", score)
        object.__setattr__(self, "eval_terms", MappingProxyType(frozen_terms))
        object.__setattr__(self, "topology_digests", frozen_topo)
        object.__setattr__(self, "atom_map_digests", frozen_atom)
        object.__setattr__(self, "identity_digests", frozen_ident)
        object.__setattr__(self, "distogram_refs", frozen_drefs)


def _coerce_hard_eval_payload(payload: Any, *, phase: str = "results.cache") -> HardEvalPayload:
    """Validate and freeze ``HardEvalPayload`` (or duck-typed 6-field payload) into an isolated copy."""
    required_attrs = (
        "eval_score",
        "eval_terms",
        "topology_digests",
        "atom_map_digests",
        "identity_digests",
        "distogram_refs",
    )
    missing = [attr for attr in required_attrs if not hasattr(payload, attr)]
    if missing:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="payload",
                impact="Invalid hard-evaluation cache payload.",
                message=f"HardEvalPayload missing required attributes {missing}.",
            )
        )
    return HardEvalPayload(
        eval_score=payload.eval_score,
        eval_terms=payload.eval_terms,
        topology_digests=payload.topology_digests,
        atom_map_digests=payload.atom_map_digests,
        identity_digests=payload.identity_digests,
        distogram_refs=payload.distogram_refs,
    )


def validate_candidate_eval(
    candidate_eval: CandidateEval,
    eval_protocol: EvalProtocol,
    *,
    expected_alphabet_digest: str | None = None,
    expected_state_ids: Collection[StateId] | None = None,
    phase: str = "results",
) -> None:
    """Single authoritative validator for structural, numeric, integrity, and protocol invariants of ``CandidateEval``."""
    if not isinstance(candidate_eval, CandidateEval):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="candidate_eval",
                impact="Invalid candidate evaluation object.",
                message=f"Expected CandidateEval, got {type(candidate_eval).__name__}.",
            )
        )
    expected_proto_digest = verify_eval_protocol_integrity(eval_protocol, phase=phase)
    verify_candidate_integrity(candidate_eval.candidate, phase=phase)

    commit_seq = _require_non_negative_int("commit_seq", candidate_eval.commit_seq, phase=phase)
    _require_non_negative_int("source_step", candidate_eval.source_step, phase=phase)

    if candidate_eval.eval_protocol_digest != expected_proto_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="eval_protocol_digest",
                impact="Incomparable candidate evaluations cannot be mixed in one trajectory.",
                message=(
                    f"eval_protocol_digest mismatch at commit_seq={commit_seq}: "
                    f"got {candidate_eval.eval_protocol_digest!r}, expected "
                    f"{expected_proto_digest!r}."
                ),
            )
        )
    if candidate_eval.eval_direction != eval_protocol.eval_direction:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="eval_direction",
                impact="Evaluation direction disagrees with frozen EvalProtocol.",
                message=(
                    f"eval_direction mismatch at commit_seq={commit_seq}: "
                    f"got {candidate_eval.eval_direction!r}, expected {eval_protocol.eval_direction!r}."
                ),
            )
        )
    if (
        expected_alphabet_digest is not None
        and candidate_eval.candidate.alphabet_digest != expected_alphabet_digest
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="candidate.alphabet_digest",
                impact="Alphabet ordering mismatch invalidates discrete candidate identity.",
                message=(
                    f"alphabet_digest mismatch at commit_seq={commit_seq}: "
                    f"got {candidate_eval.candidate.alphabet_digest!r}, expected "
                    f"{expected_alphabet_digest!r}."
                ),
            )
        )

    _require_finite_result_float(
        f"commit[{commit_seq}].eval_score",
        candidate_eval.eval_score,
        phase=phase,
    )
    if not isinstance(candidate_eval.eval_terms, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="eval_terms",
                impact="CandidateEval.eval_terms must be a mapping of term name to finite float.",
                message=f"eval_terms must be a Mapping, got {type(candidate_eval.eval_terms).__name__}.",
            )
        )
    for term_name, term_val in candidate_eval.eval_terms.items():
        if not isinstance(term_name, str) or not term_name:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field="eval_terms",
                    impact="Evaluation term keys must be non-empty strings.",
                    message=f"Invalid eval_terms key {term_name!r} at commit_seq={commit_seq}.",
                )
            )
        _require_finite_result_float(
            f"commit[{commit_seq}].eval_terms.{term_name}",
            term_val,
            phase=phase,
        )

    cand_states = _candidate_state_ids(candidate_eval.candidate, phase=phase)
    _validate_and_freeze_state_digests(
        topology_digests=candidate_eval.topology_digests,
        atom_map_digests=candidate_eval.atom_map_digests,
        identity_digests=candidate_eval.identity_digests,
        distogram_refs=candidate_eval.distogram_refs,
        expected_state_ids=cand_states,
        phase=phase,
        record_label=f"CandidateEval(commit_seq={commit_seq})",
    )
    if expected_state_ids is not None:
        _validate_and_freeze_state_digests(
            topology_digests=candidate_eval.topology_digests,
            atom_map_digests=candidate_eval.atom_map_digests,
            identity_digests=candidate_eval.identity_digests,
            distogram_refs=candidate_eval.distogram_refs,
            expected_state_ids=expected_state_ids,
            phase=phase,
            record_label=f"CandidateEval(commit_seq={commit_seq})",
        )


def is_better_candidate(
    candidate: CandidateEval,
    incumbent: CandidateEval,
    *,
    phase: str = "results.compare",
) -> bool:
    """Single authoritative ``CandidateEval`` comparator under a frozen ``EvalProtocol``.

    Strict tie-breaking rule: on exact score tie, the record
    with the strictly smaller ``commit_seq`` (earliest confirmed commit) wins.
    """
    if not isinstance(candidate, CandidateEval) or not isinstance(incumbent, CandidateEval):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="candidate_eval",
                impact="Comparator requires two CandidateEval records.",
                message=(
                    f"Expected (CandidateEval, CandidateEval), got "
                    f"({type(candidate).__name__}, {type(incumbent).__name__})."
                ),
            )
        )
    if candidate.eval_protocol_digest != incumbent.eval_protocol_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="eval_protocol_digest",
                impact="Cannot rank candidates evaluated under different EvalProtocols.",
                message=(
                    f"Incomparable eval_protocol_digest: {candidate.eval_protocol_digest!r} "
                    f"vs {incumbent.eval_protocol_digest!r}."
                ),
            )
        )
    if candidate.eval_direction != incumbent.eval_direction:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="eval_direction",
                impact="Cannot rank candidates with conflicting eval_direction.",
                message=(
                    f"Incomparable eval_direction: {candidate.eval_direction!r} "
                    f"vs {incumbent.eval_direction!r}."
                ),
            )
        )

    cand_seq = _require_non_negative_int("candidate.commit_seq", candidate.commit_seq, phase=phase)
    inc_seq = _require_non_negative_int("incumbent.commit_seq", incumbent.commit_seq, phase=phase)
    cand_score = _require_finite_result_float("candidate.eval_score", candidate.eval_score, phase=phase)
    inc_score = _require_finite_result_float("incumbent.eval_score", incumbent.eval_score, phase=phase)

    if candidate.eval_direction == "minimize":
        if cand_score < inc_score:
            return True
        if cand_score > inc_score:
            return False
    elif candidate.eval_direction == "maximize":
        if cand_score > inc_score:
            return True
        if cand_score < inc_score:
            return False
    else:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="eval_direction",
                impact="Unknown evaluation direction.",
                message=f"Unsupported eval_direction: {candidate.eval_direction!r}.",
            )
        )

    return cand_seq < inc_seq


def select_final_and_best(
    history: Sequence[CandidateEval],
    eval_protocol: EvalProtocol,
    *,
    expected_alphabet_digest: str | None = None,
    expected_state_ids: Collection[StateId] | None = None,
    require_zero_start: bool = True,
    phase: str = "results",
) -> tuple[CandidateEval, CandidateEval]:
    """Validate a contiguous hard-evaluated history and reduce atomic ``(final_eval, best_eval)``."""
    if not history:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="history",
                impact="Cannot determine final/best without any confirmed candidate evaluation.",
                message="history must be non-empty.",
            )
        )

    verify_eval_protocol_integrity(eval_protocol, phase=phase)
    first_seq = _require_non_negative_int("history[0].commit_seq", history[0].commit_seq, phase=phase)
    expected_seq = 0 if require_zero_start else first_seq
    best_eval: CandidateEval | None = None

    for item in history:
        validate_candidate_eval(
            item,
            eval_protocol,
            expected_alphabet_digest=expected_alphabet_digest,
            expected_state_ids=expected_state_ids,
            phase=phase,
        )
        if item.commit_seq != expected_seq:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="commit_seq",
                    impact="History has missing, out-of-order, or duplicate commit_seq.",
                    message=(
                        f"Expected contiguous commit_seq={expected_seq}, got {item.commit_seq}."
                    ),
                )
            )
        if require_zero_start and item.source_step != item.commit_seq:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="source_step",
                    impact=(
                        "Canonical 0..N commit history requires source_step == commit_seq "
                        "on every CandidateEval."
                    ),
                    message=(
                        f"Canonical history mismatch at commit_seq={item.commit_seq}: "
                        f"source_step={item.source_step} != commit_seq={item.commit_seq}."
                    ),
                )
            )
        if best_eval is None or is_better_candidate(item, best_eval, phase=phase):
            best_eval = item
        expected_seq += 1

    final_eval = history[-1]
    assert best_eval is not None
    return final_eval, best_eval


def _eval_records_match(a: CandidateEval, b: CandidateEval) -> bool:
    return (
        a.commit_seq == b.commit_seq
        and a.source_step == b.source_step
        and a.candidate.seq_digest == b.candidate.seq_digest
        and a.candidate.alphabet_digest == b.candidate.alphabet_digest
        and float(a.eval_score) == float(b.eval_score)
        and dict(a.eval_terms) == dict(b.eval_terms)
        and a.eval_direction == b.eval_direction
        and a.eval_protocol_digest == b.eval_protocol_digest
        and dict(a.topology_digests) == dict(b.topology_digests)
        and dict(a.atom_map_digests) == dict(b.atom_map_digests)
        and dict(a.identity_digests) == dict(b.identity_digests)
    )


def validate_resume_parent_history(
    parent_history: Sequence[CandidateEval],
    eval_protocol: EvalProtocol,
    *,
    expected_last_commit_seq: int,
    expected_alphabet_digest: str | None = None,
    expected_state_ids: Collection[StateId] | None = None,
    snapshot_final_eval: CandidateEval | None = None,
    snapshot_best_eval: CandidateEval | None = None,
    phase: str = "results.resume",
) -> tuple[CandidateEval, CandidateEval, tuple[CandidateEval, ...]]:
    """Authoritative resume parent-history validator.

    Requires complete contiguous ``parent_history`` covering ``commit_seq = 0..expected_last_commit_seq``
    and rejects missing, truncated, gapped, or corrupted history rather than trusting an
    unchecked snapshot ``best_eval``/``final_eval``.
    """
    expected_last = _require_non_negative_int(
        "expected_last_commit_seq",
        expected_last_commit_seq,
        phase=phase,
    )
    verify_eval_protocol_integrity(eval_protocol, phase=phase)

    if not parent_history:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="parent_history",
                impact="Resume requires complete verified parent CandidateEval history covering [0..commit_seq].",
                message=(
                    f"Resume expects complete parent_history covering commit_seq 0..{expected_last}, "
                    "but parent_history is empty."
                ),
            )
        )

    final_parent, best_parent = select_final_and_best(
        parent_history,
        eval_protocol,
        expected_alphabet_digest=expected_alphabet_digest,
        expected_state_ids=expected_state_ids,
        require_zero_start=True,
        phase=phase,
    )
    if final_parent.commit_seq != expected_last or len(parent_history) != expected_last + 1:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="parent_history",
                impact="Parent history tail disagrees with resumed commit_seq.",
                message=(
                    f"Expected complete parent_history ending at commit_seq={expected_last} "
                    f"(length {expected_last + 1}), got end={final_parent.commit_seq} "
                    f"(length {len(parent_history)})."
                ),
            )
        )

    if snapshot_final_eval is not None:
        validate_candidate_eval(
            snapshot_final_eval,
            eval_protocol,
            expected_alphabet_digest=expected_alphabet_digest,
            expected_state_ids=expected_state_ids,
            phase=phase,
        )
        if not _eval_records_match(snapshot_final_eval, final_parent):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="snapshot_final_eval",
                    impact="Snapshot final_eval disagrees with authoritative parent_history tail.",
                    message=(
                        f"snapshot_final_eval (commit_seq={snapshot_final_eval.commit_seq}, "
                        f"seq_digest={snapshot_final_eval.candidate.seq_digest[:12]}, "
                        f"score={snapshot_final_eval.eval_score}) disagrees with parent_history tail "
                        f"(commit_seq={final_parent.commit_seq}, "
                        f"seq_digest={final_parent.candidate.seq_digest[:12]}, "
                        f"score={final_parent.eval_score})."
                    ),
                )
            )

    if snapshot_best_eval is not None:
        validate_candidate_eval(
            snapshot_best_eval,
            eval_protocol,
            expected_alphabet_digest=expected_alphabet_digest,
            expected_state_ids=expected_state_ids,
            phase=phase,
        )
        if not _eval_records_match(snapshot_best_eval, best_parent):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="snapshot_best_eval",
                    impact="Snapshot best_eval disagrees with authoritative parent_history best.",
                    message=(
                        f"snapshot_best_eval (commit_seq={snapshot_best_eval.commit_seq}, "
                        f"seq_digest={snapshot_best_eval.candidate.seq_digest[:12]}, "
                        f"score={snapshot_best_eval.eval_score}) disagrees with authoritative "
                        f"parent_history best (commit_seq={best_parent.commit_seq}, "
                        f"seq_digest={best_parent.candidate.seq_digest[:12]}, "
                        f"score={best_parent.eval_score})."
                    ),
                )
            )

    return final_parent, best_parent, tuple(parent_history)


class HardEvalDedupCache:
    """Single authoritative out-of-trace dedup cache for pure-hard ``EvalProtocol`` evaluations.

    The cache key combines four identities.
        ``(tier0_key, eval_protocol_digest, eval_rng_identity, seq_digest)``

    Enforces:
    - Digest re-verification of both ``eval_protocol`` and ``candidate`` on every lookup/insert.
    - Cross-step caching strictly disabled whenever ``eval_rng_policy != "fixed"``.
    - Freezes stdlib containers in cached ``HardEvalPayload``; opaque objects in
      ``distogram_refs`` (e.g. ``DistogramOutput``) are not copied and must be
      supplied in immutable/read-only form by the caller.
    - Fresh ``commit_seq`` / ``source_step`` binding and full ``validate_candidate_eval`` on
      every ``materialize_candidate_eval`` call (never reuses an old ``commit_seq``).
    """

    def __init__(self) -> None:
        self._store: dict[tuple[str, str, str, str], HardEvalPayload] = {}
        self.hits: int = 0
        self.misses: int = 0

    @staticmethod
    def is_cacheable(eval_protocol: EvalProtocol) -> bool:
        """Per-step RNG policies are strictly forbidden from cross-step dedup."""
        return eval_protocol.eval_rng_policy == "fixed"

    @staticmethod
    def make_key(
        tier0_key: str,
        eval_protocol: EvalProtocol,
        eval_rng_identity: str,
        candidate: DiscreteCandidate,
        *,
        phase: str = "results.cache",
    ) -> tuple[str, str, str, str]:
        if (
            not isinstance(tier0_key, str)
            or not tier0_key
            or not isinstance(eval_rng_identity, str)
            or not eval_rng_identity
        ):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field="cache_key",
                    impact="Cannot construct unambiguous hard-eval cache key.",
                    message="tier0_key and eval_rng_identity must be non-empty strings.",
                )
            )
        proto_digest = verify_eval_protocol_integrity(eval_protocol, phase=phase)
        seq_digest = verify_candidate_integrity(candidate, phase=phase)
        return (tier0_key, proto_digest, eval_rng_identity, seq_digest)

    def get(
        self,
        *,
        tier0_key: str,
        eval_protocol: EvalProtocol,
        eval_rng_identity: str,
        candidate: DiscreteCandidate,
        phase: str = "results.cache",
    ) -> HardEvalPayload | None:
        key = self.make_key(tier0_key, eval_protocol, eval_rng_identity, candidate, phase=phase)
        if not self.is_cacheable(eval_protocol):
            self.misses += 1
            return None
        payload = self._store.get(key)
        if payload is None:
            self.misses += 1
            return None
        self.hits += 1
        return payload

    def put(
        self,
        *,
        tier0_key: str,
        eval_protocol: EvalProtocol,
        eval_rng_identity: str,
        candidate: DiscreteCandidate,
        payload: HardEvalPayload,
        phase: str = "results.cache",
    ) -> None:
        key = self.make_key(tier0_key, eval_protocol, eval_rng_identity, candidate, phase=phase)
        frozen_payload = _coerce_hard_eval_payload(payload, phase=phase)
        cand_states = _candidate_state_ids(candidate, phase=phase)
        if set(frozen_payload.topology_digests.keys()) != cand_states:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="payload.state_digests",
                    impact="Cached payload state digest set disagrees with DiscreteCandidate states.",
                    message=(
                        f"Payload state digest keys {sorted(frozen_payload.topology_digests.keys())} "
                        f"do not match candidate states {sorted(cand_states)}."
                    ),
                )
            )
        if not self.is_cacheable(eval_protocol):
            return
        self._store[key] = frozen_payload

    @staticmethod
    def materialize_candidate_eval(
        payload: HardEvalPayload,
        *,
        commit_seq: int,
        source_step: int,
        candidate: DiscreteCandidate,
        eval_protocol: EvalProtocol,
        expected_alphabet_digest: str | None = None,
        expected_state_ids: Collection[StateId] | None = None,
        phase: str = "results.cache",
    ) -> CandidateEval:
        """Bind an isolated cached payload to a fresh ``commit_seq`` (never reuses old ``commit_seq``)."""
        proto_digest = verify_eval_protocol_integrity(eval_protocol, phase=phase)
        verify_candidate_integrity(candidate, phase=phase)
        fresh_commit_seq = _require_non_negative_int("commit_seq", commit_seq, phase=phase)
        fresh_source_step = _require_non_negative_int("source_step", source_step, phase=phase)
        frozen_payload = _coerce_hard_eval_payload(payload, phase=phase)

        materialized = CandidateEval(
            commit_seq=fresh_commit_seq,
            source_step=fresh_source_step,
            candidate=candidate,
            eval_score=frozen_payload.eval_score,
            eval_terms=frozen_payload.eval_terms,
            eval_direction=eval_protocol.eval_direction,
            eval_protocol_digest=proto_digest,
            topology_digests=frozen_payload.topology_digests,
            atom_map_digests=frozen_payload.atom_map_digests,
            identity_digests=frozen_payload.identity_digests,
            distogram_refs=frozen_payload.distogram_refs,
            cache_hit=True,
        )
        validate_candidate_eval(
            materialized,
            eval_protocol,
            expected_alphabet_digest=expected_alphabet_digest,
            expected_state_ids=expected_state_ids,
            phase=phase,
        )
        return materialized


# ---------------------------------------------------------------------------
# Reconstruct and validate saved records
# ---------------------------------------------------------------------------

_thaw_json_contracts = thaw_json_value  # Compatibility with older callers.


def reconstruct_eval_protocol_strict(
    doc: Mapping[str, Any],
    *,
    field: str = "config/eval_protocol.json",
    phase: str = "integrity",
) -> EvalProtocol:
    """Strictly reconstruct frozen ``EvalProtocol`` from JSON without ``bool->int`` or ``str()`` coercions."""
    def _err(sub_field: str, message: str) -> HallucinationLabError:
        return HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=sub_field,
                impact="Persisted EvalProtocol record is invalid or tampered.",
                message=message,
            )
        )

    if not isinstance(doc, Mapping):
        raise _err(field, f"{field} must be a JSON object.")

    ver = doc.get("version")
    if not _is_nonbool_int(ver) or ver != SCHEMA_VERSION:
        raise _err(f"{field}.version", f"Invalid {field}.version ({ver!r}); expected {SCHEMA_VERSION}.")

    rec_cnt = doc.get("recycle_count")
    if not _is_nonbool_int(rec_cnt) or rec_cnt < 0:
        raise _err(f"{field}.recycle_count", f"Invalid {field}.recycle_count ({rec_cnt!r}).")

    pp_raw = doc.get("precision_policy")
    if not isinstance(pp_raw, Mapping):
        raise _err(f"{field}.precision_policy", f"{field}.precision_policy must be a mapping.")
    pp_ver = pp_raw.get("version", SCHEMA_VERSION)
    if not _is_nonbool_int(pp_ver) or pp_ver != SCHEMA_VERSION:
        raise _err(f"{field}.precision_policy.version", f"Invalid precision_policy.version ({pp_ver!r}).")
    if not isinstance(pp_raw.get("use_glu_kernel"), bool):
        raise _err(f"{field}.precision_policy.use_glu_kernel", "precision_policy.use_glu_kernel must be bool.")
    pp_tier_raw = pp_raw.get("tier", "native")
    if not isinstance(pp_tier_raw, str) or pp_tier_raw not in VALID_PRECISION_TIERS:
        raise _err(f"{field}.precision_policy.tier", f"Invalid precision_policy.tier ({pp_tier_raw!r}).")
    for pp_str_key in (
        "param_dtype",
        "model_weights_storage_dtype",
        "model_compute_dtype",
        "output_dtype",
        "loss_dtype",
        "matmul_precision",
        "flash_attention_implementation",
        "index_dtype",
        "mask_dtype",
        "policy_digest",
    ):
        pv = pp_raw.get(pp_str_key)
        if not isinstance(pv, str) or not pv.strip():
            raise _err(f"{field}.precision_policy.{pp_str_key}", f"Invalid precision_policy.{pp_str_key}.")

    for str_key in (
        "atomic_feature_mode",
        "eval_rng_policy",
        "eval_direction",
        "loss_id",
        "loss_version",
        "comparability_scope",
        "eval_protocol_digest",
    ):
        sv = doc.get(str_key)
        if not isinstance(sv, str) or not sv.strip():
            raise _err(f"{field}.{str_key}", f"Invalid {field}.{str_key}.")

    loss_params_raw = doc.get("loss_params", {})
    if not isinstance(loss_params_raw, Mapping):
        raise _err(f"{field}.loss_params", f"{field}.loss_params must be a mapping.")

    try:
        pp = PrecisionPolicy(
            tier=pp_tier_raw,  # type: ignore[arg-type]
            param_dtype=pp_raw["param_dtype"],
            model_weights_storage_dtype=pp_raw["model_weights_storage_dtype"],
            model_compute_dtype=pp_raw["model_compute_dtype"],
            output_dtype=pp_raw["output_dtype"],
            loss_dtype=pp_raw["loss_dtype"],
            matmul_precision=pp_raw["matmul_precision"],
            flash_attention_implementation=pp_raw["flash_attention_implementation"],
            use_glu_kernel=pp_raw["use_glu_kernel"],
            index_dtype=pp_raw["index_dtype"],
            mask_dtype=pp_raw["mask_dtype"],
            policy_digest=pp_raw["policy_digest"],
            version=pp_ver,
        )
        pp.verify_digest()
        plain_loss_params = validate_canonical_json_mapping(
            loss_params_raw,
            field=f"{field}.loss_params",
        )
        proto = EvalProtocol(
            atomic_feature_mode=doc["atomic_feature_mode"],
            recycle_count=rec_cnt,
            eval_rng_policy=doc["eval_rng_policy"],
            eval_direction=doc["eval_direction"],
            precision_policy=pp,
            loss_id=doc["loss_id"],
            loss_version=doc["loss_version"],
            loss_params=plain_loss_params,
            comparability_scope=doc["comparability_scope"],
            eval_protocol_digest=doc["eval_protocol_digest"],
            version=ver,
        )
        proto.verify_digest()
        return proto
    except HallucinationLabError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise _err(field, f"Invalid or tampered EvalProtocol record ({type(exc).__name__}).") from exc


def reconstruct_candidate_eval_strict(
    doc: Mapping[str, Any],
    *,
    field: str = "candidate_eval",
    phase: str = "integrity",
) -> CandidateEval:
    """Strictly reconstruct ``CandidateEval`` from JSON rejecting ``bool`` ints/reals and loose coercions."""
    def _err(sub_field: str, message: str) -> HallucinationLabError:
        return HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=sub_field,
                impact="Persisted CandidateEval record is invalid or tampered.",
                message=message,
            )
        )

    if not isinstance(doc, Mapping):
        raise _err(field, f"{field} must be a JSON object.")

    ver = doc.get("version")
    if not _is_nonbool_int(ver) or ver != SCHEMA_VERSION:
        raise _err(f"{field}.version", f"Invalid {field}.version ({ver!r}); expected {SCHEMA_VERSION}.")

    cseq = doc.get("commit_seq")
    sstep = doc.get("source_step")
    if not _is_nonbool_int(cseq) or cseq < 0:
        raise _err(f"{field}.commit_seq", f"Invalid {field}.commit_seq ({cseq!r}).")
    if not _is_nonbool_int(sstep) or sstep < 0:
        raise _err(f"{field}.source_step", f"Invalid {field}.source_step ({sstep!r}).")

    cd = doc.get("candidate")
    if not isinstance(cd, Mapping):
        raise _err(f"{field}.candidate", f"{field}.candidate must be a mapping.")
    cand_ver = cd.get("version", SCHEMA_VERSION)
    if not _is_nonbool_int(cand_ver) or cand_ver != SCHEMA_VERSION:
        raise _err(f"{field}.candidate.version", f"Invalid candidate.version ({cand_ver!r}).")

    def _require_str_map(m: Any, sub_field: str, *, allow_empty_val: bool = False) -> dict[str, str]:
        if not isinstance(m, Mapping):
            raise _err(sub_field, f"{sub_field} must be a mapping.")
        out: dict[str, str] = {}
        for k, v in m.items():
            if not isinstance(k, str) or not k.strip():
                raise _err(sub_field, f"{sub_field} contains invalid key.")
            if not isinstance(v, str) or (not allow_empty_val and not v.strip()):
                raise _err(sub_field, f"{sub_field}[{k!r}] must be a string.")
            out[k] = v
        return out

    def _require_nested_str_map(m: Any, sub_field: str) -> dict[str, dict[str, str]]:
        if not isinstance(m, Mapping):
            raise _err(sub_field, f"{sub_field} must be a mapping.")
        out: dict[str, dict[str, str]] = {}
        for k, sub in m.items():
            if not isinstance(k, str) or not k.strip():
                raise _err(sub_field, f"{sub_field} contains invalid state key.")
            out[k] = _require_str_map(sub, f"{sub_field}.{k}", allow_empty_val=True)
        return out

    var_seqs = _require_str_map(cd.get("var_seqs"), f"{field}.candidate.var_seqs", allow_empty_val=True)
    state_chain_seqs = _require_nested_str_map(cd.get("state_chain_seqs"), f"{field}.candidate.state_chain_seqs")
    ligand_digests = _require_nested_str_map(cd.get("ligand_digests"), f"{field}.candidate.ligand_digests")
    alpha_dig = cd.get("alphabet_digest")
    seq_dig = cd.get("seq_digest")
    if not isinstance(alpha_dig, str) or not alpha_dig.strip():
        raise _err(f"{field}.candidate.alphabet_digest", "candidate.alphabet_digest must be a non-empty string.")
    if not isinstance(seq_dig, str) or not seq_dig.strip():
        raise _err(f"{field}.candidate.seq_digest", "candidate.seq_digest must be a non-empty string.")

    eval_score_raw = doc.get("eval_score")
    if not _is_finite_real_strict(eval_score_raw):
        raise _err(f"{field}.eval_score", f"{field}.eval_score must be a finite non-bool number.")

    raw_terms = doc.get("eval_terms")
    if not isinstance(raw_terms, Mapping):
        raise _err(f"{field}.eval_terms", f"{field}.eval_terms must be a mapping.")
    eval_terms: dict[str, float] = {}
    for tk, tv in raw_terms.items():
        if not isinstance(tk, str) or not tk.strip() or not _is_finite_real_strict(tv):
            raise _err(f"{field}.eval_terms", f"{field}.eval_terms has invalid key or non-finite/bool value.")
        eval_terms[tk] = float(tv)

    eval_direction = doc.get("eval_direction")
    if not isinstance(eval_direction, str) or eval_direction not in ("minimize", "maximize"):
        raise _err(f"{field}.eval_direction", f"Invalid {field}.eval_direction ({eval_direction!r}).")

    ep_dig = doc.get("eval_protocol_digest")
    if not isinstance(ep_dig, str) or not ep_dig.strip():
        raise _err(f"{field}.eval_protocol_digest", f"{field}.eval_protocol_digest must be a non-empty string.")

    topo_digs = _require_str_map(doc.get("topology_digests"), f"{field}.topology_digests")
    atom_digs = _require_str_map(doc.get("atom_map_digests"), f"{field}.atom_map_digests")
    ident_digs = _require_str_map(doc.get("identity_digests"), f"{field}.identity_digests")

    raw_drefs = doc.get("distogram_refs", {})
    if not isinstance(raw_drefs, Mapping):
        raise _err(f"{field}.distogram_refs", f"{field}.distogram_refs must be a mapping.")
    distogram_refs: dict[str, Any] = {}
    for sid, dval in raw_drefs.items():
        if not isinstance(sid, str) or not sid.strip():
            raise _err(f"{field}.distogram_refs", f"{field}.distogram_refs contains invalid state key.")
        if not isinstance(dval, Mapping):
            raise _err(f"{field}.distogram_refs.{sid}", f"{field}.distogram_refs.{sid} must be a mapping.")
        distogram_refs[sid] = validate_canonical_json_mapping(dval, field=f"{field}.distogram_refs.{sid}")

    if "cache_hit" in doc:
        cache_hit = doc.get("cache_hit")
        if not isinstance(cache_hit, bool):
            raise _err(f"{field}.cache_hit", f"{field}.cache_hit must be a boolean.")
    else:
        cache_hit = False

    try:
        cand = DiscreteCandidate(
            var_seqs=var_seqs,
            state_chain_seqs=state_chain_seqs,
            ligand_digests=ligand_digests,
            alphabet_digest=alpha_dig,
            seq_digest=seq_dig,
            version=cand_ver,
        )
        cand.verify_digest()
        return CandidateEval(
            commit_seq=cseq,
            source_step=sstep,
            candidate=cand,
            eval_score=float(eval_score_raw),
            eval_terms=eval_terms,
            eval_direction=eval_direction,
            eval_protocol_digest=ep_dig,
            topology_digests=topo_digs,
            atom_map_digests=atom_digs,
            identity_digests=ident_digs,
            distogram_refs=distogram_refs,
            cache_hit=cache_hit,
            version=ver,
        )
    except HallucinationLabError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise _err(field, f"Invalid or tampered CandidateEval record ({type(exc).__name__}).") from exc


def reconstruct_result_strict(
    doc: Mapping[str, Any],
    *,
    field: str = "result",
    phase: str = "integrity",
) -> Result:
    """Strictly reconstruct ``Result`` from JSON rejecting ``bool`` ints and loose coercions."""
    def _err(sub_field: str, message: str) -> HallucinationLabError:
        return HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=sub_field,
                impact="Persisted Result record is invalid or tampered.",
                message=message,
            )
        )

    if not isinstance(doc, Mapping):
        raise _err(field, f"{field} must be a JSON object.")

    ver = doc.get("version")
    if not _is_nonbool_int(ver) or ver != SCHEMA_VERSION:
        raise _err(f"{field}.version", f"Invalid {field}.version ({ver!r}); expected {SCHEMA_VERSION}.")

    rid = doc.get("result_id")
    if not isinstance(rid, str) or not rid.strip():
        raise _err(f"{field}.result_id", f"{field}.result_id must be a non-empty string.")

    role = doc.get("role")
    if not isinstance(role, str) or role not in ("final", "best"):
        raise _err(f"{field}.role", f"Invalid {field}.role ({role!r}).")

    cseq = doc.get("commit_seq")
    if not _is_nonbool_int(cseq) or cseq < 0:
        raise _err(f"{field}.commit_seq", f"Invalid {field}.commit_seq ({cseq!r}).")

    comp_scope = doc.get("comparability_scope")
    if not isinstance(comp_scope, str) or not comp_scope.strip():
        raise _err(f"{field}.comparability_scope", f"{field}.comparability_scope must be a non-empty string.")

    avail = doc.get("available")
    if not isinstance(avail, bool):
        raise _err(f"{field}.available", f"{field}.available must be a boolean.")

    vscope = doc.get("valid_scope")
    if not isinstance(vscope, str) or not vscope.strip():
        raise _err(f"{field}.valid_scope", f"{field}.valid_scope must be a non-empty string.")

    ce_raw = doc.get("candidate_eval")
    if not isinstance(ce_raw, Mapping):
        raise _err(f"{field}.candidate_eval", f"{field}.candidate_eval must be a mapping.")
    ev = reconstruct_candidate_eval_strict(ce_raw, field=f"{field}.candidate_eval", phase=phase)
    if ev.commit_seq != cseq:
        raise _err(
            f"{field}.candidate_eval.commit_seq",
            f"{field}.candidate_eval.commit_seq ({ev.commit_seq}) disagrees with {field}.commit_seq ({cseq}).",
        )
    try:
        return Result(
            version=ver,
            result_id=rid,
            role=role,
            commit_seq=cseq,
            candidate_eval=ev,
            comparability_scope=comp_scope,
            available=avail,
            valid_scope=vscope,
        )
    except (TypeError, ValueError) as exc:
        raise _err(field, f"Invalid or tampered Result record ({type(exc).__name__}).") from exc


def validate_static_config_docs(
    *,
    manifest: Mapping[str, Any],
    resolved_config_doc: Mapping[str, Any],
    problem_spec_doc: Mapping[str, Any],
    schedule_spec_doc: Mapping[str, Any],
    eval_protocol_doc: Mapping[str, Any],
    phase: str = "integrity",
) -> tuple[EvalProtocol, int]:
    """Validate all 4 required persisted static config JSON documents against ``manifest``.

    Pure stdlib, zero I/O. Verifies:
    - ``config/resolved_config.json``: ``version == 1``, recomputed
      ``sha256_canonical_json(effective) == config_digest == manifest["config_digest"]``.
    - ``config/problem_spec.json``: ``version == 1``, required identity fields, canonical
      ``init_vars_blob_rel`` bound in ``manifest.artifacts.static_files`` when present, and
      optional ``problem_digest == manifest["input_digest"]``.
    - ``config/schedule_spec.json``: exact typed match against ``effective["schedule"]``,
      single pure-host planned update budget ``N``, and optional ``planned_total_steps`` /
      ``schedule_spec_digest`` consistency.
    - ``config/eval_protocol.json``: strict non-bool reconstruction and digest binding against
      ``manifest["eval_protocol_digest"]``.

    Returns ``(eval_protocol, planned_total_steps)``.
    """
    _err = partial(_integrity_error, phase)

    # 1. config/resolved_config.json
    if not isinstance(resolved_config_doc, Mapping):
        raise _err("config/resolved_config.json", "resolved_config.json must be a JSON object.", "Invalid resolved_config.json.")
    rc_ver = resolved_config_doc.get("version")
    if not _is_nonbool_int(rc_ver) or rc_ver != SCHEMA_VERSION:
        raise _err(
            "config/resolved_config.json",
            "resolved_config.json has missing or unsupported version.",
            f"Invalid resolved_config.json version ({rc_ver!r}).",
        )
    effective = resolved_config_doc.get("effective")
    if not isinstance(effective, Mapping) or not effective:
        raise _err(
            "config/resolved_config.json",
            "resolved_config.json is missing non-empty effective configuration.",
            "resolved_config.json missing effective mapping.",
        )
    if not isinstance(effective.get("schedule"), Mapping):
        raise _err(
            "config/resolved_config.json",
            "resolved_config.json effective configuration is missing schedule mapping.",
            "resolved_config.json effective.schedule must be a mapping.",
        )
    try:
        recomputed_cfg_digest = sha256_canonical_json(effective)
    except (TypeError, ValueError) as exc:
        raise _err(
            "config/resolved_config.json",
            "resolved_config.json effective configuration contains non-canonical JSON values.",
            f"Cannot hash resolved_config.json effective ({type(exc).__name__}).",
        ) from exc
    claimed_cfg_digest = resolved_config_doc.get("config_digest")
    if (
        not _is_valid_sha256_hex_str(claimed_cfg_digest)
        or claimed_cfg_digest != recomputed_cfg_digest
        or claimed_cfg_digest != manifest.get("config_digest")
    ):
        raise _err(
            "config_digest",
            "Recomputed resolved_config.json effective digest disagrees with config_digest or manifest.",
            "Source resolved_config.json effective digest mismatch.",
        )

    # 2. config/problem_spec.json
    if not isinstance(problem_spec_doc, Mapping):
        raise _err("config/problem_spec.json", "problem_spec.json must be a JSON object.", "Invalid problem_spec.json.")
    ps_ver = problem_spec_doc.get("version")
    if not _is_nonbool_int(ps_ver) or ps_ver != SCHEMA_VERSION:
        raise _err(
            "config/problem_spec.json",
            "problem_spec.json has missing or unsupported version.",
            f"Invalid problem_spec.json version ({ps_ver!r}).",
        )
    aa_alpha = problem_spec_doc.get("aa_alphabet")
    if (
        not isinstance(aa_alpha, (list, tuple))
        or not aa_alpha
        or any(not isinstance(tok, str) or not tok for tok in aa_alpha)
    ):
        raise _err(
            "config/problem_spec.json",
            "problem_spec.json is missing valid aa_alphabet.",
            "Invalid problem_spec.json aa_alphabet.",
        )
    if not _is_nonbool_int(problem_spec_doc.get("root_seed")):
        raise _err(
            "config/problem_spec.json",
            "problem_spec.json is missing valid integer root_seed.",
            "Invalid problem_spec.json root_seed.",
        )
    eff_run = effective.get("run")
    if isinstance(eff_run, Mapping) and "root_seed" in eff_run:
        eff_rseed = eff_run.get("root_seed")
        if not _is_nonbool_int(eff_rseed) or eff_rseed != problem_spec_doc["root_seed"]:
            raise _err(
                "config/problem_spec.json",
                "problem_spec.json root_seed disagrees with resolved_config.json effective.run.root_seed.",
                "problem_spec.json root_seed mismatch against resolved_config.json.",
            )
    init_mode = problem_spec_doc.get("init_mode")
    if not isinstance(init_mode, str) or not init_mode.strip():
        raise _err(
            "config/problem_spec.json",
            "problem_spec.json is missing valid init_mode.",
            "Invalid problem_spec.json init_mode.",
        )
    design_vars = problem_spec_doc.get("design_vars")
    if not isinstance(design_vars, Mapping) or any(
        not isinstance(vk, str) or not vk.strip() or not _is_nonbool_int(vl) or vl < 1
        for vk, vl in design_vars.items()
    ):
        raise _err(
            "config/problem_spec.json",
            "problem_spec.json has missing or malformed design_vars mapping.",
            "Invalid problem_spec.json design_vars.",
        )
    states = problem_spec_doc.get("states")
    if not isinstance(states, (list, tuple)) or not states:
        raise _err(
            "config/problem_spec.json",
            "problem_spec.json is missing non-empty states list.",
            "Invalid problem_spec.json states.",
        )
    seen_sids: set[str] = set()
    for si, st in enumerate(states):
        if not isinstance(st, Mapping):
            raise _err(
                f"config/problem_spec.json.states[{si}]",
                "problem_spec.json state entry must be a mapping.",
                f"Invalid problem_spec.json states[{si}].",
            )
        sid = st.get("state_id")
        if not isinstance(sid, str) or not sid.strip() or sid in seen_sids:
            raise _err(
                f"config/problem_spec.json.states[{si}].state_id",
                "problem_spec.json state entry has missing or duplicate state_id.",
                f"Invalid or duplicate state_id in problem_spec.json states[{si}].",
            )
        seen_sids.add(sid)

    iv_blob_rel = problem_spec_doc.get("init_vars_blob_rel")
    if iv_blob_rel is not None:
        iv_sha = parse_problem_blob_relpath(
            iv_blob_rel,
            field="config/problem_spec.json.init_vars_blob_rel",
            phase=phase,
        )
        static_files = manifest.get("artifacts", {}).get("static_files") if isinstance(manifest.get("artifacts"), Mapping) else None
        if not isinstance(static_files, Mapping) or static_files.get(iv_blob_rel) != iv_sha:
            raise _err(
                "config/problem_spec.json.init_vars_blob_rel",
                "problem_spec.json init_vars_blob_rel is missing or mismatched in manifest artifacts.static_files.",
                "init_vars_blob_rel is not consistently indexed in manifest artifacts.static_files.",
            )

    eff_model = effective.get("model")
    eff_msa_sampling = (
        eff_model.get("msa_sampling", "af3")
        if isinstance(eff_model, Mapping)
        else "af3"
    )
    if not isinstance(eff_msa_sampling, str) or eff_msa_sampling not in VALID_MSA_SAMPLING_MODES:
        raise _err(
            "model.msa_sampling",
            "resolved_config.json effective.model.msa_sampling has an unsupported value.",
            "Invalid resolved_config.json model.msa_sampling.",
        )
    if "msa_sampling" in problem_spec_doc:
        ps_msa = problem_spec_doc.get("msa_sampling")
        if not isinstance(ps_msa, str) or ps_msa not in VALID_MSA_SAMPLING_MODES:
            raise _err(
                "config/problem_spec.json",
                "problem_spec.json msa_sampling has an unsupported value.",
                "Invalid problem_spec.json msa_sampling.",
            )
        if ps_msa != eff_msa_sampling:
            raise _err(
                "model.msa_sampling",
                "problem_spec.json msa_sampling disagrees with resolved_config.json effective.model.msa_sampling.",
                "problem_spec.json msa_sampling mismatch against resolved_config.json.",
            )
    elif eff_msa_sampling == "fixed":
        raise _err(
            "model.msa_sampling",
            "problem_spec.json is missing required msa_sampling='fixed' binding.",
            "problem_spec.json missing msa_sampling for fixed MSA strategy.",
        )
    if "msa_num_msa" in problem_spec_doc:
        ps_num_msa = problem_spec_doc.get("msa_num_msa")
        if not _is_nonbool_int(ps_num_msa) or ps_num_msa < 1:
            raise _err(
                "config/problem_spec.json",
                "problem_spec.json msa_num_msa must be a positive integer.",
                "Invalid problem_spec.json msa_num_msa.",
            )
        if isinstance(eff_model, Mapping) and "num_msa" in eff_model:
            eff_num_msa = eff_model.get("num_msa")
            if not _is_nonbool_int(eff_num_msa) or eff_num_msa != ps_num_msa:
                raise _err(
                    "model.num_msa",
                    "problem_spec.json msa_num_msa disagrees with resolved_config.json effective.model.num_msa.",
                    "problem_spec.json msa_num_msa mismatch against resolved_config.json.",
                )
    elif eff_msa_sampling == "fixed":
        raise _err(
            "model.num_msa",
            "problem_spec.json is missing required msa_num_msa budget for fixed MSA strategy.",
            "problem_spec.json missing msa_num_msa for fixed MSA strategy.",
        )

    if "problem_digest" in problem_spec_doc and problem_spec_doc.get("problem_digest") is not None:
        pdig = problem_spec_doc.get("problem_digest")
        if not _is_valid_sha256_hex_str(pdig) or pdig != manifest.get("input_digest"):
            raise _err(
                "input_digest",
                "problem_spec.json problem_digest disagrees with run manifest input_digest.",
                "Source problem_spec.json problem_digest mismatch.",
            )

    # 3. config/schedule_spec.json (bound strictly to effective["schedule"])
    planned_total_steps = resolve_planned_total_steps(
        schedule_spec_doc,
        effective_schedule_cfg=effective["schedule"],
        field="config/schedule_spec.json",
        phase=phase,
    )

    # 4. config/eval_protocol.json
    eval_protocol = reconstruct_eval_protocol_strict(
        eval_protocol_doc,
        field="config/eval_protocol.json",
        phase=phase,
    )
    if eval_protocol.eval_protocol_digest != manifest.get("eval_protocol_digest"):
        raise _err(
            "eval_protocol_digest",
            "Source eval_protocol.json digest disagrees with run manifest eval_protocol_digest.",
            "Source eval_protocol.json digest disagrees with run manifest eval_protocol_digest.",
        )

    return eval_protocol, planned_total_steps


def validate_opt_step_record(
    step_obj: Any,
    *,
    expected_source_step: int,
    field: str,
    phase: str = "integrity",
) -> dict[str, Any]:
    """Single shared pure-contract validator for one persisted ``opt_steps/step_XXXXXX.json`` record.

    Reused across ``reports.py``, ``storage.py`` (write/verify/snapshot), and ``runtime.py`` (resume).
    """
    def _err(message: str) -> HallucinationLabError:
        return HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Persisted optimization step record is missing required fields or tampered.",
                message=message,
            )
        )

    if not _is_nonbool_int(expected_source_step) or expected_source_step < 0:
        raise _err(f"Invalid expected_source_step ({expected_source_step!r}).")
    if not isinstance(step_obj, Mapping):
        raise _err(f"Optimization step record {field} must be a JSON object.")

    step_ver = step_obj.get("version")
    if not _is_nonbool_int(step_ver) or step_ver != SCHEMA_VERSION:
        raise _err(f"Optimization step record {field} has invalid version ({step_ver!r}); expected {SCHEMA_VERSION}.")

    disk_step = step_obj.get("source_step")
    if not _is_nonbool_int(disk_step) or disk_step != expected_source_step:
        raise _err(
            f"Optimization step record {field} source_step ({disk_step!r}) disagrees with expected step {expected_source_step}."
        )

    disk_cseq = step_obj.get("commit_seq")
    if not _is_nonbool_int(disk_cseq) or disk_cseq != expected_source_step + 1:
        raise _err(
            f"Optimization step record {field} commit_seq ({disk_cseq!r}) must equal resulting commit {expected_source_step + 1}."
        )

    if not _is_finite_real_strict(step_obj.get("opt_loss")):
        raise _err(f"Optimization step record {field} has invalid or non-finite opt_loss.")

    raw_terms = step_obj.get("opt_terms")
    if not isinstance(raw_terms, Mapping) or any(
        not isinstance(tk, str) or not tk.strip() or not _is_finite_real_strict(tv)
        for tk, tv in raw_terms.items()
    ):
        raise _err(f"Optimization step record {field} has invalid opt_terms mapping.")

    for req_str_key in ("phase_id", "seq_rep_mode", "atomic_feature_mode"):
        sval = step_obj.get(req_str_key)
        if not isinstance(sval, str) or not sval.strip():
            raise _err(f"Optimization step record {field} is missing valid non-empty {req_str_key}.")

    rec_cnt = step_obj.get("recycle_count")
    if not _is_nonbool_int(rec_cnt) or rec_cnt < 0:
        raise _err(f"Optimization step record {field} has invalid recycle_count ({rec_cnt!r}).")

    grec = step_obj.get("grad_record")
    if grec is not None and not isinstance(grec, Mapping):
        raise _err(f"Optimization step record {field} has invalid grad_record.")

    return _thaw_json_contracts(step_obj)


PRNG_DERIVATION_TAG: Final[str] = "sha256_prng_v1"

_RNG_STATE_REQUIRED_KEYS: Final[frozenset[str]] = frozenset({
    "version",
    "derivation",
    "root_seed",
    "step_index",
    "rep_key_digest",
})

_SCHEDULE_STATE_REQUIRED_KEYS: Final[frozenset[str]] = frozenset({
    "version",
    "step_index",
    "total_steps",
    "is_terminal",
    "phase_id",
    "rep_params",
    "atomic_feature_mode",
    "recycle_count",
    "recycle_grad_mode",
    "loss_params",
    "opt_params",
    "internal_state",
    "schedule_digest",
})

_SCHEDULE_REP_PARAMS_REQUIRED_KEYS: Final[frozenset[str]] = frozenset({
    "mode",
    "alpha",
    "temperature",
    "soft_weight",
    "hard_weight",
    "bias_placement",
    "discrete_projection_mode",
    "ste_backend",
    "logits_mask_zero",
    "token_seq_source",
    "msa_query_source",
    "profile_source",
    "msa_query_grad",
    "profile_grad",
})

_SCHEDULE_ADAPTIVE_PLATEAU_KEYS: Final[frozenset[str]] = frozenset({
    "best_opt_loss",
    "plateau_count",
    "lr_multiplier",
    "last_obs_step",
})

_VALID_SEQ_REP_MODES: Final[frozenset[str]] = frozenset({"logits", "soft", "hard"})
_VALID_ATOMIC_FEATURE_MODES: Final[frozenset[str]] = frozenset({"dynamic_argmax", "fixed_x"})
_VALID_RECYCLE_GRAD_MODES: Final[frozenset[str]] = frozenset({"full", "last_only"})
_VALID_BIAS_PLACEMENTS: Final[frozenset[str]] = frozenset({"pre_temp", "post_temp"})
_VALID_PROJECTION_MODES: Final[frozenset[str]] = frozenset({"logits_argmax", "probs_argmax"})
_VALID_STE_BACKENDS: Final[frozenset[str]] = frozenset({"softmax", "identity", "none"})
_VALID_SEQ_CHANNEL_SOURCES: Final[frozenset[str]] = frozenset({
    "pseudo",
    "soft",
    "pssm",
    "hard_ste",
    "hard_stop",
})
_VALID_TERMINAL_RULES: Final[frozenset[str]] = frozenset({"explicit", "last_phase_end"})


def compute_step_rep_key_digest(root_seed: int, step_index: int) -> str:
    """Pure-stdlib canonical ``rep_key_digest`` for ``(root_seed, step_index)`` matching ``core/engine.py``."""
    if not _is_strict_int(root_seed):
        raise ValueError(f"root_seed must be a non-bool int, got {type(root_seed).__name__}.")
    if not _is_strict_int(step_index) or step_index < 0:
        raise ValueError(f"step_index must be a non-bool int >= 0, got {type(step_index).__name__}.")
    raw_payload = f"rep_v1|{root_seed}|{step_index}".encode("utf-8")
    rep_u32 = int.from_bytes(hashlib.sha256(raw_payload).digest()[:4], "big", signed=False)
    return sha256_canonical_json({
        "derivation": PRNG_DERIVATION_TAG,
        "domain": "rep_v1",
        "root_seed": root_seed,
        "step_index": step_index,
        "seed_u32": rep_u32,
    })


def validate_persisted_rng_state_strict(
    doc: Any,
    *,
    expected_root_seed: int | None = None,
    expected_step_index: int | None = None,
    expected_rep_key_digest: str | None = None,
    field: str = "rng_state",
    phase: str = "integrity",
) -> dict[str, Any]:
    """Strictly validate persisted v1 ``rng_state.json`` without implicit bool/float/str coercions.

    Shared pure-stdlib contract rule for ``storage.py`` (publish/write, disk verify, snapshot load)
    and ``runtime.py`` (resume pre-verification before entering locked ``core/engine.py``).
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(doc, Mapping):
        raise _err(field, "Persisted rng_state must be a JSON object.", f"{field} must be a mapping.")

    for k in doc.keys():
        if not _is_plain_str(k) or k not in _RNG_STATE_REQUIRED_KEYS:
            raise _err(
                field,
                "Persisted rng_state contains unknown or non-string keys.",
                f"{field} contains unexpected key(s) outside the v1 RNG state schema.",
            )

    ver = doc.get("version")
    if not _is_strict_int(ver) or ver != SCHEMA_VERSION:
        raise _err(
            f"{field}.version",
            "Persisted rng_state has missing, non-integer, or unsupported version.",
            f"{field}.version must be integer {SCHEMA_VERSION}.",
        )

    deriv = doc.get("derivation")
    if not _is_plain_str(deriv) or deriv != PRNG_DERIVATION_TAG:
        raise _err(
            f"{field}.derivation",
            "Persisted rng_state has missing or unsupported PRNG derivation tag.",
            f"{field}.derivation must equal {PRNG_DERIVATION_TAG!r}.",
        )

    rseed = doc.get("root_seed")
    if not _is_strict_int(rseed):
        raise _err(
            f"{field}.root_seed",
            "Persisted rng_state root_seed must be a non-bool integer.",
            f"{field}.root_seed must be a strict non-bool integer.",
        )
    if expected_root_seed is not None:
        if not _is_strict_int(expected_root_seed) or rseed != expected_root_seed:
            raise _err(
                f"{field}.root_seed",
                "Persisted rng_state root_seed disagrees with job root_seed.",
                f"{field}.root_seed disagrees with expected root_seed.",
            )

    sidx = doc.get("step_index")
    if not _is_strict_int(sidx) or sidx < 0:
        raise _err(
            f"{field}.step_index",
            "Persisted rng_state step_index must be a non-negative non-bool integer.",
            f"{field}.step_index must be a non-negative integer.",
        )
    if expected_step_index is not None:
        if not _is_strict_int(expected_step_index) or sidx != expected_step_index:
            raise _err(
                f"{field}.step_index",
                "Persisted rng_state step_index disagrees with snapshot step_index.",
                f"{field}.step_index ({sidx}) disagrees with expected step_index ({expected_step_index}).",
            )

    rdig = doc.get("rep_key_digest")
    if not _is_valid_sha256_hex_str(rdig):
        raise _err(
            f"{field}.rep_key_digest",
            "Persisted rng_state rep_key_digest must be a 64-hex SHA-256 digest.",
            f"{field}.rep_key_digest is missing or malformed.",
        )
    expected_derived = compute_step_rep_key_digest(rseed, sidx)
    if rdig != expected_derived:
        raise _err(
            f"{field}.rep_key_digest",
            "Persisted rng_state rep_key_digest disagrees with canonical PRNG derivation.",
            f"{field}.rep_key_digest does not match canonical sha256_prng_v1 derivation.",
        )
    if expected_rep_key_digest is not None and rdig != expected_rep_key_digest:
        raise _err(
            f"{field}.rep_key_digest",
            "Persisted rng_state rep_key_digest disagrees with snapshot HardDecision rng_key_digest.",
            f"{field}.rep_key_digest disagrees with HardDecision rng_key_digest.",
        )

    return {
        "version": ver,
        "derivation": deriv,
        "root_seed": rseed,
        "step_index": sidx,
        "rep_key_digest": rdig,
    }


def validate_persisted_schedule_state_strict(
    doc: Any,
    *,
    expected_step_index: int | None = None,
    expected_total_steps: int | None = None,
    expected_schedule_digest: str | None = None,
    has_schedule_extra_arrays: bool = False,
    field: str = "schedule_state",
    phase: str = "integrity",
) -> dict[str, Any]:
    """Strictly validate persisted v1 ``schedule_state.json`` without implicit int/bool/float coercions.

    Shared pure-stdlib contract rule for ``storage.py`` (publish/write, disk verify, snapshot load)
    and ``runtime.py`` (resume pre-verification before entering locked ``core/schedule.py``).
    Preserves custom ``loss_params`` / ``opt_params`` / non-built-in ``internal_state`` finite JSON
    values, ``total_steps == 0``, early snapshots ``0 <= step_index < total_steps``, phased/explicit
    terminal rules, and ``adaptive_plateau`` nullable fields.
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(doc, Mapping):
        raise _err(field, "Persisted schedule_state must be a JSON object.", f"{field} must be a mapping.")

    for k in doc.keys():
        if not _is_plain_str(k) or k not in _SCHEDULE_STATE_REQUIRED_KEYS:
            raise _err(
                field,
                "Persisted schedule_state contains unknown or non-string keys.",
                f"{field} contains unexpected key(s) outside the v1 ScheduleState schema.",
            )

    ver = doc.get("version")
    if not _is_strict_int(ver) or ver != SCHEMA_VERSION:
        raise _err(
            f"{field}.version",
            "Persisted schedule_state has missing, non-integer, or unsupported version.",
            f"{field}.version must be integer {SCHEMA_VERSION}.",
        )

    total_steps = doc.get("total_steps")
    if not _is_strict_int(total_steps) or total_steps < 0:
        raise _err(
            f"{field}.total_steps",
            "Persisted schedule_state total_steps must be a non-negative non-bool integer.",
            f"{field}.total_steps must be a non-negative integer.",
        )
    if expected_total_steps is not None:
        if not _is_strict_int(expected_total_steps) or total_steps != expected_total_steps:
            raise _err(
                f"{field}.total_steps",
                "Persisted schedule_state total_steps disagrees with configured schedule budget.",
                f"{field}.total_steps ({total_steps}) disagrees with expected total_steps ({expected_total_steps}).",
            )

    step_index = doc.get("step_index")
    if not _is_strict_int(step_index) or not (0 <= step_index <= total_steps):
        raise _err(
            f"{field}.step_index",
            "Persisted schedule_state step_index must be an integer in closed interval [0, total_steps].",
            f"{field}.step_index must be an integer in [0, {total_steps}].",
        )
    if expected_step_index is not None:
        if not _is_strict_int(expected_step_index) or step_index != expected_step_index:
            raise _err(
                f"{field}.step_index",
                "Persisted schedule_state step_index disagrees with snapshot step_index.",
                f"{field}.step_index ({step_index}) disagrees with expected step_index ({expected_step_index}).",
            )

    is_terminal = doc.get("is_terminal")
    expected_terminal = step_index == total_steps
    if not isinstance(is_terminal, bool) or is_terminal is not expected_terminal:
        raise _err(
            f"{field}.is_terminal",
            "Persisted schedule_state is_terminal must be a boolean matching (step_index == total_steps).",
            f"{field}.is_terminal must be boolean {expected_terminal!r} for step_index={step_index}, total_steps={total_steps}.",
        )

    phase_id = doc.get("phase_id")
    if not _is_nonempty_plain_str(phase_id):
        raise _err(
            f"{field}.phase_id",
            "Persisted schedule_state phase_id must be a non-empty string.",
            f"{field}.phase_id must be a non-empty plain string.",
        )

    afm = doc.get("atomic_feature_mode")
    if not _is_plain_str(afm) or afm not in _VALID_ATOMIC_FEATURE_MODES:
        raise _err(
            f"{field}.atomic_feature_mode",
            "Persisted schedule_state has unsupported atomic_feature_mode.",
            f"{field}.atomic_feature_mode must be one of {sorted(_VALID_ATOMIC_FEATURE_MODES)}.",
        )

    rec_count = doc.get("recycle_count")
    if not _is_strict_int(rec_count) or rec_count < 0:
        raise _err(
            f"{field}.recycle_count",
            "Persisted schedule_state recycle_count must be a non-negative non-bool integer.",
            f"{field}.recycle_count must be a non-negative integer.",
        )

    rec_grad = doc.get("recycle_grad_mode")
    if not _is_plain_str(rec_grad) or rec_grad not in _VALID_RECYCLE_GRAD_MODES:
        raise _err(
            f"{field}.recycle_grad_mode",
            "Persisted schedule_state has unsupported recycle_grad_mode.",
            f"{field}.recycle_grad_mode must be one of {sorted(_VALID_RECYCLE_GRAD_MODES)}.",
        )

    rp_raw = doc.get("rep_params")
    if not isinstance(rp_raw, Mapping):
        raise _err(
            f"{field}.rep_params",
            "Persisted schedule_state rep_params must be a JSON object.",
            f"{field}.rep_params must be a mapping.",
        )
    for rk in rp_raw.keys():
        if not _is_plain_str(rk) or rk not in _SCHEDULE_REP_PARAMS_REQUIRED_KEYS:
            raise _err(
                f"{field}.rep_params",
                "Persisted schedule_state rep_params contains unknown or non-string keys.",
                f"{field}.rep_params contains unexpected key(s) outside the v1 schema.",
            )

    rp_mode = rp_raw.get("mode")
    if not _is_plain_str(rp_mode) or rp_mode not in _VALID_SEQ_REP_MODES:
        raise _err(
            f"{field}.rep_params.mode",
            "Persisted schedule_state rep_params.mode is missing or unsupported.",
            f"{field}.rep_params.mode must be one of {sorted(_VALID_SEQ_REP_MODES)}.",
        )

    rp_alpha = rp_raw.get("alpha")
    if not _is_strict_finite_real(rp_alpha) or float(rp_alpha) <= 0.0:
        raise _err(
            f"{field}.rep_params.alpha",
            "Persisted schedule_state rep_params.alpha must be a finite positive real number.",
            f"{field}.rep_params.alpha must be a finite number > 0.",
        )

    rp_temp = rp_raw.get("temperature")
    if not _is_strict_finite_real(rp_temp) or float(rp_temp) <= 0.0:
        raise _err(
            f"{field}.rep_params.temperature",
            "Persisted schedule_state rep_params.temperature must be a finite positive real number.",
            f"{field}.rep_params.temperature must be a finite number > 0.",
        )

    rp_soft = rp_raw.get("soft_weight")
    if not _is_strict_finite_real(rp_soft) or not (0.0 <= float(rp_soft) <= 1.0):
        raise _err(
            f"{field}.rep_params.soft_weight",
            "Persisted schedule_state rep_params.soft_weight must be a finite real number in [0, 1].",
            f"{field}.rep_params.soft_weight must be a finite number in [0, 1].",
        )

    rp_hard = rp_raw.get("hard_weight")
    if not _is_strict_finite_real(rp_hard) or not (0.0 <= float(rp_hard) <= 1.0):
        raise _err(
            f"{field}.rep_params.hard_weight",
            "Persisted schedule_state rep_params.hard_weight must be a finite real number in [0, 1].",
            f"{field}.rep_params.hard_weight must be a finite number in [0, 1].",
        )

    soft_f = float(rp_soft)
    hard_f = float(rp_hard)
    if rp_mode == "logits" and (hard_f != 0.0 or soft_f >= 1.0):
        raise _err(
            f"{field}.rep_params",
            "Persisted rep_params weights are inconsistent with mode=logits.",
            f"{field}.rep_params mode=logits requires hard_weight==0 and soft_weight<1.",
        )
    if rp_mode == "soft" and (soft_f != 1.0 or hard_f != 0.0):
        raise _err(
            f"{field}.rep_params",
            "Persisted rep_params weights are inconsistent with mode=soft.",
            f"{field}.rep_params mode=soft requires soft_weight==1 and hard_weight==0.",
        )
    if rp_mode == "hard" and hard_f <= 0.0:
        raise _err(
            f"{field}.rep_params",
            "Persisted rep_params weights are inconsistent with mode=hard.",
            f"{field}.rep_params mode=hard requires hard_weight>0.",
        )

    rp_bias = rp_raw.get("bias_placement")
    if not _is_plain_str(rp_bias) or rp_bias not in _VALID_BIAS_PLACEMENTS:
        raise _err(
            f"{field}.rep_params.bias_placement",
            "Persisted schedule_state rep_params.bias_placement is invalid.",
            f"{field}.rep_params.bias_placement must be one of {sorted(_VALID_BIAS_PLACEMENTS)}.",
        )

    rp_proj = rp_raw.get("discrete_projection_mode")
    if not _is_plain_str(rp_proj) or rp_proj not in _VALID_PROJECTION_MODES:
        raise _err(
            f"{field}.rep_params.discrete_projection_mode",
            "Persisted schedule_state rep_params.discrete_projection_mode is invalid.",
            f"{field}.rep_params.discrete_projection_mode must be one of {sorted(_VALID_PROJECTION_MODES)}.",
        )

    rp_ste = rp_raw.get("ste_backend")
    if not _is_plain_str(rp_ste) or rp_ste not in _VALID_STE_BACKENDS:
        raise _err(
            f"{field}.rep_params.ste_backend",
            "Persisted schedule_state rep_params.ste_backend is invalid.",
            f"{field}.rep_params.ste_backend must be one of {sorted(_VALID_STE_BACKENDS)}.",
        )

    rp_lmz = rp_raw.get("logits_mask_zero")
    if not isinstance(rp_lmz, bool):
        raise _err(
            f"{field}.rep_params.logits_mask_zero",
            "Persisted schedule_state rep_params.logits_mask_zero must be a boolean.",
            f"{field}.rep_params.logits_mask_zero must be bool.",
        )

    for src_key in ("token_seq_source", "msa_query_source", "profile_source"):
        sval = rp_raw.get(src_key)
        if not _is_plain_str(sval) or sval not in _VALID_SEQ_CHANNEL_SOURCES:
            raise _err(
                f"{field}.rep_params.{src_key}",
                f"Persisted schedule_state rep_params.{src_key} is invalid.",
                f"{field}.rep_params.{src_key} must be one of {sorted(_VALID_SEQ_CHANNEL_SOURCES)}.",
            )

    for grad_key in ("msa_query_grad", "profile_grad"):
        gval = rp_raw.get(grad_key)
        if not isinstance(gval, bool):
            raise _err(
                f"{field}.rep_params.{grad_key}",
                f"Persisted schedule_state rep_params.{grad_key} must be a boolean.",
                f"{field}.rep_params.{grad_key} must be bool.",
            )

    if "loss_params" not in doc:
        raise _err(f"{field}.loss_params", "Persisted schedule_state missing loss_params.", f"{field} missing loss_params.")
    try:
        plain_loss_params = validate_canonical_json_mapping(doc["loss_params"], field=f"{field}.loss_params")
    except (TypeError, ValueError) as exc:
        raise _err(
            f"{field}.loss_params",
            "Persisted schedule_state loss_params must be a finite canonical JSON mapping.",
            f"{field}.loss_params is not a valid finite JSON mapping.",
        ) from exc

    if "opt_params" not in doc:
        raise _err(f"{field}.opt_params", "Persisted schedule_state missing opt_params.", f"{field} missing opt_params.")
    try:
        plain_opt_params = validate_canonical_json_mapping(doc["opt_params"], field=f"{field}.opt_params")
    except (TypeError, ValueError) as exc:
        raise _err(
            f"{field}.opt_params",
            "Persisted schedule_state opt_params must be a finite canonical JSON mapping.",
            f"{field}.opt_params is not a valid finite JSON mapping.",
        ) from exc

    if "internal_state" not in doc:
        raise _err(f"{field}.internal_state", "Persisted schedule_state missing internal_state.", f"{field} missing internal_state.")
    try:
        plain_internal_state = validate_canonical_json_mapping(doc["internal_state"], field=f"{field}.internal_state")
    except (TypeError, ValueError) as exc:
        raise _err(
            f"{field}.internal_state",
            "Persisted schedule_state internal_state must be a finite canonical JSON mapping.",
            f"{field}.internal_state is not a valid finite JSON mapping.",
        ) from exc

    if "terminal_rule" in plain_internal_state:
        tr = plain_internal_state["terminal_rule"]
        if not _is_plain_str(tr) or tr not in _VALID_TERMINAL_RULES:
            raise _err(
                f"{field}.internal_state.terminal_rule",
                "Persisted schedule_state internal_state.terminal_rule is invalid.",
                f"{field}.internal_state.terminal_rule must be one of {sorted(_VALID_TERMINAL_RULES)}.",
            )

    if "adaptive_plateau" in plain_internal_state:
        ap = plain_internal_state["adaptive_plateau"]
        if not isinstance(ap, Mapping) or set(ap.keys()) != _SCHEDULE_ADAPTIVE_PLATEAU_KEYS:
            raise _err(
                f"{field}.internal_state.adaptive_plateau",
                "Persisted schedule_state adaptive_plateau state has missing or unexpected keys.",
                f"{field}.internal_state.adaptive_plateau must contain exact v1 adaptive plateau keys.",
            )
        best_opt_loss = ap["best_opt_loss"]
        if best_opt_loss is not None and not _is_strict_finite_real(best_opt_loss):
            raise _err(
                f"{field}.internal_state.adaptive_plateau.best_opt_loss",
                "Persisted adaptive_plateau best_opt_loss must be null or a finite number.",
                f"{field}.internal_state.adaptive_plateau.best_opt_loss must be null or finite real.",
            )
        pcount = ap["plateau_count"]
        if not _is_strict_int(pcount) or pcount < 0:
            raise _err(
                f"{field}.internal_state.adaptive_plateau.plateau_count",
                "Persisted adaptive_plateau plateau_count must be a non-negative integer.",
                f"{field}.internal_state.adaptive_plateau.plateau_count must be a non-negative integer.",
            )
        lrm = ap["lr_multiplier"]
        if not _is_strict_finite_real(lrm) or float(lrm) <= 0.0 or float(lrm) > 1.0 + 1e-12:
            raise _err(
                f"{field}.internal_state.adaptive_plateau.lr_multiplier",
                "Persisted adaptive_plateau lr_multiplier must be a finite number in (0, 1].",
                f"{field}.internal_state.adaptive_plateau.lr_multiplier lies outside (0, 1].",
            )
        last_obs = ap["last_obs_step"]
        if last_obs is not None and (
            not _is_strict_int(last_obs) or step_index == 0 or not (0 <= last_obs < step_index)
        ):
            raise _err(
                f"{field}.internal_state.adaptive_plateau.last_obs_step",
                "Persisted adaptive_plateau last_obs_step violates causal integer bounds [0, step_index).",
                f"{field}.internal_state.adaptive_plateau.last_obs_step is invalid for step_index={step_index}.",
            )

    sdig = doc.get("schedule_digest")
    if not _is_valid_sha256_hex_str(sdig):
        raise _err(
            f"{field}.schedule_digest",
            "Persisted schedule_state schedule_digest must be a 64-hex SHA-256 digest.",
            f"{field}.schedule_digest is missing or malformed.",
        )

    rep_params_clean: dict[str, Any] = {
        "mode": rp_mode,
        "alpha": float(rp_alpha),
        "temperature": float(rp_temp),
        "soft_weight": soft_f,
        "hard_weight": hard_f,
        "bias_placement": rp_bias,
        "discrete_projection_mode": rp_proj,
        "ste_backend": rp_ste,
        "logits_mask_zero": rp_lmz,
        "token_seq_source": rp_raw["token_seq_source"],
        "msa_query_source": rp_raw["msa_query_source"],
        "profile_source": rp_raw["profile_source"],
        "msa_query_grad": rp_raw["msa_query_grad"],
        "profile_grad": rp_raw["profile_grad"],
    }

    if not has_schedule_extra_arrays:
        recomputed_sdig = sha256_canonical_json({
            "version": ver,
            "step_index": step_index,
            "total_steps": total_steps,
            "is_terminal": is_terminal,
            "phase_id": phase_id,
            "rep_params": {
                **rep_params_clean,
                "aa_bias": None,
                "allowed_aa_mask": None,
            },
            "atomic_feature_mode": afm,
            "recycle_count": rec_count,
            "recycle_grad_mode": rec_grad,
            "loss_params": plain_loss_params,
            "opt_params": plain_opt_params,
            "internal_state": plain_internal_state,
        })
        if sdig != recomputed_sdig:
            raise _err(
                f"{field}.schedule_digest",
                "Persisted schedule_state schedule_digest disagrees with recomputed canonical digest.",
                f"{field}.schedule_digest mismatch against persisted ScheduleState fields.",
            )

    if expected_schedule_digest is not None and sdig != expected_schedule_digest:
        raise _err(
            f"{field}.schedule_digest",
            "Persisted schedule_state schedule_digest disagrees with snapshot HardDecision schedule_digest.",
            f"{field}.schedule_digest disagrees with HardDecision schedule_digest.",
        )

    return {
        "version": ver,
        "step_index": step_index,
        "total_steps": total_steps,
        "is_terminal": is_terminal,
        "phase_id": phase_id,
        "rep_params": rep_params_clean,
        "atomic_feature_mode": afm,
        "recycle_count": rec_count,
        "recycle_grad_mode": rec_grad,
        "loss_params": plain_loss_params,
        "opt_params": plain_opt_params,
        "internal_state": plain_internal_state,
        "schedule_digest": sdig,
    }


def validate_commit_and_opt_prefix(
    *,
    commit_docs: Sequence[Mapping[str, Any]],
    opt_step_docs: Sequence[Mapping[str, Any]],
    eval_protocol: EvalProtocol,
    expected_last_commit_seq: int,
    require_opt_steps: bool = True,
    expected_state_ids: Collection[str] | None = None,
    expected_final_doc: Mapping[str, Any] | None = None,
    expected_best_doc: Mapping[str, Any] | None = None,
    parent_history_docs: Sequence[Mapping[str, Any]] | None = None,
    commit_fields: Sequence[str] | None = None,
    opt_step_fields: Sequence[str] | None = None,
    phase: str = "integrity",
) -> tuple[tuple[CandidateEval, ...], CandidateEval, CandidateEval]:
    """Single shared pure-contract verifier for contiguous confirmed commits ``[0..k]`` and ``opt_steps``.

    Reused across ``reports._load_and_verify_full_history``, ``storage.verify_manifest_artifacts``,
    and ``storage.load_and_verify_snapshot`` / ``storage.verify_confirmed_snapshot_files``.
    Never performs I/O and never uses ordinary Python ``dict ==`` (uses ``canonical_typed_json_equal``).
    """
    _err = partial(_integrity_error, phase)

    if not _is_nonbool_int(expected_last_commit_seq) or expected_last_commit_seq < 0:
        raise _err("history", "Invalid expected_last_commit_seq.", f"Invalid expected_last_commit_seq ({expected_last_commit_seq!r}).")

    expected_num_commits = expected_last_commit_seq + 1
    if len(commit_docs) != expected_num_commits:
        raise _err(
            "history",
            "Confirmed commit prefix length disagrees with expected_last_commit_seq + 1.",
            f"Expected {expected_num_commits} contiguous commits [0..{expected_last_commit_seq}], got {len(commit_docs)}.",
        )

    if parent_history_docs is not None and len(parent_history_docs) != expected_num_commits:
        raise _err(
            "parent_history",
            "Snapshot parent_history commit count disagrees with confirmed prefix [0..k].",
            f"Expected {expected_num_commits} commits in parent_history, got {len(parent_history_docs)}.",
        )

    commit_evals: list[CandidateEval] = []
    for seq, c_doc in enumerate(commit_docs):
        c_field = (
            commit_fields[seq]
            if commit_fields is not None and seq < len(commit_fields)
            else f"commits/commit_{seq:06d}.json"
        )
        ev = reconstruct_candidate_eval_strict(c_doc, field=c_field, phase=phase)
        if ev.commit_seq != seq or ev.source_step != seq:
            raise _err(
                c_field,
                "Committed record sequence or source_step disagrees with contiguous index.",
                f"Committed record {c_field} has (commit_seq={ev.commit_seq}, source_step={ev.source_step}), expected ({seq}, {seq}).",
            )
        if parent_history_docs is not None:
            ph_doc = parent_history_docs[seq]
            reconstruct_candidate_eval_strict(
                ph_doc,
                field=f"parent_history.commits[{seq}]",
                phase=phase,
            )
            if not canonical_typed_json_equal(ph_doc, c_doc):
                raise _err(
                    c_field,
                    "Snapshot parent_history record disagrees with confirmed parent commit file.",
                    f"Snapshot parent_history.commits[{seq}] disagrees with confirmed commit record {c_field}.",
                )
        commit_evals.append(ev)

    auth_final, auth_best = select_final_and_best(
        commit_evals,
        eval_protocol,
        expected_alphabet_digest=commit_evals[0].candidate.alphabet_digest,
        expected_state_ids=expected_state_ids,
        require_zero_start=True,
        phase=phase,
    )

    if expected_final_doc is not None:
        reconstruct_candidate_eval_strict(expected_final_doc, field="final.candidate_eval", phase=phase)
        if not canonical_typed_json_equal(expected_final_doc, commit_docs[auth_final.commit_seq]):
            raise _err(
                "final.candidate_eval",
                "Declared final candidate_eval disagrees with authoritative committed record.",
                f"Declared final candidate_eval disagrees with committed record {auth_final.commit_seq}.",
            )

    if expected_best_doc is not None:
        reconstruct_candidate_eval_strict(expected_best_doc, field="best.candidate_eval", phase=phase)
        if not canonical_typed_json_equal(expected_best_doc, commit_docs[auth_best.commit_seq]):
            raise _err(
                "best.candidate_eval",
                "Declared best candidate_eval disagrees with authoritative committed record.",
                f"Declared best candidate_eval disagrees with committed record {auth_best.commit_seq}.",
            )

    if require_opt_steps:
        if len(opt_step_docs) != expected_last_commit_seq:
            raise _err(
                "artifacts.opt_steps",
                "Optimization step prefix length disagrees with confirmed commit count.",
                f"Expected exactly {expected_last_commit_seq} opt_steps for prefix [0..{expected_last_commit_seq}], got {len(opt_step_docs)}.",
            )
    elif len(opt_step_docs) > expected_num_commits:
        raise _err(
            "artifacts.opt_steps",
            "Optimization step prefix length exceeds confirmed commit count.",
            f"opt_steps count ({len(opt_step_docs)}) cannot exceed commit count ({expected_num_commits}).",
        )

    for idx, step_doc in enumerate(opt_step_docs):
        o_field = (
            opt_step_fields[idx]
            if opt_step_fields is not None and idx < len(opt_step_fields)
            else f"opt_steps/step_{idx:06d}.json"
        )
        validate_opt_step_record(
            step_doc,
            expected_source_step=idx,
            field=o_field,
            phase=phase,
        )

    return tuple(commit_evals), auth_final, auth_best



# ---------------------------------------------------------------------------
# Typed JSON and persisted record validation
# ---------------------------------------------------------------------------

def _strict_json_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("Duplicate JSON object key.")
        out[k] = v
    return out


def _strict_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {token}.")


def loads_json_strict(
    text: str,
    *,
    field: str,
    phase: str = "integrity",
    error_code: ErrorCode = ErrorCode.INTEGRITY,
    impact: str | None = None,
    message_prefix: str = "Corrupt, duplicate-key, or non-finite JSON",
) -> Any:
    """Parse strict JSON rejecting duplicate keys and non-finite constants (NaN/Infinity).

    Shared across storage, reports, and optional config/API JSON loaders. Never echoes raw
    duplicate key names, raw JSON text, or arbitrary host paths in diagnostics.
    """
    eff_impact = (
        impact
        if impact is not None
        else (
            "Stored JSON record could not be parsed cleanly."
            if error_code == ErrorCode.INTEGRITY
            else "Input JSON document could not be parsed cleanly."
        )
    )
    if not isinstance(text, str):
        raise HallucinationLabError(
            Diagnostic(
                code=error_code,
                phase=phase,
                field=field,
                impact=eff_impact,
                message=f"{message_prefix} in {field} (TypeError).",
            )
        )
    try:
        return json.loads(
            text,
            object_pairs_hook=_strict_json_object_pairs_hook,
            parse_constant=_strict_json_constant,
        )
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=error_code,
                phase=phase,
                field=field,
                impact=eff_impact,
                message=f"{message_prefix} in {field} ({type(exc).__name__}).",
            )
        ) from exc


_PURE_CANDIDATE_KEYS_V9: Final[frozenset[str]] = frozenset({"version", "var_seqs"})
_FULL_CANDIDATE_REQUIRED_KEYS_V9: Final[frozenset[str]] = frozenset({
    "var_seqs",
    "state_chain_seqs",
    "ligand_digests",
    "alphabet_digest",
    "seq_digest",
})
_FULL_CANDIDATE_ALLOWED_KEYS_V9: Final[frozenset[str]] = _FULL_CANDIDATE_REQUIRED_KEYS_V9 | frozenset({"version"})


@dataclasses.dataclass(frozen=True, kw_only=True)
class ValidatedCandidateInput:
    """Result of Stage 3 pure-contract candidate validation (typed object or raw mapping)."""

    form: Literal["typed", "full_mapping", "var_seqs"]
    version: int
    candidate: DiscreteCandidate | None = None
    var_seqs: Mapping[str, str] = dataclasses.field(default_factory=dict)
    state_chain_seqs: Mapping[str, Mapping[str, str]] | None = None
    ligand_digests: Mapping[str, Mapping[str, str]] | None = None
    alphabet_digest: str | None = None
    seq_digest: str | None = None


def validate_candidate_version_contract(
    cand_raw: Any,
    *,
    field_prefix: str = "inputs.candidate",
    phase: str = "config.version",
    error_code: ErrorCode = ErrorCode.CONFIG,
) -> int:
    """Validate candidate ``version`` consistently across ``DiscreteCandidate`` and raw mappings.

    Enforces strict non-bool ``int == SCHEMA_VERSION`` (rejecting ``True``, ``1.0``, ``"1"``, etc.).
    Returns ``SCHEMA_VERSION`` when ``cand_raw`` is ``None``, a mapping without ``"version"``,
    or a non-mapping/non-candidate value (whose structural rejection belongs to Stage 3e).
    """
    if cand_raw is None:
        return SCHEMA_VERSION
    if isinstance(cand_raw, DiscreteCandidate):
        raw_ver = cand_raw.version
    elif isinstance(cand_raw, Mapping) and "version" in cand_raw:
        raw_ver = cand_raw["version"]
    else:
        return SCHEMA_VERSION
    if not _is_strict_int(raw_ver) or raw_ver != SCHEMA_VERSION:
        raise HallucinationLabError(
            Diagnostic(
                code=error_code,
                phase=phase,
                field=f"{field_prefix}.version",
                impact="Unsupported or malformed candidate schema version.",
                message=f"Unsupported candidate schema version; expected integer {SCHEMA_VERSION}.",
            )
        )
    return raw_ver


def validate_candidate_input_contract(
    cand_raw: Any,
    *,
    field_prefix: str = "inputs.candidate",
    phase_version: str = "config.version",
    phase_schema: str = "config.candidate",
    error_code: ErrorCode = ErrorCode.CONFIG,
    require_version_key: bool = False,
    require_full_record: bool = False,
) -> ValidatedCandidateInput | None:
    """Single shared pure-contract validator for ``DiscreteCandidate`` objects and raw mappings.

    Enforces identical version and deterministic alphabetical multi-field validation order
    (``alphabet_digest`` < ``ligand_digests`` < ``seq_digest`` < ``state_chain_seqs`` < ``var_seqs``)
    across typed and mapping inputs, including post-init mutated ``DiscreteCandidate`` objects.
    Does NOT perform cryptographic ``seq_digest`` comparison (reserved for Stage 4 INTEGRITY).
    """
    if cand_raw is None:
        return None

    def _err(field: str, message: str, *, phase: str = phase_schema) -> HallucinationLabError:
        return HallucinationLabError(
            Diagnostic(
                code=error_code,
                phase=phase,
                field=field,
                impact="Candidate input violates contract schema or declared types.",
                message=message,
            )
        )

    def _val_str_map(raw: Any, field: str) -> dict[str, str]:
        if not isinstance(raw, Mapping):
            raise _err(field, f"Candidate field {field} must be a string-to-string mapping.")
        out: dict[str, str] = {}
        for k, v in raw.items():
            if not _is_plain_str(k) or not _is_plain_str(v):
                raise _err(field, f"Candidate field {field} must map string keys to string values.")
            out[k] = v
        return out

    def _val_nested_str_map(raw: Any, field: str) -> dict[str, dict[str, str]]:
        if not isinstance(raw, Mapping):
            raise _err(field, f"Candidate field {field} must be a nested state-to-chain string mapping.")
        out: dict[str, dict[str, str]] = {}
        for s_id, inner in raw.items():
            if not _is_plain_str(s_id) or not isinstance(inner, Mapping):
                raise _err(field, f"Candidate field {field} must map string state_id to chain string mapping.")
            inner_out: dict[str, str] = {}
            for c_id, val in inner.items():
                if not _is_plain_str(c_id) or not _is_plain_str(val):
                    raise _err(field, f"Candidate field {field} inner entries must map string chain_id to string value.")
                inner_out[c_id] = val
            out[s_id] = inner_out
        return out

    if isinstance(cand_raw, DiscreteCandidate):
        cand_ver = validate_candidate_version_contract(
            cand_raw,
            field_prefix=field_prefix,
            phase=phase_version,
            error_code=error_code,
        )
        # Strict alphabetical multi-field order matching mapping path
        alpha_dig = cand_raw.alphabet_digest
        if not _is_nonempty_plain_str(alpha_dig):
            raise _err(f"{field_prefix}.alphabet_digest", "Candidate alphabet_digest must be a non-empty string.")
        ligand_digests = _val_nested_str_map(cand_raw.ligand_digests, f"{field_prefix}.ligand_digests")
        seq_dig = cand_raw.seq_digest
        if not _is_nonempty_plain_str(seq_dig):
            raise _err(f"{field_prefix}.seq_digest", "Candidate seq_digest must be a non-empty string.")
        state_chain_seqs = _val_nested_str_map(cand_raw.state_chain_seqs, f"{field_prefix}.state_chain_seqs")
        var_seqs = _val_str_map(cand_raw.var_seqs, f"{field_prefix}.var_seqs")
        return ValidatedCandidateInput(
            form="typed",
            version=cand_ver,
            candidate=cand_raw,
            var_seqs=var_seqs,
            state_chain_seqs=state_chain_seqs,
            ligand_digests=ligand_digests,
            alphabet_digest=alpha_dig,
            seq_digest=seq_dig,
        )

    if not isinstance(cand_raw, Mapping):
        raise _err(field_prefix, "Candidate must be a DiscreteCandidate or mapping containing 'var_seqs'.")
    if any(not _is_plain_str(k) for k in cand_raw.keys()):
        raise _err(field_prefix, "Candidate mapping keys must be strings.")

    if require_version_key and "version" not in cand_raw:
        raise _err(
            f"{field_prefix}.version",
            f"Candidate record missing required version ({SCHEMA_VERSION}).",
            phase=phase_version,
        )
    cand_ver = validate_candidate_version_contract(
        cand_raw,
        field_prefix=field_prefix,
        phase=phase_version,
        error_code=error_code,
    )
    keys = frozenset(cand_raw.keys())
    if not keys.issubset(_FULL_CANDIDATE_ALLOWED_KEYS_V9):
        raise _err(field_prefix, "Candidate mapping contains unsupported fields.")

    if not require_full_record and keys.issubset(_PURE_CANDIDATE_KEYS_V9):
        if "var_seqs" not in cand_raw:
            raise _err(field_prefix, "Candidate mapping must contain a 'var_seqs' table mapping var_id -> AA sequence.")
        var_seqs = _val_str_map(cand_raw["var_seqs"], f"{field_prefix}.var_seqs")
        return ValidatedCandidateInput(
            form="var_seqs",
            version=cand_ver,
            candidate=None,
            var_seqs=var_seqs,
        )

    if not _FULL_CANDIDATE_REQUIRED_KEYS_V9.issubset(keys):
        raise _err(field_prefix, "Full candidate record is missing required identity fields.")

    # Strict alphabetical multi-field order: alphabet_digest < ligand_digests < seq_digest < state_chain_seqs < var_seqs
    alpha_dig = cand_raw["alphabet_digest"]
    if not _is_nonempty_plain_str(alpha_dig):
        raise _err(f"{field_prefix}.alphabet_digest", "Candidate alphabet_digest must be a non-empty string.")
    ligand_digests = _val_nested_str_map(cand_raw["ligand_digests"], f"{field_prefix}.ligand_digests")
    seq_dig = cand_raw["seq_digest"]
    if not _is_nonempty_plain_str(seq_dig):
        raise _err(f"{field_prefix}.seq_digest", "Candidate seq_digest must be a non-empty string.")
    state_chain_seqs = _val_nested_str_map(cand_raw["state_chain_seqs"], f"{field_prefix}.state_chain_seqs")
    var_seqs = _val_str_map(cand_raw["var_seqs"], f"{field_prefix}.var_seqs")
    return ValidatedCandidateInput(
        form="full_mapping",
        version=cand_ver,
        candidate=None,
        var_seqs=var_seqs,
        state_chain_seqs=state_chain_seqs,
        ligand_digests=ligand_digests,
        alphabet_digest=alpha_dig,
        seq_digest=seq_dig,
    )


def reconstruct_hard_decision_strict(
    doc: Mapping[str, Any],
    *,
    field: str = "hard_decision",
    phase: str = "integrity",
) -> HardDecision:
    """Strictly reconstruct ``HardDecision`` from persisted JSON without lossy ``int()``/``str()`` casts."""
    def _err(sub_field: str, message: str) -> HallucinationLabError:
        return HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=sub_field,
                impact="Persisted HardDecision record is invalid or tampered.",
                message=message,
            )
        )

    if not isinstance(doc, Mapping):
        raise _err(field, f"{field} must be a JSON object.")

    ver = doc.get("version")
    if not _is_strict_int(ver) or ver != SCHEMA_VERSION:
        raise _err(f"{field}.version", f"Invalid {field}.version ({ver!r}); expected integer {SCHEMA_VERSION}.")

    step_idx = doc.get("step_index")
    if not _is_strict_int(step_idx) or step_idx < 0:
        raise _err(f"{field}.step_index", f"Invalid {field}.step_index ({step_idx!r}); expected non-negative integer.")

    raw_ids = doc.get("var_hard_aa_ids")
    if not isinstance(raw_ids, Mapping):
        raise _err(f"{field}.var_hard_aa_ids", f"{field}.var_hard_aa_ids must be a mapping.")
    parsed_ids: dict[str, tuple[int, ...]] = {}
    for k, v in raw_ids.items():
        if not _is_nonempty_plain_str(k):
            raise _err(f"{field}.var_hard_aa_ids", f"{field}.var_hard_aa_ids keys must be non-empty strings.")
        try:
            parsed_ids[k] = _validate_hard_aa_ids_sequence(v, var_id=k, allow_array_like=False)
        except ValueError as exc:
            raise _err(f"{field}.var_hard_aa_ids.{k}", f"Invalid integer sequence in {field}.var_hard_aa_ids.") from exc

    cand_raw = doc.get("discrete_candidate")
    validated_cand = validate_candidate_input_contract(
        cand_raw,
        field_prefix=f"{field}.discrete_candidate",
        phase_version=phase,
        phase_schema=phase,
        error_code=ErrorCode.INTEGRITY,
        require_version_key=True,
        require_full_record=True,
    )
    if validated_cand is None or validated_cand.form != "full_mapping":
        raise _err(f"{field}.discrete_candidate", f"{field}.discrete_candidate must be a full candidate mapping.")
    try:
        cand = DiscreteCandidate(
            version=validated_cand.version,
            var_seqs=validated_cand.var_seqs,
            state_chain_seqs=validated_cand.state_chain_seqs or {},
            ligand_digests=validated_cand.ligand_digests or {},
            alphabet_digest=validated_cand.alphabet_digest or "",
            seq_digest=validated_cand.seq_digest or "",
        )
        cand.verify_digest()
    except (TypeError, ValueError) as exc:
        raise _err(
            f"{field}.discrete_candidate",
            f"Invalid or tampered discrete_candidate in {field} ({type(exc).__name__}).",
        ) from exc

    proj_mode = doc.get("projection_mode")
    if not _is_plain_str(proj_mode) or proj_mode not in ("logits_argmax", "probs_argmax"):
        raise _err(f"{field}.projection_mode", f"Invalid {field}.projection_mode.")

    sched_dig = doc.get("schedule_digest")
    if not _is_nonempty_plain_str(sched_dig):
        raise _err(f"{field}.schedule_digest", f"{field}.schedule_digest must be a non-empty string.")
    rng_dig = doc.get("rng_key_digest")
    if not _is_nonempty_plain_str(rng_dig):
        raise _err(f"{field}.rng_key_digest", f"{field}.rng_key_digest must be a non-empty string.")
    dec_dig = doc.get("decision_digest")
    if not _is_nonempty_plain_str(dec_dig):
        raise _err(f"{field}.decision_digest", f"{field}.decision_digest must be a non-empty string.")

    try:
        hd = HardDecision(
            version=ver,
            step_index=step_idx,
            var_hard_aa_ids=parsed_ids,
            discrete_candidate=cand,
            projection_mode=proj_mode,  # type: ignore[arg-type]
            schedule_digest=sched_dig,
            rng_key_digest=rng_dig,
            decision_digest=dec_dig,
        )
        hd.verify_digest()
        return hd
    except (TypeError, ValueError) as exc:
        raise _err(field, f"Invalid or tampered HardDecision ({type(exc).__name__}).") from exc


def validate_compatibility_scalars_strict(
    compat: Any,
    *,
    field_prefix: str = "snapshot.compatibility",
    phase: str = "runtime.resume.compatibility",
) -> None:
    """Validate declared scalar/container types of a snapshot compatibility dictionary strictly.

    Must be called BEFORE ``canonical_typed_json_equal`` (which intentionally treats ``1 == 1.0``
    as legal JSON numeric equality for scientific fields and therefore must not replace declared
    integer-domain checks).
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(compat, Mapping):
        raise _err(field_prefix, "Compatibility metadata must be a mapping.", f"{field_prefix} must be a mapping.")

    for int_key in ("schema_version", "total_steps", "root_seed", "eval_seed"):
        val = compat.get(int_key)
        if not _is_strict_int(val):
            raise _err(
                f"{field_prefix}.{int_key}",
                "Declared integer compatibility field has non-integer type.",
                f"Compatibility field {int_key!r} must be an integer (not bool or float).",
            )
        if int_key == "schema_version" and val != SCHEMA_VERSION:
            raise _err(
                f"{field_prefix}.schema_version",
                "Unsupported compatibility schema_version.",
                f"Compatibility schema_version must equal {SCHEMA_VERSION}.",
            )
        if int_key == "total_steps" and val < 0:
            raise _err(
                f"{field_prefix}.total_steps",
                "Compatibility total_steps must be non-negative.",
                "Compatibility total_steps must be >= 0.",
            )

    for str_key in (
        "package_version",
        "code_digest",
        "config_digest",
        "problem_digest",
        "space_digest",
        "alphabet_digest",
        "precision_policy_digest",
        "eval_protocol_digest",
        "schedule_spec_digest",
    ):
        if not _is_nonempty_plain_str(compat.get(str_key)):
            raise _err(
                f"{field_prefix}.{str_key}",
                "Required compatibility identity field is missing or empty.",
                f"Missing or invalid required compatibility field {str_key!r}.",
            )

    env = compat.get("environment")
    if not isinstance(env, Mapping):
        raise _err(
            f"{field_prefix}.environment",
            "Compatibility metadata is missing required runtime environment block.",
            "Missing required environment identity block.",
        )
    if not isinstance(env.get("jax_enable_x64"), bool):
        raise _err(
            f"{field_prefix}.environment.jax_enable_x64",
            "Malformed boolean environment identity field.",
            "Compatibility environment.jax_enable_x64 must be bool.",
        )
    for ek in ("python_major_minor", "jax_version", "numpy_version", "device_platform"):
        if not _is_nonempty_plain_str(env.get(ek)):
            raise _err(
                f"{field_prefix}.environment.{ek}",
                "Required environment identity field is missing or empty.",
                f"Missing or invalid environment.{ek}.",
            )

    model = compat.get("model")
    if not isinstance(model, Mapping):
        raise _err(
            f"{field_prefix}.model",
            "Compatibility metadata is missing required model identity block.",
            "Missing required model identity block.",
        )
    for mk in ("backend", "model_digest", "weights_digest"):
        if not _is_nonempty_plain_str(model.get(mk)):
            raise _err(
                f"{field_prefix}.model.{mk}",
                "Model or weights identity is missing or empty.",
                f"Missing or invalid model.{mk}.",
            )
    m_name = model.get("model_name")
    if m_name is not None and not _is_plain_str(m_name):
        raise _err(
            f"{field_prefix}.model.model_name",
            "Compatibility model.model_name must be a string or null.",
            "Malformed model.model_name in compatibility metadata.",
        )
    if "msa_sampling" in model:
        m_msa = model.get("msa_sampling")
        if not _is_plain_str(m_msa) or m_msa not in VALID_MSA_SAMPLING_MODES:
            raise _err(
                f"{field_prefix}.model.msa_sampling",
                "Compatibility model.msa_sampling must be 'af3' or 'fixed'.",
                "Malformed model.msa_sampling in compatibility metadata.",
            )
    if "num_msa" in model:
        m_nmsa = model.get("num_msa")
        if not _is_strict_int(m_nmsa) or m_nmsa < 1:
            raise _err(
                f"{field_prefix}.model.num_msa",
                "Compatibility model.num_msa must be a positive integer.",
                "Malformed model.num_msa in compatibility metadata.",
            )
    if "msa_selection_digests" in model:
        m_seld = model.get("msa_selection_digests")
        if not isinstance(m_seld, Mapping) or any(
            not _is_nonempty_plain_str(sk)
            or (sv is not None and not _is_valid_sha256_hex_str(sv))
            for sk, sv in m_seld.items()
        ):
            raise _err(
                f"{field_prefix}.model.msa_selection_digests",
                "Compatibility model.msa_selection_digests must map state_id to sha256 hex or null.",
                "Malformed model.msa_selection_digests in compatibility metadata.",
            )
    if "effective_kernel_policy" in model:
        m_ekp = model.get("effective_kernel_policy")
        if m_ekp is not None:
            try:
                validate_canonical_json_mapping(
                    m_ekp,
                    field=f"{field_prefix}.model.effective_kernel_policy",
                )
            except (TypeError, ValueError) as exc:
                raise _err(
                    f"{field_prefix}.model.effective_kernel_policy",
                    "Compatibility model.effective_kernel_policy must be a finite canonical JSON mapping or null.",
                    f"Malformed model.effective_kernel_policy in compatibility metadata ({type(exc).__name__}).",
                ) from exc

    exts = compat.get("extensions")
    if not isinstance(exts, Mapping) or any(not _is_plain_str(k) for k in exts.keys()):
        raise _err(
            f"{field_prefix}.extensions",
            "Compatibility extensions block must be a string-keyed mapping.",
            "Malformed extensions block in compatibility metadata.",
        )


def validate_commit_index_entry_against_doc(
    entry: Mapping[str, Any],
    commit_doc: Mapping[str, Any],
    *,
    expected_seq: int,
    field_prefix: str,
    phase: str = "integrity",
) -> None:
    """Cross-check manifest ``artifacts.commits[seq]`` index fields against on-disk commit record.

    Shared by ``storage.verify_manifest_artifacts`` and ``reports._load_and_verify_full_history``.
    Preserves legal scientific ``int -> float`` equivalence for ``eval_score`` while rejecting
    ``bool``/non-finite/mismatched values and mismatched ``seq_digest`` or ``distogram_refs``.
    """
    def _err(field: str, message: str) -> HallucinationLabError:
        return HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Manifest commit index metadata disagrees with committed record on disk.",
                message=message,
            )
        )

    if not isinstance(entry, Mapping) or not isinstance(commit_doc, Mapping):
        raise _err(field_prefix, f"{field_prefix} and commit record must be mappings.")
    cseq = entry.get("commit_seq")
    if not _is_strict_int(cseq) or cseq != expected_seq:
        raise _err(f"{field_prefix}.commit_seq", f"{field_prefix}.commit_seq must equal {expected_seq}.")
    if "source_step" in entry:
        sstep = entry.get("source_step")
        if not _is_strict_int(sstep) or sstep != expected_seq:
            raise _err(f"{field_prefix}.source_step", f"{field_prefix}.source_step must equal {expected_seq}.")

    if "eval_score" in entry:
        idx_score = entry.get("eval_score")
        doc_score = commit_doc.get("eval_score")
        if not _is_strict_finite_real(idx_score):
            raise _err(f"{field_prefix}.eval_score", f"{field_prefix}.eval_score must be a finite real number.")
        if not _is_strict_finite_real(doc_score) or float(idx_score) != float(doc_score):
            raise _err(
                f"{field_prefix}.eval_score",
                f"Manifest commit index eval_score disagrees with committed record {expected_seq}.",
            )

    if "seq_digest" in entry:
        idx_seq = entry.get("seq_digest")
        cand_doc = commit_doc.get("candidate")
        doc_seq = cand_doc.get("seq_digest") if isinstance(cand_doc, Mapping) else None
        if not _is_valid_sha256_hex_str(idx_seq) or idx_seq != doc_seq:
            raise _err(
                f"{field_prefix}.seq_digest",
                f"Manifest commit index seq_digest disagrees with committed record {expected_seq}.",
            )

    if "distogram_refs" in entry:
        if not canonical_typed_json_equal(entry["distogram_refs"], commit_doc.get("distogram_refs")):
            raise _err(
                f"{field_prefix}.distogram_refs",
                f"Manifest commit index distogram_refs disagrees with committed record {expected_seq}.",
            )


def _max_schedule_int(val: Any) -> int:
    if isinstance(val, bool):
        return 0
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, Mapping):
        cands: list[int] = []
        for k in ("value", "start", "end", "min", "max"):
            v = val.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                cands.append(int(v))
        vals = val.get("values")
        if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
            for item in vals:
                if isinstance(item, (int, float)) and not isinstance(item, bool):
                    cands.append(int(item))
        return max(cands) if cands else 0
    return 0


def find_fast_cuda_config_incompatibility(effective_cfg: Mapping[str, Any] | None) -> str | None:
    """Return an explicit fallback reason when a resolved config cannot run on native CUDA.

    Pure-host deterministic check shared by preflight check, adapter construction, and
    no-weights resume probe so effective_kernel_policy and resume compatibility always
    reflect the true backend without faking unsupported semantics.
    """
    if not isinstance(effective_cfg, Mapping):
        return None
    model_cfg = effective_cfg.get("model") if isinstance(effective_cfg.get("model"), Mapping) else {}
    num_msa = int(model_cfg.get("num_msa", 1024))
    msa_sampling = str(model_cfg.get("msa_sampling", "af3"))
    if num_msa > 1024:
        return f"num_msa_{num_msa}_exceeds_fast_cuda_cap_1024"

    run_cfg = effective_cfg.get("run") if isinstance(effective_cfg.get("run"), Mapping) else {}
    if bool(run_cfg.get("return_aux_embeddings", False)):
        return "return_aux_embeddings_unsupported_by_fast_cuda"

    max_any_recycles = 0
    eval_cfg = effective_cfg.get("eval") if isinstance(effective_cfg.get("eval"), Mapping) else {}
    if eval_cfg:
        max_any_recycles = max(max_any_recycles, _max_schedule_int(eval_cfg.get("recycle_count", 0)))

    sched_cfg = effective_cfg.get("schedule") if isinstance(effective_cfg.get("schedule"), Mapping) else {}
    if sched_cfg:
        top_rec = _max_schedule_int(sched_cfg.get("recycle_count", 0))
        top_rgm = str(sched_cfg.get("recycle_grad_mode", "last_only"))
        if top_rec > 0 and top_rgm != "last_only":
            return "recycle_grad_mode_full_with_recycles_unsupported_by_fast_cuda"
        max_any_recycles = max(max_any_recycles, top_rec)
        phases = sched_cfg.get("phases")
        if isinstance(phases, Sequence) and not isinstance(phases, (str, bytes)):
            for ph in phases:
                if not isinstance(ph, Mapping):
                    continue
                ph_rec = _max_schedule_int(ph.get("recycle_count", top_rec))
                ph_rgm = str(ph.get("recycle_grad_mode", top_rgm))
                if ph_rec > 0 and ph_rgm != "last_only":
                    return "recycle_grad_mode_full_with_recycles_unsupported_by_fast_cuda"
                max_any_recycles = max(max_any_recycles, ph_rec)

    if max_any_recycles > 0 and msa_sampling == "af3" and num_msa > 1:
        return "af3_random_msa_multirecycle_unsupported_by_fast_cuda"
    return None


def build_execution_backend_preview(effective_cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Summarize requested implementation, MSA strategy support, and planned runtime backend."""
    model_cfg = (
        effective_cfg.get("model")
        if isinstance(effective_cfg, Mapping) and isinstance(effective_cfg.get("model"), Mapping)
        else {}
    )
    impl = str(model_cfg.get("implementation", DEFAULT_IMPLEMENTATION))
    cgp = model_cfg.get("cuda_grad_precision")
    msa_sampling = str(model_cfg.get("msa_sampling", "af3"))
    num_msa = int(model_cfg.get("num_msa", 1024))

    max_any_recycles = 0
    if isinstance(effective_cfg, Mapping):
        eval_cfg = effective_cfg.get("eval")
        if isinstance(eval_cfg, Mapping):
            max_any_recycles = max(max_any_recycles, _max_schedule_int(eval_cfg.get("recycle_count", 0)))
        sched_cfg = effective_cfg.get("schedule")
        if isinstance(sched_cfg, Mapping):
            top_rec = _max_schedule_int(sched_cfg.get("recycle_count", 0))
            max_any_recycles = max(max_any_recycles, top_rec)
            phases = sched_cfg.get("phases")
            if isinstance(phases, Sequence) and not isinstance(phases, (str, bytes)):
                for ph in phases:
                    if isinstance(ph, Mapping):
                        max_any_recycles = max(max_any_recycles, _max_schedule_int(ph.get("recycle_count", top_rec)))

    if impl in CUDA_IMPLEMENTATIONS:
        incompat = find_fast_cuda_config_incompatibility(effective_cfg)
        planned_backend = "jax_fallback" if incompat is not None else "sbp_cuda_r10"
        supported_msa = ["fixed"] if (max_any_recycles > 0 and num_msa > 1) else ["af3", "fixed"]
    else:
        incompat = None
        planned_backend = "jax"
        supported_msa = ["af3", "fixed"]

    return {
        "requested_implementation": impl,
        "requested_cuda_grad_precision": cgp if impl in CUDA_IMPLEMENTATIONS else None,
        "msa_sampling": msa_sampling,
        "num_msa": num_msa,
        "supported_msa_sampling_for_backend": supported_msa,
        "planned_backend": planned_backend,
        "config_fallback_reason": incompat,
    }
