"""Shared pure-stdlib contract primitives, enums, diagnostics, and foundation records.

Bottom layer of the contracts dependency DAG: imports only the Python standard library.
"""

from __future__ import annotations

import dataclasses
from enum import Enum
import hashlib
import json
import math
import os
import re
from types import MappingProxyType
from typing import Any, Final, Literal, Mapping, Protocol, Sequence, TypeAlias, get_args, runtime_checkable


# ---------------------------------------------------------------------------
# Fundamental aliases, array Protocol, and canonical JSON helpers
# ---------------------------------------------------------------------------

SCHEMA_VERSION: Final[int] = 1
VarId: TypeAlias = str
StateId: TypeAlias = str
ChainId: TypeAlias = str


@runtime_checkable
class ArrayLike(Protocol):
    """Lightweight backend-agnostic array Protocol."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> Any: ...


FloatArray: TypeAlias = ArrayLike
BoolArray: TypeAlias = ArrayLike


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
    cycles cleanly. Exception messages are static and type-level (without echoing raw keys or values).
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

    Shared authoritative validator for ``contracts/models.py`` metadata records and ``engine/loss.py`` /
    ``engine/optimizer.py`` host validators. Accepts nested ``MappingProxyType`` and ``tuple``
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


# ---------------------------------------------------------------------------
# Scalar, sequence, scope, and digest validation primitives
# ---------------------------------------------------------------------------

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


_MANIFEST_SHA256_HEX_CHARS: Final[frozenset[str]] = frozenset("0123456789abcdef")


def _is_valid_sha256_hex_str(value: Any) -> bool:
    return (
        isinstance(value, str)
        and not isinstance(value, Enum)
        and len(value) == 64
        and all(ch in _MANIFEST_SHA256_HEX_CHARS for ch in value)
    )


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
    """Recognize ONLY the 4 known ``results/tracker.py`` production coverage markers (non-allowlist).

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
# Enums, shared Literals, errors, and diagnostics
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


TERMINAL_RUN_STATUSES: Final[frozenset[RunStatus]] = frozenset({
    RunStatus.COMPLETED,
    RunStatus.STOPPED,
    RunStatus.INTERRUPTED,
    RunStatus.FAILED,
})
AtomicFeatureMode: TypeAlias = Literal["dynamic_argmax", "fixed_x"]
SeqRepMode: TypeAlias = Literal["logits", "soft", "hard"]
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
_DEFAULT_IMPLEMENTATION_BY_TIER: Final[Mapping[PrecisionTier, Implementation]] = MappingProxyType({
    "native": "native",
    "balanced": "balanced_cuda",
    "fast": "fast",
})
DEFAULT_IMPLEMENTATION: Final[Implementation] = _DEFAULT_IMPLEMENTATION_BY_TIER[
    DEFAULT_PRECISION_TIER
]

# Explicit precision switch for the differentiable / last-recycle CUDA runtime trunk pass
# (libhl_af3_grad_r10.so). Controls both forward and backward precision of that CUDA
# pass (not backward-only). Valid only for CUDA implementations ('balanced_cuda', 'fast');
# None selects 'tf32' on balanced_cuda and 'bf16' on advanced fast.
CudaGradPrecision: TypeAlias = Literal["bf16", "tf32", "fp32"]
VALID_CUDA_GRAD_PRECISIONS: Final[frozenset[str]] = frozenset({"bf16", "tf32", "fp32"})
ExecutionMode: TypeAlias = Literal["auto", "speed", "memory"]
VALID_EXECUTION_MODES: Final[frozenset[str]] = frozenset({"auto", "speed", "memory"})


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

def _contract_error(phase: str, field: str, impact: str, message: str) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(code=ErrorCode.CONTRACT, phase=phase, field=field, impact=impact, message=message)
    )


# ---------------------------------------------------------------------------
# Shared foundation record types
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
        for name, choices in (
            ("mode", SeqRepMode),
            ("bias_placement", BiasPlacement),
            ("discrete_projection_mode", DiscreteProjectionMode),
            ("ste_backend", SteBackend),
            ("token_seq_source", SeqChannelSource),
            ("msa_query_source", SeqChannelSource),
            ("profile_source", SeqChannelSource),
        ):
            value = getattr(self, name)
            if not _is_plain_str(value) or value not in get_args(choices):
                raise ValueError(f"Unsupported {name}: {value!r}.")
        for name in ("logits_mask_zero", "msa_query_grad", "profile_grad"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")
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
