"""Shared types and value objects. Importing them never initializes a device."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field as dc_field
from enum import Enum
from functools import cached_property
from types import MappingProxyType
from typing import Any, Literal, Protocol, get_args

SCHEMA_VERSION = 1
VarId = str
StateId = str
ChainId = str


class ArrayLike(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> Any: ...


FloatArray = ArrayLike
BoolArray = ArrayLike
AtomicFeatureMode = Literal["dynamic_argmax", "fixed_x"]
SeqRepMode = Literal["logits", "soft", "hard"]
BiasPlacement = Literal["pre_temp", "post_temp"]
DiscreteProjectionMode = Literal["logits_argmax", "probs_argmax"]
SteBackend = Literal["softmax", "identity", "none"]
SeqChannelSource = Literal["pseudo", "soft", "pssm", "hard_ste", "hard_stop"]
EvalDirection = Literal["minimize", "maximize"]
EvalRngPolicy = Literal["fixed", "per_step"]
MultistateVjpMode = Literal["auto", "joint", "two_pass"]
FloatDtypeName = Literal["float32", "float64", "bfloat16"]
ComputeBackend = Literal["native", "cached", "cached_remat"]
PrecisionTier = Literal["native", "balanced", "fast"]
Implementation = Literal["native", "balanced_jax", "balanced_cuda", "fast"]
CudaGradPrecision = Literal["bf16", "tf32", "fp32"]
ExecutionMode = Literal["auto", "speed", "memory"]
VALID_MSA_SAMPLING_MODES = frozenset({"af3", "fixed"})
VALID_COMPUTE_BACKENDS = frozenset(get_args(ComputeBackend))
VALID_PRECISION_TIERS = frozenset(get_args(PrecisionTier))
VALID_IMPLEMENTATIONS = frozenset(get_args(Implementation))
VALID_CUDA_GRAD_PRECISIONS = frozenset(get_args(CudaGradPrecision))
VALID_EXECUTION_MODES = frozenset(get_args(ExecutionMode))
ACCELERATED_COMPUTE_BACKENDS = VALID_COMPUTE_BACKENDS - {"native"}
CUDA_IMPLEMENTATIONS = frozenset({"balanced_cuda", "fast"})
DEFAULT_PRECISION_TIER: PrecisionTier = "balanced"
DEFAULT_IMPLEMENTATION: Implementation = "balanced_cuda"


class ErrorCode(str, Enum):
    CONFIG = "CONFIG"
    CONTRACT = "CONTRACT"
    INTEGRITY = "INTEGRITY"
    EXECUTION = "EXECUTION"
    INTERNAL = "INTERNAL"


class RunStatus(str, Enum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    STOPPED = "STOPPED"
    INTERRUPTED = "INTERRUPTED"
    FAILED = "FAILED"


@dataclass(frozen=True, kw_only=True)
class Diagnostic:
    code: ErrorCode
    phase: str
    field: str | None = None
    impact: str = ""
    message: str = ""
    related_ids: Mapping[str, str] = dc_field(default_factory=dict)


class HallucinationLabError(Exception):
    def __init__(self, diagnostic: Diagnostic):
        self.diagnostic = diagnostic
        super().__init__(f"[{diagnostic.code.value}] ({diagnostic.phase}) {diagnostic.message}")


def make_error(
    code: ErrorCode,
    phase: str,
    field: str | None,
    message: str,
    *,
    impact: str = "",
    related_ids: Mapping[str, str] | None = None,
) -> HallucinationLabError:
    return HallucinationLabError(Diagnostic(
        code=code, phase=phase, field=field, message=message,
        impact=impact, related_ids=related_ids or {},
    ))


def validate_path_value(value: Any) -> tuple[str | None, str | None]:
    try:
        raw = os.fspath(value)
        if not isinstance(raw, str):
            return None, "type"
        if not raw.strip():
            return None, "empty"
        if "\0" in raw:
            return None, "nul"
        os.fsencode(raw)
    except UnicodeEncodeError:
        return None, "encoding"
    except (TypeError, ValueError):
        return None, "type"
    return raw, None


def _copy_json(value: Any, *, frozen: bool) -> Any:
    """Copy extension metadata without silently converting keys or non-finite numbers."""
    if isinstance(value, Mapping):
        if any(type(k) is not str for k in value):
            raise TypeError("JSON keys must be plain strings.")
        data = {k: _copy_json(v, frozen=frozen) for k, v in value.items()}
        return MappingProxyType(data) if frozen else data
    if isinstance(value, (list, tuple)):
        items = (_copy_json(v, frozen=frozen) for v in value)
        return tuple(items) if frozen else list(items)
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite.")
        return value
    raise TypeError(f"{type(value).__name__} is not a JSON value.")


def freeze_json_value(value: Any) -> Any:
    try:
        return _copy_json(value, frozen=True)
    except RecursionError as exc:
        raise ValueError("Cyclic or excessively nested JSON.") from exc


def thaw_json_value(value: Any) -> Any:
    try:
        return _copy_json(value, frozen=False)
    except RecursionError as exc:
        raise ValueError("Cyclic or excessively nested JSON.") from exc


def validate_canonical_json_mapping(mapping: Any, *, field: str = "params") -> dict:
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{field} must be a mapping.")
    return thaw_json_value(mapping)


def canonical_typed_json_equal(left: Any, right: Any) -> bool:
    """Treat 1 and 1.0 as JSON numbers, but distinguish them from true."""
    def equal(a, b):
        if isinstance(a, dict):
            return isinstance(b, dict) and a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return isinstance(b, list) and len(a) == len(b) and all(map(equal, a, b))
        return isinstance(a, bool) == isinstance(b, bool) and a == b

    try:
        return equal(thaw_json_value(left), thaw_json_value(right))
    except (TypeError, ValueError):
        return False


def sha256_canonical_json(payload: Any) -> str:
    raw = json.dumps(thaw_json_value(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True, kw_only=True)
class PrecisionPolicy:
    """The tier and tensor dtypes form part of the backend's cache key."""

    tier: PrecisionTier = "native"
    param_dtype: FloatDtypeName = "float32"
    model_weights_storage_dtype: Literal["native_mixed_bf16_fp32", "float32", "float64"] = "native_mixed_bf16_fp32"
    model_compute_dtype: FloatDtypeName = "bfloat16"
    output_dtype: FloatDtypeName = "float32"
    loss_dtype: FloatDtypeName = "float32"
    matmul_precision: Literal["default", "highest"] = "default"
    flash_attention_implementation: Literal["triton", "xla"] = "triton"
    use_glu_kernel: bool = True
    index_dtype: Literal["int32"] = "int32"
    mask_dtype: Literal["bool"] = "bool"
    version: int = SCHEMA_VERSION

    def __post_init__(self):
        if self.tier not in VALID_PRECISION_TIERS:
            raise ValueError(f"Unsupported precision tier {self.tier!r}.")
        if self.tier != "native" and self.model_compute_dtype != "bfloat16":
            raise ValueError(f"{self.tier} requires bfloat16 model compute.")
        if self.model_compute_dtype == "float32" and self.model_weights_storage_dtype == "native_mixed_bf16_fp32":
            raise ValueError("float32 compute requires explicit model weight upcasting.")
        if self.model_compute_dtype == "bfloat16" and self.model_weights_storage_dtype == "float64":
            raise ValueError("bfloat16 model compute cannot use float64 weights.")

    @cached_property
    def policy_digest(self) -> str:
        # This key also participates in evaluation seed derivation.
        values = asdict(self)
        if self.tier == "native":
            del values["tier"]
        return sha256_canonical_json(values)

    @classmethod
    def native_af3(cls, **kwargs) -> PrecisionPolicy:
        return cls(tier="native", **kwargs)

    @classmethod
    def balanced_af3(cls, **kwargs) -> PrecisionPolicy:
        return cls(tier="balanced", **kwargs)

    @classmethod
    def fp32_verification(cls) -> PrecisionPolicy:
        return cls(model_weights_storage_dtype="float32", model_compute_dtype="float32",
                   matmul_precision="highest", flash_attention_implementation="xla", use_glu_kernel=False)


@dataclass(frozen=True, kw_only=True)
class DiscreteCandidate:
    var_seqs: Mapping[VarId, str]
    state_chain_seqs: Mapping[StateId, Mapping[ChainId, str]]
    ligand_digests: Mapping[StateId, Mapping[ChainId, str]]
    alphabet_digest: str
    version: int = SCHEMA_VERSION

    def __post_init__(self):
        for name in ("var_seqs", "state_chain_seqs", "ligand_digests"):
            object.__setattr__(self, name, freeze_json_value(getattr(self, name)))

    @property
    def sequence_key(self):
        """Within one run, the variable sequences identify a candidate."""
        return tuple(sorted(self.var_seqs.items()))


@dataclass(frozen=True, kw_only=True)
class HardDecision:
    step_index: int
    var_hard_aa_ids: Mapping[VarId, tuple[int, ...]]
    discrete_candidate: DiscreteCandidate
    projection_mode: DiscreteProjectionMode


@dataclass(frozen=True, kw_only=True)
class SeqRepresentationParams:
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

    def __post_init__(self):
        for name, choices in (
            ("mode", SeqRepMode), ("bias_placement", BiasPlacement),
            ("discrete_projection_mode", DiscreteProjectionMode), ("ste_backend", SteBackend),
            ("token_seq_source", SeqChannelSource), ("msa_query_source", SeqChannelSource),
            ("profile_source", SeqChannelSource),
        ):
            if getattr(self, name) not in get_args(choices):
                raise ValueError(f"Unsupported {name} {getattr(self, name)!r}.")
        for name in ("logits_mask_zero", "msa_query_grad", "profile_grad"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean.")
        for name in ("alpha", "temperature", "soft_weight", "hard_weight"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
        if min(self.alpha, self.temperature) <= 0:
            raise ValueError("alpha and temperature must be positive.")
        if not (0 <= self.soft_weight <= 1 and 0 <= self.hard_weight <= 1):
            raise ValueError("soft_weight and hard_weight must be in [0, 1].")
        implied = "hard" if self.hard_weight > 0 else "soft" if self.soft_weight == 1 else "logits"
        if self.mode != implied:
            raise ValueError(f"soft_weight and hard_weight imply mode={implied!r}.")

    @classmethod
    def pure_hard_eval(cls, *, alpha: float = 1.0, **kwargs) -> SeqRepresentationParams:
        """All evaluation channels must depend only on the discrete decision."""
        return cls(
            mode="hard", alpha=alpha, hard_weight=1.0, ste_backend="none",
            token_seq_source="hard_stop", msa_query_source="hard_stop", profile_source="hard_stop",
            msa_query_grad=False, profile_grad=False, **kwargs,
        )


@dataclass(frozen=True, kw_only=True)
class EvalProtocol:
    atomic_feature_mode: AtomicFeatureMode
    recycle_count: int
    eval_rng_policy: EvalRngPolicy
    eval_direction: EvalDirection
    precision_policy: PrecisionPolicy
    loss_id: str
    loss_version: str
    loss_params: Mapping[str, Any] = dc_field(default_factory=dict)
    comparability_scope: str = "default"
    version: int = SCHEMA_VERSION

    def __post_init__(self):
        object.__setattr__(self, "loss_params", freeze_json_value(self.loss_params))

    @cached_property
    def eval_protocol_digest(self) -> str:
        """Part of the evaluation PRNG input, including the hard-channel rule."""
        return sha256_canonical_json({
            "version": self.version,
            "atomic_feature_mode": self.atomic_feature_mode,
            "recycle_count": self.recycle_count,
            "eval_rng_policy": self.eval_rng_policy,
            "eval_direction": self.eval_direction,
            "precision_policy_digest": self.precision_policy.policy_digest,
            "loss_id": self.loss_id,
            "loss_version": self.loss_version,
            "loss_params": self.loss_params,
            "comparability_scope": self.comparability_scope,
            "hard_eval_channels": "all_hard_stop",
        })

    def pure_hard_rep_params(self) -> SeqRepresentationParams:
        return SeqRepresentationParams.pure_hard_eval()


@dataclass(frozen=True, kw_only=True)
class CandidateEval:
    commit_seq: int
    source_step: int
    candidate: DiscreteCandidate
    eval_score: float
    eval_terms: Mapping[str, float]
    eval_direction: EvalDirection
    distogram_refs: Mapping[StateId, Any] = dc_field(default_factory=dict)
    cache_hit: bool = False

    def __post_init__(self):
        if self.eval_direction not in get_args(EvalDirection):
            raise ValueError(f"Invalid evaluation direction {self.eval_direction!r}.")
        if not math.isfinite(self.eval_score) or not all(map(math.isfinite, self.eval_terms.values())):
            raise ValueError("Evaluation score and terms must be finite.")
