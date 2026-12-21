"""Resolve precision and execution options on the host, before importing JAX."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import Any, Final

from .base import (
    CUDA_IMPLEMENTATIONS, DEFAULT_IMPLEMENTATION, DEFAULT_PRECISION_TIER,
    VALID_COMPUTE_BACKENDS, VALID_CUDA_GRAD_PRECISIONS, VALID_EXECUTION_MODES,
    ComputeBackend, CudaGradPrecision, ExecutionMode, Implementation,
    MultistateVjpMode, PrecisionPolicy, PrecisionTier, StateId, sha256_canonical_json,
)

DEFAULT_CUDA_GRAD_PRECISION: CudaGradPrecision = "tf32"
_DEFAULT_IMPLEMENTATION = {"native": "native", "balanced": DEFAULT_IMPLEMENTATION, "fast": "fast"}
_TIER = {impl: tier for tier, impl in _DEFAULT_IMPLEMENTATION.items()}
_TIER["balanced_jax"] = "balanced"


def default_implementation_for_tier(tier: PrecisionTier) -> Implementation:
    if not isinstance(tier, str) or tier not in _DEFAULT_IMPLEMENTATION:
        raise ValueError(f"Unsupported precision_tier={tier!r}.")
    return _DEFAULT_IMPLEMENTATION[tier]


def tier_for_implementation(implementation: Implementation) -> PrecisionTier:
    if not isinstance(implementation, str) or implementation not in _TIER:
        raise ValueError(f"Unsupported implementation={implementation!r}.")
    return _TIER[implementation]


def resolve_tier_and_implementation(
    *, precision_tier: PrecisionTier | None = None, implementation: Implementation | None = None
) -> tuple[PrecisionTier, Implementation]:
    if implementation is None:
        tier = DEFAULT_PRECISION_TIER if precision_tier is None else precision_tier
        return tier, default_implementation_for_tier(tier)
    tier = tier_for_implementation(implementation)
    if precision_tier is not None and precision_tier != tier:
        raise ValueError(f"Conflicting precision_tier={precision_tier!r} and implementation={implementation!r}.")
    return tier, implementation


def default_cuda_grad_precision_for_implementation(
    implementation: Implementation | None,
) -> CudaGradPrecision | None:
    return {"balanced_cuda": DEFAULT_CUDA_GRAD_PRECISION, "fast": "bf16"}.get(implementation)


def normalize_cuda_grad_precision(
    raw: Any, *, implementation: Implementation | None = None, strict_lower: bool = False
) -> CudaGradPrecision | None:
    if raw is None:
        return None
    value = raw if strict_lower else getattr(raw, "name", raw)
    if isinstance(value, str) and not strict_lower:
        value = value.strip().lower()
    if not isinstance(value, str) or value not in VALID_CUDA_GRAD_PRECISIONS:
        raise ValueError(f"Unsupported cuda_grad_precision={raw!r}.")
    if implementation is not None and implementation not in CUDA_IMPLEMENTATIONS:
        raise ValueError(f"cuda_grad_precision cannot be set for implementation={implementation!r}.")
    return value


def resolve_adapter_cuda_grad_precision(
    adapter: Any, *, implementation: Implementation | None = None
) -> CudaGradPrecision | None:
    """Compare the adapter's declared precision with the actual kernel setting."""
    policy = getattr(adapter, "effective_kernel_policy", {})
    if callable(policy):
        policy = policy()
    execution = policy.get("execution", {}) if isinstance(policy, Mapping) else {}
    backend = policy.get("compute_backend", {}) if isinstance(policy, Mapping) else {}
    tier = getattr(adapter, "precision_tier", None) or getattr(getattr(adapter, "precision_policy", None), "tier", None)
    impl = implementation or getattr(adapter, "implementation", None) or execution.get("implementation")
    if impl is None and tier is not None:
        impl = default_implementation_for_tier(tier)
    explicit = getattr(adapter, "cuda_grad_precision", None)
    if impl is not None and impl not in CUDA_IMPLEMENTATIONS:
        return normalize_cuda_grad_precision(explicit, implementation=impl)
    options = (
        explicit, backend.get("cuda_grad_precision"), execution.get("actual_cuda_grad_precision"),
        getattr(getattr(adapter, "_fast_cuda_runtime", None), "grad_precision", None),
        getattr(getattr(adapter, "_cuda_profile", None), "grad_precision", None),
    )
    settings = {normalize_cuda_grad_precision(v) for v in options if v is not None}
    if len(settings) > 1:
        raise ValueError("Adapter and kernel disagree on cuda_grad_precision.")
    return settings.pop() if settings else default_cuda_grad_precision_for_implementation(impl)


def resolve_default_precision_tier(
    *, explicit_precision_tier: bool, explicit_implementation: bool,
    explicit_cuda_grad_precision: bool, explicit_compute_backend: ComputeBackend | None,
) -> PrecisionTier:
    """An explicit low-level backend on its own selects native precision."""
    if explicit_compute_backend is not None and not (
        explicit_precision_tier or explicit_implementation or explicit_cuda_grad_precision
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
    vjp_mode: MultistateVjpMode = "auto",
) -> dict[str, Any]:
    """Resolve the execution plan once for both preview and backend creation."""
    if precision_tier is None and implementation is None:
        precision_tier = resolve_default_precision_tier(
            explicit_precision_tier=explicit_precision_tier,
            explicit_implementation=explicit_implementation,
            explicit_cuda_grad_precision=cuda_grad_precision is not None,
            explicit_compute_backend=explicit_compute_backend,
        )
    tier, impl = resolve_tier_and_implementation(precision_tier=precision_tier, implementation=implementation)
    grad = normalize_cuda_grad_precision(cuda_grad_precision, implementation=impl)
    if execution_mode not in VALID_EXECUTION_MODES:
        raise ValueError(f"Unsupported execution_mode={execution_mode!r}.")
    if explicit_compute_backend is not None and explicit_compute_backend not in VALID_COMPUTE_BACKENDS:
        raise ValueError(f"Unsupported compute_backend={explicit_compute_backend!r}.")
    if vjp_mode not in ("auto", "joint", "two_pass"):
        raise ValueError(f"Unsupported vjp_mode={vjp_mode!r}.")
    if tier == "native":
        backend = explicit_compute_backend or "native"
        if backend != "native" and (explicit_precision_tier or explicit_implementation or execution_mode != "auto"):
            raise ValueError(f"Explicit native options conflict with compute_backend={backend!r}.")
    else:
        backend = explicit_compute_backend or "cached_remat"
        if backend == "native":
            raise ValueError(f"precision_tier={tier!r} cannot use compute_backend='native'.")
        if backend == "cached" and (execution_mode != "auto" or impl in CUDA_IMPLEMENTATIONS):
            raise ValueError(f"{impl} with execution_mode={execution_mode!r} requires compute_backend='cached_remat'.")
        if vjp_mode == "auto":
            if execution_mode == "speed":
                vjp_mode = "joint"
            elif num_states is not None:
                threshold = 2 if execution_mode == "memory" else 3
                vjp_mode = "two_pass" if num_states >= threshold else "joint"

    return {
        "precision_tier": tier,
        "implementation": impl,
        "execution_mode": execution_mode,
        "effective_compute_backend": backend,
        "effective_cuda_grad_precision": grad or default_cuda_grad_precision_for_implementation(impl),
        "remat_msa_stack": backend == "cached_remat",
        "remat_template": backend == "cached_remat",
        "effective_vjp_mode": vjp_mode,
        "accelerate_ref_conformers": backend != "native",
        "native_mode_compute_invariant": backend == "native",
    }


DETERMINISTIC_XLA_FLAGS = (
    "--xla_allow_excess_precision=false",
    "--xla_gpu_autotune_level=0",
    "--xla_gpu_deterministic_ops=true",
    "--xla_gpu_enable_triton_gemm=false",
)


def configure_deterministic_xla_flags() -> None:
    """Fill in missing flags before JAX loads, respecting explicit overrides."""
    if "jax" in sys.modules:
        return
    current = os.environ.get("XLA_FLAGS", "").strip()
    keys = {flag.partition("=")[0] for flag in current.split()}
    missing = [flag for flag in DETERMINISTIC_XLA_FLAGS if flag.partition("=")[0] not in keys]
    if missing:
        os.environ["XLA_FLAGS"] = " ".join([current, *missing]).strip()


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


def find_af3_precision_policy_violation(precision_policy: PrecisionPolicy) -> tuple[str, str] | None:
    for name, allowed in (
        ("model_compute_dtype", ("bfloat16", "float32")),
        ("model_weights_storage_dtype", ("native_mixed_bf16_fp32", "float32")),
        ("output_dtype", ("float32", "bfloat16")),
        ("param_dtype", ("float32", "bfloat16")),
    ):
        value = getattr(precision_policy, name)
        if value not in allowed:
            return f"precision.{name}", f"AF3Adapter does not support {name}={value!r}."
    return None


def validate_af3_precision_policy_contract(precision_policy: PrecisionPolicy) -> None:
    violation = find_af3_precision_policy_violation(precision_policy)
    if violation:
        raise ValueError(violation[1])


def build_af3_effective_kernel_policy_from_precision(
    precision_policy: PrecisionPolicy,
    *,
    evoformer_config_fields: Mapping[str, bool] | None = None,
    compute_backend: ComputeBackend = "native",
    execution_mode: ExecutionMode = "auto",
    implementation: Implementation | None = None,
    fast_cuda_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Report the selected kernels and any CUDA fallback without loading weights."""
    validate_af3_precision_policy_contract(precision_policy)
    tier, impl = resolve_tier_and_implementation(precision_tier=precision_policy.tier, implementation=implementation)
    info = fast_cuda_info or {}
    active = bool(info.get("active"))
    wants_cuda = impl in CUDA_IMPLEMENTATIONS
    fallback = wants_cuda and not active and fast_cuda_info is not None
    actual = impl
    if fallback:
        actual = "balanced_jax" if impl == "balanced_cuda" else "fast_jax_fallback"
    grad = normalize_cuda_grad_precision(info.get("grad_precision", default_cuda_grad_precision_for_implementation(impl)))
    chunks = BALANCED_PAIR_ATTENTION_CHUNK_SIZE if tier == "balanced" else STOCK_PAIR_ATTENTION_CHUNK_SIZE
    backend = {
        "name": compute_backend,
        "pair_attention_chunk_size": [list(chunk) for chunk in chunks],
        "remat_msa_stack": compute_backend == "cached_remat",
        "remat_template": compute_backend == "cached_remat",
        "fast_cuda_active": active,
    }
    if active:
        backend.update({
            "cuda_prefix_precision": info["fwd_precision"],
            "cuda_grad_precision": grad,
            "cuda_allow_graph": info.get("allow_cuda_graph", False),
            "cuda_template_gradient": info.get("template_gradient", False),
            "fast_cuda_deterministic": info.get("deterministic", True),
            "fast_cuda_bundle_manifest_sha256": info["manifest_sha256"],
            "fast_cuda_grad_lib_sha256": info["grad_lib_sha256"],
            "fast_cuda_fwd_lib_sha256": info["fwd_lib_sha256"],
        })
    use_glu = precision_policy.use_glu_kernel
    if evoformer_config_fields is None:
        evoformer_config_fields = dict.fromkeys(AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS, use_glu)
    jax_backend = "jax_xla_tokamax_triton_cublas"
    return {
        "policy_digest": precision_policy.policy_digest,
        "model_compute_dtype": precision_policy.model_compute_dtype,
        "model_weights_storage_dtype": precision_policy.model_weights_storage_dtype,
        "matmul_precision": precision_policy.matmul_precision,
        "attention": {"flash_attention_implementation": precision_policy.flash_attention_implementation},
        "glu": {"evoformer_config_fields": dict(evoformer_config_fields), "evoformer_use_glu_kernel": use_glu},
        "compute_backend": backend,
        "execution": {
            "precision_tier": tier,
            "implementation": impl,
            "requested_implementation": impl,
            "actual_implementation": actual,
            "execution_mode": execution_mode,
            "effective_compute_backend": compute_backend,
            "requested_backend": "hl_cuda_r10" if wants_cuda else jax_backend,
            "actual_backend": "hl_cuda_r10" if active else jax_backend,
            "actual_cuda_grad_precision": grad if active else None,
            "fallback_occurred": fallback,
            "fallback_reason": info.get("fallback_reason", "cuda_unavailable") if fallback else None,
        },
    }


def _max_recycles(value: Any) -> int:
    if not isinstance(value, Mapping):
        return round(value) if type(value) in (int, float) else 0
    values = [value.get(k) for k in ("value", "start", "end", "min", "max")]
    if isinstance(value.get("values"), (list, tuple)):
        values.extend(value["values"])
    return max((round(v) for v in values if type(v) in (int, float)), default=0)


def _inspect_config_recycles(cfg: Mapping[str, Any]) -> tuple[int, bool]:
    schedule = cfg.get("schedule", {})
    maximum = _max_recycles(cfg.get("eval", {}).get("recycle_count"))
    full = False
    for phase in (schedule, *schedule.get("phases", ())):
        count = _max_recycles(phase.get("recycle_count", schedule.get("recycle_count")))
        mode = phase.get("recycle_grad_mode", schedule.get("recycle_grad_mode", "last_only"))
        maximum = max(maximum, count)
        if count > 0 and mode != "last_only":
            full = True
    return maximum, full


def find_fast_cuda_config_incompatibility(effective_cfg: Mapping[str, Any] | None) -> str | None:
    """Explain the first unsupported option shared by preview and runtime."""
    cfg = effective_cfg or {}
    model = cfg.get("model", {})
    rows = int(model.get("num_msa", 1024))
    if rows > 1024:
        return f"num_msa_{rows}_exceeds_fast_cuda_cap_1024"
    if cfg.get("run", {}).get("return_aux_embeddings"):
        return "return_aux_embeddings_unsupported_by_fast_cuda"
    count, full = _inspect_config_recycles(cfg)
    if full:
        return "recycle_grad_mode_full_with_recycles_unsupported_by_fast_cuda"
    if count and rows > 1 and model.get("msa_sampling", "af3") == "af3":
        return "af3_random_msa_multirecycle_unsupported_by_fast_cuda"
    return None


def build_execution_backend_preview(effective_cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    cfg = effective_cfg or {}
    model = cfg.get("model", {})
    impl = model.get("implementation", DEFAULT_IMPLEMENTATION)
    rows = int(model.get("num_msa", 1024))
    cuda = impl in CUDA_IMPLEMENTATIONS
    reason = find_fast_cuda_config_incompatibility(cfg) if cuda else None
    fixed_only = cuda and rows > 1 and _inspect_config_recycles(cfg)[0] > 0
    return {
        "requested_implementation": impl,
        "requested_cuda_grad_precision": model.get("cuda_grad_precision") if cuda else None,
        "msa_sampling": model.get("msa_sampling", "af3"),
        "num_msa": rows,
        "supported_msa_sampling_for_backend": ["fixed"] if fixed_only else ["af3", "fixed"],
        "planned_backend": "jax_fallback" if reason else "hl_cuda_r10" if cuda else "jax",
        "config_fallback_reason": reason,
    }


def resolve_eval_seed(root_seed: int, eval_seed: int | None = None) -> int:
    return root_seed if eval_seed is None else eval_seed


FIXED_MSA_SELECTION_DERIVATION = "sha256_pcg64_fixed_msa_v1"


def derive_fixed_msa_seed(root_seed: int, state_id: StateId) -> int:
    """Use the first 64 bits of the canonical digest, in big-endian order."""
    if type(root_seed) is not int or not isinstance(state_id, str) or not state_id.strip():
        raise ValueError("Expected an integer seed and a non-blank state ID.")
    digest = sha256_canonical_json({
        "derivation": FIXED_MSA_SELECTION_DERIVATION, "root_seed": root_seed, "state_id": state_id,
    })
    return int(digest[:16], 16)
