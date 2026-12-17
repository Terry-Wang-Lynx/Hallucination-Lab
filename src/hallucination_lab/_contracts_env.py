"""Pure-stdlib execution environment configuration, precision planning, and backend preview.

Owns XLA determinism flags, JAX client allocator setup, tier/implementation/CUDA grad
precision resolution, AF3 effective kernel policy derivation, fast CUDA compatibility
checks, and fixed MSA seed/provenance helpers. Depends only on stdlib and _contracts_base.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Final, Mapping, Sequence

from hallucination_lab._contracts_base import (
    ACCELERATED_COMPUTE_BACKENDS,
    CUDA_IMPLEMENTATIONS,
    ComputeBackend,
    CudaGradPrecision,
    DEFAULT_IMPLEMENTATION,
    DEFAULT_PRECISION_TIER,
    ExecutionMode,
    Implementation,
    MultistateVjpMode,
    PrecisionPolicy,
    PrecisionTier,
    StateId,
    VALID_COMPUTE_BACKENDS,
    VALID_CUDA_GRAD_PRECISIONS,
    VALID_EXECUTION_MODES,
    VALID_IMPLEMENTATIONS,
    VALID_PRECISION_TIERS,
    _DEFAULT_IMPLEMENTATION_BY_TIER,
)


# ---------------------------------------------------------------------------
# Precision tier, implementation, and CUDA grad precision resolution
# ---------------------------------------------------------------------------

DEFAULT_CUDA_GRAD_PRECISION: Final[CudaGradPrecision] = "tf32"
LEGACY_DEFAULT_CUDA_GRAD_PRECISION: Final[CudaGradPrecision] = "bf16"


def default_cuda_grad_precision_for_implementation(
    implementation: Implementation | str | None,
) -> CudaGradPrecision | None:
    """Return the canonical default CUDA differentiable-pass precision for an implementation."""
    if implementation == "balanced_cuda":
        return DEFAULT_CUDA_GRAD_PRECISION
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

    Controls both forward and backward precision of the CUDA runtime differentiable pass.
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


_LEGACY_DEFAULT_IMPLEMENTATION_BY_TIER: Final[dict[PrecisionTier, Implementation]] = {
    "native": "native",
    "balanced": "balanced_jax",
    "fast": "fast",
}
_TIER_BY_IMPLEMENTATION: Final[dict[Implementation, PrecisionTier]] = {
    "native": "native",
    "balanced_jax": "balanced",
    "balanced_cuda": "balanced",
    "fast": "fast",
}


def default_implementation_for_tier(tier: PrecisionTier) -> Implementation:
    """Return the default implementation for a precision tier."""
    impl = _DEFAULT_IMPLEMENTATION_BY_TIER.get(tier)
    if impl is not None:
        return impl
    raise ValueError(f"precision_tier must be one of {sorted(VALID_PRECISION_TIERS)}, got {tier!r}.")


def legacy_default_implementation_for_tier(tier: PrecisionTier) -> Implementation:
    """Resolve an older snapshot that omits model.implementation."""
    impl = _LEGACY_DEFAULT_IMPLEMENTATION_BY_TIER.get(tier)
    if impl is not None:
        return impl
    raise ValueError(f"precision_tier must be one of {sorted(VALID_PRECISION_TIERS)}, got {tier!r}.")


def tier_for_implementation(implementation: Implementation) -> PrecisionTier:
    """Return the precision tier corresponding to an implementation identifier."""
    tier = _TIER_BY_IMPLEMENTATION.get(implementation)
    if tier is not None:
        return tier
    raise ValueError(
        f"implementation must be one of {sorted(VALID_IMPLEMENTATIONS)}, got {implementation!r}."
    )


def resolve_tier_and_implementation(
    *,
    precision_tier: PrecisionTier | None = None,
    implementation: Implementation | None = None,
) -> tuple[PrecisionTier, Implementation]:
    """Validate and resolve ``(precision_tier, implementation)`` without silent overrides."""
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


# ---------------------------------------------------------------------------
# Process environment configuration (XLA determinism and JAX allocator)
# ---------------------------------------------------------------------------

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
    - Never mutates ``HOME``, user home, or cache environment variables.
    - Respects any user-supplied flag of the same name already present in ``XLA_FLAGS``
      and flags conflicts honestly rather than silently overwriting or claiming determinism.
    - If ``jax`` is already imported, does NOT mutate ``XLA_FLAGS`` and honestly marks
      runtime verification status as unknown (since XLA parses env flags before backend init).
    """
    global _XLA_DETERMINISM_CONFIGURED_BEFORE_JAX
    global _XLA_DETERMINISM_CONFIGURE_ATTEMPTED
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


# ---------------------------------------------------------------------------
# Execution plan and AF3 effective kernel policy
# ---------------------------------------------------------------------------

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
    mode_cb: ComputeBackend = "pr2_m2"
    if execution_mode == "speed":
        eff_vjp: MultistateVjpMode = "joint" if vjp_mode == "auto" else vjp_mode
        auto_rule = "speed_pr2_m2_joint_vjp"
    elif execution_mode == "memory":
        if vjp_mode == "auto":
            eff_vjp = ("two_pass" if num_states >= 2 else "joint") if num_states is not None else "auto"
        else:
            eff_vjp = vjp_mode
        auto_rule = "memory_pr2_m2_two_pass_multistate"
    else:
        # auto: pr2_m2 single-level template+MSA remat; joint up to 2 states and two_pass for >=3 states.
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
        default_ekp_grad_prec = (default_cuda_grad_precision_for_implementation(eff_impl) or "bf16").upper()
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
        is_empirical_bf16_remat = (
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
        elif is_empirical_bf16_remat:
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
# Fast CUDA compatibility and execution backend preview
# ---------------------------------------------------------------------------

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


def _inspect_config_recycles(effective_cfg: Mapping[str, Any] | None) -> tuple[int, bool]:
    """Return ``(max_any_recycles, has_non_last_only_recycles)`` across eval and schedule phases."""
    if not isinstance(effective_cfg, Mapping):
        return 0, False
    max_any_recycles = 0
    has_non_last_only = False
    eval_cfg = effective_cfg.get("eval")
    if isinstance(eval_cfg, Mapping):
        max_any_recycles = max(max_any_recycles, _max_schedule_int(eval_cfg.get("recycle_count", 0)))
    sched_cfg = effective_cfg.get("schedule")
    if isinstance(sched_cfg, Mapping):
        top_rec = _max_schedule_int(sched_cfg.get("recycle_count", 0))
        top_rgm = str(sched_cfg.get("recycle_grad_mode", "last_only"))
        if top_rec > 0 and top_rgm != "last_only":
            has_non_last_only = True
        max_any_recycles = max(max_any_recycles, top_rec)
        phases = sched_cfg.get("phases")
        if isinstance(phases, Sequence) and not isinstance(phases, (str, bytes)):
            for ph in phases:
                if not isinstance(ph, Mapping):
                    continue
                ph_rec = _max_schedule_int(ph.get("recycle_count", top_rec))
                ph_rgm = str(ph.get("recycle_grad_mode", top_rgm))
                if ph_rec > 0 and ph_rgm != "last_only":
                    has_non_last_only = True
                max_any_recycles = max(max_any_recycles, ph_rec)
    return max_any_recycles, has_non_last_only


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

    max_any_recycles, has_non_last_only = _inspect_config_recycles(effective_cfg)
    if has_non_last_only:
        return "recycle_grad_mode_full_with_recycles_unsupported_by_fast_cuda"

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

    max_any_recycles, _ = _inspect_config_recycles(effective_cfg)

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


def resolve_eval_seed(root_seed: int, eval_seed: int | None = None) -> int:
    """Return ``eval_seed`` when explicitly set, otherwise fall back to ``root_seed``."""
    return root_seed if eval_seed is None else eval_seed


# ---------------------------------------------------------------------------
# Fixed MSA selection seed and provenance summary
# ---------------------------------------------------------------------------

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
