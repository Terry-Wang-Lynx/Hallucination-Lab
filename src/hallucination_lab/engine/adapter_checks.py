"""Adapter options and trace-safe precision checks."""

from __future__ import annotations

from typing import Any, Mapping

from hallucination_lab.contracts import (
    CUDA_IMPLEMENTATIONS,
    VALID_MSA_SAMPLING_MODES,
    ErrorCode,
    PrecisionPolicy,
    PreparedProblem,
    StateForwardOutput,
    default_cuda_grad_precision_for_implementation,
    default_implementation_for_tier,
    normalize_cuda_grad_precision,
    resolve_adapter_cuda_grad_precision,
)
from hallucination_lab.contracts.base import make_error


def _normalize_dtype_name(dtype: Any) -> str:
    return getattr(dtype, "name", None) or getattr(dtype, "__name__", None) or str(dtype)


def validate_adapter_precision_policy(adapter, expected_policy=None, *, phase="precision") -> PrecisionPolicy:
    policy = getattr(adapter, "precision_policy", None)
    if not isinstance(policy, PrecisionPolicy):
        raise make_error(
            ErrorCode.CONTRACT, phase, "adapter.precision_policy", "Expected an explicit PrecisionPolicy."
        )
    loaded = getattr(adapter, "loaded_params", None)
    if getattr(loaded, "precision_policy", policy) != policy:
        raise make_error(
            ErrorCode.INTEGRITY,
            phase,
            "adapter.precision_policy",
            "Loaded parameters have a different precision policy.",
        )
    if expected_policy is not None and policy != expected_policy:
        raise make_error(
            ErrorCode.CONTRACT,
            phase,
            "adapter.precision_policy",
            f"Expected {expected_policy}, got {policy}.",
        )
    return policy


def validate_adapter_msa_config(adapter, expected_msa_sampling, expected_num_msa, phase="msa"):
    mode = getattr(adapter, "msa_sampling", None)
    if ("af3" if mode is None else mode) != expected_msa_sampling:
        raise make_error(
            ErrorCode.CONTRACT, phase, "adapter.msa_sampling", f"Expected {expected_msa_sampling!r}, got {mode!r}."
        )
    num = getattr(adapter, "num_msa", None)
    if expected_num_msa is not None and num is not None and (type(num) is not int or num != expected_num_msa):
        raise make_error(
            ErrorCode.CONTRACT, phase, "adapter.num_msa", f"Expected budget {expected_num_msa}, got {num!r}."
        )


def validate_adapter_execution_policy(adapter, model):
    """The task configuration already contains the resolved backend defaults."""
    phase = "backend"
    tier = getattr(adapter, "precision_tier", None) or getattr(
        getattr(adapter, "precision_policy", None), "tier", "native"
    )
    for key, default in (
        ("compute_backend", "native"),
        ("execution_mode", "auto"),
        ("implementation", default_implementation_for_tier(tier)),
    ):
        actual = getattr(adapter, key, None)
        expected = model[key]
        if (default if actual is None else actual) != expected:
            raise make_error(
                ErrorCode.CONTRACT, phase, f"adapter.{key}", f"Expected {key}={expected!r}, got {actual!r}."
            )
    impl = model["implementation"]
    actual = resolve_adapter_cuda_grad_precision(adapter, implementation=impl)
    expected = normalize_cuda_grad_precision(model.get("cuda_grad_precision"), implementation=impl)
    if impl in CUDA_IMPLEMENTATIONS:
        expected = expected or default_cuda_grad_precision_for_implementation(impl)
    if actual != expected:
        raise make_error(
            ErrorCode.CONTRACT, phase, "adapter.cuda_grad_precision", f"Expected {expected!r}, got {actual!r}."
        )


def validate_adapter_msa_sampling(prepared: PreparedProblem, adapter, *, phase="msa"):
    """Check the fixed row layout only once at startup."""
    modes = set()
    budgets = set()
    for sid, static in prepared.state_statics.items():
        bg = static.background_msa
        modes.add(bg.msa_sampling)
        if bg.msa_sampling != "fixed":
            continue
        budget = bg.msa_budget
        if not budget or budget != bg.msa_bucket or bg.selected_row_indices is None:
            raise make_error(
                ErrorCode.INTEGRITY, phase, "model.num_msa", f"Inconsistent fixed MSA budget in {sid!r}."
            )
        budgets.add(budget)
        import numpy as np

        mask = np.asarray(bg.msa_mask, dtype=bool)
        if mask.ndim != 2 or mask.shape[0] != budget:
            raise make_error(
                ErrorCode.INTEGRITY, phase, "msa_mask", f"Invalid fixed mask shape in {sid!r}."
            )
        valid = np.any(mask, axis=-1)
        if np.any(~valid[:-1] & valid[1:]):
            raise make_error(
                ErrorCode.INTEGRITY, phase, "msa_mask", f"Padding precedes valid rows in {sid!r}."
            )
    if len(modes) != 1 or len(budgets) > 1 or not modes.issubset(VALID_MSA_SAMPLING_MODES):
        raise make_error(
            ErrorCode.CONTRACT, phase, "model.msa_sampling", "Inconsistent MSA settings across states."
        )
    validate_adapter_msa_config(adapter, modes.pop(), next(iter(budgets), None), phase)


def _check_aux(value: Any, expected: str, phase: str, path: str):
    if isinstance(value, Mapping):
        for key, item in value.items():
            _check_aux(item, expected, phase, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _check_aux(item, expected, phase, f"{path}[{index}]")
    elif hasattr(value, "dtype"):
        dtype = _normalize_dtype_name(value.dtype)
        if dtype.startswith(("float", "bfloat", "complex")) and dtype != expected:
            raise make_error(ErrorCode.CONTRACT, phase, path, f"Expected {expected}, got {dtype}.")


def validate_forward_precision_policy(
    forward_out: StateForwardOutput,
    expected_policy: PrecisionPolicy,
    *,
    phase: str = "precision",
) -> str:
    """Inspect only static metadata and dtypes inside JAX traces."""
    if not isinstance(forward_out, StateForwardOutput):
        raise make_error(ErrorCode.CONTRACT, phase, "forward_out", "Expected StateForwardOutput.")
    if forward_out.precision_policy_digest != expected_policy.policy_digest:
        raise make_error(
            ErrorCode.INTEGRITY,
            phase,
            "precision_policy_digest",
            f"Precision mismatch in state {forward_out.state_id!r}.",
        )
    for name in ("logits", "probs", "bin_edges", "contact_probs", "pair_valid_mask"):
        expected = expected_policy.mask_dtype if name == "pair_valid_mask" else expected_policy.output_dtype
        actual = _normalize_dtype_name(getattr(getattr(forward_out.distogram, name), "dtype", None))
        if actual != expected:
            raise make_error(
                ErrorCode.CONTRACT, phase, f"distogram.{name}.dtype", f"Expected {expected}, got {actual}."
            )
    _check_aux(forward_out.aux_outputs, expected_policy.output_dtype, phase, "forward_out.aux_outputs")
    return forward_out.precision_policy_digest
