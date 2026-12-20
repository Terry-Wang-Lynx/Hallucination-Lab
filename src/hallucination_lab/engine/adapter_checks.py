"""Validate adapter precision, execution settings, MSA config, and forward output dtypes.

Shared across ``engine.loop``, ``engine.backward``, ``api.operations``, and
``api.in_memory``. Depends only on stdlib and ``contracts`` at import time so
non-compute callers stay free of eager JAX/NumPy/AF3 imports.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, Mapping

from hallucination_lab.contracts import (
    CUDA_IMPLEMENTATIONS,
    ComputeBackend,
    CudaGradPrecision,
    Diagnostic,
    ErrorCode,
    ExecutionMode,
    HallucinationLabError,
    Implementation,
    MsaSamplingMode,
    PrecisionPolicy,
    PreparedProblem,
    StateForwardOutput,
    VALID_COMPUTE_BACKENDS,
    VALID_EXECUTION_MODES,
    VALID_IMPLEMENTATIONS,
    VALID_MSA_SAMPLING_MODES,
    default_cuda_grad_precision_for_implementation,
    default_implementation_for_tier,
    normalize_cuda_grad_precision,
    resolve_adapter_cuda_grad_precision,
)

_PRECISION_POLICY_COMPARE_FIELDS: tuple[str, ...] = (
    "version",
    "tier",
    "param_dtype",
    "model_weights_storage_dtype",
    "model_compute_dtype",
    "output_dtype",
    "loss_dtype",
    "matmul_precision",
    "flash_attention_implementation",
    "use_glu_kernel",
    "index_dtype",
    "mask_dtype",
)


def _normalize_dtype_name(dtype: Any) -> str:
    """Normalize dtype string, NumPy/JAX dtype object, or scalar type to canonical name."""
    if isinstance(dtype, str):
        return dtype
    name = getattr(dtype, "name", None)
    if isinstance(name, str) and name:
        return name
    if isinstance(dtype, type) and hasattr(dtype, "__name__"):
        return dtype.__name__
    return str(dtype)


def _is_inexact_dtype_name(dtype_name: str) -> bool:
    return dtype_name.startswith(("float", "bfloat", "complex"))


def _is_pos_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _fail_check(
    code: ErrorCode,
    phase: str,
    field: str,
    message: str,
    *,
    related_ids: Mapping[str, str] | None = None,
) -> None:
    raise HallucinationLabError(
        Diagnostic(
            code=code,
            phase=phase,
            field=field,
            impact=message,
            message=message,
            related_ids=dict(related_ids or {}),
        )
    )


def _verify_precision_policy(
    policy: Any,
    *,
    phase: str,
    field: str,
) -> PrecisionPolicy:
    if not isinstance(policy, PrecisionPolicy):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field=field,
                impact="An explicit verified PrecisionPolicy is required; precision cannot be inferred from array dtypes.",
                message=f"Expected PrecisionPolicy for {field}, got {type(policy).__name__}.",
            )
        )
    try:
        policy.verify_digest()
    except ValueError as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=f"{field}.policy_digest",
                impact="PrecisionPolicy digest verification failed.",
                message=str(exc),
            )
        ) from exc
    return policy


def resolve_adapter_precision_policy(
    adapter: Any,
    *,
    phase: str = "precision",
) -> PrecisionPolicy:
    """Extract and verify an adapter's explicit ``PrecisionPolicy`` without guessing from tensor dtypes."""
    actual_policy = getattr(adapter, "precision_policy", None)
    if actual_policy is None:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="adapter.precision_policy",
                impact=(
                    "Adapter must expose an explicit PrecisionPolicy; backend execution "
                    "precision cannot be guessed from tensor dtypes or bypassed."
                ),
                message=(
                    f"Adapter {type(adapter).__name__} does not expose a PrecisionPolicy "
                    "attribute 'precision_policy'."
                ),
            )
        )
    verified_actual = _verify_precision_policy(
        actual_policy,
        phase=phase,
        field="adapter.precision_policy",
    )
    loaded_params = getattr(adapter, "loaded_params", None)
    if loaded_params is not None and hasattr(loaded_params, "precision_policy"):
        loaded_policy = _verify_precision_policy(
            loaded_params.precision_policy,
            phase=phase,
            field="adapter.loaded_params.precision_policy",
        )
        if loaded_policy.policy_digest != verified_actual.policy_digest:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field="adapter.precision_policy",
                    impact="Adapter precision_policy disagrees with loaded_params.precision_policy.",
                    message=(
                        f"adapter.precision_policy digest {verified_actual.policy_digest[:12]} != "
                        f"loaded_params.precision_policy digest {loaded_policy.policy_digest[:12]}."
                    ),
                )
            )
    return verified_actual


def validate_adapter_precision_policy(
    adapter: Any,
    expected_policy: PrecisionPolicy,
    *,
    phase: str = "precision",
) -> PrecisionPolicy:
    """Verify that ``adapter`` exposes an actual ``PrecisionPolicy`` matching ``expected_policy``.

    Call before any model execution in ``check``, ``score``, ``run``, and ``Backward``.
    Rejects adapters without an explicit ``PrecisionPolicy`` as well as policy mismatches
    (including compute/storage/kernel differences even when param/output/loss dtypes match).
    """
    expected = _verify_precision_policy(
        expected_policy,
        phase=phase,
        field="precision_policy",
    )
    actual = resolve_adapter_precision_policy(adapter, phase=phase)
    if actual.policy_digest != expected.policy_digest or actual != expected:
        diffs = [
            f"{fname}: actual={getattr(actual, fname)!r} != expected={getattr(expected, fname)!r}"
            for fname in _PRECISION_POLICY_COMPARE_FIELDS
            if getattr(actual, fname) != getattr(expected, fname)
        ]
        diff_desc = "; ".join(diffs) if diffs else (
            f"actual_digest={actual.policy_digest[:12]} != expected_digest={expected.policy_digest[:12]}"
        )
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="adapter.precision_policy",
                impact=(
                    "Actual adapter execution PrecisionPolicy disagrees with the requested "
                    "PrecisionPolicy; silent relabeling or fallback is forbidden."
                ),
                message=f"Adapter precision policy mismatch: {diff_desc}.",
            )
        )
    return actual


def validate_adapter_msa_config(
    adapter: Any,
    *,
    expected_msa_sampling: MsaSamplingMode,
    expected_num_msa: int | None = None,
    phase: str = "msa",
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
    check_match: bool = True,
) -> None:
    """Validate adapter ``msa_sampling`` (and ``num_msa``) against expected strategy.

    Legacy adapters without ``msa_sampling`` remain compatible under default ``"af3"``,
    but are strictly rejected under ``"fixed"`` (no silent AF3 fallback). When an
    adapter explicitly declares ``msa_sampling`` (``"af3"`` or ``"fixed"``) and exposes
    ``num_msa``, it must also match any explicit ``expected_num_msa`` upfront so
    config and persisted snapshot compatibility metadata never conflict.
    """
    raw_mode = getattr(adapter, "msa_sampling", None)
    if raw_mode is not None and (not isinstance(raw_mode, str) or raw_mode not in VALID_MSA_SAMPLING_MODES):
        _fail_check(
            ErrorCode.CONTRACT,
            phase,
            "adapter.msa_sampling",
            f"Adapter msa_sampling must be in {sorted(VALID_MSA_SAMPLING_MODES)}, got {raw_mode!r}.",
        )
    if not check_match:
        return
    if expected_msa_sampling == "fixed":
        if raw_mode != "fixed":
            _fail_check(
                mismatch_code,
                phase,
                "adapter.msa_sampling",
                f"Fixed MSA mode requires adapter.msa_sampling='fixed', got {raw_mode!r}; silent AF3 fallback is forbidden.",
            )
    elif raw_mode not in (None, "af3"):
        _fail_check(
            mismatch_code,
            phase,
            "adapter.msa_sampling",
            f"Adapter msa_sampling={raw_mode!r} disagrees with expected 'af3'.",
        )
    if raw_mode is not None and expected_num_msa is not None:
        raw_num = getattr(adapter, "num_msa", None)
        if raw_num is not None:
            if not _is_pos_int(raw_num):
                _fail_check(
                    ErrorCode.CONTRACT,
                    phase,
                    "adapter.num_msa",
                    f"Adapter num_msa must be int >= 1, got {raw_num!r}.",
                )
            if int(raw_num) != int(expected_num_msa):
                _fail_check(
                    mismatch_code,
                    phase,
                    "adapter.num_msa",
                    f"Adapter num_msa={raw_num} disagrees with configured budget {expected_num_msa}.",
                )


def _validate_adapter_defaulted_option(
    adapter: Any,
    *,
    attr_name: str,
    expected_value: Any,
    valid_values: Collection[str],
    default_value: str,
    non_default_reason: str,
    phase: str,
    mismatch_code: ErrorCode,
    check_match: bool,
) -> str:
    if not isinstance(expected_value, str) or expected_value not in valid_values:
        _fail_check(
            ErrorCode.CONTRACT,
            phase,
            f"model.{attr_name}",
            f"{attr_name} must be in {sorted(valid_values)}, got {expected_value!r}.",
        )
    raw_val = getattr(adapter, attr_name, None)
    if raw_val is not None and (not isinstance(raw_val, str) or raw_val not in valid_values):
        _fail_check(
            ErrorCode.CONTRACT,
            phase,
            f"adapter.{attr_name}",
            f"Adapter {attr_name} must be in {sorted(valid_values)}, got {raw_val!r}.",
        )
    if not check_match:
        return default_value if raw_val is None else raw_val
    if expected_value != default_value:
        if raw_val != expected_value:
            _fail_check(
                mismatch_code,
                phase,
                f"adapter.{attr_name}",
                f"Configured {attr_name}={expected_value!r} requires adapter.{attr_name}="
                f"{expected_value!r}, got {raw_val!r}; {non_default_reason}.",
            )
    elif raw_val not in (None, default_value):
        _fail_check(
            mismatch_code,
            phase,
            f"adapter.{attr_name}",
            f"Adapter {attr_name}={raw_val!r} disagrees with expected {default_value!r}.",
        )
    return default_value if raw_val is None else raw_val


def validate_adapter_compute_backend(
    adapter: Any,
    *,
    expected_compute_backend: ComputeBackend,
    phase: str = "backend",
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
    check_match: bool = True,
) -> ComputeBackend:
    """Validate adapter ``compute_backend`` against expected backend (never silent fallback)."""
    return _validate_adapter_defaulted_option(  # type: ignore[return-value]
        adapter,
        attr_name="compute_backend",
        expected_value=expected_compute_backend,
        valid_values=VALID_COMPUTE_BACKENDS,
        default_value="native",
        non_default_reason="silent fallback to native is forbidden",
        phase=phase,
        mismatch_code=mismatch_code,
        check_match=check_match,
    )


def validate_adapter_execution_mode(
    adapter: Any,
    *,
    expected_execution_mode: ExecutionMode,
    phase: str = "backend",
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
    check_match: bool = True,
) -> ExecutionMode:
    """Validate adapter ``execution_mode`` against configured expectation (no silent switch)."""
    return _validate_adapter_defaulted_option(  # type: ignore[return-value]
        adapter,
        attr_name="execution_mode",
        expected_value=expected_execution_mode,
        valid_values=VALID_EXECUTION_MODES,
        default_value="auto",
        non_default_reason="refusing silent execution_mode mismatch",
        phase=phase,
        mismatch_code=mismatch_code,
        check_match=check_match,
    )


def validate_adapter_implementation(
    adapter: Any,
    *,
    expected_implementation: Implementation,
    phase: str = "backend",
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
    check_match: bool = True,
) -> Implementation:
    """Validate adapter ``implementation`` against configured expectation (no silent switch)."""
    if not isinstance(expected_implementation, str) or expected_implementation not in VALID_IMPLEMENTATIONS:
        _fail_check(
            ErrorCode.CONTRACT,
            phase,
            "adapter.implementation",
            f"expected_implementation must be one of {sorted(VALID_IMPLEMENTATIONS)}, got {expected_implementation!r}.",
        )
    raw_impl = getattr(adapter, "implementation", None)
    if raw_impl is not None and (not isinstance(raw_impl, str) or raw_impl not in VALID_IMPLEMENTATIONS):
        _fail_check(
            ErrorCode.CONTRACT,
            phase,
            "adapter.implementation",
            f"Adapter implementation must be one of {sorted(VALID_IMPLEMENTATIONS)}, got {raw_impl!r}.",
        )
    if raw_impl is None:
        raw_tier = getattr(adapter, "precision_tier", None)
        if raw_tier is None:
            raw_pol = getattr(adapter, "precision_policy", None)
            raw_tier = getattr(raw_pol, "tier", None)
        inferred: Implementation = (
            default_implementation_for_tier(raw_tier)  # type: ignore[arg-type]
            if isinstance(raw_tier, str) and raw_tier in ("native", "balanced", "fast")
            else "native"
        )
    else:
        inferred = raw_impl  # type: ignore[assignment]
    if not check_match:
        return inferred
    if inferred != expected_implementation:
        _fail_check(
            mismatch_code,
            phase,
            "adapter.implementation",
            f"Adapter implementation={inferred!r} disagrees with expected {expected_implementation!r}.",
        )
    return inferred


def validate_adapter_cuda_grad_precision(
    adapter: Any,
    *,
    expected_implementation: Implementation,
    expected_cuda_grad_precision: CudaGradPrecision | None,
    phase: str = "backend",
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
    check_match: bool = True,
) -> CudaGradPrecision | None:
    """Validate adapter ``cuda_grad_precision`` against configured expectation (no silent switch)."""
    try:
        expected_norm = normalize_cuda_grad_precision(
            expected_cuda_grad_precision,
            implementation=expected_implementation,
        )
    except ValueError:
        _fail_check(
            ErrorCode.CONTRACT,
            phase,
            "adapter.cuda_grad_precision",
            "Expected cuda_grad_precision must be one of ['bf16', 'fp32', 'tf32'] or None for CUDA implementations.",
        )
    try:
        inferred = resolve_adapter_cuda_grad_precision(
            adapter,
            implementation=expected_implementation,
        )
    except ValueError:
        _fail_check(
            ErrorCode.CONTRACT,
            phase,
            "adapter.cuda_grad_precision",
            "Adapter exposed invalid or inconsistent cuda_grad_precision metadata.",
        )
    if expected_implementation not in CUDA_IMPLEMENTATIONS:
        if check_match and inferred is not None:
            _fail_check(
                mismatch_code,
                phase,
                "adapter.cuda_grad_precision",
                "Adapter cuda_grad_precision is incompatible with non-CUDA implementation.",
            )
        return None
    eff_expected = expected_norm or default_cuda_grad_precision_for_implementation(expected_implementation)
    if check_match and inferred != eff_expected:
        _fail_check(
            mismatch_code,
            phase,
            "adapter.cuda_grad_precision",
            "Adapter cuda_grad_precision disagrees with configured expectation.",
        )
    return inferred


def validate_adapter_execution_policy(
    adapter: Any,
    *,
    expected_compute_backend: ComputeBackend,
    expected_execution_mode: ExecutionMode,
    expected_implementation: Implementation,
    expected_cuda_grad_precision: CudaGradPrecision | None,
    phase: str = "backend",
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
    check_match: bool = True,
) -> None:
    """Run the four shared adapter execution checks in canonical priority order.

    Order: compute_backend -> execution_mode -> implementation -> cuda_grad_precision.
    Shared by both the file-backed and in-memory API entrypoints while preserving
    each caller's MSA checks, phase, mismatch code, and match strictness.
    """
    validate_adapter_compute_backend(
        adapter,
        expected_compute_backend=expected_compute_backend,
        phase=phase,
        mismatch_code=mismatch_code,
        check_match=check_match,
    )
    validate_adapter_execution_mode(
        adapter,
        expected_execution_mode=expected_execution_mode,
        phase=phase,
        mismatch_code=mismatch_code,
        check_match=check_match,
    )
    validate_adapter_implementation(
        adapter,
        expected_implementation=expected_implementation,
        phase=phase,
        mismatch_code=mismatch_code,
        check_match=check_match,
    )
    validate_adapter_cuda_grad_precision(
        adapter,
        expected_implementation=expected_implementation,
        expected_cuda_grad_precision=expected_cuda_grad_precision,
        phase=phase,
        mismatch_code=mismatch_code,
        check_match=check_match,
    )


def validate_adapter_msa_sampling(
    prepared: PreparedProblem,
    adapter: Any | None = None,
    *,
    expected_msa_sampling: MsaSamplingMode | None = None,
    expected_num_msa: int | None = None,
    phase: str = "msa",
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
    check_layout: bool = False,
) -> MsaSamplingMode:
    """Verify MSA sampling consistency across ``PreparedProblem``, config, and ``adapter``.

    Pass ``check_layout=True`` at one-time init/check entrypoints to validate contiguous
    valid-row packing on host ``msa_mask`` once without per-forward scans.
    """
    if expected_msa_sampling is not None and (
        not isinstance(expected_msa_sampling, str) or expected_msa_sampling not in VALID_MSA_SAMPLING_MODES
    ):
        _fail_check(
            ErrorCode.CONFIG,
            phase,
            "model.msa_sampling",
            f"model.msa_sampling must be in {sorted(VALID_MSA_SAMPLING_MODES)}, got {expected_msa_sampling!r}.",
        )
    if expected_num_msa is not None and not _is_pos_int(expected_num_msa):
        _fail_check(
            ErrorCode.CONFIG,
            phase,
            "model.num_msa",
            f"model.num_msa must be int >= 1, got {expected_num_msa!r}.",
        )

    modes: set[str] = set()
    budgets: set[int | None] = set()
    for sid in sorted(prepared.state_statics.keys()):
        bg = prepared.state_statics[sid].background_msa
        mode = getattr(bg, "msa_sampling", "af3")
        if not isinstance(mode, str) or mode not in VALID_MSA_SAMPLING_MODES:
            _fail_check(
                ErrorCode.CONTRACT,
                phase,
                "model.msa_sampling",
                f"State {sid!r} unsupported msa_sampling={mode!r}.",
                related_ids={"state_id": sid},
            )
        modes.add(mode)
        if mode != "fixed":
            budgets.add(None)
            continue
        budget = getattr(bg, "msa_budget", None)
        sel_dig = getattr(bg, "msa_selection_digest", None)
        if (
            not _is_pos_int(budget)
            or getattr(bg, "selected_row_indices", None) is None
            or not isinstance(sel_dig, str)
            or not sel_dig.strip()
            or int(bg.msa_bucket) != int(budget)
        ):
            _fail_check(
                ErrorCode.INTEGRITY,
                phase,
                "model.msa_sampling",
                f"State {sid!r} fixed background_msa has incomplete or mismatched budget/provenance.",
                related_ids={"state_id": sid},
            )
        if check_layout:
            import numpy as np  # noqa: PLC0415

            mask_arr = np.asarray(bg.msa_mask, dtype=bool)
            if mask_arr.ndim != 2 or mask_arr.shape[0] != int(budget):
                _fail_check(
                    ErrorCode.INTEGRITY,
                    phase,
                    "model.msa_sampling",
                    f"State {sid!r} fixed msa_mask shape {mask_arr.shape} disagrees with budget {budget}.",
                    related_ids={"state_id": sid},
                )
            row_valid = np.any(mask_arr, axis=-1)
            if row_valid.size > 1 and bool(np.any((~row_valid[:-1]) & row_valid[1:])):
                _fail_check(
                    ErrorCode.INTEGRITY,
                    phase,
                    "model.msa_sampling",
                    f"State {sid!r} fixed msa_mask has padding rows preceding valid rows.",
                    related_ids={"state_id": sid},
                )
        budgets.add(int(budget))

    if len(modes) > 1:
        _fail_check(
            ErrorCode.CONTRACT,
            phase,
            "model.msa_sampling",
            f"PreparedProblem mixes msa_sampling modes: {sorted(modes)}.",
        )
    prepared_mode: MsaSamplingMode = next(iter(modes)) if modes else "af3"  # type: ignore[assignment]
    if prepared_mode == "fixed" and len(budgets) > 1:
        _fail_check(
            ErrorCode.CONTRACT,
            phase,
            "model.num_msa",
            f"PreparedProblem mixes fixed MSA budgets: {sorted(b for b in budgets if b is not None)}.",
        )
    prepared_budget: int | None = next(iter(budgets)) if budgets else None

    if expected_msa_sampling is not None and prepared_mode != expected_msa_sampling:
        _fail_check(
            mismatch_code,
            phase,
            "model.msa_sampling",
            f"PreparedProblem msa_sampling={prepared_mode!r} != configured {expected_msa_sampling!r}.",
        )
    if prepared_mode == "fixed" and expected_num_msa is not None and prepared_budget != int(expected_num_msa):
        _fail_check(
            mismatch_code,
            phase,
            "model.num_msa",
            f"PreparedProblem fixed msa_budget={prepared_budget} != configured model.num_msa={expected_num_msa}.",
        )
    if adapter is not None:
        effective_expected_num_msa = prepared_budget if prepared_budget is not None else expected_num_msa
        validate_adapter_msa_config(
            adapter,
            expected_msa_sampling=prepared_mode,
            expected_num_msa=effective_expected_num_msa,
            phase=phase,
            mismatch_code=mismatch_code,
        )
    return prepared_mode


def _validate_aux_output_dtypes(
    obj: Any,
    expected_output_dtype: str,
    *,
    phase: str,
    path: str,
) -> None:
    if isinstance(obj, Mapping):
        for key in sorted(obj.keys(), key=str):
            _validate_aux_output_dtypes(
                obj[key],
                expected_output_dtype,
                phase=phase,
                path=f"{path}.{key}",
            )
        return
    if isinstance(obj, (tuple, list)):
        for idx, item in enumerate(obj):
            _validate_aux_output_dtypes(
                item,
                expected_output_dtype,
                phase=phase,
                path=f"{path}[{idx}]",
            )
        return
    dtype = getattr(obj, "dtype", None)
    shape = getattr(obj, "shape", None)
    if dtype is not None and shape is not None:
        actual_name = _normalize_dtype_name(dtype)
        if _is_inexact_dtype_name(actual_name) and actual_name != expected_output_dtype:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field=f"{path}.dtype",
                    impact="Forward auxiliary output floating dtype disagrees with PrecisionPolicy.output_dtype.",
                    message=(
                        f"{path} dtype mismatch: got {actual_name!r}, "
                        f"expected {expected_output_dtype!r}."
                    ),
                )
            )


def validate_forward_precision_policy(
    forward_out: StateForwardOutput,
    expected_policy: PrecisionPolicy,
    *,
    phase: str = "precision",
) -> str:
    """Verify ``StateForwardOutput`` precision metadata and output tensor dtypes before ``Loss``.

    Strictly JAX-trace-safe (inspects static string metadata and array ``.dtype`` only;
    never converts tracers to host arrays).
    """
    expected = _verify_precision_policy(
        expected_policy,
        phase=phase,
        field="precision_policy",
    )
    if not isinstance(forward_out, StateForwardOutput):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="forward_out",
                impact="Expected StateForwardOutput from adapter.forward.",
                message=f"Expected StateForwardOutput, got {type(forward_out).__name__}.",
            )
        )
    out_digest = forward_out.precision_policy_digest
    if not isinstance(out_digest, str) or not out_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="forward_out.precision_policy_digest",
                impact=(
                    "StateForwardOutput must carry an explicit precision_policy_digest; "
                    "empty metadata cannot bypass precision validation."
                ),
                message=(
                    f"StateForwardOutput for state {forward_out.state_id!r} has missing or "
                    f"empty precision_policy_digest ({out_digest!r})."
                ),
            )
        )
    if out_digest != expected.policy_digest:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="forward_out.precision_policy_digest",
                impact="Forward output precision_policy_digest disagrees with requested PrecisionPolicy.",
                message=(
                    f"StateForwardOutput precision_policy_digest mismatch for state "
                    f"{forward_out.state_id!r}: got {out_digest!r}, expected {expected.policy_digest!r}."
                ),
            )
        )

    dgram = forward_out.distogram
    for attr_name in ("logits", "probs", "bin_edges", "contact_probs"):
        arr = getattr(dgram, attr_name, None)
        arr_dtype = getattr(arr, "dtype", None)
        actual_name = None if arr_dtype is None else _normalize_dtype_name(arr_dtype)
        if actual_name != expected.output_dtype:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field=f"forward_out.distogram.{attr_name}.dtype",
                    impact="Distogram output tensor dtype disagrees with PrecisionPolicy.output_dtype.",
                    message=(
                        f"distogram.{attr_name} dtype mismatch for state {forward_out.state_id!r}: "
                        f"got {actual_name!r}, expected {expected.output_dtype!r}."
                    ),
                )
            )

    mask_arr = getattr(dgram, "pair_valid_mask", None)
    mask_dtype = getattr(mask_arr, "dtype", None)
    actual_mask_name = None if mask_dtype is None else _normalize_dtype_name(mask_dtype)
    if actual_mask_name != expected.mask_dtype:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field="forward_out.distogram.pair_valid_mask.dtype",
                impact="Distogram pair_valid_mask dtype disagrees with PrecisionPolicy.mask_dtype.",
                message=(
                    f"distogram.pair_valid_mask dtype mismatch for state {forward_out.state_id!r}: "
                    f"got {actual_mask_name!r}, expected {expected.mask_dtype!r}."
                ),
            )
        )

    _validate_aux_output_dtypes(
        forward_out.aux_outputs,
        expected.output_dtype,
        phase=phase,
        path="forward_out.aux_outputs",
    )
    return out_digest
