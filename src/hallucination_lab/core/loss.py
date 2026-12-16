"""Validate and evaluate a caller-supplied loss.

A training loss may read variables, bound representations and outputs
from multiple states. Discrete evaluation only sees the candidate under
its fixed evaluation protocol. Check declared terms and metadata at both
boundaries so comparisons across steps have a consistent meaning.
"""

from __future__ import annotations

from enum import Enum
import math
from typing import Any, Callable, Mapping

from hallucination_lab.contracts import (
    DesignVars,
    Diagnostic,
    DiffDeclaration,
    ErrorCode,
    FloatArray,
    HallucinationLabError,
    LossInput,
    LossMetadata,
    LossOutput,
    LossProtocol,
    MsaSamplingMode,
    PrecisionPolicy,
    PreparedProblem,
    StateForwardOutput,
    StateId,
    StateLossView,
    CUDA_IMPLEMENTATIONS,
    ComputeBackend,
    CudaGradPrecision,
    DEFAULT_CUDA_GRAD_PRECISION,
    ExecutionMode,
    Implementation,
    VALID_COMPUTE_BACKENDS,
    VALID_CUDA_GRAD_PRECISIONS,
    VALID_EXECUTION_MODES,
    VALID_IMPLEMENTATIONS,
    VALID_MSA_SAMPLING_MODES,
    default_cuda_grad_precision_for_implementation,
    default_implementation_for_tier,
    normalize_cuda_grad_precision,
    resolve_adapter_cuda_grad_precision,
    canonical_typed_json_equal,
    validate_canonical_json_mapping,
)


def validate_loss_metadata(metadata: LossMetadata) -> None:
    """Validate mandatory Loss extension identity and comparability metadata."""
    if not isinstance(metadata, LossMetadata):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="loss.metadata",
                field="metadata",
                impact="Loss must declare LossMetadata.",
                message=f"Expected LossMetadata, got {type(metadata).__name__}.",
            )
        )
    for field_name in ("loss_id", "loss_version", "comparability_scope"):
        val = getattr(metadata, field_name, None)
        if not isinstance(val, str) or isinstance(val, Enum) or not val.strip():
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="loss.metadata",
                    field=field_name,
                    impact=f"LossMetadata.{field_name} must be a non-empty non-blank string.",
                    message=f"LossMetadata.{field_name} must be a non-empty non-blank str.",
                )
            )
    if (
        not isinstance(metadata.direction, str)
        or isinstance(metadata.direction, Enum)
        or metadata.direction not in ("minimize", "maximize")
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="loss.metadata",
                field="direction",
                impact="Loss evaluation direction is invalid.",
                message="LossMetadata.direction must be 'minimize' or 'maximize'.",
            )
        )
    if not isinstance(metadata.diff_declaration, DiffDeclaration):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="loss.metadata",
                field="diff_declaration",
                impact="LossMetadata.diff_declaration must be a DiffDeclaration.",
                message=f"Expected DiffDeclaration, got {type(metadata.diff_declaration).__name__}.",
            )
        )
    if not isinstance(metadata.term_descriptions, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="loss.metadata",
                field="term_descriptions",
                impact="Loss must declare all reported term names and meanings.",
                message="term_descriptions must be a mapping from term name to description.",
            )
        )
    for term_name, desc in metadata.term_descriptions.items():
        if not isinstance(term_name, str) or isinstance(term_name, Enum) or not term_name.strip():
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="loss.metadata",
                    field="term_descriptions",
                    impact="Invalid term name in LossMetadata.",
                    message="Term name must be a non-empty non-blank str.",
                )
            )
        if not isinstance(desc, str) or isinstance(desc, Enum) or not desc.strip():
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="loss.metadata",
                    field="term_descriptions",
                    impact="Every declared loss term requires a non-empty non-blank description.",
                    message="Loss term description must be a non-empty non-blank str.",
                )
            )
    try:
        validate_canonical_json_mapping(metadata.params, field="params")
    except (TypeError, ValueError) as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="loss.metadata",
                field="params",
                impact="Loss params must be finite JSON-serializable metadata for reproducibility.",
                message=f"LossMetadata.params is not finite JSON-serializable: {exc}",
            )
        ) from exc


def validate_loss_protocol(loss_fn: Any) -> LossMetadata:
    """Verify that ``loss_fn`` satisfies ``LossProtocol`` and carries valid metadata."""
    if not isinstance(loss_fn, LossProtocol):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="loss.protocol",
                field="loss_fn",
                impact="Custom loss does not implement required LossProtocol.",
                message=f"Expected LossProtocol (metadata + compute), got {type(loss_fn).__name__}.",
            )
        )
    meta = loss_fn.metadata
    validate_loss_metadata(meta)
    return meta


def _check_scalar_finite_host(name: str, value: Any) -> float:
    import numpy as np

    arr = np.asarray(value)
    if arr.shape != ():
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="loss.output",
                field=name,
                impact="Loss scalar output must have shape ().",
                message=f"{name} must be a scalar with shape (), got shape {arr.shape}.",
            )
        )
    scalar = float(arr.item())
    if not math.isfinite(scalar):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.EXECUTION,
                phase="loss.output",
                field=name,
                impact="Non-finite loss value detected on host.",
                message=f"{name} is non-finite ({scalar!r}); silent fallback is forbidden.",
            )
        )
    return scalar


def validate_loss_output(
    output: LossOutput,
    *,
    expected_metadata: LossMetadata | None = None,
    expected_dtype: Any | None = None,
    check_finite: bool = False,
) -> None:
    """Validate ``LossOutput`` structure, declared terms, dtype, and (optionally) host finiteness.

    When ``check_finite=False``, performs strictly static checks safe inside JAX JIT/VJP traces
    (no tracer-to-host conversions or tracer-dependent Python branching).
    """
    if not isinstance(output, LossOutput):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="loss.output",
                field="loss_output",
                impact="Loss.compute returned an invalid object.",
                message=f"Expected LossOutput, got {type(output).__name__}.",
            )
        )
    validate_loss_metadata(output.metadata)
    if expected_metadata is not None and output.metadata != expected_metadata:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="loss.output",
                field="metadata",
                impact="LossOutput.metadata disagrees with LossProtocol.metadata.",
                message="LossOutput.metadata must exactly match loss_fn.metadata.",
            )
        )

    total_shape = getattr(output.total_loss, "shape", None)
    if total_shape != ():
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="loss.output",
                field="total_loss",
                impact="total_loss must be a 0-D scalar.",
                message=f"total_loss must have shape (), got {total_shape!r}.",
            )
        )
    if expected_dtype is not None:
        total_dtype = getattr(output.total_loss, "dtype", None)
        actual_name = None if total_dtype is None else _normalize_dtype_name(total_dtype)
        expected_name = _normalize_dtype_name(expected_dtype)
        if actual_name != expected_name:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="loss.output",
                    field="total_loss.dtype",
                    impact="Silent loss precision mismatch is forbidden.",
                    message=(
                        f"total_loss dtype mismatch: got {actual_name!r}, "
                        f"expected {expected_name!r}."
                    ),
                )
            )

    declared_terms = set(output.metadata.term_descriptions.keys())
    reported_terms = set(output.terms.keys())
    if reported_terms != declared_terms:
        undeclared = sorted(reported_terms - declared_terms)
        missing = sorted(declared_terms - reported_terms)
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="loss.output",
                field="terms",
                impact="Loss terms must exactly match LossMetadata.term_descriptions.",
                message=f"Loss term mismatch: undeclared={undeclared}, missing={missing}.",
            )
        )

    for term_name, term_val in output.terms.items():
        term_shape = getattr(term_val, "shape", None)
        if term_shape != ():
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="loss.output",
                    field=f"terms.{term_name}",
                    impact="Every reported loss term must be a 0-D scalar.",
                    message=f"terms[{term_name!r}] must have shape (), got {term_shape!r}.",
                )
            )

    if check_finite:
        _check_scalar_finite_host("total_loss", output.total_loss)
        for term_name, term_val in output.terms.items():
            _check_scalar_finite_host(f"terms.{term_name}", term_val)


def check_loss_comparability(a: LossMetadata, b: LossMetadata) -> bool:
    """Return True iff two ``LossMetadata`` objects define a comparable scoring scale."""
    return (
        a.loss_id == b.loss_id
        and a.loss_version == b.loss_version
        and a.comparability_scope == b.comparability_scope
        and a.direction == b.direction
        and canonical_typed_json_equal(a.params, b.params)
    )


class FunctionalLoss(LossProtocol):
    """Lightweight adapter turning a pure callable + ``LossMetadata`` into a ``LossProtocol``."""

    def __init__(
        self,
        metadata: LossMetadata,
        fn: Callable[[LossInput], tuple[FloatArray, Mapping[str, FloatArray]]],
    ) -> None:
        validate_loss_metadata(metadata)
        self._metadata = metadata
        self._fn = fn

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        total_loss, terms = self._fn(loss_input)
        out = LossOutput(
            total_loss=total_loss,
            terms=dict(terms),
            metadata=self._metadata,
        )
        validate_loss_output(out, expected_metadata=self._metadata, check_finite=False)
        return out


def compute_loss(
    loss_fn: LossProtocol,
    loss_input: LossInput,
    *,
    expected_dtype: Any | None = None,
    check_finite: bool = False,
) -> LossOutput:
    """Execute a validated ``LossProtocol`` and verify its ``LossOutput`` contract."""
    expected_meta = validate_loss_protocol(loss_fn)
    out = loss_fn.compute(loss_input)
    validate_loss_output(
        out,
        expected_metadata=expected_meta,
        expected_dtype=expected_dtype,
        check_finite=check_finite,
    )
    return out


def extract_host_loss_scalars(output: LossOutput) -> tuple[float, dict[str, float]]:
    """Detach scalar loss & term values to pure Python floats on host with finiteness checks."""
    validate_loss_output(output, check_finite=False)
    total = _check_scalar_finite_host("total_loss", output.total_loss)
    terms = {
        k: _check_scalar_finite_host(f"terms.{k}", v)
        for k, v in output.terms.items()
    }
    return total, terms


def build_pure_hard_loss_input(
    *,
    states: Mapping[StateId, StateLossView],
    loss_cfg: Mapping[str, Any],
) -> LossInput:
    """Construct a pure-hard ``LossInput`` for ``EvalProtocol`` / standalone ``score``.

    Leave out continuous variables, soft probabilities and schedule
    parameters so ranking depends only on the discrete candidate and
    the evaluation protocol.
    """
    return LossInput(
        states=states,
        design_vars=None,
        seq_rep=None,
        sched_params={},
        loss_cfg=dict(loss_cfg),
    )


# ---------------------------------------------------------------------------
# Shared PrecisionPolicy validation helpers (no top-level JAX or NumPy imports)
# ---------------------------------------------------------------------------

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


def _is_pos_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _fail_msa(
    code: ErrorCode,
    phase: str,
    field: str,
    message: str,
    *,
    related_ids: Mapping[str, str] | None = None,
) -> None:
    raise HallucinationLabError(
        Diagnostic(code=code, phase=phase, field=field, impact=message, message=message, related_ids=dict(related_ids or {}))
    )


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
        _fail_msa(ErrorCode.CONTRACT, phase, "adapter.msa_sampling", f"Adapter msa_sampling must be in {sorted(VALID_MSA_SAMPLING_MODES)}, got {raw_mode!r}.")
    if not check_match:
        return
    if expected_msa_sampling == "fixed":
        if raw_mode != "fixed":
            _fail_msa(mismatch_code, phase, "adapter.msa_sampling", f"Fixed MSA mode requires adapter.msa_sampling='fixed', got {raw_mode!r}; silent AF3 fallback is forbidden.")
    elif raw_mode not in (None, "af3"):
        _fail_msa(mismatch_code, phase, "adapter.msa_sampling", f"Adapter msa_sampling={raw_mode!r} disagrees with expected 'af3'.")
    if raw_mode is not None and expected_num_msa is not None:
        raw_num = getattr(adapter, "num_msa", None)
        if raw_num is not None:
            if not _is_pos_int(raw_num):
                _fail_msa(ErrorCode.CONTRACT, phase, "adapter.num_msa", f"Adapter num_msa must be int >= 1, got {raw_num!r}.")
            if int(raw_num) != int(expected_num_msa):
                _fail_msa(mismatch_code, phase, "adapter.num_msa", f"Adapter num_msa={raw_num} disagrees with configured budget {expected_num_msa}.")


def validate_adapter_compute_backend(
    adapter: Any,
    *,
    expected_compute_backend: ComputeBackend,
    phase: str = "backend",
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
    check_match: bool = True,
) -> ComputeBackend:
    """Validate adapter ``compute_backend`` against expected backend (never silent fallback)."""
    if not isinstance(expected_compute_backend, str) or expected_compute_backend not in VALID_COMPUTE_BACKENDS:
        _fail_msa(
            ErrorCode.CONTRACT,
            phase,
            "model.compute_backend",
            f"compute_backend must be in {sorted(VALID_COMPUTE_BACKENDS)}, got {expected_compute_backend!r}.",
        )
    raw_cb = getattr(adapter, "compute_backend", None)
    if raw_cb is not None and (not isinstance(raw_cb, str) or raw_cb not in VALID_COMPUTE_BACKENDS):
        _fail_msa(
            ErrorCode.CONTRACT,
            phase,
            "adapter.compute_backend",
            f"Adapter compute_backend must be in {sorted(VALID_COMPUTE_BACKENDS)}, got {raw_cb!r}.",
        )
    if not check_match:
        return "native" if raw_cb is None else raw_cb  # type: ignore[return-value]
    if expected_compute_backend != "native":
        if raw_cb != expected_compute_backend:
            _fail_msa(
                mismatch_code,
                phase,
                "adapter.compute_backend",
                f"Configured compute_backend={expected_compute_backend!r} requires adapter.compute_backend="
                f"{expected_compute_backend!r}, got {raw_cb!r}; silent fallback to native is forbidden.",
            )
    elif raw_cb not in (None, "native"):
        _fail_msa(
            mismatch_code,
            phase,
            "adapter.compute_backend",
            f"Adapter compute_backend={raw_cb!r} disagrees with expected 'native'.",
        )
    return "native" if raw_cb is None else raw_cb  # type: ignore[return-value]


def validate_adapter_execution_mode(
    adapter: Any,
    *,
    expected_execution_mode: ExecutionMode,
    phase: str = "backend",
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
    check_match: bool = True,
) -> ExecutionMode:
    """Validate adapter ``execution_mode`` against configured expectation (no silent switch)."""
    if not isinstance(expected_execution_mode, str) or expected_execution_mode not in VALID_EXECUTION_MODES:
        _fail_msa(
            ErrorCode.CONTRACT,
            phase,
            "model.execution_mode",
            f"execution_mode must be in {sorted(VALID_EXECUTION_MODES)}, got {expected_execution_mode!r}.",
        )
    raw_em = getattr(adapter, "execution_mode", None)
    if raw_em is not None and (not isinstance(raw_em, str) or raw_em not in VALID_EXECUTION_MODES):
        _fail_msa(
            ErrorCode.CONTRACT,
            phase,
            "adapter.execution_mode",
            f"Adapter execution_mode must be in {sorted(VALID_EXECUTION_MODES)}, got {raw_em!r}.",
        )
    if not check_match:
        return "auto" if raw_em is None else raw_em  # type: ignore[return-value]
    if expected_execution_mode != "auto":
        if raw_em != expected_execution_mode:
            _fail_msa(
                mismatch_code,
                phase,
                "adapter.execution_mode",
                f"Configured execution_mode={expected_execution_mode!r} requires adapter.execution_mode="
                f"{expected_execution_mode!r}, got {raw_em!r}; refusing silent execution_mode mismatch.",
            )
    elif raw_em not in (None, "auto"):
        _fail_msa(
            mismatch_code,
            phase,
            "adapter.execution_mode",
            f"Adapter execution_mode={raw_em!r} disagrees with expected 'auto'.",
        )
    return "auto" if raw_em is None else raw_em  # type: ignore[return-value]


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
        _fail_msa(
            ErrorCode.CONTRACT,
            phase,
            "adapter.implementation",
            f"expected_implementation must be one of {sorted(VALID_IMPLEMENTATIONS)}, got {expected_implementation!r}.",
        )
    raw_impl = getattr(adapter, "implementation", None)
    if raw_impl is not None and (not isinstance(raw_impl, str) or raw_impl not in VALID_IMPLEMENTATIONS):
        _fail_msa(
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
        _fail_msa(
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
        _fail_msa(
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
        _fail_msa(
            ErrorCode.CONTRACT,
            phase,
            "adapter.cuda_grad_precision",
            "Adapter exposed invalid or inconsistent cuda_grad_precision metadata.",
        )
    if expected_implementation not in CUDA_IMPLEMENTATIONS:
        if check_match and inferred is not None:
            _fail_msa(
                mismatch_code,
                phase,
                "adapter.cuda_grad_precision",
                "Adapter cuda_grad_precision is incompatible with non-CUDA implementation.",
            )
        return None
    eff_expected = expected_norm or default_cuda_grad_precision_for_implementation(expected_implementation)
    if check_match and inferred != eff_expected:
        _fail_msa(
            mismatch_code,
            phase,
            "adapter.cuda_grad_precision",
            "Adapter cuda_grad_precision disagrees with configured expectation.",
        )
    return inferred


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
    if expected_msa_sampling is not None and (not isinstance(expected_msa_sampling, str) or expected_msa_sampling not in VALID_MSA_SAMPLING_MODES):
        _fail_msa(ErrorCode.CONFIG, phase, "model.msa_sampling", f"model.msa_sampling must be in {sorted(VALID_MSA_SAMPLING_MODES)}, got {expected_msa_sampling!r}.")
    if expected_num_msa is not None and not _is_pos_int(expected_num_msa):
        _fail_msa(ErrorCode.CONFIG, phase, "model.num_msa", f"model.num_msa must be int >= 1, got {expected_num_msa!r}.")

    modes: set[str] = set()
    budgets: set[int | None] = set()
    for sid in sorted(prepared.state_statics.keys()):
        bg = prepared.state_statics[sid].background_msa
        mode = getattr(bg, "msa_sampling", "af3")
        if not isinstance(mode, str) or mode not in VALID_MSA_SAMPLING_MODES:
            _fail_msa(ErrorCode.CONTRACT, phase, "model.msa_sampling", f"State {sid!r} unsupported msa_sampling={mode!r}.", related_ids={"state_id": sid})
        modes.add(mode)
        if mode != "fixed":
            budgets.add(None)
            continue
        budget = getattr(bg, "msa_budget", None)
        sel_dig = getattr(bg, "msa_selection_digest", None)
        if not _is_pos_int(budget) or getattr(bg, "selected_row_indices", None) is None or not isinstance(sel_dig, str) or not sel_dig.strip() or int(bg.msa_bucket) != int(budget):
            _fail_msa(ErrorCode.INTEGRITY, phase, "model.msa_sampling", f"State {sid!r} fixed background_msa has incomplete or mismatched budget/provenance.", related_ids={"state_id": sid})
        if check_layout:
            import numpy as np  # noqa: PLC0415

            mask_arr = np.asarray(bg.msa_mask, dtype=bool)
            if mask_arr.ndim != 2 or mask_arr.shape[0] != int(budget):
                _fail_msa(ErrorCode.INTEGRITY, phase, "model.msa_sampling", f"State {sid!r} fixed msa_mask shape {mask_arr.shape} disagrees with budget {budget}.", related_ids={"state_id": sid})
            row_valid = np.any(mask_arr, axis=-1)
            if row_valid.size > 1 and bool(np.any((~row_valid[:-1]) & row_valid[1:])):
                _fail_msa(ErrorCode.INTEGRITY, phase, "model.msa_sampling", f"State {sid!r} fixed msa_mask has padding rows preceding valid rows.", related_ids={"state_id": sid})
        budgets.add(int(budget))

    if len(modes) > 1:
        _fail_msa(ErrorCode.CONTRACT, phase, "model.msa_sampling", f"PreparedProblem mixes msa_sampling modes: {sorted(modes)}.")
    prepared_mode: MsaSamplingMode = next(iter(modes)) if modes else "af3"  # type: ignore[assignment]
    if prepared_mode == "fixed" and len(budgets) > 1:
        _fail_msa(ErrorCode.CONTRACT, phase, "model.num_msa", f"PreparedProblem mixes fixed MSA budgets: {sorted(b for b in budgets if b is not None)}.")
    prepared_budget: int | None = next(iter(budgets)) if budgets else None

    if expected_msa_sampling is not None and prepared_mode != expected_msa_sampling:
        _fail_msa(mismatch_code, phase, "model.msa_sampling", f"PreparedProblem msa_sampling={prepared_mode!r} != configured {expected_msa_sampling!r}.")
    if prepared_mode == "fixed" and expected_num_msa is not None and prepared_budget != int(expected_num_msa):
        _fail_msa(mismatch_code, phase, "model.num_msa", f"PreparedProblem fixed msa_budget={prepared_budget} != configured model.num_msa={expected_num_msa}.")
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
