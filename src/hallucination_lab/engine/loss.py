"""Validate and evaluate a caller-supplied loss.

A training loss may read variables, bound representations and outputs
from multiple states. Discrete evaluation only sees the candidate under
its fixed evaluation protocol. Check declared terms and metadata at both
boundaries so comparisons across steps have a consistent meaning.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import Any, Callable, Mapping

from hallucination_lab.contracts import (
    Diagnostic,
    DiffDeclaration,
    ErrorCode,
    FloatArray,
    HallucinationLabError,
    LossInput,
    LossMetadata,
    LossOutput,
    LossProtocol,
    StateId,
    StateLossView,
    canonical_typed_json_equal,
    validate_canonical_json_mapping,
)
from hallucination_lab.engine.adapter_checks import _normalize_dtype_name


def _is_non_blank_str(value: Any) -> bool:
    return isinstance(value, str) and not isinstance(value, Enum) and bool(value.strip())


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
        if not _is_non_blank_str(val):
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
        if not _is_non_blank_str(term_name):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="loss.metadata",
                    field="term_descriptions",
                    impact="Invalid term name in LossMetadata.",
                    message="Term name must be a non-empty non-blank str.",
                )
            )
        if not _is_non_blank_str(desc):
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
    import numpy as np  # noqa: PLC0415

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


@dataclass(frozen=True, kw_only=True)
class CallbackMetadata(LossMetadata):
    """Infer a callback's term names once, without a separate trial evaluation."""

    pending: bool = True

    def with_terms(self, terms: Mapping[str, Any]) -> CallbackMetadata:
        if not self.pending:
            return self
        names = {key: key for key in terms}
        names.update(self.term_descriptions)
        return replace(self, term_descriptions=names, pending=False)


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
    if isinstance(expected_metadata, CallbackMetadata):
        expected_metadata = expected_metadata.with_terms(output.terms)
    if expected_metadata is not None and (
        output.metadata != expected_metadata
        or not canonical_typed_json_equal(output.metadata.params, expected_metadata.params)
    ):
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
