"""Validate and evaluate a caller-supplied loss.

A training loss may read variables, bound representations and outputs
from multiple states. Discrete evaluation only sees the candidate under
its fixed evaluation protocol. Check declared terms and metadata at both
boundaries so comparisons across steps have a consistent meaning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
from typing import Any, Callable, Mapping

from hallucination_lab.contracts import (
    DiffDeclaration,
    ErrorCode,
    FloatArray,
    LossInput,
    LossMetadata,
    LossOutput,
    LossProtocol,
    StateId,
    StateLossView,
    canonical_typed_json_equal,
)
from hallucination_lab.contracts.base import make_error
from hallucination_lab.engine.adapter_checks import _normalize_dtype_name

_metadata_error = partial(make_error, ErrorCode.CONTRACT, "loss.metadata")
_output_error = partial(make_error, ErrorCode.CONTRACT, "loss.output")


def _is_non_blank_str(value: Any) -> bool:
    return isinstance(value, str) and not isinstance(value, Enum) and bool(value.strip())


def validate_loss_metadata(metadata: LossMetadata) -> None:
    if not isinstance(metadata, LossMetadata):
        raise _metadata_error("metadata", "Expected LossMetadata.")
    for field in ("loss_id", "loss_version", "comparability_scope"):
        if not _is_non_blank_str(getattr(metadata, field)):
            raise _metadata_error(field, f"{field} must be a nonblank string.")
    if metadata.direction not in ("minimize", "maximize"):
        raise _metadata_error("direction", "Expected minimize or maximize.")
    if not isinstance(metadata.diff_declaration, DiffDeclaration):
        raise _metadata_error("diff_declaration", "Expected DiffDeclaration.")
    if not isinstance(metadata.term_descriptions, Mapping) or not all(
        _is_non_blank_str(key) and _is_non_blank_str(value)
        for key, value in metadata.term_descriptions.items()
    ):
        raise _metadata_error("term_descriptions", "Term names and descriptions must be nonblank strings.")
    # LossMetadata already froze and checked the JSON values at construction.
    if not isinstance(metadata.params, Mapping):
        raise _metadata_error("params", "Loss parameters must be a mapping.")


def validate_loss_protocol(loss_fn: Any) -> LossMetadata:
    if not callable(getattr(loss_fn, "compute", None)):
        raise _metadata_error("loss_fn", "Expected a loss with metadata and compute.")
    meta = getattr(loss_fn, "metadata", None)
    validate_loss_metadata(meta)
    return meta


def _check_scalar_finite_host(name: str, value: Any) -> float:
    scalar = float(value)
    if not math.isfinite(scalar):
        raise make_error(
            ErrorCode.EXECUTION,
            "loss.output",
            name,
            f"{name} is non-finite ({scalar!r}).",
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
        raise _output_error(
            "loss_output",
            f"Expected LossOutput, got {type(output).__name__}.",
            impact="Loss.compute returned an invalid object.",
        )

    if isinstance(expected_metadata, CallbackMetadata):
        expected_metadata = expected_metadata.with_terms(output.terms)
    if expected_metadata is None:
        validate_loss_metadata(output.metadata)
    elif output.metadata is not expected_metadata:
        if output.metadata != expected_metadata or not canonical_typed_json_equal(
            output.metadata.params, expected_metadata.params
        ):
            raise _output_error("metadata", "LossOutput.metadata must match loss_fn.metadata.")
    if output.terms.keys() != output.metadata.term_descriptions.keys():
        raise _output_error("terms", "Loss terms must match the declared term names.")
    for name, value in [("total_loss", output.total_loss), *output.terms.items()]:
        if getattr(value, "shape", None) != ():
            raise _output_error(name, f"{name} must have scalar shape ().")
        if expected_dtype is not None:
            actual = _normalize_dtype_name(getattr(value, "dtype", None))
            if actual != _normalize_dtype_name(expected_dtype):
                raise _output_error(f"{name}.dtype", f"{name}: expected {expected_dtype}, got {actual}.")
        if check_finite:
            _check_scalar_finite_host(name, value)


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
    total = _check_scalar_finite_host("total_loss", output.total_loss)
    terms = {k: _check_scalar_finite_host(f"terms.{k}", v) for k, v in output.terms.items()}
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
