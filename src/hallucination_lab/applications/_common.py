"""Constants and scalar checks used by the task definitions and their losses."""

from __future__ import annotations

from functools import partial
from typing import Any, Final, Sequence
import math

from hallucination_lab.contracts import DiffDeclaration, ErrorCode, LossMetadata
from hallucination_lab.engine.alphabet import AA_ALPHABET_AF3 as AF3_CANONICAL_AA
from hallucination_lab.contracts.base import make_error

cfg_err = partial(make_error, ErrorCode.CONFIG)
contract_err = partial(make_error, ErrorCode.CONTRACT)

AF3_AA_SET: Final[frozenset[str]] = frozenset(AF3_CANONICAL_AA)

AF3_DISTOGRAM_FIRST_EDGE_A: Final[float] = 2.3125
AF3_DISTOGRAM_BIN_WIDTH_A: Final[float] = 0.3125
AF3_DISTOGRAM_NUM_EDGES: Final[int] = 63
AF3_DISTOGRAM_NUM_BINS: Final[int] = 64
AF3_DISTOGRAM_EDGES_A: Final[tuple[float, ...]] = tuple(
    AF3_DISTOGRAM_FIRST_EDGE_A + AF3_DISTOGRAM_BIN_WIDTH_A * i
    for i in range(AF3_DISTOGRAM_NUM_EDGES)
)
AF3_DISTOGRAM_LAST_EDGE_A: Final[float] = AF3_DISTOGRAM_EDGES_A[-1]

UNSET: Final[object] = object()


def pos_int(value: Any, field: str, phase: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise cfg_err(phase, field, f"{field} must be a positive integer, got {value!r}.")
    return int(value)


def nonneg_int(value: Any, field: str, phase: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise cfg_err(phase, field, f"{field} must be a non-negative integer, got {value!r}.")
    return int(value)


def pos_float(value: Any, field: str, phase: str, *, max_val: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise cfg_err(phase, field, f"{field} must be a finite number > 0, got {value!r}.")
    fval = float(value)
    if max_val is not None and fval > max_val:
        raise cfg_err(phase, field, f"{field} must be <= {max_val}, got {fval!r}.")
    return fval


def positive_weights(values, count, field, phase):
    if values is None:
        return None
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) != count:
        raise cfg_err(phase, field, f"{field} must contain {count} positive weights.")
    return [pos_float(value, f"{field}[{i}]", phase) for i, value in enumerate(values)]


def nonneg_float(value: Any, field: str, phase: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise cfg_err(phase, field, f"{field} must be a finite number >= 0, got {value!r}.")
    return float(value)


def finite_float(value: Any, field: str, phase: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise cfg_err(phase, field, f"{field} must be a finite number, got {value!r}.")
    return float(value)


def unique_pos_ints(seq: Any, field: str, phase: str, *, allow_empty: bool = False) -> list[int]:
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
        raise cfg_err(phase, field, f"{field} must be a list of 1-based positive integers.")
    out: list[int] = []
    seen: set[int] = set()
    for i, item in enumerate(seq):
        v = pos_int(item, f"{field}[{i}]", phase)
        if v in seen:
            raise cfg_err(phase, f"{field}[{i}]", f"Duplicate 1-based residue index {v} in {field}.")
        seen.add(v)
        out.append(v)
    if not out and not allow_empty:
        raise cfg_err(phase, field, f"{field} must not be empty.")
    return out


def resolve_state_id(
    state_id: str | None,
    *,
    preset_state_id: str | None,
    custom_default: str,
    phase: str,
) -> str:
    if state_id is not None:
        if not isinstance(state_id, str) or not state_id.strip():
            raise cfg_err(phase, "state_id", f"state_id must be a non-empty string, got {state_id!r}.")
        return state_id.strip()
    return preset_state_id if preset_state_id is not None else custom_default


def validate_aa_sequence(seq: Any, field: str, phase: str) -> str:
    if not isinstance(seq, str) or not seq.strip():
        raise cfg_err(phase, field, f"{field} must be a non-empty standard 20-AA sequence.")
    clean = seq.strip()
    bad = sorted({ch for ch in clean if ch not in AF3_AA_SET})
    if bad:
        raise cfg_err(phase, field, f"{field} contains non-standard amino acid(s): {bad}.")
    return clean


def loss_metadata(loss_id, params, descriptions):
    return LossMetadata(
        loss_id=loss_id,
        loss_version="1.0.0",
        params=params,
        term_descriptions=descriptions,
        direction="minimize",
        comparability_scope=f"{loss_id}.v1",
        diff_declaration=DiffDeclaration(diff_kind="analytic"),
    )
