"""Primitive, section, and built-in optimizer precision validators for v1 configs.

All validators are pure stdlib + ``contracts`` + ``_config_schema`` and collect
diagnostics into ``_ErrorCollector`` for deterministic field-ordered reporting.
"""

from __future__ import annotations

import datetime
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any, Final, Literal, Mapping

from hallucination_lab._config_schema import (
    BUILTIN_OPTIMIZER_IDS,
    _AA_SET,
    _ALLOWED_ATOMIC_MODES,
    _ALLOWED_BIAS_PLACEMENTS,
    _ALLOWED_CHAIN_KINDS,
    _ALLOWED_CONSTANT_SEQ_REP_MODES,
    _ALLOWED_CURVE_KINDS,
    _ALLOWED_DIRECTIONS,
    _ALLOWED_DISCRETE_PROJ_MODES,
    _ALLOWED_ENDPOINT_CONVENTIONS,
    _ALLOWED_EVAL_RNG_POLICIES,
    _ALLOWED_FLASH_ATTN_IMPLS,
    _ALLOWED_FLOAT_DTYPES,
    _ALLOWED_GRAD_NORM_SCOPES,
    _ALLOWED_INIT_MODES,
    _ALLOWED_LIGAND_KINDS,
    _ALLOWED_MATMUL_PRECISIONS,
    _ALLOWED_MODEL_BACKENDS,
    _ALLOWED_RECYCLE_GRAD_MODES,
    _ALLOWED_SCHEDULE_KINDS,
    _ALLOWED_SEQ_CHANNEL_SOURCES,
    _ALLOWED_SEQ_REP_MODES,
    _ALLOWED_STE_BACKENDS,
    _ALLOWED_TERMINAL_RULES,
    _ALLOWED_VJP_MODES,
    _ALLOWED_WEIGHT_STORAGE_DTYPES,
    _BUILTIN_ADAM_DEFAULTS,
    _BUILTIN_SGD_DEFAULTS,
    _LIGAND_CHAIN_KEYS,
    _PHASE_CURVE_BOUNDS,
    _PROTEIN_CHAIN_KEYS,
    _TOP_LEVEL_SECTIONS,
    _append_source_index,
    _append_source_key,
    _invalid_path_message,
    _schema_children,
    _schema_default,
)
from hallucination_lab.contracts import (
    Diagnostic,
    ErrorCode,
    HallucinationLabError,
    VALID_COMPUTE_BACKENDS,
    VALID_CUDA_GRAD_PRECISIONS,
    VALID_EXECUTION_MODES,
    VALID_IMPLEMENTATIONS,
    VALID_MSA_SAMPLING_MODES,
    VALID_PRECISION_TIERS,
    validate_path_value,
)

# ---------------------------------------------------------------------------
# Error helpers, phase error collector & deterministic sorting
# ---------------------------------------------------------------------------

def _config_error(field: str, message: str, *, phase: str = "config") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONFIG,
            phase=phase,
            field=field,
            impact="Invalid configuration rejected before execution.",
            message=message,
        )
    )


def _usage_error(field: str, message: str, *, phase: str = "usage") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.USAGE,
            phase=phase,
            field=field,
            impact="Invalid request or command arguments.",
            message=message,
        )
    )


def _read_error(
    field: str,
    message: str,
    *,
    reason: str,
    phase: str = "read",
) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.READ,
            phase=phase,
            field=field,
            impact="Required source path is missing or unreadable.",
            message=message,
            related_ids={"reason": reason},
        )
    )


class _ErrorCollector:
    """Collects CONFIG diagnostics in one phase and raises the lexicographically first field."""

    def __init__(self, phase: str) -> None:
        self.phase = phase
        self._items: list[tuple[str, int, HallucinationLabError]] = []
        self._source_path_blockers: list[str] = []

    def add(
        self,
        field: str,
        message: str,
        *,
        sort_key: str | None = None,
        cause: BaseException | None = None,
    ) -> None:
        err = _config_error(field, message, phase=self.phase)
        if cause is not None:
            err.__cause__ = cause
        self._items.append((field if sort_key is None else sort_key, len(self._items), err))

    def add_error(
        self,
        err: HallucinationLabError,
        *,
        sort_key: str | None = None,
    ) -> None:
        field = err.diagnostic.field or ""
        self._items.append((field if sort_key is None else sort_key, len(self._items), err))

    def mark_source_path_blocker(self, path: str) -> None:
        self._source_path_blockers.append(path)

    @property
    def source_path_blockers(self) -> tuple[str, ...]:
        return tuple(self._source_path_blockers)

    def raise_first(self) -> None:
        if self._items:
            self._items.sort(key=lambda item: (item[0], item[1]))
            raise self._items[0][2]


def _is_int_str_digits_limit_error(exc: ValueError) -> bool:
    """Return True iff ``exc`` is CPython's ``int_max_str_digits`` conversion limit ValueError."""
    msg = str(exc)
    return "Exceeds the limit" in msg and "integer string conversion" in msg


def _exceeds_int_str_digits_limit(value: int) -> bool:
    """Return True iff ``value`` cannot be decimal-serialized under ``sys.get_int_max_str_digits()``."""
    limit = sys.get_int_max_str_digits()
    if limit <= 0:
        return False
    # Exact integer bounds: 2**(3*limit) = 8**limit < 10**limit < 16**limit = 2**(4*limit).
    bits = value.bit_length()
    if bits < limit * 3:
        return False
    if bits > limit * 4:
        return True
    try:
        str(value)
    except ValueError as exc:
        if _is_int_str_digits_limit_error(exc):
            return True
        raise
    return False


def _safe_sort_key(key: Any) -> tuple[str, str]:
    if isinstance(key, int) and not isinstance(key, bool) and _exceeds_int_str_digits_limit(key):
        sign = "-" if key < 0 else "+"
        return (f"<int_over_limit:{sign}:{key.bit_length():012d}:{hex(abs(key))}>", type(key).__name__)
    return (str(key), type(key).__name__)


def _safe_sorted_items(mapping: Mapping[Any, Any]) -> list[tuple[Any, Any]]:
    """Sort arbitrary mapping entries deterministically without bare TypeError on mixed key types."""
    return sorted(mapping.items(), key=lambda kv: _safe_sort_key(kv[0]))


# ---------------------------------------------------------------------------
# Strict primitive & nested validators (error-collecting, safe diagnostics)
# ---------------------------------------------------------------------------

_INVALID: Final[object] = object()


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _safe_to_finite_float(v: Any) -> float | None:
    """Convert non-bool int/float to finite IEEE-754 float64, returning None on non-finite or OverflowError."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        fv = float(v)
    except OverflowError:
        return None
    return fv if math.isfinite(fv) else None


def _is_finite_number(v: Any) -> bool:
    return _safe_to_finite_float(v) is not None


def _check_mapping(val: Any, field: str, errs: _ErrorCollector) -> Mapping[Any, Any] | None:
    if not isinstance(val, Mapping):
        errs.add(field, f"{field} must be a mapping/table, got {type(val).__name__}.")
        return None
    return val


def _check_section_keys(
    mapping: Mapping[Any, Any],
    allowed: frozenset[str],
    prefix: str,
    errs: _ErrorCollector,
) -> list[str]:
    """Validate mapping keys (strict str, no unknown keys) and return valid sorted known keys."""
    valid_known: list[str] = []
    for k, _ in _safe_sorted_items(mapping):
        if not isinstance(k, str) or not k:
            target_field = prefix or "config"
            errs.add(target_field, f"{target_field} keys must be non-empty strings, got {type(k).__name__}.")
            continue
        if k not in allowed:
            full_field = f"{prefix}.{k}" if prefix else k
            fallback_loc = "overrides" if errs.phase == "config.overrides" else "config"
            safe_loc = prefix or fallback_loc
            errs.add(
                safe_loc,
                f"Unknown configuration field in '{safe_loc}'.",
                sort_key=full_field,
            )
            continue
        valid_known.append(k)
    return valid_known


def _check_bool(val: Any, field: str, errs: _ErrorCollector) -> Any:
    if not isinstance(val, bool):
        errs.add(field, f"{field} must be bool, got {type(val).__name__}.")
        return _INVALID
    return val


def _check_int(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
    nullable: bool = False,
) -> Any:
    if val is None and nullable:
        return None
    if not _is_int(val):
        errs.add(field, f"{field} must be int, got {type(val).__name__}.")
        return _INVALID
    iv = int(val)
    if _exceeds_int_str_digits_limit(iv):
        errs.add(field, f"{field} exceeds the supported integer decimal digit limit.")
        return _INVALID
    if min_val is not None and iv < min_val:
        errs.add(field, f"{field} must be >= {min_val}.")
        return _INVALID
    if max_val is not None and iv > max_val:
        errs.add(field, f"{field} must be <= {max_val}.")
        return _INVALID
    return iv


def _check_float(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    min_val: float | None = None,
    min_exclusive: bool = False,
    max_val: float | None = None,
    max_exclusive: bool = False,
    nullable: bool = False,
) -> Any:
    if val is None and nullable:
        return None
    if isinstance(val, float) and not math.isfinite(val):
        errs.add(field, f"{field} must be a finite real number (got non-finite float).")
        return _INVALID
    if isinstance(val, int) and not isinstance(val, bool):
        fv = _safe_to_finite_float(val)
        if fv is None:
            errs.add(field, f"{field} integer value overflows IEEE-754 float64 range.")
            return _INVALID
    else:
        fv = _safe_to_finite_float(val)
        if fv is None:
            errs.add(field, f"{field} must be a finite real number, got {type(val).__name__}.")
            return _INVALID
    if min_val is not None:
        if (min_exclusive and fv <= min_val) or (not min_exclusive and fv < min_val):
            op = ">" if min_exclusive else ">="
            errs.add(field, f"{field} must be {op} {min_val}.")
            return _INVALID
    if max_val is not None:
        if (max_exclusive and fv >= max_val) or (not max_exclusive and fv > max_val):
            op = "<" if max_exclusive else "<="
            errs.add(field, f"{field} must be {op} {max_val}.")
            return _INVALID
    return fv


def _check_str(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    non_empty: bool = True,
    allowed: frozenset[str] | None = None,
    nullable: bool = False,
) -> Any:
    if val is None and nullable:
        return None
    if not isinstance(val, str):
        errs.add(field, f"{field} must be str, got {type(val).__name__}.")
        return _INVALID
    if non_empty and not val.strip():
        errs.add(field, f"{field} must be a non-empty string.")
        return _INVALID
    if allowed is not None and val not in allowed:
        errs.add(field, f"{field} must be one of {sorted(allowed)}.")
        return _INVALID
    return val


def _check_path_str(
    val: Any,
    field: str,
    origin_dir: Path,
    errs: _ErrorCollector,
    *,
    nullable: bool = False,
    sort_key: str | None = None,
) -> Any:
    if val is None and nullable:
        return None
    raw, reason = validate_path_value(val)
    if reason is not None or raw is None:
        errs.add(field, _invalid_path_message(field, val, reason or "type"), sort_key=sort_key)
        errs.mark_source_path_blocker(field)
        return _INVALID
    p = Path(raw)
    if p.is_absolute():
        return os.path.abspath(str(p))
    return os.path.abspath(str(origin_dir / p))


def _check_json_finite(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    _sort_prefix: str | None = None,
) -> Any:
    skey = field if _sort_prefix is None else _sort_prefix
    if val is None or isinstance(val, (bool, str)):
        return val
    if isinstance(val, int):
        if _exceeds_int_str_digits_limit(val):
            errs.add(field, f"{field} integer exceeds the supported decimal digit limit.", sort_key=skey)
            return _INVALID
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            errs.add(field, f"{field} must contain finite numbers only.", sort_key=skey)
            return _INVALID
        return val
    if isinstance(val, datetime.date) and not isinstance(val, datetime.datetime):
        return val.isoformat()
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        ok = True
        for k, v in _safe_sorted_items(val):
            if not isinstance(k, str) or not k:
                errs.add(
                    field,
                    f"{field} keys must be non-empty strings, got {type(k).__name__}.",
                    sort_key=skey,
                )
                ok = False
                continue
            cv = _check_json_finite(v, field, errs, _sort_prefix=_append_source_key(skey, k))
            if cv is _INVALID:
                ok = False
            else:
                out[k] = cv
        return out if ok else _INVALID
    if isinstance(val, (list, tuple)):
        out_list: list[Any] = []
        ok = True
        for i, v in enumerate(val):
            cv = _check_json_finite(v, field, errs, _sort_prefix=_append_source_index(skey, i))
            if cv is _INVALID:
                ok = False
            else:
                out_list.append(cv)
        return out_list if ok else _INVALID
    errs.add(
        field,
        f"{field} contains unsupported non-JSON data type {type(val).__name__}.",
        sort_key=skey,
    )
    return _INVALID


def _check_aa_bias(val: Any, field: str, errs: _ErrorCollector) -> Any:
    """Validate ``aa_bias`` against CONFIG_SCHEMA & contracts (global (20,) or per-var (L_v, 20), or null).

    Preserves exact Python IEEE-754 float64 values (no float32 truncation) and
    never rejects legal non-empty string VarId keys or empty mapping ``{}``.
    """
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        if len(val) != 20:
            errs.add(field, f"{field} global bias vector must have exact length 20 (got {len(val)}).")
            return _INVALID
        out_vec: list[float] = []
        ok = True
        for idx, elem in enumerate(val):
            if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                errs.add(
                    f"{field}[{idx}]",
                    f"{field}[{idx}] must be a finite number (not bool), got {type(elem).__name__}.",
                )
                ok = False
                continue
            fval = _safe_to_finite_float(elem)
            if fval is None:
                errs.add(f"{field}[{idx}]", f"{field}[{idx}] must be a finite float64-representable number.")
                ok = False
                continue
            out_vec.append(fval)
        return out_vec if ok else _INVALID
    if isinstance(val, Mapping):
        out_map: dict[str, list[list[float]]] = {}
        ok = True
        for k, rows in _safe_sorted_items(val):
            if not isinstance(k, str) or not k.strip():
                errs.add(field, f"{field} keys must be non-empty strings, got {type(k).__name__}.")
                ok = False
                continue
            vsort = f"{field}.{k}"
            if not isinstance(rows, (list, tuple)) or len(rows) == 0:
                errs.add(field, f"{field} entry must be a non-empty 2D sequence of shape (L_v, 20).", sort_key=vsort)
                ok = False
                continue
            norm_rows: list[list[float]] = []
            var_ok = True
            for r_idx, row in enumerate(rows):
                rsort = f"{vsort}[{r_idx}]"
                if not isinstance(row, (list, tuple)) or len(row) != 20:
                    errs.add(field, f"{field} row {r_idx} must be a 20-element finite numeric vector.", sort_key=rsort)
                    var_ok = False
                    continue
                norm_row: list[float] = []
                row_ok = True
                for c_idx, elem in enumerate(row):
                    if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                        errs.add(
                            field,
                            f"{field} entry at [{r_idx}][{c_idx}] must be a finite number (not bool), got {type(elem).__name__}.",
                            sort_key=f"{rsort}[{c_idx}]",
                        )
                        row_ok = False
                        continue
                    fval = _safe_to_finite_float(elem)
                    if fval is None:
                        errs.add(field, f"{field} entry at [{r_idx}][{c_idx}] must be a finite float64-representable number.", sort_key=f"{rsort}[{c_idx}]")
                        row_ok = False
                        continue
                    norm_row.append(fval)
                if row_ok:
                    norm_rows.append(norm_row)
                else:
                    var_ok = False
            if var_ok:
                out_map[k] = norm_rows
            else:
                ok = False
        return out_map if ok else _INVALID
    errs.add(
        field,
        f"{field} must be a 20-element numeric vector, a per-variable mapping, or null (got {type(val).__name__}).",
    )
    return _INVALID


def _check_allowed_aa_mask(val: Any, field: str, errs: _ErrorCollector) -> Any:
    """Validate ``allowed_aa_mask`` against CONFIG_SCHEMA & contracts (per-var (L_v, 20) bool, or null).

    Never rejects legal non-empty string VarId keys or empty mapping ``{}``;
    requires strict Python bool entries and at least one True per position.
    """
    if val is None:
        return None
    if not isinstance(val, Mapping):
        errs.add(
            field,
            f"{field} must be a per-variable mapping of boolean (L_v, 20) masks or null (got {type(val).__name__}).",
        )
        return _INVALID
    out_map: dict[str, list[list[bool]]] = {}
    ok = True
    for k, rows in _safe_sorted_items(val):
        if not isinstance(k, str) or not k.strip():
            errs.add(field, f"{field} keys must be non-empty strings, got {type(k).__name__}.")
            ok = False
            continue
        vsort = f"{field}.{k}"
        if not isinstance(rows, (list, tuple)) or len(rows) == 0:
            errs.add(field, f"{field} entry must be a non-empty 2D sequence of boolean rows of length 20.", sort_key=vsort)
            ok = False
            continue
        norm_rows: list[list[bool]] = []
        var_ok = True
        for r_idx, row in enumerate(rows):
            rsort = f"{vsort}[{r_idx}]"
            if not isinstance(row, (list, tuple)) or len(row) != 20:
                errs.add(field, f"{field} row {r_idx} must be a 20-element boolean mask row.", sort_key=rsort)
                var_ok = False
                continue
            norm_row: list[bool] = []
            row_ok = True
            for c_idx, elem in enumerate(row):
                if not isinstance(elem, bool):
                    errs.add(
                        field,
                        f"{field} entry at [{r_idx}][{c_idx}] must be a boolean, got {type(elem).__name__}.",
                        sort_key=f"{rsort}[{c_idx}]",
                    )
                    row_ok = False
                    continue
                norm_row.append(elem)
            if row_ok and not any(norm_row):
                errs.add(field, f"{field} row {r_idx} must allow at least one amino acid (at least one true entry).", sort_key=rsort)
                row_ok = False
            if row_ok:
                norm_rows.append(norm_row)
            else:
                var_ok = False
        if var_ok:
            out_map[k] = norm_rows
        else:
            ok = False
    return out_map if ok else _INVALID


_MAX_NESTED_ARRAY_DEPTH: Final[int] = 8


def _walk_nested_typed_array(
    val: Any,
    *,
    field: str,
    sort_prefix: str,
    allow_bool: bool,
    errs: _ErrorCollector,
    _depth: int = 0,
) -> tuple[Any, tuple[int, ...] | None]:
    """Strictly validate a non-empty rectangular nested sequence before any NumPy cast.

    When ``allow_bool=False``: every leaf must be a non-bool finite float64-representable number.
    When ``allow_bool=True``: every leaf must be a Python ``bool`` or finite float64-representable number
    (strictly rejecting strings such as ``"false"``, ``None``, mappings, and arbitrary objects).
    """
    if _depth >= _MAX_NESTED_ARRAY_DEPTH:
        errs.add(
            field,
            f"{field} exceeds maximum supported array nesting depth ({_MAX_NESTED_ARRAY_DEPTH}).",
            sort_key=sort_prefix,
        )
        return _INVALID, None
    if not isinstance(val, (list, tuple)):
        errs.add(
            field,
            f"{field} must be a non-empty rectangular sequence, got {type(val).__name__}.",
            sort_key=sort_prefix,
        )
        return _INVALID, None
    if len(val) == 0:
        errs.add(
            field,
            f"{field} must be a non-empty rectangular array.",
            sort_key=sort_prefix,
        )
        return _INVALID, None

    has_seq = any(isinstance(x, (list, tuple)) for x in val)
    has_leaf = any(not isinstance(x, (list, tuple)) for x in val)
    if has_seq and has_leaf:
        errs.add(
            field,
            f"{field} must have a rectangular array shape (mixed nested sequences and scalars).",
            sort_key=sort_prefix,
        )
        return _INVALID, None

    if has_seq:
        out_rows: list[Any] = []
        expected_sub: tuple[int, ...] | None = None
        ok = True
        for idx, sub in enumerate(val):
            sub_val, sub_shape = _walk_nested_typed_array(
                sub,
                field=field,
                sort_prefix=f"{sort_prefix}[{idx}]",
                allow_bool=allow_bool,
                errs=errs,
                _depth=_depth + 1,
            )
            if sub_val is _INVALID or sub_shape is None:
                ok = False
                continue
            if expected_sub is None:
                expected_sub = sub_shape
            elif sub_shape != expected_sub:
                errs.add(
                    field,
                    f"{field} must have a rectangular array shape (no ragged dimensions).",
                    sort_key=f"{sort_prefix}[{idx}]",
                )
                ok = False
                continue
            out_rows.append(sub_val)
        if not ok or expected_sub is None:
            return _INVALID, None
        return out_rows, (len(val), *expected_sub)

    out_leaves: list[Any] = []
    ok = True
    for idx, elem in enumerate(val):
        ekey = f"{sort_prefix}[{idx}]"
        if allow_bool:
            if isinstance(elem, bool):
                out_leaves.append(elem)
                continue
            if isinstance(elem, (int, float)):
                fv = _safe_to_finite_float(elem)
                if fv is None:
                    errs.add(
                        field,
                        f"{field} entries must be finite booleans or float64-representable numbers.",
                        sort_key=ekey,
                    )
                    ok = False
                    continue
                out_leaves.append(int(elem) if isinstance(elem, int) else fv)
                continue
            errs.add(
                field,
                f"{field} entries must be boolean or finite numeric (got {type(elem).__name__}).",
                sort_key=ekey,
            )
            ok = False
            continue
        if isinstance(elem, bool) or not isinstance(elem, (int, float)):
            errs.add(
                field,
                f"{field} entries must be finite numbers (not bool), got {type(elem).__name__}.",
                sort_key=ekey,
            )
            ok = False
            continue
        fv = _safe_to_finite_float(elem)
        if fv is None:
            errs.add(
                field,
                f"{field} entries must be finite float64-representable numbers.",
                sort_key=ekey,
            )
            ok = False
            continue
        out_leaves.append(fv)
    if not ok:
        return _INVALID, None
    return out_leaves, (len(val),)


def _check_init_vars_mapping(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    param_dtype: str | None = None,
) -> Any:
    """Validate ``problem.init_vars`` mapping ``var_id -> (L_v, 20)`` finite non-bool numeric arrays.

    When ``param_dtype`` is provided (one of ``'float64'``, ``'float32'``, ``'bfloat16'``),
    also verifies that every element converts to a finite value in ``param_dtype`` using
    pure-host IEEE-754 thresholds (no JAX or NumPy imports).
    """
    im = _check_mapping(val, field, errs)
    if im is None:
        return _INVALID
    out_map: dict[str, list[list[float]]] = {}
    ok = True
    for k, rows in _safe_sorted_items(im):
        if not isinstance(k, str) or not k.strip():
            errs.add(field, f"{field} keys must be non-empty strings, got {type(k).__name__}.")
            ok = False
            continue
        vsort = f"{field}.{k}"
        if not isinstance(rows, (list, tuple)) or len(rows) == 0:
            errs.add(
                field,
                f"{field} entry must be a non-empty 2D finite numeric sequence of shape (L_v, 20).",
                sort_key=vsort,
            )
            ok = False
            continue
        norm_rows: list[list[float]] = []
        var_ok = True
        for r_idx, row in enumerate(rows):
            rsort = f"{vsort}[{r_idx}]"
            if not isinstance(row, (list, tuple)) or len(row) != 20:
                errs.add(
                    field,
                    f"{field} row {r_idx} must be a 20-element finite numeric vector.",
                    sort_key=rsort,
                )
                var_ok = False
                continue
            norm_row: list[float] = []
            row_ok = True
            for c_idx, elem in enumerate(row):
                if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                    errs.add(
                        field,
                        f"{field} entry at [{r_idx}][{c_idx}] must be a finite number (not bool), got {type(elem).__name__}.",
                        sort_key=f"{rsort}[{c_idx}]",
                    )
                    row_ok = False
                    continue
                fval = _safe_to_finite_float(elem)
                if fval is None:
                    errs.add(
                        field,
                        f"{field} entry at [{r_idx}][{c_idx}] must be a finite float64-representable number.",
                        sort_key=f"{rsort}[{c_idx}]",
                    )
                    row_ok = False
                    continue
                if param_dtype is not None and _converts_nonfinite_in_param_dtype(fval, param_dtype):
                    errs.add(
                        field,
                        (
                            f"{field} entry at [{r_idx}][{c_idx}] overflows to non-finite in "
                            f"precision.param_dtype={param_dtype!r}; use finite representable values "
                            f"or higher precision (e.g. 'float32'/'float64')."
                        ),
                        sort_key=f"{rsort}[{c_idx}]",
                    )
                    row_ok = False
                    continue
                norm_row.append(fval)
            if row_ok:
                norm_rows.append(norm_row)
            else:
                var_ok = False
        if var_ok:
            out_map[k] = norm_rows
        else:
            ok = False
    return out_map if ok else _INVALID


def _check_reference_coordinates(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    sort_prefix: str | None = None,
) -> tuple[Any, tuple[int, ...] | None]:
    """Validate reference structure coordinates as a non-empty rectangular (..., 3) finite numeric array (no bool)."""
    sp = field if sort_prefix is None else sort_prefix
    norm, shape = _walk_nested_typed_array(
        val,
        field=field,
        sort_prefix=sp,
        allow_bool=False,
        errs=errs,
    )
    if norm is _INVALID or shape is None:
        return _INVALID, None
    if len(shape) < 2 or shape[-1] != 3:
        errs.add(
            field,
            f"{field} must be a rectangular numeric array with shape (..., 3) and ndim >= 2 (got shape {shape}).",
            sort_key=sp,
        )
        return _INVALID, None
    return norm, shape


def _check_reference_atom_mask(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    expected_shape: tuple[int, ...] | None = None,
    sort_prefix: str | None = None,
) -> tuple[Any, tuple[int, ...] | None]:
    """Validate reference structure atom_mask as a rectangular boolean/finite-numeric array (rejecting str/objects)."""
    sp = field if sort_prefix is None else sort_prefix
    norm, shape = _walk_nested_typed_array(
        val,
        field=field,
        sort_prefix=sp,
        allow_bool=True,
        errs=errs,
    )
    if norm is _INVALID or shape is None:
        return _INVALID, None
    if expected_shape is not None and shape != expected_shape:
        errs.add(
            field,
            f"{field} shape {shape} does not match reference coordinates leading shape {expected_shape}.",
            sort_key=sp,
        )
        return _INVALID, None
    return norm, shape


def validate_init_vars_mapping(
    raw: Any,
    *,
    field: str = "problem.init_vars",
    phase: str = "config.inputs",
    param_dtype: str | None = None,
) -> dict[str, list[list[float]]]:
    """Public shared pure-stdlib validator for ``init_vars`` mappings before any NumPy cast.

    When ``param_dtype`` is provided, also enforces finite representability in that
    ``PrecisionPolicy.param_dtype`` (``'float64'``, ``'float32'``, or ``'bfloat16'``).
    """
    if param_dtype is not None and (not isinstance(param_dtype, str) or param_dtype not in _ALLOWED_FLOAT_DTYPES):
        raise _config_error(
            "precision.param_dtype",
            f"Unsupported param_dtype for init_vars validation.",
            phase=phase,
        )
    errs = _ErrorCollector(phase=phase)
    res = _check_init_vars_mapping(raw, field, errs, param_dtype=param_dtype)
    errs.raise_first()
    assert isinstance(res, dict)
    return res


def validate_reference_coordinates(
    raw: Any,
    *,
    field: str = "problem.states[0].reference_structures.<name>.coordinates",
    phase: str = "config.inputs",
) -> tuple[list[Any], tuple[int, ...]]:
    """Public shared pure-stdlib validator for reference structure coordinates before any NumPy cast."""
    errs = _ErrorCollector(phase=phase)
    res, shape = _check_reference_coordinates(raw, field, errs)
    errs.raise_first()
    assert isinstance(res, list) and shape is not None
    return res, shape


def validate_reference_atom_mask(
    raw: Any,
    *,
    expected_shape: tuple[int, ...] | None = None,
    field: str = "problem.states[0].reference_structures.<name>.atom_mask",
    phase: str = "config.inputs",
) -> tuple[list[Any], tuple[int, ...]]:
    """Public shared pure-stdlib validator for reference structure atom_mask before any NumPy cast."""
    errs = _ErrorCollector(phase=phase)
    res, shape = _check_reference_atom_mask(raw, field, errs, expected_shape=expected_shape)
    errs.raise_first()
    assert isinstance(res, list) and shape is not None
    return res, shape


def _parse_nonneg_index_key(key: Any, field: str, errs: _ErrorCollector) -> int | None:
    """Strictly parse a mapping index key (non-negative int or ASCII decimal digits; no bool)."""
    if isinstance(key, bool):
        errs.add(field, f"{field} key must be a non-negative integer index, got bool.")
        return None
    if isinstance(key, int):
        if key < 0:
            errs.add(field, f"{field} key must be >= 0.")
            return None
        if _exceeds_int_str_digits_limit(key):
            errs.add(field, f"{field} key exceeds the supported integer decimal digit limit.")
            return None
        return int(key)
    if isinstance(key, str):
        if key.isascii() and key.isdigit():
            try:
                return int(key)
            except ValueError as exc:
                if not _is_int_str_digits_limit_error(exc):
                    raise
                errs.add(field, f"{field} key exceeds the supported integer decimal digit limit.")
                return None
        errs.add(field, f"{field} key must be a non-negative integer index string.")
        return None
    errs.add(field, f"{field} key must be a non-negative integer index, got {type(key).__name__}.")
    return None


def _canonicalize_raw(val: Any) -> Any:
    """Convert raw config mapping (preserving original path strings) to canonical JSON data."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else str(val)
    if isinstance(val, os.PathLike):
        return os.fspath(val)
    if isinstance(val, datetime.date):
        return val.isoformat()
    if isinstance(val, Mapping):
        return {str(k): _canonicalize_raw(v) for k, v in _safe_sorted_items(val)}
    if isinstance(val, (list, tuple)):
        return [_canonicalize_raw(v) for v in val]
    return str(val)


# ---------------------------------------------------------------------------
# Section Validators (error-collecting, no premature defaults in mapping sections)
# ---------------------------------------------------------------------------

def _validate_run_section(
    raw: Mapping[Any, Any],
    errs: _ErrorCollector,
    *,
    operation: Literal["run", "score"],
) -> dict[str, Any]:
    allowed = frozenset(_schema_children("run"))
    keys = _check_section_keys(raw, allowed, "run", errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "root_seed":
            v = _check_int(val, "run.root_seed", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "eval_seed":
            v = _check_int(val, "run.eval_seed", errs, nullable=True)
            if v is not _INVALID:
                out[key] = v
        elif key == "vjp_mode":
            v = _check_str(val, "run.vjp_mode", errs, allowed=_ALLOWED_VJP_MODES)
            if v is not _INVALID:
                out[key] = v
        elif key == "return_aux_embeddings":
            v = _check_bool(val, "run.return_aux_embeddings", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "retain_distograms":
            v = _check_bool(val, "run.retain_distograms", errs)
            if v is not _INVALID:
                if operation == "run" and not v:
                    errs.add(
                        "run.retain_distograms",
                        "Persistent run requires run.retain_distograms=true so final and best always preserve per-state Distograms.",
                    )
                else:
                    out[key] = v
    return out


def _validate_model_section(raw: Mapping[Any, Any], origin_dir: Path, errs: _ErrorCollector) -> dict[str, Any]:
    allowed = frozenset(_schema_children("model"))
    keys = _check_section_keys(raw, allowed, "model", errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "backend":
            v = _check_str(val, "model.backend", errs, allowed=_ALLOWED_MODEL_BACKENDS)
            if v is not _INVALID:
                out[key] = v
        elif key == "weights_path":
            v = _check_path_str(val, "model.weights_path", origin_dir, errs, nullable=True)
            if v is not _INVALID:
                out[key] = v
        elif key == "model_name":
            v = _check_str(val, "model.model_name", errs, nullable=True)
            if v is not _INVALID:
                out[key] = v
        elif key == "num_msa":
            v = _check_int(val, "model.num_msa", errs, min_val=1)
            if v is not _INVALID:
                out[key] = v
        elif key == "msa_sampling":
            v = _check_str(val, "model.msa_sampling", errs, allowed=VALID_MSA_SAMPLING_MODES)
            if v is not _INVALID:
                out[key] = v
        elif key == "remat_pairformer":
            v = _check_bool(val, "model.remat_pairformer", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "remat_recycle":
            v = _check_bool(val, "model.remat_recycle", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "implementation":
            v = _check_str(val, "model.implementation", errs, allowed=VALID_IMPLEMENTATIONS)
            if v is not _INVALID:
                out[key] = v
        elif key == "execution_mode":
            v = _check_str(val, "model.execution_mode", errs, allowed=VALID_EXECUTION_MODES)
            if v is not _INVALID:
                out[key] = v
        elif key == "cuda_grad_precision":
            v = _check_str(
                val,
                "model.cuda_grad_precision",
                errs,
                allowed=VALID_CUDA_GRAD_PRECISIONS,
                nullable=True,
            )
            if v is not _INVALID:
                out[key] = v
        elif key == "compute_backend":
            v = _check_str(val, "model.compute_backend", errs, allowed=VALID_COMPUTE_BACKENDS)
            if v is not _INVALID:
                out[key] = v
    return out


def _validate_precision_section(raw: Mapping[Any, Any], errs: _ErrorCollector) -> dict[str, Any]:
    allowed = frozenset(_schema_children("precision"))
    keys = _check_section_keys(raw, allowed, "precision", errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "tier":
            v = _check_str(val, "precision.tier", errs, allowed=VALID_PRECISION_TIERS)
        elif key in ("param_dtype", "output_dtype", "loss_dtype", "model_compute_dtype"):
            v = _check_str(val, f"precision.{key}", errs, allowed=_ALLOWED_FLOAT_DTYPES)
        elif key == "model_weights_storage_dtype":
            v = _check_str(val, f"precision.{key}", errs, allowed=_ALLOWED_WEIGHT_STORAGE_DTYPES)
        elif key == "matmul_precision":
            v = _check_str(val, f"precision.{key}", errs, allowed=_ALLOWED_MATMUL_PRECISIONS)
        elif key == "flash_attention_implementation":
            v = _check_str(val, f"precision.{key}", errs, allowed=_ALLOWED_FLASH_ATTN_IMPLS)
        elif key == "use_glu_kernel":
            v = _check_bool(val, f"precision.{key}", errs)
        elif key == "index_dtype":
            v = _check_str(val, f"precision.{key}", errs, allowed=frozenset({"int32"}))
        elif key == "mask_dtype":
            v = _check_str(val, f"precision.{key}", errs, allowed=frozenset({"bool"}))
        else:
            v = _INVALID
        if v is not _INVALID:
            out[key] = v
    # Check explicit intra-section incompatibility right away so overrides cannot mask it.
    if "model_compute_dtype" in out and "model_weights_storage_dtype" in out:
        if out["model_compute_dtype"] == "float32" and out["model_weights_storage_dtype"] == "native_mixed_bf16_fp32":
            errs.add(
                "precision",
                "precision.model_compute_dtype='float32' requires precision.model_weights_storage_dtype='float32'.",
            )
        elif out["model_compute_dtype"] == "bfloat16" and out["model_weights_storage_dtype"] == "float64":
            errs.add(
                "precision",
                "Incompatible precision.model_weights_storage_dtype='float64' with model_compute_dtype='bfloat16'.",
            )
    if out.get("tier") in ("balanced", "fast"):
        if "model_compute_dtype" in out and out["model_compute_dtype"] != "bfloat16":
            errs.add(
                "precision",
                f"precision.tier={out['tier']!r} currently requires model_compute_dtype='bfloat16'.",
            )
        if out.get("model_weights_storage_dtype") == "float64":
            errs.add(
                "precision",
                f"Incompatible precision.model_weights_storage_dtype='float64' with precision.tier={out['tier']!r}.",
            )
    return out


def _validate_loss_section(raw: Mapping[Any, Any], prefix: str, errs: _ErrorCollector) -> dict[str, Any]:
    allowed = frozenset(_schema_children("loss"))
    keys = _check_section_keys(raw, allowed, prefix, errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "id":
            v = _check_str(val, f"{prefix}.id", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "version":
            v = _check_str(val, f"{prefix}.version", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "params":
            pmap = _check_mapping(val, f"{prefix}.params", errs)
            if pmap is not None:
                v = _check_json_finite(pmap, f"{prefix}.params", errs)
                if v is not _INVALID:
                    out[key] = v
        elif key == "direction":
            v = _check_str(val, f"{prefix}.direction", errs, allowed=_ALLOWED_DIRECTIONS, nullable=True)
            if v is not _INVALID:
                out[key] = v
        elif key == "comparability_scope":
            v = _check_str(val, f"{prefix}.comparability_scope", errs, nullable=True)
            if v is not _INVALID:
                out[key] = v
    return out


def _validate_eval_section(
    raw: Mapping[Any, Any],
    errs: _ErrorCollector,
    *,
    skip_loss: bool = False,
) -> dict[str, Any]:
    allowed = frozenset(_schema_children("eval"))
    keys = _check_section_keys(raw, allowed, "eval", errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "atomic_feature_mode":
            v = _check_str(val, "eval.atomic_feature_mode", errs, allowed=_ALLOWED_ATOMIC_MODES)
            if v is not _INVALID:
                out[key] = v
        elif key == "recycle_count":
            v = _check_int(val, "eval.recycle_count", errs, min_val=0)
            if v is not _INVALID:
                out[key] = v
        elif key == "rng_policy":
            v = _check_str(val, "eval.rng_policy", errs, allowed=_ALLOWED_EVAL_RNG_POLICIES)
            if v is not _INVALID:
                out[key] = v
        elif key == "loss":
            if skip_loss:
                continue
            if val is None:
                out[key] = None
            else:
                lmap = _check_mapping(val, "eval.loss", errs)
                if lmap is not None:
                    out[key] = _validate_loss_section(lmap, "eval.loss", errs)
    return out


def _validate_builtin_optimizer_params_partial(
    opt_id: str,
    params: Mapping[Any, Any],
    errs: _ErrorCollector,
) -> dict[str, Any]:
    """Validate provided built-in optimizer params without injecting defaults (base/override phase)."""
    if opt_id == "hallucination_lab.sgd":
        allowed = frozenset(_BUILTIN_SGD_DEFAULTS.keys())
        keys = _check_section_keys(params, allowed, "optimizer.params", errs)
        out: dict[str, Any] = {}
        for k in keys:
            v = params[k]
            if k == "learning_rate":
                cv = _check_float(v, "optimizer.params.learning_rate", errs, min_val=0.0)
            elif k == "momentum":
                cv = _check_float(v, "optimizer.params.momentum", errs, min_val=0.0, max_val=1.0, max_exclusive=True)
            elif k == "nesterov":
                cv = _check_bool(v, "optimizer.params.nesterov", errs)
            elif k == "weight_decay":
                cv = _check_float(v, "optimizer.params.weight_decay", errs, min_val=0.0)
            elif k == "norm_seq_grad":
                cv = _check_bool(v, "optimizer.params.norm_seq_grad", errs)
            elif k == "grad_norm_eps":
                cv = _check_float(v, "optimizer.params.grad_norm_eps", errs, min_val=0.0, min_exclusive=True)
            elif k == "norm_seq_grad_scope":
                cv = _check_str(v, "optimizer.params.norm_seq_grad_scope", errs, allowed=_ALLOWED_GRAD_NORM_SCOPES)
            else:
                cv = _INVALID
            if cv is not _INVALID:
                out[k] = cv
        if out.get("nesterov") is True and "momentum" in out and out["momentum"] == 0.0:
            errs.add(
                "optimizer.params.nesterov",
                "SGDOptimizer nesterov=True requires momentum > 0.",
            )
        return out

    if opt_id == "hallucination_lab.adam":
        allowed = frozenset(_BUILTIN_ADAM_DEFAULTS.keys())
        keys = _check_section_keys(params, allowed, "optimizer.params", errs)
        out = {}
        for k in keys:
            v = params[k]
            if k == "learning_rate":
                cv = _check_float(v, "optimizer.params.learning_rate", errs, min_val=0.0)
            elif k == "b1":
                cv = _check_float(v, "optimizer.params.b1", errs, min_val=0.0, max_val=1.0, max_exclusive=True)
            elif k == "b2":
                cv = _check_float(v, "optimizer.params.b2", errs, min_val=0.0, max_val=1.0, max_exclusive=True)
            elif k == "eps":
                cv = _check_float(v, "optimizer.params.eps", errs, min_val=0.0, min_exclusive=True)
            elif k == "weight_decay":
                cv = _check_float(v, "optimizer.params.weight_decay", errs, min_val=0.0)
            elif k == "decoupled_weight_decay":
                cv = _check_bool(v, "optimizer.params.decoupled_weight_decay", errs)
            elif k == "norm_seq_grad":
                cv = _check_bool(v, "optimizer.params.norm_seq_grad", errs)
            elif k == "grad_norm_eps":
                cv = _check_float(v, "optimizer.params.grad_norm_eps", errs, min_val=0.0, min_exclusive=True)
            elif k == "norm_seq_grad_scope":
                cv = _check_str(v, "optimizer.params.norm_seq_grad_scope", errs, allowed=_ALLOWED_GRAD_NORM_SCOPES)
            else:
                cv = _INVALID
            if cv is not _INVALID:
                out[k] = cv
        return out

    checked = _check_json_finite(params, "optimizer.params", errs)
    return {} if checked is _INVALID else dict(checked)


def _validate_optimizer_section(
    raw: Mapping[Any, Any],
    errs: _ErrorCollector,
    *,
    effective_opt_id: str | None = None,
) -> dict[str, Any]:
    allowed = frozenset(_schema_children("optimizer"))
    keys = _check_section_keys(raw, allowed, "optimizer", errs)
    out: dict[str, Any] = {}

    # Determine built-in optimizer identity upfront so raw base params cannot hide errors.
    resolved_opt_id: str | None = effective_opt_id
    if "id" in keys:
        v_id = _check_str(raw["id"], "optimizer.id", errs)
        if v_id is not _INVALID:
            out["id"] = v_id
            resolved_opt_id = v_id
    elif resolved_opt_id is None:
        resolved_opt_id = str(_schema_default("optimizer.id"))

    is_builtin = resolved_opt_id in BUILTIN_OPTIMIZER_IDS

    for key in keys:
        if key == "id":
            continue
        val = raw[key]
        if key == "version":
            v = _check_str(val, "optimizer.version", errs)
            if v is not _INVALID:
                if is_builtin and v != "1.0.0":
                    errs.add(
                        "optimizer.version",
                        f"Built-in optimizer '{resolved_opt_id}' only supports version '1.0.0'.",
                    )
                else:
                    out[key] = v
        elif key == "params":
            pmap = _check_mapping(val, "optimizer.params", errs)
            if pmap is not None:
                if is_builtin and resolved_opt_id is not None:
                    out[key] = _validate_builtin_optimizer_params_partial(resolved_opt_id, pmap, errs)
                else:
                    checked = _check_json_finite(pmap, "optimizer.params", errs)
                    if checked is not _INVALID:
                        out[key] = checked
        elif key == "state_version":
            v = _check_int(val, "optimizer.state_version", errs, min_val=1, nullable=True)
            if v is not _INVALID:
                if is_builtin and v is not None and v != 1:
                    errs.add(
                        "optimizer.state_version",
                        f"Built-in optimizer '{resolved_opt_id}' requires state_version=1.",
                    )
                else:
                    out[key] = v
        elif key == "restore_compatibility":
            v = _check_str(val, "optimizer.restore_compatibility", errs, nullable=True)
            if v is not _INVALID:
                out[key] = v
    return out


def _materialize_and_validate_curve(
    curve_map: dict[str, Any],
    field: str,
    errs: _ErrorCollector,
    *,
    sources: dict[str, str] | None,
) -> Any:
    """Materialize schema defaults & dynamic ``end = start`` on a complete/merged curve table."""
    if "start" not in curve_map:
        errs.add(f"{field}.start", f"Curve table {field} requires 'start'.")
        return _INVALID

    start = curve_map["start"]
    if "end" not in curve_map or curve_map["end"] is None:
        curve_map["end"] = start
        if sources is not None:
            sources.setdefault(_append_source_key(field, "end"), "default")
    if "curve" not in curve_map:
        curve_map["curve"] = _schema_default("schedule.curve.curve")
        if sources is not None:
            sources.setdefault(_append_source_key(field, "curve"), "default")
    if "endpoint_convention" not in curve_map:
        curve_map["endpoint_convention"] = _schema_default("schedule.curve.endpoint_convention")
        if sources is not None:
            sources.setdefault(_append_source_key(field, "endpoint_convention"), "default")

    if sources is not None:
        sources.pop(field, None)

    if curve_map["curve"] == "exponential" and (curve_map["start"] <= 0.0 or curve_map["end"] <= 0.0):
        errs.add(field, f"Exponential curve {field} requires positive start and end.")
        return _INVALID

    return {
        "start": curve_map["start"],
        "end": curve_map["end"],
        "curve": curve_map["curve"],
        "endpoint_convention": curve_map["endpoint_convention"],
    }


def _validate_curve_or_scalar(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    min_val: float | None = None,
    min_exclusive: bool = False,
    max_val: float | None = None,
    nullable: bool = False,
    scalar_int: bool = False,
    partial: bool = False,
    require_start: bool = True,
) -> Any:
    if val is None and nullable:
        return None
    if isinstance(val, Mapping):
        allowed = frozenset(_schema_children("schedule.curve"))
        keys = _check_section_keys(val, allowed, field, errs)
        key_set = set(keys)
        out: dict[str, Any] = {}
        valid = True

        if "start" in key_set:
            start = _check_float(
                val["start"],
                f"{field}.start",
                errs,
                min_val=min_val,
                min_exclusive=min_exclusive,
                max_val=max_val,
            )
            if start is _INVALID:
                valid = False
            else:
                out["start"] = start
        elif require_start:
            errs.add(f"{field}.start", f"Curve table {field} requires 'start'.")
            valid = False

        if "end" in key_set:
            if val["end"] is None:
                out["end"] = None
            else:
                end = _check_float(
                    val["end"],
                    f"{field}.end",
                    errs,
                    min_val=min_val,
                    min_exclusive=min_exclusive,
                    max_val=max_val,
                )
                if end is _INVALID:
                    valid = False
                else:
                    out["end"] = end

        if "curve" in key_set:
            curve = _check_str(val["curve"], f"{field}.curve", errs, allowed=_ALLOWED_CURVE_KINDS)
            if curve is _INVALID:
                valid = False
            else:
                out["curve"] = curve

        if "endpoint_convention" in key_set:
            ep = _check_str(
                val["endpoint_convention"],
                f"{field}.endpoint_convention",
                errs,
                allowed=_ALLOWED_ENDPOINT_CONVENTIONS,
            )
            if ep is _INVALID:
                valid = False
            else:
                out["endpoint_convention"] = ep

        if not valid:
            return _INVALID

        if out.get("curve") == "exponential":
            s_val = out.get("start")
            e_val = out.get("end")
            if (isinstance(s_val, float) and s_val <= 0.0) or (isinstance(e_val, float) and e_val <= 0.0):
                errs.add(field, f"Exponential curve {field} requires positive start and end.")
                return _INVALID

        if partial:
            return out

        return _materialize_and_validate_curve(out, field, errs, sources=None)

    if scalar_int:
        return _check_int(val, field, errs, min_val=0 if min_val is None else int(min_val))
    return _check_float(val, field, errs, min_val=min_val, min_exclusive=min_exclusive, max_val=max_val)


def _validate_phase_spec(
    raw: Mapping[Any, Any],
    prefix: str,
    errs: _ErrorCollector,
    *,
    partial: bool = False,
    is_override: bool = False,
) -> dict[str, Any]:
    """Validate a SchedulePhaseSpec table.

    When ``partial=False`` (elements of ``schedule.phases``), missing optional fields
    receive defaults from ``CONFIG_SCHEMA`` and ``phase_id`` is required.
    When ``partial=True`` (e.g. ``schedule.terminal_spec``), only provided keys
    (including sparse curve sub-tables) are validated so base/override merge preserves
    unoverridden curve fields and accurate provenance before merged default materialization.
    """
    allowed = frozenset(_schema_children("schedule.phases[]"))
    keys = _check_section_keys(raw, allowed, prefix, errs)
    key_set = set(keys)
    out: dict[str, Any] = {}

    if not partial and "phase_id" not in key_set:
        errs.add(f"{prefix}.phase_id", f"{prefix} requires non-empty 'phase_id'.")

    def _present(name: str) -> bool:
        return name in key_set

    def _raw_or_default(name: str) -> Any:
        if name in key_set:
            return raw[name]
        return _schema_default(f"schedule.phases[].{name}")

    for name in sorted(allowed):
        if partial and not _present(name):
            continue
        if name == "phase_id":
            if _present("phase_id"):
                v = _check_str(raw["phase_id"], f"{prefix}.phase_id", errs)
                if v is not _INVALID:
                    out[name] = v
        elif name == "steps":
            v = _check_int(_raw_or_default(name), f"{prefix}.steps", errs, min_val=1)
            if v is not _INVALID:
                out[name] = v
        elif name == "mode":
            v = _check_str(_raw_or_default(name), f"{prefix}.mode", errs, allowed=_ALLOWED_SEQ_REP_MODES)
            if v is not _INVALID:
                out[name] = v
        elif name in _PHASE_CURVE_BOUNDS:
            bounds = _PHASE_CURVE_BOUNDS[name]
            v = _validate_curve_or_scalar(
                _raw_or_default(name),
                f"{prefix}.{name}",
                errs,
                min_val=bounds.min_val,
                min_exclusive=bounds.min_exclusive,
                max_val=bounds.max_val,
                nullable=bounds.nullable,
                scalar_int=bounds.scalar_int,
                partial=partial,
                require_start=not (partial and is_override),
            )
            if v is not _INVALID:
                out[name] = v
        elif name == "atomic_feature_mode":
            v = _check_str(_raw_or_default(name), f"{prefix}.atomic_feature_mode", errs, allowed=_ALLOWED_ATOMIC_MODES)
            if v is not _INVALID:
                out[name] = v
        elif name == "recycle_grad_mode":
            v = _check_str(_raw_or_default(name), f"{prefix}.recycle_grad_mode", errs, allowed=_ALLOWED_RECYCLE_GRAD_MODES)
            if v is not _INVALID:
                out[name] = v
        elif name == "bias_placement":
            v = _check_str(_raw_or_default(name), f"{prefix}.bias_placement", errs, allowed=_ALLOWED_BIAS_PLACEMENTS)
            if v is not _INVALID:
                out[name] = v
        elif name == "discrete_projection_mode":
            v = _check_str(
                _raw_or_default(name),
                f"{prefix}.discrete_projection_mode",
                errs,
                allowed=_ALLOWED_DISCRETE_PROJ_MODES,
            )
            if v is not _INVALID:
                out[name] = v
        elif name == "ste_backend":
            v = _check_str(_raw_or_default(name), f"{prefix}.ste_backend", errs, allowed=_ALLOWED_STE_BACKENDS)
            if v is not _INVALID:
                out[name] = v
        elif name in ("logits_mask_zero", "msa_query_grad", "profile_grad", "temp_lr_scaling"):
            v = _check_bool(_raw_or_default(name), f"{prefix}.{name}", errs)
            if v is not _INVALID:
                out[name] = v
        elif name in ("token_seq_source", "msa_query_source", "profile_source"):
            v = _check_str(_raw_or_default(name), f"{prefix}.{name}", errs, allowed=_ALLOWED_SEQ_CHANNEL_SOURCES)
            if v is not _INVALID:
                out[name] = v
        elif name == "aa_bias":
            v = _check_aa_bias(_raw_or_default(name), f"{prefix}.{name}", errs)
            if v is not _INVALID:
                out[name] = v
        elif name == "allowed_aa_mask":
            v = _check_allowed_aa_mask(_raw_or_default(name), f"{prefix}.{name}", errs)
            if v is not _INVALID:
                out[name] = v
        elif name in ("loss_params", "opt_params"):
            m = _check_mapping(_raw_or_default(name), f"{prefix}.{name}", errs)
            if m is not None:
                v = _check_json_finite(m, f"{prefix}.{name}", errs)
                if v is not _INVALID:
                    out[name] = v

    if not partial:
        _check_phase_mode_consistency(out, prefix, errs, terminal_only=False)
    elif "mode" in out:
        _check_phase_mode_consistency(out, prefix, errs, terminal_only=True, partial_override=is_override)
    return out


def _can_eval_mode_weight(spec: Any, *, partial_override: bool) -> bool:
    if not partial_override or not isinstance(spec, Mapping):
        return True
    # A sparse override curve may inherit curve/start/end from base; only evaluate
    # during config.overrides when the override alone determines terminal_value().
    curve = spec.get("curve")
    if not isinstance(curve, str):
        return False
    if curve == "constant":
        return "start" in spec
    return "start" in spec and "end" in spec


def _check_phase_mode_consistency(
    phase_map: Mapping[str, Any],
    prefix: str,
    errs: _ErrorCollector,
    *,
    terminal_only: bool = False,
    partial_override: bool = False,
) -> None:
    """Validate fixed ``mode`` against scalar or ``ParamCurve`` ``soft_weight``/``hard_weight`` endpoints.

    All 5 ``ParamCurve`` kinds are monotonic on ``u in [0, 1]``, so checking
    executed endpoints (``local_step=0`` and ``steps-1`` for active phases;
    ``terminal=True`` i.e. ``u=1.0`` for ``terminal_spec`` and ``last_phase_end``)
    matches ``SeqRepresentationParams.__post_init__`` in O(1) per phase.
    Checks ``soft_weight`` and ``hard_weight`` independently when present and
    evaluable so single-sided base conflicts are never masked by overrides while
    sparse overrides without complete curve endpoints defer to merged checks.
    """
    mode = phase_map.get("mode")
    if mode not in ("logits", "soft", "hard"):
        return
    has_sw = "soft_weight" in phase_map
    has_hw = "hard_weight" in phase_map
    if not has_sw and not has_hw:
        return

    if terminal_only:
        sample_points: tuple[tuple[int, int, bool], ...] = ((0, 1, True),)
    else:
        raw_steps = phase_map.get("steps")
        if not isinstance(raw_steps, int) or isinstance(raw_steps, bool) or raw_steps < 1:
            return
        if raw_steps == 1:
            sample_points = ((0, 1, False),)
        else:
            sample_points = ((0, raw_steps, False), (raw_steps - 1, raw_steps, False))

    sw_spec = phase_map.get("soft_weight")
    hw_spec = phase_map.get("hard_weight")
    for local_step, phase_steps, is_term in sample_points:
        sw_val: float | None = None
        hw_val: float | None = None
        if has_sw and _can_eval_mode_weight(sw_spec, partial_override=partial_override):
            sw_val, _ = _eval_static_schedule_scalar(sw_spec, local_step, phase_steps, terminal=is_term)
        if has_hw and _can_eval_mode_weight(hw_spec, partial_override=partial_override):
            hw_val, _ = _eval_static_schedule_scalar(hw_spec, local_step, phase_steps, terminal=is_term)

        if mode == "logits":
            if (hw_val is not None and hw_val != 0.0) or (sw_val is not None and sw_val >= 1.0):
                errs.add(f"{prefix}.mode", "mode='logits' requires hard_weight==0 and soft_weight<1.")
                return
        elif mode == "soft":
            if (hw_val is not None and hw_val != 0.0) or (sw_val is not None and sw_val != 1.0):
                errs.add(f"{prefix}.mode", "mode='soft' requires soft_weight==1 and hard_weight==0.")
                return
        elif mode == "hard":
            if hw_val is not None and hw_val <= 0.0:
                errs.add(f"{prefix}.mode", "mode='hard' requires hard_weight>0.")
                return


def _check_last_phase_end_consistency(
    sched_map: Mapping[str, Any],
    errs: _ErrorCollector,
    *,
    raw_phase_count: int | None = None,
) -> None:
    """Validate ``phases[-1]`` at terminal ``u=1.0`` when ``terminal_rule == 'last_phase_end'`` and ``phases`` is non-empty."""
    if sched_map.get("terminal_rule") != "last_phase_end":
        return
    phases = sched_map.get("phases")
    if not isinstance(phases, list) or not phases:
        return
    if raw_phase_count is not None and len(phases) != raw_phase_count:
        return
    last_phase = phases[-1]
    if isinstance(last_phase, Mapping):
        _check_phase_mode_consistency(
            last_phase,
            f"schedule.phases[{len(phases) - 1}]",
            errs,
            terminal_only=True,
        )


def _validate_adaptive_plateau_partial(raw: Mapping[Any, Any], errs: _ErrorCollector) -> dict[str, Any]:
    """Validate provided adaptive_plateau keys without injecting defaults prematurely."""
    allowed = frozenset(_schema_children("schedule.adaptive_plateau"))
    keys = _check_section_keys(raw, allowed, "schedule.adaptive_plateau", errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "enabled":
            v = _check_bool(val, "schedule.adaptive_plateau.enabled", errs)
        elif key == "patience":
            v = _check_int(val, "schedule.adaptive_plateau.patience", errs, min_val=1)
        elif key == "decay_factor":
            v = _check_float(val, "schedule.adaptive_plateau.decay_factor", errs, min_val=0.0, min_exclusive=True, max_val=1.0)
        elif key == "min_lr_multiplier":
            v = _check_float(val, "schedule.adaptive_plateau.min_lr_multiplier", errs, min_val=0.0, min_exclusive=True, max_val=1.0)
        elif key == "min_delta":
            v = _check_float(val, "schedule.adaptive_plateau.min_delta", errs, min_val=0.0)
        else:
            v = _INVALID
        if v is not _INVALID:
            out[key] = v
    return out


def _validate_schedule_section(
    raw: Mapping[Any, Any],
    errs: _ErrorCollector,
    *,
    is_override: bool = False,
    operation: Literal["run", "score"] = "run",
) -> dict[str, Any]:
    raw_kind = raw.get("kind", _schema_default("schedule.kind"))
    kind = _check_str(raw_kind, "schedule.kind", errs, allowed=_ALLOWED_SCHEDULE_KINDS)
    if kind is _INVALID:
        # Still report unknown non-string keys if any, then stop descending into kind-specific keys.
        return {}
    out: dict[str, Any] = {}
    if "kind" in raw:
        out["kind"] = kind

    if kind == "phased":
        allowed = frozenset(_schema_children("schedule"))
        keys = _check_section_keys(raw, allowed, "schedule", errs)
        for key in keys:
            if key == "kind":
                continue
            val = raw[key]
            if key == "terminal_rule":
                v = _check_str(val, "schedule.terminal_rule", errs, allowed=_ALLOWED_TERMINAL_RULES)
                if v is not _INVALID:
                    out[key] = v
            elif key == "phases":
                if not isinstance(val, (list, tuple)):
                    errs.add("schedule.phases", "schedule.phases must be a list of phase tables.")
                else:
                    phases_out: list[dict[str, Any]] = []
                    for i, p in enumerate(val):
                        pm = _check_mapping(p, f"schedule.phases[{i}]", errs)
                        if pm is not None:
                            phases_out.append(_validate_phase_spec(pm, f"schedule.phases[{i}]", errs, partial=False))
                    out[key] = phases_out
            elif key == "terminal_spec":
                if val is None:
                    out[key] = None
                else:
                    tm = _check_mapping(val, "schedule.terminal_spec", errs)
                    if tm is not None:
                        out[key] = _validate_phase_spec(
                            tm,
                            "schedule.terminal_spec",
                            errs,
                            partial=True,
                            is_override=is_override,
                        )
            elif key == "adaptive_plateau":
                if val is None:
                    out[key] = None
                else:
                    am = _check_mapping(val, "schedule.adaptive_plateau", errs)
                    if am is not None:
                        out[key] = _validate_adaptive_plateau_partial(am, errs)
        raw_phases_val = raw.get("phases")
        raw_phase_count = len(raw_phases_val) if isinstance(raw_phases_val, (list, tuple)) else None
        _check_last_phase_end_consistency(out, errs, raw_phase_count=raw_phase_count)
        if operation == "run":
            if (
                out.get("terminal_rule") == "explicit"
                and "terminal_spec" in out
                and out["terminal_spec"] is None
            ):
                errs.add(
                    "schedule.terminal_spec",
                    "schedule.terminal_rule='explicit' requires 'schedule.terminal_spec'.",
                )
            if (
                raw_phase_count == 0
                and "terminal_spec" in out
                and out["terminal_spec"] is None
            ):
                errs.add(
                    "schedule.phases",
                    "Phased schedule requires non-empty 'schedule.phases' or explicit 'schedule.terminal_spec'.",
                )
    elif kind == "constant":
        allowed = frozenset(_schema_children("schedule.constant")) | frozenset({"kind", "adaptive_plateau"})
        keys = _check_section_keys(raw, allowed, "schedule", errs)
        for key in keys:
            if key == "kind":
                continue
            val = raw[key]
            if key == "total_steps":
                v = _check_int(val, "schedule.total_steps", errs, min_val=0)
            elif key == "mode":
                v = _check_str(val, "schedule.mode", errs, allowed=_ALLOWED_CONSTANT_SEQ_REP_MODES)
            elif key in ("alpha", "temperature"):
                v = _check_float(val, f"schedule.{key}", errs, min_val=0.0, min_exclusive=True)
            elif key in ("soft_weight", "hard_weight"):
                v = _check_float(val, f"schedule.{key}", errs, min_val=0.0, max_val=1.0)
            elif key == "atomic_feature_mode":
                v = _check_str(val, "schedule.atomic_feature_mode", errs, allowed=_ALLOWED_ATOMIC_MODES)
            elif key == "recycle_count":
                v = _check_int(val, "schedule.recycle_count", errs, min_val=0)
            elif key == "recycle_grad_mode":
                v = _check_str(val, "schedule.recycle_grad_mode", errs, allowed=_ALLOWED_RECYCLE_GRAD_MODES)
            elif key == "bias_placement":
                v = _check_str(val, "schedule.bias_placement", errs, allowed=_ALLOWED_BIAS_PLACEMENTS)
            elif key == "discrete_projection_mode":
                v = _check_str(val, "schedule.discrete_projection_mode", errs, allowed=_ALLOWED_DISCRETE_PROJ_MODES)
            elif key == "ste_backend":
                v = _check_str(val, "schedule.ste_backend", errs, allowed=_ALLOWED_STE_BACKENDS)
            elif key in ("logits_mask_zero", "msa_query_grad", "profile_grad"):
                v = _check_bool(val, f"schedule.{key}", errs)
            elif key in ("token_seq_source", "msa_query_source", "profile_source"):
                v = _check_str(val, f"schedule.{key}", errs, allowed=_ALLOWED_SEQ_CHANNEL_SOURCES)
            elif key == "aa_bias":
                v = _check_aa_bias(val, f"schedule.{key}", errs)
            elif key == "allowed_aa_mask":
                v = _check_allowed_aa_mask(val, f"schedule.{key}", errs)
            elif key in ("loss_params", "opt_params"):
                m = _check_mapping(val, f"schedule.{key}", errs)
                v = _INVALID if m is None else _check_json_finite(m, f"schedule.{key}", errs)
            elif key == "learning_rate":
                v = _check_float(val, "schedule.learning_rate", errs, min_val=0.0, nullable=True)
            elif key == "phase_id":
                v = _check_str(val, "schedule.phase_id", errs)
            elif key == "adaptive_plateau":
                if val is None:
                    v = None
                else:
                    am = _check_mapping(val, "schedule.adaptive_plateau", errs)
                    v = _INVALID if am is None else _validate_adaptive_plateau_partial(am, errs)
            else:
                v = _INVALID
            if v is not _INVALID:
                out[key] = v
        if "mode" in out:
            _check_phase_mode_consistency(out, "schedule", errs, terminal_only=True)
    else:
        allowed = frozenset(_schema_children(f"schedule.{kind}")) | frozenset({"kind", "adaptive_plateau"})
        keys = _check_section_keys(raw, allowed, "schedule", errs)
        for key in keys:
            if key == "kind":
                continue
            val = raw[key]
            if key.endswith("_iters") or key == "recycle_count":
                v = _check_int(val, f"schedule.{key}", errs, min_val=0)
            elif key in ("alpha", "end_temperature"):
                v = _check_float(val, f"schedule.{key}", errs, min_val=0.0, min_exclusive=True)
            elif key in ("learning_rate", "warmup_lr"):
                v = _check_float(val, f"schedule.{key}", errs, min_val=0.0)
            elif key in ("pssm_hard", "ramp_recycles"):
                v = _check_bool(val, f"schedule.{key}", errs)
            elif key == "atomic_feature_mode":
                v = _check_str(val, "schedule.atomic_feature_mode", errs, allowed=_ALLOWED_ATOMIC_MODES)
            elif key == "recycle_grad_mode":
                v = _check_str(val, "schedule.recycle_grad_mode", errs, allowed=_ALLOWED_RECYCLE_GRAD_MODES)
            elif key == "aa_bias":
                v = _check_aa_bias(val, f"schedule.{key}", errs)
            elif key == "allowed_aa_mask":
                v = _check_allowed_aa_mask(val, f"schedule.{key}", errs)
            elif key == "adaptive_plateau":
                if val is None:
                    v = None
                else:
                    am = _check_mapping(val, "schedule.adaptive_plateau", errs)
                    v = _INVALID if am is None else _validate_adaptive_plateau_partial(am, errs)
            else:
                v = _INVALID
            if v is not _INVALID:
                out[key] = v
    return out


def _validate_template_spec(
    raw: Mapping[Any, Any],
    prefix: str,
    origin_dir: Path,
    errs: _ErrorCollector,
) -> dict[str, Any]:
    allowed = frozenset(_schema_children("problem.states[].chains[].templates[]"))
    keys = _check_section_keys(raw, allowed, prefix, errs)
    key_set = set(keys)
    has_inline = "mmcif" in key_set and raw["mmcif"] is not None
    has_path = "mmcif_path" in key_set and raw["mmcif_path"] is not None
    out: dict[str, Any] = {}
    if has_inline == has_path:
        errs.add(prefix, f"{prefix} requires exactly one of 'mmcif' or 'mmcif_path'.")
        errs.mark_source_path_blocker(f"{prefix}.mmcif_path")
    elif has_inline:
        v = _check_str(raw["mmcif"], f"{prefix}.mmcif", errs)
        if v is not _INVALID:
            out["mmcif"] = v
    else:
        v = _check_path_str(raw["mmcif_path"], f"{prefix}.mmcif_path", origin_dir, errs)
        if v is not _INVALID:
            out["mmcif_path"] = v

    has_map = "query_to_template_map" in key_set and raw["query_to_template_map"] is not None
    has_lists = "query_indices" in key_set or "template_indices" in key_set
    if has_map and has_lists:
        errs.add(prefix, f"{prefix} cannot combine query_to_template_map with query_indices/template_indices.")
    elif not has_map and not has_lists:
        errs.add(prefix, f"{prefix} requires query_to_template_map or (query_indices, template_indices).")
    elif has_map:
        qmap = _check_mapping(raw["query_to_template_map"], f"{prefix}.query_to_template_map", errs)
        if qmap is not None:
            norm_map: dict[str, int] = {}
            seen_qi: set[int] = set()
            for qk, tv in _safe_sorted_items(qmap):
                qk_field = f"{prefix}.query_to_template_map"
                qi_v = _parse_nonneg_index_key(qk, qk_field, errs)
                if qi_v is None:
                    continue
                if qi_v in seen_qi:
                    errs.add(
                        f"{prefix}.query_to_template_map.{qi_v}",
                        f"Duplicate query residue index {qi_v} in template mapping.",
                    )
                    continue
                seen_qi.add(qi_v)
                ti_v = _check_int(tv, f"{prefix}.query_to_template_map.{qi_v}", errs, min_val=0)
                if ti_v is not _INVALID:
                    norm_map[str(qi_v)] = ti_v
            out["query_to_template_map"] = norm_map
    else:
        q_idxs = raw.get("query_indices")
        t_idxs = raw.get("template_indices")
        if not isinstance(q_idxs, (list, tuple)) or not isinstance(t_idxs, (list, tuple)):
            errs.add(prefix, f"{prefix}.query_indices and template_indices must be lists of ints.")
        elif len(q_idxs) != len(t_idxs):
            errs.add(prefix, f"{prefix}.query_indices and template_indices must have equal length.")
        else:
            norm_q: list[int] = []
            norm_t: list[int] = []
            q_ok = True
            for i, x in enumerate(q_idxs):
                vx = _check_int(x, f"{prefix}.query_indices[{i}]", errs, min_val=0)
                if vx is _INVALID:
                    q_ok = False
                else:
                    norm_q.append(vx)
            for i, x in enumerate(t_idxs):
                vx = _check_int(x, f"{prefix}.template_indices[{i}]", errs, min_val=0)
                if vx is not _INVALID:
                    norm_t.append(vx)
            if q_ok and len(set(norm_q)) != len(norm_q):
                errs.add(f"{prefix}.query_indices", "Duplicate query_indices in template.")
            out["query_indices"] = norm_q
            out["template_indices"] = norm_t
    return out


def _validate_chain_spec(
    raw: Mapping[Any, Any],
    prefix: str,
    origin_dir: Path,
    errs: _ErrorCollector,
) -> dict[str, Any]:
    if "kind" not in raw:
        errs.add(f"{prefix}.kind", f"{prefix} requires 'kind' in {{'protein', 'ligand'}}.")
        errs.mark_source_path_blocker(prefix)
        return {}
    kind = _check_str(raw["kind"], f"{prefix}.kind", errs, allowed=_ALLOWED_CHAIN_KINDS)
    if kind is _INVALID:
        errs.mark_source_path_blocker(prefix)
        return {}

    if kind == "protein":
        keys = _check_section_keys(raw, _PROTEIN_CHAIN_KEYS, prefix, errs)
        key_set = set(keys)
        if "chain_id" not in key_set:
            errs.add(f"{prefix}.chain_id", f"{prefix} requires non-empty 'chain_id'.")
            chain_id: Any = _INVALID
        else:
            chain_id = _check_str(raw["chain_id"], f"{prefix}.chain_id", errs)

        beid = _check_str(
            raw["business_entity_id"] if "business_entity_id" in key_set else _schema_default("problem.states[].chains[].business_entity_id"),
            f"{prefix}.business_entity_id",
            errs,
            nullable=True,
        )
        copy_idx = _check_int(
            raw["copy_index"] if "copy_index" in key_set else _schema_default("problem.states[].chains[].copy_index"),
            f"{prefix}.copy_index",
            errs,
            min_val=1,
        )
        seq = _check_str(
            raw["sequence"] if "sequence" in key_set else _schema_default("problem.states[].chains[].sequence"),
            f"{prefix}.sequence",
            errs,
            nullable=True,
        )
        length = _check_int(
            raw["length"] if "length" in key_set else _schema_default("problem.states[].chains[].length"),
            f"{prefix}.length",
            errs,
            min_val=1,
            nullable=True,
        )

        eff_seq: str | None = None if seq is _INVALID else seq
        eff_len: int | None = None if length is _INVALID else length

        if seq is not _INVALID and length is not _INVALID:
            if eff_seq is None and eff_len is None:
                errs.add(prefix, f"Protein chain {prefix} requires 'sequence' or 'length'.")
            elif eff_seq is not None:
                if set(eff_seq) - _AA_SET:
                    errs.add(
                        f"{prefix}.sequence",
                        "Unsupported amino acid letter(s) in protein sequence; only the 20 standard amino acids are supported.",
                    )
                if eff_len is not None and eff_len != len(eff_seq):
                    errs.add(f"{prefix}.length", "length disagrees with len(sequence).")
                eff_len = len(eff_seq)

        if "ptms" in key_set and raw["ptms"] is not None:
            ptms_val = raw["ptms"]
            if not isinstance(ptms_val, (list, tuple)):
                errs.add(f"{prefix}.ptms", f"{prefix}.ptms must be an empty list, got {type(ptms_val).__name__}.")
            elif len(ptms_val) > 0:
                errs.add(f"{prefix}.ptms", "PTMs/modifications are unsupported.")

        norm_fixed: dict[str, str] | None = None
        if "fixed_residues" in key_set and raw["fixed_residues"] is not None:
            fmap = _check_mapping(raw["fixed_residues"], f"{prefix}.fixed_residues", errs)
            if fmap is not None:
                norm_fixed = {}
                seen_pos: set[int] = set()
                for k, aa in _safe_sorted_items(fmap):
                    pos = _parse_nonneg_index_key(k, f"{prefix}.fixed_residues", errs)
                    if pos is None:
                        continue
                    if pos in seen_pos:
                        errs.add(
                            f"{prefix}.fixed_residues.{pos}",
                            f"Duplicate residue index {pos} in fixed_residues.",
                        )
                        continue
                    seen_pos.add(pos)
                    if eff_len is not None and pos >= eff_len:
                        errs.add(f"{prefix}.fixed_residues.{pos}", f"{prefix}.fixed_residues.{pos} must be <= {eff_len - 1}.")
                        continue
                    aa_s = _check_str(aa, f"{prefix}.fixed_residues.{pos}", errs, allowed=_AA_SET)
                    if aa_s is _INVALID:
                        continue
                    if eff_seq is not None and pos < len(eff_seq) and eff_seq[pos] != aa_s:
                        errs.add(
                            f"{prefix}.fixed_residues.{pos}",
                            f"fixed_residues entry at position {pos} conflicts with chain sequence.",
                        )
                    else:
                        norm_fixed[str(pos)] = aa_s

        out: dict[str, Any] = {
            "kind": "protein",
            "chain_id": None if chain_id is _INVALID else chain_id,
            "business_entity_id": None if beid is _INVALID else beid,
            "copy_index": 1 if copy_idx is _INVALID else copy_idx,
            "sequence": eff_seq,
            "length": eff_len,
            "ptms": [],
            "fixed_residues": norm_fixed,
        }

        for msa_name in ("unpaired_msa", "paired_msa"):
            path_key = f"{msa_name}_path"
            has_in = msa_name in key_set and raw[msa_name] is not None and raw[msa_name] != ""
            has_p = path_key in key_set and raw[path_key] is not None
            if has_in and has_p:
                errs.add(f"{prefix}.{msa_name}", f"Cannot specify both {msa_name} and {path_key}.")
                errs.mark_source_path_blocker(f"{prefix}.{path_key}")
                out[msa_name] = ""
                out[path_key] = None
            elif has_p:
                pv = _check_path_str(raw[path_key], f"{prefix}.{path_key}", origin_dir, errs)
                out[path_key] = None if pv is _INVALID else pv
                out[msa_name] = ""
            else:
                v = raw.get(msa_name, _schema_default(f"problem.states[].chains[].{msa_name}")) if msa_name in key_set else _schema_default(f"problem.states[].chains[].{msa_name}")
                if v is None:
                    v = ""
                if not isinstance(v, str):
                    errs.add(f"{prefix}.{msa_name}", f"{msa_name} must be str, got {type(v).__name__}.")
                    out[msa_name] = ""
                else:
                    out[msa_name] = v
                out[path_key] = None

        if "homolog_site_mask" in key_set and raw["homolog_site_mask"] is not None:
            mask = raw["homolog_site_mask"]
            if not isinstance(mask, (list, tuple)) or (eff_len is not None and len(mask) != eff_len):
                errs.add(
                    f"{prefix}.homolog_site_mask",
                    "homolog_site_mask must be a list[bool] matching protein chain length.",
                )
                out["homolog_site_mask"] = None
            else:
                mask_out: list[bool] = []
                for i, x in enumerate(mask):
                    bx = _check_bool(x, f"{prefix}.homolog_site_mask[{i}]", errs)
                    if bx is not _INVALID:
                        mask_out.append(bx)
                out["homolog_site_mask"] = mask_out
        else:
            out["homolog_site_mask"] = None

        if "templates" in key_set:
            tpls = raw["templates"]
            if not isinstance(tpls, (list, tuple)):
                errs.add(f"{prefix}.templates", "templates must be a list.")
                errs.mark_source_path_blocker(f"{prefix}.templates")
                out["templates"] = []
            else:
                tpl_out: list[dict[str, Any]] = []
                for i, t in enumerate(tpls):
                    tm = _check_mapping(t, f"{prefix}.templates[{i}]", errs)
                    if tm is not None:
                        tpl_out.append(_validate_template_spec(tm, f"{prefix}.templates[{i}]", origin_dir, errs))
                    else:
                        errs.mark_source_path_blocker(f"{prefix}.templates")
                out["templates"] = tpl_out
        else:
            out["templates"] = _schema_default("problem.states[].chains[].templates")
        return out

    # Ligand chain
    keys = _check_section_keys(raw, _LIGAND_CHAIN_KEYS, prefix, errs)
    key_set = set(keys)
    if "chain_id" not in key_set:
        errs.add(f"{prefix}.chain_id", f"{prefix} requires non-empty 'chain_id'.")
        chain_id = _INVALID
    else:
        chain_id = _check_str(raw["chain_id"], f"{prefix}.chain_id", errs)

    if "ligand_kind" not in key_set:
        errs.add(f"{prefix}.ligand_kind", f"{prefix} requires 'ligand_kind' in {{'ccd', 'smiles', 'user_ccd'}}.")
        lig_kind: Any = _INVALID
    else:
        lig_kind = _check_str(raw["ligand_kind"], f"{prefix}.ligand_kind", errs, allowed=_ALLOWED_LIGAND_KINDS)

    has_uccd_in = "user_ccd_mmcif" in key_set and raw["user_ccd_mmcif"] is not None
    has_uccd_p = "user_ccd_path" in key_set and raw["user_ccd_path"] is not None
    if has_uccd_in and has_uccd_p:
        errs.add(f"{prefix}.user_ccd_mmcif", "Cannot specify both user_ccd_mmcif and user_ccd_path.")
        errs.mark_source_path_blocker(f"{prefix}.user_ccd_path")

    ccd_ids: list[str] = []
    ccd_ok = True
    if "ccd_ids" in key_set:
        ccd_raw = raw["ccd_ids"]
        if not isinstance(ccd_raw, (list, tuple)):
            errs.add(f"{prefix}.ccd_ids", "ccd_ids must be a list of strings.")
            ccd_ok = False
        else:
            for i, c in enumerate(ccd_raw):
                vc = _check_str(c, f"{prefix}.ccd_ids[{i}]", errs)
                if vc is _INVALID:
                    ccd_ok = False
                else:
                    ccd_ids.append(vc)

    smiles = _check_str(
        raw["smiles"] if "smiles" in key_set else _schema_default("problem.states[].chains[].smiles"),
        f"{prefix}.smiles",
        errs,
        nullable=True,
    )
    user_ccd_mmcif = (
        _check_str(raw["user_ccd_mmcif"], f"{prefix}.user_ccd_mmcif", errs, nullable=True)
        if has_uccd_in
        else None
    )
    user_ccd_path = (
        _check_path_str(raw["user_ccd_path"], f"{prefix}.user_ccd_path", origin_dir, errs)
        if has_uccd_p
        else None
    )
    beid = _check_str(
        raw["business_entity_id"] if "business_entity_id" in key_set else _schema_default("problem.states[].chains[].business_entity_id"),
        f"{prefix}.business_entity_id",
        errs,
        nullable=True,
    )
    copy_idx = _check_int(
        raw["copy_index"] if "copy_index" in key_set else _schema_default("problem.states[].chains[].copy_index"),
        f"{prefix}.copy_index",
        errs,
        min_val=1,
    )
    desc = _check_str(
        raw["description"] if "description" in key_set else _schema_default("problem.states[].chains[].description"),
        f"{prefix}.description",
        errs,
        nullable=True,
    )

    if lig_kind is not _INVALID and ccd_ok and smiles is not _INVALID:
        if lig_kind == "ccd" and (not ccd_ids or smiles is not None):
            errs.add(prefix, "CCD ligand requires non-empty ccd_ids and smiles=None.")
        elif lig_kind == "smiles" and (not smiles or ccd_ids):
            errs.add(prefix, "SMILES ligand requires non-empty smiles and empty ccd_ids.")
        elif lig_kind == "user_ccd" and (not ccd_ids or (not has_uccd_in and not has_uccd_p)):
            errs.add(prefix, "user_ccd ligand requires non-empty ccd_ids and user_ccd_mmcif/user_ccd_path.")

    return {
        "kind": "ligand",
        "chain_id": None if chain_id is _INVALID else chain_id,
        "business_entity_id": None if beid is _INVALID else beid,
        "copy_index": 1 if copy_idx is _INVALID else copy_idx,
        "ligand_kind": None if lig_kind is _INVALID else lig_kind,
        "ccd_ids": ccd_ids,
        "smiles": None if smiles is _INVALID else smiles,
        "user_ccd_mmcif": None if user_ccd_mmcif is _INVALID else user_ccd_mmcif,
        "user_ccd_path": None if user_ccd_path is _INVALID else user_ccd_path,
        "description": None if desc is _INVALID else desc,
    }


def _validate_state_spec(
    raw: Mapping[Any, Any],
    prefix: str,
    origin_dir: Path,
    errs: _ErrorCollector,
) -> dict[str, Any]:
    allowed = frozenset(_schema_children("problem.states[]"))
    keys = _check_section_keys(raw, allowed, prefix, errs)
    key_set = set(keys)

    if "state_id" not in key_set:
        errs.add(f"{prefix}.state_id", f"{prefix} requires non-empty 'state_id'.")
        state_id: Any = _INVALID
    else:
        state_id = _check_str(raw["state_id"], f"{prefix}.state_id", errs)

    chains: list[dict[str, Any]] = []
    if "chains" not in key_set or not isinstance(raw["chains"], (list, tuple)) or not raw["chains"]:
        errs.add(f"{prefix}.chains", f"{prefix} requires non-empty 'chains' list.")
        errs.mark_source_path_blocker(f"{prefix}.chains")
    else:
        for i, c in enumerate(raw["chains"]):
            cm = _check_mapping(c, f"{prefix}.chains[{i}]", errs)
            if cm is not None:
                chains.append(_validate_chain_spec(cm, f"{prefix}.chains[{i}]", origin_dir, errs))
            else:
                errs.mark_source_path_blocker(f"{prefix}.chains")

    has_uccd_in = "user_ccd_mmcif" in key_set and raw["user_ccd_mmcif"] is not None
    has_uccd_p = "user_ccd_path" in key_set and raw["user_ccd_path"] is not None
    if has_uccd_in and has_uccd_p:
        errs.add(f"{prefix}.user_ccd_mmcif", "Cannot specify both user_ccd_mmcif and user_ccd_path.")
        errs.mark_source_path_blocker(f"{prefix}.user_ccd_path")

    bindings: list[dict[str, Any]] = []
    if "design_bindings" in key_set:
        bindings_raw = raw["design_bindings"]
        if not isinstance(bindings_raw, (list, tuple)):
            errs.add(f"{prefix}.design_bindings", "design_bindings must be a list.")
        else:
            b_allowed = frozenset(_schema_children("problem.states[].design_bindings[]"))
            for i, b in enumerate(bindings_raw):
                b_prefix = f"{prefix}.design_bindings[{i}]"
                bm = _check_mapping(b, b_prefix, errs)
                if bm is None:
                    continue
                b_keys = set(_check_section_keys(bm, b_allowed, b_prefix, errs))
                missing_req = False
                for req in ("chain_id", "residue_indices", "var_id", "var_indices"):
                    if req not in b_keys:
                        errs.add(f"{b_prefix}.{req}", f"Missing required field '{req}'.")
                        missing_req = True
                if missing_req:
                    continue
                v_idxs = bm["var_indices"]
                r_idxs = bm["residue_indices"]
                nv: list[int] = []
                nr: list[int] = []
                if (
                    not isinstance(v_idxs, (list, tuple))
                    or not isinstance(r_idxs, (list, tuple))
                    or not v_idxs
                    or len(v_idxs) != len(r_idxs)
                ):
                    errs.add(b_prefix, "var_indices and residue_indices must be non-empty equal-length int lists.")
                else:
                    for j, x in enumerate(v_idxs):
                        vx = _check_int(x, f"{b_prefix}.var_indices[{j}]", errs, min_val=0)
                        if vx is not _INVALID:
                            nv.append(vx)
                    r_ok = True
                    for j, x in enumerate(r_idxs):
                        rx = _check_int(x, f"{b_prefix}.residue_indices[{j}]", errs, min_val=0)
                        if rx is _INVALID:
                            r_ok = False
                        else:
                            nr.append(rx)
                    if r_ok and len(set(nr)) != len(nr):
                        errs.add(f"{b_prefix}.residue_indices", "Duplicate residue_indices in binding.")
                vid = _check_str(bm["var_id"], f"{b_prefix}.var_id", errs)
                cid = _check_str(bm["chain_id"], f"{b_prefix}.chain_id", errs)
                bindings.append({
                    "var_id": None if vid is _INVALID else vid,
                    "var_indices": nv,
                    "chain_id": None if cid is _INVALID else cid,
                    "residue_indices": nr,
                })

    bonded: list[list[list[Any]]] = []
    if "bonded_atom_pairs" in key_set:
        bonded_raw = raw["bonded_atom_pairs"]
        if not isinstance(bonded_raw, (list, tuple)):
            errs.add(f"{prefix}.bonded_atom_pairs", "bonded_atom_pairs must be a list.")
        else:
            for i, pair in enumerate(bonded_raw):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    errs.add(f"{prefix}.bonded_atom_pairs[{i}]", "Each bonded_atom_pair must have 2 endpoints.")
                    continue
                norm_pair: list[list[Any]] = []
                pair_ok = True
                for j, ep in enumerate(pair):
                    if not isinstance(ep, (list, tuple)) or len(ep) != 3:
                        errs.add(f"{prefix}.bonded_atom_pairs[{i}][{j}]", "Endpoint must be [chain_id, res_id, atom_name].")
                        pair_ok = False
                        continue
                    cid = _check_str(ep[0], f"{prefix}.bonded_atom_pairs[{i}][{j}][0]", errs)
                    rid = _check_int(ep[1], f"{prefix}.bonded_atom_pairs[{i}][{j}][1]", errs, min_val=1)
                    aname = _check_str(ep[2], f"{prefix}.bonded_atom_pairs[{i}][{j}][2]", errs)
                    if cid is _INVALID or rid is _INVALID or aname is _INVALID:
                        pair_ok = False
                    else:
                        norm_pair.append([cid, rid, aname])
                if pair_ok:
                    bonded.append(norm_pair)

    token_buckets: list[int] | None = None
    if "token_buckets" in key_set and raw["token_buckets"] is not None:
        tb_raw = raw["token_buckets"]
        if not isinstance(tb_raw, (list, tuple)) or not tb_raw:
            errs.add(f"{prefix}.token_buckets", "token_buckets must be a non-empty list of ints or null.")
        else:
            tb_vals: list[int] = []
            tb_ok = True
            for i, b in enumerate(tb_raw):
                vb = _check_int(b, f"{prefix}.token_buckets[{i}]", errs, min_val=1)
                if vb is _INVALID:
                    tb_ok = False
                else:
                    tb_vals.append(vb)
            if tb_ok and any(tb_vals[i] >= tb_vals[i + 1] for i in range(len(tb_vals) - 1)):
                errs.add(f"{prefix}.token_buckets", "token_buckets must be strictly increasing.")
            elif tb_ok:
                token_buckets = tb_vals

    ref_date: str | None = None
    if "ref_max_modified_date" in key_set and raw["ref_max_modified_date"] is not None:
        rd_raw = raw["ref_max_modified_date"]
        if isinstance(rd_raw, datetime.date) and not isinstance(rd_raw, datetime.datetime):
            rd_raw = rd_raw.isoformat()
        rd_s = _check_str(rd_raw, f"{prefix}.ref_max_modified_date", errs)
        if rd_s is not _INVALID:
            try:
                datetime.date.fromisoformat(rd_s)
                ref_date = rd_s
            except ValueError as exc:
                errs.add(
                    f"{prefix}.ref_max_modified_date",
                    "Invalid ISO-8601 date format (expected YYYY-MM-DD).",
                    cause=exc,
                )

    norm_refs: dict[str, dict[str, Any]] = {}
    if "reference_structures" in key_set:
        refs_map = _check_mapping(raw["reference_structures"], f"{prefix}.reference_structures", errs)
        if refs_map is None:
            errs.mark_source_path_blocker(f"{prefix}.reference_structures")
        else:
            ref_allowed = frozenset(_schema_children("problem.states[].reference_structures.<name>"))
            for rname, rval in _safe_sorted_items(refs_map):
                if not isinstance(rname, str) or not rname.strip():
                    errs.add(
                        f"{prefix}.reference_structures",
                        f"{prefix}.reference_structures keys must be non-empty strings, got {type(rname).__name__}.",
                    )
                    errs.mark_source_path_blocker(f"{prefix}.reference_structures")
                    continue
                r_prefix = f"{prefix}.reference_structures.<name>"
                rm = _check_mapping(rval, r_prefix, errs)
                if rm is None:
                    errs.mark_source_path_blocker(f"{r_prefix}.coordinates_path")
                    continue
                r_keys = set(_check_section_keys(rm, ref_allowed, r_prefix, errs))
                has_c_in = "coordinates" in r_keys and rm["coordinates"] is not None
                has_c_p = "coordinates_path" in r_keys and rm["coordinates_path"] is not None
                if has_c_in == has_c_p:
                    errs.add(r_prefix, "Reference structure requires exactly one of 'coordinates' or 'coordinates_path'.")
                    errs.mark_source_path_blocker(f"{r_prefix}.coordinates_path")

                meta_raw = rm["metadata"] if "metadata" in r_keys else _schema_default("problem.states[].reference_structures.<name>.metadata")
                meta_map = _check_mapping(meta_raw, f"{r_prefix}.metadata", errs)
                meta_val = {} if meta_map is None else _check_json_finite(meta_map, f"{r_prefix}.metadata", errs)

                tok_val: list[int] | None = None
                if "token_indices" in r_keys and rm["token_indices"] is not None:
                    ti_raw = rm["token_indices"]
                    if not isinstance(ti_raw, (list, tuple)):
                        errs.add(f"{r_prefix}.token_indices", "token_indices must be a list of ints or null.")
                    else:
                        tok_list: list[int] = []
                        for i, x in enumerate(ti_raw):
                            vx = _check_int(x, f"{r_prefix}.token_indices[{i}]", errs, min_val=0)
                            if vx is not _INVALID:
                                tok_list.append(vx)
                        tok_val = tok_list

                entry: dict[str, Any] = {
                    "metadata": {} if meta_val is _INVALID else meta_val,
                    "token_indices": tok_val,
                    "coordinates": None,
                    "coordinates_path": None,
                    "atom_mask": None,
                }
                r_sort_base = _append_source_key(f"{prefix}.reference_structures", rname)
                if has_c_in:
                    cv, c_shape = _check_reference_coordinates(
                        rm["coordinates"],
                        f"{r_prefix}.coordinates",
                        errs,
                        sort_prefix=f"{r_sort_base}.coordinates",
                    )
                    entry["coordinates"] = None if cv is _INVALID else cv
                    if "atom_mask" not in r_keys or rm["atom_mask"] is None:
                        errs.add(
                            f"{r_prefix}.atom_mask",
                            "Inline reference coordinates require atom_mask.",
                            sort_key=f"{r_sort_base}.atom_mask",
                        )
                    else:
                        am, _ = _check_reference_atom_mask(
                            rm["atom_mask"],
                            f"{r_prefix}.atom_mask",
                            errs,
                            expected_shape=None if c_shape is None else c_shape[:-1],
                            sort_prefix=f"{r_sort_base}.atom_mask",
                        )
                        entry["atom_mask"] = None if am is _INVALID else am
                elif has_c_p:
                    cp = _check_path_str(
                        rm["coordinates_path"],
                        f"{r_prefix}.coordinates_path",
                        origin_dir,
                        errs,
                        sort_key=f"{r_sort_base}.coordinates_path",
                    )
                    entry["coordinates_path"] = None if cp is _INVALID else cp
                    if "atom_mask" in r_keys and rm["atom_mask"] is not None:
                        am, _ = _check_reference_atom_mask(
                            rm["atom_mask"],
                            f"{r_prefix}.atom_mask",
                            errs,
                            expected_shape=None,
                            sort_prefix=f"{r_sort_base}.atom_mask",
                        )
                        entry["atom_mask"] = None if am is _INVALID else am
                norm_refs[rname] = entry

    def _sval(name: str) -> Any:
        return raw[name] if name in key_set else _schema_default(f"problem.states[].{name}")

    uccd_mmcif = (
        _check_str(raw["user_ccd_mmcif"], f"{prefix}.user_ccd_mmcif", errs, nullable=True)
        if has_uccd_in
        else None
    )
    uccd_path = (
        _check_path_str(raw["user_ccd_path"], f"{prefix}.user_ccd_path", origin_dir, errs)
        if has_uccd_p
        else None
    )
    need_pairing_raw = _sval("need_msa_pairing")
    need_pairing = None if need_pairing_raw is None else _check_bool(need_pairing_raw, f"{prefix}.need_msa_pairing", errs)
    resolve_ov = _check_bool(_sval("resolve_msa_overlaps"), f"{prefix}.resolve_msa_overlaps", errs)
    max_tpl = _check_int(_sval("max_templates"), f"{prefix}.max_templates", errs, min_val=0)
    msa_crop = _check_int(_sval("msa_crop_size"), f"{prefix}.msa_crop_size", errs, min_val=1)
    max_paired = _check_int(_sval("max_paired_sequence_per_species"), f"{prefix}.max_paired_sequence_per_species", errs, min_val=1)
    feat_seed = _check_int(_sval("feature_seed"), f"{prefix}.feature_seed", errs, min_val=0, max_val=2**32 - 1, nullable=True)
    conf_iter = _check_int(_sval("conformer_max_iterations"), f"{prefix}.conformer_max_iterations", errs, min_val=1, nullable=True)
    drop_leaving = _check_bool(_sval("drop_ligand_leaving_atoms"), f"{prefix}.drop_ligand_leaving_atoms", errs)
    fix_glycans = _check_bool(_sval("fix_standalone_glycans"), f"{prefix}.fix_standalone_glycans", errs)

    return {
        "state_id": None if state_id is _INVALID else state_id,
        "chains": chains,
        "design_bindings": bindings,
        "bonded_atom_pairs": bonded,
        "user_ccd_mmcif": None if uccd_mmcif is _INVALID else uccd_mmcif,
        "user_ccd_path": None if uccd_path is _INVALID else uccd_path,
        "reference_structures": norm_refs,
        "need_msa_pairing": None if need_pairing is _INVALID else need_pairing,
        "resolve_msa_overlaps": True if resolve_ov is _INVALID else resolve_ov,
        "max_templates": 4 if max_tpl is _INVALID else max_tpl,
        "msa_crop_size": 16384 if msa_crop is _INVALID else msa_crop,
        "max_paired_sequence_per_species": 600 if max_paired is _INVALID else max_paired,
        "token_buckets": token_buckets,
        "feature_seed": None if feat_seed is _INVALID else feat_seed,
        "conformer_max_iterations": None if conf_iter is _INVALID else conf_iter,
        "ref_max_modified_date": ref_date,
        "drop_ligand_leaving_atoms": True if drop_leaving is _INVALID else drop_leaving,
        "fix_standalone_glycans": False if fix_glycans is _INVALID else fix_glycans,
    }


def _validate_problem_section(raw: Mapping[Any, Any], origin_dir: Path, errs: _ErrorCollector) -> dict[str, Any]:
    allowed = frozenset(_schema_children("problem"))
    keys = _check_section_keys(raw, allowed, "problem", errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "aa_alphabet":
            if (
                not isinstance(val, (list, tuple))
                or len(val) != 20
                or not all(isinstance(ch, str) for ch in val)
                or set(val) != _AA_SET
            ):
                errs.add(
                    "problem.aa_alphabet",
                    "problem.aa_alphabet must be a 20-letter bijection of the standard amino acids.",
                )
            else:
                out[key] = list(val)
        elif key == "init_mode":
            v = _check_str(val, "problem.init_mode", errs, allowed=_ALLOWED_INIT_MODES)
            if v is not _INVALID:
                out[key] = v
        elif key == "init_std":
            v = _check_float(val, "problem.init_std", errs, min_val=0.0)
            if v is not _INVALID:
                out[key] = v
        elif key == "init_sequence_logit":
            v = _check_float(val, "problem.init_sequence_logit", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "init_sequences":
            if val is None:
                out[key] = None
            else:
                sm = _check_mapping(val, "problem.init_sequences", errs)
                if sm is not None:
                    norm_s: dict[str, str] = {}
                    for vid, raw_seq in _safe_sorted_items(sm):
                        if not isinstance(vid, str) or not vid.strip():
                            errs.add(
                                "problem.init_sequences",
                                f"problem.init_sequences keys must be non-empty strings, got {type(vid).__name__}.",
                            )
                            continue
                        if not isinstance(raw_seq, str) or not raw_seq.strip():
                            errs.add(
                                "problem.init_sequences",
                                f"problem.init_sequences values must be non-empty strings, got {type(raw_seq).__name__}.",
                                sort_key=f"problem.init_sequences.{vid}",
                            )
                            continue
                        seq = raw_seq
                        if set(seq) - _AA_SET:
                            errs.add(
                                "problem.init_sequences",
                                "Sequence contains unsupported amino acid letter(s); only the 20 standard amino acids are supported.",
                                sort_key=f"problem.init_sequences.{vid}",
                            )
                        else:
                            norm_s[vid] = seq
                    out[key] = norm_s
        elif key == "init_vars":
            if val is None:
                out[key] = None
            else:
                v = _check_init_vars_mapping(val, "problem.init_vars", errs)
                if v is not _INVALID:
                    out[key] = v
        elif key == "init_vars_path":
            v = _check_path_str(val, "problem.init_vars_path", origin_dir, errs, nullable=True)
            if v is not _INVALID:
                out[key] = v
        elif key == "design_vars":
            dm = _check_mapping(val, "problem.design_vars", errs)
            if dm is not None:
                norm_dv: dict[str, int] = {}
                for vid, vlen in _safe_sorted_items(dm):
                    if not isinstance(vid, str) or not vid.strip():
                        errs.add(
                            "problem.design_vars",
                            f"problem.design_vars keys must be non-empty strings, got {type(vid).__name__}.",
                        )
                        continue
                    if not _is_int(vlen) or vlen < 1:
                        errs.add(
                            "problem.design_vars",
                            f"problem.design_vars values must be int >= 1 (got {type(vlen).__name__}).",
                            sort_key=f"problem.design_vars.{vid}",
                        )
                        iv = _INVALID
                    elif _exceeds_int_str_digits_limit(vlen):
                        errs.add(
                            "problem.design_vars",
                            "problem.design_vars values exceed the supported integer decimal digit limit.",
                            sort_key=f"problem.design_vars.{vid}",
                        )
                        iv = _INVALID
                    else:
                        iv = int(vlen)
                    if iv is not _INVALID:
                        norm_dv[vid] = iv
                out[key] = norm_dv
        elif key == "states":
            if not isinstance(val, (list, tuple)) or not val:
                errs.add("problem.states", "problem.states must be a non-empty list of state tables.")
                errs.mark_source_path_blocker("problem.states")
            else:
                states_out: list[dict[str, Any]] = []
                for i, s in enumerate(val):
                    sm = _check_mapping(s, f"problem.states[{i}]", errs)
                    if sm is not None:
                        states_out.append(_validate_state_spec(sm, f"problem.states[{i}]", origin_dir, errs))
                    else:
                        errs.mark_source_path_blocker("problem.states")
                out[key] = states_out
    if out.get("init_vars") is not None and out.get("init_vars_path") is not None:
        errs.add("problem.init_vars", "Cannot specify both problem.init_vars and problem.init_vars_path.")
        errs.mark_source_path_blocker("problem.init_vars_path")
    return out


def _validate_document_sections(
    mapping: Mapping[Any, Any],
    origin_dir: Path,
    errs: _ErrorCollector,
    *,
    operation: Literal["run", "score"],
    effective_opt_id: str | None = None,
    skip_sections: frozenset[str] = frozenset(),
    skip_eval_loss: bool = False,
    is_override: bool = False,
) -> dict[str, Any]:
    keys = _check_section_keys(mapping, _TOP_LEVEL_SECTIONS, "", errs)
    out: dict[str, Any] = {}
    for sec in keys:
        if sec in skip_sections:
            continue
        val = mapping[sec]
        if sec == "version":
            out["version"] = val
        elif sec == "run":
            m = _check_mapping(val, "run", errs)
            if m is not None:
                out["run"] = _validate_run_section(m, errs, operation=operation)
        elif sec == "model":
            m = _check_mapping(val, "model", errs)
            if m is not None:
                out["model"] = _validate_model_section(m, origin_dir, errs)
            else:
                errs.mark_source_path_blocker("model.weights_path")
        elif sec == "precision":
            m = _check_mapping(val, "precision", errs)
            if m is not None:
                out["precision"] = _validate_precision_section(m, errs)
        elif sec == "eval":
            m = _check_mapping(val, "eval", errs)
            if m is not None:
                out["eval"] = _validate_eval_section(m, errs, skip_loss=skip_eval_loss)
        elif sec == "problem":
            m = _check_mapping(val, "problem", errs)
            if m is not None:
                out["problem"] = _validate_problem_section(m, origin_dir, errs)
            else:
                errs.mark_source_path_blocker("problem")
        elif sec == "schedule":
            m = _check_mapping(val, "schedule", errs)
            if m is not None:
                out["schedule"] = _validate_schedule_section(
                    m,
                    errs,
                    is_override=is_override,
                    operation=operation,
                )
        elif sec == "loss":
            m = _check_mapping(val, "loss", errs)
            if m is not None:
                out["loss"] = _validate_loss_section(m, "loss", errs)
        elif sec == "optimizer":
            m = _check_mapping(val, "optimizer", errs)
            if m is not None:
                out["optimizer"] = _validate_optimizer_section(m, errs, effective_opt_id=effective_opt_id)
    return out


# ---------------------------------------------------------------------------
# Built-in Optimizer Precision & Effective-LR Validation (CONFIG)
# ---------------------------------------------------------------------------


# Empirically verified exact IEEE-754 float32 RNE thresholds for bfloat16 conversion
# (matches jax.numpy.asarray(..., jnp.bfloat16) and ml_dtypes.bfloat16 to 1 float64 ULP):
#   - 1.0 - 2^-9     (0x3F7F8000): midpoint between max bf16 < 1 (0x3F7F) and 1.0 (0x3F80, even)
#   - 2^-134         (0x00008000): midpoint between 0.0 (0x0000, even) and min bf16 subnormal (0x0001)
#   - (2-2^-8)*2^127 (0x7F7F8000): midpoint between max finite bf16 (0x7F7F) and +inf (0x7F80, even)
_BF16_ROUNDS_TO_ONE_F32: Final[float] = 1.0 - 2.0**-9
_BF16_UNDERFLOWS_TO_ZERO_F32: Final[float] = 2.0**-134
_BF16_OVERFLOWS_TO_INF_F32: Final[float] = (2.0 - 2.0**-8) * (2.0**127)


def _cast_to_f32_or_inf(value: float) -> float:
    """Convert Python float64 to IEEE-754 binary32, returning signed inf on OverflowError."""
    fx = _safe_to_finite_float(value)
    if fx is None:
        if isinstance(value, int) and not isinstance(value, bool):
            return math.inf if value >= 0 else -math.inf
        return float(value) if isinstance(value, float) else math.nan
    try:
        return struct.unpack(">f", struct.pack(">f", fx))[0]
    except OverflowError:
        return math.copysign(math.inf, fx)


def _converts_nonfinite_in_param_dtype(value: float, param_dtype: str) -> bool:
    """Return True iff ``value`` becomes NaN or +-Inf when cast to ``param_dtype``."""
    fx = _safe_to_finite_float(value)
    if fx is None:
        return True
    if param_dtype == "float64":
        return False
    x_f32 = _cast_to_f32_or_inf(fx)
    if not math.isfinite(x_f32):
        return True
    if param_dtype == "bfloat16":
        return abs(x_f32) >= _BF16_OVERFLOWS_TO_INF_F32
    return False


def _rounds_to_one_in_param_dtype(value: float, param_dtype: str) -> bool:
    """Return True iff non-negative ``value`` casts to >= 1.0 (or non-finite) in ``param_dtype``."""
    if _converts_nonfinite_in_param_dtype(value, param_dtype):
        return True
    fx = _safe_to_finite_float(value)
    if fx is None:
        return True
    if param_dtype == "float64":
        return fx >= 1.0
    x_f32 = _cast_to_f32_or_inf(fx)
    if param_dtype == "float32":
        return x_f32 >= 1.0
    if param_dtype == "bfloat16":
        return x_f32 >= _BF16_ROUNDS_TO_ONE_F32
    return False


def _underflows_to_zero_in_param_dtype(value: float, param_dtype: str) -> bool:
    """Return True iff finite non-negative ``value`` casts to <= 0.0 in ``param_dtype``."""
    fx = _safe_to_finite_float(value)
    if fx is None:
        return False
    if param_dtype == "float64":
        return fx <= 0.0
    x_f32 = _cast_to_f32_or_inf(fx)
    if param_dtype == "float32":
        return x_f32 <= 0.0
    if param_dtype == "bfloat16":
        return x_f32 <= _BF16_UNDERFLOWS_TO_ZERO_F32
    return False


def _eval_static_schedule_scalar(
    spec: Any,
    local_step: int,
    phase_steps: int,
    *,
    terminal: bool = False,
) -> tuple[float | None, bool]:
    """Evaluate a validated static scalar or ``ParamCurve`` mapping at ``(local_step, phase_steps)`` or terminal ``u=1``.

    Returns ``(value, is_numeric_or_curve)``. Matches ``core/schedule.py:ParamCurve.evaluate``
    and ``ParamCurve.terminal_value`` exactly for pure stdlib static preflight
    (no JAX/NumPy, O(1) per sampled step).
    """
    if isinstance(spec, bool):
        return None, False
    if isinstance(spec, (int, float)):
        return _safe_to_finite_float(spec), True
    if isinstance(spec, Mapping) and "start" in spec:
        s = _safe_to_finite_float(spec.get("start"))
        raw_end = spec.get("end")
        e = s if raw_end is None else _safe_to_finite_float(raw_end)
        if s is None or e is None:
            return None, True
        if terminal:
            u = 1.0
        else:
            if phase_steps <= 0:
                return None, True
            conv = spec.get("endpoint_convention", "zero_to_one")
            if conv == "zero_to_one":
                u = 0.0 if phase_steps == 1 else local_step / (phase_steps - 1)
            elif conv == "colabdesign_1based":
                u = (local_step + 1) / phase_steps
            elif conv == "switchcraft_0based":
                u = local_step / phase_steps
            else:
                return None, True
        curve = spec.get("curve", "linear")
        try:
            if curve == "constant" or s == e:
                val = s
            elif curve == "linear":
                val = s + (e - s) * u
            elif curve == "quadratic_decay":
                val = e + (s - e) * ((1.0 - u) ** 2)
            elif curve == "cosine":
                val = e + 0.5 * (s - e) * (1.0 + math.cos(math.pi * u))
            elif curve == "exponential":
                if s <= 0.0 or e <= 0.0:
                    return None, True
                val = s * ((e / s) ** u)
            else:
                return None, True
        except (OverflowError, ZeroDivisionError, ValueError):
            return None, True
        return (val if math.isfinite(val) else None), True
    return None, False


def _collect_active_effective_lr_errors(
    effective_cfg: Mapping[str, Any],
    *,
    base_lr: float | None,
    param_dtype: str,
    errs: _ErrorCollector,
) -> None:
    """Sound O(num_phases) static preflight for active ``eff_lr = raw_lr * raw_scale`` in ``param_dtype``.

    Follows exact ``core/schedule.py:SchedulePhaseSpec.evaluate_state`` and
    ``core/optimizer.py:_resolve_effective_lr`` precedence:
      - ``raw_lr``: ``opt_params['learning_rate']`` > phase/schedule ``learning_rate`` > ``optimizer.params.learning_rate``
      - ``raw_scale``: ``opt_params['lr_scale']`` > ``step_scale * ((1 - soft_weight) + soft_weight * temperature)`` (when ``temp_lr_scaling``) else ``step_scale``
      - Only final Python-float product ``eff_lr = raw_lr * raw_scale`` is cast to ``param_dtype``.
      - Evaluates at most 3 provable executed integer steps ``{0, steps // 2, steps - 1}`` per active phase.
      - Never falsely rejects inactive overridden ``base_lr``, zero-step schedules, compensating factors
        (e.g. ``1e100 * 1e-100 == 1.0``), or correlated compensating curves.
      - Under ``adaptive_plateau``, step ``global_step == 0`` uses ``lr_mult == 1.0``; steps ``>= 1``
        only reject if ``eff_lr * min_lr_multiplier`` still overflows in ``param_dtype``.
    """
    sched_cfg = effective_cfg.get("schedule")
    recorded_fields: set[str] = set()

    def _record_once(field_name: str, message: str) -> None:
        if field_name not in recorded_fields:
            recorded_fields.add(field_name)
            errs.add(field_name, message)

    # Standalone caller without [schedule]: base optimizer learning_rate is active directly with scale 1.0.
    if not isinstance(sched_cfg, Mapping):
        if base_lr is not None and (base_lr < 0.0 or _converts_nonfinite_in_param_dtype(base_lr, param_dtype)):
            _record_once(
                "optimizer.params.learning_rate",
                (
                    f"optimizer.params.learning_rate is not finite/non-negative when converted to "
                    f"precision.param_dtype={param_dtype!r}; use a finite representable value "
                    f"or higher precision (e.g. 'float32'/'float64')."
                ),
            )
        return

    kind = sched_cfg.get("kind") if "kind" in sched_cfg else _schema_default("schedule.kind")
    if not isinstance(kind, str):
        return

    ap = sched_cfg.get("adaptive_plateau")
    ap_enabled = isinstance(ap, Mapping) and bool(ap.get("enabled", True))
    ap_min_lr_mult = 1.0
    if ap_enabled:
        m_val = _safe_to_finite_float(ap.get("min_lr_multiplier", 0.05))
        ap_min_lr_mult = m_val if (m_val is not None and m_val > 0.0) else 0.0

    # Each active phase tuple:
    # (steps, lr_spec, lr_field, step_scale_spec, scale_field, temp_lr_scaling, soft_spec, temp_spec, temp_field, opt_params, opt_params_field)
    active_phases: list[tuple[int, Any, str, Any, str, bool, Any, Any, str, Mapping[str, Any], str]] = []

    if kind == "constant":
        t_steps = sched_cfg.get("total_steps")
        if not isinstance(t_steps, int) or isinstance(t_steps, bool) or t_steps <= 0:
            return  # 0-step / no-update schedule: optimizer.step never executes
        opt_p = sched_cfg.get("opt_params")
        opt_p_map = opt_p if isinstance(opt_p, Mapping) else {}
        lr_spec = sched_cfg.get("learning_rate")
        active_phases.append((
            t_steps,
            lr_spec if lr_spec is not None else base_lr,
            "schedule.learning_rate" if lr_spec is not None else "optimizer.params.learning_rate",
            1.0,
            "schedule.learning_rate" if lr_spec is not None else "optimizer.params.learning_rate",
            False,
            0.0,
            1.0,
            "schedule.temperature",
            opt_p_map,
            "schedule.opt_params",
        ))
    elif kind == "phased":
        raw_phases = sched_cfg.get("phases")
        if not isinstance(raw_phases, (list, tuple)) or not raw_phases:
            return  # 0-step phased schedule (terminal_spec is pure hard eval only)
        for p_idx, ph in enumerate(raw_phases):
            if not isinstance(ph, Mapping):
                continue
            p_steps = ph.get("steps")
            if not isinstance(p_steps, int) or isinstance(p_steps, bool) or p_steps <= 0:
                continue
            prefix = f"schedule.phases[{p_idx}]"
            opt_p = ph.get("opt_params")
            opt_p_map = opt_p if isinstance(opt_p, Mapping) else {}
            ph_lr = ph.get("learning_rate")
            active_phases.append((
                p_steps,
                ph_lr if ph_lr is not None else base_lr,
                f"{prefix}.learning_rate" if ph_lr is not None else "optimizer.params.learning_rate",
                ph.get("step_scale", 1.0),
                f"{prefix}.step_scale",
                bool(ph.get("temp_lr_scaling", False)),
                ph.get("soft_weight", 1.0),
                ph.get("temperature", 1.0),
                f"{prefix}.temperature",
                opt_p_map,
                f"{prefix}.opt_params",
            ))
    elif kind == "colabdesign_3stage":
        lr_val = sched_cfg.get("learning_rate", 0.1)
        end_temp = sched_cfg.get("end_temperature", 0.01)
        s_iters = sched_cfg.get("soft_iters", 300)
        t_iters = sched_cfg.get("temp_iters", 100)
        h_iters = sched_cfg.get("hard_iters", 10)
        if isinstance(s_iters, int) and not isinstance(s_iters, bool) and s_iters > 0:
            active_phases.append((
                s_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.learning_rate",
                True,
                {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "colabdesign_1based"},
                1.0, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(t_iters, int) and not isinstance(t_iters, bool) and t_iters > 0:
            active_phases.append((
                t_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.end_temperature",
                True,
                1.0,
                {"start": 1.0, "end": end_temp, "curve": "quadratic_decay", "endpoint_convention": "colabdesign_1based"},
                "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(h_iters, int) and not isinstance(h_iters, bool) and h_iters > 0:
            active_phases.append((
                h_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.end_temperature",
                True,
                1.0, end_temp, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
    elif kind == "bindcraft2_3stage":
        lr_val = sched_cfg.get("learning_rate", 0.1)
        end_temp = sched_cfg.get("end_temperature", 0.01)
        l_iters = sched_cfg.get("logit_iters", 75)
        a_iters = sched_cfg.get("anneal_iters", 45)
        h_iters = sched_cfg.get("hard_iters", 15)
        if isinstance(l_iters, int) and not isinstance(l_iters, bool) and l_iters > 0:
            active_phases.append((
                l_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.learning_rate",
                True,
                {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "colabdesign_1based"},
                1.0, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(a_iters, int) and not isinstance(a_iters, bool) and a_iters > 0:
            active_phases.append((
                a_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.end_temperature",
                True,
                1.0,
                {"start": 1.0, "end": end_temp, "curve": "quadratic_decay", "endpoint_convention": "colabdesign_1based"},
                "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(h_iters, int) and not isinstance(h_iters, bool) and h_iters > 0:
            active_phases.append((
                h_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.end_temperature",
                True,
                1.0, end_temp, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
    elif kind == "switchcraft_4stage":
        w_lr = sched_cfg.get("warmup_lr", 0.2)
        lr_val = sched_cfg.get("learning_rate", 0.1)
        end_temp = sched_cfg.get("end_temperature", 0.01)
        w_iters = sched_cfg.get("warmup_iters", 30)
        e_iters = sched_cfg.get("explore_iters", 100)
        a_iters = sched_cfg.get("anneal_iters", 100)
        h_iters = sched_cfg.get("hard_iters", 10)
        if isinstance(w_iters, int) and not isinstance(w_iters, bool) and w_iters > 0:
            active_phases.append((
                w_iters, w_lr, "schedule.warmup_lr",
                1.0, "schedule.warmup_lr",
                True, 1.0, 1.0, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(e_iters, int) and not isinstance(e_iters, bool) and e_iters > 0:
            active_phases.append((
                e_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.learning_rate",
                True,
                {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "switchcraft_0based"},
                1.0, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(a_iters, int) and not isinstance(a_iters, bool) and a_iters > 0:
            active_phases.append((
                a_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.end_temperature",
                True,
                1.0,
                {"start": 1.0, "end": end_temp, "curve": "quadratic_decay", "endpoint_convention": "switchcraft_0based"},
                "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(h_iters, int) and not isinstance(h_iters, bool) and h_iters > 0:
            active_phases.append((
                h_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.end_temperature",
                True, 1.0, end_temp, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))

    global_step_offset = 0
    for (
        p_steps,
        lr_spec,
        lr_field,
        step_scale_spec,
        scale_field,
        temp_lr_scaling,
        soft_spec,
        temp_spec,
        temp_field,
        opt_p_map,
        opt_p_field,
    ) in active_phases:
        sample_steps = sorted({0, p_steps // 2, p_steps - 1})
        for local_step in sample_steps:
            gstep = global_step_offset + local_step
            lr_mult_lb = 1.0 if (not ap_enabled or gstep == 0) else ap_min_lr_mult

            # Precedence 1: opt_params['learning_rate'] > phase/schedule learning_rate > optimizer base_lr
            # NOTE: core/schedule preserves opt_params as plain JSON values (never ParamCurve),
            # so built-in optimizer._resolve_effective_lr strictly requires a finite non-negative scalar.
            if "learning_rate" in opt_p_map:
                raw_lr = _safe_to_finite_float(opt_p_map["learning_rate"])
                eff_lr_field = opt_p_field
                if raw_lr is None or raw_lr < 0.0:
                    _record_once(
                        eff_lr_field,
                        (
                            f"{eff_lr_field} learning_rate must be a finite non-negative scalar number "
                            f"for built-in optimizers (ParamCurve tables are supported on phase "
                            f"learning_rate/step_scale, not opt_params)."
                        ),
                    )
                    continue
            else:
                raw_lr, _ = _eval_static_schedule_scalar(lr_spec, local_step, p_steps)
                eff_lr_field = lr_field
                if raw_lr is None or raw_lr < 0.0:
                    _record_once(
                        eff_lr_field,
                        f"{eff_lr_field} evaluates to a non-finite or negative learning rate.",
                    )
                    continue

            # Precedence 2: opt_params['lr_scale'] > step_scale * ((1 - soft) + soft * temp) else step_scale
            # Built-in opt_params['lr_scale'] must likewise be a finite non-negative scalar (not a curve dict).
            if "lr_scale" in opt_p_map:
                raw_scale = _safe_to_finite_float(opt_p_map["lr_scale"])
                eff_scale_field = opt_p_field
                if raw_scale is None or raw_scale < 0.0:
                    _record_once(
                        eff_scale_field,
                        (
                            f"{eff_scale_field} lr_scale must be a finite non-negative scalar number "
                            f"for built-in optimizers (ParamCurve tables are supported on phase "
                            f"learning_rate/step_scale, not opt_params)."
                        ),
                    )
                    continue
            else:
                step_scale_v, _ = _eval_static_schedule_scalar(step_scale_spec, local_step, p_steps)
                if step_scale_v is None or step_scale_v < 0.0:
                    _record_once(
                        scale_field,
                        f"{scale_field} evaluates to a non-finite or negative step scale.",
                    )
                    continue
                if temp_lr_scaling:
                    soft_v, _ = _eval_static_schedule_scalar(soft_spec, local_step, p_steps)
                    temp_v, _ = _eval_static_schedule_scalar(temp_spec, local_step, p_steps)
                    if soft_v is None or temp_v is None:
                        continue
                    temp_factor = (1.0 - soft_v) + soft_v * temp_v
                    raw_scale = step_scale_v * temp_factor
                    eff_scale_field = (
                        temp_field
                        if (not math.isfinite(temp_factor) or _converts_nonfinite_in_param_dtype(temp_factor, param_dtype))
                        else scale_field
                    )
                else:
                    raw_scale = step_scale_v
                    eff_scale_field = scale_field

            if not math.isfinite(raw_scale) or raw_scale < 0.0:
                _record_once(
                    eff_scale_field,
                    f"{eff_scale_field} produces a non-finite effective lr_scale in precision.param_dtype={param_dtype!r}.",
                )
                continue

            # Exact AdaptivePlateauSchedule._wrap_state + core/optimizer.py:_resolve_effective_lr order:
            # lr_scale is multiplied by lr_multiplier first, then multiplied by raw_lr in Python float64.
            # Compensating finite factors (e.g. 1e100 * 1e-100 == 1.0 or 1e100 * 0.0 == 0.0) stay finite!
            eff_scale_proven = float(raw_scale) * lr_mult_lb
            eff_lr_proven = float(raw_lr) * eff_scale_proven
            if not math.isfinite(eff_lr_proven) or _converts_nonfinite_in_param_dtype(eff_lr_proven, param_dtype):
                if _converts_nonfinite_in_param_dtype(raw_lr, param_dtype):
                    target_field = eff_lr_field
                elif _converts_nonfinite_in_param_dtype(raw_scale, param_dtype):
                    target_field = eff_scale_field
                else:
                    target_field = min(eff_lr_field, eff_scale_field)
                _record_once(
                    target_field,
                    (
                        f"Active effective learning rate from {target_field} overflows to non-finite "
                        f"in precision.param_dtype={param_dtype!r}; use a finite representable value "
                        f"or higher precision (e.g. 'float32'/'float64')."
                    ),
                )
        global_step_offset += p_steps


def _collect_builtin_optimizer_precision_errors(
    effective_cfg: Mapping[str, Any],
    errs: _ErrorCollector,
) -> None:
    """Validate built-in optimizer effective coefficients against ``precision.param_dtype``.

    Integrates into ``resolve_config``'s ``config.merged`` collector for ``operation='run'``
    and powers standalone ``validate_builtin_optimizer_precision`` for ``resume`` /
    ``check(resume)`` so both paths share one authoritative rule and preserve same-stage
    lexicographic field precedence.
    """
    if not isinstance(effective_cfg, Mapping):
        return
    opt_cfg = effective_cfg.get("optimizer")
    prec_cfg = effective_cfg.get("precision")
    if not isinstance(opt_cfg, Mapping) or not isinstance(prec_cfg, Mapping):
        return

    opt_id = opt_cfg.get("id")
    if opt_id not in BUILTIN_OPTIMIZER_IDS:
        return

    param_dtype = prec_cfg.get("param_dtype")
    if param_dtype not in _ALLOWED_FLOAT_DTYPES:
        return

    raw_params = opt_cfg.get("params")
    if not isinstance(raw_params, Mapping):
        return

    defaults_map = _BUILTIN_SGD_DEFAULTS if opt_id == "hallucination_lab.sgd" else _BUILTIN_ADAM_DEFAULTS

    def _eff_param(name: str) -> Any:
        if name in raw_params:
            return raw_params[name]
        return defaults_map.get(name)

    def _as_real(val: Any) -> float | None:
        return _safe_to_finite_float(val)

    norm_seq_grad = bool(_eff_param("norm_seq_grad"))

    # Direct-cast non-negative weight_decay: preserve deliberate legal 0.0, reject non-finite conversion.
    wd_val = _as_real(_eff_param("weight_decay"))
    if wd_val is not None and (wd_val < 0.0 or _converts_nonfinite_in_param_dtype(wd_val, param_dtype)):
        errs.add(
            "optimizer.params.weight_decay",
            (
                f"optimizer.params.weight_decay is not finite/non-negative when converted to "
                f"precision.param_dtype={param_dtype!r}; use a finite representable value "
                f"or higher precision (e.g. 'float32'/'float64')."
            ),
        )

    # Sound active effective learning rate check following actual schedule/opt_params precedence.
    base_lr = _as_real(_eff_param("learning_rate"))
    _collect_active_effective_lr_errors(
        effective_cfg,
        base_lr=base_lr,
        param_dtype=param_dtype,
        errs=errs,
    )

    if opt_id == "hallucination_lab.adam":
        for beta_name in ("b1", "b2"):
            val = _as_real(_eff_param(beta_name))
            if val is None:
                continue
            if val < 0.0 or _converts_nonfinite_in_param_dtype(val, param_dtype):
                errs.add(
                    f"optimizer.params.{beta_name}",
                    (
                        f"optimizer.params.{beta_name} is not a finite valid decay in [0, 1) "
                        f"under precision.param_dtype={param_dtype!r}."
                    ),
                )
            elif _rounds_to_one_in_param_dtype(val, param_dtype):
                errs.add(
                    f"optimizer.params.{beta_name}",
                    (
                        f"optimizer.params.{beta_name} rounds to 1.0 in "
                        f"precision.param_dtype={param_dtype!r}, causing 1 - {beta_name}**t == 0 "
                        f"(NaN) in built-in Adam; use precision.param_dtype='float32'/'float64', "
                        f"a representable {beta_name} < 1 in {param_dtype!r}, or SGD/a custom optimizer."
                    ),
                )

        eps_val = _as_real(_eff_param("eps"))
        if eps_val is not None:
            if _converts_nonfinite_in_param_dtype(eps_val, param_dtype):
                errs.add(
                    "optimizer.params.eps",
                    (
                        f"optimizer.params.eps overflows to non-finite in "
                        f"precision.param_dtype={param_dtype!r}."
                    ),
                )
            elif _underflows_to_zero_in_param_dtype(eps_val, param_dtype):
                errs.add(
                    "optimizer.params.eps",
                    (
                        f"optimizer.params.eps underflows to 0.0 in "
                        f"precision.param_dtype={param_dtype!r}, risking 0/0 NaN in built-in Adam; "
                        f"use a larger representable eps or precision.param_dtype='float32'/'float64'."
                    ),
                )

    elif opt_id == "hallucination_lab.sgd":
        mom_val = _as_real(_eff_param("momentum"))
        nesterov = bool(_eff_param("nesterov"))
        if mom_val is not None:
            if mom_val < 0.0 or _converts_nonfinite_in_param_dtype(mom_val, param_dtype):
                errs.add(
                    "optimizer.params.momentum",
                    (
                        f"optimizer.params.momentum is not a finite valid decay in [0, 1) "
                        f"under precision.param_dtype={param_dtype!r}."
                    ),
                )
            elif mom_val > 0.0 and _rounds_to_one_in_param_dtype(mom_val, param_dtype):
                errs.add(
                    "optimizer.params.momentum",
                    (
                        f"optimizer.params.momentum rounds to 1.0 in "
                        f"precision.param_dtype={param_dtype!r}, violating the SGD [0, 1) "
                        f"momentum decay domain; use a representable momentum < 1 or higher precision."
                    ),
                )
            elif nesterov and mom_val == 0.0:
                errs.add(
                    "optimizer.params.nesterov",
                    "SGDOptimizer nesterov=True requires momentum > 0.",
                )
            elif nesterov and mom_val > 0.0 and _underflows_to_zero_in_param_dtype(mom_val, param_dtype):
                errs.add(
                    "optimizer.params.momentum",
                    (
                        f"optimizer.params.momentum underflows to 0.0 in "
                        f"precision.param_dtype={param_dtype!r}, violating SGDOptimizer "
                        f"nesterov=True requirement (effective momentum > 0)."
                    ),
                )

    if norm_seq_grad:
        gne_val = _as_real(_eff_param("grad_norm_eps"))
        if gne_val is not None:
            if _converts_nonfinite_in_param_dtype(gne_val, param_dtype):
                errs.add(
                    "optimizer.params.grad_norm_eps",
                    (
                        f"optimizer.params.grad_norm_eps overflows to non-finite in "
                        f"precision.param_dtype={param_dtype!r}."
                    ),
                )
            elif _underflows_to_zero_in_param_dtype(gne_val, param_dtype):
                errs.add(
                    "optimizer.params.grad_norm_eps",
                    (
                        f"optimizer.params.grad_norm_eps underflows to 0.0 in "
                        f"precision.param_dtype={param_dtype!r} while norm_seq_grad=True, "
                        f"risking 0/0 NaN during gradient normalization; use a larger representable "
                        f"grad_norm_eps or higher precision."
                    ),
                )


def validate_builtin_optimizer_precision(
    effective_cfg: Mapping[str, Any],
    *,
    phase: str = "config.merged",
) -> None:
    """Validate built-in optimizer effective coefficients against ``precision.param_dtype``.

    Public shared CONFIG guard (pure stdlib, no NumPy or JAX imports) used by both
    ``resolve_config(..., operation="run")`` and public ``resume`` / ``check(resume)``
    preflight. Raises ``HallucinationLabError(ErrorCode.CONFIG, phase=phase, field=...)``
    for the lexicographically first incompatible field.
    """
    errs = _ErrorCollector(phase=phase)
    _collect_builtin_optimizer_precision_errors(effective_cfg, errs)
    errs.raise_first()
