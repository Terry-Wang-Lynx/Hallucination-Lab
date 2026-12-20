"""Checks for plain JSON conversion and its diagnostics."""

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

import pytest

from hallucination_lab.contracts import ErrorCode, HallucinationLabError
from hallucination_lab.storage.io import thaw_json_value


class Marker(Enum):
    OK = "ok"
    INVALID = float("inf")


def test_stringified_keys_cannot_overwrite_each_other():
    with pytest.raises(HallucinationLabError) as exc:
        thaw_json_value(
            [{1: "a", "1": "b"}],
            field="export",
            phase="reports.integrity",
            bad_type_code=ErrorCode.INTEGRITY,
            require_str_keys=False,
        )
    diag = exc.value.diagnostic
    assert (diag.code, diag.phase, diag.field) == (ErrorCode.INTEGRITY, "reports.integrity", "export")


def test_nonfinite_enum_has_the_same_diagnostic_as_its_value():
    def diagnostic(value):
        with pytest.raises(HallucinationLabError) as exc:
            thaw_json_value({"rows": [value]}, non_finite_code=ErrorCode.INTEGRITY)
        return exc.value.diagnostic

    diag = diagnostic(Marker.INVALID)
    assert diag == diagnostic(Marker.INVALID.value)
    assert (diag.code, diag.field) == (ErrorCode.INTEGRITY, "payload.rows[0]")


def test_nested_json_conversion_preserves_distinct_keys_and_values():
    @dataclass
    class Row:
        status: Marker

    data = MappingProxyType({"2": (Row(Marker.OK),), 1: None})
    assert thaw_json_value(data, require_str_keys=False, allow_dataclass=True) == {
        "1": None,
        "2": [{"status": "ok"}],
    }
