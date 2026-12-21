"""Small checks shared by the task configuration sections."""

from collections.abc import Mapping
import math
import os
import struct

from ..contracts import ErrorCode, make_error, validate_path_value


def require(ok, field, message):
    if not ok:
        raise make_error(ErrorCode.CONFIG, "config", field, f"{field} {message}")


def mapping(value, field):
    require(isinstance(value, Mapping), field, "must be a table.")
    return value


def section(value, field, defaults, required=()):
    """Check keys and return a new table so that resolution never mutates the source."""
    mapping(value, field)
    for key in value:
        require(key in defaults or key in required, f"{field}.{key}", "is an unknown field.")
    for key in required:
        require(key in value, f"{field}.{key}", "is required.")
    result = {**defaults, **value}
    for key, default in defaults.items():
        if type(default) is bool:
            require(type(result[key]) is bool, f"{field}.{key}", "must be true or false.")
    return result


def text(value, field):
    require(isinstance(value, str) and value.strip(), field, "must be a non-empty string.")
    return value


def choice(value, field, allowed):
    require(isinstance(value, str) and value in allowed, field, f"must be one of {sorted(allowed)}.")


def sequence(value, field):
    require(isinstance(value, (list, tuple)), field, "must be a list.")
    return value


def integer(value, field, minimum=0):
    require(type(value) is int and (minimum is None or value >= minimum), field,
            "must be an integer." if minimum is None else f"must be an integer >= {minimum}.")
    return value


def number(value, field, *, minimum=0, positive=False):
    try:
        finite = type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        finite = False
    require(finite, field, "must be a finite number.")
    if positive:
        require(value > 0, field, "must be positive.")
    elif minimum is not None:
        require(value >= minimum, field, f"must be >= {minimum}.")
    return float(value)


def cast(value, dtype, field):
    """Check for overflow and return the rounded value for domain checks."""
    try:
        if dtype != "float64":
            packed = struct.pack(">f", value)
            if dtype == "bfloat16":
                # Round a float32 significand to seven explicit bits, ties to even.
                bits = int.from_bytes(packed, "big")
                bits += 0x7fff + ((bits >> 16) & 1)
                packed = (bits & 0xffff0000).to_bytes(4, "big")
            value = struct.unpack(">f", packed)[0]
    except OverflowError:
        value = math.inf
    require(math.isfinite(value), field, f"overflows {dtype}.")
    return value


def resolve_path(table, key, field, base):
    if table.get(key) is not None:
        raw, reason = validate_path_value(table[key])
        require(reason is None, f"{field}.{key}", "must be a valid file or directory path.")
        table[key] = os.path.abspath(base / raw)


def source(table, key, path_key, field, base, *, required=False):
    """An inline value and an input file are mutually exclusive."""
    resolve_path(table, path_key, field, base)
    inline = table.get(key) is not None and table[key] != ""
    external = table.get(path_key) is not None
    require(not (inline and external), field, f"cannot contain both {key} and {path_key}.")
    if required:
        require(inline or external, field, f"requires {key} or {path_key}.")
