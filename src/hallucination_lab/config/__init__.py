"""Configuration schema, validation, and resolution public API."""

from __future__ import annotations

from hallucination_lab.config.resolve import (
    DeferredOverrideLiteral,
    RunConfig,
    check_path_readable,
    load_toml_config,
    nest_dotted_overrides,
    parse_override_assignment,
    read_bytes_strict,
    resolve_config,
    resolve_run_config,
    validate_export_format,
    validate_request_version,
)
from hallucination_lab.config.schema import (
    BUILTIN_OPTIMIZER_IDS,
    CONFIG_SCHEMA,
    IMMUTABLE_OVERRIDE_PATHS,
    safe_schema_location,
)
from hallucination_lab.config.validation import (
    validate_builtin_optimizer_precision,
    validate_init_vars_mapping,
    validate_reference_atom_mask,
    validate_reference_coordinates,
)

__all__ = [
    "BUILTIN_OPTIMIZER_IDS",
    "CONFIG_SCHEMA",
    "DeferredOverrideLiteral",
    "IMMUTABLE_OVERRIDE_PATHS",
    "RunConfig",
    "check_path_readable",
    "load_toml_config",
    "nest_dotted_overrides",
    "parse_override_assignment",
    "read_bytes_strict",
    "resolve_config",
    "resolve_run_config",
    "safe_schema_location",
    "validate_builtin_optimizer_precision",
    "validate_export_format",
    "validate_init_vars_mapping",
    "validate_reference_atom_mask",
    "validate_reference_coordinates",
    "validate_request_version",
]
