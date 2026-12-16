"""Translate command-line arguments to a Request and print one JSON Receipt.

Check syntax and request usage together, in field order. Leave TOML literal
decoding to config so a malformed override cannot hide a missing input file.
Success receipts go to stdout. Errors, help and version go to stderr.
"""

from __future__ import annotations

import argparse
import dataclasses
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping, Sequence, TextIO
import uuid

from hallucination_lab import api
from hallucination_lab.contracts import (
    AF3AdapterProtocol,
    Diagnostic,
    ERROR_EXIT_CODES,
    ErrorCode,
    ExtensionBindings,
    HallucinationLabError,
    Receipt,
    Request,
    RequestStatus,
    SCHEMA_VERSION,
    VALID_OPERATION_SET,
    receipt_to_dict,
)


# ---------------------------------------------------------------------------
# Safe static CLI metadata & option specifications
# ---------------------------------------------------------------------------

_FLAG_TO_FIELD: dict[str, str] = {
    "--operation": "inputs.target_operation",
    "--batch-config": "inputs.batch_config_path",
    "--config": "inputs.config_path",
    "--seeds": "inputs.seeds",
    "--resume-mode": "inputs.resume_mode",
    "--continue-on-error": "inputs.continue_on_error",
    "--retry-failed": "inputs.retry_failed",
    "--set": "overrides",
    "--output": "inputs.output_dir",
    "--run-dir": "inputs.run_dir",
    "--snapshot": "inputs.snapshot_ref",
    "--snapshot-id": "inputs.snapshot_id",
    "--candidate": "inputs.candidate_path",
    "--var-seq": "inputs.candidate",
    "--format": "inputs.format",
    "--precision": "inputs.precision_tier",
    "--implementation": "inputs.implementation",
    "--execution-mode": "inputs.execution_mode",
    "--cuda-grad-precision": "inputs.cuda_grad_precision",
    "--loss-impl": "inputs.loss_impl",
    "--eval-loss-impl": "inputs.eval_loss_impl",
    "--optimizer-impl": "inputs.optimizer_impl",
    "--bind-loss": "inputs.loss_bindings",
    "--bind-eval-loss": "inputs.eval_loss_bindings",
    "--bind-optimizer": "inputs.optimizer_bindings",
    "-h": "cli",
    "--help": "cli",
    "-V": "cli",
    "--version": "cli",
}

_FLAG_TO_INPUT_KEY: dict[str, str] = {
    "--operation": "target_operation",
    "--batch-config": "batch_config_path",
    "--config": "config_path",
    "--seeds": "seeds",
    "--resume-mode": "resume_mode",
    "--continue-on-error": "continue_on_error",
    "--retry-failed": "retry_failed",
    "--output": "output_dir",
    "--run-dir": "run_dir",
    "--snapshot": "snapshot_ref",
    "--snapshot-id": "snapshot_id",
    "--candidate": "candidate_path",
    "--format": "format",
    "--precision": "precision_tier",
    "--implementation": "implementation",
    "--execution-mode": "execution_mode",
    "--cuda-grad-precision": "cuda_grad_precision",
    "--loss-impl": "loss_impl",
    "--eval-loss-impl": "eval_loss_impl",
    "--optimizer-impl": "optimizer_impl",
}

# Matches Python stdlib argparse._negative_number_matcher so negative numeric values
# (e.g. ``--set -1``) are treated as option values while ``--other`` / ``-x`` / ``--``
# are recognized as option tokens.
_ARGPARSE_NEG_NUM_RE = re.compile(r"^-\d+$|^-\d*\.\d+(?:[eE][+-]?\d+)?$|^-\d+[eE][+-]?\d+$")


@dataclasses.dataclass(frozen=True)
class _SubcommandSpec:
    single_flags: frozenset[str]
    multi_flags: frozenset[str]
    required_flags: frozenset[str]


_SUBCOMMAND_SPECS: dict[str, _SubcommandSpec] = {
    "check": _SubcommandSpec(
        single_flags=frozenset({
            "--operation",
            "--batch-config",
            "--config",
            "--seeds",
            "--resume-mode",
            "--continue-on-error",
            "--retry-failed",
            "--output",
            "--run-dir",
            "--snapshot",
            "--snapshot-id",
            "--candidate",
            "--format",
            "--precision",
            "--implementation",
            "--execution-mode",
            "--cuda-grad-precision",
            "--loss-impl",
            "--eval-loss-impl",
            "--optimizer-impl",
        }),
        multi_flags=frozenset({"--set", "--var-seq", "--bind-loss", "--bind-eval-loss", "--bind-optimizer"}),
        required_flags=frozenset({"--operation"}),
    ),
    "score": _SubcommandSpec(
        single_flags=frozenset({
            "--config",
            "--candidate",
            "--precision",
            "--implementation",
            "--execution-mode",
            "--cuda-grad-precision",
            "--loss-impl",
            "--eval-loss-impl",
        }),
        multi_flags=frozenset({"--set", "--var-seq"}),
        required_flags=frozenset({"--config"}),
    ),
    "run": _SubcommandSpec(
        single_flags=frozenset({
            "--config",
            "--output",
            "--precision",
            "--implementation",
            "--execution-mode",
            "--cuda-grad-precision",
            "--loss-impl",
            "--eval-loss-impl",
            "--optimizer-impl",
        }),
        multi_flags=frozenset({"--set"}),
        required_flags=frozenset({"--config", "--output"}),
    ),
    "status": _SubcommandSpec(
        single_flags=frozenset({"--run-dir"}),
        multi_flags=frozenset(),
        required_flags=frozenset({"--run-dir"}),
    ),
    "checkpoint": _SubcommandSpec(
        single_flags=frozenset({"--run-dir"}),
        multi_flags=frozenset(),
        required_flags=frozenset({"--run-dir"}),
    ),
    "resume": _SubcommandSpec(
        single_flags=frozenset({
            "--snapshot",
            "--run-dir",
            "--snapshot-id",
            "--output",
            "--loss-impl",
            "--eval-loss-impl",
            "--optimizer-impl",
        }),
        multi_flags=frozenset(),
        required_flags=frozenset({"--output"}),
    ),
    "stop": _SubcommandSpec(
        single_flags=frozenset({"--run-dir"}),
        multi_flags=frozenset(),
        required_flags=frozenset({"--run-dir"}),
    ),
    "export": _SubcommandSpec(
        single_flags=frozenset({"--run-dir", "--output", "--format"}),
        multi_flags=frozenset(),
        required_flags=frozenset({"--run-dir", "--output"}),
    ),
    "batch": _SubcommandSpec(
        single_flags=frozenset({
            "--batch-config",
            "--config",
            "--seeds",
            "--output",
            "--resume-mode",
            "--continue-on-error",
            "--retry-failed",
            "--precision",
            "--implementation",
            "--execution-mode",
            "--cuda-grad-precision",
            "--loss-impl",
            "--eval-loss-impl",
            "--optimizer-impl",
        }),
        multi_flags=frozenset({"--set", "--bind-loss", "--bind-eval-loss", "--bind-optimizer"}),
        required_flags=frozenset({"--output"}),
    ),
}


def _package_version() -> str:
    try:
        return _distribution_version("hallucination-lab")
    except PackageNotFoundError:
        return "0.2.0.dev0"


def _extract_allowlisted_flag(segment: str) -> str | None:
    """Return an allowlisted CLI flag name from an argparse message prefix, or None."""
    for raw_tok in segment.replace(",", " ").replace("/", " ").split():
        tok = raw_tok.strip().rstrip(":")
        if tok in _FLAG_TO_FIELD:
            return tok
    return None


def _sanitize_argparse_error(message: str) -> tuple[str, str]:
    """Map raw argparse error text to a safe ``(field, message)`` summary.

    Never copies untrusted user argv tokens, file paths, or option values into
    the returned diagnostic field or message.
    """
    msg = message or ""
    if "the following arguments are required:" in msg:
        after = msg.split("the following arguments are required:", 1)[1]
        raw_parts = [p.strip() for p in after.split(",")]
        if "<operation>" in raw_parts:
            return (
                "operation",
                "Missing required CLI operation; expected one of check, score, run, status, checkpoint, resume, stop, export, batch.",
            )
        safe_flags = sorted(
            (tok for tok in raw_parts if tok in _FLAG_TO_FIELD),
            key=lambda tok: _FLAG_TO_FIELD[tok],
        )
        if safe_flags:
            return (
                _FLAG_TO_FIELD[safe_flags[0]],
                f"Missing required CLI option(s): {', '.join(safe_flags)}.",
            )
        return ("cli", "Missing required CLI argument(s).")

    if "invalid choice:" in msg:
        return (
            "operation",
            "Unsupported CLI operation; expected one of check, score, run, status, checkpoint, resume, stop, export, batch.",
        )

    if "unrecognized arguments:" in msg or "ambiguous option:" in msg:
        return ("cli", "Unrecognized CLI option or positional argument.")

    if "ignored explicit argument" in msg:
        return ("cli", "Unexpected value supplied to a no-value CLI option.")

    if ": expected " in msg:
        prefix = msg.split(": expected ", 1)[0]
        flag = _extract_allowlisted_flag(prefix)
        if flag is not None:
            return (_FLAG_TO_FIELD[flag], f"CLI option {flag} requires a value.")
        return ("cli", "A CLI option is missing its required value.")

    return ("cli", "Invalid CLI invocation arguments.")


# ---------------------------------------------------------------------------
# Strict ArgumentParser (used for --help rendering; never dumps raw untrusted text)
# ---------------------------------------------------------------------------

class _CliUsageError(Exception):
    """Raised on invalid CLI syntax, unknown args, duplicates, mutual exclusion, or missing required flags."""

    def __init__(self, message: str, *, field: str = "cli") -> None:
        super().__init__(message)
        self.field = field
        self.message = message


class _SingleValueAction(argparse.Action):
    """Reject duplicate occurrences of any single-valued CLI flag."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        seen = getattr(namespace, "_seen_single_opts", None)
        if seen is None:
            seen = set()
            setattr(namespace, "_seen_single_opts", seen)
        if self.dest in seen:
            opt_label = (
                option_string
                if option_string in _FLAG_TO_FIELD
                else f"--{self.dest.replace('_', '-')}"
            )
            field = _FLAG_TO_FIELD.get(opt_label, self.dest)
            raise _CliUsageError(
                f"Duplicate CLI option {opt_label} is not allowed.",
                field=field,
            )
        seen.add(self.dest)
        setattr(namespace, self.dest, values)


class _StrictArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass that never prints raw text or echoes untrusted input."""

    def __init__(self, *args: Any, help_stream: TextIO | None = None, **kwargs: Any) -> None:
        self._help_stream = help_stream
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> None:  # type: ignore[override]
        safe_field, safe_msg = _sanitize_argparse_error(message)
        raise _CliUsageError(safe_msg, field=safe_field)

    def exit(self, status: int = 0, message: str | None = None) -> None:  # type: ignore[override]
        safe_field, safe_msg = _sanitize_argparse_error(message or "")
        raise _CliUsageError(safe_msg, field=safe_field)

    def print_help(self, file: TextIO | None = None) -> None:
        stream = file if file is not None else (self._help_stream or sys.stderr)
        super().print_help(file=stream)


def _add_single(parser: argparse.ArgumentParser, *flags: str, dest: str, help_text: str, required: bool = False) -> None:
    parser.add_argument(
        *flags,
        dest=dest,
        action=_SingleValueAction,
        default=None,
        required=required,
        help=help_text,
    )


def _add_compute_options(parser: argparse.ArgumentParser) -> None:
    """Keep check, run, score and batch in sync on compute defaults."""
    _add_single(
        parser, "--precision", dest="precision_tier",
        help_text="Precision tier. Choose balanced (default), native or fast.",
    )
    _add_single(
        parser, "--implementation", dest="implementation",
        help_text=(
            "Choose balanced_cuda (default), native, balanced_jax or fast. "
            "CUDA defaults to last_only gradients. With recycling and num_msa > 1, "
            "set model.msa_sampling=fixed for CUDA."
        ),
    )
    _add_single(
        parser, "--execution-mode", dest="execution_mode",
        help_text="Choose auto (default), speed or memory.",
    )
    _add_single(
        parser, "--cuda-grad-precision", dest="cuda_grad_precision",
        help_text=(
            "Precision for both forward and backward on the final CUDA pass. "
            "Choose tf32 (balanced_cuda default), bf16 (fast default) or fp32."
        ),
    )


def _add_extensions(parser: argparse.ArgumentParser, *, optimizer: bool = True) -> None:
    _add_single(parser, "--loss-impl", dest="loss_impl", help_text="Load the optimization loss from pkg.mod:attr.")
    _add_single(parser, "--eval-loss-impl", dest="eval_loss_impl", help_text="Load the evaluation loss from pkg.mod:attr.")
    if optimizer:
        _add_single(parser, "--optimizer-impl", dest="optimizer_impl", help_text="Load the optimizer from pkg.mod:attr.")


def _add_batch_bindings(parser: argparse.ArgumentParser) -> None:
    for role in ("loss", "eval-loss", "optimizer"):
        parser.add_argument(
            f"--bind-{role}", action="append", default=[], metavar="NAME=pkg.mod:attr",
            help=f"Bind the {role.replace('-', ' ')} for a task ID or named reference. Repeat for other names.",
        )


def _add_batch_options(parser: argparse.ArgumentParser) -> None:
    _add_single(
        parser, "--resume-mode", dest="resume_mode",
        help_text=(
            "Use fresh (default) for a new queue. Both auto and skip_completed skip verified results. "
            "Only auto resumes interrupted or stopped tasks from a confirmed snapshot."
        ),
    )
    _add_single(
        parser, "--continue-on-error", dest="continue_on_error",
        help_text="Continue after a task fails. Defaults to true. Set false to stop on the first error.",
    )
    _add_single(
        parser, "--retry-failed", dest="retry_failed",
        help_text="Set true to retry failed tasks when resuming. Defaults to false.",
    )


def _build_parser(
    *,
    help_stream: TextIO | None = None,
    include_meta_flags: bool = False,
) -> tuple[_StrictArgumentParser, dict[str, _StrictArgumentParser]]:
    """Build root and subcommand parsers (authoritative help text)."""
    root = _StrictArgumentParser(
        prog="hallucination-lab",
        description="Optimize and evaluate sequences with AlphaFold 3 distograms.",
        allow_abbrev=False,
        add_help=include_meta_flags,
        help_stream=help_stream,
    )
    if include_meta_flags:
        root.add_argument(
            "-V",
            "--version",
            action="store_true",
            default=False,
            help="Show package version and exit.",
        )

    sub = root.add_subparsers(dest="command", metavar="<operation>")
    subparsers: dict[str, _StrictArgumentParser] = {}

    def _mk_sub(name: str, desc: str) -> _StrictArgumentParser:
        p = sub.add_parser(
            name,
            help=desc,
            description=desc,
            allow_abbrev=False,
            add_help=include_meta_flags,
            help_stream=help_stream,
        )
        subparsers[name] = p  # type: ignore[assignment]
        return p  # type: ignore[return-value]

    p_check = _mk_sub("check", "Read-only preflight check for any operation.")
    _add_single(p_check, "--operation", dest="target_operation", required=True, help_text="Target operation to preflight (run|score|resume|status|checkpoint|stop|export|batch).")
    _add_single(p_check, "--batch-config", dest="batch_config_path", help_text="Path to a UTF-8 TOML or JSON batch file.")
    _add_single(p_check, "--config", dest="config_path", help_text="Path to UTF-8 TOML config file.")
    _add_single(p_check, "--seeds", dest="seeds", help_text="Comma-separated integer seeds for single-config batch expansion.")
    _add_batch_options(p_check)
    p_check.add_argument("--set", dest="set_overrides", action="append", default=[], help="Override KEY=VALUE using TOML syntax. Repeat to set more fields.")
    _add_single(p_check, "--output", dest="output_dir", help_text="Target output directory to check read-only.")
    _add_single(p_check, "--run-dir", dest="run_dir", help_text="Existing job directory.")
    _add_single(p_check, "--snapshot", dest="snapshot_ref", help_text="Snapshot directory or snapshot.json path.")
    _add_single(p_check, "--snapshot-id", dest="snapshot_id", help_text="Snapshot ID inside --run-dir.")
    _add_single(p_check, "--candidate", dest="candidate_path", help_text="Candidate JSON/TOML file path.")
    p_check.add_argument("--var-seq", dest="var_seqs", action="append", default=[], help="Inline candidate VAR=SEQ.")
    _add_single(p_check, "--format", dest="export_format", help_text="Export format (json|markdown).")
    _add_compute_options(p_check)
    _add_extensions(p_check)
    _add_batch_bindings(p_check)

    p_score = _mk_sub("score", "Score a discrete sequence without updating it.")
    _add_single(p_score, "--config", dest="config_path", required=True, help_text="Path to UTF-8 TOML config file.")
    p_score.add_argument("--set", dest="set_overrides", action="append", default=[], help="Override KEY=VALUE using TOML syntax. Repeat to set more fields.")
    _add_single(p_score, "--candidate", dest="candidate_path", help_text="Candidate JSON/TOML file path.")
    p_score.add_argument("--var-seq", dest="var_seqs", action="append", default=[], help="Inline candidate VAR=SEQ.")
    _add_compute_options(p_score)
    _add_extensions(p_score, optimizer=False)

    p_run = _mk_sub("run", "Run a persistent optimization job in an exclusive new directory.")
    _add_single(p_run, "--config", dest="config_path", required=True, help_text="Path to UTF-8 TOML config file.")
    _add_single(p_run, "--output", dest="output_dir", required=True, help_text="New directory for this run. The path must not already exist.")
    p_run.add_argument("--set", dest="set_overrides", action="append", default=[], help="Override KEY=VALUE using TOML syntax. Repeat to set more fields.")
    _add_compute_options(p_run)
    _add_extensions(p_run)

    p_status = _mk_sub("status", "Inspect verified job state, digests, and confirmed snapshots.")
    _add_single(p_status, "--run-dir", dest="run_dir", required=True, help_text="Existing job directory.")

    p_ckpt = _mk_sub("checkpoint", "Request a confirmed snapshot at the next safe step boundary.")
    _add_single(p_ckpt, "--run-dir", dest="run_dir", required=True, help_text="Job directory.")

    p_resume = _mk_sub("resume", "Resume optimization from a confirmed snapshot into a new directory.")
    _add_single(p_resume, "--snapshot", dest="snapshot_ref", help_text="Snapshot directory or snapshot.json path.")
    _add_single(p_resume, "--run-dir", dest="run_dir", help_text="Parent job directory (with --snapshot-id).")
    _add_single(p_resume, "--snapshot-id", dest="snapshot_id", help_text="Snapshot ID inside parent --run-dir.")
    _add_single(p_resume, "--output", dest="output_dir", required=True, help_text="New exclusive child job directory.")
    _add_extensions(p_resume)

    p_stop = _mk_sub("stop", "Request graceful early stop on an active job.")
    _add_single(p_stop, "--run-dir", dest="run_dir", required=True, help_text="Job directory.")

    p_export = _mk_sub("export", "Read-only verified export of a complete run bundle.")
    _add_single(p_export, "--run-dir", dest="run_dir", required=True, help_text="Completed or complete stopped job directory.")
    _add_single(p_export, "--output", dest="output_dir", required=True, help_text="New exclusive export output directory.")
    _add_single(p_export, "--format", dest="export_format", help_text="Export format (json or markdown).")

    p_batch = _mk_sub("batch", "Run tasks in order on one GPU. Each task has its own outputs and checkpoints.")
    _add_single(p_batch, "--batch-config", dest="batch_config_path", help_text="Path to a UTF-8 TOML or JSON batch file.")
    _add_single(p_batch, "--config", dest="config_path", help_text="Base TOML config for a batch with --seeds.")
    _add_single(p_batch, "--seeds", dest="seeds", help_text="Comma-separated integer seeds for single-config batch mode.")
    _add_single(p_batch, "--output", dest="output_dir", required=True, help_text="Batch output directory (holds manifest, state, summary, and tasks/).")
    _add_batch_options(p_batch)
    p_batch.add_argument("--set", dest="set_overrides", action="append", default=[], help="Override KEY=VALUE for every task using TOML syntax. Repeat to set more fields.")
    _add_compute_options(p_batch)
    _add_extensions(p_batch)
    _add_batch_bindings(p_batch)

    return root, subparsers


# ---------------------------------------------------------------------------
# Deterministic whole-stage CLI USAGE scanner & override/var-seq collectors
# ---------------------------------------------------------------------------

def _parse_set_overrides(raw_sets: Sequence[str]) -> dict[str, Any]:
    """Validate Stage 1 USAGE structure of ``--set`` flags deterministically; defer TOML literal decode to Phase 3c.

    Collects syntax and duplicate/parent-child USAGE collisions across all ``--set``
    flags and delegates nesting/raw-key sorting/safe-field redaction to
    ``api.nest_dotted_overrides`` so errors are independent of CLI flag order
    and never echo unknown keys.
    """
    if not raw_sets:
        return {}
    pairs: list[tuple[str, Any]] = []
    parse_errs: list[tuple[str, str, HallucinationLabError]] = []
    for expr in raw_sets:
        try:
            pairs.append(api.parse_override_assignment(expr, defer_value_parse=True))
        except HallucinationLabError as exc:
            if exc.diagnostic.code != ErrorCode.USAGE:
                raise
            parse_errs.append((exc.diagnostic.field or "overrides", exc.diagnostic.message, exc))

    nest_err: HallucinationLabError | None = None
    nested: dict[str, Any] = {}
    try:
        nested = api.nest_dotted_overrides(pairs)
    except HallucinationLabError as exc:
        if exc.diagnostic.code != ErrorCode.USAGE:
            raise
        nest_err = exc

    if parse_errs or nest_err is not None:
        all_errs = list(parse_errs)
        if nest_err is not None:
            all_errs.append((nest_err.diagnostic.field or "overrides", nest_err.diagnostic.message, nest_err))
        all_errs.sort(key=lambda item: (item[0], item[1]))
        raise all_errs[0][2]
    return nested


def _collect_var_seqs(raw_var_seqs: Sequence[str]) -> tuple[dict[str, str], list[str]]:
    """Parse ``--var-seq VAR=SEQ`` entries while collecting all USAGE errors without echoing raw IDs."""
    var_seqs: dict[str, str] = {}
    errs: list[str] = []
    for item in raw_var_seqs:
        if "=" not in item:
            errs.append("Invalid --var-seq argument; expected VAR=SEQ.")
            continue
        vid, seq = item.split("=", 1)
        vid = vid.strip()
        if not vid:
            errs.append("Empty variable name in --var-seq argument.")
            continue
        if vid in var_seqs:
            errs.append("Duplicate --var-seq variable identifier.")
            continue
        var_seqs[vid] = seq.strip()
    return var_seqs, errs


def _collect_named_bindings(raw_items: Sequence[str], flag_name: str) -> tuple[dict[str, str], list[str]]:
    """Parse repeatable ``--bind-* NAME=pkg.mod:attr`` flags without echoing untrusted values."""
    out: dict[str, str] = {}
    errs: list[str] = []
    for item in raw_items:
        if "=" not in item:
            errs.append(f"Invalid {flag_name} argument; expected NAME=pkg.mod:attr.")
            continue
        name, spec_val = item.split("=", 1)
        name = name.strip()
        spec_val = spec_val.strip()
        if not name or not spec_val or ":" not in spec_val:
            errs.append(f"Invalid {flag_name} argument; expected non-empty NAME=pkg.mod:attr.")
            continue
        if name in out:
            errs.append(f"Duplicate binding name in {flag_name}.")
            continue
        out[name] = spec_val
    return out, errs


def _parse_var_seqs(raw_var_seqs: Sequence[str]) -> dict[str, str]:
    var_seqs, errs = _collect_var_seqs(raw_var_seqs)
    if errs:
        errs.sort()
        raise _CliUsageError(errs[0], field="var_seq")
    return var_seqs


def _looks_like_option_token(tok: str) -> bool:
    """Return True if ``tok`` starts a CLI option (or ``--``) rather than a value token."""
    return tok.startswith("-") and tok != "-" and _ARGPARSE_NEG_NUM_RE.fullmatch(tok) is None


def _cli_usage_diag(field: str, message: str) -> Diagnostic:
    return Diagnostic(
        code=ErrorCode.USAGE,
        phase="cli.usage",
        field=field,
        impact="Invalid CLI invocation rejected before execution.",
        message=message,
    )


def _is_redundant_cli_missing_api_err(
    sort_key: str,
    diag: Diagnostic,
    *,
    missing_single_flags: frozenset[str],
    missing_fields: frozenset[str],
) -> bool:
    """Skip API missing-argument duplicates already owned by CLI missing-flag/value diagnostics."""
    msg = diag.message
    if sort_key == "config" and "--config" in missing_single_flags and "requires either inputs.config_path" in msg:
        return True
    if sort_key in missing_fields and ("is missing" in msg or "requires inputs.target_operation" in msg):
        return True
    if (
        sort_key == "inputs.snapshot_ref"
        and bool(missing_single_flags & {"--snapshot", "--run-dir", "--snapshot-id"})
        and "requires inputs.snapshot_ref" in msg
    ):
        return True
    return False


def _parse_argv_to_request(
    raw_argv: Sequence[str],
    *,
    extensions: ExtensionBindings | None = None,
) -> Request:
    """Parse CLI argv into a ``Request``, merging all CLI + API Stage 1 USAGE errors deterministically.

    Never fails fast on the first duplicate flag, missing value, unknown flag,
    mutual exclusion, ``--var-seq`` error, ``--set`` collision, or request-level
    USAGE error (empty paths, invalid ``check --operation``, unsupported/conflicting
    inputs, extension locator syntax/conflicts). Selects the lexicographically smallest
    real field across the entire Stage 1 USAGE set without ever echoing untrusted
    tokens, file paths, or secret values.
    """
    if not raw_argv:
        raise _CliUsageError(
            "Missing required CLI operation; expected one of check, score, run, status, checkpoint, resume, stop, export.",
            field="operation",
        )

    cmd = raw_argv[0]
    if cmd not in VALID_OPERATION_SET:
        if cmd.startswith(("--help=", "--version=", "-h=", "-V=")):
            raise _CliUsageError("Unexpected value supplied to a no-value CLI option.", field="cli")
        if cmd.startswith("-"):
            raise _CliUsageError("Unrecognized CLI option or positional argument.", field="cli")
        raise _CliUsageError(
            "Unsupported CLI operation; expected one of check, score, run, status, checkpoint, resume, stop, export, batch.",
            field="operation",
        )

    spec = _SUBCOMMAND_SPECS[cmd]
    all_flags = spec.single_flags | spec.multi_flags
    tokens = raw_argv[1:]

    # Each collected Stage 1 USAGE entry: (sort_key, safe_diagnostic)
    usage_errs: list[tuple[str, Diagnostic]] = []
    seen_single: set[str] = set()
    missing_val_single_flags: set[str] = set()
    seen_multi: set[str] = set()
    parsed_single: dict[str, str] = {}
    parsed_multi: dict[str, list[str]] = {f: [] for f in spec.multi_flags}

    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "--":
            if i + 1 < n:
                usage_errs.append(("cli", _cli_usage_diag("cli", "Unrecognized CLI option or positional argument.")))
            break

        if tok.startswith("--") and "=" in tok:
            flag, val = tok.split("=", 1)
            if flag in ("--help", "--version"):
                usage_errs.append(("cli", _cli_usage_diag("cli", "Unexpected value supplied to a no-value CLI option.")))
            elif flag not in all_flags:
                usage_errs.append(("cli", _cli_usage_diag("cli", "Unrecognized CLI option or positional argument.")))
            elif flag in spec.single_flags:
                f_field = _FLAG_TO_FIELD[flag]
                if flag in seen_single:
                    usage_errs.append((f_field, _cli_usage_diag(f_field, f"Duplicate CLI option {flag} is not allowed.")))
                else:
                    seen_single.add(flag)
                    parsed_single[flag] = val
            else:
                seen_multi.add(flag)
                parsed_multi[flag].append(val)
            i += 1
            continue

        if tok in all_flags:
            f_field = _FLAG_TO_FIELD[tok]
            s_key = "inputs.candidate" if tok == "--var-seq" else f_field
            d_field = "var_seq" if tok == "--var-seq" else f_field
            has_val = (i + 1 < n) and not _looks_like_option_token(tokens[i + 1])
            if tok in spec.single_flags:
                if tok in seen_single:
                    usage_errs.append((s_key, _cli_usage_diag(d_field, f"Duplicate CLI option {tok} is not allowed.")))
                if not has_val:
                    seen_single.add(tok)
                    if tok not in parsed_single:
                        missing_val_single_flags.add(tok)
                    usage_errs.append((s_key, _cli_usage_diag(d_field, f"CLI option {tok} requires a value.")))
                    i += 1
                else:
                    if tok not in seen_single:
                        seen_single.add(tok)
                        parsed_single[tok] = tokens[i + 1]
                    i += 2
            else:
                seen_multi.add(tok)
                if not has_val:
                    usage_errs.append((s_key, _cli_usage_diag(d_field, f"CLI option {tok} requires a value.")))
                    i += 1
                else:
                    parsed_multi[tok].append(tokens[i + 1])
                    i += 2
            continue

        if tok.startswith(("-h=", "-V=")):
            usage_errs.append(("cli", _cli_usage_diag("cli", "Unexpected value supplied to a no-value CLI option.")))
            i += 1
            continue

        usage_errs.append(("cli", _cli_usage_diag("cli", "Unrecognized CLI option or positional argument.")))
        i += 1

    # 1. Missing required options for this subcommand
    missing_req = sorted(
        (flag for flag in spec.required_flags if flag not in seen_single),
        key=lambda flag: _FLAG_TO_FIELD[flag],
    )
    if missing_req:
        first_field = _FLAG_TO_FIELD[missing_req[0]]
        usage_errs.append((
            first_field,
            _cli_usage_diag(first_field, f"Missing required CLI option(s): {', '.join(missing_req)}."),
        ))

    # 2. Mutual exclusion (--candidate vs --var-seq on check/score)
    raw_var_seqs = parsed_multi.get("--var-seq", [])
    if "--candidate" in seen_single and ("--var-seq" in seen_multi):
        usage_errs.append((
            "inputs.candidate",
            _cli_usage_diag("inputs.candidate", "Cannot specify both --candidate and --var-seq."),
        ))

    # 3. --var-seq syntax / duplicate checks (all collected)
    var_seqs_dict, var_seq_errs = _collect_var_seqs(raw_var_seqs)
    for v_msg in var_seq_errs:
        usage_errs.append(("inputs.candidate", _cli_usage_diag("var_seq", v_msg)))

    # 4. --set Stage 1 USAGE syntax / duplicate / parent-child checks (all collected)
    overrides: dict[str, Any] = {}
    raw_sets = parsed_multi.get("--set", [])
    if raw_sets:
        try:
            overrides = _parse_set_overrides(raw_sets)
        except HallucinationLabError as exc:
            if exc.diagnostic.code != ErrorCode.USAGE:
                raise
            ov_field = exc.diagnostic.field or "overrides"
            ov_sort = "overrides" if ov_field == "overrides" else f"overrides.{ov_field}"
            usage_errs.append((ov_sort, exc.diagnostic))

    # 4b. --bind-loss / --bind-eval-loss / --bind-optimizer repeatable explicit bindings
    parsed_bindings: dict[str, dict[str, str]] = {}
    for b_flag, b_key in (
        ("--bind-loss", "loss_bindings"),
        ("--bind-eval-loss", "eval_loss_bindings"),
        ("--bind-optimizer", "optimizer_bindings"),
    ):
        raw_b = parsed_multi.get(b_flag, [])
        if raw_b:
            b_map, b_errs = _collect_named_bindings(raw_b, b_flag)
            f_field = _FLAG_TO_FIELD[b_flag]
            for b_msg in b_errs:
                usage_errs.append((f_field, _cli_usage_diag(f_field, b_msg)))
            if b_map:
                parsed_bindings[b_key] = b_map

    # 5. Merge shared API Stage 1 USAGE rules (single source of truth; no business logic duplication)
    candidate_inputs: dict[str, Any] = {
        _FLAG_TO_INPUT_KEY[flag]: val for flag, val in parsed_single.items()
    }
    for b_key, b_map in parsed_bindings.items():
        candidate_inputs[b_key] = b_map
    if var_seqs_dict:
        candidate_inputs["candidate"] = {"var_seqs": var_seqs_dict}
    elif "--var-seq" in seen_multi:
        candidate_inputs["candidate"] = {"var_seqs": {}}
    candidate_overrides: Mapping[str, Any] = (
        overrides if overrides else ({"_cli_set_present": True} if "--set" in seen_multi else {})
    )
    candidate_req = Request(
        operation=cmd,
        version=SCHEMA_VERSION,
        inputs=candidate_inputs,
        overrides=candidate_overrides,
    )
    missing_single_flags = frozenset(missing_req) | frozenset(missing_val_single_flags)
    missing_fields = frozenset(_FLAG_TO_FIELD[f] for f in missing_single_flags)
    for api_sort_key, api_diag in api.collect_request_usage_errors(
        candidate_req,
        extensions=extensions,
    ):
        if _is_redundant_cli_missing_api_err(
            api_sort_key,
            api_diag,
            missing_single_flags=missing_single_flags,
            missing_fields=missing_fields,
        ):
            continue
        usage_errs.append((api_sort_key, api_diag))

    if usage_errs:
        usage_errs.sort(key=lambda item: (item[0], item[1].field or "", item[1].message))
        raise HallucinationLabError(usage_errs[0][1])

    inputs: dict[str, Any] = {}
    for flag, val in parsed_single.items():
        inputs[_FLAG_TO_INPUT_KEY[flag]] = val
    if var_seqs_dict:
        inputs["candidate"] = {"var_seqs": var_seqs_dict}
    for b_key, b_map in parsed_bindings.items():
        inputs[b_key] = b_map

    return Request(
        operation=cmd,
        version=SCHEMA_VERSION,
        inputs=inputs,
        overrides=overrides,
    )


def _write_json_line(stream: TextIO, obj: Mapping[str, Any]) -> None:
    stream.write(json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n")
    stream.flush()


def main(
    argv: Sequence[str] | None = None,
    *,
    adapter: AF3AdapterProtocol | None = None,
    extensions: ExtensionBindings | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Execute the Hallucination Lab CLI and return an exit code (0–5)."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Strictly allowlisted operation label for error receipts (never echo raw argv[0])
    op_hint = raw_argv[0] if raw_argv and raw_argv[0] in VALID_OPERATION_SET else "cli"

    # Explicit valid standalone help / version handling (never fake-succeed on bad args)
    if raw_argv in (["-h"], ["--help"]):
        help_root, _ = _build_parser(help_stream=err_stream, include_meta_flags=True)
        help_root.print_help(err_stream)
        err_stream.flush()
        return 0
    if len(raw_argv) == 2 and raw_argv[0] in VALID_OPERATION_SET and raw_argv[1] in ("-h", "--help"):
        _, help_subs = _build_parser(help_stream=err_stream, include_meta_flags=True)
        help_subs[raw_argv[0]].print_help(err_stream)
        err_stream.flush()
        return 0
    if raw_argv in (["-V"], ["--version"]):
        err_stream.write(f"hallucination-lab {_package_version()}\n")
        err_stream.flush()
        return 0

    try:
        request = _parse_argv_to_request(raw_argv, extensions=extensions)
        receipt = api.execute(
            request,
            extensions=extensions,
            adapter=adapter,
            on_run_started=on_run_started,
        )
        _write_json_line(out_stream, receipt_to_dict(receipt))
        return 0
    except _CliUsageError as exc:
        diag = Diagnostic(
            code=ErrorCode.USAGE,
            phase="cli.usage",
            field=exc.field,
            impact="Invalid CLI invocation rejected before execution.",
            message=exc.message,
        )
        err_receipt = Receipt(
            version=SCHEMA_VERSION,
            operation=op_hint,
            request_id=f"req_{uuid.uuid4().hex[:16]}",
            run_id=None,
            request_status=RequestStatus.FAILED,
            run_status=None,
            payload=None,
            error=diag,
        )
        _write_json_line(err_stream, receipt_to_dict(err_receipt))
        return ERROR_EXIT_CODES[ErrorCode.USAGE]
    except HallucinationLabError as exc:
        diag = exc.diagnostic
        if exc.receipt is not None:
            err_receipt = exc.receipt
        else:
            err_receipt = Receipt(
                version=SCHEMA_VERSION,
                operation=op_hint,
                request_id=f"req_{uuid.uuid4().hex[:16]}",
                run_id=diag.related_ids.get("run_id"),
                request_status=RequestStatus.FAILED,
                run_status=None,
                payload=None,
                error=diag,
            )
        _write_json_line(err_stream, receipt_to_dict(err_receipt))
        return ERROR_EXIT_CODES[diag.code]
    except Exception as exc:
        diag = Diagnostic(
            code=ErrorCode.INTERNAL,
            phase="cli.internal",
            field=None,
            impact="Unexpected internal error during CLI execution.",
            message=f"Unexpected internal failure: {type(exc).__name__}.",
        )
        err_receipt = Receipt(
            version=SCHEMA_VERSION,
            operation=op_hint,
            request_id=f"req_{uuid.uuid4().hex[:16]}",
            run_id=None,
            request_status=RequestStatus.FAILED,
            run_status=None,
            payload=None,
            error=diag,
        )
        _write_json_line(err_stream, receipt_to_dict(err_receipt))
        return ERROR_EXIT_CODES[ErrorCode.INTERNAL]


def cli_entrypoint() -> None:
    """Console script entrypoint registered in ``pyproject.toml``."""
    raise SystemExit(main())
