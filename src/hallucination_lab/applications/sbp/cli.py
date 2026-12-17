"""CLI for the SBP Hallucination application (``hallucination-lab-sbp``).

Matches the Hallucination Lab CLI receipt and exit-code contract:
- Success prints one JSON Receipt (or JSON config for ``show-config``) to stdout (exit 0).
- Errors print one JSON Receipt to stderr with exit code 1-5.
- Help and version print to stderr (exit 0).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence, TextIO
import uuid

import hallucination_lab
from hallucination_lab.applications.sbp import api as sbp_api
from hallucination_lab.applications.sbp.defaults import build_sbp_config
from hallucination_lab.contracts import (
    AF3AdapterProtocol,
    Diagnostic,
    ERROR_EXIT_CODES,
    ErrorCode,
    ExtensionBindings,
    HallucinationLabError,
    Receipt,
    RequestStatus,
    SCHEMA_VERSION,
    VALID_OPERATIONS,
    receipt_to_dict,
)

_SBP_COMMANDS = (*VALID_OPERATIONS, "show-config")


class _UsageError(Exception):
    def __init__(self, message: str, field: str = "cli") -> None:
        super().__init__(message)
        self.message = message
        self.field = field


class _SafeParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise _UsageError(message)

    def exit(self, status: int = 0, message: str | None = None) -> None:  # type: ignore[override]
        if status == 0:
            raise SystemExit(0)
        raise _UsageError(message or "Invalid CLI arguments.")


def _parse_kv_bindings(items: Sequence[str] | None, flag: str) -> dict[str, str] | None:
    if not items:
        return None
    out: dict[str, str] = {}
    for raw in items:
        if "=" not in raw:
            raise _UsageError(f"{flag} expects NAME=MODULE:ATTR, got {raw!r}.", field=flag)
        k, v = raw.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not v:
            raise _UsageError(f"{flag} expects non-empty NAME=MODULE:ATTR, got {raw!r}.", field=flag)
        out[k] = v
    return out


def _parse_var_seqs(items: Sequence[str] | None) -> dict[str, str] | None:
    if not items:
        return None
    out: dict[str, str] = {}
    for raw in items:
        if "=" not in raw:
            raise _UsageError(f"--var-seq expects VAR_ID=SEQUENCE, got {raw!r}.", field="inputs.candidate")
        k, v = raw.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _add_common_compute_flags(p: argparse.ArgumentParser, *, include_optimizer: bool = True) -> None:
    p.add_argument("--config", default=None, help="Standard Hallucination Lab v1 TOML config (defaults to built-in RbsB-Cortisol).")
    p.add_argument("--weights", default=None, help="Path to official AF3 weights (overrides model.weights_path).")
    p.add_argument("--set", dest="overrides", action="append", default=None, help="Override config key (KEY=TOML_VALUE), repeatable.")
    p.add_argument("--precision", default=None, help="Precision tier override (native|balanced|fast).")
    p.add_argument("--implementation", default=None, help="Backend implementation (native|balanced_jax|balanced_cuda|fast).")
    p.add_argument("--execution-mode", default=None, help="Execution mode (auto|speed|memory).")
    p.add_argument("--cuda-grad-precision", default=None, help="CUDA backward precision (bf16|tf32|fp32).")
    p.add_argument("--loss-impl", default=None, help="Custom opt loss locator (pkg.mod:factory).")
    p.add_argument("--eval-loss-impl", default=None, help="Custom eval loss locator (pkg.mod:factory).")
    if include_optimizer:
        p.add_argument("--optimizer-impl", default=None, help="Custom optimizer locator (pkg.mod:factory).")


def _build_parser() -> _SafeParser:
    root = _SafeParser(
        prog="hallucination-lab-sbp",
        description="SBP Hallucination application (built-in RbsB-Cortisol default, open engine v1 interface).",
        add_help=True,
    )
    root.add_argument("-V", "--version", action="store_true", help="Print version and exit.")
    sub = root.add_subparsers(dest="command")

    # show-config
    p_show = sub.add_parser("show-config", help="Print compiled standard Hallucination Lab v1 JSON config.")
    p_show.add_argument("--weights", default=None, help="Optional AF3 weights path.")
    p_show.add_argument("--set", dest="overrides", action="append", default=None, help="Override KEY=TOML_VALUE.")
    p_show.add_argument("--output", default=None, help="Optional file path to write compiled JSON config.")

    # check
    p_chk = sub.add_parser("check", help="Validate an SBP request without executing optimization.")
    p_chk.add_argument("--operation", dest="target_operation", default="run", choices=VALID_OPERATIONS)
    _add_common_compute_flags(p_chk)
    p_chk.add_argument("--batch-config", default=None)
    p_chk.add_argument("--seeds", default=None)
    p_chk.add_argument("--resume-mode", default=None)
    p_chk.add_argument("--continue-on-error", default=None)
    p_chk.add_argument("--retry-failed", default=None)
    p_chk.add_argument("--output", default=None)
    p_chk.add_argument("--run-dir", default=None)
    p_chk.add_argument("--snapshot", default=None)
    p_chk.add_argument("--snapshot-id", default=None)
    p_chk.add_argument("--candidate", default=None)
    p_chk.add_argument("--var-seq", action="append", default=None)
    p_chk.add_argument("--format", default=None)
    p_chk.add_argument("--bind-loss", action="append", default=None)
    p_chk.add_argument("--bind-eval-loss", action="append", default=None)
    p_chk.add_argument("--bind-optimizer", action="append", default=None)

    # score
    p_sc = sub.add_parser("score", help="Score a discrete candidate sequence (or wild-type with --wt).")
    _add_common_compute_flags(p_sc, include_optimizer=False)
    p_sc.add_argument("--candidate", default=None, help="Candidate JSON/FASTA path.")
    p_sc.add_argument("--var-seq", action="append", default=None, help="Candidate sequence as VAR_ID=SEQ.")
    p_sc.add_argument("--wt", action="store_true", help="Score the scaffold wild-type sequence.")

    # run
    p_run = sub.add_parser("run", help="Run persistent SBP Hallucination optimization.")
    _add_common_compute_flags(p_run)
    p_run.add_argument("--output", required=True, help="Exclusive new output run directory.")

    # batch
    p_bat = sub.add_parser("batch", help="Run or resume a multi-seed or multi-task SBP batch.")
    _add_common_compute_flags(p_bat)
    p_bat.add_argument("--batch-config", default=None, help="Standard engine batch TOML queue.")
    p_bat.add_argument("--seeds", default=None, help="Comma-separated integer seed list.")
    p_bat.add_argument("--output", required=True, help="Batch output directory.")
    p_bat.add_argument("--resume-mode", default=None, help="fresh|auto|skip_completed")
    p_bat.add_argument("--continue-on-error", default=None, help="true|false")
    p_bat.add_argument("--retry-failed", default=None, help="true|false")
    p_bat.add_argument("--bind-loss", action="append", default=None)
    p_bat.add_argument("--bind-eval-loss", action="append", default=None)
    p_bat.add_argument("--bind-optimizer", action="append", default=None)

    # resume
    p_res = sub.add_parser("resume", help="Resume a run from a confirmed snapshot.")
    p_res.add_argument("--run-dir", default=None)
    p_res.add_argument("--snapshot", default=None)
    p_res.add_argument("--snapshot-id", default=None)
    p_res.add_argument("--output", required=True)
    p_res.add_argument("--loss-impl", default=None)
    p_res.add_argument("--eval-loss-impl", default=None)
    p_res.add_argument("--optimizer-impl", default=None)

    # status / checkpoint / stop
    for op_name in ("status", "checkpoint", "stop"):
        p_op = sub.add_parser(op_name, help=f"Execute engine '{op_name}' on an SBP run directory.")
        p_op.add_argument("--run-dir", required=True)

    # export
    p_exp = sub.add_parser("export", help="Export final/best results from an SBP run directory.")
    p_exp.add_argument("--run-dir", required=True)
    p_exp.add_argument("--output", required=True)
    p_exp.add_argument("--format", default="json")

    return root


def _collect_engine_inputs(ns: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    mapping = (
        ("precision", "precision_tier"),
        ("implementation", "implementation"),
        ("execution_mode", "execution_mode"),
        ("cuda_grad_precision", "cuda_grad_precision"),
        ("loss_impl", "loss_impl"),
        ("eval_loss_impl", "eval_loss_impl"),
        ("optimizer_impl", "optimizer_impl"),
        ("output", "output_dir"),
        ("run_dir", "run_dir"),
        ("snapshot", "snapshot_ref"),
        ("snapshot_id", "snapshot_id"),
        ("candidate", "candidate_path"),
        ("format", "format"),
        ("resume_mode", "resume_mode"),
        ("continue_on_error", "continue_on_error"),
        ("retry_failed", "retry_failed"),
    )
    for attr, key in mapping:
        val = getattr(ns, attr, None)
        if val is not None:
            out[key] = val
    for attr, key, flag in (
        ("bind_loss", "loss_bindings", "--bind-loss"),
        ("bind_eval_loss", "eval_loss_bindings", "--bind-eval-loss"),
        ("bind_optimizer", "optimizer_bindings", "--bind-optimizer"),
    ):
        parsed = _parse_kv_bindings(getattr(ns, attr, None), flag)
        if parsed:
            out[key] = parsed
    var_seqs = _parse_var_seqs(getattr(ns, "var_seq", None))
    if var_seqs:
        out["candidate"] = {"var_seqs": var_seqs}
    return out


def _write_json(stream: TextIO, obj: Mapping[str, Any]) -> None:
    stream.write(json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n")
    stream.flush()


def _failed_receipt(operation: str, diag: Diagnostic, *, run_id: str | None = None) -> Receipt:
    return Receipt(
        version=SCHEMA_VERSION,
        operation=operation,
        request_id=f"req_{uuid.uuid4().hex[:16]}",
        run_id=run_id,
        request_status=RequestStatus.FAILED,
        run_status=None,
        payload=None,
        error=diag,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    adapter: AF3AdapterProtocol | None = None,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Execute ``hallucination-lab-sbp`` CLI and return exit code 0-5."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    op_hint = raw_argv[0] if raw_argv and raw_argv[0] in _SBP_COMMANDS else "cli"

    parser = _build_parser()
    if raw_argv in (["-h"], ["--help"]):
        parser.print_help(err_stream)
        err_stream.flush()
        return 0
    if raw_argv in (["-V"], ["--version"]):
        err_stream.write(f"hallucination-lab-sbp {hallucination_lab.__version__}\n")
        err_stream.flush()
        return 0
    if len(raw_argv) == 2 and raw_argv[0] in _SBP_COMMANDS and raw_argv[1] in ("-h", "--help"):
        # Print subparser help to stderr cleanly.
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                action.choices[raw_argv[0]].print_help(err_stream)
                err_stream.flush()
                return 0

    try:
        ns = parser.parse_args(raw_argv)
        if getattr(ns, "version", False):
            err_stream.write(f"hallucination-lab-sbp {hallucination_lab.__version__}\n")
            err_stream.flush()
            return 0
        cmd = ns.command
        if not cmd:
            raise _UsageError(f"Missing subcommand; expected one of {', '.join(_SBP_COMMANDS)}.")

        if cmd == "show-config":
            cfg = build_sbp_config(weights_path=ns.weights, overrides=ns.overrides)
            if ns.output:
                out_p = Path(ns.output).expanduser()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                _write_json(out_stream, {"status": "ok", "output_path": str(out_p.resolve())})
            else:
                _write_json(out_stream, cfg)
            return 0

        eng_inputs = _collect_engine_inputs(ns)
        if cmd == "check":
            receipt = sbp_api.check(
                target_operation=ns.target_operation,
                config_path=ns.config,
                batch_config_path=ns.batch_config,
                seeds=ns.seeds,
                overrides=ns.overrides,
                weights_path=ns.weights,
                inputs=eng_inputs,
                extensions=extensions,
                task_extensions=task_extensions,
                named_extensions=named_extensions,
                adapter=adapter,
            )
        elif cmd == "score":
            var_seqs = eng_inputs.pop("candidate", {}).get("var_seqs") if "candidate" in eng_inputs else None
            receipt = sbp_api.score(
                config_path=ns.config,
                overrides=ns.overrides,
                weights_path=ns.weights,
                candidate_path=eng_inputs.pop("candidate_path", None),
                var_seqs=var_seqs,
                wt=bool(ns.wt),
                inputs=eng_inputs,
                extensions=extensions,
                adapter=adapter,
            )
        elif cmd == "run":
            receipt = sbp_api.run(
                output_dir=eng_inputs.pop("output_dir"),
                config_path=ns.config,
                overrides=ns.overrides,
                weights_path=ns.weights,
                inputs=eng_inputs,
                extensions=extensions,
                adapter=adapter,
                on_run_started=on_run_started,
            )
        elif cmd == "batch":
            receipt = sbp_api.batch(
                output_dir=eng_inputs.pop("output_dir"),
                batch_config_path=ns.batch_config,
                config_path=ns.config,
                seeds=ns.seeds,
                resume_mode=eng_inputs.pop("resume_mode", None),
                continue_on_error=eng_inputs.pop("continue_on_error", None),
                retry_failed=eng_inputs.pop("retry_failed", None),
                overrides=ns.overrides,
                weights_path=ns.weights,
                inputs=eng_inputs,
                extensions=extensions,
                task_extensions=task_extensions,
                named_extensions=named_extensions,
                adapter=adapter,
            )
        elif cmd == "resume":
            receipt = sbp_api.resume(
                output_dir=eng_inputs.pop("output_dir"),
                run_dir=eng_inputs.pop("run_dir", None),
                snapshot_ref=eng_inputs.pop("snapshot_ref", None),
                snapshot_id=eng_inputs.pop("snapshot_id", None),
                inputs=eng_inputs,
                extensions=extensions,
                adapter=adapter,
                on_run_started=on_run_started,
            )
        elif cmd == "status":
            receipt = sbp_api.status(run_dir=ns.run_dir)
        elif cmd == "checkpoint":
            receipt = sbp_api.checkpoint(run_dir=ns.run_dir)
        elif cmd == "stop":
            receipt = sbp_api.stop(run_dir=ns.run_dir)
        elif cmd == "export":
            receipt = sbp_api.export(run_dir=ns.run_dir, output_dir=ns.output, format=ns.format)
        else:
            raise _UsageError(f"Unsupported command {cmd!r}.")

        _write_json(out_stream, receipt_to_dict(receipt))
        return 0
    except _UsageError as exc:
        diag = Diagnostic(
            code=ErrorCode.USAGE,
            phase="sbp.cli.usage",
            field=exc.field,
            impact="Invalid SBP CLI invocation rejected before execution.",
            message=exc.message,
        )
        _write_json(err_stream, receipt_to_dict(_failed_receipt(op_hint, diag)))
        return ERROR_EXIT_CODES[ErrorCode.USAGE]
    except HallucinationLabError as exc:
        diag = exc.diagnostic
        rec = exc.receipt if exc.receipt is not None else _failed_receipt(op_hint, diag, run_id=diag.related_ids.get("run_id"))
        _write_json(err_stream, receipt_to_dict(rec))
        return ERROR_EXIT_CODES[diag.code]
    except Exception as exc:
        diag = Diagnostic(
            code=ErrorCode.INTERNAL,
            phase="sbp.cli.internal",
            field=None,
            impact="Unexpected internal error during SBP CLI execution.",
            message=f"Unexpected internal failure: {type(exc).__name__}.",
        )
        _write_json(err_stream, receipt_to_dict(_failed_receipt(op_hint, diag)))
        return ERROR_EXIT_CODES[ErrorCode.INTERNAL]


def cli_entrypoint() -> None:
    """Console script entrypoint registered in ``pyproject.toml``."""
    raise SystemExit(main())
