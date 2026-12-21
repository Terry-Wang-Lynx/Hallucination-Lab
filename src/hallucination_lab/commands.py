"""Human-readable and JSON commands sharing the Python Task and RunResult APIs."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from enum import Enum
from itertools import count
import json
from pathlib import Path
import sys

import hallucination_lab as hl


def _arguments(argv):
    parser = argparse.ArgumentParser(prog="hl", description="Hallucination Lab")
    parser.add_argument("--version", action="version", version=f"hl {hl.__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check dependencies, local resources and GPU access")
    doctor.add_argument("--model-path", type=Path, help="Check a specific checkpoint")
    init = commands.add_parser("init", help="Create a TOML task without overwriting files")
    init.add_argument("--task", help="Task key (omit to list tasks)")
    init.add_argument("--name", help="Run name (default: demo-TASK)")
    init.add_argument("-o", "--output", type=Path, help="Defaults to NAME.toml")
    inputs = init.add_mutually_exclusive_group()
    inputs.add_argument("--example", dest="mode", action="store_const", const="example",
                        help="Use the bundled example without the input mode prompt")
    inputs.add_argument("--custom", dest="mode", action="store_const", const="custom",
                        help="Prompt for your inputs. Enter file paths relative to the output TOML.")
    inputs.add_argument("--length", type=int, help="Set the length for a denovo task")
    json_commands = [doctor]
    for command, help_text in (("check", "Preview a task without writing results"),
                               ("run", "Check and run one or more tasks in order")):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("files", metavar="FILE", type=Path, nargs="+" if command == "run" else 1)
        sub.add_argument("--backend", help="Override the file setting (auto, native, cuda or advanced backend)")
        sub.add_argument("--resume", nargs="?", const=True, default=False, type=Path, metavar="DIR",
                         help="Resume matching runs. For a single task specify DIR to resolve ambiguity.")
        if command == "check":
            json_commands.append(sub)
    status = commands.add_parser("status", help="Show progress and results for a saved run")
    status.add_argument("directory", metavar="DIR", type=Path)
    for sub in (*json_commands, status):
        sub.add_argument("--json", action="store_true", help="Print one JSON object to stdout")
    # A bare --resume may precede the input TOML files.
    if "--resume" in argv:
        i = argv.index("--resume")
        if i + 1 < len(argv) and argv[i + 1].lower().endswith(".toml"):
            argv.append(argv.pop(i))
    return parser.parse_args(argv)


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"Cannot encode {type(value).__name__} as JSON.")


def _emit_json(payload):
    print(json.dumps(payload, default=_json_default, allow_nan=False), flush=True)


def _error_info(exc):
    info = {"type": type(exc).__name__, "message": _message(exc)}
    diagnostic = getattr(exc, "diagnostic", None)
    if diagnostic is not None:
        info["code"] = diagnostic.code.value
        info["phase"] = diagnostic.phase
        if diagnostic.field is not None:
            info["field"] = diagnostic.field
    return info


def _doctor(args):
    from hallucination_lab.environment import doctor

    result = doctor(args.model_path) if args.model_path else doctor()
    if args.json:
        _emit_json(result)
    else:
        print(result["status"])
        for key, label in (("native", "Native"), ("cuda", "CUDA")):
            print(label, "available" if result[key] else "unavailable")
        print("Weights", result["weights_path"] or "not set")
        print(result["message"])
    return int(result["status"] == "Missing")


def _preview(plan):
    print("Task", plan["name"], f"({plan['action']})")
    print("Planned backend", plan["backend"])
    print("Steps", plan["total_steps"])
    for path in plan.get("inputs", ()):
        print("Input", path)
    print("Output", plan["output_dir"], flush=True)
    if plan.get("resume_from_step") is not None:
        print("Resume from step", plan["resume_from_step"])
    if plan.get("message"):
        print(plan["message"])


def _check(args):
    path, = args.files
    resolved = path.resolve()
    if not args.json:
        print("Task file", resolved, flush=True)
    plan = hl.load(path).check(backend=args.backend, resume=args.resume)
    if args.json:
        _emit_json({"file": str(resolved), **plan})
    else:
        _preview(plan)
    return 0


def _progress(step, total):
    if step is None:
        return ""
    return f"Step {step}" if total is None else f"Step {step}/{total}"


def _record_summary(record):
    return None if record is None else {"step": record.step, "score": record.score}


def _result_data(result):
    fields = (
        "status", "attempt", "liveness", "backend", "actual_backend", "actual_implementation",
        "fallback_reason", "step", "total_steps", "stop_reason", "error",
    )
    data = {key: getattr(result, key, None) for key in fields}
    for key in ("report_path", "sequences_path"):
        path = getattr(result, key, None)
        data[key] = str(path) if path else None
    for key in ("final", "best"):
        data[key] = _record_summary(getattr(result, key, None))
    return data


def _render_result(data):
    from hallucination_lab.results.run import backend_label

    print(data["status"], backend_label(data))
    if data["step"] is not None:
        print(_progress(data["step"], data["total_steps"]))
    for label, key in (("Final", "final"), ("Best", "best")):
        record = data[key]
        if record is not None:
            print(label, "step", record["step"], "score", record["score"])
    for label, key in (("Report", "report_path"), ("Sequences", "sequences_path"),
                       ("Liveness", "liveness"), ("Stopped", "stop_reason")):
        if data[key]:
            print(label, data[key])
    if data["error"]:
        print("Error", data["error"], file=sys.stderr)


def _batch_fields(data):
    return {
        key: data[key]
        for key in ("status", "liveness", "backend", "actual_backend",
                    "actual_implementation", "fallback_reason",
                    "step", "total_steps", "report_path", "error")
    }


def _result(result):
    data = _result_data(result)
    _render_result(data)
    return _batch_fields(data)


def _batch_row(raw_row, path):
    if not isinstance(raw_row, dict) or "file" not in raw_row or "status" not in raw_row:
        raise ValueError(f"Invalid task record in {path}.")
    row = dict(raw_row)
    output = row.get("output_dir")
    attempt = row.get("attempt")
    row.setdefault("liveness", None)
    if row["status"] not in ("CHECKED", "RUNNING"):
        return row
    # Until a resumed attempt starts, task.json can still point to the previous one.
    row["liveness"] = None
    if output and type(attempt) is int and (Path(output) / ".internal/task.json").is_file():
        current = hl.open_run(output)
        if current.attempt == attempt:
            row.update(_batch_fields(_result_data(current)))
    return row


def _render_batch(data):
    from hallucination_lab.results.run import backend_label

    print("Batch", data["status"])
    for row in data["tasks"]:
        parts = (
            row["file"],
            row["status"],
            _progress(row.get("step"), row.get("total_steps")),
            f"Liveness {row['liveness']}" if row.get("liveness") else "",
            backend_label(row),
            row.get("output_dir") or "",
            row.get("error") or "",
        )
        print(" ".join(part for part in parts if part))


def _status(directory, *, as_json=False):
    from hallucination_lab.storage import read_json_strict

    path = directory / "batch_summary.json"
    if not path.is_file():
        data = _result_data(hl.open_run(directory))
        if as_json:
            _emit_json(data)
        else:
            _render_result(data)
        return 0
    summary, _ = read_json_strict(path, field="batch_summary.json")
    if not isinstance(summary, dict):
        raise ValueError(f"Invalid batch summary in {path}.")
    if "batch_status" in summary and "status" not in summary:
        raise ValueError(f"This is an engine batch. Read batch_status and tasks directly in {path}.")
    if "status" not in summary or not isinstance(summary.get("tasks"), list):
        raise ValueError(f"Invalid batch summary in {path}.")
    data = {**summary, "tasks": [_batch_row(row, path) for row in summary["tasks"]]}
    if as_json:
        _emit_json(data)
    else:
        _render_batch(data)
    return 0


def _batch_path():
    for index in count():
        folder = Path.cwd() / "runs" / ("batch" if not index else f"batch-{index}")
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        return folder / "batch_summary.json"


def _execute(path, row, args, publish):
    from hallucination_lab.api.task import NoMatchingRun

    def checked(plan):
        row.update(name=plan["name"], output_dir=plan["output_dir"], backend=plan["backend"],
                   action=plan["action"], skipped=plan["action"] == "skip",
                   total_steps=plan["total_steps"], attempt=plan.get("attempt"), status="CHECKED")
        _preview(plan)
        publish("RUNNING")

    print("Task file", path.resolve(), flush=True)
    task = hl.load(path)
    try:
        result = task.run(backend=args.backend, resume=args.resume, _on_checked=checked)
    except NoMatchingRun:
        if args.resume is not True or len(args.files) == 1 or "action" in row:
            raise
        # The interrupted batch may never have started this item.
        result = task.run(backend=args.backend, resume=False, _on_checked=checked)
    row.update(_result(result))


def _message(exc):
    field = getattr(getattr(exc, "diagnostic", None), "field", None)
    return f"{field}: {exc}" if field else str(exc)


def _failure(row, exc):
    from hallucination_lab.results.run import PublicationError

    receipt = exc.receipt if isinstance(exc, hl.HallucinationLabError) else None
    status = receipt.run_status.value if receipt and receipt.run_status else "FAILED"
    if isinstance(exc, PublicationError):
        row.update(_result(exc.result))
        status = exc.result.status
    elif receipt and receipt.run_id and row.get("output_dir"):
        try:
            partial = hl.open_run(row["output_dir"])
            if partial.run_id == receipt.run_id:
                row.update(_result(partial))
        except Exception as read_error:
            print("Could not read partial results", read_error, file=sys.stderr)
    # A signal can arrive after a successful terminal commit. Preserve both outcomes.
    row.update(status=status, error=_message(exc))
    print(f"{row['file']}: {row['error']}", file=sys.stderr)
    return isinstance(exc, hl.HallucinationLabError) and exc.diagnostic.phase == "runtime.signal"


def _run(args):
    from hallucination_lab.storage import atomic_write_json

    if len(args.files) > 1 and isinstance(args.resume, Path):
        raise ValueError("Use --resume without DIR for a batch, or specify one file with --resume DIR.")
    rows = [dict(file=str(path.resolve()), status="NOT_STARTED") for path in args.files]
    if args.resume and len({row["file"] for row in rows}) != len(rows):
        raise ValueError("A repeated file may select the same run twice. Resume each separately with --resume DIR.")
    summary = _batch_path() if len(args.files) > 1 else None

    def publish(status):
        if summary:
            atomic_write_json(summary, {"status": status, "tasks": rows})

    if summary:
        print("Batch summary", summary, flush=True)
        publish("RUNNING")
    for path, row in zip(args.files, rows):
        try:
            _execute(path, row, args, publish)
        except KeyboardInterrupt:
            row.update(status="INTERRUPTED", error="Keyboard interrupt")
            print("Interrupted", path, file=sys.stderr)
        except Exception as exc:
            if _failure(row, exc):
                publish("INTERRUPTED")
                return 130
        if row["status"] in ("INTERRUPTED", "STOPPED"):
            publish(row["status"])
            return 130 if row["status"] == "INTERRUPTED" else 1
        publish("RUNNING")
    failed = any(row["status"] != "COMPLETED" or row.get("error") for row in rows)
    publish("COMPLETED_WITH_FAILURES" if failed else "COMPLETED")
    return int(failed)


def main(argv=None) -> int:
    try:
        args = _arguments(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as exc:
        return int(exc.code)
    as_json = bool(getattr(args, "json", False))
    try:
        if args.command == "doctor":
            return _doctor(args)
        if args.command == "init":
            from hallucination_lab.wizard import init

            return init(args)
        if args.command == "run":
            return _run(args)
        if args.command == "check":
            return _check(args)
        return _status(args.directory, as_json=as_json)
    except KeyboardInterrupt:
        if as_json:
            _emit_json({"error": {"type": "KeyboardInterrupt", "message": "Interrupted"}})
        else:
            print("Interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        if as_json:
            _emit_json({"error": _error_info(exc)})
        else:
            print(f"hl {args.command}: {_message(exc)}", file=sys.stderr)
        return 1
