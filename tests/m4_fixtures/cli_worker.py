"""Cross-process CLI driver for M4 CPU contract tests (NOT part of production package).

Runs genuine OS child processes invoking ``hallucination_lab.cli.main(argv, adapter=...)``
with explicit public DI so multi-process locking, control races, SIGKILL, and cross-process
checkpoint/stop/resume continuity run across real PIDs with pure CLI stdout/stderr/exit codes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

from tests.m4_fixtures.adapter import build_adapter_from_spec


def _make_on_run_started(
    ready_file: Path | None,
    release_file: Path | None,
    timeout_s: float,
) -> Any:
    if ready_file is None and release_file is None:
        return None

    def _callback(run_id: str, run_dir: Path) -> None:
        if ready_file is not None:
            ready_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = ready_file.with_suffix(ready_file.suffix + ".tmp")
            tmp.write_text(
                json.dumps({"run_id": run_id, "run_dir": str(run_dir)}),
                encoding="utf-8",
            )
            tmp.replace(ready_file)
        if release_file is not None:
            deadline = time.monotonic() + timeout_s
            while not release_file.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"cli_worker on_run_started timed out waiting for {release_file}"
                    )
                time.sleep(0.01)

    return _callback


def main(raw_argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if raw_argv is None else raw_argv)
    if "--" not in argv:
        sys.stderr.write("cli_worker requires -- separator before CLI args\n")
        return 2
    sep = argv.index("--")
    worker_args = argv[:sep]
    cli_args = argv[sep + 1 :]

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--adapter-spec", default="{}")
    parser.add_argument("--on-run-started-ready", default=None)
    parser.add_argument("--on-run-started-release", default=None)
    parser.add_argument("--barrier-timeout", type=float, default=30.0)
    ns = parser.parse_args(worker_args)

    spec = json.loads(ns.adapter_spec)
    adapter = build_adapter_from_spec(spec)
    on_started = _make_on_run_started(
        None if ns.on_run_started_ready is None else Path(ns.on_run_started_ready),
        None if ns.on_run_started_release is None else Path(ns.on_run_started_release),
        ns.barrier_timeout,
    )

    from hallucination_lab import cli

    return int(cli.main(cli_args, adapter=adapter, on_run_started=on_started))


if __name__ == "__main__":
    raise SystemExit(main())
