"""Match a task to a saved run without changing the parent engine directory."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any

from hallucination_lab.contracts import RunStatus
from hallucination_lab.storage import (
    atomic_write_json,
    load_run_state,
    precheck_new_destination_readonly,
    probe_owner_liveness,
    read_json_strict,
)


class NoMatchingRun(FileNotFoundError):
    """The task has no saved attempt yet. A batch may still need to start it."""


@dataclass(frozen=True)
class Destination:
    directory: Path
    attempt: int
    action: str
    parent_dir: Path | None = None
    snapshot_id: str | None = None
    resume_from_step: int | None = None

    @property
    def internal_dir(self) -> Path:
        return self.directory / ".internal" / f"{self.attempt:06d}"

    @property
    def resume_inputs(self) -> dict:
        if self.parent_dir is None or self.snapshot_id is None:
            raise ValueError("A resume request needs a verified parent and snapshot.")
        return {
            "output_dir": str(self.internal_dir),
            "run_dir": str(self.parent_dir),
            "snapshot_id": self.snapshot_id,
        }

    def record(self, identity: dict, run_id: str) -> None:
        # Publish only after the engine has claimed the new attempt and written
        # current.json. Failed preflight or model loading leaves the parent active.
        atomic_write_json(
            self.internal_dir.parent / "task.json",
            {**identity, "attempt": self.attempt, "run_id": run_id},
        )


def _find_run(root: Path, identity: dict, resume: bool | str | Path) -> tuple[Path, dict]:
    name = identity["name"]
    if resume is True:
        candidates = [
            p for p in (root.iterdir() if root.is_dir() else ())
            if p.name == name or (p.name.startswith(f"{name}-") and p.name[len(name) + 1:].isdigit())
        ]
    else:
        candidates = [Path(resume).expanduser().resolve()]
    matches = []
    changed = []
    for path in candidates:
        record = path / ".internal" / "task.json"
        if not record.is_file() or path.is_symlink():
            continue
        saved, _ = read_json_strict(record, field="task.json")
        if not isinstance(saved, dict) or not saved.keys() >= identity.keys():
            raise ValueError(f"Invalid run identity in {record}.")
        if all(saved[k] == v for k, v in identity.items()):
            matches.append((path, saved))
        elif saved["source"] == identity["source"] and saved["name"] == name:
            changed.append(path)
    if len(matches) > 1:
        paths = ", ".join(str(p) for p, _ in sorted(matches))
        raise ValueError(f"Multiple runs match {name!r}. Specify one directory to resume: {paths}.")
    if matches:
        return matches[0]
    if changed or resume is not True:
        raise ValueError(f"No matching run for {name!r}. Check the directory, configuration, inputs and extensions.")
    raise NoMatchingRun(f"No saved run for {name!r} under {root}. Start without --resume.")


def destination(identity: dict[str, Any], resume: bool | str | Path) -> Destination:
    root = Path.cwd() / "runs"
    if resume is False:
        name = identity["name"]
        for number in count():
            directory = root / (name if not number else f"{name}-{number}")
            if not directory.exists() and not directory.is_symlink():
                precheck_new_destination_readonly(directory)
                return Destination(directory, 1, "run")

    directory, saved = _find_run(root, identity, resume)
    attempt = saved.get("attempt")
    if type(attempt) is not int or attempt <= 0:
        raise ValueError(f"Invalid attempt number in {directory}/.internal/task.json.")
    previous = Destination(directory, attempt, "skip")
    state = load_run_state(previous.internal_dir, verify_artifacts=True)
    if state.run_id != saved.get("run_id"):
        raise ValueError(f"Saved run ID does not match {previous.internal_dir}.")
    if state.run_status == RunStatus.COMPLETED:
        return previous
    if state.owner_alive is not False:
        raise ValueError(f"Cannot resume {directory} while another process may still be running it.")
    if not state.manifest["resumable"]:
        raise ValueError("This run used in-process extensions. Start a new run with importable ExtensionRefs.")
    # History copying starts before task.json advances. Keep any incomplete
    # attempts and refuse to start a second copy while one still owns its lock.
    occupied = set()
    for child in previous.internal_dir.parent.iterdir():
        if child.name.isdecimal() and int(child.name) > attempt:
            occupied.add(int(child.name))
            _, alive = probe_owner_liveness(child, RunStatus.RUNNING)
            if alive is not False:
                raise ValueError(f"Cannot resume while another process may still be preparing {child}.")
    number = next(i for i in count(attempt + 1) if i not in occupied)
    snapshots = state.manifest["artifacts"]["snapshots"]
    if snapshots:
        latest = max(snapshots, key=lambda s: s["step_index"])
        target = Destination(
            directory, number, "resume", parent_dir=previous.internal_dir,
            snapshot_id=latest["snapshot_id"], resume_from_step=latest["step_index"],
        )
    else:
        target = Destination(directory, number, "restart")
    precheck_new_destination_readonly(target.internal_dir)
    return target
