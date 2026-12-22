"""Results shared by the Python API, terminal and exported reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote

from .history_svg import render_history_svg
from .storage import active, read_json, write, write_json


@dataclass(frozen=True)
class StepRecord:
    step: int
    score: float
    sequences: dict[str, str]
    terms: dict[str, float]
    direction: str
    cache_hit: bool


@dataclass(frozen=True, kw_only=True)
class RunResult:
    task: str
    name: str
    backend: str
    status: str
    run_id: str
    total_steps: int | None
    history: tuple[StepRecord, ...]
    opt_steps: tuple[dict, ...]
    final: StepRecord | None
    best: StepRecord | None
    software_version: str | None = None
    actual_backend: str | None = None
    actual_implementation: str | None = None
    stopped_early: bool = False
    stop_reason: str | None = None
    fallback_reason: str | None = None
    error: str | None = None
    liveness: str | None = None
    resumable: bool = False
    attempt: int | None = None
    run_dir: Path | None = None
    report_path: Path | None = None
    sequences_path: Path | None = None
    summary_path: Path | None = None
    history_path: Path | None = None
    config_path: Path | None = None

    @property
    def step(self) -> int:
        """Count committed updates. Step zero is the initial evaluation."""
        return self.final.step if self.final else 0

    def export(self, directory):
        """Write a standalone report, sequences and history to a new folder."""
        if self.status == "RUNNING":
            raise ValueError("Wait for the run to finish before exporting.")
        path = Path(directory).expanduser().resolve()
        path.mkdir(parents=True)
        return publish(replace(self, run_dir=path, resumable=False), None)


def record(ev) -> StepRecord:
    states = ev.candidate.state_chain_seqs
    sequences = {
        (chain if len(states) == 1 else f"{state}:{chain}"): seq
        for state, chains in sorted(states.items())
        for chain, seq in sorted(chains.items())
    }
    return StepRecord(
        ev.source_step,
        ev.eval_score,
        sequences,
        dict(ev.eval_terms),
        ev.eval_direction,
        ev.cache_hit,
    )


def _summary(result: RunResult) -> dict:
    return {
        "task": result.task,
        "name": result.name,
        "backend": result.backend,
        "run_id": result.run_id,
        "attempt": result.attempt,
        "status": result.status,
        "step": result.step,
        "total_steps": result.total_steps,
        "stopped_early": result.stopped_early,
        "stop_reason": result.stop_reason,
        "software_version": result.software_version,
        "actual_backend": result.actual_backend,
        "actual_implementation": result.actual_implementation,
        "fallback_reason": result.fallback_reason,
        "error": result.error,
        "resumable": result.resumable,
        "final": asdict(result.final) if result.final else None,
        "best": asdict(result.best) if result.best else None,
    }


def backend_label(fields: Mapping[str, Any]) -> str:
    """Display the recorded execution separately from the requested task backend."""
    planned = fields.get("backend")
    actual = fields.get("actual_backend")
    implementation = fields.get("actual_implementation")
    reason = fields.get("fallback_reason")
    parts = []
    if actual:
        parts.append(f"Actual backend {actual}")
    if implementation:
        parts.append(f"Implementation {implementation}")
    if planned:
        parts.append(f"Planned backend {planned}")
    if reason:
        parts.append(f"Fallback reason {reason}")
    return " · ".join(parts)


_HISTORY_SVG_NAME = "history.svg"


def _fasta_id(label, chain):
    # A FASTA identifier ends at the first whitespace.
    return f"{label.lower()}_{quote(chain, safe=':')}"


def _fasta_identifiers(label: str, record: StepRecord) -> str:
    return ", ".join(f"`{_fasta_id(label, chain)}`" for chain in record.sequences) or "—"


def _chart_alt(history: tuple[StepRecord, ...]) -> str:
    if len(history) == 1:
        return f"Score history (1 completed evaluation at step {history[0].step})"
    return (
        f"Score history across {len(history)} completed evaluations "
        f"(steps {history[0].step} to {history[-1].step})"
    )


def _report(result: RunResult, include_config: bool) -> tuple[str, str]:
    """Render the report and FASTA from the same whole records."""
    progress = str(result.step)
    if result.total_steps is not None:
        progress += f" of {result.total_steps}"
    lines = [
        f"# {result.name}",
        "",
        f"**{result.status}** · {result.task} · {backend_label(vars(result))} · Step {progress}",
        "",
    ]
    if result.status != "COMPLETED":
        lines.extend(["Only confirmed evaluations are shown.", ""])
    for note in (result.stop_reason, result.error):
        if note:
            lines.extend([note, ""])
    roles = [
        (label, record)
        for label, record in (("Final", result.final), ("Best", result.best))
        if record is not None
    ]
    if not result.history:
        lines.extend(["No evaluations were completed.", ""])
    else:
        if roles:
            lines.extend(
                [
                    "| Record | Step | Score | FASTA record |",
                    "| --- | ---: | ---: | --- |",
                ]
            )
            for label, record in roles:
                lines.append(
                    f"| **{label}** | {record.step} | {record.score} | {_fasta_identifiers(label, record)} |"
                )
            lines.append("")
        lines.extend([f"![{_chart_alt(result.history)}]({_HISTORY_SVG_NAME})", ""])
        if result.best:
            order = "lowest" if result.best.direction == "minimize" else "highest"
            lines.extend(
                [
                    f"Final is the last completed evaluation. Best is the earliest step with the {order} score.",
                    "",
                ]
            )
    fasta = []
    for label, record in roles:
        lines.extend([f"## {label}", "", f"Step {record.step} · Score {record.score}", ""])
        if record.terms:
            lines.extend([f"- {key} = {value}" for key, value in record.terms.items()])
            lines.append("")
        for chain, sequence in record.sequences.items():
            identifier = _fasta_id(label, chain)
            header = f">{identifier} step={record.step} score={record.score}"
            fasta.extend([header, sequence])
            lines.extend([f"**Chain {chain}** · `{identifier}`", "", f"`{sequence}`", ""])
    links = "[Sequences](sequences.fasta) · [Summary](summary.json) · [History](history.json)"
    if include_config:
        links += " · [Configuration](resolved.toml)"
    lines.append(links)
    return "\n".join(lines) + "\n", "".join(line + "\n" for line in fasta)


def _toml_values(value: Any) -> Any:
    """TOML represents unset options by omission."""
    if isinstance(value, Mapping):
        return {k: _toml_values(v) for k, v in value.items() if v is not None}
    if isinstance(value, (tuple, list)):
        return [_toml_values(v) for v in value]
    return value


def _paths(directory: Path) -> dict[str, Path]:
    return {
        "report_path": directory / "report.md",
        "sequences_path": directory / "sequences.fasta",
        "summary_path": directory / "summary.json",
        "history_path": directory / "history.json",
        "config_path": directory / "resolved.toml",
    }


def _export_config(config, task, name, backend):
    resolved = _toml_values({**config, "task": task, "name": name, "backend": backend})
    model = resolved["model"]
    if backend == "native" and model["compute_backend"] != "native":
        # An explicit native request conflicts with a low-level backend override.
        for table, key in ((model, "implementation"), (resolved["precision"], "tier"), (resolved, "backend")):
            table.pop(key)
    return resolved


def publish(result: RunResult, config: dict | None, *, reports_only=False) -> RunResult:
    import tomli_w

    directory = result.run_dir
    paths = _paths(directory)

    report, fasta = _report(result, config is not None or result.config_path is not None)
    svg = render_history_svg(result.history, final=result.final, best=result.best)
    if config is not None:
        resolved = _export_config(config, result.task, result.name, result.backend)
        write(paths["config_path"], tomli_w.dumps(resolved))
    elif result.config_path:
        write(paths["config_path"], result.config_path.read_bytes())
    else:
        paths.pop("config_path")
    # Publish the report last so its links always point at complete files.
    if not reports_only:
        paths["report_path"].unlink(missing_ok=True)
        paths["sequences_path"].unlink(missing_ok=True)
        (directory / _HISTORY_SVG_NAME).unlink(missing_ok=True)
        write_json(
            paths["history_path"],
            {
                "history": [asdict(step) for step in result.history],
                "opt_steps": result.opt_steps,
            },
        )
        write_json(paths["summary_path"], _summary(result))
    if result.status == "COMPLETED":
        (directory / "checkpoint.npz").unlink(missing_ok=True)
    if svg:
        write(directory / _HISTORY_SVG_NAME, svg)
    else:
        (directory / _HISTORY_SVG_NAME).unlink(missing_ok=True)
    write(paths["sequences_path"], fasta)
    try:
        write(paths["report_path"], report)
    except OSError:
        if not reports_only:
            paths["sequences_path"].unlink(missing_ok=True)
        raise
    return replace(result, **paths)


def check_updates(updates, step):
    if len(updates) != step or any(row.get("source_step") != i for i, row in enumerate(updates)):
        raise ValueError("Inconsistent update history.")


def open_run(path: str | Path) -> RunResult:
    """Read results without loading the model or writing to the run directory."""
    directory = Path(path).expanduser().resolve()
    paths = _paths(directory)
    data = read_json(paths["summary_path"])
    step = data.pop("step")
    history = ()
    updates = ()
    if data["status"] == "RUNNING":
        data["liveness"] = "alive" if active(directory) else "dead"
        paths = {"summary_path": paths["summary_path"]}
    else:
        records = read_json(paths["history_path"])
        history = tuple(StepRecord(**item) for item in records["history"])
        updates = tuple(records["opt_steps"])
        check_updates(updates, step)
    for field in ("final", "best"):
        if data[field] is not None:
            data[field] = StepRecord(**data[field])
    if data["status"] != "RUNNING":
        final = history[-1] if history else None
        select = max if final and final.direction == "maximize" else min
        best = select(history, key=lambda row: row.score, default=None)
        if (
            best != data["best"]
            or final != data["final"]
            or (final.step if final else 0) != step
            or any(row.step != i or row.direction != final.direction for i, row in enumerate(history))
            or (data["status"] == "COMPLETED" and (not final or step != data["total_steps"]))
        ):
            raise ValueError(f"Inconsistent result files in {directory}")
    present = {key: file for key, file in paths.items() if file.is_file()}
    if "sequences_path" not in present or (history and not (directory / _HISTORY_SVG_NAME).is_file()):
        present.pop("report_path", None)
    return RunResult(**data, run_dir=directory, history=history, opt_steps=updates, **present)
