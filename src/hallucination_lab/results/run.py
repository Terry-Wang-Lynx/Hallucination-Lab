"""Read confirmed engine records and publish the user-facing run files."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from hallucination_lab import __version__
from hallucination_lab.contracts import (
    ACCELERATED_COMPUTE_BACKENDS,
    CandidateEval,
    RunStatus,
    canonical_typed_json_equal,
    validate_commit_and_opt_prefix,
    validate_commit_index_entry_against_doc,
    validate_committed_manifest_semantics,
)
from hallucination_lab.storage import (
    atomic_write_bytes,
    atomic_write_json,
    load_run_state,
    load_verified_static_config_docs,
    manifest_requires_static_config_index,
    read_json_strict,
)
from hallucination_lab.results.history_svg import render_history_svg
from hallucination_lab.storage.io import read_verified_json
from hallucination_lab.storage.verify import verify_result_role_bindings

if TYPE_CHECKING:
    from hallucination_lab.api.in_memory import InMemoryRunResult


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
    input_checksums: dict[str, str] = field(default_factory=dict)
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
        return self.history[-1].step if self.history else 0


def _record(ev: CandidateEval) -> StepRecord:
    states = ev.candidate.state_chain_seqs
    sequences = {
        (chain if len(states) == 1 else f"{state}:{chain}"): seq
        for state, chains in sorted(states.items())
        for chain, seq in sorted(chains.items())
    }
    return StepRecord(
        ev.source_step, ev.eval_score, sequences, dict(ev.eval_terms),
        ev.eval_direction, ev.cache_hit,
    )


def memory_result(result: InMemoryRunResult, *, task: str, name: str, backend: str) -> RunResult:
    """The memory engine has already ranked its commits with ResultTracker."""
    engine = result.engine_result
    execution = result.receipt.payload["execution"]
    history = tuple(_record(ev) for ev in result.commit_history)
    return RunResult(
        task=task, name=name, backend=backend, status=result.run_status.value, run_id=result.run_id,
        total_steps=engine.final_loop_state.schedule_state.total_steps,
        history=history,
        opt_steps=tuple(
            dict(source_step=s.source_step, opt_loss=s.opt_loss, opt_terms=dict(s.opt_terms))
            for s in result.opt_history
        ),
        final=history[result.final_eval.commit_seq],
        best=history[result.best_eval.commit_seq] if result.best_result.available else None,
        stopped_early=result.run_status == RunStatus.STOPPED, stop_reason=engine.stop_reason,
        software_version=__version__, actual_backend=execution.get("actual_backend"),
        actual_implementation=execution.get("actual_implementation"),
        fallback_reason=execution.get("fallback_reason"),
    )


def _read(directory: Path) -> RunResult:
    metadata, _ = read_json_strict(directory / ".internal/task.json", field="task.json")
    if not isinstance(metadata, dict) or not metadata.keys() >= {"task", "name", "backend", "run_id", "attempt"}:
        raise ValueError(f"Invalid run identity in {directory}/.internal/task.json.")
    attempt = metadata["attempt"]
    if type(attempt) is not int or attempt < 1:
        raise ValueError(f"Invalid attempt number in {directory}/.internal/task.json.")
    state = load_run_state(directory / ".internal" / f"{attempt:06d}")
    if state.run_id != metadata["run_id"]:
        raise ValueError(f"The recorded run ID does not match {state.run_dir}.")
    manifest = state.manifest
    artifacts = manifest["artifacts"]
    total = None
    if manifest_requires_static_config_index(manifest, run_status=state.run_status):
        docs, protocol, total = load_verified_static_config_docs(
            state.run_dir, artifacts["static_files"], manifest=manifest, phase="results",
        )
        validate_committed_manifest_semantics(manifest, planned_total_steps=total)

    # The child attempt already contains its verified parent prefix. Reading only
    # indexed records excludes uncommitted work and avoids loading model arrays.
    def records(kind):
        return [
            read_verified_json(
                state.run_dir, entry["relpath"], expected_sha256=entry["sha256"],
                field=entry["relpath"], validate_posix=True,
            )[0]
            for entry in artifacts[kind]
        ]

    history = opt_steps = ()
    final = best = None
    if manifest["num_commits"]:
        commits, updates = records("commits"), records("opt_steps")
        for index, entry in enumerate(artifacts["commits"]):
            validate_commit_index_entry_against_doc(
                entry, commits[index], expected_seq=index, field_prefix=f"artifacts.commits[{index}]",
                phase="results",
            )
        declared_final, declared_best = manifest.get("final_result"), manifest.get("best_result")
        evaluations, last, ranked = validate_commit_and_opt_prefix(
            commit_docs=commits, opt_step_docs=updates, eval_protocol=protocol,
            expected_last_commit_seq=manifest["num_commits"] - 1,
            expected_state_ids=[s["state_id"] for s in docs["config/problem_spec.json"]["states"]],
            require_opt_steps=manifest["exportable"],
            expected_final_doc=declared_final and declared_final["candidate_eval"],
            expected_best_doc=declared_best and declared_best["candidate_eval"],
        )
        verify_result_role_bindings(
            declared_final, declared_best, last, ranked, eval_protocol=protocol, phase="results",
        )
        history = tuple(_record(ev) for ev in evaluations)
        final = history[last.commit_seq]
        if state.run_status != RunStatus.STOPPED or (declared_best and declared_best["available"]):
            best = history[ranked.commit_seq]
        opt_steps = tuple(
            {k: s[k] for k in ("source_step", "opt_loss", "opt_terms")} for s in updates
        )

    model = manifest["provenance"].get("model", {})
    return RunResult(
        task=metadata["task"], name=metadata["name"], backend=metadata["backend"],
        status=state.run_status.value, run_id=state.run_id, total_steps=total,
        history=history, opt_steps=opt_steps, final=final, best=best,
        stopped_early=manifest["stopped_early"], stop_reason=manifest.get("stop_reason"),
        software_version=manifest["provenance"].get("package_version"),
        actual_backend=model.get("actual_backend"), actual_implementation=model.get("actual_implementation"),
        input_checksums={
            "problem": manifest["input_digest"],
            **{k: v for k, v in artifacts["static_files"].items() if k.startswith("artifacts/problem_blobs/")},
        },
        fallback_reason=model.get("fallback_reason"),
        error=(manifest.get("diagnostic") or {}).get("message"),
        liveness=state.liveness, resumable=manifest["resumable"],
        run_dir=directory, attempt=attempt,
    )


def _summary(result: RunResult) -> dict:
    return {
        "task": result.task, "name": result.name, "backend": result.backend,
        "run_id": result.run_id, "attempt": result.attempt, "status": result.status,
        "step": result.step, "total_steps": result.total_steps,
        "stopped_early": result.stopped_early, "stop_reason": result.stop_reason,
        "software_version": result.software_version, "input_checksums": result.input_checksums,
        "actual_backend": result.actual_backend, "actual_implementation": result.actual_implementation,
        "fallback_reason": result.fallback_reason, "error": result.error,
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


def _fasta_identifiers(label: str, record: StepRecord) -> str:
    prefix = label.lower()
    if not record.sequences:
        return "—"
    return ", ".join(f"`{prefix}_{chain}`" for chain in record.sequences)


def _chart_alt(history: tuple[StepRecord, ...]) -> str:
    if len(history) == 1:
        return f"Score history (1 completed evaluation at step {history[0].step})"
    return (f"Score history across {len(history)} completed evaluations "
            f"(steps {history[0].step} to {history[-1].step})")


def _report(result: RunResult) -> tuple[str, str]:
    """Render the report and FASTA from the same whole records."""
    progress = str(result.step)
    if result.total_steps is not None:
        progress += f" of {result.total_steps}"
    lines = [
        f"# {result.name}", "",
        f"**{result.status}** · {result.task} · {backend_label(vars(result))} · Step {progress}", "",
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
            lines.extend([
                "| Record | Step | Score | FASTA record |",
                "| --- | ---: | ---: | --- |",
            ])
            for label, record in roles:
                lines.append(
                    f"| **{label}** | {record.step} | {record.score} | {_fasta_identifiers(label, record)} |"
                )
            lines.append("")
        lines.extend([f"![{_chart_alt(result.history)}]({_HISTORY_SVG_NAME})", ""])
        if result.best:
            order = "lowest" if result.best.direction == "minimize" else "highest"
            lines.extend([
                f"Final is the last completed evaluation. Best is the earliest step with the {order} score.",
                "",
            ])
    fasta = []
    for label, record in roles:
        lines.extend([f"## {label}", "", f"Step {record.step} · Score {record.score}", ""])
        if record.terms:
            lines.extend([f"- {key} = {value}" for key, value in record.terms.items()])
            lines.append("")
        for chain, sequence in record.sequences.items():
            identifier = f"{label.lower()}_{chain}"
            header = f">{identifier} step={record.step} score={record.score}"
            fasta.extend([header, sequence])
            lines.extend([f"**Chain {chain}** · `{identifier}`", "", f"`{sequence}`", ""])
    lines.append(
        "[Sequences](sequences.fasta) · [Summary](summary.json) · "
        "[History](history.json) · [Configuration](resolved.toml)"
    )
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


class PublicationError(RuntimeError):
    """A verified terminal attempt could not publish its user-facing files."""

    def __init__(self, result: RunResult, cause: Exception):
        self.result = result
        super().__init__(f"{result.name} is {result.status}. Could not publish result files: {cause}")


def finish_run(
    directory: Path, *, task: str, name: str, backend: str, config: dict, internal_dir: Path,
) -> RunResult:
    """Publish a terminal attempt. Write its summary last so readers can detect an older report."""
    directory = directory.resolve()
    result = _read(directory)
    if internal_dir.resolve() != directory / ".internal" / f"{result.attempt:06d}":
        raise ValueError(f"The active attempt in {directory} has changed.")
    if (result.task, result.name, result.backend) != (task, name, backend):
        raise ValueError(f"Task information does not match {directory}.")
    if result.status == "RUNNING":
        raise ValueError(f"Cannot publish a report while {name} is running.")
    try:
        return _publish_files(directory, result, config)
    except Exception as exc:
        raise PublicationError(result, exc) from exc


def _publish_files(directory: Path, result: RunResult, config: dict) -> RunResult:
    import tomli_w

    paths = _paths(directory)
    resolved = _toml_values({**config, "task": result.task, "name": result.name, "backend": result.backend})
    # The resolver computes these values and rejects them as user input.
    for key in ("policy_digest", "version"):
        resolved.get("precision", {}).pop(key, None)
    model = resolved.get("model", {})
    if model.get("implementation") == "native" and model.get("compute_backend") in ACCELERATED_COMPUTE_BACKENDS:
        # Only an implicit native tier permits an accelerated low-level backend.
        resolved["backend"] = "auto"
        del model["implementation"]
        del resolved["precision"]["tier"]
    report, fasta = _report(result)
    svg = render_history_svg(result.history, final=result.final, best=result.best)
    svg_path = directory / _HISTORY_SVG_NAME
    atomic_write_bytes(paths["config_path"], tomli_w.dumps(resolved).encode())
    if svg is not None:
        atomic_write_bytes(svg_path, svg.encode("utf-8"))
    else:
        svg_path.unlink(missing_ok=True)
    atomic_write_bytes(paths["report_path"], report.encode("utf-8"))
    atomic_write_bytes(paths["sequences_path"], fasta.encode("utf-8"))
    atomic_write_json(paths["history_path"], {
        "history": [asdict(record) for record in result.history], "opt_steps": result.opt_steps,
    })
    atomic_write_json(paths["summary_path"], _summary(result))
    return replace(result, **paths)


def _published_chart_ok(directory: Path, result: RunResult, report_path: Path) -> bool:
    svg_path = directory / _HISTORY_SVG_NAME
    if not result.history:
        return not svg_path.exists()
    # Earlier runs have reports without a plot. Only require files the report links to.
    return svg_path.is_file() or f"]({_HISTORY_SVG_NAME})" not in report_path.read_text(encoding="utf-8")


def open_run(path: str | Path) -> RunResult:
    """Read the current attempt, including live progress before any report exists."""
    directory = Path(path).expanduser().resolve()
    result = _read(directory)
    paths = _paths(directory)
    if result.status != "RUNNING" and all(p.is_file() for p in paths.values()):
        published, _ = read_json_strict(paths["summary_path"], field="summary.json")
        if canonical_typed_json_equal(published, _summary(result)) and _published_chart_ok(
            directory, result, paths["report_path"]
        ):
            return replace(result, **paths)
    return result
