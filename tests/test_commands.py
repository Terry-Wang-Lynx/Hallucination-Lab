"""The high-level CLI uses the Task API once per invocation, without a model."""

from pathlib import Path
from types import SimpleNamespace
import json
import tomllib

import pytest

import hallucination_lab as hl
from hallucination_lab.api.task import NoMatchingRun
from hallucination_lab.commands import main
from hallucination_lab.contracts import Diagnostic, ErrorCode, Receipt, RequestStatus, RunStatus


@pytest.fixture(autouse=True)
def working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _plan(name, action="run"):
    return dict(name=name, action=action, backend="native", total_steps=8,
                inputs=["data.txt"], output_dir=f"runs/{name}", message="Checked")


def _result(name, status="COMPLETED"):
    return SimpleNamespace(status=status, backend="native", run_id="id", step=4, total_steps=8,
                           report_path=Path("runs", name, "report.md"),
                           sequences_path=Path("runs", name, "sequences.fasta"), error=None,
                           best=SimpleNamespace(step=2, score=1.0), final=SimpleNamespace(step=4, score=3.0))


def _summary(folder="batch"):
    return json.loads(Path("runs", folder, "batch_summary.json").read_text())


def test_init_preserves_files_and_check_is_read_only(monkeypatch, capsys):
    answers = iter(["denovo", "first", "120"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert main(["init"]) == 0
    path = Path("first.toml")
    assert tomllib.loads(path.read_text()) == dict(task="denovo", name="first", length=120)
    assert main(["init", "--task", "binder", "--example", "--output", str(path)]) != 0
    assert hl.load(path).options == {"length": 120}
    assert main(["init", "--task", "binder", "--example", "-o", "other.toml"]) == 0
    assert hl.load("other.toml").options == {"input": "example"}

    def check(task, **opts):
        assert task.name == "first" and opts == dict(backend="native", resume=False)
        return _plan(task.name)

    monkeypatch.setattr(hl.Task, "check", check)
    assert main(["check", str(path), "--backend", "native"]) == 0
    out = capsys.readouterr().out
    assert "data.txt" in out and "runs/first" in out and "native" in out
    assert not Path("runs").exists()


def test_explicit_resume_and_live_status(monkeypatch, capsys):
    Path("a.toml").write_text('task="denovo"')
    directory = Path("runs/a-1")

    def run(task, *, resume, backend, _on_checked):
        assert resume == directory and backend is None
        _on_checked(_plan("a-1", "skip"))
        return _result("a-1")

    monkeypatch.setattr(hl.Task, "run", run)
    assert main(["run", "a.toml", "--resume", str(directory)]) == 0
    out = capsys.readouterr().out
    assert "skip" in out and "runs/a-1/sequences.fasta" in out and "Best step 2" in out
    monkeypatch.setattr(hl, "open_run", lambda path: _result(path.name, "RUNNING"))
    assert main(["status", str(directory)]) == 0
    out = capsys.readouterr().out
    assert "RUNNING" in out and "4/8" in out


def test_batch_resume_skips_completed_continues_after_failures_and_keeps_prior_summary(monkeypatch, capsys):
    calls = []

    def run(task, *, resume, backend, _on_checked):
        calls.append((task.name, resume))
        if task.name == "bad":
            raise FileNotFoundError("missing data.txt")
        if task.name == "new" and resume:
            raise NoMatchingRun()
        _on_checked(_plan(task.name, "skip" if resume else "run"))
        return _result(task.name)

    monkeypatch.setattr(hl, "load", lambda path: hl.Task("denovo", name=path.stem))
    monkeypatch.setattr(hl.Task, "run", run)
    assert main(["run", "--resume", "done.toml", "bad.toml", "new.toml"]) == 1
    assert calls == [("done", True), ("bad", True), ("new", True), ("new", False)]
    first = _summary()
    assert first["status"] == "COMPLETED_WITH_FAILURES"
    done, bad, new = first["tasks"]
    assert done["skipped"] and done["status"] == "COMPLETED"
    assert bad["status"] == "FAILED" and "data.txt" in bad["error"]
    assert new["report_path"] == "runs/new/report.md"
    assert main(["run", "one.toml", "two.toml"]) == 0
    assert _summary("batch-1")["status"] == "COMPLETED" and _summary() == first
    capsys.readouterr()
    assert main(["status", "runs/batch"]) == 0
    out = capsys.readouterr().out
    assert "runs/new" in out and "FAILED" in out and "data.txt" in out
    assert main(["run", "new.toml", "--resume"]) == 1
    assert calls[-1] == ("new", True)


def test_status_redirects_engine_batches_to_their_summary(capsys):
    path = Path("batch_summary.json")
    original = json.dumps({"batch_status": "COMPLETED", "tasks": []})
    path.write_text(original)
    assert main(["status", "."]) == 1
    error = capsys.readouterr().err
    assert all(part in error for part in ("batch_summary.json", "batch_status", "tasks"))
    assert path.read_text() == original


def test_batch_separates_publication_failure_from_computation(monkeypatch, build_complete_run, capsys):
    from hallucination_lab.api.task import _run_saved
    from hallucination_lab.api.task_runtime import Destination

    def run(task, **opts):
        action = "skip" if task.name == "done" else "run"
        plan = _plan(task.name, action)
        target = Destination(Path(plan["output_dir"]), 1, action)
        info = dict(task=task.task, name=task.name, backend=plan["backend"])
        target.internal_dir.parent.mkdir(parents=True)
        built = build_complete_run(target.internal_dir)
        target.record(info, built["run_id"])
        opts["_on_checked"](dict(plan, attempt=target.attempt))
        # A directory in place of the report makes the actual atomic write fail.
        (target.directory / "report.md").mkdir()
        return _run_saved(target, info, info, SimpleNamespace(effective={}), None, None, None)

    monkeypatch.setattr(hl, "load", lambda path: hl.Task("denovo", name=path.stem))
    monkeypatch.setattr(hl.Task, "run", run)
    monkeypatch.setattr("hallucination_lab.api.task._run_fresh", lambda *args, **kwargs: None)
    assert main(["run", "new.toml", "done.toml"]) == 1
    summary = _summary()
    assert summary["status"] == "COMPLETED_WITH_FAILURES"
    new, done = summary["tasks"]
    assert not new["skipped"] and done["skipped"]
    for row in (new, done):
        assert row["status"] == hl.open_run(row["output_dir"]).status == "COMPLETED"
        assert row["step"] == 2 and row["report_path"] is None
        assert "publish" in row["error"] and "report.md" in row["error"]
    assert "report.md" in capsys.readouterr().err


def test_execution_failure_does_not_inherit_an_old_result(monkeypatch):
    def run(task, **opts):
        opts["_on_checked"](dict(_plan(task.name, "resume"), attempt=2))
        raise RuntimeError("execution failed")

    monkeypatch.setattr(hl, "load", lambda path: hl.Task("denovo", name=path.stem))
    monkeypatch.setattr(hl.Task, "run", run)
    monkeypatch.setattr(hl, "open_run", lambda _: pytest.fail("unrelated result"))
    assert main(["run", "a.toml", "b.toml", "--resume"]) == 1
    for row in _summary()["tasks"]:
        assert row["status"] == "FAILED" and row["error"] == "execution failed"


@pytest.mark.parametrize("cause", ["keyboard", "engine", "result"])
def test_batch_stops_at_interruption(monkeypatch, cause):
    def run(task, *, resume, backend, _on_checked):
        assert task.name == "first"
        _on_checked(_plan(task.name))
        if cause == "keyboard":
            raise KeyboardInterrupt
        if cause == "engine":
            error = Diagnostic(code=ErrorCode.EXECUTION, phase="run", message="SIGTERM")
            receipt = Receipt(version=1, operation="run", run_id="id", request_id="request",
                              run_status=RunStatus.INTERRUPTED, request_status=RequestStatus.REJECTED,
                              error=error, payload=None)
            raise hl.HallucinationLabError(error, receipt=receipt)
        return _result(task.name, "INTERRUPTED")

    monkeypatch.setattr(hl, "load", lambda path: hl.Task("denovo", name=path.stem))
    monkeypatch.setattr(hl.Task, "run", run)
    monkeypatch.setattr(hl, "open_run", lambda path: _result("first", "INTERRUPTED"))
    assert main(["run", "first.toml", "second.toml"]) == 130
    first, second = _summary()["tasks"]
    assert first["status"] == "INTERRUPTED" and second["status"] == "NOT_STARTED"
    if cause == "engine":
        assert first["step"] == 4 and "SIGTERM" in first["error"]


def test_ambiguous_batch_resume_does_not_start_tasks(monkeypatch):
    monkeypatch.setattr(hl, "load", lambda path: pytest.fail("unexpected task load"))
    assert main(["run", "a.toml", "./a.toml", "--resume"]) == 1
    assert main(["run", "a.toml", "b.toml", "--resume", "runs/a"]) == 1
    assert not Path("runs").exists()


@pytest.mark.parametrize("action, attempt", [("run", 1), ("resume", 2), ("restart", 2)])
def test_batch_status_only_shows_the_planned_attempt(monkeypatch, capsys, action, attempt):
    def run(task, *, resume, backend, _on_checked):
        if task.name == "first":
            _on_checked(dict(_plan("first", action), attempt=attempt))
            observed.append(_summary())
        return _result(task.name)

    observed = []
    monkeypatch.setattr(hl, "load", lambda path: hl.Task("denovo", name=path.stem))
    monkeypatch.setattr(hl.Task, "run", run)
    assert main(["run", "first.toml", "second.toml"]) == 0
    path = Path("runs/batch/batch_summary.json")
    path.write_text(json.dumps(observed[0]))
    capsys.readouterr()
    metadata = Path("runs/first/.internal/task.json")
    metadata.parent.mkdir(parents=True)
    live = _result("first", "INTERRUPTED")
    live.attempt = attempt - 1
    monkeypatch.setattr(hl, "open_run", lambda _: live)
    if attempt > 1:
        metadata.touch()
    assert main(["status", "runs/batch"]) == 0
    before = capsys.readouterr().out
    assert "CHECKED" in before and "INTERRUPTED" not in before and "Step" not in before
    metadata.touch()
    live.attempt, live.status = attempt, "RUNNING"
    assert main(["status", "runs/batch"]) == 0
    current = capsys.readouterr().out
    assert "first.toml RUNNING Step 4/8" in current and "NOT_STARTED" in current
    assert _summary() == observed[0]


@pytest.mark.parametrize("task_answer", ["", "1"])
def test_init_blank_answers_match_python_example(monkeypatch, task_answer):
    answers = iter([task_answer, "", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert main(["init"]) == 0
    expected = hl.Task("denovo", name="demo-denovo", input="example")
    saved = hl.load(f"{expected.name}.toml")
    assert (saved.name, saved.backend, saved.options) == (expected.name, expected.backend, expected.options)


def test_run_and_status_distinguish_planned_and_actual_backend(monkeypatch, capsys):
    result = _result("a")
    result.backend = "cuda"
    result.actual_backend = "mixed_cuda_and_jax_fallback"
    result.actual_implementation = "balanced_jax"
    result.fallback_reason = "unsupported_input"
    monkeypatch.setattr(hl, "load", lambda _: SimpleNamespace(run=lambda **opts: result))
    monkeypatch.setattr(hl, "open_run", lambda _: result)
    for args in (["run", "a.toml", "b.toml"], ["status", "runs/a"], ["status", "runs/batch"]):
        assert main(args) == 0
        text = capsys.readouterr().out
        assert "Actual backend mixed_cuda_and_jax_fallback" in text and "Planned backend cuda" in text
        assert "balanced_jax" in text and "unsupported_input" in text
    row = _summary()["tasks"][0]
    for key in ("backend", "actual_backend", "actual_implementation", "fallback_reason"):
        assert row[key] == getattr(result, key)


def test_signal_after_final_commit_halts_batch_without_relabeling_run(monkeypatch, build_complete_run):
    import signal
    from test_interruption import _call_finalize, lifecycle

    built = build_complete_run(Path.cwd() / "completed", run_status=RunStatus.COMPLETED, keep_open=True)
    calls = []

    def run(task, **opts):
        calls.append(task.name)
        opts["_on_checked"](_plan(task.name))
        _call_finalize(built, cause=lifecycle._SignalInterrupted(signal.SIGTERM))

    result = _result("first")
    result.run_id = built["run_id"]
    monkeypatch.setattr(hl, "load", lambda path: hl.Task("denovo", name=path.stem))
    monkeypatch.setattr(hl.Task, "run", run)
    monkeypatch.setattr(hl, "open_run", lambda _: result)
    try:
        assert main(["run", "first.toml", "next.toml"]) == 130
    finally:
        built["store"].close()
    assert calls == ["first"] and _summary()["status"] == "INTERRUPTED"
    first, second = _summary()["tasks"]
    assert first["status"] == "COMPLETED" and first["report_path"] == str(result.report_path)
    assert "SIGTERM" in first["error"] and second["status"] == "NOT_STARTED"


def test_ordinary_error_after_commit_is_reported_and_batch_continues(monkeypatch):
    def run(task, **opts):
        if task.name == "second":
            return _result("second")
        error = Diagnostic(code=ErrorCode.EXECUTION, phase="runtime.execute", message="cleanup failed")
        receipt = Receipt(version=1, operation="run", run_id="id", request_id="request",
                          run_status=RunStatus.COMPLETED, request_status=RequestStatus.FAILED,
                          error=error, payload=None)
        raise hl.HallucinationLabError(error, receipt=receipt)

    monkeypatch.setattr(hl, "load", lambda path: hl.Task("denovo", name=path.stem))
    monkeypatch.setattr(hl.Task, "run", run)
    assert main(["run", "first.toml", "second.toml"]) == 1
    first, second = _summary()["tasks"]
    assert "cleanup failed" in first["error"] and second["status"] == "COMPLETED"
    assert _summary()["status"] == "COMPLETED_WITH_FAILURES"
