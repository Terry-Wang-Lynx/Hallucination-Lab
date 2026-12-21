"""The high-level CLI uses the Task API once per invocation, without a model."""

from pathlib import Path
from types import SimpleNamespace
import json
import tomllib

import pytest

import hallucination_lab as hl
from hallucination_lab.api.task import NoMatchingRun
from hallucination_lab.commands import main
from hallucination_lab.contracts import Diagnostic, ErrorCode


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


def test_batch_lock_does_not_accept_task_controls(tmp_path):
    from hallucination_lab.storage import owner

    with owner(tmp_path):
        for request in (hl.stop, hl.checkpoint):
            with pytest.raises(ValueError, match="current task directory"):
                request(tmp_path)
    assert not (tmp_path / ".stop").exists()


def test_explicit_resume_and_live_status(monkeypatch, capsys):
    Path("a.toml").write_text('task="denovo"')
    directory = Path("runs/a-1")

    def run(task, *, resume, backend, _on_checked, **kwargs):
        assert resume == directory and backend is None
        _on_checked(_plan("a-1", "skip"))
        return _result("a-1")

    monkeypatch.setattr(hl.Task, "run", run)
    assert main(["run", "a.toml", "--resume", str(directory)]) == 0
    directory = Path("runs/trial.toml")
    assert main(["run", "a.toml", "--resume", str(directory)]) == 0
    directory.mkdir(parents=True)
    assert main(["run", "--resume", str(directory), "a.toml"]) == 0
    out = capsys.readouterr().out
    assert "skip" in out and "runs/a-1/sequences.fasta" in out and "Best step 2" in out
    monkeypatch.setattr(hl, "open_run", lambda path: _result(path.name, "RUNNING"))
    assert main(["status", str(directory)]) == 0
    out = capsys.readouterr().out
    assert "RUNNING" in out and "4/8" in out


def test_batch_resume_skips_completed_continues_after_failures_and_keeps_prior_summary(monkeypatch, capsys):
    calls = []

    def run(task, *, resume, backend, _on_checked, **kwargs):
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


@pytest.mark.parametrize("cause", ["keyboard", "result"])
def test_batch_stops_at_interruption(monkeypatch, cause):
    def run(task, *, resume, backend, _on_checked, **kwargs):
        assert task.name == "first"
        _on_checked(_plan(task.name))
        if cause == "keyboard":
            raise KeyboardInterrupt
        return _result(task.name, "INTERRUPTED")

    monkeypatch.setattr(hl, "load", lambda path: hl.Task("denovo", name=path.stem))
    monkeypatch.setattr(hl.Task, "run", run)
    monkeypatch.setattr(hl, "open_run", lambda path: _result("first", "INTERRUPTED"))
    assert main(["run", "first.toml", "second.toml"]) == 130
    first, second = _summary()["tasks"]
    assert first["status"] == "INTERRUPTED" and second["status"] == "NOT_STARTED"


def test_ambiguous_batch_resume_does_not_start_tasks(monkeypatch):
    monkeypatch.setattr(hl, "load", lambda path: pytest.fail("unexpected task load"))
    assert main(["run", "a.toml", "./a.toml", "--resume"]) == 1
    assert main(["run", "a.toml", "b.toml", "--resume", "runs/a"]) == 1
    assert not Path("runs").exists()


@pytest.mark.parametrize("action, attempt", [("run", 1), ("resume", 2), ("restart", 2)])
def test_batch_status_only_shows_the_planned_attempt(monkeypatch, capsys, action, attempt):
    def run(task, *, resume, backend, _on_checked, **kwargs):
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
    metadata = Path("runs/first/summary.json")
    metadata.parent.mkdir(parents=True)
    live = _result("first", "INTERRUPTED")
    live.attempt = attempt - 1
    monkeypatch.setattr(hl, "open_run", lambda _: live)
    if attempt > 1:
        metadata.write_text(json.dumps({"attempt": attempt - 1}))
    assert main(["status", "runs/batch"]) == 0
    before = capsys.readouterr().out
    assert "CHECKED" in before and "INTERRUPTED" not in before and "Step" not in before
    metadata.write_text(json.dumps({"attempt": attempt}))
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


def test_ordinary_error_after_commit_is_reported_and_batch_continues(monkeypatch):
    def run(task, **opts):
        if task.name == "second":
            return _result("second")
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(hl, "load", lambda path: hl.Task("denovo", name=path.stem))
    monkeypatch.setattr(hl.Task, "run", run)
    assert main(["run", "first.toml", "second.toml"]) == 1
    first, second = _summary()["tasks"]
    assert "cleanup failed" in first["error"] and second["status"] == "COMPLETED"
    assert _summary()["status"] == "COMPLETED_WITH_FAILURES"


def _json_out(capsys):
    captured = capsys.readouterr()
    assert captured.err == ""
    parsed = json.loads(captured.out, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
    assert isinstance(parsed, dict)
    return parsed


def test_doctor_text_and_json(monkeypatch, capsys):
    ready = dict(status="Ready", native=True, cuda=False, weights_path=Path("af3.bin"), message="Native ready.")
    monkeypatch.setattr("hallucination_lab.environment.doctor", lambda *a: ready)
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "Ready" in out and "Native available" in out and "CUDA unavailable" in out and "af3.bin" in out
    assert main(["doctor", "--json"]) == 0
    data = _json_out(capsys)
    assert data == dict(status="Ready", native=True, cuda=False, weights_path="af3.bin", message="Native ready.")

    missing = dict(status="Missing", native=False, cuda=False, weights_path=None, message="Missing weights.")
    monkeypatch.setattr("hallucination_lab.environment.doctor", lambda *a: missing)
    assert main(["doctor"]) == 1
    capsys.readouterr()
    assert main(["doctor", "--json"]) == 1
    assert _json_out(capsys) == missing

    monkeypatch.setattr("hallucination_lab.environment.doctor", lambda *a: (_ for _ in ()).throw(RuntimeError("probe failed")))
    assert main(["doctor", "--json"]) == 1
    err = _json_out(capsys)["error"]
    assert err["type"] == "RuntimeError" and "probe failed" in err["message"]

    assert main(["doctor", "--json", "--unknown"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "unrecognized arguments" in captured.err


def test_check_json_ready_not_ready_and_errors(monkeypatch, capsys):
    from types import MappingProxyType

    path = Path("first.toml")
    path.write_text('task="denovo"\nname="first"\n')
    seen = []

    def check_ready(task, **opts):
        seen.append(opts)
        return dict(
            task=task.task, name=task.name, backend="native", action="run", ready=True,
            resumable=True, total_steps=8, attempt=1, resume_from_step=None,
            output_dir=Path("runs/first"), inputs=(Path("data.txt"),),
            execution_preview=MappingProxyType({"planned_backend": "jax", "num_msa": 2}),
            message="Native available.",
        )

    monkeypatch.setattr(hl.Task, "check", check_ready)
    assert main(["check", "--resume", str(path), "--json"]) == 0
    assert seen == [dict(backend=None, resume=True)]
    data = _json_out(capsys)
    assert data["file"] == str(path.resolve()) and data["ready"] is True and data["action"] == "run"
    assert data["output_dir"] == "runs/first" and data["inputs"] == ["data.txt"]
    assert data["execution_preview"] == {"planned_backend": "jax", "num_msa": 2}
    assert data["total_steps"] == 8 and data["attempt"] == 1 and data["resume_from_step"] is None

    monkeypatch.setattr(hl.Task, "check", lambda task, **opts: dict(_plan(task.name), ready=False, message="No GPU."))
    assert main(["check", str(path), "--json"]) == 0
    not_ready = _json_out(capsys)
    assert not_ready["ready"] is False and not_ready["message"] == "No GPU."
    assert main(["check", str(path)]) == 0
    text = capsys.readouterr().out
    assert "Task file" in text and "No GPU." in text

    diag = Diagnostic(code=ErrorCode.CONFIG, phase="config", field="length", message="bad length")
    monkeypatch.setattr(hl.Task, "check", lambda *a, **k: (_ for _ in ()).throw(hl.HallucinationLabError(diag)))
    assert main(["check", str(path), "--json"]) == 1
    err = _json_out(capsys)["error"]
    assert err["type"] == "HallucinationLabError" and err["code"] == "CONFIG" and err["field"] == "length"
    assert "bad length" in err["message"]

    for bad_argv in (["check", "--json"], ["run", str(path), "--json"], ["init", "--json"]):
        assert main(bad_argv) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err


def test_status_single_run_json_and_errors(monkeypatch, capsys):
    from hallucination_lab.results import RunResult, StepRecord

    best = StepRecord(2, 1.0, {"A": "ACDE"}, {"plddt": 0.9}, "minimize", False)
    final = StepRecord(4, 3.0, {"A": "FGHI"}, {"plddt": 0.8}, "minimize", False)
    full = RunResult(
        task="denovo", name="first", backend="cuda", status="STOPPED", run_id="id", total_steps=8,
        history=(best, final), opt_steps=({"source_step": 1, "opt_loss": 2.0, "opt_terms": {}},),
        final=final, best=best, actual_backend="mixed_cuda_and_jax_fallback",
        actual_implementation="balanced_jax", fallback_reason="unsupported_input",
        stopped_early=True, stop_reason="target_reached", error="post note", liveness="ended", attempt=2,
        report_path=Path("runs/first/report.md"), sequences_path=Path("runs/first/sequences.fasta"),
    )
    with monkeypatch.context() as mp:
        mp.setattr(hl, "open_run", lambda _: full)
        assert main(["status", "runs/first", "--json"]) == 0
        data = _json_out(capsys)
        assert data == {
            "status": "STOPPED", "attempt": 2, "liveness": "ended", "backend": "cuda",
            "actual_backend": "mixed_cuda_and_jax_fallback", "actual_implementation": "balanced_jax",
            "fallback_reason": "unsupported_input", "step": 4, "total_steps": 8,
            "final": {"step": 4, "score": 3.0}, "best": {"step": 2, "score": 1.0},
            "report_path": "runs/first/report.md", "sequences_path": "runs/first/sequences.fasta",
            "stop_reason": "target_reached", "error": "post note",
        }
        assert not ({"history", "opt_steps", "sequences"} & data.keys())

        assert main(["status", "runs/first"]) == 0
        captured = capsys.readouterr()
        assert "STOPPED" in captured.out and "Liveness ended" in captured.out and "Stopped target_reached" in captured.out
        assert "Error post note" in captured.err

        empty = SimpleNamespace(status="RUNNING", liveness="alive", backend="native", step=0, total_steps=8,
                                final=None, best=None, report_path=None, sequences_path=None,
                                stop_reason=None, error=None)
        mp.setattr(hl, "open_run", lambda _: empty)
        assert main(["status", "runs/empty", "--json"]) == 0
        empty_data = _json_out(capsys)
        assert empty_data["liveness"] == "alive" and empty_data["final"] is None and empty_data["best"] is None
        assert empty_data["report_path"] is None and empty_data["sequences_path"] is None

    assert main(["status", "runs/missing", "--json"]) == 1
    assert _json_out(capsys)["error"]["type"] == "FileNotFoundError"

    engine_dir = Path("engine_batch")
    engine_dir.mkdir()
    engine_file = engine_dir / "batch_summary.json"
    original = json.dumps({"batch_status": "COMPLETED", "tasks": []})
    engine_file.write_text(original)
    assert main(["status", str(engine_dir), "--json"]) == 1
    err = _json_out(capsys)["error"]
    assert err["type"] == "ValueError" and "Invalid batch summary" in err["message"]
    assert engine_file.read_text() == original

    assert main(["status", "--json"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err


def test_status_batch_liveness_live_old_summary_and_json(monkeypatch, capsys):
    done = _result("done")
    done.liveness = "ended"
    monkeypatch.setattr(hl, "load", lambda path: hl.Task("denovo", name=path.stem))
    monkeypatch.setattr(hl.Task, "run", lambda task, **opts: (opts["_on_checked"](dict(_plan(task.name), attempt=1)), done)[1])
    assert main(["run", "done.toml", "other.toml"]) == 0
    capsys.readouterr()
    assert _summary()["tasks"][0]["liveness"] == "ended"
    assert main(["status", "runs/batch"]) == 0
    assert "Liveness ended" in capsys.readouterr().out

    batch_dir = Path("runs/live_batch")
    batch_dir.mkdir(parents=True)
    summary_path = batch_dir / "batch_summary.json"
    payload = {
        "status": "RUNNING",
        "tasks": [
            {"file": "done.toml", "status": "COMPLETED", "liveness": "ended", "backend": "native", "step": 4, "total_steps": 8, "output_dir": "runs/done"},
            {"file": "active.toml", "status": "CHECKED", "backend": "cuda", "total_steps": 8, "output_dir": "runs/active", "attempt": 2},
            {"file": "bad.toml", "status": "FAILED", "error": "missing input"},
            {"file": "later.toml", "status": "NOT_STARTED"},
        ],
    }
    raw = json.dumps(payload)
    summary_path.write_text(raw)
    metadata = Path("runs/active/summary.json")
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps({"attempt": 1}))
    live = _result("active", "INTERRUPTED")
    live.attempt, live.liveness = 1, "ended"
    monkeypatch.setattr(hl, "open_run", lambda _: live)

    assert main(["status", str(batch_dir), "--json"]) == 0
    before = _json_out(capsys)
    assert before["status"] == "RUNNING" and before["liveness"] == "dead"
    assert [(t["status"], t["liveness"]) for t in before["tasks"]] == [
        ("COMPLETED", "ended"), ("CHECKED", None), ("FAILED", None), ("NOT_STARTED", None),
    ]
    assert main(["status", str(batch_dir)]) == 0
    before_text = capsys.readouterr().out
    assert "Liveness ended" in before_text and "CHECKED" in before_text and "INTERRUPTED" not in before_text

    metadata.write_text(json.dumps({"attempt": 2}))
    live.attempt, live.status, live.liveness = 2, "RUNNING", "alive"
    live.backend, live.actual_backend = "cuda", "hl_cuda_r10"
    assert main(["status", str(batch_dir), "--json"]) == 0
    running = _json_out(capsys)
    active = running["tasks"][1]
    assert active["status"] == "RUNNING" and active["liveness"] == "alive"
    assert active["step"] == 4 and active["actual_backend"] == "hl_cuda_r10"
    assert main(["status", str(batch_dir)]) == 0
    running_text = capsys.readouterr().out
    assert "active.toml RUNNING Step 4/8 Liveness alive" in running_text

    live.liveness = "lost"
    assert main(["status", str(batch_dir), "--json"]) == 0
    assert _json_out(capsys)["tasks"][1]["liveness"] == "lost"
    assert main(["status", str(batch_dir)]) == 0
    assert "Liveness lost" in capsys.readouterr().out
    assert summary_path.read_text() == raw

    old_dir = Path("runs/old_batch")
    old_dir.mkdir(parents=True)
    old_path = old_dir / "batch_summary.json"
    old_raw = json.dumps({
        "status": "COMPLETED_WITH_FAILURES",
        "tasks": [
            {"file": "a.toml", "status": "COMPLETED", "step": 4, "total_steps": 8, "output_dir": "runs/a"},
            {"file": "b.toml", "status": "FAILED", "error": "boom"},
            {"file": "c.toml", "status": "NOT_STARTED"},
            {"file": "d.toml", "status": "CHECKED", "output_dir": "runs/d"},
        ],
    })
    old_path.write_text(old_raw)
    assert main(["status", str(old_dir), "--json"]) == 0
    old_data = _json_out(capsys)
    assert old_data["status"] == "COMPLETED_WITH_FAILURES"
    assert [t["liveness"] for t in old_data["tasks"]] == [None, None, None, None]
    assert main(["status", str(old_dir)]) == 0
    assert "Liveness" not in capsys.readouterr().out
    assert old_path.read_text() == old_raw


def test_signal_after_completion_halts_batch_without_losing_result(monkeypatch):
    def run(task, **options):
        assert task.name == "first"
        options["_on_checked"](dict(_plan("first"), attempt=1))
        folder = Path("runs/first")
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps(dict(status="COMPLETED", attempt=1, step=8)))
        raise KeyboardInterrupt

    monkeypatch.setattr(hl, "load", lambda path: hl.Task("denovo", name=path.stem))
    monkeypatch.setattr(hl.Task, "run", run)
    assert main(["run", "first.toml", "next.toml"]) == 130
    assert _summary()["status"] == "INTERRUPTED"
    assert [row["status"] for row in _summary()["tasks"]] == ["COMPLETED", "NOT_STARTED"]
