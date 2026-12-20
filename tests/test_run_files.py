"""The public run files use exactly the records confirmed by JobStore."""

from dataclasses import asdict, replace
import json
import tomllib
from types import SimpleNamespace

import pytest

import conftest
from hallucination_lab.config import resolve_config
from hallucination_lab.contracts import HallucinationLabError, RunStatus, thaw_json_value
from hallucination_lab.results.run import finish_run, memory_result, open_run
from hallucination_lab.results.tracker import ResultTracker
from hallucination_lab.storage import JobStore, atomic_write_json, load_run_state, result_to_dict


TASK = dict(task="test", name="sample", backend="native")


def _attempt(root, number):
    directory = root / ".internal" / f"{number:06d}"
    directory.parent.mkdir(exist_ok=True)
    atomic_write_json(directory.parent / "task.json", dict(**TASK, attempt=number, run_id=f"id{number}"))
    return directory


def _publish(root, internal):
    config = {"model": {"label": 'test "quoted"', "unused": None}, "run": {"root_seed": 0}}
    return finish_run(root, **TASK, internal_dir=internal, config=config)


@pytest.mark.parametrize("direction, scores", [
    ("minimize", (1, 1, 3)),
    ("maximize", (3, 3, 1)),
])
def test_files_and_memory_share_whole_records_and_break_ties_early(
    tmp_path, build_complete_run, monkeypatch, direction, scores,
):
    original = conftest.make_candidate

    def two_chains(seq, state_ids):
        candidate = original(seq, state_ids)
        return replace(
            candidate, seq_digest="",
            state_chain_seqs={sid: {"A": seq, "B": seq[::-1]} for sid in state_ids},
        )

    monkeypatch.setattr(conftest, "make_candidate", two_chains)
    internal = _attempt(tmp_path, 1)
    run = build_complete_run(internal, run_id="id1", direction=direction, scores=scores)
    saved = _publish(tmp_path, internal)
    assert open_run(tmp_path) == saved
    assert saved.step == saved.total_steps == 2
    assert saved.final == saved.history[2] and saved.final.sequences == {"A": "AE", "B": "EA"}
    assert saved.best == saved.history[0] and saved.best.sequences == {"A": "AC", "B": "CA"}
    assert saved.final.direction == direction

    summary = json.loads(saved.summary_path.read_text())
    history = json.loads(saved.history_path.read_text())
    assert history["history"] == [asdict(record) for record in saved.history]
    assert history["opt_steps"] == list(saved.opt_steps)
    assert len(history["opt_steps"]) == saved.step
    assert summary["input_checksums"]["problem"] == load_run_state(internal).manifest["input_digest"]
    assert summary["final"] == history["history"][2]
    assert summary["best"] == history["history"][0]
    assert tomllib.loads(saved.config_path.read_text())["model"] == {"label": 'test "quoted"'}
    fasta = saved.sequences_path.read_text().splitlines()
    assert fasta[1::2] == ["AE", "EA", "AC", "CA"]
    report = saved.report_path.read_text()
    for role, record in (("Final", saved.final), ("Best", saved.best)):
        assert f"## {role}\n\nStep {record.step} · Score {record.score}" in report
        for chain, seq in record.sequences.items():
            identifier = f"{role.lower()}_{chain}"
            assert identifier in report
            assert f">{identifier} step={record.step} score={record.score}\n{seq}" in "\n".join(fasta)

    # The memory engine supplies ranked evaluations and host-side observations.
    source = SimpleNamespace(
        run_id="memory", run_status=RunStatus.COMPLETED, commit_history=run["evals"],
        final_eval=run["evals"][-1], best_eval=run["evals"][0], best_result=SimpleNamespace(available=True),
        engine_result=SimpleNamespace(
            final_loop_state=SimpleNamespace(schedule_state=SimpleNamespace(total_steps=2)), stop_reason=None,
        ),
        opt_history=[SimpleNamespace(**s) for s in saved.opt_steps],
        receipt=SimpleNamespace(payload={"execution": {}}),
    )
    memory = memory_result(source, **TASK)
    assert memory.history == saved.history and memory.opt_steps == saved.opt_steps
    assert (memory.final, memory.best) == (saved.final, saved.best)
    assert memory.report_path is None and memory.run_dir is None


def test_open_run_reads_live_commits_and_ignores_a_previous_attempt(tmp_path, build_complete_run):
    original = _attempt(tmp_path, 1)
    build_complete_run(original, run_id="id1", run_status=RunStatus.INTERRUPTED, scores=(3, 1, 2))
    partial = _publish(tmp_path, original)
    assert partial.status == "INTERRUPTED" and partial.step == 2
    assert partial.final.step == 2 and partial.best.step == 1
    assert open_run(tmp_path) == partial

    current = _attempt(tmp_path, 2)
    run = build_complete_run(current, run_id="id2", run_status=RunStatus.RUNNING, keep_open=True)
    try:
        live = open_run(tmp_path)
        assert live.status == "RUNNING" and live.liveness == "alive"
        assert live.step == 2 and live.best.step == 1 and live.report_path is None
        run["publish"](RunStatus.COMPLETED)
    finally:
        run["store"].close()
    assert open_run(tmp_path).report_path is None
    completed = _publish(tmp_path, current)
    assert completed.status == "COMPLETED" and completed.attempt == 2
    assert completed == open_run(tmp_path)
    (current / "commits/commit_000001.json").write_text("{}")
    with pytest.raises(HallucinationLabError, match="SHA-256"):
        open_run(tmp_path)


@pytest.mark.parametrize("status", [RunStatus.STOPPED, RunStatus.FAILED])
def test_early_termination_shows_only_confirmed_evaluations(tmp_path, build_complete_run, status):
    full = build_complete_run(tmp_path / "source")
    source = load_run_state(full["run_dir"])
    internal = _attempt(tmp_path, 1)
    store = JobStore.create_exclusive(internal, run_id="id1")
    try:
        for path in source.manifest["artifacts"]["static_files"]:
            store.write_static_json(path, json.loads((source.run_dir / path).read_text()))
        initial = replace(full["evals"][0], distogram_refs={})
        tracker = ResultTracker(full["proto"], alphabet_digest=initial.candidate.alphabet_digest)
        stopped = status == RunStatus.STOPPED
        if stopped:
            store.write_commit(initial, distogram_file_refs={})
            tracker.record_commit(initial)
        final, best, _ = tracker.build_results(status)
        store.publish_revision(
            run_status=status, config_digest=source.manifest["config_digest"],
            input_digest=source.manifest["input_digest"],
            eval_protocol_digest=full["proto"].eval_protocol_digest,
            provenance=source.manifest["provenance"], resumable=False, non_resumable_reasons=["test"],
            latest_commit_seq=0 if stopped else None, num_commits=int(stopped),
            final_result=result_to_dict(final) if stopped else None,
            best_result=result_to_dict(best) if stopped else None,
            exportable=stopped, stopped_early=stopped, planned_total_steps=2,
        )
    finally:
        store.close()
    run = _publish(tmp_path, internal)
    assert run == open_run(tmp_path)
    assert run.status == status.value and run.step == 0 and run.total_steps == 2
    if stopped:
        assert run.stopped_early and len(run.history) == 1
        assert run.final == run.best == run.history[0]
    else:
        assert run.history == () and run.final is run.best is None
        assert run.sequences_path.read_text() == ""
        assert "No evaluations" in run.report_path.read_text()


def test_resolved_toml_round_trips_with_engine_defaults(tmp_path, build_complete_run):
    internal = _attempt(tmp_path, 1)
    build_complete_run(internal, run_id="id1")
    source = resolve_config(config=conftest.make_compact_config_dict(), base_dir=tmp_path)
    saved = finish_run(
        tmp_path, **TASK, internal_dir=internal, config=thaw_json_value(source.effective),
    )
    data = tomllib.loads(saved.config_path.read_text())
    assert {k: data.pop(k) for k in TASK} == TASK
    assert resolve_config(config=data, base_dir=saved.config_path.parent).config_digest == source.config_digest


def test_report_discloses_fallback_in_status_line(tmp_path, build_complete_run):
    from hallucination_lab.results.run import _report, _summary

    internal = _attempt(tmp_path, 1)
    build_complete_run(internal, run_id="id1")
    result = replace(_publish(tmp_path, internal), backend="cuda", actual_backend="jax_fallback",
                     actual_implementation="balanced_jax", fallback_reason="cuda_unavailable")
    line = _report(result)[0].splitlines()[2]
    assert "Actual backend jax_fallback" in line and "Planned backend cuda" in line
    assert "balanced_jax" in line and "cuda_unavailable" in line
    summary = _summary(result)
    assert summary["backend"] == "cuda" and summary["actual_backend"] == "jax_fallback"
