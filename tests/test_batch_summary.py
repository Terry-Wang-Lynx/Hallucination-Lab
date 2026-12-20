"""Batch report accounting from synthetic task records."""

from pathlib import Path

from hallucination_lab.runtime.batch import _build_batch_summary, _reconcile_resume_state


def _summary(tasks, executed, *, aborted=False):
    return _build_batch_summary(
        batch_id="test",
        batch_dir=Path("."),
        manifest={"queue_digest": "test"},
        state={"tasks": tasks},
        batch_wall_seconds=60.0,
        runtime_stats={},
        executed_task_ids=executed,
        interrupted=False,
        aborted_early=aborted,
    )


def test_skipped_previous_resume_is_not_a_new_resume():
    skipped = {
        "task_id": "old", "status": "COMPLETED", "skipped_completed": True,
        "resumed_from_snapshot_id": "s1", "attempts": [{"mode": "resume"}],
    }
    report = _summary([skipped], set())
    assert report["counts"]["resumed_tasks"] == 0
    assert report["counts"]["skipped_completed_tasks"] == 1
    assert report["timing"]["task_wall_p50_seconds"] is None


def test_failed_resume_counts_as_a_resume_and_only_contributes_to_active_time():
    tasks = [
        {"task_id": "a", "status": "FAILED", "wall_seconds": 5.0,
         "attempts": [{"mode": "resume", "resumed_from_snapshot_id": "s1"}]},
        {"task_id": "b", "status": "COMPLETED", "wall_seconds": 4.0},
        {"task_id": "c", "status": "COMPLETED", "wall_seconds": 2.0},
    ]
    report = _summary(tasks, {"a", "b", "c"})
    assert report["counts"]["resumed_tasks"] == 1
    assert report["batch_status"] == "COMPLETED_WITH_FAILURES"
    timing = report["timing"]
    assert timing["gpu_active_seconds"] == 11.0
    assert timing["throughput_newly_completed_tasks_per_hour"] == 120.0
    assert timing["task_wall_p50_seconds"] == 3.0
    assert timing["task_wall_p95_seconds"] == 3.9


def test_fail_fast_takes_precedence_over_a_previous_interruption():
    tasks = [
        {"task_id": "first", "status": "FAILED"},
        {"task_id": "later", "status": "INTERRUPTED", "wall_seconds": 90.0},
    ]
    report = _summary(tasks, {"first"}, aborted=True)
    assert report["batch_status"] == "FAILED"
    assert report["counts"]["interrupted_tasks"] == 1
    assert report["timing"]["gpu_active_seconds"] == 0.0


def test_fail_fast_does_not_count_a_previous_skip(monkeypatch):
    # The completed record is synthetic. No run directory is needed.
    monkeypatch.setattr("hallucination_lab.runtime.batch._inspect_tracked_run", lambda task: {})
    first = {"task_id": "first", "task_dir": "a", "task_identity_digest": "a"}
    later = {"task_id": "later", "task_dir": "b", "task_identity_digest": "b"}
    manifest = {"tasks": [first, later]}
    previous = {
        "tasks": [
            {**first, "status": "FAILED", "attempts": [{"mode": "run", "status": "FAILED"}]},
            {
                **later,
                "status": "COMPLETED",
                "skipped_completed": True,
                "attempts": [{"mode": "run", "status": "COMPLETED"}],
            },
        ]
    }
    state = _reconcile_resume_state(manifest=manifest, existing_state=previous)
    report = _summary(state["tasks"], {"first"}, aborted=True)
    assert report["counts"]["skipped_completed_tasks"] == 0
    assert report["counts"]["completed_tasks"] == 1
    assert report["tasks"][1]["skipped_completed"] is False
    assert previous["tasks"][1]["skipped_completed"] is True
