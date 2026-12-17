"""Storage integrity, interrupt/control handling, and batch failure recovery tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

import hallucination_lab as hl
from hallucination_lab import Request, receipt_to_dict
from hallucination_lab.runtime import batch as _batch
from hallucination_lab.storage import store as storage_store
from hallucination_lab.contracts import ErrorCode, HallucinationLabError, RunStatus, SCHEMA_VERSION
from hallucination_lab.storage import JobStore, load_run_state, submit_control_request


def _snapshot_files(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_jobstore_exclusive_lock_and_readonly_status(build_complete_run, tmp_path: Path) -> None:
    # Exclusive lock prevents concurrent writers on the same run directory
    lock_dir = tmp_path / "locked_run"
    store = JobStore.create_exclusive(lock_dir, run_id="run_lock_001")
    try:
        with pytest.raises(HallucinationLabError) as exc_dup:
            JobStore.create_exclusive(lock_dir, run_id="run_lock_002")
        assert exc_dup.value.diagnostic.code == ErrorCode.DESTINATION
    finally:
        store.close()

    # Completed run loads cleanly read-only without mutating files
    run_dir = tmp_path / "done_run"
    build_complete_run(run_dir, run_id="run_done_001")
    before = _snapshot_files(run_dir)

    state = load_run_state(run_dir, verify_artifacts=True)
    assert state.manifest["run_status"] == RunStatus.COMPLETED.value
    rec = receipt_to_dict(hl.status(Request(operation="status", inputs={"run_dir": str(run_dir)})))
    assert rec["request_status"] == "DONE"
    assert rec["run_status"] == RunStatus.COMPLETED.value
    assert _snapshot_files(run_dir) == before


@pytest.mark.parametrize("tamper_kind", ["manifest_sha", "manifest_json", "commit_file"])
def test_tampered_run_artifacts_rejected_without_writes(
    build_complete_run,
    tmp_path: Path,
    tamper_kind: str,
) -> None:
    run_dir = tmp_path / f"tamper_{tamper_kind}"
    build_complete_run(run_dir, run_id=f"run_{tamper_kind}")
    ptr_path = run_dir / "current.json"
    ptr = json.loads(ptr_path.read_text(encoding="utf-8"))

    if tamper_kind == "manifest_sha":
        ptr["manifest_sha256"] = "0" * 64
        ptr_path.write_text(json.dumps(ptr), encoding="utf-8")
    elif tamper_kind == "manifest_json":
        (run_dir / ptr["manifest_relpath"]).write_text("{not-valid-json", encoding="utf-8")
    else:
        commit_path = run_dir / "commits" / "commit_000000.json"
        commit_path.write_text(commit_path.read_text(encoding="utf-8") + " ", encoding="utf-8")

    before = _snapshot_files(run_dir)
    with pytest.raises(HallucinationLabError) as exc_load:
        load_run_state(run_dir, verify_artifacts=True)
    assert exc_load.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as exc_status:
        hl.status(Request(operation="status", inputs={"run_dir": str(run_dir)}))
    assert exc_status.value.diagnostic.code == ErrorCode.INTEGRITY

    export_out = tmp_path / f"export_{tamper_kind}"
    with pytest.raises(HallucinationLabError) as exc_export:
        hl.export(
            Request(
                operation="export",
                inputs={"run_dir": str(run_dir), "output_dir": str(export_out), "format": "json"},
            )
        )
    assert exc_export.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not export_out.exists()
    assert _snapshot_files(run_dir) == before


def test_control_requests_on_completed_and_active_runs(build_complete_run, tmp_path: Path) -> None:
    # Terminal completed run remains intact on late checkpoint/stop requests
    done_dir = tmp_path / "terminal_run"
    build_complete_run(done_dir, run_id="run_terminal_001")
    stop_info = submit_control_request(done_dir, "stop")
    assert stop_info["already_terminal"] is True
    assert load_run_state(done_dir, verify_artifacts=True).manifest["run_status"] == RunStatus.COMPLETED.value

    # Active live running job accepts queued checkpoint and stop requests
    active_dir = tmp_path / "active_run"
    live_info = build_complete_run(active_dir, run_id="run_active_001", run_status=RunStatus.RUNNING, keep_open=True, resumable=True)
    try:
        ckpt = receipt_to_dict(hl.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(active_dir)})))
        stop = receipt_to_dict(hl.stop(Request(operation="stop", inputs={"run_dir": str(active_dir)})))
        assert ckpt["request_status"] == "ACCEPTED"
        assert stop["request_status"] == "ACCEPTED"
    finally:
        live_info["store"].close()

    # After owner closes without terminal publish (lost owner), checkpoint is rejected with CONTRACT
    with pytest.raises(HallucinationLabError) as exc_lost:
        hl.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(active_dir)}))
    assert exc_lost.value.diagnostic.code == ErrorCode.CONTRACT


def _batch_call(
    root: Path,
    spec: dict | None = None,
    *,
    run_fn,
    check: bool = False,
    **options,
):
    kwargs = dict(
        inputs={"output_dir": str(root), "resume_mode": "auto", **options},
        config=spec or {},
        overrides={},
        request_version=SCHEMA_VERSION,
    )
    if check:
        return _batch.check_batch_request(**kwargs)
    return _batch.execute_batch(
        **kwargs,
        adapter=object(),
        run_task_fn=run_fn,
        resume_task_fn=run_fn,
        reconstruct_resolved_config_fn=None,
    )


def test_batch_preflight_single_writer_and_skip_completed(
    make_compact_config,
    build_complete_run,
    tmp_path: Path,
) -> None:
    root = tmp_path / "batch_single"
    spec = {"tasks": [{"task_id": "t1", "config": make_compact_config()}]}

    def complete_task(request, **kwargs):
        target = Path(request.inputs["output_dir"])
        build_complete_run(target, run_id=target.name)
        return SimpleNamespace(run_id=target.name, run_status=RunStatus.COMPLETED, payload={})

    # Read-only preflight creates nothing; bad loss_ref fails before creating directory
    _batch_call(root, spec, run_fn=complete_task, check=True)
    with pytest.raises(HallucinationLabError):
        _batch_call(
            root,
            {"tasks": [{"task_id": "t1", "config": make_compact_config(), "loss_ref": "missing"}]},
            run_fn=complete_task,
            check=True,
        )
    assert not root.exists()

    # Concurrent writer rejected with DESTINATION without modifying files
    def while_running(request, **kwargs):
        before = _snapshot_files(root)
        _batch_call(root, run_fn=complete_task, check=True)
        with pytest.raises(HallucinationLabError) as exc_lock:
            _batch_call(root, run_fn=complete_task)
        assert exc_lock.value.diagnostic.code == ErrorCode.DESTINATION
        assert _snapshot_files(root) == before
        return complete_task(request)

    status1, summary1 = _batch_call(root, spec, run_fn=while_running)
    assert status1 == RunStatus.COMPLETED
    assert summary1["tasks"][0]["status"] == "COMPLETED"

    # Resume skips verified completed task without calling runner again
    status2, summary2 = _batch_call(
        root,
        run_fn=lambda *a, **kw: pytest.fail("completed task must not rerun"),
    )
    assert status2 == RunStatus.COMPLETED
    assert summary2["tasks"][0]["skipped_completed"] is True


def test_batch_partial_failure_continue_on_error_fail_fast_and_retry(
    make_compact_config,
    build_complete_run,
    tmp_path: Path,
) -> None:
    # 1. continue_on_error=True (default): failure in t1 still runs t2 -> FAILED + COMPLETED_WITH_FAILURES
    root_cont = tmp_path / "batch_continue"
    spec = {
        "tasks": [
            {"task_id": "t_fail", "config": make_compact_config(root_seed=1)},
            {"task_id": "t_ok", "config": make_compact_config(root_seed=2)},
        ]
    }
    seen_calls: list[str] = []

    def mixed_runner(request, **kwargs):
        target = Path(request.inputs["output_dir"])
        seen_calls.append(target.name)
        if "t_fail" in str(target):
            target.mkdir(parents=True, exist_ok=True)
            return SimpleNamespace(run_id=f"{target.name}_fail", run_status=RunStatus.FAILED, payload={})
        build_complete_run(target, run_id=target.name)
        return SimpleNamespace(run_id=target.name, run_status=RunStatus.COMPLETED, payload={})

    run_status, summary = _batch_call(root_cont, spec, run_fn=mixed_runner, continue_on_error=True)
    assert run_status == RunStatus.FAILED
    assert summary["batch_status"] == "COMPLETED_WITH_FAILURES"
    assert [t["status"] for t in summary["tasks"]] == ["FAILED", "COMPLETED"]
    assert len(seen_calls) == 2

    # Resume with retry_failed=True retries only t_fail and keeps t_ok skipped
    retried: list[str] = []

    def recover_runner(request, **kwargs):
        target = Path(request.inputs["output_dir"])
        retried.append(str(target))
        build_complete_run(target, run_id=f"{target.name}_ok")
        return SimpleNamespace(run_id=f"{target.name}_ok", run_status=RunStatus.COMPLETED, payload={})

    run_status_retry, summary_retry = _batch_call(
        root_cont,
        run_fn=recover_runner,
        resume_mode="auto",
        retry_failed=True,
    )
    assert run_status_retry == RunStatus.COMPLETED
    assert len(retried) == 1
    assert summary_retry["tasks"][0]["status"] == "COMPLETED"
    assert summary_retry["tasks"][1]["skipped_completed"] is True

    # 2. continue_on_error=False stops immediately after first failure
    root_stop = tmp_path / "batch_fail_fast"
    fast_calls: list[str] = []

    def fail_fast_runner(request, **kwargs):
        target = Path(request.inputs["output_dir"])
        fast_calls.append(str(target))
        target.mkdir(parents=True, exist_ok=True)
        raise RuntimeError("simulated task failure")

    with pytest.raises(HallucinationLabError) as exc_ff:
        _batch_call(root_stop, spec, run_fn=fail_fast_runner, continue_on_error=False)
    assert exc_ff.value.diagnostic.code == ErrorCode.EXECUTION
    assert len(fast_calls) == 1
    saved_ff = json.loads((root_stop / "batch_state.json").read_text(encoding="utf-8"))
    assert saved_ff["tasks"][0]["status"] == "FAILED"
    assert saved_ff["tasks"][1]["status"] == "PENDING"


@pytest.mark.parametrize("mode", ["auto", "skip_completed"])
@pytest.mark.parametrize("damage", ["missing_sha", "wrong_id", "wrong_revision", "manifest", "pointer", "missing_run_id"])
def test_batch_invalid_completion_rejected_without_writes(
    make_compact_config,
    build_complete_run,
    tmp_path: Path,
    mode: str,
    damage: str,
) -> None:
    root = tmp_path / f"batch_{mode}_{damage}"
    spec = {"tasks": [{"task_id": "one", "config": make_compact_config()}]}

    def complete_task(request, **kwargs):
        target = Path(request.inputs["output_dir"])
        build_complete_run(target, run_id=target.name)
        return SimpleNamespace(run_id=target.name, run_status=RunStatus.COMPLETED, payload={})

    _, summary = _batch_call(root, spec, run_fn=complete_task)
    task = summary["tasks"][0]
    pointer = Path(task["active_run_dir"]) / "current.json"
    data = json.loads(pointer.read_text(encoding="utf-8"))

    if damage == "manifest":
        (pointer.parent / data["manifest_relpath"]).write_text("{}", encoding="utf-8")
    elif damage == "pointer":
        pointer.unlink()
    elif damage == "missing_run_id":
        state_path = root / "batch_state.json"
        saved = json.loads(state_path.read_text(encoding="utf-8"))
        saved["tasks"][0]["run_id"] = None
        state_path.write_text(json.dumps(saved), encoding="utf-8")
    else:
        if damage == "missing_sha":
            del data["manifest_sha256"]
        elif damage == "wrong_id":
            data["run_id"] = "foreign"
        else:
            data["revision"] += 1
        pointer.write_text(json.dumps(data), encoding="utf-8")

    before = _snapshot_files(root)
    with pytest.raises(HallucinationLabError) as exc_int:
        _batch_call(root, run_fn=complete_task, resume_mode=mode)
    assert exc_int.value.diagnostic.code == ErrorCode.INTEGRITY
    assert _snapshot_files(root) == before


def test_batch_root_binding_and_unconfirmed_crash_isolation(
    make_compact_config,
    build_complete_run,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Relocated/copied batch directory rejected before touching original run
    root = tmp_path / "original"
    custom = tmp_path / "elsewhere"
    spec = {"tasks": [{"task_id": "one", "config": make_compact_config(), "output_dir": str(custom)}]}

    def complete_task(request, **kwargs):
        target = Path(request.inputs["output_dir"])
        build_complete_run(target, run_id=target.name)
        return SimpleNamespace(run_id=target.name, run_status=RunStatus.COMPLETED, payload={})

    _, summary = _batch_call(root, spec, run_fn=complete_task)
    assert Path(summary["tasks"][0]["active_run_dir"]).parent == custom
    clone = tmp_path / "copied_root"
    shutil.copytree(root, clone)
    before = _snapshot_files(tmp_path)
    with monkeypatch.context() as mp:
        mp.setattr(_batch, "load_run_state", lambda *a, **kw: pytest.fail("must not read original run"))
        for is_check in (True, False):
            with pytest.raises(HallucinationLabError) as exc_dest:
                _batch_call(clone, run_fn=complete_task, check=is_check)
            assert exc_dest.value.diagnostic.code == ErrorCode.DESTINATION
    assert _snapshot_files(tmp_path) == before

    # 2. Abrupt crash during an unconfirmed attempt never adopts that orphan directory on resume
    crash_root = tmp_path / "crash_root"
    crash_spec = {"tasks": [{"task_id": "one", "config": make_compact_config()}]}
    state_path = crash_root / "batch_state.json"
    live_snapshot: dict = {}

    def capture_in_flight(request, **kwargs):
        live_snapshot.update(json.loads(state_path.read_text(encoding="utf-8")))
        task_entry = live_snapshot["tasks"][0]
        assert task_entry["status"] == "RUNNING"
        assert task_entry["active_run_dir"] == request.inputs["output_dir"]
        assert task_entry["run_id"] is None
        return complete_task(request)

    _, first_summary = _batch_call(crash_root, crash_spec, run_fn=capture_in_flight)
    orphan = Path(first_summary["tasks"][0]["active_run_dir"])
    orphan_before = _snapshot_files(orphan)
    # Rewind batch_state.json to the in-flight unconfirmed state at abrupt exit
    state_path.write_text(json.dumps(live_snapshot), encoding="utf-8")
    _, recovered = _batch_call(crash_root, run_fn=complete_task, retry_failed=True)
    res_task = recovered["tasks"][0]
    assert res_task["status"] == "COMPLETED" and not res_task["skipped_completed"]
    assert Path(res_task["active_run_dir"]) != orphan
    assert _snapshot_files(orphan) == orphan_before


def test_pre_pointer_replace_fault_keeps_prior_confirmed_revision(
    build_complete_run,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An OSError before replacing current.json keeps rev 1 intact and lets a retry publish rev 2."""
    run_dir = tmp_path / "pre_replace_fault"
    info = build_complete_run(
        run_dir,
        run_id="run_pre_fault",
        seqs=("AC", "AD", "AE"),
        scores=(1.5, 0.4, 0.9),
        run_status=RunStatus.RUNNING,
        keep_open=True,
        resumable=True,
    )
    store: JobStore = info["store"]
    orig_replace = os.replace
    fired = False
    try:
        def fail_before_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
            nonlocal fired
            if Path(dst) == run_dir / "current.json" and not fired:
                fired = True
                raise OSError("simulated crash before current.json replace")
            orig_replace(src, dst)

        with monkeypatch.context() as mp:
            mp.setattr(os, "replace", fail_before_replace)
            with pytest.raises(HallucinationLabError) as exc:
                info["publish"](RunStatus.COMPLETED)
            assert exc.value.diagnostic.code == ErrorCode.DESTINATION

        assert fired is True
        assert not (run_dir / "revisions" / "manifest_r000002.json").exists()
        state = load_run_state(run_dir, verify_artifacts=True)
        assert state.revision == 1 and state.run_status == RunStatus.RUNNING
        assert state.manifest_sha256 == info["manifest_sha256"]
        synced = store.sync_committed_state_from_disk()
        assert synced is not None and synced.revision == 1 and synced.run_status == RunStatus.RUNNING

        rev2, _ = info["publish"](RunStatus.COMPLETED)
        assert rev2 == 2
    finally:
        store.close()

    status = receipt_to_dict(hl.status(Request(operation="status", inputs={"run_dir": str(run_dir)})))
    assert status["run_status"] == RunStatus.COMPLETED.value
    assert status["payload"]["revision"] == 2
    assert status["payload"]["best"]["commit_seq"] == 1


def test_post_pointer_replace_fault_preserves_committed_terminal(
    build_complete_run,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An OSError right after current.json flips to COMPLETED never loses or overwrites the terminal state."""
    run_dir = tmp_path / "post_replace_fault"
    info = build_complete_run(
        run_dir,
        run_id="run_post_fault",
        seqs=("AC", "AD", "AE"),
        scores=(1.5, 0.4, 0.9),
        run_status=RunStatus.RUNNING,
        keep_open=True,
        resumable=True,
    )
    store: JobStore = info["store"]
    orig_fsync_dir = storage_store._fsync_dir
    fired = False
    try:
        def fail_after_replace(directory: Path) -> None:
            nonlocal fired
            ptr = run_dir / "current.json"
            if directory == run_dir and ptr.exists() and not fired:
                doc = json.loads(ptr.read_text(encoding="utf-8"))
                if doc.get("run_status") == RunStatus.COMPLETED.value and int(doc.get("revision", 0)) == 2:
                    fired = True
                    raise OSError("simulated crash right after current.json replace")
            orig_fsync_dir(directory)

        with monkeypatch.context() as mp:
            mp.setattr(storage_store, "_fsync_dir", fail_after_replace)
            with pytest.raises(HallucinationLabError) as exc:
                info["publish"](RunStatus.COMPLETED)
            assert exc.value.diagnostic.code == ErrorCode.DESTINATION

        assert fired is True
        auth_state, auth_diag = store.inspect_authoritative_committed_state()
        assert auth_diag is None and auth_state is not None
        assert auth_state.revision == 2 and auth_state.run_status == RunStatus.COMPLETED

        with pytest.raises(HallucinationLabError):
            info["publish"](RunStatus.FAILED)
    finally:
        store.close()

    terminal_revs = [
        p.name
        for p in sorted((run_dir / "revisions").glob("manifest_r*.json"))
        if json.loads(p.read_text(encoding="utf-8")).get("is_terminal")
    ]
    assert terminal_revs == ["manifest_r000002.json"]

    recovered = load_run_state(run_dir, verify_artifacts=True)
    assert recovered.revision == 2 and recovered.run_status == RunStatus.COMPLETED
    status = receipt_to_dict(hl.status(Request(operation="status", inputs={"run_dir": str(run_dir)})))
    assert status["run_status"] == RunStatus.COMPLETED.value and status["payload"]["exportable"] is True
    assert status["payload"]["final"]["commit_seq"] == 2 and status["payload"]["best"]["commit_seq"] == 1

    export_out = tmp_path / "post_fault_export"
    exp = receipt_to_dict(
        hl.export(Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(export_out), "format": "json"}))
    )
    assert exp["request_status"] == "DONE"
    summary = json.loads((export_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_status"] == RunStatus.COMPLETED.value
    assert summary["final"]["commit_seq"] == 2 and summary["best"]["commit_seq"] == 1
