"""Exercise batch ownership and recovery with local, simulated task receipts."""
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from hallucination_lab import _batch
from hallucination_lab.contracts import ErrorCode, HallucinationLabError, RunStatus, SCHEMA_VERSION
from tests.m4_fixtures.configs import make_compact_single_state_config
from tests.unit.test_m4_repair_v12_storage import _build_complete_run


def _spec(**options):
    return {"tasks": [{"task_id": "one", "config": make_compact_single_state_config(), **options}]}


def _complete(request, **kwargs):
    target = Path(request.inputs["output_dir"])
    _build_complete_run(target, run_id=target.name)
    return SimpleNamespace(run_id=target.name, run_status=RunStatus.COMPLETED, payload={})


def _batch_call(root, spec=None, *, run=_complete, check=False, **options):
    args = dict(
        inputs={"output_dir": str(root), "resume_mode": "auto", **options},
        config=spec or {}, overrides={}, request_version=SCHEMA_VERSION,
    )
    if check:
        return _batch.check_batch_request(**args)
    _, summary = _batch.execute_batch(
        **args, adapter=object(), run_task_fn=run,
        resume_task_fn=run, reconstruct_resolved_config_fn=None,
    )
    return summary["tasks"][0]


def _files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_only_one_writer_and_read_only_preflight(tmp_path):
    root = tmp_path / "batch"
    _batch_call(root, _spec(), check=True)
    with pytest.raises(HallucinationLabError):
        _batch_call(root, _spec(loss_ref="missing"))
    assert not root.exists()

    def while_running(request, **kwargs):
        before = _files(root)
        _batch_call(root, check=True)
        with pytest.raises(HallucinationLabError) as error:
            _batch_call(root)
        assert error.value.diagnostic.code == ErrorCode.DESTINATION
        assert _files(root) == before
        return _complete(request)

    assert _batch_call(root, _spec(), run=while_running)["status"] == "COMPLETED"
    assert _batch_call(root)["skipped_completed"]


@pytest.mark.parametrize("mode", ["auto", "skip_completed"])
@pytest.mark.parametrize("damage", ["missing_sha", "wrong_id", "wrong_revision", "manifest", "pointer", "missing_run_id"])
def test_invalid_completion_rejected_without_writes(tmp_path, mode, damage):
    task = _batch_call(tmp_path, _spec())
    pointer = Path(task["active_run_dir"]) / "current.json"
    data = json.loads(pointer.read_text())
    if damage == "manifest":
        (pointer.parent / data["manifest_relpath"]).write_text("{}")
    elif damage == "pointer":
        pointer.unlink()
    elif damage == "missing_run_id":
        state = tmp_path / "batch_state.json"
        saved = json.loads(state.read_text())
        saved["tasks"][0]["run_id"] = None
        state.write_text(json.dumps(saved))
    else:
        if damage == "missing_sha":
            del data["manifest_sha256"]
        elif damage == "wrong_id":
            data["run_id"] = "foreign"
        else:
            data["revision"] += 1
        pointer.write_text(json.dumps(data))
    before = _files(tmp_path)
    with pytest.raises(HallucinationLabError) as error:
        _batch_call(tmp_path, resume_mode=mode)
    assert error.value.diagnostic.code == ErrorCode.INTEGRITY
    assert _files(tmp_path) == before


def test_saved_batch_root_binds_even_with_custom_task_directory(tmp_path, monkeypatch):
    root = tmp_path / "original"
    custom = tmp_path / "elsewhere"
    assert Path(_batch_call(root, _spec(output_dir=str(custom)))["active_run_dir"]).parent == custom
    assert _batch_call(root)["skipped_completed"]
    clone = tmp_path / "copy"
    shutil.copytree(root, clone)
    before = _files(tmp_path)
    monkeypatch.setattr(_batch, "load_run_state", lambda *args: pytest.fail("read original run"))
    for check in (True, False):
        with pytest.raises(HallucinationLabError) as error:
            _batch_call(clone, check=check)
        assert error.value.diagnostic.code == ErrorCode.DESTINATION
    assert _files(tmp_path) == before


@pytest.mark.parametrize("retry", [False, True])
def test_crash_during_unconfirmed_attempt_never_adopts_its_directory(tmp_path, retry):
    def fail(request, **kwargs):
        target = Path(request.inputs["output_dir"])
        target.mkdir()
        return SimpleNamespace(run_id="old", run_status=RunStatus.FAILED, payload={})

    if retry:
        assert _batch_call(tmp_path, _spec(), run=fail)["run_id"] == "old"
    state = tmp_path / "batch_state.json"
    live = {}

    def capture(request, **kwargs):
        live.update(json.loads(state.read_text()))
        task = live["tasks"][0]
        assert task["status"] == "RUNNING" and task["active_run_dir"] == request.inputs["output_dir"]
        assert task["run_id"] is None and task["resolved_config_digest"] is None
        return _complete(request)

    unconfirmed = _batch_call(tmp_path, None if retry else _spec(), run=capture, retry_failed=True)
    assert unconfirmed["status"] == "COMPLETED"
    orphan = Path(unconfirmed["active_run_dir"])
    before = _files(orphan)
    # Restore the on-disk state at abrupt exit. Older writers also left a stale ID here.
    if retry:
        live["tasks"][0]["run_id"] = "old"
    state.write_text(json.dumps(live))
    if retry:
        assert _batch_call(tmp_path)["status"] == "FAILED"
    result = _batch_call(tmp_path, retry_failed=True)
    assert result["status"] == "COMPLETED" and not result["skipped_completed"]
    assert Path(result["active_run_dir"]) != orphan and _files(orphan) == before
