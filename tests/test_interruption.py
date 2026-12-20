"""Runtime fault settlement and read-only resume entry validation tests (no model/GPU)."""

from __future__ import annotations

from pathlib import Path
import signal

import pytest

import hallucination_lab as hl
from hallucination_lab import Request
from hallucination_lab.runtime import lifecycle
from hallucination_lab.contracts import (
    Diagnostic, ErrorCode, HallucinationLabError, RequestStatus, RunStatus, SCHEMA_VERSION,
)
from hallucination_lab.engine.alphabet import AF3_ALPHABET_DIGEST
from hallucination_lab.results import ResultTracker
from hallucination_lab.storage import load_run_state, submit_control_request


def _call_finalize(built: dict, *, cause: BaseException, resumable: bool = False) -> None:
    manifest = load_run_state(built["run_dir"]).manifest
    tracker = ResultTracker(built["proto"], alphabet_digest=AF3_ALPHABET_DIGEST, expected_state_ids=("state_0",))
    diag = Diagnostic(
        code=ErrorCode.EXECUTION, phase="runtime.signal", field="signal",
        impact="Job was abnormally interrupted before reaching a clean terminal state.",
        message=f"Job interrupted by {getattr(cause, 'sig_name', type(cause).__name__)}.",
        related_ids={"run_id": built["run_id"]},
    )
    lifecycle._finalize_execution_exception(
        operation="run", store=built["store"], run_id=built["run_id"],
        target_abnormal_status=RunStatus.INTERRUPTED, diagnostic=diag, cause=cause,
        config_digest=manifest["config_digest"], input_digest=manifest["input_digest"],
        eval_protocol_digest=manifest["eval_protocol_digest"],
        provenance={"source": "synthetic_interruption_test"},
        resumable=resumable, non_resumable_reasons=() if resumable else ("no_snapshots",),
        parent_ref=None, tracker=tracker, num_opt_steps=int(manifest["num_opt_steps"]),
        t0_wall=0.0, planned_total_steps=max(0, len(built["evals"]) - 1),
    )


def test_finalize_exception_preserves_committed_completed_result(build_complete_run, tmp_path: Path) -> None:
    built = build_complete_run(tmp_path / "completed_run", run_status=RunStatus.COMPLETED, keep_open=True)
    try:
        with pytest.raises(HallucinationLabError) as exc_info:
            _call_finalize(built, cause=lifecycle._SignalInterrupted(signal.SIGTERM))
    finally:
        built["store"].close()

    assert exc_info.value.receipt is not None and exc_info.value.receipt.run_status == RunStatus.COMPLETED
    assert exc_info.value.diagnostic.related_ids["committed_revision"] == str(built["revision"])
    state = load_run_state(built["run_dir"])
    assert state.run_status == RunStatus.COMPLETED and state.revision == built["revision"]
    assert state.manifest_sha256 == built["manifest_sha256"] and state.manifest["exportable"] is True
    assert state.manifest["final_result"]["available"] is True and state.manifest["best_result"]["available"] is True


def test_finalize_exception_reconciles_staged_artifacts_and_settles_controls(
    build_complete_run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = build_complete_run(tmp_path / "running_run", run_status=RunStatus.RUNNING, keep_open=True, resumable=True)
    try:
        cp_rec = submit_control_request(built["run_dir"], kind="checkpoint")
        assert cp_rec["control_status"] == RequestStatus.ACCEPTED
        built["store"].write_opt_step(
            2,
            {
                "version": SCHEMA_VERSION, "source_step": 2, "commit_seq": 3, "opt_loss": 0.5,
                "opt_terms": {"loss": 0.5}, "phase_id": "p0", "seq_rep_mode": "logits",
                "atomic_feature_mode": "dynamic_argmax", "recycle_count": 0,
            },
        )
        # Secondary publish failure must report honestly and leave the last committed RUNNING revision intact.
        with monkeypatch.context() as mp:
            mp.setattr(built["store"], "publish_revision", lambda **_: (_ for _ in ()).throw(OSError("disk full")))
            with pytest.raises(HallucinationLabError) as sec_exc:
                _call_finalize(built, cause=lifecycle._SignalInterrupted(signal.SIGINT), resumable=True)
        assert sec_exc.value.receipt is not None and sec_exc.value.receipt.run_status == RunStatus.RUNNING
        assert sec_exc.value.diagnostic.related_ids["terminal_publish_confirmed"] == "false"
        assert load_run_state(built["run_dir"]).revision == built["revision"]

        # Normal abnormal settlement reconciles staged opt_step and settles pending control requests.
        with pytest.raises(HallucinationLabError) as exc_info:
            _call_finalize(built, cause=lifecycle._SignalInterrupted(signal.SIGINT), resumable=True)
    finally:
        built["store"].close()

    assert exc_info.value.receipt is not None and exc_info.value.receipt.run_status == RunStatus.INTERRUPTED
    state = load_run_state(built["run_dir"])
    assert state.run_status == RunStatus.INTERRUPTED and state.revision == built["revision"] + 1
    assert state.manifest["exportable"] is False
    assert state.manifest["final_result"] is None and state.manifest["best_result"] is None
    assert state.manifest["num_commits"] == 3 and state.manifest["num_opt_steps"] == 2
    settled = {r["request_id"]: r for r in state.manifest["control_requests"]}
    assert settled[cp_rec["control_request_id"]]["status"] == RequestStatus.FAILED.value
    assert settled[cp_rec["control_request_id"]]["reason"] == "run_interrupted_before_control"


def test_resume_entry_validation_rejects_bad_inputs_readonly(build_complete_run, tmp_path: Path) -> None:
    parent = build_complete_run(tmp_path / "parent_no_snaps", run_status=RunStatus.COMPLETED)
    missing_out = tmp_path / "resume_out_missing"
    for inputs, expected_code in (
        ({"run_dir": str(parent["run_dir"]), "snapshot_id": "snap_000001"}, ErrorCode.USAGE),
        ({"run_dir": str(parent["run_dir"]), "output_dir": str(missing_out)}, ErrorCode.USAGE),
        ({"run_dir": str(parent["run_dir"]), "snapshot_ref": str(parent["run_dir"]), "output_dir": str(missing_out)}, ErrorCode.USAGE),
        ({"run_dir": str(tmp_path / "nonexistent"), "snapshot_id": "snap_000001", "output_dir": str(missing_out)}, ErrorCode.READ),
        ({"run_dir": str(parent["run_dir"]), "snapshot_id": "snap_000001", "output_dir": str(missing_out)}, ErrorCode.READ),
    ):
        with pytest.raises(HallucinationLabError) as exc_info:
            hl.resume(Request(version=SCHEMA_VERSION, operation="resume", inputs=inputs))
        assert exc_info.value.diagnostic.code == expected_code
        assert exc_info.value.receipt is not None and exc_info.value.receipt.request_status == RequestStatus.FAILED
        assert not missing_out.exists()
