"""Targeted M4 v7 contracts & storage repair unit tests.

100% self-contained CPU-only tests with zero external archive dependencies.
Covers:
- Shared committed-manifest semantic invariant (validate_committed_manifest_semantics)
  across read (load_run_state), control (submit_control_request), and write (JobStore.publish_revision).
  Rejects incomplete/forged COMPLETED manifests independent of exportable=false, while preserving
  legitimate 0-commit RUNNING, STOPPED, FAILED, and INTERRUPTED manifests.
- Shared deep canonical finite JSON helpers (to_canonical_json_value,
  validate_canonical_json_mapping) supporting nested MappingProxyType/tuple without mutating
  immutable metadata, rejecting non-finite/cyclic/non-str-key/unsupported payloads with safe
  static messages, while keeping general freeze_json_value backward-compatible.
- Strict typing in OptimizerMetadata, LossMetadata, ExtensionIdentity, EvalProtocol,
  ControlRequestRecord (rejecting bool state_version/version/recycle_count/commit_seq, blank
  restore_compatibility, __main__ cross-process locators), plus canonical_typed_json_equal
  separating bool strictly from numeric int/float at all nesting depths.
- Zero eager NumPy/JAX/ml_dtypes/AF3 imports.
"""

from __future__ import annotations

from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from types import MappingProxyType
from typing import Any

import pytest

from hallucination_lab.contracts import (
    CandidateEval,
    ControlRequestRecord,
    DiffDeclaration,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    ExtensionIdentity,
    HallucinationLabError,
    PrecisionPolicy,
    Receipt,
    RequestStatus,
    Result,
    RunStatus,
    SCHEMA_VERSION,
    canonical_typed_json_equal,
    freeze_json_value,
    to_canonical_json_value,
    validate_canonical_json_mapping,
    validate_committed_manifest_semantics,
    LossMetadata,
    OptimizerMetadata,
)
from hallucination_lab.storage import (
    JobStore,
    eval_protocol_to_dict,
    load_run_state,
    result_to_dict,
    submit_control_request,
)

SOURCE_ROOT = Path(__file__).resolve().parents[2]
_ALPHA_DIGEST = "a" * 64


def _tree_snapshot(root: Path) -> dict[str, tuple[str, str | None]]:
    snap: dict[str, tuple[str, str | None]] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            snap[rel] = ("symlink", os.readlink(p))
        elif p.is_dir():
            snap[rel] = ("dir", None)
        else:
            snap[rel] = ("file", hashlib.sha256(p.read_bytes()).hexdigest())
    return snap


def _chmod_tree_readonly(root: Path) -> None:
    for p in sorted(root.rglob("*"), reverse=True):
        if not p.is_symlink():
            p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    root.chmod(root.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _chmod_tree_writable(root: Path) -> None:
    if not root.exists():
        return
    root.chmod(root.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
    for p in sorted(root.rglob("*")):
        if not p.is_symlink():
            add_bits = stat.S_IWUSR | (stat.S_IXUSR if p.is_dir() else 0)
            p.chmod(p.stat().st_mode | add_bits)


def _write_raw_manifest_and_pointer(run_dir: Path, manifest: dict[str, Any]) -> None:
    rev = int(manifest.get("revision", 1))
    rel = f"revisions/manifest_r{rev:06d}.json"
    (run_dir / "revisions").mkdir(parents=True, exist_ok=True)
    m_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    (run_dir / rel).write_bytes(m_bytes)
    ptr = {
        "version": SCHEMA_VERSION,
        "run_id": manifest.get("run_id", "r"),
        "revision": rev,
        "run_status": manifest.get("run_status", "COMPLETED"),
        "manifest_relpath": rel,
        "manifest_sha256": hashlib.sha256(m_bytes).hexdigest(),
    }
    (run_dir / "current.json").write_bytes(
        json.dumps(ptr, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    )



def _v8_write_valid_static_configs(
    store: Any,
    proto: Any,
    *,
    total_steps: int = 1,
    state_ids: tuple[str, ...] = ("s0",),
    design_vars: Mapping[str, int] | None = None,
    extra_problem_spec: Mapping[str, Any] | None = None,
) -> str:
    """Write schema-valid v8 static config artifacts and return canonical config_digest."""
    from hallucination_lab.contracts import SCHEMA_VERSION as _SV, sha256_canonical_json as _sha_canon
    from hallucination_lab.storage import eval_protocol_to_dict as _ep_to_dict

    sched_cfg: dict[str, Any] = {
        "kind": "constant",
        "total_steps": int(total_steps),
        "mode": "logits" if total_steps > 0 else "hard",
        "alpha": 1.0,
        "temperature": 1.0,
        "soft_weight": 0.0,
        "hard_weight": 0.0 if total_steps > 0 else 1.0,
        "atomic_feature_mode": "dynamic_argmax",
        "recycle_count": 0,
    }
    effective: dict[str, Any] = {"version": _SV, "schedule": sched_cfg}
    cfg_dig = _sha_canon(effective)
    prob_doc: dict[str, Any] = {
        "version": _SV,
        "aa_alphabet": list("ARNDCQEGHILKMFPSTWYV"),
        "root_seed": 0,
        "init_mode": "sequence",
        "design_vars": dict(design_vars) if design_vars is not None else {"v0": 2},
        "states": [{"state_id": sid} for sid in state_ids],
    }
    if extra_problem_spec:
        for k, v in extra_problem_spec.items():
            if k == "states" and not v:
                continue
            prob_doc[k] = v
    store.write_static_json(
        "config/resolved_config.json",
        {"version": _SV, "config_digest": cfg_dig, "effective": effective, "sources": {}},
    )
    store.write_static_json("config/problem_spec.json", prob_doc)
    store.write_static_json(
        "config/schedule_spec.json",
        {"version": _SV, "planned_total_steps": int(total_steps), **sched_cfg},
    )
    store.write_static_json("config/eval_protocol.json", _ep_to_dict(proto))
    return cfg_dig


def _v8_valid_opt_step(source_step: int, *, opt_loss: float = 0.75) -> dict[str, Any]:
    from hallucination_lab.contracts import SCHEMA_VERSION as _SV

    return {
        "version": _SV,
        "source_step": int(source_step),
        "commit_seq": int(source_step) + 1,
        "opt_loss": float(opt_loss),
        "opt_terms": {"loss": float(opt_loss)},
        "phase_id": "p_logits",
        "seq_rep_mode": "logits",
        "atomic_feature_mode": "dynamic_argmax",
        "recycle_count": 0,
        "grad_record": None,
    }


def _make_eval_and_results(
    *,
    num_commits: int = 1,
    run_id: str = "run-v7",
) -> tuple[EvalProtocol, list[CandidateEval], dict[str, Any], dict[str, Any]]:
    pp = PrecisionPolicy.fp32_verification()
    proto = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=pp,
        loss_id="test.v7.loss",
        loss_version="1.0.0",
        loss_params={"nested": {"w": 1.0}},
        comparability_scope="v7_scope",
    )
    evals: list[CandidateEval] = []
    for seq in range(num_commits):
        cand = DiscreteCandidate(
            var_seqs={"v0": "AC" if seq == 0 else "AD"},
            state_chain_seqs={"s0": {"A": "AC" if seq == 0 else "AD"}},
            ligand_digests={"s0": {}},
            alphabet_digest=_ALPHA_DIGEST,
        )
        evals.append(
            CandidateEval(
                commit_seq=seq,
                source_step=seq,
                candidate=cand,
                eval_score=2.0 - 0.25 * seq,
                eval_terms={"loss": 2.0 - 0.25 * seq},
                eval_direction="minimize",
                eval_protocol_digest=proto.eval_protocol_digest,
                topology_digests={"s0": "t" * 64},
                atom_map_digests={"s0": "m" * 64},
                identity_digests={"s0": f"{seq:064x}"},
                distogram_refs={},
                cache_hit=False,
            )
        )
    last_ev = evals[-1]
    res_final = Result(
        result_id=f"{run_id}_final_{last_ev.commit_seq}",
        role="final",
        commit_seq=last_ev.commit_seq,
        candidate_eval=last_ev,
        comparability_scope=proto.comparability_scope,
        available=True,
        valid_scope=f"completed_full_trajectory[0..{last_ev.commit_seq}]",
    )
    res_best = Result(
        result_id=f"{run_id}_best_{last_ev.commit_seq}",
        role="best",
        commit_seq=last_ev.commit_seq,
        candidate_eval=last_ev,
        comparability_scope=proto.comparability_scope,
        available=True,
        valid_scope=f"completed_full_trajectory[0..{last_ev.commit_seq}]",
    )
    return proto, evals, result_to_dict(res_final, distogram_file_refs={}), result_to_dict(res_best, distogram_file_refs={})


def _make_valid_completed_manifest(num_commits: int = 2) -> dict[str, Any]:
    proto, evals, final_d, best_d = _make_eval_and_results(num_commits=num_commits)
    commits_idx = [
        {
            "commit_seq": ev.commit_seq,
            "source_step": ev.source_step,
            "relpath": f"commits/commit_{ev.commit_seq:06d}.json",
            "sha256": "1" * 64,
            "distogram_refs": {},
        }
        for ev in evals
    ]
    opt_steps_idx = [
        {
            "source_step": idx,
            "commit_seq": idx + 1,
            "relpath": f"opt_steps/step_{idx:06d}.json",
            "sha256": "2" * 64,
        }
        for idx in range(num_commits - 1)
    ]
    return {
        "version": SCHEMA_VERSION,
        "run_id": "run-v7",
        "revision": 1,
        "run_status": RunStatus.COMPLETED.value,
        "is_terminal": True,
        "stopped_early": False,
        "exportable": True,
        "resumable": True,
        "input_digest": "a" * 64,
        "provenance": {"source": "v7_unit"},
        "eval_protocol_digest": proto.eval_protocol_digest,
        "latest_commit_seq": num_commits - 1,
        "num_commits": num_commits,
        "num_opt_steps": num_commits - 1,
        "final_result": final_d,
        "best_result": best_d,
        "parent_ref": None,
        "artifacts": {
            "static_files": {
                "config/resolved_config.json": "3" * 64,
                "config/problem_spec.json": "4" * 64,
                "config/schedule_spec.json": "5" * 64,
                "config/eval_protocol.json": "6" * 64,
            },
            "commits": commits_idx,
            "opt_steps": opt_steps_idx,
            "distograms": {},
            "snapshots": [],
        },
    }


# ---------------------------------------------------------------------------
# 1. Incomplete/forged COMPLETED manifests rejected on read, control & write
# ---------------------------------------------------------------------------

def test_v7_astra1_incomplete_completed_manifest_rejected_on_read_control_and_publish(tmp_path: Path) -> None:
    """A forged COMPLETED manifest with 0 commits, null
    final/best, or exportable=false MUST raise INTEGRITY across validate_committed_manifest_semantics,
    load_run_state, submit_control_request, and JobStore.publish_revision, with zero disk mutation.
    """
    # Minimal forged COMPLETED manifest on disk (read-only dir)
    forged_dir = tmp_path / "astra1_minimal_forged_completed"
    forged_minimal = {
        "version": 1,
        "run_id": "r",
        "run_status": "COMPLETED",
        "revision": 1,
        "artifacts": {
            "static_files": {},
            "commits": [],
            "opt_steps": [],
            "distograms": {},
            "snapshots": [],
        },
    }
    _write_raw_manifest_and_pointer(forged_dir, forged_minimal)
    before = _tree_snapshot(forged_dir)
    _chmod_tree_readonly(forged_dir)
    try:
        with pytest.raises(HallucinationLabError) as exc_sem:
            validate_committed_manifest_semantics(forged_minimal, phase="reports.integrity")
        assert exc_sem.value.diagnostic.code == ErrorCode.INTEGRITY

        for fn in (
            lambda: load_run_state(forged_dir, verify_artifacts=False),
            lambda: load_run_state(forged_dir, verify_artifacts=True),
            lambda: submit_control_request(forged_dir, "stop"),
        ):
            with pytest.raises(HallucinationLabError) as exc:
                fn()
            assert exc.value.diagnostic.code == ErrorCode.INTEGRITY
    finally:
        _chmod_tree_writable(forged_dir)
    assert _tree_snapshot(forged_dir) == before

    # Explicit full-field forged COMPLETED variants (all keys present)
    base_ok = _make_valid_completed_manifest(num_commits=2)
    assert validate_committed_manifest_semantics(base_ok) == RunStatus.COMPLETED

    # Variant 0-step valid COMPLETED (num_commits=1, num_opt_steps=0) MUST pass!
    assert validate_committed_manifest_semantics(_make_valid_completed_manifest(num_commits=1)) == RunStatus.COMPLETED

    mutated_cases: list[tuple[str, dict[str, Any]]] = []

    def _clone() -> dict[str, Any]:
        return json.loads(json.dumps(base_ok))

    m1 = _clone(); m1["exportable"] = False
    mutated_cases.append(("exportable_false", m1))

    m2 = _clone()
    m2.update(num_commits=0, latest_commit_seq=None, num_opt_steps=0, final_result=None, best_result=None)
    m2["artifacts"]["commits"] = []; m2["artifacts"]["opt_steps"] = []
    mutated_cases.append(("zero_commits_exportable_true", m2))

    m3 = _clone(); m3["final_result"] = None
    mutated_cases.append(("null_final", m3))

    m4 = _clone(); m4["best_result"] = None
    mutated_cases.append(("null_best", m4))

    m5 = _clone(); m5["final_result"]["available"] = False
    mutated_cases.append(("final_unavailable", m5))

    m6 = _clone(); m6["best_result"]["available"] = False
    mutated_cases.append(("best_unavailable", m6))

    m7 = _clone(); m7["final_result"]["role"] = "best"
    mutated_cases.append(("final_wrong_role", m7))

    m8 = _clone(); m8["final_result"]["commit_seq"] = 0; m8["final_result"]["candidate_eval"]["commit_seq"] = 0
    mutated_cases.append(("final_not_latest_commit", m8))

    m9 = _clone(); m9["best_result"]["commit_seq"] = 5; m9["best_result"]["candidate_eval"]["commit_seq"] = 5
    mutated_cases.append(("best_commit_out_of_range", m9))

    m10 = _clone(); m10["final_result"]["result_id"] = "   "
    mutated_cases.append(("final_blank_result_id", m10))

    m11 = _clone(); m11["final_result"]["commit_seq"] = True
    mutated_cases.append(("final_bool_commit_seq", m11))

    m12 = _clone(); m12["stopped_early"] = True
    mutated_cases.append(("completed_stopped_early_true", m12))

    m13 = _clone(); m13["is_terminal"] = False
    mutated_cases.append(("completed_not_terminal", m13))

    m14 = _clone(); m14["num_opt_steps"] = 0; m14["artifacts"]["opt_steps"] = []
    mutated_cases.append(("completed_missing_opt_step", m14))

    m15 = _make_valid_completed_manifest(num_commits=1)
    m15["num_opt_steps"] = 1
    m15["artifacts"]["opt_steps"] = [{"source_step": 0, "commit_seq": 1, "relpath": "opt_steps/step_000000.json", "sha256": "2" * 64}]
    mutated_cases.append(("zero_step_invented_opt_step", m15))

    m16 = _make_valid_completed_manifest(num_commits=3)
    m16["artifacts"]["opt_steps"][1]["source_step"] = 0
    mutated_cases.append(("duplicate_opt_step_index", m16))

    for case_name, bad_manifest in mutated_cases:
        with pytest.raises(HallucinationLabError, match=".") as exc_v:
            validate_committed_manifest_semantics(bad_manifest)
        assert exc_v.value.diagnostic.code == ErrorCode.INTEGRITY, f"Expected INTEGRITY for {case_name}"

        cdir = tmp_path / f"forged_{case_name}"
        _write_raw_manifest_and_pointer(cdir, bad_manifest)
        with pytest.raises(HallucinationLabError) as exc_load:
            load_run_state(cdir, verify_artifacts=False)
        assert exc_load.value.diagnostic.code == ErrorCode.INTEGRITY, f"load_run_state failed to reject {case_name}"

    # Write-side: JobStore.publish_revision MUST reject invalid COMPLETED BEFORE writing revision or current.json
    pub_dir = tmp_path / "publish_reject_bad_completed"
    store = JobStore.create_exclusive(pub_dir, run_id="run-pub-guard")
    try:
        proto, evals, final_d, best_d = _make_eval_and_results(num_commits=2, run_id="run-pub-guard")
        pub_common = dict(
            config_digest="c" * 64,
            input_digest="a" * 64,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "v7_unit"},
            resumable=False,
            non_resumable_reasons=("no_snapshots",),
        )
        # 0-commit COMPLETED rejected with zero manifest written
        with pytest.raises(HallucinationLabError) as exc_pub0:
            store.publish_revision(
                run_status=RunStatus.COMPLETED,
                latest_commit_seq=None,
                num_commits=0,
                num_opt_steps=0,
                final_result=None,
                best_result=None,
                exportable=False,
                **pub_common,
            )
        assert exc_pub0.value.diagnostic.code == ErrorCode.INTEGRITY
        assert not (pub_dir / "current.json").exists()
        assert not list((pub_dir / "revisions").glob("*.json"))

        # Now write real static files + 2 commits + 1 opt_step and verify valid COMPLETED succeeds
        cfg_dig_pub = _v8_write_valid_static_configs(store, proto, total_steps=1, state_ids=("s0",), design_vars={"v0": 2})
        pub_common["config_digest"] = cfg_dig_pub
        store.write_commit(evals[0], distogram_file_refs={})
        store.write_opt_step(0, _v8_valid_opt_step(0, opt_loss=1.8))
        store.write_commit(evals[1], distogram_file_refs={})

        # Even with commits written, exportable=False on COMPLETED is still rejected BEFORE write!
        with pytest.raises(HallucinationLabError) as exc_pub_exp:
            store.publish_revision(
                run_status=RunStatus.COMPLETED,
                latest_commit_seq=1,
                num_commits=2,
                num_opt_steps=1,
                final_result=final_d,
                best_result=best_d,
                exportable=False,
                **pub_common,
            )
        assert exc_pub_exp.value.diagnostic.code == ErrorCode.INTEGRITY
        assert not (pub_dir / "current.json").exists()

        # Valid COMPLETED succeeds and passes load_run_state(verify_artifacts=True) & submit_control_request("stop")
        rev, _ = store.publish_revision(
            run_status=RunStatus.COMPLETED,
            latest_commit_seq=1,
            num_commits=2,
            num_opt_steps=1,
            final_result=final_d,
            best_result=best_d,
            exportable=True,
            **pub_common,
        )
        assert rev == 1
    finally:
        store.close()

    st_ok = load_run_state(pub_dir, verify_artifacts=True)
    assert st_ok.run_status == RunStatus.COMPLETED
    ctl_ok = submit_control_request(pub_dir, "stop")
    assert ctl_ok["already_terminal"] is True and ctl_ok["control_status"] == RequestStatus.DONE


# ---------------------------------------------------------------------------
# 2. Legitimate 0-commit and non-COMPLETED states preserved cleanly
# ---------------------------------------------------------------------------

def test_v7_astra1_preserves_legitimate_zero_commit_and_non_completed_states(tmp_path: Path) -> None:
    """Initial 0-commit RUNNING, 0-commit STOPPED/FAILED/INTERRUPTED, mid-run INTERRUPTED,
    and incomplete non-exportable STOPPED MUST remain valid, while inconsistent flags fail INTEGRITY.
    """
    proto, evals, final_d, best_d = _make_eval_and_results(num_commits=1, run_id="run-states")
    pub_common = dict(
        config_digest="c" * 64,
        input_digest="a" * 64,
        eval_protocol_digest=proto.eval_protocol_digest,
        provenance={"source": "v7_unit"},
        resumable=True,
        non_resumable_reasons=(),
    )

    # 2a. Legitimate 0-commit RUNNING
    d_run = tmp_path / "legit_running_0"
    st_run = JobStore.create_exclusive(d_run, run_id="run-0-running")
    try:
        cfg_dig_2 = _v8_write_valid_static_configs(st_run, proto, total_steps=1, state_ids=("s0",), design_vars={"v0": 2})
        pub_common["config_digest"] = cfg_dig_2
        st_run.publish_revision(run_status=RunStatus.RUNNING, latest_commit_seq=None, num_commits=0, num_opt_steps=0, **pub_common)
        loaded_r = load_run_state(d_run, verify_artifacts=True)
        assert loaded_r.run_status == RunStatus.RUNNING and loaded_r.is_terminal is False
        cp = submit_control_request(d_run, "checkpoint")
        assert cp["control_status"] == RequestStatus.ACCEPTED
    finally:
        st_run.close()

    # 2b. Legitimate 0-commit STOPPED (default stopped_early=None -> True; explicit False rejected!)
    d_stop0 = tmp_path / "legit_stopped_0"
    st_s0 = JobStore.create_exclusive(d_stop0, run_id="run-0-stopped")
    try:
        _v8_write_valid_static_configs(st_s0, proto, total_steps=1, state_ids=("s0",), design_vars={"v0": 2})
        with pytest.raises(HallucinationLabError) as exc_sf:
            st_s0.publish_revision(
                run_status=RunStatus.STOPPED,
                stopped_early=False,
                latest_commit_seq=None,
                num_commits=0,
                num_opt_steps=0,
                **pub_common,
            )
        assert exc_sf.value.diagnostic.code == ErrorCode.INTEGRITY
        assert not (d_stop0 / "current.json").exists()

        st_s0.publish_revision(
            run_status=RunStatus.STOPPED,
            latest_commit_seq=None,
            num_commits=0,
            num_opt_steps=0,
            stop_reason="stop_before_first_commit",
            exportable=False,
            **pub_common,
        )
    finally:
        st_s0.close()
    loaded_s0 = load_run_state(d_stop0, verify_artifacts=True)
    assert loaded_s0.run_status == RunStatus.STOPPED
    assert loaded_s0.manifest["stopped_early"] is True
    assert loaded_s0.manifest["exportable"] is False
    assert submit_control_request(d_stop0, "stop")["already_terminal"] is True

    # 2c. Legitimate 0-commit FAILED & INTERRUPTED, plus mid-step INTERRUPTED (1 commit + 1 opt_step)
    for status in (RunStatus.FAILED, RunStatus.INTERRUPTED):
        d_ab = tmp_path / f"legit_{status.value.lower()}_0"
        st_ab = JobStore.create_exclusive(d_ab, run_id=f"run-0-{status.value.lower()}")
        try:
            st_ab.publish_revision(
                run_status=status,
                latest_commit_seq=None,
                num_commits=0,
                num_opt_steps=0,
                exportable=False,
                **pub_common,
            )
        finally:
            st_ab.close()
        assert load_run_state(d_ab, verify_artifacts=True).run_status == status

    d_mid = tmp_path / "legit_interrupted_mid_step"
    st_mid = JobStore.create_exclusive(d_mid, run_id="run-mid-interrupt")
    try:
        _v8_write_valid_static_configs(st_mid, proto, total_steps=1, state_ids=("s0",), design_vars={"v0": 2})
        st_mid.write_commit(evals[0], distogram_file_refs={})
        st_mid.write_opt_step(0, _v8_valid_opt_step(0, opt_loss=1.2))
        st_mid.publish_revision(
            run_status=RunStatus.INTERRUPTED,
            latest_commit_seq=0,
            num_commits=1,
            num_opt_steps=1,
            exportable=False,
            **pub_common,
        )
    finally:
        st_mid.close()
    assert load_run_state(d_mid, verify_artifacts=True).run_status == RunStatus.INTERRUPTED

    # 2d. Legitimate non-exportable STOPPED with unavailable final_result & best_result=None
    unavail_final = dict(final_d, available=False, valid_scope="stopped_early_incomplete_evals")
    d_stop_inc = tmp_path / "legit_stopped_unavail_final"
    st_si = JobStore.create_exclusive(d_stop_inc, run_id="run-stopped-unavail")
    try:
        _v8_write_valid_static_configs(st_si, proto, total_steps=1, state_ids=("s0",), design_vars={"v0": 2})
        st_si.write_commit(evals[0], distogram_file_refs={})
        st_si.publish_revision(
            run_status=RunStatus.STOPPED,
            stopped_early=True,
            latest_commit_seq=0,
            num_commits=1,
            num_opt_steps=0,
            final_result=unavail_final,
            best_result=None,
            exportable=False,
            **pub_common,
        )
    finally:
        st_si.close()
    assert load_run_state(d_stop_inc, verify_artifacts=True).run_status == RunStatus.STOPPED

    # 2e. Negative invariants on non-COMPLETED states
    bad_non_completed = [
        # RUNNING with exportable=True
        dict(_make_valid_completed_manifest(1), run_status="RUNNING", is_terminal=False, stopped_early=False, exportable=True, final_result=None, best_result=None),
        # FAILED with non-null final_result
        dict(_make_valid_completed_manifest(1), run_status="FAILED", is_terminal=True, stopped_early=False, exportable=False, best_result=None),
        # STOPPED exportable=True with null best_result
        dict(_make_valid_completed_manifest(1), run_status="STOPPED", is_terminal=True, stopped_early=True, exportable=True, best_result=None),
        # STOPPED exportable=False with best available=True but final=None
        dict(_make_valid_completed_manifest(1), run_status="STOPPED", is_terminal=True, stopped_early=True, exportable=False, final_result=None, best_result=best_d),
    ]
    for bad_m in bad_non_completed:
        with pytest.raises(HallucinationLabError) as exc_nc:
            validate_committed_manifest_semantics(bad_m)
        assert exc_nc.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 3. Canonical deep JSON helpers & immutable nested metadata params
# ---------------------------------------------------------------------------

class _DummyStrEnum(str, Enum):
    ALPHA = "alpha"


def test_v7_astra3_canonical_deep_json_helpers_and_metadata_immutability() -> None:
    """Shared canonical deep JSON helpers handle nested MappingProxyType/tuple, DAG sharing,
    and huge ints without mutating immutable inputs; reject non-finite/cyclic/non-str-key/unsupported
    payloads with safe type-level messages (no secret echo); freeze_json_value remains compatible.
    """
    shared = {"x": 1, "y": [True, None, "ok", 10**320]}
    nested_in = {
        "a": shared,
        "b": shared,
        "deep": {"inner": {"k": 2.5, "tup": (1, {"z": False})}},
    }

    # Deeply nested params accepted by LossMetadata, OptimizerMetadata, EvalProtocol, ExtensionIdentity
    lm = LossMetadata(
        loss_id="custom.nested_loss",
        loss_version="1.0.0",
        params=nested_in,
        direction="minimize",
        comparability_scope="scope_nested",
        term_descriptions={"term_a": "first term"},
    )
    assert isinstance(lm.params, MappingProxyType)
    assert isinstance(lm.params["deep"], MappingProxyType)
    assert isinstance(lm.params["deep"]["inner"], MappingProxyType)
    assert isinstance(lm.params["deep"]["inner"]["tup"], tuple)

    plain_lm = validate_canonical_json_mapping(lm.params, field="params")
    assert plain_lm["deep"]["inner"]["k"] == 2.5
    assert plain_lm["a"]["y"][-1] == 10**320
    # Mutating returned plain dict MUST NOT mutate frozen metadata.params
    plain_lm["deep"]["inner"]["k"] = 999.0
    assert lm.params["deep"]["inner"]["k"] == 2.5
    with pytest.raises(TypeError):
        lm.params["deep"]["inner"]["k"] = 999.0  # type: ignore[index]

    om = OptimizerMetadata(
        optimizer_id="custom.nested_opt",
        optimizer_version="1.0.0",
        state_version=2,
        params=nested_in,
        restore_compatibility="exact_v2",
    )
    assert validate_canonical_json_mapping(om.params, field="params")["deep"]["inner"]["tup"] == [1, {"z": False}]

    # Reject non-finite float, cyclic mapping/list, non-str/colliding keys, unsupported types, Enum
    cyc_dict: dict[str, Any] = {}
    cyc_dict["self"] = cyc_dict
    cyc_list: list[Any] = []
    cyc_list.append(cyc_list)

    for bad_val, exc_type in [
        ({"secret_nan": float("nan")}, ValueError),
        ({"nested": [float("inf")]}, ValueError),
        (cyc_dict, ValueError),
        ({"loop": cyc_list}, ValueError),
        ({1: "a", "1": "b"}, TypeError),
        ({_DummyStrEnum.ALPHA: "v"}, TypeError),
        ({"enum_val": _DummyStrEnum.ALPHA}, TypeError),
        ({"secret_set": {"PRIVATE_TOKEN_999"}}, TypeError),
        ({"secret_bytes": b"PRIVATE_BYTES_999"}, TypeError),
        ({"secret_obj": object()}, TypeError),
        ("not_a_mapping", TypeError),
    ]:
        with pytest.raises(exc_type) as exc_info:
            validate_canonical_json_mapping(bad_val, field="params")
        msg = str(exc_info.value)
        assert "PRIVATE_TOKEN_999" not in msg
        assert "PRIVATE_BYTES_999" not in msg
        assert "secret_nan" not in msg

    # General freeze_json_value remains backward-compatible for Receipt payloads carrying Enum
    rec = Receipt(
        version=SCHEMA_VERSION,
        operation="status",
        request_id="req-1",
        run_id="r-1",
        request_status=RequestStatus.DONE,
        run_status=RunStatus.COMPLETED,
        payload={"status_enum": RunStatus.COMPLETED, "nested": [{"k": 1}]},
        error=None,
    )
    assert rec.payload is not None and rec.payload["status_enum"] == RunStatus.COMPLETED
    assert to_canonical_json_value(rec.payload, allow_enum=True)["status_enum"] == "COMPLETED"
    assert isinstance(freeze_json_value({"k": [1, 2]}), MappingProxyType)


# ---------------------------------------------------------------------------
# 4. Strict metadata typing & canonical_typed_json_equal
# ---------------------------------------------------------------------------

def test_v7_astra4_metadata_strict_typing_and_canonical_typed_json_equal() -> None:
    """Reject bool state_version/version/recycle_count/commit_seq, blank restore_compatibility,
    and __main__ cross-process locators; strictly distinguish bool vs numeric int/float in
    canonical_typed_json_equal at all nesting depths.
    """
    # OptimizerMetadata strict typing
    for bad_sv in (True, False, 0, -1, 1.0, "1"):
        with pytest.raises((ValueError, TypeError)):
            OptimizerMetadata(
                optimizer_id="x",
                optimizer_version="1",
                state_version=bad_sv,  # type: ignore[arg-type]
                params={},
                restore_compatibility="v1",
            )
    for bad_rc in ("", "   ", "\t\n", None, 123, _DummyStrEnum.ALPHA):
        with pytest.raises((ValueError, TypeError)):
            OptimizerMetadata(
                optimizer_id="x",
                optimizer_version="1",
                state_version=1,
                params={},
                restore_compatibility=bad_rc,  # type: ignore[arg-type]
            )

    # LossMetadata strict typing
    with pytest.raises(ValueError):
        LossMetadata(loss_id="   ", loss_version="1", params={}, term_descriptions={"a": "b"}, direction="minimize", comparability_scope="s")
    with pytest.raises(ValueError):
        LossMetadata(loss_id="z", loss_version="1", params={}, term_descriptions={"a": "   "}, direction="minimize", comparability_scope="s")
    with pytest.raises(ValueError):
        LossMetadata(loss_id="z", loss_version="1", params={}, term_descriptions={"a": "b"}, direction="invalid", comparability_scope="s")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        LossMetadata(loss_id="z", loss_version="1", params={}, term_descriptions={"a": "b"}, direction="minimize", comparability_scope="s", diff_declaration="analytic")  # type: ignore[arg-type]

    # ExtensionIdentity strict typing & __main__ rejection
    for bad_loc in ("__main__:local", "__main__.sub:local", "", "   "):
        with pytest.raises(ValueError):
            ExtensionIdentity(
                role="eval_loss",
                extension_id="z",
                extension_version="1",
                params={},
                cross_process_locatable=True,
                locator=bad_loc,
            )
    with pytest.raises(ValueError):
        ExtensionIdentity(
            role="optimizer",
            extension_id="x",
            extension_version="1",
            params={},
            cross_process_locatable=False,
            locator=None,
            state_version=True,
            restore_compatibility="v1",
        )
    with pytest.raises(ValueError):
        ExtensionIdentity(
            role="optimizer",
            extension_id="x",
            extension_version="1",
            params={},
            cross_process_locatable=False,
            locator=None,
            state_version=1,
            restore_compatibility="",
        )
    with pytest.raises(ValueError):
        ExtensionIdentity(
            role="eval_loss",
            extension_id="z",
            extension_version="1",
            params={},
            cross_process_locatable=False,
            locator=None,
            version=True,  # type: ignore[arg-type]
        )

    # EvalProtocol & ControlRequestRecord reject bool ints
    pp = PrecisionPolicy.fp32_verification()
    with pytest.raises(ValueError):
        EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=True,  # type: ignore[arg-type]
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=pp,
            loss_id="z",
            loss_version="1",
        )
    with pytest.raises(ValueError):
        ControlRequestRecord(
            request_id="ctl-1",
            kind="checkpoint",
            status=RequestStatus.ACCEPTED,
            created_at_utc="2026-12-13T00:00:00Z",
            updated_at_utc="2026-12-13T00:00:00Z",
            commit_seq=True,  # type: ignore[arg-type]
        )

    # canonical_typed_json_equal: bool strictly distinct from numeric at all depths
    assert canonical_typed_json_equal(True, 1) is False
    assert canonical_typed_json_equal(False, 0) is False
    assert canonical_typed_json_equal(True, 1.0) is False
    assert canonical_typed_json_equal(False, 0.0) is False
    assert canonical_typed_json_equal({"flag": True}, {"flag": 1}) is False
    assert canonical_typed_json_equal({"nested": {"k": [False]}}, {"nested": {"k": (0,)}}) is False
    assert canonical_typed_json_equal(
        MappingProxyType({"a": (1, MappingProxyType({"flag": True}))}),
        {"a": [1.0, {"flag": True}]},
    ) is True
    assert canonical_typed_json_equal(
        MappingProxyType({"a": (1, MappingProxyType({"flag": True}))}),
        {"a": [1.0, {"flag": 1}]},
    ) is False
    assert canonical_typed_json_equal(0, -0.0) is True
    assert canonical_typed_json_equal(10**320, 1.0) is False
    assert canonical_typed_json_equal(10**320, 10**320) is True
    assert canonical_typed_json_equal(float("nan"), float("nan")) is False
    assert canonical_typed_json_equal(_DummyStrEnum.ALPHA, "alpha") is False

    # ExtensionIdentity digests strictly separate flag=True vs flag=1
    ei_bool = ExtensionIdentity(
        role="eval_loss", extension_id="z", extension_version="1",
        params={"flag": True}, cross_process_locatable=False, locator=None,
    )
    ei_int = ExtensionIdentity(
        role="eval_loss", extension_id="z", extension_version="1",
        params={"flag": 1}, cross_process_locatable=False, locator=None,
    )
    assert ei_bool.identity_digest != ei_int.identity_digest


# ---------------------------------------------------------------------------
# 5. Zero eager NumPy/JAX/ml_dtypes/AF3 imports in fresh subprocess
# ---------------------------------------------------------------------------

def test_v7_zero_eager_scientific_imports(tmp_path: Path) -> None:
    """Importing contracts/storage and running all new v7 helpers MUST stay pure stdlib."""
    forged_dir = tmp_path / "forged_lazy"
    _write_raw_manifest_and_pointer(
        forged_dir,
        {
            "version": 1, "run_id": "r", "run_status": "COMPLETED", "revision": 1,
            "artifacts": {"static_files": {}, "commits": [], "opt_steps": [], "distograms": {}, "snapshots": []},
        },
    )
    probe = f"""
import sys
from pathlib import Path
from hallucination_lab import contracts, storage
from hallucination_lab.contracts import (
    ErrorCode, HallucinationLabError, LossMetadata,
    canonical_typed_json_equal, to_canonical_json_value,
    validate_canonical_json_mapping, validate_committed_manifest_semantics,
)

FORBIDDEN = ("numpy", "jax", "ml_dtypes", "alphafold3")
for m in FORBIDDEN:
    assert m not in sys.modules, f"Eager import on load: {{m}}"

lm = LossMetadata(
    loss_id="z", loss_version="1", params={{"inner": {{"k": 1}}}},
    direction="minimize", comparability_scope="s", term_descriptions={{"k": "a"}},
)
assert validate_canonical_json_mapping(lm.params) == {{"inner": {{"k": 1}}}}
assert not canonical_typed_json_equal({{"flag": True}}, {{"flag": 1}})

try:
    storage.load_run_state(Path({str(forged_dir)!r}), verify_artifacts=True)
    raise AssertionError("Expected INTEGRITY")
except HallucinationLabError as exc:
    assert exc.diagnostic.code == ErrorCode.INTEGRITY

for m in FORBIDDEN:
    assert m not in sys.modules, f"Unexpected import during check: {{m}}"
print("V7_PURE_STDLIB_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SOURCE_ROOT / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "V7_PURE_STDLIB_OK" in proc.stdout
