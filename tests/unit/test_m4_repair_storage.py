"""Targeted M4 repair unit tests for contracts.py & storage.py.

Covers shared destination path isolation, true commit point & immutable
revisions (authoritative post-exception state, FAILED request compatibility),
recursive Receipt immutability & canonical problem blob path/verification,
and lossless pickle-free schedule_extra_arrays codec with explicit precision.
CPU-only; zero GPU usage; zero modifications to M3 core or frozen packs.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType
from typing import Any

import ml_dtypes
import numpy as np
import pytest

from hallucination_lab import contracts, storage
from hallucination_lab.contracts import (
    CandidateEval,
    Diagnostic,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    HardDecision,
    PrecisionPolicy,
    Receipt,
    RequestStatus,
    RunStatus,
    SCHEMA_VERSION,
    is_path_within_directory,
    receipt_to_dict,
    sha256_canonical_json,
    validate_destination_outside_sources,
)
from hallucination_lab.storage import (
    CommittedRevisionState,
    JobStore,
    PROBLEM_BLOB_DIR_RELPATH,
    atomic_write_bytes,
    candidate_eval_to_dict,
    decode_schedule_extra_arrays,
    encode_schedule_extra_arrays,
    eval_protocol_to_dict,
    load_and_verify_snapshot,
    load_arrays_npz_strict,
    load_run_state,
    load_verified_problem_blobs,
    parse_problem_blob_relpath,
    precheck_new_destination_readonly,
    problem_blob_relpath,
    save_arrays_npz_atomic,
)

SOURCE_ROOT = Path(__file__).resolve().parents[2]


def _tree_snapshot(root: Path) -> dict[str, tuple[str, str | None]]:
    """Capture a read-only digest of every entry under ``root`` to prove zero mutation."""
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


def _make_minimal_records() -> tuple[DiscreteCandidate, HardDecision, EvalProtocol, CandidateEval]:
    alpha_dig = "a" * 64
    pp = PrecisionPolicy(
        param_dtype="float64",
        model_weights_storage_dtype="float32",
        model_compute_dtype="float32",
        output_dtype="float64",
        loss_dtype="float64",
    )
    ep = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=pp,
        loss_id="test.eval",
        loss_version="1.0.0",
        loss_params={"w": 1.0},
        comparability_scope="test_scope",
    )
    cand = DiscreteCandidate(
        var_seqs={"v_loop": "AAAA"},
        state_chain_seqs={"s0": {"A": "AAAA"}},
        ligand_digests={"s0": {}},
        alphabet_digest=alpha_dig,
    )
    hd = HardDecision(
        step_index=0,
        var_hard_aa_ids={"v_loop": (0, 0, 0, 0)},
        discrete_candidate=cand,
        projection_mode="logits_argmax",
        schedule_digest="e" * 64,
        rng_key_digest="f" * 64,
    )
    ev = CandidateEval(
        commit_seq=0,
        source_step=0,
        candidate=cand,
        eval_score=1.25,
        eval_terms={"loss": 1.25},
        eval_direction="minimize",
        eval_protocol_digest=ep.eval_protocol_digest,
        topology_digests={"s0": "1" * 64},
        atom_map_digests={"s0": "2" * 64},
        identity_digests={"s0": "3" * 64},
        distogram_refs={},
    )
    return cand, hd, ep, ev


def _populate_minimal_static_files(
    store: JobStore,
    ep: EvalProtocol,
    *,
    problem_spec: dict[str, Any] | None = None,
    total_steps: int = 0,
) -> str:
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
    effective: dict[str, Any] = {"version": SCHEMA_VERSION, "schedule": sched_cfg}
    cfg_dig = sha256_canonical_json(effective)
    base_prob: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "aa_alphabet": list("ARNDCQEGHILKMFPSTWYV"),
        "root_seed": 0,
        "init_mode": "sequence",
        "design_vars": {"v_loop": 4},
        "states": [{"state_id": "s0"}],
    }
    if problem_spec is not None:
        for k, v in problem_spec.items():
            if k == "states" and not v:
                continue
            base_prob[k] = v
    store.write_static_json(
        "config/resolved_config.json",
        {"version": SCHEMA_VERSION, "config_digest": cfg_dig, "effective": effective, "sources": {}},
    )
    store.write_static_json("config/problem_spec.json", base_prob)
    store.write_static_json(
        "config/schedule_spec.json",
        {"version": SCHEMA_VERSION, "planned_total_steps": int(total_steps), **sched_cfg},
    )
    store.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(ep))
    return cfg_dig


# ---------------------------------------------------------------------------
# Shared destination path isolation (symlinks, .., nonexistent subtree, siblings)
# ---------------------------------------------------------------------------

def test_a1_destination_isolation_symlinks_dotdot_nonexistent_and_sibling_prefix(tmp_path: Path) -> None:
    src_run = tmp_path / "run_alpha"
    store_src = JobStore.create_exclusive(src_run, "run-alpha")
    store_src.close()
    before = _tree_snapshot(src_run)

    # Symlinks pointing at or inside src_run
    link_to_src = tmp_path / "link_to_alpha"
    os.symlink(src_run, link_to_src)
    dangling_into_src = tmp_path / "dangling_into_alpha"
    os.symlink(src_run / "nonexistent_leaf", dangling_into_src)
    dangling_outside = tmp_path / "dangling_outside"
    os.symlink(tmp_path / "outside_nonexistent", dangling_outside)

    # Symlink loop
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    os.symlink(loop_b, loop_a)
    os.symlink(loop_a, loop_b)

    forbidden_destinations = [
        src_run,
        src_run / "new_child",
        src_run / "new_a" / "new_b" / "deep",
        src_run / "config" / ".." / "escaped_back_in",
        link_to_src,
        link_to_src / "via_symlink_new" / "nested",
        dangling_into_src,
        dangling_into_src / "child",
    ]
    for bad_dst in forbidden_destinations:
        assert is_path_within_directory(bad_dst, src_run) is True
        with pytest.raises(HallucinationLabError) as ei:
            validate_destination_outside_sources(bad_dst, (src_run,), field="inputs.output_dir")
        assert ei.value.diagnostic.code == ErrorCode.DESTINATION
        assert ei.value.diagnostic.field == "inputs.output_dir"
        # Safe diagnostic message must not embed full paths
        assert str(tmp_path) not in ei.value.diagnostic.message

        with pytest.raises(HallucinationLabError) as ei_pre:
            precheck_new_destination_readonly(bad_dst, field="inputs.output_dir", forbidden_source_dirs=(src_run,))
        assert ei_pre.value.diagnostic.code == ErrorCode.DESTINATION

        with pytest.raises(HallucinationLabError) as ei_mk:
            JobStore.create_exclusive(bad_dst, "run-child-bad", forbidden_source_dirs=(src_run,))
        assert ei_mk.value.diagnostic.code == ErrorCode.DESTINATION

    # Source passed via symlink must still block real_src subtree
    with pytest.raises(HallucinationLabError) as ei_src_sym:
        validate_destination_outside_sources(src_run / "new_sub", (link_to_src,))
    assert ei_src_sym.value.diagnostic.code == ErrorCode.DESTINATION

    # Symlink loop rejected cleanly with DESTINATION (never INTERNAL / RuntimeError)
    with pytest.raises(HallucinationLabError) as ei_loop:
        validate_destination_outside_sources(loop_a / "child", (src_run,))
    assert ei_loop.value.diagnostic.code == ErrorCode.DESTINATION

    # Bare path accidentally passed as source_dirs must raise TypeError (prevent char iteration bug)
    with pytest.raises(TypeError):
        validate_destination_outside_sources(tmp_path / "ok_out", str(src_run))  # type: ignore[arg-type]

    # Dangling symlink outside source must still be rejected as existing destination
    with pytest.raises(HallucinationLabError) as ei_dang:
        precheck_new_destination_readonly(dangling_outside, forbidden_source_dirs=(src_run,))
    assert ei_dang.value.diagnostic.code == ErrorCode.DESTINATION
    with pytest.raises(HallucinationLabError) as ei_dang2:
        JobStore.create_exclusive(dangling_outside, "run-dang", forbidden_source_dirs=(src_run,))
    assert ei_dang2.value.diagnostic.code == ErrorCode.DESTINATION

    # Prove source job tree had ZERO writes after all rejected attempts
    assert _tree_snapshot(src_run) == before

    # Sibling prefix directory MUST be allowed (no string-prefix false positive)
    sibling = tmp_path / "run_alpha_resumed"
    assert is_path_within_directory(sibling, src_run) is False
    resolved_sib = validate_destination_outside_sources(sibling, (src_run,))
    assert resolved_sib == sibling.resolve()
    precheck_new_destination_readonly(sibling, forbidden_source_dirs=(src_run,))
    store_sib = JobStore.create_exclusive(sibling, "run-alpha-resumed", forbidden_source_dirs=(src_run,))
    store_sib.close()
    assert sibling.is_dir()
    assert _tree_snapshot(src_run) == before


# ---------------------------------------------------------------------------
# True commit point, immutable revisions, post-exception authoritative state
# ---------------------------------------------------------------------------

def test_a2_post_replace_exception_and_immutable_confirmed_revisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pub_base = dict(
        config_digest="a" * 64,
        input_digest="b" * 64,
        eval_protocol_digest="c" * 64,
        provenance={"p": 1},
        resumable=True,
        non_resumable_reasons=(),
    )

    def _prepare_running_kwargs(store: JobStore) -> dict[str, Any]:
        _, _, ep_r, _ = _make_minimal_records()
        cfg_dig_r = _populate_minimal_static_files(store, ep_r, total_steps=0)
        return {
            **pub_base,
            "config_digest": cfg_dig_r,
            "eval_protocol_digest": ep_r.eval_protocol_digest,
        }

    def _prepare_complete_kwargs(store: JobStore) -> dict[str, Any]:
        _, _, ep_c, ev_c = _make_minimal_records()
        cfg_dig_c = _populate_minimal_static_files(store, ep_c, total_steps=0)
        store.write_commit(ev_c, distogram_file_refs={})
        ev_d = candidate_eval_to_dict(ev_c)
        return {
            **pub_base,
            "config_digest": cfg_dig_c,
            "eval_protocol_digest": ep_c.eval_protocol_digest,
            "latest_commit_seq": 0,
            "num_commits": 1,
            "num_opt_steps": 0,
            "final_result": {
                "version": SCHEMA_VERSION,
                "result_id": "res_final_0",
                "role": "final",
                "commit_seq": 0,
                "candidate_eval": ev_d,
                "comparability_scope": ep_c.comparability_scope,
                "available": True,
                "valid_scope": "completed",
            },
            "best_result": {
                "version": SCHEMA_VERSION,
                "result_id": "res_best_0",
                "role": "best",
                "commit_seq": 0,
                "candidate_eval": ev_d,
                "comparability_scope": ep_c.comparability_scope,
                "available": True,
                "valid_scope": "completed",
            },
            "exportable": True,
        }

    # Case 1: Exception immediately after os.replace(current.json) inside _fsync_dir on terminal COMPLETED
    run1 = tmp_path / "a2_case1_fsync_boom"
    store1 = JobStore.create_exclusive(run1, "run-a2-1")
    try:
        # Before first commit, authoritative disk state is (None, None)
        assert store1.inspect_authoritative_committed_state() == (None, None)
        pub_r1 = _prepare_running_kwargs(store1)
        rev1, _ = store1.publish_revision(run_status=RunStatus.RUNNING, **pub_r1)
        assert rev1 == 1

        orig_fsync_dir = storage._fsync_dir
        fired = {"hit": False}

        def _boom_fsync(dir_path: Path) -> None:
            cur = run1 / "current.json"
            if not fired["hit"] and dir_path == run1 and cur.exists():
                ptr = json.loads(cur.read_text(encoding="utf-8"))
                if ptr.get("revision") == 2 and ptr.get("run_status") == "COMPLETED":
                    fired["hit"] = True
                    raise RuntimeError("Simulated SIGTERM immediately after os.replace(current.json)")
            return orig_fsync_dir(dir_path)

        pub_done1 = _prepare_complete_kwargs(store1)
        monkeypatch.setattr(storage, "_fsync_dir", _boom_fsync)
        with pytest.raises(RuntimeError, match="Simulated SIGTERM"):
            store1.publish_revision(run_status=RunStatus.COMPLETED, **pub_done1)
        monkeypatch.setattr(storage, "_fsync_dir", orig_fsync_dir)

        assert fired["hit"] is True
        r2_path = run1 / "revisions" / "manifest_r000002.json"
        r2_bytes_before = r2_path.read_bytes()

        # In-memory state ALREADY committed at os.replace (before _fsync_dir)
        assert store1.revision == 2
        assert store1.terminal_committed is True
        st1, diag1 = store1.inspect_authoritative_committed_state()
        assert diag1 is None and isinstance(st1, CommittedRevisionState)
        assert st1.revision == 2 and st1.run_status == RunStatus.COMPLETED and st1.is_terminal is True

        # Subsequent abnormal terminal publish MUST be rejected and NEVER touch r2 or current.json
        with pytest.raises(HallucinationLabError) as ei_term:
            store1.publish_revision(run_status=RunStatus.INTERRUPTED, **pub_base)
        assert ei_term.value.diagnostic.code == ErrorCode.CONTRACT
        assert r2_path.read_bytes() == r2_bytes_before
        assert load_run_state(run1).run_status == RunStatus.COMPLETED
    finally:
        store1.close()

    # Case 2: Exception right after os.replace BEFORE on_replaced callback runs (even with forced stale memory)
    run2 = tmp_path / "a2_case2_replace_interrupt"
    store2 = JobStore.create_exclusive(run2, "run-a2-2")
    try:
        pub_r2 = _prepare_running_kwargs(store2)
        store2.publish_revision(run_status=RunStatus.RUNNING, **pub_r2)
        orig_replace = os.replace
        hit2 = {"fired": False}

        def _replace_then_interrupt(src: str, dst: str) -> None:
            orig_replace(src, dst)
            if not hit2["fired"] and Path(dst) == run2 / "current.json":
                hit2["fired"] = True
                raise KeyboardInterrupt("Simulated async signal right after os.replace return")

        pub_done2 = _prepare_complete_kwargs(store2)
        monkeypatch.setattr(os, "replace", _replace_then_interrupt)
        with pytest.raises(KeyboardInterrupt):
            store2.publish_revision(run_status=RunStatus.COMPLETED, **pub_done2)
        monkeypatch.setattr(os, "replace", orig_replace)

        assert hit2["fired"] is True
        r2_path2 = run2 / "revisions" / "manifest_r000002.json"
        assert r2_path2.is_file()
        r2_bytes2 = r2_path2.read_bytes()
        assert store2.revision == 2 and store2.terminal_committed is True

        # Artificially force stale in-memory state to prove disk reconciliation still protects r2!
        store2._revision = 1
        store2._terminal_committed = False
        store2._committed_run_status = None
        with pytest.raises(HallucinationLabError) as ei_stale:
            store2.publish_revision(run_status=RunStatus.FAILED, **pub_base)
        assert ei_stale.value.diagnostic.code == ErrorCode.CONTRACT
        assert store2.revision == 2 and store2.terminal_committed is True
        assert r2_path2.read_bytes() == r2_bytes2
        assert load_run_state(run2).run_status == RunStatus.COMPLETED
    finally:
        store2.close()

    # Case 3: Non-terminal checkpoint DONE committed on disk while memory left stale ->
    # next abnormal terminal must advance to rev 3 (never overwrite rev 2) and settle pending requests as FAILED
    run3 = tmp_path / "a2_case3_nonterminal_stale"
    store3 = JobStore.create_exclusive(run3, "run-a2-3")
    try:
        import dataclasses
        from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

        _, hd, ep, ev = _make_minimal_records()
        sched_host3, rng_host3 = make_valid_snapshot_schedule_and_rng(step_index=0, total_steps=0, root_seed=0)
        hd3 = dataclasses.replace(
            hd,
            schedule_digest=sched_host3["schedule_digest"],
            rng_key_digest=rng_host3["rep_key_digest"],
            decision_digest="",
        )
        cfg_dig_3 = _populate_minimal_static_files(store3, ep, total_steps=0)
        store3.write_commit(ev, distogram_file_refs={})
        snap_entry = store3.write_snapshot(
            commit_seq=0,
            step_index=0,
            design_vars={"v_loop": np.zeros((4, 20), dtype=np.float64)},
            optimizer_state_host={"step": 0},
            schedule_state_host=sched_host3,
            schedule_extra_arrays=None,
            rng_state=rng_host3,
            hard_decision=hd3,
            parent_history_dicts=[candidate_eval_to_dict(ev)],
            final_eval_dict=candidate_eval_to_dict(ev),
            best_eval_dict=candidate_eval_to_dict(ev),
            compatibility={"v": 1},
            eval_protocol_digest=ep.eval_protocol_digest,
            alphabet_digest="a" * 64,
            precision_policy_digest=ep.precision_policy.policy_digest,
        )
        pub_c3 = {**pub_base, "config_digest": cfg_dig_3, "eval_protocol_digest": ep.eval_protocol_digest, "latest_commit_seq": 0, "num_commits": 1}
        store3.publish_revision(run_status=RunStatus.RUNNING, **pub_c3)
        done_cp = {
            "version": SCHEMA_VERSION,
            "request_id": "ctl-cp-1",
            "kind": "checkpoint",
            "status": RequestStatus.DONE.value,
            "created_at_utc": "2026-12-13T00:00:00Z",
            "updated_at_utc": "2026-12-13T00:00:01Z",
            "snapshot_id": snap_entry["snapshot_id"],
            "commit_seq": 0,
        }
        rev2, sha2 = store3.publish_revision(
            run_status=RunStatus.RUNNING,
            control_requests=[done_cp],
            **pub_c3,
        )
        assert rev2 == 2
        r2_bytes3 = (run3 / "revisions" / "manifest_r000002.json").read_bytes()

        # Force stale in-memory state (simulating missed memory update after non-terminal replace)
        store3._revision = 1
        store3._last_manifest_sha256 = None
        store3._committed_control_requests = []

        # read_control_requests_unlocked must reconcile from disk and return committed DONE checkpoint
        reconciled_reqs = store3.read_control_requests_unlocked()
        assert len(reconciled_reqs) == 1 and reconciled_reqs[0]["status"] == RequestStatus.DONE.value

        # Publish abnormal terminal FAILED with settled pending stop request while preserving DONE checkpoint
        settled_stop = {
            "version": SCHEMA_VERSION,
            "request_id": "ctl-stop-2",
            "kind": "stop",
            "status": RequestStatus.FAILED.value,
            "created_at_utc": "2026-12-13T00:00:02Z",
            "updated_at_utc": "2026-12-13T00:00:03Z",
            "reason": "run_failed_before_control",
        }
        rev3, _ = store3.publish_revision(
            run_status=RunStatus.FAILED,
            control_requests=[done_cp, settled_stop],
            **pub_c3,
        )
        assert rev3 == 3
        assert (run3 / "revisions" / "manifest_r000002.json").read_bytes() == r2_bytes3
        r3_doc = json.loads((run3 / "revisions" / "manifest_r000003.json").read_text(encoding="utf-8"))
        assert r3_doc["previous_manifest_sha256"] == sha2
        by_id = {r["request_id"]: r for r in r3_doc["control_requests"]}
        assert by_id["ctl-cp-1"]["status"] == "DONE"
        assert by_id["ctl-cp-1"]["manifest_revision"] == 2
        assert by_id["ctl-stop-2"]["status"] == "FAILED"
        assert by_id["ctl-stop-2"]["reason"] == "run_failed_before_control"
        assert by_id["ctl-stop-2"]["manifest_revision"] == 3
    finally:
        store3.close()

    # Case 4: Failure BEFORE os.replace(current.json) + second abnormal terminal publish failure ->
    # authoritative disk state stays RUNNING (honest, never guesses FAILED); uncommitted orphan cleaned up.
    run4 = tmp_path / "a2_case4_double_publish_fail"
    store4 = JobStore.create_exclusive(run4, "run-a2-4")
    try:
        pub_r4 = _prepare_running_kwargs(store4)
        store4.publish_revision(run_status=RunStatus.RUNNING, **pub_r4)
        orig_replace = os.replace

        def _fail_current_replace(src: str, dst: str) -> None:
            if Path(dst) == run4 / "current.json":
                raise OSError("Simulated disk full before replacing current.json")
            return orig_replace(src, dst)

        pub_done4 = _prepare_complete_kwargs(store4)
        monkeypatch.setattr(os, "replace", _fail_current_replace)
        with pytest.raises(HallucinationLabError) as ei_first:
            store4.publish_revision(run_status=RunStatus.COMPLETED, **pub_done4)
        assert ei_first.value.diagnostic.code == ErrorCode.DESTINATION
        # Uncommitted orphan manifest_r000002.json cleaned up when current.json stayed at rev 1
        assert not (run4 / "revisions" / "manifest_r000002.json").exists()

        # Second abnormal terminal publish also fails -> must NOT fabricate FAILED
        with pytest.raises(HallucinationLabError) as ei_second:
            store4.publish_revision(run_status=RunStatus.FAILED, **{**pub_base, "config_digest": pub_done4["config_digest"], "eval_protocol_digest": pub_done4["eval_protocol_digest"], "latest_commit_seq": 0, "num_commits": 1})
        assert ei_second.value.diagnostic.code == ErrorCode.DESTINATION
        monkeypatch.setattr(os, "replace", orig_replace)

        st4, diag4 = store4.inspect_authoritative_committed_state()
        assert diag4 is None and st4 is not None
        assert st4.revision == 1 and st4.run_status == RunStatus.RUNNING and st4.is_terminal is False
        assert store4.terminal_committed is False

        # Corrupt current.json -> inspect_authoritative_committed_state reports (None, Diagnostic) honestly
        (run4 / "current.json").write_text("{corrupt", encoding="utf-8")
        st_bad, diag_bad = store4.inspect_authoritative_committed_state()
        assert st_bad is None and diag_bad is not None and diag_bad.code == ErrorCode.INTEGRITY
    finally:
        store4.close()

    # Case 5: allow_overwrite=False enforces non-overwrite at OS link level
    immut_file = tmp_path / "immutable_manifest.json"
    atomic_write_bytes(immut_file, b'{"v":1}\n', allow_overwrite=False)
    with pytest.raises(HallucinationLabError) as ei_ow:
        atomic_write_bytes(immut_file, b'{"v":2}\n', allow_overwrite=False)
    assert ei_ow.value.diagnostic.code == ErrorCode.INTEGRITY
    assert immut_file.read_bytes() == b'{"v":1}\n'


# ---------------------------------------------------------------------------
# Recursive Receipt immutability & independent JSON serialization
# ---------------------------------------------------------------------------

def test_a6_receipt_recursive_immutability_and_independent_json() -> None:
    nested_cfg = {"effective": {"run": {"root_seed": 7}, "tags": ["a", {"k": [1, 2]}]}}
    snaps_list = [{"snapshot_id": "snap_000001", "status": RunStatus.RUNNING}]
    orig_payload = {
        "resolved_config": MappingProxyType(nested_cfg),
        "snapshots": snaps_list,
        "status_enum": RunStatus.COMPLETED,
    }
    rcpt = Receipt(
        version=SCHEMA_VERSION,
        operation="check",
        request_id="req-a6",
        run_id=None,
        request_status=RequestStatus.DONE,
        run_status=None,
        payload=MappingProxyType(orig_payload),
        error=None,
    )

    # Mutating caller's original containers after construction MUST NOT affect Receipt
    nested_cfg["effective"]["run"]["root_seed"] = 999
    nested_cfg["effective"]["tags"].append("injected")
    snaps_list.append({"snapshot_id": "forged"})
    assert rcpt.payload is not None
    assert rcpt.payload["resolved_config"]["effective"]["run"]["root_seed"] == 7
    assert len(rcpt.payload["resolved_config"]["effective"]["tags"]) == 2
    assert len(rcpt.payload["snapshots"]) == 1

    # Mutating Receipt.payload at every nested depth MUST fail
    with pytest.raises(TypeError):
        rcpt.payload["resolved_config"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        rcpt.payload["resolved_config"]["effective"]["run"]["root_seed"] = 123  # type: ignore[index]
    with pytest.raises(TypeError):
        rcpt.payload["snapshots"][0]["snapshot_id"] = "tampered"  # type: ignore[index]
    with pytest.raises(TypeError):
        rcpt.payload["resolved_config"]["effective"]["tags"][1]["k"][0] = 99  # type: ignore[index]
    assert isinstance(rcpt.payload["snapshots"], tuple)
    assert isinstance(rcpt.payload["resolved_config"]["effective"]["tags"], tuple)
    assert isinstance(rcpt.payload["resolved_config"]["effective"]["tags"][1]["k"], tuple)

    # receipt_to_dict returns brand-new plain independent JSON-serializable structure
    as_dict = receipt_to_dict(rcpt)
    encoded = json.dumps(as_dict, allow_nan=False)
    roundtripped = json.loads(encoded)
    assert roundtripped["payload"]["resolved_config"]["effective"]["run"]["root_seed"] == 7
    assert roundtripped["payload"]["status_enum"] == "COMPLETED"
    assert roundtripped["payload"]["snapshots"] == [{"snapshot_id": "snap_000001", "status": "RUNNING"}]

    # Mutating returned dict does NOT mutate Receipt
    as_dict["payload"]["resolved_config"]["effective"]["run"]["root_seed"] = -1
    as_dict["payload"]["snapshots"].append({"mutated": True})
    assert rcpt.payload["resolved_config"]["effective"]["run"]["root_seed"] == 7
    assert len(rcpt.payload["snapshots"]) == 1

    # Non-mapping payload rejected
    with pytest.raises(TypeError):
        Receipt(
            version=SCHEMA_VERSION,
            operation="check",
            request_id="req-bad",
            run_id=None,
            request_status=RequestStatus.DONE,
            run_status=None,
            payload=["not", "a", "mapping"],  # type: ignore[arg-type]
            error=None,
        )

    # Zero eager NumPy/JAX imports on fresh subprocess constructing & serializing deep Receipt + destination helper
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(SOURCE_ROOT / 'src')!r})\n"
        "from hallucination_lab.contracts import (\n"
        "    Receipt, RequestStatus, RunStatus, receipt_to_dict, validate_destination_outside_sources\n"
        ")\n"
        "import hallucination_lab.storage\n"
        "r = Receipt(version=1, operation='check', request_id='req-iso', run_id=None,\n"
        "            request_status=RequestStatus.DONE, run_status=None,\n"
        "            payload={'nested': {'arr': [1, {'x': True}]}}, error=None)\n"
        "d = receipt_to_dict(r)\n"
        "json.dumps(d, allow_nan=False)\n"
        "bad = [m for m in ('jax', 'jaxlib', 'numpy', 'ml_dtypes', 'alphafold3') if m in sys.modules]\n"
        "assert not bad, f'Forbidden eager imports: {bad}'\n"
        "print('ZERO_EAGER_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        env={"PYTHONDONTWRITEBYTECODE": "1", "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=True,
        timeout=20.0,
    )
    assert "ZERO_EAGER_OK" in proc.stdout


# ---------------------------------------------------------------------------
# Canonical problem_blobs path convention & snapshot/resume verification
# ---------------------------------------------------------------------------

def test_a6_problem_blob_canonical_path_and_snapshot_verification(tmp_path: Path) -> None:
    raw_init = b'{"v_loop": [[0.1, 0.2]]}'
    sha = hashlib.sha256(raw_init).hexdigest()
    rel = problem_blob_relpath(sha)
    assert rel == f"{PROBLEM_BLOB_DIR_RELPATH}/{sha}.bin"
    assert parse_problem_blob_relpath(rel) == sha

    # Reject non-canonical paths including old wrong 'inputs/blobs/<sha>.bin'
    for bad_rel in (
        f"inputs/blobs/{sha}.bin",
        f"{PROBLEM_BLOB_DIR_RELPATH}/../{sha}.bin",
        f"{PROBLEM_BLOB_DIR_RELPATH}/{sha.upper()}.bin",
        f"{PROBLEM_BLOB_DIR_RELPATH}/{sha}.npz",
        f"{PROBLEM_BLOB_DIR_RELPATH}/short.bin",
    ):
        with pytest.raises(HallucinationLabError) as ei:
            parse_problem_blob_relpath(bad_rel)
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as ei_sha:
        problem_blob_relpath("not_a_sha")
    assert ei_sha.value.diagnostic.code == ErrorCode.CONTRACT

    # End-to-end parent snapshot with canonical init_vars_blob_rel -> read-only verify -> child copy
    parent_dir = tmp_path / "parent_blob_run"
    store_p = JobStore.create_exclusive(parent_dir, "run-blob-parent")
    _, hd, ep, ev = _make_minimal_records()
    written_rel, written_sha = store_p.write_problem_blob(raw_init)
    assert written_rel == rel and written_sha == sha
    cfg_dig_p = _populate_minimal_static_files(
        store_p,
        ep,
        problem_spec={
            "version": 1,
            "states": [],
            "design_vars": {"v_loop": 4},
            "init_vars_blob_rel": written_rel,
        },
    )
    import dataclasses
    from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

    sched_host_p, rng_host_p = make_valid_snapshot_schedule_and_rng(step_index=0, total_steps=0, root_seed=0)
    hd_p = dataclasses.replace(
        hd,
        schedule_digest=sched_host_p["schedule_digest"],
        rng_key_digest=rng_host_p["rep_key_digest"],
        decision_digest="",
    )
    store_p.write_commit(ev, distogram_file_refs={})
    snap_entry = store_p.write_snapshot(
        commit_seq=0,
        step_index=0,
        design_vars={"v_loop": np.zeros((4, 20), dtype=np.float64)},
        optimizer_state_host={"step": 0},
        schedule_state_host=sched_host_p,
        schedule_extra_arrays=None,
        rng_state=rng_host_p,
        hard_decision=hd_p,
        parent_history_dicts=[candidate_eval_to_dict(ev)],
        final_eval_dict=candidate_eval_to_dict(ev),
        best_eval_dict=candidate_eval_to_dict(ev),
        compatibility={"v": 1},
        eval_protocol_digest=ep.eval_protocol_digest,
        alphabet_digest="a" * 64,
        precision_policy_digest=ep.precision_policy.policy_digest,
    )
    store_p.publish_revision(
        run_status=RunStatus.STOPPED,
        config_digest=cfg_dig_p,
        input_digest="b" * 64,
        eval_protocol_digest=ep.eval_protocol_digest,
        provenance={"p": 1},
        resumable=True,
        non_resumable_reasons=(),
        latest_commit_seq=0,
        num_commits=1,
    )
    store_p.close()

    parent_before = _tree_snapshot(parent_dir)
    bundle = load_and_verify_snapshot(run_dir=parent_dir, snapshot_id=snap_entry["snapshot_id"])
    assert dict(bundle.problem_blob_hashes) == {rel: sha}
    verified_blobs = load_verified_problem_blobs(
        bundle.parent_run_dir,
        bundle.snapshot_doc["file_hashes"],
        required_relpaths=(rel,),
    )
    assert verified_blobs == {sha: raw_init}

    # Copy verified blob into child store without mutating parent
    child_dir = tmp_path / "child_blob_run"
    store_c = JobStore.create_exclusive(child_dir, "run-blob-child", forbidden_source_dirs=(parent_dir,))
    try:
        c_rel, c_sha = store_c.copy_verified_problem_blob_from_parent(parent_dir, rel, sha)
        assert c_rel == rel and c_sha == sha
        assert (child_dir / rel).read_bytes() == raw_init
    finally:
        store_c.close()
    assert _tree_snapshot(parent_dir) == parent_before

    # Tamper blob bytes -> BOTH load_and_verify_snapshot and load_verified_problem_blobs reject with INTEGRITY
    (parent_dir / rel).write_bytes(b"corrupted_blob_bytes")
    with pytest.raises(HallucinationLabError) as ei_tamper:
        load_and_verify_snapshot(run_dir=parent_dir, snapshot_id=snap_entry["snapshot_id"])
    assert ei_tamper.value.diagnostic.code == ErrorCode.INTEGRITY
    with pytest.raises(HallucinationLabError) as ei_tamper2:
        load_verified_problem_blobs(parent_dir, bundle.snapshot_doc["file_hashes"], required_relpaths=(rel,))
    assert ei_tamper2.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# Lossless pickle-free schedule_extra_arrays codec & M3 schedule round-trip
# ---------------------------------------------------------------------------

def test_n2_schedule_extra_arrays_codec_lossless_tricky_varids_and_precision(tmp_path: Path) -> None:
    tricky_vars = ("file", "kind", "entries", "array_key", "__hlk_66696c65", "a/b", "v.1", "设计_α")
    global_bias_f64 = np.linspace(-1.0, 1.0, 20, dtype=np.float64) + np.float64(1e-12)
    mask_map = {
        vid: np.array(
            [[(row + col + idx) % 3 != 0 for col in range(20)] for row in range(idx + 1)],
            dtype=np.bool_,
        )
        for idx, vid in enumerate(tricky_vars)
    }

    # 1. Global float64 aa_bias (single array) + tricky-VarId allowed_aa_mask (mapping)
    layout1, flat1 = encode_schedule_extra_arrays({
        "aa_bias": global_bias_f64,
        "allowed_aa_mask": MappingProxyType(mask_map),
    })
    assert layout1["aa_bias"]["kind"] == "array"
    assert layout1["aa_bias"]["dtype"] == "float64"
    assert layout1["allowed_aa_mask"]["kind"] == "mapping"
    assert set(layout1["allowed_aa_mask"]["entries"].keys()) == set(tricky_vars)

    npz1 = tmp_path / "sched1.npz"
    sha1, meta1 = save_arrays_npz_atomic(npz1, flat1, field="sched1.npz")
    loaded_flat1 = load_arrays_npz_strict(npz1, expected_sha256=sha1, expected_meta=meta1, field="sched1.npz")
    decoded1 = decode_schedule_extra_arrays(layout1, loaded_flat1)

    assert not isinstance(decoded1["aa_bias"], dict) and not isinstance(decoded1["aa_bias"], MappingProxyType)
    assert decoded1["aa_bias"].dtype == np.float64
    assert decoded1["aa_bias"].shape == (20,)
    assert np.array_equal(decoded1["aa_bias"], global_bias_f64)
    assert decoded1["aa_bias"].flags.writeable is False

    assert isinstance(decoded1["allowed_aa_mask"], MappingProxyType)
    assert set(decoded1["allowed_aa_mask"].keys()) == set(tricky_vars)
    for vid in tricky_vars:
        arr = decoded1["allowed_aa_mask"][vid]
        assert arr.dtype == np.bool_
        assert np.array_equal(arr, mask_map[vid])
        assert arr.flags.writeable is False

    # 2. Per-var aa_bias mapping (float64, float32, bfloat16, plus 0-D scalar) clearly distinct from single array
    bf16_arr = np.asarray(np.linspace(-2.0, 2.0, 40).reshape(2, 20), dtype=ml_dtypes.bfloat16)
    per_var_bias = {
        "file": np.full((3, 20), 1.0 + 1e-12, dtype=np.float64),
        "kind": np.full((2, 20), 0.25, dtype=np.float32),
        "bf_var": bf16_arr,
        "scalar_0d": np.asarray(3.5, dtype=np.float64),
    }
    layout2, flat2 = encode_schedule_extra_arrays({"aa_bias": per_var_bias})
    assert layout2["aa_bias"]["kind"] == "mapping"
    npz2 = tmp_path / "sched2.npz"
    sha2, meta2 = save_arrays_npz_atomic(npz2, flat2, field="sched2.npz")
    loaded_flat2 = load_arrays_npz_strict(npz2, expected_sha256=sha2, expected_meta=meta2, field="sched2.npz")
    decoded2 = decode_schedule_extra_arrays(layout2, loaded_flat2)

    assert isinstance(decoded2["aa_bias"], MappingProxyType)
    assert decoded2["aa_bias"]["file"].dtype == np.float64
    assert np.array_equal(decoded2["aa_bias"]["file"], per_var_bias["file"])
    assert decoded2["aa_bias"]["kind"].dtype == np.float32
    assert str(decoded2["aa_bias"]["bf_var"].dtype) == "bfloat16"
    assert np.array_equal(decoded2["aa_bias"]["bf_var"].view(np.uint16), bf16_arr.view(np.uint16))
    assert decoded2["aa_bias"]["scalar_0d"].shape == ()
    assert decoded2["aa_bias"]["scalar_0d"].dtype == np.float64

    # 3. Empty mapping preserved without writing an .npz archive
    layout_empty, flat_empty = encode_schedule_extra_arrays({"allowed_aa_mask": {}})
    assert flat_empty == {}
    assert layout_empty == {"allowed_aa_mask": {"kind": "mapping", "entries": {}}}
    decoded_empty = decode_schedule_extra_arrays(layout_empty, {})
    assert isinstance(decoded_empty["allowed_aa_mask"], MappingProxyType)
    assert dict(decoded_empty["allowed_aa_mask"]) == {}

    # 4. Error rejection: non-finite floats (incl. bfloat16), bad types, tampered layout
    bad_bf16 = np.asarray([1.0, float("nan")], dtype=ml_dtypes.bfloat16)
    _, bad_flat = encode_schedule_extra_arrays({"aa_bias": {"v": bad_bf16}})
    with pytest.raises(HallucinationLabError) as ei_nan:
        save_arrays_npz_atomic(tmp_path / "nan.npz", bad_flat)
    assert ei_nan.value.diagnostic.code == ErrorCode.EXECUTION

    with pytest.raises(HallucinationLabError) as ei_list:
        encode_schedule_extra_arrays({"aa_bias": [0.0] * 20})
    assert ei_list.value.diagnostic.code == ErrorCode.CONTRACT

    with pytest.raises(HallucinationLabError) as ei_obj:
        encode_schedule_extra_arrays({"aa_bias": np.array([{"x": 1}], dtype=object)})
    assert ei_obj.value.diagnostic.code == ErrorCode.CONTRACT

    # Tampered layout: unreferenced array in flat_arrays -> INTEGRITY
    with pytest.raises(HallucinationLabError) as ei_unref:
        decode_schedule_extra_arrays({"aa_bias": layout1["aa_bias"]}, loaded_flat1)
    assert ei_unref.value.diagnostic.code == ErrorCode.INTEGRITY

    # Tampered layout: wrong dtype -> INTEGRITY
    bad_layout = {
        "aa_bias": {**layout1["aa_bias"], "dtype": "float32"},
        "allowed_aa_mask": layout1["allowed_aa_mask"],
    }
    with pytest.raises(HallucinationLabError) as ei_dtype:
        decode_schedule_extra_arrays(bad_layout, loaded_flat1)
    assert ei_dtype.value.diagnostic.code == ErrorCode.INTEGRITY


def test_n2_snapshot_and_m3_schedule_state_roundtrip_and_legacy_fallback(tmp_path: Path) -> None:
    from hallucination_lab.core.schedule import (
        PhasedSchedule,
        SchedulePhaseSpec,
        deserialize_schedule_state,
        serialize_schedule_state,
    )

    # Real M3 ScheduleState with per-var float64 aa_bias AND allowed_aa_mask (including VarId='file')
    bias_map = {
        "file": np.linspace(-0.5, 0.5, 4 * 20, dtype=np.float64).reshape(4, 20) + np.float64(1e-12),
        "v_loop": np.linspace(0.1, 0.9, 4 * 20, dtype=np.float64).reshape(4, 20),
    }
    mask_map = {
        "file": np.ones((4, 20), dtype=np.bool_),
        "v_loop": np.ones((4, 20), dtype=np.bool_),
    }
    mask_map["file"][:, 4] = False  # disable Cys (index 4)

    sched = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="p1",
                steps=2,
                mode="soft",
                aa_bias=bias_map,
                allowed_aa_mask=mask_map,
            ),
        )
    )
    s0 = sched.state_at(0)
    s0_host = serialize_schedule_state(s0)

    import dataclasses
    from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

    run_dir = tmp_path / "n2_full_snap"
    store = JobStore.create_exclusive(run_dir, "run-n2-full")
    _, hd, ep, ev = _make_minimal_records()
    _, rng_n2 = make_valid_snapshot_schedule_and_rng(step_index=0, total_steps=2, root_seed=0)
    hd_n2 = dataclasses.replace(
        hd,
        schedule_digest=s0.schedule_digest,
        rng_key_digest=rng_n2["rep_key_digest"],
        decision_digest="",
    )
    cfg_dig_n2 = _populate_minimal_static_files(store, ep, total_steps=2)
    store.write_commit(ev, distogram_file_refs={})
    snap = store.write_snapshot(
        commit_seq=0,
        step_index=0,
        design_vars={"file": np.zeros((4, 20), dtype=np.float64), "v_loop": np.zeros((4, 20), dtype=np.float64)},
        optimizer_state_host={"step": 0},
        schedule_state_host=s0_host,
        schedule_extra_arrays={
            "aa_bias": s0.rep_params.aa_bias,
            "allowed_aa_mask": s0.rep_params.allowed_aa_mask,
        },
        rng_state=rng_n2,
        hard_decision=hd_n2,
        parent_history_dicts=[candidate_eval_to_dict(ev)],
        final_eval_dict=candidate_eval_to_dict(ev),
        best_eval_dict=candidate_eval_to_dict(ev),
        compatibility={"v": 1},
        eval_protocol_digest=ep.eval_protocol_digest,
        alphabet_digest="a" * 64,
        precision_policy_digest=ep.precision_policy.policy_digest,
    )
    store.publish_revision(
        run_status=RunStatus.STOPPED,
        config_digest=cfg_dig_n2,
        input_digest="b" * 64,
        eval_protocol_digest=ep.eval_protocol_digest,
        provenance={"p": 1},
        resumable=True,
        non_resumable_reasons=(),
        latest_commit_seq=0,
        num_commits=1,
    )
    store.close()

    bundle = load_and_verify_snapshot(run_dir=run_dir, snapshot_id=snap["snapshot_id"])
    restored_bias = bundle.schedule_extra_arrays["aa_bias"]
    restored_mask = bundle.schedule_extra_arrays["allowed_aa_mask"]
    assert isinstance(restored_bias, MappingProxyType)
    assert isinstance(restored_mask, MappingProxyType)
    assert restored_bias["file"].dtype == np.float64
    assert np.array_equal(restored_bias["file"], bias_map["file"])
    assert np.array_equal(restored_mask["file"], mask_map["file"])

    # M3 deserialize_schedule_state verifies exact schedule_digest match!
    s0_restored = deserialize_schedule_state(
        bundle.schedule_state_host,
        aa_bias=restored_bias,
        allowed_aa_mask=restored_mask,
    )
    assert s0_restored.schedule_digest == s0.schedule_digest

    # Legacy v4 snapshot fallback (no schedule_arrays_layout key, flat global aa_bias in schedule_arrays.npz)
    legacy_dir = tmp_path / "n2_legacy_v4_snap"
    store_leg = JobStore.create_exclusive(legacy_dir, "run-n2-legacy")
    cfg_dig_leg = _populate_minimal_static_files(store_leg, ep)
    store_leg.write_commit(ev, distogram_file_refs={})
    global_b = np.linspace(-0.2, 0.2, 20, dtype=np.float32)
    sched_leg, rng_leg = make_valid_snapshot_schedule_and_rng(step_index=0, total_steps=0, root_seed=0)
    hd_leg = dataclasses.replace(
        hd,
        schedule_digest=sched_leg["schedule_digest"],
        rng_key_digest=rng_leg["rep_key_digest"],
        decision_digest="",
    )
    snap_leg = store_leg.write_snapshot(
        commit_seq=0,
        step_index=0,
        design_vars={"v_loop": np.zeros((4, 20), dtype=np.float32)},
        optimizer_state_host={"step": 0},
        schedule_state_host=sched_leg,
        schedule_extra_arrays=None,
        rng_state=rng_leg,
        hard_decision=hd_leg,
        parent_history_dicts=[candidate_eval_to_dict(ev)],
        final_eval_dict=candidate_eval_to_dict(ev),
        best_eval_dict=candidate_eval_to_dict(ev),
        compatibility={"v": 1},
        eval_protocol_digest=ep.eval_protocol_digest,
        alphabet_digest="a" * 64,
        precision_policy_digest=ep.precision_policy.policy_digest,
    )
    # Manually rewrite snapshot as a valid legacy v4 flat schedule_arrays.npz (without schedule_arrays_layout)
    snap_rel = snap_leg["manifest_relpath"]
    snap_path = legacy_dir / snap_rel
    snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
    sa_rel = "snapshots/snap_000000/schedule_arrays.npz"
    sa_sha, sa_meta = save_arrays_npz_atomic(legacy_dir / sa_rel, {"aa_bias": global_b})
    snap_doc.pop("schedule_arrays_layout", None)
    snap_doc.pop("integrity_digest", None)
    snap_doc["schedule_arrays_relpath"] = sa_rel
    snap_doc["schedule_arrays_meta"] = sa_meta
    snap_doc["file_hashes"][sa_rel] = sa_sha
    new_int_dig = sha256_canonical_json(snap_doc)
    snap_doc["integrity_digest"] = new_int_dig
    new_snap_sha = storage.atomic_write_json(snap_path, snap_doc)
    store_leg._snapshots[0]["manifest_sha256"] = new_snap_sha
    store_leg._snapshots[0]["integrity_digest"] = new_int_dig
    store_leg.publish_revision(
        run_status=RunStatus.STOPPED,
        config_digest=cfg_dig_leg,
        input_digest="b" * 64,
        eval_protocol_digest=ep.eval_protocol_digest,
        provenance={"p": 1},
        resumable=True,
        non_resumable_reasons=(),
        latest_commit_seq=0,
        num_commits=1,
    )
    store_leg.close()

    leg_bundle = load_and_verify_snapshot(run_dir=legacy_dir, snapshot_id=snap_leg["snapshot_id"])
    assert "aa_bias" in leg_bundle.schedule_extra_arrays
    assert np.array_equal(leg_bundle.schedule_extra_arrays["aa_bias"], global_b)


# ---------------------------------------------------------------------------
# Shared contract: single authoritative iter_manifest_indexed_artifacts rule
# ---------------------------------------------------------------------------

def test_a5_shared_iter_manifest_indexed_artifacts_single_rule(tmp_path: Path) -> None:
    from hallucination_lab.contracts import iter_manifest_indexed_artifacts

    sha_cfg = "1" * 64
    sha_blob = "2" * 64
    sha_c0 = "3" * 64
    sha_d0 = "4" * 64
    sha_o0 = "5" * 64
    sha_snap = "6" * 64
    blob_rel = problem_blob_relpath(sha_blob)

    manifest: dict[str, Any] = {
        "artifacts": {
            "static_files": {
                "config/resolved_config.json": sha_cfg,
                blob_rel: sha_blob,
            },
            "commits": [
                {
                    "commit_seq": 0,
                    "relpath": "commits/commit_000000.json",
                    "sha256": sha_c0,
                    "distogram_refs": {
                        "s0": {"relpath": "artifacts/distograms/s0_deadbeef.npz", "sha256": sha_d0},
                    },
                }
            ],
            "opt_steps": [
                {"source_step": 0, "relpath": "opt_steps/step_000000.json", "sha256": sha_o0},
            ],
            "distograms": {
                "artifacts/distograms/s0_deadbeef.npz": sha_d0,
            },
            "snapshots": [
                {"snapshot_id": "snap_000000", "manifest_relpath": "snapshots/snap_000000/snapshot.json", "manifest_sha256": sha_snap},
            ],
        },
        "final_result": {
            "candidate_eval": {
                "distogram_refs": {
                    "s0": {"relpath": "artifacts/distograms/s0_deadbeef.npz", "sha256": sha_d0},
                }
            }
        },
        "best_result": None,
    }

    items = iter_manifest_indexed_artifacts(manifest, phase="test.integrity")
    rels = [r for r, _, _ in items]
    assert "config/resolved_config.json" in rels
    assert blob_rel in rels
    assert "commits/commit_000000.json" in rels
    assert "opt_steps/step_000000.json" in rels
    assert "artifacts/distograms/s0_deadbeef.npz" in rels
    assert "snapshots/snap_000000/snapshot.json" in rels

    # Reject missing container key (e.g. missing snapshots)
    bad_missing = json.loads(json.dumps(manifest))
    bad_missing["artifacts"].pop("snapshots")
    with pytest.raises(HallucinationLabError) as ei:
        iter_manifest_indexed_artifacts(bad_missing, phase="test.integrity")
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY

    # Reject path traversal in static_files
    bad_trav = json.loads(json.dumps(manifest))
    bad_trav["artifacts"]["static_files"]["../escape.json"] = sha_cfg
    with pytest.raises(HallucinationLabError) as ei:
        iter_manifest_indexed_artifacts(bad_trav)
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY

    # Reject non-64-hex SHA
    bad_sha = json.loads(json.dumps(manifest))
    bad_sha["artifacts"]["static_files"]["config/resolved_config.json"] = "not-a-sha"
    with pytest.raises(HallucinationLabError) as ei:
        iter_manifest_indexed_artifacts(bad_sha)
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY

    # Reject non-canonical problem blob filename-vs-SHA mismatch
    bad_blob = json.loads(json.dumps(manifest))
    bad_blob["artifacts"]["static_files"][blob_rel] = "9" * 64
    with pytest.raises(HallucinationLabError) as ei:
        iter_manifest_indexed_artifacts(bad_blob)
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY

    # Reject cross-section conflicting SHA for the same distogram relpath
    bad_conflict = json.loads(json.dumps(manifest))
    bad_conflict["final_result"]["candidate_eval"]["distogram_refs"]["s0"]["sha256"] = "f" * 64
    with pytest.raises(HallucinationLabError) as ei:
        iter_manifest_indexed_artifacts(bad_conflict)
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY

    # Reject truncated distogram_ref (relpath without sha256)
    bad_trunc = json.loads(json.dumps(manifest))
    bad_trunc["artifacts"]["commits"][0]["distogram_refs"]["s0"].pop("sha256")
    with pytest.raises(HallucinationLabError) as ei:
        iter_manifest_indexed_artifacts(bad_trunc)
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY

    # Verify storage.load_run_state(verify_artifacts=True) enforces the same rule on disk
    run_dir = tmp_path / "a5_storage_verify"
    store = JobStore.create_exclusive(run_dir, "run-a5")
    _, _, ep, ev = _make_minimal_records()
    cfg_dig_a5 = _populate_minimal_static_files(store, ep)
    b_rel, _ = store.write_problem_blob(b"blob-content-a5")
    store.write_commit(ev, distogram_file_refs={})
    store.publish_revision(
        run_status=RunStatus.STOPPED,
        config_digest=cfg_dig_a5,
        input_digest="b" * 64,
        eval_protocol_digest=ep.eval_protocol_digest,
        provenance={"p": 1},
        resumable=True,
        non_resumable_reasons=(),
        latest_commit_seq=0,
        num_commits=1,
    )
    store.close()
    assert load_run_state(run_dir, verify_artifacts=True).run_status == RunStatus.STOPPED
    (run_dir / b_rel).unlink()
    with pytest.raises(HallucinationLabError) as ei_del:
        load_run_state(run_dir, verify_artifacts=True)
    assert ei_del.value.diagnostic.code == ErrorCode.INTEGRITY
