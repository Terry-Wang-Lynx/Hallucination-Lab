"""Targeted M4 v6 storage repair unit tests (storage.py).

Self-contained CPU-only tests with zero external archive dependencies.
Covers:
- Recursive confirmed-snapshot internal file completeness & integrity across
  load_run_state(verify_artifacts=True), verify_manifest_artifacts,
  verify_all_confirmed_snapshots, submit_control_request, and load_and_verify_snapshot
  without mutating damaged source directories or erasing historical committed records.
- Non-special-cased verification of EVERY snapshot internal file (tamper & deletion).
- Missing confirmed static artifact (config/problem_spec.json) rejected uniformly across
  status verification and stop control.
- Forged/re-signed snapshot manifests, missing required file_hashes entries, metadata
  mismatches, duplicate snapshot_id, cross-section SHA conflicts, path traversal/symlink
  escapes, non-canonical problem blobs, and manifest_relpath backup substitution.
- Strict M1 §5 CONTRACT > INTEGRITY precedence in submit_control_request for terminal,
  lost-owner, non-resumable, and active RUNNING runs.
- Zero eager NumPy/JAX/ml_dtypes/AF3 imports during recursive snapshot verification.
- Optimizer host state codec regression: exact tuple vs list preservation and explicit
  CONTRACT rejection of non-str/colliding mapping keys and unsupported leaf values.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from typing import Any

import ml_dtypes
import numpy as np
import pytest

from hallucination_lab.contracts import (
    CandidateEval,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    HardDecision,
    PrecisionPolicy,
    RequestStatus,
    RunStatus,
    SCHEMA_VERSION,
    iter_snapshot_indexed_artifacts,
    sha256_canonical_json,
)
from hallucination_lab.storage import (
    JobStore,
    candidate_eval_to_dict,
    eval_protocol_to_dict,
    load_and_verify_snapshot,
    load_run_state,
    submit_control_request,
    verify_all_confirmed_snapshots,
    verify_confirmed_snapshot_files,
    verify_manifest_artifacts,
)

SOURCE_ROOT = Path(__file__).resolve().parents[2]
_ALPHA_DIGEST = "a" * 64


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


def _chmod_tree_readonly(root: Path) -> None:
    for p in sorted(root.rglob("*"), reverse=True):
        if not p.is_symlink():
            mode = p.stat().st_mode
            p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    mode = root.stat().st_mode
    root.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _chmod_tree_writable(root: Path) -> None:
    if not root.exists():
        return
    root.chmod(root.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
    for p in sorted(root.rglob("*")):
        if not p.is_symlink():
            add_bits = stat.S_IWUSR | (stat.S_IXUSR if p.is_dir() else 0)
            p.chmod(p.stat().st_mode | add_bits)


def _resign_manifest_and_current(run_dir: Path, manifest: dict[str, Any]) -> None:
    """Rewrite current revision manifest and current.json with valid SHA-256 pointers."""
    current_path = run_dir / "current.json"
    pointer = json.loads(current_path.read_text(encoding="utf-8"))
    manifest_rel = str(pointer["manifest_relpath"])
    manifest_path = run_dir / manifest_rel
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    manifest_path.write_bytes(raw)
    pointer["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    ptr_raw = json.dumps(pointer, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    current_path.write_bytes(ptr_raw)


def _resign_snapshot_and_manifest(
    run_dir: Path,
    snap_id: str,
    snap_doc: dict[str, Any],
    *,
    recompute_integrity_digest: bool = True,
    update_manifest_sha: bool = True,
    update_manifest_integrity: bool = True,
) -> None:
    """Rewrite snapshot.json and optionally re-sign its entry in manifest + current.json."""
    body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    if recompute_integrity_digest:
        snap_doc["integrity_digest"] = sha256_canonical_json(body)
    snap_rel = f"snapshots/{snap_id}/snapshot.json"
    snap_path = run_dir / snap_rel
    raw = json.dumps(snap_doc, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    snap_path.write_bytes(raw)
    snap_sha = hashlib.sha256(raw).hexdigest()

    pointer = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / pointer["manifest_relpath"]).read_text(encoding="utf-8"))
    for entry in manifest["artifacts"]["snapshots"]:
        if entry.get("snapshot_id") == snap_id:
            if update_manifest_sha:
                entry["manifest_sha256"] = snap_sha
            if update_manifest_integrity:
                entry["integrity_digest"] = snap_doc["integrity_digest"]
    _resign_manifest_and_current(run_dir, manifest)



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


def _build_fixture_run(
    run_dir: Path,
    *,
    run_id: str = "run-v6-fixture",
    final_status: RunStatus = RunStatus.COMPLETED,
    keep_open: bool = False,
    resumable: bool = True,
    exportable: bool = True,
    snapshot_commits: tuple[int, ...] = (1,),
    include_opt_and_sched_arrays: bool = True,
    record_checkpoint_done: bool = True,
) -> tuple[JobStore | None, list[dict[str, Any]], EvalProtocol]:
    """Create a self-contained realistic job directory with full artifacts and confirmed snapshot(s)."""
    store = JobStore.create_exclusive(run_dir, run_id=run_id)
    try:
        pp = PrecisionPolicy.fp32_verification()
        proto = EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=pp,
            loss_id="test.v6.eval",
            loss_version="1.0.0",
            loss_params={"weight": 1.0},
            comparability_scope="v6_scope",
        )
        proto_dig = proto.eval_protocol_digest
        cfg_dig = _v8_write_valid_static_configs(store, proto, total_steps=1, state_ids=("s0",), design_vars={"v0": 2})
        store.write_problem_blob(b"v6-static-problem-blob-payload")

        cand0 = DiscreteCandidate(
            var_seqs={"v0": "AC"},
            state_chain_seqs={"s0": {"A": "AC"}},
            ligand_digests={"s0": {}},
            alphabet_digest=_ALPHA_DIGEST,
        )
        ev0 = CandidateEval(
            commit_seq=0,
            source_step=0,
            candidate=cand0,
            eval_score=2.0,
            eval_terms={"loss": 2.0},
            eval_direction="minimize",
            eval_protocol_digest=proto_dig,
            topology_digests={"s0": "t" * 64},
            atom_map_digests={"s0": "m" * 64},
            identity_digests={"s0": "i" * 64},
            distogram_refs={},
            cache_hit=False,
        )
        store.write_commit(ev0, distogram_file_refs={})

        cand1 = DiscreteCandidate(
            var_seqs={"v0": "AD"},
            state_chain_seqs={"s0": {"A": "AD"}},
            ligand_digests={"s0": {}},
            alphabet_digest=_ALPHA_DIGEST,
        )
        ev1 = CandidateEval(
            commit_seq=1,
            source_step=1,
            candidate=cand1,
            eval_score=1.5,
            eval_terms={"loss": 1.5},
            eval_direction="minimize",
            eval_protocol_digest=proto_dig,
            topology_digests={"s0": "t" * 64},
            atom_map_digests={"s0": "m" * 64},
            identity_digests={"s0": "j" * 64},
            distogram_refs={},
            cache_hit=False,
        )
        store.write_opt_step(0, _v8_valid_opt_step(0, opt_loss=1.75))
        store.write_commit(ev1, distogram_file_refs={})

        ev0_d = candidate_eval_to_dict(ev0)
        ev1_d = candidate_eval_to_dict(ev1)
        evals_by_seq = {0: (cand0, ev0_d, [ev0_d]), 1: (cand1, ev1_d, [ev0_d, ev1_d])}

        from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

        snaps: list[dict[str, Any]] = []
        for c_seq in snapshot_commits:
            c_cand, c_ev_d, c_hist = evals_by_seq[c_seq]
            opt_state: dict[str, Any] = {"step": c_seq, "meta_tuple": ("ok", c_seq)}
            sched_extra: dict[str, Any] | None = None
            if include_opt_and_sched_arrays:
                opt_state["momentum"] = np.full((2, 20), 0.25 + c_seq, dtype=np.float32)
                sched_extra = {
                    "aa_bias": {"v0": np.zeros((2, 20), dtype=np.float32)},
                    "allowed_aa_mask": {"v0": np.ones((2, 20), dtype=bool)},
                }
            sched_host, rng_host = make_valid_snapshot_schedule_and_rng(
                step_index=c_seq,
                total_steps=1,
                root_seed=0,
                aa_bias=sched_extra["aa_bias"] if sched_extra is not None else None,
                allowed_aa_mask=sched_extra["allowed_aa_mask"] if sched_extra is not None else None,
            )
            hd = HardDecision(
                step_index=c_seq,
                var_hard_aa_ids={"v0": (0, 2 if c_seq == 0 else 3)},
                discrete_candidate=c_cand,
                projection_mode="logits_argmax",
                schedule_digest=sched_host["schedule_digest"],
                rng_key_digest=rng_host["rep_key_digest"],
            )
            snap = store.write_snapshot(
                commit_seq=c_seq,
                step_index=c_seq,
                design_vars={"v0": np.full((2, 20), float(c_seq + 1), dtype=np.float32)},
                optimizer_state_host=opt_state,
                schedule_state_host=sched_host,
                schedule_extra_arrays=sched_extra,
                rng_state=rng_host,
                hard_decision=hd,
                parent_history_dicts=c_hist,
                final_eval_dict=c_ev_d,
                best_eval_dict=c_ev_d,
                compatibility={"extensions": {}},
                eval_protocol_digest=proto_dig,
                alphabet_digest=_ALPHA_DIGEST,
                precision_policy_digest=pp.policy_digest,
            )
            snaps.append(snap)

        ctrl_reqs: list[dict[str, Any]] = []
        if record_checkpoint_done and snaps:
            ctrl_reqs.append(
                {
                    "version": SCHEMA_VERSION,
                    "request_id": "ctl-histdone01",
                    "kind": "checkpoint",
                    "status": RequestStatus.DONE.value,
                    "created_at_utc": "2026-12-13T00:00:00.000Z",
                    "updated_at_utc": "2026-12-13T00:00:01.000Z",
                    "snapshot_id": snaps[-1]["snapshot_id"],
                    "commit_seq": snaps[-1]["commit_seq"],
                    "manifest_revision": 1,
                }
            )

        valid_scope_str = "completed" if final_status == RunStatus.COMPLETED else "stopped"
        store.publish_revision(
            run_status=final_status,
            config_digest=cfg_dig,
            input_digest="a" * 64,
            eval_protocol_digest=proto_dig,
            provenance={"fixture": "v6"},
            resumable=resumable,
            non_resumable_reasons=() if resumable else ("in_process_ext",),
            latest_commit_seq=1,
            num_commits=2,
            num_opt_steps=1,
            final_result={"version": SCHEMA_VERSION, "result_id": "res_final_1", "role": "final", "commit_seq": 1, "available": True, "comparability_scope": proto.comparability_scope, "valid_scope": valid_scope_str, "candidate_eval": ev1_d} if exportable else None,
            best_result={"version": SCHEMA_VERSION, "result_id": "res_best_1", "role": "best", "commit_seq": 1, "available": True, "comparability_scope": proto.comparability_scope, "valid_scope": valid_scope_str, "candidate_eval": ev1_d} if exportable else None,
            exportable=exportable,
            control_requests=ctrl_reqs,
        )
        if not keep_open:
            store.close()
            return None, snaps, proto
        return store, snaps, proto
    except Exception:
        store.close()
        raise


# ---------------------------------------------------------------------------
# 1. Tampered snapshot design_vars.npz
# ---------------------------------------------------------------------------

def test_v6_astra4_tampered_snapshot_design_vars_rejected_uniformly_without_mutation(tmp_path: Path) -> None:
    """Tampering snapshots/snap_000001/design_vars.npz
    (while leaving snapshot.json and manifest untouched) MUST fail INTEGRITY across ALL shared
    verification & control entrypoints, without mutating the damaged directory or erasing historical
    committed checkpoint DONE records on disk.
    """
    run_dir = tmp_path / "tampered_snap_v6"
    _, snaps, _ = _build_fixture_run(run_dir, run_id="run-astra4-dv")
    snap_id = snaps[0]["snapshot_id"]
    assert snap_id == "snap_000001"

    # Positive baseline before tampering
    ok_state = load_run_state(run_dir, verify_artifacts=True)
    assert ok_state.run_status == RunStatus.COMPLETED
    verified_map = verify_manifest_artifacts(run_dir, ok_state.manifest)
    assert f"snapshots/{snap_id}/design_vars.npz" in verified_map
    assert len(verify_all_confirmed_snapshots(run_dir, ok_state.manifest)) == 1
    ok_stop = submit_control_request(run_dir, "stop")
    assert ok_stop["already_terminal"] is True
    assert ok_stop["control_status"] == RequestStatus.DONE
    assert load_and_verify_snapshot(run_dir=run_dir, snapshot_id=snap_id).snapshot_id == snap_id

    # Corrupt one byte of design_vars.npz (leaving snapshot.json & manifest_r*.json intact)
    dv_rel = f"snapshots/{snap_id}/design_vars.npz"
    dv_path = run_dir / dv_rel
    raw = bytearray(dv_path.read_bytes())
    raw[-1] ^= 0xFF
    dv_path.write_bytes(bytes(raw))

    before_tree = _tree_snapshot(run_dir)
    _chmod_tree_readonly(run_dir)
    try:
        # 1. load_run_state(verify_artifacts=True) -> INTEGRITY
        with pytest.raises(HallucinationLabError) as exc_st:
            load_run_state(run_dir, verify_artifacts=True)
        assert exc_st.value.diagnostic.code == ErrorCode.INTEGRITY
        assert exc_st.value.diagnostic.field == dv_rel

        # 2. verify_manifest_artifacts -> INTEGRITY
        raw_state = load_run_state(run_dir, verify_artifacts=False)
        with pytest.raises(HallucinationLabError) as exc_vm:
            verify_manifest_artifacts(run_dir, raw_state.manifest, phase="export.integrity")
        assert exc_vm.value.diagnostic.code == ErrorCode.INTEGRITY
        assert exc_vm.value.diagnostic.phase == "export.integrity"
        assert exc_vm.value.diagnostic.field == dv_rel

        # 3. verify_all_confirmed_snapshots -> INTEGRITY
        with pytest.raises(HallucinationLabError) as exc_vs:
            verify_all_confirmed_snapshots(run_dir, raw_state.manifest, phase="check.stop")
        assert exc_vs.value.diagnostic.code == ErrorCode.INTEGRITY
        assert exc_vs.value.diagnostic.field == dv_rel

        # 4. submit_control_request("stop") -> INTEGRITY (never falsely returns DONE/COMPLETED, works on read-only dir)
        with pytest.raises(HallucinationLabError) as exc_stop:
            submit_control_request(run_dir, "stop")
        assert exc_stop.value.diagnostic.code == ErrorCode.INTEGRITY
        assert exc_stop.value.diagnostic.field == dv_rel

        # 5. load_and_verify_snapshot -> INTEGRITY (same single source of truth)
        with pytest.raises(HallucinationLabError) as exc_res:
            load_and_verify_snapshot(run_dir=run_dir, snapshot_id=snap_id)
        assert exc_res.value.diagnostic.code == ErrorCode.INTEGRITY
        assert exc_res.value.diagnostic.field == dv_rel

        # Historical committed DONE fact remains intact in raw manifest (zero rewrite), never erased
        assert any(
            r["kind"] == "checkpoint" and r["status"] == RequestStatus.DONE.value and r.get("snapshot_id") == snap_id
            for r in raw_state.control_requests
        )
    finally:
        _chmod_tree_writable(run_dir)

    assert _tree_snapshot(run_dir) == before_tree, "Verification/control must NEVER mutate damaged source directory"


# ---------------------------------------------------------------------------
# 2. Non-special-cased recursive verification across ALL internal snapshot files
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "internal_fname",
    [
        "design_vars.npz",
        "design_vars_meta.json",
        "optimizer_state.json",
        "optimizer_state_arrays.npz",
        "schedule_state.json",
        "schedule_arrays.npz",
        "rng_state.json",
        "hard_decision.json",
        "parent_history.json",
    ],
)
@pytest.mark.parametrize("damage_mode", ["tamper", "delete"])
def test_v6_astra4_every_snapshot_internal_file_checked_no_field_special_casing(
    tmp_path: Path,
    internal_fname: str,
    damage_mode: str,
) -> None:
    """Damaging or deleting ANY internal snapshot file (not just design_vars.npz) MUST fail
    INTEGRITY identically across status verification, manifest verification, stop control, and resume.
    """
    run_dir = tmp_path / f"run_{internal_fname.replace('.', '_')}_{damage_mode}"
    _, snaps, _ = _build_fixture_run(run_dir, run_id=f"run-all-{damage_mode}")
    snap_id = snaps[0]["snapshot_id"]
    rel = f"snapshots/{snap_id}/{internal_fname}"
    target = run_dir / rel
    assert target.is_file()

    if damage_mode == "tamper":
        raw = bytearray(target.read_bytes())
        raw[0] ^= 0xFF
        target.write_bytes(bytes(raw))
    else:
        target.unlink()

    before_tree = _tree_snapshot(run_dir)

    for fn in (
        lambda: load_run_state(run_dir, verify_artifacts=True),
        lambda: verify_manifest_artifacts(run_dir, load_run_state(run_dir, verify_artifacts=False).manifest),
        lambda: submit_control_request(run_dir, "stop"),
        lambda: load_and_verify_snapshot(run_dir=run_dir, snapshot_id=snap_id),
    ):
        with pytest.raises(HallucinationLabError) as exc:
            fn()
        assert exc.value.diagnostic.code == ErrorCode.INTEGRITY
        assert exc.value.diagnostic.field == rel

    assert _tree_snapshot(run_dir) == before_tree


# ---------------------------------------------------------------------------
# 3. Missing confirmed static config/problem_spec.json
# ---------------------------------------------------------------------------

def test_v6_astra4_missing_static_problem_spec_rejected_by_status_and_stop_control(tmp_path: Path) -> None:
    """Deleting config/problem_spec.json from a
    COMPLETED run MUST fail INTEGRITY across load_run_state(verify_artifacts=True),
    verify_manifest_artifacts, submit_control_request('stop'), and load_and_verify_snapshot.
    """
    run_dir = tmp_path / "missing_problem_spec_v6"
    _, snaps, _ = _build_fixture_run(run_dir, run_id="run-astra4-ps")
    snap_id = snaps[0]["snapshot_id"]

    (run_dir / "config" / "problem_spec.json").unlink()
    before_tree = _tree_snapshot(run_dir)

    for fn in (
        lambda: load_run_state(run_dir, verify_artifacts=True),
        lambda: verify_manifest_artifacts(run_dir, load_run_state(run_dir, verify_artifacts=False).manifest),
        lambda: submit_control_request(run_dir, "stop"),
        lambda: load_and_verify_snapshot(run_dir=run_dir, snapshot_id=snap_id),
    ):
        with pytest.raises(HallucinationLabError) as exc:
            fn()
        assert exc.value.diagnostic.code == ErrorCode.INTEGRITY
        assert exc.value.diagnostic.field == "config/problem_spec.json"

    assert _tree_snapshot(run_dir) == before_tree


# ---------------------------------------------------------------------------
# 4. Snapshot manifest schema, forged re-signing, conflicts, escapes & multi-snap
# ---------------------------------------------------------------------------

def test_v6_snapshot_manifest_tampering_schema_and_cross_section_conflicts(tmp_path: Path) -> None:
    """Forged/re-signed snapshot manifests, omitted required files, conflicts, escapes,
    duplicate snapshot IDs, non-canonical problem blobs, and backup substitution MUST all
    fail INTEGRITY in the shared verifier.
    """
    base_dir = tmp_path / "base_valid"
    _, snaps, _ = _build_fixture_run(base_dir, run_id="run-forged", snapshot_commits=(0, 1))
    snap0_id, snap1_id = snaps[0]["snapshot_id"], snaps[1]["snapshot_id"]

    # Positive control on multi-snapshot run
    base_state = load_run_state(base_dir, verify_artifacts=True)
    assert len(verify_all_confirmed_snapshots(base_dir, base_state.manifest)) == 2

    # (a) Tampered integrity_digest even with re-hashed manifest_sha256 in manifest
    d_a = tmp_path / "case_a_bad_digest"
    shutil.copytree(base_dir, d_a)
    snap_doc = json.loads((d_a / f"snapshots/{snap1_id}/snapshot.json").read_text(encoding="utf-8"))
    snap_doc["integrity_digest"] = "0" * 64
    _resign_snapshot_and_manifest(
        d_a, snap1_id, snap_doc, recompute_integrity_digest=False, update_manifest_sha=True, update_manifest_integrity=True
    )
    with pytest.raises(HallucinationLabError) as exc_a:
        load_run_state(d_a, verify_artifacts=True)
    assert exc_a.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_a.value.diagnostic.field == "snapshot.integrity_digest"

    # (b) Missing required internal file OR missing commit in file_hashes (fully re-signed)
    for missing_key in (f"snapshots/{snap1_id}/rng_state.json", "commits/commit_000000.json"):
        d_b = tmp_path / f"case_b_{missing_key.replace('/', '_')}"
        shutil.copytree(base_dir, d_b)
        sd = json.loads((d_b / f"snapshots/{snap1_id}/snapshot.json").read_text(encoding="utf-8"))
        sd["file_hashes"].pop(missing_key)
        _resign_snapshot_and_manifest(d_b, snap1_id, sd)
        with pytest.raises(HallucinationLabError) as exc_b:
            load_run_state(d_b, verify_artifacts=True)
        assert exc_b.value.diagnostic.code == ErrorCode.INTEGRITY
        assert exc_b.value.diagnostic.field == missing_key

    # (c) optimizer_arrays_relpath cleared to None while optimizer_arrays_meta remains non-empty (re-signed)
    d_c = tmp_path / "case_c_opt_arr_meta_mismatch"
    shutil.copytree(base_dir, d_c)
    sd_c = json.loads((d_c / f"snapshots/{snap1_id}/snapshot.json").read_text(encoding="utf-8"))
    sd_c["optimizer_arrays_relpath"] = None
    assert sd_c["optimizer_arrays_meta"]
    _resign_snapshot_and_manifest(d_c, snap1_id, sd_c)
    with pytest.raises(HallucinationLabError) as exc_c:
        load_run_state(d_c, verify_artifacts=True)
    assert exc_c.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_c.value.diagnostic.field == "snapshot.optimizer_arrays_relpath"

    # (d) Duplicate snapshot_id in manifest.artifacts.snapshots
    d_d = tmp_path / "case_d_dup_snap_id"
    shutil.copytree(base_dir, d_d)
    ptr_d = json.loads((d_d / "current.json").read_text(encoding="utf-8"))
    man_d = json.loads((d_d / ptr_d["manifest_relpath"]).read_text(encoding="utf-8"))
    man_d["artifacts"]["snapshots"].append(dict(man_d["artifacts"]["snapshots"][0]))
    _resign_manifest_and_current(d_d, man_d)
    with pytest.raises(HallucinationLabError) as exc_d:
        load_run_state(d_d, verify_artifacts=True)
    assert exc_d.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_d.value.diagnostic.field == "artifacts.snapshots"

    # (e) Cross-section SHA conflict between manifest static_files and snapshot.json file_hashes
    d_e = tmp_path / "case_e_cross_conflict"
    shutil.copytree(base_dir, d_e)
    sd_e = json.loads((d_e / f"snapshots/{snap1_id}/snapshot.json").read_text(encoding="utf-8"))
    sd_e["file_hashes"]["config/problem_spec.json"] = "9" * 64
    _resign_snapshot_and_manifest(d_e, snap1_id, sd_e)
    for fn_e in (
        lambda: load_run_state(d_e, verify_artifacts=True),
        lambda: load_and_verify_snapshot(run_dir=d_e, snapshot_id=snap1_id),
    ):
        with pytest.raises(HallucinationLabError) as exc_e:
            fn_e()
        assert exc_e.value.diagnostic.code == ErrorCode.INTEGRITY
        assert exc_e.value.diagnostic.field == "config/problem_spec.json"

    # (f1) Path traversal in snapshot.json file_hashes
    d_f1 = tmp_path / "case_f1_traversal"
    shutil.copytree(base_dir, d_f1)
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("outside", encoding="utf-8")
    sd_f1 = json.loads((d_f1 / f"snapshots/{snap1_id}/snapshot.json").read_text(encoding="utf-8"))
    sd_f1["file_hashes"]["../outside_secret.txt"] = hashlib.sha256(b"outside").hexdigest()
    _resign_snapshot_and_manifest(d_f1, snap1_id, sd_f1)
    with pytest.raises(HallucinationLabError) as exc_f1:
        load_run_state(d_f1, verify_artifacts=True)
    assert exc_f1.value.diagnostic.code == ErrorCode.INTEGRITY

    # (f2) Symlink inside snapshot directory escaping run_dir
    d_f2 = tmp_path / "case_f2_symlink_escape"
    shutil.copytree(base_dir, d_f2)
    sym_target = d_f2 / f"snapshots/{snap1_id}/escaped_link.txt"
    sym_target.symlink_to(outside)
    sd_f2 = json.loads((d_f2 / f"snapshots/{snap1_id}/snapshot.json").read_text(encoding="utf-8"))
    sd_f2["file_hashes"][f"snapshots/{snap1_id}/escaped_link.txt"] = hashlib.sha256(b"outside").hexdigest()
    _resign_snapshot_and_manifest(d_f2, snap1_id, sd_f2)
    with pytest.raises(HallucinationLabError) as exc_f2:
        load_run_state(d_f2, verify_artifacts=True)
    assert exc_f2.value.diagnostic.code == ErrorCode.INTEGRITY

    # (g) Non-canonical problem blob entry inside snapshot.json file_hashes
    d_g = tmp_path / "case_g_bad_blob"
    shutil.copytree(base_dir, d_g)
    bad_blob = d_g / "artifacts" / "problem_blobs" / "not_a_sha.bin"
    bad_blob.write_bytes(b"evil")
    sd_g = json.loads((d_g / f"snapshots/{snap1_id}/snapshot.json").read_text(encoding="utf-8"))
    sd_g["file_hashes"]["artifacts/problem_blobs/not_a_sha.bin"] = hashlib.sha256(b"evil").hexdigest()
    _resign_snapshot_and_manifest(d_g, snap1_id, sd_g)
    with pytest.raises(HallucinationLabError) as exc_g:
        load_run_state(d_g, verify_artifacts=True)
    assert exc_g.value.diagnostic.code == ErrorCode.INTEGRITY

    # (h) Backup substitution inside manifest (manifest_relpath != '<state_ref>/snapshot.json')
    d_h = tmp_path / "case_h_backup_manifest"
    shutil.copytree(base_dir, d_h)
    orig_snap = d_h / f"snapshots/{snap1_id}/snapshot.json"
    backup_snap = d_h / f"snapshots/{snap1_id}/backup.json"
    shutil.copy2(orig_snap, backup_snap)
    ptr_h = json.loads((d_h / "current.json").read_text(encoding="utf-8"))
    man_h = json.loads((d_h / ptr_h["manifest_relpath"]).read_text(encoding="utf-8"))
    man_h["artifacts"]["snapshots"][1]["manifest_relpath"] = f"snapshots/{snap1_id}/backup.json"
    _resign_manifest_and_current(d_h, man_h)
    with pytest.raises(HallucinationLabError) as exc_h:
        load_run_state(d_h, verify_artifacts=True)
    assert exc_h.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_h.value.diagnostic.field == "snapshot.manifest_relpath"

    # (i) Multi-snapshot run: snap_000000 intact, snap_000001 optimizer_state.json tampered -> whole run fails
    d_i = tmp_path / "case_i_second_snap_damaged"
    shutil.copytree(base_dir, d_i)
    opt_rel_1 = f"snapshots/{snap1_id}/optimizer_state.json"
    (d_i / opt_rel_1).write_text('{"step": 999}', encoding="utf-8")
    # snap_000000 alone is intact for direct verify_confirmed_snapshot_files,
    # but run-wide load_run_state(verify_artifacts=True) and stop control MUST reject snap_000001!
    raw_i = load_run_state(d_i, verify_artifacts=False)
    verify_confirmed_snapshot_files(d_i, raw_i.manifest, raw_i.manifest["artifacts"]["snapshots"][0])
    with pytest.raises(HallucinationLabError) as exc_i:
        load_run_state(d_i, verify_artifacts=True)
    assert exc_i.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_i.value.diagnostic.field == opt_rel_1
    with pytest.raises(HallucinationLabError) as exc_i_stop:
        submit_control_request(d_i, "stop")
    assert exc_i_stop.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_i_stop.value.diagnostic.field == opt_rel_1


# ---------------------------------------------------------------------------
# 5. submit_control_request: CONTRACT > INTEGRITY precedence & active run checks
# ---------------------------------------------------------------------------

def test_v6_submit_control_request_contract_precedence_and_active_run_integrity(tmp_path: Path) -> None:
    """Preserve M1 §5 CONTRACT > INTEGRITY ordering while rejecting damaged runs before
    claiming terminal DONE or mutating control/requests.json.
    """
    # 5a. Terminal run with damaged design_vars.npz: checkpoint -> CONTRACT, stop -> INTEGRITY
    d_term = tmp_path / "ctrl_terminal_damaged"
    _, snaps_t, _ = _build_fixture_run(d_term, run_id="run-ctrl-term", final_status=RunStatus.COMPLETED)
    dv_t = d_term / f"snapshots/{snaps_t[0]['snapshot_id']}/design_vars.npz"
    b = bytearray(dv_t.read_bytes())
    b[0] ^= 0xFF
    dv_t.write_bytes(bytes(b))

    with pytest.raises(HallucinationLabError) as exc_cp_term:
        submit_control_request(d_term, "checkpoint")
    assert exc_cp_term.value.diagnostic.code == ErrorCode.CONTRACT

    with pytest.raises(HallucinationLabError) as exc_st_term:
        submit_control_request(d_term, "stop")
    assert exc_st_term.value.diagnostic.code == ErrorCode.INTEGRITY

    # 5b. RUNNING job with lost owner + damaged snapshot: BOTH checkpoint and stop -> CONTRACT first
    d_lost = tmp_path / "ctrl_lost_damaged"
    _, snaps_l, _ = _build_fixture_run(
        d_lost,
        run_id="run-ctrl-lost",
        final_status=RunStatus.RUNNING,
        keep_open=False,  # closes .owner.lock -> liveness == "lost"
        exportable=False,
    )
    (d_lost / f"snapshots/{snaps_l[0]['snapshot_id']}/design_vars.npz").unlink()
    for kind in ("checkpoint", "stop"):
        with pytest.raises(HallucinationLabError) as exc_l:
            submit_control_request(d_lost, kind)
        assert exc_l.value.diagnostic.code == ErrorCode.CONTRACT

    # 5c. Active RUNNING job with resumable=False + missing problem_spec:
    #     checkpoint -> CONTRACT first; stop -> INTEGRITY without writing control/requests.json
    d_nonres = tmp_path / "ctrl_nonres_damaged"
    store_nr, _, _ = _build_fixture_run(
        d_nonres,
        run_id="run-ctrl-nonres",
        final_status=RunStatus.RUNNING,
        keep_open=True,
        resumable=False,
        exportable=False,
        snapshot_commits=(),
        record_checkpoint_done=False,
    )
    assert store_nr is not None
    try:
        (d_nonres / "config" / "problem_spec.json").unlink()
        req_file_nr = d_nonres / "control" / "requests.json"
        req_nr_bytes_before = req_file_nr.read_bytes()

        with pytest.raises(HallucinationLabError) as exc_nr_cp:
            submit_control_request(d_nonres, "checkpoint")
        assert exc_nr_cp.value.diagnostic.code == ErrorCode.CONTRACT
        assert req_file_nr.read_bytes() == req_nr_bytes_before

        with pytest.raises(HallucinationLabError) as exc_nr_st:
            submit_control_request(d_nonres, "stop")
        assert exc_nr_st.value.diagnostic.code == ErrorCode.INTEGRITY
        assert exc_nr_st.value.diagnostic.field == "config/problem_spec.json"
        assert req_file_nr.read_bytes() == req_nr_bytes_before
    finally:
        store_nr.close()

    # 5d. Active RUNNING (alive, resumable=True) job with confirmed snapshot:
    #     intact accepts checkpoint; after tampering design_vars.npz, checkpoint & stop both fail INTEGRITY
    #     without mutating control/requests.json!
    d_act = tmp_path / "ctrl_active_run"
    store_a, snaps_a, _ = _build_fixture_run(
        d_act,
        run_id="run-ctrl-active",
        final_status=RunStatus.RUNNING,
        keep_open=True,
        resumable=True,
        exportable=False,
        snapshot_commits=(0,),
    )
    assert store_a is not None
    try:
        cp_ok = submit_control_request(d_act, "checkpoint")
        assert cp_ok["control_status"] == RequestStatus.ACCEPTED
        assert cp_ok["deduplicated"] is False
        cp_dup = submit_control_request(d_act, "checkpoint")
        assert cp_dup["deduplicated"] is True
        assert cp_dup["control_request_id"] == cp_ok["control_request_id"]

        req_path_a = d_act / "control" / "requests.json"
        req_bytes_before = req_path_a.read_bytes()

        dv_rel_a = f"snapshots/{snaps_a[0]['snapshot_id']}/design_vars.npz"
        dv_path_a = d_act / dv_rel_a
        buf = bytearray(dv_path_a.read_bytes())
        buf[-1] ^= 0xFF
        dv_path_a.write_bytes(bytes(buf))

        for kind in ("checkpoint", "stop"):
            with pytest.raises(HallucinationLabError) as exc_act:
                submit_control_request(d_act, kind)
            assert exc_act.value.diagnostic.code == ErrorCode.INTEGRITY
            assert exc_act.value.diagnostic.field == dv_rel_a

        assert req_path_a.read_bytes() == req_bytes_before
    finally:
        store_a.close()


# ---------------------------------------------------------------------------
# 6. Zero eager NumPy / JAX / ml_dtypes / AF3 imports on recursive verification
# ---------------------------------------------------------------------------

def test_v6_recursive_snapshot_verification_zero_eager_numpy_jax_imports(tmp_path: Path) -> None:
    """Recursive snapshot verification in load_run_state(verify_artifacts=True),
    verify_manifest_artifacts, and submit_control_request MUST remain pure stdlib
    with zero NumPy, JAX, ml_dtypes, or alphafold3 imports.
    """
    ok_dir = tmp_path / "ok_lazy_check"
    _build_fixture_run(ok_dir, run_id="run-lazy-ok")

    bad_dir = tmp_path / "bad_lazy_check"
    shutil.copytree(ok_dir, bad_dir)
    dv = bad_dir / "snapshots" / "snap_000001" / "design_vars.npz"
    raw = bytearray(dv.read_bytes())
    raw[-1] ^= 0xFF
    dv.write_bytes(bytes(raw))

    probe = f"""
import sys
from pathlib import Path
from hallucination_lab import storage
from hallucination_lab.contracts import ErrorCode, HallucinationLabError

FORBIDDEN = ("numpy", "jax", "ml_dtypes", "alphafold3")
for m in FORBIDDEN:
    assert m not in sys.modules, f"Eager import on module load: {{m}}"

ok_dir = Path({str(ok_dir)!r})
st = storage.load_run_state(ok_dir, verify_artifacts=True)
verified = storage.verify_manifest_artifacts(ok_dir, st.manifest)
assert "snapshots/snap_000001/design_vars.npz" in verified
assert "snapshots/snap_000001/optimizer_state_arrays.npz" in verified
assert "snapshots/snap_000001/schedule_arrays.npz" in verified
stop_ok = storage.submit_control_request(ok_dir, "stop")
assert stop_ok["already_terminal"] is True

bad_dir = Path({str(bad_dir)!r})
try:
    storage.load_run_state(bad_dir, verify_artifacts=True)
    raise AssertionError("Expected INTEGRITY on bad_dir")
except HallucinationLabError as exc:
    assert exc.diagnostic.code == ErrorCode.INTEGRITY
    assert exc.diagnostic.field == "snapshots/snap_000001/design_vars.npz"

try:
    storage.submit_control_request(bad_dir, "stop")
    raise AssertionError("Expected INTEGRITY on bad_dir stop")
except HallucinationLabError as exc:
    assert exc.diagnostic.code == ErrorCode.INTEGRITY
    assert exc.diagnostic.field == "snapshots/snap_000001/design_vars.npz"

for m in FORBIDDEN:
    assert m not in sys.modules, f"Unexpected import during verification: {{m}}"
print("PURE_STDLIB_VERIFICATION_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SOURCE_ROOT / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_STDLIB_VERIFICATION_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 7. Optimizer host state codec regression (tuple vs list, non-str/colliding keys)
# ---------------------------------------------------------------------------

def test_v6_optimizer_host_codec_preserves_tuple_vs_list_and_rejects_non_str_or_unsupported_values(
    tmp_path: Path,
) -> None:
    """Confirm storage.py optimizer codec preserves exact tuple vs list types (including nested
    mixed structures, bfloat16/0-D arrays, and escaped __hl_opt_leaf__ dicts) and rejects
    non-str/colliding mapping keys or unsupported leaf types with CONTRACT before publishing.
    """
    run_dir = tmp_path / "opt_codec_roundtrip"
    store = JobStore.create_exclusive(run_dir, run_id="run-opt-codec")
    try:
        pp = PrecisionPolicy.fp32_verification()
        proto = EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=pp,
            loss_id="test.codec",
            loss_version="1.0.0",
            loss_params={},
            comparability_scope="codec_scope",
        )
        proto_dig = proto.eval_protocol_digest
        cfg_dig_codec = _v8_write_valid_static_configs(store, proto, total_steps=0, state_ids=("s0",), design_vars={"v0": 2})
        cand = DiscreteCandidate(
            var_seqs={"v0": "AC"},
            state_chain_seqs={"s0": {"A": "AC"}},
            ligand_digests={"s0": {}},
            alphabet_digest=_ALPHA_DIGEST,
        )
        ev0 = CandidateEval(
            commit_seq=0,
            source_step=0,
            candidate=cand,
            eval_score=1.0,
            eval_terms={"loss": 1.0},
            eval_direction="minimize",
            eval_protocol_digest=proto_dig,
            topology_digests={"s0": "t" * 64},
            atom_map_digests={"s0": "m" * 64},
            identity_digests={"s0": "i" * 64},
            distogram_refs={},
            cache_hit=False,
        )
        from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

        store.write_commit(ev0, distogram_file_refs={})
        sched_host, rng_host = make_valid_snapshot_schedule_and_rng(step_index=0, total_steps=0, root_seed=0)
        hd = HardDecision(
            step_index=0,
            var_hard_aa_ids={"v0": (0, 2)},
            discrete_candidate=cand,
            projection_mode="logits_argmax",
            schedule_digest=sched_host["schedule_digest"],
            rng_key_digest=rng_host["rep_key_digest"],
        )
        ev0_d = candidate_eval_to_dict(ev0)
        base_kwargs: dict[str, Any] = dict(
            commit_seq=0,
            step_index=0,
            design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
            schedule_state_host=sched_host,
            schedule_extra_arrays=None,
            rng_state=rng_host,
            hard_decision=hd,
            parent_history_dicts=[ev0_d],
            final_eval_dict=ev0_d,
            best_eval_dict=ev0_d,
            compatibility={"extensions": {}},
            eval_protocol_digest=proto_dig,
            alphabet_digest=_ALPHA_DIGEST,
            precision_policy_digest=pp.policy_digest,
        )

        # Negative cases MUST reject with CONTRACT without appending snapshot
        for bad_opt_state in (
            {1: "int_val", "1": "str_val"},
            {"nested": {2: "non_str_key"}},
            {"bad_set": {1, 2}},
            {"bad_bytes": b"raw"},
            {"bad_obj": object()},
        ):
            with pytest.raises(HallucinationLabError) as exc_bad:
                store.write_snapshot(optimizer_state_host=bad_opt_state, **base_kwargs)
            assert exc_bad.value.diagnostic.code == ErrorCode.CONTRACT
            assert store.snapshots == ()

        # Positive case: nested tuple vs list + 0-D scalar + bfloat16 + escaped tag key
        bf16_arr = np.asarray([1.5, -2.0], dtype=ml_dtypes.bfloat16)
        scalar_0d = np.asarray(3.25, dtype=np.float64)
        rich_state = {
            "tuple_root": ("alpha", (1, 2), [3, 4], bf16_arr),
            "list_root": [10, (20, 30), [40, scalar_0d]],
            "escaped_dict": {"__hl_opt_leaf__": "user_value", "k": (5,)},
        }
        snap_entry = store.write_snapshot(optimizer_state_host=rich_state, **base_kwargs)
        store.publish_revision(
            run_status=RunStatus.STOPPED,
            config_digest=cfg_dig_codec,
            input_digest="a" * 64,
            eval_protocol_digest=proto_dig,
            provenance={"fixture": "v6_codec"},
            resumable=True,
            non_resumable_reasons=(),
            latest_commit_seq=0,
            num_commits=1,
            num_opt_steps=0,
            stopped_early=True,
            stop_reason="codec_test",
            exportable=False,
        )
    finally:
        store.close()

    assert load_run_state(run_dir, verify_artifacts=True).run_status == RunStatus.STOPPED
    bundle = load_and_verify_snapshot(run_dir=run_dir, snapshot_id=snap_entry["snapshot_id"])
    dec = bundle.optimizer_state_host

    assert type(dec["tuple_root"]) is tuple
    assert dec["tuple_root"][0] == "alpha"
    assert type(dec["tuple_root"][1]) is tuple and dec["tuple_root"][1] == (1, 2)
    assert type(dec["tuple_root"][2]) is list and dec["tuple_root"][2] == [3, 4]
    assert str(dec["tuple_root"][3].dtype) == "bfloat16"
    assert np.array_equal(dec["tuple_root"][3].astype(np.float32), bf16_arr.astype(np.float32))

    assert type(dec["list_root"]) is list
    assert dec["list_root"][0] == 10
    assert type(dec["list_root"][1]) is tuple and dec["list_root"][1] == (20, 30)
    assert type(dec["list_root"][2]) is list
    assert dec["list_root"][2][1].shape == () and float(dec["list_root"][2][1]) == 3.25

    assert dec["escaped_dict"]["__hl_opt_leaf__"] == "user_value"
    assert type(dec["escaped_dict"]["k"]) is tuple and dec["escaped_dict"]["k"] == (5,)


# ---------------------------------------------------------------------------
# 8. Pure zero-I/O contracts.iter_snapshot_indexed_artifacts unit tests
# ---------------------------------------------------------------------------

def test_v6_contracts_iter_snapshot_indexed_artifacts_pure_rule_and_edge_cases(tmp_path: Path) -> None:
    """Verify contracts.iter_snapshot_indexed_artifacts enforces metadata, integrity_digest,
    canonical state_ref/manifest_relpath, required internal+config+commit+array files,
    safe relative paths, 64-hex SHAs, and canonical problem_blobs purely in memory (zero I/O).
    """
    run_dir = tmp_path / "pure_contract_rule"
    _, snaps, _ = _build_fixture_run(run_dir, run_id="run-pure-contract")
    snap_entry = dict(snaps[0])
    snap_id = snap_entry["snapshot_id"]
    snap_doc = json.loads((run_dir / snap_entry["manifest_relpath"]).read_text(encoding="utf-8"))

    # Positive control (pure in-memory, even after deleting the directory!)
    shutil.rmtree(run_dir)
    items = iter_snapshot_indexed_artifacts(
        snap_doc,
        snap_entry=snap_entry,
        expected_run_id="run-pure-contract",
        phase="export.integrity",
    )
    rel_map = {rel: sha for rel, sha, _lbl in items}
    assert f"snapshots/{snap_id}/design_vars.npz" in rel_map
    assert f"snapshots/{snap_id}/optimizer_state_arrays.npz" in rel_map
    assert f"snapshots/{snap_id}/schedule_arrays.npz" in rel_map
    assert "config/problem_spec.json" in rel_map
    assert "commits/commit_000000.json" in rel_map
    assert "commits/commit_000001.json" in rel_map
    assert all(rel == lbl for rel, _sha, lbl in items)

    # Reject bool commit_seq (True == 1 in Python)
    bad_bool_entry = dict(snap_entry, commit_seq=True)
    with pytest.raises(HallucinationLabError) as exc_bool:
        iter_snapshot_indexed_artifacts(snap_doc, snap_entry=bad_bool_entry, expected_run_id="run-pure-contract")
    assert exc_bool.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_bool.value.diagnostic.field == "snapshot.commit_seq"

    # Reject mismatched run_id
    with pytest.raises(HallucinationLabError) as exc_rid:
        iter_snapshot_indexed_artifacts(snap_doc, snap_entry=snap_entry, expected_run_id="other-run")
    assert exc_rid.value.diagnostic.code == ErrorCode.INTEGRITY

    # Reject non-canonical state_ref
    bad_state_entry = dict(snap_entry, state_ref="snapshots/other_dir", manifest_relpath="snapshots/other_dir/snapshot.json")
    with pytest.raises(HallucinationLabError) as exc_sr:
        iter_snapshot_indexed_artifacts(snap_doc, snap_entry=bad_state_entry, expected_run_id="run-pure-contract")
    assert exc_sr.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_sr.value.diagnostic.field == "snapshot.state_ref"

    # Reject backup manifest_relpath
    bad_rel_entry = dict(snap_entry, manifest_relpath=f"snapshots/{snap_id}/backup.json")
    with pytest.raises(HallucinationLabError) as exc_mr:
        iter_snapshot_indexed_artifacts(snap_doc, snap_entry=bad_rel_entry, expected_run_id="run-pure-contract")
    assert exc_mr.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_mr.value.diagnostic.field == "snapshot.manifest_relpath"

    # Reject schedule_arrays_relpath=None when schedule_arrays_meta is non-empty (re-signed)
    bad_sched_doc = json.loads(json.dumps(snap_doc))
    bad_sched_doc["schedule_arrays_relpath"] = None
    body_s = {k: v for k, v in bad_sched_doc.items() if k != "integrity_digest"}
    new_dig = sha256_canonical_json(body_s)
    bad_sched_doc["integrity_digest"] = new_dig
    bad_sched_entry = dict(snap_entry, integrity_digest=new_dig)
    with pytest.raises(HallucinationLabError) as exc_sm:
        iter_snapshot_indexed_artifacts(bad_sched_doc, snap_entry=bad_sched_entry, expected_run_id="run-pure-contract")
    assert exc_sm.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_sm.value.diagnostic.field == "snapshot.schedule_arrays_relpath"

    # Reject non-64-hex SHA inside file_hashes (re-signed)
    bad_sha_doc = json.loads(json.dumps(snap_doc))
    bad_sha_doc["file_hashes"][f"snapshots/{snap_id}/design_vars.npz"] = "not-a-valid-sha"
    body_h = {k: v for k, v in bad_sha_doc.items() if k != "integrity_digest"}
    dig_h = sha256_canonical_json(body_h)
    bad_sha_doc["integrity_digest"] = dig_h
    bad_sha_entry = dict(snap_entry, integrity_digest=dig_h)
    with pytest.raises(HallucinationLabError) as exc_sh:
        iter_snapshot_indexed_artifacts(bad_sha_doc, snap_entry=bad_sha_entry, expected_run_id="run-pure-contract")
    assert exc_sh.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_sh.value.diagnostic.field == f"snapshots/{snap_id}/design_vars.npz"
