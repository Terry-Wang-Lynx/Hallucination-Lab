"""Self-contained CPU unit tests for M4 v8 persistence integrity & reconciliation.

Covers (M1 §3-5, M1-core §4, PR1 §4.13):
- CE1: Planned schedule budget N vs actual updates/commits (COMPLETED=N updates + N+1 commits;
  premature COMPLETED with 0 < N rejected on write, read, stop, and export).
- CE2: Strict non-bool typing & canonical_typed_json_equal role/commit matching
  (source_step=False vs 0 rejected across contracts, storage, and reports; tampered final/best
  score rejected across status, stop, and export).
- CE3: Recomputed sha256_canonical_json(resolved_config.effective) == config_digest == manifest.
- CE4: Required static config files index/hash/identity (config/{resolved_config,problem_spec,
  schedule_spec,eval_protocol}.json dual deletion of file+index rejected everywhere).
- CE5 & CE6: Snapshot parent_history full-field prefix matching (non-best/non-final eval_terms
  tamper caught even after re-signing) + opt_steps [0..k-1] strict validation, while preserving
  snapshot loadability when parent records AFTER k are deleted.
- Single host schedule budget helper oracle parity against core/schedule.py across all 5 kinds,
  terminal_spec, N=0, and AdaptivePlateauSchedule.
- Positive boundaries: legal N=0 COMPLETED (0 updates, 1 commit, dual roles at 0), legal N>0
  COMPLETED, early STOPPED prefix k<=N (exportable and 0-commit non-exportable), FAILED/INTERRUPTED/
  RUNNING prefixes, M1 CONTRACT>INTEGRITY precedence for legitimate FAILED vs INTEGRITY for
  hand-damaged FAILED manifests, and resumed run global budget N without double-adding parent p.
- Staged-index reconciliation fault injection on JobStore.reconcile_staged_artifacts_to_committed()
  after write_commit->write_opt_step OSError, write_opt_step->interrupt before tracker advance,
  pre-rev-1 staged rollback, and real unwritable disk honesty (zero orphan deletion, immutable
  prior revisions, parent history untouched).
- Zero eager NumPy/JAX/ml_dtypes/AF3 imports across contracts, storage, and reports.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from hallucination_lab import contracts, reports, storage
from hallucination_lab.contracts import (
    CandidateEval,
    Diagnostic,
    DiscreteCandidate,
    DistogramOutput,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    HardDecision,
    PrecisionPolicy,
    RequestStatus,
    Result,
    RunStatus,
    SCHEMA_VERSION,
    compute_schedule_total_steps,
    resolve_planned_total_steps,
    sha256_canonical_json,
    validate_committed_manifest_semantics,
    validate_opt_step_record,
)
from hallucination_lab.storage import (
    JobStore,
    candidate_eval_to_dict,
    eval_protocol_to_dict,
    load_and_verify_opt_steps_prefix,
    load_and_verify_snapshot,
    load_run_state,
    result_to_dict,
    submit_control_request,
    verify_manifest_artifacts,
)


# ---------------------------------------------------------------------------
# Self-contained fixture helpers (no external fixture dependencies)
# ---------------------------------------------------------------------------

AF3_ALPHABET = tuple("ACDEFGHIKLMNPQRSTVWY")
AF3_ALPHABET_DIGEST = sha256_canonical_json(list(AF3_ALPHABET))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _tree_snapshot(root: Path) -> dict[str, tuple[str, str | None]]:
    snap: dict[str, tuple[str, str | None]] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            snap[rel] = ("symlink", os.readlink(p))
        elif p.is_dir():
            snap[rel] = ("dir", None)
        elif p.is_file():
            snap[rel] = ("file", _sha256_file(p))
    return snap


def _make_protocol() -> EvalProtocol:
    return EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=PrecisionPolicy.fp32_verification(),
        loss_id="v8_unit.pure_hard_loss",
        loss_version="1.0.0",
        loss_params={"weight": 1.0},
        comparability_scope="v8_unit.scope_v1",
    )


def _make_static_docs(
    *,
    proto: EvalProtocol,
    schedule_cfg: dict[str, Any],
    planned_total_steps: int | None = None,
    schedule_spec_digest: str | None = None,
    state_ids: tuple[str, ...] = ("state_0",),
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    effective: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "run": {"root_seed": 17},
        "schedule": copy.deepcopy(schedule_cfg),
    }
    cfg_digest = sha256_canonical_json(effective)
    resolved_cfg_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "config_digest": cfg_digest,
        "raw": copy.deepcopy(effective),
        "effective": effective,
        "sources": {"run.root_seed": "base"},
    }
    problem_spec_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "aa_alphabet": list(AF3_ALPHABET),
        "root_seed": 17,
        "init_mode": "normal",
        "init_std": 0.1,
        "init_sequence_logit": 0.0,
        "init_sequences": None,
        "init_vars": None,
        "init_vars_blob_rel": None,
        "design_vars": {"v0": 2},
        "states": [{"state_id": sid, "chains": []} for sid in state_ids],
        "allow_zero_design_vars": False,
    }
    schedule_spec_doc: dict[str, Any] = {"version": SCHEMA_VERSION, **copy.deepcopy(schedule_cfg)}
    if planned_total_steps is not None:
        schedule_spec_doc["planned_total_steps"] = planned_total_steps
    if schedule_spec_digest is not None:
        schedule_spec_doc["schedule_spec_digest"] = schedule_spec_digest
    return resolved_cfg_doc, problem_spec_doc, schedule_spec_doc, cfg_digest


def _make_opt_step_payload(step_idx: int, *, opt_loss: float = 0.5) -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "source_step": step_idx,
        "commit_seq": step_idx + 1,
        "opt_loss": float(opt_loss),
        "opt_terms": {"contact_mse": float(opt_loss), "aux": 0.1},
        "phase_id": "p0",
        "seq_rep_mode": "soft",
        "atomic_feature_mode": "dynamic_argmax",
        "recycle_count": 0,
        "grad_record": None,
    }


def _make_candidate_eval(
    *,
    proto: EvalProtocol,
    seq_idx: int,
    score: float,
    aux_term: float = 0.0,
    state_ids: tuple[str, ...] = ("state_0",),
) -> tuple[DiscreteCandidate, CandidateEval, dict[str, DistogramOutput]]:
    aa_pair = ("AC", "AD", "AE", "AF", "AG", "AH", "AI")[seq_idx % 7]
    cand = DiscreteCandidate(
        var_seqs={"v0": aa_pair},
        state_chain_seqs={sid: {"A": aa_pair} for sid in state_ids},
        ligand_digests={sid: {} for sid in state_ids},
        alphabet_digest=AF3_ALPHABET_DIGEST,
    )
    distos: dict[str, DistogramOutput] = {}
    for s_i, sid in enumerate(state_ids):
        logits = np.full((2, 2, 64), float(seq_idx + s_i) * 0.01, dtype=np.float32)
        distos[sid] = DistogramOutput(
            logits=logits,
            probs=np.full((2, 2, 64), 1.0 / 64.0, dtype=np.float32),
            bin_edges=np.linspace(2.3125, 21.6875, 63, dtype=np.float32),
            contact_probs=np.full((2, 2), 19.0 / 64.0, dtype=np.float32),
            pair_valid_mask=np.ones((2, 2), dtype=bool),
            topology_digest="t" * 64,
            atom_map_digest="a" * 64,
            identity_digest="i" * 64,
        )
    ev = CandidateEval(
        commit_seq=seq_idx,
        source_step=seq_idx,
        candidate=cand,
        eval_score=float(score),
        eval_terms={"main": float(score), "aux": float(aux_term)},
        eval_direction="minimize",
        eval_protocol_digest=proto.eval_protocol_digest,
        topology_digests={sid: "t" * 64 for sid in state_ids},
        atom_map_digests={sid: "a" * 64 for sid in state_ids},
        identity_digests={sid: "i" * 64 for sid in state_ids},
        distogram_refs={},
        cache_hit=False,
    )
    return cand, ev, distos


def _resign_manifest(run_dir: Path, manifest: dict[str, Any]) -> None:
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    m_rel = str(ptr["manifest_relpath"])
    m_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    (run_dir / m_rel).write_bytes(m_bytes)
    m_sha = _sha256_bytes(m_bytes)
    ptr["manifest_sha256"] = m_sha
    ptr["run_status"] = manifest["run_status"]
    ptr["revision"] = manifest["revision"]
    (run_dir / "current.json").write_bytes((json.dumps(ptr, sort_keys=True, indent=2) + "\n").encode("utf-8"))


def _resign_snapshot_and_manifest(run_dir: Path, snap_id: str) -> None:
    snap_rel = f"snapshots/{snap_id}/snapshot.json"
    snap_path = run_dir / snap_rel
    snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
    for rel in list(snap_doc["file_hashes"].keys()):
        snap_doc["file_hashes"][rel] = _sha256_file(run_dir / rel)
    body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    snap_doc["integrity_digest"] = sha256_canonical_json(body)
    snap_bytes = (json.dumps(snap_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
    snap_path.write_bytes(snap_bytes)
    snap_sha = _sha256_bytes(snap_bytes)

    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / ptr["manifest_relpath"]).read_text(encoding="utf-8"))
    for rel in list(man["artifacts"]["static_files"].keys()):
        if (run_dir / rel).is_file():
            man["artifacts"]["static_files"][rel] = _sha256_file(run_dir / rel)
    for c_entry in man["artifacts"]["commits"]:
        c_entry["sha256"] = _sha256_file(run_dir / c_entry["relpath"])
    for o_entry in man["artifacts"]["opt_steps"]:
        o_entry["sha256"] = _sha256_file(run_dir / o_entry["relpath"])
    for s_entry in man["artifacts"]["snapshots"]:
        if s_entry["snapshot_id"] == snap_id:
            s_entry["manifest_sha256"] = snap_sha
            s_entry["integrity_digest"] = snap_doc["integrity_digest"]
    _resign_manifest(run_dir, man)


def _build_complete_run(
    run_dir: Path,
    *,
    run_id: str = "run-v8-01",
    schedule_cfg: dict[str, Any] | None = None,
    planned_total_steps: int | None = None,
    scores: tuple[float, ...] = (1.0, 2.0, 1.5, 1.8),
    run_status: RunStatus = RunStatus.COMPLETED,
    exportable: bool = True,
    snapshot_at_seq: int | None = None,
    parent_ref: dict[str, Any] | None = None,
    stop_reason: str | None = None,
    num_opt_steps_override: int | None = None,
) -> tuple[EvalProtocol, dict[str, Any]]:
    proto = _make_protocol()
    if schedule_cfg is None:
        n_steps = max(0, len(scores) - 1)
        if n_steps == 0:
            schedule_cfg = {"kind": "constant", "total_steps": 0, "mode": "hard", "soft_weight": 0.0, "hard_weight": 1.0}
        else:
            schedule_cfg = {"kind": "phased", "phases": [{"phase_id": "p0", "steps": n_steps, "mode": "soft"}], "terminal_rule": "last_phase_end"}
    resolved_cfg, prob_doc, sched_doc, cfg_dig = _make_static_docs(
        proto=proto,
        schedule_cfg=schedule_cfg,
        planned_total_steps=planned_total_steps,
    )
    store = JobStore.create_exclusive(run_dir, run_id=run_id)
    try:
        store.write_static_json("config/resolved_config.json", resolved_cfg)
        store.write_static_json("config/problem_spec.json", prob_doc)
        store.write_static_json("config/schedule_spec.json", sched_doc)
        store.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))

        evals: list[CandidateEval] = []
        drefs_list: list[dict[str, dict[str, Any]]] = []
        commit_dicts: list[dict[str, Any]] = []
        snap_entry: dict[str, Any] | None = None

        for seq, sc in enumerate(scores):
            cand, ev, distos = _make_candidate_eval(proto=proto, seq_idx=seq, score=sc, aux_term=float(seq) * 0.25)
            drefs = {
                sid: store.save_distogram_artifact(
                    sid, d, seq_digest=cand.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
                )
                for sid, d in distos.items()
            }
            store.write_commit(ev, distogram_file_refs=drefs)
            if seq >= 1:
                store.write_opt_step(seq - 1, _make_opt_step_payload(seq - 1, opt_loss=sc))
            evals.append(ev)
            drefs_list.append(drefs)
            commit_dicts.append(candidate_eval_to_dict(ev, distogram_file_refs=drefs))

            if snapshot_at_seq is not None and seq == snapshot_at_seq:
                from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

                best_so_far_idx = min(range(len(evals)), key=lambda i: (evals[i].eval_score, i))
                snap_total_steps = contracts.resolve_planned_total_steps(
                    sched_doc, effective_schedule_cfg=schedule_cfg
                )
                sched_host, rng_host = make_valid_snapshot_schedule_and_rng(
                    step_index=seq,
                    total_steps=snap_total_steps,
                    root_seed=int(prob_doc["root_seed"]),
                )
                hd = HardDecision(
                    step_index=seq,
                    var_hard_aa_ids={"v0": np.asarray([0, 1], dtype=np.int32)},
                    discrete_candidate=cand,
                    projection_mode="logits_argmax",
                    schedule_digest=sched_host["schedule_digest"],
                    rng_key_digest=rng_host["rep_key_digest"],
                )
                snap_entry = store.write_snapshot(
                    commit_seq=seq,
                    step_index=seq,
                    design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
                    optimizer_state_host={"count": seq},
                    schedule_state_host=sched_host,
                    schedule_extra_arrays=None,
                    rng_state=rng_host,
                    hard_decision=hd,
                    parent_history_dicts=list(commit_dicts),
                    final_eval_dict=commit_dicts[-1],
                    best_eval_dict=commit_dicts[best_so_far_idx],
                    compatibility={"extensions": {}},
                    eval_protocol_digest=proto.eval_protocol_digest,
                    alphabet_digest=AF3_ALPHABET_DIGEST,
                    precision_policy_digest=proto.precision_policy.policy_digest,
                )

        final_res_dict: dict[str, Any] | None = None
        best_res_dict: dict[str, Any] | None = None
        if evals and (run_status == RunStatus.COMPLETED or (run_status == RunStatus.STOPPED and exportable)):
            best_idx = min(range(len(evals)), key=lambda i: (evals[i].eval_score, i))
            vscope = "completed" if run_status == RunStatus.COMPLETED else "stopped"
            final_res = Result(
                result_id=f"res_final_{evals[-1].commit_seq}",
                role="final",
                commit_seq=evals[-1].commit_seq,
                candidate_eval=evals[-1],
                comparability_scope=proto.comparability_scope,
                available=True,
                valid_scope=vscope,
            )
            best_res = Result(
                result_id=f"res_best_{evals[best_idx].commit_seq}",
                role="best",
                commit_seq=evals[best_idx].commit_seq,
                candidate_eval=evals[best_idx],
                comparability_scope=proto.comparability_scope,
                available=True,
                valid_scope=vscope,
            )
            final_res_dict = result_to_dict(final_res, distogram_file_refs=drefs_list[-1])
            best_res_dict = result_to_dict(best_res, distogram_file_refs=drefs_list[best_idx])

        n_commits = len(evals)
        n_opt = max(0, n_commits - 1) if num_opt_steps_override is None else num_opt_steps_override
        store.publish_revision(
            run_status=run_status,
            config_digest=cfg_dig,
            input_digest="d" * 64,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "v8_unit"},
            resumable=(snap_entry is not None),
            non_resumable_reasons=() if snap_entry is not None else ("no_snapshots",),
            parent_ref=parent_ref,
            latest_commit_seq=(n_commits - 1) if n_commits >= 1 else None,
            num_commits=n_commits,
            num_opt_steps=n_opt,
            final_result=final_res_dict,
            best_result=best_res_dict,
            results_status_note=run_status.value.lower(),
            stopped_early=(run_status == RunStatus.STOPPED),
            stop_reason=stop_reason if stop_reason is not None else ("stop_requested" if run_status == RunStatus.STOPPED else None),
            exportable=exportable,
            elapsed_seconds=0.05,
            control_requests=[],
        )
    finally:
        store.close()
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / ptr["manifest_relpath"]).read_text(encoding="utf-8"))
    return proto, man


# ---------------------------------------------------------------------------
# 1. CE1: Planned schedule budget N vs actual prefix (COMPLETED=N updates + N+1 commits)
# ---------------------------------------------------------------------------

def test_v8_ce1_premature_completed_rejected_on_write_read_stop_and_export(tmp_path: Path) -> None:
    """Planned N=5 updates with only commit_0 (0 updates) MUST fail INTEGRITY everywhere."""
    sched_5 = {"kind": "phased", "phases": [{"phase_id": "p0", "steps": 5, "mode": "soft"}], "terminal_rule": "last_phase_end"}
    proto = _make_protocol()
    resolved_cfg, prob_doc, sched_doc, cfg_dig = _make_static_docs(
        proto=proto, schedule_cfg=sched_5, planned_total_steps=5
    )

    # 1a. Write-side: JobStore.publish_revision rejects premature COMPLETED BEFORE touching current.json
    d_write = tmp_path / "ce1_write"
    st = JobStore.create_exclusive(d_write, run_id="run-ce1-write")
    try:
        st.write_static_json("config/resolved_config.json", resolved_cfg)
        st.write_static_json("config/problem_spec.json", prob_doc)
        st.write_static_json("config/schedule_spec.json", sched_doc)
        st.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))
        cand, ev0, distos = _make_candidate_eval(proto=proto, seq_idx=0, score=1.0)
        dref = {"state_0": st.save_distogram_artifact("state_0", distos["state_0"], seq_digest=cand.seq_digest, eval_protocol_digest=proto.eval_protocol_digest)}
        st.write_commit(ev0, distogram_file_refs=dref)
        rf = Result(result_id="rf0", role="final", commit_seq=0, candidate_eval=ev0, comparability_scope=proto.comparability_scope, available=True, valid_scope="completed")
        rb = Result(result_id="rb0", role="best", commit_seq=0, candidate_eval=ev0, comparability_scope=proto.comparability_scope, available=True, valid_scope="completed")
        with pytest.raises(HallucinationLabError) as ei_pub:
            st.publish_revision(
                run_status=RunStatus.COMPLETED,
                config_digest=cfg_dig,
                input_digest="d" * 64,
                eval_protocol_digest=proto.eval_protocol_digest,
                provenance={"source": "v8_unit"},
                resumable=False,
                non_resumable_reasons=("no_snapshots",),
                latest_commit_seq=0,
                num_commits=1,
                num_opt_steps=0,
                final_result=result_to_dict(rf, distogram_file_refs=dref),
                best_result=result_to_dict(rb, distogram_file_refs=dref),
                stopped_early=False,
                exportable=True,
                control_requests=[],
            )
        assert ei_pub.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_pub.value.diagnostic.field == "num_opt_steps"
        assert not (d_write / "current.json").exists()
        assert list((d_write / "revisions").iterdir()) == []
    finally:
        st.close()

    # 1b. Read/stop/export-side: forge a valid N=0 COMPLETED run then swap config to N=5 (re-signed)
    d_read = tmp_path / "ce1_read"
    _build_complete_run(d_read, run_id="run-ce1-read", scores=(1.0,))
    ptr = json.loads((d_read / "current.json").read_text(encoding="utf-8"))
    man = json.loads((d_read / ptr["manifest_relpath"]).read_text(encoding="utf-8"))
    # Rewrite resolved_config + schedule_spec to N=5 and re-sign manifest
    (d_read / "config/resolved_config.json").write_bytes((json.dumps(resolved_cfg, sort_keys=True, indent=2) + "\n").encode())
    (d_read / "config/schedule_spec.json").write_bytes((json.dumps(sched_doc, sort_keys=True, indent=2) + "\n").encode())
    man["config_digest"] = cfg_dig
    man["artifacts"]["static_files"]["config/resolved_config.json"] = _sha256_file(d_read / "config/resolved_config.json")
    man["artifacts"]["static_files"]["config/schedule_spec.json"] = _sha256_file(d_read / "config/schedule_spec.json")
    _resign_manifest(d_read, man)
    snap_before = _tree_snapshot(d_read)

    with pytest.raises(HallucinationLabError) as ei_st:
        load_run_state(d_read, verify_artifacts=True)
    assert ei_st.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_st.value.diagnostic.field == "num_opt_steps"

    with pytest.raises(HallucinationLabError) as ei_stop:
        submit_control_request(d_read, "stop")
    assert ei_stop.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as ei_rep:
        reports.verify_exportable_run(run_dir=d_read, manifest=man, export_format="json")
    assert ei_rep.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_rep.value.diagnostic.field == "num_opt_steps"
    assert _tree_snapshot(d_read) == snap_before

    # 1c. STOPPED / FAILED / RUNNING with prefix > N MUST also fail INTEGRITY
    for st_val in (RunStatus.STOPPED, RunStatus.FAILED, RunStatus.INTERRUPTED, RunStatus.RUNNING):
        m_over = copy.deepcopy(man)
        m_over["run_status"] = st_val.value
        m_over["is_terminal"] = st_val in (RunStatus.STOPPED, RunStatus.FAILED, RunStatus.INTERRUPTED)
        m_over["stopped_early"] = (st_val == RunStatus.STOPPED)
        m_over["exportable"] = False
        m_over["final_result"] = None
        m_over["best_result"] = None
        m_over["num_commits"] = 3
        m_over["latest_commit_seq"] = 2
        m_over["num_opt_steps"] = 2
        with pytest.raises(HallucinationLabError) as ei_ov:
            validate_committed_manifest_semantics(m_over, planned_total_steps=1, phase="test")
        assert ei_ov.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 2. CE2: Strict non-bool typing & canonical_typed_json_equal role verification
# ---------------------------------------------------------------------------

def test_v8_ce2_bool_source_step_and_tampered_role_score_rejected_everywhere(tmp_path: Path) -> None:
    """source_step=False vs 0, bool recycle_count, int cache_hit, and tampered role score MUST fail INTEGRITY."""
    d_bool = tmp_path / "ce2_bool"
    _, man = _build_complete_run(d_bool, run_id="run-ce2-bool", scores=(1.0,))
    m_bool = copy.deepcopy(man)
    m_bool["final_result"]["candidate_eval"]["source_step"] = False
    _resign_manifest(d_bool, m_bool)
    before = _tree_snapshot(d_bool)

    for fn in (
        lambda: validate_committed_manifest_semantics(m_bool, phase="test"),
        lambda: load_run_state(d_bool, verify_artifacts=False),
        lambda: load_run_state(d_bool, verify_artifacts=True),
        lambda: submit_control_request(d_bool, "stop"),
        lambda: reports.verify_exportable_run(run_dir=d_bool, manifest=m_bool, export_format="json"),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            fn()
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
    assert _tree_snapshot(d_bool) == before

    # Tampered final_result.candidate_eval.eval_score (re-signed manifest) -> rejected by status, stop & export (B3a!)
    d_score = tmp_path / "ce2_score"
    _, man2 = _build_complete_run(d_score, run_id="run-ce2-score", scores=(1.0, 0.5))
    m_score = copy.deepcopy(man2)
    m_score["final_result"]["candidate_eval"]["eval_score"] = -99.0
    _resign_manifest(d_score, m_score)
    before2 = _tree_snapshot(d_score)

    for fn in (
        lambda: load_run_state(d_score, verify_artifacts=True),
        lambda: submit_control_request(d_score, "stop"),
        lambda: reports.verify_exportable_run(run_dir=d_score, manifest=m_score, export_format="json"),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            fn()
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
    assert _tree_snapshot(d_score) == before2

    # Bool recycle_count in EvalProtocol and int cache_hit in CandidateEval
    ep_doc = json.loads((d_score / "config/eval_protocol.json").read_text(encoding="utf-8"))
    ep_bool = copy.deepcopy(ep_doc)
    ep_bool["recycle_count"] = False
    with pytest.raises(HallucinationLabError) as ei_ep:
        contracts.reconstruct_eval_protocol_strict(ep_bool)
    assert ei_ep.value.diagnostic.code == ErrorCode.INTEGRITY

    ce_doc = copy.deepcopy(man2["final_result"]["candidate_eval"])
    ce_doc["cache_hit"] = 1
    with pytest.raises(HallucinationLabError) as ei_ce:
        contracts.reconstruct_candidate_eval_strict(ce_doc)
    assert ei_ce.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 3. CE3: Recomputed resolved_config.effective digest
# ---------------------------------------------------------------------------

def test_v8_ce3_tampered_resolved_config_effective_recomputed_digest_rejected(tmp_path: Path) -> None:
    """Mutating resolved_config.effective while keeping stale config_digest MUST fail INTEGRITY."""
    d = tmp_path / "ce3_effective"
    _, man = _build_complete_run(d, run_id="run-ce3", scores=(1.0, 0.8), snapshot_at_seq=1)
    rc_path = d / "config/resolved_config.json"
    rc = json.loads(rc_path.read_text(encoding="utf-8"))
    rc["effective"]["run"]["root_seed"] = 99999  # stale config_digest!
    rc_path.write_bytes((json.dumps(rc, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    _resign_snapshot_and_manifest(d, "snap_000001")
    man_re = json.loads((d / json.loads((d / "current.json").read_text())["manifest_relpath"]).read_text())
    before = _tree_snapshot(d)

    for fn in (
        lambda: load_run_state(d, verify_artifacts=True),
        lambda: submit_control_request(d, "stop"),
        lambda: load_and_verify_snapshot(run_dir=d, snapshot_id="snap_000001"),
        lambda: reports.verify_exportable_run(run_dir=d, manifest=man_re, export_format="json"),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            fn()
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei.value.diagnostic.field == "config_digest"
    assert _tree_snapshot(d) == before


# ---------------------------------------------------------------------------
# 4. CE4: Dual deletion of config/problem_spec.json & config/schedule_spec.json
# ---------------------------------------------------------------------------

def test_v8_ce4_dual_deletion_of_required_static_configs_rejected_everywhere(tmp_path: Path) -> None:
    """Deleting BOTH files and manifest.artifacts.static_files entries for problem_spec & schedule_spec MUST fail INTEGRITY."""
    d = tmp_path / "ce4_dual_del"
    _, man = _build_complete_run(d, run_id="run-ce4", scores=(1.0, 0.8))
    (d / "config/problem_spec.json").unlink()
    (d / "config/schedule_spec.json").unlink()
    m_del = copy.deepcopy(man)
    m_del["artifacts"]["static_files"].pop("config/problem_spec.json", None)
    m_del["artifacts"]["static_files"].pop("config/schedule_spec.json", None)
    _resign_manifest(d, m_del)
    before = _tree_snapshot(d)

    for fn in (
        lambda: validate_committed_manifest_semantics(m_del, phase="test"),
        lambda: load_run_state(d, verify_artifacts=False),
        lambda: load_run_state(d, verify_artifacts=True),
        lambda: submit_control_request(d, "stop"),
        lambda: reports.verify_exportable_run(run_dir=d, manifest=m_del, export_format="json"),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            fn()
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei.value.diagnostic.field == "artifacts.static_files"
    assert _tree_snapshot(d) == before

    # Also rejecting mutated schedule_spec.json disagreeing with effective.schedule
    d_mis = tmp_path / "ce4_sched_mismatch"
    _build_complete_run(d_mis, run_id="run-ce4-mis", scores=(1.0, 0.8))
    sp_path = d_mis / "config/schedule_spec.json"
    sp = json.loads(sp_path.read_text(encoding="utf-8"))
    sp["phases"][0]["phase_id"] = "tampered_phase"
    sp_path.write_bytes((json.dumps(sp, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    ptr = json.loads((d_mis / "current.json").read_text(encoding="utf-8"))
    man_mis = json.loads((d_mis / ptr["manifest_relpath"]).read_text(encoding="utf-8"))
    man_mis["artifacts"]["static_files"]["config/schedule_spec.json"] = _sha256_file(sp_path)
    _resign_manifest(d_mis, man_mis)

    with pytest.raises(HallucinationLabError) as ei_m1:
        load_run_state(d_mis, verify_artifacts=True)
    assert ei_m1.value.diagnostic.code == ErrorCode.INTEGRITY
    with pytest.raises(HallucinationLabError) as ei_m2:
        reports.verify_exportable_run(run_dir=d_mis, manifest=man_mis, export_format="json")
    assert ei_m2.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 5. CE5 & CE6: Snapshot parent_history full-field prefix & opt_steps [0..k-1]
# ---------------------------------------------------------------------------

def test_v8_ce5_ce6_snapshot_prefix_verification_and_post_k_independence(tmp_path: Path) -> None:
    """Snapshot verifies full parent_history [0..k] + opt_steps [0..k-1] without requiring records after k."""
    # Base run: N=3 (commits 0, 1, 2, 3), snapshot at k=2.
    # Scores: c0=1.0 (best!), c1=2.0 (non-best, non-final!), c2=1.5 (snap final), c3=1.8 (post-k)
    d_base = tmp_path / "base_snap_run"
    _build_complete_run(
        d_base,
        run_id="run-snap-base",
        scores=(1.0, 2.0, 1.5, 1.8),
        snapshot_at_seq=2,
    )

    # Positive control: intact snapshot loads cleanly
    bundle_ok = load_and_verify_snapshot(run_dir=d_base, snapshot_id="snap_000002")
    assert len(bundle_ok.parent_history) == 3
    assert bundle_ok.snapshot_final_eval.commit_seq == 2
    assert bundle_ok.snapshot_best_eval.commit_seq == 0

    # Positive boundary: deleting parent records AFTER k=2 (commit_000003 & step_000002) MUST STILL LOAD snap_000002!
    d_post_k = tmp_path / "post_k_deleted"
    shutil.copytree(d_base, d_post_k)
    (d_post_k / "commits/commit_000003.json").unlink()
    (d_post_k / "opt_steps/step_000002.json").unlink()
    bundle_post = load_and_verify_snapshot(run_dir=d_post_k, snapshot_id="snap_000002")
    assert len(bundle_post.parent_history) == 3
    opt_pairs = load_and_verify_opt_steps_prefix(
        d_post_k,
        bundle_post.parent_state.manifest,
        step_index=2,
        file_hashes=bundle_post.snapshot_doc["file_hashes"],
    )
    assert [idx for idx, _ in opt_pairs] == [0, 1]

    # CE5: Mutate non-best, non-final commit 1 eval_terms["aux"] in parent_history.json + re-sign snapshot & manifest
    d_ce5 = tmp_path / "ce5_parent_hist"
    shutil.copytree(d_base, d_ce5)
    ph_path = d_ce5 / "snapshots/snap_000002/parent_history.json"
    ph = json.loads(ph_path.read_text(encoding="utf-8"))
    ph["commits"][1]["eval_terms"]["aux"] = 999.0
    ph_path.write_bytes((json.dumps(ph, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    _resign_snapshot_and_manifest(d_ce5, "snap_000002")
    man_ce5 = json.loads((d_ce5 / json.loads((d_ce5 / "current.json").read_text())["manifest_relpath"]).read_text())
    before5 = _tree_snapshot(d_ce5)

    for fn in (
        lambda: load_and_verify_snapshot(run_dir=d_ce5, snapshot_id="snap_000002"),
        lambda: load_run_state(d_ce5, verify_artifacts=True),
        lambda: submit_control_request(d_ce5, "stop"),
        lambda: reports.verify_exportable_run(run_dir=d_ce5, manifest=man_ce5, export_format="json"),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            fn()
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
    assert _tree_snapshot(d_ce5) == before5

    # CE6a: Corrupt opt_steps/step_000001.json (commit_seq=99) + re-sign snapshot & manifest
    d_ce6 = tmp_path / "ce6_opt_step"
    shutil.copytree(d_base, d_ce6)
    o_path = d_ce6 / "opt_steps/step_000001.json"
    o_doc = json.loads(o_path.read_text(encoding="utf-8"))
    o_doc["commit_seq"] = 99
    o_path.write_bytes((json.dumps(o_doc, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    _resign_snapshot_and_manifest(d_ce6, "snap_000002")
    man_ce6 = json.loads((d_ce6 / json.loads((d_ce6 / "current.json").read_text())["manifest_relpath"]).read_text())
    before6 = _tree_snapshot(d_ce6)

    for fn in (
        lambda: load_and_verify_snapshot(run_dir=d_ce6, snapshot_id="snap_000002"),
        lambda: load_and_verify_opt_steps_prefix(d_ce6, man_ce6, step_index=2),
        lambda: load_run_state(d_ce6, verify_artifacts=True),
        lambda: submit_control_request(d_ce6, "stop"),
        lambda: reports.verify_exportable_run(run_dir=d_ce6, manifest=man_ce6, export_format="json"),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            fn()
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
    assert _tree_snapshot(d_ce6) == before6

    # CE6b: Drop opt_steps/step_000001.json from snapshot file_hashes + re-sign snapshot
    d_ce6b = tmp_path / "ce6b_missing_opt_hash"
    shutil.copytree(d_base, d_ce6b)
    sp_path = d_ce6b / "snapshots/snap_000002/snapshot.json"
    sdoc = json.loads(sp_path.read_text(encoding="utf-8"))
    sdoc["file_hashes"].pop("opt_steps/step_000001.json", None)
    body = {k: v for k, v in sdoc.items() if k != "integrity_digest"}
    sdoc["integrity_digest"] = sha256_canonical_json(body)
    s_bytes = (json.dumps(sdoc, sort_keys=True, indent=2) + "\n").encode("utf-8")
    sp_path.write_bytes(s_bytes)
    ptr6b = json.loads((d_ce6b / "current.json").read_text(encoding="utf-8"))
    m6b = json.loads((d_ce6b / ptr6b["manifest_relpath"]).read_text(encoding="utf-8"))
    m6b["artifacts"]["snapshots"][0]["manifest_sha256"] = _sha256_bytes(s_bytes)
    m6b["artifacts"]["snapshots"][0]["integrity_digest"] = sdoc["integrity_digest"]
    _resign_manifest(d_ce6b, m6b)

    with pytest.raises(HallucinationLabError) as ei6b:
        load_and_verify_snapshot(run_dir=d_ce6b, snapshot_id="snap_000002")
    assert ei6b.value.diagnostic.code == ErrorCode.INTEGRITY

    # CE6c: Shared validate_opt_step_record rejects bool source_step/commit_seq/recycle_count and missing fields
    for bad_mod in (
        {"source_step": False},
        {"commit_seq": True},
        {"recycle_count": False},
        {"opt_loss": float("nan")},
        {"phase_id": ""},
        {"opt_terms": {"a": True}},
    ):
        rec = _make_opt_step_payload(0)
        rec.update(bad_mod)
        with pytest.raises(HallucinationLabError) as ei_o:
            validate_opt_step_record(rec, expected_source_step=0, field="opt_steps/step_000000.json")
        assert ei_o.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 6. Schedule Budget Oracle Parity vs core/schedule.py (all 5 kinds + adaptive + terminal_spec)
# ---------------------------------------------------------------------------

def test_v8_schedule_total_steps_matches_core_oracle_across_all_kinds() -> None:
    """Single pure-host compute_schedule_total_steps / resolve_planned_total_steps matches core/schedule.py."""
    from hallucination_lab.contracts import SeqRepresentationParams
    from hallucination_lab.core.schedule import (
        AdaptivePlateauSchedule,
        PhasedSchedule,
        SchedulePhaseSpec,
        bindcraft2_3stage_schedule,
        colabdesign_3stage_schedule,
        constant_schedule,
        get_schedule_spec_digest,
        switchcraft_4stage_schedule,
    )

    rp_soft = SeqRepresentationParams(mode="soft")
    rp_hard = SeqRepresentationParams(mode="hard", soft_weight=0.0, hard_weight=1.0)
    term_obj = SchedulePhaseSpec(phase_id="term", steps=1, mode="hard", soft_weight=0.0, hard_weight=1.0)
    p0_obj = SchedulePhaseSpec(phase_id="p0", steps=2, mode="soft")
    p1_obj = SchedulePhaseSpec(phase_id="p1", steps=3, mode="hard", soft_weight=0.0, hard_weight=1.0)

    oracle_cases: list[tuple[str, dict[str, Any], Any]] = [
        ("constant_0", {"kind": "constant", "total_steps": 0}, constant_schedule(total_steps=0, rep_params=rp_hard)),
        ("constant_4", {"kind": "constant", "total_steps": 4}, constant_schedule(total_steps=4, rep_params=rp_soft)),
        (
            "phased_zero_term",
            {"kind": "phased", "phases": [], "terminal_rule": "explicit", "terminal_spec": {"phase_id": "term", "steps": 1}},
            PhasedSchedule(phases=(), terminal_rule="explicit", terminal_spec=term_obj),
        ),
        (
            "phased_multi",
            {"kind": "phased", "phases": [{"phase_id": "p0", "steps": 2}, {"phase_id": "p1", "steps": 3}], "terminal_rule": "last_phase_end"},
            PhasedSchedule(phases=(p0_obj, p1_obj), terminal_rule="last_phase_end"),
        ),
        (
            "phased_multi_explicit_term",
            {"phases": [{"phase_id": "p0", "steps": 2}], "terminal_rule": "explicit", "terminal_spec": {"phase_id": "term", "steps": 1}},
            PhasedSchedule(phases=(p0_obj,), terminal_rule="explicit", terminal_spec=term_obj),
        ),
        ("colab_default", {"kind": "colabdesign_3stage"}, colabdesign_3stage_schedule()),
        (
            "colab_custom",
            {"kind": "colabdesign_3stage", "soft_iters": 2, "temp_iters": 1, "hard_iters": 0},
            colabdesign_3stage_schedule(soft_iters=2, temp_iters=1, hard_iters=0),
        ),
        ("bindcraft_default", {"kind": "bindcraft2_3stage"}, bindcraft2_3stage_schedule()),
        (
            "bindcraft_custom",
            {"kind": "bindcraft2_3stage", "logit_iters": 3, "anneal_iters": 0, "hard_iters": 2},
            bindcraft2_3stage_schedule(logit_iters=3, anneal_iters=0, hard_iters=2),
        ),
        ("switch_default", {"kind": "switchcraft_4stage"}, switchcraft_4stage_schedule()),
        (
            "switch_custom",
            {"kind": "switchcraft_4stage", "warmup_iters": 1, "explore_iters": 2, "anneal_iters": 0, "hard_iters": 1},
            switchcraft_4stage_schedule(warmup_iters=1, explore_iters=2, anneal_iters=0, hard_iters=1),
        ),
    ]

    for name, cfg, sched in oracle_cases:
        expected = int(sched.total_steps)
        assert compute_schedule_total_steps(cfg) == expected, f"Mismatch for {name}"
        spec_doc = {
            "version": SCHEMA_VERSION,
            **cfg,
            "planned_total_steps": expected,
            "schedule_spec_digest": get_schedule_spec_digest(sched),
        }
        assert resolve_planned_total_steps(spec_doc, effective_schedule_cfg=cfg) == expected, f"Doc mismatch for {name}"

        # AdaptivePlateauSchedule wrapper MUST preserve identical total_steps
        ap_sched = AdaptivePlateauSchedule(base_schedule=sched, patience=2)
        ap_cfg = {**cfg, "adaptive_plateau": {"enabled": True, "patience": 2}}
        assert compute_schedule_total_steps(ap_cfg) == int(ap_sched.total_steps) == expected
        ap_doc = {
            "version": SCHEMA_VERSION,
            **ap_cfg,
            "planned_total_steps": int(ap_sched.total_steps),
            "schedule_spec_digest": get_schedule_spec_digest(ap_sched),
        }
        assert resolve_planned_total_steps(ap_doc, effective_schedule_cfg=ap_cfg) == expected

    # Negative schedule budget checks
    for bad_cfg in (
        {"kind": "constant", "total_steps": True},
        {"kind": "constant", "total_steps": -1},
        {"kind": "phased", "phases": []},  # missing terminal_spec
        {"kind": "phased", "phases": [{"steps": 0}]},
        {"kind": "phased", "phases": [{"steps": True}]},
        {"kind": "colabdesign_3stage", "soft_iters": 0, "temp_iters": 0, "hard_iters": 0},
        {"kind": "bindcraft2_3stage", "logit_iters": 0, "anneal_iters": 0, "hard_iters": 0},
        {"kind": "switchcraft_4stage", "warmup_iters": 0, "explore_iters": 0, "anneal_iters": 0, "hard_iters": 0},
        {"kind": "unknown_schedule"},
    ):
        with pytest.raises(HallucinationLabError) as ei:
            compute_schedule_total_steps(bad_cfg)
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY

    # Recorded planned_total_steps disagreeing with computed budget
    with pytest.raises(HallucinationLabError) as ei_rec:
        resolve_planned_total_steps(
            {"version": SCHEMA_VERSION, "kind": "constant", "total_steps": 4, "planned_total_steps": 5},
            effective_schedule_cfg={"kind": "constant", "total_steps": 4},
        )
    assert ei_rec.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 7. Positive Boundaries + M1 CONTRACT vs INTEGRITY + Resumed Global Budget N
# ---------------------------------------------------------------------------

def test_v8_positive_zero_step_early_stop_failed_contract_and_resumed_global_budget(tmp_path: Path) -> None:
    """Preserves valid N=0 COMPLETED, early STOPPED, legitimate FAILED CONTRACT>INTEGRITY, and global resume N."""
    # 7a. Legal N=0 COMPLETED (both constant total_steps=0 AND phased phases=[]+terminal_spec)
    for tag, scfg in (
        ("const0", {"kind": "constant", "total_steps": 0, "mode": "hard", "soft_weight": 0.0, "hard_weight": 1.0}),
        ("phased0", {"kind": "phased", "phases": [], "terminal_rule": "explicit", "terminal_spec": {"phase_id": "term", "steps": 1}}),
    ):
        d0 = tmp_path / f"legal_zero_{tag}"
        _, m0 = _build_complete_run(d0, run_id=f"run-{tag}", schedule_cfg=scfg, planned_total_steps=0, scores=(0.75,))
        st0 = load_run_state(d0, verify_artifacts=True)
        assert st0.run_status == RunStatus.COMPLETED
        assert submit_control_request(d0, "stop")["already_terminal"] is True
        exp0 = reports.verify_exportable_run(run_dir=d0, manifest=m0, export_format="json")
        assert exp0["final_res"]["commit_seq"] == 0 and exp0["best_res"]["commit_seq"] == 0

    # 7b. Legal early STOPPED with exportable prefix k=1 <= N=4, and 0-commit non-exportable STOPPED
    sched_4 = {"kind": "phased", "phases": [{"phase_id": "p0", "steps": 4, "mode": "soft"}], "terminal_rule": "last_phase_end"}
    d_stop_k = tmp_path / "legal_stopped_k1"
    _, m_sk = _build_complete_run(
        d_stop_k, run_id="run-stop-k1", schedule_cfg=sched_4, planned_total_steps=4,
        scores=(1.2, 0.9), run_status=RunStatus.STOPPED, exportable=True,
    )
    assert load_run_state(d_stop_k, verify_artifacts=True).run_status == RunStatus.STOPPED
    assert submit_control_request(d_stop_k, "stop")["already_terminal"] is True
    assert reports.verify_exportable_run(run_dir=d_stop_k, manifest=m_sk, export_format="json")["final_res"]["commit_seq"] == 1

    d_stop_0 = tmp_path / "legal_stopped_0"
    _, m_s0 = _build_complete_run(
        d_stop_0, run_id="run-stop-0", schedule_cfg=sched_4, planned_total_steps=4,
        scores=(), run_status=RunStatus.STOPPED, exportable=False, stop_reason="stop_before_first_commit",
    )
    assert load_run_state(d_stop_0, verify_artifacts=True).run_status == RunStatus.STOPPED
    with pytest.raises(HallucinationLabError) as ei_s0:
        reports.verify_exportable_run(run_dir=d_stop_0, manifest=m_s0, export_format="json")
    assert ei_s0.value.diagnostic.code == ErrorCode.CONTRACT

    # 7c. Legitimate non-exportable FAILED with missing disk file -> CONTRACT BEFORE INTEGRITY!
    d_fail = tmp_path / "legal_failed"
    _, m_fail = _build_complete_run(
        d_fail, run_id="run-failed", schedule_cfg=sched_4, planned_total_steps=4,
        scores=(1.2,), run_status=RunStatus.FAILED, exportable=False,
    )
    assert load_run_state(d_fail, verify_artifacts=True).run_status == RunStatus.FAILED
    (d_fail / "config/problem_spec.json").unlink()  # delete disk file ONLY; manifest remains valid FAILED!
    with pytest.raises(HallucinationLabError) as ei_fc:
        reports.verify_exportable_run(run_dir=d_fail, manifest=m_fail, export_format="json")
    assert ei_fc.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_fc.value.diagnostic.field == "run_status"

    # Hand-damaged FAILED manifest (carrying non-null final_result OR stripped static_files) -> INTEGRITY, NOT CONTRACT!
    m_bad_fail_1 = copy.deepcopy(m_sk)
    m_bad_fail_1["run_status"] = RunStatus.FAILED.value
    m_bad_fail_1["stopped_early"] = False
    m_bad_fail_1["exportable"] = False  # final_result/best_result left populated -> hand-damaged!
    with pytest.raises(HallucinationLabError) as ei_bf1:
        reports.verify_exportable_run(run_dir=d_stop_k, manifest=m_bad_fail_1, export_format="json")
    assert ei_bf1.value.diagnostic.code == ErrorCode.INTEGRITY

    m_bad_fail_2 = copy.deepcopy(m_fail)
    m_bad_fail_2["artifacts"]["static_files"].pop("config/problem_spec.json")
    with pytest.raises(HallucinationLabError) as ei_bf2:
        reports.verify_exportable_run(run_dir=d_fail, manifest=m_bad_fail_2, export_format="json")
    assert ei_bf2.value.diagnostic.code == ErrorCode.INTEGRITY

    # 7d. Resumed run with global budget N=4 (parent prefix p=2 + child 3,4 => 4 total updates, 5 commits; NO double-add!)
    d_res = tmp_path / "legal_resumed_global_n"
    _, m_res = _build_complete_run(
        d_res,
        run_id="run-resumed-child",
        schedule_cfg=sched_4,
        planned_total_steps=4,
        scores=(1.5, 1.3, 1.1, 0.9, 0.8),  # commits 0..4, opt_steps 0..3 => global N=4!
        run_status=RunStatus.COMPLETED,
        exportable=True,
        parent_ref={
            "parent_run_id": "run-parent-01",
            "parent_snapshot_id": "snap_000002",
            "parent_commit_seq": 2,
            "parent_step_index": 2,
        },
    )
    assert load_run_state(d_res, verify_artifacts=True).run_status == RunStatus.COMPLETED
    assert reports.verify_exportable_run(run_dir=d_res, manifest=m_res, export_format="json")["final_res"]["commit_seq"] == 4

    # Parent_commit_seq exceeding global budget N MUST fail INTEGRITY
    m_res_bad = copy.deepcopy(m_res)
    m_res_bad["parent_ref"]["parent_commit_seq"] = 5
    m_res_bad["parent_ref"]["parent_step_index"] = 5
    with pytest.raises(HallucinationLabError) as ei_rb:
        validate_committed_manifest_semantics(m_res_bad, planned_total_steps=4, phase="test")
    assert ei_rb.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 8. Staged Artifact Index Reconciliation Fault Injection
# ---------------------------------------------------------------------------

def test_v8_staged_reconcile_after_write_commit_opt_step_error_and_interrupt(tmp_path: Path) -> None:
    """Fault injection: write_commit -> write_opt_step OSError & write_opt_step -> interrupt before counts.

    Proves:
    1. Strict manifest validator is NOT weakened (unreconciled staged commit fails publish_revision).
    2. JobStore.reconcile_staged_artifacts_to_committed() aligns indices to last confirmed revision
       WITHOUT deleting orphan files on disk or mutating immutable prior revisions or parent dirs.
    3. Abnormal FAILED / INTERRUPTED publishes cleanly on healthy disk with original cause preserved.
    4. Genuine disk I/O / unreadable current.json still fails honestly without faking confirmation.
    """
    proto = _make_protocol()
    sched_3 = {"kind": "phased", "phases": [{"phase_id": "p0", "steps": 3, "mode": "soft"}], "terminal_rule": "last_phase_end"}
    resolved_cfg, prob_doc, sched_doc, cfg_dig = _make_static_docs(
        proto=proto, schedule_cfg=sched_3, planned_total_steps=3
    )

    # Case A: write_commit(1) succeeds -> write_opt_step(0) raises injected OSError
    d_a = tmp_path / "fault_a_opt_step_io"
    st_a = JobStore.create_exclusive(d_a, run_id="run-fault-a")
    try:
        st_a.write_static_json("config/resolved_config.json", resolved_cfg)
        st_a.write_static_json("config/problem_spec.json", prob_doc)
        st_a.write_static_json("config/schedule_spec.json", sched_doc)
        st_a.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))
        st_a.publish_revision(
            run_status=RunStatus.RUNNING, config_digest=cfg_dig, input_digest="d" * 64,
            eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v8_unit"}, resumable=True,
            non_resumable_reasons=(), latest_commit_seq=None, num_commits=0, num_opt_steps=0,
            exportable=False, control_requests=[],
        )
        cand0, ev0, dist0 = _make_candidate_eval(proto=proto, seq_idx=0, score=1.0)
        dref0 = {"state_0": st_a.save_distogram_artifact("state_0", dist0["state_0"], seq_digest=cand0.seq_digest, eval_protocol_digest=proto.eval_protocol_digest)}
        st_a.write_commit(ev0, distogram_file_refs=dref0)
        rev2, rev2_sha = st_a.publish_revision(
            run_status=RunStatus.RUNNING, config_digest=cfg_dig, input_digest="d" * 64,
            eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v8_unit"}, resumable=True,
            non_resumable_reasons=(), latest_commit_seq=0, num_commits=1, num_opt_steps=0,
            exportable=False, control_requests=[],
        )
        assert rev2 == 2
        rev2_path = d_a / "revisions/manifest_r000002.json"
        rev2_bytes_before = rev2_path.read_bytes()

        # Simulate on_commit for commit_1: distogram + write_commit succeed, then write_opt_step fails with OSError
        cand1, ev1, dist1 = _make_candidate_eval(proto=proto, seq_idx=1, score=0.7)
        dref1 = {"state_0": st_a.save_distogram_artifact("state_0", dist1["state_0"], seq_digest=cand1.seq_digest, eval_protocol_digest=proto.eval_protocol_digest)}
        st_a.write_commit(ev1, distogram_file_refs=dref1)
        cause_diag = Diagnostic(
            code=ErrorCode.EXECUTION,
            phase="runtime.commit",
            field="opt_steps/step_000000.json",
            impact="Simulated write_opt_step I/O failure after write_commit.",
            message="Injected write_opt_step OSError.",
            related_ids={"run_id": "run-fault-a"},
        )

        # Proof validator is NOT weakened: publishing FAILED with tracker's old count (1) before reconcile fails INTEGRITY!
        with pytest.raises(HallucinationLabError) as ei_unrec:
            st_a.publish_revision(
                run_status=RunStatus.FAILED, config_digest=cfg_dig, input_digest="d" * 64,
                eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v8_unit"}, resumable=True,
                non_resumable_reasons=(), latest_commit_seq=0, num_commits=1, num_opt_steps=0,
                exportable=False, diagnostic=cause_diag, control_requests=[],
            )
        assert ei_unrec.value.diagnostic.code == ErrorCode.INTEGRITY

        # Reconcile staged indices -> preserves orphan commit_000001.json on disk & immutable rev 2, publishes honest FAILED!
        rec_a = st_a.reconcile_staged_artifacts_to_committed()
        assert rec_a.committed_revision == 2
        assert rec_a.committed_run_status == RunStatus.RUNNING
        assert rec_a.latest_commit_seq == 0
        assert rec_a.num_commits == 1
        assert rec_a.num_opt_steps == 0
        assert rec_a.discarded_commit_seqs == (1,)
        assert rec_a.discarded_opt_steps == ()
        assert (d_a / "commits/commit_000001.json").is_file()  # orphan user artifact preserved!
        assert rev2_path.read_bytes() == rev2_bytes_before  # immutable rev 2 untouched!

        rev3, _ = st_a.publish_revision(
            run_status=RunStatus.FAILED, config_digest=cfg_dig, input_digest="d" * 64,
            eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v8_unit"}, resumable=True,
            non_resumable_reasons=(), latest_commit_seq=rec_a.latest_commit_seq,
            num_commits=rec_a.num_commits, num_opt_steps=rec_a.num_opt_steps,
            exportable=False, diagnostic=cause_diag, control_requests=[],
        )
        assert rev3 == 3
    finally:
        st_a.close()

    st_a_final = load_run_state(d_a, verify_artifacts=True)
    assert st_a_final.run_status == RunStatus.FAILED
    assert st_a_final.revision == 3
    assert st_a_final.manifest["num_commits"] == 1
    assert st_a_final.manifest["num_opt_steps"] == 0
    assert st_a_final.manifest["diagnostic"]["code"] == ErrorCode.EXECUTION.value
    assert st_a_final.manifest["diagnostic"]["field"] == "opt_steps/step_000000.json"
    assert (d_a / "commits/commit_000001.json").is_file()  # still intact on disk

    # Case B: Resumed child where BOTH write_commit AND write_opt_step succeed, then interrupted BEFORE count advance
    d_parent = tmp_path / "fault_b_parent"
    _build_complete_run(d_parent, run_id="run-parent-b", schedule_cfg=sched_3, planned_total_steps=3, scores=(1.0, 0.8), run_status=RunStatus.STOPPED, exportable=True, snapshot_at_seq=1)
    parent_before = _tree_snapshot(d_parent)

    d_child = tmp_path / "fault_b_child"
    st_b = JobStore.create_exclusive(d_child, run_id="run-fault-b", forbidden_source_dirs=(d_parent,))
    try:
        st_b.write_static_json("config/resolved_config.json", resolved_cfg)
        st_b.write_static_json("config/problem_spec.json", prob_doc)
        st_b.write_static_json("config/schedule_spec.json", sched_doc)
        st_b.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))
        # Seed confirmed parent prefix [0..1] + opt_step [0]
        for s_i, sc in enumerate((1.0, 0.8)):
            c_i, e_i, d_i = _make_candidate_eval(proto=proto, seq_idx=s_i, score=sc)
            dr_i = {"state_0": st_b.save_distogram_artifact("state_0", d_i["state_0"], seq_digest=c_i.seq_digest, eval_protocol_digest=proto.eval_protocol_digest)}
            st_b.write_commit(e_i, distogram_file_refs=dr_i)
            if s_i >= 1:
                st_b.write_opt_step(s_i - 1, _make_opt_step_payload(s_i - 1, opt_loss=sc))
        parent_ref = {"parent_run_id": "run-parent-b", "parent_snapshot_id": "snap_000001", "parent_commit_seq": 1, "parent_step_index": 1}
        st_b.publish_revision(
            run_status=RunStatus.RUNNING, config_digest=cfg_dig, input_digest="d" * 64,
            eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v8_unit"}, resumable=True,
            non_resumable_reasons=(), parent_ref=parent_ref, latest_commit_seq=1,
            num_commits=2, num_opt_steps=1, exportable=False, control_requests=[],
        )

        # Stage commit_2 AND opt_step_1, then simulate signal interrupt BEFORE tracker/count advance & publish_revision
        c2, e2, d2 = _make_candidate_eval(proto=proto, seq_idx=2, score=0.6)
        dr2 = {"state_0": st_b.save_distogram_artifact("state_0", d2["state_0"], seq_digest=c2.seq_digest, eval_protocol_digest=proto.eval_protocol_digest)}
        st_b.write_commit(e2, distogram_file_refs=dr2)
        st_b.write_opt_step(1, _make_opt_step_payload(1, opt_loss=0.6))
        st_b.append_event("commit_confirmed", {"commit_seq": 2})

        rec_b = st_b.reconcile_staged_artifacts_to_committed()
        assert rec_b.committed_revision == 1
        assert rec_b.latest_commit_seq == 1
        assert rec_b.num_commits == 2
        assert rec_b.num_opt_steps == 1
        assert rec_b.discarded_commit_seqs == (2,)
        assert rec_b.discarded_opt_steps == (1,)
        assert (d_child / "commits/commit_000002.json").is_file()
        assert (d_child / "opt_steps/step_000001.json").is_file()

        int_diag = Diagnostic(
            code=ErrorCode.EXECUTION,
            phase="runtime.signal",
            field="signal",
            impact="Simulated signal interrupt after write_opt_step before count advance.",
            message="Interrupted by SIGINT.",
            related_ids={"run_id": "run-fault-b"},
        )
        st_b.append_event("terminal_interrupted", {"code": "INTERRUPTED"})
        rev2_b, _ = st_b.publish_revision(
            run_status=RunStatus.INTERRUPTED, config_digest=cfg_dig, input_digest="d" * 64,
            eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v8_unit"}, resumable=True,
            non_resumable_reasons=(), parent_ref=parent_ref,
            latest_commit_seq=rec_b.latest_commit_seq,
            num_commits=rec_b.num_commits,
            num_opt_steps=rec_b.num_opt_steps,
            exportable=False, diagnostic=int_diag, control_requests=[],
        )
        assert rev2_b == 2
    finally:
        st_b.close()

    st_b_final = load_run_state(d_child, verify_artifacts=True)
    assert st_b_final.run_status == RunStatus.INTERRUPTED
    assert st_b_final.manifest["num_commits"] == 2
    assert st_b_final.manifest["num_opt_steps"] == 1
    assert not any(ev.get("kind") == "commit_confirmed" and ev.get("details", {}).get("commit_seq") == 2 for ev in st_b_final.manifest["events"])
    assert _tree_snapshot(d_parent) == parent_before  # parent 100% untouched!

    # Case C: Pre-rev-1 failure (current.json absent yet) preserves static_files & orphan commit, publishes honest rev 1 FAILED(0 commits)
    d_c = tmp_path / "fault_c_pre_rev1"
    st_c = JobStore.create_exclusive(d_c, run_id="run-fault-c")
    try:
        st_c.write_static_json("config/resolved_config.json", resolved_cfg)
        st_c.write_static_json("config/problem_spec.json", prob_doc)
        st_c.write_static_json("config/schedule_spec.json", sched_doc)
        st_c.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))
        c0, e0, d0 = _make_candidate_eval(proto=proto, seq_idx=0, score=1.0)
        dr0 = {"state_0": st_c.save_distogram_artifact("state_0", d0["state_0"], seq_digest=c0.seq_digest, eval_protocol_digest=proto.eval_protocol_digest)}
        st_c.write_commit(e0, distogram_file_refs=dr0)
        rec_c = st_c.reconcile_staged_artifacts_to_committed()
        assert rec_c.committed_revision is None
        assert rec_c.latest_commit_seq is None
        assert rec_c.num_commits == 0
        assert rec_c.num_opt_steps == 0
        assert rec_c.discarded_commit_seqs == (0,)
        assert (d_c / "commits/commit_000000.json").is_file()
        st_c.publish_revision(
            run_status=RunStatus.FAILED, config_digest=cfg_dig, input_digest="d" * 64,
            eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v8_unit"}, resumable=False,
            non_resumable_reasons=("failed_before_init",), latest_commit_seq=None,
            num_commits=0, num_opt_steps=0, exportable=False, control_requests=[],
        )
    finally:
        st_c.close()
    assert load_run_state(d_c, verify_artifacts=True).run_status == RunStatus.FAILED

    # Case D: Genuine unreadable current.json -> reconcile fails honestly without faking confirmation
    d_d = tmp_path / "fault_d_corrupt_disk"
    st_d = JobStore.create_exclusive(d_d, run_id="run-fault-d")
    try:
        st_d.write_static_json("config/resolved_config.json", resolved_cfg)
        st_d.write_static_json("config/problem_spec.json", prob_doc)
        st_d.write_static_json("config/schedule_spec.json", sched_doc)
        st_d.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))
        st_d.publish_revision(
            run_status=RunStatus.RUNNING, config_digest=cfg_dig, input_digest="d" * 64,
            eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v8_unit"}, resumable=True,
            non_resumable_reasons=(), latest_commit_seq=None, num_commits=0, num_opt_steps=0,
            exportable=False, control_requests=[],
        )
        (d_d / "current.json").write_text("{corrupt-json", encoding="utf-8")
        with pytest.raises(HallucinationLabError) as ei_d:
            st_d.reconcile_staged_artifacts_to_committed()
        assert ei_d.value.diagnostic.code == ErrorCode.INTEGRITY
    finally:
        st_d.close()


# ---------------------------------------------------------------------------
# 9. Zero Eager Scientific Imports & DAG Boundary Check
# ---------------------------------------------------------------------------

def test_v8_contracts_storage_reports_zero_eager_scientific_imports() -> None:
    """Importing contracts, storage, and reports MUST NOT eagerly import numpy, jax, ml_dtypes, or alphafold3."""
    src_root = str(Path(contracts.__file__).resolve().parents[1])
    code = (
        "import sys; "
        f"sys.path.insert(0, {src_root!r}); "
        "import hallucination_lab.contracts, hallucination_lab.storage, hallucination_lab.reports; "
        "bad = [m for m in ('numpy', 'jax', 'ml_dtypes', 'alphafold3', 'optax') if m in sys.modules]; "
        "assert not bad, f'Eager scientific imports: {bad}'; "
        "print('OK')"
    )
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, check=False)
    assert res.returncode == 0, f"stdout={res.stdout!r}, stderr={res.stderr!r}"
    assert res.stdout.strip() == "OK"

def test_v8_non_none_init_vars_blob_rel_unified_parser_valid_and_damaged_paths(tmp_path: Path) -> None:
    """Single pure-contract parse_problem_blob_relpath (re-exported by storage) validates non-None init_vars_blob_rel."""
    # Single unified implementation across contracts and storage (zero duplication, DAG intact)
    assert storage.parse_problem_blob_relpath is contracts.parse_problem_blob_relpath
    assert storage.problem_blob_relpath is contracts.problem_blob_relpath
    assert storage.PROBLEM_BLOB_DIR_RELPATH == contracts.PROBLEM_BLOB_DIR_RELPATH

    proto = _make_protocol()
    sched_1 = {"kind": "phased", "phases": [{"phase_id": "p0", "steps": 1, "mode": "soft"}], "terminal_rule": "last_phase_end"}
    resolved_cfg, prob_doc, sched_doc, cfg_dig = _make_static_docs(
        proto=proto, schedule_cfg=sched_1, planned_total_steps=1
    )

    # 1. Valid non-None init_vars_blob_rel backed by content-addressed problem blob -> passes write, read, stop, snapshot, export!
    d_ok = tmp_path / "valid_blob_run"
    st = JobStore.create_exclusive(d_ok, run_id="run-blob-ok")
    try:
        blob_rel, blob_sha = st.write_problem_blob(b"NPZ-INIT-VARS-PAYLOAD-V8")
        prob_with_blob = copy.deepcopy(prob_doc)
        prob_with_blob["init_vars_blob_rel"] = blob_rel
        st.write_static_json("config/resolved_config.json", resolved_cfg)
        st.write_static_json("config/problem_spec.json", prob_with_blob)
        st.write_static_json("config/schedule_spec.json", sched_doc)
        st.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))

        c0, e0, d0 = _make_candidate_eval(proto=proto, seq_idx=0, score=1.0)
        dr0 = {"state_0": st.save_distogram_artifact("state_0", d0["state_0"], seq_digest=c0.seq_digest, eval_protocol_digest=proto.eval_protocol_digest)}
        st.write_commit(e0, distogram_file_refs=dr0)
        c1, e1, d1 = _make_candidate_eval(proto=proto, seq_idx=1, score=0.6)
        dr1 = {"state_0": st.save_distogram_artifact("state_0", d1["state_0"], seq_digest=c1.seq_digest, eval_protocol_digest=proto.eval_protocol_digest)}
        st.write_commit(e1, distogram_file_refs=dr1)
        st.write_opt_step(0, _make_opt_step_payload(0, opt_loss=0.6))

        from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

        sched_host, rng_host = make_valid_snapshot_schedule_and_rng(
            step_index=1,
            total_steps=1,
            root_seed=int(prob_with_blob["root_seed"]),
        )
        hd = HardDecision(
            step_index=1,
            var_hard_aa_ids={"v0": np.asarray([0, 1], dtype=np.int32)},
            discrete_candidate=c1,
            projection_mode="logits_argmax",
            schedule_digest=sched_host["schedule_digest"],
            rng_key_digest=rng_host["rep_key_digest"],
        )
        c0_d = candidate_eval_to_dict(e0, distogram_file_refs=dr0)
        c1_d = candidate_eval_to_dict(e1, distogram_file_refs=dr1)
        st.write_snapshot(
            commit_seq=1,
            step_index=1,
            design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
            optimizer_state_host={"count": 1},
            schedule_state_host=sched_host,
            schedule_extra_arrays=None,
            rng_state=rng_host,
            hard_decision=hd,
            parent_history_dicts=[c0_d, c1_d],
            final_eval_dict=c1_d,
            best_eval_dict=c1_d,
            compatibility={"extensions": {}},
            eval_protocol_digest=proto.eval_protocol_digest,
            alphabet_digest=AF3_ALPHABET_DIGEST,
            precision_policy_digest=proto.precision_policy.policy_digest,
        )
        rf = Result(result_id="rf1", role="final", commit_seq=1, candidate_eval=e1, comparability_scope=proto.comparability_scope, available=True, valid_scope="completed")
        rb = Result(result_id="rb1", role="best", commit_seq=1, candidate_eval=e1, comparability_scope=proto.comparability_scope, available=True, valid_scope="completed")
        st.publish_revision(
            run_status=RunStatus.COMPLETED, config_digest=cfg_dig, input_digest="d" * 64,
            eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v8_unit"}, resumable=True,
            non_resumable_reasons=(), latest_commit_seq=1, num_commits=2, num_opt_steps=1,
            final_result=result_to_dict(rf, distogram_file_refs=dr1),
            best_result=result_to_dict(rb, distogram_file_refs=dr1),
            stopped_early=False, exportable=True, control_requests=[],
        )
    finally:
        st.close()

    loaded = load_run_state(d_ok, verify_artifacts=True)
    assert loaded.run_status == RunStatus.COMPLETED
    assert submit_control_request(d_ok, "stop")["already_terminal"] is True
    snap_b = load_and_verify_snapshot(run_dir=d_ok, snapshot_id="snap_000001")
    assert snap_b.problem_blob_hashes[blob_rel] == blob_sha
    exp = reports.verify_exportable_run(run_dir=d_ok, manifest=loaded.manifest, export_format="json")
    assert exp["final_res"]["commit_seq"] == 1

    # 2. Damaged/non-canonical/unindexed init_vars_blob_rel rejected with ErrorCode.INTEGRITY
    for bad_rel in (
        "../outside.bin",
        "artifacts/problem_blobs/not-a-64-hex.bin",
        "artifacts/problem_blobs/" + ("A" * 64) + ".bin",  # uppercase non-canonical
        "artifacts/problem_blobs/" + ("0" * 64) + ".bin",  # valid format but NOT indexed in static_files
        123,
    ):
        d_bad = tmp_path / f"bad_blob_{abs(hash(str(bad_rel))) % 100000}"
        shutil.copytree(d_ok, d_bad)
        ps_path = d_bad / "config/problem_spec.json"
        ps = json.loads(ps_path.read_text(encoding="utf-8"))
        ps["init_vars_blob_rel"] = bad_rel
        ps_path.write_bytes((json.dumps(ps, sort_keys=True, indent=2) + "\n").encode("utf-8"))
        _resign_snapshot_and_manifest(d_bad, "snap_000001")
        man_bad = json.loads((d_bad / json.loads((d_bad / "current.json").read_text())["manifest_relpath"]).read_text())
        for fn in (
            lambda: load_run_state(d_bad, verify_artifacts=True),
            lambda: load_and_verify_snapshot(run_dir=d_bad, snapshot_id="snap_000001"),
            lambda: reports.verify_exportable_run(run_dir=d_bad, manifest=man_bad, export_format="json"),
        ):
            with pytest.raises(HallucinationLabError) as ei:
                fn()
            assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
