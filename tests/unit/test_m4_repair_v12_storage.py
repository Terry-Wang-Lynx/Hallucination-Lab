"""M4 v12 repair unit tests for contracts.py and storage.py.

Covers:
1. Pure-stdlib import boundary (zero eager numpy/jax/jaxlib/alphafold3 imports).
2. Distogram atomic binding across save/write_commit/publish_revision/read/snapshot/resume:
   - First-publish distogram swap rejection (swapped relpath+sha256, kept content_digest).
   - Full ref0 copied onto commit 1 with different sequence/identity/digests.
   - Missing or tampered .meta.json sidecar in manifest & confirmed snapshots.
   - Parent copy_verified_distogram_from_parent rejects missing/mismatched parent sidecar.
   - Positive controls: multistate, per_step same-seq different logits, fixed dedup, snapshot+resume.
3. Manifest required input_digest (64-hex lowercase) and non-empty JSON provenance:
   - Missing/malformed input_digest & provenance rejected on publish and load_run_state.
   - provenance.digests.problem_digest and problem_spec.problem_digest cross-checks.
   - Minimal {"source": "v8_unit"}, arbitrary extension provenance (no extra nested schema),
     and full production provenance all preserved across all RunStatus values.
4. current.json manifest_relpath malformed filesystem string -> ErrorCode.INTEGRITY (4):
   - NUL and unencodable lone high surrogates (\ud800) rejected in both load_run_state and
     owner JobStore._read_verified_disk_committed_manifest before Path.resolve().
   - Legal POSIX surrogateescape run_dir and relative paths preserved cleanly.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import pytest

from hallucination_lab import contracts
from hallucination_lab.core.alphabet import AA_ALPHABET_AF3, AF3_ALPHABET_DIGEST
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
    Result,
    RunStatus,
    SCHEMA_VERSION,
    compute_distogram_key_digest,
    expected_distogram_relpaths,
    resolve_distogram_ref_paths,
    sha256_canonical_json,
    validate_committed_manifest_semantics,
    validate_distogram_ref_binding,
    validate_safe_relative_posix_path,
)
from hallucination_lab.storage import (
    JobStore,
    candidate_eval_to_dict,
    load_and_verify_snapshot,
    load_run_state,
    result_to_dict,
    verify_confirmed_snapshot_files,
)
from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json_bytes(path: Path, obj: Mapping[str, Any]) -> str:
    raw = (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _resign_current_pointer(run_dir: Path, manifest: Mapping[str, Any]) -> str:
    ptr_path = run_dir / "current.json"
    ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
    man_rel = ptr["manifest_relpath"]
    man_sha = _write_json_bytes(run_dir / man_rel, manifest)
    ptr["manifest_sha256"] = man_sha
    _write_json_bytes(ptr_path, ptr)
    return man_sha


def _make_eval_protocol(*, eval_rng_policy: str = "fixed") -> EvalProtocol:
    pp = PrecisionPolicy(
        param_dtype="float32",
        model_weights_storage_dtype="float32",
        model_compute_dtype="float32",
        output_dtype="float32",
        loss_dtype="float32",
        matmul_precision="high",
        flash_attention_implementation="xla",
        use_glu_kernel=False,
        index_dtype="int32",
        mask_dtype="bool",
    )
    return EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy=eval_rng_policy,
        eval_direction="minimize",
        precision_policy=pp,
        loss_id="builtin.contact_mse",
        loss_version="1.0",
        loss_params={},
        comparability_scope="eval_v12_test",
    )


def _make_candidate(seq: str, state_ids: Sequence[str]) -> DiscreteCandidate:
    return DiscreteCandidate(
        var_seqs={"v0": seq},
        state_chain_seqs={sid: {"A": seq} for sid in state_ids},
        ligand_digests={sid: {} for sid in state_ids},
        alphabet_digest=AF3_ALPHABET_DIGEST,
    )


def _make_distogram(
    val: float,
    *,
    topo: str,
    atom: str,
    ident: str,
) -> DistogramOutput:
    logits = np.full((2, 2, 64), float(val), dtype=np.float32)
    probs = np.full((2, 2, 64), 1.0 / 64.0, dtype=np.float32)
    return DistogramOutput(
        logits=logits,
        probs=probs,
        bin_edges=np.linspace(2.3125, 21.6875, 63, dtype=np.float32),
        contact_probs=np.full((2, 2), 19.0 / 64.0, dtype=np.float32),
        pair_valid_mask=np.ones((2, 2), dtype=bool),
        topology_digest=topo,
        atom_map_digest=atom,
        identity_digest=ident,
    )


def _init_static_store(
    run_dir: Path,
    *,
    run_id: str,
    proto: EvalProtocol,
    state_ids: Sequence[str] = ("state_0",),
    total_steps: int = 1,
    include_problem_digest: bool = True,
) -> tuple[JobStore, str, str, dict[str, Any], dict[str, Any]]:
    store = JobStore.create_exclusive(run_dir, run_id)
    schedule_cfg = {"kind": "constant", "total_steps": int(total_steps)}
    effective_cfg = {
        "run": {"root_seed": 7},
        "schedule": schedule_cfg,
        "eval": {"eval_rng_policy": proto.eval_rng_policy},
    }
    cfg_dig = sha256_canonical_json(effective_cfg)
    prob_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "aa_alphabet": list(AA_ALPHABET_AF3),
        "root_seed": 7,
        "init_mode": "random",
        "init_std": 0.1,
        "init_sequence_logit": 1.0,
        "design_vars": {"v0": 2},
        "states": [{"state_id": sid, "chains": [{"kind": "protein", "chain_id": "A"}]} for sid in state_ids],
    }
    prob_dig = sha256_canonical_json(prob_doc)
    if include_problem_digest:
        prob_doc["problem_digest"] = prob_dig
    sched_doc = {
        "version": SCHEMA_VERSION,
        "kind": "constant",
        "total_steps": int(total_steps),
        "planned_total_steps": int(total_steps),
        "schedule_spec_digest": sha256_canonical_json(schedule_cfg),
    }
    ep_doc = {
        "version": SCHEMA_VERSION,
        "atomic_feature_mode": proto.atomic_feature_mode,
        "recycle_count": proto.recycle_count,
        "eval_rng_policy": proto.eval_rng_policy,
        "eval_direction": proto.eval_direction,
        "precision_policy": {
            "version": SCHEMA_VERSION,
            "param_dtype": proto.precision_policy.param_dtype,
            "model_weights_storage_dtype": proto.precision_policy.model_weights_storage_dtype,
            "model_compute_dtype": proto.precision_policy.model_compute_dtype,
            "output_dtype": proto.precision_policy.output_dtype,
            "loss_dtype": proto.precision_policy.loss_dtype,
            "matmul_precision": proto.precision_policy.matmul_precision,
            "flash_attention_implementation": proto.precision_policy.flash_attention_implementation,
            "use_glu_kernel": proto.precision_policy.use_glu_kernel,
            "index_dtype": proto.precision_policy.index_dtype,
            "mask_dtype": proto.precision_policy.mask_dtype,
            "policy_digest": proto.precision_policy.policy_digest,
        },
        "loss_id": proto.loss_id,
        "loss_version": proto.loss_version,
        "loss_params": dict(proto.loss_params),
        "comparability_scope": proto.comparability_scope,
        "eval_protocol_digest": proto.eval_protocol_digest,
    }
    store.write_static_json(
        "config/resolved_config.json",
        {"version": SCHEMA_VERSION, "config_digest": cfg_dig, "effective": effective_cfg},
    )
    store.write_static_json("config/problem_spec.json", prob_doc)
    store.write_static_json("config/schedule_spec.json", sched_doc)
    store.write_static_json("config/eval_protocol.json", ep_doc)
    return store, cfg_dig, prob_dig, prob_doc, sched_doc


def _build_complete_run(
    run_dir: Path,
    *,
    run_id: str = "run_v12",
    state_ids: Sequence[str] = ("state_0",),
    seqs: Sequence[str] = ("AA", "AC"),
    scores: Sequence[float] = (1.0, 2.0),
    disto_vals: Sequence[float] | None = None,
    eval_rng_policy: str = "fixed",
    snapshot_at_seq: int | None = None,
    provenance: Mapping[str, Any] | None = None,
    include_problem_digest: bool = True,
) -> dict[str, Any]:
    proto = _make_eval_protocol(eval_rng_policy=eval_rng_policy)
    total_steps = max(0, len(scores) - 1)
    store, cfg_dig, prob_dig, prob_doc, sched_doc = _init_static_store(
        run_dir,
        run_id=run_id,
        proto=proto,
        state_ids=state_ids,
        total_steps=total_steps,
        include_problem_digest=include_problem_digest,
    )
    evals: list[CandidateEval] = []
    drefs_list: list[dict[str, dict[str, Any]]] = []
    commit_dicts: list[dict[str, Any]] = []
    snap_entry: dict[str, Any] | None = None
    vals = list(disto_vals) if disto_vals is not None else [float(i + 1) for i in range(len(scores))]

    try:
        for seq_idx, (seq_str, score, dval) in enumerate(zip(seqs, scores, vals)):
            cand = _make_candidate(seq_str, state_ids)
            topo_map = {sid: sha256_canonical_json({"topo": sid}) for sid in state_ids}
            atom_map = {sid: sha256_canonical_json({"atom": sid, "seq": seq_str}) for sid in state_ids}
            ident_map = {sid: sha256_canonical_json({"ident": sid, "seq": seq_str}) for sid in state_ids}
            drefs: dict[str, dict[str, Any]] = {}
            for s_i, sid in enumerate(state_ids):
                dg = _make_distogram(
                    dval + 0.1 * s_i,
                    topo=topo_map[sid],
                    atom=atom_map[sid],
                    ident=ident_map[sid],
                )
                drefs[sid] = store.save_distogram_artifact(
                    sid,
                    dg,
                    seq_digest=cand.seq_digest,
                    eval_protocol_digest=proto.eval_protocol_digest,
                )
            ev = CandidateEval(
                commit_seq=seq_idx,
                source_step=seq_idx,
                candidate=cand,
                eval_score=float(score),
                eval_terms={"contact_mse": float(score)},
                eval_direction="minimize",
                eval_protocol_digest=proto.eval_protocol_digest,
                topology_digests=topo_map,
                atom_map_digests=atom_map,
                identity_digests=ident_map,
                distogram_refs=drefs,
                cache_hit=False,
            )
            store.write_commit(ev, distogram_file_refs=drefs)
            if seq_idx >= 1:
                store.write_opt_step(
                    seq_idx - 1,
                    {
                        "version": SCHEMA_VERSION,
                        "source_step": seq_idx - 1,
                        "commit_seq": seq_idx,
                        "opt_loss": float(score),
                        "opt_terms": {"contact_mse": float(score)},
                        "phase_id": "p0",
                        "seq_rep_mode": "logits",
                        "atomic_feature_mode": "dynamic_argmax",
                        "recycle_count": 0,
                    },
                )
            evals.append(ev)
            drefs_list.append(drefs)
            commit_dicts.append(candidate_eval_to_dict(ev, distogram_file_refs=drefs))

            if snapshot_at_seq is not None and seq_idx == snapshot_at_seq:
                best_so_far = min(range(len(evals)), key=lambda i: (evals[i].eval_score, i))
                sched_host, rng_host = make_valid_snapshot_schedule_and_rng(
                    step_index=seq_idx,
                    total_steps=total_steps,
                    root_seed=int(prob_doc["root_seed"]),
                )
                hd = HardDecision(
                    step_index=seq_idx,
                    var_hard_aa_ids={"v0": np.asarray([0, 1], dtype=np.int32)},
                    discrete_candidate=cand,
                    projection_mode="logits_argmax",
                    schedule_digest=sched_host["schedule_digest"],
                    rng_key_digest=rng_host["rep_key_digest"],
                )
                snap_entry = store.write_snapshot(
                    commit_seq=seq_idx,
                    step_index=seq_idx,
                    design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
                    optimizer_state_host={"count": seq_idx},
                    schedule_state_host=sched_host,
                    schedule_extra_arrays=None,
                    rng_state=rng_host,
                    hard_decision=hd,
                    parent_history_dicts=list(commit_dicts),
                    final_eval_dict=commit_dicts[-1],
                    best_eval_dict=commit_dicts[best_so_far],
                    compatibility={"extensions": {}},
                    eval_protocol_digest=proto.eval_protocol_digest,
                    alphabet_digest=AF3_ALPHABET_DIGEST,
                    precision_policy_digest=proto.precision_policy.policy_digest,
                )

        best_idx = min(range(len(evals)), key=lambda i: (evals[i].eval_score, i))
        final_res = Result(
            result_id=f"res_final_{evals[-1].commit_seq}",
            role="final",
            commit_seq=evals[-1].commit_seq,
            candidate_eval=evals[-1],
            comparability_scope=proto.comparability_scope,
            available=True,
            valid_scope=f"completed_full_trajectory[0..{evals[-1].commit_seq}]",
        )
        best_res = Result(
            result_id=f"res_best_{evals[best_idx].commit_seq}",
            role="best",
            commit_seq=evals[best_idx].commit_seq,
            candidate_eval=evals[best_idx],
            comparability_scope=proto.comparability_scope,
            available=True,
            valid_scope=f"completed_full_trajectory[0..{evals[-1].commit_seq}]",
        )
        prov_doc = dict(provenance) if provenance is not None else {"source": "v12_unit"}
        rev, msha = store.publish_revision(
            run_status=RunStatus.COMPLETED,
            config_digest=cfg_dig,
            input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance=prov_doc,
            resumable=(snap_entry is not None),
            non_resumable_reasons=() if snap_entry is not None else ("no_snapshots",),
            parent_ref=None,
            latest_commit_seq=len(evals) - 1,
            num_commits=len(evals),
            num_opt_steps=max(0, len(evals) - 1),
            final_result=result_to_dict(final_res, distogram_file_refs=drefs_list[-1]),
            best_result=result_to_dict(best_res, distogram_file_refs=drefs_list[best_idx]),
            results_status_note="completed",
            stopped_early=False,
            stop_reason=None,
            exportable=True,
            elapsed_seconds=0.05,
            control_requests=[],
            planned_total_steps=total_steps,
        )
        return {
            "proto": proto,
            "cfg_dig": cfg_dig,
            "prob_dig": prob_dig,
            "evals": evals,
            "drefs_list": drefs_list,
            "snap_entry": snap_entry,
            "rev": rev,
            "msha": msha,
        }
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 1. Pure-stdlib import boundary
# ---------------------------------------------------------------------------

def test_v12_contracts_and_storage_zero_eager_heavy_imports() -> None:
    src_root = Path(__file__).resolve().parents[2] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-P",
            "-c",
            (
                "import sys, hallucination_lab.contracts, hallucination_lab.storage; "
                "bad = [m for m in ('numpy','jax','jaxlib','alphafold3') if m in sys.modules]; "
                "assert not bad, f'Heavy eager imports: {bad}'"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


# ---------------------------------------------------------------------------
# 2. Defect (1): Distogram Atomic Binding
# ---------------------------------------------------------------------------

def test_v12_distogram_astra_first_publish_swap_rejected_at_write_commit_and_publish(tmp_path: Path) -> None:
    """Commit 1 reuses commit 0's relpath/sha256 with commit 1's content_digest and must be rejected."""
    proto = _make_eval_protocol()
    state_ids = ("state_0",)
    run_dir = tmp_path / "astra_swap"
    store, cfg_dig, prob_dig, _prob_doc, _sched_doc = _init_static_store(
        run_dir, run_id="run_swap", proto=proto, state_ids=state_ids, total_steps=1
    )
    try:
        cand0 = _make_candidate("AA", state_ids)
        cand1 = _make_candidate("AC", state_ids)
        topo = {"state_0": sha256_canonical_json({"topo": "state_0"})}
        atom0 = {"state_0": sha256_canonical_json({"atom": "state_0", "seq": "AA"})}
        ident0 = {"state_0": sha256_canonical_json({"ident": "state_0", "seq": "AA"})}
        atom1 = {"state_0": sha256_canonical_json({"atom": "state_0", "seq": "AC"})}
        ident1 = {"state_0": sha256_canonical_json({"ident": "state_0", "seq": "AC"})}

        dg0 = _make_distogram(1.0, topo=topo["state_0"], atom=atom0["state_0"], ident=ident0["state_0"])
        dg1 = _make_distogram(2.0, topo=topo["state_0"], atom=atom1["state_0"], ident=ident1["state_0"])
        ref0 = store.save_distogram_artifact(
            "state_0", dg0, seq_digest=cand0.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
        )
        ref1 = store.save_distogram_artifact(
            "state_0", dg1, seq_digest=cand1.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
        )
        assert ref0["relpath"] != ref1["relpath"]
        assert ref0["content_digest"] != ref1["content_digest"]

        ev0 = CandidateEval(
            commit_seq=0,
            source_step=0,
            candidate=cand0,
            eval_score=1.0,
            eval_terms={"contact_mse": 1.0},
            eval_direction="minimize",
            eval_protocol_digest=proto.eval_protocol_digest,
            topology_digests=topo,
            atom_map_digests=atom0,
            identity_digests=ident0,
            distogram_refs={"state_0": ref0},
            cache_hit=False,
        )
        store.write_commit(ev0, distogram_file_refs={"state_0": ref0})

        # Fault injection: commit 1 keeps ref1's content_digest/arrays/digests but swaps relpath+sha256 to ref0
        swapped_ref1 = copy.deepcopy(ref1)
        swapped_ref1["relpath"] = ref0["relpath"]
        swapped_ref1["sha256"] = ref0["sha256"]

        ev1_swapped = CandidateEval(
            commit_seq=1,
            source_step=1,
            candidate=cand1,
            eval_score=2.0,
            eval_terms={"contact_mse": 2.0},
            eval_direction="minimize",
            eval_protocol_digest=proto.eval_protocol_digest,
            topology_digests=topo,
            atom_map_digests=atom1,
            identity_digests=ident1,
            distogram_refs={"state_0": swapped_ref1},
            cache_hit=False,
        )

        # Gate A: write_commit rejects BEFORE writing commit_000001.json
        with pytest.raises(HallucinationLabError) as ei_wc:
            store.write_commit(ev1_swapped, distogram_file_refs={"state_0": swapped_ref1})
        assert ei_wc.value.diagnostic.code == ErrorCode.INTEGRITY
        assert not (run_dir / "commits" / "commit_000001.json").exists()

        # Also reject copying the ENTIRE intact ref0 verbatim onto commit 1 (even though ref0 == meta0!)
        ev1_copied_ref0 = CandidateEval(
            commit_seq=1,
            source_step=1,
            candidate=cand1,
            eval_score=2.0,
            eval_terms={"contact_mse": 2.0},
            eval_direction="minimize",
            eval_protocol_digest=proto.eval_protocol_digest,
            topology_digests=topo,
            atom_map_digests=atom1,
            identity_digests=ident1,
            distogram_refs={"state_0": ref0},
            cache_hit=False,
        )
        with pytest.raises(HallucinationLabError) as ei_copy:
            store.write_commit(ev1_copied_ref0, distogram_file_refs={"state_0": ref0})
        assert ei_copy.value.diagnostic.code == ErrorCode.INTEGRITY

        # Gate B: Even if commit_000001.json is forged directly on disk bypassing write_commit,
        # first publish_revision(COMPLETED) AND publish_revision(STOPPED, exportable=True) MUST fail!
        store.write_opt_step(
            0,
            {
                "version": SCHEMA_VERSION,
                "source_step": 0,
                "commit_seq": 1,
                "opt_loss": 2.0,
                "opt_terms": {"contact_mse": 2.0},
                "phase_id": "p0",
                "seq_rep_mode": "logits",
                "atomic_feature_mode": "dynamic_argmax",
                "recycle_count": 0,
            },
        )
        forged_c1_doc = candidate_eval_to_dict(ev1_swapped, distogram_file_refs={"state_0": swapped_ref1})
        forged_c1_sha = _write_json_bytes(run_dir / "commits" / "commit_000001.json", forged_c1_doc)
        store._commit_files[1] = {
            "commit_seq": 1,
            "source_step": 1,
            "seq_digest": cand1.seq_digest,
            "eval_score": 2.0,
            "relpath": "commits/commit_000001.json",
            "sha256": forged_c1_sha,
            "distogram_refs": {"state_0": swapped_ref1},
        }
        final_res = Result(
            result_id="res_final_1",
            role="final",
            commit_seq=1,
            candidate_eval=ev1_swapped,
            comparability_scope=proto.comparability_scope,
            available=True,
            valid_scope="completed_full_trajectory[0..1]",
        )
        best_res = Result(
            result_id="res_best_0",
            role="best",
            commit_seq=0,
            candidate_eval=ev0,
            comparability_scope=proto.comparability_scope,
            available=True,
            valid_scope="completed_full_trajectory[0..1]",
        )
        with pytest.raises(HallucinationLabError) as ei_pub:
            store.publish_revision(
                run_status=RunStatus.COMPLETED,
                config_digest=cfg_dig,
                input_digest=prob_dig,
                eval_protocol_digest=proto.eval_protocol_digest,
                provenance={"source": "v12_unit"},
                resumable=False,
                non_resumable_reasons=("no_snapshots",),
                latest_commit_seq=1,
                num_commits=2,
                num_opt_steps=1,
                final_result=result_to_dict(final_res, distogram_file_refs={"state_0": swapped_ref1}),
                best_result=result_to_dict(best_res, distogram_file_refs={"state_0": ref0}),
                stopped_early=False,
                exportable=True,
                control_requests=[],
                planned_total_steps=1,
            )
        assert ei_pub.value.diagnostic.code == ErrorCode.INTEGRITY
        assert not (run_dir / "current.json").exists()

        # Also rejected on first publish of STOPPED(exportable=True)
        final_stop = Result(
            result_id="res_final_1",
            role="final",
            commit_seq=1,
            candidate_eval=ev1_swapped,
            comparability_scope=proto.comparability_scope,
            available=True,
            valid_scope="stopped_early_partial_trajectory[0..1]",
        )
        best_stop = Result(
            result_id="res_best_0",
            role="best",
            commit_seq=0,
            candidate_eval=ev0,
            comparability_scope=proto.comparability_scope,
            available=True,
            valid_scope="stopped_early_partial_trajectory[0..1]",
        )
        with pytest.raises(HallucinationLabError) as ei_stop_pub:
            store.publish_revision(
                run_status=RunStatus.STOPPED,
                config_digest=cfg_dig,
                input_digest=prob_dig,
                eval_protocol_digest=proto.eval_protocol_digest,
                provenance={"source": "v12_unit"},
                resumable=False,
                non_resumable_reasons=("no_snapshots",),
                latest_commit_seq=1,
                num_commits=2,
                num_opt_steps=1,
                final_result=result_to_dict(final_stop, distogram_file_refs={"state_0": swapped_ref1}),
                best_result=result_to_dict(best_stop, distogram_file_refs={"state_0": ref0}),
                stopped_early=True,
                stop_reason="stop_requested",
                exportable=True,
                control_requests=[],
                planned_total_steps=2,
            )
        assert ei_stop_pub.value.diagnostic.code == ErrorCode.INTEGRITY
        assert not (run_dir / "current.json").exists()
    finally:
        store.close()


def test_v12_distogram_missing_or_tampered_meta_and_snapshot_rejected(tmp_path: Path) -> None:
    """Missing .meta.json, tampered .meta.json, snapshot mismatch, and parent copy tamper all fail INTEGRITY."""
    # Case 1: Missing .meta.json in manifest artifacts.distograms (with re-signed current.json)
    d1 = tmp_path / "missing_meta"
    info1 = _build_complete_run(d1, run_id="run_missing_meta", snapshot_at_seq=1)
    st_ok = load_run_state(d1, verify_artifacts=True)
    assert st_ok.run_status == RunStatus.COMPLETED

    ref1 = info1["drefs_list"][1]["state_0"]
    meta_rel1 = ref1["relpath"].removesuffix(".npz") + ".meta.json"
    ptr1 = json.loads((d1 / "current.json").read_text(encoding="utf-8"))
    man1 = json.loads((d1 / ptr1["manifest_relpath"]).read_text(encoding="utf-8"))
    man1_dropped = copy.deepcopy(man1)
    del man1_dropped["artifacts"]["distograms"][meta_rel1]
    _resign_current_pointer(d1, man1_dropped)
    with pytest.raises(HallucinationLabError) as ei_missing:
        load_run_state(d1, verify_artifacts=True)
    assert ei_missing.value.diagnostic.code == ErrorCode.INTEGRITY

    # Case 2: Tampered .meta.json content (re-signed in artifacts.distograms & snapshot)
    d2 = tmp_path / "tampered_meta"
    info2 = _build_complete_run(d2, run_id="run_tampered_meta", snapshot_at_seq=None)
    ref2 = info2["drefs_list"][1]["state_0"]
    meta_rel2 = ref2["relpath"].removesuffix(".npz") + ".meta.json"
    meta_doc2 = json.loads((d2 / meta_rel2).read_text(encoding="utf-8"))
    meta_doc2["content_digest"] = "0" * 64
    new_meta_sha2 = _write_json_bytes(d2 / meta_rel2, meta_doc2)
    ptr2 = json.loads((d2 / "current.json").read_text(encoding="utf-8"))
    man2 = json.loads((d2 / ptr2["manifest_relpath"]).read_text(encoding="utf-8"))
    man2["artifacts"]["distograms"][meta_rel2] = new_meta_sha2
    _resign_current_pointer(d2, man2)
    with pytest.raises(HallucinationLabError) as ei_tamper:
        load_run_state(d2, verify_artifacts=True)
    assert ei_tamper.value.diagnostic.code == ErrorCode.INTEGRITY

    # Case 3: Snapshot file_hashes missing paired .meta.json (re-signed snapshot + manifest)
    d3 = tmp_path / "snap_missing_meta"
    info3 = _build_complete_run(d3, run_id="run_snap_meta", snapshot_at_seq=1)
    snap_entry = info3["snap_entry"]
    assert snap_entry is not None
    snap_rel = snap_entry["manifest_relpath"]
    snap_doc = json.loads((d3 / snap_rel).read_text(encoding="utf-8"))
    meta_rel3 = info3["drefs_list"][1]["state_0"]["relpath"].removesuffix(".npz") + ".meta.json"
    assert meta_rel3 in snap_doc["file_hashes"]
    del snap_doc["file_hashes"][meta_rel3]
    snap_body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    snap_doc["integrity_digest"] = sha256_canonical_json(snap_body)
    new_snap_sha = _write_json_bytes(d3 / snap_rel, snap_doc)
    ptr3 = json.loads((d3 / "current.json").read_text(encoding="utf-8"))
    man3 = json.loads((d3 / ptr3["manifest_relpath"]).read_text(encoding="utf-8"))
    man3["artifacts"]["snapshots"][0]["manifest_sha256"] = new_snap_sha
    man3["artifacts"]["snapshots"][0]["integrity_digest"] = snap_doc["integrity_digest"]
    _resign_current_pointer(d3, man3)
    with pytest.raises(HallucinationLabError) as ei_snap:
        load_and_verify_snapshot(run_dir=d3, snapshot_id=snap_entry["snapshot_id"])
    assert ei_snap.value.diagnostic.code == ErrorCode.INTEGRITY

    # Case 4: copy_verified_distogram_from_parent rejects missing parent .meta.json (never fabricates sidecar!)
    d4_parent = tmp_path / "parent_missing_meta"
    info4 = _build_complete_run(d4_parent, run_id="run_parent_ok", snapshot_at_seq=1)
    ref4 = info4["drefs_list"][0]["state_0"]
    meta_rel4 = ref4["relpath"].removesuffix(".npz") + ".meta.json"
    (d4_parent / meta_rel4).unlink()
    child_store = JobStore.create_exclusive(tmp_path / "child_copy", "run_child")
    try:
        with pytest.raises(HallucinationLabError) as ei_parent:
            child_store.copy_verified_distogram_from_parent(d4_parent, ref4)
        assert ei_parent.value.diagnostic.code == ErrorCode.INTEGRITY
    finally:
        child_store.close()


def test_v12_distogram_positive_multistate_per_step_fixed_dedup_and_resume_copy(tmp_path: Path) -> None:
    """Positive controls: multistate, per_step same-seq distinct logits, fixed dedup, snapshot + parent copy."""
    # 1. Multistate + snapshot + resume copy
    d_multi = tmp_path / "multistate_ok"
    info_m = _build_complete_run(
        d_multi,
        run_id="run_multi",
        state_ids=("state_holo", "state_apo"),
        seqs=("AA", "AC"),
        scores=(1.5, 0.8),
        snapshot_at_seq=1,
    )
    loaded_m = load_run_state(d_multi, verify_artifacts=True)
    assert loaded_m.run_status == RunStatus.COMPLETED
    snap_m = load_and_verify_snapshot(run_dir=d_multi, snapshot_id=info_m["snap_entry"]["snapshot_id"])
    assert len(snap_m.parent_history) == 2

    child_dir = tmp_path / "child_multi"
    child_store = JobStore.create_exclusive(child_dir, "run_child_multi")
    try:
        for ev in snap_m.parent_history:
            copied = {
                sid: child_store.copy_verified_distogram_from_parent(d_multi, ref)
                for sid, ref in ev.distogram_refs.items()
            }
            child_store.write_commit(ev, distogram_file_refs=copied)
    finally:
        child_store.close()

    # 2. per_step: same sequence across commits with DIFFERENT logits (distinct content_digest & files)
    d_per_step = tmp_path / "per_step_same_seq"
    info_ps = _build_complete_run(
        d_per_step,
        run_id="run_per_step",
        seqs=("AA", "AA"),
        scores=(1.2, 0.9),
        disto_vals=(1.0, 2.5),
        eval_rng_policy="per_step",
        snapshot_at_seq=1,
    )
    assert info_ps["drefs_list"][0]["state_0"]["relpath"] != info_ps["drefs_list"][1]["state_0"]["relpath"]
    assert info_ps["drefs_list"][0]["state_0"]["content_digest"] != info_ps["drefs_list"][1]["state_0"]["content_digest"]
    assert load_run_state(d_per_step, verify_artifacts=True).run_status == RunStatus.COMPLETED
    assert load_and_verify_snapshot(run_dir=d_per_step, snapshot_id="snap_000001").snapshot_id == "snap_000001"

    # Cross-check: binding commit 1's CandidateEval to commit 0's ref (same seq, different content_digest) fails
    # when meta_doc is commit 0's sidecar vs swapped ref1
    swapped_ps = copy.deepcopy(info_ps["drefs_list"][1]["state_0"])
    swapped_ps["relpath"] = info_ps["drefs_list"][0]["state_0"]["relpath"]
    swapped_ps["sha256"] = info_ps["drefs_list"][0]["state_0"]["sha256"]
    ev1_ps = info_ps["evals"][1]
    meta0_ps = json.loads(
        (d_per_step / (info_ps["drefs_list"][0]["state_0"]["relpath"].removesuffix(".npz") + ".meta.json")).read_text(
            encoding="utf-8"
        )
    )
    with pytest.raises(HallucinationLabError) as ei_ps:
        validate_distogram_ref_binding(
            swapped_ps,
            state_id="state_0",
            seq_digest=ev1_ps.candidate.seq_digest,
            eval_protocol_digest=ev1_ps.eval_protocol_digest,
            expected_topology_digest=ev1_ps.topology_digests["state_0"],
            expected_atom_map_digest=ev1_ps.atom_map_digests["state_0"],
            expected_identity_digest=ev1_ps.identity_digests["state_0"],
            meta_doc=meta0_ps,
        )
    assert ei_ps.value.diagnostic.code == ErrorCode.INTEGRITY

    # 3. Legitimate fixed dedup: identical sequence & identical logits share ONE immutable NPZ + .meta.json
    d_dedup = tmp_path / "fixed_dedup"
    info_dd = _build_complete_run(
        d_dedup,
        run_id="run_fixed_dedup",
        seqs=("AA", "AA"),
        scores=(1.0, 1.0),
        disto_vals=(1.0, 1.0),
        eval_rng_policy="fixed",
        snapshot_at_seq=1,
    )
    assert info_dd["drefs_list"][0]["state_0"]["relpath"] == info_dd["drefs_list"][1]["state_0"]["relpath"]
    assert info_dd["drefs_list"][0]["state_0"] == info_dd["drefs_list"][1]["state_0"]
    assert load_run_state(d_dedup, verify_artifacts=True).run_status == RunStatus.COMPLETED
    assert load_and_verify_snapshot(run_dir=d_dedup, snapshot_id="snap_000001").snapshot_id == "snap_000001"


# ---------------------------------------------------------------------------
# 3. Defect (2): Manifest Required input_digest and provenance
# ---------------------------------------------------------------------------

def test_v12_manifest_missing_or_invalid_input_digest_and_provenance_rejected(tmp_path: Path) -> None:
    """Missing/empty/invalid input_digest or provenance fails INTEGRITY even with re-signed pointer SHA."""
    # Re-signed manifest missing input_digest (problem_spec lacks problem_digest)
    d_no_id = tmp_path / "missing_input_digest"
    _build_complete_run(d_no_id, run_id="run_no_id", include_problem_digest=False)
    ptr = json.loads((d_no_id / "current.json").read_text(encoding="utf-8"))
    man = json.loads((d_no_id / ptr["manifest_relpath"]).read_text(encoding="utf-8"))

    for bad_id_case in ("__DELETE__", "", None, "i" * 64, "A" * 64, "a" * 63, 123):
        m_bad = copy.deepcopy(man)
        if bad_id_case == "__DELETE__":
            del m_bad["input_digest"]
        else:
            m_bad["input_digest"] = bad_id_case
        _resign_current_pointer(d_no_id, m_bad)
        with pytest.raises(HallucinationLabError) as ei:
            load_run_state(d_no_id, verify_artifacts=True)
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei.value.diagnostic.field == "input_digest"

    # Re-signed manifest missing / empty / malformed provenance
    for bad_prov_case in ("__DELETE__", None, {}, [], "v8_unit"):
        m_bad = copy.deepcopy(man)
        if bad_prov_case == "__DELETE__":
            del m_bad["provenance"]
        else:
            m_bad["provenance"] = bad_prov_case
        _resign_current_pointer(d_no_id, m_bad)
        with pytest.raises(HallucinationLabError) as ei:
            load_run_state(d_no_id, verify_artifacts=True)
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei.value.diagnostic.field == "provenance"

    # provenance.digests.problem_digest present but mismatched or non-hex
    for bad_pdig in ("f" * 64, "not-a-sha", None):
        m_bad = copy.deepcopy(man)
        m_bad["provenance"] = {"source": "prod", "digests": {"problem_digest": bad_pdig}}
        _resign_current_pointer(d_no_id, m_bad)
        with pytest.raises(HallucinationLabError) as ei:
            load_run_state(d_no_id, verify_artifacts=True)
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei.value.diagnostic.field == "provenance.digests.problem_digest"

    # Non-finite float inside provenance rejected as INTEGRITY (not ValueError)
    m_nan = copy.deepcopy(man)
    m_nan["provenance"] = {"source": "custom", "metric": float("nan")}
    with pytest.raises(HallucinationLabError) as ei_nan:
        validate_committed_manifest_semantics(m_nan, phase="storage.integrity")
    assert ei_nan.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_nan.value.diagnostic.field == "provenance"


def test_v12_manifest_provenance_minimal_extension_and_early_states_preserved(tmp_path: Path) -> None:
    """Minimal {"source":"v8_unit"}, arbitrary extension provenance, and early 0-commit states remain valid."""
    # 1. Arbitrary extension provenance (including non-dict evidence_gaps to prove no extra nested schema!)
    d_ext = tmp_path / "ext_prov"
    info_ext = _build_complete_run(
        d_ext,
        run_id="run_ext_prov",
        provenance={
            "source": "v8_unit",
            "custom_extension": {"tag": "exp-1", "evidence_gaps": ["custom_list_allowed"]},
        },
        include_problem_digest=False,
    )
    loaded_ext = load_run_state(d_ext, verify_artifacts=True)
    assert loaded_ext.manifest["input_digest"] == info_ext["prob_dig"]
    assert loaded_ext.manifest["provenance"]["source"] == "v8_unit"

    # 2. Production-shaped provenance with matching digests.problem_digest
    d_prod = tmp_path / "prod_prov"
    proto = _make_eval_protocol()
    store, cfg_dig, prob_dig, _prob_doc, _sched_doc = _init_static_store(
        d_prod, run_id="run_prod_early", proto=proto, total_steps=2
    )
    try:
        # Early 0-commit RUNNING and 0-commit FAILED with minimal provenance & matching digests.problem_digest
        store.publish_revision(
            run_status=RunStatus.RUNNING,
            config_digest=cfg_dig,
            input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "early_running", "digests": {"problem_digest": prob_dig}},
            resumable=True,
            non_resumable_reasons=(),
            latest_commit_seq=None,
            num_commits=0,
            num_opt_steps=0,
            final_result=None,
            best_result=None,
            stopped_early=False,
            exportable=False,
            control_requests=[],
            planned_total_steps=2,
        )
        assert load_run_state(d_prod, verify_artifacts=True).run_status == RunStatus.RUNNING

        # Empty provenance rejected at publish_revision before writing revision 2
        with pytest.raises(HallucinationLabError) as ei_empty:
            store.publish_revision(
                run_status=RunStatus.FAILED,
                config_digest=cfg_dig,
                input_digest=prob_dig,
                eval_protocol_digest=proto.eval_protocol_digest,
                provenance={},
                resumable=False,
                non_resumable_reasons=("no_snapshots",),
                latest_commit_seq=None,
                num_commits=0,
                num_opt_steps=0,
                final_result=None,
                best_result=None,
                stopped_early=False,
                exportable=False,
                control_requests=[],
                planned_total_steps=2,
            )
        assert ei_empty.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_empty.value.diagnostic.field == "provenance"

        # Valid 0-commit FAILED succeeds with minimal provenance
        store.publish_revision(
            run_status=RunStatus.FAILED,
            config_digest=cfg_dig,
            input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "early_failed"},
            resumable=False,
            non_resumable_reasons=("no_snapshots",),
            latest_commit_seq=None,
            num_commits=0,
            num_opt_steps=0,
            final_result=None,
            best_result=None,
            stopped_early=False,
            exportable=False,
            diagnostic=Diagnostic(
                code=ErrorCode.EXECUTION,
                phase="runtime.execute",
                field=None,
                impact="Early failure.",
                message="Early failure.",
            ),
            control_requests=[],
            planned_total_steps=2,
        )
        assert load_run_state(d_prod, verify_artifacts=True).run_status == RunStatus.FAILED
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Defect (3a): current.json manifest_relpath malformed filesystem string -> INTEGRITY (4)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_rel",
    [
        "revisions/manifest\x00_r000001.json",
        "revisions/manifest_\ud800.json",
        "../outside.json",
        "/abs/manifest_r000001.json",
        "revisions\\manifest_r000001.json",
        "revisions//manifest_r000001.json",
        "   ",
    ],
)
def test_v12_current_json_malformed_manifest_relpath_is_integrity_for_reader_and_owner(
    tmp_path: Path,
    bad_rel: str,
) -> None:
    """NUL and unencodable high surrogates (\ud800) in current.json yield INTEGRITY (4), never INTERNAL."""
    run_dir = tmp_path / "bad_ptr"
    proto = _make_eval_protocol()
    owner_store, cfg_dig, prob_dig, _prob_doc, _sched_doc = _init_static_store(
        run_dir, run_id="run_bad_ptr", proto=proto, total_steps=1
    )
    try:
        owner_store.publish_revision(
            run_status=RunStatus.RUNNING,
            config_digest=cfg_dig,
            input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "v12_ptr_test"},
            resumable=False,
            non_resumable_reasons=("no_snapshots",),
            latest_commit_seq=None,
            num_commits=0,
            num_opt_steps=0,
            final_result=None,
            best_result=None,
            stopped_early=False,
            exportable=False,
            control_requests=[],
            planned_total_steps=1,
        )

        ptr_path = run_dir / "current.json"
        ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
        ptr["manifest_relpath"] = bad_rel
        # json.dumps(..., ensure_ascii=True) encodes \ud800 as \ud800 and \x00 as \u0000 cleanly in JSON!
        ptr_path.write_text(json.dumps(ptr, ensure_ascii=True), encoding="utf-8")

        # 1. External read path (storage.load_run_state -> status / check / export)
        with pytest.raises(HallucinationLabError) as ei_read:
            load_run_state(run_dir, verify_artifacts=False)
        assert ei_read.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_read.value.diagnostic.field == "current.json"

        # 2. Owner read path (JobStore._read_verified_disk_committed_manifest & sync_committed_state_from_disk)
        with pytest.raises(HallucinationLabError) as ei_owner:
            owner_store._read_verified_disk_committed_manifest(phase="storage.publish")
        assert ei_owner.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_owner.value.diagnostic.field == "current.json"

        with pytest.raises(HallucinationLabError) as ei_sync:
            owner_store.sync_committed_state_from_disk()
        assert ei_sync.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_sync.value.diagnostic.field == "current.json"
    finally:
        owner_store.close()


def test_v12_posix_surrogateescape_run_dir_and_relpath_preserved(tmp_path: Path) -> None:
    """Legal POSIX surrogateescape bytes in run_dir and relpath remain supported (no false rejection)."""
    surr_rel = os.fsdecode(b"revisions/manifest_\x80.json")
    assert validate_safe_relative_posix_path(surr_rel, field="current.json") == surr_rel

    surr_run_dir = Path(os.fsdecode(os.fsencode(tmp_path) + b"/run_surr_\x80_v12"))
    _build_complete_run(surr_run_dir, run_id="run_surr")
    loaded = load_run_state(surr_run_dir, verify_artifacts=True)
    assert loaded.run_status == RunStatus.COMPLETED

    # A current.json pointing to a missing legal surrogateescape relpath yields INTEGRITY (missing file), not INTERNAL
    ptr_path = surr_run_dir / "current.json"
    ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
    ptr["manifest_relpath"] = surr_rel
    ptr_path.write_text(json.dumps(ptr, ensure_ascii=True), encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_miss:
        load_run_state(surr_run_dir, verify_artifacts=False)
    assert ei_miss.value.diagnostic.code == ErrorCode.INTEGRITY


def test_v12_distogram_history_intermediate_and_role_mismatch_rejected(tmp_path: Path) -> None:
    """3-commit run (best=1, final=2, history=0): tampering history[0] or best/final distogram_refs fails INTEGRITY."""
    d_hist = tmp_path / "hist_3commit"
    info = _build_complete_run(
        d_hist,
        run_id="run_hist3",
        seqs=("AA", "AC", "AD"),
        scores=(3.0, 0.5, 2.0),
        disto_vals=(1.0, 2.0, 3.0),
        snapshot_at_seq=2,
    )
    assert load_run_state(d_hist, verify_artifacts=True).run_status == RunStatus.COMPLETED

    # Swap commit 0 (neither final nor best!) to point to commit 1 relpath/sha256, re-signing commit 0 & manifest
    ref0 = copy.deepcopy(info["drefs_list"][0]["state_0"])
    ref1 = info["drefs_list"][1]["state_0"]
    ref0["relpath"] = ref1["relpath"]
    ref0["sha256"] = ref1["sha256"]

    c0_path = d_hist / "commits" / "commit_000000.json"
    c0_doc = json.loads(c0_path.read_text(encoding="utf-8"))
    c0_doc["distogram_refs"]["state_0"] = ref0
    new_c0_sha = _write_json_bytes(c0_path, c0_doc)

    ptr = json.loads((d_hist / "current.json").read_text(encoding="utf-8"))
    man = json.loads((d_hist / ptr["manifest_relpath"]).read_text(encoding="utf-8"))
    man["artifacts"]["commits"][0]["sha256"] = new_c0_sha
    man["artifacts"]["commits"][0]["distogram_refs"]["state_0"] = ref0
    # Drop snapshot so we isolate manifest history commit 0 check cleanly
    man["artifacts"]["snapshots"] = []
    man["resumable"] = False
    man["non_resumable_reasons"] = ["no_snapshots"]
    _resign_current_pointer(d_hist, man)

    with pytest.raises(HallucinationLabError) as ei:
        load_run_state(d_hist, verify_artifacts=True)
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
