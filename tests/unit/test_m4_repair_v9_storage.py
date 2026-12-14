"""M4 v9 focused unit tests (contracts.py, storage.py, reports.py).

Self-contained CPU-only verification of strict JSON, typed records, and pre-publish disk gates:
- A1: Unified strict JSON parsing rejecting duplicate keys & non-finite constants across
      contracts.loads_json_strict, storage.read_json_strict, storage.probe_owner_liveness,
      and reports._read_source_json_verified.
- A2: Candidate typed-object vs mapping parity (version + deterministic alphabetical field order),
      Request error-carrier compatibility preserved, HardDecision zero-GPU-sync 1D NumPy/JAX
      integer array support + bool/np.bool_/float rejection, and strict persisted deserializers.
- A3: Typed current.json header agreement, manifest resumable/scalar strict typing,
      commit-index <-> disk-commit cross-checks, control_requests terminal consistency,
      validate_compatibility_scalars_strict + canonical_typed_json_equal boundary,
      snapshot integer strictness, and non-allowlist valid_scope contradiction checks.
- A4: Pre-publish on-disk verification in JobStore.write_snapshot and JobStore.publish_revision
      (COMPLETED & exportable STOPPED only; zero RUNNING full-history rescan; zero current.json
      recursion; honest failure on broken disk without weakening verification).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from hallucination_lab import contracts, reports, storage
from hallucination_lab.contracts import (
    CandidateEval,
    DesignSpace,
    Diagnostic,
    DiscreteCandidate,
    DistogramOutput,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    HardDecision,
    PrecisionPolicy,
    Receipt,
    Request,
    RequestStatus,
    Result,
    RunStatus,
    SCHEMA_VERSION,
    canonical_typed_json_equal,
    loads_json_strict,
    reconstruct_hard_decision_strict,
    sha256_canonical_json,
    validate_candidate_input_contract,
    validate_candidate_version_contract,
    validate_commit_index_entry_against_doc,
    validate_committed_manifest_semantics,
    validate_compatibility_scalars_strict,
)
from hallucination_lab.core.alphabet import AA_ALPHABET_AF3, AF3_ALPHABET_DIGEST
from hallucination_lab.reports import export_run_bundle, verify_exportable_run
from hallucination_lab.storage import (
    JobStore,
    candidate_eval_to_dict,
    candidate_from_dict,
    candidate_to_dict,
    control_request_from_dict,
    eval_protocol_to_dict,
    hard_decision_from_dict,
    hard_decision_to_dict,
    load_run_state,
    probe_owner_liveness,
    read_json_strict,
    result_to_dict,
)


# ---------------------------------------------------------------------------
# Self-contained fixture builders (no reliance on frozen or peer test files)
# ---------------------------------------------------------------------------

def _make_eval_protocol() -> EvalProtocol:
    return EvalProtocol(
        atomic_feature_mode="fixed_x",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=PrecisionPolicy.native_af3(),
        loss_id="v9_test_loss",
        loss_version="1.0.0",
        loss_params={"weight": 1.0},
        comparability_scope="v9_unit_scope",
    )


def _make_candidate(seq: str = "AC") -> DiscreteCandidate:
    return DiscreteCandidate(
        var_seqs={"v0": seq},
        state_chain_seqs={"s0": {"A": seq}},
        ligand_digests={"s0": {}},
        alphabet_digest=AF3_ALPHABET_DIGEST,
    )


def _make_hard_decision(
    cand: DiscreteCandidate,
    *,
    step_index: int = 0,
    schedule_digest: str = "s" * 64,
    rng_key_digest: str = "r" * 64,
) -> HardDecision:
    ids = tuple(AA_ALPHABET_AF3.index(ch) for ch in cand.var_seqs["v0"])
    return HardDecision(
        step_index=step_index,
        var_hard_aa_ids={"v0": ids},
        discrete_candidate=cand,
        projection_mode="logits_argmax",
        schedule_digest=schedule_digest,
        rng_key_digest=rng_key_digest,
    )


def _make_opt_step(step_index: int, opt_loss: float = 1.25) -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "source_step": step_index,
        "commit_seq": step_index + 1,
        "opt_loss": opt_loss,
        "opt_terms": {"loss": opt_loss},
        "phase_id": "constant",
        "seq_rep_mode": "soft",
        "atomic_feature_mode": "fixed_x",
        "recycle_count": 0,
        "diff_status": "exact",
    }


def _write_valid_static_configs(
    store: JobStore,
    proto: EvalProtocol,
    *,
    total_steps: int = 1,
) -> tuple[str, str]:
    sched_cfg: dict[str, Any] = {
        "kind": "constant",
        "total_steps": total_steps,
        "mode": "soft",
        "alpha": 1.0,
        "temperature": 1.0,
        "hard_weight": 0.0,
        "ste_backend": "softmax",
        "discrete_projection_mode": "logits_argmax",
        "bias_placement": "pre_temp",
        "atomic_feature_mode": "fixed_x",
        "recycle_count": 0,
    }
    effective: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "schedule": sched_cfg,
        "precision": {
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
            "version": SCHEMA_VERSION,
        },
        "problem": {"design_vars": {"v0": 2}},
    }
    cfg_digest = sha256_canonical_json(effective)
    problem_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "aa_alphabet": list(AA_ALPHABET_AF3),
        "root_seed": 7,
        "init_mode": "random",
        "design_vars": {"v0": 2},
        "states": [{"state_id": "s0"}],
        "problem_digest": "a" * 64,
    }
    sched_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        **sched_cfg,
        "planned_total_steps": total_steps,
        "schedule_spec_digest": sha256_canonical_json(sched_cfg),
    }
    store.write_static_json(
        "config/resolved_config.json",
        {"version": SCHEMA_VERSION, "config_digest": cfg_digest, "effective": effective, "raw": {}, "sources": {}},
    )
    store.write_static_json("config/problem_spec.json", problem_doc)
    store.write_static_json("config/schedule_spec.json", sched_doc)
    store.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))
    return cfg_digest, problem_doc["problem_digest"]


def _build_complete_run(
    run_dir: Path,
    *,
    run_id: str = "run-v9",
    total_steps: int = 1,
    final_status: RunStatus = RunStatus.COMPLETED,
    with_snapshot: bool = True,
    with_distogram: bool = True,
    eval_scores: tuple[float | int, ...] = (2.0, 1.0),
    valid_scope_override: str | None = None,
    control_requests: list[dict[str, Any]] | None = None,
) -> tuple[EvalProtocol, list[CandidateEval], dict[str, Any] | None]:
    proto = _make_eval_protocol()
    store = JobStore.create_exclusive(run_dir, run_id=run_id)
    snap_entry: dict[str, Any] | None = None
    evals: list[CandidateEval] = []
    drefs_list: list[dict[str, dict[str, Any]]] = []
    try:
        cfg_dig, prob_dig = _write_valid_static_configs(store, proto, total_steps=total_steps)
        seqs = ("AC", "AD", "AE", "AF")
        for seq_idx in range(total_steps + 1):
            cand = _make_candidate(seqs[seq_idx % len(seqs)])
            score = eval_scores[seq_idx] if seq_idx < len(eval_scores) else 1.0
            drefs: dict[str, dict[str, Any]] = {}
            if with_distogram:
                dist_out = DistogramOutput(
                    logits=np.zeros((2, 2, 64), dtype=np.float32),
                    probs=np.full((2, 2, 64), 1.0 / 64.0, dtype=np.float32),
                    bin_edges=np.linspace(2.0, 22.0, 63, dtype=np.float32),
                    contact_probs=np.zeros((2, 2), dtype=np.float32),
                    pair_valid_mask=np.ones((2, 2), dtype=bool),
                    topology_digest="t" * 64,
                    atom_map_digest="m" * 64,
                    identity_digest=f"{seq_idx:064x}",
                )
                ref = store.save_distogram_artifact(
                    "s0",
                    dist_out,
                    seq_digest=cand.seq_digest,
                    eval_protocol_digest=proto.eval_protocol_digest,
                )
                drefs["s0"] = ref
            ev = CandidateEval(
                commit_seq=seq_idx,
                source_step=seq_idx,
                candidate=cand,
                eval_score=score,
                eval_terms={"loss": score},
                eval_direction="minimize",
                eval_protocol_digest=proto.eval_protocol_digest,
                topology_digests={"s0": "t" * 64},
                atom_map_digests={"s0": "m" * 64},
                identity_digests={"s0": f"{seq_idx:064x}"},
                distogram_refs=drefs,
                cache_hit=False,
            )
            store.write_commit(ev, distogram_file_refs=drefs)
            if seq_idx > 0:
                store.write_opt_step(seq_idx - 1, _make_opt_step(seq_idx - 1, opt_loss=float(score)))
            evals.append(ev)
            drefs_list.append(drefs)

        if with_snapshot:
            from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

            last_idx = len(evals) - 1
            sched_host, rng_host = make_valid_snapshot_schedule_and_rng(
                step_index=last_idx, total_steps=total_steps, root_seed=7
            )
            hd = _make_hard_decision(
                evals[last_idx].candidate,
                step_index=last_idx,
                schedule_digest=sched_host["schedule_digest"],
                rng_key_digest=rng_host["rep_key_digest"],
            )
            ph_dicts = [candidate_eval_to_dict(e, distogram_file_refs=dr) for e, dr in zip(evals, drefs_list)]
            best_idx = min(range(len(evals)), key=lambda i: float(evals[i].eval_score))
            snap_entry = store.write_snapshot(
                commit_seq=last_idx,
                step_index=last_idx,
                design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
                optimizer_state_host={"step": last_idx},
                schedule_state_host=sched_host,
                schedule_extra_arrays=None,
                rng_state=rng_host,
                hard_decision=hd,
                parent_history_dicts=ph_dicts,
                final_eval_dict=ph_dicts[-1],
                best_eval_dict=ph_dicts[best_idx],
                compatibility={"extensions": {}},
                eval_protocol_digest=proto.eval_protocol_digest,
                alphabet_digest=AF3_ALPHABET_DIGEST,
                precision_policy_digest=proto.precision_policy.policy_digest,
            )

        best_idx = min(range(len(evals)), key=lambda i: float(evals[i].eval_score))
        last_idx = len(evals) - 1
        default_scope = (
            f"completed_full_trajectory[0..{last_idx}]"
            if final_status == RunStatus.COMPLETED
            else f"stopped_early_partial_trajectory[0..{last_idx}]"
        )
        vscope = default_scope if valid_scope_override is None else valid_scope_override
        final_res = result_to_dict(
            Result(
                result_id=f"{run_id}_final_{last_idx}",
                role="final",
                commit_seq=last_idx,
                candidate_eval=evals[last_idx],
                comparability_scope=proto.comparability_scope,
                available=True,
                valid_scope=vscope,
            ),
            distogram_file_refs=drefs_list[last_idx],
        )
        best_res = result_to_dict(
            Result(
                result_id=f"{run_id}_best_{best_idx}",
                role="best",
                commit_seq=best_idx,
                candidate_eval=evals[best_idx],
                comparability_scope=proto.comparability_scope,
                available=True,
                valid_scope=vscope,
            ),
            distogram_file_refs=drefs_list[best_idx],
        )
        store.publish_revision(
            run_status=final_status,
            config_digest=cfg_dig,
            input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "v9_unit"},
            resumable=True,
            non_resumable_reasons=(),
            latest_commit_seq=last_idx,
            num_commits=len(evals),
            num_opt_steps=total_steps,
            final_result=final_res,
            best_result=best_res,
            stopped_early=(final_status == RunStatus.STOPPED),
            stop_reason="stop_requested" if final_status == RunStatus.STOPPED else None,
            exportable=True,
            elapsed_seconds=1,  # legal int -> float scientific value
            control_requests=control_requests if control_requests is not None else [],
            planned_total_steps=total_steps,
        )
    finally:
        store.close()
    return proto, evals, snap_entry


def _resign_manifest_and_pointer(run_dir: Path, manifest: dict[str, Any]) -> None:
    ptr_path = run_dir / "current.json"
    ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
    man_path = run_dir / ptr["manifest_relpath"]
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    man_path.write_bytes(raw)
    ptr["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    ptr_raw = json.dumps(ptr, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    ptr_path.write_bytes(ptr_raw)


def _make_valid_compat() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "package_version": "0.1.0",
        "code_digest": "a" * 64,
        "config_digest": "b" * 64,
        "problem_digest": "c" * 64,
        "space_digest": "d" * 64,
        "alphabet_digest": AF3_ALPHABET_DIGEST,
        "precision_policy_digest": "e" * 64,
        "eval_protocol_digest": "f" * 64,
        "schedule_spec_digest": "1" * 64,
        "total_steps": 3,
        "root_seed": 42,
        "eval_seed": 99,
        "environment": {
            "python_major_minor": "3.12",
            "jax_version": "0.4.30",
            "numpy_version": "1.26.4",
            "jax_enable_x64": False,
            "device_platform": "cpu",
        },
        "model": {
            "backend": "af3",
            "model_name": None,
            "model_digest": "2" * 64,
            "weights_digest": "3" * 64,
        },
        "extensions": {},
    }


# ---------------------------------------------------------------------------
# A1. Unified Strict JSON Parsing (Duplicate Keys + Non-Finite Constants)
# ---------------------------------------------------------------------------

def test_v9_a1_strict_json_duplicate_keys_and_nonfinite_rejected_everywhere(tmp_path: Path) -> None:
    # 1. Direct contracts.loads_json_strict
    assert loads_json_strict('{"a": 1, "b": {"c": [1, 2.5]}}', field="sample.json") == {"a": 1, "b": {"c": [1, 2.5]}}
    for bad_txt in (
        '{"secret_key": 1, "secret_key": 2}',
        '{"nested": {"k": 1, "k": 2}}',
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
    ):
        with pytest.raises(HallucinationLabError) as ei:
            loads_json_strict(bad_txt, field="sample.json", phase="test.json")
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
        assert "secret_key" not in ei.value.diagnostic.message

    with pytest.raises(HallucinationLabError) as ei_cfg:
        loads_json_strict('{"k": 1, "k": 2}', field="inputs.candidate_path", phase="config.syntax", error_code=ErrorCode.CONFIG)
    assert ei_cfg.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_cfg.value.diagnostic.phase == "config.syntax"

    # 2. storage.read_json_strict rejects duplicate keys across persisted records
    run_dir = tmp_path / "run_dup_json"
    _build_complete_run(run_dir, run_id="run-dup")
    assert load_run_state(run_dir, verify_artifacts=True).run_status == RunStatus.COMPLETED

    # Duplicate key in current.json -> INTEGRITY
    ptr_text = (run_dir / "current.json").read_text(encoding="utf-8").strip()
    dup_ptr = ptr_text[:-1] + ',"revision":1}\n'
    (run_dir / "current.json").write_text(dup_ptr, encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_ptr:
        load_run_state(run_dir, verify_artifacts=False)
    assert ei_ptr.value.diagnostic.code == ErrorCode.INTEGRITY

    # 3. Duplicate key inside SHA-re-signed config/eval_protocol.json -> rejected by BOTH storage & reports!
    run_dir2 = tmp_path / "run_dup_reports"
    _build_complete_run(run_dir2, run_id="run-dup-rep")
    ep_path = run_dir2 / "config" / "eval_protocol.json"
    ep_text = ep_path.read_text(encoding="utf-8").strip()
    dup_ep_bytes = (ep_text[:-1] + ',"version":1}\n').encode("utf-8")
    ep_path.write_bytes(dup_ep_bytes)
    new_ep_sha = hashlib.sha256(dup_ep_bytes).hexdigest()

    ptr2 = json.loads((run_dir2 / "current.json").read_text(encoding="utf-8"))
    man2 = json.loads((run_dir2 / ptr2["manifest_relpath"]).read_text(encoding="utf-8"))
    man2["artifacts"]["static_files"]["config/eval_protocol.json"] = new_ep_sha
    # Also re-sign snapshot file_hashes so only duplicate-key JSON parser catches it
    snap_rel = man2["artifacts"]["snapshots"][0]["manifest_relpath"]
    snap_doc = json.loads((run_dir2 / snap_rel).read_text(encoding="utf-8"))
    snap_doc["file_hashes"]["config/eval_protocol.json"] = new_ep_sha
    snap_body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    snap_doc["integrity_digest"] = sha256_canonical_json(snap_body)
    snap_bytes = json.dumps(snap_doc, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    (run_dir2 / snap_rel).write_bytes(snap_bytes)
    man2["artifacts"]["snapshots"][0]["integrity_digest"] = snap_doc["integrity_digest"]
    man2["artifacts"]["snapshots"][0]["manifest_sha256"] = hashlib.sha256(snap_bytes).hexdigest()
    _resign_manifest_and_pointer(run_dir2, man2)

    with pytest.raises(HallucinationLabError) as ei_st:
        load_run_state(run_dir2, verify_artifacts=True)
    assert ei_st.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as ei_rep:
        verify_exportable_run(run_dir=run_dir2, manifest=man2, export_format="json")
    assert ei_rep.value.diagnostic.code == ErrorCode.INTEGRITY

    # 4. probe_owner_liveness: duplicate-key or corrupt .owner.lock degrades honestly to ("unconfirmed", None)
    lock_dir = tmp_path / "lock_probe"
    lock_dir.mkdir()
    lock_path = lock_dir / ".owner.lock"
    lock_path.write_text('{"hostname": "localhost", "hostname": "other"}', encoding="utf-8")
    assert probe_owner_liveness(lock_dir, RunStatus.RUNNING) == ("unconfirmed", None)
    lock_path.write_text("{corrupt_json", encoding="utf-8")
    assert probe_owner_liveness(lock_dir, RunStatus.RUNNING) == ("unconfirmed", None)
    lock_path.write_text('{"hostname": "remote-host-never-matches.invalid"}', encoding="utf-8")
    assert probe_owner_liveness(lock_dir, RunStatus.RUNNING) == ("unconfirmed", None)


# ---------------------------------------------------------------------------
# A2. Candidate Parity, Request Carrier Preservation, HardDecision Arrays & Deserializers
# ---------------------------------------------------------------------------

def test_v9_a2_candidate_typed_vs_mapping_parity_and_request_carrier_preserved() -> None:
    # Request MUST remain constructible with malformed values for M1 USAGE receipts
    bad_req = Request(version=True, operation="not_a_real_op", inputs="not_a_mapping")  # type: ignore[arg-type]
    assert bad_req.version is True
    assert bad_req.operation == "not_a_real_op"

    # Existing domain constructors reject bool/float version & non-str maps
    with pytest.raises(ValueError):
        PrecisionPolicy(version=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PrecisionPolicy(version=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DesignSpace(vars={"v0": 2}, aa_alphabet=AA_ALPHABET_AF3, alphabet_digest=AF3_ALPHABET_DIGEST, version=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DiscreteCandidate(
            version=True,  # type: ignore[arg-type]
            var_seqs={"v0": "AC"},
            state_chain_seqs={"s0": {"A": "AC"}},
            ligand_digests={"s0": {}},
            alphabet_digest=AF3_ALPHABET_DIGEST,
        )
    with pytest.raises(ValueError):
        DiscreteCandidate(
            version=1.0,  # type: ignore[arg-type]
            var_seqs={"v0": "AC"},
            state_chain_seqs={"s0": {"A": "AC"}},
            ligand_digests={"s0": {}},
            alphabet_digest=AF3_ALPHABET_DIGEST,
        )
    with pytest.raises(ValueError):
        DiscreteCandidate(
            var_seqs={1: "AC"},  # type: ignore[dict-item]
            state_chain_seqs={"s0": {"A": "AC"}},
            ligand_digests={"s0": {}},
            alphabet_digest=AF3_ALPHABET_DIGEST,
        )

    # Post-init mutated DiscreteCandidate vs Mapping parity (version + deterministic alphabetical multi-field order)
    valid_cand = _make_candidate("AC")
    valid_map = candidate_to_dict(valid_cand)

    # Backward-compatible inputs remain accepted
    res_typed = validate_candidate_input_contract(valid_cand)
    assert res_typed is not None and res_typed.form == "typed" and res_typed.candidate is valid_cand
    res_full = validate_candidate_input_contract(valid_map)
    assert res_full is not None and res_full.form == "full_mapping"
    res_pure = validate_candidate_input_contract({"var_seqs": {"v0": "AC"}})
    assert res_pure is not None and res_pure.form == "var_seqs"
    no_ver_full = {k: v for k, v in valid_map.items() if k != "version"}
    assert validate_candidate_input_contract(no_ver_full).form == "full_mapping"
    # Cryptographic seq_digest mismatch is deferred to Stage 4 INTEGRITY (not Stage 3 CONFIG)
    wrong_digest_map = dict(valid_map, seq_digest="0" * 64)
    assert validate_candidate_input_contract(wrong_digest_map).form == "full_mapping"

    # Version parity across mutated DiscreteCandidate and Mapping (True and 1.0)
    for bad_ver in (True, 1.0, "1", 2):
        tampered_obj = copy.copy(valid_cand)
        object.__setattr__(tampered_obj, "version", bad_ver)
        tampered_map = dict(valid_map, version=bad_ver)

        with pytest.raises(ValueError):
            tampered_obj.verify_digest()

        with pytest.raises(HallucinationLabError) as ei_obj:
            validate_candidate_version_contract(tampered_obj)
        with pytest.raises(HallucinationLabError) as ei_map:
            validate_candidate_version_contract(tampered_map)
        assert ei_obj.value.diagnostic.code == ei_map.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_obj.value.diagnostic.phase == ei_map.value.diagnostic.phase == "config.version"
        assert ei_obj.value.diagnostic.field == ei_map.value.diagnostic.field == "inputs.candidate.version"

    # Multi-field lexical order parity: alphabet_digest beats var_seqs identically for object and mapping
    multi_obj = copy.copy(valid_cand)
    object.__setattr__(multi_obj, "var_seqs", {1: 2})
    object.__setattr__(multi_obj, "alphabet_digest", "")
    multi_map = dict(valid_map, var_seqs={1: 2}, alphabet_digest="")

    with pytest.raises(HallucinationLabError) as ei_mo:
        validate_candidate_input_contract(multi_obj)
    with pytest.raises(HallucinationLabError) as ei_mm:
        validate_candidate_input_contract(multi_map)
    assert ei_mo.value.diagnostic.field == ei_mm.value.diagnostic.field == "inputs.candidate.alphabet_digest"
    assert ei_mo.value.diagnostic.phase == ei_mm.value.diagnostic.phase == "config.candidate"

    # storage.candidate_from_dict rejects float/bool version, missing version, non-str values
    for bad_persisted in (
        dict(valid_map, version=1.0),
        dict(valid_map, version=True),
        no_ver_full,
        dict(valid_map, var_seqs={"v0": 123}),
    ):
        with pytest.raises(HallucinationLabError) as ei_cfd:
            candidate_from_dict(bad_persisted)
        assert ei_cfd.value.diagnostic.code == ErrorCode.INTEGRITY


def test_v9_a2_hard_decision_arrays_zero_gpu_sync_and_persisted_strict_deserializers(tmp_path: Path) -> None:
    cand = _make_candidate("AC")
    ref_hd = _make_hard_decision(cand, step_index=0)

    # 1. Legitimate 1D NumPy integer arrays and 0-D integer scalars remain accepted with identical digest
    for valid_ids in (
        np.array([0, 4], dtype=np.int32),
        np.array([0, 4], dtype=np.int64),
        np.array([0, 4], dtype=np.uint8),
        [np.int32(0), np.int64(4)],
    ):
        hd = HardDecision(
            step_index=0,
            var_hard_aa_ids={"v0": valid_ids},  # type: ignore[arg-type]
            discrete_candidate=cand,
            projection_mode="logits_argmax",
            schedule_digest="s" * 64,
            rng_key_digest="r" * 64,
        )
        assert hd.var_hard_aa_ids["v0"] == (0, 4)
        assert hd.decision_digest == ref_hd.decision_digest

    # 2. Prove NO per-element iteration / __getitem__ / __index__ GPU-sync loop on array-like objects
    class _SingleSyncIntArray:
        dtype = np.dtype("int32")
        ndim = 1

        def __init__(self) -> None:
            self.tolist_calls = 0

        def __iter__(self) -> Any:
            raise AssertionError("Per-element iteration must NOT be called on 1D integer arrays!")

        def __getitem__(self, idx: Any) -> Any:
            raise AssertionError("Per-element indexing must NOT be called on 1D integer arrays!")

        def tolist(self) -> list[int]:
            self.tolist_calls += 1
            return [0, 4]

    fake_arr = _SingleSyncIntArray()
    hd_arr = HardDecision(
        step_index=0,
        var_hard_aa_ids={"v0": fake_arr},  # type: ignore[arg-type]
        discrete_candidate=cand,
        projection_mode="logits_argmax",
        schedule_digest="s" * 64,
        rng_key_digest="r" * 64,
    )
    assert fake_arr.tolist_calls == 1
    assert hd_arr.var_hard_aa_ids["v0"] == (0, 4)

    # 3. Real 1D JAX int32 array works cleanly without Tracer/GPU errors; JAX bool/float rejected
    import jax.numpy as jnp

    hd_jax = HardDecision(
        step_index=0,
        var_hard_aa_ids={"v0": jnp.array([0, 4], dtype=jnp.int32)},  # type: ignore[arg-type]
        discrete_candidate=cand,
        projection_mode="logits_argmax",
        schedule_digest="s" * 64,
        rng_key_digest="r" * 64,
    )
    assert hd_jax.decision_digest == ref_hd.decision_digest

    for bad_ids in (
        np.array([False, True], dtype=np.bool_),
        jnp.array([False, True], dtype=jnp.bool_),
        np.array([0.0, 1.0], dtype=np.float32),
        jnp.array([0.0, 1.0], dtype=jnp.float32),
        np.array([[0, 1]], dtype=np.int32),
        [np.bool_(False), 1],
        [False, 1],
        [0.0, 1.9],
        ["0", "1"],
    ):
        with pytest.raises(ValueError):
            HardDecision(
                step_index=0,
                var_hard_aa_ids={"v0": bad_ids},  # type: ignore[arg-type]
                discrete_candidate=cand,
                projection_mode="logits_argmax",
                schedule_digest="s" * 64,
                rng_key_digest="r" * 64,
            )

    for bad_kwargs in (
        {"version": True},
        {"version": 1.0},
        {"step_index": False},
        {"step_index": 0.0},
        {"step_index": 1.9},
        {"projection_mode": "unknown_mode"},
    ):
        kw: dict[str, Any] = dict(
            step_index=0,
            var_hard_aa_ids={"v0": (0, 1)},
            discrete_candidate=cand,
            projection_mode="logits_argmax",
            schedule_digest="s" * 64,
            rng_key_digest="r" * 64,
        )
        kw.update(bad_kwargs)
        with pytest.raises(ValueError):
            HardDecision(**kw)

    # 4. Persisted HardDecision strict deserializer rejects lossy truncation values
    hd_dict = hard_decision_to_dict(ref_hd)
    assert hard_decision_from_dict(hd_dict).decision_digest == ref_hd.decision_digest
    for mutated in (
        dict(hd_dict, version=1.0),
        dict(hd_dict, version=True),
        dict(hd_dict, step_index=0.5),
        dict(hd_dict, step_index=False),
        dict(hd_dict, var_hard_aa_ids={"v0": [False, 1.9]}),
        dict(hd_dict, var_hard_aa_ids={"v0": [0.0, 1.0]}),
        dict(hd_dict, schedule_digest=123),
    ):
        with pytest.raises(HallucinationLabError) as ei_hd:
            hard_decision_from_dict(mutated)
        assert ei_hd.value.diagnostic.code == ErrorCode.INTEGRITY

    # 5. Tampered snapshot hard_decision.json (re-hashed into snapshot.json + manifest) rejected by storage & reports!
    run_dir = tmp_path / "run_bad_hd"
    _build_complete_run(run_dir, run_id="run-bad-hd")
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / ptr["manifest_relpath"]).read_text(encoding="utf-8"))
    snap_rel = man["artifacts"]["snapshots"][0]["manifest_relpath"]
    snap_doc = json.loads((run_dir / snap_rel).read_text(encoding="utf-8"))
    hd_rel = f"{snap_doc['state_ref']}/hard_decision.json"
    hd_on_disk = json.loads((run_dir / hd_rel).read_text(encoding="utf-8"))
    hd_on_disk["var_hard_aa_ids"]["v0"] = [False, 1.9]
    hd_bytes = json.dumps(hd_on_disk, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    (run_dir / hd_rel).write_bytes(hd_bytes)
    snap_doc["file_hashes"][hd_rel] = hashlib.sha256(hd_bytes).hexdigest()
    snap_body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    snap_doc["integrity_digest"] = sha256_canonical_json(snap_body)
    snap_bytes = json.dumps(snap_doc, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    (run_dir / snap_rel).write_bytes(snap_bytes)
    man["artifacts"]["snapshots"][0]["integrity_digest"] = snap_doc["integrity_digest"]
    man["artifacts"]["snapshots"][0]["manifest_sha256"] = hashlib.sha256(snap_bytes).hexdigest()
    _resign_manifest_and_pointer(run_dir, man)

    with pytest.raises(HallucinationLabError) as ei_st_hd:
        load_run_state(run_dir, verify_artifacts=True)
    assert ei_st_hd.value.diagnostic.code == ErrorCode.INTEGRITY
    with pytest.raises(HallucinationLabError) as ei_rep_hd:
        verify_exportable_run(run_dir=run_dir, manifest=man, export_format="json")
    assert ei_rep_hd.value.diagnostic.code == ErrorCode.INTEGRITY

    # 6. control_request_from_dict strict types
    good_ctrl = {
        "version": SCHEMA_VERSION,
        "request_id": "ctl-1",
        "kind": "checkpoint",
        "status": RequestStatus.DONE.value,
        "created_at_utc": "2026-12-13T00:00:00Z",
        "updated_at_utc": "2026-12-13T00:00:01Z",
        "commit_seq": 0,
    }
    assert control_request_from_dict(good_ctrl).commit_seq == 0
    for bad_ctrl in (
        dict(good_ctrl, version=1.0),
        dict(good_ctrl, version=True),
        dict(good_ctrl, commit_seq=1.9),
        dict(good_ctrl, commit_seq=False),
        dict(good_ctrl, request_id=123),
        dict(good_ctrl, reason=99),
    ):
        with pytest.raises(HallucinationLabError) as ei_c:
            control_request_from_dict(bad_ctrl)
        assert ei_c.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# A3. Typed Header, Index-to-Record, Control Requests, Compatibility & valid_scope
# ---------------------------------------------------------------------------

def test_v9_a3_current_pointer_resumable_commit_index_control_requests_compat_and_valid_scope(
    tmp_path: Path,
) -> None:
    # 1. Valid complete run with integer scientific eval_score (2, 1) and elapsed_seconds=1 passes both storage & reports
    run_ok = tmp_path / "run_ok_int_scores"
    _build_complete_run(run_ok, run_id="run-int-ok", eval_scores=(2, 1))
    st_ok = load_run_state(run_ok, verify_artifacts=True)
    assert st_ok.run_status == RunStatus.COMPLETED
    assert verify_exportable_run(run_dir=run_ok, manifest=st_ok.manifest, export_format="json")["run_status"] == RunStatus.COMPLETED

    # 2. current.json header contradictions (version=1.0, revision=True, revision=1.0, run_status mismatch)
    ptr_orig = json.loads((run_ok / "current.json").read_text(encoding="utf-8"))
    for bad_ptr_patch in (
        {"version": 1.0},
        {"revision": True},
        {"revision": 1.0},
        {"run_status": "STOPPED"},
    ):
        bad_ptr = dict(ptr_orig, **bad_ptr_patch)
        (run_ok / "current.json").write_text(json.dumps(bad_ptr), encoding="utf-8")
        with pytest.raises(HallucinationLabError) as ei_p:
            load_run_state(run_ok, verify_artifacts=False)
        assert ei_p.value.diagnostic.code == ErrorCode.INTEGRITY
    (run_ok / "current.json").write_text(json.dumps(ptr_orig), encoding="utf-8")

    # 3. Manifest resumable="false" & scalar type violations
    man_ok = copy.deepcopy(dict(st_ok.manifest))
    for bad_man_patch in (
        {"resumable": "false"},
        {"resumable": 1},
        {"resumable": None},
        {"elapsed_seconds": True},
        {"elapsed_seconds": "1.0"},
        {"non_resumable_reasons": [123]},
    ):
        m_bad = dict(man_ok, **bad_man_patch)
        with pytest.raises(HallucinationLabError) as ei_m:
            validate_committed_manifest_semantics(m_bad)
        assert ei_m.value.diagnostic.code == ErrorCode.INTEGRITY

    # 4. Tampered artifacts.commits[0] eval_score or seq_digest (re-signed manifest, disk commit intact)
    for commit_patch in (
        {"eval_score": 999.0},
        {"seq_digest": "0" * 64},
    ):
        run_ci = tmp_path / f"run_ci_{next(iter(commit_patch.keys()))}"
        _build_complete_run(run_ci, run_id="run-ci")
        ptr_ci = json.loads((run_ci / "current.json").read_text(encoding="utf-8"))
        man_ci = json.loads((run_ci / ptr_ci["manifest_relpath"]).read_text(encoding="utf-8"))
        man_ci["artifacts"]["commits"][0].update(commit_patch)
        _resign_manifest_and_pointer(run_ci, man_ci)

        with pytest.raises(HallucinationLabError) as ei_sci:
            load_run_state(run_ci, verify_artifacts=True)
        assert ei_sci.value.diagnostic.code == ErrorCode.INTEGRITY
        with pytest.raises(HallucinationLabError) as ei_rci:
            verify_exportable_run(run_dir=run_ci, manifest=man_ci, export_format="json")
        assert ei_rci.value.diagnostic.code == ErrorCode.INTEGRITY

    # 5. control_requests terminal consistency
    snap_id = man_ok["artifacts"]["snapshots"][0]["snapshot_id"]
    # Legal cases: COMPLETED with DONE checkpoint + REJECTED stop; STOPPED with DONE stop + REJECTED checkpoint
    m_comp_ctrl_ok = copy.deepcopy(man_ok)
    m_comp_ctrl_ok["control_requests"] = [
        {"version": 1, "request_id": "cp1", "kind": "checkpoint", "status": "DONE", "snapshot_id": snap_id, "manifest_revision": 1},
        {"version": 1, "request_id": "st1", "kind": "stop", "status": "REJECTED", "manifest_revision": 1},
    ]
    assert validate_committed_manifest_semantics(m_comp_ctrl_ok) == RunStatus.COMPLETED

    # Illegal: COMPLETED with stop=DONE; COMPLETED with unsettled ACCEPTED; STOPPED with unsettled ACCEPTED; DONE cp missing snapshot
    for bad_ctrl_list in (
        [{"version": 1, "request_id": "st1", "kind": "stop", "status": "DONE", "manifest_revision": 1}],
        [{"version": 1, "request_id": "st1", "kind": "stop", "status": "ACCEPTED"}],
        [{"version": 1, "request_id": "cp1", "kind": "checkpoint", "status": "DONE", "snapshot_id": "missing_snap"}],
        [{"version": 1.0, "request_id": "st1", "kind": "stop", "status": "REJECTED"}],
        [{"version": 1, "request_id": "st1", "kind": "stop", "status": "REJECTED", "manifest_revision": 1.0}],
    ):
        m_bad_ctrl = copy.deepcopy(man_ok)
        m_bad_ctrl["control_requests"] = bad_ctrl_list
        with pytest.raises(HallucinationLabError) as ei_bc:
            validate_committed_manifest_semantics(m_bad_ctrl)
        assert ei_bc.value.diagnostic.code == ErrorCode.INTEGRITY

    # 6. Compatibility scalar strict typing & unchanged canonical_typed_json_equal global semantics
    assert canonical_typed_json_equal(1, 1.0) is True
    assert canonical_typed_json_equal(True, 1) is False
    compat_ok = _make_valid_compat()
    validate_compatibility_scalars_strict(compat_ok)
    for bad_compat_patch in (
        {"schema_version": 1.0},
        {"schema_version": True},
        {"total_steps": 3.0},
        {"root_seed": 42.0},
        {"eval_seed": True},
        {"environment": dict(compat_ok["environment"], jax_enable_x64=0)},
    ):
        c_bad = dict(compat_ok, **bad_compat_patch)
        with pytest.raises(HallucinationLabError) as ei_cm:
            validate_compatibility_scalars_strict(c_bad)
        assert ei_cm.value.diagnostic.code == ErrorCode.INTEGRITY

    # 7. valid_scope: non-allowlist (custom strings accepted) + explicit production contradictions rejected
    for custom_scope in ("completed", "stopped", "custom_lab_scope_v1", "experiment_alpha"):
        m_custom = copy.deepcopy(man_ok)
        m_custom["final_result"]["valid_scope"] = custom_scope
        m_custom["best_result"]["valid_scope"] = custom_scope
        assert validate_committed_manifest_semantics(m_custom) == RunStatus.COMPLETED

    # Contradictions on COMPLETED
    for bad_f_scope, bad_b_scope in (
        ("stopped_early_partial_trajectory[0..1]", "stopped_early_partial_trajectory[0..1]"),
        ("completed_full_trajectory[0..99]", "completed_full_trajectory[0..99]"),
        ("incomplete_unconfirmed", "incomplete_unconfirmed"),
        ("stopped_early_incomplete_evals", "stopped_early_incomplete_evals"),
        ("completed_full_trajectory[0..1]", "stopped_early_partial_trajectory[0..1]"),
    ):
        m_vs = copy.deepcopy(man_ok)
        m_vs["final_result"]["valid_scope"] = bad_f_scope
        m_vs["best_result"]["valid_scope"] = bad_b_scope
        with pytest.raises(HallucinationLabError) as ei_vs:
            validate_committed_manifest_semantics(m_vs)
        assert ei_vs.value.diagnostic.code == ErrorCode.INTEGRITY

    # Contradiction on STOPPED: claiming completed_full_trajectory[0..1]
    run_stop_ok = tmp_path / "run_stop_ok"
    _build_complete_run(run_stop_ok, run_id="run-stop-ok", final_status=RunStatus.STOPPED)
    st_stop = load_run_state(run_stop_ok, verify_artifacts=True)
    m_stop_bad = copy.deepcopy(dict(st_stop.manifest))
    m_stop_bad["final_result"]["valid_scope"] = "completed_full_trajectory[0..1]"
    with pytest.raises(HallucinationLabError) as ei_sb:
        validate_committed_manifest_semantics(m_stop_bad)
    assert ei_sb.value.diagnostic.code == ErrorCode.INTEGRITY

    # 8. Snapshot float version / commit_seq / step_index rejected even with valid recomputed integrity_digest
    run_snap_f = tmp_path / "run_snap_float"
    _build_complete_run(run_snap_f, run_id="run-snap-float")
    ptr_sf = json.loads((run_snap_f / "current.json").read_text(encoding="utf-8"))
    man_sf = json.loads((run_snap_f / ptr_sf["manifest_relpath"]).read_text(encoding="utf-8"))
    snap_rel_sf = man_sf["artifacts"]["snapshots"][0]["manifest_relpath"]
    sdoc_sf = json.loads((run_snap_f / snap_rel_sf).read_text(encoding="utf-8"))
    sdoc_sf["version"] = 1.0
    sbody_sf = {k: v for k, v in sdoc_sf.items() if k != "integrity_digest"}
    sdoc_sf["integrity_digest"] = sha256_canonical_json(sbody_sf)
    sbytes_sf = json.dumps(sdoc_sf, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    (run_snap_f / snap_rel_sf).write_bytes(sbytes_sf)
    man_sf["artifacts"]["snapshots"][0]["integrity_digest"] = sdoc_sf["integrity_digest"]
    man_sf["artifacts"]["snapshots"][0]["manifest_sha256"] = hashlib.sha256(sbytes_sf).hexdigest()
    _resign_manifest_and_pointer(run_snap_f, man_sf)
    with pytest.raises(HallucinationLabError) as ei_sf:
        load_run_state(run_snap_f, verify_artifacts=True)
    assert ei_sf.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# A4. Pre-Publish On-Disk Verification Gates
# ---------------------------------------------------------------------------

def test_v9_a4_prepublish_terminal_and_snapshot_disk_gates_astra3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proto = _make_eval_protocol()

    # 1. Missing commit file before COMPLETED publish -> rejected INTEGRITY; NO false COMPLETED revision/current.json
    d_comp = tmp_path / "prepub_missing_commit_completed"
    st = JobStore.create_exclusive(d_comp, run_id="run-prepub-comp")
    try:
        cfg_dig, prob_dig = _write_valid_static_configs(st, proto, total_steps=1)
        c0, c1 = _make_candidate("AC"), _make_candidate("AD")
        ev0 = CandidateEval(
            commit_seq=0, source_step=0, candidate=c0, eval_score=2.0, eval_terms={"loss": 2.0},
            eval_direction="minimize", eval_protocol_digest=proto.eval_protocol_digest,
            topology_digests={"s0": "t" * 64}, atom_map_digests={"s0": "m" * 64}, identity_digests={"s0": "0" * 64},
            distogram_refs={}, cache_hit=False,
        )
        ev1 = CandidateEval(
            commit_seq=1, source_step=1, candidate=c1, eval_score=1.0, eval_terms={"loss": 1.0},
            eval_direction="minimize", eval_protocol_digest=proto.eval_protocol_digest,
            topology_digests={"s0": "t" * 64}, atom_map_digests={"s0": "m" * 64}, identity_digests={"s0": "1" * 64},
            distogram_refs={}, cache_hit=False,
        )
        st.write_commit(ev0, distogram_file_refs={})
        st.publish_revision(
            run_status=RunStatus.RUNNING, config_digest=cfg_dig, input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v9_unit"}, resumable=True,
            non_resumable_reasons=(), latest_commit_seq=0, num_commits=1, num_opt_steps=0,
            exportable=False, control_requests=[], planned_total_steps=1,
        )
        st.write_opt_step(0, _make_opt_step(0, opt_loss=1.0))
        st.write_commit(ev1, distogram_file_refs={})

        # Delete commit_000000.json on disk BEFORE snapshot or COMPLETED publish!
        (d_comp / "commits" / "commit_000000.json").unlink()

        # 1a. write_snapshot MUST fail INTEGRITY without creating snapshot.json or registering snapshot!
        from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

        sched_host1, rng_host1 = make_valid_snapshot_schedule_and_rng(step_index=1, total_steps=1, root_seed=7)
        hd1 = _make_hard_decision(
            c1,
            step_index=1,
            schedule_digest=sched_host1["schedule_digest"],
            rng_key_digest=rng_host1["rep_key_digest"],
        )
        with pytest.raises(HallucinationLabError) as ei_snap:
            st.write_snapshot(
                commit_seq=1, step_index=1,
                design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
                optimizer_state_host={"step": 1}, schedule_state_host=sched_host1,
                schedule_extra_arrays=None, rng_state=rng_host1, hard_decision=hd1,
                parent_history_dicts=[candidate_eval_to_dict(ev0), candidate_eval_to_dict(ev1)],
                final_eval_dict=candidate_eval_to_dict(ev1), best_eval_dict=candidate_eval_to_dict(ev1),
                compatibility={"extensions": {}}, eval_protocol_digest=proto.eval_protocol_digest,
                alphabet_digest=AF3_ALPHABET_DIGEST, precision_policy_digest=proto.precision_policy.policy_digest,
            )
        assert ei_snap.value.diagnostic.code == ErrorCode.INTEGRITY
        assert st.snapshots == ()
        assert not (d_comp / "snapshots" / "snap_000001" / "snapshot.json").exists()

        # 1b. publish_revision(COMPLETED) MUST fail INTEGRITY; current.json stays at rev 1 RUNNING!
        f_res = result_to_dict(Result(
            result_id="rf1", role="final", commit_seq=1, candidate_eval=ev1,
            comparability_scope=proto.comparability_scope, available=True,
            valid_scope="completed_full_trajectory[0..1]",
        ))
        b_res = result_to_dict(Result(
            result_id="rb1", role="best", commit_seq=1, candidate_eval=ev1,
            comparability_scope=proto.comparability_scope, available=True,
            valid_scope="completed_full_trajectory[0..1]",
        ))
        with pytest.raises(HallucinationLabError) as ei_pub:
            st.publish_revision(
                run_status=RunStatus.COMPLETED, config_digest=cfg_dig, input_digest=prob_dig,
                eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v9_unit"}, resumable=True,
                non_resumable_reasons=(), latest_commit_seq=1, num_commits=2, num_opt_steps=1,
                final_result=f_res, best_result=b_res, stopped_early=False, exportable=True,
                control_requests=[], planned_total_steps=1,
            )
        assert ei_pub.value.diagnostic.code == ErrorCode.INTEGRITY
        ptr_after = json.loads((d_comp / "current.json").read_text(encoding="utf-8"))
        assert ptr_after["revision"] == 1 and ptr_after["run_status"] == "RUNNING"
        assert not (d_comp / "revisions" / "manifest_r000002.json").exists()

        # 1c. publish_revision(STOPPED, exportable=True) MUST also fail INTEGRITY with no false exportable STOPPED!
        f_stop = dict(f_res, valid_scope="stopped_early_partial_trajectory[0..1]")
        b_stop = dict(b_res, valid_scope="stopped_early_partial_trajectory[0..1]")
        with pytest.raises(HallucinationLabError) as ei_stop_pub:
            st.publish_revision(
                run_status=RunStatus.STOPPED, config_digest=cfg_dig, input_digest=prob_dig,
                eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v9_unit"}, resumable=True,
                non_resumable_reasons=(), latest_commit_seq=1, num_commits=2, num_opt_steps=1,
                final_result=f_stop, best_result=b_stop, stopped_early=True, stop_reason="stop_requested",
                exportable=True, control_requests=[], planned_total_steps=1,
            )
        assert ei_stop_pub.value.diagnostic.code == ErrorCode.INTEGRITY
        assert not (d_comp / "revisions" / "manifest_r000002.json").exists()

        # 1d. Honest broken-disk failure: deleting static config prevents even FAILED publish (no weakening!)
        (d_comp / "config" / "eval_protocol.json").unlink()
        with pytest.raises(HallucinationLabError) as ei_fail_broken:
            st.publish_revision(
                run_status=RunStatus.FAILED, config_digest=cfg_dig, input_digest=prob_dig,
                eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v9_unit"}, resumable=True,
                non_resumable_reasons=(), latest_commit_seq=0, num_commits=1, num_opt_steps=0,
                final_result=None, best_result=None, stopped_early=False, exportable=False,
                diagnostic=Diagnostic(
                    code=ErrorCode.INTEGRITY, phase="storage.publish", field="commits/commit_000000.json",
                    impact="Missing commit.", message="Missing commit.",
                ),
                control_requests=[], planned_total_steps=1,
            )
        assert ei_fail_broken.value.diagnostic.code == ErrorCode.INTEGRITY
    finally:
        st.close()

    # 2. Verify RUNNING does NOT call verify_manifest_artifacts, while COMPLETED calls it exactly ONCE!
    call_count = 0
    orig_verify = storage.verify_manifest_artifacts

    def _spy_verify(*args: Any, **kwargs: Any) -> dict[str, str]:
        nonlocal call_count
        call_count += 1
        return orig_verify(*args, **kwargs)

    monkeypatch.setattr(storage, "verify_manifest_artifacts", _spy_verify)
    d_spy = tmp_path / "prepub_spy"
    st_spy = JobStore.create_exclusive(d_spy, run_id="run-spy")
    try:
        cfg_dig, prob_dig = _write_valid_static_configs(st_spy, proto, total_steps=0)
        c0 = _make_candidate("AC")
        ev0 = CandidateEval(
            commit_seq=0, source_step=0, candidate=c0, eval_score=1.0, eval_terms={"loss": 1.0},
            eval_direction="minimize", eval_protocol_digest=proto.eval_protocol_digest,
            topology_digests={"s0": "t" * 64}, atom_map_digests={"s0": "m" * 64}, identity_digests={"s0": "0" * 64},
            distogram_refs={}, cache_hit=False,
        )
        st_spy.write_commit(ev0, distogram_file_refs={})
        st_spy.publish_revision(
            run_status=RunStatus.RUNNING, config_digest=cfg_dig, input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v9_unit"}, resumable=True,
            non_resumable_reasons=(), latest_commit_seq=0, num_commits=1, num_opt_steps=0,
            exportable=False, control_requests=[], planned_total_steps=0,
        )
        assert call_count == 0

        # Valid snapshot confirm & idempotent reuse rejects tampered internal file!
        from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

        sched_host0, rng_host0 = make_valid_snapshot_schedule_and_rng(step_index=0, total_steps=0, root_seed=7)
        hd0 = _make_hard_decision(
            c0,
            step_index=0,
            schedule_digest=sched_host0["schedule_digest"],
            rng_key_digest=rng_host0["rep_key_digest"],
        )
        snap_kw: dict[str, Any] = dict(
            commit_seq=0, step_index=0,
            design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
            optimizer_state_host={"step": 0}, schedule_state_host=sched_host0,
            schedule_extra_arrays=None, rng_state=rng_host0, hard_decision=hd0,
            parent_history_dicts=[candidate_eval_to_dict(ev0)],
            final_eval_dict=candidate_eval_to_dict(ev0), best_eval_dict=candidate_eval_to_dict(ev0),
            compatibility={"extensions": {}}, eval_protocol_digest=proto.eval_protocol_digest,
            alphabet_digest=AF3_ALPHABET_DIGEST, precision_policy_digest=proto.precision_policy.policy_digest,
        )
        snap0 = st_spy.write_snapshot(**snap_kw)
        assert len(st_spy.snapshots) == 1
        # Corrupt design_vars.npz then try idempotent reuse -> MUST reject INTEGRITY!
        dv_path = d_spy / snap0["state_ref"] / "design_vars.npz"
        orig_dv = dv_path.read_bytes()
        dv_path.write_bytes(b"corrupted")
        with pytest.raises(HallucinationLabError) as ei_reuse:
            st_spy.write_snapshot(**snap_kw)
        assert ei_reuse.value.diagnostic.code == ErrorCode.INTEGRITY
        dv_path.write_bytes(orig_dv)

        f0 = result_to_dict(Result(
            result_id="rf0", role="final", commit_seq=0, candidate_eval=ev0,
            comparability_scope=proto.comparability_scope, available=True,
            valid_scope="completed_full_trajectory[0..0]",
        ))
        b0 = result_to_dict(Result(
            result_id="rb0", role="best", commit_seq=0, candidate_eval=ev0,
            comparability_scope=proto.comparability_scope, available=True,
            valid_scope="completed_full_trajectory[0..0]",
        ))
        st_spy.publish_revision(
            run_status=RunStatus.COMPLETED, config_digest=cfg_dig, input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest, provenance={"source": "v9_unit"}, resumable=True,
            non_resumable_reasons=(), latest_commit_seq=0, num_commits=1, num_opt_steps=0,
            final_result=f0, best_result=b0, stopped_early=False, exportable=True,
            control_requests=[], planned_total_steps=0,
        )
        assert call_count == 1
    finally:
        st_spy.close()


# ---------------------------------------------------------------------------
# A5. Clean-Process M1 §1 DAG & Zero Eager Scientific Imports
# ---------------------------------------------------------------------------

def test_v9_dag_and_zero_eager_scientific_imports() -> None:
    src_root = Path(contracts.__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, hallucination_lab.contracts, hallucination_lab.storage, hallucination_lab.reports; "
                "heavy = [m for m in ('numpy','jax','jaxlib','ml_dtypes','alphafold3','scipy') if m in sys.modules]; "
                "assert not heavy, f'Eager heavy imports: {heavy}'; print('OK')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK"
