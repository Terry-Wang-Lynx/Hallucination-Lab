"""M4 v10 unit tests for contracts.py, storage.py, and reports.py.

Covers:
- #1 ParameterSpec.default deep immutability / isolation & shared thaw_json_value helper
- Shared validate_path_value OS-path legality helper (no arbitrary char blacklists)
- storage.resolve_snapshot_location structured NUL/encoding snapshot_id handling
- #5 DONE checkpoint <-> snapshot real commit_seq consistency across:
  validate_committed_manifest_semantics, validate_confirmed_snapshot_index,
  validate_done_checkpoint_snapshot_binding, _validate_control_request_entry,
  JobStore.publish_revision, load_run_state, and reports.verify_exportable_run
- Compatibility boundaries: historical snapshots under later commits, reused snapshots,
  optional absent/None commit_seq, pending ACCEPTED, REJECTED/FAILED, zero-commit manifests,
  untouched Request error-carrier constructor, and zero eager scientific imports.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from hallucination_lab.config import CONFIG_SCHEMA
from hallucination_lab.contracts import (
    CandidateEval,
    DiscreteCandidate,
    DistogramOutput,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    HardDecision,
    ParameterSpec,
    PrecisionPolicy,
    Request,
    RequestStatus,
    Result,
    RunStatus,
    SCHEMA_VERSION,
    _thaw_json_contracts,
    freeze_json_value,
    sha256_canonical_json,
    thaw_json_value,
    validate_committed_manifest_semantics,
    validate_confirmed_snapshot_index,
    validate_done_checkpoint_snapshot_binding,
    validate_path_value,
)
from hallucination_lab.reports import verify_exportable_run
from hallucination_lab.storage import (
    JobStore,
    _validate_control_request_entry,
    candidate_eval_to_dict,
    eval_protocol_to_dict,
    load_run_state,
    resolve_snapshot_location,
    result_to_dict,
)


AA_ALPHABET_AF3: tuple[str, ...] = (
    "A", "R", "N", "D", "C", "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V",
)
AF3_ALPHABET_DIGEST: str = sha256_canonical_json(list(AA_ALPHABET_AF3))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_eval_protocol() -> EvalProtocol:
    return EvalProtocol(
        atomic_feature_mode="fixed_x",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=PrecisionPolicy.native_af3(),
        loss_id="v10_test_loss",
        loss_version="1.0.0",
        loss_params={"weight": 1.0},
        comparability_scope="v10_unit_scope",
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
    step_index: int,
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


def _make_opt_step(source_step: int, *, opt_loss: float) -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "source_step": source_step,
        "commit_seq": source_step + 1,
        "opt_loss": opt_loss,
        "opt_terms": {"loss": opt_loss},
        "phase_id": "p0",
        "seq_rep_mode": "soft",
        "atomic_feature_mode": "fixed_x",
        "recycle_count": 0,
        "grad_record": None,
    }


def _write_valid_static_configs(
    store: JobStore,
    proto: EvalProtocol,
    *,
    total_steps: int,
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
    eff: dict[str, Any] = {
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
    cfg_dig = sha256_canonical_json(eff)
    prob_dig = "a" * 64
    prob_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "aa_alphabet": list(AA_ALPHABET_AF3),
        "root_seed": 7,
        "init_mode": "random",
        "design_vars": {"v0": 2},
        "states": [{"state_id": "s0"}],
        "problem_digest": prob_dig,
    }
    sched_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        **sched_cfg,
        "planned_total_steps": total_steps,
        "schedule_spec_digest": sha256_canonical_json(sched_cfg),
    }
    store.write_static_json(
        "config/resolved_config.json",
        {"version": SCHEMA_VERSION, "raw": {}, "effective": eff, "sources": {}, "config_digest": cfg_dig},
    )
    store.write_static_json("config/problem_spec.json", prob_doc)
    store.write_static_json("config/schedule_spec.json", sched_doc)
    store.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))
    return cfg_dig, prob_dig


def _resign_manifest_and_pointer(run_dir: Path, manifest: dict[str, Any]) -> None:
    ptr_path = run_dir / "current.json"
    ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
    man_path = run_dir / ptr["manifest_relpath"]
    raw_bytes = (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    man_path.write_bytes(raw_bytes)
    ptr["manifest_sha256"] = _sha256_bytes(raw_bytes)
    ptr["run_status"] = manifest["run_status"]
    ptr["revision"] = manifest["revision"]
    ptr_path.write_bytes(
        (json.dumps(ptr, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    )


def _stage_commits_and_snapshots(
    store: JobStore,
    proto: EvalProtocol,
    *,
    total_steps: int,
    snapshot_at_commits: tuple[int, ...] = (0,),
    eval_scores: tuple[float, ...] = (3.0, 2.0, 1.0),
) -> tuple[str, str, list[CandidateEval], list[dict[str, dict[str, Any]]], dict[int, dict[str, Any]]]:
    cfg_dig, prob_dig = _write_valid_static_configs(store, proto, total_steps=total_steps)
    seqs = ("AC", "AD", "AE", "AF")
    evals: list[CandidateEval] = []
    drefs_list: list[dict[str, dict[str, Any]]] = []
    snaps_by_commit: dict[int, dict[str, Any]] = {}
    for idx in range(total_steps + 1):
        cand = _make_candidate(seqs[idx % len(seqs)])
        score = eval_scores[idx] if idx < len(eval_scores) else 1.0
        dist_out = DistogramOutput(
            logits=np.zeros((2, 2, 64), dtype=np.float32),
            probs=np.full((2, 2, 64), 1.0 / 64.0, dtype=np.float32),
            bin_edges=np.linspace(2.0, 22.0, 63, dtype=np.float32),
            contact_probs=np.zeros((2, 2), dtype=np.float32),
            pair_valid_mask=np.ones((2, 2), dtype=bool),
            topology_digest="t" * 64,
            atom_map_digest="m" * 64,
            identity_digest=f"{idx:064x}",
        )
        ref = store.save_distogram_artifact(
            "s0", dist_out, seq_digest=cand.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
        )
        drefs = {"s0": ref}
        ev = CandidateEval(
            commit_seq=idx,
            source_step=idx,
            candidate=cand,
            eval_score=score,
            eval_terms={"loss": score},
            eval_direction="minimize",
            eval_protocol_digest=proto.eval_protocol_digest,
            topology_digests={"s0": "t" * 64},
            atom_map_digests={"s0": "m" * 64},
            identity_digests={"s0": f"{idx:064x}"},
            distogram_refs=drefs,
            cache_hit=False,
        )
        store.write_commit(ev, distogram_file_refs=drefs)
        if idx > 0:
            store.write_opt_step(idx - 1, _make_opt_step(idx - 1, opt_loss=score))
        evals.append(ev)
        drefs_list.append(drefs)
        if idx in snapshot_at_commits:
            from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

            sched_host, rng_host = make_valid_snapshot_schedule_and_rng(
                step_index=idx, total_steps=total_steps, root_seed=7
            )
            hd = _make_hard_decision(
                cand,
                step_index=idx,
                schedule_digest=sched_host["schedule_digest"],
                rng_key_digest=rng_host["rep_key_digest"],
            )
            ph = [candidate_eval_to_dict(e, distogram_file_refs=dr) for e, dr in zip(evals, drefs_list)]
            best_i = min(range(len(evals)), key=lambda i: float(evals[i].eval_score))
            snaps_by_commit[idx] = store.write_snapshot(
                commit_seq=idx,
                step_index=idx,
                design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
                optimizer_state_host={"step": idx},
                schedule_state_host=sched_host,
                schedule_extra_arrays=None,
                rng_state=rng_host,
                hard_decision=hd,
                parent_history_dicts=ph,
                final_eval_dict=ph[-1],
                best_eval_dict=ph[best_i],
                compatibility={"extensions": {}},
                eval_protocol_digest=proto.eval_protocol_digest,
                alphabet_digest=AF3_ALPHABET_DIGEST,
                precision_policy_digest=proto.precision_policy.policy_digest,
            )
    return cfg_dig, prob_dig, evals, drefs_list, snaps_by_commit


# ---------------------------------------------------------------------------
# 1. Zero eager scientific imports (M1 §1 / M1-core-contracts §1)
# ---------------------------------------------------------------------------

def test_v10_contracts_storage_reports_zero_eager_heavy_imports() -> None:
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    code = (
        "import sys; "
        "import hallucination_lab.contracts, hallucination_lab.storage, hallucination_lab.reports; "
        "heavy = [m for m in ('jax','jaxlib','numpy','scipy','alphafold3','haiku','optax','ml_dtypes') if m in sys.modules]; "
        "assert not heavy, f'heavy modules imported: {heavy}'"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run([sys.executable, "-P", "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. #1 ParameterSpec deep freeze, thaw_json_value, and untouched Request
# ---------------------------------------------------------------------------

def test_v10_parameter_spec_deep_freeze_and_thaw_isolation() -> None:
    # Legal JSON default types preserved & deeply frozen
    for val in (None, True, False, 0, 42, -3.5, "auto"):
        ps = ParameterSpec(path="demo.scalar", type_name="scalar", default=val)
        assert ps.default == val
        assert type(ps.default) is type(val)

    raw_nested = {"a": [1, {"b": [2, 3]}], "empty": {}}
    ps_nested = ParameterSpec(path="demo.nested", type_name="table", default=raw_nested)
    # Caller mutation after construction does not alias into ParameterSpec
    raw_nested["a"][1]["b"].append(99)
    raw_nested["empty"]["leak"] = 1
    assert isinstance(ps_nested.default, MappingProxyType)
    assert isinstance(ps_nested.default["a"], tuple)
    assert isinstance(ps_nested.default["a"][1], MappingProxyType)
    assert ps_nested.default["a"][1]["b"] == (2, 3)
    assert dict(ps_nested.default["empty"]) == {}

    with pytest.raises(TypeError):
        ps_nested.default["new"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        ps_nested.default["empty"]["new"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        ps_nested.default["a"][1]["b"] = (9,)  # type: ignore[index]

    # Already-wrapped shallow MappingProxyType containing mutable list is deep-frozen
    inner_list = [1, 2]
    ps_proxy = ParameterSpec(path="demo.proxy", type_name="table", default=MappingProxyType({"k": inner_list}))
    inner_list.append(3)
    assert ps_proxy.default["k"] == (1, 2)

    # thaw_json_value produces independent mutable dict/list copies
    c1 = thaw_json_value(ps_nested.default)
    c2 = thaw_json_value(ps_nested.default)
    assert c1 == {"a": [1, {"b": [2, 3]}], "empty": {}}
    assert isinstance(c1, dict) and isinstance(c1["a"], list) and isinstance(c1["a"][1], dict)
    assert c1 is not c2 and c1["a"] is not c2["a"] and c1["a"][1] is not c2["a"][1]
    c1["a"][1]["b"].append(123)
    assert c2["a"][1]["b"] == [2, 3]
    assert ps_nested.default["a"][1]["b"] == (2, 3)
    assert _thaw_json_contracts(ps_nested.default) == c2

    # Non-JSON / non-finite / cyclic / non-str-key defaults rejected cleanly
    with pytest.raises(ValueError):
        ParameterSpec(path="demo.nan", type_name="float", default=float("nan"))
    with pytest.raises(ValueError):
        ParameterSpec(path="demo.inf", type_name="float", default=float("inf"))
    cyc: dict[str, Any] = {}
    cyc["self"] = cyc
    with pytest.raises(ValueError):
        ParameterSpec(path="demo.cyc", type_name="table", default=cyc)
    with pytest.raises(ValueError):
        thaw_json_value(cyc)
    with pytest.raises(TypeError):
        ParameterSpec(path="demo.intkey", type_name="table", default={1: "a"})
    with pytest.raises(TypeError):
        ParameterSpec(path="demo.set", type_name="table", default={1, 2})
    with pytest.raises(TypeError):
        thaw_json_value(object())

    # Every CONFIG_SCHEMA default is deeply immutable in-place
    for spath, spec in CONFIG_SCHEMA.items():
        if isinstance(spec.default, MappingProxyType):
            with pytest.raises(TypeError):
                spec.default["__mut__"] = 1  # type: ignore[index]
        else:
            assert not isinstance(spec.default, (dict, list)), f"{spath} leaked mutable default"
        assert thaw_json_value(spec.default) == thaw_json_value(freeze_json_value(spec.default))

    # Request error carrier remains untightened
    bad_req = Request(operation="status", inputs={"run_dir": 42}, config=None, overrides=None)  # type: ignore[arg-type]
    assert bad_req.inputs == {"run_dir": 42}
    assert bad_req.config is None
    assert bad_req.overrides is None


# ---------------------------------------------------------------------------
# 3. Shared validate_path_value & storage.resolve_snapshot_location NUL guard
# ---------------------------------------------------------------------------

def test_v10_validate_path_value_and_resolve_snapshot_location_nul(tmp_path: Path) -> None:
    class _GoodPathLike:
        def __init__(self, s: str) -> None:
            self._s = s

        def __fspath__(self) -> str:
            return self._s

    class _BytesPathLike:
        def __fspath__(self) -> bytes:
            return b"/tmp/bytes"

    class _RaisingPathLike:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def __fspath__(self) -> str:
            raise self._exc

    # Legal OS paths (str, PathLike, Unicode, spaces, punctuation, surrogateescape)
    assert validate_path_value("rel/dir with spaces/文件!@#$.toml") == ("rel/dir with spaces/文件!@#$.toml", None)
    assert validate_path_value(Path("/tmp/a b/c.cif")) == ("/tmp/a b/c.cif", None)
    assert validate_path_value(_GoodPathLike("custom/path")) == ("custom/path", None)
    assert validate_path_value("\udc80/surrogateescape_ok") == ("\udc80/surrogateescape_ok", None)

    # Type errors
    for bad_t in (None, 42, True, False, b"abc", ["a"], _BytesPathLike(), _RaisingPathLike(TypeError("bad")), _RaisingPathLike(ValueError("bad"))):
        assert validate_path_value(bad_t) == (None, "type")

    # Empty errors
    for bad_e in ("", "   \t\n", _GoodPathLike("   ")):
        assert validate_path_value(bad_e) == (None, "empty")

    # NUL errors
    for bad_n in ("\x00", "bad\x00path", " \x00 ", Path("a\x00b"), _GoodPathLike("x\x00y")):
        assert validate_path_value(bad_n) == (None, "nul")

    # Encoding errors (lone high surrogate / PathLike raising UnicodeEncodeError)
    for bad_enc in ("\ud800", "a\ud800b", _RaisingPathLike(UnicodeEncodeError("utf-8", "", 0, 1, "bad"))):
        assert validate_path_value(bad_enc) == (None, "encoding")

    # storage.resolve_snapshot_location: NUL / invalid encoding snapshot_id -> structured INTEGRITY(field=snapshot_id)
    for bad_sid in ("snap\x0000", "\x00", "snap\ud800", "  ", "../escape", "a/b", "a\\b"):
        with pytest.raises(HallucinationLabError) as ei:
            resolve_snapshot_location(run_dir=tmp_path, snapshot_id=bad_sid)
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei.value.diagnostic.field == "snapshot_id"
        assert ei.value.diagnostic.phase == "storage.resume"

    # Valid non-ASCII/space snapshot_id is NOT blocked by arbitrary blacklists -> reaches normal missing READ
    with pytest.raises(HallucinationLabError) as ei_ok_fmt:
        resolve_snapshot_location(run_dir=tmp_path, snapshot_id="snap 中文 01")
    assert ei_ok_fmt.value.diagnostic.code == ErrorCode.READ
    assert ei_ok_fmt.value.diagnostic.field == "snapshot_id"


# ---------------------------------------------------------------------------
# 4. #5 DONE checkpoint <-> snapshot real commit_seq consistency & boundaries
# ---------------------------------------------------------------------------

def test_v10_done_checkpoint_snapshot_commit_seq_consistency_all_gates(tmp_path: Path) -> None:
    proto = _make_eval_protocol()

    # A. Reject contradictory DONE checkpoint (snapshot s0@commit 0, cp.commit_seq=1) on publish_revision
    run_bad_pub = tmp_path / "run_bad_publish"
    store = JobStore.create_exclusive(run_bad_pub, run_id="run-v10-badpub")
    try:
        cfg_dig, prob_dig, evals, drefs_list, snaps = _stage_commits_and_snapshots(
            store, proto, total_steps=1, snapshot_at_commits=(0,), eval_scores=(2.0, 1.0)
        )
        snap0 = snaps[0]
        final_res = result_to_dict(
            Result(result_id="rf", role="final", commit_seq=1, candidate_eval=evals[1], comparability_scope=proto.comparability_scope, available=True, valid_scope="completed_full_trajectory[0..1]"),
            distogram_file_refs=drefs_list[1],
        )
        best_res = result_to_dict(
            Result(result_id="rb", role="best", commit_seq=1, candidate_eval=evals[1], comparability_scope=proto.comparability_scope, available=True, valid_scope="completed_full_trajectory[0..1]"),
            distogram_file_refs=drefs_list[1],
        )
        bad_done_cp = {
            "version": SCHEMA_VERSION,
            "request_id": "ctl-cp-mismatch",
            "kind": "checkpoint",
            "status": RequestStatus.DONE.value,
            "created_at_utc": "2026-12-13T00:00:00Z",
            "updated_at_utc": "2026-12-13T00:00:01Z",
            "snapshot_id": snap0["snapshot_id"],
            "commit_seq": 1,  # contradicts snap0 commit_seq == 0
        }
        with pytest.raises(HallucinationLabError) as ei_pub:
            store.publish_revision(
                run_status=RunStatus.COMPLETED,
                config_digest=cfg_dig,
                input_digest=prob_dig,
                eval_protocol_digest=proto.eval_protocol_digest,
                provenance={"source": "v10_unit"},
                resumable=True,
                non_resumable_reasons=(),
                parent_ref=None,
                latest_commit_seq=1,
                num_commits=2,
                num_opt_steps=1,
                final_result=final_res,
                best_result=best_res,
                results_status_note=None,
                stopped_early=False,
                stop_reason=None,
                exportable=True,
                elapsed_seconds=0.1,
                diagnostic=None,
                control_requests=[bad_done_cp],
                planned_total_steps=1,
            )
        assert ei_pub.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_pub.value.diagnostic.field == "control_requests.commit_seq"

        # Now publish a VALID historical snapshot DONE checkpoint (snap0@0 under commits 0..1!)
        good_done_cp = dict(bad_done_cp, request_id="ctl-cp-ok", commit_seq=0)
        store.publish_revision(
            run_status=RunStatus.COMPLETED,
            config_digest=cfg_dig,
            input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "v10_unit"},
            resumable=True,
            non_resumable_reasons=(),
            parent_ref=None,
            latest_commit_seq=1,
            num_commits=2,
            num_opt_steps=1,
            final_result=final_res,
            best_result=best_res,
            results_status_note=None,
            stopped_early=False,
            stop_reason=None,
            exportable=True,
            elapsed_seconds=0.1,
            diagnostic=None,
            control_requests=[good_done_cp],
            planned_total_steps=1,
        )
    finally:
        store.close()

    # Valid historical snapshot under later commits passes load_run_state, manifest semantics, and reports
    loaded_ok = load_run_state(run_bad_pub, verify_artifacts=True)
    assert loaded_ok.run_status == RunStatus.COMPLETED
    assert loaded_ok.control_requests[0]["commit_seq"] == 0
    assert validate_committed_manifest_semantics(loaded_ok.manifest, planned_total_steps=1) == RunStatus.COMPLETED
    assert verify_exportable_run(run_dir=run_bad_pub, manifest=loaded_ok.manifest, export_format="json")["run_status"] == RunStatus.COMPLETED

    # Direct shared validator & storage entry validator both reject mismatched DONE checkpoint
    with pytest.raises(HallucinationLabError) as ei_bind:
        validate_done_checkpoint_snapshot_binding(bad_done_cp, confirmed_snap_commit_seq={snap0["snapshot_id"]: 0})
    assert ei_bind.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_bind.value.diagnostic.field == "control_requests.commit_seq"

    with pytest.raises(HallucinationLabError) as ei_entry:
        _validate_control_request_entry(
            bad_done_cp,
            expected_run_id="run-v10-badpub",
            field="ctrl[0]",
            phase="storage.integrity",
            confirmed_snap_commit_seq={snap0["snapshot_id"]: 0},
        )
    assert ei_entry.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_entry.value.diagnostic.field == "ctrl[0].commit_seq"

    # B. Tamper re-signed manifest on disk to commit_seq=1 (for snap0@0) -> rejected by manifest, load_run_state, reports
    tampered_manifest = copy.deepcopy(dict(loaded_ok.manifest))
    tampered_manifest["control_requests"][0]["commit_seq"] = 1
    _resign_manifest_and_pointer(run_bad_pub, tampered_manifest)

    with pytest.raises(HallucinationLabError) as ei_sem:
        validate_committed_manifest_semantics(tampered_manifest, planned_total_steps=1)
    assert ei_sem.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_sem.value.diagnostic.field == "control_requests[0].commit_seq"

    for verify_flag in (False, True):
        with pytest.raises(HallucinationLabError) as ei_ld:
            load_run_state(run_bad_pub, verify_artifacts=verify_flag)
        assert ei_ld.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as ei_rep:
        verify_exportable_run(run_dir=run_bad_pub, manifest=tampered_manifest, export_format="json")
    assert ei_rep.value.diagnostic.code == ErrorCode.INTEGRITY


def test_v10_done_checkpoint_multi_snapshot_reuse_optional_pending_rejected_and_zero_commit(tmp_path: Path) -> None:
    proto = _make_eval_protocol()

    # 1. Multi-commit (0,1,2) with two snapshots (s0@0, s1@1):
    #    - reused snapshot s0@0 by two DONE checkpoints
    #    - historical s1@1 under latest_commit_seq=2
    #    - optional commit_seq omitted AND explicit None both allowed
    #    - REJECTED stop allowed
    run_multi = tmp_path / "run_multi_snaps"
    store = JobStore.create_exclusive(run_multi, run_id="run-v10-multi")
    try:
        cfg_dig, prob_dig, evals, drefs_list, snaps = _stage_commits_and_snapshots(
            store, proto, total_steps=2, snapshot_at_commits=(0, 1), eval_scores=(3.0, 2.0, 1.0)
        )
        s0_id = snaps[0]["snapshot_id"]
        s1_id = snaps[1]["snapshot_id"]
        final_res = result_to_dict(
            Result(result_id="rf", role="final", commit_seq=2, candidate_eval=evals[2], comparability_scope=proto.comparability_scope, available=True, valid_scope="completed_full_trajectory[0..2]"),
            distogram_file_refs=drefs_list[2],
        )
        best_res = result_to_dict(
            Result(result_id="rb", role="best", commit_seq=2, candidate_eval=evals[2], comparability_scope=proto.comparability_scope, available=True, valid_scope="completed_full_trajectory[0..2]"),
            distogram_file_refs=drefs_list[2],
        )
        valid_ctrls = [
            {"version": 1, "request_id": "cp-s0-a", "kind": "checkpoint", "status": "DONE", "created_at_utc": "2026-12-13T00:00:00Z", "updated_at_utc": "2026-12-13T00:00:01Z", "snapshot_id": s0_id, "commit_seq": 0},
            {"version": 1, "request_id": "cp-s0-reuse", "kind": "checkpoint", "status": "DONE", "created_at_utc": "2026-12-13T00:00:01Z", "updated_at_utc": "2026-12-13T00:00:02Z", "snapshot_id": s0_id, "commit_seq": 0},
            {"version": 1, "request_id": "cp-s1-hist", "kind": "checkpoint", "status": "DONE", "created_at_utc": "2026-12-13T00:00:02Z", "updated_at_utc": "2026-12-13T00:00:03Z", "snapshot_id": s1_id, "commit_seq": 1},
            {"version": 1, "request_id": "cp-s0-omitted", "kind": "checkpoint", "status": "DONE", "created_at_utc": "2026-12-13T00:00:03Z", "updated_at_utc": "2026-12-13T00:00:04Z", "snapshot_id": s0_id},
            {"version": 1, "request_id": "cp-s1-null", "kind": "checkpoint", "status": "DONE", "created_at_utc": "2026-12-13T00:00:04Z", "updated_at_utc": "2026-12-13T00:00:05Z", "snapshot_id": s1_id, "commit_seq": None},
            {"version": 1, "request_id": "st-rej", "kind": "stop", "status": "REJECTED", "created_at_utc": "2026-12-13T00:00:05Z", "updated_at_utc": "2026-12-13T00:00:06Z", "reason": "run_completed_before_control"},
        ]
        # First publish RUNNING with pending ACCEPTED checkpoint + committed cp-s0-a
        pending_cp = {"version": 1, "request_id": "cp-pending", "kind": "checkpoint", "status": "ACCEPTED", "created_at_utc": "2026-12-13T00:00:06Z", "updated_at_utc": "2026-12-13T00:00:06Z", "snapshot_id": None, "commit_seq": None}
        store.publish_revision(
            run_status=RunStatus.RUNNING,
            config_digest=cfg_dig,
            input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "v10_unit"},
            resumable=True,
            non_resumable_reasons=(),
            parent_ref=None,
            latest_commit_seq=2,
            num_commits=3,
            num_opt_steps=2,
            final_result=None,
            best_result=None,
            results_status_note=None,
            stopped_early=False,
            stop_reason=None,
            exportable=False,
            elapsed_seconds=0.1,
            diagnostic=None,
            control_requests=[valid_ctrls[0], pending_cp],
            planned_total_steps=2,
        )
        # Mutating already-committed DONE checkpoint commit_seq across revisions MUST be rejected
        mutated_prev = dict(valid_ctrls[0], commit_seq=1)
        with pytest.raises(HallucinationLabError) as ei_mut:
            store.publish_revision(
                run_status=RunStatus.RUNNING,
                config_digest=cfg_dig,
                input_digest=prob_dig,
                eval_protocol_digest=proto.eval_protocol_digest,
                provenance={"source": "v10_unit"},
                resumable=True,
                non_resumable_reasons=(),
                parent_ref=None,
                latest_commit_seq=2,
                num_commits=3,
                num_opt_steps=2,
                final_result=None,
                best_result=None,
                results_status_note=None,
                stopped_early=False,
                stop_reason=None,
                exportable=False,
                elapsed_seconds=0.1,
                diagnostic=None,
                control_requests=[mutated_prev],
                planned_total_steps=2,
            )
        assert ei_mut.value.diagnostic.code == ErrorCode.INTEGRITY

        # Settle pending_cp as REJECTED and publish COMPLETED with all valid control records
        settled_pending = dict(pending_cp, status="REJECTED", reason="run_completed_before_control")
        store.publish_revision(
            run_status=RunStatus.COMPLETED,
            config_digest=cfg_dig,
            input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "v10_unit"},
            resumable=True,
            non_resumable_reasons=(),
            parent_ref=None,
            latest_commit_seq=2,
            num_commits=3,
            num_opt_steps=2,
            final_result=final_res,
            best_result=best_res,
            results_status_note=None,
            stopped_early=False,
            stop_reason=None,
            exportable=True,
            elapsed_seconds=0.2,
            diagnostic=None,
            control_requests=[*valid_ctrls, settled_pending],
            planned_total_steps=2,
        )
    finally:
        store.close()

    loaded_m = load_run_state(run_multi, verify_artifacts=True)
    assert loaded_m.run_status == RunStatus.COMPLETED
    assert verify_exportable_run(run_dir=run_multi, manifest=loaded_m.manifest, export_format="json")["run_status"] == RunStatus.COMPLETED

    # Swapped snapshot/commit_seq (s1@1 with commit_seq=0, s0@0 with commit_seq=2, bool/float commit_seq) -> INTEGRITY
    for bad_cp in (
        {"version": 1, "request_id": "bad1", "kind": "checkpoint", "status": "DONE", "snapshot_id": s1_id, "commit_seq": 0},
        {"version": 1, "request_id": "bad2", "kind": "checkpoint", "status": "DONE", "snapshot_id": s0_id, "commit_seq": 2},
        {"version": 1, "request_id": "bad3", "kind": "checkpoint", "status": "DONE", "snapshot_id": s0_id, "commit_seq": False},
        {"version": 1, "request_id": "bad4", "kind": "checkpoint", "status": "DONE", "snapshot_id": s1_id, "commit_seq": 1.0},
    ):
        m_bad = copy.deepcopy(dict(loaded_m.manifest))
        m_bad["control_requests"] = [bad_cp]
        with pytest.raises(HallucinationLabError) as ei:
            validate_committed_manifest_semantics(m_bad, planned_total_steps=2)
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY

    # 2. Zero-commit RUNNING (pending ACCEPTED) and zero-commit STOPPED (stop=DONE(null), cp=REJECTED) remain valid
    run_zero = tmp_path / "run_zero_commit"
    store_z = JobStore.create_exclusive(run_zero, run_id="run-v10-zero")
    try:
        cfg_z, prob_z = _write_valid_static_configs(store_z, proto, total_steps=1)
        store_z.publish_revision(
            run_status=RunStatus.RUNNING,
            config_digest=cfg_z,
            input_digest=prob_z,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "v10_unit"},
            resumable=True,
            non_resumable_reasons=(),
            parent_ref=None,
            latest_commit_seq=None,
            num_commits=0,
            num_opt_steps=0,
            final_result=None,
            best_result=None,
            results_status_note=None,
            stopped_early=False,
            stop_reason=None,
            exportable=False,
            elapsed_seconds=0.0,
            diagnostic=None,
            control_requests=[
                {"version": 1, "request_id": "cp-z-acc", "kind": "checkpoint", "status": "ACCEPTED", "created_at_utc": "2026-12-13T00:00:00Z", "updated_at_utc": "2026-12-13T00:00:00Z", "snapshot_id": None, "commit_seq": None}
            ],
            planned_total_steps=1,
        )
        assert load_run_state(run_zero, verify_artifacts=True).run_status == RunStatus.RUNNING

        store_z.publish_revision(
            run_status=RunStatus.STOPPED,
            config_digest=cfg_z,
            input_digest=prob_z,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "v10_unit"},
            resumable=True,
            non_resumable_reasons=(),
            parent_ref=None,
            latest_commit_seq=None,
            num_commits=0,
            num_opt_steps=0,
            final_result=None,
            best_result=None,
            results_status_note="No completed results available before early stop.",
            stopped_early=True,
            stop_reason="stop_requested_before_first_commit",
            exportable=False,
            elapsed_seconds=0.01,
            diagnostic=None,
            control_requests=[
                {"version": 1, "request_id": "cp-z-acc", "kind": "checkpoint", "status": "REJECTED", "created_at_utc": "2026-12-13T00:00:00Z", "updated_at_utc": "2026-12-13T00:00:01Z", "reason": "no_confirmed_commit_before_stop", "snapshot_id": None, "commit_seq": None},
                {"version": 1, "request_id": "st-z-done", "kind": "stop", "status": "DONE", "created_at_utc": "2026-12-13T00:00:00Z", "updated_at_utc": "2026-12-13T00:00:01Z", "snapshot_id": None, "commit_seq": None},
            ],
            planned_total_steps=1,
        )
        assert load_run_state(run_zero, verify_artifacts=True).run_status == RunStatus.STOPPED
    finally:
        store_z.close()

    # 3. Malformed artifacts.snapshots entries rejected by validate_confirmed_snapshot_index
    with pytest.raises(HallucinationLabError) as ei_zsnap:
        validate_confirmed_snapshot_index([{"snapshot_id": "s0", "commit_seq": 0}], num_commits=0, latest_commit_seq=None)
    assert ei_zsnap.value.diagnostic.code == ErrorCode.INTEGRITY

    for bad_snaps in (
        [{"snapshot_id": "s0", "commit_seq": 0}, {"snapshot_id": "s0", "commit_seq": 0}],
        [{"snapshot_id": "s0", "commit_seq": 3}],
        [{"snapshot_id": "s0", "commit_seq": 0, "step_index": 1}],
        [{"snapshot_id": "s0", "commit_seq": True}],
    ):
        with pytest.raises(HallucinationLabError) as ei_s:
            validate_confirmed_snapshot_index(bad_snaps, num_commits=2, latest_commit_seq=1)
        assert ei_s.value.diagnostic.code == ErrorCode.INTEGRITY
