"""M4 v11 unit tests for strict persisted ScheduleState & RNGState validation.

Covers:
- Zero eager scientific imports for contracts / storage / runtime (M1 §1).
- Bit-for-bit parity between pure-stdlib contracts.compute_step_rep_key_digest and core/engine.py.
- Real production snapshot generation (root_seed=1, step_index=1, total_steps=3) + outer-hash
  re-signed tampering for malformed persisted fields (ScheduleState step_index=1.9,
  version=1.0, total_steps="3", recycle_count=False, is_terminal=0, rep_params bool/float
  coercions, unknown keys; RNGState version=99, version=1.0, wrong derivation, root_seed=True,
  step_index=1.0, missing/unknown keys) rejected across write_snapshot, load_run_state,
  load_and_verify_snapshot, and runtime.prepare_and_verify_resume_state.
- Legitimate boundaries: early snapshot resume parity, phased + terminal_rule="explicit" +
  AdaptivePlateauSchedule (nullable step-0 and populated step>=1 fields) + schedule_extra_arrays
  (aa_bias / allowed_aa_mask) + custom user optimizer arbitrary scientific float state, and
  zero-step (total_steps=0) schedule snapshot.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from hallucination_lab import api, runtime, storage
from hallucination_lab.contracts import (
    CandidateEval,
    DiscreteCandidate,
    DistogramOutput,
    ErrorCode,
    EvalProtocol,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    HardDecision,
    PRNG_DERIVATION_TAG,
    PrecisionPolicy,
    Request,
    Result,
    RunStatus,
    SCHEMA_VERSION,
    compute_step_rep_key_digest,
    sha256_canonical_json,
    validate_persisted_rng_state_strict,
    validate_persisted_schedule_state_strict,
)
from tests.unit.test_m4_reports_runtime_api_cli import (
    _LoadedParamsOnlyAdapter,
    _example_extensions,
    _make_base_config,
)


AA_ALPHABET_AF3: tuple[str, ...] = (
    "A", "R", "N", "D", "C", "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V",
)
AF3_ALPHABET_DIGEST: str = sha256_canonical_json(list(AA_ALPHABET_AF3))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def _resign_snapshot_file_and_manifest(
    run_dir: Path,
    snap_id: str,
    inner_filename: str,
    new_doc: dict[str, Any],
) -> None:
    """Replace an inner snapshot JSON file and cleanly re-sign snapshot.json, manifest, and current.json."""
    inner_rel = f"snapshots/{snap_id}/{inner_filename}"
    inner_path = run_dir / inner_rel
    inner_bytes = _canonical_json_bytes(new_doc)
    inner_path.write_bytes(inner_bytes)
    inner_sha = _sha256_bytes(inner_bytes)

    snap_rel = f"snapshots/{snap_id}/snapshot.json"
    snap_path = run_dir / snap_rel
    snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
    snap_doc["file_hashes"][inner_rel] = inner_sha
    # Recompute exact integrity_digest matching storage.JobStore.write_snapshot
    body_for_digest = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    snap_doc["integrity_digest"] = sha256_canonical_json(body_for_digest)
    snap_bytes = _canonical_json_bytes(snap_doc)
    snap_path.write_bytes(snap_bytes)
    snap_sha = _sha256_bytes(snap_bytes)

    ptr_path = run_dir / "current.json"
    ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
    man_path = run_dir / ptr["manifest_relpath"]
    man_doc = json.loads(man_path.read_text(encoding="utf-8"))
    for se in man_doc["artifacts"]["snapshots"]:
        if se["snapshot_id"] == snap_id:
            se["manifest_sha256"] = snap_sha
            se["integrity_digest"] = snap_doc["integrity_digest"]
    man_bytes = _canonical_json_bytes(man_doc)
    man_path.write_bytes(man_bytes)
    ptr["manifest_sha256"] = _sha256_bytes(man_bytes)
    ptr_path.write_bytes(_canonical_json_bytes(ptr))


def _trigger_cp_stop_at_commit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    run_dir: Path,
    target_commit_seq: int,
    also_stop: bool = True,
) -> None:
    orig_on_commit = runtime.RuntimeLoopHooks.on_commit
    fired = {"done": False}

    def _wrapped(self: runtime.RuntimeLoopHooks, loop_state: Any, candidate_eval: Any, **kwargs: Any) -> None:
        orig_on_commit(self, loop_state, candidate_eval, **kwargs)
        if (
            self.store.run_dir == run_dir.resolve()
            and int(candidate_eval.commit_seq) == target_commit_seq
            and not fired["done"]
        ):
            fired["done"] = True
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(run_dir)}))
            if also_stop:
                api.stop(Request(operation="stop", inputs={"run_dir": str(run_dir)}))

    monkeypatch.setattr(runtime.RuntimeLoopHooks, "on_commit", _wrapped)


# ---------------------------------------------------------------------------
# 1. Zero eager heavy imports + pure-stdlib RNG digest parity
# ---------------------------------------------------------------------------

def test_v11_zero_eager_scientific_imports_contracts_storage_runtime() -> None:
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    code = (
        "import sys; "
        "import hallucination_lab.contracts, hallucination_lab.storage, hallucination_lab.runtime; "
        "heavy = [m for m in ('jax','jaxlib','numpy','scipy','alphafold3','haiku','optax','ml_dtypes') if m in sys.modules]; "
        "assert not heavy, f'heavy modules imported: {heavy}'"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run([sys.executable, "-P", "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_v11_pure_stdlib_rep_key_digest_parity_with_core_engine() -> None:
    from hallucination_lab.core.engine import derive_step_rng_bundle

    for seed in (-7, 0, 1, 42, 2**40):
        for step_idx in (0, 1, 5):
            bundle = derive_step_rng_bundle(seed, step_idx, ("s0",))
            expected = compute_step_rep_key_digest(seed, step_idx)
            assert bundle.rep_key_digest == expected
            assert bundle.rng_state["version"] == SCHEMA_VERSION
            assert bundle.rng_state["derivation"] == PRNG_DERIVATION_TAG
            validated = validate_persisted_rng_state_strict(
                bundle.rng_state,
                expected_root_seed=seed,
                expected_step_index=step_idx,
                expected_rep_key_digest=expected,
            )
            assert validated["rep_key_digest"] == expected


# ---------------------------------------------------------------------------
# 2. Real production snapshot + re-signed ScheduleState/RNGState tampering & publish gate
# ---------------------------------------------------------------------------

def test_v11_production_snapshot_resigned_schedule_and_rng_tampering_rejected_all_gates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Build a REAL production run with root_seed=1, total_steps=3, early snapshot at step_index=1
    # (root_seed=1 and step_index=1 specifically expose Python True==1 and 1.0==1 coercions!)
    cfg = _make_base_config(steps=3)
    cfg["run"]["root_seed"] = 1
    cfg["run"]["eval_seed"] = 1

    cont_dir = tmp_path / "cont_seed1"
    r_cont = api.run(
        Request(operation="run", inputs={"output_dir": str(cont_dir)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_cont.run_status == RunStatus.COMPLETED

    parent_dir = tmp_path / "parent_seed1"
    _trigger_cp_stop_at_commit(monkeypatch, run_dir=parent_dir, target_commit_seq=1, also_stop=True)
    r_parent = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_parent.run_status == RunStatus.STOPPED
    snaps = [s for s in r_parent.payload["snapshots"] if int(s["commit_seq"]) == 1]
    assert len(snaps) == 1
    snap_id = snaps[0]["snapshot_id"]

    # Positive control: untampered production early snapshot passes storage read, loader, and full resume parity
    loaded_parent = storage.load_run_state(parent_dir, verify_artifacts=True)
    assert loaded_parent.run_status == RunStatus.STOPPED
    bundle_ok = storage.load_and_verify_snapshot(run_dir=parent_dir, snapshot_id=snap_id)
    assert bundle_ok.schedule_state_host["step_index"] == 1
    assert bundle_ok.schedule_state_host["total_steps"] == 3
    assert bundle_ok.schedule_state_host["is_terminal"] is False
    assert bundle_ok.rng_state["root_seed"] == 1
    assert bundle_ok.rng_state["step_index"] == 1

    child_dir = tmp_path / "child_resume_ok"
    r_child = api.resume(
        Request(
            operation="resume",
            inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)},
        ),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_child.run_status == RunStatus.COMPLETED
    assert r_child.payload["final"]["candidate_eval"]["candidate"]["var_seqs"] == (
        r_cont.payload["final"]["candidate_eval"]["candidate"]["var_seqs"]
    )
    assert r_child.payload["best"]["candidate_eval"]["eval_score"] == pytest.approx(
        r_cont.payload["best"]["candidate_eval"]["eval_score"], abs=1e-6
    )

    orig_sched = json.loads((parent_dir / "snapshots" / snap_id / "schedule_state.json").read_text(encoding="utf-8"))
    orig_rng = json.loads((parent_dir / "snapshots" / snap_id / "rng_state.json").read_text(encoding="utf-8"))

    # A. Re-signed ScheduleState tampering (malformed scalars + rep_params + unknown keys)
    sched_cases: list[tuple[str, dict[str, Any], str]] = [
        ("step_index_float_1_9", {**orig_sched, "step_index": 1.9}, "schedule_state.step_index"),
        ("version_float_1_0", {**orig_sched, "version": 1.0}, "schedule_state.version"),
        ("version_bool_true", {**orig_sched, "version": True}, "schedule_state.version"),
        ("total_steps_str_3", {**orig_sched, "total_steps": "3"}, "schedule_state.total_steps"),
        ("recycle_count_bool_false", {**orig_sched, "recycle_count": False}, "schedule_state.recycle_count"),
        ("is_terminal_int_0", {**orig_sched, "is_terminal": 0}, "schedule_state.is_terminal"),
        (
            "rep_logits_mask_zero_int",
            {**orig_sched, "rep_params": {**orig_sched["rep_params"], "logits_mask_zero": 1}},
            "schedule_state.rep_params.logits_mask_zero",
        ),
        (
            "rep_alpha_bool_true",
            {**orig_sched, "rep_params": {**orig_sched["rep_params"], "alpha": True}},
            "schedule_state.rep_params.alpha",
        ),
        ("extra_unknown_key", {**orig_sched, "smuggled": 1}, "schedule_state"),
    ]
    for label, bad_sched, expected_field in sched_cases:
        d_bad = tmp_path / f"tamper_sched_{label}"
        shutil.copytree(parent_dir, d_bad)
        _resign_snapshot_file_and_manifest(d_bad, snap_id, "schedule_state.json", bad_sched)

        with pytest.raises(HallucinationLabError) as ei_ld:
            storage.load_run_state(d_bad, verify_artifacts=True)
        assert ei_ld.value.diagnostic.code == ErrorCode.INTEGRITY, label
        assert ei_ld.value.diagnostic.field == expected_field, label

        with pytest.raises(HallucinationLabError) as ei_snap:
            storage.load_and_verify_snapshot(run_dir=d_bad, snapshot_id=snap_id)
        assert ei_snap.value.diagnostic.code == ErrorCode.INTEGRITY, label
        assert ei_snap.value.diagnostic.field == expected_field, label

    # B. Re-signed RNGState tampering (version=99, wrong derivation,
    #    root_seed=True when seed=1, step_index=1.0 when step=1, missing/extra keys)
    rng_cases: list[tuple[str, dict[str, Any], str]] = [
        ("version_99", {**orig_rng, "version": 99}, "rng_state.version"),
        ("version_float_1_0", {**orig_rng, "version": 1.0}, "rng_state.version"),
        ("wrong_derivation", {**orig_rng, "derivation": "evil_prng_v0"}, "rng_state.derivation"),
        ("root_seed_bool_true", {**orig_rng, "root_seed": True}, "rng_state.root_seed"),
        ("step_index_float_1_0", {**orig_rng, "step_index": 1.0}, "rng_state.step_index"),
        ("missing_version", {k: v for k, v in orig_rng.items() if k != "version"}, "rng_state.version"),
        ("missing_derivation", {k: v for k, v in orig_rng.items() if k != "derivation"}, "rng_state.derivation"),
        ("extra_unknown_key", {**orig_rng, "smuggled": 1}, "rng_state"),
    ]
    for label, bad_rng, expected_field in rng_cases:
        d_bad = tmp_path / f"tamper_rng_{label}"
        shutil.copytree(parent_dir, d_bad)
        _resign_snapshot_file_and_manifest(d_bad, snap_id, "rng_state.json", bad_rng)

        with pytest.raises(HallucinationLabError) as ei_ld:
            storage.load_run_state(d_bad, verify_artifacts=True)
        assert ei_ld.value.diagnostic.code == ErrorCode.INTEGRITY, label
        assert ei_ld.value.diagnostic.field == expected_field, label

        with pytest.raises(HallucinationLabError) as ei_snap:
            storage.load_and_verify_snapshot(run_dir=d_bad, snapshot_id=snap_id)
        assert ei_snap.value.diagnostic.code == ErrorCode.INTEGRITY, label
        assert ei_snap.value.diagnostic.field == expected_field, label

    # C. Runtime boundary guard (even if LoadedSnapshotBundle is mutated in-memory bypassing storage!)
    from hallucination_lab.core.inputs import prepare_problem

    rc_parent = api._reconstruct_resolved_config_from_doc(bundle_ok.resolved_config_doc)
    _opt_loss, eval_loss_fn, opt_impl, ext_ids, _resumable, _reasons = api._resolve_extensions(
        effective_cfg=rc_parent.effective,
        inputs={},
        bindings=_example_extensions(),
        need_opt_loss=True,
        need_optimizer=True,
        require_cross_process_locatable=True,
    )
    assert opt_impl is not None
    prob_spec, _prob_doc, _blobs = api._build_problem_input_spec(
        rc_parent.effective,
        precision_policy=rc_parent.precision_policy,
        allow_zero_design_vars=False,
    )
    prepared = prepare_problem(prob_spec)
    schedule, _sched_doc = api._build_schedule(rc_parent.effective, precision_policy=rc_parent.precision_policy)
    eval_protocol = api._build_eval_protocol_from_cfg(rc_parent, eval_loss_fn)

    for field_name, mut_kwargs, expected_field in (
        (
            "sched_step_1_9",
            {"schedule_state_host": MappingProxyType({**orig_sched, "step_index": 1.9})},
            "schedule_state.step_index",
        ),
        (
            "sched_recycle_false",
            {"schedule_state_host": MappingProxyType({**orig_sched, "recycle_count": False})},
            "schedule_state.recycle_count",
        ),
        (
            "rng_version_99",
            {"rng_state": MappingProxyType({**orig_rng, "version": 99})},
            "rng_state.version",
        ),
        (
            "rng_root_seed_true",
            {"rng_state": MappingProxyType({**orig_rng, "root_seed": True})},
            "rng_state.root_seed",
        ),
    ):
        mut_bundle = dataclasses.replace(bundle_ok, **mut_kwargs)
        with pytest.raises(HallucinationLabError) as ei_rt:
            runtime.prepare_and_verify_resume_state(
                snapshot_bundle=mut_bundle,
                resolved_config=rc_parent,
                prepared=prepared,
                schedule=schedule,
                eval_protocol=eval_protocol,
                optimizer=opt_impl,
                adapter=_LoadedParamsOnlyAdapter(),
                extensions_identities=ext_ids,
                root_seed=1,
                eval_seed=1,
            )
        assert ei_rt.value.diagnostic.code == ErrorCode.INTEGRITY, field_name
        assert ei_rt.value.diagnostic.phase == "runtime.resume", field_name
        assert ei_rt.value.diagnostic.field == expected_field, field_name
        # Ensure public diagnostic sanitizer preserves the exact schema field path!
        pub_diag = runtime.sanitize_public_diagnostic(ei_rt.value.diagnostic, source_trusted=False)
        assert pub_diag.field == expected_field, field_name

    # D. Publish/write boundary (JobStore.write_snapshot rejects bad ScheduleState & RNGState BEFORE confirming)
    pub_dir = tmp_path / "publish_gate_check"
    store = storage.JobStore.create_exclusive(pub_dir, run_id="run-v11-pubgate")
    try:
        for req_rel in ("config/resolved_config.json", "config/problem_spec.json", "config/schedule_spec.json", "config/eval_protocol.json"):
            store.write_static_json(req_rel, json.loads((parent_dir / req_rel).read_text(encoding="utf-8")))
        for c_seq in (0, 1):
            c_doc = json.loads((parent_dir / f"commits/commit_{c_seq:06d}.json").read_text(encoding="utf-8"))
            c_ev = storage.candidate_eval_from_dict(c_doc)
            drefs = {
                sid: store.copy_verified_distogram_from_parent(parent_dir, dinfo)
                for sid, dinfo in c_doc["distogram_refs"].items()
            }
            store.write_commit(c_ev, distogram_file_refs=drefs)
        o_doc = json.loads((parent_dir / "opt_steps/step_000000.json").read_text(encoding="utf-8"))
        store.write_opt_step(0, o_doc)
        hist_doc = json.loads((parent_dir / "snapshots" / snap_id / "parent_history.json").read_text(encoding="utf-8"))

        common_ws_kwargs: dict[str, Any] = {
            "commit_seq": 1,
            "step_index": 1,
            "design_vars": dict(bundle_ok.design_vars_arrays),
            "optimizer_state_host": dict(bundle_ok.optimizer_state_host),
            "schedule_extra_arrays": None,
            "hard_decision": bundle_ok.hard_decision,
            "parent_history_dicts": hist_doc["commits"],
            "final_eval_dict": hist_doc["final_eval"],
            "best_eval_dict": hist_doc["best_eval"],
            "compatibility": dict(bundle_ok.snapshot_doc["compatibility"]),
            "eval_protocol_digest": bundle_ok.eval_protocol.eval_protocol_digest,
            "alphabet_digest": bundle_ok.snapshot_doc["alphabet_digest"],
            "precision_policy_digest": bundle_ok.snapshot_doc["precision_policy_digest"],
        }
        with pytest.raises(HallucinationLabError) as ei_ws1:
            store.write_snapshot(
                schedule_state_host={**orig_sched, "step_index": 1.9},
                rng_state=orig_rng,
                **common_ws_kwargs,
            )
        assert ei_ws1.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_ws1.value.diagnostic.field == "schedule_state.step_index"

        with pytest.raises(HallucinationLabError) as ei_ws2:
            store.write_snapshot(
                schedule_state_host=orig_sched,
                rng_state={**orig_rng, "version": 99},
                **common_ws_kwargs,
            )
        assert ei_ws2.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_ws2.value.diagnostic.field == "rng_state.version"
        assert store.snapshots == ()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Legitimate boundaries: phased+explicit+adaptive+extra_arrays+custom_opt & zero_steps
# ---------------------------------------------------------------------------

def test_v11_legitimate_boundaries_phased_explicit_adaptive_extras_custom_opt_and_zero_steps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A. Phased + terminal_rule="explicit" + AdaptivePlateauSchedule + aa_bias/allowed_aa_mask + custom optimizer
    cfg = _make_base_config(steps=2)
    cfg["run"]["root_seed"] = 1
    cfg["run"]["eval_seed"] = 1
    var_id = next(iter(cfg["problem"]["design_vars"].keys()))
    var_len = int(cfg["problem"]["design_vars"][var_id])
    aa_bias_arr = [0.25 if i == 0 else 0.0 for i in range(20)]
    allowed_mask = [[True] * 20 for _ in range(var_len)]
    allowed_mask[0][1] = False

    cfg["schedule"] = {
        "kind": "phased",
        "terminal_rule": "explicit",
        "phases": [
            {
                "phase_id": "ph1",
                "steps": 2,
                "mode": "soft",
                "soft_weight": 1.0,
                "hard_weight": 0.0,
                "alpha": 1.5,
                "temperature": 1.0,
                "aa_bias": aa_bias_arr,
                "allowed_aa_mask": {var_id: allowed_mask},
                "loss_params": {"custom_float": 0.125},
                "opt_params": {"lr_scale": 1.0},
            },
        ],
        "terminal_spec": {
            "phase_id": "term_explicit",
            "steps": 1,
            "mode": "hard",
            "soft_weight": 0.0,
            "hard_weight": 1.0,
            "alpha": 2.0,
            "temperature": 0.5,
            "aa_bias": aa_bias_arr,
            "allowed_aa_mask": {var_id: allowed_mask},
        },
        "adaptive_plateau": {
            "enabled": True,
            "patience": 1,
            "decay_factor": 0.5,
            "min_lr_multiplier": 0.1,
            "min_delta": 10.0,
        },
    }
    cfg["optimizer"] = {
        "id": "m4_fixture.nested_array_opt",
        "version": "1.0.0",
        "state_version": 1,
        "params": {"lr": 0.05},
    }
    exts = ExtensionBindings(
        opt_loss=ExtensionRef("examples.m4_custom_extensions:build_contact_loss"),
        optimizer=ExtensionRef("tests.m4_fixtures.extensions:make_nested_array_state_optimizer"),
    )

    # Trigger early checkpoint at commit_seq=0 (adaptive_plateau has nullable best_opt_loss=None, last_obs_step=None!)
    # AND commit_seq=1 (adaptive_plateau populated with finite float best_opt_loss & int last_obs_step=0!)
    parent_adv = tmp_path / "parent_advanced"
    orig_on_commit = runtime.RuntimeLoopHooks.on_commit
    fired_commits: set[int] = set()

    def _cp_at_0_and_1(self: runtime.RuntimeLoopHooks, loop_state: Any, candidate_eval: Any, **kwargs: Any) -> None:
        orig_on_commit(self, loop_state, candidate_eval, **kwargs)
        cseq = int(candidate_eval.commit_seq)
        if self.store.run_dir == parent_adv.resolve() and cseq in (0, 1) and cseq not in fired_commits:
            fired_commits.add(cseq)
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_adv)}))
            if cseq == 1:
                api.stop(Request(operation="stop", inputs={"run_dir": str(parent_adv)}))

    monkeypatch.setattr(runtime.RuntimeLoopHooks, "on_commit", _cp_at_0_and_1)
    r_adv = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_adv)}, config=cfg),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_adv.run_status == RunStatus.STOPPED
    snaps_by_cseq = {int(s["commit_seq"]): s["snapshot_id"] for s in r_adv.payload["snapshots"]}
    assert 0 in snaps_by_cseq and 1 in snaps_by_cseq

    # Both step-0 (nullable adaptive fields) and step-1 (populated adaptive + extra arrays + custom optimizer) load & resume cleanly
    assert storage.load_run_state(parent_adv, verify_artifacts=True).run_status == RunStatus.STOPPED
    b0 = storage.load_and_verify_snapshot(run_dir=parent_adv, snapshot_id=snaps_by_cseq[0])
    assert b0.schedule_state_host["internal_state"]["adaptive_plateau"]["best_opt_loss"] is None
    assert b0.schedule_state_host["internal_state"]["adaptive_plateau"]["last_obs_step"] is None
    assert "aa_bias" in b0.schedule_extra_arrays and "allowed_aa_mask" in b0.schedule_extra_arrays

    b1 = storage.load_and_verify_snapshot(run_dir=parent_adv, snapshot_id=snaps_by_cseq[1])
    assert isinstance(b1.schedule_state_host["internal_state"]["adaptive_plateau"]["best_opt_loss"], float)
    assert b1.schedule_state_host["internal_state"]["adaptive_plateau"]["last_obs_step"] == 0

    child_adv = tmp_path / "child_advanced_resume"
    r_child_adv = api.resume(
        Request(
            operation="resume",
            inputs={"run_dir": str(parent_adv), "snapshot_id": snaps_by_cseq[1], "output_dir": str(child_adv)},
        ),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_child_adv.run_status == RunStatus.COMPLETED

    # Re-signed tampering of adaptive_plateau.plateau_count=False / last_obs_step=0.0 MUST fail INTEGRITY
    s1_orig = json.loads((parent_adv / "snapshots" / snaps_by_cseq[1] / "schedule_state.json").read_text(encoding="utf-8"))
    for label, ap_patch, exp_field in (
        ("plateau_bool", {"plateau_count": False}, "schedule_state.internal_state.adaptive_plateau.plateau_count"),
        ("last_obs_float", {"last_obs_step": 0.0}, "schedule_state.internal_state.adaptive_plateau.last_obs_step"),
    ):
        d_ap = tmp_path / f"tamper_ap_{label}"
        shutil.copytree(parent_adv, d_ap)
        s_bad = copy.deepcopy(s1_orig)
        s_bad["internal_state"]["adaptive_plateau"].update(ap_patch)
        _resign_snapshot_file_and_manifest(d_ap, snaps_by_cseq[1], "schedule_state.json", s_bad)
        with pytest.raises(HallucinationLabError) as ei_ap:
            storage.load_and_verify_snapshot(run_dir=d_ap, snapshot_id=snaps_by_cseq[1])
        assert ei_ap.value.diagnostic.code == ErrorCode.INTEGRITY, label
        assert ei_ap.value.diagnostic.field == exp_field, label

    # B. Zero-step schedule (total_steps=0, step_index=0, is_terminal=True, terminal_rule="explicit")
    from hallucination_lab.core.engine import derive_step_rng_bundle
    from hallucination_lab.core.schedule import PhasedSchedule, SchedulePhaseSpec, serialize_schedule_state

    term_spec = SchedulePhaseSpec(phase_id="zero_term", steps=1, mode="hard", soft_weight=0.0, hard_weight=1.0)
    zero_sched = PhasedSchedule(phases=[], terminal_rule="explicit", terminal_spec=term_spec)
    assert zero_sched.total_steps == 0
    s0_zero = zero_sched.initial_state()
    s0_zero_doc = serialize_schedule_state(s0_zero)
    rng0 = derive_step_rng_bundle(0, 0, ("s0",))
    rng0_doc = dict(rng0.rng_state)

    v_s0 = validate_persisted_schedule_state_strict(
        s0_zero_doc,
        expected_step_index=0,
        expected_total_steps=0,
        expected_schedule_digest=s0_zero.schedule_digest,
        has_schedule_extra_arrays=False,
    )
    assert v_s0["total_steps"] == 0 and v_s0["step_index"] == 0 and v_s0["is_terminal"] is True
    assert v_s0["internal_state"]["terminal_rule"] == "explicit"

    v_r0 = validate_persisted_rng_state_strict(
        rng0_doc,
        expected_root_seed=0,
        expected_step_index=0,
        expected_rep_key_digest=rng0.rep_key_digest,
    )
    assert v_r0["root_seed"] == 0 and v_r0["step_index"] == 0

    # Persist real zero-step snapshot through JobStore.write_snapshot + load_run_state + load_and_verify_snapshot
    zero_dir = tmp_path / "run_zero_steps_snap"
    proto = EvalProtocol(
        atomic_feature_mode="fixed_x",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=PrecisionPolicy.native_af3(),
        loss_id="v11_zero_loss",
        loss_version="1.0.0",
        loss_params={},
        comparability_scope="v11_zero",
    )
    store_z = storage.JobStore.create_exclusive(zero_dir, run_id="run-v11-zero")
    try:
        sched_cfg = {
            "kind": "phased",
            "phases": [],
            "terminal_rule": "explicit",
            "terminal_spec": {
                "phase_id": "zero_term",
                "steps": 1,
                "mode": "hard",
                "soft_weight": 0.0,
                "hard_weight": 1.0,
                "alpha": 2.0,
                "temperature": 1.0,
                "atomic_feature_mode": "fixed_x",
                "recycle_count": 0,
            },
        }
        eff = {
            "version": SCHEMA_VERSION,
            "run": {"root_seed": 0},
            "schedule": sched_cfg,
            "problem": {"design_vars": {"v0": 2}},
        }
        cfg_dig = sha256_canonical_json(eff)
        prob_dig = "a" * 64
        store_z.write_static_json(
            "config/resolved_config.json",
            {"version": SCHEMA_VERSION, "raw": {}, "effective": eff, "sources": {}, "config_digest": cfg_dig},
        )
        store_z.write_static_json(
            "config/problem_spec.json",
            {
                "version": SCHEMA_VERSION,
                "aa_alphabet": list(AA_ALPHABET_AF3),
                "root_seed": 0,
                "init_mode": "random",
                "design_vars": {"v0": 2},
                "states": [{"state_id": "s0"}],
                "problem_digest": prob_dig,
            },
        )
        store_z.write_static_json(
            "config/schedule_spec.json",
            {
                "version": SCHEMA_VERSION,
                **sched_cfg,
                "planned_total_steps": 0,
                "schedule_spec_digest": zero_sched.spec_digest,
            },
        )
        store_z.write_static_json("config/eval_protocol.json", storage.eval_protocol_to_dict(proto))
        cand0 = DiscreteCandidate(
            var_seqs={"v0": "AC"},
            state_chain_seqs={"s0": {"A": "AC"}},
            ligand_digests={"s0": {}},
            alphabet_digest=AF3_ALPHABET_DIGEST,
        )
        dist_out = DistogramOutput(
            logits=np.zeros((2, 2, 64), dtype=np.float32),
            probs=np.full((2, 2, 64), 1.0 / 64.0, dtype=np.float32),
            bin_edges=np.linspace(2.0, 22.0, 63, dtype=np.float32),
            contact_probs=np.zeros((2, 2), dtype=np.float32),
            pair_valid_mask=np.ones((2, 2), dtype=bool),
            topology_digest="t" * 64,
            atom_map_digest="m" * 64,
            identity_digest="0" * 64,
        )
        dref = store_z.save_distogram_artifact("s0", dist_out, seq_digest=cand0.seq_digest, eval_protocol_digest=proto.eval_protocol_digest)
        ev0 = CandidateEval(
            commit_seq=0,
            source_step=0,
            candidate=cand0,
            eval_score=1.5,
            eval_terms={"loss": 1.5},
            eval_direction="minimize",
            eval_protocol_digest=proto.eval_protocol_digest,
            topology_digests={"s0": "t" * 64},
            atom_map_digests={"s0": "m" * 64},
            identity_digests={"s0": "0" * 64},
            distogram_refs={"s0": dref},
            cache_hit=False,
        )
        store_z.write_commit(ev0, distogram_file_refs={"s0": dref})
        hd0 = HardDecision(
            step_index=0,
            var_hard_aa_ids={"v0": (0, 4)},
            discrete_candidate=cand0,
            projection_mode=s0_zero.rep_params.discrete_projection_mode,
            schedule_digest=s0_zero.schedule_digest,
            rng_key_digest=rng0.rep_key_digest,
        )
        ev0_d = storage.candidate_eval_to_dict(ev0, distogram_file_refs={"s0": dref})
        snap0_z = store_z.write_snapshot(
            commit_seq=0,
            step_index=0,
            design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
            optimizer_state_host={"step": 0},
            schedule_state_host=s0_zero_doc,
            schedule_extra_arrays=None,
            rng_state=rng0_doc,
            hard_decision=hd0,
            parent_history_dicts=[ev0_d],
            final_eval_dict=ev0_d,
            best_eval_dict=ev0_d,
            compatibility={"root_seed": 0, "total_steps": 0, "schedule_spec_digest": zero_sched.spec_digest, "extensions": {}},
            eval_protocol_digest=proto.eval_protocol_digest,
            alphabet_digest=AF3_ALPHABET_DIGEST,
            precision_policy_digest=proto.precision_policy.policy_digest,
        )
        res_f = storage.result_to_dict(
            Result(result_id="rf", role="final", commit_seq=0, candidate_eval=ev0, comparability_scope="v11_zero", available=True, valid_scope="completed_full_trajectory[0..0]"),
            distogram_file_refs={"s0": dref},
        )
        res_b = storage.result_to_dict(
            Result(result_id="rb", role="best", commit_seq=0, candidate_eval=ev0, comparability_scope="v11_zero", available=True, valid_scope="completed_full_trajectory[0..0]"),
            distogram_file_refs={"s0": dref},
        )
        store_z.publish_revision(
            run_status=RunStatus.COMPLETED,
            config_digest=cfg_dig,
            input_digest=prob_dig,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "v11_zero"},
            resumable=True,
            non_resumable_reasons=(),
            parent_ref=None,
            latest_commit_seq=0,
            num_commits=1,
            num_opt_steps=0,
            final_result=res_f,
            best_result=res_b,
            results_status_note=None,
            stopped_early=False,
            stop_reason=None,
            exportable=True,
            elapsed_seconds=0.05,
            diagnostic=None,
            control_requests=[],
            planned_total_steps=0,
        )
    finally:
        store_z.close()

    assert storage.load_run_state(zero_dir, verify_artifacts=True).run_status == RunStatus.COMPLETED
    bz = storage.load_and_verify_snapshot(run_dir=zero_dir, snapshot_id=snap0_z["snapshot_id"])
    assert bz.schedule_state_host["total_steps"] == 0 and bz.schedule_state_host["is_terminal"] is True
