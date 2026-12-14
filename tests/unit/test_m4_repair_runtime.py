"""Unit and targeted fault-injection tests for M4 repair-v5 runtime/API fixes.

Covers runtime and API repair invariants on CPU (no GPU, no AF3 weights):
- Source directory isolation on check(resume)/resume/check(export)/execute_resume (incl. symlinks & '..').
- Authoritative on-disk committed state after post-pointer-replace faults & secondary abnormal publish failures.
- Abnormal terminal control-request settlement (pending ACCEPTED -> FAILED with reason; confirmed DONE preserved).
- Strict M1 §5 error ordering (USAGE > READ sorted by field path > CONFIG version > base > deferred CLI overrides).
- Canonical artifacts/problem_blobs/<sha>.bin for init_vars_blob_rel, verified copy on resume (never V_k),
      and recursive Receipt payload immutability.
- Exact per-step S_t schedule metadata recording (phased boundaries, explicit terminal_spec, adaptive, resume).
- Per-VarId allowed_aa_mask & aa_bias coercion, float64 preservation, CONTRACT precheck, and lossless V/O/S/K/H
      checkpoint/resume (including special legal VarIds).
- Strict allow_zero_design_vars=False enforcement in check(run)/run (CONTRACT > DESTINATION, zero dir/weights load),
      while standalone score remains allowed.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import signal
from typing import Any

import numpy as np
import pytest

from hallucination_lab import api, cli, runtime, storage
from hallucination_lab.contracts import (
    ErrorCode,
    HallucinationLabError,
    PrecisionPolicy,
    Request,
    RequestStatus,
    RunStatus,
    receipt_to_dict,
)
from tests.unit.test_m4_reports_runtime_api_cli import (
    _LoadedParamsOnlyAdapter,
    _example_extensions,
    _make_base_config,
)


def _tree_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
        elif p.is_dir():
            out[str(p.relative_to(root)) + "/"] = "DIR"
    return out


def _run_cli_capture(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = cli.main(argv, stdout=out_buf, stderr=err_buf)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _make_two_var_config(*, steps: int = 3, var_a: str = "binder.a/1", var_b: str = "binder_b") -> dict[str, Any]:
    cfg = _make_base_config(steps=steps)
    orig_binding = cfg["problem"]["states"][0]["design_bindings"][0]
    target_chain = orig_binding["chain_id"]
    target_res = list(orig_binding["residue_indices"])
    half = len(target_res) // 2
    cfg["problem"]["design_vars"] = {var_a: half, var_b: len(target_res) - half}
    cfg["problem"]["states"][0]["design_bindings"] = [
        {"var_id": var_a, "var_indices": list(range(half)), "chain_id": target_chain, "residue_indices": target_res[:half]},
        {"var_id": var_b, "var_indices": list(range(len(target_res) - half)), "chain_id": target_chain, "residue_indices": target_res[half:]},
    ]
    return cfg


def _trigger_cp_stop_at_commit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    run_dir: Path,
    target_commit_seq: int,
) -> None:
    """Deterministically queue checkpoint + stop immediately after commit_seq persists (before poll_control)."""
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
            api.stop(Request(operation="stop", inputs={"run_dir": str(run_dir)}))

    monkeypatch.setattr(runtime.RuntimeLoopHooks, "on_commit", _wrapped)


def _make_zero_design_var_config(*, steps: int = 2) -> dict[str, Any]:
    cfg = _make_base_config(steps=steps)
    cfg["problem"]["design_vars"] = {}
    cfg["problem"]["states"][0]["design_bindings"] = []
    for ch in cfg["problem"]["states"][0]["chains"]:
        if ch.get("kind") == "protein":
            ch_len = ch.get("length") or len(ch.get("sequence", ""))
            ch["fixed_residues"] = {str(i): "A" for i in range(ch_len)}
            ch.pop("sequence", None)
            ch["length"] = ch_len
    return cfg


# ---------------------------------------------------------------------------
# Actual executed S_t schedule metadata recording
# ---------------------------------------------------------------------------

def test_n1_phased_and_explicit_terminal_schedule_metadata_exact_per_step_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every opt_step and exported history entry records executed S_t, never next-step S_{t+1}."""
    cfg = _make_base_config(steps=2)
    cfg["schedule"] = {
        "kind": "phased",
        "terminal_rule": "explicit",
        "phases": [
            {
                "phase_id": "stage1_logits",
                "steps": 2,
                "mode": "logits",
                "soft_weight": 0.0,
                "hard_weight": 0.0,
                "atomic_feature_mode": "fixed_x",
                "recycle_count": 0,
            },
            {
                "phase_id": "stage2_hard",
                "steps": 2,
                "mode": "hard",
                "soft_weight": 1.0,
                "hard_weight": 1.0,
                "atomic_feature_mode": "dynamic_argmax",
                "recycle_count": 1,
            },
        ],
        "terminal_spec": {
            "phase_id": "explicit_terminal",
            "steps": 1,
            "mode": "soft",
            "soft_weight": 1.0,
            "hard_weight": 0.0,
            "atomic_feature_mode": "fixed_x",
            "recycle_count": 2,
        },
    }
    expected_steps = [
        ("stage1_logits", "logits", "fixed_x", 0),
        ("stage1_logits", "logits", "fixed_x", 0),
        ("stage2_hard", "hard", "dynamic_argmax", 1),
        ("stage2_hard", "hard", "dynamic_argmax", 1),
    ]

    # 1. Continuous run + export verification
    cont_dir = tmp_path / "n1_continuous"
    r_cont = api.run(
        Request(operation="run", inputs={"output_dir": str(cont_dir)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_cont.run_status == RunStatus.COMPLETED

    cont_opt_docs = [
        json.loads((cont_dir / "opt_steps" / f"step_{i:06d}.json").read_text(encoding="utf-8"))
        for i in range(4)
    ]
    for i, (exp_phase, exp_mode, exp_atomic, exp_rec) in enumerate(expected_steps):
        doc = cont_opt_docs[i]
        assert doc["source_step"] == i
        assert doc["commit_seq"] == i + 1
        assert doc["phase_id"] == exp_phase
        assert doc["seq_rep_mode"] == exp_mode
        assert doc["atomic_feature_mode"] == exp_atomic
        assert doc["recycle_count"] == exp_rec

    exp_cont = tmp_path / "n1_exp_cont"
    api.export(Request(operation="export", inputs={"run_dir": str(cont_dir), "output_dir": str(exp_cont)}))
    hist_cont = json.loads((exp_cont / "history.json").read_text(encoding="utf-8"))
    assert len(hist_cont["opt_steps"]) == 4
    for i, (exp_phase, exp_mode, exp_atomic, exp_rec) in enumerate(expected_steps):
        os_entry = hist_cont["opt_steps"][i]
        assert (os_entry["phase_id"], os_entry["seq_rep_mode"], os_entry["atomic_feature_mode"], os_entry["recycle_count"]) == (
            exp_phase,
            exp_mode,
            exp_atomic,
            exp_rec,
        )

    # 2. Checkpoint at phase boundary k=2 (after step 1 -> commit_seq 2), stop, and resume
    parent_dir = tmp_path / "n1_parent"
    _trigger_cp_stop_at_commit(monkeypatch, run_dir=parent_dir, target_commit_seq=2)
    r_parent = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_parent.run_status == RunStatus.STOPPED
    snaps = [s for s in r_parent.payload["snapshots"] if int(s["commit_seq"]) == 2]
    assert len(snaps) == 1
    snap_id = snaps[0]["snapshot_id"]

    child_dir = tmp_path / "n1_child"
    r_child = api.resume(
        Request(operation="resume", inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)}),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_child.run_status == RunStatus.COMPLETED

    for i, (exp_phase, exp_mode, exp_atomic, exp_rec) in enumerate(expected_steps):
        cdoc = json.loads((child_dir / "opt_steps" / f"step_{i:06d}.json").read_text(encoding="utf-8"))
        assert (cdoc["phase_id"], cdoc["seq_rep_mode"], cdoc["atomic_feature_mode"], cdoc["recycle_count"]) == (
            exp_phase,
            exp_mode,
            exp_atomic,
            exp_rec,
        )
        assert cdoc["opt_loss"] == pytest.approx(cont_opt_docs[i]["opt_loss"], abs=1e-6)


def test_n1_adaptive_plateau_schedule_records_executed_state_and_hooks_guard(tmp_path: Path) -> None:
    """AdaptivePlateauSchedule records actual executed S_t across run/resume, and hooks reject misaligned S_t."""
    cfg = _make_base_config(steps=2)
    cfg["schedule"] = {
        "kind": "phased",
        "phases": [
            {"phase_id": "adapt_p1", "steps": 2, "mode": "logits", "soft_weight": 0.0, "hard_weight": 0.0, "learning_rate": 0.2},
            {"phase_id": "adapt_p2", "steps": 2, "mode": "soft", "soft_weight": 1.0, "hard_weight": 0.0, "learning_rate": 0.1},
        ],
        "adaptive_plateau": {
            "enabled": True,
            "patience": 1,
            "decay_factor": 0.5,
            "min_lr_multiplier": 0.1,
            "min_delta": 10.0,  # forces plateau decay on every step
        },
    }
    cont_dir = tmp_path / "n1_adapt_cont"
    r_cont = api.run(
        Request(operation="run", inputs={"output_dir": str(cont_dir)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_cont.run_status == RunStatus.COMPLETED
    expected_phases = ["adapt_p1", "adapt_p1", "adapt_p2", "adapt_p2"]
    expected_modes = ["logits", "logits", "soft", "soft"]
    for i in range(4):
        doc = json.loads((cont_dir / "opt_steps" / f"step_{i:06d}.json").read_text(encoding="utf-8"))
        assert doc["phase_id"] == expected_phases[i]
        assert doc["seq_rep_mode"] == expected_modes[i]

    # Direct RuntimeLoopHooks alignment guard: calling on_commit with opt_loss!=None and no cached S_t raises INTEGRITY
    parent_dir = tmp_path / "n1_adapt_parent"
    def _cp_at_start(_rid: str, rdir: Path) -> None:
        api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    r_p = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
        on_run_started=_cp_at_start,
    )
    snap_id = r_p.payload["snapshots"][0]["snapshot_id"]
    child_dir = tmp_path / "n1_adapt_child"
    r_c = api.resume(
        Request(operation="resume", inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)}),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_c.run_status == RunStatus.COMPLETED
    for i in range(4):
        doc = json.loads((child_dir / "opt_steps" / f"step_{i:06d}.json").read_text(encoding="utf-8"))
        assert doc["phase_id"] == expected_phases[i]
        assert doc["seq_rep_mode"] == expected_modes[i]

    # Direct RuntimeLoopHooks alignment guard: uncached S_t when opt_loss!=None must raise INTEGRITY, never guess S_{t+1}
    import types

    dummy_store = types.SimpleNamespace(
        save_distogram_artifact=lambda *a, **k: {"relpath": "artifacts/distograms/d.npz", "sha256": "0" * 64},
        write_commit=lambda *a, **k: None,
        write_opt_step=lambda *a, **k: None,
    )
    dummy_prepared = types.SimpleNamespace(state_statics={"s0": object()})
    dummy_proto = types.SimpleNamespace(eval_protocol_digest="e" * 64)
    dummy_tracker = types.SimpleNamespace(opt_history=())
    hooks_guard = runtime.RuntimeLoopHooks(
        store=dummy_store,  # type: ignore[arg-type]
        tracker=dummy_tracker,  # type: ignore[arg-type]
        optimizer=object(),  # type: ignore[arg-type]
        prepared=dummy_prepared,  # type: ignore[arg-type]
        eval_protocol=dummy_proto,  # type: ignore[arg-type]
        config_digest="c" * 64,
        input_digest="a" * 64,
        provenance={"source": "repair_runtime"},
        compatibility={},
        resumable=True,
        non_resumable_reasons=(),
        parent_ref=None,
        commit_distogram_refs={},
        t0_wall=0.0,
        initial_schedule_state=None,
    )
    fake_disto = types.SimpleNamespace(logits=np.zeros((4, 4, 64), dtype=np.float32))
    fake_eval = types.SimpleNamespace(
        commit_seq=1,
        source_step=1,
        distogram_refs={"s0": fake_disto},
        candidate=types.SimpleNamespace(seq_digest="s" * 64),
        eval_score=0.5,
    )
    fake_loop = types.SimpleNamespace(
        schedule_state=types.SimpleNamespace(step_index=1, phase_id="wrong_next")
    )
    with pytest.raises(HallucinationLabError) as ei_guard:
        hooks_guard.on_commit(fake_loop, fake_eval, opt_loss=0.1, opt_terms={"loss": 0.1})  # type: ignore[arg-type]
    assert ei_guard.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_guard.value.diagnostic.field == "schedule_state"


# ---------------------------------------------------------------------------
# allowed_aa_mask & per-VarId aa_bias coercion, float64 precision, and S_k resume
# ---------------------------------------------------------------------------

def test_n2_allowed_aa_mask_and_per_var_aa_bias_checkpoint_resume_full_state_and_special_varid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-var allowed_aa_mask + per-var aa_bias (with special legal VarId) round-trip losslessly across resume."""
    var_a = "binder.a/1"
    var_b = "binder_b"
    cfg = _make_two_var_config(steps=3, var_a=var_a, var_b=var_b)
    # Disallow AA index 0 ('A') and 1 ('C') for var_a, disallow index 2 ('D') for var_b
    mask_a = [[True] * 20 for _ in range(2)]
    for row in mask_a:
        row[0] = False
        row[1] = False
    mask_b = [[True] * 20 for _ in range(2)]
    for row in mask_b:
        row[2] = False
    bias_a = [[0.25 if j == 5 else -0.1 for j in range(20)] for _ in range(2)]
    bias_b = [[-0.2 if j == 3 else 0.15 for j in range(20)] for _ in range(2)]

    cfg["schedule"]["allowed_aa_mask"] = {var_a: mask_a, var_b: mask_b}
    cfg["schedule"]["aa_bias"] = {var_a: bias_a, var_b: bias_b}

    chk = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert chk.request_status == RequestStatus.DONE
    assert chk.payload["ok"] is True
    assert chk.payload["resumable"] is True

    # Continuous run
    cont_dir = tmp_path / "n2_cont"
    r_cont = api.run(
        Request(operation="run", inputs={"output_dir": str(cont_dir)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_cont.run_status == RunStatus.COMPLETED

    # Run with checkpoint at commit 1 (after step 0) + stop, then resume
    parent_dir = tmp_path / "n2_parent"
    _trigger_cp_stop_at_commit(monkeypatch, run_dir=parent_dir, target_commit_seq=1)
    r_parent = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_parent.run_status == RunStatus.STOPPED
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]

    # Verify restored S_k carries exact per-var mappings (incl. special legal VarId)
    bundle = storage.load_and_verify_snapshot(run_dir=parent_dir, snapshot_id=snap_id)
    assert isinstance(bundle.schedule_extra_arrays["aa_bias"], dict) or hasattr(bundle.schedule_extra_arrays["aa_bias"], "keys")
    assert set(bundle.schedule_extra_arrays["aa_bias"].keys()) == {var_a, var_b}
    assert set(bundle.schedule_extra_arrays["allowed_aa_mask"].keys()) == {var_a, var_b}

    child_dir = tmp_path / "n2_child"
    r_child = api.resume(
        Request(operation="resume", inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)}),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_child.run_status == RunStatus.COMPLETED

    # Verify full V/O/S/K/H continuity across commits [0..3] and mask enforcement
    for cseq in range(4):
        c_cont = json.loads((cont_dir / "commits" / f"commit_{cseq:06d}.json").read_text(encoding="utf-8"))
        c_ch = json.loads((child_dir / "commits" / f"commit_{cseq:06d}.json").read_text(encoding="utf-8"))
        assert c_ch["candidate"]["seq_digest"] == c_cont["candidate"]["seq_digest"]
        assert c_ch["eval_score"] == pytest.approx(c_cont["eval_score"], abs=1e-6)
        seq_a = c_ch["candidate"]["var_seqs"][var_a]
        seq_b = c_ch["candidate"]["var_seqs"][var_b]
        assert "A" not in seq_a and "C" not in seq_a
        assert "D" not in seq_b


def test_n2_aa_bias_float64_preserved_and_invalid_mask_bias_contract_before_destination(tmp_path: Path) -> None:
    """Explicit precision.param_dtype='float64' preserves aa_bias float64 without float32 truncation; invalid mask/bias fails CONTRACT > DESTINATION."""
    val_f64 = 1.0 + 1e-12
    pol_f64 = PrecisionPolicy(
        param_dtype="float64",
        model_weights_storage_dtype="float64",
        model_compute_dtype="float64",
        output_dtype="float64",
        loss_dtype="float64",
        matmul_precision="highest",
    )
    pol_f32 = PrecisionPolicy.fp32_verification()

    arr_f64 = api._coerce_aa_bias([val_f64] * 20, precision_policy=pol_f64)
    assert arr_f64.dtype == np.float64
    assert float(arr_f64[0]) == val_f64

    map_f64 = api._coerce_aa_bias({"binder": [[val_f64] * 20 for _ in range(4)]}, precision_policy=pol_f64)
    assert map_f64["binder"].dtype == np.float64
    assert float(map_f64["binder"][0, 0]) == val_f64

    arr_f32 = api._coerce_aa_bias([0.5] * 20, precision_policy=pol_f32)
    assert arr_f32.dtype == np.float32

    # End-to-end float64 run + checkpoint + resume preserves float64 aa_bias bit-exactly
    cfg_f64 = _make_base_config(steps=2)
    cfg_f64["precision"] = {
        "param_dtype": "float64",
        "model_weights_storage_dtype": "float64",
        "model_compute_dtype": "float64",
        "output_dtype": "float64",
        "loss_dtype": "float64",
        "matmul_precision": "highest",
    }
    cfg_f64["schedule"]["aa_bias"] = {"binder": [[val_f64] * 20 for _ in range(4)]}

    p_f64 = tmp_path / "n2_f64_parent"
    def _cp_start(_rid: str, rdir: Path) -> None:
        api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    r_p = api.run(
        Request(operation="run", inputs={"output_dir": str(p_f64)}, config=cfg_f64),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_f64),
        on_run_started=_cp_start,
    )
    assert r_p.run_status == RunStatus.COMPLETED
    snap_id = r_p.payload["snapshots"][0]["snapshot_id"]
    bundle = storage.load_and_verify_snapshot(run_dir=p_f64, snapshot_id=snap_id)
    saved_bias = bundle.schedule_extra_arrays["aa_bias"]["binder"]
    assert saved_bias.dtype == np.float64
    assert float(saved_bias[0, 0]) == val_f64

    c_f64 = tmp_path / "n2_f64_child"
    r_c = api.resume(
        Request(operation="resume", inputs={"run_dir": str(p_f64), "snapshot_id": snap_id, "output_dir": str(c_f64)}),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=pol_f64),
    )
    assert r_c.run_status == RunStatus.COMPLETED

    # Invalid unknown var_id in allowed_aa_mask must fail CONTRACT (4) BEFORE DESTINATION (3)
    bad_mask_cfg = _make_base_config(steps=2)
    bad_mask_cfg["schedule"]["allowed_aa_mask"] = {"nonexistent_var": [[True] * 20 for _ in range(4)]}
    existing_out = tmp_path / "existing_dest_n2"
    existing_out.mkdir()
    with pytest.raises(HallucinationLabError) as ei_chk:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=bad_mask_cfg),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert ei_chk.value.diagnostic.code == ErrorCode.CONTRACT

    with pytest.raises(HallucinationLabError) as ei_run:
        api.run(
            Request(operation="run", inputs={"output_dir": str(existing_out)}, config=bad_mask_cfg),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert ei_run.value.diagnostic.code == ErrorCode.CONTRACT


# ---------------------------------------------------------------------------
# allow_zero_design_vars=False strictly respected (CONTRACT > DESTINATION)
# ---------------------------------------------------------------------------

def test_n3_zero_design_vars_rejected_contract_before_destination_and_weights_while_score_allowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero design_vars rejected with CONTRACT before dir claim or weights load; independent score still succeeds."""
    cfg_zero = _make_zero_design_var_config(steps=2)

    # 1. check(run) -> CONTRACT (4)
    with pytest.raises(HallucinationLabError) as ei_chk:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_zero),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert ei_chk.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_chk.value.diagnostic.exit_code == 4

    # 2. run() with existing output_dir -> CONTRACT (4) beats DESTINATION (3), zero weights loading!
    existing_dir = tmp_path / "n3_existing_dir"
    existing_dir.mkdir()
    fake_weights = tmp_path / "fake_weights.bin"
    fake_weights.write_bytes(b"weights")
    cfg_zero_weights = copy.deepcopy(cfg_zero)
    cfg_zero_weights["model"]["weights_path"] = str(fake_weights)

    from hallucination_lab.core import af3_adapter

    load_called = {"count": 0}
    def _forbid_from_weights(*args: Any, **kwargs: Any) -> Any:
        load_called["count"] += 1
        raise AssertionError("AF3Adapter.from_weights must NOT be called before zero-design-vars CONTRACT check")

    monkeypatch.setattr(af3_adapter.AF3Adapter, "from_weights", classmethod(lambda cls, *a, **k: _forbid_from_weights(*a, **k)))
    with pytest.raises(HallucinationLabError) as ei_run_existing:
        api.run(
            Request(operation="run", inputs={"output_dir": str(existing_dir)}, config=cfg_zero_weights),
            extensions=_example_extensions(),
        )
    assert ei_run_existing.value.diagnostic.code == ErrorCode.CONTRACT
    assert load_called["count"] == 0

    # 3. run() with nonexistent output_dir -> CONTRACT (4) and does NOT create output_dir
    fresh_out = tmp_path / "n3_must_not_exist"
    with pytest.raises(HallucinationLabError) as ei_run_fresh:
        api.run(
            Request(operation="run", inputs={"output_dir": str(fresh_out)}, config=cfg_zero),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert ei_run_fresh.value.diagnostic.code == ErrorCode.CONTRACT
    assert not fresh_out.exists()

    # 4. CLI check --operation run with zero design_vars -> exit code 4 (CONTRACT > DESTINATION)
    from tests.m4_fixtures.configs import write_toml_config

    toml_path = write_toml_config(tmp_path / "zero_dv.toml", cfg_zero_weights)
    rc_zero, out_zero, err_zero = _run_cli_capture(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(existing_dir),
            "--loss-impl",
            "examples.m4_custom_extensions:build_contact_loss",
        ]
    )
    assert rc_zero == 4 and out_zero == "", f"rc={rc_zero}, err={err_zero}"
    err_zero_doc = json.loads(err_zero)
    assert err_zero_doc["error"]["code"] == "CONTRACT"
    assert load_called["count"] == 0

    # 5. Standalone score & check(score) MUST still succeed with zero design_vars!
    chk_score = api.check(
        Request(operation="check", inputs={"target_operation": "score"}, config=cfg_zero),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert chk_score.request_status == RequestStatus.DONE
    assert chk_score.payload["ok"] is True

    sc_rec = api.score(
        Request(operation="score", config=cfg_zero),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert sc_rec.request_status == RequestStatus.DONE
    assert sc_rec.run_id is None
    assert sc_rec.run_status is None
    assert np.isfinite(sc_rec.payload["eval_score"])


# ---------------------------------------------------------------------------
# Source directory isolation (zero source writes, INTEGRITY > DESTINATION)
# ---------------------------------------------------------------------------

def test_a1_destination_isolation_blocks_source_subtrees_and_symlinks_zero_source_writes(tmp_path: Path) -> None:
    """check(resume), resume, check(export), and export reject destinations inside source tree (incl. symlinks/'..')."""
    parent_dir = tmp_path / "a1_parent"

    def _cp_start(_rid: str, rdir: Path) -> None:
        api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    r_p = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=_make_base_config(steps=2)),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
        on_run_started=_cp_start,
    )
    assert r_p.run_status == RunStatus.COMPLETED
    snap_id = r_p.payload["snapshots"][0]["snapshot_id"]
    parent_hashes_before = _tree_hashes(parent_dir)

    ext_link = tmp_path / "symlink_to_parent"
    ext_link.symlink_to(parent_dir)

    forbidden_targets = [
        parent_dir,
        parent_dir / "nested_child",
        parent_dir / "a" / "b" / "c",
        parent_dir / "foo" / ".." / "nested_dotdot",
        ext_link / "via_symlink_child",
    ]
    for bad_out in forbidden_targets:
        with pytest.raises(HallucinationLabError) as ei_cr:
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "resume", "run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(bad_out)},
                ),
                extensions=_example_extensions(),
                adapter=_LoadedParamsOnlyAdapter(),
            )
        assert ei_cr.value.diagnostic.code == ErrorCode.DESTINATION

        with pytest.raises(HallucinationLabError) as ei_r:
            api.resume(
                Request(
                    operation="resume",
                    inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(bad_out)},
                ),
                extensions=_example_extensions(),
                adapter=_LoadedParamsOnlyAdapter(),
            )
        assert ei_r.value.diagnostic.code == ErrorCode.DESTINATION

        with pytest.raises(HallucinationLabError) as ei_ce:
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "export", "run_dir": str(parent_dir), "output_dir": str(bad_out)},
                )
            )
        assert ei_ce.value.diagnostic.code == ErrorCode.DESTINATION

    assert _tree_hashes(parent_dir) == parent_hashes_before

    # Sibling prefix directory MUST be allowed
    sibling_out = tmp_path / "a1_parent_resumed_sibling"
    chk_sib = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "resume", "run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(sibling_out)},
        ),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert chk_sib.request_status == RequestStatus.DONE
    assert chk_sib.payload["destination_checked"] is True
    assert _tree_hashes(parent_dir) == parent_hashes_before

    # INTEGRITY (tampered snapshot) MUST beat DESTINATION (output inside parent)
    tampered_parent = tmp_path / "a1_tampered_parent"
    import shutil

    shutil.copytree(parent_dir, tampered_parent)
    (tampered_parent / "snapshots" / snap_id / "rng_state.json").write_text('{"corrupt": true}\n', encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_int:
        api.resume(
            Request(
                operation="resume",
                inputs={"run_dir": str(tampered_parent), "snapshot_id": snap_id, "output_dir": str(tampered_parent / "inside")},
            ),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert ei_int.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# Authoritative commit point, post-replace faults, secondary failure,
#          and abnormal terminal control-request settlement
# ---------------------------------------------------------------------------

def test_a2_post_pointer_replace_faults_preserve_committed_terminal_and_never_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fault or SIGTERM immediately after os.replace(current.json) preserves committed COMPLETED without overwrite."""
    orig_fsync_dir = storage._fsync_dir

    for idx, fault_factory in enumerate(
        [
            lambda: OSError("Simulated post-replace dir fsync failure"),
            lambda: runtime._SignalInterrupted(signal.SIGTERM),
        ]
    ):
        run_dir = tmp_path / f"a2_post_replace_{idx}"
        fired = {"done": False}

        def _inject_post_replace(d: Path, *, _rd: Path = run_dir, _fired: dict[str, bool] = fired, _ff: Any = fault_factory) -> None:
            cur = _rd / "current.json"
            if d == _rd and cur.exists() and not _fired["done"]:
                doc = json.loads(cur.read_text(encoding="utf-8"))
                if doc.get("run_status") == "COMPLETED":
                    _fired["done"] = True
                    raise _ff()
            orig_fsync_dir(d)

        monkeypatch.setattr(storage, "_fsync_dir", _inject_post_replace)
        with pytest.raises(HallucinationLabError) as ei:
            api.run(
                Request(operation="run", inputs={"output_dir": str(run_dir)}, config=_make_base_config(steps=1)),
                extensions=_example_extensions(),
                adapter=_LoadedParamsOnlyAdapter(),
            )
        monkeypatch.setattr(storage, "_fsync_dir", orig_fsync_dir)
        assert fired["done"] is True
        assert ei.value.receipt is not None
        assert ei.value.receipt.request_status == RequestStatus.FAILED
        # Must reflect authoritative on-disk COMPLETED, NOT FAILED/INTERRUPTED
        assert ei.value.receipt.run_status == RunStatus.COMPLETED

        st = api.status(Request(operation="status", inputs={"run_dir": str(run_dir)}))
        assert st.run_status == RunStatus.COMPLETED
        assert st.payload["exportable"] is True
        term_revs = [
            p.name
            for p in sorted((run_dir / "revisions").glob("manifest_r*.json"))
            if json.loads(p.read_text(encoding="utf-8")).get("is_terminal")
        ]
        assert len(term_revs) == 1

    # Also test post-replace fault during a non-terminal RUNNING publish: abnormal FAILED must use next revision (no overwrite!)
    run_running_fault = tmp_path / "a2_running_post_replace"
    fired_run = {"done": False}

    def _inject_on_running_rev2(d: Path) -> None:
        cur = run_running_fault / "current.json"
        if d == run_running_fault and cur.exists() and not fired_run["done"]:
            doc = json.loads(cur.read_text(encoding="utf-8"))
            if doc.get("run_status") == "RUNNING" and int(doc.get("revision", 0)) == 2:
                fired_run["done"] = True
                raise OSError("Simulated fault right after RUNNING rev 2 pointer replace")
        orig_fsync_dir(d)

    monkeypatch.setattr(storage, "_fsync_dir", _inject_on_running_rev2)
    with pytest.raises(HallucinationLabError) as ei_r2:
        api.run(
            Request(operation="run", inputs={"output_dir": str(run_running_fault)}, config=_make_base_config(steps=1)),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    monkeypatch.setattr(storage, "_fsync_dir", orig_fsync_dir)
    assert fired_run["done"] is True
    assert ei_r2.value.receipt is not None
    assert ei_r2.value.receipt.run_status == RunStatus.FAILED
    rev2_doc = json.loads((run_running_fault / "revisions" / "manifest_r000002.json").read_text(encoding="utf-8"))
    rev3_doc = json.loads((run_running_fault / "revisions" / "manifest_r000003.json").read_text(encoding="utf-8"))
    assert rev2_doc["run_status"] == "RUNNING"
    assert rev3_doc["run_status"] == "FAILED"


def test_a2_secondary_abnormal_publish_failure_never_guesses_terminal_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When abnormal terminal publish fails, receipt reports actual committed disk state (RUNNING or None), never guessed FAILED/INTERRUPTED."""
    orig_pub = storage.JobStore.publish_revision

    # Case 1: RUNNING is already committed on disk; interrupt occurs, then abnormal publish fails -> receipt.run_status == RUNNING
    run_stay_running = tmp_path / "a2_secondary_fail_running"

    def _fail_abnormal(self: storage.JobStore, *args: Any, **kwargs: Any) -> tuple[int, str]:
        if kwargs.get("run_status") in (RunStatus.FAILED, RunStatus.INTERRUPTED):
            raise OSError("Simulated secondary publish failure")
        return orig_pub(self, *args, **kwargs)

    monkeypatch.setattr(storage.JobStore, "publish_revision", _fail_abnormal)
    with pytest.raises(HallucinationLabError) as ei_1:
        api.run(
            Request(operation="run", inputs={"output_dir": str(run_stay_running)}, config=_make_base_config(steps=2)),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(interrupt_on_call=2),
        )
    assert ei_1.value.receipt is not None
    assert ei_1.value.receipt.request_status == RequestStatus.FAILED
    assert ei_1.value.receipt.run_status == RunStatus.RUNNING
    assert ei_1.value.diagnostic.related_ids.get("terminal_publish_confirmed") == "false"
    cur_doc = json.loads((run_stay_running / "current.json").read_text(encoding="utf-8"))
    assert cur_doc["run_status"] == "RUNNING"

    # Case 2: Failure happens BEFORE first RUNNING manifest is published AND abnormal publish also fails -> receipt.run_status is None
    run_uncommitted = tmp_path / "a2_secondary_fail_uncommitted"
    orig_write_static = runtime._write_static_job_files

    def _fail_static(*args: Any, **kwargs: Any) -> None:
        raise OSError("Simulated static write failure before revision 1")

    monkeypatch.setattr(runtime, "_write_static_job_files", _fail_static)
    with pytest.raises(HallucinationLabError) as ei_2:
        api.run(
            Request(operation="run", inputs={"output_dir": str(run_uncommitted)}, config=_make_base_config(steps=1)),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    monkeypatch.setattr(runtime, "_write_static_job_files", orig_write_static)
    monkeypatch.setattr(storage.JobStore, "publish_revision", orig_pub)
    assert ei_2.value.receipt is not None
    assert ei_2.value.receipt.request_status == RequestStatus.FAILED
    assert ei_2.value.receipt.run_status is None
    assert not (run_uncommitted / "current.json").exists()

    # Case 3: Resume path with secondary abnormal publish failure -> receipt.run_status == RUNNING (matches disk)
    p_dir = tmp_path / "a2_res_parent"
    def _cp_start(_rid: str, rdir: Path) -> None:
        api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    rp = api.run(
        Request(operation="run", inputs={"output_dir": str(p_dir)}, config=_make_base_config(steps=2)),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
        on_run_started=_cp_start,
    )
    snap_id = rp.payload["snapshots"][0]["snapshot_id"]
    c_dir = tmp_path / "a2_res_child_sec_fail"
    monkeypatch.setattr(storage.JobStore, "publish_revision", _fail_abnormal)
    with pytest.raises(HallucinationLabError) as ei_3:
        api.resume(
            Request(operation="resume", inputs={"run_dir": str(p_dir), "snapshot_id": snap_id, "output_dir": str(c_dir)}),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(interrupt_on_call=1),
        )
    monkeypatch.setattr(storage.JobStore, "publish_revision", orig_pub)
    assert ei_3.value.receipt is not None
    assert ei_3.value.receipt.run_status == RunStatus.RUNNING
    assert json.loads((c_dir / "current.json").read_text(encoding="utf-8"))["run_status"] == "RUNNING"


def test_a3_abnormal_terminal_settles_pending_accepted_with_reason_and_preserves_confirmed_done(tmp_path: Path) -> None:
    """On INTERRUPTED and FAILED, pending ACCEPTED control requests are settled as FAILED with reason while confirmed DONE stays DONE."""
    for scenario, is_interrupt in [("interrupted", True), ("failed", False)]:
        run_dir = tmp_path / f"a3_{scenario}"
        ids: dict[str, str] = {}

        def _queue_initial_cp(_rid: str, rdir: Path, *, _ids: dict[str, str] = ids) -> None:
            rec = api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))
            _ids["done_cp"] = rec.payload["control_request_id"]

        adapter = _LoadedParamsOnlyAdapter()
        orig_fwd = adapter.forward
        calls = {"n": 0}

        def _fwd_queue_then_fault(
            *args: Any,
            _rd: Path = run_dir,
            _ids: dict[str, str] = ids,
            _calls: dict[str, int] = calls,
            _is_int: bool = is_interrupt,
            _orig: Any = orig_fwd,
            **kwargs: Any,
        ) -> Any:
            _calls["n"] += 1
            # Call 1 = commit 0 eager eval (after which poll_control executes initial checkpoint -> DONE).
            # Call 2 = step 0 traced forward: queue new pending checkpoint & stop, then fault!
            if _calls["n"] == 2:
                rec_cp2 = api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(_rd)}))
                rec_stop = api.stop(Request(operation="stop", inputs={"run_dir": str(_rd)}))
                _ids["pending_cp"] = rec_cp2.payload["control_request_id"]
                _ids["pending_stop"] = rec_stop.payload["control_request_id"]
                if _is_int:
                    raise runtime._SignalInterrupted(signal.SIGTERM)
                raise HallucinationLabError(
                    api._contract_err("step", "Simulated execution failure mid-step.").diagnostic
                )
            return _orig(*args, **kwargs)

        adapter.forward = _fwd_queue_then_fault  # type: ignore[method-assign]
        with pytest.raises(HallucinationLabError) as ei:
            api.run(
                Request(operation="run", inputs={"output_dir": str(run_dir)}, config=_make_base_config(steps=3)),
                extensions=_example_extensions(),
                adapter=adapter,
                on_run_started=_queue_initial_cp,
            )
        expected_run_status = RunStatus.INTERRUPTED if is_interrupt else RunStatus.FAILED
        expected_reason = "run_interrupted_before_control" if is_interrupt else "run_failed_before_control"
        assert ei.value.receipt is not None
        assert ei.value.receipt.run_status == expected_run_status

        st = api.status(Request(operation="status", inputs={"run_dir": str(run_dir)}))
        assert st.run_status == expected_run_status
        by_id = {r["request_id"]: r for r in st.payload["control_requests"]}

        # Previously confirmed checkpoint DONE must be preserved intact with snapshot_id
        assert by_id[ids["done_cp"]]["status"] == "DONE"
        assert by_id[ids["done_cp"]]["snapshot_id"] == st.payload["snapshots"][0]["snapshot_id"]

        # Unexecuted pending ACCEPTED requests must be settled as FAILED with explicit reason (never ACCEPTED or DONE)
        for pending_key in ("pending_cp", "pending_stop"):
            rec = by_id[ids[pending_key]]
            assert rec["status"] == "FAILED"
            assert rec["reason"] == expected_reason
            assert rec.get("resolved_at_utc")
            assert rec.get("manifest_revision") == st.payload["revision"]


# ---------------------------------------------------------------------------
# Error ordering (USAGE > sorted READ > CONFIG version > base > deferred CLI overrides)
# ---------------------------------------------------------------------------

def test_a4_error_precedence_usage_before_version_sorted_reads_and_deferred_cli_overrides(tmp_path: Path) -> None:
    """Enforce M1 §5 error ordering across Python API and CLI without secondary pipelines."""
    # 1. Invocation form (USAGE) beats Request.version (CONFIG)
    with pytest.raises(HallucinationLabError) as ei_op:
        api.execute(Request(operation="no_such_op", version=99))
    assert ei_op.value.diagnostic.code == ErrorCode.USAGE
    assert ei_op.value.diagnostic.field == "operation"

    with pytest.raises(HallucinationLabError) as ei_req:
        api.run(Request(operation="run", version=99, inputs={}))
    assert ei_req.value.diagnostic.code == ErrorCode.USAGE

    # 2. Top-level READ beats Request.version (CONFIG)
    with pytest.raises(HallucinationLabError) as ei_read_ver:
        api.run(
            Request(
                operation="run",
                version=99,
                inputs={"config_path": str(tmp_path / "missing.toml"), "output_dir": str(tmp_path / "out")},
            )
        )
    assert ei_read_ver.value.diagnostic.code == ErrorCode.READ
    assert ei_read_ver.value.diagnostic.field == "inputs.config_path"

    # 3. Request.version (CONFIG) beats base config unknown keys
    with pytest.raises(HallucinationLabError) as ei_ver_cfg:
        api.run(
            Request(
                operation="run",
                version=99,
                inputs={"output_dir": str(tmp_path / "out")},
                config={"version": 1, "unknown_section": {}},
            )
        )
    assert ei_ver_cfg.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_ver_cfg.value.diagnostic.field == "version"
    assert ei_ver_cfg.value.diagnostic.phase == "config.version"

    # 4. Same READ stage sorts declared top-level paths lexicographically (inputs.candidate_path < inputs.config_path)
    for op_call in (
        lambda: api.score(
            Request(
                operation="score",
                inputs={"config_path": str(tmp_path / "m_cfg.toml"), "candidate_path": str(tmp_path / "m_cand.json")},
            )
        ),
        lambda: api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "score",
                    "config_path": str(tmp_path / "m_cfg.toml"),
                    "candidate_path": str(tmp_path / "m_cand.json"),
                },
            )
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei_sort:
            op_call()
        assert ei_sort.value.diagnostic.code == ErrorCode.READ
        assert ei_sort.value.diagnostic.field == "inputs.candidate_path"

    # 5. Same READ stage inside problem config sorts external file paths lexicographically
    cfg_multi_msa = _make_base_config(steps=1)
    cfg_multi_msa["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(tmp_path / "missing_unpaired.a3m")
    cfg_multi_msa["problem"]["states"][0]["chains"][0]["paired_msa_path"] = str(tmp_path / "missing_paired.a3m")
    with pytest.raises(HallucinationLabError) as ei_msa:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_multi_msa),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert ei_msa.value.diagnostic.code == ErrorCode.READ
    assert ei_msa.value.diagnostic.field == "problem.states[0].chains[0].paired_msa_path"

    # 6. CLI broken --set literal deferred to config.overrides:
    # 6a. Missing --config + broken --set -> READ (3)
    rc_missing, out_m, err_m = _run_cli_capture(
        ["run", "--config", str(tmp_path / "no_cfg.toml"), "--output", str(tmp_path / "o"), "--set", "run.root_seed=["]
    )
    assert rc_missing == 3 and out_m == ""
    err_doc_m = json.loads(err_m)
    assert err_doc_m["error"]["code"] == "READ"

    # 6b. Unsupported version in --config + broken --set -> CONFIG version (2, phase=config.version)
    bad_ver_toml = tmp_path / "bad_ver.toml"
    bad_ver_toml.write_text("version = 99\nunknown_key = 1\n", encoding="utf-8")
    rc_ver, out_v, err_v = _run_cli_capture(
        ["run", "--config", str(bad_ver_toml), "--output", str(tmp_path / "o"), "--set", "run.root_seed=["]
    )
    assert rc_ver == 2 and out_v == ""
    err_doc_v = json.loads(err_v)
    assert err_doc_v["error"]["code"] == "CONFIG"
    assert err_doc_v["error"]["field"] == "version"
    assert err_doc_v["error"]["phase"] == "config.version"

    # 6c. Valid base --config + broken --set -> CONFIG overrides (2, phase=config.overrides)
    valid_toml = tmp_path / "valid_min.toml"
    valid_toml.write_text(
        """version = 1
[run]
root_seed = 7
[problem]
aa_alphabet = ["A","C","D","E","F","G","H","I","K","L","M","N","P","Q","R","S","T","V","W","Y"]
[problem.design_vars]
binder = 4
[[problem.states]]
state_id = "s0"
[[problem.states.chains]]
chain_id = "A"
kind = "protein"
length = 4
[[problem.states.design_bindings]]
var_id = "binder"
var_indices = [0, 1, 2, 3]
chain_id = "A"
residue_indices = [0, 1, 2, 3]
[schedule]
kind = "constant"
total_steps = 1
[loss]
id = "unit.dummy"
[optimizer]
id = "hallucination_lab.sgd"
""",
        encoding="utf-8",
    )
    rc_ovr, out_o, err_o = _run_cli_capture(
        ["check", "--operation", "run", "--config", str(valid_toml), "--set", "run.root_seed=["]
    )
    assert rc_ovr == 2 and out_o == ""
    err_doc_o = json.loads(err_o)
    assert err_doc_o["error"]["code"] == "CONFIG"
    assert err_doc_o["error"]["field"] == "run.root_seed"
    assert err_doc_o["error"]["phase"] == "config.overrides"


# ---------------------------------------------------------------------------
# Canonical init_vars blob path, verified original copy on resume,
#     and recursive Receipt payload immutability
# ---------------------------------------------------------------------------

def test_a6_original_init_vars_blob_canonical_path_verified_on_resume_and_receipt_immutability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """init_vars_blob_rel uses artifacts/problem_blobs/<sha>.bin, resume verifies & copies original V_0 blob (not V_k), and Receipts are deeply immutable."""
    v0_init = np.arange(80, dtype=np.float32).reshape(4, 20) * 0.05
    iv_file = tmp_path / "orig_init_vars.npz"
    np.savez(iv_file, binder=v0_init)
    orig_bytes = iv_file.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    expected_rel = f"artifacts/problem_blobs/{orig_sha}.bin"

    cfg = _make_base_config(steps=3)
    cfg["problem"]["init_mode"] = "explicit"
    cfg["problem"]["init_vars_path"] = str(iv_file)

    parent_dir = tmp_path / "a6_parent"
    _trigger_cp_stop_at_commit(monkeypatch, run_dir=parent_dir, target_commit_seq=1)
    r_parent = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_parent.run_status == RunStatus.STOPPED
    p_spec = json.loads((parent_dir / "config" / "problem_spec.json").read_text(encoding="utf-8"))
    assert p_spec["init_vars_blob_rel"] == expected_rel
    assert (parent_dir / expected_rel).exists()
    assert (parent_dir / expected_rel).read_bytes() == orig_bytes

    # Deep Receipt immutability check
    with pytest.raises(TypeError):
        r_parent.payload["snapshots"][0]["snapshot_id"] = "mutated"  # type: ignore[index]
    assert isinstance(r_parent.payload["snapshots"], tuple)
    serialized = receipt_to_dict(r_parent)
    serialized["payload"]["snapshots"][0]["snapshot_id"] = "mutated_copy"
    assert r_parent.payload["snapshots"][0]["snapshot_id"] != "mutated_copy"
    json.dumps(serialized, allow_nan=False)

    # Confirm V_1 in snapshot actually moved away from V_0 so we prove child blob is original V_0, not V_1
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]
    bundle = storage.load_and_verify_snapshot(run_dir=parent_dir, snapshot_id=snap_id)
    v1_arr = np.asarray(bundle.design_vars_arrays["binder"], dtype=np.float32)
    assert not np.allclose(v1_arr, v0_init)

    # Resume -> child must copy original init_vars blob byte-for-byte
    child_dir = tmp_path / "a6_child"
    def _cp_child_start(_rid: str, rdir: Path) -> None:
        api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    r_child = api.resume(
        Request(operation="resume", inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)}),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
        on_run_started=_cp_child_start,
    )
    assert r_child.run_status == RunStatus.COMPLETED
    c_spec = json.loads((child_dir / "config" / "problem_spec.json").read_text(encoding="utf-8"))
    assert c_spec["init_vars_blob_rel"] == expected_rel
    assert (child_dir / expected_rel).exists()
    assert (child_dir / expected_rel).read_bytes() == orig_bytes
    with np.load(child_dir / expected_rel, allow_pickle=False) as loaded_npz:
        np.testing.assert_array_equal(loaded_npz["binder"], v0_init)
    st_child = api.status(Request(operation="status", inputs={"run_dir": str(child_dir)}))
    assert st_child.run_status == RunStatus.COMPLETED

    # Multi-hop resume from child snapshot also preserves original blob
    child_snap_id = r_child.payload["snapshots"][0]["snapshot_id"]
    grandchild_dir = tmp_path / "a6_grandchild"
    r_gc = api.resume(
        Request(operation="resume", inputs={"run_dir": str(child_dir), "snapshot_id": child_snap_id, "output_dir": str(grandchild_dir)}),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_gc.run_status == RunStatus.COMPLETED
    assert (grandchild_dir / expected_rel).read_bytes() == orig_bytes

    # Tampering/deleting original init_vars blob in parent must fail INTEGRITY (4) BEFORE DESTINATION (3)
    import shutil

    bad_parent = tmp_path / "a6_missing_blob_parent"
    shutil.copytree(parent_dir, bad_parent)
    (bad_parent / expected_rel).unlink()
    existing_dest = tmp_path / "a6_existing_dest"
    existing_dest.mkdir()
    with pytest.raises(HallucinationLabError) as ei_miss:
        api.resume(
            Request(operation="resume", inputs={"run_dir": str(bad_parent), "snapshot_id": snap_id, "output_dir": str(existing_dest)}),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert ei_miss.value.diagnostic.code == ErrorCode.INTEGRITY
