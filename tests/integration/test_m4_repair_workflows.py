"""Cross-module public API/CLI integration regressions for M4 repair-v5 (CPU-only).

Independently verifies that all 10 repair items are wired end-to-end across
contracts/storage, api/runtime, and config/reports/cli through real public Python API and
CLI entrypoints, reusing ``tests/m4_fixtures`` without building a parallel framework.

Also dry-runs the exact verification helpers from ``tests/integration/test_m4_real_af3.py``
against real CPU runs so GPU workflow assertions are validated before ops GPU execution.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pytest

from hallucination_lab import (
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    Request,
    RequestStatus,
    RunStatus,
    api,
    receipt_to_dict,
    storage,
)
from hallucination_lab.core.alphabet import AA_ALPHABET_AF3
from tests.integration import test_m4_real_af3 as af3_test_mod
from tests.m4_fixtures.adapter import ContractCpuAdapter, LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import (
    assert_diagnostic_redacted,
    make_compact_single_state_config,
    make_zero_var_score_config,
    snapshot_tree_hashes,
    write_toml_config,
)

SOURCE_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = SOURCE_ROOT / "src"

PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"
CPU_FP64_ATOL = 1e-12


def _cpu_subprocess_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    py_paths = [str(SRC_DIR), str(SOURCE_ROOT)]
    existing_pp = env.get("PYTHONPATH", "")
    if existing_pp:
        py_paths.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    if extra:
        env.update(extra)
    return env


def _run_real_cli(
    cli_args: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout_s: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "hallucination_lab", *cli_args],
        cwd=str(cwd or SOURCE_ROOT),
        env=_cpu_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=timeout_s,
    )


def _run_worker_cli(
    cli_args: Sequence[str],
    *,
    adapter_spec: Mapping[str, Any] | None = None,
    cwd: Path | None = None,
    on_run_started_ready: Path | None = None,
    on_run_started_release: Path | None = None,
    timeout_s: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        "-m",
        "tests.m4_fixtures.cli_worker",
        "--adapter-spec",
        json.dumps(dict(adapter_spec or {})),
    ]
    if on_run_started_ready is not None:
        cmd.extend(["--on-run-started-ready", str(on_run_started_ready)])
    if on_run_started_release is not None:
        cmd.extend(["--on-run-started-release", str(on_run_started_release)])
    cmd.append("--")
    cmd.extend(cli_args)
    return subprocess.run(
        cmd,
        cwd=str(cwd or SOURCE_ROOT),
        env=_cpu_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=timeout_s,
    )


def _spawn_worker_cli(
    cli_args: Sequence[str],
    *,
    adapter_spec: Mapping[str, Any] | None = None,
    cwd: Path | None = None,
    on_run_started_ready: Path | None = None,
    on_run_started_release: Path | None = None,
) -> subprocess.Popen[str]:
    cmd = [
        sys.executable,
        "-m",
        "tests.m4_fixtures.cli_worker",
        "--adapter-spec",
        json.dumps(dict(adapter_spec or {})),
    ]
    if on_run_started_ready is not None:
        cmd.extend(["--on-run-started-ready", str(on_run_started_ready)])
    if on_run_started_release is not None:
        cmd.extend(["--on-run-started-release", str(on_run_started_release)])
    cmd.append("--")
    cmd.extend(cli_args)
    return subprocess.Popen(
        cmd,
        cwd=str(cwd or SOURCE_ROOT),
        env=_cpu_subprocess_env(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _strip_known_jax_cpu_plugin_stderr_warning(raw: str) -> str:
    """Strip ONLY the benign JAX CPU-mode CUDA plugin init warning when CUDA_VISIBLE_DEVICES=""."""
    lines = raw.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith(
            "Jax plugin configuration error: Exception when calling jax_plugins.xla_cuda12.initialize()"
        ):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("RuntimeError:") and not lines[j].lstrip().startswith("{"):
                j += 1
            if j < len(lines) and lines[j].startswith("RuntimeError:") and "CUDA_ERROR_NO_DEVICE" in lines[j]:
                i = j + 1
                continue
        out.append(lines[i])
        i += 1
    return "".join(out)


def _parse_single_json(raw: str) -> dict[str, Any]:
    text = _strip_known_jax_cpu_plugin_stderr_warning(raw).strip()
    assert text, "Expected JSON document"
    obj, end_idx = json.JSONDecoder().raw_decode(text)
    assert not text[end_idx:].strip(), f"Trailing output after JSON: {text[end_idx:]!r}"
    assert isinstance(obj, dict)
    return obj


def _wait_for_file(path: Path, *, timeout_s: float = 45.0, proc: subprocess.Popen[Any] | None = None) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if proc is not None and proc.poll() is not None:
            out, err = proc.communicate(timeout=5.0)
            raise AssertionError(f"Worker exited prematurely (rc={proc.returncode}) before {path}:\n{out}\n{err}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for barrier file {path}")
        time.sleep(0.02)


def _tree_entries(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


# ---------------------------------------------------------------------------
# 1. Per-VarId mask/bias + explicit float64 + original init_vars blob
#    + cross-process CLI resume + recursive Receipt immutability
# ---------------------------------------------------------------------------


def test_repair_n2_a6_mask_per_var_bias_init_blob_cross_process_resume_and_fp64(tmp_path: Path) -> None:
    """End-to-end cross-module workflow: config -> API/CLI check/run -> snapshot -> cross-process resume -> export."""
    var_a = "kind"     # tricky legal VarId colliding with internal layout metadata keys
    var_b = "v_a/1"    # tricky legal VarId containing '/'

    init_a = np.linspace(-0.3, 0.4, 40, dtype=np.float64).reshape(2, 20)
    init_b = np.linspace(0.2, -0.5, 40, dtype=np.float64).reshape(2, 20)
    init_npz = tmp_path / "explicit_init_v0.npz"
    np.savez(init_npz, **{var_a: init_a, var_b: init_b})
    orig_blob_bytes = init_npz.read_bytes()
    orig_blob_sha = hashlib.sha256(orig_blob_bytes).hexdigest()
    expected_blob_rel = f"artifacts/problem_blobs/{orig_blob_sha}.bin"

    # Allow only AA indices 0..3 for var_a and 4..7 for var_b
    mask_a = [[j < 4 for j in range(20)] for _ in range(2)]
    mask_b = [[4 <= j < 8 for j in range(20)] for _ in range(2)]
    allowed_set_a = {AA_ALPHABET_AF3[j] for j in range(4)}
    allowed_set_b = {AA_ALPHABET_AF3[j] for j in range(4, 8)}

    # Explicit float64 bias value that float32 cannot represent faithfully
    fp64_marker = 1.0 + 1e-10
    assert float(np.float32(fp64_marker)) != fp64_marker
    bias_a = [[fp64_marker if j == 0 else -0.15 for j in range(20)] for _ in range(2)]
    bias_b = [[0.5 + 1e-10 if j == 5 else 0.05 for j in range(20)] for _ in range(2)]

    cfg = make_compact_single_state_config(
        total_steps=4,
        precision_preset="fp64_unit",
        eval_rng_policy="per_step",
        learning_rate=0.9,
    )
    cfg["problem"]["init_mode"] = "explicit"
    cfg["problem"].pop("init_sequences", None)
    cfg["problem"].pop("init_sequence_logit", None)
    cfg["problem"]["init_vars_path"] = str(init_npz)
    cfg["problem"]["design_vars"] = {var_a: 2, var_b: 2}
    cfg["problem"]["states"][0]["design_bindings"] = [
        {"var_id": var_a, "var_indices": [0, 1], "chain_id": "A", "residue_indices": [1, 2]},
        {"var_id": var_b, "var_indices": [0, 1], "chain_id": "A", "residue_indices": [3, 4]},
    ]
    for ph in cfg["schedule"]["phases"]:
        ph["allowed_aa_mask"] = {var_a: mask_a, var_b: mask_b}
        ph["aa_bias"] = {var_a: bias_a, var_b: bias_b}

    toml_path = write_toml_config(tmp_path / "n2_a6_fp64.toml", cfg)
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    # Negative CONTRACT > DESTINATION checks for bad mask var_id / bad per-var bias shape
    existing_dest = tmp_path / "already_exists_n2"
    existing_dest.mkdir()
    bad_mask_cfg = copy.deepcopy(cfg)
    bad_mask_cfg["schedule"]["phases"][0]["allowed_aa_mask"] = {"unknown_var": mask_a}
    with pytest.raises(HallucinationLabError) as ei_bm:
        api.run(
            Request(operation="run", inputs={"output_dir": str(existing_dest)}, config=bad_mask_cfg),
            extensions=exts,
            adapter=LoadedParamsShapedCpuAdapter(precision_policy=api.PrecisionPolicy.fp64_unit()),
        )
    assert ei_bm.value.diagnostic.code == ErrorCode.CONTRACT

    bad_bias_cfg = copy.deepcopy(cfg)
    bad_bias_cfg["schedule"]["phases"][0]["aa_bias"] = {var_a: [[0.0] * 20 for _ in range(3)]}
    with pytest.raises(HallucinationLabError) as ei_bb:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "output_dir": str(existing_dest)},
                config=bad_bias_cfg,
            ),
            extensions=exts,
            adapter=LoadedParamsShapedCpuAdapter(precision_policy=api.PrecisionPolicy.fp64_unit()),
        )
    assert ei_bb.value.diagnostic.code == ErrorCode.CONTRACT

    # Positive check(run) via Python API (and recursive Receipt immutability) + real CLI
    chk_rec = api.check(
        Request(operation="check", inputs={"target_operation": "run", "config_path": str(toml_path)}),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(precision_policy=api.PrecisionPolicy.fp64_unit()),
    )
    assert chk_rec.request_status == RequestStatus.DONE
    assert chk_rec.payload["ok"] is True
    assert chk_rec.payload["resumable"] is True
    with pytest.raises(TypeError):
        chk_rec.payload["extensions"]["opt_loss"]["id"] = "mutated"  # type: ignore[index]

    p_chk = _run_worker_cli(
        ["check", "--operation", "run", "--config", str(toml_path), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp64_unit"},
    )
    assert p_chk.returncode == 0, f"CLI check failed:\n{p_chk.stdout}\n{p_chk.stderr}"
    assert _parse_single_json(p_chk.stdout)["payload"]["resumable"] is True

    # Continuous Run A via real CLI subprocess
    run_a = tmp_path / "run_a_continuous"
    p_a = _run_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_a), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp64_unit"},
    )
    assert p_a.returncode == 0, f"Run A failed:\n{p_a.stdout}\n{p_a.stderr}"
    d_a = _parse_single_json(p_a.stdout)
    assert d_a["run_status"] == "COMPLETED"
    assert d_a["payload"]["num_commits"] == 5

    # Mid-run Run B via real CLI subprocess paused at eager call 3 (commit 2), external CLI checkpoint + stop
    run_b = tmp_path / "run_b_stopped"
    ready_b = tmp_path / "run_b.ready"
    release_b = tmp_path / "run_b.release"
    proc_b = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_b), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={
            "adapter_shape": "loaded_params",
            "precision_preset": "fp64_unit",
            "pause_on_eager_call": 3,
            "ready_file": str(ready_b),
            "release_file": str(release_b),
        },
    )
    try:
        _wait_for_file(ready_b, proc=proc_b)
        p_cp = _run_real_cli(["checkpoint", "--run-dir", str(run_b)])
        assert p_cp.returncode == 0, f"checkpoint failed:\n{p_cp.stdout}\n{p_cp.stderr}"
        p_st = _run_real_cli(["stop", "--run-dir", str(run_b)])
        assert p_st.returncode == 0, f"stop failed:\n{p_st.stdout}\n{p_st.stderr}"
        release_b.write_text("go\n", encoding="utf-8")
        out_b, err_b = proc_b.communicate(timeout=120.0)
        assert proc_b.returncode == 0, f"Run B failed:\n{out_b}\n{err_b}"
        d_b = _parse_single_json(out_b)
    finally:
        if proc_b.poll() is None:
            proc_b.kill()
            proc_b.wait(timeout=5.0)

    assert d_b["run_status"] == "STOPPED"
    snaps_b = d_b["payload"]["snapshots"]
    assert len(snaps_b) == 1
    snap_id = snaps_b[0]["snapshot_id"]
    snap_k = int(snaps_b[0]["commit_seq"])
    assert 0 < snap_k < 4

    # Verify canonical init_vars blob + exact float64 aa_bias & bool allowed_aa_mask in snapshot
    b_prob_spec = json.loads((run_b / "config" / "problem_spec.json").read_text(encoding="utf-8"))
    assert b_prob_spec["init_vars_blob_rel"] == expected_blob_rel
    assert (run_b / expected_blob_rel).read_bytes() == orig_blob_bytes

    snap_bundle = storage.load_and_verify_snapshot(run_dir=run_b, snapshot_id=snap_id)
    assert not np.allclose(snap_bundle.design_vars_arrays[var_a], init_a)
    restored_bias = snap_bundle.schedule_extra_arrays["aa_bias"]
    restored_mask = snap_bundle.schedule_extra_arrays["allowed_aa_mask"]
    assert str(restored_bias[var_a].dtype) == "float64"
    assert float(restored_bias[var_a][0, 0]) == fp64_marker
    assert str(restored_mask[var_b].dtype) == "bool"
    assert restored_mask[var_b].shape == (2, 20)

    # Cross-process CLI resume into Run C
    run_b_before = snapshot_tree_hashes(run_b)
    run_c = tmp_path / "run_c_resumed"
    p_c = _run_worker_cli(
        [
            "resume",
            "--run-dir",
            str(run_b),
            "--snapshot-id",
            snap_id,
            "--output",
            str(run_c),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp64_unit"},
    )
    assert p_c.returncode == 0, f"Run C resume failed:\n{p_c.stdout}\n{p_c.stderr}"
    d_c = _parse_single_json(p_c.stdout)
    assert d_c["run_status"] == "COMPLETED"
    assert d_c["payload"]["num_commits"] == 5
    assert snapshot_tree_hashes(run_b) == run_b_before

    # Verify original V_0 init_vars blob carried verbatim into resumed child (never V_k!)
    c_prob_spec = json.loads((run_c / "config" / "problem_spec.json").read_text(encoding="utf-8"))
    assert c_prob_spec["init_vars_blob_rel"] == expected_blob_rel
    assert (run_c / expected_blob_rel).read_bytes() == orig_blob_bytes

    # Verify fp64 continuity (commits + opt_steps) and allowed_aa_mask enforcement across all commits
    hist_a = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_a / "commits").glob("commit_*.json"))]
    hist_c = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_c / "commits").glob("commit_*.json"))]
    for ca, cc in zip(hist_a, hist_c):
        assert ca["candidate"]["seq_digest"] == cc["candidate"]["seq_digest"]
        assert abs(float(ca["eval_score"]) - float(cc["eval_score"])) <= CPU_FP64_ATOL
        assert set(cc["candidate"]["var_seqs"][var_a]).issubset(allowed_set_a)
        assert set(cc["candidate"]["var_seqs"][var_b]).issubset(allowed_set_b)

    opt_a = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_a / "opt_steps").glob("step_*.json"))]
    opt_c = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_c / "opt_steps").glob("step_*.json"))]
    assert len(opt_a) == len(opt_c) == 4
    for oa, oc in zip(opt_a, opt_c):
        assert abs(float(oa["opt_loss"]) - float(oc["opt_loss"])) <= CPU_FP64_ATOL
        for vid in (var_a, var_b):
            assert abs(float(oa["grad_record"]["grad_norms"][vid]) - float(oc["grad_record"]["grad_norms"][vid])) <= CPU_FP64_ATOL

    # Public status & export on resumed Run C succeed; recursive Receipt immutability verified on API receipts
    st_rec = api.status(Request(operation="status", inputs={"run_dir": str(run_c)}))
    assert st_rec.run_status == RunStatus.COMPLETED
    with pytest.raises(TypeError):
        st_rec.payload["final"]["candidate_eval"]["candidate"]["var_seqs"][var_a] = "XX"  # type: ignore[index]
    st_dict = receipt_to_dict(st_rec)
    st_dict["payload"]["final"]["candidate_eval"]["candidate"]["var_seqs"][var_a] = "XX"
    assert st_rec.payload["final"]["candidate_eval"]["candidate"]["var_seqs"][var_a] != "XX"
    json.dumps(st_dict, allow_nan=False)

    exp_c = tmp_path / "exp_c_n2_a6"
    exp_rec = api.export(Request(operation="export", inputs={"run_dir": str(run_c), "output_dir": str(exp_c)}))
    assert exp_rec.request_status == RequestStatus.DONE
    with pytest.raises(TypeError):
        exp_rec.payload["files"]["summary.json"] = "0" * 64  # type: ignore[index]

    # Deleting original init_vars blob in parent copy -> INTEGRITY (4) BEFORE DESTINATION (3) on CLI resume/status/export
    tampered_b = tmp_path / "run_b_missing_blob"
    shutil.copytree(run_b, tampered_b)
    (tampered_b / expected_blob_rel).unlink()

    p_res_bad = _run_worker_cli(
        [
            "resume",
            "--run-dir",
            str(tampered_b),
            "--snapshot-id",
            snap_id,
            "--output",
            str(existing_dest),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp64_unit"},
    )
    assert p_res_bad.returncode == 4 and _parse_single_json(p_res_bad.stderr)["error"]["code"] == "INTEGRITY"

    p_st_bad = _run_real_cli(["status", "--run-dir", str(tampered_b)])
    assert p_st_bad.returncode == 4 and _parse_single_json(p_st_bad.stderr)["error"]["code"] == "INTEGRITY"

    p_exp_bad = _run_real_cli(["export", "--run-dir", str(tampered_b), "--output", str(existing_dest)])
    assert p_exp_bad.returncode == 4 and _parse_single_json(p_exp_bad.stderr)["error"]["code"] == "INTEGRITY"


# ---------------------------------------------------------------------------
# 2. True executed S_t schedule metadata (phased + explicit terminal +
#    adaptive plateau + resume) AND dry-run of test_m4_real_af3.py helpers
# ---------------------------------------------------------------------------


def test_repair_n1_executed_schedule_metadata_phased_explicit_adaptive_and_af3_helpers(tmp_path: Path) -> None:
    """Verify executed S_t metadata across phased/explicit/adaptive/resume and dry-run real-AF3 helper code."""
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    # 2A: Phased 2-logits (dynamic_argmax, recycle=0) + 2-hard (fixed_x, recycle=1) + terminal_rule="explicit"
    cfg = make_compact_single_state_config(total_steps=4, precision_preset="fp32_verification", learning_rate=0.6)
    cfg["schedule"] = {
        "kind": "phased",
        "terminal_rule": "explicit",
        "phases": [
            {
                "phase_id": "stage1_logits",
                "steps": 2,
                "mode": "logits",
                "alpha": 2.0,
                "temperature": 1.0,
                "soft_weight": 0.0,
                "hard_weight": 0.0,
                "atomic_feature_mode": "dynamic_argmax",
                "recycle_count": 0,
                "learning_rate": 0.6,
            },
            {
                "phase_id": "stage2_soft_hard",
                "steps": 2,
                "mode": "hard",
                "alpha": 1.5,
                "temperature": 0.5,
                "soft_weight": 0.7,
                "hard_weight": 0.3,
                "atomic_feature_mode": "fixed_x",
                "recycle_count": 1,
                "learning_rate": 0.6,
            },
        ],
        "terminal_spec": {
            "phase_id": "explicit_terminal",
            "mode": "hard",
            "alpha": 1.0,
            "temperature": 0.2,
            "soft_weight": 0.0,
            "hard_weight": 1.0,
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 2,
            "learning_rate": 0.1,
        },
    }
    expected_steps = af3_test_mod._expected_schedule_steps_from_config(cfg)
    assert [
        (s["source_step"], s["phase_id"], s["seq_rep_mode"], s["atomic_feature_mode"], s["recycle_count"])
        for s in expected_steps
    ] == [
        (0, "stage1_logits", "logits", "dynamic_argmax", 0),
        (1, "stage1_logits", "logits", "dynamic_argmax", 0),
        (2, "stage2_soft_hard", "hard", "fixed_x", 1),
        (3, "stage2_soft_hard", "hard", "fixed_x", 1),
    ]
    toml_path = write_toml_config(tmp_path / "n1_phased.toml", cfg)

    run_a = tmp_path / "n1_run_a"
    p_a = _run_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_a), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
    )
    assert p_a.returncode == 0, f"Run A failed:\n{p_a.stdout}\n{p_a.stderr}"

    # Pause at eager call 3 (commit 2 = exact phase boundary between stage1_logits & stage2_soft_hard!)
    run_b = tmp_path / "n1_run_b"
    ready_b = tmp_path / "n1_b.ready"
    release_b = tmp_path / "n1_b.release"
    proc_b = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_b), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={
            "adapter_shape": "loaded_params",
            "precision_preset": "fp32_verification",
            "pause_on_eager_call": 3,
            "ready_file": str(ready_b),
            "release_file": str(release_b),
        },
    )
    try:
        _wait_for_file(ready_b, proc=proc_b)
        assert _run_real_cli(["checkpoint", "--run-dir", str(run_b)]).returncode == 0
        assert _run_real_cli(["stop", "--run-dir", str(run_b)]).returncode == 0
        release_b.write_text("go\n", encoding="utf-8")
        out_b, err_b = proc_b.communicate(timeout=120.0)
        assert proc_b.returncode == 0, f"Run B failed:\n{out_b}\n{err_b}"
        d_b = _parse_single_json(out_b)
    finally:
        if proc_b.poll() is None:
            proc_b.kill()
            proc_b.wait(timeout=5.0)

    snap_id = d_b["payload"]["snapshots"][0]["snapshot_id"]
    snap_k = int(d_b["payload"]["snapshots"][0]["commit_seq"])
    num_b_commits = int(d_b["payload"]["num_commits"])
    assert 0 < snap_k < 4

    run_c = tmp_path / "n1_run_c"
    p_c = _run_worker_cli(
        [
            "resume",
            "--run-dir",
            str(run_b),
            "--snapshot-id",
            snap_id,
            "--output",
            str(run_c),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
    )
    assert p_c.returncode == 0, f"Run C failed:\n{p_c.stdout}\n{p_c.stderr}"

    # Dry-run exact test_m4_real_af3.py verification helpers on Run A, Run B, Run C, and both JSON/Markdown exports!
    opt_a = af3_test_mod._load_and_verify_opt_steps(
        run_a, expected_steps, expected_count=4, expected_var_ids=("v_core",), label="n1_run_a"
    )
    af3_test_mod._load_and_verify_opt_steps(
        run_b, expected_steps, expected_count=num_b_commits - 1, expected_var_ids=("v_core",), label="n1_run_b"
    )
    opt_c = af3_test_mod._load_and_verify_opt_steps(
        run_c, expected_steps, expected_count=4, expected_var_ids=("v_core",), label="n1_run_c"
    )
    assert opt_a[1]["phase_id"] == "stage1_logits" and opt_a[1]["seq_rep_mode"] == "logits"
    assert opt_c[1]["phase_id"] == "stage1_logits" and opt_c[1]["seq_rep_mode"] == "logits"
    assert opt_c[3]["phase_id"] == "stage2_soft_hard" and opt_c[3]["recycle_count"] == 1  # NOT explicit_terminal!

    exp_b = tmp_path / "n1_exp_b"
    p_eb = _run_real_cli(["export", "--run-dir", str(run_b), "--output", str(exp_b), "--format", "json"])
    assert p_eb.returncode == 0
    af3_test_mod._verify_export_bundle_references(
        exp_b,
        source_run_dir=run_b,
        receipt=_parse_single_json(p_eb.stdout),
        expected_commits=num_b_commits,
        expected_opt_steps=expected_steps[: num_b_commits - 1],
        expected_state_ids=("state_0",),
        expected_stopped_early=True,
        expect_markdown=False,
        label="n1_exp_b",
    )

    exp_c = tmp_path / "n1_exp_c"
    p_ec = _run_real_cli(["export", "--run-dir", str(run_c), "--output", str(exp_c), "--format", "markdown"])
    assert p_ec.returncode == 0
    af3_test_mod._verify_export_bundle_references(
        exp_c,
        source_run_dir=run_c,
        receipt=_parse_single_json(p_ec.stdout),
        expected_commits=5,
        expected_opt_steps=expected_steps,
        expected_state_ids=("state_0",),
        expected_stopped_early=False,
        expect_markdown=True,
        label="n1_exp_c",
    )

    # 2B: Adaptive plateau wrapper over 2-phase schedule — opt_steps MUST match actual adapter traced calls
    adap_cfg = make_compact_single_state_config(
        total_steps=4,
        precision_preset="fp32_verification",
        learning_rate=0.4,
        adaptive_plateau={
            "enabled": True,
            "patience": 1,
            "decay_factor": 0.5,
            "min_lr_multiplier": 0.1,
            "min_delta": 100.0,
        },
    )
    adap_cfg["schedule"]["phases"] = [
        {
            "phase_id": "adap_p1",
            "steps": 2,
            "mode": "logits",
            "alpha": 2.0,
            "temperature": 1.0,
            "soft_weight": 0.0,
            "hard_weight": 0.0,
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
            "learning_rate": 0.4,
        },
        {
            "phase_id": "adap_p2",
            "steps": 2,
            "mode": "soft",
            "alpha": 1.0,
            "temperature": 0.5,
            "soft_weight": 1.0,
            "hard_weight": 0.0,
            "atomic_feature_mode": "fixed_x",
            "recycle_count": 1,
            "learning_rate": 0.4,
        },
    ]
    adap_adapter = ContractCpuAdapter()
    adap_run = tmp_path / "n1_adaptive_run"
    r_adap = api.run(
        Request(operation="run", inputs={"output_dir": str(adap_run)}, config=adap_cfg),
        extensions=exts,
        adapter=adap_adapter,
    )
    assert r_adap.run_status == RunStatus.COMPLETED
    traced_calls = [c for c in adap_adapter.call_log if c["is_traced"]]
    adap_opt_steps = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted((adap_run / "opt_steps").glob("step_*.json"))
    ]
    assert len(adap_opt_steps) == len(traced_calls) == 4
    assert [s["phase_id"] for s in adap_opt_steps] == ["adap_p1", "adap_p1", "adap_p2", "adap_p2"]
    for t, (rec, call) in enumerate(zip(adap_opt_steps, traced_calls)):
        assert rec["source_step"] == t
        assert rec["seq_rep_mode"] == call["seq_rep_mode"]
        assert rec["atomic_feature_mode"] == call["atomic_feature_mode"]
        assert rec["recycle_count"] == call["recycles"]


# ---------------------------------------------------------------------------
# 3. Zero design vars rejected as CONTRACT before DESTINATION & weights
# ---------------------------------------------------------------------------


def test_repair_n3_zero_design_vars_contract_before_destination_and_weights_api_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-var run/check(run) rejects as CONTRACT (4) before claiming output_dir or loading AF3 weights; score allowed."""
    dummy_weights = tmp_path / "fake_af3.bin"
    dummy_weights.write_bytes(b"not-real-af3-weights")

    cfg = make_zero_var_score_config()
    cfg["model"]["weights_path"] = str(dummy_weights)
    cfg["schedule"] = {
        "kind": "constant",
        "total_steps": 2,
        "mode": "logits",
        "alpha": 2.0,
        "temperature": 1.0,
        "soft_weight": 0.0,
        "hard_weight": 0.0,
        "atomic_feature_mode": "dynamic_argmax",
        "recycle_count": 0,
        "learning_rate": 0.1,
    }
    cfg["optimizer"] = {
        "id": "hallucination_lab.adam",
        "version": "1.0.0",
        "params": {"learning_rate": 0.1},
        "state_version": 1,
    }
    toml_path = write_toml_config(tmp_path / "zero_var.toml", cfg)
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    existing_out = tmp_path / "existing_n3_dest"
    existing_out.mkdir()
    fresh_out = tmp_path / "fresh_n3_dest"

    # Unmodified real CLI (no adapter DI): check(run) and run with existing dest MUST fail CONTRACT (4), not DESTINATION (3)!
    p_chk = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(existing_out),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    assert p_chk.returncode == 4, f"Expected CONTRACT (4), got rc={p_chk.returncode}: {p_chk.stderr}"
    assert _parse_single_json(p_chk.stderr)["error"]["code"] == "CONTRACT"

    p_run_existing = _run_real_cli(
        [
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(existing_out),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    assert p_run_existing.returncode == 4, (
        f"Expected CONTRACT (4) before DESTINATION (3), got rc={p_run_existing.returncode}: {p_run_existing.stderr}"
    )
    assert _parse_single_json(p_run_existing.stderr)["error"]["code"] == "CONTRACT"

    p_run_fresh = _run_real_cli(
        [
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(fresh_out),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    assert p_run_fresh.returncode == 4
    assert _parse_single_json(p_run_fresh.stderr)["error"]["code"] == "CONTRACT"
    assert not fresh_out.exists(), "Zero-var run must NOT create output_dir before CONTRACT check!"

    # Python API spy: prove heavy AF3 weights loader (load_weights=True) is NEVER called
    loader_called = {"count": 0}
    orig_adapter_loader = api._load_or_validate_adapter

    def _spy_adapter_load(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("load_weights", False):
            loader_called["count"] += 1
            raise AssertionError("Adapter/weights loader (load_weights=True) must not be called for zero-var run!")
        return orig_adapter_loader(*args, **kwargs)

    monkeypatch.setattr(api, "_load_or_validate_adapter", _spy_adapter_load)
    try:
        with pytest.raises(HallucinationLabError) as ei_api:
            api.run(
                Request(operation="run", inputs={"config_path": str(toml_path), "output_dir": str(fresh_out)}),
                extensions=exts,
            )
    finally:
        monkeypatch.setattr(api, "_load_or_validate_adapter", orig_adapter_loader)
    assert ei_api.value.diagnostic.code == ErrorCode.CONTRACT
    assert loader_called["count"] == 0
    assert not fresh_out.exists()

    # Positive control: standalone score & check(score) remain valid (API + CLI)
    r_chk_sc = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "score", "config_path": str(toml_path), "candidate": {"var_seqs": {}}},
        ),
        extensions=exts,
    )
    assert r_chk_sc.request_status == RequestStatus.DONE
    r_sc = api.score(
        Request(operation="score", inputs={"config_path": str(toml_path), "candidate": {"var_seqs": {}}}),
        extensions=exts,
        adapter=ContractCpuAdapter(),
    )
    assert r_sc.request_status == RequestStatus.DONE and r_sc.run_status is None

    cand_json = tmp_path / "empty_cand.json"
    cand_json.write_text(json.dumps({"var_seqs": {}}), encoding="utf-8")
    p_sc = _run_worker_cli(
        ["score", "--config", str(toml_path), "--candidate", str(cand_json), "--loss-impl", PURE_HARD_LOSS_REF]
    )
    assert p_sc.returncode == 0, f"Zero-var CLI score failed:\n{p_sc.stdout}\n{p_sc.stderr}"


# ---------------------------------------------------------------------------
# 4. Source directory & resolved subtree isolation (resume + export)
# ---------------------------------------------------------------------------


def test_repair_a1_source_tree_isolation_resume_and_export_api_and_cli(tmp_path: Path) -> None:
    """Resume and export (check + execute, API + CLI) reject destinations inside source tree with zero source mutation."""
    cfg = make_compact_single_state_config(total_steps=2, precision_preset="fp32_verification")
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    src_run = tmp_path / "src_job_a1"

    def _queue_cp(_rid: str, rdir: Path) -> None:
        api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    r_src = api.run(
        Request(operation="run", inputs={"output_dir": str(src_run)}, config=cfg),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
        on_run_started=_queue_cp,
    )
    assert r_src.run_status == RunStatus.COMPLETED
    snap_id = r_src.payload["snapshots"][0]["snapshot_id"]

    src_hashes_before = snapshot_tree_hashes(src_run)
    src_entries_before = _tree_entries(src_run)

    outside = tmp_path / "outside_dir"
    outside.mkdir()
    sym_to_src = tmp_path / "symlink_to_src"
    sym_to_src.symlink_to(src_run, target_is_directory=True)
    dangling_into_src = tmp_path / "dangling_into_src"
    dangling_into_src.symlink_to(src_run / "nonexistent_leaf")

    bad_pairs: list[tuple[Path, Path]] = [
        (src_run, src_run),
        (src_run, src_run / "new_child"),
        (src_run, src_run / "deep" / "nested" / "child"),
        (src_run, outside / ".." / src_run.name / "via_dotdot"),
        (src_run, sym_to_src / "via_symlink"),
        (src_run, dangling_into_src),
        (sym_to_src, src_run / "via_sym_source_input"),
    ]

    for run_in, bad_dest in bad_pairs:
        # API check(resume), resume, check(export), export
        for op_fn, req in (
            (
                api.check,
                Request(
                    operation="check",
                    inputs={
                        "target_operation": "resume",
                        "run_dir": str(run_in),
                        "snapshot_id": snap_id,
                        "output_dir": str(bad_dest),
                    },
                ),
            ),
            (
                api.resume,
                Request(
                    operation="resume",
                    inputs={"run_dir": str(run_in), "snapshot_id": snap_id, "output_dir": str(bad_dest)},
                ),
            ),
            (
                api.check,
                Request(
                    operation="check",
                    inputs={"target_operation": "export", "run_dir": str(run_in), "output_dir": str(bad_dest)},
                ),
            ),
            (
                api.export,
                Request(operation="export", inputs={"run_dir": str(run_in), "output_dir": str(bad_dest)}),
            ),
        ):
            with pytest.raises(HallucinationLabError) as ei:
                if op_fn is api.resume:
                    op_fn(req, extensions=exts, adapter=LoadedParamsShapedCpuAdapter())
                elif op_fn is api.check and req.inputs["target_operation"] == "resume":
                    op_fn(req, extensions=exts, adapter=LoadedParamsShapedCpuAdapter())
                else:
                    op_fn(req)
            assert ei.value.diagnostic.code == ErrorCode.DESTINATION, (
                f"Expected DESTINATION for {req.operation} {bad_dest}, got {ei.value.diagnostic}"
            )
            assert str(tmp_path) not in ei.value.diagnostic.message

        # Real CLI export & resume
        p_exp = _run_real_cli(["export", "--run-dir", str(run_in), "--output", str(bad_dest)])
        assert p_exp.returncode == 3 and _parse_single_json(p_exp.stderr)["error"]["code"] == "DESTINATION"
        assert str(tmp_path) not in p_exp.stderr

        p_res = _run_worker_cli(
            [
                "resume",
                "--run-dir",
                str(run_in),
                "--snapshot-id",
                snap_id,
                "--output",
                str(bad_dest),
                "--loss-impl",
                PURE_HARD_LOSS_REF,
            ],
            adapter_spec={"adapter_shape": "loaded_params"},
        )
        assert p_res.returncode == 3 and _parse_single_json(p_res.stderr)["error"]["code"] == "DESTINATION"
        assert str(tmp_path) not in p_res.stderr

        # Source tree MUST remain 100% immutable (zero new files or dirs)
        assert snapshot_tree_hashes(src_run) == src_hashes_before
        assert _tree_entries(src_run) == src_entries_before

    # Precedence control: INTEGRITY > DESTINATION on corrupt copy when destination is inside corrupt source
    corrupt_src = tmp_path / "corrupt_src_a1"
    shutil.copytree(src_run, corrupt_src)
    (corrupt_src / "config" / "problem_spec.json").unlink()
    for cli_cmd in (
        ["export", "--run-dir", str(corrupt_src), "--output", str(corrupt_src / "nested_bad")],
        [
            "resume",
            "--run-dir",
            str(corrupt_src),
            "--snapshot-id",
            snap_id,
            "--output",
            str(corrupt_src / "nested_bad"),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
    ):
        p_prec = (
            _run_real_cli(cli_cmd)
            if cli_cmd[0] == "export"
            else _run_worker_cli(cli_cmd, adapter_spec={"adapter_shape": "loaded_params"})
        )
        assert p_prec.returncode == 4 and _parse_single_json(p_prec.stderr)["error"]["code"] == "INTEGRITY"
        assert not (corrupt_src / "nested_bad").exists()

    # Sibling-prefix positive controls
    sib_exp = tmp_path / f"{src_run.name}_exported"
    sib_res = tmp_path / f"{src_run.name}_resumed"
    assert _run_real_cli(["export", "--run-dir", str(src_run), "--output", str(sib_exp)]).returncode == 0
    assert (
        _run_worker_cli(
            [
                "resume",
                "--run-dir",
                str(src_run),
                "--snapshot-id",
                snap_id,
                "--output",
                str(sib_res),
                "--loss-impl",
                PURE_HARD_LOSS_REF,
            ],
            adapter_spec={"adapter_shape": "loaded_params"},
        ).returncode
        == 0
    )
    assert snapshot_tree_hashes(src_run) == src_hashes_before
    assert _tree_entries(src_run) == src_entries_before


# ---------------------------------------------------------------------------
# 5. Post-pointer-replace fault, secondary abnormal publish failure,
#    uncommitted failure, pending ACCEPTED settlement with reason & DONE preservation,
#    and real OS SIGKILL
# ---------------------------------------------------------------------------


def test_repair_a2_a3_post_replace_fault_secondary_failure_pending_controls_and_sigkill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify authoritative disk commit truth under post-replace faults, secondary failures, control settlement, and SIGKILL."""
    cfg = make_compact_single_state_config(total_steps=2, precision_preset="fp32_verification")
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    # Case A: Exception immediately AFTER os.replace(current.json) for terminal COMPLETED manifest
    run_post_replace = tmp_path / "a2_post_replace_completed"
    orig_fsync_dir = storage._fsync_dir
    injected_a: dict[str, Any] = {"done": False, "manifest_rel": None, "manifest_sha": None}

    def _fault_after_completed_replace(directory: Path) -> None:
        cur_p = run_post_replace / "current.json"
        if not injected_a["done"] and directory.resolve() == run_post_replace.resolve() and cur_p.is_file():
            cur = json.loads(cur_p.read_text(encoding="utf-8"))
            man_rel = cur["manifest_relpath"]
            man = json.loads((run_post_replace / man_rel).read_text(encoding="utf-8"))
            if man.get("run_status") == RunStatus.COMPLETED.value:
                injected_a["done"] = True
                injected_a["manifest_rel"] = man_rel
                injected_a["manifest_sha"] = cur["manifest_sha256"]
                raise OSError("injected post-replace fsync fault")
        orig_fsync_dir(directory)

    monkeypatch.setattr(storage, "_fsync_dir", _fault_after_completed_replace)
    try:
        with pytest.raises(HallucinationLabError) as ei_a:
            api.run(
                Request(operation="run", inputs={"output_dir": str(run_post_replace)}, config=cfg),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
    finally:
        monkeypatch.setattr(storage, "_fsync_dir", orig_fsync_dir)

    assert injected_a["done"] is True
    assert ei_a.value.receipt is not None
    assert ei_a.value.receipt.run_status == RunStatus.COMPLETED
    assert ei_a.value.diagnostic.related_ids.get("committed_run_status") == RunStatus.COMPLETED.value
    # Confirmed manifest on disk MUST NOT be overwritten or superseded
    cur_after = json.loads((run_post_replace / "current.json").read_text(encoding="utf-8"))
    assert cur_after["manifest_relpath"] == injected_a["manifest_rel"]
    assert cur_after["manifest_sha256"] == injected_a["manifest_sha"]
    assert (
        hashlib.sha256((run_post_replace / cur_after["manifest_relpath"]).read_bytes()).hexdigest()
        == injected_a["manifest_sha"]
    )
    assert api.status(Request(operation="status", inputs={"run_dir": str(run_post_replace)})).run_status == RunStatus.COMPLETED
    assert (
        api.export(
            Request(operation="export", inputs={"run_dir": str(run_post_replace), "output_dir": str(tmp_path / "a2_exp_ok")})
        ).request_status
        == RequestStatus.DONE
    )

    # Case B: Secondary abnormal terminal publish failure -> honest RUNNING (never guessed FAILED)
    run_sec_fail = tmp_path / "a2_secondary_publish_fail"
    orig_publish = storage.JobStore.publish_revision

    def _fail_abnormal_publish(self: storage.JobStore, *args: Any, **kwargs: Any) -> tuple[int, str]:
        st = kwargs.get("run_status")
        if st in (RunStatus.FAILED, RunStatus.INTERRUPTED):
            raise OSError("injected secondary abnormal publish failure")
        return orig_publish(self, *args, **kwargs)

    monkeypatch.setattr(storage.JobStore, "publish_revision", _fail_abnormal_publish)
    try:
        with pytest.raises(HallucinationLabError) as ei_b:
            api.run(
                Request(operation="run", inputs={"output_dir": str(run_sec_fail)}, config=cfg),
                extensions=exts,
                adapter=ContractCpuAdapter(inject_nan_on_traced_call=1),
            )
    finally:
        monkeypatch.setattr(storage.JobStore, "publish_revision", orig_publish)

    assert ei_b.value.receipt is not None
    assert ei_b.value.receipt.run_status == RunStatus.RUNNING  # authoritative disk truth!
    st_b = api.status(Request(operation="status", inputs={"run_dir": str(run_sec_fail)}))
    assert st_b.run_status == RunStatus.RUNNING and st_b.payload["owner_alive"] is False

    # Case C: Failure before first revision is committed -> run_status is None (never guessed from run_id)
    run_uncommitted = tmp_path / "a2_uncommitted_fail"

    def _fail_first_publish(self: storage.JobStore, *args: Any, **kwargs: Any) -> tuple[int, str]:
        raise OSError("injected first revision publish failure")

    monkeypatch.setattr(storage.JobStore, "publish_revision", _fail_first_publish)
    try:
        with pytest.raises(HallucinationLabError) as ei_c:
            api.run(
                Request(operation="run", inputs={"output_dir": str(run_uncommitted)}, config=cfg),
                extensions=exts,
                adapter=ContractCpuAdapter(),
            )
    finally:
        monkeypatch.setattr(storage.JobStore, "publish_revision", orig_publish)

    assert ei_c.value.receipt is not None
    assert ei_c.value.receipt.run_status is None

    # Case D: Confirmed DONE checkpoint preserved + pending ACCEPTED stop settled to FAILED with reason
    run_a3 = tmp_path / "a3_abnormal_controls"
    adapter_a3 = ContractCpuAdapter(inject_nan_on_traced_call=2)  # step 0 & commit 1 succeed; step 1 fails NaN
    orig_fwd_a3 = adapter_a3.forward
    ctrl_ids: dict[str, str] = {}

    def _queue_cp_start(_rid: str, rdir: Path) -> None:
        cp_rec = api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))
        ctrl_ids["cp"] = str(cp_rec.payload["control_request_id"])

    def _queue_stop_before_nan_step(
        feats: Any, atom_map: Any, identity: Any, recycles: int, rng_key: Any, **kw: Any
    ) -> Any:
        # Queue stop right when step 1's traced call begins (after commit 1 already confirmed cp DONE!)
        import jax

        if isinstance(feats.aatype_feat, jax.core.Tracer) and adapter_a3.traced_call_count == 1 and "stop" not in ctrl_ids:
            st_rec = api.stop(Request(operation="stop", inputs={"run_dir": str(run_a3)}))
            ctrl_ids["stop"] = str(st_rec.payload["control_request_id"])
        return orig_fwd_a3(feats, atom_map, identity, recycles, rng_key, **kw)

    adapter_a3.forward = _queue_stop_before_nan_step  # type: ignore[method-assign]
    with pytest.raises(HallucinationLabError) as ei_d:
        api.run(
            Request(operation="run", inputs={"output_dir": str(run_a3)}, config=cfg),
            extensions=exts,
            adapter=adapter_a3,
            on_run_started=_queue_cp_start,
        )
    assert ei_d.value.diagnostic.code == ErrorCode.EXECUTION
    assert ei_d.value.receipt is not None and ei_d.value.receipt.run_status == RunStatus.FAILED

    st_a3 = api.status(Request(operation="status", inputs={"run_dir": str(run_a3)}))
    assert st_a3.run_status == RunStatus.FAILED
    term_rev = int(st_a3.payload["revision"])
    reqs_by_id = {r["request_id"]: r for r in st_a3.payload["control_requests"]}
    cp_entry = reqs_by_id[ctrl_ids["cp"]]
    stop_entry = reqs_by_id[ctrl_ids["stop"]]
    assert cp_entry["status"] == RequestStatus.DONE.value
    assert cp_entry.get("snapshot_id") is not None
    assert int(cp_entry["manifest_revision"]) < term_rev
    assert stop_entry["status"] == RequestStatus.FAILED.value
    assert stop_entry.get("reason") == "run_failed_before_control"
    assert stop_entry.get("resolved_at_utc") is not None
    assert int(stop_entry["manifest_revision"]) == term_rev

    # Case E: Real OS SIGKILL -> no write opportunity, cannot fake terminal state or DONE
    cfg4 = make_compact_single_state_config(total_steps=4, precision_preset="fp32_verification")
    toml4 = write_toml_config(tmp_path / "sigkill_a3.toml", cfg4)
    run_kill = tmp_path / "a3_sigkill_run"
    ready_k = tmp_path / "sigkill.ready"
    release_k = tmp_path / "sigkill.release"
    proc_k = _spawn_worker_cli(
        ["run", "--config", str(toml4), "--output", str(run_kill), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={
            "pause_on_eager_call": 2,
            "ready_file": str(ready_k),
            "release_file": str(release_k),
        },
    )
    try:
        _wait_for_file(ready_k, proc=proc_k)
        p_cp_k = _run_real_cli(["checkpoint", "--run-dir", str(run_kill)])
        assert p_cp_k.returncode == 0
        cp_k_id = _parse_single_json(p_cp_k.stdout)["payload"]["control_request_id"]
        os.kill(proc_k.pid, signal.SIGKILL)
        proc_k.wait(timeout=10.0)
    finally:
        if proc_k.poll() is None:
            proc_k.kill()
            proc_k.wait(timeout=5.0)

    p_st_k = _run_real_cli(["status", "--run-dir", str(run_kill)])
    assert p_st_k.returncode == 0
    d_st_k = _parse_single_json(p_st_k.stdout)
    assert d_st_k["run_status"] == "RUNNING"
    assert d_st_k["payload"]["owner_alive"] is False
    k_reqs = {r["request_id"]: r for r in d_st_k["payload"]["control_requests"]}
    assert k_reqs[cp_k_id]["status"] == "ACCEPTED"  # NOT falsely DONE/FAILED!

    p_exp_k = _run_real_cli(["export", "--run-dir", str(run_kill), "--output", str(tmp_path / "exp_sigkill")])
    assert p_exp_k.returncode == 4 and _parse_single_json(p_exp_k.stderr)["error"]["code"] == "CONTRACT"


# ---------------------------------------------------------------------------
# 6. CLI error priority (deferred --set, sorted READs, USAGE > version)
#    and safe default CLI summaries (no raw argparse / secret leakage)
# ---------------------------------------------------------------------------


def test_repair_a4_a7_cli_error_precedence_and_safe_default_summaries(tmp_path: Path) -> None:
    """Verify M1 §5 error precedence across API/CLI and zero raw-input/secret echo in CLI diagnostics."""
    # 6A: Broken --set literal NEVER preempts USAGE, READ, config.version, or config.base
    p_u = _run_real_cli(
        ["check", "--operation", "status", "--run-dir", str(tmp_path / "x"), "--set", "run.root_seed=["]
    )
    assert p_u.returncode == 2 and _parse_single_json(p_u.stderr)["error"]["code"] == "USAGE"

    secret_missing = tmp_path / "SECRET_MISSING_A4_98765.toml"
    p_r = _run_real_cli(
        ["run", "--config", str(secret_missing), "--output", str(tmp_path / "out"), "--set", "run.root_seed=["]
    )
    assert p_r.returncode == 3
    err_r = _parse_single_json(p_r.stderr)
    assert err_r["error"]["code"] == "READ"
    assert_diagnostic_redacted(err_r["error"], forbidden_substrings=("SECRET_MISSING_A4_98765",))

    bad_ver_toml = tmp_path / "bad_version.toml"
    bad_ver_toml.write_text("version = 999\n", encoding="utf-8")
    p_v = _run_real_cli(
        ["run", "--config", str(bad_ver_toml), "--output", str(tmp_path / "out"), "--set", "run.root_seed=["]
    )
    assert p_v.returncode == 2
    err_v = _parse_single_json(p_v.stderr)["error"]
    assert err_v["code"] == "CONFIG" and err_v["phase"] == "config.version"

    bad_base_cfg = make_compact_single_state_config(total_steps=2)
    bad_base_cfg["run"]["root_seed"] = "not-an-int"
    bad_base_toml = write_toml_config(tmp_path / "bad_base.toml", bad_base_cfg)
    p_b = _run_real_cli(
        ["run", "--config", str(bad_base_toml), "--output", str(tmp_path / "out"), "--set", "run.root_seed=["]
    )
    assert p_b.returncode == 2
    err_b = _parse_single_json(p_b.stderr)["error"]
    assert err_b["code"] == "CONFIG" and err_b["phase"] == "config.base"

    # Same-stage mixed override errors sort deterministically by field path
    good_toml = write_toml_config(tmp_path / "good_a4.toml", make_compact_single_state_config(total_steps=2))
    p_mix1 = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(good_toml),
            "--set",
            "run.z_bad=[",
            "--set",
            "run.a_unknown=1",
        ]
    )
    p_mix2 = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(good_toml),
            "--set",
            "run.a_bad=[",
            "--set",
            "run.z_unknown=1",
        ]
    )
    err_mix1 = _parse_single_json(p_mix1.stderr)["error"]
    err_mix2 = _parse_single_json(p_mix2.stderr)["error"]
    assert p_mix1.returncode == 2 and err_mix1["field"] == "run"
    assert "Unknown configuration field" in err_mix1["message"]
    assert "a_unknown" not in p_mix1.stderr and "z_bad" not in p_mix1.stderr
    assert p_mix2.returncode == 2 and err_mix2["field"] == "run"
    assert "Invalid TOML literal" in err_mix2["message"]
    assert "a_bad" not in p_mix2.stderr and "z_unknown" not in p_mix2.stderr

    # Known-sibling same-stage ordering proof (run.root_seed < run.vjp_mode and run.eval_seed < run.root_seed)
    p_sib1 = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(good_toml),
            "--set",
            "run.vjp_mode=[",
            "--set",
            "run.root_seed=not_an_int",
        ]
    )
    p_sib2 = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(good_toml),
            "--set",
            "run.eval_seed=[",
            "--set",
            "run.root_seed=not_an_int",
        ]
    )
    assert p_sib1.returncode == 2 and _parse_single_json(p_sib1.stderr)["error"]["field"] == "run.root_seed"
    assert p_sib2.returncode == 2 and _parse_single_json(p_sib2.stderr)["error"]["field"] == "run.eval_seed"

    # 6B: Python API USAGE > Request.version AND sorted simultaneous READ (candidate_path < config_path)
    with pytest.raises(HallucinationLabError) as ei_uv:
        api.run(Request(operation="bogus_op", version=999, inputs={}))  # type: ignore[arg-type]
    assert ei_uv.value.diagnostic.code == ErrorCode.USAGE

    miss_cfg = tmp_path / "missing_cfg.toml"
    miss_cand = tmp_path / "missing_cand.json"
    with pytest.raises(HallucinationLabError) as ei_sr:
        api.score(Request(operation="score", inputs={"config_path": str(miss_cfg), "candidate_path": str(miss_cand)}))
    assert ei_sr.value.diagnostic.code == ErrorCode.READ
    assert ei_sr.value.diagnostic.field == "inputs.candidate_path"

    p_sc_sr = _run_real_cli(["score", "--config", str(miss_cfg), "--candidate", str(miss_cand)])
    assert p_sc_sr.returncode == 3
    assert _parse_single_json(p_sc_sr.stderr)["error"]["field"] == "inputs.candidate_path"

    # 6C: CLI safe default summaries — untrusted argv[0], secret flag values, mixed help/version
    p_bad_op = _run_real_cli(["/private/TOP_SECRET_OP_111/bad_cmd"])
    assert p_bad_op.returncode == 2 and p_bad_op.stdout == ""
    rec_bad_op = _parse_single_json(p_bad_op.stderr)
    assert rec_bad_op["operation"] == "cli"
    assert rec_bad_op["error"]["code"] == "USAGE"
    assert "TOP_SECRET_OP_111" not in p_bad_op.stderr

    p_bad_flag = _run_real_cli(["status", "--run-dir", str(tmp_path / "x"), "--evil-opt=/private/KEY_SECRET_222"])
    assert p_bad_flag.returncode == 2 and p_bad_flag.stdout == ""
    rec_bad_flag = _parse_single_json(p_bad_flag.stderr)
    assert rec_bad_flag["operation"] == "status"
    assert rec_bad_flag["error"]["code"] == "USAGE"
    assert "KEY_SECRET_222" not in p_bad_flag.stderr

    for bad_help_argv in (
        ["--help", "--evil=/private/SECRET_HELP_333"],
        ["--version", "--evil=/private/SECRET_VER_444"],
        ["status", "--evil=/private/SECRET_SUB_555", "--help"],
    ):
        p_bh = _run_real_cli(bad_help_argv)
        assert p_bh.returncode == 2 and p_bh.stdout == ""
        assert _parse_single_json(p_bh.stderr)["error"]["code"] == "USAGE"
        for tok in ("SECRET_HELP_333", "SECRET_VER_444", "SECRET_SUB_555"):
            assert tok not in p_bh.stderr

    # Valid standalone --help and --version exit 0 cleanly with empty stdout
    p_help = _run_real_cli(["--help"])
    assert p_help.returncode == 0 and p_help.stdout == "" and "usage" in p_help.stderr.lower()
    p_ver = _run_real_cli(["--version"])
    assert p_ver.returncode == 0 and p_ver.stdout == "" and p_ver.stderr.strip()


# ---------------------------------------------------------------------------
# 7. Unified completeness parity (status == check(export) == export)
#    across ALL indexed artifact classes & full history Distogram resolution
# ---------------------------------------------------------------------------


def test_repair_a5_export_completeness_parity_with_status_and_all_history_refs_cli(tmp_path: Path) -> None:
    """Export verifies all manifest-indexed artifacts in lockstep with status and resolves every history Distogram."""
    init_arr = np.linspace(-0.2, 0.2, 80, dtype=np.float32).reshape(4, 20)
    init_npz = tmp_path / "a5_init_v0.npz"
    np.savez(init_npz, v_core=init_arr)
    blob_sha = hashlib.sha256(init_npz.read_bytes()).hexdigest()
    blob_rel = f"artifacts/problem_blobs/{blob_sha}.bin"

    # eval_rng_policy="step" + rng_sensitive=True guarantees distinct Distograms across all 5 commits!
    cfg = make_compact_single_state_config(
        total_steps=4,
        precision_preset="fp32_verification",
        eval_rng_policy="per_step",
        learning_rate=0.9,
    )
    cfg["problem"]["init_mode"] = "explicit"
    cfg["problem"].pop("init_sequences", None)
    cfg["problem"].pop("init_sequence_logit", None)
    cfg["problem"]["init_vars_path"] = str(init_npz)
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    run_dir = tmp_path / "a5_source_run"

    def _queue_cp(_rid: str, rdir: Path) -> None:
        api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    r_run = api.run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(rng_sensitive=True),
        on_run_started=_queue_cp,
    )
    assert r_run.run_status == RunStatus.COMPLETED
    assert r_run.payload["num_commits"] == 5
    src_before = snapshot_tree_hashes(run_dir)

    # Positive real CLI export (JSON + Markdown): every history commit's Distogram resolves on disk
    exp_json = tmp_path / "a5_exp_json"
    exp_md = tmp_path / "a5_exp_md"
    p_ej = _run_real_cli(["export", "--run-dir", str(run_dir), "--output", str(exp_json), "--format", "json"])
    p_em = _run_real_cli(["export", "--run-dir", str(run_dir), "--output", str(exp_md), "--format", "markdown"])
    assert p_ej.returncode == 0, f"JSON export failed:\n{p_ej.stderr}"
    assert p_em.returncode == 0, f"Markdown export failed:\n{p_em.stderr}"
    assert snapshot_tree_hashes(run_dir) == src_before

    expected_steps = af3_test_mod._expected_schedule_steps_from_config(cfg)
    ej_info = af3_test_mod._verify_export_bundle_references(
        exp_json,
        source_run_dir=run_dir,
        receipt=_parse_single_json(p_ej.stdout),
        expected_commits=5,
        expected_opt_steps=expected_steps,
        expected_state_ids=("state_0",),
        expected_stopped_early=False,
        expect_markdown=False,
        label="a5_exp_json",
    )
    em_info = af3_test_mod._verify_export_bundle_references(
        exp_md,
        source_run_dir=run_dir,
        receipt=_parse_single_json(p_em.stdout),
        expected_commits=5,
        expected_opt_steps=expected_steps,
        expected_state_ids=("state_0",),
        expected_stopped_early=False,
        expect_markdown=True,
        label="a5_exp_md",
    )
    assert ej_info["verified_commit_distogram_refs"] == 5
    assert len(ej_info["unique_distogram_files"]) >= 3  # guarantees >=1 non-role intermediate Distogram!
    assert ej_info["unique_distogram_files"] == em_info["unique_distogram_files"]

    # Locate a real non-role intermediate Distogram (neither final nor best) and its .meta.json sidecar
    cur = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / cur["manifest_relpath"]).read_text(encoding="utf-8"))
    role_rels = {
        man["final_result"]["candidate_eval"]["distogram_refs"]["state_0"]["relpath"],
        man["best_result"]["candidate_eval"]["distogram_refs"]["state_0"]["relpath"],
    }
    non_role_npz = next(
        rel
        for rel in sorted(man["artifacts"]["distograms"].keys())
        if rel.endswith(".npz") and rel not in role_rels
    )
    sidecar_meta = next(
        rel for rel in sorted(man["artifacts"]["distograms"].keys()) if rel.endswith(".meta.json")
    )
    snap_manifest_rel = man["artifacts"]["snapshots"][0]["manifest_relpath"]

    # Negative parity matrix: deleting ANY indexed artifact rejects equally in status, check(export), and export!
    targets_to_delete = [
        ("static_problem_spec", "config/problem_spec.json"),
        ("static_problem_blob", blob_rel),
        ("non_role_distogram_npz", non_role_npz),
        ("distogram_meta_sidecar", sidecar_meta),
        ("snapshot_manifest", snap_manifest_rel),
        ("opt_step_0", "opt_steps/step_000000.json"),
    ]
    for case_name, rel_to_remove in targets_to_delete:
        corrupt_copy = tmp_path / f"a5_missing_{case_name}"
        shutil.copytree(run_dir, corrupt_copy)
        assert (corrupt_copy / rel_to_remove).is_file(), f"Expected {rel_to_remove} to exist"
        (corrupt_copy / rel_to_remove).unlink()

        out_fail = tmp_path / f"a5_out_fail_{case_name}"
        p_st = _run_real_cli(["status", "--run-dir", str(corrupt_copy)])
        p_chk_exp = _run_real_cli(
            ["check", "--operation", "export", "--run-dir", str(corrupt_copy), "--output", str(out_fail)]
        )
        p_exp = _run_real_cli(["export", "--run-dir", str(corrupt_copy), "--output", str(out_fail)])

        for cmd_label, proc in (("status", p_st), ("check(export)", p_chk_exp), ("export", p_exp)):
            assert proc.returncode == 4, (
                f"Case {case_name} via {cmd_label}: expected INTEGRITY (4), got rc={proc.returncode}\n"
                f"stdout={proc.stdout}\nstderr={proc.stderr}"
            )
            assert _parse_single_json(proc.stderr)["error"]["code"] == "INTEGRITY"
        assert not out_fail.exists()
