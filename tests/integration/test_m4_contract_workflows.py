"""M4 Black-Box & Cross-Process Contract Workflow Integration Tests (CPU).

SCOPE & EVIDENCE BOUNDARY:
These tests verify M4 public Python API and CLI contracts, configuration parsing,
precedence, relative path anchoring, deterministic M1 §5 error ordering, job storage,
atomic publication, multi-process locking, control-request races, SIGKILL/corruption
integrity, true cross-process checkpoint+stop+resume continuity, custom Loss &
Optimizer extension registration/verification, and read-only export semantics on CPU.

Lightweight CPU fixtures in ``tests.m4_fixtures`` validate ONLY the runtime/contract
layer and MUST NEVER be mistaken for real AlphaFold 3 model or numerical validation
(which remains covered by M3 mathematical proofs and ``test_m4_real_af3.py``).

PRE-DECLARED CONTINUITY TOLERANCES (declared before execution per M1 §7 / Core C4):
- Discrete sequences (0..N, final, best), chain/copy identities, aa_alphabet digest,
  fixed residues, eval_protocol_digest, extension identities, schedule states, RNG
  states, commit_seq & source_step: EXACT match.
- Continuous scalar scores & eval terms on CPU lightweight fixture:
  - float64: atol <= 1e-12, rtol <= 1e-12
  - float32: atol <= 1e-6,  rtol <= 1e-6
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import pytest

from tests.m4_fixtures.adapter import ContractCpuAdapter
from tests.m4_fixtures.configs import (
    M3_INPUT_FIXTURES_DIR,
    assert_diagnostic_redacted,
    make_compact_multistate_config,
    make_compact_single_state_config,
    make_zero_var_score_config,
    normalize_receipt_for_parity,
    snapshot_tree_hashes,
    write_toml_config,
)
from tests.m4_fixtures.extensions import (
    make_inprocess_only_loss,
    make_inprocess_only_optimizer,
)

# ---------------------------------------------------------------------------
# Pre-declared floating-point tolerances (never loosened post hoc)
# ---------------------------------------------------------------------------

CPU_FP64_ATOL = 1e-12
CPU_FP64_RTOL = 1e-12
CPU_FP32_ATOL = 1e-6
CPU_FP32_RTOL = 1e-6

SOURCE_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = SOURCE_ROOT / "src"

PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"
PURE_HARD_MAX_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_maximize_loss"
OPT_HYBRID_LOSS_REF = "tests.m4_fixtures.extensions:make_opt_hybrid_loss"
TIE_BREAK_LOSS_REF = "tests.m4_fixtures.extensions:make_tie_break_eval_loss"
TARGET_SEQ_LOSS_REF = "tests.m4_fixtures.extensions:make_target_seq_eval_loss"
ALTERED_VERSION_LOSS_REF = "tests.m4_fixtures.extensions:make_altered_version_loss"
ALTERED_SCOPE_LOSS_REF = "tests.m4_fixtures.extensions:make_altered_scope_loss"
OBS_MOMENTUM_OPT_REF = "tests.m4_fixtures.extensions:make_obs_momentum_optimizer"
ALTERED_OPT_REF = "tests.m4_fixtures.extensions:make_altered_optimizer"


# ---------------------------------------------------------------------------
# Subprocess & Receipt validation helpers
# ---------------------------------------------------------------------------


def _cpu_subprocess_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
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
    env_extra: Mapping[str, str] | None = None,
    timeout_s: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "hallucination_lab", *cli_args]
    return subprocess.run(
        cmd,
        cwd=str(cwd or SOURCE_ROOT),
        env=_cpu_subprocess_env(env_extra),
        text=True,
        capture_output=True,
        timeout=timeout_s,
    )


def _run_worker_cli(
    cli_args: Sequence[str],
    *,
    adapter_spec: Mapping[str, Any] | None = None,
    cwd: Path | None = None,
    env_extra: Mapping[str, str] | None = None,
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
        env=_cpu_subprocess_env(env_extra),
        text=True,
        capture_output=True,
        timeout=timeout_s,
    )


def _spawn_worker_cli(
    cli_args: Sequence[str],
    *,
    adapter_spec: Mapping[str, Any] | None = None,
    cwd: Path | None = None,
    env_extra: Mapping[str, str] | None = None,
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
        env=_cpu_subprocess_env(env_extra),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


# Bounded readiness wait for subprocess cold import + initial JAX JIT compilation,
# which can exceed 45s on contended shared CPU hosts; not a runtime performance threshold.
def _wait_for_file(path: Path, *, timeout_s: float = 180.0, proc: subprocess.Popen[str] | None = None) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if proc is not None and proc.poll() is not None:
            out, err = proc.communicate(timeout=5.0)
            raise AssertionError(
                f"Worker exited prematurely (rc={proc.returncode}) before creating {path}.\n"
                f"STDOUT:\n{out}\nSTDERR:\n{err}"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for marker file: {path}")
        time.sleep(0.02)


def _touch_release(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("go\n", encoding="utf-8")


def _make_dummy_weights_file(base_dir: Path, name: str = "dummy_af3_weights.bin") -> Path:
    """Create a tiny readable placeholder weights file for read-only check(run) calls with adapter=None."""
    p = base_dir / name
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"placeholder_af3_weights_for_check_readability_only\n")
    return p


def _strip_known_jax_cpu_plugin_stderr_warning(raw: str) -> str:
    """Strip ONLY JAX xla_cuda12 plugin discovery warning emitted on stderr when CUDA_VISIBLE_DEVICES='' (CPU-only)."""
    lines = raw.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("Jax plugin configuration error: Exception when calling jax_plugins.xla_cuda12.initialize()"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("RuntimeError:") and not lines[j].lstrip().startswith("{"):
                j += 1
            if j < len(lines) and lines[j].startswith("RuntimeError:") and "CUDA_ERROR_NO_DEVICE" in lines[j]:
                i = j + 1
                continue
        out.append(lines[i])
        i += 1
    return "".join(out)


def _parse_single_json_object(raw: str, *, stream_name: str = "stdout") -> dict[str, Any]:
    text = raw.strip()
    assert text, f"Expected single JSON object on {stream_name}, got empty output."
    decoder = json.JSONDecoder()
    obj, end_idx = decoder.raw_decode(text)
    trailing = text[end_idx:].strip()
    assert not trailing, f"Expected ONLY ONE JSON object on {stream_name}, found trailing data: {trailing!r}"
    assert isinstance(obj, dict), f"Expected JSON object on {stream_name}, got {type(obj).__name__}"
    return obj


def _parse_cli_error_receipt_from_stderr(raw: str) -> dict[str, Any]:
    """Parse the CLI JSON error receipt from stderr, ignoring ONLY the JAX CPU-mode CUDA plugin init warning."""
    cleaned = _strip_known_jax_cpu_plugin_stderr_warning(raw)
    return _parse_single_json_object(cleaned, stream_name="stderr")


def _assert_receipt_envelope(
    receipt_dict: Mapping[str, Any],
    *,
    expected_op: str | None = None,
    expected_req_status: str | None = None,
    expect_error: bool = False,
) -> None:
    required_keys = {
        "version",
        "operation",
        "request_id",
        "run_id",
        "request_status",
        "run_status",
        "payload",
        "error",
    }
    assert required_keys.issubset(receipt_dict.keys()), (
        f"Missing Receipt keys: {required_keys - set(receipt_dict.keys())}"
    )
    assert receipt_dict["version"] == 1
    assert isinstance(receipt_dict["request_id"], str) and receipt_dict["request_id"]
    if expected_op is not None:
        assert receipt_dict["operation"] == expected_op
    if expected_req_status is not None:
        assert receipt_dict["request_status"] == expected_req_status
    if expect_error:
        assert receipt_dict["payload"] is None, "Error receipt must have payload=None"
        assert isinstance(receipt_dict["error"], dict), "Error receipt must carry Diagnostic error dict"
        for dk in ("code", "phase", "field", "impact", "message", "related_ids"):
            assert dk in receipt_dict["error"], f"Missing Diagnostic key {dk!r}"
    else:
        assert receipt_dict["error"] is None, f"Success receipt must have error=None, got {receipt_dict['error']}"
        assert isinstance(receipt_dict["payload"], dict), "Success receipt must carry payload dict"


def _assert_cli_success(proc: subprocess.CompletedProcess[str], *, expected_op: str) -> dict[str, Any]:
    assert proc.returncode == 0, (
        f"Expected CLI exit 0, got {proc.returncode}.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    data = _parse_single_json_object(proc.stdout, stream_name="stdout")
    _assert_receipt_envelope(data, expected_op=expected_op, expect_error=False)
    return data


def _assert_cli_error(
    proc: subprocess.CompletedProcess[str],
    *,
    expected_exit_code: int,
    expected_error_code: str,
    expected_op: str | None = None,
) -> dict[str, Any]:
    assert proc.returncode == expected_exit_code, (
        f"Expected CLI exit {expected_exit_code} ({expected_error_code}), got {proc.returncode}.\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert proc.stdout.strip() == "", f"CLI failure must leave stdout empty, got: {proc.stdout!r}"
    data = _parse_cli_error_receipt_from_stderr(proc.stderr)
    _assert_receipt_envelope(data, expected_op=expected_op, expect_error=True)
    assert data["error"]["code"] == expected_error_code
    assert_diagnostic_redacted(data["error"])
    return data


def _load_commit_history(run_dir: Path) -> list[dict[str, Any]]:
    commits_dir = run_dir / "commits"
    files = sorted(commits_dir.glob("commit_*.json"))
    assert files, f"No commit files found in {commits_dir}"
    return [json.loads(p.read_text(encoding="utf-8")) for p in files]


def _assert_close_floats(a: float, b: float, *, atol: float, rtol: float, label: str) -> None:
    diff = abs(float(a) - float(b))
    tol = atol + rtol * max(abs(float(a)), abs(float(b)))
    assert diff <= tol, f"{label}: {a!r} vs {b!r} (abs diff {diff:.3e} > tol {tol:.3e})"


# ===========================================================================
# GROUP A: Import Isolation & Surface Discipline (M1 §1, §3; Core §1)
# ===========================================================================


def test_a0_direct_landed_modules_import_isolation_zero_jax_numpy_af3() -> None:
    """Landed non-core modules (contracts, config, results, storage) must not eagerly import JAX, NumPy, or AF3."""
    code = """
import sys
import hallucination_lab
import hallucination_lab.contracts
import hallucination_lab.config
import hallucination_lab.results
import hallucination_lab.storage

forbidden = [m for m in ("jax", "jaxlib", "numpy", "alphafold3") if m in sys.modules]
assert not forbidden, f"Heavy modules eagerly imported: {forbidden}"
print("LANDED_IMPORT_ISOLATION_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(SOURCE_ROOT),
        env=_cpu_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=30.0,
    )
    assert proc.returncode == 0, f"Import isolation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "LANDED_IMPORT_ISOLATION_OK" in proc.stdout


def test_a1_import_isolation_zero_jax_numpy_af3() -> None:
    """Importing top-level package and all non-core M4 modules must not import JAX, NumPy, or AF3."""
    code = """
import sys
import hallucination_lab as hl
import hallucination_lab.contracts
import hallucination_lab.config
import hallucination_lab.results
import hallucination_lab.storage
import hallucination_lab.reports
import hallucination_lab.runtime
import hallucination_lab.api
import hallucination_lab.cli

forbidden = [m for m in ("jax", "jaxlib", "numpy", "alphafold3") if m in sys.modules]
assert not forbidden, f"Heavy modules eagerly imported: {forbidden}"

expected_ops = {"check", "score", "run", "status", "checkpoint", "resume", "stop", "export", "execute"}
missing_ops = expected_ops - set(hl.__all__)
assert not missing_ops, f"Missing top-level ops in __all__: {sorted(missing_ops)}"
for name in expected_ops:
    assert callable(getattr(hl, name)), f"Top-level {name!r} is not callable"
print("IMPORT_ISOLATION_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(SOURCE_ROOT),
        env=_cpu_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=30.0,
    )
    assert proc.returncode == 0, f"Import isolation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "IMPORT_ISOLATION_OK" in proc.stdout


def test_a2_python_api_never_prints_or_exits_and_raises_coded_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Python API returns structured Receipts or raises HallucinationLabError(receipt=...); zero print/exit."""
    import hallucination_lab as hl
    from hallucination_lab import ErrorCode, ExtensionBindings, ExtensionRef, HallucinationLabError, Request, receipt_to_dict

    cfg = make_compact_single_state_config(total_steps=2)
    toml_path = write_toml_config(tmp_path / "run.toml", cfg)
    out_dir = tmp_path / "py_run"
    adapter = ContractCpuAdapter()
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    r_check = hl.check(
        Request(
            operation="check",
            inputs={"target_operation": "run", "config_path": str(toml_path), "output_dir": str(out_dir)},
        ),
        extensions=exts,
        adapter=adapter,
    )
    _assert_receipt_envelope(receipt_to_dict(r_check), expected_op="check", expected_req_status="DONE")
    assert not out_dir.exists(), "check must be strictly read-only and must not create output_dir"

    r_run = hl.run(
        Request(operation="run", inputs={"config_path": str(toml_path), "output_dir": str(out_dir)}),
        extensions=exts,
        adapter=adapter,
    )
    _assert_receipt_envelope(receipt_to_dict(r_run), expected_op="run", expected_req_status="DONE")
    assert r_run.run_status.value == "COMPLETED"

    with pytest.raises(HallucinationLabError) as exc_info:
        hl.status(Request(operation="status", inputs={"run_dir": str(tmp_path / "missing_run_dir")}))
    err = exc_info.value
    assert err.diagnostic.code == ErrorCode.READ
    assert err.receipt is not None
    err_dict = receipt_to_dict(err.receipt)
    _assert_receipt_envelope(err_dict, expected_op="status", expect_error=True)
    assert err_dict["error"]["code"] == "READ"
    assert_diagnostic_redacted(err_dict["error"])

    captured = capsys.readouterr()
    assert captured.out == "", f"Python API unexpectedly printed to stdout: {captured.out!r}"
    assert captured.err == "", f"Python API unexpectedly printed to stderr: {captured.err!r}"


def test_a3_cli_stdout_single_json_and_stderr_exit_codes(tmp_path: Path) -> None:
    """CLI emits exactly one JSON on stdout on success, empty stdout + JSON error on stderr on failure."""
    dummy_weights = _make_dummy_weights_file(tmp_path)
    cfg_no_weights = make_compact_single_state_config(total_steps=2)
    no_weights_toml = write_toml_config(tmp_path / "no_weights.toml", cfg_no_weights)
    p_no_weights = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(no_weights_toml),
            "--output",
            str(tmp_path / "not_created_nw"),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    d_nw = _assert_cli_error(p_no_weights, expected_exit_code=2, expected_error_code="CONFIG", expected_op="check")
    assert d_nw["error"]["field"] == "model.weights_path"

    cfg = make_compact_single_state_config(total_steps=2, weights_path=str(dummy_weights))
    toml_path = write_toml_config(tmp_path / "valid.toml", cfg)

    p_ok = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(tmp_path / "not_created"),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    d_ok = _assert_cli_success(p_ok, expected_op="check")
    assert d_ok["payload"]["ok"] is True
    assert not (tmp_path / "not_created").exists()

    p_usage = _run_real_cli(["status", "--run-dir", str(tmp_path / "a"), "--run-dir", str(tmp_path / "b")])
    _assert_cli_error(p_usage, expected_exit_code=2, expected_error_code="USAGE")

    p_read = _run_real_cli(
        ["check", "--operation", "run", "--config", str(tmp_path / "does_not_exist.toml"), "--output", str(tmp_path / "o")]
    )
    _assert_cli_error(p_read, expected_exit_code=3, expected_error_code="READ")

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("version = [unclosed\n", encoding="utf-8")
    p_cfg = _run_real_cli(["check", "--operation", "run", "--config", str(bad_toml), "--output", str(tmp_path / "o")])
    _assert_cli_error(p_cfg, expected_exit_code=2, expected_error_code="CONFIG")

    existing = tmp_path / "already_exists"
    existing.mkdir()
    p_dest = _run_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(existing), "--loss-impl", PURE_HARD_LOSS_REF]
    )
    _assert_cli_error(p_dest, expected_exit_code=3, expected_error_code="DESTINATION", expected_op="run")

    p_exec = _run_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(tmp_path / "nan_run"), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={"precision_preset": "fp32_verification", "inject_nan_on_traced_call": 1},
    )
    _assert_cli_error(p_exec, expected_exit_code=5, expected_error_code="EXECUTION", expected_op="run")


# ===========================================================================
# GROUP B: Python API vs CLI Parity Across All 8 Operations (M1 §3–§4)
# ===========================================================================


def test_b1_all_eight_operations_api_vs_cli_parity(tmp_path: Path) -> None:
    """All 8 operations (check, score, run, status, checkpoint, resume, stop, export) match field-for-field."""
    import hallucination_lab as hl
    from hallucination_lab import ExtensionBindings, ExtensionRef, Request, receipt_to_dict

    dummy_weights = _make_dummy_weights_file(tmp_path)
    cfg = make_compact_single_state_config(
        total_steps=3,
        precision_preset="fp32_verification",
        root_seed=41,
        eval_seed=41,
        eval_rng_policy="per_step",
        weights_path=str(dummy_weights),
    )
    toml_path = write_toml_config(tmp_path / "parity.toml", cfg)
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    # 1. check: API vs CLI
    py_check = receipt_to_dict(
        hl.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": str(toml_path), "output_dir": str(tmp_path / "chk_py")},
            ),
            extensions=exts,
        )
    )
    cli_check = _assert_cli_success(
        _run_real_cli(
            [
                "check",
                "--operation",
                "run",
                "--config",
                str(toml_path),
                "--output",
                str(tmp_path / "chk_cli"),
                "--loss-impl",
                PURE_HARD_LOSS_REF,
            ]
        ),
        expected_op="check",
    )
    assert normalize_receipt_for_parity(py_check) == normalize_receipt_for_parity(cli_check)
    assert not (tmp_path / "chk_py").exists() and not (tmp_path / "chk_cli").exists()

    # 2. score (explicit var_seqs + zero-variable config): API vs CLI
    cand_seq = "WAYG"
    py_score = receipt_to_dict(
        hl.score(
            Request(
                operation="score",
                inputs={"config_path": str(toml_path), "candidate": {"var_seqs": {"v_core": cand_seq}}},
            ),
            extensions=exts,
            adapter=ContractCpuAdapter(),
        )
    )
    cli_score = _assert_cli_success(
        _run_worker_cli(
            [
                "score",
                "--config",
                str(toml_path),
                "--var-seq",
                f"v_core={cand_seq}",
                "--loss-impl",
                PURE_HARD_LOSS_REF,
            ]
        ),
        expected_op="score",
    )
    assert py_score["run_id"] is None and py_score["run_status"] is None
    assert cli_score["run_id"] is None and cli_score["run_status"] is None
    assert "final" not in py_score["payload"] and "best" not in py_score["payload"]
    assert normalize_receipt_for_parity(py_score) == normalize_receipt_for_parity(cli_score)

    zero_toml = write_toml_config(tmp_path / "zero_var.toml", make_zero_var_score_config())
    py_zscore = receipt_to_dict(
        hl.score(
            Request(operation="score", inputs={"config_path": str(zero_toml)}),
            extensions=exts,
            adapter=ContractCpuAdapter(),
        )
    )
    cli_zscore = _assert_cli_success(
        _run_worker_cli(["score", "--config", str(zero_toml), "--loss-impl", PURE_HARD_LOSS_REF]),
        expected_op="score",
    )
    assert normalize_receipt_for_parity(py_zscore) == normalize_receipt_for_parity(cli_zscore)

    # 3. run: API vs CLI
    py_run_dir = tmp_path / "run_py"
    cli_run_dir = tmp_path / "run_cli"
    py_run = receipt_to_dict(
        hl.run(
            Request(operation="run", inputs={"config_path": str(toml_path), "output_dir": str(py_run_dir)}),
            extensions=exts,
            adapter=ContractCpuAdapter(),
        )
    )
    cli_run = _assert_cli_success(
        _run_worker_cli(
            ["run", "--config", str(toml_path), "--output", str(cli_run_dir), "--loss-impl", PURE_HARD_LOSS_REF]
        ),
        expected_op="run",
    )
    assert py_run["run_status"] == "COMPLETED"
    assert cli_run["run_status"] == "COMPLETED"
    assert py_run["payload"]["num_commits"] == 4
    assert py_run["payload"]["num_opt_steps"] == 3
    assert normalize_receipt_for_parity(py_run) == normalize_receipt_for_parity(cli_run)

    run_hashes_before = snapshot_tree_hashes(cli_run_dir)
    _assert_cli_success(
        _run_worker_cli(
            ["score", "--config", str(toml_path), "--var-seq", f"v_core={cand_seq}", "--loss-impl", PURE_HARD_LOSS_REF]
        ),
        expected_op="score",
    )
    assert snapshot_tree_hashes(cli_run_dir) == run_hashes_before

    # 4. status: API vs CLI + strict read-only verification
    py_status = receipt_to_dict(hl.status(Request(operation="status", inputs={"run_dir": str(cli_run_dir)})))
    cli_status = _assert_cli_success(_run_real_cli(["status", "--run-dir", str(cli_run_dir)]), expected_op="status")
    assert normalize_receipt_for_parity(py_status) == normalize_receipt_for_parity(cli_status)
    assert snapshot_tree_hashes(cli_run_dir) == run_hashes_before, "status mutated source run_dir!"

    # 5, 6, 7. checkpoint, stop, resume: API vs CLI parity
    snap_dirs: list[tuple[str, Path, Path]] = []
    cp_receipts: dict[str, dict[str, Any]] = {}
    stop_receipts: dict[str, dict[str, Any]] = {}
    for label in ("py", "cli"):
        rdir = tmp_path / f"paused_{label}"
        ready_f = tmp_path / f"ready_{label}.json"
        rel_f = tmp_path / f"release_{label}.go"
        proc = _spawn_worker_cli(
            ["run", "--config", str(toml_path), "--output", str(rdir), "--loss-impl", PURE_HARD_LOSS_REF],
            adapter_spec={
                "precision_preset": "fp32_verification",
                "pause_on_eager_call": 2,
                "ready_file": str(ready_f),
                "release_file": str(rel_f),
            },
        )
        try:
            _wait_for_file(ready_f, proc=proc)
            if label == "py":
                cp_receipts[label] = receipt_to_dict(
                    hl.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))
                )
                stop_receipts[label] = receipt_to_dict(
                    hl.stop(Request(operation="stop", inputs={"run_dir": str(rdir)}))
                )
            else:
                cp_receipts[label] = _assert_cli_success(
                    _run_real_cli(["checkpoint", "--run-dir", str(rdir)]), expected_op="checkpoint"
                )
                stop_receipts[label] = _assert_cli_success(
                    _run_real_cli(["stop", "--run-dir", str(rdir)]), expected_op="stop"
                )
            _touch_release(rel_f)
            out, err = proc.communicate(timeout=60.0)
            assert proc.returncode == 0, f"Paused worker ({label}) failed: {proc.returncode}\n{out}\n{err}"
            d_stopped = _parse_single_json_object(out)
            assert d_stopped["run_status"] == "STOPPED"
            snaps = d_stopped["payload"]["snapshots"]
            assert len(snaps) == 1
            snap_dirs.append((label, rdir, Path(rdir / "snapshots" / snaps[0]["snapshot_id"])))
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)

    assert normalize_receipt_for_parity(cp_receipts["py"]) == normalize_receipt_for_parity(cp_receipts["cli"])
    assert normalize_receipt_for_parity(stop_receipts["py"]) == normalize_receipt_for_parity(stop_receipts["cli"])

    shared_parent_dir = snap_dirs[0][1]
    shared_snap_dir = snap_dirs[0][2]
    parent_hashes_before = snapshot_tree_hashes(shared_parent_dir)

    py_res_dir = tmp_path / "resume_py"
    cli_res_dir = tmp_path / "resume_cli"
    py_resume = receipt_to_dict(
        hl.resume(
            Request(
                operation="resume",
                inputs={"snapshot_ref": str(shared_snap_dir), "output_dir": str(py_res_dir)},
            ),
            extensions=exts,
            adapter=ContractCpuAdapter(),
        )
    )
    cli_resume = _assert_cli_success(
        _run_worker_cli(
            [
                "resume",
                "--snapshot",
                str(shared_snap_dir),
                "--output",
                str(cli_res_dir),
                "--loss-impl",
                PURE_HARD_LOSS_REF,
            ]
        ),
        expected_op="resume",
    )
    assert py_resume["run_status"] == "COMPLETED"
    assert cli_resume["run_status"] == "COMPLETED"
    assert py_resume["payload"]["parent_ref"] == cli_resume["payload"]["parent_ref"]
    assert snapshot_tree_hashes(shared_parent_dir) == parent_hashes_before, "resume mutated shared parent run_dir!"
    assert normalize_receipt_for_parity(py_resume) == normalize_receipt_for_parity(cli_resume)

    # 8. export (json & markdown): API vs CLI + source immutability + no overwrite
    from datetime import datetime
    import hashlib

    def _verify_export_files_on_disk(
        exp_dir: Path,
        exp_receipt: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        files_map = exp_receipt["payload"]["files"]
        assert isinstance(files_map, dict) and files_map
        for req_name in ("export_manifest.json", "summary.json", "resolved_config.json", "history.json"):
            assert req_name in files_map, f"Missing {req_name!r} in export receipt payload.files"
        for relpath, expected_sha in files_map.items():
            fp = exp_dir / relpath
            assert fp.is_file(), f"Exported file missing on disk: {fp}"
            actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
            assert actual_sha == expected_sha, f"On-disk SHA mismatch for {relpath}: {actual_sha} != {expected_sha}"
        summary_doc = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
        manifest_doc = json.loads((exp_dir / "export_manifest.json").read_text(encoding="utf-8"))
        ts_sum = summary_doc.get("exported_at_utc")
        ts_man = manifest_doc.get("exported_at_utc")
        assert isinstance(ts_sum, str) and ts_sum and ts_sum == ts_man
        datetime.fromisoformat(ts_sum.replace("Z", "+00:00"))
        assert manifest_doc["file_hashes"] == {k: v for k, v in files_map.items() if k != "export_manifest.json"}
        assert manifest_doc["export_digest"] == exp_receipt["payload"]["export_digest"]
        return summary_doc, manifest_doc

    def _strip_export_manifest_clock(doc: Mapping[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(dict(doc))
        out.pop("exported_at_utc", None)
        out.pop("export_digest", None)
        if isinstance(out.get("file_hashes"), dict):
            out["file_hashes"].pop("summary.json", None)
        return out

    def _strip_clock_wrapper_file_hashes(receipt_doc: Mapping[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(dict(receipt_doc))
        if isinstance(out.get("payload"), dict) and isinstance(out["payload"].get("files"), dict):
            out["payload"]["files"].pop("summary.json", None)
            out["payload"]["files"].pop("export_manifest.json", None)
        return out

    exp_py_json = tmp_path / "exp_py_json"
    exp_cli_json = tmp_path / "exp_cli_json"
    exp_cli_md = tmp_path / "exp_cli_md"

    py_exp = receipt_to_dict(
        hl.export(
            Request(
                operation="export",
                inputs={"run_dir": str(cli_run_dir), "output_dir": str(exp_py_json), "format": "json"},
            )
        )
    )
    cli_exp = _assert_cli_success(
        _run_real_cli(["export", "--run-dir", str(cli_run_dir), "--output", str(exp_cli_json), "--format", "json"]),
        expected_op="export",
    )
    sum_py_json, man_py_json = _verify_export_files_on_disk(exp_py_json, py_exp)
    sum_cli_json, man_cli_json = _verify_export_files_on_disk(exp_cli_json, cli_exp)
    assert set(py_exp["payload"]["files"].keys()) == set(cli_exp["payload"]["files"].keys())
    for relpath in sorted(py_exp["payload"]["files"]):
        if relpath not in ("summary.json", "export_manifest.json"):
            assert py_exp["payload"]["files"][relpath] == cli_exp["payload"]["files"][relpath], (
                f"Non-clock exported file hash diverged between API and CLI: {relpath}"
            )
    assert {k: v for k, v in sum_py_json.items() if k != "exported_at_utc"} == {
        k: v for k, v in sum_cli_json.items() if k != "exported_at_utc"
    }
    assert _strip_export_manifest_clock(man_py_json) == _strip_export_manifest_clock(man_cli_json)
    assert normalize_receipt_for_parity(_strip_clock_wrapper_file_hashes(py_exp)) == normalize_receipt_for_parity(
        _strip_clock_wrapper_file_hashes(cli_exp)
    )
    assert not (exp_cli_json / "report.md").exists()

    cli_exp_md = _assert_cli_success(
        _run_real_cli(["export", "--run-dir", str(cli_run_dir), "--output", str(exp_cli_md), "--format", "markdown"]),
        expected_op="export",
    )
    sum_md, _man_md = _verify_export_files_on_disk(exp_cli_md, cli_exp_md)
    assert "report.md" in cli_exp_md["payload"]["files"]
    assert (exp_cli_md / "report.md").is_file()
    assert {k: v for k, v in sum_cli_json.items() if k != "exported_at_utc"} == {
        k: v for k, v in sum_md.items() if k != "exported_at_utc"
    }, "Markdown export altered values or rankings compared to JSON export!"
    for relpath in sorted(cli_exp["payload"]["files"]):
        if relpath not in ("summary.json", "export_manifest.json"):
            assert cli_exp_md["payload"]["files"][relpath] == cli_exp["payload"]["files"][relpath], (
                f"Markdown export altered non-clock file hash: {relpath}"
            )
    assert cli_exp_md["payload"]["format"] == "markdown"

    assert snapshot_tree_hashes(cli_run_dir) == run_hashes_before, "export mutated source run_dir!"

    exp_before = snapshot_tree_hashes(exp_cli_json)
    p_overwrite = _run_real_cli(
        ["export", "--run-dir", str(cli_run_dir), "--output", str(exp_cli_json), "--format", "json"]
    )
    _assert_cli_error(p_overwrite, expected_exit_code=3, expected_error_code="DESTINATION", expected_op="export")
    assert snapshot_tree_hashes(exp_cli_json) == exp_before


def test_b2_inapplicable_request_fields_rejected_as_usage(tmp_path: Path) -> None:
    """Inapplicable Request fields must be omitted; passing them fails with USAGE (exit 2)."""
    import hallucination_lab as hl
    from hallucination_lab import ErrorCode, HallucinationLabError, Request

    cfg = make_compact_single_state_config(total_steps=1)
    toml_path = write_toml_config(tmp_path / "req.toml", cfg)

    invalid_requests = [
        Request(operation="status", inputs={"run_dir": str(tmp_path)}, config={"version": 1}),
        Request(operation="status", inputs={"run_dir": str(tmp_path)}, overrides={"run": {"root_seed": 2}}),
        Request(operation="checkpoint", inputs={"run_dir": str(tmp_path)}, config={"version": 1}),
        Request(operation="stop", inputs={"run_dir": str(tmp_path)}, overrides={"run": {"root_seed": 2}}),
        Request(operation="export", inputs={"run_dir": str(tmp_path), "output_dir": str(tmp_path / "e")}, config={"version": 1}),
        Request(operation="resume", inputs={"snapshot_ref": str(tmp_path), "output_dir": str(tmp_path / "r")}, config={"version": 1}),
        Request(operation="resume", inputs={"snapshot_ref": str(tmp_path), "output_dir": str(tmp_path / "r")}, overrides={"run": {"root_seed": 9}}),
        Request(operation="check", inputs={"target_operation": "status", "run_dir": str(tmp_path)}, config={"version": 1}),
        Request(operation="run", inputs={"config_path": str(toml_path), "output_dir": str(tmp_path / "o")}, config=cfg),
    ]
    for req in invalid_requests:
        with pytest.raises(HallucinationLabError) as exc_info:
            hl.execute(req)
        assert exc_info.value.diagnostic.code == ErrorCode.USAGE, (
            f"Expected USAGE for {req.operation}, got {exc_info.value.diagnostic}"
        )


# ===========================================================================
# GROUP C: Config Parsing, Precedence, Path Anchoring & Error Ordering (M1 §4–§5)
# ===========================================================================


def test_c1_toml_vs_mapping_equivalence_precedence_and_no_env_override(tmp_path: Path) -> None:
    """TOML and typed Python mapping yield identical ResolvedConfig; overrides > base > default; zero env override."""
    import hallucination_lab as hl
    from hallucination_lab import ExtensionBindings, ExtensionRef, Request, receipt_to_dict

    dummy_weights = _make_dummy_weights_file(tmp_path)
    cfg = make_compact_single_state_config(total_steps=2, root_seed=11, eval_seed=11, weights_path=str(dummy_weights))
    cfg_minimal = copy.deepcopy(cfg)
    del cfg_minimal["run"]["retain_distograms"]
    toml_path = write_toml_config(tmp_path / "base.toml", cfg_minimal)
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    r_toml = receipt_to_dict(
        hl.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": str(toml_path), "output_dir": str(tmp_path / "o1")},
                overrides={"run": {"root_seed": 99}},
            ),
            extensions=exts,
        )
    )
    r_map = receipt_to_dict(
        hl.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "output_dir": str(tmp_path / "o2")},
                config=cfg_minimal,
                overrides={"run": {"root_seed": 99}},
            ),
            extensions=exts,
        )
    )
    rc_toml = r_toml["payload"]["resolved_config"]
    rc_map = r_map["payload"]["resolved_config"]
    assert rc_toml["config_digest"] == rc_map["config_digest"]
    assert rc_toml["effective"] == rc_map["effective"]
    assert rc_toml["effective"]["run"]["root_seed"] == 99
    assert rc_toml["sources"]["run.root_seed"] == "override"
    assert rc_toml["sources"]["run.eval_seed"] in ("config", "base", "file")
    assert rc_toml["sources"]["run.retain_distograms"] == "default"

    p_env = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(tmp_path / "o3"),
            "--set",
            "run.root_seed=99",
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
        env_extra={
            "HALLUCINATION_LAB_ROOT_SEED": "777",
            "ROOT_SEED": "777",
            "HALLUCINATION_LAB_NUM_MSA": "16",
            "HALLUCINATION_LAB_VJP_MODE": "two_pass",
        },
    )
    d_env = _assert_cli_success(p_env, expected_op="check")
    assert d_env["payload"]["resolved_config"]["config_digest"] == rc_toml["config_digest"]
    assert d_env["payload"]["resolved_config"]["effective"]["run"]["root_seed"] == 99


def test_c2_raw_base_validated_before_overrides_and_forbidden_overrides(tmp_path: Path) -> None:
    """Overrides cannot mask invalid raw base; version/identity overrides, unknown keys & bad types rejected."""
    import hallucination_lab as hl
    from hallucination_lab import ErrorCode, ExtensionBindings, ExtensionRef, HallucinationLabError, Request

    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    bad_base = make_compact_single_state_config(total_steps=2)
    bad_base["run"]["root_seed"] = "not_an_int"
    bad_toml = write_toml_config(tmp_path / "bad_base_type.toml", bad_base)

    with pytest.raises(HallucinationLabError) as exc_py:
        hl.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": str(bad_toml), "output_dir": str(tmp_path / "o")},
                overrides={"run": {"root_seed": 42}},
            ),
            extensions=exts,
        )
    assert exc_py.value.diagnostic.code == ErrorCode.CONFIG

    p_cli = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(bad_toml),
            "--output",
            str(tmp_path / "o"),
            "--set",
            "run.root_seed=42",
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    _assert_cli_error(p_cli, expected_exit_code=2, expected_error_code="CONFIG", expected_op="check")

    unk_base = make_compact_single_state_config(total_steps=2)
    unk_base["run"]["mystery_knob"] = 123
    unk_toml = write_toml_config(tmp_path / "unk_base.toml", unk_base)
    p_unk = _run_real_cli(
        ["check", "--operation", "run", "--config", str(unk_toml), "--output", str(tmp_path / "o"), "--loss-impl", PURE_HARD_LOSS_REF]
    )
    _assert_cli_error(p_unk, expected_exit_code=2, expected_error_code="CONFIG", expected_op="check")

    no_ver = make_compact_single_state_config(total_steps=2)
    del no_ver["version"]
    no_ver_toml = write_toml_config(tmp_path / "no_ver.toml", no_ver)
    p_nover = _run_real_cli(
        ["check", "--operation", "run", "--config", str(no_ver_toml), "--output", str(tmp_path / "o"), "--loss-impl", PURE_HARD_LOSS_REF]
    )
    _assert_cli_error(p_nover, expected_exit_code=2, expected_error_code="CONFIG", expected_op="check")

    valid_toml = write_toml_config(tmp_path / "valid.toml", make_compact_single_state_config(total_steps=2))
    p_ver_ovr = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(valid_toml),
            "--output",
            str(tmp_path / "o"),
            "--set",
            "version=1",
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    _assert_cli_error(p_ver_ovr, expected_exit_code=2, expected_error_code="CONFIG", expected_op="check")

    for immutable_override in (
        "loss.id=other.loss",
        "loss.version=2.0.0",
        "optimizer.id=hallucination_lab.sgd",
        "optimizer.version=2.0.0",
    ):
        p_id_ovr = _run_real_cli(
            [
                "check",
                "--operation",
                "run",
                "--config",
                str(valid_toml),
                "--output",
                str(tmp_path / "o"),
                "--set",
                immutable_override,
                "--loss-impl",
                PURE_HARD_LOSS_REF,
            ]
        )
        _assert_cli_error(p_id_ovr, expected_exit_code=2, expected_error_code="CONFIG", expected_op="check")

    p_dup_set = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(valid_toml),
            "--output",
            str(tmp_path / "o"),
            "--set",
            "run.root_seed=1",
            "--set",
            "run.root_seed=2",
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    _assert_cli_error(p_dup_set, expected_exit_code=2, expected_error_code="USAGE")

    bad_utf8 = tmp_path / "bad_utf8.toml"
    bad_utf8.write_bytes(b"\xff\xfeversion = 1\n")
    p_utf8 = _run_real_cli(
        ["check", "--operation", "run", "--config", str(bad_utf8), "--output", str(tmp_path / "o")]
    )
    _assert_cli_error(p_utf8, expected_exit_code=2, expected_error_code="CONFIG", expected_op="check")


def test_c3_relative_path_anchoring_toml_parent_vs_invocation_cwd(tmp_path: Path) -> None:
    """Relative paths in TOML anchor to TOML parent dir; direct mappings/overrides anchor to invocation cwd."""
    import hallucination_lab as hl
    from hallucination_lab import ExtensionBindings, ExtensionRef, Request, receipt_to_dict

    tpl_src = M3_INPUT_FIXTURES_DIR / "template_helix_6res.cif"
    assert tpl_src.is_file(), f"Expected M3 fixture {tpl_src}"

    dir_file = tmp_path / "file_tree"
    assets_dir = dir_file / "assets"
    cfg_dir = dir_file / "configs"
    assets_dir.mkdir(parents=True)
    cfg_dir.mkdir(parents=True)
    shutil.copy2(tpl_src, assets_dir / "tpl_file.cif")

    dir_cwd = tmp_path / "other_cwd"
    (dir_cwd / "cwd_assets").mkdir(parents=True)
    shutil.copy2(tpl_src, dir_cwd / "cwd_assets" / "tpl_cwd.cif")

    dummy_weights = _make_dummy_weights_file(tmp_path)
    cfg_file = make_compact_single_state_config(
        total_steps=1,
        template_mmcif_path="../assets/tpl_file.cif",
        weights_path=str(dummy_weights),
    )
    toml_path = write_toml_config(cfg_dir / "anchored.toml", cfg_file)

    p_toml_ok = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(tmp_path / "out_anchor_1"),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
        cwd=dir_cwd,
    )
    d_toml_ok = _assert_cli_success(p_toml_ok, expected_op="check")
    assert d_toml_ok["payload"]["ok"] is True

    cfg_direct = make_compact_single_state_config(
        total_steps=1,
        template_mmcif_path="cwd_assets/tpl_cwd.cif",
        weights_path=str(dummy_weights),
    )
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    orig_cwd = os.getcwd()
    try:
        os.chdir(dir_cwd)
        r_direct = receipt_to_dict(
            hl.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "run", "output_dir": str(tmp_path / "out_anchor_2")},
                    config=cfg_direct,
                ),
                extensions=exts,
            )
        )
        assert r_direct["payload"]["ok"] is True
    finally:
        os.chdir(orig_cwd)

    orig_cwd = os.getcwd()
    try:
        os.chdir(cfg_dir)
        with pytest.raises(hl.HallucinationLabError) as exc_miss:
            hl.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "run", "output_dir": str(tmp_path / "out_anchor_3")},
                    config=cfg_direct,
                ),
                extensions=exts,
            )
        assert exc_miss.value.diagnostic.code == hl.ErrorCode.READ
    finally:
        os.chdir(orig_cwd)


def test_c4_deterministic_error_precedence_and_field_sorting(tmp_path: Path) -> None:
    """Verify exact M1 §5 error precedence (1..7) and same-phase sorted field reporting on API & CLI."""
    import hallucination_lab as hl
    from hallucination_lab import ErrorCode, ExtensionBindings, ExtensionRef, HallucinationLabError, Request

    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    # 1 vs 2: USAGE before READ
    p_u_before_r = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(tmp_path / "missing.toml"),
            "--output",
            str(tmp_path / "o1"),
            "--output",
            str(tmp_path / "o2"),
        ]
    )
    _assert_cli_error(p_u_before_r, expected_exit_code=2, expected_error_code="USAGE")

    # 2 vs 3: Missing config + unknown override -> READ (3)
    with pytest.raises(HallucinationLabError) as exc_r_py:
        hl.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": str(tmp_path / "missing.toml"), "output_dir": str(tmp_path / "o")},
                overrides={"unknown": {"field": 1}},
            ),
            extensions=exts,
        )
    assert exc_r_py.value.diagnostic.code == ErrorCode.READ
    assert exc_r_py.value.diagnostic.related_ids.get("reason") == "missing"

    p_r_cli = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(tmp_path / "missing.toml"),
            "--output",
            str(tmp_path / "o"),
            "--set",
            "unknown.field=1",
        ]
    )
    d_r_cli = _assert_cli_error(p_r_cli, expected_exit_code=3, expected_error_code="READ", expected_op="check")
    assert d_r_cli["error"]["related_ids"].get("reason") == "missing"

    if os.geteuid() != 0:
        unreadable = tmp_path / "unreadable.toml"
        unreadable.write_text("version = 1\n", encoding="utf-8")
        unreadable.chmod(0o000)
        try:
            p_perm = _run_real_cli(
                ["check", "--operation", "run", "--config", str(unreadable), "--output", str(tmp_path / "o")]
            )
            d_perm = _assert_cli_error(p_perm, expected_exit_code=3, expected_error_code="READ", expected_op="check")
            assert d_perm["error"]["related_ids"].get("reason") == "permission"
        finally:
            unreadable.chmod(stat.S_IRUSR | stat.S_IWUSR)

    # Inside CONFIG: unsupported version + unknown key -> reports version FIRST
    bad_ver_unk = make_compact_single_state_config(total_steps=1)
    bad_ver_unk["version"] = 99
    bad_ver_unk["a_unknown_first"] = True
    bad_ver_toml = write_toml_config(tmp_path / "bad_ver_unk.toml", bad_ver_unk)
    p_ver = _run_real_cli(
        ["check", "--operation", "run", "--config", str(bad_ver_toml), "--output", str(tmp_path / "o"), "--loss-impl", PURE_HARD_LOSS_REF]
    )
    d_ver = _assert_cli_error(p_ver, expected_exit_code=2, expected_error_code="CONFIG", expected_op="check")
    assert "version" in str(d_ver["error"]["field"]).lower()

    # Same-phase multi-field sorting across API & CLI:
    # (a) cross-section known errors: model.num_msa < run.root_seed
    multi_bad = make_compact_single_state_config(total_steps=1)
    multi_bad["run"]["root_seed"] = "bad_str"
    multi_bad["model"]["num_msa"] = -5
    multi_bad_toml = write_toml_config(tmp_path / "multi_bad.toml", multi_bad)
    with pytest.raises(HallucinationLabError) as exc_sort_py:
        hl.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": str(multi_bad_toml), "output_dir": str(tmp_path / "o")},
            ),
            extensions=exts,
        )
    p_sort_cli = _run_real_cli(
        ["check", "--operation", "run", "--config", str(multi_bad_toml), "--output", str(tmp_path / "o"), "--loss-impl", PURE_HARD_LOSS_REF]
    )
    d_sort_cli = _assert_cli_error(p_sort_cli, expected_exit_code=2, expected_error_code="CONFIG", expected_op="check")
    assert exc_sort_py.value.diagnostic.field == d_sort_cli["error"]["field"] == "model.num_msa"

    # (b) unknown top-level key mixed with known section error: loss.id < z_unknown
    mix_top = make_compact_single_state_config(total_steps=1)
    mix_top["z_unknown"] = True
    mix_top["loss"]["id"] = 123
    mix_top_toml = write_toml_config(tmp_path / "mix_top.toml", mix_top)
    p_mix_top = _run_real_cli(
        ["check", "--operation", "run", "--config", str(mix_top_toml), "--output", str(tmp_path / "o"), "--loss-impl", PURE_HARD_LOSS_REF]
    )
    d_mix_top = _assert_cli_error(p_mix_top, expected_exit_code=2, expected_error_code="CONFIG", expected_op="check")
    assert d_mix_top["error"]["field"] == "loss.id", (
        f"Expected 'loss.id' before 'z_unknown', got {d_mix_top['error']['field']!r}"
    )

    # (c) same-section unknown key mixed with known error: run.root_seed < run.z_unknown
    mix_sec = make_compact_single_state_config(total_steps=1)
    mix_sec["run"]["z_unknown"] = 1
    mix_sec["run"]["root_seed"] = "bad"
    mix_sec_toml = write_toml_config(tmp_path / "mix_sec.toml", mix_sec)
    p_mix_sec = _run_real_cli(
        ["check", "--operation", "run", "--config", str(mix_sec_toml), "--output", str(tmp_path / "o"), "--loss-impl", PURE_HARD_LOSS_REF]
    )
    d_mix_sec = _assert_cli_error(p_mix_sec, expected_exit_code=2, expected_error_code="CONFIG", expected_op="check")
    assert d_mix_sec["error"]["field"] == "run.root_seed", (
        f"Expected 'run.root_seed' before 'run.z_unknown', got {d_mix_sec['error']['field']!r}"
    )

    # (d) merged missing required fields: loss < problem.states
    merged_miss = make_compact_single_state_config(total_steps=1)
    del merged_miss["loss"]
    del merged_miss["problem"]["states"]
    merged_miss_toml = write_toml_config(tmp_path / "merged_miss.toml", merged_miss)
    p_merged_miss = _run_real_cli(
        ["check", "--operation", "run", "--config", str(merged_miss_toml), "--output", str(tmp_path / "o")]
    )
    d_merged_miss = _assert_cli_error(p_merged_miss, expected_exit_code=2, expected_error_code="CONFIG", expected_op="check")
    assert d_merged_miss["error"]["field"] == "loss", (
        f"Expected 'loss' before 'problem.states' in config.merged, got {d_merged_miss['error']['field']!r}"
    )

    # 3 vs 6: Illegal export format + existing target -> CONFIG (2) BEFORE DESTINATION (3)
    valid_toml = write_toml_config(tmp_path / "ok_for_export.toml", make_compact_single_state_config(total_steps=1))
    run_dir = tmp_path / "completed_run"
    _assert_cli_success(
        _run_worker_cli(["run", "--config", str(valid_toml), "--output", str(run_dir), "--loss-impl", PURE_HARD_LOSS_REF]),
        expected_op="run",
    )
    existing_exp = tmp_path / "existing_export_dir"
    existing_exp.mkdir()
    p_exp_fmt = _run_real_cli(
        ["export", "--run-dir", str(run_dir), "--output", str(existing_exp), "--format", "xml"]
    )
    _assert_cli_error(p_exp_fmt, expected_exit_code=2, expected_error_code="CONFIG", expected_op="export")

    # 5 vs 6: Resume incompatible identity + existing target -> INTEGRITY (4) BEFORE DESTINATION (3)
    ready_f = tmp_path / "prec_ready.json"
    rel_f = tmp_path / "prec_rel.go"
    snap_run = tmp_path / "prec_snap_run"
    proc = _spawn_worker_cli(
        ["run", "--config", str(valid_toml), "--output", str(snap_run), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={"pause_on_eager_call": 1, "ready_file": str(ready_f), "release_file": str(rel_f)},
    )
    try:
        _wait_for_file(ready_f, proc=proc)
        _assert_cli_success(_run_real_cli(["checkpoint", "--run-dir", str(snap_run)]), expected_op="checkpoint")
        _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(snap_run)]), expected_op="stop")
        _touch_release(rel_f)
        out, err = proc.communicate(timeout=60.0)
        assert proc.returncode == 0, f"Snapshot worker failed:\n{out}\n{err}"
        snaps = _parse_single_json_object(out)["payload"]["snapshots"]
        snap_path = snap_run / "snapshots" / snaps[0]["snapshot_id"]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    existing_resume_dest = tmp_path / "existing_resume_dest"
    existing_resume_dest.mkdir()
    p_int_before_dest = _run_worker_cli(
        [
            "resume",
            "--snapshot",
            str(snap_path),
            "--output",
            str(existing_resume_dest),
            "--loss-impl",
            ALTERED_VERSION_LOSS_REF,
        ]
    )
    _assert_cli_error(p_int_before_dest, expected_exit_code=4, expected_error_code="INTEGRITY", expected_op="resume")


@pytest.mark.parametrize(
    "case_id",
    [
        "top_z_unknown_vs_loss.id",
        "top_a_unknown_vs_loss.id",
        "same_sec_run.z_unknown_vs_run.root_seed",
        "same_sec_run.root_seed_vs_run.vjp_mode",
        "cross_sec_loss.id_vs_model_vs_run",
        "merged_missing_loss_vs_problem.states",
        "merged_missing_loss_vs_schedule",
        "merged_missing_eval.loss.id_vs_problem.states",
        "merged_opt_params_z_bad_vs_b1",
        "overrides_z_unknown_vs_model.num_msa",
        "overrides_imm_optimizer.id_vs_model.num_msa",
        "inter_phase_version_before_base_a_unknown",
        "inter_phase_base_before_overrides_a_unknown",
    ],
)
def test_c5_direct_config_same_phase_field_sorting_counterexamples(case_id: str) -> None:
    """Independent counterexamples for M1 §5 same-phase field-path sorting directly on config.resolve_config."""
    from hallucination_lab.config import resolve_config
    from hallucination_lab.contracts import ErrorCode, HallucinationLabError

    overrides: Mapping[str, Any] | None = None
    operation = "run"

    if case_id == "top_z_unknown_vs_loss.id":
        cfg = make_compact_single_state_config(total_steps=2)
        cfg["z_unknown"] = True
        cfg["loss"]["id"] = 123
        expected_phase, expected_field = "config.base", "loss.id"
    elif case_id == "top_a_unknown_vs_loss.id":
        cfg = make_compact_single_state_config(total_steps=2)
        cfg["a_unknown"] = True
        cfg["loss"]["id"] = 123
        expected_phase, expected_field = "config.base", "config"
    elif case_id == "same_sec_run.z_unknown_vs_run.root_seed":
        cfg = make_compact_single_state_config(total_steps=2)
        cfg["run"]["z_unknown"] = 1
        cfg["run"]["root_seed"] = "bad"
        expected_phase, expected_field = "config.base", "run.root_seed"
    elif case_id == "same_sec_run.root_seed_vs_run.vjp_mode":
        cfg = make_compact_single_state_config(total_steps=2)
        cfg["run"]["vjp_mode"] = "invalid_vjp"
        cfg["run"]["root_seed"] = "bad"
        expected_phase, expected_field = "config.base", "run.root_seed"
    elif case_id == "cross_sec_loss.id_vs_model_vs_run":
        cfg = make_compact_single_state_config(total_steps=2)
        cfg["run"]["root_seed"] = "bad"
        cfg["model"]["num_msa"] = -1
        cfg["loss"]["id"] = 123
        expected_phase, expected_field = "config.base", "loss.id"
    elif case_id == "merged_missing_loss_vs_problem.states":
        cfg = make_compact_single_state_config(total_steps=2)
        del cfg["loss"]
        del cfg["problem"]["states"]
        expected_phase, expected_field = "config.merged", "loss"
    elif case_id == "merged_missing_loss_vs_schedule":
        cfg = make_compact_single_state_config(total_steps=2)
        del cfg["loss"]
        del cfg["schedule"]
        expected_phase, expected_field = "config.merged", "loss"
    elif case_id == "merged_missing_eval.loss.id_vs_problem.states":
        cfg = make_zero_var_score_config()
        cfg["eval"]["loss"] = {}
        del cfg["problem"]["states"]
        operation = "score"
        expected_phase, expected_field = "config.merged", "eval.loss.id"
    elif case_id == "merged_opt_params_z_bad_vs_b1":
        # Raw base invalid built-in Adam params fail in config.base before overrides,
        # while still enforcing same-phase field sorting (optimizer.params.b1 < optimizer.params.z_bad_opt).
        cfg = make_compact_single_state_config(total_steps=2, optimizer_params={"z_bad_opt": 1, "b1": 2.0})
        expected_phase, expected_field = "config.base", "optimizer.params.b1"
    elif case_id == "overrides_z_unknown_vs_model.num_msa":
        cfg = make_compact_single_state_config(total_steps=2)
        overrides = {"z_unknown_ov": 1, "model": {"num_msa": -5}}
        expected_phase, expected_field = "config.overrides", "model.num_msa"
    elif case_id == "overrides_imm_optimizer.id_vs_model.num_msa":
        cfg = make_compact_single_state_config(total_steps=2)
        overrides = {"optimizer": {"id": "other.opt"}, "model": {"num_msa": -5}}
        expected_phase, expected_field = "config.overrides", "model.num_msa"
    elif case_id == "inter_phase_version_before_base_a_unknown":
        cfg = make_compact_single_state_config(total_steps=2)
        cfg["version"] = 2
        cfg["a_unknown"] = True
        expected_phase, expected_field = "config.version", "version"
    elif case_id == "inter_phase_base_before_overrides_a_unknown":
        cfg = make_compact_single_state_config(total_steps=2)
        cfg["run"]["root_seed"] = "bad"
        overrides = {"a_unknown_ov": 1}
        expected_phase, expected_field = "config.base", "run.root_seed"
    else:
        raise AssertionError(f"Unhandled case_id: {case_id}")

    with pytest.raises(HallucinationLabError) as exc_info:
        resolve_config(config=cfg, overrides=overrides, operation=operation)  # type: ignore[arg-type]
    diag = exc_info.value.diagnostic
    assert diag.code == ErrorCode.CONFIG
    assert diag.phase == expected_phase, f"[{case_id}] Expected phase {expected_phase!r}, got {diag.phase!r} ({diag.field!r})"
    assert diag.field == expected_field, (
        f"[{case_id}] M1 §5 same-phase sorting violated in {expected_phase}: expected field {expected_field!r}, "
        f"got {diag.field!r} ({diag.message})"
    )
    if case_id == "top_a_unknown_vs_loss.id":
        assert "unknown" in diag.message.lower()
        assert "a_unknown" not in str(diag.field)
        assert "a_unknown" not in str(diag.message)

def test_c6_direct_config_schema_nested_coverage_and_defaults() -> None:
    """Verify CONFIG_SCHEMA covers nested user-tunable fields (M1 §4) and matches effective defaults."""
    from hallucination_lab.config import CONFIG_SCHEMA, resolve_config

    schema_paths = set(CONFIG_SCHEMA.keys())

    # Nested user-tunable fields under problem.states, schedule.phases, schedule.adaptive_plateau, eval.loss
    # must have explicit parameter entries rather than opaque container-only declarations.
    has_state_nested = any(p.startswith("problem.states") and p != "problem.states" for p in schema_paths)
    has_phase_nested = any(p.startswith("schedule.phases") and p != "schedule.phases" for p in schema_paths)
    has_plateau_nested = any(
        p.startswith("schedule.adaptive_plateau.") for p in schema_paths
    )
    has_eval_loss_nested = any(p.startswith("eval.loss.") for p in schema_paths)
    assert has_state_nested, "CONFIG_SCHEMA lacks nested parameter specs under problem.states (chains/templates/bindings)."
    assert has_phase_nested, "CONFIG_SCHEMA lacks nested parameter specs under schedule.phases (SchedulePhaseSpec/curves)."
    assert has_plateau_nested, "CONFIG_SCHEMA lacks nested parameter specs under schedule.adaptive_plateau."
    assert has_eval_loss_nested, "CONFIG_SCHEMA lacks nested parameter specs under eval.loss."

    # Check top-level defaults in CONFIG_SCHEMA agree with resolved effective defaults
    minimal = make_compact_single_state_config(total_steps=2)
    del minimal["run"]["root_seed"]
    del minimal["run"]["retain_distograms"]
    del minimal["model"]["num_msa"]
    rc = resolve_config(config=minimal, operation="run")
    assert rc.effective["run"]["root_seed"] == CONFIG_SCHEMA["run.root_seed"].default
    assert rc.effective["run"]["retain_distograms"] == CONFIG_SCHEMA["run.retain_distograms"].default
    assert rc.effective["model"]["num_msa"] == CONFIG_SCHEMA["model.num_msa"].default


def test_c7_direct_config_toml_mapping_precedence_and_relative_paths(tmp_path: Path) -> None:
    """Direct CPU checks on config.resolve_config: TOML==Mapping, relative paths, READ missing/perm, export format."""
    from hallucination_lab.config import resolve_config, validate_export_format
    from hallucination_lab.contracts import ErrorCode, HallucinationLabError

    tpl_src = M3_INPUT_FIXTURES_DIR / "template_helix_6res.cif"
    dir_file = tmp_path / "file_root"
    (dir_file / "assets").mkdir(parents=True)
    (dir_file / "sub").mkdir(parents=True)
    shutil.copy2(tpl_src, dir_file / "assets" / "t.cif")

    other_base = tmp_path / "other_base"
    other_base.mkdir()

    cfg = make_compact_single_state_config(total_steps=2, template_mmcif_path="../assets/t.cif")
    toml_path = write_toml_config(dir_file / "sub" / "cfg.toml", cfg)

    rc_toml = resolve_config(config_path=toml_path, overrides={"run": {"root_seed": 77}}, base_dir=other_base, operation="run")
    resolved_tpl = rc_toml.effective["problem"]["states"][0]["chains"][0]["templates"][0]["mmcif_path"]
    assert Path(resolved_tpl) == (dir_file / "assets" / "t.cif").resolve()
    assert rc_toml.sources["run.root_seed"] == "override"
    assert rc_toml.effective["run"]["root_seed"] == 77

    # Equivalent mapping with explicit base_dir == toml parent produces identical effective & config_digest
    rc_map = resolve_config(config=cfg, overrides={"run": {"root_seed": 77}}, base_dir=dir_file / "sub", operation="run")
    assert rc_toml.config_digest == rc_map.config_digest
    assert rc_toml.effective == rc_map.effective

    # Export format validation rejects illegal format with CONFIG
    assert validate_export_format("json") == "json"
    assert validate_export_format("markdown") == "markdown"
    with pytest.raises(HallucinationLabError) as exc_fmt:
        validate_export_format("xml")
    assert exc_fmt.value.diagnostic.code == ErrorCode.CONFIG

    # Missing file + unknown override -> READ with structured reason='missing' (before CONFIG)
    with pytest.raises(HallucinationLabError) as exc_miss:
        resolve_config(config_path=tmp_path / "missing.toml", overrides={"z_bad": 1})
    assert exc_miss.value.diagnostic.code == ErrorCode.READ
    assert exc_miss.value.diagnostic.related_ids.get("reason") == "missing"

    if os.geteuid() != 0:
        unreadable = tmp_path / "unreadable_direct.toml"
        unreadable.write_text("version = 1\n", encoding="utf-8")
        unreadable.chmod(0o000)
        try:
            with pytest.raises(HallucinationLabError) as exc_perm:
                resolve_config(config_path=unreadable, overrides={"z_bad": 1})
            assert exc_perm.value.diagnostic.code == ErrorCode.READ
            assert exc_perm.value.diagnostic.related_ids.get("reason") == "permission"
        finally:
            unreadable.chmod(stat.S_IRUSR | stat.S_IWUSR)



@pytest.mark.parametrize(
    "case_id",
    [
        "builtin_adam_bad_base_lr_masked_by_override",
        "override_eval_loss_null_alters_identity",
        "override_parent_null_then_child_conflict",
        "override_child_then_parent_null_conflict",
        "design_vars_non_str_duplicate_key",
        "aa_alphabet_unhashable_list_item_clean_config_error",
        "diagnostic_redacts_secret_raw_input_value",
    ],
)
def test_c8_direct_config_edge_counterexamples(case_id: str) -> None:
    """Black-box counterexamples for M1 §4–§5 config raw validation, identity protection, types, and redaction."""
    from hallucination_lab.config import nest_dotted_overrides, resolve_config
    from hallucination_lab.contracts import ErrorCode, HallucinationLabError, diagnostic_to_dict

    if case_id == "builtin_adam_bad_base_lr_masked_by_override":
        cfg = make_compact_single_state_config(total_steps=2, optimizer_params={"learning_rate": "oops"})
        with pytest.raises(HallucinationLabError) as exc:
            resolve_config(config=cfg, overrides={"optimizer": {"params": {"learning_rate": 0.1}}}, operation="run")
        assert exc.value.diagnostic.code == ErrorCode.CONFIG
    elif case_id == "override_eval_loss_null_alters_identity":
        cfg = make_compact_single_state_config(
            total_steps=2,
            eval_loss={
                "id": "m4_fixture.eval_b",
                "version": "1.0.0",
                "params": {},
                "direction": "minimize",
                "comparability_scope": "scope_b",
            },
        )
        with pytest.raises(HallucinationLabError) as exc:
            resolve_config(config=cfg, overrides={"eval": {"loss": None}}, operation="run")
        assert exc.value.diagnostic.code == ErrorCode.CONFIG
    elif case_id == "override_parent_null_then_child_conflict":
        with pytest.raises(HallucinationLabError) as exc:
            nest_dotted_overrides([("run", None), ("run.root_seed", 1)])
        assert exc.value.diagnostic.code in (ErrorCode.USAGE, ErrorCode.CONFIG)
    elif case_id == "override_child_then_parent_null_conflict":
        with pytest.raises(HallucinationLabError) as exc:
            nest_dotted_overrides([("run.root_seed", 1), ("run", None)])
        assert exc.value.diagnostic.code in (ErrorCode.USAGE, ErrorCode.CONFIG)
    elif case_id == "design_vars_non_str_duplicate_key":
        cfg = make_compact_single_state_config(total_steps=2)
        cfg["problem"]["design_vars"] = {1: 2, "1": 3}  # type: ignore[dict-item]
        with pytest.raises(HallucinationLabError) as exc:
            resolve_config(config=cfg, operation="run")
        assert exc.value.diagnostic.code == ErrorCode.CONFIG
    elif case_id == "aa_alphabet_unhashable_list_item_clean_config_error":
        cfg = make_compact_single_state_config(total_steps=2)
        cfg["problem"]["aa_alphabet"] = [["A"]] + list("RNDCQEGHILKMFPSTWYV")
        with pytest.raises(HallucinationLabError) as exc:
            resolve_config(config=cfg, operation="run")
        assert exc.value.diagnostic.code == ErrorCode.CONFIG
    elif case_id == "diagnostic_redacts_secret_raw_input_value":
        secret = "SUPER_SECRET_RAW_INPUT_98765"
        cfg = make_compact_single_state_config(total_steps=2)
        cfg["run"]["root_seed"] = secret
        with pytest.raises(HallucinationLabError) as exc:
            resolve_config(config=cfg, operation="run")
        assert exc.value.diagnostic.code == ErrorCode.CONFIG
        assert_diagnostic_redacted(diagnostic_to_dict(exc.value.diagnostic), forbidden_substrings=(secret,))
    else:
        raise AssertionError(f"Unhandled case_id: {case_id}")

# ===========================================================================
# GROUP D: Concurrency, Control Races & Failure Integrity (M1 §3, §5; Core §4)
# ===========================================================================


def test_d1_concurrent_same_destination_at_most_one_succeeds(tmp_path: Path) -> None:
    """Concurrent multi-process run targeting the same output_dir allows at most one winner."""
    cfg = make_compact_single_state_config(total_steps=2)
    toml_path = write_toml_config(tmp_path / "race.toml", cfg)
    shared_dest = tmp_path / "contested_run_dir"

    procs = [
        _spawn_worker_cli(
            ["run", "--config", str(toml_path), "--output", str(shared_dest), "--loss-impl", PURE_HARD_LOSS_REF],
            adapter_spec={"sleep_on_eager_call_s": 0.05},
        )
        for _ in range(4)
    ]
    results = []
    for p in procs:
        out, err = p.communicate(timeout=90.0)
        results.append((p.returncode, out, err))

    winners = [r for r in results if r[0] == 0]
    losers = [r for r in results if r[0] != 0]
    assert len(winners) == 1, f"Expected exactly 1 concurrent winner, got {len(winners)}: {[r[0] for r in results]}"
    assert len(losers) == 3
    for rc, out, err in losers:
        assert rc == 3, f"Concurrent loser must exit DESTINATION (3), got {rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        assert out.strip() == ""
        err_receipt = _parse_cli_error_receipt_from_stderr(err)
        assert err_receipt["error"]["code"] == "DESTINATION"

    st = _assert_cli_success(_run_real_cli(["status", "--run-dir", str(shared_dest)]), expected_op="status")
    assert st["run_status"] == "COMPLETED"
    assert st["payload"]["exportable"] is True


def test_d2_control_accepted_vs_done_idempotency_checkpoint_before_stop_and_terminal_stop(tmp_path: Path) -> None:
    """Verify ACCEPTED != DONE, duplicate idempotency, checkpoint-before-stop order, and terminal stop."""
    cfg = make_compact_single_state_config(total_steps=5, precision_preset="fp32_verification", eval_rng_policy="per_step")
    toml_path = write_toml_config(tmp_path / "ctrl.toml", cfg)
    run_dir = tmp_path / "ctrl_run"
    ready_f = tmp_path / "ctrl_ready.json"
    rel_f = tmp_path / "ctrl_release.go"

    proc = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_dir), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={
            "precision_preset": "fp32_verification",
            "pause_on_eager_call": 3,
            "ready_file": str(ready_f),
            "release_file": str(rel_f),
        },
    )
    try:
        _wait_for_file(ready_f, proc=proc)

        st_live = _assert_cli_success(_run_real_cli(["status", "--run-dir", str(run_dir)]), expected_op="status")
        assert st_live["run_status"] == "RUNNING"
        assert st_live["payload"]["owner_alive"] is True
        assert st_live["payload"]["liveness"] == "alive"
        assert st_live["payload"]["exportable"] is False

        p_exp_running = _run_real_cli(["export", "--run-dir", str(run_dir), "--output", str(tmp_path / "exp_running")])
        _assert_cli_error(p_exp_running, expected_exit_code=4, expected_error_code="CONTRACT", expected_op="export")
        assert not (tmp_path / "exp_running").exists()

        stop1 = _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(run_dir)]), expected_op="stop")
        assert stop1["request_status"] == "ACCEPTED"
        assert stop1["payload"]["already_terminal"] is False
        assert stop1["payload"]["deduplicated"] is False
        stop_req_id = stop1["payload"]["control_request_id"]

        stop2 = _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(run_dir)]), expected_op="stop")
        assert stop2["request_status"] == "ACCEPTED"
        assert stop2["payload"]["deduplicated"] is True
        assert stop2["payload"]["control_request_id"] == stop_req_id

        cp1 = _assert_cli_success(_run_real_cli(["checkpoint", "--run-dir", str(run_dir)]), expected_op="checkpoint")
        assert cp1["request_status"] == "ACCEPTED"
        assert cp1["payload"]["control_status"] == "ACCEPTED"
        assert cp1["payload"]["deduplicated"] is False
        cp_req_id = cp1["payload"]["control_request_id"]

        cp2 = _assert_cli_success(_run_real_cli(["checkpoint", "--run-dir", str(run_dir)]), expected_op="checkpoint")
        assert cp2["request_status"] == "ACCEPTED"
        assert cp2["payload"]["deduplicated"] is True
        assert cp2["payload"]["control_request_id"] == cp_req_id

        st_pending = _assert_cli_success(_run_real_cli(["status", "--run-dir", str(run_dir)]), expected_op="status")
        reqs_by_id = {r["request_id"]: r for r in st_pending["payload"]["control_requests"]}
        assert reqs_by_id[cp_req_id]["status"] == "ACCEPTED"
        assert reqs_by_id[stop_req_id]["status"] == "ACCEPTED"
        assert st_pending["payload"]["snapshots"] == [], "Snapshot must not be confirmed before commit/checkpoint runs!"

        _touch_release(rel_f)
        out, err = proc.communicate(timeout=60.0)
        assert proc.returncode == 0, f"Worker failed:\n{out}\n{err}"
        d_fin = _parse_single_json_object(out)
        assert d_fin["run_status"] == "STOPPED"
        assert d_fin["payload"]["stopped_early"] is True
        assert d_fin["payload"]["num_commits"] == 3
        assert d_fin["payload"]["final"] is not None
        assert d_fin["payload"]["best"] is not None
        assert d_fin["payload"]["exportable"] is True
        assert len(d_fin["payload"]["snapshots"]) == 1
        assert d_fin["payload"]["snapshots"][0]["commit_seq"] == 2
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    st_done = _assert_cli_success(_run_real_cli(["status", "--run-dir", str(run_dir)]), expected_op="status")
    reqs_done = {r["request_id"]: r for r in st_done["payload"]["control_requests"]}
    assert reqs_done[cp_req_id]["status"] == "DONE"
    assert reqs_done[stop_req_id]["status"] == "DONE"
    assert reqs_done[cp_req_id]["commit_seq"] == 2

    exp_stopped = tmp_path / "exp_stopped"
    d_exp = _assert_cli_success(
        _run_real_cli(["export", "--run-dir", str(run_dir), "--output", str(exp_stopped), "--format", "markdown"]),
        expected_op="export",
    )
    assert d_exp["payload"]["run_status"] == "STOPPED"
    assert d_exp["payload"]["stopped_early"] is True
    exp_manifest = json.loads((exp_stopped / "export_manifest.json").read_text(encoding="utf-8"))
    assert exp_manifest["stopped_early"] is True
    assert exp_manifest["run_status"] == "STOPPED"

    hashes_before_stop = snapshot_tree_hashes(run_dir)
    stop_after = _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(run_dir)]), expected_op="stop")
    assert stop_after["request_status"] == "DONE"
    assert stop_after["run_status"] == "STOPPED"
    assert stop_after["payload"]["already_terminal"] is True
    assert snapshot_tree_hashes(run_dir) == hashes_before_stop, "Terminal stop mutated source run_dir!"


def test_d3_completion_priority_over_late_control_requests(tmp_path: Path) -> None:
    """When final step completes concurrently with stop/checkpoint, COMPLETED wins and unexecuted stop is REJECTED."""
    cfg = make_compact_single_state_config(total_steps=2, precision_preset="fp32_verification", eval_rng_policy="per_step")
    toml_path = write_toml_config(tmp_path / "comp_race.toml", cfg)
    run_dir = tmp_path / "comp_race_run"
    ready_f = tmp_path / "comp_ready.json"
    rel_f = tmp_path / "comp_release.go"

    proc = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_dir), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={
            "precision_preset": "fp32_verification",
            "pause_on_eager_call": 3,
            "ready_file": str(ready_f),
            "release_file": str(rel_f),
        },
    )
    try:
        _wait_for_file(ready_f, proc=proc)
        stop_req = _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(run_dir)]), expected_op="stop")
        assert stop_req["request_status"] == "ACCEPTED"
        stop_id = stop_req["payload"]["control_request_id"]

        _touch_release(rel_f)
        out, err = proc.communicate(timeout=60.0)
        assert proc.returncode == 0, f"Worker failed:\n{out}\n{err}"
        d_done = _parse_single_json_object(out)
        assert d_done["run_status"] == "COMPLETED", "Normal completion must take priority over late stop!"
        assert d_done["payload"]["stopped_early"] is False
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    st = _assert_cli_success(_run_real_cli(["status", "--run-dir", str(run_dir)]), expected_op="status")
    assert st["run_status"] == "COMPLETED"
    reqs = {r["request_id"]: r for r in st["payload"]["control_requests"]}
    assert reqs[stop_id]["status"] == "REJECTED", f"Late stop racing completion must be REJECTED, got {reqs[stop_id]}"
    assert reqs[stop_id]["reason"], "REJECTED control request must explain reason"

    p_late_cp = _run_real_cli(["checkpoint", "--run-dir", str(run_dir)])
    _assert_cli_error(p_late_cp, expected_exit_code=4, expected_error_code="CONTRACT", expected_op="checkpoint")


def test_d4_zero_commit_early_stop_not_exportable(tmp_path: Path) -> None:
    """Early stop before any complete commit yields STOPPED with final=null, best=null, exportable=False."""
    cfg = make_compact_single_state_config(total_steps=3)
    toml_path = write_toml_config(tmp_path / "zero_stop.toml", cfg)
    run_dir = tmp_path / "zero_stop_run"
    ready_f = tmp_path / "started_ready.json"
    rel_f = tmp_path / "started_release.go"

    proc = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_dir), "--loss-impl", PURE_HARD_LOSS_REF],
        on_run_started_ready=ready_f,
        on_run_started_release=rel_f,
    )
    try:
        _wait_for_file(ready_f, proc=proc)
        stop_req = _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(run_dir)]), expected_op="stop")
        assert stop_req["request_status"] == "ACCEPTED"
        _touch_release(rel_f)
        out, err = proc.communicate(timeout=60.0)
        assert proc.returncode == 0, f"Zero-commit stop worker failed:\n{out}\n{err}"
        d_res = _parse_single_json_object(out)
        assert d_res["run_status"] == "STOPPED"
        assert d_res["payload"]["stopped_early"] is True
        assert d_res["payload"]["num_commits"] == 0
        assert d_res["payload"]["final"] is None
        assert d_res["payload"]["best"] is None
        assert d_res["payload"]["exportable"] is False
        assert d_res["payload"]["results_status_note"], "Zero-commit STOPPED must explain no completed results"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    p_exp = _run_real_cli(["export", "--run-dir", str(run_dir), "--output", str(tmp_path / "exp_zero")])
    _assert_cli_error(p_exp, expected_exit_code=4, expected_error_code="CONTRACT", expected_op="export")
    assert not (tmp_path / "exp_zero").exists()


def test_d5_sigkill_nan_failure_and_artifact_corruption_never_fake_success(tmp_path: Path) -> None:
    """SIGKILL, execution NaN, partial temp files, corrupted manifests & tampered snapshots never fake success."""
    cfg = make_compact_single_state_config(total_steps=3, eval_rng_policy="per_step")
    toml_path = write_toml_config(tmp_path / "fail_cases.toml", cfg)

    # 1. SIGKILL while RUNNING + leftover partial .tmp file
    kill_dir = tmp_path / "killed_run"
    ready_f = tmp_path / "kill_ready.json"
    rel_f = tmp_path / "kill_release.go"
    proc = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(kill_dir), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={"pause_on_eager_call": 2, "ready_file": str(ready_f), "release_file": str(rel_f)},
    )
    try:
        _wait_for_file(ready_f, proc=proc)
        cp_before_kill = _assert_cli_success(_run_real_cli(["checkpoint", "--run-dir", str(kill_dir)]), expected_op="checkpoint")
        cp_id = cp_before_kill["payload"]["control_request_id"]
        (kill_dir / "current.json.tmp").write_text('{"run_status": "COMPLETED"}', encoding="utf-8")
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    kill_hashes = snapshot_tree_hashes(kill_dir)
    st_kill = _assert_cli_success(_run_real_cli(["status", "--run-dir", str(kill_dir)]), expected_op="status")
    assert st_kill["run_status"] != "COMPLETED"
    assert st_kill["payload"]["owner_alive"] is False
    assert st_kill["payload"]["liveness"] in ("lost", "unconfirmed")
    assert st_kill["payload"]["exportable"] is False
    reqs_kill = {r["request_id"]: r for r in st_kill["payload"]["control_requests"]}
    assert reqs_kill[cp_id]["status"] != "DONE", "Pending checkpoint on SIGKILLed process must never be DONE!"
    assert snapshot_tree_hashes(kill_dir) == kill_hashes, "status mutated killed run_dir!"

    p_exp_kill = _run_real_cli(["export", "--run-dir", str(kill_dir), "--output", str(tmp_path / "exp_killed")])
    assert p_exp_kill.returncode == 4, f"Export of SIGKILLed job must fail CONTRACT/INTEGRITY (4), got {p_exp_kill.returncode}"
    assert not (tmp_path / "exp_killed").exists()
    assert snapshot_tree_hashes(kill_dir) == kill_hashes

    # 2. Execution NaN failure -> FAILED terminal state, queryable, NOT exportable
    nan_dir = tmp_path / "nan_failed_run"
    _assert_cli_error(
        _run_worker_cli(
            ["run", "--config", str(toml_path), "--output", str(nan_dir), "--loss-impl", PURE_HARD_LOSS_REF],
            adapter_spec={"inject_nan_on_traced_call": 1},
        ),
        expected_exit_code=5,
        expected_error_code="EXECUTION",
        expected_op="run",
    )
    st_nan = _assert_cli_success(_run_real_cli(["status", "--run-dir", str(nan_dir)]), expected_op="status")
    assert st_nan["run_status"] == "FAILED"
    assert st_nan["payload"]["exportable"] is False
    assert st_nan["payload"]["diagnostic"] is not None
    p_exp_nan = _run_real_cli(["export", "--run-dir", str(nan_dir), "--output", str(tmp_path / "exp_nan")])
    _assert_cli_error(p_exp_nan, expected_exit_code=4, expected_error_code="CONTRACT", expected_op="export")

    # 3. Corrupted manifest & tampered snapshot
    good_dir = tmp_path / "good_source_run"
    g_ready = tmp_path / "good_ready.json"
    g_rel = tmp_path / "good_rel.go"
    p_good = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(good_dir), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={"pause_on_eager_call": 2, "ready_file": str(g_ready), "release_file": str(g_rel)},
    )
    try:
        _wait_for_file(g_ready, proc=p_good)
        _assert_cli_success(_run_real_cli(["checkpoint", "--run-dir", str(good_dir)]), expected_op="checkpoint")
        _touch_release(g_rel)
        out, err = p_good.communicate(timeout=60.0)
        assert p_good.returncode == 0, f"Good snapshot worker failed:\n{out}\n{err}"
        snap_id = _parse_single_json_object(out)["payload"]["snapshots"][0]["snapshot_id"]
    finally:
        if p_good.poll() is None:
            p_good.kill()
            p_good.wait(timeout=5.0)

    corrupt_manifest_dir = tmp_path / "corrupt_manifest_run"
    shutil.copytree(good_dir, corrupt_manifest_dir)
    (corrupt_manifest_dir / "current.json").write_text("{corrupt json", encoding="utf-8")
    cm_hashes = snapshot_tree_hashes(corrupt_manifest_dir)
    p_st_cm = _run_real_cli(["status", "--run-dir", str(corrupt_manifest_dir)])
    if p_st_cm.returncode == 0:
        d_st_cm = _parse_single_json_object(p_st_cm.stdout)
        assert d_st_cm["run_status"] != "COMPLETED"
        assert d_st_cm["payload"]["exportable"] is False
    else:
        _assert_cli_error(p_st_cm, expected_exit_code=4, expected_error_code="INTEGRITY", expected_op="status")
    p_exp_cm = _run_real_cli(["export", "--run-dir", str(corrupt_manifest_dir), "--output", str(tmp_path / "exp_cm")])
    _assert_cli_error(p_exp_cm, expected_exit_code=4, expected_error_code="INTEGRITY", expected_op="export")
    assert snapshot_tree_hashes(corrupt_manifest_dir) == cm_hashes, "Corrupt check mutated source files!"

    tampered_snap_dir = tmp_path / "tampered_snap_run"
    shutil.copytree(good_dir, tampered_snap_dir)
    snap_path = tampered_snap_dir / "snapshots" / snap_id
    dv_path = snap_path / "design_vars.npz"
    raw_bytes = bytearray(dv_path.read_bytes())
    raw_bytes[-1] ^= 0xFF
    dv_path.write_bytes(bytes(raw_bytes))
    ts_hashes = snapshot_tree_hashes(tampered_snap_dir)
    p_res_tamper = _run_worker_cli(
        [
            "resume",
            "--snapshot",
            str(snap_path),
            "--output",
            str(tmp_path / "res_tampered"),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    _assert_cli_error(p_res_tamper, expected_exit_code=4, expected_error_code="INTEGRITY", expected_op="resume")
    assert snapshot_tree_hashes(tampered_snap_dir) == ts_hashes

    partial_snap_dir = tmp_path / "partial_snap_run"
    shutil.copytree(good_dir, partial_snap_dir)
    p_snap = partial_snap_dir / "snapshots" / snap_id
    (p_snap / "snapshot.json").unlink()
    p_res_partial = _run_worker_cli(
        [
            "resume",
            "--snapshot",
            str(p_snap),
            "--output",
            str(tmp_path / "res_partial"),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    assert p_res_partial.returncode in (3, 4), f"Partial snapshot must fail READ/INTEGRITY, got {p_res_partial.returncode}"


def test_d6a_direct_storage_npz_zero_dim_shape_preservation(tmp_path: Path) -> None:
    """storage.py numeric codec MUST preserve exact 0-D scalar shape=() rather than promoting to (1,).

    Applicability note: M4 snapshots serialize ``design_vars.npz`` (2-D ``(L_v, 20)``),
    ``distograms/*.npz`` (1-D/2-D/3-D), and ``optimizer_state.json`` (JSON, not NPZ);
    however ``save_arrays_npz_atomic`` / ``load_arrays_npz_strict`` is the shared numeric
    codec (also used for ``schedule_extra_arrays``) and must preserve 0-D shapes faithfully.
    """
    import jax.numpy as jnp
    import numpy as np

    from hallucination_lab.storage import load_arrays_npz_strict, save_arrays_npz_atomic

    sha_s, meta_s = save_arrays_npz_atomic(
        tmp_path / "scalars.npz",
        {
            "f64": np.asarray(3.25, dtype=np.float64),
            "f32": np.asarray(-1.5, dtype=np.float32),
            "i32": np.asarray(7, dtype=np.int32),
            "bf16": jnp.asarray(1.5, dtype=jnp.bfloat16),
        },
        tmp_dir=tmp_path,
    )
    for key in ("f64", "f32", "i32", "bf16"):
        assert meta_s[key]["shape"] == [], f"0-D scalar {key!r} meta shape corrupted: {meta_s[key]['shape']}"
    loaded_s = load_arrays_npz_strict(tmp_path / "scalars.npz", expected_sha256=sha_s, expected_meta=meta_s)
    for key in ("f64", "f32", "i32", "bf16"):
        assert loaded_s[key].shape == (), f"0-D scalar {key!r} loaded shape corrupted: {loaded_s[key].shape}"
    assert float(loaded_s["f64"]) == 3.25
    assert float(loaded_s["f32"]) == -1.5
    assert int(loaded_s["i32"]) == 7


def test_d6b_direct_storage_npz_bfloat16_finite_roundtrip_and_dtype_restore(tmp_path: Path) -> None:
    """Finite bfloat16 arrays saved via storage.py MUST restore bfloat16 dtype and values on load (not raw uint16)."""
    import jax.numpy as jnp
    import numpy as np

    from hallucination_lab.storage import load_arrays_npz_strict, save_arrays_npz_atomic

    bf_arr = jnp.asarray([[1.5, -2.25, 0.0], [3.75, -0.125, 4.0]], dtype=jnp.bfloat16)
    sha_bf, meta_bf = save_arrays_npz_atomic(tmp_path / "bf_finite.npz", {"v": bf_arr}, tmp_dir=tmp_path)
    loaded_bf = load_arrays_npz_strict(tmp_path / "bf_finite.npz", expected_sha256=sha_bf, expected_meta=meta_bf)
    assert str(loaded_bf["v"].dtype) == "bfloat16", (
        f"bfloat16 roundtrip failed to restore dtype='bfloat16', got {str(loaded_bf['v'].dtype)!r} "
        f"(raw values={loaded_bf['v'].tolist()})"
    )
    assert np.array_equal(np.asarray(loaded_bf["v"], dtype=np.float32), np.asarray(bf_arr, dtype=np.float32))


def test_d6c_direct_storage_npz_bfloat16_nonfinite_rejected_on_save_and_load(tmp_path: Path) -> None:
    """Non-finite bfloat16 tensors (NaN / +Inf / -Inf) MUST be rejected on save (EXECUTION) and load (INTEGRITY)."""
    import jax.numpy as jnp
    import numpy as np

    from hallucination_lab.contracts import ErrorCode, HallucinationLabError
    from hallucination_lab.storage import load_arrays_npz_strict, save_arrays_npz_atomic

    for label, bad_vals in (
        ("nan", [float("nan"), 1.0]),
        ("pos_inf", [float("inf"), 1.0]),
        ("neg_inf", [float("-inf"), 1.0]),
    ):
        bf_bad = jnp.asarray(bad_vals, dtype=jnp.bfloat16)
        with pytest.raises(HallucinationLabError) as exc_save:
            save_arrays_npz_atomic(tmp_path / f"bf_{label}.npz", {"v": bf_bad}, tmp_dir=tmp_path)
        assert exc_save.value.diagnostic.code == ErrorCode.EXECUTION, (
            f"Expected EXECUTION error rejecting bfloat16 {label}, got {exc_save.value.diagnostic}"
        )

    tampered_path = tmp_path / "bf_tampered_nan.npz"
    np.savez(tampered_path, v=np.asarray([0x7FC0, 0x7F80], dtype=np.uint16))
    tampered_meta = {"v": {"shape": [2], "dtype": "bfloat16", "stored_dtype": "uint16"}}
    with pytest.raises(HallucinationLabError) as exc_load:
        load_arrays_npz_strict(tampered_path, expected_meta=tampered_meta)
    assert exc_load.value.diagnostic.code == ErrorCode.INTEGRITY, (
        f"Expected INTEGRITY error rejecting bfloat16 NaN/Inf bits on load, got {exc_load.value.diagnostic}"
    )



def _v8_write_valid_static_configs(
    store: Any,
    proto: Any,
    *,
    total_steps: int = 1,
    state_ids: tuple[str, ...] = ("state_0",),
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


def test_d7_direct_storage_jobstore_locking_control_and_tamper_detection(tmp_path: Path) -> None:
    """Direct CPU checks on storage.JobStore: exclusive lock, control deduplication, read-only load, tamper rejection."""
    from hallucination_lab.contracts import ErrorCode, EvalProtocol, HallucinationLabError, PrecisionPolicy, RequestStatus, RunStatus
    from hallucination_lab.storage import (
        JobStore,
        load_run_state,
        probe_owner_liveness,
        submit_control_request,
    )

    run_dir = tmp_path / "jobstore_direct"
    store = JobStore.create_exclusive(run_dir, run_id="run_direct_001")
    try:
        with pytest.raises(HallucinationLabError) as exc_dup:
            JobStore.create_exclusive(run_dir, run_id="run_direct_002")
        assert exc_dup.value.diagnostic.code == ErrorCode.DESTINATION

        proto_d7 = EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=PrecisionPolicy.fp32_verification(),
            loss_id="m4_fixture.pure_hard_loss",
            loss_version="1.0.0",
            loss_params={},
            comparability_scope="m4_fixture.pure_hard_v1",
        )
        cfg_dig_d7 = _v8_write_valid_static_configs(store, proto_d7, total_steps=1)
        store.publish_revision(
            run_status=RunStatus.RUNNING,
            config_digest=cfg_dig_d7,
            input_digest="b" * 64,
            eval_protocol_digest=proto_d7.eval_protocol_digest,
            provenance={"source": "direct_storage_test"},
            resumable=True,
            non_resumable_reasons=(),
            parent_ref=None,
            latest_commit_seq=None,
            num_commits=0,
            num_opt_steps=0,
            final_result=None,
            best_result=None,
            results_status_note="in progress",
            stopped_early=False,
            stop_reason=None,
            exportable=False,
            elapsed_seconds=0.01,
            diagnostic=None,
            control_requests=[],
        )

        # Control requests: ACCEPTED != DONE and duplicate pending requests deduplicate!
        cp1 = submit_control_request(run_dir, "checkpoint")
        cp2 = submit_control_request(run_dir, "checkpoint")
        assert cp1["deduplicated"] is False and cp2["deduplicated"] is True
        assert cp1["control_request_id"] == cp2["control_request_id"]
        assert cp1["control_status"] == RequestStatus.ACCEPTED

        st1 = submit_control_request(run_dir, "stop")
        st2 = submit_control_request(run_dir, "stop")
        assert st1["deduplicated"] is False and st2["deduplicated"] is True
        assert st1["control_request_id"] == st2["control_request_id"]
        assert st1["control_status"] == RequestStatus.ACCEPTED

        # External child process probing owner liveness while parent holds flock sees alive
        probe_code = f"""
from pathlib import Path
from hallucination_lab.contracts import RunStatus
from hallucination_lab.storage import probe_owner_liveness
liveness, alive = probe_owner_liveness(Path({str(run_dir)!r}), RunStatus.RUNNING)
assert alive is True and liveness == "alive", (liveness, alive)
print("LIVE_OK")
"""
        p_live = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(SOURCE_ROOT),
            env=_cpu_subprocess_env(),
            text=True,
            capture_output=True,
            timeout=20.0,
        )
        assert p_live.returncode == 0 and "LIVE_OK" in p_live.stdout, f"Liveness probe failed: {p_live.stderr}"

        hashes_before = snapshot_tree_hashes(run_dir)
        loaded = load_run_state(run_dir, verify_artifacts=True)
        assert loaded.run_id == "run_direct_001"
        assert loaded.run_status == RunStatus.RUNNING
        assert snapshot_tree_hashes(run_dir) == hashes_before
    finally:
        store.close()

    # After lock released while status is still RUNNING (simulating crash/SIGKILL), liveness must NOT be alive!
    liveness_dead, owner_alive_dead = probe_owner_liveness(run_dir, RunStatus.RUNNING)
    assert owner_alive_dead is False and liveness_dead in ("lost", "unconfirmed")

    # Tampering current.json triggers INTEGRITY error without mutating files
    (run_dir / "current.json").write_text("{broken", encoding="utf-8")
    tamper_hashes = snapshot_tree_hashes(run_dir)
    with pytest.raises(HallucinationLabError) as exc_corrupt:
        load_run_state(run_dir, verify_artifacts=True)
    assert exc_corrupt.value.diagnostic.code == ErrorCode.INTEGRITY
    assert snapshot_tree_hashes(run_dir) == tamper_hashes


@pytest.mark.parametrize(
    "case_id",
    [
        "npz_user_var_named_file_roundtrip",
        "eval_protocol_to_dict_nested_mappingproxy_jsonable",
        "save_distogram_per_step_distinct_logits_not_aliased",
        "snapshot_backup_json_cannot_substitute_deleted_snapshot_json",
        "double_snapshot_same_commit_keeps_manifest_consistent",
        "foreign_control_requests_json_cannot_pollute_run",
    ],
)
def test_d8_direct_storage_integrity_and_edge_counterexamples(tmp_path: Path, case_id: str) -> None:
    """Black-box storage integrity & codec edge counterexamples directly on storage.py."""
    import numpy as np

    from hallucination_lab.contracts import (
        CandidateEval,
        DiscreteCandidate,
        DistogramOutput,
        ErrorCode,
        EvalProtocol,
        HallucinationLabError,
        HardDecision,
        PrecisionPolicy,
        RunStatus,
    )
    from hallucination_lab.core.alphabet import AF3_ALPHABET_DIGEST
    from hallucination_lab.storage import (
        JobStore,
        candidate_eval_to_dict,
        eval_protocol_to_dict,
        load_and_verify_snapshot,
        load_arrays_npz_strict,
        load_run_state,
        save_arrays_npz_atomic,
        submit_control_request,
    )

    if case_id == "npz_user_var_named_file_roundtrip":
        arr = np.ones((2, 20), dtype=np.float32) * 0.25
        sha, meta = save_arrays_npz_atomic(tmp_path / "var_file.npz", {"file": arr}, tmp_dir=tmp_path)
        loaded = load_arrays_npz_strict(tmp_path / "var_file.npz", expected_sha256=sha, expected_meta=meta)
        assert "file" in loaded and np.array_equal(loaded["file"], arr)

    elif case_id == "eval_protocol_to_dict_nested_mappingproxy_jsonable":
        proto = EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=PrecisionPolicy.fp32_verification(),
            loss_id="m4_fixture.nested_params_loss",
            loss_version="1.0.0",
            loss_params={"nested": {"alpha": 1.0, "weights": [0.2, 0.8]}},
            comparability_scope="scope_nested_v1",
        )
        as_dict = eval_protocol_to_dict(proto)
        encoded = json.dumps(as_dict, allow_nan=False)
        assert '"alpha": 1.0' in encoded

    elif case_id == "save_distogram_per_step_distinct_logits_not_aliased":
        run_dir = tmp_path / "dgram_alias_run"
        store = JobStore.create_exclusive(run_dir, run_id="run_dgram_01")
        try:
            def _make_dg(val: float) -> DistogramOutput:
                logits = np.full((3, 3, 64), val, dtype=np.float32)
                probs = np.full((3, 3, 64), 1.0 / 64.0, dtype=np.float32)
                return DistogramOutput(
                    logits=logits,
                    probs=probs,
                    bin_edges=np.linspace(2.3125, 21.6875, 63, dtype=np.float32),
                    contact_probs=np.full((3, 3), 19.0 / 64.0, dtype=np.float32),
                    pair_valid_mask=np.ones((3, 3), dtype=bool),
                    topology_digest="t" * 64,
                    atom_map_digest="a" * 64,
                    identity_digest="i" * 64,
                )

            ref1 = store.save_distogram_artifact(
                "state_0", _make_dg(1.0), seq_digest="s" * 64, eval_protocol_digest="p" * 64
            )
            ref2 = store.save_distogram_artifact(
                "state_0", _make_dg(2.0), seq_digest="s" * 64, eval_protocol_digest="p" * 64
            )
            arr1 = load_arrays_npz_strict(run_dir / ref1["relpath"], expected_sha256=ref1["sha256"], expected_meta=ref1["arrays"])
            arr2 = load_arrays_npz_strict(run_dir / ref2["relpath"], expected_sha256=ref2["sha256"], expected_meta=ref2["arrays"])
            assert float(arr1["logits"][0, 0, 0]) == pytest.approx(1.0)
            assert float(arr2["logits"][0, 0, 0]) == pytest.approx(2.0), (
                "Distinct distogram logits with same seq/state were silently aliased to old tensor!"
            )
        finally:
            store.close()

    elif case_id == "foreign_control_requests_json_cannot_pollute_run":
        dir_a = tmp_path / "ctrl_run_a"
        dir_b = tmp_path / "ctrl_run_b"
        store_a = JobStore.create_exclusive(dir_a, run_id="run_ctrl_A")
        store_b = JobStore.create_exclusive(dir_b, run_id="run_ctrl_B")
        try:
            proto_ctrl = EvalProtocol(
                atomic_feature_mode="dynamic_argmax",
                recycle_count=0,
                eval_rng_policy="fixed",
                eval_direction="minimize",
                precision_policy=PrecisionPolicy.fp32_verification(),
                loss_id="m4_fixture.pure_hard_loss",
                loss_version="1.0.0",
                loss_params={},
                comparability_scope="m4_fixture.pure_hard_v1",
            )
            cfg_dig_ctrl = _v8_write_valid_static_configs(store_a, proto_ctrl, total_steps=1)
            _v8_write_valid_static_configs(store_b, proto_ctrl, total_steps=1)
            pub = dict(
                run_status=RunStatus.RUNNING,
                config_digest=cfg_dig_ctrl,
                input_digest="a" * 64,
                eval_protocol_digest=proto_ctrl.eval_protocol_digest,
                provenance={"source": "contract_workflows"},
                resumable=True,
                non_resumable_reasons=(),
                parent_ref=None,
                latest_commit_seq=None,
                num_commits=0,
                num_opt_steps=0,
                final_result=None,
                best_result=None,
                results_status_note="running",
                stopped_early=False,
                stop_reason=None,
                exportable=False,
                elapsed_seconds=0.1,
                diagnostic=None,
                control_requests=[],
            )
            store_a.publish_revision(**pub)
            store_b.publish_revision(**pub)
            cp_a = submit_control_request(dir_a, "checkpoint")
            foreign_req_id = cp_a["control_request_id"]
            # Copy Run A's control/requests.json into Run B -> Run B must reject or ignore foreign run_id!
            shutil.copy2(dir_a / "control" / "requests.json", dir_b / "control" / "requests.json")
            try:
                loaded_b = load_run_state(dir_b, verify_artifacts=True)
            except HallucinationLabError as exc:
                assert exc.diagnostic.code == ErrorCode.INTEGRITY
            else:
                b_ids = [r.get("request_id") for r in loaded_b.control_requests]
                assert foreign_req_id not in b_ids, (
                    f"Foreign run control request {foreign_req_id!r} leaked into Run B: {loaded_b.control_requests}"
                )
        finally:
            store_a.close()
            store_b.close()

    elif case_id in (
        "snapshot_backup_json_cannot_substitute_deleted_snapshot_json",
        "double_snapshot_same_commit_keeps_manifest_consistent",
    ):
        run_dir = tmp_path / f"snap_edge_{case_id}"
        store = JobStore.create_exclusive(run_dir, run_id="run_snap_edge_01")
        try:
            pol = PrecisionPolicy.fp32_verification()
            proto = EvalProtocol(
                atomic_feature_mode="dynamic_argmax",
                recycle_count=0,
                eval_rng_policy="fixed",
                eval_direction="minimize",
                precision_policy=pol,
                loss_id="m4_fixture.pure_hard_loss",
                loss_version="1.0.0",
                loss_params={},
                comparability_scope="m4_fixture.pure_hard_v1",
            )
            proto_dig = proto.eval_protocol_digest
            cfg_dig_edge = _v8_write_valid_static_configs(store, proto, total_steps=2)

            cand = DiscreteCandidate(
                var_seqs={"v0": "AC"},
                state_chain_seqs={"state_0": {"A": "AC"}},
                ligand_digests={"state_0": {}},
                alphabet_digest=AF3_ALPHABET_DIGEST,
            )
            ev0 = CandidateEval(
                commit_seq=0,
                source_step=0,
                candidate=cand,
                eval_score=1.0,
                eval_terms={"t": 1.0},
                eval_direction="minimize",
                eval_protocol_digest=proto_dig,
                topology_digests={"state_0": "t" * 64},
                atom_map_digests={"state_0": "a" * 64},
                identity_digests={"state_0": "i" * 64},
                distogram_refs={"state_0": "ref0"},
                cache_hit=False,
            )
            ev1 = CandidateEval(
                commit_seq=1,
                source_step=1,
                candidate=cand,
                eval_score=0.5,
                eval_terms={"t": 0.5},
                eval_direction="minimize",
                eval_protocol_digest=proto_dig,
                topology_digests={"state_0": "t" * 64},
                atom_map_digests={"state_0": "a" * 64},
                identity_digests={"state_0": "i" * 64},
                distogram_refs={"state_0": "ref1"},
                cache_hit=False,
            )
            ev0_d = candidate_eval_to_dict(ev0)
            ev1_d = candidate_eval_to_dict(ev1)
            store.write_commit(ev0, distogram_file_refs={})
            store.write_opt_step(
                0,
                {
                    "version": 1,
                    "source_step": 0,
                    "commit_seq": 1,
                    "opt_loss": 0.5,
                    "opt_terms": {"t": 0.5},
                    "phase_id": "p_logits",
                    "seq_rep_mode": "logits",
                    "atomic_feature_mode": "dynamic_argmax",
                    "recycle_count": 0,
                    "grad_record": None,
                },
            )
            from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

            store.write_commit(ev1, distogram_file_refs={})
            sched_host, rng_host = make_valid_snapshot_schedule_and_rng(step_index=1, total_steps=2, root_seed=0)
            hd = HardDecision(
                step_index=1,
                var_hard_aa_ids={"v0": np.asarray([0, 4], dtype=np.int32)},
                discrete_candidate=cand,
                projection_mode="logits_argmax",
                schedule_digest=sched_host["schedule_digest"],
                rng_key_digest=rng_host["rep_key_digest"],
            )
            snap_kwargs = dict(
                commit_seq=1,
                step_index=1,
                design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
                optimizer_state_host={"step": 1},
                schedule_state_host=sched_host,
                schedule_extra_arrays=None,
                rng_state=rng_host,
                hard_decision=hd,
                parent_history_dicts=[ev0_d, ev1_d],
                final_eval_dict=ev1_d,
                best_eval_dict=ev1_d,
                compatibility={"extensions": {}},
                eval_protocol_digest=proto_dig,
                alphabet_digest=AF3_ALPHABET_DIGEST,
                precision_policy_digest=pol.policy_digest,
            )
            snap_entry_1 = store.write_snapshot(**snap_kwargs)
            if case_id == "double_snapshot_same_commit_keeps_manifest_consistent":
                time.sleep(0.02)
                store.write_snapshot(**snap_kwargs)
            store.publish_revision(
                run_status=RunStatus.STOPPED,
                config_digest=cfg_dig_edge,
                input_digest="a" * 64,
                eval_protocol_digest=proto_dig,
                provenance={"source": "contract_workflows"},
                resumable=True,
                non_resumable_reasons=(),
                parent_ref=None,
                latest_commit_seq=1,
                num_commits=2,
                num_opt_steps=1,
                final_result=None,
                best_result=None,
                results_status_note="stopped",
                stopped_early=True,
                stop_reason="test",
                exportable=False,
                elapsed_seconds=0.1,
                diagnostic=None,
                control_requests=[],
            )
        finally:
            store.close()

        snap_id = snap_entry_1["snapshot_id"]
        snap_dir = run_dir / "snapshots" / snap_id
        if case_id == "double_snapshot_same_commit_keeps_manifest_consistent":
            bundle = load_and_verify_snapshot(run_dir=run_dir, snapshot_id=snap_id)
            assert bundle.snapshot_id == snap_id
        else:
            # Positive control FIRST: official snapshot.json MUST load cleanly before we move it!
            ok_bundle = load_and_verify_snapshot(snapshot_ref=snap_dir / "snapshot.json")
            assert ok_bundle.snapshot_id == snap_id
            # Negative control: delete official snapshot.json, leave backup.json with same content -> MUST reject INTEGRITY!
            backup = snap_dir / "backup.json"
            shutil.move(str(snap_dir / "snapshot.json"), str(backup))
            with pytest.raises(HallucinationLabError) as exc_bak:
                load_and_verify_snapshot(snapshot_ref=backup)
            assert exc_bak.value.diagnostic.code == ErrorCode.INTEGRITY
    else:
        raise AssertionError(f"Unhandled case_id: {case_id}")

# ===========================================================================
# GROUP E: True Cross-Process Continuous vs Checkpoint+Stop+Resume (M1 §4, §7)
# ===========================================================================


@pytest.mark.parametrize(
    ("precision_preset", "atol", "rtol"),
    [
        ("fp64_unit", CPU_FP64_ATOL, CPU_FP64_RTOL),
        ("fp32_verification", CPU_FP32_ATOL, CPU_FP32_RTOL),
    ],
)
def test_e1_cross_process_continuous_vs_checkpoint_stop_resume_multistate_custom(
    tmp_path: Path,
    precision_preset: str,
    atol: float,
    rtol: float,
) -> None:
    """True 3-process test: continuous N-step run vs mid-run checkpoint+stop + cross-process resume (same N)."""
    tpl_src = M3_INPUT_FIXTURES_DIR / "template_helix_6res.cif"
    ccd_src = M3_INPUT_FIXTURES_DIR / "user_ccd_myetoh.cif"
    cfg = make_compact_multistate_config(
        total_steps=5,
        precision_preset=precision_preset,
        root_seed=101,
        eval_seed=101,
        template_mmcif_path=str(tpl_src),
        user_ccd_path=str(ccd_src),
        vjp_mode="two_pass",
        eval_rng_policy="per_step",
    )
    toml_path = write_toml_config(tmp_path / f"ms_{precision_preset}.toml", cfg)

    common_impl_flags = [
        "--loss-impl",
        OPT_HYBRID_LOSS_REF,
        "--eval-loss-impl",
        PURE_HARD_LOSS_REF,
        "--optimizer-impl",
        OBS_MOMENTUM_OPT_REF,
    ]
    base_adapter_spec = {"precision_preset": precision_preset}
    worker_env_extra = {"JAX_ENABLE_X64": "1"} if precision_preset == "fp64_unit" else None

    # Process 1: Continuous N=5 run (commits 0..5)
    run_a_dir = tmp_path / f"run_a_continuous_{precision_preset}"
    d_a = _assert_cli_success(
        _run_worker_cli(
            ["run", "--config", str(toml_path), "--output", str(run_a_dir), *common_impl_flags],
            adapter_spec=base_adapter_spec,
            env_extra=worker_env_extra,
        ),
        expected_op="run",
    )
    assert d_a["run_status"] == "COMPLETED"
    assert d_a["payload"]["num_commits"] == 6
    assert d_a["payload"]["num_opt_steps"] == 5

    # Process 2: Same N=5 config, paused mid-run (2 states/commit with eval_rng_policy=per_step => eager call 5 is commit_seq=2),
    # then external checkpoint + stop -> STOPPED at commit_seq=2
    run_b_dir = tmp_path / f"run_b_stopped_{precision_preset}"
    ready_f = tmp_path / f"ms_ready_{precision_preset}.json"
    rel_f = tmp_path / f"ms_rel_{precision_preset}.go"
    proc_b = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_b_dir), *common_impl_flags],
        adapter_spec={
            **base_adapter_spec,
            "pause_on_eager_call": 5,
            "ready_file": str(ready_f),
            "release_file": str(rel_f),
        },
        env_extra=worker_env_extra,
    )
    try:
        _wait_for_file(ready_f, proc=proc_b)
        _assert_cli_success(_run_real_cli(["checkpoint", "--run-dir", str(run_b_dir)]), expected_op="checkpoint")
        _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(run_b_dir)]), expected_op="stop")
        _touch_release(rel_f)
        out_b, err_b = proc_b.communicate(timeout=120.0)
        assert proc_b.returncode == 0, f"Run B failed:\n{out_b}\n{err_b}"
        d_b = _parse_single_json_object(out_b)
        assert d_b["run_status"] == "STOPPED"
        assert d_b["payload"]["stopped_early"] is True
        assert 0 < d_b["payload"]["num_commits"] < 6
        snaps_b = d_b["payload"]["snapshots"]
        assert len(snaps_b) == 1
        snap_id_b = snaps_b[0]["snapshot_id"]
        snap_commit_k = snaps_b[0]["commit_seq"]
        assert 0 < snap_commit_k < 5
    finally:
        if proc_b.poll() is None:
            proc_b.kill()
            proc_b.wait(timeout=5.0)

    run_b_hashes_before = snapshot_tree_hashes(run_b_dir)

    # Process 3: Resume from Run B's confirmed snapshot into a brand-new dir (finishing remaining steps to N=5)
    run_c_dir = tmp_path / f"run_c_resumed_{precision_preset}"
    d_c = _assert_cli_success(
        _run_worker_cli(
            [
                "resume",
                "--run-dir",
                str(run_b_dir),
                "--snapshot-id",
                snap_id_b,
                "--output",
                str(run_c_dir),
                *common_impl_flags,
            ],
            adapter_spec=base_adapter_spec,
            env_extra=worker_env_extra,
        ),
        expected_op="resume",
    )
    assert d_c["run_status"] == "COMPLETED"
    assert d_c["payload"]["num_commits"] == 6
    assert d_c["payload"]["num_opt_steps"] == 5

    assert snapshot_tree_hashes(run_b_dir) == run_b_hashes_before, "resume modified source Run B directory!"

    parent_ref = d_c["payload"]["parent_ref"]
    assert parent_ref is not None
    assert parent_ref["parent_run_id"] == d_b["run_id"]
    assert parent_ref["parent_snapshot_id"] == snap_id_b
    assert parent_ref["parent_commit_seq"] == snap_commit_k

    assert d_c["payload"]["eval_protocol_digest"] == d_a["payload"]["eval_protocol_digest"]
    assert d_c["payload"]["config_digest"] == d_a["payload"]["config_digest"]

    hist_a = _load_commit_history(run_a_dir)
    hist_c = _load_commit_history(run_c_dir)
    assert len(hist_a) == len(hist_c) == 6
    for idx, (ca, cc) in enumerate(zip(hist_a, hist_c)):
        assert ca["commit_seq"] == cc["commit_seq"] == idx
        assert ca["source_step"] == cc["source_step"] == idx
        assert ca["eval_protocol_digest"] == cc["eval_protocol_digest"]
        assert ca["candidate"]["seq_digest"] == cc["candidate"]["seq_digest"]
        assert ca["candidate"]["var_seqs"] == cc["candidate"]["var_seqs"]
        assert ca["candidate"]["state_chain_seqs"] == cc["candidate"]["state_chain_seqs"]
        assert ca["candidate"]["alphabet_digest"] == cc["candidate"]["alphabet_digest"]
        assert cc["candidate"]["state_chain_seqs"]["holo"]["target"] == "ACDEFG"
        _assert_close_floats(
            ca["eval_score"], cc["eval_score"], atol=atol, rtol=rtol, label=f"commit[{idx}].eval_score"
        )
        assert set(ca["eval_terms"].keys()) == set(cc["eval_terms"].keys())
        for term_k in ca["eval_terms"]:
            _assert_close_floats(
                ca["eval_terms"][term_k],
                cc["eval_terms"][term_k],
                atol=atol,
                rtol=rtol,
                label=f"commit[{idx}].eval_terms[{term_k}]",
            )

    assert d_c["payload"]["final"]["commit_seq"] == d_a["payload"]["final"]["commit_seq"] == 5
    assert d_c["payload"]["best"]["commit_seq"] == d_a["payload"]["best"]["commit_seq"]
    assert d_c["payload"]["final"]["candidate_eval"]["candidate"]["seq_digest"] == (
        d_a["payload"]["final"]["candidate_eval"]["candidate"]["seq_digest"]
    )
    assert d_c["payload"]["best"]["candidate_eval"]["candidate"]["seq_digest"] == (
        d_a["payload"]["best"]["candidate_eval"]["candidate"]["seq_digest"]
    )
    _assert_close_floats(
        d_a["payload"]["final"]["candidate_eval"]["eval_score"],
        d_c["payload"]["final"]["candidate_eval"]["eval_score"],
        atol=atol,
        rtol=rtol,
        label="final.eval_score",
    )
    _assert_close_floats(
        d_a["payload"]["best"]["candidate_eval"]["eval_score"],
        d_c["payload"]["best"]["candidate_eval"]["eval_score"],
        atol=atol,
        rtol=rtol,
        label="best.eval_score",
    )

    snap_meta = json.loads((run_b_dir / "snapshots" / snap_id_b / "snapshot.json").read_text(encoding="utf-8"))
    rng_state = json.loads((run_b_dir / "snapshots" / snap_id_b / "rng_state.json").read_text(encoding="utf-8"))
    sched_state = json.loads((run_b_dir / "snapshots" / snap_id_b / "schedule_state.json").read_text(encoding="utf-8"))
    opt_state = json.loads((run_b_dir / "snapshots" / snap_id_b / "optimizer_state.json").read_text(encoding="utf-8"))
    assert snap_meta["commit_seq"] == snap_commit_k
    assert rng_state and sched_state["step_index"] == snap_commit_k
    assert opt_state["step"] == snap_commit_k
    assert opt_state["obs_count"] == snap_commit_k, "Custom optimizer StepObs state was not preserved in snapshot!"


def test_e2_tie_break_earliest_commit_preserved_across_resume(tmp_path: Path) -> None:
    """Verify earliest-commit tie-breaking is preserved across both continuous run and cross-process resume."""
    cfg_tie = make_compact_single_state_config(
        total_steps=4,
        precision_preset="fp32_verification",
        eval_rng_policy="per_step",
        eval_loss={
            "id": "m4_fixture.tie_break_eval_loss",
            "version": "1.0.0",
            "params": {"constant_score": 1.25},
            "direction": "minimize",
            "comparability_scope": "m4_fixture.tie_break_v1",
        },
    )
    tie_toml = write_toml_config(tmp_path / "tie.toml", cfg_tie)
    impl_flags = ["--loss-impl", PURE_HARD_LOSS_REF, "--eval-loss-impl", TIE_BREAK_LOSS_REF]

    tie_cont = tmp_path / "tie_continuous"
    d_cont = _assert_cli_success(
        _run_worker_cli(["run", "--config", str(tie_toml), "--output", str(tie_cont), *impl_flags]),
        expected_op="run",
    )
    assert d_cont["payload"]["best"]["commit_seq"] == 0
    assert d_cont["payload"]["final"]["commit_seq"] == 4

    tie_stop = tmp_path / "tie_stop"
    ready_f = tmp_path / "tie_ready.json"
    rel_f = tmp_path / "tie_rel.go"
    proc = _spawn_worker_cli(
        ["run", "--config", str(tie_toml), "--output", str(tie_stop), *impl_flags],
        adapter_spec={"pause_on_eager_call": 3, "ready_file": str(ready_f), "release_file": str(rel_f)},
    )
    try:
        _wait_for_file(ready_f, proc=proc)
        _assert_cli_success(_run_real_cli(["checkpoint", "--run-dir", str(tie_stop)]), expected_op="checkpoint")
        _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(tie_stop)]), expected_op="stop")
        _touch_release(rel_f)
        out, err = proc.communicate(timeout=60.0)
        assert proc.returncode == 0, f"Tie worker failed:\n{out}\n{err}"
        d_tstop = _parse_single_json_object(out)
        snap_id = d_tstop["payload"]["snapshots"][0]["snapshot_id"]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    tie_res = tmp_path / "tie_resumed"
    d_tres = _assert_cli_success(
        _run_worker_cli(
            [
                "resume",
                "--run-dir",
                str(tie_stop),
                "--snapshot-id",
                snap_id,
                "--output",
                str(tie_res),
                *impl_flags,
            ]
        ),
        expected_op="resume",
    )
    assert d_tres["payload"]["best"]["commit_seq"] == 0, "Resume failed to preserve earliest-commit tie-breaking!"
    assert d_tres["payload"]["final"]["commit_seq"] == 4


def test_e3_resume_rejects_protocol_config_and_extension_incompatibilities(tmp_path: Path) -> None:
    """Resume rejects altered loss/optimizer version, altered scope, missing extension, or tampered protocol before step 0."""
    cfg = make_compact_multistate_config(total_steps=3, precision_preset="fp32_verification", eval_rng_policy="per_step")
    toml_path = write_toml_config(tmp_path / "incompat.toml", cfg)
    run_dir = tmp_path / "incompat_src"
    ready_f = tmp_path / "inc_ready.json"
    rel_f = tmp_path / "inc_rel.go"

    impl_flags = [
        "--loss-impl",
        OPT_HYBRID_LOSS_REF,
        "--eval-loss-impl",
        PURE_HARD_LOSS_REF,
        "--optimizer-impl",
        OBS_MOMENTUM_OPT_REF,
    ]
    proc = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_dir), *impl_flags],
        adapter_spec={"pause_on_eager_call": 3, "ready_file": str(ready_f), "release_file": str(rel_f)},
    )
    try:
        _wait_for_file(ready_f, proc=proc)
        _assert_cli_success(_run_real_cli(["checkpoint", "--run-dir", str(run_dir)]), expected_op="checkpoint")
        _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(run_dir)]), expected_op="stop")
        _touch_release(rel_f)
        out, err = proc.communicate(timeout=60.0)
        assert proc.returncode == 0, f"Source snapshot failed:\n{out}\n{err}"
        snap_id = _parse_single_json_object(out)["payload"]["snapshots"][0]["snapshot_id"]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    snap_dir = run_dir / "snapshots" / snap_id
    src_hashes = snapshot_tree_hashes(run_dir)

    p_bad_lver = _run_worker_cli(
        [
            "resume",
            "--snapshot",
            str(snap_dir),
            "--output",
            str(tmp_path / "res_bad_lver"),
            "--loss-impl",
            OPT_HYBRID_LOSS_REF,
            "--eval-loss-impl",
            ALTERED_VERSION_LOSS_REF,
            "--optimizer-impl",
            OBS_MOMENTUM_OPT_REF,
        ]
    )
    _assert_cli_error(p_bad_lver, expected_exit_code=4, expected_error_code="INTEGRITY", expected_op="resume")

    p_bad_scope = _run_worker_cli(
        [
            "resume",
            "--snapshot",
            str(snap_dir),
            "--output",
            str(tmp_path / "res_bad_scope"),
            "--loss-impl",
            OPT_HYBRID_LOSS_REF,
            "--eval-loss-impl",
            ALTERED_SCOPE_LOSS_REF,
            "--optimizer-impl",
            OBS_MOMENTUM_OPT_REF,
        ]
    )
    _assert_cli_error(p_bad_scope, expected_exit_code=4, expected_error_code="INTEGRITY", expected_op="resume")

    p_bad_opt = _run_worker_cli(
        [
            "resume",
            "--snapshot",
            str(snap_dir),
            "--output",
            str(tmp_path / "res_bad_opt"),
            "--loss-impl",
            OPT_HYBRID_LOSS_REF,
            "--eval-loss-impl",
            PURE_HARD_LOSS_REF,
            "--optimizer-impl",
            ALTERED_OPT_REF,
        ]
    )
    _assert_cli_error(p_bad_opt, expected_exit_code=4, expected_error_code="INTEGRITY", expected_op="resume")

    p_miss_ext = _run_worker_cli(
        [
            "resume",
            "--snapshot",
            str(snap_dir),
            "--output",
            str(tmp_path / "res_miss_ext"),
            "--loss-impl",
            OPT_HYBRID_LOSS_REF,
            "--eval-loss-impl",
            PURE_HARD_LOSS_REF,
        ]
    )
    assert p_miss_ext.returncode == 4, f"Missing custom optimizer on resume must exit 4, got {p_miss_ext.returncode}"

    tampered_copy = tmp_path / "tampered_proto_run"
    shutil.copytree(run_dir, tampered_copy)
    snap_json_p = tampered_copy / "snapshots" / snap_id / "snapshot.json"
    snap_obj = json.loads(snap_json_p.read_text(encoding="utf-8"))
    snap_obj["eval_protocol_digest"] = "0" * 64
    snap_json_p.write_text(json.dumps(snap_obj, indent=2), encoding="utf-8")
    p_bad_proto = _run_worker_cli(
        [
            "resume",
            "--snapshot",
            str(tampered_copy / "snapshots" / snap_id),
            "--output",
            str(tmp_path / "res_bad_proto"),
            *impl_flags,
        ]
    )
    _assert_cli_error(p_bad_proto, expected_exit_code=4, expected_error_code="INTEGRITY", expected_op="resume")

    assert snapshot_tree_hashes(run_dir) == src_hashes


# ===========================================================================
# GROUP F: Custom Loss / Optimizer & Non-Locatable Boundary (M1 §6; Core §3)
# ===========================================================================


def test_f1_custom_loss_and_optimizer_api_vs_cli_identity_and_direction_rules(tmp_path: Path) -> None:
    """API & CLI produce identical extension identity & results; maximize eval_loss allowed, maximize opt_loss rejected."""
    import hallucination_lab as hl
    from hallucination_lab import ExtensionBindings, ExtensionRef, Request, receipt_to_dict

    dummy_weights = _make_dummy_weights_file(tmp_path)
    cfg = make_compact_multistate_config(
        total_steps=3,
        precision_preset="fp32_verification",
        weights_path=str(dummy_weights),
        eval_loss={
            "id": "m4_fixture.pure_hard_max_loss",
            "version": "1.0.0",
            "params": {"target_contact": 0.35, "seq_weight": 0.25},
            "direction": "maximize",
            "comparability_scope": "m4_fixture.pure_hard_max_v1",
        },
    )
    toml_path = write_toml_config(tmp_path / "custom_max_eval.toml", cfg)

    py_exts = ExtensionBindings(
        opt_loss=ExtensionRef(OPT_HYBRID_LOSS_REF),
        eval_loss=ExtensionRef(PURE_HARD_MAX_LOSS_REF),
        optimizer=ExtensionRef(OBS_MOMENTUM_OPT_REF),
    )
    cli_flags = [
        "--loss-impl",
        OPT_HYBRID_LOSS_REF,
        "--eval-loss-impl",
        PURE_HARD_MAX_LOSS_REF,
        "--optimizer-impl",
        OBS_MOMENTUM_OPT_REF,
    ]

    py_chk = receipt_to_dict(
        hl.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": str(toml_path), "output_dir": str(tmp_path / "c_py")},
            ),
            extensions=py_exts,
        )
    )
    cli_chk = _assert_cli_success(
        _run_real_cli(
            ["check", "--operation", "run", "--config", str(toml_path), "--output", str(tmp_path / "c_cli"), *cli_flags]
        ),
        expected_op="check",
    )
    assert normalize_receipt_for_parity(py_chk) == normalize_receipt_for_parity(cli_chk)
    assert py_chk["payload"]["resumable"] is True

    py_run_dir = tmp_path / "custom_run_py"
    cli_run_dir = tmp_path / "custom_run_cli"
    py_run = receipt_to_dict(
        hl.run(
            Request(operation="run", inputs={"config_path": str(toml_path), "output_dir": str(py_run_dir)}),
            extensions=py_exts,
            adapter=ContractCpuAdapter(),
        )
    )
    cli_run = _assert_cli_success(
        _run_worker_cli(["run", "--config", str(toml_path), "--output", str(cli_run_dir), *cli_flags]),
        expected_op="run",
    )
    assert normalize_receipt_for_parity(py_run) == normalize_receipt_for_parity(cli_run)

    hist = _load_commit_history(cli_run_dir)
    max_score = max(c["eval_score"] for c in hist)
    best_commit = cli_run["payload"]["best"]["candidate_eval"]
    assert best_commit["eval_direction"] == "maximize"
    _assert_close_floats(best_commit["eval_score"], max_score, atol=CPU_FP32_ATOL, rtol=CPU_FP32_RTOL, label="max_best")

    bad_opt_cfg = make_compact_single_state_config(
        total_steps=1,
        weights_path=str(dummy_weights),
        loss_id="m4_fixture.pure_hard_max_loss",
        loss_direction="maximize",
        loss_scope="m4_fixture.pure_hard_max_v1",
    )
    bad_opt_toml = write_toml_config(tmp_path / "bad_opt_dir.toml", bad_opt_cfg)
    p_bad_dir = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(bad_opt_toml),
            "--output",
            str(tmp_path / "bad_dir_o"),
            "--loss-impl",
            PURE_HARD_MAX_LOSS_REF,
        ]
    )
    _assert_cli_error(p_bad_dir, expected_exit_code=4, expected_error_code="CONTRACT", expected_op="check")

    with pytest.raises(ValueError):
        ExtensionRef("__import__('os').system('echo pwned')")
    p_bad_impl = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(tmp_path / "bad_impl_o"),
            "--loss-impl",
            "__import__('os'):system",
        ]
    )
    assert p_bad_impl.returncode in (2, 4), f"Malformed --loss-impl must be rejected, got {p_bad_impl.returncode}"


def test_f2_inprocess_non_locatable_extensions_cannot_pretend_cross_process_resumable(tmp_path: Path) -> None:
    """In-process live extensions work for check/score/run with resumable=False, and reject checkpoint/resume (M1 §6)."""
    import hallucination_lab as hl
    from hallucination_lab import ErrorCode, ExtensionBindings, HallucinationLabError, Request, receipt_to_dict

    dummy_weights = _make_dummy_weights_file(tmp_path)
    cfg = make_compact_single_state_config(
        total_steps=3,
        weights_path=str(dummy_weights),
        loss_id="m4_fixture.inprocess_loss",
        loss_version="1.0.0",
        loss_params={},
        loss_scope="m4_fixture.inprocess_v1",
        optimizer_id="m4_fixture.inprocess_opt",
        optimizer_version="1.0.0",
        optimizer_params={},
        optimizer_state_version=1,
        optimizer_restore_compatibility="m4_fixture.inprocess_opt:v1",
    )
    exts = ExtensionBindings(
        opt_loss=make_inprocess_only_loss(),
        optimizer=make_inprocess_only_optimizer(),
    )

    r_chk = receipt_to_dict(
        hl.check(
            Request(operation="check", inputs={"target_operation": "run", "output_dir": str(tmp_path / "ip_chk")}, config=cfg),
            extensions=exts,
        )
    )
    assert r_chk["payload"]["ok"] is True
    assert r_chk["payload"]["resumable"] is False
    assert r_chk["payload"]["non_resumable_reasons"], "Must explain why in-process extension is non-resumable"
    ext_records = r_chk["payload"]["extensions"]
    assert any(
        rec["cross_process_locatable"] is False and rec["locator"] is None
        for rec in (ext_records.values() if isinstance(ext_records, dict) else ext_records)
    )

    r_sc = receipt_to_dict(
        hl.score(
            Request(operation="score", inputs={"candidate": {"var_seqs": {"v_core": "CDEF"}}}, config=cfg),
            extensions=exts,
            adapter=ContractCpuAdapter(),
        )
    )
    assert r_sc["request_status"] == "DONE"

    run_dir = tmp_path / "ip_run"
    cp_error_holder: list[ErrorCode] = []

    def _try_checkpoint_on_start(run_id: str, active_dir: Path) -> None:
        del run_id
        try:
            hl.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(active_dir)}))
        except HallucinationLabError as exc:
            cp_error_holder.append(exc.diagnostic.code)

    r_run = receipt_to_dict(
        hl.run(
            Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
            extensions=exts,
            adapter=ContractCpuAdapter(),
            on_run_started=_try_checkpoint_on_start,
        )
    )
    assert r_run["run_status"] == "COMPLETED"
    assert cp_error_holder == [ErrorCode.CONTRACT], (
        f"checkpoint on non-locatable in-process run must reject with CONTRACT, got {cp_error_holder}"
    )
    assert r_run["payload"]["snapshots"] == [], "Non-locatable run must not publish any resumable snapshot"

    with pytest.raises(HallucinationLabError) as exc_res:
        hl.resume(
            Request(
                operation="resume",
                inputs={"snapshot_ref": str(tmp_path / "fake_snap"), "output_dir": str(tmp_path / "ip_res")},
            ),
            extensions=exts,
            adapter=ContractCpuAdapter(),
        )
    assert exc_res.value.diagnostic.code in (ErrorCode.CONTRACT, ErrorCode.READ)


# ===========================================================================
# GROUP R: Direct Reports & Runtime Regression Cases (CPU-runnable)
# ===========================================================================

NESTED_ARRAY_OPT_REF = "tests.m4_fixtures.extensions:make_nested_array_state_optimizer"


def _build_valid_exportable_job_for_reports(run_dir: Path) -> tuple[dict[str, Any], str]:
    """Create a complete, verified exportable COMPLETED job on disk via storage.JobStore."""
    import numpy as np

    from hallucination_lab.contracts import (
        CandidateEval,
        DiscreteCandidate,
        DistogramOutput,
        EvalProtocol,
        PrecisionPolicy,
        Result,
        RunStatus,
    )
    from hallucination_lab.core.alphabet import AF3_ALPHABET_DIGEST
    from hallucination_lab.storage import JobStore, eval_protocol_to_dict, load_run_state, result_to_dict

    store = JobStore.create_exclusive(run_dir, run_id="run_reports_valid_01")
    try:
        pol = PrecisionPolicy.fp32_verification()
        proto = EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=pol,
            loss_id="m4_fixture.pure_hard_loss",
            loss_version="1.0.0",
            loss_params={},
            comparability_scope="m4_fixture.pure_hard_v1",
        )
        cfg_dig = _v8_write_valid_static_configs(store, proto, total_steps=1)

        cand = DiscreteCandidate(
            var_seqs={"v0": "AC"},
            state_chain_seqs={"state_0": {"A": "AC"}},
            ligand_digests={"state_0": {}},
            alphabet_digest=AF3_ALPHABET_DIGEST,
        )
        dg = DistogramOutput(
            logits=np.zeros((2, 2, 64), dtype=np.float32),
            probs=np.full((2, 2, 64), 1.0 / 64.0, dtype=np.float32),
            bin_edges=np.linspace(2.3125, 21.6875, 63, dtype=np.float32),
            contact_probs=np.full((2, 2), 19.0 / 64.0, dtype=np.float32),
            pair_valid_mask=np.ones((2, 2), dtype=bool),
            topology_digest="t" * 64,
            atom_map_digest="a" * 64,
            identity_digest="i" * 64,
        )
        dref = store.save_distogram_artifact(
            "state_0", dg, seq_digest=cand.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
        )
        ev0 = CandidateEval(
            commit_seq=0,
            source_step=0,
            candidate=cand,
            eval_score=0.5,
            eval_terms={"contact_mse": 0.5},
            eval_direction="minimize",
            eval_protocol_digest=proto.eval_protocol_digest,
            topology_digests={"state_0": "t" * 64},
            atom_map_digests={"state_0": "a" * 64},
            identity_digests={"state_0": "i" * 64},
            distogram_refs={"state_0": dref["relpath"]},
            cache_hit=False,
        )
        ev1 = CandidateEval(
            commit_seq=1,
            source_step=1,
            candidate=cand,
            eval_score=0.45,
            eval_terms={"contact_mse": 0.45},
            eval_direction="minimize",
            eval_protocol_digest=proto.eval_protocol_digest,
            topology_digests={"state_0": "t" * 64},
            atom_map_digests={"state_0": "a" * 64},
            identity_digests={"state_0": "i" * 64},
            distogram_refs={"state_0": dref["relpath"]},
            cache_hit=False,
        )
        store.write_commit(ev0, distogram_file_refs={"state_0": dref})
        store.write_commit(ev1, distogram_file_refs={"state_0": dref})
        store.write_opt_step(
            0,
            {
                "version": 1,
                "source_step": 0,
                "commit_seq": 1,
                "opt_loss": 0.45,
                "opt_terms": {"contact_mse": 0.45},
                "phase_id": "phase_0",
                "seq_rep_mode": "logits",
                "atomic_feature_mode": "dynamic_argmax",
                "recycle_count": 0,
            },
        )
        res_final = Result(
            result_id="res_final_1",
            role="final",
            commit_seq=1,
            candidate_eval=ev1,
            comparability_scope=proto.comparability_scope,
            available=True,
            valid_scope="completed",
        )
        res_best = Result(
            result_id="res_best_1",
            role="best",
            commit_seq=1,
            candidate_eval=ev1,
            comparability_scope=proto.comparability_scope,
            available=True,
            valid_scope="completed",
        )
        store.publish_revision(
            run_status=RunStatus.COMPLETED,
            config_digest=cfg_dig,
            input_digest="d" * 64,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "reports_direct_test"},
            resumable=True,
            non_resumable_reasons=(),
            parent_ref=None,
            latest_commit_seq=1,
            num_commits=2,
            num_opt_steps=1,
            final_result=result_to_dict(res_final, distogram_file_refs={"state_0": dref}),
            best_result=result_to_dict(res_best, distogram_file_refs={"state_0": dref}),
            results_status_note="completed",
            stopped_early=False,
            stop_reason=None,
            exportable=True,
            elapsed_seconds=0.05,
            diagnostic=None,
            control_requests=[],
        )
    finally:
        store.close()

    loaded = load_run_state(run_dir, verify_artifacts=True)
    return dict(loaded.manifest), str(loaded.manifest_sha256)


@pytest.mark.parametrize(
    "case_id",
    [
        "missing_commit_index_orphan_file",
        "missing_resolved_config_static_sha",
        "missing_opt_step_sha",
        "missing_distogram_manifest_index",
    ],
)
def test_r1_direct_reports_export_rejects_missing_index_missing_sha_and_orphan_files(
    tmp_path: Path,
    case_id: str,
) -> None:
    """reports.export_run_bundle must reject missing manifest indices, missing hashes, or orphan unconfirmed files."""
    from hallucination_lab.contracts import ErrorCode, HallucinationLabError
    from hallucination_lab.reports import export_run_bundle

    src_run = tmp_path / f"src_{case_id}"
    manifest, manifest_sha = _build_valid_exportable_job_for_reports(src_run)

    # Positive control FIRST: unmodified manifest exports cleanly!
    ok_out = tmp_path / f"ok_export_{case_id}"
    ok_payload = export_run_bundle(
        run_dir=src_run,
        manifest=manifest,
        manifest_sha256=manifest_sha,
        output_dir=ok_out,
        export_format="json",
    )
    assert (ok_out / "export_manifest.json").is_file()
    assert ok_payload["final_result_id"] == "res_final_1"

    # Negative control: strip required manifest index or digest while leaving file on disk
    bad_manifest = copy.deepcopy(manifest)
    if case_id == "missing_commit_index_orphan_file":
        bad_manifest["artifacts"]["commits"] = []
    elif case_id == "missing_resolved_config_static_sha":
        bad_manifest["artifacts"]["static_files"].pop("config/resolved_config.json", None)
    elif case_id == "missing_opt_step_sha":
        bad_manifest["artifacts"]["opt_steps"][0].pop("sha256", None)
    elif case_id == "missing_distogram_manifest_index":
        bad_manifest["artifacts"]["distograms"] = {}
    else:
        raise AssertionError(f"Unhandled case_id: {case_id}")

    src_hashes_before = snapshot_tree_hashes(src_run)
    bad_out = tmp_path / f"bad_export_{case_id}"
    with pytest.raises(HallucinationLabError) as exc_info:
        export_run_bundle(
            run_dir=src_run,
            manifest=bad_manifest,
            manifest_sha256=manifest_sha,
            output_dir=bad_out,
            export_format="json",
        )
    assert exc_info.value.diagnostic.code == ErrorCode.INTEGRITY, (
        f"[{case_id}] Expected INTEGRITY, got {exc_info.value.diagnostic}"
    )
    assert not bad_out.exists(), f"[{case_id}] Rejected export left behind output directory!"
    assert snapshot_tree_hashes(src_run) == src_hashes_before


def _make_minimal_runtime_compat_args(*, adapter: Any) -> dict[str, Any]:
    from hallucination_lab.config import resolve_config
    from hallucination_lab.contracts import DesignBinding, EvalProtocol, ExtensionIdentity
    from hallucination_lab.core.inputs import ProblemInputSpec, ProteinChainInput, StateInputSpec, prepare_problem
    from hallucination_lab.core.schedule import PhasedSchedule, SchedulePhaseSpec, get_schedule_spec_digest

    cfg = make_compact_single_state_config(total_steps=2, precision_preset="fp32_verification")
    rc = resolve_config(config=cfg, operation="run")
    prepared = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="state_0",
                    chains=[ProteinChainInput(chain_id="A", sequence="ACDEFG", fixed_residues={0: "A", 5: "G"})],
                    design_bindings=[
                        DesignBinding(
                            var_id="v_core",
                            var_indices=(0, 1, 2, 3),
                            chain_id="A",
                            residue_indices=(1, 2, 3, 4),
                        )
                    ],
                    token_buckets=(16,),
                )
            ],
            design_vars={"v_core": 4},
            init_mode="sequence",
            init_sequences={"v_core": "CDEF"},
            precision_policy=rc.precision_policy,
        )
    )
    sched = PhasedSchedule([SchedulePhaseSpec(phase_id="p0", steps=2)])
    sched_dig = get_schedule_spec_digest(sched) or "sched_dig"
    proto = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=rc.precision_policy,
        loss_id="m4_fixture.pure_hard_loss",
        loss_version="1.0.0",
        loss_params={},
        comparability_scope="m4_fixture.pure_hard_v1",
    )
    exts = {
        "opt_loss": ExtensionIdentity(
            role="opt_loss",
            extension_id="m4_fixture.pure_hard_loss",
            extension_version="1.0.0",
            params={},
            cross_process_locatable=True,
            locator=PURE_HARD_LOSS_REF,
            direction="minimize",
            comparability_scope="m4_fixture.pure_hard_v1",
            term_descriptions={"contact_mse": "mse", "aa_preference": "aa"},
        )
    }
    return dict(
        resolved_config=rc,
        prepared=prepared,
        eval_protocol=proto,
        schedule=sched,
        schedule_spec_digest=sched_dig,
        adapter=adapter,
        extensions_identities=exts,
        root_seed=17,
        eval_seed=17,
    )


@pytest.mark.parametrize(
    "case_id",
    [
        "loaded_params_identity_extracted_nonempty",
        "empty_model_and_weights_digests_rejected_not_equal",
        "distinct_loaded_params_adapters_rejected_on_resume",
    ],
)
def test_r2_direct_runtime_adapter_loaded_params_identity_and_nonempty_check(case_id: str) -> None:
    """runtime must read real AF3 adapter.loaded_params digests and never treat two empty digests as compatible."""
    from hallucination_lab.contracts import ErrorCode, HallucinationLabError
    from hallucination_lab.runtime import _verify_compatibility_dict, build_snapshot_compatibility
    from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter

    adapter_a = LoadedParamsShapedCpuAdapter(
        loaded_model_digest="af3_real_model_digest_A",
        loaded_weights_digest="af3_real_weights_digest_A",
    )
    assert not hasattr(adapter_a, "model_digest") and not hasattr(adapter_a, "weights_digest")
    compat_a = build_snapshot_compatibility(**_make_minimal_runtime_compat_args(adapter=adapter_a))

    if case_id == "loaded_params_identity_extracted_nonempty":
        assert compat_a["model"]["model_digest"] == "af3_real_model_digest_A", (
            f"runtime failed to read adapter.loaded_params.model_digest: got {compat_a['model']!r}"
        )
        assert compat_a["model"]["weights_digest"] == "af3_real_weights_digest_A", (
            f"runtime failed to read adapter.loaded_params.weights_digest: got {compat_a['model']!r}"
        )
    elif case_id == "empty_model_and_weights_digests_rejected_not_equal":
        saved_empty = copy.deepcopy(compat_a)
        active_empty = copy.deepcopy(compat_a)
        saved_empty["model"]["model_digest"] = ""
        saved_empty["model"]["weights_digest"] = ""
        active_empty["model"]["model_digest"] = ""
        active_empty["model"]["weights_digest"] = ""
        with pytest.raises(HallucinationLabError) as exc:
            _verify_compatibility_dict(saved_empty, active_empty)
        assert exc.value.diagnostic.code == ErrorCode.INTEGRITY
    elif case_id == "distinct_loaded_params_adapters_rejected_on_resume":
        adapter_b = LoadedParamsShapedCpuAdapter(
            loaded_model_digest="af3_real_model_digest_B",
            loaded_weights_digest="af3_real_weights_digest_B",
        )
        compat_b = build_snapshot_compatibility(**_make_minimal_runtime_compat_args(adapter=adapter_b))
        with pytest.raises(HallucinationLabError) as exc:
            _verify_compatibility_dict(compat_a, compat_b)
        assert exc.value.diagnostic.code == ErrorCode.INTEGRITY
    else:
        raise AssertionError(f"Unhandled case_id: {case_id}")


@pytest.mark.parametrize(
    "case_id",
    [
        "compatibility_contains_nonempty_code_and_env_identity",
        "code_identity_mismatch_rejected_integrity",
        "env_identity_mismatch_rejected_integrity",
        "empty_code_or_env_identity_rejected_not_equal",
    ],
)
def test_r3_direct_runtime_code_and_env_identity_verified_on_resume(case_id: str) -> None:
    """Snapshot compatibility must bind & verify non-empty engine code identity and required environment identity (M1 §4)."""
    from hallucination_lab.contracts import ErrorCode, HallucinationLabError
    from hallucination_lab.runtime import _verify_compatibility_dict, build_snapshot_compatibility

    compat = build_snapshot_compatibility(**_make_minimal_runtime_compat_args(adapter=ContractCpuAdapter()))

    # Discover code identity key(s) and environment identity key(s) exposed in compatibility dict
    code_keys = [k for k in compat.keys() if "code" in k.lower() or "source" in k.lower()]
    env_keys = [k for k in compat.keys() if "env" in k.lower() or "runtime" in k.lower()]

    if case_id == "compatibility_contains_nonempty_code_and_env_identity":
        assert code_keys, f"Snapshot compatibility lacks engine code identity field (keys={sorted(compat.keys())})"
        assert env_keys, f"Snapshot compatibility lacks required environment identity field (keys={sorted(compat.keys())})"
        for k in code_keys:
            assert compat[k], f"Code identity field {k!r} must be non-empty"
        for k in env_keys:
            assert compat[k], f"Environment identity field {k!r} must be non-empty"
    elif case_id == "code_identity_mismatch_rejected_integrity":
        assert code_keys or "package_version" in compat
        mutated = copy.deepcopy(compat)
        if code_keys:
            k = code_keys[0]
            mutated[k] = {"tampered": True} if isinstance(mutated[k], Mapping) else "0" * 64
        else:
            mutated["package_version"] = "9.9.9-altered"
        with pytest.raises(HallucinationLabError) as exc:
            _verify_compatibility_dict(mutated, compat)
        assert exc.value.diagnostic.code == ErrorCode.INTEGRITY
    elif case_id == "env_identity_mismatch_rejected_integrity":
        assert env_keys, f"Snapshot compatibility lacks required environment identity field (keys={sorted(compat.keys())})"
        mutated = copy.deepcopy(compat)
        k = env_keys[0]
        mutated[k] = {"tampered_env": True} if isinstance(mutated[k], Mapping) else "altered_env_v99"
        with pytest.raises(HallucinationLabError) as exc:
            _verify_compatibility_dict(mutated, compat)
        assert exc.value.diagnostic.code == ErrorCode.INTEGRITY
    elif case_id == "empty_code_or_env_identity_rejected_not_equal":
        assert code_keys and env_keys, (
            f"Missing required code/env identity fields in compatibility (keys={sorted(compat.keys())})"
        )
        saved_e = copy.deepcopy(compat)
        active_e = copy.deepcopy(compat)
        saved_e[code_keys[0]] = ""
        active_e[code_keys[0]] = ""
        with pytest.raises(HallucinationLabError) as exc:
            _verify_compatibility_dict(saved_e, active_e)
        assert exc.value.diagnostic.code == ErrorCode.INTEGRITY
    else:
        raise AssertionError(f"Unhandled case_id: {case_id}")


@pytest.mark.parametrize(
    "case_id",
    [
        "restore_already_bfloat16_no_double_bitcast",
        "nested_0d_bf16_custom_optimizer_snapshot_roundtrip",
    ],
)
def test_r4_direct_runtime_bfloat16_restore_no_double_bitcast_and_nested_optimizer_host_state(
    tmp_path: Path,
    case_id: str,
) -> None:
    """Prevent bfloat16 double-bitcast in runtime._restore_array_with_dtype and verify nested 0-D/bf16 optimizer host roundtrip."""
    import jax.numpy as jnp
    import ml_dtypes
    import numpy as np

    from hallucination_lab.contracts import (
        CandidateEval,
        DesignSpace,
        DiscreteCandidate,
        EvalProtocol,
        HardDecision,
        PrecisionPolicy,
        RunStatus,
    )
    from hallucination_lab.core.alphabet import AA_ALPHABET_AF3, AF3_ALPHABET_DIGEST
    from hallucination_lab.runtime import _preserve_optimizer_host_tree, _restore_array_with_dtype
    from hallucination_lab.storage import (
        JobStore,
        candidate_eval_to_dict,
        eval_protocol_to_dict,
        load_and_verify_snapshot,
    )
    from tests.m4_fixtures.extensions import make_nested_array_state_optimizer

    if case_id == "restore_already_bfloat16_no_double_bitcast":
        expected = np.asarray([[1.5, -2.25, 0.0], [3.75, -0.125, 4.0]], dtype=ml_dtypes.bfloat16)
        # Case A: already-restored ml_dtypes.bfloat16 host array (what fixed storage.py returns!)
        restored_host = _restore_array_with_dtype(expected, "bfloat16")
        assert str(restored_host.dtype) == "bfloat16"
        assert np.array_equal(np.asarray(restored_host, dtype=np.float32), expected.astype(np.float32)), (
            f"Double-bitcast corruption on ml_dtypes.bfloat16: got {np.asarray(restored_host, dtype=np.float32).tolist()}, "
            f"expected {expected.astype(np.float32).tolist()}"
        )
        # Case B: JAX bfloat16 array
        restored_jax = _restore_array_with_dtype(jnp.asarray(expected), "bfloat16")
        assert str(restored_jax.dtype) == "bfloat16"
        assert np.array_equal(np.asarray(restored_jax, dtype=np.float32), expected.astype(np.float32))
        # Case C: raw uint16 bit-encoded bfloat16 (legacy/storage wire representation)
        raw_u16 = expected.view(np.uint16)
        restored_u16 = _restore_array_with_dtype(raw_u16, "bfloat16")
        assert str(restored_u16.dtype) == "bfloat16"
        assert np.array_equal(np.asarray(restored_u16, dtype=np.float32), expected.astype(np.float32))

    elif case_id == "nested_0d_bf16_custom_optimizer_snapshot_roundtrip":
        pol = PrecisionPolicy.fp32_verification()
        space = DesignSpace(vars={"v0": 2}, aa_alphabet=AA_ALPHABET_AF3, alphabet_digest=AF3_ALPHABET_DIGEST)
        opt = make_nested_array_state_optimizer(lr=0.3, momentum=0.45)
        v0 = {"v0": jnp.zeros((2, 20), dtype=jnp.float32)}
        st0 = opt.init(v0, space, pol)
        host_tree = _preserve_optimizer_host_tree(opt.serialize_state(st0))

        # Runtime must NOT stringify numeric leaves before passing to storage!
        assert isinstance(host_tree["nested"]["scalar_0d_f64"], np.ndarray)
        assert host_tree["nested"]["scalar_0d_f64"].shape == ()
        assert str(host_tree["nested"]["bf16_scale_vec"].dtype) == "bfloat16"

        run_dir = tmp_path / "nested_opt_snap_run"
        store = JobStore.create_exclusive(run_dir, run_id="run_nested_opt_01")
        try:
            proto = EvalProtocol(
                atomic_feature_mode="dynamic_argmax",
                recycle_count=0,
                eval_rng_policy="fixed",
                eval_direction="minimize",
                precision_policy=pol,
                loss_id="m4_fixture.pure_hard_loss",
                loss_version="1.0.0",
                loss_params={},
                comparability_scope="m4_fixture.pure_hard_v1",
            )
            cfg_dig_nested = _v8_write_valid_static_configs(store, proto, total_steps=1)
            cand = DiscreteCandidate(
                var_seqs={"v0": "AC"},
                state_chain_seqs={"state_0": {"A": "AC"}},
                ligand_digests={"state_0": {}},
                alphabet_digest=AF3_ALPHABET_DIGEST,
            )
            ev0 = CandidateEval(
                commit_seq=0,
                source_step=0,
                candidate=cand,
                eval_score=1.0,
                eval_terms={"t": 1.0},
                eval_direction="minimize",
                eval_protocol_digest=proto.eval_protocol_digest,
                topology_digests={"state_0": "t" * 64},
                atom_map_digests={"state_0": "a" * 64},
                identity_digests={"state_0": "i" * 64},
                distogram_refs={"state_0": "ref0"},
                cache_hit=False,
            )
            ev0_d = candidate_eval_to_dict(ev0)
            from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

            store.write_commit(ev0, distogram_file_refs={})
            sched_host, rng_host = make_valid_snapshot_schedule_and_rng(step_index=0, total_steps=1, root_seed=0)
            hd = HardDecision(
                step_index=0,
                var_hard_aa_ids={"v0": np.asarray([0, 4], dtype=np.int32)},
                discrete_candidate=cand,
                projection_mode="logits_argmax",
                schedule_digest=sched_host["schedule_digest"],
                rng_key_digest=rng_host["rep_key_digest"],
            )
            snap_entry = store.write_snapshot(
                commit_seq=0,
                step_index=0,
                design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
                optimizer_state_host=host_tree,
                schedule_state_host=sched_host,
                schedule_extra_arrays=None,
                rng_state=rng_host,
                hard_decision=hd,
                parent_history_dicts=[ev0_d],
                final_eval_dict=ev0_d,
                best_eval_dict=ev0_d,
                compatibility={"extensions": {}},
                eval_protocol_digest=proto.eval_protocol_digest,
                alphabet_digest=AF3_ALPHABET_DIGEST,
                precision_policy_digest=pol.policy_digest,
            )
            store.publish_revision(
                run_status=RunStatus.STOPPED,
                config_digest=cfg_dig_nested,
                input_digest="a" * 64,
                eval_protocol_digest=proto.eval_protocol_digest,
                provenance={"source": "contract_workflows"},
                resumable=True,
                non_resumable_reasons=(),
                parent_ref=None,
                latest_commit_seq=0,
                num_commits=1,
                num_opt_steps=0,
                final_result=None,
                best_result=None,
                results_status_note="stopped",
                stopped_early=True,
                stop_reason="test",
                exportable=False,
                elapsed_seconds=0.1,
                diagnostic=None,
                control_requests=[],
            )
        finally:
            store.close()

        bundle = load_and_verify_snapshot(run_dir=run_dir, snapshot_id=snap_entry["snapshot_id"])
        restored_state = opt.deserialize_state(bundle.optimizer_state_host, space, pol)
        assert restored_state.step == 0
        assert restored_state.payload["ema_scalar"] == pytest.approx(1.25)
        assert restored_state.payload["bf16_weights"] == [1.5, -2.25, 0.75, 3.5]
    else:
        raise AssertionError(f"Unhandled case_id: {case_id}")


# ===========================================================================
# End-to-End Public CLI Regression Additions
# ===========================================================================


def test_b3_public_export_rejects_missing_index_missing_sha_and_orphan_files(tmp_path: Path) -> None:
    """Public CLI export must reject missing manifest indices, missing SHA digests, or unconfirmed orphan files."""
    cfg = make_compact_single_state_config(total_steps=2, precision_preset="fp32_verification")
    toml_path = write_toml_config(tmp_path / "exp_integrity.toml", cfg)
    base_run = tmp_path / "exp_base_run"
    _assert_cli_success(
        _run_worker_cli(["run", "--config", str(toml_path), "--output", str(base_run), "--loss-impl", PURE_HARD_LOSS_REF]),
        expected_op="run",
    )

    for mutation in ("drop_commit_index", "drop_resolved_cfg_sha", "drop_distogram_index"):
        mut_dir = tmp_path / f"mut_{mutation}"
        shutil.copytree(base_run, mut_dir)
        cur = json.loads((mut_dir / "current.json").read_text(encoding="utf-8"))
        manifest_p = mut_dir / cur["manifest_relpath"]
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        if mutation == "drop_commit_index":
            manifest["artifacts"]["commits"] = []
        elif mutation == "drop_resolved_cfg_sha":
            manifest["artifacts"]["static_files"].pop("config/resolved_config.json", None)
        elif mutation == "drop_distogram_index":
            manifest["artifacts"]["distograms"] = {}
        raw_m = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        manifest_p.write_bytes(raw_m)
        import hashlib

        cur["manifest_sha256"] = hashlib.sha256(raw_m).hexdigest()
        (mut_dir / "current.json").write_text(json.dumps(cur, indent=2), encoding="utf-8")

        src_hashes = snapshot_tree_hashes(mut_dir)
        out_dir = tmp_path / f"out_{mutation}"
        p_exp = _run_real_cli(["export", "--run-dir", str(mut_dir), "--output", str(out_dir), "--format", "json"])
        _assert_cli_error(p_exp, expected_exit_code=4, expected_error_code="INTEGRITY", expected_op="export")
        assert not out_dir.exists()
        assert snapshot_tree_hashes(mut_dir) == src_hashes


def test_e4_cross_process_nested_array_custom_optimizer_0d_bf16_and_loaded_params_resume(tmp_path: Path) -> None:
    """True 3-process CLI run vs checkpoint+stop+resume with nested 0-D/bf16 optimizer state & AF3-shaped loaded_params."""
    cfg = make_compact_single_state_config(
        total_steps=4,
        precision_preset="fp32_verification",
        root_seed=55,
        eval_seed=55,
        eval_rng_policy="per_step",
        optimizer_id="m4_fixture.nested_array_opt",
        optimizer_version="1.0.0",
        optimizer_params={"lr": 0.35, "momentum": 0.45},
        optimizer_state_version=1,
        optimizer_restore_compatibility="m4_fixture.nested_array_opt:v1",
    )
    toml_path = write_toml_config(tmp_path / "nested_opt.toml", cfg)
    impl_flags = ["--loss-impl", PURE_HARD_LOSS_REF, "--optimizer-impl", NESTED_ARRAY_OPT_REF]
    adapter_spec = {
        "adapter_shape": "loaded_params",
        "loaded_model_digest": "af3_loaded_model_v42",
        "loaded_weights_digest": "af3_loaded_weights_v42",
        "precision_preset": "fp32_verification",
    }

    run_a = tmp_path / "nested_run_a"
    d_a = _assert_cli_success(
        _run_worker_cli(["run", "--config", str(toml_path), "--output", str(run_a), *impl_flags], adapter_spec=adapter_spec),
        expected_op="run",
    )
    assert d_a["run_status"] == "COMPLETED" and d_a["payload"]["num_commits"] == 5

    run_b = tmp_path / "nested_run_b"
    ready_f = tmp_path / "nested_ready.json"
    rel_f = tmp_path / "nested_rel.go"
    proc_b = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_b), *impl_flags],
        adapter_spec={**adapter_spec, "pause_on_eager_call": 3, "ready_file": str(ready_f), "release_file": str(rel_f)},
    )
    try:
        _wait_for_file(ready_f, proc=proc_b)
        _assert_cli_success(_run_real_cli(["checkpoint", "--run-dir", str(run_b)]), expected_op="checkpoint")
        _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(run_b)]), expected_op="stop")
        _touch_release(rel_f)
        out_b, err_b = proc_b.communicate(timeout=90.0)
        assert proc_b.returncode == 0, f"Run B failed:\n{out_b}\n{err_b}"
        d_b = _parse_single_json_object(out_b)
        assert d_b["run_status"] == "STOPPED"
        snap_id = d_b["payload"]["snapshots"][0]["snapshot_id"]
    finally:
        if proc_b.poll() is None:
            proc_b.kill()
            proc_b.wait(timeout=5.0)

    # Verify snapshot recorded real non-empty loaded_params digests (not "")
    snap_doc = json.loads((run_b / "snapshots" / snap_id / "snapshot.json").read_text(encoding="utf-8"))
    assert snap_doc["compatibility"]["model"]["model_digest"] == "af3_loaded_model_v42"
    assert snap_doc["compatibility"]["model"]["weights_digest"] == "af3_loaded_weights_v42"

    run_b_hashes = snapshot_tree_hashes(run_b)
    run_c = tmp_path / "nested_run_c"
    d_c = _assert_cli_success(
        _run_worker_cli(
            ["resume", "--run-dir", str(run_b), "--snapshot-id", snap_id, "--output", str(run_c), *impl_flags],
            adapter_spec=adapter_spec,
        ),
        expected_op="resume",
    )
    assert d_c["run_status"] == "COMPLETED"
    assert snapshot_tree_hashes(run_b) == run_b_hashes

    hist_a = _load_commit_history(run_a)
    hist_c = _load_commit_history(run_c)
    assert len(hist_a) == len(hist_c) == 5
    for idx, (ca, cc) in enumerate(zip(hist_a, hist_c)):
        assert ca["candidate"]["seq_digest"] == cc["candidate"]["seq_digest"]
        _assert_close_floats(ca["eval_score"], cc["eval_score"], atol=CPU_FP32_ATOL, rtol=CPU_FP32_RTOL, label=f"nested[{idx}]")

    # Resuming same snapshot with altered loaded_params weights digest & existing output_dir -> INTEGRITY (4) BEFORE DESTINATION (3)!
    existing_dest = tmp_path / "existing_resume_target"
    existing_dest.mkdir()
    p_mismatch = _run_worker_cli(
        ["resume", "--run-dir", str(run_b), "--snapshot-id", snap_id, "--output", str(existing_dest), *impl_flags],
        adapter_spec={**adapter_spec, "loaded_weights_digest": "af3_loaded_weights_ALTERED"},
    )
    _assert_cli_error(p_mismatch, expected_exit_code=4, expected_error_code="INTEGRITY", expected_op="resume")


def test_e5_public_resume_rejects_code_or_env_identity_change_before_destination(tmp_path: Path) -> None:
    """Altered code or required environment identity in snapshot must reject INTEGRITY (4) before step 0 and DESTINATION (3)."""
    import hashlib

    cfg = make_compact_single_state_config(total_steps=3, precision_preset="fp32_verification")
    toml_path = write_toml_config(tmp_path / "code_env_res.toml", cfg)
    run_dir = tmp_path / "code_env_src"
    ready_f = tmp_path / "ce_ready.json"
    rel_f = tmp_path / "ce_rel.go"

    proc = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_dir), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={"pause_on_eager_call": 2, "ready_file": str(ready_f), "release_file": str(rel_f)},
    )
    try:
        _wait_for_file(ready_f, proc=proc)
        _assert_cli_success(_run_real_cli(["checkpoint", "--run-dir", str(run_dir)]), expected_op="checkpoint")
        _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(run_dir)]), expected_op="stop")
        _touch_release(rel_f)
        out, err = proc.communicate(timeout=60.0)
        assert proc.returncode == 0, f"Source run failed:\n{out}\n{err}"
        snap_id = _parse_single_json_object(out)["payload"]["snapshots"][0]["snapshot_id"]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    # Re-sign snapshot.json + parent manifest with mutated code/env identity so integrity_digest passes
    # and the compatibility check itself must reject BEFORE DESTINATION (existing output dir)!
    snap_orig = json.loads((run_dir / "snapshots" / snap_id / "snapshot.json").read_text(encoding="utf-8"))
    compat = snap_orig.get("compatibility", {})
    code_keys = [k for k in compat.keys() if "code" in k.lower() or "source" in k.lower()]
    env_keys = [k for k in compat.keys() if "env" in k.lower() or "runtime" in k.lower()]
    assert code_keys and env_keys, f"Snapshot compatibility missing code/env keys: {sorted(compat.keys())}"

    from hallucination_lab.contracts import sha256_canonical_json

    for kind, target_key in (("code", code_keys[0]), ("env", env_keys[0])):
        mut_run = tmp_path / f"mut_{kind}_run"
        shutil.copytree(run_dir, mut_run)
        snap_p = mut_run / "snapshots" / snap_id / "snapshot.json"
        snap_doc = json.loads(snap_p.read_text(encoding="utf-8"))
        old_val = snap_doc["compatibility"][target_key]
        snap_doc["compatibility"][target_key] = (
            {"tampered": True} if isinstance(old_val, Mapping) else "0" * 64
        )
        body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
        snap_doc["integrity_digest"] = sha256_canonical_json(body)
        snap_bytes = (json.dumps(snap_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
        snap_p.write_bytes(snap_bytes)
        new_snap_sha = hashlib.sha256(snap_bytes).hexdigest()

        cur_p = mut_run / "current.json"
        cur = json.loads(cur_p.read_text(encoding="utf-8"))
        man_p = mut_run / cur["manifest_relpath"]
        man = json.loads(man_p.read_text(encoding="utf-8"))
        for entry in man["artifacts"]["snapshots"]:
            if entry["snapshot_id"] == snap_id:
                entry["manifest_sha256"] = new_snap_sha
        man_bytes = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
        man_p.write_bytes(man_bytes)
        cur["manifest_sha256"] = hashlib.sha256(man_bytes).hexdigest()
        cur_p.write_text(json.dumps(cur, indent=2), encoding="utf-8")

        existing_dest = tmp_path / f"existing_dest_{kind}"
        existing_dest.mkdir()
        p_res = _run_worker_cli(
            [
                "resume",
                "--run-dir",
                str(mut_run),
                "--snapshot-id",
                snap_id,
                "--output",
                str(existing_dest),
                "--loss-impl",
                PURE_HARD_LOSS_REF,
            ]
        )
        _assert_cli_error(p_res, expected_exit_code=4, expected_error_code="INTEGRITY", expected_op="resume")


# ===========================================================================
# GROUP S: Additional Integration Contract Regressions
# ===========================================================================


def test_s1_status_and_check_status_verify_artifact_integrity(tmp_path: Path) -> None:
    """status & check(status) must not claim exportable/complete when final NPZ artifact is missing."""
    import hallucination_lab as hl
    from hallucination_lab import ErrorCode, ExtensionBindings, ExtensionRef, HallucinationLabError, Request, receipt_to_dict

    cfg = make_compact_single_state_config(total_steps=2, precision_preset="fp32_verification")
    toml_path = write_toml_config(tmp_path / "s1_status.toml", cfg)
    run_dir = tmp_path / "s1_run"
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    r_run = receipt_to_dict(
        hl.run(
            Request(operation="run", inputs={"config_path": str(toml_path), "output_dir": str(run_dir)}),
            extensions=exts,
            adapter=ContractCpuAdapter(),
        )
    )
    assert r_run["run_status"] == "COMPLETED" and r_run["payload"]["exportable"] is True

    # Positive control: unmodified completed run reports exportable=True via status, check(status), and CLI status
    st_ok = receipt_to_dict(hl.status(Request(operation="status", inputs={"run_dir": str(run_dir)})))
    assert st_ok["run_status"] == "COMPLETED" and st_ok["payload"]["exportable"] is True
    chk_ok = receipt_to_dict(
        hl.check(Request(operation="check", inputs={"target_operation": "status", "run_dir": str(run_dir)}))
    )
    assert chk_ok["payload"]["ok"] is True

    # Negative control: delete final result's distogram .npz while keeping current.json & manifest intact
    damaged_dir = tmp_path / "s1_damaged_run"
    shutil.copytree(run_dir, damaged_dir)
    drefs = st_ok["payload"]["final"]["candidate_eval"]["distogram_refs"]
    assert isinstance(drefs, Mapping) and drefs, f"Expected distogram_refs in final result: {drefs!r}"
    first_ref = next(iter(drefs.values()))
    relpath = first_ref["relpath"] if isinstance(first_ref, Mapping) else str(first_ref)
    target_npz = damaged_dir / relpath
    assert target_npz.is_file(), f"Expected distogram artifact at {target_npz}"
    target_npz.unlink()

    damaged_hashes = snapshot_tree_hashes(damaged_dir)

    # Public status MUST NOT claim exportable=True when final artifact is missing on disk!
    try:
        st_bad = receipt_to_dict(hl.status(Request(operation="status", inputs={"run_dir": str(damaged_dir)})))
    except HallucinationLabError as exc:
        assert exc.diagnostic.code == ErrorCode.INTEGRITY
    else:
        assert st_bad["payload"]["exportable"] is False, (
            f"status falsely claimed exportable=True despite missing final NPZ ({relpath})!"
        )
        assert st_bad["payload"]["diagnostic"] is not None, (
            "status must attach integrity diagnostic when final NPZ is missing!"
        )
    assert snapshot_tree_hashes(damaged_dir) == damaged_hashes, "status mutated damaged run directory!"

    # Public check(status) MUST also refuse to report clean exportable state
    try:
        chk_bad = receipt_to_dict(
            hl.check(Request(operation="check", inputs={"target_operation": "status", "run_dir": str(damaged_dir)}))
        )
    except HallucinationLabError as exc:
        assert exc.diagnostic.code == ErrorCode.INTEGRITY
    else:
        run_sum = chk_bad["payload"].get("run_summary") or {}
        assert run_sum.get("exportable") is False or chk_bad["payload"]["ok"] is False, (
            f"check(status) falsely reported intact exportable job despite missing final NPZ: {chk_bad['payload']}"
        )
    assert snapshot_tree_hashes(damaged_dir) == damaged_hashes


@pytest.mark.parametrize("mode", ["completed_run", "zero_commit_stopped", "checkpoint_done_control_write_fail"])
def test_s2_post_terminal_control_write_failure_preserves_single_terminal_state(
    tmp_path: Path,
    mode: str,
) -> None:
    """Post-commit control/requests.json write failure must never overwrite committed terminal or checkpoint DONE."""
    if os.geteuid() == 0:
        pytest.skip("Permission-based control-dir read-only test requires non-root user.")

    import hallucination_lab as hl
    from hallucination_lab import Request, receipt_to_dict

    total_steps = 4 if mode == "checkpoint_done_control_write_fail" else 2
    cfg = make_compact_single_state_config(
        total_steps=total_steps,
        precision_preset="fp32_verification",
        eval_rng_policy="per_step",
    )
    toml_path = write_toml_config(tmp_path / f"s2_{mode}.toml", cfg)
    run_dir = tmp_path / f"s2_run_{mode}"
    ready_f = tmp_path / f"s2_ready_{mode}.json"
    rel_f = tmp_path / f"s2_rel_{mode}.go"

    if mode == "completed_run":
        proc = _spawn_worker_cli(
            ["run", "--config", str(toml_path), "--output", str(run_dir), "--loss-impl", PURE_HARD_LOSS_REF],
            adapter_spec={
                "precision_preset": "fp32_verification",
                "pause_on_eager_call": 3,
                "ready_file": str(ready_f),
                "release_file": str(rel_f),
            },
        )
        expected_terminal = "COMPLETED"
    elif mode == "zero_commit_stopped":
        proc = _spawn_worker_cli(
            ["run", "--config", str(toml_path), "--output", str(run_dir), "--loss-impl", PURE_HARD_LOSS_REF],
            on_run_started_ready=ready_f,
            on_run_started_release=rel_f,
        )
        expected_terminal = "STOPPED"
    else:
        proc = _spawn_worker_cli(
            ["run", "--config", str(toml_path), "--output", str(run_dir), "--loss-impl", PURE_HARD_LOSS_REF],
            adapter_spec={
                "precision_preset": "fp32_verification",
                "pause_on_eager_call": 2,
                "ready_file": str(ready_f),
                "release_file": str(rel_f),
            },
        )
        expected_terminal = None

    ctrl_dir = run_dir / "control"
    cp_req_id: str | None = None
    try:
        _wait_for_file(ready_f, proc=proc)
        if mode == "checkpoint_done_control_write_fail":
            cp_rec = _assert_cli_success(_run_real_cli(["checkpoint", "--run-dir", str(run_dir)]), expected_op="checkpoint")
            cp_req_id = cp_rec["payload"]["control_request_id"]
        else:
            _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(run_dir)]), expected_op="stop")
        assert (ctrl_dir / ".control.lock").exists()
        ctrl_dir.chmod(0o555)
        _touch_release(rel_f)
        out, err = proc.communicate(timeout=60.0)
    finally:
        if ctrl_dir.exists():
            ctrl_dir.chmod(0o755)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    if mode == "checkpoint_done_control_write_fail":
        assert cp_req_id is not None
        done_revs = []
        for rp in sorted((run_dir / "revisions").glob("manifest_r*.json")):
            doc = json.loads(rp.read_text(encoding="utf-8"))
            for cr in doc.get("control_requests", []):
                if cr.get("request_id") == cp_req_id and cr.get("status") == "DONE":
                    done_revs.append((rp.name, cr.get("snapshot_id")))
        assert done_revs, (
            f"[{mode}] Target path not reached: no committed revision recorded checkpoint {cp_req_id} as DONE!"
        )
        confirmed_snap_id = done_revs[0][1]
        assert confirmed_snap_id, f"[{mode}] Committed DONE checkpoint missing snapshot_id: {done_revs}"

        st = receipt_to_dict(hl.status(Request(operation="status", inputs={"run_dir": str(run_dir)})))
        reqs_by_id = {r["request_id"]: r for r in st["payload"]["control_requests"]}
        assert cp_req_id in reqs_by_id
        assert reqs_by_id[cp_req_id]["status"] == "DONE", (
            f"[{mode}] Committed checkpoint DONE was overwritten to {reqs_by_id[cp_req_id]['status']!r} "
            f"(reason={reqs_by_id[cp_req_id].get('reason')!r}) after post-publish control/requests.json write failure!"
        )
        assert reqs_by_id[cp_req_id].get("snapshot_id") == confirmed_snap_id
        snap_ids = [s["snapshot_id"] for s in st["payload"]["snapshots"]]
        assert confirmed_snap_id in snap_ids
        return

    assert expected_terminal is not None
    st = receipt_to_dict(hl.status(Request(operation="status", inputs={"run_dir": str(run_dir)})))
    assert st["run_status"] == expected_terminal, (
        f"[{mode}] Expected single committed terminal status {expected_terminal!r}, got {st['run_status']!r}"
    )

    terminal_revs = []
    for rp in sorted((run_dir / "revisions").glob("manifest_r*.json")):
        doc = json.loads(rp.read_text(encoding="utf-8"))
        if doc.get("run_status") in ("COMPLETED", "STOPPED", "INTERRUPTED", "FAILED"):
            terminal_revs.append((rp.name, doc.get("run_status")))
    assert len(terminal_revs) == 1 and terminal_revs[0][1] == expected_terminal, (
        f"[{mode}] Expected single terminal revision {expected_terminal}, found {terminal_revs}"
    )

    if proc.returncode == 0:
        worker_receipt = _parse_single_json_object(out, stream_name="stdout")
    else:
        assert out.strip() == ""
        worker_receipt = _parse_cli_error_receipt_from_stderr(err)
    assert worker_receipt["run_status"] == expected_terminal, (
        f"[{mode}] Conflict between committed status ({expected_terminal}) and API/CLI receipt "
        f"run_status={worker_receipt['run_status']!r} (rc={proc.returncode})!"
    )


@pytest.mark.parametrize("tamper_mode", ["swapped_final_distogram_refs", "forged_worse_best_result"])
def test_s3_export_rejects_mismatched_role_distogram_binding_and_invalid_best_ranking(
    tmp_path: Path,
    tamper_mode: str,
) -> None:
    """export must verify full role-to-commit artifact bindings (distogram_refs) and full-history best ranking."""
    import hashlib

    import hallucination_lab as hl
    from hallucination_lab import ErrorCode, ExtensionBindings, ExtensionRef, HallucinationLabError, Request, receipt_to_dict

    cfg = make_compact_single_state_config(total_steps=3, precision_preset="fp32_verification", root_seed=19, eval_seed=19)
    toml_path = write_toml_config(tmp_path / f"s3_{tamper_mode}.toml", cfg)
    base_run = tmp_path / f"s3_base_{tamper_mode}"
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    r_run = receipt_to_dict(
        hl.run(
            Request(operation="run", inputs={"config_path": str(toml_path), "output_dir": str(base_run)}),
            extensions=exts,
            adapter=ContractCpuAdapter(rng_sensitive=False),
        )
    )
    assert r_run["run_status"] == "COMPLETED"

    ok_exp = tmp_path / f"s3_ok_{tamper_mode}"
    r_ok = receipt_to_dict(
        hl.export(Request(operation="export", inputs={"run_dir": str(base_run), "output_dir": str(ok_exp), "format": "json"}))
    )
    assert r_ok["request_status"] == "DONE" and (ok_exp / "export_manifest.json").is_file()

    commits = _load_commit_history(base_run)
    assert len(commits) == 4
    final_seq = r_run["payload"]["final"]["commit_seq"]
    best_seq = r_run["payload"]["best"]["commit_seq"]
    final_dref = commits[final_seq]["distogram_refs"]
    alt_commit = next((c for c in commits if c["distogram_refs"] != final_dref), None)
    worse_commit = max(commits, key=lambda c: float(c["eval_score"]))
    best_score = float(commits[best_seq]["eval_score"])
    assert alt_commit is not None, "Expected at least two distinct distograms across 4 commits to test binding mismatch"
    assert float(worse_commit["eval_score"]) > best_score, (
        "Expected strictly worse commit score than best to test full-history ranking check"
    )

    def _rewrite_manifest_with_valid_sha(run_copy: Path, mutator: Any) -> None:
        cur_p = run_copy / "current.json"
        cur = json.loads(cur_p.read_text(encoding="utf-8"))
        man_p = run_copy / cur["manifest_relpath"]
        man = json.loads(man_p.read_text(encoding="utf-8"))
        mutator(man)
        raw = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
        man_p.write_bytes(raw)
        cur["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        cur_p.write_text(json.dumps(cur, indent=2), encoding="utf-8")

    tampered_run = tmp_path / f"s3_{tamper_mode}"
    shutil.copytree(base_run, tampered_run)
    if tamper_mode == "swapped_final_distogram_refs":
        _rewrite_manifest_with_valid_sha(
            tampered_run,
            lambda m: m["final_result"]["candidate_eval"].__setitem__("distogram_refs", copy.deepcopy(alt_commit["distogram_refs"])),
        )
    else:
        def _forge_worse_best(m: dict[str, Any]) -> None:
            m["best_result"]["commit_seq"] = worse_commit["commit_seq"]
            m["best_result"]["candidate_eval"] = copy.deepcopy(worse_commit)

        _rewrite_manifest_with_valid_sha(tampered_run, _forge_worse_best)

    tampered_hashes = snapshot_tree_hashes(tampered_run)
    tampered_out = tmp_path / f"s3_out_{tamper_mode}"
    with pytest.raises(HallucinationLabError) as exc_bad:
        hl.export(
            Request(operation="export", inputs={"run_dir": str(tampered_run), "output_dir": str(tampered_out), "format": "json"})
        )
    assert exc_bad.value.diagnostic.code == ErrorCode.INTEGRITY, (
        f"[{tamper_mode}] Expected INTEGRITY rejecting tampered manifest role binding/ranking, got {exc_bad.value.diagnostic}"
    )
    assert not tampered_out.exists() and snapshot_tree_hashes(tampered_run) == tampered_hashes


def test_s4_resume_verifies_parent_opt_steps_hashes_and_rejects_missing_or_tampered(tmp_path: Path) -> None:
    """resume must verify parent opt_steps against confirmed manifest SHA and reject missing/swapped files."""
    import hallucination_lab as hl
    from hallucination_lab import ErrorCode, ExtensionBindings, ExtensionRef, HallucinationLabError, Request, receipt_to_dict

    cfg = make_compact_single_state_config(total_steps=3, precision_preset="fp32_verification")
    toml_path = write_toml_config(tmp_path / "s4_resume.toml", cfg)
    parent_run = tmp_path / "s4_parent"
    ready_f = tmp_path / "s4_ready.json"
    rel_f = tmp_path / "s4_rel.go"

    # Pause at eager call 2 (commit_seq=1, after opt_step 0 was committed!)
    proc = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(parent_run), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={"pause_on_eager_call": 2, "ready_file": str(ready_f), "release_file": str(rel_f)},
    )
    try:
        _wait_for_file(ready_f, proc=proc)
        _assert_cli_success(_run_real_cli(["checkpoint", "--run-dir", str(parent_run)]), expected_op="checkpoint")
        _assert_cli_success(_run_real_cli(["stop", "--run-dir", str(parent_run)]), expected_op="stop")
        _touch_release(rel_f)
        out, err = proc.communicate(timeout=60.0)
        assert proc.returncode == 0, f"Parent run failed:\n{out}\n{err}"
        d_par = _parse_single_json_object(out)
        assert d_par["run_status"] == "STOPPED" and d_par["payload"]["num_opt_steps"] >= 1
        snap_id = d_par["payload"]["snapshots"][0]["snapshot_id"]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    opt_step_0 = parent_run / "opt_steps" / "step_000000.json"
    assert opt_step_0.is_file(), f"Expected parent opt step file at {opt_step_0}"
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    # Positive control: unmodified parent copy resumes cleanly
    ok_parent = tmp_path / "s4_parent_ok"
    shutil.copytree(parent_run, ok_parent)
    r_ok = receipt_to_dict(
        hl.resume(
            Request(
                operation="resume",
                inputs={"run_dir": str(ok_parent), "snapshot_id": snap_id, "output_dir": str(tmp_path / "s4_child_ok")},
            ),
            extensions=exts,
            adapter=ContractCpuAdapter(),
        )
    )
    assert r_ok["run_status"] == "COMPLETED"

    # Negative control A: swap parent opt_steps/step_000000.json with different valid JSON (hash mismatch!)
    swapped_parent = tmp_path / "s4_parent_swapped"
    shutil.copytree(parent_run, swapped_parent)
    swapped_step = swapped_parent / "opt_steps" / "step_000000.json"
    step_doc = json.loads(swapped_step.read_text(encoding="utf-8"))
    step_doc["opt_loss"] = 999999.0
    swapped_step.write_text(json.dumps(step_doc, indent=2), encoding="utf-8")
    swapped_hashes = snapshot_tree_hashes(swapped_parent)

    with pytest.raises(HallucinationLabError) as exc_swap:
        hl.resume(
            Request(
                operation="resume",
                inputs={"run_dir": str(swapped_parent), "snapshot_id": snap_id, "output_dir": str(tmp_path / "s4_child_swapped")},
            ),
            extensions=exts,
            adapter=ContractCpuAdapter(),
        )
    assert exc_swap.value.diagnostic.code == ErrorCode.INTEGRITY, (
        f"Expected INTEGRITY rejecting tampered parent opt_step JSON, got {exc_swap.value.diagnostic}"
    )
    assert snapshot_tree_hashes(swapped_parent) == swapped_hashes

    # Negative control B: delete parent opt_steps/step_000000.json (missing required parent history!)
    missing_parent = tmp_path / "s4_parent_missing"
    shutil.copytree(parent_run, missing_parent)
    (missing_parent / "opt_steps" / "step_000000.json").unlink()
    missing_hashes = snapshot_tree_hashes(missing_parent)

    with pytest.raises(HallucinationLabError) as exc_miss:
        hl.resume(
            Request(
                operation="resume",
                inputs={"run_dir": str(missing_parent), "snapshot_id": snap_id, "output_dir": str(tmp_path / "s4_child_missing")},
            ),
            extensions=exts,
            adapter=ContractCpuAdapter(),
        )
    assert exc_miss.value.diagnostic.code in (ErrorCode.INTEGRITY, ErrorCode.READ), (
        f"Expected INTEGRITY/READ rejecting missing parent opt_step file, got {exc_miss.value.diagnostic}"
    )
    assert snapshot_tree_hashes(missing_parent) == missing_hashes


@pytest.mark.parametrize("neg_case", ["missing_candidate_rejected", "missing_candidate_and_loss_error_order"])
def test_s5_check_score_matches_score_required_candidate_and_error_order(
    tmp_path: Path,
    neg_case: str,
) -> None:
    """check(score) and score must agree on required candidate and candidate-vs-extension validation order."""
    import hallucination_lab as hl
    from hallucination_lab import ExtensionBindings, ExtensionRef, HallucinationLabError, Request, receipt_to_dict

    cfg = make_compact_single_state_config(total_steps=2, precision_preset="fp32_verification")
    toml_path = write_toml_config(tmp_path / f"s5_score_{neg_case}.toml", cfg)
    zero_toml = write_toml_config(tmp_path / f"s5_zero_{neg_case}.toml", make_zero_var_score_config())
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    if neg_case == "missing_candidate_rejected":
        chk_zero = receipt_to_dict(
            hl.check(
                Request(operation="check", inputs={"target_operation": "score", "config_path": str(zero_toml)}),
                extensions=exts,
                adapter=ContractCpuAdapter(),
            )
        )
        assert chk_zero["payload"]["ok"] is True
        sc_zero = receipt_to_dict(
            hl.score(
                Request(operation="score", inputs={"config_path": str(zero_toml)}),
                extensions=exts,
                adapter=ContractCpuAdapter(),
            )
        )
        assert sc_zero["request_status"] == "DONE"

        probe_adapter = ContractCpuAdapter()
        chk_with_cand = receipt_to_dict(
            hl.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "score", "config_path": str(toml_path), "candidate": {"var_seqs": {"v_core": "CDEF"}}},
                ),
                extensions=exts,
                adapter=probe_adapter,
            )
        )
        assert chk_with_cand["payload"]["ok"] is True
        assert probe_adapter.call_count == 0, "check(score) must not execute forward!"

        with pytest.raises(HallucinationLabError) as exc_sc_a:
            hl.score(
                Request(operation="score", inputs={"config_path": str(toml_path)}),
                extensions=exts,
                adapter=ContractCpuAdapter(),
            )
        with pytest.raises(HallucinationLabError) as exc_chk_a:
            hl.check(
                Request(operation="check", inputs={"target_operation": "score", "config_path": str(toml_path)}),
                extensions=exts,
                adapter=ContractCpuAdapter(),
            )
        assert exc_chk_a.value.diagnostic.code == exc_sc_a.value.diagnostic.code, (
            f"check(score) vs score error code mismatch when candidate omitted: "
            f"check={exc_chk_a.value.diagnostic} vs score={exc_sc_a.value.diagnostic}"
        )
        assert exc_chk_a.value.diagnostic.field == exc_sc_a.value.diagnostic.field

        p_cli_chk_a = _run_worker_cli(
            ["check", "--operation", "score", "--config", str(toml_path), "--loss-impl", PURE_HARD_LOSS_REF]
        )
        p_cli_sc_a = _run_worker_cli(
            ["score", "--config", str(toml_path), "--loss-impl", PURE_HARD_LOSS_REF]
        )
        assert p_cli_chk_a.returncode == p_cli_sc_a.returncode and p_cli_chk_a.returncode != 0, (
            f"CLI check(score) rc={p_cli_chk_a.returncode} != CLI score rc={p_cli_sc_a.returncode}"
        )
    else:
        with pytest.raises(HallucinationLabError) as exc_sc_b:
            hl.score(
                Request(operation="score", inputs={"config_path": str(toml_path)}),
                extensions=None,
                adapter=ContractCpuAdapter(),
            )
        with pytest.raises(HallucinationLabError) as exc_chk_b:
            hl.check(
                Request(operation="check", inputs={"target_operation": "score", "config_path": str(toml_path)}),
                extensions=None,
                adapter=ContractCpuAdapter(),
            )
        assert exc_chk_b.value.diagnostic.code == exc_sc_b.value.diagnostic.code, (
            f"Validation order inverted between check(score) and score: "
            f"check=({exc_chk_b.value.diagnostic.code.value}, {exc_chk_b.value.diagnostic.field!r}) "
            f"vs score=({exc_sc_b.value.diagnostic.code.value}, {exc_sc_b.value.diagnostic.field!r})"
        )
        assert exc_chk_b.value.diagnostic.field == exc_sc_b.value.diagnostic.field, (
            f"Validation field order inverted between check(score) and score: "
            f"check={exc_chk_b.value.diagnostic.field!r} vs score={exc_sc_b.value.diagnostic.field!r}"
        )
