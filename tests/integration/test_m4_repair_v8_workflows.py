"""M4 v8 independent cross-module public API, CLI, and subprocess integration verification.

Covers the v8 contract, integrity, precision, locatability, and staging-rollback reliability
and interface additions strictly through public Python API, unmodified CLI, and isolated
cross-process subprocesses:
  G1. Completion budget N vs committed history, typed bool-vs-int role fields (False != 0),
      terminal stop vs check(stop) score-tamper parity, resolved_config.effective vs
      config_digest consistency, mandatory problem/schedule static index entries, and
      legitimate COMPLETED (N=0 / N>0), STOPPED (prefix / 0-commit), FAILED positive controls.
  G2. Omitted default schedule.kind isolated LR precision preflight (SGD float32 & valid-beta
      Adam bfloat16, never masked by default b2=0.999), built-in opt_params scalar-only
      learning_rate/lr_scale vs legal phase ParamCurve & custom optimizer dict, three all-zero
      presets rejected at CONFIG vs legal 0-step constant/phased schedules, and compensating
      product / inactive override positive controls.
  G3. sys.modules ephemeral alias carrying a valid ModuleSpec is NOT cross-process locatable
      (runnable locally, resumable=False, rejected by fresh subprocess check/resume), whereas
      regular local package, PEP 420 namespace package, re-exported symbol, and explicit
      PYTHONPATH succeed in real cross-process check(resume) + resume; zero heavy-import
      global side effects.
  G4. Order-independent Stage 1 CLI USAGE error field selection across duplicate --config /
      --output, unknown flags, missing flag values, --candidate/--var-seq conflict, and
      duplicate/invalid --set combinations, plus safe redacted diagnostics & Python API parity.
  G5. Candidate JSON duplicate keys, unknown keys, unsupported version, and partial full-record
      rejection via score/check(score) (API + CLI), plus typed init_vars (bool) and
      reference_structures (str atom_mask, bool coordinates) rejection BEFORE NumPy cast across
      inline config, .json, and .npz, preserving legal bool/numeric masks & numeric arrays.
  G6. Snapshot parent_history interior (provably non-best, non-final) commit eval_terms &
      distogram_refs contradiction (with re-signed snapshot/manifest) and typed opt_step
      commit_seq/source_step mismatch rejected by both check(resume) and resume (source parent
      unchanged, destination not created), while missing post-k source records do not block
      legal prefix-only resume from snapshot k.
  G7. Deterministic on_commit write_opt_step OSError / KeyboardInterrupt fault injection
      (staging index rollback -> honest FAILED/INTERRUPTED on healthy disk, honest unconfirmed
      failure on persistent disk IO failure, never fake COMPLETED), explicit injected adapter
      precision policy mismatch across check/run/score/resume, and safe stop/control reason
      allowlist alignment.

CPU-only deterministic adapters reused from tests/m4_fixtures with zero edits to production
code, core/*, results.py, or M3 math.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest

from hallucination_lab import api, config as hl_config, storage as hl_storage
from hallucination_lab.contracts import (
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    PrecisionPolicy,
    Request,
    RequestStatus,
    RunStatus,
    SCHEMA_VERSION,
    diagnostic_to_dict,
    sha256_canonical_json,
)
from hallucination_lab.core.alphabet import AF3_ALPHABET_DIGEST
from tests.m4_fixtures.adapter import ContractCpuAdapter, LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import (
    assert_diagnostic_redacted,
    make_compact_single_state_config,
    snapshot_tree_hashes,
    write_toml_config,
)

SOURCE_DIR = Path(__file__).resolve().parents[2]
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"


# ---------------------------------------------------------------------------
# Subprocess, manifest, and snapshot helpers (bound to active imported package)
# ---------------------------------------------------------------------------


def _cpu_subprocess_env(*, extra_pythonpath: list[Path] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    active_pkg_parent = str(Path(hl_config.__file__).resolve().parents[1])
    source_root = str(SOURCE_DIR)
    parts: list[str] = [active_pkg_parent, source_root]
    if extra_pythonpath:
        parts.extend(str(p) for p in extra_pythonpath)
    existing_pp = env.get("PYTHONPATH", "")
    if existing_pp:
        parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "6"
    env["OPENBLAS_NUM_THREADS"] = "6"
    env["MKL_NUM_THREADS"] = "6"
    env["NUMEXPR_NUM_THREADS"] = "6"
    return env


def _run_real_cli(
    args: list[str],
    *,
    extra_pythonpath: list[Path] | None = None,
    timeout: float = 90.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-m", "hallucination_lab", *args],
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(extra_pythonpath=extra_pythonpath),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _run_worker_cli(
    args: list[str],
    *,
    adapter_spec: Mapping[str, Any],
    extra_pythonpath: list[Path] | None = None,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "tests.m4_fixtures.cli_worker",
            "--adapter-spec",
            json.dumps(dict(adapter_spec)),
            "--",
            *args,
        ],
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(extra_pythonpath=extra_pythonpath),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _spawn_worker_cli(
    args: list[str],
    *,
    adapter_spec: Mapping[str, Any],
    on_run_started_ready: Path | None = None,
    on_run_started_release: Path | None = None,
    extra_pythonpath: list[Path] | None = None,
) -> subprocess.Popen[str]:
    worker_flags: list[str] = ["--adapter-spec", json.dumps(dict(adapter_spec))]
    if on_run_started_ready is not None:
        worker_flags.extend(["--on-run-started-ready", str(on_run_started_ready)])
    if on_run_started_release is not None:
        worker_flags.extend(["--on-run-started-release", str(on_run_started_release)])
    return subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-m",
            "tests.m4_fixtures.cli_worker",
            *worker_flags,
            "--",
            *args,
        ],
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(extra_pythonpath=extra_pythonpath),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_file(path: Path, *, proc: subprocess.Popen[str], timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            return
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5.0)
            raise AssertionError(
                f"Worker exited prematurely (rc={proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        time.sleep(0.03)
    raise AssertionError(f"Timed out waiting for ready file {path}")


def _parse_single_json(raw: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            parsed = json.loads(ln)
            if isinstance(parsed, dict) and "operation" in parsed and "request_status" in parsed:
                return parsed
    raise AssertionError(f"Expected single JSON receipt in output, got:\n{raw!r}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_manifest(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / ptr["manifest_relpath"]).read_text(encoding="utf-8"))
    return ptr, man


def _resign_manifest(run_dir: Path, manifest: Mapping[str, Any], *, revision: int | None = None) -> None:
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    rev = int(ptr["revision"] if revision is None else revision)
    rel = str(ptr["manifest_relpath"]) if revision is None else f"revisions/manifest_r{rev:06d}.json"
    man_copy = copy.deepcopy(dict(manifest))
    man_copy["revision"] = rev
    raw = (json.dumps(man_copy, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (run_dir / rel).write_bytes(raw)
    ptr_new = dict(ptr)
    ptr_new["revision"] = rev
    ptr_new["run_status"] = man_copy["run_status"]
    ptr_new["manifest_relpath"] = rel
    ptr_new["manifest_sha256"] = _sha256_bytes(raw)
    (run_dir / "current.json").write_bytes((json.dumps(ptr_new, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _resign_snapshot_and_manifest(run_dir: Path, snap_id: str) -> None:
    """Recompute snapshot.json file_hashes & integrity_digest, then re-sign parent manifest."""
    ptr, man = _load_manifest(run_dir)
    snap_entries = man["artifacts"]["snapshots"]
    snap_entry = next(s for s in snap_entries if s["snapshot_id"] == snap_id)
    snap_rel = str(snap_entry["manifest_relpath"])
    snap_path = run_dir / snap_rel
    snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))

    # Rehash every file listed in snapshot file_hashes
    new_hashes: dict[str, str] = {}
    for rel in sorted(snap_doc["file_hashes"].keys()):
        new_hashes[rel] = _sha256_bytes((run_dir / rel).read_bytes())
    snap_doc["file_hashes"] = new_hashes

    # Recompute integrity_digest identically to storage.py using canonical JSON digest
    digest_body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    new_integrity = sha256_canonical_json(digest_body)
    snap_doc["integrity_digest"] = new_integrity
    snap_raw = (json.dumps(snap_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    snap_path.write_bytes(snap_raw)
    snap_sha = _sha256_bytes(snap_raw)
    snap_entry["manifest_sha256"] = snap_sha
    snap_entry["integrity_digest"] = new_integrity
    _resign_manifest(run_dir, man)


def _assert_all_five_reject_integrity(run_dir: Path, tmp_path: Path, label: str) -> None:
    """Verify status, check(stop), stop, check(export), and export ALL reject INTEGRITY without mutations."""
    before = snapshot_tree_hashes(run_dir)
    out_exp = tmp_path / f"exp_reject_{label}"

    for op_name, fn in (
        ("status", lambda: api.status(Request(operation="status", inputs={"run_dir": str(run_dir)}))),
        (
            "check(stop)",
            lambda: api.check(Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(run_dir)})),
        ),
        ("stop", lambda: api.stop(Request(operation="stop", inputs={"run_dir": str(run_dir)}))),
        (
            "check(export)",
            lambda: api.check(
                Request(operation="check", inputs={"target_operation": "export", "run_dir": str(run_dir)})
            ),
        ),
        (
            "export",
            lambda: api.export(
                Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(out_exp)})
            ),
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            fn()
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY, (
            f"[{label}] {op_name} expected INTEGRITY, got {ei.value.diagnostic}"
        )

    assert not out_exp.exists(), f"[{label}] rejected export created destination dir {out_exp}"
    assert snapshot_tree_hashes(run_dir) == before, f"[{label}] source run_dir mutated during rejected reads"


def _spawn_barrier_run(
    tmp_path: Path,
    *,
    tag: str,
    cfg: Mapping[str, Any],
    pause_on_eager_call: int | None = None,
    use_on_run_started_barrier: bool = False,
    control_op: str,
    loss_ref: str = PURE_HARD_LOSS_REF,
    opt_ref: str | None = None,
    extra_pythonpath: list[Path] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Run cli_worker with deterministic barrier, issue real control_op, release, and return (run_dir, receipt)."""
    cfg_path = write_toml_config(tmp_path / f"{tag}.toml", cfg)
    run_dir = tmp_path / f"run_{tag}"
    ready = tmp_path / f"{tag}.ready"
    release = tmp_path / f"{tag}.release"

    adapter_spec: dict[str, Any] = {
        "adapter_shape": "loaded_params",
        "precision_preset": "fp32_verification",
    }
    if pause_on_eager_call is not None:
        adapter_spec["pause_on_eager_call"] = pause_on_eager_call
        adapter_spec["ready_file"] = str(ready)
        adapter_spec["release_file"] = str(release)

    cli_args = [
        "run",
        "--config",
        str(cfg_path),
        "--output",
        str(run_dir),
        "--loss-impl",
        loss_ref,
    ]
    if opt_ref is not None:
        cli_args.extend(["--optimizer-impl", opt_ref])

    proc = _spawn_worker_cli(
        cli_args,
        adapter_spec=adapter_spec,
        on_run_started_ready=ready if use_on_run_started_barrier else None,
        on_run_started_release=release if use_on_run_started_barrier else None,
        extra_pythonpath=extra_pythonpath,
    )
    try:
        _wait_for_file(ready, proc=proc)
        if control_op == "stop":
            ctrl_rec = api.stop(Request(operation="stop", inputs={"run_dir": str(run_dir)}))
            assert ctrl_rec.request_status in (RequestStatus.ACCEPTED, RequestStatus.DONE)
        elif control_op == "checkpoint":
            ctrl_rec = api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(run_dir)}))
            assert ctrl_rec.request_status in (RequestStatus.ACCEPTED, RequestStatus.DONE)
        elif control_op == "checkpoint_and_stop":
            cp_rec = api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(run_dir)}))
            assert cp_rec.request_status in (RequestStatus.ACCEPTED, RequestStatus.DONE)
            st_rec = api.stop(Request(operation="stop", inputs={"run_dir": str(run_dir)}))
            assert st_rec.request_status in (RequestStatus.ACCEPTED, RequestStatus.DONE)
        else:
            raise ValueError(f"Unsupported control_op: {control_op}")
        release.write_text("go\n", encoding="utf-8")
        out, err = proc.communicate(timeout=120.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10.0)

    assert proc.returncode == 0, f"[{tag}] worker failed rc={proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    return run_dir, _parse_single_json(out)


# ===========================================================================
# GROUP 1: Completion Budget N, Typed Role Fields, Terminal stop Parity,
#          resolved_config.effective vs config_digest, Mandatory Static Index
# ===========================================================================


def test_v8_g1_completion_budget_typed_roles_and_static_index_parity(tmp_path: Path) -> None:
    """Consistent INTEGRITY across status/check(stop)/stop/check(export)/export + legal boundaries."""
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    # 1. Build real compact positive-control runs:
    #   (a) Normal COMPLETED run (N=2)
    cfg_n2 = make_compact_single_state_config(total_steps=2, learning_rate=3.0, root_seed=19)
    run_n2 = tmp_path / "run_n2"
    rec_n2 = api.run(
        Request(operation="run", inputs={"output_dir": str(run_n2)}, config=cfg_n2),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_n2.run_status == RunStatus.COMPLETED
    assert rec_n2.payload["num_commits"] == 3
    assert rec_n2.payload["num_opt_steps"] == 2

    #   (b) Legal N=0 COMPLETED run (constant total_steps=0)
    cfg_n0 = make_compact_single_state_config(total_steps=2, root_seed=23)
    cfg_n0["schedule"] = {
        "kind": "constant",
        "total_steps": 0,
        "mode": "hard",
        "alpha": 1.0,
        "temperature": 1.0,
        "soft_weight": 0.0,
        "hard_weight": 1.0,
        "atomic_feature_mode": "dynamic_argmax",
        "recycle_count": 0,
    }
    run_n0 = tmp_path / "run_n0"
    rec_n0 = api.run(
        Request(operation="run", inputs={"output_dir": str(run_n0)}, config=cfg_n0),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_n0.run_status == RunStatus.COMPLETED
    assert rec_n0.payload["num_commits"] == 1
    assert rec_n0.payload["num_opt_steps"] == 0

    #   (c) Legal k=1 < N=3 STOPPED prefix run via deterministic barrier + real stop request
    cfg_n3 = make_compact_single_state_config(total_steps=3, learning_rate=3.0, root_seed=29)
    run_stopped_k1, rec_stop_k1 = _spawn_barrier_run(
        tmp_path,
        tag="stopped_k1_of_3",
        cfg=cfg_n3,
        pause_on_eager_call=2,
        control_op="stop",
    )
    assert rec_stop_k1["run_status"] == RunStatus.STOPPED.value
    assert rec_stop_k1["payload"]["num_commits"] == 2
    assert rec_stop_k1["payload"]["num_opt_steps"] == 1
    assert rec_stop_k1["payload"]["exportable"] is True

    #   (d) Legal 0-commit STOPPED run (stop submitted during on_run_started before commit 0)
    run_stopped_0, rec_stop_0 = _spawn_barrier_run(
        tmp_path,
        tag="stopped_zero_commit",
        cfg=cfg_n2,
        use_on_run_started_barrier=True,
        control_op="checkpoint_and_stop",
    )
    assert rec_stop_0["run_status"] == RunStatus.STOPPED.value
    assert rec_stop_0["payload"]["num_commits"] == 0
    assert rec_stop_0["payload"]["num_opt_steps"] == 0
    assert rec_stop_0["payload"]["exportable"] is False

    #   (e) Legal FAILED run via deterministic NaN injection on step 1
    run_failed = tmp_path / "run_failed"
    with pytest.raises(HallucinationLabError):
        api.run(
            Request(operation="run", inputs={"output_dir": str(run_failed)}, config=cfg_n2),
            extensions=exts,
            adapter=ContractCpuAdapter(inject_nan_on_call=2),
        )
    st_failed = api.status(Request(operation="status", inputs={"run_dir": str(run_failed)}))
    assert st_failed.run_status == RunStatus.FAILED
    assert st_failed.payload["exportable"] is False

    # 2. Verify ALL positive boundary states behave legally across status/check(stop)/stop/check(export)/export
    for pos_label, pos_dir in (("n2", run_n2), ("n0", run_n0), ("stopped_k1", run_stopped_k1)):
        before = snapshot_tree_hashes(pos_dir)
        assert api.status(Request(operation="status", inputs={"run_dir": str(pos_dir)})).request_status == RequestStatus.DONE
        assert (
            api.check(Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(pos_dir)})).request_status
            == RequestStatus.DONE
        )
        assert api.stop(Request(operation="stop", inputs={"run_dir": str(pos_dir)})).request_status == RequestStatus.DONE
        assert (
            api.check(Request(operation="check", inputs={"target_operation": "export", "run_dir": str(pos_dir)})).request_status
            == RequestStatus.DONE
        )
        exp_out = tmp_path / f"exp_ok_{pos_label}"
        assert (
            api.export(Request(operation="export", inputs={"run_dir": str(pos_dir), "output_dir": str(exp_out)})).request_status
            == RequestStatus.DONE
        )
        assert (exp_out / "summary.json").is_file()
        assert snapshot_tree_hashes(pos_dir) == before

    for non_exp_label, non_exp_dir, exp_status in (
        ("stopped_0", run_stopped_0, RunStatus.STOPPED),
        ("failed", run_failed, RunStatus.FAILED),
    ):
        st_r = api.status(Request(operation="status", inputs={"run_dir": str(non_exp_dir)}))
        assert st_r.run_status == exp_status
        assert (
            api.check(Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(non_exp_dir)})).request_status
            == RequestStatus.DONE
        )
        assert api.stop(Request(operation="stop", inputs={"run_dir": str(non_exp_dir)})).request_status == RequestStatus.DONE
        for fn in (
            lambda d=non_exp_dir: api.check(
                Request(operation="check", inputs={"target_operation": "export", "run_dir": str(d)})
            ),
            lambda d=non_exp_dir, lb=non_exp_label: api.export(
                Request(operation="export", inputs={"run_dir": str(d), "output_dir": str(tmp_path / f"exp_no_{lb}")})
            ),
        ):
            with pytest.raises(HallucinationLabError) as ei:
                fn()
            assert ei.value.diagnostic.code == ErrorCode.CONTRACT

    # 3. Negative 1a: Forged COMPLETED from legitimate k=1 < N=3 STOPPED run -> all 5 ops reject INTEGRITY
    d_forged_completed = tmp_path / "neg_forged_completed_k1_of_3"
    shutil.copytree(run_stopped_k1, d_forged_completed)
    _, m_fc = _load_manifest(d_forged_completed)
    m_fc["run_status"] = RunStatus.COMPLETED.value
    m_fc["stopped_early"] = False
    m_fc["stop_reason"] = None
    m_fc["final_result"]["valid_scope"] = "completed"
    m_fc["best_result"]["valid_scope"] = "completed"
    _resign_manifest(d_forged_completed, m_fc)
    _assert_all_five_reject_integrity(d_forged_completed, tmp_path, "forged_completed_k1_of_3")

    # CLI parity on forged COMPLETED
    cli_st = _run_real_cli(["status", "--run-dir", str(d_forged_completed)])
    assert cli_st.returncode == 4
    assert _parse_single_json(cli_st.stderr)["error"]["code"] == "INTEGRITY"

    # 4. Negative 1b-i: Single role source_step changed 0 -> False (typed bool != int) on N=0 COMPLETED run
    d_bool_step = tmp_path / "neg_bool_source_step"
    shutil.copytree(run_n0, d_bool_step)
    _, m_bs = _load_manifest(d_bool_step)
    assert m_bs["final_result"]["candidate_eval"]["source_step"] == 0
    m_bs["final_result"]["candidate_eval"]["source_step"] = False
    _resign_manifest(d_bool_step, m_bs)
    _assert_all_five_reject_integrity(d_bool_step, tmp_path, "bool_source_step")

    # 5. Negative 1b-ii: Tampered single role eval_score -> BOTH stop AND check(stop) + status/export reject INTEGRITY
    for role_key in ("final_result", "best_result"):
        d_score = tmp_path / f"neg_tampered_{role_key}_score"
        shutil.copytree(run_n2, d_score)
        _, m_sc = _load_manifest(d_score)
        m_sc[role_key]["candidate_eval"]["eval_score"] = float(m_sc[role_key]["candidate_eval"]["eval_score"]) + 7.5
        _resign_manifest(d_score, m_sc)
        _assert_all_five_reject_integrity(d_score, tmp_path, f"tampered_{role_key}_score")

    # 6. Negative 1c: resolved_config.json effective tampered while config_digest kept stale -> all 5 reject INTEGRITY
    d_cfg_tamper = tmp_path / "neg_resolved_effective_mismatch"
    shutil.copytree(run_n2, d_cfg_tamper)
    rc_path = d_cfg_tamper / "config" / "resolved_config.json"
    rc_doc = json.loads(rc_path.read_text(encoding="utf-8"))
    rc_doc["effective"]["run"]["root_seed"] = int(rc_doc["effective"]["run"]["root_seed"]) + 100
    rc_raw = (json.dumps(rc_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    rc_path.write_bytes(rc_raw)
    _, m_rc = _load_manifest(d_cfg_tamper)
    m_rc["artifacts"]["static_files"]["config/resolved_config.json"] = _sha256_bytes(rc_raw)
    _resign_manifest(d_cfg_tamper, m_rc)
    _assert_all_five_reject_integrity(d_cfg_tamper, tmp_path, "resolved_effective_mismatch")

    # 7. Negative 1d: problem_spec.json / schedule_spec.json removed from BOTH disk AND static_files index -> all 5 reject INTEGRITY
    for missing_rel in ("config/problem_spec.json", "config/schedule_spec.json"):
        tag = missing_rel.split("/")[-1].replace(".json", "")
        d_miss = tmp_path / f"neg_missing_index_{tag}"
        shutil.copytree(run_n2, d_miss)
        (d_miss / missing_rel).unlink()
        _, m_ms = _load_manifest(d_miss)
        m_ms["artifacts"]["static_files"].pop(missing_rel, None)
        _resign_manifest(d_miss, m_ms)
        _assert_all_five_reject_integrity(d_miss, tmp_path, f"missing_static_index_{tag}")

    # 8. B7 stop/control allowlist preservation on real 0-commit STOPPED run
    st_stop0 = api.status(Request(operation="status", inputs={"run_dir": str(run_stopped_0)}))
    assert st_stop0.payload["stop_reason"] == "stop_requested_before_first_commit"
    ctrl_reasons = [r.get("reason") for r in st_stop0.payload.get("control_requests", [])]
    assert "no_confirmed_commit_before_stop" in ctrl_reasons


# ===========================================================================
# GROUP 2: Default Omitted schedule.kind (Isolated LR), Built-in opt_params
#          Dict vs Phase ParamCurve, All-Zero 3 Presets, Compensating Positives
# ===========================================================================


def test_v8_g2_schedule_defaults_opt_params_presets_and_precision_preflight(tmp_path: Path) -> None:
    """Omitted schedule.kind LR equivalence, scalar opt_params, 3 presets != 0, and positive controls."""
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    dummy_weights = tmp_path / "dummy_af3_v8_g2.bin"
    dummy_weights.write_bytes(b"placeholder")

    import builtins as _builtins

    _target_w = dummy_weights.resolve()
    _orig_open = _builtins.open
    _orig_path_open = Path.open

    class _NoReadWeightsHandle:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __enter__(self) -> Any:
            self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

        def close(self) -> None:
            self._inner.close()

        def read(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Weight contents must not be read during preflight CONFIG rejection")

        read1 = readinto = readline = readlines = __iter__ = read

    def _guard_weights_no_read(mp: pytest.MonkeyPatch) -> None:
        def _g_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            h = _orig_open(file, *args, **kwargs)
            try:
                if isinstance(file, (str, os.PathLike)) and Path(os.fspath(file)).resolve() == _target_w:
                    return _NoReadWeightsHandle(h)
            except OSError:
                pass
            return h

        def _g_path_open(self_p: Path, *args: Any, **kwargs: Any) -> Any:
            h = _orig_path_open(self_p, *args, **kwargs)
            try:
                if self_p.resolve() == _target_w:
                    return _NoReadWeightsHandle(h)
            except OSError:
                pass
            return h

        mp.setattr(_builtins, "open", _g_open)
        mp.setattr(Path, "open", _g_path_open)

    def _base_cfg(
        *,
        param_dtype: str,
        opt_id: str,
        opt_params: Mapping[str, Any],
        omit_kind: bool = False,
        phase_lr: Any = None,
        phase_step_scale: Any = None,
        weights_path: str | None = str(dummy_weights),
    ) -> dict[str, Any]:
        cfg = make_compact_single_state_config(
            total_steps=2,
            precision_preset="fp32_verification",
            optimizer_id=opt_id,
            optimizer_params=dict(opt_params),
            weights_path=weights_path,
        )
        cfg["precision"]["param_dtype"] = param_dtype
        for ph in cfg["schedule"]["phases"]:
            if phase_lr is None:
                ph.pop("learning_rate", None)
            else:
                ph["learning_rate"] = phase_lr
            if phase_step_scale is not None:
                ph["step_scale"] = phase_step_scale
        if omit_kind:
            cfg["schedule"].pop("kind", None)
        return cfg

    # 1. Isolated omitted schedule.kind == explicit kind="phased" LR preflight (NEVER masked by Adam default b2)
    #   (a) Built-in SGD float32 active lr=1e40
    sgd_explicit = _base_cfg(param_dtype="float32", opt_id="hallucination_lab.sgd", opt_params={"learning_rate": 1e40}, omit_kind=False)
    sgd_omitted = _base_cfg(param_dtype="float32", opt_id="hallucination_lab.sgd", opt_params={"learning_rate": 1e40}, omit_kind=True)
    #   (b) Built-in Adam bfloat16 with ALREADY-VALID b1=0.9, b2=0.99 and overflowing active lr=float32.max
    adam_explicit = _base_cfg(
        param_dtype="bfloat16",
        opt_id="hallucination_lab.adam",
        opt_params={"b1": 0.9, "b2": 0.99, "learning_rate": float(np.finfo(np.float32).max)},
        omit_kind=False,
    )
    adam_omitted = _base_cfg(
        param_dtype="bfloat16",
        opt_id="hallucination_lab.adam",
        opt_params={"b1": 0.9, "b2": 0.99, "learning_rate": float(np.finfo(np.float32).max)},
        omit_kind=True,
    )

    for label, cfg_exp, cfg_om in (
        ("sgd_fp32_lr", sgd_explicit, sgd_omitted),
        ("adam_bf16_valid_betas_lr", adam_explicit, adam_omitted),
    ):
        fields: list[str] = []
        for variant, cfg_v in (("explicit", cfg_exp), ("omitted", cfg_om)):
            with pytest.raises(HallucinationLabError) as ei_res:
                hl_config.resolve_config(config=cfg_v, operation="run")
            assert ei_res.value.diagnostic.code == ErrorCode.CONFIG
            assert ei_res.value.diagnostic.phase == "config.merged"
            assert ei_res.value.diagnostic.field == "optimizer.params.learning_rate", (
                f"[{label}/{variant}] expected optimizer.params.learning_rate, got {ei_res.value.diagnostic}"
            )
            fields.append(str(ei_res.value.diagnostic.field))

            # Public API check(run) with default AF3 + readable dummy weights (zero weight-content reads) + run
            out_bad = tmp_path / f"run_bad_{label}_{variant}"
            with pytest.MonkeyPatch.context() as mp_w:
                _guard_weights_no_read(mp_w)
                with pytest.raises(HallucinationLabError) as ei_chk:
                    api.check(
                        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_v),
                        extensions=exts,
                    )
            assert ei_chk.value.diagnostic.code == ErrorCode.CONFIG
            assert ei_chk.value.diagnostic.phase == "config.merged"
            assert ei_chk.value.diagnostic.field == "optimizer.params.learning_rate"

            with pytest.raises(HallucinationLabError) as ei_run:
                api.run(
                    Request(operation="run", inputs={"output_dir": str(out_bad)}, config=cfg_v),
                    extensions=exts,
                    adapter=LoadedParamsShapedCpuAdapter(),
                )
            assert ei_run.value.diagnostic.code == ErrorCode.CONFIG
            assert ei_run.value.diagnostic.field == "optimizer.params.learning_rate"
            assert not out_bad.exists()

            # CLI check run parity
            toml_p = write_toml_config(tmp_path / f"cfg_{label}_{variant}.toml", cfg_v)
            cli_r = _run_real_cli(["check", "--operation", "run", "--config", str(toml_p), "--loss-impl", PURE_HARD_LOSS_REF])
            assert cli_r.returncode == 2
            err_doc = _parse_single_json(cli_r.stderr)["error"]
            assert err_doc["code"] == "CONFIG"
            assert err_doc["field"] == "optimizer.params.learning_rate"
        assert fields == ["optimizer.params.learning_rate", "optimizer.params.learning_rate"]

    # Missing model.weights_path (None) + overflowing LR on default AF3: M1 §5 lexical order picks model.weights_path
    # (never swallowed), while explicit custom adapter ignores weights_path and reports optimizer.params.learning_rate.
    cfg_no_w_lr = _base_cfg(
        param_dtype="float32",
        opt_id="hallucination_lab.sgd",
        opt_params={"learning_rate": 1e40},
        omit_kind=True,
        weights_path=None,
    )
    with pytest.raises(HallucinationLabError) as ei_nw_api:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_no_w_lr),
            extensions=exts,
        )
    assert ei_nw_api.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_nw_api.value.diagnostic.phase == "config.merged"
    assert ei_nw_api.value.diagnostic.field == "model.weights_path"

    toml_nw_lr = write_toml_config(tmp_path / "cfg_no_weights_lr_lexical.toml", cfg_no_w_lr)
    cli_nw_lr = _run_real_cli(["check", "--operation", "run", "--config", str(toml_nw_lr), "--loss-impl", PURE_HARD_LOSS_REF])
    assert cli_nw_lr.returncode == 2
    err_nw_cli = _parse_single_json(cli_nw_lr.stderr)["error"]
    assert err_nw_cli["code"] == "CONFIG" and err_nw_cli["phase"] == "config.merged"
    assert err_nw_cli["field"] == "model.weights_path"

    with pytest.raises(HallucinationLabError) as ei_nw_custom:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_no_w_lr),
            extensions=exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert ei_nw_custom.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_nw_custom.value.diagnostic.phase == "config.merged"
    assert ei_nw_custom.value.diagnostic.field == "optimizer.params.learning_rate"

    # Valid omitted vs explicit schedule.kind resolve to IDENTICAL effective config & config_digest
    ok_exp = hl_config.resolve_config(
        config=_base_cfg(param_dtype="float32", opt_id="hallucination_lab.sgd", opt_params={"learning_rate": 0.05}, omit_kind=False),
        operation="run",
    )
    ok_om = hl_config.resolve_config(
        config=_base_cfg(param_dtype="float32", opt_id="hallucination_lab.sgd", opt_params={"learning_rate": 0.05}, omit_kind=True),
        operation="run",
    )
    assert ok_om.effective == ok_exp.effective
    assert ok_om.config_digest == ok_exp.config_digest

    # 2. Built-in opt_params learning_rate / lr_scale dict rejected; phase ParamCurve & custom optimizer allowed
    curve_dict = {"start": 0.2, "end": 0.05, "curve": "linear"}
    for opt_id in ("hallucination_lab.adam", "hallucination_lab.sgd"):
        for bad_key in ("learning_rate", "lr_scale"):
            # Phased phase opt_params dict -> CONFIG (with zero weight-content reads)
            cfg_bad_ph = _base_cfg(param_dtype="float32", opt_id=opt_id, opt_params={"learning_rate": 0.05})
            cfg_bad_ph["schedule"]["phases"][0]["opt_params"] = {bad_key: curve_dict}
            with pytest.MonkeyPatch.context() as mp_w:
                _guard_weights_no_read(mp_w)
                with pytest.raises(HallucinationLabError) as ei_p:
                    api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bad_ph), extensions=exts)
            assert ei_p.value.diagnostic.code == ErrorCode.CONFIG
            assert ei_p.value.diagnostic.phase == "config.merged"
            assert ei_p.value.diagnostic.field == "schedule.phases[0].opt_params"

            # Constant schedule opt_params dict -> CONFIG
            cfg_bad_const = _base_cfg(param_dtype="float32", opt_id=opt_id, opt_params={"learning_rate": 0.05})
            cfg_bad_const["schedule"] = {
                "kind": "constant",
                "total_steps": 1,
                "mode": "logits",
                "alpha": 1.0,
                "temperature": 1.0,
                "soft_weight": 0.0,
                "hard_weight": 0.0,
                "atomic_feature_mode": "dynamic_argmax",
                "recycle_count": 0,
                "opt_params": {bad_key: curve_dict},
            }
            toml_bc = write_toml_config(tmp_path / f"bad_const_{opt_id.split('.')[-1]}_{bad_key}.toml", cfg_bad_const)
            cli_bc = _run_real_cli(["check", "--operation", "run", "--config", str(toml_bc), "--loss-impl", PURE_HARD_LOSS_REF])
            assert cli_bc.returncode == 2
            assert _parse_single_json(cli_bc.stderr)["error"]["code"] == "CONFIG"
            assert _parse_single_json(cli_bc.stderr)["error"]["field"] == "schedule.opt_params"

    # Positive: phase.learning_rate and phase.step_scale as ParamCurve dicts pass check & real run
    cfg_curve_ok = _base_cfg(
        param_dtype="float32",
        opt_id="hallucination_lab.sgd",
        opt_params={"learning_rate": 0.05},
        phase_lr={"start": 0.2, "end": 0.05, "curve": "linear"},
        phase_step_scale={"start": 1.0, "end": 0.5, "curve": "linear"},
    )
    cfg_curve_ok["schedule"]["phases"] = [cfg_curve_ok["schedule"]["phases"][0]]
    assert api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_curve_ok),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    ).request_status == RequestStatus.DONE
    rec_curve = api.run(
        Request(operation="run", inputs={"output_dir": str(tmp_path / "run_curve_ok")}, config=cfg_curve_ok),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_curve.run_status == RunStatus.COMPLETED

    # Positive: custom optimizer allows arbitrary dict opt_params
    cfg_custom_opt = _base_cfg(param_dtype="float32", opt_id="user.custom_v8_opt", opt_params={})
    cfg_custom_opt["schedule"]["phases"][0]["opt_params"] = {"learning_rate": curve_dict, "lr_scale": curve_dict}
    hl_config.resolve_config(config=cfg_custom_opt, operation="run")

    # 3. Three presets with all *_iters == 0 rejected early at CONFIG (exit 2, never ValueError/INTERNAL)
    zero_presets = [
        ("colabdesign_3stage", {"kind": "colabdesign_3stage", "soft_iters": 0, "temp_iters": 0, "hard_iters": 0}),
        ("bindcraft2_3stage", {"kind": "bindcraft2_3stage", "logit_iters": 0, "anneal_iters": 0, "hard_iters": 0}),
        (
            "switchcraft_4stage",
            {"kind": "switchcraft_4stage", "warmup_iters": 0, "explore_iters": 0, "anneal_iters": 0, "hard_iters": 0},
        ),
    ]
    for pname, sched_block in zero_presets:
        cfg_zp = make_compact_single_state_config(total_steps=2, weights_path=str(dummy_weights))
        cfg_zp["schedule"] = sched_block
        out_zp = tmp_path / f"run_zero_preset_{pname}"
        with pytest.raises(HallucinationLabError) as ei_zp:
            api.run(
                Request(operation="run", inputs={"output_dir": str(out_zp)}, config=cfg_zp),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
        assert ei_zp.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_zp.value.diagnostic.phase == "config.merged"
        assert ei_zp.value.diagnostic.field == "schedule"
        assert not out_zp.exists()

        toml_zp = write_toml_config(tmp_path / f"zero_preset_{pname}.toml", cfg_zp)
        cli_zp = _run_real_cli(["check", "--operation", "run", "--config", str(toml_zp), "--loss-impl", PURE_HARD_LOSS_REF])
        assert cli_zp.returncode == 2
        err_zp_cli = _parse_single_json(cli_zp.stderr)["error"]
        assert err_zp_cli["code"] == "CONFIG" and err_zp_cli["field"] == "schedule"

    # Legal 0-step constant and phased(phases=[], terminal_spec) pass check & real run -> COMPLETED (N=0)
    cfg_term0 = make_compact_single_state_config(total_steps=2)
    cfg_term0["schedule"] = {
        "kind": "phased",
        "phases": [],
        "terminal_rule": "explicit",
        "terminal_spec": {
            "phase_id": "term_eval",
            "steps": 1,
            "mode": "hard",
            "alpha": 1.0,
            "temperature": 1.0,
            "soft_weight": 0.0,
            "hard_weight": 1.0,
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
        },
    }
    rec_t0 = api.run(
        Request(operation="run", inputs={"output_dir": str(tmp_path / "run_term0_ok")}, config=cfg_term0),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_t0.run_status == RunStatus.COMPLETED
    assert rec_t0.payload["num_commits"] == 1
    assert rec_t0.payload["num_opt_steps"] == 0

    # 4. Compensating product & inactive override positive controls remain valid
    #    Check with precision-matched fixture adapter (bfloat16 on API; fp32_verification on API + real cli_worker)
    for tag, opt_params_pos, phase_lr_pos, phase_scale_pos in (
        (
            "compensating_product",
            {"b1": 0.9, "b2": 0.99, "learning_rate": 1e100},
            None,
            1e-100,
        ),
        (
            "inactive_override",
            {"b1": 0.9, "b2": 0.99, "learning_rate": 1e40},
            0.8,
            None,
        ),
    ):
        cfg_bf16_pos = _base_cfg(
            param_dtype="bfloat16",
            opt_id="hallucination_lab.adam",
            opt_params=opt_params_pos,
            phase_lr=phase_lr_pos,
            phase_step_scale=phase_scale_pos,
        )
        bf16_pol = PrecisionPolicy(**hl_config.resolve_config(config=cfg_bf16_pos, operation="run").effective["precision"])
        assert api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bf16_pos),
            extensions=exts,
            adapter=LoadedParamsShapedCpuAdapter(precision_policy=bf16_pol),
        ).request_status == RequestStatus.DONE

        cfg_fp32_pos = _base_cfg(
            param_dtype="float32",
            opt_id="hallucination_lab.adam",
            opt_params=opt_params_pos,
            phase_lr=phase_lr_pos,
            phase_step_scale=phase_scale_pos,
        )
        assert api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_fp32_pos),
            extensions=exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        ).request_status == RequestStatus.DONE
        toml_pos = write_toml_config(tmp_path / f"pos_{tag}_fp32.toml", cfg_fp32_pos)
        cli_pos = _run_worker_cli(
            ["check", "--operation", "run", "--config", str(toml_pos), "--loss-impl", PURE_HARD_LOSS_REF],
            adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
        )
        assert cli_pos.returncode == 0, f"[{tag}] CLI check run failed: {cli_pos.stderr}"


# ===========================================================================
# GROUP 3: Extension Cross-Process Locatability & Real Subprocess Resume
# ===========================================================================


_EXT_LOSS_CODE = '''
from __future__ import annotations
from typing import Any
from tests.m4_fixtures.extensions import ContractPureHardLoss

def make_loss(**params: Any) -> ContractPureHardLoss:
    return ContractPureHardLoss(
        params=params,
        loss_id="__LOSS_ID__",
        loss_version="1.0.0",
        direction="minimize",
        comparability_scope="__SCOPE__",
    )
'''

_EXT_OPT_CODE = '''
from __future__ import annotations
from typing import Any
from tests.m4_fixtures.extensions import ContractObsMomentumOptimizer

def make_reexp_opt(**params: Any) -> ContractObsMomentumOptimizer:
    return ContractObsMomentumOptimizer(params=params)
'''


def test_v8_g3_extension_locatability_and_real_cross_process_resume(tmp_path: Path) -> None:
    """Ephemeral spec_from_file_location alias non-locatable; reg/ns/reexport/PYTHONPATH cross-process OK."""
    # 0. Zero global heavy-import side effects on fresh subprocess
    probe = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import json, sys; "
                "import hallucination_lab, hallucination_lab.contracts, hallucination_lab.config, "
                "hallucination_lab.api, hallucination_lab.cli; "
                "heavy = sorted(m for m in ('jax','numpy','alphafold3','optax','ml_dtypes') if m in sys.modules); "
                "print(json.dumps(heavy))"
            ),
        ],
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=30.0,
        check=True,
    )
    assert json.loads(probe.stdout.strip()) == [], f"Unexpected heavy imports: {probe.stdout}"

    # 1. Negative: sys.modules ephemeral alias WITH valid ModuleSpec (spec_from_file_location, NOT on sys.path)
    hidden_dir = tmp_path / "not_on_sys_path"
    hidden_dir.mkdir()
    eph_file = hidden_dir / "ephemeral_src.py"
    eph_file.write_text(
        _EXT_LOSS_CODE.replace("__LOSS_ID__", "v8.ephemeral_loss").replace("__SCOPE__", "v8.ephemeral_v1"),
        encoding="utf-8",
    )
    eph_mod_name = "v8_ephemeral_alias_mod_unique"
    spec = importlib.util.spec_from_file_location(eph_mod_name, str(eph_file))
    assert spec is not None and spec.loader is not None
    eph_mod = importlib.util.module_from_spec(spec)
    sys.modules[eph_mod_name] = eph_mod
    try:
        spec.loader.exec_module(eph_mod)
        assert getattr(eph_mod, "__spec__", None) is not None
        assert getattr(eph_mod.__spec__, "loader", None) is not None

        cfg_eph = make_compact_single_state_config(
            total_steps=2,
            loss_id="v8.ephemeral_loss",
            loss_scope="v8.ephemeral_v1",
            root_seed=31,
        )
        eph_exts = ExtensionBindings(opt_loss=ExtensionRef(f"{eph_mod_name}:make_loss"))

        # (a) Public check(run) MUST report resumable=False and cross_process_locatable=False
        chk_eph_run = api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_eph),
            extensions=eph_exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        )
        assert chk_eph_run.request_status == RequestStatus.DONE
        assert chk_eph_run.payload["resumable"] is False, (
            f"Ephemeral sys.modules alias with valid ModuleSpec falsely marked resumable=True in check(run): {chk_eph_run.payload}"
        )
        assert len(chk_eph_run.payload.get("non_resumable_reasons", [])) >= 1
        assert chk_eph_run.payload["extensions"]["opt_loss"]["cross_process_locatable"] is False
        assert chk_eph_run.payload["extensions"]["opt_loss"]["locator"] is None

        # (b) Active-period checkpoint MUST raise CONTRACT (caught so local in-process run STILL completes cleanly)
        run_eph = tmp_path / "run_ephemeral"
        cp_state: dict[str, Any] = {"called": False, "error": None}

        def _cp_expect_contract(_rid: str, rdir: Path) -> None:
            if not cp_state["called"]:
                cp_state["called"] = True
                try:
                    api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))
                except HallucinationLabError as exc:
                    cp_state["error"] = exc

        rec_eph = api.run(
            Request(operation="run", inputs={"output_dir": str(run_eph)}, config=cfg_eph),
            extensions=eph_exts,
            adapter=LoadedParamsShapedCpuAdapter(),
            on_run_started=_cp_expect_contract,
        )
        assert rec_eph.run_status == RunStatus.COMPLETED
        assert cp_state["called"] is True
        assert cp_state["error"] is not None, "Expected active-period checkpoint on ephemeral alias to fail with CONTRACT"
        assert cp_state["error"].diagnostic.code == ErrorCode.CONTRACT

        # (c) Public status confirms resumable=False, non-empty reasons, and zero confirmed snapshots
        st_eph = api.status(Request(operation="status", inputs={"run_dir": str(run_eph)}))
        assert st_eph.payload["resumable"] is False
        assert len(st_eph.payload.get("non_resumable_reasons", [])) >= 1
        assert len(st_eph.payload.get("snapshots", [])) == 0
    finally:
        sys.modules.pop(eph_mod_name, None)

    # (d) Independent fresh-subprocess import probe proves ephemeral alias cannot be imported across processes
    imp_probe = subprocess.run(
        [sys.executable, "-B", "-c", f"import importlib; importlib.import_module({eph_mod_name!r})"],
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert imp_probe.returncode != 0 and "ModuleNotFoundError" in imp_probe.stderr

    # 2. Positives: Real cross-process check(resume) + resume via external PYTHONPATH covering:
    #    - Run A: PEP 420 implicit namespace package (loss) + re-exported symbol (optimizer)
    #    - Run B: Regular local package (__init__.py) via explicit PYTHONPATH (loss)
    ext_root = tmp_path / "ext_pythonpath_root"

    # (a) PEP 420 implicit namespace package (NO __init__.py anywhere!)
    ns_dir = ext_root / "v8_ns_pkg" / "sub"
    ns_dir.mkdir(parents=True)
    (ns_dir / "ns_loss.py").write_text(
        _EXT_LOSS_CODE.replace("__LOSS_ID__", "v8.ns_loss").replace("__SCOPE__", "v8.ns_v1"),
        encoding="utf-8",
    )

    # (b) Re-exported symbol (defined in _impl.py, imported & re-exported in __init__.py)
    reexp_dir = ext_root / "v8_reexp_pkg"
    reexp_dir.mkdir(parents=True)
    (reexp_dir / "_impl.py").write_text(_EXT_OPT_CODE, encoding="utf-8")
    (reexp_dir / "__init__.py").write_text("from ._impl import make_reexp_opt\n__all__ = ['make_reexp_opt']\n", encoding="utf-8")

    # (c) Regular local package (__init__.py + submodule) on explicit PYTHONPATH
    reg_dir = ext_root / "v8_reg_pkg"
    reg_dir.mkdir(parents=True)
    (reg_dir / "__init__.py").write_text("", encoding="utf-8")
    (reg_dir / "reg_loss.py").write_text(
        _EXT_LOSS_CODE.replace("__LOSS_ID__", "v8.reg_loss").replace("__SCOPE__", "v8.reg_v1"),
        encoding="utf-8",
    )

    # Run A: Namespace loss + re-exported optimizer -> checkpoint at k=1 -> fresh subprocess check(resume) + resume
    cfg_ns_reexp = make_compact_single_state_config(
        total_steps=2,
        eval_rng_policy="per_step",
        loss_id="v8.ns_loss",
        loss_scope="v8.ns_v1",
        optimizer_id="m4_fixture.obs_momentum",
        optimizer_params={"learning_rate": 0.8, "beta": 0.2},
        optimizer_state_version=1,
        optimizer_restore_compatibility="m4_fixture.obs_momentum:v1",
        root_seed=37,
    )
    parent_a, rec_pa = _spawn_barrier_run(
        tmp_path,
        tag="parent_ns_reexp",
        cfg=cfg_ns_reexp,
        pause_on_eager_call=2,
        control_op="checkpoint",
        loss_ref="v8_ns_pkg.sub.ns_loss:make_loss",
        opt_ref="v8_reexp_pkg:make_reexp_opt",
        extra_pythonpath=[ext_root],
    )
    assert rec_pa["run_status"] == RunStatus.COMPLETED.value
    st_pa = api.status(Request(operation="status", inputs={"run_dir": str(parent_a)}))
    assert st_pa.payload["resumable"] is True
    assert [s["snapshot_id"] for s in st_pa.payload["snapshots"]] == ["snap_000001"]

    parent_a_before = snapshot_tree_hashes(parent_a)
    chk_a = _run_worker_cli(
        [
            "check",
            "--operation",
            "resume",
            "--run-dir",
            str(parent_a),
            "--snapshot-id",
            "snap_000001",
            "--loss-impl",
            "v8_ns_pkg.sub.ns_loss:make_loss",
            "--optimizer-impl",
            "v8_reexp_pkg:make_reexp_opt",
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
        extra_pythonpath=[ext_root],
    )
    assert chk_a.returncode == 0, f"NS+reexport check(resume) failed: {chk_a.stderr}"
    chk_a_doc = _parse_single_json(chk_a.stdout)
    assert chk_a_doc["payload"]["resumable"] is True
    assert chk_a_doc["payload"]["extensions"]["opt_loss"]["cross_process_locatable"] is True
    assert chk_a_doc["payload"]["extensions"]["opt_loss"]["locator"] == "v8_ns_pkg.sub.ns_loss:make_loss"
    assert chk_a_doc["payload"]["extensions"]["optimizer"]["cross_process_locatable"] is True
    assert chk_a_doc["payload"]["extensions"]["optimizer"]["locator"] == "v8_reexp_pkg:make_reexp_opt"

    child_a = tmp_path / "resumed_ns_reexp"
    res_a = _run_worker_cli(
        [
            "resume",
            "--run-dir",
            str(parent_a),
            "--snapshot-id",
            "snap_000001",
            "--output",
            str(child_a),
            "--loss-impl",
            "v8_ns_pkg.sub.ns_loss:make_loss",
            "--optimizer-impl",
            "v8_reexp_pkg:make_reexp_opt",
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
        extra_pythonpath=[ext_root],
    )
    assert res_a.returncode == 0, f"NS+reexport resume failed: {res_a.stderr}"
    rec_ca = _parse_single_json(res_a.stdout)
    assert rec_ca["run_status"] == RunStatus.COMPLETED.value
    assert rec_ca["payload"]["num_commits"] == 3
    assert snapshot_tree_hashes(parent_a) == parent_a_before

    # Run B: Regular package on explicit PYTHONPATH -> checkpoint at k=1 -> fresh subprocess check(resume) + resume
    cfg_reg = make_compact_single_state_config(
        total_steps=2,
        eval_rng_policy="per_step",
        loss_id="v8.reg_loss",
        loss_scope="v8.reg_v1",
        root_seed=41,
    )
    parent_b, rec_pb = _spawn_barrier_run(
        tmp_path,
        tag="parent_reg_pythonpath",
        cfg=cfg_reg,
        pause_on_eager_call=2,
        control_op="checkpoint",
        loss_ref="v8_reg_pkg.reg_loss:make_loss",
        extra_pythonpath=[ext_root],
    )
    assert rec_pb["run_status"] == RunStatus.COMPLETED.value
    st_pb = api.status(Request(operation="status", inputs={"run_dir": str(parent_b)}))
    assert st_pb.payload["resumable"] is True
    assert [s["snapshot_id"] for s in st_pb.payload["snapshots"]] == ["snap_000001"]

    parent_b_before = snapshot_tree_hashes(parent_b)
    chk_b = _run_worker_cli(
        [
            "check",
            "--operation",
            "resume",
            "--run-dir",
            str(parent_b),
            "--snapshot-id",
            "snap_000001",
            "--loss-impl",
            "v8_reg_pkg.reg_loss:make_loss",
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
        extra_pythonpath=[ext_root],
    )
    assert chk_b.returncode == 0, f"Regular PYTHONPATH check(resume) failed: {chk_b.stderr}"
    chk_b_doc = _parse_single_json(chk_b.stdout)
    assert chk_b_doc["payload"]["resumable"] is True
    assert chk_b_doc["payload"]["extensions"]["opt_loss"]["cross_process_locatable"] is True
    assert chk_b_doc["payload"]["extensions"]["opt_loss"]["locator"] == "v8_reg_pkg.reg_loss:make_loss"

    child_b = tmp_path / "resumed_reg_pythonpath"
    res_b = _run_worker_cli(
        [
            "resume",
            "--run-dir",
            str(parent_b),
            "--snapshot-id",
            "snap_000001",
            "--output",
            str(child_b),
            "--loss-impl",
            "v8_reg_pkg.reg_loss:make_loss",
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
        extra_pythonpath=[ext_root],
    )
    assert res_b.returncode == 0, f"Regular PYTHONPATH resume failed: {res_b.stderr}"
    assert _parse_single_json(res_b.stdout)["run_status"] == RunStatus.COMPLETED.value
    assert snapshot_tree_hashes(parent_b) == parent_b_before


# ===========================================================================
# GROUP 4: Order-Independent Stage 1 CLI USAGE Aggregation & API Parity
# ===========================================================================


def test_v8_g4_cli_usage_permutation_invariance_and_api_parity(tmp_path: Path) -> None:
    """Permuting multiple Stage 1 CLI USAGE errors returns identical lexicographic field & safe summary."""
    secret_a = "/secret/token/V8_CLI_A_7711"
    secret_b = "/secret/token/V8_CLI_B_8822"
    secret_flag = "--v8-secret-unknown-flag-9933"

    permutation_groups: list[tuple[str, str, list[list[str]]]] = [
        (
            "dup_config_and_dup_output",
            "inputs.config_path",
            [
                ["run", "--config", secret_a, "--config", secret_b, "--output", secret_a, "--output", secret_b],
                ["run", "--output", secret_a, "--output", secret_b, "--config", secret_a, "--config", secret_b],
                ["run", "--output", secret_a, "--config", secret_a, "--output", secret_b, "--config", secret_b],
            ],
        ),
        (
            "dup_output_and_unknown_flag",
            "cli",
            [
                ["run", "--output", secret_a, "--output", secret_b, secret_flag, "--config", secret_a],
                ["run", secret_flag, "--config", secret_a, "--output", secret_a, "--output", secret_b],
            ],
        ),
        (
            "dup_output_and_missing_config_value",
            "inputs.config_path",
            [
                ["run", "--output", secret_a, "--output", secret_b, "--config"],
                ["run", "--config", "--output", secret_a, "--output", secret_b],
            ],
        ),
        (
            "dup_output_dup_set_and_missing_config",
            "inputs.config_path",
            [
                ["run", "--output", secret_a, "--output", secret_b, "--set", f"run.root_seed={secret_a}", "--set", "run.root_seed=2"],
                ["run", "--set", f"run.root_seed={secret_a}", "--set", "run.root_seed=2", "--output", secret_a, "--output", secret_b],
            ],
        ),
        (
            "score_candidate_var_seq_conflict_and_dup_config_and_bad_set",
            "inputs.candidate",
            [
                [
                    "score",
                    "--config",
                    secret_a,
                    "--config",
                    secret_b,
                    "--candidate",
                    secret_a,
                    "--var-seq",
                    f"v_core={secret_b}",
                    "--set",
                    f"badset_{secret_a}",
                ],
                [
                    "score",
                    "--set",
                    f"badset_{secret_a}",
                    "--var-seq",
                    f"v_core={secret_b}",
                    "--candidate",
                    secret_a,
                    "--config",
                    secret_b,
                    "--config",
                    secret_a,
                ],
            ],
        ),
    ]

    for grp_name, expected_field, argvs in permutation_groups:
        observed: list[tuple[int, str, str]] = []
        for argv in argvs:
            res = _run_real_cli(argv)
            assert res.returncode == 2, f"[{grp_name}] argv={argv} rc={res.returncode} stderr={res.stderr}"
            assert res.stdout == "", f"[{grp_name}] expected empty stdout on CLI error, got {res.stdout!r}"
            for secret in (secret_a, secret_b, secret_flag):
                assert secret not in res.stderr, f"[{grp_name}] secret {secret!r} leaked in stderr: {res.stderr}"
            rec = _parse_single_json(res.stderr)
            err = rec["error"]
            assert err["code"] == "USAGE", f"[{grp_name}] expected USAGE, got {err}"
            observed.append((res.returncode, err["code"], err["field"]))
        assert all(f == expected_field for _, _, f in observed), (
            f"[{grp_name}] permutation mismatch or wrong field: expected {expected_field!r}, got {observed}"
        )

    # Python API Stage-1 USAGE equivalence & safe summary check
    with pytest.raises(HallucinationLabError) as ei_api:
        api.score(
            Request(
                operation="score",
                inputs={"candidate": {"var_seqs": {"v_core": "CDEF"}}, "candidate_path": secret_a},
                config=make_compact_single_state_config(total_steps=1),
            )
        )
    assert ei_api.value.diagnostic.code == ErrorCode.USAGE
    assert ei_api.value.diagnostic.field == "inputs.candidate"
    assert_diagnostic_redacted(diagnostic_to_dict(ei_api.value.diagnostic), forbidden_substrings=(secret_a,))


# ===========================================================================
# GROUP 5: Candidate JSON Strictness & Typed init_vars / reference_structures
#          Rejection BEFORE NumPy Cast
# ===========================================================================


def test_v8_g5_candidate_json_and_typed_array_inputs_before_cast(tmp_path: Path) -> None:
    """Duplicate/unknown/version candidate JSON + bool init_vars / str atom_mask / bool coords rejected."""
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    base_cfg = make_compact_single_state_config(total_steps=1, root_seed=43)
    base_toml = write_toml_config(tmp_path / "base_score.toml", base_cfg)

    # 1. Candidate JSON & mapping strictness via score & check(score) (API + CLI)
    secret_key = "secret_unknown_cand_key_v8"
    cand_neg_files: list[tuple[str, str, str]] = [
        ("dup_var_id", '{"var_seqs": {"v_core": "CDEF", "v_core": "AAAA"}}', "inputs.candidate_path"),
        ("dup_top_key", '{"var_seqs": {"v_core": "CDEF"}, "var_seqs": {"v_core": "GGGG"}}', "inputs.candidate_path"),
        ("unknown_key", f'{{"var_seqs": {{"v_core": "CDEF"}}, "{secret_key}": 1}}', "inputs.candidate"),
        ("bad_version_2", '{"version": 2, "var_seqs": {"v_core": "CDEF"}}', "inputs.candidate.version"),
        ("bad_version_bool", '{"version": true, "var_seqs": {"v_core": "CDEF"}}', "inputs.candidate.version"),
        (
            "partial_full_record",
            json.dumps({"var_seqs": {"v_core": "CDEF"}, "alphabet_digest": AF3_ALPHABET_DIGEST}),
            "inputs.candidate",
        ),
    ]
    for label, raw_json, exp_field in cand_neg_files:
        cpath = tmp_path / f"cand_{label}.json"
        cpath.write_text(raw_json, encoding="utf-8")

        with pytest.raises(HallucinationLabError) as ei:
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "score", "candidate_path": str(cpath)},
                    config=base_cfg,
                ),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
        assert ei.value.diagnostic.code == ErrorCode.CONFIG, f"[{label}] got {ei.value.diagnostic}"
        assert ei.value.diagnostic.field == exp_field, f"[{label}] expected {exp_field}, got {ei.value.diagnostic}"
        assert_diagnostic_redacted(diagnostic_to_dict(ei.value.diagnostic), forbidden_substrings=(secret_key,))

        cli_c = _run_real_cli(
            ["check", "--operation", "score", "--config", str(base_toml), "--candidate", str(cpath), "--loss-impl", PURE_HARD_LOSS_REF]
        )
        assert cli_c.returncode == 2
        err_c = _parse_single_json(cli_c.stderr)["error"]
        assert err_c["code"] == "CONFIG"
        assert err_c["field"] == exp_field
        assert secret_key not in cli_c.stderr

    # Python mapping unknown key & invalid version
    with pytest.raises(HallucinationLabError) as ei_dict_unk:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "score", "candidate": {"var_seqs": {"v_core": "CDEF"}, secret_key: 1}},
                config=base_cfg,
            ),
            extensions=exts,
        )
    assert ei_dict_unk.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_dict_unk.value.diagnostic.field == "inputs.candidate"
    assert_diagnostic_redacted(diagnostic_to_dict(ei_dict_unk.value.diagnostic), forbidden_substrings=(secret_key,))

    # Positive candidate JSON control (with and without explicit version=1) -> API + CLI score succeed
    for tag, payload in (
        ("plain", {"var_seqs": {"v_core": "CDEF"}}),
        ("v1", {"version": 1, "var_seqs": {"v_core": "CDEF"}}),
    ):
        ok_cp = tmp_path / f"cand_ok_{tag}.json"
        ok_cp.write_text(json.dumps(payload), encoding="utf-8")
        assert (
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "score", "candidate_path": str(ok_cp)},
                    config=base_cfg,
                ),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            ).request_status
            == RequestStatus.DONE
        )
        rec_sc = api.score(
            Request(operation="score", inputs={"candidate_path": str(ok_cp)}, config=base_cfg),
            extensions=exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        )
        assert rec_sc.request_status == RequestStatus.DONE

    # 2. Typed init_vars & reference_structures rejection BEFORE NumPy cast (inline, .json, .npz)
    #   (a) Boolean init_vars: inline, .json, .npz
    bool_iv_2d = [[True] * 20 for _ in range(4)]
    cfg_iv_inline = make_compact_single_state_config(total_steps=1)
    cfg_iv_inline["problem"]["init_mode"] = "explicit"
    cfg_iv_inline["problem"].pop("init_sequences", None)
    cfg_iv_inline["problem"]["init_vars"] = {"v_core": bool_iv_2d}

    iv_json = tmp_path / "bool_init_vars.json"
    iv_json.write_text(json.dumps({"v_core": bool_iv_2d}), encoding="utf-8")
    cfg_iv_json = make_compact_single_state_config(total_steps=1)
    cfg_iv_json["problem"]["init_mode"] = "explicit"
    cfg_iv_json["problem"].pop("init_sequences", None)
    cfg_iv_json["problem"]["init_vars_path"] = str(iv_json)

    iv_npz = tmp_path / "bool_init_vars.npz"
    np.savez(iv_npz, v_core=np.ones((4, 20), dtype=np.bool_))
    cfg_iv_npz = make_compact_single_state_config(total_steps=1)
    cfg_iv_npz["problem"]["init_mode"] = "explicit"
    cfg_iv_npz["problem"].pop("init_sequences", None)
    cfg_iv_npz["problem"]["init_vars_path"] = str(iv_npz)

    for label, cfg_bad in (("iv_inline_bool", cfg_iv_inline), ("iv_json_bool", cfg_iv_json), ("iv_npz_bool", cfg_iv_npz)):
        with pytest.raises(HallucinationLabError) as ei:
            api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bad),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
        assert ei.value.diagnostic.code == ErrorCode.CONFIG, f"[{label}] got {ei.value.diagnostic}"

    #   (b) Reference structure: string atom_mask & bool coordinates (inline, .json, .npz)
    valid_coords = [[float(i), 0.5, 1.0] for i in range(6)]
    bool_coords = [[True, False, True] for _ in range(6)]
    str_mask = ["false"] * 6

    cfg_str_mask_inline = make_compact_single_state_config(total_steps=1)
    cfg_str_mask_inline["problem"]["states"][0]["reference_structures"] = {
        "ref0": {"coordinates": valid_coords, "atom_mask": str_mask}
    }

    ref_str_json = tmp_path / "ref_str_mask.json"
    ref_str_json.write_text(json.dumps({"coordinates": valid_coords, "atom_mask": str_mask}), encoding="utf-8")
    cfg_str_mask_json = make_compact_single_state_config(total_steps=1)
    cfg_str_mask_json["problem"]["states"][0]["reference_structures"] = {
        "ref0": {"coordinates_path": str(ref_str_json)}
    }

    cfg_bool_coords_inline = make_compact_single_state_config(total_steps=1)
    cfg_bool_coords_inline["problem"]["states"][0]["reference_structures"] = {
        "ref0": {"coordinates": bool_coords, "atom_mask": [True] * 6}
    }

    ref_bool_json = tmp_path / "ref_bool_coords.json"
    ref_bool_json.write_text(json.dumps({"coordinates": bool_coords, "atom_mask": [True] * 6}), encoding="utf-8")
    cfg_bool_coords_json = make_compact_single_state_config(total_steps=1)
    cfg_bool_coords_json["problem"]["states"][0]["reference_structures"] = {
        "ref0": {"coordinates_path": str(ref_bool_json)}
    }

    ref_bool_npz = tmp_path / "ref_bool_coords.npz"
    np.savez(ref_bool_npz, coordinates=np.ones((6, 3), dtype=np.bool_), atom_mask=np.ones((6,), dtype=np.bool_))
    cfg_bool_coords_npz = make_compact_single_state_config(total_steps=1)
    cfg_bool_coords_npz["problem"]["states"][0]["reference_structures"] = {
        "ref0": {"coordinates_path": str(ref_bool_npz)}
    }

    for label, cfg_bad in (
        ("str_mask_inline", cfg_str_mask_inline),
        ("str_mask_json", cfg_str_mask_json),
        ("bool_coords_inline", cfg_bool_coords_inline),
        ("bool_coords_json", cfg_bool_coords_json),
        ("bool_coords_npz", cfg_bool_coords_npz),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bad),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
        assert ei.value.diagnostic.code == ErrorCode.CONFIG, f"[{label}] got {ei.value.diagnostic}"

    #   (c) Positive controls: legal bool atom_mask, legal numeric atom_mask, legal numeric coords & init_vars
    ok_iv_npz = tmp_path / "ok_init_vars.npz"
    np.savez(ok_iv_npz, v_core=np.zeros((4, 20), dtype=np.float32))
    ok_ref_npz = tmp_path / "ok_ref.npz"
    np.savez(
        ok_ref_npz,
        coordinates=np.asarray(valid_coords, dtype=np.float32),
        atom_mask=np.asarray([1, 1, 0, 1, 1, 1], dtype=np.int32),
    )

    cfg_pos_refs = make_compact_single_state_config(total_steps=1)
    cfg_pos_refs["problem"]["init_mode"] = "explicit"
    cfg_pos_refs["problem"].pop("init_sequences", None)
    cfg_pos_refs["problem"]["init_vars_path"] = str(ok_iv_npz)
    cfg_pos_refs["problem"]["states"][0]["reference_structures"] = {
        "ref_bool": {"coordinates": valid_coords, "atom_mask": [True, True, False, True, True, True]},
        "ref_num": {"coordinates": valid_coords, "atom_mask": [1, 1, 0, 1, 1, 1]},
        "ref_npz": {"coordinates_path": str(ok_ref_npz)},
    }
    rec_pos = api.run(
        Request(operation="run", inputs={"output_dir": str(tmp_path / "run_pos_typed_inputs")}, config=cfg_pos_refs),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_pos.run_status == RunStatus.COMPLETED


# ===========================================================================
# GROUP 6: Snapshot Interior Parent History & Typed opt_step Integrity on Resume
# ===========================================================================


def test_v8_g6_snapshot_prefix_history_and_opt_step_integrity_on_resume(tmp_path: Path) -> None:
    """Interior non-best/non-final history tamper & typed opt_step mismatch rejected; post-k absence OK."""
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    # Build a 3-step parent run with confirmed snapshot at k=2 (commits 0..2, opt_steps 0..1)
    # and post-snapshot commit 3 / opt_step 2.
    cfg_p3 = make_compact_single_state_config(total_steps=3, learning_rate=6.0, root_seed=11)
    parent_dir, rec_p = _spawn_barrier_run(
        tmp_path,
        tag="g6_parent_n3_snap2",
        cfg=cfg_p3,
        pause_on_eager_call=3,
        control_op="checkpoint",
    )
    assert rec_p["run_status"] == RunStatus.COMPLETED.value
    assert rec_p["payload"]["num_commits"] == 4
    assert rec_p["payload"]["num_opt_steps"] == 3

    snap_id = "snap_000002"
    hist_path = parent_dir / "snapshots" / snap_id / "parent_history.json"
    hist_orig = json.loads(hist_path.read_text(encoding="utf-8"))
    snap_final_cseq = int(hist_orig["final_eval"]["commit_seq"])
    snap_best_cseq = int(hist_orig["best_eval"]["commit_seq"])
    assert snap_final_cseq == 2, f"Expected snapshot final commit_seq=2, got {snap_final_cseq}"

    # Mandatory anti-vacuous precondition: prove interior commit 1 is STRICTLY neither best nor final!
    # (If seed 11 happened to make commit 1 best, search deterministic seeds cleanly; never test vacuously.)
    if snap_best_cseq == 1:
        for alt_seed in (17, 29, 53, 71):
            cfg_alt = make_compact_single_state_config(total_steps=3, learning_rate=6.0, root_seed=alt_seed)
            parent_dir, rec_p = _spawn_barrier_run(
                tmp_path,
                tag=f"g6_parent_seed_{alt_seed}",
                cfg=cfg_alt,
                pause_on_eager_call=3,
                control_op="checkpoint",
            )
            hist_path = parent_dir / "snapshots" / snap_id / "parent_history.json"
            hist_orig = json.loads(hist_path.read_text(encoding="utf-8"))
            snap_final_cseq = int(hist_orig["final_eval"]["commit_seq"])
            snap_best_cseq = int(hist_orig["best_eval"]["commit_seq"])
            if snap_best_cseq != 1 and snap_final_cseq == 2:
                break
    assert snap_final_cseq == 2 and snap_best_cseq != 1, (
        f"Precondition failed: commit 1 must be strictly non-best and non-final (best={snap_best_cseq}, final={snap_final_cseq})"
    )

    def _assert_resume_rejected_integrity(mut_parent: Path, label: str) -> None:
        before = snapshot_tree_hashes(mut_parent)
        dest = tmp_path / f"g6_res_fail_{label}"
        with pytest.raises(HallucinationLabError) as ei_chk:
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "resume", "run_dir": str(mut_parent), "snapshot_id": snap_id},
                ),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
        assert ei_chk.value.diagnostic.code == ErrorCode.INTEGRITY, (
            f"[{label}] check(resume) expected INTEGRITY, got {ei_chk.value.diagnostic}"
        )

        with pytest.raises(HallucinationLabError) as ei_res:
            api.resume(
                Request(
                    operation="resume",
                    inputs={"run_dir": str(mut_parent), "snapshot_id": snap_id, "output_dir": str(dest)},
                ),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
        assert ei_res.value.diagnostic.code == ErrorCode.INTEGRITY, (
            f"[{label}] resume expected INTEGRITY, got {ei_res.value.diagnostic}"
        )
        assert not dest.exists(), f"[{label}] failed resume created destination dir {dest}"
        assert snapshot_tree_hashes(mut_parent) == before, f"[{label}] parent mutated during rejected resume"

    # 0. Sanity positive control: no-op re-signing of untampered snapshot MUST keep check(resume) passing
    d_noop = tmp_path / "g6_pos_resign_noop"
    shutil.copytree(parent_dir, d_noop)
    _resign_snapshot_and_manifest(d_noop, snap_id)
    assert (
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "resume", "run_dir": str(d_noop), "snapshot_id": snap_id},
            ),
            extensions=exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        ).request_status
        == RequestStatus.DONE
    )

    # 1. Negative 6a-i: Tamper interior non-best/non-final commit 1 eval_terms in parent_history + re-sign snapshot & manifest
    d_terms = tmp_path / "g6_neg_interior_eval_terms"
    shutil.copytree(parent_dir, d_terms)
    hp1 = d_terms / "snapshots" / snap_id / "parent_history.json"
    hd1 = json.loads(hp1.read_text(encoding="utf-8"))
    hd1["commits"][1]["eval_terms"]["tampered_aux"] = 999.0
    hp1.write_bytes((json.dumps(hd1, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    _resign_snapshot_and_manifest(d_terms, snap_id)
    _assert_resume_rejected_integrity(d_terms, "interior_eval_terms")

    # 2. Negative 6a-ii: Tamper interior non-best/non-final commit 1 distogram_refs in parent_history + re-sign
    d_dref = tmp_path / "g6_neg_interior_distogram_refs"
    shutil.copytree(parent_dir, d_dref)
    hp2 = d_dref / "snapshots" / snap_id / "parent_history.json"
    hd2 = json.loads(hp2.read_text(encoding="utf-8"))
    first_sid = next(iter(hd2["commits"][1]["distogram_refs"]))
    if isinstance(hd2["commits"][1]["distogram_refs"][first_sid], dict):
        hd2["commits"][1]["distogram_refs"][first_sid]["topology_digest"] = "0" * 64
    else:
        hd2["commits"][1]["distogram_refs"][first_sid] = "artifacts/distograms/forged.npz"
    hp2.write_bytes((json.dumps(hd2, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    _resign_snapshot_and_manifest(d_dref, snap_id)
    _assert_resume_rejected_integrity(d_dref, "interior_distogram_refs")

    # 3. Negative 6b: Corrupted opt_steps/step_000000.json (commit_seq=5, commit_seq=False, source_step=False) + re-sign
    for tag, mut_key, mut_val in (
        ("opt_commit_seq_5", "commit_seq", 5),
        ("opt_commit_seq_false", "commit_seq", False),
        ("opt_source_step_false", "source_step", False),
    ):
        d_opt = tmp_path / f"g6_neg_{tag}"
        shutil.copytree(parent_dir, d_opt)
        opt_p = d_opt / "opt_steps" / "step_000000.json"
        opt_doc = json.loads(opt_p.read_text(encoding="utf-8"))
        opt_doc[mut_key] = mut_val
        opt_raw = (json.dumps(opt_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
        opt_p.write_bytes(opt_raw)
        _, m_opt = _load_manifest(d_opt)
        m_opt["artifacts"]["opt_steps"][0]["sha256"] = _sha256_bytes(opt_raw)
        _resign_manifest(d_opt, m_opt)
        _resign_snapshot_and_manifest(d_opt, snap_id)
        _assert_resume_rejected_integrity(d_opt, tag)

    # 4. Positive 6c: Prefix-only scope — deleting post-k source commit 3 & opt_step 2 MUST NOT block legal resume from k=2
    d_post_k = tmp_path / "g6_pos_missing_post_k"
    shutil.copytree(parent_dir, d_post_k)
    (d_post_k / "commits" / "commit_000003.json").unlink()
    (d_post_k / "opt_steps" / "step_000002.json").unlink()
    before_post_k = snapshot_tree_hashes(d_post_k)

    assert (
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "resume", "run_dir": str(d_post_k), "snapshot_id": snap_id},
            ),
            extensions=exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        ).request_status
        == RequestStatus.DONE
    )
    res_ok_dir = tmp_path / "g6_pos_resumed_ok"
    rec_res_ok = api.resume(
        Request(
            operation="resume",
            inputs={"run_dir": str(d_post_k), "snapshot_id": snap_id, "output_dir": str(res_ok_dir)},
        ),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_res_ok.run_status == RunStatus.COMPLETED
    assert rec_res_ok.payload["num_commits"] == 4
    assert rec_res_ok.payload["num_opt_steps"] == 3
    assert snapshot_tree_hashes(d_post_k) == before_post_k


# ===========================================================================
# GROUP 7: Reliability (on_commit Staging Rollback Fault Injection)
#          + Explicit Adapter Precision Policy Check
# ===========================================================================


def test_v8_g7_commit_staging_rollback_fault_injection_adapter_precision_and_stop_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deterministic write_opt_step fault -> honest FAILED/INTERRUPTED; adapter precision check."""
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    cfg = make_compact_single_state_config(total_steps=3, learning_rate=3.0, root_seed=59)

    orig_write_opt_step = hl_storage.JobStore.write_opt_step
    orig_publish_revision = hl_storage.JobStore.publish_revision

    # 1. Transient OSError in write_opt_step(source_step=1) AFTER write_commit(2) staged commit 2 -> healthy disk publishes honest FAILED
    fired_io = {"hit": False}

    def _fail_opt_step_once(self: Any, source_step: int, payload: Mapping[str, Any]) -> dict[str, Any]:
        if source_step == 1 and not fired_io["hit"]:
            fired_io["hit"] = True
            raise OSError("deterministic transient write_opt_step fault on step 1")
        return orig_write_opt_step(self, source_step, payload)

    run_io_fail = tmp_path / "g7_run_io_rollback"
    with monkeypatch.context() as mp:
        mp.setattr(hl_storage.JobStore, "write_opt_step", _fail_opt_step_once)
        with pytest.raises(HallucinationLabError) as ei_io:
            api.run(
                Request(operation="run", inputs={"output_dir": str(run_io_fail)}, config=cfg),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
    assert fired_io["hit"] is True
    assert ei_io.value.diagnostic.code != ErrorCode.USAGE

    # Honest FAILED terminal state rolled back strictly to confirmed prefix (commit 0, opt_step 0, commit 1)
    st_io = api.status(Request(operation="status", inputs={"run_dir": str(run_io_fail)}))
    assert st_io.run_status == RunStatus.FAILED
    assert st_io.payload["num_commits"] == 2
    assert st_io.payload["num_opt_steps"] == 1
    assert st_io.payload["latest_commit_seq"] == 1
    assert st_io.payload["exportable"] is False
    assert st_io.payload["final"] is None
    assert st_io.payload["best"] is None
    assert st_io.payload.get("diagnostic") is not None
    with pytest.raises(HallucinationLabError) as ei_io_exp:
        api.check(Request(operation="check", inputs={"target_operation": "export", "run_dir": str(run_io_fail)}))
    assert ei_io_exp.value.diagnostic.code == ErrorCode.CONTRACT

    # 2. Deterministic KeyboardInterrupt (SIGINT-equivalent) in write_opt_step(source_step=1):
    #    (a) before write_opt_step writes; (b) right AFTER write_opt_step writes, before tracker confirms
    for mode in ("before_write", "after_write"):
        fired_kb = {"hit": False}

        def _kb_opt_step(
            self: Any,
            source_step: int,
            payload: Mapping[str, Any],
            _mode: str = mode,
            _fired: dict[str, bool] = fired_kb,
        ) -> dict[str, Any]:
            if source_step == 1 and not _fired["hit"]:
                _fired["hit"] = True
                if _mode == "before_write":
                    raise KeyboardInterrupt("simulated SIGINT after write_commit")
                orig_write_opt_step(self, source_step, payload)
                raise KeyboardInterrupt("simulated SIGINT after write_opt_step before tracker confirm")
            return orig_write_opt_step(self, source_step, payload)

        run_kb = tmp_path / f"g7_run_kb_{mode}"
        with monkeypatch.context() as mp:
            mp.setattr(hl_storage.JobStore, "write_opt_step", _kb_opt_step)
            with pytest.raises((KeyboardInterrupt, HallucinationLabError)):
                api.run(
                    Request(operation="run", inputs={"output_dir": str(run_kb)}, config=cfg),
                    extensions=exts,
                    adapter=LoadedParamsShapedCpuAdapter(),
                )
        assert fired_kb["hit"] is True
        st_kb = api.status(Request(operation="status", inputs={"run_dir": str(run_kb)}))
        assert st_kb.run_status == RunStatus.INTERRUPTED, f"[{mode}] expected INTERRUPTED, got {st_kb.run_status}"
        assert st_kb.payload["num_commits"] == 2
        assert st_kb.payload["num_opt_steps"] == 1
        assert st_kb.payload["latest_commit_seq"] == 1
        assert st_kb.payload["exportable"] is False
        assert st_kb.payload["final"] is None
        assert st_kb.payload["best"] is None

    # 3. Persistent disk IO failure blocking terminal publish -> honestly raises, never fakes COMPLETED
    fired_perm = {"opt": False, "pub": False}

    def _fail_opt_perm(self: Any, source_step: int, payload: Mapping[str, Any]) -> dict[str, Any]:
        if source_step == 1:
            fired_perm["opt"] = True
            raise OSError("persistent disk failure on opt_step")
        return orig_write_opt_step(self, source_step, payload)

    def _fail_pub_after_opt(self: Any, *args: Any, **kwargs: Any) -> Any:
        if fired_perm["opt"]:
            fired_perm["pub"] = True
            raise OSError("persistent disk failure on terminal publish_revision")
        return orig_publish_revision(self, *args, **kwargs)

    run_perm = tmp_path / "g7_run_persistent_io"
    with monkeypatch.context() as mp:
        mp.setattr(hl_storage.JobStore, "write_opt_step", _fail_opt_perm)
        mp.setattr(hl_storage.JobStore, "publish_revision", _fail_pub_after_opt)
        with pytest.raises(HallucinationLabError):
            api.run(
                Request(operation="run", inputs={"output_dir": str(run_perm)}, config=cfg),
                extensions=exts,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
    assert fired_perm["opt"] is True and fired_perm["pub"] is True
    # Last confirmed revision on disk remains honest RUNNING (not forged COMPLETED)
    _, man_perm = _load_manifest(run_perm)
    assert man_perm["run_status"] != RunStatus.COMPLETED.value

    # 4. Explicit injected adapter precision_policy mismatch rejected across check(run)/run/check(score)/score/check(resume)/resume
    bad_adapter = LoadedParamsShapedCpuAdapter(precision_policy=PrecisionPolicy.fp64_unit())
    cfg_fp32 = make_compact_single_state_config(total_steps=1, precision_preset="fp32_verification")
    out_bad_ad = tmp_path / "g7_bad_adapter_run"

    for label, fn in (
        (
            "check(run)",
            lambda: api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=cfg_fp32),
                extensions=exts,
                adapter=bad_adapter,
            ),
        ),
        (
            "run",
            lambda: api.run(
                Request(operation="run", inputs={"output_dir": str(out_bad_ad)}, config=cfg_fp32),
                extensions=exts,
                adapter=bad_adapter,
            ),
        ),
        (
            "check(score)",
            lambda: api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "score", "candidate": {"var_seqs": {"v_core": "CDEF"}}},
                    config=cfg_fp32,
                ),
                extensions=exts,
                adapter=bad_adapter,
            ),
        ),
        (
            "score",
            lambda: api.score(
                Request(
                    operation="score",
                    inputs={"candidate": {"var_seqs": {"v_core": "CDEF"}}},
                    config=cfg_fp32,
                ),
                extensions=exts,
                adapter=bad_adapter,
            ),
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei_ad:
            fn()
        assert ei_ad.value.diagnostic.code == ErrorCode.CONTRACT, f"[{label}] got {ei_ad.value.diagnostic}"
        assert ei_ad.value.diagnostic.field == "adapter.precision_policy", f"[{label}] got {ei_ad.value.diagnostic}"
    assert not out_bad_ad.exists()

    # Also verify check(resume) & resume reject mismatched explicit adapter precision_policy before destination
    cp_parent = tmp_path / "g7_cp_parent_fp32"
    cp_flag = {"done": False}

    def _cp_g7(_rid: str, rdir: Path) -> None:
        if not cp_flag["done"]:
            cp_flag["done"] = True
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    rec_g7p = api.run(
        Request(operation="run", inputs={"output_dir": str(cp_parent)}, config=cfg_fp32),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
        on_run_started=_cp_g7,
    )
    assert rec_g7p.run_status == RunStatus.COMPLETED
    st_g7p = api.status(Request(operation="status", inputs={"run_dir": str(cp_parent)}))
    assert len(st_g7p.payload["snapshots"]) >= 1
    g7_snap_id = st_g7p.payload["snapshots"][0]["snapshot_id"]
    out_bad_res = tmp_path / "g7_bad_adapter_resume"
    for label, fn in (
        (
            "check(resume)",
            lambda: api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "resume", "run_dir": str(cp_parent), "snapshot_id": g7_snap_id},
                ),
                extensions=exts,
                adapter=bad_adapter,
            ),
        ),
        (
            "resume",
            lambda: api.resume(
                Request(
                    operation="resume",
                    inputs={"run_dir": str(cp_parent), "snapshot_id": g7_snap_id, "output_dir": str(out_bad_res)},
                ),
                extensions=exts,
                adapter=bad_adapter,
            ),
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei_rad:
            fn()
        assert ei_rad.value.diagnostic.code == ErrorCode.CONTRACT, f"[{label}] got {ei_rad.value.diagnostic}"
        assert ei_rad.value.diagnostic.field == "adapter.precision_policy", f"[{label}] got {ei_rad.value.diagnostic}"
    assert not out_bad_res.exists()
