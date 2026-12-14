"""Independent M4 repair-v11 cross-module integration tests.

Validates all 3 v11 integration regression groups through real public Python API,
unmodified CLI (`python -B -m hallucination_lab`), and real `cli_worker`
subprocesses using synthetic CPU fixtures (CPU-only, <=2 threads, zero AF3
weights/GPU, zero writes outside `tmp_path`):

  G1. Partial curve overrides (Python mapping, API & CLI `--set`) preserve
      untouched base curve fields/provenance and record `"default"` for
      base-omitted curve defaults across `terminal_spec` and `phases[]`
  G2. Real synthetic CPU run + fully hash-resigned snapshot boundary checks:
      persisted `ScheduleState` (`step_index=1.9`, `version=1.0`,
      `total_steps="3"`, `recycle_count=False`) and `RNGState` (`version=99`,
      `version=1.0`, bad `derivation`, `root_seed=True`, `step_index=1.0`)
      rejected `INTEGRITY` across `load_and_verify_snapshot`, `check(resume)`,
      and `resume` before model/optimizer execution, while legal custom
      optimizer snapshots resume cross-process with parent unchanged
  G3. Real POSIX raw-byte `surrogateescape` paths (`os.fsdecode(b'run_\\x80')`):
      `status` & CLI JSON strict UTF-8 round-trip on both `strict` and
      `surrogateescape` streams, full JSON & Markdown `export` with real
      `resolved_config` paths, verified export hashes, intact source tree, and
      normal Unicode/space positive control
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping

import pytest

from hallucination_lab import (
    api,
    cli,
    config as hl_config,
    resolve_config,
    storage as hl_storage,
)
from hallucination_lab.contracts import (
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    Request,
    RequestStatus,
    RunStatus,
    sha256_canonical_json,
)
from tests.m4_fixtures.adapter import ContractCpuAdapter, LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import (
    make_compact_single_state_config,
    snapshot_tree_hashes,
    write_toml_config,
)

SOURCE_DIR = Path(__file__).resolve().parents[2]
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"
OBS_MOMENTUM_OPT_REF = "tests.m4_fixtures.extensions:make_obs_momentum_optimizer"


# ---------------------------------------------------------------------------
# Subprocess, manifest, and snapshot helpers (pure CPU, <=2 threads)
# ---------------------------------------------------------------------------


def _cpu_subprocess_env(*, tmp_dir: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    active_pkg_parent = str(Path(hl_config.__file__).resolve().parents[1])
    parts: list[str] = [active_pkg_parent, str(SOURCE_DIR)]
    existing_pp = env.get("PYTHONPATH", "")
    if existing_pp:
        parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["NUMEXPR_NUM_THREADS"] = "2"
    env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
    if tmp_dir is not None:
        env["TMPDIR"] = str(tmp_dir)
        env["TEMP"] = str(tmp_dir)
        env["TMP"] = str(tmp_dir)
    return env


def _run_real_cli_bytes(
    args: list[str | bytes],
    *,
    tmp_dir: Path | None = None,
    timeout: float = 90.0,
) -> subprocess.CompletedProcess[bytes]:
    cmd: list[str | bytes] = [sys.executable, "-B", "-m", "hallucination_lab", *args]
    return subprocess.run(
        cmd,
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(tmp_dir=tmp_dir),
        capture_output=True,
        timeout=timeout,
    )


def _spawn_worker_cli(
    cli_args: list[str],
    *,
    adapter_spec: Mapping[str, Any],
    tmp_dir: Path | None = None,
) -> subprocess.Popen[str]:
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "tests.m4_fixtures.cli_worker",
        "--adapter-spec",
        json.dumps(dict(adapter_spec)),
        "--",
        *cli_args,
    ]
    return subprocess.Popen(
        cmd,
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(tmp_dir=tmp_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _run_worker_cli(
    cli_args: list[str],
    *,
    adapter_spec: Mapping[str, Any],
    tmp_dir: Path | None = None,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "tests.m4_fixtures.cli_worker",
        "--adapter-spec",
        json.dumps(dict(adapter_spec)),
        "--",
        *cli_args,
    ]
    return subprocess.run(
        cmd,
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(tmp_dir=tmp_dir),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _wait_for_file(path: Path, *, proc: subprocess.Popen[str], timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5.0)
            raise AssertionError(
                f"Worker exited before creating {path} (rc={proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for worker barrier file {path}")
        time.sleep(0.05)


def _parse_single_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("{"):
        parsed = json.loads(text)
        assert isinstance(parsed, dict)
        return parsed
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            parsed = json.loads(ln)
            if isinstance(parsed, dict) and "operation" in parsed and "request_status" in parsed:
                return parsed
    raise AssertionError(f"Expected single JSON receipt, got:\n{raw!r}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_manifest(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / ptr["manifest_relpath"]).read_text(encoding="utf-8"))
    return ptr, man


def _resign_manifest(run_dir: Path, manifest: Mapping[str, Any]) -> None:
    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    rel = str(ptr["manifest_relpath"])
    raw = (json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n").encode("utf-8")
    (run_dir / rel).write_bytes(raw)
    ptr_new = dict(ptr)
    ptr_new["run_status"] = manifest["run_status"]
    ptr_new["revision"] = manifest["revision"]
    ptr_new["manifest_sha256"] = _sha256_bytes(raw)
    (run_dir / "current.json").write_bytes((json.dumps(ptr_new, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _resign_snapshot_and_manifest(run_dir: Path, snap_id: str) -> None:
    _, man = _load_manifest(run_dir)
    snap_entry = next(s for s in man["artifacts"]["snapshots"] if s["snapshot_id"] == snap_id)
    snap_path = run_dir / str(snap_entry["manifest_relpath"])
    snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
    snap_doc["file_hashes"] = {
        rel: _sha256_bytes((run_dir / rel).read_bytes()) for rel in sorted(snap_doc["file_hashes"].keys())
    }
    digest_body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    snap_doc["integrity_digest"] = sha256_canonical_json(digest_body)
    snap_raw = (json.dumps(snap_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    snap_path.write_bytes(snap_raw)
    snap_entry["manifest_sha256"] = _sha256_bytes(snap_raw)
    snap_entry["integrity_digest"] = snap_doc["integrity_digest"]
    _resign_manifest(run_dir, man)


# ===========================================================================
# GROUP 1: Partial Curve Overrides & Base Curve Default Provenance
# ===========================================================================


def test_v11_g1_partial_curve_override_and_provenance_api_and_cli(tmp_path: Path) -> None:
    """Partial curve override preserves untouched base fields/provenance and schedule value."""
    cfg = make_compact_single_state_config(total_steps=2)
    cfg["schedule"]["terminal_rule"] = "explicit"
    cfg["schedule"]["terminal_spec"] = {
        "phase_id": "term_eval",
        "steps": 1,
        "mode": "hard",
        "alpha": {"start": 4.0, "end": 1.5, "curve": "cosine", "endpoint_convention": "colabdesign_1based"},
        "temperature": {
            "start": 3.0,
            "end": 2.0,
            "curve": "cosine",
            "endpoint_convention": "colabdesign_1based",
        },
        "soft_weight": {"start": 0.0, "end": 0.5, "curve": "linear", "endpoint_convention": "zero_to_one"},
        "hard_weight": 1.0,
        "atomic_feature_mode": "dynamic_argmax",
        "recycle_count": {"start": 0.0, "end": 2.0, "curve": "linear", "endpoint_convention": "zero_to_one"},
        "learning_rate": {"start": 0.4, "end": 0.1, "curve": "cosine", "endpoint_convention": "colabdesign_1based"},
        "step_scale": {"start": 1.0, "end": 0.5, "curve": "cosine", "endpoint_convention": "zero_to_one"},
    }

    # 1. Partial curve override (Python resolve_config + api.check + built schedule): override ONLY start=5.0
    rc_start = resolve_config(
        config=copy.deepcopy(cfg),
        overrides={"schedule": {"terminal_spec": {"temperature": {"start": 5.0}}}},
        operation="run",
    )
    eff_t = rc_start.effective["schedule"]["terminal_spec"]["temperature"]
    assert eff_t["start"] == pytest.approx(5.0)
    assert eff_t["end"] == pytest.approx(2.0)
    assert eff_t["curve"] == "cosine"
    assert eff_t["endpoint_convention"] == "colabdesign_1based"
    assert rc_start.sources["schedule.terminal_spec.temperature.start"] == "override"
    assert rc_start.sources["schedule.terminal_spec.temperature.end"] == "config"
    assert rc_start.sources["schedule.terminal_spec.temperature.curve"] == "config"
    assert rc_start.sources["schedule.terminal_spec.temperature.endpoint_convention"] == "config"

    sched_start, _ = api._build_schedule(rc_start.effective)
    assert sched_start.state_at(sched_start.total_steps).rep_params.temperature == pytest.approx(2.0)

    # Same through public api.check(run)
    chk_start = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "run"},
            config=copy.deepcopy(cfg),
            overrides={"schedule": {"terminal_spec": {"temperature": {"start": 5.0}}}},
        ),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=ContractCpuAdapter(),
    )
    assert chk_start.request_status == RequestStatus.DONE
    chk_rc = chk_start.payload["resolved_config"]
    assert chk_rc["effective"]["schedule"]["terminal_spec"]["temperature"] == {
        "start": 5.0,
        "end": 2.0,
        "curve": "cosine",
        "endpoint_convention": "colabdesign_1based",
    }
    assert chk_rc["sources"]["schedule.terminal_spec.temperature.start"] == "override"
    assert chk_rc["sources"]["schedule.terminal_spec.temperature.end"] == "config"
    assert chk_rc["sources"]["schedule.terminal_spec.temperature.curve"] == "config"
    assert chk_rc["sources"]["schedule.terminal_spec.temperature.endpoint_convention"] == "config"

    # 2. Same through unmodified CLI --set schedule.terminal_spec.temperature.start=5.0
    dummy_w = tmp_path / "g1_weights.bin"
    dummy_w.write_bytes(b"weights")
    cfg_cli = copy.deepcopy(cfg)
    cfg_cli["model"]["weights_path"] = str(dummy_w)
    toml_p = write_toml_config(tmp_path / "g1_curve.toml", cfg_cli)
    p_cli = _run_real_cli_bytes(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_p),
            "--set",
            "schedule.terminal_spec.temperature.start=5.0",
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
        tmp_dir=tmp_path,
    )
    assert p_cli.returncode == 0, f"CLI check failed: {p_cli.stderr.decode('utf-8', errors='replace')}"
    cli_rc = _parse_single_json(p_cli.stdout.decode("utf-8", errors="strict"))["payload"]["resolved_config"]
    assert cli_rc["effective"]["schedule"]["terminal_spec"]["temperature"] == {
        "start": 5.0,
        "end": 2.0,
        "curve": "cosine",
        "endpoint_convention": "colabdesign_1based",
    }
    assert cli_rc["sources"]["schedule.terminal_spec.temperature.start"] == "override"
    assert cli_rc["sources"]["schedule.terminal_spec.temperature.end"] == "config"
    assert cli_rc["sources"]["schedule.terminal_spec.temperature.curve"] == "config"
    assert cli_rc["sources"]["schedule.terminal_spec.temperature.endpoint_convention"] == "config"

    # 3. Partial overrides of non-start subfields (end, curve, endpoint_convention) & other curve fields
    rc_end = resolve_config(
        config=copy.deepcopy(cfg),
        overrides={
            "schedule": {
                "terminal_spec": {
                    "temperature": {"end": 1.5},
                    "alpha": {"curve": "linear"},
                    "learning_rate": {"start": 0.6},
                    "step_scale": {"endpoint_convention": "switchcraft_0based"},
                    "recycle_count": {"end": 1.0},
                }
            }
        },
        operation="run",
    )
    ts = rc_end.effective["schedule"]["terminal_spec"]
    assert dict(ts["temperature"]) == {
        "start": 3.0,
        "end": 1.5,
        "curve": "cosine",
        "endpoint_convention": "colabdesign_1based",
    }
    assert rc_end.sources["schedule.terminal_spec.temperature.start"] == "config"
    assert rc_end.sources["schedule.terminal_spec.temperature.end"] == "override"
    assert rc_end.sources["schedule.terminal_spec.temperature.curve"] == "config"
    assert rc_end.sources["schedule.terminal_spec.temperature.endpoint_convention"] == "config"
    assert dict(ts["alpha"]) == {
        "start": 4.0,
        "end": 1.5,
        "curve": "linear",
        "endpoint_convention": "colabdesign_1based",
    }
    assert rc_end.sources["schedule.terminal_spec.alpha.curve"] == "override"
    assert rc_end.sources["schedule.terminal_spec.alpha.start"] == "config"
    assert dict(ts["learning_rate"]) == {
        "start": 0.6,
        "end": 0.1,
        "curve": "cosine",
        "endpoint_convention": "colabdesign_1based",
    }
    assert rc_end.sources["schedule.terminal_spec.learning_rate.start"] == "override"
    assert rc_end.sources["schedule.terminal_spec.learning_rate.end"] == "config"
    assert ts["step_scale"]["endpoint_convention"] == "switchcraft_0based"
    assert rc_end.sources["schedule.terminal_spec.step_scale.endpoint_convention"] == "override"
    assert rc_end.sources["schedule.terminal_spec.step_scale.curve"] == "config"
    assert ts["recycle_count"]["end"] == pytest.approx(1.0)
    assert rc_end.sources["schedule.terminal_spec.recycle_count.end"] == "override"
    assert rc_end.sources["schedule.terminal_spec.recycle_count.start"] == "config"
    sched_end, _ = api._build_schedule(rc_end.effective)
    assert sched_end.state_at(sched_end.total_steps).rep_params.temperature == pytest.approx(1.5)

    # 4. Base only supplies `start` -> omitted end/curve/endpoint_convention have "default" provenance
    cfg_start_only = make_compact_single_state_config(total_steps=2)
    cfg_start_only["schedule"]["terminal_rule"] = "explicit"
    cfg_start_only["schedule"]["phases"][0]["temperature"] = {"start": 4.0}
    cfg_start_only["schedule"]["terminal_spec"] = {
        "phase_id": "term_start_only",
        "mode": "hard",
        "soft_weight": 0.0,
        "hard_weight": 1.0,
        "temperature": {"start": 3.0},
    }
    rc_base_only = resolve_config(config=copy.deepcopy(cfg_start_only), operation="run")
    for prefix, expected_s in (
        ("schedule.terminal_spec.temperature", 3.0),
        ("schedule.phases[0].temperature", 4.0),
    ):
        node = (
            rc_base_only.effective["schedule"]["terminal_spec"]["temperature"]
            if "terminal_spec" in prefix
            else rc_base_only.effective["schedule"]["phases"][0]["temperature"]
        )
        assert dict(node) == {
            "start": expected_s,
            "end": expected_s,
            "curve": "linear",
            "endpoint_convention": "zero_to_one",
        }
        assert rc_base_only.sources[f"{prefix}.start"] == "config"
        assert rc_base_only.sources[f"{prefix}.end"] == "default"
        assert rc_base_only.sources[f"{prefix}.curve"] == "default"
        assert rc_base_only.sources[f"{prefix}.endpoint_convention"] == "default"

    # 5. Curve <-> scalar replacement, ghost cleanup, merged exponential check, and phases list override
    rc_to_scalar = resolve_config(
        config=copy.deepcopy(cfg),
        overrides={"schedule": {"terminal_spec": {"temperature": 0.5}}},
        operation="run",
    )
    assert rc_to_scalar.effective["schedule"]["terminal_spec"]["temperature"] == pytest.approx(0.5)
    assert rc_to_scalar.sources["schedule.terminal_spec.temperature"] == "override"
    assert not any(k.startswith("schedule.terminal_spec.temperature.") for k in rc_to_scalar.sources)

    cfg_scalar = copy.deepcopy(cfg)
    cfg_scalar["schedule"]["terminal_spec"]["temperature"] = 1.0
    rc_to_curve = resolve_config(
        config=copy.deepcopy(cfg_scalar),
        overrides={"schedule": {"terminal_spec": {"temperature": {"start": 2.5}}}},
        operation="run",
    )
    assert dict(rc_to_curve.effective["schedule"]["terminal_spec"]["temperature"]) == {
        "start": 2.5,
        "end": 2.5,
        "curve": "linear",
        "endpoint_convention": "zero_to_one",
    }
    assert rc_to_curve.sources["schedule.terminal_spec.temperature.start"] == "override"
    assert rc_to_curve.sources["schedule.terminal_spec.temperature.end"] == "default"
    assert rc_to_curve.sources["schedule.terminal_spec.temperature.curve"] == "default"
    assert rc_to_curve.sources["schedule.terminal_spec.temperature.endpoint_convention"] == "default"

    # Scalar base + override curve missing `start` -> CONFIG error
    with pytest.raises(HallucinationLabError) as ei_nostart:
        resolve_config(
            config=copy.deepcopy(cfg_scalar),
            overrides={"schedule": {"terminal_spec": {"temperature": {"end": 2.0}}}},
            operation="run",
        )
    assert ei_nostart.value.diagnostic.code == ErrorCode.CONFIG

    # Merged cross-field violation: base soft_weight start=0.0 + override curve="exponential" -> CONFIG
    with pytest.raises(HallucinationLabError) as ei_exp:
        resolve_config(
            config=copy.deepcopy(cfg),
            overrides={"schedule": {"terminal_spec": {"soft_weight": {"curve": "exponential"}}}},
            operation="run",
        )
    assert ei_exp.value.diagnostic.code == ErrorCode.CONFIG

    # Existing schedule.phases list-override semantics preserved
    new_phases = copy.deepcopy(cfg["schedule"]["phases"])
    new_phases[0]["temperature"] = {"start": 6.0}
    rc_list_ov = resolve_config(
        config=copy.deepcopy(cfg),
        overrides={"schedule": {"phases": new_phases}},
        operation="run",
    )
    assert dict(rc_list_ov.effective["schedule"]["phases"][0]["temperature"]) == {
        "start": 6.0,
        "end": 6.0,
        "curve": "linear",
        "endpoint_convention": "zero_to_one",
    }
    assert rc_list_ov.sources["schedule.phases[0].temperature.start"] == "override"
    assert rc_list_ov.sources["schedule.phases[0].temperature.end"] == "default"
    assert rc_list_ov.sources["schedule.phases[0].temperature.curve"] == "default"
    assert rc_list_ov.sources["schedule.phases[0].temperature.endpoint_convention"] == "default"


# ===========================================================================
# GROUP 2: True M4 Boundary Strict ScheduleState & RNGState Validation
# ===========================================================================


def test_v11_g2_persisted_schedule_and_rng_strict_types_on_real_snapshot(tmp_path: Path) -> None:
    """Real hash-resigned snapshot rejects malformed ScheduleState/RNGState before execution."""
    # Use root_seed=1, total_steps=3, commit_seq=1, recycle_count=0 so True==1, False==0, 1.0==1, 1.9->1, "3"->3
    # are genuine alias traps. Also use custom optimizer to ensure legal custom optimizer payloads remain allowed.
    cfg = make_compact_single_state_config(
        total_steps=3,
        eval_rng_policy="per_step",
        root_seed=1,
        eval_seed=1,
        optimizer_id="m4_fixture.obs_momentum",
        optimizer_version="1.0.0",
        optimizer_params={"learning_rate": 0.8, "beta": 0.2},
        optimizer_state_version=1,
        optimizer_restore_compatibility="m4_fixture.obs_momentum:v1",
    )
    cfg_path = write_toml_config(tmp_path / "g2.toml", cfg)
    base_run = tmp_path / "g2_base_run"
    ready_f = tmp_path / "g2.ready"
    release_f = tmp_path / "g2.release"

    proc = _spawn_worker_cli(
        [
            "run",
            "--config",
            str(cfg_path),
            "--output",
            str(base_run),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
            "--optimizer-impl",
            OBS_MOMENTUM_OPT_REF,
        ],
        adapter_spec={
            "adapter_shape": "loaded_params",
            "precision_preset": "fp32_verification",
            "pause_on_eager_call": 2,
            "ready_file": str(ready_f),
            "release_file": str(release_f),
            "barrier_timeout_s": 60.0,
        },
        tmp_dir=tmp_path,
    )
    try:
        _wait_for_file(ready_f, proc=proc)
        cp_rec = api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(base_run)}))
        assert cp_rec.request_status in (RequestStatus.ACCEPTED, RequestStatus.DONE)
        release_f.write_text("go\n", encoding="utf-8")
        out, err = proc.communicate(timeout=120.0)
        assert proc.returncode == 0, f"Worker failed rc={proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        fin = _parse_single_json(out)
        assert fin["run_status"] == RunStatus.COMPLETED.value
        assert fin["payload"]["num_commits"] == 4
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    snap_id = "snap_000001"
    ss_base = json.loads((base_run / "snapshots" / snap_id / "schedule_state.json").read_text(encoding="utf-8"))
    rs_base = json.loads((base_run / "snapshots" / snap_id / "rng_state.json").read_text(encoding="utf-8"))
    assert ss_base["version"] == 1
    assert ss_base["step_index"] == 1
    assert ss_base["total_steps"] == 3
    assert ss_base["recycle_count"] == 0
    assert rs_base["version"] == 1
    assert rs_base["root_seed"] == 1
    assert rs_base["step_index"] == 1

    exts = ExtensionBindings(
        opt_loss=ExtensionRef(PURE_HARD_LOSS_REF),
        optimizer=ExtensionRef(OBS_MOMENTUM_OPT_REF),
    )

    # 1. Positive control: valid snapshot (with custom optimizer state) passes read, check(resume), and cross-process resume
    base_before = snapshot_tree_hashes(base_run)
    bundle = hl_storage.load_and_verify_snapshot(run_dir=base_run, snapshot_id=snap_id)
    assert bundle.snapshot_id == snap_id

    a_pos = LoadedParamsShapedCpuAdapter()
    chk_pos = api.check(
        Request(operation="check", inputs={"target_operation": "resume", "run_dir": str(base_run), "snapshot_id": snap_id}),
        extensions=exts,
        adapter=a_pos,
    )
    assert chk_pos.request_status == RequestStatus.DONE
    assert a_pos._inner.call_count == 0

    child_pos = tmp_path / "g2_child_pos"
    p_res_pos = _run_worker_cli(
        [
            "resume",
            "--run-dir",
            str(base_run),
            "--snapshot-id",
            snap_id,
            "--output",
            str(child_pos),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
            "--optimizer-impl",
            OBS_MOMENTUM_OPT_REF,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
        tmp_dir=tmp_path,
    )
    assert p_res_pos.returncode == 0, f"Positive cross-process resume failed:\n{p_res_pos.stderr}"
    res_pos_doc = _parse_single_json(p_res_pos.stdout)
    assert res_pos_doc["run_status"] == RunStatus.COMPLETED.value
    assert res_pos_doc["payload"]["num_commits"] == 4
    assert snapshot_tree_hashes(base_run) == base_before

    # 2. Negative controls: individually inject malformed types/versions with FULL outer hash re-signing
    mutations: list[tuple[str, str, Any]] = [
        ("sched_step_1.9", "schedule_state.json", lambda d: d.__setitem__("step_index", 1.9)),
        ("sched_ver_1.0", "schedule_state.json", lambda d: d.__setitem__("version", 1.0)),
        ("sched_total_str3", "schedule_state.json", lambda d: d.__setitem__("total_steps", "3")),
        ("sched_recycle_false", "schedule_state.json", lambda d: d.__setitem__("recycle_count", False)),
        ("rng_ver_99", "rng_state.json", lambda d: d.__setitem__("version", 99)),
        ("rng_ver_1.0", "rng_state.json", lambda d: d.__setitem__("version", 1.0)),
        ("rng_derivation_bad", "rng_state.json", lambda d: d.__setitem__("derivation", "bogus_prng_v0")),
        ("rng_root_seed_true", "rng_state.json", lambda d: d.__setitem__("root_seed", True)),
        ("rng_step_1.0", "rng_state.json", lambda d: d.__setitem__("step_index", 1.0)),
    ]
    for tag, rel_name, mut_fn in mutations:
        d_mut = tmp_path / f"g2_mut_{tag}"
        shutil.copytree(base_run, d_mut)
        target_f = d_mut / "snapshots" / snap_id / rel_name
        doc = json.loads(target_f.read_text(encoding="utf-8"))
        mut_fn(doc)
        target_f.write_bytes((json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        _resign_snapshot_and_manifest(d_mut, snap_id)
        mut_before = snapshot_tree_hashes(d_mut)

        # (a) storage.load_and_verify_snapshot rejects INTEGRITY directly at M4 read boundary
        with pytest.raises(HallucinationLabError) as ei_load:
            hl_storage.load_and_verify_snapshot(run_dir=d_mut, snapshot_id=snap_id)
        assert ei_load.value.diagnostic.code == ErrorCode.INTEGRITY, f"[{tag}/load] got {ei_load.value.diagnostic}"

        # (b) api.check(resume) rejects INTEGRITY before model execution
        a_chk = LoadedParamsShapedCpuAdapter()
        with pytest.raises(HallucinationLabError) as ei_chk:
            api.check(
                Request(operation="check", inputs={"target_operation": "resume", "run_dir": str(d_mut), "snapshot_id": snap_id}),
                extensions=exts,
                adapter=a_chk,
            )
        assert ei_chk.value.diagnostic.code == ErrorCode.INTEGRITY, f"[{tag}/check] got {ei_chk.value.diagnostic}"
        assert a_chk._inner.call_count == 0

        # (c) api.resume rejects INTEGRITY before claiming output_dir or executing model/optimizer
        a_res = LoadedParamsShapedCpuAdapter()
        out_res = tmp_path / f"g2_resumed_fail_{tag}"
        with pytest.raises(HallucinationLabError) as ei_res:
            api.resume(
                Request(operation="resume", inputs={"run_dir": str(d_mut), "snapshot_id": snap_id, "output_dir": str(out_res)}),
                extensions=exts,
                adapter=a_res,
            )
        assert ei_res.value.diagnostic.code == ErrorCode.INTEGRITY, f"[{tag}/resume] got {ei_res.value.diagnostic}"
        assert a_res._inner.call_count == 0
        assert not out_res.exists()
        assert snapshot_tree_hashes(d_mut) == mut_before


# ===========================================================================
# GROUP 3: Real POSIX Raw-Byte Surrogateescape Paths (CLI JSON & Export)
# ===========================================================================


def test_v11_g3_posix_surrogateescape_path_cli_json_and_export(tmp_path: Path) -> None:
    """Real POSIX raw-byte paths round-trip valid UTF-8 JSON in CLI and export cleanly."""
    surr_run_name = os.fsdecode(b"run_\x80")
    surr_w_name = os.fsdecode(b"weights_\x80.bin")
    surr_exp_json = tmp_path / os.fsdecode(b"exp_json_\x80")
    surr_exp_md = tmp_path / os.fsdecode(b"exp_md_\x80")
    surr_exp_cli = tmp_path / os.fsdecode(b"exp_cli_\x80")

    surr_run_dir = tmp_path / surr_run_name
    surr_weights = tmp_path / surr_w_name
    surr_weights.write_bytes(b"weights")
    assert os.fsencode(str(surr_run_dir)).endswith(b"run_\x80")
    assert os.fsencode(str(surr_weights)).endswith(b"weights_\x80.bin")

    # 1. Real 1-step CPU job at surrogateescape run_dir with surrogateescape weights_path in resolved_config
    cfg = make_compact_single_state_config(total_steps=1, weights_path=str(surr_weights), root_seed=17)
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    rec_run = api.run(
        Request(operation="run", inputs={"output_dir": str(surr_run_dir)}, config=cfg),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_run.run_status == RunStatus.COMPLETED
    expected_run_dir = str(surr_run_dir.resolve())
    expected_weights = str(surr_weights.resolve())
    src_before = snapshot_tree_hashes(surr_run_dir)

    # Python status returns exact surrogateescape run_dir
    st_api = api.status(Request(operation="status", inputs={"run_dir": str(surr_run_dir)}))
    assert st_api.run_status == RunStatus.COMPLETED
    assert st_api.payload["run_dir"] == expected_run_dir

    # 2. In-process cli.main on BOTH UTF-8 errors="strict" and errors="surrogateescape" streams
    for err_mode in ("strict", "surrogateescape"):
        out_buf = io.BytesIO()
        err_buf = io.BytesIO()
        out_txt = io.TextIOWrapper(out_buf, encoding="utf-8", errors=err_mode)
        err_txt = io.TextIOWrapper(err_buf, encoding="utf-8", errors=err_mode)
        rc = cli.main(["status", "--run-dir", str(surr_run_dir)], stdout=out_txt, stderr=err_txt)
        out_txt.flush()
        err_txt.flush()
        raw_out = out_buf.getvalue()
        raw_err = err_buf.getvalue()
        assert rc == 0, f"[errors={err_mode}] expected rc=0, got {rc}, stderr={raw_err!r}"
        assert raw_err == b""
        assert b"\x80" not in raw_out, f"[errors={err_mode}] raw non-UTF8 byte 0x80 leaked into CLI stdout"
        decoded = raw_out.decode("utf-8", errors="strict")
        parsed = json.loads(decoded)
        assert parsed["request_status"] == RequestStatus.DONE.value
        assert parsed["run_status"] == RunStatus.COMPLETED.value
        assert parsed["payload"]["run_dir"] == expected_run_dir

    # 3. Real OS subprocess CLI status and check(status) with raw-byte argv
    for sub_args in (
        ["status", "--run-dir", os.fsencode(str(surr_run_dir))],
        ["check", "--operation", "status", "--run-dir", os.fsencode(str(surr_run_dir))],
    ):
        p_sub = _run_real_cli_bytes(sub_args, tmp_dir=tmp_path)
        assert p_sub.returncode == 0, f"Subprocess CLI failed rc={p_sub.returncode}: {p_sub.stderr!r}"
        assert p_sub.stderr == b""
        assert b"\x80" not in p_sub.stdout
        sub_doc = json.loads(p_sub.stdout.decode("utf-8", errors="strict"))
        assert sub_doc["request_status"] == RequestStatus.DONE.value
        if sub_args[0] == "status":
            assert sub_doc["payload"]["run_dir"] == expected_run_dir
        else:
            assert sub_doc["payload"]["run_summary"]["run_dir"] == expected_run_dir

    # 4. Full JSON and Markdown export (API + real OS subprocess CLI) with strict UTF-8 & hash verification
    def _verify_export_dir(exp_dir: Path, *, expect_markdown: bool) -> None:
        exp_manifest_raw = (exp_dir / "export_manifest.json").read_bytes()
        assert b"\x80" not in exp_manifest_raw
        exp_manifest = json.loads(exp_manifest_raw.decode("utf-8", errors="strict"))
        assert exp_manifest["format"] == ("markdown" if expect_markdown else "json")

        for rel, expected_sha in exp_manifest["file_hashes"].items():
            raw = (exp_dir / rel).read_bytes()
            assert _sha256_bytes(raw) == expected_sha, f"Export hash mismatch for {rel}"
            if rel.endswith((".json", ".md")):
                assert b"\x80" not in raw, f"Raw non-UTF8 byte 0x80 leaked in {rel}"
                raw.decode("utf-8", errors="strict")

        rc_raw = (exp_dir / "resolved_config.json").read_bytes()
        rc_doc = json.loads(rc_raw.decode("utf-8", errors="strict"))
        assert rc_doc["effective"]["model"]["weights_path"] == expected_weights
        if expect_markdown:
            assert "report.md" in exp_manifest["file_hashes"]
            assert (exp_dir / "report.md").is_file()

    rec_exp_json = api.export(
        Request(operation="export", inputs={"run_dir": str(surr_run_dir), "output_dir": str(surr_exp_json), "format": "json"})
    )
    assert rec_exp_json.request_status == RequestStatus.DONE
    _verify_export_dir(surr_exp_json, expect_markdown=False)

    rec_exp_md = api.export(
        Request(operation="export", inputs={"run_dir": str(surr_run_dir), "output_dir": str(surr_exp_md), "format": "markdown"})
    )
    assert rec_exp_md.request_status == RequestStatus.DONE
    _verify_export_dir(surr_exp_md, expect_markdown=True)

    p_exp_cli = _run_real_cli_bytes(
        [
            "export",
            "--run-dir",
            os.fsencode(str(surr_run_dir)),
            "--format",
            "markdown",
            "--output",
            os.fsencode(str(surr_exp_cli)),
        ],
        tmp_dir=tmp_path,
    )
    assert p_exp_cli.returncode == 0, f"CLI export failed rc={p_exp_cli.returncode}: {p_exp_cli.stderr!r}"
    assert p_exp_cli.stderr == b""
    assert b"\x80" not in p_exp_cli.stdout
    exp_cli_doc = json.loads(p_exp_cli.stdout.decode("utf-8", errors="strict"))
    assert exp_cli_doc["request_status"] == RequestStatus.DONE.value
    assert exp_cli_doc["payload"]["output_dir"] == str(surr_exp_cli.resolve())
    _verify_export_dir(surr_exp_cli, expect_markdown=True)

    # Source run directory completely untouched
    assert snapshot_tree_hashes(surr_run_dir) == src_before

    # 5. Positive control: normal Unicode + space path succeeds end-to-end
    uni_run_dir = tmp_path / "run α β space"
    uni_weights = tmp_path / "weights α.bin"
    uni_weights.write_bytes(b"weights")
    uni_exp_md = tmp_path / "exp α β space"
    cfg_uni = make_compact_single_state_config(total_steps=1, weights_path=str(uni_weights), root_seed=19)
    rec_uni = api.run(
        Request(operation="run", inputs={"output_dir": str(uni_run_dir)}, config=cfg_uni),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_uni.run_status == RunStatus.COMPLETED
    p_uni_st = _run_real_cli_bytes(["status", "--run-dir", str(uni_run_dir)], tmp_dir=tmp_path)
    assert p_uni_st.returncode == 0
    uni_st_doc = json.loads(p_uni_st.stdout.decode("utf-8", errors="strict"))
    assert uni_st_doc["payload"]["run_dir"] == str(uni_run_dir.resolve())
    rec_uni_exp = api.export(
        Request(operation="export", inputs={"run_dir": str(uni_run_dir), "output_dir": str(uni_exp_md), "format": "markdown"})
    )
    assert rec_uni_exp.request_status == RequestStatus.DONE
    uni_rc_doc = json.loads((uni_exp_md / "resolved_config.json").read_bytes().decode("utf-8", errors="strict"))
    assert uni_rc_doc["effective"]["model"]["weights_path"] == str(uni_weights.resolve())
