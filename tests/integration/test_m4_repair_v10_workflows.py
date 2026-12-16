"""Independent M4 repair-v10 cross-module integration tests.

Validates all 6 v10 integration regression groups through real
public Python API, unmodified CLI (`python -B -m hallucination_lab`), real `-P`
script drivers, and real `cli_worker` subprocesses using synthetic CPU fixtures
(CPU-only, <=2 threads, zero AF3 weights/GPU, zero writes outside `tmp_path`):

  G1. Public CONFIG_SCHEMA default immutability & cross-request isolation
  G2. Collision-free canonical provenance (`[A-Za-z0-9_-]+` dot-joined, others
      `["JSON-escaped"]`, array `[int]`) across API, TOML & CLI
  G3. OS path legality classification (`USAGE`/`CONFIG`/`READ`, never `INTERNAL`),
      unmasked base-config invalid paths, and legal Unicode/space/PathLike controls
  G4. Same-stage lexical ordering: USAGE envelope+inputs & extensions.resolve
      explicit dual-loss (`eval.loss` < `loss`) vs omitted-eval default (`loss`)
  G5. Real CPU run on-disk DONE checkpoint `snapshot_id` <-> `commit_seq`
      consistency (preserving early snapshots and optional/None `commit_seq`)
  G6. Non-`-c` / `-P` safe-path driver under conflicting `cwd`: real `sys.path`
      extension completes `run`+`checkpoint`+cross-process `resume`; `cwd`
      `spec_from_file_location` shadow cannot masquerade as locatable; post-
      `site-packages` `sys.path` order preserved
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import pytest

from hallucination_lab import (
    CONFIG_SCHEMA,
    api,
    config as hl_config,
    contracts as hl_contracts,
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
    validate_committed_manifest_semantics,
)
from tests.m4_fixtures.adapter import ContractCpuAdapter, LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import (
    assert_diagnostic_redacted,
    make_compact_single_state_config,
    snapshot_tree_hashes,
    write_toml_config,
)
from tests.m4_fixtures.extensions import make_pure_hard_loss

SOURCE_DIR = Path(__file__).resolve().parents[2]
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"
PURE_HARD_MAX_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_maximize_loss"


# ---------------------------------------------------------------------------
# Subprocess, manifest, and CPU fixture helpers (<=2 threads, pure CPU)
# ---------------------------------------------------------------------------


def _cpu_subprocess_env(
    *,
    extra_pythonpath: list[Path] | None = None,
    tmp_dir: Path | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    active_pkg_parent = str(Path(hl_config.__file__).resolve().parents[1])
    parts: list[str] = [active_pkg_parent, str(SOURCE_DIR)]
    if extra_pythonpath:
        parts.extend(str(p) for p in extra_pythonpath)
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


def _run_real_cli(
    args: list[str],
    *,
    cwd: Path | None = None,
    extra_pythonpath: list[Path] | None = None,
    tmp_dir: Path | None = None,
    timeout: float = 90.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-m", "hallucination_lab", *args],
        cwd=str(SOURCE_DIR if cwd is None else cwd),
        env=_cpu_subprocess_env(extra_pythonpath=extra_pythonpath, tmp_dir=tmp_dir),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _spawn_worker_cli(
    cli_args: list[str],
    *,
    adapter_spec: Mapping[str, Any],
    extra_pythonpath: list[Path] | None = None,
    cwd: Path | None = None,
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
        cwd=str(SOURCE_DIR if cwd is None else cwd),
        env=_cpu_subprocess_env(extra_pythonpath=extra_pythonpath, tmp_dir=tmp_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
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


def _assert_deep_immutable(val: Any, path: str) -> None:
    assert not isinstance(val, (dict, list, set, bytearray)), (
        f"CONFIG_SCHEMA[{path!r}].default contains mutable {type(val).__name__}: {val!r}"
    )
    if isinstance(val, Mapping):
        for k, v in val.items():
            _assert_deep_immutable(v, f"{path}[{k!r}]")
    elif isinstance(val, tuple):
        for i, item in enumerate(val):
            _assert_deep_immutable(item, f"{path}[{i}]")


# ===========================================================================
# GROUP 1: Public CONFIG_SCHEMA Default Immutability & Cross-Request Isolation
# ===========================================================================


def test_v10_g1_schema_defaults_cross_request_isolation_and_immutability(tmp_path: Path) -> None:
    """CONFIG_SCHEMA defaults are deeply immutable and cannot pollute later requests."""
    for path, spec in CONFIG_SCHEMA.items():
        if spec.has_default:
            _assert_deep_immutable(spec.default, path)

    # Fresh subprocess verifies mutation attempts fail AND identical requests keep exact values/digests.
    probe_code = """
import copy
from hallucination_lab import CONFIG_SCHEMA, api, resolve_config
from hallucination_lab.contracts import ExtensionBindings, ExtensionRef, Request
from tests.m4_fixtures.adapter import ContractCpuAdapter
from tests.m4_fixtures.configs import make_compact_single_state_config

for bad_key in ("loss.params", "eval.loss.params", "optimizer.params"):
    try:
        CONFIG_SCHEMA[bad_key].default["polluted"] = 4
    except TypeError:
        pass
    else:
        raise AssertionError(f"Expected TypeError mutating CONFIG_SCHEMA[{bad_key!r}].default")

try:
    CONFIG_SCHEMA["problem.aa_alphabet"].default[0] = "Z"
except TypeError:
    pass
else:
    raise AssertionError("Expected TypeError mutating CONFIG_SCHEMA['problem.aa_alphabet'].default")

cfg = make_compact_single_state_config(
    total_steps=2,
    eval_loss={"id": "m4_fixture.pure_hard_max_loss", "version": "1.0.0"},
    optimizer_id="m4_fixture.obs_momentum",
    optimizer_version="1.0.0",
    optimizer_state_version=1,
    optimizer_restore_compatibility="m4_fixture.obs_momentum:v1",
)
cfg["loss"].pop("params", None)
cfg["eval"]["loss"].pop("params", None)
cfg["optimizer"].pop("params", None)
cfg["problem"].pop("aa_alphabet", None)

r1 = resolve_config(config=copy.deepcopy(cfg), operation="run")
r2 = resolve_config(config=copy.deepcopy(cfg), operation="run")
assert r1.config_digest == r2.config_digest
assert dict(r1.effective["loss"]["params"]) == {}
assert dict(r1.effective["eval"]["loss"]["params"]) == {}
assert dict(r1.effective["optimizer"]["params"]) == {}
assert tuple(r1.effective["problem"]["aa_alphabet"]) == tuple(CONFIG_SCHEMA["problem.aa_alphabet"].default)
assert r1.sources["loss.params"] == "default"
assert r1.sources["eval.loss.params"] == "default"
assert r1.sources["problem.aa_alphabet"] == "default"

# Caller mutating original mapping after resolve_config cannot mutate r1 or pollute api.check
cfg_mut = copy.deepcopy(cfg)
r_iso = resolve_config(config=cfg_mut, operation="run")
cfg_mut["loss"]["params"] = {"leaked": 99}
assert dict(r_iso.effective["loss"]["params"]) == {}

exts = ExtensionBindings(
    opt_loss=ExtensionRef("tests.m4_fixtures.extensions:make_pure_hard_loss"),
    eval_loss=ExtensionRef("tests.m4_fixtures.extensions:make_pure_hard_maximize_loss"),
    optimizer=ExtensionRef("tests.m4_fixtures.extensions:make_obs_momentum_optimizer"),
)
chk1 = api.check(
    Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg)),
    extensions=exts,
    adapter=ContractCpuAdapter(),
)
chk2 = api.check(
    Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg)),
    extensions=exts,
    adapter=ContractCpuAdapter(),
)
assert chk1.payload["resolved_config"]["config_digest"] == chk2.payload["resolved_config"]["config_digest"]
assert chk1.payload["resolved_config"]["effective"]["loss"]["params"] == {}
print("G1_FRESH_PROC_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe_code],
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(tmp_dir=tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"G1 fresh-proc check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "G1_FRESH_PROC_OK" in proc.stdout


# ===========================================================================
# GROUP 2: Arbitrary Legal Key Provenance Without Collisions (API + TOML + CLI)
# ===========================================================================


def test_v10_g2_arbitrary_key_provenance_collision_free_api_and_cli(tmp_path: Path) -> None:
    """Dotted/bracket/quoted/space keys preserve effective values & exact canonical provenance."""
    # 1. Forward + reverse dotted-key vs nested mapping collision
    cfg_dot = make_compact_single_state_config(total_steps=2, loss_params={"g.p": 2, "g": {"p": 1}})
    r_fwd = resolve_config(config=copy.deepcopy(cfg_dot), overrides={"loss": {"params": {"g": {"p": 4}}}}, operation="run")
    assert r_fwd.effective["loss"]["params"]["g.p"] == 2
    assert r_fwd.effective["loss"]["params"]["g"]["p"] == 4
    assert r_fwd.sources['loss.params["g.p"]'] == "config"
    assert r_fwd.sources["loss.params.g.p"] == "override"

    r_rev = resolve_config(config=copy.deepcopy(cfg_dot), overrides={"loss": {"params": {"g.p": 9}}}, operation="run")
    assert r_rev.effective["loss"]["params"]["g.p"] == 9
    assert r_rev.effective["loss"]["params"]["g"]["p"] == 1
    assert r_rev.sources['loss.params["g.p"]'] == "override"
    assert r_rev.sources["loss.params.g.p"] == "config"

    # 2. Bracket, array-like, quote/backslash, and whitespace keys
    q_key = 'q"\\k'
    cfg_special = make_compact_single_state_config(
        total_steps=2,
        loss_params={
            "a[0].b": 1,
            "a[0]": {"b": 2},
            "a": [10],
            q_key: 3,
            "space key": 5,
        },
        eval_loss={
            "id": "m4_fixture.pure_hard_max_loss",
            "version": "1.0.0",
            "direction": "maximize",
            "comparability_scope": "m4_fixture.pure_hard_max_v1",
            "params": {"g.p": 2, "g": {"p": 1}},
        },
        optimizer_id="m4_fixture.custom_opt",
        optimizer_version="1.0.0",
        optimizer_params={"k.v": 5, "k": {"v": 6}},
    )
    r_sp = resolve_config(
        config=copy.deepcopy(cfg_special),
        overrides={
            "loss": {"params": {"a[0]": {"b": 9}, "a": [20], q_key: 30}},
            "eval": {"loss": {"params": {"g": {"p": 8}}}},
            "optimizer": {"params": {"k": {"v": 9}}},
        },
        operation="run",
    )
    eff_lp = r_sp.effective["loss"]["params"]
    assert eff_lp["a[0].b"] == 1
    assert eff_lp["a[0]"]["b"] == 9
    assert list(eff_lp["a"]) == [20]
    assert eff_lp[q_key] == 30
    assert eff_lp["space key"] == 5

    q_src_key = f"loss.params[{json.dumps(q_key, ensure_ascii=True)}]"
    assert r_sp.sources['loss.params["a[0].b"]'] == "config"
    assert r_sp.sources['loss.params["a[0]"].b'] == "override"
    assert r_sp.sources["loss.params.a"] == "override"
    assert r_sp.sources[q_src_key] == "override"
    assert r_sp.sources['loss.params["space key"]'] == "config"
    assert r_sp.sources['eval.loss.params["g.p"]'] == "config"
    assert r_sp.sources["eval.loss.params.g.p"] == "override"
    assert r_sp.sources['optimizer.params["k.v"]'] == "config"
    assert r_sp.sources["optimizer.params.k.v"] == "override"

    # 3. End-to-end UTF-8 TOML + real CLI check --set parity
    dummy_weights = tmp_path / "dummy_weights.bin"
    dummy_weights.write_bytes(b"weights")
    toml_cfg = make_compact_single_state_config(
        total_steps=2,
        loss_params={"g.p": 2, "g": {"p": 1}, "a[0].b": 7},
        weights_path=str(dummy_weights),
    )
    toml_path = write_toml_config(tmp_path / "g2_dotted.toml", toml_cfg)
    p_cli = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_path),
            "--set",
            "loss.params.g.p=4",
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
        tmp_dir=tmp_path,
    )
    assert p_cli.returncode == 0, f"CLI check failed:\nSTDOUT:\n{p_cli.stdout}\nSTDERR:\n{p_cli.stderr}"
    rec = _parse_single_json(p_cli.stdout)
    rc_doc = rec["payload"]["resolved_config"]
    assert rc_doc["effective"]["loss"]["params"] == {"a[0].b": 7, "g": {"p": 4}, "g.p": 2}
    assert rc_doc["sources"]['loss.params["g.p"]'] == "config"
    assert rc_doc["sources"]['loss.params["a[0].b"]'] == "config"
    assert rc_doc["sources"]["loss.params.g.p"] == "override"

    # 4. Mutually exclusive problem.init_vars <-> problem.init_vars_path pruning with dotted/bracketed var_ids
    cfg_iv = make_compact_single_state_config(total_steps=2)
    cfg_iv["problem"]["design_vars"] = {"v.a": 2, "v[0]": 2}
    cfg_iv["problem"]["init_sequences"] = {"v.a": "AA", "v[0]": "CC"}
    cfg_iv["problem"]["states"][0]["design_bindings"] = [
        {"var_id": "v.a", "var_indices": [0, 1], "chain_id": "A", "residue_indices": [2, 3]},
        {"var_id": "v[0]", "var_indices": [0, 1], "chain_id": "A", "residue_indices": [4, 5]},
    ]
    cfg_iv["problem"]["init_mode"] = "explicit"
    cfg_iv["problem"]["init_vars"] = {
        "v.a": [[0.0] * 20 for _ in range(2)],
        "v[0]": [[0.0] * 20 for _ in range(2)],
    }
    r_iv_base = resolve_config(config=copy.deepcopy(cfg_iv), operation="run")
    assert r_iv_base.sources['problem.init_vars["v.a"]'] == "config"
    assert r_iv_base.sources['problem.init_vars["v[0]"]'] == "config"

    r_iv_clear = resolve_config(
        config=copy.deepcopy(cfg_iv),
        overrides={"problem": {"init_vars_path": str(dummy_weights)}},
        operation="run",
    )
    assert r_iv_clear.effective["problem"]["init_vars"] is None
    assert r_iv_clear.sources["problem.init_vars"] == "override"
    assert r_iv_clear.sources["problem.init_vars_path"] == "override"
    assert not any(k.startswith("problem.init_vars[") or k.startswith("problem.init_vars.") for k in r_iv_clear.sources)


# ===========================================================================
# GROUP 3: OS Path Legality, No INTERNAL on NUL, Unmasked Base Config Paths
# ===========================================================================


def test_v10_g3_nul_and_invalid_path_classification_and_unmasked_base_config(tmp_path: Path) -> None:
    """NUL paths yield USAGE/CONFIG (never INTERNAL), base errors unmasked, legal paths preserved."""
    # 1. CLI --set with TOML NUL escape -> CONFIG (exit 2), field=model.weights_path, never INTERNAL
    p_cli_nul = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            "examples/custom_extensions.toml",
            "--set",
            'model.weights_path="bad\\u0000path"',
        ],
        tmp_dir=tmp_path,
    )
    assert p_cli_nul.returncode == 2, f"Expected exit 2 CONFIG, got rc={p_cli_nul.returncode}: {p_cli_nul.stderr}"
    assert p_cli_nul.stdout.strip() == ""
    err_cli = _parse_single_json(p_cli_nul.stderr)["error"]
    assert err_cli["code"] == ErrorCode.CONFIG.value
    assert err_cli["phase"] == "config.overrides"
    assert err_cli["field"] == "model.weights_path"
    assert_diagnostic_redacted(err_cli, forbidden_substrings=("bad\x00path", "bad\\u0000path"))

    # 2. Python API input paths with NUL -> Stage 1 USAGE (exit 2), exact inputs.<field>, never INTERNAL/READ/DEST
    api_nul_cases: list[tuple[str, Any, str]] = [
        ("status.run_dir", lambda: api.status(Request(operation="status", inputs={"run_dir": "bad\x00dir"})), "inputs.run_dir"),
        (
            "check(status).run_dir",
            lambda: api.check(Request(operation="check", inputs={"target_operation": "status", "run_dir": "bad\x00dir"})),
            "inputs.run_dir",
        ),
        (
            "checkpoint.run_dir",
            lambda: api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": "bad\x00dir"})),
            "inputs.run_dir",
        ),
        ("stop.run_dir", lambda: api.stop(Request(operation="stop", inputs={"run_dir": "bad\x00dir"})), "inputs.run_dir"),
        (
            "export.run_dir",
            lambda: api.export(Request(operation="export", inputs={"run_dir": "bad\x00dir", "output_dir": str(tmp_path / "x")})),
            "inputs.run_dir",
        ),
        (
            "export.output_dir",
            lambda: api.export(Request(operation="export", inputs={"run_dir": str(tmp_path / "missing"), "output_dir": "bad\x00out"})),
            "inputs.output_dir",
        ),
        (
            "run.config_path",
            lambda: api.run(Request(operation="run", inputs={"config_path": "bad\x00.toml", "output_dir": str(tmp_path / "x")})),
            "inputs.config_path",
        ),
        (
            "run.output_dir",
            lambda: api.run(Request(operation="run", inputs={"config_path": str(tmp_path / "missing.toml"), "output_dir": "bad\x00out"})),
            "inputs.output_dir",
        ),
        (
            "check(run).base_dir",
            lambda: api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "run", "base_dir": "bad\x00base"},
                    config=make_compact_single_state_config(total_steps=2),
                ),
                adapter=ContractCpuAdapter(),
            ),
            "inputs.base_dir",
        ),
        (
            "score.candidate_path",
            lambda: api.score(
                Request(
                    operation="score",
                    inputs={"candidate_path": "bad\x00.json", "config_path": "examples/custom_extensions.toml"},
                )
            ),
            "inputs.candidate_path",
        ),
        (
            "resume.snapshot_ref",
            lambda: api.resume(Request(operation="resume", inputs={"snapshot_ref": "bad\x00snap", "output_dir": str(tmp_path / "x")})),
            "inputs.snapshot_ref",
        ),
    ]
    for label, fn, expected_field in api_nul_cases:
        with pytest.raises(HallucinationLabError) as ei:
            fn()
        diag = ei.value.diagnostic
        assert diag.code == ErrorCode.USAGE, f"[{label}] expected USAGE, got {diag}"
        assert diag.field == expected_field, f"[{label}] expected {expected_field}, got {diag}"

    with pytest.raises(HallucinationLabError) as ei_bd:
        resolve_config(config=make_compact_single_state_config(total_steps=2), base_dir="bad\x00dir", operation="run")
    assert ei_bd.value.diagnostic.code == ErrorCode.USAGE
    assert ei_bd.value.diagnostic.field == "base_dir"

    # 3. Base config invalid NUL paths CANNOT be masked by overrides (mapping, TOML, CLI)
    valid_file = tmp_path / "valid_weights.bin"
    valid_file.write_bytes(b"ok")

    cfg_base_nul = make_compact_single_state_config(total_steps=2, weights_path="bad\x00base")
    for ov in (None, {"model": {"weights_path": None}}, {"model": {"weights_path": str(valid_file)}}):
        with pytest.raises(HallucinationLabError) as ei_m:
            resolve_config(config=copy.deepcopy(cfg_base_nul), overrides=ov, operation="run")
        assert ei_m.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_m.value.diagnostic.phase == "config.base"
        assert ei_m.value.diagnostic.field == "model.weights_path"

    base_nul_toml = write_toml_config(tmp_path / "base_nul.toml", cfg_base_nul)
    with pytest.raises(HallucinationLabError) as ei_t:
        resolve_config(config_path=base_nul_toml, overrides={"model": {"weights_path": None}}, operation="run")
    assert ei_t.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_t.value.diagnostic.phase == "config.base"
    assert ei_t.value.diagnostic.field == "model.weights_path"

    p_cli_mask = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(base_nul_toml),
            "--set",
            "model.weights_path=null",
        ],
        tmp_dir=tmp_path,
    )
    assert p_cli_mask.returncode == 2
    err_mask = _parse_single_json(p_cli_mask.stderr)["error"]
    assert err_mask["code"] == ErrorCode.CONFIG.value
    assert err_mask["phase"] == "config.base"
    assert err_mask["field"] == "model.weights_path"

    cfg_iv_nul = make_compact_single_state_config(total_steps=2)
    cfg_iv_nul["problem"]["init_mode"] = "explicit"
    cfg_iv_nul["problem"]["init_vars_path"] = "bad\x00iv.npz"
    with pytest.raises(HallucinationLabError) as ei_iv:
        resolve_config(
            config=cfg_iv_nul,
            overrides={"problem": {"init_mode": "random", "init_vars_path": None}},
            operation="run",
        )
    assert ei_iv.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_iv.value.diagnostic.phase == "config.base"
    assert ei_iv.value.diagnostic.field == "problem.init_vars_path"

    cfg_tpl_nul = make_compact_single_state_config(total_steps=2, template_mmcif_path="bad\x00tpl.cif")
    cfg_clean = make_compact_single_state_config(total_steps=2)
    with pytest.raises(HallucinationLabError) as ei_tpl:
        resolve_config(
            config=cfg_tpl_nul,
            overrides={"problem": {"states": cfg_clean["problem"]["states"]}},
            operation="run",
        )
    assert ei_tpl.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_tpl.value.diagnostic.phase == "config.base"
    assert ei_tpl.value.diagnostic.field == "problem.states[0].chains[0].templates[0].mmcif_path"

    # 4. Positive controls: legal Unicode, spaces, brackets, and os.PathLike preserved (no over-broad blacklist)
    uni_dir = tmp_path / "dir α [1] space"
    uni_dir.mkdir(parents=True)
    uni_weights = uni_dir / "weights β.bin"
    uni_weights.write_bytes(b"ok")
    cfg_uni = make_compact_single_state_config(total_steps=2, weights_path=uni_weights)  # type: ignore[arg-type]
    rc_uni = resolve_config(config=copy.deepcopy(cfg_uni), base_dir=uni_dir, operation="run")
    assert Path(rc_uni.effective["model"]["weights_path"]) == uni_weights.resolve()

    cfg_uni_toml_data = make_compact_single_state_config(total_steps=2, weights_path=str(uni_weights))
    uni_toml = write_toml_config(uni_dir / "config α.toml", cfg_uni_toml_data)
    p_cli_uni = _run_real_cli(
        ["check", "--operation", "run", "--config", str(uni_toml), "--loss-impl", PURE_HARD_LOSS_REF],
        tmp_dir=tmp_path,
    )
    assert p_cli_uni.returncode == 0, f"Legal Unicode/space path rejected:\n{p_cli_uni.stderr}"


# ===========================================================================
# GROUP 4: Same-Stage Ordering (USAGE Envelope+Inputs & extensions.resolve)
# ===========================================================================


def test_v10_g4_same_stage_ordering_usage_envelope_and_extensions_resolve(tmp_path: Path) -> None:
    """USAGE merges envelope+inputs lexically; extensions.resolve sorts explicit eval.loss < loss."""
    # 1. Stage 1 USAGE envelope + inputs unified lexical ordering
    req_st = Request(operation="status", inputs={"run_dir": 42}, overrides=None)  # type: ignore[arg-type]
    with pytest.raises(HallucinationLabError) as ei_st:
        api.status(req_st)
    assert ei_st.value.diagnostic.code == ErrorCode.USAGE
    assert ei_st.value.diagnostic.field == "inputs.run_dir"

    collected = api.collect_request_usage_errors(req_st, expected_operation="status")
    assert [k for k, _ in collected] == ["inputs.run_dir", "overrides"]

    for label, req, expected_field in (
        (
            "check(status)",
            Request(operation="check", inputs={"target_operation": "status", "run_dir": 42}, overrides=None),  # type: ignore[arg-type]
            "inputs.run_dir",
        ),
        (
            "export",
            Request(operation="export", inputs={"run_dir": 42, "output_dir": 99}, overrides=None),  # type: ignore[arg-type]
            "inputs.output_dir",
        ),
        (
            "run",
            Request(operation="run", inputs={"config_path": "", "output_dir": ""}, config={}, overrides=None),  # type: ignore[arg-type]
            "inputs.config_path",
        ),
        (
            "config_before_inputs",
            Request(operation="status", inputs={"run_dir": 42}, config=None, overrides=None),  # type: ignore[arg-type]
            "config",
        ),
        (
            "inputs_non_mapping",
            Request(operation="status", inputs=None, overrides=None),  # type: ignore[arg-type]
            "inputs",
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            api.execute(req)
        assert ei.value.diagnostic.code == ErrorCode.USAGE, f"[{label}] got {ei.value.diagnostic}"
        assert ei.value.diagnostic.field == expected_field, f"[{label}] expected {expected_field}, got {ei.value.diagnostic}"

    # CLI parity for Stage 1 USAGE ordering
    p_cli_u = _run_real_cli(["check", "--operation", "status", "--run-dir=", "--set", "bad"], tmp_dir=tmp_path)
    assert p_cli_u.returncode == 2
    err_u = _parse_single_json(p_cli_u.stderr)["error"]
    assert err_u["code"] == ErrorCode.USAGE.value
    assert err_u["field"] == "inputs.run_dir"

    # 2. Stage 4 extensions.resolve: explicit [loss] + explicit [eval.loss] vs omitted [eval.loss] default
    dummy_weights = tmp_path / "g4_weights.bin"
    dummy_weights.write_bytes(b"weights")
    adapter = ContractCpuAdapter()

    cfg_dual = make_compact_single_state_config(
        total_steps=2,
        weights_path=str(dummy_weights),
        eval_loss={
            "id": "m4_fixture.pure_hard_max_loss",
            "version": "1.0.0",
            "direction": "maximize",
            "comparability_scope": "m4_fixture.pure_hard_max_v1",
        },
    )
    # API: explicit dual-loss missing both impls -> eval.loss beats loss
    with pytest.raises(HallucinationLabError) as ei_dual:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_dual)), adapter=adapter)
    assert ei_dual.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_dual.value.diagnostic.phase == "extensions.resolve"
    assert ei_dual.value.diagnostic.field == "eval.loss"

    # CLI: same explicit dual-loss TOML (with readable weights_path so CLI reaches extensions.resolve) -> eval.loss
    dual_toml = write_toml_config(tmp_path / "g4_dual.toml", cfg_dual)
    p_cli_dual = _run_real_cli(["check", "--operation", "run", "--config", str(dual_toml)], tmp_dir=tmp_path)
    assert p_cli_dual.returncode == 4, f"Expected CONTRACT rc=4, got {p_cli_dual.returncode}: {p_cli_dual.stderr}"
    err_dual_cli = _parse_single_json(p_cli_dual.stderr)["error"]
    assert err_dual_cli["code"] == ErrorCode.CONTRACT.value
    assert err_dual_cli["phase"] == "extensions.resolve"
    assert err_dual_cli["field"] == "eval.loss"

    # Explicit dual-loss + missing custom optimizer -> still eval.loss
    cfg_tri = copy.deepcopy(cfg_dual)
    cfg_tri["optimizer"] = {"id": "m4_fixture.custom_opt", "version": "1.0.0", "state_version": 1, "params": {}}
    with pytest.raises(HallucinationLabError) as ei_tri:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=cfg_tri), adapter=adapter)
    assert ei_tri.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_tri.value.diagnostic.phase == "extensions.resolve"
    assert ei_tri.value.diagnostic.field == "eval.loss"

    # Explicit dual-loss with ONLY eval_loss supplied -> reports loss; ONLY opt_loss supplied -> reports eval.loss
    with pytest.raises(HallucinationLabError) as ei_only_eval:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_dual)),
            extensions=ExtensionBindings(eval_loss=ExtensionRef(PURE_HARD_MAX_LOSS_REF)),
            adapter=adapter,
        )
    assert ei_only_eval.value.diagnostic.field == "loss"

    with pytest.raises(HallucinationLabError) as ei_only_opt:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_dual)),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
            adapter=adapter,
        )
    assert ei_only_opt.value.diagnostic.field == "eval.loss"

    # Positive dependency control: omitted [eval.loss] (inherits [loss]) missing impl -> reports loss (NOT eval.loss)
    cfg_single = make_compact_single_state_config(total_steps=2, weights_path=str(dummy_weights))
    with pytest.raises(HallucinationLabError) as ei_single:
        api.check(Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg_single)), adapter=adapter)
    assert ei_single.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_single.value.diagnostic.phase == "extensions.resolve"
    assert ei_single.value.diagnostic.field == "loss"

    single_toml = write_toml_config(tmp_path / "g4_single.toml", cfg_single)
    p_cli_single = _run_real_cli(["check", "--operation", "run", "--config", str(single_toml)], tmp_dir=tmp_path)
    assert p_cli_single.returncode == 4
    err_single_cli = _parse_single_json(p_cli_single.stderr)["error"]
    assert err_single_cli["code"] == ErrorCode.CONTRACT.value
    assert err_single_cli["phase"] == "extensions.resolve"
    assert err_single_cli["field"] == "loss"

    # Resume locatability ordering when both opt_loss & eval_loss are non-locatable in-process instances
    resolved_dual = resolve_config(config=copy.deepcopy(cfg_dual), operation="run")
    with pytest.raises(HallucinationLabError) as ei_loc:
        api._resolve_extensions(
            effective_cfg=resolved_dual.effective,
            inputs={},
            bindings=ExtensionBindings(opt_loss=make_pure_hard_loss(), eval_loss=make_pure_hard_loss()),
            need_opt_loss=True,
            need_optimizer=True,
            require_cross_process_locatable=True,
        )
    assert ei_loc.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_loc.value.diagnostic.phase == "extensions.resolve"
    assert ei_loc.value.diagnostic.field == "extensions.eval_loss"


# ===========================================================================
# GROUP 5: Real CPU Run DONE Checkpoint <-> Snapshot Commit Consistency
# ===========================================================================


def test_v10_g5_real_run_done_checkpoint_snapshot_commit_consistency(tmp_path: Path) -> None:
    """Real run early snapshot & optional/None commit_seq pass; mismatch rejected INTEGRITY."""
    cfg = make_compact_single_state_config(total_steps=2, eval_rng_policy="per_step", root_seed=17)
    cfg_path = write_toml_config(tmp_path / "g5.toml", cfg)
    base_run = tmp_path / "g5_base_run"
    ready_f = tmp_path / "g5.ready"
    release_f = tmp_path / "g5.release"

    proc = _spawn_worker_cli(
        ["run", "--config", str(cfg_path), "--output", str(base_run), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={
            "adapter_shape": "loaded_params",
            "precision_preset": "fp32_verification",
            "pause_on_eager_call": 1,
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
        assert fin["payload"]["num_commits"] == 3
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    _, man_base = _load_manifest(base_run)
    snap0 = man_base["artifacts"]["snapshots"][0]
    snap_id = str(snap0["snapshot_id"])
    assert snap_id == "snap_000000"
    assert snap0["commit_seq"] == 0
    assert man_base["latest_commit_seq"] == 2
    cp_base = [r for r in man_base["control_requests"] if r.get("kind") == "checkpoint"]
    assert len(cp_base) == 1
    assert cp_base[0]["status"] == RequestStatus.DONE.value
    assert cp_base[0]["snapshot_id"] == snap_id
    assert cp_base[0]["commit_seq"] == 0

    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))
    adapter = LoadedParamsShapedCpuAdapter()

    # 1. Positive control A: valid early snapshot (commit 0 < latest 2) passes all readers & CLI
    base_before = snapshot_tree_hashes(base_run)
    assert api.status(Request(operation="status", inputs={"run_dir": str(base_run)})).run_status == RunStatus.COMPLETED
    assert api.check(Request(operation="check", inputs={"target_operation": "export", "run_dir": str(base_run)})).request_status == RequestStatus.DONE
    assert api.export(Request(operation="export", inputs={"run_dir": str(base_run), "output_dir": str(tmp_path / "exp_pos")})).request_status == RequestStatus.DONE
    assert (
        api.check(
            Request(operation="check", inputs={"target_operation": "resume", "run_dir": str(base_run), "snapshot_id": snap_id}),
            extensions=exts,
            adapter=adapter,
        ).request_status
        == RequestStatus.DONE
    )
    assert _run_real_cli(["status", "--run-dir", str(base_run)], tmp_dir=tmp_path).returncode == 0
    assert snapshot_tree_hashes(base_run) == base_before

    # 2. Positive control B: optional commit_seq=None and omitted commit_seq remain valid legacy records
    for tag, mode in (("null_cseq", "none"), ("omitted_cseq", "pop")):
        d_compat = tmp_path / f"g5_{tag}"
        shutil.copytree(base_run, d_compat)
        _, man_c = _load_manifest(d_compat)
        for r in man_c["control_requests"]:
            if r.get("kind") == "checkpoint" and r.get("status") == RequestStatus.DONE.value:
                if mode == "none":
                    r["commit_seq"] = None
                else:
                    r.pop("commit_seq", None)
        _resign_manifest(d_compat, man_c)
        c_before = snapshot_tree_hashes(d_compat)
        assert api.status(Request(operation="status", inputs={"run_dir": str(d_compat)})).run_status == RunStatus.COMPLETED
        assert api.check(Request(operation="check", inputs={"target_operation": "export", "run_dir": str(d_compat)})).request_status == RequestStatus.DONE
        assert (
            api.check(
                Request(operation="check", inputs={"target_operation": "resume", "run_dir": str(d_compat), "snapshot_id": snap_id}),
                extensions=exts,
                adapter=adapter,
            ).request_status
            == RequestStatus.DONE
        )
        assert _run_real_cli(["status", "--run-dir", str(d_compat)], tmp_dir=tmp_path).returncode == 0
        assert snapshot_tree_hashes(d_compat) == c_before

    # 3. Negative controls: DONE checkpoint snapshot_id=snap_000000 with commit_seq=1 (manifest-only & manifest+control)
    #    and bool commit_seq=False -> ALL rejected INTEGRITY across validators, API, and CLI without mutating source
    def _assert_all_readers_reject_integrity(d: Path, label: str) -> None:
        before = snapshot_tree_hashes(d)
        _, man = _load_manifest(d)
        with pytest.raises(HallucinationLabError) as ei_v:
            validate_committed_manifest_semantics(man, phase="test")
        assert ei_v.value.diagnostic.code == ErrorCode.INTEGRITY, f"[{label}/manifest] {ei_v.value.diagnostic}"

        with pytest.raises(HallucinationLabError) as ei_l:
            hl_storage.load_run_state(d, verify_artifacts=True)
        assert ei_l.value.diagnostic.code == ErrorCode.INTEGRITY, f"[{label}/load_run_state] {ei_l.value.diagnostic}"

        with pytest.raises(HallucinationLabError) as ei_s:
            hl_storage.load_and_verify_snapshot(run_dir=d, snapshot_id=snap_id)
        assert ei_s.value.diagnostic.code == ErrorCode.INTEGRITY, f"[{label}/load_snapshot] {ei_s.value.diagnostic}"

        exp_out = tmp_path / f"exp_fail_{label}"
        res_out = tmp_path / f"res_fail_{label}"
        for op_name, fn in (
            ("status", lambda: api.status(Request(operation="status", inputs={"run_dir": str(d)}))),
            ("check(status)", lambda: api.check(Request(operation="check", inputs={"target_operation": "status", "run_dir": str(d)}))),
            ("check(export)", lambda: api.check(Request(operation="check", inputs={"target_operation": "export", "run_dir": str(d)}))),
            ("export", lambda: api.export(Request(operation="export", inputs={"run_dir": str(d), "output_dir": str(exp_out)}))),
            (
                "check(resume)",
                lambda: api.check(
                    Request(operation="check", inputs={"target_operation": "resume", "run_dir": str(d), "snapshot_id": snap_id}),
                    extensions=exts,
                    adapter=adapter,
                ),
            ),
            (
                "resume",
                lambda: api.resume(
                    Request(
                        operation="resume",
                        inputs={"run_dir": str(d), "snapshot_id": snap_id, "output_dir": str(res_out)},
                    ),
                    extensions=exts,
                    adapter=adapter,
                ),
            ),
        ):
            with pytest.raises(HallucinationLabError) as ei_op:
                fn()
            assert ei_op.value.diagnostic.code == ErrorCode.INTEGRITY, f"[{label}/{op_name}] {ei_op.value.diagnostic}"

        assert not exp_out.exists()
        assert not res_out.exists()

        for cli_args in (
            ["status", "--run-dir", str(d)],
            ["export", "--run-dir", str(d), "--output", str(tmp_path / f"cli_exp_fail_{label}")],
        ):
            p = _run_real_cli(cli_args, tmp_dir=tmp_path)
            assert p.returncode == 4, f"[{label}/cli {cli_args[0]}] expected rc=4, got {p.returncode}: {p.stderr}"
            assert _parse_single_json(p.stderr)["error"]["code"] == ErrorCode.INTEGRITY.value

        assert snapshot_tree_hashes(d) == before

    # 3a. Manifest-only mismatch (commit_seq=1 vs snap_000000 commit 0)
    d_m1 = tmp_path / "g5_mismatch_manifest_only"
    shutil.copytree(base_run, d_m1)
    _, man_m1 = _load_manifest(d_m1)
    for r in man_m1["control_requests"]:
        if r.get("kind") == "checkpoint" and r.get("status") == RequestStatus.DONE.value:
            r["commit_seq"] = 1
    _resign_manifest(d_m1, man_m1)
    _assert_all_readers_reject_integrity(d_m1, "manifest_only")

    # 3b. Manifest + control/requests.json both carry contradictory commit_seq=1
    d_m2 = tmp_path / "g5_mismatch_manifest_and_ctrl"
    shutil.copytree(d_m1, d_m2)
    ctrl_p = d_m2 / "control" / "requests.json"
    ctrl_doc = json.loads(ctrl_p.read_text(encoding="utf-8"))
    for r in ctrl_doc["requests"]:
        if r.get("kind") == "checkpoint" and r.get("status") == RequestStatus.DONE.value:
            r["commit_seq"] = 1
    ctrl_p.write_bytes((json.dumps(ctrl_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    _assert_all_readers_reject_integrity(d_m2, "manifest_and_ctrl")

    # 3c. Bool commit_seq=False (equal to 0 in Python) must be rejected as non-int
    d_m3 = tmp_path / "g5_mismatch_bool_false"
    shutil.copytree(base_run, d_m3)
    _, man_m3 = _load_manifest(d_m3)
    for r in man_m3["control_requests"]:
        if r.get("kind") == "checkpoint" and r.get("status") == RequestStatus.DONE.value:
            r["commit_seq"] = False
    _resign_manifest(d_m3, man_m3)
    _assert_all_readers_reject_integrity(d_m3, "bool_false")


# ===========================================================================
# GROUP 6: Real -P Safe-Path Driver Under Conflicting CWD
# ===========================================================================

_G6_EXT_SRC = """
from tests.m4_fixtures.extensions import make_pure_hard_loss

ORIGIN_TAG = {tag!r}

def build_loss(**kwargs):
    return make_pure_hard_loss(**kwargs)
"""

_G6_DRIVER_SRC = """
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time

from hallucination_lab import api
from hallucination_lab.contracts import (
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    Request,
    RequestStatus,
    RunStatus,
)
from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import make_compact_single_state_config

mode = sys.argv[1]
payload = json.loads(sys.argv[2])

# Must run as a genuine -P / non-'-c' driver where cwd ('') is NOT on sys.path.
assert "" not in sys.path, f"Expected '' absent from -P driver sys.path, got {sys.path[:4]!r}"

ref = ExtensionRef(payload["ref"])
cfg = make_compact_single_state_config(total_steps=2, eval_rng_policy="per_step", root_seed=41)

if mode == "run_with_checkpoint":
    conflict_cwd = Path(payload["conflict_cwd"])
    neutral_cwd = Path(payload["neutral_cwd"])
    parent_dir = Path(payload["parent_dir"])
    ready_f = Path(payload["ready_file"])
    release_f = Path(payload["release_file"])

    # 1. check(run) from conflicting cwd MUST agree with neutral cwd (no false negative)
    os.chdir(conflict_cwd)
    chk_conf = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg),
        extensions=ExtensionBindings(opt_loss=ref),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    os.chdir(neutral_cwd)
    chk_neut = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg),
        extensions=ExtensionBindings(opt_loss=ref),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert chk_conf.payload["resumable"] is True, f"Conflicting cwd broke check(run): {chk_conf.payload}"
    assert chk_conf.payload["extensions"]["opt_loss"]["locator"] == payload["ref"]
    assert chk_neut.payload["resumable"] is True

    # 2. Real api.run + api.checkpoint from conflicting cwd under -P
    os.chdir(conflict_cwd)
    cp_result: dict[str, str] = {}

    def _submit_cp() -> None:
        deadline = time.monotonic() + 60.0
        while not ready_f.exists():
            if time.monotonic() >= deadline:
                cp_result["error"] = "timeout"
                return
            time.sleep(0.02)
        rec = api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
        cp_result["status"] = rec.request_status.value
        release_f.write_text("go\\n", encoding="utf-8")

    t = threading.Thread(target=_submit_cp, daemon=True)
    t.start()
    rec_run = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg),
        extensions=ExtensionBindings(opt_loss=ref),
        adapter=LoadedParamsShapedCpuAdapter(
            pause_on_eager_call=1,
            ready_file=ready_f,
            release_file=release_f,
            barrier_timeout_s=60.0,
        ),
    )
    t.join(timeout=10.0)
    assert "error" not in cp_result, f"Checkpoint thread failed: {cp_result}"
    assert rec_run.run_status == RunStatus.COMPLETED
    st_parent = api.status(Request(operation="status", inputs={"run_dir": str(parent_dir)}))
    assert st_parent.payload["resumable"] is True
    assert [s["snapshot_id"] for s in st_parent.payload["snapshots"]] == ["snap_000000"]
    print(json.dumps({"ok": True, "cp_status": cp_result.get("status"), "snapshot_ids": [s["snapshot_id"] for s in st_parent.payload["snapshots"]]}))

elif mode == "resume_from_conflict_cwd":
    conflict_cwd = Path(payload["conflict_cwd"])
    parent_dir = Path(payload["parent_dir"])
    child_dir = Path(payload["child_dir"])
    os.chdir(conflict_cwd)

    chk_res = api.check(
        Request(operation="check", inputs={"target_operation": "resume", "run_dir": str(parent_dir), "snapshot_id": "snap_000000"}),
        extensions=ExtensionBindings(opt_loss=ref),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert chk_res.request_status == RequestStatus.DONE
    assert chk_res.payload["resumable"] is True
    assert chk_res.payload["extensions"]["opt_loss"]["locator"] == payload["ref"]

    rec_res = api.resume(
        Request(
            operation="resume",
            inputs={"run_dir": str(parent_dir), "snapshot_id": "snap_000000", "output_dir": str(child_dir)},
        ),
        extensions=ExtensionBindings(opt_loss=ref),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_res.run_status == RunStatus.COMPLETED
    assert rec_res.payload["num_commits"] == 3
    print(json.dumps({"ok": True, "run_status": rec_res.run_status.value, "num_commits": rec_res.payload["num_commits"]}))

elif mode == "shadow_cwd_negative":
    conflict_cwd = Path(payload["conflict_cwd"])
    parent_dir = Path(payload["parent_dir"])
    os.chdir(conflict_cwd)

    # Inject conflict_cwd's module into sys.modules via spec_from_file_location (NOT on sys.path)
    shadow_file = conflict_cwd / "v10_g6_pkg" / "loss_mod.py"
    spec = importlib.util.spec_from_file_location("v10_g6_pkg.loss_mod", shadow_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v10_g6_pkg.loss_mod"] = mod
    spec.loader.exec_module(mod)

    chk_fp = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg),
        extensions=ExtensionBindings(opt_loss=ref),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert chk_fp.payload["resumable"] is False, f"cwd shadow falsely locatable: {chk_fp.payload}"
    assert chk_fp.payload["extensions"]["opt_loss"]["cross_process_locatable"] is False
    assert chk_fp.payload["extensions"]["opt_loss"]["locator"] is None

    try:
        api.check(
            Request(operation="check", inputs={"target_operation": "resume", "run_dir": str(parent_dir), "snapshot_id": "snap_000000"}),
            extensions=ExtensionBindings(opt_loss=ref),
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    except HallucinationLabError as exc:
        assert exc.diagnostic.code == ErrorCode.CONTRACT
        assert exc.diagnostic.field == "extensions.opt_loss"
    else:
        raise AssertionError("Expected CONTRACT rejecting cwd-shadowed module on check(resume)")
    print(json.dumps({"ok": True, "shadow_rejected": True}))

elif mode == "post_site_packages_order":
    late_dir = Path(payload["late_dir"])
    neutral_cwd = Path(payload["neutral_cwd"])
    os.chdir(neutral_cwd)

    # Append late_dir strictly AFTER site-packages
    sys.path.append(str(late_dir))
    site_idxs = [i for i, p in enumerate(sys.path) if "site-packages" in p]
    assert site_idxs, f"Expected site-packages in sys.path: {sys.path}"
    assert sys.path.index(str(late_dir)) > max(site_idxs)

    # 1. Legitimate extension located AFTER site-packages remains locatable (not dropped)
    chk_late = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg),
        extensions=ExtensionBindings(opt_loss=ExtensionRef("v10_late_pkg.loss_mod:build_loss")),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert chk_late.payload["resumable"] is True, f"Post-site-packages extension dropped: {chk_late.payload}"

    # 2. Shadow of an existing site-packages module ('pytest') placed in late_dir AFTER site-packages
    #    must NOT be promoted ahead of site-packages in the clean probe.
    real_pytest_spec = importlib.util.find_spec("pytest")
    assert real_pytest_spec is not None and real_pytest_spec.origin is not None
    assert "site-packages" in real_pytest_spec.origin

    fake_pytest = late_dir / "pytest.py"
    spec_fp = importlib.util.spec_from_file_location("pytest", fake_pytest)
    assert spec_fp is not None and spec_fp.loader is not None
    mod_fp = importlib.util.module_from_spec(spec_fp)
    sys.modules["pytest"] = mod_fp
    spec_fp.loader.exec_module(mod_fp)

    chk_order = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg),
        extensions=ExtensionBindings(opt_loss=ExtensionRef("pytest:build_loss")),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert chk_order.payload["resumable"] is False, (
        f"Post-site-packages path was promoted ahead of site-packages: {chk_order.payload}"
    )
    assert chk_order.payload["extensions"]["opt_loss"]["cross_process_locatable"] is False
    print(json.dumps({"ok": True, "post_site_ok": True, "order_preserved": True}))
"""


def test_v10_g6_safe_path_driver_conflicting_cwd_checkpoint_resume_and_shadow(tmp_path: Path) -> None:
    """Real -P driver preserves parent sys.path order across check/run/checkpoint/resume."""
    real_ext = tmp_path / "real_ext"
    conflict_cwd = tmp_path / "conflict_cwd"
    neutral_cwd = tmp_path / "neutral_cwd"
    late_dir = tmp_path / "late_after_site"
    driver_home = tmp_path / "driver_home"

    for d in (
        real_ext / "v10_g6_pkg",
        conflict_cwd / "v10_g6_pkg",
        late_dir / "v10_late_pkg",
        neutral_cwd,
        driver_home,
    ):
        d.mkdir(parents=True, exist_ok=True)

    (real_ext / "v10_g6_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (real_ext / "v10_g6_pkg" / "loss_mod.py").write_text(_G6_EXT_SRC.format(tag="real"), encoding="utf-8")
    (conflict_cwd / "v10_g6_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (conflict_cwd / "v10_g6_pkg" / "loss_mod.py").write_text(_G6_EXT_SRC.format(tag="conflict"), encoding="utf-8")
    (late_dir / "v10_late_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (late_dir / "v10_late_pkg" / "loss_mod.py").write_text(_G6_EXT_SRC.format(tag="late"), encoding="utf-8")
    (late_dir / "pytest.py").write_text(_G6_EXT_SRC.format(tag="late_shadow_pytest"), encoding="utf-8")

    driver_py = driver_home / "g6_safe_driver.py"
    driver_py.write_text(_G6_DRIVER_SRC, encoding="utf-8")

    parent_dir = tmp_path / "g6_parent_run"
    child_dir = tmp_path / "g6_child_resume"
    ext_ref = "v10_g6_pkg.loss_mod:build_loss"

    def _run_driver(mode: str, payload: dict[str, Any]) -> dict[str, Any]:
        proc = subprocess.run(
            [sys.executable, "-B", "-P", str(driver_py), mode, json.dumps(payload)],
            cwd=str(neutral_cwd),
            env=_cpu_subprocess_env(extra_pythonpath=[real_ext], tmp_dir=tmp_path),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"G6 driver [{mode}] failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        return json.loads(proc.stdout.strip().splitlines()[-1])

    # 1. Positive: real sys.path extension completes check(run), run, and checkpoint under conflicting cwd
    res_run = _run_driver(
        "run_with_checkpoint",
        {
            "ref": ext_ref,
            "conflict_cwd": str(conflict_cwd),
            "neutral_cwd": str(neutral_cwd),
            "parent_dir": str(parent_dir),
            "ready_file": str(tmp_path / "g6.ready"),
            "release_file": str(tmp_path / "g6.release"),
        },
    )
    assert res_run["ok"] is True
    parent_before = snapshot_tree_hashes(parent_dir)

    # 2. Positive: separate -P process under conflicting cwd completes check(resume) & actual resume; parent untouched
    res_resume = _run_driver(
        "resume_from_conflict_cwd",
        {
            "ref": ext_ref,
            "conflict_cwd": str(conflict_cwd),
            "parent_dir": str(parent_dir),
            "child_dir": str(child_dir),
        },
    )
    assert res_resume["ok"] is True
    assert res_resume["run_status"] == RunStatus.COMPLETED.value
    assert res_resume["num_commits"] == 3
    assert snapshot_tree_hashes(parent_dir) == parent_before

    # 3. Negative: spec_from_file_location shadow in conflicting cwd cannot masquerade as locatable
    res_shadow = _run_driver(
        "shadow_cwd_negative",
        {
            "ref": ext_ref,
            "conflict_cwd": str(conflict_cwd),
            "parent_dir": str(parent_dir),
        },
    )
    assert res_shadow["shadow_rejected"] is True

    # 4. Ordering: post-site-packages entry stays locatable AND is not promoted ahead of site-packages
    res_order = _run_driver(
        "post_site_packages_order",
        {
            "ref": ext_ref,
            "late_dir": str(late_dir),
            "neutral_cwd": str(neutral_cwd),
        },
    )
    assert res_order["post_site_ok"] is True
    assert res_order["order_preserved"] is True
