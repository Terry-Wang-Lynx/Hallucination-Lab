"""Cross-module public API/CLI integration regressions for M4 repair-v6 (CPU-only).

Independently verifies the v6 contract and integrity repair groups
through real public Python API and CLI entrypoints, reusing
``tests/m4_fixtures`` with minimal real CPU runs (combining checks onto shared run
copies to avoid redundant CPU JIT compiles) and zero mocking of verified core paths.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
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
    config as hl_config,
)
from hallucination_lab.contracts import (
    DesignGrads,
    DesignSpace,
    DesignVars,
    Diagnostic,
    OptimizerMetadata,
    OptimizerState,
    PrecisionPolicy,
    StepObs,
)
from tests.m4_fixtures.adapter import ContractCpuAdapter, LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import (
    assert_diagnostic_redacted,
    make_compact_single_state_config,
    snapshot_tree_hashes,
    write_toml_config,
)

SOURCE_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = SOURCE_ROOT / "src"

PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"
ALT_LOSS_REF = "tests.m4_fixtures.extensions:make_opt_hybrid_loss"
TUPLE_LIST_OPT_REF = "tests.integration.test_m4_repair_v6_workflows:make_tuple_list_optimizer"
COLLIDING_KEY_OPT_REF = "tests.integration.test_m4_repair_v6_workflows:make_colliding_key_optimizer"


# ---------------------------------------------------------------------------
# Subprocess & JSON helpers (reusing tests/m4_fixtures.cli_worker)
# ---------------------------------------------------------------------------


def _cpu_subprocess_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    active_pkg_parent = Path(hl_config.__file__).resolve().parents[1]
    py_paths = [str(active_pkg_parent), str(SOURCE_ROOT)]
    existing_pp = env.get("PYTHONPATH", "")
    if existing_pp:
        py_paths.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    if extra:
        env.update(extra)
    return env


def _strip_known_jax_cpu_plugin_stderr_warning(raw: str) -> str:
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
    assert text, "Expected single JSON object"
    obj, end_idx = json.JSONDecoder().raw_decode(text)
    assert not text[end_idx:].strip(), f"Trailing output after JSON: {text[end_idx:]!r}"
    assert isinstance(obj, dict)
    return obj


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
    timeout_s: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        "-m",
        "tests.m4_fixtures.cli_worker",
        "--adapter-spec",
        json.dumps(dict(adapter_spec or {})),
        "--",
        *cli_args,
    ]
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
) -> subprocess.Popen[str]:
    cmd = [
        sys.executable,
        "-m",
        "tests.m4_fixtures.cli_worker",
        "--adapter-spec",
        json.dumps(dict(adapter_spec or {})),
        "--",
        *cli_args,
    ]
    return subprocess.Popen(
        cmd,
        cwd=str(cwd or SOURCE_ROOT),
        env=_cpu_subprocess_env(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _wait_for_file(path: Path, *, timeout_s: float = 45.0, proc: subprocess.Popen[Any] | None = None) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if proc is not None and proc.poll() is not None:
            out, err = proc.communicate(timeout=5.0)
            raise AssertionError(f"Worker exited prematurely (rc={proc.returncode}) before {path}:\n{out}\n{err}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for barrier file {path}")
        time.sleep(0.02)


def _resign_manifest(run_dir: Path, mutator: Any) -> None:
    """Mutate confirmed manifest and update current.json SHA-256 (for forged-manifest tests)."""
    cur_p = run_dir / "current.json"
    cur = json.loads(cur_p.read_text(encoding="utf-8"))
    man_p = run_dir / cur["manifest_relpath"]
    man = json.loads(man_p.read_text(encoding="utf-8"))
    mutator(man)
    raw = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
    man_p.write_bytes(raw)
    cur["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    cur_p.write_text(json.dumps(cur, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Test-local custom optimizers (defined here so tests/m4_fixtures stays untouched)
# ---------------------------------------------------------------------------


class ContractTupleListStateOptimizer:
    """Custom optimizer requiring exact tuple vs list type preservation across checkpoint/resume."""

    def __init__(self, *, params: Mapping[str, Any] | None = None) -> None:
        raw_params = {} if params is None else dict(params)
        self._lr = float(raw_params.get("lr", 0.5))
        self._metadata = OptimizerMetadata(
            optimizer_id="m4_v6.tuple_list_opt",
            optimizer_version="1.0.0",
            state_version=1,
            params=raw_params,
            restore_compatibility="m4_v6.tuple_list_opt:v1",
        )

    @property
    def metadata(self) -> OptimizerMetadata:
        return self._metadata

    def init(
        self,
        design_vars: DesignVars,
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        import jax.numpy as jnp

        dtype = jnp.float64 if precision_policy.param_dtype == "float64" else jnp.float32
        velocity = {
            vid: jnp.zeros((length, 20), dtype=dtype)
            for vid, length in sorted(design_space.vars.items())
        }
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=0,
            payload={
                "velocity": velocity,
                "param_dtype": precision_policy.param_dtype,
                "coords_tuple": ("alpha", (1, 2), np.asarray([0.25, 0.75], dtype=np.float32)),
                "history_list": [0, [10, 20], (30, 40)],
            },
        )

    def step(
        self,
        design_vars: DesignVars,
        grads: DesignGrads,
        state: OptimizerState,
        sched_opt_params: Mapping[str, Any],
        rng_key: Any,
        obs: StepObs | None = None,
    ) -> tuple[DesignVars, OptimizerState, Mapping[str, Any]]:
        import jax.numpy as jnp

        del rng_key, obs
        dtype = jnp.float64 if state.payload["param_dtype"] == "float64" else jnp.float32
        lr = jnp.asarray(float(sched_opt_params.get("learning_rate", self._lr)), dtype=dtype)
        new_vel: dict[str, Any] = {}
        new_vars: dict[str, Any] = {}
        for vid in sorted(design_vars.keys()):
            v_next = jnp.asarray(0.5, dtype=dtype) * jnp.asarray(state.payload["velocity"][vid], dtype=dtype) + jnp.asarray(
                grads[vid], dtype=dtype
            )
            new_vel[vid] = v_next
            new_vars[vid] = jnp.asarray(design_vars[vid], dtype=dtype) - lr * v_next
        next_step = int(state.step) + 1
        old_coords = state.payload["coords_tuple"]
        old_hist = state.payload["history_list"]
        assert type(old_coords) is tuple, f"coords_tuple mutated from tuple to {type(old_coords).__name__}"
        assert type(old_hist) is list, f"history_list mutated from list to {type(old_hist).__name__}"
        new_coords = (old_coords[0], (old_coords[1][0] + 1, old_coords[1][1] + next_step), old_coords[2])
        new_hist = [next_step, list(old_hist[1]), (old_hist[2][0], old_hist[2][1] + next_step)]
        return (
            new_vars,
            OptimizerState(
                optimizer_id=self._metadata.optimizer_id,
                optimizer_version=self._metadata.optimizer_version,
                state_version=self._metadata.state_version,
                step=next_step,
                payload={
                    "velocity": new_vel,
                    "param_dtype": state.payload["param_dtype"],
                    "coords_tuple": new_coords,
                    "history_list": new_hist,
                },
            ),
            {"step_num": next_step},
        )

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        return {
            "step": int(state.step),
            "param_dtype": str(state.payload["param_dtype"]),
            "velocity": {
                vid: np.asarray(arr)
                for vid, arr in sorted(state.payload["velocity"].items())
            },
            "coords_tuple": state.payload["coords_tuple"],
            "history_list": state.payload["history_list"],
        }

    def deserialize_state(
        self,
        host_payload: Mapping[str, Any],
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        import jax.numpy as jnp

        def _fail(field: str, msg: str) -> HallucinationLabError:
            return HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="optimizer.deserialize_state",
                    field=field,
                    impact="Optimizer host payload type semantics violated.",
                    message=msg,
                )
            )

        coords = host_payload.get("coords_tuple")
        if type(coords) is not tuple or len(coords) != 3:
            raise _fail("coords_tuple", f"Expected exact tuple of len 3, got {type(coords).__name__}.")
        if type(coords[1]) is not tuple or len(coords[1]) != 2:
            raise _fail("coords_tuple[1]", f"Expected nested tuple, got {type(coords[1]).__name__}.")
        if not isinstance(coords[2], np.ndarray) or coords[2].shape != (2,):
            raise _fail("coords_tuple[2]", f"Expected ndarray (2,), got {type(coords[2]).__name__}.")

        hist = host_payload.get("history_list")
        if type(hist) is not list or len(hist) != 3:
            raise _fail("history_list", f"Expected exact list of len 3, got {type(hist).__name__}.")
        if type(hist[1]) is not list or len(hist[1]) != 2:
            raise _fail("history_list[1]", f"Expected nested list, got {type(hist[1]).__name__}.")
        if type(hist[2]) is not tuple or len(hist[2]) != 2:
            raise _fail("history_list[2]", f"Expected nested tuple inside list, got {type(hist[2]).__name__}.")

        dtype = jnp.float64 if precision_policy.param_dtype == "float64" else jnp.float32
        raw_vel = host_payload["velocity"]
        velocity = {
            vid: jnp.asarray(raw_vel[vid], dtype=dtype)
            for vid in sorted(design_space.vars.keys())
        }
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=int(host_payload["step"]),
            payload={
                "velocity": velocity,
                "param_dtype": precision_policy.param_dtype,
                "coords_tuple": coords,
                "history_list": hist,
            },
        )


def make_tuple_list_optimizer(**params: Any) -> ContractTupleListStateOptimizer:
    return ContractTupleListStateOptimizer(params=params)


class ContractCollidingKeyOptimizer(ContractTupleListStateOptimizer):
    """Custom optimizer emitting non-string/colliding mapping keys ({1: ..., '1': ...}) in serialize_state."""

    def __init__(self, *, params: Mapping[str, Any] | None = None) -> None:
        super().__init__(params=params)
        raw_params = {} if params is None else dict(params)
        self._metadata = OptimizerMetadata(
            optimizer_id="m4_v6.colliding_key_opt",
            optimizer_version="1.0.0",
            state_version=1,
            params=raw_params,
            restore_compatibility="m4_v6.colliding_key_opt:v1",
        )

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        base = dict(super().serialize_state(state))
        base["bad_keys"] = {1: "from_int", "1": "from_str"}
        return base


def make_colliding_key_optimizer(**params: Any) -> ContractCollidingKeyOptimizer:
    return ContractCollidingKeyOptimizer(params=params)


# ---------------------------------------------------------------------------
# 1. Override parsing, USAGE ordering, and safe unknown-field diagnostics (pure API + CLI, zero JAX compile)
# ---------------------------------------------------------------------------


def test_v6_astra1_2_3_overrides_usage_order_and_safe_unknown_field_diagnostics(tmp_path: Path) -> None:
    """Verify single-value override parsing, USAGE/field ordering, and unknown-field redaction."""
    dummy_weights = tmp_path / "dummy_af3.bin"
    dummy_weights.write_bytes(b"placeholder")
    cfg = make_compact_single_state_config(total_steps=2, weights_path=str(dummy_weights))
    good_toml = write_toml_config(tmp_path / "good_v6.toml", cfg)

    # --- Reject trailing sibling assignment after newline in --set & Python override parser ---
    for bad_override in (
        "run.root_seed=22\nunknown=3",
        "run.root_seed=22\nrun.eval_seed=99",
    ):
        p_inj = _run_real_cli(
            [
                "check",
                "--operation",
                "run",
                "--config",
                str(good_toml),
                "--loss-impl",
                PURE_HARD_LOSS_REF,
                "--set",
                bad_override,
            ]
        )
        assert p_inj.returncode == 2, f"Expected CONFIG (2) for injected override {bad_override!r}, got rc={p_inj.returncode}, out={p_inj.stdout!r}, err={p_inj.stderr!r}"
        assert p_inj.stdout == ""
        err_inj = _parse_single_json(p_inj.stderr)["error"]
        assert err_inj["code"] == "CONFIG" and err_inj["phase"] == "config.overrides"

        with pytest.raises(HallucinationLabError) as ei_po:
            hl_config.parse_override_assignment(bad_override)
        assert ei_po.value.diagnostic.code == ErrorCode.CONFIG

    # Deferred priority preserved: missing --config + injected --set MUST still report READ (3) before CONFIG (2)
    missing_toml = tmp_path / "missing_a1.toml"
    p_def = _run_real_cli(
        [
            "run",
            "--config",
            str(missing_toml),
            "--output",
            str(tmp_path / "unused_out"),
            "--set",
            "run.root_seed=22\nunknown=3",
        ]
    )
    assert p_def.returncode == 3 and _parse_single_json(p_def.stderr)["error"]["code"] == "READ"

    # Positive controls: valid multiline string, multiline array, and inline table remain accepted
    k1, v1 = hl_config.parse_override_assignment('model.model_name="""line1\nline2"""')
    assert k1 == "model.model_name" and v1 == "line1\nline2"
    k2, v2 = hl_config.parse_override_assignment("problem.states.0.token_buckets=[\n 16,\n 32\n]")
    assert k2 == "problem.states.0.token_buckets" and v2 == [16, 32]
    k3, v3 = hl_config.parse_override_assignment("loss.params={ target_contact = 0.4, seq_weight = 0.1 }")
    assert k3 == "loss.params" and v3 == {"target_contact": 0.4, "seq_weight": 0.1}

    p_valid_ml = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(good_toml),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
            "--set",
            "loss.params={ target_contact = 0.4, seq_weight = 0.1 }",
        ]
    )
    assert p_valid_ml.returncode == 0, f"Valid inline table override failed:\n{p_valid_ml.stdout}\n{p_valid_ml.stderr}"

    # --- Request-intrinsic USAGE beats READ/CONFIG, and empty required path fields sort lexicographically ---
    conflict_bindings = ExtensionBindings(opt_loss=ExtensionRef(ALT_LOSS_REF))
    no_weights_cfg = make_compact_single_state_config(total_steps=2, weights_path=None)

    # 2a) Missing config_path + conflicting same-role different-source extensions -> USAGE (2), NOT READ (3)
    for op_fn, req in (
        (
            api.check,
            Request(
                operation="check",
                inputs={
                    "target_operation": "run",
                    "config_path": str(missing_toml),
                    "loss_impl": PURE_HARD_LOSS_REF,
                },
            ),
        ),
        (
            api.run,
            Request(
                operation="run",
                inputs={
                    "config_path": str(missing_toml),
                    "output_dir": str(tmp_path / "unused_run"),
                    "loss_impl": PURE_HARD_LOSS_REF,
                },
            ),
        ),
        (
            api.check,
            Request(
                operation="check",
                inputs={
                    "target_operation": "score",
                    "config_path": str(missing_toml),
                    "candidate": {"var_seqs": {"v_core": "CDEF"}},
                    "loss_impl": PURE_HARD_LOSS_REF,
                },
            ),
        ),
        (
            api.score,
            Request(
                operation="score",
                inputs={
                    "config_path": str(missing_toml),
                    "candidate": {"var_seqs": {"v_core": "CDEF"}},
                    "loss_impl": PURE_HARD_LOSS_REF,
                },
            ),
        ),
        (
            api.check,
            Request(
                operation="check",
                inputs={
                    "target_operation": "resume",
                    "run_dir": str(tmp_path / "missing_parent_dir"),
                    "snapshot_id": "snap_000001",
                    "loss_impl": PURE_HARD_LOSS_REF,
                },
            ),
        ),
        (
            api.resume,
            Request(
                operation="resume",
                inputs={
                    "run_dir": str(tmp_path / "missing_parent_dir"),
                    "snapshot_id": "snap_000001",
                    "output_dir": str(tmp_path / "unused_res"),
                    "loss_impl": PURE_HARD_LOSS_REF,
                },
            ),
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei_conf:
            op_fn(req, extensions=conflict_bindings)
        assert ei_conf.value.diagnostic.code == ErrorCode.USAGE, (
            f"Expected USAGE before READ for {req.operation}, got {ei_conf.value.diagnostic}"
        )

    # 2b) Missing weights_path (CONFIG) + conflicting extensions -> USAGE (2), NOT CONFIG (2)
    with pytest.raises(HallucinationLabError) as ei_conf_cfg:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "loss_impl": PURE_HARD_LOSS_REF},
                config=no_weights_cfg,
            ),
            extensions=conflict_bindings,
        )
    assert ei_conf_cfg.value.diagnostic.code == ErrorCode.USAGE

    # 2c) Lexicographically sorted empty required path fields across BOTH Python API and unmodified CLI
    # run: inputs.config_path < inputs.output_dir
    with pytest.raises(HallucinationLabError) as ei_run_emp:
        api.run(Request(operation="run", inputs={"config_path": "", "output_dir": ""}))
    assert ei_run_emp.value.diagnostic.code == ErrorCode.USAGE
    assert ei_run_emp.value.diagnostic.field == "inputs.config_path"

    p_run_emp = _run_real_cli(["run", "--config", "", "--output", ""])
    assert p_run_emp.returncode == 2
    err_run_emp = _parse_single_json(p_run_emp.stderr)["error"]
    assert err_run_emp["code"] == "USAGE" and err_run_emp["field"] == "inputs.config_path"

    # export: inputs.output_dir < inputs.run_dir
    with pytest.raises(HallucinationLabError) as ei_exp_emp:
        api.export(Request(operation="export", inputs={"run_dir": "", "output_dir": ""}))
    assert ei_exp_emp.value.diagnostic.code == ErrorCode.USAGE
    assert ei_exp_emp.value.diagnostic.field == "inputs.output_dir"

    p_exp_emp = _run_real_cli(["export", "--run-dir", "", "--output", ""])
    assert p_exp_emp.returncode == 2
    err_exp_emp = _parse_single_json(p_exp_emp.stderr)["error"]
    assert err_exp_emp["code"] == "USAGE" and err_exp_emp["field"] == "inputs.output_dir"

    # resume: inputs.output_dir < inputs.run_dir < inputs.snapshot_id
    with pytest.raises(HallucinationLabError) as ei_res_emp:
        api.resume(Request(operation="resume", inputs={"run_dir": "", "snapshot_id": "", "output_dir": ""}))
    assert ei_res_emp.value.diagnostic.code == ErrorCode.USAGE
    assert ei_res_emp.value.diagnostic.field == "inputs.output_dir"

    p_res_emp = _run_real_cli(["resume", "--run-dir", "", "--snapshot-id", "", "--output", ""])
    assert p_res_emp.returncode == 2
    err_res_emp = _parse_single_json(p_res_emp.stderr)["error"]
    assert err_res_emp["code"] == "USAGE" and err_res_emp["field"] == "inputs.output_dir"

    # score: inputs.candidate_path < inputs.config_path
    with pytest.raises(HallucinationLabError) as ei_sc_emp:
        api.score(Request(operation="score", inputs={"config_path": "", "candidate_path": ""}))
    assert ei_sc_emp.value.diagnostic.code == ErrorCode.USAGE
    assert ei_sc_emp.value.diagnostic.field == "inputs.candidate_path"

    p_sc_emp = _run_real_cli(["score", "--config", "", "--candidate", ""])
    assert p_sc_emp.returncode == 2
    err_sc_emp = _parse_single_json(p_sc_emp.stderr)["error"]
    assert err_sc_emp["code"] == "USAGE" and err_sc_emp["field"] == "inputs.candidate_path"

    # --- Unknown field paths/secrets NEVER echoed in default Diagnostic.field / message ---
    for secret_override, secret_tokens in (
        ("/dummy/PRIVATE_EXAMPLE_V6=1", ("/dummy/PRIVATE_EXAMPLE_V6", "PRIVATE_EXAMPLE_V6")),
        ("run./secret/TOKEN_NESTED_999=1", ("/secret/TOKEN_NESTED_999", "TOKEN_NESTED_999")),
    ):
        p_unk = _run_real_cli(
            [
                "check",
                "--operation",
                "run",
                "--config",
                str(good_toml),
                "--loss-impl",
                PURE_HARD_LOSS_REF,
                "--set",
                secret_override,
            ]
        )
        assert p_unk.returncode == 2 and p_unk.stdout == ""
        rec_unk = _parse_single_json(p_unk.stderr)
        assert rec_unk["error"]["code"] == "CONFIG"
        assert_diagnostic_redacted(rec_unk["error"], forbidden_substrings=secret_tokens)
        for tok in secret_tokens:
            assert tok not in p_unk.stderr, f"Unknown field secret {tok!r} leaked in CLI stderr: {p_unk.stderr}"

    # Python API unknown key in overrides/base config also redacts secret path
    with pytest.raises(HallucinationLabError) as ei_unk_py:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": str(good_toml)},
                overrides={"/private/SECRET_PY_KEY_777": 1},
            ),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        )
    assert ei_unk_py.value.diagnostic.code == ErrorCode.CONFIG
    assert "SECRET_PY_KEY_777" not in str(ei_unk_py.value.diagnostic.field)
    assert "SECRET_PY_KEY_777" not in str(ei_unk_py.value.diagnostic.message)

    # Positive contrast: known schema keys remain clear & deterministic in Diagnostic.field
    p_known = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(good_toml),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
            "--set",
            'run.root_seed="bad_str"',
        ]
    )
    assert p_known.returncode == 2
    err_known = _parse_single_json(p_known.stderr)["error"]
    assert err_known["code"] == "CONFIG" and err_known["field"] == "run.root_seed"


# ---------------------------------------------------------------------------
# 2. Shared artifact integrity, opt_steps history, export missing-parent consistency, and reports short-write
# ---------------------------------------------------------------------------


def test_v6_astra4_5_shared_integrity_opt_history_export_dest_and_short_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Combine artifact integrity, opt_steps history, export destination parity, and reports short-write checks onto 1 shared parent+resumed run."""
    cfg = make_compact_single_state_config(
        total_steps=4,
        precision_preset="fp32_verification",
        eval_rng_policy="per_step",
        learning_rate=0.7,
    )
    toml_path = write_toml_config(tmp_path / "shared_v6.toml", cfg)
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    # Build ONE real mid-run checkpointed+stopped parent run (k=2) via real CLI worker
    run_parent = tmp_path / "parent_stopped"
    ready_p = tmp_path / "parent.ready"
    release_p = tmp_path / "parent.release"
    proc_p = _spawn_worker_cli(
        ["run", "--config", str(toml_path), "--output", str(run_parent), "--loss-impl", PURE_HARD_LOSS_REF],
        adapter_spec={
            "adapter_shape": "loaded_params",
            "precision_preset": "fp32_verification",
            "pause_on_eager_call": 3,
            "ready_file": str(ready_p),
            "release_file": str(release_p),
        },
    )
    try:
        _wait_for_file(ready_p, proc=proc_p)
        assert _run_real_cli(["checkpoint", "--run-dir", str(run_parent)]).returncode == 0
        assert _run_real_cli(["stop", "--run-dir", str(run_parent)]).returncode == 0
        release_p.write_text("go\n", encoding="utf-8")
        out_p, err_p = proc_p.communicate(timeout=120.0)
        assert proc_p.returncode == 0, f"Parent run failed:\n{out_p}\n{err_p}"
        d_parent = _parse_single_json(out_p)
    finally:
        if proc_p.poll() is None:
            proc_p.kill()
            proc_p.wait(timeout=5.0)

    assert d_parent["run_status"] == "STOPPED"
    snap_id = d_parent["payload"]["snapshots"][0]["snapshot_id"]
    snap_k = int(d_parent["payload"]["snapshots"][0]["commit_seq"])
    assert 0 < snap_k < 4

    # Resume into ONE real COMPLETED child run (inherits parent opt_steps 0..k-1 + executes k..3)
    run_resumed = tmp_path / "child_resumed"
    p_res = _run_worker_cli(
        [
            "resume",
            "--run-dir",
            str(run_parent),
            "--snapshot-id",
            snap_id,
            "--output",
            str(run_resumed),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
    )
    assert p_res.returncode == 0, f"Resumed run failed:\n{p_res.stdout}\n{p_res.stderr}"
    d_res = _parse_single_json(p_res.stdout)
    assert d_res["run_status"] == "COMPLETED" and d_res["payload"]["num_commits"] == 5

    # === Case A: Damaged snapshot internal design_vars.npz ===
    # Snapshot manifest JSON itself is intact; internal design_vars.npz is corrupted!
    dmg_snap_run = tmp_path / "astra4_damaged_snap_dv"
    shutil.copytree(run_parent, dmg_snap_run)
    dv_npz = dmg_snap_run / "snapshots" / snap_id / "design_vars.npz"
    assert dv_npz.is_file()
    dv_npz.write_bytes(dv_npz.read_bytes() + b"\x00CORRUPTED_BYTES")
    dmg_before = snapshot_tree_hashes(dmg_snap_run)

    # resume MUST reject INTEGRITY (4)
    p_dmg_res = _run_worker_cli(
        [
            "resume",
            "--run-dir",
            str(dmg_snap_run),
            "--snapshot-id",
            snap_id,
            "--output",
            str(tmp_path / "unused_dmg_res"),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
    )
    assert p_dmg_res.returncode == 4 and _parse_single_json(p_dmg_res.stderr)["error"]["code"] == "INTEGRITY"

    # status, check(status), check(stop), stop, check(export), export MUST ALL reject damaged snapshot internal file with INTEGRITY (4)
    existing_dest_for_prec = tmp_path / "existing_dest_for_integrity_prec"
    existing_dest_for_prec.mkdir()
    for label, cmd in (
        ("status", ["status", "--run-dir", str(dmg_snap_run)]),
        ("check(status)", ["check", "--operation", "status", "--run-dir", str(dmg_snap_run)]),
        ("check(stop)", ["check", "--operation", "stop", "--run-dir", str(dmg_snap_run)]),
        ("stop", ["stop", "--run-dir", str(dmg_snap_run)]),
        ("check(export)", ["check", "--operation", "export", "--run-dir", str(dmg_snap_run), "--output", str(tmp_path / "unused_dmg_exp1")]),
        ("export", ["export", "--run-dir", str(dmg_snap_run), "--output", str(tmp_path / "unused_dmg_exp2")]),
        # M1 §5 INTEGRITY > DESTINATION precedence on damaged snapshot internal file
        ("check(export)+existing_dest", ["check", "--operation", "export", "--run-dir", str(dmg_snap_run), "--output", str(existing_dest_for_prec)]),
        ("export+existing_dest", ["export", "--run-dir", str(dmg_snap_run), "--output", str(existing_dest_for_prec)]),
    ):
        proc = _run_real_cli(cmd)
        assert proc.returncode == 4 and _parse_single_json(proc.stderr)["error"]["code"] == "INTEGRITY", (
            f"Astra4 violation: {label} expected INTEGRITY (4) on damaged snapshot design_vars.npz, "
            f"got rc={proc.returncode}, stdout={proc.stdout!r}, stderr={proc.stderr!r}"
        )

    # Direct reports verifier & exporter MUST ALSO enforce the shared snapshot internal integrity rule
    from hallucination_lab import reports as hl_reports, storage as hl_storage

    loaded_dmg_header = hl_storage.load_run_state(dmg_snap_run, verify_artifacts=False)
    with pytest.raises(HallucinationLabError) as ei_rep_v:
        hl_reports.verify_exportable_run(
            run_dir=dmg_snap_run,
            manifest=loaded_dmg_header.manifest,
            export_format="json",
        )
    assert ei_rep_v.value.diagnostic.code == ErrorCode.INTEGRITY, (
        f"Direct reports.verify_exportable_run failed to reject damaged snapshot design_vars.npz: {ei_rep_v.value.diagnostic}"
    )
    direct_dmg_out = tmp_path / "unused_direct_dmg_exp"
    with pytest.raises(HallucinationLabError) as ei_rep_e:
        hl_reports.export_run_bundle(
            run_dir=dmg_snap_run,
            manifest=loaded_dmg_header.manifest,
            manifest_sha256=loaded_dmg_header.manifest_sha256,
            output_dir=direct_dmg_out,
            export_format="json",
        )
    assert ei_rep_e.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not direct_dmg_out.exists()
    assert not (tmp_path / "unused_dmg_exp2").exists()
    assert snapshot_tree_hashes(dmg_snap_run) == dmg_before, "Damaged original run directory was mutated!"

    # === Case B: Missing static config/problem_spec.json -> status, check(status), check(stop), stop, check(export), export ALL reject INTEGRITY ===
    missing_spec_run = tmp_path / "astra4_missing_problem_spec"
    shutil.copytree(run_resumed, missing_spec_run)
    (missing_spec_run / "config" / "problem_spec.json").unlink()
    ms_before = snapshot_tree_hashes(missing_spec_run)

    for label, cmd in (
        ("status", ["status", "--run-dir", str(missing_spec_run)]),
        ("check(status)", ["check", "--operation", "status", "--run-dir", str(missing_spec_run)]),
        ("check(stop)", ["check", "--operation", "stop", "--run-dir", str(missing_spec_run)]),
        ("stop", ["stop", "--run-dir", str(missing_spec_run)]),
        ("check(export)", ["check", "--operation", "export", "--run-dir", str(missing_spec_run), "--output", str(tmp_path / "unused_ms_exp1")]),
        ("export", ["export", "--run-dir", str(missing_spec_run), "--output", str(tmp_path / "unused_ms_exp2")]),
    ):
        proc = _run_real_cli(cmd)
        assert proc.returncode == 4, (
            f"Astra4 violation: {label} did not reject missing problem_spec.json with INTEGRITY (4): "
            f"rc={proc.returncode}, stdout={proc.stdout!r}, stderr={proc.stderr!r}"
        )
        assert _parse_single_json(proc.stderr)["error"]["code"] == "INTEGRITY"
    assert snapshot_tree_hashes(missing_spec_run) == ms_before

    # === Reject duplicate/gapped/empty/out-of-order/mismatched opt_steps on resumed run (valid file hashes!) ===
    # 5a) Duplicate/gapped [0, 0, 2, 3] for 5 commits [0..4]
    a5_dup = tmp_path / "astra5_dup_opt_steps"
    shutil.copytree(run_resumed, a5_dup)
    _resign_manifest(
        a5_dup,
        lambda m: m["artifacts"]["opt_steps"].__setitem__(1, copy.deepcopy(m["artifacts"]["opt_steps"][0])),
    )

    # 5b) Empty opt_steps=[] with self-consistent num_opt_steps=0 for 5 commits [0..4]
    a5_empty = tmp_path / "astra5_empty_opt_steps"
    shutil.copytree(run_resumed, a5_empty)

    def _clear_opt_steps(m: dict[str, Any]) -> None:
        m["artifacts"]["opt_steps"] = []
        m["num_opt_steps"] = 0

    _resign_manifest(a5_empty, _clear_opt_steps)

    # 5c) Out-of-order [0, 2, 1, 3]
    a5_oob = tmp_path / "astra5_out_of_order_opt_steps"
    shutil.copytree(run_resumed, a5_oob)

    def _swap_1_2(m: dict[str, Any]) -> None:
        opts = m["artifacts"]["opt_steps"]
        opts[1], opts[2] = opts[2], opts[1]

    _resign_manifest(a5_oob, _swap_1_2)

    # 5d) Tampered opt_step commit_seq binding (step_000002 claims commit_seq=99, re-hashed into manifest!)
    a5_bad_bind = tmp_path / "astra5_bad_commit_binding"
    shutil.copytree(run_resumed, a5_bad_bind)
    step2_p = a5_bad_bind / "opt_steps" / "step_000002.json"
    step2_doc = json.loads(step2_p.read_text(encoding="utf-8"))
    step2_doc["commit_seq"] = 99
    step2_raw = (json.dumps(step2_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    step2_p.write_bytes(step2_raw)
    step2_sha = hashlib.sha256(step2_raw).hexdigest()
    _resign_manifest(
        a5_bad_bind,
        lambda m: m["artifacts"]["opt_steps"][2].__setitem__("sha256", step2_sha),
    )

    for case_name, bad_run in (
        ("duplicate_gapped_0_0_2_3", a5_dup),
        ("empty_with_num_opt_0", a5_empty),
        ("out_of_order_0_2_1_3", a5_oob),
        ("mismatched_commit_seq_binding", a5_bad_bind),
    ):
        bad_before = snapshot_tree_hashes(bad_run)
        out_dir = tmp_path / f"exp_fail_{case_name}"
        p_ce = _run_real_cli(["check", "--operation", "export", "--run-dir", str(bad_run), "--output", str(out_dir)])
        p_ex = _run_real_cli(["export", "--run-dir", str(bad_run), "--output", str(out_dir)])
        for cmd_lbl, pr in (("check(export)", p_ce), ("export", p_ex)):
            assert pr.returncode == 4, (
                f"Astra5 violation ({case_name} via {cmd_lbl}): expected INTEGRITY (4), "
                f"got rc={pr.returncode}, stdout={pr.stdout!r}, stderr={pr.stderr!r}"
            )
            assert _parse_single_json(pr.stderr)["error"]["code"] == "INTEGRITY"
        assert not out_dir.exists()
        assert snapshot_tree_hashes(bad_run) == bad_before

    # === Strict 0-step rule (final_cseq==0 -> MUST have num_opt_steps==0; invented opt_step REJECTED) ===
    from hallucination_lab.contracts import (
        CandidateEval,
        DiscreteCandidate,
        DistogramOutput,
        EvalProtocol,
        Result,
    )
    from hallucination_lab.core.alphabet import AF3_ALPHABET_DIGEST

    def _build_zero_step_run(dest: Path, *, add_invented_opt_step: bool, invented_commit_seq: int | None = None) -> None:
        st = hl_storage.JobStore.create_exclusive(dest, run_id=f"run_{dest.name}")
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
            from hallucination_lab.contracts import SCHEMA_VERSION, sha256_canonical_json as _sha_canon
            sched_0 = {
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
            eff_0 = {"version": SCHEMA_VERSION, "schedule": sched_0}
            cfg_dig = _sha_canon(eff_0)
            st.write_static_json(
                "config/resolved_config.json",
                {"version": SCHEMA_VERSION, "config_digest": cfg_dig, "effective": eff_0, "sources": {}},
            )
            st.write_static_json("config/eval_protocol.json", hl_storage.eval_protocol_to_dict(proto))
            st.write_static_json(
                "config/problem_spec.json",
                {
                    "version": SCHEMA_VERSION,
                    "aa_alphabet": list("ARNDCQEGHILKMFPSTWYV"),
                    "root_seed": 0,
                    "init_mode": "sequence",
                    "design_vars": {"v0": 2},
                    "states": [{"state_id": "state_0"}],
                },
            )
            st.write_static_json(
                "config/schedule_spec.json",
                {"version": SCHEMA_VERSION, "planned_total_steps": 0, **sched_0},
            )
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
            dref = st.save_distogram_artifact(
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
            st.write_commit(ev0, distogram_file_refs={"state_0": dref})
            res_final = Result(
                result_id="res_final_0",
                role="final",
                commit_seq=0,
                candidate_eval=ev0,
                comparability_scope=proto.comparability_scope,
                available=True,
                valid_scope="completed",
            )
            res_best = Result(
                result_id="res_best_0",
                role="best",
                commit_seq=0,
                candidate_eval=ev0,
                comparability_scope=proto.comparability_scope,
                available=True,
                valid_scope="completed",
            )
            st.publish_revision(
                run_status=RunStatus.COMPLETED,
                config_digest=cfg_dig,
                input_digest="d" * 64,
                eval_protocol_digest=proto.eval_protocol_digest,
                provenance={"source": "v6_zero_step_regression"},
                resumable=False,
                non_resumable_reasons=("no_snapshots",),
                parent_ref=None,
                latest_commit_seq=0,
                num_commits=1,
                num_opt_steps=0,
                final_result=hl_storage.result_to_dict(res_final, distogram_file_refs={"state_0": dref}),
                best_result=hl_storage.result_to_dict(res_best, distogram_file_refs={"state_0": dref}),
                results_status_note="completed",
                stopped_early=False,
                stop_reason=None,
                exportable=True,
                elapsed_seconds=0.02,
                diagnostic=None,
                control_requests=[],
            )
        finally:
            st.close()
        if add_invented_opt_step:
            # Forge an on-disk invented opt_step with valid SHA-256 and re-signed manifest to test read-side rejection
            opt_dir = dest / "opt_steps"
            opt_dir.mkdir(parents=True, exist_ok=True)
            step_payload: dict[str, Any] = {
                "version": 1,
                "source_step": 0,
                "opt_loss": 0.5,
                "opt_terms": {"contact_mse": 0.5},
                "phase_id": "phase_0",
                "seq_rep_mode": "logits",
                "atomic_feature_mode": "dynamic_argmax",
                "recycle_count": 0,
            }
            if invented_commit_seq is not None:
                step_payload["commit_seq"] = invented_commit_seq
            step_raw = (json.dumps(step_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
            step_path = opt_dir / "step_000000.json"
            step_path.write_bytes(step_raw)
            step_sha = hashlib.sha256(step_raw).hexdigest()

            def _inject_invented_opt(m: dict[str, Any]) -> None:
                m["num_opt_steps"] = 1
                m["artifacts"]["opt_steps"] = [
                    {
                        "source_step": 0,
                        "relpath": "opt_steps/step_000000.json",
                        "sha256": step_sha,
                    }
                ]

            _resign_manifest(dest, _inject_invented_opt)

    # Genuine 0-step (commits=[0], num_opt_steps=0, opt_steps=[]) MUST pass check(export), export, status, and direct reports
    zero_ok_run = tmp_path / "zero_step_legit_run"
    _build_zero_step_run(zero_ok_run, add_invented_opt_step=False)
    zero_ok_exp = tmp_path / "zero_step_legit_exp"
    assert _run_real_cli(["status", "--run-dir", str(zero_ok_run)]).returncode == 0
    assert _run_real_cli(["check", "--operation", "export", "--run-dir", str(zero_ok_run), "--output", str(zero_ok_exp)]).returncode == 0
    assert not zero_ok_exp.exists()
    assert _run_real_cli(["export", "--run-dir", str(zero_ok_run), "--output", str(zero_ok_exp)]).returncode == 0
    assert (zero_ok_exp / "export_manifest.json").is_file()

    # Invented opt_step on 0-step run (num_opt_steps=1 with commit_seq=None, 0, or 1) MUST ALL reject INTEGRITY (4)
    for tag, cseq in (("no_cseq", None), ("cseq_0", 0), ("cseq_1", 1)):
        zbad_run = tmp_path / f"zero_step_invented_opt_{tag}"
        _build_zero_step_run(zbad_run, add_invented_opt_step=True, invented_commit_seq=cseq)
        zbad_before = snapshot_tree_hashes(zbad_run)
        zbad_exp = tmp_path / f"zero_step_invented_exp_{tag}"
        for lbl, cmd in (
            ("status", ["status", "--run-dir", str(zbad_run)]),
            ("check(export)", ["check", "--operation", "export", "--run-dir", str(zbad_run), "--output", str(zbad_exp)]),
            ("export", ["export", "--run-dir", str(zbad_run), "--output", str(zbad_exp)]),
        ):
            pr = _run_real_cli(cmd)
            assert pr.returncode == 4 and _parse_single_json(pr.stderr)["error"]["code"] == "INTEGRITY", (
                f"0-step invented opt_step ({tag}) via {lbl} must fail INTEGRITY (4), "
                f"got rc={pr.returncode}, stdout={pr.stdout!r}, stderr={pr.stderr!r}"
            )
        # Even load_run_state(verify_artifacts=False) enforces manifest semantics -> INTEGRITY;
        # also feed raw on-disk manifest JSON directly to standalone reports.verify_exportable_run -> INTEGRITY.
        with pytest.raises(HallucinationLabError) as ei_zst:
            hl_storage.load_run_state(zbad_run, verify_artifacts=False)
        assert ei_zst.value.diagnostic.code == ErrorCode.INTEGRITY
        zbad_ptr = json.loads((zbad_run / "current.json").read_text(encoding="utf-8"))
        zbad_raw_manifest = json.loads((zbad_run / zbad_ptr["manifest_relpath"]).read_text(encoding="utf-8"))
        with pytest.raises(HallucinationLabError) as ei_zrep:
            hl_reports.verify_exportable_run(run_dir=zbad_run, manifest=zbad_raw_manifest, export_format="json")
        assert ei_zrep.value.diagnostic.code == ErrorCode.INTEGRITY
        assert not zbad_exp.exists()
        assert snapshot_tree_hashes(zbad_run) == zbad_before

    # Positive control: untampered resumed run exports cleanly
    ok_exp = tmp_path / "exp_ok_resumed"
    assert _run_real_cli(["check", "--operation", "export", "--run-dir", str(run_resumed), "--output", str(ok_exp)]).returncode == 0
    assert not ok_exp.exists()
    assert _run_real_cli(["export", "--run-dir", str(run_resumed), "--output", str(ok_exp)]).returncode == 0
    assert (ok_exp / "export_manifest.json").is_file()

    # === check(export) vs export missing intermediate parent parity (zero precheck side effects) ===
    missing_parent = tmp_path / "missing_mid_parent_v6"
    nested_dest = missing_parent / "exp_nested_out"
    assert not missing_parent.exists()

    p_chk_nested = _run_real_cli(
        ["check", "--operation", "export", "--run-dir", str(run_resumed), "--output", str(nested_dest)]
    )
    assert not missing_parent.exists(), "check(export) must NOT create missing intermediate parent directory!"
    assert not nested_dest.exists()

    p_exp_nested = _run_real_cli(
        ["export", "--run-dir", str(run_resumed), "--output", str(nested_dest)]
    )
    assert p_chk_nested.returncode == p_exp_nested.returncode, (
        f"check(export) rc={p_chk_nested.returncode} disagreed with actual export rc={p_exp_nested.returncode} "
        f"for missing intermediate parent!\ncheck stderr={p_chk_nested.stderr!r}\nexport stderr={p_exp_nested.stderr!r}"
    )
    if p_chk_nested.returncode == 0:
        assert (nested_dest / "export_manifest.json").is_file()
    else:
        assert p_chk_nested.returncode == 3
        assert _parse_single_json(p_chk_nested.stderr)["error"]["code"] == "DESTINATION"
        assert _parse_single_json(p_exp_nested.stderr)["error"]["code"] == "DESTINATION"
        assert not missing_parent.exists()

    # === reports atomic write short-write & zero-progress resilience ===
    orig_os_write = os.write
    short_calls = {"count": 0}

    def _short_write(fd: int, data: bytes | bytearray | memoryview) -> int:
        short_calls["count"] += 1
        chunk = bytes(data)[:17]
        return orig_os_write(fd, chunk)

    short_exp = tmp_path / "exp_short_write_ok"
    monkeypatch.setattr(os, "write", _short_write)
    try:
        r_sw = api.export(Request(operation="export", inputs={"run_dir": str(run_resumed), "output_dir": str(short_exp)}))
    finally:
        monkeypatch.setattr(os, "write", orig_os_write)

    assert r_sw.request_status == RequestStatus.DONE
    assert short_calls["count"] > 10
    sw_manifest = json.loads((short_exp / "export_manifest.json").read_text(encoding="utf-8"))
    for rel, expected_sha in sw_manifest["file_hashes"].items():
        actual_sha = hashlib.sha256((short_exp / rel).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Short-write truncated exported file {rel}!"

    # Zero-progress os.write -> must raise coded error and NOT leave published export_manifest.json
    zero_exp = tmp_path / "exp_zero_write_fail"

    def _zero_write(fd: int, data: bytes | bytearray | memoryview) -> int:
        del fd, data
        return 0

    monkeypatch.setattr(os, "write", _zero_write)
    try:
        with pytest.raises(HallucinationLabError) as ei_zw:
            api.export(Request(operation="export", inputs={"run_dir": str(run_resumed), "output_dir": str(zero_exp)}))
    finally:
        monkeypatch.setattr(os, "write", orig_os_write)

    assert ei_zw.value.diagnostic.code != ErrorCode.INTERNAL
    assert not (zero_exp / "export_manifest.json").exists()


# ---------------------------------------------------------------------------
# 3. Optimizer host tuple/list & mapping-key semantics across
#    real cross-process checkpoint + stop + resume
# ---------------------------------------------------------------------------


def test_v6_optimizer_tuple_list_and_key_semantics_cross_process_resume(tmp_path: Path) -> None:
    """Custom optimizer tuple/list types survive real cross-process CLI checkpoint/resume; colliding non-str keys rejected."""
    cfg = make_compact_single_state_config(
        total_steps=4,
        precision_preset="fp32_verification",
        eval_rng_policy="per_step",
        optimizer_id="m4_v6.tuple_list_opt",
        optimizer_version="1.0.0",
        optimizer_params={"lr": 0.5},
        optimizer_state_version=1,
        optimizer_restore_compatibility="m4_v6.tuple_list_opt:v1",
        learning_rate=0.5,
    )
    toml_path = write_toml_config(tmp_path / "opt_tuple_list.toml", cfg)

    # Continuous Run A
    run_a = tmp_path / "opt_run_a"
    p_a = _run_worker_cli(
        [
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(run_a),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
            "--optimizer-impl",
            TUPLE_LIST_OPT_REF,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
    )
    assert p_a.returncode == 0, f"Run A failed:\n{p_a.stdout}\n{p_a.stderr}"

    # Mid-run checkpoint + stop Run B
    run_b = tmp_path / "opt_run_b"
    ready_b = tmp_path / "opt_b.ready"
    release_b = tmp_path / "opt_b.release"
    proc_b = _spawn_worker_cli(
        [
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(run_b),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
            "--optimizer-impl",
            TUPLE_LIST_OPT_REF,
        ],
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
    assert 0 < int(d_b["payload"]["snapshots"][0]["commit_seq"]) < 4

    # Cross-process CLI resume into Run C (deserialize_state strictly asserts exact tuple vs list types!)
    run_c = tmp_path / "opt_run_c"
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
            "--optimizer-impl",
            TUPLE_LIST_OPT_REF,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
    )
    assert p_c.returncode == 0, f"Cross-process resume lost tuple/list semantics:\n{p_c.stdout}\n{p_c.stderr}"
    d_c = _parse_single_json(p_c.stdout)
    assert d_c["run_status"] == "COMPLETED" and d_c["payload"]["num_commits"] == 5

    # Continuity check between Run A and Run C
    hist_a = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_a / "commits").glob("commit_*.json"))]
    hist_c = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_c / "commits").glob("commit_*.json"))]
    for ca, cc in zip(hist_a, hist_c):
        assert ca["candidate"]["seq_digest"] == cc["candidate"]["seq_digest"]
        assert abs(float(ca["eval_score"]) - float(cc["eval_score"])) <= 1e-6

    # Negative: non-str / colliding mapping keys ({1: ..., "1": ...}) in optimizer serialize_state MUST fail explicitly before publishing snapshot!
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["optimizer"]["id"] = "m4_v6.colliding_key_opt"
    bad_cfg["optimizer"]["restore_compatibility"] = "m4_v6.colliding_key_opt:v1"
    bad_run = tmp_path / "opt_bad_keys_run"

    def _queue_cp(_rid: str, rdir: Path) -> None:
        api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    with pytest.raises(HallucinationLabError) as ei_bk:
        api.run(
            Request(operation="run", inputs={"output_dir": str(bad_run)}, config=bad_cfg),
            extensions=ExtensionBindings(
                opt_loss=ExtensionRef(PURE_HARD_LOSS_REF),
                optimizer=ExtensionRef(COLLIDING_KEY_OPT_REF),
            ),
            adapter=LoadedParamsShapedCpuAdapter(),
            on_run_started=_queue_cp,
        )
    assert ei_bk.value.diagnostic.code == ErrorCode.CONTRACT, (
        f"Expected explicit CONTRACT rejection for colliding/non-str optimizer keys, got {ei_bk.value.diagnostic}"
    )
    st_bad = api.status(Request(operation="status", inputs={"run_dir": str(bad_run)}))
    assert st_bad.run_status == RunStatus.FAILED
    assert len(st_bad.payload["snapshots"]) == 0, "Corrupt snapshot with colliding keys must NOT be published!"


# ---------------------------------------------------------------------------
# 4. bfloat16 init_vars_path NPZ public handling (no INTERNAL)
# ---------------------------------------------------------------------------


def test_v6_bf16_init_vars_npz_public_path(tmp_path: Path) -> None:
    """Self-described BF16 NPZ round-trips bit-exactly through check/run/resume; raw np.savez |V2 fails cleanly as CONFIG (2), never INTEGRITY/INTERNAL."""
    import ml_dtypes
    from hallucination_lab import storage as hl_storage

    # Include negative zero, normal, and subnormal finite bfloat16 bit patterns
    raw_u16 = np.array(
        [0x8000, 0x0000, 0x0001, 0x3F80, 0xBF80, 0x3E80, 0x4049, 0xC120] * 10,
        dtype=np.uint16,
    ).reshape(4, 20)
    bf16_arr = raw_u16.view(ml_dtypes.bfloat16)
    exts = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    # --- Path A: Self-described Hallucination-Lab BF16 NPZ (e.g. saved design_vars.npz) ---
    self_bf16_npz = tmp_path / "init_bf16_self_described.npz"
    hl_storage.save_arrays_npz_atomic(self_bf16_npz, {"v_core": bf16_arr})
    orig_self_bytes = self_bf16_npz.read_bytes()

    cfg_ok = make_compact_single_state_config(total_steps=2, precision_preset="fp32_verification")
    cfg_ok["problem"]["init_mode"] = "explicit"
    cfg_ok["problem"].pop("init_sequences", None)
    cfg_ok["problem"].pop("init_sequence_logit", None)
    cfg_ok["problem"]["init_vars_path"] = str(self_bf16_npz)

    chk = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_ok),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert chk.request_status == RequestStatus.DONE and chk.payload["ok"] is True

    run_dir = tmp_path / "bf16_init_run"

    def _queue_cp(_rid: str, rdir: Path) -> None:
        api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    r_run = api.run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg_ok),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
        on_run_started=_queue_cp,
    )
    assert r_run.run_status == RunStatus.COMPLETED
    prob_spec = json.loads((run_dir / "config" / "problem_spec.json").read_text(encoding="utf-8"))
    blob_rel = prob_spec["init_vars_blob_rel"]
    assert (run_dir / blob_rel).read_bytes() == orig_self_bytes
    restored_bf16 = np.asarray(prob_spec["init_vars"]["v_core"], dtype=np.float64).astype(ml_dtypes.bfloat16)
    assert np.array_equal(restored_bf16.view(np.uint16), raw_u16), (
        "Self-described bfloat16 init_vars_path did not preserve exact finite bf16 bit patterns in problem_spec.json"
    )
    snap_id = r_run.payload["snapshots"][0]["snapshot_id"]
    res_dir = tmp_path / "bf16_init_resumed"
    r_res = api.resume(
        Request(operation="resume", inputs={"run_dir": str(run_dir), "snapshot_id": snap_id, "output_dir": str(res_dir)}),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert r_res.run_status == RunStatus.COMPLETED
    assert (res_dir / blob_rel).read_bytes() == orig_self_bytes

    # --- Path B: Raw np.savez(bf16) writing opaque |V2 void header -> rejected cleanly as CONFIG (exit 2), NOT INTEGRITY/INTERNAL ---
    raw_bf16_npz = tmp_path / "init_bf16_raw_v2.npz"
    np.savez(raw_bf16_npz, v_core=bf16_arr)
    cfg_raw = copy.deepcopy(cfg_ok)
    cfg_raw["problem"]["init_vars_path"] = str(raw_bf16_npz)

    with pytest.raises(HallucinationLabError) as ei_chk_raw:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_raw),
            extensions=exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert ei_chk_raw.value.diagnostic.code == ErrorCode.CONFIG, (
        f"Raw |V2 bf16 NPZ must fail with CONFIG (not INTEGRITY/INTERNAL), got {ei_chk_raw.value.diagnostic}"
    )
    assert ei_chk_raw.value.diagnostic.phase == "config.inputs"

    bad_run_dir = tmp_path / "bf16_raw_run"
    with pytest.raises(HallucinationLabError) as ei_run_raw:
        api.run(
            Request(operation="run", inputs={"output_dir": str(bad_run_dir)}, config=cfg_raw),
            extensions=exts,
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert ei_run_raw.value.diagnostic.code == ErrorCode.CONFIG
    assert not bad_run_dir.exists()

    raw_toml = write_toml_config(tmp_path / "bf16_raw.toml", cfg_raw)
    p_raw_cli = _run_real_cli(
        ["check", "--operation", "run", "--config", str(raw_toml), "--loss-impl", PURE_HARD_LOSS_REF]
    )
    assert p_raw_cli.returncode == 2
    assert _parse_single_json(p_raw_cli.stderr)["error"]["code"] == "CONFIG"
