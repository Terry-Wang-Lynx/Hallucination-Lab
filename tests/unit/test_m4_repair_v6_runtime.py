"""Focused unit & contract regression tests for M4 v6 runtime & API repairs.

Covers api.py and runtime.py invariants:
1. Front-loaded request-intrinsic USAGE checks (extension conflicts, bad
   extension bindings/syntax) strictly before READ and CONFIG across API and CLI.
2. Generalized lexicographic field ordering within Stage 1 USAGE across
   run, export, score, resume, check, and Request envelope (API & CLI parity).
3. Honest check(stop) / check(checkpoint) / check(export) / export / status
   integrity truth wired to shared storage.verify_manifest_artifacts without
   mutating damaged runs and while preserving CONTRACT > INTEGRITY > DESTINATION.
4. Runtime optimizer serialized host state losslessness: preserves exact tuple vs list,
   rejects non-str mapping keys (preventing silent str-coercion/collision), rejects
   unsupported/non-finite leaves cleanly BEFORE snapshot publication, verified through
   public custom optimizer checkpoint & resume paths.
5. BF16 init_vars NPZ assessment & handling: exhaustive 65,280 finite bf16 bit-exact
   round-trip through JSON, legitimate HL-encoded BF16 NPZ end-to-end check/run/resume,
   and clean Stage 3 CONFIG rejection of raw np.savez |V2 void / unsupported NPZ inputs.

Self-contained: zero external archive or GPU hardware dependencies.
"""

from __future__ import annotations

import copy
from enum import Enum
import hashlib
import io
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, NamedTuple

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

import hallucination_lab.api as api
import hallucination_lab.cli as cli
from hallucination_lab.contracts import (
    DesignSpace,
    DesignVars,
    Diagnostic,
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    OptimizerMetadata,
    OptimizerState,
    PrecisionPolicy,
    Request,
    RequestStatus,
    RunStatus,
    SCHEMA_VERSION,
)
import hallucination_lab.runtime as runtime
import hallucination_lab.storage as storage
from tests.unit.test_m4_reports_runtime_api_cli import (
    _LoadedParamsOnlyAdapter,
    _example_extensions,
    _make_base_config,
)


# ---------------------------------------------------------------------------
# Helpers & Self-Contained Importable Custom Optimizers (ExtensionRef targets)
# ---------------------------------------------------------------------------

def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _run_cli(
    argv: list[str],
    *,
    extensions: ExtensionBindings | None = None,
    adapter: Any = None,
) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = cli.main(argv, extensions=extensions, adapter=adapter, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _write_minimal_toml_config(path: Path, cfg: Mapping[str, Any]) -> Path:
    """Serialize a minimal test config dict to valid UTF-8 TOML without external deps."""
    lines: list[str] = [f"version = {int(cfg['version'])}"]

    def _toml_val(v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            return repr(v)
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(_toml_val(x) for x in v) + "]"
        if isinstance(v, Mapping):
            inner = ", ".join(f"{json.dumps(str(k))} = {_toml_val(val)}" for k, val in sorted(v.items()))
            return "{ " + inner + " }"
        raise TypeError(f"Unsupported TOML test value: {type(v)}")

    for sec in ("run", "model", "precision", "loss", "optimizer", "eval"):
        if sec not in cfg:
            continue
        lines.append(f"\n[{sec}]")
        for k, v in cfg[sec].items():
            if v is None:
                continue
            if isinstance(v, Mapping):
                continue
            lines.append(f"{k} = {_toml_val(v)}")
        for k, v in cfg[sec].items():
            if isinstance(v, Mapping):
                lines.append(f"\n[{sec}.{k}]")
                for sk, sv in v.items():
                    if sv is not None:
                        lines.append(f"{sk} = {_toml_val(sv)}")

    sched = cfg["schedule"]
    lines.append("\n[schedule]")
    for k, v in sched.items():
        if k != "phases" and v is not None:
            lines.append(f"{k} = {_toml_val(v)}")
    for ph in sched.get("phases", []):
        lines.append("\n[[schedule.phases]]")
        for k, v in ph.items():
            if v is not None:
                lines.append(f"{k} = {_toml_val(v)}")

    prob = cfg["problem"]
    lines.append("\n[problem]")
    for k, v in prob.items():
        if k in ("states", "design_vars") or v is None:
            continue
        lines.append(f"{k} = {_toml_val(v)}")
    lines.append("\n[problem.design_vars]")
    for k, v in prob["design_vars"].items():
        lines.append(f"{json.dumps(str(k))} = {_toml_val(v)}")
    for st in prob["states"]:
        lines.append("\n[[problem.states]]")
        for k, v in st.items():
            if k in ("chains", "design_bindings") or v is None:
                continue
            lines.append(f"{k} = {_toml_val(v)}")
        for ch in st["chains"]:
            lines.append("\n[[problem.states.chains]]")
            for k, v in ch.items():
                if v is not None:
                    lines.append(f"{k} = {_toml_val(v)}")
        for b in st.get("design_bindings", []):
            lines.append("\n[[problem.states.design_bindings]]")
            for k, v in b.items():
                if v is not None:
                    lines.append(f"{k} = {_toml_val(v)}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class _StrictTupleListOptimizer:
    """Importable custom OptimizerProtocol that requires exact tuple/list/escaped-key preservation."""

    def __init__(self, *, lr: float = 0.05) -> None:
        self._lr = float(lr)
        self._meta = OptimizerMetadata(
            optimizer_id="tests.v6.strict_tuple_list_opt",
            optimizer_version="1.0.0",
            params={"lr": self._lr},
            state_version=1,
            restore_compatibility="exact",
        )

    @property
    def metadata(self) -> OptimizerMetadata:
        return self._meta

    def init(self, design_vars: DesignVars, design_space: DesignSpace, precision_policy: PrecisionPolicy) -> OptimizerState:
        vel = {vid: jnp.zeros_like(arr) for vid, arr in sorted(design_vars.items())}
        return OptimizerState(
            optimizer_id=self._meta.optimizer_id,
            optimizer_version=self._meta.optimizer_version,
            state_version=self._meta.state_version,
            step=0,
            payload={
                "velocity": vel,
                "param_dtype": precision_policy.param_dtype,
                "tuple_meta": ("phase_tag", (10, 20), ["inner_list", 30]),
                "list_meta": ["list_tag", (40, 50), ["nested_list"]],
                "escaped_user_map": {"__hl_opt_leaf__": "tuple", "pair": ("k", "v")},
                "scalar_0d": np.asarray(0.125, dtype=np.float64),
                "bf16_vec": np.asarray([1.5, -2.25], dtype=ml_dtypes.bfloat16),
            },
        )

    def step(
        self,
        design_vars: DesignVars,
        grads: Mapping[str, Any],
        state: OptimizerState,
        sched_opt_params: Mapping[str, Any],
        rng_key: Any,
        obs: Any = None,
    ) -> tuple[DesignVars, OptimizerState, Mapping[str, float]]:
        _ = (rng_key, obs)
        raw_lr = sched_opt_params.get("learning_rate")
        eff_lr = float(raw_lr) if raw_lr is not None else self._lr
        new_vars: dict[str, Any] = {}
        new_vel: dict[str, Any] = {}
        for vid in sorted(design_vars):
            g = grads[vid]
            v_next = 0.5 * state.payload["velocity"][vid] + g
            new_vel[vid] = v_next
            new_vars[vid] = design_vars[vid] - eff_lr * v_next
        next_step = int(state.step) + 1
        next_state = OptimizerState(
            optimizer_id=state.optimizer_id,
            optimizer_version=state.optimizer_version,
            state_version=state.state_version,
            step=next_step,
            payload={
                "velocity": new_vel,
                "param_dtype": str(state.payload["param_dtype"]),
                "tuple_meta": ("phase_tag", (10 + next_step, 20), ["inner_list", 30 + next_step]),
                "list_meta": ["list_tag", (40, 50 + next_step), ["nested_list"]],
                "escaped_user_map": {"__hl_opt_leaf__": "tuple", "pair": ("k", f"v{next_step}")},
                "scalar_0d": np.asarray(0.125 * next_step, dtype=np.float64),
                "bf16_vec": np.asarray([1.5, -2.25 + next_step], dtype=ml_dtypes.bfloat16),
            },
        )
        return MappingProxyType(new_vars), next_state, {"eff_lr": eff_lr}

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        return MappingProxyType({
            "optimizer_id": state.optimizer_id,
            "optimizer_version": state.optimizer_version,
            "state_version": int(state.state_version),
            "step": int(state.step),
            "param_dtype": state.payload["param_dtype"],
            "velocity": {
                vid: np.array(np.asarray(arr), copy=True)
                for vid, arr in sorted(state.payload["velocity"].items())
            },
            "tuple_meta": state.payload["tuple_meta"],
            "list_meta": state.payload["list_meta"],
            "escaped_user_map": MappingProxyType(dict(state.payload["escaped_user_map"])),
            "scalar_0d": state.payload["scalar_0d"],
            "bf16_vec": state.payload["bf16_vec"],
        })

    def deserialize_state(
        self,
        host_payload: Mapping[str, Any],
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        # Strict container type verification — fails if tuple degraded to list!
        tm = host_payload["tuple_meta"]
        lm = host_payload["list_meta"]
        em = host_payload["escaped_user_map"]
        if type(tm) is not tuple or type(tm[1]) is not tuple or type(tm[2]) is not list:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="test.deserialize",
                    field="tuple_meta",
                    message=f"tuple_meta container types degraded: {type(tm).__name__}, {type(tm[1]).__name__}, {type(tm[2]).__name__}",
                )
            )
        if type(lm) is not list or type(lm[1]) is not tuple or type(lm[2]) is not list:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="test.deserialize",
                    field="list_meta",
                    message=f"list_meta container types degraded: {type(lm).__name__}, {type(lm[1]).__name__}, {type(lm[2]).__name__}",
                )
            )
        if not isinstance(em, Mapping) or em.get("__hl_opt_leaf__") != "tuple" or type(em.get("pair")) is not tuple:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="test.deserialize",
                    field="escaped_user_map",
                    message="escaped_user_map failed bijective round-trip",
                )
            )
        s0 = host_payload["scalar_0d"]
        bf = host_payload["bf16_vec"]
        if getattr(s0, "shape", None) != () or str(getattr(s0, "dtype", "")) != "float64":
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="test.deserialize",
                    field="scalar_0d",
                    message=f"0-D scalar_0d mismatch: shape={getattr(s0, 'shape', None)} dtype={getattr(s0, 'dtype', None)}",
                )
            )
        if str(getattr(bf, "dtype", "")) != "bfloat16":
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="test.deserialize",
                    field="bf16_vec",
                    message=f"bf16_vec dtype mismatch: {getattr(bf, 'dtype', None)}",
                )
            )
        vel = {
            vid: jnp.asarray(host_payload["velocity"][vid])
            for vid in sorted(design_space.vars)
        }
        return OptimizerState(
            optimizer_id=str(host_payload["optimizer_id"]),
            optimizer_version=str(host_payload["optimizer_version"]),
            state_version=int(host_payload["state_version"]),
            step=int(host_payload["step"]),
            payload={
                "velocity": vel,
                "param_dtype": str(host_payload["param_dtype"]),
                "tuple_meta": tm,
                "list_meta": lm,
                "escaped_user_map": dict(em),
                "scalar_0d": s0,
                "bf16_vec": bf,
            },
        )


def build_strict_tuple_list_opt(*, lr: float = 0.05) -> _StrictTupleListOptimizer:
    return _StrictTupleListOptimizer(lr=lr)


class _BadHostPayloadOptimizer(_StrictTupleListOptimizer):
    """Custom optimizer returning intentionally invalid serialized host states for negative checkpoint tests."""

    def __init__(self, *, lr: float = 0.05, mode: str = "colliding_keys") -> None:
        super().__init__(lr=lr)
        self._mode = mode
        self._meta = OptimizerMetadata(
            optimizer_id="tests.v6.bad_host_opt",
            optimizer_version="1.0.0",
            params={"lr": float(lr), "mode": str(mode)},
            state_version=1,
            restore_compatibility="exact",
        )

    def serialize_state(self, state: OptimizerState) -> Any:
        if self._mode == "colliding_keys":
            return {1: "from_int_key", "1": "from_str_key"}
        if self._mode == "unsupported_set":
            return {"step": int(state.step), "bad_set": {1, 2, 3}}
        if self._mode == "non_finite_float":
            return {"step": int(state.step), "bad_float": float("nan")}
        if self._mode == "non_mapping_root":
            return [int(state.step), "not_a_mapping"]
        raise ValueError(f"Unknown mode {self._mode!r}")


def build_bad_host_opt(*, lr: float = 0.05, mode: str = "colliding_keys") -> _BadHostPayloadOptimizer:
    return _BadHostPayloadOptimizer(lr=lr, mode=mode)


class _SampleNamedTuple(NamedTuple):
    a: int
    b: int


class _SampleEnum(Enum):
    MODE_A = "a"


# ---------------------------------------------------------------------------
# 1. Front-loaded Request-Intrinsic USAGE Precedence (API & CLI)
# ---------------------------------------------------------------------------

def test_v6_astra2_extension_conflict_beats_read_and_config_api_and_cli(tmp_path: Path) -> None:
    """Conflicting same-role extension declarations MUST fail USAGE before READ or CONFIG."""
    missing_cfg = str(tmp_path / "does_not_exist.toml")
    example_cfg = str(Path(__file__).resolve().parents[2] / "examples" / "custom_extensions.toml")
    assert Path(example_cfg).is_file()

    conflict_exts = ExtensionBindings(
        opt_loss=ExtensionRef("examples.m4_custom_extensions:build_contact_loss"),
    )

    # 1. API check(run): missing config + conflicting opt_loss/loss_impl -> USAGE (not READ!)
    with pytest.raises(HallucinationLabError) as ei:
        api.check(
            Request(
                operation="check",
                version=999,  # Even bad version (Stage 3 CONFIG) must lose to Stage 1 USAGE
                inputs={
                    "target_operation": "run",
                    "config_path": missing_cfg,
                    "loss_impl": "other.mod:other_loss",
                },
            ),
            extensions=conflict_exts,
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.loss_impl"

    # 2. API check(run): bundled example config (missing weights) + conflict -> USAGE (not CONFIG!)
    with pytest.raises(HallucinationLabError) as ei:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "run",
                    "config_path": example_cfg,
                    "loss_impl": "other.mod:other_loss",
                },
            ),
            extensions=conflict_exts,
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.loss_impl"

    # 3. API check(run): live in-process object vs inputs.loss_impl + missing config -> USAGE
    with pytest.raises(HallucinationLabError) as ei:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "run",
                    "config_path": missing_cfg,
                    "loss_impl": "other.mod:other_loss",
                },
            ),
            extensions=ExtensionBindings(opt_loss=object()),  # type: ignore[arg-type]
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.loss_impl"

    # 4. API run(), score(), check(score), resume(), check(resume): conflict beats missing source READ
    with pytest.raises(HallucinationLabError) as ei:
        api.run(
            Request(
                operation="run",
                inputs={
                    "config_path": missing_cfg,
                    "output_dir": str(tmp_path / "unused_out"),
                    "loss_impl": "other.mod:other_loss",
                },
            ),
            extensions=conflict_exts,
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.loss_impl"

    with pytest.raises(HallucinationLabError) as ei:
        api.score(
            Request(
                operation="score",
                inputs={
                    "config_path": missing_cfg,
                    "eval_loss_impl": "other.mod:eval_a",
                },
            ),
            extensions=ExtensionBindings(eval_loss=ExtensionRef("other.mod:eval_b")),
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.eval_loss_impl"

    with pytest.raises(HallucinationLabError) as ei:
        api.resume(
            Request(
                operation="resume",
                inputs={
                    "snapshot_ref": str(tmp_path / "missing_snap"),
                    "output_dir": str(tmp_path / "unused_res"),
                    "optimizer_impl": "other.mod:opt_a",
                },
            ),
            extensions=ExtensionBindings(optimizer=ExtensionRef("other.mod:opt_b")),
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.optimizer_impl"

    # 5. Invalid extensions type & invalid string syntax in ExtensionBindings beat READ
    with pytest.raises(HallucinationLabError) as ei:
        api.check(
            Request(operation="check", inputs={"target_operation": "run", "config_path": missing_cfg}),
            extensions="not_bindings",  # type: ignore[arg-type]
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "extensions"

    with pytest.raises(HallucinationLabError) as ei:
        api.check(
            Request(operation="check", inputs={"target_operation": "run", "config_path": missing_cfg}),
            extensions=ExtensionBindings(opt_loss="bad_no_colon"),
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "extensions.opt_loss"

    with pytest.raises(HallucinationLabError) as ei:
        api.execute(
            Request(operation="status", inputs={"run_dir": str(tmp_path / "missing_run")}),
            extensions="not_bindings",  # type: ignore[arg-type]
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "extensions"

    # 6. CLI parity: check --operation run with missing config + conflicting loss_impl/extensions -> exit 2 USAGE
    rc, out, err = _run_cli(
        ["check", "--operation", "run", "--config", missing_cfg, "--loss-impl", "other.mod:other_loss"],
        extensions=conflict_exts,
    )
    assert rc == 2 and out == ""
    doc = json.loads(err)
    assert doc["error"]["code"] == "USAGE"
    assert doc["error"]["field"] == "inputs.loss_impl"

    # 7. Positive case: identical spec across inputs.loss_impl and extensions.opt_loss is NOT a conflict
    cfg = _make_base_config(steps=1)
    toml_path = _write_minimal_toml_config(tmp_path / "valid_same_ext.toml", cfg)
    same_spec = "examples.m4_custom_extensions:build_contact_loss"
    rec = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "run", "config_path": str(toml_path), "loss_impl": same_spec},
        ),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(same_spec)),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert rec.request_status == RequestStatus.DONE
    assert rec.payload["ok"] is True

    rc_ok, out_ok, err_ok = _run_cli(
        ["check", "--operation", "run", "--config", str(toml_path), "--loss-impl", same_spec],
        extensions=ExtensionBindings(opt_loss=ExtensionRef(same_spec)),
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert rc_ok == 0 and err_ok == ""
    assert json.loads(out_ok)["payload"]["ok"] is True


# ---------------------------------------------------------------------------
# 2. Generalized Lexicographic Field Ordering in Stage 1 USAGE
# ---------------------------------------------------------------------------

def test_v6_astra2_lexicographic_field_ordering_across_ops_api_and_cli(tmp_path: Path) -> None:
    """Simultaneous same-stage USAGE errors MUST report the lexicographically first field (API & CLI)."""
    # run: inputs.config_path < inputs.output_dir
    with pytest.raises(HallucinationLabError) as ei:
        api.run(Request(operation="run", inputs={"config_path": "", "output_dir": ""}))
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.config_path"

    rc, out, err = _run_cli(["run", "--config", "", "--output", ""])
    assert rc == 2 and out == ""
    assert json.loads(err)["error"]["field"] == "inputs.config_path"

    # check(run): inputs.config_path < inputs.output_dir
    rc, out, err = _run_cli(["check", "--operation", "run", "--config", "", "--output", ""])
    assert rc == 2 and out == ""
    assert json.loads(err)["error"]["field"] == "inputs.config_path"

    # run with base_dir="" too: inputs.base_dir < inputs.config_path < inputs.output_dir
    with pytest.raises(HallucinationLabError) as ei:
        api.run(Request(operation="run", inputs={"base_dir": "", "config_path": "", "output_dir": ""}))
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.base_dir"

    # export: inputs.output_dir < inputs.run_dir
    with pytest.raises(HallucinationLabError) as ei:
        api.export(Request(operation="export", inputs={"run_dir": "", "output_dir": ""}))
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.output_dir"

    rc, out, err = _run_cli(["export", "--run-dir", "", "--output", ""])
    assert rc == 2 and out == ""
    assert json.loads(err)["error"]["field"] == "inputs.output_dir"

    # check(export): inputs.output_dir < inputs.run_dir
    rc, out, err = _run_cli(["check", "--operation", "export", "--run-dir", "", "--output", ""])
    assert rc == 2 and out == ""
    assert json.loads(err)["error"]["field"] == "inputs.output_dir"

    # score: inputs.candidate_path < inputs.config_path
    with pytest.raises(HallucinationLabError) as ei:
        api.score(Request(operation="score", inputs={"config_path": "", "candidate_path": ""}))
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.candidate_path"

    rc, out, err = _run_cli(["score", "--config", "", "--candidate", ""])
    assert rc == 2 and out == ""
    assert json.loads(err)["error"]["field"] == "inputs.candidate_path"

    # resume: inputs.output_dir < inputs.run_dir < inputs.snapshot_id
    with pytest.raises(HallucinationLabError) as ei:
        api.resume(Request(operation="resume", inputs={"output_dir": "", "run_dir": "", "snapshot_id": ""}))
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.output_dir"

    with pytest.raises(HallucinationLabError) as ei:
        api.resume(
            Request(
                operation="resume",
                inputs={"output_dir": str(tmp_path / "res_out"), "run_dir": "", "snapshot_id": ""},
            )
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.run_dir"

    # Multiple extension conflicts: inputs.eval_loss_impl < inputs.loss_impl
    with pytest.raises(HallucinationLabError) as ei:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "run",
                    "config_path": str(tmp_path / "missing.toml"),
                    "loss_impl": "a.b:c",
                    "eval_loss_impl": "e.f:g",
                },
            ),
            extensions=ExtensionBindings(opt_loss="a.b:d", eval_loss="e.f:h"),
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.eval_loss_impl"

    # Empty config_path + extension conflict: inputs.config_path < inputs.loss_impl
    with pytest.raises(HallucinationLabError) as ei:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": "", "loss_impl": "a.b:c"},
            ),
            extensions=ExtensionBindings(opt_loss="a.b:d"),
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "inputs.config_path"

    # Request envelope: config < inputs
    with pytest.raises(HallucinationLabError) as ei:
        api.run(Request(operation="run", inputs=123, config=456))  # type: ignore[arg-type]
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "config"

    # check(run) missing config source + invalid extensions type: config < extensions
    with pytest.raises(HallucinationLabError) as ei:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}),
            extensions="not_bindings",  # type: ignore[arg-type]
        )
    assert ei.value.diagnostic.code == ErrorCode.USAGE
    assert ei.value.diagnostic.field == "config"


# ---------------------------------------------------------------------------
# 3. Honest check(stop) / Public Path Integrity Parity
# ---------------------------------------------------------------------------

def test_v6_astra4_check_stop_and_public_paths_share_integrity_truth(tmp_path: Path) -> None:
    """check(stop), status, check(status), check(export), export, stop MUST share storage integrity truth."""
    intact_dir = tmp_path / "intact_run"
    live_check_results: dict[str, Any] = {}

    def _on_started(_rid: str, rdir: Path) -> None:
        # While owner lock is alive, check(stop) and check(checkpoint) MUST succeed honestly!
        rec_cs = api.check(Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(rdir)}))
        rec_cc = api.check(Request(operation="check", inputs={"target_operation": "checkpoint", "run_dir": str(rdir)}))
        live_check_results["check_stop_live"] = rec_cs.payload["run_summary"]
        live_check_results["check_cp_live"] = rec_cc.payload["run_summary"]
        # Submit genuine checkpoint request so intact_dir has a confirmed snapshot
        api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    r = api.run(
        Request(operation="run", inputs={"output_dir": str(intact_dir)}, config=_make_base_config(steps=2)),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(),
        on_run_started=_on_started,
    )
    assert r.run_status == RunStatus.COMPLETED
    assert len(r.payload["snapshots"]) == 1
    snap_id = r.payload["snapshots"][0]["snapshot_id"]
    assert live_check_results["check_stop_live"]["run_status"] == "RUNNING"
    assert live_check_results["check_stop_live"]["liveness"] == "alive"
    assert live_check_results["check_stop_live"]["exportable"] is False
    assert live_check_results["check_cp_live"]["run_status"] == "RUNNING"

    # Baseline: intact terminal run succeeds consistently across all public paths (API & CLI)
    st_ok = api.status(Request(operation="status", inputs={"run_dir": str(intact_dir)}))
    cs_ok = api.check(Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(intact_dir)}))
    ce_ok = api.check(Request(operation="check", inputs={"target_operation": "export", "run_dir": str(intact_dir)}))
    assert st_ok.payload["run_status"] == "COMPLETED"
    assert cs_ok.payload["run_summary"]["run_status"] == "COMPLETED"
    assert cs_ok.payload["run_summary"]["exportable"] is True
    assert cs_ok.payload["resumable"] is True
    assert ce_ok.payload["run_summary"]["exportable"] is True

    rc_cli, out_cli, err_cli = _run_cli(["check", "--operation", "stop", "--run-dir", str(intact_dir)])
    assert rc_cli == 0 and err_cli == ""
    assert json.loads(out_cli)["payload"]["run_summary"]["run_status"] == "COMPLETED"

    # Case A: Missing static config/problem_spec.json
    missing_ps_dir = tmp_path / "missing_problem_spec_run"
    import shutil
    shutil.copytree(intact_dir, missing_ps_dir)
    (missing_ps_dir / "config" / "problem_spec.json").unlink()
    h_missing_before = _tree_hashes(missing_ps_dir)

    for op_label, req in [
        ("status", Request(operation="status", inputs={"run_dir": str(missing_ps_dir)})),
        ("check(status)", Request(operation="check", inputs={"target_operation": "status", "run_dir": str(missing_ps_dir)})),
        ("check(stop)", Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(missing_ps_dir)})),
        ("stop", Request(operation="stop", inputs={"run_dir": str(missing_ps_dir)})),
        ("check(export)", Request(operation="check", inputs={"target_operation": "export", "run_dir": str(missing_ps_dir)})),
        ("export", Request(operation="export", inputs={"run_dir": str(missing_ps_dir), "output_dir": str(tmp_path / "exp_missing_ps")})),
    ]:
        with pytest.raises(HallucinationLabError) as ei:
            api.execute(req)
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY, f"{op_label} failed with {ei.value.diagnostic}"
        assert ei.value.diagnostic.field == "config/problem_spec.json", f"{op_label} field={ei.value.diagnostic.field}"

    rc_cs, out_cs, err_cs = _run_cli(["check", "--operation", "stop", "--run-dir", str(missing_ps_dir)])
    assert rc_cs == 4 and out_cs == ""
    assert json.loads(err_cs)["error"]["code"] == "INTEGRITY"
    assert _tree_hashes(missing_ps_dir) == h_missing_before, "Damaged source mutated!"
    assert not (tmp_path / "exp_missing_ps").exists()

    # Case B: Tampered snapshot internal design_vars.npz
    tampered_dir = tmp_path / "tampered_snap_run"
    shutil.copytree(intact_dir, tampered_dir)
    dv_path = tampered_dir / "snapshots" / snap_id / "design_vars.npz"
    raw_dv = bytearray(dv_path.read_bytes())
    raw_dv[-1] ^= 0xFF
    dv_path.write_bytes(bytes(raw_dv))
    h_tampered_before = _tree_hashes(tampered_dir)

    # Even with an existing output_dir, INTEGRITY MUST beat DESTINATION on export / check(export)!
    existing_dest = tmp_path / "existing_export_dest"
    existing_dest.mkdir()

    expected_dv_field = f"snapshots/{snap_id}/design_vars.npz"
    for op_label, req in [
        ("status", Request(operation="status", inputs={"run_dir": str(tampered_dir)})),
        ("check(status)", Request(operation="check", inputs={"target_operation": "status", "run_dir": str(tampered_dir)})),
        ("check(stop)", Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(tampered_dir)})),
        ("stop", Request(operation="stop", inputs={"run_dir": str(tampered_dir)})),
        ("check(export)", Request(operation="check", inputs={"target_operation": "export", "run_dir": str(tampered_dir), "output_dir": str(existing_dest)})),
        ("export", Request(operation="export", inputs={"run_dir": str(tampered_dir), "output_dir": str(existing_dest)})),
    ]:
        with pytest.raises(HallucinationLabError) as ei:
            api.execute(req)
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY, f"{op_label} failed with {ei.value.diagnostic}"
        assert ei.value.diagnostic.field == expected_dv_field, f"{op_label} field={ei.value.diagnostic.field}"

    rc_cli_t, out_cli_t, err_cli_t = _run_cli(["check", "--operation", "stop", "--run-dir", str(tampered_dir)])
    assert rc_cli_t == 4 and out_cli_t == ""
    assert json.loads(err_cli_t)["error"]["code"] == "INTEGRITY"
    assert _tree_hashes(tampered_dir) == h_tampered_before, "Tampered source mutated!"

    # Case C: CONTRACT > INTEGRITY preserved on dead non-terminal run & non-exportable run
    dead_running_dir = tmp_path / "dead_running_damaged"
    shutil.copytree(intact_dir, dead_running_dir)
    # Rewrite current.json to point to revision 1 (which is RUNNING) and remove problem_spec.json
    rev1_path = dead_running_dir / "revisions" / "manifest_r000001.json"
    rev1_doc = json.loads(rev1_path.read_text(encoding="utf-8"))
    assert rev1_doc["run_status"] == "RUNNING"
    rev1_sha = hashlib.sha256(rev1_path.read_bytes()).hexdigest()
    ptr = json.loads((dead_running_dir / "current.json").read_text(encoding="utf-8"))
    ptr["revision"] = 1
    ptr["run_status"] = "RUNNING"
    ptr["manifest_relpath"] = "revisions/manifest_r000001.json"
    ptr["manifest_sha256"] = rev1_sha
    (dead_running_dir / "current.json").write_text(json.dumps(ptr, indent=2), encoding="utf-8")
    (dead_running_dir / "config" / "problem_spec.json").unlink()

    # Owner is NOT alive -> check(stop), check(checkpoint), and check(export) must fail CONTRACT (4) before INTEGRITY (5)!
    for target_op in ("stop", "checkpoint", "export"):
        with pytest.raises(HallucinationLabError) as ei:
            api.check(Request(operation="check", inputs={"target_operation": target_op, "run_dir": str(dead_running_dir)}))
        assert ei.value.diagnostic.code == ErrorCode.CONTRACT, f"check({target_op}) got {ei.value.diagnostic}"


# ---------------------------------------------------------------------------
# 4. Runtime Optimizer Serialized Host Payload Losslessness
# ---------------------------------------------------------------------------

def test_v6_optimizer_host_tuple_list_keys_public_checkpoint_resume(tmp_path: Path) -> None:
    """Public custom optimizer checkpoint/resume MUST preserve tuple vs list, escaped keys, 0-D & bf16 arrays."""
    opt_ref = ExtensionRef("tests.unit.test_m4_repair_v6_runtime:build_strict_tuple_list_opt")
    loss_ref = ExtensionRef("examples.m4_custom_extensions:build_contact_loss")
    exts = ExtensionBindings(opt_loss=loss_ref, optimizer=opt_ref)

    cfg = _make_base_config(steps=3)
    cfg["optimizer"] = {
        "id": "tests.v6.strict_tuple_list_opt",
        "version": "1.0.0",
        "params": {"lr": 0.05},
        "state_version": 1,
        "restore_compatibility": "exact",
    }

    # Continuous reference run
    cont_dir = tmp_path / "opt_cont"
    r_cont = api.run(
        Request(operation="run", inputs={"output_dir": str(cont_dir)}, config=copy.deepcopy(cfg)),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_cont.run_status == RunStatus.COMPLETED

    # Parent run with deterministic mid-run public checkpoint + stop after commit 1
    parent_dir = tmp_path / "opt_parent"
    orig_on_commit = runtime.RuntimeLoopHooks.on_commit

    def _hooked_on_commit(self: Any, loop_state: Any, *args: Any, **kwargs: Any) -> None:
        orig_on_commit(self, loop_state, *args, **kwargs)
        if self.store.run_dir == parent_dir.resolve() and int(loop_state.commit_seq) == 1:
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))

    mp = pytest.MonkeyPatch()
    mp.setattr(runtime.RuntimeLoopHooks, "on_commit", _hooked_on_commit)
    try:
        r_parent = api.run(
            Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=copy.deepcopy(cfg)),
            extensions=exts,
            adapter=_LoadedParamsOnlyAdapter(),
        )
    finally:
        mp.undo()

    assert r_parent.run_status == RunStatus.STOPPED
    assert len(r_parent.payload["snapshots"]) == 1
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]

    # Verify raw optimizer_state.json encodes tuple with __hl_opt_leaf__="tuple" and escaped_user_map cleanly
    opt_json = json.loads((parent_dir / "snapshots" / snap_id / "optimizer_state.json").read_text(encoding="utf-8"))
    assert opt_json["tuple_meta"]["__hl_opt_leaf__"] == "tuple"
    assert isinstance(opt_json["list_meta"], list)
    assert opt_json["list_meta"][1]["__hl_opt_leaf__"] == "tuple"
    assert opt_json["escaped_user_map"]["__hl_opt_leaf__"] == "escaped_mapping"

    # Public check(resume) & resume (deserialize_state enforces strict tuple vs list assertions!)
    child_dir = tmp_path / "opt_child"
    ck_res = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "resume", "run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)},
        ),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert ck_res.payload["ok"] is True

    r_child = api.resume(
        Request(
            operation="resume",
            inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)},
        ),
        extensions=exts,
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert r_child.run_status == RunStatus.COMPLETED
    assert abs(
        r_child.payload["final"]["candidate_eval"]["eval_score"]
        - r_cont.payload["final"]["candidate_eval"]["eval_score"]
    ) < 1e-12
    assert abs(
        r_child.payload["best"]["candidate_eval"]["eval_score"]
        - r_cont.payload["best"]["candidate_eval"]["eval_score"]
    ) < 1e-12


def test_v6_optimizer_host_rejects_bad_keys_and_unsupported_values_before_publish(tmp_path: Path) -> None:
    """Non-str mapping keys and unsupported/non-finite optimizer state leaves MUST fail BEFORE publishing."""
    # Direct unit checks on _preserve_optimizer_host_tree
    preserved = runtime._preserve_optimizer_host_tree(
        {"t": (1, [2, (3,)]), "l": [4, (5,)], "__hl_opt_leaf__": "ok"},
        require_root_mapping=True,
    )
    assert type(preserved["t"]) is tuple and type(preserved["t"][1]) is list and type(preserved["t"][1][1]) is tuple
    assert type(preserved["l"]) is list and type(preserved["l"][1]) is tuple
    assert preserved["__hl_opt_leaf__"] == "ok"

    class _FakeArray:
        dtype = "float32"
        shape = (2,)

    for bad_payload, exp_code in [
        ({1: "a", "1": "b"}, ErrorCode.CONTRACT),
        ({"nested": {None: 1}}, ErrorCode.CONTRACT),
        ({"nested": {(1, 2): "x"}}, ErrorCode.CONTRACT),
        ({"nt": _SampleNamedTuple(1, 2)}, ErrorCode.CONTRACT),
        ({"en": _SampleEnum.MODE_A}, ErrorCode.CONTRACT),
        ({"s": {1, 2}}, ErrorCode.CONTRACT),
        ({"b": b"raw"}, ErrorCode.CONTRACT),
        ({"obj": object()}, ErrorCode.CONTRACT),
        ({"cls": np.ndarray}, ErrorCode.CONTRACT),
        ({"fake": _FakeArray()}, ErrorCode.CONTRACT),
        ({"cplx": np.zeros((2,), dtype=np.complex64)}, ErrorCode.CONTRACT),
        (["not_a_mapping_root"], ErrorCode.CONTRACT),
        ({"f": float("nan")}, ErrorCode.EXECUTION),
        ({"f": float("inf")}, ErrorCode.EXECUTION),
        ({"arr": np.array([1.0, np.nan], dtype=np.float32)}, ErrorCode.EXECUTION),
        ({"bf": np.array([1.0, float("nan")], dtype=ml_dtypes.bfloat16)}, ErrorCode.EXECUTION),
    ]:
        with pytest.raises(HallucinationLabError) as ei:
            runtime._preserve_optimizer_host_tree(bad_payload, require_root_mapping=True)
        assert ei.value.diagnostic.code == exp_code, f"payload={bad_payload!r} got {ei.value.diagnostic}"

    # End-to-end public run + checkpoint with bad custom optimizer payloads -> fails BEFORE publishing any snapshot
    loss_ref = ExtensionRef("examples.m4_custom_extensions:build_contact_loss")
    opt_ref = ExtensionRef("tests.unit.test_m4_repair_v6_runtime:build_bad_host_opt")

    for mode, exp_code in [
        ("colliding_keys", ErrorCode.CONTRACT),
        ("unsupported_set", ErrorCode.CONTRACT),
        ("non_finite_float", ErrorCode.EXECUTION),
        ("non_mapping_root", ErrorCode.CONTRACT),
    ]:
        bad_dir = tmp_path / f"bad_opt_{mode}"
        cfg = _make_base_config(steps=2)
        cfg["optimizer"] = {
            "id": "tests.v6.bad_host_opt",
            "version": "1.0.0",
            "params": {"lr": 0.05, "mode": mode},
            "state_version": 1,
            "restore_compatibility": "exact",
        }
        with pytest.raises(HallucinationLabError) as ei:
            api.run(
                Request(operation="run", inputs={"output_dir": str(bad_dir)}, config=cfg),
                extensions=ExtensionBindings(opt_loss=loss_ref, optimizer=opt_ref),
                adapter=_LoadedParamsOnlyAdapter(),
                on_run_started=lambda _rid, rdir: api.checkpoint(
                    Request(operation="checkpoint", inputs={"run_dir": str(rdir)})
                ),
            )
        assert ei.value.diagnostic.code == exp_code
        assert ei.value.diagnostic.phase == "runtime.checkpoint"

        # Status must honestly reflect FAILED, with zero confirmed snapshots and NO false checkpoint DONE
        st = api.status(Request(operation="status", inputs={"run_dir": str(bad_dir)}))
        assert st.run_status == RunStatus.FAILED
        assert list(st.payload["snapshots"]) == []
        assert not (bad_dir / "snapshots" / "snap_000000" / "snapshot.json").exists()
        assert all(
            cr["status"] != RequestStatus.DONE.value
            for cr in st.payload["control_requests"]
        )


# ---------------------------------------------------------------------------
# 5. BF16 init_vars NPZ Assessment & Handling
# ---------------------------------------------------------------------------

def test_v6_bf16_init_vars_npz_exhaustive_and_end_to_end_run_resume(tmp_path: Path) -> None:
    """Legitimate HL-encoded BF16 init_vars NPZ embeds bit-exact into JSON and runs/resumes cleanly."""
    # 1. Exhaustive proof across ALL 65,280 finite IEEE-754 bfloat16 bit patterns (including -0.0 and subnormals)
    all_u16 = np.arange(65536, dtype=np.uint16)
    finite_u16 = all_u16[(all_u16 & np.uint16(0x7F80)) != np.uint16(0x7F80)]
    assert len(finite_u16) == 65280
    bf_all = finite_u16.view(ml_dtypes.bfloat16)

    json_vals = api._array_to_json_list(bf_all, field="problem.init_vars_path")
    assert all(type(x) is float for x in json_vals[:64])
    dumped = json.dumps(json_vals, allow_nan=False)
    reloaded = json.loads(dumped)
    back_u16 = np.asarray(reloaded, dtype=np.float32).astype(ml_dtypes.bfloat16).view(np.uint16)
    assert np.array_equal(back_u16, finite_u16), "Bit-exact round-trip failed for finite bfloat16!"

    # 2. Simulate an ml_dtypes/NumPy wrapper whose direct .tolist() yields non-JSON ml_dtypes.bfloat16 scalars
    class _LegacyBf16ArrayLike:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
            return np.asarray(self._arr, dtype=dtype)

        def tolist(self) -> Any:
            return [[ml_dtypes.bfloat16(1.5), ml_dtypes.bfloat16(-2.25)]]

    legacy_wrapped = _LegacyBf16ArrayLike(np.array([[1.5, -2.25]], dtype=ml_dtypes.bfloat16))
    assert isinstance(legacy_wrapped.tolist()[0][0], ml_dtypes.bfloat16)
    assert not isinstance(legacy_wrapped.tolist()[0][0], float)
    safe_list = api._array_to_json_list(legacy_wrapped, field="problem.init_vars_path")
    assert type(safe_list[0][0]) is float and safe_list == [[1.5, -2.25]]
    assert json.dumps(safe_list, allow_nan=False) == "[[1.5, -2.25]]"

    # 3. End-to-end check(run) + run + checkpoint + stop + resume with legitimate HL-encoded BF16 init_vars_path
    bf_init = np.zeros((4, 20), dtype=ml_dtypes.bfloat16)
    bf_init[0, 0] = ml_dtypes.bfloat16(1.5)
    bf_init[1, 3] = ml_dtypes.bfloat16(-2.25)
    bf_init[2, 5] = np.uint16(0x8000).view(ml_dtypes.bfloat16)  # -0.0
    bf_init[3, 7] = np.uint16(0x0001).view(ml_dtypes.bfloat16)  # smallest positive subnormal bf16
    hl_bf16_npz = tmp_path / "hl_bf16_init.npz"
    raw_sha, _ = storage.save_arrays_npz_atomic(hl_bf16_npz, {"binder": bf_init})

    bf_policy = PrecisionPolicy(
        param_dtype="bfloat16",
        model_weights_storage_dtype="native_mixed_bf16_fp32",
        model_compute_dtype="bfloat16",
        output_dtype="float32",
        loss_dtype="float32",
    )
    cfg = _make_base_config(steps=2, param_dtype="bfloat16")
    cfg["precision"] = {
        "tier": bf_policy.tier,
        "param_dtype": bf_policy.param_dtype,
        "model_weights_storage_dtype": bf_policy.model_weights_storage_dtype,
        "model_compute_dtype": bf_policy.model_compute_dtype,
        "output_dtype": bf_policy.output_dtype,
        "loss_dtype": bf_policy.loss_dtype,
        "matmul_precision": bf_policy.matmul_precision,
        "flash_attention_implementation": bf_policy.flash_attention_implementation,
        "use_glu_kernel": bf_policy.use_glu_kernel,
        "index_dtype": bf_policy.index_dtype,
        "mask_dtype": bf_policy.mask_dtype,
    }
    cfg["optimizer"] = {
        "id": "hallucination_lab.sgd",
        "version": "1.0.0",
        "params": {"learning_rate": 0.1},
    }
    cfg["problem"]["init_mode"] = "explicit"
    cfg["problem"]["init_vars_path"] = str(hl_bf16_npz)

    # CLI check parity
    toml_cfg = _write_minimal_toml_config(tmp_path / "bf16_run.toml", cfg)
    rc_ck, out_ck, err_ck = _run_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_cfg),
            "--loss-impl",
            "examples.m4_custom_extensions:build_contact_loss",
        ],
        adapter=_LoadedParamsOnlyAdapter(precision_policy=bf_policy),
    )
    assert rc_ck == 0 and err_ck == ""
    assert json.loads(out_ck)["payload"]["ok"] is True

    # Full run + mid-run checkpoint + stop + resume
    parent_dir = tmp_path / "bf16_parent"
    orig_on_commit = runtime.RuntimeLoopHooks.on_commit

    def _cp_stop_commit0(self: Any, loop_state: Any, *args: Any, **kwargs: Any) -> None:
        orig_on_commit(self, loop_state, *args, **kwargs)
        if self.store.run_dir == parent_dir.resolve() and int(loop_state.commit_seq) == 0:
            # Verify initial design_vars bits match bf_init bit-for-bit!
            dv_arr = np.asarray(loop_state.design_vars["binder"])
            assert str(dv_arr.dtype) == "bfloat16"
            assert np.array_equal(np.ascontiguousarray(dv_arr).view(np.uint16), bf_init.view(np.uint16))
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))

    mp = pytest.MonkeyPatch()
    mp.setattr(runtime.RuntimeLoopHooks, "on_commit", _cp_stop_commit0)
    try:
        r_parent = api.run(
            Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=copy.deepcopy(cfg)),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(precision_policy=bf_policy),
        )
    finally:
        mp.undo()

    assert r_parent.run_status == RunStatus.STOPPED
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]

    # problem_spec.json is valid plain JSON and raw original BF16 NPZ blob is preserved bit-for-bit
    ps_doc = json.loads((parent_dir / "config" / "problem_spec.json").read_text(encoding="utf-8"))
    blob_rel = ps_doc["init_vars_blob_rel"]
    assert blob_rel == storage.problem_blob_relpath(raw_sha)
    assert hashlib.sha256((parent_dir / blob_rel).read_bytes()).hexdigest() == raw_sha

    child_dir = tmp_path / "bf16_child"
    r_child = api.resume(
        Request(operation="resume", inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)}),
        extensions=_example_extensions(),
        adapter=_LoadedParamsOnlyAdapter(precision_policy=bf_policy),
    )
    assert r_child.run_status == RunStatus.COMPLETED
    assert hashlib.sha256((child_dir / blob_rel).read_bytes()).hexdigest() == raw_sha


def test_v6_bf16_raw_void_and_invalid_npz_rejected_at_config_stage_api_and_cli(tmp_path: Path) -> None:
    """Raw np.savez(ml_dtypes.bfloat16) writes opaque |V2 void; MUST reject at Stage 3 CONFIG (not INTERNAL/INTEGRITY)."""
    raw_dir = tmp_path / "PRIVATE_SECRET_DIR"
    raw_dir.mkdir()
    bf_arr = np.full((4, 20), 0.5, dtype=ml_dtypes.bfloat16)
    raw_bf16_npz = raw_dir / "raw_bf16.npz"
    np.savez(raw_bf16_npz, binder=bf_arr)

    # Confirm NumPy actually stored opaque |V2 void dtype
    with np.load(raw_bf16_npz, allow_pickle=False) as z:
        assert str(z["binder"].dtype) == "|V2"

    cfg = _make_base_config(steps=1)
    cfg["problem"]["init_mode"] = "explicit"
    cfg["problem"]["init_vars_path"] = str(raw_bf16_npz)

    # API check(run) -> Stage 3 CONFIG, mentions '|V2', does NOT leak parent path
    with pytest.raises(HallucinationLabError) as ei:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg)),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.phase == "config.inputs"
    assert ei.value.diagnostic.field == "problem.init_vars_path"
    assert "'|V2'" in ei.value.diagnostic.message
    assert "PRIVATE_SECRET_DIR" not in ei.value.diagnostic.message

    # CLI check(run) parity -> exit code 2 CONFIG
    toml_cfg = _write_minimal_toml_config(tmp_path / "raw_bf16_run.toml", cfg)
    rc, out, err = _run_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_cfg),
            "--loss-impl",
            "examples.m4_custom_extensions:build_contact_loss",
        ],
        adapter=_LoadedParamsOnlyAdapter(),
    )
    assert rc == 2 and out == ""
    err_doc = json.loads(err)
    assert err_doc["error"]["code"] == "CONFIG"
    assert err_doc["error"]["field"] == "problem.init_vars_path"
    assert "PRIVATE_SECRET_DIR" not in err_doc["error"]["message"]

    # Non-finite HL-encoded BF16 NPZ (NaN bits) -> Stage 3 CONFIG
    nan_bf_npz = raw_dir / "nan_bf16.npz"
    nan_u16 = np.full((4, 20), 0x7FC0, dtype=np.uint16)  # qNaN in bfloat16
    np.savez(nan_bf_npz, **{storage._encode_npz_key("binder", is_bfloat16=True): nan_u16})
    cfg_nan = copy.deepcopy(cfg)
    cfg_nan["problem"]["init_vars_path"] = str(nan_bf_npz)
    with pytest.raises(HallucinationLabError) as ei_nan:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_nan),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert ei_nan.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_nan.value.diagnostic.field == "problem.init_vars_path"

    # Unsupported complex64 & pickled object NPZ -> Stage 3 CONFIG
    for name, arr in [
        ("cplx.npz", np.zeros((4, 20), dtype=np.complex64)),
        ("obj.npz", np.array([["x"]], dtype=object)),
    ]:
        p = raw_dir / name
        np.savez(p, binder=arr)
        cfg_bad = copy.deepcopy(cfg)
        cfg_bad["problem"]["init_vars_path"] = str(p)
        with pytest.raises(HallucinationLabError) as ei_bad:
            api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=cfg_bad),
                extensions=_example_extensions(),
                adapter=_LoadedParamsOnlyAdapter(),
            )
        assert ei_bad.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_bad.value.diagnostic.field == "problem.init_vars_path"

    # Stage ordering: missing MSA file (Stage 2 READ) MUST still beat raw |V2 NPZ decode (Stage 3 CONFIG)
    cfg_read_wins = copy.deepcopy(cfg)
    cfg_read_wins["problem"]["states"][0]["chains"][0]["unpaired_msa_path"] = str(tmp_path / "missing_msa.a3m")
    with pytest.raises(HallucinationLabError) as ei_read:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_read_wins),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(),
        )
    assert ei_read.value.diagnostic.code == ErrorCode.READ
    assert ei_read.value.diagnostic.field == "problem.states[0].chains[0].unpaired_msa_path"
