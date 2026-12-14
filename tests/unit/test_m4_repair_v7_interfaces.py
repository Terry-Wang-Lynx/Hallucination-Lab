"""Self-contained pure-CPU unit tests for M4 v7 interface repairs (config, reports, cli).

Covers config, reports, and CLI invariants (zero GPU, self-contained,
zero JAX/AF3 execution required):
- M1 §1 one-way dependency DAG & zero eager heavy imports in config/reports/cli.
- Deterministic order-independent duplicate/parent-child --set override
  USAGE collection (sorted by raw key while displaying sanitized safe schema locations).
- Unified Request.version validation strictly after READ -> config.decode ->
  config.syntax via resolve_config(..., request_version=...) and validate_request_version.
- Huge finite Python integers (e.g. 10**320) in float-valued schema fields
  classified as ErrorCode.CONFIG (exit 2), never uncaught OverflowError -> INTERNAL.
- _build_known_schema_patterns normalizes actual built-in optimizer schema
  paths to public optimizer.params.* without leaking unknown keys.
- Sound O(num_phases) active effective-LR precision guard
  following actual opt_params > schedule/phase > optimizer.params precedence and Python
  float64 multiplication (zero false positives on inactive overrides, compensating factors,
  correlated compensating curves, zero-step schedules, adaptive_plateau bounds, or user
  loss.params; catches actual overflowing constant/phased/preset effective LR).
- reports.verify_exportable_run invokes contracts.validate_committed_manifest_semantics
  to reject forged incomplete COMPLETED manifests as INTEGRITY while preserving legitimate
  non-exportable RUNNING/STOPPED -> CONTRACT and CONFIG(format) precedence.
"""

from __future__ import annotations

import ast
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping

import pytest

from hallucination_lab import (
    ErrorCode,
    HallucinationLabError,
    resolve_config,
)
from hallucination_lab import cli as hl_cli
from hallucination_lab.config import (
    _BUILTIN_ADAM_DEFAULTS,
    _BUILTIN_SGD_DEFAULTS,
    nest_dotted_overrides,
    safe_schema_location,
    validate_builtin_optimizer_precision,
    validate_request_version,
)
from hallucination_lab.reports import verify_exportable_run
from tests.m4_fixtures.configs import make_compact_single_state_config, write_toml_config

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PKG = REPO_ROOT / "src" / "hallucination_lab"


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    ob, eb = io.StringIO(), io.StringIO()
    rc = hl_cli.main(argv, stdout=ob, stderr=eb)
    return rc, ob.getvalue(), eb.getvalue()


def _parse_cli_error(argv: list[str], *, expected_rc: int, expected_code: str) -> tuple[dict[str, Any], str]:
    rc, out, err = _run_cli(argv)
    assert rc == expected_rc, f"argv={argv!r} expected rc={expected_rc}, got {rc}; stderr={err!r}"
    assert out == "", f"Expected empty stdout on CLI error, got {out!r}"
    rec = json.loads(err)
    assert rec["payload"] is None
    assert rec["request_status"] == "FAILED"
    assert rec["error"]["code"] == expected_code
    assert rec["error"]["exit_code"] == expected_rc
    return rec, err


# ---------------------------------------------------------------------------
# 1. DAG & Zero Scientific Imports (M1 §1)
# ---------------------------------------------------------------------------

def test_v7_owner_c_dag_and_zero_scientific_imports() -> None:
    """config/reports depend ONLY on stdlib+contracts; cli depends ONLY on stdlib+contracts+api."""
    allowed_map = {
        "config.py": {"contracts"},
        "reports.py": {"contracts"},
        "cli.py": {"contracts", "api"},
    }
    for fname, allowed in allowed_map.items():
        tree = ast.parse((SRC_PKG / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in ("jax", "numpy", "ml_dtypes", "alphafold3", "optax")
                    if alias.name.startswith("hallucination_lab"):
                        parts = alias.name.split(".")
                        assert len(parts) >= 2 and parts[1] in allowed, f"{fname} illegal import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in ("jax", "numpy", "ml_dtypes", "alphafold3", "optax")
                if node.module == "hallucination_lab":
                    for alias in node.names:
                        assert alias.name in allowed, f"{fname} illegal from-import {alias.name}"
                elif node.module.startswith("hallucination_lab."):
                    sub = node.module.split(".")[1]
                    assert sub in allowed, f"{fname} illegal from-import {node.module}"

    code = (
        "import sys\n"
        "import hallucination_lab.contracts\n"
        "import hallucination_lab.config\n"
        "import hallucination_lab.reports\n"
        "import hallucination_lab.cli\n"
        "bad = [m for m in ('jax', 'numpy', 'ml_dtypes', 'alphafold3', 'optax') if m in sys.modules]\n"
        "assert not bad, f'Unexpected scientific imports: {bad}'\n"
        "print('OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and proc.stdout.strip() == "OK", f"stderr={proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Deterministic Order-Independent Duplicate/Conflict --set USAGE
# ---------------------------------------------------------------------------

def test_v7_astra5a_duplicate_and_conflict_override_usage_is_order_independent_and_safe(tmp_path: Path) -> None:
    """Duplicate and parent/child override USAGE errors sort deterministically by raw key with safe display."""
    cfg_path = tmp_path / "cfg.toml"
    write_toml_config(cfg_path, make_compact_single_state_config(total_steps=2))

    # A. Duplicate --set CLI regression: both flag orders MUST report eval.recycle_count
    sets_run_first = [
        "--set", "run.root_seed=1",
        "--set", "run.root_seed=2",
        "--set", "eval.recycle_count=1",
        "--set", "eval.recycle_count=2",
    ]
    sets_eval_first = [
        "--set", "eval.recycle_count=1",
        "--set", "eval.recycle_count=2",
        "--set", "run.root_seed=1",
        "--set", "run.root_seed=2",
    ]
    for sets in (sets_run_first, sets_eval_first):
        rec, _ = _parse_cli_error(
            ["check", "--operation", "score", "--config", str(cfg_path), *sets],
            expected_rc=2,
            expected_code="USAGE",
        )
        assert rec["error"]["phase"] == "usage.overrides"
        assert rec["error"]["field"] == "eval.recycle_count"

    # B. Parent/child conflict order-independence: (run vs run.root_seed) + (eval vs eval.recycle_count)
    for pairs in (
        [("run", 1), ("run.root_seed", 2), ("eval", 1), ("eval.recycle_count", 2)],
        [("run.root_seed", 2), ("run", 1), ("eval.recycle_count", 2), ("eval", 1)],
        [("eval.recycle_count", 2), ("eval", 1), ("run", 1), ("run.root_seed", 2)],
    ):
        with pytest.raises(HallucinationLabError) as ei:
            nest_dotted_overrides(pairs)
        assert ei.value.diagnostic.code == ErrorCode.USAGE
        assert ei.value.diagnostic.field == "eval"

    # C. Raw internal sort key vs redacted display (unknown-key redaction preserved)
    #    a_SECRET_DUP < eval.recycle_count < z_SECRET_DUP
    for pairs_a in (
        [("eval.recycle_count", 1), ("eval.recycle_count", 2), ("a_SECRET_DUP", 1), ("a_SECRET_DUP", 2)],
        [("a_SECRET_DUP", 1), ("a_SECRET_DUP", 2), ("eval.recycle_count", 1), ("eval.recycle_count", 2)],
    ):
        with pytest.raises(HallucinationLabError) as ei_a:
            nest_dotted_overrides(pairs_a)
        assert ei_a.value.diagnostic.code == ErrorCode.USAGE
        assert ei_a.value.diagnostic.field == "overrides"
        assert "a_SECRET_DUP" not in ei_a.value.diagnostic.message

    for pairs_z in (
        [("z_SECRET_DUP", 1), ("z_SECRET_DUP", 2), ("eval.recycle_count", 1), ("eval.recycle_count", 2)],
        [("eval.recycle_count", 1), ("eval.recycle_count", 2), ("z_SECRET_DUP", 1), ("z_SECRET_DUP", 2)],
    ):
        with pytest.raises(HallucinationLabError) as ei_z:
            nest_dotted_overrides(pairs_z)
        assert ei_z.value.diagnostic.code == ErrorCode.USAGE
        assert ei_z.value.diagnostic.field == "eval.recycle_count"
        assert "z_SECRET_DUP" not in ei_z.value.diagnostic.message

    # D. Mixed CLI parse error (missing '=') + duplicate known key: deterministic regardless of order
    for mixed_sets in (
        ["--set", "no_equals_SECRET", "--set", "eval.recycle_count=1", "--set", "eval.recycle_count=2"],
        ["--set", "eval.recycle_count=1", "--set", "eval.recycle_count=2", "--set", "no_equals_SECRET"],
    ):
        rec_m, err_m = _parse_cli_error(
            ["check", "--operation", "score", "--config", str(cfg_path), *mixed_sets],
            expected_rc=2,
            expected_code="USAGE",
        )
        assert rec_m["error"]["field"] == "eval.recycle_count"
        assert "no_equals_SECRET" not in err_m


# ---------------------------------------------------------------------------
# 3. Unified Request.version After READ -> Decode -> TOML Syntax
# ---------------------------------------------------------------------------

def test_v7_astra5b_request_version_runs_after_decode_and_toml_syntax(tmp_path: Path) -> None:
    """resolve_config(..., request_version=...) validates READ -> decode -> syntax BEFORE Request.version."""
    # 1. Missing file + unsupported request_version=2 -> READ wins
    with pytest.raises(HallucinationLabError) as ei_read:
        resolve_config(config_path=tmp_path / "missing.toml", request_version=2)
    assert ei_read.value.diagnostic.code == ErrorCode.READ

    # 2. Invalid UTF-8 + unsupported request_version=2 -> config.decode wins
    bad_utf8 = tmp_path / "bad_utf8.toml"
    bad_utf8.write_bytes(b"\xff\xfeinvalid_utf8")
    with pytest.raises(HallucinationLabError) as ei_dec:
        resolve_config(config_path=bad_utf8, request_version=2)
    assert ei_dec.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_dec.value.diagnostic.phase == "config.decode"

    # 3. Valid UTF-8 but invalid TOML syntax (README-like) + request_version=2 -> config.syntax wins!
    bad_toml = tmp_path / "not_toml.md"
    bad_toml.write_text("# Hallucination Lab\nNot valid TOML syntax!\n", encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_syn:
        resolve_config(config_path=bad_toml, request_version=2)
    assert ei_syn.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_syn.value.diagnostic.phase == "config.syntax"

    # 4. Valid TOML syntax + request_version=2 -> config.version fires before config.base
    valid_toml = tmp_path / "valid.toml"
    cfg_bad_base = make_compact_single_state_config(total_steps=2)
    cfg_bad_base["run"]["root_seed"] = "bad_int"
    write_toml_config(valid_toml, cfg_bad_base)
    with pytest.raises(HallucinationLabError) as ei_ver:
        resolve_config(config_path=valid_toml, request_version=2)
    assert ei_ver.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_ver.value.diagnostic.phase == "config.version"
    assert ei_ver.value.diagnostic.field == "version"

    # 5. Standalone validate_request_version helper
    validate_request_version(1)
    for bad_ver in (True, False, 0, 2, "1", None):
        with pytest.raises(HallucinationLabError) as ei_v:
            validate_request_version(bad_ver)
        assert ei_v.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_v.value.diagnostic.phase == "config.version"
        assert ei_v.value.diagnostic.field == "version"


# ---------------------------------------------------------------------------
# 4. Huge Finite Python int (10**320) -> CONFIG, Never INTERNAL
# ---------------------------------------------------------------------------

def test_v7_astra5c_huge_int_float_fields_raise_config_not_internal_overflow(tmp_path: Path) -> None:
    """Huge finite ints exceeding float64 range yield ErrorCode.CONFIG cleanly on both Python & CLI."""
    huge_pos = 10**320
    huge_neg = -(10**320)
    base = make_compact_single_state_config(total_steps=2)
    cfg_path = tmp_path / "base.toml"
    write_toml_config(cfg_path, base)

    # A. Huge finite int cases: problem.init_std = 10**320 via Python & CLI
    for val in (huge_pos, huge_neg):
        c1 = copy.deepcopy(base)
        c1["problem"]["init_std"] = val
        with pytest.raises(HallucinationLabError) as ei:
            resolve_config(config=c1, operation="run")
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.field == "problem.init_std"

    rec_cli, _ = _parse_cli_error(
        ["check", "--operation", "score", "--config", str(cfg_path), "--set", f"problem.init_std={huge_pos}"],
        expected_rc=2,
        expected_code="CONFIG",
    )
    assert rec_cli["error"]["field"] == "problem.init_std"

    # B. Other float-valued schema fields: optimizer.params, schedule, curve, aa_bias, opt_params
    c_opt = copy.deepcopy(base)
    c_opt["optimizer"]["params"]["learning_rate"] = huge_pos
    with pytest.raises(HallucinationLabError) as ei_opt:
        resolve_config(config=c_opt, operation="run")
    assert ei_opt.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_opt.value.diagnostic.field == "optimizer.params.learning_rate"

    c_curve = copy.deepcopy(base)
    c_curve["schedule"]["phases"][0]["learning_rate"] = {"start": huge_pos, "end": 0.1, "curve": "linear"}
    with pytest.raises(HallucinationLabError) as ei_cur:
        resolve_config(config=c_curve, operation="run")
    assert ei_cur.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_cur.value.diagnostic.field == "schedule.phases[0].learning_rate.start"

    c_bias = copy.deepcopy(base)
    c_bias["schedule"]["phases"][0]["aa_bias"] = [huge_pos] + [0.0] * 19
    with pytest.raises(HallucinationLabError) as ei_b:
        resolve_config(config=c_bias, operation="run")
    assert ei_b.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_b.value.diagnostic.field == "schedule.phases[0].aa_bias[0]"

    c_optp = copy.deepcopy(base)
    c_optp["schedule"] = {"kind": "constant", "total_steps": 2, "opt_params": {"learning_rate": huge_pos}}
    with pytest.raises(HallucinationLabError) as ei_op:
        resolve_config(config=c_optp, operation="run")
    assert ei_op.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_op.value.diagnostic.field == "schedule.opt_params"


# ---------------------------------------------------------------------------
# 5. Known Schema Patterns Match Built-in Optimizer Params Safely
# ---------------------------------------------------------------------------

def test_v7_neon_p2_1_known_schema_patterns_cover_builtin_optimizer_params_without_leaking() -> None:
    """All built-in Adam & SGD optimizer.params.* paths resolve exact=True while unknown keys stay redacted."""
    for key in sorted(set(_BUILTIN_ADAM_DEFAULTS.keys()) | set(_BUILTIN_SGD_DEFAULTS.keys())):
        full = f"optimizer.params.{key}"
        assert safe_schema_location(full) == (full, True), f"Expected exact known schema match for {full}"

    # Unknown optimizer param stays safely redacted to optimizer.params
    assert safe_schema_location("optimizer.params.SECRET_OPT_KEY") == ("optimizer.params", False)

    # Duplicate known optimizer param reports exact leaf field; duplicate unknown key redacts
    with pytest.raises(HallucinationLabError) as ei_known:
        nest_dotted_overrides([("optimizer.params.b2", 0.9), ("optimizer.params.b2", 0.99)])
    assert ei_known.value.diagnostic.code == ErrorCode.USAGE
    assert ei_known.value.diagnostic.field == "optimizer.params.b2"

    with pytest.raises(HallucinationLabError) as ei_unk:
        nest_dotted_overrides([("optimizer.params.SECRET_OPT_KEY", 1), ("optimizer.params.SECRET_OPT_KEY", 2)])
    assert ei_unk.value.diagnostic.code == ErrorCode.USAGE
    assert ei_unk.value.diagnostic.field == "optimizer.params"
    assert "SECRET_OPT_KEY" not in ei_unk.value.diagnostic.message

    # Verify schedule prefix normalizations also resolve exact=True
    for known_sched in ("schedule.learning_rate", "schedule.warmup_lr", "schedule.terminal_spec.aa_bias"):
        assert safe_schema_location(known_sched) == (known_sched, True)


# ---------------------------------------------------------------------------
# 6. Sound Active Effective-LR Precision Preflight
# ---------------------------------------------------------------------------

def test_v7_astra6_and_ruling01_sound_active_effective_lr_precision_guard() -> None:
    """Sound O(num_phases) active effective-LR guard: catches real overflows, zero false positives."""
    def _cfg(
        *,
        param_dtype: str = "float32",
        opt_id: str = "hallucination_lab.sgd",
        opt_params: Mapping[str, Any] | None = None,
        schedule: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        c = make_compact_single_state_config(
            total_steps=2,
            precision_preset="fp32_verification" if param_dtype != "float64" else "fp64_unit",
            optimizer_id=opt_id,
            optimizer_params=dict(opt_params) if opt_params is not None else {},
        )
        c["precision"]["param_dtype"] = param_dtype
        if schedule is not None:
            c["schedule"] = copy.deepcopy(dict(schedule))
        return c

    # --- A. Actual Overflow Negatives (MUST Reject with CONFIG at config.merged) ---
    # A1. Overflow case: constant schedule.learning_rate=1e100 under float32
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(
            config=_cfg(schedule={"kind": "constant", "total_steps": 2, "learning_rate": 1e100}),
            operation="run",
        )
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.phase == "config.merged"
    assert ei.value.diagnostic.field == "schedule.learning_rate"

    # A2. Active base optimizer.params.learning_rate=1e100 when schedule does NOT override it
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(
            config=_cfg(opt_params={"learning_rate": 1e100}, schedule={"kind": "constant", "total_steps": 2}),
            operation="run",
        )
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.field == "optimizer.params.learning_rate"

    # A3. Active schedule.opt_params.learning_rate=1e100
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(
            config=_cfg(schedule={"kind": "constant", "total_steps": 2, "opt_params": {"learning_rate": 1e100}}),
            operation="run",
        )
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.field == "schedule.opt_params"

    # A4. Phased: overflowing phase learning_rate, step_scale, and finite-product overflow (1e20 * 1e20 = 1e40)
    base_ph = make_compact_single_state_config(total_steps=4)["schedule"]["phases"][0]
    p_lr_ovf = copy.deepcopy(base_ph)
    p_lr_ovf["learning_rate"] = 1e100
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=_cfg(schedule={"kind": "phased", "phases": [p_lr_ovf]}), operation="run")
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.field == "schedule.phases[0].learning_rate"

    p_prod_ovf = copy.deepcopy(base_ph)
    p_prod_ovf["learning_rate"] = 1e20
    p_prod_ovf["step_scale"] = 1e20
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=_cfg(schedule={"kind": "phased", "phases": [p_prod_ovf]}), operation="run")
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.field == "schedule.phases[0].learning_rate"

    # A5. Correlated linear curves whose actual interior step (steps // 2) overflows
    p_lin_mid = copy.deepcopy(base_ph)
    p_lin_mid["steps"] = 10
    p_lin_mid["learning_rate"] = {"start": 1e100, "end": 1.0, "curve": "linear"}
    p_lin_mid["step_scale"] = {"start": 1e-100, "end": 1.0, "curve": "linear"}
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=_cfg(schedule={"kind": "phased", "phases": [p_lin_mid]}), operation="run")
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.field == "schedule.phases[0].learning_rate"

    # A6. Presets: active switchcraft warmup_lr, colabdesign learning_rate, colabdesign end_temperature
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(
            config=_cfg(schedule={"kind": "switchcraft_4stage", "warmup_iters": 5, "warmup_lr": 1e100}),
            operation="run",
        )
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.field == "schedule.warmup_lr"

    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(
            config=_cfg(schedule={"kind": "colabdesign_3stage", "soft_iters": 5, "learning_rate": 1e100}),
            operation="run",
        )
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.field == "schedule.learning_rate"

    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(
            config=_cfg(schedule={"kind": "colabdesign_3stage", "soft_iters": 0, "temp_iters": 0, "hard_iters": 5, "learning_rate": 0.1, "end_temperature": 1e100}),
            operation="run",
        )
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.field == "schedule.end_temperature"

    # --- B. Soundness / Zero-False-Positive Positives ---
    # B1. Inactive overridden optimizer.params.learning_rate=1e100 (overridden by schedule.learning_rate=0.1)
    res_ovr1 = resolve_config(
        config=_cfg(opt_params={"learning_rate": 1e100}, schedule={"kind": "constant", "total_steps": 2, "learning_rate": 0.1}),
        operation="run",
    )
    validate_builtin_optimizer_precision(res_ovr1.effective)

    # B2. Inactive overridden schedule.learning_rate=1e100 (overridden by opt_params['learning_rate']=0.1)
    res_ovr2 = resolve_config(
        config=_cfg(schedule={"kind": "constant", "total_steps": 2, "learning_rate": 1e100, "opt_params": {"learning_rate": 0.1}}),
        operation="run",
    )
    validate_builtin_optimizer_precision(res_ovr2.effective)

    # B3. Compensating finite factors: 1e100 * 1e-100 == 1.0 (constant opt_params & phased step_scale & zero scale)
    res_comp1 = resolve_config(
        config=_cfg(schedule={"kind": "constant", "total_steps": 2, "learning_rate": 1e100, "opt_params": {"lr_scale": 1e-100}}),
        operation="run",
    )
    validate_builtin_optimizer_precision(res_comp1.effective)

    p_comp = copy.deepcopy(base_ph)
    p_comp["step_scale"] = 1e-100
    res_comp2 = resolve_config(
        config=_cfg(opt_params={"learning_rate": 1e100}, schedule={"kind": "phased", "phases": [p_comp]}),
        operation="run",
    )
    validate_builtin_optimizer_precision(res_comp2.effective)

    p_zero_sc = copy.deepcopy(base_ph)
    p_zero_sc["step_scale"] = 0.0
    res_comp3 = resolve_config(
        config=_cfg(opt_params={"learning_rate": 1e100}, schedule={"kind": "phased", "phases": [p_zero_sc]}),
        operation="run",
    )
    validate_builtin_optimizer_precision(res_comp3.effective)

    # B4. Correlated compensating exponential curves (1e50->1e-50 * 1e-50->1e50 == 1.0 at EVERY step!)
    p_exp_comp = copy.deepcopy(base_ph)
    p_exp_comp["steps"] = 10
    p_exp_comp["learning_rate"] = {"start": 1e50, "end": 1e-50, "curve": "exponential"}
    p_exp_comp["step_scale"] = {"start": 1e-50, "end": 1e50, "curve": "exponential"}
    res_exp = resolve_config(
        config=_cfg(schedule={"kind": "phased", "phases": [p_exp_comp]}),
        operation="run",
    )
    validate_builtin_optimizer_precision(res_exp.effective)

    # B5. Inactive 0-iter preset stage (switchcraft warmup_iters=0, warmup_lr=1e100)
    res_w0 = resolve_config(
        config=_cfg(schedule={"kind": "switchcraft_4stage", "warmup_iters": 0, "warmup_lr": 1e100, "explore_iters": 4, "anneal_iters": 0, "hard_iters": 0, "learning_rate": 0.1}),
        operation="run",
    )
    validate_builtin_optimizer_precision(res_w0.effective)

    # B6. Zero-step / no-update schedules preserve zero-update semantics
    res_z1 = resolve_config(
        config=_cfg(schedule={"kind": "constant", "total_steps": 0, "learning_rate": 1e100}),
        operation="run",
    )
    validate_builtin_optimizer_precision(res_z1.effective)

    res_z2 = resolve_config(
        config=_cfg(
            opt_params={"learning_rate": 1e100},
            schedule={"kind": "phased", "phases": [], "terminal_rule": "explicit", "terminal_spec": copy.deepcopy(base_ph)},
        ),
        operation="run",
    )
    validate_builtin_optimizer_precision(res_z2.effective)

    # B7. adaptive_plateau: later phase where min_lr_multiplier could keep eff_lr finite MUST NOT falsely reject;
    #     unavoidable overflow (1e100 * 0.05 still inf) MUST still reject
    p_ok = copy.deepcopy(base_ph)
    p_ok["steps"] = 2
    p_ok["learning_rate"] = 0.1
    p_maybe = copy.deepcopy(base_ph)
    p_maybe["steps"] = 2
    p_maybe["learning_rate"] = 1e39  # 1e39 * 0.05 = 5e37 < f32_max!
    res_ap_ok = resolve_config(
        config=_cfg(
            schedule={
                "kind": "phased",
                "phases": [p_ok, p_maybe],
                "adaptive_plateau": {"enabled": True, "patience": 1, "decay_factor": 0.05, "min_lr_multiplier": 0.05},
            }
        ),
        operation="run",
    )
    validate_builtin_optimizer_precision(res_ap_ok.effective)

    p_unavoid = copy.deepcopy(base_ph)
    p_unavoid["steps"] = 2
    p_unavoid["learning_rate"] = 1e100  # 1e100 * 0.05 still inf in float32!
    with pytest.raises(HallucinationLabError) as ei_ap:
        resolve_config(
            config=_cfg(
                schedule={
                    "kind": "phased",
                    "phases": [p_ok, p_unavoid],
                    "adaptive_plateau": {"enabled": True, "patience": 1, "decay_factor": 0.05, "min_lr_multiplier": 0.05},
                }
            ),
            operation="run",
        )
    assert ei_ap.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_ap.value.diagnostic.field == "schedule.phases[1].learning_rate"

    # B8. Arbitrary user loss.params metadata & score & custom optimizers remain untouched
    c_loss_meta = _cfg(schedule={"kind": "constant", "total_steps": 2, "learning_rate": 0.1})
    c_loss_meta["loss"]["params"] = {"arbitrary_user_scale": 1e100}
    resolve_config(config=c_loss_meta, operation="run")

    resolve_config(
        config=_cfg(schedule={"kind": "constant", "total_steps": 2, "learning_rate": 1e100}),
        operation="score",
    )
    resolve_config(
        config=_cfg(opt_id="user.custom_opt", schedule={"kind": "constant", "total_steps": 2, "learning_rate": 1e100}),
        operation="run",
    )

    # B9. O(num_phases) proof: total_steps = 10**9 resolves in milliseconds (NOT O(total_steps)!)
    t0 = time.monotonic()
    p_big = copy.deepcopy(base_ph)
    p_big["steps"] = 10**9
    p_big["learning_rate"] = {"start": 0.1, "end": 0.01, "curve": "cosine"}
    resolve_config(config=_cfg(schedule={"kind": "phased", "phases": [p_big]}), operation="run")
    assert (time.monotonic() - t0) < 0.5


# ---------------------------------------------------------------------------
# 7. Standalone reports Enforces Shared Committed-Manifest Semantics
# ---------------------------------------------------------------------------

def test_v7_astra1_reports_enforces_shared_committed_manifest_semantics(tmp_path: Path) -> None:
    """reports.verify_exportable_run rejects forged incomplete COMPLETED manifests as INTEGRITY via contracts."""
    empty_artifacts = {
        "static_files": {},
        "commits": [],
        "opt_steps": [],
        "distograms": {},
        "snapshots": [],
    }

    # A. Forged COMPLETED manifest with 0 commits, null results, exportable=False -> INTEGRITY (4)
    forged_completed = {
        "version": 1,
        "run_id": "forged-run-1",
        "run_status": "COMPLETED",
        "revision": 1,
        "artifacts": copy.deepcopy(empty_artifacts),
    }
    with pytest.raises(HallucinationLabError) as ei_f1:
        verify_exportable_run(run_dir=tmp_path, manifest=forged_completed, export_format="json")
    assert ei_f1.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_f1.value.diagnostic.phase == "reports.integrity"

    # B. Forged COMPLETED claiming exportable=True with 0 commits / null results -> INTEGRITY (4)
    forged_completed_2 = {
        "version": 1,
        "run_id": "forged-run-2",
        "run_status": "COMPLETED",
        "revision": 1,
        "is_terminal": True,
        "stopped_early": False,
        "exportable": True,
        "num_commits": 0,
        "num_opt_steps": 0,
        "latest_commit_seq": None,
        "final_result": None,
        "best_result": None,
        "artifacts": copy.deepcopy(empty_artifacts),
    }
    with pytest.raises(HallucinationLabError) as ei_f2:
        verify_exportable_run(run_dir=tmp_path, manifest=forged_completed_2, export_format="json")
    assert ei_f2.value.diagnostic.code == ErrorCode.INTEGRITY

    # C. Legitimate RUNNING & 0-commit STOPPED (with required 4 static_files index entries per runtime/contracts)
    #    pass semantic check and reach Stage 4 CONTRACT (4) BEFORE any Stage 3 disk artifact hashing
    legit_artifacts = {
        "static_files": {
            "config/resolved_config.json": "a" * 64,
            "config/problem_spec.json": "b" * 64,
            "config/schedule_spec.json": "c" * 64,
            "config/eval_protocol.json": "d" * 64,
        },
        "commits": [],
        "opt_steps": [],
        "distograms": {},
        "snapshots": [],
    }
    legit_running = {
        "version": 1,
        "run_id": "run-valid-running",
        "run_status": "RUNNING",
        "revision": 1,
        "is_terminal": False,
        "stopped_early": False,
        "exportable": False,
        "resumable": True,
        "input_digest": "a" * 64,
        "provenance": {"source": "v7_interfaces"},
        "num_commits": 0,
        "num_opt_steps": 0,
        "latest_commit_seq": None,
        "final_result": None,
        "best_result": None,
        "artifacts": copy.deepcopy(legit_artifacts),
    }
    with pytest.raises(HallucinationLabError) as ei_run:
        verify_exportable_run(run_dir=tmp_path, manifest=legit_running, export_format="json")
    assert ei_run.value.diagnostic.code == ErrorCode.CONTRACT

    legit_zero_stopped = copy.deepcopy(legit_running)
    legit_zero_stopped["run_status"] = "STOPPED"
    legit_zero_stopped["is_terminal"] = True
    legit_zero_stopped["stopped_early"] = True
    with pytest.raises(HallucinationLabError) as ei_stp:
        verify_exportable_run(run_dir=tmp_path, manifest=legit_zero_stopped, export_format="json")
    assert ei_stp.value.diagnostic.code == ErrorCode.CONTRACT

    # D. M1 §5 CONFIG (export format) still precedes manifest semantic INTEGRITY
    with pytest.raises(HallucinationLabError) as ei_fmt:
        verify_exportable_run(run_dir=tmp_path, manifest=forged_completed, export_format="xml")
    assert ei_fmt.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_fmt.value.diagnostic.field == "format"


# ---------------------------------------------------------------------------
# 8. Edge Cases: bindcraft2_3stage, adaptive_plateau float64 scale-first, symmetric parent/child, safe_schema_location
# ---------------------------------------------------------------------------

def test_v7_edge_cases_bindcraft2_adaptive_plateau_order_and_public_safe_locator() -> None:
    """Verify bindcraft2_3stage preset keys, adaptive_plateau scale-first multiplication,
    byte-identical reversed parent/child collisions, mixed CLI parse_err ordering, and public safe_schema_location.
    """
    from hallucination_lab import cli as cli_mod, config as cfg_mod

    # 1. Public safe_schema_location alias exported for api/runtime
    assert cfg_mod.safe_schema_location("optimizer.params.learning_rate") == ("optimizer.params.learning_rate", True)
    assert cfg_mod.safe_schema_location("optimizer.params.b1") == ("optimizer.params.b1", True)
    assert cfg_mod.safe_schema_location("optimizer.params.momentum") == ("optimizer.params.momentum", True)
    assert cfg_mod.safe_schema_location("optimizer.params.SECRET_TOKEN_XYZ") == ("optimizer.params", False)
    assert cfg_mod.safe_schema_location("SECRET_ROOT_KEY") == ("config", False)

    def _mk_cfg(*, param_dtype: str, schedule: dict[str, Any]) -> dict[str, Any]:
        c = make_compact_single_state_config(
            total_steps=2,
            precision_preset="fp32_verification" if param_dtype != "float64" else "fp64_unit",
            optimizer_id="hallucination_lab.sgd",
            optimizer_params={},
        )
        c["precision"]["param_dtype"] = param_dtype
        c["schedule"] = copy.deepcopy(schedule)
        return c

    # 2. bindcraft2_3stage uses logit_iters / anneal_iters / hard_iters (NOT soft_iters/temp_iters)
    bc2_overflow = _mk_cfg(
        param_dtype="float32",
        schedule={
            "kind": "bindcraft2_3stage",
            "logit_iters": 2,
            "anneal_iters": 0,
            "hard_iters": 0,
            "learning_rate": 1e40,
            "end_temperature": 0.01,
        },
    )
    with pytest.raises(HallucinationLabError) as ei_bc2:
        resolve_config(config=bc2_overflow, operation="run")
    assert ei_bc2.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_bc2.value.diagnostic.field == "schedule.learning_rate"

    # Inactive anneal_iters/hard_iters (0 steps) with huge end_temperature MUST NOT falsely reject
    # when logit_iters uses temperature=1.0!
    bc2_inactive_temp = _mk_cfg(
        param_dtype="float32",
        schedule={
            "kind": "bindcraft2_3stage",
            "logit_iters": 2,
            "anneal_iters": 0,
            "hard_iters": 0,
            "learning_rate": 0.1,
            "end_temperature": 1e40,
        },
    )
    res_bc2 = resolve_config(config=bc2_inactive_temp, operation="run")
    assert res_bc2.effective["schedule"]["kind"] == "bindcraft2_3stage"

    # Active anneal_iters > 0 with huge end_temperature overflowing float32 MUST reject
    bc2_active_temp_overflow = _mk_cfg(
        param_dtype="float32",
        schedule={
            "kind": "bindcraft2_3stage",
            "logit_iters": 0,
            "anneal_iters": 2,
            "hard_iters": 0,
            "learning_rate": 0.1,
            "end_temperature": 1e40,
        },
    )
    with pytest.raises(HallucinationLabError) as ei_bc2_t:
        resolve_config(config=bc2_active_temp_overflow, operation="run")
    assert ei_bc2_t.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_bc2_t.value.diagnostic.field == "schedule.end_temperature"

    # 3. AdaptivePlateauSchedule._wrap_state multiplies raw_scale * lr_multiplier FIRST in float64:
    # Phase 0 (gstep 0..4) is safe; Phase 1 (gstep >= 5) has raw_lr=1e308, raw_scale=10.0,
    # min_lr_multiplier=0.05 -> 10.0 * 0.05 = 0.5 -> 1e308 * 0.5 = 5e307 (finite in float64!).
    # Preflight MUST NOT falsely reject!
    ap_scale_first = _mk_cfg(
        param_dtype="float64",
        schedule={
            "kind": "phased",
            "phases": [
                {"phase_id": "p0", "steps": 5, "learning_rate": 0.1, "step_scale": 1.0},
                {"phase_id": "p1", "steps": 5, "learning_rate": 1e308, "step_scale": 10.0},
            ],
            "adaptive_plateau": {
                "enabled": True,
                "patience": 1,
                "decay_factor": 0.5,
                "min_lr_multiplier": 0.05,
            },
        },
    )
    res_ap_sf = resolve_config(config=ap_scale_first, operation="run")
    assert res_ap_sf.effective["precision"]["param_dtype"] == "float64"

    # 4. Reversed parent/child collisions produce byte-identical Diagnostic in nest_dotted_overrides
    with pytest.raises(HallucinationLabError) as ei_fwd:
        nest_dotted_overrides([("optimizer", 1), ("optimizer.id", "hallucination_lab.adam")])
    with pytest.raises(HallucinationLabError) as ei_rev:
        nest_dotted_overrides([("optimizer.id", "hallucination_lab.adam"), ("optimizer", 1)])
    assert ei_fwd.value.diagnostic.code == ErrorCode.USAGE
    assert ei_fwd.value.diagnostic == ei_rev.value.diagnostic

    # 5. Mixed syntax errors in cli._parse_set_overrides are strictly order-independent
    with pytest.raises(HallucinationLabError) as ei_c1:
        cli_mod._parse_set_overrides(["no_equals_token", "=missing_key"])
    with pytest.raises(HallucinationLabError) as ei_c2:
        cli_mod._parse_set_overrides(["=missing_key", "no_equals_token"])
    assert ei_c1.value.diagnostic.code == ErrorCode.USAGE
    assert ei_c1.value.diagnostic == ei_c2.value.diagnostic
    assert "no_equals_token" not in ei_c1.value.diagnostic.message
    assert "missing_key" not in ei_c1.value.diagnostic.message
