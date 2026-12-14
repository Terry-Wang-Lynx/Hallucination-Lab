"""Focused M4 v8 unit tests (config.py & cli.py).

Self-contained CPU-only tests verifying:
1. Strict M1 one-way DAG, zero eager heavy imports, and 1:1 parser/spec parity.
2. Task 1a: Effective defaults (including omitted schedule.kind -> 'phased' and
   phase soft_weight -> 1.0) materialized BEFORE merged precision preflight;
   raw base errors never masked by overrides.
3. Task 1b: Built-in optimizer opt_params.learning_rate / lr_scale strictly
   validated as finite non-negative scalars (rejecting {start, end} dicts),
   while phase.learning_rate/step_scale curves and custom optimizer opt_params
   remain unrestricted.
4. Task 1c: Three preset schedules (colabdesign_3stage, bindcraft2_3stage,
   switchcraft_4stage) with all *_iters == 0 rejected upfront as CONFIG, while
   legitimate N==0 schedules (constant total_steps=0; phased empty phases +
   terminal_spec), compensating products, adaptive_plateau bounds, and
   O(num_phases) sampling remain sound.
5. Task 2: Whole-stage deterministic CLI USAGE error aggregation independent of
   flag order across duplicate single flags, missing values, missing required
   flags, unknown/positional args, mutual exclusion, --var-seq, and --set,
   with zero raw input/secret leakage and unchanged legal argument semantics.
6. Task 3: Strict pre-cast type/finite/shape validation for problem.init_vars
   (rejecting bools/strings/bad shape) and reference_structures coordinates &
   atom_mask (allowing bool and finite numeric masks, rejecting strings/objects/
   bad shapes), plus public shared pure-stdlib validators exported for api/runtime.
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

from hallucination_lab import cli as hl_cli
from hallucination_lab import config as hl_config
from hallucination_lab.config import (
    _coerce_precision_policy,
    resolve_config,
    validate_builtin_optimizer_precision,
    validate_init_vars_mapping,
    validate_reference_atom_mask,
    validate_reference_coordinates,
)
from hallucination_lab.contracts import ErrorCode, HallucinationLabError
from tests.m4_fixtures.configs import make_compact_single_state_config, write_toml_config

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "hallucination_lab"


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    ob, eb = io.StringIO(), io.StringIO()
    rc = hl_cli.main(argv, stdout=ob, stderr=eb)
    return rc, ob.getvalue(), eb.getvalue()


def _parse_cli_error(argv: list[str], *, expected_rc: int, expected_code: str) -> tuple[dict[str, Any], str]:
    rc, out, err = _run_cli(argv)
    assert rc == expected_rc, f"argv={argv!r}: expected rc={expected_rc}, got rc={rc}, err={err!r}"
    assert out == "", f"argv={argv!r}: expected empty stdout on error, got {out!r}"
    rec = json.loads(err)
    assert rec["request_status"] == "FAILED"
    assert rec["payload"] is None
    assert rec["error"]["code"] == expected_code, f"argv={argv!r}: got {rec['error']}"
    return rec, err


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


# ---------------------------------------------------------------------------
# 1. Strict One-Way DAG, Zero Scientific Imports & CLI Parser/Spec Parity
# ---------------------------------------------------------------------------

def test_v8_owner_c_dag_zero_scientific_imports_and_cli_spec_parity() -> None:
    """Config, reports, and CLI modules preserve M1 §1 DAG, zero eager heavy imports, and 1:1 CLI help/scanner parity."""
    allowed_hl = {
        "config.py": {"hallucination_lab.contracts"},
        "cli.py": {"hallucination_lab.api", "hallucination_lab.contracts"},
    }
    forbidden_heavy = {"jax", "jaxlib", "numpy", "ml_dtypes", "alphafold3", "optax"}
    for fname, allowed_internal in allowed_hl.items():
        tree = ast.parse((_SRC_ROOT / fname).read_text(encoding="utf-8"))
        hl_imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_heavy, f"{fname} imports heavy {alias.name}"
                    if alias.name.startswith("hallucination_lab."):
                        hl_imports.add(".".join(alias.name.split(".")[:2]))
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden_heavy, f"{fname} imports heavy {node.module}"
                if node.module == "hallucination_lab":
                    for alias in node.names:
                        hl_imports.add(f"hallucination_lab.{alias.name}")
                elif node.module.startswith("hallucination_lab."):
                    hl_imports.add(".".join(node.module.split(".")[:2]))
        assert hl_imports <= allowed_internal, f"{fname} violated DAG: {hl_imports} not <= {allowed_internal}"

    # Verify _SUBCOMMAND_SPECS matches _build_parser(include_meta_flags=False) 1:1 on all 8 subcommands
    _, subs = hl_cli._build_parser(include_meta_flags=False)
    assert set(subs.keys()) == set(hl_cli._SUBCOMMAND_SPECS.keys())
    for cmd, sub_parser in subs.items():
        spec = hl_cli._SUBCOMMAND_SPECS[cmd]
        parser_single: set[str] = set()
        parser_multi: set[str] = set()
        parser_req: set[str] = set()
        for act in sub_parser._actions:
            for opt in act.option_strings:
                if act.required:
                    parser_req.add(opt)
                if isinstance(act, hl_cli._SingleValueAction):
                    parser_single.add(opt)
                else:
                    parser_multi.add(opt)
        assert spec.single_flags == parser_single, f"{cmd}: single_flags drift"
        assert spec.multi_flags == parser_multi, f"{cmd}: multi_flags drift"
        assert spec.required_flags == parser_req, f"{cmd}: required_flags drift"
        for f in spec.single_flags | spec.multi_flags:
            assert f in hl_cli._FLAG_TO_FIELD
        for f in spec.single_flags:
            assert f in hl_cli._FLAG_TO_INPUT_KEY

    # Clean subprocess import isolation check
    env = dict(os.environ, PYTHONPATH=str(_SRC_ROOT.parent), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, hallucination_lab.config, hallucination_lab.cli; "
                "bad = [m for m in ('jax', 'numpy', 'ml_dtypes', 'alphafold3', 'optax') if m in sys.modules]; "
                "assert not bad, f'Heavy modules imported: {bad}'"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess import isolation failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Task 1a: Default Schedule Kind Materialized Before Merged Precision Check
# ---------------------------------------------------------------------------

def test_v8_task1a_default_schedule_kind_and_defaults_precede_precision_check(tmp_path: Path) -> None:
    """Omitting schedule.kind (defaults to 'phased') must run the exact same precision check as explicit 'phased'."""
    cfg_exp = _cfg(
        param_dtype="float32",
        opt_id="hallucination_lab.sgd",
        opt_params={"learning_rate": 1e100},
        schedule={"kind": "phased", "phases": [{"phase_id": "p0", "steps": 1}]},
    )
    cfg_exp["model"]["weights_path"] = str(tmp_path / "nonexistent_weights.bin")

    cfg_omit = copy.deepcopy(cfg_exp)
    del cfg_omit["schedule"]["kind"]

    # Both explicit 'phased' and omitted kind MUST fail CONFIG at config.merged (before any READ on weights)
    for label, c in (("explicit_phased", cfg_exp), ("omitted_kind", cfg_omit)):
        with pytest.raises(HallucinationLabError) as ei:
            resolve_config(config=c, operation="run")
        assert ei.value.diagnostic.code == ErrorCode.CONFIG, label
        assert ei.value.diagnostic.phase == "config.merged", label
        assert ei.value.diagnostic.field == "optimizer.params.learning_rate", label

    # Standalone helper with omitted schedule.kind also defaults to 'phased' and rejects
    with pytest.raises(HallucinationLabError) as ei_sa:
        validate_builtin_optimizer_precision(cfg_omit)
    assert ei_sa.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_sa.value.diagnostic.field == "optimizer.params.learning_rate"

    # Phased default soft_weight=1.0 with temp_lr_scaling=True and huge temperature=1e40 in float32 MUST reject
    cfg_soft_def = _cfg(
        param_dtype="float32",
        opt_id="hallucination_lab.sgd",
        opt_params={"learning_rate": 0.1},
        schedule={
            "phases": [
                {"phase_id": "p0", "steps": 2, "temp_lr_scaling": True, "temperature": 1e40}
            ]
        },
    )
    with pytest.raises(HallucinationLabError) as ei_t:
        resolve_config(config=cfg_soft_def, operation="run")
    assert ei_t.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_t.value.diagnostic.field == "schedule.phases[0].temperature"

    # Raw base errors MUST NOT be masked by overrides even after reordering merged defaults
    cfg_raw_bad = _cfg(
        param_dtype="float32",
        opt_id="hallucination_lab.sgd",
        opt_params={"learning_rate": 1e100},
        schedule={"phases": [{"phase_id": "p0", "steps": 1}]},
    )
    cfg_raw_bad["run"]["root_seed"] = "not_an_int"
    with pytest.raises(HallucinationLabError) as ei_raw:
        resolve_config(config=cfg_raw_bad, overrides={"run": {"root_seed": 7}}, operation="run")
    assert ei_raw.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_raw.value.diagnostic.phase == "config.base"
    assert ei_raw.value.diagnostic.field == "run.root_seed"


# ---------------------------------------------------------------------------
# 3. Task 1b: Built-in opt_params Scalar-Only vs Phase Curves & Custom Optimizers
# ---------------------------------------------------------------------------

def test_v8_task1b_builtin_opt_params_scalar_only_vs_curves_and_custom_opt() -> None:
    """Built-in opt_params.learning_rate/lr_scale reject dict curves/bools/strings; phase curves & custom opts pass."""
    # Negatives for built-in SGD & Adam on both phased and constant schedules
    bad_values: list[Any] = [
        {"start": 0.2, "end": 0.1},
        {"start": 0.2, "end": 0.1, "curve": "linear", "endpoint_convention": "zero_to_one"},
        True,
        False,
        "0.1",
        -0.01,
        None,
        [0.1],
        10**320,
    ]
    for opt_id in ("hallucination_lab.sgd", "hallucination_lab.adam"):
        for key in ("learning_rate", "lr_scale"):
            for bad_val in bad_values:
                c_ph = _cfg(
                    param_dtype="float32",
                    opt_id=opt_id,
                    opt_params={"learning_rate": 0.1},
                    schedule={
                        "kind": "phased",
                        "phases": [{"phase_id": "p0", "steps": 2, "opt_params": {key: bad_val}}],
                    },
                )
                with pytest.raises(HallucinationLabError) as ei:
                    resolve_config(config=c_ph, operation="run")
                assert ei.value.diagnostic.code == ErrorCode.CONFIG
                assert ei.value.diagnostic.phase == "config.merged"
                assert ei.value.diagnostic.field == "schedule.phases[0].opt_params"

        # Constant schedule.opt_params also rejects curve dict on built-in optimizer
        c_const = _cfg(
            param_dtype="float32",
            opt_id=opt_id,
            opt_params={"learning_rate": 0.1},
            schedule={
                "kind": "constant",
                "total_steps": 2,
                "opt_params": {"learning_rate": {"start": 0.2, "end": 0.1}},
            },
        )
        with pytest.raises(HallucinationLabError) as ei_c:
            resolve_config(config=c_const, operation="run")
        assert ei_c.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_c.value.diagnostic.field == "schedule.opt_params"

    # Positives: valid scalar opt_params + unrelated JSON keys on built-in optimizer PASS
    c_scalar_ok = _cfg(
        param_dtype="float32",
        opt_id="hallucination_lab.sgd",
        opt_params={"learning_rate": 1e100},  # inactive because overridden by scalar opt_params.learning_rate
        schedule={
            "kind": "phased",
            "phases": [
                {
                    "phase_id": "p0",
                    "steps": 2,
                    "opt_params": {"learning_rate": 0.05, "lr_scale": 0.5, "custom_hint": {"k": 1}},
                }
            ],
        },
    )
    res_ok = resolve_config(config=c_scalar_ok, operation="run")
    assert res_ok.effective["schedule"]["phases"][0]["opt_params"]["learning_rate"] == 0.05

    # Positives: legal ParamCurve on phase.learning_rate and phase.step_scale PASS (including compensating curves)
    c_curve_ok = _cfg(
        param_dtype="float32",
        opt_id="hallucination_lab.adam",
        opt_params={"learning_rate": 1e100},
        schedule={
            "kind": "phased",
            "phases": [
                {
                    "phase_id": "p0",
                    "steps": 10,
                    "learning_rate": {"start": 1e50, "end": 1e-50, "curve": "exponential"},
                    "step_scale": {"start": 1e-50, "end": 1e50, "curve": "exponential"},
                }
            ],
        },
    )
    res_curve = resolve_config(config=c_curve_ok, operation="run")
    assert res_curve.effective["schedule"]["kind"] == "phased"

    # Positive: custom optimizer opt_params are NOT restricted
    c_custom = _cfg(
        param_dtype="float32",
        opt_id="custom_pkg.my_custom_optimizer",
        opt_params={"learning_rate": {"nested": [1, 2, 3]}},
        schedule={
            "kind": "phased",
            "phases": [
                {
                    "phase_id": "p0",
                    "steps": 2,
                    "opt_params": {
                        "learning_rate": {"start": 0.2, "end": 0.1},
                        "lr_scale": {"mode": "custom_curve"},
                    },
                }
            ],
        },
    )
    res_cust = resolve_config(config=c_custom, operation="run")
    assert res_cust.effective["optimizer"]["id"] == "custom_pkg.my_custom_optimizer"


# ---------------------------------------------------------------------------
# 4. Task 1c: Three Presets All-Zero Iters Rejected; Legal N==0 & Active Presets Sound
# ---------------------------------------------------------------------------

def test_v8_task1c_three_presets_zero_iters_rejected_and_legal_n0_plus_presets_sound() -> None:
    """Three presets with all *_iters==0 fail CONFIG upfront; constant N=0, phased N=0, active presets, adaptive_plateau work."""
    # A. All three presets with all *_iters == 0 MUST fail CONFIG at config.merged
    for kind, zero_iters in [
        ("colabdesign_3stage", {"soft_iters": 0, "temp_iters": 0, "hard_iters": 0}),
        ("bindcraft2_3stage", {"logit_iters": 0, "anneal_iters": 0, "hard_iters": 0}),
        ("switchcraft_4stage", {"warmup_iters": 0, "explore_iters": 0, "anneal_iters": 0, "hard_iters": 0}),
    ]:
        c_zero = _cfg(schedule={"kind": kind, **zero_iters})
        with pytest.raises(HallucinationLabError) as ei:
            resolve_config(config=c_zero, operation="run")
        assert ei.value.diagnostic.code == ErrorCode.CONFIG, kind
        assert ei.value.diagnostic.phase == "config.merged", kind
        assert ei.value.diagnostic.field == "schedule", kind

    # B. Legitimate N==0 schedules MUST continue to be supported (even with huge inactive base_lr)
    c_const_n0 = _cfg(
        param_dtype="float32",
        opt_id="hallucination_lab.sgd",
        opt_params={"learning_rate": 1e100},
        schedule={"kind": "constant", "total_steps": 0},
    )
    res_n0 = resolve_config(config=c_const_n0, operation="run")
    assert res_n0.effective["schedule"]["total_steps"] == 0

    c_phased_n0 = _cfg(
        param_dtype="float32",
        opt_id="hallucination_lab.sgd",
        opt_params={"learning_rate": 1e100},
        schedule={
            "kind": "phased",
            "phases": [],
            "terminal_rule": "explicit",
            "terminal_spec": {"phase_id": "term_only", "mode": "hard", "soft_weight": 0.0, "hard_weight": 1.0},
        },
    )
    res_pn0 = resolve_config(config=c_phased_n0, operation="run")
    assert res_pn0.effective["schedule"]["phases"] == ()

    # C. All 3 presets with default/active iters: normal passes, active overflow rejects, compensating/inactive passes
    for kind, one_hard_key in [
        ("colabdesign_3stage", {"soft_iters": 0, "temp_iters": 0, "hard_iters": 1}),
        ("bindcraft2_3stage", {"logit_iters": 0, "anneal_iters": 0, "hard_iters": 1}),
        ("switchcraft_4stage", {"warmup_iters": 0, "explore_iters": 0, "anneal_iters": 0, "hard_iters": 1}),
    ]:
        # Default iters with safe lr=0.1 -> PASS
        res_def = resolve_config(config=_cfg(schedule={"kind": kind}), operation="run")
        assert res_def.effective["schedule"]["kind"] == kind

        # Active hard_iters=1 with lr=1e40, end_temperature=1.0 -> REJECT CONFIG
        with pytest.raises(HallucinationLabError) as ei_ov:
            resolve_config(
                config=_cfg(schedule={"kind": kind, **one_hard_key, "learning_rate": 1e40, "end_temperature": 1.0}),
                operation="run",
            )
        assert ei_ov.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_ov.value.diagnostic.field == "schedule.learning_rate"

        # Compensating product: lr=1e40 * end_temperature=1e-40 == 1.0 on hard_iters=1 -> PASS
        res_comp = resolve_config(
            config=_cfg(schedule={"kind": kind, **one_hard_key, "learning_rate": 1e40, "end_temperature": 1e-40}),
            operation="run",
        )
        assert res_comp.effective["schedule"]["kind"] == kind

    # Switchcraft inactive warmup_lr=1e40 (warmup_iters=0) -> PASS; active warmup_iters=1 -> REJECT
    resolve_config(
        config=_cfg(
            schedule={
                "kind": "switchcraft_4stage",
                "warmup_iters": 0,
                "explore_iters": 1,
                "anneal_iters": 0,
                "hard_iters": 0,
                "warmup_lr": 1e40,
                "learning_rate": 0.1,
            }
        ),
        operation="run",
    )
    with pytest.raises(HallucinationLabError) as ei_sw:
        resolve_config(
            config=_cfg(
                schedule={
                    "kind": "switchcraft_4stage",
                    "warmup_iters": 1,
                    "explore_iters": 0,
                    "anneal_iters": 0,
                    "hard_iters": 0,
                    "warmup_lr": 1e40,
                    "learning_rate": 0.1,
                }
            ),
            operation="run",
        )
    assert ei_sw.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_sw.value.diagnostic.field == "schedule.warmup_lr"

    # D. Adaptive plateau + O(num_phases) speed check on huge total_steps=10**9
    t0 = time.monotonic()
    c_huge_steps = _cfg(
        param_dtype="float32",
        schedule={
            "kind": "phased",
            "phases": [
                {"phase_id": "p0", "steps": 10**9, "learning_rate": 0.1},
                {"phase_id": "p1", "steps": 10**9, "learning_rate": 1e40},
            ],
            "adaptive_plateau": {"enabled": True, "patience": 1, "decay_factor": 0.5, "min_lr_multiplier": 1e-10},
        },
    )
    resolve_config(config=c_huge_steps, operation="run")
    assert (time.monotonic() - t0) < 0.5, "Preflight must stay O(num_phases), never O(total_steps)"


# ---------------------------------------------------------------------------
# 5. Task 2: Whole-Stage Deterministic CLI USAGE Aggregation
# ---------------------------------------------------------------------------

def test_v8_task2_cli_whole_stage_usage_aggregation_order_independent_and_safe(tmp_path: Path) -> None:
    """All Stage 1 CLI USAGE error combinations are permutation-independent, safe, and preserve legal args."""
    # A. Exact v7 CE4: duplicate --output vs duplicate --config in both orders (separate and '=' forms)
    dup_orders = [
        ["run", "--output", "a", "--output", "b", "--config", "a", "--config", "b"],
        ["run", "--config", "a", "--config", "b", "--output", "a", "--output", "b"],
        ["run", "--output=a", "--config=a", "--output=b", "--config=b"],
        ["run", "--config=b", "--output=b", "--config=a", "--output=a"],
    ]
    baseline_dup: dict[str, Any] | None = None
    for argv in dup_orders:
        rec, _ = _parse_cli_error(argv, expected_rc=2, expected_code="USAGE")
        assert rec["error"]["field"] == "inputs.config_path", argv
        assert "--config" in rec["error"]["message"]
        if baseline_dup is None:
            baseline_dup = rec["error"]
        else:
            assert rec["error"] == baseline_dup

    # B. Duplicate --output + missing required --config -> inputs.config_path (< inputs.output_dir)
    rec_miss_vs_dup, _ = _parse_cli_error(
        ["run", "--output", "a", "--output", "b"], expected_rc=2, expected_code="USAGE"
    )
    assert rec_miss_vs_dup["error"]["field"] == "inputs.config_path"
    assert "--config" in rec_miss_vs_dup["error"]["message"]

    # C. Unknown flag / unexpected positional vs duplicate --output -> ALWAYS 'cli', zero secret echo
    secret = "/private/keys/SECRET_CLI_V8_9941"
    for a1, a2 in [
        (
            ["run", "--output", "a", "--output", "b", f"--bogus={secret}"],
            ["run", f"--bogus={secret}", "--output", "a", "--output", "b"],
        ),
        (
            ["run", "--output", "a", "--output", "b", secret],
            ["run", secret, "--output", "a", "--output", "b"],
        ),
        (
            ["run", "--config", f"--bogus={secret}"],
            ["run", f"--bogus={secret}", "--config"],
        ),
    ]:
        r1, e1 = _parse_cli_error(a1, expected_rc=2, expected_code="USAGE")
        r2, e2 = _parse_cli_error(a2, expected_rc=2, expected_code="USAGE")
        assert r1["error"] == r2["error"]
        assert r1["error"]["field"] == "cli"
        assert secret not in e1 and secret not in e2

    # D. Missing option values on multiple flags -> lexicographically smallest real field
    r_mv1, _ = _parse_cli_error(["run", "--output", "--config"], expected_rc=2, expected_code="USAGE")
    r_mv2, _ = _parse_cli_error(["run", "--config", "--output"], expected_rc=2, expected_code="USAGE")
    assert r_mv1["error"] == r_mv2["error"]
    assert r_mv1["error"]["field"] == "inputs.config_path"
    assert "--config" in r_mv1["error"]["message"]

    # Same-flag duplicate + missing value in both orders -> byte-identical
    r_sd1, _ = _parse_cli_error(["run", "--config", "a", "--config", "--output", "o"], expected_rc=2, expected_code="USAGE")
    r_sd2, _ = _parse_cli_error(["run", "--config", "--config", "a", "--output", "o"], expected_rc=2, expected_code="USAGE")
    assert r_sd1["error"] == r_sd2["error"]
    assert r_sd1["error"]["field"] == "inputs.config_path"

    # E. Mutual exclusion (--candidate + --var-seq) vs dup --config vs dup --set (all orders) -> inputs.candidate
    for argv in [
        ["score", "--config", "a", "--config", "b", "--candidate", "c.json", "--var-seq", "v=A", "--set", "run.root_seed=1", "--set", "run.root_seed=2"],
        ["score", "--set", "run.root_seed=1", "--set", "run.root_seed=2", "--var-seq", "v=A", "--candidate", "c.json", "--config", "b", "--config", "a"],
    ]:
        rec, _ = _parse_cli_error(argv, expected_rc=2, expected_code="USAGE")
        assert rec["error"]["field"] == "inputs.candidate"
        assert "--candidate" in rec["error"]["message"] and "--var-seq" in rec["error"]["message"]

    # F. Multiple --var-seq errors in reversed order -> byte-identical & zero secret echo
    r_vs1, e_vs1 = _parse_cli_error(
        ["score", "--config", "a", "--var-seq", "bad_no_eq", "--var-seq", "=AAA", "--var-seq", "SEC_V=A", "--var-seq", "SEC_V=G"],
        expected_rc=2,
        expected_code="USAGE",
    )
    r_vs2, e_vs2 = _parse_cli_error(
        ["score", "--config", "a", "--var-seq", "SEC_V=G", "--var-seq", "SEC_V=A", "--var-seq", "=AAA", "--var-seq", "bad_no_eq"],
        expected_rc=2,
        expected_code="USAGE",
    )
    assert r_vs1["error"] == r_vs2["error"]
    assert r_vs1["error"]["field"] == "var_seq"
    assert "SEC_V" not in e_vs1 and "SEC_V" not in e_vs2

    # G. Duplicate --output vs duplicate --set (even secret key 'a_SECRET' or 'eval.recycle_count') -> ALWAYS inputs.output_dir
    for set_key in ("a_SECRET_KEY", "eval.recycle_count"):
        r_os1, e_os1 = _parse_cli_error(
            ["run", "--config", "a", "--output", "x", "--output", "y", "--set", f"{set_key}=1", "--set", f"{set_key}=2"],
            expected_rc=2,
            expected_code="USAGE",
        )
        r_os2, e_os2 = _parse_cli_error(
            ["run", "--set", f"{set_key}=1", "--set", f"{set_key}=2", "--output", "x", "--output", "y", "--config", "a"],
            expected_rc=2,
            expected_code="USAGE",
        )
        assert r_os1["error"] == r_os2["error"]
        assert r_os1["error"]["field"] == "inputs.output_dir"
        assert "a_SECRET_KEY" not in e_os1 and "a_SECRET_KEY" not in e_os2

    # H. Pure --set errors still preserve phase='usage.overrides' & raw-key deterministic ordering
    cfg_path = tmp_path / "ok.toml"
    write_toml_config(cfg_path, make_compact_single_state_config(total_steps=2))
    r_set1, _ = _parse_cli_error(
        ["run", "--config", str(cfg_path), "--output", str(tmp_path / "o1"), "--set", "run.root_seed=1", "--set", "run.root_seed=2", "--set", "eval.recycle_count=1", "--set", "eval.recycle_count=2"],
        expected_rc=2,
        expected_code="USAGE",
    )
    r_set2, _ = _parse_cli_error(
        ["run", "--config", str(cfg_path), "--output", str(tmp_path / "o2"), "--set", "eval.recycle_count=1", "--set", "eval.recycle_count=2", "--set", "run.root_seed=1", "--set", "run.root_seed=2"],
        expected_rc=2,
        expected_code="USAGE",
    )
    assert r_set1["error"] == r_set2["error"]
    assert r_set1["error"]["phase"] == "usage.overrides"
    assert r_set1["error"]["field"] == "eval.recycle_count"

    # I. Legal CLI argument parsing semantics preserved (including '=', '-', negative number, bare '--', help/version)
    req_ok = hl_cli._parse_argv_to_request(
        ["run", "--config=cfg.toml", "--output", "-", "--set", "run.root_seed=-5", "--"]
    )
    assert req_ok.operation == "run"
    assert req_ok.inputs == {"config_path": "cfg.toml", "output_dir": "-"}
    assert "run" in req_ok.overrides and "root_seed" in req_ok.overrides["run"]

    req_score = hl_cli._parse_argv_to_request(
        ["score", "--config", "cfg.toml", "--var-seq", "binder=AAAA"]
    )
    assert req_score.inputs == {"config_path": "cfg.toml", "candidate": {"var_seqs": {"binder": "AAAA"}}}

    rc_h, out_h, err_h = _run_cli(["run", "--help"])
    assert rc_h == 0 and out_h == "" and "--config" in err_h and "--output" in err_h
    rc_v, out_v, err_v = _run_cli(["--version"])
    assert rc_v == 0 and out_v == "" and "hallucination-lab " in err_v


# ---------------------------------------------------------------------------
# 6. Task 3: Strict Pre-Cast Types for init_vars, coordinates, atom_mask & Shared Helpers
# ---------------------------------------------------------------------------

def test_v8_task3_strict_precast_types_init_vars_and_reference_structures() -> None:
    """Reject bool init_vars, str/object atom_mask, bool/bad-shape coordinates before cast; allow numeric masks."""
    # A. problem.init_vars negatives (including exact v7 CE5 12x20 bool matrix)
    secret_var = "SECRET_VAR_V8_7711"
    bad_init_vars_cases = [
        {secret_var: [[True] * 20 for _ in range(12)]},
        {secret_var: [[False] * 20]},
        {secret_var: [["0.5"] * 20]},
        {secret_var: [[None] * 20]},
        {secret_var: [0.0] * 20},  # 1D instead of 2D
        {secret_var: [[0.0] * 19]},  # wrong width != 20
        {secret_var: []},  # empty 0 rows
        {secret_var: [[float("nan")] * 20]},
        {secret_var: [[10**320] * 20]},
    ]
    for bad_iv in bad_init_vars_cases:
        c = _cfg()
        c["problem"]["init_mode"] = "explicit"
        c["problem"]["init_vars"] = bad_iv
        with pytest.raises(HallucinationLabError) as ei:
            resolve_config(config=c, operation="run")
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.phase == "config.base"
        assert ei.value.diagnostic.field == "problem.init_vars"
        assert secret_var not in (ei.value.diagnostic.field or "")
        assert secret_var not in ei.value.diagnostic.message

    # B. problem.init_vars positive (int + float preserved losslessly as float64)
    c_iv_ok = _cfg()
    c_iv_ok["problem"]["init_mode"] = "explicit"
    c_iv_ok["problem"]["init_vars"] = {"binder": [[0, 1, -2.5] + [0.25] * 17 for _ in range(4)]}
    res_iv = resolve_config(config=c_iv_ok, operation="run")
    iv_norm = res_iv.effective["problem"]["init_vars"]["binder"]
    assert len(iv_norm) == 4 and len(iv_norm[0]) == 20
    assert isinstance(iv_norm[0][0], float) and iv_norm[0][1] == 1.0 and iv_norm[0][2] == -2.5

    # C. reference_structures atom_mask negatives (including exact v7 CE5 ["false"])
    secret_ref = "SECRET_REF_V8_3390"
    bad_atom_mask_cases = [
        {"coordinates": [[0.0, 0.0, 0.0]], "atom_mask": ["false"]},
        {"coordinates": [[0.0, 0.0, 0.0]], "atom_mask": ["0"]},
        {"coordinates": [[0.0, 0.0, 0.0]], "atom_mask": [{"ok": True}]},
        {"coordinates": [[0.0, 0.0, 0.0]], "atom_mask": [None]},
        {"coordinates": [[0.0, 0.0, 0.0]], "atom_mask": [10**320]},
        {"coordinates": [[0.0, 0.0, 0.0]], "atom_mask": [float("inf")]},
        {"coordinates": [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], "atom_mask": [True]},  # shape mismatch (1,) != (2,)
        {"coordinates": [[[0.0, 0.0, 0.0]]], "atom_mask": [[True], [True, False]]},  # ragged
        {"coordinates_path": "/dev/null", "atom_mask": ["false"]},  # coordinates_path + bad inline atom_mask
    ]
    for bad_ref in bad_atom_mask_cases:
        c = _cfg()
        c["problem"]["states"][0]["reference_structures"] = {secret_ref: bad_ref}
        with pytest.raises(HallucinationLabError) as ei:
            resolve_config(config=c, operation="run")
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.field == "problem.states[0].reference_structures.<name>.atom_mask"
        assert secret_ref not in (ei.value.diagnostic.field or "")
        assert secret_ref not in ei.value.diagnostic.message

    # D. reference_structures coordinates negatives (bool, str, bad rank/shape, ragged, overflow)
    bad_coords_cases = [
        {"coordinates": [[True, False, True]], "atom_mask": [1]},
        {"coordinates": [["0.0", "0.0", "0.0"]], "atom_mask": [True]},
        {"coordinates": [0.0, 0.0, 0.0], "atom_mask": [True]},  # 1D
        {"coordinates": [[0.0, 0.0]], "atom_mask": [True]},  # last dim != 3
        {"coordinates": [[0.0, 0.0, 0.0], [1.0, 2.0]], "atom_mask": [True, True]},  # ragged
        {"coordinates": [[10**320, 0.0, 0.0]], "atom_mask": [True]},
        {"coordinates": [], "atom_mask": [True]},
    ]
    for bad_ref in bad_coords_cases:
        c = _cfg()
        c["problem"]["states"][0]["reference_structures"] = {secret_ref: bad_ref}
        with pytest.raises(HallucinationLabError) as ei:
            resolve_config(config=c, operation="run")
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.field == "problem.states[0].reference_structures.<name>.coordinates"
        assert secret_ref not in (ei.value.diagnostic.field or "")
        assert secret_ref not in ei.value.diagnostic.message

    # E. reference_structures positives: bool masks AND finite numeric masks (2D & 3D) MUST pass
    for ref_ok in [
        {"coordinates": [[0.0, 1.0, 2.0], [3, 4, 5]], "atom_mask": [True, False]},
        {"coordinates": [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], "atom_mask": [1, 0]},
        {"coordinates": [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], "atom_mask": [1.0, 0.0]},
        {
            "coordinates": [[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], [[2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]],
            "atom_mask": [[1, 0], [0, 1]],
        },
    ]:
        c = _cfg()
        c["problem"]["states"][0]["reference_structures"] = {"ref_ok": ref_ok}
        res = resolve_config(config=c, operation="run")
        assert "ref_ok" in res.effective["problem"]["states"][0]["reference_structures"]

    # F. Public shared pure-stdlib validators exported for api/runtime
    iv_out = validate_init_vars_mapping({"v0": [[0.0] * 20]})
    assert len(iv_out["v0"]) == 1 and len(iv_out["v0"][0]) == 20
    with pytest.raises(HallucinationLabError) as ei_pub_iv:
        validate_init_vars_mapping({"v0": [[True] * 20]})
    assert ei_pub_iv.value.diagnostic.code == ErrorCode.CONFIG

    coords_out, coords_shape = validate_reference_coordinates([[1, 2, 3], [4.5, 5.5, 6.5]])
    assert coords_shape == (2, 3) and coords_out[0] == [1.0, 2.0, 3.0]
    mask_out, mask_shape = validate_reference_atom_mask([1, 0], expected_shape=coords_shape[:-1])
    assert mask_shape == (2,) and mask_out == [1, 0]
    with pytest.raises(HallucinationLabError) as ei_pub_m:
        validate_reference_atom_mask(["false"], expected_shape=(1,))
    assert ei_pub_m.value.diagnostic.code == ErrorCode.CONFIG
    with pytest.raises(HallucinationLabError) as ei_pub_sh:
        validate_reference_atom_mask([True, False, True], expected_shape=(2,))
    assert ei_pub_sh.value.diagnostic.code == ErrorCode.CONFIG

    # G. Adjacent bool-as-int hardening in _coerce_precision_policy(version=True)
    with pytest.raises(HallucinationLabError) as ei_pp:
        _coerce_precision_policy({"version": True})
    assert ei_pp.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_pp.value.diagnostic.field == "precision_policy.version"
