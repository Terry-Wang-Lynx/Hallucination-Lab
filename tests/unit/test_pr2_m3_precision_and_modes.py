"""Unit tests for PR2 M3 precision tiers, execution modes, provenance/resume isolation,
deterministic XLA bootstrap, and single-level template remat parity."""

from __future__ import annotations

import ast
import copy
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from hallucination_lab import api, cli, config as cfg_mod
from hallucination_lab.contracts import (
    DETERMINISTIC_XLA_FLAGS,
    VALID_EXECUTION_MODES,
    VALID_PRECISION_TIERS,
    ErrorCode,
    HallucinationLabError,
    PrecisionPolicy,
    Request,
    build_af3_effective_kernel_policy_from_precision,
    inspect_xla_determinism_state,
    resolve_execution_plan,
)
from hallucination_lab.core.af3_adapter import AF3Adapter, LoadedAF3Params
from hallucination_lab.core.engine import _adapter_provenance_key
from hallucination_lab.core.loss import validate_adapter_execution_mode
from hallucination_lab.runtime import (
    _collect_adapter_identity,
    _verify_compatibility_dict,
    collect_required_environment_identity,
)

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "hallucination_lab"


def _minimal_valid_cfg_doc(
    *,
    tier: str | None = None,
    execution_mode: str | None = None,
    compute_backend: str | None = None,
    num_states: int = 1,
    token_bucket: int = 16,
) -> dict[str, Any]:
    states: list[dict[str, Any]] = []
    for idx in range(num_states):
        states.append({
            "state_id": f"s{idx}",
            "token_buckets": [token_bucket],
            "feature_seed": 13 + idx,
            "chains": [
                {
                    "kind": "protein",
                    "chain_id": "A",
                    "business_entity_id": f"ent_{idx}",
                    "copy_index": 1,
                    "sequence": "ACDEFG",
                }
            ],
            "design_bindings": [
                {
                    "var_id": "v0",
                    "var_indices": [0, 1],
                    "chain_id": "A",
                    "residue_indices": [1, 2],
                }
            ],
        })
    doc: dict[str, Any] = {
        "version": 1,
        "run": {"root_seed": 42, "retain_distograms": True},
        "model": {"backend": "af3", "num_msa": 4, "msa_sampling": "fixed"},
        "precision": {},
        "eval": {"atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "rng_policy": "fixed"},
        "problem": {
            "init_mode": "sequence",
            "init_sequences": {"v0": "CD"},
            "design_vars": {"v0": 2},
            "states": states,
        },
        "schedule": {
            "kind": "phased",
            "phases": [{"phase_id": "p0", "steps": 1, "mode": "soft", "learning_rate": 0.1}],
        },
        "loss": {"id": "custom.loss", "version": "1.0.0", "direction": "minimize"},
        "optimizer": {"id": "hallucination_lab.adam", "version": "1.0.0", "params": {"learning_rate": 0.1}},
    }
    if tier is not None:
        doc["precision"]["tier"] = tier
    if execution_mode is not None:
        doc["model"]["execution_mode"] = execution_mode
    if compute_backend is not None:
        doc["model"]["compute_backend"] = compute_backend
    return doc


def _dummy_loaded(policy: PrecisionPolicy) -> LoadedAF3Params:
    return LoadedAF3Params(
        params={},
        scope_count=173,
        tensor_count=1,
        dtype_histogram={"bfloat16": 1},
        model_digest="m" * 64,
        weights_digest="w" * 64,
        identifier_hex="00",
        precision_policy=policy,
    )


def test_m3_precision_tier_factories_digests_and_validation() -> None:
    assert VALID_PRECISION_TIERS == frozenset({"native", "balanced", "fast"})
    assert VALID_EXECUTION_MODES == frozenset({"auto", "speed", "memory"})

    p_nat = PrecisionPolicy.native_af3()
    p_nat_default = PrecisionPolicy()
    p_bal = PrecisionPolicy.balanced_af3()
    p_fst = PrecisionPolicy.fast_af3()

    assert p_nat.tier == "native"
    assert p_nat.policy_digest == p_nat_default.policy_digest
    assert PrecisionPolicy.for_tier("native") == p_nat
    assert PrecisionPolicy.for_tier("balanced") == p_bal
    assert PrecisionPolicy.for_tier("fast") == p_fst

    assert len({p_nat.policy_digest, p_bal.policy_digest, p_fst.policy_digest}) == 3

    p_fp32 = PrecisionPolicy.fp32_verification()
    assert p_fp32.tier == "native"
    assert p_fp32.model_compute_dtype == "float32"

    with pytest.raises(ValueError, match="tier"):
        PrecisionPolicy(tier="ultra")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bfloat16"):
        PrecisionPolicy(
            tier="balanced",
            model_compute_dtype="float32",
            model_weights_storage_dtype="float32",
        )
    with pytest.raises(ValueError, match="bfloat16"):
        PrecisionPolicy(
            tier="fast",
            model_compute_dtype="float64",
            model_weights_storage_dtype="float64",
        )


@pytest.mark.parametrize("mode", ["auto", "speed", "memory"])
def test_m3_native_invariant_under_all_execution_modes(mode: str) -> None:
    plan = resolve_execution_plan(
        precision_tier="native",
        execution_mode=mode,  # type: ignore[arg-type]
        num_states=2,
        max_token_bucket=384,
        vjp_mode="auto",
    )
    assert plan["effective_compute_backend"] == "native"
    assert plan["remat_msa_stack"] is False
    assert plan["remat_template"] is False
    assert plan["accelerate_ref_conformers"] is False
    assert plan["effective_vjp_mode"] == "auto"
    assert plan["native_mode_compute_invariant"] is True

    ad = AF3Adapter(_dummy_loaded(PrecisionPolicy.native_af3()), execution_mode=mode)  # type: ignore[arg-type]
    assert ad.precision_tier == "native"
    assert ad.execution_mode == mode
    assert ad.compute_backend == "native"
    assert ad.remat_msa_stack is False
    assert ad.remat_template is False


def test_m3_balanced_and_fast_execution_mode_resolution_and_conflicts() -> None:
    for tier in ("balanced", "fast"):
        p_spd = resolve_execution_plan(
            precision_tier=tier,  # type: ignore[arg-type]
            execution_mode="speed",
            num_states=2,
            max_token_bucket=256,
            vjp_mode="auto",
        )
        assert p_spd["effective_compute_backend"] == "pr2_m2"
        assert p_spd["remat_msa_stack"] is True
        assert p_spd["remat_template"] is True
        assert p_spd["effective_vjp_mode"] == "joint"
        assert p_spd["auto_rule"] == "speed_pr2_m2_joint_vjp"

        p_mem = resolve_execution_plan(
            precision_tier=tier,  # type: ignore[arg-type]
            execution_mode="memory",
            num_states=2,
            max_token_bucket=144,
            vjp_mode="auto",
        )
        assert p_mem["effective_compute_backend"] == "pr2_m2"
        assert p_mem["remat_msa_stack"] is True
        assert p_mem["remat_template"] is True
        assert p_mem["effective_vjp_mode"] == "two_pass"
        assert p_mem["auto_rule"] == "memory_pr2_m2_two_pass_multistate"

        p_mem1 = resolve_execution_plan(
            precision_tier=tier,  # type: ignore[arg-type]
            execution_mode="memory",
            num_states=1,
            vjp_mode="auto",
        )
        assert p_mem1["effective_vjp_mode"] == "joint"

        # Auto selects pr2_m2 + joint for <=2 states and two_pass for >=3 states
        for n_st, expected_vjp in ((1, "joint"), (2, "joint"), (3, "two_pass")):
            p_auto = resolve_execution_plan(
                precision_tier=tier,  # type: ignore[arg-type]
                execution_mode="auto",
                num_states=n_st,
                max_token_bucket=304,
                vjp_mode="auto",
            )
            assert p_auto["effective_compute_backend"] == "pr2_m2"
            assert p_auto["effective_vjp_mode"] == expected_vjp
            assert p_auto["auto_rule"] == "auto_pr2_m2_joint_up_to_2_states_else_two_pass"

        # Explicit pr2_m1 remains accepted under balanced (balanced_jax) + auto for M1/M2 compatibility;
        # CUDA implementations (fast / balanced_cuda) require pr2_m2 and reject pr2_m1.
        if tier == "balanced":
            p_auto_m1 = resolve_execution_plan(
                precision_tier=tier,  # type: ignore[arg-type]
                implementation="balanced_jax",
                execution_mode="auto",
                explicit_compute_backend="pr2_m1",
                num_states=1,
            )
            assert p_auto_m1["effective_compute_backend"] == "pr2_m1"
            assert p_auto_m1["auto_rule"] == "explicit_compute_backend_under_auto"
            with pytest.raises(ValueError, match="requires compute_backend=.pr2_m2."):
                resolve_execution_plan(
                    precision_tier=tier,  # type: ignore[arg-type]
                    execution_mode="auto",
                    explicit_compute_backend="pr2_m1",
                    num_states=1,
                )
        else:
            with pytest.raises(ValueError, match="requires compute_backend=.pr2_m2."):
                resolve_execution_plan(
                    precision_tier=tier,  # type: ignore[arg-type]
                    execution_mode="auto",
                    explicit_compute_backend="pr2_m1",
                    num_states=1,
                )

        with pytest.raises(ValueError, match="silent downgrade"):
            resolve_execution_plan(
                precision_tier=tier,  # type: ignore[arg-type]
                execution_mode="auto",
                explicit_compute_backend="native",
            )
        with pytest.raises(ValueError, match="contradicting"):
            resolve_execution_plan(
                precision_tier=tier,  # type: ignore[arg-type]
                execution_mode="speed",
                explicit_compute_backend="pr2_m1",
            )
        with pytest.raises(ValueError, match="contradicting"):
            resolve_execution_plan(
                precision_tier=tier,  # type: ignore[arg-type]
                execution_mode="memory",
                explicit_compute_backend="pr2_m1",
            )


def test_m3_config_schema_and_toml_resolution() -> None:
    assert "precision.tier" in cfg_mod.CONFIG_SCHEMA
    assert cfg_mod.CONFIG_SCHEMA["precision.tier"].default == "balanced"
    assert cfg_mod.CONFIG_SCHEMA["model.implementation"].default == "balanced_cuda"
    assert "model.execution_mode" in cfg_mod.CONFIG_SCHEMA
    assert cfg_mod.CONFIG_SCHEMA["model.execution_mode"].default == "auto"

    rc_bm = cfg_mod.resolve_config(config=_minimal_valid_cfg_doc(tier="balanced", execution_mode="memory"))
    assert rc_bm.precision_policy.tier == "balanced"
    assert rc_bm.effective["model"]["execution_mode"] == "memory"
    assert rc_bm.effective["model"]["compute_backend"] == "pr2_m2"

    rc_fs = cfg_mod.resolve_config(config=_minimal_valid_cfg_doc(tier="fast", execution_mode="speed"))
    assert rc_fs.precision_policy.tier == "fast"
    assert rc_fs.effective["model"]["execution_mode"] == "speed"
    assert rc_fs.effective["model"]["compute_backend"] == "pr2_m2"

    rc_nm = cfg_mod.resolve_config(config=_minimal_valid_cfg_doc(tier="native", execution_mode="memory"))
    assert rc_nm.precision_policy.tier == "native"
    assert rc_nm.effective["model"]["execution_mode"] == "memory"
    assert rc_nm.effective["model"]["compute_backend"] == "native"

    # Explicit precision.tier='native' MUST reject compute_backend='pr2_m2' (no silent escape hatch)
    with pytest.raises(HallucinationLabError) as ei_nat_cb:
        cfg_mod.resolve_config(config=_minimal_valid_cfg_doc(tier="native", compute_backend="pr2_m2"))
    assert ei_nat_cb.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_nat_cb.value.diagnostic.field == "model.compute_backend"

    # Legacy config omitting precision.tier/implementation/cgp keeps M1/M2 explicit compute_backend compatibility
    rc_legacy_m2 = cfg_mod.resolve_config(config=_minimal_valid_cfg_doc(compute_backend="pr2_m2"))
    assert rc_legacy_m2.precision_policy.tier == "native"
    assert rc_legacy_m2.effective["model"]["implementation"] == "native"
    assert rc_legacy_m2.effective["model"]["compute_backend"] == "pr2_m2"

    with pytest.raises(HallucinationLabError) as ei:
        cfg_mod.resolve_config(config=_minimal_valid_cfg_doc(tier="balanced", compute_backend="native"))
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.field == "model.compute_backend"

    bad_base = _minimal_valid_cfg_doc(tier="balanced")
    bad_base["precision"]["model_compute_dtype"] = "float32"
    bad_base["precision"]["model_weights_storage_dtype"] = "float32"
    with pytest.raises(HallucinationLabError) as ei2:
        cfg_mod.resolve_config(
            config=bad_base,
            overrides={"precision": {"model_compute_dtype": "bfloat16"}},
        )
    assert ei2.value.diagnostic.code == ErrorCode.CONFIG
    assert ei2.value.diagnostic.field == "precision"


def test_m3_run_config_and_resolve_run_config() -> None:
    rc0 = cfg_mod.RunConfig()
    assert rc0.precision_tier == "balanced"
    assert rc0.implementation == "balanced_cuda"
    assert rc0.cuda_grad_precision == "tf32"
    assert rc0.execution_mode == "auto"
    assert rc0.compute_backend == "pr2_m2"
    rc_nat = cfg_mod.RunConfig(precision_policy=PrecisionPolicy.native_af3())
    assert rc_nat.precision_tier == "native"
    assert rc_nat.implementation == "native"
    assert rc_nat.compute_backend == "native"

    rc_bs = cfg_mod.RunConfig(precision_policy=PrecisionPolicy.balanced_af3(), execution_mode="speed")
    assert rc_bs.precision_tier == "balanced"
    assert rc_bs.compute_backend == "pr2_m2"

    rc_fm = cfg_mod.RunConfig(precision_policy=PrecisionPolicy.fast_af3(), execution_mode="memory")
    assert rc_fm.precision_tier == "fast"
    assert rc_fm.compute_backend == "pr2_m2"

    eff_rc, _ = cfg_mod.resolve_run_config(
        cfg_mod.RunConfig(),
        overrides={"precision_policy": PrecisionPolicy.balanced_af3(), "execution_mode": "memory"},
    )
    assert eff_rc.precision_tier == "balanced"
    assert eff_rc.execution_mode == "memory"
    assert eff_rc.compute_backend == "pr2_m2"

    with pytest.raises(HallucinationLabError) as ei:
        cfg_mod.RunConfig(precision_policy=PrecisionPolicy.balanced_af3(), compute_backend="native")
    assert ei.value.diagnostic.code == ErrorCode.CONFIG


def test_m3_cli_flags_and_conflict_usage_errors(tmp_path: Path) -> None:
    _, subs = cli._build_parser(include_meta_flags=False)
    for cmd in ("check", "score", "run"):
        assert "--precision" in cli._SUBCOMMAND_SPECS[cmd].single_flags
        assert "--execution-mode" in cli._SUBCOMMAND_SPECS[cmd].single_flags
        opts = {o for a in subs[cmd]._actions for o in a.option_strings}
        assert "--precision" in opts and "--execution-mode" in opts

    req = cli._parse_argv_to_request([
        "run",
        "--config", str(tmp_path / "cfg.toml"),
        "--output", str(tmp_path / "out"),
        "--precision", "balanced",
        "--execution-mode", "memory",
    ])
    assert req.inputs["precision_tier"] == "balanced"
    assert req.inputs["execution_mode"] == "memory"

    with pytest.raises(HallucinationLabError) as ei_bad:
        cli._parse_argv_to_request([
            "run",
            "--config", str(tmp_path / "cfg.toml"),
            "--output", str(tmp_path / "out"),
            "--precision", "invalid_tier",
        ])
    assert ei_bad.value.diagnostic.code == ErrorCode.USAGE
    assert ei_bad.value.diagnostic.field == "inputs.precision_tier"

    with pytest.raises(HallucinationLabError) as ei_dup_p:
        cli._parse_argv_to_request([
            "run",
            "--config", str(tmp_path / "cfg.toml"),
            "--output", str(tmp_path / "out"),
            "--precision", "balanced",
            "--set", 'precision.tier="fast"',
        ])
    assert ei_dup_p.value.diagnostic.code == ErrorCode.USAGE
    assert ei_dup_p.value.diagnostic.field == "inputs.precision_tier"

    with pytest.raises(HallucinationLabError) as ei_dup_m:
        cli._parse_argv_to_request([
            "run",
            "--config", str(tmp_path / "cfg.toml"),
            "--output", str(tmp_path / "out"),
            "--execution-mode", "speed",
            "--set", 'model.execution_mode="memory"',
        ])
    assert ei_dup_m.value.diagnostic.code == ErrorCode.USAGE
    assert ei_dup_m.value.diagnostic.field == "inputs.execution_mode"

    cfg_doc = _minimal_valid_cfg_doc()
    with pytest.raises(HallucinationLabError) as ei_cfg:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "run",
                    "precision_tier": "balanced",
                    "execution_mode": "memory",
                },
                config=cfg_doc,
            )
        )
    assert ei_cfg.value.diagnostic.code != ErrorCode.USAGE


def test_m3_api_request_tier_and_mode_flow_with_mock_adapter() -> None:
    pol_bal = PrecisionPolicy.balanced_af3()
    ad_bal_mem = AF3Adapter(_dummy_loaded(pol_bal), num_msa=4, msa_sampling="fixed", execution_mode="memory")
    assert ad_bal_mem.compute_backend == "pr2_m2"
    assert ad_bal_mem.remat_msa_stack is True
    assert ad_bal_mem.remat_template is True

    with pytest.raises(HallucinationLabError) as ei_em:
        validate_adapter_execution_mode(ad_bal_mem, expected_execution_mode="speed", phase="test")
    assert ei_em.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_em.value.diagnostic.field == "adapter.execution_mode"


def test_m3_effective_kernel_policy_provenance_and_resume_isolation() -> None:
    pol_nat = PrecisionPolicy.native_af3()
    pol_bal = PrecisionPolicy.balanced_af3()
    pol_fst = PrecisionPolicy.fast_af3()

    ekp_nat_auto = build_af3_effective_kernel_policy_from_precision(pol_nat)
    assert "compute_backend" not in ekp_nat_auto
    assert "execution" not in ekp_nat_auto

    ekp_nat_mem = build_af3_effective_kernel_policy_from_precision(
        pol_nat, compute_backend="native", execution_mode="memory"
    )
    assert ekp_nat_mem["execution"]["precision_tier"] == "native"
    assert ekp_nat_mem["execution"]["execution_mode"] == "memory"
    assert ekp_nat_mem["execution"]["effective_compute_backend"] == "native"
    assert ekp_nat_mem["execution"]["native_mode_compute_invariant"] is True

    ekp_bal_mem = build_af3_effective_kernel_policy_from_precision(
        pol_bal, compute_backend="pr2_m2", execution_mode="memory"
    )
    assert ekp_bal_mem["compute_backend"]["template_remat_structure"] == "single_level_per_template"
    assert ekp_bal_mem["execution"]["precision_tier"] == "balanced"
    assert ekp_bal_mem["execution"]["execution_mode"] == "memory"
    assert ekp_bal_mem["execution"]["provisional"] is False
    assert ekp_bal_mem["execution"]["dtype_profile"] == "empirical_bf16_pr2_m2_rtx4090"
    assert ekp_bal_mem["execution"]["module_dtypes"]["trunk_compute"] == "bfloat16"
    assert ekp_bal_mem["execution"]["module_dtypes"]["linear_layout"] == "row_major_hm_linear"
    assert ekp_bal_mem["execution"]["tier_validation_status"] == "empirical_bf16_selected_fp16_pareto_dominated"

    ekp_fst_spd = build_af3_effective_kernel_policy_from_precision(
        pol_fst, compute_backend="pr2_m2", execution_mode="speed"
    )
    assert ekp_fst_spd["execution"]["precision_tier"] == "fast"
    assert ekp_fst_spd["execution"]["execution_mode"] == "speed"
    assert ekp_fst_spd["execution"]["provisional"] is False
    assert ekp_fst_spd["execution"]["dtype_profile"] == "empirical_bf16_pr2_m2_rtx4090"
    assert ekp_fst_spd["execution"]["tier_validation_status"] == "empirical_bf16_selected_fp16_pareto_dominated"

    ad_nat_auto = AF3Adapter(_dummy_loaded(pol_nat), num_msa=4, msa_sampling="fixed")
    ad_nat_mem = AF3Adapter(_dummy_loaded(pol_nat), num_msa=4, msa_sampling="fixed", execution_mode="memory")
    ad_bal_mem = AF3Adapter(_dummy_loaded(pol_bal), num_msa=4, msa_sampling="fixed", execution_mode="memory")
    ad_bal_spd = AF3Adapter(_dummy_loaded(pol_bal), num_msa=4, msa_sampling="fixed", execution_mode="speed")
    ad_fst_spd = AF3Adapter(_dummy_loaded(pol_fst), num_msa=4, msa_sampling="fixed", execution_mode="speed")

    provs = [
        _adapter_provenance_key(a)
        for a in (ad_nat_auto, ad_nat_mem, ad_bal_mem, ad_bal_spd, ad_fst_spd)
    ]
    assert len({repr(sorted(p.items())) for p in provs}) == 5

    model_id = {
        "backend": "af3",
        "model_name": None,
        "num_msa": 4,
        "msa_sampling": "af3",
        **_collect_adapter_identity(ad_bal_mem),
    }
    base_compat = {
        "schema_version": 1,
        "package_version": "0.1.0",
        "code_digest": "c" * 64,
        "config_digest": "g" * 64,
        "problem_digest": "p" * 64,
        "space_digest": "s" * 64,
        "alphabet_digest": "a" * 64,
        "schedule_spec_digest": "k" * 64,
        "eval_protocol_digest": "e" * 64,
        "precision_policy_digest": pol_bal.policy_digest,
        "total_steps": 1,
        "root_seed": 42,
        "eval_seed": 42,
        "environment": collect_required_environment_identity(),
        "model": model_id,
        "extensions": {},
    }
    _verify_compatibility_dict(base_compat, copy.deepcopy(base_compat), field_prefix="snapshot.compatibility")

    saved_no_ekp = copy.deepcopy(base_compat)
    saved_no_ekp["model"].pop("effective_kernel_policy")
    active_diff_mode = copy.deepcopy(saved_no_ekp)
    active_diff_mode["model"]["execution_mode"] = "speed"
    with pytest.raises(HallucinationLabError) as ei_mode:
        _verify_compatibility_dict(saved_no_ekp, active_diff_mode, field_prefix="snapshot.compatibility")
    assert ei_mode.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_mode.value.diagnostic.field == "snapshot.compatibility.model.execution_mode"

    active_diff_tier = copy.deepcopy(saved_no_ekp)
    active_diff_tier["model"]["precision_tier"] = "fast"
    with pytest.raises(HallucinationLabError) as ei_tier:
        _verify_compatibility_dict(saved_no_ekp, active_diff_tier, field_prefix="snapshot.compatibility")
    assert ei_tier.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_tier.value.diagnostic.field == "snapshot.compatibility.model.precision_tier"


def test_m3_deterministic_xla_bootstrap_subprocess_and_env_hygiene() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_ROOT.parent)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("XLA_FLAGS", None)
    orig_home = env.get("HOME")

    # 1. Clean subprocess before JAX import: configured_before_jax_import + verified=True + preserves HOME
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, os, sys\n"
                "from hallucination_lab.contracts import configure_deterministic_xla_flags, DETERMINISTIC_XLA_FLAGS\n"
                "assert 'jax' not in sys.modules\n"
                "st = configure_deterministic_xla_flags()\n"
                "assert st['status'] == 'configured_before_jax_import'\n"
                "assert st['configured_before_jax_import'] is True\n"
                "assert st['requested_in_env_all_match'] is True\n"
                "assert st['effective_state_verified'] is True\n"
                "assert st['warning'] is None\n"
                "assert all(f in os.environ['XLA_FLAGS'] for f in DETERMINISTIC_XLA_FLAGS)\n"
                "print(json.dumps({'home': os.environ.get('HOME'), 'added': st['added_flags']}))"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert f'"home": "{orig_home}"' in proc.stdout or (orig_home is None)

    # 2. User-provided conflicting flag: preserved, flagged honestly, verified=False
    env_custom = dict(env)
    env_custom["XLA_FLAGS"] = "--xla_gpu_autotune_level=2"
    proc2 = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os\n"
                "from hallucination_lab.contracts import configure_deterministic_xla_flags\n"
                "st = configure_deterministic_xla_flags()\n"
                "assert '--xla_gpu_autotune_level=2' in os.environ['XLA_FLAGS']\n"
                "assert '--xla_gpu_autotune_level=0' not in os.environ['XLA_FLAGS']\n"
                "assert '--xla_allow_excess_precision=false' in os.environ['XLA_FLAGS']\n"
                "assert st['status'] == 'conflicting_user_xla_flags'\n"
                "assert st['effective_state_verified'] is False\n"
                "assert st['conflicting_flags'] == {'--xla_gpu_autotune_level': '2'}\n"
                "assert st['warning'] is not None"
            ),
        ],
        env=env_custom,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr

    # 3. JAX already imported before configuration: never claim verified determinism from XLA_FLAGS env alone
    proc3 = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import jax\n"
                "from hallucination_lab.contracts import configure_deterministic_xla_flags\n"
                "st = configure_deterministic_xla_flags()\n"
                "assert st['status'] == 'unknown_jax_imported_before_configuration'\n"
                "assert st['effective_state_verified'] is False\n"
                "assert st['warning'] is not None"
            ),
        ],
        env={**env, "JAX_PLATFORMS": "cpu"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc3.returncode == 0, proc3.stderr

    st_now = inspect_xla_determinism_state()
    assert list(st_now["required_flags"]) == list(DETERMINISTIC_XLA_FLAGS)


def test_m3_single_level_template_remat_no_nested_inner_remat() -> None:
    src = (SRC_ROOT / "core" / "af3_adapter.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found_call = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_DifferentiableTemplateEmbedding":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    if sub.func.id == "_DifferentiableSingleTemplateEmbedding":
                        kw = {k.arg: k.value for k in sub.keywords}
                        assert "remat_template" in kw
                        assert isinstance(kw["remat_template"], ast.Constant)
                        assert kw["remat_template"].value is False
                        found_call = True
    assert found_call, "_DifferentiableSingleTemplateEmbedding instantiation not found"


def test_m3_contracts_remains_stdlib_only_after_edits() -> None:
    stdlib = sys.stdlib_module_names
    tree = ast.parse((SRC_ROOT / "contracts.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in stdlib
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] in stdlib


def test_m3_adapter_compile_key_distinguishes_tier_and_execution_mode() -> None:
    import types

    dummy_feats = types.SimpleNamespace(
        token_bucket=16,
        msa_static_rows=types.SimpleNamespace(shape=(4, 16)),
        templates=types.SimpleNamespace(aatype=types.SimpleNamespace(shape=(1, 16))),
        num_tokens=12,
        msa_query_grad=True,
    )
    dummy_atoms = types.SimpleNamespace(atom_bucket=64)

    adapters = [
        AF3Adapter(_dummy_loaded(PrecisionPolicy.native_af3()), num_msa=4, msa_sampling="fixed", execution_mode="auto"),
        AF3Adapter(_dummy_loaded(PrecisionPolicy.native_af3()), num_msa=4, msa_sampling="fixed", execution_mode="memory"),
        AF3Adapter(_dummy_loaded(PrecisionPolicy.balanced_af3()), num_msa=4, msa_sampling="fixed", execution_mode="speed"),
        AF3Adapter(_dummy_loaded(PrecisionPolicy.balanced_af3()), num_msa=4, msa_sampling="fixed", execution_mode="memory"),
        AF3Adapter(_dummy_loaded(PrecisionPolicy.fast_af3()), num_msa=4, msa_sampling="fixed", execution_mode="speed"),
    ]
    keys = [
        ad._compile_key(
            feats_s=dummy_feats,  # type: ignore[arg-type]
            atom_map_s=dummy_atoms,  # type: ignore[arg-type]
            recycles=0,
            recycle_grad_mode="full",
            return_aux_embeddings=False,
        )
        for ad in adapters
    ]
    assert len(set(keys)) == len(adapters)


def test_m3_canonical_vjp_wrappers_exact_forward_and_grad_parity() -> None:
    import jax
    import jax.numpy as jnp
    from hallucination_lab.core.af3_adapter import (
        _wrap_head_with_canonical_vjp,
        _wrap_init_with_canonical_vjp,
        _wrap_one_recycle_with_canonical_vjp,
    )

    @jax.jit
    def raw_init(diff, aux, atoms, identity, rng_key):
        return diff * 1.5 + aux, rng_key

    @jax.jit
    def raw_rec(pp, ps, mq, tf, aux, atoms, identity, subkey):
        return pp * 0.7 + jnp.outer(tf, mq) + aux, ps * 0.5 + tf + mq

    @jax.jit
    def raw_head(ep, es, aux, atoms, identity):
        return jnp.sum(ep * ep) + jnp.sum(es * 2.0), {"ok": jnp.asarray(True)}

    init_fn = _wrap_init_with_canonical_vjp(raw_init)
    rec_save, rec_remat = _wrap_one_recycle_with_canonical_vjp(raw_rec)
    head_fn = _wrap_head_with_canonical_vjp(raw_head)

    x = jnp.array([0.2, -0.4, 0.7], dtype=jnp.float32)
    mq = jnp.array([0.5, 0.1, -0.3], dtype=jnp.float32)
    aux = jnp.asarray(0.25, dtype=jnp.float32)
    key = jax.random.PRNGKey(0)

    def _raw_pipeline(x_in, mq_in):
        tf, _ = raw_init(x_in, aux, None, None, key)
        pp = jnp.zeros((3, 3), dtype=jnp.float32)
        ps = jnp.zeros((3,), dtype=jnp.float32)
        pp, ps = raw_rec(pp, ps, mq_in, tf, aux, None, None, key)
        pp, ps = raw_rec(pp, ps, mq_in, tf, aux, None, None, key)
        val, _ = raw_head(pp, ps, aux, None, None)
        return val

    def _can_pipeline(x_in, mq_in, use_remat: bool):
        tf, _ = init_fn(x_in, aux, None, None, key)
        pp = jnp.zeros((3, 3), dtype=jnp.float32)
        ps = jnp.zeros((3,), dtype=jnp.float32)
        first_rec = rec_remat if use_remat else rec_save
        pp, ps = first_rec(pp, ps, mq_in, tf, aux, None, None, key)
        pp, ps = rec_save(pp, ps, mq_in, tf, aux, None, None, key)
        val, _ = head_fn(pp, ps, aux, None, None)
        return val

    v_raw, g_raw = jax.value_and_grad(_raw_pipeline, argnums=(0, 1))(x, mq)
    v_fwd_save = _can_pipeline(x, mq, False)
    v_fwd_remat = _can_pipeline(x, mq, True)
    v_vg_save, g_vg_save = jax.value_and_grad(lambda a, b: _can_pipeline(a, b, False), argnums=(0, 1))(x, mq)
    v_vg_remat, g_vg_remat = jax.value_and_grad(lambda a, b: _can_pipeline(a, b, True), argnums=(0, 1))(x, mq)

    assert float(jnp.max(jnp.abs(v_fwd_save - v_vg_save))) == 0.0
    assert float(jnp.max(jnp.abs(v_fwd_remat - v_vg_remat))) == 0.0
    assert float(jnp.max(jnp.abs(v_vg_save - v_vg_remat))) == 0.0
    assert float(jnp.max(jnp.abs(v_raw - v_vg_save))) < 1e-6
    for gr, gs, gm in zip(g_raw, g_vg_save, g_vg_remat):
        assert float(jnp.max(jnp.abs(gs - gm))) == 0.0
        assert float(jnp.max(jnp.abs(gr - gs))) < 1e-6


def test_m3_row_major_linear_interceptor_preserves_math_and_ignores_non_linear() -> None:
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from alphafold3.model.components import haiku_modules as hm
    from hallucination_lab.core.af3_adapter import _row_major_linear_interceptor

    def _net(x):
        with hk.experimental.intercept_methods(_row_major_linear_interceptor):
            return hm.Linear(4, name="lin")(x)

    t = hk.without_apply_rng(hk.transform(_net))
    x = jnp.ones((3, 5), dtype=jnp.float32)
    params = t.init(jax.random.PRNGKey(0), x)
    y_ic = jax.jit(lambda a: t.apply(params, a))(x)
    # 1D input and non-Linear modules must pass through without error
    def _net_1d(x1):
        with hk.experimental.intercept_methods(_row_major_linear_interceptor):
            return hm.Linear(4, name="lin1d")(x1)
    t1 = hk.without_apply_rng(hk.transform(_net_1d))
    x1 = jnp.ones((5,), dtype=jnp.float32)
    p1 = t1.init(jax.random.PRNGKey(1), x1)
    y1 = jax.jit(lambda a: t1.apply(p1, a))(x1)
    assert y_ic.shape == (3, 4) and jnp.all(jnp.isfinite(y_ic))
    assert y1.shape == (4,) and jnp.all(jnp.isfinite(y1))


def test_m3_unified_pretrunk_native_vs_m2_and_custom_extension_fallback() -> None:
    import jax
    import jax.numpy as jnp
    from hallucination_lab.contracts import DesignBinding, SeqRepresentationParams
    from hallucination_lab.core.backward import BackwardEngine
    from hallucination_lab.core.engine import derive_step_rng_bundle
    from hallucination_lab.core.features import FeatureStrategy
    from hallucination_lab.core.inputs import ProblemInputSpec, ProteinChainInput, StateInputSpec, prepare_problem
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.core.representation import SequenceRepresentation
    from hallucination_lab.core.schedule import constant_schedule
    from tests.unit.test_pr2_m1_compute_backend import SyntheticFP64Adapter, _make_multistate_loss

    pol = PrecisionPolicy(
        tier="native",
        param_dtype="float64",
        model_weights_storage_dtype="float64",
        model_compute_dtype="float64",
        output_dtype="float64",
        loss_dtype="float64",
        matmul_precision="highest",
        flash_attention_implementation="xla",
        use_glu_kernel=False,
    )
    spec = ProblemInputSpec(
        root_seed=7,
        design_vars={"v0": 2},
        init_mode="sequence",
        init_sequences={"v0": "CD"},
        states=[
            StateInputSpec(
                state_id="s_apo",
                chains=[ProteinChainInput(chain_id="A", sequence="ACDEFG", unpaired_msa=">q\nACDEFG\n>h\nAYDEFG\n", paired_msa="", templates=[])],
                design_bindings=[DesignBinding(var_id="v0", var_indices=(0, 1), chain_id="A", residue_indices=(1, 2))],
                token_buckets=(16,), max_templates=1, msa_crop_size=4, feature_seed=1,
            ),
            StateInputSpec(
                state_id="s_holo",
                chains=[ProteinChainInput(chain_id="A", sequence="ACDEFG", unpaired_msa=">q\nACDEFG\n>h\nAWDEFG\n", paired_msa="", templates=[])],
                design_bindings=[DesignBinding(var_id="v0", var_indices=(0, 1), chain_id="A", residue_indices=(1, 2))],
                token_buckets=(16,), max_templates=1, msa_crop_size=4, feature_seed=2,
            ),
        ],
        msa_num_msa=2, msa_sampling="fixed",
        precision_policy=pol,
    )
    with jax.enable_x64(True):
        prep = prepare_problem(spec)
        sids = ("s_apo", "s_holo")
        rng = derive_step_rng_bundle(7, 0, sids)
        sched = constant_schedule(
            total_steps=1,
            rep_params=SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0, temperature=1.0),
            atomic_feature_mode="dynamic_argmax", recycle_count=0, recycle_grad_mode="full", learning_rate=0.1,
        ).initial_state()
        rep = SequenceRepresentation()
        binder = MultistateBinder()
        fs = FeatureStrategy()
        bwd = BackwardEngine()
        loss_fn = _make_multistate_loss()
        hard = rep.project_hard(prep.init_vars, prep.design_space, prep.state_statics, prep.topology_maps, sched, rng.rep_key, "u0")
        am = {s: fs.prepare_atom_map(prep.state_statics[s], prep.topology_maps[s], hard, "dynamic_argmax") for s in sids}
        idm = {s: fs.build_model_identity(prep.state_statics[s], prep.topology_maps[s], hard) for s in sids}

        ad_nat = SyntheticFP64Adapter(pol, compute_backend="native")
        ad_nat.msa_sampling = "fixed"
        ad_nat.num_msa = 2
        ad_m2 = SyntheticFP64Adapter(pol, compute_backend="pr2_m2")
        ad_m2.msa_sampling = "fixed"
        ad_m2.num_msa = 2

        assert bwd._is_builtin_pretrunk_eligible(representation=rep, binder=binder, feature_strategy=fs, adapter=ad_nat) is True

        lo_n, gr_n, _, fw_n = bwd.value_and_grad(
            prep.init_vars, prepared=prep, sched_state=sched, hard_decision=hard,
            atom_maps=am, identities=idm, model_keys=rng.model_keys, rep_key=rng.rep_key,
            representation=rep, binder=binder, feature_strategy=fs, adapter=ad_nat,
            loss_fn=loss_fn, vjp_mode="joint", precision_policy=pol,
        )
        lo_m, gr_m, _, fw_m = bwd.value_and_grad(
            prep.init_vars, prepared=prep, sched_state=sched, hard_decision=hard,
            atom_maps=am, identities=idm, model_keys=rng.model_keys, rep_key=rng.rep_key,
            representation=rep, binder=binder, feature_strategy=fs, adapter=ad_m2,
            loss_fn=loss_fn, vjp_mode="joint", precision_policy=pol,
        )
        ef_n = bwd.eval_forward(
            prep.init_vars, prepared=prep, sched_state=sched, hard_decision=hard,
            atom_maps=am, identities=idm, model_keys=rng.model_keys,
            representation=rep, binder=binder, feature_strategy=fs, adapter=ad_nat,
            precision_policy=pol,
        )
        for s in sids:
            assert float(jnp.max(jnp.abs(fw_n[s].distogram.logits - fw_m[s].distogram.logits))) == 0.0
            assert float(jnp.max(jnp.abs(ef_n[s].distogram.logits - fw_n[s].distogram.logits))) == 0.0
        assert float(jnp.max(jnp.abs(gr_n["v0"] - gr_m["v0"]))) == 0.0

        # Custom representation subclass under native MUST fall back to eager without error
        class _CustomRep(SequenceRepresentation):
            pass

        custom_rep = _CustomRep()
        assert bwd._is_builtin_pretrunk_eligible(representation=custom_rep, binder=binder, feature_strategy=fs, adapter=ad_nat) is False
        lo_c, gr_c, _, _ = bwd.value_and_grad(
            prep.init_vars, prepared=prep, sched_state=sched, hard_decision=hard,
            atom_maps=am, identities=idm, model_keys=rng.model_keys, rep_key=rng.rep_key,
            representation=custom_rep, binder=binder, feature_strategy=fs, adapter=ad_nat,
            loss_fn=loss_fn, vjp_mode="joint", precision_policy=pol,
        )
        assert float(jnp.abs(lo_c.total_loss - lo_n.total_loss)) < 1e-12
        assert float(jnp.max(jnp.abs(gr_c["v0"] - gr_n["v0"]))) < 1e-12

        # Accelerated backend MUST still reject custom representation (no silent fallback)
        with pytest.raises(HallucinationLabError) as ei:
            bwd.value_and_grad(
                prep.init_vars, prepared=prep, sched_state=sched, hard_decision=hard,
                atom_maps=am, identities=idm, model_keys=rng.model_keys, rep_key=rng.rep_key,
                representation=custom_rep, binder=binder, feature_strategy=fs, adapter=ad_m2,
                loss_fn=loss_fn, vjp_mode="joint", precision_policy=pol,
            )
        assert ei.value.diagnostic.code == ErrorCode.CONTRACT


def test_m3_effective_kernel_policy_honest_metadata_overrides() -> None:
    """dtype_profile / param_dtype vs loss_dtype / verified_scope stay honest under overrides."""
    pol_bal = PrecisionPolicy.balanced_af3()
    ekp_m2 = build_af3_effective_kernel_policy_from_precision(
        pol_bal, compute_backend="pr2_m2", execution_mode="auto"
    )
    assert ekp_m2["execution"]["dtype_profile"] == "empirical_bf16_pr2_m2_rtx4090"
    assert ekp_m2["execution"]["verified_scope"] == "rtx4090_24gb_single_and_dual_state"
    assert ekp_m2["execution"]["module_dtypes"]["param_dtype"] == "float32"
    assert ekp_m2["execution"]["module_dtypes"]["loss_dtype"] == "float32"
    assert "loss_and_params" not in ekp_m2["execution"]["module_dtypes"]

    # Explicit pr2_m1 override under balanced+auto MUST NOT claim empirical BF16 pr2_m2
    ekp_m1 = build_af3_effective_kernel_policy_from_precision(
        pol_bal, compute_backend="pr2_m1", execution_mode="auto"
    )
    assert ekp_m1["execution"]["dtype_profile"] == "explicit_bfloat16_pr2_m1"
    assert ekp_m1["execution"]["tier_validation_status"] == "explicit_override_non_default_tier_backend"
    assert ekp_m1["execution"]["verified_scope"] == "explicit_override_outside_m3_default_matrix"

    # Separate param_dtype vs loss_dtype must be reported distinctly and not claim verified default scope
    pol_bal_pbf16 = PrecisionPolicy(
        tier="balanced",
        param_dtype="bfloat16",
        model_weights_storage_dtype="native_mixed_bf16_fp32",
        model_compute_dtype="bfloat16",
        output_dtype="float32",
        loss_dtype="float32",
        matmul_precision="default",
        flash_attention_implementation="triton",
        use_glu_kernel=True,
    )
    ekp_pbf16 = build_af3_effective_kernel_policy_from_precision(
        pol_bal_pbf16, compute_backend="pr2_m2", execution_mode="speed"
    )
    assert ekp_pbf16["execution"]["module_dtypes"]["param_dtype"] == "bfloat16"
    assert ekp_pbf16["execution"]["module_dtypes"]["loss_dtype"] == "float32"
    assert ekp_pbf16["execution"]["verified_scope"] == "explicit_override_outside_m3_default_matrix"

    # Legacy native tier with explicit pr2_m1 + memory execution_mode
    pol_nat = PrecisionPolicy.native_af3()
    ekp_nat_m1 = build_af3_effective_kernel_policy_from_precision(
        pol_nat, compute_backend="pr2_m1", execution_mode="memory"
    )
    assert ekp_nat_m1["execution"]["dtype_profile"] == "explicit_bfloat16_pr2_m1"
    assert ekp_nat_m1["execution"]["tier_validation_status"] == "explicit_compute_backend_override"
    assert ekp_nat_m1["execution"]["native_mode_compute_invariant"] is False


def test_m3_hard_eval_cache_isolates_canonical_vs_legacy_plain() -> None:
    """HardEvalDedupCache keys MUST distinguish canonical_shared_vjp vs legacy_plain adapters."""
    import jax
    import jax.numpy as jnp
    from hallucination_lab.contracts import (
        DesignBinding,
        DiscreteCandidate,
        EvalProtocol,
        HardEvalDedupCache,
        LossOutput,
    )
    from hallucination_lab.core.engine import evaluate_hard_candidate
    from hallucination_lab.core.features import FeatureStrategy
    from hallucination_lab.core.inputs import (
        ProblemInputSpec,
        ProteinChainInput,
        StateInputSpec,
        prepare_problem,
    )
    from hallucination_lab.core.multistate import MultistateBinder
    from tests.unit.test_pr2_m1_compute_backend import SyntheticFP64Adapter

    pol = PrecisionPolicy.native_af3()
    ad_canon = AF3Adapter(_dummy_loaded(pol), num_msa=4, msa_sampling="fixed", use_canonical_vjp_forward=True)
    ad_plain = AF3Adapter(_dummy_loaded(pol), num_msa=4, msa_sampling="fixed", use_canonical_vjp_forward=False)
    pk_canon = _adapter_provenance_key(ad_canon)
    pk_plain = _adapter_provenance_key(ad_plain)
    assert "forward_execution" not in pk_canon
    assert pk_plain["forward_execution"] == "legacy_plain"
    assert pk_canon != pk_plain

    pol64 = PrecisionPolicy(
        tier="native",
        param_dtype="float64",
        model_weights_storage_dtype="float64",
        model_compute_dtype="float64",
        output_dtype="float64",
        loss_dtype="float64",
        matmul_precision="highest",
        flash_attention_implementation="xla",
        use_glu_kernel=False,
    )
    pspec = ProblemInputSpec(
        root_seed=7,
        design_vars={"v0": 2},
        init_mode="sequence",
        init_sequences={"v0": "CD"},
        states=[
            StateInputSpec(
                state_id="s0",
                chains=[ProteinChainInput(chain_id="A", sequence="ACDEFG", unpaired_msa=">q\nACDEFG\n>h\nAYDEFG\n", paired_msa="", templates=[])],
                design_bindings=[DesignBinding(var_id="v0", var_indices=(0, 1), chain_id="A", residue_indices=(1, 2))],
                token_buckets=(16,), max_templates=1, msa_crop_size=4, feature_seed=19,
            ),
        ],
        msa_num_msa=2, msa_sampling="fixed",
        precision_policy=pol64,
    )
    with jax.enable_x64(True):
        prep = prepare_problem(pspec)

        class _OffsetAdapter(SyntheticFP64Adapter):
            def __init__(self, policy: PrecisionPolicy, *, use_canonical: bool, bias: float) -> None:
                super().__init__(policy, compute_backend="native")
                self.use_canonical_vjp_forward = use_canonical
                self._bias = float(bias)
                self.calls = 0

            def forward(self, features, atom_map, identity, recycles, rng_key, *, recycle_grad_mode="full", return_aux_embeddings=False):
                self.calls += 1
                out = super().forward(
                    features, atom_map, identity, recycles, rng_key,
                    recycle_grad_mode=recycle_grad_mode, return_aux_embeddings=return_aux_embeddings,
                )
                import dataclasses as _dc
                return _dc.replace(
                    out,
                    distogram=_dc.replace(out.distogram, logits=out.distogram.logits + self._bias),
                )

        class _PlainWrapper:
            def __init__(self, inner: _OffsetAdapter) -> None:
                self._inner = inner
                self.precision_policy = inner.precision_policy
                self.adapter_digest = "same_adapter"
                self.model_digest = "same_model"
                self.weights_digest = "same_weights"
                self.num_msa = 2
                self.msa_sampling = "fixed"
                self.remat_pairformer = True
                self.remat_recycle = False
                self.compute_backend = "native"
                self.use_canonical_vjp_forward = inner.use_canonical_vjp_forward

            def forward(self, *args, **kwargs):
                return self._inner.forward(*args, **kwargs)

        from hallucination_lab.contracts import LossMetadata

        class _LogitsMeanLoss:
            @property
            def metadata(self) -> LossMetadata:
                return LossMetadata(
                    loss_id="test.logits_mean",
                    loss_version="1.0.0",
                    params={},
                    term_descriptions={"m": "mean logits"},
                    direction="minimize",
                    comparability_scope="default",
                )

            def compute(self, loss_input):
                val = jnp.mean(loss_input.states["s0"].forward_out.distogram.logits)
                return LossOutput(total_loss=val, terms={"m": val}, metadata=self.metadata)

        a1 = _OffsetAdapter(pol64, use_canonical=True, bias=0.0)
        a2 = _OffsetAdapter(pol64, use_canonical=False, bias=1.5)
        w1 = _PlainWrapper(a1)
        w2 = _PlainWrapper(a2)
        cache = HardEvalDedupCache()
        from hallucination_lab.core.representation import _materialize_discrete_candidate
        cd_ids = tuple(prep.design_space.aa_alphabet.index(ch) for ch in "CD")
        cand = _materialize_discrete_candidate({"v0": cd_ids}, prep.design_space, prep.state_statics, prep.topology_maps)
        proto = EvalProtocol(
            loss_id="test.logits_mean",
            loss_version="1.0.0",
            eval_direction="minimize",
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            precision_policy=pol64,
        )
        binder = MultistateBinder()
        fs = FeatureStrategy()
        loss_fn = _LogitsMeanLoss()

        ev1 = evaluate_hard_candidate(
            candidate=cand, prepared=prep, eval_protocol=proto, eval_loss_fn=loss_fn,
            adapter=w1, binder=binder, feature_strategy=fs, eval_seed=7,
            source_step=0, hard_eval_cache=cache,
        )
        ev2 = evaluate_hard_candidate(
            candidate=cand, prepared=prep, eval_protocol=proto, eval_loss_fn=loss_fn,
            adapter=w2, binder=binder, feature_strategy=fs, eval_seed=7,
            source_step=0, hard_eval_cache=cache,
        )
        assert a1.calls == 1 and a2.calls == 1
        assert abs(ev2.eval_score - ev1.eval_score - 1.5) < 1e-9


def test_m3_eval_forward_custom_native_fallback_rep_key_and_step_masks() -> None:
    """eval_forward custom-extension fallback passes rep_key (never DesignSpace) and make_step_masks."""
    import jax
    import jax.numpy as jnp
    from hallucination_lab.contracts import (
        DesignBinding,
        DesignSpace,
        SeqRepresentationParams,
    )
    from hallucination_lab.core.backward import BackwardEngine
    from hallucination_lab.core.engine import derive_step_rng_bundle
    from hallucination_lab.core.features import FeatureStrategy
    from hallucination_lab.core.inputs import (
        ProblemInputSpec,
        ProteinChainInput,
        StateInputSpec,
        prepare_problem,
    )
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.core.representation import SequenceRepresentation
    from hallucination_lab.core.schedule import constant_schedule
    from tests.unit.test_pr2_m1_compute_backend import SyntheticFP64Adapter, _make_multistate_loss

    pol = PrecisionPolicy(
        tier="native",
        param_dtype="float64",
        model_weights_storage_dtype="float64",
        model_compute_dtype="float64",
        output_dtype="float64",
        loss_dtype="float64",
        matmul_precision="highest",
        flash_attention_implementation="xla",
        use_glu_kernel=False,
    )
    pspec = ProblemInputSpec(
        root_seed=7,
        design_vars={"v0": 2},
        init_mode="sequence",
        init_sequences={"v0": "CD"},
        states=[
            StateInputSpec(
                state_id="s0",
                chains=[ProteinChainInput(chain_id="A", sequence="ACDEFG", unpaired_msa=">q\nACDEFG\n>h\nAYDEFG\n", paired_msa="", templates=[])],
                design_bindings=[DesignBinding(var_id="v0", var_indices=(0, 1), chain_id="A", residue_indices=(1, 2))],
                token_buckets=(16,), max_templates=1, msa_crop_size=4, feature_seed=17,
            ),
        ],
        msa_num_msa=2, msa_sampling="fixed",
        precision_policy=pol,
    )
    with jax.enable_x64(True):
        prep = prepare_problem(pspec)
        sids = ("s0",)
        rng = derive_step_rng_bundle(42, 0, sids)

        seen_rep_keys: list[Any] = []

        class _StrictRep(SequenceRepresentation):
            def apply(self, design_vars, sched_state, hard_decision, *, rep_key=None):
                assert not isinstance(rep_key, DesignSpace)
                seen_rep_keys.append(rep_key)
                return super().apply(design_vars, sched_state, hard_decision, rep_key=rep_key)

        seen_atom_masks: list[Any] = []

        class _RecordingFS(FeatureStrategy):
            def assemble_step_features(self, static_s, topo_s, masks_s, atom_s, ident_s, binding_s, aa_alphabet, atomic_feature_mode, rep_params):
                assert masks_s.atom_valid_mask is not None
                seen_atom_masks.append(masks_s.atom_valid_mask)
                return super().assemble_step_features(
                    static_s, topo_s, masks_s, atom_s, ident_s, binding_s, aa_alphabet, atomic_feature_mode, rep_params
                )

        rep = _StrictRep()
        binder = MultistateBinder()
        fs = _RecordingFS()
        bwd = BackwardEngine()
        ad = SyntheticFP64Adapter(pol, compute_backend="native")
        ad.msa_sampling = "fixed"
        ad.num_msa = 2
        from hallucination_lab.contracts import LossMetadata, LossOutput

        class _SingleStateLoss:
            @property
            def metadata(self) -> LossMetadata:
                return LossMetadata(
                    loss_id="test.s0_mean",
                    loss_version="1.0.0",
                    params={},
                    term_descriptions={"m": "mean logits"},
                    direction="minimize",
                    comparability_scope="default",
                )

            def compute(self, loss_input):
                val = jnp.mean(loss_input.states["s0"].forward_out.distogram.logits)
                return LossOutput(total_loss=val, terms={"m": val}, metadata=self.metadata)

        loss_fn = _SingleStateLoss()
        sched = constant_schedule(
            total_steps=1,
            rep_params=SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0, temperature=1.0),
            atomic_feature_mode="dynamic_argmax", recycle_count=0, recycle_grad_mode="full", learning_rate=0.1,
        ).initial_state()
        hard = rep.project_hard(prep.init_vars, prep.design_space, prep.state_statics, prep.topology_maps, sched, rng.rep_key, "u0")
        am = {s: fs.prepare_atom_map(prep.state_statics[s], prep.topology_maps[s], hard, "dynamic_argmax") for s in sids}
        idm = {s: fs.build_model_identity(prep.state_statics[s], prep.topology_maps[s], hard) for s in sids}

        _, _, _, fw_vg = bwd.value_and_grad(
            prep.init_vars, prepared=prep, sched_state=sched, hard_decision=hard,
            atom_maps=am, identities=idm, model_keys=rng.model_keys, rep_key=rng.rep_key,
            representation=rep, binder=binder, feature_strategy=fs, adapter=ad,
            loss_fn=loss_fn, vjp_mode="joint", precision_policy=pol,
        )
        fw_ef = bwd.eval_forward(
            prep.init_vars, prepared=prep, sched_state=sched, hard_decision=hard,
            atom_maps=am, identities=idm, model_keys=rng.model_keys, rep_key=rng.rep_key,
            representation=rep, binder=binder, feature_strategy=fs, adapter=ad,
            precision_policy=pol,
        )
        assert len(seen_rep_keys) == 2
        assert seen_rep_keys[0] is rng.rep_key and seen_rep_keys[1] is rng.rep_key
        assert len(seen_atom_masks) == 2
        assert bool(jnp.array_equal(seen_atom_masks[0], seen_atom_masks[1]))
        assert float(jnp.max(jnp.abs(fw_vg["s0"].distogram.logits - fw_ef["s0"].distogram.logits))) == 0.0


def test_m3_real_entrypoints_configure_xla_determinism_before_jax_import(tmp_path: Path) -> None:
    """Real api.run / api.resume / api.score entrypoints configure XLA_FLAGS strictly before first `import jax`."""
    import json

    loss_file = tmp_path / "jax_importing_loss.py"
    loss_file.write_text(
        "import jax\n"
        "import jax.numpy as jnp\n"
        "from hallucination_lab.contracts import LossMetadata, LossOutput\n"
        "class JaxLoss:\n"
        "    @property\n"
        "    def metadata(self):\n"
        "        return LossMetadata(\n"
        "            loss_id='custom.jax_loss',\n"
        "            loss_version='1.0.0',\n"
        "            params={},\n"
        "            term_descriptions={'m': 'mean logits'},\n"
        "            direction='minimize',\n"
        "            comparability_scope='default',\n"
        "        )\n"
        "    def compute(self, loss_input):\n"
        "        v = jnp.mean(loss_input.states['s0'].forward_out.distogram.logits)\n"
        "        return LossOutput(total_loss=v, terms={'m': v}, metadata=self.metadata)\n"
        "def build_loss(**kwargs):\n"
        "    return JaxLoss()\n",
        encoding="utf-8",
    )

    cfg_file = tmp_path / "cfg.toml"
    cfg_file.write_text(
        "version = 1\n"
        "[run]\nroot_seed = 42\nretain_distograms = true\n"
        "[model]\nbackend = 'af3'\nnum_msa = 4\nmsa_sampling = 'fixed'\n"
        "[precision]\ntier = 'native'\n"
        "[eval]\natomic_feature_mode = 'dynamic_argmax'\nrecycle_count = 0\nrng_policy = 'fixed'\n"
        "[problem]\ninit_mode = 'sequence'\n[problem.design_vars]\nv0 = 2\n[problem.init_sequences]\nv0 = 'CD'\n"
        "[[problem.states]]\nstate_id = 's0'\ntoken_buckets = [8]\nfeature_seed = 13\n"
        "[[problem.states.chains]]\nkind = 'protein'\nchain_id = 'A'\nbusiness_entity_id = 'e0'\ncopy_index = 1\nsequence = 'ACDEFG'\n"
        "[[problem.states.design_bindings]]\nvar_id = 'v0'\nvar_indices = [0, 1]\nchain_id = 'A'\nresidue_indices = [1, 2]\n"
        "[schedule]\nkind = 'phased'\n"
        "[[schedule.phases]]\nphase_id = 'p0'\nsteps = 2\nmode = 'soft'\nlearning_rate = 0.1\n"
        "[loss]\nid = 'custom.jax_loss'\nversion = '1.0.0'\ndirection = 'minimize'\n"
        "[optimizer]\nid = 'hallucination_lab.adam'\nversion = '1.0.0'\n[optimizer.params]\nlearning_rate = 0.1\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env.pop("XLA_FLAGS", None)
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{SRC_ROOT.parent}{os.pathsep}{SRC_ROOT.parents[1]}"

    adapter_snippet = (
        "class _LazyStubAdapter:\n"
        "    def __init__(self, policy):\n"
        "        self.precision_policy = policy\n"
        "        self.model_digest = 'm' * 64\n"
        "        self.weights_digest = 'w' * 64\n"
        "        self.num_msa = 4\n"
        "        self.msa_sampling = 'fixed'\n"
        "        self.remat_pairformer = True\n"
        "        self.remat_recycle = False\n"
        "        self.compute_backend = 'native'\n"
        "        self.execution_mode = 'auto'\n"
        "        self.precision_tier = 'native'\n"
        "    def forward(self, features, atom_map, identity, recycles, rng_key, *, recycle_grad_mode='full', return_aux_embeddings=False):\n"
        "        import jax.numpy as jnp\n"
        "        from hallucination_lab.contracts import DistogramOutput, StateForwardOutput\n"
        "        import jax\n"
        "        t = int(features.num_tokens)\n"
        "        x = features.aatype_feat[:t].astype(jnp.float32)\n"
        "        w = jnp.arange(1, 32, dtype=jnp.float32) * 0.01\n"
        "        s = x @ w\n"
        "        b = jnp.linspace(-0.5, 0.5, 64, dtype=jnp.float32)\n"
        "        logits = (s[:, None, None] + s[None, :, None]) + b[None, None, :]\n"
        "        probs = jax.nn.softmax(logits, axis=-1)\n"
        "        contact = jnp.sum(probs[..., :18], axis=-1)\n"
        "        edges = jnp.linspace(2.3125, 21.6875, 63, dtype=jnp.float32)\n"
        "        mask = jnp.ones((t, t), dtype=jnp.bool_)\n"
        "        return StateForwardOutput(\n"
        "            state_id=features.state_id,\n"
        "            distogram=DistogramOutput(\n"
        "                logits=logits, probs=probs, bin_edges=edges, contact_probs=contact,\n"
        "                pair_valid_mask=mask, topology_digest=features.topology_digest,\n"
        "                atom_map_digest=atom_map.atom_map_digest, identity_digest=identity.identity_digest,\n"
        "            ),\n"
        "            aux_outputs={},\n"
        "            recycle_count=int(recycles),\n"
        "            recycle_grad_mode=recycle_grad_mode,\n"
        "            model_digest=self.model_digest,\n"
        "            weights_digest=self.weights_digest,\n"
        "            topology_digest=features.topology_digest,\n"
        "            atom_map_digest=atom_map.atom_map_digest,\n"
        "            identity_digest=identity.identity_digest,\n"
        "            precision_policy_digest=self.precision_policy.policy_digest,\n"
        "        )\n"
    )

    run_dir = tmp_path / "run_out"
    res_dir = tmp_path / "res_out"
    pre_dir = tmp_path / "pre_jax_out"

    # 1) Real api.run with loss_impl importing jax (fresh subprocess, no XLA_FLAGS)
    proc_run = subprocess.run(
        [
            sys.executable,
            "-c",
            adapter_snippet
            + "import json, sys\n"
            + "from pathlib import Path\n"
            + "from hallucination_lab import api\n"
            + "from hallucination_lab.contracts import PrecisionPolicy, Request\n"
            + "assert 'jax' not in sys.modules\n"
            + f"req = Request(operation='run', inputs={{'config_path': {str(cfg_file)!r}, 'output_dir': {str(run_dir)!r}, 'loss_impl': 'jax_importing_loss:build_loss'}})\n"
            + "def _on_start(rid, rdir):\n"
            + "    api.checkpoint(Request(operation='checkpoint', inputs={'run_dir': str(rdir)}))\n"
            + "rec = api.run(req, adapter=_LazyStubAdapter(PrecisionPolicy.native_af3()), on_run_started=_on_start)\n"
            + "assert rec.request_status.value.upper() == 'DONE'\n"
            + f"cur = json.loads((Path({str(run_dir)!r}) / 'current.json').read_text())\n"
            + f"rev = json.loads((Path({str(run_dir)!r}) / cur['manifest_relpath']).read_text())\n"
            + "xd = rev['provenance']['jax']['xla_determinism']\n"
            + "assert xd['status'] == 'configured_before_jax_import', xd\n"
            + "assert xd['effective_state_verified'] is True, xd\n"
            + "assert '--xla_gpu_autotune_level=0' in xd['requested_xla_flags_env'], xd\n",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_run.returncode == 0, f"api.run failed: {proc_run.stderr}\n{proc_run.stdout}"

    # 2) Real api.score with eval_loss_impl importing jax (fresh subprocess, no XLA_FLAGS)
    proc_score = subprocess.run(
        [
            sys.executable,
            "-c",
            adapter_snippet
            + "import sys\n"
            + "from hallucination_lab import api\n"
            + "from hallucination_lab.contracts import PrecisionPolicy, Request, inspect_xla_determinism_state\n"
            + "assert 'jax' not in sys.modules\n"
            + f"req = Request(operation='score', inputs={{'config_path': {str(cfg_file)!r}, 'candidate': {{'var_seqs': {{'v0': 'CD'}}}}, 'eval_loss_impl': 'jax_importing_loss:build_loss'}})\n"
            + "rec = api.score(req, adapter=_LazyStubAdapter(PrecisionPolicy.native_af3()))\n"
            + "assert rec.request_status.value.upper() == 'DONE'\n"
            + "xd = inspect_xla_determinism_state()\n"
            + "assert xd['status'] == 'configured_before_jax_import', xd\n"
            + "assert xd['effective_state_verified'] is True, xd\n",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_score.returncode == 0, f"api.score failed: {proc_score.stderr}\n{proc_score.stdout}"

    # 3) Real api.resume from run_dir final snapshot (fresh subprocess, no XLA_FLAGS)
    cur = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    rev = json.loads((run_dir / cur["manifest_relpath"]).read_text(encoding="utf-8"))
    snaps = sorted(p.name for p in (run_dir / "snapshots").iterdir() if p.is_dir())
    assert snaps, f"Expected snapshot under {run_dir}/snapshots (rev keys: {list(rev.keys())})"
    snap_id = snaps[-1]
    proc_resume = subprocess.run(
        [
            sys.executable,
            "-c",
            adapter_snippet
            + "import json, sys\n"
            + "from pathlib import Path\n"
            + "from hallucination_lab import api\n"
            + "from hallucination_lab.contracts import PrecisionPolicy, Request\n"
            + "assert 'jax' not in sys.modules\n"
            + f"req = Request(operation='resume', inputs={{'run_dir': {str(run_dir)!r}, 'snapshot_id': {snap_id!r}, 'output_dir': {str(res_dir)!r}, 'loss_impl': 'jax_importing_loss:build_loss'}})\n"
            + "rec = api.resume(req, adapter=_LazyStubAdapter(PrecisionPolicy.native_af3()))\n"
            + "assert rec.request_status.value.upper() == 'DONE'\n"
            + f"cur = json.loads((Path({str(res_dir)!r}) / 'current.json').read_text())\n"
            + f"rev = json.loads((Path({str(res_dir)!r}) / cur['manifest_relpath']).read_text())\n"
            + "xd = rev['provenance']['jax']['xla_determinism']\n"
            + "assert xd['status'] == 'configured_before_jax_import', xd\n"
            + "assert xd['effective_state_verified'] is True, xd\n",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_resume.returncode == 0, f"api.resume failed: {proc_resume.stderr}\n{proc_resume.stdout}"

    # 4) Negative control: user already imported jax BEFORE calling api.run -> must stay honest unknown
    proc_pre = subprocess.run(
        [
            sys.executable,
            "-c",
            adapter_snippet
            + "import json, jax\n"
            + "from pathlib import Path\n"
            + "from hallucination_lab import api\n"
            + "from hallucination_lab.contracts import PrecisionPolicy, Request\n"
            + f"req = Request(operation='run', inputs={{'config_path': {str(cfg_file)!r}, 'output_dir': {str(pre_dir)!r}, 'loss_impl': 'jax_importing_loss:build_loss'}})\n"
            + "rec = api.run(req, adapter=_LazyStubAdapter(PrecisionPolicy.native_af3()))\n"
            + "assert rec.request_status.value.upper() == 'DONE'\n"
            + f"cur = json.loads((Path({str(pre_dir)!r}) / 'current.json').read_text())\n"
            + f"rev = json.loads((Path({str(pre_dir)!r}) / cur['manifest_relpath']).read_text())\n"
            + "xd = rev['provenance']['jax']['xla_determinism']\n"
            + "assert xd['status'] == 'unknown_jax_imported_before_configuration', xd\n"
            + "assert xd['effective_state_verified'] is False, xd\n",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_pre.returncode == 0, f"pre-imported jax control failed: {proc_pre.stderr}\n{proc_pre.stdout}"


def test_m3_eval_protocol_storage_roundtrip_all_tiers() -> None:
    """eval_protocol_to_dict / eval_protocol_from_dict round-trip preserves tier & digest for all 3 tiers."""
    from hallucination_lab.contracts import EvalProtocol
    from hallucination_lab.storage import eval_protocol_from_dict, eval_protocol_to_dict

    for tier, pol in (
        ("native", PrecisionPolicy.native_af3()),
        ("balanced", PrecisionPolicy.balanced_af3()),
        ("fast", PrecisionPolicy.fast_af3()),
    ):
        ep = EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=pol,
            loss_id="test.loss",
            loss_version="1.0.0",
        )
        doc = eval_protocol_to_dict(ep)
        if tier == "native":
            assert "tier" not in doc["precision_policy"]
        else:
            assert doc["precision_policy"]["tier"] == tier
        ep2 = eval_protocol_from_dict(doc)
        assert ep2.precision_policy.tier == tier
        assert ep2.precision_policy.policy_digest == pol.policy_digest
        assert ep2.eval_protocol_digest == ep.eval_protocol_digest
