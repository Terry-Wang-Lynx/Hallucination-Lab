"""Unit tests for PR2 v6 four implementations (native, balanced_jax, balanced_cuda, fast)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import re

import numpy as np
import pytest

from hallucination_lab import api, cli, config as cfg_mod, runtime
from hallucination_lab.contracts import (
    CUDA_IMPLEMENTATIONS,
    ErrorCode,
    HallucinationLabError,
    PrecisionPolicy,
    Request,
    SCHEMA_VERSION,
    VALID_IMPLEMENTATIONS,
    build_af3_effective_kernel_policy_from_precision,
    default_implementation_for_tier,
    resolve_execution_plan,
    resolve_tier_and_implementation,
    tier_for_implementation,
)
from hallucination_lab.core.af3_adapter import AF3Adapter, LoadedAF3Params
from hallucination_lab.core.engine import _adapter_provenance_key
from hallucination_lab.core.loss import validate_adapter_implementation
from hallucination_lab.core.sbp_cuda_fast import (
    CUDA_DIR_ENV,
    CUDA_DISABLE_ENV,
    FwdPrecision,
    GradPrecision,
    VerifiedFastCudaBundle,
    build_fast_cuda_policy_info,
    cuda_profile_for_implementation,
    resolve_fast_cuda_dir,
)


def _dummy_loaded(
    policy: PrecisionPolicy,
    *,
    bundle: VerifiedFastCudaBundle | None = None,
    fallback_reason: str | None = None,
) -> LoadedAF3Params:
    return LoadedAF3Params(
        params={},
        scope_count=173,
        tensor_count=1,
        dtype_histogram={"bfloat16": 1},
        identifier_hex="0" * 32,
        weights_digest="1" * 64,
        model_digest="2" * 64,
        precision_policy=policy,
        fast_cuda_bundle=bundle,
        fast_cuda_fallback_reason=fallback_reason,
    )


def _fake_bundle(tmp_path: Path) -> VerifiedFastCudaBundle:
    return VerifiedFastCudaBundle(
        cuda_dir=tmp_path,
        grad_lib_path=tmp_path / "libsbp_af3_grad_r10.so",
        fwd_lib_path=tmp_path / "libsbp_af3_trunk_r10.so",
        weight_bundle_dir=tmp_path / "weights",
        checkpoint_sha256="a" * 64,
        manifest_sha256="b" * 64,
        grad_lib_sha256="c" * 64,
        fwd_lib_sha256="d" * 64,
    )


def _minimal_cfg_doc(
    *,
    tier: str | None = None,
    implementation: str | None = None,
    execution_mode: str | None = None,
    compute_backend: str | None = None,
) -> dict[str, Any]:
    model: dict[str, Any] = {"backend": "af3"}
    if implementation is not None:
        model["implementation"] = implementation
    if execution_mode is not None:
        model["execution_mode"] = execution_mode
    if compute_backend is not None:
        model["compute_backend"] = compute_backend
    doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "model": model,
        "run": {"root_seed": 0},
        "loss": {"id": "demo.loss", "version": "1.0.0"},
        "optimizer": {"id": "hallucination_lab.sgd", "version": "1.0.0"},
        "schedule": {"kind": "constant", "total_steps": 1},
        "problem": {
            "design_vars": {"v0": 2},
            "states": [
                {
                    "state_id": "s0",
                    "chains": [{"chain_id": "A", "kind": "protein", "sequence": "ACDEFG"}],
                    "design_bindings": [
                        {"var_id": "v0", "var_indices": [0, 1], "chain_id": "A", "residue_indices": [1, 2]}
                    ],
                    "token_buckets": [8],
                    "msa_crop_size": 16,
                    "feature_seed": 1,
                }
            ],
        },
    }
    if tier is not None:
        doc["precision"] = {"tier": tier}
    return doc


def test_v6_tier_implementation_and_execution_plan_matrix() -> None:
    assert VALID_IMPLEMENTATIONS == frozenset({"native", "balanced_jax", "balanced_cuda", "fast"})
    assert CUDA_IMPLEMENTATIONS == frozenset({"balanced_cuda", "fast"})
    assert default_implementation_for_tier("native") == "native"
    assert default_implementation_for_tier("balanced") == "balanced_cuda"
    assert default_implementation_for_tier("fast") == "fast"
    assert tier_for_implementation("balanced_cuda") == "balanced"
    assert tier_for_implementation("balanced_jax") == "balanced"

    assert resolve_tier_and_implementation(implementation="balanced_cuda") == ("balanced", "balanced_cuda")
    assert resolve_tier_and_implementation(precision_tier="balanced", implementation="balanced_cuda") == (
        "balanced",
        "balanced_cuda",
    )
    with pytest.raises(ValueError, match="Conflicting precision_tier"):
        resolve_tier_and_implementation(precision_tier="native", implementation="balanced_cuda")
    with pytest.raises(ValueError, match="Conflicting precision_tier"):
        resolve_tier_and_implementation(precision_tier="fast", implementation="balanced_cuda")

    for mode in ("auto", "speed", "memory"):
        p_jax = resolve_execution_plan(
            precision_tier="balanced", execution_mode=mode, implementation="balanced_jax", num_states=2
        )
        p_cuda = resolve_execution_plan(
            precision_tier="balanced", execution_mode=mode, implementation="balanced_cuda", num_states=2
        )
        assert p_jax["implementation"] == "balanced_jax"
        assert p_cuda["implementation"] == "balanced_cuda"
        assert p_cuda["effective_compute_backend"] == "pr2_m2"
        assert p_jax["effective_vjp_mode"] == p_cuda["effective_vjp_mode"]

    with pytest.raises(ValueError, match="requires compute_backend='pr2_m2'"):
        resolve_execution_plan(
            precision_tier="balanced",
            execution_mode="auto",
            implementation="balanced_cuda",
            explicit_compute_backend="pr2_m1",
        )


def test_v6_config_toml_and_run_config_precedence_and_conflicts() -> None:
    assert "model.implementation" in cfg_mod.CONFIG_SCHEMA

    # Omitting both tier & implementation, or giving tier="balanced" alone -> unified balanced_cuda + TF32 + Auto.
    rc_all_omitted = cfg_mod.resolve_config(config=_minimal_cfg_doc())
    assert rc_all_omitted.precision_policy.tier == "balanced"
    assert rc_all_omitted.effective["model"]["implementation"] == "balanced_cuda"
    assert rc_all_omitted.effective["model"]["cuda_grad_precision"] == "tf32"
    assert rc_all_omitted.effective["model"]["execution_mode"] == "auto"

    rc_bal = cfg_mod.resolve_config(config=_minimal_cfg_doc(tier="balanced"))
    assert rc_bal.precision_policy.tier == "balanced"
    assert rc_bal.effective["model"]["implementation"] == "balanced_cuda"
    assert rc_bal.effective["model"]["cuda_grad_precision"] == "tf32"

    rc_bj = cfg_mod.resolve_config(config=_minimal_cfg_doc(implementation="balanced_jax"))
    assert rc_bj.precision_policy.tier == "balanced"
    assert rc_bj.effective["model"]["implementation"] == "balanced_jax"
    assert rc_bj.effective["model"]["cuda_grad_precision"] is None

    # Explicit implementation alone derives precision.tier.
    rc_bc = cfg_mod.resolve_config(config=_minimal_cfg_doc(implementation="balanced_cuda", execution_mode="memory"))
    assert rc_bc.precision_policy.tier == "balanced"
    assert rc_bc.effective["model"]["implementation"] == "balanced_cuda"
    assert rc_bc.effective["model"]["execution_mode"] == "memory"
    assert rc_bc.effective["model"]["compute_backend"] == "pr2_m2"

    # CLI/override --implementation balanced_cuda overrides base precision.tier="native".
    rc_ov = cfg_mod.resolve_config(
        config=_minimal_cfg_doc(tier="native"),
        overrides={"model": {"implementation": "balanced_cuda"}},
    )
    assert rc_ov.precision_policy.tier == "balanced"
    assert rc_ov.effective["model"]["implementation"] == "balanced_cuda"
    assert rc_ov.effective["model"]["compute_backend"] == "pr2_m2"

    # Same-level conflict rejected.
    with pytest.raises(HallucinationLabError) as ei_same:
        cfg_mod.resolve_config(config=_minimal_cfg_doc(tier="native", implementation="balanced_cuda"))
    assert ei_same.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_same.value.diagnostic.field == "model.implementation"

    # Base explicit balanced_cuda contradicted by override precision.tier="fast" rejected.
    with pytest.raises(HallucinationLabError) as ei_ov_tier:
        cfg_mod.resolve_config(
            config=_minimal_cfg_doc(implementation="balanced_cuda"),
            overrides={"precision": {"tier": "fast"}},
        )
    assert ei_ov_tier.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_ov_tier.value.diagnostic.field == "model.implementation"

    # RunConfig parity (v7 unified default: balanced_cuda + tf32 + auto)
    r0 = cfg_mod.RunConfig()
    assert r0.precision_tier == "balanced" and r0.implementation == "balanced_cuda"
    assert r0.cuda_grad_precision == "tf32" and r0.execution_mode == "auto"
    r_nat = cfg_mod.RunConfig(implementation="native")
    assert r_nat.precision_tier == "native" and r_nat.implementation == "native"
    r_bc = cfg_mod.RunConfig(implementation="balanced_cuda", execution_mode="speed")
    assert r_bc.precision_tier == "balanced"
    assert r_bc.implementation == "balanced_cuda"
    assert r_bc.compute_backend == "pr2_m2"
    assert r_bc.to_mapping()["implementation"] == "balanced_cuda"

    with pytest.raises(HallucinationLabError) as ei_rc:
        cfg_mod.RunConfig(precision_policy=PrecisionPolicy.native_af3(), implementation="balanced_cuda")
    assert ei_rc.value.diagnostic.code == ErrorCode.CONFIG

    eff_rc, _ = cfg_mod.resolve_run_config(
        cfg_mod.RunConfig(),
        overrides={"implementation": "balanced_cuda", "execution_mode": "memory"},
    )
    assert eff_rc.precision_tier == "balanced"
    assert eff_rc.implementation == "balanced_cuda"
    assert eff_rc.execution_mode == "memory"


def test_v6_cli_and_request_implementation_parity_and_conflicts(tmp_path: Path) -> None:
    _, subs = cli._build_parser(include_meta_flags=False)
    for cmd in ("check", "score", "run"):
        assert "--implementation" in cli._SUBCOMMAND_SPECS[cmd].single_flags
        opts = {o for a in subs[cmd]._actions for o in a.option_strings}
        assert "--implementation" in opts

    req = cli._parse_argv_to_request([
        "run",
        "--config", str(tmp_path / "cfg.toml"),
        "--output", str(tmp_path / "out"),
        "--implementation", "balanced_cuda",
        "--execution-mode", "memory",
    ])
    assert req.inputs["implementation"] == "balanced_cuda"
    assert req.inputs["execution_mode"] == "memory"

    # Conflict between --precision native and --implementation balanced_cuda is USAGE error.
    with pytest.raises(HallucinationLabError) as ei_conflict:
        cli._parse_argv_to_request([
            "run",
            "--config", str(tmp_path / "cfg.toml"),
            "--output", str(tmp_path / "out"),
            "--precision", "native",
            "--implementation", "balanced_cuda",
        ])
    assert ei_conflict.value.diagnostic.code == ErrorCode.USAGE
    assert ei_conflict.value.diagnostic.field == "inputs.implementation"

    # Conflict between --implementation and --set model.implementation=... is USAGE error.
    with pytest.raises(HallucinationLabError) as ei_dup:
        cli._parse_argv_to_request([
            "run",
            "--config", str(tmp_path / "cfg.toml"),
            "--output", str(tmp_path / "out"),
            "--implementation", "balanced_cuda",
            "--set", 'model.implementation="balanced_jax"',
        ])
    assert ei_dup.value.diagnostic.code == ErrorCode.USAGE
    assert ei_dup.value.diagnostic.field == "inputs.implementation"

    # Same validation via Python Request API
    bad_req = Request(
        operation="run",
        inputs={
            "output_dir": str(tmp_path / "out"),
            "precision_tier": "fast",
            "implementation": "balanced_cuda",
        },
        config=_minimal_cfg_doc(),
    )
    errs = api.collect_request_usage_errors(bad_req)
    assert any(d.field == "inputs.implementation" for _, d in errs)


def test_v6_cuda_profile_env_and_truthful_ekp_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prof_bc = cuda_profile_for_implementation("balanced_cuda")
    assert prof_bc.fwd_precision == FwdPrecision.FP16_BF16
    assert prof_bc.grad_precision == GradPrecision.TF32
    assert prof_bc.allow_cuda_graph is True
    assert prof_bc.template_gradient is True
    assert prof_bc.deterministic is True

    prof_fast = cuda_profile_for_implementation("fast")
    assert prof_fast.fwd_precision == FwdPrecision.FAST_FP8
    assert prof_fast.grad_precision == GradPrecision.BF16
    assert prof_fast.allow_cuda_graph is True
    assert prof_fast.template_gradient is True

    # Env resolution supports HALLUCINATION_LAB_CUDA_DIR and HALLUCINATION_LAB_DISABLE_CUDA
    monkeypatch.delenv("HALLUCINATION_LAB_FAST_CUDA_DIR", raising=False)
    monkeypatch.delenv("SBP_AF3_CUDA_DIR", raising=False)
    monkeypatch.delenv("HALLUCINATION_LAB_DISABLE_FAST_CUDA", raising=False)
    monkeypatch.setenv(CUDA_DIR_ENV, str(tmp_path))
    monkeypatch.delenv(CUDA_DISABLE_ENV, raising=False)
    assert resolve_fast_cuda_dir() == tmp_path.resolve()
    monkeypatch.setenv(CUDA_DISABLE_ENV, "1")
    assert resolve_fast_cuda_dir() is None

    # Active Balanced CUDA EKP
    pol_bal = PrecisionPolicy.balanced_af3()
    b = _fake_bundle(tmp_path)
    ekp_bc = build_af3_effective_kernel_policy_from_precision(
        pol_bal,
        compute_backend="pr2_m2",
        execution_mode="auto",
        implementation="balanced_cuda",
        fast_cuda_info=build_fast_cuda_policy_info(b, profile=prof_bc),
    )
    assert ekp_bc["compute_backend"]["af3_trunk_backend"] == "sbp_cuda_r10_tf32_last_fp16_bf16_prefix"
    assert ekp_bc["compute_backend"]["cuda_prefix_precision"] == "FP16_BF16"
    assert ekp_bc["compute_backend"]["cuda_grad_precision"] == "TF32"
    assert ekp_bc["compute_backend"]["cuda_allow_graph"] is True
    assert ekp_bc["compute_backend"]["cuda_template_gradient"] is True
    assert ekp_bc["execution"]["requested_implementation"] == "balanced_cuda"
    assert ekp_bc["execution"]["actual_implementation"] == "balanced_cuda"
    assert ekp_bc["execution"]["actual_backend"] == "sbp_cuda_r10"
    assert ekp_bc["execution"]["fallback_occurred"] is False
    assert ekp_bc["execution"]["module_dtypes"]["recycle_carry"] == "float32_host_bf16_device"

    # Fallback Balanced CUDA EKP NEVER claims balanced_cuda or sbp_cuda_r10
    ekp_fb = build_af3_effective_kernel_policy_from_precision(
        pol_bal,
        compute_backend="pr2_m2",
        execution_mode="auto",
        implementation="balanced_cuda",
        fast_cuda_info=build_fast_cuda_policy_info(None, fallback_reason="fast_cuda_dir_not_configured"),
    )
    assert ekp_fb["execution"]["requested_implementation"] == "balanced_cuda"
    assert ekp_fb["execution"]["actual_implementation"] == "balanced_jax"
    assert ekp_fb["execution"]["actual_backend"] == "jax_xla_tokamax_triton_cublas"
    assert ekp_fb["execution"]["fallback_occurred"] is True
    assert ekp_fb["execution"]["fallback_reason"] == "fast_cuda_dir_not_configured"
    assert ekp_fb["execution"]["tier_validation_status"] == "balanced_cuda_jax_pr2_m2_fallback"


def test_v6_adapter_provenance_fallback_summary_and_resume_isolation(tmp_path: Path) -> None:
    pol_bal = PrecisionPolicy.balanced_af3()
    ad_jax = AF3Adapter(
        _dummy_loaded(pol_bal), num_msa=4, msa_sampling="fixed", execution_mode="auto", implementation="balanced_jax"
    )
    ad_cuda_fb = AF3Adapter(
        _dummy_loaded(pol_bal, fallback_reason="fast_cuda_dir_not_configured"),
        num_msa=4,
        msa_sampling="fixed",
        execution_mode="auto",
        implementation="balanced_cuda",
    )
    assert ad_jax.implementation == "balanced_jax"
    assert ad_jax.fast_cuda_active is False
    assert ad_cuda_fb.implementation == "balanced_cuda"
    assert ad_cuda_fb.fast_cuda_active is False
    assert ad_cuda_fb.effective_kernel_policy["execution"]["fallback_occurred"] is True
    assert ad_cuda_fb.effective_kernel_policy["execution"]["actual_implementation"] == "balanced_jax"

    # Hard-eval provenance key separates balanced_jax and balanced_cuda
    assert _adapter_provenance_key(ad_jax) != _adapter_provenance_key(ad_cuda_fb)

    # Adapter implementation validator rejects mismatches
    with pytest.raises(HallucinationLabError) as ei_val:
        validate_adapter_implementation(ad_jax, expected_implementation="balanced_cuda", phase="test")
    assert ei_val.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_val.value.diagnostic.field == "adapter.implementation"

    # summarize_fast_cuda_execution truthfully reports init fallback (never pretends sbp_cuda_r10)
    s_fb = runtime.summarize_fast_cuda_execution(ad_cuda_fb)
    assert s_fb is not None
    assert s_fb["requested_implementation"] == "balanced_cuda"
    assert s_fb["actual_implementation"] == "balanced_jax"
    assert s_fb["fallback_occurred"] is True
    assert s_fb["effective_runtime_backend"] == "jax_fallback"

    # Resume compatibility rejects balanced_jax <-> balanced_cuda and active CUDA <-> fallback
    base_compat = {
        "schema_version": SCHEMA_VERSION,
        "package_version": "0.1.0",
        "code_digest": "a" * 64,
        "environment": runtime.collect_required_environment_identity(),
        "config_digest": "b" * 64,
        "problem_digest": "c" * 64,
        "space_digest": "d" * 64,
        "alphabet_digest": "e" * 64,
        "precision_policy_digest": pol_bal.policy_digest,
        "eval_protocol_digest": "f" * 64,
        "schedule_spec_digest": "1" * 64,
        "total_steps": 10,
        "root_seed": 0,
        "eval_seed": 0,
        "model": {
            "backend": "af3",
            "model_name": None,
            "num_msa": 4,
            "msa_sampling": "fixed",
            "msa_selection_digests": {"s0": "9" * 64},
            "precision_tier": "balanced",
            "implementation": "balanced_cuda",
            "execution_mode": "auto",
            "compute_backend": "pr2_m2",
            "model_digest": "2" * 64,
            "weights_digest": "3" * 64,
            "effective_kernel_policy": build_af3_effective_kernel_policy_from_precision(
                pol_bal,
                compute_backend="pr2_m2",
                execution_mode="auto",
                implementation="balanced_cuda",
                fast_cuda_info=build_fast_cuda_policy_info(
                    _fake_bundle(tmp_path), profile=cuda_profile_for_implementation("balanced_cuda")
                ),
            ),
        },
        "extensions": {},
    }

    # 1) Cross-implementation balanced_cuda -> balanced_jax MUST be rejected
    active_jax = dict(base_compat)
    active_jax["model"] = dict(base_compat["model"])
    active_jax["model"]["implementation"] = "balanced_jax"
    active_jax["model"]["effective_kernel_policy"] = ad_jax.effective_kernel_policy
    with pytest.raises(HallucinationLabError) as ei_cross_impl:
        runtime._verify_compatibility_dict(base_compat, active_jax, field_prefix="snapshot.compatibility")
    assert ei_cross_impl.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_cross_impl.value.diagnostic.field == "snapshot.compatibility.model.implementation"

    # 2) Same implementation balanced_cuda, active CUDA -> JAX fallback MUST be rejected via EKP
    active_fb = dict(base_compat)
    active_fb["model"] = dict(base_compat["model"])
    active_fb["model"]["effective_kernel_policy"] = ad_cuda_fb.effective_kernel_policy
    with pytest.raises(HallucinationLabError) as ei_fb_res:
        runtime._verify_compatibility_dict(base_compat, active_fb, field_prefix="snapshot.compatibility")
    assert ei_fb_res.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_fb_res.value.diagnostic.field == "snapshot.compatibility.model.effective_kernel_policy"

    # 3) Same implementation balanced_cuda, FP16_PAIR32 -> FP16_BF16 precision change MUST be rejected via EKP
    active_bf16 = dict(base_compat)
    active_bf16["model"] = dict(base_compat["model"])
    active_bf16["model"]["effective_kernel_policy"] = build_af3_effective_kernel_policy_from_precision(
        pol_bal,
        compute_backend="pr2_m2",
        execution_mode="auto",
        implementation="balanced_cuda",
        fast_cuda_info=build_fast_cuda_policy_info(
            _fake_bundle(tmp_path),
            profile=cuda_profile_for_implementation("balanced_cuda", fwd_precision="FP16_PAIR32"),
        ),
    )
    with pytest.raises(HallucinationLabError) as ei_prec:
        runtime._verify_compatibility_dict(base_compat, active_bf16, field_prefix="snapshot.compatibility")
    assert ei_prec.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_prec.value.diagnostic.field == "snapshot.compatibility.model.effective_kernel_policy"


def test_v6_no_hardcoded_user_home_paths_in_src() -> None:
    src_root = Path(__file__).resolve().parents[2] / "src"
    pat = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+/")
    hits = [
        str(p)
        for p in sorted(src_root.rglob("*.py"))
        if pat.search(p.read_text(encoding="utf-8")) is not None
    ]
    assert hits == []


def test_v6_runtime_fallback_summary_and_cuda_struct_plumbing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ctypes as C
    from hallucination_lab.core import sbp_cuda_fast as scf

    # 1) Runtime per-call fallback on an active balanced_cuda adapter MUST NOT claim balanced_cuda/sbp_cuda_r10
    class _FakeActiveBalancedCudaAdapter:
        implementation = "balanced_cuda"
        def fast_cuda_execution_stats(self) -> dict[str, Any]:
            return {
                "fast_cuda_configured": True,
                "requested_implementation": "balanced_cuda",
                "init_fallback_reason": None,
                "cuda_calls": 3,
                "runtime_jax_fallback_calls": 1,
                "runtime_fallback_counts": {"return_aux_embeddings_unsupported_by_fast_cuda": 1},
                "cuda_prefix_precision": "FP16_PAIR32",
                "cuda_grad_precision": "BF16",
                "cuda_allow_graph": True,
                "cuda_template_gradient": True,
            }

    s_mix = runtime.summarize_fast_cuda_execution(_FakeActiveBalancedCudaAdapter())
    assert s_mix is not None
    assert s_mix["requested_implementation"] == "balanced_cuda"
    assert s_mix["actual_implementation"] == "balanced_jax"
    assert s_mix["fallback_occurred"] is True
    assert s_mix["effective_runtime_backend"] == "mixed_cuda_and_jax_fallback"
    assert s_mix["cuda_prefix_precision"] == "FP16_PAIR32"

    # 2) Verify SbpCudaFastRuntime forwards fwd_precision, grad_precision, allow_cuda_graph, template_gradient to C ABI
    captured: dict[str, Any] = {}

    class _FakeGradLib:
        def sbp_grad_create(self, cfg_p, out_h):
            cfg = cfg_p._obj
            captured["grad_precision"] = int(cfg.precision)
            captured["grad_deterministic"] = int(cfg.deterministic)
            out_h._obj.value = 111
            return 0
        def sbp_grad_probe_readiness(self, h, r_p):
            r = r_p._obj
            r.weights_frozen = 1
            r.nonzero_weight_grad_ptrs = 0
            return 0
        def sbp_grad_destroy(self, h):
            return 0

    class _FakeFwdLib:
        def sbp_trunk_create(self, cfg_p, out_h):
            cfg = cfg_p._obj
            captured["fwd_precision"] = int(cfg.precision)
            out_h._obj.value = 222
            return 0
        def sbp_trunk_set_carrier(self, h, c_p):
            return 0
        def sbp_trunk_run(self, h, s_p, opts_p, outs_p, st_p):
            captured["allow_cuda_graph"] = int(opts_p._obj.allow_cuda_graph)
            st_p._obj.passes_run = int(opts_p._obj.recycles) + 1
            return 0
        def sbp_trunk_last_device_view(self, h, dv_p):
            dv_p._obj.pair_dtype = int(scf.PairDtype.F32)
            return 0
        def sbp_trunk_destroy(self, h):
            return 0

    monkeypatch.setattr(scf, "_preload_cuda13_runtime", lambda d: None)
    monkeypatch.setattr(scf, "_bind_grad_lib", lambda p: _FakeGradLib())
    monkeypatch.setattr(scf, "_bind_fwd_lib", lambda p: _FakeFwdLib())

    rt = scf.SbpCudaFastRuntime(
        _fake_bundle(tmp_path),
        fwd_precision=scf.FwdPrecision.FP16_PAIR32,
        grad_precision=scf.GradPrecision.BF16,
        allow_cuda_graph=True,
        template_gradient=True,
        deterministic=True,
    )
    try:
        assert captured["grad_precision"] == int(scf.GradPrecision.BF16)
        assert captured["grad_deterministic"] == 1
        hyb = scf._SoftHybridSpec(
            tokens=2,
            msa_rows=1,
            design_mask=np.array([1, 0], dtype=np.int32),
            design_tokens=np.array([0], dtype=np.int32),
            tf63=np.zeros((2, 63), dtype=np.float32),
            msa_feat=np.zeros((1, 2, 34), dtype=np.float32),
            msa_mask=np.ones((1, 2), dtype=np.float32),
            msa_soft_mask=np.zeros((1, 2), dtype=np.float32),
            msa_query_grad=True,
            all_active_query=True,
            row0_only_query=True,
            aatype_f32=np.zeros((2, 31), dtype=np.float32),
            profile_f32=np.zeros((2, 31), dtype=np.float32),
        )
        soft_c = rt._build_soft_struct(hyb)
        assert int(soft_c.template_gradient) == 1
        class _DummyCarrier:
            tokens = 2
            msa_rows = 1
            def to_c_carrier(self, validate_gather_bounds=True):
                return scf._CCarrier(), []
        rt._run_prefix_recycles(_DummyCarrier(), hyb, recycles=2, rng_seed_u64=7, want_host_copy=False)
        assert captured["fwd_precision"] == int(scf.FwdPrecision.FP16_PAIR32)
        assert captured["allow_cuda_graph"] == 1
    finally:
        rt.close()


def test_v6_fast_tg1_default_ekp_rejection_and_template_backward_stats(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from hallucination_lab.core import sbp_cuda_fast as scf

    # 1) Fast EKP with default profile records cuda_template_gradient=True & cuda_allow_graph=True
    pol_fast = PrecisionPolicy.fast_af3()
    b = _fake_bundle(tmp_path)
    prof_fast = cuda_profile_for_implementation("fast")
    ekp_fast_tg1 = build_af3_effective_kernel_policy_from_precision(
        pol_fast,
        compute_backend="pr2_m2",
        execution_mode="auto",
        implementation="fast",
        fast_cuda_info=build_fast_cuda_policy_info(b, profile=prof_fast),
    )
    assert ekp_fast_tg1["compute_backend"]["cuda_prefix_precision"] == "FAST_FP8"
    assert ekp_fast_tg1["compute_backend"]["cuda_allow_graph"] is True
    assert ekp_fast_tg1["compute_backend"]["cuda_template_gradient"] is True

    # Legacy Fast (tg=0) EKP snapshot MUST be rejected on resume under new Fast (tg=1)
    ekp_fast_legacy_tg0 = build_af3_effective_kernel_policy_from_precision(
        pol_fast,
        compute_backend="pr2_m2",
        execution_mode="auto",
        implementation="fast",
        fast_cuda_info=build_fast_cuda_policy_info(
            b,
            profile=cuda_profile_for_implementation("fast", allow_cuda_graph=False, template_gradient=False),
        ),
    )
    saved_fast_tg0 = {
        "schema_version": runtime.SCHEMA_VERSION,
        "package_version": "0.1.0",
        "code_digest": "a" * 64,
        "environment": runtime.collect_required_environment_identity(),
        "config_digest": "b" * 64,
        "problem_digest": "c" * 64,
        "space_digest": "d" * 64,
        "alphabet_digest": "e" * 64,
        "precision_policy_digest": pol_fast.policy_digest,
        "eval_protocol_digest": "f" * 64,
        "schedule_spec_digest": "1" * 64,
        "total_steps": 10,
        "root_seed": 0,
        "eval_seed": 0,
        "model": {
            "backend": "af3",
            "model_name": None,
            "num_msa": 4,
            "msa_sampling": "fixed",
            "msa_selection_digests": {"s0": "9" * 64},
            "precision_tier": "fast",
            "implementation": "fast",
            "execution_mode": "auto",
            "compute_backend": "pr2_m2",
            "model_digest": "2" * 64,
            "weights_digest": "3" * 64,
            "effective_kernel_policy": ekp_fast_legacy_tg0,
        },
        "extensions": {},
    }
    active_fast_tg1 = dict(saved_fast_tg0)
    active_fast_tg1["model"] = dict(saved_fast_tg0["model"], effective_kernel_policy=ekp_fast_tg1)
    with pytest.raises(HallucinationLabError) as ei_tg0:
        runtime._verify_compatibility_dict(
            saved_fast_tg0, active_fast_tg1, field_prefix="snapshot.compatibility"
        )
    assert ei_tg0.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_tg0.value.diagnostic.field == "snapshot.compatibility.model.effective_kernel_policy"

    # Legacy c7029-style Fast EKP (without cuda_template_gradient/cuda_allow_graph keys) MUST also be rejected
    ekp_fast_c7029 = build_af3_effective_kernel_policy_from_precision(
        pol_fast,
        compute_backend="pr2_m2",
        execution_mode="auto",
        implementation="fast",
        fast_cuda_info=build_fast_cuda_policy_info(b, profile=None),
    )
    saved_fast_c7029 = dict(saved_fast_tg0)
    saved_fast_c7029["model"] = dict(saved_fast_tg0["model"], effective_kernel_policy=ekp_fast_c7029)
    with pytest.raises(HallucinationLabError) as ei_c7029:
        runtime._verify_compatibility_dict(
            saved_fast_c7029, active_fast_tg1, field_prefix="snapshot.compatibility"
        )
    assert ei_c7029.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_c7029.value.diagnostic.field == "snapshot.compatibility.model.effective_kernel_policy"

    # 2) Verify SbpCudaFastRuntime records _CGradStats.template_backward_ran & surfaces in summarize_fast_cuda_execution
    class _FakeGradLibStats:
        def sbp_grad_create(self, cfg_p, out_h):
            out_h._obj.value = 333
            return 0
        def sbp_grad_probe_readiness(self, h, r_p):
            r = r_p._obj
            r.weights_frozen = 1
            r.nonzero_weight_grad_ptrs = 0
            r.saved_forward_valid = 1
            r.saved_generation = 7
            return 0
        def sbp_grad_backward(self, h, dl_p, ms, opts_p, out_p, st_p):
            st_p._obj.template_backward_ran = 1
            return 0
        def sbp_grad_destroy(self, h):
            return 0

    monkeypatch.setattr(scf, "_preload_cuda13_runtime", lambda d: None)
    monkeypatch.setattr(scf, "_bind_grad_lib", lambda p: _FakeGradLibStats())
    rt = scf.SbpCudaFastRuntime(b)  # defaults: template_gradient=True, allow_cuda_graph=True
    try:
        assert rt.template_gradient is True
        assert rt.allow_cuda_graph is True
        hyb = scf._SoftHybridSpec(
            tokens=2, msa_rows=1,
            design_mask=np.array([1, 0], dtype=np.int32),
            design_tokens=np.array([0], dtype=np.int32),
            tf63=np.zeros((2, 63), dtype=np.float32),
            msa_feat=np.zeros((1, 2, 34), dtype=np.float32),
            msa_mask=np.ones((1, 2), dtype=np.float32),
            msa_soft_mask=np.zeros((1, 2), dtype=np.float32),
            msa_query_grad=True, all_active_query=True, row0_only_query=True,
            aatype_f32=np.zeros((2, 31), dtype=np.float32),
            profile_f32=np.zeros((2, 31), dtype=np.float32),
        )
        assert int(rt._build_soft_struct(hyb).template_gradient) == 1
        dl = np.ones((2, 2, 64), dtype=np.float32)
        rt.backward_three_channel(dl, carrier=object(), hyb=hyb, saved_generation=7, prev_host_fallback=None)  # type: ignore[arg-type]
        assert rt._backward_calls == 1
        assert rt._template_backward_ran_calls == 1

        class _FakeAd:
            implementation = "fast"
            def fast_cuda_execution_stats(self):
                return {
                    "fast_cuda_configured": True,
                    "requested_implementation": "fast",
                    "init_fallback_reason": None,
                    "cuda_calls": 1,
                    "runtime_jax_fallback_calls": 0,
                    "runtime_fallback_counts": {},
                    "cuda_backward_calls": rt._backward_calls,
                    "cuda_template_backward_ran_calls": rt._template_backward_ran_calls,
                    "cuda_prefix_precision": "FAST_FP8",
                    "cuda_grad_precision": "BF16",
                    "cuda_allow_graph": True,
                    "cuda_template_gradient": True,
                }

        s = runtime.summarize_fast_cuda_execution(_FakeAd())
        assert s is not None
        assert s["cuda_backward_calls"] == 1
        assert s["cuda_template_backward_ran_calls"] == 1
        assert s["cuda_template_gradient"] is True
        assert s["actual_implementation"] == "fast"
        assert s["fallback_occurred"] is False
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# Code-review closure tests (Fixes 1-6)
# ---------------------------------------------------------------------------

def _make_v6_prepared(
    *,
    policy: PrecisionPolicy,
    seq_lens: tuple[int, ...] = (6,),
    token_bucket: int = 16,
    msa_crop_size: int = 16,
):
    from hallucination_lab.core.inputs import prepare_problem

    states = []
    for idx, slen in enumerate(seq_lens):
        seq = ("ACDEFGHIKLMNPQRSTVWY" * 2)[:slen]
        states.append({
            "state_id": f"s{idx}",
            "token_buckets": [token_bucket],
            "msa_crop_size": msa_crop_size,
            "feature_seed": 11 + idx,
            "chains": [
                {
                    "kind": "protein",
                    "chain_id": "A",
                    "business_entity_id": f"ent_{idx}",
                    "copy_index": 1,
                    "sequence": seq,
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
    doc = {
        "version": SCHEMA_VERSION,
        "model": {"backend": "af3", "num_msa": msa_crop_size},
        "precision": {"tier": policy.tier},
        "run": {"root_seed": 0},
        "loss": {"id": "demo.loss", "version": "1.0.0"},
        "optimizer": {"id": "hallucination_lab.sgd", "version": "1.0.0"},
        "schedule": {"kind": "constant", "total_steps": 2},
        "problem": {"design_vars": {"v0": 2}, "states": states},
    }
    res = cfg_mod.resolve_config(config=doc)
    prob_spec, _, _ = api._build_problem_input_spec(res.effective, precision_policy=policy)
    sched, _ = api._build_schedule(res.effective, precision_policy=policy)
    return prepare_problem(prob_spec), doc, sched


def _make_disto(logits, *, topology_digest: str, atom_map_digest: str, identity_digest: str):
    import jax
    import jax.numpy as jnp
    from hallucination_lab.contracts import DistogramOutput

    nt = int(logits.shape[0])
    probs = jax.nn.softmax(logits, axis=-1)
    edges = jnp.linspace(2.3125, 21.6875, 63, dtype=logits.dtype)
    return DistogramOutput(
        logits=logits,
        probs=probs,
        bin_edges=edges,
        contact_probs=jnp.sum(probs[..., :18], axis=-1),
        pair_valid_mask=jnp.ones((nt, nt), dtype=jnp.bool_),
        topology_digest=topology_digest,
        atom_map_digest=atom_map_digest,
        identity_digest=identity_digest,
    )


def _make_state_fwd_out(
    *,
    state_id: str,
    logits: Any,
    topology_digest: str,
    atom_map_digest: str,
    identity_digest: str,
    precision_policy_digest: str,
    recycles: int = 0,
    recycle_grad_mode: str = "last_only",
) -> Any:
    import jax.numpy as jnp
    from hallucination_lab.contracts import DiffDeclaration, StateForwardOutput

    d = _make_disto(
        logits,
        topology_digest=topology_digest,
        atom_map_digest=atom_map_digest,
        identity_digest=identity_digest,
    )
    return StateForwardOutput(
        state_id=state_id,
        distogram=d,
        recycle_count=int(recycles),
        recycle_grad_mode=recycle_grad_mode,
        model_digest="m" * 64,
        weights_digest="w" * 64,
        topology_digest=topology_digest,
        atom_map_digest=atom_map_digest,
        identity_digest=identity_digest,
        precision_policy_digest=precision_policy_digest,
        finite_ok=jnp.asarray(True),
        aux_outputs={},
        diff_declaration=DiffDeclaration(diff_kind="analytic"),
    )


def test_v6_fix1_compile_key_layout_diff_lengths_and_aux_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unified 20-element compile key and distinct head_key on same-bucket diff lengths & aux toggle."""
    import jax
    import jax.numpy as jnp
    from hallucination_lab.core import af3_adapter as ad_mod
    from hallucination_lab.core.features import FeatureStrategy
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.core.representation import SequenceRepresentation

    pol = PrecisionPolicy.balanced_af3()
    prepared, _, sched = _make_v6_prepared(policy=pol, seq_lens=(5, 9), token_bucket=16, msa_crop_size=16)
    ad = AF3Adapter(_dummy_loaded(pol), implementation="balanced_jax", execution_mode="auto", num_msa=16)

    rep = SequenceRepresentation(prepared.design_space)
    binder = MultistateBinder()
    fs = FeatureStrategy(accelerate_ref_conformers=True)
    sched_st = sched.state_at(0)
    rk = jax.random.PRNGKey(0)
    hd = rep.project_hard(
        prepared.init_vars, prepared.design_space, prepared.state_statics,
        prepared.topology_maps, sched_st, rk, "rep_fixed",
    )
    seq_rep = rep.apply(prepared.init_vars, sched_st, hd, rk)

    state_pack = {}
    for sid in ("s0", "s1"):
        st = prepared.state_statics[sid]
        tp = prepared.topology_maps[sid]
        masks_s = prepared.static_masks[sid]
        ident = fs.build_model_identity(st, tp, hd)
        amap = fs.prepare_atom_map(st, tp, hd, sched_st.atomic_feature_mode, cache={})
        bind = binder.bind_state_seq(seq_rep, st, tp, masks_s)
        feats = fs.assemble_step_features(
            st, tp, masks_s, amap, ident, bind,
            prepared.design_space.aa_alphabet, sched_st.atomic_feature_mode, sched_st.rep_params,
        )
        state_pack[sid] = (feats, amap, ident)

    f5, am5, id5 = state_pack["s0"]
    f9, am9, id9 = state_pack["s1"]
    assert f5.token_bucket == f9.token_bucket == 16
    assert f5.num_tokens == 5 and f9.num_tokens == 9

    k5_noaux = ad._compile_key(f5, am5, 0, "last_only", False)
    k9_noaux = ad._compile_key(f9, am9, 0, "last_only", False)
    k5_aux = ad._compile_key(f5, am5, 0, "last_only", True)
    k5_pre = ad._build_compile_key(
        token_bucket=f5.token_bucket,
        atom_bucket=am5.atom_bucket,
        msa_bucket=int(f5.msa_static_rows.shape[0]),
        num_tpl=int(f5.templates.aatype.shape[0]),
        num_tokens=int(f5.num_tokens),
        recycles=0,
        recycle_grad_mode="last_only",
        msa_query_grad=bool(f5.msa_query_grad),
        return_aux_embeddings=False,
    )
    assert len(k5_noaux) == 20
    assert k5_noaux == k5_pre
    assert k5_noaux[10] == 5 and k9_noaux[10] == 9
    assert k5_noaux[18] is False and k5_aux[18] is True
    assert k5_noaux[19] == "balanced_jax"

    import haiku as hk
    from hallucination_lab.core.pytree import ForwardOutputNonDiff, ForwardOutputNumeric

    class _StubInit:
        def __init__(self, *a, **kw): pass
        def __call__(self, diff, aux, atoms, identity):
            tb = diff.aatype_feat.shape[0]
            return jnp.zeros((tb, 8), dtype=jnp.float32), hk.next_rng_key()

    class _StubRecycle:
        def __init__(self, *a, **kw): pass
        def __call__(self, prev_pair, prev_single, msa_q_in, tf_in, aux, atoms, identity, subkey):
            return prev_pair.astype(jnp.float32), prev_single.astype(jnp.float32)

    class _StubHead:
        def __init__(self, disto_cfg, global_cfg, *, num_tokens, output_dtype, return_aux_embeddings, name=None):
            self.nt = int(num_tokens)
            self.aux = bool(return_aux_embeddings)
            self.out_dt = output_dtype
        def __call__(self, emb_pair, emb_single, aux, atoms, identity):
            t = self.nt
            logits = jnp.zeros((t, t, 64), dtype=self.out_dt)
            probs = jnp.full((t, t, 64), 1.0 / 64.0, dtype=self.out_dt)
            contact = jnp.full((t, t), 18.0 / 64.0, dtype=self.out_dt)
            edges = jnp.linspace(2.0, 22.0, 64, dtype=jnp.float32)
            aux_diff = (
                (emb_pair[:t, :t, :].astype(self.out_dt), emb_single[:t, :].astype(self.out_dt))
                if self.aux
                else ()
            )
            return (
                ForwardOutputNumeric(logits=logits, probs=probs, contact_probs=contact, aux_diff=aux_diff),
                ForwardOutputNonDiff(
                    bin_edges=edges,
                    pair_valid_mask=jnp.ones((t, t), dtype=jnp.bool_),
                    finite_ok=jnp.asarray(True),
                ),
            )

    monkeypatch.setattr(ad_mod, "_AF3InitModule", _StubInit)
    monkeypatch.setattr(ad_mod, "_AF3OneRecycleModule", _StubRecycle)
    monkeypatch.setattr(ad_mod, "_AF3HeadModule", _StubHead)
    monkeypatch.setattr(ad_mod, "ensure_jax_params", lambda lp: {})

    out5 = ad.forward(f5, am5, id5, 0, rk, recycle_grad_mode="last_only", return_aux_embeddings=False)
    out9 = ad.forward(f9, am9, id9, 0, rk, recycle_grad_mode="last_only", return_aux_embeddings=False)
    out5_aux = ad.forward(f5, am5, id5, 0, rk, recycle_grad_mode="last_only", return_aux_embeddings=True)

    assert out5.distogram.logits.shape == (5, 5, 64)
    assert "single" not in out5.aux_outputs
    assert out9.distogram.logits.shape == (9, 9, 64)
    assert "single" not in out9.aux_outputs
    assert out5_aux.distogram.logits.shape == (5, 5, 64)
    assert out5_aux.aux_outputs["single"].shape[0] == 5
    assert out5_aux.aux_outputs["pair"].shape[:2] == (5, 5)
    assert len(ad._stage_head_fns) == 3


def test_v6_fix2_run_in_memory_rejects_cross_implementation_resume() -> None:
    """Verify run_in_memory rejects resuming Balanced JAX LoopState under Balanced CUDA (and CUDA active vs fallback)."""
    import jax.numpy as jnp
    from hallucination_lab.contracts import DiffDeclaration, LossMetadata, LossOutput, StateForwardOutput
    from hallucination_lab.core.optimizer import SGDOptimizer

    class _FakeImplAdapter:
        def __init__(self, impl: str, *, cuda_active: bool = False):
            self.precision_policy = PrecisionPolicy.balanced_af3()
            self.precision_tier = "balanced"
            self.implementation = impl
            self.execution_mode = "auto"
            self.compute_backend = "pr2_m2"
            self.num_msa = 16
            self.msa_sampling = "af3"
            self.fast_cuda_active = cuda_active
            self.weights_digest = "w" * 64
            self.model_digest = "m" * 64
            if cuda_active:
                self._fast_cuda_runtime = SimpleNamespace(
                    fwd_precision=FwdPrecision.FP16_BF16,
                    grad_precision=GradPrecision.TF32,
                    allow_cuda_graph=True,
                    template_gradient=True,
                )

        def forward(self, feats_s, atom_map_s, identity_s, recycles, rng_key, *, recycle_grad_mode="last_only", return_aux_embeddings=False):
            nt = feats_s.num_tokens
            w = jnp.sum(feats_s.aatype_feat[:nt, :20], axis=-1, keepdims=True)
            logits = jnp.broadcast_to((w[:, None, :] + w[None, :, :]).astype(jnp.float32), (nt, nt, 64))
            return _make_state_fwd_out(
                state_id=feats_s.state_id,
                logits=logits,
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
            )

        def _pack_aux_cached_from_static(self, static_s, topo_s, **kwargs):
            return {"state_id": static_s.state_id, "num_tokens": int(topo_s.num_tokens)}

        def _pack_atom_cached(self, atom_map_s, **kwargs):
            return {"atom_bucket": int(atom_map_s.atom_bucket)}

        def _pack_identity_cached(self, identity_s, **kwargs):
            return {"asym": jnp.asarray(identity_s.asym_id, dtype=jnp.int32)}

        def _forward_prepacked_diff(
            self,
            *,
            diff,
            aux,
            atoms,
            identity,
            static_s,
            topo_s,
            atom_map_s,
            identity_s,
            msa_query_grad,
            feats_diff_declaration,
            recycles,
            rng_key,
            recycle_grad_mode="last_only",
            return_aux_embeddings=False,
            detached_prefix_in=None,
            detached_prefix_out=None,
        ):
            from hallucination_lab.core.pytree import pack_forward_output
            nt = int(topo_s.num_tokens)
            w = jnp.sum(diff.aatype_feat[:nt, :20], axis=-1, keepdims=True)
            logits = jnp.broadcast_to((w[:, None, :] + w[None, :, :]).astype(jnp.float32), (nt, nt, 64))
            return pack_forward_output(
                _make_state_fwd_out(
                    state_id=topo_s.state_id,
                    logits=logits,
                    topology_digest=topo_s.topology_digest,
                    atom_map_digest=atom_map_s.atom_map_digest,
                    identity_digest=identity_s.identity_digest,
                    precision_policy_digest=self.precision_policy.policy_digest,
                    recycles=recycles,
                    recycle_grad_mode=recycle_grad_mode,
                )
            )

    class _SimpleLoss:
        metadata = LossMetadata(
            loss_id="test.v6.inmem",
            loss_version="1.0.0",
            params={},
            term_descriptions={"t0": "t0"},
            comparability_scope="test.v6.inmem",
            direction="minimize",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
        def compute(self, loss_input):
            s0 = next(iter(loss_input.states.values()))
            val = jnp.mean(s0.distogram.logits ** 2).astype(jnp.float32)
            return LossOutput(total_loss=val, terms={"t0": val}, metadata=self.metadata)

    prepared, _, sched = _make_v6_prepared(policy=PrecisionPolicy.balanced_af3(), seq_lens=(6,), token_bucket=16, msa_crop_size=16)
    opt = SGDOptimizer(learning_rate=0.1)
    loss_fn = _SimpleLoss()

    class _StopAfterStep1:
        def on_commit(self, *a, **kw): pass
        def on_step(self, *a, **kw): pass
        def on_checkpoint(self, *a, **kw): pass
        def poll_control(self, loop_state):
            return "stop" if loop_state.step_index >= 1 else "continue"

    ad_jax = _FakeImplAdapter("balanced_jax", cuda_active=False)
    ad_cuda = _FakeImplAdapter("balanced_cuda", cuda_active=True)
    ad_cuda_fb = _FakeImplAdapter("balanced_cuda", cuda_active=False)

    res1 = api.run_in_memory(
        problem=prepared,
        schedule=sched,
        opt_loss_fn=loss_fn,
        eval_loss_fn=loss_fn,
        optimizer=opt,
        adapter=ad_jax,
        config=cfg_mod.RunConfig(implementation="balanced_jax", num_msa=16),
        hooks=_StopAfterStep1(),
    )
    assert res1.engine_result.final_loop_state.step_index == 1
    assert res1.engine_result.final_loop_state.adapter_identity_digest

    res_same = api.run_in_memory(
        problem=prepared,
        schedule=sched,
        opt_loss_fn=loss_fn,
        eval_loss_fn=loss_fn,
        optimizer=opt,
        adapter=ad_jax,
        config=cfg_mod.RunConfig(implementation="balanced_jax", num_msa=16),
        initial_loop_state=res1.engine_result.final_loop_state,
        parent_history=res1.commit_history,
    )
    assert res_same.engine_result.final_loop_state.step_index == 2

    with pytest.raises(HallucinationLabError) as ei_cross:
        api.run_in_memory(
            problem=prepared,
            schedule=sched,
            opt_loss_fn=loss_fn,
            eval_loss_fn=loss_fn,
            optimizer=opt,
            adapter=ad_cuda,
            config=cfg_mod.RunConfig(implementation="balanced_cuda", num_msa=16),
            initial_loop_state=res1.engine_result.final_loop_state,
            parent_history=res1.commit_history,
        )
    assert ei_cross.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_cross.value.diagnostic.field == "initial_loop_state.adapter_identity_digest"

    res_cuda1 = api.run_in_memory(
        problem=prepared,
        schedule=sched,
        opt_loss_fn=loss_fn,
        eval_loss_fn=loss_fn,
        optimizer=opt,
        adapter=ad_cuda,
        config=cfg_mod.RunConfig(implementation="balanced_cuda", num_msa=16),
        hooks=_StopAfterStep1(),
    )
    with pytest.raises(HallucinationLabError) as ei_fb:
        api.run_in_memory(
            problem=prepared,
            schedule=sched,
            opt_loss_fn=loss_fn,
            eval_loss_fn=loss_fn,
            optimizer=opt,
            adapter=ad_cuda_fb,
            config=cfg_mod.RunConfig(implementation="balanced_cuda", num_msa=16),
            initial_loop_state=res_cuda1.engine_result.final_loop_state,
            parent_history=res_cuda1.commit_history,
        )
    assert ei_fb.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_fb.value.diagnostic.field == "initial_loop_state.adapter_identity_digest"


def test_v6_fix3_model_name_bundle_selection_and_no_stale_bundle_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify CUDA bundle resolution honors model_name, repeats exact errors, and sees in-place file mutations."""
    import hashlib
    import json
    from hallucination_lab.core import af3_adapter as ad_mod
    from hallucination_lab.core import sbp_cuda_fast as scf

    cuda_dir = tmp_path / "cuda"
    wdir = cuda_dir / "weights"
    wdir.mkdir(parents=True)
    (cuda_dir / "libsbp_af3_grad_r10.so").write_bytes(b"grad-so")
    (cuda_dir / "libsbp_af3_trunk_r10.so").write_bytes(b"fwd-so")
    monkeypatch.setattr(scf, "_probe_grad_lib_ready", lambda d: (True, None))

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    af3_bytes = b"af3-official-weights-v1"
    other_bytes = b"other-weights-v1"
    (model_dir / "af3.bin").write_bytes(af3_bytes)
    (model_dir / "other.bin").write_bytes(other_bytes)

    b1, r1 = scf.try_resolve_verified_bundle(model_dir, model_name="af3", fast_cuda_dir=cuda_dir)
    b2, r2 = scf.try_resolve_verified_bundle(model_dir, model_name="af3", fast_cuda_dir=cuda_dir)
    assert b1 is None and r1 == "bundle_receipt_files_missing"
    assert b2 is None and r2 == "bundle_receipt_files_missing"

    shard_bytes = b"shard-001-bytes"
    (wdir / "weights-001.bin").write_bytes(shard_bytes)
    manifest_obj = {"tensors": {"t0": {"file": "weights-001.bin"}}}
    (wdir / "manifest.json").write_text(json.dumps(manifest_obj), encoding="utf-8")
    manifest_sha = hashlib.sha256((wdir / "manifest.json").read_bytes()).hexdigest()
    af3_sha = hashlib.sha256(af3_bytes).hexdigest()
    shard_sha = hashlib.sha256(shard_bytes).hexdigest()
    (wdir / "receipt.json").write_text(json.dumps({"manifest_sha256": manifest_sha, "sha256": af3_sha}), encoding="utf-8")
    (wdir / "weight_verification.json").write_text(
        json.dumps({"manifest_sha256": manifest_sha, "checkpoint_sha256": af3_sha, "shards": {"weights-001.bin": shard_sha}}),
        encoding="utf-8",
    )

    b_ok, r_ok = scf.try_resolve_verified_bundle(model_dir, model_name="af3", fast_cuda_dir=cuda_dir)
    assert b_ok is not None and r_ok is None
    assert b_ok.checkpoint_sha256 == af3_sha

    b_other, r_other = scf.try_resolve_verified_bundle(model_dir, model_name="other", fast_cuda_dir=cuda_dir)
    assert b_other is None and r_other == "weights_sha256_mismatch_with_cuda_bundle"

    b_miss, r_miss = scf.try_resolve_verified_bundle(model_dir, model_name="missing", fast_cuda_dir=cuda_dir)
    assert b_miss is None and r_miss == "model_name_not_found"
    with pytest.raises(FileNotFoundError):
        ad_mod.load_af3_distogram_params(
            model_dir, PrecisionPolicy.balanced_af3(), model_name="missing", implementation="balanced_cuda", fast_cuda_dir=cuda_dir
        )

    b_amb, r_amb = scf.try_resolve_verified_bundle(model_dir, model_name=None, fast_cuda_dir=cuda_dir)
    assert b_amb is None and r_amb == "model_selection_ambiguous"

    (model_dir / "af3.bin").write_bytes(b"af3-official-weights-MUTATED-bytes")
    b_mut, r_mut = scf.try_resolve_verified_bundle(model_dir, model_name="af3", fast_cuda_dir=cuda_dir)
    assert b_mut is None and r_mut == "weights_sha256_mismatch_with_cuda_bundle"


def test_v6_fix4_unified_config_conflicts_and_same_tier_preservation() -> None:
    """Verify RunConfig/Mapping/TOML/AF3Adapter conflict rules and same-tier precision override preservation."""
    rc_bc = cfg_mod.RunConfig(implementation="balanced_cuda")
    eff_same, _ = cfg_mod.resolve_run_config(
        rc_bc,
        overrides={"precision_policy": PrecisionPolicy.balanced_af3(use_glu_kernel=False)},
    )
    assert eff_same.implementation == "balanced_cuda"
    assert eff_same.precision_policy.use_glu_kernel is False
    assert eff_same.compute_backend == "pr2_m2"

    with pytest.raises(HallucinationLabError) as ei_rc_x:
        cfg_mod.resolve_run_config(rc_bc, overrides={"precision_policy": PrecisionPolicy.fast_af3()})
    assert ei_rc_x.value.diagnostic.code == ErrorCode.CONFIG

    with pytest.raises(HallucinationLabError) as ei_map_x:
        cfg_mod.resolve_run_config(
            {"implementation": "balanced_cuda"},
            overrides={"precision_policy": PrecisionPolicy.fast_af3()},
        )
    assert ei_map_x.value.diagnostic.code == ErrorCode.CONFIG

    # Restored 0c8 legacy backend-only RunConfig & resolve_run_config compatibility
    for leg_cb in ("native", "pr2_m1", "pr2_m2"):
        rc_leg = cfg_mod.RunConfig(compute_backend=leg_cb)
        assert rc_leg.precision_tier == "native"
        assert rc_leg.implementation == "native"
        assert rc_leg.compute_backend == leg_cb
        assert rc_leg.cuda_grad_precision is None
    eff_leg, _ = cfg_mod.resolve_run_config(cfg_mod.RunConfig(compute_backend="pr2_m1"), overrides={"root_seed": 7})
    assert eff_leg.precision_tier == "native"
    assert eff_leg.implementation == "native"
    assert eff_leg.compute_backend == "pr2_m1"
    assert cfg_mod.RunConfig(implementation="balanced_jax", compute_backend="pr2_m1").compute_backend == "pr2_m1"

    with pytest.raises(HallucinationLabError):
        cfg_mod.RunConfig(implementation="native", compute_backend="pr2_m2")
    with pytest.raises(HallucinationLabError):
        cfg_mod.RunConfig(precision_policy=PrecisionPolicy.native_af3(), compute_backend="pr2_m2")
    with pytest.raises(ValueError, match="Explicit precision_tier"):
        AF3Adapter(_dummy_loaded(PrecisionPolicy.native_af3()), implementation="native", compute_backend="pr2_m2")
    assert AF3Adapter(_dummy_loaded(PrecisionPolicy.native_af3()), compute_backend="pr2_m1").compute_backend == "pr2_m1"

    with pytest.raises(ValueError, match="requires compute_backend"):
        resolve_execution_plan(precision_tier="fast", execution_mode="auto", explicit_compute_backend="pr2_m1")
    with pytest.raises(HallucinationLabError):
        cfg_mod.RunConfig(implementation="fast", compute_backend="pr2_m1")
    with pytest.raises(ValueError, match="requires compute_backend"):
        AF3Adapter(_dummy_loaded(PrecisionPolicy.fast_af3()), implementation="fast", compute_backend="pr2_m1")


def test_v6_fix5_disable_cuda_reason_runtime_fallback_sync_and_score_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify HALLUCINATION_LAB_DISABLE_CUDA reason, provenance.model sync, abnormal/0-step terminal, and score/score_candidate execution summary."""
    import json
    import jax.numpy as jnp
    from hallucination_lab.contracts import (
        DiffDeclaration,
        ExtensionBindings,
        LossMetadata,
        LossOutput,
        StateForwardOutput,
    )
    from hallucination_lab.core import sbp_cuda_fast as scf

    monkeypatch.delenv(scf.FAST_CUDA_DISABLE_ENV, raising=False)
    monkeypatch.setenv(CUDA_DISABLE_ENV, "1")
    b_dis, r_dis = scf.try_resolve_verified_bundle(tmp_path / "af3.bin", fast_cuda_dir=tmp_path)
    assert b_dis is None and r_dis == "fast_cuda_disabled_by_env"
    monkeypatch.delenv(CUDA_DISABLE_ENV, raising=False)

    ekp_orig = {"compute_backend": {"fast_cuda_active": True}, "execution": {"actual_implementation": "balanced_cuda"}}
    prov_init = {
        "model": {
            "precision_tier": "balanced",
            "requested_implementation": "balanced_cuda",
            "actual_implementation": "balanced_cuda",
            "requested_backend": "sbp_cuda_r10",
            "actual_backend": "sbp_cuda_r10",
            "fallback_occurred": False,
            "fallback_reason": None,
            "effective_kernel_policy": ekp_orig,
        },
        "resource_metrics": {},
        "evidence_gaps": {},
    }
    fce_fb = {
        "fast_cuda_configured": True,
        "requested_implementation": "balanced_cuda",
        "actual_implementation": "balanced_jax",
        "fallback_occurred": True,
        "init_fallback_reason": None,
        "effective_runtime_backend": "mixed_cuda_and_jax_fallback",
        "cuda_calls": 3,
        "runtime_jax_fallback_calls": 1,
        "runtime_fallback_reasons": ["fixed_msa_full_recycles_fallback"],
        "runtime_fallback_counts": {"fixed_msa_full_recycles_fallback": 1},
    }
    final_p = runtime._finalize_provenance_metrics(prov_init, elapsed_seconds=1.5, fast_cuda_execution=fce_fb)
    assert final_p["model"]["actual_implementation"] == "balanced_jax"
    assert final_p["model"]["actual_backend"] == "mixed_cuda_and_jax_fallback"
    assert final_p["model"]["fallback_occurred"] is True
    assert final_p["model"]["fallback_reason"] == "fixed_msa_full_recycles_fallback"
    assert final_p["model"]["effective_kernel_policy"] == ekp_orig

    class _ScoreAdapter:
        def __init__(self, pol, impl, *, rt_fb: bool = False, init_fb: str | None = None):
            self.precision_policy = pol
            self.precision_tier = pol.tier
            self.implementation = impl
            self.execution_mode = "auto"
            self.compute_backend = "native" if impl == "native" else "pr2_m2"
            self.num_msa = 16
            self.msa_sampling = "af3"
            self.model_digest = "m" * 64
            self.weights_digest = "w" * 64
            self._rt_fb = rt_fb
            self._init_fb = init_fb
            self._cuda_calls = 0
            self._fb_calls = 0

        def forward(self, feats_s, atom_map_s, identity_s, recycles, rng_key, *, recycle_grad_mode="last_only", return_aux_embeddings=False):
            if self.implementation == "balanced_cuda":
                if self._rt_fb or self._init_fb is not None:
                    self._fb_calls += 1
                else:
                    self._cuda_calls += 1
            nt = feats_s.num_tokens
            return _make_state_fwd_out(
                state_id=feats_s.state_id,
                logits=jnp.zeros((nt, nt, 64), dtype=jnp.float32),
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
            )

        def fast_cuda_execution_stats(self):
            if self.implementation not in CUDA_IMPLEMENTATIONS:
                return {"fast_cuda_configured": False, "requested_implementation": self.implementation, "cuda_calls": 0, "runtime_jax_fallback_calls": 0, "runtime_fallback_counts": {}}
            return {
                "fast_cuda_configured": (self._init_fb is None),
                "requested_implementation": self.implementation,
                "init_fallback_reason": self._init_fb,
                "cuda_calls": self._cuda_calls,
                "runtime_jax_fallback_calls": self._fb_calls,
                "runtime_fallback_counts": ({"eval_full_recycles_fallback": self._fb_calls} if self._fb_calls else {}),
            }

        def _pack_aux_cached_from_static(self, static_s, topo_s, **kwargs):
            return {"state_id": static_s.state_id, "num_tokens": int(topo_s.num_tokens)}

        def _pack_atom_cached(self, atom_map_s, **kwargs):
            return {"atom_bucket": int(atom_map_s.atom_bucket)}

        def _pack_identity_cached(self, identity_s, **kwargs):
            return {"asym": jnp.asarray(identity_s.asym_id, dtype=jnp.int32)}

        def _forward_prepacked_diff(
            self,
            *,
            diff,
            aux,
            atoms,
            identity,
            static_s,
            topo_s,
            atom_map_s,
            identity_s,
            msa_query_grad,
            feats_diff_declaration,
            recycles,
            rng_key,
            recycle_grad_mode="last_only",
            return_aux_embeddings=False,
            detached_prefix_in=None,
            detached_prefix_out=None,
        ):
            from hallucination_lab.core.pytree import pack_forward_output
            if self.implementation == "balanced_cuda":
                if self._rt_fb or self._init_fb is not None:
                    self._fb_calls += 1
                else:
                    self._cuda_calls += 1
            nt = int(topo_s.num_tokens)
            return pack_forward_output(
                _make_state_fwd_out(
                    state_id=topo_s.state_id,
                    logits=jnp.zeros((nt, nt, 64), dtype=jnp.float32),
                    topology_digest=topo_s.topology_digest,
                    atom_map_digest=atom_map_s.atom_map_digest,
                    identity_digest=identity_s.identity_digest,
                    precision_policy_digest=self.precision_policy.policy_digest,
                    recycles=recycles,
                    recycle_grad_mode=recycle_grad_mode,
                )
            )

    class _ScoreLoss:
        metadata = LossMetadata(
            loss_id="test.v6.score", loss_version="1.0.0", params={}, term_descriptions={"t0": "t0"},
            comparability_scope="test.v6.score",
            direction="minimize", diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
        def compute(self, loss_input):
            v = jnp.asarray(1.0, dtype=jnp.float32)
            return LossOutput(total_loss=v, terms={"t0": v}, metadata=self.metadata)

    for pol, impl, rt_fb, exp_act_impl, exp_fb in (
        (PrecisionPolicy.native_af3(), "native", False, "native", False),
        (PrecisionPolicy.balanced_af3(), "balanced_jax", False, "balanced_jax", False),
        (PrecisionPolicy.balanced_af3(), "balanced_cuda", True, "balanced_jax", True),
    ):
        prep, cfg_doc, _ = _make_v6_prepared(policy=pol, seq_lens=(6,), token_bucket=16, msa_crop_size=16)
        cand = api.build_candidate_from_var_seqs(prep, {"v0": "AA"})
        sr = api.score_candidate(
            problem=prep,
            candidate=cand,
            eval_loss_fn=_ScoreLoss(),
            adapter=_ScoreAdapter(pol, impl, rt_fb=rt_fb),
            config=cfg_mod.RunConfig(implementation=impl, num_msa=16),
        )
        ex = sr.receipt.payload["execution"]
        assert ex["requested_implementation"] == impl
        assert ex["actual_implementation"] == exp_act_impl
        assert ex["fallback_occurred"] is exp_fb
        if exp_fb:
            assert ex["actual_backend"] == "jax_fallback"
            assert ex["fallback_reason"] == "eval_full_recycles_fallback"

        cfg_sc = {k: v for k, v in cfg_doc.items() if k != "precision"}
        cfg_sc["loss"] = {"id": "test.v6.score", "version": "1.0.0"}
        req_sc = Request(
            operation="score",
            inputs={"candidate": {"var_seqs": {"v0": "AA"}}, "implementation": impl},
            config=cfg_sc,
        )
        rec_sc = api.score(
            req_sc,
            adapter=_ScoreAdapter(pol, impl, rt_fb=rt_fb),
            extensions=ExtensionBindings(eval_loss=_ScoreLoss()),
        )
        ex2 = rec_sc.payload["execution"]
        assert ex2["requested_implementation"] == impl
        assert ex2["actual_implementation"] == exp_act_impl
        assert ex2["fallback_occurred"] is exp_fb
        if exp_fb:
            assert ex2["actual_backend"] == "jax_fallback"
            assert ex2["fallback_reason"] == "eval_full_recycles_fallback"

    class _FailingLoss:
        metadata = LossMetadata(
            loss_id="test.v6.fail", loss_version="1.0.0", params={}, term_descriptions={"t0": "t0"},
            comparability_scope="test.v6.fail",
            direction="minimize", diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
        def compute(self, loss_input):
            raise RuntimeError("boom_after_fallback")

    _, cfg_f, _ = _make_v6_prepared(policy=PrecisionPolicy.balanced_af3(), seq_lens=(6,), token_bucket=16, msa_crop_size=16)
    out_fail = tmp_path / "run_fail_fb"
    cfg_fail = {k: v for k, v in cfg_f.items() if k != "precision"}
    cfg_fail["loss"] = {"id": "test.v6.fail", "version": "1.0.0"}
    req_fail = Request(
        operation="run",
        inputs={"output_dir": str(out_fail), "implementation": "balanced_cuda"},
        config=cfg_fail,
    )
    with pytest.raises(HallucinationLabError):
        api.run(
            req_fail,
            adapter=_ScoreAdapter(PrecisionPolicy.balanced_af3(), "balanced_cuda", rt_fb=True),
            extensions=ExtensionBindings(opt_loss=_FailingLoss(), eval_loss=_FailingLoss()),
        )
    cur_fail = json.loads((out_fail / "current.json").read_text(encoding="utf-8"))
    man_fail = json.loads((out_fail / cur_fail["manifest_relpath"]).read_text(encoding="utf-8"))
    assert man_fail["provenance"]["fast_cuda_execution"]["fallback_occurred"] is True
    assert man_fail["provenance"]["model"]["fallback_occurred"] is True
    assert man_fail["provenance"]["model"]["actual_implementation"] == "balanced_jax"
    assert man_fail["provenance"]["model"]["actual_backend"] == "jax_fallback"

    # Also verify 0-step early stop (before commit 0) persists fast_cuda_execution and synced provenance.model
    out_stop0 = tmp_path / "run_stop0_fb"
    cfg_stop0 = {k: v for k, v in cfg_f.items() if k != "precision"}
    cfg_stop0["loss"] = {"id": "test.v6.score", "version": "1.0.0"}
    req_stop0 = Request(
        operation="run",
        inputs={"output_dir": str(out_stop0), "implementation": "balanced_cuda"},
        config=cfg_stop0,
    )
    def _stop_immediately(_run_id, run_dir):
        api.stop(Request(operation="stop", inputs={"run_dir": str(run_dir)}))
    rec_stop0 = api.run(
        req_stop0,
        adapter=_ScoreAdapter(PrecisionPolicy.balanced_af3(), "balanced_cuda", init_fb="fast_cuda_disabled_by_env"),
        extensions=ExtensionBindings(opt_loss=_ScoreLoss(), eval_loss=_ScoreLoss()),
        on_run_started=_stop_immediately,
    )
    assert rec_stop0.run_status.value == "STOPPED"
    cur_stop0 = json.loads((out_stop0 / "current.json").read_text(encoding="utf-8"))
    man_stop0 = json.loads((out_stop0 / cur_stop0["manifest_relpath"]).read_text(encoding="utf-8"))
    assert man_stop0["provenance"]["fast_cuda_execution"]["fallback_occurred"] is True
    assert man_stop0["provenance"]["fast_cuda_execution"]["init_fallback_reason"] == "fast_cuda_disabled_by_env"
    assert man_stop0["provenance"]["model"]["fallback_occurred"] is True
    assert man_stop0["provenance"]["model"]["actual_implementation"] == "balanced_jax"
    assert man_stop0["provenance"]["model"]["actual_backend"] == "jax_fallback"
    assert man_stop0["provenance"]["model"]["fallback_reason"] == "fast_cuda_disabled_by_env"


def test_v6_fix6_traced_ctx_lifecycle_and_state_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify rt._traced_ctx releases scoped entries on skipped two_pass VJP / loss exception / joint exception / close without touching live sibling states."""
    import jax
    import jax.numpy as jnp
    from hallucination_lab.contracts import DiffDeclaration, LossMetadata, LossOutput
    from hallucination_lab.core import sbp_cuda_fast as scf
    from hallucination_lab.core.backward import BackwardEngine
    from hallucination_lab.core.features import FeatureStrategy
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.core.pytree import pack_forward_output
    from hallucination_lab.core.representation import SequenceRepresentation

    class _FakeGradLib:
        def sbp_grad_create(self, cfg_p, out_h):
            out_h._obj.value = 555
            return 0
        def sbp_grad_probe_readiness(self, h, r_p):
            r = r_p._obj
            r.weights_frozen = 1
            r.nonzero_weight_grad_ptrs = 0
            return 0
        def sbp_grad_destroy(self, h):
            return 0

    monkeypatch.setattr(scf, "_preload_cuda13_runtime", lambda d: None)
    monkeypatch.setattr(scf, "_bind_grad_lib", lambda p: _FakeGradLib())
    rt = scf.SbpCudaFastRuntime(_fake_bundle(tmp_path))
    try:
        cid_live = rt.register_traced_ctx(("live_sibling_state_payload",))
        assert cid_live in rt._traced_ctx

        registered_by_sid: dict[str, list[int]] = {}
        bwd_popped: list[int] = []

        pol = PrecisionPolicy.balanced_af3()

        import threading

        cb_worker_tids: list[int] = []
        main_tid = threading.get_ident()

        def _make_traced_builtin_adapter(*, use_canonical: bool = True, cross_thread: bool = True):
            stub = AF3Adapter(
                _dummy_loaded(pol),
                implementation="balanced_cuda",
                execution_mode="memory",
                num_msa=16,
                use_canonical_vjp_forward=use_canonical,
            )
            monkeypatch.setattr(stub, "_fast_cuda_runtime", rt, raising=False)
            monkeypatch.setattr(
                stub,
                "_pack_aux_cached_from_static",
                lambda static_s, topo_s, **kw: {"state_id": static_s.state_id, "num_tokens": int(topo_s.num_tokens)},
                raising=False,
            )
            monkeypatch.setattr(
                stub,
                "_pack_atom_cached",
                lambda atom_map_s, **kw: {"atom_bucket": int(atom_map_s.atom_bucket)},
                raising=False,
            )
            monkeypatch.setattr(
                stub,
                "_pack_identity_cached",
                lambda identity_s, **kw: {"asym": jnp.asarray(identity_s.asym_id, dtype=jnp.int32)},
                raising=False,
            )

            def _fwd_prepacked_diff(
                *,
                diff,
                aux,
                atoms,
                identity,
                static_s,
                topo_s,
                atom_map_s,
                identity_s,
                msa_query_grad,
                feats_diff_declaration,
                recycles,
                rng_key,
                recycle_grad_mode="last_only",
                return_aux_embeddings=False,
                detached_prefix_in=None,
                detached_prefix_out=None,
            ):
                sid = str(topo_s.state_id)
                nt = int(topo_s.num_tokens)

                @jax.custom_vjp
                def _op(x):
                    def _cb_primal(x_np):
                        v = np.sum(np.asarray(x_np, dtype=np.float32)[:nt, :20], axis=-1, keepdims=True)
                        return np.broadcast_to(v[:, None, :], (nt, nt, 64)).astype(np.float32).copy()
                    return jax.pure_callback(
                        _cb_primal,
                        jax.ShapeDtypeStruct((nt, nt, 64), jnp.float32),
                        x,
                        vmap_method="sequential",
                    )

                def _op_fwd(x):
                    def _cb_fwd(x_np):
                        v = np.sum(np.asarray(x_np, dtype=np.float32)[:nt, :20], axis=-1, keepdims=True)
                        lv = np.broadcast_to(v[:, None, :], (nt, nt, 64)).astype(np.float32).copy()
                        if cross_thread:
                            box: list[int] = []
                            def _worker():
                                cb_worker_tids.append(threading.get_ident())
                                box.append(rt.register_traced_ctx((sid, "traced_payload")))
                            t = threading.Thread(target=_worker)
                            t.start()
                            t.join()
                            cid = box[0]
                        else:
                            cid = rt.register_traced_ctx((sid, "traced_payload"))
                        registered_by_sid.setdefault(sid, []).append(cid)
                        return lv, np.int32(cid)
                    lv, cid_arr = jax.pure_callback(
                        _cb_fwd,
                        (
                            jax.ShapeDtypeStruct((nt, nt, 64), jnp.float32),
                            jax.ShapeDtypeStruct((), jnp.int32),
                        ),
                        x,
                        vmap_method="sequential",
                    )
                    return lv, cid_arr

                def _op_bwd(res_cid, ct):
                    def _pop_cb(c_np, _ct_np):
                        c_int = int(np.asarray(c_np).item())
                        bwd_popped.append(c_int)
                        with rt._lock:
                            rt._traced_ctx.pop(c_int)
                        return np.zeros(diff.aatype_feat.shape, dtype=np.float32)
                    g = jax.pure_callback(
                        _pop_cb,
                        jax.ShapeDtypeStruct(diff.aatype_feat.shape, jnp.float32),
                        res_cid,
                        ct,
                        vmap_method="sequential",
                    )
                    return (g.astype(diff.aatype_feat.dtype),)

                _op.defvjp(_op_fwd, _op_bwd)
                logits = _op(diff.aatype_feat)
                fwd_out = _make_state_fwd_out(
                    state_id=sid,
                    logits=logits,
                    topology_digest=topo_s.topology_digest,
                    atom_map_digest=atom_map_s.atom_map_digest,
                    identity_digest=identity_s.identity_digest,
                    precision_policy_digest=pol.policy_digest,
                    recycles=recycles,
                    recycle_grad_mode=recycle_grad_mode,
                )
                return pack_forward_output(fwd_out)

            monkeypatch.setattr(stub, "_forward_prepacked_diff", _fwd_prepacked_diff, raising=False)
            return stub

        prep, _, sched = _make_v6_prepared(policy=pol, seq_lens=(6, 6), token_bucket=16, msa_crop_size=16)
        rep = SequenceRepresentation(prep.design_space)
        binder = MultistateBinder()
        fs = FeatureStrategy(accelerate_ref_conformers=True)
        sched_st = sched.state_at(0)
        rk = jax.random.PRNGKey(0)
        hd = rep.project_hard(
            prep.init_vars, prep.design_space, prep.state_statics, prep.topology_maps, sched_st, rk, "rep_fixed"
        )
        amaps, idents, mks = {}, {}, {}
        for i, sid in enumerate(sorted(prep.state_statics)):
            st = prep.state_statics[sid]
            tp = prep.topology_maps[sid]
            idents[sid] = fs.build_model_identity(st, tp, hd)
            amaps[sid] = fs.prepare_atom_map(st, tp, hd, sched_st.atomic_feature_mode, cache={})
            mks[sid] = jax.random.PRNGKey(10 + i)

        # Case A: two_pass where retained_sid (s1) has zero cotangent -> skip_model_vjp=True!
        class _OnlyS0Loss:
            metadata = LossMetadata(
                loss_id="test.v6.only_s0", loss_version="1.0.0", params={}, term_descriptions={"s0": "s0"},
                comparability_scope="test.v6.only_s0",
                direction="minimize", diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )
            def compute(self, loss_input):
                v = jnp.mean(loss_input.states["s0"].distogram.logits ** 2).astype(jnp.float32)
                return LossOutput(total_loss=v, terms={"s0": v}, metadata=self.metadata)

        bwd = BackwardEngine()
        bwd.value_and_grad(
            prep.init_vars,
            prepared=prep, sched_state=sched_st, hard_decision=hd,
            atom_maps=amaps, identities=idents, model_keys=mks, rep_key=rk,
            representation=rep, binder=binder, feature_strategy=fs,
            adapter=_make_traced_builtin_adapter(), loss_fn=_OnlyS0Loss(),
            vjp_mode="two_pass", precision_policy=pol,
        )
        # Prove s1 registered a traced ctx in Pass 1 that _op_bwd NEVER popped, yet it was released!
        assert len(registered_by_sid.get("s1", [])) == 1
        assert registered_by_sid["s1"][0] not in bwd_popped
        assert list(rt._traced_ctx.keys()) == [cid_live]

        # Case B: two_pass where _loss_stage raises -> Pass 2b skipped, retained s1 ctx released!
        class _RaiseLoss:
            metadata = LossMetadata(
                loss_id="test.v6.raise", loss_version="1.0.0", params={}, term_descriptions={"s0": "s0"},
                comparability_scope="test.v6.raise",
                direction="minimize", diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )
            def compute(self, loss_input):
                raise RuntimeError("loss_boom")

        with pytest.raises(RuntimeError, match="loss_boom"):
            bwd.value_and_grad(
                prep.init_vars,
                prepared=prep, sched_state=sched_st, hard_decision=hd,
                atom_maps=amaps, identities=idents, model_keys=mks, rep_key=rk,
                representation=rep, binder=binder, feature_strategy=fs,
                adapter=_make_traced_builtin_adapter(), loss_fn=_RaiseLoss(),
                vjp_mode="two_pass", precision_policy=pol,
            )
        assert len(registered_by_sid.get("s1", [])) == 2
        assert list(rt._traced_ctx.keys()) == [cid_live]

        # Case C: joint mode exception releases both s0 & s1 traced ctx without touching cid_live
        with pytest.raises(RuntimeError, match="loss_boom"):
            bwd.value_and_grad(
                prep.init_vars,
                prepared=prep, sched_state=sched_st, hard_decision=hd,
                atom_maps=amaps, identities=idents, model_keys=mks, rep_key=rk,
                representation=rep, binder=binder, feature_strategy=fs,
                adapter=_make_traced_builtin_adapter(), loss_fn=_RaiseLoss(),
                vjp_mode="joint", precision_policy=pol,
            )
        assert list(rt._traced_ctx.keys()) == [cid_live]

        # Case D: two_pass with use_canonical=False (discarded Pass-1 vjp_state_tmp for s0 + consumed VJP for both states)
        class _BothStatesLoss:
            metadata = LossMetadata(
                loss_id="test.v6.both", loss_version="1.0.0", params={}, term_descriptions={"both": "both"},
                comparability_scope="test.v6.both",
                direction="minimize", diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )
            def compute(self, loss_input):
                v = (
                    jnp.mean(loss_input.states["s0"].distogram.logits ** 2)
                    + jnp.mean(loss_input.states["s1"].distogram.logits ** 2)
                ).astype(jnp.float32)
                return LossOutput(total_loss=v, terms={"both": v}, metadata=self.metadata)

        bwd.value_and_grad(
            prep.init_vars,
            prepared=prep, sched_state=sched_st, hard_decision=hd,
            atom_maps=amaps, identities=idents, model_keys=mks, rep_key=rk,
            representation=rep, binder=binder, feature_strategy=fs,
            adapter=_make_traced_builtin_adapter(use_canonical=False, cross_thread=True),
            loss_fn=_BothStatesLoss(),
            vjp_mode="two_pass", precision_policy=pol,
        )
        assert any(t != main_tid for t in cb_worker_tids)
        assert list(rt._traced_ctx.keys()) == [cid_live]
    finally:
        rt.close()
    assert len(rt._traced_ctx) == 0


def test_v6_repair1_implicit_native_factory_chain_and_explicit_rejection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify API -> from_weights -> AF3Adapter preserves implicit/explicit selection source."""
    from hallucination_lab.core import af3_adapter as ad_mod

    wfile = tmp_path / "af3_dummy.bin"
    wfile.write_bytes(b"fake-af3-weights")
    load_calls: list[tuple[str, str]] = []

    def _fake_load(model_path, precision_policy, *, model_name=None, implementation=None, **kwargs):
        load_calls.append((precision_policy.tier, str(implementation)))
        return _dummy_loaded(precision_policy)

    monkeypatch.setattr(ad_mod, "load_af3_distogram_params", _fake_load)

    # 1) Direct AF3Adapter.from_weights: legacy backend-only (native/pr2_m1/pr2_m2) keeps implicit native + cb
    for cb in ("native", "pr2_m1", "pr2_m2"):
        ad = AF3Adapter.from_weights(wfile, compute_backend=cb, num_msa=16)
        assert ad.precision_tier == "native"
        assert ad.implementation == "native"
        assert ad.compute_backend == cb
        assert ad.cuda_grad_precision is None

    # Unified default (all omitted) -> balanced / balanced_cuda / tf32 / pr2_m2
    ad_def = AF3Adapter.from_weights(wfile, num_msa=16)
    assert ad_def.precision_tier == "balanced"
    assert ad_def.implementation == "balanced_cuda"
    assert ad_def.cuda_grad_precision == "tf32"
    assert ad_def.compute_backend == "pr2_m2"

    # 2) Full API chain (_load_or_validate_adapter -> from_weights -> AF3Adapter) for legacy backend-only + unified default
    for cb in ("native", "pr2_m1", "pr2_m2"):
        doc = _minimal_cfg_doc(compute_backend=cb)
        doc["model"]["weights_path"] = str(wfile)
        doc["model"]["num_msa"] = 16
        rc = cfg_mod.resolve_config(config=doc)
        assert rc.precision_policy.tier == "native"
        assert rc.effective["model"]["implementation"] == "native"
        assert rc.effective["model"]["compute_backend"] == cb
        assert rc.effective["model"]["cuda_grad_precision"] is None
        loaded_ad = api._load_or_validate_adapter(
            resolved_config=rc, adapter=None, load_weights=True, phase="api.score"
        )
        assert isinstance(loaded_ad, AF3Adapter)
        assert loaded_ad.precision_tier == "native"
        assert loaded_ad.implementation == "native"
        assert loaded_ad.compute_backend == cb

    doc_def = _minimal_cfg_doc()
    doc_def["model"]["weights_path"] = str(wfile)
    doc_def["model"]["num_msa"] = 16
    rc_def = cfg_mod.resolve_config(config=doc_def)
    assert rc_def.effective["precision"]["tier"] == "balanced"
    assert rc_def.effective["model"]["implementation"] == "balanced_cuda"
    assert rc_def.effective["model"]["cuda_grad_precision"] == "tf32"
    assert rc_def.effective["model"]["compute_backend"] == "pr2_m2"
    loaded_def = api._load_or_validate_adapter(
        resolved_config=rc_def, adapter=None, load_weights=True, phase="api.score"
    )
    assert isinstance(loaded_def, AF3Adapter)
    assert loaded_def.implementation == "balanced_cuda"
    assert loaded_def.cuda_grad_precision == "tf32"
    assert loaded_def.compute_backend == "pr2_m2"

    assert len(load_calls) == 8

    # 3) Explicit native conflicts MUST still be rejected at from_weights (before loading weights)
    before_reject = len(load_calls)
    for bad_kwargs in (
        {"implementation": "native", "compute_backend": "pr2_m1"},
        {"implementation": "native", "compute_backend": "pr2_m2"},
        {"precision_policy": PrecisionPolicy.native_af3(), "compute_backend": "pr2_m1"},
        {"precision_policy": PrecisionPolicy.native_af3(), "compute_backend": "pr2_m2"},
    ):
        with pytest.raises(ValueError, match="Explicit precision_tier"):
            AF3Adapter.from_weights(wfile, **bad_kwargs)
    assert len(load_calls) == before_reject


def test_v6_repair2_run_config_override_preserves_explicit_compute_backend() -> None:
    """Verify RunConfig overrides preserve explicit compute_backend identically to Mapping/TOML/CLI."""
    rc_m1 = cfg_mod.RunConfig(implementation="balanced_jax", compute_backend="pr2_m1")
    map_m1 = {"implementation": "balanced_jax", "compute_backend": "pr2_m1"}

    # Same-tier precision override MUST keep explicit pr2_m1 on both RunConfig and Mapping
    eff_rc_same, _ = cfg_mod.resolve_run_config(
        rc_m1,
        overrides={"precision_policy": PrecisionPolicy.balanced_af3(use_glu_kernel=False)},
    )
    eff_map_same, _ = cfg_mod.resolve_run_config(
        map_m1,
        overrides={"precision_policy": PrecisionPolicy.balanced_af3(use_glu_kernel=False)},
    )
    assert eff_rc_same.implementation == "balanced_jax" and eff_rc_same.compute_backend == "pr2_m1"
    assert eff_map_same.implementation == "balanced_jax" and eff_map_same.compute_backend == "pr2_m1"
    assert eff_rc_same.precision_policy.use_glu_kernel is False

    # Cross-implementation and execution_mode overrides conflicting with explicit pr2_m1 MUST be rejected
    for ov in (
        {"implementation": "fast"},
        {"implementation": "balanced_cuda"},
        {"implementation": "native"},
        {"execution_mode": "speed"},
    ):
        with pytest.raises(HallucinationLabError) as ei_rc:
            cfg_mod.resolve_run_config(rc_m1, overrides=ov)
        assert ei_rc.value.diagnostic.code == ErrorCode.CONFIG
        with pytest.raises(HallucinationLabError) as ei_map:
            cfg_mod.resolve_run_config(map_m1, overrides=ov)
        assert ei_map.value.diagnostic.code == ErrorCode.CONFIG

    # Explicit native backend also cannot silently switch to balanced/fast
    rc_nat_exp = cfg_mod.RunConfig(implementation="native", compute_backend="native")
    with pytest.raises(HallucinationLabError) as ei_nat:
        cfg_mod.resolve_run_config(rc_nat_exp, overrides={"implementation": "balanced_jax"})
    assert ei_nat.value.diagnostic.code == ErrorCode.CONFIG

    # Derived compute_backend (not explicit) MUST still recompute cleanly across overrides
    rc_derived = cfg_mod.RunConfig(implementation="balanced_jax")
    eff_fast, _ = cfg_mod.resolve_run_config(rc_derived, overrides={"implementation": "fast"})
    assert eff_fast.implementation == "fast" and eff_fast.compute_backend == "pr2_m2"
    eff_nat, _ = cfg_mod.resolve_run_config(rc_derived, overrides={"implementation": "native"})
    assert eff_nat.implementation == "native" and eff_nat.compute_backend == "native"


def test_v6_repair3_run_in_memory_normal_and_resume_incremental_execution_receipt() -> None:
    """Verify run_in_memory normal & resume receipts record incremental actual execution without cross-call contamination."""
    import jax.numpy as jnp
    from hallucination_lab.contracts import DiffDeclaration, LossMetadata, LossOutput
    from hallucination_lab.core.optimizer import SGDOptimizer
    from hallucination_lab.core.pytree import pack_forward_output

    pol = PrecisionPolicy.balanced_af3()
    prepared, _, sched = _make_v6_prepared(policy=pol, seq_lens=(6,), token_bucket=16, msa_crop_size=16)

    class _ReusableCudaAdapter:
        def __init__(self, impl: str = "balanced_cuda"):
            self.precision_policy = pol
            self.precision_tier = pol.tier
            self.implementation = impl
            self.execution_mode = "auto"
            self.compute_backend = "pr2_m2"
            self.num_msa = 16
            self.msa_sampling = "af3"
            self.model_digest = "m" * 64
            self.weights_digest = "w" * 64
            self.fast_cuda_active = (impl == "balanced_cuda")
            self._cuda_calls = 0
            self._fb_calls = 0
            self._fb_counts: dict[str, int] = {}

        def _record_call(self, return_aux: bool) -> None:
            if self.implementation != "balanced_cuda":
                return
            if return_aux:
                self._fb_calls += 1
                reason = "return_aux_embeddings_unsupported_by_fast_cuda"
                self._fb_counts[reason] = self._fb_counts.get(reason, 0) + 1
            else:
                self._cuda_calls += 1

        def forward(self, feats_s, atom_map_s, identity_s, recycles, rng_key, *, recycle_grad_mode="last_only", return_aux_embeddings=False):
            self._record_call(bool(return_aux_embeddings))
            nt = feats_s.num_tokens
            logits = jnp.broadcast_to(
                jnp.sum(feats_s.aatype_feat[:nt, :20], axis=-1, keepdims=True)[:, None, :],
                (nt, nt, 64),
            ).astype(jnp.float32)
            return _make_state_fwd_out(
                state_id=feats_s.state_id,
                logits=logits,
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
            )

        def _pack_aux_cached_from_static(self, static_s, topo_s, **kwargs):
            return {"state_id": static_s.state_id}

        def _pack_atom_cached(self, atom_map_s, **kwargs):
            return {"atom_bucket": int(atom_map_s.atom_bucket)}

        def _pack_identity_cached(self, identity_s, **kwargs):
            return {"asym": jnp.asarray(identity_s.asym_id, dtype=jnp.int32)}

        def _forward_prepacked_diff(
            self, *, diff, aux, atoms, identity, static_s, topo_s, atom_map_s, identity_s,
            msa_query_grad, feats_diff_declaration, recycles, rng_key,
            recycle_grad_mode="last_only", return_aux_embeddings=False,
            detached_prefix_in=None, detached_prefix_out=None,
        ):
            self._record_call(bool(return_aux_embeddings))
            nt = int(topo_s.num_tokens)
            logits = jnp.broadcast_to(
                jnp.sum(diff.aatype_feat[:nt, :20], axis=-1, keepdims=True)[:, None, :],
                (nt, nt, 64),
            ).astype(jnp.float32)
            return pack_forward_output(
                _make_state_fwd_out(
                    state_id=topo_s.state_id,
                    logits=logits,
                    topology_digest=topo_s.topology_digest,
                    atom_map_digest=atom_map_s.atom_map_digest,
                    identity_digest=identity_s.identity_digest,
                    precision_policy_digest=self.precision_policy.policy_digest,
                    recycles=recycles,
                    recycle_grad_mode=recycle_grad_mode,
                )
            )

        def fast_cuda_execution_stats(self):
            if self.implementation not in CUDA_IMPLEMENTATIONS:
                return {
                    "fast_cuda_configured": False,
                    "requested_implementation": self.implementation,
                    "cuda_calls": 0,
                    "runtime_jax_fallback_calls": 0,
                    "runtime_fallback_counts": {},
                }
            return {
                "fast_cuda_configured": True,
                "requested_implementation": self.implementation,
                "init_fallback_reason": None,
                "cuda_calls": self._cuda_calls,
                "runtime_jax_fallback_calls": self._fb_calls,
                "runtime_fallback_counts": dict(self._fb_counts),
            }

    class _SimpleLoss:
        metadata = LossMetadata(
            loss_id="test.v6.inmem.exec", loss_version="1.0.0", params={},
            term_descriptions={"t0": "t0"}, comparability_scope="test.v6.inmem.exec",
            direction="minimize", diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
        def compute(self, loss_input):
            s0 = next(iter(loss_input.states.values()))
            v = jnp.mean(s0.distogram.logits ** 2).astype(jnp.float32)
            return LossOutput(total_loss=v, terms={"t0": v}, metadata=self.metadata)

    class _StopAfterStep1:
        def on_commit(self, *a, **kw): pass
        def on_step(self, *a, **kw): pass
        def on_checkpoint(self, *a, **kw): pass
        def poll_control(self, loop_state):
            return "stop" if loop_state.step_index >= 1 else "continue"

    loss_fn = _SimpleLoss()
    opt = SGDOptimizer(learning_rate=0.1)
    ad = _ReusableCudaAdapter("balanced_cuda")

    # Prior call on same adapter triggers a fallback (must NOT leak into subsequent run_in_memory)
    cand = api.build_candidate_from_var_seqs(prepared, {"v0": "AA"})
    prior_score = api.score_candidate(
        problem=prepared, candidate=cand, eval_loss_fn=loss_fn, adapter=ad,
        config=cfg_mod.RunConfig(implementation="balanced_cuda", num_msa=16, return_aux_embeddings=True),
    )
    assert prior_score.receipt.payload["execution"]["fallback_occurred"] is True
    assert ad._fb_calls > 0

    # Normal run_in_memory on reused adapter runs cleanly on CUDA (delta fallback == 0)
    res_run = api.run_in_memory(
        problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        optimizer=opt, adapter=ad,
        config=cfg_mod.RunConfig(implementation="balanced_cuda", num_msa=16, return_aux_embeddings=False),
        hooks=_StopAfterStep1(),
    )
    assert res_run.receipt.operation == "run"
    ex_run = res_run.receipt.payload["execution"]
    fce_run = res_run.receipt.payload["fast_cuda_execution"]
    assert ex_run["requested_implementation"] == "balanced_cuda"
    assert ex_run["actual_implementation"] == "balanced_cuda"
    assert ex_run["actual_backend"] == "sbp_cuda_r10"
    assert ex_run["fallback_occurred"] is False
    assert ex_run["fallback_reason"] is None
    assert fce_run["cuda_calls"] > 0 and fce_run["runtime_jax_fallback_calls"] == 0

    # Resumed run_in_memory triggers runtime fallback (delta cuda_calls == 0, not mixed with res_run!)
    res_res = api.run_in_memory(
        problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        optimizer=opt, adapter=ad,
        config=cfg_mod.RunConfig(implementation="balanced_cuda", num_msa=16, return_aux_embeddings=True),
        initial_loop_state=res_run.engine_result.final_loop_state,
        parent_history=res_run.commit_history,
    )
    assert res_res.receipt.operation == "resume"
    ex_res = res_res.receipt.payload["execution"]
    fce_res = res_res.receipt.payload["fast_cuda_execution"]
    assert ex_res["actual_implementation"] == "balanced_jax"
    assert ex_res["actual_backend"] == "jax_fallback"
    assert ex_res["fallback_occurred"] is True
    assert ex_res["fallback_reason"] == "return_aux_embeddings_unsupported_by_fast_cuda"
    assert fce_res["cuda_calls"] == 0 and fce_res["runtime_jax_fallback_calls"] > 0

    # Non-CUDA balanced_jax run_in_memory also populates receipt.payload["execution"]
    ad_jax = _ReusableCudaAdapter("balanced_jax")
    res_jax = api.run_in_memory(
        problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        optimizer=opt, adapter=ad_jax,
        config=cfg_mod.RunConfig(implementation="balanced_jax", num_msa=16),
        hooks=_StopAfterStep1(),
    )
    assert res_jax.receipt.payload["execution"]["actual_implementation"] == "balanced_jax"
    assert res_jax.receipt.payload["execution"]["fallback_occurred"] is False
    assert "fast_cuda_execution" not in res_jax.receipt.payload


def test_v6_repair5_evaluate_hard_candidate_r_gt_0_cuda_no_fallback_and_grad_full_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pure hard eval R>0 on active CUDA avoids hardcoded full fallback, while grad R>0 full still faithfully falls back."""
    import jax
    import jax.numpy as jnp
    from hallucination_lab.contracts import DiffDeclaration, LossMetadata, LossOutput
    from hallucination_lab.core.backward import BackwardEngine
    from hallucination_lab.core.engine import evaluate_hard_candidate
    from hallucination_lab.core.features import FeatureStrategy
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.core.pytree import pack_forward_output
    from hallucination_lab.core.representation import SequenceRepresentation
    from hallucination_lab.core.schedule import constant_schedule

    pol = PrecisionPolicy.balanced_af3()
    prep, _, _ = _make_v6_prepared(policy=pol, seq_lens=(6,), token_bucket=16, msa_crop_size=16)
    cand = api.build_candidate_from_var_seqs(prep, {"v0": "AA"})

    class _EvalLoss:
        metadata = LossMetadata(
            loss_id="test.v6.rgt0", loss_version="1.0.0", params={},
            term_descriptions={"t0": "t0"}, comparability_scope="test.v6.rgt0",
            direction="minimize", diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
        def compute(self, loss_input):
            s0 = next(iter(loss_input.states.values()))
            v = jnp.mean(s0.distogram.logits ** 2).astype(jnp.float32)
            return LossOutput(total_loss=v, terms={"t0": v}, metadata=self.metadata)

    loss_fn = _EvalLoss()
    eval_proto = cfg_mod.RunConfig(
        implementation="balanced_cuda", num_msa=16, eval_recycle_count=2
    ).build_eval_protocol(loss_fn.metadata)

    # 1) Unified pretrunk path on active CUDA adapter (R=2 pure hard eval -> last_only, zero fallback)
    seen_eval_rgms: list[str] = []
    ad_cuda = AF3Adapter(_dummy_loaded(pol), implementation="balanced_cuda", execution_mode="auto", num_msa=16)
    monkeypatch.setattr(ad_cuda, "_fast_cuda_runtime", SimpleNamespace(msa_cap=1024), raising=False)
    monkeypatch.setattr(ad_cuda, "fast_cuda_active", True, raising=False)
    monkeypatch.setattr(
        ad_cuda, "_pack_aux_cached_from_static",
        lambda static_s, topo_s, **kw: {"state_id": static_s.state_id}, raising=False,
    )
    monkeypatch.setattr(
        ad_cuda, "_pack_atom_cached",
        lambda atom_map_s, **kw: {"atom_bucket": int(atom_map_s.atom_bucket)}, raising=False,
    )
    monkeypatch.setattr(
        ad_cuda, "_pack_identity_cached",
        lambda identity_s, **kw: {"asym": jnp.asarray(identity_s.asym_id, dtype=jnp.int32)}, raising=False,
    )

    def _spy_prepacked(
        *, diff, aux, atoms, identity, static_s, topo_s, atom_map_s, identity_s,
        msa_query_grad, feats_diff_declaration, recycles, rng_key,
        recycle_grad_mode="full", return_aux_embeddings=False,
        detached_prefix_in=None, detached_prefix_out=None,
    ):
        seen_eval_rgms.append(str(recycle_grad_mode))
        # Verify recycle_grad_mode parameter handoff only (full-weight CUDA runtime behavior
        # is verified separately in formal GPU runs; _try_run_fast_cuda_prepacked's guard is
        # tested directly in test_pr2_m4_fast_cuda.py).
        if recycles > 0 and recycle_grad_mode != "last_only":
            ad_cuda._record_fast_cuda_runtime_fallback(
                "recycle_grad_mode_full_with_recycles_unsupported_by_fast_cuda"
            )
        else:
            ad_cuda._fast_cuda_cuda_calls += 1
        nt = int(topo_s.num_tokens)
        logits = jnp.broadcast_to(
            jnp.sum(diff.aatype_feat[:nt, :20], axis=-1, keepdims=True)[:, None, :],
            (nt, nt, 64),
        ).astype(jnp.float32)
        return pack_forward_output(
            _make_state_fwd_out(
                state_id=topo_s.state_id,
                logits=logits,
                topology_digest=topo_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=pol.policy_digest,
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
            )
        )

    monkeypatch.setattr(ad_cuda, "_forward_prepacked_diff", _spy_prepacked, raising=False)
    fs = FeatureStrategy(accelerate_ref_conformers=True)
    binder = MultistateBinder()
    evaluate_hard_candidate(
        prepared=prep, candidate=cand, eval_protocol=eval_proto, eval_loss_fn=loss_fn,
        binder=binder, feature_strategy=fs, adapter=ad_cuda,
        commit_seq=0, source_step=0, eval_seed=0,
    )
    assert seen_eval_rgms == ["last_only"]
    assert ad_cuda.fast_cuda_execution_stats()["cuda_calls"] == 1
    assert ad_cuda.fast_cuda_execution_stats()["runtime_jax_fallback_calls"] == 0

    # 2) Non-pretrunk adapter.forward path on active CUDA adapter vs JAX adapter
    fwd_rgms_cuda: list[str] = []
    fwd_rgms_jax: list[str] = []

    class _FwdOnlyAdapter:
        def __init__(self, *, cuda_active: bool, log: list[str]):
            self.precision_policy = pol
            self.precision_tier = pol.tier
            self.implementation = "balanced_cuda" if cuda_active else "balanced_jax"
            self.execution_mode = "auto"
            self.compute_backend = "pr2_m2"
            self.num_msa = 16
            self.msa_sampling = "af3"
            self.fast_cuda_active = cuda_active
            self._log = log

        def forward(self, feats_s, atom_map_s, identity_s, recycles, rng_key, *, recycle_grad_mode="full", return_aux_embeddings=False):
            self._log.append(str(recycle_grad_mode))
            nt = feats_s.num_tokens
            return _make_state_fwd_out(
                state_id=feats_s.state_id,
                logits=jnp.zeros((nt, nt, 64), dtype=jnp.float32),
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=pol.policy_digest,
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
            )

    evaluate_hard_candidate(
        prepared=prep, candidate=cand, eval_protocol=eval_proto, eval_loss_fn=loss_fn,
        binder=binder, feature_strategy=fs, adapter=_FwdOnlyAdapter(cuda_active=True, log=fwd_rgms_cuda),
        commit_seq=0, source_step=0, eval_seed=0,
    )
    evaluate_hard_candidate(
        prepared=prep, candidate=cand, eval_protocol=eval_proto, eval_loss_fn=loss_fn,
        binder=binder, feature_strategy=fs, adapter=_FwdOnlyAdapter(cuda_active=False, log=fwd_rgms_jax),
        commit_seq=0, source_step=0, eval_seed=0,
    )
    assert fwd_rgms_cuda == ["last_only"]
    assert fwd_rgms_jax == ["full"]

    # 3) Gradient computation requesting R=2 + recycle_grad_mode="full" MUST still pass "full" & record explicit CUDA fallback!
    sched_full = constant_schedule(total_steps=1, recycle_count=2, recycle_grad_mode="full")
    sched_st = sched_full.state_at(0)
    rep = SequenceRepresentation(prep.design_space)
    rk = jax.random.PRNGKey(0)
    hd = rep.project_hard(
        prep.init_vars, prep.design_space, prep.state_statics, prep.topology_maps, sched_st, rk, "rep_fixed"
    )
    sid = next(iter(sorted(prep.state_statics)))
    st = prep.state_statics[sid]
    tp = prep.topology_maps[sid]
    idents = {sid: fs.build_model_identity(st, tp, hd)}
    amaps = {sid: fs.prepare_atom_map(st, tp, hd, sched_st.atomic_feature_mode, cache={})}
    mks = {sid: jax.random.PRNGKey(10)}
    seen_eval_rgms.clear()
    BackwardEngine().value_and_grad(
        prep.init_vars,
        prepared=prep, sched_state=sched_st, hard_decision=hd,
        atom_maps=amaps, identities=idents, model_keys=mks, rep_key=rk,
        representation=rep, binder=binder, feature_strategy=fs,
        adapter=ad_cuda, loss_fn=loss_fn, vjp_mode="joint", precision_policy=pol,
    )
    assert seen_eval_rgms == ["full"]
    stats_after = ad_cuda.fast_cuda_execution_stats()
    assert stats_after["runtime_jax_fallback_calls"] == 1
    assert stats_after["runtime_fallback_reasons"] == [
        "recycle_grad_mode_full_with_recycles_unsupported_by_fast_cuda"
    ]



def test_v6_cuda_grad_precision_config_run_config_and_cli_parity(tmp_path: Path) -> None:
    """Mapping/TOML, RunConfig, and CLI share identical cuda_grad_precision semantics & rejections."""
    from hallucination_lab.contracts import VALID_CUDA_GRAD_PRECISIONS

    assert VALID_CUDA_GRAD_PRECISIONS == frozenset({"bf16", "tf32", "fp32"})

    # 1) CLI help explicitly documents that --cuda-grad-precision controls BOTH forward & backward
    root_parser, subparsers = cli._build_parser()
    for sub_name in ("check", "score", "run", "batch"):
        help_txt = subparsers[sub_name].format_help().lower()
        assert "--cuda-grad-precision" in help_txt
        assert "forward" in help_txt and "backward" in help_txt

    # 2) Per-implementation defaults: balanced_cuda -> 'tf32', fast -> 'bf16'
    for impl, expected_default, other_prec in (
        ("balanced_cuda", "tf32", "bf16"),
        ("fast", "bf16", "tf32"),
    ):
        r_none = cfg_mod.resolve_config(config=_minimal_cfg_doc(implementation=impl), operation="run")
        doc_def = _minimal_cfg_doc(implementation=impl)
        doc_def["model"]["cuda_grad_precision"] = expected_default
        r_def = cfg_mod.resolve_config(config=doc_def, operation="run")
        assert r_none.effective["model"]["cuda_grad_precision"] == expected_default
        assert r_def.effective["model"]["cuda_grad_precision"] == expected_default
        assert r_none.sources["model.cuda_grad_precision"] == "default"
        assert r_def.sources["model.cuda_grad_precision"] == "config"
        assert r_none.config_digest == r_def.config_digest

        doc_other = _minimal_cfg_doc(implementation=impl)
        doc_other["model"]["cuda_grad_precision"] = other_prec
        r_other = cfg_mod.resolve_config(config=doc_other, operation="run")
        assert r_other.effective["model"]["cuda_grad_precision"] == other_prec
        assert r_other.config_digest != r_none.config_digest

        doc_fp32 = _minimal_cfg_doc(implementation=impl)
        doc_fp32["model"]["cuda_grad_precision"] = "fp32"
        r_fp32 = cfg_mod.resolve_config(config=doc_fp32, operation="run")
        assert r_fp32.effective["model"]["cuda_grad_precision"] == "fp32"
        assert r_fp32.config_digest not in (r_none.config_digest, r_other.config_digest)

        # RunConfig parity: None == explicit implementation default in field, mapping, and digest
        rc_none = cfg_mod.RunConfig(implementation=impl)
        rc_def = cfg_mod.RunConfig(implementation=impl, cuda_grad_precision=expected_default)
        rc_other = cfg_mod.RunConfig(implementation=impl, cuda_grad_precision=other_prec)
        assert rc_none.cuda_grad_precision == expected_default
        assert rc_def.cuda_grad_precision == expected_default
        assert rc_other.cuda_grad_precision == other_prec
        assert rc_none.to_mapping() == rc_def.to_mapping()
        assert rc_none.to_mapping()["cuda_grad_precision"] == expected_default
        _, res_rc_none = cfg_mod.resolve_run_config(rc_none)
        _, res_rc_def = cfg_mod.resolve_run_config(rc_def)
        _, res_rc_other = cfg_mod.resolve_run_config(rc_other)
        assert res_rc_none.config_digest == res_rc_def.config_digest
        assert res_rc_other.config_digest != res_rc_none.config_digest

    # Tier='balanced' alone (omitting implementation) now selects balanced_cuda and accepts explicit precision
    r_bal_fp32 = cfg_mod.resolve_config(
        config={**_minimal_cfg_doc(tier="balanced"), "model": {"backend": "af3", "cuda_grad_precision": "fp32"}},
        operation="run",
    )
    assert r_bal_fp32.effective["model"]["implementation"] == "balanced_cuda"
    assert r_bal_fp32.effective["model"]["cuda_grad_precision"] == "fp32"
    rc_bal_fp32 = cfg_mod.RunConfig(precision_policy=PrecisionPolicy.balanced_af3(), cuda_grad_precision="fp32")
    assert rc_bal_fp32.implementation == "balanced_cuda"
    assert rc_bal_fp32.cuda_grad_precision == "fp32"

    # 3) Explicit cuda_grad_precision (even 'bf16') MUST be rejected on native / balanced_jax
    for bad_doc in (
        {**_minimal_cfg_doc(implementation="native"), "model": {"backend": "af3", "implementation": "native", "cuda_grad_precision": "bf16"}},
        {**_minimal_cfg_doc(tier="native"), "model": {"backend": "af3", "cuda_grad_precision": "tf32"}},
        {**_minimal_cfg_doc(implementation="balanced_jax"), "model": {"backend": "af3", "implementation": "balanced_jax", "cuda_grad_precision": "tf32"}},
    ):
        with pytest.raises(HallucinationLabError) as ei:
            cfg_mod.resolve_config(config=bad_doc, operation="run")
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.field == "model.cuda_grad_precision"

    for bad_rc_kwargs in (
        {"implementation": "native", "cuda_grad_precision": "bf16"},
        {"precision_policy": PrecisionPolicy.native_af3(), "cuda_grad_precision": "tf32"},
        {"implementation": "balanced_jax", "cuda_grad_precision": "tf32"},
    ):
        with pytest.raises(HallucinationLabError) as ei_rc:
            cfg_mod.RunConfig(**bad_rc_kwargs)
        assert ei_rc.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_rc.value.diagnostic.field == "cuda_grad_precision"

    # Invalid precision values (including fp64) rejected across config & RunConfig
    for bad_val in ("fp64", "TF32", "int8"):
        bad_doc_v = _minimal_cfg_doc(implementation="balanced_cuda")
        bad_doc_v["model"]["cuda_grad_precision"] = bad_val
        with pytest.raises(HallucinationLabError) as ei_v:
            cfg_mod.resolve_config(config=bad_doc_v, operation="run")
        assert ei_v.value.diagnostic.code == ErrorCode.CONFIG
        with pytest.raises(HallucinationLabError):
            cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision=bad_val)  # type: ignore[arg-type]

    # 4) RunConfig & Mapping override provenance parity
    rc_default = cfg_mod.RunConfig(implementation="balanced_cuda")
    rc_explicit_bf16 = cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision="bf16")
    rc_explicit_tf32 = cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision="tf32")

    # Derived default clears cleanly on switch to balanced_jax; explicit bf16/tf32 MUST reject
    eff_to_jax, _ = cfg_mod.resolve_run_config(rc_default, overrides={"implementation": "balanced_jax"})
    assert eff_to_jax.implementation == "balanced_jax" and eff_to_jax.cuda_grad_precision is None
    for base_obj in (
        rc_explicit_bf16,
        rc_explicit_tf32,
        {"implementation": "balanced_cuda", "cuda_grad_precision": "bf16"},
        {"implementation": "balanced_cuda", "cuda_grad_precision": "tf32"},
    ):
        with pytest.raises(HallucinationLabError) as ei_ov:
            cfg_mod.resolve_run_config(base_obj, overrides={"implementation": "balanced_jax"})
        assert ei_ov.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_ov.value.diagnostic.field == "cuda_grad_precision"

    # Explicit tf32 is preserved across CUDA implementations (balanced_cuda -> fast)
    eff_to_fast, _ = cfg_mod.resolve_run_config(rc_explicit_tf32, overrides={"implementation": "fast"})
    assert eff_to_fast.implementation == "fast" and eff_to_fast.cuda_grad_precision == "tf32"
    # Explicitly clearing cuda_grad_precision=None allows switching to balanced_jax
    eff_cleared, _ = cfg_mod.resolve_run_config(
        rc_explicit_tf32, overrides={"implementation": "balanced_jax", "cuda_grad_precision": None}
    )
    assert eff_cleared.implementation == "balanced_jax" and eff_cleared.cuda_grad_precision is None

    # 5) CLI parsing & Request merging parity + conflict rejections
    cfg_file = tmp_path / "cfg_cgp.toml"
    cfg_file.write_text('version = 1\n[model]\nbackend = "af3"\n', encoding="utf-8")
    req_cli = cli._parse_argv_to_request([
        "run", "--config", str(cfg_file), "--output", str(tmp_path / "out_tf32"),
        "--implementation", "balanced_cuda", "--cuda-grad-precision", "tf32",
    ])
    assert req_cli.inputs["implementation"] == "balanced_cuda"
    assert req_cli.inputs["cuda_grad_precision"] == "tf32"
    merged_ov = api._merge_request_tier_and_mode_overrides(req_cli.inputs, req_cli.overrides)
    assert merged_ov is not None
    assert merged_ov["model"]["implementation"] == "balanced_cuda"
    assert merged_ov["model"]["cuda_grad_precision"] == "tf32"

    # Duplicate --cuda-grad-precision and --set model.cuda_grad_precision rejected at Stage 1 USAGE
    with pytest.raises(HallucinationLabError) as ei_dup:
        cli._parse_argv_to_request([
            "run", "--config", str(cfg_file), "--output", str(tmp_path / "out_dup"),
            "--implementation", "balanced_cuda", "--cuda-grad-precision", "tf32",
            "--set", 'model.cuda_grad_precision="tf32"',
        ])
    assert ei_dup.value.diagnostic.code == ErrorCode.USAGE
    assert ei_dup.value.diagnostic.field == "inputs.cuda_grad_precision"

    # Invalid CLI --cuda-grad-precision value rejected at Stage 1 USAGE
    with pytest.raises(HallucinationLabError) as ei_bad_cli:
        cli._parse_argv_to_request([
            "score", "--config", str(cfg_file), "--implementation", "balanced_cuda",
            "--cuda-grad-precision", "fp64",
        ])
    assert ei_bad_cli.value.diagnostic.code == ErrorCode.USAGE
    assert ei_bad_cli.value.diagnostic.field == "inputs.cuda_grad_precision"

    # CLI non-CUDA + --cuda-grad-precision rejected cleanly via resolve_config
    req_non_cuda = cli._parse_argv_to_request([
        "check", "--operation", "run", "--config", str(cfg_file),
        "--implementation", "balanced_jax", "--cuda-grad-precision", "tf32",
    ])
    merged_nc = api._merge_request_tier_and_mode_overrides(req_non_cuda.inputs, req_non_cuda.overrides)
    with pytest.raises(HallucinationLabError) as ei_nc:
        cfg_mod.resolve_config(config=_minimal_cfg_doc(), overrides=merged_nc, operation="run")
    assert ei_nc.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_nc.value.diagnostic.field == "model.cuda_grad_precision"


def test_v6_cuda_grad_precision_adapter_factory_ekp_and_truthful_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AF3Adapter.from_weights/__init__ wire grad_precision truthfully and reject non-CUDA before loading."""
    from hallucination_lab.core import af3_adapter as adapter_mod
    from hallucination_lab.core import engine as engine_mod
    from hallucination_lab.core import sbp_cuda_fast as scf

    pol_bal = PrecisionPolicy.balanced_af3()
    pol_nat = PrecisionPolicy.native_af3()
    bundle = _fake_bundle(tmp_path)
    load_calls: list[dict[str, Any]] = []
    created_rt_precisions: list[GradPrecision] = []

    class _StubCudaRuntime:
        def __init__(self, b, *, msa_cap, deterministic, fwd_precision, grad_precision, allow_cuda_graph, template_gradient):
            self.bundle = b
            self.fwd_precision = fwd_precision
            self.grad_precision = grad_precision
            self.allow_cuda_graph = allow_cuda_graph
            self.template_gradient = template_gradient
            self._backward_calls = 0
            self._template_backward_ran_calls = 0
            created_rt_precisions.append(grad_precision)

        def cached_prefix_states(self):
            return ()

        def clear_prefix_cache(self):
            pass

        def close(self):
            pass

    def _fake_load_params(**kwargs):
        load_calls.append(kwargs)
        impl = kwargs.get("implementation")
        disable = kwargs.get("fast_cuda_disable_reason")
        use_bundle = bundle if (impl in ("balanced_cuda", "fast") and disable is None) else None
        return _dummy_loaded(
            kwargs["precision_policy"],
            bundle=use_bundle,
            fallback_reason=disable,
        )

    monkeypatch.setattr(adapter_mod, "load_af3_distogram_params", _fake_load_params)
    monkeypatch.setattr(scf, "SbpCudaFastRuntime", _StubCudaRuntime)

    # 1) Non-CUDA rejection MUST happen BEFORE loading multi-GB weights in from_weights
    for bad_impl, bad_pol in (("native", pol_nat), ("balanced_jax", pol_bal)):
        with pytest.raises(ValueError, match="cuda_grad_precision"):
            AF3Adapter.from_weights(
                tmp_path / "weights.bin",
                bad_pol,
                implementation=bad_impl,
                cuda_grad_precision="bf16",
            )
        with pytest.raises(ValueError, match="cuda_grad_precision"):
            AF3Adapter(
                _dummy_loaded(bad_pol),
                implementation=bad_impl,
                cuda_grad_precision="tf32",
            )
    assert len(load_calls) == 0

    # 2) from_weights forwards None, 'bf16', 'tf32', 'fp32' into real SbpCudaFastRuntime
    ad_none = AF3Adapter.from_weights(tmp_path / "w.bin", pol_bal, implementation="balanced_cuda", num_msa=16)
    ad_bf16 = AF3Adapter.from_weights(tmp_path / "w.bin", pol_bal, implementation="balanced_cuda", cuda_grad_precision="bf16", num_msa=16)
    ad_tf32 = AF3Adapter.from_weights(tmp_path / "w.bin", pol_bal, implementation="balanced_cuda", cuda_grad_precision="tf32", num_msa=16)
    ad_fp32 = AF3Adapter.from_weights(tmp_path / "w.bin", pol_bal, implementation="balanced_cuda", cuda_grad_precision="fp32", num_msa=16)
    assert created_rt_precisions == [
        GradPrecision.TF32,
        GradPrecision.BF16,
        GradPrecision.TF32,
        GradPrecision.FP32,
    ]

    # None vs explicit 'tf32' on balanced_cuda: identical effective_kernel_policy and hard-eval provenance
    assert ad_none.cuda_grad_precision == "tf32"
    assert ad_tf32.cuda_grad_precision == "tf32"
    assert ad_bf16.cuda_grad_precision == "bf16"
    assert ad_none.effective_kernel_policy == ad_tf32.effective_kernel_policy
    assert _adapter_provenance_key(ad_none) == _adapter_provenance_key(ad_tf32)
    assert _adapter_provenance_key(ad_none) != _adapter_provenance_key(ad_bf16)

    # TF32 / FP32: truthful EKP, dtype_profile, module_dtypes, and distinct hard-eval cache provenance
    ekp_tf32 = ad_tf32.effective_kernel_policy
    assert ekp_tf32["compute_backend"]["af3_trunk_backend"] == "sbp_cuda_r10_tf32_last_fp16_bf16_prefix"
    assert ekp_tf32["compute_backend"]["precision_semantics"] == "mixed_cuda_tf32_last_fp16_bf16_prefix"
    assert ekp_tf32["compute_backend"]["cuda_grad_precision"] == "TF32"
    assert ekp_tf32["execution"]["dtype_profile"] == "balanced_cuda_tf32_last_fp16_bf16_prefix_rtx4090"
    assert ekp_tf32["execution"]["module_dtypes"]["trunk_compute"] == "tf32_last_recycle_and_fp16_bf16_prefix_cuda"
    assert ekp_tf32["execution"]["actual_cuda_grad_precision"] == "tf32"
    assert _adapter_provenance_key(ad_tf32) != _adapter_provenance_key(ad_bf16)
    assert ad_fp32.effective_kernel_policy["compute_backend"]["cuda_grad_precision"] == "FP32"
    assert ad_fp32.effective_kernel_policy["execution"]["actual_cuda_grad_precision"] == "fp32"

    # 3) Init fallback to JAX MUST NOT fake TF32 in EKP, stats, or execution summary
    ad_tf32_fb = AF3Adapter.from_weights(
        tmp_path / "w.bin",
        pol_bal,
        implementation="balanced_cuda",
        cuda_grad_precision="tf32",
        fast_cuda_disable_reason="cuda_unavailable_test",
        num_msa=16,
    )
    assert ad_tf32_fb.fast_cuda_active is False
    assert ad_tf32_fb.cuda_grad_precision == "tf32"
    ekp_fb = ad_tf32_fb.effective_kernel_policy
    assert ekp_fb["compute_backend"]["fast_cuda_active"] is False
    assert "cuda_grad_precision" not in ekp_fb["compute_backend"]
    assert ekp_fb["execution"]["actual_implementation"] == "balanced_jax"
    assert ekp_fb["execution"]["actual_backend"] == "jax_xla_tokamax_triton_cublas"
    assert ekp_fb["execution"]["dtype_profile"] == "empirical_bf16_pr2_m2_rtx4090"
    assert ekp_fb["execution"]["module_dtypes"]["trunk_compute"] == "bfloat16"
    assert ekp_fb["execution"]["actual_cuda_grad_precision"] is None
    fce_fb = runtime.summarize_fast_cuda_execution(ad_tf32_fb)
    assert fce_fb is not None
    assert fce_fb["requested_cuda_grad_precision"] == "tf32"
    assert fce_fb["actual_cuda_grad_precision"] is None
    assert "cuda_grad_precision" not in fce_fb
    exec_fb = runtime.build_execution_summary(
        precision_tier="balanced",
        requested_implementation="balanced_cuda",
        execution_mode="auto",
        adapter=ad_tf32_fb,
        fast_cuda_execution=fce_fb,
        requested_cuda_grad_precision="tf32",
    )
    assert exec_fb["requested_cuda_grad_precision"] == "tf32"
    assert exec_fb["actual_cuda_grad_precision"] is None
    assert exec_fb["actual_implementation"] == "balanced_jax"
    assert exec_fb["fallback_occurred"] is True


def test_v6_cuda_grad_precision_in_memory_receipt_and_resume_integrity(tmp_path: Path) -> None:
    """In-memory receipts report truthful requested/actual precision; cross-precision resume is rejected."""
    import jax.numpy as jnp
    from hallucination_lab.contracts import DiffDeclaration, LossMetadata, LossOutput
    from hallucination_lab.core.optimizer import SGDOptimizer
    from hallucination_lab.core.pytree import pack_forward_output
    from hallucination_lab.core.schedule import constant_schedule

    pol_bal = PrecisionPolicy.balanced_af3()
    prepared, _, _ = _make_v6_prepared(policy=pol_bal)
    sched = constant_schedule(total_steps=2, recycle_count=0)
    bundle = _fake_bundle(tmp_path)

    class _PrecisionCudaStubAdapter:
        def __init__(self, cgp: str) -> None:
            self.precision_policy = pol_bal
            self.precision_tier = "balanced"
            self.implementation = "balanced_cuda"
            self.execution_mode = "auto"
            self.compute_backend = "pr2_m2"
            self.cuda_grad_precision = cgp
            self.msa_sampling = "af3"
            self.num_msa = 16
            self.fast_cuda_active = True
            self.model_digest = "7" * 64
            self.weights_digest = "8" * 64
            self._cuda_calls = 0
            self._fb_calls = 0
            self._fb_counts: dict[str, int] = {}
            prof = cuda_profile_for_implementation("balanced_cuda", grad_precision=cgp, deterministic=True)
            self.effective_kernel_policy = build_af3_effective_kernel_policy_from_precision(
                pol_bal,
                compute_backend="pr2_m2",
                execution_mode="auto",
                implementation="balanced_cuda",
                fast_cuda_info=build_fast_cuda_policy_info(bundle, profile=prof),
            )

        def forward(self, feats_s, atom_map_s, identity_s, recycles, rng_key, *, recycle_grad_mode="last_only", return_aux_embeddings=False):
            if return_aux_embeddings:
                self._fb_calls += 1
                k = "return_aux_embeddings_unsupported_by_fast_cuda"
                self._fb_counts[k] = self._fb_counts.get(k, 0) + 1
            else:
                self._cuda_calls += 1
            nt = feats_s.num_tokens
            logits = jnp.broadcast_to(
                jnp.sum(feats_s.aatype_feat[:nt, :20], axis=-1, keepdims=True)[:, None, :],
                (nt, nt, 64),
            ).astype(jnp.float32)
            return _make_state_fwd_out(
                state_id=feats_s.state_id,
                logits=logits,
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
            )

        def _pack_aux_cached_from_static(self, static_s, topo_s, **kwargs):
            return {"state_id": static_s.state_id}

        def _pack_atom_cached(self, atom_map_s, **kwargs):
            return {"atom_bucket": int(atom_map_s.atom_bucket)}

        def _pack_identity_cached(self, identity_s, **kwargs):
            return {"asym": jnp.asarray(identity_s.asym_id, dtype=jnp.int32)}

        def _forward_prepacked_diff(
            self, *, diff, aux, atoms, identity, static_s, topo_s, atom_map_s, identity_s,
            msa_query_grad, feats_diff_declaration, recycles, rng_key,
            recycle_grad_mode="last_only", return_aux_embeddings=False,
            detached_prefix_in=None, detached_prefix_out=None,
        ):
            if return_aux_embeddings:
                self._fb_calls += 1
                k = "return_aux_embeddings_unsupported_by_fast_cuda"
                self._fb_counts[k] = self._fb_counts.get(k, 0) + 1
            else:
                self._cuda_calls += 1
            nt = int(topo_s.num_tokens)
            logits = jnp.broadcast_to(
                jnp.sum(diff.aatype_feat[:nt, :20], axis=-1, keepdims=True)[:, None, :],
                (nt, nt, 64),
            ).astype(jnp.float32)
            return pack_forward_output(
                _make_state_fwd_out(
                    state_id=topo_s.state_id,
                    logits=logits,
                    topology_digest=topo_s.topology_digest,
                    atom_map_digest=atom_map_s.atom_map_digest,
                    identity_digest=identity_s.identity_digest,
                    precision_policy_digest=self.precision_policy.policy_digest,
                    recycles=recycles,
                    recycle_grad_mode=recycle_grad_mode,
                )
            )

        def fast_cuda_execution_stats(self) -> dict[str, Any]:
            return {
                "fast_cuda_configured": True,
                "requested_implementation": "balanced_cuda",
                "requested_cuda_grad_precision": self.cuda_grad_precision,
                "init_fallback_reason": None,
                "cuda_calls": self._cuda_calls,
                "runtime_jax_fallback_calls": self._fb_calls,
                "runtime_fallback_counts": dict(self._fb_counts),
                "cuda_prefix_precision": "FP16_BF16",
                "cuda_grad_precision": self.cuda_grad_precision.upper(),
                "cuda_allow_graph": True,
                "cuda_template_gradient": True,
            }

    class _SimpleLoss:
        metadata = LossMetadata(
            loss_id="test.v6.cgp.inmem", loss_version="1.0.0", params={},
            term_descriptions={"t0": "t0"}, comparability_scope="test.v6.cgp.inmem",
            direction="minimize", diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
        def compute(self, loss_input):
            s0 = next(iter(loss_input.states.values()))
            v = jnp.mean(s0.distogram.logits ** 2).astype(jnp.float32)
            return LossOutput(total_loss=v, terms={"t0": v}, metadata=self.metadata)

    class _StopAfterStep1:
        def on_commit(self, *a, **kw): pass
        def on_step(self, *a, **kw): pass
        def on_checkpoint(self, *a, **kw): pass
        def poll_control(self, loop_state):
            return "stop" if loop_state.step_index >= 1 else "continue"

    loss_fn = _SimpleLoss()
    opt = SGDOptimizer(learning_rate=0.1)
    ad_tf32 = _PrecisionCudaStubAdapter("tf32")
    ad_bf16 = _PrecisionCudaStubAdapter("bf16")

    # 1) Active TF32 run_in_memory records requested='tf32' and actual='tf32'
    res_tf32 = api.run_in_memory(
        problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        optimizer=opt, adapter=ad_tf32,
        config=cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision="tf32", num_msa=16),
        hooks=_StopAfterStep1(),
    )
    ex_ok = res_tf32.receipt.payload["execution"]
    fce_ok = res_tf32.receipt.payload["fast_cuda_execution"]
    assert ex_ok["requested_cuda_grad_precision"] == "tf32"
    assert ex_ok["actual_cuda_grad_precision"] == "tf32"
    assert fce_ok["requested_cuda_grad_precision"] == "tf32"
    assert fce_ok["actual_cuda_grad_precision"] == "tf32"
    assert fce_ok["cuda_grad_precision"] == "TF32"

    # 2) Pure runtime JAX fallback MUST NOT fake actual='tf32' in receipt
    res_fb = api.run_in_memory(
        problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        optimizer=opt, adapter=ad_tf32,
        config=cfg_mod.RunConfig(
            implementation="balanced_cuda", cuda_grad_precision="tf32", num_msa=16, return_aux_embeddings=True
        ),
        initial_loop_state=res_tf32.engine_result.final_loop_state,
        parent_history=res_tf32.commit_history,
    )
    ex_fb = res_fb.receipt.payload["execution"]
    fce_fb = res_fb.receipt.payload["fast_cuda_execution"]
    assert ex_fb["requested_cuda_grad_precision"] == "tf32"
    assert ex_fb["actual_cuda_grad_precision"] is None
    assert ex_fb["fallback_occurred"] is True
    assert fce_fb["actual_cuda_grad_precision"] is None
    assert "cuda_grad_precision" not in fce_fb

    # 3) Mismatched adapter precision rejected on both normal run (CONTRACT) and resume (INTEGRITY)
    with pytest.raises(HallucinationLabError) as ei_norm:
        api.run_in_memory(
            problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
            optimizer=opt, adapter=ad_bf16,
            config=cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision="tf32", num_msa=16),
        )
    assert ei_norm.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_norm.value.diagnostic.field == "adapter.cuda_grad_precision"

    with pytest.raises(HallucinationLabError) as ei_res:
        api.run_in_memory(
            problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
            optimizer=opt, adapter=ad_bf16,
            config=cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision="tf32", num_msa=16),
            initial_loop_state=res_tf32.engine_result.final_loop_state,
            parent_history=res_tf32.commit_history,
        )
    assert ei_res.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_res.value.diagnostic.field == "adapter.cuda_grad_precision"

    # 4) Snapshot compatibility: legacy omitted/None BF16 snapshots NEVER misinterpreted as TF32!
    def _compat_for(
        cgp: str | None,
        *,
        active: bool = True,
        legacy_omit_cgp: bool = False,
        legacy_omit_impl: bool = False,
        impl: str = "balanced_cuda",
    ) -> dict[str, Any]:
        eff_prof_cgp = "bf16" if (cgp is None and legacy_omit_cgp) else cgp
        if impl in CUDA_IMPLEMENTATIONS:
            prof = cuda_profile_for_implementation(impl, grad_precision=eff_prof_cgp, deterministic=True)
            info = (
                build_fast_cuda_policy_info(bundle, profile=prof)
                if active
                else build_fast_cuda_policy_info(None, fallback_reason="cuda_unavailable_test")
            )
        else:
            info = None
        ekp = build_af3_effective_kernel_policy_from_precision(
            pol_bal, compute_backend="pr2_m2", execution_mode="auto",
            implementation=impl, fast_cuda_info=info,
        )
        model_meta: dict[str, Any] = {
            "backend": "af3", "model_name": None, "num_msa": 16, "msa_sampling": "af3",
            "msa_selection_digests": {"s0": "9" * 64}, "precision_tier": "balanced",
            "execution_mode": "auto", "compute_backend": "pr2_m2",
            "model_digest": "7" * 64, "weights_digest": "8" * 64, "effective_kernel_policy": ekp,
        }
        if not legacy_omit_impl:
            model_meta["implementation"] = impl
        if impl in CUDA_IMPLEMENTATIONS and not legacy_omit_cgp:
            model_meta["cuda_grad_precision"] = cgp
        return {
            "schema_version": SCHEMA_VERSION, "package_version": "0.1.0", "code_digest": "a" * 64,
            "environment": runtime.collect_required_environment_identity(),
            "config_digest": "b" * 64, "problem_digest": "c" * 64, "space_digest": "d" * 64,
            "alphabet_digest": "e" * 64, "precision_policy_digest": pol_bal.policy_digest,
            "eval_protocol_digest": "f" * 64, "schedule_spec_digest": "1" * 64,
            "total_steps": 2, "root_seed": 0, "eval_seed": 0,
            "model": model_meta, "extensions": {},
        }

    # Legacy omitted-precision BF16 snapshot matches explicit 'bf16', and MUST REJECT new default 'tf32'!
    runtime._verify_compatibility_dict(
        _compat_for(None, legacy_omit_cgp=True),
        _compat_for("bf16"),
        field_prefix="snapshot.compatibility",
    )
    runtime._verify_compatibility_dict(
        _compat_for(None, active=False, legacy_omit_cgp=True),
        _compat_for("bf16", active=False),
        field_prefix="snapshot.compatibility",
    )
    with pytest.raises(HallucinationLabError) as ei_leg_active:
        runtime._verify_compatibility_dict(
            _compat_for(None, legacy_omit_cgp=True),
            _compat_for("tf32"),
            field_prefix="snapshot.compatibility",
        )
    assert ei_leg_active.value.diagnostic.code == ErrorCode.INTEGRITY
    with pytest.raises(HallucinationLabError) as ei_leg_fb:
        runtime._verify_compatibility_dict(
            _compat_for(None, active=False, legacy_omit_cgp=True),
            _compat_for("tf32", active=False),
            field_prefix="snapshot.compatibility",
        )
    assert ei_leg_fb.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_leg_fb.value.diagnostic.field == "snapshot.compatibility.model.cuda_grad_precision"

    # Legacy M3 balanced snapshot (omitting implementation -> balanced_jax) MUST REJECT new default balanced_cuda!
    with pytest.raises(HallucinationLabError) as ei_leg_m3:
        runtime._verify_compatibility_dict(
            _compat_for(None, impl="balanced_jax", legacy_omit_impl=True, legacy_omit_cgp=True),
            _compat_for("tf32", impl="balanced_cuda"),
            field_prefix="snapshot.compatibility",
        )
    assert ei_leg_m3.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_leg_m3.value.diagnostic.field == "snapshot.compatibility.model.implementation"

    # New v7 adapter identity ALWAYS explicitly serializes cuda_grad_precision (never omits tf32/bf16)
    assert runtime._collect_adapter_identity(ad_tf32)["cuda_grad_precision"] == "tf32"
    assert runtime._collect_adapter_identity(ad_bf16)["cuda_grad_precision"] == "bf16"

    # Active bf16 vs tf32 and tf32 vs fp32 MUST reject via existing effective_kernel_policy INTEGRITY check
    for a, b in (("bf16", "tf32"), ("tf32", "bf16"), ("tf32", "fp32")):
        with pytest.raises(HallucinationLabError) as ei_c:
            runtime._verify_compatibility_dict(_compat_for(a), _compat_for(b), field_prefix="snapshot.compatibility")
        assert ei_c.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_c.value.diagnostic.field == "snapshot.compatibility.model.effective_kernel_policy"
    # Even when both adapters fell back to JAX, requested precision mismatch MUST still reject
    with pytest.raises(HallucinationLabError) as ei_cfb:
        runtime._verify_compatibility_dict(
            _compat_for("bf16", active=False),
            _compat_for("tf32", active=False),
            field_prefix="snapshot.compatibility",
        )
    assert ei_cfb.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_cfb.value.diagnostic.field == "snapshot.compatibility.model.cuda_grad_precision"


def test_v6_cuda_grad_precision_no_weights_resume_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Host-only no-weights check(resume) derives TF32 EKP accurately and rejects EKP mismatch."""
    import hashlib
    import json
    import jax.numpy as jnp
    from hallucination_lab.contracts import (
        ExtensionBindings,
        ExtensionRef,
        Request,
        sha256_canonical_json,
    )
    from hallucination_lab.core import sbp_cuda_fast as scf
    from hallucination_lab.core.pytree import pack_forward_output

    # Create a tiny cross-process locatable loss module under tmp_path
    mod_name = f"tmp_cgp_probe_loss_{abs(hash(str(tmp_path))) % 100000}"
    (tmp_path / f"{mod_name}.py").write_text(
        "import jax.numpy as jnp\n"
        "from hallucination_lab.contracts import DiffDeclaration, LossMetadata, LossOutput\n"
        "class ProbeLoss:\n"
        "    metadata = LossMetadata(\n"
        "        loss_id='test.v6.cgp.probe', loss_version='1.0.0', params={},\n"
        "        term_descriptions={'t0': 't0'}, comparability_scope='test.v6.cgp.probe',\n"
        "        direction='minimize', diff_declaration=DiffDeclaration(diff_kind='analytic'),\n"
        "    )\n"
        "    def compute(self, loss_input):\n"
        "        s0 = next(iter(loss_input.states.values()))\n"
        "        v = jnp.mean(s0.distogram.logits ** 2).astype(jnp.float32)\n"
        "        return LossOutput(total_loss=v, terms={'t0': v}, metadata=self.metadata)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    pol_bal = PrecisionPolicy.balanced_af3()
    bundle = _fake_bundle(tmp_path)
    weights_stub = tmp_path / "dummy_weights.bin"
    weights_stub.write_bytes(b"stub")

    # Ensure host-only probe resolves the same fake verified bundle
    monkeypatch.setattr(scf, "try_resolve_verified_bundle", lambda *a, **kw: (bundle, None))

    prof_tf32 = cuda_profile_for_implementation("balanced_cuda", grad_precision="tf32", deterministic=True)
    ekp_tf32 = build_af3_effective_kernel_policy_from_precision(
        pol_bal, compute_backend="pr2_m2", execution_mode="auto",
        implementation="balanced_cuda",
        fast_cuda_info=build_fast_cuda_policy_info(bundle, profile=prof_tf32),
    )

    class _PersistTf32Adapter:
        precision_policy = pol_bal
        precision_tier = "balanced"
        implementation = "balanced_cuda"
        execution_mode = "auto"
        compute_backend = "pr2_m2"
        cuda_grad_precision = "tf32"
        msa_sampling = "af3"
        num_msa = 16
        fast_cuda_active = True
        model_digest = "a" * 64
        weights_digest = "b" * 64
        effective_kernel_policy = ekp_tf32

        def __init__(self) -> None:
            self._cuda_calls = 0

        def forward(self, feats_s, atom_map_s, identity_s, recycles, rng_key, *, recycle_grad_mode="last_only", return_aux_embeddings=False):
            self._cuda_calls += 1
            nt = feats_s.num_tokens
            logits = jnp.broadcast_to(
                jnp.sum(feats_s.aatype_feat[:nt, :20], axis=-1, keepdims=True)[:, None, :],
                (nt, nt, 64),
            ).astype(jnp.float32)
            return _make_state_fwd_out(
                state_id=feats_s.state_id,
                logits=logits,
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                recycles=recycles,
                recycle_grad_mode=recycle_grad_mode,
            )

        def _pack_aux_cached_from_static(self, static_s, topo_s, **kwargs):
            return {"state_id": static_s.state_id}

        def _pack_atom_cached(self, atom_map_s, **kwargs):
            return {"atom_bucket": int(atom_map_s.atom_bucket)}

        def _pack_identity_cached(self, identity_s, **kwargs):
            return {"asym": jnp.asarray(identity_s.asym_id, dtype=jnp.int32)}

        def _forward_prepacked_diff(
            self, *, diff, aux, atoms, identity, static_s, topo_s, atom_map_s, identity_s,
            msa_query_grad, feats_diff_declaration, recycles, rng_key,
            recycle_grad_mode="last_only", return_aux_embeddings=False,
            detached_prefix_in=None, detached_prefix_out=None,
        ):
            self._cuda_calls += 1
            nt = int(topo_s.num_tokens)
            logits = jnp.broadcast_to(
                jnp.sum(diff.aatype_feat[:nt, :20], axis=-1, keepdims=True)[:, None, :],
                (nt, nt, 64),
            ).astype(jnp.float32)
            return pack_forward_output(
                _make_state_fwd_out(
                    state_id=topo_s.state_id,
                    logits=logits,
                    topology_digest=topo_s.topology_digest,
                    atom_map_digest=atom_map_s.atom_map_digest,
                    identity_digest=identity_s.identity_digest,
                    precision_policy_digest=self.precision_policy.policy_digest,
                    recycles=recycles,
                    recycle_grad_mode=recycle_grad_mode,
                )
            )

        def fast_cuda_execution_stats(self) -> dict[str, Any]:
            return {
                "fast_cuda_configured": True,
                "requested_implementation": "balanced_cuda",
                "requested_cuda_grad_precision": "tf32",
                "init_fallback_reason": None,
                "cuda_calls": self._cuda_calls,
                "runtime_jax_fallback_calls": 0,
                "runtime_fallback_counts": {},
                "cuda_prefix_precision": "FP16_BF16",
                "cuda_grad_precision": "TF32",
                "cuda_allow_graph": True,
                "cuda_template_gradient": True,
            }

    cfg_doc = _minimal_cfg_doc(implementation="balanced_cuda")
    cfg_doc["model"]["num_msa"] = 16
    cfg_doc["model"]["weights_path"] = str(weights_stub)
    cfg_doc["model"]["cuda_grad_precision"] = "tf32"
    cfg_doc["loss"] = {"id": "test.v6.cgp.probe", "version": "1.0.0"}
    cfg_doc["schedule"] = {"kind": "constant", "total_steps": 2}

    exts = ExtensionBindings(
        opt_loss=ExtensionRef(spec=f"{mod_name}:ProbeLoss"),
        eval_loss=ExtensionRef(spec=f"{mod_name}:ProbeLoss"),
        optimizer=ExtensionRef(spec="hallucination_lab.core.optimizer:SGDOptimizer"),
    )
    run_dir = tmp_path / "tf32_run"
    rec = api.run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg_doc),
        extensions=exts,
        adapter=_PersistTf32Adapter(),
        on_run_started=lambda _rid, rdir: api.checkpoint(
            Request(operation="checkpoint", inputs={"run_dir": str(rdir)})
        ),
    )
    assert rec.request_status.value == "DONE"

    # Find confirmed snapshot & verify manifest provenance recorded truthful TF32 fields
    ptr_path = run_dir / "current.json"
    ptr_doc = json.loads(ptr_path.read_text(encoding="utf-8"))
    man_path = run_dir / ptr_doc["manifest_relpath"]
    man_doc = json.loads(man_path.read_text(encoding="utf-8"))
    prov_doc = man_doc["provenance"]
    assert prov_doc["model"]["requested_cuda_grad_precision"] == "tf32"
    assert prov_doc["model"]["actual_cuda_grad_precision"] == "tf32"
    snap_id = man_doc["artifacts"]["snapshots"][-1]["snapshot_id"]

    # 1) Host-only no-weights check(resume) (adapter=None) MUST PASS for TF32 snapshot
    chk_rec = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "resume", "run_dir": str(run_dir), "snapshot_id": snap_id},
        ),
        extensions=exts,
        adapter=None,
    )
    assert chk_rec.payload["ok"] is True

    # 2) If saved snapshot EKP disagrees (claims BF16 while config/probe is TF32), no-weights probe MUST reject INTEGRITY
    prof_bf16 = cuda_profile_for_implementation("balanced_cuda", grad_precision="bf16", deterministic=True)
    ekp_bf16 = build_af3_effective_kernel_policy_from_precision(
        pol_bal, compute_backend="pr2_m2", execution_mode="auto",
        implementation="balanced_cuda",
        fast_cuda_info=build_fast_cuda_policy_info(bundle, profile=prof_bf16),
    )
    snap_path = run_dir / "snapshots" / snap_id / "snapshot.json"
    snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
    snap_doc["compatibility"]["model"]["effective_kernel_policy"] = ekp_bf16
    snap_body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    snap_doc["integrity_digest"] = sha256_canonical_json(snap_body)
    snap_bytes = (json.dumps(snap_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
    snap_path.write_bytes(snap_bytes)
    new_snap_sha = hashlib.sha256(snap_bytes).hexdigest()
    for se in man_doc["artifacts"]["snapshots"]:
        if se["snapshot_id"] == snap_id:
            se["manifest_sha256"] = new_snap_sha
            se["integrity_digest"] = snap_doc["integrity_digest"]
    man_bytes = (json.dumps(man_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
    man_path.write_bytes(man_bytes)
    ptr_doc["manifest_sha256"] = hashlib.sha256(man_bytes).hexdigest()
    ptr_path.write_text(json.dumps(ptr_doc, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(HallucinationLabError) as ei_probe:
        api.check(
            Request(
                operation="check",
                inputs={"target_operation": "resume", "run_dir": str(run_dir), "snapshot_id": snap_id},
            ),
            extensions=exts,
            adapter=None,
        )
    assert ei_probe.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_probe.value.diagnostic.field == "snapshot.compatibility.model.effective_kernel_policy"


def test_v6_precision_repair_unified_identity_simultaneous_switch_and_policy_only_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fix #1: Unified precision identity across engine cache/resume, fallback, and policy-only no-weights probe."""
    import json
    import jax.numpy as jnp
    from hallucination_lab.contracts import (
        DiffDeclaration,
        ExtensionBindings,
        ExtensionRef,
        LossMetadata,
        LossOutput,
        Request,
    )
    from hallucination_lab.core import sbp_cuda_fast as scf
    from hallucination_lab.core.engine import _adapter_execution_identity_digest
    from hallucination_lab.core.optimizer import SGDOptimizer
    from hallucination_lab.core.pytree import pack_forward_output
    from hallucination_lab.core.schedule import constant_schedule
    from hallucination_lab.results import HardEvalDedupCache

    pol_bal = PrecisionPolicy.balanced_af3()
    prepared, _, _ = _make_v6_prepared(policy=pol_bal)
    sched = constant_schedule(total_steps=2, recycle_count=0)
    bundle = _fake_bundle(tmp_path)
    monkeypatch.setattr(scf, "try_resolve_verified_bundle", lambda *a, **kw: (bundle, None))

    def _ekp(cgp: str) -> dict[str, Any]:
        prof = cuda_profile_for_implementation("balanced_cuda", grad_precision=cgp, deterministic=True)
        return build_af3_effective_kernel_policy_from_precision(
            pol_bal, compute_backend="pr2_m2", execution_mode="auto",
            implementation="balanced_cuda",
            fast_cuda_info=build_fast_cuda_policy_info(bundle, profile=prof),
        )

    class _InjectedAdapter:
        def __init__(self, cgp: str, *, expose_attr: bool = True, active: bool = True) -> None:
            self.precision_policy = pol_bal
            self.precision_tier = "balanced"
            self.implementation = "balanced_cuda"
            self.execution_mode = "auto"
            self.compute_backend = "pr2_m2"
            if expose_attr:
                self.cuda_grad_precision = cgp
            self.msa_sampling = "af3"
            self.num_msa = 16
            self.fast_cuda_active = active
            self.model_digest = "7" * 64
            self.weights_digest = "8" * 64
            self._cuda_calls = 0
            self.effective_kernel_policy = (
                _ekp(cgp)
                if active
                else build_af3_effective_kernel_policy_from_precision(
                    pol_bal, compute_backend="pr2_m2", execution_mode="auto",
                    implementation="balanced_cuda",
                    fast_cuda_info=build_fast_cuda_policy_info(None, fallback_reason="cuda_unavailable_test"),
                )
            )

        def forward(self, feats_s, atom_map_s, identity_s, recycles, rng_key, *, recycle_grad_mode="last_only", return_aux_embeddings=False):
            self._cuda_calls += 1
            nt = feats_s.num_tokens
            logits = jnp.broadcast_to(
                jnp.sum(feats_s.aatype_feat[:nt, :20], axis=-1, keepdims=True)[:, None, :],
                (nt, nt, 64),
            ).astype(jnp.float32)
            return _make_state_fwd_out(
                state_id=feats_s.state_id, logits=logits,
                topology_digest=feats_s.topology_digest, atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                recycles=recycles, recycle_grad_mode=recycle_grad_mode,
            )

        def _pack_aux_cached_from_static(self, static_s, topo_s, **kwargs):
            return {"state_id": static_s.state_id}

        def _pack_atom_cached(self, atom_map_s, **kwargs):
            return {"atom_bucket": int(atom_map_s.atom_bucket)}

        def _pack_identity_cached(self, identity_s, **kwargs):
            return {"asym": jnp.asarray(identity_s.asym_id, dtype=jnp.int32)}

        def _forward_prepacked_diff(
            self, *, diff, aux, atoms, identity, static_s, topo_s, atom_map_s, identity_s,
            msa_query_grad, feats_diff_declaration, recycles, rng_key,
            recycle_grad_mode="last_only", return_aux_embeddings=False,
            detached_prefix_in=None, detached_prefix_out=None,
        ):
            self._cuda_calls += 1
            nt = int(topo_s.num_tokens)
            logits = jnp.broadcast_to(
                jnp.sum(diff.aatype_feat[:nt, :20], axis=-1, keepdims=True)[:, None, :],
                (nt, nt, 64),
            ).astype(jnp.float32)
            return pack_forward_output(
                _make_state_fwd_out(
                    state_id=topo_s.state_id, logits=logits,
                    topology_digest=topo_s.topology_digest, atom_map_digest=atom_map_s.atom_map_digest,
                    identity_digest=identity_s.identity_digest,
                    precision_policy_digest=self.precision_policy.policy_digest,
                    recycles=recycles, recycle_grad_mode=recycle_grad_mode,
                )
            )

        def fast_cuda_execution_stats(self) -> dict[str, Any]:
            return {
                "fast_cuda_configured": self.fast_cuda_active,
                "requested_implementation": "balanced_cuda",
                "init_fallback_reason": None if self.fast_cuda_active else "cuda_unavailable_test",
                "cuda_calls": self._cuda_calls if self.fast_cuda_active else 0,
                "runtime_jax_fallback_calls": 0 if self.fast_cuda_active else self._cuda_calls,
                "runtime_fallback_counts": {},
                **({"cuda_prefix_precision": "FP16_BF16", "cuda_grad_precision": self.effective_kernel_policy["compute_backend"]["cuda_grad_precision"]} if self.fast_cuda_active else {}),
            }

    class _SimpleLoss:
        metadata = LossMetadata(
            loss_id="test.v6.repair.id", loss_version="1.0.0", params={},
            term_descriptions={"t0": "t0"}, comparability_scope="test.v6.repair.id",
            direction="minimize", diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
        def compute(self, loss_input):
            s0 = next(iter(loss_input.states.values()))
            v = jnp.mean(s0.distogram.logits ** 2).astype(jnp.float32)
            return LossOutput(total_loss=v, terms={"t0": v}, metadata=self.metadata)

    class _StopAfterStep1:
        def on_commit(self, *a, **kw): pass
        def on_step(self, *a, **kw): pass
        def on_checkpoint(self, *a, **kw): pass
        def poll_control(self, loop_state):
            return "stop" if loop_state.step_index >= 1 else "continue"

    # 1A) Injected active AND init-fallback BF16 vs TF32 adapters produce distinct provenance keys & exec digests
    ad_tf32 = _InjectedAdapter("tf32", expose_attr=True, active=True)
    ad_bf16 = _InjectedAdapter("bf16", expose_attr=True, active=True)
    ad_fb_tf32 = _InjectedAdapter("tf32", expose_attr=True, active=False)
    ad_fb_bf16 = _InjectedAdapter("bf16", expose_attr=True, active=False)
    assert _adapter_provenance_key(ad_tf32) != _adapter_provenance_key(ad_bf16)
    assert _adapter_execution_identity_digest(ad_tf32) != _adapter_execution_identity_digest(ad_bf16)
    assert _adapter_provenance_key(ad_fb_tf32) != _adapter_provenance_key(ad_fb_bf16)
    assert _adapter_execution_identity_digest(ad_fb_tf32) != _adapter_execution_identity_digest(ad_fb_bf16)

    # Hard-eval dedup cache MUST NOT hit across injected TF32 -> BF16 adapters
    loss_fn = _SimpleLoss()
    cand = api.build_candidate_from_var_seqs(prepared, {"v0": "AA"})
    shared_cache = HardEvalDedupCache()
    s1 = api.score_candidate(
        problem=prepared, candidate=cand, eval_loss_fn=loss_fn, adapter=ad_tf32,
        config=cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision="tf32", num_msa=16),
        hard_eval_cache=shared_cache,
    )
    s2 = api.score_candidate(
        problem=prepared, candidate=cand, eval_loss_fn=loss_fn, adapter=ad_bf16,
        config=cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision="bf16", num_msa=16),
        hard_eval_cache=shared_cache,
    )
    assert s1.candidate_eval.cache_hit is False
    assert s2.candidate_eval.cache_hit is False

    # 1B) Simultaneous switch of BOTH config AND adapter (TF32 parent -> BF16 config + BF16 adapter) MUST reject!
    opt = SGDOptimizer(learning_rate=0.1)
    res_parent_tf32 = api.run_in_memory(
        problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        optimizer=opt, adapter=ad_tf32,
        config=cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision="tf32", num_msa=16),
        hooks=_StopAfterStep1(),
    )
    with pytest.raises(HallucinationLabError) as ei_both:
        api.run_in_memory(
            problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
            optimizer=opt, adapter=ad_bf16,
            config=cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision="bf16", num_msa=16),
            initial_loop_state=res_parent_tf32.engine_result.final_loop_state,
            parent_history=res_parent_tf32.commit_history,
        )
    assert ei_both.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_both.value.diagnostic.field == "initial_loop_state.adapter_identity_digest"

    # Same simultaneous switch on init-fallback adapters (TF32 fallback parent -> BF16 fallback child) MUST also reject!
    res_parent_fb = api.run_in_memory(
        problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        optimizer=opt, adapter=ad_fb_tf32,
        config=cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision="tf32", num_msa=16),
        hooks=_StopAfterStep1(),
    )
    with pytest.raises(HallucinationLabError) as ei_both_fb:
        api.run_in_memory(
            problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
            optimizer=opt, adapter=ad_fb_bf16,
            config=cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision="bf16", num_msa=16),
            initial_loop_state=res_parent_fb.engine_result.final_loop_state,
            parent_history=res_parent_fb.commit_history,
        )
    assert ei_both_fb.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_both_fb.value.diagnostic.field == "initial_loop_state.adapter_identity_digest"

    # 1C) Policy-only TF32 adapter (omits .cuda_grad_precision attr, EKP declares TF32) -> no-weights probe ACCEPTS!
    mod_name = f"tmp_cgp_ekponly_{abs(hash(str(tmp_path))) % 100000}"
    (tmp_path / f"{mod_name}.py").write_text(
        "import jax.numpy as jnp\n"
        "from hallucination_lab.contracts import DiffDeclaration, LossMetadata, LossOutput\n"
        "class PolicyOnlyLoss:\n"
        "    metadata = LossMetadata(\n"
        "        loss_id='test.v6.cgp.ekponly', loss_version='1.0.0', params={},\n"
        "        term_descriptions={'t0': 't0'}, comparability_scope='test.v6.cgp.ekponly',\n"
        "        direction='minimize', diff_declaration=DiffDeclaration(diff_kind='analytic'),\n"
        "    )\n"
        "    def compute(self, loss_input):\n"
        "        s0 = next(iter(loss_input.states.values()))\n"
        "        v = jnp.mean(s0.distogram.logits ** 2).astype(jnp.float32)\n"
        "        return LossOutput(total_loss=v, terms={'t0': v}, metadata=self.metadata)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    weights_stub = tmp_path / "w_ekponly.bin"
    weights_stub.write_bytes(b"stub")
    cfg_doc = _minimal_cfg_doc(implementation="balanced_cuda")
    cfg_doc["model"]["num_msa"] = 16
    cfg_doc["model"]["weights_path"] = str(weights_stub)
    cfg_doc["model"]["cuda_grad_precision"] = "tf32"
    cfg_doc["loss"] = {"id": "test.v6.cgp.ekponly", "version": "1.0.0"}
    cfg_doc["schedule"] = {"kind": "constant", "total_steps": 2}
    exts = ExtensionBindings(
        opt_loss=ExtensionRef(spec=f"{mod_name}:PolicyOnlyLoss"),
        eval_loss=ExtensionRef(spec=f"{mod_name}:PolicyOnlyLoss"),
        optimizer=ExtensionRef(spec="hallucination_lab.core.optimizer:SGDOptimizer"),
    )
    ad_policy_only_tf32 = _InjectedAdapter("tf32", expose_attr=False, active=True)
    assert not hasattr(ad_policy_only_tf32, "cuda_grad_precision")
    run_dir = tmp_path / "run_ekponly_tf32"
    rec = api.run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg_doc),
        extensions=exts,
        adapter=ad_policy_only_tf32,
        on_run_started=lambda _rid, rdir: api.checkpoint(
            Request(operation="checkpoint", inputs={"run_dir": str(rdir)})
        ),
    )
    assert rec.request_status.value == "DONE"
    ptr_doc = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man_doc = json.loads((run_dir / ptr_doc["manifest_relpath"]).read_text(encoding="utf-8"))
    snap_id = man_doc["artifacts"]["snapshots"][-1]["snapshot_id"]
    snap_doc = json.loads((run_dir / "snapshots" / snap_id / "snapshot.json").read_text(encoding="utf-8"))
    assert snap_doc["compatibility"]["model"]["cuda_grad_precision"] == "tf32"

    # Host-only no-weights check(resume) (adapter=None) MUST ACCEPT this same-policy snapshot
    chk = api.check(
        Request(
            operation="check",
            inputs={"target_operation": "resume", "run_dir": str(run_dir), "snapshot_id": snap_id},
        ),
        extensions=exts,
        adapter=None,
    )
    assert chk.payload["ok"] is True


def test_v6_precision_repair_strict_snapshot_type_sanitization_and_zero_call_actual_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fix #2 & #3: Strict snapshot precision validation with zero raw echo, and zero-call actual precision is None."""
    import json
    import jax.numpy as jnp
    from hallucination_lab.contracts import (
        ExtensionBindings,
        ExtensionRef,
        Request,
        receipt_to_dict,
    )
    from hallucination_lab.core import sbp_cuda_fast as scf
    from hallucination_lab.core.pytree import pack_forward_output

    pol_bal = PrecisionPolicy.balanced_af3()
    bundle = _fake_bundle(tmp_path)
    ekp_bf16 = build_af3_effective_kernel_policy_from_precision(
        pol_bal, compute_backend="pr2_m2", execution_mode="auto", implementation="balanced_cuda",
        fast_cuda_info=build_fast_cuda_policy_info(bundle, profile=cuda_profile_for_implementation("balanced_cuda", grad_precision="bf16")),
    )
    ekp_tf32 = build_af3_effective_kernel_policy_from_precision(
        pol_bal, compute_backend="pr2_m2", execution_mode="auto", implementation="balanced_cuda",
        fast_cuda_info=build_fast_cuda_policy_info(bundle, profile=cuda_profile_for_implementation("balanced_cuda", grad_precision="tf32")),
    )

    def _compat(cgp_val: Any, *, impl: str = "balanced_cuda") -> dict[str, Any]:
        m: dict[str, Any] = {
            "backend": "af3", "model_name": None, "num_msa": 16, "msa_sampling": "af3",
            "msa_selection_digests": {"s0": "9" * 64}, "precision_tier": "balanced",
            "implementation": impl, "execution_mode": "auto", "compute_backend": "pr2_m2",
            "model_digest": "1" * 64, "weights_digest": "2" * 64,
            "effective_kernel_policy": ekp_bf16 if impl in CUDA_IMPLEMENTATIONS else build_af3_effective_kernel_policy_from_precision(
                pol_bal, compute_backend="pr2_m2", execution_mode="auto", implementation=impl,
            ),
        }
        if cgp_val is not ...:
            m["cuda_grad_precision"] = cgp_val
        return {
            "schema_version": SCHEMA_VERSION, "package_version": "0.1.0", "code_digest": "a" * 64,
            "environment": runtime.collect_required_environment_identity(),
            "config_digest": "b" * 64, "problem_digest": "c" * 64, "space_digest": "d" * 64,
            "alphabet_digest": "e" * 64, "precision_policy_digest": pol_bal.policy_digest,
            "eval_protocol_digest": "f" * 64, "schedule_spec_digest": "1" * 64,
            "total_steps": 2, "root_seed": 0, "eval_seed": 0, "model": m, "extensions": {},
        }

    # 2A) Omitted and None still default to BF16 on CUDA implementations
    runtime._verify_compatibility_dict(_compat(...), _compat(None), field_prefix="snapshot.compatibility")
    runtime._verify_compatibility_dict(_compat(None), _compat("bf16"), field_prefix="snapshot.compatibility")

    # 2B) Falsy & malformed values MUST be rejected with static text (zero raw echo in public receipt)
    for bad in (False, True, 0, 1, "", [], {}, "BF16", "fp64", "RAW_STUB_VALUE_SECRET"):
        with pytest.raises(HallucinationLabError) as ei_bad:
            runtime._verify_compatibility_dict(_compat(bad), _compat(...), field_prefix="snapshot.compatibility")
        assert ei_bad.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_bad.value.diagnostic.field == "snapshot.compatibility.model.cuda_grad_precision"
        wrapped = api._wrap_receipt_error(operation="check", request_id="req-san", exc=ei_bad.value)
        assert wrapped.diagnostic.field == "snapshot.compatibility.model.cuda_grad_precision"
        dumped = json.dumps(receipt_to_dict(wrapped.receipt))
        assert "RAW_STUB_VALUE_SECRET" not in dumped

    # Non-CUDA snapshot tampered with cuda_grad_precision (including falsy) MUST be rejected
    for bad_nc in ("tf32", False, 0, ""):
        with pytest.raises(HallucinationLabError) as ei_nc:
            runtime._verify_compatibility_dict(
                _compat(bad_nc, impl="balanced_jax"),
                _compat(..., impl="balanced_jax"),
                field_prefix="snapshot.compatibility",
            )
        assert ei_nc.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_nc.value.diagnostic.field == "snapshot.compatibility.model.cuda_grad_precision"

    # RunConfig invalid value MUST NOT echo raw string in diagnostic message
    with pytest.raises(HallucinationLabError) as ei_rc:
        cfg_mod.RunConfig(implementation="balanced_cuda", cuda_grad_precision="RAW_RC_SECRET_99")  # type: ignore[arg-type]
    assert ei_rc.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_rc.value.diagnostic.field == "cuda_grad_precision"
    assert "RAW_RC_SECRET_99" not in ei_rc.value.diagnostic.message

    # 3A) Zero-call CUDA delta ('configured_cuda_no_calls') keeps requested='tf32' and sets actual=None
    class _ZeroOrCountAdapter:
        precision_policy = pol_bal
        precision_tier = "balanced"
        implementation = "balanced_cuda"
        execution_mode = "auto"
        compute_backend = "pr2_m2"
        cuda_grad_precision = "tf32"
        msa_sampling = "af3"
        num_msa = 16
        fast_cuda_active = True
        model_digest = "a" * 64
        weights_digest = "b" * 64
        effective_kernel_policy = ekp_tf32

        def __init__(self) -> None:
            self._cuda_calls = 0

        def forward(self, feats_s, atom_map_s, identity_s, recycles, rng_key, *, recycle_grad_mode="last_only", return_aux_embeddings=False):
            self._cuda_calls += 1
            nt = feats_s.num_tokens
            logits = jnp.zeros((nt, nt, 64), dtype=jnp.float32) + jnp.sum(feats_s.aatype_feat[:nt, :20]) * 0.01
            return _make_state_fwd_out(
                state_id=feats_s.state_id, logits=logits,
                topology_digest=feats_s.topology_digest, atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                recycles=recycles, recycle_grad_mode=recycle_grad_mode,
            )

        def _pack_aux_cached_from_static(self, static_s, topo_s, **kwargs):
            return {"state_id": static_s.state_id}

        def _pack_atom_cached(self, atom_map_s, **kwargs):
            return {"atom_bucket": int(atom_map_s.atom_bucket)}

        def _pack_identity_cached(self, identity_s, **kwargs):
            return {"asym": jnp.asarray(identity_s.asym_id, dtype=jnp.int32)}

        def _forward_prepacked_diff(self, **kwargs):
            self._cuda_calls += 1
            topo_s = kwargs["topo_s"]
            nt = int(topo_s.num_tokens)
            logits = jnp.zeros((nt, nt, 64), dtype=jnp.float32)
            return pack_forward_output(
                _make_state_fwd_out(
                    state_id=topo_s.state_id, logits=logits,
                    topology_digest=topo_s.topology_digest,
                    atom_map_digest=kwargs["atom_map_s"].atom_map_digest,
                    identity_digest=kwargs["identity_s"].identity_digest,
                    precision_policy_digest=self.precision_policy.policy_digest,
                    recycles=kwargs["recycles"],
                    recycle_grad_mode=kwargs.get("recycle_grad_mode", "last_only"),
                )
            )

        def fast_cuda_execution_stats(self) -> dict[str, Any]:
            return {
                "fast_cuda_configured": True, "requested_implementation": "balanced_cuda",
                "requested_cuda_grad_precision": "tf32", "init_fallback_reason": None,
                "cuda_calls": self._cuda_calls, "runtime_jax_fallback_calls": 0,
                "runtime_fallback_counts": {},
                "cuda_prefix_precision": "FP16_BF16", "cuda_grad_precision": "TF32",
                "cuda_allow_graph": True, "cuda_template_gradient": True,
            }

    ad_zero = _ZeroOrCountAdapter()
    start_snap = runtime.snapshot_fast_cuda_execution(ad_zero)
    fce_zero = runtime.summarize_fast_cuda_execution(ad_zero, start_snap)
    assert fce_zero is not None
    assert fce_zero["effective_runtime_backend"] == "configured_cuda_no_calls"
    assert fce_zero["requested_cuda_grad_precision"] == "tf32"
    assert fce_zero["actual_cuda_grad_precision"] is None
    assert "cuda_grad_precision" not in fce_zero

    ex_zero = runtime.build_execution_summary(
        precision_tier="balanced", requested_implementation="balanced_cuda",
        execution_mode="auto", adapter=ad_zero, fast_cuda_execution=fce_zero,
        requested_cuda_grad_precision="tf32",
    )
    assert ex_zero["requested_cuda_grad_precision"] == "tf32"
    assert ex_zero["actual_cuda_grad_precision"] is None

    # build_execution_summary without runtime counters also keeps actual=None (static policy lives in EKP)
    ex_nocnt = runtime.build_execution_summary(
        precision_tier="balanced", requested_implementation="balanced_cuda",
        execution_mode="auto", adapter=ad_zero, fast_cuda_execution=None,
        requested_cuda_grad_precision="tf32",
    )
    assert ex_nocnt["requested_cuda_grad_precision"] == "tf32"
    assert ex_nocnt["actual_cuda_grad_precision"] is None

    # 3B) Real early stop before commit 0 persists requested='tf32' and actual=None
    mod_name = f"tmp_cgp_stop0_{abs(hash(str(tmp_path))) % 100000}"
    (tmp_path / f"{mod_name}.py").write_text(
        "import jax.numpy as jnp\n"
        "from hallucination_lab.contracts import DiffDeclaration, LossMetadata, LossOutput\n"
        "class Stop0Loss:\n"
        "    metadata = LossMetadata(\n"
        "        loss_id='test.v6.cgp.stop0', loss_version='1.0.0', params={},\n"
        "        term_descriptions={'t0': 't0'}, comparability_scope='test.v6.cgp.stop0',\n"
        "        direction='minimize', diff_declaration=DiffDeclaration(diff_kind='analytic'),\n"
        "    )\n"
        "    def compute(self, loss_input):\n"
        "        s0 = next(iter(loss_input.states.values()))\n"
        "        v = jnp.mean(s0.distogram.logits ** 2).astype(jnp.float32)\n"
        "        return LossOutput(total_loss=v, terms={'t0': v}, metadata=self.metadata)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(scf, "try_resolve_verified_bundle", lambda *a, **kw: (bundle, None))
    w_stub = tmp_path / "w_stop0.bin"
    w_stub.write_bytes(b"stub")
    cfg_stop0 = _minimal_cfg_doc(implementation="balanced_cuda")
    cfg_stop0["model"]["num_msa"] = 16
    cfg_stop0["model"]["weights_path"] = str(w_stub)
    cfg_stop0["model"]["cuda_grad_precision"] = "tf32"
    cfg_stop0["loss"] = {"id": "test.v6.cgp.stop0", "version": "1.0.0"}
    cfg_stop0["schedule"] = {"kind": "constant", "total_steps": 2}
    exts_stop0 = ExtensionBindings(
        opt_loss=ExtensionRef(spec=f"{mod_name}:Stop0Loss"),
        eval_loss=ExtensionRef(spec=f"{mod_name}:Stop0Loss"),
        optimizer=ExtensionRef(spec="hallucination_lab.core.optimizer:SGDOptimizer"),
    )
    run_stop0 = tmp_path / "run_stop0_tf32"
    rec_stop0 = api.run(
        Request(operation="run", inputs={"output_dir": str(run_stop0)}, config=cfg_stop0),
        extensions=exts_stop0,
        adapter=_ZeroOrCountAdapter(),
        on_run_started=lambda _rid, rdir: api.stop(
            Request(operation="stop", inputs={"run_dir": str(rdir)})
        ),
    )
    assert rec_stop0.run_status is not None and rec_stop0.run_status.value == "STOPPED"
    ptr0 = json.loads((run_stop0 / "current.json").read_text(encoding="utf-8"))
    man0 = json.loads((run_stop0 / ptr0["manifest_relpath"]).read_text(encoding="utf-8"))
    assert man0["provenance"]["fast_cuda_execution"]["effective_runtime_backend"] == "configured_cuda_no_calls"
    assert man0["provenance"]["fast_cuda_execution"]["actual_cuda_grad_precision"] is None
    assert man0["provenance"]["model"]["requested_cuda_grad_precision"] == "tf32"
    assert man0["provenance"]["model"]["actual_cuda_grad_precision"] is None
    assert man0["provenance"]["model"]["effective_kernel_policy"]["compute_backend"]["cuda_grad_precision"] == "TF32"


def test_v6_precision_repair_omitted_impl_fast_fallback_and_ekp_active_identity(
    tmp_path: Path,
) -> None:
    """Omitted-implementation Fast fallback & EKP-active adapters isolate BF16/TF32/FP32 keys & resume."""
    import jax.numpy as jnp
    from hallucination_lab.contracts import DiffDeclaration, LossMetadata, LossOutput
    from hallucination_lab.core.engine import _adapter_execution_identity_digest
    from hallucination_lab.core.optimizer import SGDOptimizer
    from hallucination_lab.core.pytree import pack_forward_output
    from hallucination_lab.core.schedule import constant_schedule

    pol_fast = PrecisionPolicy.fast_af3()
    prepared, _, _ = _make_v6_prepared(policy=pol_fast)
    sched = constant_schedule(total_steps=2, recycle_count=0)
    bundle = _fake_bundle(tmp_path)
    ekp_fb = build_af3_effective_kernel_policy_from_precision(
        pol_fast,
        compute_backend="pr2_m2",
        execution_mode="auto",
        implementation="fast",
        fast_cuda_info=build_fast_cuda_policy_info(None, fallback_reason="cuda_unavailable_test"),
    )

    class _OmittedImplFastFallbackAdapter:
        """Compatible Fast-tier injected adapter omitting .implementation (inferred via PrecisionPolicy.fast_af3)."""

        def __init__(self, cgp: str | None) -> None:
            self.precision_policy = pol_fast
            self.execution_mode = "auto"
            self.compute_backend = "pr2_m2"
            if cgp is not None:
                self.cuda_grad_precision = cgp
            self.msa_sampling = "af3"
            self.num_msa = 16
            self.fast_cuda_active = False
            self.model_digest = "1" * 64
            self.weights_digest = "2" * 64
            self.effective_kernel_policy = ekp_fb

        def forward(self, feats_s, atom_map_s, identity_s, recycles, rng_key, *, recycle_grad_mode="last_only", return_aux_embeddings=False):
            nt = feats_s.num_tokens
            logits = jnp.broadcast_to(
                jnp.sum(feats_s.aatype_feat[:nt, :20], axis=-1, keepdims=True)[:, None, :],
                (nt, nt, 64),
            ).astype(jnp.float32)
            return _make_state_fwd_out(
                state_id=feats_s.state_id, logits=logits,
                topology_digest=feats_s.topology_digest, atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                recycles=recycles, recycle_grad_mode=recycle_grad_mode,
            )

        def _pack_aux_cached_from_static(self, static_s, topo_s, **kwargs):
            return {"state_id": static_s.state_id}

        def _pack_atom_cached(self, atom_map_s, **kwargs):
            return {"atom_bucket": int(atom_map_s.atom_bucket)}

        def _pack_identity_cached(self, identity_s, **kwargs):
            return {"asym": jnp.asarray(identity_s.asym_id, dtype=jnp.int32)}

        def _forward_prepacked_diff(
            self, *, diff, aux, atoms, identity, static_s, topo_s, atom_map_s, identity_s,
            msa_query_grad, feats_diff_declaration, recycles, rng_key,
            recycle_grad_mode="last_only", return_aux_embeddings=False,
            detached_prefix_in=None, detached_prefix_out=None,
        ):
            nt = int(topo_s.num_tokens)
            logits = jnp.broadcast_to(
                jnp.sum(diff.aatype_feat[:nt, :20], axis=-1, keepdims=True)[:, None, :],
                (nt, nt, 64),
            ).astype(jnp.float32)
            return pack_forward_output(
                _make_state_fwd_out(
                    state_id=topo_s.state_id, logits=logits,
                    topology_digest=topo_s.topology_digest, atom_map_digest=atom_map_s.atom_map_digest,
                    identity_digest=identity_s.identity_digest,
                    precision_policy_digest=self.precision_policy.policy_digest,
                    recycles=recycles, recycle_grad_mode=recycle_grad_mode,
                )
            )

    ad_none = _OmittedImplFastFallbackAdapter(None)
    ad_bf16 = _OmittedImplFastFallbackAdapter("bf16")
    ad_tf32 = _OmittedImplFastFallbackAdapter("tf32")
    ad_fp32 = _OmittedImplFastFallbackAdapter("fp32")
    assert not hasattr(ad_tf32, "implementation")

    # 1) Direct key & resume-digest checks: None == bf16, and BF16 / TF32 / FP32 are pairwise distinct
    assert _adapter_provenance_key(ad_none) == _adapter_provenance_key(ad_bf16)
    assert _adapter_execution_identity_digest(ad_none) == _adapter_execution_identity_digest(ad_bf16)
    prov_keys = {
        p: _adapter_provenance_key(ad)
        for p, ad in (("bf16", ad_bf16), ("tf32", ad_tf32), ("fp32", ad_fp32))
    }
    exec_digests = {
        p: _adapter_execution_identity_digest(ad)
        for p, ad in (("bf16", ad_bf16), ("tf32", ad_tf32), ("fp32", ad_fp32))
    }
    assert prov_keys["bf16"] != prov_keys["tf32"] != prov_keys["fp32"]
    assert prov_keys["bf16"] != prov_keys["fp32"]
    assert len(set(exec_digests.values())) == 3

    # 2) End-to-end run_in_memory resume: simultaneous switch of RunConfig + omitted-impl adapter
    #    from TF32 parent to BF16 child MUST be rejected with INTEGRITY
    class _Loss:
        metadata = LossMetadata(
            loss_id="test.v6.omitted_impl.fast", loss_version="1.0.0", params={},
            term_descriptions={"t0": "t0"}, comparability_scope="test.v6.omitted_impl.fast",
            direction="minimize", diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
        def compute(self, loss_input):
            s0 = next(iter(loss_input.states.values()))
            v = jnp.mean(s0.distogram.logits ** 2).astype(jnp.float32)
            return LossOutput(total_loss=v, terms={"t0": v}, metadata=self.metadata)

    class _StopAfterStep1:
        def on_commit(self, *a, **kw): pass
        def on_step(self, *a, **kw): pass
        def on_checkpoint(self, *a, **kw): pass
        def poll_control(self, loop_state):
            return "stop" if loop_state.step_index >= 1 else "continue"

    loss_fn = _Loss()
    opt = SGDOptimizer(learning_rate=0.1)
    res_parent = api.run_in_memory(
        problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
        optimizer=opt, adapter=ad_tf32,
        config=cfg_mod.RunConfig(precision_policy=pol_fast, cuda_grad_precision="tf32", num_msa=16),
        hooks=_StopAfterStep1(),
    )
    with pytest.raises(HallucinationLabError) as ei_sw:
        api.run_in_memory(
            problem=prepared, schedule=sched, opt_loss_fn=loss_fn, eval_loss_fn=loss_fn,
            optimizer=opt, adapter=ad_bf16,
            config=cfg_mod.RunConfig(precision_policy=pol_fast, cuda_grad_precision="bf16", num_msa=16),
            initial_loop_state=res_parent.engine_result.final_loop_state,
            parent_history=res_parent.commit_history,
        )
    assert ei_sw.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_sw.value.diagnostic.field == "initial_loop_state.adapter_identity_digest"

    # 3) Sibling branch: EKP declares CUDA active while both .implementation and .fast_cuda_active are omitted
    ekp_act_digests: dict[str, str] = {}
    ekp_act_provs: dict[str, dict[str, Any]] = {}
    for cgp in ("bf16", "tf32", "fp32"):
        ekp_act = build_af3_effective_kernel_policy_from_precision(
            pol_fast, compute_backend="pr2_m2", execution_mode="auto", implementation="fast",
            fast_cuda_info=build_fast_cuda_policy_info(
                bundle, profile=cuda_profile_for_implementation("fast", grad_precision=cgp)
            ),
        )
        ad_ekp = SimpleNamespace(
            precision_policy=pol_fast, compute_backend="pr2_m2", execution_mode="auto",
            model_digest="1" * 64, weights_digest="2" * 64, effective_kernel_policy=ekp_act,
        )
        prov = _adapter_provenance_key(ad_ekp)
        assert prov["cuda_active"] is True
        assert prov["cuda_grad_precision"] == cgp.upper()
        ekp_act_provs[cgp] = prov
        ekp_act_digests[cgp] = _adapter_execution_identity_digest(ad_ekp)
    assert len(set(ekp_act_digests.values())) == 3


def test_v7_unified_defaults_legacy_snapshot_and_weight_bundle_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify v7 unified defaults, legacy snapshot preservation, and standalone af3.bin weight export."""
    import struct
    import numpy as np
    from hallucination_lab.contracts import (
        LEGACY_DEFAULT_CUDA_GRAD_PRECISION,
        default_cuda_grad_precision_for_implementation,
        legacy_default_implementation_for_tier,
    )
    from hallucination_lab.core.sbp_cuda_fast import (
        CUDA_WEIGHTS_DIR_ENV,
        export_cuda_weight_bundle,
        resolve_cuda_weights_dir,
        verify_cuda_weight_bundle,
    )

    # 1) Unified defaults: full omission and tier='balanced' alone -> balanced_cuda + tf32 + auto
    assert default_cuda_grad_precision_for_implementation("balanced_cuda") == "tf32"
    assert default_cuda_grad_precision_for_implementation("fast") == "bf16"
    assert default_cuda_grad_precision_for_implementation("native") is None
    assert default_cuda_grad_precision_for_implementation("balanced_jax") is None
    assert legacy_default_implementation_for_tier("balanced") == "balanced_jax"

    rc_full_omit = cfg_mod.resolve_config(config=_minimal_cfg_doc(), operation="run")
    rc_bal_only = cfg_mod.resolve_config(config=_minimal_cfg_doc(tier="balanced"), operation="run")
    rc_fast_only = cfg_mod.resolve_config(config=_minimal_cfg_doc(tier="fast"), operation="run")
    rc_native = cfg_mod.resolve_config(config=_minimal_cfg_doc(tier="native"), operation="run")
    rc_bjax = cfg_mod.resolve_config(config=_minimal_cfg_doc(implementation="balanced_jax"), operation="run")

    for rc in (rc_full_omit, rc_bal_only):
        assert rc.precision_policy.tier == "balanced"
        assert rc.effective["model"]["implementation"] == "balanced_cuda"
        assert rc.effective["model"]["cuda_grad_precision"] == "tf32"
        assert rc.effective["model"]["execution_mode"] == "auto"
        assert rc.effective["model"]["compute_backend"] == "pr2_m2"
    assert rc_fast_only.effective["model"]["implementation"] == "fast"
    assert rc_fast_only.effective["model"]["cuda_grad_precision"] == "bf16"
    assert rc_native.effective["model"]["implementation"] == "native"
    assert rc_native.effective["model"]["cuda_grad_precision"] is None
    assert rc_native.effective["model"]["compute_backend"] == "native"
    assert rc_bjax.effective["model"]["implementation"] == "balanced_jax"
    assert rc_bjax.effective["model"]["cuda_grad_precision"] is None

    # CLI -> Request -> resolve_config parity when omitting all PR2 flags
    cfg_toml = tmp_path / "default_cfg.toml"
    cfg_toml.write_text(
        """version = 1
[run]
root_seed = 7
[model]
backend = "af3"
num_msa = 4
msa_sampling = "fixed"
[precision]
[eval]
atomic_feature_mode = "dynamic_argmax"
recycle_count = 0
rng_policy = "fixed"
[problem]
init_mode = "sequence"
[problem.design_vars]
v0 = 2
[problem.init_sequences]
v0 = "CD"
[[problem.states]]
state_id = "s0"
token_buckets = [16]
feature_seed = 13
[[problem.states.chains]]
kind = "protein"
chain_id = "A"
business_entity_id = "ent_0"
copy_index = 1
sequence = "ACDEFG"
[[problem.states.design_bindings]]
var_id = "v0"
var_indices = [0, 1]
chain_id = "A"
residue_indices = [1, 2]
[schedule]
kind = "phased"
[[schedule.phases]]
phase_id = "p0"
steps = 1
mode = "soft"
learning_rate = 0.1
[loss]
id = "custom.loss"
version = "1.0.0"
direction = "minimize"
[optimizer]
id = "hallucination_lab.adam"
version = "1.0.0"
[optimizer.params]
learning_rate = 0.1
""",
        encoding="utf-8",
    )
    req_cli = cli._parse_argv_to_request(["run", "--config", str(cfg_toml), "--output", str(tmp_path / "out")])
    rc_cli = cfg_mod.resolve_config(config_path=req_cli.inputs["config_path"], operation="run")
    assert rc_cli.precision_policy.tier == "balanced"
    assert rc_cli.effective["model"]["implementation"] == "balanced_cuda"
    assert rc_cli.effective["model"]["cuda_grad_precision"] == "tf32"
    assert rc_cli.effective["model"]["execution_mode"] == "auto"

    # 2) Saved legacy snapshot resolved_config reconstruction NEVER upgrades omitted fields to v7 defaults
    # 2a) Legacy 405f1d7c balanced_cuda snapshot (omits model.cuda_grad_precision -> legacy bf16)
    legacy_405_doc = {
        "version": SCHEMA_VERSION,
        "raw": {},
        "sources": {},
        "effective": {
            **rc_full_omit.effective,
            "model": {k: v for k, v in rc_full_omit.effective["model"].items() if k != "cuda_grad_precision"},
        },
        "config_digest": "",
    }
    from hallucination_lab.contracts import sha256_canonical_json
    legacy_405_doc["config_digest"] = sha256_canonical_json(legacy_405_doc["effective"])
    rec_405 = api._reconstruct_resolved_config_from_doc(legacy_405_doc)
    assert api._resolve_model_impl_and_cgp(rec_405, from_saved_snapshot=True) == (
        "balanced_cuda",
        LEGACY_DEFAULT_CUDA_GRAD_PRECISION,
    )

    # 2b) Legacy pre-v6 M3 balanced snapshot (omits model.implementation -> legacy balanced_jax)
    legacy_m3_doc = {
        "version": SCHEMA_VERSION,
        "raw": {},
        "sources": {},
        "effective": {
            **rc_full_omit.effective,
            "model": {
                k: v
                for k, v in rc_full_omit.effective["model"].items()
                if k not in ("implementation", "cuda_grad_precision")
            },
        },
        "config_digest": "",
    }
    legacy_m3_doc["config_digest"] = sha256_canonical_json(legacy_m3_doc["effective"])
    rec_m3 = api._reconstruct_resolved_config_from_doc(legacy_m3_doc)
    assert api._resolve_model_impl_and_cgp(rec_m3, from_saved_snapshot=True) == ("balanced_jax", None)

    # 3) Explicit CUDA weights dir resolution & synthetic official af3.bin -> CUDA FP32 export + verify
    cuda_dir = tmp_path / "cuda_build"
    ext_wdir = tmp_path / "custom_weights"
    monkeypatch.delenv(CUDA_WEIGHTS_DIR_ENV, raising=False)
    assert resolve_cuda_weights_dir(cuda_dir) == cuda_dir / "weights"
    monkeypatch.setenv(CUDA_WEIGHTS_DIR_ENV, str(ext_wdir))
    assert resolve_cuda_weights_dir(cuda_dir) == ext_wdir.resolve()

    # Build a tiny valid AF3 binary record stream (1 identifier + 1 bf16 tensor + 1 f32 tensor)
    fake_af3 = tmp_path / "fake_af3.bin"
    def _rec(scope: str, name: str, dtype: str, dims: list[int], payload: bytes) -> bytes:
        sb, nb, db = scope.encode(), name.encode(), dtype.encode()
        return (
            struct.pack("<5i", len(sb), len(nb), len(db), len(dims), len(payload))
            + sb + nb + db
            + struct.pack(f"<{len(dims)}i", *dims)
            + payload
        )
    f32_arr = np.array([1.5, -2.25, 0.0, 3.75], dtype="<f4")
    bf16_u16 = (np.array([1.0, -0.5], dtype="<f4").view("<u4") >> 16).astype("<u2")
    fake_af3.write_bytes(
        _rec("__meta__", "__identifier__", "uint8", [4], b"af3!")
        + _rec("diffuser/evoformer", "w_bf16", "bfloat16", [2], bf16_u16.tobytes())
        + _rec("diffuser/evoformer", "w_f32", "float32", [2, 2], f32_arr.tobytes())
    )
    out_bundle = tmp_path / "exported_weights"
    ver = export_cuda_weight_bundle(fake_af3, out_bundle, verify=True)
    assert (out_bundle / "manifest.json").is_file()
    assert (out_bundle / "receipt.json").is_file()
    assert (out_bundle / "weight_verification.json").is_file()
    assert "weights-001.bin" in ver["shards"]
    assert verify_cuda_weight_bundle(fake_af3, out_bundle) == ver

    # Tamper detection on exported shard MUST fail verify_cuda_weight_bundle
    shard_p = out_bundle / "weights-001.bin"
    orig = shard_p.read_bytes()
    shard_p.write_bytes(bytes([orig[0] ^ 0xFF]) + orig[1:])
    with pytest.raises(ValueError, match="does not match"):
        verify_cuda_weight_bundle(fake_af3, out_bundle)

    # 4) Standalone python -m hallucination_lab.core.cuda_weights works without LIBCIFPP_DATA_DIR / jax / alphafold3
    import os
    import subprocess
    import sys
    clean_env = {k: v for k, v in os.environ.items() if k != "LIBCIFPP_DATA_DIR"}
    proc = subprocess.run(
        [sys.executable, "-m", "hallucination_lab.core.cuda_weights", "--help"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "af3.bin" in proc.stdout



def test_v7_default_recycle_grad_mode_and_msa_backend_disclosure() -> None:
    """v7: CUDA omitted recycle_grad_mode->last_only; explicit full/non-CUDA/saved preserved; MSA backend disclosed."""
    from hallucination_lab.contracts import (
        SCHEMA_VERSION,
        build_execution_backend_preview,
        find_fast_cuda_config_incompatibility,
        sha256_canonical_json,
    )
    import hallucination_lab.reports as reports

    def _phased_cfg(
        *,
        implementation: str | None = None,
        msa_sampling: str | None = None,
        num_msa: int | None = None,
        recycle_count: int = 2,
        recycle_grad_mode: str | None = None,
    ) -> dict[str, Any]:
        doc = _minimal_cfg_doc(implementation=implementation)
        if msa_sampling is not None:
            doc["model"]["msa_sampling"] = msa_sampling
        if num_msa is not None:
            doc["model"]["num_msa"] = num_msa
        doc["eval"] = {"recycle_count": recycle_count}
        ph: dict[str, Any] = {
            "phase_id": "p0",
            "steps": 2,
            "mode": "soft",
            "soft_weight": 1.0,
            "hard_weight": 0.0,
            "recycle_count": recycle_count,
        }
        if recycle_grad_mode is not None:
            ph["recycle_grad_mode"] = recycle_grad_mode
        doc["schedule"] = {"kind": "phased", "phases": [ph]}
        return doc

    # 1) Unified default (balanced_cuda) with R=2, fixed MSA, omitted recycle_grad_mode -> last_only, NO fallback
    rc_def = cfg_mod.resolve_config(config=_phased_cfg(msa_sampling="fixed", num_msa=16, recycle_count=2))
    assert rc_def.effective["model"]["implementation"] == "balanced_cuda"
    assert rc_def.effective["schedule"]["phases"][0]["recycle_grad_mode"] == "last_only"
    assert rc_def.sources["schedule.phases[0].recycle_grad_mode"] == "default"
    assert find_fast_cuda_config_incompatibility(rc_def.effective) is None
    prev_ok = build_execution_backend_preview(rc_def.effective)
    assert prev_ok["planned_backend"] == "sbp_cuda_r10"
    assert prev_ok["config_fallback_reason"] is None
    assert prev_ok["supported_msa_sampling_for_backend"] == ["fixed"]

    # 2) Explicit recycle_grad_mode="full" on balanced_cuda is preserved and discloses JAX fallback
    rc_full = cfg_mod.resolve_config(
        config=_phased_cfg(msa_sampling="fixed", num_msa=16, recycle_count=2, recycle_grad_mode="full")
    )
    assert rc_full.effective["schedule"]["phases"][0]["recycle_grad_mode"] == "full"
    assert rc_full.sources["schedule.phases[0].recycle_grad_mode"] == "config"
    assert find_fast_cuda_config_incompatibility(rc_full.effective) == (
        "recycle_grad_mode_full_with_recycles_unsupported_by_fast_cuda"
    )

    # 3) Explicit native and balanced_jax omitting recycle_grad_mode KEEP PR1/M3 default "full"
    for non_cuda_impl in ("native", "balanced_jax"):
        rc_nc = cfg_mod.resolve_config(config=_phased_cfg(implementation=non_cuda_impl, recycle_count=2))
        assert rc_nc.effective["schedule"]["phases"][0]["recycle_grad_mode"] == "full"

    # 4) Constant schedule under balanced_cuda also defaults omitted recycle_grad_mode -> last_only
    cfg_const = _minimal_cfg_doc()
    cfg_const["schedule"] = {"kind": "constant", "total_steps": 2, "recycle_count": 1}
    rc_const = cfg_mod.resolve_config(config=cfg_const)
    assert rc_const.effective["schedule"]["recycle_grad_mode"] == "last_only"

    # 5) R=2 with default msa_sampling="af3" & num_msa=1024 does NOT silently override to "fixed"; discloses fallback
    rc_af3 = cfg_mod.resolve_config(config=_phased_cfg(recycle_count=2))
    assert rc_af3.effective["model"]["msa_sampling"] == "af3"
    assert rc_af3.effective["schedule"]["phases"][0]["recycle_grad_mode"] == "last_only"
    prev_fb = build_execution_backend_preview(rc_af3.effective)
    assert prev_fb["planned_backend"] == "jax_fallback"
    assert prev_fb["config_fallback_reason"] == "af3_random_msa_multirecycle_unsupported_by_fast_cuda"
    assert prev_fb["supported_msa_sampling_for_backend"] == ["fixed"]

    # 6) Saved snapshot with recycle_grad_mode="full" reconstructs as "full" (never rewritten)
    saved_doc = {
        "version": SCHEMA_VERSION,
        "raw": {},
        "sources": {},
        "effective": rc_full.effective,
        "config_digest": sha256_canonical_json(rc_full.effective),
    }
    rec_saved = api._reconstruct_resolved_config_from_doc(saved_doc)
    assert rec_saved.effective["schedule"]["phases"][0]["recycle_grad_mode"] == "full"

    # 7) Report markdown renders Execution Backend alongside MSA Sampling when fast_cuda_execution present
    md = reports.render_markdown_report(
        commits=[],
        summary={
            "run_id": "r_demo",
            "run_status": "COMPLETED",
            "stopped_early": False,
            "stop_reason": None,
            "source_revision": "rev",
            "source_manifest_sha256": "0" * 64,
            "config_digest": "1" * 64,
            "eval_protocol_digest": "2" * 64,
            "num_commits": 1,
            "num_opt_steps": 1,
            "provenance": {
                "model": {"msa_sampling": "fixed"},
                "fast_cuda_execution": {
                    "actual_implementation": "balanced_cuda",
                    "effective_runtime_backend": "sbp_cuda_r10",
                    "actual_cuda_grad_precision": "tf32",
                    "fallback_occurred": False,
                    "init_fallback_reason": None,
                },
            },
            "final": {
                "result_id": "res_f",
                "commit_seq": 0,
                "comparability_scope": "sc",
                "valid_scope": True,
                "candidate_eval": {
                    "source_step": 0,
                    "eval_score": 0.5,
                    "eval_direction": "minimize",
                    "eval_terms": {},
                    "candidate": {"seq_digest": "3" * 64, "sequences": {"v0": "ACDE"}},
                },
            },
            "best": {
                "result_id": "res_b",
                "commit_seq": 0,
                "comparability_scope": "sc",
                "valid_scope": True,
                "candidate_eval": {
                    "source_step": 0,
                    "eval_score": 0.5,
                    "eval_direction": "minimize",
                    "eval_terms": {},
                    "candidate": {"seq_digest": "3" * 64, "sequences": {"v0": "ACDE"}},
                },
            },
            "per_step_trajectory": [],
            "snapshots": [],
        }
    )
    assert "**MSA Sampling**: `fixed`" in md
    assert "**Execution Backend**: `balanced_cuda` (`sbp_cuda_r10`, cuda_grad_precision=`tf32`, fallback=`false`)" in md



def test_v7_repair_backend_only_compat_and_balanced_jax_m1_end_to_end_vjp(tmp_path: Path) -> None:
    """Verify both Astra repair items end-to-end across resolve_execution_plan, RunConfig, API, runtime, resume & CLI."""
    import io
    import json
    import shutil
    from hallucination_lab import cli
    from hallucination_lab.contracts import (
        ExtensionBindings,
        ExtensionRef,
        PrecisionPolicy,
        Request,
        RunStatus,
        resolve_execution_plan,
        sha256_canonical_json,
    )
    import hallucination_lab.runtime as rt
    from tests.unit.test_m4_reports_runtime_api_cli import (
        _LoadedParamsOnlyAdapter,
        _example_extensions,
        _make_base_config,
    )
    from tests.unit.test_m4_repair_v6_runtime import _write_minimal_toml_config

    # ------------------------------------------------------------------
    # Part 1: Direct resolve_execution_plan, resolve_config, RunConfig/mapping parity
    # ------------------------------------------------------------------
    # All omitted -> balanced_cuda + tf32 + pr2_m2 + auto
    p_def = resolve_execution_plan()
    assert p_def["precision_tier"] == "balanced"
    assert p_def["implementation"] == "balanced_cuda"
    assert p_def["effective_compute_backend"] == "pr2_m2"
    assert p_def["effective_cuda_grad_precision"] == "tf32"

    # Only precision_tier="balanced" -> balanced_cuda + tf32 + pr2_m2
    p_bal = resolve_execution_plan(precision_tier="balanced")
    assert p_bal["implementation"] == "balanced_cuda"
    assert p_bal["effective_cuda_grad_precision"] == "tf32"

    # Backend-only (native / pr2_m1 / pr2_m2 without tier/impl/cgp) -> implicit native + requested backend
    for cb in ("native", "pr2_m1", "pr2_m2"):
        p_leg = resolve_execution_plan(explicit_compute_backend=cb)
        assert p_leg["precision_tier"] == "native"
        assert p_leg["implementation"] == "native"
        assert p_leg["effective_compute_backend"] == cb
        assert p_leg["effective_cuda_grad_precision"] is None

        rc_map, _ = cfg_mod.resolve_run_config({"compute_backend": cb})
        assert rc_map.precision_tier == "native"
        assert rc_map.implementation == "native"
        assert rc_map.compute_backend == cb
        assert rc_map.cuda_grad_precision is None

        rc_ov, _ = cfg_mod.resolve_run_config(cfg_mod.RunConfig(), overrides={"compute_backend": cb})
        assert rc_ov.precision_tier == "native"
        assert rc_ov.implementation == "native"
        assert rc_ov.compute_backend == cb

        rc_toml = cfg_mod.resolve_config(config=_minimal_cfg_doc(compute_backend=cb))
        assert rc_toml.precision_policy.tier == "native"
        assert rc_toml.effective["model"]["implementation"] == "native"
        assert rc_toml.effective["model"]["compute_backend"] == cb
        assert rc_toml.effective["model"]["cuda_grad_precision"] is None

    # Explicit native + M1/M2 conflicts & explicit balanced + native / CUDA + M1 MUST still be rejected
    for bad_cb in ("pr2_m1", "pr2_m2"):
        with pytest.raises(ValueError, match="Explicit precision_tier"):
            resolve_execution_plan(
                precision_tier="native",
                explicit_precision_tier=True,
                explicit_compute_backend=bad_cb,
            )
        with pytest.raises(HallucinationLabError):
            cfg_mod.resolve_config(config=_minimal_cfg_doc(tier="native", compute_backend=bad_cb))
    with pytest.raises(HallucinationLabError):
        cfg_mod.resolve_config(config=_minimal_cfg_doc(tier="balanced", compute_backend="native"))
    with pytest.raises(HallucinationLabError):
        cfg_mod.resolve_config(config=_minimal_cfg_doc(tier="balanced", compute_backend="pr2_m1"))

    # ------------------------------------------------------------------
    # Part 2: Real execution through api.run_optimization (api.py:1001),
    #         api.run + api.checkpoint + api.resume,
    #         CLI run/resume, and legacy pre-v6 M3 balanced snapshot resume
    # ------------------------------------------------------------------
    from types import SimpleNamespace
    from hallucination_lab.core.pytree import pack_forward_output

    class _BackendAwareMockAdapter(_LoadedParamsOnlyAdapter):
        def __init__(self, *, precision_policy: PrecisionPolicy, implementation: str, compute_backend: str) -> None:
            super().__init__(precision_policy=precision_policy)
            self.implementation = implementation
            self.compute_backend = compute_backend
            self.execution_mode = "auto"
            self.cuda_grad_precision = None

        def _pack_atom_cached(self, atom_map_s: Any) -> Any:
            return atom_map_s

        def _pack_identity_cached(self, identity_s: Any) -> Any:
            return identity_s

        def _pack_aux_cached_from_static(self, *, static_s: Any, topo_s: Any, editable_token_mask_np: Any) -> Any:
            del topo_s, editable_token_mask_np
            return static_s

        def _forward_prepacked_diff(
            self,
            *,
            diff: Any,
            aux: Any,
            atoms: Any,
            identity: Any,
            static_s: Any,
            topo_s: Any,
            atom_map_s: Any,
            identity_s: Any,
            msa_query_grad: bool,
            feats_diff_declaration: Any,
            recycles: int,
            rng_key: Any,
            recycle_grad_mode: str = "full",
            return_aux_embeddings: bool = False,
        ) -> Any:
            del aux, atoms, identity, static_s, msa_query_grad
            feats_s = SimpleNamespace(
                state_id=topo_s.state_id,
                num_tokens=int(topo_s.num_tokens),
                aatype_feat=diff.aatype_feat,
                topology_digest=topo_s.topology_digest,
                diff_declaration=feats_diff_declaration,
            )
            return pack_forward_output(
                self.forward(
                    feats_s,
                    atom_map_s,
                    identity_s,
                    recycles,
                    rng_key,
                    recycle_grad_mode=recycle_grad_mode,
                    return_aux_embeddings=return_aux_embeddings,
                )
            )

    exts = _example_extensions()

    # 2a) Public api.run + checkpoint + api.resume for explicit balanced_jax + pr2_m1 + auto
    cfg_bj = _make_base_config(steps=2)
    cfg_bj["precision"]["tier"] = "balanced"
    cfg_bj["model"]["implementation"] = "balanced_jax"
    cfg_bj["model"]["compute_backend"] = "pr2_m1"
    cfg_bj["model"]["execution_mode"] = "auto"

    parent_dir = tmp_path / "bj_m1_parent"
    orig_on_commit = rt.RuntimeLoopHooks.on_commit

    def _cp_stop_c0(self: Any, loop_state: Any, *args: Any, **kwargs: Any) -> None:
        orig_on_commit(self, loop_state, *args, **kwargs)
        if self.store.run_dir == parent_dir.resolve() and int(loop_state.commit_seq) == 0:
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))

    ad_bj = _BackendAwareMockAdapter(
        precision_policy=PrecisionPolicy.balanced_af3(),
        implementation="balanced_jax",
        compute_backend="pr2_m1",
    )
    mp = pytest.MonkeyPatch()
    mp.setattr(rt.RuntimeLoopHooks, "on_commit", _cp_stop_c0)
    try:
        r_parent = api.run(
            Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=cfg_bj),
            extensions=exts,
            adapter=ad_bj,
        )
    finally:
        mp.undo()
    assert r_parent.run_status == RunStatus.STOPPED
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]

    # Normal resume of balanced_jax + pr2_m1 (exercises runtime.py:4431)
    child_dir = tmp_path / "bj_m1_child"
    r_child = api.resume(
        Request(
            operation="resume",
            inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)},
        ),
        extensions=exts,
        adapter=ad_bj,
    )
    assert r_child.run_status == RunStatus.COMPLETED

    # 2b) Legacy pre-v6 M3 balanced + pr2_m1 snapshot (omits model.implementation in resolved_config & compat)
    #     MUST resume using historical balanced_jax, NEVER applying new balanced_cuda default!
    leg_m3_dir = tmp_path / "leg_m3_parent"
    shutil.copytree(parent_dir, leg_m3_dir)
    rc_leg_p = leg_m3_dir / "config" / "resolved_config.json"
    rc_leg = json.loads(rc_leg_p.read_text(encoding="utf-8"))
    rc_leg["effective"]["model"].pop("implementation", None)
    rc_leg["effective"]["model"].pop("cuda_grad_precision", None)
    new_cfg_digest = sha256_canonical_json(rc_leg["effective"])
    rc_leg["config_digest"] = new_cfg_digest
    rc_leg_bytes = (json.dumps(rc_leg, indent=2, sort_keys=True) + "\n").encode("utf-8")
    rc_leg_p.write_bytes(rc_leg_bytes)

    import hashlib
    new_rc_sha = hashlib.sha256(rc_leg_bytes).hexdigest()
    snap_p = leg_m3_dir / "snapshots" / snap_id / "snapshot.json"
    snap_doc = json.loads(snap_p.read_text(encoding="utf-8"))
    snap_doc["compatibility"]["config_digest"] = new_cfg_digest
    snap_doc["compatibility"]["model"].pop("implementation", None)
    snap_doc["compatibility"]["model"].pop("cuda_grad_precision", None)
    if "file_hashes" in snap_doc and "config/resolved_config.json" in snap_doc["file_hashes"]:
        snap_doc["file_hashes"]["config/resolved_config.json"] = new_rc_sha
    # Update integrity_digest over canonical payload without integrity_digest
    # Recompute canonical snapshot integrity_digest & update revision manifest + current.json
    snap_no_int = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    new_int_digest = sha256_canonical_json(snap_no_int)
    snap_doc["integrity_digest"] = new_int_digest
    snap_bytes = (json.dumps(snap_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    snap_p.write_bytes(snap_bytes)
    new_snap_sha = hashlib.sha256(snap_bytes).hexdigest()

    cur_p = leg_m3_dir / "current.json"
    cur_doc = json.loads(cur_p.read_text(encoding="utf-8"))
    rev_p = leg_m3_dir / cur_doc["manifest_relpath"]
    rev_doc = json.loads(rev_p.read_text(encoding="utf-8"))
    rev_doc["config_digest"] = new_cfg_digest
    rev_doc["artifacts"]["static_files"]["config/resolved_config.json"] = new_rc_sha
    for sp_entry in rev_doc["artifacts"]["snapshots"]:
        if sp_entry.get("snapshot_id") == snap_id:
            sp_entry["manifest_sha256"] = new_snap_sha
            sp_entry["integrity_digest"] = new_int_digest
    rev_bytes = (json.dumps(rev_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    rev_p.write_bytes(rev_bytes)
    cur_doc["manifest_sha256"] = hashlib.sha256(rev_bytes).hexdigest()
    cur_p.write_text(json.dumps(cur_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Verify runtime.resume_persistent_job directly on reconstructed legacy M3 resolved_config (no implementation key!)
    rec_leg_m3 = api._reconstruct_resolved_config_from_doc(rc_leg)
    assert "implementation" not in rec_leg_m3.effective["model"]
    assert api._resolve_model_impl_and_cgp(rec_leg_m3, from_saved_snapshot=True) == ("balanced_jax", None)
    child_leg_dir = tmp_path / "leg_m3_child"
    r_leg_child = api.resume(
        Request(
            operation="resume",
            inputs={"run_dir": str(leg_m3_dir), "snapshot_id": snap_id, "output_dir": str(child_leg_dir)},
        ),
        extensions=exts,
        adapter=ad_bj,
    )
    assert r_leg_child.run_status == RunStatus.COMPLETED
    leg_cur = json.loads((child_leg_dir / "current.json").read_text(encoding="utf-8"))
    leg_rev = json.loads((child_leg_dir / leg_cur["manifest_relpath"]).read_text(encoding="utf-8"))
    assert leg_rev["provenance"]["model"]["requested_implementation"] == "balanced_jax"
    assert leg_rev["provenance"]["model"]["requested_cuda_grad_precision"] is None

    # 2c) Low-level api.run_optimization (exercises api.py:1001) for balanced_jax + pr2_m1 AND legacy backend-only pr2_m1
    from hallucination_lab.core.inputs import prepare_problem
    from hallucination_lab.core.optimizer import SGDOptimizer
    from hallucination_lab.core.schedule import constant_schedule
    from examples.m4_custom_extensions import build_contact_loss

    rc_bj_low = cfg_mod.RunConfig(
        implementation="balanced_jax",
        compute_backend="pr2_m1",
        execution_mode="auto",
        num_msa=1024,
    )
    rc_bj_res = cfg_mod.resolve_config(config=cfg_bj)
    prob_spec_low, _, _ = api._build_problem_input_spec(
        rc_bj_res.effective,
        precision_policy=rc_bj_res.precision_policy,
        allow_zero_design_vars=False,
    )
    prepared_low = prepare_problem(prob_spec_low)
    res_low_bj = api.run_in_memory(
        prepared_low,
        schedule=constant_schedule(total_steps=1, learning_rate=0.1),
        opt_loss_fn=build_contact_loss(),
        optimizer=SGDOptimizer(),
        adapter=ad_bj,
        config=rc_bj_low,
    )
    assert res_low_bj.receipt.run_status == RunStatus.COMPLETED

    rc_nat_m1_low = cfg_mod.RunConfig(compute_backend="pr2_m1", num_msa=1024)
    assert rc_nat_m1_low.precision_tier == "native" and rc_nat_m1_low.implementation == "native"
    ad_nat_m1 = _BackendAwareMockAdapter(
        precision_policy=PrecisionPolicy.native_af3(),
        implementation="native",
        compute_backend="pr2_m1",
    )
    res_low_nat_m1 = api.run_in_memory(
        prepared_low,
        schedule=constant_schedule(total_steps=1, learning_rate=0.1),
        opt_loss_fn=build_contact_loss(),
        optimizer=SGDOptimizer(),
        adapter=ad_nat_m1,
        config=rc_nat_m1_low,
    )
    assert res_low_nat_m1.receipt.run_status == RunStatus.COMPLETED

    # 2d) CLI parity: run with --implementation balanced_jax --set model.compute_backend="pr2_m1"
    #     AND backend-only CLI run with --set model.compute_backend="pr2_m1" (omitting tier/impl)
    cfg_cli_bj = _make_base_config(steps=1)
    cfg_cli_bj.pop("precision", None)
    toml_cli_bj = _write_minimal_toml_config(tmp_path / "cli_bj_m1.toml", cfg_cli_bj)

    out_bj = io.StringIO()
    err_bj = io.StringIO()
    cli_bj_dir = tmp_path / "cli_bj_m1_run"
    rc_cli_bj = cli.main(
        [
            "run",
            "--config", str(toml_cli_bj),
            "--output", str(cli_bj_dir),
            "--implementation", "balanced_jax",
            "--set", "model.compute_backend=\"pr2_m1\"",
            "--loss-impl", "examples.m4_custom_extensions:build_contact_loss",
        ],
        adapter=ad_bj,
        stdout=out_bj,
        stderr=err_bj,
    )
    assert rc_cli_bj == 0, err_bj.getvalue()
    assert json.loads(out_bj.getvalue())["run_status"] == "COMPLETED"

    out_leg = io.StringIO()
    err_leg = io.StringIO()
    cli_leg_dir = tmp_path / "cli_leg_m1_run"
    rc_cli_leg = cli.main(
        [
            "run",
            "--config", str(toml_cli_bj),
            "--output", str(cli_leg_dir),
            "--set", "model.compute_backend=\"pr2_m1\"",
            "--loss-impl", "examples.m4_custom_extensions:build_contact_loss",
        ],
        adapter=ad_nat_m1,
        stdout=out_leg,
        stderr=err_leg,
    )
    assert rc_cli_leg == 0, err_leg.getvalue()
    assert json.loads(out_leg.getvalue())["run_status"] == "COMPLETED"

    out_res = io.StringIO()
    err_res = io.StringIO()
    cli_res_dir = tmp_path / "cli_bj_m1_resume"
    rc_cli_res = cli.main(
        [
            "resume",
            "--run-dir", str(parent_dir),
            "--snapshot-id", snap_id,
            "--output", str(cli_res_dir),
            "--loss-impl", "examples.m4_custom_extensions:build_contact_loss",
        ],
        adapter=ad_bj,
        stdout=out_res,
        stderr=err_res,
    )
    assert rc_cli_res == 0, err_res.getvalue()
    assert json.loads(out_res.getvalue())["run_status"] == "COMPLETED"



def test_v7_p2_1_legacy_resume_provenance_requested_fields() -> None:
    """P2-1: collect_runtime_provenance uses legacy defaults on saved snapshots while keeping new run defaults intact."""
    from hallucination_lab.contracts import (
        PrecisionPolicy,
        SCHEMA_VERSION,
        sha256_canonical_json,
    )
    from hallucination_lab.core.inputs import prepare_problem
    import hallucination_lab.runtime as rt
    from examples.m4_custom_extensions import build_contact_loss
    from tests.unit.test_m4_reports_runtime_api_cli import _LoadedParamsOnlyAdapter, _make_base_config

    cfg_base = _make_base_config(steps=1)
    cfg_base["precision"]["tier"] = "balanced"
    rc_base = cfg_mod.resolve_config(config=cfg_base)
    prob_spec, _, _ = api._build_problem_input_spec(
        rc_base.effective,
        precision_policy=rc_base.precision_policy,
        allow_zero_design_vars=False,
    )
    prepared = prepare_problem(prob_spec)
    eval_proto = cfg_mod.RunConfig(precision_policy=PrecisionPolicy.balanced_af3()).build_eval_protocol(
        build_contact_loss().metadata
    )

    def _reconstruct(model_patch: dict[str, Any], drop_keys: tuple[str, ...] = ()) -> Any:
        eff = {
            **rc_base.effective,
            "model": {
                **{k: v for k, v in rc_base.effective["model"].items() if k not in drop_keys},
                **model_patch,
            },
        }
        return api._reconstruct_resolved_config_from_doc(
            {
                "version": SCHEMA_VERSION,
                "raw": {},
                "sources": {},
                "effective": eff,
                "config_digest": sha256_canonical_json(eff),
            }
        )

    # 1) Legacy M3 balanced snapshot omitting model.implementation -> requested_implementation="balanced_jax", cgp=None
    rc_leg_m3 = _reconstruct({}, drop_keys=("implementation", "cuda_grad_precision"))
    ad_bj = _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.balanced_af3())
    ad_bj.implementation = "balanced_jax"
    ad_bj.cuda_grad_precision = None
    prov_m3 = rt.collect_runtime_provenance(
        resolved_config=rc_leg_m3,
        prepared=prepared,
        eval_protocol=eval_proto,
        schedule_spec_digest="0" * 64,
        adapter=ad_bj,
        extensions_identities={},
        root_seed=7,
        eval_seed=7,
        include_jax_devices=False,
        from_saved_snapshot=True,
    )
    assert prov_m3["model"]["requested_implementation"] == "balanced_jax"
    assert prov_m3["model"]["implementation"] == "balanced_jax"
    assert prov_m3["model"]["requested_backend"] == "jax_xla_tokamax_triton_cublas"
    assert prov_m3["model"]["requested_cuda_grad_precision"] is None

    # 2) Legacy pre-v7 (405f) balanced_cuda snapshot with omitted OR None cuda_grad_precision -> requested_cuda_grad_precision="bf16"
    ad_bc_bf16 = _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.balanced_af3())
    ad_bc_bf16.implementation = "balanced_cuda"
    ad_bc_bf16.cuda_grad_precision = "bf16"
    for rc_leg_cuda in (
        _reconstruct({"implementation": "balanced_cuda"}, drop_keys=("cuda_grad_precision",)),
        _reconstruct({"implementation": "balanced_cuda", "cuda_grad_precision": None}),
    ):
        prov_bf16 = rt.collect_runtime_provenance(
            resolved_config=rc_leg_cuda,
            prepared=prepared,
            eval_protocol=eval_proto,
            schedule_spec_digest="0" * 64,
            adapter=ad_bc_bf16,
            extensions_identities={},
            root_seed=7,
            eval_seed=7,
            include_jax_devices=False,
            from_saved_snapshot=True,
        )
        assert prov_bf16["model"]["requested_implementation"] == "balanced_cuda"
        assert prov_bf16["model"]["requested_cuda_grad_precision"] == "bf16"

    # 3) New run (from_saved_snapshot=False) keeps new v7 defaults: balanced_cuda + tf32
    ad_bc_tf32 = _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.balanced_af3())
    ad_bc_tf32.implementation = "balanced_cuda"
    ad_bc_tf32.cuda_grad_precision = "tf32"
    prov_new = rt.collect_runtime_provenance(
        resolved_config=rc_leg_m3,
        prepared=prepared,
        eval_protocol=eval_proto,
        schedule_spec_digest="0" * 64,
        adapter=ad_bc_tf32,
        extensions_identities={},
        root_seed=7,
        eval_seed=7,
        include_jax_devices=False,
        from_saved_snapshot=False,
    )
    assert prov_new["model"]["requested_implementation"] == "balanced_cuda"
    assert prov_new["model"]["requested_cuda_grad_precision"] == "tf32"
