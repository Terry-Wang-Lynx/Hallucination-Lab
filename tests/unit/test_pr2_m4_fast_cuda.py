"""Unit tests for PR2 M4 Fast-tier CUDA bridge, exact MSA RNG selection, and EKP disclosure."""

from __future__ import annotations

from pathlib import Path

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.model.network import featurization as af3_featurization
from hallucination_lab.contracts import (
    PrecisionPolicy,
    build_af3_effective_kernel_policy_from_precision,
)
from hallucination_lab.core.sbp_cuda_fast import (
    FAST_CUDA_ALT_DIR_ENV,
    FAST_CUDA_DIR_ENV,
    FAST_CUDA_DISABLE_ENV,
    build_fast_cuda_policy_info,
    check_fast_cuda_recycle_msa_compatibility,
    pack_template_passes_from_aux,
    resolve_fast_cuda_dir,
    select_msa_indices_exact,
    try_resolve_verified_bundle,
)


def test_fast_cuda_dir_requires_explicit_env_or_arg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(FAST_CUDA_DIR_ENV, raising=False)
    monkeypatch.delenv(FAST_CUDA_ALT_DIR_ENV, raising=False)
    monkeypatch.delenv(FAST_CUDA_DISABLE_ENV, raising=False)

    assert resolve_fast_cuda_dir() is None
    bundle, reason = try_resolve_verified_bundle(tmp_path / "missing.bin")
    assert bundle is None
    assert reason == "fast_cuda_dir_not_configured"

    assert resolve_fast_cuda_dir(tmp_path) == tmp_path.resolve()

    monkeypatch.setenv(FAST_CUDA_DISABLE_ENV, "1")
    assert resolve_fast_cuda_dir(tmp_path) is None
    bundle2, reason2 = try_resolve_verified_bundle(tmp_path / "missing.bin", fast_cuda_dir=tmp_path)
    assert bundle2 is None
    assert reason2 == "fast_cuda_disabled_by_env"

    import re

    src_text = Path(
        __file__
    ).resolve().parents[2].joinpath("src/hallucination_lab/core/sbp_cuda_fast.py").read_text(encoding="utf-8")
    assert re.search(r"/(?:home|Users)/[A-Za-z0-9_.-]+/", src_text) is None


def test_effective_kernel_policy_fast_cuda_disclosure_and_fallback() -> None:
    pol_fast = PrecisionPolicy.fast_af3()

    ekp_legacy = build_af3_effective_kernel_policy_from_precision(
        pol_fast, compute_backend="pr2_m2", execution_mode="auto"
    )
    assert ekp_legacy["compute_backend"]["af3_trunk_backend"] == "jax_xla_tokamax_triton_cublas"
    assert "fast_cuda_active" not in ekp_legacy["compute_backend"]

    ekp_cuda = build_af3_effective_kernel_policy_from_precision(
        pol_fast,
        compute_backend="pr2_m2",
        execution_mode="auto",
        fast_cuda_info={
            "active": True,
            "deterministic": True,
            "manifest_sha256": "a" * 64,
            "grad_lib_sha256": "b" * 64,
            "fwd_lib_sha256": "c" * 64,
        },
    )
    cb = ekp_cuda["compute_backend"]
    assert cb["af3_trunk_backend"] == "sbp_cuda_r10_bf16_last_fast_fp8_prefix"
    assert cb["precision_semantics"] == "mixed_cuda_bf16_last_fast_fp8_prefix"
    assert cb["fast_cuda_active"] is True
    assert cb["fast_cuda_deterministic"] is True
    assert cb["cross_backend_1e4_applicable"] is False
    assert ekp_cuda["execution"]["tier_validation_status"] == "fast_cuda_sbp_r10_verified_bundle"

    ekp_fb = build_af3_effective_kernel_policy_from_precision(
        pol_fast,
        compute_backend="pr2_m2",
        execution_mode="auto",
        fast_cuda_info=build_fast_cuda_policy_info(None, fallback_reason="fast_cuda_dir_not_configured"),
    )
    assert ekp_fb["compute_backend"]["fast_cuda_active"] is False
    assert ekp_fb["compute_backend"]["fast_cuda_fallback_reason"] == "fast_cuda_dir_not_configured"
    assert ekp_fb["execution"]["tier_validation_status"] == "fast_tier_jax_pr2_m2_fallback"


def test_select_msa_indices_exact_matches_af3_adapter_gt1024_and_no_query_pinning() -> None:
    """Verify >1024 MSA row selection matches af3_adapter.py:1031-1041 + RNG chain bit-for-bit."""
    msa_bucket = 1536
    num_msa = 1024
    num_tokens = 12
    msa_mask = np.zeros((msa_bucket, num_tokens), dtype=np.float32)
    msa_mask[:1400, :10] = 1.0

    def _ref_select(rng_key: jax.Array, recycle_index: int) -> np.ndarray:
        def _hk_fn(mask_j: jax.Array) -> jax.Array:
            key = hk.next_rng_key()
            subkey = key
            for _ in range(recycle_index + 1):
                key, subkey = jax.random.split(key)
            subkey, _tpl_key = jax.random.split(subkey)
            _subkey2, sample_key = jax.random.split(subkey)
            logits = (jnp.clip(jnp.sum(mask_j, axis=-1), 0.0, 1.0) - 1.0) * 1e6
            order = af3_featurization.gumbel_argsort_sample_idx(sample_key, logits)
            return order[:num_msa]

        t = hk.transform(_hk_fn)
        trunc = np.asarray(t.apply({}, rng_key, jnp.asarray(msa_mask)), dtype=np.int32)
        return trunc[np.any(msa_mask[trunc] > 0.0, axis=1)].astype(np.int32)

    saw_row0_excluded = False
    for seed in range(10):
        rk = jax.random.PRNGKey(100 + seed)
        for rec_idx in (0, 2):
            got = select_msa_indices_exact(
                msa_mask, num_msa=num_msa, msa_sampling="af3", rng_key=rk, recycle_index=rec_idx
            )
            ref = _ref_select(rk, rec_idx)
            assert got.shape == ref.shape
            assert np.array_equal(got, ref), f"Mismatch at seed={seed}, recycle={rec_idx}"
            if 0 not in set(got.tolist()):
                saw_row0_excluded = True

    assert saw_row0_excluded, "Expected row 0 to be excluded in at least one draw (1400 > 1024)"

    got_fixed = select_msa_indices_exact(
        msa_mask, num_msa=16, msa_sampling="fixed", rng_key=jax.random.PRNGKey(0)
    )
    assert np.array_equal(got_fixed, np.arange(16, dtype=np.int32))


def test_recycle_msa_compatibility_guard_refuses_silent_resampling_drift() -> None:
    N = 16
    aa = np.zeros((N, 31), dtype=np.float32)
    aa[:, 0] = 1.0
    mq = np.zeros((N, 32), dtype=np.float32)
    mq[:, :31] = aa
    edit = np.ones((N,), dtype=np.int32)

    mask_multi = np.ones((8, N), dtype=np.float32)
    iq_row0 = np.zeros((8, N), dtype=bool)
    iq_row0[0, :] = True
    ok_r0, _ = check_fast_cuda_recycle_msa_compatibility(
        msa_mask=mask_multi, is_query_cell=iq_row0, editable_token_mask=edit,
        aatype_f32=aa, msa_query_f32=mq, num_msa=8, msa_sampling="af3", recycles=0,
    )
    assert ok_r0 is True
    ok_r2, reason_r2 = check_fast_cuda_recycle_msa_compatibility(
        msa_mask=mask_multi, is_query_cell=iq_row0, editable_token_mask=edit,
        aatype_f32=aa, msa_query_f32=mq, num_msa=8, msa_sampling="af3", recycles=2,
    )
    assert ok_r2 is False
    assert "af3_multi_row_msa_sampling" in str(reason_r2)

    ok_fix, _ = check_fast_cuda_recycle_msa_compatibility(
        msa_mask=mask_multi, is_query_cell=iq_row0, editable_token_mask=edit,
        aatype_f32=aa, msa_query_f32=mq, num_msa=8, msa_sampling="fixed", recycles=10,
    )
    assert ok_fix is True

    mq_diff = mq.copy()
    mq_diff[0, 0] = 0.0
    mq_diff[0, 1] = 1.0
    ok_dq, reason_dq = check_fast_cuda_recycle_msa_compatibility(
        msa_mask=mask_multi, is_query_cell=iq_row0, editable_token_mask=edit,
        aatype_f32=aa, msa_query_f32=mq_diff, num_msa=8, msa_sampling="fixed", recycles=10,
    )
    assert ok_dq is False
    assert "distinct_msa_query" in str(reason_dq)


def test_pack_template_passes_absent_bin_and_blank_collapse() -> None:
    N = 8
    T = 4
    tpl_aa = np.full((T, N), 20, dtype=np.int32)
    tpl_aa[0, :6] = 0
    tpl_pos = np.zeros((T, N, 24, 3), dtype=np.float32)
    tpl_mask = np.zeros((T, N, 24), dtype=np.float32)
    for i in range(4):
        tpl_pos[0, i, 0] = [float(i) * 3.8, 0.0, 0.0]
        tpl_pos[0, i, 1] = [float(i) * 3.8 + 1.0, 0.5, 0.0]
        tpl_pos[0, i, 2] = [float(i) * 3.8 + 2.0, 0.0, 0.0]
        tpl_pos[0, i, 3] = [float(i) * 3.8 + 2.0, -1.0, 0.0]
        tpl_pos[0, i, 4] = [float(i) * 3.8 + 1.0, 1.8, 0.5]
        tpl_mask[0, i, :5] = 1.0
    asym_id = np.ones((N,), dtype=np.int32)
    tok_mask = np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.float32)

    passes = pack_template_passes_from_aux(tpl_aa, tpl_pos, tpl_mask, asym_id, tok_mask)
    assert len(passes) == 2
    assert passes[0].repeat == 1 and passes[0].has_geometry is True
    assert passes[1].repeat == 3 and passes[1].has_geometry is False
    assert passes[0].distogram_bin is not None
    assert int(passes[0].distogram_bin[0, 5]) == -1
    assert int(passes[0].distogram_bin[5, 0]) == -1
    assert int(passes[0].distogram_bin[0, 1]) >= 0


def test_find_fast_cuda_config_incompatibility_rules_and_positive_controls() -> None:
    from hallucination_lab.core.sbp_cuda_fast import find_fast_cuda_config_incompatibility

    # Positive controls: supported pure-CUDA configurations must return None
    vhh_gfp_like = {
        "model": {"num_msa": 1024, "msa_sampling": "af3"},
        "problem": {"states": [{"state_id": "s0", "max_templates": 4}]},
        "run": {"return_aux_embeddings": False},
        "eval": {"recycle_count": 0},
        "schedule": {"phases": [{"recycle_count": 0, "recycle_grad_mode": "last_only"}]},
    }
    assert find_fast_cuda_config_incompatibility(vhh_gfp_like) is None

    sbp_like = {
        "model": {"num_msa": 2, "msa_sampling": "fixed"},
        "problem": {"states": [{"state_id": "apo", "max_templates": 4}, {"state_id": "holo", "max_templates": 4}]},
        "run": {"return_aux_embeddings": False},
        "eval": {"recycle_count": 10},
        "schedule": {"phases": [{"recycle_count": 10, "recycle_grad_mode": "last_only"}]},
    }
    assert find_fast_cuda_config_incompatibility(sbp_like) is None

    # max_templates == 0 is supported via zero-contribution CUDA ABI adaptation (slots=1, repeat=0)
    tpl0 = {**vhh_gfp_like, "problem": {"states": [{"state_id": "s0", "max_templates": 4}, {"state_id": "s1", "max_templates": 0}]}}
    assert find_fast_cuda_config_incompatibility(tpl0) is None

    # Incompatibilities must return explicit, deterministic fallback reasons

    aux_on = {**vhh_gfp_like, "run": {"return_aux_embeddings": True}}
    assert find_fast_cuda_config_incompatibility(aux_on) == "return_aux_embeddings_unsupported_by_fast_cuda"

    full_rec = {
        **sbp_like,
        "schedule": {"phases": [{"recycle_count": 2, "recycle_grad_mode": "full"}]},
    }
    assert find_fast_cuda_config_incompatibility(full_rec) == "recycle_grad_mode_full_with_recycles_unsupported_by_fast_cuda"

    af3_rec = {
        **vhh_gfp_like,
        "schedule": {"phases": [{"recycle_count": 2, "recycle_grad_mode": "last_only"}]},
    }
    assert find_fast_cuda_config_incompatibility(af3_rec) == "af3_random_msa_multirecycle_unsupported_by_fast_cuda"

    over_msa = {**vhh_gfp_like, "model": {"num_msa": 2048, "msa_sampling": "af3"}}
    assert find_fast_cuda_config_incompatibility(over_msa) == "num_msa_2048_exceeds_fast_cuda_cap_1024"


def test_runtime_per_call_fallback_tracking_and_injected_adapter_contract() -> None:
    import types
    import pytest
    from hallucination_lab import api
    from hallucination_lab.contracts import ErrorCode, HallucinationLabError, PrecisionPolicy
    from hallucination_lab.core.af3_adapter import AF3Adapter

    # Lightweight stub verifying every runtime per-call fallback records explicit reason & count
    ad = AF3Adapter.__new__(AF3Adapter)
    ad.implementation = "fast"
    ad._fast_cuda_runtime = types.SimpleNamespace(msa_cap=1024)
    ad.fast_cuda_active = True
    ad.num_msa = 1
    ad.msa_sampling = "fixed"
    ad._fast_cuda_cuda_calls = 0
    ad._fast_cuda_runtime_fallback_calls = 0
    ad._fast_cuda_runtime_fallback_reasons = []
    ad._fast_cuda_aux_np_cache = {}
    ad._fast_cuda_atoms_np_cache = {}
    ad._fast_cuda_ident_np_cache = {}
    ad._get_fast_cuda_aux_np = lambda _a: ({"template_aatype": np.zeros((0, 8), dtype=np.int32)}, "h", True)
    ad._get_fast_cuda_atoms_np = lambda _a: ({}, "h", True)
    ad._get_fast_cuda_ident_np = lambda _a: ({}, "h", True)

    common = dict(
        state_id="s0", num_tokens=8, topology_digest="t", atom_map_digest="a",
        identity_digest="i", msa_selection_digest=None, msa_query_grad=True,
        diff=types.SimpleNamespace(), aux=types.SimpleNamespace(),
        atoms=types.SimpleNamespace(), identity=types.SimpleNamespace(),
        rng_key=np.zeros((2,), dtype=np.uint32),
    )
    assert ad._try_run_fast_cuda_prepacked(**common, recycles=0, recycle_grad_mode="last_only", return_aux_embeddings=True) is None
    assert ad._try_run_fast_cuda_prepacked(**common, recycles=2, recycle_grad_mode="full", return_aux_embeddings=False) is None
    ad.num_msa = 2048
    assert ad._try_run_fast_cuda_prepacked(**common, recycles=0, recycle_grad_mode="last_only", return_aux_embeddings=False) is None
    ad.num_msa = 1
    stats = ad.fast_cuda_execution_stats()
    assert stats["fast_cuda_configured"] is True
    assert stats["cuda_calls"] == 0
    assert stats["runtime_jax_fallback_calls"] == 3
    assert stats["runtime_fallback_reasons"] == [
        "return_aux_embeddings_unsupported_by_fast_cuda",
        "recycle_grad_mode_full_with_recycles_unsupported_by_fast_cuda",
        "num_msa_2048_exceeds_fast_cuda_cap_1024",
    ]

    # Injected Fast CUDA adapter remains accepted (no new defensive PR1/API rejection),
    # while runtime fallback execution stats are surfaced in finalized provenance without mutating model identity.
    from hallucination_lab.runtime import (
        _finalize_provenance_metrics,
        snapshot_fast_cuda_execution,
        summarize_fast_cuda_execution,
    )

    pol = PrecisionPolicy.fast_af3()
    fake_ad = types.SimpleNamespace(
        precision_policy=pol,
        msa_sampling="fixed",
        num_msa=1,
        compute_backend="pr2_m2",
        execution_mode="auto",
        fast_cuda_active=True,
    )
    fake_resolved = types.SimpleNamespace(
        precision_policy=pol,
        effective={
            "model": {"num_msa": 1, "msa_sampling": "fixed", "compute_backend": "pr2_m2", "execution_mode": "auto"},
            "problem": {"states": [{"state_id": "s0", "max_templates": 0}]},
            "run": {"return_aux_embeddings": False},
            "eval": {"recycle_count": 0},
            "schedule": {"phases": [{"recycle_count": 0, "recycle_grad_mode": "last_only"}]},
        },
    )
    validated = api._load_or_validate_adapter(
        resolved_config=fake_resolved, adapter=fake_ad, load_weights=False, phase="test.fast_cuda_injected"
    )
    assert validated is fake_ad

    # Verify per-run delta reporting on reused adapter and clean separation from stable provenance.model
    snap0 = snapshot_fast_cuda_execution(ad)
    ad.num_msa = 2048
    assert ad._try_run_fast_cuda_prepacked(**common, recycles=0, recycle_grad_mode="last_only", return_aux_embeddings=False) is None
    ad.num_msa = 1
    exec_summary = summarize_fast_cuda_execution(ad, snap0)
    assert exec_summary is not None
    assert exec_summary["effective_runtime_backend"] == "jax_fallback"
    assert exec_summary["cuda_calls"] == 0
    assert exec_summary["runtime_jax_fallback_calls"] == 1
    assert exec_summary["runtime_fallback_reasons"] == ["num_msa_2048_exceeds_fast_cuda_cap_1024"]
    ekp_stable = {"compute_backend": {"fast_cuda_active": True}}
    base_prov = {
        "model": {"model_digest": "stable_md", "effective_kernel_policy": ekp_stable},
        "resource_metrics": {},
    }
    final_prov = _finalize_provenance_metrics(base_prov, elapsed_seconds=1.25, fast_cuda_execution=exec_summary)
    assert final_prov["model"]["model_digest"] == "stable_md"
    assert final_prov["model"]["effective_kernel_policy"] == ekp_stable
    assert final_prov["model"]["actual_implementation"] == "fast_jax_fallback"
    assert final_prov["model"]["actual_backend"] == "jax_fallback"
    assert final_prov["model"]["fallback_occurred"] is True
    assert final_prov["model"]["fallback_reason"] == "num_msa_2048_exceeds_fast_cuda_cap_1024"
    assert final_prov["fast_cuda_execution"]["effective_runtime_backend"] == "jax_fallback"
    assert final_prov["fast_cuda_execution"]["runtime_fallback_reasons"] == ["num_msa_2048_exceeds_fast_cuda_cap_1024"]


def test_zero_template_zero_contribution_abi_adaptation_and_cache_isolation() -> None:
    """Verify max_templates==0 ABI adaptation emits slots=1 + repeat=0 without mutating external inputs."""
    import pytest
    from hallucination_lab.core.af3_adapter import AF3Adapter
    from hallucination_lab.core.sbp_cuda_fast import PackedTemplatePass, build_packed_carrier

    N = 8
    tpl_aa_0 = np.zeros((0, N), dtype=np.int32)
    tpl_pos_0 = np.zeros((0, N, 37, 3), dtype=np.float32)
    tpl_msk_0 = np.zeros((0, N, 37), dtype=np.float32)
    asym_id = np.ones((N,), dtype=np.int32)
    tok_mask = np.ones((N,), dtype=np.float32)

    passes0 = pack_template_passes_from_aux(tpl_aa_0, tpl_pos_0, tpl_msk_0, asym_id, tok_mask)
    assert tpl_aa_0.shape == (0, N)
    assert len(passes0) == 1
    assert passes0[0].repeat == 0
    assert passes0[0].has_geometry is False
    assert passes0[0].aatype.shape == (N,)
    assert passes0[0].aatype.dtype == np.int32
    assert np.all(passes0[0].aatype == 21)

    aux_np = {
        "template_aatype": tpl_aa_0,
        "msa_static_rows": np.zeros((2, N), dtype=np.int32),
        "msa_mask": np.ones((2, N), dtype=np.float32),
        "deletion_matrix": np.zeros((2, N), dtype=np.float32),
        "deletion_mean": np.zeros((N,), dtype=np.float32),
        "residue_index": np.arange(N, dtype=np.int32),
        "token_index": np.arange(N, dtype=np.int32),
        "token_mask": tok_mask,
        "bond_contact_matrix": np.zeros((N, N), dtype=np.float32),
    }
    atoms_np = {
        "ref_pos": np.zeros((N, 1, 3), dtype=np.float32),
        "ref_mask": np.ones((N, 1), dtype=np.float32),
        "ref_element": np.zeros((N, 1), dtype=np.int32),
        "ref_charge": np.zeros((N, 1), dtype=np.float32),
        "ref_atom_name_chars": np.zeros((N, 1, 4), dtype=np.int32),
        "ref_space_uid": np.zeros((N, 1), dtype=np.int32),
        "t2q_i": np.zeros((1, 32), dtype=np.int32),
        "t2q_m": np.zeros((1, 32), dtype=np.float32),
        "q2k_i": np.zeros((1, 128), dtype=np.int32),
        "q2k_m": np.zeros((1, 128), dtype=np.float32),
        "q2t_i": np.zeros((N, 1), dtype=np.int32),
        "q2t_m": np.zeros((N, 1), dtype=np.float32),
        "tok2q_i": np.zeros((1, 32), dtype=np.int32),
        "tok2q_m": np.zeros((1, 32), dtype=np.float32),
        "tok2k_i": np.zeros((1, 128), dtype=np.int32),
        "tok2k_m": np.zeros((1, 128), dtype=np.float32),
    }
    ident_np = {
        "asym_id": asym_id,
        "entity_id": np.ones((N,), dtype=np.int32),
        "sym_id": np.ones((N,), dtype=np.int32),
    }
    carrier0 = build_packed_carrier(
        aux_np=aux_np,
        atoms_np=atoms_np,
        identity_np=ident_np,
        aatype_int=np.zeros((N,), dtype=np.int32),
        profile_f32=np.zeros((N, 31), dtype=np.float32),
        msa_indices=np.array([0], dtype=np.int64),
        template_passes=passes0,
    )
    assert aux_np["template_aatype"].shape == (0, N)
    assert carrier0.template_total_slots == 1
    assert len(carrier0.template_passes) == 1
    assert carrier0.template_passes[0].repeat == 0
    c_obj, keep = carrier0.to_c_carrier(validate_gather_bounds=True)
    assert c_obj.template_total_slots == 1
    assert c_obj.template_pass_count == 1
    assert c_obj.template_passes[0].repeat == 0
    assert c_obj.template_passes[0].has_geometry == 0
    assert bool(c_obj.template_passes[0].aatype)
    _ = keep

    # Guardrail: T=0 must never accept a non-zero repeat pass
    bad_pass = (PackedTemplatePass(repeat=1, aatype=np.full((N,), 21, dtype=np.int32), has_geometry=False),)
    with pytest.raises(ValueError, match="zero-contribution"):
        build_packed_carrier(
            aux_np=aux_np,
            atoms_np=atoms_np,
            identity_np=ident_np,
            aatype_int=np.zeros((N,), dtype=np.int32),
            profile_f32=np.zeros((N, 31), dtype=np.float32),
            msa_indices=np.array([0], dtype=np.int64),
            template_passes=bad_pass,
        )

    # T > 0 path remains untouched and hashes distinctly from T == 0
    aux_np_1 = {**aux_np, "template_aatype": np.full((1, N), 21, dtype=np.int32)}
    passes1 = pack_template_passes_from_aux(
        aux_np_1["template_aatype"],
        np.zeros((1, N, 37, 3), dtype=np.float32),
        np.zeros((1, N, 37), dtype=np.float32),
        asym_id,
        tok_mask,
    )
    assert len(passes1) == 1 and passes1[0].repeat == 1
    carrier1 = build_packed_carrier(
        aux_np=aux_np_1,
        atoms_np=atoms_np,
        identity_np=ident_np,
        aatype_int=np.zeros((N,), dtype=np.int32),
        profile_f32=np.zeros((N, 31), dtype=np.float32),
        msa_indices=np.array([0], dtype=np.int64),
        template_passes=passes1,
    )
    assert carrier1.template_total_slots == 1 and carrier1.template_passes[0].repeat == 1
    d0, fin0 = AF3Adapter._hash_and_check_np_mapping(aux_np)
    d1, fin1 = AF3Adapter._hash_and_check_np_mapping(aux_np_1)
    assert fin0 is True and fin1 is True and d0 != d1


def test_pack_template_passes_full_onehot_dgram_roundtrip_vs_official_af3() -> None:
    """Verify full 39-bin one-hot roundtrip (not argmax) incl. diagonal, out-of-range, boundary, bin0, and chain split."""
    import jax.numpy as jnp
    from alphafold3.model.network import template_modules as af3_template_modules
    from alphafold3.model.scoring import scoring as af3_scoring

    # 8 tokens: tokens 0..6 valid (chain 1 = 0..4, chain 2 = 5..6), token 7 padded.
    # Place GLY CA (pseudo-beta for GLY = CA, atom idx 1) at carefully chosen distances from token 0:
    #   (0,0): d = 0.0       (diagonal -> all-zero -> -1)
    #   (0,1): d = 2.50      (< 3.25 min_bin -> all-zero -> -1)
    #   (0,2): d = 3.25      (exact min_bin boundary, strict > -> all-zero -> -1)
    #   (0,3): d = 3.50      (in bin 0 -> 0)
    #   (0,4): d = 12000.0   (dist2 = 1.44e8 >= 1e8 upper_breaks[-1] -> all-zero -> -1)
    #   (1,3): d = 1.00      (< 3.25 -> -1)
    #   (0,5): d = 6.00      (different asym_id -> multichain_2d=0 -> -1)
    #   (5,6): d = 60.0      (same chain 2, > 50.75 & dist2 < 1e8 -> top bin 38)
    N = 8
    tpl_aa = np.full((2, N), 20, dtype=np.int32)
    tpl_aa[0, :7] = 7  # GLY (pseudo-beta uses CA = dense atom idx 1)
    tpl_pos = np.zeros((2, N, 24, 3), dtype=np.float32)
    tpl_mask = np.zeros((2, N, 24), dtype=np.float32)
    ca_x = [0.0, 2.50, 3.25, 3.50, 12000.0, 6.00, 66.00, 0.0]
    for i in range(7):
        x = ca_x[i]
        tpl_pos[0, i, 0] = [x - 1.0, 0.0, 0.0]  # N
        tpl_pos[0, i, 1] = [x, 0.0, 0.0]        # CA
        tpl_pos[0, i, 2] = [x + 1.0, 0.5, 0.0]  # C
        tpl_mask[0, i, :3] = 1.0
    asym_id = np.array([1, 1, 1, 1, 1, 2, 2, 0], dtype=np.int32)
    tok_mask = np.array([1, 1, 1, 1, 1, 1, 1, 0], dtype=np.float32)

    passes = pack_template_passes_from_aux(tpl_aa, tpl_pos, tpl_mask, asym_id, tok_mask)
    assert len(passes) == 2
    p0 = passes[0]
    assert p0.has_geometry is True and p0.distogram_bin is not None
    dbin = p0.distogram_bin
    num_bins = int(p0.distogram_bins)
    assert num_bins == 39

    # Explicit point checks for every critical edge case
    for i in range(N):
        assert int(dbin[i, i]) == -1, f"Diagonal ({i},{i}) must encode all-zero (-1), got {dbin[i, i]}"
    assert int(dbin[0, 1]) == -1  # d=2.50 < 3.25
    assert int(dbin[0, 2]) == -1  # d=3.25 exact boundary (strict >)
    assert int(dbin[0, 3]) == 0   # d=3.50 ordinary bin 0
    assert int(dbin[0, 4]) == -1  # d=12000.0 -> dist2 >= 1e8
    assert int(dbin[0, 5]) == -1  # inter-chain masked
    assert int(dbin[5, 6]) == 38  # d=60.0 top bin 38
    assert int(dbin[0, 7]) == -1  # padded token

    # Full 39-bin one-hot roundtrip vs official AF3 dgram_from_positions * pseudo_beta_mask_2d
    dgram_cfg = af3_template_modules.TemplateEmbedding.Config().dgram_features
    pb_pos_ref, pb_msk_ref = af3_scoring.pseudo_beta_fn(
        jnp.asarray(tpl_aa[0]),
        jnp.asarray(tpl_pos[0] * tpl_mask[0][..., None]),
        jnp.asarray(tpl_mask[0]),
    )
    mc2d = ((asym_id[:, None] == asym_id[None, :]) & (tok_mask[:, None] > 0) & (tok_mask[None, :] > 0)).astype(np.float32)
    pb_msk_2d_ref = (np.asarray(pb_msk_ref)[:, None] * np.asarray(pb_msk_ref)[None, :]) * mc2d
    dgram_ref = np.asarray(af3_template_modules.dgram_from_positions(pb_pos_ref, dgram_cfg), dtype=np.float32)
    dgram_ref_masked = dgram_ref * pb_msk_2d_ref[..., None]

    # Reconstruct full [N, N, 39] one-hot exactly as CUDA ABI decodes distogram_bin (-1 -> all-zero)
    reconstructed = np.zeros((N, N, num_bins), dtype=np.float32)
    valid_ij = dbin >= 0
    ii, jj = np.nonzero(valid_ij)
    reconstructed[ii, jj, dbin[ii, jj]] = 1.0
    assert np.array_equal(reconstructed, dgram_ref_masked), (
        f"Full one-hot roundtrip mismatch: max_abs={np.max(np.abs(reconstructed - dgram_ref_masked))}"
    )
    assert np.array_equal(p0.pseudo_beta_mask_2d, pb_msk_2d_ref.astype(np.float32))

    # Different chain split (all single chain asym_id=1) changes multichain_2d & inter-chain pair (0,5)
    asym_single = np.array([1, 1, 1, 1, 1, 1, 1, 0], dtype=np.int32)
    passes_single = pack_template_passes_from_aux(tpl_aa, tpl_pos, tpl_mask, asym_single, tok_mask)
    assert int(passes_single[0].distogram_bin[0, 5]) > 0  # d=6.00 now intra-chain


def test_balanced_chunk512_and_native_invariance() -> None:
    """Balanced uses chunk512 for N<=384 and keeps stock 128/32 above 384; Native is strictly invariant."""
    from alphafold3.model.network import modules as af3_modules
    from hallucination_lab.contracts import (
        BALANCED_PAIR_ATTENTION_CHUNK_SIZE,
        STOCK_PAIR_ATTENTION_CHUNK_SIZE,
        PrecisionPolicy,
        build_af3_effective_kernel_policy_from_precision,
    )
    from hallucination_lab.core.af3_adapter import _build_af3_configs

    pol_native = PrecisionPolicy.for_tier("native")
    pol_balanced = PrecisionPolicy.for_tier("balanced")
    pol_fast = PrecisionPolicy.for_tier("fast")

    # Native (all 3 execution modes) stays strictly on stock chunking and omits compute_backend.
    _, _, gcfg_native = _build_af3_configs(pol_native, compute_backend="native")
    assert tuple(gcfg_native.pair_attention_chunk_size) == STOCK_PAIR_ATTENTION_CHUNK_SIZE
    for mode in ("auto", "speed", "memory"):
        ekp_nat = build_af3_effective_kernel_policy_from_precision(
            pol_native, compute_backend="native", execution_mode=mode
        )
        assert "compute_backend" not in ekp_nat

    # Even if someone passes balanced policy with compute_backend="native", chunking stays stock.
    _, _, gcfg_bal_nat = _build_af3_configs(pol_balanced, compute_backend="native")
    assert tuple(gcfg_bal_nat.pair_attention_chunk_size) == STOCK_PAIR_ATTENTION_CHUNK_SIZE

    # Balanced pr2_m2 gets ((192, 128), (384, 512), (1536, 128), (None, 32)) and truthful EKP disclosure.
    _, _, gcfg_bal = _build_af3_configs(pol_balanced, compute_backend="pr2_m2")
    assert tuple(gcfg_bal.pair_attention_chunk_size) == BALANCED_PAIR_ATTENTION_CHUNK_SIZE
    ekp_bal = build_af3_effective_kernel_policy_from_precision(
        pol_balanced, compute_backend="pr2_m2", execution_mode="auto"
    )
    assert ekp_bal["compute_backend"]["explicit_params_jit"] is True
    assert ekp_bal["compute_backend"]["pair_attention_chunk_size"] == [
        [192, 128],
        [384, 512],
        [1536, 128],
        [None, 32],
    ]

    # Fast JAX fallback keeps stock chunking and discloses explicit_params_jit=True.
    _, _, gcfg_fast = _build_af3_configs(pol_fast, compute_backend="pr2_m2")
    assert tuple(gcfg_fast.pair_attention_chunk_size) == STOCK_PAIR_ATTENTION_CHUNK_SIZE
    ekp_fast = build_af3_effective_kernel_policy_from_precision(
        pol_fast, compute_backend="pr2_m2", execution_mode="auto"
    )
    assert ekp_fast["compute_backend"]["explicit_params_jit"] is True
    assert ekp_fast["compute_backend"]["pair_attention_chunk_size"] == [
        [1536, 128],
        [None, 32],
    ]

    # Verify AF3 get_shard_size keeps stock 128 for small lengths <= 192 (e.g. VHH N=144),
    # uses 512 for medium lengths 193..384 (GFP 256 / SBP 304 / 3OGO 372-384), and preserves stock 128/32 above 384.
    spec = BALANCED_PAIR_ATTENTION_CHUNK_SIZE
    for n_tiny in (64, 128, 144, 192):
        assert af3_modules.get_shard_size(n_tiny, spec) == 128
    for n_med in (193, 256, 304, 372, 384):
        assert af3_modules.get_shard_size(n_med, spec) == 512
    for n_large in (385, 512, 640, 1024, 1536):
        assert af3_modules.get_shard_size(n_large, spec) == 128
    assert af3_modules.get_shard_size(2048, spec) == 32


def test_fast_cuda_distogram_postprocess_jit_matches_eager_fwd_and_vjp() -> None:
    """Fused JIT distogram postprocess matches eager forward, VJP gradients, and NaN propagation."""
    import jax
    import jax.numpy as jnp
    from alphafold3.model.network import distogram_head
    from hallucination_lab.core.af3_adapter import _get_fast_cuda_distogram_postprocess_jit

    cfg = distogram_head.DistogramHead.Config()
    rng = np.random.default_rng(1234)
    logits_np = rng.normal(size=(12, 12, int(cfg.num_bins))).astype(np.float32)
    mask_np = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=np.bool_)
    w_np = rng.normal(size=(12, 12)).astype(np.float32)

    fb, lb, nb = float(cfg.first_break), float(cfg.last_break), int(cfg.num_bins)
    contact_limit = float(distogram_head._CONTACT_THRESHOLD + distogram_head._CONTACT_EPSILON)

    def _eager(logits_fp32: jax.Array, seq_mask_t: jax.Array):
        probs_fp32 = jax.nn.softmax(logits_fp32, axis=-1)
        breaks = jnp.linspace(fb, lb, nb - 1, dtype=jnp.float32)
        bin_tops = jnp.append(breaks, breaks[-1] + (breaks[-1] - breaks[-2]))
        is_contact_bin = (bin_tops <= contact_limit).astype(jnp.float32)
        pair_valid_mask = seq_mask_t[:, None] & seq_mask_t[None, :]
        contact_probs_fp32 = (
            jnp.einsum("ijk,k->ij", probs_fp32, is_contact_bin, precision=jax.lax.Precision.HIGHEST)
            * pair_valid_mask.astype(jnp.float32)
        )
        finite_ok = (
            jnp.all(jnp.isfinite(logits_fp32))
            & jnp.all(jnp.isfinite(probs_fp32))
            & jnp.all(jnp.isfinite(contact_probs_fp32))
        )
        return logits_fp32, probs_fp32, contact_probs_fp32, breaks, pair_valid_mask, finite_ok

    jit_fn = _get_fast_cuda_distogram_postprocess_jit(
        first_break=fb, last_break=lb, num_bins=nb, output_dtype=jnp.float32
    )
    l_j = jnp.asarray(logits_np)
    m_j = jnp.asarray(mask_np)
    w_j = jnp.asarray(w_np)

    out_e = _eager(l_j, m_j)
    out_j = jit_fn(l_j, m_j)
    for ae, aj in zip(out_e, out_j):
        assert np.allclose(np.asarray(ae), np.asarray(aj), atol=1e-6, rtol=1e-6)
    assert bool(out_j[5]) is True

    g_e = jax.grad(lambda x: jnp.sum(_eager(x, m_j)[2] * w_j) + 0.1 * jnp.sum(_eager(x, m_j)[1][..., 0]))(l_j)
    g_j = jax.grad(lambda x: jnp.sum(jit_fn(x, m_j)[2] * w_j) + 0.1 * jnp.sum(jit_fn(x, m_j)[1][..., 0]))(l_j)
    assert np.allclose(np.asarray(g_e), np.asarray(g_j), atol=1e-6, rtol=1e-6)

    # NaN propagation check
    l_nan = logits_np.copy()
    l_nan[0, 0, 0] = np.nan
    out_nan = jit_fn(jnp.asarray(l_nan), m_j)
    assert bool(out_nan[5]) is False


def test_parallel_sha256_matches_single_file(tmp_path: Path) -> None:
    """Parallel SHA-256 bundle hashing matches single-file hashing and deduplicates paths."""
    from hallucination_lab.core.sbp_cuda_fast import (
        _FILE_SHA_CACHE,
        _cached_sha256_file,
        _cached_sha256_files_parallel,
    )

    files = []
    for i in range(4):
        p = tmp_path / f"shard_{i}.bin"
        p.write_bytes(bytes([(i * 31 + j) % 256 for j in range(4096)]))
        files.append(p)
    _FILE_SHA_CACHE.clear()
    par = _cached_sha256_files_parallel([files[0], files[1], files[2], files[3], files[1]])
    assert len(par) == 4
    _FILE_SHA_CACHE.clear()
    for p in files:
        assert par[p] == _cached_sha256_file(p)


# ---------------------------------------------------------------------------
# Regression tests: empty C error message fallback & fixed-token carrier cache
# ---------------------------------------------------------------------------


class _FakeGradLib:
    """Minimal CPU ctypes stand-in for libsbp_af3_grad_r10.so."""

    def __init__(self, fwd_ref: list[Any], *, last_err: bytes | None = b"") -> None:
        self._fwd_ref = fwd_ref
        self.last_err: bytes | None = last_err
        self.set_carrier_calls: int = 0
        self.bound_aatype: np.ndarray | None = None
        self.bound_profile: np.ndarray | None = None
        self.saved_generation: int = 0

    def sbp_grad_last_error(self) -> bytes | None:
        return self.last_err

    def sbp_grad_create(self, cfg_p: Any, handle_p: Any) -> int:
        handle_p._obj.value = 101
        return 0

    def sbp_grad_destroy(self, handle: Any) -> None:
        return None

    def sbp_grad_probe_readiness(self, handle: Any, r_p: Any) -> int:
        r = r_p._obj
        r.weights_frozen = 1
        r.nonzero_weight_grad_ptrs = 0
        r.saved_generation = self.saved_generation
        return 0

    def sbp_grad_set_carrier(self, handle: Any, c_obj_p: Any, aux_p: Any) -> int:
        c_obj = c_obj_p._obj
        n = int(c_obj.tokens)
        self.bound_aatype = np.ctypeslib.as_array(c_obj.aatype, shape=(n,)).copy()
        self.bound_profile = np.ctypeslib.as_array(c_obj.profile, shape=(n, 31)).copy()
        self.set_carrier_calls += 1
        return 0

    def sbp_grad_forward_save(
        self,
        handle: Any,
        prev_p: Any,
        soft_p: Any,
        opts_p: Any,
        logits_p: Any,
        out_space: int,
        stats_p: Any,
    ) -> int:
        import ctypes as C
        from hallucination_lab.core.sbp_cuda_fast import MemorySpace, PairDtype

        prev = prev_p._obj
        n = int(prev.tokens)
        logits = np.ctypeslib.as_array(logits_p, shape=(n, n, 64))
        logits.fill(0.0)
        if int(prev.prev_pair_dtype) != int(PairDtype.NONE):
            if int(prev.memory_space) == int(MemorySpace.HOST) and prev.prev_pair:
                pair = np.ctypeslib.as_array(
                    C.cast(int(prev.prev_pair), C.POINTER(C.c_float)),
                    shape=(n, n, 128),
                )
            else:
                pair = self._fwd_ref[0].last_pair
            logits[:, 0, :32] = pair[:, 0, :32]
        self.saved_generation += 1
        return 0


class _FakeFwdLib:
    """Minimal CPU ctypes stand-in for libsbp_af3_trunk_r10.so mirroring sbpSoftTargetFeatK."""

    def __init__(self, *, last_err: bytes | None = b"") -> None:
        self.last_err: bytes | None = last_err
        self.set_carrier_calls: int = 0
        self.run_calls: int = 0
        self.bound_aatype: np.ndarray | None = None
        self.bound_profile: np.ndarray | None = None
        self.last_pair: np.ndarray | None = None
        self.last_profile_mode: int | None = None
        self.last_profile_seq_is_null: bool | None = None

    def sbp_trunk_last_error(self) -> bytes | None:
        return self.last_err

    def sbp_trunk_create(self, cfg_p: Any, handle_p: Any) -> int:
        handle_p._obj.value = 202
        return 0

    def sbp_trunk_destroy(self, handle: Any) -> None:
        return None

    def sbp_trunk_set_carrier(self, handle: Any, c_obj_p: Any) -> int:
        c_obj = c_obj_p._obj
        n = int(c_obj.tokens)
        self.bound_aatype = np.ctypeslib.as_array(c_obj.aatype, shape=(n,)).copy()
        self.bound_profile = np.ctypeslib.as_array(c_obj.profile, shape=(n, 31)).copy()
        self.set_carrier_calls += 1
        return 0

    def sbp_trunk_run(self, handle: Any, soft_p: Any, opts_p: Any, outs_p: Any, stats_p: Any) -> int:
        assert self.bound_aatype is not None and self.bound_profile is not None
        from hallucination_lab.core.sbp_cuda_fast import ProfileMode
        soft = soft_p._obj
        opts = opts_p._obj
        outs = outs_p._obj
        stats = stats_p._obj
        if soft.profile_seq and int(soft.profile_mode) != int(ProfileMode.REPLACE):
            self.last_err = b"soft_seq.profile_seq is only allowed when profile_mode is SBP_TRUNK_PROFILE_REPLACE"
            return 1
        self.last_profile_mode = int(soft.profile_mode)
        self.last_profile_seq_is_null = not bool(soft.profile_seq)
        n = int(soft.tokens)
        dmask = np.ctypeslib.as_array(soft.design_mask, shape=(n,))
        pseudo = np.ctypeslib.as_array(soft.pseudo_seq, shape=(n, 31))
        if soft.profile_seq:
            prof_soft = np.ctypeslib.as_array(soft.profile_seq, shape=(n, 31))
        else:
            prof_soft = pseudo

        # Mirror sbpSoftTargetFeatK: fixed tokens (dmask == 0) read bound carrier;
        # editable tokens (dmask != 0) read soft_seq.
        eff_prof = np.where(dmask[:, None] != 0, prof_soft, self.bound_profile).astype(np.float32)
        eff_aa = np.where(dmask != 0, pseudo.argmax(axis=-1), self.bound_aatype).astype(np.float32)

        pair = np.zeros((n, n, 128), dtype=np.float32)
        pair[:, 0, :31] = eff_prof
        pair[:, 0, 31] = eff_aa
        self.last_pair = pair.copy()
        if outs.pair:
            dst_pair = np.ctypeslib.as_array(outs.pair, shape=(n, n, 128))
            dst_pair[...] = pair
        if outs.single:
            dst_single = np.ctypeslib.as_array(outs.single, shape=(n, 384))
            dst_single.fill(0.0)
        stats.passes_run = int(opts.recycles) + 1
        self.run_calls += 1
        return 0

    def sbp_trunk_last_device_view(self, handle: Any, dv_p: Any) -> int:
        from hallucination_lab.core.sbp_cuda_fast import PairDtype

        dv = dv_p._obj
        dv.pair_dtype = int(PairDtype.F32)
        dv.pair = 0
        dv.single = None
        return 0


def _make_cpu_fast_cuda_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from hallucination_lab.core import sbp_cuda_fast

    fake_fwd = _FakeFwdLib()
    fwd_ref = [fake_fwd]
    fake_grad = _FakeGradLib(fwd_ref)

    monkeypatch.setattr(sbp_cuda_fast, "_preload_cuda13_runtime", lambda _dir: None)
    monkeypatch.setattr(sbp_cuda_fast, "_bind_grad_lib", lambda _p: fake_grad)
    monkeypatch.setattr(sbp_cuda_fast, "_bind_fwd_lib", lambda _p: fake_fwd)

    bundle = sbp_cuda_fast.VerifiedFastCudaBundle(
        cuda_dir=tmp_path,
        grad_lib_path=tmp_path / "libsbp_af3_grad_r10.so",
        fwd_lib_path=tmp_path / "libsbp_af3_trunk_r10.so",
        weight_bundle_dir=tmp_path / "bundle",
        checkpoint_sha256="2" * 64,
        manifest_sha256="3" * 64,
        grad_lib_sha256="0" * 64,
        fwd_lib_sha256="1" * 64,
    )
    rt = sbp_cuda_fast.SbpCudaFastRuntime(bundle, device_id=0, msa_cap=64, deterministic=True)
    return rt, fake_grad, fake_fwd


def _prepare_fixed_profile_case(
    *,
    homolog_aa_pos0: str,
    state_id: str = "s_bg",
    design_residues: tuple[int, ...] = (1, 2),
):
    from hallucination_lab.contracts import DesignBinding, SeqRepresentationParams
    from hallucination_lab.core.features import FeatureStrategy, make_step_masks
    from hallucination_lab.core.inputs import InputPrepare, ProblemInputSpec, ProteinChainInput, StateInputSpec
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.core.representation import SequenceRepresentation
    from hallucination_lab.core.schedule import make_schedule_state

    seq = "ACDEFG"
    # Uppercase homologs with zero insertions keep deletion_mean/deletion_matrix identical.
    # msa_crop_size=2 keeps rows 0..1 (paired+unpaired query rows) identical in msa_static_rows,
    # while uncropped homologs shift static_homolog_profile_counts at fixed token 0.
    a3m = "\n".join([
        ">query",
        seq,
        ">hom_0_shared",
        "ACDEFK",
        ">hom_1_tail",
        homolog_aa_pos0 + "CDEFH",
        ">hom_2_tail",
        homolog_aa_pos0 + "CDEFI",
        ">hom_3_tail",
        homolog_aa_pos0 + "CDEFL",
    ]) + "\n"

    bindings = (
        [DesignBinding(var_id="v0", var_indices=tuple(range(len(design_residues))), chain_id="A", residue_indices=design_residues)]
        if design_residues
        else []
    )
    prepared = InputPrepare().prepare(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id=state_id,
                    chains=[ProteinChainInput(chain_id="A", sequence=seq, unpaired_msa=a3m)],
                    design_bindings=bindings,
                    token_buckets=(8,),
                    msa_crop_size=2,
                )
            ],
            design_vars={"v0": len(design_residues)} if design_residues else {},
            precision_policy=PrecisionPolicy.fast_af3(),
            root_seed=17,
            msa_sampling="fixed",
            msa_num_msa=1,
        )
    )

    def _assemble(v_override: dict[str, jax.Array] | None = None):
        st = prepared.state_statics[state_id]
        topo = prepared.topology_maps[state_id]
        v = prepared.init_vars if v_override is None else v_override
        sched = make_schedule_state(
            step_index=0,
            total_steps=1,
            is_terminal=False,
            phase_id="p0",
            rep_params=SeqRepresentationParams(
                mode="soft",
                alpha=1.0,
                temperature=1.0,
                soft_weight=1.0,
                hard_weight=0.0,
                msa_query_grad=True,
                profile_grad=True,
            ),
            atomic_feature_mode="fixed_x",
            recycle_count=1,
            recycle_grad_mode="last_only",
            loss_params={},
            opt_params={},
            internal_state={},
        )
        rep_eng = SequenceRepresentation()
        hd = rep_eng.project_hard(
            v, prepared.design_space, prepared.state_statics, prepared.topology_maps,
            sched, jax.random.PRNGKey(0), "d0",
        )
        rep = rep_eng.apply(v, sched, hd, jax.random.PRNGKey(0))
        fs = FeatureStrategy()
        ident = fs.build_model_identity(st, topo, hd)
        atom_map = fs.prepare_atom_map(st, topo, hd, "fixed_x")
        masks = make_step_masks(prepared.static_masks[state_id], atom_map)
        binding = MultistateBinder().bind_state_seq(rep, st, topo, masks)
        feats = fs.assemble_step_features(
            st, topo, masks, atom_map, ident, binding,
            prepared.design_space.aa_alphabet, "fixed_x", sched.rep_params,
        )
        return feats, atom_map, ident

    return prepared, _assemble


def test_fast_cuda_check_error_empty_message_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """_check_grad and _check_fwd raise RuntimeError (never NameError) on empty/None last_error."""
    rt, fake_grad, fake_fwd = _make_cpu_fast_cuda_runtime(monkeypatch, tmp_path)
    try:
        rt._check_grad(0, "ok_grad")
        rt._check_fwd(0, "ok_fwd")

        for empty_msg in (b"", None):
            fake_grad.last_err = empty_msg
            with pytest.raises(RuntimeError, match=r"sbp_grad_forward_save failed \(-3\): unknown"):
                rt._check_grad(-3, "sbp_grad_forward_save")

        fake_grad.last_err = b"grad_boom"
        with pytest.raises(RuntimeError, match=r"sbp_grad_forward_save failed \(-4\): grad_boom"):
            rt._check_grad(-4, "sbp_grad_forward_save")

        assert rt._fwd_lib is None
        with pytest.raises(RuntimeError, match=r"sbp_trunk_create failed \(-5\): unknown"):
            rt._check_fwd(-5, "sbp_trunk_create")

        rt._fwd_lib = fake_fwd
        for empty_msg in (b"", None):
            fake_fwd.last_err = empty_msg
            with pytest.raises(RuntimeError, match=r"sbp_trunk_run failed \(-6\): unknown"):
                rt._check_fwd(-6, "sbp_trunk_run")

        fake_fwd.last_err = b"fwd_boom"
        with pytest.raises(RuntimeError, match=r"sbp_trunk_run failed \(-7\): fwd_boom"):
            rt._check_fwd(-7, "sbp_trunk_run")
    finally:
        rt.close()


def test_fast_cuda_carrier_cache_editable_hit_and_fixed_miss_rebinds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Carrier cache hits when only editable tokens change, but misses and rebinds when fixed aatype/profile change."""
    from hallucination_lab.core.af3_adapter import AF3Adapter, LoadedAF3Params, pack_atom_features, pack_identity, pack_step_features

    monkeypatch.setenv(FAST_CUDA_DISABLE_ENV, "1")
    pol = PrecisionPolicy.fast_af3()
    dummy_loaded = LoadedAF3Params(
        params={},
        scope_count=1,
        tensor_count=0,
        dtype_histogram={"float32": 0},
        identifier_hex="deadbeef",
        weights_digest="a" * 64,
        model_digest="b" * 64,
        precision_policy=pol,
    )
    adapter = AF3Adapter(dummy_loaded, num_msa=1, msa_sampling="fixed")
    rt, fake_grad, fake_fwd = _make_cpu_fast_cuda_runtime(monkeypatch, tmp_path)
    try:
        _, assemble_a = _prepare_fixed_profile_case(homolog_aa_pos0="G")
        feats, atom_map, ident = assemble_a()
        diff, aux, _ = pack_step_features(feats)
        atoms = pack_atom_features(atom_map)
        ident_num = pack_identity(ident)
        aux_np, aux_sha, _ = adapter._get_fast_cuda_aux_np(aux)
        atoms_np, atoms_sha, _ = adapter._get_fast_cuda_atoms_np(atoms)
        ident_np, ident_sha, _ = adapter._get_fast_cuda_ident_np(ident_num)

        aa0 = np.asarray(diff.aatype_feat, dtype=np.float32).copy()
        mq0 = np.asarray(diff.msa_query_seq_32, dtype=np.float32).copy()
        pr0 = np.asarray(diff.profile, dtype=np.float32).copy()
        rng = jax.random.PRNGKey(0)
        cfg_key = ("s_bg", aux_sha, atoms_sha, ident_sha, 1)
        stats = {"hits": 0, "misses": 0, "stores": 0, "same_step_bypasses": 0, "non_finite_rejects": 0}

        # 1. Cold build & forward
        c1, hyb1 = rt.get_or_build_carrier_and_hybrid(
            aux_key=aux_sha, atom_map_digest=atoms_sha, identity_digest=ident_sha,
            aux_np=aux_np, atoms_np=atoms_np, identity_np=ident_np,
            aatype_f32=aa0, msa_query_f32=mq0, profile_f32=pr0,
            num_msa=1, msa_sampling="fixed", msa_query_grad=True, rng_key=rng, recycles=1,
        )
        logits1, _, _ = rt.forward_and_save(
            c1, hyb1, recycles=1, state_id="s_bg", prefix_config_key=cfg_key,
            diff_bytes=(aa0.tobytes(), mq0.tobytes(), pr0.tobytes()),
            rng_bytes=b"rng0", rng_seed_u64=1, enable_cross_step_prefix=True, prefix_stats=stats,
        )
        assert fake_fwd.set_carrier_calls == 1
        assert fake_fwd.run_calls == 1
        assert np.allclose(logits1[0, 0, :31], pr0[0])

        # 2. Same fixed & editable values -> carrier HIT & prefix HIT
        c2, hyb2 = rt.get_or_build_carrier_and_hybrid(
            aux_key=aux_sha, atom_map_digest=atoms_sha, identity_digest=ident_sha,
            aux_np=aux_np, atoms_np=atoms_np, identity_np=ident_np,
            aatype_f32=aa0, msa_query_f32=mq0, profile_f32=pr0,
            num_msa=1, msa_sampling="fixed", msa_query_grad=True, rng_key=rng, recycles=1,
        )
        assert c2 is c1
        logits2, _, _ = rt.forward_and_save(
            c2, hyb2, recycles=1, state_id="s_bg", prefix_config_key=cfg_key,
            diff_bytes=(aa0.tobytes(), mq0.tobytes(), pr0.tobytes()),
            rng_bytes=b"rng0", rng_seed_u64=1, enable_cross_step_prefix=True, prefix_stats=stats,
        )
        assert fake_fwd.set_carrier_calls == 1
        assert stats["hits"] == 1
        assert np.allclose(logits2, logits1)

        # 3. Mutate ONLY editable tokens (1, 2) -> carrier MUST STILL HIT (no rebuild/rebind)
        aa_ed = aa0.copy()
        mq_ed = mq0.copy()
        pr_ed = pr0.copy()
        for tok in (1, 2):
            aa_ed[tok] = 0.0
            aa_ed[tok, 17] = 1.0  # W
            mq_ed[tok] = 0.0
            mq_ed[tok, 17] = 1.0
            pr_ed[tok] = 0.0
            pr_ed[tok, 17] = 1.0
        c3, hyb3 = rt.get_or_build_carrier_and_hybrid(
            aux_key=aux_sha, atom_map_digest=atoms_sha, identity_digest=ident_sha,
            aux_np=aux_np, atoms_np=atoms_np, identity_np=ident_np,
            aatype_f32=aa_ed, msa_query_f32=mq_ed, profile_f32=pr_ed,
            num_msa=1, msa_sampling="fixed", msa_query_grad=True, rng_key=rng, recycles=1,
        )
        assert c3 is c1
        logits3, _, _ = rt.forward_and_save(
            c3, hyb3, recycles=1, state_id="s_bg", prefix_config_key=cfg_key,
            diff_bytes=(aa_ed.tobytes(), mq_ed.tobytes(), pr_ed.tobytes()),
            rng_bytes=b"rng0", rng_seed_u64=1, enable_cross_step_prefix=True, prefix_stats=stats,
        )
        assert fake_fwd.set_carrier_calls == 1
        assert np.allclose(logits3[1, 0, :31], pr_ed[1])

        # 4. Mutate FIXED token 0 profile with identical aux/atom/ident/msa keys -> MUST MISS & rebind
        pr_fix = pr0.copy()
        pr_fix[0] = 0.0
        pr_fix[0, 17] = 0.75
        pr_fix[0, 0] = 0.25
        c4, hyb4 = rt.get_or_build_carrier_and_hybrid(
            aux_key=aux_sha, atom_map_digest=atoms_sha, identity_digest=ident_sha,
            aux_np=aux_np, atoms_np=atoms_np, identity_np=ident_np,
            aatype_f32=aa0, msa_query_f32=mq0, profile_f32=pr_fix,
            num_msa=1, msa_sampling="fixed", msa_query_grad=True, rng_key=rng, recycles=1,
        )
        assert c4 is not c1
        assert np.allclose(c4.profile[0], pr_fix[0])
        logits4, _, _ = rt.forward_and_save(
            c4, hyb4, recycles=1, state_id="s_bg", prefix_config_key=cfg_key,
            diff_bytes=(aa0.tobytes(), mq0.tobytes(), pr_fix.tobytes()),
            rng_bytes=b"rng0", rng_seed_u64=1, enable_cross_step_prefix=True, prefix_stats=stats,
        )
        assert fake_fwd.set_carrier_calls == 2
        assert fake_fwd.bound_profile is not None and np.allclose(fake_fwd.bound_profile[0], pr_fix[0])
        assert np.allclose(logits4[0, 0, :31], pr_fix[0])

        # 5. Mutate FIXED token 3 aatype with identical aux/atom/ident/msa keys -> MUST MISS & rebind
        aa_fix = aa0.copy()
        aa_fix[3] = 0.0
        aa_fix[3, 19] = 1.0  # V (19) instead of E
        c5, hyb5 = rt.get_or_build_carrier_and_hybrid(
            aux_key=aux_sha, atom_map_digest=atoms_sha, identity_digest=ident_sha,
            aux_np=aux_np, atoms_np=atoms_np, identity_np=ident_np,
            aatype_f32=aa_fix, msa_query_f32=mq0, profile_f32=pr_fix,
            num_msa=1, msa_sampling="fixed", msa_query_grad=True, rng_key=rng, recycles=1,
        )
        assert c5 is not c4
        assert int(c5.aatype[3]) == 19
        logits5, _, _ = rt.forward_and_save(
            c5, hyb5, recycles=1, state_id="s_bg", prefix_config_key=cfg_key,
            diff_bytes=(aa_fix.tobytes(), mq0.tobytes(), pr_fix.tobytes()),
            rng_bytes=b"rng0", rng_seed_u64=1, enable_cross_step_prefix=True, prefix_stats=stats,
        )
        assert fake_fwd.set_carrier_calls == 3
        assert fake_fwd.bound_aatype is not None and int(fake_fwd.bound_aatype[3]) == 19
        assert float(logits5[3, 0, 31]) == 19.0

        # 6. Pure-eval (editable_token_mask all zeros): changing residue 1 aatype MUST MISS & rebind
        aux_eval = dict(aux_np)
        aux_eval["editable_token_mask"] = np.zeros_like(aux_np["editable_token_mask"])
        c6a, hyb6a = rt.get_or_build_carrier_and_hybrid(
            aux_key="eval_aux", atom_map_digest=atoms_sha, identity_digest=ident_sha,
            aux_np=aux_eval, atoms_np=atoms_np, identity_np=ident_np,
            aatype_f32=aa0, msa_query_f32=mq0, profile_f32=pr0,
            num_msa=1, msa_sampling="fixed", msa_query_grad=False, rng_key=rng, recycles=1,
        )
        c6b, hyb6b = rt.get_or_build_carrier_and_hybrid(
            aux_key="eval_aux", atom_map_digest=atoms_sha, identity_digest=ident_sha,
            aux_np=aux_eval, atoms_np=atoms_np, identity_np=ident_np,
            aatype_f32=aa_ed, msa_query_f32=mq_ed, profile_f32=pr_ed,
            num_msa=1, msa_sampling="fixed", msa_query_grad=False, rng_key=rng, recycles=1,
        )
        assert c6b is not c6a
        assert int(c6b.aatype[1]) == 17
    finally:
        rt.close()


def test_fast_cuda_feature_strategy_background_msa_profile_change_rebinds_carrier(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Built-in FeatureStrategy MSA background profile change must miss carrier cache through AF3Adapter.forward."""
    from hallucination_lab.core.af3_adapter import AF3Adapter, LoadedAF3Params, pack_atom_features, pack_identity, pack_step_features

    monkeypatch.setenv(FAST_CUDA_DISABLE_ENV, "1")
    pol = PrecisionPolicy.fast_af3()
    dummy_loaded = LoadedAF3Params(
        params={},
        scope_count=1,
        tensor_count=0,
        dtype_histogram={"float32": 0},
        identifier_hex="deadbeef",
        weights_digest="a" * 64,
        model_digest="b" * 64,
        precision_policy=pol,
    )
    adapter = AF3Adapter(dummy_loaded, num_msa=1, msa_sampling="fixed")
    rt, fake_grad, fake_fwd = _make_cpu_fast_cuda_runtime(monkeypatch, tmp_path)
    adapter._fast_cuda_runtime = rt
    try:
        prep_g, assemble_g = _prepare_fixed_profile_case(homolog_aa_pos0="G", state_id="s_bg")
        _, assemble_w = _prepare_fixed_profile_case(homolog_aa_pos0="W", state_id="s_bg")

        feats_g, atom_g, ident_g = assemble_g()
        feats_w, atom_w, ident_w = assemble_w()

        # Verify built-in FeatureStrategy produces identical aux/atom/ident digests while changing fixed profile!
        _, aux_g, _ = pack_step_features(feats_g)
        _, aux_w, _ = pack_step_features(feats_w)
        _, aux_sha_g, _ = adapter._get_fast_cuda_aux_np(aux_g)
        _, aux_sha_w, _ = adapter._get_fast_cuda_aux_np(aux_w)
        _, atoms_sha_g, _ = adapter._get_fast_cuda_atoms_np(pack_atom_features(atom_g))
        _, atoms_sha_w, _ = adapter._get_fast_cuda_atoms_np(pack_atom_features(atom_w))
        _, ident_sha_g, _ = adapter._get_fast_cuda_ident_np(pack_identity(ident_g))
        _, ident_sha_w, _ = adapter._get_fast_cuda_ident_np(pack_identity(ident_w))
        assert aux_sha_g == aux_sha_w
        assert atoms_sha_g == atoms_sha_w
        assert ident_sha_g == ident_sha_w
        prof_g0 = np.asarray(feats_g.profile[0], dtype=np.float32)
        prof_w0 = np.asarray(feats_w.profile[0], dtype=np.float32)
        assert not np.allclose(prof_g0, prof_w0)

        rng = jax.random.PRNGKey(0)

        # 1. Forward on background MSA G -> binds Carrier G
        out_g = adapter.forward(
            feats_g, atom_g, ident_g, 1, rng, recycle_grad_mode="last_only", return_aux_embeddings=False
        )
        assert fake_fwd.set_carrier_calls == 1
        assert np.allclose(np.asarray(out_g.distogram.logits[0, 0, :31]), prof_g0)

        # 2. Mutate editable design_vars on same background MSA G -> carrier HIT (no rebind)
        v_mut = {"v0": prep_g.init_vars["v0"] + jnp.asarray(np.linspace(-2.0, 2.0, 40, dtype=np.float32).reshape(2, 20))}
        feats_g2, atom_g2, ident_g2 = assemble_g(v_mut)
        out_g2 = adapter.forward(
            feats_g2, atom_g2, ident_g2, 1, rng, recycle_grad_mode="last_only", return_aux_embeddings=False
        )
        assert fake_fwd.set_carrier_calls == 1
        assert np.allclose(
            np.asarray(out_g2.distogram.logits[1, 0, :31]),
            np.asarray(feats_g2.profile[1], dtype=np.float32),
        )

        # 3. Forward on background MSA W (same aux/atom/ident digests, different fixed profile) -> MUST MISS & rebind!
        out_w = adapter.forward(
            feats_w, atom_w, ident_w, 1, rng, recycle_grad_mode="last_only", return_aux_embeddings=False
        )
        assert fake_fwd.set_carrier_calls == 2
        assert fake_fwd.bound_profile is not None and np.allclose(fake_fwd.bound_profile[0], prof_w0)
        assert np.allclose(np.asarray(out_w.distogram.logits[0, 0, :31]), prof_w0)
    finally:
        rt.close()


def test_fast_cuda_query_only_preserves_msa_background_profile_at_recycles_gt0(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """R>0 prefix must never drop built-in FeatureStrategy MSA background profile under QUERY_ONLY,
    while keeping QUERY_ONLY fast path when no background MSA shifts design profile."""
    from hallucination_lab.contracts import DesignBinding, SeqRepresentationParams
    from hallucination_lab.core.af3_adapter import (
        AF3Adapter,
        LoadedAF3Params,
        pack_atom_features,
        pack_identity,
        pack_step_features,
    )
    from hallucination_lab.core.features import FeatureStrategy, make_step_masks
    from hallucination_lab.core.inputs import InputPrepare, ProblemInputSpec, ProteinChainInput, StateInputSpec
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.core.representation import SequenceRepresentation
    from hallucination_lab.core.sbp_cuda_fast import ProfileMode
    from hallucination_lab.core.schedule import make_schedule_state

    def _build_case(*, unpaired_msa: str, num_msa: int, msa_crop_size: int = 2):
        seq = "ACDEFG"
        prepared = InputPrepare().prepare(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s_prof",
                        chains=[ProteinChainInput(chain_id="A", sequence=seq, unpaired_msa=unpaired_msa)],
                        design_bindings=[
                            DesignBinding(var_id="v0", var_indices=(0, 1), chain_id="A", residue_indices=(1, 2))
                        ],
                        token_buckets=(8,),
                        msa_crop_size=msa_crop_size,
                    )
                ],
                design_vars={"v0": 2},
                precision_policy=PrecisionPolicy.fast_af3(),
                root_seed=17,
                msa_sampling="fixed",
                msa_num_msa=num_msa,
            )
        )
        st = prepared.state_statics["s_prof"]
        topo = prepared.topology_maps["s_prof"]
        v = {
            "v0": prepared.init_vars["v0"]
            + jnp.asarray(np.linspace(-2.0, 2.0, 40, dtype=np.float32).reshape(2, 20))
        }
        sched = make_schedule_state(
            step_index=0,
            total_steps=1,
            is_terminal=False,
            phase_id="p0",
            rep_params=SeqRepresentationParams(
                mode="soft",
                alpha=1.0,
                temperature=1.0,
                soft_weight=1.0,
                hard_weight=0.0,
                msa_query_grad=True,
                profile_grad=True,
            ),
            atomic_feature_mode="fixed_x",
            recycle_count=1,
            recycle_grad_mode="last_only",
            loss_params={},
            opt_params={},
            internal_state={},
        )
        rep_eng = SequenceRepresentation()
        hd = rep_eng.project_hard(
            v, prepared.design_space, prepared.state_statics, prepared.topology_maps,
            sched, jax.random.PRNGKey(0), "d0",
        )
        rep = rep_eng.apply(v, sched, hd, jax.random.PRNGKey(0))
        fs = FeatureStrategy()
        ident = fs.build_model_identity(st, topo, hd)
        atom_map = fs.prepare_atom_map(st, topo, hd, "fixed_x")
        masks = make_step_masks(prepared.static_masks["s_prof"], atom_map)
        binding = MultistateBinder().bind_state_seq(rep, st, topo, masks)
        feats = fs.assemble_step_features(
            st, topo, masks, atom_map, ident, binding,
            prepared.design_space.aa_alphabet, "fixed_x", sched.rep_params,
        )
        return feats, atom_map, ident

    def _make_adapter(num_msa: int):
        monkeypatch.setenv(FAST_CUDA_DISABLE_ENV, "1")
        dummy_loaded = LoadedAF3Params(
            params={},
            scope_count=1,
            tensor_count=0,
            dtype_histogram={"float32": 0},
            identifier_hex="deadbeef",
            weights_digest="a" * 64,
            model_digest="b" * 64,
            precision_policy=PrecisionPolicy.fast_af3(),
        )
        ad = AF3Adapter(dummy_loaded, num_msa=num_msa, msa_sampling="fixed")
        rt, fake_grad, fake_fwd = _make_cpu_fast_cuda_runtime(monkeypatch, tmp_path)
        ad._fast_cuda_runtime = rt
        return ad, rt, fake_grad, fake_fwd

    homolog_a3m = "\n".join([
        ">query", "ACDEFG",
        ">hom_0", "GCDEFK",
        ">hom_1", "GCDEFH",
        ">hom_2", "GCDEFI",
        ">hom_3", "GCDEFL",
    ]) + "\n"
    rng = jax.random.PRNGKey(0)

    # Case A: Full MSA background with num_msa=2 (rows 0 & 1 both active query cells, design profile != aatype).
    # C ABI QUERY_ONLY forbids profile_seq while REPLACE only injects row 0 -> MUST refuse silent drop & route to JAX fallback!
    ad_bg2, rt_bg2, _, fwd_bg2 = _make_adapter(num_msa=2)
    try:
        feats_bg2, atom_bg2, ident_bg2 = _build_case(unpaired_msa=homolog_a3m, num_msa=2, msa_crop_size=2)
        diff_bg2, aux_bg2, meta_bg2 = pack_step_features(feats_bg2)
        atoms_bg2 = pack_atom_features(atom_bg2)
        ident_num_bg2 = pack_identity(ident_bg2)

        # Verify built-in FeatureStrategy indeed shifts both fixed (0) and design (1, 2) profiles away from aatype
        assert not np.allclose(np.asarray(feats_bg2.profile[1]), np.asarray(feats_bg2.aatype_feat[1]))
        assert not np.allclose(np.asarray(feats_bg2.profile[0]), np.asarray(feats_bg2.aatype_feat[0]))

        res_bg2 = ad_bg2._try_run_fast_cuda_prepacked(
            state_id=meta_bg2.state_id,
            num_tokens=int(meta_bg2.num_tokens),
            topology_digest=meta_bg2.topology_digest,
            atom_map_digest=atom_bg2.atom_map_digest,
            identity_digest=ident_bg2.identity_digest,
            msa_selection_digest=meta_bg2.msa_selection_digest,
            msa_query_grad=bool(meta_bg2.msa_query_grad),
            recycles=1,
            recycle_grad_mode="last_only",
            return_aux_embeddings=False,
            diff=diff_bg2,
            aux=aux_bg2,
            atoms=atoms_bg2,
            identity=ident_num_bg2,
            rng_key=rng,
        )
        assert res_bg2 is None
        assert fwd_bg2.run_calls == 0
        fb_info = ad_bg2.fast_cuda_execution_stats()
        assert "fast_cuda_recycles_gt0_query_only_distinct_profile_requires_jax_fallback" in fb_info["runtime_fallback_reasons"]

        # Direct SbpCudaFastRuntime call in the same incompatible state must raise ValueError, never drop profile
        aux_np, aux_sha, _ = ad_bg2._get_fast_cuda_aux_np(aux_bg2)
        atoms_np, atoms_sha, _ = ad_bg2._get_fast_cuda_atoms_np(atoms_bg2)
        ident_np, ident_sha, _ = ad_bg2._get_fast_cuda_ident_np(ident_num_bg2)
        aa_np = np.asarray(diff_bg2.aatype_feat, dtype=np.float32)
        mq_np = np.asarray(diff_bg2.msa_query_seq_32, dtype=np.float32)
        pr_np = np.asarray(diff_bg2.profile, dtype=np.float32)
        c_bg2, hyb_bg2 = rt_bg2.get_or_build_carrier_and_hybrid(
            aux_key=aux_sha, atom_map_digest=atoms_sha, identity_digest=ident_sha,
            aux_np=aux_np, atoms_np=atoms_np, identity_np=ident_np,
            aatype_f32=aa_np, msa_query_f32=mq_np, profile_f32=pr_np,
            num_msa=2, msa_sampling="fixed", msa_query_grad=True, rng_key=rng, recycles=1,
        )
        with pytest.raises(ValueError, match="QUERY_ONLY cannot preserve design profile"):
            rt_bg2.forward_and_save(
                c_bg2, hyb_bg2, recycles=1, state_id="s_prof", prefix_config_key=("k",),
                diff_bytes=(aa_np.tobytes(), mq_np.tobytes(), pr_np.tobytes()),
                rng_bytes=b"r", rng_seed_u64=1, enable_cross_step_prefix=False, prefix_stats=None,
            )
    finally:
        rt_bg2.close()

    # Case B: Pure query-only (empty unpaired_msa, num_msa=2) -> design profile == aatype bit-exact.
    # MUST preserve Fast CUDA QUERY_ONLY fast path without JAX fallback!
    ad_q2, rt_q2, _, fwd_q2 = _make_adapter(num_msa=2)
    try:
        feats_q2, atom_q2, ident_q2 = _build_case(unpaired_msa="", num_msa=2, msa_crop_size=2)
        assert np.array_equal(np.asarray(feats_q2.profile[1:3]), np.asarray(feats_q2.aatype_feat[1:3]))
        out_q2 = ad_q2.forward(
            feats_q2, atom_q2, ident_q2, 1, rng, recycle_grad_mode="last_only", return_aux_embeddings=False
        )
        assert fwd_q2.run_calls == 1
        assert fwd_q2.last_profile_mode == int(ProfileMode.QUERY_ONLY)
        assert fwd_q2.last_profile_seq_is_null is True
        assert ad_q2.fast_cuda_execution_stats()["runtime_jax_fallback_calls"] == 0
        # Fixed (0) and design (1, 2) tokens both match FeatureStrategy required profile
        assert np.allclose(np.asarray(out_q2.distogram.logits[0, 0, :31]), np.asarray(feats_q2.profile[0]))
        assert np.allclose(np.asarray(out_q2.distogram.logits[1, 0, :31]), np.asarray(feats_q2.profile[1]))
        assert np.allclose(np.asarray(out_q2.distogram.logits[2, 0, :31]), np.asarray(feats_q2.profile[2]))
    finally:
        rt_q2.close()

    # Case C: Full MSA background with num_msa=1 (carrier.msa_rows == 1) -> uses REPLACE + non-NULL profile_seq.
    # Both fixed (0) and design (1, 2) tokens preserve full MSA background profile on Fast CUDA!
    ad_bg1, rt_bg1, _, fwd_bg1 = _make_adapter(num_msa=1)
    try:
        feats_bg1, atom_bg1, ident_bg1 = _build_case(unpaired_msa=homolog_a3m, num_msa=1, msa_crop_size=2)
        out_bg1 = ad_bg1.forward(
            feats_bg1, atom_bg1, ident_bg1, 1, rng, recycle_grad_mode="last_only", return_aux_embeddings=False
        )
        assert fwd_bg1.run_calls == 1
        assert fwd_bg1.last_profile_mode == int(ProfileMode.REPLACE)
        assert fwd_bg1.last_profile_seq_is_null is False
        assert ad_bg1.fast_cuda_execution_stats()["runtime_jax_fallback_calls"] == 0
        assert np.allclose(np.asarray(out_bg1.distogram.logits[0, 0, :31]), np.asarray(feats_bg1.profile[0]))
        assert np.allclose(np.asarray(out_bg1.distogram.logits[1, 0, :31]), np.asarray(feats_bg1.profile[1]))
        assert np.allclose(np.asarray(out_bg1.distogram.logits[2, 0, :31]), np.asarray(feats_bg1.profile[2]))
    finally:
        rt_bg1.close()

    # Case D: Multi-row carrier where row 1 is inactive on editable columns (all_active_query & row0_only_query both True)
    # with distinct design profile -> uses REPLACE + non-NULL profile_seq (no silent drop, no false fallback).
    ad_edge, rt_edge, _, fwd_edge = _make_adapter(num_msa=2)
    try:
        feats_e, atom_e, ident_e = _build_case(unpaired_msa=homolog_a3m, num_msa=2, msa_crop_size=2)
        diff_e, aux_e, _ = pack_step_features(feats_e)
        aux_np_e, aux_sha_e, _ = ad_edge._get_fast_cuda_aux_np(aux_e)
        atoms_np_e, atoms_sha_e, _ = ad_edge._get_fast_cuda_atoms_np(pack_atom_features(atom_e))
        ident_np_e, ident_sha_e, _ = ad_edge._get_fast_cuda_ident_np(pack_identity(ident_e))
        aux_mod = dict(aux_np_e)
        msa_m = aux_np_e["msa_mask"].copy()
        msa_m[1, 1:3] = 0.0  # row 1 active only on fixed tokens -> row0_only_query is True
        aux_mod["msa_mask"] = msa_m
        aa_e = np.asarray(diff_e.aatype_feat, dtype=np.float32)
        mq_e = np.asarray(diff_e.msa_query_seq_32, dtype=np.float32)
        pr_e = np.asarray(diff_e.profile, dtype=np.float32)
        ok_e, reason_e = check_fast_cuda_recycle_msa_compatibility(
            msa_mask=msa_m,
            is_query_cell=aux_mod["is_query_cell"],
            editable_token_mask=aux_mod["editable_token_mask"],
            aatype_f32=aa_e,
            msa_query_f32=mq_e,
            num_msa=2,
            msa_sampling="fixed",
            recycles=1,
            profile_f32=pr_e,
        )
        assert ok_e is True and reason_e is None
        c_e, hyb_e = rt_edge.get_or_build_carrier_and_hybrid(
            aux_key="edge_aux", atom_map_digest=atoms_sha_e, identity_digest=ident_sha_e,
            aux_np=aux_mod, atoms_np=atoms_np_e, identity_np=ident_np_e,
            aatype_f32=aa_e, msa_query_f32=mq_e, profile_f32=pr_e,
            num_msa=2, msa_sampling="fixed", msa_query_grad=True, rng_key=rng, recycles=1,
        )
        logits_e, _, _ = rt_edge.forward_and_save(
            c_e, hyb_e, recycles=1, state_id="s_prof", prefix_config_key=("ke",),
            diff_bytes=(aa_e.tobytes(), mq_e.tobytes(), pr_e.tobytes()),
            rng_bytes=b"re", rng_seed_u64=1, enable_cross_step_prefix=False, prefix_stats=None,
        )
        assert fwd_edge.last_profile_mode == int(ProfileMode.REPLACE)
        assert fwd_edge.last_profile_seq_is_null is False
        assert np.allclose(logits_e[0, 0, :31], pr_e[0])
        assert np.allclose(logits_e[1, 0, :31], pr_e[1])
    finally:
        rt_edge.close()
