"""CPU unit and mathematical parity tests for memory-optimized backend execution and template rematerialization."""
from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
import sys
from typing import Any

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab.contracts import (
    ACCELERATED_COMPUTE_BACKENDS,
    VALID_COMPUTE_BACKENDS,
    DesignBinding,
    ErrorCode,
    HallucinationLabError,
    PrecisionPolicy,
    build_af3_effective_kernel_policy_from_precision,
)
from hallucination_lab.core.af3_adapter import (
    AF3Adapter,
    LoadedAF3Params,
    _DifferentiableTemplateEmbedding,
)
from hallucination_lab.core.alphabet import AA_ALPHABET_AF3
from hallucination_lab.core.backward import BackwardEngine
from hallucination_lab.core.engine import derive_step_rng_bundle
from hallucination_lab.core.features import FeatureStrategy, make_step_masks
from hallucination_lab.core.inputs import ProblemInputSpec, ProteinChainInput, StateInputSpec, TemplateInputSpec, prepare_problem
from hallucination_lab.core.multistate import MultistateBinder
from hallucination_lab.core.representation import SequenceRepresentation
from hallucination_lab.runtime import _verify_compatibility_dict

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "inputs"


def _load_fixture(name: str) -> str:
    return (FIXTURE_DIR / name).read_text(encoding="utf-8")


def _build_real_template_problem(max_templates: int = 4):
    tpl1 = _load_fixture("template_helix_6res.cif")
    tpl2 = _load_fixture("template_beta_6res.cif")
    templates = (
        [
            TemplateInputSpec(mmcif=tpl1, query_to_template_map={0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
            TemplateInputSpec(mmcif=tpl2, query_to_template_map={0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
        ]
        if max_templates > 0
        else []
    )
    spec = ProblemInputSpec(
        root_seed=42,
        design_vars={"v0": 2},
        init_mode="sequence",
        init_sequences={"v0": "CD"},
        init_sequence_logit=3.0,
        states=[
            StateInputSpec(
                state_id="s_tpl",
                chains=[
                    ProteinChainInput(
                        chain_id="A",
                        sequence="ACDEFG",
                        unpaired_msa=">q\nACDEFG\n>h1\nACDEFG\n",
                        paired_msa="",
                        templates=templates,
                    ),
                    ProteinChainInput(
                        chain_id="B",
                        sequence="GHIKLM",
                        unpaired_msa=">q\nGHIKLM\n",
                        paired_msa="",
                        templates=[],
                    ),
                ],
                design_bindings=[
                    DesignBinding(
                        var_id="v0",
                        var_indices=(0, 1),
                        chain_id="A",
                        residue_indices=(1, 2),
                    )
                ],
                token_buckets=(16,),
                max_templates=max_templates,
                msa_crop_size=16,
                feature_seed=13,
            )
        ],
        msa_num_msa=4,
        msa_sampling="fixed",
    )
    return prepare_problem(spec)


def test_memory_opt_contracts_and_config_defaults() -> None:
    assert VALID_COMPUTE_BACKENDS == frozenset({"native", "pr2_m1", "pr2_m2"})
    assert ACCELERATED_COMPUTE_BACKENDS == frozenset({"pr2_m1", "pr2_m2"})

    pol = PrecisionPolicy.native_af3()
    ekp_nat = build_af3_effective_kernel_policy_from_precision(pol, compute_backend="native")
    assert "compute_backend" not in ekp_nat

    ekp_m1 = build_af3_effective_kernel_policy_from_precision(pol, compute_backend="pr2_m1")
    assert ekp_m1["compute_backend"]["name"] == "pr2_m1"
    assert "remat_msa_stack" not in ekp_m1["compute_backend"]

    ekp_m2 = build_af3_effective_kernel_policy_from_precision(pol, compute_backend="pr2_m2")
    assert ekp_m2["compute_backend"]["name"] == "pr2_m2"
    assert ekp_m2["compute_backend"]["precision_semantics"] == "native_dtypes_rematerialized_graph"
    assert ekp_m2["compute_backend"]["remat_msa_stack"] is True
    assert ekp_m2["compute_backend"]["remat_template"] is True
    assert ekp_m2["compute_backend"]["deduplicated_aux_pack_cache"] is True

    dummy_loaded = LoadedAF3Params(
        params={},
        scope_count=173,
        tensor_count=0,
        dtype_histogram={},
        identifier_hex="00",
        weights_digest="w",
        model_digest="m",
        precision_policy=pol,
    )
    with pytest.raises(ValueError, match="compute_backend='native'"):
        AF3Adapter(dummy_loaded, compute_backend="native", remat_msa_stack=True)
    with pytest.raises(ValueError, match="compute_backend='native'"):
        AF3Adapter(dummy_loaded, compute_backend="native", remat_template=True)
    with pytest.raises(ValueError, match="compute_backend='pr2_m1'"):
        AF3Adapter(dummy_loaded, compute_backend="pr2_m1", remat_msa_stack=True)
    with pytest.raises(ValueError, match="compute_backend='pr2_m1'"):
        AF3Adapter(dummy_loaded, compute_backend="pr2_m1", remat_template=True)
    with pytest.raises(ValueError, match="compute_backend='pr2_m1'"):
        AF3Adapter(dummy_loaded, compute_backend="pr2_m1", remat_msa_stack=True, remat_template=True)

    ad_nat = AF3Adapter(dummy_loaded, compute_backend="native")
    assert ad_nat.remat_msa_stack is False and ad_nat.remat_template is False
    ad_m1 = AF3Adapter(dummy_loaded, compute_backend="pr2_m1")
    assert ad_m1.remat_msa_stack is False and ad_m1.remat_template is False
    ad_m2 = AF3Adapter(dummy_loaded, compute_backend="pr2_m2")
    assert ad_m2.remat_msa_stack is True and ad_m2.remat_template is True


def test_unified_aux_pack_cache_deduplication_and_isolation() -> None:
    prepared = _build_real_template_problem(max_templates=4)
    pol = PrecisionPolicy.fp32_verification()
    dummy_loaded = LoadedAF3Params(
        params={},
        scope_count=173,
        tensor_count=0,
        dtype_histogram={},
        identifier_hex="00",
        weights_digest="w",
        model_digest="m",
        precision_policy=pol,
    )
    ad = AF3Adapter(dummy_loaded, num_msa=4, msa_sampling="fixed", compute_backend="pr2_m2")
    sid = "s_tpl"
    static_s = prepared.state_statics[sid]
    topo_s = prepared.topology_maps[sid]
    sm = prepared.static_masks[sid]

    rep = SequenceRepresentation()
    binder = MultistateBinder()
    fs = FeatureStrategy(accelerate_ref_conformers=False)
    tests_unit_dir = str(Path(__file__).resolve().parent)
    if tests_unit_dir not in sys.path:
        sys.path.insert(0, tests_unit_dir)
    import test_backend_selection as m1t
    sched = m1t._mk_sched(0, 2, "soft", 1.0, "dynamic_argmax")
    rngs = derive_step_rng_bundle(42, 0, (sid,))
    hard0 = rep.project_hard(
        prepared.init_vars, prepared.design_space, prepared.state_statics,
        prepared.topology_maps, sched, rngs.rep_key, "dedup_0",
    )
    am = fs.prepare_atom_map(static_s, topo_s, hard0, "dynamic_argmax")
    ident = fs.build_model_identity(static_s, topo_s, hard0)
    seq_rep = rep.apply(prepared.init_vars, sched, hard0, prepared.design_space)
    bind = binder.bind_state_seq(seq_rep, static_s, topo_s, sm)

    ed_mask_1 = np.zeros((static_s.token_bucket,), dtype=bool)
    ed_mask_1[np.asarray(topo_s.residue_to_token, dtype=np.int32)] = np.asarray(sm.editable_residue_mask, dtype=bool)
    ed_mask_1.setflags(write=False)
    aux_static = ad._pack_aux_cached_from_static(
        static_s=static_s, topo_s=topo_s, editable_token_mask_np=ed_mask_1
    )
    assert len(ad._aux_pack_cache) == 1

    for _ in range(5):
        feats_i = fs.assemble_step_features(
            static_s, topo_s, make_step_masks(sm, am), am, ident, bind,
            AA_ALPHABET_AF3, "dynamic_argmax", sched.rep_params,
        )
        assert feats_i.editable_token_mask is not ed_mask_1
        _, aux_eval, _, _, _ = ad._pack_inputs_cached(feats_i, am, ident)
        assert aux_eval is aux_static
        assert len(ad._aux_pack_cache) == 1

    ed_mask_diff = ed_mask_1.copy()
    ed_mask_diff[0] = not ed_mask_diff[0]
    ed_mask_diff.setflags(write=False)
    aux_diff = ad._pack_aux_cached_from_static(
        static_s=static_s, topo_s=topo_s, editable_token_mask_np=ed_mask_diff
    )
    assert aux_diff is not aux_static
    assert len(ad._aux_pack_cache) == 2


@pytest.mark.parametrize("max_templates", [4, 0])
def test_remat_template_embedding_exact_scopes_and_real_nonempty_math_parity(max_templates: int) -> None:
    """Verify exact Haiku scope layout, forward outputs, and VJP gradients on real non-empty templates."""
    from alphafold3.model import features as af3_features
    from alphafold3.model import model_config as af3_model_config
    from alphafold3.model.network import template_modules

    prepared = _build_real_template_problem(max_templates=max_templates)
    static_s = prepared.state_statics["s_tpl"]
    tpl_np = static_s.templates
    if max_templates > 0:
        assert int(np.sum(np.asarray(tpl_np.atom_mask))) > 10, "Fixture must contain real non-empty template atoms"

    n_tok = int(static_s.token_bucket)
    tpl_cfg = template_modules.TemplateEmbedding.Config(num_channels=16)
    tpl_cfg.template_stack.pair_transition.use_glu_kernel = False
    tpl_cfg.template_stack.triangle_multiplication_incoming.use_glu_kernel = False
    tpl_cfg.template_stack.triangle_multiplication_outgoing.use_glu_kernel = False
    global_cfg = af3_model_config.GlobalConfig(bfloat16="none", flash_attention_implementation="xla")

    templates_j = af3_features.Templates(
        aatype=jnp.asarray(tpl_np.aatype),
        atom_positions=jnp.asarray(tpl_np.atom_positions),
        atom_mask=jnp.asarray(tpl_np.atom_mask),
    )
    rng = np.random.default_rng(123)
    pair_in = jnp.asarray(rng.normal(scale=0.5, size=(n_tok, n_tok, 32)), dtype=jnp.float32)
    pair_mask = jnp.asarray(
        np.outer(static_s.token_mask_padded, static_s.token_mask_padded), dtype=jnp.float32
    )
    asym = np.zeros((n_tok,), dtype=np.int32)
    asym[:6] = 1
    asym[6:12] = 2
    mc_mask = jnp.asarray((asym[:, None] == asym[None, :]).astype(np.float32))
    key = jax.random.PRNGKey(7)

    def _ref_fn(pa):
        return template_modules.TemplateEmbedding(tpl_cfg, global_cfg)(
            query_embedding=pa,
            templates=templates_j,
            padding_mask_2d=pair_mask,
            multichain_mask_2d=mc_mask,
            key=key,
        )

    def _cand_fn(pa):
        return _DifferentiableTemplateEmbedding(tpl_cfg, global_cfg, remat_template=True)(
            query_embedding=pa,
            templates=templates_j,
            padding_mask_2d=pair_mask,
            multichain_mask_2d=mc_mask,
            key=key,
        )

    ref_t = hk.transform(_ref_fn)
    cand_t = hk.transform(_cand_fn)
    params_ref = ref_t.init(jax.random.PRNGKey(99), pair_in)
    params_cand = cand_t.init(jax.random.PRNGKey(99), pair_in)

    assert set(params_ref.keys()) == set(params_cand.keys())
    for scope in sorted(params_ref.keys()):
        assert set(params_ref[scope].keys()) == set(params_cand[scope].keys())
        for k in params_ref[scope]:
            assert params_ref[scope][k].shape == params_cand[scope][k].shape
            assert params_ref[scope][k].dtype == params_cand[scope][k].dtype

    with jax.default_matmul_precision("highest"):
        out_ref = ref_t.apply(params_ref, jax.random.PRNGKey(1), pair_in)
        out_cand = cand_t.apply(params_ref, jax.random.PRNGKey(1), pair_in)

        w_probe = jnp.asarray(rng.normal(size=out_ref.shape), dtype=jnp.float32)

        def _loss_ref(pa):
            return jnp.sum(ref_t.apply(params_ref, jax.random.PRNGKey(1), pa) * w_probe)

        def _loss_cand(pa):
            return jnp.sum(cand_t.apply(params_ref, jax.random.PRNGKey(1), pa) * w_probe)

        l_ref, g_ref = jax.value_and_grad(_loss_ref)(pair_in)
        l_cand, g_cand = jax.value_and_grad(_loss_cand)(pair_in)

    np.testing.assert_allclose(np.asarray(out_cand), np.asarray(out_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(float(l_cand), float(l_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(g_cand), np.asarray(g_ref), rtol=1e-5, atol=1e-5)


def test_resume_compatibility_and_custom_optimizer_memory_opt(tmp_path: Path) -> None:
    """Verify pr2_m2 end-to-end resume with custom ClippedRMSPropOptimizer + cross-backend rejection."""
    from hallucination_lab import api, runtime
    from hallucination_lab.contracts import ExtensionBindings, ExtensionRef, Request, RunStatus

    tests_unit_dir = str(Path(__file__).resolve().parent)
    if tests_unit_dir not in sys.path:
        sys.path.insert(0, tests_unit_dir)
    import test_backend_selection as m1t

    ext = ExtensionBindings(
        opt_loss=ExtensionRef("examples.probe_loss:build_distogram_bin_probe"),
        optimizer=ExtensionRef("examples.custom_extensions:build_clipped_rmsprop"),
    )

    def _mk_cfg(compute_backend: str, steps: int = 2) -> dict[str, Any]:
        return {
            "version": 1,
            "run": {
                "root_seed": 7,
                "eval_seed": 7,
                "vjp_mode": "joint",
                "return_aux_embeddings": False,
                "retain_distograms": True,
            },
            "model": {
                "backend": "af3",
                "num_msa": 2,
                "msa_sampling": "af3",
                "compute_backend": compute_backend,
            },
            "precision": {
                "param_dtype": "float64",
                "model_weights_storage_dtype": "float64",
                "model_compute_dtype": "float64",
                "output_dtype": "float64",
                "loss_dtype": "float64",
                "matmul_precision": "highest",
                "flash_attention_implementation": "xla",
                "use_glu_kernel": False,
                "index_dtype": "int32",
                "mask_dtype": "bool",
            },
            "eval": {"atomic_feature_mode": "fixed_x", "recycle_count": 0, "rng_policy": "fixed"},
            "problem": {
                "init_mode": "sequence",
                "init_sequence_logit": 2.0,
                "init_sequences": {"v_design": "ACDE"},
                "design_vars": {"v_design": 4},
                "states": [
                    {
                        "state_id": "s0",
                        "token_buckets": [16],
                        "max_templates": 0,
                        "msa_crop_size": 16,
                        "chains": [
                            {"kind": "protein", "chain_id": "A", "sequence": "ACDEFGHIKL"},
                        ],
                        "design_bindings": [
                            {"var_id": "v_design", "var_indices": [0, 1, 2, 3], "chain_id": "A", "residue_indices": [0, 1, 2, 3]},
                        ],
                    }
                ],
            },
            "schedule": {
                "kind": "phased",
                "terminal_rule": "last_phase_end",
                "phases": [
                    {
                        "phase_id": "p0",
                        "steps": steps,
                        "mode": "soft",
                        "soft_weight": 1.0,
                        "hard_weight": 0.0,
                        "temperature": 1.0,
                        "atomic_feature_mode": "fixed_x",
                        "recycle_count": 0,
                        "learning_rate": 0.1,
                    }
                ],
            },
            "loss": {
                "id": "examples.distogram_bin_probe",
                "version": "1.0.0",
                "direction": "minimize",
                "comparability_scope": "examples.distogram_bin_probe_v1",
                "params": {"bin_index": 31},
            },
            "optimizer": {
                "id": "examples.clipped_rmsprop",
                "version": "1.0.0",
                "state_version": 1,
                "restore_compatibility": "examples.clipped_rmsprop.v1",
                "params": {"learning_rate": 0.1, "decay": 0.9, "eps": 1e-8, "clip_norm": 1.0},
            },
        }

    pol64 = dataclasses.replace(
        PrecisionPolicy.fp32_verification(),
        param_dtype="float64",
        model_weights_storage_dtype="float64",
        model_compute_dtype="float64",
        output_dtype="float64",
        loss_dtype="float64",
        policy_digest="",
    )
    parent_dir = tmp_path / "parent_m2_custom_opt"
    ad_m2 = m1t.SyntheticFP64Adapter(pol64, compute_backend="pr2_m2")
    orig_poll = runtime.RuntimeLoopHooks.poll_control
    triggered = {"done": False}

    def _poll_trigger(self: runtime.RuntimeLoopHooks, loop_state: Any) -> str:
        if not triggered["done"] and loop_state.step_index == 1 and self.store.run_dir == parent_dir.resolve():
            triggered["done"] = True
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))
        return orig_poll(self, loop_state)

    runtime.RuntimeLoopHooks.poll_control = _poll_trigger  # type: ignore[method-assign]
    try:
        r1 = api.run(
            Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=_mk_cfg("pr2_m2", steps=2)),
            extensions=ext,
            adapter=ad_m2,
        )
    finally:
        runtime.RuntimeLoopHooks.poll_control = orig_poll  # type: ignore[method-assign]
    assert r1.run_status == RunStatus.STOPPED
    st = api.status(Request(operation="status", inputs={"run_dir": str(parent_dir)}))
    snap_id = str(st.payload["snapshots"][0]["snapshot_id"])

    # Cross-backend resume MUST fail with INTEGRITY (both native and pr2_m1)
    for other_cb in ("native", "pr2_m1"):
        ad_other = m1t.SyntheticFP64Adapter(pol64, compute_backend=other_cb)
        with pytest.raises(HallucinationLabError) as ei:
            api.resume(
                Request(
                    operation="resume",
                    inputs={
                        "run_dir": str(parent_dir),
                        "snapshot_id": snap_id,
                        "output_dir": str(tmp_path / f"child_bad_{other_cb}"),
                    },
                ),
                extensions=ext,
                adapter=ad_other,
            )
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
        assert "model.compute_backend" in ei.value.diagnostic.message

    # Same-backend pr2_m2 resume with custom ClippedRMSPropOptimizer MUST complete cleanly
    ad_m2_b = m1t.SyntheticFP64Adapter(pol64, compute_backend="pr2_m2")
    r_ok = api.resume(
        Request(
            operation="resume",
            inputs={
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
                "output_dir": str(tmp_path / "child_ok_m2"),
            },
        ),
        extensions=ext,
        adapter=ad_m2_b,
    )
    assert r_ok.run_status == RunStatus.COMPLETED


@pytest.mark.parametrize("vjp_mode", ["joint", "two_pass"])
def test_memory_opt_backward_engine_f64_parity_multistate_and_custom_loss(vjp_mode: str) -> None:
    """Verify pr2_m2 == native on 2-state joint & two_pass with custom multistate loss."""
    tests_unit_dir = str(Path(__file__).resolve().parent)
    if tests_unit_dir not in sys.path:
        sys.path.insert(0, tests_unit_dir)
    import test_backend_selection as m1t

    jax.config.update("jax_enable_x64", True)
    prepared, atom_maps, identities, model_keys = m1t._make_two_state_problem()
    pol = dataclasses.replace(
        PrecisionPolicy.fp32_verification(),
        param_dtype="float64",
        model_weights_storage_dtype="float64",
        model_compute_dtype="float64",
        output_dtype="float64",
        loss_dtype="float64",
        policy_digest="",
    )
    ad_nat = m1t.SyntheticFP64Adapter(pol, compute_backend="native")
    ad_m2 = m1t.SyntheticFP64Adapter(pol, compute_backend="pr2_m2")
    rep = SequenceRepresentation()
    binder = MultistateBinder()
    fs = FeatureStrategy()
    bwd = BackwardEngine()
    loss_fn = m1t._make_multistate_loss(use_aux_embeddings=True)

    for step_idx, (rep_mode, temp) in enumerate([("soft", 1.0), ("hard", 0.5)]):
        sched = m1t._mk_sched(step_idx, 2, rep_mode, temp, "fixed_x")
        hard = rep.project_hard(
            prepared.init_vars, prepared.design_space, prepared.state_statics,
            prepared.topology_maps, sched, None, f"m2_{vjp_mode}_{step_idx}",
        )
        lo_n, gr_n, _, _ = bwd.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hard,
            atom_maps=atom_maps, identities=identities, model_keys=model_keys, rep_key=None,
            representation=rep, binder=binder, feature_strategy=fs, adapter=ad_nat,
            loss_fn=loss_fn, vjp_mode=vjp_mode, precision_policy=pol, return_aux_embeddings=True,
        )
        lo_m, gr_m, _, _ = bwd.value_and_grad(
            prepared.init_vars, prepared=prepared, sched_state=sched, hard_decision=hard,
            atom_maps=atom_maps, identities=identities, model_keys=model_keys, rep_key=None,
            representation=rep, binder=binder, feature_strategy=fs, adapter=ad_m2,
            loss_fn=loss_fn, vjp_mode=vjp_mode, precision_policy=pol, return_aux_embeddings=True,
        )
        np.testing.assert_allclose(float(lo_m.total_loss), float(lo_n.total_loss), atol=1e-12, rtol=1e-12)
        for vid in sorted(gr_n.keys()):
            np.testing.assert_allclose(np.asarray(gr_m[vid]), np.asarray(gr_n[vid]), atol=1e-12, rtol=1e-12)
