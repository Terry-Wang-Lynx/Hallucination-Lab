"""CPU unit tests for effective AF3 kernel policy metadata, config docs, and runtime provenance."""
from __future__ import annotations

import copy
import inspect
import json
from types import SimpleNamespace
from typing import Any

import pytest

from alphafold3.model.network import diffusion_transformer

from hallucination_lab import config, runtime
from hallucination_lab.contracts import (
    DesignBinding,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    PrecisionPolicy,
)
from hallucination_lab.core import af3_adapter
from hallucination_lab.core.inputs import (
    ProblemInputSpec,
    ProteinChainInput,
    StateInputSpec,
    prepare_problem,
)


def _dummy_loaded_params(policy: PrecisionPolicy) -> af3_adapter.LoadedAF3Params:
    return af3_adapter.LoadedAF3Params(
        params={},
        scope_count=af3_adapter.EXPECTED_TRUNK_DISTOGRAM_SCOPE_COUNT,
        tensor_count=0,
        dtype_histogram={"float32": 0},
        identifier_hex="deadbeef",
        weights_digest="a" * 64,
        model_digest="b" * 64,
        precision_policy=policy,
    )


def test_build_effective_kernel_policy_separates_dtype_and_glu_scope() -> None:
    """fp32_verification and native_af3 accurately record Evoformer vs atom encoder GLU scope."""
    fp32_pol = PrecisionPolicy.fp32_verification()
    native_pol = PrecisionPolicy.native_af3()

    ekp_fp32 = af3_adapter.build_effective_kernel_policy(fp32_pol)
    ekp_native = af3_adapter.build_effective_kernel_policy(native_pol)

    # Pure-host JSON serializability
    assert json.loads(json.dumps(ekp_fp32)) == ekp_fp32
    assert json.loads(json.dumps(ekp_native)) == ekp_native

    # Dtype and matmul/attention policies
    assert ekp_fp32["policy_digest"] == fp32_pol.policy_digest
    assert ekp_fp32["model_compute_dtype"] == "float32"
    assert ekp_fp32["model_weights_storage_dtype"] == "float32"
    assert ekp_fp32["matmul_precision"] == "highest"
    assert ekp_fp32["attention"] == {
        "scope": "evoformer_grid_self_attention",
        "flash_attention_implementation": "xla",
    }

    assert ekp_native["policy_digest"] == native_pol.policy_digest
    assert ekp_native["model_compute_dtype"] == "bfloat16"
    assert ekp_native["model_weights_storage_dtype"] == "native_mixed_bf16_fp32"
    assert ekp_native["matmul_precision"] == "default"
    assert ekp_native["attention"] == {
        "scope": "evoformer_grid_self_attention",
        "flash_attention_implementation": "triton",
    }

    # All 11 exposed Evoformer.Config use_glu_kernel fields reflect policy.use_glu_kernel
    fp32_glu = ekp_fp32["glu"]
    native_glu = ekp_native["glu"]
    assert fp32_glu["evoformer_config_scope"] == "evoformer_base_config_fields_only"
    assert fp32_glu["requested_use_glu_kernel"] is False
    assert fp32_glu["evoformer_use_glu_kernel"] is False
    assert len(fp32_glu["evoformer_config_fields"]) == 11
    assert all(v is False for v in fp32_glu["evoformer_config_fields"].values())

    assert native_glu["requested_use_glu_kernel"] is True
    assert native_glu["evoformer_use_glu_kernel"] is True
    assert len(native_glu["evoformer_config_fields"]) == 11
    assert all(v is True for v in native_glu["evoformer_config_fields"].values())

    # Official unmodified AF3 atom_cross_att_encoder keeps fixed use_glu_kernel=True & default dispatch
    sig = inspect.signature(diffusion_transformer.transition_block)
    assert sig.parameters["use_glu_kernel"].default is True
    for glu_block in (fp32_glu, native_glu):
        assert glu_block["atom_encoder_transition_block_use_glu_kernel"] is True
        assert glu_block["atom_encoder_glu_dispatch"] == "tokamax_default_dispatch"
        assert glu_block["atom_encoder_glu_implementation_arg"] is None
        assert glu_block["atom_encoder_has_differentiable_design_var_path"] is False
        assert "atom_encoder_depends_on_design_vars" not in glu_block
        assert "dynamic_argmax" in glu_block["note"]
        # Must never fabricate concrete runtime kernel selection ('triton'/'xla') for atom encoder GLU
        assert glu_block["atom_encoder_glu_dispatch"] not in ("triton", "xla")

    # fp64 remains rejected by AF3Adapter validation
    with pytest.raises(ValueError, match="does not support"):
        af3_adapter.build_effective_kernel_policy(PrecisionPolicy.fp64_unit())


def test_af3_adapter_effective_kernel_policy_property_and_runtime_identity() -> None:
    """AF3Adapter exposes defensive-copy effective_kernel_policy read by runtime._collect_adapter_identity."""
    pol = PrecisionPolicy.fp32_verification()
    adapter = af3_adapter.AF3Adapter(_dummy_loaded_params(pol), num_msa=4, msa_sampling="fixed")

    ekp1 = adapter.effective_kernel_policy
    assert ekp1 == af3_adapter.build_effective_kernel_policy(pol)
    ekp1["glu"]["evoformer_use_glu_kernel"] = True
    assert adapter.effective_kernel_policy["glu"]["evoformer_use_glu_kernel"] is False

    ident = runtime._collect_adapter_identity(adapter)
    assert ident["model_digest"] == "b" * 64
    assert ident["weights_digest"] == "a" * 64
    assert ident["identifier_hex"] == "deadbeef"
    assert ident["effective_kernel_policy"] == adapter.effective_kernel_policy

    # Legacy/mock adapter without effective_kernel_policy: omitted (never fabricated)
    class _LegacyAdapter:
        model_digest = "c" * 64
        weights_digest = "d" * 64

    legacy_ident = runtime._collect_adapter_identity(_LegacyAdapter())  # type: ignore[arg-type]
    assert "effective_kernel_policy" not in legacy_ident

    # Malformed / nested non-JSON / NaN / non-str-key effective_kernel_policy rejected via canonical validator
    for bad_val in (
        "not_a_mapping",
        {"nested": {"bad_nan": float("nan")}},
        {"nested": {"bad_inf": float("inf")}},
        {"nested": {"bad_obj": object()}},
        {"nested": {1: "int_key"}},
    ):
        class _MalformedAdapter:
            model_digest = "c" * 64
            weights_digest = "d" * 64
            effective_kernel_policy = bad_val

        with pytest.raises(HallucinationLabError) as ei:
            runtime._collect_adapter_identity(_MalformedAdapter())  # type: ignore[arg-type]
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei.value.diagnostic.field == "model.effective_kernel_policy"


def test_runtime_provenance_and_snapshot_compatibility_carry_effective_kernel_policy() -> None:
    """collect_runtime_provenance, build_snapshot_compatibility, and _verify_compatibility_dict carry effective_kernel_policy."""
    pol_fp32 = PrecisionPolicy.fp32_verification()
    pol_native = PrecisionPolicy.native_af3()
    ad_fp32 = af3_adapter.AF3Adapter(_dummy_loaded_params(pol_fp32), num_msa=4, msa_sampling="fixed")
    ad_native = af3_adapter.AF3Adapter(_dummy_loaded_params(pol_native), num_msa=4, msa_sampling="fixed")

    prepared = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s0",
                    chains=[
                        ProteinChainInput(
                            chain_id="A",
                            sequence="ACDEFG",
                            unpaired_msa=">q\nACDEFG\n>h0\nACMEA-\n",
                        )
                    ],
                    design_bindings=[
                        DesignBinding(
                            var_id="v0",
                            var_indices=(0, 1),
                            chain_id="A",
                            residue_indices=(1, 4),
                        )
                    ],
                    token_buckets=(8,),
                    msa_crop_size=12,
                    feature_seed=7,
                )
            ],
            design_vars={"v0": 2},
            precision_policy=pol_fp32,
            root_seed=0,
            msa_sampling="fixed",
            msa_num_msa=4,
        )
    )
    resolved_stub = SimpleNamespace(
        effective={"model": {"backend": "af3", "model_name": None, "num_msa": 4, "msa_sampling": "fixed"}},
        config_digest="2" * 64,
        precision_policy=pol_fp32,
    )
    eval_proto = EvalProtocol(
        atomic_feature_mode="fixed_x",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=pol_fp32,
        loss_id="test.loss",
        loss_version="1.0.0",
        loss_params={},
        comparability_scope="test",
    )
    sched_stub = SimpleNamespace(total_steps=1)

    prov = runtime.collect_runtime_provenance(
        resolved_config=resolved_stub,  # type: ignore[arg-type]
        prepared=prepared,
        eval_protocol=eval_proto,
        schedule_spec_digest="7" * 64,
        adapter=ad_fp32,  # type: ignore[arg-type]
        extensions_identities={},
        root_seed=0,
        eval_seed=1,
        include_jax_devices=False,
    )
    assert prov["model"]["effective_kernel_policy"] == ad_fp32.effective_kernel_policy
    assert prov["model"]["effective_kernel_policy"]["glu"]["atom_encoder_transition_block_use_glu_kernel"] is True
    assert prov["model"]["effective_kernel_policy"]["glu"]["evoformer_use_glu_kernel"] is False

    compat = runtime.build_snapshot_compatibility(
        resolved_config=resolved_stub,  # type: ignore[arg-type]
        prepared=prepared,
        eval_protocol=eval_proto,
        schedule=sched_stub,  # type: ignore[arg-type]
        schedule_spec_digest="7" * 64,
        adapter=ad_fp32,  # type: ignore[arg-type]
        extensions_identities={},
        root_seed=0,
        eval_seed=1,
    )
    assert compat["model"]["effective_kernel_policy"] == ad_fp32.effective_kernel_policy

    # Exact match passes
    runtime._verify_compatibility_dict(compat, copy.deepcopy(compat))

    # Legacy saved compatibility without effective_kernel_policy stays backward-compatible
    legacy_compat = copy.deepcopy(compat)
    legacy_compat["model"].pop("effective_kernel_policy")
    runtime._verify_compatibility_dict(legacy_compat, copy.deepcopy(compat))

    # Negative control: saved has effective_kernel_policy, active omits or sets it to None -> REJECTED
    active_missing = copy.deepcopy(compat)
    active_missing["model"].pop("effective_kernel_policy")
    with pytest.raises(HallucinationLabError) as ei_miss:
        runtime._verify_compatibility_dict(compat, active_missing)
    assert ei_miss.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_miss.value.diagnostic.field == "snapshot.compatibility.model.effective_kernel_policy"

    active_none = copy.deepcopy(compat)
    active_none["model"]["effective_kernel_policy"] = None
    with pytest.raises(HallucinationLabError) as ei_none:
        runtime._verify_compatibility_dict(compat, active_none)
    assert ei_none.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_none.value.diagnostic.field == "snapshot.compatibility.model.effective_kernel_policy"

    # Negative control: nested NaN or non-JSON in saved/active compatibility -> REJECTED
    for bad_ekp in ({"glu": {"bad": float("nan")}}, {"glu": {"bad": object()}}):
        bad_compat = copy.deepcopy(compat)
        bad_compat["model"]["effective_kernel_policy"] = bad_ekp
        with pytest.raises(HallucinationLabError) as ei_nan:
            runtime._verify_compatibility_dict(bad_compat, copy.deepcopy(compat))
        assert ei_nan.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_nan.value.diagnostic.field == "snapshot.compatibility.model.effective_kernel_policy"

    # Mismatched effective_kernel_policy rejected with INTEGRITY
    mismatched = copy.deepcopy(compat)
    mismatched["model"]["effective_kernel_policy"] = ad_native.effective_kernel_policy
    with pytest.raises(HallucinationLabError) as ei:
        runtime._verify_compatibility_dict(compat, mismatched)
    assert ei.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei.value.diagnostic.field == "snapshot.compatibility.model.effective_kernel_policy"

    # Malformed non-mapping effective_kernel_policy rejected by strict compatibility check
    malformed = copy.deepcopy(compat)
    malformed["model"]["effective_kernel_policy"] = ["bad"]
    with pytest.raises(HallucinationLabError) as ei_bad:
        runtime._verify_compatibility_dict(malformed, copy.deepcopy(compat))
    assert ei_bad.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_bad.value.diagnostic.field == "snapshot.compatibility.model.effective_kernel_policy"


def test_config_schema_use_glu_kernel_description_and_policy_digest_stable() -> None:
    """CONFIG_SCHEMA documents Evoformer-only use_glu_kernel scope without breaking policy_digest."""
    spec = config.CONFIG_SCHEMA["precision.use_glu_kernel"]
    desc = spec.description.lower()
    assert "evoformer" in desc
    assert "atom_cross_att_encoder" in desc
    assert "default dispatch" in desc
    # PrecisionPolicy.fp32_verification() digest remains unchanged across v1 schema
    assert (
        PrecisionPolicy.fp32_verification().policy_digest
        == "8ea1b59aad73afb10d34168cffdf73228e0c2f1b8ba79d2e6c1f6db89555a2f0"
    )


def test_stdlib_builder_matches_af3_adapter_and_keeps_contracts_pure() -> None:
    """Shared stdlib builder matches AF3Adapter byte-for-byte and keeps contracts.py pure."""
    import ast
    from pathlib import Path

    from hallucination_lab import contracts

    # 1. Exact parity with live AF3Adapter.effective_kernel_policy across valid AF3 policies
    custom_fp32_glu_on = PrecisionPolicy(
        param_dtype="float32",
        model_weights_storage_dtype="float32",
        model_compute_dtype="float32",
        output_dtype="float32",
        loss_dtype="float32",
        matmul_precision="highest",
        flash_attention_implementation="xla",
        use_glu_kernel=True,
        index_dtype="int32",
        mask_dtype="bool",
    )
    for pol in (
        PrecisionPolicy.native_af3(),
        PrecisionPolicy.fp32_verification(),
        custom_fp32_glu_on,
    ):
        ad = af3_adapter.AF3Adapter(_dummy_loaded_params(pol))
        built = contracts.build_af3_effective_kernel_policy_from_precision(pol)
        assert built == ad.effective_kernel_policy
        assert tuple(built["glu"]["evoformer_config_fields"].keys()) == (
            contracts.AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS
        )

    # 2. Non-AF3 fp64_unit precision is rejected by shared AF3 contract validator
    with pytest.raises(ValueError, match="model_compute_dtype"):
        contracts.build_af3_effective_kernel_policy_from_precision(PrecisionPolicy.fp64_unit())

    # 3. Live Evoformer config field drift guard raises RuntimeError
    evo_cfg, _, _ = af3_adapter._build_af3_configs(PrecisionPolicy.fp32_verification())
    # Confirm drift detection when _collect_use_glu_kernel_fields returns unexpected keys
    orig_collect = af3_adapter._collect_use_glu_kernel_fields
    try:
        af3_adapter._collect_use_glu_kernel_fields = lambda _cfg, prefix="evoformer": {  # type: ignore[assignment]
            "evoformer.unexpected.use_glu_kernel": False
        }
        with pytest.raises(RuntimeError, match="drifted"):
            af3_adapter.build_effective_kernel_policy(
                PrecisionPolicy.fp32_verification(),
                evo_cfg=evo_cfg,
            )
    finally:
        af3_adapter._collect_use_glu_kernel_fields = orig_collect  # type: ignore[assignment]

    # 4. contracts.py remains strictly stdlib-only (no eager JAX/NumPy/AF3/tokamax/core imports)
    contracts_src = Path(contracts.__file__).read_text(encoding="utf-8")
    tree = ast.parse(contracts_src)
    forbidden = ("jax", "numpy", "alphafold3", "tokamax", "hallucination_lab")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert root not in forbidden, f"Forbidden import in contracts.py: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".", 1)[0]
            assert root not in forbidden, f"Forbidden from-import in contracts.py: {mod}"


def _make_resume_probe_config(
    *,
    precision_policy: PrecisionPolicy,
    weights_path: str,
    steps: int = 3,
) -> dict[str, Any]:
    return {
        "version": 1,
        "run": {
            "root_seed": 11,
            "eval_seed": 11,
            "vjp_mode": "auto",
            "return_aux_embeddings": False,
            "retain_distograms": True,
        },
        "model": {
            "backend": "af3",
            "weights_path": weights_path,
            "num_msa": 1024,
            "remat_pairformer": True,
            "remat_recycle": True,
        },
        "precision": {
            "tier": precision_policy.tier,
            "param_dtype": precision_policy.param_dtype,
            "model_weights_storage_dtype": precision_policy.model_weights_storage_dtype,
            "model_compute_dtype": precision_policy.model_compute_dtype,
            "output_dtype": precision_policy.output_dtype,
            "loss_dtype": precision_policy.loss_dtype,
            "matmul_precision": precision_policy.matmul_precision,
            "flash_attention_implementation": precision_policy.flash_attention_implementation,
            "use_glu_kernel": precision_policy.use_glu_kernel,
            "index_dtype": precision_policy.index_dtype,
            "mask_dtype": precision_policy.mask_dtype,
        },
        "eval": {
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
            "rng_policy": "fixed",
        },
        "problem": {
            "init_mode": "random",
            "init_std": 0.1,
            "design_vars": {"binder": 4},
            "states": [
                {
                    "state_id": "s0",
                    "chains": [
                        {"kind": "protein", "chain_id": "A", "sequence": "ACDEF"},
                        {"kind": "protein", "chain_id": "B", "length": 4},
                    ],
                    "design_bindings": [
                        {
                            "var_id": "binder",
                            "var_indices": [0, 1, 2, 3],
                            "chain_id": "B",
                            "residue_indices": [0, 1, 2, 3],
                        }
                    ],
                }
            ],
        },
        "schedule": {
            "kind": "constant",
            "total_steps": steps,
            "mode": "soft",
            "soft_weight": 1.0,
            "hard_weight": 0.0,
            "temperature": 1.0,
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
            "learning_rate": 0.2,
        },
        "loss": {
            "id": "examples.contact_entropy_loss",
            "version": "1.0.0",
            "params": {"contact_weight": 1.0, "entropy_weight": 0.05},
            "direction": "minimize",
        },
        "optimizer": {
            "id": "hallucination_lab.adam",
            "version": "1.0.0",
            "params": {"learning_rate": 0.2},
        },
    }


class _ResumeProbeCPUAdapter:
    """Deterministic lightweight CPU adapter mimicking AF3Adapter identity & optional kernel policy."""

    def __init__(
        self,
        *,
        precision_policy: PrecisionPolicy,
        effective_kernel_policy: dict[str, Any] | None,
        model_digest: str = "af3_probe_model_digest_v1",
        weights_digest: str = "af3_probe_weights_digest_v1",
        on_forward_call: Any = None,
    ) -> None:
        self.precision_policy = precision_policy
        self.loaded_params = SimpleNamespace(
            model_digest=model_digest,
            weights_digest=weights_digest,
            identifier_hex="deadbeef",
            precision_policy=precision_policy,
        )
        if effective_kernel_policy is not None:
            self.effective_kernel_policy = copy.deepcopy(effective_kernel_policy)
        self.num_msa = 1024
        self.remat_pairformer = True
        self.remat_recycle = True
        self._on_forward_call = on_forward_call
        self._call_count = 0

    def forward(
        self,
        feats_s: Any,
        atom_map_s: Any,
        identity_s: Any,
        recycles: int,
        rng_key: Any,
        *,
        recycle_grad_mode: str = "full",
        return_aux_embeddings: bool = False,
    ) -> Any:
        import jax
        import jax.numpy as jnp

        from hallucination_lab.contracts import DistogramOutput, StateForwardOutput

        del rng_key
        self._call_count += 1
        if self._on_forward_call is not None:
            self._on_forward_call(self._call_count)
        out_dtype = jnp.dtype(self.precision_policy.output_dtype)
        work_dtype = jnp.float64 if out_dtype == jnp.float64 else jnp.float32
        n_tok = int(feats_s.num_tokens)
        t_seq = feats_s.aatype_feat[:n_tok, :20].astype(work_dtype)
        aa_weights = jnp.linspace(-0.5, 0.5, 20, dtype=work_dtype)
        tok_bias = jnp.sum(t_seq * aa_weights[None, :], axis=-1)
        pair_signal = (tok_bias[:, None] + tok_bias[None, :]) * 0.5 + 0.01 * float(recycles)
        bin_idx = jnp.linspace(-1.0, 1.0, 64, dtype=work_dtype)
        logits = (pair_signal[:, :, None] * bin_idx[None, None, :]).astype(out_dtype)
        probs = jax.nn.softmax(logits.astype(work_dtype), axis=-1).astype(out_dtype)
        contact_probs = jnp.sum(probs[:, :, :16], axis=-1).astype(out_dtype)
        bin_edges = jnp.linspace(2.3125, 21.6875, 63, dtype=work_dtype).astype(out_dtype)
        pair_valid_mask = jnp.ones((n_tok, n_tok), dtype=jnp.bool_)
        disto = DistogramOutput(
            logits=logits,
            probs=probs,
            bin_edges=bin_edges,
            contact_probs=contact_probs,
            pair_valid_mask=pair_valid_mask,
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
        )
        return StateForwardOutput(
            state_id=feats_s.state_id,
            distogram=disto,
            aux_outputs={} if not return_aux_embeddings else {"single": t_seq.astype(out_dtype)},
            recycle_count=int(recycles),
            recycle_grad_mode=recycle_grad_mode,
            model_digest=self.loaded_params.model_digest,
            weights_digest=self.loaded_params.weights_digest,
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            precision_policy_digest=self.precision_policy.policy_digest,
            finite_ok=True,
        )


def _rewrite_confirmed_snapshot_compat(
    run_dir: Any,
    snap_id: str,
    mutate_compat: Any,
) -> None:
    """Mutate snapshot.json compatibility and re-seal hashes so semantic compatibility guard is tested."""
    import hashlib

    from hallucination_lab.contracts import sha256_canonical_json

    def _dump(doc: dict[str, Any]) -> bytes:
        return (json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")

    cur_path = run_dir / "current.json"
    cur_doc = json.loads(cur_path.read_text(encoding="utf-8"))
    man_path = run_dir / cur_doc["manifest_relpath"]
    man_doc = json.loads(man_path.read_text(encoding="utf-8"))
    entry = next(e for e in man_doc["artifacts"]["snapshots"] if e["snapshot_id"] == snap_id)

    snap_path = run_dir / entry["manifest_relpath"]
    snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
    mutate_compat(snap_doc["compatibility"])

    snap_body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    new_integ = sha256_canonical_json(snap_body)
    snap_doc["integrity_digest"] = new_integ
    snap_bytes = _dump(snap_doc)
    snap_path.write_bytes(snap_bytes)
    new_snap_sha = hashlib.sha256(snap_bytes).hexdigest()

    entry["manifest_sha256"] = new_snap_sha
    entry["integrity_digest"] = new_integ
    man_bytes = _dump(man_doc)
    man_path.write_bytes(man_bytes)
    new_man_sha = hashlib.sha256(man_bytes).hexdigest()

    cur_doc["manifest_sha256"] = new_man_sha
    cur_path.write_bytes(_dump(cur_doc))


@pytest.mark.parametrize(
    "policy",
    [PrecisionPolicy.fp32_verification(), PrecisionPolicy.native_af3()],
    ids=["fp32_verification", "native_af3"],
)
def test_api_check_resume_and_preload_resume_derive_effective_kernel_policy(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    policy: PrecisionPolicy,
) -> None:
    """No-weights check(resume) & pre-load resume derive effective_kernel_policy from active config, never from saved."""
    import shutil

    from hallucination_lab import api
    from hallucination_lab.contracts import (
        ExtensionBindings,
        ExtensionRef,
        Request,
        RunStatus,
        build_af3_effective_kernel_policy_from_precision,
    )

    dummy_weights = tmp_path / "dummy_af3_weights.bin"
    dummy_weights.write_bytes(b"placeholder-weights-for-cpu-resume-probe")

    exts = ExtensionBindings(
        opt_loss=ExtensionRef("examples.m4_custom_extensions:build_contact_loss")
    )
    ekp = build_af3_effective_kernel_policy_from_precision(policy)
    parent_dir = tmp_path / "parent_run"

    def _on_fwd(call_n: int) -> None:
        if call_n == 1:
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))

    parent_adapter = _ResumeProbeCPUAdapter(
        precision_policy=policy,
        effective_kernel_policy=ekp,
        on_forward_call=_on_fwd,
    )
    r_parent = api.run(
        Request(
            operation="run",
            inputs={"output_dir": str(parent_dir)},
            config=_make_resume_probe_config(
                precision_policy=policy,
                weights_path=str(dummy_weights),
                steps=3,
            ),
        ),
        extensions=exts,
        adapter=parent_adapter,
    )
    assert r_parent.run_status == RunStatus.STOPPED
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]

    # 1. Normal CLI check(resume) with adapter=None (no-weights _SavedModelProbe) -> PASSES
    check_rec = api.check(
        Request(
            operation="check",
            inputs={
                "target_operation": "resume",
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
            },
        ),
        extensions=exts,
        adapter=None,
    )
    assert check_rec.payload["ok"] is True
    assert check_rec.payload["target_operation"] == "resume"

    # 2. Pre-load resume stage with adapter=None passes and reaches real load_weights=True path
    load_weights_calls: list[bool] = []
    orig_loader = api._load_or_validate_adapter

    def _spy_loader(**kwargs: Any) -> Any:
        load_weights_calls.append(bool(kwargs.get("load_weights")))
        if kwargs.get("adapter") is None and kwargs.get("load_weights") is True:
            return _ResumeProbeCPUAdapter(
                precision_policy=policy,
                effective_kernel_policy=ekp,
            )
        return orig_loader(**kwargs)

    monkeypatch.setattr(api, "_load_or_validate_adapter", _spy_loader)
    child_dir = tmp_path / "child_resume_ok"
    res_rec = api.resume(
        Request(
            operation="resume",
            inputs={
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
                "output_dir": str(child_dir),
            },
        ),
        extensions=exts,
        adapter=None,
    )
    assert res_rec.run_status == RunStatus.COMPLETED
    assert load_weights_calls == [False, True]
    monkeypatch.undo()

    # 3. Explicitly injected adapter omitting effective_kernel_policy -> STILL REJECTED
    no_ekp_adapter = _ResumeProbeCPUAdapter(
        precision_policy=policy,
        effective_kernel_policy=None,
    )
    with pytest.raises(HallucinationLabError) as ei_inj_check:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "resume",
                    "run_dir": str(parent_dir),
                    "snapshot_id": snap_id,
                },
            ),
            extensions=exts,
            adapter=no_ekp_adapter,
        )
    assert ei_inj_check.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_inj_check.value.diagnostic.phase == "runtime.resume.compatibility"
    assert "omitted it" in ei_inj_check.value.diagnostic.impact
    assert "effective_kernel_policy" in ei_inj_check.value.diagnostic.message

    with pytest.raises(HallucinationLabError) as ei_inj_res:
        api.resume(
            Request(
                operation="resume",
                inputs={
                    "run_dir": str(parent_dir),
                    "snapshot_id": snap_id,
                    "output_dir": str(tmp_path / "child_rejected_injected"),
                },
            ),
            extensions=exts,
            adapter=no_ekp_adapter,
        )
    assert ei_inj_res.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_inj_res.value.diagnostic.phase == "runtime.resume.compatibility"
    assert "omitted it" in ei_inj_res.value.diagnostic.impact
    assert "effective_kernel_policy" in ei_inj_res.value.diagnostic.message

    # 4. Tampered snapshot effective_kernel_policy (re-sealed hashes) -> REJECTED under adapter=None
    #    Proves _SavedModelProbe derives policy from real resolved.precision_policy, NOT saved_model!
    tampered_dir = tmp_path / "parent_tampered"
    shutil.copytree(parent_dir, tampered_dir)

    def _tamper_ekp(compat_dict: dict[str, Any]) -> None:
        compat_dict["model"]["effective_kernel_policy"]["glu"]["evoformer_use_glu_kernel"] = (
            not bool(policy.use_glu_kernel)
        )

    _rewrite_confirmed_snapshot_compat(tampered_dir, snap_id, _tamper_ekp)

    with pytest.raises(HallucinationLabError) as ei_tamper:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "resume",
                    "run_dir": str(tampered_dir),
                    "snapshot_id": snap_id,
                },
            ),
            extensions=exts,
            adapter=None,
        )
    assert ei_tamper.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_tamper.value.diagnostic.phase == "runtime.resume.compatibility"
    assert "effective_kernel_policy" in ei_tamper.value.diagnostic.message
    assert "mismatch" in ei_tamper.value.diagnostic.message.lower()

    # 5. Legacy snapshot omitting effective_kernel_policy -> STILL PASSES under adapter=None
    legacy_dir = tmp_path / "parent_legacy"
    shutil.copytree(parent_dir, legacy_dir)
    _rewrite_confirmed_snapshot_compat(
        legacy_dir,
        snap_id,
        lambda compat_dict: compat_dict["model"].pop("effective_kernel_policy", None),
    )
    legacy_rec = api.check(
        Request(
            operation="check",
            inputs={
                "target_operation": "resume",
                "run_dir": str(legacy_dir),
                "snapshot_id": snap_id,
            },
        ),
        extensions=exts,
        adapter=None,
    )
    assert legacy_rec.payload["ok"] is True


def test_api_check_resume_fp64_unit_no_weights_probe_rejects_declared_ekp(tmp_path: Any) -> None:
    """fp64_unit snapshots MUST be rejected on default AF3 (adapter=None) while compatible custom FP64 adapter passes and rejects forged EKP."""
    import shutil

    from hallucination_lab import api
    from hallucination_lab.contracts import (
        ExtensionBindings,
        ExtensionRef,
        Request,
        RunStatus,
        build_af3_effective_kernel_policy_from_precision,
    )

    dummy_weights = tmp_path / "dummy_weights_fp64.bin"
    dummy_weights.write_bytes(b"placeholder-weights")
    policy = PrecisionPolicy.fp64_unit()
    exts = ExtensionBindings(
        opt_loss=ExtensionRef("examples.m4_custom_extensions:build_contact_loss")
    )
    parent_dir = tmp_path / "parent_fp64"

    def _on_fwd(call_n: int) -> None:
        if call_n == 1:
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))

    parent_adapter = _ResumeProbeCPUAdapter(
        precision_policy=policy,
        effective_kernel_policy=None,
        on_forward_call=_on_fwd,
    )
    r_parent = api.run(
        Request(
            operation="run",
            inputs={"output_dir": str(parent_dir)},
            config=_make_resume_probe_config(
                precision_policy=policy,
                weights_path=str(dummy_weights),
                steps=3,
            ),
        ),
        extensions=exts,
        adapter=parent_adapter,
    )
    assert r_parent.run_status == RunStatus.STOPPED
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]

    # 1. Default AF3 (adapter=None) MUST reject fp64_unit at preflight CONFIG (never false-ok or INTERNAL)
    absent_child_af3 = tmp_path / "child_fp64_af3_never_created"
    for req in (
        Request(
            operation="check",
            inputs={
                "target_operation": "resume",
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
                "output_dir": str(absent_child_af3),
            },
        ),
        Request(
            operation="resume",
            inputs={
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
                "output_dir": str(absent_child_af3),
            },
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei_af3:
            api.execute(req, extensions=exts, adapter=None)
        assert ei_af3.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_af3.value.diagnostic.phase == "config.merged"
        assert ei_af3.value.diagnostic.field == "precision.model_compute_dtype"
    assert not absent_child_af3.exists()

    # 2. Explicit compatible custom FP64 adapter (effective_kernel_policy=None) -> check(resume) & resume PASS
    custom_fp64_adapter = _ResumeProbeCPUAdapter(
        precision_policy=policy,
        effective_kernel_policy=None,
    )
    ok_rec = api.check(
        Request(
            operation="check",
            inputs={
                "target_operation": "resume",
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
            },
        ),
        extensions=exts,
        adapter=custom_fp64_adapter,
    )
    assert ok_rec.payload["ok"] is True

    child_custom = tmp_path / "child_fp64_custom_ok"
    res_rec = api.resume(
        Request(
            operation="resume",
            inputs={
                "run_dir": str(parent_dir),
                "snapshot_id": snap_id,
                "output_dir": str(child_custom),
            },
        ),
        extensions=exts,
        adapter=custom_fp64_adapter,
    )
    assert res_rec.run_status == RunStatus.COMPLETED

    # 3. If snapshot falsely declares an AF3 effective_kernel_policy under fp64_unit:
    #    - compatible custom FP64 adapter (omitting EKP) rejects with INTEGRITY;
    #    - default AF3 (adapter=None) still rejects at Stage 3 CONFIG before compatibility check.
    forged_dir = tmp_path / "parent_fp64_forged_ekp"
    shutil.copytree(parent_dir, forged_dir)
    forged_ekp = build_af3_effective_kernel_policy_from_precision(PrecisionPolicy.fp32_verification())
    _rewrite_confirmed_snapshot_compat(
        forged_dir,
        snap_id,
        lambda compat_dict: compat_dict["model"].__setitem__("effective_kernel_policy", forged_ekp),
    )
    with pytest.raises(HallucinationLabError) as ei_forged_custom:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "resume",
                    "run_dir": str(forged_dir),
                    "snapshot_id": snap_id,
                },
            ),
            extensions=exts,
            adapter=custom_fp64_adapter,
        )
    assert ei_forged_custom.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_forged_custom.value.diagnostic.phase == "runtime.resume.compatibility"
    assert "omitted it" in ei_forged_custom.value.diagnostic.impact
    assert "effective_kernel_policy" in ei_forged_custom.value.diagnostic.message

    with pytest.raises(HallucinationLabError) as ei_forged_af3:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "resume",
                    "run_dir": str(forged_dir),
                    "snapshot_id": snap_id,
                },
            ),
            extensions=exts,
            adapter=None,
        )
    assert ei_forged_af3.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_forged_af3.value.diagnostic.phase == "config.merged"
    assert ei_forged_af3.value.diagnostic.field == "precision.model_compute_dtype"
