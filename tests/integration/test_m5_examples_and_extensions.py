"""M5 minimal verification: formal example preflight, probe Loss FP64 math, and independent extension replacement."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType
import tomllib
from typing import Any

import numpy as np

import hallucination_lab as hl
from hallucination_lab import ExtensionBindings, ExtensionRef, Request, receipt_to_dict
from hallucination_lab.contracts import (
    DistogramOutput,
    LossInput,
    StateLossView,
)
from tests.m4_fixtures.adapter import ContractCpuAdapter
from tests.m4_fixtures.configs import make_compact_single_state_config

SOURCE_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = SOURCE_ROOT / "examples"

CASE_TOMLS = (
    ("case1_gfp_binder_9f22", EXAMPLES_DIR / "m5_case1_gfp_binder_9f22.toml"),
    ("case2_vhh_alfa_6i2g", EXAMPLES_DIR / "m5_case2_vhh_alfa_6i2g.toml"),
    ("case3_pocket_8uqf_cff", EXAMPLES_DIR / "m5_case3_pocket_8uqf_cff.toml"),
)

# 9F22 DARPin chain B sequence prefix (must NOT appear in Case 1)
DARPIN_9F22_B_PREFIX = "GSDLGKKLLEAARAGQDDEVRILMAN"


def _load_latest_manifest(run_dir: Path) -> dict[str, Any]:
    cur = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    return json.loads((run_dir / cur["manifest_relpath"]).read_text(encoding="utf-8"))


def test_m5_examples_public_content_and_preflight(tmp_path: Path) -> None:
    """All 3 formal example TOMLs contain no private paths, preserve exact conversions, and pass read-only check."""
    fake_weights = tmp_path / "af3_dummy.bin"
    fake_weights.write_bytes(b"placeholder")
    probe_ref = ExtensionRef("examples.m5_probe_loss:build_distogram_bin_probe")

    for label, path in CASE_TOMLS:
        raw = path.read_text(encoding="utf-8")
        for forbidden in ("/home/", "/data/", "/Users/", "/root/", ":\\Users\\"):
            assert forbidden not in raw, f"{label}: private path leak {forbidden!r}"
        cfg = tomllib.loads(raw)
        assert cfg["loss"]["id"] == "examples.distogram_bin_probe"
        assert cfg["loss"]["params"]["bin_index"] == 31

        state = cfg["problem"]["states"][0]
        if label == "case1_gfp_binder_9f22":
            assert DARPIN_9F22_B_PREFIX not in raw
            ch_a, ch_b = state["chains"]
            assert len(ch_a["sequence"]) == 241
            assert ch_a["sequence"][67:70] == "TYG"
            assert ch_b["length"] == 15 and "sequence" not in ch_b
            assert cfg["problem"]["init_mode"] == "random"
            score_cand = {"var_seqs": {"binder": "A" * 15}}
        elif label == "case2_vhh_alfa_6i2g":
            ch_a, ch_b = state["chains"]
            assert ch_a["chain_id"] == "A" and len(ch_a["sequence"]) == 124
            assert state["design_bindings"][0]["chain_id"] == "A"
            assert state["design_bindings"][0]["residue_indices"] == [100, 101, 102, 103]
            assert ch_a["sequence"][100:104] == "HVLE"
            assert ch_b["chain_id"] == "B" and ch_b["sequence"] == "PSRLEEELRRRLTEP"
            assert cfg["model"]["num_msa"] == 1024
            score_cand = {"var_seqs": {"vhh_local_demo": "HVLE"}}
        else:
            ch_a, ch_c = state["chains"]
            assert ch_a["chain_id"] == "A" and len(ch_a["sequence"]) == 135
            assert ch_c["kind"] == "ligand" and ch_c["ligand_kind"] == "ccd"
            assert ch_c["ccd_ids"] == ["CFF"]
            assert "HCY" not in str(ch_c)
            assert len(state["design_bindings"][0]["residue_indices"]) == 18
            score_cand = {"var_seqs": {"pocket_local": "WYMFMIALVAMFVDYLSI"}}

        out_not_created = tmp_path / f"never_created_{label}"
        r_run = receipt_to_dict(
            hl.check(
                Request(
                    operation="check",
                    inputs={
                        "target_operation": "run",
                        "config_path": str(path),
                        "output_dir": str(out_not_created),
                    },
                    overrides={"model": {"weights_path": str(fake_weights)}},
                ),
                extensions=ExtensionBindings(opt_loss=probe_ref),
            )
        )
        assert r_run["request_status"] == "DONE"
        assert r_run["payload"]["ok"] is True
        assert r_run["payload"]["resumable"] is True
        assert not out_not_created.exists()

        r_score = receipt_to_dict(
            hl.check(
                Request(
                    operation="check",
                    inputs={
                        "target_operation": "score",
                        "config_path": str(path),
                        "candidate": score_cand,
                    },
                    overrides={"model": {"weights_path": str(fake_weights)}},
                ),
                extensions=ExtensionBindings(opt_loss=probe_ref),
            )
        )
        assert r_score["request_status"] == "DONE"
        assert r_score["payload"]["ok"] is True


def test_m5_probe_losses_independent_fp64_math_and_fd() -> None:
    """Independent FP64 value & central finite-difference gradient check for both probe Losses."""
    import jax
    import jax.numpy as jnp

    from examples.m5_probe_loss import (
        build_distogram_bin_probe,
        build_distogram_bin_sq_probe,
    )

    rng = np.random.default_rng(20261214)
    logits_np = rng.normal(0.0, 0.7, size=(5, 5, 64)).astype(np.float64)
    mask_np = np.ones((5, 5), dtype=bool)
    mask_np[4, :] = False
    mask_np[:, 4] = False

    bin_idx = 31
    eps = 1e-6

    with jax.enable_x64(True):
        for loss_fn, term_key, power in (
            (build_distogram_bin_probe(bin_index=bin_idx), "mean_bin_prob", 1),
            (build_distogram_bin_sq_probe(bin_index=bin_idx), "mean_bin_prob_sq", 2),
        ):
            def _eval_from_logits(z: Any) -> Any:
                probs = jax.nn.softmax(z, axis=-1)
                disto = DistogramOutput(
                    logits=z,
                    probs=probs,
                    bin_edges=jnp.linspace(2.0, 22.0, 63, dtype=jnp.float64),
                    contact_probs=jnp.sum(probs[..., :18], axis=-1),
                    pair_valid_mask=jnp.asarray(mask_np),
                    topology_digest="t0",
                    atom_map_digest="a0",
                    identity_digest="i0",
                )
                view = StateLossView(
                    state_id="s0",
                    forward_out=None,  # type: ignore[arg-type]
                    distogram=disto,
                    topology_map=None,  # type: ignore[arg-type]
                    atom_map=None,  # type: ignore[arg-type]
                    masks=None,  # type: ignore[arg-type]
                    seq_binding=None,  # type: ignore[arg-type]
                    static_context=MappingProxyType({}),
                    reference_structures=MappingProxyType({}),
                    identity_features=MappingProxyType({}),
                )
                out = loss_fn.compute(
                    LossInput(
                        states=MappingProxyType({"s0": view}),
                        design_vars=None,
                        seq_rep=None,
                        sched_params=None,
                        loss_cfg=MappingProxyType({"bin_index": bin_idx}),
                    )
                )
                assert list(out.terms.keys()) == [term_key]
                return out.total_loss

            val, grad_z = jax.value_and_grad(_eval_from_logits)(jnp.asarray(logits_np))
            ex = np.exp(logits_np - np.max(logits_np, axis=-1, keepdims=True))
            probs_np = ex / np.sum(ex, axis=-1, keepdims=True)
            ref_val = float(np.sum((probs_np[..., bin_idx] ** power) * mask_np) / np.sum(mask_np))
            assert abs(float(val) - ref_val) < 1e-12

            grad_np = np.asarray(grad_z, dtype=np.float64)
            assert np.all(np.isfinite(grad_np))
            assert float(np.max(np.abs(grad_np[4, :, :]))) == 0.0
            assert float(np.max(np.abs(grad_np[:, 4, :]))) == 0.0
            assert float(np.linalg.norm(grad_np)) > 1e-6

            for _ in range(6):
                direction = rng.normal(0.0, 1.0, size=logits_np.shape)
                direction /= np.linalg.norm(direction)
                f_plus = float(_eval_from_logits(jnp.asarray(logits_np + eps * direction)))
                f_minus = float(_eval_from_logits(jnp.asarray(logits_np - eps * direction)))
                fd = (f_plus - f_minus) / (2.0 * eps)
                ad = float(np.sum(grad_np * direction))
                assert abs(ad - fd) < 1e-8


def test_m5_independent_custom_loss_and_optimizer_replacement(tmp_path: Path) -> None:
    """Confirm BOTH custom Loss and custom Optimizer can be independently replaced and take effect."""
    base_cfg = make_compact_single_state_config(
        total_steps=2,
        precision_preset="fp32_verification",
        root_seed=29,
        eval_seed=29,
        loss_id="examples.distogram_bin_probe",
        loss_version="1.0.0",
        loss_params={"bin_index": 31},
        loss_direction="minimize",
        loss_scope="examples.distogram_bin_probe_v1",
        optimizer_id="hallucination_lab.sgd",
        optimizer_version="1.0.0",
        optimizer_params={"learning_rate": 0.5, "momentum": 0.0},
        optimizer_state_version=1,
    )
    var_id = next(iter(base_cfg["problem"]["design_vars"]))
    state_id = base_cfg["problem"]["states"][0]["state_id"]
    chain_id = base_cfg["problem"]["states"][0]["chains"][0]["chain_id"]

    probe_ref = ExtensionRef("examples.m5_probe_loss:build_distogram_bin_probe")
    probe_sq_ref = ExtensionRef("examples.m5_probe_loss:build_distogram_bin_sq_probe")
    rmsprop_ref = ExtensionRef("examples.m4_custom_extensions:build_clipped_rmsprop")

    # Baseline: Loss A (distogram_bin_probe) + built-in Optimizer A (hallucination_lab.sgd)
    dir_base = tmp_path / "run_base_lossA_optSGD"
    r_base = receipt_to_dict(
        hl.run(
            Request(operation="run", inputs={"output_dir": str(dir_base)}, config=base_cfg),
            extensions=ExtensionBindings(opt_loss=probe_ref),
            adapter=ContractCpuAdapter(),
        )
    )
    assert r_base["run_status"] == "COMPLETED"

    # Replacement 1: Replace ONLY custom Loss (Loss B: distogram_bin_sq_probe), keep Optimizer = SGD
    cfg_loss_b = json.loads(json.dumps(base_cfg))
    cfg_loss_b["loss"] = {
        "id": "examples.distogram_bin_sq_probe",
        "version": "1.0.0",
        "params": {"bin_index": 31},
        "direction": "minimize",
        "comparability_scope": "examples.distogram_bin_sq_probe_v1",
    }
    dir_loss_b = tmp_path / "run_lossB_optSGD"
    r_loss_b = receipt_to_dict(
        hl.run(
            Request(operation="run", inputs={"output_dir": str(dir_loss_b)}, config=cfg_loss_b),
            extensions=ExtensionBindings(opt_loss=probe_sq_ref),
            adapter=ContractCpuAdapter(),
        )
    )
    assert r_loss_b["run_status"] == "COMPLETED"

    m_base = _load_latest_manifest(dir_base)
    m_loss_b = _load_latest_manifest(dir_loss_b)
    assert m_base["provenance"]["extensions"]["opt_loss"]["id"] == "examples.distogram_bin_probe"
    assert m_loss_b["provenance"]["extensions"]["opt_loss"]["id"] == "examples.distogram_bin_sq_probe"
    assert m_base["provenance"]["extensions"]["optimizer"]["id"] == "hallucination_lab.sgd"
    assert m_loss_b["provenance"]["extensions"]["optimizer"]["id"] == "hallucination_lab.sgd"

    step0_base = json.loads((dir_base / "opt_steps/step_000000.json").read_text(encoding="utf-8"))
    step0_loss_b = json.loads((dir_loss_b / "opt_steps/step_000000.json").read_text(encoding="utf-8"))
    assert "mean_bin_prob" in step0_base["opt_terms"]
    assert "mean_bin_prob_sq" in step0_loss_b["opt_terms"]
    assert abs(step0_base["opt_loss"] - step0_loss_b["opt_loss"]) > 1e-4
    g_base = step0_base["grad_record"]["grad_norms"][var_id]
    g_loss_b = step0_loss_b["grad_record"]["grad_norms"][var_id]
    assert g_base > 0.0 and g_loss_b > 0.0 and abs(g_base - g_loss_b) > 1e-6

    # Replacement 2: Replace ONLY custom Optimizer (M4 ClippedRMSPropOptimizer), keep Loss = Loss A
    cfg_opt_b = json.loads(json.dumps(base_cfg))
    cfg_opt_b["optimizer"] = {
        "id": "examples.clipped_rmsprop",
        "version": "1.0.0",
        "state_version": 1,
        "restore_compatibility": "examples.clipped_rmsprop.v1",
        "params": {"learning_rate": 0.5, "decay": 0.9, "eps": 1e-8, "clip_norm": 5.0},
    }
    dir_opt_b = tmp_path / "run_lossA_optRMSProp"
    r_opt_b = receipt_to_dict(
        hl.run(
            Request(operation="run", inputs={"output_dir": str(dir_opt_b)}, config=cfg_opt_b),
            extensions=ExtensionBindings(opt_loss=probe_ref, optimizer=rmsprop_ref),
            adapter=ContractCpuAdapter(),
        )
    )
    assert r_opt_b["run_status"] == "COMPLETED"

    m_opt_b = _load_latest_manifest(dir_opt_b)
    assert m_opt_b["provenance"]["extensions"]["opt_loss"]["id"] == "examples.distogram_bin_probe"
    assert m_opt_b["provenance"]["extensions"]["optimizer"]["id"] == "examples.clipped_rmsprop"

    # Step 0 starts from identical init_vars -> identical step 0 opt_loss and grad_norm
    step0_opt_b = json.loads((dir_opt_b / "opt_steps/step_000000.json").read_text(encoding="utf-8"))
    assert abs(step0_base["opt_loss"] - step0_opt_b["opt_loss"]) < 1e-7
    assert abs(step0_base["grad_record"]["grad_norms"][var_id] - step0_opt_b["grad_record"]["grad_norms"][var_id]) < 1e-7
    # After step 0 update, SGD vs ClippedRMSProp produce genuinely different vars_1 -> different step 1 opt_loss
    step1_base = json.loads((dir_base / "opt_steps/step_000001.json").read_text(encoding="utf-8"))
    step1_opt_b = json.loads((dir_opt_b / "opt_steps/step_000001.json").read_text(encoding="utf-8"))
    assert abs(step1_base["opt_loss"] - step1_opt_b["opt_loss"]) > 1e-6

    # Fixed residues must remain strictly unchanged across all 3 runs
    orig_seq = base_cfg["problem"]["states"][0]["chains"][0]["sequence"]
    editable_set = set(base_cfg["problem"]["states"][0]["design_bindings"][0]["residue_indices"])
    for run_dir in (dir_base, dir_loss_b, dir_opt_b):
        for commit_path in sorted((run_dir / "commits").glob("commit_*.json")):
            c_doc = json.loads(commit_path.read_text(encoding="utf-8"))
            seq = c_doc["candidate"]["state_chain_seqs"][state_id][chain_id]
            assert len(seq) == len(orig_seq)
            for idx, ch in enumerate(orig_seq):
                if idx not in editable_set:
                    assert seq[idx] == ch
