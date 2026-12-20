"""Unit, independent math/gradient, CLI/API, and mock end-to-end tests for SBP Hallucination."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import hallucination_lab as hl
from hallucination_lab.applications import sbp
from hallucination_lab import cli
from hallucination_lab.applications.sbp.defaults import (
    AF3_CANONICAL_AA,
    AF3_DISTOGRAM_EDGES_A,
    AF3_DISTOGRAM_NUM_BINS,
    DEFAULT_PRESET_ID,
    SBP_LOSS_ID,
    build_sbp_3stage_schedule,
    build_sbp_batch_config,
    build_sbp_config,
    build_wt_noisy_init_vars,
    get_preset_digest,
    load_preset_data,
)
from hallucination_lab.applications.sbp.loss import SbpDesignLoss, build_sbp_loss, normalize_sbp_loss_params
from hallucination_lab.config import resolve_config
from hallucination_lab.contracts import (
    ChainSpec,
    DiffDeclaration,
    DistogramOutput,
    ErrorCode,
    HallucinationLabError,
    LigandSpec,
    LossInput,
    PrecisionPolicy,
    Request,
    SeqRepresentation,
    StateForwardOutput,
    receipt_to_dict,
)

SBP_MODULES = (
    "hallucination_lab.applications",
    "hallucination_lab.applications.sbp",
    "hallucination_lab.applications.sbp.defaults",
    "hallucination_lab.applications.sbp.loss",
    "hallucination_lab.applications.sbp.api",
)


def _engine_cli(argv: list[str], **kwargs: Any) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = cli.main(argv, stdout=out, stderr=err, **kwargs)
    return rc, out.getvalue(), err.getvalue()


# ---------------------------------------------------------------------------
# 1. Lazy import boundary & built-in RbsB-Cortisol preset integrity
# ---------------------------------------------------------------------------


def test_sbp_lazy_import_boundary() -> None:
    """Importing SBP modules must not eagerly load JAX, NumPy, or AlphaFold 3."""
    pkg_parent = str(Path(hl.__file__).resolve().parents[1])
    probe = f"""
import importlib, sys
for name in {SBP_MODULES!r}:
    importlib.import_module(name)
from hallucination_lab.applications import sbp
for attr in ("build_sbp_config", "build_sbp_loss", "default_extensions", "run", "batch", "score", "check", "resume", "status"):
    assert getattr(sbp, attr) is not None
leaked = [m for m in ("jax", "jaxlib", "numpy", "alphafold3") if m in sys.modules]
assert not leaked, f"Eager heavy imports leaked: {{leaked}}"
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if "site-packages" not in pkg_parent:
        env["PYTHONPATH"] = pkg_parent
    proc = subprocess.run([sys.executable, "-B", "-c", probe], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_rbsb_cortisol_preset_invariants() -> None:
    data, digest = load_preset_data(DEFAULT_PRESET_ID)
    assert digest == get_preset_digest(DEFAULT_PRESET_ID)
    seq = data["scaffold"]["sequence"]
    assert len(seq) == 271
    assert hashlib.sha256(seq.encode("utf-8")).hexdigest().startswith("31f2858f")
    assert len(data["scaffold"]["mutable_residues_1based"]) == 100
    assert data["scaffold"]["hinge_residues_1based"] == [102, 103, 104, 105, 233, 234, 235, 236, 237]
    assert data["ligand"] == {
        "kind": "ccd",
        "chain_id": "C",
        "business_entity_id": "cortisol_hcy",
        "ccd_ids": ["HCY"],
    }
    windows = data["loss"]["holo"]["windows"]
    assert len(windows) == 14
    assert sum(len(w["sites"]) for w in windows) == 33

    layers = data["loss"]["apo"]["layers"]
    assert [len(lay["pairs_1based"]) for lay in layers] == [861, 553, 399]
    pairs_0based = {
        lay["name"]: [[r1 - 1, r2 - 1] for r1, r2 in lay["pairs_1based"]]
        for lay in layers
    }
    pair_sha = hashlib.sha256(
        json.dumps(pairs_0based, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert pair_sha == "f2b231f53d02447411bbf44cf6fbd1814858f7f3f98523ed99a9d8006a530833"


# ---------------------------------------------------------------------------
# 2. Standard engine config assembly, customization, and CLI/API parity
# ---------------------------------------------------------------------------


def test_default_config_resolves_and_matches_sbp_defaults(tmp_path: Path) -> None:
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    cfg = build_sbp_config(weights_path=fake_w, root_seed=7)
    resolved = resolve_config(config=cfg, operation="run")
    eff = resolved.effective

    assert eff["model"]["implementation"] == "balanced_cuda"
    assert eff["model"]["execution_mode"] == "auto"
    assert eff["model"]["cuda_grad_precision"] == "tf32"
    assert eff["model"]["num_msa"] == 2
    assert eff["model"]["msa_sampling"] == "fixed"
    assert eff["eval"]["recycle_count"] == 10
    assert eff["loss"]["id"] == SBP_LOSS_ID
    assert eff["optimizer"]["id"] == "hallucination_lab.sgd"
    assert eff["optimizer"]["params"]["norm_seq_grad"] is True
    assert eff["optimizer"]["params"]["grad_norm_eps"] == pytest.approx(1e-7)

    phases = eff["schedule"]["phases"]
    assert [p["steps"] for p in phases] == [40, 40, 20]
    assert [p["phase_id"] for p in phases] == ["raw_to_soft", "anneal", "hard_ste"]
    assert [p["learning_rate"] for p in phases] == [0.12, 0.10, 0.05]
    assert [p["loss_params"]["hard"] for p in phases] == [0.0, 0.0, 1.0]
    assert all(p["recycle_count"] == 10 and p["recycle_grad_mode"] == "last_only" for p in phases)
    assert all(p["temp_lr_scaling"] is True for p in phases)
    assert [st["feature_seed"] for st in eff["problem"]["states"]] == [101, 101]
    # User override and explicit None clear work cleanly
    cfg_fs202 = build_sbp_config(weights_path=fake_w, feature_seed=202)
    assert [st["feature_seed"] for st in cfg_fs202["problem"]["states"]] == [202, 202]
    cfg_fsnone = build_sbp_config(weights_path=fake_w, feature_seed=None)
    assert all("feature_seed" not in st for st in cfg_fsnone["problem"]["states"])


def test_wt_noisy_init_determinism_and_seed_coupling() -> None:
    data, _ = load_preset_data()
    seq = data["scaffold"]["sequence"]
    mut = data["scaffold"]["mutable_residues_1based"]

    init_s0 = np.asarray(build_wt_noisy_init_vars(seq, mut, seed=0), dtype=np.float32)
    init_s0_b = np.asarray(build_wt_noisy_init_vars(seq, mut, seed=0), dtype=np.float32)
    init_s9 = np.asarray(build_wt_noisy_init_vars(seq, mut, seed=9), dtype=np.float32)
    assert init_s0.shape == (100, 20)
    assert np.array_equal(init_s0, init_s0_b)
    assert not np.array_equal(init_s0, init_s9)

    decoded = "".join(AF3_CANONICAL_AA[i] for i in np.argmax(init_s0, axis=-1))
    expected_wt = "".join(seq[r - 1] for r in mut)
    assert decoded == expected_wt

    cfg_a = build_sbp_config(overrides={"run.root_seed": 9})
    cfg_b = build_sbp_config(root_seed=9)
    assert cfg_a["problem"]["init_vars"] == cfg_b["problem"]["init_vars"]

    batch_q = build_sbp_batch_config([11, 22])
    assert [t["task_id"] for t in batch_q["tasks"]] == ["seed_11", "seed_22"]
    assert batch_q["tasks"][0]["config"]["problem"]["init_vars"] != batch_q["tasks"][1]["config"]["problem"]["init_vars"]

    # Seed list takes precedence over overrides run.root_seed (matching engine batch semantics)
    batch_ov = build_sbp_batch_config([1, 2], overrides={"run.root_seed": 9, "run.eval_seed": 77})
    t1, t2 = batch_ov["tasks"]
    assert t1["config"]["run"]["root_seed"] == 1 and t2["config"]["run"]["root_seed"] == 2
    assert t1["config"]["run"]["eval_seed"] == 77 and t2["config"]["run"]["eval_seed"] == 77
    assert t1["config"]["problem"]["init_vars"] == build_sbp_config(root_seed=1)["problem"]["init_vars"]
    assert t2["config"]["problem"]["init_vars"] == build_sbp_config(root_seed=2)["problem"]["init_vars"]
    assert t1["config"]["problem"]["init_vars"] != t2["config"]["problem"]["init_vars"]

    # Direct root_seed kwarg conflict raises clean USAGE error (never TypeError)
    with pytest.raises(HallucinationLabError) as exc_rs:
        build_sbp_batch_config([1, 2], root_seed=9)
    assert exc_rs.value.diagnostic.code == ErrorCode.USAGE

    # String seed lists and parsed overrides also preserve per-seed root_seed and init_vars
    from hallucination_lab.applications.sbp import api as sbp_api
    req_b, _ext_b, _task_ext_b, _named_b = sbp_api._prepare_batch_call(
        operation="batch", seeds="1,2", overrides=["run.root_seed=9"]
    )
    bt1, bt2 = req_b.config["tasks"]
    assert bt1["config"]["run"]["root_seed"] == 1 and bt2["config"]["run"]["root_seed"] == 2
    assert bt1["config"]["problem"]["init_vars"] == build_sbp_config(root_seed=1)["problem"]["init_vars"]
    assert bt2["config"]["problem"]["init_vars"] == build_sbp_config(root_seed=2)["problem"]["init_vars"]


def test_full_customization_and_scaffold_swap_safety(tmp_path: Path) -> None:
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    custom_cfg = build_sbp_config(
        preset=None,
        weights_path=fake_w,
        sequence="ACDEFGHIKLMNPQRSTVWY",
        mutable_residues_1based=[2, 4, 6, 8, 10],
        hinge_residues_1based=[4, 8],
        ligand={"kind": "smiles", "chain_id": "L", "smiles": "CCO"},
        apo_layers=[
            {
                "name": "custom_layer",
                "width_A": 5.5,
                "ceiling": 0.05,
                "coverage_scale": 0.1,
                "weight": 1.0,
                "pairs_1based": [[2, 12], [3, 13], [4, 14]],
            }
        ],
        holo_windows=[
            {"name": "w1", "sites": [{"residue_1based": 6, "distance_cap_A": 6.0}]},
            {"name": "w2", "sites": [{"residue_1based": 10, "distance_cap_A": 7.0}]},
        ],
        schedule=build_sbp_3stage_schedule(soft_steps=2, anneal_steps=0, hard_steps=1, recycle_count=1),
        optimizer={"id": "hallucination_lab.adam", "version": "1.0.0", "params": {"learning_rate": 0.05}},
        eval_recycle_count=1,
    )
    resolved = resolve_config(config=custom_cfg, operation="run")
    assert resolved.effective["optimizer"]["id"] == "hallucination_lab.adam"
    assert [p["phase_id"] for p in resolved.effective["schedule"]["phases"]] == ["raw_to_soft", "hard_ste"]
    holo_st = resolved.effective["problem"]["states"][1]
    assert holo_st["chains"][1]["ligand_kind"] == "smiles"
    assert holo_st["token_buckets"] is None
    assert holo_st["feature_seed"] is None

    with pytest.raises(HallucinationLabError) as exc_info:
        build_sbp_config(sequence="ACDEFGHIKLMNPQRSTVWY")
    assert exc_info.value.diagnostic.code == ErrorCode.CONFIG

    rbsb_smiles = build_sbp_config(ligand={"kind": "smiles", "chain_id": "C", "smiles": "CC(=O)O"})
    assert "token_buckets" not in rbsb_smiles["problem"]["states"][1]


def test_example_toml_and_cli_api_batch_preflight_without_af3(repo_root: Path, tmp_path: Path, monkeypatch) -> None:
    # The queue identity includes the base directory of inline and file-backed tasks.
    monkeypatch.chdir(tmp_path)
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    ex_toml = repo_root / "tests/fixtures/applications/sbp/rbsb_cortisol.toml"

    # Native TOML resolves cleanly through core resolve_config without AF3
    resolved = resolve_config(
        config_path=ex_toml,
        overrides={"model": {"weights_path": str(fake_w)}},
        operation="run",
    )
    assert resolved.effective["loss"]["id"] == SBP_LOSS_ID
    assert resolved.effective["optimizer"]["id"] == "hallucination_lab.sgd"
    assert [st["feature_seed"] for st in resolved.effective["problem"]["states"]] == [101, 101]

    shown = build_sbp_config(weights_path=fake_w, overrides=["run.root_seed=5"])
    assert shown["version"] == 1 and shown["loss"]["id"] == SBP_LOSS_ID
    assert shown["run"]["root_seed"] == 5

    # CLI vs Python API batch check parity (no AF3 required, creates no files)
    out_dir = tmp_path / "batch_not_created"
    api_b = receipt_to_dict(
        sbp.check(
            target_operation="batch",
            weights_path=fake_w,
            seeds="1,2",
            inputs={"output_dir": str(out_dir)},
        )
    )
    queue = tmp_path / "queue.json"
    queue.write_text(json.dumps(build_sbp_batch_config([1, 2], weights_path=fake_w)))
    rc_b, out_b, err_b = _engine_cli([
        "check", "--operation", "batch", "--batch-config", str(queue),
        "--bind-loss", f"sbp={sbp.SBP_LOSS_LOCATOR}", "--output", str(out_dir),
    ])
    assert rc_b == 0, err_b
    assert not out_dir.exists()
    cli_b = json.loads(out_b)
    assert sorted(api_b["payload"]["batch_preview"]["backend_plan"]["tasks"].keys()) == ["seed_1", "seed_2"]
    assert sorted(cli_b["payload"]["batch_preview"]["backend_plan"]["tasks"].keys()) == ["seed_1", "seed_2"]
    assert api_b["payload"]["batch_preview"]["queue_digest"] == cli_b["payload"]["batch_preview"]["queue_digest"]

    # Invalid CLI usage returns structured JSON receipt on stderr with exit code 2
    rc_bad, out_bad, err_bad = _engine_cli(["run", "--nonexistent-flag"])
    assert rc_bad == 2
    assert out_bad == ""
    err_doc = json.loads(err_bad)
    assert err_doc["request_status"] == "FAILED"
    assert err_doc["error"]["code"] == "USAGE"


def test_custom_loss_replacement_not_overridden(tmp_path: Path) -> None:
    """When config specifies a non-SBP loss, SBP API must not force SbpDesignLoss."""
    from hallucination_lab.applications.sbp import api as sbp_api

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    cfg = build_sbp_config(
        weights_path=fake_w,
        loss={"id": "examples.custom_loss", "version": "1.0.0", "params": {}, "direction": "minimize"},
    )
    _req, merged_ext, _doc = sbp_api._prepare_single_call("run", config=cfg)
    assert merged_ext is None

    # Default SBP config auto-binds SbpDesignLoss locator
    default_cfg = build_sbp_config(weights_path=fake_w)
    _req2, merged_ext2, _doc2 = sbp_api._prepare_single_call("run", config=default_cfg)
    assert merged_ext2 is not None and merged_ext2.opt_loss is not None
    assert merged_ext2.opt_loss.spec == sbp.SBP_LOSS_LOCATOR


def test_check_run_cli_api_parity_with_af3(repo_root: Path, tmp_path: Path) -> None:
    pytest.importorskip("alphafold3")
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    ex_toml = repo_root / "tests/fixtures/applications/sbp/rbsb_cortisol.toml"

    eng_rec = receipt_to_dict(
        hl.check(
            Request(
                operation="check",
                inputs={"target_operation": "run", "config_path": str(ex_toml)},
                overrides={"model": {"weights_path": str(fake_w)}},
            ),
            extensions=sbp.default_extensions(),
        )
    )
    assert eng_rec["request_status"] == "DONE"

    api_rec = receipt_to_dict(
        sbp.check(target_operation="run", config_path=ex_toml, weights_path=fake_w, overrides={"run.root_seed": 5})
    )
    rc, stdout, stderr = _engine_cli([
        "check", "--operation", "run", "--config", str(ex_toml), "--loss-impl", sbp.SBP_LOSS_LOCATOR,
        "--set", f'model.weights_path="{fake_w}"', "--set", "run.root_seed=5",
    ])
    assert rc == 0, stderr
    cli_rec = json.loads(stdout)
    assert api_rec["request_status"] == "DONE"
    assert cli_rec["request_status"] == "DONE"
    assert api_rec["payload"] == cli_rec["payload"]


# ---------------------------------------------------------------------------
# 3. Independent NumPy reference math & JAX gradient / finite-diff verification
# ---------------------------------------------------------------------------


def _numpy_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _independent_sbp_loss_numpy(
    *,
    apo_logits: np.ndarray | None,
    holo_logits: np.ndarray | None,
    seq_probs: np.ndarray | None,
    seq_hard: np.ndarray | None,
    tok_seq: np.ndarray | None,
    eval_mode: bool,
    hard_mix: float,
    runtime_spec: dict[str, Any],
    apo_p0: int = 0,
    holo_p0: int = 0,
    lig_0: int = 0,
    lig_1: int = 0,
    ref_r0: int = 0,
) -> dict[str, float]:
    """Independent pure-NumPy reference implementation directly from the SBP opening/contact/hinge equations."""
    edges = np.asarray(AF3_DISTOGRAM_EDGES_A, dtype=np.float64)

    apo_loss = 0.0
    apo_max_viol = 0.0
    if runtime_spec["apo_enabled"]:
        assert apo_logits is not None
        tau = float(runtime_spec["apo_tau"])
        for lay in runtime_spec["apo_layers"]:
            cutoff = float(lay["width_A"])
            cdf = np.zeros(AF3_DISTOGRAM_NUM_BINS, dtype=np.float64)
            k = int(np.searchsorted(edges, cutoff, side="right")) - 1
            if k < 0:
                cdf[0] = cutoff / edges[0]
            else:
                cdf[: k + 1] = 1.0
                if k + 1 < len(edges):
                    cdf[k + 1] = (cutoff - edges[k]) / (edges[k + 1] - edges[k])

            pairs = np.asarray(lay["pairs_1based"], dtype=np.int64) - 1
            z = apo_logits[apo_p0 + pairs[:, 0], apo_p0 + pairs[:, 1], :].astype(np.float64)
            q = np.sum(_numpy_softmax(z) * cdf[None, :], axis=-1)

            obs = 0.0
            for col in (0, 1):
                sites = sorted(set(int(s) for s in pairs[:, col]))
                lme_vals = []
                for s in sites:
                    qs = q[pairs[:, col] == s] / tau
                    pk = float(np.max(qs))
                    lme_vals.append(tau * (pk + np.log(np.sum(np.exp(qs - pk))) - np.log(len(qs))))
                obs += 0.5 * float(np.mean(lme_vals))
            gap = max(0.0, (obs - float(lay["ceiling"])) / float(lay["coverage_scale"]))
            apo_loss += float(lay["weight"]) * (gap ** 2)
            apo_max_viol = max(apo_max_viol, gap)

    holo_unscaled = 0.0
    holo_loss = 0.0
    holo_max_viol = 0.0
    if runtime_spec["holo_enabled"]:
        assert holo_logits is not None
        first_bin = 1 if runtime_spec["holo_exclude_first_bin"] else 0
        tau_h = float(runtime_spec["holo_tau"])
        deficits = []
        for win in runtime_spec["holo_windows"]:
            best_q = -1.0
            for site in win["sites"]:
                r0 = int(site["residue_1based"]) - 1
                cap = float(site["distance_cap_A"])
                last_bin = int(np.searchsorted(edges, cap + 1e-9, side="right")) - 1
                z = holo_logits[holo_p0 + r0, lig_0:lig_1, :].astype(np.float64)
                p = _numpy_softmax(z)
                q_a = np.sum(p[:, first_bin : last_bin + 1], axis=-1)
                best_q = max(best_q, float(np.max(q_a)))
            deficits.append(max(0.0, tau_h - best_q))
        d_arr = np.asarray(deficits, dtype=np.float64)
        holo_unscaled = float(np.mean(d_arr ** 2))
        holo_loss = float(runtime_spec["holo_weight"]) * holo_unscaled
        holo_max_viol = float(np.max(d_arr)) / tau_h

    hinge_prior = 0.0
    if runtime_spec["hinge_enabled"]:
        aa_to_idx = {aa: i for i, aa in enumerate(runtime_spec["aa_alphabet"])}
        mut_map = {r: i for i, r in enumerate(runtime_spec["mutable_residues_1based"])}
        h_res_0 = [r - 1 for r in runtime_spec["hinge_residues_1based"]]
        h_var = [mut_map[r] for r in runtime_spec["hinge_residues_1based"]]
        h_wt = [aa_to_idx[aa] for aa in runtime_spec["hinge_wt_aas"]]
        coeff = float(runtime_spec["hinge_coefficient"])
        if eval_mode:
            assert tok_seq is not None
            vals = [1.0 - float(tok_seq[ref_r0 + r0, wi]) for r0, wi in zip(h_res_0, h_wt)]
            hinge_prior = coeff * float(np.mean(vals))
        else:
            assert seq_probs is not None and seq_hard is not None
            soft_v = float(np.mean([1.0 - float(seq_probs[vi, wi]) for vi, wi in zip(h_var, h_wt)]))
            hard_v = float(np.mean([1.0 - float(seq_hard[vi, wi]) for vi, wi in zip(h_var, h_wt)]))
            hinge_prior = coeff * ((1.0 - hard_mix) * soft_v + hard_mix * hard_v)

    total = apo_loss + holo_loss + hinge_prior
    return {
        "total_loss": total,
        "apo_loss": apo_loss,
        "holo_loss": holo_loss,
        "holo_unscaled": holo_unscaled,
        "hinge_prior": hinge_prior,
        "apo_max_violation": apo_max_viol,
        "holo_max_violation": holo_max_viol,
        "maximum_violation": max(apo_max_viol, holo_max_viol),
    }


def _make_state_view(
    state_id: str,
    logits: Any,
    *,
    protein_len: int,
    protein_chain_id: str = "A",
    ligand_chain_id: str | None = None,
    ligand_atoms: int = 0,
    ligand_first: bool = False,
    tok_seq: Any | None = None,
) -> Any:
    import jax.numpy as jnp

    chains: list[ChainSpec] = []
    if ligand_chain_id is not None and ligand_first:
        chains.append(
            ChainSpec(
                chain_id=ligand_chain_id,
                business_entity_id="lig",
                copy_index=1,
                kind="ligand",
                ligand_spec=LigandSpec(kind="ccd", ccd_ids=("HCY",)),
                residue_span=None,
                token_span=(0, ligand_atoms),
            )
        )
        p_span = (ligand_atoms, ligand_atoms + protein_len)
    else:
        p_span = (0, protein_len)
    chains.append(
        ChainSpec(
            chain_id=protein_chain_id,
            business_entity_id="prot",
            copy_index=1,
            kind="protein",
            ligand_spec=None,
            residue_span=(0, protein_len),
            token_span=p_span,
        )
    )
    if ligand_chain_id is not None and not ligand_first:
        chains.append(
            ChainSpec(
                chain_id=ligand_chain_id,
                business_entity_id="lig",
                copy_index=1,
                kind="ligand",
                ligand_spec=LigandSpec(kind="ccd", ccd_ids=("HCY",)),
                residue_span=None,
                token_span=(protein_len, protein_len + ligand_atoms),
            )
        )

    if tok_seq is None:
        tok_seq = jnp.zeros((protein_len, 20), dtype=logits.dtype)
    return SimpleNamespace(
        state_id=state_id,
        distogram=SimpleNamespace(logits=logits),
        topology_map=SimpleNamespace(chains=tuple(chains)),
        seq_binding=SimpleNamespace(token_seq=tok_seq),
    )


def _make_seq_rep(var_id: str, probs: Any, hard_oh: Any) -> SeqRepresentation:
    import jax.numpy as jnp

    return SeqRepresentation(
        mode="soft",
        continuous_seq={var_id: probs},
        probs={var_id: probs},
        pssm={var_id: probs},
        hard_one_hot={var_id: hard_oh},
        hard_aa_ids={var_id: jnp.argmax(hard_oh, axis=-1).astype(jnp.int32)},
        token_seq={var_id: probs},
        msa_query_seq={var_id: probs},
        profile_seq={var_id: probs},
        diff_declaration=DiffDeclaration(diff_kind="analytic"),
    )


def test_independent_math_rbsb_preset_fp64_and_fp32() -> None:
    jax = pytest.importorskip("jax")
    prev_x64 = bool(jax.config.x64_enabled)
    with jax.enable_x64():
        _run_independent_math_rbsb_preset(jax)
    assert bool(jax.config.x64_enabled) == prev_x64


def _run_independent_math_rbsb_preset(jax: Any) -> None:
    import jax.numpy as jnp

    loss_fn = build_sbp_loss(preset="rbsb_cortisol")
    _, rspec = normalize_sbp_loss_params(preset="rbsb_cortisol")

    rng = np.random.default_rng(123)
    apo_np = rng.normal(0.0, 1.2, size=(271, 271, 64))
    apo_np[:, :, :15] += 2.2
    holo_np = rng.normal(0.0, 1.2, size=(271 + 26, 271 + 26, 64))
    holo_np[:, :, 25:] += 2.0
    probs_np = _numpy_softmax(rng.normal(0.0, 1.0, size=(100, 20)))
    hard_np = np.eye(20, dtype=np.float64)[rng.integers(0, 20, size=100)]
    tok_np = np.eye(20, dtype=np.float64)[rng.integers(0, 20, size=271)]

    for dtype_np, dtype_j, tol in ((np.float64, jnp.float64, 1e-12), (np.float32, jnp.float32, 2e-5)):
        for eval_mode, hard_mix in ((False, 0.0), (False, 1.0), (False, 0.35), (True, 0.0)):
            apo_v = _make_state_view("sbp_apo", jnp.asarray(apo_np.astype(dtype_np), dtype=dtype_j), protein_len=271, tok_seq=jnp.asarray(tok_np.astype(dtype_np), dtype=dtype_j))
            holo_v = _make_state_view("sbp_holo", jnp.asarray(holo_np.astype(dtype_np), dtype=dtype_j), protein_len=271, ligand_chain_id="C", ligand_atoms=26, tok_seq=jnp.asarray(tok_np.astype(dtype_np), dtype=dtype_j))
            seq_rep = None if eval_mode else _make_seq_rep("sbp_site", jnp.asarray(probs_np.astype(dtype_np), dtype=dtype_j), jnp.asarray(hard_np.astype(dtype_np), dtype=dtype_j))
            inp = LossInput(
                states={"sbp_apo": apo_v, "sbp_holo": holo_v},
                design_vars=None,
                seq_rep=seq_rep,
                sched_params={} if eval_mode else {"hard": hard_mix},
                loss_cfg=loss_fn.metadata.params,
            )
            out = loss_fn.compute(inp)
            ref = _independent_sbp_loss_numpy(
                apo_logits=apo_np,
                holo_logits=holo_np,
                seq_probs=probs_np,
                seq_hard=hard_np,
                tok_seq=tok_np,
                eval_mode=eval_mode,
                hard_mix=hard_mix,
                runtime_spec=rspec,
                lig_0=271,
                lig_1=271 + 26,
            )
            assert abs(float(out.total_loss) - ref["total_loss"]) < tol
            assert ref["apo_loss"] > 0.0 and ref["holo_loss"] > 0.0 and ref["hinge_prior"] > 0.0
            for k, rv in ref.items():
                if k == "total_loss":
                    continue
                assert abs(float(out.terms[k]) - rv) < tol, f"Mismatch on {k}: {float(out.terms[k])} vs {rv}"


def test_finite_difference_gradients_and_pocket_tie_and_chain_order() -> None:
    jax = pytest.importorskip("jax")
    prev_x64 = bool(jax.config.x64_enabled)
    with jax.enable_x64():
        _run_finite_difference_gradients_and_pocket_tie(jax)
    assert bool(jax.config.x64_enabled) == prev_x64


def _run_finite_difference_gradients_and_pocket_tie(jax: Any) -> None:
    import jax.numpy as jnp

    params = dict(
        preset=None,
        apo_layers=[
            {
                "name": "l0",
                "width_A": 5.0,
                "ceiling": 0.02,
                "coverage_scale": 0.08,
                "weight": 0.4,
                "pairs_1based": [[1, 5], [1, 6], [2, 6], [3, 7]],
            },
            {
                "name": "l1",
                "width_A": 7.2,
                "ceiling": 0.05,
                "coverage_scale": 0.15,
                "weight": 0.6,
                "pairs_1based": [[2, 7], [3, 8]],
            },
        ],
        holo_windows=[
            {"name": "w0", "sites": [{"residue_1based": 2, "distance_cap_A": 5.4375}, {"residue_1based": 3, "distance_cap_A": 6.0625}]},
            {"name": "w1", "sites": [{"residue_1based": 5, "distance_cap_A": 6.6875}]},
        ],
        mutable_residues_1based=[2, 4, 6, 8],
        hinge_residues_1based=[2, 8],
        hinge_wt_aas="AV",
        hinge_coefficient=0.05,
        loss_dtype="float64",
    )
    loss_fn = SbpDesignLoss(**params)
    _, rspec = normalize_sbp_loss_params(**params)

    rng = np.random.default_rng(77)
    apo_np = rng.normal(0.0, 0.8, size=(8, 8, 64))
    apo_np[:, :, :14] += 2.0
    holo_np = rng.normal(0.0, 0.8, size=(3 + 8, 3 + 8, 64))
    holo_np[:, :, 25:] += 2.0
    probs_np = _numpy_softmax(rng.normal(0.0, 0.7, size=(4, 20)))
    hard_np = rng.normal(0.0, 0.5, size=(4, 20))
    tok_np = np.eye(20, dtype=np.float64)[rng.integers(0, 20, size=8)]

    def _eval_scalar(apo_l: Any, holo_l: Any, sp: Any, sh: Any) -> Any:
        apo_v = _make_state_view("sbp_apo", apo_l, protein_len=8, tok_seq=jnp.asarray(tok_np))
        holo_v = _make_state_view("sbp_holo", holo_l, protein_len=8, ligand_chain_id="C", ligand_atoms=3, ligand_first=True, tok_seq=jnp.asarray(tok_np))
        rep = _make_seq_rep("sbp_site", sp, sh)
        return loss_fn.compute(
            LossInput(states={"sbp_apo": apo_v, "sbp_holo": holo_v}, design_vars=None, seq_rep=rep, sched_params={"hard": 0.4}, loss_cfg=loss_fn.metadata.params)
        ).total_loss

    val = float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np), jnp.asarray(probs_np), jnp.asarray(hard_np)))
    ref = _independent_sbp_loss_numpy(
        apo_logits=apo_np,
        holo_logits=holo_np,
        seq_probs=probs_np,
        seq_hard=hard_np,
        tok_seq=tok_np,
        eval_mode=False,
        hard_mix=0.4,
        runtime_spec=rspec,
        apo_p0=0,
        holo_p0=3,
        lig_0=0,
        lig_1=3,
    )
    assert abs(val - ref["total_loss"]) < 1e-12

    g_apo, g_holo, g_sp, g_sh = jax.grad(_eval_scalar, argnums=(0, 1, 2, 3))(
        jnp.asarray(apo_np), jnp.asarray(holo_np), jnp.asarray(probs_np), jnp.asarray(hard_np)
    )
    eps = 1e-6
    for idx_tuple in ((0, 4, 3), (1, 5, 12), (2, 7, 25)):
        d = np.zeros_like(apo_np)
        d[idx_tuple] = eps
        fd = (
            float(_eval_scalar(jnp.asarray(apo_np + d), jnp.asarray(holo_np), jnp.asarray(probs_np), jnp.asarray(hard_np)))
            - float(_eval_scalar(jnp.asarray(apo_np - d), jnp.asarray(holo_np), jnp.asarray(probs_np), jnp.asarray(hard_np)))
        ) / (2.0 * eps)
        assert abs(float(g_apo[idx_tuple]) - fd) < 1e-6

    # Bin 0 stays in softmax denominator -> non-zero finite-diff match at bin 0 as well as active bins!
    for idx_tuple in ((3 + 1, 0, 0), (3 + 1, 1, 5), (3 + 4, 2, 10)):
        d = np.zeros_like(holo_np)
        d[idx_tuple] = eps
        fd = (
            float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np + d), jnp.asarray(probs_np), jnp.asarray(hard_np)))
            - float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np - d), jnp.asarray(probs_np), jnp.asarray(hard_np)))
        ) / (2.0 * eps)
        assert abs(float(g_holo[idx_tuple]) - fd) < 1e-6

    for idx_tuple in ((0, 0), (3, 19)):
        d = np.zeros_like(probs_np)
        d[idx_tuple] = eps
        fd_p = (
            float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np), jnp.asarray(probs_np + d), jnp.asarray(hard_np)))
            - float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np), jnp.asarray(probs_np - d), jnp.asarray(hard_np)))
        ) / (2.0 * eps)
        fd_h = (
            float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np), jnp.asarray(probs_np), jnp.asarray(hard_np + d)))
            - float(_eval_scalar(jnp.asarray(apo_np), jnp.asarray(holo_np), jnp.asarray(probs_np), jnp.asarray(hard_np - d)))
        ) / (2.0 * eps)
        assert abs(float(g_sp[idx_tuple]) - fd_p) < 1e-8
        assert abs(float(g_sh[idx_tuple]) - fd_h) < 1e-8

    # Explicit pocket-window tie-splitting test: uniform 1/4 subgradient across 2 sites x 2 atoms
    tie_loss = SbpDesignLoss(
        preset=None,
        apo_enabled=False,
        hinge_enabled=False,
        holo_windows=[
            {"name": "w_tie", "sites": [{"residue_1based": 1, "distance_cap_A": 5.4375}, {"residue_1based": 2, "distance_cap_A": 5.4375}]}
        ],
        loss_dtype="float64",
    )
    tie_logits = np.zeros((4, 4, 64), dtype=np.float64)
    tie_logits[:, :, 20:] = 2.0

    def _tie_fn(h_l: Any) -> Any:
        hv = _make_state_view("sbp_holo", h_l, protein_len=2, ligand_chain_id="C", ligand_atoms=2)
        return tie_loss.compute(
            LossInput(states={"sbp_holo": hv}, design_vars=None, seq_rep=None, sched_params={}, loss_cfg={})
        ).total_loss

    g_tie = np.asarray(jax.grad(_tie_fn)(jnp.asarray(tie_logits)))
    slices = [g_tie[r, a] for r in (0, 1) for a in (2, 3)]
    assert np.linalg.norm(slices[0]) > 1e-6
    for s in slices[1:]:
        assert np.allclose(s, slices[0], atol=1e-12)


def test_loss_error_paths_no_nameerror() -> None:
    """Out-of-range residue/mutable indices raise clean CONTRACT errors (never NameError)."""
    pytest.importorskip("jax")
    import jax.numpy as jnp

    loss_apo = SbpDesignLoss(
        preset=None,
        holo_enabled=False,
        hinge_enabled=False,
        apo_layers=[{"name": "l", "width_A": 5.0, "ceiling": 0.02, "coverage_scale": 0.1, "weight": 1.0, "pairs_1based": [[1, 10]]}],
    )
    av = _make_state_view("sbp_apo", jnp.zeros((5, 5, 64)), protein_len=5)
    with pytest.raises(HallucinationLabError) as e1:
        loss_apo.compute(LossInput(states={"sbp_apo": av}, design_vars=None, seq_rep=None, sched_params={}, loss_cfg={}))
    assert e1.value.diagnostic.code == ErrorCode.CONTRACT

    loss_holo = SbpDesignLoss(
        preset=None,
        apo_enabled=False,
        hinge_enabled=False,
        holo_windows=[{"name": "w", "sites": [{"residue_1based": 10, "distance_cap_A": 5.4375}]}],
    )
    hv = _make_state_view("sbp_holo", jnp.zeros((7, 7, 64)), protein_len=5, ligand_chain_id="C", ligand_atoms=2)
    with pytest.raises(HallucinationLabError) as e2:
        loss_holo.compute(LossInput(states={"sbp_holo": hv}, design_vars=None, seq_rep=None, sched_params={}, loss_cfg={}))
    assert e2.value.diagnostic.code == ErrorCode.CONTRACT

    loss_h = SbpDesignLoss(
        preset=None,
        apo_enabled=False,
        holo_enabled=False,
        hinge_enabled=True,
        mutable_residues_1based=[1, 2, 10],
        hinge_residues_1based=[10],
        hinge_wt_aas="A",
    )
    with pytest.raises(HallucinationLabError) as e3:
        loss_h.compute(LossInput(states={"sbp_apo": av}, design_vars=None, seq_rep=None, sched_params={}, loss_cfg={}))
    assert e3.value.diagnostic.code == ErrorCode.CONTRACT

    short_rep = _make_seq_rep("sbp_site", jnp.full((2, 20), 0.05), jnp.zeros((2, 20)))
    with pytest.raises(HallucinationLabError) as e4:
        loss_h.compute(LossInput(states={"sbp_apo": av}, design_vars=None, seq_rep=short_rep, sched_params={}, loss_cfg={}))
    assert e4.value.diagnostic.code == ErrorCode.CONTRACT


# ---------------------------------------------------------------------------
# 4. End-to-end mock-AF3 CPU workflow tests (requires jax + alphafold3)
# ---------------------------------------------------------------------------


def _make_mock_adapter(on_forward: Any = None):
    """Differentiable toy adapter matching AF3AdapterProtocol (CPU contract testing only)."""
    import jax
    import jax.numpy as jnp

    class _ToySbpAdapter:
        adapter_digest = "toy_sbp_cpu_adapter_v1"
        model_digest = "toy_sbp_cpu_adapter_v1"
        weights_digest = "toy_sbp_no_af3_weights"

        def __init__(self) -> None:
            self.precision_policy = PrecisionPolicy.fp32_verification()
            self.num_msa = 1
            self.msa_sampling = "fixed"
            self.remat_pairformer = False
            self.remat_recycle = False
            rng = np.random.default_rng(17)
            self._w = rng.normal(0.0, 0.35, size=(31, 64))
            self._calls = 0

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
        ) -> StateForwardOutput:
            self._calls += 1
            if on_forward is not None:
                on_forward(self._calls, feats_s.state_id)
            t_s = feats_s.num_tokens
            dtype = jnp.asarray(feats_s.aatype_feat).dtype
            aa_t = jnp.asarray(feats_s.aatype_feat, dtype=dtype)[:t_s]
            prof_t = jnp.asarray(feats_s.profile, dtype=dtype)[:t_s]
            w = jnp.asarray(self._w, dtype=dtype)
            proj = (aa_t + 0.5 * prof_t) @ w
            half = proj[:, None, :] + 0.5 * proj[None, :, :]
            logits = half + jnp.swapaxes(half, 0, 1)
            probs = jax.nn.softmax(logits, axis=-1)
            contact_probs = jnp.sum(probs[..., :19], axis=-1)
            dgram = DistogramOutput(
                logits=logits,
                probs=probs,
                bin_edges=jnp.linspace(2.3125, 21.6875, 63, dtype=dtype),
                contact_probs=contact_probs,
                pair_valid_mask=jnp.ones((t_s, t_s), dtype=jnp.bool_),
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
            )
            return StateForwardOutput(
                state_id=feats_s.state_id,
                distogram=dgram,
                aux_outputs={},
                recycle_count=recycles,
                recycle_grad_mode=recycle_grad_mode,  # type: ignore[arg-type]
                model_digest=self.adapter_digest,
                weights_digest="toy_sbp_no_af3_weights",
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                finite_ok=True,
                diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )

    return _ToySbpAdapter()


def _make_tiny_sbp_config(weights_path: Path, *, steps: tuple[int, int, int] = (2, 1, 1), root_seed: int = 3) -> dict[str, Any]:
    return build_sbp_config(
        preset=None,
        weights_path=weights_path,
        root_seed=root_seed,
        sequence="ACDEFGHIKLMN",
        mutable_residues_1based=[2, 4, 6, 8, 10],
        hinge_residues_1based=[4, 8],
        ligand={"kind": "smiles", "chain_id": "C", "smiles": "CCO"},
        apo_layers=[
            {
                "name": "inner",
                "width_A": 5.5,
                "ceiling": 0.02,
                "coverage_scale": 0.1,
                "weight": 1.0,
                "pairs_1based": [[2, 9], [3, 10], [4, 11]],
            }
        ],
        holo_windows=[
            {"name": "w1", "sites": [{"residue_1based": 2, "distance_cap_A": 6.0625}, {"residue_1based": 6, "distance_cap_A": 6.0625}]},
            {"name": "w2", "sites": [{"residue_1based": 8, "distance_cap_A": 6.6875}]},
        ],
        schedule=build_sbp_3stage_schedule(
            soft_steps=steps[0],
            anneal_steps=steps[1],
            hard_steps=steps[2],
            recycle_count=0,
        ),
        eval_recycle_count=0,
        model={
            "implementation": "native",
            "execution_mode": "auto",
            "num_msa": 1,
            "msa_sampling": "fixed",
        },
        precision={
            "tier": "native",
            "param_dtype": "float32",
            "model_weights_storage_dtype": "float32",
            "model_compute_dtype": "float32",
            "output_dtype": "float32",
            "loss_dtype": "float32",
            "matmul_precision": "highest",
            "flash_attention_implementation": "xla",
            "use_glu_kernel": False,
        },
    )


def test_end_to_end_cpu_score_run_cli_parity_resume_and_batch(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    adapter = _make_mock_adapter()
    cfg = _make_tiny_sbp_config(fake_w, steps=(2, 1, 1), root_seed=5)
    # Write a standard engine v1 TOML file (with explicit init_vars_path for exact wt_noisy parity)
    init_json = tmp_path / "init_vars.json"
    init_json.write_text(json.dumps(cfg["problem"]["init_vars"]), encoding="utf-8")
    cfg_toml = tmp_path / "tiny_sbp.toml"
    cfg_toml.write_text(
        f"""version = 1
[run]
root_seed = 5
vjp_mode = "auto"
return_aux_embeddings = false
retain_distograms = true

[model]
backend = "af3"
weights_path = "{fake_w}"
num_msa = 1
msa_sampling = "fixed"
remat_pairformer = true
remat_recycle = true
implementation = "native"
execution_mode = "auto"
compute_backend = "native"

[precision]
tier = "native"
param_dtype = "float32"
model_weights_storage_dtype = "float32"
model_compute_dtype = "float32"
output_dtype = "float32"
loss_dtype = "float32"
matmul_precision = "highest"
flash_attention_implementation = "xla"
use_glu_kernel = false

[eval]
atomic_feature_mode = "dynamic_argmax"
recycle_count = 0
rng_policy = "fixed"

[problem]
init_mode = "explicit"
init_vars_path = "{init_json}"

[problem.design_vars]
sbp_site = 5

[[problem.states]]
state_id = "sbp_apo"
[[problem.states.chains]]
kind = "protein"
chain_id = "A"
sequence = "ACDEFGHIKLMN"
unpaired_msa = ""
paired_msa = ""
templates = []
[[problem.states.design_bindings]]
var_id = "sbp_site"
var_indices = [0, 1, 2, 3, 4]
chain_id = "A"
residue_indices = [1, 3, 5, 7, 9]

[[problem.states]]
state_id = "sbp_holo"
[[problem.states.chains]]
kind = "protein"
chain_id = "A"
sequence = "ACDEFGHIKLMN"
unpaired_msa = ""
paired_msa = ""
templates = []
[[problem.states.chains]]
kind = "ligand"
chain_id = "C"
ligand_kind = "smiles"
smiles = "CCO"
[[problem.states.design_bindings]]
var_id = "sbp_site"
var_indices = [0, 1, 2, 3, 4]
chain_id = "A"
residue_indices = [1, 3, 5, 7, 9]

[loss]
id = "hallucination_lab.applications.sbp.design_loss"
version = "1.0.0"
direction = "minimize"
comparability_scope = "hallucination_lab.applications.sbp.design_loss.v1"

[loss.params]
apo_enabled = true
apo_state_id = "sbp_apo"
apo_tau = 0.02
holo_enabled = true
holo_state_id = "sbp_holo"
holo_tau = 0.5
holo_weight = 2.734626765322389
holo_exclude_first_bin = true
hinge_enabled = true
hinge_coefficient = 0.0075
hinge_residues_1based = [4, 8]
hinge_wt_aas = "EI"
mutable_residues_1based = [2, 4, 6, 8, 10]
protein_chain_id = "A"
ligand_chain_id = "C"
var_id = "sbp_site"
[[loss.params.apo_layers]]
name = "inner"
width_A = 5.5
ceiling = 0.02
coverage_scale = 0.1
weight = 1.0
pairs_1based = [[2, 9], [3, 10], [4, 11]]
[[loss.params.holo_windows]]
name = "w1"
sites = [{{ residue_1based = 2, distance_cap_A = 6.0625 }}, {{ residue_1based = 6, distance_cap_A = 6.0625 }}]
[[loss.params.holo_windows]]
name = "w2"
sites = [{{ residue_1based = 8, distance_cap_A = 6.6875 }}]

[schedule]
kind = "phased"
terminal_rule = "last_phase_end"
[[schedule.phases]]
phase_id = "raw_to_soft"
steps = 2
mode = "auto"
alpha = 2.0
temperature = 1.0
hard_weight = 0.0
learning_rate = 0.12
temp_lr_scaling = true
recycle_count = 0
recycle_grad_mode = "last_only"
atomic_feature_mode = "dynamic_argmax"
bias_placement = "pre_temp"
discrete_projection_mode = "logits_argmax"
ste_backend = "softmax"
logits_mask_zero = true
token_seq_source = "pseudo"
msa_query_source = "pseudo"
profile_source = "pseudo"
msa_query_grad = true
profile_grad = true
loss_params = {{ hard = 0.0 }}
[schedule.phases.soft_weight]
start = 0.0
end = 1.0
curve = "linear"
endpoint_convention = "colabdesign_1based"
[[schedule.phases]]
phase_id = "anneal"
steps = 1
mode = "auto"
alpha = 2.0
soft_weight = 1.0
hard_weight = 0.0
learning_rate = 0.10
temp_lr_scaling = true
recycle_count = 0
recycle_grad_mode = "last_only"
atomic_feature_mode = "dynamic_argmax"
bias_placement = "pre_temp"
discrete_projection_mode = "logits_argmax"
ste_backend = "softmax"
logits_mask_zero = true
token_seq_source = "pseudo"
msa_query_source = "pseudo"
profile_source = "pseudo"
msa_query_grad = true
profile_grad = true
loss_params = {{ hard = 0.0 }}
[schedule.phases.temperature]
start = 1.0
end = 0.2
curve = "quadratic_decay"
endpoint_convention = "colabdesign_1based"
[[schedule.phases]]
phase_id = "hard_ste"
steps = 1
mode = "hard"
alpha = 2.0
temperature = 0.2
soft_weight = 1.0
hard_weight = 1.0
learning_rate = 0.05
temp_lr_scaling = true
recycle_count = 0
recycle_grad_mode = "last_only"
atomic_feature_mode = "dynamic_argmax"
bias_placement = "pre_temp"
discrete_projection_mode = "logits_argmax"
ste_backend = "softmax"
logits_mask_zero = true
token_seq_source = "pseudo"
msa_query_source = "pseudo"
profile_source = "pseudo"
msa_query_grad = true
profile_grad = true
loss_params = {{ hard = 1.0 }}

[optimizer]
id = "hallucination_lab.sgd"
version = "1.0.0"
[optimizer.params]
learning_rate = 0.12
momentum = 0.0
nesterov = false
weight_decay = 0.0
norm_seq_grad = true
grad_norm_eps = 1e-7
norm_seq_grad_scope = "per_var"
""",
        encoding="utf-8",
    )

    # 1. Compare Python WT extraction with explicit residues in the engine CLI.
    sc_api = receipt_to_dict(sbp.score(config=cfg, wt=True, adapter=adapter))
    rc_sc, out_sc, err_sc = _engine_cli(
        ["score", "--config", str(cfg_toml), "--var-seq", "sbp_site=CEGIL", "--loss-impl", sbp.SBP_LOSS_LOCATOR],
        adapter=adapter,
    )
    assert rc_sc == 0, err_sc
    sc_cli = json.loads(out_sc)
    assert sc_api["payload"]["eval_score"] == pytest.approx(
        sc_cli["payload"]["eval_score"], rel=1e-6, abs=1e-6
    )

    # 2. run: Python API vs CLI parity + final/best + export
    run_api_dir = tmp_path / "run_api"
    run_cli_dir = tmp_path / "run_cli"
    r_api = receipt_to_dict(sbp.run(output_dir=run_api_dir, config=cfg, adapter=adapter))
    rc_r, out_r, err_r = _engine_cli(
        ["run", "--config", str(cfg_toml), "--output", str(run_cli_dir), "--loss-impl", sbp.SBP_LOSS_LOCATOR],
        adapter=adapter,
    )
    assert rc_r == 0, err_r
    r_cli = json.loads(out_r)
    assert r_api["run_status"] == "COMPLETED"
    assert r_cli["run_status"] == "COMPLETED"
    assert r_api["payload"]["final"]["candidate_eval"]["eval_score"] == pytest.approx(
        r_cli["payload"]["final"]["candidate_eval"]["eval_score"], abs=1e-6
    )
    assert r_api["payload"]["best"]["candidate_eval"]["eval_score"] == pytest.approx(
        r_cli["payload"]["best"]["candidate_eval"]["eval_score"], abs=1e-6
    )
    assert r_api["payload"]["final"]["commit_seq"] == 4
    assert r_api["payload"]["best"]["candidate_eval"]["eval_score"] <= r_api["payload"]["final"]["candidate_eval"]["eval_score"] + 1e-12

    exp_dir = tmp_path / "exported"
    exp_rec = receipt_to_dict(sbp.export(run_dir=run_api_dir, output_dir=exp_dir, format="json"))
    assert exp_rec["request_status"] == "DONE"
    assert (exp_dir / "summary.json").is_file()

    # 3. Mid-run checkpoint + stop -> exact sbp.resume continuation to step 4
    partial_dir = tmp_path / "run_partial"
    resumed_dir = tmp_path / "run_resumed"
    control_fired = {"done": False, "run_dir": None}

    def _on_started(run_id: str, rdir: Path) -> None:
        control_fired["run_dir"] = rdir

    def _trigger_after_step2(call_idx: int, state_id: str) -> None:
        # Commit 0 eval (2 calls) + Step 1 opt/eval (~4 calls) -> request checkpoint+stop once run_dir is active
        if not control_fired["done"] and control_fired["run_dir"] is not None and call_idx >= 5:
            control_fired["done"] = True
            sbp.checkpoint(run_dir=control_fired["run_dir"])
            sbp.stop(run_dir=control_fired["run_dir"])

    stop_adapter = _make_mock_adapter(on_forward=_trigger_after_step2)
    r_part = receipt_to_dict(
        sbp.run(output_dir=partial_dir, config=cfg, adapter=stop_adapter, on_run_started=_on_started)
    )
    assert r_part["run_status"] == "STOPPED"
    assert r_part["payload"]["final"]["commit_seq"] < 4

    snap_id = r_part["payload"]["snapshots"][-1]["snapshot_id"]
    r_res = receipt_to_dict(sbp.resume(run_dir=partial_dir, snapshot_id=snap_id, output_dir=resumed_dir, adapter=adapter))
    assert r_res["run_status"] == "COMPLETED"
    assert r_res["payload"]["final"]["commit_seq"] == 4
    assert r_res["payload"]["final"]["candidate_eval"]["eval_score"] == pytest.approx(
        r_api["payload"]["final"]["candidate_eval"]["eval_score"], abs=1e-6
    )
    assert r_res["payload"]["best"]["candidate_eval"]["eval_score"] == pytest.approx(
        r_api["payload"]["best"]["candidate_eval"]["eval_score"], abs=1e-6
    )
    assert r_res["payload"]["final"]["candidate_eval"]["candidate"] == r_api["payload"]["final"]["candidate_eval"]["candidate"]

    # 4. Batch with 2 valid tasks + 1 intentionally failing task + manifest-only resume
    bad_cfg = _make_tiny_sbp_config(fake_w, steps=(1, 0, 0), root_seed=99)
    bad_cfg["loss"] = {"id": "nonexistent.broken_loss", "version": "1.0.0", "params": {}, "direction": "minimize"}
    batch_doc = {
        "version": 1,
        "batch": {"continue_on_error": True},
        "tasks": [
            {"task_id": "ok_1", "config": _make_tiny_sbp_config(fake_w, steps=(1, 0, 0), root_seed=11), "loss_ref": "sbp"},
            {"task_id": "fail_1", "config": bad_cfg},
            {"task_id": "ok_2", "config": _make_tiny_sbp_config(fake_w, steps=(1, 0, 0), root_seed=12), "loss_ref": "sbp"},
        ],
    }
    b_dir = tmp_path / "batch_err_test"
    b_rec = receipt_to_dict(sbp.batch(output_dir=b_dir, batch_config=batch_doc, adapter=adapter))
    assert b_rec["request_status"] == "DONE"
    b_summary = json.loads((b_dir / "batch_summary.json").read_text(encoding="utf-8"))
    assert b_summary["counts"]["completed_tasks"] == 2
    assert b_summary["counts"]["failed_tasks"] == 1
    by_id = {t["task_id"]: t for t in b_summary["tasks"]}
    assert by_id["fail_1"]["status"] == "FAILED"
    assert by_id["ok_1"]["status"] == "COMPLETED"
    assert by_id["ok_2"]["status"] == "COMPLETED"

    # Manifest-only resume skips completed tasks cleanly without re-running them
    calls_before = adapter._calls
    b_res = receipt_to_dict(sbp.batch(output_dir=b_dir, resume_mode="auto", adapter=adapter))
    assert b_res["request_status"] == "DONE"
    assert adapter._calls == calls_before
    b_summary_2 = json.loads((b_dir / "batch_summary.json").read_text(encoding="utf-8"))
    assert b_summary_2["counts"]["completed_tasks"] == 2
    assert b_summary_2["counts"]["skipped_completed_tasks"] == 2
    assert b_summary_2["counts"]["failed_tasks"] == 1


def test_score_wt_uses_merged_overrides_and_preserves_conflict_error(tmp_path: Path) -> None:
    """score(..., wt=True) derives WT from engine-merged config (dict & TOML + overrides) and preserves USAGE on conflict."""
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    adapter = _make_mock_adapter()
    base_cfg = _make_tiny_sbp_config(fake_w, steps=(1, 0, 0), root_seed=5)

    # Override both protein sequence AND design_bindings residue_indices via overrides!
    # Base sequence is "ACDEFGHIKLMN" with mutable [1,3,5,7,9] -> "CEGIL".
    # Overridden sequence is "AYDWFGHYKLMN" with mutable [0,2,4,6,8] -> "ADFHK".
    overridden_states = json.loads(json.dumps(base_cfg["problem"]["states"]))
    for st in overridden_states:
        st["chains"][0]["sequence"] = "AYDWFGHYKLMN"
        st["design_bindings"][0]["residue_indices"] = [0, 2, 4, 6, 8]
    ov = {"problem": {"states": overridden_states}}

    # 1. Inline config dict + overrides
    rec_dict = receipt_to_dict(sbp.score(config=base_cfg, overrides=ov, wt=True, adapter=adapter))
    assert rec_dict["request_status"] == "DONE"
    assert rec_dict["payload"]["candidate"]["var_seqs"] == {"sbp_site": "ADFHK"}
    assert rec_dict["payload"]["candidate"]["state_chain_seqs"]["sbp_apo"]["A"] == "AYDWFGHYKLMN"

    # 2. External TOML config_path + overrides
    init_json = tmp_path / "ov_init.json"
    init_json.write_text(json.dumps(base_cfg["problem"]["init_vars"]), encoding="utf-8")
    toml_p = tmp_path / "base_score.toml"
    toml_p.write_text(
        f"""version = 1
[run]
root_seed = 5
[model]
backend = "af3"
weights_path = "{fake_w}"
num_msa = 1
msa_sampling = "fixed"
implementation = "native"
compute_backend = "native"
[precision]
tier = "native"
param_dtype = "float32"
model_weights_storage_dtype = "float32"
model_compute_dtype = "float32"
output_dtype = "float32"
loss_dtype = "float32"
matmul_precision = "highest"
flash_attention_implementation = "xla"
use_glu_kernel = false
[eval]
atomic_feature_mode = "dynamic_argmax"
recycle_count = 0
rng_policy = "fixed"
[problem]
init_mode = "explicit"
init_vars_path = "{init_json}"
[problem.design_vars]
sbp_site = 5
[[problem.states]]
state_id = "sbp_apo"
[[problem.states.chains]]
kind = "protein"
chain_id = "A"
sequence = "ACDEFGHIKLMN"
[[problem.states.design_bindings]]
var_id = "sbp_site"
var_indices = [0, 1, 2, 3, 4]
chain_id = "A"
residue_indices = [1, 3, 5, 7, 9]
[[problem.states]]
state_id = "sbp_holo"
[[problem.states.chains]]
kind = "protein"
chain_id = "A"
sequence = "ACDEFGHIKLMN"
[[problem.states.chains]]
kind = "ligand"
chain_id = "C"
ligand_kind = "smiles"
smiles = "CCO"
[[problem.states.design_bindings]]
var_id = "sbp_site"
var_indices = [0, 1, 2, 3, 4]
chain_id = "A"
residue_indices = [1, 3, 5, 7, 9]
[loss]
id = "hallucination_lab.applications.sbp.design_loss"
version = "1.0.0"
direction = "minimize"
comparability_scope = "hallucination_lab.applications.sbp.design_loss.v1"
[loss.params]
apo_enabled = true
apo_state_id = "sbp_apo"
holo_enabled = true
holo_state_id = "sbp_holo"
hinge_enabled = false
protein_chain_id = "A"
ligand_chain_id = "C"
var_id = "sbp_site"
[[loss.params.apo_layers]]
name = "inner"
width_A = 5.5
ceiling = 0.02
coverage_scale = 0.1
weight = 1.0
pairs_1based = [[2, 9], [3, 10], [4, 11]]
[[loss.params.holo_windows]]
name = "w1"
sites = [{{ residue_1based = 2, distance_cap_A = 6.0625 }}]
""",
        encoding="utf-8",
    )
    rec_toml = receipt_to_dict(sbp.score(config_path=toml_p, overrides=ov, wt=True, adapter=adapter))
    assert rec_toml["request_status"] == "DONE"
    assert rec_toml["payload"]["candidate"]["var_seqs"] == {"sbp_site": "ADFHK"}
    assert rec_toml["payload"]["candidate"]["state_chain_seqs"]["sbp_holo"]["A"] == "AYDWFGHYKLMN"

    # 3. Conflicting config_path + config must raise engine USAGE error (no invented priority)
    with pytest.raises(HallucinationLabError) as exc_conf:
        sbp.score(config_path=toml_p, config=base_cfg, wt=True, adapter=adapter)
    assert exc_conf.value.diagnostic.code == ErrorCode.USAGE


# ---------------------------------------------------------------------------
# 5. Compute flags, loss override reset, segmented WT derivation, CLI flags, and batch manifest resume
# ---------------------------------------------------------------------------


def test_default_and_example_model_flags_and_loss_id_override_reset(tmp_path: Path) -> None:
    from hallucination_lab.api.operations import _merge_request_tier_and_mode_overrides

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    # Default config omits redundant model implementation/cuda_grad_precision/compute_backend
    cfg = build_sbp_config(weights_path=fake_w)
    for key in ("implementation", "cuda_grad_precision", "compute_backend"):
        assert key not in cfg["model"]
    default_eff = resolve_config(config=cfg, operation="run").effective
    assert default_eff["precision"]["tier"] == "balanced"
    assert default_eff["model"]["implementation"] == "balanced_cuda"
    assert default_eff["model"]["cuda_grad_precision"] == "tf32"
    assert default_eff["model"]["compute_backend"] == "pr2_m2"
    assert default_eff["model"]["execution_mode"] == "auto"

    # All 5 CLI compute flag overrides resolve cleanly on default config
    flag_cases = [
        ({"precision_tier": "fast"}, ("fast", "fast", "bf16", "pr2_m2")),
        ({"precision_tier": "native"}, ("native", "native", None, "native")),
        ({"implementation": "native"}, ("native", "native", None, "native")),
        ({"implementation": "balanced_jax"}, ("balanced", "balanced_jax", None, "pr2_m2")),
        ({"implementation": "fast"}, ("fast", "fast", "bf16", "pr2_m2")),
    ]
    for req_in, expected in flag_cases:
        merged_ov = _merge_request_tier_and_mode_overrides(req_in, {})
        eff = resolve_config(config=cfg, overrides=merged_ov, operation="run").effective
        actual = (
            eff["precision"]["tier"],
            eff["model"]["implementation"],
            eff["model"].get("cuda_grad_precision"),
            eff["model"]["compute_backend"],
        )
        assert actual == expected, f"inputs={req_in}: expected {expected}, got {actual}"

    # Python API build_sbp_config(model={"implementation": ...}) works without manual cuda_grad_precision=None
    for impl, exp_tier, exp_cgp, exp_cb in (
        ("native", "native", None, "native"),
        ("balanced_jax", "balanced", None, "pr2_m2"),
        ("fast", "fast", "bf16", "pr2_m2"),
    ):
        eff = resolve_config(
            config=build_sbp_config(weights_path=fake_w, model={"implementation": impl}),
            operation="run",
        ).effective
        assert eff["precision"]["tier"] == exp_tier
        assert eff["model"]["implementation"] == impl
        assert eff["model"].get("cuda_grad_precision") == exp_cgp
        assert eff["model"]["compute_backend"] == exp_cb

    # Native TOML also omits redundant fields and accepts --precision / --implementation cleanly
    example_toml = Path(__file__).resolve().parents[1] / "tests/fixtures/applications/sbp/rbsb_cortisol.toml"
    for req_in, exp_impl, exp_cgp in (
        ({}, "balanced_cuda", "tf32"),
        ({"precision_tier": "fast"}, "fast", "bf16"),
        ({"implementation": "balanced_jax"}, "balanced_jax", None),
        ({"implementation": "native"}, "native", None),
    ):
        merged_ov = _merge_request_tier_and_mode_overrides(req_in, {"model": {"weights_path": str(fake_w)}})
        eff = resolve_config(config_path=example_toml, overrides=merged_ov, operation="run").effective
        assert eff["model"]["implementation"] == exp_impl
        assert eff["model"].get("cuda_grad_precision") == exp_cgp

    # Switching loss.id via overrides clears SBP params and comparability_scope
    cfg_custom_loss = build_sbp_config(
        weights_path=fake_w,
        overrides={"loss.id": "my.custom_loss", "loss.params": {"alpha": 0.5}},
    )
    assert cfg_custom_loss["loss"]["id"] == "my.custom_loss"
    assert cfg_custom_loss["loss"]["params"] == {"alpha": 0.5}
    assert "comparability_scope" not in cfg_custom_loss["loss"]

    cfg_custom_empty = build_sbp_config(
        weights_path=fake_w,
        overrides={"loss.id": "my.custom_loss", "loss.params": {}},
    )
    assert cfg_custom_empty["loss"]["params"] == {}
    assert "comparability_scope" not in cfg_custom_empty["loss"]

    # Keeping SBP loss.id preserves SBP params when tweaking one parameter
    cfg_tweak = build_sbp_config(
        weights_path=fake_w,
        overrides={"loss.id": SBP_LOSS_ID, "loss.params.holo_weight": 1.25},
    )
    assert cfg_tweak["loss"]["params"]["holo_weight"] == 1.25
    assert cfg_tweak["loss"]["params"]["apo_enabled"] is True


def test_derive_wt_segmented_out_of_order_conflict_and_incomplete() -> None:
    import copy
    from hallucination_lab.applications.sbp.api import _derive_wt_var_seqs

    # 1. Segmented + out-of-order var_indices across multiple bindings and states
    cfg_seg = {
        "problem": {
            "design_vars": {"v": 5},
            "states": [
                {
                    "state_id": "st_a",
                    "chains": [{"kind": "protein", "chain_id": "A", "sequence": "ACDEFGHIKL"}],
                    "design_bindings": [
                        {"var_id": "v", "var_indices": [3, 1], "chain_id": "A", "residue_indices": [7, 2]},
                        {"var_id": "v", "var_indices": [4, 0, 2], "chain_id": "A", "residue_indices": [9, 0, 5]},
                    ],
                },
                {
                    "state_id": "st_b",
                    "chains": [{"kind": "protein", "chain_id": "A", "sequence": "ACDEFGHIKL"}],
                    "design_bindings": [
                        {"var_id": "v", "var_indices": [0, 1, 2], "chain_id": "A", "residue_indices": [0, 2, 5]},
                    ],
                },
            ],
        }
    }
    # var_index: 0->seq[0]=A, 1->seq[2]=D, 2->seq[5]=G, 3->seq[7]=I, 4->seq[9]=L
    assert _derive_wt_var_seqs(cfg_seg) == {"v": "ADGIL"}

    # 2. Cross-state conflict at the same var_index raises clear CONFIG error
    cfg_conflict = copy.deepcopy(cfg_seg)
    cfg_conflict["problem"]["states"][1]["chains"][0]["sequence"] = "ACWEFGHIKL"  # pos 2: D -> W
    with pytest.raises(HallucinationLabError) as exc_conf:
        _derive_wt_var_seqs(cfg_conflict)
    assert exc_conf.value.diagnostic.code == ErrorCode.CONFIG
    assert "Conflicting wild-type residues" in exc_conf.value.diagnostic.message

    # 3. Incomplete coverage (missing var_index 4) raises clear CONFIG error
    cfg_missing = {
        "problem": {
            "design_vars": {"v": 5},
            "states": [
                {
                    "state_id": "st_a",
                    "chains": [{"kind": "protein", "chain_id": "A", "sequence": "ACDEFGHIKL"}],
                    "design_bindings": [
                        {"var_id": "v", "var_indices": [0, 1, 2, 3], "chain_id": "A", "residue_indices": [0, 1, 2, 3]},
                    ],
                }
            ],
        }
    }
    with pytest.raises(HallucinationLabError) as exc_miss:
        _derive_wt_var_seqs(cfg_missing)
    assert exc_miss.value.diagnostic.code == ErrorCode.CONFIG
    assert "missing" in exc_miss.value.diagnostic.message


def test_cli_score_omits_optimizer_impl_and_relative_snapshot_detect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hallucination_lab.applications.sbp import api as sbp_api

    assert "--optimizer-impl" not in _engine_cli(["score", "--help"])[2]
    assert "--optimizer-impl" in _engine_cli(["run", "--help"])[2]
    rc, _, err = _engine_cli(["score", "--config", "sbp.toml", "--optimizer-impl", "foo:bar"])
    assert rc == 2
    assert json.loads(err)["error"]["code"] == ErrorCode.USAGE.value

    # Relative snapshot_ref="snapshot.json" inside snapshots/snap_000001/ locates resolved_config.json
    run_dir = tmp_path / "run_rel"
    (run_dir / "config").mkdir(parents=True)
    snap_dir = run_dir / "snapshots" / "snap_000001"
    snap_dir.mkdir(parents=True)
    snap_file = snap_dir / "snapshot.json"
    snap_file.write_text("{}", encoding="utf-8")
    (run_dir / "config" / "resolved_config.json").write_text(
        json.dumps({"effective": {"loss": {"id": SBP_LOSS_ID}}}),
        encoding="utf-8",
    )
    monkeypatch.chdir(snap_dir)
    assert sbp_api._detect_snapshot_sbp_loss(snapshot_ref="snapshot.json") == (True, False)


def test_batch_sbp_auto_binding_without_loss_ref_and_mixed_custom_safety(tmp_path: Path) -> None:
    from hallucination_lab.applications.sbp import api as sbp_api
    from hallucination_lab.applications.sbp.defaults import SBP_LOSS_LOCATOR
    from hallucination_lab.contracts import ExtensionBindings, ExtensionRef

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    sbp_cfg = build_sbp_config(weights_path=fake_w)
    custom_cfg = build_sbp_config(
        weights_path=fake_w,
        overrides={"loss.id": "my.custom_loss", "loss.params": {}},
    )
    mixed_queue = {
        "version": 1,
        "tasks": [
            {"task_id": "sbp_noref", "config": sbp_cfg},
            {"task_id": "custom_ref", "config": custom_cfg, "loss_ref": "custom"},
        ],
    }

    # 1. Mixed batch_config without loss_ref binds ONLY sbp_noref, leaves custom_ref untouched
    _, ext, task_ext, _ = sbp_api._prepare_batch_call(
        operation="batch",
        batch_config=mixed_queue,
        inputs={"output_dir": str(tmp_path / "out1")},
        named_extensions={"custom": ExtensionBindings(opt_loss=ExtensionRef("my.mod:make_loss"))},
    )
    assert ext is None
    assert task_ext is not None and set(task_ext.keys()) == {"sbp_noref"}
    assert task_ext["sbp_noref"].opt_loss == ExtensionRef(SBP_LOSS_LOCATOR)

    # 2. Explicit task_extensions / CLI loss_bindings / global loss_impl are NEVER overwritten
    explicit_custom = ExtensionRef("user.custom:override_sbp")
    _, _, task_ext_override, _ = sbp_api._prepare_batch_call(
        operation="batch",
        batch_config=mixed_queue,
        inputs={"output_dir": str(tmp_path / "out2")},
        task_extensions={"sbp_noref": ExtensionBindings(opt_loss=explicit_custom)},
    )
    assert task_ext_override is not None
    assert task_ext_override["sbp_noref"].opt_loss == explicit_custom

    _, _, task_ext_cli, _ = sbp_api._prepare_batch_call(
        operation="batch",
        batch_config=mixed_queue,
        inputs={"output_dir": str(tmp_path / "out3"), "loss_bindings": {"sbp_noref": "user.cli:override_sbp"}},
    )
    assert task_ext_cli is None

    _, _, task_ext_global, _ = sbp_api._prepare_batch_call(
        operation="batch",
        batch_config=mixed_queue,
        inputs={"output_dir": str(tmp_path / "out4"), "loss_impl": "user.global:override_sbp"},
    )
    assert task_ext_global is None

    # 3. Pure manifest resume probes batch_manifest.json and binds ONLY SBP tasks with loss_ref=None
    bdir = tmp_path / "manifest_only"
    bdir.mkdir()
    (bdir / "batch_manifest.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {"task_id": "seed_0", "config": sbp_cfg, "overrides": {}, "extension_refs": {}},
                    {"task_id": "custom_0", "config": custom_cfg, "overrides": {}, "extension_refs": {}},
                ]
            }
        ),
        encoding="utf-8",
    )
    _, ext_m, task_ext_m, _ = sbp_api._prepare_batch_call(
        operation="batch",
        inputs={"output_dir": str(bdir), "resume_mode": "auto"},
    )
    assert ext_m is None
    assert task_ext_m is not None and set(task_ext_m.keys()) == {"seed_0"}
    assert task_ext_m["seed_0"].opt_loss == ExtensionRef(SBP_LOSS_LOCATOR)


def test_segmented_wt_score_and_single_config_manifest_resume_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    adapter = _make_mock_adapter()

    # 1. Segmented + out-of-order bindings in score(wt=True) matches explicit WT candidate
    cfg_seg = _make_tiny_sbp_config(fake_w, steps=(1, 0, 0), root_seed=5)
    for st in cfg_seg["problem"]["states"]:
        st["design_bindings"] = [
            {"var_id": "sbp_site", "var_indices": [3, 1], "chain_id": "A", "residue_indices": [7, 3]},
            {"var_id": "sbp_site", "var_indices": [4, 0, 2], "chain_id": "A", "residue_indices": [9, 1, 5]},
        ]
    # Sequence "ACDEFGHIKLMN": idx 1=C, 3=E, 5=G, 7=I, 9=L -> var_seqs = "CEGIL"
    rec_wt = receipt_to_dict(sbp.score(config=cfg_seg, wt=True, adapter=adapter))
    rec_exp = receipt_to_dict(sbp.score(config=cfg_seg, var_seqs={"sbp_site": "CEGIL"}, adapter=adapter))
    assert rec_wt["request_status"] == "DONE"
    assert rec_wt["payload"]["candidate"]["var_seqs"] == {"sbp_site": "CEGIL"}
    assert rec_wt["payload"]["eval_score"] == pytest.approx(rec_exp["payload"]["eval_score"], abs=1e-7)

    # Cross-state conflict raises CONFIG error instead of silently taking first state
    cfg_bad = copy.deepcopy(cfg_seg)
    cfg_bad["problem"]["states"][1]["chains"][0]["sequence"] = "AWDEFGHIKLMN"
    with pytest.raises(HallucinationLabError) as exc_bad:
        sbp.score(config=cfg_bad, wt=True, adapter=adapter)
    assert exc_bad.value.diagnostic.code == ErrorCode.CONFIG

    # 2. Single-config --config + --seeds batch -> task failure -> pure manifest resume without --config / --loss-impl
    cfg_file_cfg = _make_tiny_sbp_config(fake_w, steps=(1, 0, 0), root_seed=0)
    init_path = tmp_path / "sbp_single_init.json"
    init_path.write_text(json.dumps(cfg_file_cfg["problem"]["init_vars"]), encoding="utf-8")
    toml_p = tmp_path / "sbp_single.toml"
    toml_p.write_text(
        f"""version = 1
[run]
root_seed = 0
[model]
backend = "af3"
weights_path = "{fake_w}"
num_msa = 1
msa_sampling = "fixed"
implementation = "native"
[precision]
tier = "native"
param_dtype = "float32"
model_weights_storage_dtype = "float32"
model_compute_dtype = "float32"
output_dtype = "float32"
loss_dtype = "float32"
matmul_precision = "highest"
flash_attention_implementation = "xla"
use_glu_kernel = false
[eval]
atomic_feature_mode = "dynamic_argmax"
recycle_count = 0
rng_policy = "fixed"
[problem]
init_mode = "explicit"
init_vars_path = "{init_path}"
[problem.design_vars]
sbp_site = 5
[[problem.states]]
state_id = "sbp_apo"
[[problem.states.chains]]
kind = "protein"
chain_id = "A"
sequence = "ACDEFGHIKLMN"
[[problem.states.design_bindings]]
var_id = "sbp_site"
var_indices = [0, 1, 2, 3, 4]
chain_id = "A"
residue_indices = [1, 3, 5, 7, 9]
[[problem.states]]
state_id = "sbp_holo"
[[problem.states.chains]]
kind = "protein"
chain_id = "A"
sequence = "ACDEFGHIKLMN"
[[problem.states.chains]]
kind = "ligand"
chain_id = "C"
ligand_kind = "smiles"
smiles = "CCO"
[[problem.states.design_bindings]]
var_id = "sbp_site"
var_indices = [0, 1, 2, 3, 4]
chain_id = "A"
residue_indices = [1, 3, 5, 7, 9]
[loss]
id = "hallucination_lab.applications.sbp.design_loss"
version = "1.0.0"
direction = "minimize"
comparability_scope = "hallucination_lab.applications.sbp.design_loss.v1"
[loss.params]
apo_enabled = true
apo_state_id = "sbp_apo"
holo_enabled = true
holo_state_id = "sbp_holo"
hinge_enabled = false
protein_chain_id = "A"
ligand_chain_id = "C"
var_id = "sbp_site"
[[loss.params.apo_layers]]
name = "inner"
width_A = 5.5
ceiling = 0.02
coverage_scale = 0.1
weight = 1.0
pairs_1based = [[2, 9], [3, 10], [4, 11]]
[[loss.params.holo_windows]]
name = "w1"
sites = [{{ residue_1based = 2, distance_cap_A = 6.0625 }}]
[optimizer]
id = "hallucination_lab.sgd"
version = "1.0.0"
[optimizer.params]
learning_rate = 0.1
norm_seq_grad = true
grad_norm_eps = 1e-7
norm_seq_grad_scope = "per_var"
[schedule]
kind = "phased"
[[schedule.phases]]
phase_id = "p1"
steps = 1
mode = "soft"
soft_weight = 1.0
temperature = 1.0
alpha = 2.0
learning_rate = 0.1
recycle_count = 0
recycle_grad_mode = "last_only"
atomic_feature_mode = "dynamic_argmax"
temp_lr_scaling = false
""",
        encoding="utf-8",
    )

    def _fail_second_task(call_idx: int, _state_id: str) -> None:
        if call_idx > 6:
            raise RuntimeError("Injected failure on second seed task")

    bdir = tmp_path / "single_cfg_batch"
    r1 = receipt_to_dict(
        sbp.batch(
            output_dir=bdir,
            config_path=toml_p,
            seeds=[1, 2],
            continue_on_error=True,
            adapter=_make_mock_adapter(on_forward=_fail_second_task),
        )
    )
    assert r1["payload"]["counts"]["completed_tasks"] == 1
    assert r1["payload"]["counts"]["failed_tasks"] == 1
    manifest_doc = json.loads((bdir / "batch_manifest.json").read_text(encoding="utf-8"))
    assert all(t["extension_refs"].get("loss_ref") is None for t in manifest_doc["tasks"])

    # Pure manifest resume (NO config_path, NO seeds, NO extensions / --loss-impl!)
    r2 = receipt_to_dict(
        sbp.batch(
            output_dir=bdir,
            resume_mode="auto",
            retry_failed=True,
            adapter=adapter,
        )
    )
    assert r2["request_status"] == "DONE"
    assert r2["payload"]["counts"]["completed_tasks"] == 2
    assert r2["payload"]["counts"]["skipped_completed_tasks"] == 1
    assert r2["payload"]["counts"]["newly_completed_tasks"] == 1
    assert r2["payload"]["counts"]["failed_tasks"] == 0

    # 3. Relative snapshot_ref="snapshot.json" resume from inside snapshot directory
    res_src = tmp_path / "rel_snap_src"
    res_dst = tmp_path / "rel_snap_dst"
    cfg_rel = _make_tiny_sbp_config(fake_w, steps=(2, 0, 0), root_seed=11)
    triggered = {"done": False}

    def _trigger_ckpt_stop(call_idx: int, _state_id: str) -> None:
        if not triggered["done"] and call_idx >= 3 and (res_src / "current.json").is_file():
            triggered["done"] = True
            sbp.checkpoint(run_dir=res_src)
            sbp.stop(run_dir=res_src)

    r_src = receipt_to_dict(
        sbp.run(output_dir=res_src, config=cfg_rel, adapter=_make_mock_adapter(on_forward=_trigger_ckpt_stop))
    )
    assert r_src["run_status"] == "STOPPED"
    snap_dirs = sorted((res_src / "snapshots").iterdir())
    assert snap_dirs
    monkeypatch.chdir(snap_dirs[0])
    r_res = receipt_to_dict(sbp.resume(snapshot_ref="snapshot.json", output_dir=res_dst, adapter=adapter))
    assert r_res["request_status"] == "DONE"
    assert r_res["run_status"] == "COMPLETED"


def test_check_batch_flag_guard_and_batch_source_conflict_usage(tmp_path: Path) -> None:
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    with pytest.raises(HallucinationLabError) as exc:
        sbp.check(batch_config_path=tmp_path / "missing.toml", weights_path=fake_w)
    assert exc.value.diagnostic.code == ErrorCode.USAGE

    cfg = build_sbp_config(weights_path=fake_w)
    with pytest.raises(HallucinationLabError) as exc_inline:
        sbp.batch(
            output_dir=tmp_path / "c1",
            batch_config={"version": 1, "tasks": []},
            config=cfg,
        )
    assert exc_inline.value.diagnostic.code == ErrorCode.USAGE

    with pytest.raises(HallucinationLabError) as exc_paths:
        sbp.check(
            target_operation="batch",
            batch_config_path=tmp_path / "b.toml",
            config_path=tmp_path / "c.toml",
        )
    assert exc_paths.value.diagnostic.code == ErrorCode.USAGE


def test_auto_seeds_batch_loss_binding_resolution_priority(tmp_path: Path) -> None:
    from hallucination_lab.applications.sbp import api as sbp_api
    from hallucination_lab.applications.sbp.defaults import SBP_LOSS_LOCATOR
    from hallucination_lab.contracts import ExtensionBindings, ExtensionRef
    from hallucination_lab.runtime.batch import _binding_resolver, normalize_batch_spec

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    def _resolve_seed1(**kwargs: Any) -> tuple[dict[str, str], ExtensionBindings | None]:
        inputs = {"output_dir": str(tmp_path / "auto_b"), **kwargs.pop("inputs", {})}
        req, ext, task_ext, named = sbp_api._prepare_batch_call(
            operation="batch",
            seeds=[1, 2],
            weights_path=fake_w,
            inputs=inputs,
            **kwargs,
        )
        spec = normalize_batch_spec(
            inputs=req.inputs,
            config=req.config,
            overrides=req.overrides,
            request_version=req.version,
        )
        return _binding_resolver(req.inputs, ext, task_ext, named)(spec["tasks"][0])

    in_def, py_def = _resolve_seed1()
    assert in_def == {}
    assert py_def is not None and py_def.opt_loss == ExtensionRef(SBP_LOSS_LOCATOR)

    in_cli, py_cli = _resolve_seed1(inputs={"loss_impl": "custom.mod:cli_loss"})
    assert in_cli.get("loss_impl") == "custom.mod:cli_loss"
    assert py_cli is None or py_cli.opt_loss is None

    py_custom = ExtensionRef("custom.mod:py_loss")
    in_py, py_opt = _resolve_seed1(extensions=ExtensionBindings(opt_loss=py_custom))
    assert "loss_impl" not in in_py
    assert py_opt is not None and py_opt.opt_loss == py_custom

    named_custom = ExtensionRef("custom.mod:named_loss")
    in_named, py_named = _resolve_seed1(
        inputs={"loss_impl": "custom.mod:cli_loss"},
        named_extensions={"sbp": ExtensionBindings(opt_loss=named_custom)},
    )
    assert "loss_impl" not in in_named
    assert py_named is not None and py_named.opt_loss == named_custom

    in_bind, py_bind = _resolve_seed1(
        inputs={
            "loss_bindings": {"sbp": "custom.mod:bind_loss"},
            "loss_impl": "custom.mod:cli_loss",
        }
    )
    assert in_bind.get("loss_impl") == "custom.mod:bind_loss"
    assert py_bind is None or py_bind.opt_loss is None


def test_illegal_seeds_and_root_seed_rejected(tmp_path: Path) -> None:
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    for bad_seed in (True, 3.75, -1):
        with pytest.raises(HallucinationLabError) as exc_q:
            build_sbp_batch_config([bad_seed])  # type: ignore[list-item]
        assert exc_q.value.diagnostic.code in (ErrorCode.CONFIG, ErrorCode.USAGE)

        with pytest.raises(HallucinationLabError) as exc_b:
            sbp.batch(
                output_dir=tmp_path / "bad_b",
                seeds=[bad_seed],  # type: ignore[list-item]
                weights_path=fake_w,
            )
        assert exc_b.value.diagnostic.code in (ErrorCode.CONFIG, ErrorCode.USAGE)

        with pytest.raises(HallucinationLabError) as exc_cfg:
            build_sbp_config(root_seed=bad_seed)  # type: ignore[arg-type]
        assert exc_cfg.value.diagnostic.code == ErrorCode.CONFIG

        with pytest.raises(HallucinationLabError) as exc_ov:
            build_sbp_config(overrides={"run.root_seed": bad_seed})
        assert exc_ov.value.diagnostic.code == ErrorCode.CONFIG

    for raw_val in ("-1", "3.75", "true"):
        with pytest.raises(HallucinationLabError) as exc:
            sbp.check(weights_path=fake_w, overrides=[f"run.root_seed={raw_val}"])
        assert exc.value.diagnostic.code == ErrorCode.CONFIG


def test_sbp_init_overrides_inference_conflicts_none_and_batch(tmp_path: Path) -> None:
    """Verify SBP init override inference, conflict checks, None handling, sequence+manual, full_length_rng, and batch."""
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    data, _ = load_preset_data()
    seq = data["scaffold"]["sequence"]
    mut = data["scaffold"]["mutable_residues_1based"]
    var_id = "sbp_site"
    n_mut = len(mut)
    wt_mut_seq = "".join(seq[r - 1] for r in mut)

    zero_vars = {var_id: [[0.0] * 20 for _ in range(n_mut)]}
    iv_file = tmp_path / "sbp_init.json"
    iv_file.write_text(json.dumps(zero_vars), encoding="utf-8")
    custom_seq = {var_id: "A" * n_mut}

    # 1. Default wt_noisy preserves SBP full_length_rng sampler, same-seed bit-exact, different-seed distinct
    cfg_s0_a = build_sbp_config(weights_path=fake_w, root_seed=0)
    cfg_s0_b = build_sbp_config(weights_path=fake_w, overrides={"run.root_seed": 0})
    cfg_s7 = build_sbp_config(weights_path=fake_w, overrides={"run.root_seed": 7})
    cfg_short_rng = build_sbp_config(weights_path=fake_w, root_seed=0, full_length_rng=False)
    ref_full = build_wt_noisy_init_vars(seq, mut, seed=0, full_length_rng=True)
    assert cfg_s0_a["problem"]["init_mode"] == "explicit"
    assert cfg_s0_a["problem"]["init_vars"][var_id] == ref_full
    assert cfg_s0_a["problem"]["init_vars"] == cfg_s0_b["problem"]["init_vars"]
    assert cfg_s0_a["problem"]["init_vars"] != cfg_s7["problem"]["init_vars"]
    assert cfg_s0_a["problem"]["init_vars"] != cfg_short_rng["problem"]["init_vars"]

    # 2. Manual 3 sources alone infer explicit / explicit / sequence (from default wt_noisy, sequence, and random)
    for base_mode in ("wt_noisy", "sequence", "random"):
        cfg_iv = build_sbp_config(weights_path=fake_w, init_mode=base_mode, overrides={"problem.init_vars": zero_vars})
        eff_iv = resolve_config(config=cfg_iv, operation="run").effective["problem"]
        assert eff_iv["init_mode"] == "explicit", base_mode
        assert eff_iv["init_vars"][var_id][0][0] == 0.0, base_mode
        assert eff_iv["init_sequences"] is None, base_mode

        cfg_ivp = build_sbp_config(weights_path=fake_w, init_mode=base_mode, overrides={"problem.init_vars_path": str(iv_file)})
        eff_ivp = resolve_config(config=cfg_ivp, operation="run").effective["problem"]
        assert eff_ivp["init_mode"] == "explicit", base_mode
        assert eff_ivp["init_vars"] is None, base_mode
        assert eff_ivp["init_vars_path"] == str(iv_file), base_mode
        assert eff_ivp["init_sequences"] is None, base_mode

        cfg_iseq = build_sbp_config(weights_path=fake_w, init_mode=base_mode, overrides={"problem.init_sequences": custom_seq})
        eff_iseq = resolve_config(config=cfg_iseq, operation="run").effective["problem"]
        assert eff_iseq["init_mode"] == "sequence", base_mode
        assert eff_iseq["init_sequences"] == custom_seq, base_mode
        assert eff_iseq["init_vars"] is None, base_mode

    # 3. Explicit problem.init_mode overrides follow core semantics
    eff_rand = resolve_config(
        config=build_sbp_config(weights_path=fake_w, init_mode="sequence", overrides={"problem.init_mode": "random"}),
        operation="run",
    ).effective["problem"]
    assert eff_rand["init_mode"] == "random"
    assert eff_rand["init_vars"] is None and eff_rand["init_sequences"] is None

    eff_seq_auto = resolve_config(
        config=build_sbp_config(weights_path=fake_w, overrides={"problem.init_mode": "sequence"}),
        operation="run",
    ).effective["problem"]
    assert eff_seq_auto["init_mode"] == "sequence"
    assert eff_seq_auto["init_sequences"] == {var_id: wt_mut_seq}
    assert eff_seq_auto["init_vars"] is None

    eff_seq_to_exp = resolve_config(
        config=build_sbp_config(
            weights_path=fake_w,
            init_mode="sequence",
            overrides={"problem": {"init_mode": "explicit", "init_vars": zero_vars}},
        ),
        operation="run",
    ).effective["problem"]
    assert eff_seq_to_exp["init_mode"] == "explicit"
    assert eff_seq_to_exp["init_sequences"] is None
    assert eff_seq_to_exp["init_vars"][var_id][0][0] == 0.0

    # Explicit invalid core init_mode="wt_noisy" in overrides still rejected by core
    cfg_bad_mode = build_sbp_config(weights_path=fake_w, overrides={"problem.init_mode": "wt_noisy"})
    with pytest.raises(HallucinationLabError) as exc_wt:
        resolve_config(config=cfg_bad_mode, operation="run")
    assert exc_wt.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_wt.value.diagnostic.field == "problem.init_mode"

    # 4. Conflicting manual sources / modes rejected with ErrorCode.CONFIG
    with pytest.raises(HallucinationLabError) as exc_both:
        build_sbp_config(
            weights_path=fake_w,
            overrides={"problem": {"init_vars": zero_vars, "init_vars_path": str(iv_file)}},
        )
    assert exc_both.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_both.value.diagnostic.field == "problem.init_vars"

    for bad_prob in (
        {"init_vars": zero_vars, "init_sequences": custom_seq},
        {"init_vars_path": str(iv_file), "init_sequences": custom_seq},
        {"init_mode": "sequence", "init_vars": zero_vars},
        {"init_mode": "sequence", "init_vars_path": str(iv_file)},
        {"init_mode": "explicit", "init_sequences": custom_seq},
        {"init_mode": "random", "init_vars": zero_vars},
        {"init_mode": "random", "init_vars_path": str(iv_file)},
        {"init_mode": "random", "init_sequences": custom_seq},
    ):
        with pytest.raises(HallucinationLabError) as exc_conf:
            build_sbp_config(weights_path=fake_w, overrides={"problem": bad_prob})
        assert exc_conf.value.diagnostic.code == ErrorCode.CONFIG, bad_prob
        assert exc_conf.value.diagnostic.field == "problem.init_mode", bad_prob

    # 5. None values are not misjudged as active manual overrides
    for none_key in ("init_vars_path", "init_sequences"):
        cfg_none = build_sbp_config(weights_path=fake_w, overrides={f"problem.{none_key}": None})
        eff_none = resolve_config(config=cfg_none, operation="run").effective["problem"]
        assert eff_none["init_mode"] == "explicit", none_key
        assert eff_none["init_vars"] is not None, none_key

    eff_none_ivp = resolve_config(
        config=build_sbp_config(weights_path=fake_w, overrides={"problem": {"init_vars": None, "init_vars_path": str(iv_file)}}),
        operation="run",
    ).effective["problem"]
    assert eff_none_ivp["init_mode"] == "explicit"
    assert eff_none_ivp["init_vars"] is None
    assert eff_none_ivp["init_vars_path"] == str(iv_file)

    eff_none_iseq = resolve_config(
        config=build_sbp_config(weights_path=fake_w, overrides={"problem": {"init_vars": None, "init_sequences": custom_seq}}),
        operation="run",
    ).effective["problem"]
    assert eff_none_iseq["init_mode"] == "sequence"
    assert eff_none_iseq["init_sequences"] == custom_seq

    eff_seq_none_iv = resolve_config(
        config=build_sbp_config(weights_path=fake_w, init_mode="sequence", overrides={"problem.init_vars": None}),
        operation="run",
    ).effective["problem"]
    assert eff_seq_none_iv["init_mode"] == "sequence"
    assert eff_seq_none_iv["init_sequences"] == {var_id: wt_mut_seq}

    cfg_clear_iv = build_sbp_config(weights_path=fake_w, overrides={"problem.init_vars": None})
    assert cfg_clear_iv["problem"]["init_mode"] == "explicit"
    with pytest.raises(HallucinationLabError) as exc_clear:
        resolve_config(config=cfg_clear_iv, operation="run")
    assert exc_clear.value.diagnostic.code == ErrorCode.CONFIG
    assert "requires" in exc_clear.value.diagnostic.message

    # 6. Parsed manual-source overrides and batch configs
    manual = build_sbp_config(
        weights_path=fake_w, overrides=[f"problem.init_vars_path={json.dumps(str(iv_file))}"],
    )
    assert manual["problem"]["init_mode"] == "explicit"
    assert manual["problem"]["init_vars_path"] == str(iv_file)
    assert "init_vars" not in manual["problem"]

    for ov_dict, exp_mode in (
        ({"problem.init_vars": zero_vars}, "explicit"),
        ({"problem.init_vars_path": str(iv_file)}, "explicit"),
        ({"problem.init_sequences": custom_seq}, "sequence"),
    ):
        batch_doc = build_sbp_batch_config([0, 1], weights_path=fake_w, overrides=ov_dict)
        assert len(batch_doc["tasks"]) == 2
        for task in batch_doc["tasks"]:
            eff_t = resolve_config(config=task["config"], operation="run").effective["problem"]
            assert eff_t["init_mode"] == exp_mode, ov_dict



def test_sbp_out_of_range_mutable_residues_gives_config_error_not_index_error(tmp_path: Path) -> None:
    """Out-of-range/empty mutable_residues_1based must raise CONFIG (never raw IndexError) across init modes and CLI."""
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    data, _ = load_preset_data()
    seq = data["scaffold"]["sequence"]
    oob = len(seq) + 1
    iv_file = tmp_path / "sbp_init_1.json"
    iv_file.write_text(json.dumps({"sbp_site": [[0.0] * 20]}), encoding="utf-8")

    # 1. Default wt_noisy, sequence, and override init_mode='sequence' raise CONFIG on mutable_residues_1based
    for bad_mut in ([oob], [0], [-1], []):
        for kwargs in (
            {},
            {"init_mode": "sequence"},
            {"overrides": {"problem.init_mode": "sequence"}},
        ):
            with pytest.raises(HallucinationLabError) as exc:
                build_sbp_config(weights_path=fake_w, mutable_residues_1based=bad_mut, **kwargs)
            assert exc.value.diagnostic.code == ErrorCode.CONFIG, (bad_mut, kwargs)
            assert exc.value.diagnostic.field == "mutable_residues_1based", (bad_mut, kwargs)

    # 2. Non-wt_noisy/non-sequence paths also raise CONFIG (matching v3, never raw IndexError)
    for kwargs in (
        {"init_mode": "random"},
        {"overrides": {"problem.init_mode": "random"}},
        {"overrides": {"problem.init_vars_path": str(iv_file)}},
        {"overrides": {"problem.init_vars": {"sbp_site": [[0.0] * 20]}}},
        {"overrides": {"problem.init_sequences": {"sbp_site": "A"}}},
    ):
        with pytest.raises(HallucinationLabError) as exc_other:
            build_sbp_config(weights_path=fake_w, mutable_residues_1based=[oob], **kwargs)
        assert exc_other.value.diagnostic.code == ErrorCode.CONFIG, kwargs

    # 3. Custom-loss + hinge_enabled=False avoids IndexError; negative 0-based index caught by resolve_config (CONFIG)
    cfg_custom_zero = build_sbp_config(
        weights_path=fake_w,
        mutable_residues_1based=[0],
        hinge_enabled=False,
        init_mode="random",
        loss={"id": "custom.loss", "version": "1.0.0", "direction": "minimize", "params": {}},
    )
    with pytest.raises(HallucinationLabError) as exc_core:
        resolve_config(config=cfg_custom_zero, operation="run")
    assert exc_core.value.diagnostic.code == ErrorCode.CONFIG

    cfg_custom_oob = build_sbp_config(
        weights_path=fake_w,
        mutable_residues_1based=[oob],
        hinge_enabled=False,
        init_mode="random",
        loss={"id": "custom.loss", "version": "1.0.0", "direction": "minimize", "params": {}},
    )
    assert cfg_custom_oob["problem"]["states"][0]["design_bindings"][0]["residue_indices"] == [len(seq)]

    # 4. Batch builder also reports CONFIG on mutable_residues_1based
    with pytest.raises(HallucinationLabError) as exc_batch:
        build_sbp_batch_config([0, 1], weights_path=fake_w, mutable_residues_1based=[oob])
    assert exc_batch.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_batch.value.diagnostic.field == "mutable_residues_1based"

    # 5. CLI check with invalid TOML binding index returns exit 2 CONFIG JSON (pure-Python, no JAX/AF3 required)
    bad_toml = tmp_path / "bad_sbp_neg.toml"
    src_toml = (Path(__file__).resolve().parents[1] / "tests/fixtures/applications/sbp/rbsb_cortisol.toml").read_text(encoding="utf-8")
    assert "residue_indices = [5," in src_toml
    bad_toml.write_text(src_toml.replace("residue_indices = [5,", "residue_indices = [-1,", 1), encoding="utf-8")
    rc_toml, _, err_toml = _engine_cli([
        "check", "--operation", "run", "--config", str(bad_toml),
        "--set", f'model.weights_path="{fake_w}"', "--loss-impl", sbp.SBP_LOSS_LOCATOR,
    ])
    assert rc_toml == 2, err_toml
    assert json.loads(err_toml)["error"]["code"] == ErrorCode.CONFIG.value

    # 6. A parsed init_mode override still derives WT mutable sequence.
    seq_doc = build_sbp_config(weights_path=fake_w, overrides=['problem.init_mode="sequence"'])
    assert seq_doc["problem"]["init_mode"] == "sequence"
    wt_mut_seq = "".join(seq[r - 1] for r in data["scaffold"]["mutable_residues_1based"])
    assert seq_doc["problem"]["init_sequences"] == {"sbp_site": wt_mut_seq}


def test_sbp_cli_check_out_of_range_loss_mutable_residues_with_af3(repo_root: Path, tmp_path: Path) -> None:
    """CLI check with out-of-range loss.params.mutable_residues_1based returns exit 2 CONFIG when JAX/AF3 is installed."""
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    data, _ = load_preset_data()
    oob = len(data["scaffold"]["sequence"]) + 1
    config = repo_root / "tests/fixtures/applications/sbp/rbsb_cortisol.toml"
    rc_ov, _, err_ov = _engine_cli([
        "check", "--operation", "run", "--config", str(config), "--loss-impl", sbp.SBP_LOSS_LOCATOR,
        "--set", f'model.weights_path="{fake_w}"', "--set", f"loss.params.mutable_residues_1based=[{oob}]",
    ])
    assert rc_ov == 2, err_ov
    assert json.loads(err_ov)["error"]["code"] == ErrorCode.CONFIG.value


def test_sbp_hinge_residues_bounds_and_semantics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Out-of-range/zero/negative hinge_residues_1based must raise CONFIG on hinge_residues_1based before indexing, while preserving valid, disabled, empty, and custom-loss semantics."""
    from hallucination_lab.applications.sbp import loss as sbp_loss  # noqa: PLC0415

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    data, _ = load_preset_data()
    seq = data["scaffold"]["sequence"]
    n = len(seq)
    oob = n + 1

    # 1. Upper OOB, zero, negative, and mixed illegal hinge residues raise CONFIG on hinge_residues_1based
    #    before normalize_sbp_loss_params is invoked (no IndexError and no Python negative-index wraparound).
    norm_calls: list[dict[str, object]] = []
    orig_norm = sbp_loss.normalize_sbp_loss_params

    def _spy_norm(*args: object, **kwargs: object) -> object:
        norm_calls.append(dict(kwargs))
        return orig_norm(*args, **kwargs)

    monkeypatch.setattr(sbp_loss, "normalize_sbp_loss_params", _spy_norm)
    for bad_hinge in ([oob], [0], [-1], [-oob], [102, 0], [102, oob]):
        for kwargs in (
            {},
            {"init_mode": "random"},
            {"init_mode": "sequence"},
        ):
            norm_calls.clear()
            with pytest.raises(HallucinationLabError) as exc:
                build_sbp_config(weights_path=fake_w, hinge_residues_1based=bad_hinge, **kwargs)
            assert exc.value.diagnostic.code == ErrorCode.CONFIG, (bad_hinge, kwargs)
            assert exc.value.diagnostic.field == "hinge_residues_1based", (bad_hinge, kwargs)
            assert not norm_calls, f"normalize_sbp_loss_params called before bounds check for {bad_hinge}"

    # Random init with matching OOB mutable + hinge also raises CONFIG on hinge_residues_1based (never IndexError)
    norm_calls.clear()
    with pytest.raises(HallucinationLabError) as exc_rand_mut:
        build_sbp_config(
            weights_path=fake_w,
            mutable_residues_1based=[oob],
            hinge_residues_1based=[oob],
            init_mode="random",
        )
    assert exc_rand_mut.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_rand_mut.value.diagnostic.field == "hinge_residues_1based"
    assert not norm_calls

    # Custom scaffold OOB / zero / negative hinge raises CONFIG on hinge_residues_1based
    custom_seq = "ACDEFGHIKL"
    custom_lig = {"kind": "smiles", "chain_id": "L", "smiles": "CCO"}
    for bad_hinge in ([len(custom_seq) + 1], [0], [-1]):
        norm_calls.clear()
        with pytest.raises(HallucinationLabError) as exc_cust:
            build_sbp_config(
                weights_path=fake_w,
                preset=None,
                sequence=custom_seq,
                mutable_residues_1based=[1, 5, 10],
                hinge_residues_1based=bad_hinge,
                ligand=custom_lig,
                apo_enabled=False,
                holo_enabled=False,
            )
        assert exc_cust.value.diagnostic.code == ErrorCode.CONFIG, bad_hinge
        assert exc_cust.value.diagnostic.field == "hinge_residues_1based", bad_hinge
        assert not norm_calls

    # Batch builder propagates CONFIG on hinge_residues_1based
    with pytest.raises(HallucinationLabError) as exc_batch:
        build_sbp_batch_config([0, 1], weights_path=fake_w, hinge_residues_1based=[oob])
    assert exc_batch.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_batch.value.diagnostic.field == "hinge_residues_1based"

    monkeypatch.undo()

    # 2. Valid custom hinge sites (preset subset and custom scaffold exact 1..N boundaries)
    cfg_valid_subset = build_sbp_config(weights_path=fake_w, hinge_residues_1based=[102, 237])
    lp = cfg_valid_subset["loss"]["params"]
    assert lp["hinge_enabled"] is True
    assert lp["hinge_residues_1based"] == [102, 237]
    assert lp["hinge_wt_aas"] == seq[101] + seq[236]
    resolve_config(config=cfg_valid_subset, operation="run")

    cfg_valid_bounds = build_sbp_config(
        weights_path=fake_w,
        preset=None,
        sequence=custom_seq,
        mutable_residues_1based=[1, 5, 10],
        hinge_residues_1based=[1, 10],
        ligand=custom_lig,
        apo_enabled=False,
        holo_enabled=False,
    )
    lp_b = cfg_valid_bounds["loss"]["params"]
    assert lp_b["hinge_enabled"] is True
    assert lp_b["hinge_residues_1based"] == [1, 10]
    assert lp_b["hinge_wt_aas"] == "AL"
    resolve_config(config=cfg_valid_bounds, operation="run")

    # 3. Empty hinge list and hinge_enabled=False preserve existing semantics
    cfg_empty_auto = build_sbp_config(weights_path=fake_w, hinge_residues_1based=[])
    assert cfg_empty_auto["loss"]["params"]["hinge_enabled"] is False
    assert cfg_empty_auto["loss"]["params"]["hinge_residues_1based"] == []
    assert "hinge_wt_aas" not in cfg_empty_auto["loss"]["params"]

    cfg_empty_explicit = build_sbp_config(weights_path=fake_w, hinge_residues_1based=[], hinge_enabled=True)
    assert cfg_empty_explicit["loss"]["params"]["hinge_enabled"] is True
    assert cfg_empty_explicit["loss"]["params"]["hinge_residues_1based"] == []
    assert "hinge_wt_aas" not in cfg_empty_explicit["loss"]["params"]

    for dis_hinge in ([102, 103], [oob]):
        cfg_dis = build_sbp_config(weights_path=fake_w, hinge_residues_1based=dis_hinge, hinge_enabled=False)
        assert cfg_dis["loss"]["params"]["hinge_enabled"] is False
        assert "hinge_wt_aas" not in cfg_dis["loss"]["params"]

    with pytest.raises(HallucinationLabError) as exc_dis_zero:
        build_sbp_config(weights_path=fake_w, hinge_residues_1based=[0], hinge_enabled=False)
    assert exc_dis_zero.value.diagnostic.code == ErrorCode.CONFIG

    # 4. Custom loss ignores built-in hinge sites even when OOB/zero/negative
    custom_loss = {"id": "custom.loss", "version": "1.0.0", "direction": "minimize", "params": {}}
    for ignored_hinge in ([oob], [0], [-1], []):
        cfg_cl = build_sbp_config(
            weights_path=fake_w,
            hinge_residues_1based=ignored_hinge,
            hinge_enabled=True,
            loss=custom_loss,
        )
        assert cfg_cl["loss"] == custom_loss
