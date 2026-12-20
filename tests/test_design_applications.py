"""Default-precision unit, preset, config, structure-parser, boundary, and CLI/API tests for VHH, Binder, and Pocket applications.

FP64 exact NumPy parity and finite-difference gradient tests live in
``tests/test_design_applications_fp64.py`` so FP64 and default-precision suites
can run in separate Python processes without ``jax_enable_x64`` leakage.
"""

from __future__ import annotations

import io
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import hallucination_lab
from hallucination_lab.applications import binder, pocket, vhh
from hallucination_lab.config import resolve_config
from hallucination_lab.contracts import (
    DiffDeclaration,
    DistogramOutput,
    ErrorCode,
    HallucinationLabError,
    PrecisionPolicy,
    StateForwardOutput,
    receipt_to_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_EAGER = ("jax", "jaxlib", "numpy", "alphafold3")


def _make_toy_adapter(*, num_msa: int = 2, on_forward: Any = None):
    """Differentiable toy AF3AdapterProtocol for end-to-end CPU engine testing."""
    import jax
    import jax.numpy as jnp

    class _ToyAdapter:
        adapter_digest = "toy_design_apps_cpu_adapter_v1"
        model_digest = "toy_design_apps_cpu_adapter_v1"
        weights_digest = "toy_design_apps_no_af3_weights"

        def __init__(self) -> None:
            self.precision_policy = PrecisionPolicy.fp32_verification()
            self.num_msa = num_msa
            self.msa_sampling = "fixed"
            self.remat_pairformer = False
            self.remat_recycle = False
            rng = np.random.default_rng(29)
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
                on_forward(self._calls, feats_s, atom_map_s)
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
                weights_digest="toy_design_apps_no_af3_weights",
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                finite_ok=True,
                diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )

    return _ToyAdapter()


# =============================================================================
# 1. Lazy-import boundary across all design application packages
# =============================================================================

def test_design_applications_lazy_import_boundary() -> None:
    pkg_parent = str(Path(hallucination_lab.__file__).resolve().parents[1])
    probe = f"""
import importlib, sys
for mod in (
    "hallucination_lab.applications",
    "hallucination_lab.applications._common",
    "hallucination_lab.applications._distogram",
    "hallucination_lab.applications.vhh",
    "hallucination_lab.applications.vhh.defaults",
    "hallucination_lab.applications.vhh.loss",
    "hallucination_lab.applications.vhh.api",
    "hallucination_lab.applications.vhh.cli",
    "hallucination_lab.applications.binder",
    "hallucination_lab.applications.binder.defaults",
    "hallucination_lab.applications.binder.loss",
    "hallucination_lab.applications.binder.api",
    "hallucination_lab.applications.binder.cli",
    "hallucination_lab.applications.pocket",
    "hallucination_lab.applications.pocket.structure",
    "hallucination_lab.applications.pocket.defaults",
    "hallucination_lab.applications.pocket.loss",
    "hallucination_lab.applications.pocket.api",
    "hallucination_lab.applications.pocket.cli",
    "hallucination_lab.applications.multichain",
    "hallucination_lab.applications.multichain.defaults",
    "hallucination_lab.applications.multichain.loss",
    "hallucination_lab.applications.multichain.api",
    "hallucination_lab.applications.multichain.cli",
):
    importlib.import_module(mod)
leaked = [m for m in {FORBIDDEN_EAGER!r} if m in sys.modules]
assert not leaked, f"Eager heavy imports leaked: {{leaked}}"
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = pkg_parent
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run([sys.executable, "-B", "-c", probe], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# =============================================================================
# 2. Presets, 4-Backend Resolution, Error Pinpointing, & Structure Parser (No JAX)
# =============================================================================

def test_vhh_preset_all_implementations_and_cli_check(tmp_path: Path) -> None:
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    preset, digest = vhh.load_preset_data()
    assert preset["preset_id"] == "hel_d3l11"
    assert len(digest) == 64
    assert len(preset["target"]["sequence"]) == 129
    assert len(preset["vhh"]["sequence"]) == 127
    assert preset["target"]["hotspot_residues_1based"] == [52, 61, 101, 103]

    cfg = vhh.build_vhh_config(weights_path=fake_w)
    assert cfg["problem"]["design_vars"] == {"vhh_cdr": 36}
    assert cfg["schedule"]["kind"] == "colabdesign_3stage"
    assert (cfg["schedule"]["soft_iters"], cfg["schedule"]["temp_iters"], cfg["schedule"]["hard_iters"]) == (40, 40, 20)
    assert cfg["optimizer"]["id"] == "hallucination_lab.adam"
    assert cfg["model"]["num_msa"] == 64
    assert cfg["model"]["msa_sampling"] == "fixed"

    res_def = resolve_config(config=cfg, operation="run")
    assert res_def.effective["model"]["implementation"] == "balanced_cuda"
    for impl in ("native", "balanced_jax", "balanced_cuda", "fast"):
        r = resolve_config(config=cfg, overrides={"model": {"implementation": impl}}, operation="run")
        assert r.effective["model"]["implementation"] == impl

    toml_p = REPO_ROOT / "examples/vhh/hel_d3l11.toml"
    r_toml = resolve_config(config_path=toml_p, overrides={"model": {"weights_path": str(fake_w)}}, operation="run")
    assert r_toml.effective["loss"]["id"] == vhh.VHH_LOSS_ID
    assert r_toml.effective["model"]["implementation"] == "balanced_cuda"

    with pytest.raises(HallucinationLabError) as exc_info:
        vhh.build_vhh_config(editable_residues_1based=[1, 2, 26], weights_path=fake_w)
    assert exc_info.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_info.value.diagnostic.field == "editable_residues_1based"

    buf_out, buf_err = io.StringIO(), io.StringIO()
    code = vhh.main(["show-config", "--weights", str(fake_w)], stdout=buf_out, stderr=buf_err)
    assert code == 0, buf_err.getvalue()
    assert json.loads(buf_out.getvalue())["loss"]["id"] == vhh.VHH_LOSS_ID

    out_batch = tmp_path / "vhh_batch_not_created"
    buf_out, buf_err = io.StringIO(), io.StringIO()
    code = vhh.main(["check", "--operation", "batch", "--seeds", "0,1", "--weights", str(fake_w), "--output", str(out_batch)], stdout=buf_out, stderr=buf_err)
    assert code == 0, buf_err.getvalue()
    assert not out_batch.exists()
    doc = json.loads(buf_out.getvalue())
    assert doc["request_status"] == "DONE"
    assert len(doc["payload"]["batch_preview"]["backend_plan"]["tasks"]) == 2


def test_binder_preset_all_implementations_and_cli_check(tmp_path: Path) -> None:
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    cfg = binder.build_binder_config(weights_path=fake_w)
    assert cfg["problem"]["design_vars"] == {"binder": 80}
    assert cfg["problem"]["init_mode"] == "random"
    assert (cfg["schedule"]["soft_iters"], cfg["schedule"]["temp_iters"], cfg["schedule"]["hard_iters"]) == (40, 40, 20)
    assert resolve_config(config=cfg, operation="run").effective["model"]["implementation"] == "balanced_cuda"
    for impl in ("native", "balanced_jax", "balanced_cuda", "fast"):
        assert resolve_config(config=cfg, overrides={"model": {"implementation": impl}}, operation="run").effective["model"]["implementation"] == impl

    r_toml = resolve_config(config_path=REPO_ROOT / "examples/binder/hel_binder.toml", overrides={"model": {"weights_path": str(fake_w)}}, operation="run")
    assert r_toml.effective["loss"]["id"] == binder.BINDER_LOSS_ID

    buf_out, buf_err = io.StringIO(), io.StringIO()
    code = binder.main(["show-config", "--weights", str(fake_w)], stdout=buf_out, stderr=buf_err)
    assert code == 0, buf_err.getvalue()
    assert json.loads(buf_out.getvalue())["loss"]["id"] == binder.BINDER_LOSS_ID

    out_batch = tmp_path / "binder_batch_not_created"
    buf_out, buf_err = io.StringIO(), io.StringIO()
    code = binder.main(["check", "--operation", "batch", "--seeds", "0,1", "--weights", str(fake_w), "--output", str(out_batch)], stdout=buf_out, stderr=buf_err)
    assert code == 0, buf_err.getvalue()
    assert not out_batch.exists()
    doc = json.loads(buf_out.getvalue())
    assert doc["request_status"] == "DONE"
    assert len(doc["payload"]["batch_preview"]["backend_plan"]["tasks"]) == 2


def test_pocket_preset_structure_parser_and_cli_check(tmp_path: Path) -> None:
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    preset, _ = pocket.load_preset_data()
    assert preset["preset_id"] == "ntf2_cortisol"
    assert len(preset["scaffold"]["sequence"]) == 135
    assert len(preset["scaffold"]["pocket_residues_1based"]) == 18
    assert len(preset["reference_scaffold_pairs"]) > 500

    cfg = pocket.build_pocket_config(weights_path=fake_w)
    assert cfg["problem"]["design_vars"] == {"pocket": 18}
    assert (cfg["schedule"]["soft_iters"], cfg["schedule"]["temp_iters"], cfg["schedule"]["hard_iters"]) == (40, 40, 20)
    assert resolve_config(config=cfg, operation="run").effective["model"]["implementation"] == "balanced_cuda"
    for impl in ("native", "balanced_jax", "balanced_cuda", "fast"):
        assert resolve_config(config=cfg, overrides={"model": {"implementation": impl}}, operation="run").effective["model"]["implementation"] == impl

    r_toml = resolve_config(config_path=REPO_ROOT / "examples/pocket/ntf2_cortisol.toml", overrides={"model": {"weights_path": str(fake_w)}}, operation="run")
    assert r_toml.effective["loss"]["id"] == pocket.POCKET_LOSS_ID

    # Synthetic multi-chain PDB reference parser test
    pdb_p = tmp_path / "mini.pdb"
    aa1to3 = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL"}
    lines = []
    atom_id = 1
    for ch, seq, x0 in (("A", "ACDEFGHIK", 0.0), ("B", "LMNPQRSTV", 6.0)):
        for r1, aa in enumerate(seq, start=1):
            x, y, z = x0, float(r1) * 1.5, 0.0
            aname = "CA" if aa == "G" else "CB"
            lines.append(f"ATOM  {atom_id:5d}  {aname:<3s} {aa1to3[aa]} {ch}{r1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C\n")
            atom_id += 1
    pdb_p.write_text("".join(lines), encoding="utf-8")
    pairs = pocket.extract_reference_scaffold_pairs(
        pdb_p, {"A": "ACDEFGHIK", "B": "LMNPQRSTV"}, excluded_residues_by_chain_1based={"A": [2, 3], "B": [4]}
    )
    assert len(pairs) > 0
    assert all(not (c == "A" and r in (2, 3)) and not (c == "B" and r == 4) for c1, r1, c2, r2, _ in pairs for c, r in ((c1, r1), (c2, r2)))
    with pytest.raises(HallucinationLabError) as exc_mis:
        pocket.extract_reference_scaffold_pairs(pdb_p, {"A": "WCDEFGHIK", "B": "LMNPQRSTV"})
    assert exc_mis.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_mis.value.diagnostic.field == "reference_structure"

    buf_out, buf_err = io.StringIO(), io.StringIO()
    code = pocket.main(["show-config", "--weights", str(fake_w)], stdout=buf_out, stderr=buf_err)
    assert code == 0, buf_err.getvalue()
    assert json.loads(buf_out.getvalue())["loss"]["id"] == pocket.POCKET_LOSS_ID

    out_batch = tmp_path / "pocket_batch_not_created"
    buf_out, buf_err = io.StringIO(), io.StringIO()
    code = pocket.main(["check", "--operation", "batch", "--seeds", "0,1", "--weights", str(fake_w), "--output", str(out_batch)], stdout=buf_out, stderr=buf_err)
    assert code == 0, buf_err.getvalue()
    assert not out_batch.exists()
    doc = json.loads(buf_out.getvalue())
    assert doc["request_status"] == "DONE"
    assert len(doc["payload"]["batch_preview"]["backend_plan"]["tasks"]) == 2


def test_pocket_reference_chain_remap_editable_filtering_and_validation(tmp_path: Path) -> None:
    """Verify preset reference remapping/filtering and strict validation of custom reference_scaffold_pairs."""
    from hallucination_lab.applications.pocket.loss import normalize_pocket_loss_params

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    # 1. Default preset keeps exact 1,102 pairs on chain A, disjoint from default 18 pocket sites
    cfg_def = pocket.build_pocket_config(weights_path=fake_w)
    _, rt_def = normalize_pocket_loss_params(**cfg_def["loss"]["params"])
    preset_data, _ = pocket.load_preset_data()
    assert rt_def["reference_scaffold_pairs"] == preset_data["reference_scaffold_pairs"]
    assert len(rt_def["reference_scaffold_pairs"]) == 1102
    assert cfg_def["loss"]["params"]["scaffold_weight"] == 0.25

    # 2. Renamed scaffold chain (protein_chain_id='X') remaps all 1,102 pairs A -> X
    cfg_x = pocket.build_pocket_config(protein_chain_id="X", weights_path=fake_w)
    assert [c["chain_id"] for c in cfg_x["problem"]["states"][0]["chains"]] == ["X", "C"]
    _, rt_x = normalize_pocket_loss_params(**cfg_x["loss"]["params"])
    assert len(rt_x["reference_scaffold_pairs"]) == 1102
    assert {c for p in rt_x["reference_scaffold_pairs"] for c in (p[0], p[2])} == {"X"}
    edit_x = set(cfg_x["loss"]["params"]["pocket_residues_1based"]["X"])
    assert all(p[1] not in edit_x and p[3] not in edit_x for p in rt_x["reference_scaffold_pairs"])
    assert resolve_config(config=cfg_x, operation="run").effective["loss"]["id"] == pocket.POCKET_LOSS_ID

    # 3. Custom editable region 1..10 filters out all 69 pairs touching editable sites [6..10] -> 1,033 fixed pairs
    edit_1_10 = list(range(1, 11))
    cfg_10 = pocket.build_pocket_config(pocket_residues_1based=edit_1_10, weights_path=fake_w)
    _, rt_10 = normalize_pocket_loss_params(**cfg_10["loss"]["params"])
    assert len(rt_10["reference_scaffold_pairs"]) == 1033
    assert all(p[1] not in set(edit_1_10) and p[3] not in set(edit_1_10) for p in rt_10["reference_scaffold_pairs"])
    bindings_10 = cfg_10["problem"]["states"][0]["design_bindings"]
    assert len(bindings_10) == 1 and bindings_10[0]["chain_id"] == "A"
    assert bindings_10[0]["residue_indices"] == list(range(0, 10))
    fixed_set_10 = set(range(1, 136)) - set(edit_1_10)
    assert all(p[1] in fixed_set_10 and p[3] in fixed_set_10 for p in rt_10["reference_scaffold_pairs"])

    # 4. Combined chain rename + custom editable region 1..10
    cfg_x10 = pocket.build_pocket_config(protein_chain_id="X", pocket_residues_1based=edit_1_10, weights_path=fake_w)
    _, rt_x10 = normalize_pocket_loss_params(**cfg_x10["loss"]["params"])
    assert len(rt_x10["reference_scaffold_pairs"]) == 1033
    assert {c for p in rt_x10["reference_scaffold_pairs"] for c in (p[0], p[2])} == {"X"}
    assert all(p[1] not in set(edit_1_10) and p[3] not in set(edit_1_10) for p in rt_x10["reference_scaffold_pairs"])

    # 5. All-editable scaffold filters preset pairs to 0 and zeros scaffold_weight cleanly
    cfg_all = pocket.build_pocket_config(pocket_residues_1based=list(range(1, 136)), weights_path=fake_w)
    _, rt_all = normalize_pocket_loss_params(**cfg_all["loss"]["params"])
    assert rt_all["reference_scaffold_pairs"] == []
    assert cfg_all["loss"]["params"]["scaffold_weight"] == 0.0

    # 6. Error pinpointing: blank chain ID, missing chain, out-of-range residue, self-pair, editable overlap, missing ref source
    with pytest.raises(HallucinationLabError) as exc_blank:
        pocket.build_pocket_config(protein_chain_id="  ", weights_path=fake_w)
    assert exc_blank.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_blank.value.diagnostic.field == "protein_chain_id"

    with pytest.raises(HallucinationLabError) as exc_miss:
        pocket.build_pocket_config(
            protein_chain_id="X",
            reference_scaffold_pairs=[["A", 1, "A", 12, 20]],
            weights_path=fake_w,
        )
    assert exc_miss.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_miss.value.diagnostic.field == "reference_scaffold_pairs[0]"

    with pytest.raises(HallucinationLabError) as exc_oob:
        pocket.build_pocket_config(
            reference_scaffold_pairs=[["A", 1, "A", 136, 20]],
            weights_path=fake_w,
        )
    assert exc_oob.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_oob.value.diagnostic.field == "reference_scaffold_pairs[0]"

    with pytest.raises(HallucinationLabError) as exc_self:
        pocket.build_pocket_config(
            reference_scaffold_pairs=[["A", 10, "A", 10, 20]],
            weights_path=fake_w,
        )
    assert exc_self.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_self.value.diagnostic.field == "reference_scaffold_pairs[0]"

    with pytest.raises(HallucinationLabError) as exc_ov:
        pocket.build_pocket_config(
            reference_scaffold_pairs=[["A", 1, "A", 20, 20]],
            weights_path=fake_w,
        )
    assert exc_ov.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ov.value.diagnostic.field == "reference_scaffold_pairs[0]"

    with pytest.raises(HallucinationLabError) as exc_noref:
        pocket.build_pocket_config(
            preset=None,
            sequence="MSGTSSEEAKEAIIAMLKEWYD",
            pocket_residues_1based=[4, 8, 12],
            ligand={"kind": "ccd", "chain_id": "C", "ccd_ids": ["HCY"]},
            use_reference_scaffold=True,
            weights_path=fake_w,
        )
    assert exc_noref.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_noref.value.diagnostic.field == "use_reference_scaffold"


def test_state_id_auto_selection_explicit_and_blank_validation(tmp_path: Path) -> None:
    """Built-in presets retain verified state_ids; custom inputs default to *_design; explicit honored; blank rejected."""
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    # Built-in defaults keep exact verified state_ids
    v_def = vhh.build_vhh_config(weights_path=fake_w)
    b_def = binder.build_binder_config(weights_path=fake_w)
    p_def = pocket.build_pocket_config(weights_path=fake_w)
    assert v_def["problem"]["states"][0]["state_id"] == v_def["loss"]["params"]["state_id"] == "vhh_hel"
    assert b_def["problem"]["states"][0]["state_id"] == b_def["loss"]["params"]["state_id"] == "binder_hel"
    assert p_def["problem"]["states"][0]["state_id"] == p_def["loss"]["params"]["state_id"] == "pocket_8uqf_hcy"

    # Custom inputs (preset=None) automatically select generic *_design state_ids
    v_cust = vhh.build_vhh_config(
        preset=None,
        weights_path=fake_w,
        target_sequence="KVFGRCELAAAMKRHGLDNY",
        vhh_sequence="DVQLVESGGGSVQAGGSLRLSCAASGSTDSIEYMTWFRQAPGKAREGVAALYTHTGNTYYTDSVKGRFTISQDKAKNMAY",
        cdr_spans_1based={"CDR3": [65, 72]},
    )
    assert v_cust["problem"]["states"][0]["state_id"] == v_cust["loss"]["params"]["state_id"] == "vhh_design"

    b_cust = binder.build_binder_config(
        preset=None,
        weights_path=fake_w,
        target_sequence="KVFGRCELAAAMKRHGLDNY",
        binder_length=20,
    )
    assert b_cust["problem"]["states"][0]["state_id"] == b_cust["loss"]["params"]["state_id"] == "binder_design"

    p_cust = pocket.build_pocket_config(
        preset=None,
        weights_path=fake_w,
        sequence="MSGTSSEEAKEAIIAMLKEWYD",
        pocket_residues_1based=[4, 8, 12],
        ligand={"kind": "ccd", "chain_id": "C", "ccd_ids": ["HCY"]},
    )
    assert p_cust["problem"]["states"][0]["state_id"] == p_cust["loss"]["params"]["state_id"] == "pocket_design"

    # Swapping target/ligand on top of preset also avoids misleading preset state_ids
    v_swap = vhh.build_vhh_config(target_sequence="KVFGRCELAAAMKRHGLDNY", weights_path=fake_w)
    assert v_swap["problem"]["states"][0]["state_id"] == v_swap["loss"]["params"]["state_id"] == "vhh_design"
    b_swap = binder.build_binder_config(target_sequence="KVFGRCELAAAMKRHGLDNY", weights_path=fake_w)
    assert b_swap["problem"]["states"][0]["state_id"] == b_swap["loss"]["params"]["state_id"] == "binder_design"
    p_swap = pocket.build_pocket_config(ligand={"kind": "smiles", "chain_id": "C", "smiles": "CCO"}, weights_path=fake_w)
    assert p_swap["problem"]["states"][0]["state_id"] == p_swap["loss"]["params"]["state_id"] == "pocket_design"

    # Explicit state_id is honored for both preset and custom configs
    v_exp = vhh.build_vhh_config(state_id="custom_vhh_s1", weights_path=fake_w)
    b_exp = binder.build_binder_config(preset=None, target_sequence="KVFGRCELAAAMKRHGLDNY", binder_length=20, state_id="custom_binder_s1", weights_path=fake_w)
    p_exp = pocket.build_pocket_config(state_id="custom_pocket_s1", weights_path=fake_w)
    assert v_exp["problem"]["states"][0]["state_id"] == v_exp["loss"]["params"]["state_id"] == "custom_vhh_s1"
    assert b_exp["problem"]["states"][0]["state_id"] == b_exp["loss"]["params"]["state_id"] == "custom_binder_s1"
    assert p_exp["problem"]["states"][0]["state_id"] == p_exp["loss"]["params"]["state_id"] == "custom_pocket_s1"

    # Blank/whitespace explicit state_id rejected with CONFIG on field='state_id'
    for fn in (vhh.build_vhh_config, binder.build_binder_config, pocket.build_pocket_config):
        for bad in ("", "   "):
            with pytest.raises(HallucinationLabError) as exc:
                fn(state_id=bad, weights_path=fake_w)
            assert exc.value.diagnostic.code == ErrorCode.CONFIG
            assert exc.value.diagnostic.field == "state_id"


def test_init_mode_and_problem_overrides_across_all_three_apps(tmp_path: Path) -> None:
    """Verify wt_noisy + problem overrides map cleanly to core explicit/sequence, respect explicit init_mode, and catch conflicts."""
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    iv_file = tmp_path / "init_vars.json"
    iv_file.write_text("{}", encoding="utf-8")

    # (name, builder, var_id, var_len, extra_kwargs)
    bind_seq = "MKTAYIAKQRQISFVKSHFSRQ"
    cases = (
        ("vhh", vhh.build_vhh_config, "vhh_cdr", 36, {}),
        ("binder", binder.build_binder_config, "binder", len(bind_seq), {"binder_sequence": bind_seq}),
        ("pocket", pocket.build_pocket_config, "pocket", 18, {}),
    )
    for name, fn, vid, vlen, extra in cases:
        zero_vars = {vid: [[0.0] * 20 for _ in range(vlen)]}
        seq_str = "A" * vlen

        # 1. init_mode='wt_noisy' + overrides.problem.init_vars (no explicit init_mode) -> explicit
        cfg_iv = fn(init_mode="wt_noisy", weights_path=fake_w, overrides={"problem": {"init_vars": zero_vars}}, **extra)
        r_iv = resolve_config(config=cfg_iv, operation="run")
        assert r_iv.effective["problem"]["init_mode"] == "explicit", name
        assert r_iv.effective["problem"]["init_vars"][vid][0][0] == 0.0

        # 2. init_mode='wt_noisy' + overrides.problem.init_vars_path (no explicit init_mode) -> explicit
        cfg_ivp = fn(init_mode="wt_noisy", weights_path=fake_w, overrides={"problem": {"init_vars_path": str(iv_file)}}, **extra)
        r_ivp = resolve_config(config=cfg_ivp, operation="run")
        assert r_ivp.effective["problem"]["init_mode"] == "explicit", name
        assert r_ivp.effective["problem"]["init_vars"] is None
        assert r_ivp.effective["problem"]["init_vars_path"] == str(iv_file)

        # 3. init_mode='wt_noisy' + overrides.problem.init_sequences (no explicit init_mode) -> sequence
        cfg_seq = fn(init_mode="wt_noisy", weights_path=fake_w, overrides={"problem": {"init_sequences": {vid: seq_str}}}, **extra)
        r_seq = resolve_config(config=cfg_seq, operation="run")
        assert r_seq.effective["problem"]["init_mode"] == "sequence", name
        assert r_seq.effective["problem"]["init_sequences"] == {vid: seq_str}

        # 4. Explicit overrides.problem.init_mode takes precedence over builder init_mode='wt_noisy'
        cfg_rand = fn(init_mode="wt_noisy", weights_path=fake_w, overrides={"problem": {"init_mode": "random"}}, **extra)
        r_rand = resolve_config(config=cfg_rand, operation="run")
        assert r_rand.effective["problem"]["init_mode"] == "random", name
        assert r_rand.effective["problem"]["init_vars"] is None

        cfg_seq_m = fn(init_mode="wt_noisy", weights_path=fake_w, overrides={"problem": {"init_mode": "sequence"}}, **extra)
        r_seq_m = resolve_config(config=cfg_seq_m, operation="run")
        assert r_seq_m.effective["problem"]["init_mode"] == "sequence", name
        assert r_seq_m.effective["problem"]["init_vars"] is None

        # 5. Conflicting overrides rejected with exact field pinpointing
        with pytest.raises(HallucinationLabError) as exc_both:
            fn(init_mode="wt_noisy", weights_path=fake_w, overrides={"problem": {"init_vars": zero_vars, "init_vars_path": str(iv_file)}}, **extra)
        assert exc_both.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_both.value.diagnostic.field == "problem.init_vars"

        for bad_prob in (
            {"init_vars": zero_vars, "init_sequences": {vid: seq_str}},
            {"init_mode": "sequence", "init_vars": zero_vars},
            {"init_mode": "explicit", "init_sequences": {vid: seq_str}},
            {"init_mode": "random", "init_vars": zero_vars},
        ):
            with pytest.raises(HallucinationLabError) as exc_conf:
                fn(init_mode="wt_noisy", weights_path=fake_w, overrides={"problem": bad_prob}, **extra)
            assert exc_conf.value.diagnostic.code == ErrorCode.CONFIG
            assert exc_conf.value.diagnostic.field == "problem.init_mode"

        # 6. Explicit invalid core init_mode='wt_noisy' in overrides still rejected by resolve_config
        cfg_bad_m = fn(init_mode="wt_noisy", weights_path=fake_w, overrides={"problem": {"init_mode": "wt_noisy"}}, **extra)
        with pytest.raises(HallucinationLabError) as exc_core:
            resolve_config(config=cfg_bad_m, operation="run")
        assert exc_core.value.diagnostic.code == ErrorCode.CONFIG

    # Static empty AF3 distogram window checks in Pocket loss/config
    for clash_c, cont_c in ((2.35, 2.40), (22.0, 25.0)):
        with pytest.raises(HallucinationLabError) as exc_win:
            pocket.build_pocket_config(clash_cutoff_A=clash_c, contact_cutoff_A=cont_c, weights_path=fake_w)
        assert exc_win.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_win.value.diagnostic.field == "contact_cutoff_A"


# =============================================================================
# 3. Default-Precision End-to-End CPU Engine Tests (Mock Adapter + AF3 Featurizer)
# =============================================================================

def test_vhh_end_to_end_partial_cdr_multichain_target_fixed_framework_and_cli(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    tgt_a = "KVFGRCELAAAMKRHGLDNY"
    tgt_c = "RGYSLGNWVCAAKFES"
    vhh_seq = "DVQLVESGGGSVQAGGSLRLSCAASGSTDSIEYMTWFRQAPGKAREGVAALYTHTGNTYYTDSVKGRFTISQDKAKNMAY"
    cdr_spans = {"CDR1": [26, 33], "CDR2": [51, 58], "CDR3": [65, 72]}

    cfg = vhh.build_vhh_config(
        preset=None,
        weights_path=fake_w,
        target_chains=[{"chain_id": "A", "sequence": tgt_a}, {"chain_id": "C", "sequence": tgt_c}],
        hotspot_residues_1based={"A": [3, 10], "C": [4, 8]},
        vhh_sequence=vhh_seq,
        vhh_chain_id="B",
        cdr_spans_1based=cdr_spans,
        editable_cdrs=["CDR3"],
        init_mode="wt_noisy",
        schedule={"kind": "colabdesign_3stage", "soft_iters": 1, "temp_iters": 1, "hard_iters": 1, "recycle_count": 0, "recycle_grad_mode": "last_only", "learning_rate": 0.2},
        eval_recycle_count=0,
        precision={"tier": "native", "param_dtype": "float32", "model_compute_dtype": "float32", "model_weights_storage_dtype": "float32", "output_dtype": "float32", "loss_dtype": "float32", "matmul_precision": "highest", "flash_attention_implementation": "xla", "use_glu_kernel": False},
        model={"implementation": "native", "num_msa": 2, "msa_sampling": "fixed"},
    )
    assert cfg["problem"]["design_vars"] == {"vhh_cdr": 8}

    adapter = _make_toy_adapter(num_msa=2)
    sc = receipt_to_dict(vhh.score(config=cfg, wt=True, adapter=adapter))
    assert sc["request_status"] == "DONE"
    assert np.isfinite(float(sc["payload"]["eval_score"]))

    out_dir = tmp_path / "vhh_run"
    rc = receipt_to_dict(vhh.run(output_dir=out_dir, config=cfg, adapter=adapter))
    assert rc["request_status"] == "DONE"
    assert rc["run_status"] == "COMPLETED"

    exp_dir = tmp_path / "vhh_export"
    exp = receipt_to_dict(vhh.export(run_dir=out_dir, output_dir=exp_dir, format="json"))
    assert exp["request_status"] == "DONE"
    summary = json.loads((exp_dir / "summary.json").read_text())

    for role in ("final", "best"):
        c_seqs = summary[role]["candidate_eval"]["candidate"]["state_chain_seqs"]["vhh_design"]
        assert c_seqs["A"] == tgt_a
        assert c_seqs["C"] == tgt_c
        out_vhh = c_seqs["B"]
        assert len(out_vhh) == len(vhh_seq)
        cdr3_idx0 = set(range(64, 72))
        for i in range(len(vhh_seq)):
            if i not in cdr3_idx0:
                assert out_vhh[i] == vhh_seq[i], f"Fixed VHH pos {i+1} mutated in {role}!"

    buf_out, buf_err = io.StringIO(), io.StringIO()
    code = vhh.main(["check", "--operation", "run", "--weights", str(fake_w), "--implementation", "balanced_cuda"], stdout=buf_out, stderr=buf_err)
    assert code == 0, buf_err.getvalue()
    doc = json.loads(buf_out.getvalue())
    assert doc["request_status"] == "DONE"
    assert doc["payload"]["ok"] is True


def test_binder_end_to_end_denovo_full_partial_and_multichain_target(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    tgt_a = "KVFGRCELAAAMKRHGLD"
    tgt_c = "NYRGYSLGNWVCAAKFES"
    bind_seq = "MKTAYIAKQRQISFVKSHFSRQ"
    short_sched = {"kind": "colabdesign_3stage", "soft_iters": 1, "temp_iters": 1, "hard_iters": 1, "recycle_count": 0, "recycle_grad_mode": "last_only", "learning_rate": 0.2}
    fp32_prec = {"tier": "native", "param_dtype": "float32", "model_compute_dtype": "float32", "model_weights_storage_dtype": "float32", "output_dtype": "float32", "loss_dtype": "float32", "matmul_precision": "highest", "flash_attention_implementation": "xla", "use_glu_kernel": False}
    model_native = {"implementation": "native", "num_msa": 2, "msa_sampling": "fixed"}
    adapter = _make_toy_adapter(num_msa=2)

    cfg_dn = binder.build_binder_config(
        preset=None, weights_path=fake_w,
        target_chains=[{"chain_id": "A", "sequence": tgt_a}, {"chain_id": "C", "sequence": tgt_c}],
        hotspot_residues_1based=None,
        binder_length=12, schedule=short_sched, eval_recycle_count=0, precision=fp32_prec, model=model_native,
    )
    with pytest.raises(HallucinationLabError) as exc_wt:
        binder.score(config=cfg_dn, wt=True, adapter=adapter)
    assert exc_wt.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_wt.value.diagnostic.field == "problem.design_vars.binder"

    rc_dn = receipt_to_dict(binder.run(output_dir=tmp_path / "bind_dn", config=cfg_dn, adapter=adapter))
    assert rc_dn["run_status"] == "COMPLETED"
    binder.export(run_dir=tmp_path / "bind_dn", output_dir=tmp_path / "bind_dn_exp", format="json")
    s_dn = json.loads((tmp_path / "bind_dn_exp/summary.json").read_text())
    assert s_dn["final"]["candidate_eval"]["candidate"]["state_chain_seqs"]["binder_design"]["A"] == tgt_a
    assert s_dn["final"]["candidate_eval"]["candidate"]["state_chain_seqs"]["binder_design"]["C"] == tgt_c
    assert len(s_dn["final"]["candidate_eval"]["candidate"]["state_chain_seqs"]["binder_design"]["B"]) == 12

    cfg_full = binder.build_binder_config(
        preset=None, weights_path=fake_w,
        target_chains=[{"chain_id": "A", "sequence": tgt_a}],
        hotspot_residues_1based={"A": [3, 6]},
        binder_sequence=bind_seq,
        schedule=short_sched, eval_recycle_count=0, precision=fp32_prec, model=model_native,
    )
    assert cfg_full["problem"]["design_vars"] == {"binder": len(bind_seq)}
    rc_full = receipt_to_dict(binder.run(output_dir=tmp_path / "bind_full", config=cfg_full, adapter=adapter))
    assert rc_full["run_status"] == "COMPLETED"

    edit_local = [4, 5, 11, 12, 18]
    cfg_loc = binder.build_binder_config(
        preset=None, weights_path=fake_w,
        target_chains=[{"chain_id": "A", "sequence": tgt_a}, {"chain_id": "C", "sequence": tgt_c}],
        hotspot_residues_1based={"A": [3, 6], "C": [4, 9]},
        binder_sequence=bind_seq, editable_residues_1based=edit_local,
        schedule=short_sched, eval_recycle_count=0, precision=fp32_prec, model=model_native,
    )
    sc_wt = receipt_to_dict(binder.score(config=cfg_loc, wt=True, adapter=adapter))
    assert sc_wt["request_status"] == "DONE"
    rc_loc = receipt_to_dict(binder.run(output_dir=tmp_path / "bind_loc", config=cfg_loc, adapter=adapter))
    assert rc_loc["run_status"] == "COMPLETED"
    binder.export(run_dir=tmp_path / "bind_loc", output_dir=tmp_path / "bind_loc_exp", format="json")
    s_loc = json.loads((tmp_path / "bind_loc_exp/summary.json").read_text())
    for role in ("final", "best"):
        seqs = s_loc[role]["candidate_eval"]["candidate"]["state_chain_seqs"]["binder_design"]
        assert seqs["A"] == tgt_a and seqs["C"] == tgt_c
        for idx0, ch in enumerate(bind_seq):
            if (idx0 + 1) not in edit_local:
                assert seqs["B"][idx0] == ch


def test_pocket_end_to_end_noref_multiligand_multichain_and_batch(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    seq_a = "MSGTSSEEAKEAIIAMLKEWYD"
    seq_b = "AMNEGDMEKLRSLVDPDASFVD"
    short_sched = {"kind": "colabdesign_3stage", "soft_iters": 1, "temp_iters": 1, "hard_iters": 1, "recycle_count": 0, "recycle_grad_mode": "last_only", "learning_rate": 0.2}
    fp32_prec = {"tier": "native", "param_dtype": "float32", "model_compute_dtype": "float32", "model_weights_storage_dtype": "float32", "output_dtype": "float32", "loss_dtype": "float32", "matmul_precision": "highest", "flash_attention_implementation": "xla", "use_glu_kernel": False}
    model_native = {"implementation": "native", "num_msa": 2, "msa_sampling": "fixed"}

    seen_tokens: list[int] = []
    adapter = _make_toy_adapter(num_msa=2, on_forward=lambda _c, f, _a: seen_tokens.append(int(f.num_tokens)))

    cfg = pocket.build_pocket_config(
        preset=None,
        weights_path=fake_w,
        protein_chains=[{"chain_id": "A", "sequence": seq_a}, {"chain_id": "B", "sequence": seq_b}],
        pocket_residues_1based={"A": [4, 8, 12], "B": [3, 9]},
        ligands=[
            {"kind": "ccd", "chain_id": "C", "ccd_ids": ["HCY"]},
            {"kind": "smiles", "chain_id": "D", "smiles": "CCO"},
        ],
        reference_structure=None,
        init_mode="wt_noisy",
        schedule=short_sched,
        eval_recycle_count=0,
        precision=fp32_prec,
        model=model_native,
    )
    assert cfg["problem"]["design_vars"] == {"pocket": 5}
    assert cfg["loss"]["params"]["scaffold_weight"] == 0.0
    assert cfg["loss"]["params"]["reference_scaffold_pairs"] == []

    sc = receipt_to_dict(pocket.score(config=cfg, wt=True, adapter=adapter))
    assert sc["request_status"] == "DONE"
    assert sc["payload"]["eval_terms"]["scaffold_preservation"] == 0.0
    assert seen_tokens[-1] == 22 + 22 + 26 + 3

    out_dir = tmp_path / "pk_run"
    rc = receipt_to_dict(pocket.run(output_dir=out_dir, config=cfg, adapter=adapter))
    assert rc["run_status"] == "COMPLETED"
    pocket.export(run_dir=out_dir, output_dir=tmp_path / "pk_exp", format="json")
    s = json.loads((tmp_path / "pk_exp/summary.json").read_text())
    for role in ("final", "best"):
        seqs = s[role]["candidate_eval"]["candidate"]["state_chain_seqs"]["pocket_design"]
        for i, ch in enumerate(seq_a):
            if (i + 1) not in (4, 8, 12):
                assert seqs["A"][i] == ch
        for i, ch in enumerate(seq_b):
            if (i + 1) not in (3, 9):
                assert seqs["B"][i] == ch

    bat_dir = tmp_path / "pk_batch"
    brc = receipt_to_dict(pocket.batch(output_dir=bat_dir, config=cfg, seeds=[1, 2], adapter=adapter))
    assert brc["request_status"] == "DONE"
    assert brc["payload"]["batch_status"] == "COMPLETED"
    assert len(brc["payload"]["tasks"]) == 2

    # Preset scaffold with renamed chain 'X' and custom editable region 1..10: verify loss runs & fixed mask invariant
    cfg_x10 = pocket.build_pocket_config(
        protein_chain_id="X",
        pocket_residues_1based=list(range(1, 11)),
        weights_path=fake_w,
        init_mode="wt_noisy",
        schedule=short_sched,
        eval_recycle_count=0,
        precision=fp32_prec,
        model=model_native,
    )
    sc_x10 = receipt_to_dict(pocket.score(config=cfg_x10, wt=True, adapter=adapter))
    assert sc_x10["request_status"] == "DONE"
    assert float(sc_x10["payload"]["eval_terms"]["scaffold_preservation"]) > 0.0
    x10_dir = tmp_path / "pk_x10_run"
    rc_x10 = receipt_to_dict(pocket.run(output_dir=x10_dir, config=cfg_x10, adapter=adapter))
    assert rc_x10["run_status"] == "COMPLETED"
    pocket.export(run_dir=x10_dir, output_dir=tmp_path / "pk_x10_exp", format="json")
    s_x10 = json.loads((tmp_path / "pk_x10_exp/summary.json").read_text())
    wt_ntf2 = pocket.load_preset_data()[0]["scaffold"]["sequence"]
    for role in ("final", "best"):
        seq_x = s_x10[role]["candidate_eval"]["candidate"]["state_chain_seqs"]["pocket_8uqf_hcy"]["X"]
        assert len(seq_x) == len(wt_ntf2)
        assert seq_x[10:] == wt_ntf2[10:], f"Fixed scaffold residues 11..135 mutated in {role}!"


# =============================================================================
# PR4 final close-out regressions: custom chain fields & custom loss ID merge
# =============================================================================


def test_custom_protein_chains_preserve_engine_fields_and_core_validation(tmp_path: Path) -> None:
    """Verify target_chains / protein_chains preserve engine fields, reject non-protein kind, and inherit core validation."""
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    msa_file = tmp_path / "target.a3m"
    msa_file.write_text(">q\nACGT\n>h1\nMNGK\n", encoding="utf-8")

    cases = (
        ("vhh", vhh.build_vhh_config, "target_chains", {}),
        ("binder", binder.build_binder_config, "target_chains", {}),
        ("pocket", pocket.build_pocket_config, "protein_chains", {"pocket_residues_1based": {"A": [2]}}),
    )

    for app_name, fn, arg_name, extra in cases:
        # 1. Same-entity copies [1, 2] + homolog_site_mask + engine fields match direct engine control
        raw_twins = [
            {
                "chain_id": "A",
                "kind": "protein",
                "sequence": "ACGT",
                "length": 4,
                "business_entity_id": "copygrp",
                "copy_index": 1,
                "homolog_site_mask": [True, False, True, False],
                "unpaired_msa": ">q\nACGT\n>h1\nMNGK\n",
                "fixed_residues": {"0": "A"},
                "ptms": [],
            },
            {
                "chain_id": "X",
                "sequence": "ACGT",  # omitted kind -> protein (never guessed as DNA from letters)
                "business_entity_id": "copygrp",
                "copy_index": 2,
                "homolog_site_mask": [False, True, False, True],
                "unpaired_msa_path": msa_file,
            },
        ]
        cfg = fn(weights_path=fake_w, **{arg_name: raw_twins}, **extra)
        eff_chains = resolve_config(config=cfg, operation="run").effective["problem"]["states"][0]["chains"]

        control_cfg = copy.deepcopy(cfg)
        control_cfg["problem"]["states"][0]["chains"][0] = {
            **raw_twins[0],
            "paired_msa": "",
        }
        control_cfg["problem"]["states"][0]["chains"][1] = {
            **raw_twins[1],
            "kind": "protein",
            "unpaired_msa_path": str(msa_file),
            "paired_msa": "",
        }
        ctrl_chains = resolve_config(config=control_cfg, operation="run").effective["problem"]["states"][0]["chains"]

        def _summary(chains):
            return [
                (
                    c["chain_id"],
                    c["kind"],
                    c["business_entity_id"],
                    c["copy_index"],
                    c["homolog_site_mask"],
                    c["length"],
                    c["fixed_residues"],
                    c["ptms"],
                    c["unpaired_msa_path"],
                )
                for c in chains[:2]
            ]

        assert _summary(eff_chains) == _summary(ctrl_chains), app_name
        assert [(c["chain_id"], c["copy_index"]) for c in eff_chains[:2]] == [("A", 1), ("X", 2)], app_name
        assert eff_chains[0]["homolog_site_mask"] == (True, False, True, False), app_name
        assert eff_chains[1]["homolog_site_mask"] == (False, True, False, True), app_name
        assert eff_chains[1]["unpaired_msa_path"] == str(msa_file), app_name

        # 2. Explicit non-protein kind rejected at builder with ErrorCode.CONFIG
        for bad_kind in ("dna", "rna", "ligand", None, 123):
            with pytest.raises(HallucinationLabError) as exc_kind:
                fn(
                    weights_path=fake_w,
                    **{arg_name: [{"chain_id": "A", "sequence": "ACGT", "kind": bad_kind}]},
                    **extra,
                )
            assert exc_kind.value.diagnostic.code == ErrorCode.CONFIG, (app_name, bad_kind)
            assert exc_kind.value.diagnostic.field == f"{arg_name}[0].kind", (app_name, bad_kind)

        # 3. Non-empty ptms preserved and rejected by inherited core validation (matching engine control)
        cfg_ptm = fn(
            weights_path=fake_w,
            **{arg_name: [{"chain_id": "A", "kind": "protein", "sequence": "ACGT", "ptms": [{"xyz": 1}]}]},
            **extra,
        )
        with pytest.raises(HallucinationLabError) as exc_ptm:
            resolve_config(config=cfg_ptm, operation="run")
        assert exc_ptm.value.diagnostic.code == ErrorCode.CONFIG, app_name
        assert "PTMs" in exc_ptm.value.diagnostic.message, app_name

        # 4. Invalid core fields (bad copy_index, bad homolog_site_mask length, unknown key) inherit core rejection
        for bad_extra in (
            {"copy_index": 0},
            {"homolog_site_mask": [True, False]},
            {"length": 99},
            {"unknown_chain_field": 1},
        ):
            cfg_bad = fn(
                weights_path=fake_w,
                **{arg_name: [{"chain_id": "A", "sequence": "ACGT", **bad_extra}]},
                **extra,
            )
            with pytest.raises(HallucinationLabError) as exc_bad:
                resolve_config(config=cfg_bad, operation="run")
            assert exc_bad.value.diagnostic.code == ErrorCode.CONFIG, (app_name, bad_extra)

    # 5. Built-in presets remain unchanged
    vhh_preset, _ = vhh.load_preset_data()
    eff_vhh = resolve_config(config=vhh.build_vhh_config(weights_path=fake_w), operation="run").effective
    assert eff_vhh["problem"]["states"][0]["chains"][0]["business_entity_id"] == vhh_preset["target"]["business_entity_id"]
    assert eff_vhh["problem"]["states"][0]["chains"][0]["copy_index"] == 1
    assert eff_vhh["problem"]["states"][0]["chains"][0]["homolog_site_mask"] is None

    binder_preset, _ = binder.load_preset_data()
    eff_binder = resolve_config(config=binder.build_binder_config(weights_path=fake_w), operation="run").effective
    assert eff_binder["problem"]["states"][0]["chains"][0]["business_entity_id"] == binder_preset["target"]["business_entity_id"]
    assert eff_binder["problem"]["states"][0]["chains"][0]["copy_index"] == 1
    assert eff_binder["problem"]["states"][0]["chains"][0]["homolog_site_mask"] is None

    pocket_preset, _ = pocket.load_preset_data()
    eff_pocket = resolve_config(config=pocket.build_pocket_config(weights_path=fake_w), operation="run").effective
    assert eff_pocket["problem"]["states"][0]["chains"][0]["business_entity_id"] == pocket_preset["scaffold"]["business_entity_id"]
    assert eff_pocket["problem"]["states"][0]["chains"][0]["copy_index"] == 1
    assert eff_pocket["problem"]["states"][0]["chains"][0]["homolog_site_mask"] is None


def test_apply_overrides_safely_preserves_reasserted_custom_loss_id_across_three_apps(tmp_path: Path) -> None:
    """Re-asserting the same custom loss.id in overrides must deep-merge without resetting version/params/scope."""
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    custom_loss = {
        "id": "custom.loss",
        "version": "2.0.0",
        "direction": "maximize",
        "comparability_scope": "custom_v2",
        "params": {"a": 1.5, "b": 0.5},
    }
    cases = (
        ("vhh", vhh.build_vhh_config, vhh.VHH_LOSS_ID),
        ("binder", binder.build_binder_config, binder.BINDER_LOSS_ID),
        ("pocket", pocket.build_pocket_config, pocket.POCKET_LOSS_ID),
    )
    for app_name, fn, default_loss_id in cases:
        cfg_param_only = fn(weights_path=fake_w, loss=custom_loss, overrides={"loss.params.b": 2.0})
        cfg_same_id = fn(
            weights_path=fake_w,
            loss=custom_loss,
            overrides={"loss.id": "custom.loss", "loss.params.b": 2.0},
        )
        eff_param_only = resolve_config(config=cfg_param_only, operation="run").effective["loss"]
        eff_same_id = resolve_config(config=cfg_same_id, operation="run").effective["loss"]
        assert eff_same_id == eff_param_only, app_name
        assert eff_same_id["version"] == "2.0.0", app_name
        assert eff_same_id["direction"] == "maximize", app_name
        assert eff_same_id["comparability_scope"] == "custom_v2", app_name
        assert dict(eff_same_id["params"]) == {"a": 1.5, "b": 2.0}, app_name

        # Switching to a different loss.id still resets prior custom params/version/scope cleanly
        cfg_switched = fn(
            weights_path=fake_w,
            loss=custom_loss,
            overrides={"loss.id": "custom.other", "loss.params.c": 3.0},
        )
        eff_switched = resolve_config(config=cfg_switched, operation="run").effective["loss"]
        assert eff_switched["id"] == "custom.other", app_name
        assert eff_switched["version"] == "1.0.0", app_name
        assert eff_switched["direction"] == "minimize", app_name
        assert eff_switched["comparability_scope"] is None, app_name
        assert dict(eff_switched["params"]) == {"c": 3.0}, app_name

        # Re-asserting default app loss ID preserves default params/scope; switching away resets them
        cfg_app_default = fn(weights_path=fake_w)
        cfg_app_reassert = fn(weights_path=fake_w, overrides={"loss.id": default_loss_id})
        assert cfg_app_reassert["loss"] == cfg_app_default["loss"], app_name

        cfg_app_switch = fn(weights_path=fake_w, overrides={"loss.id": "custom.alt", "loss.params.x": 9.0})
        eff_app_switch = resolve_config(config=cfg_app_switch, operation="run").effective["loss"]
        assert eff_app_switch["id"] == "custom.alt", app_name
        assert eff_app_switch["comparability_scope"] is None, app_name
        assert dict(eff_app_switch["params"]) == {"x": 9.0}, app_name
