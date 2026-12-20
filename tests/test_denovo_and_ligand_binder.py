"""Unit, config/validation, CLI, and CPU engine integration tests for De novo and Ligand Binder Design.

Pure config/validation/CLI tests run without JAX or AF3.
AF3 preflight and end-to-end CPU engine tests (fixed residues, local helix bias, multi-ligand copies,
shared pockets, C2 symmetry, Final/Best integrity, score, batch, and resume) use a
differentiable toy adapter and skip cleanly when JAX or AF3 is absent.
Isolated FP64 math/gradient verification lives in ``tests/test_design_applications_fp64.py``.
"""

from __future__ import annotations

import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from typing import Any

import numpy as np
import pytest

import hallucination_lab
from hallucination_lab.applications import denovo, ligand_binder
from hallucination_lab.config import resolve_config
from hallucination_lab.contracts import (
    DiffDeclaration,
    DistogramOutput,
    ErrorCode,
    ExtensionBindings,
    HallucinationLabError,
    LossMetadata,
    LossOutput,
    PrecisionPolicy,
    StateForwardOutput,
    receipt_to_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_EAGER = ("jax", "jaxlib", "numpy", "alphafold3", "rdkit")

_MINI_USER_CCD_MMCIF = """data_MYL
_chem_comp.id MYL
_chem_comp.name 'Mini Test Ligand'
_chem_comp.type non-polymer
_chem_comp.formula 'C2 O1'
_chem_comp.formula_weight 40.02
_chem_comp.mon_nstd_flag .
_chem_comp.mon_nstd_parent_comp_id ?
_chem_comp.pdbx_synonyms ?
_chem_comp.pdbx_formal_charge 0
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.alt_atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_align
_chem_comp_atom.pdbx_aromatic_flag
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
_chem_comp_atom.pdbx_component_atom_id
_chem_comp_atom.pdbx_component_comp_id
_chem_comp_atom.pdbx_ordinal
MYL C1 C1 C 0 1 N N N 0.000 0.000 0.000 0.000 0.000 0.000 C1 MYL 1
MYL C2 C2 C 0 1 N N N 1.500 0.000 0.000 1.500 0.000 0.000 C2 MYL 2
MYL O1 O1 O 0 1 N N N 2.200 1.100 0.000 2.200 1.100 0.000 O1 MYL 3
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
_chem_comp_bond.pdbx_stereo_config
_chem_comp_bond.pdbx_ordinal
MYL C1 C2 SING N N 1
MYL C2 O1 DOUB N N 2
"""


def _strip_none(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none(v) for v in obj]
    return obj


def _make_toy_adapter(*, num_msa: int = 2, seed: int = 61, on_forward: Any = None):
    """Differentiable toy AF3AdapterProtocol for CPU end-to-end engine tests."""
    import jax
    import jax.numpy as jnp

    class _ToyAdapter:
        adapter_digest = "toy_denovo_ligand_binder_cpu_adapter_v1"
        model_digest = "toy_denovo_ligand_binder_cpu_adapter_v1"
        weights_digest = "toy_denovo_ligand_binder_no_af3_weights"

        def __init__(self) -> None:
            self.precision_policy = PrecisionPolicy.fp32_verification()
            self.num_msa = num_msa
            self.msa_sampling = "fixed"
            self.remat_pairformer = False
            self.remat_recycle = False
            rng = np.random.default_rng(seed)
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
                on_forward(self._calls, feats_s, atom_map_s, identity_s)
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
                weights_digest="toy_denovo_ligand_binder_no_af3_weights",
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                finite_ok=True,
                diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )

    return _ToyAdapter()


# =============================================================================
# 1. Lazy import boundary, packaged presets, and default TOML parity (No JAX)
# =============================================================================


def test_denovo_and_ligand_binder_lazy_import_boundary_and_default_toml_parity(tmp_path: Path) -> None:
    pkg_parent = str(Path(hallucination_lab.__file__).resolve().parents[1])
    probe = f"""
import io, json, sys
from hallucination_lab.applications import denovo, ligand_binder

cfg_d = denovo.build_denovo_config()
cfg_l = ligand_binder.build_ligand_binder_config()
assert cfg_d["loss"]["id"] == denovo.DENOVO_LOSS_ID
assert cfg_l["loss"]["id"] == ligand_binder.LIGAND_BINDER_LOSS_ID

for app_mod in (denovo, ligand_binder):
    buf = io.StringIO()
    rc = app_mod.main(["show-config"], stdout=buf, stderr=io.StringIO())
    assert rc == 0
    assert json.loads(buf.getvalue())["version"] == 1

leaked = [m for m in {FORBIDDEN_EAGER!r} if m in sys.modules]
assert not leaked, f"Eager heavy imports detected: {{leaked}}"
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if "site-packages" not in pkg_parent:
        env["PYTHONPATH"] = pkg_parent
    proc = subprocess.run([sys.executable, "-B", "-c", probe], env=env, capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # Default TOML <-> builder parity and static resolve_config
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    for toml_rel, cfg, expected_loss in (
        ("examples/denovo/monomer_100.toml", denovo.build_denovo_config(), denovo.DENOVO_LOSS_ID),
        ("examples/ligand_binder/caffeine_binder_100.toml", ligand_binder.build_ligand_binder_config(), ligand_binder.LIGAND_BINDER_LOSS_ID),
    ):
        toml_p = REPO_ROOT / toml_rel
        parsed = tomllib.loads(toml_p.read_text(encoding="utf-8"))
        assert parsed == _strip_none(cfg), f"TOML mismatch for {toml_rel}"
        res = resolve_config(config_path=toml_p, overrides={"model": {"weights_path": str(fake_w)}}, operation="run")
        assert res.effective["loss"]["id"] == expected_loss
        assert res.effective["optimizer"]["id"] == "hallucination_lab.adam"
        assert res.effective["optimizer"]["params"]["learning_rate"] == 0.1
        assert res.effective["schedule"]["soft_iters"] == 40
        assert res.effective["schedule"]["temp_iters"] == 40
        assert res.effective["schedule"]["hard_iters"] == 20
        assert res.effective["schedule"]["recycle_count"] == 1
        assert res.effective["eval"]["recycle_count"] == 1


# =============================================================================
# 2. De novo config, fixed positions, MSA/templates, helix bias & errors
# =============================================================================


def test_denovo_config_variants_and_errors(tmp_path: Path) -> None:
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    msa_f = tmp_path / "custom.a3m"
    msa_f.write_text(">q\nACDEFGHIKLMNPQRSTVWY\n", encoding="utf-8")
    tpl_f = tmp_path / "tpl.cif"
    tpl_f.write_text("data_t\n", encoding="utf-8")

    # De novo length + fixed motif residues + local helix bias + MSA/templates
    cfg_dn = denovo.build_denovo_config(
        weights_path=fake_w,
        length=20,
        fixed_residues_1based={3: "C", 15: "W"},
        unpaired_msa_path=msa_f,
        templates=[{"mmcif_path": tpl_f, "query_indices": [0, 1], "template_indices": [0, 1]}],
        helix_bias=0.25,
        helix_bias_regions=[{"start_1based": 4, "end_1based": 14, "bias": -0.3}],
    )
    st = cfg_dn["problem"]["states"][0]
    assert st["chains"][0]["length"] == 20
    assert st["chains"][0]["fixed_residues"] == {"2": "C", "14": "W"}
    assert cfg_dn["problem"]["design_vars"]["denovo"] == 18
    assert cfg_dn["model"]["num_msa"] == 64
    assert cfg_dn["loss"]["params"]["helix_bias_regions"] == [{"chain_id": "A", "start_1based": 4, "end_1based": 14, "bias": -0.3}]

    # Sequence partial redesign via fixed_residues_1based list and editable_residues_1based
    seq20 = "ACDEFGHIKLMNPQRSTVWY"
    cfg_part = denovo.build_denovo_config(
        weights_path=fake_w,
        sequence=seq20,
        fixed_residues_1based=[1, 20],
        init_mode="wt_noisy",
    )
    assert cfg_part["problem"]["design_vars"]["denovo"] == 18
    assert cfg_part["problem"]["init_mode"] == "explicit"
    assert len(cfg_part["problem"]["init_vars"]["denovo"]) == 18

    # Field-level CONFIG errors
    bad_cases: list[tuple[dict[str, Any], str]] = [
        ({"length": 20, "sequence": seq20}, "length"),
        ({"length": 20, "fixed_residues_1based": [1, 2]}, "fixed_residues_1based"),
        ({"length": 20, "fixed_residues_1based": {21: "A"}}, "fixed_residues_1based.21"),
        ({"length": 20, "fixed_residues_1based": {5: "X"}}, "fixed_residues_1based.5"),
        ({"sequence": seq20, "fixed_residues_1based": {1: "G"}}, "fixed_residues_1based.1"),
        ({"sequence": seq20, "editable_residues_1based": [1, 2], "fixed_residues_1based": [2, 3]}, "fixed_residues_1based"),
        ({"length": 10, "fixed_residues_1based": {i: "A" for i in range(1, 11)}}, "fixed_residues_1based"),
        ({"length": 20, "helix_bias": float("nan")}, "helix_bias"),
        ({"length": 20, "helix_bias": True}, "helix_bias"),
        ({"length": 20, "helix_bias_regions": [{"start_1based": 5, "end_1based": 7, "bias": 0.5}]}, "helix_bias_regions[0].end_1based"),
        ({"length": 20, "helix_bias_regions": [{"start_1based": 15, "end_1based": 25, "bias": 0.5}]}, "loss.params.helix_bias_regions[0].end_1based"),
        ({"length": 20, "helix_bias_regions": [{"chain_id": "Z", "start_1based": 1, "end_1based": 8, "bias": 0.5}]}, "helix_bias_regions[0].chain_id"),
        ({"length": 20, "overrides": {"loss.params.bogus": 1}}, "loss.params.bogus"),
    ]
    for kw, expected_field in bad_cases:
        with pytest.raises(HallucinationLabError) as ei:
            denovo.build_denovo_config(weights_path=fake_w, **kw)
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.field == expected_field, f"For {kw}, got field={ei.value.diagnostic.field!r}, msg={ei.value.diagnostic.message}"


    # Usable-pair boundaries (default 9/10, large seqsep, diagonal, short inputs, empty helix, CLI/eval/custom)
    bad_eval = {"id": denovo.DENOVO_LOSS_ID, "params": {"chain_id": "A", "intra_seqsep": 20}}
    for kw, expected_field in (
        ({"length": 9}, "loss.params.intra_seqsep"),
        ({"sequence": "ACDEFGHIK"}, "loss.params.intra_seqsep"),
        ({"length": 20, "intra_seqsep": 20}, "loss.params.intra_seqsep"),
        ({"length": 1, "intra_seqsep": 0}, "loss.params.intra_seqsep"),
        ({"length": 3, "helix_bias": 0.2}, "loss.params"),
        ({"length": 3, "intra_contact_weight": 0.0, "intra_entropy_weight": 0.0, "helix_bias_regions": [{"bias": 0.2}]}, "loss.params"),
        ({"length": 9, "helix_bias_regions": [{"start_1based": 1, "end_1based": 6, "bias": 0.0}]}, "loss.params.intra_seqsep"),
        ({"length": 20, "overrides": {"eval.loss": bad_eval}}, "eval.loss.params.intra_seqsep"),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            denovo.build_denovo_config(weights_path=fake_w, **kw)
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.field == expected_field, (kw, ei.value.diagnostic)

    for ok_kw in (
        {"length": 10},
        {"length": 2, "intra_seqsep": 0},
        {"length": 4, "helix_bias": 0.2},
        {"length": 4, "intra_contact_weight": 0.0, "intra_entropy_weight": 0.0, "helix_bias_regions": [{"start_1based": 1, "end_1based": 4, "bias": -0.2}]},
        {"length": 9, "overrides": {"loss.params.intra_seqsep": 5}},
        {"length": 9, "loss": {"id": "examples.contact_entropy_loss", "version": "1.0.0", "params": {}, "direction": "minimize", "comparability_scope": "examples.contact_entropy_loss.v1"}},
    ):
        assert resolve_config(config=denovo.build_denovo_config(weights_path=fake_w, **ok_kw), operation="run").effective["version"] == 1

    for argv in (
        ["show-config", "--set", "loss.params.intra_seqsep=100"],
        ["check", "--weights", str(fake_w), "--set", "loss.params.intra_seqsep=100"],
        ["check", "--operation", "score", "--weights", str(fake_w), "--set", "loss.params.intra_seqsep=100"],
    ):
        out_b, err_b = io.StringIO(), io.StringIO()
        assert denovo.main(argv, stdout=out_b, stderr=err_b) != 0 and not out_b.getvalue()
        err_doc = json.loads(err_b.getvalue())
        assert err_doc["error"]["code"] == "CONFIG" and err_doc["error"]["field"] == "loss.params.intra_seqsep"

    with pytest.raises(HallucinationLabError) as ei_eval:
        denovo.check(target_operation="score", config=cfg_dn, overrides={"eval.loss": bad_eval}, inputs={"candidate": {"var_seqs": {"denovo": "A" * 18}}})
    assert ei_eval.value.diagnostic.code == ErrorCode.CONFIG and ei_eval.value.diagnostic.field == "eval.loss.params.intra_seqsep"

# =============================================================================
# 3. Ligand Binder config, multi-chain, pockets, ligands, symmetry & errors
# =============================================================================


def test_ligand_binder_config_variants_and_errors(tmp_path: Path) -> None:
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    uccd_path = tmp_path / "myl.cif"
    uccd_path.write_text(_MINI_USER_CCD_MMCIF, encoding="utf-8")

    # Single-chain + multiple ligand kinds (CCD + SMILES + user_ccd_path) + ligand_weights map
    cfg_ml = ligand_binder.build_ligand_binder_config(
        weights_path=fake_w,
        length=40,
        fixed_residues_1based={5: "H", 10: "D"},
        ligands=[
            {"chain_id": "L1", "business_entity_id": "cff", "ligand_kind": "ccd", "ccd_ids": ["CFF"]},
            {"chain_id": "L2", "business_entity_id": "cff", "ligand_kind": "ccd", "ccd_ids": ["CFF"]},
            {"chain_id": "S1", "ligand_kind": "smiles", "smiles": "CCO"},
            {"chain_id": "U1", "ligand_kind": "user_ccd", "ccd_ids": ["MYL"], "user_ccd_path": uccd_path},
        ],
        ligand_weights={"L1": 1.0, "L2": 2.0, "S1": 1.0, "U1": 1.5},
        ligand_pockets={"L2": {"residue_ranges_1based": {"A": [[1, 25]]}}},
    )
    chains = cfg_ml["problem"]["states"][0]["chains"]
    lig_by_id = {c["chain_id"]: c for c in chains if c["kind"] == "ligand"}
    assert lig_by_id["L1"]["copy_index"] == 1 and lig_by_id["L2"]["copy_index"] == 2
    assert lig_by_id["S1"]["smiles"] == "CCO"
    assert lig_by_id["U1"]["user_ccd_path"] == str(uccd_path)
    assert cfg_ml["loss"]["params"]["folding_weight"] == 0.40
    assert cfg_ml["loss"]["params"]["binding_weight"] == 0.60
    assert cfg_ml["loss"]["params"]["ligand_weights"] == [1.0, 2.0, 1.0, 1.5]
    assert resolve_config(config=cfg_ml, operation="run").effective["loss"]["id"] == ligand_binder.LIGAND_BINDER_LOSS_ID

    # Multi-chain C2 homodimer + shared central pocket + local helix bias + C2 symmetry
    cfg_mc = ligand_binder.build_ligand_binder_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[{"group_id": "sub", "chain_ids": ["A", "B"], "length": 30}],
        interactions=[["A", "B"]],
        ligand={"chain_id": "L", "ligand_kind": "ccd", "ccd_ids": ["CFF"]},
        candidate_pocket={"chain_ids": ["A", "B"], "shared_chains": True},
        helix_bias_regions=[{"chain_id": "A", "start_1based": 5, "end_1based": 20, "bias": 0.3}],
        symmetry={"type": "C2", "units": [["A"], ["B"]], "weight": 0.1},
    )
    lp = cfg_mc["loss"]["params"]
    assert lp["folding_weight"] == 0.30 and lp["assembly_weight"] == 0.20 and lp["binding_weight"] == 0.50
    assert lp["ligand_pockets"] == {"L": {"chain_ids": ["A", "B"], "shared_chains": True}}
    assert lp["symmetry"] == {"type": "C2", "units": [["A"], ["B"]], "weight": 0.1}
    assert resolve_config(config=cfg_mc, operation="run").effective["loss"]["id"] == ligand_binder.LIGAND_BINDER_LOSS_ID

    # Field-level CONFIG error coverage
    bad_cases: list[tuple[dict[str, Any], str]] = [
        ({"length": 30, "interactions": [["A", "A"]]}, "interactions"),
        ({"length": 30, "assembly_weight": 0.2}, "assembly_weight"),
        ({"length": 30, "symmetry": {"type": "C2", "units": [["A"], ["B"]], "weight": 0.1}}, "symmetry"),
        ({"length": 30, "candidate_pocket": {"shared_chains": True}}, "ligand_pockets.L.shared_chains"),
        ({"length": 30, "ligand_pockets": {"L": {"residue_ranges_1based": {"A": [[20, 35]]}}}}, "loss.params.ligand_pockets.L.residue_ranges_1based.A[0]"),
        ({"length": 30, "ligand_pockets": {"BAD": {"chain_ids": ["A"]}}}, "ligand_pockets.BAD"),
        ({"length": 30, "ligand": {"chain_id": "A", "ligand_kind": "ccd", "ccd_ids": ["CFF"]}}, "ligands[0].chain_id"),
        ({"length": 30, "ligand": {"ligand_kind": "smiles", "smiles": "CCO", "ccd_ids": ["CFF"]}}, "ligands[0].ccd_ids"),
        ({"length": 30, "ligand": {"ligand_kind": "user_ccd", "ccd_ids": ["MYL"]}}, "ligands[0].user_ccd_mmcif"),
        ({"preset": None, "chain_groups": [{"chain_ids": ["A", "B"], "length": 20}], "ligand": {"ligand_kind": "ccd", "ccd_ids": ["CFF"]}}, "interactions"),
        (
            {
                "preset": None,
                "chain_groups": [{"chain_id": "A", "length": 20}, {"chain_id": "B", "length": 20}, {"chain_id": "C", "length": 20}],
                "interactions": [["A", "B"]],
                "ligand": {"ligand_kind": "ccd", "ccd_ids": ["CFF"]},
            },
            "interactions",
        ),
        (
            {
                "preset": None,
                "chain_groups": [{"chain_id": "A", "length": 20}, {"chain_id": "B", "length": 22}],
                "interactions": [["A", "B"]],
                "ligand": {"ligand_kind": "ccd", "ccd_ids": ["CFF"]},
                "symmetry": {"type": "C2", "units": [["A"], ["B"]], "weight": 0.1},
            },
            "problem.states[0].chains[1]",
        ),
        (
            {
                "preset": None,
                "chain_groups": [{"chain_ids": ["A", "B"], "length": 20}],
                "interactions": [["A", "B"]],
                "ligand": {"ligand_kind": "ccd", "ccd_ids": ["CFF"]},
                "overrides": {"loss.params.unknown_param": 42},
            },
            "loss.params.unknown_param",
        ),
    ]
    for kw, expected_field in bad_cases:
        with pytest.raises(HallucinationLabError) as ei:
            ligand_binder.build_ligand_binder_config(weights_path=fake_w, **kw)
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.field == expected_field, f"For {kw}, got field={ei.value.diagnostic.field!r}, msg={ei.value.diagnostic.message}"



def test_ligand_binder_custom_loss_single_check_with_af3(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    # Custom loss override must NOT be rejected by built-in ligand_binder param validator
    class _DummyCustomLoss:
        metadata = LossMetadata(
            loss_id="custom.test_loss",
            loss_version="1.0.0",
            params={"custom_k": 1},
            term_descriptions={"t": "t"},
            direction="minimize",
            comparability_scope="custom.v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

        def compute(self, loss_input: Any) -> LossOutput:  # pragma: no cover
            raise NotImplementedError

    rc_custom = receipt_to_dict(
        ligand_binder.check(
            target_operation="run",
            weights_path=fake_w,
            overrides={"loss": {"id": "custom.test_loss", "version": "1.0.0", "params": {"custom_k": 1}}},
            extensions=ExtensionBindings(opt_loss=_DummyCustomLoss()),
        )
    )
    assert rc_custom["request_status"] == "DONE"


# =============================================================================
# 4. CPU End-to-End Engine Integration: run / score / batch / resume / CLI
# =============================================================================


def test_denovo_and_ligand_binder_cpu_engine_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    short_sched = {
        "kind": "colabdesign_3stage",
        "soft_iters": 2,
        "temp_iters": 1,
        "hard_iters": 1,
        "alpha": 2.0,
        "end_temperature": 0.01,
        "pssm_hard": False,
        "atomic_feature_mode": "dynamic_argmax",
        "recycle_count": 0,
        "ramp_recycles": False,
        "recycle_grad_mode": "last_only",
        "learning_rate": 0.1,
    }
    fp32_prec = {
        "tier": "native",
        "param_dtype": "float32",
        "model_weights_storage_dtype": "float32",
        "model_compute_dtype": "float32",
        "output_dtype": "float32",
        "loss_dtype": "float32",
        "matmul_precision": "highest",
        "flash_attention_implementation": "xla",
        "use_glu_kernel": False,
    }
    model_native = {"implementation": "native", "num_msa": 2, "msa_sampling": "fixed"}

    # --- (A) De novo: fixed residues, local helix bias, run, Final/Best, batch, resume ---
    cfg_dn = denovo.build_denovo_config(
        preset=None,
        weights_path=fake_w,
        length=16,
        fixed_residues_1based={2: "C", 14: "W"},
        helix_bias=0.25,
        helix_bias_regions=[{"start_1based": 3, "end_1based": 10, "bias": -0.2}],
        schedule=short_sched,
        eval_recycle_count=0,
        precision=fp32_prec,
        model=model_native,
    )
    dn_dir = tmp_path / "dn_run"
    rc_dn = receipt_to_dict(denovo.run(output_dir=dn_dir, config=cfg_dn, adapter=_make_toy_adapter()))
    assert rc_dn["run_status"] == "COMPLETED"
    denovo.export(run_dir=dn_dir, output_dir=tmp_path / "dn_exp", format="json")
    s_dn = json.loads((tmp_path / "dn_exp/summary.json").read_text(encoding="utf-8"))
    for role in ("final", "best"):
        seq = s_dn[role]["candidate_eval"]["candidate"]["state_chain_seqs"]["denovo_design"]["A"]
        assert len(seq) == 16 and seq[1] == "C" and seq[13] == "W"
        terms = s_dn[role]["candidate_eval"]["eval_terms"]
        assert "base_loss" in terms and "helix_bias_loss" in terms and "folding:A" in terms
    assert s_dn["best"]["candidate_eval"]["eval_score"] <= s_dn["final"]["candidate_eval"]["eval_score"] + 1e-12

    # Score --wt on partial sequence redesign
    seq16 = "MKTAYIAKQRQISFVK"
    cfg_dn_red = denovo.build_denovo_config(
        preset=None, weights_path=fake_w, sequence=seq16, editable_residues_1based=[4, 5, 6, 7],
        schedule=short_sched, eval_recycle_count=0, precision=fp32_prec, model=model_native,
    )
    sc_dn = receipt_to_dict(denovo.score(config=cfg_dn_red, wt=True, adapter=_make_toy_adapter()))
    assert sc_dn["request_status"] == "DONE"

    # De novo batch (2 seeds)
    b_cfg_dn = denovo.build_denovo_batch_config(
        [0, 1], preset=None, weights_path=fake_w, length=14, schedule=short_sched,
        eval_recycle_count=0, precision=fp32_prec, model=model_native,
    )
    rc_b = receipt_to_dict(denovo.batch(output_dir=tmp_path / "dn_batch", batch_config=b_cfg_dn, adapter=_make_toy_adapter()))
    assert rc_b["request_status"] == "DONE"
    assert rc_b["payload"]["batch_status"] == "COMPLETED"
    assert len(rc_b["payload"]["tasks"]) == 2

    # De novo checkpoint + stop + resume
    dn_ctl: dict[str, Any] = {"rdir": None, "ckpt": False, "stop": False}
    def _dn_on_started(_rid: str, rdir: Path) -> None:
        dn_ctl["rdir"] = rdir
    def _dn_on_fwd(call_idx: int, _f: Any, _a: Any, _i: Any) -> None:
        rdir = dn_ctl["rdir"]
        if rdir is None:
            return
        if call_idx == 2 and not dn_ctl["ckpt"]:
            dn_ctl["ckpt"] = True
            denovo.checkpoint(run_dir=rdir)
        elif call_idx == 4 and not dn_ctl["stop"]:
            dn_ctl["stop"] = True
            denovo.stop(run_dir=rdir)
    dn_src = tmp_path / "dn_resume_src"
    rc_dn_stop = receipt_to_dict(
        denovo.run(output_dir=dn_src, config=cfg_dn, adapter=_make_toy_adapter(on_forward=_dn_on_fwd), on_run_started=_dn_on_started)
    )
    assert rc_dn_stop["run_status"] == "STOPPED"
    dn_snaps = receipt_to_dict(denovo.status(run_dir=dn_src))["payload"]["snapshots"]
    assert dn_snaps
    rc_res = receipt_to_dict(
        denovo.resume(output_dir=tmp_path / "dn_resumed", run_dir=dn_src, snapshot_id=dn_snaps[-1]["snapshot_id"], adapter=_make_toy_adapter())
    )
    assert rc_res["run_status"] == "COMPLETED"
    denovo.export(run_dir=tmp_path / "dn_resumed", output_dir=tmp_path / "dn_resumed_exp", format="json")
    s_dn_res = json.loads((tmp_path / "dn_resumed_exp/summary.json").read_text(encoding="utf-8"))
    assert abs(s_dn_res["final"]["candidate_eval"]["eval_score"] - s_dn["final"]["candidate_eval"]["eval_score"]) < 1e-6

    # --- (B) Ligand Binder: single-chain + user_ccd + SMILES, AND multi-chain C2 homodimer + 2 ligands + shared pocket ---
    cfg_lb_sc = ligand_binder.build_ligand_binder_config(
        preset=None,
        weights_path=fake_w,
        length=16,
        fixed_residues_1based={1: "M", 16: "G"},
        ligands=[
            {"chain_id": "L1", "ligand_kind": "ccd", "ccd_ids": ["CFF"]},
            {"chain_id": "L2", "ligand_kind": "user_ccd", "ccd_ids": ["MYL"], "user_ccd_mmcif": _MINI_USER_CCD_MMCIF},
        ],
        ligand_weights=[1.0, 2.0],
        schedule=short_sched,
        eval_recycle_count=0,
        precision=fp32_prec,
        model=model_native,
    )
    lb_sc_dir = tmp_path / "lb_sc_run"
    rc_lb_sc = receipt_to_dict(ligand_binder.run(output_dir=lb_sc_dir, config=cfg_lb_sc, adapter=_make_toy_adapter()))
    assert rc_lb_sc["run_status"] == "COMPLETED"
    ligand_binder.export(run_dir=lb_sc_dir, output_dir=tmp_path / "lb_sc_exp", format="json")
    s_lb_sc = json.loads((tmp_path / "lb_sc_exp/summary.json").read_text(encoding="utf-8"))
    for role in ("final", "best"):
        seq = s_lb_sc[role]["candidate_eval"]["candidate"]["state_chain_seqs"]["ligand_binder_design"]["A"]
        assert seq[0] == "M" and seq[-1] == "G"
        terms = s_lb_sc[role]["candidate_eval"]["eval_terms"]
        assert "ligand_binding:L1" in terms and "ligand_binding:L2" in terms and "base_loss" in terms

    # Multi-chain C2 homodimer + central shared ligand + peripheral SMILES ligand + symmetry
    cfg_lb_mc = ligand_binder.build_ligand_binder_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[{"group_id": "sub", "chain_ids": ["A", "B"], "length": 14}],
        interactions=[["A", "B"]],
        ligands=[
            {"chain_id": "L1", "ligand_kind": "ccd", "ccd_ids": ["CFF"]},
            {"chain_id": "L2", "ligand_kind": "smiles", "smiles": "CCO"},
        ],
        ligand_pockets={
            "L1": {"chain_ids": ["A", "B"], "shared_chains": True},
            "L2": {"chain_ids": ["A"]},
        },
        symmetry={"type": "C2", "units": [["A"], ["B"]], "weight": 0.1},
        schedule=short_sched,
        eval_recycle_count=0,
        precision=fp32_prec,
        model=model_native,
    )
    lb_mc_dir = tmp_path / "lb_mc_run"
    rc_lb_mc = receipt_to_dict(ligand_binder.run(output_dir=lb_mc_dir, config=cfg_lb_mc, adapter=_make_toy_adapter()))
    assert rc_lb_mc["run_status"] == "COMPLETED"
    ligand_binder.export(run_dir=lb_mc_dir, output_dir=tmp_path / "lb_mc_exp", format="json")
    s_lb_mc = json.loads((tmp_path / "lb_mc_exp/summary.json").read_text(encoding="utf-8"))
    for role in ("final", "best"):
        cseqs = s_lb_mc[role]["candidate_eval"]["candidate"]["state_chain_seqs"]["ligand_binder_design"]
        assert cseqs["A"] == cseqs["B"] and len(cseqs["A"]) == 14
        terms = s_lb_mc[role]["candidate_eval"]["eval_terms"]
        assert "assembly:A-B" in terms and "symmetry" in terms and "ligand_binding:L1" in terms and "ligand_binding:L2" in terms
        assert terms["selected_pocket_size:L1"] == 12.0  # 6 from A + 6 from B

    # Multi-chain heteromer with a fixed chain + partial redesign
    fixed_s = "ACDEFGHIKLMNPQ"
    cfg_lb_het = ligand_binder.build_ligand_binder_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[
            {"group_id": "anchor", "chain_id": "A", "sequence": fixed_s, "fixed": True},
            {"group_id": "binder", "chain_id": "B", "length": 14},
        ],
        interactions=[["A", "B"]],
        ligand={"chain_id": "L", "ligand_kind": "ccd", "ccd_ids": ["CFF"]},
        schedule=short_sched,
        eval_recycle_count=0,
        precision=fp32_prec,
        model=model_native,
    )
    lb_het_dir = tmp_path / "lb_het_run"
    rc_het = receipt_to_dict(ligand_binder.run(output_dir=lb_het_dir, config=cfg_lb_het, adapter=_make_toy_adapter()))
    assert rc_het["run_status"] == "COMPLETED"
    ligand_binder.export(run_dir=lb_het_dir, output_dir=tmp_path / "lb_het_exp", format="json")
    s_het = json.loads((tmp_path / "lb_het_exp/summary.json").read_text(encoding="utf-8"))
    for role in ("final", "best"):
        assert s_het[role]["candidate_eval"]["candidate"]["state_chain_seqs"]["ligand_binder_design"]["A"] == fixed_s


    # Ligand Binder: score --wt (redesign), batch (2 seeds), resume, and Final/Best step coherence
    cfg_lb_red = ligand_binder.build_ligand_binder_config(
        preset=None,
        weights_path=fake_w,
        sequence=seq16,
        editable_residues_1based=[3, 4, 5, 6, 7],
        ligand={"chain_id": "L", "ligand_kind": "ccd", "ccd_ids": ["CFF"]},
        schedule=short_sched,
        eval_recycle_count=0,
        precision=fp32_prec,
        model=model_native,
    )
    sc_lb = receipt_to_dict(ligand_binder.score(config=cfg_lb_red, wt=True, adapter=_make_toy_adapter()))
    assert sc_lb["request_status"] == "DONE"

    b_cfg_lb = ligand_binder.build_ligand_binder_batch_config(
        [0, 1],
        preset=None,
        weights_path=fake_w,
        length=14,
        ligand={"chain_id": "L", "ligand_kind": "ccd", "ccd_ids": ["CFF"]},
        schedule=short_sched,
        eval_recycle_count=0,
        precision=fp32_prec,
        model=model_native,
    )
    rc_lb_b = receipt_to_dict(ligand_binder.batch(output_dir=tmp_path / "lb_batch", batch_config=b_cfg_lb, adapter=_make_toy_adapter()))
    assert rc_lb_b["request_status"] == "DONE"
    assert rc_lb_b["payload"]["batch_status"] == "COMPLETED"
    assert len(rc_lb_b["payload"]["tasks"]) == 2

    lb_ctl: dict[str, Any] = {"rdir": None, "ckpt": False, "stop": False}
    def _lb_on_started(_rid: str, rdir: Path) -> None:
        lb_ctl["rdir"] = rdir
    def _lb_on_fwd(call_idx: int, _f: Any, _a: Any, _i: Any) -> None:
        rdir = lb_ctl["rdir"]
        if rdir is None:
            return
        if call_idx == 2 and not lb_ctl["ckpt"]:
            lb_ctl["ckpt"] = True
            ligand_binder.checkpoint(run_dir=rdir)
        elif call_idx == 4 and not lb_ctl["stop"]:
            lb_ctl["stop"] = True
            ligand_binder.stop(run_dir=rdir)
    lb_src = tmp_path / "lb_resume_src"
    rc_lb_stop = receipt_to_dict(
        ligand_binder.run(output_dir=lb_src, config=cfg_lb_mc, adapter=_make_toy_adapter(on_forward=_lb_on_fwd), on_run_started=_lb_on_started)
    )
    assert rc_lb_stop["run_status"] == "STOPPED"
    lb_snaps = receipt_to_dict(ligand_binder.status(run_dir=lb_src))["payload"]["snapshots"]
    assert lb_snaps
    rc_lb_res = receipt_to_dict(
        ligand_binder.resume(output_dir=tmp_path / "lb_mc_resumed", run_dir=lb_src, snapshot_id=lb_snaps[-1]["snapshot_id"], adapter=_make_toy_adapter())
    )
    assert rc_lb_res["run_status"] == "COMPLETED"
    ligand_binder.export(run_dir=tmp_path / "lb_mc_resumed", output_dir=tmp_path / "lb_mc_resumed_exp", format="json")
    s_lb_res = json.loads((tmp_path / "lb_mc_resumed_exp/summary.json").read_text(encoding="utf-8"))
    assert abs(s_lb_res["final"]["candidate_eval"]["eval_score"] - s_lb_mc["final"]["candidate_eval"]["eval_score"]) < 1e-6

    # Verify Final == last completed commit and Best == lowest comparable score (earliest on tie) and same-step coherence
    hist_doc = json.loads((tmp_path / "lb_mc_exp/history.json").read_text(encoding="utf-8"))
    commits = hist_doc["commits"]
    by_seq = {int(c["commit_seq"]): c for c in commits}
    best_row = min(commits, key=lambda c: (float(c["eval_score"]), int(c["commit_seq"])))
    last_row = max(commits, key=lambda c: int(c["commit_seq"]))
    assert s_lb_mc["final"]["commit_seq"] == int(last_row["commit_seq"])
    assert s_lb_mc["best"]["commit_seq"] == int(best_row["commit_seq"])
    for role in ("final", "best"):
        cseq = int(s_lb_mc[role]["commit_seq"])
        assert s_lb_mc[role]["candidate_eval"]["candidate"]["state_chain_seqs"] == by_seq[cseq]["candidate"]["state_chain_seqs"]

    # CLI check smoke for both default TOMLs
    for app_mod, toml_rel in (
        (denovo, "examples/denovo/monomer_100.toml"),
        (ligand_binder, "examples/ligand_binder/caffeine_binder_100.toml"),
    ):
        out_buf, err_buf = io.StringIO(), io.StringIO()
        rc = app_mod.main(
            ["check", "--operation", "run", "--config", str(REPO_ROOT / toml_rel), "--weights", str(fake_w)],
            stdout=out_buf,
            stderr=err_buf,
        )
        assert rc == 0, err_buf.getvalue()
        assert json.loads(out_buf.getvalue())["request_status"] == "DONE"
