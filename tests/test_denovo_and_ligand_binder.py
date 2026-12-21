"""Input validation and a differentiable CPU test adapter shared by the task tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hallucination_lab.applications import denovo, ligand_binder
from hallucination_lab.config import resolve_config
from hallucination_lab.contracts import (
    DiffDeclaration,
    DistogramOutput,
    ErrorCode,
    HallucinationLabError,
    PrecisionPolicy,
    StateForwardOutput,
)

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

def _checked(app, **options):
    config = app.build_config(**options)
    app.validate_config(config)
    if "loss" in config["eval"]:
        app.validate_config({**config, "loss": config["eval"]["loss"]})
    return config


def test_denovo_config_variants_and_errors(tmp_path: Path) -> None:
    msa_f = tmp_path / "custom.a3m"
    msa_f.write_text(">q\nACDEFGHIKLMNPQRSTVWY\n", encoding="utf-8")
    tpl_f = tmp_path / "tpl.cif"
    tpl_f.write_text("data_t\n", encoding="utf-8")

    # De novo length + fixed motif residues + local helix bias + MSA/templates
    cfg_dn = _checked(denovo,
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
    cfg_part = _checked(denovo,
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
            _checked(denovo, **kw)
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.field == expected_field, f"For {kw}, got field={ei.value.diagnostic.field!r}, msg={ei.value.diagnostic.message}"


    # Usable-pair boundaries (default 9/10, large seqsep, diagonal, short inputs, empty helix, overrides/eval/custom)
    bad_eval = {"id": denovo.LOSS_ID, "params": {"chain_id": "A", "intra_seqsep": 20}}
    for kw, expected_field in (
        ({"length": 9}, "loss.params.intra_seqsep"),
        ({"sequence": "ACDEFGHIK"}, "loss.params.intra_seqsep"),
        ({"length": 20, "intra_seqsep": 20}, "loss.params.intra_seqsep"),
        ({"length": 1, "intra_seqsep": 0}, "loss.params.intra_seqsep"),
        ({"length": 3, "helix_bias": 0.2}, "loss.params"),
        ({"length": 3, "intra_contact_weight": 0.0, "intra_entropy_weight": 0.0, "helix_bias_regions": [{"bias": 0.2}]}, "loss.params"),
        ({"length": 9, "helix_bias_regions": [{"start_1based": 1, "end_1based": 6, "bias": 0.0}]}, "loss.params.intra_seqsep"),
        ({"length": 20, "overrides": {"eval.loss": bad_eval}}, "loss.params.intra_seqsep"),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            _checked(denovo, **kw)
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
        assert resolve_config(config=_checked(denovo, **ok_kw), operation="run").effective["version"] == 1

    with pytest.raises(HallucinationLabError) as exc:
        _checked(denovo, overrides=["loss.params.intra_seqsep=100"])
    assert exc.value.diagnostic.field == "loss.params.intra_seqsep"


def test_ligand_binder_config_variants_and_errors(tmp_path: Path) -> None:
    uccd_path = tmp_path / "myl.cif"
    uccd_path.write_text(_MINI_USER_CCD_MMCIF, encoding="utf-8")

    # Single-chain + multiple ligand kinds (CCD + SMILES + user_ccd_path) + ligand_weights map
    cfg_ml = _checked(ligand_binder,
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
    assert resolve_config(config=cfg_ml, operation="run").effective["loss"]["id"] == ligand_binder.LOSS_ID

    # Multi-chain C2 homodimer + shared central pocket + local helix bias + C2 symmetry
    cfg_mc = _checked(ligand_binder,
        preset=None,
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
    assert resolve_config(config=cfg_mc, operation="run").effective["loss"]["id"] == ligand_binder.LOSS_ID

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
            _checked(ligand_binder, **kw)
        assert ei.value.diagnostic.code == ErrorCode.CONFIG
        assert ei.value.diagnostic.field == expected_field, f"For {kw}, got field={ei.value.diagnostic.field!r}, msg={ei.value.diagnostic.message}"
