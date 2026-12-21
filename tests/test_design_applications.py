"""Input assembly for the single-state target and pocket applications."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import subprocess
import sys

import pytest

import hallucination_lab
from hallucination_lab.applications import binder, pocket, vhh
from hallucination_lab.applications._config import read_preset
from hallucination_lab.applications.pocket.structure import extract_reference_scaffold_pairs
from hallucination_lab.config import resolve_config
from hallucination_lab.contracts import ErrorCode, HallucinationLabError


def _preset(app):
    name = app.defaults.DEFAULT_PRESET_ID
    return read_preset(app.__name__, name, name, "test")


def test_design_applications_lazy_import_boundary() -> None:
    source = str(Path(hallucination_lab.__file__).resolve().parents[1])
    probe = """
import sys
from hallucination_lab.applications import binder, denovo, ligand_binder, multichain, pocket, sbp, vhh
assert not {"jax", "jaxlib", "numpy", "alphafold3", "rdkit"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-c", probe], env={**os.environ, "PYTHONPATH": source}, check=True)


def test_vhh_preset_and_editable_errors() -> None:
    preset, digest = _preset(vhh)
    assert preset["preset_id"] == "hel_d3l11"
    assert len(digest) == 64
    assert len(preset["target"]["sequence"]) == 129
    assert len(preset["vhh"]["sequence"]) == 127
    assert preset["target"]["hotspot_residues_1based"] == [52, 61, 101, 103]

    cfg = vhh.build_config()
    assert cfg["problem"]["design_vars"] == {"vhh_cdr": 36}
    assert cfg["schedule"]["kind"] == "colabdesign_3stage"
    assert (cfg["schedule"]["soft_iters"], cfg["schedule"]["temp_iters"], cfg["schedule"]["hard_iters"]) == (40, 40, 20)
    assert cfg["optimizer"]["id"] == "hallucination_lab.adam"
    assert cfg["model"]["num_msa"] == 64
    assert cfg["model"]["msa_sampling"] == "fixed"

    with pytest.raises(HallucinationLabError) as exc_info:
        vhh.build_config(editable_residues_1based=[1, 2, 26])
    assert exc_info.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_info.value.diagnostic.field == "editable_residues_1based"

    assert cfg["loss"]["id"] == vhh.LOSS_ID


def test_binder_preset() -> None:
    cfg = binder.build_config()
    assert cfg["problem"]["design_vars"] == {"binder": 80}
    assert cfg["problem"]["init_mode"] == "random"
    assert (cfg["schedule"]["soft_iters"], cfg["schedule"]["temp_iters"], cfg["schedule"]["hard_iters"]) == (40, 40, 20)


def test_pocket_preset_structure_parser(tmp_path: Path) -> None:
    preset, _ = _preset(pocket)
    assert preset["preset_id"] == "ntf2_cortisol"
    assert len(preset["scaffold"]["sequence"]) == 135
    assert len(preset["scaffold"]["pocket_residues_1based"]) == 18
    assert len(preset["reference_scaffold_pairs"]) > 500

    cfg = pocket.build_config()
    assert cfg["problem"]["design_vars"] == {"pocket": 18}
    assert (cfg["schedule"]["soft_iters"], cfg["schedule"]["temp_iters"], cfg["schedule"]["hard_iters"]) == (40, 40, 20)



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
    pairs = extract_reference_scaffold_pairs(
        pdb_p, {"A": "ACDEFGHIK", "B": "LMNPQRSTV"}, excluded_residues_by_chain_1based={"A": [2, 3], "B": [4]}
    )
    assert len(pairs) > 0
    assert all(not (c == "A" and r in (2, 3)) and not (c == "B" and r == 4) for c1, r1, c2, r2, _ in pairs for c, r in ((c1, r1), (c2, r2)))
    with pytest.raises(HallucinationLabError) as exc_mis:
        extract_reference_scaffold_pairs(pdb_p, {"A": "WCDEFGHIK", "B": "LMNPQRSTV"})
    assert exc_mis.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_mis.value.diagnostic.field == "reference_structure"


def test_pocket_reference_chain_remap_editable_filtering_and_validation() -> None:
    """Verify preset reference remapping/filtering and strict validation of custom reference_scaffold_pairs."""
    from hallucination_lab.applications.pocket.loss import normalize_pocket_loss_params

    # 1. Default preset keeps exact 1,102 pairs on chain A, disjoint from default 18 pocket sites
    cfg_def = pocket.build_config()
    _, rt_def = normalize_pocket_loss_params(**cfg_def["loss"]["params"])
    preset_data, _ = _preset(pocket)
    assert rt_def["reference_scaffold_pairs"] == preset_data["reference_scaffold_pairs"]
    assert len(rt_def["reference_scaffold_pairs"]) == 1102
    assert cfg_def["loss"]["params"]["scaffold_weight"] == 0.25

    # 2. Renamed scaffold chain (protein_chain_id='X') remaps all 1,102 pairs A -> X
    cfg_x = pocket.build_config(protein_chain_id="X")
    assert [c["chain_id"] for c in cfg_x["problem"]["states"][0]["chains"]] == ["X", "C"]
    _, rt_x = normalize_pocket_loss_params(**cfg_x["loss"]["params"])
    assert len(rt_x["reference_scaffold_pairs"]) == 1102
    assert {c for p in rt_x["reference_scaffold_pairs"] for c in (p[0], p[2])} == {"X"}
    edit_x = set(cfg_x["loss"]["params"]["pocket_residues_1based"]["X"])
    assert all(p[1] not in edit_x and p[3] not in edit_x for p in rt_x["reference_scaffold_pairs"])
    assert resolve_config(config=cfg_x, operation="run").effective["loss"]["id"] == pocket.LOSS_ID

    # 3. Custom editable region 1..10 filters out all 69 pairs touching editable sites [6..10] -> 1,033 fixed pairs
    edit_1_10 = list(range(1, 11))
    cfg_10 = pocket.build_config(pocket_residues_1based=edit_1_10)
    _, rt_10 = normalize_pocket_loss_params(**cfg_10["loss"]["params"])
    assert len(rt_10["reference_scaffold_pairs"]) == 1033
    assert all(p[1] not in set(edit_1_10) and p[3] not in set(edit_1_10) for p in rt_10["reference_scaffold_pairs"])
    bindings_10 = cfg_10["problem"]["states"][0]["design_bindings"]
    assert len(bindings_10) == 1 and bindings_10[0]["chain_id"] == "A"
    assert bindings_10[0]["residue_indices"] == list(range(0, 10))
    fixed_set_10 = set(range(1, 136)) - set(edit_1_10)
    assert all(p[1] in fixed_set_10 and p[3] in fixed_set_10 for p in rt_10["reference_scaffold_pairs"])

    # 4. Combined chain rename + custom editable region 1..10
    cfg_x10 = pocket.build_config(protein_chain_id="X", pocket_residues_1based=edit_1_10)
    _, rt_x10 = normalize_pocket_loss_params(**cfg_x10["loss"]["params"])
    assert len(rt_x10["reference_scaffold_pairs"]) == 1033
    assert {c for p in rt_x10["reference_scaffold_pairs"] for c in (p[0], p[2])} == {"X"}
    assert all(p[1] not in set(edit_1_10) and p[3] not in set(edit_1_10) for p in rt_x10["reference_scaffold_pairs"])

    # 5. All-editable scaffold filters preset pairs to 0 and zeros scaffold_weight cleanly
    cfg_all = pocket.build_config(pocket_residues_1based=list(range(1, 136)))
    _, rt_all = normalize_pocket_loss_params(**cfg_all["loss"]["params"])
    assert rt_all["reference_scaffold_pairs"] == []
    assert cfg_all["loss"]["params"]["scaffold_weight"] == 0.0

    # 6. Error pinpointing: blank chain ID, missing chain, out-of-range residue, self-pair, editable overlap, missing ref source
    with pytest.raises(HallucinationLabError) as exc_blank:
        pocket.build_config(protein_chain_id="  ")
    assert exc_blank.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_blank.value.diagnostic.field == "protein_chain_id"

    with pytest.raises(HallucinationLabError) as exc_miss:
        pocket.build_config(
            protein_chain_id="X",
            reference_scaffold_pairs=[["A", 1, "A", 12, 20]],
        )
    assert exc_miss.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_miss.value.diagnostic.field == "reference_scaffold_pairs[0]"

    with pytest.raises(HallucinationLabError) as exc_oob:
        pocket.build_config(
            reference_scaffold_pairs=[["A", 1, "A", 136, 20]],
        )
    assert exc_oob.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_oob.value.diagnostic.field == "reference_scaffold_pairs[0]"

    with pytest.raises(HallucinationLabError) as exc_self:
        pocket.build_config(
            reference_scaffold_pairs=[["A", 10, "A", 10, 20]],
        )
    assert exc_self.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_self.value.diagnostic.field == "reference_scaffold_pairs[0]"

    with pytest.raises(HallucinationLabError) as exc_ov:
        pocket.build_config(
            reference_scaffold_pairs=[["A", 1, "A", 20, 20]],
        )
    assert exc_ov.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ov.value.diagnostic.field == "reference_scaffold_pairs[0]"

    with pytest.raises(HallucinationLabError) as exc_noref:
        pocket.build_config(
            preset=None,
            sequence="MSGTSSEEAKEAIIAMLKEWYD",
            pocket_residues_1based=[4, 8, 12],
            ligand={"kind": "ccd", "chain_id": "C", "ccd_ids": ["HCY"]},
            use_reference_scaffold=True,
        )
    assert exc_noref.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_noref.value.diagnostic.field == "use_reference_scaffold"


def test_state_id_auto_selection_explicit_and_blank_validation() -> None:
    """Built-in presets retain verified state_ids; custom inputs default to *_design; explicit honored; blank rejected."""
    # Built-in defaults keep exact verified state_ids
    v_def = vhh.build_config()
    b_def = binder.build_config()
    p_def = pocket.build_config()
    assert v_def["problem"]["states"][0]["state_id"] == v_def["loss"]["params"]["state_id"] == "vhh_hel"
    assert b_def["problem"]["states"][0]["state_id"] == b_def["loss"]["params"]["state_id"] == "binder_hel"
    assert p_def["problem"]["states"][0]["state_id"] == p_def["loss"]["params"]["state_id"] == "pocket_8uqf_hcy"

    # Custom inputs (preset=None) automatically select generic *_design state_ids
    v_cust = vhh.build_config(
        preset=None,
        target_sequence="KVFGRCELAAAMKRHGLDNY",
        vhh_sequence="DVQLVESGGGSVQAGGSLRLSCAASGSTDSIEYMTWFRQAPGKAREGVAALYTHTGNTYYTDSVKGRFTISQDKAKNMAY",
        cdr_spans_1based={"CDR3": [65, 72]},
    )
    assert v_cust["problem"]["states"][0]["state_id"] == v_cust["loss"]["params"]["state_id"] == "vhh_design"

    b_cust = binder.build_config(
        preset=None,
        target_sequence="KVFGRCELAAAMKRHGLDNY",
        binder_length=20,
    )
    assert b_cust["problem"]["states"][0]["state_id"] == b_cust["loss"]["params"]["state_id"] == "binder_design"

    p_cust = pocket.build_config(
        preset=None,
        sequence="MSGTSSEEAKEAIIAMLKEWYD",
        pocket_residues_1based=[4, 8, 12],
        ligand={"kind": "ccd", "chain_id": "C", "ccd_ids": ["HCY"]},
    )
    assert p_cust["problem"]["states"][0]["state_id"] == p_cust["loss"]["params"]["state_id"] == "pocket_design"

    # Swapping target/ligand on top of preset also avoids misleading preset state_ids
    v_swap = vhh.build_config(target_sequence="KVFGRCELAAAMKRHGLDNY")
    assert v_swap["problem"]["states"][0]["state_id"] == v_swap["loss"]["params"]["state_id"] == "vhh_design"
    b_swap = binder.build_config(target_sequence="KVFGRCELAAAMKRHGLDNY")
    assert b_swap["problem"]["states"][0]["state_id"] == b_swap["loss"]["params"]["state_id"] == "binder_design"
    p_swap = pocket.build_config(ligand={"kind": "smiles", "chain_id": "C", "smiles": "CCO"})
    assert p_swap["problem"]["states"][0]["state_id"] == p_swap["loss"]["params"]["state_id"] == "pocket_design"

    # Explicit state_id is honored for both preset and custom configs
    v_exp = vhh.build_config(state_id="custom_vhh_s1")
    b_exp = binder.build_config(preset=None, target_sequence="KVFGRCELAAAMKRHGLDNY", binder_length=20, state_id="custom_binder_s1")
    p_exp = pocket.build_config(state_id="custom_pocket_s1")
    assert v_exp["problem"]["states"][0]["state_id"] == v_exp["loss"]["params"]["state_id"] == "custom_vhh_s1"
    assert b_exp["problem"]["states"][0]["state_id"] == b_exp["loss"]["params"]["state_id"] == "custom_binder_s1"
    assert p_exp["problem"]["states"][0]["state_id"] == p_exp["loss"]["params"]["state_id"] == "custom_pocket_s1"

    # Blank/whitespace explicit state_id rejected with CONFIG on field='state_id'
    for fn in (vhh.build_config, binder.build_config, pocket.build_config):
        for bad in ("", "   "):
            with pytest.raises(HallucinationLabError) as exc:
                fn(state_id=bad)
            assert exc.value.diagnostic.code == ErrorCode.CONFIG
            assert exc.value.diagnostic.field == "state_id"


def test_init_mode_and_problem_overrides_across_all_three_apps(tmp_path: Path) -> None:
    """Verify wt_noisy + problem overrides map cleanly to core explicit/sequence, respect explicit init_mode, and catch conflicts."""
    iv_file = tmp_path / "init_vars.json"
    iv_file.write_text("{}", encoding="utf-8")

    # (name, builder, var_id, var_len, extra_kwargs)
    bind_seq = "MKTAYIAKQRQISFVKSHFSRQ"
    cases = (
        ("vhh", vhh.build_config, "vhh_cdr", 36, {}),
        ("binder", binder.build_config, "binder", len(bind_seq), {"binder_sequence": bind_seq}),
        ("pocket", pocket.build_config, "pocket", 18, {}),
    )
    for name, fn, vid, vlen, extra in cases:
        zero_vars = {vid: [[0.0] * 20 for _ in range(vlen)]}
        seq_str = "A" * vlen

        # 1. init_mode='wt_noisy' + overrides.problem.init_vars (no explicit init_mode) -> explicit
        cfg_iv = fn(init_mode="wt_noisy", overrides={"problem": {"init_vars": zero_vars}}, **extra)
        r_iv = resolve_config(config=cfg_iv, operation="run")
        assert r_iv.effective["problem"]["init_mode"] == "explicit", name
        assert r_iv.effective["problem"]["init_vars"][vid][0][0] == 0.0

        # 2. init_mode='wt_noisy' + overrides.problem.init_vars_path (no explicit init_mode) -> explicit
        cfg_ivp = fn(init_mode="wt_noisy", overrides={"problem": {"init_vars_path": str(iv_file)}}, **extra)
        r_ivp = resolve_config(config=cfg_ivp, operation="run")
        assert r_ivp.effective["problem"]["init_mode"] == "explicit", name
        assert r_ivp.effective["problem"]["init_vars"] is None
        assert r_ivp.effective["problem"]["init_vars_path"] == str(iv_file)

        # 3. init_mode='wt_noisy' + overrides.problem.init_sequences (no explicit init_mode) -> sequence
        cfg_seq = fn(init_mode="wt_noisy", overrides={"problem": {"init_sequences": {vid: seq_str}}}, **extra)
        r_seq = resolve_config(config=cfg_seq, operation="run")
        assert r_seq.effective["problem"]["init_mode"] == "sequence", name
        assert r_seq.effective["problem"]["init_sequences"] == {vid: seq_str}

        # 4. Explicit overrides.problem.init_mode takes precedence over builder init_mode='wt_noisy'
        cfg_rand = fn(init_mode="wt_noisy", overrides={"problem": {"init_mode": "random"}}, **extra)
        r_rand = resolve_config(config=cfg_rand, operation="run")
        assert r_rand.effective["problem"]["init_mode"] == "random", name
        assert r_rand.effective["problem"]["init_vars"] is None

        cfg_seq_m = fn(init_mode="wt_noisy", overrides={"problem": {"init_mode": "sequence"}}, **extra)
        r_seq_m = resolve_config(config=cfg_seq_m, operation="run")
        assert r_seq_m.effective["problem"]["init_mode"] == "sequence", name
        assert r_seq_m.effective["problem"]["init_vars"] is None

        # 5. Conflicting overrides rejected with exact field pinpointing
        with pytest.raises(HallucinationLabError) as exc_both:
            fn(init_mode="wt_noisy", overrides={"problem": {"init_vars": zero_vars, "init_vars_path": str(iv_file)}}, **extra)
        assert exc_both.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_both.value.diagnostic.field == "problem.init_vars"

        for bad_prob in (
            {"init_vars": zero_vars, "init_sequences": {vid: seq_str}},
            {"init_mode": "sequence", "init_vars": zero_vars},
            {"init_mode": "explicit", "init_sequences": {vid: seq_str}},
            {"init_mode": "random", "init_vars": zero_vars},
        ):
            with pytest.raises(HallucinationLabError) as exc_conf:
                fn(init_mode="wt_noisy", overrides={"problem": bad_prob}, **extra)
            assert exc_conf.value.diagnostic.code == ErrorCode.CONFIG
            assert exc_conf.value.diagnostic.field == "problem.init_mode"

        # 6. Explicit invalid core init_mode='wt_noisy' in overrides still rejected by resolve_config
        cfg_bad_m = fn(init_mode="wt_noisy", overrides={"problem": {"init_mode": "wt_noisy"}}, **extra)
        with pytest.raises(HallucinationLabError) as exc_core:
            resolve_config(config=cfg_bad_m, operation="run")
        assert exc_core.value.diagnostic.code == ErrorCode.CONFIG

    # Static empty AF3 distogram window checks in Pocket loss/config
    for clash_c, cont_c in ((2.35, 2.40), (22.0, 25.0)):
        with pytest.raises(HallucinationLabError) as exc_win:
            pocket.build_config(clash_cutoff_A=clash_c, contact_cutoff_A=cont_c)
        assert exc_win.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_win.value.diagnostic.field == "contact_cutoff_A"


def test_custom_protein_chains_preserve_engine_fields_and_core_validation(tmp_path: Path) -> None:
    """Verify target_chains / protein_chains preserve engine fields, reject non-protein kind, and inherit core validation."""
    msa_file = tmp_path / "target.a3m"
    msa_file.write_text(">q\nACGT\n>h1\nMNGK\n", encoding="utf-8")

    cases = (
        ("vhh", vhh.build_config, "target_chains", {}),
        ("binder", binder.build_config, "target_chains", {}),
        ("pocket", pocket.build_config, "protein_chains", {"pocket_residues_1based": {"A": [2]}}),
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
        cfg = fn(**{arg_name: raw_twins}, **extra)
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
                    **{arg_name: [{"chain_id": "A", "sequence": "ACGT", "kind": bad_kind}]},
                    **extra,
                )
            assert exc_kind.value.diagnostic.code == ErrorCode.CONFIG, (app_name, bad_kind)
            assert exc_kind.value.diagnostic.field == f"{arg_name}[0].kind", (app_name, bad_kind)

        # 3. Non-empty ptms preserved and rejected by inherited core validation (matching engine control)
        cfg_ptm = fn(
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
                **{arg_name: [{"chain_id": "A", "sequence": "ACGT", **bad_extra}]},
                **extra,
            )
            with pytest.raises(HallucinationLabError) as exc_bad:
                resolve_config(config=cfg_bad, operation="run")
            assert exc_bad.value.diagnostic.code == ErrorCode.CONFIG, (app_name, bad_extra)

    # 5. Built-in presets remain unchanged
    vhh_preset, _ = _preset(vhh)
    eff_vhh = resolve_config(config=vhh.build_config(), operation="run").effective
    assert eff_vhh["problem"]["states"][0]["chains"][0]["business_entity_id"] == vhh_preset["target"]["business_entity_id"]
    assert eff_vhh["problem"]["states"][0]["chains"][0]["copy_index"] == 1
    assert eff_vhh["problem"]["states"][0]["chains"][0]["homolog_site_mask"] is None

    binder_preset, _ = _preset(binder)
    eff_binder = resolve_config(config=binder.build_config(), operation="run").effective
    assert eff_binder["problem"]["states"][0]["chains"][0]["business_entity_id"] == binder_preset["target"]["business_entity_id"]
    assert eff_binder["problem"]["states"][0]["chains"][0]["copy_index"] == 1
    assert eff_binder["problem"]["states"][0]["chains"][0]["homolog_site_mask"] is None

    pocket_preset, _ = _preset(pocket)
    eff_pocket = resolve_config(config=pocket.build_config(), operation="run").effective
    assert eff_pocket["problem"]["states"][0]["chains"][0]["business_entity_id"] == pocket_preset["scaffold"]["business_entity_id"]
    assert eff_pocket["problem"]["states"][0]["chains"][0]["copy_index"] == 1
    assert eff_pocket["problem"]["states"][0]["chains"][0]["homolog_site_mask"] is None


def test_apply_overrides_safely_preserves_reasserted_custom_loss_id_across_three_apps() -> None:
    """Re-asserting the same custom loss.id in overrides must deep-merge without resetting version/params/scope."""
    custom_loss = {
        "id": "custom.loss",
        "version": "2.0.0",
        "direction": "maximize",
        "comparability_scope": "custom_v2",
        "params": {"a": 1.5, "b": 0.5},
    }
    cases = (
        ("vhh", vhh.build_config, vhh.LOSS_ID),
        ("binder", binder.build_config, binder.LOSS_ID),
        ("pocket", pocket.build_config, pocket.LOSS_ID),
    )
    for app_name, fn, default_loss_id in cases:
        cfg_param_only = fn(loss=custom_loss, overrides={"loss.params.b": 2.0})
        cfg_same_id = fn(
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
        cfg_app_default = fn()
        cfg_app_reassert = fn(overrides={"loss.id": default_loss_id})
        assert cfg_app_reassert["loss"] == cfg_app_default["loss"], app_name

        cfg_app_switch = fn(overrides={"loss.id": "custom.alt", "loss.params.x": 9.0})
        eff_app_switch = resolve_config(config=cfg_app_switch, operation="run").effective["loss"]
        assert eff_app_switch["id"] == "custom.alt", app_name
        assert eff_app_switch["comparability_scope"] is None, app_name
        assert dict(eff_app_switch["params"]) == {"x": 9.0}, app_name


def test_vhh_partial_cdr_multichain_target_fixed_framework():
    targets = [
        {"chain_id": "A", "sequence": "KVFGRCELAAAMKRHGLDNY"},
        {"chain_id": "C", "sequence": "RGYSLGNWVCAAKFES"},
    ]
    config = vhh.build_config(
        preset=None,
        target_chains=targets,
        hotspot_residues_1based={"A": [3, 10], "C": [4, 8]},
        vhh_sequence="DVQLVESGGGSVQAGGSLRLSCAASGSTDSIEYMTWFRQAPGKAREGVAALYTHTGNTYYTDSVKGRFTISQDKAKNMAY",
        vhh_chain_id="B",
        cdr_spans_1based={"CDR1": [26, 33], "CDR2": [51, 58], "CDR3": [65, 72]},
        editable_cdrs=["CDR3"],
    )
    assert config["problem"]["design_vars"] == {"vhh_cdr": 8}
    state = config["problem"]["states"][0]
    assert [c["sequence"] for c in state["chains"][:2]] == [c["sequence"] for c in targets]
    binding, = state["design_bindings"]
    assert binding["chain_id"] == "B"
    assert binding["residue_indices"] == list(range(64, 72))


def test_binder_denovo_full_partial_and_multichain_target():
    targets = [
        {"chain_id": "A", "sequence": "KVFGRCELAAAMKRHGLD"},
        {"chain_id": "C", "sequence": "NYRGYSLGNWVCAAKFES"},
    ]
    sequence = "MKTAYIAKQRQISFVKSHFSRQ"
    for options, sites in (
        ({"binder_length": 12}, list(range(12))),
        ({"binder_sequence": sequence}, list(range(len(sequence)))),
        ({"binder_sequence": sequence, "editable_residues_1based": [4, 5, 11, 12, 18]}, [3, 4, 10, 11, 17]),
    ):
        config = binder.build_config(preset=None, target_chains=targets, **options)
        assert config["problem"]["design_vars"] == {"binder": len(sites)}
        state = config["problem"]["states"][0]
        assert [c["sequence"] for c in state["chains"][:2]] == [c["sequence"] for c in targets]
        binding, = state["design_bindings"]
        assert binding["chain_id"] == "B"
        assert binding["residue_indices"] == sites


def test_pocket_noref_multiligand_multichain():
    config = pocket.build_config(
        preset=None,
        protein_chains=[
            {"chain_id": "A", "sequence": "MSGTSSEEAKEAIIAMLKEWYD"},
            {"chain_id": "B", "sequence": "AMNEGDMEKLRSLVDPDASFVD"},
        ],
        pocket_residues_1based={"A": [4, 8, 12], "B": [3, 9]},
        ligands=[
            {"kind": "ccd", "chain_id": "C", "ccd_ids": ["HCY"]},
            {"kind": "smiles", "chain_id": "D", "smiles": "CCO"},
        ],
        reference_structure=None,
        init_mode="wt_noisy",
    )
    assert config["problem"]["design_vars"] == {"pocket": 5}
    bindings = config["problem"]["states"][0]["design_bindings"]
    assert [b["residue_indices"] for b in bindings] == [[3, 7, 11], [2, 8]]
    assert [b["var_indices"] for b in bindings] == [[0, 1, 2], [3, 4]]
    assert config["loss"]["params"]["scaffold_weight"] == 0.0
    assert config["loss"]["params"]["reference_scaffold_pairs"] == []
