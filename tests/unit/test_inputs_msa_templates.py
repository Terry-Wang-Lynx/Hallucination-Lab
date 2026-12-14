"""CPU unit & feature tests for core/inputs.py (PR1 4.1, 4.3, 4.4; M1-core-contracts C1/C2).

Covers:
- Multi-state, multi-chain, multi-ligand (CCD, SMILES, userCCD, multi-component CCD).
- Chain-local DesignBinding indices (including non-first chain offset tests), shared slots,
  unbound source slot rejection, duplicate target rejection, custom aa_alphabet.
- Explicit rejection of unsupported inputs (nucleic acids, non-standard AAs, PTMs,
  waters, SMILES bonds, polymer-polymer bonds, absent bond endpoints, bad templates).
- Non-mutating ScopedCcd isolation (zero global AF3 CCD cache pollution).
- All 8 MSA combinations (PR1 4.3), exact is_query_cell provenance through pairing/dedup/
  all-gap/crop/merge (never tagging identical homolog rows), raw unpaired profile &
  deletion_mean = sum / N_c (exact AF3 parity), zero-leakage column masking (partial &
  full-chain species exclusion, negative + positive controls), and len <= 4 non-dropping.
- Per-chain isolated Templates (identical-sequence chains with different templates,
  cross-state distinct templates, partial/multi-template, exact AF3 parity) and strict
  ReferenceStructure loss-only isolation.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components as af3_ccd
from alphafold3.model import data3 as af3_data3
from alphafold3.model import feat_batch
from alphafold3.model.pipeline import pipeline as af3_pipeline

from hallucination_lab.contracts import (
    DesignBinding,
    ErrorCode,
    HallucinationLabError,
    LigandSpec,
    PrecisionPolicy,
    ReferenceStructure,
)
from hallucination_lab.core.alphabet import (
    AA_ALPHABET_AF3,
    AF3_AA_TO_INDEX,
    AF3_GAP_IDX,
    compute_alphabet_digest,
)
from hallucination_lab.core.inputs import (
    InputPrepare,
    LigandChainInput,
    ProblemInputSpec,
    ProteinChainInput,
    ScopedCcd,
    StateInputSpec,
    TemplateInputSpec,
    prepare_problem,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "inputs"


def _load_fixture(name: str) -> str:
    return (FIXTURES_DIR / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Multi-state, multi-chain, multi-ligand, 4-axis topology & ScopedCcd
# ---------------------------------------------------------------------------

def test_multistate_multichain_multiligand_topology_and_custom_alphabet() -> None:
    """Verify apo/holo multistate, CCD+SMILES+userCCD, chain-local bindings on non-first chain, and custom alphabet."""
    custom_alpha = tuple(reversed(AA_ALPHABET_AF3))
    alpha_to_idx = {aa: i for i, aa in enumerate(custom_alpha)}
    user_ccd_x7f = _load_fixture("user_ccd_myx7f.cif")
    user_ccd_etoh = _load_fixture("user_ccd_myetoh.cif")

    # Non-first chain bindings + homomer shared slots + cross-state shared variable
    # State holo: target_fixed (6 res) + binder_copy_1 (5 res) + binder_copy_2 (5 res)
    #             + lig_atp (CCD) + lig_eth (SMILES) + lig_x7f (userCCD) + lig_etoh (userCCD, bonded to target CYS)
    holo_state = StateInputSpec(
        state_id="holo",
        chains=[
            ProteinChainInput(chain_id="target_fixed", business_entity_id="target", copy_index=1, sequence="ACDEFG"),
            ProteinChainInput(chain_id="binder_1", business_entity_id="binder", copy_index=1, sequence="GHIKL"),
            ProteinChainInput(chain_id="binder_2", business_entity_id="binder", copy_index=2, sequence="GHIKL"),
            LigandChainInput(chain_id="lig_atp", ligand_spec=LigandSpec(kind="ccd", ccd_ids=("ATP",))),
            LigandChainInput(chain_id="lig_smiles", ligand_spec=LigandSpec(kind="smiles", smiles="CCO")),
            LigandChainInput(
                chain_id="lig_x7f",
                ligand_spec=LigandSpec(kind="user_ccd", ccd_ids=("MY-X7F",), user_ccd_mmcif=user_ccd_x7f),
            ),
            LigandChainInput(
                chain_id="lig_etoh",
                ligand_spec=LigandSpec(kind="user_ccd", ccd_ids=("MY-ETOH",), user_ccd_mmcif=user_ccd_etoh),
            ),
        ],
        design_bindings=[
            # Bind var_b (len 3) to CHAIN-LOCAL indices [1, 2, 4] of binder_1 AND binder_2!
            DesignBinding(var_id="var_b", var_indices=(0, 1, 2), chain_id="binder_1", residue_indices=(1, 2, 4)),
            DesignBinding(var_id="var_b", var_indices=(0, 1, 2), chain_id="binder_2", residue_indices=(1, 2, 4)),
        ],
        # Covalent polymer-ligand bond between target_fixed res 2 (CYS, 1-based) SG and lig_etoh res 1 C1
        bonded_atom_pairs=[(("target_fixed", 2, "SG"), ("lig_etoh", 1, "C1"))],
        token_buckets=[64, 128],
        msa_crop_size=128,
    )

    # State apo: only binder_single (5 res) using the same var_b (no ligands!)
    apo_state = StateInputSpec(
        state_id="apo",
        chains=[
            ProteinChainInput(chain_id="binder_solo", business_entity_id="binder", copy_index=1, sequence="GHIKL"),
        ],
        design_bindings=[
            DesignBinding(var_id="var_b", var_indices=(0, 1, 2), chain_id="binder_solo", residue_indices=(1, 2, 4)),
        ],
        token_buckets=[32, 64],
        msa_crop_size=128,
    )

    spec = ProblemInputSpec(
        states=[holo_state, apo_state],
        design_vars={"var_b": 3},
        aa_alphabet=custom_alpha,
        root_seed=42,
        init_mode="sequence",
        precision_policy=PrecisionPolicy.fp64_unit(),
    )
    prepared = prepare_problem(spec)

    # DesignSpace & init_vars check
    assert prepared.design_space.aa_alphabet == custom_alpha
    assert prepared.design_space.alphabet_digest == compute_alphabet_digest(custom_alpha)
    init_b = np.asarray(prepared.init_vars["var_b"])
    assert init_b.shape == (3, 20)
    assert init_b.dtype == np.float64
    # Inferred from binder_1[1,2,4] = "H", "I", "L" in custom_alpha!
    assert tuple(int(x) for x in np.argmax(init_b, axis=-1)) == (
        alpha_to_idx["H"],
        alpha_to_idx["I"],
        alpha_to_idx["L"],
    )

    # Check holo topology (4-axis separation, non-first chain offset, reversible af3_chain_id)
    topo_h = prepared.topology_maps["holo"]
    static_h = prepared.state_statics["holo"]
    masks_h = prepared.static_masks["holo"]

    assert topo_h.num_residues == 6 + 5 + 5  # 16 protein residues (ligands NOT on residue axis!)
    # Ligand token counts: ATP=31, CCO=3, MY-X7F=14, MY-ETOH=3 -> total tokens = 16 + 51 = 67
    assert topo_h.num_tokens == 16 + 31 + 3 + 14 + 3
    assert static_h.token_bucket == 128  # 67 -> bucket 128
    assert static_h.atom_bucket % 32 == 0 and static_h.atom_bucket >= 128
    assert [c.chain_id for c in topo_h.chains] == [
        "target_fixed", "binder_1", "binder_2", "lig_atp", "lig_smiles", "lig_x7f", "lig_etoh"
    ]
    assert [c.af3_chain_id for c in topo_h.chains] == ["A", "B", "C", "D", "E", "F", "G"]
    assert topo_h.chains[1].business_entity_id == "binder" and topo_h.chains[1].copy_index == 1
    assert topo_h.chains[2].business_entity_id == "binder" and topo_h.chains[2].copy_index == 2

    # Verify non-first chain-local offset conversion:
    # target_fixed: [0..6), binder_1: [6..11), binder_2: [11..16)
    expected_editable = np.zeros(16, dtype=bool)
    expected_editable[[6 + 1, 6 + 2, 6 + 4, 11 + 1, 11 + 2, 11 + 4]] = True
    assert np.array_equal(np.asarray(masks_h.editable_residue_mask), expected_editable)
    assert np.array_equal(np.asarray(masks_h.fixed_residue_mask), ~expected_editable)

    # Verify fixed_protein_aa is in custom_alpha order & editable slots are sentinel -1!
    fixed_aa = np.asarray(static_h.fixed_protein_aa)
    assert np.all(fixed_aa[expected_editable] == -1)
    assert fixed_aa[0] == alpha_to_idx["A"]
    assert fixed_aa[1] == alpha_to_idx["C"]
    assert fixed_aa[6] == alpha_to_idx["G"]  # binder_1 local 0
    assert fixed_aa[6 + 3] == alpha_to_idx["K"]  # binder_1 local 3
    assert fixed_aa[11] == alpha_to_idx["G"]  # binder_2 local 0

    # Verify ligand tokens have token_to_residue == -1
    tok_to_res = np.asarray(topo_h.token_to_residue)
    assert np.all(tok_to_res[:16] == np.arange(16))
    assert np.all(tok_to_res[16:] == -1)

    # Verify covalent polymer-ligand bond retained in static_h.bonded_atom_pairs & AF3BondArrays
    assert static_h.bonded_atom_pairs == ((("target_fixed", 2, "SG"), ("lig_etoh", 1, "C1")),)
    pl_mask = np.asarray(static_h.bonds.tokens_to_polymer_ligand_bonds.gather_mask)
    assert int(np.sum(np.all(pl_mask, axis=1))) == 1
    # Intra-ligand bonds present for ATP, CCO, MY-X7F, MY-ETOH
    ll_mask = np.asarray(static_h.bonds.tokens_to_ligand_ligand_bonds.gather_mask)
    assert int(np.sum(np.all(ll_mask, axis=1))) > 40

    # Verify apo state isolated (no ligands, bucket 32, zero userCCD leakage!)
    topo_a = prepared.topology_maps["apo"]
    static_a = prepared.state_statics["apo"]
    assert topo_a.num_residues == 5 and topo_a.num_tokens == 5
    assert static_a.token_bucket == 32
    assert static_a.user_ccd_mmcif is None
    assert len(static_a.ligands) == 0

    # CRITICAL: Verify ScopedCcd NEVER mutated upstream AF3 global base CCD dict!
    base_ccd = af3_ccd.Ccd(user_ccd=None)
    assert base_ccd.get("MY-X7F") is None
    assert base_ccd.get("MY-ETOH") is None
    scoped_h = ScopedCcd(user_ccd=static_h.user_ccd_mmcif)
    assert scoped_h.get("MY-X7F") is not None
    assert scoped_h.get("MY-ETOH") is not None
    assert af3_ccd.Ccd(user_ccd=None).get("MY-X7F") is None


# ---------------------------------------------------------------------------
# 2. Strict rejection of unsupported & invalid inputs
# ---------------------------------------------------------------------------

def test_reject_unsupported_inputs_and_binding_violations() -> None:
    """Explicitly reject nucleic acids, non-standard AAs, PTMs, waters, bad bindings, and bad bonds."""
    # Nucleic chain type rejected
    with pytest.raises(HallucinationLabError) as exc_rna:
        ProteinChainInput(chain_id="A", sequence="ACDEF", chain_type="rna")
    assert exc_rna.value.diagnostic.code == ErrorCode.CONTRACT

    # Non-standard AA (X, U, B, lowercase) rejected
    for bad_seq in ("ACXEF", "ACUEF", "ACBEF", "AcDEF"):
        with pytest.raises(HallucinationLabError) as exc_aa:
            ProteinChainInput(chain_id="A", sequence=bad_seq)
        assert exc_aa.value.diagnostic.code == ErrorCode.CONTRACT

    # PTMs / modifications rejected
    with pytest.raises(HallucinationLabError) as exc_ptm:
        ProteinChainInput(chain_id="A", sequence="ACDEF", ptms=[("SEP", 2)])
    assert exc_ptm.value.diagnostic.code == ErrorCode.CONTRACT

    # Unbound source slot rejected
    with pytest.raises(HallucinationLabError) as exc_unbound:
        prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s0",
                        chains=[ProteinChainInput(chain_id="A", sequence="ACDEF")],
                        design_bindings=[
                            DesignBinding(var_id="v0", var_indices=(0, 1), chain_id="A", residue_indices=(0, 1))
                        ],
                    )
                ],
                design_vars={"v0": 3},  # slot 2 is unbound!
            )
        )
    assert exc_unbound.value.diagnostic.code == ErrorCode.CONTRACT

    # Duplicate target residue across bindings rejected
    with pytest.raises(HallucinationLabError) as exc_dup:
        prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s0",
                        chains=[ProteinChainInput(chain_id="A", sequence="ACDEF")],
                        design_bindings=[
                            DesignBinding(var_id="v0", var_indices=(0,), chain_id="A", residue_indices=(2,)),
                            DesignBinding(var_id="v1", var_indices=(0,), chain_id="A", residue_indices=(2,)),
                        ],
                    )
                ],
                design_vars={"v0": 1, "v1": 1},
            )
        )
    assert exc_dup.value.diagnostic.code == ErrorCode.CONTRACT

    # Zero design vars rejected for run (allow_zero_design_vars=False), accepted for score (=True)
    score_state = StateInputSpec(
        state_id="s0",
        chains=[ProteinChainInput(chain_id="A", sequence="ACDEF")],
        msa_crop_size=64,
    )
    with pytest.raises(HallucinationLabError) as exc_zero:
        prepare_problem(ProblemInputSpec(states=[score_state], design_vars={}, allow_zero_design_vars=False))
    assert exc_zero.value.diagnostic.code == ErrorCode.CONTRACT

    prepared_score = prepare_problem(
        ProblemInputSpec(states=[score_state], design_vars={}, allow_zero_design_vars=True)
    )
    assert len(prepared_score.design_space.vars) == 0
    assert len(prepared_score.init_vars) == 0

    # Water ligand rejected (AF3 cleaning would drop it)
    with pytest.raises(HallucinationLabError) as exc_water:
        prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s0",
                        chains=[
                            ProteinChainInput(chain_id="A", sequence="ACDEF"),
                            LigandChainInput(chain_id="W", ligand_spec=LigandSpec(kind="ccd", ccd_ids=("HOH",))),
                        ],
                    )
                ],
                allow_zero_design_vars=True,
            )
        )
    assert exc_water.value.diagnostic.code == ErrorCode.CONTRACT

    # SMILES ligand covalent bond rejected
    with pytest.raises(HallucinationLabError) as exc_smiles_bond:
        prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s0",
                        chains=[
                            ProteinChainInput(chain_id="A", sequence="ACDEF"),
                            LigandChainInput(chain_id="L", ligand_spec=LigandSpec(kind="smiles", smiles="CCO")),
                        ],
                        bonded_atom_pairs=[(("A", 2, "SG"), ("L", 1, "C1"))],
                    )
                ],
                allow_zero_design_vars=True,
            )
        )
    assert exc_smiles_bond.value.diagnostic.code == ErrorCode.CONTRACT

    # Polymer-polymer bond rejected (AF3 drops them)
    with pytest.raises(HallucinationLabError) as exc_pp_bond:
        prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s0",
                        chains=[
                            ProteinChainInput(chain_id="A", sequence="ACDEF"),
                            ProteinChainInput(chain_id="B", sequence="GHIKL"),
                        ],
                        bonded_atom_pairs=[(("A", 2, "SG"), ("B", 1, "CA"))],
                    )
                ],
                allow_zero_design_vars=True,
            )
        )
    assert exc_pp_bond.value.diagnostic.code == ErrorCode.CONTRACT

    # Non-existent atom in bonded_atom_pairs rejected
    with pytest.raises(HallucinationLabError) as exc_bad_atom:
        prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s0",
                        chains=[
                            ProteinChainInput(chain_id="A", sequence="ACDEF"),
                            LigandChainInput(
                                chain_id="L",
                                ligand_spec=LigandSpec(
                                    kind="user_ccd",
                                    ccd_ids=("MY-ETOH",),
                                    user_ccd_mmcif=_load_fixture("user_ccd_myetoh.cif"),
                                ),
                            ),
                        ],
                        bonded_atom_pairs=[(("A", 1, "SG"), ("L", 1, "C1"))],  # res 1 is ALA, has no SG!
                    )
                ],
                allow_zero_design_vars=True,
            )
        )
    assert exc_bad_atom.value.diagnostic.code == ErrorCode.CONTRACT

    # Conflicting user_ccd definitions rejected
    with pytest.raises(HallucinationLabError) as exc_conflict:
        prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s0",
                        chains=[
                            ProteinChainInput(chain_id="A", sequence="ACDEF"),
                            LigandChainInput(
                                chain_id="L1",
                                ligand_spec=LigandSpec(
                                    kind="user_ccd",
                                    ccd_ids=("MY-X7F",),
                                    user_ccd_mmcif=_load_fixture("user_ccd_myx7f.cif"),
                                ),
                            ),
                            LigandChainInput(
                                chain_id="L2",
                                ligand_spec=LigandSpec(
                                    kind="user_ccd",
                                    ccd_ids=("MY-X7F",),
                                    user_ccd_mmcif=_load_fixture("user_ccd_myx7f_conflict.cif"),
                                ),
                            ),
                        ],
                    )
                ],
                allow_zero_design_vars=True,
            )
        )
    assert exc_conflict.value.diagnostic.code == ErrorCode.CONTRACT


# ---------------------------------------------------------------------------
# 3. All 8 MSA Scenarios, Query Provenance, Raw Profile, Zero-Leakage Mask & AF3 Parity
# ---------------------------------------------------------------------------

def test_msa_all_8_scenarios_and_query_provenance_and_raw_profile() -> None:
    """Cover PR1 4.3 all 8 MSA scenarios, exact is_query_cell, and raw profile/deletion_mean=sum/Nc."""
    seq_fix = "ACDEFG"
    seq_des = "GHIKLM"

    # Unpaired MSA for seq_fix:
    # - row 0: query ACDEFG (del=0)
    # - row 1: homolog IDENTICAL to query! (MUST NOT be tagged is_query_cell!)
    # - row 2: homolog with insertions (lowercase) -> del = [0, 2, 0, 1, 0, 3]
    a3m_fix_unpaired = (
        ">query\nACDEFG\n"
        ">hom_identical_to_query\nACDEFG\n"
        ">hom_with_ins\nAaaCDbEFcccW\n"
    )
    # Paired MSA for seq_fix (UniProt species ECOLI and HUMAN)
    a3m_fix_paired = (
        ">query\nACDEFG\n"
        ">sp|P00001|F1_ECOLI\nAYDEFG\n"
        ">sp|P00002|F2_HUMAN\nACWEFG\n"
    )
    a3m_des_unpaired = (
        ">query\nGHIKLM\n"
        ">hom_d1\nGHaIKLW\n"
        ">hom_d2\nG-IKWM\n"
    )
    a3m_des_paired = (
        ">query\nGHIKLM\n"
        ">sp|Q00001|D1_ECOLI\nGHVKLN\n"
        ">sp|Q00002|D2_HUMAN\nGHIKLM\n"  # paired homolog IDENTICAL to query!
    )

    # (1) All Query-only single chain -> need_msa_pairing=False -> num_alignments == 2, both rows is_query_cell!
    p1 = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s1",
                    chains=[ProteinChainInput(chain_id="A", sequence=seq_des)],
                    design_bindings=[DesignBinding(var_id="v", var_indices=(0, 1), chain_id="A", residue_indices=(0, 1))],
                    msa_crop_size=32,
                )
            ],
            design_vars={"v": 2},
        )
    )
    msa1 = p1.state_statics["s1"].background_msa
    assert msa1.need_msa_pairing is False
    assert int(msa1.num_alignments) == 2
    assert bool(np.all(np.asarray(msa1.is_query_cell)[:2, :6]))
    assert not bool(np.any(np.asarray(msa1.is_query_cell)[2:, :]))
    assert np.allclose(np.asarray(msa1.effective_unpaired_depth)[:6], 1.0)
    assert np.allclose(np.asarray(msa1.static_deletion_mean)[:6], 0.0)

    # (2) Only fixed protein has MSA, (3) Only designed protein has MSA, (4) All proteins have MSA
    for case_name, u_fix, p_fix, u_des, p_des in [
        ("only_fixed", a3m_fix_unpaired, "", "", ""),
        ("only_design", "", "", a3m_des_unpaired, ""),
        ("all_msa_paired_dedup", a3m_fix_unpaired, a3m_fix_paired, a3m_des_unpaired, a3m_des_paired),
        ("all_msa_paired_nodedup", a3m_fix_unpaired, a3m_fix_paired, a3m_des_unpaired, a3m_des_paired),
    ]:
        resolve_overlaps = case_name != "all_msa_paired_nodedup"
        prep = prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id=case_name,
                        chains=[
                            ProteinChainInput(
                                chain_id="fix",
                                business_entity_id="fix",
                                sequence=seq_fix,
                                unpaired_msa=u_fix,
                                paired_msa=p_fix,
                            ),
                            ProteinChainInput(
                                chain_id="des",
                                business_entity_id="des",
                                sequence=seq_des,
                                unpaired_msa=u_des,
                                paired_msa=p_des,
                            ),
                        ],
                        design_bindings=[
                            DesignBinding(var_id="v", var_indices=(0, 1), chain_id="des", residue_indices=(0, 2))
                        ],
                        resolve_msa_overlaps=resolve_overlaps,
                        msa_crop_size=64,
                    )
                ],
                design_vars={"v": 2},
            )
        )
        msa = prep.state_statics[case_name].background_msa
        assert msa.need_msa_pairing is True
        qcell = np.asarray(msa.is_query_cell)
        rows = np.asarray(msa.static_rows)
        n_aln = int(msa.num_alignments)

        if case_name == "all_msa_paired_dedup":
            # Paired has 3 rows: row 0 = query (is_query_cell True on both chains),
            # row 1 = ECOLI pair, row 2 = HUMAN pair (even though HUMAN des == GHIKLM, is_query_cell MUST BE FALSE!).
            assert bool(np.all(qcell[0, :12]))
            assert not bool(np.any(qcell[1:3, :12])), "Identical-sequence paired homolog must NOT be tagged as query!"
            # With resolve_msa_overlaps=True, unpaired row 0 AND hom_identical_to_query on fix both match query -> deduped!
            # Remaining unpaired on fix: hom_with_ins (1 row); on des: hom_d1, hom_d2 (2 rows) -> max_u = 2 -> total = 3 + 2 = 5!
            assert n_aln == 5
            assert not bool(np.any(qcell[3:n_aln, :12])), "No query rows remain in unpaired after dedup!"
            # Verify RAW unpaired depth & deletion_mean = sum / N_c (BEFORE pairing/dedup!):
            # fix unpaired raw depth N_c = 3; del col 1 has 2 (aa), col 3 has 1 (b), col 5 has 3 (ccc).
            # deletion_mean = [0, 2/3, 0, 1/3, 0, 3/3] (NOT divided by N_c - 1 = 2!).
            assert np.allclose(np.asarray(msa.effective_unpaired_depth)[:6], 3.0)
            expected_del_fix = np.array([0.0, 2.0 / 3.0, 0.0, 1.0 / 3.0, 0.0, 1.0], dtype=np.float32)
            assert np.allclose(np.asarray(msa.static_deletion_mean)[:6], expected_del_fix, atol=1e-7)
            # Check raw unpaired homolog counts on fix col 0: rows 1..2 both have A (idx 0) -> count 2!
            assert np.asarray(msa.static_homolog_profile_counts)[0, AF3_AA_TO_INDEX["A"]] == 2.0
            # Check des unpaired raw depth N_c = 3; col 2 has a (del=1) -> del_mean = 1/3!
            assert np.allclose(np.asarray(msa.effective_unpaired_depth)[6:12], 3.0)
            assert np.isclose(np.asarray(msa.static_deletion_mean)[6 + 2], 1.0 / 3.0, atol=1e-7)
            # Check des col 1 homolog counts: row 1=H, row 2=- (GAP=21)
            assert np.asarray(msa.static_homolog_profile_counts)[6 + 1, AF3_AA_TO_INDEX["H"]] == 1.0
            assert np.asarray(msa.static_homolog_profile_counts)[6 + 1, AF3_GAP_IDX] == 1.0
        elif case_name == "all_msa_paired_nodedup":
            # Without overlap dedup: paired (3 rows) + unpaired (3 rows: query at row 3 + 2 homologs at rows 4..5) = 6 rows!
            assert n_aln == 6
            # Query cells MUST be row 0 (paired query) AND row 3 (unpaired query), and NEVER row 2 (HUMAN identical homolog)
            # and NEVER row 4 (fix hom_identical_to_query)!
            assert bool(np.all(qcell[0, :12]))
            assert bool(np.all(qcell[3, :12]))
            assert not bool(np.any(qcell[[1, 2, 4, 5], :12]))
            assert rows.shape == (64, 12)
        elif case_name == "only_fixed":
            # fix has homologs, des is query-only
            assert np.allclose(np.asarray(msa.effective_unpaired_depth)[:6], 3.0)
            assert np.allclose(np.asarray(msa.effective_unpaired_depth)[6:12], 1.0)
        elif case_name == "only_design":
            assert np.allclose(np.asarray(msa.effective_unpaired_depth)[:6], 1.0)
            assert np.allclose(np.asarray(msa.effective_unpaired_depth)[6:12], 3.0)

    # (7) Multi-state different MSA & (6) Multi-chain mixed with ligand
    prep_ms = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="with_msa",
                    chains=[
                        ProteinChainInput(chain_id="A", sequence=seq_des, unpaired_msa=a3m_des_unpaired),
                        LigandChainInput(chain_id="L", ligand_spec=LigandSpec(kind="ccd", ccd_ids=("MG",))),
                    ],
                    design_bindings=[DesignBinding(var_id="v", var_indices=(0, 1), chain_id="A", residue_indices=(0, 1))],
                    msa_crop_size=32,
                ),
                StateInputSpec(
                    state_id="query_only",
                    chains=[
                        ProteinChainInput(chain_id="A", sequence=seq_des, unpaired_msa=""),
                    ],
                    design_bindings=[DesignBinding(var_id="v", var_indices=(0, 1), chain_id="A", residue_indices=(0, 1))],
                    msa_crop_size=32,
                ),
            ],
            design_vars={"v": 2},
        )
    )
    msa_w = prep_ms.state_statics["with_msa"].background_msa
    msa_q = prep_ms.state_statics["query_only"].background_msa
    assert np.allclose(np.asarray(msa_w.effective_unpaired_depth)[:6], 3.0)
    assert np.allclose(np.asarray(msa_q.effective_unpaired_depth)[:6], 1.0)
    # Ligand token 6: profile == one_hot(21, 31), is_query_cell == False, rows == 21
    assert np.asarray(msa_w.static_homolog_profile_counts)[6, AF3_GAP_IDX] == 1.0
    assert not bool(np.any(np.asarray(msa_w.is_query_cell)[:, 6]))
    assert bool(np.all(np.asarray(msa_w.static_rows)[: int(msa_w.num_alignments), 6] == AF3_GAP_IDX))


def test_msa_mask_zero_leakage_including_pairing_dedup_and_positive_control() -> None:
    """Randomizing masked columns (residues + deletions) produces exact 0 diff; unmasked change triggers >0 diff."""
    seq_a = "ACDEFG"
    seq_b = "GHIKLM"
    # Mask columns 1 (fixed) and 4 (editable) on chain A! (Orthogonal to editable_residue_mask!)
    hom_mask_a = [True, False, True, True, False, True]

    def _build_with_msa(u_a: str, p_a: str, hom_a: list[bool]):
        return prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s",
                        chains=[
                            ProteinChainInput(
                                chain_id="A",
                                sequence=seq_a,
                                unpaired_msa=u_a,
                                paired_msa=p_a,
                                homolog_site_mask=hom_a,
                            ),
                            ProteinChainInput(
                                chain_id="B",
                                sequence=seq_b,
                                unpaired_msa=">q\nGHIKLM\n>h1\nGHVKLM\n",
                                paired_msa=">q\nGHIKLM\n>sp|Q00001|B1_ECOLI\nGHVKLM\n",
                            ),
                        ],
                        design_bindings=[
                            DesignBinding(var_id="v", var_indices=(0, 1), chain_id="A", residue_indices=(3, 4))
                        ],
                        resolve_msa_overlaps=True,
                        msa_crop_size=64,
                    )
                ],
                design_vars={"v": 2},
            )
        ).state_statics["s"].background_msa

    # Version 1 vs Version 2: randomize BOTH uppercase residues AND lowercase insertions at masked cols 1 and 4!
    u_a_1 = ">q\nACDEFG\n>h1\nAaaaWDEbbbKG\n>h2\nACDEYG\n"
    p_a_1 = ">q\nACDEFG\n>sp|P00001|A1_ECOLI\nAzzQDEyyPG\n"

    u_a_2 = ">q\nACDEFG\n>h1\nARDEqMG\n>h2\nAiiMDEjjjHG\n"
    p_a_2 = ">q\nACDEFG\n>sp|P00001|A1_ECOLI\nAKDEWG\n"

    msa_1 = _build_with_msa(u_a_1, p_a_1, hom_mask_a)
    msa_2 = _build_with_msa(u_a_2, p_a_2, hom_mask_a)

    # NEGATIVE CONTROL (masked cols randomized): EXACT bit-for-bit equality across ALL MSA fields!
    assert msa_1.msa_digest == msa_2.msa_digest
    assert int(msa_1.num_alignments) == int(msa_2.num_alignments)
    assert np.array_equal(np.asarray(msa_1.static_rows), np.asarray(msa_2.static_rows))
    assert np.array_equal(np.asarray(msa_1.deletion_matrix), np.asarray(msa_2.deletion_matrix))
    assert np.array_equal(np.asarray(msa_1.is_query_cell), np.asarray(msa_2.is_query_cell))
    assert np.array_equal(
        np.asarray(msa_1.static_homolog_profile_counts),
        np.asarray(msa_2.static_homolog_profile_counts),
    )
    assert np.array_equal(
        np.asarray(msa_1.effective_unpaired_depth),
        np.asarray(msa_2.effective_unpaired_depth),
    )
    assert np.array_equal(
        np.asarray(msa_1.static_deletion_mean),
        np.asarray(msa_2.static_deletion_mean),
    )
    # Masked cols 1 and 4 MUST have query-only profile semantics (eff_depth == 1, counts == 0, del_mean == 0)
    for col in (1, 4):
        assert float(np.asarray(msa_1.effective_unpaired_depth)[col]) == 1.0
        assert float(np.sum(np.asarray(msa_1.static_homolog_profile_counts)[col])) == 0.0
        assert float(np.asarray(msa_1.static_deletion_mean)[col]) == 0.0

    # POSITIVE CONTROL: perturbing an UNMASKED column (col 2) MUST change rows & profile!
    u_a_pos = ">q\nACDEFG\n>h1\nAaaaWWEbbbKG\n>h2\nACWEYG\n"
    msa_pos = _build_with_msa(u_a_pos, p_a_1, hom_mask_a)
    assert msa_pos.msa_digest != msa_1.msa_digest
    assert not np.array_equal(
        np.asarray(msa_pos.static_homolog_profile_counts)[2],
        np.asarray(msa_1.static_homolog_profile_counts)[2],
    )

    # FULL-CHAIN MASK NEGATIVE CONTROL: all-False homolog_site_mask on chain A must NOT affect chain B pairing!
    msa_all_masked = _build_with_msa(u_a_1, p_a_1, [False] * 6)
    msa_empty_a = _build_with_msa("", "", [True] * 6)
    assert msa_all_masked.msa_digest == msa_empty_a.msa_digest
    assert np.array_equal(np.asarray(msa_all_masked.static_rows), np.asarray(msa_empty_a.static_rows))


def test_short_chain_len_le_4_not_silently_dropped_d4() -> None:
    """Short chains (len <= 4) with user MSA/Template must NOT be silently dropped."""
    tpl_cif = _load_fixture("template_helix_6res.cif")
    prep = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="short4",
                    chains=[
                        ProteinChainInput(
                            chain_id="A",
                            sequence="ACDE",
                            unpaired_msa=">q\nACDE\n>h1\nAYDW\n>h2\nAaaCDbE\n",
                            templates=[TemplateInputSpec(mmcif=tpl_cif, query_to_template_map={0: 0, 1: 1, 2: 2, 3: 3})],
                        )
                    ],
                    design_bindings=[DesignBinding(var_id="v", var_indices=(0,), chain_id="A", residue_indices=(1,))],
                    msa_crop_size=32,
                )
            ],
            design_vars={"v": 1},
        )
    )
    st = prep.state_statics["short4"]
    masks = prep.static_masks["short4"]
    assert np.allclose(np.asarray(st.background_msa.effective_unpaired_depth)[:4], 3.0)
    assert int(st.background_msa.num_alignments) >= 3
    assert bool(np.all(np.asarray(masks.template_residue_mask)))
    assert int(np.sum(np.asarray(st.templates.atom_mask))) > 10


# ---------------------------------------------------------------------------
# 4. Per-Chain Isolated Templates, ReferenceStructure Isolation & Official AF3 Parity
# ---------------------------------------------------------------------------

def test_per_chain_template_isolation_and_reference_structure_isolation() -> None:
    """Identical-sequence chains get distinct templates; cross-state templates isolated; ReferenceStructure never enters templates."""
    tpl1_cif = _load_fixture("template_helix_6res.cif")
    tpl2_cif = _load_fixture("template_beta_6res.cif")
    invalid_2c_cif = _load_fixture("template_two_chain_invalid.cif")

    # Multi-chain template mmCIF explicitly rejected
    with pytest.raises(HallucinationLabError) as exc_2c:
        prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="bad",
                        chains=[
                            ProteinChainInput(
                                chain_id="A",
                                sequence="ACDEFG",
                                templates=[TemplateInputSpec(mmcif=invalid_2c_cif, query_to_template_map={0: 0})],
                            )
                        ],
                    )
                ],
                allow_zero_design_vars=True,
            )
        )
    assert exc_2c.value.diagnostic.code == ErrorCode.CONTRACT

    # Two chains with IDENTICAL sequence "ACDEFG": chain A gets tpl1 (partial map), chain B gets [tpl2, tpl1] (multi-template)!
    # Plus ReferenceStructure in state 1, changed in a second run -> 0.0 diff in templates/MSA/bonds!
    def _prep_with_ref(ref_coords: np.ndarray):
        return prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s1",
                        chains=[
                            ProteinChainInput(
                                chain_id="A",
                                business_entity_id="ent_a",
                                sequence="ACDEFG",
                                templates=[
                                    TemplateInputSpec.from_indices(tpl1_cif, [0, 1, 2], [0, 1, 2]),
                                ],
                            ),
                            ProteinChainInput(
                                chain_id="B",
                                business_entity_id="ent_b",
                                sequence="ACDEFG",  # IDENTICAL sequence to A!
                                templates=[
                                    TemplateInputSpec.from_indices(tpl2_cif, [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]),
                                    TemplateInputSpec.from_indices(tpl1_cif, [2, 3, 4], [2, 3, 4]),
                                ],
                            ),
                        ],
                        design_bindings=[DesignBinding(var_id="v", var_indices=(0,), chain_id="A", residue_indices=(0,))],
                        reference_structures={
                            "native": ReferenceStructure(
                                name="native",
                                coordinates=ref_coords,
                                atom_mask=np.ones((12,), dtype=bool),
                                token_indices=np.arange(12, dtype=np.int32),
                            )
                        },
                        max_templates=4,
                        msa_crop_size=32,
                    ),
                    StateInputSpec(
                        state_id="s2",
                        chains=[
                            ProteinChainInput(
                                chain_id="A",
                                sequence="ACDEFG",
                                templates=[],  # No templates in state 2!
                            )
                        ],
                        design_bindings=[DesignBinding(var_id="v", var_indices=(0,), chain_id="A", residue_indices=(0,))],
                        max_templates=4,
                        msa_crop_size=32,
                    ),
                ],
                design_vars={"v": 1},
            )
        )

    p_ref1 = _prep_with_ref(np.zeros((12, 3), dtype=np.float32))
    p_ref2 = _prep_with_ref(np.full((12, 3), 99.5, dtype=np.float32))

    tpl_s1 = p_ref1.state_statics["s1"].templates
    tpl_s2 = p_ref1.state_statics["s2"].templates
    masks_s1 = p_ref1.static_masks["s1"]
    masks_s2 = p_ref1.static_masks["s2"]

    # Chain A has partial template on residues 0..2 ONLY; Chain B has full template on 0..5 (tokens 6..11)!
    assert np.array_equal(
        np.asarray(masks_s1.template_residue_mask),
        np.array([True, True, True, False, False, False, True, True, True, True, True, True]),
    )
    # Chain A template[0] coords != Chain B template[0] coords (NO sequence-keyed cross-chain bleed!)
    pos_a0 = np.asarray(tpl_s1.atom_positions)[0, 0:3]
    pos_b0 = np.asarray(tpl_s1.atom_positions)[0, 6:9]
    assert float(np.max(np.abs(pos_a0 - pos_b0))) > 5.0
    # Chain B has 2nd template populated at slot 1 on tokens 8..10, while Chain A slot 1 is empty!
    assert bool(np.any(np.asarray(tpl_s1.atom_mask)[1, 8:11]))
    assert not bool(np.any(np.asarray(tpl_s1.atom_mask)[1, 0:6]))
    # State 2 has ZERO template coordinates
    assert not bool(np.any(np.asarray(masks_s2.template_residue_mask)))
    assert not bool(np.any(np.asarray(tpl_s2.atom_mask)))

    # ReferenceStructure isolation: changing ReferenceStructure produces EXACT 0.0 diff in templates & MSA!
    tpl_s1_ref2 = p_ref2.state_statics["s1"].templates
    assert np.array_equal(np.asarray(tpl_s1.aatype), np.asarray(tpl_s1_ref2.aatype))
    assert np.array_equal(np.asarray(tpl_s1.atom_positions), np.asarray(tpl_s1_ref2.atom_positions))
    assert np.array_equal(np.asarray(tpl_s1.atom_mask), np.asarray(tpl_s1_ref2.atom_mask))
    assert p_ref1.state_statics["s1"].background_msa.msa_digest == p_ref2.state_statics["s1"].background_msa.msa_digest
    assert (
        p_ref1.state_statics["s1"].reference_structures["native"].reference_digest
        != p_ref2.state_statics["s1"].reference_structures["native"].reference_digest
    )


def test_official_af3_parity_msa_templates_bonds_on_heterodimer_with_ligand() -> None:
    """Bit-for-bit parity with official AF3 WholePdbPipeline on compatible len>=5 heterodimer + ATP."""
    tpl1_cif = _load_fixture("template_helix_6res.cif")
    seq_a = "ACDEFG"
    seq_b = "GHIKLM"
    u_a = ">q\nACDEFG\n>h1\nAYDEFG\n>h2\nAaaCDbEFG\n"
    p_a = ">q\nACDEFG\n>sp|P00001|A1_ECOLI\nAYDEFG\n"
    u_b = ">q\nGHIKLM\n>h1\nGHVKLM\n"
    p_b = ">q\nGHIKLM\n>sp|Q00001|B1_ECOLI\nGHVKLM\n"

    # Official AF3 WholePdbPipeline run
    fold_in = folding_input.Input(
        name="parity_test",
        chains=[
            folding_input.ProteinChain(
                id="A",
                sequence=seq_a,
                ptms=[],
                unpaired_msa=u_a,
                paired_msa=p_a,
                templates=[folding_input.Template(mmcif=tpl1_cif, query_to_template_map={0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5})],
            ),
            folding_input.ProteinChain(
                id="B",
                sequence=seq_b,
                ptms=[],
                unpaired_msa=u_b,
                paired_msa=p_b,
                templates=[],
            ),
            folding_input.Ligand(id="C", ccd_ids=["ATP"]),
        ],
        rng_seeds=[7],
    )
    af3_pipe = af3_pipeline.WholePdbPipeline(
        config=af3_pipeline.WholePdbPipeline.Config(
            buckets=[64],
            msa_crop_size=64,
            max_templates=4,
            resolve_msa_overlaps=True,
        )
    )
    ccd = af3_ccd.Ccd(user_ccd=None)
    af3_batch = af3_pipe.process_item(fold_in, random_state=np.random.RandomState(7), ccd=ccd, random_seed=7)

    # Our InputPrepare run
    prep = InputPrepare().prepare(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="parity",
                    chains=[
                        ProteinChainInput(
                            chain_id="A",
                            sequence=seq_a,
                            unpaired_msa=u_a,
                            paired_msa=p_a,
                            templates=[TemplateInputSpec(mmcif=tpl1_cif, query_to_template_map={0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5})],
                        ),
                        ProteinChainInput(chain_id="B", sequence=seq_b, unpaired_msa=u_b, paired_msa=p_b, templates=[]),
                        LigandChainInput(chain_id="C", ligand_spec=LigandSpec(kind="ccd", ccd_ids=("ATP",))),
                    ],
                    token_buckets=[64],
                    msa_crop_size=64,
                    max_templates=4,
                    resolve_msa_overlaps=True,
                    feature_seed=7,
                )
            ],
            allow_zero_design_vars=True,
        )
    )
    st = prep.state_statics["parity"]
    msa = st.background_msa

    af3_typed = feat_batch.Batch.from_data_dict(af3_batch)

    # Exact bit-for-bit parity on MSA rows, mask, deletion_matrix, num_alignments, and float32 deletion_mean
    # (AF3 data3.get_profile_features returns np.mean(..., axis=0) in float64; our contract stores float32.)
    assert np.array_equal(np.asarray(msa.static_rows), af3_typed.msa.rows)
    assert np.array_equal(np.asarray(msa.msa_mask), af3_typed.msa.mask)
    assert np.array_equal(np.asarray(msa.deletion_matrix), af3_typed.msa.deletion_matrix)
    assert int(msa.num_alignments) == int(af3_typed.msa.num_alignments)
    assert np.array_equal(
        np.asarray(msa.static_deletion_mean),
        np.asarray(af3_typed.msa.deletion_mean, dtype=np.float32),
    )
    assert np.allclose(np.asarray(msa.static_deletion_mean), af3_typed.msa.deletion_mean, atol=1e-7, rtol=0.0)
    # Confirm insertion-only query duplicate h2=AaaCDbEFG was deduped by BOTH AF3 and InputPrepare (num_alignments==2),
    # while its insertions STILL entered deletion_mean = [0, 2/3, 0, 1/3, 0, 0] via raw unpaired MSA!
    assert int(msa.num_alignments) == 2
    assert np.isclose(float(np.asarray(msa.static_deletion_mean)[1]), 2.0 / 3.0, atol=1e-7)

    # Exact parity on profile reconstructed from query + static_homolog_profile_counts / effective_unpaired_depth
    q_one_hot = np.zeros((64, 31), dtype=np.float32)
    for idx, ch in enumerate(seq_a + seq_b):
        q_one_hot[idx, AF3_AA_TO_INDEX[ch]] = 1.0
    recon_profile = (q_one_hot + np.asarray(msa.static_homolog_profile_counts)) / np.asarray(msa.effective_unpaired_depth)[:, None]
    assert np.allclose(recon_profile, af3_typed.msa.profile, atol=1e-7, rtol=0.0)

    # Exact bit-for-bit parity on Templates
    assert np.array_equal(np.asarray(st.templates.aatype), af3_typed.templates.aatype)
    assert np.array_equal(np.asarray(st.templates.atom_positions), af3_typed.templates.atom_positions)
    assert np.array_equal(np.asarray(st.templates.atom_mask), af3_typed.templates.atom_mask)

    # Exact bit-for-bit parity on residue_index, token_index, token_mask, and intra-ligand bonds
    assert np.array_equal(np.asarray(st.residue_index), af3_typed.token_features.residue_index)
    assert np.array_equal(np.asarray(st.token_index), af3_typed.token_features.token_index)
    assert np.array_equal(np.asarray(st.token_mask_padded), af3_typed.token_features.mask)
    assert np.array_equal(
        np.asarray(st.bonds.tokens_to_ligand_ligand_bonds.gather_idxs),
        af3_typed.ligand_ligand_bond_info.tokens_to_ligand_ligand_bonds.gather_idxs,
    )
    assert np.array_equal(
        np.asarray(st.bonds.tokens_to_ligand_ligand_bonds.gather_mask),
        af3_typed.ligand_ligand_bond_info.tokens_to_ligand_ligand_bonds.gather_mask,
    )
    assert np.array_equal(
        np.asarray(st.bonds.tokens_to_ligand_ligand_bonds.input_shape),
        af3_typed.ligand_ligand_bond_info.tokens_to_ligand_ligand_bonds.input_shape,
    )


def test_init_modes_random_sequence_explicit_and_af3_pipeline_options_validation() -> None:
    """Verify random/sequence/explicit init modes (with custom alphabet) and af3_pipeline_options validation."""
    import datetime

    custom_alpha = tuple(reversed(AA_ALPHABET_AF3))
    base_state = StateInputSpec(
        state_id="s0",
        chains=[ProteinChainInput(chain_id="A", sequence="ACDEFG")],
        design_bindings=[DesignBinding(var_id="v", var_indices=(0, 1, 2), chain_id="A", residue_indices=(0, 1, 2))],
        token_buckets=[16],
        msa_crop_size=32,
        conformer_max_iterations=50,
        ref_max_modified_date=datetime.date(2021, 9, 30),
        drop_ligand_leaving_atoms=True,
        fix_standalone_glycans=False,
    )

    # (1) random mode determinism under root_seed
    p_rand_a = prepare_problem(
        ProblemInputSpec(states=[base_state], design_vars={"v": 3}, aa_alphabet=custom_alpha, root_seed=42, init_mode="random")
    )
    p_rand_b = prepare_problem(
        ProblemInputSpec(states=[base_state], design_vars={"v": 3}, aa_alphabet=custom_alpha, root_seed=42, init_mode="random")
    )
    p_rand_c = prepare_problem(
        ProblemInputSpec(states=[base_state], design_vars={"v": 3}, aa_alphabet=custom_alpha, root_seed=43, init_mode="random")
    )
    assert np.array_equal(np.asarray(p_rand_a.init_vars["v"]), np.asarray(p_rand_b.init_vars["v"]))
    assert not np.array_equal(np.asarray(p_rand_a.init_vars["v"]), np.asarray(p_rand_c.init_vars["v"]))
    assert p_rand_a.state_statics["s0"].af3_pipeline_options["conformer_max_iterations"] == 50
    assert p_rand_a.state_statics["s0"].af3_pipeline_options["ref_max_modified_date"] == "2021-09-30"

    # (2) sequence mode encodes in custom_alpha index space
    p_seq = prepare_problem(
        ProblemInputSpec(
            states=[base_state],
            design_vars={"v": 3},
            aa_alphabet=custom_alpha,
            init_mode="sequence",
            init_sequences={"v": "WYA"},
            init_sequence_logit=4.0,
        )
    )
    v_seq = np.asarray(p_seq.init_vars["v"])
    assert v_seq.shape == (3, 20)
    expected_argmax = [custom_alpha.index(ch) for ch in "WYA"]
    assert list(np.argmax(v_seq, axis=-1)) == expected_argmax
    assert np.isclose(v_seq[0, expected_argmax[0]], 4.0)

    # (3) explicit mode preserves exact float logits
    explicit_arr = np.arange(60, dtype=np.float32).reshape(3, 20) * 0.1
    p_exp = prepare_problem(
        ProblemInputSpec(
            states=[base_state],
            design_vars={"v": 3},
            aa_alphabet=custom_alpha,
            init_mode="explicit",
            init_vars={"v": explicit_arr},
        )
    )
    assert np.array_equal(np.asarray(p_exp.init_vars["v"]), explicit_arr)

    # (4) Invalid af3_pipeline_options rejected with ErrorCode.CONTRACT
    bad_iter_state = StateInputSpec(
        state_id="s0",
        chains=[ProteinChainInput(chain_id="A", sequence="ACDEFG")],
        design_bindings=[DesignBinding(var_id="v", var_indices=(0,), chain_id="A", residue_indices=(0,))],
        conformer_max_iterations=0,
    )
    with pytest.raises(HallucinationLabError) as exc_iter:
        prepare_problem(ProblemInputSpec(states=[bad_iter_state], design_vars={"v": 1}))
    assert exc_iter.value.diagnostic.code == ErrorCode.CONTRACT

    bad_date_state = StateInputSpec(
        state_id="s0",
        chains=[ProteinChainInput(chain_id="A", sequence="ACDEFG")],
        design_bindings=[DesignBinding(var_id="v", var_indices=(0,), chain_id="A", residue_indices=(0,))],
        ref_max_modified_date="not-a-date",
    )
    with pytest.raises(HallucinationLabError) as exc_date:
        prepare_problem(ProblemInputSpec(states=[bad_date_state], design_vars={"v": 1}))
    assert exc_date.value.diagnostic.code == ErrorCode.CONTRACT


def test_static_layer_boundaries_and_no_global_af3_monkeypatch() -> None:
    """AST hygiene: core/inputs.py and core/features.py obey dependency direction and never monkeypatch AF3."""
    import ast

    pkg_core = Path(__file__).resolve().parents[2] / "src" / "hallucination_lab" / "core"
    forbidden_prefixes = (
        "hallucination_lab.api",
        "hallucination_lab.cli",
        "hallucination_lab.runtime",
        "hallucination_lab.storage",
        "hallucination_lab.reports",
    )
    for filename in ("inputs.py", "features.py"):
        src_path = pkg_core / filename
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), f"Forbidden import {alias.name} in {filename}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), f"Forbidden import {node.module} in {filename}"
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
                        assert not target.value.id.startswith("af3_"), (
                            f"Global AF3 module mutation detected in {filename}: {target.value.id}.{target.attr}"
                        )
        raw_src = src_path.read_text(encoding="utf-8")
        for forbidden_tok in ("/home/", "/Users/", "private/", "work/M3"):
            assert forbidden_tok not in raw_src, f"Private path token {forbidden_tok!r} leaked in {filename}"


def _assert_readonly_ndarray(arr: object, label: str) -> None:
    """Assert ``arr`` is a read-only np.ndarray whose in-place writes raise ValueError."""
    assert isinstance(arr, np.ndarray), f"{label} must be np.ndarray, got {type(arr).__name__}"
    assert not arr.flags.writeable, f"{label} must have writeable=False"
    fill_val = False if arr.dtype == np.dtype(bool) else 0
    with pytest.raises(ValueError, match="read-only"):
        arr[...] = fill_val
    if arr.size > 0:
        with pytest.raises(ValueError, match="read-only"):
            arr.flat[0] = fill_val


def test_tier0_readonly_numpy_boundaries_no_aliasing_and_inplace_write_rejection() -> None:
    """Tier 0 arrays & nested records are independent readonly copies; caller mutation cannot alias."""
    tpl_cif = _load_fixture("template_helix_6res.cif")
    user_ccd_etoh = _load_fixture("user_ccd_myetoh.cif")

    # Caller-owned writable NumPy buffers passed across public Tier 0 input boundaries
    caller_coords = np.arange(6 * 3, dtype=np.float32).reshape(6, 3) * 0.25
    caller_mask = np.array([True, True, True, False, True, True], dtype=bool)
    caller_tok_idx = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    caller_init_v = np.linspace(-1.0, 1.0, 2 * 20, dtype=np.float32).reshape(2, 20)
    caller_hom_mask = np.array([True, False, True, True, True, True], dtype=bool)

    caller_coords_snap = caller_coords.copy()
    caller_mask_snap = caller_mask.copy()
    caller_tok_idx_snap = caller_tok_idx.copy()
    caller_init_v_snap = caller_init_v.copy()

    ref_in = ReferenceStructure(
        name="caller_ref",
        coordinates=caller_coords,
        atom_mask=caller_mask,
        token_indices=caller_tok_idx,
        metadata={"source": "unit_test"},
    )

    prep = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s_full",
                    chains=[
                        ProteinChainInput(
                            chain_id="A",
                            sequence="ACDEFG",
                            unpaired_msa=">q\nACDEFG\n>h1\nAYDEFW\n",
                            paired_msa=">q\nACDEFG\n>sp|P00001|A1_ECOLI\nAYDEFG\n",
                            homolog_site_mask=caller_hom_mask,
                            templates=[
                                TemplateInputSpec(
                                    mmcif=tpl_cif,
                                    query_to_template_map={0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5},
                                )
                            ],
                        ),
                        ProteinChainInput(
                            chain_id="B",
                            sequence="GHIKLM",
                            unpaired_msa=">q\nGHIKLM\n>h1\nGHVKLW\n",
                            paired_msa=">q\nGHIKLM\n>sp|Q00001|B1_ECOLI\nGHVKLM\n",
                        ),
                        LigandChainInput(
                            chain_id="L",
                            ligand_spec=LigandSpec(kind="user_ccd", ccd_ids=("MY-ETOH",), user_ccd_mmcif=user_ccd_etoh),
                        ),
                    ],
                    design_bindings=[
                        DesignBinding(var_id="v", var_indices=(0, 1), chain_id="B", residue_indices=(0, 1))
                    ],
                    bonded_atom_pairs=[(("A", 2, "SG"), ("L", 1, "C1"))],
                    reference_structures={"target": ref_in},
                    token_buckets=[32],
                    msa_crop_size=32,
                    max_templates=2,
                    feature_seed=9,
                ),
                StateInputSpec(
                    state_id="s_zero_tpl",
                    chains=[ProteinChainInput(chain_id="A", sequence="GHIKLM")],
                    design_bindings=[
                        DesignBinding(var_id="v", var_indices=(0, 1), chain_id="A", residue_indices=(0, 1))
                    ],
                    token_buckets=[16],
                    msa_crop_size=16,
                    max_templates=0,
                    feature_seed=10,
                ),
            ],
            design_vars={"v": 2},
            init_mode="explicit",
            init_vars={"v": caller_init_v},
        )
    )

    st = prep.state_statics["s_full"]
    st_zero = prep.state_statics["s_zero_tpl"]
    topo = prep.topology_maps["s_full"]
    masks = prep.static_masks["s_full"]
    stored_ref = st.reference_structures["target"]

    # 1. Aliasing check: mutate ALL caller-held buffers in place after prepare_problem!
    caller_coords[...] = -999.0
    caller_mask[...] = False
    caller_tok_idx[...] = 0
    caller_init_v[...] = -777.0
    caller_hom_mask[...] = False

    # Positive control: caller buffers remain writable & detached from stored Tier 0 records
    assert float(caller_coords[0, 0]) == -999.0
    assert not np.shares_memory(caller_coords, stored_ref.coordinates)
    assert not np.shares_memory(caller_mask, stored_ref.atom_mask)
    assert not np.shares_memory(caller_tok_idx, stored_ref.token_indices)
    assert not np.shares_memory(caller_init_v, prep.init_vars["v"])

    # Frozen records still hold exact pre-mutation values
    assert np.array_equal(stored_ref.coordinates, caller_coords_snap)
    assert np.array_equal(stored_ref.atom_mask, caller_mask_snap)
    assert np.array_equal(stored_ref.token_indices, caller_tok_idx_snap)
    assert np.array_equal(prep.init_vars["v"], caller_init_v_snap)
    assert list(masks.msa_homolog_mask[:6]) == [True, False, True, True, True, True]

    # 2. Exhaustive in-place write rejection across EVERY Tier 0 array & nested record
    _assert_readonly_ndarray(prep.init_vars["v"], "init_vars[v]")

    for name in ("fixed_protein_aa", "residue_index", "token_index", "token_mask_padded"):
        _assert_readonly_ndarray(getattr(st, name), f"StateStaticInput.{name}")

    msa = st.background_msa
    for name in (
        "static_rows",
        "msa_mask",
        "deletion_matrix",
        "is_query_cell",
        "static_homolog_profile_counts",
        "effective_unpaired_depth",
        "static_deletion_mean",
        "num_alignments",
    ):
        _assert_readonly_ndarray(getattr(msa, name), f"FrozenBackgroundMSA.{name}")

    for tpl_label, tpl in (("max_templates>0", st.templates), ("max_templates==0", st_zero.templates)):
        for name in ("aatype", "atom_positions", "atom_mask"):
            _assert_readonly_ndarray(getattr(tpl, name), f"AF3TemplateArrays({tpl_label}).{name}")

    for bond_label, g in (
        ("polymer_ligand", st.bonds.tokens_to_polymer_ligand_bonds),
        ("ligand_ligand", st.bonds.tokens_to_ligand_ligand_bonds),
    ):
        for name in ("gather_idxs", "gather_mask", "input_shape"):
            _assert_readonly_ndarray(getattr(g, name), f"AF3BondArrays.{bond_label}.{name}")

    for name in ("coordinates", "atom_mask", "token_indices"):
        _assert_readonly_ndarray(getattr(stored_ref, name), f"ReferenceStructure.{name}")

    for name in ("residue_to_chain", "residue_to_token", "token_to_chain", "token_to_residue"):
        _assert_readonly_ndarray(getattr(topo, name), f"StateTopologyMap.{name}")

    for name in (
        "editable_residue_mask",
        "fixed_residue_mask",
        "msa_homolog_mask",
        "template_residue_mask",
        "protein_token_mask",
        "ligand_token_mask",
        "designable_token_mask",
        "token_valid_mask",
        "pair_valid_mask",
    ):
        _assert_readonly_ndarray(getattr(masks, name), f"StateMasks.{name}")

    # 3. Also verify random & sequence init modes return readonly arrays
    for imode, extra_kw in (("random", {}), ("sequence", {"init_sequences": {"v": "GH"}})):
        p_mode = prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s0",
                        chains=[ProteinChainInput(chain_id="A", sequence="GHIKLM")],
                        design_bindings=[DesignBinding(var_id="v", var_indices=(0, 1), chain_id="A", residue_indices=(0, 1))],
                        token_buckets=[16],
                        msa_crop_size=16,
                    )
                ],
                design_vars={"v": 2},
                init_mode=imode,
                **extra_kw,
            )
        )
        _assert_readonly_ndarray(p_mode.init_vars["v"], f"init_vars({imode})[v]")
