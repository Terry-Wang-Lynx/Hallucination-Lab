"""CPU unit & feature tests for core/features.py (PR1 4.2, 4.3; M1-core-contracts C1/C2).

Covers:
- Official AF3 WholePdbPipeline bit-for-bit parity for dynamic_argmax atomic materials
  (RefStructure, PredictedStructureInfo, AtomCrossAtt, ModelIdentityFeatures, bonds,
  and assembled StateStepFeatures) across heterodimer + CCD + SMILES + userCCD + covalent bond.
- fixed_x full atomic verification: all-X single chain preserved (drop_missing_sequence=False),
  UNK->GLY backbone atoms (4 non-C-term / 5 C-term, elements [7,6,6,8(,8)], charge 0),
  partial-X + fixed + ligand preservation, Tier 1a 100% cross-step reuse, and explicit
  incompatibility rejection when a covalent bond targets an editable sidechain atom absent
  from fixed_x UNK backbone (e.g., CB or SG).
- ModelIdentityFeatures strictly separated from StateTopologyMap business IDs:
  never groups by fixed_x X placeholder; dynamic merge and split on identical/distinct
  real hard chains; ligand rules (CCD & userCCD share entity_id with incremented sym_id;
  SMILES chains get distinct entity_id matching AF3 LIG_{id}; multi-component CCD exact).
- Tier 1a cache invalidation (dynamic_argmax invalidates on hard sequence mutation, reuses
  on identical sequence+seed; fixed_x reuses across editable mutations; tampered HardDecision
  digest rejected BEFORE cache hit; sequential RNG conformers never wrongly cached across
  mutated sequences).
- In-trace assemble_step_features: zero-arithmetic exact aa_alphabet gather permutation in float64 & float32,
  100% JAX jit + value_and_grad trace safety, Tier 1b zero-recompile verification across
  dynamic_argmax sidechain mutations & identity merge/split, closed-form float64 gradients
  (1/N_c unmasked vs 1.0 masked, zero on fixed/ligand/padding and disabled grad switches),
  and conservative DiffDeclaration across all 2x3 modes.
"""

from __future__ import annotations

from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components as af3_ccd
from alphafold3.model import feat_batch
from alphafold3.model.pipeline import pipeline as af3_pipeline

from hallucination_lab.contracts import (
    DesignBinding,
    DiffDeclaration,
    DiscreteCandidate,
    ErrorCode,
    HallucinationLabError,
    HardDecision,
    LigandSpec,
    PrecisionPolicy,
    SeqRepresentationParams,
    StateSeqBinding,
)
from hallucination_lab.core.alphabet import (
    AA_ALPHABET_AF3,
    AF3_AA_TO_INDEX,
    AF3_ALPHABET_DIGEST,
    AF3_GAP_IDX,
    AF3_UNK_AA_IDX,
    compute_alphabet_digest,
    encode_sequence,
)
from hallucination_lab.core.features import (
    FeatureStrategy,
    StepAtomMapCache,
    make_step_masks,
    with_step_atom_mask,
)
from hallucination_lab.core.inputs import (
    LigandChainInput,
    ProblemInputSpec,
    ProteinChainInput,
    ScopedCcd,
    StateInputSpec,
    prepare_problem,
)
from hallucination_lab.core.pytree import (
    pack_atom_features,
    pack_identity,
    pack_step_features,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "inputs"


def _load_fixture(name: str) -> str:
    return (FIXTURES_DIR / name).read_text(encoding="utf-8")


def _make_hard_decision(
    *,
    step_index: int,
    var_seqs: dict[str, str],
    state_chain_seqs: dict[str, dict[str, str]],
    ligand_digests: dict[str, dict[str, str]] | None = None,
    aa_alphabet: tuple[str, ...] = AA_ALPHABET_AF3,
) -> HardDecision:
    alpha_digest = compute_alphabet_digest(aa_alphabet)
    cand = DiscreteCandidate(
        var_seqs=var_seqs,
        state_chain_seqs=state_chain_seqs,
        ligand_digests=ligand_digests or {sid: {} for sid in state_chain_seqs},
        alphabet_digest=alpha_digest,
    )
    var_ids = {v: encode_sequence(seq, aa_alphabet) for v, seq in var_seqs.items()}
    return HardDecision(
        step_index=step_index,
        var_hard_aa_ids=var_ids,
        discrete_candidate=cand,
        projection_mode="logits_argmax",
        schedule_digest=f"sched_{step_index}",
        rng_key_digest=f"rng_{step_index}",
    )


def _make_one_hot_binding(
    *,
    state_id: str,
    full_protein_seq: str,
    aa_alphabet: tuple[str, ...] = AA_ALPHABET_AF3,
    dtype: jnp.dtype = jnp.float32,
    diff_declaration: DiffDeclaration | None = None,
) -> StateSeqBinding:
    ids = np.array(encode_sequence(full_protein_seq, aa_alphabet), dtype=np.int32)
    oh = jax.nn.one_hot(jnp.asarray(ids), 20, dtype=dtype)
    return StateSeqBinding(
        state_id=state_id,
        continuous_seq=oh,
        probs=oh,
        pssm=oh,
        token_seq=oh,
        msa_query_seq=oh,
        profile_seq=oh,
        hard_aa_ids=ids,
        diff_declaration=diff_declaration or DiffDeclaration(diff_kind="analytic"),
    )


# ---------------------------------------------------------------------------
# 1. Official AF3 WholePdbPipeline Parity for dynamic_argmax + Multi-Ligand + Bond
# ---------------------------------------------------------------------------

def test_dynamic_argmax_exact_af3_parity_heterodimer_multiligand_and_covalent_bond() -> None:
    """Verify exact AF3 WholePdbPipeline parity on RefStructure, AtomCrossAtt, ModelIdentity, bonds, and target features."""
    user_ccd_etoh = _load_fixture("user_ccd_myetoh.cif")
    seq_a = "ACDEFG"  # res 2 (1-based) is CYS
    seq_b = "GHIKLM"
    seed = 123

    # Official AF3 WholePdbPipeline on A (prot) + B (prot) + C (ATP) + D (SMILES CCO) + E (userCCD MY-ETOH, bonded to A:2:SG)
    fold_in = folding_input.Input(
        name="af3_atom_parity",
        chains=[
            folding_input.ProteinChain(id="A", sequence=seq_a, ptms=[], unpaired_msa="", paired_msa="", templates=[]),
            folding_input.ProteinChain(id="B", sequence=seq_b, ptms=[], unpaired_msa="", paired_msa="", templates=[]),
            folding_input.Ligand(id="C", ccd_ids=["ATP"]),
            folding_input.Ligand(id="D", smiles="CCO"),
            folding_input.Ligand(id="E", ccd_ids=["MY-ETOH"]),
        ],
        bonded_atom_pairs=[(("A", 2, "SG"), ("E", 1, "C1"))],
        user_ccd=user_ccd_etoh,
        rng_seeds=[seed],
    )
    scoped_ccd = ScopedCcd(user_ccd=user_ccd_etoh)
    af3_pipe = af3_pipeline.WholePdbPipeline(
        config=af3_pipeline.WholePdbPipeline.Config(
            buckets=[64],
            msa_crop_size=64,
            max_templates=4,
            resolve_msa_overlaps=True,
        )
    )
    af3_batch = af3_pipe.process_item(
        fold_in, random_state=np.random.RandomState(seed), ccd=scoped_ccd, random_seed=seed
    )

    # Confirm our ScopedCcd did not leak MY-ETOH into AF3 global Ccd
    assert af3_ccd.Ccd(user_ccd=None).get("MY-ETOH") is None

    # Our InputPrepare + FeatureStrategy(dynamic_argmax)
    lig_atp = LigandSpec(kind="ccd", ccd_ids=("ATP",))
    lig_smi = LigandSpec(kind="smiles", smiles="CCO")
    lig_usr = LigandSpec(kind="user_ccd", ccd_ids=("MY-ETOH",), user_ccd_mmcif=user_ccd_etoh)

    prep = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s0",
                    chains=[
                        ProteinChainInput(chain_id="A", sequence=seq_a),
                        ProteinChainInput(chain_id="B", sequence=seq_b),
                        LigandChainInput(chain_id="C", ligand_spec=lig_atp),
                        LigandChainInput(chain_id="D", ligand_spec=lig_smi),
                        LigandChainInput(chain_id="E", ligand_spec=lig_usr),
                    ],
                    design_bindings=[
                        DesignBinding(var_id="v", var_indices=(0, 1), chain_id="B", residue_indices=(0, 1))
                    ],
                    bonded_atom_pairs=[(("A", 2, "SG"), ("E", 1, "C1"))],
                    token_buckets=[64],
                    msa_crop_size=64,
                    max_templates=4,
                    feature_seed=seed,
                )
            ],
            design_vars={"v": 2},
        )
    )
    static_s = prep.state_statics["s0"]
    topo_s = prep.topology_maps["s0"]
    masks_s = prep.static_masks["s0"]

    h0 = _make_hard_decision(
        step_index=0,
        var_seqs={"v": "GH"},
        state_chain_seqs={"s0": {"A": seq_a, "B": seq_b}},
        ligand_digests={"s0": {"C": lig_atp.ligand_digest, "D": lig_smi.ligand_digest, "E": lig_usr.ligand_digest}},
    )
    fs = FeatureStrategy()
    ident = fs.build_model_identity(static_s, topo_s, h0)
    atom_map = fs.prepare_atom_map(static_s, topo_s, h0, mode="dynamic_argmax")
    binding = _make_one_hot_binding(state_id="s0", full_protein_seq=seq_a + seq_b, dtype=jnp.float32)
    rep_params = SeqRepresentationParams.pure_hard_eval()
    feats = fs.assemble_step_features(
        static_s, topo_s, masks_s, atom_map, ident, binding, AA_ALPHABET_AF3, "dynamic_argmax", rep_params
    )

    af3_typed = feat_batch.Batch.from_data_dict(af3_batch)

    # Exact parity on ModelIdentityFeatures
    assert np.array_equal(np.asarray(ident.asym_id), af3_typed.token_features.asym_id)
    assert np.array_equal(np.asarray(ident.entity_id), af3_typed.token_features.entity_id)
    assert np.array_equal(np.asarray(ident.sym_id), af3_typed.token_features.sym_id)

    # Exact parity on AF3 RefStructure & PredictedStructureInfo & AtomCrossAtt!
    af = atom_map.af3_atom_features
    assert np.array_equal(np.asarray(af.ref_pos), af3_typed.ref_structure.positions)
    assert np.array_equal(np.asarray(af.ref_mask), af3_typed.ref_structure.mask)
    assert np.array_equal(np.asarray(af.ref_element), af3_typed.ref_structure.element)
    assert np.array_equal(np.asarray(af.ref_charge), af3_typed.ref_structure.charge)
    assert np.array_equal(np.asarray(af.ref_atom_name_chars), af3_typed.ref_structure.atom_name_chars)
    assert np.array_equal(np.asarray(af.ref_space_uid), af3_typed.ref_structure.ref_space_uid)
    assert np.array_equal(np.asarray(af.pred_dense_atom_mask), af3_typed.predicted_structure_info.atom_mask)
    for g, af3_g in [
        (af.token_atoms_to_queries, af3_typed.atom_cross_att.token_atoms_to_queries),
        (af.tokens_to_queries, af3_typed.atom_cross_att.tokens_to_queries),
        (af.tokens_to_keys, af3_typed.atom_cross_att.tokens_to_keys),
        (af.queries_to_keys, af3_typed.atom_cross_att.queries_to_keys),
        (af.queries_to_token_atoms, af3_typed.atom_cross_att.queries_to_token_atoms),
    ]:
        assert np.array_equal(np.asarray(g.gather_idxs), af3_g.gather_idxs)
        assert np.array_equal(np.asarray(g.gather_mask), af3_g.gather_mask)
        assert np.array_equal(np.asarray(g.input_shape), af3_g.input_shape)

    # Exact parity on polymer-ligand and ligand-ligand bonds
    for g, af3_g in [
        (feats.bonds.tokens_to_polymer_ligand_bonds, af3_typed.polymer_ligand_bond_info.tokens_to_polymer_ligand_bonds),
        (feats.bonds.tokens_to_ligand_ligand_bonds, af3_typed.ligand_ligand_bond_info.tokens_to_ligand_ligand_bonds),
    ]:
        assert np.array_equal(np.asarray(g.gather_idxs), af3_g.gather_idxs)
        assert np.array_equal(np.asarray(g.gather_mask), af3_g.gather_mask)
        assert np.array_equal(np.asarray(g.input_shape), af3_g.input_shape)

    # Exact parity on aatype_feat (including padded tokens -> one_hot(0, 31) and ligands -> one_hot(20, 31))
    af3_aatype_1hot = np.eye(31, dtype=np.float32)[af3_typed.token_features.aatype]
    assert np.array_equal(np.asarray(feats.aatype_feat), af3_aatype_1hot)
    assert np.allclose(np.asarray(feats.profile), af3_typed.msa.profile, atol=1e-7, rtol=0.0)
    assert np.array_equal(
        np.asarray(feats.deletion_mean),
        np.asarray(af3_typed.msa.deletion_mean, dtype=np.float32),
    )

    # Verify clean packing into AF3Adapter pure-numeric JAX PyTrees (zero metadata leaves!)
    diff_num, aux_num, step_meta = pack_step_features(feats)
    atom_num = pack_atom_features(atom_map)
    ident_num = pack_identity(ident)
    assert step_meta.state_id == "s0"
    assert step_meta.atom_map_digest == atom_map.atom_map_digest
    assert step_meta.identity_digest == ident.identity_digest
    assert diff_num.aatype_feat.shape == (64, 31)
    assert aux_num.token_mask.shape == (64,)
    assert atom_num.ref_pos.shape == (64, 24, 3)
    assert ident_num.entity_id.shape == (64,)


# ---------------------------------------------------------------------------
# 2. fixed_x All-X Protection, UNK Backbone Atoms, Cache Reuse & Bond Guard
# ---------------------------------------------------------------------------

def test_fixed_x_all_x_chain_preserved_backbone_atoms_and_cache_reuse() -> None:
    """All-editable single chain under fixed_x keeps chain (drop_missing_sequence=False), exact UNK->GLY atoms & 100% cache hit."""
    prep = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="all_x",
                    chains=[ProteinChainInput(chain_id="designer", length=6)],
                    design_bindings=[
                        DesignBinding(
                            var_id="v",
                            var_indices=(0, 1, 2, 3, 4, 5),
                            chain_id="designer",
                            residue_indices=(0, 1, 2, 3, 4, 5),
                        )
                    ],
                    token_buckets=[32],
                    msa_crop_size=32,
                    feature_seed=99,
                )
            ],
            design_vars={"v": 6},
        )
    )
    static_s = prep.state_statics["all_x"]
    topo_s = prep.topology_maps["all_x"]
    masks_s = prep.static_masks["all_x"]
    fs = FeatureStrategy()
    cache = StepAtomMapCache()

    h0 = _make_hard_decision(step_index=0, var_seqs={"v": "AAAAAA"}, state_chain_seqs={"all_x": {"designer": "AAAAAA"}})
    h1 = _make_hard_decision(step_index=1, var_seqs={"v": "WWWWWW"}, state_chain_seqs={"all_x": {"designer": "WWWWWW"}})

    am0 = fs.prepare_atom_map(static_s, topo_s, h0, mode="fixed_x", cache=cache)
    am1 = fs.prepare_atom_map(static_s, topo_s, h1, mode="fixed_x", cache=cache)

    # 100% Tier 1a cache reuse across editable mutation under fixed_x!
    assert cache.misses == 1 and cache.hits == 1
    assert am0.atom_map_digest == am1.atom_map_digest
    assert am0 is am1

    # Verify exact UNK->GLY heavy atom layout: 5 non-C-term residues * 4 atoms (N,CA,C,O) + C-term * 5 atoms (+OXT) = 25!
    assert am0.num_active_atoms == 5 * 4 + 5
    af = am0.af3_atom_features
    dense_mask = np.asarray(af.pred_dense_atom_mask)
    ref_elem = np.asarray(af.ref_element)
    ref_charge = np.asarray(af.ref_charge)
    for t in range(5):
        assert int(np.sum(dense_mask[t])) == 4
        assert ref_elem[t, :4].tolist() == [7, 6, 6, 8]  # N, C, C, O
        assert np.allclose(ref_charge[t, :4], 0.0)
    assert int(np.sum(dense_mask[5])) == 5
    assert ref_elem[5, :5].tolist() == [7, 6, 6, 8, 8]  # N, C, C, O, OXT
    assert np.allclose(ref_charge[5, :5], 0.0)
    # Padded tokens 6..31 have zero active atoms
    assert not bool(np.any(dense_mask[6:]))

    # Validate padded atom_to_token & with_step_atom_mask
    a2t = np.asarray(am0.atom_to_token)
    assert a2t.shape == (static_s.atom_bucket,)
    assert bool(np.all(a2t[:25] >= 0)) and bool(np.all(a2t[25:] == -1))
    assert np.array_equal(
        np.asarray(am0.token_atom_spans),
        np.array([[0, 4], [4, 8], [8, 12], [12, 16], [16, 20], [20, 25]], dtype=np.int32),
    )
    assert am0.chain_atom_spans == {"designer": (0, 25)}
    masks_with_atom = with_step_atom_mask(masks_s, am0)
    assert masks_with_atom.atom_valid_mask is not None
    assert int(np.sum(np.asarray(masks_with_atom.atom_valid_mask))) == 25


def test_fixed_x_covalent_bond_to_editable_sidechain_rejected_fixed_sidechain_allowed() -> None:
    """Bond to fixed residue sidechain works under fixed_x; bond to editable sidechain (CB/SG) raises CONTRACT."""
    user_ccd_etoh = _load_fixture("user_ccd_myetoh.cif")
    lig = LigandSpec(kind="user_ccd", ccd_ids=("MY-ETOH",), user_ccd_mmcif=user_ccd_etoh)

    # Case 1: Bond on FIXED residue 1 (CYS SG) while residues 2..5 are editable -> VALID under BOTH fixed_x & dynamic_argmax!
    prep_ok = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s_ok",
                    chains=[
                        ProteinChainInput(chain_id="P", sequence="CDEFG"),
                        LigandChainInput(chain_id="L", ligand_spec=lig),
                    ],
                    design_bindings=[DesignBinding(var_id="v", var_indices=(0, 1, 2, 3), chain_id="P", residue_indices=(1, 2, 3, 4))],
                    bonded_atom_pairs=[(("P", 1, "SG"), ("L", 1, "C1"))],
                    token_buckets=[32],
                    msa_crop_size=32,
                )
            ],
            design_vars={"v": 4},
        )
    )
    h_ok = _make_hard_decision(step_index=0, var_seqs={"v": "AAAA"}, state_chain_seqs={"s_ok": {"P": "CAAAA"}})
    fs = FeatureStrategy()
    am_fx = fs.prepare_atom_map(prep_ok.state_statics["s_ok"], prep_ok.topology_maps["s_ok"], h_ok, mode="fixed_x")
    am_da = fs.prepare_atom_map(prep_ok.state_statics["s_ok"], prep_ok.topology_maps["s_ok"], h_ok, mode="dynamic_argmax")
    assert am_fx.num_active_atoms > 0 and am_da.num_active_atoms > 0

    # Case 2: Bond on EDITABLE residue 1 CB (exists on ALA & CCD UNK, but DROPPED by UNK->GLY under fixed_x!)
    prep_edit_cb = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s_cb",
                    chains=[
                        ProteinChainInput(chain_id="P", sequence="ADEFG"),
                        LigandChainInput(chain_id="L", ligand_spec=lig),
                    ],
                    design_bindings=[DesignBinding(var_id="v", var_indices=(0,), chain_id="P", residue_indices=(0,))],
                    bonded_atom_pairs=[(("P", 1, "CB"), ("L", 1, "C1"))],
                    token_buckets=[32],
                    msa_crop_size=32,
                )
            ],
            design_vars={"v": 1},
        )
    )
    h_cb_ala = _make_hard_decision(step_index=0, var_seqs={"v": "A"}, state_chain_seqs={"s_cb": {"P": "ADEFG"}})
    h_cb_gly = _make_hard_decision(step_index=1, var_seqs={"v": "G"}, state_chain_seqs={"s_cb": {"P": "GDEFG"}})
    # dynamic_argmax with ALA succeeds (CB exists), with GLY rejects (CB absent), and fixed_x rejects (UNK->GLY drops CB)!
    fs.prepare_atom_map(prep_edit_cb.state_statics["s_cb"], prep_edit_cb.topology_maps["s_cb"], h_cb_ala, mode="dynamic_argmax")
    with pytest.raises(HallucinationLabError) as exc_gly:
        fs.prepare_atom_map(prep_edit_cb.state_statics["s_cb"], prep_edit_cb.topology_maps["s_cb"], h_cb_gly, mode="dynamic_argmax")
    assert exc_gly.value.diagnostic.code == ErrorCode.CONTRACT
    with pytest.raises(HallucinationLabError) as exc_fx:
        fs.prepare_atom_map(prep_edit_cb.state_statics["s_cb"], prep_edit_cb.topology_maps["s_cb"], h_cb_ala, mode="fixed_x")
    assert exc_fx.value.diagnostic.code == ErrorCode.CONTRACT


# ---------------------------------------------------------------------------
# 3. ModelIdentityFeatures Merge/Split, No X-Grouping, Ligand Rules & Cache Security
# ---------------------------------------------------------------------------

def test_model_identity_merge_split_no_x_grouping_and_ligand_rules() -> None:
    """Verify real-hard-chain identity merge/split, no fixed_x X-grouping, and CCD/userCCD/SMILES ligand rules."""
    user_ccd_etoh = _load_fixture("user_ccd_myetoh.cif")
    lig_atp = LigandSpec(kind="ccd", ccd_ids=("ATP",))
    lig_smi = LigandSpec(kind="smiles", smiles="CCO")
    lig_usr = LigandSpec(kind="user_ccd", ccd_ids=("MY-ETOH",), user_ccd_mmcif=user_ccd_etoh)

    prep = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="multi",
                    chains=[
                        ProteinChainInput(chain_id="p_left", business_entity_id="left_ent", copy_index=1, length=5),
                        ProteinChainInput(chain_id="p_right", business_entity_id="right_ent", copy_index=1, length=5),
                        LigandChainInput(chain_id="atp_1", business_entity_id="atp", copy_index=1, ligand_spec=lig_atp),
                        LigandChainInput(chain_id="atp_2", business_entity_id="atp", copy_index=2, ligand_spec=lig_atp),
                        LigandChainInput(chain_id="smi_1", business_entity_id="eth_s", copy_index=1, ligand_spec=lig_smi),
                        LigandChainInput(chain_id="smi_2", business_entity_id="eth_s", copy_index=2, ligand_spec=lig_smi),
                        LigandChainInput(chain_id="usr_1", business_entity_id="eth_u", copy_index=1, ligand_spec=lig_usr),
                        LigandChainInput(chain_id="usr_2", business_entity_id="eth_u", copy_index=2, ligand_spec=lig_usr),
                    ],
                    design_bindings=[
                        DesignBinding(var_id="vL", var_indices=(0, 1, 2, 3, 4), chain_id="p_left", residue_indices=(0, 1, 2, 3, 4)),
                        DesignBinding(var_id="vR", var_indices=(0, 1, 2, 3, 4), chain_id="p_right", residue_indices=(0, 1, 2, 3, 4)),
                    ],
                    token_buckets=[128],
                    msa_crop_size=32,
                )
            ],
            design_vars={"vL": 5, "vR": 5},
        )
    )
    static_s = prep.state_statics["multi"]
    topo_s = prep.topology_maps["multi"]
    fs = FeatureStrategy()

    # Step 0: DISTINCT sequences ("ACDEF" vs "GHIKL") — even though BOTH are all-editable (all-X under fixed_x!)
    h_distinct = _make_hard_decision(
        step_index=0,
        var_seqs={"vL": "ACDEF", "vR": "GHIKL"},
        state_chain_seqs={"multi": {"p_left": "ACDEF", "p_right": "GHIKL"}},
    )
    id_distinct = fs.build_model_identity(static_s, topo_s, h_distinct)
    # Check protein chains (tokens 0..5 and 5..10): distinct entities (1, 2), sym (1, 1) — NOT grouped by X!
    assert np.all(np.asarray(id_distinct.asym_id)[0:5] == 1)
    assert np.all(np.asarray(id_distinct.asym_id)[5:10] == 2)
    assert np.all(np.asarray(id_distinct.entity_id)[0:5] == 1)
    assert np.all(np.asarray(id_distinct.entity_id)[5:10] == 2)
    assert np.all(np.asarray(id_distinct.sym_id)[0:5] == 1)
    assert np.all(np.asarray(id_distinct.sym_id)[5:10] == 1)

    # Check ligands:
    spans = {c.chain_id: c.token_span for c in topo_s.chains}
    # Two ATPs share entity_id (3) with sym_id (1, 2)
    assert int(np.asarray(id_distinct.entity_id)[spans["atp_1"][0]]) == int(np.asarray(id_distinct.entity_id)[spans["atp_2"][0]])
    assert int(np.asarray(id_distinct.sym_id)[spans["atp_1"][0]]) == 1
    assert int(np.asarray(id_distinct.sym_id)[spans["atp_2"][0]]) == 2
    # Two SMILES CCOs get DISTINCT entity_id (matching AF3 LIG_E vs LIG_F!) with sym_id (1, 1)
    assert int(np.asarray(id_distinct.entity_id)[spans["smi_1"][0]]) != int(np.asarray(id_distinct.entity_id)[spans["smi_2"][0]])
    assert int(np.asarray(id_distinct.sym_id)[spans["smi_1"][0]]) == 1
    assert int(np.asarray(id_distinct.sym_id)[spans["smi_2"][0]]) == 1
    # Two MY-ETOH userCCDs share entity_id with sym_id (1, 2)
    assert int(np.asarray(id_distinct.entity_id)[spans["usr_1"][0]]) == int(np.asarray(id_distinct.entity_id)[spans["usr_2"][0]])
    assert int(np.asarray(id_distinct.sym_id)[spans["usr_1"][0]]) == 1
    assert int(np.asarray(id_distinct.sym_id)[spans["usr_2"][0]]) == 2

    # Step 1: MERGE — both independent design chains mutate to identical "ACDEF"!
    h_merged = _make_hard_decision(
        step_index=1,
        var_seqs={"vL": "ACDEF", "vR": "ACDEF"},
        state_chain_seqs={"multi": {"p_left": "ACDEF", "p_right": "ACDEF"}},
    )
    id_merged = fs.build_model_identity(static_s, topo_s, h_merged)
    assert np.all(np.asarray(id_merged.entity_id)[0:5] == 1)
    assert np.all(np.asarray(id_merged.entity_id)[5:10] == 1)
    assert np.all(np.asarray(id_merged.sym_id)[0:5] == 1)
    assert np.all(np.asarray(id_merged.sym_id)[5:10] == 2)
    assert id_merged.identity_digest != id_distinct.identity_digest

    # Step 2: SPLIT back to distinct ("ACDEF" vs "ACDEK")!
    h_split = _make_hard_decision(
        step_index=2,
        var_seqs={"vL": "ACDEF", "vR": "ACDEK"},
        state_chain_seqs={"multi": {"p_left": "ACDEF", "p_right": "ACDEK"}},
    )
    id_split = fs.build_model_identity(static_s, topo_s, h_split)
    assert np.all(np.asarray(id_split.entity_id)[0:5] == 1)
    assert np.all(np.asarray(id_split.entity_id)[5:10] == 2)
    assert np.all(np.asarray(id_split.sym_id)[0:5] == 1)
    assert np.all(np.asarray(id_split.sym_id)[5:10] == 1)

    # Permanent business identities in StateTopologyMap NEVER changed!
    assert topo_s.chains[0].business_entity_id == "left_ent" and topo_s.chains[0].copy_index == 1
    assert topo_s.chains[1].business_entity_id == "right_ent" and topo_s.chains[1].copy_index == 1


def test_dynamic_argmax_tier1a_cache_invalidation_and_sequential_rng_safety() -> None:
    """dynamic_argmax hits on identical seq+seed, misses on mutation (updating num_active_atoms & RefStructure), rejects bad digest."""
    prep = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s",
                    chains=[
                        ProteinChainInput(chain_id="A", sequence="ACDEFG"),
                        LigandChainInput(chain_id="L", ligand_spec=LigandSpec(kind="ccd", ccd_ids=("ATP",))),
                    ],
                    design_bindings=[DesignBinding(var_id="v", var_indices=(0, 1, 2), chain_id="A", residue_indices=(0, 1, 2))],
                    token_buckets=[64],
                    msa_crop_size=32,
                    feature_seed=55,
                )
            ],
            design_vars={"v": 3},
        )
    )
    static_s = prep.state_statics["s"]
    topo_s = prep.topology_maps["s"]
    fs = FeatureStrategy()
    cache = StepAtomMapCache()

    h_ala = _make_hard_decision(step_index=0, var_seqs={"v": "AAA"}, state_chain_seqs={"s": {"A": "AAAEFG"}})
    h_trp = _make_hard_decision(step_index=1, var_seqs={"v": "WWW"}, state_chain_seqs={"s": {"A": "WWWEFG"}})
    h_ala_again = _make_hard_decision(step_index=2, var_seqs={"v": "AAA"}, state_chain_seqs={"s": {"A": "AAAEFG"}})

    am_ala = fs.prepare_atom_map(static_s, topo_s, h_ala, mode="dynamic_argmax", cache=cache)
    am_trp = fs.prepare_atom_map(static_s, topo_s, h_trp, mode="dynamic_argmax", cache=cache)
    am_ala_warm = fs.prepare_atom_map(static_s, topo_s, h_ala_again, mode="dynamic_argmax", cache=cache)
    am_ala_cold = fs.prepare_atom_map(static_s, topo_s, h_ala_again, mode="dynamic_argmax", cache=None)

    assert cache.misses == 2 and cache.hits == 1
    assert am_ala.num_active_atoms < am_trp.num_active_atoms  # AAA has far fewer heavy atoms than WWW!
    assert am_ala.atom_to_token.shape == am_trp.atom_to_token.shape == (static_s.atom_bucket,)
    assert am_ala.atom_map_digest != am_trp.atom_map_digest
    # Warm cache hit == cold rebuild 0.0 bit-identical!
    assert am_ala_warm.atom_map_digest == am_ala_cold.atom_map_digest
    assert np.array_equal(
        np.asarray(am_ala_warm.af3_atom_features.ref_pos),
        np.asarray(am_ala_cold.af3_atom_features.ref_pos),
    )

    # Confirm dynamic_argmax sidechain mutation updates mutated protein ref_pos AND shifts ALL downstream flat atom indices!
    assert not np.array_equal(
        np.asarray(am_ala.af3_atom_features.ref_pos)[:3],
        np.asarray(am_trp.af3_atom_features.ref_pos)[:3],
    )
    assert int(am_trp.num_active_atoms) - int(am_ala.num_active_atoms) == 3 * (14 - 5)  # 3 * (TRP-ALA heavy atoms) = 27
    assert np.array_equal(
        np.asarray(am_trp.token_atom_spans)[6:37],
        np.asarray(am_ala.token_atom_spans)[6:37] + 27,
    )
    assert not np.array_equal(
        np.asarray(am_ala.af3_atom_features.token_atoms_to_queries.gather_idxs),
        np.asarray(am_trp.af3_atom_features.token_atoms_to_queries.gather_idxs),
    )

    # Confirm feature_seed and af3_pipeline_options are in Tier 1a cache key and alter conformer RNG output!
    prep_seed56 = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s",
                    chains=[
                        ProteinChainInput(chain_id="A", sequence="ACDEFG"),
                        LigandChainInput(chain_id="L", ligand_spec=LigandSpec(kind="ccd", ccd_ids=("ATP",))),
                    ],
                    design_bindings=[DesignBinding(var_id="v", var_indices=(0, 1, 2), chain_id="A", residue_indices=(0, 1, 2))],
                    token_buckets=[64],
                    msa_crop_size=32,
                    feature_seed=56,
                )
            ],
            design_vars={"v": 3},
        )
    )
    am_seed56 = fs.prepare_atom_map(prep_seed56.state_statics["s"], prep_seed56.topology_maps["s"], h_ala, mode="dynamic_argmax", cache=cache)
    assert cache.misses == 3 and cache.hits == 1
    assert not np.array_equal(
        np.asarray(am_ala.af3_atom_features.ref_pos)[6:37],
        np.asarray(am_seed56.af3_atom_features.ref_pos)[6:37],
    )
    prep_opt = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s",
                    chains=[
                        ProteinChainInput(chain_id="A", sequence="ACDEFG"),
                        LigandChainInput(chain_id="L", ligand_spec=LigandSpec(kind="ccd", ccd_ids=("ATP",))),
                    ],
                    design_bindings=[DesignBinding(var_id="v", var_indices=(0, 1, 2), chain_id="A", residue_indices=(0, 1, 2))],
                    token_buckets=[64],
                    msa_crop_size=32,
                    feature_seed=55,
                    conformer_max_iterations=50,
                )
            ],
            design_vars={"v": 3},
        )
    )
    _ = fs.prepare_atom_map(prep_opt.state_statics["s"], prep_opt.topology_maps["s"], h_ala, mode="dynamic_argmax", cache=cache)
    assert cache.misses == 4 and cache.hits == 1

    # Tampered HardDecision digest rejected BEFORE cache lookup!
    bad_h = object.__new__(HardDecision)
    for f in ("step_index", "var_hard_aa_ids", "discrete_candidate", "projection_mode", "schedule_digest", "rng_key_digest", "version"):
        object.__setattr__(bad_h, f, getattr(h_ala, f))
    object.__setattr__(bad_h, "decision_digest", "0" * 64)
    with pytest.raises(HallucinationLabError) as exc_bad:
        fs.prepare_atom_map(static_s, topo_s, bad_h, mode="dynamic_argmax", cache=cache)
    assert exc_bad.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 4. In-Trace assemble_step_features: Permutation P, FP64 Grads, JIT Reuse & DiffDeclaration
# ---------------------------------------------------------------------------

def test_assemble_step_features_fp64_gradients_permutation_and_zero_recompile() -> None:
    """Verify FP64 exact gradients (1/N_c unmasked vs 1.0 masked), custom alphabet P, and Tier 1b zero-recompile."""
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        custom_alpha = tuple(reversed(AA_ALPHABET_AF3))
        # Chain A (5 res, editable [1, 3]; homolog_site_mask=[T, T, T, F, T] -> res 1 unmasked N_c=3, res 3 masked N_eff=1!)
        # + Ligand MG (1 token)
        prep = prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s",
                        chains=[
                            ProteinChainInput(
                                chain_id="A",
                                sequence="ACDEF",
                                unpaired_msa=">q\nACDEF\n>h1\nAYDEF\n>h2\nAWDWF\n",
                                homolog_site_mask=[True, True, True, False, True],
                            ),
                            LigandChainInput(chain_id="M", ligand_spec=LigandSpec(kind="ccd", ccd_ids=("MG",))),
                        ],
                        design_bindings=[
                            DesignBinding(var_id="v", var_indices=(0, 1), chain_id="A", residue_indices=(1, 3))
                        ],
                        token_buckets=[16],
                        msa_crop_size=32,
                        feature_seed=11,
                    )
                ],
                design_vars={"v": 2},
                aa_alphabet=custom_alpha,
                precision_policy=PrecisionPolicy.fp64_unit(),
            )
        )
        static_s = prep.state_statics["s"]
        topo_s = prep.topology_maps["s"]
        masks_s = prep.static_masks["s"]
        fs = FeatureStrategy()

        h0 = _make_hard_decision(
            step_index=0,
            var_seqs={"v": "CE"},
            state_chain_seqs={"s": {"A": "ACDEF"}},
            aa_alphabet=custom_alpha,
        )
        h1 = _make_hard_decision(
            step_index=1,
            var_seqs={"v": "WW"},
            state_chain_seqs={"s": {"A": "AWDWF"}},
            aa_alphabet=custom_alpha,
        )
        ident0 = fs.build_model_identity(static_s, topo_s, h0)
        ident1 = fs.build_model_identity(static_s, topo_s, h1)
        am0 = fs.prepare_atom_map(static_s, topo_s, h0, mode="dynamic_argmax")
        am1 = fs.prepare_atom_map(static_s, topo_s, h1, mode="dynamic_argmax")
        am_fx = fs.prepare_atom_map(static_s, topo_s, h0, mode="fixed_x")

        # Verify FP64 exact gradients w.r.t. binding tensors (preserving float64!)
        rep_both = SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0, msa_query_grad=True, profile_grad=True)
        rep_no_qry = SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0, msa_query_grad=False, profile_grad=True)
        rep_no_prf = SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0, msa_query_grad=True, profile_grad=False)

        rng = np.random.default_rng(7)
        w_tok = jnp.asarray(rng.normal(size=(16, 31)), dtype=jnp.float64)
        w_qry = jnp.asarray(rng.normal(size=(16, 32)), dtype=jnp.float64)
        w_prf = jnp.asarray(rng.normal(size=(16, 31)), dtype=jnp.float64)

        x_res = jnp.asarray(rng.normal(size=(5, 20)), dtype=jnp.float64)

        def _loss_with_params(x: jax.Array, rep_p: SeqRepresentationParams, am_use, mode_use):
            binding = StateSeqBinding(
                state_id="s",
                continuous_seq=x,
                probs=x,
                pssm=x,
                token_seq=x,
                msa_query_seq=x,
                profile_seq=x,
                hard_aa_ids=np.zeros((5,), dtype=np.int32),
                diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )
            f = fs.assemble_step_features(
                static_s, topo_s, masks_s, am_use, ident0, binding, custom_alpha, mode_use, rep_p
            )
            assert f.aatype_feat.dtype == jnp.float64
            assert f.msa_query_seq_32.dtype == jnp.float64
            assert f.profile.dtype == jnp.float64
            return (
                jnp.sum(f.aatype_feat * w_tok)
                + jnp.sum(f.msa_query_seq_32 * w_qry)
                + jnp.sum(f.profile * w_prf)
            )

        g_both = jax.grad(lambda x: _loss_with_params(x, rep_both, am_fx, "fixed_x"))(x_res)
        g_no_qry = jax.grad(lambda x: _loss_with_params(x, rep_no_qry, am_fx, "fixed_x"))(x_res)
        g_no_prf = jax.grad(lambda x: _loss_with_params(x, rep_no_prf, am_fx, "fixed_x"))(x_res)

        # Closed-form gradient check in custom_alpha order (P^T applied to AF3 channels 0..19):
        # Fixed residues [0, 2, 4] MUST have exact 0.0 gradient!
        for r_fix in (0, 2, 4):
            assert np.all(np.asarray(g_both[r_fix]) == 0.0)
        # Editable residue 1 (unmasked homologs, N_c = 3): grad = (w_tok[1,:20] + w_qry[1,:20] + w_prf[1,:20] / 3.0) @ P^T
        # Since custom_alpha is reversed AA_ALPHABET_AF3, P^T reverses channels 0..19!
        exp_r1_both = (np.asarray(w_tok[1, :20]) + np.asarray(w_qry[1, :20]) + np.asarray(w_prf[1, :20]) / 3.0)[::-1]
        exp_r3_both = (np.asarray(w_tok[3, :20]) + np.asarray(w_qry[3, :20]) + np.asarray(w_prf[3, :20]) / 1.0)[::-1]
        exp_r1_no_qry = (np.asarray(w_tok[1, :20]) + np.asarray(w_prf[1, :20]) / 3.0)[::-1]
        exp_r1_no_prf = (np.asarray(w_tok[1, :20]) + np.asarray(w_qry[1, :20]))[::-1]

        assert np.allclose(np.asarray(g_both[1]), exp_r1_both, atol=1e-12, rtol=1e-12)
        assert np.allclose(np.asarray(g_both[3]), exp_r3_both, atol=1e-12, rtol=1e-12)
        assert np.allclose(np.asarray(g_no_qry[1]), exp_r1_no_qry, atol=1e-12, rtol=1e-12)
        assert np.allclose(np.asarray(g_no_prf[1]), exp_r1_no_prf, atol=1e-12, rtol=1e-12)

        # Verify Tier 1b zero-recompile across dynamic_argmax sidechain mutations using core/pytree packing!
        trace_count = 0

        @jax.jit
        def _mock_adapter(diff, aux, atoms, identity):
            nonlocal trace_count
            trace_count += 1
            return (
                jnp.sum(diff.aatype_feat)
                + jnp.sum(diff.msa_query_seq_32)
                + jnp.sum(diff.profile)
                + jnp.sum(atoms.ref_pos)
                + jnp.sum(identity.entity_id.astype(jnp.float64))
            )

        b0 = _make_one_hot_binding(state_id="s", full_protein_seq="ACDEF", aa_alphabet=custom_alpha, dtype=jnp.float64)
        b1 = _make_one_hot_binding(state_id="s", full_protein_seq="AWDWF", aa_alphabet=custom_alpha, dtype=jnp.float64)
        f0 = fs.assemble_step_features(static_s, topo_s, masks_s, am0, ident0, b0, custom_alpha, "dynamic_argmax", rep_both)
        f1 = fs.assemble_step_features(static_s, topo_s, masks_s, am1, ident1, b1, custom_alpha, "dynamic_argmax", rep_both)

        d0, a0, _ = pack_step_features(f0)
        d1, a1, _ = pack_step_features(f1)
        out0 = _mock_adapter(d0, a0, pack_atom_features(am0), pack_identity(ident0))
        out1 = _mock_adapter(d1, a1, pack_atom_features(am1), pack_identity(ident1))
        assert bool(jnp.isfinite(out0)) and bool(jnp.isfinite(out1))
        assert trace_count == 1, f"Expected zero Tier 1b recompile across mutations, got trace_count={trace_count}"

        # Verify DiffDeclaration across single-protein+ligand 2x3 combinations & grad toggles
        # Single protein chain + MG ligand + fixed_x + soft -> analytic!
        f_fx_soft = fs.assemble_step_features(static_s, topo_s, masks_s, am_fx, ident0, b0, custom_alpha, "fixed_x", rep_both)
        assert f_fx_soft.diff_declaration.diff_kind == "analytic"
        assert f_fx_soft.diff_declaration.detached_branches == ()
        assert f_fx_soft.diff_declaration.surrogate_sources == ()

        # dynamic_argmax + soft -> detached ("atomic_features_dynamic_argmax")
        assert f0.diff_declaration.diff_kind == "detached"
        assert f0.diff_declaration.detached_branches == ("atomic_features_dynamic_argmax",)

        # fixed_x + hard STE -> surrogate ("seq_rep_ste")
        b_ste = _make_one_hot_binding(
            state_id="s",
            full_protein_seq="ACDEF",
            aa_alphabet=custom_alpha,
            dtype=jnp.float64,
            diff_declaration=DiffDeclaration(diff_kind="surrogate", surrogate_sources=("seq_rep_ste",)),
        )
        rep_ste = SeqRepresentationParams(mode="hard", soft_weight=1.0, hard_weight=1.0, ste_backend="softmax")
        f_fx_ste = fs.assemble_step_features(static_s, topo_s, masks_s, am_fx, ident0, b_ste, custom_alpha, "fixed_x", rep_ste)
        assert f_fx_ste.diff_declaration.diff_kind == "surrogate"
        assert f_fx_ste.diff_declaration.surrogate_sources == ("seq_rep_ste",)

        # Disabled msa_query_grad & profile_grad emit exact canonical branch names
        f_no_both = fs.assemble_step_features(
            static_s,
            topo_s,
            masks_s,
            am_fx,
            ident0,
            b0,
            custom_alpha,
            "fixed_x",
            SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0, msa_query_grad=False, profile_grad=False),
        )
        assert f_no_both.diff_declaration.diff_kind == "detached"
        assert set(f_no_both.diff_declaration.detached_branches) == {
            "msa_query_grad_disabled",
            "profile_grad_disabled",
        }
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_multichain_fixed_x_soft_declares_model_identity_from_hard_seq() -> None:
    """Multi-chain protein task under fixed_x + soft MUST NOT claim global analyticity."""
    prep = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="mc",
                    chains=[
                        ProteinChainInput(chain_id="A", sequence="ACDEF"),
                        ProteinChainInput(chain_id="B", sequence="GHIKL"),
                    ],
                    design_bindings=[DesignBinding(var_id="v", var_indices=(0, 1), chain_id="A", residue_indices=(0, 1))],
                    token_buckets=[16],
                    msa_crop_size=32,
                )
            ],
            design_vars={"v": 2},
        )
    )
    st = prep.state_statics["mc"]
    topo = prep.topology_maps["mc"]
    masks = prep.static_masks["mc"]
    fs = FeatureStrategy()
    h0 = _make_hard_decision(step_index=0, var_seqs={"v": "AC"}, state_chain_seqs={"mc": {"A": "ACDEF", "B": "GHIKL"}})
    ident = fs.build_model_identity(st, topo, h0)
    am_fx = fs.prepare_atom_map(st, topo, h0, mode="fixed_x")
    b0 = _make_one_hot_binding(state_id="mc", full_protein_seq="ACDEFGHIKL", dtype=jnp.float32)
    rep_soft = SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0)
    feats = fs.assemble_step_features(st, topo, masks, am_fx, ident, b0, AA_ALPHABET_AF3, "fixed_x", rep_soft)
    assert feats.diff_declaration.diff_kind == "detached"
    assert "model_identity_from_hard_seq" in feats.diff_declaration.detached_branches


def test_multicomponent_covalent_glycan_exact_af3_parity() -> None:
    """Multi-component CCD glycan (NAG-BMA x 2) with inter-component O4-C1 bonds matches AF3 WholePdbPipeline bit-for-bit."""
    fold_in = folding_input.Input(
        name="glycan_parity",
        chains=[
            folding_input.ProteinChain(id="A", sequence="ACDEFG", ptms=[], unpaired_msa="", paired_msa="", templates=[]),
            folding_input.Ligand(id="B", ccd_ids=["NAG", "BMA"]),
            folding_input.Ligand(id="C", ccd_ids=["NAG", "BMA"]),
        ],
        bonded_atom_pairs=[
            (("B", 1, "O4"), ("B", 2, "C1")),
            (("C", 1, "O4"), ("C", 2, "C1")),
        ],
        rng_seeds=[17],
    )
    af3_pipe = af3_pipeline.WholePdbPipeline(
        config=af3_pipeline.WholePdbPipeline.Config(buckets=[64], msa_crop_size=32, max_templates=4)
    )
    af3_batch = af3_pipe.process_item(
        fold_in, random_state=np.random.RandomState(17), ccd=af3_ccd.Ccd(user_ccd=None), random_seed=17
    )
    af3_typed = feat_batch.Batch.from_data_dict(af3_batch)

    lig_gb = LigandSpec(kind="ccd", ccd_ids=("NAG", "BMA"))
    prep = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s0",
                    chains=[
                        ProteinChainInput(chain_id="A", sequence="ACDEFG"),
                        LigandChainInput(chain_id="B", ligand_spec=lig_gb),
                        LigandChainInput(chain_id="C", ligand_spec=lig_gb),
                    ],
                    bonded_atom_pairs=[
                        (("B", 1, "O4"), ("B", 2, "C1")),
                        (("C", 1, "O4"), ("C", 2, "C1")),
                    ],
                    token_buckets=[64],
                    msa_crop_size=32,
                    max_templates=4,
                    feature_seed=17,
                )
            ],
            allow_zero_design_vars=True,
        )
    )
    st = prep.state_statics["s0"]
    topo = prep.topology_maps["s0"]
    hd = _make_hard_decision(
        step_index=0,
        var_seqs={},
        state_chain_seqs={"s0": {"A": "ACDEFG"}},
        ligand_digests={"s0": {"B": lig_gb.ligand_digest, "C": lig_gb.ligand_digest}},
    )
    fs = FeatureStrategy()
    ident = fs.build_model_identity(st, topo, hd)
    am = fs.prepare_atom_map(st, topo, hd, mode="dynamic_argmax")

    assert topo.num_tokens == int(af3_typed.token_features.seq_length) == 56
    assert np.array_equal(np.asarray(ident.asym_id), af3_typed.token_features.asym_id)
    assert np.array_equal(np.asarray(ident.entity_id), af3_typed.token_features.entity_id)
    assert np.array_equal(np.asarray(ident.sym_id), af3_typed.token_features.sym_id)
    assert list(np.unique(np.asarray(ident.sym_id)[6:56])) == [1, 2]
    assert np.array_equal(np.asarray(am.af3_atom_features.ref_pos), af3_typed.ref_structure.positions)
    assert np.array_equal(
        np.asarray(am.af3_atom_features.token_atoms_to_queries.gather_idxs),
        af3_typed.atom_cross_att.token_atoms_to_queries.gather_idxs,
    )
    assert np.array_equal(
        np.asarray(st.bonds.tokens_to_ligand_ligand_bonds.gather_idxs),
        af3_typed.ligand_ligand_bond_info.tokens_to_ligand_ligand_bonds.gather_idxs,
    )
    assert np.array_equal(
        np.asarray(st.bonds.tokens_to_ligand_ligand_bonds.gather_mask),
        af3_typed.ligand_ligand_bond_info.tokens_to_ligand_ligand_bonds.gather_mask,
    )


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


def _assert_step_atom_map_readonly(atom_map: object, label: str) -> None:
    _assert_readonly_ndarray(atom_map.atom_to_token, f"{label}.atom_to_token")
    _assert_readonly_ndarray(atom_map.token_atom_spans, f"{label}.token_atom_spans")
    af = atom_map.af3_atom_features
    for name in (
        "ref_pos",
        "ref_mask",
        "ref_element",
        "ref_charge",
        "ref_atom_name_chars",
        "ref_space_uid",
        "pred_dense_atom_mask",
    ):
        _assert_readonly_ndarray(getattr(af, name), f"{label}.af3_atom_features.{name}")
    for gname in (
        "token_atoms_to_queries",
        "tokens_to_queries",
        "tokens_to_keys",
        "queries_to_keys",
        "queries_to_token_atoms",
    ):
        g = getattr(af, gname)
        for fname in ("gather_idxs", "gather_mask", "input_shape"):
            _assert_readonly_ndarray(getattr(g, fname), f"{label}.af3_atom_features.{gname}.{fname}")


def test_tier1a_and_step_features_readonly_cache_isolation_and_zero_per_forward_copy() -> None:
    """Tier 1a atom/gather/ref, ModelIdentity, StateMasks, cache & StateStepFeatures are readonly with zero needless copying."""
    import dataclasses
    from hallucination_lab.contracts import AF3AtomFeatures, GatherInfoArrays, StateMasks, StepAtomMap

    user_ccd_etoh = _load_fixture("user_ccd_myetoh.cif")
    lig_atp = LigandSpec(kind="ccd", ccd_ids=("ATP",))
    lig_usr = LigandSpec(kind="user_ccd", ccd_ids=("MY-ETOH",), user_ccd_mmcif=user_ccd_etoh)

    prep = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s0",
                    chains=[
                        ProteinChainInput(chain_id="A", sequence="ACDEFG"),
                        ProteinChainInput(chain_id="B", sequence="GHIKLM"),
                        LigandChainInput(chain_id="C", ligand_spec=lig_atp),
                        LigandChainInput(chain_id="E", ligand_spec=lig_usr),
                    ],
                    design_bindings=[
                        DesignBinding(var_id="v", var_indices=(0, 1), chain_id="B", residue_indices=(0, 1))
                    ],
                    bonded_atom_pairs=[(("A", 2, "SG"), ("E", 1, "C1"))],
                    token_buckets=[64],
                    msa_crop_size=32,
                    max_templates=2,
                    feature_seed=77,
                )
            ],
            design_vars={"v": 2},
        )
    )
    static_s = prep.state_statics["s0"]
    topo_s = prep.topology_maps["s0"]
    masks_s = prep.static_masks["s0"]
    h0 = _make_hard_decision(
        step_index=0,
        var_seqs={"v": "GH"},
        state_chain_seqs={"s0": {"A": "ACDEFG", "B": "GHIKLM"}},
        ligand_digests={"s0": {"C": lig_atp.ligand_digest, "E": lig_usr.ligand_digest}},
    )
    h1 = _make_hard_decision(
        step_index=1,
        var_seqs={"v": "WY"},
        state_chain_seqs={"s0": {"A": "ACDEFG", "B": "WYIKLM"}},
        ligand_digests={"s0": {"C": lig_atp.ligand_digest, "E": lig_usr.ligand_digest}},
    )

    fs = FeatureStrategy()
    ident = fs.build_model_identity(static_s, topo_s, h0)
    for name in ("asym_id", "entity_id", "sym_id"):
        _assert_readonly_ndarray(getattr(ident, name), f"ModelIdentityFeatures.{name}")

    # 1. dynamic_argmax & fixed_x via StepAtomMapCache AND plain dict cache
    cache = StepAtomMapCache()
    am_dyn_1 = fs.prepare_atom_map(static_s, topo_s, h0, mode="dynamic_argmax", cache=cache)
    am_dyn_2 = fs.prepare_atom_map(static_s, topo_s, h0, mode="dynamic_argmax", cache=cache)
    assert am_dyn_2 is am_dyn_1, "Cache hit must reuse frozen StepAtomMap without copying"
    assert am_dyn_2.af3_atom_features.ref_pos is am_dyn_1.af3_atom_features.ref_pos
    _assert_step_atom_map_readonly(am_dyn_1, "dynamic_argmax")

    plain_cache: dict = {}
    am_fix_1 = fs.prepare_atom_map(static_s, topo_s, h0, mode="fixed_x", cache=plain_cache)
    am_fix_2 = fs.prepare_atom_map(static_s, topo_s, h1, mode="fixed_x", cache=plain_cache)
    assert am_fix_2 is am_fix_1, "fixed_x cache hit must reuse frozen StepAtomMap across editable mutations"
    _assert_step_atom_map_readonly(am_fix_1, "fixed_x")

    # 2. Aliasing protection when manually inserting a writable StepAtomMap into StepAtomMapCache or plain dict
    w_atom_to_token = np.array(am_dyn_1.atom_to_token, copy=True)
    w_spans = np.array(am_dyn_1.token_atom_spans, copy=True)
    w_ref_pos = np.array(am_dyn_1.af3_atom_features.ref_pos, copy=True)
    w_gather_idxs = np.array(am_dyn_1.af3_atom_features.token_atoms_to_queries.gather_idxs, copy=True)
    ref_pos_snap = w_ref_pos.copy()
    gather_snap = w_gather_idxs.copy()

    w_gather = GatherInfoArrays(
        gather_idxs=w_gather_idxs,
        gather_mask=np.array(am_dyn_1.af3_atom_features.token_atoms_to_queries.gather_mask, copy=True),
        input_shape=np.array(am_dyn_1.af3_atom_features.token_atoms_to_queries.input_shape, copy=True),
    )
    w_af = dataclasses.replace(
        am_dyn_1.af3_atom_features,
        ref_pos=w_ref_pos,
        token_atoms_to_queries=w_gather,
    )
    w_am = dataclasses.replace(
        am_dyn_1,
        atom_to_token=w_atom_to_token,
        token_atom_spans=w_spans,
        af3_atom_features=w_af,
    )
    manual_cache = StepAtomMapCache()
    manual_cache["manual_key"] = w_am

    # Mutate caller-held writable buffers AFTER insertion into StepAtomMapCache!
    w_atom_to_token[...] = -1
    w_spans[...] = 0
    w_ref_pos[...] = -999.0
    w_gather_idxs[...] = 12345

    cached_out = manual_cache["manual_key"]
    assert not np.shares_memory(w_ref_pos, cached_out.af3_atom_features.ref_pos)
    assert not np.shares_memory(w_gather_idxs, cached_out.af3_atom_features.token_atoms_to_queries.gather_idxs)
    assert np.array_equal(cached_out.af3_atom_features.ref_pos, ref_pos_snap)
    assert np.array_equal(cached_out.af3_atom_features.token_atoms_to_queries.gather_idxs, gather_snap)
    _assert_step_atom_map_readonly(cached_out, "manual_cache_entry")

    # Plain dict pre-seeded with a writable StepAtomMap is also frozen on lookup and detached from caller buffer
    w_ref_pos_dict = ref_pos_snap.copy()
    w_am_dict = dataclasses.replace(
        am_dyn_1,
        af3_atom_features=dataclasses.replace(am_dyn_1.af3_atom_features, ref_pos=w_ref_pos_dict),
    )
    seeded_plain_dict = {next(iter(cache.keys())): w_am_dict}
    got_plain = fs.prepare_atom_map(static_s, topo_s, h0, mode="dynamic_argmax", cache=seeded_plain_dict)
    w_ref_pos_dict[...] = -555.0
    assert np.array_equal(got_plain.af3_atom_features.ref_pos, ref_pos_snap)
    _assert_step_atom_map_readonly(got_plain, "seeded_plain_dict_entry")

    # 3. with_step_atom_mask returns readonly masks and detaches externally-built writable StateMasks
    w_edit_mask = np.array(masks_s.editable_residue_mask, copy=True)
    w_edit_snap = w_edit_mask.copy()
    writable_masks = dataclasses.replace(masks_s, editable_residue_mask=w_edit_mask)
    step_masks = with_step_atom_mask(writable_masks, am_dyn_1)
    w_edit_mask[...] = False
    assert np.array_equal(step_masks.editable_residue_mask, w_edit_snap)
    _assert_readonly_ndarray(step_masks.atom_valid_mask, "StateMasks.atom_valid_mask")
    _assert_readonly_ndarray(step_masks.editable_residue_mask, "StateMasks.editable_residue_mask")

    # 4. assemble_step_features: zero per-forward copy of Tier 0 static arrays & readonly editable_token_mask
    binding = _make_one_hot_binding(state_id="s0", full_protein_seq="ACDEFGGHIKLM", dtype=jnp.float32)
    rep_params = SeqRepresentationParams.pure_hard_eval()
    feats = fs.assemble_step_features(
        static_s, topo_s, masks_s, am_dyn_1, ident, binding, AA_ALPHABET_AF3, "dynamic_argmax", rep_params
    )
    # Zero per-forward copying: static fields reference the exact Tier 0 frozen objects
    assert feats.residue_index is static_s.residue_index
    assert feats.token_index is static_s.token_index
    assert feats.token_mask is static_s.token_mask_padded
    assert feats.msa_static_rows is static_s.background_msa.static_rows
    assert feats.templates is static_s.templates
    assert feats.bonds is static_s.bonds
    _assert_readonly_ndarray(feats.editable_token_mask, "StateStepFeatures.editable_token_mask")
    _assert_readonly_ndarray(feats.msa_static_rows, "StateStepFeatures.msa_static_rows")
    _assert_readonly_ndarray(feats.deletion_mean, "StateStepFeatures.deletion_mean")
    _assert_readonly_ndarray(feats.num_alignments, "StateStepFeatures.num_alignments")

    # Clean JAX packing & JIT trace on readonly NumPy inputs
    diff_num, aux_num, _ = pack_step_features(feats)
    atom_num = pack_atom_features(am_dyn_1)
    ident_num = pack_identity(ident)
    assert diff_num.aatype_feat.shape == (64, 31)
    assert aux_num.msa_static_rows.shape == (32, 64)
    assert atom_num.ref_pos.shape == (64, 24, 3)
    assert ident_num.entity_id.shape == (64,)


def test_make_step_masks_dynamic_updates_readonly_no_stale_reuse_and_validation() -> None:
    """Shared make_step_masks derives fresh readonly host atom_valid_mask per step and rejects stale/traced/invalid inputs."""
    import dataclasses

    prep = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s",
                    chains=[
                        ProteinChainInput(chain_id="A", sequence="ACDEFG"),
                        LigandChainInput(chain_id="L", ligand_spec=LigandSpec(kind="ccd", ccd_ids=("ATP",))),
                    ],
                    design_bindings=[
                        DesignBinding(var_id="v", var_indices=(0, 1, 2), chain_id="A", residue_indices=(0, 1, 2))
                    ],
                    token_buckets=[64],
                    msa_crop_size=32,
                    feature_seed=55,
                )
            ],
            design_vars={"v": 3},
        )
    )
    static_s = prep.state_statics["s"]
    topo_s = prep.topology_maps["s"]
    static_masks = prep.static_masks["s"]
    assert static_masks.atom_valid_mask is None

    fs = FeatureStrategy()
    h_ala = _make_hard_decision(step_index=0, var_seqs={"v": "AAA"}, state_chain_seqs={"s": {"A": "AAAEFG"}})
    h_trp = _make_hard_decision(step_index=1, var_seqs={"v": "WWW"}, state_chain_seqs={"s": {"A": "WWWEFG"}})

    am_ala = fs.prepare_atom_map(static_s, topo_s, h_ala, mode="dynamic_argmax")
    am_trp = fs.prepare_atom_map(static_s, topo_s, h_trp, mode="dynamic_argmax")
    am_fix = fs.prepare_atom_map(static_s, topo_s, h_ala, mode="fixed_x")

    # 1. Step 0 (AAA) & Step 1 (WWW) dynamic updates + never reuses stale atom_valid_mask
    masks_ala = make_step_masks(static_masks, am_ala)
    assert masks_ala.atom_valid_mask is not None
    _assert_readonly_ndarray(masks_ala.atom_valid_mask, "masks_ala.atom_valid_mask")
    assert masks_ala.atom_valid_mask.shape == (static_s.atom_bucket,)
    assert int(np.sum(masks_ala.atom_valid_mask)) == am_ala.num_active_atoms
    assert bool(np.all(masks_ala.atom_valid_mask[: am_ala.num_active_atoms]))
    assert not bool(np.any(masks_ala.atom_valid_mask[am_ala.num_active_atoms :]))

    # Even if caller passes prior-step masks_ala (which already has a non-None atom_valid_mask),
    # make_step_masks MUST recompute from am_trp and NEVER reuse stale atom validity!
    masks_trp = make_step_masks(masks_ala, am_trp)
    assert masks_trp.atom_valid_mask is not None
    _assert_readonly_ndarray(masks_trp.atom_valid_mask, "masks_trp.atom_valid_mask")
    assert int(np.sum(masks_trp.atom_valid_mask)) == am_trp.num_active_atoms
    assert int(np.sum(masks_trp.atom_valid_mask)) - int(np.sum(masks_ala.atom_valid_mask)) == 27
    assert not np.array_equal(masks_ala.atom_valid_mask, masks_trp.atom_valid_mask)
    assert not np.shares_memory(masks_trp.atom_valid_mask, am_trp.atom_to_token)

    # 2. fixed_x mode & backward-compatible with_step_atom_mask alias
    masks_fix = make_step_masks(static_masks, am_fix)
    masks_fix_alias = with_step_atom_mask(static_masks, am_fix)
    assert masks_fix.atom_valid_mask is not None
    _assert_readonly_ndarray(masks_fix.atom_valid_mask, "masks_fix.atom_valid_mask")
    assert int(np.sum(masks_fix.atom_valid_mask)) == am_fix.num_active_atoms
    assert np.array_equal(masks_fix.atom_valid_mask, masks_fix_alias.atom_valid_mask)

    # 3. Negative contract checks: tracer, non-contiguous active prefix, invalid padded tail, out-of-range token, wrong type
    def _traced_call(a2t_traced: jax.Array) -> jax.Array:
        traced_am = object.__new__(type(am_ala))
        for f in dataclasses.fields(am_ala):
            object.__setattr__(traced_am, f.name, a2t_traced if f.name == "atom_to_token" else getattr(am_ala, f.name))
        make_step_masks(static_masks, traced_am)
        return a2t_traced

    with pytest.raises(HallucinationLabError) as exc_tr:
        jax.jit(_traced_call)(jnp.asarray(am_ala.atom_to_token))
    assert exc_tr.value.diagnostic.code == ErrorCode.CONTRACT

    # Non-contiguous active prefix (gap inside active slots)
    bad_gap = np.array(am_ala.atom_to_token, copy=True)
    bad_gap[1] = -1
    bad_gap[am_ala.num_active_atoms] = 0
    bad_am_gap = dataclasses.replace(am_ala, atom_to_token=bad_gap)
    with pytest.raises(HallucinationLabError) as exc_gap:
        make_step_masks(static_masks, bad_am_gap)
    assert exc_gap.value.diagnostic.code == ErrorCode.CONTRACT

    # Invalid negative padded sentinel (-2 instead of -1)
    bad_pad = np.array(am_ala.atom_to_token, copy=True)
    bad_pad[am_ala.num_active_atoms] = -2
    bad_am_pad = dataclasses.replace(am_ala, atom_to_token=bad_pad)
    with pytest.raises(HallucinationLabError) as exc_pad:
        make_step_masks(static_masks, bad_am_pad)
    assert exc_pad.value.diagnostic.code == ErrorCode.CONTRACT

    # Out-of-range active token index (>= num_tokens)
    bad_tok = np.array(am_ala.atom_to_token, copy=True)
    bad_tok[0] = topo_s.num_tokens
    bad_am_tok = dataclasses.replace(am_ala, atom_to_token=bad_tok)
    with pytest.raises(HallucinationLabError) as exc_tok:
        make_step_masks(static_masks, bad_am_tok)
    assert exc_tok.value.diagnostic.code == ErrorCode.CONTRACT

    # Wrong input types rejected cleanly
    with pytest.raises(HallucinationLabError) as exc_type1:
        make_step_masks(None, am_ala)  # type: ignore[arg-type]
    assert exc_type1.value.diagnostic.code == ErrorCode.CONTRACT
    with pytest.raises(HallucinationLabError) as exc_type2:
        make_step_masks(static_masks, None)  # type: ignore[arg-type]
    assert exc_type2.value.diagnostic.code == ErrorCode.CONTRACT


def test_assemble_step_features_bit_exact_gather_permutation_no_matmul_and_lowbit_vjp() -> None:
    """Bit-exact zero-arithmetic forward/VJP/JVP permutation across identity, reversed, and random alphabets (no dot_general/TF32)."""
    import jax.extend.core as jec
    from hallucination_lab.core.alphabet import (
        af3_to_alphabet_permutation,
        alphabet_to_af3_permutation,
    )

    def _collect_all_primitives(closed_jaxpr: Any) -> list[str]:
        prims: list[str] = []
        for eqn in closed_jaxpr.jaxpr.eqns:
            prims.append(eqn.primitive.name)
            for v in eqn.params.values():
                if isinstance(v, jec.ClosedJaxpr):
                    prims.extend(_collect_all_primitives(v))
                elif isinstance(v, jec.Jaxpr):
                    prims.extend(e.primitive.name for e in v.eqns)
        return prims

    alphabets: list[tuple[str, tuple[str, ...]]] = [
        ("identity", AA_ALPHABET_AF3),
        ("reversed", tuple(reversed(AA_ALPHABET_AF3))),
    ]
    for seed in (7, 42, 2028):
        perm_list = np.random.default_rng(seed).permutation(list(AA_ALPHABET_AF3)).tolist()
        alphabets.append((f"random_{seed}", tuple(perm_list)))

    fs = FeatureStrategy()
    rep_both = SeqRepresentationParams(mode="soft", msa_query_grad=True, profile_grad=True)

    # 1. FP32 bit-exact forward, VJP, JVP with active low-13 mantissa bits (which TF32 would truncate!) + subnormals
    for alpha_name, alpha in alphabets:
        prep = prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s",
                        chains=[
                            ProteinChainInput(chain_id="A", sequence="ACDEF"),  # query-only: eff_depth=1.0, static_hom=0.0
                            LigandChainInput(chain_id="M", ligand_spec=LigandSpec(kind="ccd", ccd_ids=("MG",))),
                        ],
                        design_bindings=[
                            DesignBinding(var_id="v", var_indices=(0, 1, 2), chain_id="A", residue_indices=(0, 2, 4))
                        ],
                        token_buckets=[16],
                        msa_crop_size=16,
                        feature_seed=19,
                    )
                ],
                design_vars={"v": 3},
                aa_alphabet=alpha,
            )
        )
        static_s = prep.state_statics["s"]
        topo_s = prep.topology_maps["s"]
        masks_s = prep.static_masks["s"]
        hd = _make_hard_decision(
            step_index=0,
            var_seqs={"v": "ADF"},
            state_chain_seqs={"s": {"A": "ACDEF"}},
            ligand_digests={"s": {"M": static_s.ligands[0].ligand_digest}},
            aa_alphabet=alpha,
        )
        ident = fs.build_model_identity(static_s, topo_s, hd)
        am = fs.prepare_atom_map(static_s, topo_s, hd, mode="dynamic_argmax")

        inv_idx = np.asarray(af3_to_alphabet_permutation(alpha), dtype=np.int32)
        fwd_idx = np.asarray(alphabet_to_af3_permutation(alpha), dtype=np.int32)
        edit_mask = np.asarray(masks_s.editable_residue_mask, dtype=bool)
        res_to_tok = np.asarray(topo_s.residue_to_token, dtype=np.int32)

        # Craft FP32 inputs with distinct nonzero bits in the lowest 13 mantissa bits + subnormals + negatives
        n_res = topo_s.num_residues
        tok_bits = np.uint32(0x3F800000) + np.arange(1, 1 + n_res * 20, dtype=np.uint32).reshape(n_res, 20)
        qry_bits = np.uint32(0xBF800000) + (np.arange(1, 1 + n_res * 20, dtype=np.uint32).reshape(n_res, 20) * np.uint32(7))
        prf_bits = np.uint32(0x3E800000) + (np.arange(1, 1 + n_res * 20, dtype=np.uint32).reshape(n_res, 20) * np.uint32(13))
        tok_np = tok_bits.view(np.float32).copy()
        qry_np = qry_bits.view(np.float32).copy()
        prf_np = prf_bits.view(np.float32).copy()
        # Inject smallest normal FP32 values with active lowest mantissa bit (0x00800001, 0x80800001)
        # plus dense low-13-bit patterns that NVIDIA TF32 (10-bit mantissa) would truncate.
        tok_np[0, 0] = np.uint32(0x00800001).view(np.float32)
        tok_np[0, 1] = np.uint32(0x80800001).view(np.float32)
        tok_np[0, 2] = np.uint32(0x3F800003).view(np.float32)

        # Craft FP32 cotangents in the diagnostic magnitude regime (~1934, -369, -0.793) with active low-13 bits!
        ct_aa_np = np.zeros((16, 31), dtype=np.float32)
        ct_mq_np = np.zeros((16, 32), dtype=np.float32)
        ct_pr_np = np.zeros((16, 31), dtype=np.float32)
        ct_aa_bits = np.uint32(0x44F1C000) + np.arange(1, 1 + n_res * 20, dtype=np.uint32).reshape(n_res, 20)  # ~1934 + low bits
        ct_mq_bits = np.uint32(0xC3B88000) + (np.arange(1, 1 + n_res * 20, dtype=np.uint32).reshape(n_res, 20) * np.uint32(3))  # ~-369 + low bits
        ct_pr_bits = np.uint32(0xBF4B0000) + (np.arange(1, 1 + n_res * 20, dtype=np.uint32).reshape(n_res, 20) * np.uint32(5))  # ~-0.793 + low bits
        ct_aa_np[res_to_tok, :20] = ct_aa_bits.view(np.float32)
        ct_mq_np[res_to_tok, :20] = ct_mq_bits.view(np.float32)
        ct_pr_np[res_to_tok, :20] = ct_pr_bits.view(np.float32)

        hard_ids_dummy = jnp.zeros((n_res,), dtype=jnp.int32)

        def _assemble_3(t_in: jax.Array, q_in: jax.Array, p_in: jax.Array):
            b = StateSeqBinding(
                state_id="s",
                continuous_seq=t_in,
                probs=t_in,
                pssm=t_in,
                hard_aa_ids=hard_ids_dummy,
                token_seq=t_in,
                msa_query_seq=q_in,
                profile_seq=p_in,
                diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )
            f = fs.assemble_step_features(static_s, topo_s, masks_s, am, ident, b, alpha, "dynamic_argmax", rep_both)
            return f.aatype_feat, f.msa_query_seq_32, f.profile

        t_j, q_j, p_j = jnp.asarray(tok_np), jnp.asarray(qry_np), jnp.asarray(prf_np)
        ct_j = (jnp.asarray(ct_aa_np), jnp.asarray(ct_mq_np), jnp.asarray(ct_pr_np))

        # Forward + VJP
        (out_aa, out_mq, out_pr), vjp_fn = jax.vjp(_assemble_3, t_j, q_j, p_j)
        g_tok, g_qry, g_prf = vjp_fn(ct_j)

        # Forward bit-exact check on editable rows (0 ULP, all 23 FP32 mantissa bits preserved!)
        assert np.array_equal(
            np.asarray(out_aa)[res_to_tok[edit_mask], :20].view(np.uint32),
            tok_np[edit_mask][:, inv_idx].view(np.uint32),
        ), f"{alpha_name}: forward aatype_feat lost low mantissa bits!"
        assert np.array_equal(
            np.asarray(out_mq)[res_to_tok[edit_mask], :20].view(np.uint32),
            qry_np[edit_mask][:, inv_idx].view(np.uint32),
        ), f"{alpha_name}: forward msa_query_seq_32 lost low mantissa bits!"
        assert np.array_equal(
            np.asarray(out_pr)[res_to_tok[edit_mask], :20].view(np.uint32),
            prf_np[edit_mask][:, inv_idx].view(np.uint32),
        ), f"{alpha_name}: forward profile lost low mantissa bits!"

        # VJP bit-exact check on editable rows (0 ULP!) and exact 0.0 on fixed rows
        assert np.array_equal(
            np.asarray(g_tok)[edit_mask].view(np.uint32),
            ct_aa_np[res_to_tok[edit_mask], :20][:, fwd_idx].view(np.uint32),
        ), f"{alpha_name}: VJP token_seq lost low mantissa bits!"
        assert np.array_equal(
            np.asarray(g_qry)[edit_mask].view(np.uint32),
            ct_mq_np[res_to_tok[edit_mask], :20][:, fwd_idx].view(np.uint32),
        ), f"{alpha_name}: VJP msa_query_seq lost low mantissa bits!"
        assert np.array_equal(
            np.asarray(g_prf)[edit_mask].view(np.uint32),
            ct_pr_np[res_to_tok[edit_mask], :20][:, fwd_idx].view(np.uint32),
        ), f"{alpha_name}: VJP profile_seq lost low mantissa bits!"
        assert np.all(np.asarray(g_tok)[~edit_mask] == 0.0)
        assert np.all(np.asarray(g_qry)[~edit_mask] == 0.0)
        assert np.all(np.asarray(g_prf)[~edit_mask] == 0.0)

        # JVP bit-exact check (proves native forward-mode AD compatibility!)
        _, (dt_aa, dt_mq, dt_pr) = jax.jvp(_assemble_3, (t_j, q_j, p_j), (t_j, q_j, p_j))
        assert np.array_equal(
            np.asarray(dt_aa)[res_to_tok[edit_mask], :20].view(np.uint32),
            tok_np[edit_mask][:, inv_idx].view(np.uint32),
        )
        assert np.array_equal(
            np.asarray(dt_mq)[res_to_tok[edit_mask], :20].view(np.uint32),
            qry_np[edit_mask][:, inv_idx].view(np.uint32),
        )
        assert np.array_equal(
            np.asarray(dt_pr)[res_to_tok[edit_mask], :20].view(np.uint32),
            prf_np[edit_mask][:, inv_idx].view(np.uint32),
        )

        # JAXPR zero-matmul proof (no dot_general anywhere in fwd, vjp, or jvp!)
        fwd_prims = _collect_all_primitives(jax.make_jaxpr(_assemble_3)(t_j, q_j, p_j))
        vjp_prims = _collect_all_primitives(
            jax.make_jaxpr(lambda a, b, c, g: jax.vjp(_assemble_3, a, b, c)[1](g))(t_j, q_j, p_j, ct_j)
        )
        jvp_prims = _collect_all_primitives(
            jax.make_jaxpr(lambda a, b, c: jax.jvp(_assemble_3, (a, b, c), (a, b, c))[1])(t_j, q_j, p_j)
        )
        assert "dot_general" not in fwd_prims, f"{alpha_name}: unexpected dot_general in forward jaxpr"
        assert "dot_general" not in vjp_prims, f"{alpha_name}: unexpected dot_general in VJP jaxpr"
        assert "dot_general" not in jvp_prims, f"{alpha_name}: unexpected dot_general in JVP jaxpr"
        if alpha_name == "identity":
            # Canonical AF3 identity path performs zero channel gather/scatter ops
            assert "gather" not in fwd_prims, f"identity path must not emit gather: {fwd_prims}"

    # 2. FP64 bit-exact forward & VJP with active low mantissa bits (bits 0..15 of float64)
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        alpha_rand = alphabets[-1][1]
        prep64 = prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s64",
                        chains=[ProteinChainInput(chain_id="A", sequence="ACDEF")],
                        design_bindings=[DesignBinding(var_id="v", var_indices=(0, 1), chain_id="A", residue_indices=(1, 3))],
                        token_buckets=[8],
                        msa_crop_size=8,
                        feature_seed=23,
                    )
                ],
                design_vars={"v": 2},
                aa_alphabet=alpha_rand,
                precision_policy=PrecisionPolicy.fp64_unit(),
            )
        )
        st64 = prep64.state_statics["s64"]
        tp64 = prep64.topology_maps["s64"]
        mk64 = prep64.static_masks["s64"]
        hd64 = _make_hard_decision(
            step_index=0,
            var_seqs={"v": "CE"},
            state_chain_seqs={"s64": {"A": "ACDEF"}},
            aa_alphabet=alpha_rand,
        )
        id64 = fs.build_model_identity(st64, tp64, hd64)
        am64 = fs.prepare_atom_map(st64, tp64, hd64, mode="fixed_x")
        inv64 = np.asarray(af3_to_alphabet_permutation(alpha_rand), dtype=np.int32)
        fwd64 = np.asarray(alphabet_to_af3_permutation(alpha_rand), dtype=np.int32)
        ed64 = np.asarray(mk64.editable_residue_mask, dtype=bool)
        r2t64 = np.asarray(tp64.residue_to_token, dtype=np.int32)

        x64_bits = np.uint64(0x3FF0000000000000) + np.arange(1, 1 + 5 * 20, dtype=np.uint64).reshape(5, 20)
        x64 = jnp.asarray(x64_bits.view(np.float64))
        ct64_aa = np.zeros((8, 31), dtype=np.float64)
        ct64_aa[r2t64, :20] = (np.uint64(0x409E380000000000) + np.arange(1, 1 + 5 * 20, dtype=np.uint64).reshape(5, 20)).view(np.float64)

        hard_ids_64 = jnp.zeros((5,), dtype=jnp.int32)

        def _f64(z: jax.Array):
            b = StateSeqBinding(
                state_id="s64",
                continuous_seq=z,
                probs=z,
                pssm=z,
                hard_aa_ids=hard_ids_64,
                token_seq=z,
                msa_query_seq=z,
                profile_seq=z,
                diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )
            return fs.assemble_step_features(st64, tp64, mk64, am64, id64, b, alpha_rand, "fixed_x", rep_both).aatype_feat

        y64, vjp64 = jax.vjp(_f64, x64)
        (g64,) = vjp64(jnp.asarray(ct64_aa))
        assert np.array_equal(
            np.asarray(y64)[r2t64[ed64], :20].view(np.uint64),
            x64_bits.view(np.float64)[ed64][:, inv64].view(np.uint64),
        )
        assert np.array_equal(
            np.asarray(g64)[ed64].view(np.uint64),
            ct64_aa[r2t64[ed64], :20][:, fwd64].view(np.uint64),
        )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    # 3. Duplicate / non-bijective aa_alphabet explicitly rejected before any gather
    dup_alpha = ("A",) + AA_ALPHABET_AF3[:-1]  # length 20, duplicate "A", missing "V"
    prep_id = prepare_problem(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id="s_dup",
                    chains=[ProteinChainInput(chain_id="A", sequence="ACDEF")],
                    design_bindings=[DesignBinding(var_id="v", var_indices=(0,), chain_id="A", residue_indices=(0,))],
                    token_buckets=[8],
                    msa_crop_size=8,
                )
            ],
            design_vars={"v": 1},
        )
    )
    st_d, tp_d, mk_d = prep_id.state_statics["s_dup"], prep_id.topology_maps["s_dup"], prep_id.static_masks["s_dup"]
    hd_d = _make_hard_decision(step_index=0, var_seqs={"v": "A"}, state_chain_seqs={"s_dup": {"A": "ACDEF"}})
    id_d = fs.build_model_identity(st_d, tp_d, hd_d)
    am_d = fs.prepare_atom_map(st_d, tp_d, hd_d, mode="fixed_x")
    b_d = _make_one_hot_binding(state_id="s_dup", full_protein_seq="ACDEF", dtype=jnp.float32)
    with pytest.raises(ValueError, match="bijection"):
        fs.assemble_step_features(st_d, tp_d, mk_d, am_d, id_d, b_d, dup_alpha, "fixed_x", rep_both)

    # 4. Zero-residue ligand-only edge case works cleanly with both identity & reversed alphabets
    for alpha in (AA_ALPHABET_AF3, tuple(reversed(AA_ALPHABET_AF3))):
        prep_lig = prepare_problem(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="s_lig",
                        chains=[LigandChainInput(chain_id="L", ligand_spec=LigandSpec(kind="ccd", ccd_ids=("ATP",)))],
                        token_buckets=[64],
                        msa_crop_size=16,
                    )
                ],
                allow_zero_design_vars=True,
                aa_alphabet=alpha,
            )
        )
        st_l, tp_l, mk_l = prep_lig.state_statics["s_lig"], prep_lig.topology_maps["s_lig"], prep_lig.static_masks["s_lig"]
        hd_l = _make_hard_decision(
            step_index=0,
            var_seqs={},
            state_chain_seqs={"s_lig": {}},
            ligand_digests={"s_lig": {"L": st_l.ligands[0].ligand_digest}},
            aa_alphabet=alpha,
        )
        id_l = fs.build_model_identity(st_l, tp_l, hd_l)
        am_l = fs.prepare_atom_map(st_l, tp_l, hd_l, mode="dynamic_argmax")
        empty_seq = jnp.zeros((0, 20), dtype=jnp.float32)
        b_l = StateSeqBinding(
            state_id="s_lig",
            continuous_seq=empty_seq,
            probs=empty_seq,
            pssm=empty_seq,
            hard_aa_ids=jnp.zeros((0,), dtype=jnp.int32),
            token_seq=empty_seq,
            msa_query_seq=empty_seq,
            profile_seq=empty_seq,
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
        feats_l = fs.assemble_step_features(st_l, tp_l, mk_l, am_l, id_l, b_l, alpha, "dynamic_argmax", rep_both)
        assert feats_l.aatype_feat.shape == (64, 31)
        assert np.all(np.asarray(feats_l.aatype_feat)[: tp_l.num_tokens, AF3_UNK_AA_IDX] == 1.0)
