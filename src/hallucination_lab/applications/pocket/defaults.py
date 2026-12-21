"""Build the pocket configuration from compact task options."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .._chains import build_ligand_chain, normalize_protein_chain_specs
from .._common import UNSET, cfg_err, pos_int, resolve_state_id, unique_pos_ints, validate_aa_sequence
from .._config import assemble, loss_section, msa_count, read_preset, state_options
from .structure import extract_reference_scaffold_pairs

DEFAULT_PRESET_ID = "ntf2_cortisol"
LOSS_ID = "hallucination_lab.applications.pocket.design_loss"
_PHASE = "pocket.config"


def load_preset_data(name=DEFAULT_PRESET_ID):
    return read_preset(__package__, DEFAULT_PRESET_ID, name, _PHASE)


def _normalize_protein_chains(
    *,
    preset_data: dict[str, Any] | None,
    protein_chains: Sequence[Mapping[str, Any]] | None,
    sequence: str | None,
    protein_chain_id: str | None,
) -> tuple[list[dict[str, Any]], bool]:
    if protein_chains is not None and sequence is not None:
        raise cfg_err(_PHASE, "protein_chains", "Pass either protein_chains or sequence, not both.")
    if protein_chains is not None:
        return (
            normalize_protein_chain_specs(
                protein_chains,
                field="protein_chains",
                phase=_PHASE,
                default_templates_empty=True,
            ),
            True,
        )

    if sequence is not None:
        seq = validate_aa_sequence(sequence, "sequence", _PHASE)
        cid = str(protein_chain_id if protein_chain_id is not None else "A").strip()
        if not cid:
            raise cfg_err(_PHASE, "protein_chain_id", "protein_chain_id must be non-empty.")
        return [{
            "kind": "protein",
            "chain_id": cid,
            "sequence": seq,
            "unpaired_msa": "",
            "paired_msa": "",
            "templates": [],
        }], True

    if preset_data is None:
        raise cfg_err(_PHASE, "sequence", "Provide sequence or protein_chains when preset is None.")
    sc = preset_data["scaffold"]
    cid = str(protein_chain_id if protein_chain_id is not None else sc["chain_id"]).strip()
    if not cid:
        raise cfg_err(_PHASE, "protein_chain_id", "protein_chain_id must be non-empty.")
    return [{
        "kind": "protein",
        "chain_id": cid,
        "business_entity_id": sc["business_entity_id"],
        "sequence": sc["sequence"],
        "unpaired_msa": "",
        "paired_msa": "",
        "templates": [],
    }], False


def _normalize_pocket_map(
    raw: Mapping[str, Sequence[int]] | Sequence[int] | None,
    prot_chains: Sequence[Mapping[str, Any]],
    preset_data: dict[str, Any] | None,
    scaffold_changed: bool,
) -> dict[str, list[int]]:
    lens = {str(c["chain_id"]): len(str(c["sequence"])) for c in prot_chains}
    if raw is None:
        if preset_data is not None and not scaffold_changed:
            cid = str(prot_chains[0]["chain_id"])
            return {cid: sorted(int(r) for r in preset_data["scaffold"]["pocket_residues_1based"])}
        raise cfg_err(_PHASE, "pocket_residues_1based", "pocket_residues_1based is required for a custom scaffold.")
    if isinstance(raw, Mapping):
        if not raw:
            raise cfg_err(_PHASE, "pocket_residues_1based", "pocket_residues_1based mapping must not be empty.")
        out: dict[str, list[int]] = {}
        for cid, idxs in raw.items():
            cids = str(cid).strip()
            if cids not in lens:
                raise cfg_err(_PHASE, f"pocket_residues_1based.{cids}", f"Pocket chain {cids!r} not in protein chains {sorted(lens)}.")
            vals = sorted(unique_pos_ints(idxs, f"pocket_residues_1based.{cids}", _PHASE))
            if max(vals) > lens[cids]:
                raise cfg_err(_PHASE, f"pocket_residues_1based.{cids}", f"Pocket residue exceeds chain {cids!r} length {lens[cids]}.")
            out[cids] = vals
        return out
    if len(prot_chains) != 1:
        raise cfg_err(_PHASE, "pocket_residues_1based", "Use {chain_id: [1-based residues]} for multi-chain pockets.")
    cid = str(prot_chains[0]["chain_id"])
    vals = sorted(unique_pos_ints(raw, "pocket_residues_1based", _PHASE))
    if max(vals) > lens[cid]:
        raise cfg_err(_PHASE, "pocket_residues_1based", f"Pocket residue exceeds chain {cid!r} length {lens[cid]}.")
    return {cid: vals}


def build_config(
    *,
    preset: str | None = DEFAULT_PRESET_ID,
    weights_path: str | Path | None = None,
    root_seed: int = 0,
    eval_seed: int | None = None,
    feature_seed: Any = UNSET,
    protein_chains: Sequence[Mapping[str, Any]] | None = None,
    sequence: str | None = None,
    protein_chain_id: str | None = None,
    pocket_residues_1based: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
    ligand: Mapping[str, Any] | None = None,
    ligands: Sequence[Mapping[str, Any]] | None = None,
    ligand_pocket_map: Mapping[str, Mapping[str, Sequence[int]] | Sequence[int]] | None = None,
    reference_structure: str | Path | None = None,
    reference_chain_map: Mapping[str, str] | None = None,
    reference_scaffold_pairs: Sequence[Sequence[Any]] | None = None,
    use_reference_scaffold: bool | None = None,
    state_id: str | None = None,
    var_id: str = "pocket",
    token_buckets: Sequence[int] | None = None,
    init_mode: str = "random",
    init_std: float = 0.02,
    wt_logit_bonus: float = 1.0,
    noise_std: float = 0.03,
    pocket_contact_weight: float = 0.45,
    ligand_coverage_weight: float = 0.35,
    pocket_entropy_weight: float = 0.20,
    scaffold_weight: float = 0.25,
    contact_cutoff_A: float = 8.0,
    clash_cutoff_A: float = 2.3125,
    pocket_top_k: int = 3,
    ligand_top_k: int = 2,
    loss: Mapping[str, Any] | None = None,
    schedule: Mapping[str, Any] | None = None,
    optimizer: Mapping[str, Any] | None = None,
    eval_recycle_count: int = 1,
    num_msa: int | None = None,
    model: Mapping[str, Any] | None = None,
    precision: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
) -> dict[str, Any]:
    from .loss import normalize_pocket_loss_params

    preset_data, _ = load_preset_data(preset)

    prot_chains, scaffold_changed = _normalize_protein_chains(
        preset_data=preset_data,
        protein_chains=protein_chains,
        sequence=sequence,
        protein_chain_id=protein_chain_id,
    )
    prot_seq_by_id = {str(c["chain_id"]): str(c["sequence"]) for c in prot_chains}
    pocket_by_chain = _normalize_pocket_map(pocket_residues_1based, prot_chains, preset_data, scaffold_changed)

    if ligand is not None and ligands is not None:
        raise cfg_err(_PHASE, "ligands", "Pass either ligand or ligands, not both.")
    raw_ligands: Sequence[Mapping[str, Any]]
    ligand_changed = False
    if ligands is not None:
        if not isinstance(ligands, Sequence) or isinstance(ligands, (str, bytes)) or not ligands:
            raise cfg_err(_PHASE, "ligands", "ligands must be a non-empty list of ligand dicts.")
        raw_ligands = ligands
        ligand_changed = True
    elif ligand is not None:
        raw_ligands = [ligand]
        ligand_changed = True
    elif preset_data is not None:
        raw_ligands = preset_data["ligands"]
    else:
        raise cfg_err(_PHASE, "ligands", "Provide ligand or ligands when preset is None.")

    lig_chains: list[dict[str, Any]] = []
    used_ids = set(prot_seq_by_id.keys())
    default_lig_letters = "CDEFGHIJKLMNOPQRSTUVWXYZ"
    for idx, raw_lig in enumerate(raw_ligands):
        fallback_cid = next((ch for ch in default_lig_letters if ch not in used_ids), f"L{idx + 1}")
        lchain = build_ligand_chain(raw_lig, default_chain_id=fallback_cid, field=f"ligands[{idx}]", phase=_PHASE)
        cid = str(lchain["chain_id"])
        if cid in used_ids:
            raise cfg_err(_PHASE, f"ligands[{idx}].chain_id", f"Duplicate chain_id {cid!r} across protein/ligand chains.")
        used_ids.add(cid)
        lig_chains.append(lchain)
    lig_ids = [str(c["chain_id"]) for c in lig_chains]

    # Resolve optional scaffold reference pairs
    if reference_structure is not None and reference_scaffold_pairs is not None:
        raise cfg_err(_PHASE, "reference_structure", "Pass either reference_structure or reference_scaffold_pairs, not both.")
    eff_use_ref = (
        bool(use_reference_scaffold)
        if use_reference_scaffold is not None
        else (
            reference_structure is not None
            or reference_scaffold_pairs is not None
            or (preset_data is not None and not scaffold_changed)
        )
    )
    use_preset_ref = False
    explicit_ref_pairs: list[list[Any]] | None = None
    if not eff_use_ref:
        explicit_ref_pairs = []
    elif reference_structure is not None:
        explicit_ref_pairs = extract_reference_scaffold_pairs(
            reference_structure,
            prot_seq_by_id,
            excluded_residues_by_chain_1based=pocket_by_chain,
            chain_map=reference_chain_map,
        )
    elif reference_scaffold_pairs is not None:
        if not isinstance(reference_scaffold_pairs, Sequence) or isinstance(reference_scaffold_pairs, (str, bytes)):
            raise cfg_err(_PHASE, "reference_scaffold_pairs", "reference_scaffold_pairs must be a list of [c1, r1, c2, r2, bin].")
        explicit_ref_pairs = []
        for idx, item in enumerate(reference_scaffold_pairs):
            if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 5:
                raise cfg_err(_PHASE, f"reference_scaffold_pairs[{idx}]", "Each reference pair must be [chain1, res1_1b, chain2, res2_1b, bin_idx].")
            c1, c2 = str(item[0]).strip(), str(item[2]).strip()
            if c1 not in prot_seq_by_id or c2 not in prot_seq_by_id:
                raise cfg_err(
                    _PHASE,
                    f"reference_scaffold_pairs[{idx}]",
                    f"Reference pair chain ({c1!r}, {c2!r}) not in protein chains {sorted(prot_seq_by_id)}.",
                )
            r1 = pos_int(item[1], f"reference_scaffold_pairs[{idx}][1]", _PHASE)
            r2 = pos_int(item[3], f"reference_scaffold_pairs[{idx}][3]", _PHASE)
            if r1 > len(prot_seq_by_id[c1]) or r2 > len(prot_seq_by_id[c2]):
                raise cfg_err(
                    _PHASE,
                    f"reference_scaffold_pairs[{idx}]",
                    f"Reference pair ({c1}:{r1}, {c2}:{r2}) exceeds protein chain length "
                    f"({c1}:{len(prot_seq_by_id[c1])}, {c2}:{len(prot_seq_by_id[c2])}).",
                )
            explicit_ref_pairs.append([c1, r1, c2, r2, item[4]])
    elif preset_data is not None and not scaffold_changed:
        use_preset_ref = True
    elif use_reference_scaffold is True:
        raise cfg_err(
            _PHASE,
            "use_reference_scaffold",
            "use_reference_scaffold=True requires the built-in preset scaffold, reference_structure, or reference_scaffold_pairs.",
        )
    else:
        explicit_ref_pairs = []

    # Build design_bindings across one or multiple protein chains (all non-pocket sites stay fixed).
    bindings: list[dict[str, Any]] = []
    wt_chars: list[str] = []
    cursor = 0
    for pc in prot_chains:
        cid = str(pc["chain_id"])
        res_1b = pocket_by_chain.get(cid)
        if not res_1b:
            continue
        seq = prot_seq_by_id[cid]
        bindings.append({
            "var_id": var_id,
            "var_indices": list(range(cursor, cursor + len(res_1b))),
            "chain_id": cid,
            "residue_indices": [r - 1 for r in res_1b],
        })
        wt_chars.extend(seq[r - 1] for r in res_1b)
        cursor += len(res_1b)

    eff_state_id = resolve_state_id(
        state_id,
        preset_state_id=str(preset_data["states"]["state_id"]) if (preset_data is not None and not scaffold_changed and not ligand_changed) else None,
        custom_default="pocket_design",
        phase=_PHASE,
    )
    state: dict[str, Any] = {
        "state_id": eff_state_id,
        "chains": [*prot_chains, *lig_chains],
        "design_bindings": bindings,
    }
    state_options(state, token_buckets, feature_seed, preset_data, scaffold_changed or ligand_changed, _PHASE)
    wt_pocket_seq = "".join(wt_chars)

    if loss is None:
        norm_lpm: dict[str, dict[str, list[int]]] | None = None
        if ligand_pocket_map is not None:
            norm_lpm = {}
            for lcid, raw_p in ligand_pocket_map.items():
                lcids = str(lcid).strip()
                if lcids not in lig_ids:
                    raise cfg_err(_PHASE, f"ligand_pocket_map.{lcids}", f"Unknown ligand chain {lcids!r}; expected one of {lig_ids}.")
                norm_lpm[lcids] = _normalize_pocket_map(raw_p, prot_chains, None, True)
        meta_params, rt_params = normalize_pocket_loss_params(
            preset=preset if use_preset_ref else None,
            state_id=eff_state_id,
            pocket_residues_1based=pocket_by_chain,
            ligand_chain_ids=lig_ids,
            ligand_pocket_map=norm_lpm,
            reference_scaffold_pairs=None if use_preset_ref else (explicit_ref_pairs or []),
            pocket_contact_weight=pocket_contact_weight,
            ligand_coverage_weight=ligand_coverage_weight,
            pocket_entropy_weight=pocket_entropy_weight,
            scaffold_weight=scaffold_weight if (use_preset_ref or bool(explicit_ref_pairs)) else 0.0,
            contact_cutoff_A=contact_cutoff_A,
            clash_cutoff_A=clash_cutoff_A,
            pocket_top_k=pocket_top_k,
            ligand_top_k=ligand_top_k,
        )
        if not rt_params["reference_scaffold_pairs"]:
            meta_params["scaffold_weight"] = 0.0
        loss = loss_section(LOSS_ID, meta_params)

    return assemble(
        _PHASE, [state], {var_id: cursor}, {var_id: wt_pocket_seq},
        init_mode=init_mode, init_std=init_std,
        wt_logit_bonus=wt_logit_bonus, noise_std=noise_std,
        loss=loss, schedule=schedule, optimizer=optimizer,
        num_msa=msa_count(prot_chains, num_msa, _PHASE), model=model, precision=precision,
        weights_path=weights_path, eval_recycle_count=eval_recycle_count,
        root_seed=root_seed, eval_seed=eval_seed, overrides=overrides,
    )
