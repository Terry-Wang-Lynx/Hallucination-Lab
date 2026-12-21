"""Build the ligand_binder configuration from compact task options."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

from .._chains import expand_protein_chain_groups, single_chain
from .._common import UNSET, cfg_err, pos_float, pos_int, resolve_state_id
from .._config import assemble, loss_section, msa_count, read_preset, state_options

DEFAULT_PRESET_ID = "caffeine_binder_100"
LOSS_ID = "hallucination_lab.applications.ligand_binder.design_loss"
_PHASE = "ligand_binder.config"

_DEFAULT_LIGAND_LETTERS: Final[str] = "LMNOPQRSTUVWXYZCDEFGHIJK"


def _normalize_ligand_chains(
    raw_ligands: Sequence[Mapping[str, Any]],
    *,
    used_chain_ids: set[str],
) -> list[dict[str, Any]]:
    if not isinstance(raw_ligands, Sequence) or isinstance(raw_ligands, (str, bytes)) or not raw_ligands:
        raise cfg_err(_PHASE, "ligands", "ligands must be a non-empty list of ligand mappings.")

    lig_chains: list[dict[str, Any]] = []
    entity_copy_counts: dict[str, int] = {}
    used = set(used_chain_ids)

    for idx, raw_lig in enumerate(raw_ligands):
        field = f"ligands[{idx}]"
        if not isinstance(raw_lig, Mapping):
            raise cfg_err(_PHASE, field, f"{field} must be a mapping.")
        doc = copy.deepcopy(dict(raw_lig))

        raw_kind = doc.pop("kind", None)
        raw_lkind = doc.pop("ligand_kind", None)
        if raw_lkind is not None:
            lkind = str(raw_lkind)
            if raw_kind is not None and raw_kind not in ("ligand", lkind):
                raise cfg_err(_PHASE, f"{field}.kind", f"{field}.kind must be 'ligand' when ligand_kind is set, got {raw_kind!r}.")
        elif raw_kind is not None:
            lkind = str(raw_kind)
        else:
            lkind = ""
        if lkind not in ("ccd", "smiles", "user_ccd"):
            raise cfg_err(_PHASE, f"{field}.ligand_kind", f"Ligand kind must be ccd, smiles, or user_ccd, got {lkind!r}.")

        fallback_cid = next((ch for ch in _DEFAULT_LIGAND_LETTERS if ch not in used), f"L{idx + 1}")
        raw_cid = doc.pop("chain_id", fallback_cid)
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            raise cfg_err(_PHASE, f"{field}.chain_id", f"{field}.chain_id must be a non-empty string.")
        cid = raw_cid.strip()
        if cid in used:
            raise cfg_err(_PHASE, f"{field}.chain_id", f"Duplicate physical chain_id {cid!r} across protein/ligand chains.")
        used.add(cid)

        if "user_ccd_path" in doc and isinstance(doc["user_ccd_path"], Path):
            doc["user_ccd_path"] = str(doc["user_ccd_path"].expanduser())

        has_uccd_in = doc.get("user_ccd_mmcif") is not None
        has_uccd_p = doc.get("user_ccd_path") is not None
        if has_uccd_in and has_uccd_p:
            raise cfg_err(_PHASE, f"{field}.user_ccd_mmcif", f"{field} cannot specify both user_ccd_mmcif and user_ccd_path.")

        if lkind == "ccd":
            ccd_ids = doc.get("ccd_ids")
            if not isinstance(ccd_ids, Sequence) or isinstance(ccd_ids, (str, bytes)) or not ccd_ids:
                raise cfg_err(_PHASE, f"{field}.ccd_ids", f"CCD ligand {field} requires non-empty ccd_ids.")
            if doc.get("smiles") is not None:
                raise cfg_err(_PHASE, f"{field}.smiles", f"CCD ligand {field} cannot set smiles.")
        elif lkind == "smiles":
            smiles = doc.get("smiles")
            if not isinstance(smiles, str) or not smiles.strip():
                raise cfg_err(_PHASE, f"{field}.smiles", f"SMILES ligand {field} requires non-empty smiles.")
            if doc.get("ccd_ids"):
                raise cfg_err(_PHASE, f"{field}.ccd_ids", f"SMILES ligand {field} cannot set ccd_ids.")
        else:
            ccd_ids = doc.get("ccd_ids")
            if not isinstance(ccd_ids, Sequence) or isinstance(ccd_ids, (str, bytes)) or not ccd_ids:
                raise cfg_err(_PHASE, f"{field}.ccd_ids", f"user_ccd ligand {field} requires non-empty ccd_ids.")
            if not has_uccd_in and not has_uccd_p:
                raise cfg_err(
                    _PHASE,
                    f"{field}.user_ccd_mmcif",
                    f"user_ccd ligand {field} requires user_ccd_mmcif or user_ccd_path.",
                )
            if doc.get("smiles") is not None:
                raise cfg_err(_PHASE, f"{field}.smiles", f"user_ccd ligand {field} cannot set smiles.")

        beid = doc.get("business_entity_id")
        if beid is not None and (not isinstance(beid, str) or not beid.strip()):
            raise cfg_err(_PHASE, f"{field}.business_entity_id", f"{field}.business_entity_id must be a non-empty string.")
        if "copy_index" in doc and doc["copy_index"] is not None:
            copy_idx = pos_int(doc["copy_index"], f"{field}.copy_index", _PHASE)
            if isinstance(beid, str) and beid.strip():
                entity_copy_counts[beid.strip()] = max(entity_copy_counts.get(beid.strip(), 0), copy_idx)
        else:
            if isinstance(beid, str) and beid.strip():
                entity_copy_counts[beid.strip()] = entity_copy_counts.get(beid.strip(), 0) + 1
                copy_idx = entity_copy_counts[beid.strip()]
            else:
                copy_idx = 1

        chain_doc: dict[str, Any] = {
            "kind": "ligand",
            "chain_id": cid,
            "ligand_kind": lkind,
            "copy_index": copy_idx,
        }
        chain_doc.update(doc)
        chain_doc["copy_index"] = copy_idx
        lig_chains.append(chain_doc)

    return lig_chains


def build_config(
    *,
    preset: str | None = DEFAULT_PRESET_ID,
    weights_path: str | Path | None = None,
    root_seed: int = 0,
    eval_seed: int | None = None,
    feature_seed: Any = UNSET,
    # Single-chain protein shorthands
    length: int | None = None,
    sequence: str | None = None,
    protein_chain_id: str | None = None,
    editable_residues_1based: Sequence[int] | None = None,
    fixed_residues_1based: Mapping[Any, str] | Sequence[int] | None = None,
    unpaired_msa: str | None = None,
    unpaired_msa_path: str | Path | None = None,
    paired_msa: str | None = None,
    paired_msa_path: str | Path | None = None,
    templates: Sequence[Mapping[str, Any]] | None = None,
    var_id: str = "binder",
    # Multi-chain protein specification (shared sequence-group schema)
    chain_groups: Sequence[Mapping[str, Any]] | None = None,
    interactions: Sequence[Sequence[str]] | None = None,
    interaction_weights: Sequence[float] | None = None,
    # Ligands & pockets
    ligand: Mapping[str, Any] | None = None,
    ligands: Sequence[Mapping[str, Any]] | None = None,
    ligand_weights: Sequence[float] | Mapping[str, float] | None = None,
    candidate_pocket: Mapping[str, Any] | None = None,
    ligand_pockets: Mapping[str, Mapping[str, Any]] | None = None,
    # State & init
    state_id: str | None = None,
    token_buckets: Sequence[int] | None = None,
    init_mode: str = "random",
    init_std: float = 0.02,
    wt_logit_bonus: float = 1.0,
    noise_std: float = 0.03,
    # Loss weights & parameters
    folding_weight: float | None = None,
    assembly_weight: float | None = None,
    binding_weight: float | None = None,
    intra_contact_weight: float = 0.80,
    intra_entropy_weight: float = 0.20,
    intra_cutoff_A: float = 14.0,
    intra_top_k: int = 2,
    intra_seqsep: int = 9,
    inter_contact_weight: float = 5.0,
    interface_entropy_weight: float = 2.0,
    inter_cutoff_A: float = 14.0,
    inter_top_k: int = 2,
    inter_patch_size: int = 12,
    pocket_contact_weight: float = 0.45,
    ligand_coverage_weight: float = 0.35,
    pocket_entropy_weight: float = 0.20,
    contact_cutoff_A: float = 8.0,
    clash_cutoff_A: float = 2.3125,
    pocket_top_k: int = 3,
    pocket_size: int = 12,
    ligand_top_k: int = 2,
    helix_bias: float = 0.0,
    helix_bias_regions: Sequence[Mapping[str, Any]] | None = None,
    helix_cutoff_A: float = 6.0,
    symmetry: Mapping[str, Any] | None = None,
    # Engine passthroughs
    loss: Mapping[str, Any] | None = None,
    schedule: Mapping[str, Any] | None = None,
    optimizer: Mapping[str, Any] | None = None,
    eval_recycle_count: int = 1,
    num_msa: int | None = None,
    model: Mapping[str, Any] | None = None,
    precision: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
) -> dict[str, Any]:
    from .loss import normalize_ligand_binder_loss_params

    preset_data, _ = read_preset(__package__, DEFAULT_PRESET_ID, preset, _PHASE)

    single_args_used = any(
        x is not None
        for x in (
            length,
            sequence,
            protein_chain_id,
            editable_residues_1based,
            fixed_residues_1based,
            unpaired_msa,
            unpaired_msa_path,
            paired_msa,
            paired_msa_path,
            templates,
        )
    )
    if chain_groups is not None and single_args_used:
        raise cfg_err(
            _PHASE,
            "chain_groups",
            "Cannot combine chain_groups with single-chain protein arguments (length, sequence, protein_chain_id, editable/fixed residues, MSA, templates).",
        )

    protein_changed = chain_groups is not None or single_args_used
    if chain_groups is not None:
        prot_chains, design_vars, bindings, wt_seqs_by_var = expand_protein_chain_groups(
            chain_groups,
            phase=_PHASE,
            allow_fixed_residues_1based=True,
            reject_sequence_and_length=True,
            strict_templates=True,
        )
    else:
        prot_chains, design_vars, bindings, wt_seqs_by_var = single_chain(
            _PHASE, preset=preset_data["protein"] if preset_data else None, changed=protein_changed,
            var_id=var_id, chain_id=protein_chain_id, chain_field="protein_chain_id",
            length=length, sequence=sequence, editable=editable_residues_1based, fixed=fixed_residues_1based,
            unpaired_msa=unpaired_msa, unpaired_msa_path=unpaired_msa_path,
            paired_msa=paired_msa, paired_msa_path=paired_msa_path, templates=templates,
        )

    prot_ids = [str(c["chain_id"]) for c in prot_chains]

    if ligand is not None and ligands is not None:
        raise cfg_err(_PHASE, "ligands", "Pass either ligand or ligands, not both.")
    ligand_changed = ligand is not None or ligands is not None
    if ligands is not None:
        raw_ligands: Any = ligands
    elif ligand is not None:
        raw_ligands = [ligand]
    elif preset_data is not None:
        raw_ligands = preset_data["ligands"]
    else:
        raise cfg_err(_PHASE, "ligands", "Provide ligand or ligands when preset is None.")

    lig_chains = _normalize_ligand_chains(raw_ligands, used_chain_ids=set(prot_ids))
    lig_ids = [str(c["chain_id"]) for c in lig_chains]

    norm_lig_weights: list[float] | None = None
    if ligand_weights is not None:
        if isinstance(ligand_weights, Mapping):
            unknown_l = sorted(str(k) for k in ligand_weights.keys() if str(k).strip() not in lig_ids)
            if unknown_l:
                raise cfg_err(
                    _PHASE,
                    f"ligand_weights.{unknown_l[0]}",
                    f"Unknown ligand chain_id(s) in ligand_weights: {unknown_l}; known ligands: {lig_ids}.",
                )
            missing_l = [c for c in lig_ids if c not in {str(k).strip() for k in ligand_weights.keys()}]
            if missing_l:
                raise cfg_err(_PHASE, "ligand_weights", f"ligand_weights mapping missing ligand chain_id(s): {missing_l}.")
            lw_map = {str(k).strip(): pos_float(v, f"ligand_weights.{str(k).strip()}", _PHASE) for k, v in ligand_weights.items()}
            norm_lig_weights = [lw_map[c] for c in lig_ids]
        elif isinstance(ligand_weights, Sequence) and not isinstance(ligand_weights, (str, bytes)):
            norm_lig_weights = [pos_float(w, f"ligand_weights[{i}]", _PHASE) for i, w in enumerate(ligand_weights)]
        else:
            raise cfg_err(_PHASE, "ligand_weights", "ligand_weights must be a list of positive floats or a {ligand_chain_id: weight} mapping.")

    if candidate_pocket is not None and ligand_pockets is not None:
        raise cfg_err(_PHASE, "ligand_pockets", "Pass either candidate_pocket or ligand_pockets, not both.")
    eff_ligand_pockets: Mapping[str, Mapping[str, Any]] | None
    if candidate_pocket is not None:
        if not isinstance(candidate_pocket, Mapping):
            raise cfg_err(_PHASE, "candidate_pocket", "candidate_pocket must be a mapping.")
        eff_ligand_pockets = {lcid: copy.deepcopy(dict(candidate_pocket)) for lcid in lig_ids}
    else:
        eff_ligand_pockets = ligand_pockets

    complex_changed = protein_changed or ligand_changed
    eff_state_id = resolve_state_id(
        state_id,
        preset_state_id=str(preset_data["states"]["state_id"]) if (preset_data is not None and not complex_changed) else None,
        custom_default="ligand_binder_design",
        phase=_PHASE,
    )

    state: dict[str, Any] = {
        "state_id": eff_state_id,
        "chains": [*prot_chains, *lig_chains],
        "design_bindings": bindings,
    }
    state_options(state, token_buckets, feature_seed, preset_data, complex_changed, _PHASE)

    if loss is None:
        meta_params, _ = normalize_ligand_binder_loss_params(
            state_id=eff_state_id,
            protein_chain_ids=prot_ids,
            ligand_chain_ids=lig_ids,
            interactions=interactions,
            interaction_weights=interaction_weights,
            ligand_weights=norm_lig_weights,
            ligand_pockets=eff_ligand_pockets,
            folding_weight=folding_weight,
            assembly_weight=assembly_weight,
            binding_weight=binding_weight,
            intra_contact_weight=intra_contact_weight,
            intra_entropy_weight=intra_entropy_weight,
            intra_cutoff_A=intra_cutoff_A,
            intra_top_k=intra_top_k,
            intra_seqsep=intra_seqsep,
            inter_contact_weight=inter_contact_weight,
            interface_entropy_weight=interface_entropy_weight,
            inter_cutoff_A=inter_cutoff_A,
            inter_top_k=inter_top_k,
            inter_patch_size=inter_patch_size,
            pocket_contact_weight=pocket_contact_weight,
            ligand_coverage_weight=ligand_coverage_weight,
            pocket_entropy_weight=pocket_entropy_weight,
            contact_cutoff_A=contact_cutoff_A,
            clash_cutoff_A=clash_cutoff_A,
            pocket_top_k=pocket_top_k,
            pocket_size=pocket_size,
            ligand_top_k=ligand_top_k,
            helix_bias=helix_bias,
            helix_bias_regions=helix_bias_regions,
            helix_cutoff_A=helix_cutoff_A,
            symmetry=symmetry,
        )
        loss = loss_section(LOSS_ID, meta_params)

    return assemble(
        _PHASE, [state], design_vars, wt_seqs_by_var,
        init_mode=str(init_mode), init_std=init_std,
        wt_logit_bonus=wt_logit_bonus, noise_std=noise_std,
        loss=loss, schedule=schedule, optimizer=optimizer,
        num_msa=msa_count(prot_chains, num_msa, _PHASE, paired=True), model=model, precision=precision,
        weights_path=weights_path, eval_recycle_count=eval_recycle_count,
        root_seed=root_seed, eval_seed=eval_seed, overrides=overrides,
    )
