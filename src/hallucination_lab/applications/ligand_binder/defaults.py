"""Packaged preset and engine v1 config assembly for Ligand Binder Design.

Supports single-chain or multi-chain de novo / redesign binding proteins,
one or more individually identified fixed ligands (CCD, SMILES, or user_ccd),
dynamic candidate pockets (full protein, chain/residue-restricted, or joint
multi-chain pockets), optional global/local helix bias, and optional cyclic
(C2 / C3 / C4) symmetry on protein chains.

Pure standard library at import time (NumPy is imported lazily only inside
``build_wt_noisy_init_vars`` when ``init_mode='wt_noisy'``).
"""

from __future__ import annotations

import copy
import functools
import hashlib
from importlib import resources
import json
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

from hallucination_lab.applications._chains import (
    apply_multivar_problem_init,
    expand_protein_chain_groups,
    normalize_templates_list,
    resolve_chain_editability,
)
from hallucination_lab.applications._common import (
    AF3_CANONICAL_AA,
    UNSET,
    apply_overrides_safely,
    build_colabdesign_40_40_20_schedule,
    cfg_err,
    deep_merge,
    default_adam_optimizer,
    normalize_overrides,
    pos_float,
    pos_int,
    resolve_state_id,
    validate_aa_sequence,
    validate_seed,
)

DEFAULT_PRESET_ID: Final[str] = "caffeine_binder_100"
AVAILABLE_PRESETS: Final[tuple[str, ...]] = (DEFAULT_PRESET_ID,)
LIGAND_BINDER_LOSS_ID: Final[str] = "hallucination_lab.applications.ligand_binder.design_loss"
LIGAND_BINDER_LOSS_VERSION: Final[str] = "1.0.0"
LIGAND_BINDER_LOSS_COMPARABILITY_SCOPE: Final[str] = "hallucination_lab.applications.ligand_binder.design_loss.v1"
LIGAND_BINDER_LOSS_LOCATOR: Final[str] = "hallucination_lab.applications.ligand_binder.loss:build_ligand_binder_loss"
LIGAND_BINDER_DEFAULT_LOSS_REF: Final[str] = "ligand_binder_loss"

_PRESET_FILES: Final[dict[str, str]] = {DEFAULT_PRESET_ID: "caffeine_binder_100.json"}
_PHASE: Final[str] = "ligand_binder.config"

_DEFAULT_LIGAND_LETTERS: Final[str] = "LMNOPQRSTUVWXYZCDEFGHIJK"


@functools.lru_cache(maxsize=4)
def _load_preset_cached(preset_id: str) -> tuple[dict[str, Any], str]:
    filename = _PRESET_FILES.get(preset_id)
    if filename is None:
        raise cfg_err(
            _PHASE,
            "preset",
            f"Unknown Ligand Binder preset {preset_id!r}; expected one of {list(AVAILABLE_PRESETS)}.",
        )
    raw = resources.files("hallucination_lab.applications.ligand_binder.data").joinpath(filename).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("preset_id") != preset_id:
        raise cfg_err(_PHASE, "preset", f"Corrupt built-in Ligand Binder preset payload for {preset_id!r}.")
    return data, hashlib.sha256(raw).hexdigest()


def load_preset_data(preset_id: str = DEFAULT_PRESET_ID) -> tuple[dict[str, Any], str]:
    data, digest = _load_preset_cached(preset_id)
    return copy.deepcopy(data), digest


def get_preset_digest(preset_id: str = DEFAULT_PRESET_ID) -> str:
    _, digest = _load_preset_cached(preset_id)
    return digest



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



def _build_ligand_binder_config_unvalidated(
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
    """Assemble a merged Ligand Binder v1 engine config before runtime effective-binding loss validation."""
    from hallucination_lab.applications.ligand_binder.loss import (  # noqa: PLC0415
        normalize_ligand_binder_loss_params,
    )

    preset_data: dict[str, Any] | None = None
    if preset is not None:
        preset_data, _ = load_preset_data(preset)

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
        if length is not None and sequence is not None:
            raise cfg_err(_PHASE, "length", "Pass either length or sequence, not both.")
        if unpaired_msa is not None and unpaired_msa_path is not None:
            raise cfg_err(_PHASE, "unpaired_msa", "Pass either unpaired_msa or unpaired_msa_path, not both.")
        if paired_msa is not None and paired_msa_path is not None:
            raise cfg_err(_PHASE, "paired_msa", "Pass either paired_msa or paired_msa_path, not both.")
        if not isinstance(var_id, str) or not var_id.strip():
            raise cfg_err(_PHASE, "var_id", f"var_id must be a non-empty string, got {var_id!r}.")
        eff_var_id = var_id.strip()

        if sequence is not None:
            eff_seq: str | None = validate_aa_sequence(sequence, "sequence", _PHASE)
            eff_len = len(eff_seq)
        elif length is not None:
            eff_seq = None
            eff_len = pos_int(length, "length", _PHASE)
        elif preset_data is not None:
            eff_seq = None
            eff_len = int(preset_data["protein"]["length"])
        else:
            raise cfg_err(_PHASE, "length", "Provide length, sequence, or chain_groups when preset is None.")

        raw_cid = protein_chain_id if protein_chain_id is not None else (preset_data["protein"]["chain_id"] if preset_data is not None else "A")
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            raise cfg_err(_PHASE, "protein_chain_id", f"protein_chain_id must be a non-empty string, got {raw_cid!r}.")
        eff_cid = raw_cid.strip()

        eff_edit, core_fixed_0b = resolve_chain_editability(
            eff_len=eff_len,
            eff_seq=eff_seq,
            editable_residues_1based=editable_residues_1based,
            fixed_residues_1based=fixed_residues_1based,
            phase=_PHASE,
        )
        pdoc: dict[str, Any] = {
            "kind": "protein",
            "chain_id": eff_cid,
            "business_entity_id": (
                str(preset_data["protein"]["business_entity_id"])
                if (preset_data is not None and not protein_changed)
                else eff_var_id
            ),
            "copy_index": 1,
            "templates": normalize_templates_list(templates, field="templates", phase=_PHASE),
        }
        if eff_seq is not None:
            pdoc["sequence"] = eff_seq
        else:
            pdoc["length"] = eff_len
            if core_fixed_0b:
                pdoc["fixed_residues"] = core_fixed_0b
        if unpaired_msa_path is not None:
            pdoc["unpaired_msa_path"] = str(Path(unpaired_msa_path).expanduser())
        else:
            pdoc["unpaired_msa"] = "" if unpaired_msa is None else str(unpaired_msa)
        if paired_msa_path is not None:
            pdoc["paired_msa_path"] = str(Path(paired_msa_path).expanduser())
        else:
            pdoc["paired_msa"] = "" if paired_msa is None else str(paired_msa)

        prot_chains = [pdoc]
        design_vars = {eff_var_id: len(eff_edit)}
        bindings = [{
            "var_id": eff_var_id,
            "var_indices": list(range(len(eff_edit))),
            "chain_id": eff_cid,
            "residue_indices": [r - 1 for r in eff_edit],
        }]
        wt_seqs_by_var = {eff_var_id: "".join(eff_seq[r - 1] for r in eff_edit)} if eff_seq is not None else {}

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
    if token_buckets is not None:
        if token_buckets:
            state["token_buckets"] = [pos_int(b, "token_buckets", _PHASE) for b in token_buckets]
    elif preset_data is not None and not complex_changed:
        state["token_buckets"] = list(preset_data["states"]["token_buckets"])

    raw_fs = (preset_data["states"]["feature_seed"] if preset_data is not None else 101) if feature_seed is UNSET else feature_seed
    if raw_fs is not None:
        state["feature_seed"] = validate_seed(raw_fs, "feature_seed", _PHASE)

    ov = normalize_overrides(overrides, _PHASE)
    if weights_path is not None:
        ov = deep_merge(ov, {"model": {"weights_path": str(Path(weights_path).expanduser())}})
    eff_root_seed = validate_seed(root_seed, "root_seed", _PHASE)
    if isinstance(ov.get("run"), Mapping) and "root_seed" in ov["run"]:
        eff_root_seed = validate_seed(ov["run"]["root_seed"], "run.root_seed", _PHASE)

    problem: dict[str, Any] = {
        "aa_alphabet": list(AF3_CANONICAL_AA),
        "design_vars": design_vars,
        "states": [state],
    }
    ov_prob = ov.get("problem") if isinstance(ov.get("problem"), Mapping) else {}
    apply_multivar_problem_init(
        problem,
        init_mode=str(init_mode),
        ov_prob=ov_prob,
        design_vars=design_vars,
        wt_seqs_by_var=wt_seqs_by_var,
        seed=eff_root_seed,
        init_std=init_std,
        wt_logit_bonus=wt_logit_bonus,
        noise_std=noise_std,
        phase=_PHASE,
    )

    if loss is not None:
        engine_loss = copy.deepcopy(dict(loss))
    else:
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
        engine_loss = {
            "id": LIGAND_BINDER_LOSS_ID,
            "version": LIGAND_BINDER_LOSS_VERSION,
            "params": {k: v for k, v in meta_params.items() if v is not None},
            "direction": "minimize",
            "comparability_scope": LIGAND_BINDER_LOSS_COMPARABILITY_SCOPE,
        }

    has_any_msa = any(
        bool(str(c.get("unpaired_msa") or "").strip())
        or bool(c.get("unpaired_msa_path"))
        or bool(str(c.get("paired_msa") or "").strip())
        or bool(c.get("paired_msa_path"))
        for c in prot_chains
    )
    eff_num_msa = pos_int(num_msa, "num_msa", _PHASE) if num_msa is not None else (
        int(preset_data["states"]["num_msa"])
        if (preset_data is not None and not complex_changed and not has_any_msa)
        else (64 if has_any_msa else 2)
    )
    engine_model: dict[str, Any] = {
        "backend": "af3",
        "num_msa": eff_num_msa,
        "msa_sampling": "fixed",
        "remat_pairformer": True,
        "remat_recycle": True,
        "execution_mode": "auto",
    }
    if model is not None:
        engine_model.update(copy.deepcopy(dict(model)))

    cfg: dict[str, Any] = {
        "version": 1,
        "problem": problem,
        "loss": engine_loss,
        "schedule": copy.deepcopy(dict(schedule)) if schedule is not None else build_colabdesign_40_40_20_schedule(phase=_PHASE),
        "optimizer": copy.deepcopy(dict(optimizer)) if optimizer is not None else default_adam_optimizer(0.1),
        "eval": {
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": int(eval_recycle_count),
            "rng_policy": "fixed",
        },
        "model": engine_model,
        "run": {
            "root_seed": eff_root_seed,
            "eval_seed": eval_seed,
            "vjp_mode": "auto",
            "return_aux_embeddings": False,
            "retain_distograms": True,
        },
    }
    if precision is not None:
        cfg["precision"] = copy.deepcopy(dict(precision))
    return apply_overrides_safely(cfg, ov, app_loss_id=LIGAND_BINDER_LOSS_ID)


def build_ligand_binder_config(
    *,
    preset: str | None = DEFAULT_PRESET_ID,
    weights_path: str | Path | None = None,
    root_seed: int = 0,
    eval_seed: int | None = None,
    feature_seed: Any = UNSET,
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
    chain_groups: Sequence[Mapping[str, Any]] | None = None,
    interactions: Sequence[Sequence[str]] | None = None,
    interaction_weights: Sequence[float] | None = None,
    ligand: Mapping[str, Any] | None = None,
    ligands: Sequence[Mapping[str, Any]] | None = None,
    ligand_weights: Sequence[float] | Mapping[str, float] | None = None,
    candidate_pocket: Mapping[str, Any] | None = None,
    ligand_pockets: Mapping[str, Mapping[str, Any]] | None = None,
    state_id: str | None = None,
    token_buckets: Sequence[int] | None = None,
    init_mode: str = "random",
    init_std: float = 0.02,
    wt_logit_bonus: float = 1.0,
    noise_std: float = 0.03,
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
    loss: Mapping[str, Any] | None = None,
    schedule: Mapping[str, Any] | None = None,
    optimizer: Mapping[str, Any] | None = None,
    eval_recycle_count: int = 1,
    num_msa: int | None = None,
    model: Mapping[str, Any] | None = None,
    precision: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Assemble a standard Hallucination Lab v1 engine config for Ligand Binder Design."""
    from hallucination_lab.applications.ligand_binder.loss import (  # noqa: PLC0415
        validate_merged_ligand_binder_config,
    )

    merged = _build_ligand_binder_config_unvalidated(
        preset=preset,
        weights_path=weights_path,
        root_seed=root_seed,
        eval_seed=eval_seed,
        feature_seed=feature_seed,
        length=length,
        sequence=sequence,
        protein_chain_id=protein_chain_id,
        editable_residues_1based=editable_residues_1based,
        fixed_residues_1based=fixed_residues_1based,
        unpaired_msa=unpaired_msa,
        unpaired_msa_path=unpaired_msa_path,
        paired_msa=paired_msa,
        paired_msa_path=paired_msa_path,
        templates=templates,
        var_id=var_id,
        chain_groups=chain_groups,
        interactions=interactions,
        interaction_weights=interaction_weights,
        ligand=ligand,
        ligands=ligands,
        ligand_weights=ligand_weights,
        candidate_pocket=candidate_pocket,
        ligand_pockets=ligand_pockets,
        state_id=state_id,
        token_buckets=token_buckets,
        init_mode=init_mode,
        init_std=init_std,
        wt_logit_bonus=wt_logit_bonus,
        noise_std=noise_std,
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
        loss=loss,
        schedule=schedule,
        optimizer=optimizer,
        eval_recycle_count=eval_recycle_count,
        num_msa=num_msa,
        model=model,
        precision=precision,
        overrides=overrides,
    )
    validate_merged_ligand_binder_config(merged, phase=_PHASE)
    return merged
