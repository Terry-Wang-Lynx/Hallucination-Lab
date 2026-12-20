"""Packaged preset and engine v1 config assembly for De novo Design.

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
    normalize_templates_list,
    resolve_chain_editability,
)
from hallucination_lab.applications._common import (
    AF3_CANONICAL_AA,
    UNSET,
    apply_overrides_safely,
    apply_problem_init,
    build_colabdesign_40_40_20_schedule,
    cfg_err,
    deep_merge,
    default_adam_optimizer,
    normalize_overrides,
    pos_int,
    resolve_state_id,
    validate_aa_sequence,
    validate_seed,
)

DEFAULT_PRESET_ID: Final[str] = "monomer_100"
AVAILABLE_PRESETS: Final[tuple[str, ...]] = (DEFAULT_PRESET_ID,)
DENOVO_LOSS_ID: Final[str] = "hallucination_lab.applications.denovo.design_loss"
DENOVO_LOSS_VERSION: Final[str] = "1.0.0"
DENOVO_LOSS_COMPARABILITY_SCOPE: Final[str] = "hallucination_lab.applications.denovo.design_loss.v1"
DENOVO_LOSS_LOCATOR: Final[str] = "hallucination_lab.applications.denovo.loss:build_denovo_loss"
DENOVO_DEFAULT_LOSS_REF: Final[str] = "denovo_loss"

_PRESET_FILES: Final[dict[str, str]] = {DEFAULT_PRESET_ID: "monomer_100.json"}
_PHASE: Final[str] = "denovo.config"


@functools.lru_cache(maxsize=4)
def _load_preset_cached(preset_id: str) -> tuple[dict[str, Any], str]:
    filename = _PRESET_FILES.get(preset_id)
    if filename is None:
        raise cfg_err(_PHASE, "preset", f"Unknown De novo preset {preset_id!r}; expected one of {list(AVAILABLE_PRESETS)}.")
    raw = resources.files("hallucination_lab.applications.denovo.data").joinpath(filename).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("preset_id") != preset_id:
        raise cfg_err(_PHASE, "preset", f"Corrupt built-in De novo preset payload for {preset_id!r}.")
    return data, hashlib.sha256(raw).hexdigest()


def load_preset_data(preset_id: str = DEFAULT_PRESET_ID) -> tuple[dict[str, Any], str]:
    data, digest = _load_preset_cached(preset_id)
    return copy.deepcopy(data), digest


def get_preset_digest(preset_id: str = DEFAULT_PRESET_ID) -> str:
    _, digest = _load_preset_cached(preset_id)
    return digest



def _build_denovo_config_unvalidated(
    *,
    preset: str | None = DEFAULT_PRESET_ID,
    weights_path: str | Path | None = None,
    root_seed: int = 0,
    eval_seed: int | None = None,
    feature_seed: Any = UNSET,
    length: int | None = None,
    sequence: str | None = None,
    chain_id: str | None = None,
    editable_residues_1based: Sequence[int] | None = None,
    fixed_residues_1based: Mapping[Any, str] | Sequence[int] | None = None,
    unpaired_msa: str | None = None,
    unpaired_msa_path: str | Path | None = None,
    paired_msa: str | None = None,
    paired_msa_path: str | Path | None = None,
    templates: Sequence[Mapping[str, Any]] | None = None,
    state_id: str | None = None,
    var_id: str = "denovo",
    token_buckets: Sequence[int] | None = None,
    init_mode: str = "random",
    init_std: float = 0.02,
    wt_logit_bonus: float = 1.0,
    noise_std: float = 0.03,
    intra_contact_weight: float = 0.80,
    intra_entropy_weight: float = 0.20,
    intra_cutoff_A: float = 14.0,
    intra_top_k: int = 2,
    intra_seqsep: int = 9,
    helix_bias: float = 0.0,
    helix_bias_regions: Sequence[Mapping[str, Any]] | None = None,
    helix_cutoff_A: float = 6.0,
    loss: Mapping[str, Any] | None = None,
    schedule: Mapping[str, Any] | None = None,
    optimizer: Mapping[str, Any] | None = None,
    eval_recycle_count: int = 1,
    num_msa: int | None = None,
    model: Mapping[str, Any] | None = None,
    precision: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Assemble a merged De novo v1 engine config before runtime effective-binding loss validation."""
    from hallucination_lab.applications.denovo.loss import normalize_denovo_loss_params  # noqa: PLC0415

    preset_data: dict[str, Any] | None = None
    if preset is not None:
        preset_data, _ = load_preset_data(preset)

    if length is not None and sequence is not None:
        raise cfg_err(_PHASE, "length", "Pass either length or sequence, not both.")
    if unpaired_msa is not None and unpaired_msa_path is not None:
        raise cfg_err(_PHASE, "unpaired_msa", "Pass either unpaired_msa or unpaired_msa_path, not both.")
    if paired_msa is not None and paired_msa_path is not None:
        raise cfg_err(_PHASE, "paired_msa", "Pass either paired_msa or paired_msa_path, not both.")

    if not isinstance(var_id, str) or not var_id.strip():
        raise cfg_err(_PHASE, "var_id", f"var_id must be a non-empty string, got {var_id!r}.")
    eff_var_id = var_id.strip()

    custom_protein = sequence is not None or length is not None or fixed_residues_1based is not None or editable_residues_1based is not None
    if sequence is not None:
        eff_seq: str | None = validate_aa_sequence(sequence, "sequence", _PHASE)
        eff_len = len(eff_seq)
    elif length is not None:
        eff_seq = None
        eff_len = pos_int(length, "length", _PHASE)
    elif preset_data is not None:
        eff_seq = None
        eff_len = int(preset_data["chain"]["length"])
    else:
        raise cfg_err(_PHASE, "length", "Provide length or sequence when preset is None.")

    raw_cid = chain_id if chain_id is not None else (preset_data["chain"]["chain_id"] if preset_data is not None else "A")
    if not isinstance(raw_cid, str) or not raw_cid.strip():
        raise cfg_err(_PHASE, "chain_id", f"chain_id must be a non-empty string, got {raw_cid!r}.")
    eff_cid = raw_cid.strip()

    eff_edit, core_fixed_0b = resolve_chain_editability(
        eff_len=eff_len,
        eff_seq=eff_seq,
        editable_residues_1based=editable_residues_1based,
        fixed_residues_1based=fixed_residues_1based,
        phase=_PHASE,
    )

    chain_doc: dict[str, Any] = {
        "kind": "protein",
        "chain_id": eff_cid,
        "business_entity_id": (
            str(preset_data["chain"]["business_entity_id"])
            if (preset_data is not None and not custom_protein)
            else eff_var_id
        ),
        "copy_index": 1,
        "templates": normalize_templates_list(templates, field="templates", phase=_PHASE),
    }
    if eff_seq is not None:
        chain_doc["sequence"] = eff_seq
    else:
        chain_doc["length"] = eff_len
        if core_fixed_0b:
            chain_doc["fixed_residues"] = core_fixed_0b

    if unpaired_msa_path is not None:
        chain_doc["unpaired_msa_path"] = str(Path(unpaired_msa_path).expanduser())
    else:
        chain_doc["unpaired_msa"] = "" if unpaired_msa is None else str(unpaired_msa)
    if paired_msa_path is not None:
        chain_doc["paired_msa_path"] = str(Path(paired_msa_path).expanduser())
    else:
        chain_doc["paired_msa"] = "" if paired_msa is None else str(paired_msa)

    binding = {
        "var_id": eff_var_id,
        "var_indices": list(range(len(eff_edit))),
        "chain_id": eff_cid,
        "residue_indices": [r - 1 for r in eff_edit],
    }

    eff_state_id = resolve_state_id(
        state_id,
        preset_state_id=str(preset_data["states"]["state_id"]) if (preset_data is not None and not custom_protein) else None,
        custom_default="denovo_design",
        phase=_PHASE,
    )

    state: dict[str, Any] = {
        "state_id": eff_state_id,
        "chains": [chain_doc],
        "design_bindings": [binding],
    }
    if token_buckets is not None:
        if token_buckets:
            state["token_buckets"] = [pos_int(b, "token_buckets", _PHASE) for b in token_buckets]
    elif preset_data is not None and not custom_protein:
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
        "design_vars": {eff_var_id: len(eff_edit)},
        "states": [state],
    }
    ov_prob = ov.get("problem") if isinstance(ov.get("problem"), Mapping) else {}
    wt_edit_seq = "".join(eff_seq[r - 1] for r in eff_edit) if eff_seq is not None else None
    apply_problem_init(
        problem,
        init_mode=str(init_mode),
        ov_prob=ov_prob,
        var_id=eff_var_id,
        wt_seq=wt_edit_seq,
        seed=eff_root_seed,
        init_std=init_std,
        wt_logit_bonus=wt_logit_bonus,
        noise_std=noise_std,
        phase=_PHASE,
    )

    if loss is not None:
        engine_loss = copy.deepcopy(dict(loss))
    else:
        meta_params, _ = normalize_denovo_loss_params(
            state_id=eff_state_id,
            chain_id=eff_cid,
            intra_contact_weight=intra_contact_weight,
            intra_entropy_weight=intra_entropy_weight,
            intra_cutoff_A=intra_cutoff_A,
            intra_top_k=intra_top_k,
            intra_seqsep=intra_seqsep,
            helix_bias=helix_bias,
            helix_bias_regions=helix_bias_regions,
            helix_cutoff_A=helix_cutoff_A,
        )
        engine_loss = {
            "id": DENOVO_LOSS_ID,
            "version": DENOVO_LOSS_VERSION,
            "params": {k: v for k, v in meta_params.items() if v is not None},
            "direction": "minimize",
            "comparability_scope": DENOVO_LOSS_COMPARABILITY_SCOPE,
        }

    has_any_msa = (
        bool(str(chain_doc.get("unpaired_msa") or "").strip())
        or bool(chain_doc.get("unpaired_msa_path"))
        or bool(str(chain_doc.get("paired_msa") or "").strip())
        or bool(chain_doc.get("paired_msa_path"))
    )
    eff_num_msa = pos_int(num_msa, "num_msa", _PHASE) if num_msa is not None else (
        int(preset_data["states"]["num_msa"])
        if (preset_data is not None and not custom_protein and not has_any_msa)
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
    return apply_overrides_safely(cfg, ov, app_loss_id=DENOVO_LOSS_ID)


def build_denovo_config(
    *,
    preset: str | None = DEFAULT_PRESET_ID,
    weights_path: str | Path | None = None,
    root_seed: int = 0,
    eval_seed: int | None = None,
    feature_seed: Any = UNSET,
    length: int | None = None,
    sequence: str | None = None,
    chain_id: str | None = None,
    editable_residues_1based: Sequence[int] | None = None,
    fixed_residues_1based: Mapping[Any, str] | Sequence[int] | None = None,
    unpaired_msa: str | None = None,
    unpaired_msa_path: str | Path | None = None,
    paired_msa: str | None = None,
    paired_msa_path: str | Path | None = None,
    templates: Sequence[Mapping[str, Any]] | None = None,
    state_id: str | None = None,
    var_id: str = "denovo",
    token_buckets: Sequence[int] | None = None,
    init_mode: str = "random",
    init_std: float = 0.02,
    wt_logit_bonus: float = 1.0,
    noise_std: float = 0.03,
    intra_contact_weight: float = 0.80,
    intra_entropy_weight: float = 0.20,
    intra_cutoff_A: float = 14.0,
    intra_top_k: int = 2,
    intra_seqsep: int = 9,
    helix_bias: float = 0.0,
    helix_bias_regions: Sequence[Mapping[str, Any]] | None = None,
    helix_cutoff_A: float = 6.0,
    loss: Mapping[str, Any] | None = None,
    schedule: Mapping[str, Any] | None = None,
    optimizer: Mapping[str, Any] | None = None,
    eval_recycle_count: int = 1,
    num_msa: int | None = None,
    model: Mapping[str, Any] | None = None,
    precision: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Assemble a standard Hallucination Lab v1 engine config for De novo Design."""
    from hallucination_lab.applications.denovo.loss import validate_merged_denovo_config  # noqa: PLC0415

    merged = _build_denovo_config_unvalidated(
        preset=preset,
        weights_path=weights_path,
        root_seed=root_seed,
        eval_seed=eval_seed,
        feature_seed=feature_seed,
        length=length,
        sequence=sequence,
        chain_id=chain_id,
        editable_residues_1based=editable_residues_1based,
        fixed_residues_1based=fixed_residues_1based,
        unpaired_msa=unpaired_msa,
        unpaired_msa_path=unpaired_msa_path,
        paired_msa=paired_msa,
        paired_msa_path=paired_msa_path,
        templates=templates,
        state_id=state_id,
        var_id=var_id,
        token_buckets=token_buckets,
        init_mode=init_mode,
        init_std=init_std,
        wt_logit_bonus=wt_logit_bonus,
        noise_std=noise_std,
        intra_contact_weight=intra_contact_weight,
        intra_entropy_weight=intra_entropy_weight,
        intra_cutoff_A=intra_cutoff_A,
        intra_top_k=intra_top_k,
        intra_seqsep=intra_seqsep,
        helix_bias=helix_bias,
        helix_bias_regions=helix_bias_regions,
        helix_cutoff_A=helix_cutoff_A,
        loss=loss,
        schedule=schedule,
        optimizer=optimizer,
        eval_recycle_count=eval_recycle_count,
        num_msa=num_msa,
        model=model,
        precision=precision,
        overrides=overrides,
    )
    validate_merged_denovo_config(merged, phase=_PHASE)
    return merged
