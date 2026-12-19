"""Built-in HEL Protein Binder preset and engine v1 config builders.

Supports de novo binder design, full or partial redesign of an existing binder,
and single-chain or multi-chain fixed targets without CDR annotations.
"""

from __future__ import annotations

import copy
import functools
import hashlib
from importlib import resources
import json
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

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
    normalize_protein_chain_specs,
    pos_int,
    resolve_state_id,
    unique_pos_ints,
    validate_aa_sequence,
    validate_seed,
)

DEFAULT_PRESET_ID: Final[str] = "hel_binder"
AVAILABLE_PRESETS: Final[tuple[str, ...]] = (DEFAULT_PRESET_ID,)
BINDER_DEFAULT_LOSS_REF: Final[str] = "binder"

BINDER_LOSS_ID: Final[str] = "hallucination_lab.applications.binder.design_loss"
BINDER_LOSS_VERSION: Final[str] = "1.0.0"
BINDER_LOSS_COMPARABILITY_SCOPE: Final[str] = "hallucination_lab.applications.binder.design_loss.v1"
BINDER_LOSS_LOCATOR: Final[str] = "hallucination_lab.applications.binder.loss:build_binder_loss"

_PRESET_FILES: Final[dict[str, str]] = {DEFAULT_PRESET_ID: "hel_binder.json"}
_PHASE: Final[str] = "binder.config"


@functools.lru_cache(maxsize=4)
def _load_preset_cached(preset_id: str) -> tuple[dict[str, Any], str]:
    filename = _PRESET_FILES.get(preset_id)
    if filename is None:
        raise cfg_err(_PHASE, "preset", f"Unknown Binder preset {preset_id!r}; expected one of {list(AVAILABLE_PRESETS)}.")
    raw = resources.files("hallucination_lab.applications.binder.data").joinpath(filename).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("preset_id") != preset_id:
        raise cfg_err(_PHASE, "preset", f"Corrupt built-in Binder preset payload for {preset_id!r}.")
    return data, hashlib.sha256(raw).hexdigest()


@functools.lru_cache(maxsize=4)
def load_packaged_msa(filename: str) -> str:
    return resources.files("hallucination_lab.applications.binder.data").joinpath(filename).read_text(encoding="utf-8")


def load_preset_data(preset_id: str = DEFAULT_PRESET_ID) -> tuple[dict[str, Any], str]:
    data, digest = _load_preset_cached(preset_id)
    return copy.deepcopy(data), digest


def get_preset_digest(preset_id: str = DEFAULT_PRESET_ID) -> str:
    _, digest = _load_preset_cached(preset_id)
    return digest


def _normalize_target_chains(
    *,
    preset_data: dict[str, Any] | None,
    target_chains: Sequence[Mapping[str, Any]] | None,
    target_sequence: str | None,
    target_chain_id: str | None,
    target_unpaired_msa: str | None,
    target_unpaired_msa_path: str | Path | None,
) -> tuple[list[dict[str, Any]], bool]:
    if target_chains is not None and target_sequence is not None:
        raise cfg_err(_PHASE, "target_chains", "Pass either target_chains or target_sequence, not both.")
    if target_chains is not None:
        return normalize_protein_chain_specs(target_chains, field="target_chains", phase=_PHASE), True

    if target_sequence is not None:
        seq = validate_aa_sequence(target_sequence, "target_sequence", _PHASE)
        cid = str(target_chain_id or "A").strip()
        if not cid:
            raise cfg_err(_PHASE, "target_chain_id", "target_chain_id must be non-empty.")
        doc = {"kind": "protein", "chain_id": cid, "sequence": seq, "paired_msa": ""}
        if target_unpaired_msa_path is not None:
            doc["unpaired_msa_path"] = str(Path(target_unpaired_msa_path).expanduser())
        else:
            doc["unpaired_msa"] = "" if target_unpaired_msa is None else str(target_unpaired_msa)
        return [doc], True

    if preset_data is None:
        raise cfg_err(_PHASE, "target_sequence", "Provide target_sequence or target_chains when preset is None.")
    tgt = preset_data["target"]
    cid = str(target_chain_id or tgt["chain_id"])
    doc = {
        "kind": "protein",
        "chain_id": cid,
        "business_entity_id": tgt["business_entity_id"],
        "sequence": tgt["sequence"],
        "paired_msa": "",
    }
    if target_unpaired_msa_path is not None:
        doc["unpaired_msa_path"] = str(Path(target_unpaired_msa_path).expanduser())
    elif target_unpaired_msa is not None:
        doc["unpaired_msa"] = str(target_unpaired_msa)
    else:
        doc["unpaired_msa"] = load_packaged_msa(tgt["unpaired_msa_file"])
    return [doc], False


def _normalize_hotspots(
    raw: Mapping[str, Sequence[int]] | Sequence[int] | None,
    target_chains: Sequence[Mapping[str, Any]],
) -> dict[str, list[int]] | None:
    if raw is None:
        return None
    lens = {str(c["chain_id"]): len(str(c["sequence"])) for c in target_chains}
    if isinstance(raw, Mapping):
        if not raw:
            return None
        out: dict[str, list[int]] = {}
        for cid, idxs in raw.items():
            cids = str(cid)
            if cids not in lens:
                raise cfg_err(_PHASE, f"hotspot_residues_1based.{cids}", f"Hotspot chain {cids!r} not in target chains {sorted(lens)}.")
            vals = unique_pos_ints(idxs, f"hotspot_residues_1based.{cids}", _PHASE)
            if max(vals) > lens[cids]:
                raise cfg_err(_PHASE, f"hotspot_residues_1based.{cids}", f"Hotspot index exceeds target chain {cids!r} length {lens[cids]}.")
            out[cids] = vals
        return out
    if len(target_chains) != 1:
        raise cfg_err(_PHASE, "hotspot_residues_1based", "Use {chain_id: [1-based residues]} for multi-chain targets.")
    cid = str(target_chains[0]["chain_id"])
    vals = unique_pos_ints(raw, "hotspot_residues_1based", _PHASE)
    if max(vals) > lens[cid]:
        raise cfg_err(_PHASE, "hotspot_residues_1based", f"Hotspot index exceeds target chain {cid!r} length {lens[cid]}.")
    return {cid: vals}


def build_binder_config(
    *,
    preset: str | None = DEFAULT_PRESET_ID,
    weights_path: str | Path | None = None,
    root_seed: int = 0,
    eval_seed: int | None = None,
    feature_seed: Any = UNSET,
    target_chains: Sequence[Mapping[str, Any]] | None = None,
    target_sequence: str | None = None,
    target_chain_id: str | None = None,
    target_unpaired_msa: str | None = None,
    target_unpaired_msa_path: str | Path | None = None,
    hotspot_residues_1based: Mapping[str, Sequence[int]] | Sequence[int] | None = UNSET,  # type: ignore[assignment]
    binder_length: int | None = None,
    binder_sequence: str | None = None,
    binder_chain_id: str | None = None,
    editable_residues_1based: Sequence[int] | None = None,
    state_id: str | None = None,
    var_id: str = "binder",
    token_buckets: Sequence[int] | None = None,
    init_mode: str | None = None,
    init_std: float = 0.02,
    wt_logit_bonus: float = 1.0,
    noise_std: float = 0.03,
    interface_contact_weight: float = 0.50,
    binder_folding_weight: float = 0.30,
    interface_entropy_weight: float = 0.20,
    loss: Mapping[str, Any] | None = None,
    schedule: Mapping[str, Any] | None = None,
    optimizer: Mapping[str, Any] | None = None,
    eval_recycle_count: int = 1,
    num_msa: int | None = None,
    model: Mapping[str, Any] | None = None,
    precision: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Assemble a standard Hallucination Lab v1 engine config for Protein Binder Design."""
    from hallucination_lab.applications.binder.loss import normalize_binder_loss_params  # noqa: PLC0415

    preset_data: dict[str, Any] | None = None
    if preset is not None:
        preset_data, _ = load_preset_data(preset)

    tgt_chains, target_changed = _normalize_target_chains(
        preset_data=preset_data,
        target_chains=target_chains,
        target_sequence=target_sequence,
        target_chain_id=target_chain_id,
        target_unpaired_msa=target_unpaired_msa,
        target_unpaired_msa_path=target_unpaired_msa_path,
    )
    tgt_ids = [str(c["chain_id"]) for c in tgt_chains]
    eff_bind_cid = str(binder_chain_id or (preset_data["binder"]["chain_id"] if preset_data else "B")).strip()
    if not eff_bind_cid or eff_bind_cid in tgt_ids:
        raise cfg_err(_PHASE, "binder_chain_id", f"binder_chain_id {eff_bind_cid!r} must be non-empty and distinct from target chains {tgt_ids}.")

    if binder_length is not None and binder_sequence is not None:
        raise cfg_err(_PHASE, "binder_length", "Pass either binder_length (de novo) or binder_sequence (redesign), not both.")

    binder_changed = False
    if binder_sequence is not None:
        eff_seq = validate_aa_sequence(binder_sequence, "binder_sequence", _PHASE)
        eff_len = len(eff_seq)
        binder_changed = True
        if editable_residues_1based is not None:
            eff_edit = sorted(unique_pos_ints(editable_residues_1based, "editable_residues_1based", _PHASE))
            if max(eff_edit) > eff_len:
                raise cfg_err(_PHASE, "editable_residues_1based", f"Editable residue exceeds binder length {eff_len}.")
        else:
            eff_edit = list(range(1, eff_len + 1))
        binder_chain: dict[str, Any] = {
            "kind": "protein",
            "chain_id": eff_bind_cid,
            "sequence": eff_seq,
            "unpaired_msa": "",
            "paired_msa": "",
            "templates": [],
        }
        default_init = "wt_noisy"
    else:
        if editable_residues_1based is not None:
            raise cfg_err(_PHASE, "editable_residues_1based", "editable_residues_1based requires binder_sequence (cannot fix residues in de novo mode).")
        if binder_length is not None:
            eff_len = pos_int(binder_length, "binder_length", _PHASE)
            binder_changed = preset_data is None or eff_len != int(preset_data["binder"]["length"])
        elif preset_data is not None:
            eff_len = int(preset_data["binder"]["length"])
        else:
            raise cfg_err(_PHASE, "binder_length", "Provide binder_length or binder_sequence when preset is None.")
        eff_seq = None
        eff_edit = list(range(1, eff_len + 1))
        binder_chain = {
            "kind": "protein",
            "chain_id": eff_bind_cid,
            "business_entity_id": f"denovo_binder_{eff_len}",
            "length": eff_len,
            "unpaired_msa": "",
            "paired_msa": "",
            "templates": [],
        }
        default_init = "random"

    eff_init_mode = default_init if init_mode is None else str(init_mode)
    if eff_seq is None and eff_init_mode in ("wt_noisy", "sequence"):
        raise cfg_err(_PHASE, "init_mode", f"init_mode={eff_init_mode!r} requires binder_sequence (de novo uses init_mode='random').")

    if hotspot_residues_1based is UNSET:
        eff_hotspots = {tgt_ids[0]: list(preset_data["target"]["hotspot_residues_1based"])} if (preset_data is not None and not target_changed) else None
    else:
        eff_hotspots = _normalize_hotspots(hotspot_residues_1based, tgt_chains)

    binding = {
        "var_id": var_id,
        "var_indices": list(range(len(eff_edit))),
        "chain_id": eff_bind_cid,
        "residue_indices": [r - 1 for r in eff_edit],
    }
    eff_state_id = resolve_state_id(
        state_id,
        preset_state_id=str(preset_data["states"]["state_id"]) if (preset_data is not None and not target_changed) else None,
        custom_default="binder_design",
        phase=_PHASE,
    )
    state: dict[str, Any] = {
        "state_id": eff_state_id,
        "chains": [*tgt_chains, binder_chain],
        "design_bindings": [binding],
    }
    if token_buckets is not None:
        if token_buckets:
            state["token_buckets"] = [pos_int(b, "token_buckets", _PHASE) for b in token_buckets]
    elif preset_data is not None and not target_changed and not binder_changed:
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
        "design_vars": {var_id: len(eff_edit)},
        "states": [state],
    }
    ov_prob = ov.get("problem") if isinstance(ov.get("problem"), Mapping) else {}
    wt_edit_seq = "".join(eff_seq[r - 1] for r in eff_edit) if eff_seq is not None else None
    apply_problem_init(
        problem,
        init_mode=eff_init_mode,
        ov_prob=ov_prob,
        var_id=var_id,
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
        meta_params, _ = normalize_binder_loss_params(
            state_id=eff_state_id,
            binder_chain_id=eff_bind_cid,
            target_chain_ids=tgt_ids,
            hotspot_residues_1based=eff_hotspots,
            interface_contact_weight=interface_contact_weight,
            binder_folding_weight=binder_folding_weight,
            interface_entropy_weight=interface_entropy_weight,
        )
        engine_loss = {
            "id": BINDER_LOSS_ID,
            "version": BINDER_LOSS_VERSION,
            "params": {k: v for k, v in meta_params.items() if v is not None},
            "direction": "minimize",
            "comparability_scope": BINDER_LOSS_COMPARABILITY_SCOPE,
        }

    has_target_msa = any(bool(str(c.get("unpaired_msa") or "").strip()) or bool(c.get("unpaired_msa_path")) for c in tgt_chains)
    eff_num_msa = pos_int(num_msa, "num_msa", _PHASE) if num_msa is not None else (
        int(preset_data["states"]["num_msa"]) if (preset_data is not None and not target_changed and has_target_msa) else (64 if has_target_msa else 2)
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
    return apply_overrides_safely(cfg, ov, app_loss_id=BINDER_LOSS_ID)
