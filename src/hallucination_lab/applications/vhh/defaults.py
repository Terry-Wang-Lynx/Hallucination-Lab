"""Built-in HEL + D3-L11 VHH CDR Redesign preset and engine v1 config builders."""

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

DEFAULT_PRESET_ID: Final[str] = "hel_d3l11"
AVAILABLE_PRESETS: Final[tuple[str, ...]] = (DEFAULT_PRESET_ID,)
VHH_DEFAULT_LOSS_REF: Final[str] = "vhh"

VHH_LOSS_ID: Final[str] = "hallucination_lab.applications.vhh.hdc_loss"
VHH_LOSS_VERSION: Final[str] = "1.0.0"
VHH_LOSS_COMPARABILITY_SCOPE: Final[str] = "hallucination_lab.applications.vhh.hdc_loss.v1"
VHH_LOSS_LOCATOR: Final[str] = "hallucination_lab.applications.vhh.loss:build_vhh_loss"

_PRESET_FILES: Final[dict[str, str]] = {DEFAULT_PRESET_ID: "hel_d3l11.json"}
_PHASE: Final[str] = "vhh.config"


@functools.lru_cache(maxsize=4)
def _load_preset_cached(preset_id: str) -> tuple[dict[str, Any], str]:
    filename = _PRESET_FILES.get(preset_id)
    if filename is None:
        raise cfg_err(_PHASE, "preset", f"Unknown VHH preset {preset_id!r}; expected one of {list(AVAILABLE_PRESETS)}.")
    raw = resources.files("hallucination_lab.applications.vhh.data").joinpath(filename).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("preset_id") != preset_id:
        raise cfg_err(_PHASE, "preset", f"Corrupt built-in VHH preset payload for {preset_id!r}.")
    return data, hashlib.sha256(raw).hexdigest()


@functools.lru_cache(maxsize=4)
def load_packaged_msa(filename: str) -> str:
    return resources.files("hallucination_lab.applications.vhh.data").joinpath(filename).read_text(encoding="utf-8")


def load_preset_data(preset_id: str = DEFAULT_PRESET_ID) -> tuple[dict[str, Any], str]:
    data, digest = _load_preset_cached(preset_id)
    return copy.deepcopy(data), digest


def get_preset_digest(preset_id: str = DEFAULT_PRESET_ID) -> str:
    _, digest = _load_preset_cached(preset_id)
    return digest


def expand_cdr_spans(cdr_spans_1based: Mapping[str, Sequence[int]], vhh_len: int) -> dict[str, list[int]]:
    if not isinstance(cdr_spans_1based, Mapping) or not cdr_spans_1based:
        raise cfg_err(_PHASE, "cdr_spans_1based", "cdr_spans_1based must be a non-empty mapping of CDR name to [start, end].")
    out: dict[str, list[int]] = {}
    seen: set[int] = set()
    for name, span in cdr_spans_1based.items():
        if not isinstance(span, Sequence) or isinstance(span, (str, bytes)) or len(span) != 2:
            raise cfg_err(_PHASE, f"cdr_spans_1based.{name}", f"CDR span {name!r} must be [start_1based, end_1based].")
        s = pos_int(span[0], f"cdr_spans_1based.{name}[0]", _PHASE)
        e = pos_int(span[1], f"cdr_spans_1based.{name}[1]", _PHASE)
        if s > e or e > vhh_len:
            raise cfg_err(_PHASE, f"cdr_spans_1based.{name}", f"CDR span [{s}, {e}] out of VHH length {vhh_len}.")
        residues = list(range(s, e + 1))
        overlap = seen.intersection(residues)
        if overlap:
            raise cfg_err(_PHASE, f"cdr_spans_1based.{name}", f"Overlapping CDR residues {sorted(overlap)}.")
        seen.update(residues)
        out[str(name)] = residues
    return out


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
        chain_doc = {"kind": "protein", "chain_id": cid, "sequence": seq, "paired_msa": ""}
        if target_unpaired_msa_path is not None:
            chain_doc["unpaired_msa_path"] = str(Path(target_unpaired_msa_path).expanduser())
        else:
            chain_doc["unpaired_msa"] = "" if target_unpaired_msa is None else str(target_unpaired_msa)
        return [chain_doc], True

    if preset_data is None:
        raise cfg_err(_PHASE, "target_sequence", "Provide target_sequence or target_chains when preset is None.")
    tgt = preset_data["target"]
    cid = str(target_chain_id or tgt["chain_id"])
    chain_doc = {
        "kind": "protein",
        "chain_id": cid,
        "business_entity_id": tgt["business_entity_id"],
        "sequence": tgt["sequence"],
        "paired_msa": "",
    }
    if target_unpaired_msa_path is not None:
        chain_doc["unpaired_msa_path"] = str(Path(target_unpaired_msa_path).expanduser())
    elif target_unpaired_msa is not None:
        chain_doc["unpaired_msa"] = str(target_unpaired_msa)
    else:
        chain_doc["unpaired_msa"] = load_packaged_msa(tgt["unpaired_msa_file"])
    return [chain_doc], False


def _normalize_hotspots_by_chain(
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
        raise cfg_err(_PHASE, "hotspot_residues_1based", "Use a {chain_id: [1-based residues]} mapping for multi-chain targets.")
    cid = str(target_chains[0]["chain_id"])
    vals = unique_pos_ints(raw, "hotspot_residues_1based", _PHASE)
    if max(vals) > lens[cid]:
        raise cfg_err(_PHASE, "hotspot_residues_1based", f"Hotspot index exceeds target chain {cid!r} length {lens[cid]}.")
    return {cid: vals}


def build_vhh_config(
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
    vhh_sequence: str | None = None,
    vhh_chain_id: str | None = None,
    cdr_spans_1based: Mapping[str, Sequence[int]] | None = None,
    cdr_residues_1based: Sequence[int] | None = None,
    editable_cdrs: Sequence[str] | None = None,
    editable_residues_1based: Sequence[int] | None = None,
    state_id: str | None = None,
    var_id: str = "vhh_cdr",
    token_buckets: Sequence[int] | None = None,
    init_mode: str = "random",
    init_std: float = 0.02,
    wt_logit_bonus: float = 1.0,
    noise_std: float = 0.03,
    patch_contact_weight: float = 0.50,
    cdr_localization_weight: float = 0.30,
    intra_consistency_weight: float = 0.20,
    loss: Mapping[str, Any] | None = None,
    schedule: Mapping[str, Any] | None = None,
    optimizer: Mapping[str, Any] | None = None,
    eval_recycle_count: int = 1,
    num_msa: int | None = None,
    model: Mapping[str, Any] | None = None,
    precision: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Assemble a standard Hallucination Lab v1 engine config for VHH CDR Redesign."""
    from hallucination_lab.applications.vhh.loss import normalize_vhh_loss_params  # noqa: PLC0415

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

    eff_vhh_cid = str(vhh_chain_id or (preset_data["vhh"]["chain_id"] if preset_data else "B")).strip()
    if not eff_vhh_cid or eff_vhh_cid in tgt_ids:
        raise cfg_err(_PHASE, "vhh_chain_id", f"vhh_chain_id {eff_vhh_cid!r} must be non-empty and distinct from target chains {tgt_ids}.")

    preset_vhh_seq = preset_data["vhh"]["sequence"] if preset_data else None
    eff_vhh_seq = validate_aa_sequence(preset_vhh_seq if vhh_sequence is None else vhh_sequence, "vhh_sequence", _PHASE)
    vhh_changed = preset_data is not None and eff_vhh_seq != preset_vhh_seq

    # Resolve full CDR set (for HDC cdr vs framework masks) and editable subset (for design_bindings).
    if cdr_spans_1based is not None and cdr_residues_1based is not None:
        raise cfg_err(_PHASE, "cdr_spans_1based", "Pass either cdr_spans_1based or cdr_residues_1based, not both.")
    span_map: dict[str, list[int]] | None = None
    if cdr_spans_1based is not None:
        span_map = expand_cdr_spans(cdr_spans_1based, len(eff_vhh_seq))
        eff_cdr = sorted(r for rs in span_map.values() for r in rs)
    elif cdr_residues_1based is not None:
        eff_cdr = sorted(unique_pos_ints(cdr_residues_1based, "cdr_residues_1based", _PHASE))
        if max(eff_cdr) > len(eff_vhh_seq):
            raise cfg_err(_PHASE, "cdr_residues_1based", f"CDR residue exceeds VHH length {len(eff_vhh_seq)}.")
    elif preset_data is not None and not vhh_changed:
        span_map = expand_cdr_spans(preset_data["vhh"]["cdr_spans_1based"], len(eff_vhh_seq))
        eff_cdr = sorted(r for rs in span_map.values() for r in rs)
    else:
        raise cfg_err(_PHASE, "cdr_spans_1based", "Provide cdr_spans_1based or cdr_residues_1based for a custom VHH.")

    if len(eff_cdr) >= len(eff_vhh_seq):
        raise cfg_err(_PHASE, "cdr_residues_1based", "VHH CDR redesign requires at least one fixed framework residue outside CDRs.")

    if editable_residues_1based is not None and editable_cdrs is not None:
        raise cfg_err(_PHASE, "editable_residues_1based", "Pass either editable_residues_1based or editable_cdrs, not both.")
    if editable_residues_1based is not None:
        eff_edit = sorted(unique_pos_ints(editable_residues_1based, "editable_residues_1based", _PHASE))
        if max(eff_edit) > len(eff_vhh_seq):
            raise cfg_err(_PHASE, "editable_residues_1based", f"Editable residue exceeds VHH length {len(eff_vhh_seq)}.")
        non_cdr = sorted(set(eff_edit) - set(eff_cdr))
        if non_cdr:
            raise cfg_err(_PHASE, "editable_residues_1based", f"Editable residues {non_cdr} lie outside declared CDRs; framework must stay fixed.")
    elif editable_cdrs is not None:
        if span_map is None:
            raise cfg_err(_PHASE, "editable_cdrs", "editable_cdrs requires named cdr_spans_1based.")
        if not editable_cdrs:
            raise cfg_err(_PHASE, "editable_cdrs", "editable_cdrs must not be empty.")
        picked: list[int] = []
        for cname in editable_cdrs:
            if cname not in span_map:
                raise cfg_err(_PHASE, "editable_cdrs", f"Unknown CDR {cname!r}; available: {sorted(span_map)}.")
            picked.extend(span_map[cname])
        eff_edit = sorted(set(picked))
    else:
        eff_edit = list(eff_cdr)

    # Resolve target hotspots
    if hotspot_residues_1based is UNSET:
        if preset_data is not None and not target_changed:
            eff_hotspots = {tgt_ids[0]: list(preset_data["target"]["hotspot_residues_1based"])}
        else:
            eff_hotspots = None
    else:
        eff_hotspots = _normalize_hotspots_by_chain(hotspot_residues_1based, tgt_chains)

    vhh_chain: dict[str, Any] = {
        "kind": "protein",
        "chain_id": eff_vhh_cid,
        "sequence": eff_vhh_seq,
        "unpaired_msa": "",
        "paired_msa": "",
        "templates": [],
    }
    if preset_data is not None and not vhh_changed:
        vhh_chain["business_entity_id"] = preset_data["vhh"]["business_entity_id"]

    binding = {
        "var_id": var_id,
        "var_indices": list(range(len(eff_edit))),
        "chain_id": eff_vhh_cid,
        "residue_indices": [r - 1 for r in eff_edit],
    }
    eff_state_id = resolve_state_id(
        state_id,
        preset_state_id=str(preset_data["states"]["state_id"]) if (preset_data is not None and not target_changed) else None,
        custom_default="vhh_design",
        phase=_PHASE,
    )
    state: dict[str, Any] = {
        "state_id": eff_state_id,
        "chains": [*tgt_chains, vhh_chain],
        "design_bindings": [binding],
    }
    if token_buckets is not None:
        if token_buckets:
            state["token_buckets"] = [pos_int(b, "token_buckets", _PHASE) for b in token_buckets]
    elif preset_data is not None and not target_changed and not vhh_changed:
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
    wt_edit_seq = "".join(eff_vhh_seq[r - 1] for r in eff_edit)
    apply_problem_init(
        problem,
        init_mode=init_mode,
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
        meta_params, _ = normalize_vhh_loss_params(
            state_id=eff_state_id,
            vhh_chain_id=eff_vhh_cid,
            target_chain_ids=tgt_ids,
            cdr_residues_1based=eff_cdr,
            hotspot_residues_1based=eff_hotspots,
            patch_contact_weight=patch_contact_weight,
            cdr_localization_weight=cdr_localization_weight,
            intra_consistency_weight=intra_consistency_weight,
        )
        engine_loss = {
            "id": VHH_LOSS_ID,
            "version": VHH_LOSS_VERSION,
            "params": {k: v for k, v in meta_params.items() if v is not None},
            "direction": "minimize",
            "comparability_scope": VHH_LOSS_COMPARABILITY_SCOPE,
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
    return apply_overrides_safely(cfg, ov, app_loss_id=VHH_LOSS_ID)
