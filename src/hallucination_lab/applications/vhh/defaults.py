"""Build the vhh configuration from compact task options."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .._chains import normalize_hotspots, normalize_target_chains
from .._common import UNSET, cfg_err, pos_int, resolve_state_id, unique_pos_ints, validate_aa_sequence
from .._config import assemble, loss_section, msa_count, read_preset, state_options

DEFAULT_PRESET_ID = "hel_d3l11"
LOSS_ID = "hallucination_lab.applications.vhh.hdc_loss"
_PHASE = "vhh.config"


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


def build_config(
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
    from .loss import normalize_vhh_loss_params

    preset_data, _ = read_preset(__package__, DEFAULT_PRESET_ID, preset, _PHASE)

    tgt_chains, target_changed = normalize_target_chains(
        phase=_PHASE, package=__package__,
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
        eff_hotspots = normalize_hotspots(_PHASE, hotspot_residues_1based, tgt_chains)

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
    state_options(state, token_buckets, feature_seed, preset_data, target_changed or vhh_changed, _PHASE)
    wt_edit_seq = "".join(eff_vhh_seq[r - 1] for r in eff_edit)

    if loss is None:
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
        loss = loss_section(LOSS_ID, meta_params)

    return assemble(
        _PHASE, [state], {var_id: len(eff_edit)}, {var_id: wt_edit_seq},
        init_mode=init_mode, init_std=init_std,
        wt_logit_bonus=wt_logit_bonus, noise_std=noise_std,
        loss=loss, schedule=schedule, optimizer=optimizer,
        num_msa=msa_count(tgt_chains, num_msa, _PHASE), model=model, precision=precision,
        weights_path=weights_path, eval_recycle_count=eval_recycle_count,
        root_seed=root_seed, eval_seed=eval_seed, overrides=overrides,
    )
