"""Build the binder configuration from compact task options."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .._chains import normalize_hotspots, normalize_target_chains
from .._common import UNSET, cfg_err, pos_int, resolve_state_id, unique_pos_ints, validate_aa_sequence
from .._config import assemble, loss_section, msa_count, read_preset, state_options

DEFAULT_PRESET_ID = "hel_binder"
LOSS_ID = "hallucination_lab.applications.binder.design_loss"
_PHASE = "binder.config"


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
    from .loss import normalize_binder_loss_params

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
        eff_hotspots = normalize_hotspots(_PHASE, hotspot_residues_1based, tgt_chains)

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
    state_options(state, token_buckets, feature_seed, preset_data, target_changed or binder_changed, _PHASE)
    wt_edit_seq = "".join(eff_seq[r - 1] for r in eff_edit) if eff_seq is not None else None

    if loss is None:
        meta_params, _ = normalize_binder_loss_params(
            state_id=eff_state_id,
            binder_chain_id=eff_bind_cid,
            target_chain_ids=tgt_ids,
            hotspot_residues_1based=eff_hotspots,
            interface_contact_weight=interface_contact_weight,
            binder_folding_weight=binder_folding_weight,
            interface_entropy_weight=interface_entropy_weight,
        )
        loss = loss_section(LOSS_ID, meta_params)

    return assemble(
        _PHASE, [state], {var_id: len(eff_edit)}, {var_id: wt_edit_seq},
        init_mode=eff_init_mode, init_std=init_std,
        wt_logit_bonus=wt_logit_bonus, noise_std=noise_std,
        loss=loss, schedule=schedule, optimizer=optimizer,
        num_msa=msa_count(tgt_chains, num_msa, _PHASE), model=model, precision=precision,
        weights_path=weights_path, eval_recycle_count=eval_recycle_count,
        root_seed=root_seed, eval_seed=eval_seed, overrides=overrides,
    )
