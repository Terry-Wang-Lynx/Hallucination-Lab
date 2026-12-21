"""Build the multichain configuration from compact task options."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .._chains import expand_protein_chain_groups
from .._common import UNSET, cfg_err, resolve_state_id
from .._config import assemble, loss_section, msa_count, read_preset, state_options

DEFAULT_PRESET_ID = "a2b2_denovo"
LOSS_ID = "hallucination_lab.applications.multichain.design_loss"
_PHASE = "multichain.config"


def build_config(
    *,
    preset: str | None = DEFAULT_PRESET_ID,
    weights_path: str | Path | None = None,
    root_seed: int = 0,
    eval_seed: int | None = None,
    feature_seed: Any = UNSET,
    chain_groups: Sequence[Mapping[str, Any]] | None = None,
    interactions: Sequence[Sequence[str]] | None = None,
    interaction_weights: Sequence[float] | None = None,
    state_id: str | None = None,
    token_buckets: Sequence[int] | None = None,
    init_mode: str | None = None,
    init_std: float = 0.02,
    wt_logit_bonus: float = 1.0,
    noise_std: float = 0.03,
    inter_contact_weight: float = 0.50,
    intra_contact_weight: float = 0.30,
    interface_entropy_weight: float = 0.20,
    inter_cutoff_A: float = 14.0,
    inter_top_k: int = 2,
    inter_patch_size: int = 12,
    intra_cutoff_A: float = 14.0,
    intra_top_k: int = 2,
    intra_seqsep: int = 9,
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
    from .loss import normalize_multichain_loss_params, validate_interaction_graph

    preset_data, _ = read_preset(__package__, DEFAULT_PRESET_ID, preset, _PHASE)

    complex_changed = chain_groups is not None
    if chain_groups is not None:
        eff_groups = chain_groups
        if interactions is None:
            raise cfg_err(
                _PHASE,
                "interactions",
                "interactions must be explicitly provided when specifying custom chain_groups; no topology is guessed automatically.",
            )
        raw_interactions: Any = interactions
    elif preset_data is not None:
        eff_groups = preset_data["chain_groups"]
        raw_interactions = preset_data["interactions"] if interactions is None else interactions
    else:
        raise cfg_err(_PHASE, "chain_groups", "Provide chain_groups and interactions when preset is None.")

    chains, design_vars, bindings, wt_seqs_by_var = expand_protein_chain_groups(eff_groups, phase=_PHASE)
    physical_chain_ids = [str(c["chain_id"]) for c in chains]
    _, norm_interactions = validate_interaction_graph(
        physical_chain_ids,
        raw_interactions,
        phase=_PHASE,
        chain_field="chain_groups",
        interactions_field="interactions",
    )

    all_have_wt = all(vid in wt_seqs_by_var for vid in design_vars)
    default_init = "wt_noisy" if all_have_wt else "random"
    eff_init_mode = default_init if init_mode is None else str(init_mode)

    eff_state_id = resolve_state_id(
        state_id,
        preset_state_id=str(preset_data["states"]["state_id"]) if (preset_data is not None and not complex_changed) else None,
        custom_default="multichain_design",
        phase=_PHASE,
    )

    state: dict[str, Any] = {
        "state_id": eff_state_id,
        "chains": chains,
        "design_bindings": bindings,
    }
    state_options(state, token_buckets, feature_seed, preset_data, complex_changed, _PHASE)

    if loss is None:
        meta_params, _ = normalize_multichain_loss_params(
            state_id=eff_state_id,
            chain_ids=physical_chain_ids,
            interactions=norm_interactions,
            interaction_weights=interaction_weights,
            inter_contact_weight=inter_contact_weight,
            intra_contact_weight=intra_contact_weight,
            interface_entropy_weight=interface_entropy_weight,
            inter_cutoff_A=inter_cutoff_A,
            inter_top_k=inter_top_k,
            inter_patch_size=inter_patch_size,
            intra_cutoff_A=intra_cutoff_A,
            intra_top_k=intra_top_k,
            intra_seqsep=intra_seqsep,
            symmetry=symmetry,
        )
        loss = loss_section(LOSS_ID, meta_params)

    return assemble(
        _PHASE, [state], design_vars, wt_seqs_by_var,
        init_mode=eff_init_mode, init_std=init_std,
        wt_logit_bonus=wt_logit_bonus, noise_std=noise_std,
        loss=loss, schedule=schedule, optimizer=optimizer,
        num_msa=msa_count(chains, num_msa, _PHASE, paired=True), model=model, precision=precision,
        weights_path=weights_path, eval_recycle_count=eval_recycle_count,
        root_seed=root_seed, eval_seed=eval_seed, overrides=overrides,
    )
