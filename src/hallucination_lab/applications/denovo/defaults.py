"""Build the denovo configuration from compact task options."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .._chains import single_chain
from .._common import UNSET, resolve_state_id
from .._config import assemble, loss_section, msa_count, read_preset, state_options

DEFAULT_PRESET_ID = "monomer_100"
LOSS_ID = "hallucination_lab.applications.denovo.design_loss"
_PHASE = "denovo.config"


def build_config(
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
    from .loss import normalize_denovo_loss_params

    preset_data, _ = read_preset(__package__, DEFAULT_PRESET_ID, preset, _PHASE)

    custom_protein = any(value is not None for value in (
        sequence, length, fixed_residues_1based, editable_residues_1based,
    ))
    prot_chains, design_vars, bindings, wt_seqs_by_var = single_chain(
        _PHASE, preset=preset_data["chain"] if preset_data else None, changed=custom_protein,
        var_id=var_id, chain_id=chain_id, chain_field="chain_id",
        length=length, sequence=sequence, editable=editable_residues_1based, fixed=fixed_residues_1based,
        unpaired_msa=unpaired_msa, unpaired_msa_path=unpaired_msa_path,
        paired_msa=paired_msa, paired_msa_path=paired_msa_path, templates=templates,
    )

    eff_state_id = resolve_state_id(
        state_id,
        preset_state_id=str(preset_data["states"]["state_id"]) if (preset_data is not None and not custom_protein) else None,
        custom_default="denovo_design",
        phase=_PHASE,
    )

    state: dict[str, Any] = {
        "state_id": eff_state_id,
        "chains": prot_chains,
        "design_bindings": bindings,
    }
    state_options(state, token_buckets, feature_seed, preset_data, custom_protein, _PHASE)

    if loss is None:
        meta_params, _ = normalize_denovo_loss_params(
            state_id=eff_state_id,
            chain_id=prot_chains[0]["chain_id"],
            intra_contact_weight=intra_contact_weight,
            intra_entropy_weight=intra_entropy_weight,
            intra_cutoff_A=intra_cutoff_A,
            intra_top_k=intra_top_k,
            intra_seqsep=intra_seqsep,
            helix_bias=helix_bias,
            helix_bias_regions=helix_bias_regions,
            helix_cutoff_A=helix_cutoff_A,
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
