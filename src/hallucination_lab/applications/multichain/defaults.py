"""Packaged preset and config assembly for Multi-chain Design.

Pure standard library at import time (NumPy is imported lazily only inside
``build_wt_noisy_init_vars`` when ``init_mode=wt_noisy``).
"""

from __future__ import annotations

import copy
import hashlib
from importlib import resources
import json
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

from hallucination_lab.applications._chains import (
    apply_multivar_problem_init,
    expand_protein_chain_groups,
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
    pos_int,
    resolve_state_id,
    validate_seed,
)

DEFAULT_PRESET_ID: Final[str] = "a2b2_denovo"
AVAILABLE_PRESETS: Final[tuple[str, ...]] = (DEFAULT_PRESET_ID,)
MULTICHAIN_LOSS_ID: Final[str] = "hallucination_lab.applications.multichain.design_loss"
MULTICHAIN_LOSS_VERSION: Final[str] = "1.0.0"
MULTICHAIN_LOSS_COMPARABILITY_SCOPE: Final[str] = "hallucination_lab.applications.multichain.design_loss.v1"
MULTICHAIN_LOSS_LOCATOR: Final[str] = "hallucination_lab.applications.multichain.loss:build_multichain_loss"
MULTICHAIN_DEFAULT_LOSS_REF: Final[str] = "multichain_loss"

_PHASE = "multichain.config"
def load_preset_data(preset_id: str = DEFAULT_PRESET_ID) -> tuple[dict[str, Any], str]:
    if preset_id not in AVAILABLE_PRESETS:
        raise cfg_err(_PHASE, "preset", f"Unknown multichain preset {preset_id!r}; expected one of {AVAILABLE_PRESETS}.")
    raw = resources.files("hallucination_lab.applications.multichain.data").joinpath(f"{preset_id}.json").read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def get_preset_digest(preset_id: str = DEFAULT_PRESET_ID) -> str:
    return load_preset_data(preset_id)[1]



def _build_multichain_config_unvalidated(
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
    """Assemble a merged Multi-chain v1 engine config before runtime effective-binding loss validation."""
    from hallucination_lab.applications.multichain.loss import (  # noqa: PLC0415
        normalize_multichain_loss_params,
        validate_interaction_graph,
    )

    preset_data: dict[str, Any] | None = None
    if preset is not None:
        preset_data, _ = load_preset_data(preset)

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
        init_mode=eff_init_mode,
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
        engine_loss = {
            "id": MULTICHAIN_LOSS_ID,
            "version": MULTICHAIN_LOSS_VERSION,
            "params": {k: v for k, v in meta_params.items() if v is not None},
            "direction": "minimize",
            "comparability_scope": MULTICHAIN_LOSS_COMPARABILITY_SCOPE,
        }

    has_any_msa = any(
        bool(str(c.get("unpaired_msa") or "").strip())
        or bool(c.get("unpaired_msa_path"))
        or bool(str(c.get("paired_msa") or "").strip())
        or bool(c.get("paired_msa_path"))
        for c in chains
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
    return apply_overrides_safely(cfg, ov, app_loss_id=MULTICHAIN_LOSS_ID)


def build_multichain_config(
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
    """Assemble a standard Hallucination Lab v1 engine config for Multi-chain Design."""
    from hallucination_lab.applications.multichain.loss import validate_merged_multichain_config  # noqa: PLC0415

    merged = _build_multichain_config_unvalidated(
        preset=preset,
        weights_path=weights_path,
        root_seed=root_seed,
        eval_seed=eval_seed,
        feature_seed=feature_seed,
        chain_groups=chain_groups,
        interactions=interactions,
        interaction_weights=interaction_weights,
        state_id=state_id,
        token_buckets=token_buckets,
        init_mode=init_mode,
        init_std=init_std,
        wt_logit_bonus=wt_logit_bonus,
        noise_std=noise_std,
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
        loss=loss,
        schedule=schedule,
        optimizer=optimizer,
        eval_recycle_count=eval_recycle_count,
        num_msa=num_msa,
        model=model,
        precision=precision,
        overrides=overrides,
    )
    validate_merged_multichain_config(merged, phase=_PHASE)
    return merged
