"""Build the sbp configuration from compact task options."""

from __future__ import annotations

import copy
import functools
from pathlib import Path
from typing import Any, Mapping, Sequence

from .._common import AF3_CANONICAL_AA, UNSET, cfg_err, nonneg_int
from .._config import assemble, loss_section, read_preset

DEFAULT_PRESET_ID = "rbsb_cortisol"
LOSS_ID = "hallucination_lab.applications.sbp.design_loss"
_PHASE = "sbp.config"
_cfg_err = functools.partial(cfg_err, _PHASE)


def load_preset_data(name=DEFAULT_PRESET_ID):
    return read_preset(__package__, DEFAULT_PRESET_ID, name, _PHASE)


def _validate_mutable_idx0(sequence: str, mutable_residues_1based: Sequence[int]) -> list[int]:
    mut_idx0 = [int(r) - 1 for r in mutable_residues_1based]
    if not mut_idx0 or any(i < 0 or i >= len(sequence) for i in mut_idx0):
        raise _cfg_err("mutable_residues_1based", "Mutable residues must be non-empty 1-based indices within sequence.")
    return mut_idx0


def _extract_wt_mut_seq(sequence: str, mutable_residues_1based: Sequence[int]) -> str:
    return "".join(sequence[i] for i in _validate_mutable_idx0(sequence, mutable_residues_1based))


def _extract_wt_hinge_seq(sequence: str, hinge_residues_1based: Sequence[int]) -> str:
    hinge_idx0 = [int(r) - 1 for r in hinge_residues_1based]
    if any(i < 0 or i >= len(sequence) for i in hinge_idx0):
        raise _cfg_err(
            "hinge_residues_1based",
            f"Hinge residues must be 1-based indices within sequence (1..{len(sequence)}).",
        )
    return "".join(sequence[i] for i in hinge_idx0)


def build_wt_noisy_init_vars(
    sequence: str,
    mutable_residues_1based: Sequence[int],
    *,
    seed: int = 0,
    wt_logit_bonus: float = 1.0,
    noise_std: float = 0.03,
    full_length_rng: bool = True,
    aa_alphabet: Sequence[str] = AF3_CANONICAL_AA,
) -> list[list[float]]:
    """Build deterministic ``wt_noisy`` initial logits for ``problem.init_vars``.

    With ``full_length_rng=True``, draws ``N(0, noise_std)`` over ``(len(sequence), 20)``
    in float32 via ``numpy.random.default_rng(seed)``, slices the mutable rows, and adds
    ``wt_logit_bonus`` to each mutable site's wild-type amino-acid column.
    """
    seed = nonneg_int(seed, "seed", _PHASE)
    import numpy as np  # noqa: PLC0415

    mut_idx0 = _validate_mutable_idx0(sequence, mutable_residues_1based)
    aa_to_idx = {aa: idx for idx, aa in enumerate(aa_alphabet)}

    rng = np.random.default_rng(seed)
    if full_length_rng:
        full_noise = rng.normal(0.0, float(noise_std), size=(len(sequence), 20)).astype(np.float32)
        arr = full_noise[np.asarray(mut_idx0, dtype=np.int64)].copy()
    else:
        arr = rng.normal(0.0, float(noise_std), size=(len(mut_idx0), 20)).astype(np.float32)

    if wt_logit_bonus != 0.0:
        bonus = np.float32(wt_logit_bonus)
        for row, pos0 in enumerate(mut_idx0):
            col = aa_to_idx[sequence[pos0]]
            arr[row, col] = np.float32(arr[row, col] + bonus)
    return arr.astype(np.float64).tolist()


def build_sbp_3stage_schedule(
    *,
    soft_steps: int = 40,
    anneal_steps: int = 40,
    hard_steps: int = 20,
    soft_lr: float = 0.12,
    anneal_lr: float = 0.10,
    hard_lr: float = 0.05,
    alpha: float = 2.0,
    start_temperature: float = 1.0,
    end_temperature: float = 0.2,
    recycle_count: int = 10,
    recycle_grad_mode: str = "last_only",
    atomic_feature_mode: str = "dynamic_argmax",
    temp_lr_scaling: bool = True,
    aa_bias: Any = None,
    allowed_aa_mask: Any = None,
) -> dict[str, Any]:
    """Compile the 3-stage SBP schedule into a standard engine ``phased`` schedule."""
    if soft_steps < 0 or anneal_steps < 0 or hard_steps < 0 or (soft_steps + anneal_steps + hard_steps) < 1:
        raise _cfg_err("schedule", "Stage steps must be >= 0 with total steps >= 1.")

    common: dict[str, Any] = {
        "alpha": float(alpha),
        "atomic_feature_mode": str(atomic_feature_mode),
        "recycle_count": int(recycle_count),
        "recycle_grad_mode": str(recycle_grad_mode),
        "bias_placement": "pre_temp",
        "discrete_projection_mode": "logits_argmax",
        "ste_backend": "softmax",
        "logits_mask_zero": True,
        "token_seq_source": "pseudo",
        "msa_query_source": "pseudo",
        "profile_source": "pseudo",
        "msa_query_grad": True,
        "profile_grad": True,
        "temp_lr_scaling": bool(temp_lr_scaling),
    }
    if aa_bias is not None:
        common["aa_bias"] = copy.deepcopy(aa_bias)
    if allowed_aa_mask is not None:
        common["allowed_aa_mask"] = copy.deepcopy(allowed_aa_mask)

    phases: list[dict[str, Any]] = []
    if soft_steps > 0:
        phases.append({
            **common,
            "phase_id": "raw_to_soft",
            "steps": int(soft_steps),
            "mode": "auto",
            "temperature": float(start_temperature),
            "soft_weight": {
                "start": 0.0,
                "end": 1.0,
                "curve": "linear",
                "endpoint_convention": "colabdesign_1based",
            },
            "hard_weight": 0.0,
            "learning_rate": float(soft_lr),
            "loss_params": {"hard": 0.0},
        })
    if anneal_steps > 0:
        phases.append({
            **common,
            "phase_id": "anneal",
            "steps": int(anneal_steps),
            "mode": "auto",
            "temperature": {
                "start": float(start_temperature),
                "end": float(end_temperature),
                "curve": "quadratic_decay",
                "endpoint_convention": "colabdesign_1based",
            },
            "soft_weight": 1.0,
            "hard_weight": 0.0,
            "learning_rate": float(anneal_lr),
            "loss_params": {"hard": 0.0},
        })
    if hard_steps > 0:
        phases.append({
            **common,
            "phase_id": "hard_ste",
            "steps": int(hard_steps),
            "mode": "hard",
            "temperature": float(end_temperature),
            "soft_weight": 1.0,
            "hard_weight": 1.0,
            "learning_rate": float(hard_lr),
            "loss_params": {"hard": 1.0},
        })
    return {
        "kind": "phased",
        "terminal_rule": "last_phase_end",
        "phases": phases,
    }


def _build_ligand_chain(ligand: Mapping[str, Any]) -> tuple[dict[str, Any], str | None, str | None]:
    """Convert a concise ligand spec (``kind`` or ``ligand_kind``) to a standard engine chain."""
    lig = copy.deepcopy(dict(ligand))
    kind = str(lig.pop("ligand_kind", lig.pop("kind", "")))
    if kind not in ("ccd", "smiles", "user_ccd"):
        raise _cfg_err("ligand", f"Ligand kind must be 'ccd', 'smiles', or 'user_ccd', got {kind!r}.")
    chain: dict[str, Any] = {
        "kind": "ligand",
        "chain_id": str(lig.pop("chain_id", "C")),
        "ligand_kind": kind,
    }
    state_mmcif = lig.get("user_ccd_mmcif") if kind == "user_ccd" else None
    state_path = lig.get("user_ccd_path") if kind == "user_ccd" else None
    chain.update(lig)
    return chain, state_mmcif, state_path


def build_config(
    *,
    preset: str | None = DEFAULT_PRESET_ID,
    weights_path: str | Path | None = None,
    root_seed: int = 0,
    eval_seed: int | None = None,
    feature_seed: Any = UNSET,
    sequence: str | None = None,
    mutable_residues_1based: Sequence[int] | None = None,
    hinge_residues_1based: Sequence[int] | None = None,
    ligand: Mapping[str, Any] | None = None,
    protein_chain_id: str | None = None,
    apo_state_id: str = "sbp_apo",
    holo_state_id: str = "sbp_holo",
    var_id: str = "sbp_site",
    token_buckets: Sequence[int] | None = None,
    init_mode: str = "wt_noisy",
    wt_logit_bonus: float = 1.0,
    noise_std: float = 0.03,
    full_length_rng: bool = True,
    apo_enabled: bool = True,
    apo_tau: float = 0.02,
    apo_layers: Sequence[Mapping[str, Any]] | None = None,
    holo_enabled: bool = True,
    holo_tau: float = 0.5,
    holo_weight: float = 2.734626765322389,
    holo_exclude_first_bin: bool = True,
    holo_windows: Sequence[Mapping[str, Any]] | None = None,
    hinge_enabled: bool | None = None,
    hinge_coefficient: float = 0.0075,
    loss: Mapping[str, Any] | None = None,
    schedule: Mapping[str, Any] | None = None,
    optimizer: Mapping[str, Any] | None = None,
    eval_recycle_count: int = 10,
    model: Mapping[str, Any] | None = None,
    precision: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
) -> dict[str, Any]:
    from .loss import normalize_sbp_loss_params

    preset_data, _ = load_preset_data(preset)

    preset_seq = None if preset_data is None else str(preset_data["scaffold"]["sequence"])
    eff_seq = preset_seq if sequence is None else str(sequence)
    if not eff_seq:
        raise _cfg_err("sequence", "Protein sequence is required when preset is None.")
    scaffold_changed = preset_data is not None and eff_seq != preset_seq

    if mutable_residues_1based is not None:
        eff_mut = [int(r) for r in mutable_residues_1based]
    elif preset_data is not None and not scaffold_changed:
        eff_mut = [int(r) for r in preset_data["scaffold"]["mutable_residues_1based"]]
    else:
        raise _cfg_err("mutable_residues_1based", "mutable_residues_1based is required for a custom scaffold.")

    if hinge_residues_1based is not None:
        eff_hinge = [int(r) for r in hinge_residues_1based]
    elif preset_data is not None and not scaffold_changed:
        eff_hinge = [int(r) for r in preset_data["scaffold"]["hinge_residues_1based"]]
    else:
        eff_hinge = []

    eff_hinge_enabled = bool(eff_hinge) if hinge_enabled is None else bool(hinge_enabled)
    eff_pchain = protein_chain_id or (preset_data["scaffold"]["chain_id"] if preset_data else "A")

    eff_ligand_spec = ligand if ligand is not None else (preset_data["ligand"] if preset_data else None)
    if eff_ligand_spec is None:
        raise _cfg_err("ligand", "ligand specification is required when preset is None.")
    ligand_chain, user_ccd_mmcif, user_ccd_path = _build_ligand_chain(eff_ligand_spec)
    ligand_changed = preset_data is not None and ligand is not None

    # Only keep RbsB+HCY's [304] token bucket when both scaffold and ligand match the preset,
    # unless the caller explicitly passed token_buckets.
    eff_buckets: list[int] | None
    if token_buckets is not None:
        eff_buckets = [int(b) for b in token_buckets] if token_buckets else None
    elif preset_data is not None and not scaffold_changed and not ligand_changed:
        eff_buckets = list(preset_data["scaffold"]["token_buckets"])
    else:
        eff_buckets = None

    protein_chain: dict[str, Any] = {
        "kind": "protein",
        "chain_id": eff_pchain,
        "sequence": eff_seq,
        "unpaired_msa": "",
        "paired_msa": "",
        "templates": [],
    }
    if preset_data is not None and not scaffold_changed and preset_data["scaffold"].get("business_entity_id"):
        protein_chain["business_entity_id"] = preset_data["scaffold"]["business_entity_id"]

    binding = {
        "var_id": var_id,
        "var_indices": list(range(len(eff_mut))),
        "chain_id": eff_pchain,
        "residue_indices": [r - 1 for r in eff_mut],
    }
    apo_state: dict[str, Any] = {
        "state_id": apo_state_id,
        "chains": [copy.deepcopy(protein_chain)],
        "design_bindings": [copy.deepcopy(binding)],
    }
    holo_state: dict[str, Any] = {
        "state_id": holo_state_id,
        "chains": [copy.deepcopy(protein_chain), ligand_chain],
        "design_bindings": [copy.deepcopy(binding)],
    }
    if feature_seed is UNSET:
        raw_fs = preset_data["states"].get("feature_seed") if preset_data is not None else None
    else:
        raw_fs = feature_seed
    eff_feature_seed: int | None
    if raw_fs is None:
        eff_feature_seed = None
    else:
        if isinstance(raw_fs, bool) or not isinstance(raw_fs, int) or raw_fs < 0 or raw_fs > (2**32 - 1):
            raise _cfg_err("feature_seed", f"feature_seed must be an integer in [0, 2**32 - 1] or None, got {raw_fs!r}.")
        eff_feature_seed = int(raw_fs)

    if eff_buckets is not None:
        apo_state["token_buckets"] = list(eff_buckets)
        holo_state["token_buckets"] = list(eff_buckets)
    if eff_feature_seed is not None:
        apo_state["feature_seed"] = eff_feature_seed
        holo_state["feature_seed"] = eff_feature_seed
    if user_ccd_mmcif is not None:
        holo_state["user_ccd_mmcif"] = user_ccd_mmcif
    elif user_ccd_path is not None:
        holo_state["user_ccd_path"] = user_ccd_path

    def noisy_init(seed):
        values = build_wt_noisy_init_vars(
            eff_seq, eff_mut, seed=seed, wt_logit_bonus=wt_logit_bonus,
            noise_std=noise_std, full_length_rng=full_length_rng,
        )
        return {var_id: values}

    def default_loss():
        use_preset_loss = preset is not None and not scaffold_changed
        same_mut = use_preset_loss and eff_mut == list(preset_data["scaffold"]["mutable_residues_1based"])  # type: ignore[index]
        same_hinge = use_preset_loss and eff_hinge == list(preset_data["scaffold"]["hinge_residues_1based"])  # type: ignore[index]
        hinge_wt = (
            None
            if same_hinge
            else (_extract_wt_hinge_seq(eff_seq, eff_hinge) if (eff_hinge_enabled and eff_hinge) else None)
        )
        meta_params, _ = normalize_sbp_loss_params(
            preset=preset if use_preset_loss else None,
            apo_state_id=apo_state_id,
            holo_state_id=holo_state_id,
            protein_chain_id=eff_pchain,
            ligand_chain_id=str(ligand_chain["chain_id"]),
            var_id=var_id,
            apo_enabled=apo_enabled,
            apo_tau=apo_tau,
            apo_layers=apo_layers,
            holo_enabled=holo_enabled,
            holo_tau=holo_tau,
            holo_weight=holo_weight,
            holo_exclude_first_bin=holo_exclude_first_bin,
            holo_windows=holo_windows,
            hinge_enabled=eff_hinge_enabled,
            hinge_coefficient=hinge_coefficient,
            hinge_residues_1based=None if same_hinge else eff_hinge,
            hinge_wt_aas=hinge_wt,
            mutable_residues_1based=None if same_mut else eff_mut,
        )
        return loss_section(LOSS_ID, meta_params)

    if schedule is None:
        schedule = build_sbp_3stage_schedule()
    if optimizer is None:
        optimizer = {
            "id": "hallucination_lab.sgd",
            "version": "1.0.0",
            "params": {
                "learning_rate": 0.12,
                "momentum": 0.0,
                "nesterov": False,
                "weight_decay": 0.0,
                "norm_seq_grad": True,
                "grad_norm_eps": 1e-7,
                "norm_seq_grad_scope": "per_var",
            },
        }
    return assemble(
        _PHASE, [apo_state, holo_state], {var_id: len(eff_mut)},
        lambda: {var_id: _extract_wt_mut_seq(eff_seq, eff_mut)},
        init_mode=init_mode, init_std=None,
        wt_logit_bonus=wt_logit_bonus, noise_std=noise_std,
        loss=default_loss if loss is None else loss, schedule=schedule, optimizer=optimizer,
        num_msa=2, model=model, precision=precision,
        weights_path=weights_path, eval_recycle_count=eval_recycle_count,
        root_seed=root_seed, eval_seed=eval_seed, overrides=overrides,
        noisy_init=noisy_init,
    )
