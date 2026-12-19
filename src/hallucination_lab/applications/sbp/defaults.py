"""Built-in RbsB-Cortisol preset and standard engine v1 config builders for SBP.

Every builder returns a standard Hallucination Lab v1 engine configuration or
batch queue dictionary so users can customize any field via normal engine TOML,
dicts, or ``--set`` overrides without a second configuration language.

Pure standard library at import time: NumPy is imported lazily only inside
``build_wt_noisy_init_vars``.
"""

from __future__ import annotations

import copy
import functools
import hashlib
from importlib import resources
import json
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

from hallucination_lab.config import (
    nest_dotted_overrides,
    parse_override_assignment,
)
from hallucination_lab.contracts import Diagnostic, ErrorCode, HallucinationLabError

DEFAULT_PRESET_ID: Final[str] = "rbsb_cortisol"
AVAILABLE_PRESETS: Final[tuple[str, ...]] = (DEFAULT_PRESET_ID,)
SBP_DEFAULT_LOSS_REF: Final[str] = "sbp"

SBP_LOSS_ID: Final[str] = "hallucination_lab.applications.sbp.design_loss"
SBP_LOSS_VERSION: Final[str] = "1.0.0"
SBP_LOSS_COMPARABILITY_SCOPE: Final[str] = "hallucination_lab.applications.sbp.design_loss.v1"
SBP_LOSS_LOCATOR: Final[str] = "hallucination_lab.applications.sbp.loss:build_sbp_loss"

AF3_CANONICAL_AA: Final[tuple[str, ...]] = (
    "A", "R", "N", "D", "C",
    "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P",
    "S", "T", "W", "Y", "V",
)

# Official AF3 distogram head binning: 63 edges spanning [2.3125, 21.6875] A
# in 0.3125 A steps, defining 64 distance bins.
AF3_DISTOGRAM_FIRST_EDGE_A: Final[float] = 2.3125
AF3_DISTOGRAM_BIN_WIDTH_A: Final[float] = 0.3125
AF3_DISTOGRAM_NUM_EDGES: Final[int] = 63
AF3_DISTOGRAM_NUM_BINS: Final[int] = 64
AF3_DISTOGRAM_EDGES_A: Final[tuple[float, ...]] = tuple(
    AF3_DISTOGRAM_FIRST_EDGE_A + AF3_DISTOGRAM_BIN_WIDTH_A * i
    for i in range(AF3_DISTOGRAM_NUM_EDGES)
)
AF3_DISTOGRAM_LAST_EDGE_A: Final[float] = AF3_DISTOGRAM_EDGES_A[-1]

_PRESET_FILES: Final[dict[str, str]] = {
    DEFAULT_PRESET_ID: "rbsb_cortisol.json",
}


_UNSET: Final[object] = object()


def _cfg_err(field: str, message: str) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(code=ErrorCode.CONFIG, phase="sbp.config", field=field, impact=message, message=message)
    )


def _validate_seed(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _cfg_err(field, f"{field} must be a non-negative integer, got {value!r}.")
    return int(value)


def _usage_err(field: str, message: str) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(code=ErrorCode.USAGE, phase="sbp.usage", field=field, impact=message, message=message)
    )


def _deep_merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for k, v in patch.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def normalize_overrides(overrides: Mapping[str, Any] | Sequence[str] | None) -> dict[str, Any]:
    """Normalize nested dicts, flat dotted dicts, or ``key=val`` CLI specs into a nested dict."""
    if overrides is None:
        return {}
    if isinstance(overrides, Mapping):
        nested: dict[str, Any] = {}
        dotted: list[tuple[str, Any]] = []
        for k, v in overrides.items():
            ks = str(k)
            if "." in ks:
                dotted.append((ks, copy.deepcopy(v)))
            else:
                nested[ks] = copy.deepcopy(v)
        return _deep_merge(nested, nest_dotted_overrides(dotted)) if dotted else nested
    if isinstance(overrides, Sequence) and not isinstance(overrides, (str, bytes)):
        pairs = [parse_override_assignment(str(item)) for item in overrides]
        return nest_dotted_overrides(pairs)
    raise _cfg_err("overrides", "overrides must be a mapping or sequence of 'key=value' strings.")


@functools.lru_cache(maxsize=4)
def _load_preset_cached(preset_id: str) -> tuple[dict[str, Any], str]:
    filename = _PRESET_FILES.get(preset_id)
    if filename is None:
        raise _cfg_err("preset", f"Unknown SBP preset {preset_id!r}; expected one of {list(AVAILABLE_PRESETS)}.")
    raw_bytes = (
        resources.files("hallucination_lab.applications.sbp.data")
        .joinpath(filename)
        .read_bytes()
    )
    digest = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict) or data.get("preset_id") != preset_id:
        raise _cfg_err("preset", f"Corrupt built-in SBP preset payload for {preset_id!r}.")
    return data, digest


def load_preset_data(preset_id: str = DEFAULT_PRESET_ID) -> tuple[dict[str, Any], str]:
    """Return ``(deep_copied_preset_dict, sha256_digest)`` for a built-in SBP preset."""
    data, digest = _load_preset_cached(preset_id)
    return copy.deepcopy(data), digest


def get_preset_digest(preset_id: str = DEFAULT_PRESET_ID) -> str:
    """Return the SHA-256 hex digest of the packaged preset JSON payload."""
    _, digest = _load_preset_cached(preset_id)
    return digest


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
    seed = _validate_seed(seed, "seed")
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


def build_sbp_config(
    *,
    preset: str | None = DEFAULT_PRESET_ID,
    weights_path: str | Path | None = None,
    root_seed: int = 0,
    eval_seed: int | None = None,
    feature_seed: Any = _UNSET,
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
    """Assemble a standard Hallucination Lab v1 engine config for SBP Hallucination.

    Defaults to the built-in RbsB-Cortisol case with a single CUDA path
    (``balanced_cuda`` + ``tf32``), 10 recycles, ``wt_noisy`` initialization,
    and the 40/40/20 3-stage schedule. Pass ``preset=None`` (or replace any
    section via arguments / ``overrides``) for fully custom scaffolds, ligands,
    loss geometries, schedules, optimizers, or custom losses.
    """
    from hallucination_lab.applications.sbp.loss import normalize_sbp_loss_params  # noqa: PLC0415

    preset_data: dict[str, Any] | None = None
    preset_digest: str | None = None
    if preset is not None:
        preset_data, preset_digest = load_preset_data(preset)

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
    if feature_seed is _UNSET:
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

    # Parse overrides upfront so run.root_seed affects wt_noisy init unless caller overrode init_vars/init_mode.
    ov = normalize_overrides(overrides)
    if weights_path is not None:
        ov = _deep_merge(ov, {"model": {"weights_path": str(Path(weights_path).expanduser())}})
    eff_root_seed = _validate_seed(root_seed, "root_seed")
    ov_run = ov.get("run") if isinstance(ov.get("run"), Mapping) else {}
    if "root_seed" in ov_run:
        eff_root_seed = _validate_seed(ov_run["root_seed"], "run.root_seed")

    problem: dict[str, Any] = {
        "aa_alphabet": list(AF3_CANONICAL_AA),
        "design_vars": {var_id: len(eff_mut)},
        "states": [apo_state, holo_state],
    }
    ov_problem = ov.get("problem", {}) if isinstance(ov.get("problem"), Mapping) else {}
    has_ov_mode = "init_mode" in ov_problem
    has_iv = "init_vars" in ov_problem and ov_problem["init_vars"] is not None
    has_ivp = "init_vars_path" in ov_problem and ov_problem["init_vars_path"] is not None
    has_iseq = "init_sequences" in ov_problem and ov_problem["init_sequences"] is not None
    has_explicit_ov = has_iv or has_ivp

    if has_iv and has_ivp:
        raise _cfg_err("problem.init_vars", "Cannot specify both problem.init_vars and problem.init_vars_path.")
    if has_explicit_ov and has_iseq:
        raise _cfg_err(
            "problem.init_mode",
            "Conflicting problem overrides: cannot combine problem.init_vars/init_vars_path with problem.init_sequences.",
        )

    if has_ov_mode:
        ov_mode = ov_problem["init_mode"]
        if ov_mode == "sequence" and has_explicit_ov:
            raise _cfg_err(
                "problem.init_mode",
                "Conflicting problem overrides: problem.init_mode='sequence' cannot be combined with init_vars/init_vars_path.",
            )
        if ov_mode == "explicit" and has_iseq:
            raise _cfg_err(
                "problem.init_mode",
                "Conflicting problem overrides: problem.init_mode='explicit' cannot be combined with init_sequences.",
            )
        if ov_mode == "random" and (has_explicit_ov or has_iseq):
            raise _cfg_err(
                "problem.init_mode",
                "Conflicting problem overrides: problem.init_mode='random' cannot be combined with init_vars/init_vars_path/init_sequences.",
            )
        problem["init_mode"] = ov_mode
        if ov_mode == "sequence" and not has_iseq:
            problem["init_sequences"] = {var_id: _extract_wt_mut_seq(eff_seq, eff_mut)}
    elif has_explicit_ov:
        problem["init_mode"] = "explicit"
    elif has_iseq:
        problem["init_mode"] = "sequence"
    elif init_mode == "wt_noisy":
        problem["init_mode"] = "explicit"
        problem["init_vars"] = {
            var_id: build_wt_noisy_init_vars(
                eff_seq,
                eff_mut,
                seed=eff_root_seed,
                wt_logit_bonus=wt_logit_bonus,
                noise_std=noise_std,
                full_length_rng=full_length_rng,
            )
        }
    elif init_mode == "sequence":
        problem["init_mode"] = "sequence"
        problem["init_sequences"] = {var_id: _extract_wt_mut_seq(eff_seq, eff_mut)}
    else:
        problem["init_mode"] = init_mode

    # Build loss section (either caller-provided custom engine [loss] or built-in SbpDesignLoss).
    if loss is not None:
        engine_loss = copy.deepcopy(dict(loss))
    else:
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
            preset_digest=preset_digest if use_preset_loss else None,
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
        engine_loss = {
            "id": SBP_LOSS_ID,
            "version": SBP_LOSS_VERSION,
            "params": {k: v for k, v in meta_params.items() if v is not None},
            "direction": "minimize",
            "comparability_scope": SBP_LOSS_COMPARABILITY_SCOPE,
        }

    engine_schedule = copy.deepcopy(dict(schedule)) if schedule is not None else build_sbp_3stage_schedule()
    engine_optimizer = copy.deepcopy(dict(optimizer)) if optimizer is not None else {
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
    engine_model: dict[str, Any] = {
        "backend": "af3",
        "num_msa": 2,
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
        "schedule": engine_schedule,
        "optimizer": engine_optimizer,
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

    if ov:
        # If overrides switch optimizer.id away from SGD, avoid leaking SGD-only params.
        if (
            isinstance(ov.get("optimizer"), Mapping)
            and ov["optimizer"].get("id") is not None
            and ov["optimizer"]["id"] != cfg["optimizer"]["id"]
        ):
            cfg["optimizer"] = {"id": ov["optimizer"]["id"], "version": ov["optimizer"].get("version", "1.0.0"), "params": {}}
        # If overrides switch loss.id away from SBP loss, avoid leaking SBP params and comparability_scope.
        if (
            isinstance(ov.get("loss"), Mapping)
            and ov["loss"].get("id") is not None
            and ov["loss"]["id"] != cfg["loss"]["id"]
        ):
            cfg["loss"] = {
                "id": ov["loss"]["id"],
                "version": ov["loss"].get("version", "1.0.0"),
                "params": {},
                "direction": ov["loss"].get("direction", "minimize"),
            }
        cfg = _deep_merge(cfg, ov)
    return cfg


def build_sbp_batch_config(
    seeds: Sequence[int],
    *,
    batch_options: Mapping[str, Any] | None = None,
    **config_kwargs: Any,
) -> dict[str, Any]:
    """Build a standard engine batch queue where each seed gets its own ``wt_noisy`` init.

    Follows engine batch precedence (``defaults < task < request < seed``): each seed
    overrides any ``run.root_seed`` present in ``overrides`` while preserving explicit
    ``run.eval_seed`` and all other overrides. Passing both ``seeds`` and ``root_seed``
    directly as a keyword argument is rejected with ``ErrorCode.USAGE``.
    """
    if "root_seed" in config_kwargs:
        raise _usage_err(
            "root_seed",
            "Cannot pass root_seed together with seeds to build_sbp_batch_config; each seed sets run.root_seed.",
        )
    seed_list = [_validate_seed(s, "seeds") for s in seeds]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise _cfg_err("seeds", "seeds must be a non-empty sequence of unique integers.")

    base_kwargs = dict(config_kwargs)
    base_ov = normalize_overrides(base_kwargs.pop("overrides", None))
    tasks: list[dict[str, Any]] = []
    for sd in seed_list:
        task_ov = copy.deepcopy(base_ov)
        if isinstance(task_ov.get("run"), Mapping):
            run_ov = dict(task_ov["run"])
            run_ov["root_seed"] = sd
            task_ov["run"] = run_ov
        task_cfg = build_sbp_config(root_seed=sd, overrides=task_ov or None, **base_kwargs)
        entry: dict[str, Any] = {"task_id": f"seed_{sd}", "config": task_cfg}
        if task_cfg.get("loss", {}).get("id") == SBP_LOSS_ID:
            entry["loss_ref"] = SBP_DEFAULT_LOSS_REF
        eval_loss = task_cfg.get("eval", {}).get("loss")
        if isinstance(eval_loss, Mapping) and eval_loss.get("id") == SBP_LOSS_ID:
            entry["eval_loss_ref"] = SBP_DEFAULT_LOSS_REF
        tasks.append(entry)
    doc: dict[str, Any] = {"version": 1, "tasks": tasks}
    if batch_options:
        doc["batch"] = copy.deepcopy(dict(batch_options))
    return doc
