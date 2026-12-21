"""Common assembly of task presets, state options, initialization and overrides."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import date, time
from functools import cache
from hashlib import sha256
from importlib import resources
import json
from pathlib import Path
import tomllib
from typing import Any

from ._common import AF3_CANONICAL_AA, UNSET, cfg_err, nonneg_int, pos_int, validate_aa_sequence


@cache
def _preset(package: str, name: str):
    raw = resources.files(f"{package}.data").joinpath(f"{name}.json").read_bytes()
    data = json.loads(raw)
    if data.get("preset_id") != name:
        raise ValueError(f"Invalid preset for {package}.")
    return data, sha256(raw).hexdigest()


def read_preset(package, expected, name, phase):
    if name is None:
        return None, None
    if name != expected:
        raise cfg_err(phase, "preset", f"Unknown preset {name!r}. Expected {expected!r}.")
    data, digest = _preset(package, expected)
    return deepcopy(data), digest


def _merge(base, patch):
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def _assignment(text, phase):
    name, sep, raw = str(text).partition("=")
    if not sep or raw.lstrip(" \t").startswith(("\r", "\n")):
        raise cfg_err(phase, "overrides", "Overrides must be key=value assignments.")
    name, raw = name.strip(), raw.strip()
    if raw in ("null", ""):
        return name, None if raw else ""
    try:
        parsed = tomllib.loads(f"value = {raw}")
    except tomllib.TOMLDecodeError as exc:
        if raw.startswith(('"', "'", "[", "{")) or any(c in raw for c in "\n\r\x00"):
            raise cfg_err(phase, name, "Invalid override value.") from exc
        return name, raw
    if len(parsed) != 1:
        raise cfg_err(phase, name, "Expected one TOML value.")
    value = parsed["value"]
    return name, value.isoformat() if isinstance(value, (date, time)) else value


def _overrides(raw, phase):
    if raw is None:
        return {}
    nested = {}
    if isinstance(raw, Mapping):
        nested = {str(k): deepcopy(v) for k, v in raw.items() if "." not in str(k)}
        pairs = ((str(k), v) for k, v in raw.items() if "." in str(k))
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        pairs = (_assignment(item, phase) for item in raw)
    else:
        raise cfg_err(phase, "overrides", "Expected a mapping or a list of key=value assignments.")
    dotted = {}
    leaves = set()
    for key, value in pairs:
        path = key.split(".")
        if any(not p or p.strip() != p or any(c in p for c in "\n\r\x00") for p in path):
            raise cfg_err(phase, "overrides", "Invalid dotted override key.")
        node = dotted
        for i, part in enumerate(path[:-1]):
            if tuple(path[:i + 1]) in leaves:
                raise cfg_err(phase, key, "Conflicting parent and child overrides.")
            node = node.setdefault(part, {})
        if path[-1] in node:
            raise cfg_err(phase, key, "Duplicate or conflicting override.")
        node[path[-1]] = value
        leaves.add(tuple(path))
    return _merge(nested, dotted)


def state_options(state, buckets, feature_seed, preset, changed, phase):
    defaults = preset["states"] if preset else {}
    if buckets is None and not changed:
        buckets = defaults.get("token_buckets")
    if buckets:
        state["token_buckets"] = [pos_int(b, "token_buckets", phase) for b in buckets]
    if feature_seed is UNSET:
        feature_seed = defaults.get("feature_seed", 101)
    if feature_seed is not None:
        state["feature_seed"] = nonneg_int(feature_seed, "feature_seed", phase)


def msa_count(chains, requested, phase, *, paired=False):
    if requested is not None:
        return pos_int(requested, "num_msa", phase)
    keys = ("unpaired_msa", "paired_msa") if paired else ("unpaired_msa",)
    for chain in chains:
        if any(str(chain.get(k) or "").strip() or chain.get(f"{k}_path") for k in keys):
            return 64
    return 2


def _noisy_sequence(seq, seed, bonus, std, phase):
    import numpy as np

    seq = validate_aa_sequence(seq, "wt_sequence", phase)
    rng = np.random.default_rng(seed)
    arr = rng.normal(0.0, float(std), size=(len(seq), 20)).astype(np.float32)
    if bonus != 0.0:
        for row, aa in enumerate(seq):
            col = AF3_CANONICAL_AA.index(aa)
            arr[row, col] = np.float32(arr[row, col] + np.float32(bonus))
    return arr.astype(np.float64).tolist()


def _initialize(problem, overrides, mode, sequences, seed, init_std, bonus, std, phase, noisy_init):
    """Infer the mode from overrides before generating any random values."""
    inputs = [k for k in ("init_vars", "init_vars_path", "init_sequences") if overrides.get(k) is not None]
    if len(inputs) > 1:
        field = "problem.init_vars" if "init_vars_path" in inputs and "init_vars" in inputs else "problem.init_mode"
        raise cfg_err(phase, field, f"Conflicting problem overrides: {', '.join(inputs)}.")
    if inputs:
        implied = "sequence" if inputs[0] == "init_sequences" else "explicit"
        if overrides.get("init_mode", implied) != implied:
            raise cfg_err(phase, "problem.init_mode", f"{inputs[0]} requires init_mode={implied!r}.")
        problem["init_mode"] = implied
        return

    explicit_mode = "init_mode" in overrides
    mode = overrides.get("init_mode", mode)
    problem["init_mode"] = mode
    if mode == "random" and init_std is not None and "init_std" not in overrides:
        problem["init_std"] = float(init_std)
    if mode == "wt_noisy" and explicit_mode:
        return  # An engine override is a literal engine mode.
    if mode not in ("sequence", "wt_noisy"):
        return
    if mode == "wt_noisy" and noisy_init is not None:
        problem["init_mode"] = "explicit"
        problem["init_vars"] = noisy_init(seed)
        return
    if callable(sequences):
        sequences = sequences()
    missing = [v for v in problem["design_vars"] if sequences.get(v) is None]
    if missing:
        if explicit_mode:
            return  # A missing sequence is diagnosed by the engine.
        raise cfg_err(phase, "init_mode", f"init_mode={mode!r} requires starting sequences for {missing}.")
    if mode == "sequence":
        problem["init_sequences"] = dict(sequences)
    else:
        problem["init_mode"] = "explicit"
        problem["init_vars"] = {
            vid: _noisy_sequence(sequences[vid], seed + i, bonus, std, phase)
            for i, vid in enumerate(problem["design_vars"])
        }


def loss_section(loss_id, params):
    return {
        "id": loss_id,
        "version": "1.0.0",
        "params": {k: v for k, v in params.items() if v is not None},
        "direction": "minimize",
        "comparability_scope": f"{loss_id}.v1",
    }


_DEFAULT_SCHEDULE = {
    "kind": "colabdesign_3stage",
    "soft_iters": 40,
    "temp_iters": 40,
    "hard_iters": 20,
    "alpha": 2.0,
    "end_temperature": 0.01,
    "pssm_hard": False,
    "atomic_feature_mode": "dynamic_argmax",
    "recycle_count": 1,
    "ramp_recycles": False,
    "recycle_grad_mode": "last_only",
    "learning_rate": 0.1,
}
_DEFAULT_OPTIMIZER = {
    "id": "hallucination_lab.adam",
    "version": "1.0.0",
    "state_version": 1,
    "params": {"learning_rate": 0.1},
}


def assemble(
    phase, states, variables, sequences, *, init_mode, init_std, wt_logit_bonus, noise_std,
    loss, schedule, optimizer, num_msa, model, precision, weights_path, eval_recycle_count,
    root_seed, eval_seed, overrides, noisy_init=None,
) -> dict[str, Any]:
    patch = _overrides(overrides, phase)
    if weights_path is not None:
        _merge(patch, {"model": {"weights_path": str(Path(weights_path).expanduser())}})
    seed = nonneg_int(root_seed, "root_seed", phase)
    if isinstance(patch.get("run"), Mapping) and "root_seed" in patch["run"]:
        seed = nonneg_int(patch["run"]["root_seed"], "run.root_seed", phase)

    problem = {"aa_alphabet": list(AF3_CANONICAL_AA), "design_vars": variables, "states": states}
    init_patch = patch["problem"] if isinstance(patch.get("problem"), Mapping) else {}
    _initialize(problem, init_patch, init_mode, sequences, seed, init_std, wt_logit_bonus, noise_std, phase, noisy_init)

    # SBP derives loss parameters from the same sites checked during initialization.
    if callable(loss):
        loss = loss()
    config = {
        "version": 1,
        "problem": problem,
        "loss": deepcopy(dict(loss)),
        "schedule": deepcopy(_DEFAULT_SCHEDULE if schedule is None else dict(schedule)),
        "optimizer": deepcopy(_DEFAULT_OPTIMIZER if optimizer is None else dict(optimizer)),
        "eval": {
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": int(eval_recycle_count),
            "rng_policy": "fixed",
        },
        "model": {
            "backend": "af3",
            "num_msa": num_msa,
            "msa_sampling": "fixed",
            "remat_pairformer": True,
            "remat_recycle": True,
            "execution_mode": "auto",
            **(deepcopy(dict(model)) if model is not None else {}),
        },
        "run": {
            "root_seed": seed,
            "eval_seed": eval_seed,
            "vjp_mode": "auto",
            "return_aux_embeddings": False,
            "retain_distograms": True,
        },
    }
    if precision is not None:
        config["precision"] = deepcopy(dict(precision))
    # A replacement must not inherit the original implementation's parameters.
    for key in ("optimizer", "loss"):
        override = patch.get(key)
        if isinstance(override, Mapping) and override.get("id") not in (None, config[key].get("id")):
            config[key] = {"version": "1.0.0", "params": {}}
            if key == "loss":
                config[key]["direction"] = "minimize"
    return _merge(config, patch)
