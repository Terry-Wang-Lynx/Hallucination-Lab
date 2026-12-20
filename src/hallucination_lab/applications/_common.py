"""Shared lightweight stdlib helpers and engine API/CLI facade for applications.

Pure standard library at import time: NumPy is imported lazily only inside
``build_wt_noisy_init_vars``.
"""

from __future__ import annotations

import argparse
import copy
import importlib
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import tomllib
from typing import Any, Callable, Final, Mapping, Sequence, TextIO
import uuid

import hallucination_lab
from hallucination_lab import api as engine_api
from hallucination_lab.config import (
    nest_dotted_overrides,
    parse_override_assignment,
    resolve_config,
)
from hallucination_lab.contracts import (
    AF3AdapterProtocol,
    Diagnostic,
    ERROR_EXIT_CODES,
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    Receipt,
    Request,
    RequestStatus,
    SCHEMA_VERSION,
    VALID_OPERATIONS,
    receipt_to_dict,
)

AF3_CANONICAL_AA: Final[tuple[str, ...]] = (
    "A", "R", "N", "D", "C",
    "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P",
    "S", "T", "W", "Y", "V",
)
AF3_AA_SET: Final[frozenset[str]] = frozenset(AF3_CANONICAL_AA)

AF3_DISTOGRAM_FIRST_EDGE_A: Final[float] = 2.3125
AF3_DISTOGRAM_BIN_WIDTH_A: Final[float] = 0.3125
AF3_DISTOGRAM_NUM_EDGES: Final[int] = 63
AF3_DISTOGRAM_NUM_BINS: Final[int] = 64
AF3_DISTOGRAM_EDGES_A: Final[tuple[float, ...]] = tuple(
    AF3_DISTOGRAM_FIRST_EDGE_A + AF3_DISTOGRAM_BIN_WIDTH_A * i
    for i in range(AF3_DISTOGRAM_NUM_EDGES)
)
AF3_DISTOGRAM_LAST_EDGE_A: Final[float] = AF3_DISTOGRAM_EDGES_A[-1]

APP_COMMANDS: Final[tuple[str, ...]] = (*VALID_OPERATIONS, "show-config")
UNSET: Final[object] = object()


# === Validation & Config/Schedule/Init/Ligand Helpers ===


def err(code: ErrorCode, phase: str, field: str, message: str) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(code=code, phase=phase, field=field, impact=message, message=message)
    )


def cfg_err(phase: str, field: str, message: str) -> HallucinationLabError:
    return err(ErrorCode.CONFIG, phase, field, message)


def usage_err(phase: str, field: str, message: str) -> HallucinationLabError:
    return err(ErrorCode.USAGE, phase, field, message)


def contract_err(phase: str, field: str, message: str) -> HallucinationLabError:
    return err(ErrorCode.CONTRACT, phase, field, message)


def validate_seed(value: Any, field: str, phase: str) -> int:
    return nonneg_int(value, field, phase)


def pos_int(value: Any, field: str, phase: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise cfg_err(phase, field, f"{field} must be a positive integer, got {value!r}.")
    return int(value)


def nonneg_int(value: Any, field: str, phase: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise cfg_err(phase, field, f"{field} must be a non-negative integer, got {value!r}.")
    return int(value)


def pos_float(value: Any, field: str, phase: str, *, max_val: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise cfg_err(phase, field, f"{field} must be a finite number > 0, got {value!r}.")
    fval = float(value)
    if max_val is not None and fval > max_val:
        raise cfg_err(phase, field, f"{field} must be <= {max_val}, got {fval!r}.")
    return fval


def nonneg_float(value: Any, field: str, phase: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise cfg_err(phase, field, f"{field} must be a finite number >= 0, got {value!r}.")
    return float(value)


def finite_float(value: Any, field: str, phase: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise cfg_err(phase, field, f"{field} must be a finite number, got {value!r}.")
    return float(value)


def unique_pos_ints(seq: Any, field: str, phase: str, *, allow_empty: bool = False) -> list[int]:
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
        raise cfg_err(phase, field, f"{field} must be a list of 1-based positive integers.")
    out: list[int] = []
    seen: set[int] = set()
    for i, item in enumerate(seq):
        v = pos_int(item, f"{field}[{i}]", phase)
        if v in seen:
            raise cfg_err(phase, f"{field}[{i}]", f"Duplicate 1-based residue index {v} in {field}.")
        seen.add(v)
        out.append(v)
    if not out and not allow_empty:
        raise cfg_err(phase, field, f"{field} must not be empty.")
    return out


def resolve_state_id(
    state_id: str | None,
    *,
    preset_state_id: str | None,
    custom_default: str,
    phase: str,
) -> str:
    if state_id is not None:
        if not isinstance(state_id, str) or not state_id.strip():
            raise cfg_err(phase, "state_id", f"state_id must be a non-empty string, got {state_id!r}.")
        return state_id.strip()
    return preset_state_id if preset_state_id is not None else custom_default


def validate_aa_sequence(seq: Any, field: str, phase: str) -> str:
    if not isinstance(seq, str) or not seq.strip():
        raise cfg_err(phase, field, f"{field} must be a non-empty standard 20-AA sequence.")
    clean = seq.strip()
    bad = sorted({ch for ch in clean if ch not in AF3_AA_SET})
    if bad:
        raise cfg_err(phase, field, f"{field} contains non-standard amino acid(s): {bad}.")
    return clean


def deep_merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for k, v in patch.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def normalize_overrides(
    overrides: Mapping[str, Any] | Sequence[str] | None,
    phase: str,
) -> dict[str, Any]:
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
        return deep_merge(nested, nest_dotted_overrides(dotted)) if dotted else nested
    if isinstance(overrides, Sequence) and not isinstance(overrides, (str, bytes)):
        pairs = [parse_override_assignment(str(item)) for item in overrides]
        return nest_dotted_overrides(pairs)
    raise cfg_err(phase, "overrides", "overrides must be a mapping or sequence of key=value strings.")


def build_colabdesign_40_40_20_schedule(
    *,
    soft_iters: int = 40,
    temp_iters: int = 40,
    hard_iters: int = 20,
    alpha: float = 2.0,
    end_temperature: float = 0.01,
    pssm_hard: bool = False,
    atomic_feature_mode: str = "dynamic_argmax",
    recycle_count: int = 1,
    ramp_recycles: bool = False,
    recycle_grad_mode: str = "last_only",
    learning_rate: float = 0.1,
    phase: str = "app.config",
) -> dict[str, Any]:
    """Return the verified 40+40+20 colabdesign_3stage engine schedule."""
    s = nonneg_int(soft_iters, "schedule.soft_iters", phase)
    t = nonneg_int(temp_iters, "schedule.temp_iters", phase)
    h = nonneg_int(hard_iters, "schedule.hard_iters", phase)
    if s + t + h < 1:
        raise cfg_err(phase, "schedule", "Total schedule steps (soft_iters + temp_iters + hard_iters) must be >= 1.")
    return {
        "kind": "colabdesign_3stage",
        "soft_iters": s,
        "temp_iters": t,
        "hard_iters": h,
        "alpha": pos_float(alpha, "schedule.alpha", phase),
        "end_temperature": pos_float(end_temperature, "schedule.end_temperature", phase),
        "pssm_hard": bool(pssm_hard),
        "atomic_feature_mode": str(atomic_feature_mode),
        "recycle_count": nonneg_int(recycle_count, "schedule.recycle_count", phase),
        "ramp_recycles": bool(ramp_recycles),
        "recycle_grad_mode": str(recycle_grad_mode),
        "learning_rate": pos_float(learning_rate, "schedule.learning_rate", phase),
    }


def default_adam_optimizer(learning_rate: float = 0.1) -> dict[str, Any]:
    return {
        "id": "hallucination_lab.adam",
        "version": "1.0.0",
        "state_version": 1,
        "params": {"learning_rate": float(learning_rate)},
    }


def build_wt_noisy_init_vars(
    wt_sequence: str,
    *,
    seed: int = 0,
    wt_logit_bonus: float = 1.0,
    noise_std: float = 0.03,
    phase: str = "app.config",
) -> list[list[float]]:
    """Deterministic float32 N(0, noise_std) + wt_logit_bonus on WT columns."""
    seed_i = validate_seed(seed, "seed", phase)
    seq = validate_aa_sequence(wt_sequence, "wt_sequence", phase)
    import numpy as np  # noqa: PLC0415

    aa_to_idx = {aa: i for i, aa in enumerate(AF3_CANONICAL_AA)}
    rng = np.random.default_rng(seed_i)
    arr = rng.normal(0.0, float(noise_std), size=(len(seq), 20)).astype(np.float32)
    if wt_logit_bonus != 0.0:
        bonus = np.float32(wt_logit_bonus)
        for row, aa in enumerate(seq):
            col = aa_to_idx[aa]
            arr[row, col] = np.float32(arr[row, col] + bonus)
    return arr.astype(np.float64).tolist()


def apply_problem_init(
    problem: dict[str, Any],
    *,
    init_mode: str,
    ov_prob: Mapping[str, Any],
    var_id: str,
    wt_seq: str | None,
    seed: int,
    init_std: float,
    wt_logit_bonus: float,
    noise_std: float,
    phase: str,
) -> None:
    """Populate ``problem`` init fields while respecting ``overrides.problem`` safely."""
    has_ov_mode = "init_mode" in ov_prob
    has_iv = "init_vars" in ov_prob and ov_prob["init_vars"] is not None
    has_ivp = "init_vars_path" in ov_prob and ov_prob["init_vars_path"] is not None
    has_iseq = "init_sequences" in ov_prob and ov_prob["init_sequences"] is not None
    has_explicit_ov = has_iv or has_ivp

    if has_iv and has_ivp:
        raise cfg_err(phase, "problem.init_vars", "Cannot specify both problem.init_vars and problem.init_vars_path.")
    if has_explicit_ov and has_iseq:
        raise cfg_err(
            phase,
            "problem.init_mode",
            "Conflicting problem overrides: cannot combine problem.init_vars/init_vars_path with problem.init_sequences.",
        )

    if has_ov_mode:
        ov_mode = ov_prob["init_mode"]
        if ov_mode == "sequence" and has_explicit_ov:
            raise cfg_err(
                phase,
                "problem.init_mode",
                "Conflicting problem overrides: problem.init_mode='sequence' cannot be combined with init_vars/init_vars_path.",
            )
        if ov_mode == "explicit" and has_iseq:
            raise cfg_err(
                phase,
                "problem.init_mode",
                "Conflicting problem overrides: problem.init_mode='explicit' cannot be combined with init_sequences.",
            )
        if ov_mode == "random" and (has_explicit_ov or has_iseq):
            raise cfg_err(
                phase,
                "problem.init_mode",
                "Conflicting problem overrides: problem.init_mode='random' cannot be combined with init_vars/init_vars_path/init_sequences.",
            )
        problem["init_mode"] = ov_mode
        if ov_mode == "random" and "init_std" not in ov_prob:
            problem["init_std"] = float(init_std)
        elif ov_mode == "sequence" and not has_iseq and wt_seq is not None:
            problem["init_sequences"] = {var_id: wt_seq}
        return

    if has_explicit_ov:
        problem["init_mode"] = "explicit"
        return
    if has_iseq:
        problem["init_mode"] = "sequence"
        return

    if init_mode == "wt_noisy":
        if wt_seq is None:
            raise cfg_err(phase, "init_mode", "init_mode='wt_noisy' requires a reference sequence.")
        problem["init_mode"] = "explicit"
        problem["init_vars"] = {
            var_id: build_wt_noisy_init_vars(wt_seq, seed=seed, wt_logit_bonus=wt_logit_bonus, noise_std=noise_std, phase=phase)
        }
    elif init_mode == "sequence":
        if wt_seq is None:
            raise cfg_err(phase, "init_mode", "init_mode='sequence' requires a reference sequence.")
        problem["init_mode"] = "sequence"
        problem["init_sequences"] = {var_id: wt_seq}
    elif init_mode == "random":
        problem["init_mode"] = "random"
        problem["init_std"] = float(init_std)
    else:
        problem["init_mode"] = init_mode


def prefix_loss_param_field(section_prefix: str, field: str | None) -> str:
    if not field or field == "loss":
        return section_prefix
    if field.startswith(f"{section_prefix}."):
        return field
    return f"{section_prefix}.params.{field}"


def normalize_protein_chain_specs(
    raw_chains: Sequence[Mapping[str, Any]],
    *,
    field: str,
    phase: str,
    default_templates_empty: bool = False,
) -> list[dict[str, Any]]:
    """Normalize custom protein chain mappings while preserving engine chain fields."""
    if not isinstance(raw_chains, Sequence) or isinstance(raw_chains, (str, bytes)) or not raw_chains:
        raise cfg_err(phase, field, f"{field} must be a non-empty list of chain dicts.")
    chains: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(raw_chains):
        if not isinstance(raw, Mapping):
            raise cfg_err(phase, f"{field}[{idx}]", f"Each entry in {field} must be a mapping.")
        doc = copy.deepcopy(dict(raw))
        if "kind" in doc:
            if doc["kind"] != "protein":
                raise cfg_err(
                    phase,
                    f"{field}[{idx}].kind",
                    f"{field}[{idx}].kind must be 'protein', got {doc['kind']!r}.",
                )
        else:
            doc["kind"] = "protein"

        raw_cid = doc.get("chain_id")
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            raise cfg_err(phase, f"{field}[{idx}].chain_id", f"{field}[{idx}] requires non-empty chain_id.")
        cid = raw_cid.strip()
        if cid in seen_ids:
            raise cfg_err(phase, f"{field}[{idx}].chain_id", f"Duplicate chain_id {cid!r} in {field}.")
        seen_ids.add(cid)
        doc["chain_id"] = cid

        doc["sequence"] = validate_aa_sequence(doc.get("sequence"), f"{field}[{idx}].sequence", phase)

        for path_k in ("unpaired_msa_path", "paired_msa_path"):
            if path_k in doc and isinstance(doc[path_k], Path):
                doc[path_k] = str(doc[path_k].expanduser())

        if "unpaired_msa" not in doc and doc.get("unpaired_msa_path") is None:
            doc["unpaired_msa"] = ""
        if "paired_msa" not in doc and doc.get("paired_msa_path") is None:
            doc["paired_msa"] = ""
        if default_templates_empty and "templates" not in doc:
            doc["templates"] = []

        chains.append(doc)
    return chains


def build_ligand_chain(
    ligand: Mapping[str, Any],
    *,
    default_chain_id: str,
    field: str,
    phase: str,
) -> tuple[dict[str, Any], str | None, str | None]:
    if not isinstance(ligand, Mapping):
        raise cfg_err(phase, field, f"{field} must be a mapping.")
    lig = copy.deepcopy(dict(ligand))
    kind = str(lig.pop("ligand_kind", lig.pop("kind", "")))
    if kind not in ("ccd", "smiles", "user_ccd"):
        raise cfg_err(phase, f"{field}.kind", f"Ligand kind must be ccd, smiles, or user_ccd, got {kind!r}.")
    chain_id = str(lig.pop("chain_id", default_chain_id)).strip()
    if not chain_id:
        raise cfg_err(phase, f"{field}.chain_id", f"{field}.chain_id must be non-empty.")
    user_mmcif = lig.pop("user_ccd_mmcif", None)
    user_path = lig.pop("user_ccd_path", None)
    if kind == "user_ccd" and user_mmcif is not None and user_path is not None:
        raise cfg_err(phase, field, f"{field} cannot set both user_ccd_mmcif and user_ccd_path.")
    chain: dict[str, Any] = {
        "kind": "ligand",
        "chain_id": chain_id,
        "ligand_kind": kind,
    }
    chain.update(lig)
    return chain, (None if user_mmcif is None else str(user_mmcif)), (None if user_path is None else str(user_path))


def apply_overrides_safely(
    cfg: dict[str, Any],
    ov: Mapping[str, Any],
    *,
    app_loss_id: str | None = None,
) -> dict[str, Any]:
    if not ov:
        return cfg
    out = copy.deepcopy(cfg)
    current_opt_id = out["optimizer"].get("id") if isinstance(out.get("optimizer"), Mapping) else None
    if (
        isinstance(ov.get("optimizer"), Mapping)
        and ov["optimizer"].get("id") is not None
        and ov["optimizer"]["id"] != current_opt_id
    ):
        out["optimizer"] = {
            "id": ov["optimizer"]["id"],
            "version": ov["optimizer"].get("version", "1.0.0"),
            "params": {},
        }
    current_loss_id = out["loss"].get("id") if isinstance(out.get("loss"), Mapping) else app_loss_id
    if (
        isinstance(ov.get("loss"), Mapping)
        and ov["loss"].get("id") is not None
        and ov["loss"]["id"] != current_loss_id
    ):
        out["loss"] = {
            "id": ov["loss"]["id"],
            "version": ov["loss"].get("version", "1.0.0"),
            "params": {},
            "direction": ov["loss"].get("direction", "minimize"),
        }
    return deep_merge(out, ov)


def derive_wt_var_seqs(cfg_doc: Mapping[str, Any], *, phase: str) -> dict[str, str]:
    """Derive wild-type mutable variable sequences from any standard engine v1 config."""
    problem = cfg_doc.get("problem")
    if not isinstance(problem, Mapping):
        raise cfg_err(phase, "problem", "Cannot derive wild-type candidate without [problem] configuration.")
    design_vars = problem.get("design_vars")
    if not isinstance(design_vars, Mapping) or not design_vars:
        raise cfg_err(phase, "problem.design_vars", "Cannot derive wild-type candidate without [problem.design_vars].")

    expected_lengths: dict[str, int] = {}
    pos_aa: dict[str, dict[int, tuple[str, str]]] = {}
    for vid, vlen in design_vars.items():
        if not isinstance(vid, str) or isinstance(vlen, bool) or not isinstance(vlen, int) or vlen < 1:
            raise cfg_err(phase, f"problem.design_vars.{vid}", f"Invalid design_vars entry {vid!r}={vlen!r}.")
        expected_lengths[vid] = vlen
        pos_aa[vid] = {}

    for st_idx, st in enumerate(problem.get("states") or ()):
        if not isinstance(st, Mapping):
            continue
        state_id = st.get("state_id", f"state[{st_idx}]")
        chain_seqs = {
            c.get("chain_id"): c.get("sequence")
            for c in (st.get("chains") or ())
            if isinstance(c, Mapping) and c.get("kind") == "protein" and isinstance(c.get("sequence"), str)
        }
        for b in st.get("design_bindings") or ():
            if not isinstance(b, Mapping):
                continue
            vid = b.get("var_id")
            cid = b.get("chain_id")
            r_idxs = b.get("residue_indices")
            v_idxs = b.get("var_indices")
            seq = chain_seqs.get(cid)
            if (
                not isinstance(vid, str)
                or vid not in pos_aa
                or seq is None
                or not isinstance(r_idxs, Sequence)
                or not isinstance(v_idxs, Sequence)
                or len(r_idxs) != len(v_idxs)
            ):
                continue
            vlen = expected_lengths[vid]
            for raw_vi, raw_ri in zip(v_idxs, r_idxs):
                vi, ri = int(raw_vi), int(raw_ri)
                if vi < 0 or vi >= vlen or ri < 0 or ri >= len(seq):
                    raise cfg_err(
                        phase,
                        f"problem.design_vars.{vid}",
                        f"Out-of-range binding index for {vid!r} in state={state_id!r}, chain={cid!r}.",
                    )
                aa = seq[ri]
                src = f"state={state_id!r}, chain={cid!r}, residue_index={ri}"
                prev = pos_aa[vid].get(vi)
                if prev is not None and prev[0] != aa:
                    raise cfg_err(
                        phase,
                        f"problem.design_vars.{vid}",
                        f"Conflicting wild-type residues for {vid!r} at var_index={vi}: {prev[0]!r} vs {aa!r}.",
                    )
                pos_aa[vid][vi] = (aa, src)

    wt_by_var: dict[str, str] = {}
    for vid, vlen in expected_lengths.items():
        missing = [i for i in range(vlen) if i not in pos_aa[vid]]
        if missing:
            raise cfg_err(
                phase,
                f"problem.design_vars.{vid}",
                f"Cannot derive wild-type sequence for {vid!r}: {len(missing)} positions have no reference protein sequence (e.g. de novo chain).",
            )
        wt_by_var[vid] = "".join(pos_aa[vid][i][0] for i in range(vlen))
    return wt_by_var


# === AppSpec & Engine Request/Extension Preparation ===


@dataclass(frozen=True)
class AppSpec:
    app_name: str
    prog: str
    description: str
    loss_id: str
    loss_locator: str
    default_loss_ref: str
    build_config: Callable[..., dict[str, Any]]
    build_batch_config: Callable[..., dict[str, Any]]
    validate_merged_config: Callable[..., None] | None = None
    build_runtime_config: Callable[..., dict[str, Any]] | None = None


def _try_load_config_dict(config_path: str | Path | None, config: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if isinstance(config, Mapping):
        return config
    if config_path is None:
        return None
    p = Path(config_path).expanduser()
    try:
        raw = p.read_bytes()
        doc = json.loads(raw.decode("utf-8")) if p.suffix.lower() == ".json" else tomllib.loads(raw.decode("utf-8"))
        return doc if isinstance(doc, Mapping) else None
    except Exception:
        return None


def _detect_loss_usage(
    cfg_doc: Mapping[str, Any] | None,
    overrides: Mapping[str, Any],
    loss_id: str,
) -> tuple[bool, bool]:
    opt_id = eval_id = None
    if isinstance(cfg_doc, Mapping):
        if isinstance(cfg_doc.get("loss"), Mapping):
            opt_id = cfg_doc["loss"].get("id")
        if isinstance(cfg_doc.get("eval"), Mapping) and isinstance(cfg_doc["eval"].get("loss"), Mapping):
            eval_id = cfg_doc["eval"]["loss"].get("id")
    if isinstance(overrides.get("loss"), Mapping) and overrides["loss"].get("id") is not None:
        opt_id = overrides["loss"]["id"]
    if isinstance(overrides.get("eval"), Mapping) and isinstance(overrides["eval"].get("loss"), Mapping):
        if overrides["eval"]["loss"].get("id") is not None:
            eval_id = overrides["eval"]["loss"]["id"]
    return (opt_id == loss_id, eval_id == loss_id)


def _cli_binding_map(raw: Any) -> dict[str, str]:
    if isinstance(raw, Mapping):
        return {str(k).strip(): str(v).strip() for k, v in raw.items() if v is not None}
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        out: dict[str, str] = {}
        for item in raw:
            if isinstance(item, str) and "=" in item:
                k, v = item.split("=", 1)
                out[k.strip()] = v.strip()
        return out
    return {}


def _cli_binding_keys(raw: Any) -> set[str]:
    return set(_cli_binding_map(raw).keys())


@dataclass(frozen=True)
class _ResolvedLossBinding:
    explicit: bool
    is_builtin: bool
    instance: Any | None = None


def _resolve_locator_symbol(spec_str: str) -> tuple[bool, Any]:
    """Resolve a ``pkg.mod:attr`` locator without instantiating callables (reusing ExtensionRef syntax)."""
    try:
        ref = ExtensionRef(spec_str.strip())
    except ValueError:
        return False, None
    try:
        mod = importlib.import_module(ref.module_name)
        target: Any = mod
        for part in ref.attr_path.split("."):
            target = getattr(target, part)
        return True, target
    except Exception:
        return False, None


def _builtin_loss_targets(loss_locator: str, *, allow_import: bool) -> tuple[Any | None, type | None]:
    """Return ``(builtin_factory, builtin_class)`` for ``loss_locator`` without matching custom subclasses."""
    try:
        ref = ExtensionRef(loss_locator)
    except ValueError:
        return None, None
    mod = sys.modules.get(ref.module_name)
    if mod is None:
        if not allow_import:
            return None, None
        try:
            mod = importlib.import_module(ref.module_name)
        except Exception:
            return None, None
    factory: Any = mod
    for part in ref.attr_path.split("."):
        factory = getattr(factory, part, None)
        if factory is None:
            return None, None
    builtin_cls: type | None = None
    if isinstance(factory, type):
        builtin_cls = factory
    else:
        ret_ann = getattr(factory, "__annotations__", {}).get("return")
        if isinstance(ret_ann, type):
            builtin_cls = ret_ann
        elif isinstance(ret_ann, str):
            cand = getattr(mod, ret_ann, None)
            if isinstance(cand, type):
                builtin_cls = cand
    return factory, builtin_cls


def _inspect_builtin_loss_binding(binding: Any, loss_locator: str) -> tuple[bool, Any | None]:
    """Return ``(is_builtin, live_instance_or_None)`` for unset, canonical/alias refs, or exact built-in instances.

    Custom classes or subclasses—even when declaring the same ``metadata.loss_id``—return ``(False, None)``.
    """
    if binding is None:
        return True, None
    if isinstance(binding, (str, ExtensionRef)):
        spec_str = binding.spec.strip() if isinstance(binding, ExtensionRef) else binding.strip()
        if spec_str == loss_locator:
            return True, None
        ok, target = _resolve_locator_symbol(spec_str)
        if not ok:
            return False, None
        factory, builtin_cls = _builtin_loss_targets(loss_locator, allow_import=True)
        if factory is not None and target is factory:
            return True, None
        if builtin_cls is not None and target is builtin_cls:
            return True, None
        if builtin_cls is not None and type(target) is builtin_cls:
            return True, target
        return False, None

    # Live Python object: can only be an exact built-in instance/symbol if its defining module is already loaded.
    factory, builtin_cls = _builtin_loss_targets(loss_locator, allow_import=False)
    if builtin_cls is not None and type(binding) is builtin_cls:
        return True, binding
    if factory is not None and binding is factory:
        return True, None
    if builtin_cls is not None and binding is builtin_cls:
        return True, None
    return False, None


def _resolve_role_binding(
    py_val: Any,
    cli_val: Any,
    loss_locator: str,
    *,
    allow_equal_spec: bool,
) -> _ResolvedLossBinding:
    if py_val is None and cli_val is None:
        return _ResolvedLossBinding(explicit=False, is_builtin=True, instance=None)
    if py_val is not None and cli_val is not None:
        if allow_equal_spec and isinstance(py_val, (str, ExtensionRef)) and isinstance(cli_val, (str, ExtensionRef)):
            py_s = py_val.spec.strip() if isinstance(py_val, ExtensionRef) else py_val.strip()
            cli_s = cli_val.spec.strip() if isinstance(cli_val, ExtensionRef) else cli_val.strip()
            if py_s == cli_s:
                is_bi, inst = _inspect_builtin_loss_binding(py_val, loss_locator)
                return _ResolvedLossBinding(explicit=True, is_builtin=is_bi, instance=inst)
        # Conflicting Python and CLI bindings: defer to engine USAGE conflict error.
        return _ResolvedLossBinding(explicit=True, is_builtin=False, instance=None)
    val = py_val if py_val is not None else cli_val
    is_bi, inst = _inspect_builtin_loss_binding(val, loss_locator)
    return _ResolvedLossBinding(explicit=True, is_builtin=is_bi, instance=inst)


def _resolve_task_role_binding(
    spec: AppSpec,
    *,
    tid: str,
    t_refs: Mapping[str, Any],
    role: str,
    ref_key: str,
    impl_key: str,
    cli_map: Mapping[str, str],
    raw_task_ext: Mapping[str, ExtensionBindings] | None,
    merged_named: Mapping[str, ExtensionBindings],
    raw_global_ext: ExtensionBindings | None,
    req_inputs: Mapping[str, Any],
) -> _ResolvedLossBinding:
    t_ext = raw_task_ext.get(tid) if raw_task_ext is not None else None
    py_task_val = getattr(t_ext, role, None) if t_ext is not None else None
    cli_task_val = cli_map.get(tid)
    if py_task_val is not None or cli_task_val is not None:
        return _resolve_role_binding(py_task_val, cli_task_val, spec.loss_locator, allow_equal_spec=False)
    ref_name = t_refs.get(ref_key)
    if isinstance(ref_name, str) and ref_name:
        py_named_obj = merged_named.get(ref_name)
        py_named_val = getattr(py_named_obj, role, None) if py_named_obj is not None else None
        cli_named_val = cli_map.get(ref_name)
        if py_named_val is not None or cli_named_val is not None:
            return _resolve_role_binding(py_named_val, cli_named_val, spec.loss_locator, allow_equal_spec=False)
        return _ResolvedLossBinding(explicit=True, is_builtin=False, instance=None)
    py_global_val = getattr(raw_global_ext, role, None) if raw_global_ext is not None else None
    cli_global_val = req_inputs.get(impl_key)
    return _resolve_role_binding(py_global_val, cli_global_val, spec.loss_locator, allow_equal_spec=True)


def _thaw_instance_loss_params(inst: Any | None) -> Mapping[str, Any] | None:
    if inst is None:
        return None
    meta = getattr(inst, "metadata", None)
    params = getattr(meta, "params", None) if meta is not None else None
    if not isinstance(params, Mapping):
        return None
    from hallucination_lab.api.inputs import _thaw_api  # noqa: PLC0415

    thawed = _thaw_api(params)
    return thawed if isinstance(thawed, Mapping) else None


def _validate_effective_losses(
    spec: AppSpec,
    merged_cfg: Mapping[str, Any],
    *,
    phase: str,
    need_opt_loss: bool,
    opt_binding: _ResolvedLossBinding,
    eval_binding: _ResolvedLossBinding,
) -> None:
    """Invoke ``spec.validate_merged_config`` strictly for effective built-in opt/eval loss bindings and params."""
    if spec.validate_merged_config is None:
        return
    loss_tbl = merged_cfg.get("loss") if isinstance(merged_cfg.get("loss"), Mapping) else None
    eval_tbl = merged_cfg.get("eval") if isinstance(merged_cfg.get("eval"), Mapping) else None
    eval_loss_tbl = eval_tbl.get("loss") if isinstance(eval_tbl, Mapping) and isinstance(eval_tbl.get("loss"), Mapping) else None

    opt_uses_id = loss_tbl is not None and loss_tbl.get("id") == spec.loss_id
    eval_uses_id = eval_loss_tbl is not None and eval_loss_tbl.get("id") == spec.loss_id

    check_opt = False
    opt_params_ov: Mapping[str, Any] | None = None
    check_eval = False
    eval_params_ov: Mapping[str, Any] | None = None

    if need_opt_loss:
        if opt_uses_id and opt_binding.is_builtin:
            check_opt = True
            opt_params_ov = _thaw_instance_loss_params(opt_binding.instance)
        if eval_loss_tbl is not None:
            if eval_uses_id and eval_binding.is_builtin:
                check_eval = True
                eval_params_ov = _thaw_instance_loss_params(eval_binding.instance)
        elif eval_binding.explicit and opt_uses_id and eval_binding.is_builtin:
            # [eval.loss] omitted -> explicit eval_loss evaluates [loss]
            if not check_opt or eval_binding.instance is not None:
                check_eval = True
                eval_params_ov = _thaw_instance_loss_params(eval_binding.instance)
    else:
        # Score operation: only eval_loss executes (falling back to opt_loss when [eval.loss] is omitted).
        if eval_loss_tbl is not None:
            if eval_uses_id and eval_binding.is_builtin:
                check_eval = True
                eval_params_ov = _thaw_instance_loss_params(eval_binding.instance)
        elif opt_uses_id:
            eff_eval = eval_binding if eval_binding.explicit else opt_binding
            if eff_eval.is_builtin:
                check_eval = True
                eval_params_ov = _thaw_instance_loss_params(eff_eval.instance)

    spec.validate_merged_config(
        merged_cfg,
        phase=phase,
        check_opt=check_opt,
        check_eval=check_eval,
        opt_params_override=opt_params_ov,
        eval_params_override=eval_params_ov,
    )


def _merge_single_ext(
    spec: AppSpec,
    extensions: ExtensionBindings | None,
    inputs: Mapping[str, Any],
    *,
    bind_opt: bool,
    bind_eval: bool,
) -> ExtensionBindings | None:
    ref = ExtensionRef(spec.loss_locator)
    opt_loss = None if extensions is None else extensions.opt_loss
    eval_loss = None if extensions is None else extensions.eval_loss
    optimizer = None if extensions is None else extensions.optimizer
    if bind_opt and opt_loss is None and inputs.get("loss_impl") is None:
        opt_loss = ref
    if bind_eval and eval_loss is None and inputs.get("eval_loss_impl") is None:
        eval_loss = ref
    if opt_loss is None and eval_loss is None and optimizer is None:
        return None
    return ExtensionBindings(opt_loss=opt_loss, eval_loss=eval_loss, optimizer=optimizer)


def _merge_named_ext(
    spec: AppSpec,
    named_extensions: Mapping[str, ExtensionBindings] | None,
    inputs: Mapping[str, Any],
) -> dict[str, ExtensionBindings]:
    merged: dict[str, ExtensionBindings] = dict(named_extensions or {})
    alias = spec.default_loss_ref
    has_cli_opt = alias in _cli_binding_keys(inputs.get("loss_bindings"))
    has_cli_eval = alias in _cli_binding_keys(inputs.get("eval_loss_bindings"))
    if alias not in merged and not (has_cli_opt and has_cli_eval):
        ref = ExtensionRef(spec.loss_locator)
        merged[alias] = ExtensionBindings(
            opt_loss=None if has_cli_opt else ref,
            eval_loss=None if has_cli_eval else ref,
        )
    return merged


def _detect_snapshot_loss(
    spec: AppSpec,
    *,
    run_dir: str | Path | None = None,
    snapshot_ref: str | Path | None = None,
) -> tuple[bool, bool]:
    candidates: list[Path] = []
    if run_dir is not None:
        candidates.append(Path(run_dir).expanduser().resolve() / "config" / "resolved_config.json")
    if snapshot_ref is not None:
        sp = Path(snapshot_ref).expanduser().resolve()
        for anc in (sp, *sp.parents[:3]):
            candidates.append(anc / "config" / "resolved_config.json")
    for p in candidates:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        eff = doc.get("effective", doc) if isinstance(doc, Mapping) else None
        if isinstance(eff, Mapping):
            return _detect_loss_usage(eff, {}, spec.loss_id)
    return (False, False)


def _parse_seeds(seeds: Sequence[int] | str) -> list[int]:
    from hallucination_lab.runtime.batch import parse_seeds_arg  # noqa: PLC0415

    raw = list(seeds) if isinstance(seeds, Sequence) and not isinstance(seeds, (str, bytes, bytearray)) else seeds
    return parse_seeds_arg(raw, field="seeds")


def build_default_batch_config(
    spec: AppSpec,
    seeds: Sequence[int],
    *,
    batch_options: Mapping[str, Any] | None = None,
    _config_builder: Callable[..., dict[str, Any]] | None = None,
    **config_kwargs: Any,
) -> dict[str, Any]:
    phase = f"{spec.app_name}.batch"
    if "root_seed" in config_kwargs:
        raise usage_err(phase, "root_seed", "Cannot pass root_seed together with seeds; each seed sets run.root_seed.")
    seed_list = [validate_seed(s, "seeds", phase) for s in seeds]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise cfg_err(phase, "seeds", "seeds must be a non-empty sequence of unique integers.")

    base_kwargs = dict(config_kwargs)
    base_ov = normalize_overrides(base_kwargs.pop("overrides", None), phase)
    tasks: list[dict[str, Any]] = []
    for sd in seed_list:
        task_ov = copy.deepcopy(base_ov)
        if isinstance(task_ov.get("run"), Mapping):
            run_ov = dict(task_ov["run"])
            run_ov["root_seed"] = sd
            task_ov["run"] = run_ov
        cfg_builder = spec.build_config if _config_builder is None else _config_builder
        task_cfg = cfg_builder(root_seed=sd, overrides=task_ov or None, **base_kwargs)
        entry: dict[str, Any] = {"task_id": f"seed_{sd}", "config": task_cfg}
        if task_cfg.get("loss", {}).get("id") == spec.loss_id:
            entry["loss_ref"] = spec.default_loss_ref
        eval_loss = task_cfg.get("eval", {}).get("loss")
        if isinstance(eval_loss, Mapping) and eval_loss.get("id") == spec.loss_id:
            entry["eval_loss_ref"] = spec.default_loss_ref
        tasks.append(entry)
    doc: dict[str, Any] = {"version": 1, "tasks": tasks}
    if batch_options:
        doc["batch"] = copy.deepcopy(dict(batch_options))
    return doc


def _prepare_single(
    spec: AppSpec,
    operation: str,
    *,
    config_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    weights_path: str | Path | None = None,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
) -> tuple[Request, ExtensionBindings | None]:
    phase = f"{spec.app_name}.{operation}"
    req_inputs = dict(inputs or {})
    ov = normalize_overrides(overrides, phase)
    if weights_path is not None:
        ov.setdefault("model", {})
        if isinstance(ov["model"], Mapping):
            ov["model"] = {**dict(ov["model"]), "weights_path": str(Path(weights_path).expanduser())}

    has_conflict = config_path is not None and config is not None
    if config_path is None and config is None:
        cfg_builder = spec.build_runtime_config or spec.build_config
        engine_cfg = cfg_builder(overrides=ov)
        req_cfg: dict[str, Any] = engine_cfg
        req_ov: dict[str, Any] = {}
        cfg_for_inspect: Mapping[str, Any] | None = engine_cfg
    else:
        if config_path is not None:
            req_inputs["config_path"] = str(Path(config_path).expanduser())
        req_cfg = copy.deepcopy(dict(config)) if config is not None else {}
        req_ov = ov
        cfg_for_inspect = None if has_conflict else _try_load_config_dict(config_path, config)

    use_opt, use_eval = _detect_loss_usage(cfg_for_inspect, req_ov, spec.loss_id)
    if spec.validate_merged_config is not None and cfg_for_inspect is not None:
        eff_op = req_inputs.get("target_operation") if operation == "check" else operation
        opt_b = _resolve_role_binding(
            None if extensions is None else extensions.opt_loss,
            req_inputs.get("loss_impl"),
            spec.loss_locator,
            allow_equal_spec=True,
        )
        eval_b = _resolve_role_binding(
            None if extensions is None else extensions.eval_loss,
            req_inputs.get("eval_loss_impl"),
            spec.loss_locator,
            allow_equal_spec=True,
        )
        merged_for_val = deep_merge(cfg_for_inspect, req_ov) if req_ov else cfg_for_inspect
        _validate_effective_losses(
            spec,
            merged_for_val,
            phase=phase,
            need_opt_loss=(eff_op != "score"),
            opt_binding=opt_b,
            eval_binding=eval_b,
        )
    merged_ext = _merge_single_ext(spec, extensions, req_inputs, bind_opt=use_opt, bind_eval=use_eval)
    req = Request(operation=operation, version=SCHEMA_VERSION, inputs=req_inputs, config=req_cfg, overrides=req_ov)
    return req, merged_ext


def _probe_batch_tasks(
    *,
    has_batch_spec: bool,
    has_any_spec: bool,
    req_inputs: Mapping[str, Any],
    req_cfg: Mapping[str, Any],
    ov: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    if has_batch_spec:
        try:
            from hallucination_lab.runtime.batch import normalize_batch_spec  # noqa: PLC0415

            norm_inputs = dict(req_inputs)
            if norm_inputs.get("output_dir") is None:
                norm_inputs["output_dir"] = str((Path.cwd() / "__app_batch_probe__").resolve())
            bspec = normalize_batch_spec(inputs=norm_inputs, config=req_cfg, overrides=ov, request_version=SCHEMA_VERSION)
            tasks = bspec.get("tasks")
            return [t for t in tasks if isinstance(t, Mapping)] if isinstance(tasks, list) else []
        except Exception:
            return []
    if not has_any_spec and req_inputs.get("output_dir") is not None:
        mpath = Path(req_inputs["output_dir"]).expanduser().resolve() / "batch_manifest.json"
        if mpath.is_file():
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
                if isinstance(manifest, Mapping) and isinstance(manifest.get("tasks"), list):
                    return [t for t in manifest["tasks"] if isinstance(t, Mapping)]
            except Exception:
                return []
    return []


def _merge_batch_task_ext(
    spec: AppSpec,
    tasks: Sequence[Mapping[str, Any]],
    *,
    request_overrides: Mapping[str, Any],
    inputs: Mapping[str, Any],
    extensions: ExtensionBindings | None,
    task_extensions: Mapping[str, ExtensionBindings] | None,
) -> dict[str, ExtensionBindings] | None:
    merged: dict[str, ExtensionBindings] = dict(task_extensions or {})
    if not tasks:
        return merged or None
    has_global_opt = (extensions is not None and extensions.opt_loss is not None) or inputs.get("loss_impl") is not None
    has_global_eval = (extensions is not None and extensions.eval_loss is not None) or inputs.get("eval_loss_impl") is not None
    cli_opt = _cli_binding_keys(inputs.get("loss_bindings"))
    cli_eval = _cli_binding_keys(inputs.get("eval_loss_bindings"))
    ref = ExtensionRef(spec.loss_locator)
    for t in tasks:
        tid = t.get("task_id")
        if not isinstance(tid, str) or not tid:
            continue
        t_refs = t.get("extension_refs") if isinstance(t.get("extension_refs"), Mapping) else {}
        t_cfg = _try_load_config_dict(t.get("config_path"), t.get("config"))
        t_ov_raw = t.get("overrides") if isinstance(t.get("overrides"), Mapping) else {}
        t_ov = deep_merge(dict(t_ov_raw), request_overrides) if request_overrides else dict(t_ov_raw)
        use_opt, use_eval = _detect_loss_usage(t_cfg, t_ov, spec.loss_id)
        if not use_opt and not use_eval:
            continue
        cur = merged.get(tid)
        need_opt = use_opt and t_refs.get("loss_ref") is None and not has_global_opt and (cur is None or cur.opt_loss is None) and tid not in cli_opt
        need_eval = use_eval and t_refs.get("eval_loss_ref") is None and not has_global_eval and (cur is None or cur.eval_loss is None) and tid not in cli_eval
        if need_opt or need_eval:
            merged[tid] = ExtensionBindings(
                opt_loss=ref if need_opt else (None if cur is None else cur.opt_loss),
                eval_loss=ref if need_eval else (None if cur is None else cur.eval_loss),
                optimizer=None if cur is None else cur.optimizer,
            )
    return merged or None


def _prepare_batch(
    spec: AppSpec,
    *,
    operation: str,
    batch_config_path: str | Path | None = None,
    batch_config: Mapping[str, Any] | None = None,
    config_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    seeds: Sequence[int] | str | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    weights_path: str | Path | None = None,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
) -> tuple[Request, ExtensionBindings | None, dict[str, ExtensionBindings] | None, dict[str, ExtensionBindings]]:
    phase = f"{spec.app_name}.batch"
    req_inputs = dict(inputs or {})
    norm: dict[str, Any] = {}
    for key, val in (("batch_config_path", batch_config_path), ("config_path", config_path), ("seeds", seeds)):
        in_val = req_inputs.pop(key, None)
        if val is not None and in_val is not None:
            raise usage_err(phase, key, f"Duplicate {key!r}: pass keyword arg or inputs[{key!r}], not both.")
        norm[key] = val if val is not None else in_val
    batch_config_path, config_path, seeds = norm["batch_config_path"], norm["config_path"], norm["seeds"]

    sources = [k for k, v in (("batch_config_path", batch_config_path), ("batch_config", batch_config), ("config_path", config_path), ("config", config)) if v is not None]
    if len(sources) > 1:
        raise usage_err(phase, sources[0], f"Specify at most one batch config source, got {', '.join(sources)}.")
    has_queue = batch_config_path is not None or batch_config is not None or (isinstance(config, Mapping) and "tasks" in config)
    if seeds is not None and has_queue:
        raise usage_err(phase, "seeds", "Cannot combine top-level seeds with a batch queue.")

    ov = normalize_overrides(overrides, phase)
    if weights_path is not None:
        ov.setdefault("model", {})
        if isinstance(ov["model"], Mapping):
            ov["model"] = {**dict(ov["model"]), "weights_path": str(Path(weights_path).expanduser())}

    merged_named = _merge_named_ext(spec, named_extensions, req_inputs)
    if not sources and seeds is not None:
        seed_list = _parse_seeds(seeds)
        if spec.build_runtime_config is not None:
            queue = build_default_batch_config(spec, seed_list, overrides=ov, _config_builder=spec.build_runtime_config)
        else:
            queue = spec.build_batch_config(seed_list, overrides=ov)
        named_alias = named_extensions.get(spec.default_loss_ref) if named_extensions is not None else None
        for attr, impl_key, bind_key, ref_key in (
            ("opt_loss", "loss_impl", "loss_bindings", "loss_ref"),
            ("eval_loss", "eval_loss_impl", "eval_loss_bindings", "eval_loss_ref"),
        ):
            has_global = (extensions is not None and getattr(extensions, attr) is not None) or req_inputs.get(impl_key) is not None
            has_named = (named_alias is not None and getattr(named_alias, attr) is not None) or spec.default_loss_ref in _cli_binding_keys(req_inputs.get(bind_key))
            if has_global and not has_named:
                for task in queue.get("tasks", ()):
                    if task.get(ref_key) == spec.default_loss_ref:
                        task.pop(ref_key, None)
        if spec.validate_merged_config is not None:
            cli_opt_map = _cli_binding_map(req_inputs.get("loss_bindings"))
            cli_eval_map = _cli_binding_map(req_inputs.get("eval_loss_bindings"))
            for t in queue.get("tasks", ()):
                t_cfg = t.get("config")
                if not isinstance(t_cfg, Mapping):
                    continue
                tid = str(t.get("task_id") or "")
                t_refs = {k: t[k] for k in ("loss_ref", "eval_loss_ref") if k in t}
                t_opt_b = _resolve_task_role_binding(
                    spec,
                    tid=tid,
                    t_refs=t_refs,
                    role="opt_loss",
                    ref_key="loss_ref",
                    impl_key="loss_impl",
                    cli_map=cli_opt_map,
                    raw_task_ext=task_extensions,
                    merged_named=merged_named,
                    raw_global_ext=extensions,
                    req_inputs=req_inputs,
                )
                t_eval_b = _resolve_task_role_binding(
                    spec,
                    tid=tid,
                    t_refs=t_refs,
                    role="eval_loss",
                    ref_key="eval_loss_ref",
                    impl_key="eval_loss_impl",
                    cli_map=cli_eval_map,
                    raw_task_ext=task_extensions,
                    merged_named=merged_named,
                    raw_global_ext=extensions,
                    req_inputs=req_inputs,
                )
                _validate_effective_losses(
                    spec,
                    t_cfg,
                    phase=phase,
                    need_opt_loss=True,
                    opt_binding=t_opt_b,
                    eval_binding=t_eval_b,
                )
        return Request(operation=operation, version=SCHEMA_VERSION, inputs=req_inputs, config=queue), extensions, (dict(task_extensions) if task_extensions else None), merged_named

    if batch_config_path is not None:
        req_inputs["batch_config_path"] = str(Path(batch_config_path).expanduser())
    if config_path is not None:
        req_inputs["config_path"] = str(Path(config_path).expanduser())
    if seeds is not None:
        req_inputs["seeds"] = seeds if isinstance(seeds, str) else list(seeds)
    req_cfg = copy.deepcopy(dict(batch_config)) if batch_config is not None else (copy.deepcopy(dict(config)) if config is not None else {})

    cfg_for_inspect = None if has_queue else (_try_load_config_dict(config_path, config) if (config_path or config) else None)
    use_opt, use_eval = _detect_loss_usage(cfg_for_inspect, ov, spec.loss_id) if cfg_for_inspect is not None else (False, False)
    merged_ext = _merge_single_ext(spec, extensions, req_inputs, bind_opt=use_opt, bind_eval=use_eval)
    probed = _probe_batch_tasks(
        has_batch_spec=has_queue,
        has_any_spec=(bool(sources) or seeds is not None),
        req_inputs=req_inputs,
        req_cfg=req_cfg,
        ov=ov,
    )
    merged_task_ext = _merge_batch_task_ext(
        spec, probed, request_overrides=ov, inputs=req_inputs, extensions=merged_ext, task_extensions=task_extensions
    )
    if spec.validate_merged_config is not None:
        cli_opt_map = _cli_binding_map(req_inputs.get("loss_bindings"))
        cli_eval_map = _cli_binding_map(req_inputs.get("eval_loss_bindings"))
        if cfg_for_inspect is not None:
            merged_for_val = deep_merge(cfg_for_inspect, ov) if ov else cfg_for_inspect
            seed_tids: list[str] | None = None
            if seeds is not None and (task_extensions or cli_opt_map or cli_eval_map):
                try:
                    seed_tids = [f"seed_{sd}" for sd in _parse_seeds(seeds)]
                except Exception:
                    seed_tids = None
            if seed_tids:
                for tid in seed_tids:
                    c_opt_b = _resolve_task_role_binding(
                        spec,
                        tid=tid,
                        t_refs={},
                        role="opt_loss",
                        ref_key="loss_ref",
                        impl_key="loss_impl",
                        cli_map=cli_opt_map,
                        raw_task_ext=task_extensions,
                        merged_named=merged_named,
                        raw_global_ext=extensions,
                        req_inputs=req_inputs,
                    )
                    c_eval_b = _resolve_task_role_binding(
                        spec,
                        tid=tid,
                        t_refs={},
                        role="eval_loss",
                        ref_key="eval_loss_ref",
                        impl_key="eval_loss_impl",
                        cli_map=cli_eval_map,
                        raw_task_ext=task_extensions,
                        merged_named=merged_named,
                        raw_global_ext=extensions,
                        req_inputs=req_inputs,
                    )
                    _validate_effective_losses(
                        spec,
                        merged_for_val,
                        phase=phase,
                        need_opt_loss=True,
                        opt_binding=c_opt_b,
                        eval_binding=c_eval_b,
                    )
            else:
                c_opt_b = _resolve_role_binding(
                    None if extensions is None else extensions.opt_loss,
                    req_inputs.get("loss_impl"),
                    spec.loss_locator,
                    allow_equal_spec=True,
                )
                c_eval_b = _resolve_role_binding(
                    None if extensions is None else extensions.eval_loss,
                    req_inputs.get("eval_loss_impl"),
                    spec.loss_locator,
                    allow_equal_spec=True,
                )
                _validate_effective_losses(
                    spec,
                    merged_for_val,
                    phase=phase,
                    need_opt_loss=True,
                    opt_binding=c_opt_b,
                    eval_binding=c_eval_b,
                )
        for t in probed:
            t_cfg = _try_load_config_dict(t.get("config_path"), t.get("config"))
            if t_cfg is None:
                continue
            t_ov_raw = t.get("overrides") if isinstance(t.get("overrides"), Mapping) else {}
            t_ov = deep_merge(dict(t_ov_raw), ov) if ov else dict(t_ov_raw)
            tid = str(t.get("task_id") or "")
            t_refs = t.get("extension_refs") if isinstance(t.get("extension_refs"), Mapping) else {}
            t_opt_b = _resolve_task_role_binding(
                spec,
                tid=tid,
                t_refs=t_refs,
                role="opt_loss",
                ref_key="loss_ref",
                impl_key="loss_impl",
                cli_map=cli_opt_map,
                raw_task_ext=task_extensions,
                merged_named=merged_named,
                raw_global_ext=extensions,
                req_inputs=req_inputs,
            )
            t_eval_b = _resolve_task_role_binding(
                spec,
                tid=tid,
                t_refs=t_refs,
                role="eval_loss",
                ref_key="eval_loss_ref",
                impl_key="eval_loss_impl",
                cli_map=cli_eval_map,
                raw_task_ext=task_extensions,
                merged_named=merged_named,
                raw_global_ext=extensions,
                req_inputs=req_inputs,
            )
            merged_t = deep_merge(t_cfg, t_ov) if t_ov else t_cfg
            _validate_effective_losses(
                spec,
                merged_t,
                phase=phase,
                need_opt_loss=True,
                opt_binding=t_opt_b,
                eval_binding=t_eval_b,
            )
    return Request(operation=operation, version=SCHEMA_VERSION, inputs=req_inputs, config=req_cfg, overrides=ov), merged_ext, merged_task_ext, merged_named


# === Unified Python API Facade ===


def app_check(
    spec: AppSpec,
    *,
    target_operation: str = "run",
    config_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    batch_config_path: str | Path | None = None,
    batch_config: Mapping[str, Any] | None = None,
    seeds: Sequence[int] | str | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    weights_path: str | Path | None = None,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    adapter: AF3AdapterProtocol | None = None,
) -> Receipt:
    req_inputs = dict(inputs or {})
    req_inputs["target_operation"] = target_operation
    if target_operation == "batch":
        req, m_ext, m_task, m_named = _prepare_batch(
            spec,
            operation="check",
            batch_config_path=batch_config_path,
            batch_config=batch_config,
            config_path=config_path,
            config=config,
            seeds=seeds,
            overrides=overrides,
            weights_path=weights_path,
            inputs=req_inputs,
            extensions=extensions,
            task_extensions=task_extensions,
            named_extensions=named_extensions,
        )
        return engine_api.check(req, extensions=m_ext, task_extensions=m_task, named_extensions=m_named, adapter=adapter)

    batch_args = [k for k, v in (("batch_config_path", batch_config_path), ("batch_config", batch_config), ("seeds", seeds)) if v is not None or req_inputs.get(k) is not None]
    if batch_args:
        raise usage_err(f"{spec.app_name}.check", batch_args[0], f"Batch option(s) {', '.join(batch_args)} require target_operation='batch'.")
    if target_operation == "resume":
        use_opt, use_eval = _detect_snapshot_loss(spec, run_dir=req_inputs.get("run_dir"), snapshot_ref=req_inputs.get("snapshot_ref"))
        m_ext = _merge_single_ext(spec, extensions, req_inputs, bind_opt=use_opt, bind_eval=use_eval)
        return engine_api.check(Request(operation="check", version=SCHEMA_VERSION, inputs=req_inputs), extensions=m_ext, adapter=adapter)
    if target_operation in ("status", "checkpoint", "stop", "export"):
        return engine_api.check(Request(operation="check", version=SCHEMA_VERSION, inputs=req_inputs), adapter=adapter)

    req, m_ext = _prepare_single(
        spec, "check", config_path=config_path, config=config, overrides=overrides, weights_path=weights_path, inputs=req_inputs, extensions=extensions
    )
    return engine_api.check(req, extensions=m_ext, adapter=adapter)


def app_score(
    spec: AppSpec,
    *,
    config_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    weights_path: str | Path | None = None,
    candidate_path: str | Path | None = None,
    var_seqs: Mapping[str, str] | None = None,
    wt: bool = False,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
    adapter: AF3AdapterProtocol | None = None,
) -> Receipt:
    req_inputs = dict(inputs or {})
    if candidate_path is not None:
        req_inputs["candidate_path"] = str(Path(candidate_path).expanduser())
    if var_seqs is not None:
        req_inputs["candidate"] = {"var_seqs": dict(var_seqs)}
    req, m_ext = _prepare_single(
        spec, "score", config_path=config_path, config=config, overrides=overrides, weights_path=weights_path, inputs=req_inputs, extensions=extensions
    )
    if wt:
        if "candidate_path" in req.inputs or "candidate" in req.inputs:
            raise usage_err(f"{spec.app_name}.score", "wt", "Cannot combine wt=True with explicit candidate_path or var_seqs.")
        if not (config_path is not None and config is not None):
            resolved = resolve_config(
                config_path=req.inputs.get("config_path"),
                config=req.config if req.inputs.get("config_path") is None else None,
                overrides=req.overrides,
                base_dir=req.inputs.get("base_dir"),
                operation="score",
                request_version=req.version,
            )
            use_opt, use_eval = _detect_loss_usage(resolved.effective, {}, spec.loss_id)
            m_ext = _merge_single_ext(spec, extensions, req.inputs, bind_opt=use_opt, bind_eval=use_eval)
            new_inputs = dict(req.inputs)
            new_inputs["candidate"] = {"var_seqs": derive_wt_var_seqs(resolved.effective, phase=f"{spec.app_name}.score")}
            req = Request(operation="score", version=SCHEMA_VERSION, inputs=new_inputs, config=req.config, overrides=req.overrides)
    return engine_api.score(req, extensions=m_ext, adapter=adapter)


def app_run(
    spec: AppSpec,
    *,
    output_dir: str | Path,
    config_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    weights_path: str | Path | None = None,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
) -> Receipt:
    req_inputs = dict(inputs or {})
    req_inputs["output_dir"] = str(Path(output_dir).expanduser())
    req, m_ext = _prepare_single(
        spec, "run", config_path=config_path, config=config, overrides=overrides, weights_path=weights_path, inputs=req_inputs, extensions=extensions
    )
    return engine_api.run(req, extensions=m_ext, adapter=adapter, on_run_started=on_run_started)


def app_batch(
    spec: AppSpec,
    *,
    output_dir: str | Path,
    batch_config_path: str | Path | None = None,
    batch_config: Mapping[str, Any] | None = None,
    config_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    seeds: Sequence[int] | str | None = None,
    resume_mode: str | None = None,
    continue_on_error: bool | None = None,
    retry_failed: bool | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    weights_path: str | Path | None = None,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_task_event: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> Receipt:
    req_inputs = dict(inputs or {})
    req_inputs["output_dir"] = str(Path(output_dir).expanduser())
    if resume_mode is not None:
        req_inputs["resume_mode"] = resume_mode
    if continue_on_error is not None:
        req_inputs["continue_on_error"] = continue_on_error
    if retry_failed is not None:
        req_inputs["retry_failed"] = retry_failed
    req, m_ext, m_task, m_named = _prepare_batch(
        spec,
        operation="batch",
        batch_config_path=batch_config_path,
        batch_config=batch_config,
        config_path=config_path,
        config=config,
        seeds=seeds,
        overrides=overrides,
        weights_path=weights_path,
        inputs=req_inputs,
        extensions=extensions,
        task_extensions=task_extensions,
        named_extensions=named_extensions,
    )
    return engine_api.batch(req, extensions=m_ext, task_extensions=m_task, named_extensions=m_named, adapter=adapter, on_task_event=on_task_event)


def app_resume(
    spec: AppSpec,
    *,
    output_dir: str | Path,
    run_dir: str | Path | None = None,
    snapshot_ref: str | Path | None = None,
    snapshot_id: str | None = None,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
) -> Receipt:
    req_inputs = dict(inputs or {})
    req_inputs["output_dir"] = str(Path(output_dir).expanduser())
    if run_dir is not None:
        req_inputs["run_dir"] = str(Path(run_dir).expanduser())
    if snapshot_ref is not None:
        req_inputs["snapshot_ref"] = str(Path(snapshot_ref).expanduser())
    if snapshot_id is not None:
        req_inputs["snapshot_id"] = snapshot_id
    use_opt, use_eval = _detect_snapshot_loss(spec, run_dir=req_inputs.get("run_dir"), snapshot_ref=req_inputs.get("snapshot_ref"))
    m_ext = _merge_single_ext(spec, extensions, req_inputs, bind_opt=use_opt, bind_eval=use_eval)
    return engine_api.resume(Request(operation="resume", version=SCHEMA_VERSION, inputs=req_inputs), extensions=m_ext, adapter=adapter, on_run_started=on_run_started)


def app_status(*, run_dir: str | Path) -> Receipt:
    return engine_api.status(Request(operation="status", version=SCHEMA_VERSION, inputs={"run_dir": str(Path(run_dir).expanduser())}))


def app_checkpoint(*, run_dir: str | Path) -> Receipt:
    return engine_api.checkpoint(Request(operation="checkpoint", version=SCHEMA_VERSION, inputs={"run_dir": str(Path(run_dir).expanduser())}))


def app_stop(*, run_dir: str | Path) -> Receipt:
    return engine_api.stop(Request(operation="stop", version=SCHEMA_VERSION, inputs={"run_dir": str(Path(run_dir).expanduser())}))


def app_export(*, run_dir: str | Path, output_dir: str | Path, format: str = "json") -> Receipt:
    return engine_api.export(
        Request(
            operation="export",
            version=SCHEMA_VERSION,
            inputs={"run_dir": str(Path(run_dir).expanduser()), "output_dir": str(Path(output_dir).expanduser()), "format": format},
        )
    )


# === Unified CLI Parser & Dispatcher ===


class _CliUsageError(Exception):
    def __init__(self, message: str, field: str = "cli") -> None:
        super().__init__(message)
        self.message = message
        self.field = field


class _SafeParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise _CliUsageError(message)

    def exit(self, status: int = 0, message: str | None = None) -> None:  # type: ignore[override]
        if status == 0:
            raise SystemExit(0)
        raise _CliUsageError(message or "Invalid CLI arguments.")


def _parse_kv_bindings(items: Sequence[str] | None, flag: str) -> dict[str, str] | None:
    if not items:
        return None
    out: dict[str, str] = {}
    for raw in items:
        if "=" not in raw:
            raise _CliUsageError(f"{flag} expects NAME=MODULE:ATTR, got {raw!r}.", field=flag)
        k, v = raw.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not v:
            raise _CliUsageError(f"{flag} expects non-empty NAME=MODULE:ATTR, got {raw!r}.", field=flag)
        out[k] = v
    return out


def _parse_var_seqs(items: Sequence[str] | None) -> dict[str, str] | None:
    if not items:
        return None
    out: dict[str, str] = {}
    for raw in items:
        if "=" not in raw:
            raise _CliUsageError(f"--var-seq expects VAR_ID=SEQUENCE, got {raw!r}.", field="inputs.candidate")
        k, v = raw.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _add_compute_flags(p: argparse.ArgumentParser, *, include_optimizer: bool = True) -> None:
    p.add_argument("--config", default=None, help="Standard Hallucination Lab v1 TOML config.")
    p.add_argument("--weights", default=None, help="Path to official AF3 weights (overrides model.weights_path).")
    p.add_argument("--set", dest="overrides", action="append", default=None, help="Override config key (KEY=TOML_VALUE), repeatable.")
    p.add_argument("--precision", default=None, help="Precision tier override (native|balanced|fast).")
    p.add_argument("--implementation", default=None, help="Backend implementation (native|balanced_jax|balanced_cuda|fast).")
    p.add_argument("--execution-mode", default=None, help="Execution mode (auto|speed|memory).")
    p.add_argument("--cuda-grad-precision", default=None, help="CUDA backward precision (bf16|tf32|fp32).")
    p.add_argument("--loss-impl", default=None, help="Custom opt loss locator (pkg.mod:factory).")
    p.add_argument("--eval-loss-impl", default=None, help="Custom eval loss locator (pkg.mod:factory).")
    if include_optimizer:
        p.add_argument("--optimizer-impl", default=None, help="Custom optimizer locator (pkg.mod:factory).")


def _build_app_parser(spec: AppSpec) -> _SafeParser:
    root = _SafeParser(prog=spec.prog, description=spec.description, add_help=True)
    root.add_argument("-V", "--version", action="store_true", help="Print version and exit.")
    sub = root.add_subparsers(dest="command")

    p_show = sub.add_parser("show-config", help="Print compiled standard Hallucination Lab v1 JSON config.")
    p_show.add_argument("--weights", default=None)
    p_show.add_argument("--set", dest="overrides", action="append", default=None)
    p_show.add_argument("--output", default=None)

    p_chk = sub.add_parser("check", help="Validate a request without executing optimization.")
    p_chk.add_argument("--operation", dest="target_operation", default="run", choices=VALID_OPERATIONS)
    _add_compute_flags(p_chk)
    for flag in ("--batch-config", "--seeds", "--resume-mode", "--continue-on-error", "--retry-failed", "--output", "--run-dir", "--snapshot", "--snapshot-id", "--candidate", "--format"):
        p_chk.add_argument(flag, default=None)
    for flag in ("--var-seq", "--bind-loss", "--bind-eval-loss", "--bind-optimizer"):
        p_chk.add_argument(flag, action="append", default=None)

    p_sc = sub.add_parser("score", help="Score a discrete candidate sequence (or wild-type with --wt).")
    _add_compute_flags(p_sc, include_optimizer=False)
    p_sc.add_argument("--candidate", default=None)
    p_sc.add_argument("--var-seq", action="append", default=None)
    p_sc.add_argument("--wt", action="store_true")

    p_run = sub.add_parser("run", help="Run persistent optimization.")
    _add_compute_flags(p_run)
    p_run.add_argument("--output", required=True)

    p_bat = sub.add_parser("batch", help="Run or resume a multi-seed or multi-task batch.")
    _add_compute_flags(p_bat)
    p_bat.add_argument("--batch-config", default=None)
    p_bat.add_argument("--seeds", default=None)
    p_bat.add_argument("--output", required=True)
    p_bat.add_argument("--resume-mode", default=None)
    p_bat.add_argument("--continue-on-error", default=None)
    p_bat.add_argument("--retry-failed", default=None)
    for flag in ("--bind-loss", "--bind-eval-loss", "--bind-optimizer"):
        p_bat.add_argument(flag, action="append", default=None)

    p_res = sub.add_parser("resume", help="Resume a run from a confirmed snapshot.")
    p_res.add_argument("--run-dir", default=None)
    p_res.add_argument("--snapshot", default=None)
    p_res.add_argument("--snapshot-id", default=None)
    p_res.add_argument("--output", required=True)
    p_res.add_argument("--loss-impl", default=None)
    p_res.add_argument("--eval-loss-impl", default=None)
    p_res.add_argument("--optimizer-impl", default=None)

    for op_name in ("status", "checkpoint", "stop"):
        p_op = sub.add_parser(op_name, help=f"Execute engine {op_name!r} on a run directory.")
        p_op.add_argument("--run-dir", required=True)

    p_exp = sub.add_parser("export", help="Export final/best results from a run directory.")
    p_exp.add_argument("--run-dir", required=True)
    p_exp.add_argument("--output", required=True)
    p_exp.add_argument("--format", default="json")
    return root


def _collect_inputs(ns: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for attr, key in (
        ("precision", "precision_tier"), ("implementation", "implementation"),
        ("execution_mode", "execution_mode"), ("cuda_grad_precision", "cuda_grad_precision"),
        ("loss_impl", "loss_impl"), ("eval_loss_impl", "eval_loss_impl"),
        ("optimizer_impl", "optimizer_impl"), ("output", "output_dir"),
        ("run_dir", "run_dir"), ("snapshot", "snapshot_ref"), ("snapshot_id", "snapshot_id"),
        ("candidate", "candidate_path"), ("format", "format"),
        ("resume_mode", "resume_mode"), ("continue_on_error", "continue_on_error"),
        ("retry_failed", "retry_failed"),
    ):
        val = getattr(ns, attr, None)
        if val is not None:
            out[key] = val
    for attr, key, flag in (
        ("bind_loss", "loss_bindings", "--bind-loss"),
        ("bind_eval_loss", "eval_loss_bindings", "--bind-eval-loss"),
        ("bind_optimizer", "optimizer_bindings", "--bind-optimizer"),
    ):
        parsed = _parse_kv_bindings(getattr(ns, attr, None), flag)
        if parsed:
            out[key] = parsed
    var_seqs = _parse_var_seqs(getattr(ns, "var_seq", None))
    if var_seqs:
        out["candidate"] = {"var_seqs": var_seqs}
    return out


def _write_json(stream: TextIO, obj: Mapping[str, Any]) -> None:
    stream.write(json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n")
    stream.flush()


def _failed_receipt(operation: str, diag: Diagnostic, *, run_id: str | None = None) -> Receipt:
    return Receipt(
        version=SCHEMA_VERSION,
        operation=operation,
        request_id=f"req_{uuid.uuid4().hex[:16]}",
        run_id=run_id,
        request_status=RequestStatus.FAILED,
        run_status=None,
        payload=None,
        error=diag,
    )


def run_app_cli(
    spec: AppSpec,
    argv: Sequence[str] | None = None,
    *,
    adapter: AF3AdapterProtocol | None = None,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    op_hint = raw_argv[0] if raw_argv and raw_argv[0] in APP_COMMANDS else "cli"

    parser = _build_app_parser(spec)
    if raw_argv in (["-h"], ["--help"]):
        parser.print_help(err_stream)
        err_stream.flush()
        return 0
    if raw_argv in (["-V"], ["--version"]):
        err_stream.write(f"{spec.prog} {hallucination_lab.__version__}\n")
        err_stream.flush()
        return 0
    if len(raw_argv) == 2 and raw_argv[0] in APP_COMMANDS and raw_argv[1] in ("-h", "--help"):
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                action.choices[raw_argv[0]].print_help(err_stream)
                err_stream.flush()
                return 0

    try:
        ns = parser.parse_args(raw_argv)
        if getattr(ns, "version", False):
            err_stream.write(f"{spec.prog} {hallucination_lab.__version__}\n")
            err_stream.flush()
            return 0
        cmd = ns.command
        if not cmd:
            raise _CliUsageError(f"Missing subcommand; expected one of {', '.join(APP_COMMANDS)}.")
        if cmd == "show-config":
            cfg = spec.build_config(weights_path=ns.weights, overrides=ns.overrides)
            if ns.output:
                out_p = Path(ns.output).expanduser()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                _write_json(out_stream, {"status": "ok", "output_path": str(out_p.resolve())})
            else:
                _write_json(out_stream, cfg)
            return 0

        eng_inputs = _collect_inputs(ns)
        if cmd == "check":
            receipt = app_check(
                spec,
                target_operation=ns.target_operation,
                config_path=ns.config,
                batch_config_path=ns.batch_config,
                seeds=ns.seeds,
                overrides=ns.overrides,
                weights_path=ns.weights,
                inputs=eng_inputs,
                extensions=extensions,
                task_extensions=task_extensions,
                named_extensions=named_extensions,
                adapter=adapter,
            )
        elif cmd == "score":
            var_seqs = eng_inputs.pop("candidate", {}).get("var_seqs") if "candidate" in eng_inputs else None
            receipt = app_score(
                spec,
                config_path=ns.config,
                overrides=ns.overrides,
                weights_path=ns.weights,
                candidate_path=eng_inputs.pop("candidate_path", None),
                var_seqs=var_seqs,
                wt=bool(ns.wt),
                inputs=eng_inputs,
                extensions=extensions,
                adapter=adapter,
            )
        elif cmd == "run":
            receipt = app_run(
                spec,
                output_dir=eng_inputs.pop("output_dir"),
                config_path=ns.config,
                overrides=ns.overrides,
                weights_path=ns.weights,
                inputs=eng_inputs,
                extensions=extensions,
                adapter=adapter,
                on_run_started=on_run_started,
            )
        elif cmd == "batch":
            receipt = app_batch(
                spec,
                output_dir=eng_inputs.pop("output_dir"),
                batch_config_path=ns.batch_config,
                config_path=ns.config,
                seeds=ns.seeds,
                resume_mode=eng_inputs.pop("resume_mode", None),
                continue_on_error=eng_inputs.pop("continue_on_error", None),
                retry_failed=eng_inputs.pop("retry_failed", None),
                overrides=ns.overrides,
                weights_path=ns.weights,
                inputs=eng_inputs,
                extensions=extensions,
                task_extensions=task_extensions,
                named_extensions=named_extensions,
                adapter=adapter,
            )
        elif cmd == "resume":
            receipt = app_resume(
                spec,
                output_dir=eng_inputs.pop("output_dir"),
                run_dir=eng_inputs.pop("run_dir", None),
                snapshot_ref=eng_inputs.pop("snapshot_ref", None),
                snapshot_id=eng_inputs.pop("snapshot_id", None),
                inputs=eng_inputs,
                extensions=extensions,
                adapter=adapter,
                on_run_started=on_run_started,
            )
        elif cmd == "status":
            receipt = app_status(run_dir=ns.run_dir)
        elif cmd == "checkpoint":
            receipt = app_checkpoint(run_dir=ns.run_dir)
        elif cmd == "stop":
            receipt = app_stop(run_dir=ns.run_dir)
        elif cmd == "export":
            receipt = app_export(run_dir=ns.run_dir, output_dir=ns.output, format=ns.format)
        else:
            raise _CliUsageError(f"Unsupported command {cmd!r}.")

        _write_json(out_stream, receipt_to_dict(receipt))
        return 0
    except _CliUsageError as exc:
        diag = Diagnostic(
            code=ErrorCode.USAGE,
            phase=f"{spec.app_name}.cli.usage",
            field=exc.field,
            impact=f"Invalid {spec.prog} CLI invocation rejected before execution.",
            message=exc.message,
        )
        _write_json(err_stream, receipt_to_dict(_failed_receipt(op_hint, diag)))
        return ERROR_EXIT_CODES[ErrorCode.USAGE]
    except HallucinationLabError as exc:
        diag = exc.diagnostic
        rec = exc.receipt if exc.receipt is not None else _failed_receipt(op_hint, diag, run_id=diag.related_ids.get("run_id"))
        _write_json(err_stream, receipt_to_dict(rec))
        return ERROR_EXIT_CODES[diag.code]
    except Exception as exc:
        diag = Diagnostic(
            code=ErrorCode.INTERNAL,
            phase=f"{spec.app_name}.cli.internal",
            field=None,
            impact=f"Unexpected internal error during {spec.prog} CLI execution.",
            message=f"Unexpected internal failure: {type(exc).__name__}.",
        )
        _write_json(err_stream, receipt_to_dict(_failed_receipt(op_hint, diag)))
        return ERROR_EXIT_CODES[ErrorCode.INTERNAL]
