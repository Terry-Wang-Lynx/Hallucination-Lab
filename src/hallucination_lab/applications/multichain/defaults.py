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

from hallucination_lab.applications._common import (
    AF3_CANONICAL_AA,
    UNSET,
    apply_overrides_safely,
    build_colabdesign_40_40_20_schedule,
    build_wt_noisy_init_vars,
    cfg_err,
    deep_merge,
    default_adam_optimizer,
    normalize_overrides,
    pos_int,
    resolve_state_id,
    unique_pos_ints,
    validate_aa_sequence,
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
_GROUP_ONLY_KEYS: Final[frozenset[str]] = frozenset({
    "group_id",
    "var_id",
    "chain_id",
    "chain_ids",
    "copies",
    "fixed",
    "editable_residues_1based",
})
_COPY_FORBIDDEN_KEYS: Final[frozenset[str]] = frozenset({
    "group_id",
    "var_id",
    "chain_ids",
    "copies",
    "fixed",
    "editable_residues_1based",
})


def load_preset_data(preset_id: str = DEFAULT_PRESET_ID) -> tuple[dict[str, Any], str]:
    if preset_id not in AVAILABLE_PRESETS:
        raise cfg_err(_PHASE, "preset", f"Unknown multichain preset {preset_id!r}; expected one of {AVAILABLE_PRESETS}.")
    raw = resources.files("hallucination_lab.applications.multichain.data").joinpath(f"{preset_id}.json").read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def get_preset_digest(preset_id: str = DEFAULT_PRESET_ID) -> str:
    return load_preset_data(preset_id)[1]


def _normalize_path_fields(doc: dict[str, Any]) -> None:
    for path_k in ("unpaired_msa_path", "paired_msa_path"):
        if path_k in doc and isinstance(doc[path_k], Path):
            doc[path_k] = str(doc[path_k].expanduser())
    if isinstance(doc.get("templates"), Sequence) and not isinstance(doc["templates"], (str, bytes)):
        norm_tpls: list[Any] = []
        for tpl in doc["templates"]:
            if isinstance(tpl, Mapping):
                td = copy.deepcopy(dict(tpl))
                if isinstance(td.get("mmcif_path"), Path):
                    td["mmcif_path"] = str(td["mmcif_path"].expanduser())
                norm_tpls.append(td)
            else:
                norm_tpls.append(copy.deepcopy(tpl))
        doc["templates"] = norm_tpls
    if isinstance(doc.get("fixed_residues"), Mapping):
        norm_fr: dict[Any, Any] = {}
        for k, v in doc["fixed_residues"].items():
            nk = str(k) if (isinstance(k, int) and not isinstance(k, bool)) else k
            if nk in norm_fr:
                raise cfg_err(_PHASE, "fixed_residues", f"Duplicate residue index {nk!r} in fixed_residues.")
            norm_fr[nk] = v
        doc["fixed_residues"] = norm_fr


def _parse_nonneg_int_key(raw_key: Any) -> int | None:
    if isinstance(raw_key, bool):
        return None
    if isinstance(raw_key, int):
        return raw_key if raw_key >= 0 else None
    if isinstance(raw_key, str) and raw_key.isascii() and raw_key.isdigit():
        return int(raw_key)
    return None


def _extract_effective_fixed_residues(
    chain_doc: Mapping[str, Any],
    *,
    eff_seq: str | None,
    eff_len: int,
    non_edit_positions: Sequence[int],
    field: str,
) -> dict[int, Any] | None:
    """Return {0-based pos: effective fixed letter or None} on non-editable positions.

    Returns None only when ``fixed_residues`` is non-mapping (malformed type left to core
    validation) so cross-copy checks never mask core type errors.
    """
    raw_fr = chain_doc.get("fixed_residues")
    explicit_fr: dict[int, Any] = {}
    if raw_fr is not None:
        if not isinstance(raw_fr, Mapping):
            return None
        for k, v in raw_fr.items():
            pos = _parse_nonneg_int_key(k)
            if pos is None:
                continue
            if pos in explicit_fr:
                raise cfg_err(_PHASE, field, f"Duplicate residue index {pos} in {field}.")
            if 0 <= pos < eff_len:
                explicit_fr[pos] = v

    out: dict[int, Any] = {}
    for pos in non_edit_positions:
        if pos in explicit_fr:
            out[pos] = explicit_fr[pos]
        elif eff_seq is not None:
            out[pos] = eff_seq[pos]
        else:
            out[pos] = None
    return out


def _expand_chain_groups(
    raw_groups: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int], list[dict[str, Any]], dict[str, str]]:
    """Expand sequence groups into physical protein chains, design_vars, design_bindings, and WT var seqs."""
    if not isinstance(raw_groups, Sequence) or isinstance(raw_groups, (str, bytes)) or not raw_groups:
        raise cfg_err(_PHASE, "chain_groups", "chain_groups must be a non-empty list of sequence-group mappings.")

    chains: list[dict[str, Any]] = []
    design_vars: dict[str, int] = {}
    bindings: list[dict[str, Any]] = []
    wt_seqs_by_var: dict[str, str] = {}
    seen_chain_ids: set[str] = set()
    seen_var_ids: set[str] = set()

    for g_idx, raw_group in enumerate(raw_groups):
        g_field = f"chain_groups[{g_idx}]"
        if not isinstance(raw_group, Mapping):
            raise cfg_err(_PHASE, g_field, f"{g_field} must be a mapping.")
        gdoc = copy.deepcopy(dict(raw_group))

        if "kind" in gdoc and gdoc["kind"] != "protein":
            raise cfg_err(_PHASE, f"{g_field}.kind", f"{g_field}.kind must be 'protein', got {gdoc['kind']!r}.")

        raw_fixed = gdoc.get("fixed", False)
        if not isinstance(raw_fixed, bool):
            raise cfg_err(_PHASE, f"{g_field}.fixed", f"{g_field}.fixed must be a boolean, got {raw_fixed!r}.")
        is_fixed = raw_fixed

        has_cid = gdoc.get("chain_id") is not None
        has_cids = gdoc.get("chain_ids") is not None
        has_copies = gdoc.get("copies") is not None
        if int(has_cid) + int(has_cids) + int(has_copies) != 1:
            raise cfg_err(
                _PHASE,
                g_field,
                f"{g_field} must specify exactly one of chain_id, chain_ids, or copies.",
            )

        copy_entries: list[tuple[dict[str, Any], int]] = []
        if has_cid:
            raw_cid = gdoc["chain_id"]
            if not isinstance(raw_cid, str) or not raw_cid.strip():
                raise cfg_err(_PHASE, f"{g_field}.chain_id", f"{g_field}.chain_id must be a non-empty string.")
            copy_entries.append(({"chain_id": raw_cid.strip()}, 1))
        elif has_cids:
            raw_cids = gdoc["chain_ids"]
            if not isinstance(raw_cids, Sequence) or isinstance(raw_cids, (str, bytes)) or not raw_cids:
                raise cfg_err(_PHASE, f"{g_field}.chain_ids", f"{g_field}.chain_ids must be a non-empty list of chain IDs.")
            if len(raw_cids) > 1 and "copy_index" in gdoc and gdoc["copy_index"] is not None:
                raise cfg_err(
                    _PHASE,
                    f"{g_field}.copy_index",
                    f"Cannot set a single group-level copy_index for multiple chain_ids in {g_field}; use copies for explicit per-copy copy_index.",
                )
            for c_idx, rc in enumerate(raw_cids):
                if not isinstance(rc, str) or not rc.strip():
                    raise cfg_err(_PHASE, f"{g_field}.chain_ids[{c_idx}]", f"{g_field}.chain_ids[{c_idx}] must be a non-empty string.")
                copy_entries.append(({"chain_id": rc.strip()}, c_idx + 1))
        else:
            raw_copies = gdoc["copies"]
            if not isinstance(raw_copies, Sequence) or isinstance(raw_copies, (str, bytes)) or not raw_copies:
                raise cfg_err(_PHASE, f"{g_field}.copies", f"{g_field}.copies must be a non-empty list of copy mappings.")
            if len(raw_copies) > 1 and "copy_index" in gdoc and gdoc["copy_index"] is not None:
                raise cfg_err(
                    _PHASE,
                    f"{g_field}.copy_index",
                    f"Cannot set a single group-level copy_index alongside multiple entries in {g_field}.copies.",
                )
            for c_idx, raw_c in enumerate(raw_copies):
                c_field = f"{g_field}.copies[{c_idx}]"
                if not isinstance(raw_c, Mapping):
                    raise cfg_err(_PHASE, c_field, f"{c_field} must be a mapping.")
                cdoc = copy.deepcopy(dict(raw_c))
                if "kind" in cdoc and cdoc["kind"] != "protein":
                    raise cfg_err(_PHASE, f"{c_field}.kind", f"{c_field}.kind must be 'protein', got {cdoc['kind']!r}.")
                for bad_k in sorted(_COPY_FORBIDDEN_KEYS & set(cdoc.keys())):
                    raise cfg_err(
                        _PHASE,
                        f"{c_field}.{bad_k}",
                        f"{bad_k!r} must be defined once on the sequence group {g_field}, not on individual copies.",
                    )
                raw_cid = cdoc.get("chain_id")
                if not isinstance(raw_cid, str) or not raw_cid.strip():
                    raise cfg_err(_PHASE, f"{c_field}.chain_id", f"{c_field} requires non-empty chain_id.")
                cdoc["chain_id"] = raw_cid.strip()
                copy_entries.append((cdoc, c_idx + 1))

        # Validate starting sequence / length once at sequence-group level
        raw_seq = gdoc.get("sequence")
        raw_len = gdoc.get("length")
        if raw_seq is not None:
            eff_seq: str | None = validate_aa_sequence(raw_seq, f"{g_field}.sequence", _PHASE)
            eff_len = len(eff_seq)
        else:
            if is_fixed:
                raise cfg_err(_PHASE, f"{g_field}.sequence", f"Fixed chain group {g_field} requires sequence.")
            if raw_len is None:
                raise cfg_err(_PHASE, g_field, f"Chain group {g_field} requires either sequence or length.")
            eff_seq = None
            eff_len = pos_int(raw_len, f"{g_field}.length", _PHASE)

        # Ensure individual copies do not declare conflicting sequence or length
        for c_idx, (cdoc, _) in enumerate(copy_entries):
            c_field = f"{g_field}.copies[{c_idx}]"
            if "sequence" in cdoc and cdoc["sequence"] is not None:
                c_seq = validate_aa_sequence(cdoc["sequence"], f"{c_field}.sequence", _PHASE)
                if eff_seq is None or c_seq != eff_seq:
                    raise cfg_err(
                        _PHASE,
                        f"{c_field}.sequence",
                        f"All copies in {g_field} must share the same group starting sequence.",
                    )
            if "length" in cdoc and cdoc["length"] is not None:
                if eff_seq is None and cdoc["length"] != eff_len:
                    raise cfg_err(
                        _PHASE,
                        f"{c_field}.length",
                        f"All copies in {g_field} must share the same length ({eff_len}).",
                    )

        # Resolve editability and shared design variable for this sequence group
        raw_edit = gdoc.get("editable_residues_1based")
        if is_fixed:
            if raw_edit is not None:
                raise cfg_err(
                    _PHASE,
                    f"{g_field}.editable_residues_1based",
                    f"Fixed chain group {g_field} cannot specify editable_residues_1based.",
                )
            if gdoc.get("var_id") is not None:
                raise cfg_err(_PHASE, f"{g_field}.var_id", f"Fixed chain group {g_field} must not define var_id.")
            eff_edit: list[int] = []
            eff_var_id: str | None = None
        else:
            if raw_edit is not None:
                has_fixed_res = gdoc.get("fixed_residues") is not None or any(
                    c.get("fixed_residues") is not None for c, _ in copy_entries
                )
                if eff_seq is None and not has_fixed_res:
                    raise cfg_err(
                        _PHASE,
                        f"{g_field}.editable_residues_1based",
                        f"{g_field}.editable_residues_1based requires a group sequence (or fixed_residues).",
                    )
                eff_edit = sorted(unique_pos_ints(raw_edit, f"{g_field}.editable_residues_1based", _PHASE))
                if max(eff_edit) > eff_len:
                    raise cfg_err(
                        _PHASE,
                        f"{g_field}.editable_residues_1based",
                        f"Editable residue {max(eff_edit)} exceeds chain length {eff_len} in {g_field}.",
                    )
            else:
                eff_edit = list(range(1, eff_len + 1))

            raw_vid = (
                gdoc.get("var_id")
                or gdoc.get("group_id")
                or gdoc.get("business_entity_id")
                or f"group_{g_idx + 1}"
            )
            if not isinstance(raw_vid, str) or not raw_vid.strip():
                raise cfg_err(_PHASE, f"{g_field}.var_id", f"{g_field}.var_id must be a non-empty string.")
            eff_var_id = raw_vid.strip()
            if eff_var_id in seen_var_ids:
                raise cfg_err(_PHASE, f"{g_field}.var_id", f"Duplicate design var_id {eff_var_id!r} across chain_groups.")
            seen_var_ids.add(eff_var_id)
            design_vars[eff_var_id] = len(eff_edit)
            if eff_seq is not None:
                wt_seqs_by_var[eff_var_id] = "".join(eff_seq[r - 1] for r in eff_edit)

        raw_beid = gdoc.get("business_entity_id") or gdoc.get("group_id") or eff_var_id or copy_entries[0][0]["chain_id"]
        if not isinstance(raw_beid, str) or not raw_beid.strip():
            raise cfg_err(_PHASE, f"{g_field}.business_entity_id", f"{g_field}.business_entity_id must be a non-empty string.")
        default_beid = raw_beid.strip()

        group_core_fields = {k: copy.deepcopy(v) for k, v in gdoc.items() if k not in _GROUP_ONLY_KEYS}
        edit_set_0based = {r - 1 for r in eff_edit}
        non_edit_positions = [pos for pos in range(eff_len) if pos not in edit_set_0based]
        ref_copy_cid: str | None = None
        ref_copy_fixed: dict[int, Any] | None = None

        for copy_pos, (cdoc, default_copy_idx) in enumerate(copy_entries):
            cid = str(cdoc["chain_id"])
            if cid in seen_chain_ids:
                raise cfg_err(_PHASE, f"{g_field}.chain_id", f"Duplicate physical chain_id {cid!r} across chain_groups.")
            seen_chain_ids.add(cid)

            chain_doc = copy.deepcopy(group_core_fields)
            for msa_k, path_k in (("unpaired_msa", "unpaired_msa_path"), ("paired_msa", "paired_msa_path")):
                if path_k in cdoc and msa_k not in cdoc:
                    chain_doc.pop(msa_k, None)
                elif msa_k in cdoc and path_k not in cdoc:
                    chain_doc.pop(path_k, None)
            chain_doc.update(copy.deepcopy(cdoc))
            chain_doc["kind"] = "protein"
            chain_doc["chain_id"] = cid
            if chain_doc.get("business_entity_id") is None:
                chain_doc["business_entity_id"] = default_beid
            if "copy_index" not in chain_doc:
                chain_doc["copy_index"] = default_copy_idx

            if eff_seq is not None:
                chain_doc["sequence"] = eff_seq
            else:
                chain_doc["length"] = eff_len

            _normalize_path_fields(chain_doc)

            if non_edit_positions and len(copy_entries) > 1:
                fr_field = f"{g_field}.copies[{copy_pos}].fixed_residues" if has_copies else f"{g_field}.fixed_residues"
                eff_fixed = _extract_effective_fixed_residues(
                    chain_doc,
                    eff_seq=eff_seq,
                    eff_len=eff_len,
                    non_edit_positions=non_edit_positions,
                    field=fr_field,
                )
                if eff_fixed is not None:
                    if ref_copy_fixed is None:
                        ref_copy_cid = cid
                        ref_copy_fixed = eff_fixed
                    else:
                        for pos in non_edit_positions:
                            if eff_fixed[pos] != ref_copy_fixed[pos]:
                                raise cfg_err(
                                    _PHASE,
                                    fr_field,
                                    f"Copies {ref_copy_cid!r} and {cid!r} in sequence group {g_field} have "
                                    f"conflicting effective fixed residue at 0-based position {pos}: "
                                    f"{ref_copy_fixed[pos]!r} vs {eff_fixed[pos]!r}; all copies in a sequence "
                                    f"group must share identical fixed residues.",
                                )

            if "unpaired_msa" not in chain_doc and chain_doc.get("unpaired_msa_path") is None:
                chain_doc["unpaired_msa"] = ""
            if "paired_msa" not in chain_doc and chain_doc.get("paired_msa_path") is None:
                chain_doc["paired_msa"] = ""
            if "templates" not in chain_doc:
                chain_doc["templates"] = []

            chains.append(chain_doc)

            if not is_fixed:
                assert eff_var_id is not None
                bindings.append(
                    {
                        "var_id": eff_var_id,
                        "var_indices": list(range(len(eff_edit))),
                        "chain_id": cid,
                        "residue_indices": [r - 1 for r in eff_edit],
                    }
                )

    if not design_vars:
        raise cfg_err(_PHASE, "chain_groups", "At least one chain group must be designable (fixed=False).")

    return chains, design_vars, bindings, wt_seqs_by_var


def _apply_multivar_problem_init(
    problem: dict[str, Any],
    *,
    init_mode: str,
    ov_prob: Mapping[str, Any],
    design_vars: Mapping[str, int],
    wt_seqs_by_var: Mapping[str, str],
    seed: int,
    init_std: float,
    wt_logit_bonus: float,
    noise_std: float,
) -> None:
    """Populate multi-variable problem init fields while honoring overrides.problem safely."""
    has_ov_mode = "init_mode" in ov_prob
    has_iv = "init_vars" in ov_prob and ov_prob["init_vars"] is not None
    has_ivp = "init_vars_path" in ov_prob and ov_prob["init_vars_path"] is not None
    has_iseq = "init_sequences" in ov_prob and ov_prob["init_sequences"] is not None
    has_explicit_ov = has_iv or has_ivp

    if has_iv and has_ivp:
        raise cfg_err(_PHASE, "problem.init_vars", "Cannot specify both problem.init_vars and problem.init_vars_path.")
    if has_explicit_ov and has_iseq:
        raise cfg_err(
            _PHASE,
            "problem.init_mode",
            "Conflicting problem overrides: cannot combine problem.init_vars/init_vars_path with problem.init_sequences.",
        )

    all_have_wt = all(vid in wt_seqs_by_var for vid in design_vars)

    if has_ov_mode:
        ov_mode = ov_prob["init_mode"]
        if ov_mode == "sequence" and has_explicit_ov:
            raise cfg_err(
                _PHASE,
                "problem.init_mode",
                "Conflicting problem overrides: problem.init_mode=sequence cannot be combined with init_vars/init_vars_path.",
            )
        if ov_mode == "explicit" and has_iseq:
            raise cfg_err(
                _PHASE,
                "problem.init_mode",
                "Conflicting problem overrides: problem.init_mode=explicit cannot be combined with init_sequences.",
            )
        if ov_mode == "random" and (has_explicit_ov or has_iseq):
            raise cfg_err(
                _PHASE,
                "problem.init_mode",
                "Conflicting problem overrides: problem.init_mode=random cannot be combined with init_vars/init_vars_path/init_sequences.",
            )
        problem["init_mode"] = ov_mode
        if ov_mode == "random" and "init_std" not in ov_prob:
            problem["init_std"] = float(init_std)
        elif ov_mode == "sequence" and not has_iseq and all_have_wt:
            problem["init_sequences"] = {vid: wt_seqs_by_var[vid] for vid in design_vars}
        return

    if has_explicit_ov:
        problem["init_mode"] = "explicit"
        return
    if has_iseq:
        problem["init_mode"] = "sequence"
        return

    if init_mode == "wt_noisy":
        if not all_have_wt:
            missing = [vid for vid in design_vars if vid not in wt_seqs_by_var]
            raise cfg_err(
                _PHASE,
                "init_mode",
                f"init_mode=wt_noisy requires starting sequences for all designable groups; missing: {missing}.",
            )
        problem["init_mode"] = "explicit"
        problem["init_vars"] = {
            vid: build_wt_noisy_init_vars(
                wt_seqs_by_var[vid],
                seed=seed + idx,
                wt_logit_bonus=wt_logit_bonus,
                noise_std=noise_std,
                phase=_PHASE,
            )
            for idx, vid in enumerate(design_vars)
        }
    elif init_mode == "sequence":
        if not all_have_wt:
            missing = [vid for vid in design_vars if vid not in wt_seqs_by_var]
            raise cfg_err(
                _PHASE,
                "init_mode",
                f"init_mode=sequence requires starting sequences for all designable groups; missing: {missing}.",
            )
        problem["init_mode"] = "sequence"
        problem["init_sequences"] = {vid: wt_seqs_by_var[vid] for vid in design_vars}
    elif init_mode == "random":
        problem["init_mode"] = "random"
        problem["init_std"] = float(init_std)
    else:
        problem["init_mode"] = init_mode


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

    chains, design_vars, bindings, wt_seqs_by_var = _expand_chain_groups(eff_groups)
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
    _apply_multivar_problem_init(
        problem,
        init_mode=eff_init_mode,
        ov_prob=ov_prob,
        design_vars=design_vars,
        wt_seqs_by_var=wt_seqs_by_var,
        seed=eff_root_seed,
        init_std=init_std,
        wt_logit_bonus=wt_logit_bonus,
        noise_std=noise_std,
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
