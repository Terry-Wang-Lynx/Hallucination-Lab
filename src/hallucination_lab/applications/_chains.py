"""Chain inputs, editable positions and shared variables for the task builders."""

from importlib import resources
import copy
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

from hallucination_lab.applications._common import (
    AF3_AA_SET,
    cfg_err,
    pos_int,
    unique_pos_ints,
    validate_aa_sequence,
)


def extract_protein_chain_length(ch: Mapping[str, Any]) -> int | None:
    seq = ch.get("sequence")
    if isinstance(seq, str) and seq:
        return len(seq)
    raw_len = ch.get("length")
    if not isinstance(raw_len, bool) and isinstance(raw_len, int) and raw_len >= 1:
        return raw_len
    return None


def _parse_1based_pos_key(raw_key: Any, field: str, phase: str) -> int:
    pos = _parse_nonneg_int_key(raw_key)
    if not pos:
        raise cfg_err(phase, field, f"Expected a 1-based residue index, got {raw_key!r}.")
    return pos


def resolve_chain_editability(
    *,
    eff_len: int,
    eff_seq: str | None,
    editable_residues_1based: Sequence[int] | None,
    fixed_residues_1based: Mapping[Any, str] | Sequence[int] | None,
    phase: str,
    edit_field: str = "editable_residues_1based",
    fixed_field: str = "fixed_residues_1based",
) -> tuple[list[int], dict[str, str] | None]:
    """Resolve 1-based editable positions and optional 0-based core ``fixed_residues`` map."""
    fixed_map_1b: dict[int, str] | None = None
    if fixed_residues_1based is not None:
        if isinstance(fixed_residues_1based, Mapping):
            fixed_map_1b = {}
            for raw_k, raw_aa in fixed_residues_1based.items():
                pos1 = _parse_1based_pos_key(raw_k, fixed_field, phase)
                if pos1 > eff_len:
                    raise cfg_err(phase, f"{fixed_field}.{pos1}", f"Fixed residue {pos1} exceeds chain length {eff_len}.")
                if pos1 in fixed_map_1b:
                    raise cfg_err(phase, f"{fixed_field}.{pos1}", f"Duplicate 1-based residue index {pos1} in {fixed_field}.")
                if not isinstance(raw_aa, str) or raw_aa not in AF3_AA_SET:
                    raise cfg_err(
                        phase,
                        f"{fixed_field}.{pos1}",
                        f"Fixed residue {pos1} must be a single canonical amino acid, got {raw_aa!r}.",
                    )
                if eff_seq is not None and eff_seq[pos1 - 1] != raw_aa:
                    raise cfg_err(
                        phase,
                        f"{fixed_field}.{pos1}",
                        f"Fixed residue {pos1}={raw_aa!r} conflicts with sequence residue {eff_seq[pos1 - 1]!r}.",
                    )
                fixed_map_1b[pos1] = raw_aa
        elif isinstance(fixed_residues_1based, Sequence) and not isinstance(fixed_residues_1based, (str, bytes)):
            if eff_seq is None:
                raise cfg_err(
                    phase,
                    fixed_field,
                    f"{fixed_field} without a starting sequence must be a mapping {{pos_1based: aa}}.",
                )
            pos_list = unique_pos_ints(fixed_residues_1based, fixed_field, phase, allow_empty=True)
            if pos_list and max(pos_list) > eff_len:
                raise cfg_err(phase, fixed_field, f"Fixed residue {max(pos_list)} exceeds chain length {eff_len}.")
            fixed_map_1b = {p: eff_seq[p - 1] for p in pos_list}
        else:
            raise cfg_err(
                phase,
                fixed_field,
                f"{fixed_field} must be a mapping {{pos_1based: aa}} or a list of 1-based integers.",
            )

    if editable_residues_1based is not None:
        eff_edit = sorted(unique_pos_ints(editable_residues_1based, edit_field, phase))
        if max(eff_edit) > eff_len:
            raise cfg_err(phase, edit_field, f"Editable residue {max(eff_edit)} exceeds chain length {eff_len}.")
        edit_set = set(eff_edit)
        if fixed_map_1b is not None:
            overlap = sorted(edit_set & set(fixed_map_1b.keys()))
            if overlap:
                raise cfg_err(
                    phase,
                    fixed_field,
                    f"{edit_field} and {fixed_field} overlap at 1-based position(s): {overlap}.",
                )
            all_pos = set(range(1, eff_len + 1))
            unassigned = sorted(all_pos - edit_set - set(fixed_map_1b.keys()))
            if unassigned:
                raise cfg_err(
                    phase,
                    fixed_field,
                    f"When both {edit_field} and {fixed_field} are provided, they must partition 1..{eff_len}; "
                    f"unassigned position(s): {unassigned[:10]}.",
                )
        elif eff_seq is None and len(eff_edit) < eff_len:
            raise cfg_err(
                phase,
                edit_field,
                f"{edit_field} without a starting sequence requires {fixed_field} mapping for all non-editable positions.",
            )
    elif fixed_map_1b is not None:
        eff_edit = [r for r in range(1, eff_len + 1) if r not in fixed_map_1b]
        if not eff_edit:
            raise cfg_err(phase, fixed_field, "All residues are fixed; at least one residue must be editable.")
    else:
        eff_edit = list(range(1, eff_len + 1))

    core_fixed_0b: dict[str, str] | None = None
    if eff_seq is None and fixed_map_1b:
        core_fixed_0b = {str(pos1 - 1): aa for pos1, aa in sorted(fixed_map_1b.items())}
    return eff_edit, core_fixed_0b


def normalize_templates_list(templates: Sequence[Mapping[str, Any]] | None, *, field: str, phase: str) -> list[Any]:
    if templates is None:
        return []
    if not isinstance(templates, Sequence) or isinstance(templates, (str, bytes)):
        raise cfg_err(phase, field, f"{field} must be a list of template mappings.")
    out: list[Any] = []
    for idx, tpl in enumerate(templates):
        if not isinstance(tpl, Mapping):
            raise cfg_err(phase, f"{field}[{idx}]", f"{field}[{idx}] must be a mapping.")
        td = copy.deepcopy(dict(tpl))
        if isinstance(td.get("mmcif_path"), Path):
            td["mmcif_path"] = str(td["mmcif_path"].expanduser())
        out.append(td)
    return out


def _parse_nonneg_int_key(raw_key: Any) -> int | None:
    if isinstance(raw_key, bool):
        return None
    if isinstance(raw_key, int):
        return raw_key if raw_key >= 0 else None
    if isinstance(raw_key, str) and raw_key.isascii() and raw_key.isdigit():
        return int(raw_key)
    return None


def _normalize_chain_path_fields(doc: dict[str, Any], *, phase: str, strict_templates: bool) -> None:
    for path_k in ("unpaired_msa_path", "paired_msa_path"):
        if path_k in doc and isinstance(doc[path_k], Path):
            doc[path_k] = str(doc[path_k].expanduser())
    if strict_templates:
        if "templates" in doc:
            doc["templates"] = normalize_templates_list(doc["templates"], field="templates", phase=phase)
    elif isinstance(doc.get("templates"), Sequence) and not isinstance(doc["templates"], (str, bytes)):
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
                raise cfg_err(phase, "fixed_residues", f"Duplicate residue index {nk!r} in fixed_residues.")
            norm_fr[nk] = v
        doc["fixed_residues"] = norm_fr


def _extract_effective_fixed_residues(
    chain_doc: Mapping[str, Any],
    *,
    eff_seq: str | None,
    eff_len: int,
    non_edit_positions: Sequence[int],
    field: str,
    phase: str,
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
                raise cfg_err(phase, field, f"Duplicate residue index {pos} in {field}.")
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


_BASE_GROUP_ONLY_KEYS: Final[frozenset[str]] = frozenset({
    "group_id",
    "var_id",
    "chain_id",
    "chain_ids",
    "copies",
    "fixed",
    "editable_residues_1based",
})
_BASE_COPY_FORBIDDEN_KEYS: Final[frozenset[str]] = frozenset({
    "group_id",
    "var_id",
    "chain_ids",
    "copies",
    "fixed",
    "editable_residues_1based",
})


def expand_protein_chain_groups(
    raw_groups: Sequence[Mapping[str, Any]],
    *,
    phase: str,
    allow_fixed_residues_1based: bool = False,
    reject_sequence_and_length: bool = False,
    strict_templates: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int], list[dict[str, Any]], dict[str, str]]:
    """Expand sequence groups into physical protein chains, design_vars, design_bindings, and WT var seqs."""
    if not isinstance(raw_groups, Sequence) or isinstance(raw_groups, (str, bytes)) or not raw_groups:
        raise cfg_err(phase, "chain_groups", "chain_groups must be a non-empty list of sequence-group mappings.")

    group_only_keys = (
        _BASE_GROUP_ONLY_KEYS | {"fixed_residues_1based"} if allow_fixed_residues_1based else _BASE_GROUP_ONLY_KEYS
    )
    copy_forbidden_keys = (
        _BASE_COPY_FORBIDDEN_KEYS | {"fixed_residues_1based"} if allow_fixed_residues_1based else _BASE_COPY_FORBIDDEN_KEYS
    )

    chains: list[dict[str, Any]] = []
    design_vars: dict[str, int] = {}
    bindings: list[dict[str, Any]] = []
    wt_seqs_by_var: dict[str, str] = {}
    seen_chain_ids: set[str] = set()
    seen_var_ids: set[str] = set()

    for g_idx, raw_group in enumerate(raw_groups):
        g_field = f"chain_groups[{g_idx}]"
        if not isinstance(raw_group, Mapping):
            raise cfg_err(phase, g_field, f"{g_field} must be a mapping.")
        gdoc = copy.deepcopy(dict(raw_group))

        if "kind" in gdoc and gdoc["kind"] != "protein":
            raise cfg_err(phase, f"{g_field}.kind", f"{g_field}.kind must be 'protein', got {gdoc['kind']!r}.")

        raw_fixed = gdoc.get("fixed", False)
        if not isinstance(raw_fixed, bool):
            raise cfg_err(phase, f"{g_field}.fixed", f"{g_field}.fixed must be a boolean, got {raw_fixed!r}.")
        is_fixed = raw_fixed

        has_cid = gdoc.get("chain_id") is not None
        has_cids = gdoc.get("chain_ids") is not None
        has_copies = gdoc.get("copies") is not None
        if int(has_cid) + int(has_cids) + int(has_copies) != 1:
            raise cfg_err(
                phase,
                g_field,
                f"{g_field} must specify exactly one of chain_id, chain_ids, or copies.",
            )

        copy_entries: list[tuple[dict[str, Any], int]] = []
        if has_cid:
            raw_cid = gdoc["chain_id"]
            if not isinstance(raw_cid, str) or not raw_cid.strip():
                raise cfg_err(phase, f"{g_field}.chain_id", f"{g_field}.chain_id must be a non-empty string.")
            copy_entries.append(({"chain_id": raw_cid.strip()}, 1))
        elif has_cids:
            raw_cids = gdoc["chain_ids"]
            if not isinstance(raw_cids, Sequence) or isinstance(raw_cids, (str, bytes)) or not raw_cids:
                raise cfg_err(phase, f"{g_field}.chain_ids", f"{g_field}.chain_ids must be a non-empty list of chain IDs.")
            if len(raw_cids) > 1 and "copy_index" in gdoc and gdoc["copy_index"] is not None:
                raise cfg_err(
                    phase,
                    f"{g_field}.copy_index",
                    f"Cannot set a single group-level copy_index for multiple chain_ids in {g_field}; use copies for explicit per-copy copy_index.",
                )
            for c_idx, rc in enumerate(raw_cids):
                if not isinstance(rc, str) or not rc.strip():
                    raise cfg_err(phase, f"{g_field}.chain_ids[{c_idx}]", f"{g_field}.chain_ids[{c_idx}] must be a non-empty string.")
                copy_entries.append(({"chain_id": rc.strip()}, c_idx + 1))
        else:
            raw_copies = gdoc["copies"]
            if not isinstance(raw_copies, Sequence) or isinstance(raw_copies, (str, bytes)) or not raw_copies:
                raise cfg_err(phase, f"{g_field}.copies", f"{g_field}.copies must be a non-empty list of copy mappings.")
            if len(raw_copies) > 1 and "copy_index" in gdoc and gdoc["copy_index"] is not None:
                raise cfg_err(
                    phase,
                    f"{g_field}.copy_index",
                    f"Cannot set a single group-level copy_index alongside multiple entries in {g_field}.copies.",
                )
            for c_idx, raw_c in enumerate(raw_copies):
                c_field = f"{g_field}.copies[{c_idx}]"
                if not isinstance(raw_c, Mapping):
                    raise cfg_err(phase, c_field, f"{c_field} must be a mapping.")
                cdoc = copy.deepcopy(dict(raw_c))
                if "kind" in cdoc and cdoc["kind"] != "protein":
                    raise cfg_err(phase, f"{c_field}.kind", f"{c_field}.kind must be 'protein', got {cdoc['kind']!r}.")
                for bad_k in sorted(copy_forbidden_keys & set(cdoc.keys())):
                    raise cfg_err(
                        phase,
                        f"{c_field}.{bad_k}",
                        f"{bad_k!r} must be defined once on the sequence group {g_field}, not on individual copies.",
                    )
                raw_cid = cdoc.get("chain_id")
                if not isinstance(raw_cid, str) or not raw_cid.strip():
                    raise cfg_err(phase, f"{c_field}.chain_id", f"{c_field} requires non-empty chain_id.")
                cdoc["chain_id"] = raw_cid.strip()
                copy_entries.append((cdoc, c_idx + 1))

        raw_seq = gdoc.get("sequence")
        raw_len = gdoc.get("length")
        if reject_sequence_and_length and raw_seq is not None and raw_len is not None:
            raise cfg_err(phase, f"{g_field}.length", f"Specify either sequence or length in {g_field}, not both.")
        if raw_seq is not None:
            eff_seq: str | None = validate_aa_sequence(raw_seq, f"{g_field}.sequence", phase)
            eff_len = len(eff_seq)
        else:
            if is_fixed:
                raise cfg_err(phase, f"{g_field}.sequence", f"Fixed chain group {g_field} requires sequence.")
            if raw_len is None:
                raise cfg_err(phase, g_field, f"Chain group {g_field} requires either sequence or length.")
            eff_seq = None
            eff_len = pos_int(raw_len, f"{g_field}.length", phase)

        for c_idx, (cdoc, _) in enumerate(copy_entries):
            c_field = f"{g_field}.copies[{c_idx}]"
            if "sequence" in cdoc and cdoc["sequence"] is not None:
                c_seq = validate_aa_sequence(cdoc["sequence"], f"{c_field}.sequence", phase)
                if eff_seq is None or c_seq != eff_seq:
                    raise cfg_err(
                        phase,
                        f"{c_field}.sequence",
                        f"All copies in {g_field} must share the same group starting sequence.",
                    )
            if "length" in cdoc and cdoc["length"] is not None:
                if eff_seq is None and cdoc["length"] != eff_len:
                    raise cfg_err(
                        phase,
                        f"{c_field}.length",
                        f"All copies in {g_field} must share the same length ({eff_len}).",
                    )

        raw_edit = gdoc.get("editable_residues_1based")
        raw_fixed_1b = gdoc.get("fixed_residues_1based") if allow_fixed_residues_1based else None
        if raw_fixed_1b is not None and gdoc.get("fixed_residues") is not None:
            raise cfg_err(
                phase,
                f"{g_field}.fixed_residues_1based",
                f"Specify either fixed_residues_1based or fixed_residues in {g_field}, not both.",
            )

        core_fixed_0b: dict[str, str] | None = None
        if is_fixed:
            if raw_edit is not None:
                raise cfg_err(
                    phase,
                    f"{g_field}.editable_residues_1based",
                    f"Fixed chain group {g_field} cannot specify editable_residues_1based.",
                )
            if raw_fixed_1b is not None:
                raise cfg_err(
                    phase,
                    f"{g_field}.fixed_residues_1based",
                    f"Fixed chain group {g_field} cannot specify fixed_residues_1based.",
                )
            if gdoc.get("var_id") is not None:
                raise cfg_err(phase, f"{g_field}.var_id", f"Fixed chain group {g_field} must not define var_id.")
            eff_edit: list[int] = []
            eff_var_id: str | None = None
        else:
            has_raw_fixed = gdoc.get("fixed_residues") is not None or any(
                c.get("fixed_residues") is not None for c, _ in copy_entries
            )
            if allow_fixed_residues_1based and (raw_fixed_1b is not None or (raw_edit is not None and not has_raw_fixed)):
                eff_edit, core_fixed_0b = resolve_chain_editability(
                    eff_len=eff_len,
                    eff_seq=eff_seq,
                    editable_residues_1based=raw_edit,
                    fixed_residues_1based=raw_fixed_1b,
                    phase=phase,
                    edit_field=f"{g_field}.editable_residues_1based",
                    fixed_field=f"{g_field}.fixed_residues_1based",
                )
            elif raw_edit is not None:
                if eff_seq is None and not has_raw_fixed:
                    raise cfg_err(
                        phase,
                        f"{g_field}.editable_residues_1based",
                        f"{g_field}.editable_residues_1based requires a group sequence (or fixed_residues).",
                    )
                eff_edit = sorted(unique_pos_ints(raw_edit, f"{g_field}.editable_residues_1based", phase))
                if max(eff_edit) > eff_len:
                    raise cfg_err(
                        phase,
                        f"{g_field}.editable_residues_1based",
                        f"Editable residue {max(eff_edit)} exceeds chain length {eff_len} in {g_field}.",
                    )
            else:
                eff_edit = list(range(1, eff_len + 1))

            raw_vid = gdoc.get("var_id") or gdoc.get("group_id") or gdoc.get("business_entity_id") or f"group_{g_idx + 1}"
            if not isinstance(raw_vid, str) or not raw_vid.strip():
                raise cfg_err(phase, f"{g_field}.var_id", f"{g_field}.var_id must be a non-empty string.")
            eff_var_id = raw_vid.strip()
            if eff_var_id in seen_var_ids:
                raise cfg_err(phase, f"{g_field}.var_id", f"Duplicate design var_id {eff_var_id!r} across chain_groups.")
            seen_var_ids.add(eff_var_id)
            design_vars[eff_var_id] = len(eff_edit)
            if eff_seq is not None:
                wt_seqs_by_var[eff_var_id] = "".join(eff_seq[r - 1] for r in eff_edit)

        raw_beid = gdoc.get("business_entity_id") or gdoc.get("group_id") or eff_var_id or copy_entries[0][0]["chain_id"]
        if not isinstance(raw_beid, str) or not raw_beid.strip():
            raise cfg_err(phase, f"{g_field}.business_entity_id", f"{g_field}.business_entity_id must be a non-empty string.")
        default_beid = raw_beid.strip()

        group_core_fields = {k: copy.deepcopy(v) for k, v in gdoc.items() if k not in group_only_keys}
        if core_fixed_0b:
            group_core_fields["fixed_residues"] = copy.deepcopy(core_fixed_0b)
        edit_set_0based = {r - 1 for r in eff_edit}
        non_edit_positions = [pos for pos in range(eff_len) if pos not in edit_set_0based]
        ref_copy_cid: str | None = None
        ref_copy_fixed: dict[int, Any] | None = None

        for copy_pos, (cdoc, default_copy_idx) in enumerate(copy_entries):
            cid = str(cdoc["chain_id"])
            if cid in seen_chain_ids:
                raise cfg_err(phase, f"{g_field}.chain_id", f"Duplicate physical chain_id {cid!r} across chain_groups.")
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

            _normalize_chain_path_fields(chain_doc, phase=phase, strict_templates=strict_templates)

            if non_edit_positions and len(copy_entries) > 1:
                fr_field = f"{g_field}.copies[{copy_pos}].fixed_residues" if has_copies else f"{g_field}.fixed_residues"
                eff_fixed = _extract_effective_fixed_residues(
                    chain_doc,
                    eff_seq=eff_seq,
                    eff_len=eff_len,
                    non_edit_positions=non_edit_positions,
                    field=fr_field,
                    phase=phase,
                )
                if eff_fixed is not None:
                    if ref_copy_fixed is None:
                        ref_copy_cid = cid
                        ref_copy_fixed = eff_fixed
                    else:
                        for pos in non_edit_positions:
                            if eff_fixed[pos] != ref_copy_fixed[pos]:
                                raise cfg_err(
                                    phase,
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
                bindings.append({
                    "var_id": eff_var_id,
                    "var_indices": list(range(len(eff_edit))),
                    "chain_id": cid,
                    "residue_indices": [r - 1 for r in eff_edit],
                })

    if not design_vars:
        raise cfg_err(phase, "chain_groups", "At least one chain group must be designable (fixed=False).")

    return chains, design_vars, bindings, wt_seqs_by_var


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
) -> dict[str, Any]:
    if not isinstance(ligand, Mapping):
        raise cfg_err(phase, field, f"{field} must be a mapping.")
    lig = copy.deepcopy(dict(ligand))
    kind = str(lig.pop("ligand_kind", lig.pop("kind", "")))
    if kind not in ("ccd", "smiles", "user_ccd"):
        raise cfg_err(phase, f"{field}.kind", f"Ligand kind must be ccd, smiles, or user_ccd, got {kind!r}.")
    chain_id = str(lig.pop("chain_id", default_chain_id)).strip()
    if not chain_id:
        raise cfg_err(phase, f"{field}.chain_id", f"{field}.chain_id must be non-empty.")
    # The engine validates each user CCD on its ligand before merging definitions.
    user_mmcif = lig.get("user_ccd_mmcif")
    user_path = lig.get("user_ccd_path")
    if isinstance(user_path, Path):
        lig["user_ccd_path"] = str(user_path.expanduser())
    if kind == "user_ccd" and user_mmcif is not None and user_path is not None:
        raise cfg_err(phase, field, f"{field} cannot set both user_ccd_mmcif and user_ccd_path.")
    chain: dict[str, Any] = {
        "kind": "ligand",
        "chain_id": chain_id,
        "ligand_kind": kind,
    }
    chain.update(lig)
    return chain


def normalize_target_chains(
    *,
    phase: str,
    package: str,
    preset_data: dict[str, Any] | None,
    target_chains: Sequence[Mapping[str, Any]] | None,
    target_sequence: str | None,
    target_chain_id: str | None,
    target_unpaired_msa: str | None,
    target_unpaired_msa_path: str | Path | None,
) -> tuple[list[dict[str, Any]], bool]:
    if target_chains is not None and target_sequence is not None:
        raise cfg_err(phase, "target_chains", "Pass either target_chains or target_sequence, not both.")
    if target_chains is not None:
        return normalize_protein_chain_specs(target_chains, field="target_chains", phase=phase), True

    if target_sequence is not None:
        seq = validate_aa_sequence(target_sequence, "target_sequence", phase)
        cid = str(target_chain_id or "A").strip()
        if not cid:
            raise cfg_err(phase, "target_chain_id", "target_chain_id must be non-empty.")
        doc = {"kind": "protein", "chain_id": cid, "sequence": seq, "paired_msa": ""}
        if target_unpaired_msa_path is not None:
            doc["unpaired_msa_path"] = str(Path(target_unpaired_msa_path).expanduser())
        else:
            doc["unpaired_msa"] = "" if target_unpaired_msa is None else str(target_unpaired_msa)
        return [doc], True

    if preset_data is None:
        raise cfg_err(phase, "target_sequence", "Provide target_sequence or target_chains when preset is None.")
    tgt = preset_data["target"]
    cid = str(target_chain_id or tgt["chain_id"])
    doc = {
        "kind": "protein",
        "chain_id": cid,
        "business_entity_id": tgt["business_entity_id"],
        "sequence": tgt["sequence"],
        "paired_msa": "",
    }
    if target_unpaired_msa_path is not None:
        doc["unpaired_msa_path"] = str(Path(target_unpaired_msa_path).expanduser())
    elif target_unpaired_msa is not None:
        doc["unpaired_msa"] = str(target_unpaired_msa)
    else:
        doc["unpaired_msa"] = resources.files(f"{package}.data").joinpath(tgt["unpaired_msa_file"]).read_text(encoding="utf-8")
    return [doc], False


def normalize_hotspots(
    phase: str,
    raw: Mapping[str, Sequence[int]] | Sequence[int] | None,
    target_chains: Sequence[Mapping[str, Any]],
) -> dict[str, list[int]] | None:
    if raw is None:
        return None
    lens = {str(c["chain_id"]): len(str(c["sequence"])) for c in target_chains}
    if isinstance(raw, Mapping):
        if not raw:
            return None
        out: dict[str, list[int]] = {}
        for cid, idxs in raw.items():
            cids = str(cid)
            if cids not in lens:
                raise cfg_err(phase, f"hotspot_residues_1based.{cids}", f"Hotspot chain {cids!r} not in target chains {sorted(lens)}.")
            vals = unique_pos_ints(idxs, f"hotspot_residues_1based.{cids}", phase)
            if max(vals) > lens[cids]:
                raise cfg_err(phase, f"hotspot_residues_1based.{cids}", f"Hotspot index exceeds target chain {cids!r} length {lens[cids]}.")
            out[cids] = vals
        return out
    if len(target_chains) != 1:
        raise cfg_err(phase, "hotspot_residues_1based", "Use {chain_id: [1-based residues]} for multi-chain targets.")
    cid = str(target_chains[0]["chain_id"])
    vals = unique_pos_ints(raw, "hotspot_residues_1based", phase)
    if max(vals) > lens[cid]:
        raise cfg_err(phase, "hotspot_residues_1based", f"Hotspot index exceeds target chain {cid!r} length {lens[cid]}.")
    return {cid: vals}


def single_chain(
    phase, *, preset, changed, var_id, chain_id, chain_field, length, sequence,
    editable, fixed, unpaired_msa, unpaired_msa_path, paired_msa, paired_msa_path, templates,
):
    """Use the same chain, binding and initial-sequence representation as grouped inputs."""
    if length is not None and sequence is not None:
        raise cfg_err(phase, "length", "Pass either length or sequence.")
    if not isinstance(var_id, str) or not var_id.strip():
        raise cfg_err(phase, "var_id", "var_id must be a non-empty string.")
    var_id = var_id.strip()
    if sequence is not None:
        sequence = validate_aa_sequence(sequence, "sequence", phase)
        length = len(sequence)
    elif length is not None:
        length = pos_int(length, "length", phase)
    elif preset:
        length = preset["length"]
    else:
        raise cfg_err(phase, "length", "Provide length or sequence when preset is None.")
    if chain_id is None:
        chain_id = preset["chain_id"] if preset else "A"
    if not isinstance(chain_id, str) or not chain_id.strip():
        raise cfg_err(phase, chain_field, f"{chain_field} must be a non-empty string.")
    chain_id = chain_id.strip()
    sites, fixed_0b = resolve_chain_editability(
        eff_len=length, eff_seq=sequence, editable_residues_1based=editable,
        fixed_residues_1based=fixed, phase=phase,
    )
    chain = {
        "kind": "protein",
        "chain_id": chain_id,
        "business_entity_id": preset["business_entity_id"] if preset and not changed else var_id,
        "copy_index": 1,
        "templates": normalize_templates_list(templates, field="templates", phase=phase),
    }
    for field, text, path in (
        ("unpaired_msa", unpaired_msa, unpaired_msa_path),
        ("paired_msa", paired_msa, paired_msa_path),
    ):
        if path is None:
            chain[field] = "" if text is None else str(text)
        elif text is not None:
            raise cfg_err(phase, field, f"Pass either {field} or {field}_path.")
        else:
            chain[f"{field}_path"] = str(Path(path).expanduser())

    positions = [r - 1 for r in sites]
    binding = {
        "var_id": var_id,
        "var_indices": list(range(len(sites))),
        "chain_id": chain_id,
        "residue_indices": positions,
    }
    starting = {}
    if sequence is not None:
        chain["sequence"] = sequence
        starting[var_id] = "".join(sequence[r] for r in positions)
    else:
        chain["length"] = length
        if fixed_0b:
            chain["fixed_residues"] = fixed_0b
    return [chain], {var_id: len(sites)}, [binding], starting


def target_sites(targets, designed, field, hotspots, phase):
    """Validate target IDs and optional site selections for either interface loss."""
    designed = str(designed).strip()
    if not designed:
        raise cfg_err(phase, field, f"{field} must be non-empty.")
    if not isinstance(targets, Sequence) or isinstance(targets, (str, bytes)) or not targets:
        raise cfg_err(phase, "target_chain_ids", "target_chain_ids must be a non-empty list of chain IDs.")
    ids = [str(c).strip() for c in targets]
    if not all(ids) or len(set(ids)) != len(ids):
        raise cfg_err(phase, "target_chain_ids", "target_chain_ids must contain unique non-empty chain IDs.")
    if designed in ids:
        raise cfg_err(phase, field, f"{field} {designed!r} cannot also be in target_chain_ids.")

    key = "hotspot_residues_1based"
    sites = {}
    if isinstance(hotspots, Mapping):
        for raw_cid, residues in hotspots.items():
            cid = str(raw_cid).strip()
            if cid not in ids:
                raise cfg_err(phase, f"{key}.{cid}", f"Hotspot chain {cid!r} not in target_chain_ids {ids}.")
            sites[cid] = sorted(unique_pos_ints(residues, f"{key}.{cid}", phase))
    elif hotspots is not None:
        if len(ids) != 1:
            raise cfg_err(phase, key, "Use {chain_id: [1-based residues]} for multi-chain targets.")
        values = unique_pos_ints(hotspots, key, phase, allow_empty=True)
        if values:
            sites[ids[0]] = sorted(values)
    return designed, ids, sites or None
