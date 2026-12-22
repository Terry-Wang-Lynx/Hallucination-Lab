"""Pure-stdlib mmCIF/PDB reader for optional Pocket Design scaffold references."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from hallucination_lab.applications._common import AF3_DISTOGRAM_EDGES_A, cfg_err

_AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
_PHASE = "pocket.reference"
_CIF_MISSING = frozenset(("", ".", "?"))


def distance_to_af3_bin(distance_a: float) -> int:
    """Map a distance in Angstroms to its AF3 distogram bin (left-open, right-closed: d <= edge[i]; 2.3125 A -> bin 0)."""
    for idx, edge in enumerate(AF3_DISTOGRAM_EDGES_A):
        if distance_a <= edge:
            return idx
    return len(AF3_DISTOGRAM_EDGES_A)


# CIF quotes end only at whitespace. A semicolon at column one delimits a text field.
_CIF_TOKEN = re.compile(
    r"""^;[\s\S]*?^;|\#.*|'[^\n]*?'(?=\s|$)|"[^\n]*?"(?=\s|$)|\S+""", re.MULTILINE
)


def _atom_rows(text: str):
    columns, values = [], []
    header = False
    for match in _CIF_TOKEN.finditer(text):
        token = match[0]
        if token.startswith("#"):
            continue
        if header and token.startswith("_atom_site."):
            columns.append(token)
            continue
        header = token.lower() == "loop_"
        if header or token.startswith("_") or token.lower().startswith(("stop_", "data_", "save_")):
            if values:
                break
            columns.clear()
        elif columns:
            if token[0] in ("'", '"'):
                if len(token) == 1 or token[-1] != token[0]:
                    raise cfg_err(_PHASE, "reference_structure", "Unterminated quote in mmCIF atom table.")
                token = token[1:-1]
            values.append(token)
            if len(values) == len(columns):
                yield dict(zip(columns, values))
                values.clear()
    if values:
        raise cfg_err(_PHASE, "reference_structure", "Malformed mmCIF atom table. Check the number of fields.")


def _store_atom(coords, chain, seq_id, comp_id, xyz):
    residues = coords.setdefault(chain, {})
    if seq_id in residues:
        raise cfg_err(_PHASE, "reference_structure", f"Duplicate residue index {seq_id} on chain {chain!r}.")
    residues[seq_id] = (_AA3_TO_1.get(comp_id, ""), xyz)


def _parse_cif_cb(text: str, chains: set[str]) -> dict[str, dict[int, tuple[str, tuple[float, float, float]]]]:
    first_model: str | None = None
    coords: dict[str, dict[int, tuple[str, tuple[float, float, float]]]] = {}
    seen_labels: dict[str, str] = {}

    for r in _atom_rows(text):
        if r.get("_atom_site.group_PDB") != "ATOM":
            continue
        model_num = r.get("_atom_site.pdbx_PDB_model_num", "").strip()
        if model_num not in _CIF_MISSING:
            if first_model is None:
                first_model = model_num
            elif model_num != first_model:
                continue
        if r.get("_atom_site.label_alt_id", ".") not in (".", "A"):
            continue
        comp_id = r.get("_atom_site.label_comp_id", "")
        aname = r.get("_atom_site.label_atom_id", "")
        if aname != ("CA" if comp_id == "GLY" else "CB"):
            continue
        auth = r.get("_atom_site.auth_asym_id", "").strip()
        label = r.get("_atom_site.label_asym_id", "").strip()
        ch = label if auth in _CIF_MISSING else auth
        seq_s = r.get("_atom_site.label_seq_id", "")
        if ch not in chains or not seq_s.isdigit() or int(seq_s) < 1:
            continue
        if seen_labels.setdefault(ch, label) != label:
            raise cfg_err(_PHASE, "reference_structure", f"Ambiguous mmCIF chain {ch!r} maps to multiple label chains.")
        xyz = tuple(float(r[f"_atom_site.Cartn_{axis}"]) for axis in "xyz")
        _store_atom(coords, ch, int(seq_s), comp_id, xyz)
    return coords


def _parse_pdb_cb(text: str, chains: set[str]) -> dict[str, dict[int, tuple[str, tuple[float, float, float]]]]:
    coords: dict[str, dict[int, tuple[str, tuple[float, float, float]]]] = {}
    seen_model = False
    seen_atom = False
    for line in text.splitlines():
        rec = line[:6].strip()
        if rec == "ENDMDL":
            break
        if rec == "MODEL":
            if seen_model or seen_atom:
                break
            seen_model = True
            continue
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        seen_atom = True
        alt = line[16].strip()
        if alt not in ("", "A"):
            continue
        comp_id = line[17:20].strip()
        aname = line[12:16].strip()
        if aname != ("CA" if comp_id == "GLY" else "CB"):
            continue
        ch = line[21].strip()
        res_s = line[22:26].strip()
        res_num = res_s[1:] if res_s.startswith("-") else res_s
        if not ch or ch not in chains or not (res_num.isascii() and res_num.isdigit()):
            continue
        seq_id = int(res_s)
        if seq_id < 1:
            continue
        icode = line[26].strip()
        if icode:
            raise cfg_err(
                _PHASE,
                "reference_structure",
                f"PDB insertion code is not supported on chain {ch!r} residue '{res_s}{icode}'. Use 1-based integer residue numbers.",
            )
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        _store_atom(coords, ch, seq_id, comp_id, xyz)
    return coords


def extract_reference_scaffold_pairs(
    structure_path: str | Path,
    protein_chains: Mapping[str, str],
    *,
    excluded_residues_by_chain_1based: Mapping[str, Sequence[int]] | None = None,
    chain_map: Mapping[str, str] | None = None,
    min_seqsep: int = 6,
    max_distance_A: float = 15.0,
) -> list[list[Any]]:
    """Extract deterministic fixed-scaffold CB-CB (CA for Gly) AF3 distogram bins.

    Returns ``[[chain_i, res_i_1based, chain_j, res_j_1based, af3_bin_idx], ...]``.
    ``chain_map`` optionally maps model chain_id -> structure file chain_id.
    """
    p = Path(structure_path).expanduser()
    if not p.is_file():
        raise cfg_err(_PHASE, "reference_structure", f"Reference structure file not found: {p}.")
    text = p.read_text(encoding="utf-8")
    source_ids = {cid: str((chain_map or {}).get(cid, cid)) for cid in protein_chains}
    if p.suffix.lower() in (".cif", ".mmcif"):
        raw = _parse_cif_cb(text, set(source_ids.values()))
    else:
        raw = _parse_pdb_cb(text, set(source_ids.values()))

    excl = {str(cid): set(int(r) for r in rs) for cid, rs in (excluded_residues_by_chain_1based or {}).items()}
    entries: list[tuple[str, int, tuple[float, float, float]]] = []
    for model_cid, seq in protein_chains.items():
        src_cid = source_ids[model_cid]
        ch_coords = raw.get(src_cid)
        if not ch_coords:
            raise cfg_err(_PHASE, "reference_structure", f"Reference structure {p.name} missing protein chain {src_cid!r} (for model chain {model_cid!r}).")
        for r1 in sorted(ch_coords):
            if r1 < 1 or r1 > len(seq):
                continue
            if r1 in excl.get(model_cid, ()):
                continue
            aa1, xyz = ch_coords[r1]
            if aa1 and aa1 != seq[r1 - 1]:
                raise cfg_err(
                    _PHASE,
                    "reference_structure",
                    f"Reference structure residue mismatch on chain {model_cid!r} pos {r1}: file has {aa1!r}, sequence has {seq[r1 - 1]!r}.",
                )
            entries.append((model_cid, r1, xyz))

    pairs: list[list[Any]] = []
    for idx_a, (c1, r1, xyz1) in enumerate(entries):
        for c2, r2, xyz2 in entries[idx_a + 1:]:
            if c1 == c2 and abs(r2 - r1) < min_seqsep:
                continue
            d = math.dist(xyz1, xyz2)
            if d <= max_distance_A:
                pairs.append([c1, r1, c2, r2, distance_to_af3_bin(d)])
    if not pairs:
        raise cfg_err(_PHASE, "reference_structure", f"No valid fixed-scaffold CB-CB pairs extracted from {p.name} within {max_distance_A} A.")
    return pairs
