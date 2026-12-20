"""Canonical amino acid alphabet metadata and AF3 polymer channel constants.

Standard-library only (no JAX or NumPy imports).
"""

from __future__ import annotations

import hashlib
from typing import Final, Sequence

# Canonical 20 standard amino acids matching AlphaFold 3:
# alphafold3/constants/residue_names.py:290-293 (PROTEIN_TYPES_ONE_LETTER)
AA_ALPHABET_AF3: Final[tuple[str, ...]] = (
    "A", "R", "N", "D", "C",
    "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P",
    "S", "T", "W", "Y", "V",
)

AA_ONE_TO_THREE: Final[dict[str, str]] = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

AA_THREE_TO_ONE: Final[dict[str, str]] = {v: k for k, v in AA_ONE_TO_THREE.items()}

# AF3 b2f3d45 polymer vocabulary dimensions:
# constants/residue_names.py:419-421 (POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP == 31)
# model/network/featurization.py:123 (msa_1hot depth == 31 + 1 == 32)
AF3_NUM_STANDARD_AA: Final[int] = 20
AF3_UNK_AA_IDX: Final[int] = 20
AF3_GAP_IDX: Final[int] = 21
AF3_NUM_POLYMER_TYPES: Final[int] = 31
AF3_MSA_ONEHOT_DIM: Final[int] = 32

AF3_AA_TO_INDEX: Final[dict[str, int]] = {
    aa: idx for idx, aa in enumerate(AA_ALPHABET_AF3)
}


def validate_aa_alphabet(aa_alphabet: Sequence[str]) -> tuple[str, ...]:
    """Validate an explicit 20-letter standard amino acid ordering."""
    result = tuple(aa_alphabet)
    if len(result) != AF3_NUM_STANDARD_AA:
        raise ValueError(
            f"aa_alphabet must have length {AF3_NUM_STANDARD_AA}, got {len(result)}."
        )
    if set(result) != set(AA_ALPHABET_AF3):
        missing = sorted(set(AA_ALPHABET_AF3) - set(result))
        extra = sorted(set(result) - set(AA_ALPHABET_AF3))
        raise ValueError(
            f"aa_alphabet must be a bijection of the 20 standard amino acids; "
            f"missing={missing}, extra={extra}."
        )
    return result


def compute_alphabet_digest(aa_alphabet: Sequence[str]) -> str:
    """Compute canonical SHA-256 digest of an explicit 20-AA ordering."""
    validated = validate_aa_alphabet(aa_alphabet)
    payload = "".join(validated).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


AF3_ALPHABET_DIGEST: Final[str] = compute_alphabet_digest(AA_ALPHABET_AF3)


def alphabet_to_af3_permutation(aa_alphabet: Sequence[str]) -> tuple[int, ...]:
    """Return tuple ``perm`` where channel ``i`` in ``aa_alphabet`` maps to AF3 channel ``perm[i]``."""
    validated = validate_aa_alphabet(aa_alphabet)
    return tuple(AF3_AA_TO_INDEX[aa] for aa in validated)


def af3_to_alphabet_permutation(aa_alphabet: Sequence[str]) -> tuple[int, ...]:
    """Return tuple ``inv`` where AF3 channel ``j`` maps to channel ``inv[j]`` in ``aa_alphabet``."""
    validated = validate_aa_alphabet(aa_alphabet)
    index_map = {aa: idx for idx, aa in enumerate(validated)}
    return tuple(index_map[aa] for aa in AA_ALPHABET_AF3)


def permutation_matrix_to_af3(aa_alphabet: Sequence[str]) -> tuple[tuple[float, ...], ...]:
    """Return 20x20 row-stochastic permutation matrix P such that (x @ P)[af3_j] == x[i]."""
    perm = alphabet_to_af3_permutation(aa_alphabet)
    rows: list[tuple[float, ...]] = []
    for af3_idx in perm:
        row = [0.0] * AF3_NUM_STANDARD_AA
        row[af3_idx] = 1.0
        rows.append(tuple(row))
    return tuple(rows)


def encode_sequence(sequence: str, aa_alphabet: Sequence[str] = AA_ALPHABET_AF3) -> tuple[int, ...]:
    """Encode a standard 20-AA protein sequence string into alphabet indices."""
    validated = validate_aa_alphabet(aa_alphabet)
    mapping = {aa: idx for idx, aa in enumerate(validated)}
    out: list[int] = []
    for pos, ch in enumerate(sequence):
        if ch not in mapping:
            raise ValueError(
                f"Unsupported amino acid {ch!r} at position {pos}; "
                "The engine supports only the 20 standard amino acids."
            )
        out.append(mapping[ch])
    return tuple(out)


def decode_sequence(indices: Sequence[int], aa_alphabet: Sequence[str] = AA_ALPHABET_AF3) -> str:
    """Decode alphabet indices ``0..19`` into a standard 20-AA string."""
    validated = validate_aa_alphabet(aa_alphabet)
    chars: list[str] = []
    for pos, idx in enumerate(indices):
        if not isinstance(idx, int) or isinstance(idx, bool) or not (0 <= idx < AF3_NUM_STANDARD_AA):
            raise ValueError(
                f"Invalid amino acid index {idx!r} at position {pos}; expected int in [0, 19]."
            )
        chars.append(validated[idx])
    return "".join(chars)
