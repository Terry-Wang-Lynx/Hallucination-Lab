"""Construct native carriers from the original AF3 token and atom mappings."""

import numpy as np

from .trunk_forward import pack_af3_batch


def pack(batch, *, msa_rows=None):
    compact = dict(batch)
    query_only = msa_rows is None
    if query_only:
        active = np.flatnonzero(np.asarray(batch['msa_mask']).any(axis=1))
        if not np.array_equal(active, [0, 1]):
            raise ValueError('Native carrier must contain exactly two active query rows')
        msa_rows = slice(0, 2)
    for field in ('msa', 'msa_mask', 'deletion_matrix'):
        compact[field] = batch[field][msa_rows]
    keys = ('token_atoms_to_queries', 'queries_to_keys', 'queries_to_token_atoms',
            'tokens_to_queries', 'tokens_to_keys')
    gathers = {name: (batch[f'{name}:gather_idxs'], batch[f'{name}:gather_mask']) for name in keys}
    bonds = []
    for name in ('tokens_to_ligand_ligand_bonds', 'tokens_to_polymer_ligand_bonds'):
        bonds.extend((batch[f'{name}:gather_idxs'], batch[f'{name}:gather_mask']))
    bond_matrix, *_ = build_bond_matrix(len(batch['aatype']), *bonds)
    return pack_af3_batch({**compact, 'token_bonds': bond_matrix}, gathers=gathers,
                          compact_query_only_msa=query_only, always_include_bond_matrix=True)


def bind_carrier(engine, carrier, batch):
    pseudo_beta = tuple(batch[f'token_atoms_to_pseudo_beta:{name}'] for name in ('gather_idxs', 'gather_mask'))
    engine.set_carrier(carrier, pseudo_beta=pseudo_beta,
                       **{name: batch[name] for name in ('is_ligand', 'is_dna', 'is_rna', 'is_modified') if name in batch})


def build_bond_matrix(
    tokens: int,
    ligand_idxs: np.ndarray | None,
    ligand_mask: np.ndarray | None,
    poly_idxs: np.ndarray | None,
    poly_mask: np.ndarray | None,
    *,
    symmetrise: bool = False,
) -> tuple[np.ndarray, list[tuple[int, int]], int, int]:
    """Build stock-AF3 [N, N] float32 bond matrix (directed by default, [0, 0]=0)."""
    mat = np.zeros((tokens, tokens), dtype=np.float32)
    edges: list[tuple[int, int]] = []
    counts = [0, 0]
    for slot, (name, idxs, mask) in enumerate((
        ("tokens_to_ligand_ligand_bonds", ligand_idxs, ligand_mask),
        ("tokens_to_polymer_ligand_bonds", poly_idxs, poly_mask),
    )):
        if idxs is None and mask is None:
            continue
        if idxs is None or mask is None:
            raise KeyError(f"{name}: both gather_idxs and gather_mask must be provided together")
        arr_i = np.asarray(idxs)
        arr_m = np.asarray(mask)
        if arr_i.ndim != 2 or arr_i.shape[1] != 2 or arr_m.shape != arr_i.shape:
            raise ValueError(f"{name}: expected shape [E, 2], got {arr_i.shape} and {arr_m.shape}")
        if arr_i.dtype.kind == "f":
            raise TypeError(f"{name}: gather_idxs must be integer, got {arr_i.dtype}")
        valid = (arr_m[:, 0] != 0) & (arr_m[:, 1] != 0)
        pairs = arr_i[valid].astype(np.int32, copy=False)
        if pairs.size:
            lo, hi = int(pairs.min()), int(pairs.max())
            if lo < 0 or hi >= tokens:
                raise ValueError(f"{name}: bond token index [{lo}, {hi}] outside [0, {tokens})")
            u = pairs[:, 0]
            v = pairs[:, 1]
            mat[u, v] = 1.0
            if symmetrise:
                mat[v, u] = 1.0
            edges.extend((int(a), int(b)) for a, b in pairs.tolist())
            counts[slot] = int(pairs.shape[0])
    # Matches cpp/featurise/featurise.h:901 and AF3 padded dummy-edge clearing.
    if tokens > 0:
        mat[0, 0] = 0.0
    return mat, edges, counts[0], counts[1]
