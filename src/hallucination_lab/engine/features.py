"""Assemble model inputs for one state at one step.

FeatureStrategy prepares model identity and the atom map outside the
gradient trace. Inside the trace it combines the bound sequence with
static features and masks. The atom map can follow the discrete candidate
or use the fixed placeholder selected by the feature mode.

Upstream Attribution & License Notice:
    Atomic-feature extraction (``AtomCrossAtt``, ``PredictedStructureInfo``,
    ``RefStructure``) and model chain identity grouping (``asym_id``,
    ``entity_id``, ``sym_id``) follow AlphaFold 3
    (commit ``b2f3d45fbfcacc5183bd5345d15df93571b8437f``):
    - ``alphafold3/model/features.py`` (``_compute_asym_entity_and_sym_id``,
      ``AtomCrossAtt``, ``PredictedStructureInfo``, ``RefStructure``)
    - ``alphafold3/model/pipeline/pipeline.py``
    - ``alphafold3/model/pipeline/structure_cleaning.py``
    Copyright 2024 DeepMind Technologies Limited.
    Licensed under the Apache License, Version 2.0
    (http://www.apache.org/licenses/LICENSE-2.0).

    Upstream AlphaFold 3 source files remain unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
import dataclasses
from collections import OrderedDict
import datetime
import hashlib
import signal
import threading
from typing import Any

from alphafold3.model import features as af3_features
from alphafold3.model.atom_layout import atom_layout as af3_atom_layout
from alphafold3.structure import chemical_components as af3_struc_ccd
import jax
import jax.numpy as jnp
import numpy as np

from hallucination_lab.contracts import (
    AF3AtomFeatures,
    AtomicFeatureMode,
    ChainId,
    ChainSpec,
    Diagnostic,
    DiffDeclaration,
    ErrorCode,
    GatherInfoArrays,
    HallucinationLabError,
    HardDecision,
    LigandSpec,
    ModelIdentityFeatures,
    SCHEMA_VERSION,
    SeqRepresentationParams,
    StateMasks,
    StateSeqBinding,
    StateStaticInput,
    StateStepFeatures,
    StateTopologyMap,
    StepAtomMap,
    aggregate_diff_declarations,
    sha256_canonical_json,
)
from hallucination_lab.engine.alphabet import (
    AA_ALPHABET_AF3,
    AA_ONE_TO_THREE,
    AF3_NUM_POLYMER_TYPES,
    AF3_NUM_STANDARD_AA,
    AF3_UNK_AA_IDX,
    af3_to_alphabet_permutation,
    alphabet_to_af3_permutation,
    compute_alphabet_digest,
    validate_aa_alphabet,
)
from hallucination_lab.engine.inputs import (
    ScopedCcd,
    _hash_arrays,
    build_af3_cleaned_and_tokenized,
    freeze_readonly_array,
    resolve_af3_chain_ids,
)

_ATOM_CROSS_ATT_QUERIES_SUBSET_SIZE: int = 32
_ATOM_CROSS_ATT_KEYS_SUBSET_SIZE: int = 128
_STANDARD_AA_THREE_SET: frozenset[str] = frozenset(AA_ONE_TO_THREE.values())


def _raise_error(
    code: ErrorCode,
    phase: str,
    message: str,
    *,
    field: str | None = None,
    impact: str = "Feature construction aborted.",
    related_ids: Mapping[str, str] | None = None,
) -> None:
    raise HallucinationLabError(
        Diagnostic(
            code=code,
            phase=phase,
            field=field,
            impact=impact,
            message=message,
            related_ids=dict(related_ids or {}),
        )
    )


def _is_readonly_ndarray(arr: Any) -> bool:
    return isinstance(arr, np.ndarray) and not arr.flags.writeable


def _ensure_readonly_array(arr: Any, *, dtype: Any | None = None) -> np.ndarray:
    """Return ``arr`` unchanged if already a read-only ndarray of matching dtype, else freeze an independent copy."""
    if _is_readonly_ndarray(arr) and (dtype is None or arr.dtype == np.dtype(dtype)):
        return arr
    return freeze_readonly_array(arr, dtype=dtype)


def _to_gather_info_arrays(g: af3_atom_layout.GatherInfo) -> GatherInfoArrays:
    return GatherInfoArrays(
        gather_idxs=freeze_readonly_array(g.gather_idxs, dtype=np.int32),
        gather_mask=freeze_readonly_array(g.gather_mask, dtype=bool),
        input_shape=freeze_readonly_array(g.input_shape, dtype=np.int32),
    )


def _ensure_readonly_gather_info(g: GatherInfoArrays) -> GatherInfoArrays:
    if (
        _is_readonly_ndarray(g.gather_idxs)
        and _is_readonly_ndarray(g.gather_mask)
        and _is_readonly_ndarray(g.input_shape)
    ):
        return g
    return GatherInfoArrays(
        gather_idxs=freeze_readonly_array(g.gather_idxs, dtype=np.int32),
        gather_mask=freeze_readonly_array(g.gather_mask, dtype=bool),
        input_shape=freeze_readonly_array(g.input_shape, dtype=np.int32),
    )


def _ensure_readonly_step_atom_map(val: StepAtomMap) -> StepAtomMap:
    """Ensure all arrays in ``StepAtomMap`` and nested ``AF3AtomFeatures`` are independent read-only copies.

    Zero-copy O(1) fast path when ``val`` was already frozen at build time.
    """
    af = val.af3_atom_features
    if (
        _is_readonly_ndarray(val.atom_to_token)
        and _is_readonly_ndarray(val.token_atom_spans)
        and _is_readonly_ndarray(af.ref_pos)
        and _is_readonly_ndarray(af.ref_mask)
        and _is_readonly_ndarray(af.ref_element)
        and _is_readonly_ndarray(af.ref_charge)
        and _is_readonly_ndarray(af.ref_atom_name_chars)
        and _is_readonly_ndarray(af.ref_space_uid)
        and _is_readonly_ndarray(af.pred_dense_atom_mask)
        and all(
            _is_readonly_ndarray(g.gather_idxs)
            and _is_readonly_ndarray(g.gather_mask)
            and _is_readonly_ndarray(g.input_shape)
            for g in (
                af.token_atoms_to_queries,
                af.tokens_to_queries,
                af.tokens_to_keys,
                af.queries_to_keys,
                af.queries_to_token_atoms,
            )
        )
    ):
        return val
    frozen_af = AF3AtomFeatures(
        ref_pos=freeze_readonly_array(af.ref_pos, dtype=np.float32),
        ref_mask=freeze_readonly_array(af.ref_mask, dtype=bool),
        ref_element=freeze_readonly_array(af.ref_element, dtype=np.int32),
        ref_charge=freeze_readonly_array(af.ref_charge, dtype=np.float32),
        ref_atom_name_chars=freeze_readonly_array(af.ref_atom_name_chars, dtype=np.int32),
        ref_space_uid=freeze_readonly_array(af.ref_space_uid, dtype=np.int32),
        pred_dense_atom_mask=freeze_readonly_array(af.pred_dense_atom_mask, dtype=bool),
        token_atoms_to_queries=_ensure_readonly_gather_info(af.token_atoms_to_queries),
        tokens_to_queries=_ensure_readonly_gather_info(af.tokens_to_queries),
        tokens_to_keys=_ensure_readonly_gather_info(af.tokens_to_keys),
        queries_to_keys=_ensure_readonly_gather_info(af.queries_to_keys),
        queries_to_token_atoms=_ensure_readonly_gather_info(af.queries_to_token_atoms),
    )
    return dataclasses.replace(
        val,
        atom_to_token=freeze_readonly_array(val.atom_to_token, dtype=np.int32),
        token_atom_spans=freeze_readonly_array(val.token_atom_spans, dtype=np.int32),
        af3_atom_features=frozen_af,
    )


# ---------------------------------------------------------------------------
# Pre-Trace Atom-Map Cache (tracks hits and misses)
# ---------------------------------------------------------------------------

class StepAtomMapCache(MutableMapping[Any, StepAtomMap]):
    """Pre-trace cache for ``StepAtomMap`` with explicit hit/miss telemetry."""

    def __init__(self) -> None:
        self._store: dict[Any, StepAtomMap] = {}
        self.hits: int = 0
        self.misses: int = 0

    def __getitem__(self, key: Any) -> StepAtomMap:
        return self._store[key]

    def __setitem__(self, key: Any, value: StepAtomMap) -> None:
        self._store[key] = _ensure_readonly_step_atom_map(value)

    def __delitem__(self, key: Any) -> None:
        del self._store[key]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._store)

    def __len__(self) -> int:
        return len(self._store)

    def lookup(self, key: Any) -> StepAtomMap | None:
        val = self._store.get(key)
        if val is not None:
            self.hits += 1
        else:
            self.misses += 1
        return val

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "entries": len(self._store)}


# ---------------------------------------------------------------------------
# Helpers for Hard Candidate Extraction, Multi-Component Ligand Keys & Masks
# ---------------------------------------------------------------------------

def _extract_validated_state_protein_seqs(
    static_s: StateStaticInput,
    topo_s: StateTopologyMap,
    hard_decision: HardDecision,
) -> dict[ChainId, str]:
    """Re-verify ``hard_decision`` digest and extract real 20-AA protein sequences for ``state_id``."""
    if static_s.state_id != topo_s.state_id:
        _raise_error(
            ErrorCode.CONTRACT,
            "features.validate",
            f"state_id mismatch: static_s={static_s.state_id!r}, topo_s={topo_s.state_id!r}.",
        )
    try:
        hard_decision.verify_digest()
    except Exception as exc:
        _raise_error(
            ErrorCode.INTEGRITY,
            "features.validate",
            f"HardDecision digest verification failed: {exc}",
            related_ids={"state_id": topo_s.state_id},
        )
    cand = hard_decision.discrete_candidate
    if static_s.alphabet_digest and cand.alphabet_digest != static_s.alphabet_digest:
        _raise_error(
            ErrorCode.CONTRACT,
            "features.validate",
            f"alphabet_digest mismatch between HardDecision ({cand.alphabet_digest}) "
            f"and StateStaticInput ({static_s.alphabet_digest}).",
            related_ids={"state_id": topo_s.state_id},
        )
    if topo_s.state_id not in cand.state_chain_seqs:
        _raise_error(
            ErrorCode.CONTRACT,
            "features.validate",
            f"State {topo_s.state_id!r} missing from HardDecision.discrete_candidate.state_chain_seqs.",
            related_ids={"state_id": topo_s.state_id},
        )
    raw_chain_seqs = cand.state_chain_seqs[topo_s.state_id]
    state_lig_digests = cand.ligand_digests.get(topo_s.state_id, {})

    protein_seqs: dict[ChainId, str] = {}
    for cspec in topo_s.chains:
        if cspec.kind == "protein":
            assert cspec.residue_span is not None
            expected_len = cspec.residue_span[1] - cspec.residue_span[0]
            if cspec.chain_id not in raw_chain_seqs:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "features.validate",
                    f"Protein chain {cspec.chain_id!r} missing from candidate state_chain_seqs[{topo_s.state_id!r}].",
                    related_ids={"state_id": topo_s.state_id, "chain_id": cspec.chain_id},
                )
            seq = raw_chain_seqs[cspec.chain_id]
            if not isinstance(seq, str) or len(seq) != expected_len:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "features.validate",
                    f"Protein chain {cspec.chain_id!r} candidate sequence length {len(seq) if isinstance(seq, str) else type(seq).__name__} "
                    f"!= expected {expected_len}.",
                    related_ids={"state_id": topo_s.state_id, "chain_id": cspec.chain_id},
                )
            for pos, ch in enumerate(seq):
                if ch not in AA_ONE_TO_THREE:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "features.validate",
                        f"HardDecision protein chain {cspec.chain_id!r} contains non-standard AA {ch!r} "
                        f"at pos {pos}; real hard candidate must use only the 20 standard amino acids "
                        "(never X placeholders).",
                        related_ids={"state_id": topo_s.state_id, "chain_id": cspec.chain_id},
                    )
            protein_seqs[cspec.chain_id] = seq
        else:
            assert cspec.ligand_spec is not None
            if cspec.chain_id in state_lig_digests:
                if state_lig_digests[cspec.chain_id] != cspec.ligand_spec.ligand_digest:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "features.validate",
                        f"Ligand digest mismatch for chain {cspec.chain_id!r} in state {topo_s.state_id!r}.",
                        related_ids={"state_id": topo_s.state_id, "chain_id": cspec.chain_id},
                    )
    return protein_seqs


def _ligand_identity_key(
    cspec: ChainSpec,
    af3_cid: str,
    static_s: StateStaticInput,
    topo_s: StateTopologyMap,
) -> str:
    """Compute AF3 ``,.join(all_tokens.res_name[chain])`` identity key for a ligand chain.

    Exact parity with AF3 ``_compute_asym_entity_and_sym_id`` (`model/features.py:154`):
    - Single-component CCD/userCCD: ``ccd_id`` repeated ``num_ligand_tokens`` times.
    - SMILES ligand: ``LIG_{af3_cid}`` repeated ``num_ligand_tokens`` times
      (matches ``folding_input.Input.to_structure`` naming so distinct SMILES
      chains receive distinct ``entity_id`` just like official AF3).
    - Multi-component CCD/userCCD: exact per-token component ``res_name`` sequence
      after AF3 atom layout construction (handles bonded leaving-atom drops).
    """
    assert cspec.ligand_spec is not None
    lig = cspec.ligand_spec
    t0, t1 = cspec.token_span
    n_tok = t1 - t0
    if lig.kind == "smiles":
        return ",".join([f"LIG_{af3_cid}"] * n_tok)
    if len(lig.ccd_ids) == 1:
        return ",".join([lig.ccd_ids[0]] * n_tok)

    # Multi-component CCD/userCCD ligand: derive exact per-token res_name sequence via AF3 layout.
    scoped_ccd = ScopedCcd(user_ccd=static_s.user_ccd_mmcif)
    opts = static_s.af3_pipeline_options
    drop_leaving = bool(opts.get("drop_ligand_leaving_atoms", True))
    fix_glycans = bool(opts.get("fix_standalone_glycans", False))
    chain_bonds = [
        pair
        for pair in static_s.bonded_atom_pairs
        if pair[0][0] == cspec.chain_id and pair[1][0] == cspec.chain_id
    ]
    _, _, all_tokens, _, _, _, _ = build_af3_cleaned_and_tokenized(
        state_id=topo_s.state_id,
        chain_entries=[(cspec.chain_id, af3_cid, "ligand", None, lig)],
        bonded_atom_pairs=chain_bonds,
        scoped_ccd=scoped_ccd,
        drop_missing_sequence=False,
        drop_ligand_leaving_atoms=drop_leaving,
        fix_standalone_glycans=fix_glycans,
    )
    if all_tokens.shape[0] != n_tok:
        _raise_error(
            ErrorCode.INTERNAL,
            "features.identity",
            f"Multi-component ligand {cspec.chain_id!r} token count {all_tokens.shape[0]} != {n_tok}.",
            related_ids={"state_id": topo_s.state_id, "chain_id": cspec.chain_id},
        )
    return ",".join(str(x) for x in all_tokens.res_name.tolist())


def make_step_masks(static_masks: StateMasks, atom_map: StepAtomMap) -> StateMasks:
    """Build step-specific ``StateMasks`` with an independent readonly host ``atom_valid_mask``.

    Derives ``atom_valid_mask = (concrete atom_map.atom_to_token >= 0)`` as a fresh,
    read-only host boolean NumPy array of shape ``(atom_map.atom_bucket,)`` on every
    call. Never leaves ``atom_valid_mask`` as ``None`` and never reuses any stale
    ``static_masks.atom_valid_mask`` from prior steps. Must be called outside JAX
    tracing on concrete host arrays.
    """
    if not isinstance(static_masks, StateMasks):
        _raise_error(
            ErrorCode.CONTRACT,
            "features.masks",
            f"static_masks must be a StateMasks instance, got {type(static_masks).__name__}.",
        )
    if not isinstance(atom_map, StepAtomMap):
        _raise_error(
            ErrorCode.CONTRACT,
            "features.masks",
            f"atom_map must be a StepAtomMap instance, got {type(atom_map).__name__}.",
        )
    if isinstance(atom_map.atom_to_token, jax.core.Tracer):
        _raise_error(
            ErrorCode.CONTRACT,
            "features.masks",
            "atom_map.atom_to_token must be a concrete host array, not a JAX Tracer; "
            "call make_step_masks before differentiation.",
        )
    atom_to_token = np.asarray(atom_map.atom_to_token, dtype=np.int32)
    if atom_to_token.ndim != 1 or atom_to_token.shape != (atom_map.atom_bucket,):
        _raise_error(
            ErrorCode.CONTRACT,
            "features.masks",
            f"atom_to_token shape {atom_to_token.shape} != ({atom_map.atom_bucket},).",
        )
    atom_valid = freeze_readonly_array(atom_to_token >= 0, dtype=bool)
    active_count = int(np.sum(atom_valid))
    if active_count != atom_map.num_active_atoms:
        _raise_error(
            ErrorCode.CONTRACT,
            "features.masks",
            f"Active atom count {active_count} != StepAtomMap.num_active_atoms={atom_map.num_active_atoms}.",
        )
    if active_count > 0:
        if not bool(np.all(atom_valid[:active_count])):
            _raise_error(
                ErrorCode.CONTRACT,
                "features.masks",
                "Active atoms in atom_to_token must form a contiguous prefix [0, num_active_atoms).",
            )
        token_valid_np = np.asarray(static_masks.token_valid_mask, dtype=bool)
        num_tokens = int(token_valid_np.shape[0])
        active_tokens = atom_to_token[:active_count]
        if bool(np.any(active_tokens < 0)) or bool(np.any(active_tokens >= num_tokens)):
            _raise_error(
                ErrorCode.CONTRACT,
                "features.masks",
                f"Active entries in atom_to_token must lie within [0, {num_tokens}).",
            )
    if active_count < atom_map.atom_bucket:
        padded_tail = atom_to_token[active_count:]
        if bool(np.any(padded_tail != -1)):
            _raise_error(
                ErrorCode.CONTRACT,
                "features.masks",
                "Padded slots [num_active_atoms, atom_bucket) in atom_to_token must all be -1.",
            )
    return StateMasks(
        editable_residue_mask=_ensure_readonly_array(static_masks.editable_residue_mask, dtype=bool),
        fixed_residue_mask=_ensure_readonly_array(static_masks.fixed_residue_mask, dtype=bool),
        msa_homolog_mask=_ensure_readonly_array(static_masks.msa_homolog_mask, dtype=bool),
        template_residue_mask=_ensure_readonly_array(static_masks.template_residue_mask, dtype=bool),
        protein_token_mask=_ensure_readonly_array(static_masks.protein_token_mask, dtype=bool),
        ligand_token_mask=_ensure_readonly_array(static_masks.ligand_token_mask, dtype=bool),
        designable_token_mask=_ensure_readonly_array(static_masks.designable_token_mask, dtype=bool),
        token_valid_mask=_ensure_readonly_array(static_masks.token_valid_mask, dtype=bool),
        pair_valid_mask=_ensure_readonly_array(static_masks.pair_valid_mask, dtype=bool),
        atom_valid_mask=atom_valid,
    )


def with_step_atom_mask(masks_s: StateMasks, atom_map_s: StepAtomMap) -> StateMasks:
    """Backward-compatible alias for :func:`make_step_masks`."""
    return make_step_masks(masks_s, atom_map_s)


def _identity_depends_on_editable_hard_seq(
    topo_s: StateTopologyMap,
    editable_residue_mask: np.ndarray,
) -> bool:
    """Return True iff editable protein mutations can alter AF3 ``ModelIdentityFeatures``.

    Conservative check:
    - Single protein chain with no other protein chains and no single-residue
      standard-AA ligand cannot change ``entity_id``/``sym_id`` under sequence edits.
    - Any state with >= 2 protein chains where at least one residue is editable
      can undergo sequence merge/split across steps, so ``model_identity_from_hard_seq``
      MUST be declared (no false global analyticity).
    """
    if not bool(np.any(editable_residue_mask)):
        return False
    protein_chains = [c for c in topo_s.chains if c.kind == "protein"]
    if len(protein_chains) >= 2:
        return True
    # Degenerate check: 1-residue editable protein chain + 1-component ligand whose CCD is a std AA.
    if len(protein_chains) == 1:
        p = protein_chains[0]
        assert p.residue_span is not None
        p_len = p.residue_span[1] - p.residue_span[0]
        for c in topo_s.chains:
            if c.kind == "ligand" and c.ligand_spec is not None and c.ligand_spec.kind in ("ccd", "user_ccd"):
                if (c.token_span[1] - c.token_span[0]) == p_len and all(
                    code in _STANDARD_AA_THREE_SET for code in c.ligand_spec.ccd_ids
                ):
                    return True
    return False


# ---------------------------------------------------------------------------
# FeatureStrategy Implementation
# ---------------------------------------------------------------------------

_REF_CONFORMER_LOCK = threading.Lock()
_REF_MOL_CACHE: OrderedDict[tuple[str, str, str], tuple[Any, Any, Any]] = OrderedDict()
_REF_MOL_CACHE_MAXSIZE = 512
_REF_CONFORMER_CACHE: OrderedDict[tuple[Any, ...], tuple[tuple[tuple[str, int, int, np.ndarray, int], ...], np.ndarray]] = OrderedDict()
_REF_CONFORMER_CACHE_MAXSIZE = 4096


def _compute_ref_structure_bit_exact(
    *,
    all_token_atoms_layout: Any,
    ccd: Any,
    padding_shapes: Any,
    chemical_components_data: Any,
    random_state: np.random.RandomState,
    ref_max_modified_date: Any,
    conformer_max_iterations: int | None,
    external_env_digest: str,
    user_ccd_mmcif: str | None,
) -> Any:
    """Bit-exact equivalent of ``af3_features.RefStructure.compute_features``.

    Preserves exact sequential ``random_state.randint(1, 1 << 31)`` draws and
    ``af3_features.random_augmentation(pos, random_state)`` order while memoizing
    deterministic RDKit ETKDG conformer generation keyed by
    ``(external_env_digest, user_ccd_digest, res_name, conformer_random_seed,
    conformer_max_iterations, ref_max_modified_date)``.
    Never mutates external ``alphafold3`` module globals; non-CCD / SMILES /
    failed-mol entries fall through verbatim to unmodified ``af3_features.get_reference``.
    """
    from alphafold3.data.tools import rdkit_utils  # noqa: PLC0415

    user_ccd_digest = (
        hashlib.sha256(user_ccd_mmcif.encode("utf-8")).hexdigest()
        if user_ccd_mmcif
        else ""
    )
    padded_shape = (padding_shapes.num_tokens, all_token_atoms_layout.shape[1])
    result = {
        "positions": np.zeros((*padded_shape, 3), "float32"),
        "mask": np.zeros(padded_shape, "bool"),
        "element": np.zeros(padded_shape, "int32"),
        "charge": np.zeros(padded_shape, "float32"),
        "atom_name_chars": np.zeros((*padded_shape, 4), "int32"),
        "ref_space_uid": np.zeros((*padded_shape,), "int32"),
    }

    default_blank = af3_features._DEFAULT_BLANK_REF
    conformations: dict[tuple[Any, Any], dict[str, Any]] = {}
    ref_space_uids: dict[tuple[Any, Any], int] = {}

    def _get_ref_fast(res_name: str) -> dict[str, Any]:
        ccd_cif = ccd.get(res_name)
        if not ccd_cif:
            conf, _, _ = af3_features.get_reference(
                res_name=res_name,
                chemical_components_data=chemical_components_data,
                ccd=ccd,
                random_state=random_state,
                ref_max_modified_date=ref_max_modified_date,
                conformer_max_iterations=conformer_max_iterations,
            )
            return conf

        mkey = (external_env_digest, user_ccd_digest, res_name)
        with _REF_CONFORMER_LOCK:
            mol_entry = _REF_MOL_CACHE.get(mkey)
            if mol_entry is not None:
                _REF_MOL_CACHE.move_to_end(mkey)
        if mol_entry is None:
            mol = None
            try:
                mol = rdkit_utils.mol_from_ccd_cif(ccd_cif, remove_hydrogens=False)
            except rdkit_utils.MolFromMmcifError:
                mol = None
            mol_entry = (mol, None, None)
            with _REF_CONFORMER_LOCK:
                _REF_MOL_CACHE[mkey] = mol_entry
                _REF_MOL_CACHE.move_to_end(mkey)
                while len(_REF_MOL_CACHE) > _REF_MOL_CACHE_MAXSIZE:
                    _REF_MOL_CACHE.popitem(last=False)
        mol = mol_entry[0]
        if mol is None:
            conf, _, _ = af3_features.get_reference(
                res_name=res_name,
                chemical_components_data=chemical_components_data,
                ccd=ccd,
                random_state=random_state,
                ref_max_modified_date=ref_max_modified_date,
                conformer_max_iterations=conformer_max_iterations,
            )
            return conf

        conformer_random_seed = int(random_state.randint(1, 1 << 31))
        ckey = (
            external_env_digest,
            user_ccd_digest,
            res_name,
            conformer_random_seed,
            conformer_max_iterations,
            ref_max_modified_date,
        )
        with _REF_CONFORMER_LOCK:
            cached = _REF_CONFORMER_CACHE.get(ckey)
            if cached is not None:
                _REF_CONFORMER_CACHE.move_to_end(ckey)
        if cached is None:
            conformer = rdkit_utils.get_random_conformer(
                mol=mol,
                random_seed=conformer_random_seed,
                max_iterations=conformer_max_iterations,
                logging_name=res_name,
            )
            if conformer is not None:
                atom_names = []
                elements = []
                charges = []
                pos_list = []
                for idx_a, atom in enumerate(mol.GetAtoms()):
                    atom_names.append(atom.GetProp("atom_name"))
                    elements.append(atom.GetAtomicNum())
                    charges.append(atom.GetFormalCharge())
                    coords = conformer.GetAtomPosition(idx_a)
                    pos_list.append([coords.x, coords.y, coords.z])
                pos_raw = np.array(pos_list, dtype=np.float32)
            else:
                atom_names = list(ccd_cif["_chem_comp_atom.atom_id"])
                charges = list(ccd_cif["_chem_comp_atom.charge"])
                type_symbols = ccd_cif["_chem_comp_atom.type_symbol"]
                elements = [
                    af3_features.periodic_table.ATOMIC_NUMBER.get(et.capitalize(), 0)
                    for et in type_symbols
                ]
                pos_raw = af3_features._get_reference_positions_from_ccd_cif(
                    ccd_cif=ccd_cif,
                    ref_max_modified_date=ref_max_modified_date,
                    logging_name=res_name,
                )
            pos_raw.setflags(write=False)
            meta_list = []
            seen_first_idx: dict[str, int] = {}
            for idx_a, aname in enumerate(atom_names):
                if aname not in seen_first_idx:
                    seen_first_idx[aname] = idx_a
            for aname in atom_names:
                first_idx = seen_first_idx[aname]
                ch = 0 if charges[first_idx] == "?" else int(charges[first_idx])
                chars = af3_features._pad_to(
                    np.array([ord(c) - 32 for c in aname], dtype=int), (4,)
                )
                chars.setflags(write=False)
                meta_list.append((aname, elements[first_idx], ch, chars, first_idx))
            cached = (tuple(meta_list), pos_raw)  # type: ignore[assignment]
            with _REF_CONFORMER_LOCK:
                _REF_CONFORMER_CACHE[ckey] = cached
                _REF_CONFORMER_CACHE.move_to_end(ckey)
                while len(_REF_CONFORMER_CACHE) > _REF_CONFORMER_CACHE_MAXSIZE:
                    _REF_CONFORMER_CACHE.popitem(last=False)

        meta_tuple, pos_raw = cached
        pos = af3_features.random_augmentation(pos_raw, random_state)
        feats: dict[str, Any] = {}
        for aname, elem, ch, chars, first_idx in meta_tuple:
            feats[aname] = {
                "positions": pos[first_idx],
                "mask": 1,
                "element": elem,
                "charge": ch,
                "atom_name_chars": chars,
            }
        return feats

    for idx in np.ndindex(all_token_atoms_layout.shape):
        chain_id = all_token_atoms_layout.chain_id[idx]
        res_id = all_token_atoms_layout.res_id[idx]
        res_name = all_token_atoms_layout.res_name[idx]
        atom_name = all_token_atoms_layout.atom_name[idx]
        cr_key = (chain_id, res_id)
        if not atom_name:
            ref = default_blank
        else:
            if cr_key not in conformations:
                conformations[cr_key] = _get_ref_fast(res_name)
            conformation = conformations[cr_key]
            ref = conformation.get(atom_name, default_blank)
        result["positions"][idx] = ref["positions"]
        result["mask"][idx] = ref["mask"]
        result["element"][idx] = ref["element"]
        result["charge"][idx] = ref["charge"]
        result["atom_name_chars"][idx] = ref["atom_name_chars"]
        if cr_key not in ref_space_uids:
            ref_space_uids[cr_key] = len(ref_space_uids)
        result["ref_space_uid"][idx] = ref_space_uids[cr_key]

    return af3_features.RefStructure(**result)


class FeatureStrategy:
    """Prepare features with ``dynamic_argmax`` and ``fixed_x`` on equal footing."""

    def __init__(self, *, accelerate_ref_conformers: bool = False) -> None:
        self.accelerate_ref_conformers = bool(accelerate_ref_conformers)


    def build_model_identity(
        self,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        hard_decision: HardDecision,
    ) -> ModelIdentityFeatures:
        """Compute per-step AF3 ``(asym_id, entity_id, sym_id)`` from complete real hard chains.

        NEVER uses ``fixed_x`` ``X`` placeholders for chain identity grouping.
        Follows AF3 ``_compute_asym_entity_and_sym_id`` (`model/features.py:128-173`)
        strictly, supporting dynamic chain merging and splitting across steps.
        """
        protein_seqs = _extract_validated_state_protein_seqs(static_s, topo_s, hard_decision)
        af3_chain_ids = resolve_af3_chain_ids(topo_s.chains)

        token_bucket = static_s.token_bucket
        asym_id_arr = np.zeros((token_bucket,), dtype=np.int32)
        entity_id_arr = np.zeros((token_bucket,), dtype=np.int32)
        sym_id_arr = np.zeros((token_bucket,), dtype=np.int32)

        seq_to_entity_sym: dict[str, tuple[int, int]] = {}
        for asym_idx, cspec in enumerate(topo_s.chains, start=1):
            t0, t1 = cspec.token_span
            if cspec.kind == "protein":
                real_seq = protein_seqs[cspec.chain_id]
                seq_key = ",".join(AA_ONE_TO_THREE[ch] for ch in real_seq)
            else:
                seq_key = _ligand_identity_key(
                    cspec=cspec,
                    af3_cid=af3_chain_ids[cspec.chain_id],
                    static_s=static_s,
                    topo_s=topo_s,
                )

            if seq_key not in seq_to_entity_sym:
                entity_id = len(seq_to_entity_sym) + 1
                sym_id = 1
            else:
                entity_id, prev_sym = seq_to_entity_sym[seq_key]
                sym_id = prev_sym + 1
            seq_to_entity_sym[seq_key] = (entity_id, sym_id)

            asym_id_arr[t0:t1] = asym_idx
            entity_id_arr[t0:t1] = entity_id
            sym_id_arr[t0:t1] = sym_id

        asym_id_arr = freeze_readonly_array(asym_id_arr, dtype=np.int32)
        entity_id_arr = freeze_readonly_array(entity_id_arr, dtype=np.int32)
        sym_id_arr = freeze_readonly_array(sym_id_arr, dtype=np.int32)
        identity_digest = _hash_arrays(
            {
                "asym_id": asym_id_arr,
                "entity_id": entity_id_arr,
                "sym_id": sym_id_arr,
            },
            extra={"version": SCHEMA_VERSION, "token_bucket": token_bucket},
        )
        return ModelIdentityFeatures(
            asym_id=asym_id_arr,
            entity_id=entity_id_arr,
            sym_id=sym_id_arr,
            token_bucket=token_bucket,
            identity_digest=identity_digest,
        )

    def prepare_atom_map(
        self,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        hard_decision: HardDecision,
        mode: AtomicFeatureMode,
        cache: Any | None = None,
        *,
        accelerate_ref_conformers: bool | None = None,
    ) -> StepAtomMap:
        """Build or retrieve ``StepAtomMap`` pre-trace using concrete host arrays.

        - ``fixed_x``: replaces editable protein residues with CCD ``UNK`` (``X``),
          runs structure cleaning with ``drop_missing_sequence=False`` so all-``X``
          chains are preserved, and caches cross-step independently of editable hard
          sequence mutations.
        - ``dynamic_argmax``: builds complete real hard-chain atoms and sequential
          ``RandomState(static_s.feature_seed)`` conformers, keyed by
          ``state_hard_seq_digest`` (never reuses RNG conformers across mutated
          hard sequences).
        """
        if mode not in ("dynamic_argmax", "fixed_x"):
            _raise_error(
                ErrorCode.CONFIG,
                "features.prepare_atom_map",
                f"Unsupported atomic_feature_mode {mode!r}; expected dynamic_argmax or fixed_x.",
                related_ids={"state_id": topo_s.state_id},
            )

        protein_seqs = _extract_validated_state_protein_seqs(static_s, topo_s, hard_decision)
        fixed_protein_aa = np.asarray(static_s.fixed_protein_aa, dtype=np.int32)

        # Build sequence strings for AF3 atomic carrier construction.
        carrier_seqs: dict[ChainId, str] = {}
        for cspec in topo_s.chains:
            if cspec.kind != "protein":
                continue
            assert cspec.residue_span is not None
            r0, r1 = cspec.residue_span
            real_seq = protein_seqs[cspec.chain_id]
            if mode == "dynamic_argmax":
                carrier_seqs[cspec.chain_id] = real_seq
            else:
                chain_fixed = fixed_protein_aa[r0:r1]
                carrier_seqs[cspec.chain_id] = "".join(
                    "X" if int(chain_fixed[i]) == -1 else real_seq[i]
                    for i in range(r1 - r0)
                )

        # Atom-map cache key (never includes output atom_map_digest).
        if mode == "fixed_x":
            fixed_carrier_digest = sha256_canonical_json({
                c.chain_id: carrier_seqs[c.chain_id]
                for c in topo_s.chains
                if c.kind == "protein"
            })
            cache_key: tuple[Any, ...] = (
                static_s.static_digest,
                topo_s.topology_digest,
                static_s.external_env_digest,
                static_s.feature_seed,
                "fixed_x",
                fixed_carrier_digest,
            )
        else:
            state_hard_seq_digest = sha256_canonical_json({
                c.chain_id: protein_seqs[c.chain_id]
                for c in topo_s.chains
                if c.kind == "protein"
            })
            cache_key = (
                static_s.static_digest,
                topo_s.topology_digest,
                static_s.external_env_digest,
                static_s.feature_seed,
                "dynamic_argmax",
                state_hard_seq_digest,
            )

        if cache is not None:
            if isinstance(cache, StepAtomMapCache):
                hit = cache.lookup(cache_key)
                if hit is not None:
                    return hit
            elif cache_key in cache:
                cached_val = cache[cache_key]
                frozen_val = _ensure_readonly_step_atom_map(cached_val)
                if frozen_val is not cached_val:
                    cache[cache_key] = frozen_val
                return frozen_val

        # Cache miss: construct AF3 atomic features using non-mutating ScopedCcd.
        scoped_ccd = ScopedCcd(user_ccd=static_s.user_ccd_mmcif)
        af3_chain_ids = resolve_af3_chain_ids(topo_s.chains)
        opts = static_s.af3_pipeline_options
        drop_leaving = bool(opts.get("drop_ligand_leaving_atoms", True))
        fix_glycans = bool(opts.get("fix_standalone_glycans", False))
        conformer_max_iters = opts.get("conformer_max_iterations", None)
        ref_date_raw = opts.get("ref_max_modified_date", None)
        ref_max_modified_date = (
            datetime.date.fromisoformat(ref_date_raw)
            if isinstance(ref_date_raw, str)
            else ref_date_raw
        )

        chain_entries: list[tuple[str, str, str, str | None, LigandSpec | None]] = []
        for cspec in topo_s.chains:
            af3_cid = af3_chain_ids[cspec.chain_id]
            if cspec.kind == "protein":
                chain_entries.append((
                    cspec.chain_id,
                    af3_cid,
                    "protein",
                    carrier_seqs[cspec.chain_id],
                    None,
                ))
            else:
                chain_entries.append((
                    cspec.chain_id,
                    af3_cid,
                    "ligand",
                    None,
                    cspec.ligand_spec,
                ))

        # CRITICAL: fixed_x sets drop_missing_sequence=False so all-X chains are NOT dropped!
        drop_missing_sequence = mode == "dynamic_argmax"
        (
            cleaned_struc,
            _flat_output_layout,
            all_tokens,
            all_token_atoms_layout,
            _standard_token_idxs,
            _polymer_ligand_bonds,
            ligand_ligand_bonds,
        ) = build_af3_cleaned_and_tokenized(
            state_id=topo_s.state_id,
            chain_entries=chain_entries,  # type: ignore[arg-type]
            bonded_atom_pairs=static_s.bonded_atom_pairs,
            scoped_ccd=scoped_ccd,
            drop_missing_sequence=drop_missing_sequence,
            drop_ligand_leaving_atoms=drop_leaving,
            fix_standalone_glycans=fix_glycans,
        )

        if all_tokens.shape[0] != topo_s.num_tokens:
            _raise_error(
                ErrorCode.CONTRACT,
                "features.prepare_atom_map",
                f"Atomic layout produced {all_tokens.shape[0]} tokens != static topology "
                f"num_tokens={topo_s.num_tokens} in state {topo_s.state_id!r}.",
                related_ids={"state_id": topo_s.state_id},
            )

        padding_shapes = af3_features.PaddingShapes(
            num_tokens=static_s.token_bucket,
            msa_size=static_s.background_msa.msa_bucket,
            num_chains=1000,
            num_templates=int(np.asarray(static_s.templates.aatype).shape[0]),
            num_atoms=static_s.atom_bucket,
        )

        # Compute flat atom_to_token (padded shape (atom_bucket,), inactive=-1) & spans.
        dense_atom_mask_unpadded = all_token_atoms_layout.atom_name.astype(bool)
        atoms_per_token = np.sum(dense_atom_mask_unpadded, axis=1, dtype=np.int32)
        num_active_atoms = int(np.sum(atoms_per_token))
        if num_active_atoms > static_s.atom_bucket:
            _raise_error(
                ErrorCode.CONTRACT,
                "features.prepare_atom_map",
                f"Active atom count {num_active_atoms} exceeds atom_bucket={static_s.atom_bucket} "
                f"in state {topo_s.state_id!r}.",
                related_ids={"state_id": topo_s.state_id},
            )

        atom_to_token = np.full((static_s.atom_bucket,), -1, dtype=np.int32)
        if num_active_atoms > 0:
            atom_to_token[:num_active_atoms] = np.repeat(
                np.arange(topo_s.num_tokens, dtype=np.int32), atoms_per_token
            )
        token_atom_ends = np.cumsum(atoms_per_token, dtype=np.int32)
        token_atom_starts = token_atom_ends - atoms_per_token
        token_atom_spans = np.stack([token_atom_starts, token_atom_ends], axis=-1).astype(np.int32)
        chain_atom_spans: dict[ChainId, tuple[int, int]] = {}
        for cspec in topo_s.chains:
            t0, t1 = cspec.token_span
            chain_atom_spans[cspec.chain_id] = (
                int(token_atom_starts[t0]),
                int(token_atom_ends[t1 - 1]),
            )

        # AF3 AtomCrossAtt, PredictedStructureInfo, and sequential-RNG RefStructure.
        batch_atom_cross_att = af3_features.AtomCrossAtt.compute_features(
            all_token_atoms_layout=all_token_atoms_layout,
            queries_subset_size=_ATOM_CROSS_ATT_QUERIES_SUBSET_SIZE,
            keys_subset_size=_ATOM_CROSS_ATT_KEYS_SUBSET_SIZE,
            padding_shapes=padding_shapes,
        )
        batch_pred_info = af3_features.PredictedStructureInfo.compute_features(
            all_tokens=all_tokens,
            all_token_atoms_layout=all_token_atoms_layout,
            padding_shapes=padding_shapes,
        )
        chem_comp_data = af3_struc_ccd.populate_missing_ccd_data(
            ccd=scoped_ccd,
            chemical_components_data=cleaned_struc.chemical_components_data,
            populate_pdbx_smiles=True,
        )
        # Sequential AF3 RandomState seeded from state feature_seed (matches WholePdbPipeline).
        ref_rng = np.random.RandomState(seed=int(static_s.feature_seed))
        use_fast_ref = (
            self.accelerate_ref_conformers
            if accelerate_ref_conformers is None
            else bool(accelerate_ref_conformers)
        )
        try:
            if use_fast_ref:
                batch_ref_structure = _compute_ref_structure_bit_exact(
                    all_token_atoms_layout=all_token_atoms_layout,
                    ccd=scoped_ccd,
                    padding_shapes=padding_shapes,
                    chemical_components_data=chem_comp_data,
                    random_state=ref_rng,
                    ref_max_modified_date=ref_max_modified_date,
                    conformer_max_iterations=conformer_max_iters,
                    external_env_digest=static_s.external_env_digest,
                    user_ccd_mmcif=static_s.user_ccd_mmcif,
                )
            else:
                batch_ref_structure, _ = af3_features.RefStructure.compute_features(
                    all_token_atoms_layout=all_token_atoms_layout,
                    ccd=scoped_ccd,
                    padding_shapes=padding_shapes,
                    chemical_components_data=chem_comp_data,
                    random_state=ref_rng,
                    ref_max_modified_date=ref_max_modified_date,
                    conformer_max_iterations=conformer_max_iters,
                    ligand_ligand_bonds=ligand_ligand_bonds,
                )
        finally:
            # RDKit embedding can replace SIGINT at the OS level without
            # updating Python's handler table. Reinstall the current callable.
            if threading.current_thread() is threading.main_thread():
                handler = signal.getsignal(signal.SIGINT)
                if callable(handler):
                    signal.signal(signal.SIGINT, handler)

        atom_to_token = freeze_readonly_array(atom_to_token, dtype=np.int32)
        token_atom_spans = freeze_readonly_array(token_atom_spans, dtype=np.int32)
        ref_pos = freeze_readonly_array(batch_ref_structure.positions, dtype=np.float32)
        ref_mask = freeze_readonly_array(batch_ref_structure.mask, dtype=bool)
        ref_element = freeze_readonly_array(batch_ref_structure.element, dtype=np.int32)
        ref_charge = freeze_readonly_array(batch_ref_structure.charge, dtype=np.float32)
        ref_atom_name_chars = freeze_readonly_array(batch_ref_structure.atom_name_chars, dtype=np.int32)
        ref_space_uid = freeze_readonly_array(batch_ref_structure.ref_space_uid, dtype=np.int32)
        pred_dense_atom_mask = freeze_readonly_array(batch_pred_info.atom_mask, dtype=bool)

        if not (bool(np.all(np.isfinite(ref_pos))) and bool(np.all(np.isfinite(ref_charge)))):
            _raise_error(
                ErrorCode.EXECUTION,
                "features.prepare_atom_map",
                f"Non-finite values in AF3 RefStructure for state {topo_s.state_id!r}.",
                related_ids={"state_id": topo_s.state_id},
            )

        af3_atom_feats = AF3AtomFeatures(
            ref_pos=ref_pos,
            ref_mask=ref_mask,
            ref_element=ref_element,
            ref_charge=ref_charge,
            ref_atom_name_chars=ref_atom_name_chars,
            ref_space_uid=ref_space_uid,
            pred_dense_atom_mask=pred_dense_atom_mask,
            token_atoms_to_queries=_to_gather_info_arrays(batch_atom_cross_att.token_atoms_to_queries),
            tokens_to_queries=_to_gather_info_arrays(batch_atom_cross_att.tokens_to_queries),
            tokens_to_keys=_to_gather_info_arrays(batch_atom_cross_att.tokens_to_keys),
            queries_to_keys=_to_gather_info_arrays(batch_atom_cross_att.queries_to_keys),
            queries_to_token_atoms=_to_gather_info_arrays(batch_atom_cross_att.queries_to_token_atoms),
        )

        atom_map_digest = _hash_arrays(
            {
                "atom_to_token": atom_to_token,
                "token_atom_spans": token_atom_spans,
                "ref_pos": ref_pos,
                "ref_mask": ref_mask,
                "ref_element": ref_element,
                "ref_charge": ref_charge,
                "ref_atom_name_chars": ref_atom_name_chars,
                "ref_space_uid": ref_space_uid,
                "pred_dense_atom_mask": pred_dense_atom_mask,
                "t2q_idxs": np.asarray(af3_atom_feats.token_atoms_to_queries.gather_idxs),
                "t2q_mask": np.asarray(af3_atom_feats.token_atoms_to_queries.gather_mask),
                "q2k_idxs": np.asarray(af3_atom_feats.queries_to_keys.gather_idxs),
                "q2k_mask": np.asarray(af3_atom_feats.queries_to_keys.gather_mask),
                "q2ta_idxs": np.asarray(af3_atom_feats.queries_to_token_atoms.gather_idxs),
                "q2ta_mask": np.asarray(af3_atom_feats.queries_to_token_atoms.gather_mask),
            },
            extra={
                "version": SCHEMA_VERSION,
                "state_id": topo_s.state_id,
                "atomic_feature_mode": mode,
                "token_bucket": static_s.token_bucket,
                "atom_bucket": static_s.atom_bucket,
                "num_active_atoms": num_active_atoms,
                "feature_seed": static_s.feature_seed,
                "external_env_digest": static_s.external_env_digest,
                "chain_atom_spans": {k: list(v) for k, v in sorted(chain_atom_spans.items())},
            },
        )

        step_atom_map = StepAtomMap(
            atom_to_token=atom_to_token,
            token_atom_spans=token_atom_spans,
            chain_atom_spans=chain_atom_spans,
            token_bucket=static_s.token_bucket,
            atom_bucket=static_s.atom_bucket,
            num_active_atoms=num_active_atoms,
            atomic_feature_mode=mode,
            feature_seed=static_s.feature_seed,
            external_env_digest=static_s.external_env_digest,
            atom_map_digest=atom_map_digest,
            af3_atom_features=af3_atom_feats,
        )
        if cache is not None:
            cache[cache_key] = step_atom_map
        return step_atom_map

    def assemble_step_features(
        self,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        masks_s: StateMasks,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        binding_s: StateSeqBinding,
        aa_alphabet: tuple[str, ...],
        mode: AtomicFeatureMode,
        rep_params: SeqRepresentationParams,
    ) -> StateStepFeatures:
        """Assemble in-trace ``StateStepFeatures`` (JIT/VJP trace-safe, without host-side tracer inspection).

        Reorders ``binding_s.{token_seq, msa_query_seq, profile_seq}`` from
        ``aa_alphabet`` to canonical AF3 order once via zero-arithmetic exact index
        gather (no matmul / no TF32 mantissa truncation in forward or VJP),
        preserves ``binding_s.token_seq.dtype`` (supports ``float64`` and ``float32``),
        enforces AF3 padding parity, preserves ``stop_gradient`` on fixed sites and
        disabled gradient switches, and emits conservative ``DiffDeclaration``.
        """
        # Host-only static metadata consistency checks (without inspecting JAX tracers).
        if not (static_s.state_id == topo_s.state_id == binding_s.state_id):
            _raise_error(
                ErrorCode.CONTRACT,
                "features.assemble",
                f"state_id mismatch: static={static_s.state_id!r}, topo={topo_s.state_id!r}, "
                f"binding={binding_s.state_id!r}.",
            )
        if atom_map_s.atomic_feature_mode != mode:
            _raise_error(
                ErrorCode.CONTRACT,
                "features.assemble",
                f"StepAtomMap.atomic_feature_mode={atom_map_s.atomic_feature_mode!r} != requested mode={mode!r}.",
                related_ids={"state_id": topo_s.state_id},
            )
        if not (static_s.token_bucket == atom_map_s.token_bucket == identity_s.token_bucket):
            _raise_error(
                ErrorCode.CONTRACT,
                "features.assemble",
                f"token_bucket mismatch: static={static_s.token_bucket}, "
                f"atom_map={atom_map_s.token_bucket}, identity={identity_s.token_bucket}.",
                related_ids={"state_id": topo_s.state_id},
            )

        validated_alpha = validate_aa_alphabet(aa_alphabet)
        alpha_digest = compute_alphabet_digest(validated_alpha)
        if static_s.alphabet_digest and alpha_digest != static_s.alphabet_digest:
            _raise_error(
                ErrorCode.CONTRACT,
                "features.assemble",
                f"aa_alphabet digest {alpha_digest} != StateStaticInput.alphabet_digest {static_s.alphabet_digest}.",
                related_ids={"state_id": topo_s.state_id},
            )

        token_bucket = static_s.token_bucket
        num_tokens = topo_s.num_tokens
        num_residues = topo_s.num_residues

        tok_seq_in = jnp.asarray(binding_s.token_seq)
        qry_seq_in = jnp.asarray(binding_s.msa_query_seq)
        prf_seq_in = jnp.asarray(binding_s.profile_seq)
        seq_dtype = tok_seq_in.dtype

        expected_seq_shape = (num_residues, AF3_NUM_STANDARD_AA)
        for ch_name, ch_arr in (
            ("token_seq", tok_seq_in),
            ("msa_query_seq", qry_seq_in),
            ("profile_seq", prf_seq_in),
        ):
            if ch_arr.shape != expected_seq_shape:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "features.assemble",
                    f"binding_s.{ch_name} shape {ch_arr.shape} != {expected_seq_shape}.",
                    related_ids={"state_id": topo_s.state_id},
                )

        # Bijective alphabet index maps (validated_alpha is strictly a bijection of the 20 standard AAs).
        # perm_idx_np[i] = AF3 channel for aa_alphabet[i]; inv_perm_tuple[j] = aa_alphabet index for AF3 channel j.
        perm_idx_np = np.asarray(alphabet_to_af3_permutation(validated_alpha), dtype=np.int32)

        editable_res_np = np.asarray(masks_s.editable_residue_mask, dtype=bool)
        fixed_res_aa_np = np.asarray(static_s.fixed_protein_aa, dtype=np.int32)
        res_to_tok_np = np.asarray(topo_s.residue_to_token, dtype=np.int32)
        ligand_tok_np = np.asarray(masks_s.ligand_token_mask, dtype=bool)

        # Build static AF3 one-hot for fixed residues (constant, stop_gradient).
        fixed_af3_20_np = np.zeros((num_residues, AF3_NUM_STANDARD_AA), dtype=np.float64)
        if num_residues > 0:
            fixed_mask_np = ~editable_res_np
            fixed_indices_alpha = fixed_res_aa_np[fixed_mask_np]
            if np.any(fixed_indices_alpha < 0) or np.any(fixed_indices_alpha >= AF3_NUM_STANDARD_AA):
                _raise_error(
                    ErrorCode.CONTRACT,
                    "features.assemble",
                    f"Invalid fixed_protein_aa entry on non-editable site in state {topo_s.state_id!r}.",
                    related_ids={"state_id": topo_s.state_id},
                )
            fixed_indices_af3 = perm_idx_np[fixed_indices_alpha]
            fixed_pos = np.where(fixed_mask_np)[0]
            fixed_af3_20_np[fixed_pos, fixed_indices_af3] = 1.0

        editable_res_jnp = jnp.asarray(editable_res_np, dtype=jnp.bool_)
        fixed_af3_20_jnp = jax.lax.stop_gradient(jnp.asarray(fixed_af3_20_np, dtype=seq_dtype))
        res_to_tok_jnp = jnp.asarray(res_to_tok_np, dtype=jnp.int32)

        # Reorder binding channels to AF3 canonical 20-AA order without floating-point arithmetic.
        # Avoids matmul/dot_general (which runs in 10-bit TF32 outside default_matmul_precision="highest").
        if validated_alpha == AA_ALPHABET_AF3:
            tok_proj_20 = tok_seq_in
            qry_proj_20 = qry_seq_in
            prf_proj_20 = prf_seq_in
        else:
            inv_perm_idx = jnp.asarray(af3_to_alphabet_permutation(validated_alpha), dtype=jnp.int32)
            tok_proj_20 = jnp.take(tok_seq_in, inv_perm_idx, axis=-1, unique_indices=True)
            qry_proj_20 = jnp.take(qry_seq_in, inv_perm_idx, axis=-1, unique_indices=True)
            prf_proj_20 = jnp.take(prf_seq_in, inv_perm_idx, axis=-1, unique_indices=True)

        tok_af3_20 = jnp.where(editable_res_jnp[:, None], tok_proj_20, fixed_af3_20_jnp)

        if not rep_params.msa_query_grad:
            qry_proj_20 = jax.lax.stop_gradient(qry_proj_20)
        qry_af3_20 = jnp.where(editable_res_jnp[:, None], qry_proj_20, jnp.zeros_like(fixed_af3_20_jnp))

        if not rep_params.profile_grad:
            prf_proj_20 = jax.lax.stop_gradient(prf_proj_20)
        prf_af3_20 = jnp.where(editable_res_jnp[:, None], prf_proj_20, fixed_af3_20_jnp)

        # 1. Token aatype_feat: (token_bucket, 31)
        #    - Padded (~token_mask): one_hot(0, 31) (exact AF3 _pad_to(..., 0) parity)
        #    - Ligand: one_hot(20, 31) (UNK)
        #    - Protein: [tok_af3_20, 0..0]
        aatype_base_np = np.zeros((token_bucket, AF3_NUM_POLYMER_TYPES), dtype=np.float64)
        aatype_base_np[:, 0] = 1.0  # padding default: one_hot(0, 31)
        if num_tokens > 0 and np.any(ligand_tok_np):
            lig_positions = np.where(ligand_tok_np)[0]
            aatype_base_np[lig_positions, 0] = 0.0
            aatype_base_np[lig_positions, AF3_UNK_AA_IDX] = 1.0
        aatype_feat = jax.lax.stop_gradient(jnp.asarray(aatype_base_np, dtype=seq_dtype))
        if num_residues > 0:
            tok_af3_31 = jnp.concatenate(
                [tok_af3_20, jnp.zeros((num_residues, AF3_NUM_POLYMER_TYPES - AF3_NUM_STANDARD_AA), dtype=seq_dtype)],
                axis=-1,
            )
            aatype_feat = aatype_feat.at[res_to_tok_jnp, :].set(tok_af3_31)

        # 2. MSA query channel msa_query_seq_32: (token_bucket, 32)
        #    - Editable protein tokens: [qry_af3_20, 0..0]
        #    - Fixed / ligand / padded: 0.0 (AF3Adapter injects strictly on is_query_cell & editable_token_mask)
        msa_query_seq_32 = jnp.zeros((token_bucket, AF3_NUM_POLYMER_TYPES + 1), dtype=seq_dtype)
        if num_residues > 0:
            qry_af3_32 = jnp.concatenate(
                [qry_af3_20, jnp.zeros((num_residues, (AF3_NUM_POLYMER_TYPES + 1) - AF3_NUM_STANDARD_AA), dtype=seq_dtype)],
                axis=-1,
            )
            msa_query_seq_32 = msa_query_seq_32.at[res_to_tok_jnp, :].set(qry_af3_32)

        # 3. MSA profile: (token_bucket, 31)
        #    - Protein: (prf_af3_31 + static_homolog_profile_counts) / effective_unpaired_depth
        #    - Ligand: (0 + one_hot(21, 31)) / 1.0 == one_hot(21, 31)
        #    - Padded: (0 + 0) / 1.0 == 0.0
        bg_msa = static_s.background_msa
        static_hom_counts = jax.lax.stop_gradient(
            jnp.asarray(bg_msa.static_homolog_profile_counts, dtype=seq_dtype)
        )
        eff_depth = jax.lax.stop_gradient(
            jnp.asarray(bg_msa.effective_unpaired_depth, dtype=seq_dtype)
        )
        query_profile_31 = jnp.zeros((token_bucket, AF3_NUM_POLYMER_TYPES), dtype=seq_dtype)
        if num_residues > 0:
            prf_af3_31 = jnp.concatenate(
                [prf_af3_20, jnp.zeros((num_residues, AF3_NUM_POLYMER_TYPES - AF3_NUM_STANDARD_AA), dtype=seq_dtype)],
                axis=-1,
            )
            query_profile_31 = query_profile_31.at[res_to_tok_jnp, :].set(prf_af3_31)
        profile = (query_profile_31 + static_hom_counts) / eff_depth[:, None]

        # Padded editable_token_mask: (token_bucket,) bool
        editable_token_mask_np = np.zeros((token_bucket,), dtype=bool)
        if num_residues > 0:
            editable_token_mask_np[res_to_tok_np] = editable_res_np
        editable_token_mask_np.setflags(write=False)

        # Conservative DiffDeclaration reflecting ONLY actually active routes.
        has_editable = bool(np.any(editable_res_np))
        detached_branches: list[str] = []
        if has_editable:
            if mode == "dynamic_argmax":
                detached_branches.append("atomic_features_dynamic_argmax")
            if _identity_depends_on_editable_hard_seq(topo_s, editable_res_np):
                detached_branches.append("model_identity_from_hard_seq")
            if not rep_params.msa_query_grad:
                detached_branches.append("msa_query_grad_disabled")
            if not rep_params.profile_grad:
                detached_branches.append("profile_grad_disabled")

        feature_decl = (
            DiffDeclaration(diff_kind="detached", detached_branches=tuple(detached_branches))
            if detached_branches
            else DiffDeclaration(diff_kind="analytic")
        )
        combined_decl = aggregate_diff_declarations([binding_s.diff_declaration, feature_decl])

        return StateStepFeatures(
            state_id=topo_s.state_id,
            aatype_feat=aatype_feat,
            residue_index=static_s.residue_index,
            token_index=static_s.token_index,
            token_mask=static_s.token_mask_padded,
            editable_token_mask=editable_token_mask_np,
            num_tokens=num_tokens,
            token_bucket=token_bucket,
            msa_static_rows=bg_msa.static_rows,
            msa_mask=bg_msa.msa_mask,
            deletion_matrix=bg_msa.deletion_matrix,
            is_query_cell=bg_msa.is_query_cell,
            msa_query_seq_32=msa_query_seq_32,
            profile=profile,
            deletion_mean=bg_msa.static_deletion_mean,
            num_alignments=bg_msa.num_alignments,
            templates=static_s.templates,
            bonds=static_s.bonds,
            topology_digest=topo_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            atomic_feature_mode=mode,
            seq_rep_mode=rep_params.mode,
            msa_query_grad=rep_params.msa_query_grad,
            profile_grad=rep_params.profile_grad,
            msa_sampling=bg_msa.msa_sampling,
            msa_selection_digest=bg_msa.msa_selection_digest,
            diff_declaration=combined_decl,
        )
