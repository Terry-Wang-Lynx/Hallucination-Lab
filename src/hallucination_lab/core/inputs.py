"""Input validation, four-axis topology, frozen background MSA, templates, and bonds.

Implements Tier 0 ``InputPrepare`` for Hallucination Lab (PR1 4.1, 4.3, 4.4;
core contracts §1–§2 and frozen background MSA semantics).

Upstream Attribution & License Notice:
    Selected MSA pairing/deduplication/cropping/merging, template featurization,
    structure cleaning, and bond-layout routines in this module are adapted from
    AlphaFold 3 (commit ``b2f3d45fbfcacc5183bd5345d15df93571b8437f``):
    - ``alphafold3/model/features.py``
    - ``alphafold3/model/msa_pairing.py``
    - ``alphafold3/model/merging_features.py``
    - ``alphafold3/model/pipeline/pipeline.py``
    - ``alphafold3/model/pipeline/structure_cleaning.py``
    - ``alphafold3/constants/chemical_components.py``
    Copyright 2024 DeepMind Technologies Limited.
    Licensed under the Apache License, Version 2.0
    (http://www.apache.org/licenses/LICENSE-2.0).

    Upstream AlphaFold 3 source files remain strictly read-only and are NEVER
    globally monkeypatched. All PR1-specific behavior (non-mutating scoped CCD,
    zero-leakage pre-pairing MSA column masking, exact ``is_query_cell``
    provenance, per-chain isolated templates, non-dropping of short chains
    ``len <= 4``, and strict bond-endpoint validation) lives inside this package.
"""

from __future__ import annotations

import bisect
from collections import ChainMap
from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import functools
import hashlib
import itertools
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import alphafold3
from alphafold3 import structure as af3_structure
from alphafold3.constants import chemical_components as af3_ccd
from alphafold3.constants import mmcif_names
from alphafold3.cpp import cif_dict
from alphafold3.data import msa_features as af3_msa_features
from alphafold3.data import parsers as af3_parsers
from alphafold3.data import templates as af3_templates
from alphafold3.data.tools import rdkit_utils
from alphafold3.model import data3 as af3_data3
from alphafold3.model import data_constants as af3_data_constants
from alphafold3.model import features as af3_features
from alphafold3.model.atom_layout import atom_layout as af3_atom_layout
from alphafold3.model.pipeline import inter_chain_bonds as af3_inter_chain_bonds
from alphafold3.model.pipeline import structure_cleaning as af3_structure_cleaning
from alphafold3.structure import chemical_components as af3_struc_ccd
from alphafold3.structure import mmcif as af3_mmcif
import numpy as np
from rdkit import Chem

from hallucination_lab.contracts import (
    AF3BondArrays,
    AF3TemplateArrays,
    BusinessEntityId,
    ChainId,
    ChainSpec,
    DesignBinding,
    DesignSpace,
    DesignVars,
    Diagnostic,
    ErrorCode,
    FIXED_MSA_SELECTION_DERIVATION,
    FrozenBackgroundMSA,
    GatherInfoArrays,
    HallucinationLabError,
    LigandSpec,
    MsaSamplingMode,
    PrecisionPolicy,
    PreparedProblem,
    ReferenceStructure,
    SCHEMA_VERSION,
    StateId,
    StateMasks,
    StateStaticInput,
    StateTopologyMap,
    VALID_MSA_SAMPLING_MODES,
    VarId,
    derive_fixed_msa_seed,
    freeze_json_value,
    sha256_canonical_json,
)
from hallucination_lab.core.alphabet import (
    AA_ALPHABET_AF3,
    AA_ONE_TO_THREE,
    AF3_AA_TO_INDEX,
    AF3_GAP_IDX,
    AF3_NUM_POLYMER_TYPES,
    AF3_NUM_STANDARD_AA,
    compute_alphabet_digest,
    validate_aa_alphabet,
)

# Mandatory user-provided CCD keys (matching alphafold3/common/folding_input.py:922-941).
_MANDATORY_USER_CCD_KEYS: tuple[str, ...] = (
    "_chem_comp.id",
    "_chem_comp.name",
    "_chem_comp.type",
    "_chem_comp.formula",
    "_chem_comp.mon_nstd_parent_comp_id",
    "_chem_comp.pdbx_synonyms",
    "_chem_comp.formula_weight",
    "_chem_comp_atom.comp_id",
    "_chem_comp_atom.atom_id",
    "_chem_comp_atom.type_symbol",
    "_chem_comp_atom.charge",
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal",
    "_chem_comp_atom.pdbx_model_Cartn_y_ideal",
    "_chem_comp_atom.pdbx_model_Cartn_z_ideal",
    "_chem_comp_bond.atom_id_1",
    "_chem_comp_bond.atom_id_2",
    "_chem_comp_bond.value_order",
    "_chem_comp_bond.pdbx_aromatic_flag",
)

_WATER_CCD_CODES: frozenset[str] = frozenset({"HOH", "DOD"})
_MAX_STD_AA_HEAVY_ATOMS_WITH_OXT: int = 15  # TRP (14) + C-term OXT (1)
_ATOM_CROSS_ATT_QUERIES_SUBSET_SIZE: int = 32
_ATOM_CROSS_ATT_KEYS_SUBSET_SIZE: int = 128
_AF3_AVERAGE_ATOMS_PER_TOKEN: int = 24
_AF3_MAX_ATOMS_PER_TOKEN: int = 24


def _raise_error(
    code: ErrorCode,
    phase: str,
    message: str,
    *,
    field: str | None = None,
    impact: str = "Input preparation aborted.",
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


def _hash_arrays(arrays: Mapping[str, np.ndarray], extra: Mapping[str, Any] | None = None) -> str:
    h = hashlib.sha256()
    if extra is not None:
        h.update(sha256_canonical_json(extra).encode("ascii"))
    for key in sorted(arrays):
        arr = np.ascontiguousarray(arrays[key])
        h.update(key.encode("utf-8"))
        h.update(b":")
        h.update(str(arr.dtype).encode("ascii"))
        h.update(b":")
        h.update(str(arr.shape).encode("ascii"))
        h.update(b":")
        h.update(arr.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Non-mutating Scoped CCD & External Environment Digest
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _base_ccd_readonly() -> tuple[Mapping[str, Mapping[str, Sequence[str]]], Path]:
    """Load AF3 base CCD once with user_ccd=None so its cached dict is never mutated."""
    base = af3_ccd.Ccd(user_ccd=None)
    return MappingProxyType(base._dict), Path(base._ccd_pickle_path)  # pylint: disable=protected-access


def _parse_and_validate_user_ccd(user_ccd: str) -> dict[str, dict[str, Sequence[str]]]:
    """Parse and validate a userCCD mmCIF string against AF3 mandatory keys."""
    if not isinstance(user_ccd, str) or not user_ccd.strip():
        _raise_error(
            ErrorCode.CONTRACT,
            "input_prepare.user_ccd",
            "user_ccd_mmcif must be a non-empty CIF string.",
        )
    try:
        parsed = cif_dict.parse_multi_data_cif(user_ccd)
    except Exception as exc:
        _raise_error(
            ErrorCode.CONTRACT,
            "input_prepare.user_ccd",
            f"Failed to parse user_ccd_mmcif as multi-block CIF: {exc}",
        )
    if not parsed:
        _raise_error(
            ErrorCode.CONTRACT,
            "input_prepare.user_ccd",
            "user_ccd_mmcif contains zero CIF data blocks.",
        )
    out: dict[str, dict[str, Sequence[str]]] = {}
    for comp_name, comp_cif in parsed.items():
        d = comp_cif.to_dict()
        missing = sorted(set(_MANDATORY_USER_CCD_KEYS) - set(d.keys()))
        if missing:
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.user_ccd",
                f"userCCD component {comp_name!r} is missing mandatory keys: {missing}.",
                related_ids={"component": comp_name},
            )
        out[comp_name] = d
    return out


class ScopedCcd(af3_ccd.Ccd):
    """Non-mutating AF3 Ccd subclass isolating per-state ``user_ccd`` via ChainMap.

    Upstream ``alphafold3.constants.chemical_components.Ccd.__init__`` updates
    the process-global cached dict returned by ``_load_ccd_pickle_cached`` in
    place when ``user_ccd`` is provided. ``ScopedCcd`` avoids mutating that
    shared dict while preserving full ``isinstance(..., Ccd)`` and ``__hash__``
    compatibility with AF3 helpers and ``component_name_to_info`` caching.
    """

    def __init__(self, user_ccd: str | None = None) -> None:
        base_map, pickle_path = _base_ccd_readonly()
        self._ccd_pickle_path = pickle_path
        if user_ccd is not None:
            user_cifs = _parse_and_validate_user_ccd(user_ccd)
            self._dict = ChainMap(user_cifs, base_map)
        else:
            self._dict = base_map


@functools.lru_cache(maxsize=1)
def _base_external_env_info() -> dict[str, Any]:
    """Compute path-free cryptographic identity of AF3/CCD/RDKit/NumPy environment."""
    _, ccd_path = _base_ccd_readonly()
    with ccd_path.open("rb") as f:
        ccd_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    rdkit_ver = getattr(Chem, "__version__", None)
    if rdkit_ver is None:
        import rdkit  # noqa: PLC0415
        rdkit_ver = getattr(rdkit, "__version__", "unknown")
    try:
        import jax  # noqa: PLC0415
        jax_ver = getattr(jax, "__version__", "unknown")
    except Exception:
        jax_ver = "unavailable"
    af3_ver = getattr(alphafold3, "__version__", "unknown")
    return {
        "af3_version": str(af3_ver),
        "ccd_pickle_sha256": ccd_sha256,
        "rdkit_version": str(rdkit_ver),
        "numpy_version": str(np.__version__),
        "jax_version": str(jax_ver),
    }


def compute_external_env_digest(user_ccd_mmcif: str | None = None) -> str:
    """Compute deterministic digest binding external CCD/RDKit/AF3/NumPy/userCCD."""
    payload = dict(_base_external_env_info())
    payload["user_ccd_sha256"] = (
        hashlib.sha256(user_ccd_mmcif.encode("utf-8")).hexdigest()
        if user_ccd_mmcif is not None
        else None
    )
    return sha256_canonical_json(payload)


def merge_user_ccd_mmcifs(
    state_user_ccd: str | None,
    ligands: Sequence[LigandSpec],
) -> str | None:
    """Merge state-level and ligand-level ``user_ccd_mmcif`` strings safely.

    Identical duplicate definitions of the same component ID are deduplicated;
    conflicting definitions for the same component ID raise ``CONTRACT``.
    """
    blocks: list[str] = []
    if state_user_ccd is not None:
        blocks.append(state_user_ccd)
    for lig in ligands:
        if lig.user_ccd_mmcif is not None:
            blocks.append(lig.user_ccd_mmcif)
    if not blocks:
        return None

    seen_components: dict[str, dict[str, Sequence[str]]] = {}
    unique_raw_blocks: list[str] = []
    seen_raw: set[str] = set()
    for raw in blocks:
        parsed = _parse_and_validate_user_ccd(raw)
        for comp_id, comp_dict in parsed.items():
            if comp_id in seen_components:
                if seen_components[comp_id] != comp_dict:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.user_ccd",
                        f"Conflicting userCCD definitions supplied for component {comp_id!r}.",
                        related_ids={"component": comp_id},
                    )
            else:
                seen_components[comp_id] = comp_dict
        stripped = raw.strip()
        if stripped not in seen_raw:
            seen_raw.add(stripped)
            unique_raw_blocks.append(stripped)
    return "\n".join(unique_raw_blocks) + "\n"


# ---------------------------------------------------------------------------
# Public Input Specification Dataclasses
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class TemplateInputSpec:
    """Custom structural template specification for one protein chain (PR1 4.4)."""

    mmcif: str
    query_to_template_map: Mapping[int, int]

    def __post_init__(self) -> None:
        if not isinstance(self.mmcif, str) or not self.mmcif.strip():
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.template",
                "Template mmcif must be a non-empty string.",
            )
        if not isinstance(self.query_to_template_map, Mapping):
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.template",
                "query_to_template_map must be a Mapping[int, int].",
            )
        frozen_map: dict[int, int] = {}
        for q_idx, t_idx in self.query_to_template_map.items():
            if (
                not isinstance(q_idx, int)
                or isinstance(q_idx, bool)
                or not isinstance(t_idx, int)
                or isinstance(t_idx, bool)
            ):
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.template",
                    f"Template mapping indices must be int, got ({q_idx!r}, {t_idx!r}).",
                )
            if q_idx < 0 or t_idx < 0:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.template",
                    f"Template mapping indices must be >= 0, got ({q_idx}, {t_idx}).",
                )
            frozen_map[q_idx] = t_idx
        object.__setattr__(self, "query_to_template_map", MappingProxyType(frozen_map))

    @classmethod
    def from_indices(
        cls,
        mmcif: str,
        query_indices: Sequence[int],
        template_indices: Sequence[int],
    ) -> TemplateInputSpec:
        """Construct from AF3 JSON ``queryIndices`` and ``templateIndices`` lists."""
        if len(query_indices) != len(template_indices):
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.template",
                f"query_indices ({len(query_indices)}) and template_indices "
                f"({len(template_indices)}) must have equal length.",
            )
        if len(set(query_indices)) != len(query_indices):
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.template",
                "Duplicate query_indices in template mapping.",
            )
        return cls(
            mmcif=mmcif,
            query_to_template_map=dict(zip(query_indices, template_indices, strict=True)),
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class ProteinChainInput:
    """Input specification for a single standard-20-AA protein chain."""

    chain_id: ChainId
    business_entity_id: BusinessEntityId | None = None
    copy_index: int = 1
    sequence: str | None = None
    length: int | None = None
    fixed_residues: Mapping[int, str] | None = None
    unpaired_msa: str = ""
    paired_msa: str = ""
    homolog_site_mask: Sequence[bool] | None = None
    templates: Sequence[TemplateInputSpec] = ()
    ptms: Sequence[Any] = ()
    chain_type: str = "protein"

    def __post_init__(self) -> None:
        if not isinstance(self.chain_id, str) or not self.chain_id:
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.chain",
                f"chain_id must be a non-empty str, got {self.chain_id!r}.",
            )
        if self.chain_type != "protein":
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.chain",
                f"Unsupported chain_type {self.chain_type!r} for chain {self.chain_id!r}; "
                "PR1 supports only standard protein and given ligand chains.",
                related_ids={"chain_id": self.chain_id},
            )
        if self.ptms:
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.chain",
                f"Protein modifications/PTMs are not supported in PR1 (chain {self.chain_id!r}).",
                related_ids={"chain_id": self.chain_id},
            )
        if not isinstance(self.copy_index, int) or isinstance(self.copy_index, bool) or self.copy_index < 1:
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.chain",
                f"copy_index must be >= 1, got {self.copy_index!r}.",
                related_ids={"chain_id": self.chain_id},
            )
        if self.sequence is not None:
            if not isinstance(self.sequence, str) or len(self.sequence) == 0:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.chain",
                    f"Protein chain {self.chain_id!r} sequence must be non-empty.",
                    related_ids={"chain_id": self.chain_id},
                )
            if self.length is not None and self.length != len(self.sequence):
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.chain",
                    f"Protein chain {self.chain_id!r} length={self.length} != len(sequence)={len(self.sequence)}.",
                    related_ids={"chain_id": self.chain_id},
                )
            for pos, ch in enumerate(self.sequence):
                if ch not in AA_ONE_TO_THREE:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.chain",
                        f"Unsupported amino acid {ch!r} at chain {self.chain_id!r} position {pos}; "
                        "PR1 supports only the 20 standard amino acids.",
                        related_ids={"chain_id": self.chain_id},
                    )
            object.__setattr__(self, "length", len(self.sequence))
        else:
            if not isinstance(self.length, int) or isinstance(self.length, bool) or self.length <= 0:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.chain",
                    f"Protein chain {self.chain_id!r} requires non-empty sequence or positive length.",
                    related_ids={"chain_id": self.chain_id},
                )
        if self.fixed_residues is not None:
            frozen_fixed: dict[int, str] = {}
            for pos, ch in self.fixed_residues.items():
                if not isinstance(pos, int) or isinstance(pos, bool) or not (0 <= pos < self.length):
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.chain",
                        f"fixed_residues index {pos!r} out of range [0, {self.length}) on chain {self.chain_id!r}.",
                        related_ids={"chain_id": self.chain_id},
                    )
                if not isinstance(ch, str) or ch not in AA_ONE_TO_THREE:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.chain",
                        f"Unsupported fixed residue {ch!r} at chain {self.chain_id!r} pos {pos}.",
                        related_ids={"chain_id": self.chain_id},
                    )
                if self.sequence is not None and self.sequence[pos] != ch:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.chain",
                        f"fixed_residues[{pos}]={ch!r} conflicts with sequence[{pos}]={self.sequence[pos]!r} "
                        f"on chain {self.chain_id!r}.",
                        related_ids={"chain_id": self.chain_id},
                    )
                frozen_fixed[pos] = ch
            object.__setattr__(self, "fixed_residues", MappingProxyType(frozen_fixed))
        if self.homolog_site_mask is not None:
            mask_tuple = tuple(bool(x) for x in self.homolog_site_mask)
            if len(mask_tuple) != self.length:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.msa",
                    f"homolog_site_mask length {len(mask_tuple)} != chain length {self.length} "
                    f"for chain {self.chain_id!r}.",
                    related_ids={"chain_id": self.chain_id},
                )
            object.__setattr__(self, "homolog_site_mask", mask_tuple)
        if self.unpaired_msa is None:
            object.__setattr__(self, "unpaired_msa", "")
        if self.paired_msa is None:
            object.__setattr__(self, "paired_msa", "")
        if not isinstance(self.unpaired_msa, str) or not isinstance(self.paired_msa, str):
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.msa",
                f"unpaired_msa and paired_msa must be A3M strings for chain {self.chain_id!r}.",
                related_ids={"chain_id": self.chain_id},
            )
        object.__setattr__(self, "templates", tuple(self.templates))


@dataclasses.dataclass(frozen=True, kw_only=True)
class LigandChainInput:
    """Input specification for a single given small-molecule ligand chain."""

    chain_id: ChainId
    ligand_spec: LigandSpec
    business_entity_id: BusinessEntityId | None = None
    copy_index: int = 1
    chain_type: str = "ligand"

    def __post_init__(self) -> None:
        if not isinstance(self.chain_id, str) or not self.chain_id:
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.ligand",
                f"Ligand chain_id must be a non-empty str, got {self.chain_id!r}.",
            )
        if self.chain_type != "ligand":
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.ligand",
                f"Unsupported chain_type {self.chain_type!r} for ligand {self.chain_id!r}.",
                related_ids={"chain_id": self.chain_id},
            )
        if not isinstance(self.ligand_spec, LigandSpec):
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.ligand",
                f"ligand_spec must be a LigandSpec for chain {self.chain_id!r}.",
                related_ids={"chain_id": self.chain_id},
            )
        if not isinstance(self.copy_index, int) or isinstance(self.copy_index, bool) or self.copy_index < 1:
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.ligand",
                f"copy_index must be >= 1, got {self.copy_index!r}.",
                related_ids={"chain_id": self.chain_id},
            )


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateInputSpec:
    """Input specification for one thermodynamic/structural state."""

    state_id: StateId
    chains: Sequence[ProteinChainInput | LigandChainInput]
    design_bindings: Sequence[DesignBinding] = ()
    bonded_atom_pairs: Sequence[tuple[tuple[str, int, str], tuple[str, int, str]]] = ()
    user_ccd_mmcif: str | None = None
    reference_structures: Mapping[str, ReferenceStructure] = dataclasses.field(default_factory=dict)
    need_msa_pairing: bool | None = None
    resolve_msa_overlaps: bool = True
    max_templates: int = 4
    msa_crop_size: int = 16384
    max_paired_sequence_per_species: int = 600
    token_buckets: Sequence[int] | None = None
    feature_seed: int | None = None
    conformer_max_iterations: int | None = None
    ref_max_modified_date: datetime.date | str | None = None
    drop_ligand_leaving_atoms: bool = True
    fix_standalone_glycans: bool = False


@dataclasses.dataclass(frozen=True, kw_only=True)
class ProblemInputSpec:
    """Complete multi-state / multi-chain / multi-ligand problem input specification."""

    states: Sequence[StateInputSpec]
    design_vars: Mapping[VarId, int] = dataclasses.field(default_factory=dict)
    aa_alphabet: Sequence[str] = AA_ALPHABET_AF3
    root_seed: int = 0
    init_mode: Literal["random", "sequence", "explicit"] = "random"
    init_vars: Mapping[VarId, Any] | None = None
    init_sequences: Mapping[VarId, str] | None = None
    init_std: float = 0.01
    init_sequence_logit: float = 5.0
    precision_policy: PrecisionPolicy = dataclasses.field(default_factory=PrecisionPolicy.native_af3)
    allow_zero_design_vars: bool = False
    msa_sampling: MsaSamplingMode = "af3"
    msa_num_msa: int = 1024


# ---------------------------------------------------------------------------
# Bucketing & AF3 Structure / Bond Builders (shared with core/features.py)
# ---------------------------------------------------------------------------

def calculate_bucket_size(num_tokens: int, buckets: Sequence[int] | None) -> int:
    """Calculate padded token bucket size matching AF3 ``pipeline.calculate_bucket_size``."""
    if num_tokens <= 0:
        _raise_error(
            ErrorCode.CONTRACT,
            "input_prepare.bucketing",
            f"num_tokens must be > 0, got {num_tokens}.",
        )
    if buckets is None:
        return int(num_tokens)
    bucket_list = [int(b) for b in buckets]
    if not bucket_list:
        _raise_error(
            ErrorCode.CONFIG,
            "input_prepare.bucketing",
            "token_buckets must be non-empty when provided.",
        )
    if not all(a < b for a, b in itertools.pairwise(bucket_list)):
        _raise_error(
            ErrorCode.CONFIG,
            "input_prepare.bucketing",
            f"token_buckets must be strictly increasing, got {bucket_list}.",
        )
    idx = bisect.bisect_left(bucket_list, num_tokens)
    if idx == len(bucket_list):
        return int(num_tokens)
    return int(bucket_list[idx])


def compute_conservative_atom_bucket(
    token_bucket: int,
    num_protein_residues: int,
    num_ligand_tokens: int,
) -> int:
    """Compute conservative AF3-aligned ``atom_bucket`` stable across sidechain mutations.

    Guarantees:
    - Multiple of 32 (``atom_cross_att_queries_subset_size``).
    - ``>= 128`` (``atom_cross_att_keys_subset_size``).
    - ``>= token_bucket * 24`` (matching AF3 ``WholePdbPipeline`` when ``token_bucket >= 6``).
    - ``>= 15 * num_protein_residues + num_ligand_tokens`` (worst-case all-TRP + OXT).
    """
    af3_target = token_bucket * _AF3_AVERAGE_ATOMS_PER_TOKEN
    worst_case = num_protein_residues * _MAX_STD_AA_HEAVY_ATOMS_WITH_OXT + num_ligand_tokens
    raw = max(af3_target, worst_case, _ATOM_CROSS_ATT_KEYS_SUBSET_SIZE)
    return int(
        math.ceil(raw / _ATOM_CROSS_ATT_QUERIES_SUBSET_SIZE)
        * _ATOM_CROSS_ATT_QUERIES_SUBSET_SIZE
    )


def freeze_readonly_array(
    arr: Any,
    *,
    dtype: Any | None = None,
) -> np.ndarray:
    """Return an independent C-contiguous read-only NumPy copy.

    Allocates a fresh buffer (``copy=True``) so caller-owned buffers cannot
    alias or mutate frozen Tier 0 / Tier 1a records, and clears ``WRITEABLE``
    so ordinary in-place writes raise ``ValueError``.
    """
    out = np.array(arr, dtype=dtype, copy=True, order="C")
    out.setflags(write=False)
    return out


def _to_gather_info_arrays(g: af3_atom_layout.GatherInfo) -> GatherInfoArrays:
    return GatherInfoArrays(
        gather_idxs=freeze_readonly_array(g.gather_idxs, dtype=np.int32),
        gather_mask=freeze_readonly_array(g.gather_mask, dtype=bool),
        input_shape=freeze_readonly_array(g.input_shape, dtype=np.int32),
    )


def _pad_to(arr: np.ndarray, shape: tuple[int | None, ...], **kwargs: Any) -> np.ndarray:
    """Pad array to target shape (adapted from AF3 ``model/features.py:69-102``)."""
    if arr.ndim != len(shape):
        raise ValueError(f"arr.ndim={arr.ndim} != len(shape)={len(shape)}.")
    pad_width: list[tuple[int, int]] = []
    for axis, width in enumerate(shape):
        if width is None:
            pad_width.append((0, 0))
        elif width >= arr.shape[axis]:
            pad_width.append((0, width - arr.shape[axis]))
        else:
            raise ValueError(f"Cannot pad axis {axis} from {arr.shape[axis]} to {width}.")
    return np.pad(arr, pad_width=pad_width, **kwargs)


def resolve_af3_chain_ids(chains: Sequence[ChainSpec]) -> dict[ChainId, str]:
    """Return deterministic reversible business ``chain_id -> af3_chain_id`` mapping.

    Uses ``ChainSpec.af3_chain_id`` when populated, else canonical reverse-spreadsheet
    ``A, B, ...`` in ``chains`` order.
    """
    mapping: dict[ChainId, str] = {}
    for idx, ch in enumerate(chains):
        af3_cid = ch.af3_chain_id if ch.af3_chain_id is not None else af3_mmcif.int_id_to_str_id(idx + 1)
        mapping[ch.chain_id] = af3_cid
    return mapping


def _extract_intra_ligand_bonds(
    all_tokens: af3_atom_layout.AtomLayout,
    scoped_ccd: ScopedCcd,
    chemical_components_data: af3_struc_ccd.ChemicalComponentsData,
    existing_ligand_ligand_bonds: af3_atom_layout.AtomLayout | None,
) -> af3_atom_layout.AtomLayout | None:
    """Extract deterministic intra-ligand covalent bonds matching AF3 ``RefStructure.compute_features``.

    Uses CCD bond tables for CCD/userCCD ligands and RDKit graph atom naming
    (without random 3D conformer generation) for SMILES ligands.
    """
    atom_names_all: list[np.ndarray] = []
    res_ids_all: list[np.ndarray] = []
    chain_ids_all: list[np.ndarray] = []
    seen_components: set[tuple[str, int]] = set()

    for tok_idx in range(all_tokens.shape[0]):
        chain_type = all_tokens.chain_type[tok_idx]
        if chain_type not in mmcif_names.NON_POLYMER_CHAIN_TYPES:
            continue
        cid = str(all_tokens.chain_id[tok_idx])
        rid = int(all_tokens.res_id[tok_idx])
        rname = str(all_tokens.res_name[tok_idx])
        if (cid, rid) in seen_components:
            continue
        seen_components.add((cid, rid))

        ccd_cif = scoped_ccd.get(rname)
        if ccd_cif is None:
            if (
                chemical_components_data.chem_comp
                and rname in chemical_components_data.chem_comp
                and chemical_components_data.chem_comp[rname].pdbx_smiles
            ):
                smiles_str = chemical_components_data.chem_comp[rname].pdbx_smiles
                mol = Chem.MolFromSmiles(smiles_str)
                if mol is None:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.ligand",
                        f"RDKit failed to parse SMILES {smiles_str!r} for ligand {rname!r}.",
                    )
                mol = Chem.AddHs(mol)
                mol = rdkit_utils.assign_atom_names_from_graph(mol)
                ccd_cif = rdkit_utils.mol_to_ccd_cif(mol, component_id="fake_cif")
            else:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.ligand",
                    f"No CCD entry or SMILES found for ligand component {rname!r}.",
                )

        from_atom = ccd_cif.get("_chem_comp_bond.atom_id_1", None)
        dest_atom = ccd_cif.get("_chem_comp_bond.atom_id_2", None)
        if from_atom is not None and dest_atom is not None and len(from_atom) > 0:
            pair_names = np.stack([from_atom, dest_atom], axis=1, dtype=object)
            atom_names_all.append(pair_names)
            res_ids_all.append(np.full_like(pair_names, rid, dtype=int))
            chain_ids_all.append(np.full_like(pair_names, cid, dtype=object))

    if not atom_names_all:
        return existing_ligand_ligand_bonds

    cat_names = np.concatenate(atom_names_all, axis=0)
    cat_rids = np.concatenate(res_ids_all, axis=0)
    cat_cids = np.concatenate(chain_ids_all, axis=0)
    if existing_ligand_ligand_bonds is not None:
        return af3_atom_layout.AtomLayout(
            atom_name=np.concatenate([existing_ligand_ligand_bonds.atom_name, cat_names], axis=0),
            chain_id=np.concatenate([existing_ligand_ligand_bonds.chain_id, cat_cids], axis=0),
            res_id=np.concatenate([existing_ligand_ligand_bonds.res_id, cat_rids], axis=0),
        )
    return af3_atom_layout.AtomLayout(
        atom_name=cat_names,
        chain_id=cat_cids,
        res_id=cat_rids,
    )


def build_af3_cleaned_and_tokenized(
    *,
    state_id: str,
    chain_entries: Sequence[tuple[str, str, Literal["protein", "ligand"], str | None, LigandSpec | None]],
    bonded_atom_pairs: Sequence[tuple[tuple[str, int, str], tuple[str, int, str]]],
    scoped_ccd: ScopedCcd,
    drop_missing_sequence: bool,
    drop_ligand_leaving_atoms: bool = True,
    fix_standalone_glycans: bool = False,
) -> tuple[
    af3_structure.Structure,
    af3_atom_layout.AtomLayout,
    af3_atom_layout.AtomLayout,
    af3_atom_layout.AtomLayout,
    np.ndarray,
    af3_atom_layout.AtomLayout | None,
    af3_atom_layout.AtomLayout | None,
]:
    """Construct AF3 Structure, clean, validate bond endpoints, and tokenize.

    Each element of ``chain_entries`` is:
        ``(business_chain_id, af3_chain_id, kind, protein_sequence_or_None, ligand_spec_or_None)``
    where ``protein_sequence_or_None`` may contain ``X`` under ``fixed_x``
    when ``drop_missing_sequence=False``.

    Validates all declared ``bonded_atom_pairs`` endpoints exist in the final
    post-cleaning ``flat_output_layout``; missing endpoints raise ``CONTRACT``
    instead of silently dropping bonds.
    """
    sequences: list[str] = []
    chain_types: list[str] = []
    seq_formats: list[af3_structure.SequenceFormat] = []
    af3_ids: list[str] = []
    business_to_idx: dict[str, int] = {}
    business_to_meta: dict[str, tuple[str, Literal["protein", "ligand"], int, LigandSpec | None]] = {}

    for idx, (biz_cid, af3_cid, kind, prot_seq, lig_spec) in enumerate(chain_entries):
        business_to_idx[biz_cid] = idx
        af3_ids.append(af3_cid)
        if kind == "protein":
            assert prot_seq is not None
            ccd_codes = [
                AA_ONE_TO_THREE[ch] if ch in AA_ONE_TO_THREE else "UNK"
                for ch in prot_seq
            ]
            sequences.append("(" + ")(".join(ccd_codes) + ")")
            chain_types.append(mmcif_names.PROTEIN_CHAIN)
            seq_formats.append(af3_structure.SequenceFormat.CCD_CODES)
            business_to_meta[biz_cid] = (af3_cid, "protein", len(prot_seq), None)
        else:
            assert lig_spec is not None
            if lig_spec.kind in ("ccd", "user_ccd"):
                for code in lig_spec.ccd_ids:
                    if code in _WATER_CCD_CODES:
                        _raise_error(
                            ErrorCode.CONTRACT,
                            "input_prepare.ligand",
                            f"Water component {code!r} on ligand {biz_cid!r} is not supported "
                            "(AF3 cleaning filters water chains).",
                            related_ids={"state_id": state_id, "chain_id": biz_cid},
                        )
                    if scoped_ccd.get(code) is None:
                        _raise_error(
                            ErrorCode.CONTRACT,
                            "input_prepare.ligand",
                            f"Unknown CCD component {code!r} on ligand {biz_cid!r}.",
                            related_ids={"state_id": state_id, "chain_id": biz_cid},
                        )
                sequences.append("(" + ")(".join(lig_spec.ccd_ids) + ")")
                if len(lig_spec.ccd_ids) == 1:
                    chain_types.append(mmcif_names.NON_POLYMER_CHAIN)
                else:
                    chain_types.append(mmcif_names.BRANCHED_CHAIN)
                seq_formats.append(af3_structure.SequenceFormat.CCD_CODES)
                business_to_meta[biz_cid] = (af3_cid, "ligand", len(lig_spec.ccd_ids), lig_spec)
            elif lig_spec.kind == "smiles":
                assert lig_spec.smiles is not None
                mol = Chem.MolFromSmiles(lig_spec.smiles)
                if mol is None or mol.GetNumHeavyAtoms() == 0:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.ligand",
                        f"Invalid or zero-heavy-atom SMILES {lig_spec.smiles!r} on ligand {biz_cid!r}.",
                        related_ids={"state_id": state_id, "chain_id": biz_cid},
                    )
                lig_name = f"LIG_{af3_cid}"
                if scoped_ccd.get(lig_name) is not None:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.ligand",
                        f"Generated SMILES component ID {lig_name!r} collides with CCD entry.",
                        related_ids={"state_id": state_id, "chain_id": biz_cid},
                    )
                sequences.append(f"{lig_name}:{lig_spec.smiles}")
                chain_types.append(mmcif_names.NON_POLYMER_CHAIN)
                seq_formats.append(af3_structure.SequenceFormat.LIGAND_SMILES)
                business_to_meta[biz_cid] = (af3_cid, "ligand", 1, lig_spec)
            else:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.ligand",
                    f"Unsupported ligand kind {lig_spec.kind!r} on chain {biz_cid!r}.",
                )

    # Validate and remap bonded_atom_pairs to AF3 0-based (chain_idx, res_idx_0based, atom_name)
    remapped_bonds: list[tuple[tuple[int, int, str], tuple[int, int, str]]] = []
    expected_af3_bond_endpoints: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []
    for pair_idx, (ep_a, ep_b) in enumerate(bonded_atom_pairs):
        kinds: list[str] = []
        remapped_ep: list[tuple[int, int, str]] = []
        af3_ep: list[tuple[str, int, str]] = []
        for ep in (ep_a, ep_b):
            biz_cid, res_1b, aname = ep
            if biz_cid not in business_to_meta:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.bonds",
                    f"bonded_atom_pairs[{pair_idx}] references unknown chain {biz_cid!r}.",
                    related_ids={"state_id": state_id},
                )
            af3_cid, kind, max_res, lig_spec = business_to_meta[biz_cid]
            if kind == "ligand" and lig_spec is not None and lig_spec.kind == "smiles":
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.bonds",
                    f"bonded_atom_pairs[{pair_idx}] references SMILES ligand {biz_cid!r}; "
                    "AF3 does not support covalent bonds on SMILES ligands (use userCCD instead).",
                    related_ids={"state_id": state_id, "chain_id": biz_cid},
                )
            if not (1 <= res_1b <= max_res):
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.bonds",
                    f"bonded_atom_pairs[{pair_idx}] res_id={res_1b} out of range [1, {max_res}] "
                    f"for chain {biz_cid!r}.",
                    related_ids={"state_id": state_id, "chain_id": biz_cid},
                )
            kinds.append(kind)
            remapped_ep.append((business_to_idx[biz_cid], res_1b - 1, aname))
            af3_ep.append((af3_cid, res_1b, aname))
        if kinds[0] == "protein" and kinds[1] == "protein":
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.bonds",
                f"bonded_atom_pairs[{pair_idx}] connects two protein chains; "
                "AF3 removes polymer-polymer bonds during structure cleaning.",
                related_ids={"state_id": state_id},
            )
        remapped_bonds.append((remapped_ep[0], remapped_ep[1]))
        expected_af3_bond_endpoints.append((af3_ep[0], af3_ep[1]))

    try:
        raw_struc = af3_structure.from_sequences_and_bonds(
            sequences=sequences,
            chain_types=chain_types,
            sequence_formats=seq_formats,
            chain_ids=af3_ids,
            bonded_atom_pairs=remapped_bonds or None,
            ccd=scoped_ccd,
            name=f"state_{state_id}",
            bond_type=mmcif_names.COVALENT_BOND,
            release_date=None,
        )
    except Exception as exc:
        _raise_error(
            ErrorCode.CONTRACT,
            "input_prepare.structure",
            f"AF3 structure construction failed for state {state_id!r}: {exc}",
            related_ids={"state_id": state_id},
        )

    cleaned_struc = af3_structure_cleaning.clean_structure(
        raw_struc,
        ccd=scoped_ccd,
        drop_non_standard_atoms=True,
        drop_missing_sequence=drop_missing_sequence,
        filter_waters=True,
        filter_hydrogens=True,
        filter_leaving_atoms=drop_ligand_leaving_atoms,
        only_glycan_ligands_for_leaving_atoms=True,
        covalent_bonds_only=True,
        remove_polymer_polymer_bonds=True,
        remove_bad_bonds=True,
        fix_standalone_glycans=fix_standalone_glycans,
    )
    if cleaned_struc.num_chains != len(chain_entries):
        _raise_error(
            ErrorCode.CONTRACT,
            "input_prepare.structure",
            f"AF3 structure cleaning altered chain count ({len(chain_entries)} -> {cleaned_struc.num_chains}) "
            f"in state {state_id!r}.",
            related_ids={"state_id": state_id},
        )

    polymer_ligand_bonds, ligand_ligand_bonds = (
        af3_inter_chain_bonds.get_polymer_ligand_and_ligand_ligand_bonds(
            cleaned_struc,
            only_glycan_ligands=False,
            allow_multiple_bonds_per_atom=True,
        )
    )
    if ligand_ligand_bonds is not None and not ligand_ligand_bonds.atom_name.size:
        ligand_ligand_bonds = None
    if polymer_ligand_bonds is not None and not polymer_ligand_bonds.atom_name.size:
        polymer_ligand_bonds = None

    _, flat_output_layout = af3_structure_cleaning.create_empty_output_struc_and_layout(
        struc=cleaned_struc,
        ccd=scoped_ccd,
        polymer_ligand_bonds=polymer_ligand_bonds,
        ligand_ligand_bonds=ligand_ligand_bonds,
        drop_ligand_leaving_atoms=drop_ligand_leaving_atoms,
        fix_standalone_glycans=fix_standalone_glycans,
    )

    # Strict post-atom-construction bond endpoint validation.
    if expected_af3_bond_endpoints:
        present_atoms = set(
            zip(
                flat_output_layout.chain_id.tolist(),
                flat_output_layout.res_id.tolist(),
                flat_output_layout.atom_name.tolist(),
                strict=True,
            )
        )
        for pair_idx, (ep_a, ep_b) in enumerate(expected_af3_bond_endpoints):
            for ep_side, ep in enumerate((ep_a, ep_b)):
                if ep not in present_atoms:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.bonds",
                        f"Declared bonded_atom_pairs[{pair_idx}][{ep_side}] endpoint {ep!r} "
                        "(business endpoint "
                        f"{bonded_atom_pairs[pair_idx][ep_side]!r}) is absent after actual atom "
                        f"construction in state {state_id!r} (e.g. removed leaving atom, hydrogen, "
                        "or incompatible sidechain/fixed_x backbone atom).",
                        related_ids={"state_id": state_id},
                    )
        expected_bond_count = len(expected_af3_bond_endpoints)
        actual_pl = 0 if polymer_ligand_bonds is None else int(polymer_ligand_bonds.shape[0])
        actual_ll = 0 if ligand_ligand_bonds is None else int(ligand_ligand_bonds.shape[0])
        if actual_pl + actual_ll != expected_bond_count:
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.bonds",
                f"Declared {expected_bond_count} covalent bond(s), but AF3 cleaning retained "
                f"{actual_pl + actual_ll} (polymer-ligand={actual_pl}, ligand-ligand={actual_ll}) "
                f"in state {state_id!r}; refusing silent bond drop.",
                related_ids={"state_id": state_id},
            )

    all_tokens, all_token_atoms_layout, standard_token_idxs = af3_features.tokenizer(
        flat_output_layout,
        ccd=scoped_ccd,
        max_atoms_per_token=_AF3_MAX_ATOMS_PER_TOKEN,
        flatten_non_standard_residues=True,
        logging_name=f"state_{state_id}",
    )
    return (
        cleaned_struc,
        flat_output_layout,
        all_tokens,
        all_token_atoms_layout,
        standard_token_idxs,
        polymer_ligand_bonds,
        ligand_ligand_bonds,
    )


# ---------------------------------------------------------------------------
# Frozen Background MSA Pipeline (with is_query_cell & zero-leakage mask)
# Adapted from AF3 model/features.py:429-675, model/msa_pairing.py,
# model/merging_features.py (Apache-2.0, Copyright 2024 DeepMind Technologies).
# ---------------------------------------------------------------------------

def _align_species(
    all_species: Sequence[str],
    chains_species_to_rows: Sequence[Mapping[str, np.ndarray]],
    min_hits_per_species: Mapping[str, int],
) -> np.ndarray:
    """Align MSA row indices by species matching AF3 ``msa_pairing._align_species``."""
    species_blocks: list[np.ndarray] = []
    for species in all_species:
        chain_row_indices: list[np.ndarray] = []
        min_msa_size = min_hits_per_species[species]
        for species_to_rows in chains_species_to_rows:
            if species not in species_to_rows:
                row_indices = np.full(min_msa_size, fill_value=-1, dtype=np.int32)
            else:
                row_indices = species_to_rows[species][:min_msa_size]
            chain_row_indices.append(row_indices)
        species_blocks.append(np.stack(chain_row_indices, axis=1))
    return np.concatenate(species_blocks, axis=0)


def _create_paired_features_with_provenance(
    chains: list[dict[str, Any]],
    *,
    max_paired_sequences: int,
    nonempty_chain_ids: set[str],
    max_hits_per_species: int,
) -> list[dict[str, Any]]:
    """Pair MSA rows across chains while propagating exact ``is_query_cell_all_seq``."""
    species_num_chains: dict[str, int] = {}
    chains_species_to_rows: list[dict[str, np.ndarray]] = []
    min_hits_per_species: dict[str, int] = {}

    for chain in chains:
        species_ids = chain["msa_species_identifiers_all_seq"]
        if (
            species_ids.size == 0
            or (species_ids.size == 1 and not species_ids[0])
            or chain["chain_id"] not in nonempty_chain_ids
        ):
            chains_species_to_rows.append({})
            continue

        row_indices = np.arange(len(species_ids), dtype=np.int32)
        sort_idxs = species_ids.argsort()
        sorted_species = species_ids[sort_idxs]
        sorted_rows = row_indices[sort_idxs]

        unique_species, unique_row_indices = np.unique(sorted_species, return_index=True)
        grouped_row_indices = np.split(sorted_rows, unique_row_indices[1:])
        species_to_rows = dict(zip(unique_species, grouped_row_indices, strict=True))
        chains_species_to_rows.append(species_to_rows)

        for sp in unique_species:
            species_num_chains[sp] = species_num_chains.get(sp, 0) + 1
        for sp, r_idxs in species_to_rows.items():
            min_hits_per_species[sp] = min(
                min_hits_per_species.get(sp, max_hits_per_species),
                len(r_idxs),
            )

    num_chains_to_species: dict[int, list[str]] = {}
    for sp, num_chains in species_num_chains.items():
        if not sp or num_chains <= 1:
            continue
        num_chains_to_species.setdefault(num_chains, []).append(sp)

    num_rows_seen = 0
    all_rows_list: list[np.ndarray] = [np.array([[0] * len(chains)], dtype=np.int32)]

    for num_chains in sorted(num_chains_to_species, reverse=True):
        all_species = num_chains_to_species[num_chains]
        rows = _align_species(all_species, chains_species_to_rows, min_hits_per_species)
        rank_metric = np.abs(np.prod(rows.astype(np.float32), axis=1))
        sorted_rows = rows[np.argsort(rank_metric), :]
        all_rows_list.append(sorted_rows)
        num_rows_seen += rows.shape[0]
        if num_rows_seen >= max_paired_sequences:
            break

    all_rows = np.concatenate(all_rows_list, axis=0)[:max_paired_sequences, :]

    pad_values = {
        "msa": AF3_GAP_IDX,
        "deletion_matrix": 0,
        "is_query_cell": False,
    }
    paired_chains: list[dict[str, Any]] = []
    for chain_idx, chain in enumerate(chains):
        out_chain = {k: v for k, v in chain.items() if "all_seq" not in k}
        selected = all_rows[:, chain_idx]
        for feat_name, pad_val in pad_values.items():
            all_seq_name = f"{feat_name}_all_seq"
            feat_val = chain[all_seq_name]
            padded = np.concatenate(
                [feat_val, np.full((1, feat_val.shape[1]), pad_val, dtype=feat_val.dtype)],
                axis=0,
            )
            out_chain[all_seq_name] = padded[selected, :]
        out_chain["num_alignments_all_seq"] = np.array(
            out_chain["msa_all_seq"].shape[0], dtype=np.int32
        )
        paired_chains.append(out_chain)
    return paired_chains


def _deduplicate_unpaired_with_provenance(chains: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate unpaired rows against paired rows while preserving ``is_query_cell``."""
    msa_keys = ("msa", "deletion_matrix", "msa_species_identifiers", "is_query_cell")
    for chain in chains:
        paired_bytes = {
            s.data.tobytes() for s in np.ascontiguousarray(chain["msa_all_seq"].astype(np.int8))
        }
        keep_rows: list[int] = []
        for row_num, seq in enumerate(np.ascontiguousarray(chain["msa"].astype(np.int8))):
            if seq.data.tobytes() not in paired_bytes:
                keep_rows.append(row_num)
        for key in msa_keys:
            if key in chain:
                chain[key] = chain[key][keep_rows]
        chain["num_alignments"] = np.array(chain["msa"].shape[0], dtype=np.int32)
    return chains


def _remove_all_gapped_rows_with_provenance(
    chains: list[dict[str, Any]],
    asym_ids: Sequence[int],
) -> list[dict[str, Any]]:
    """Drop all-gap rows from ``*_all_seq`` while keeping ``is_query_cell_all_seq`` aligned."""
    merged_msa_all_seq = np.concatenate(
        [c["msa_all_seq"] for c in chains if int(c["asym_id"][0]) in asym_ids],
        axis=1,
    )
    keep = np.any(merged_msa_all_seq != AF3_GAP_IDX, axis=1)
    for chain in chains:
        for feat_name in (
            "msa_all_seq",
            "deletion_matrix_all_seq",
            "msa_species_identifiers_all_seq",
            "is_query_cell_all_seq",
        ):
            if feat_name in chain:
                chain[feat_name] = chain[feat_name][keep]
        chain["num_alignments_all_seq"] = np.array(int(np.sum(keep)), dtype=np.int32)
    return chains


def _choose_crop_sizes(
    unpaired_msa: np.ndarray,
    paired_msa: np.ndarray | None,
    total_msa_crop_size: int,
    max_paired_sequences: int,
) -> tuple[int, int | None]:
    if paired_msa is not None:
        paired_crop = int(min(paired_msa.shape[0], max_paired_sequences))
        unpaired_crop = int(min(unpaired_msa.shape[0], total_msa_crop_size - paired_crop))
        return unpaired_crop, paired_crop
    return int(min(unpaired_msa.shape[0], total_msa_crop_size)), None


def _parse_protein_a3m(
    *,
    a3m: str,
    chain_len: int,
    chain_id: str,
    state_id: str,
    fixed_af3_aa: np.ndarray,
    editable_mask: np.ndarray,
    fallback_query_seq: str,
    msa_kind: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse protein A3M into ``(msa[N, L], deletion_matrix[N, L], species_ids[N])``."""
    if not a3m.strip():
        q_ids = np.array([AF3_AA_TO_INDEX[ch] for ch in fallback_query_seq], dtype=np.int32)
        return (
            q_ids[None, :],
            np.zeros((1, chain_len), dtype=np.int32),
            np.array([""], dtype=object),
        )

    try:
        sequences, descriptions = af3_parsers.parse_fasta(a3m)
    except Exception as exc:
        _raise_error(
            ErrorCode.CONTRACT,
            "input_prepare.msa",
            f"Failed to parse {msa_kind} A3M for chain {chain_id!r} in state {state_id!r}: {exc}",
            related_ids={"state_id": state_id, "chain_id": chain_id},
        )
    if not sequences:
        _raise_error(
            ErrorCode.CONTRACT,
            "input_prepare.msa",
            f"{msa_kind} A3M for chain {chain_id!r} in state {state_id!r} parsed to zero sequences.",
            related_ids={"state_id": state_id, "chain_id": chain_id},
        )
    try:
        msa_arr, del_arr = af3_msa_features.extract_msa_features(
            msa_sequences=sequences,
            chain_poly_type=mmcif_names.PROTEIN_CHAIN,
        )
    except Exception as exc:
        _raise_error(
            ErrorCode.CONTRACT,
            "input_prepare.msa",
            f"Invalid {msa_kind} A3M content for chain {chain_id!r} in state {state_id!r}: {exc}",
            related_ids={"state_id": state_id, "chain_id": chain_id},
        )
    if msa_arr.ndim != 2 or msa_arr.shape[1] != chain_len:
        _raise_error(
            ErrorCode.CONTRACT,
            "input_prepare.msa",
            f"{msa_kind} A3M width {msa_arr.shape[1]} != chain length {chain_len} "
            f"for chain {chain_id!r} in state {state_id!r}.",
            related_ids={"state_id": state_id, "chain_id": chain_id},
        )
    if np.any(del_arr[0] != 0):
        _raise_error(
            ErrorCode.CONTRACT,
            "input_prepare.msa",
            f"{msa_kind} A3M query row 0 contains lowercase insertions on chain {chain_id!r}.",
            related_ids={"state_id": state_id, "chain_id": chain_id},
        )
    fixed_positions = ~editable_mask
    if np.any(fixed_positions):
        mismatches = np.where(fixed_positions & (msa_arr[0] != fixed_af3_aa))[0]
        if mismatches.size > 0:
            first = int(mismatches[0])
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.msa",
                f"{msa_kind} A3M query row 0 disagrees with fixed residue at chain {chain_id!r} "
                f"pos {first} (msa_id={int(msa_arr[0, first])}, fixed_af3_id={int(fixed_af3_aa[first])}).",
                related_ids={"state_id": state_id, "chain_id": chain_id},
            )
    species_ids = np.array(af3_msa_features.extract_species_ids(descriptions), dtype=object)
    return msa_arr.astype(np.int32), del_arr.astype(np.int32), species_ids


def select_fixed_msa_row_indices(
    num_valid_rows: int,
    budget: int,
    *,
    root_seed: int,
    state_id: StateId,
) -> np.ndarray:
    """Deterministically select background MSA row indices for ``model.msa_sampling='fixed'``.

    Semantics:
    - Within budget (``num_valid_rows <= budget``): retain ALL valid merged rows in
      exact original order ``[0, 1, ..., num_valid_rows - 1]``.
    - Over budget (``num_valid_rows > budget``): draw ``budget`` distinct rows uniformly
      without replacement across ALL valid merged rows using PCG64 seeded from
      ``(root_seed, state_id)``. Query rows are NOT force-pinned, matching AF3's
      original uniform valid-row sampling rule.
    - Padding rows are never included among candidates and cannot crowd out valid rows.
    """
    if not isinstance(num_valid_rows, int) or isinstance(num_valid_rows, bool) or num_valid_rows < 0:
        raise ValueError(f"num_valid_rows must be an int >= 0, got {num_valid_rows!r}.")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError(f"budget must be an int >= 1, got {budget!r}.")
    selection_seed = derive_fixed_msa_seed(root_seed, state_id)
    if num_valid_rows <= budget:
        return freeze_readonly_array(np.arange(num_valid_rows, dtype=np.int32), dtype=np.int32)
    rng = np.random.Generator(np.random.PCG64(selection_seed))
    chosen = rng.choice(num_valid_rows, size=budget, replace=False, shuffle=True)
    return freeze_readonly_array(chosen, dtype=np.int32)


def _build_frozen_background_msa(
    *,
    state_spec: StateInputSpec,
    chain_specs: Sequence[ChainSpec],
    chain_inputs_by_id: Mapping[ChainId, ProteinChainInput | LigandChainInput],
    fixed_af3_aa_global: np.ndarray,
    editable_mask_global: np.ndarray,
    homolog_mask_global: np.ndarray,
    fallback_chain_seqs: Mapping[ChainId, str],
    token_bucket: int,
    msa_sampling: MsaSamplingMode = "af3",
    msa_num_msa: int = 1024,
    root_seed: int = 0,
) -> FrozenBackgroundMSA:
    """Build run-static FrozenBackgroundMSA with exact query provenance & zero-leakage masking."""
    protein_chains = [c for c in chain_specs if c.kind == "protein"]

    # Determine need_msa_pairing under Frozen Background MSA protocol.
    if state_spec.need_msa_pairing is not None:
        need_msa_pairing = bool(state_spec.need_msa_pairing)
    else:
        if len(protein_chains) < 2:
            need_msa_pairing = False
        else:
            any_paired_homologs = False
            for c in protein_chains:
                pin = chain_inputs_by_id[c.chain_id]
                assert isinstance(pin, ProteinChainInput)
                if pin.paired_msa.strip() and (
                    pin.homolog_site_mask is None or any(pin.homolog_site_mask)
                ):
                    try:
                        seqs, _ = af3_parsers.parse_fasta(pin.paired_msa)
                    except Exception as exc:
                        _raise_error(
                            ErrorCode.CONTRACT,
                            "input_prepare.msa",
                            f"Failed to parse paired A3M for chain {c.chain_id!r}: {exc}",
                            related_ids={"state_id": state_spec.state_id, "chain_id": c.chain_id},
                        )
                    if len(seqs) > 1:
                        any_paired_homologs = True
                        break
            unique_entities = {c.business_entity_id for c in protein_chains}
            unique_seqs = {fallback_chain_seqs[c.chain_id] for c in protein_chains}
            need_msa_pairing = any_paired_homologs or len(unique_entities) > 1 or len(unique_seqs) > 1

    msa_crop_size = int(state_spec.msa_crop_size)
    if msa_crop_size < 2:
        _raise_error(
            ErrorCode.CONFIG,
            "input_prepare.msa",
            f"msa_crop_size must be >= 2, got {msa_crop_size}.",
            related_ids={"state_id": state_spec.state_id},
        )
    if msa_sampling == "fixed" and msa_crop_size < msa_num_msa:
        _raise_error(
            ErrorCode.CONFIG,
            "input_prepare.msa",
            f"msa_crop_size={msa_crop_size} must be >= num_msa={msa_num_msa} when msa_sampling='fixed' "
            "(official AF3 padding requires msa_bucket >= num_msa without silent shortening).",
            field="msa_crop_size",
            related_ids={"state_id": state_spec.state_id},
        )
    max_paired_sequences = msa_crop_size // 2

    chain_dicts: list[dict[str, Any]] = []
    nonempty_chain_ids: set[str] = set()

    for asym_idx, cspec in enumerate(chain_specs, start=1):
        t0, t1 = cspec.token_span
        chain_num_tokens = t1 - t0
        nonempty_chain_ids.add(cspec.chain_id)

        if cspec.kind == "ligand":
            msa_u = np.full((1, chain_num_tokens), AF3_GAP_IDX, dtype=np.int32)
            del_u = np.zeros((1, chain_num_tokens), dtype=np.int32)
            sp_u = np.array([""], dtype=object)
            q_u = np.zeros((1, chain_num_tokens), dtype=bool)
            hom_counts = np.zeros((chain_num_tokens, AF3_NUM_POLYMER_TYPES), dtype=np.float32)
            hom_counts[:, AF3_GAP_IDX] = 1.0
            eff_depth = np.ones((chain_num_tokens,), dtype=np.float32)
            del_mean = np.zeros((chain_num_tokens,), dtype=np.float32)

            chain_dicts.append({
                "chain_id": cspec.chain_id,
                "asym_id": np.full(chain_num_tokens, asym_idx, dtype=np.int32),
                "msa": msa_u,
                "deletion_matrix": del_u,
                "msa_species_identifiers": sp_u,
                "is_query_cell": q_u,
                "num_alignments": np.array(1, dtype=np.int32),
                "msa_all_seq": msa_u.copy(),
                "deletion_matrix_all_seq": del_u.copy(),
                "msa_species_identifiers_all_seq": sp_u.copy(),
                "is_query_cell_all_seq": q_u.copy(),
                "num_alignments_all_seq": np.array(1, dtype=np.int32),
                "static_homolog_profile_counts": hom_counts,
                "effective_unpaired_depth": eff_depth,
                "deletion_mean": del_mean,
            })
            continue

        # Protein chain (preserve user-supplied MSA on short chains len <= 4).
        assert cspec.residue_span is not None
        r0, r1 = cspec.residue_span
        chain_len = r1 - r0
        pin = chain_inputs_by_id[cspec.chain_id]
        assert isinstance(pin, ProteinChainInput)

        chain_fixed_af3 = fixed_af3_aa_global[r0:r1]
        chain_edit_mask = editable_mask_global[r0:r1]
        chain_hom_mask = homolog_mask_global[r0:r1]
        fallback_seq = fallback_chain_seqs[cspec.chain_id]

        msa_u, del_u, sp_u = _parse_protein_a3m(
            a3m=pin.unpaired_msa,
            chain_len=chain_len,
            chain_id=cspec.chain_id,
            state_id=state_spec.state_id,
            fixed_af3_aa=chain_fixed_af3,
            editable_mask=chain_edit_mask,
            fallback_query_seq=fallback_seq,
            msa_kind="unpaired",
        )
        paired_a3m_eff = pin.paired_msa if need_msa_pairing else ""
        # Use unpaired query row as fallback query for paired when paired_msa is empty
        # so overlap deduplication matches query rows cleanly.
        if not paired_a3m_eff.strip():
            msa_p = msa_u[:1].copy()
            del_p = np.zeros((1, chain_len), dtype=np.int32)
            sp_p = np.array([""], dtype=object)
        else:
            msa_p, del_p, sp_p = _parse_protein_a3m(
                a3m=paired_a3m_eff,
                chain_len=chain_len,
                chain_id=cspec.chain_id,
                state_id=state_spec.state_id,
                fixed_af3_aa=chain_fixed_af3,
                editable_mask=chain_edit_mask,
                fallback_query_seq=fallback_seq,
                msa_kind="paired",
            )
            if not pin.unpaired_msa.strip():
                # Align empty unpaired query row with supplied paired query row
                msa_u = msa_p[:1].copy()
            elif not np.array_equal(msa_u[0], msa_p[0]):
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.msa",
                    f"unpaired_msa and paired_msa query rows differ on chain {cspec.chain_id!r} "
                    f"in state {state_spec.state_id!r}.",
                    related_ids={"state_id": state_spec.state_id, "chain_id": cspec.chain_id},
                )

        # Zero-leakage pre-profile, pre-pairing, pre-dedup column masking.
        if not np.any(chain_hom_mask):
            # Entire chain homolog-masked: drop all non-query rows AND their species IDs
            # so masked chains cannot perturb species pairing of other chains.
            msa_u = msa_u[:1].copy()
            del_u = del_u[:1].copy()
            sp_u = np.array([""], dtype=object)
            msa_p = msa_p[:1].copy()
            del_p = del_p[:1].copy()
            sp_p = np.array([""], dtype=object)
        elif not np.all(chain_hom_mask):
            masked_cols = ~chain_hom_mask
            if msa_u.shape[0] > 1:
                msa_u = msa_u.copy()
                del_u = del_u.copy()
                msa_u[1:, masked_cols] = AF3_GAP_IDX
                del_u[1:, masked_cols] = 0
            if msa_p.shape[0] > 1:
                msa_p = msa_p.copy()
                del_p = del_p.copy()
                msa_p[1:, masked_cols] = AF3_GAP_IDX
                del_p[1:, masked_cols] = 0

        # Exact query provenance flags before pairing/dedup/crop/merge.
        q_u = np.zeros((msa_u.shape[0], chain_len), dtype=bool)
        q_u[0, :] = True
        q_p = np.zeros((msa_p.shape[0], chain_len), dtype=bool)
        q_p[0, :] = True

        # Raw unpaired profile homolog counts & deletion_mean BEFORE pairing/dedup/crop.
        raw_depth = msa_u.shape[0]
        hom_counts = np.zeros((chain_len, AF3_NUM_POLYMER_TYPES), dtype=np.float32)
        eff_depth = np.ones((chain_len,), dtype=np.float32)
        del_mean = np.zeros((chain_len,), dtype=np.float32)

        for col in range(chain_len):
            if chain_hom_mask[col]:
                eff_depth[col] = float(raw_depth)
                if raw_depth > 1:
                    col_hom = msa_u[1:, col]
                    counts = np.bincount(col_hom, minlength=AF3_NUM_POLYMER_TYPES)[:AF3_NUM_POLYMER_TYPES]
                    hom_counts[col, :] = counts.astype(np.float32)
                # Sum over ALL rows (including query row 0) divided by N_c.
                del_mean[col] = np.float32(np.sum(del_u[:, col], dtype=np.float64) / float(raw_depth))
            else:
                # Query-only profile semantics for masked column: H_hom=0, N_eff=1, del_mean=0.
                eff_depth[col] = 1.0
                hom_counts[col, :] = 0.0
                del_mean[col] = 0.0

        chain_dicts.append({
            "chain_id": cspec.chain_id,
            "asym_id": np.full(chain_len, asym_idx, dtype=np.int32),
            "msa": msa_u,
            "deletion_matrix": del_u,
            "msa_species_identifiers": sp_u,
            "is_query_cell": q_u,
            "num_alignments": np.array(msa_u.shape[0], dtype=np.int32),
            "msa_all_seq": msa_p,
            "deletion_matrix_all_seq": del_p,
            "msa_species_identifiers_all_seq": sp_p,
            "is_query_cell_all_seq": q_p,
            "num_alignments_all_seq": np.array(msa_p.shape[0], dtype=np.int32),
            "static_homolog_profile_counts": hom_counts,
            "effective_unpaired_depth": eff_depth,
            "deletion_mean": del_mean,
        })

    # Pairing & overlap deduplication (with is_query_cell carried through!)
    if need_msa_pairing:
        chain_dicts = _create_paired_features_with_provenance(
            chain_dicts,
            max_paired_sequences=max_paired_sequences,
            nonempty_chain_ids=nonempty_chain_ids,
            max_hits_per_species=int(state_spec.max_paired_sequence_per_species),
        )
        if state_spec.resolve_msa_overlaps:
            chain_dicts = _deduplicate_unpaired_with_provenance(chain_dicts)

    nonempty_asym_ids = [int(c["asym_id"][0]) for c in chain_dicts]
    chain_dicts = _remove_all_gapped_rows_with_provenance(chain_dicts, asym_ids=nonempty_asym_ids)

    # Crop per chain.
    cropped_chains: list[dict[str, Any]] = []
    for chain in chain_dicts:
        u_crop, p_crop = _choose_crop_sizes(
            unpaired_msa=chain["msa"],
            paired_msa=chain.get("msa_all_seq"),
            total_msa_crop_size=msa_crop_size,
            max_paired_sequences=max_paired_sequences,
        )
        cropped: dict[str, Any] = {
            "chain_id": chain["chain_id"],
            "asym_id": chain["asym_id"],
            "static_homolog_profile_counts": chain["static_homolog_profile_counts"],
            "effective_unpaired_depth": chain["effective_unpaired_depth"],
            "deletion_mean": chain["deletion_mean"],
        }
        for feat in ("msa", "deletion_matrix", "is_query_cell"):
            cropped[feat] = chain[feat][:u_crop]
            if f"{feat}_all_seq" in chain:
                cropped[f"{feat}_all_seq"] = chain[f"{feat}_all_seq"][:p_crop]
        cropped_chains.append(cropped)

    # Merge across chains.
    pad_vals = {"msa": AF3_GAP_IDX, "deletion_matrix": 0, "is_query_cell": False}
    merged: dict[str, np.ndarray] = {}
    for feat, pad_val in pad_vals.items():
        # Paired: all chains already share row count.
        paired_cat = np.concatenate([c[f"{feat}_all_seq"] for c in cropped_chains], axis=1)
        # Unpaired: pad axis 0 to max unpaired depth across chains.
        max_u = max(c[feat].shape[0] for c in cropped_chains)
        padded_u = [
            np.pad(
                c[feat],
                ((0, max_u - c[feat].shape[0]), (0, 0)),
                mode="constant",
                constant_values=pad_val,
            )
            for c in cropped_chains
        ]
        unpaired_cat = np.concatenate(padded_u, axis=1)
        merged[feat] = np.concatenate([paired_cat, unpaired_cat], axis=0)

    hom_counts_cat = np.concatenate(
        [c["static_homolog_profile_counts"] for c in cropped_chains], axis=0
    )
    eff_depth_cat = np.concatenate(
        [c["effective_unpaired_depth"] for c in cropped_chains], axis=0
    )
    del_mean_cat = np.concatenate([c["deletion_mean"] for c in cropped_chains], axis=0)

    source_num_alignments = int(merged["msa"].shape[0])
    if source_num_alignments > msa_crop_size:
        _raise_error(
            ErrorCode.CONTRACT,
            "input_prepare.msa",
            f"Merged MSA depth {source_num_alignments} exceeds msa_crop_size={msa_crop_size}.",
            related_ids={"state_id": state_spec.state_id},
        )

    def _safe_int8(x: np.ndarray) -> np.ndarray:
        return np.clip(x, np.iinfo(np.int8).min, np.iinfo(np.int8).max).astype(np.int8)

    # Apply fixed row selection ONCE after full AF3 preprocessing/merging while
    # leaving profile/deletion_mean (computed from full unpaired MSA) untouched.
    # In default "af3" mode, keep exact original shapes, values, and msa_digest.
    if msa_sampling == "fixed":
        selection_seed = derive_fixed_msa_seed(int(root_seed), state_spec.state_id)
        selected_row_indices = select_fixed_msa_row_indices(
            source_num_alignments,
            int(msa_num_msa),
            root_seed=int(root_seed),
            state_id=state_spec.state_id,
        )
        eff_msa = merged["msa"][selected_row_indices]
        eff_del = merged["deletion_matrix"][selected_row_indices]
        eff_q = merged["is_query_cell"][selected_row_indices]
        num_alignments = int(eff_msa.shape[0])
        # Compact msa_bucket to exact num_msa budget so valid rows occupy [0, K)
        # and padding strictly trails at [K, num_msa) without per-step resampling.
        msa_bucket = int(msa_num_msa)
        msa_selection_digest: str | None = _hash_arrays(
            {"selected_row_indices": selected_row_indices},
            extra={
                "derivation": FIXED_MSA_SELECTION_DERIVATION,
                "msa_sampling": "fixed",
                "state_id": state_spec.state_id,
                "root_seed": int(root_seed),
                "selection_seed": int(selection_seed),
                "msa_crop_size": int(msa_crop_size),
                "msa_budget": int(msa_num_msa),
                "source_num_alignments": int(source_num_alignments),
                "selected_num_alignments": int(num_alignments),
                "subsampled": bool(source_num_alignments > msa_num_msa),
            },
        )
        msa_budget_opt: int | None = int(msa_num_msa)
        source_num_opt: int | None = int(source_num_alignments)
        selection_seed_opt: int | None = int(selection_seed)
        selected_idx_opt: np.ndarray | None = selected_row_indices
    else:
        eff_msa = merged["msa"]
        eff_del = merged["deletion_matrix"]
        eff_q = merged["is_query_cell"]
        num_alignments = source_num_alignments
        msa_bucket = msa_crop_size
        msa_selection_digest = None
        msa_budget_opt = None
        source_num_opt = None
        selection_seed_opt = None
        selected_idx_opt = None

    msa_mask_unpadded = np.ones_like(eff_msa, dtype=bool)

    static_rows = freeze_readonly_array(
        _pad_to(_safe_int8(eff_msa), (msa_bucket, token_bucket), mode="constant", constant_values=0),
        dtype=np.int8,
    )
    msa_mask = freeze_readonly_array(
        _pad_to(msa_mask_unpadded, (msa_bucket, token_bucket), mode="constant", constant_values=False),
        dtype=bool,
    )
    deletion_matrix = freeze_readonly_array(
        _pad_to(_safe_int8(eff_del), (msa_bucket, token_bucket), mode="constant", constant_values=0),
        dtype=np.int8,
    )
    is_query_cell = freeze_readonly_array(
        _pad_to(eff_q.astype(bool), (msa_bucket, token_bucket), mode="constant", constant_values=False),
        dtype=bool,
    )
    static_homolog_profile_counts = freeze_readonly_array(
        _pad_to(hom_counts_cat.astype(np.float32), (token_bucket, None), mode="constant", constant_values=0.0),
        dtype=np.float32,
    )
    effective_unpaired_depth = freeze_readonly_array(
        _pad_to(eff_depth_cat.astype(np.float32), (token_bucket,), mode="constant", constant_values=1.0),
        dtype=np.float32,
    )
    static_deletion_mean = freeze_readonly_array(
        _pad_to(del_mean_cat.astype(np.float32), (token_bucket,), mode="constant", constant_values=0.0),
        dtype=np.float32,
    )
    num_alignments_arr = freeze_readonly_array(num_alignments, dtype=np.int32)

    digest_arrays: dict[str, np.ndarray] = {
        "static_rows": static_rows,
        "msa_mask": msa_mask,
        "deletion_matrix": deletion_matrix,
        "is_query_cell": is_query_cell,
        "static_homolog_profile_counts": static_homolog_profile_counts,
        "effective_unpaired_depth": effective_unpaired_depth,
        "static_deletion_mean": static_deletion_mean,
        "num_alignments": num_alignments_arr,
    }
    digest_extra: dict[str, Any] = {
        "msa_bucket": msa_bucket,
        "need_msa_pairing": need_msa_pairing,
        "resolve_msa_overlaps": bool(state_spec.resolve_msa_overlaps),
    }
    if msa_sampling == "fixed":
        assert selected_idx_opt is not None and msa_selection_digest is not None
        digest_arrays["selected_row_indices"] = selected_idx_opt
        digest_extra["msa_sampling"] = "fixed"
        digest_extra["msa_budget"] = msa_budget_opt
        digest_extra["source_num_alignments"] = source_num_opt
        digest_extra["msa_selection_digest"] = msa_selection_digest

    msa_digest = _hash_arrays(digest_arrays, extra=digest_extra)

    return FrozenBackgroundMSA(
        static_rows=static_rows,
        msa_mask=msa_mask,
        deletion_matrix=deletion_matrix,
        is_query_cell=is_query_cell,
        static_homolog_profile_counts=static_homolog_profile_counts,
        effective_unpaired_depth=effective_unpaired_depth,
        static_deletion_mean=static_deletion_mean,
        num_alignments=num_alignments_arr,
        msa_bucket=msa_bucket,
        need_msa_pairing=need_msa_pairing,
        resolve_msa_overlaps=bool(state_spec.resolve_msa_overlaps),
        msa_digest=msa_digest,
        msa_sampling=msa_sampling,
        msa_budget=msa_budget_opt,
        source_num_alignments=source_num_opt,
        selected_row_indices=selected_idx_opt,
        msa_selection_seed=selection_seed_opt,
        msa_selection_digest=msa_selection_digest,
    )


# ---------------------------------------------------------------------------
# Per-Chain Isolated Template Featurization (PR1 4.4)
# Adapted from AF3 model/features.py:730-860 & model/data3.py (Apache-2.0).
# ---------------------------------------------------------------------------

def _build_per_chain_templates(
    *,
    state_spec: StateInputSpec,
    chain_specs: Sequence[ChainSpec],
    chain_inputs_by_id: Mapping[ChainId, ProteinChainInput | LigandChainInput],
    token_bucket: int,
) -> AF3TemplateArrays:
    """Build per-chain isolated AF3 template arrays (never cached across chains by sequence)."""
    max_templates = int(state_spec.max_templates)
    if max_templates < 0:
        _raise_error(
            ErrorCode.CONFIG,
            "input_prepare.templates",
            f"max_templates must be >= 0, got {max_templates}.",
            related_ids={"state_id": state_spec.state_id},
        )

    if max_templates == 0:
        return AF3TemplateArrays(
            aatype=freeze_readonly_array(np.zeros((0, token_bucket), dtype=np.int32), dtype=np.int32),
            atom_positions=freeze_readonly_array(
                np.zeros((0, token_bucket, _AF3_MAX_ATOMS_PER_TOKEN, 3), dtype=np.float32),
                dtype=np.float32,
            ),
            atom_mask=freeze_readonly_array(
                np.zeros((0, token_bucket, _AF3_MAX_ATOMS_PER_TOKEN), dtype=bool),
                dtype=bool,
            ),
        )

    per_chain_feats: list[dict[str, np.ndarray]] = []
    for cspec in chain_specs:
        t0, t1 = cspec.token_span
        chain_num_tokens = t1 - t0

        if cspec.kind == "ligand":
            tpl_feats = af3_data3.empty_template_features(chain_num_tokens)
        else:
            pin = chain_inputs_by_id[cspec.chain_id]
            assert isinstance(pin, ProteinChainInput)
            assert cspec.residue_span is not None
            chain_len = cspec.residue_span[1] - cspec.residue_span[0]

            if not pin.templates:
                tpl_feats = af3_data3.empty_template_features(chain_len)
            else:
                # Per-chain isolated template extraction (preserves short chains len <= 4).
                hit_features_list: list[Mapping[str, Any]] = []
                for tpl_idx, tpl in enumerate(pin.templates[:max_templates]):
                    try:
                        struc = af3_structure.from_mmcif(
                            tpl.mmcif,
                            fix_mse_residues=True,
                            fix_arginines=True,
                            include_bonds=False,
                            include_water=False,
                            include_other=True,
                        )
                    except Exception as exc:
                        _raise_error(
                            ErrorCode.CONTRACT,
                            "input_prepare.templates",
                            f"Failed to parse template[{tpl_idx}] mmCIF on chain {cspec.chain_id!r} "
                            f"in state {state_spec.state_id!r}: {exc}",
                            related_ids={"state_id": state_spec.state_id, "chain_id": cspec.chain_id},
                        )
                    polymer_map = struc.polymer_auth_asym_id_to_label_asym_id()
                    if len(polymer_map) != 1:
                        _raise_error(
                            ErrorCode.CONTRACT,
                            "input_prepare.templates",
                            f"Template[{tpl_idx}] on chain {cspec.chain_id!r} must contain exactly "
                            f"1 polymer chain, got {len(polymer_map)}.",
                            related_ids={"state_id": state_spec.state_id, "chain_id": cspec.chain_id},
                        )
                    label_cid = next(iter(polymer_map.values()))
                    tpl_seq_len = len(struc.chain_single_letter_sequence()[label_cid])
                    for q_idx, t_idx in tpl.query_to_template_map.items():
                        if not (0 <= q_idx < chain_len):
                            _raise_error(
                                ErrorCode.CONTRACT,
                                "input_prepare.templates",
                                f"Template[{tpl_idx}] query index {q_idx} out of range [0, {chain_len}) "
                                f"for chain {cspec.chain_id!r}.",
                                related_ids={"state_id": state_spec.state_id, "chain_id": cspec.chain_id},
                            )
                        if not (0 <= t_idx < tpl_seq_len):
                            _raise_error(
                                ErrorCode.CONTRACT,
                                "input_prepare.templates",
                                f"Template[{tpl_idx}] template index {t_idx} out of range [0, {tpl_seq_len}) "
                                f"for chain {cspec.chain_id!r}.",
                                related_ids={"state_id": state_spec.state_id, "chain_id": cspec.chain_id},
                            )
                    try:
                        hit = af3_templates.get_polymer_features(
                            chain=struc,
                            chain_poly_type=mmcif_names.PROTEIN_CHAIN,
                            query_sequence_length=chain_len,
                            query_to_hit_mapping=dict(tpl.query_to_template_map),
                        )
                    except Exception as exc:
                        _raise_error(
                            ErrorCode.CONTRACT,
                            "input_prepare.templates",
                            f"Template[{tpl_idx}] featurization failed on chain {cspec.chain_id!r}: {exc}",
                            related_ids={"state_id": state_spec.state_id, "chain_id": cspec.chain_id},
                        )
                    hit_features_list.append(hit)

                packaged = af3_templates.package_template_features(
                    hit_features=hit_features_list,
                    include_ligand_features=False,
                )
                tpl_feats = af3_data3.fix_template_features(
                    template_features=packaged,
                    num_res=chain_len,
                )

        # Reduce & pad num_templates axis to max_templates
        n_tpl = tpl_feats["template_aatype"].shape[0]
        keep = min(n_tpl, max_templates)
        per_chain_feats.append({
            "template_aatype": _pad_to(
                tpl_feats["template_aatype"][:keep].astype(np.int32),
                (max_templates, None),
                mode="constant",
                constant_values=0,
            ),
            "template_atom_positions": _pad_to(
                tpl_feats["template_atom_positions"][:keep].astype(np.float32),
                (max_templates, None, None, None),
                mode="constant",
                constant_values=0.0,
            ),
            "template_atom_mask": _pad_to(
                tpl_feats["template_atom_mask"][:keep].astype(bool),
                (max_templates, None, None),
                mode="constant",
                constant_values=False,
            ),
        })

    aatype_cat = np.concatenate([c["template_aatype"] for c in per_chain_feats], axis=1)
    pos_cat = np.concatenate([c["template_atom_positions"] for c in per_chain_feats], axis=1)
    mask_cat = np.concatenate([c["template_atom_mask"] for c in per_chain_feats], axis=1)

    return AF3TemplateArrays(
        aatype=freeze_readonly_array(
            _pad_to(aatype_cat, (None, token_bucket), mode="constant", constant_values=0),
            dtype=np.int32,
        ),
        atom_positions=freeze_readonly_array(
            _pad_to(pos_cat, (None, token_bucket, None, None), mode="constant", constant_values=0.0),
            dtype=np.float32,
        ),
        atom_mask=freeze_readonly_array(
            _pad_to(mask_cat, (None, token_bucket, None), mode="constant", constant_values=False),
            dtype=bool,
        ),
    )


# ---------------------------------------------------------------------------
# ReferenceStructure Validation (Strictly Isolated from Model Templates)
# ---------------------------------------------------------------------------

def _validate_reference_structures(
    refs: Mapping[str, ReferenceStructure],
    num_tokens: int,
    state_id: str,
) -> dict[str, ReferenceStructure]:
    out: dict[str, ReferenceStructure] = {}
    for key, ref in refs.items():
        if not isinstance(ref, ReferenceStructure):
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.reference_structure",
                f"reference_structures[{key!r}] must be a ReferenceStructure.",
                related_ids={"state_id": state_id},
            )
        coords = freeze_readonly_array(ref.coordinates, dtype=np.float32)
        mask = freeze_readonly_array(ref.atom_mask, dtype=bool)
        if coords.ndim < 2 or coords.shape[-1] != 3:
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.reference_structure",
                f"ReferenceStructure {ref.name!r} coordinates must have shape (..., 3), got {coords.shape}.",
                related_ids={"state_id": state_id},
            )
        if mask.shape != coords.shape[:-1]:
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.reference_structure",
                f"ReferenceStructure {ref.name!r} atom_mask shape {mask.shape} != coords[:-1] {coords.shape[:-1]}.",
                related_ids={"state_id": state_id},
            )
        if np.any(mask) and not np.all(np.isfinite(coords[mask])):
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.reference_structure",
                f"ReferenceStructure {ref.name!r} contains non-finite coordinates on valid atoms.",
                related_ids={"state_id": state_id},
            )
        tok_idxs = None
        if ref.token_indices is not None:
            tok_idxs = freeze_readonly_array(ref.token_indices, dtype=np.int32)
            if tok_idxs.ndim != 1 or np.any(tok_idxs < 0) or np.any(tok_idxs >= num_tokens):
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.reference_structure",
                    f"ReferenceStructure {ref.name!r} token_indices out of bounds [0, {num_tokens}).",
                    related_ids={"state_id": state_id},
                )
        arr_map: dict[str, np.ndarray] = {"coordinates": coords, "atom_mask": mask}
        if tok_idxs is not None:
            arr_map["token_indices"] = tok_idxs
        expected_digest = _hash_arrays(arr_map, extra={"name": ref.name, "metadata": ref.metadata})
        if ref.reference_digest and ref.reference_digest != expected_digest:
            _raise_error(
                ErrorCode.INTEGRITY,
                "input_prepare.reference_structure",
                f"ReferenceStructure {ref.name!r} digest mismatch.",
                related_ids={"state_id": state_id},
            )
        out[str(key)] = ReferenceStructure(
            name=ref.name,
            coordinates=coords,
            atom_mask=mask,
            token_indices=tok_idxs,
            metadata=ref.metadata,
            reference_digest=expected_digest,
        )
    return out


# ---------------------------------------------------------------------------
# Deterministic Seed & Variable Initialization
# ---------------------------------------------------------------------------

def derive_state_feature_seed(root_seed: int, state_id: StateId) -> int:
    """Deterministically derive a 31-bit non-negative AF3 ``feature_seed`` per state."""
    digest = hashlib.sha256(f"{root_seed}:feature_seed:{state_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _numpy_or_jax_float_dtype(param_dtype: str) -> Any:
    if param_dtype == "float32":
        return np.float32
    if param_dtype == "float64":
        return np.float64
    if param_dtype == "bfloat16":
        import jax.numpy as jnp  # noqa: PLC0415
        return jnp.bfloat16
    _raise_error(ErrorCode.CONFIG, "input_prepare.init_vars", f"Unsupported param_dtype {param_dtype!r}.")
    raise AssertionError("unreachable")


def _initialize_design_vars(
    *,
    spec: ProblemInputSpec,
    design_space: DesignSpace,
    inferred_var_seqs: Mapping[VarId, dict[int, str]],
) -> DesignVars:
    """Initialize ``DesignVars`` according to ``spec.init_mode`` in ``param_dtype``."""
    param_dtype = spec.precision_policy.param_dtype
    target_dtype = _numpy_or_jax_float_dtype(param_dtype)
    aa_to_idx = {aa: i for i, aa in enumerate(design_space.aa_alphabet)}

    out: dict[VarId, Any] = {}
    if not design_space.vars:
        return MappingProxyType(out)

    if spec.init_mode == "explicit":
        if spec.init_vars is None:
            _raise_error(
                ErrorCode.CONFIG,
                "input_prepare.init_vars",
                "init_mode=explicit requires init_vars mapping.",
            )
        if set(spec.init_vars.keys()) != set(design_space.vars.keys()):
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.init_vars",
                f"init_vars keys {sorted(spec.init_vars.keys())} != design_vars keys {sorted(design_space.vars.keys())}.",
            )
        for var_id in sorted(design_space.vars):
            L_v = design_space.vars[var_id]
            raw = spec.init_vars[var_id]
            arr = np.asarray(raw, dtype=np.float64 if param_dtype == "float64" else np.float32)
            if arr.shape != (L_v, AF3_NUM_STANDARD_AA):
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.init_vars",
                    f"init_vars[{var_id!r}] must have shape {(L_v, AF3_NUM_STANDARD_AA)}, got {arr.shape}.",
                )
            if not np.all(np.isfinite(arr)):
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.init_vars",
                    f"init_vars[{var_id!r}] contains non-finite values.",
                )
            if param_dtype == "bfloat16":
                import jax.numpy as jnp  # noqa: PLC0415
                out[var_id] = jnp.asarray(arr, dtype=jnp.bfloat16)
            else:
                out[var_id] = freeze_readonly_array(arr, dtype=target_dtype)
        return MappingProxyType(out)

    if spec.init_mode == "sequence":
        for var_id in sorted(design_space.vars):
            L_v = design_space.vars[var_id]
            seq_str: str | None = None
            if spec.init_sequences is not None and var_id in spec.init_sequences:
                seq_str = spec.init_sequences[var_id]
                if len(seq_str) != L_v:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.init_vars",
                        f"init_sequences[{var_id!r}] length {len(seq_str)} != {L_v}.",
                    )
            else:
                inferred = inferred_var_seqs.get(var_id, {})
                if len(inferred) != L_v:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.init_vars",
                        f"init_mode=sequence requires init_sequences[{var_id!r}] or bound "
                        f"protein sequences covering all {L_v} slots (found {len(inferred)}).",
                    )
                seq_str = "".join(inferred[k] for k in range(L_v))
            arr = np.zeros((L_v, AF3_NUM_STANDARD_AA), dtype=np.float64 if param_dtype == "float64" else np.float32)
            for pos, ch in enumerate(seq_str):
                if ch not in aa_to_idx:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.init_vars",
                        f"Unsupported AA {ch!r} in init sequence for var {var_id!r} pos {pos}.",
                    )
                arr[pos, aa_to_idx[ch]] = float(spec.init_sequence_logit)
            if param_dtype == "bfloat16":
                import jax.numpy as jnp  # noqa: PLC0415
                out[var_id] = jnp.asarray(arr, dtype=jnp.bfloat16)
            else:
                out[var_id] = freeze_readonly_array(arr, dtype=target_dtype)
        return MappingProxyType(out)

    if spec.init_mode == "random":
        if not math.isfinite(spec.init_std) or spec.init_std < 0.0:
            _raise_error(
                ErrorCode.CONFIG,
                "input_prepare.init_vars",
                f"init_std must be finite >= 0, got {spec.init_std!r}.",
            )
        for var_id in sorted(design_space.vars):
            L_v = design_space.vars[var_id]
            seed_bytes = hashlib.sha256(f"{spec.root_seed}:init_vars:{var_id}".encode("utf-8")).digest()
            seed_int = int.from_bytes(seed_bytes[:8], "big")
            rng = np.random.default_rng(seed_int)
            arr = rng.normal(loc=0.0, scale=float(spec.init_std), size=(L_v, AF3_NUM_STANDARD_AA))
            if param_dtype == "bfloat16":
                import jax.numpy as jnp  # noqa: PLC0415
                out[var_id] = jnp.asarray(arr.astype(np.float32), dtype=jnp.bfloat16)
            else:
                out[var_id] = freeze_readonly_array(arr, dtype=target_dtype)
        return MappingProxyType(out)

    _raise_error(ErrorCode.CONFIG, "input_prepare.init_vars", f"Unknown init_mode {spec.init_mode!r}.")
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Main InputPrepare Entry Point
# ---------------------------------------------------------------------------

class InputPrepare:
    """Tier 0 input validation and static feature preparation engine."""

    def prepare(self, spec: ProblemInputSpec) -> PreparedProblem:
        """Validate ``ProblemInputSpec`` and produce immutable ``PreparedProblem``."""
        if not isinstance(spec, ProblemInputSpec):
            _raise_error(ErrorCode.CONTRACT, "input_prepare", "spec must be a ProblemInputSpec.")
        if not spec.states:
            _raise_error(ErrorCode.CONTRACT, "input_prepare", "ProblemInputSpec.states must be non-empty.")
        if not isinstance(spec.msa_sampling, str) or spec.msa_sampling not in VALID_MSA_SAMPLING_MODES:
            _raise_error(
                ErrorCode.CONFIG,
                "input_prepare.msa",
                f"msa_sampling must be one of {sorted(VALID_MSA_SAMPLING_MODES)}, got {spec.msa_sampling!r}.",
                field="model.msa_sampling",
            )
        if not isinstance(spec.msa_num_msa, int) or isinstance(spec.msa_num_msa, bool) or spec.msa_num_msa < 1:
            _raise_error(
                ErrorCode.CONFIG,
                "input_prepare.msa",
                f"msa_num_msa must be an int >= 1, got {spec.msa_num_msa!r}.",
                field="model.num_msa",
            )
        if not isinstance(spec.root_seed, int) or isinstance(spec.root_seed, bool):
            _raise_error(
                ErrorCode.CONFIG,
                "input_prepare.seed",
                f"root_seed must be an int (not bool), got {spec.root_seed!r}.",
                field="root_seed",
            )

        # 1. Explicit 20-AA alphabet and DesignSpace.
        try:
            aa_alphabet = validate_aa_alphabet(spec.aa_alphabet)
            alphabet_digest = compute_alphabet_digest(aa_alphabet)
        except Exception as exc:
            _raise_error(ErrorCode.CONTRACT, "input_prepare.alphabet", str(exc))
        alpha_to_idx = {aa: i for i, aa in enumerate(aa_alphabet)}

        if not spec.allow_zero_design_vars and len(spec.design_vars) == 0:
            _raise_error(
                ErrorCode.CONTRACT,
                "input_prepare.design_space",
                "run requires at least one editable design variable; pass allow_zero_design_vars=True "
                "only for independent score.",
            )
        try:
            design_space = DesignSpace(
                vars=dict(spec.design_vars),
                aa_alphabet=aa_alphabet,
                alphabet_digest=alphabet_digest,
            )
        except Exception as exc:
            _raise_error(ErrorCode.CONTRACT, "input_prepare.design_space", str(exc))

        # Track bound source slots across all states to reject any unbound (var_id, k).
        bound_var_slots: dict[VarId, set[int]] = {v: set() for v in design_space.vars}
        inferred_var_seqs: dict[VarId, dict[int, str]] = {v: {} for v in design_space.vars}

        state_statics: dict[StateId, StateStaticInput] = {}
        topology_maps: dict[StateId, StateTopologyMap] = {}
        static_masks: dict[StateId, StateMasks] = {}
        seen_state_ids: set[str] = set()

        for state_spec in spec.states:
            sid = state_spec.state_id
            if not isinstance(sid, str) or not sid:
                _raise_error(ErrorCode.CONTRACT, "input_prepare.state", f"Invalid state_id {sid!r}.")
            if sid in seen_state_ids:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.state",
                    f"Duplicate state_id {sid!r}.",
                    related_ids={"state_id": sid},
                )
            seen_state_ids.add(sid)

            if not state_spec.chains:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.state",
                    f"State {sid!r} must contain at least one chain.",
                    related_ids={"state_id": sid},
                )

            # Validate chains & reject unsupported nucleic/non-standard/PTM types.
            seen_chain_ids: set[str] = set()
            seen_entity_copies: set[tuple[str, int]] = set()
            chain_inputs_by_id: dict[ChainId, ProteinChainInput | LigandChainInput] = {}
            ligands_list: list[LigandSpec] = []
            protein_lengths: dict[ChainId, int] = {}
            chain_af3_ids: dict[ChainId, str] = {}

            for idx, chain_in in enumerate(state_spec.chains):
                if not isinstance(chain_in, (ProteinChainInput, LigandChainInput)):
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.chain",
                        f"Unsupported chain object type {type(chain_in).__name__} in state {sid!r}; "
                        "PR1 supports only ProteinChainInput and LigandChainInput (no DNA/RNA/PTMs).",
                        related_ids={"state_id": sid},
                    )
                cid = chain_in.chain_id
                if cid in seen_chain_ids:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.chain",
                        f"Duplicate chain_id {cid!r} in state {sid!r}.",
                        related_ids={"state_id": sid, "chain_id": cid},
                    )
                seen_chain_ids.add(cid)
                biz_ent = chain_in.business_entity_id or cid
                if (biz_ent, chain_in.copy_index) in seen_entity_copies:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.chain",
                        f"Duplicate (business_entity_id={biz_ent!r}, copy_index={chain_in.copy_index}) "
                        f"in state {sid!r}.",
                        related_ids={"state_id": sid, "chain_id": cid},
                    )
                seen_entity_copies.add((biz_ent, chain_in.copy_index))
                chain_inputs_by_id[cid] = chain_in
                chain_af3_ids[cid] = af3_mmcif.int_id_to_str_id(idx + 1)
                if isinstance(chain_in, ProteinChainInput):
                    assert chain_in.length is not None
                    protein_lengths[cid] = chain_in.length
                else:
                    ligands_list.append(chain_in.ligand_spec)

            # Merge userCCD blocks (non-mutating ScopedCcd).
            merged_user_ccd = merge_user_ccd_mmcifs(state_spec.user_ccd_mmcif, ligands_list)
            scoped_ccd = ScopedCcd(user_ccd=merged_user_ccd)
            external_env_digest = compute_external_env_digest(merged_user_ccd)

            # Compute protein residue spans first (in chain order).
            protein_res_spans: dict[ChainId, tuple[int, int]] = {}
            res_cursor = 0
            for chain_in in state_spec.chains:
                if isinstance(chain_in, ProteinChainInput):
                    assert chain_in.length is not None
                    protein_res_spans[chain_in.chain_id] = (res_cursor, res_cursor + chain_in.length)
                    res_cursor += chain_in.length
            num_residues = res_cursor

            # Validate DesignBindings (0-based chain-local residue_indices).
            editable_mask_global = np.zeros((num_residues,), dtype=bool)
            seen_target_residues: set[tuple[str, int]] = set()
            validated_bindings: list[DesignBinding] = []

            for b in state_spec.design_bindings:
                if not isinstance(b, DesignBinding):
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.binding",
                        f"Expected DesignBinding in state {sid!r}, got {type(b).__name__}.",
                        related_ids={"state_id": sid},
                    )
                if b.var_id not in design_space.vars:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.binding",
                        f"DesignBinding references unknown var_id {b.var_id!r} in state {sid!r}.",
                        related_ids={"state_id": sid, "var_id": b.var_id},
                    )
                if b.chain_id not in protein_lengths:
                    _raise_error(
                        ErrorCode.CONTRACT,
                        "input_prepare.binding",
                        f"DesignBinding targets non-protein or unknown chain {b.chain_id!r} in state {sid!r}.",
                        related_ids={"state_id": sid, "chain_id": b.chain_id},
                    )
                L_v = design_space.vars[b.var_id]
                chain_len = protein_lengths[b.chain_id]
                r_start, _ = protein_res_spans[b.chain_id]
                pin = chain_inputs_by_id[b.chain_id]
                assert isinstance(pin, ProteinChainInput)

                for vi, local_r in zip(b.var_indices, b.residue_indices, strict=True):
                    if not (0 <= vi < L_v):
                        _raise_error(
                            ErrorCode.CONTRACT,
                            "input_prepare.binding",
                            f"DesignBinding var_index {vi} out of range [0, {L_v}) for var {b.var_id!r}.",
                            related_ids={"state_id": sid, "var_id": b.var_id},
                        )
                    if not (0 <= local_r < chain_len):
                        _raise_error(
                            ErrorCode.CONTRACT,
                            "input_prepare.binding",
                            f"DesignBinding chain-local residue_index {local_r} out of range "
                            f"[0, {chain_len}) for chain {b.chain_id!r} in state {sid!r}.",
                            related_ids={"state_id": sid, "chain_id": b.chain_id},
                        )
                    if (b.chain_id, local_r) in seen_target_residues:
                        _raise_error(
                            ErrorCode.CONTRACT,
                            "input_prepare.binding",
                            f"Target residue ({b.chain_id!r}, {local_r}) is multiply bound in state {sid!r}.",
                            related_ids={"state_id": sid, "chain_id": b.chain_id},
                        )
                    if pin.fixed_residues is not None and local_r in pin.fixed_residues:
                        _raise_error(
                            ErrorCode.CONTRACT,
                            "input_prepare.binding",
                            f"Target residue ({b.chain_id!r}, {local_r}) is declared fixed yet bound "
                            f"to design var {b.var_id!r} in state {sid!r}.",
                            related_ids={"state_id": sid, "chain_id": b.chain_id},
                        )
                    seen_target_residues.add((b.chain_id, local_r))
                    global_r = r_start + local_r
                    editable_mask_global[global_r] = True
                    bound_var_slots[b.var_id].add(vi)
                    if pin.sequence is not None:
                        ch = pin.sequence[local_r]
                        if vi in inferred_var_seqs[b.var_id] and inferred_var_seqs[b.var_id][vi] != ch:
                            if spec.init_mode == "sequence" and (
                                spec.init_sequences is None or b.var_id not in spec.init_sequences
                            ):
                                _raise_error(
                                    ErrorCode.CONTRACT,
                                    "input_prepare.init_vars",
                                    f"Inconsistent starting sequences for shared slot ({b.var_id!r}, {vi}): "
                                    f"{inferred_var_seqs[b.var_id][vi]!r} vs {ch!r}.",
                                )
                        else:
                            inferred_var_seqs[b.var_id][vi] = ch

                validated_bindings.append(b)

            # Build fixed_protein_aa (in DesignSpace.aa_alphabet order; -1 at editable sites!)
            # plus fallback_chain_seqs (valid 20-AA sequence for Tier 0 static structure/MSA).
            fixed_protein_aa = np.full((num_residues,), -1, dtype=np.int32)
            fixed_af3_aa_global = np.full((num_residues,), -1, dtype=np.int32)
            homolog_mask_global = np.ones((num_residues,), dtype=bool)
            fallback_chain_seqs: dict[ChainId, str] = {}

            for chain_in in state_spec.chains:
                if not isinstance(chain_in, ProteinChainInput):
                    continue
                r0, r1 = protein_res_spans[chain_in.chain_id]
                assert chain_in.length is not None
                if chain_in.homolog_site_mask is not None:
                    homolog_mask_global[r0:r1] = np.asarray(chain_in.homolog_site_mask, dtype=bool)
                seq_chars: list[str] = []
                for local_r in range(chain_in.length):
                    global_r = r0 + local_r
                    is_edit = bool(editable_mask_global[global_r])
                    if not is_edit:
                        ch: str | None = None
                        if chain_in.fixed_residues is not None and local_r in chain_in.fixed_residues:
                            ch = chain_in.fixed_residues[local_r]
                        elif chain_in.sequence is not None:
                            ch = chain_in.sequence[local_r]
                        if ch is None:
                            _raise_error(
                                ErrorCode.CONTRACT,
                                "input_prepare.chain",
                                f"Fixed residue ({chain_in.chain_id!r}, {local_r}) in state {sid!r} "
                                "has no sequence letter and is not bound to any design variable.",
                                related_ids={"state_id": sid, "chain_id": chain_in.chain_id},
                            )
                        fixed_protein_aa[global_r] = alpha_to_idx[ch]
                        fixed_af3_aa_global[global_r] = AF3_AA_TO_INDEX[ch]
                        seq_chars.append(ch)
                    else:
                        # Editable site: fixed_protein_aa remains sentinel -1!
                        if chain_in.sequence is not None:
                            seq_chars.append(chain_in.sequence[local_r])
                        else:
                            seq_chars.append("A")
                fallback_chain_seqs[chain_in.chain_id] = "".join(seq_chars)

            # Build AF3 structure & tokenize to obtain exact ligand heavy-atom token counts & bonds.
            chain_entries: list[tuple[str, str, Literal["protein", "ligand"], str | None, LigandSpec | None]] = []
            for chain_in in state_spec.chains:
                af3_cid = chain_af3_ids[chain_in.chain_id]
                if isinstance(chain_in, ProteinChainInput):
                    chain_entries.append((
                        chain_in.chain_id,
                        af3_cid,
                        "protein",
                        fallback_chain_seqs[chain_in.chain_id],
                        None,
                    ))
                else:
                    chain_entries.append((
                        chain_in.chain_id,
                        af3_cid,
                        "ligand",
                        None,
                        chain_in.ligand_spec,
                    ))

            (
                cleaned_struc,
                _flat_output_layout,
                all_tokens,
                all_token_atoms_layout,
                _standard_token_idxs,
                polymer_ligand_bonds,
                ligand_ligand_bonds,
            ) = build_af3_cleaned_and_tokenized(
                state_id=sid,
                chain_entries=chain_entries,
                bonded_atom_pairs=state_spec.bonded_atom_pairs,
                scoped_ccd=scoped_ccd,
                drop_missing_sequence=True,
                drop_ligand_leaving_atoms=bool(state_spec.drop_ligand_leaving_atoms),
                fix_standalone_glycans=bool(state_spec.fix_standalone_glycans),
            )

            # Verify token layout matches exact chain order and build ChainSpec + 4-axis indices.
            num_tokens = int(all_tokens.shape[0])
            token_bucket = calculate_bucket_size(num_tokens, state_spec.token_buckets)
            num_ligand_tokens = num_tokens - num_residues
            atom_bucket = compute_conservative_atom_bucket(
                token_bucket=token_bucket,
                num_protein_residues=num_residues,
                num_ligand_tokens=num_ligand_tokens,
            )

            chain_specs: list[ChainSpec] = []
            residue_to_chain = np.full((num_residues,), -1, dtype=np.int32)
            residue_to_token = np.full((num_residues,), -1, dtype=np.int32)
            token_to_chain = np.full((num_tokens,), -1, dtype=np.int32)
            token_to_residue = np.full((num_tokens,), -1, dtype=np.int32)
            protein_token_mask = np.zeros((num_tokens,), dtype=bool)
            ligand_token_mask = np.zeros((num_tokens,), dtype=bool)
            designable_token_mask = np.zeros((num_tokens,), dtype=bool)

            tok_cursor = 0
            all_token_cids = all_tokens.chain_id.tolist()
            for chain_idx, chain_in in enumerate(state_spec.chains):
                af3_cid = chain_af3_ids[chain_in.chain_id]
                # Count contiguous tokens belonging to af3_cid starting at tok_cursor.
                t_start = tok_cursor
                while tok_cursor < num_tokens and all_token_cids[tok_cursor] == af3_cid:
                    tok_cursor += 1
                t_end = tok_cursor
                if t_end <= t_start:
                    _raise_error(
                        ErrorCode.INTERNAL,
                        "input_prepare.topology",
                        f"Chain {chain_in.chain_id!r} (AF3 {af3_cid!r}) produced zero tokens in state {sid!r}.",
                        related_ids={"state_id": sid, "chain_id": chain_in.chain_id},
                    )
                token_to_chain[t_start:t_end] = chain_idx
                biz_ent = chain_in.business_entity_id or chain_in.chain_id

                if isinstance(chain_in, ProteinChainInput):
                    r0, r1 = protein_res_spans[chain_in.chain_id]
                    if (t_end - t_start) != (r1 - r0):
                        _raise_error(
                            ErrorCode.INTERNAL,
                            "input_prepare.topology",
                            f"Protein chain {chain_in.chain_id!r} token count {t_end - t_start} != "
                            f"residue count {r1 - r0}.",
                            related_ids={"state_id": sid, "chain_id": chain_in.chain_id},
                        )
                    residue_to_chain[r0:r1] = chain_idx
                    residue_to_token[r0:r1] = np.arange(t_start, t_end, dtype=np.int32)
                    token_to_residue[t_start:t_end] = np.arange(r0, r1, dtype=np.int32)
                    protein_token_mask[t_start:t_end] = True
                    designable_token_mask[t_start:t_end] = editable_mask_global[r0:r1]
                    chain_specs.append(
                        ChainSpec(
                            chain_id=chain_in.chain_id,
                            business_entity_id=biz_ent,
                            copy_index=chain_in.copy_index,
                            kind="protein",
                            ligand_spec=None,
                            residue_span=(r0, r1),
                            token_span=(t_start, t_end),
                            af3_chain_id=af3_cid,
                        )
                    )
                else:
                    ligand_token_mask[t_start:t_end] = True
                    # token_to_residue stays -1 for ligand tokens.
                    chain_specs.append(
                        ChainSpec(
                            chain_id=chain_in.chain_id,
                            business_entity_id=biz_ent,
                            copy_index=chain_in.copy_index,
                            kind="ligand",
                            ligand_spec=chain_in.ligand_spec,
                            residue_span=None,
                            token_span=(t_start, t_end),
                            af3_chain_id=af3_cid,
                        )
                    )

            if tok_cursor != num_tokens:
                _raise_error(
                    ErrorCode.INTERNAL,
                    "input_prepare.topology",
                    f"Token partitioning mismatch in state {sid!r}: consumed {tok_cursor} of {num_tokens}.",
                    related_ids={"state_id": sid},
                )

            topology_digest = sha256_canonical_json({
                "version": SCHEMA_VERSION,
                "state_id": sid,
                "num_residues": num_residues,
                "num_tokens": num_tokens,
                "chains": [
                    {
                        "chain_id": c.chain_id,
                        "af3_chain_id": c.af3_chain_id,
                        "business_entity_id": c.business_entity_id,
                        "copy_index": c.copy_index,
                        "kind": c.kind,
                        "ligand_digest": c.ligand_spec.ligand_digest if c.ligand_spec else None,
                        "residue_span": list(c.residue_span) if c.residue_span else None,
                        "token_span": list(c.token_span),
                    }
                    for c in chain_specs
                ],
                "design_bindings": [
                    {
                        "var_id": b.var_id,
                        "var_indices": list(b.var_indices),
                        "chain_id": b.chain_id,
                        "residue_indices": list(b.residue_indices),
                    }
                    for b in validated_bindings
                ],
            })
            residue_to_chain = freeze_readonly_array(residue_to_chain, dtype=np.int32)
            residue_to_token = freeze_readonly_array(residue_to_token, dtype=np.int32)
            token_to_chain = freeze_readonly_array(token_to_chain, dtype=np.int32)
            token_to_residue = freeze_readonly_array(token_to_residue, dtype=np.int32)
            topo_map = StateTopologyMap(
                state_id=sid,
                chains=tuple(chain_specs),
                residue_to_chain=residue_to_chain,
                residue_to_token=residue_to_token,
                token_to_chain=token_to_chain,
                token_to_residue=token_to_residue,
                design_bindings=tuple(validated_bindings),
                num_residues=num_residues,
                num_tokens=num_tokens,
                topology_digest=topology_digest,
            )

            # Build run-static AF3 bond arrays (including deterministic intra-ligand bonds).
            chem_comp_data = af3_struc_ccd.populate_missing_ccd_data(
                ccd=scoped_ccd,
                chemical_components_data=cleaned_struc.chemical_components_data,
                populate_pdbx_smiles=True,
            )
            full_ligand_ligand_bonds = _extract_intra_ligand_bonds(
                all_tokens=all_tokens,
                scoped_ccd=scoped_ccd,
                chemical_components_data=chem_comp_data,
                existing_ligand_ligand_bonds=ligand_ligand_bonds,
            )
            padding_shapes = af3_features.PaddingShapes(
                num_tokens=token_bucket,
                msa_size=int(state_spec.msa_crop_size),
                num_chains=1000,
                num_templates=int(state_spec.max_templates),
                num_atoms=atom_bucket,
            )
            pl_bond_info = af3_features.PolymerLigandBondInfo.compute_features(
                all_tokens=all_tokens,
                all_token_atoms_layout=all_token_atoms_layout,
                bond_layout=polymer_ligand_bonds,
                padding_shapes=padding_shapes,
            )
            ll_bond_info = af3_features.LigandLigandBondInfo.compute_features(
                all_tokens=all_tokens,
                bond_layout=full_ligand_ligand_bonds,
                padding_shapes=padding_shapes,
            )
            bonds_arrays = AF3BondArrays(
                tokens_to_polymer_ligand_bonds=_to_gather_info_arrays(
                    pl_bond_info.tokens_to_polymer_ligand_bonds
                ),
                tokens_to_ligand_ligand_bonds=_to_gather_info_arrays(
                    ll_bond_info.tokens_to_ligand_ligand_bonds
                ),
            )

            # Token-level static AF3 indices (exact match to TokenFeatures.compute_features).
            residue_index = freeze_readonly_array(
                _pad_to(all_tokens.res_id.astype(np.int32), (token_bucket,), mode="constant", constant_values=0),
                dtype=np.int32,
            )
            token_index = freeze_readonly_array(
                _pad_to(np.arange(1, num_tokens + 1, dtype=np.int32), (token_bucket,), mode="constant", constant_values=0),
                dtype=np.int32,
            )
            token_mask_padded = freeze_readonly_array(
                _pad_to(np.ones((num_tokens,), dtype=bool), (token_bucket,), mode="constant", constant_values=False),
                dtype=bool,
            )
            fixed_protein_aa = freeze_readonly_array(fixed_protein_aa, dtype=np.int32)

            # Build FrozenBackgroundMSA & per-chain isolated Templates & isolated ReferenceStructures.
            background_msa = _build_frozen_background_msa(
                state_spec=state_spec,
                chain_specs=chain_specs,
                chain_inputs_by_id=chain_inputs_by_id,
                fixed_af3_aa_global=fixed_af3_aa_global,
                editable_mask_global=editable_mask_global,
                homolog_mask_global=homolog_mask_global,
                fallback_chain_seqs=fallback_chain_seqs,
                token_bucket=token_bucket,
                msa_sampling=spec.msa_sampling,
                msa_num_msa=int(spec.msa_num_msa),
                root_seed=int(spec.root_seed),
            )
            templates_arrays = _build_per_chain_templates(
                state_spec=state_spec,
                chain_specs=chain_specs,
                chain_inputs_by_id=chain_inputs_by_id,
                token_bucket=token_bucket,
            )
            validated_refs = _validate_reference_structures(
                state_spec.reference_structures, num_tokens=num_tokens, state_id=sid
            )

            # Compute template_residue_mask on residue axis R_s.
            if num_residues > 0 and templates_arrays.atom_mask.shape[0] > 0:
                tpl_any_tok = np.any(templates_arrays.atom_mask, axis=(0, 2))
                template_residue_mask = tpl_any_tok[residue_to_token].astype(bool)
            else:
                template_residue_mask = np.zeros((num_residues,), dtype=bool)

            token_valid_mask = freeze_readonly_array(np.ones((num_tokens,), dtype=bool), dtype=bool)
            pair_valid_mask = freeze_readonly_array(
                np.outer(token_valid_mask, token_valid_mask), dtype=bool
            )
            masks = StateMasks(
                editable_residue_mask=freeze_readonly_array(editable_mask_global, dtype=bool),
                fixed_residue_mask=freeze_readonly_array(~editable_mask_global, dtype=bool),
                msa_homolog_mask=freeze_readonly_array(homolog_mask_global, dtype=bool),
                template_residue_mask=freeze_readonly_array(template_residue_mask, dtype=bool),
                protein_token_mask=freeze_readonly_array(protein_token_mask, dtype=bool),
                ligand_token_mask=freeze_readonly_array(ligand_token_mask, dtype=bool),
                designable_token_mask=freeze_readonly_array(designable_token_mask, dtype=bool),
                token_valid_mask=token_valid_mask,
                pair_valid_mask=pair_valid_mask,
                atom_valid_mask=None,
            )

            feature_seed = (
                int(state_spec.feature_seed)
                if state_spec.feature_seed is not None
                else derive_state_feature_seed(int(spec.root_seed), sid)
            )
            if feature_seed < 0 or feature_seed > 2**32 - 1:
                _raise_error(
                    ErrorCode.CONFIG,
                    "input_prepare.seed",
                    f"feature_seed must be in [0, 2^32 - 1], got {feature_seed}.",
                    related_ids={"state_id": sid},
                )

            ref_date_opt = state_spec.ref_max_modified_date
            if isinstance(ref_date_opt, datetime.date) and not isinstance(ref_date_opt, datetime.datetime):
                ref_date_opt = ref_date_opt.isoformat()
            af3_pipeline_options = {
                "conformer_max_iterations": state_spec.conformer_max_iterations,
                "ref_max_modified_date": ref_date_opt,
                "drop_ligand_leaving_atoms": bool(state_spec.drop_ligand_leaving_atoms),
                "fix_standalone_glycans": bool(state_spec.fix_standalone_glycans),
            }

            static_digest = _hash_arrays(
                {
                    "fixed_protein_aa": fixed_protein_aa,
                    "residue_index": residue_index,
                    "token_index": token_index,
                    "token_mask_padded": token_mask_padded,
                    "tpl_aatype": np.asarray(templates_arrays.aatype),
                    "tpl_pos": np.asarray(templates_arrays.atom_positions),
                    "tpl_mask": np.asarray(templates_arrays.atom_mask),
                    "pl_bond_idxs": np.asarray(bonds_arrays.tokens_to_polymer_ligand_bonds.gather_idxs),
                    "pl_bond_mask": np.asarray(bonds_arrays.tokens_to_polymer_ligand_bonds.gather_mask),
                    "ll_bond_idxs": np.asarray(bonds_arrays.tokens_to_ligand_ligand_bonds.gather_idxs),
                    "ll_bond_mask": np.asarray(bonds_arrays.tokens_to_ligand_ligand_bonds.gather_mask),
                },
                extra={
                    "version": SCHEMA_VERSION,
                    "state_id": sid,
                    "topology_digest": topology_digest,
                    "msa_digest": background_msa.msa_digest,
                    "ligand_digests": [lig.ligand_digest for lig in ligands_list],
                    "bonded_atom_pairs": [
                        [list(p[0]), list(p[1])] for p in state_spec.bonded_atom_pairs
                    ],
                    "af3_pipeline_options": af3_pipeline_options,
                    "token_bucket": token_bucket,
                    "atom_bucket": atom_bucket,
                    "feature_seed": feature_seed,
                    "external_env_digest": external_env_digest,
                    "alphabet_digest": alphabet_digest,
                    "reference_digests": {k: validated_refs[k].reference_digest for k in sorted(validated_refs)},
                    "user_ccd_sha256": (
                        hashlib.sha256(merged_user_ccd.encode("utf-8")).hexdigest()
                        if merged_user_ccd is not None
                        else None
                    ),
                },
            )

            try:
                state_static = StateStaticInput(
                    state_id=sid,
                    fixed_protein_aa=fixed_protein_aa,
                    ligands=tuple(ligands_list),
                    background_msa=background_msa,
                    templates=templates_arrays,
                    bonds=bonds_arrays,
                    residue_index=residue_index,
                    token_index=token_index,
                    token_mask_padded=token_mask_padded,
                    token_bucket=token_bucket,
                    atom_bucket=atom_bucket,
                    feature_seed=feature_seed,
                    external_env_digest=external_env_digest,
                    alphabet_digest=alphabet_digest,
                    reference_structures=validated_refs,
                    user_ccd_mmcif=merged_user_ccd,
                    bonded_atom_pairs=tuple(state_spec.bonded_atom_pairs),
                    af3_pipeline_options=af3_pipeline_options,
                    static_digest=static_digest,
                )
            except Exception as exc:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.state_static",
                    f"Failed constructing StateStaticInput for state {sid!r}: {exc}",
                    related_ids={"state_id": sid},
                )

            state_statics[sid] = state_static
            topology_maps[sid] = topo_map
            static_masks[sid] = masks

        # Enforce zero unbound source slots across all states (M1-core-contracts §1).
        for var_id, L_v in design_space.vars.items():
            missing_slots = sorted(set(range(L_v)) - bound_var_slots[var_id])
            if missing_slots:
                _raise_error(
                    ErrorCode.CONTRACT,
                    "input_prepare.binding",
                    f"Design variable {var_id!r} has unbound source slot(s): {missing_slots}; "
                    "every slot in [0, L_v) must bind to at least one state residue.",
                    related_ids={"var_id": var_id},
                )

        init_vars = _initialize_design_vars(
            spec=spec,
            design_space=design_space,
            inferred_var_seqs=inferred_var_seqs,
        )

        problem_digest = sha256_canonical_json({
            "version": SCHEMA_VERSION,
            "space_digest": design_space.space_digest,
            "precision_policy_digest": spec.precision_policy.policy_digest,
            "states": {
                sid: {
                    "static_digest": state_statics[sid].static_digest,
                    "topology_digest": topology_maps[sid].topology_digest,
                }
                for sid in sorted(state_statics)
            },
        })

        return PreparedProblem(
            design_space=design_space,
            init_vars=init_vars,
            state_statics=state_statics,
            topology_maps=topology_maps,
            static_masks=static_masks,
            problem_digest=problem_digest,
        )


def prepare_problem(spec: ProblemInputSpec) -> PreparedProblem:
    """Convenience functional entrypoint for ``InputPrepare().prepare(spec)``."""
    return InputPrepare().prepare(spec)
