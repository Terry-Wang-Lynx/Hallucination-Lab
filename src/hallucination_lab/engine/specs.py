"""Typed inputs shared by static checks and AF3 preparation."""

from __future__ import annotations

import dataclasses
import datetime
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from hallucination_lab.contracts import (
    BusinessEntityId,
    ChainId,
    DesignBinding,
    LigandSpec,
    MsaSamplingMode,
    PrecisionPolicy,
    ReferenceStructure,
    StateId,
    VarId,
)
from hallucination_lab.engine.alphabet import AA_ALPHABET_AF3, AA_ONE_TO_THREE


@dataclasses.dataclass(frozen=True, kw_only=True)
class TemplateInputSpec:
    """Custom structural template specification for one protein chain."""

    mmcif: str
    query_to_template_map: Mapping[int, int]

    def __post_init__(self) -> None:
        if not isinstance(self.mmcif, str) or not self.mmcif.strip():
            raise ValueError("Template mmcif must be a non-empty string.")
        for pair in self.query_to_template_map.items():
            if any(type(i) is not int or i < 0 for i in pair):
                raise ValueError(f"Expected nonnegative template indices, got {pair}.")
        object.__setattr__(
            self, "query_to_template_map", MappingProxyType(dict(self.query_to_template_map))
        )

    @classmethod
    def from_indices(
        cls, mmcif: str, query_indices: Sequence[int], template_indices: Sequence[int]
    ) -> TemplateInputSpec:
        if len(set(query_indices)) != len(query_indices):
            raise ValueError("Duplicate query_indices in template mapping.")
        return cls(
            mmcif=mmcif, query_to_template_map=dict(zip(query_indices, template_indices, strict=True))
        )


def _check_chain(chain_id, copy_index):
    if not isinstance(chain_id, str) or not chain_id.strip():
        raise ValueError("Expected a non-empty chain_id.")
    if type(copy_index) is not int or copy_index < 1:
        raise ValueError(f"Expected positive copy_index for chain {chain_id!r}.")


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
        _check_chain(self.chain_id, self.copy_index)
        if self.chain_type != "protein" or self.ptms:
            raise ValueError(f"Unsupported chain_type or modifications on protein {self.chain_id!r}.")
        if self.length is not None and (type(self.length) is not int or self.length < 1):
            raise ValueError("Expected a positive protein length.")
        if self.sequence is not None:
            if (
                not isinstance(self.sequence, str)
                or not self.sequence
                or not set(self.sequence).issubset(AA_ONE_TO_THREE)
            ):
                raise ValueError(f"Invalid protein sequence in chain {self.chain_id!r}.")
            if self.length is not None and self.length != len(self.sequence):
                raise ValueError(f"Sequence and length disagree on chain {self.chain_id!r}.")
            object.__setattr__(self, "length", len(self.sequence))
        if self.length is None:
            raise ValueError(f"Chain {self.chain_id!r} requires a sequence or length.")

        if self.fixed_residues is not None:
            for pos, aa in self.fixed_residues.items():
                if type(pos) is not int or not 0 <= pos < self.length or aa not in AA_ONE_TO_THREE:
                    raise ValueError(f"Invalid fixed_residues[{pos!r}] on chain {self.chain_id!r}.")
                if self.sequence and self.sequence[pos] != aa:
                    raise ValueError(
                        f"fixed_residues[{pos}] disagrees with sequence on chain {self.chain_id!r}."
                    )
            object.__setattr__(self, "fixed_residues", MappingProxyType(dict(self.fixed_residues)))

        if self.homolog_site_mask is not None:
            mask = tuple(self.homolog_site_mask)
            if len(mask) != self.length or not all(isinstance(v, (bool, np.bool_)) for v in mask):
                raise ValueError(f"homolog_site_mask must contain {self.length} booleans.")
            object.__setattr__(self, "homolog_site_mask", tuple(map(bool, mask)))
        for name in ("unpaired_msa", "paired_msa"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, "")
            elif not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be an A3M string.")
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
        _check_chain(self.chain_id, self.copy_index)
        if self.chain_type != "ligand" or not isinstance(self.ligand_spec, LigandSpec):
            raise ValueError(f"Expected a ligand chain with a LigandSpec, got {self.chain_id!r}.")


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
