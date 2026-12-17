"""Public data contracts and component Protocols shared across API, core, and storage.

All modules in this layer use only the Python standard library so inspecting configs,
manifests, and results never imports JAX, NumPy, or AlphaFold 3.

Responsibility map (strictly one-way DAG, no circular imports):
- Public domain types, API/runtime records, and Protocols: this module (contracts.py)
- Shared foundation types, enums, diagnostics, and JSON helpers: _contracts_base.py
- Environment setup (XLA/JAX), precision planning, and backend preview: _contracts_env.py
- Evaluation validation, best/final selection, and dedup cache: _contracts_selection.py
- Strict JSON parsing and persisted record schema validation: _contracts_records.py
- Path safety, artifact bindings, static configs, and manifest integrity: _contracts_integrity.py
"""

from __future__ import annotations

import dataclasses
import datetime
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, Literal, Mapping, Protocol, Sequence, TypeAlias, runtime_checkable

from hallucination_lab._contracts_base import (
    ACCELERATED_COMPUTE_BACKENDS as ACCELERATED_COMPUTE_BACKENDS,
    ArrayLike,
    AtomicFeatureMode,
    BiasPlacement as BiasPlacement,
    BoolArray,
    CUDA_IMPLEMENTATIONS as CUDA_IMPLEMENTATIONS,
    CandidateEval,
    ChainId,
    ComputeBackend as ComputeBackend,
    CudaGradPrecision as CudaGradPrecision,
    DEFAULT_IMPLEMENTATION as DEFAULT_IMPLEMENTATION,
    DEFAULT_PRECISION_TIER as DEFAULT_PRECISION_TIER,
    Diagnostic,
    DiscreteCandidate as DiscreteCandidate,
    DiscreteProjectionMode as DiscreteProjectionMode,
    ERROR_EXIT_CODES as ERROR_EXIT_CODES,
    ErrorCode as ErrorCode,
    EvalDirection,
    EvalProtocol as EvalProtocol,
    EvalRngPolicy as EvalRngPolicy,
    ExecutionMode as ExecutionMode,
    FlashAttentionImpl as FlashAttentionImpl,
    FloatArray,
    FloatDtypeName as FloatDtypeName,
    HallucinationLabError as HallucinationLabError,
    HardDecision,
    Implementation as Implementation,
    MatmulPrecision as MatmulPrecision,
    ModelComputeDtype as ModelComputeDtype,
    ModelWeightsStorageDtype as ModelWeightsStorageDtype,
    MultistateVjpMode,
    PrecisionPolicy,
    PrecisionTier as PrecisionTier,
    Receipt,
    RequestStatus,
    Result as Result,
    RunStatus,
    SCHEMA_VERSION,
    SeqChannelSource as SeqChannelSource,
    SeqRepMode,
    SeqRepresentationParams,
    StateId,
    SteBackend as SteBackend,
    TERMINAL_RUN_STATUSES as TERMINAL_RUN_STATUSES,
    VALID_COMPUTE_BACKENDS as VALID_COMPUTE_BACKENDS,
    VALID_CUDA_GRAD_PRECISIONS as VALID_CUDA_GRAD_PRECISIONS,
    VALID_EXECUTION_MODES as VALID_EXECUTION_MODES,
    VALID_IMPLEMENTATIONS as VALID_IMPLEMENTATIONS,
    VALID_MSA_SAMPLING_MODES,
    VALID_PRECISION_TIERS as VALID_PRECISION_TIERS,
    VarId,
    _is_strict_int,
    _require_non_empty_str,
    _to_canonical_jsonable,
    _verify_or_set_digest,
    canonical_typed_json_equal as canonical_typed_json_equal,
    freeze_json_value,
    freeze_shallow_mapping,
    sha256_canonical_json,
    thaw_json_value,
    to_canonical_json_value,
    validate_canonical_json_mapping,
    validate_path_value as validate_path_value,
)
from hallucination_lab._contracts_env import (
    AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS as AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS,
    BALANCED_PAIR_ATTENTION_CHUNK_SIZE as BALANCED_PAIR_ATTENTION_CHUNK_SIZE,
    DEFAULT_CUDA_GRAD_PRECISION as DEFAULT_CUDA_GRAD_PRECISION,
    DETERMINISTIC_XLA_FLAGS as DETERMINISTIC_XLA_FLAGS,
    FIXED_MSA_SELECTION_DERIVATION as FIXED_MSA_SELECTION_DERIVATION,
    JAX_ALLOCATOR_ENV_VAR as JAX_ALLOCATOR_ENV_VAR,
    JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR as JAX_MIXED_BACKEND_DEFAULT_ALLOCATOR,
    LEGACY_DEFAULT_CUDA_GRAD_PRECISION as LEGACY_DEFAULT_CUDA_GRAD_PRECISION,
    STOCK_PAIR_ATTENTION_CHUNK_SIZE as STOCK_PAIR_ATTENTION_CHUNK_SIZE,
    _max_schedule_int as _max_schedule_int,
    build_af3_effective_kernel_policy_from_precision as build_af3_effective_kernel_policy_from_precision,
    build_execution_backend_preview as build_execution_backend_preview,
    configure_deterministic_xla_flags as configure_deterministic_xla_flags,
    configure_jax_client_allocator as configure_jax_client_allocator,
    default_cuda_grad_precision_for_implementation as default_cuda_grad_precision_for_implementation,
    default_implementation_for_tier as default_implementation_for_tier,
    derive_fixed_msa_seed as derive_fixed_msa_seed,
    extract_msa_selection_digests as extract_msa_selection_digests,
    find_af3_precision_policy_violation as find_af3_precision_policy_violation,
    find_fast_cuda_config_incompatibility as find_fast_cuda_config_incompatibility,
    inspect_jax_client_allocator_state as inspect_jax_client_allocator_state,
    inspect_xla_determinism_state as inspect_xla_determinism_state,
    legacy_default_implementation_for_tier as legacy_default_implementation_for_tier,
    normalize_cuda_grad_precision as normalize_cuda_grad_precision,
    resolve_adapter_cuda_grad_precision as resolve_adapter_cuda_grad_precision,
    resolve_default_precision_tier as resolve_default_precision_tier,
    resolve_eval_seed as resolve_eval_seed,
    resolve_execution_plan as resolve_execution_plan,
    resolve_tier_and_implementation as resolve_tier_and_implementation,
    summarize_prepared_msa_selection as summarize_prepared_msa_selection,
    tier_for_implementation as tier_for_implementation,
    validate_af3_precision_policy_contract as validate_af3_precision_policy_contract,
)
from hallucination_lab._contracts_selection import (
    HardEvalDedupCache as HardEvalDedupCache,
    HardEvalPayload as HardEvalPayload,
    is_better_candidate as is_better_candidate,
    select_final_and_best as select_final_and_best,
    validate_candidate_eval as validate_candidate_eval,
    validate_resume_parent_history as validate_resume_parent_history,
    verify_candidate_integrity as verify_candidate_integrity,
    verify_eval_protocol_integrity as verify_eval_protocol_integrity,
)
from hallucination_lab._contracts_records import (
    PRNG_DERIVATION_TAG as PRNG_DERIVATION_TAG,
    ValidatedCandidateInput as ValidatedCandidateInput,
    compute_step_rep_key_digest as compute_step_rep_key_digest,
    loads_json_strict as loads_json_strict,
    reconstruct_candidate_eval_strict as reconstruct_candidate_eval_strict,
    reconstruct_eval_protocol_strict as reconstruct_eval_protocol_strict,
    reconstruct_hard_decision_strict as reconstruct_hard_decision_strict,
    reconstruct_result_strict as reconstruct_result_strict,
    validate_candidate_input_contract as validate_candidate_input_contract,
    validate_candidate_version_contract as validate_candidate_version_contract,
    validate_commit_and_opt_prefix as validate_commit_and_opt_prefix,
    validate_commit_index_entry_against_doc as validate_commit_index_entry_against_doc,
    validate_compatibility_scalars_strict as validate_compatibility_scalars_strict,
    validate_opt_step_record as validate_opt_step_record,
    validate_persisted_rng_state_strict as validate_persisted_rng_state_strict,
    validate_persisted_schedule_state_strict as validate_persisted_schedule_state_strict,
)
from hallucination_lab._contracts_integrity import (
    DISTOGRAM_REQUIRED_ARRAY_KEYS as DISTOGRAM_REQUIRED_ARRAY_KEYS,
    PROBLEM_BLOB_DIR_RELPATH as PROBLEM_BLOB_DIR_RELPATH,
    REQUIRED_STATIC_CONFIG_RELPATHS as REQUIRED_STATIC_CONFIG_RELPATHS,
    SCHEDULE_SPEC_METADATA_KEYS as SCHEDULE_SPEC_METADATA_KEYS,
    compute_distogram_key_digest as compute_distogram_key_digest,
    compute_schedule_total_steps as compute_schedule_total_steps,
    distogram_meta_relpath as distogram_meta_relpath,
    expected_distogram_relpaths as expected_distogram_relpaths,
    is_path_within_directory as is_path_within_directory,
    iter_manifest_indexed_artifacts as iter_manifest_indexed_artifacts,
    iter_snapshot_indexed_artifacts as iter_snapshot_indexed_artifacts,
    parse_problem_blob_relpath as parse_problem_blob_relpath,
    problem_blob_relpath as problem_blob_relpath,
    resolve_distogram_ref_paths as resolve_distogram_ref_paths,
    resolve_planned_total_steps as resolve_planned_total_steps,
    validate_committed_manifest_semantics as validate_committed_manifest_semantics,
    validate_confirmed_snapshot_index as validate_confirmed_snapshot_index,
    validate_destination_outside_sources as validate_destination_outside_sources,
    validate_distogram_ref_binding as validate_distogram_ref_binding,
    validate_done_checkpoint_snapshot_binding as validate_done_checkpoint_snapshot_binding,
    validate_safe_relative_posix_path as validate_safe_relative_posix_path,
    validate_static_config_docs as validate_static_config_docs,
)


# ---------------------------------------------------------------------------
# Domain constants, literal aliases, and helper validators
# ---------------------------------------------------------------------------

DISTOGRAM_BIN_ENDPOINT_CONVENTION: Final[str] = "left_open_right_closed_project_convention"
BusinessEntityId: TypeAlias = str
PyTree: TypeAlias = Any
IntArray: TypeAlias = ArrayLike
DesignVars: TypeAlias = Mapping[VarId, FloatArray]
DesignGrads: TypeAlias = Mapping[VarId, FloatArray]
MsaSamplingMode: TypeAlias = Literal["af3", "fixed"]
DiffKind: TypeAlias = Literal["analytic", "surrogate", "detached"]
RecycleGradMode: TypeAlias = Literal["full", "last_only"]


def _validate_and_freeze_term_descriptions(term_descriptions: Any) -> Mapping[str, str]:
    if not isinstance(term_descriptions, Mapping):
        raise TypeError(
            f"term_descriptions must be a mapping, got {type(term_descriptions).__name__}."
        )
    frozen: dict[str, str] = {}
    for k, v in term_descriptions.items():
        if not isinstance(k, str) or isinstance(k, Enum) or not k.strip():
            raise ValueError("term_descriptions keys must be non-empty non-blank str.")
        if not isinstance(v, str) or isinstance(v, Enum) or not v.strip():
            raise ValueError("term_descriptions values must be non-empty non-blank str.")
        frozen[k] = v
    return MappingProxyType(frozen)


_thaw_json_contracts = thaw_json_value  # Compatibility with older callers.


# ---------------------------------------------------------------------------
# Differentiation semantics declaration and conservative aggregation
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class DiffDeclaration:
    """Explicit backward-pass semantics declared by each pipeline stage."""

    diff_kind: DiffKind
    surrogate_sources: tuple[str, ...] = ()
    detached_branches: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.diff_kind == "analytic" and (self.surrogate_sources or self.detached_branches):
            raise ValueError(
                "analytic DiffDeclaration cannot carry surrogate_sources or detached_branches."
            )
        if self.diff_kind == "surrogate" and not self.surrogate_sources:
            raise ValueError("surrogate DiffDeclaration must declare non-empty surrogate_sources.")
        if self.diff_kind == "detached" and not self.detached_branches and not self.surrogate_sources:
            raise ValueError("detached DiffDeclaration must declare non-empty detached_branches.")


def aggregate_diff_declarations(declarations: Sequence[DiffDeclaration]) -> DiffDeclaration:
    """Combine differentiation declarations from all contributing stages.

    If any contributing path contains a surrogate or detached branch, the
    aggregated status MUST NOT be ``analytic``.
    """
    surrogates: list[str] = []
    detached: list[str] = []
    for decl in declarations:
        for s in decl.surrogate_sources:
            if s not in surrogates:
                surrogates.append(s)
        for d in decl.detached_branches:
            if d not in detached:
                detached.append(d)
    if detached:
        return DiffDeclaration(
            diff_kind="detached",
            surrogate_sources=tuple(surrogates),
            detached_branches=tuple(detached),
        )
    if surrogates:
        return DiffDeclaration(
            diff_kind="surrogate",
            surrogate_sources=tuple(surrogates),
            detached_branches=(),
        )
    return DiffDeclaration(diff_kind="analytic")


# ---------------------------------------------------------------------------
# Immutable topology and per-step model identity
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class LigandSpec:
    """Immutable specification of a given small-molecule ligand (AF3-compatible)."""

    kind: Literal["ccd", "smiles", "user_ccd"]
    ccd_ids: tuple[str, ...] = ()
    smiles: str | None = None
    user_ccd_mmcif: str | None = None
    description: str | None = None
    ligand_digest: str = ""

    def __post_init__(self) -> None:
        if self.kind == "ccd" and (not self.ccd_ids or self.smiles is not None):
            raise ValueError("CCD ligand requires non-empty ccd_ids and smiles=None.")
        if self.kind == "smiles" and (not self.smiles or self.ccd_ids):
            raise ValueError("SMILES ligand requires non-empty smiles and empty ccd_ids.")
        if self.kind == "user_ccd" and (not self.ccd_ids or not self.user_ccd_mmcif):
            raise ValueError("user_ccd ligand requires non-empty ccd_ids and user_ccd_mmcif.")
        object.__setattr__(self, "ccd_ids", tuple(self.ccd_ids))
        _verify_or_set_digest(self, "ligand_digest", self.compute_digest())

    def compute_digest(self) -> str:
        return sha256_canonical_json({
            "kind": self.kind,
            "ccd_ids": list(self.ccd_ids),
            "smiles": self.smiles,
            "user_ccd_mmcif": self.user_ccd_mmcif,
        })

    def verify_digest(self) -> str:
        expected = self.compute_digest()
        if self.ligand_digest != expected:
            raise ValueError(
                f"LigandSpec.ligand_digest mismatch: got {self.ligand_digest!r}, expected {expected!r}."
            )
        return expected


@dataclasses.dataclass(frozen=True, kw_only=True)
class ChainSpec:
    """Static business chain metadata in ``StateTopologyMap``.

    ``business_entity_id`` and ``copy_index`` are permanent business identifiers
    (never altered by sequence mutations), strictly separated from per-step AF3
    ``ModelIdentityFeatures``. ``af3_chain_id`` optionally records the canonical
    AF3 internal chain label (e.g. ``'A'``, ``'B'``) assigned in state order.
    """

    chain_id: ChainId
    business_entity_id: BusinessEntityId
    copy_index: int
    kind: Literal["protein", "ligand"]
    ligand_spec: LigandSpec | None = None
    residue_span: tuple[int, int] | None = None
    token_span: tuple[int, int] = (0, 0)
    af3_chain_id: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str("chain_id", self.chain_id)
        _require_non_empty_str("business_entity_id", self.business_entity_id)
        if self.af3_chain_id is not None:
            _require_non_empty_str("af3_chain_id", self.af3_chain_id)
        if self.copy_index < 1:
            raise ValueError(f"copy_index must be >= 1, got {self.copy_index}.")
        if self.kind == "protein":
            if self.ligand_spec is not None:
                raise ValueError("Protein chain cannot carry ligand_spec.")
            if self.residue_span is None or self.residue_span[1] <= self.residue_span[0]:
                raise ValueError(
                    f"Protein chain requires non-empty residue_span, got {self.residue_span}."
                )
        else:
            if self.ligand_spec is None:
                raise ValueError("Ligand chain requires ligand_spec.")
            if self.residue_span is not None:
                raise ValueError(
                    "Ligand chain must not occupy protein residue axis (residue_span must be None)."
                )
        if self.token_span[1] <= self.token_span[0]:
            raise ValueError(f"Chain requires non-empty token_span, got {self.token_span}.")


@dataclasses.dataclass(frozen=True, kw_only=True)
class DesignBinding:
    """Mapping from global design variable slots to editable protein residues in a state."""

    var_id: VarId
    var_indices: tuple[int, ...]
    chain_id: ChainId
    residue_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        _require_non_empty_str("var_id", self.var_id)
        _require_non_empty_str("chain_id", self.chain_id)
        object.__setattr__(self, "var_indices", tuple(int(i) for i in self.var_indices))
        object.__setattr__(self, "residue_indices", tuple(int(i) for i in self.residue_indices))
        if not self.var_indices or len(self.var_indices) != len(self.residue_indices):
            raise ValueError(
                "DesignBinding requires non-empty equal-length var_indices and residue_indices."
            )
        if len(set(self.residue_indices)) != len(self.residue_indices):
            raise ValueError("Duplicate target residue_indices inside a single DesignBinding.")


@dataclasses.dataclass(frozen=True, kw_only=True)
class DesignSpace:
    """Global design variable space and explicit 20-AA alphabet metadata (v=1)."""

    vars: Mapping[VarId, int]
    aa_alphabet: tuple[str, ...]
    alphabet_digest: str
    space_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not _is_strict_int(self.version) or self.version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported DesignSpace version: {self.version!r}.")
        aa_tuple = tuple(self.aa_alphabet)
        if len(aa_tuple) != 20 or len(set(aa_tuple)) != 20:
            raise ValueError("DesignSpace.aa_alphabet must have 20 unique standard amino acid letters.")
        object.__setattr__(self, "aa_alphabet", aa_tuple)
        _require_non_empty_str("alphabet_digest", self.alphabet_digest)
        frozen_vars: dict[VarId, int] = {}
        for var_id, length in self.vars.items():
            _require_non_empty_str("var_id", var_id)
            if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
                raise ValueError(f"DesignSpace var {var_id!r} must have length > 0, got {length!r}.")
            frozen_vars[var_id] = length
        object.__setattr__(self, "vars", MappingProxyType(frozen_vars))
        _verify_or_set_digest(self, "space_digest", self.compute_digest())

    def compute_digest(self) -> str:
        return sha256_canonical_json({
            "version": self.version,
            "vars": {k: self.vars[k] for k in sorted(self.vars)},
            "aa_alphabet": list(self.aa_alphabet),
            "alphabet_digest": self.alphabet_digest,
        })

    def verify_digest(self) -> str:
        expected = self.compute_digest()
        if self.space_digest != expected:
            raise ValueError(
                f"DesignSpace.space_digest mismatch: got {self.space_digest!r}, expected {expected!r}."
            )
        return expected


def _validate_per_var_aa_shapes(
    name: str,
    mapping: Mapping[VarId, ArrayLike],
    design_space: DesignSpace,
) -> None:
    for var_id, arr in mapping.items():
        if var_id not in design_space.vars:
            raise ValueError(
                f"{name} contains unknown var_id {var_id!r}; "
                f"expected subset of {sorted(design_space.vars)}."
            )
        if not hasattr(arr, "shape"):
            raise TypeError(f"{name}[{var_id!r}] must be an ArrayLike, got {type(arr).__name__}.")
        expected_shape = (design_space.vars[var_id], 20)
        if tuple(arr.shape) != expected_shape:
            raise ValueError(
                f"{name}[{var_id!r}] must have exact shape {expected_shape}, got {tuple(arr.shape)}."
            )


def validate_aa_bias_shapes(
    aa_bias: FloatArray | Mapping[VarId, FloatArray] | None,
    design_space: DesignSpace,
) -> None:
    """Pre-trace structural validation for global ``(20,)`` or per-var ``(L_v, 20)`` bias.

    Explicitly rejects ambiguous or implicitly-broadcastable shapes such as
    bare ``(L_v, 20)``, ``(1, 20)``, ``(20, 1)``, unknown ``VarId`` keys, or
    per-var arrays whose leading length does not equal ``design_space.vars[v]``.
    """
    if aa_bias is None:
        return
    if isinstance(aa_bias, Mapping):
        _validate_per_var_aa_shapes("aa_bias", aa_bias, design_space)
        return
    if not hasattr(aa_bias, "shape"):
        raise TypeError(
            f"Global aa_bias must be an ArrayLike of shape (20,) or Mapping[VarId, ArrayLike], "
            f"got {type(aa_bias).__name__}."
        )
    if tuple(aa_bias.shape) != (20,):
        raise ValueError(
            f"Global aa_bias must have exact shape (20,) (use Mapping[VarId, (L_v, 20)] "
            f"for position-specific bias); got {tuple(aa_bias.shape)}."
        )


def validate_allowed_aa_mask_shapes(
    allowed_aa_mask: Mapping[VarId, BoolArray] | None,
    design_space: DesignSpace,
) -> None:
    """Pre-trace structural validation for per-var ``allowed_aa_mask`` ``(L_v, 20)``."""
    if allowed_aa_mask is None:
        return
    if not isinstance(allowed_aa_mask, Mapping):
        raise TypeError(
            f"allowed_aa_mask must be Mapping[VarId, BoolArray] | None, got {type(allowed_aa_mask).__name__}."
        )
    _validate_per_var_aa_shapes("allowed_aa_mask", allowed_aa_mask, design_space)


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateTopologyMap:
    """Run-static chain, residue, and token topology for one state (v=1).

    Contains NO mutable atom indices and NO mutable AF3 entity_id/sym_id.
    """

    state_id: StateId
    chains: tuple[ChainSpec, ...]
    residue_to_chain: IntArray
    residue_to_token: IntArray
    token_to_chain: IntArray
    token_to_residue: IntArray
    design_bindings: tuple[DesignBinding, ...]
    num_residues: int
    num_tokens: int
    topology_digest: str
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_non_empty_str("state_id", self.state_id)
        _require_non_empty_str("topology_digest", self.topology_digest)
        object.__setattr__(self, "chains", tuple(self.chains))
        object.__setattr__(self, "design_bindings", tuple(self.design_bindings))
        if self.num_residues < 0 or self.num_tokens <= 0 or self.num_tokens < self.num_residues:
            raise ValueError(
                f"Invalid topology counts: num_residues={self.num_residues}, num_tokens={self.num_tokens}."
            )


@dataclasses.dataclass(frozen=True, kw_only=True)
class ModelIdentityFeatures:
    """Per-step AF3 model identity arrays derived from the full discrete chain sequences.

    Strictly separated from run-static ``StateTopologyMap`` business identities.
    Passed as traced arrays to ``AF3Adapter``; ``identity_digest`` must not enter
    JIT compilation keys.
    """

    asym_id: IntArray       # int32[(token_bucket,)]
    entity_id: IntArray     # int32[(token_bucket,)]
    sym_id: IntArray        # int32[(token_bucket,)]
    token_bucket: int
    identity_digest: str
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_non_empty_str("identity_digest", self.identity_digest)
        if self.token_bucket <= 0:
            raise ValueError(f"token_bucket must be > 0, got {self.token_bucket}.")


@dataclasses.dataclass(frozen=True, kw_only=True)
class GatherInfoArrays:
    """Backend-agnostic mirror of AF3 ``atom_layout.GatherInfo`` arrays."""

    gather_idxs: IntArray
    gather_mask: BoolArray
    input_shape: IntArray


@dataclasses.dataclass(frozen=True, kw_only=True)
class AF3AtomFeatures:
    """Concrete AF3 atomic-level input arrays for ``evoformer_conditioning``."""

    ref_pos: FloatArray               # float32[(token_bucket, 24, 3)]
    ref_mask: BoolArray               # bool[(token_bucket, 24)]
    ref_element: IntArray             # int32[(token_bucket, 24)]
    ref_charge: FloatArray            # float32[(token_bucket, 24)]
    ref_atom_name_chars: IntArray     # int32[(token_bucket, 24, 4)]
    ref_space_uid: IntArray           # int32[(token_bucket, 24)]
    pred_dense_atom_mask: BoolArray   # bool[(token_bucket, 24)]
    token_atoms_to_queries: GatherInfoArrays
    tokens_to_queries: GatherInfoArrays
    tokens_to_keys: GatherInfoArrays
    queries_to_keys: GatherInfoArrays
    queries_to_token_atoms: GatherInfoArrays


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepAtomMap:
    """Per-build atom-axis layout and AF3 reference-conformer arrays (pre-trace, v=1).

    Under ``fixed_x``, binds the static UNK backbone carrier (independent of real
    hard candidate identity). Under ``dynamic_argmax``, binds the single pre-trace
    hard decision and sequential ``feature_seed`` conformer build; never reused
    across mutated hard sequences.

    Axis & storage contract:
    - ``num_active_atoms`` is the logical active heavy-atom count (``0 <= num_active_atoms <= atom_bucket``).
    - ``atom_to_token`` has padded shape ``(atom_bucket,)`` (``int32``, inactive padded slots ``-1``)
      so all numeric arrays remain shape-stable within ``(token_bucket, atom_bucket)``.
    - ``token_atom_spans`` has logical shape ``(T_s, 2)`` with half-open ``[start, end)``
      ranges inside ``[0, num_active_atoms)``.
    - Neither ``num_active_atoms`` nor ``atom_map_digest`` may enter JIT compile keys.
    """

    atom_to_token: IntArray
    token_atom_spans: IntArray
    chain_atom_spans: Mapping[ChainId, tuple[int, int]]
    token_bucket: int
    atom_bucket: int
    atomic_feature_mode: AtomicFeatureMode
    feature_seed: int
    external_env_digest: str
    atom_map_digest: str
    af3_atom_features: AF3AtomFeatures
    num_active_atoms: int = 0
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_non_empty_str("atom_map_digest", self.atom_map_digest)
        _require_non_empty_str("external_env_digest", self.external_env_digest)
        if self.token_bucket <= 0 or self.atom_bucket <= 0:
            raise ValueError("token_bucket and atom_bucket must be > 0.")
        if (
            not isinstance(self.num_active_atoms, int)
            or isinstance(self.num_active_atoms, bool)
            or not (0 <= self.num_active_atoms <= self.atom_bucket)
        ):
            raise ValueError(
                f"num_active_atoms must be int in [0, {self.atom_bucket}], got {self.num_active_atoms!r}."
            )
        if hasattr(self.atom_to_token, "shape") and tuple(self.atom_to_token.shape) != (self.atom_bucket,):
            raise ValueError(
                f"atom_to_token must have padded shape ({self.atom_bucket},), "
                f"got {tuple(self.atom_to_token.shape)}."
            )
        object.__setattr__(
            self,
            "chain_atom_spans",
            MappingProxyType({
                str(k): (int(v[0]), int(v[1])) for k, v in self.chain_atom_spans.items()
            }),
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class AF3TemplateArrays:
    """Run-static AF3 template arrays for one state (padded to ``token_bucket``)."""

    aatype: IntArray            # int32[(num_templates, token_bucket)]
    atom_positions: FloatArray  # float32[(num_templates, token_bucket, 24, 3)]
    atom_mask: BoolArray        # bool[(num_templates, token_bucket, 24)]


@dataclasses.dataclass(frozen=True, kw_only=True)
class AF3BondArrays:
    """Run-static AF3 covalent bond GatherInfo arrays for ``_embed_bonds``."""

    tokens_to_polymer_ligand_bonds: GatherInfoArrays
    tokens_to_ligand_ligand_bonds: GatherInfoArrays


@dataclasses.dataclass(frozen=True, kw_only=True)
class ReferenceStructure:
    """Isolated reference structure for loss evaluation / comparison ONLY.

    MUST NEVER enter AF3 template channels.
    """

    name: str
    coordinates: FloatArray
    atom_mask: BoolArray
    token_indices: IntArray | None = None
    metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    reference_digest: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_str("name", self.name)
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata))


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateMasks:
    """Explicit boolean masks on residue, token, pair, and atom axes (v=1)."""

    editable_residue_mask: BoolArray   # bool[(R_s,)]
    fixed_residue_mask: BoolArray      # bool[(R_s,)] == ~editable_residue_mask
    msa_homolog_mask: BoolArray        # bool[(R_s,)] orthogonal to editable_residue_mask
    template_residue_mask: BoolArray   # bool[(R_s,)]
    protein_token_mask: BoolArray      # bool[(T_s,)]
    ligand_token_mask: BoolArray       # bool[(T_s,)]
    designable_token_mask: BoolArray   # bool[(T_s,)]
    token_valid_mask: BoolArray        # bool[(T_s,)] (logical unpadded)
    pair_valid_mask: BoolArray         # bool[(T_s, T_s)]
    atom_valid_mask: BoolArray | None = None  # bool[(A_s,)] populated per StepAtomMap
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class FrozenBackgroundMSA:
    """Run-static frozen background MSA arrays and exact query-cell provenance."""

    static_rows: IntArray                      # int8/int32[(msa_bucket, token_bucket)]
    msa_mask: BoolArray                        # bool[(msa_bucket, token_bucket)]
    deletion_matrix: IntArray                  # int8/int32[(msa_bucket, token_bucket)]
    is_query_cell: BoolArray                   # bool[(msa_bucket, token_bucket)]
    static_homolog_profile_counts: FloatArray  # float32[(token_bucket, 31)] non-query counts
    effective_unpaired_depth: FloatArray       # float32[(token_bucket,)] N_c (>=1); 1 for masked/query-only
    static_deletion_mean: FloatArray           # float32[(token_bucket,)] sum(del)/N_c (query row included)
    num_alignments: IntArray                   # int32[()]
    msa_bucket: int
    need_msa_pairing: bool
    resolve_msa_overlaps: bool
    msa_digest: str
    # Fixed-MSA selection provenance (all default to AF3 mode / None for full backward compatibility).
    msa_sampling: MsaSamplingMode = "af3"
    msa_budget: int | None = None
    source_num_alignments: int | None = None
    selected_row_indices: IntArray | None = None
    msa_selection_seed: int | None = None
    msa_selection_digest: str | None = None


_ALLOWED_AF3_PIPELINE_OPTION_KEYS: Final[frozenset[str]] = frozenset({
    "conformer_max_iterations",
    "ref_max_modified_date",
    "drop_ligand_leaving_atoms",
    "fix_standalone_glycans",
})


def _validate_and_freeze_bonded_atom_pairs(
    pairs: Sequence[tuple[tuple[str, int, str], tuple[str, int, str]]],
) -> tuple[tuple[tuple[str, int, str], tuple[str, int, str]], ...]:
    normalized: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []
    for idx, pair in enumerate(pairs):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(
                f"bonded_atom_pairs[{idx}] must be a 2-tuple of (chain_id, res_id, atom_name) endpoints."
            )
        endpoints: list[tuple[str, int, str]] = []
        for end_i, ep in enumerate(pair):
            if not isinstance(ep, (tuple, list)) or len(ep) != 3:
                raise ValueError(
                    f"bonded_atom_pairs[{idx}][{end_i}] must be a 3-tuple (chain_id, res_id, atom_name)."
                )
            cid, rid, aname = ep
            _require_non_empty_str(f"bonded_atom_pairs[{idx}][{end_i}].chain_id", cid)
            if not isinstance(rid, int) or isinstance(rid, bool) or rid < 1:
                raise ValueError(
                    f"bonded_atom_pairs[{idx}][{end_i}].res_id must be 1-based positive int, got {rid!r}."
                )
            _require_non_empty_str(f"bonded_atom_pairs[{idx}][{end_i}].atom_name", aname)
            endpoints.append((cid, rid, aname))
        normalized.append((endpoints[0], endpoints[1]))
    return tuple(normalized)


def _validate_and_freeze_af3_pipeline_options(
    options: Mapping[str, Any],
) -> Mapping[str, Any]:
    if not isinstance(options, Mapping):
        raise TypeError(
            f"af3_pipeline_options must be a Mapping, got {type(options).__name__}."
        )
    unknown = set(options.keys()) - _ALLOWED_AF3_PIPELINE_OPTION_KEYS
    if unknown:
        raise ValueError(
            f"Unknown af3_pipeline_options keys: {sorted(unknown)}; "
            f"allowed keys are {sorted(_ALLOWED_AF3_PIPELINE_OPTION_KEYS)}."
        )
    validated: dict[str, Any] = {}
    if "conformer_max_iterations" in options:
        val = options["conformer_max_iterations"]
        if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val <= 0):
            raise ValueError(
                f"af3_pipeline_options[conformer_max_iterations] must be positive int or None, got {val!r}."
            )
        validated["conformer_max_iterations"] = val
    if "ref_max_modified_date" in options:
        val = options["ref_max_modified_date"]
        if isinstance(val, datetime.date) and not isinstance(val, datetime.datetime):
            val = val.isoformat()
        if val is not None:
            if not isinstance(val, str):
                raise ValueError(
                    f"af3_pipeline_options[ref_max_modified_date] must be ISO date str or None, got {val!r}."
                )
            datetime.date.fromisoformat(val)
        validated["ref_max_modified_date"] = val
    for bool_key in ("drop_ligand_leaving_atoms", "fix_standalone_glycans"):
        if bool_key in options:
            val = options[bool_key]
            if not isinstance(val, bool):
                raise ValueError(
                    f"af3_pipeline_options[{bool_key!r}] must be bool, got {val!r}."
                )
            validated[bool_key] = val
    return freeze_json_value(validated)


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateStaticInput:
    """Run-static per-state data container (read-only, v=1).

    ``fixed_protein_aa`` is indexed in ``DesignSpace.aa_alphabet`` order
    (``0..19`` at fixed protein residues, sentinel ``-1`` at editable residues).
    ``bonded_atom_pairs`` preserves raw user covalent bonds in business
    ``(chain_id, 1-based res_id, atom_name)`` coordinates for step atom-map
    reconstruction; ``af3_pipeline_options`` stores strictly validated known
    AF3 preprocessing flags. Both are bound into ``static_digest``.
    """

    state_id: StateId
    fixed_protein_aa: IntArray         # int32[(R_s,)] in DesignSpace.aa_alphabet order; -1 at editable
    ligands: tuple[LigandSpec, ...]
    background_msa: FrozenBackgroundMSA
    templates: AF3TemplateArrays
    bonds: AF3BondArrays
    residue_index: IntArray            # int32[(token_bucket,)]
    token_index: IntArray              # int32[(token_bucket,)]
    token_mask_padded: BoolArray       # bool[(token_bucket,)]
    token_bucket: int
    atom_bucket: int
    feature_seed: int
    external_env_digest: str
    alphabet_digest: str = ""
    reference_structures: Mapping[str, ReferenceStructure] = dataclasses.field(default_factory=dict)
    user_ccd_mmcif: str | None = None
    bonded_atom_pairs: tuple[tuple[tuple[str, int, str], tuple[str, int, str]], ...] = ()
    af3_pipeline_options: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    static_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_non_empty_str("state_id", self.state_id)
        object.__setattr__(self, "ligands", tuple(self.ligands))
        object.__setattr__(self, "reference_structures", freeze_shallow_mapping(self.reference_structures))
        object.__setattr__(
            self,
            "bonded_atom_pairs",
            _validate_and_freeze_bonded_atom_pairs(self.bonded_atom_pairs),
        )
        object.__setattr__(
            self,
            "af3_pipeline_options",
            _validate_and_freeze_af3_pipeline_options(self.af3_pipeline_options),
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class PreparedProblem:
    """Immutable static output of ``InputPrepare.prepare``."""

    design_space: DesignSpace
    init_vars: DesignVars
    state_statics: Mapping[StateId, StateStaticInput]
    topology_maps: Mapping[StateId, StateTopologyMap]
    static_masks: Mapping[StateId, StateMasks]
    problem_digest: str
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "init_vars", freeze_shallow_mapping(self.init_vars))
        object.__setattr__(self, "state_statics", freeze_shallow_mapping(self.state_statics))
        object.__setattr__(self, "topology_maps", freeze_shallow_mapping(self.topology_maps))
        object.__setattr__(self, "static_masks", freeze_shallow_mapping(self.static_masks))


# ---------------------------------------------------------------------------
# Sequence representation, binding, and step features
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class SeqRepresentation:
    """In-trace sequence representation over global design variables (v=1).

    Retains temperature-scaled ``probs`` (soft) and unscaled ``pssm``
    alongside ``continuous_seq`` (pseudo) and per-channel
    injected tensors. All 20-AA axes are in ``DesignSpace.aa_alphabet`` order.
    """

    mode: SeqRepMode
    continuous_seq: Mapping[VarId, FloatArray]   # pseudo: (L_v, 20) param_dtype
    probs: Mapping[VarId, FloatArray]            # temp-scaled soft: (L_v, 20)
    pssm: Mapping[VarId, FloatArray]             # unscaled softmax(alpha*X+b): (L_v, 20)
    hard_one_hot: Mapping[VarId, FloatArray]     # exact one-hot (or custom_jvp STE)
    hard_aa_ids: Mapping[VarId, IntArray]        # int32[(L_v,)] from unique H_k
    token_seq: Mapping[VarId, FloatArray]        # selected channel tensor for token aatype
    msa_query_seq: Mapping[VarId, FloatArray]    # selected channel tensor for MSA query cells
    profile_seq: Mapping[VarId, FloatArray]      # selected channel tensor for MSA profile
    diff_declaration: DiffDeclaration
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateSeqBinding:
    """Full protein residue-axis ``R_s`` sequence binding for one state (v=1).

    All 20-AA axes remain in ``DesignSpace.aa_alphabet`` order; permutation to
    AF3 canonical 20-AA order happens once in ``FeatureStrategy.assemble_step_features``.
    """

    state_id: StateId
    continuous_seq: FloatArray      # Float[(R_s, 20)]
    probs: FloatArray               # Float[(R_s, 20)]
    pssm: FloatArray                # Float[(R_s, 20)]
    token_seq: FloatArray           # Float[(R_s, 20)]
    msa_query_seq: FloatArray       # Float[(R_s, 20)]
    profile_seq: FloatArray         # Float[(R_s, 20)]
    hard_aa_ids: IntArray           # Int[(R_s,)]
    diff_declaration: DiffDeclaration
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateStepFeatures:
    """In-trace AF3 Trunk+Distogram input tensors assembled for one state (v=1).

    Passed alongside ``StepAtomMap`` and ``ModelIdentityFeatures`` into
    ``AF3Adapter.forward``. Use ``core.pytree.pack_step_features`` when crossing
    JAX ``jit``/``vjp`` boundaries so dynamic digests never enter compile keys.
    """

    state_id: StateId
    # Token-level features (padded to token_bucket, AF3 canonical 31-channel order)
    aatype_feat: FloatArray          # Float[(token_bucket, 31)]
    residue_index: IntArray          # Int[(token_bucket,)]
    token_index: IntArray            # Int[(token_bucket,)]
    token_mask: BoolArray            # Bool[(token_bucket,)]
    editable_token_mask: BoolArray   # Bool[(token_bucket,)]
    num_tokens: int                  # logical unpadded T_s
    token_bucket: int
    # MSA features (padded to msa_bucket x token_bucket)
    msa_static_rows: IntArray        # Int[(msa_bucket, token_bucket)]
    msa_mask: BoolArray              # Bool[(msa_bucket, token_bucket)]
    deletion_matrix: IntArray        # Int[(msa_bucket, token_bucket)]
    is_query_cell: BoolArray         # Bool[(msa_bucket, token_bucket)]
    msa_query_seq_32: FloatArray     # Float[(token_bucket, 32)]
    profile: FloatArray              # Float[(token_bucket, 31)]
    deletion_mean: FloatArray        # Float[(token_bucket,)]
    num_alignments: IntArray         # Int[()]
    # Static templates & bonds
    templates: AF3TemplateArrays
    bonds: AF3BondArrays
    # Provenance & semantics (host-only metadata; never in JIT compile keys)
    topology_digest: str
    atom_map_digest: str
    identity_digest: str
    atomic_feature_mode: AtomicFeatureMode
    seq_rep_mode: SeqRepMode
    msa_query_grad: bool = True
    profile_grad: bool = True
    msa_sampling: MsaSamplingMode = "af3"
    msa_selection_digest: str | None = None
    diff_declaration: DiffDeclaration = dataclasses.field(
        default_factory=lambda: DiffDeclaration(diff_kind="analytic")
    )
    version: int = SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Distogram, forward, loss, backward, schedule, optimizer, and timeline records
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class DistogramOutput:
    """Logical-slice AF3 Distogram head output (v=1)."""

    logits: FloatArray               # Float[(T_s, T_s, 64)] output_dtype
    probs: FloatArray                # Float[(T_s, T_s, 64)] output_dtype
    bin_edges: FloatArray            # Float[(63,)] output_dtype
    contact_probs: FloatArray        # Float[(T_s, T_s)] output_dtype
    pair_valid_mask: BoolArray       # Bool[(T_s, T_s)]
    topology_digest: str
    atom_map_digest: str
    identity_digest: str
    bin_endpoint_convention: str = DISTOGRAM_BIN_ENDPOINT_CONVENTION
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateForwardOutput:
    """Single-state AF3 Trunk + Distogram output (without Diffusion, v=1).

    In Two-Pass VJP, ``core.pytree.pack_forward_output`` extracts ALL
    differentiable leaves (``distogram.{logits,probs,contact_probs}`` plus any
    differentiable tensors inside ``aux_outputs``) so Loss cotangents are never
    dropped.
    """

    state_id: StateId
    distogram: DistogramOutput
    aux_outputs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    recycle_count: int = 0
    recycle_grad_mode: RecycleGradMode = "full"
    model_digest: str = ""
    weights_digest: str = ""
    topology_digest: str = ""
    atom_map_digest: str = ""
    identity_digest: str = ""
    precision_policy_digest: str = ""
    finite_ok: BoolArray | bool = True
    diff_declaration: DiffDeclaration = dataclasses.field(
        default_factory=lambda: DiffDeclaration(diff_kind="analytic")
    )
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class StateLossView:
    """Read-only inputs to a loss function for a single model state."""

    state_id: StateId
    forward_out: StateForwardOutput
    distogram: DistogramOutput
    topology_map: StateTopologyMap
    atom_map: StepAtomMap
    identity_features: ModelIdentityFeatures
    masks: StateMasks
    seq_binding: StateSeqBinding
    static_context: StateStaticInput
    reference_structures: Mapping[str, ReferenceStructure]


@dataclasses.dataclass(frozen=True, kw_only=True)
class LossMetadata:
    """Mandatory extension identity & comparability metadata for every Loss."""

    loss_id: str
    loss_version: str
    params: Mapping[str, Any]
    term_descriptions: Mapping[str, str]
    direction: EvalDirection
    comparability_scope: str
    diff_declaration: DiffDeclaration = dataclasses.field(
        default_factory=lambda: DiffDeclaration(diff_kind="analytic")
    )

    def __post_init__(self) -> None:
        _require_non_empty_str("loss_id", self.loss_id)
        _require_non_empty_str("loss_version", self.loss_version)
        _require_non_empty_str("comparability_scope", self.comparability_scope)
        if self.direction not in ("minimize", "maximize"):
            raise ValueError("LossMetadata.direction must be 'minimize' or 'maximize'.")
        if not isinstance(self.diff_declaration, DiffDeclaration):
            raise TypeError(
                f"LossMetadata.diff_declaration must be DiffDeclaration, got {type(self.diff_declaration).__name__}."
            )
        plain_params = validate_canonical_json_mapping(self.params, field="params")
        object.__setattr__(self, "params", freeze_json_value(plain_params))
        object.__setattr__(
            self,
            "term_descriptions",
            _validate_and_freeze_term_descriptions(self.term_descriptions),
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class LossInput:
    """Input bundle to ``Loss.compute`` (supports multistate & direct dependencies)."""

    states: Mapping[StateId, StateLossView]
    design_vars: DesignVars | None
    seq_rep: SeqRepresentation | None
    sched_params: Mapping[str, Any]
    loss_cfg: Mapping[str, Any]


@dataclasses.dataclass(frozen=True, kw_only=True)
class LossOutput:
    """Scalar differentiable objective and per-term breakdown."""

    total_loss: FloatArray           # Float[()] loss_dtype
    terms: Mapping[str, FloatArray]  # each Float[()]
    metadata: LossMetadata
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class GradRecord:
    """Gradient diagnostics and conservatively aggregated backward semantics (v=1)."""

    diff_status: DiffKind
    surrogate_sources: tuple[str, ...] = ()
    detached_branches: tuple[str, ...] = ()
    finite_ok: bool = True
    vjp_mode: MultistateVjpMode = "joint"
    grad_norms: Mapping[VarId, float] = dataclasses.field(default_factory=dict)
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class ScheduleState:
    """Schedule state defined on closed interval ``[0, total_steps]``."""

    step_index: int
    total_steps: int
    is_terminal: bool
    phase_id: str
    rep_params: SeqRepresentationParams
    atomic_feature_mode: AtomicFeatureMode
    recycle_count: int
    recycle_grad_mode: RecycleGradMode = "full"
    loss_params: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    opt_params: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    internal_state: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    schedule_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.total_steps < 0:
            raise ValueError(f"total_steps must be >= 0, got {self.total_steps}.")
        if not (0 <= self.step_index <= self.total_steps):
            raise ValueError(
                f"step_index={self.step_index} outside closed interval [0, {self.total_steps}]."
            )
        if self.is_terminal != (self.step_index == self.total_steps):
            raise ValueError(
                f"is_terminal={self.is_terminal} inconsistent with step_index={self.step_index}, "
                f"total_steps={self.total_steps}."
            )
        if self.recycle_count < 0:
            raise ValueError(f"recycle_count must be >= 0, got {self.recycle_count}.")
        _require_non_empty_str("phase_id", self.phase_id)


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepObs:
    """Optional read-only scalar observation passed into ``Optimizer.step`` / adaptive schedule."""

    step_index: int
    total_loss: float
    terms: Mapping[str, float]


@dataclasses.dataclass(frozen=True, kw_only=True)
class OptimizerMetadata:
    """Mandatory extension identity & state compatibility metadata for every Optimizer."""

    optimizer_id: str
    optimizer_version: str
    state_version: int
    params: Mapping[str, Any]
    restore_compatibility: str

    def __post_init__(self) -> None:
        _require_non_empty_str("optimizer_id", self.optimizer_id)
        _require_non_empty_str("optimizer_version", self.optimizer_version)
        if isinstance(self.state_version, bool) or not isinstance(self.state_version, int) or self.state_version < 1:
            raise ValueError("OptimizerMetadata.state_version must be a non-bool int >= 1.")
        _require_non_empty_str("restore_compatibility", self.restore_compatibility)
        plain_params = validate_canonical_json_mapping(self.params, field="params")
        object.__setattr__(self, "params", freeze_json_value(plain_params))


@dataclasses.dataclass(frozen=True, kw_only=True)
class OptimizerState:
    """Opaque optimizer state owned exclusively by the active Optimizer (v=1)."""

    optimizer_id: str
    optimizer_version: str
    state_version: int
    step: int
    payload: PyTree


@dataclasses.dataclass(frozen=True, kw_only=True)
class LoopState:
    """Exact logical state point ``k`` tuple ``(V_k, O_k, S_k, K_k, H_k)``."""

    step_index: int
    commit_seq: int
    design_vars: DesignVars
    optimizer_state: OptimizerState
    schedule_state: ScheduleState
    rng_state: Mapping[str, Any]
    hard_decision: HardDecision
    best_eval: CandidateEval | None = None
    final_eval: CandidateEval | None = None
    schedule_spec_digest: str = ""
    problem_digest: str = ""
    msa_sampling: MsaSamplingMode | None = None
    adapter_identity_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.schedule_spec_digest, str):
            raise ValueError(
                "LoopState.schedule_spec_digest must be a str, "
                f"got {type(self.schedule_spec_digest).__name__}."
            )
        if not isinstance(self.problem_digest, str):
            raise ValueError(
                "LoopState.problem_digest must be a str, "
                f"got {type(self.problem_digest).__name__}."
            )
        if self.msa_sampling is not None and (
            not isinstance(self.msa_sampling, str)
            or self.msa_sampling not in VALID_MSA_SAMPLING_MODES
        ):
            raise ValueError(
                f"LoopState.msa_sampling must be one of {sorted(VALID_MSA_SAMPLING_MODES)} or None, "
                f"got {self.msa_sampling!r}."
            )
        if not isinstance(self.adapter_identity_digest, str):
            raise ValueError(
                "LoopState.adapter_identity_digest must be a str, "
                f"got {type(self.adapter_identity_digest).__name__}."
            )


# ---------------------------------------------------------------------------
# Public API, runtime, and storage records
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class Request:
    """Public operation request record."""

    operation: str
    version: int = SCHEMA_VERSION
    inputs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    config: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    overrides: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedConfig:
    """Immutable resolved configuration record with per-field provenance."""

    raw: Mapping[str, Any]
    effective: Mapping[str, Any]
    sources: Mapping[str, str]
    precision_policy: PrecisionPolicy
    config_digest: str
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class Snapshot:
    """Confirmed restorable snapshot metadata."""

    run_id: str
    commit_seq: int
    step_index: int
    compatibility: Mapping[str, Any]
    integrity_digest: str
    state_ref: str
    eval_protocol_digest: str
    alphabet_digest: str
    precision_policy_digest: str
    version: int = SCHEMA_VERSION


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunRecord:
    """Authoritative committed job manifest record."""

    run_id: str
    revision: int
    run_status: RunStatus
    config_digest: str
    input_digest: str
    provenance: Mapping[str, Any]
    parent_ref: Mapping[str, Any] | None = None
    events: tuple[Mapping[str, Any], ...] = ()
    artifacts: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    version: int = SCHEMA_VERSION


VALID_OPERATIONS: Final[tuple[str, ...]] = (
    "check",
    "score",
    "run",
    "status",
    "checkpoint",
    "resume",
    "stop",
    "export",
    "batch",
)
VALID_OPERATION_SET: Final[frozenset[str]] = frozenset(VALID_OPERATIONS)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ParameterSpec:
    """Single authoritative declaration for a configurable field."""

    path: str
    type_name: str
    required: bool = False
    default: Any = None
    has_default: bool = True
    unit: str | None = None
    constraints: str = ""
    description: str = ""
    nullable: bool = False
    is_path: bool = False
    immutable_override: bool = False

    def __post_init__(self) -> None:
        _require_non_empty_str("path", self.path)
        _require_non_empty_str("type_name", self.type_name)
        plain_default = to_canonical_json_value(
            self.default,
            allow_enum=False,
            strict_keys=True,
        )
        object.__setattr__(self, "default", freeze_json_value(plain_default))


def _validate_extension_spec_str(spec: str) -> tuple[str, str]:
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError(
            f"ExtensionRef spec must be dotted.module:attribute, got {spec!r}."
        )
    parts = spec.split(":")
    if len(parts) != 2:
        raise ValueError(
            f"ExtensionRef spec must contain exactly one :, got {spec!r}."
        )
    mod_name, attr_name = parts
    if not mod_name or not attr_name:
        raise ValueError(
            f"ExtensionRef spec requires non-empty module and attribute, got {spec!r}."
        )
    if any(not seg.isidentifier() for seg in mod_name.split(".")):
        raise ValueError(
            f"ExtensionRef module path must be valid dotted Python identifiers, got {mod_name!r}."
        )
    if any(not seg.isidentifier() for seg in attr_name.split(".")):
        raise ValueError(
            f"ExtensionRef attribute path must be valid Python identifier(s), got {attr_name!r}."
        )
    return mod_name, attr_name


@dataclasses.dataclass(frozen=True)
class ExtensionRef:
    """Explicit local Python import reference (pkg.mod:callable_or_cls) for extensions."""

    spec: str

    def __post_init__(self) -> None:
        _validate_extension_spec_str(self.spec)

    @property
    def module_name(self) -> str:
        return self.spec.split(":", 1)[0]

    @property
    def attr_path(self) -> str:
        return self.spec.split(":", 1)[1]


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExtensionBindings:
    """Caller-supplied custom Loss / Optimizer implementations or explicit local refs."""

    opt_loss: LossProtocol | ExtensionRef | str | None = None
    eval_loss: LossProtocol | ExtensionRef | str | None = None
    optimizer: OptimizerProtocol | ExtensionRef | str | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExtensionIdentity:
    """Verified extension identity & cross-process locatability record."""

    role: Literal["opt_loss", "eval_loss", "optimizer"]
    extension_id: str
    extension_version: str
    params: Mapping[str, Any]
    cross_process_locatable: bool
    locator: str | None = None
    direction: EvalDirection | None = None
    comparability_scope: str | None = None
    term_descriptions: Mapping[str, str] | None = None
    state_version: int | None = None
    restore_compatibility: str | None = None
    identity_digest: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported ExtensionIdentity version: {self.version!r}.")
        if self.role not in ("opt_loss", "eval_loss", "optimizer"):
            raise ValueError("ExtensionIdentity.role must be 'opt_loss', 'eval_loss', or 'optimizer'.")
        _require_non_empty_str("extension_id", self.extension_id)
        _require_non_empty_str("extension_version", self.extension_version)
        if not isinstance(self.cross_process_locatable, bool):
            raise ValueError("cross_process_locatable must be bool.")
        if self.cross_process_locatable:
            _require_non_empty_str("locator", self.locator)
            loc_mod = str(self.locator).split(":", 1)[0]
            if loc_mod == "__main__" or loc_mod.startswith("__main__."):
                raise ValueError("cross_process_locatable=True cannot reference '__main__'.")
        else:
            if self.locator is not None:
                raise ValueError("cross_process_locatable=False requires locator=None.")
        if self.direction is not None and self.direction not in ("minimize", "maximize"):
            raise ValueError("ExtensionIdentity.direction must be 'minimize', 'maximize', or None.")
        if self.comparability_scope is not None:
            _require_non_empty_str("comparability_scope", self.comparability_scope)
        if self.role == "optimizer":
            if isinstance(self.state_version, bool) or not isinstance(self.state_version, int) or self.state_version < 1:
                raise ValueError("ExtensionIdentity(role='optimizer') requires non-bool int state_version >= 1.")
            _require_non_empty_str("restore_compatibility", self.restore_compatibility)
        else:
            if self.state_version is not None and (
                isinstance(self.state_version, bool) or not isinstance(self.state_version, int) or self.state_version < 1
            ):
                raise ValueError("ExtensionIdentity.state_version must be a non-bool int >= 1 or None.")
            if self.restore_compatibility is not None:
                _require_non_empty_str("restore_compatibility", self.restore_compatibility)
        plain_params = validate_canonical_json_mapping(self.params, field="params")
        object.__setattr__(self, "params", freeze_json_value(plain_params))
        if self.term_descriptions is not None:
            object.__setattr__(
                self,
                "term_descriptions",
                _validate_and_freeze_term_descriptions(self.term_descriptions),
            )
        _verify_or_set_digest(self, "identity_digest", self.compute_digest())

    def to_mapping(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "role": self.role,
            "id": self.extension_id,
            "extension_version": self.extension_version,
            "params": _to_canonical_jsonable(self.params),
            "cross_process_locatable": self.cross_process_locatable,
            "locator": self.locator,
            "direction": self.direction,
            "comparability_scope": self.comparability_scope,
            "term_descriptions": (
                None if self.term_descriptions is None else dict(self.term_descriptions)
            ),
            "state_version": self.state_version,
            "restore_compatibility": self.restore_compatibility,
            "identity_digest": self.identity_digest,
        }

    def compute_digest(self) -> str:
        return sha256_canonical_json({
            "version": self.version,
            "role": self.role,
            "id": self.extension_id,
            "extension_version": self.extension_version,
            "params": self.params,
            "cross_process_locatable": self.cross_process_locatable,
            "locator": self.locator,
            "direction": self.direction,
            "comparability_scope": self.comparability_scope,
            "term_descriptions": (
                None if self.term_descriptions is None else dict(self.term_descriptions)
            ),
            "state_version": self.state_version,
            "restore_compatibility": self.restore_compatibility,
        })

    def verify_digest(self) -> str:
        expected = self.compute_digest()
        if self.identity_digest != expected:
            raise ValueError(
                f"ExtensionIdentity.identity_digest mismatch: got {self.identity_digest!r}, "
                f"expected {expected!r}."
            )
        return expected


@dataclasses.dataclass(frozen=True, kw_only=True)
class ControlRequestRecord:
    """Durable record of a checkpoint/stop control request on a job."""

    request_id: str
    kind: Literal["checkpoint", "stop"]
    status: RequestStatus
    created_at_utc: str
    updated_at_utc: str
    reason: str | None = None
    snapshot_id: str | None = None
    commit_seq: int | None = None
    version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported ControlRequestRecord version: {self.version!r}.")
        _require_non_empty_str("request_id", self.request_id)
        if self.kind not in ("checkpoint", "stop"):
            raise ValueError(f"Unsupported control request kind: {self.kind!r}.")
        if not isinstance(self.status, RequestStatus):
            raise ValueError(f"ControlRequestRecord.status must be RequestStatus, got {self.status!r}.")
        _require_non_empty_str("created_at_utc", self.created_at_utc)
        _require_non_empty_str("updated_at_utc", self.updated_at_utc)
        if self.commit_seq is not None and (
            isinstance(self.commit_seq, bool) or not isinstance(self.commit_seq, int) or self.commit_seq < 0
        ):
            raise ValueError("ControlRequestRecord.commit_seq must be a non-bool int >= 0 or None.")

    def to_mapping(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "request_id": self.request_id,
            "kind": self.kind,
            "status": self.status.value,
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
            "reason": self.reason,
            "snapshot_id": self.snapshot_id,
            "commit_seq": self.commit_seq,
        }


def diagnostic_to_dict(diagnostic: Diagnostic) -> dict[str, Any]:
    """Serialize a ``Diagnostic`` to canonical JSON-compatible dictionary."""
    return {
        "code": diagnostic.code.value,
        "exit_code": diagnostic.exit_code,
        "phase": diagnostic.phase,
        "field": diagnostic.field,
        "impact": diagnostic.impact,
        "message": diagnostic.message,
        "related_ids": {str(k): str(v) for k, v in sorted(diagnostic.related_ids.items())},
    }


def receipt_to_dict(receipt: Receipt) -> dict[str, Any]:
    """Serialize a ``Receipt`` to canonical JSON-compatible dictionary."""
    return {
        "version": receipt.version,
        "operation": receipt.operation,
        "request_id": receipt.request_id,
        "run_id": receipt.run_id,
        "request_status": receipt.request_status.value,
        "run_status": None if receipt.run_status is None else receipt.run_status.value,
        "payload": None if receipt.payload is None else _to_canonical_jsonable(receipt.payload),
        "error": None if receipt.error is None else diagnostic_to_dict(receipt.error),
    }


# ---------------------------------------------------------------------------
# Core component Protocols
# ---------------------------------------------------------------------------

@runtime_checkable
class RepresentationProtocol(Protocol):
    """Maps DesignVars + ScheduleState + unique pre-trace H_k + rep_key to SeqRepresentation."""

    def project_hard(
        self,
        design_vars: DesignVars,
        design_space: DesignSpace,
        state_statics: Mapping[StateId, StateStaticInput],
        topology_maps: Mapping[StateId, StateTopologyMap],
        sched_state: ScheduleState,
        rep_key: Any,
        rng_key_digest: str,
    ) -> HardDecision: ...

    def apply(
        self,
        design_vars: DesignVars,
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        rep_key: Any | None = None,
    ) -> SeqRepresentation: ...


@runtime_checkable
class MultistateBinderProtocol(Protocol):
    """Binds global SeqRepresentation onto one state's protein residue axis."""

    def bind_state_seq(
        self,
        seq_rep: SeqRepresentation,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        masks_s: StateMasks,
    ) -> StateSeqBinding: ...


@runtime_checkable
class FeatureStrategyProtocol(Protocol):
    """Builds pre-trace StepAtomMap/ModelIdentityFeatures and in-trace StateStepFeatures."""

    def build_model_identity(
        self,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        hard_decision: HardDecision,
    ) -> ModelIdentityFeatures: ...

    def prepare_atom_map(
        self,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        hard_decision: HardDecision,
        mode: AtomicFeatureMode,
        cache: Any | None = None,
    ) -> StepAtomMap: ...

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
    ) -> StateStepFeatures: ...


@runtime_checkable
class AF3AdapterProtocol(Protocol):
    """AF3 b2f3d45 Trunk + Distogram forward adapter (without Diffusion)."""

    def forward(
        self,
        feats_s: StateStepFeatures,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        recycles: int,
        rng_key: Any,
        *,
        recycle_grad_mode: RecycleGradMode = "full",
        return_aux_embeddings: bool = False,
    ) -> StateForwardOutput: ...


@runtime_checkable
class LossProtocol(Protocol):
    """User-replaceable Loss protocol."""

    @property
    def metadata(self) -> LossMetadata: ...

    def compute(self, loss_input: LossInput) -> LossOutput: ...


@runtime_checkable
class BackwardProtocol(Protocol):
    """Total VJP differentiation engine (Joint & Two-Pass Multistate)."""

    def value_and_grad(
        self,
        design_vars: DesignVars,
        *,
        prepared: PreparedProblem,
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        atom_maps: Mapping[StateId, StepAtomMap],
        identities: Mapping[StateId, ModelIdentityFeatures],
        model_keys: Mapping[StateId, Any],
        rep_key: Any | None = None,
        representation: RepresentationProtocol,
        binder: MultistateBinderProtocol,
        feature_strategy: FeatureStrategyProtocol,
        adapter: AF3AdapterProtocol,
        loss_fn: LossProtocol,
        vjp_mode: MultistateVjpMode = "auto",
        precision_policy: PrecisionPolicy | None = None,
        return_aux_embeddings: bool = False,
    ) -> tuple[LossOutput, DesignGrads, GradRecord, Mapping[StateId, StateForwardOutput]]: ...


@runtime_checkable
class ScheduleProtocol(Protocol):
    """Closed-interval ``[0, total_steps]`` schedule protocol."""

    @property
    def total_steps(self) -> int: ...

    def initial_state(self) -> ScheduleState: ...

    def advance(self, prev_state: ScheduleState, obs: StepObs | None = None) -> ScheduleState: ...


@runtime_checkable
class OptimizerProtocol(Protocol):
    """User-replaceable Optimizer protocol with JAX-free host serialization."""

    @property
    def metadata(self) -> OptimizerMetadata: ...

    def init(
        self,
        design_vars: DesignVars,
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState: ...

    def step(
        self,
        design_vars: DesignVars,
        grads: DesignGrads,
        state: OptimizerState,
        sched_opt_params: Mapping[str, Any],
        rng_key: Any,
        obs: StepObs | None = None,
    ) -> tuple[DesignVars, OptimizerState, Mapping[str, Any]]: ...

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]: ...

    def deserialize_state(
        self,
        host_payload: Mapping[str, Any],
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState: ...


@runtime_checkable
class LoopHooksProtocol(Protocol):
    """Lifecycle hooks shared between in-memory and persistent runs."""

    def on_commit(
        self,
        loop_state: LoopState,
        candidate_eval: CandidateEval,
        opt_loss: float | None = None,
        opt_terms: Mapping[str, float] | None = None,
        grad_record: GradRecord | None = None,
    ) -> None: ...

    def poll_control(self, loop_state: LoopState) -> Literal["continue", "checkpoint", "stop"]: ...
