"""Host metadata, array shapes and the interfaces shared by the engine and extensions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from numbers import Integral
from typing import Any, Literal, Protocol, runtime_checkable

from .base import (
    SCHEMA_VERSION, ArrayLike, AtomicFeatureMode, BoolArray, CandidateEval, ChainId,
    EvalDirection, FloatArray, HardDecision, MultistateVjpMode, PrecisionPolicy,
    SeqRepMode, SeqRepresentationParams, StateId, VarId, freeze_json_value,
    sha256_canonical_json,
)

DISTOGRAM_BIN_ENDPOINT_CONVENTION = "left_open_right_closed_project_convention"
BusinessEntityId = str
IntArray = ArrayLike
DesignVars = Mapping[VarId, FloatArray]
DesignGrads = Mapping[VarId, FloatArray]
MsaSamplingMode = Literal["af3", "fixed"]
DiffKind = Literal["analytic", "surrogate", "detached"]
RecycleGradMode = Literal["full", "last_only"]


@dataclass(frozen=True, kw_only=True)
class DiffDeclaration:
    diff_kind: DiffKind
    surrogate_sources: tuple[str, ...] = ()
    detached_branches: tuple[str, ...] = ()

    def __post_init__(self):
        if self.diff_kind == "analytic" and (self.surrogate_sources or self.detached_branches):
            raise ValueError("Analytic gradients cannot contain surrogate or detached branches.")
        if self.diff_kind == "surrogate" and not self.surrogate_sources:
            raise ValueError("Surrogate gradients must name their sources.")
        if self.diff_kind == "detached" and not self.detached_branches:
            raise ValueError("Detached gradients must name their branches.")


def aggregate_diff_declarations(declarations: Sequence[DiffDeclaration]) -> DiffDeclaration:
    """Retain the first occurrence of each source, giving detached branches priority."""
    sources = tuple(dict.fromkeys(s for d in declarations for s in d.surrogate_sources))
    detached = tuple(dict.fromkeys(b for d in declarations for b in d.detached_branches))
    kind = "detached" if detached else "surrogate" if sources else "analytic"
    return DiffDeclaration(diff_kind=kind, surrogate_sources=sources, detached_branches=detached)


@dataclass(frozen=True, kw_only=True)
class LigandSpec:
    kind: Literal["ccd", "smiles", "user_ccd"]
    ccd_ids: tuple[str, ...] = ()
    smiles: str | None = None
    user_ccd_mmcif: str | None = None
    description: str | None = None

    def __post_init__(self):
        if self.kind not in ("ccd", "smiles", "user_ccd"):
            raise ValueError(f"Unknown ligand kind {self.kind!r}.")
        if self.kind == "smiles":
            if not self.smiles or self.ccd_ids:
                raise ValueError("SMILES requires a string and no CCD identifiers.")
        elif not self.ccd_ids or self.smiles is not None:
            raise ValueError("CCD requires identifiers and no SMILES string.")
        if self.kind == "user_ccd" and not self.user_ccd_mmcif:
            raise ValueError("A custom CCD requires user_ccd_mmcif.")
        object.__setattr__(self, "ccd_ids", tuple(self.ccd_ids))

    @cached_property
    def ligand_digest(self) -> str:
        return sha256_canonical_json({
            "kind": self.kind,
            "ccd_ids": self.ccd_ids,
            "smiles": self.smiles,
            "user_ccd_mmcif": self.user_ccd_mmcif,
        })


@dataclass(frozen=True, kw_only=True)
class ChainSpec:
    """Static chain labels and half-open spans. Model identity can change per step."""

    chain_id: ChainId
    business_entity_id: BusinessEntityId
    copy_index: int
    kind: Literal["protein", "ligand"]
    ligand_spec: LigandSpec | None = None
    residue_span: tuple[int, int] | None = None
    token_span: tuple[int, int]
    af3_chain_id: str | None = None


@dataclass(frozen=True, kw_only=True)
class DesignBinding:
    var_id: VarId
    var_indices: tuple[int, ...]
    chain_id: ChainId
    residue_indices: tuple[int, ...]

    def __post_init__(self):
        for name in ("var_indices", "residue_indices"):
            indices = tuple(getattr(self, name))
            if any(isinstance(i, bool) or not isinstance(i, Integral) for i in indices):
                raise ValueError(f"{name} must contain only integers.")
            object.__setattr__(self, name, tuple(map(int, indices)))
        if not self.var_indices or len(self.var_indices) != len(self.residue_indices):
            raise ValueError("Expected non-empty equal-length var_indices and residue_indices.")
        if len(set(self.residue_indices)) != len(self.residue_indices):
            raise ValueError("Duplicate target residue_indices inside a single DesignBinding.")


@dataclass(frozen=True, kw_only=True)
class DesignSpace:
    vars: Mapping[VarId, int]
    aa_alphabet: tuple[str, ...]
    alphabet_digest: str
    version: int = SCHEMA_VERSION

    def __post_init__(self):
        if len(self.aa_alphabet) != 20 or len(set(self.aa_alphabet)) != 20:
            raise ValueError("Expected 20 distinct amino acid symbols.")
        if any(type(n) is not int or n <= 0 for n in self.vars.values()):
            raise ValueError("Variable lengths must be positive integers.")
        object.__setattr__(self, "vars", freeze_json_value(self.vars))
        object.__setattr__(self, "aa_alphabet", tuple(self.aa_alphabet))

    @cached_property
    def space_digest(self) -> str:
        return sha256_canonical_json({
            "version": self.version,
            "vars": self.vars,
            "aa_alphabet": self.aa_alphabet,
            "alphabet_digest": self.alphabet_digest,
        })


def _check_shapes(name: str, mapping: Mapping[VarId, ArrayLike], space: DesignSpace):
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{name} must be a mapping of variable IDs to arrays.")
    for key, array in mapping.items():
        if key not in space.vars:
            raise ValueError(f"{name} contains unknown var_id {key!r}.")
        expected = (space.vars[key], 20)
        if getattr(array, "shape", None) != expected:
            raise ValueError(f"{name}[{key!r}] must have exact shape {expected}.")


def validate_aa_bias_shapes(
    aa_bias: FloatArray | Mapping[VarId, FloatArray] | None, design_space: DesignSpace
) -> None:
    if isinstance(aa_bias, Mapping):
        _check_shapes("aa_bias", aa_bias, design_space)
    elif aa_bias is not None and getattr(aa_bias, "shape", None) != (20,):
        raise ValueError("Global aa_bias must have exact shape (20,).")


def validate_allowed_aa_mask_shapes(
    allowed_aa_mask: Mapping[VarId, BoolArray] | None, design_space: DesignSpace
) -> None:
    if allowed_aa_mask is not None:
        _check_shapes("allowed_aa_mask", allowed_aa_mask, design_space)


@dataclass(frozen=True, kw_only=True)
class StateTopologyMap:
    """Residue and token indices are stable across all steps."""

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


@dataclass(frozen=True, kw_only=True)
class ModelIdentityFeatures:
    """Per-step identity arrays are dynamic inputs, never compilation keys."""

    asym_id: IntArray       # int32[(token_bucket,)]
    entity_id: IntArray     # int32[(token_bucket,)]
    sym_id: IntArray        # int32[(token_bucket,)]
    token_bucket: int
    identity_digest: str
    version: int = SCHEMA_VERSION


@dataclass(frozen=True, kw_only=True)
class GatherInfoArrays:
    gather_idxs: IntArray
    gather_mask: BoolArray
    input_shape: IntArray


@dataclass(frozen=True, kw_only=True)
class AF3AtomFeatures:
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


@dataclass(frozen=True, kw_only=True)
class StepAtomMap:
    """Atom indices pad to atom_bucket. Token spans refer to active atoms only."""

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

    def __post_init__(self):
        if not 0 <= self.num_active_atoms <= self.atom_bucket:
            raise ValueError("Active atom count exceeds the allocated bucket.")
        if self.atom_to_token.shape != (self.atom_bucket,):
            raise ValueError(f"atom_to_token must have padded shape ({self.atom_bucket},).")


@dataclass(frozen=True, kw_only=True)
class AF3TemplateArrays:
    aatype: IntArray            # int32[(num_templates, token_bucket)]
    atom_positions: FloatArray  # float32[(num_templates, token_bucket, 24, 3)]
    atom_mask: BoolArray        # bool[(num_templates, token_bucket, 24)]


@dataclass(frozen=True, kw_only=True)
class AF3BondArrays:
    tokens_to_polymer_ligand_bonds: GatherInfoArrays
    tokens_to_ligand_ligand_bonds: GatherInfoArrays


@dataclass(frozen=True, kw_only=True)
class ReferenceStructure:
    """A loss reference never enters the model template channels."""

    name: str
    coordinates: FloatArray
    atom_mask: BoolArray
    token_indices: IntArray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    reference_digest: str = ""


@dataclass(frozen=True, kw_only=True)
class StateMasks:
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


@dataclass(frozen=True, kw_only=True)
class FrozenBackgroundMSA:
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
    msa_sampling: MsaSamplingMode = "af3"
    msa_budget: int | None = None
    source_num_alignments: int | None = None
    selected_row_indices: IntArray | None = None
    msa_selection_seed: int | None = None
    msa_selection_digest: str | None = None


@dataclass(frozen=True, kw_only=True)
class StateStaticInput:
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
    reference_structures: Mapping[str, ReferenceStructure] = field(default_factory=dict)
    user_ccd_mmcif: str | None = None
    bonded_atom_pairs: tuple[tuple[tuple[str, int, str], tuple[str, int, str]], ...] = ()
    af3_pipeline_options: Mapping[str, Any] = field(default_factory=dict)
    static_digest: str = ""
    version: int = SCHEMA_VERSION


@dataclass(frozen=True, kw_only=True)
class PreparedProblem:
    design_space: DesignSpace
    init_vars: DesignVars
    state_statics: Mapping[StateId, StateStaticInput]
    topology_maps: Mapping[StateId, StateTopologyMap]
    static_masks: Mapping[StateId, StateMasks]
    problem_digest: str
    version: int = SCHEMA_VERSION


@dataclass(frozen=True, kw_only=True)
class SeqRepresentation:
    """All channel arrays use DesignSpace alphabet order."""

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


@dataclass(frozen=True, kw_only=True)
class StateSeqBinding:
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


@dataclass(frozen=True, kw_only=True)
class StateStepFeatures:
    """Model inputs in canonical channel order. Array shapes use padded buckets."""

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
    diff_declaration: DiffDeclaration = DiffDeclaration(diff_kind="analytic")
    version: int = SCHEMA_VERSION


@dataclass(frozen=True, kw_only=True)
class DistogramOutput:
    """Distograms use logical, unpadded token axes."""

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


@dataclass(frozen=True, kw_only=True)
class StateForwardOutput:
    state_id: StateId
    distogram: DistogramOutput
    aux_outputs: Mapping[str, Any] = field(default_factory=dict)
    recycle_count: int = 0
    recycle_grad_mode: RecycleGradMode = "full"
    model_digest: str = ""
    weights_digest: str = ""
    topology_digest: str = ""
    atom_map_digest: str = ""
    identity_digest: str = ""
    precision_policy_digest: str = ""
    finite_ok: BoolArray | bool = True
    diff_declaration: DiffDeclaration = DiffDeclaration(diff_kind="analytic")
    version: int = SCHEMA_VERSION


@dataclass(frozen=True, kw_only=True)
class StateLossView:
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


@dataclass(frozen=True, kw_only=True)
class LossMetadata:
    loss_id: str
    loss_version: str
    params: Mapping[str, Any]
    term_descriptions: Mapping[str, str]
    direction: EvalDirection
    comparability_scope: str
    diff_declaration: DiffDeclaration = DiffDeclaration(diff_kind="analytic")

    def __post_init__(self):
        object.__setattr__(self, "params", freeze_json_value(self.params))
        object.__setattr__(self, "term_descriptions", freeze_json_value(self.term_descriptions))


@dataclass(frozen=True, kw_only=True)
class LossInput:
    states: Mapping[StateId, StateLossView]
    design_vars: DesignVars | None
    seq_rep: SeqRepresentation | None
    sched_params: Mapping[str, Any]
    loss_cfg: Mapping[str, Any]
    step_index: int | None = None  # Discrete evaluation is independent of optimization time.


@dataclass(frozen=True, kw_only=True)
class LossOutput:
    total_loss: FloatArray           # Float[()] loss_dtype
    terms: Mapping[str, FloatArray]  # each Float[()]
    metadata: LossMetadata
    version: int = SCHEMA_VERSION


@dataclass(frozen=True, kw_only=True)
class GradRecord:
    diff_status: DiffKind
    surrogate_sources: tuple[str, ...] = ()
    detached_branches: tuple[str, ...] = ()
    vjp_mode: MultistateVjpMode = "joint"
    version: int = SCHEMA_VERSION


@dataclass(frozen=True, kw_only=True)
class ScheduleState:
    step_index: int
    total_steps: int
    is_terminal: bool
    phase_id: str
    rep_params: SeqRepresentationParams
    atomic_feature_mode: AtomicFeatureMode
    recycle_count: int
    recycle_grad_mode: RecycleGradMode = "full"
    loss_params: Mapping[str, Any] = field(default_factory=dict)
    opt_params: Mapping[str, Any] = field(default_factory=dict)
    internal_state: Mapping[str, Any] = field(default_factory=dict)
    version: int = SCHEMA_VERSION

    def __post_init__(self):
        if not 0 <= self.step_index <= self.total_steps:
            raise ValueError(f"step_index must be in [0, {self.total_steps}].")
        if self.is_terminal != (self.step_index == self.total_steps):
            raise ValueError("Only the last step can be terminal.")
        if type(self.recycle_count) is not int or self.recycle_count < 0:
            raise ValueError("recycle_count must be a non-negative integer.")


@dataclass(frozen=True, kw_only=True)
class StepObs:
    step_index: int
    total_loss: float
    terms: Mapping[str, float]


@dataclass(frozen=True, kw_only=True)
class OptimizerMetadata:
    optimizer_id: str
    optimizer_version: str
    state_version: int
    params: Mapping[str, Any]
    restore_compatibility: str

    def __post_init__(self):
        object.__setattr__(self, "params", freeze_json_value(self.params))


@dataclass(frozen=True, kw_only=True)
class OptimizerState:
    optimizer_id: str
    optimizer_version: str
    state_version: int
    step: int
    payload: Any


@dataclass(frozen=True, kw_only=True)
class LoopState:
    step_index: int
    commit_seq: int
    design_vars: DesignVars
    optimizer_state: OptimizerState
    schedule_state: ScheduleState
    rng_state: Mapping[str, Any]
    hard_decision: HardDecision
    best_eval: CandidateEval | None = None
    final_eval: CandidateEval | None = None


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
    ) -> HardDecision: ...

    def apply(
        self,
        design_vars: DesignVars,
        sched_state: ScheduleState,
        hard_decision: HardDecision,
        rep_key: Any | None = None,
    ) -> SeqRepresentation: ...


class MultistateBinderProtocol(Protocol):
    """Binds global SeqRepresentation onto one state's protein residue axis."""

    def bind_state_seq(
        self,
        seq_rep: SeqRepresentation,
        static_s: StateStaticInput,
        topo_s: StateTopologyMap,
        masks_s: StateMasks,
    ) -> StateSeqBinding: ...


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


class ScheduleProtocol(Protocol):
    """Closed-interval ``[0, total_steps]`` schedule protocol."""

    @property
    def total_steps(self) -> int: ...

    def initial_state(self) -> ScheduleState: ...

    def advance(self, prev_state: ScheduleState, obs: StepObs | None = None) -> ScheduleState: ...


@runtime_checkable
class OptimizerProtocol(Protocol):
    """User-replaceable Optimizer protocol."""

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


class LoopHooksProtocol(Protocol):
    """Lifecycle hooks shared between in-memory and persistent runs."""

    def on_commit(
        self,
        loop_state: LoopState,
        candidate_eval: CandidateEval,
        opt_loss: float | None = None,
        opt_terms: Mapping[str, float] | None = None,
    ) -> CandidateEval | None: ...

    def poll_control(self, loop_state: LoopState) -> Literal["continue", "checkpoint", "stop"]: ...


@dataclass(frozen=True)
class ExtensionRef:
    """A Python locator supplied by the caller."""

    spec: str

    def __post_init__(self):
        if not isinstance(self.spec, str) or self.spec.count(":") != 1:
            raise ValueError("Expected a Python extension in module:attribute form.")
        if not all(part.isidentifier() for part in self.spec.replace(":", ".").split(".")):
            raise ValueError(f"Invalid Python extension path {self.spec!r}.")

    @property
    def module_name(self) -> str:
        return self.spec.split(":")[0]


@dataclass(frozen=True, kw_only=True)
class ExtensionBindings:
    opt_loss: LossProtocol | ExtensionRef | str | None = None
    eval_loss: LossProtocol | ExtensionRef | str | None = None
    optimizer: OptimizerProtocol | ExtensionRef | str | None = None
