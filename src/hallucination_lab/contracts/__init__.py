"""Common records for task preparation, extensions and numerical backends."""

from .base import (
    ACCELERATED_COMPUTE_BACKENDS, CUDA_IMPLEMENTATIONS, DEFAULT_IMPLEMENTATION,
    DEFAULT_PRECISION_TIER, SCHEMA_VERSION, VALID_COMPUTE_BACKENDS,
    VALID_CUDA_GRAD_PRECISIONS, VALID_EXECUTION_MODES, VALID_IMPLEMENTATIONS,
    VALID_MSA_SAMPLING_MODES, VALID_PRECISION_TIERS,
    ArrayLike, AtomicFeatureMode, BiasPlacement, BoolArray, CandidateEval, ChainId,
    ComputeBackend, CudaGradPrecision, Diagnostic, DiscreteCandidate, DiscreteProjectionMode,
    ErrorCode, EvalDirection, EvalProtocol, EvalRngPolicy, ExecutionMode, FloatArray,
    FloatDtypeName, HallucinationLabError, HardDecision, Implementation, MultistateVjpMode,
    PrecisionPolicy, PrecisionTier, RunStatus, SeqChannelSource, SeqRepMode,
    SeqRepresentationParams, StateId, SteBackend, VarId, canonical_typed_json_equal,
    freeze_json_value, make_error, sha256_canonical_json, thaw_json_value,
    validate_canonical_json_mapping, validate_path_value,
)
from .env import (
    AF3_EVOFORMER_USE_GLU_KERNEL_CONFIG_FIELDS, BALANCED_PAIR_ATTENTION_CHUNK_SIZE,
    DEFAULT_CUDA_GRAD_PRECISION, DETERMINISTIC_XLA_FLAGS, FIXED_MSA_SELECTION_DERIVATION,
    STOCK_PAIR_ATTENTION_CHUNK_SIZE, build_af3_effective_kernel_policy_from_precision,
    build_execution_backend_preview, configure_deterministic_xla_flags,
    default_cuda_grad_precision_for_implementation, default_implementation_for_tier,
    derive_fixed_msa_seed, find_af3_precision_policy_violation, find_fast_cuda_config_incompatibility,
    normalize_cuda_grad_precision, resolve_adapter_cuda_grad_precision,
    resolve_default_precision_tier, resolve_eval_seed, resolve_execution_plan,
    resolve_tier_and_implementation, tier_for_implementation, validate_af3_precision_policy_contract,
)
from .models import (
    DISTOGRAM_BIN_ENDPOINT_CONVENTION, AF3AdapterProtocol, AF3AtomFeatures,
    AF3BondArrays, AF3TemplateArrays, BackwardProtocol, BusinessEntityId, ChainSpec,
    DesignBinding, DesignGrads, DesignSpace, DesignVars, DiffDeclaration, DiffKind,
    DistogramOutput, ExtensionBindings, ExtensionRef, FeatureStrategyProtocol, FrozenBackgroundMSA,
    GatherInfoArrays, GradRecord, IntArray, LigandSpec, LoopHooksProtocol, LoopState,
    LossInput, LossMetadata, LossOutput, LossProtocol, ModelIdentityFeatures, MsaSamplingMode,
    MultistateBinderProtocol, OptimizerMetadata, OptimizerProtocol, OptimizerState, PreparedProblem,
    RecycleGradMode, ReferenceStructure, RepresentationProtocol, ScheduleProtocol, ScheduleState,
    SeqRepresentation, StateForwardOutput, StateLossView, StateMasks, StateSeqBinding,
    StateStaticInput, StateStepFeatures, StateTopologyMap, StepAtomMap, StepObs,
    aggregate_diff_declarations, validate_aa_bias_shapes, validate_allowed_aa_mask_shapes,
)
from .selection import is_better_candidate
