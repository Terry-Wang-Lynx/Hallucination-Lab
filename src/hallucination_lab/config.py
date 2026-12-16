"""Resolve one TOML file or Python mapping into a validated ResolvedConfig.

CONFIG_SCHEMA describes each parameter. resolve_config reads the base,
validates overrides and applies them over the base and defaults, recording
the source of each setting. A bad base field still fails if overridden.
_resolve_compute_policy selects the implementation and precision before
schedule checks. Within a validation phase, the first field in sorted order
wins. Checking config does not initialize a model or device.

Paths in a TOML file are relative to its parent. A mapping or an override
uses base_dir, or the working directory if base_dir is omitted.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tomllib
from types import MappingProxyType
from typing import Any, Callable, Final, Literal, Mapping, Sequence

from hallucination_lab.contracts import (
    AtomicFeatureMode,
    Diagnostic,
    ErrorCode,
    EvalProtocol,
    EvalRngPolicy,
    HallucinationLabError,
    LossMetadata,
    CUDA_IMPLEMENTATIONS,
    ComputeBackend,
    CudaGradPrecision,
    DEFAULT_CUDA_GRAD_PRECISION,
    DEFAULT_IMPLEMENTATION,
    DEFAULT_PRECISION_TIER,
    ExecutionMode,
    Implementation,
    MsaSamplingMode,
    MultistateVjpMode,
    ParameterSpec,
    PrecisionPolicy,
    PrecisionTier,
    ResolvedConfig,
    SCHEMA_VERSION,
    VALID_COMPUTE_BACKENDS,
    VALID_CUDA_GRAD_PRECISIONS,
    VALID_EXECUTION_MODES,
    VALID_IMPLEMENTATIONS,
    VALID_MSA_SAMPLING_MODES,
    VALID_PRECISION_TIERS,
    default_implementation_for_tier,
    freeze_json_value,
    resolve_default_precision_tier,
    resolve_execution_plan,
    resolve_tier_and_implementation,
    sha256_canonical_json,
    thaw_json_value,
    tier_for_implementation,
    validate_path_value,
)

# ---------------------------------------------------------------------------
# Shared constants & canonical standard 20-AA set (pure stdlib, no core import)
# ---------------------------------------------------------------------------

_AA_ALPHABET_AF3: Final[tuple[str, ...]] = (
    "A", "R", "N", "D", "C",
    "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P",
    "S", "T", "W", "Y", "V",
)
_AA_SET: Final[frozenset[str]] = frozenset(_AA_ALPHABET_AF3)

_ALLOWED_ATOMIC_MODES: Final[frozenset[str]] = frozenset({"dynamic_argmax", "fixed_x"})
_ALLOWED_EVAL_RNG_POLICIES: Final[frozenset[str]] = frozenset({"fixed", "per_step"})
_ALLOWED_VJP_MODES: Final[frozenset[str]] = frozenset({"auto", "joint", "two_pass"})
_ALLOWED_MODEL_BACKENDS: Final[frozenset[str]] = frozenset({"af3"})
_ALLOWED_INIT_MODES: Final[frozenset[str]] = frozenset({"random", "sequence", "explicit"})
_ALLOWED_CHAIN_KINDS: Final[frozenset[str]] = frozenset({"protein", "ligand"})
_ALLOWED_LIGAND_KINDS: Final[frozenset[str]] = frozenset({"ccd", "smiles", "user_ccd"})
_ALLOWED_SCHEDULE_KINDS: Final[frozenset[str]] = frozenset({
    "phased",
    "constant",
    "colabdesign_3stage",
    "bindcraft2_3stage",
    "switchcraft_4stage",
})
_ALLOWED_TERMINAL_RULES: Final[frozenset[str]] = frozenset({"last_phase_end", "explicit"})
_ALLOWED_SEQ_REP_MODES: Final[frozenset[str]] = frozenset({"auto", "logits", "soft", "hard"})
_ALLOWED_CONSTANT_SEQ_REP_MODES: Final[frozenset[str]] = frozenset({"logits", "soft", "hard"})
_ALLOWED_RECYCLE_GRAD_MODES: Final[frozenset[str]] = frozenset({"full", "last_only"})
_ALLOWED_BIAS_PLACEMENTS: Final[frozenset[str]] = frozenset({"pre_temp", "post_temp"})
_ALLOWED_DISCRETE_PROJ_MODES: Final[frozenset[str]] = frozenset({"logits_argmax", "probs_argmax"})
_ALLOWED_STE_BACKENDS: Final[frozenset[str]] = frozenset({"softmax", "identity", "none"})
_ALLOWED_SEQ_CHANNEL_SOURCES: Final[frozenset[str]] = frozenset({
    "pseudo", "soft", "pssm", "hard_ste", "hard_stop",
})
_ALLOWED_CURVE_KINDS: Final[frozenset[str]] = frozenset({
    "constant", "linear", "quadratic_decay", "cosine", "exponential",
})
_ALLOWED_ENDPOINT_CONVENTIONS: Final[frozenset[str]] = frozenset({
    "zero_to_one", "colabdesign_1based", "switchcraft_0based",
})
_ALLOWED_DIRECTIONS: Final[frozenset[str]] = frozenset({"minimize", "maximize"})
_ALLOWED_EXPORT_FORMATS: Final[frozenset[str]] = frozenset({"json", "markdown"})
_ALLOWED_FLOAT_DTYPES: Final[frozenset[str]] = frozenset({"float32", "float64", "bfloat16"})
_ALLOWED_WEIGHT_STORAGE_DTYPES: Final[frozenset[str]] = frozenset({
    "native_mixed_bf16_fp32", "float32", "float64",
})
_ALLOWED_MATMUL_PRECISIONS: Final[frozenset[str]] = frozenset({"default", "highest"})
_ALLOWED_FLASH_ATTN_IMPLS: Final[frozenset[str]] = frozenset({"triton", "xla"})
_ALLOWED_GRAD_NORM_SCOPES: Final[frozenset[str]] = frozenset({"per_var", "global"})

_TOP_LEVEL_SECTIONS: Final[frozenset[str]] = frozenset({
    "version",
    "run",
    "model",
    "precision",
    "eval",
    "problem",
    "schedule",
    "loss",
    "optimizer",
})

# Version and identity fields that MUST NEVER be changed via overrides.
IMMUTABLE_OVERRIDE_PATHS: Final[frozenset[str]] = frozenset({
    "version",
    "model.backend",
    "model.model_name",
    "problem.aa_alphabet",
    "loss.id",
    "loss.version",
    "loss.comparability_scope",
    "eval.loss.id",
    "eval.loss.version",
    "eval.loss.comparability_scope",
    "optimizer.id",
    "optimizer.version",
    "optimizer.state_version",
    "optimizer.restore_compatibility",
})

# Strict parent paths of IMMUTABLE_OVERRIDE_PATHS: replacing/clearing these with a
# non-mapping (e.g. eval.loss = null) alters version/identity and is also forbidden.
_IMMUTABLE_PARENT_PATHS: Final[frozenset[str]] = frozenset({
    ".".join(parts[:i])
    for path in IMMUTABLE_OVERRIDE_PATHS
    for parts in (path.split("."),)
    for i in range(1, len(parts))
})

BUILTIN_OPTIMIZER_IDS: Final[frozenset[str]] = frozenset({
    "hallucination_lab.sgd",
    "hallucination_lab.adam",
})

# ---------------------------------------------------------------------------
# Single Authoritative Parameter Schema Table
# ---------------------------------------------------------------------------

_SCHEMA_LIST: Final[tuple[ParameterSpec, ...]] = (
    # Top-level
    ParameterSpec(
        path="version",
        type_name="int",
        required=True,
        has_default=False,
        constraints="== 1",
        description="Configuration schema version (v1 only; no implicit migration).",
        immutable_override=True,
    ),
    # [run]
    ParameterSpec(
        path="run.root_seed",
        type_name="int",
        default=0,
        constraints="integer",
        description="Deterministic root PRNG seed for initialization and optimization steps.",
    ),
    ParameterSpec(
        path="run.eval_seed",
        type_name="int",
        default=None,
        nullable=True,
        constraints="integer or null (defaults to run.root_seed)",
        description="Deterministic PRNG seed for pure-hard EvalProtocol evaluations.",
    ),
    ParameterSpec(
        path="run.vjp_mode",
        type_name="str",
        default="auto",
        constraints="one of {'auto', 'joint', 'two_pass'}",
        description="Multistate reverse-mode VJP execution strategy.",
    ),
    ParameterSpec(
        path="run.return_aux_embeddings",
        type_name="bool",
        default=False,
        constraints="bool",
        description="Expose differentiable AF3 trunk single/pair embeddings to Loss.",
    ),
    ParameterSpec(
        path="run.retain_distograms",
        type_name="bool",
        default=True,
        constraints="bool (must be true for persistent run)",
        description="Retain and persist per-state Distogram outputs for confirmed candidates.",
    ),
    # [model]
    ParameterSpec(
        path="model.backend",
        type_name="str",
        default="af3",
        constraints="== 'af3'",
        description="Model backend. This engine uses the AF3 trunk and distogram head.",
        immutable_override=True,
    ),
    ParameterSpec(
        path="model.weights_path",
        type_name="path",
        default=None,
        nullable=True,
        is_path=True,
        constraints="readable path to official af3.bin / af3.bin.zst or weights dir",
        description="Path to official AF3 weights (resolved relative to config source).",
    ),
    ParameterSpec(
        path="model.model_name",
        type_name="str",
        default=None,
        nullable=True,
        constraints="non-empty string or null",
        description="Optional AF3 model name when weights_path is a directory.",
        immutable_override=True,
    ),
    ParameterSpec(
        path="model.num_msa",
        type_name="int",
        default=1024,
        unit="sequences",
        constraints="int >= 1",
        description="AF3 Evoformer MSA sampling budget (must satisfy msa_bucket >= num_msa).",
    ),
    ParameterSpec(
        path="model.msa_sampling",
        type_name="str",
        default="af3",
        constraints="one of {'af3', 'fixed'}",
        description=(
            "Background MSA row selection strategy: official per-recycle AF3 sampling ('af3') "
            "or deterministic fixed per-state selection ('fixed')."
        ),
    ),
    ParameterSpec(
        path="model.remat_pairformer",
        type_name="bool",
        default=True,
        constraints="bool",
        description="Enable gradient checkpointing (rematerialization) across Pairformer blocks.",
    ),
    ParameterSpec(
        path="model.remat_recycle",
        type_name="bool",
        default=True,
        constraints="bool",
        description="Enable gradient checkpointing across AF3 recycle iterations.",
    ),
    ParameterSpec(
        path="model.implementation",
        type_name="str",
        default=DEFAULT_IMPLEMENTATION,
        constraints="one of {'native', 'balanced_jax', 'balanced_cuda', 'fast'}",
        description=(
            "Choose the model implementation independently of execution_mode. By default the balanced tier "
            "uses balanced_cuda, with FP16/BF16 for prefix passes and TF32 on the final pass. Other options "
            "are native (AF3 reference), balanced_jax (JAX/XLA) and fast (FP8 prefix, BF16 final pass)."
        ),
    ),
    ParameterSpec(
        path="model.execution_mode",
        type_name="str",
        default="auto",
        constraints="one of {'auto', 'speed', 'memory'}",
        description=(
            "For accelerated runs, auto uses a joint backward pass for up to two states and two_pass for "
            "three or more. Speed mode favors a joint pass. Memory mode uses two_pass for multiple states. "
            "Native records the setting without changing computation."
        ),
    ),
    ParameterSpec(
        path="model.cuda_grad_precision",
        type_name="str",
        default=None,
        nullable=True,
        constraints="one of {'bf16', 'tf32', 'fp32'} or null (CUDA implementations only)",
        description=(
            "Set both forward and backward precision on the differentiable final CUDA pass. Defaults to tf32"
            " for balanced_cuda and bf16 for fast. Omit this option for native or balanced_jax."
        ),
    ),
    ParameterSpec(
        path="model.compute_backend",
        type_name="str",
        default="pr2_m2",
        constraints="one of {'native', 'pr2_m1', 'pr2_m2'}",
        description=(
            "Advanced execution backend. native uses the reference path. pr2_m1 compiles feature preparation"
            " and postprocessing and caches static inputs. pr2_m2 also saves memory by recomputing MSA and "
            "template intermediates. Leave unset to derive the backend from the execution plan."
        ),
    ),
    # [precision]
    ParameterSpec(
        path="precision.tier",
        type_name="str",
        default=DEFAULT_PRECISION_TIER,
        constraints="one of {'native', 'balanced', 'fast'}",
        description=(
            "Select balanced (default), native or fast. Balanced uses balanced_cuda by default and stores "
            "design variables, losses and optimizer state in FP32. Native keeps the AF3 reference path. Fast"
            " uses an FP8 prefix and defaults to BF16 for the final pass."
        ),
    ),
    ParameterSpec(
        path="precision.param_dtype",
        type_name="str",
        default="float32",
        constraints="one of {'float32', 'float64', 'bfloat16'}",
        description="DesignVars and gradient storage floating-point dtype.",
    ),
    ParameterSpec(
        path="precision.model_weights_storage_dtype",
        type_name="str",
        default="native_mixed_bf16_fp32",
        constraints="one of {'native_mixed_bf16_fp32', 'float32', 'float64'}",
        description="On-device AF3 parameter storage dtype.",
    ),
    ParameterSpec(
        path="precision.model_compute_dtype",
        type_name="str",
        default="bfloat16",
        constraints="one of {'bfloat16', 'float32', 'float64'}",
        description="AF3 trunk internal compute dtype.",
    ),
    ParameterSpec(
        path="precision.output_dtype",
        type_name="str",
        default="float32",
        constraints="one of {'float32', 'float64', 'bfloat16'}",
        description="Distogram and auxiliary output floating-point dtype.",
    ),
    ParameterSpec(
        path="precision.loss_dtype",
        type_name="str",
        default="float32",
        constraints="one of {'float32', 'float64', 'bfloat16'}",
        description="Scalar loss and term floating-point dtype.",
    ),
    ParameterSpec(
        path="precision.matmul_precision",
        type_name="str",
        default="default",
        constraints="one of {'default', 'highest'}",
        description="JAX default_matmul_precision setting for AF3 trunk.",
    ),
    ParameterSpec(
        path="precision.flash_attention_implementation",
        type_name="str",
        default="triton",
        constraints="one of {'triton', 'xla'}",
        description="AF3 flash attention kernel implementation.",
    ),
    ParameterSpec(
        path="precision.use_glu_kernel",
        type_name="bool",
        default=True,
        constraints="bool",
        description=(
            "Enable AF3 Evoformer.Config exposed fused GLU kernel switches "
            "(pairformer/msa_stack/template; does not alter official "
            "atom_cross_att_encoder transition_block fixed use_glu_kernel=True "
            "with tokamax default dispatch, independent of model_compute_dtype)."
        ),
    ),
    ParameterSpec(
        path="precision.index_dtype",
        type_name="str",
        default="int32",
        constraints="== 'int32'",
        description="Integer index array dtype.",
    ),
    ParameterSpec(
        path="precision.mask_dtype",
        type_name="str",
        default="bool",
        constraints="== 'bool'",
        description="Boolean mask array dtype.",
    ),
    # [eval] and [eval.loss]
    ParameterSpec(
        path="eval.atomic_feature_mode",
        type_name="str",
        default="dynamic_argmax",
        constraints="one of {'dynamic_argmax', 'fixed_x'}",
        description="Frozen atomic feature strategy for pure-hard EvalProtocol.",
    ),
    ParameterSpec(
        path="eval.recycle_count",
        type_name="int",
        default=0,
        unit="recycles",
        constraints="int >= 0",
        description="Frozen AF3 recycle count for pure-hard EvalProtocol.",
    ),
    ParameterSpec(
        path="eval.rng_policy",
        type_name="str",
        default="fixed",
        constraints="one of {'fixed', 'per_step'}",
        description="Deterministic RNG policy for pure-hard EvalProtocol.",
    ),
    ParameterSpec(
        path="eval.loss",
        type_name="table",
        default=None,
        nullable=True,
        constraints="optional loss table; defaults to [loss]",
        description="Optional distinct pure-hard evaluation loss specification.",
    ),
    ParameterSpec(
        path="eval.loss.id",
        type_name="str",
        required=True,
        has_default=False,
        constraints="non-empty string (required when [eval.loss] is set)",
        description="Explicit pure-hard evaluation Loss implementation identity.",
        immutable_override=True,
    ),
    ParameterSpec(
        path="eval.loss.version",
        type_name="str",
        required=True,
        has_default=False,
        constraints="non-empty string (required when [eval.loss] is set)",
        description="Explicit pure-hard evaluation Loss implementation version.",
        immutable_override=True,
    ),
    ParameterSpec(
        path="eval.loss.params",
        type_name="table",
        default={},
        constraints="finite JSON-serializable parameter mapping",
        description="Explicit evaluation Loss parameters verified against LossMetadata.params.",
    ),
    ParameterSpec(
        path="eval.loss.direction",
        type_name="str",
        default=None,
        nullable=True,
        constraints="one of {'minimize', 'maximize'} or null",
        description="Optional declared evaluation direction verified against LossMetadata.direction.",
    ),
    ParameterSpec(
        path="eval.loss.comparability_scope",
        type_name="str",
        default=None,
        nullable=True,
        constraints="non-empty string or null",
        description="Optional declared comparability scope verified against LossMetadata.",
        immutable_override=True,
    ),
    # [problem]
    ParameterSpec(
        path="problem.aa_alphabet",
        type_name="list[str]",
        default=list(_AA_ALPHABET_AF3),
        constraints="bijection of the 20 standard amino-acid letters",
        description="Explicit 20-AA channel ordering bound into DesignSpace and snapshots.",
        immutable_override=True,
    ),
    ParameterSpec(
        path="problem.init_mode",
        type_name="str",
        default="random",
        constraints="one of {'random', 'sequence', 'explicit'}",
        description="Initial DesignVars construction strategy.",
    ),
    ParameterSpec(
        path="problem.init_std",
        type_name="float",
        default=0.01,
        unit="logits",
        constraints="finite float >= 0",
        description="Gaussian standard deviation when init_mode='random'.",
    ),
    ParameterSpec(
        path="problem.init_sequence_logit",
        type_name="float",
        default=5.0,
        unit="logits",
        constraints="finite float",
        description="Initial logit amplitude on starting amino acids when init_mode='sequence'.",
    ),
    ParameterSpec(
        path="problem.init_sequences",
        type_name="table",
        default=None,
        nullable=True,
        constraints="mapping var_id -> standard 20-AA string",
        description="Optional explicit starting sequences per design variable.",
    ),
    ParameterSpec(
        path="problem.init_vars",
        type_name="table",
        default=None,
        nullable=True,
        constraints="mapping var_id -> (L_v, 20) finite float array (mutually exclusive with init_vars_path)",
        description="Explicit starting logits tensor per design variable.",
    ),
    ParameterSpec(
        path="problem.init_vars_path",
        type_name="path",
        default=None,
        nullable=True,
        is_path=True,
        constraints="readable .npz/.json file (mutually exclusive with init_vars)",
        description="Path to file holding explicit starting logits per design variable.",
    ),
    ParameterSpec(
        path="problem.design_vars",
        type_name="table",
        default={},
        unit="residues",
        constraints="mapping var_id -> positive int length",
        description="Global editable design variable lengths.",
    ),
    ParameterSpec(
        path="problem.states",
        type_name="list[table]",
        required=True,
        has_default=False,
        constraints="non-empty list of state specifications with chains, MSA, templates, ligands, bindings",
        description="Single-state or multistate problem definitions.",
    ),
    # [[problem.states]]
    ParameterSpec(
        path="problem.states[].state_id",
        type_name="str",
        required=True,
        has_default=False,
        constraints="non-empty string unique within problem.states",
        description="Unique state identifier.",
    ),
    ParameterSpec(
        path="problem.states[].chains",
        type_name="list[table]",
        required=True,
        has_default=False,
        constraints="non-empty list of protein or ligand chain tables",
        description="Ordered chains belonging to this state.",
    ),
    ParameterSpec(
        path="problem.states[].design_bindings",
        type_name="list[table]",
        default=[],
        constraints="list of DesignBinding mappings from design_vars to protein residues",
        description="Editable variable-to-residue bindings for this state.",
    ),
    ParameterSpec(
        path="problem.states[].bonded_atom_pairs",
        type_name="list",
        default=[],
        constraints="list of [[chain_id, res_id>=1, atom_name], [chain_id, res_id>=1, atom_name]] pairs",
        description="Optional covalent bonded atom pairs.",
    ),
    ParameterSpec(
        path="problem.states[].user_ccd_mmcif",
        type_name="str",
        default=None,
        nullable=True,
        constraints="non-empty mmCIF text or null (mutually exclusive with user_ccd_path)",
        description="Inline custom chemical component dictionary (userCCD) mmCIF.",
    ),
    ParameterSpec(
        path="problem.states[].user_ccd_path",
        type_name="path",
        default=None,
        nullable=True,
        is_path=True,
        constraints="readable file path or null (mutually exclusive with user_ccd_mmcif)",
        description="Path to custom userCCD mmCIF file.",
    ),
    ParameterSpec(
        path="problem.states[].reference_structures",
        type_name="table",
        default={},
        constraints="mapping ref_name -> ReferenceStructure table (never enters model template channel)",
        description="Optional external comparison reference structures for Loss evaluation.",
    ),
    ParameterSpec(
        path="problem.states[].need_msa_pairing",
        type_name="bool",
        default=None,
        nullable=True,
        constraints="bool or null (auto-inferred by AF3 input pipeline)",
        description="Override whether cross-chain MSA pairing is enabled for this state.",
    ),
    ParameterSpec(
        path="problem.states[].resolve_msa_overlaps",
        type_name="bool",
        default=True,
        constraints="bool",
        description="Resolve overlapping query/homolog rows during AF3 MSA construction.",
    ),
    ParameterSpec(
        path="problem.states[].max_templates",
        type_name="int",
        default=4,
        unit="templates",
        constraints="int >= 0",
        description="Maximum number of structural templates per protein chain.",
    ),
    ParameterSpec(
        path="problem.states[].msa_crop_size",
        type_name="int",
        default=16384,
        unit="sequences",
        constraints="int >= 1",
        description="AF3 MSA crop budget per state.",
    ),
    ParameterSpec(
        path="problem.states[].max_paired_sequence_per_species",
        type_name="int",
        default=600,
        unit="sequences",
        constraints="int >= 1",
        description="Maximum paired MSA rows retained per species.",
    ),
    ParameterSpec(
        path="problem.states[].token_buckets",
        type_name="list[int]",
        default=None,
        nullable=True,
        unit="tokens",
        constraints="strictly increasing list of int >= 1, or null",
        description="Optional explicit AF3 token padding bucket sizes.",
    ),
    ParameterSpec(
        path="problem.states[].feature_seed",
        type_name="int",
        default=None,
        nullable=True,
        constraints="0 <= int <= 2**32 - 1, or null",
        description="Optional deterministic seed for state feature generation.",
    ),
    ParameterSpec(
        path="problem.states[].conformer_max_iterations",
        type_name="int",
        default=None,
        nullable=True,
        unit="iterations",
        constraints="int >= 1 or null",
        description="Optional RDKit conformer generation iteration cap for ligands.",
    ),
    ParameterSpec(
        path="problem.states[].ref_max_modified_date",
        type_name="str",
        default=None,
        nullable=True,
        unit="ISO-8601 date",
        constraints="YYYY-MM-DD ISO date string or null",
        description="Optional reference structure max modified date cutoff.",
    ),
    ParameterSpec(
        path="problem.states[].drop_ligand_leaving_atoms",
        type_name="bool",
        default=True,
        constraints="bool",
        description="Drop leaving atoms on covalently bonded ligands per AF3 conventions.",
    ),
    ParameterSpec(
        path="problem.states[].fix_standalone_glycans",
        type_name="bool",
        default=False,
        constraints="bool",
        description="Apply AF3 standalone glycan fixups.",
    ),
    # [[problem.states[].chains]]
    ParameterSpec(
        path="problem.states[].chains[].kind",
        type_name="str",
        required=True,
        has_default=False,
        constraints="one of {'protein', 'ligand'}",
        description="Specify a protein chain or a supplied ligand.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].chain_id",
        type_name="str",
        required=True,
        has_default=False,
        constraints="non-empty string unique within state",
        description="Chain identifier within the state.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].business_entity_id",
        type_name="str",
        default=None,
        nullable=True,
        constraints="non-empty string or null",
        description="Optional logical entity identifier grouping homomer copies.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].copy_index",
        type_name="int",
        default=1,
        constraints="int >= 1",
        description="1-based copy index for identical-sequence entity copies.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].sequence",
        type_name="str",
        default=None,
        nullable=True,
        constraints="standard 20-AA string or null (protein requires sequence or length)",
        description="Protein chain sequence (standard 20 amino acids).",
    ),
    ParameterSpec(
        path="problem.states[].chains[].length",
        type_name="int",
        default=None,
        nullable=True,
        unit="residues",
        constraints="int >= 1 or null (must match len(sequence) if both provided)",
        description="Protein chain length in residues.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].fixed_residues",
        type_name="table",
        default=None,
        nullable=True,
        constraints="mapping 0-based residue index -> standard 20-AA letter, or null",
        description="Explicit fixed residue identities for partially designed chains.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].unpaired_msa",
        type_name="str",
        default="",
        constraints="A3M text (mutually exclusive with unpaired_msa_path)",
        description="Inline unpaired MSA in A3M format.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].unpaired_msa_path",
        type_name="path",
        default=None,
        nullable=True,
        is_path=True,
        constraints="readable path or null (mutually exclusive with unpaired_msa)",
        description="Path to unpaired MSA A3M file.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].paired_msa",
        type_name="str",
        default="",
        constraints="A3M text (mutually exclusive with paired_msa_path)",
        description="Inline paired MSA in A3M format.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].paired_msa_path",
        type_name="path",
        default=None,
        nullable=True,
        is_path=True,
        constraints="readable path or null (mutually exclusive with paired_msa)",
        description="Path to paired MSA A3M file.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].homolog_site_mask",
        type_name="list[bool]",
        default=None,
        nullable=True,
        constraints="list[bool] of chain length, or null",
        description="Per-residue boolean mask controlling homolog MSA site coverage independently of editability.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].templates",
        type_name="list[table]",
        default=[],
        constraints="list of TemplateInputSpec tables",
        description="Custom structural templates for this protein chain.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].ptms",
        type_name="list",
        default=[],
        constraints="must be an empty list",
        description="Post-translational modifications are unsupported.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].ligand_kind",
        type_name="str",
        required=True,
        has_default=False,
        constraints="one of {'ccd', 'smiles', 'user_ccd'} (required for ligand chains)",
        description="Ligand definition kind.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].ccd_ids",
        type_name="list[str]",
        default=[],
        constraints="non-empty list of CCD codes for ccd/user_ccd; empty for smiles",
        description="Chemical Component Dictionary identifiers for a ligand chain.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].smiles",
        type_name="str",
        default=None,
        nullable=True,
        constraints="non-empty SMILES string for ligand_kind='smiles'; null for ccd",
        description="SMILES definition for a ligand chain.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].user_ccd_mmcif",
        type_name="str",
        default=None,
        nullable=True,
        constraints="non-empty mmCIF string or null (mutually exclusive with user_ccd_path)",
        description="Inline userCCD mmCIF for ligand_kind='user_ccd'.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].user_ccd_path",
        type_name="path",
        default=None,
        nullable=True,
        is_path=True,
        constraints="readable file path or null (mutually exclusive with user_ccd_mmcif)",
        description="Path to userCCD mmCIF for ligand_kind='user_ccd'.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].description",
        type_name="str",
        default=None,
        nullable=True,
        constraints="non-empty string or null",
        description="Optional human-readable ligand description.",
    ),
    # [[problem.states[].chains[].templates]]
    ParameterSpec(
        path="problem.states[].chains[].templates[].mmcif",
        type_name="str",
        default=None,
        nullable=True,
        constraints="non-empty mmCIF text (mutually exclusive with mmcif_path)",
        description="Inline template structure mmCIF.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].templates[].mmcif_path",
        type_name="path",
        default=None,
        nullable=True,
        is_path=True,
        constraints="readable mmCIF path (mutually exclusive with mmcif)",
        description="Path to template structure mmCIF file.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].templates[].query_indices",
        type_name="list[int]",
        default=None,
        nullable=True,
        unit="residue_index",
        constraints="unique non-negative ints equal-length with template_indices",
        description="0-based query residue indices aligned to template_indices.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].templates[].template_indices",
        type_name="list[int]",
        default=None,
        nullable=True,
        unit="residue_index",
        constraints="non-negative ints equal-length with query_indices",
        description="0-based template residue indices aligned to query_indices.",
    ),
    ParameterSpec(
        path="problem.states[].chains[].templates[].query_to_template_map",
        type_name="table",
        default=None,
        nullable=True,
        constraints="mapping 0-based query_index -> 0-based template_index (mutually exclusive with index lists)",
        description="Explicit residue mapping from query chain to template chain.",
    ),
    # [[problem.states[].design_bindings]]
    ParameterSpec(
        path="problem.states[].design_bindings[].var_id",
        type_name="str",
        required=True,
        has_default=False,
        constraints="non-empty string matching a key in problem.design_vars",
        description="Source design variable identifier.",
    ),
    ParameterSpec(
        path="problem.states[].design_bindings[].var_indices",
        type_name="list[int]",
        required=True,
        has_default=False,
        unit="slot_index",
        constraints="non-empty list of int >= 0 matching len(residue_indices)",
        description="0-based source slot indices within the design variable.",
    ),
    ParameterSpec(
        path="problem.states[].design_bindings[].chain_id",
        type_name="str",
        required=True,
        has_default=False,
        constraints="non-empty string matching a protein chain_id in the state",
        description="Target protein chain identifier.",
    ),
    ParameterSpec(
        path="problem.states[].design_bindings[].residue_indices",
        type_name="list[int]",
        required=True,
        has_default=False,
        unit="residue_index",
        constraints="non-empty list of unique int >= 0 matching len(var_indices)",
        description="0-based target residue indices within the protein chain.",
    ),
    # [problem.states[].reference_structures.<name>]
    ParameterSpec(
        path="problem.states[].reference_structures.<name>.coordinates",
        type_name="list",
        default=None,
        nullable=True,
        unit="angstrom",
        constraints="finite nested float array (mutually exclusive with coordinates_path)",
        description="Inline reference atomic coordinates.",
    ),
    ParameterSpec(
        path="problem.states[].reference_structures.<name>.coordinates_path",
        type_name="path",
        default=None,
        nullable=True,
        is_path=True,
        constraints="readable file path (mutually exclusive with coordinates)",
        description="Path to external reference coordinates file.",
    ),
    ParameterSpec(
        path="problem.states[].reference_structures.<name>.atom_mask",
        type_name="list",
        default=None,
        nullable=True,
        constraints="finite boolean/numeric mask (required when coordinates is inline)",
        description="Valid-atom mask for reference structure coordinates.",
    ),
    ParameterSpec(
        path="problem.states[].reference_structures.<name>.token_indices",
        type_name="list[int]",
        default=None,
        nullable=True,
        unit="token_index",
        constraints="list of int >= 0, or null",
        description="Optional token indices associated with reference coordinates.",
    ),
    ParameterSpec(
        path="problem.states[].reference_structures.<name>.metadata",
        type_name="table",
        default={},
        constraints="finite JSON-serializable metadata mapping",
        description="Arbitrary finite metadata describing the reference structure.",
    ),
    # [schedule]
    ParameterSpec(
        path="schedule.kind",
        type_name="str",
        default="phased",
        constraints="one of {'phased', 'constant', 'colabdesign_3stage', 'bindcraft2_3stage', 'switchcraft_4stage'}",
        description="Optimization schedule specification kind.",
    ),
    ParameterSpec(
        path="schedule.terminal_rule",
        type_name="str",
        default="last_phase_end",
        constraints="one of {'last_phase_end', 'explicit'}",
        description="Closed-interval [0, N] terminal state rule for phased schedules.",
    ),
    ParameterSpec(
        path="schedule.phases",
        type_name="list[table]",
        default=[],
        constraints="list of SchedulePhaseSpec tables (when kind='phased')",
        description="Ordered optimization phases defining representation, atomic mode, recycle, and curves.",
    ),
    ParameterSpec(
        path="schedule.terminal_spec",
        type_name="table",
        default=None,
        nullable=True,
        constraints="SchedulePhaseSpec table (required if terminal_rule='explicit' or phases empty)",
        description="Explicit terminal state specification at step k=N.",
    ),
    ParameterSpec(
        path="schedule.adaptive_plateau",
        type_name="table",
        default=None,
        nullable=True,
        constraints="optional causal AdaptivePlateauSchedule wrapper settings",
        description="Optional adaptive learning-rate plateau decay wrapper.",
    ),
    # [[schedule.phases]] (shared with schedule.terminal_spec)
    ParameterSpec(
        path="schedule.phases[].phase_id",
        type_name="str",
        required=True,
        has_default=False,
        constraints="non-empty string",
        description="Identifier for an optimization schedule phase.",
    ),
    ParameterSpec(
        path="schedule.phases[].steps",
        type_name="int",
        default=1,
        unit="steps",
        constraints="int >= 1",
        description="Number of optimization update steps in this phase.",
    ),
    ParameterSpec(
        path="schedule.phases[].mode",
        type_name="str",
        default="auto",
        constraints="one of {'auto', 'logits', 'soft', 'hard'}",
        description="Sequence representation mode for this phase.",
    ),
    ParameterSpec(
        path="schedule.phases[].alpha",
        type_name="float|curve",
        default=2.0,
        constraints="finite float > 0 or ParamCurve table",
        description="Logits scaling factor alpha.",
    ),
    ParameterSpec(
        path="schedule.phases[].temperature",
        type_name="float|curve",
        default=1.0,
        constraints="finite float > 0 or ParamCurve table",
        description="Softmax temperature for sequence representation.",
    ),
    ParameterSpec(
        path="schedule.phases[].soft_weight",
        type_name="float|curve",
        default=1.0,
        constraints="finite float in [0, 1] or ParamCurve table",
        description="Soft sequence interpolation weight.",
    ),
    ParameterSpec(
        path="schedule.phases[].hard_weight",
        type_name="float|curve",
        default=0.0,
        constraints="finite float in [0, 1] or ParamCurve table",
        description="Hard sequence straight-through interpolation weight.",
    ),
    ParameterSpec(
        path="schedule.phases[].atomic_feature_mode",
        type_name="str",
        default="dynamic_argmax",
        constraints="one of {'dynamic_argmax', 'fixed_x'}",
        description="Atomic feature strategy for this phase.",
    ),
    ParameterSpec(
        path="schedule.phases[].recycle_count",
        type_name="int|curve",
        default=0,
        unit="recycles",
        constraints="int >= 0 or ParamCurve table with values >= 0",
        description="Number of AF3 recycles in this phase.",
    ),
    ParameterSpec(
        path="schedule.phases[].recycle_grad_mode",
        type_name="str",
        default="full",
        constraints="one of {'full', 'last_only'}",
        description="Differentiation strategy across AF3 recycles (CUDA implementations resolve omitted default to 'last_only'; non-CUDA keeps 'full').",
    ),
    ParameterSpec(
        path="schedule.phases[].bias_placement",
        type_name="str",
        default="pre_temp",
        constraints="one of {'pre_temp', 'post_temp'}",
        description="Whether aa_bias is applied before or after temperature scaling.",
    ),
    ParameterSpec(
        path="schedule.phases[].discrete_projection_mode",
        type_name="str",
        default="logits_argmax",
        constraints="one of {'logits_argmax', 'probs_argmax'}",
        description="Discrete projection rule producing hard_aa_ids.",
    ),
    ParameterSpec(
        path="schedule.phases[].ste_backend",
        type_name="str",
        default="softmax",
        constraints="one of {'softmax', 'identity', 'none'}",
        description="Straight-through estimator gradient backend for hard mode.",
    ),
    ParameterSpec(
        path="schedule.phases[].logits_mask_zero",
        type_name="bool",
        default=True,
        constraints="bool",
        description="Zero out disallowed amino-acid channels in continuous logits.",
    ),
    ParameterSpec(
        path="schedule.phases[].token_seq_source",
        type_name="str",
        default="pseudo",
        constraints="one of {'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'}",
        description="Sequence tensor source injected into token sequence channel.",
    ),
    ParameterSpec(
        path="schedule.phases[].msa_query_source",
        type_name="str",
        default="pseudo",
        constraints="one of {'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'}",
        description="Sequence tensor source injected into MSA query channel.",
    ),
    ParameterSpec(
        path="schedule.phases[].profile_source",
        type_name="str",
        default="pseudo",
        constraints="one of {'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'}",
        description="Sequence tensor source injected into MSA profile channel.",
    ),
    ParameterSpec(
        path="schedule.phases[].msa_query_grad",
        type_name="bool",
        default=True,
        constraints="bool",
        description="Allow gradient flow through MSA query channel.",
    ),
    ParameterSpec(
        path="schedule.phases[].profile_grad",
        type_name="bool",
        default=True,
        constraints="bool",
        description="Allow gradient flow through MSA profile channel.",
    ),
    ParameterSpec(
        path="schedule.phases[].aa_bias",
        type_name="list|table",
        default=None,
        nullable=True,
        unit="logits",
        constraints="finite 20-AA bias vector (20,) or per-var mapping {var_id: (L_v, 20)}, or null",
        description="Optional per-amino-acid logit bias.",
    ),
    ParameterSpec(
        path="schedule.phases[].allowed_aa_mask",
        type_name="table",
        default=None,
        nullable=True,
        constraints="per-var mapping {var_id: boolean (L_v, 20) mask} (>=1 True/row), or null",
        description="Optional per-variable allowed amino-acid mask.",
    ),
    ParameterSpec(
        path="schedule.phases[].learning_rate",
        type_name="float|curve",
        default=None,
        nullable=True,
        constraints="finite float >= 0, ParamCurve table, or null (uses optimizer default)",
        description="Optional phase-specific learning rate or curve.",
    ),
    ParameterSpec(
        path="schedule.phases[].step_scale",
        type_name="float|curve",
        default=1.0,
        constraints="finite float >= 0 or ParamCurve table",
        description="Multiplicative learning-rate step scale.",
    ),
    ParameterSpec(
        path="schedule.phases[].temp_lr_scaling",
        type_name="bool",
        default=False,
        constraints="bool",
        description="Scale learning rate by active temperature.",
    ),
    ParameterSpec(
        path="schedule.phases[].loss_params",
        type_name="table",
        default={},
        constraints="finite JSON-serializable mapping",
        description="Phase-specific auxiliary loss schedule parameters.",
    ),
    ParameterSpec(
        path="schedule.phases[].opt_params",
        type_name="table",
        default={},
        constraints="finite JSON-serializable mapping",
        description="Phase-specific auxiliary optimizer schedule parameters.",
    ),
    # ParamCurve sub-fields (shared across curve-capable schedule parameters)
    ParameterSpec(
        path="schedule.curve.start",
        type_name="float",
        required=True,
        has_default=False,
        constraints="finite real number respecting host parameter bounds",
        description="Starting value of a ParamCurve.",
    ),
    ParameterSpec(
        path="schedule.curve.end",
        type_name="float",
        default=None,
        nullable=True,
        constraints="finite real number respecting host parameter bounds (defaults to start)",
        description="Ending value of a ParamCurve.",
    ),
    ParameterSpec(
        path="schedule.curve.curve",
        type_name="str",
        default="linear",
        constraints="one of {'constant', 'linear', 'quadratic_decay', 'cosine', 'exponential'}",
        description="Interpolation curve shape.",
    ),
    ParameterSpec(
        path="schedule.curve.endpoint_convention",
        type_name="str",
        default="zero_to_one",
        constraints="one of {'zero_to_one', 'colabdesign_1based', 'switchcraft_0based'}",
        description="Progress endpoint normalization convention.",
    ),
    # [schedule.adaptive_plateau]
    ParameterSpec(
        path="schedule.adaptive_plateau.enabled",
        type_name="bool",
        default=True,
        constraints="bool",
        description="Enable causal AdaptivePlateauSchedule learning-rate decay.",
    ),
    ParameterSpec(
        path="schedule.adaptive_plateau.patience",
        type_name="int",
        default=3,
        unit="steps",
        constraints="int >= 1",
        description="Consecutive non-improving steps before decaying learning rate.",
    ),
    ParameterSpec(
        path="schedule.adaptive_plateau.decay_factor",
        type_name="float",
        default=0.5,
        constraints="finite float in (0, 1]",
        description="Multiplicative learning-rate decay factor on plateau.",
    ),
    ParameterSpec(
        path="schedule.adaptive_plateau.min_lr_multiplier",
        type_name="float",
        default=0.05,
        constraints="finite float in (0, 1]",
        description="Lower bound on cumulative plateau learning-rate multiplier.",
    ),
    ParameterSpec(
        path="schedule.adaptive_plateau.min_delta",
        type_name="float",
        default=1e-6,
        constraints="finite float >= 0",
        description="Minimum optimization loss improvement required to reset plateau counter.",
    ),
    # [schedule] kind='constant' parameters (aligned with core.schedule.constant_schedule)
    ParameterSpec(
        path="schedule.constant.total_steps",
        type_name="int",
        required=True,
        has_default=False,
        unit="steps",
        constraints="int >= 0",
        description="Total number of optimization update steps for constant schedule.",
    ),
    ParameterSpec(
        path="schedule.constant.mode",
        type_name="str",
        default="soft",
        constraints="one of {'logits', 'soft', 'hard'}",
        description="Fixed sequence representation mode for constant schedule.",
    ),
    ParameterSpec(
        path="schedule.constant.alpha",
        type_name="float",
        default=2.0,
        constraints="finite float > 0",
        description="Fixed logits scaling factor alpha.",
    ),
    ParameterSpec(
        path="schedule.constant.temperature",
        type_name="float",
        default=1.0,
        constraints="finite float > 0",
        description="Fixed softmax temperature.",
    ),
    ParameterSpec(
        path="schedule.constant.soft_weight",
        type_name="float",
        default=1.0,
        constraints="finite float in [0, 1]",
        description="Fixed soft sequence weight.",
    ),
    ParameterSpec(
        path="schedule.constant.hard_weight",
        type_name="float",
        default=0.0,
        constraints="finite float in [0, 1]",
        description="Fixed hard sequence weight.",
    ),
    ParameterSpec(
        path="schedule.constant.atomic_feature_mode",
        type_name="str",
        default="dynamic_argmax",
        constraints="one of {'dynamic_argmax', 'fixed_x'}",
        description="Fixed atomic feature strategy.",
    ),
    ParameterSpec(
        path="schedule.constant.recycle_count",
        type_name="int",
        default=0,
        unit="recycles",
        constraints="int >= 0",
        description="Fixed AF3 recycle count.",
    ),
    ParameterSpec(
        path="schedule.constant.recycle_grad_mode",
        type_name="str",
        default="full",
        constraints="one of {'full', 'last_only'}",
        description="Fixed recycle differentiation strategy.",
    ),
    ParameterSpec(
        path="schedule.constant.bias_placement",
        type_name="str",
        default="pre_temp",
        constraints="one of {'pre_temp', 'post_temp'}",
        description="Placement of aa_bias relative to temperature scaling.",
    ),
    ParameterSpec(
        path="schedule.constant.discrete_projection_mode",
        type_name="str",
        default="logits_argmax",
        constraints="one of {'logits_argmax', 'probs_argmax'}",
        description="Discrete projection rule.",
    ),
    ParameterSpec(
        path="schedule.constant.ste_backend",
        type_name="str",
        default="softmax",
        constraints="one of {'softmax', 'identity', 'none'}",
        description="Straight-through estimator gradient backend.",
    ),
    ParameterSpec(
        path="schedule.constant.logits_mask_zero",
        type_name="bool",
        default=True,
        constraints="bool",
        description="Zero disallowed amino-acid logits.",
    ),
    ParameterSpec(
        path="schedule.constant.token_seq_source",
        type_name="str",
        default="pseudo",
        constraints="one of {'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'}",
        description="Token sequence channel source.",
    ),
    ParameterSpec(
        path="schedule.constant.msa_query_source",
        type_name="str",
        default="pseudo",
        constraints="one of {'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'}",
        description="MSA query channel source.",
    ),
    ParameterSpec(
        path="schedule.constant.profile_source",
        type_name="str",
        default="pseudo",
        constraints="one of {'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'}",
        description="MSA profile channel source.",
    ),
    ParameterSpec(
        path="schedule.constant.msa_query_grad",
        type_name="bool",
        default=True,
        constraints="bool",
        description="Allow gradients through MSA query channel.",
    ),
    ParameterSpec(
        path="schedule.constant.profile_grad",
        type_name="bool",
        default=True,
        constraints="bool",
        description="Allow gradients through MSA profile channel.",
    ),
    ParameterSpec(
        path="schedule.constant.aa_bias",
        type_name="list|table",
        default=None,
        nullable=True,
        unit="logits",
        constraints="finite 20-AA bias vector (20,) or per-var mapping {var_id: (L_v, 20)}, or null",
        description="Optional per-amino-acid logit bias.",
    ),
    ParameterSpec(
        path="schedule.constant.allowed_aa_mask",
        type_name="table",
        default=None,
        nullable=True,
        constraints="per-var mapping {var_id: boolean (L_v, 20) mask} (>=1 True/row), or null",
        description="Optional allowed amino-acid mask.",
    ),
    ParameterSpec(
        path="schedule.constant.learning_rate",
        type_name="float",
        default=None,
        nullable=True,
        constraints="finite float >= 0 or null",
        description="Optional fixed learning rate override.",
    ),
    ParameterSpec(
        path="schedule.constant.loss_params",
        type_name="table",
        default={},
        constraints="finite JSON-serializable mapping",
        description="Constant auxiliary loss schedule parameters.",
    ),
    ParameterSpec(
        path="schedule.constant.opt_params",
        type_name="table",
        default={},
        constraints="finite JSON-serializable mapping",
        description="Constant auxiliary optimizer schedule parameters.",
    ),
    ParameterSpec(
        path="schedule.constant.phase_id",
        type_name="str",
        default="constant",
        constraints="non-empty string",
        description="Phase identifier for constant schedule.",
    ),
    # [schedule] kind='colabdesign_3stage' preset parameters
    ParameterSpec(
        path="schedule.colabdesign_3stage.soft_iters",
        type_name="int",
        default=300,
        unit="steps",
        constraints="int >= 0",
        description="Stage-1 logits-to-soft transition iterations.",
    ),
    ParameterSpec(
        path="schedule.colabdesign_3stage.temp_iters",
        type_name="int",
        default=100,
        unit="steps",
        constraints="int >= 0",
        description="Stage-2 temperature annealing iterations.",
    ),
    ParameterSpec(
        path="schedule.colabdesign_3stage.hard_iters",
        type_name="int",
        default=10,
        unit="steps",
        constraints="int >= 0",
        description="Stage-3 hard STE refinement iterations.",
    ),
    ParameterSpec(
        path="schedule.colabdesign_3stage.alpha",
        type_name="float",
        default=2.0,
        constraints="finite float > 0",
        description="Logits scaling factor alpha.",
    ),
    ParameterSpec(
        path="schedule.colabdesign_3stage.end_temperature",
        type_name="float",
        default=0.01,
        constraints="finite float > 0",
        description="Final annealed softmax temperature.",
    ),
    ParameterSpec(
        path="schedule.colabdesign_3stage.pssm_hard",
        type_name="bool",
        default=False,
        constraints="bool",
        description="Use hard_ste instead of pseudo for MSA profile channel.",
    ),
    ParameterSpec(
        path="schedule.colabdesign_3stage.atomic_feature_mode",
        type_name="str",
        default="dynamic_argmax",
        constraints="one of {'dynamic_argmax', 'fixed_x'}",
        description="Atomic feature strategy.",
    ),
    ParameterSpec(
        path="schedule.colabdesign_3stage.recycle_count",
        type_name="int",
        default=0,
        unit="recycles",
        constraints="int >= 0",
        description="Target AF3 recycle count.",
    ),
    ParameterSpec(
        path="schedule.colabdesign_3stage.ramp_recycles",
        type_name="bool",
        default=False,
        constraints="bool",
        description="Linearly ramp recycles during Stage 1.",
    ),
    ParameterSpec(
        path="schedule.colabdesign_3stage.recycle_grad_mode",
        type_name="str",
        default="full",
        constraints="one of {'full', 'last_only'}",
        description="Recycle differentiation strategy.",
    ),
    ParameterSpec(
        path="schedule.colabdesign_3stage.learning_rate",
        type_name="float",
        default=0.1,
        constraints="finite float >= 0",
        description="Base learning rate across preset stages.",
    ),
    ParameterSpec(
        path="schedule.colabdesign_3stage.aa_bias",
        type_name="list|table",
        default=None,
        nullable=True,
        unit="logits",
        constraints="finite 20-AA bias vector (20,) or per-var mapping {var_id: (L_v, 20)}, or null",
        description="Optional per-amino-acid logit bias.",
    ),
    ParameterSpec(
        path="schedule.colabdesign_3stage.allowed_aa_mask",
        type_name="table",
        default=None,
        nullable=True,
        constraints="per-var mapping {var_id: boolean (L_v, 20) mask} (>=1 True/row), or null",
        description="Optional allowed amino-acid mask.",
    ),
    # [schedule] kind='bindcraft2_3stage' preset parameters
    ParameterSpec(
        path="schedule.bindcraft2_3stage.logit_iters",
        type_name="int",
        default=75,
        unit="steps",
        constraints="int >= 0",
        description="Stage-1 logits transition iterations.",
    ),
    ParameterSpec(
        path="schedule.bindcraft2_3stage.anneal_iters",
        type_name="int",
        default=45,
        unit="steps",
        constraints="int >= 0",
        description="Stage-2 temperature annealing iterations.",
    ),
    ParameterSpec(
        path="schedule.bindcraft2_3stage.hard_iters",
        type_name="int",
        default=15,
        unit="steps",
        constraints="int >= 0",
        description="Stage-3 hard STE iterations.",
    ),
    ParameterSpec(
        path="schedule.bindcraft2_3stage.alpha",
        type_name="float",
        default=2.0,
        constraints="finite float > 0",
        description="Logits scaling factor alpha.",
    ),
    ParameterSpec(
        path="schedule.bindcraft2_3stage.end_temperature",
        type_name="float",
        default=0.01,
        constraints="finite float > 0",
        description="Final annealed temperature.",
    ),
    ParameterSpec(
        path="schedule.bindcraft2_3stage.atomic_feature_mode",
        type_name="str",
        default="dynamic_argmax",
        constraints="one of {'dynamic_argmax', 'fixed_x'}",
        description="Atomic feature strategy.",
    ),
    ParameterSpec(
        path="schedule.bindcraft2_3stage.recycle_count",
        type_name="int",
        default=0,
        unit="recycles",
        constraints="int >= 0",
        description="AF3 recycle count.",
    ),
    ParameterSpec(
        path="schedule.bindcraft2_3stage.recycle_grad_mode",
        type_name="str",
        default="full",
        constraints="one of {'full', 'last_only'}",
        description="Recycle differentiation strategy.",
    ),
    ParameterSpec(
        path="schedule.bindcraft2_3stage.learning_rate",
        type_name="float",
        default=0.1,
        constraints="finite float >= 0",
        description="Base learning rate.",
    ),
    ParameterSpec(
        path="schedule.bindcraft2_3stage.aa_bias",
        type_name="list|table",
        default=None,
        nullable=True,
        unit="logits",
        constraints="finite 20-AA bias vector (20,) or per-var mapping {var_id: (L_v, 20)}, or null",
        description="Optional per-amino-acid logit bias.",
    ),
    ParameterSpec(
        path="schedule.bindcraft2_3stage.allowed_aa_mask",
        type_name="table",
        default=None,
        nullable=True,
        constraints="per-var mapping {var_id: boolean (L_v, 20) mask} (>=1 True/row), or null",
        description="Optional allowed amino-acid mask.",
    ),
    # [schedule] kind='switchcraft_4stage' preset parameters
    ParameterSpec(
        path="schedule.switchcraft_4stage.warmup_iters",
        type_name="int",
        default=30,
        unit="steps",
        constraints="int >= 0",
        description="Stage-1 warmup iterations.",
    ),
    ParameterSpec(
        path="schedule.switchcraft_4stage.explore_iters",
        type_name="int",
        default=100,
        unit="steps",
        constraints="int >= 0",
        description="Stage-2 exploration iterations.",
    ),
    ParameterSpec(
        path="schedule.switchcraft_4stage.anneal_iters",
        type_name="int",
        default=100,
        unit="steps",
        constraints="int >= 0",
        description="Stage-3 annealing iterations.",
    ),
    ParameterSpec(
        path="schedule.switchcraft_4stage.hard_iters",
        type_name="int",
        default=10,
        unit="steps",
        constraints="int >= 0",
        description="Stage-4 hard STE iterations.",
    ),
    ParameterSpec(
        path="schedule.switchcraft_4stage.alpha",
        type_name="float",
        default=2.0,
        constraints="finite float > 0",
        description="Logits scaling factor alpha.",
    ),
    ParameterSpec(
        path="schedule.switchcraft_4stage.end_temperature",
        type_name="float",
        default=0.01,
        constraints="finite float > 0",
        description="Final annealed temperature.",
    ),
    ParameterSpec(
        path="schedule.switchcraft_4stage.atomic_feature_mode",
        type_name="str",
        default="fixed_x",
        constraints="one of {'dynamic_argmax', 'fixed_x'}",
        description="Atomic feature strategy (SwitchCraft defaults to fixed_x).",
    ),
    ParameterSpec(
        path="schedule.switchcraft_4stage.recycle_count",
        type_name="int",
        default=0,
        unit="recycles",
        constraints="int >= 0",
        description="AF3 recycle count.",
    ),
    ParameterSpec(
        path="schedule.switchcraft_4stage.recycle_grad_mode",
        type_name="str",
        default="full",
        constraints="one of {'full', 'last_only'}",
        description="Recycle differentiation strategy.",
    ),
    ParameterSpec(
        path="schedule.switchcraft_4stage.warmup_lr",
        type_name="float",
        default=0.2,
        constraints="finite float >= 0",
        description="Stage-1 warmup learning rate.",
    ),
    ParameterSpec(
        path="schedule.switchcraft_4stage.learning_rate",
        type_name="float",
        default=0.1,
        constraints="finite float >= 0",
        description="Post-warmup learning rate.",
    ),
    ParameterSpec(
        path="schedule.switchcraft_4stage.aa_bias",
        type_name="list|table",
        default=None,
        nullable=True,
        unit="logits",
        constraints="finite 20-AA bias vector (20,) or per-var mapping {var_id: (L_v, 20)}, or null",
        description="Optional per-amino-acid logit bias.",
    ),
    ParameterSpec(
        path="schedule.switchcraft_4stage.allowed_aa_mask",
        type_name="table",
        default=None,
        nullable=True,
        constraints="per-var mapping {var_id: boolean (L_v, 20) mask} (>=1 True/row), or null",
        description="Optional allowed amino-acid mask.",
    ),
    # [loss]
    ParameterSpec(
        path="loss.id",
        type_name="str",
        required=True,
        has_default=False,
        constraints="non-empty string",
        description="Explicit optimization Loss implementation identity.",
        immutable_override=True,
    ),
    ParameterSpec(
        path="loss.version",
        type_name="str",
        required=True,
        has_default=False,
        constraints="non-empty string",
        description="Explicit optimization Loss implementation version.",
        immutable_override=True,
    ),
    ParameterSpec(
        path="loss.params",
        type_name="table",
        default={},
        constraints="finite JSON-serializable parameter mapping",
        description="Explicit Loss parameters verified against LossMetadata.params.",
    ),
    ParameterSpec(
        path="loss.direction",
        type_name="str",
        default=None,
        nullable=True,
        constraints="one of {'minimize', 'maximize'} (opt loss requires 'minimize')",
        description="Optional declared evaluation direction verified against LossMetadata.direction.",
    ),
    ParameterSpec(
        path="loss.comparability_scope",
        type_name="str",
        default=None,
        nullable=True,
        constraints="non-empty string or null",
        description="Optional declared comparability scope verified against LossMetadata.",
        immutable_override=True,
    ),
    # [optimizer] & built-in SGD / Adam parameters
    ParameterSpec(
        path="optimizer.id",
        type_name="str",
        default="hallucination_lab.adam",
        constraints="non-empty string",
        description="Explicit Optimizer implementation identity.",
        immutable_override=True,
    ),
    ParameterSpec(
        path="optimizer.version",
        type_name="str",
        default="1.0.0",
        constraints="non-empty string",
        description="Explicit Optimizer implementation version.",
        immutable_override=True,
    ),
    ParameterSpec(
        path="optimizer.params",
        type_name="table",
        default={},
        constraints="finite JSON-serializable parameter mapping",
        description="Explicit Optimizer parameters verified against OptimizerMetadata.params.",
    ),
    ParameterSpec(
        path="optimizer.state_version",
        type_name="int",
        default=None,
        nullable=True,
        constraints="int >= 1 or null",
        description="Optional declared Optimizer state_version verified against OptimizerMetadata.",
        immutable_override=True,
    ),
    ParameterSpec(
        path="optimizer.restore_compatibility",
        type_name="str",
        default=None,
        nullable=True,
        constraints="non-empty string or null",
        description="Optional declared Optimizer restore_compatibility verified against OptimizerMetadata.",
        immutable_override=True,
    ),
    # Built-in hallucination_lab.sgd params
    ParameterSpec(
        path="optimizer.hallucination_lab.sgd.params.learning_rate",
        type_name="float",
        default=0.1,
        constraints="finite float >= 0",
        description="Base SGD step size.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.sgd.params.momentum",
        type_name="float",
        default=0.0,
        constraints="finite float in [0, 1)",
        description="SGD heavy-ball momentum coefficient.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.sgd.params.nesterov",
        type_name="bool",
        default=False,
        constraints="bool (requires momentum > 0 when true)",
        description="Enable Nesterov accelerated gradient.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.sgd.params.weight_decay",
        type_name="float",
        default=0.0,
        constraints="finite float >= 0",
        description="L2 weight decay coefficient.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.sgd.params.norm_seq_grad",
        type_name="bool",
        default=False,
        constraints="bool",
        description="Normalize sequence gradients by sqrt(eff_L) / (||g||_2 + eps).",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.sgd.params.grad_norm_eps",
        type_name="float",
        default=1e-7,
        constraints="finite float > 0",
        description="Numerical denominator epsilon for sequence gradient normalization.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.sgd.params.norm_seq_grad_scope",
        type_name="str",
        default="per_var",
        constraints="one of {'per_var', 'global'}",
        description="Reduction scope for sequence gradient normalization.",
    ),
    # Built-in hallucination_lab.adam params
    ParameterSpec(
        path="optimizer.hallucination_lab.adam.params.learning_rate",
        type_name="float",
        default=0.1,
        constraints="finite float >= 0",
        description="Base Adam step size.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.adam.params.b1",
        type_name="float",
        default=0.9,
        constraints="finite float in [0, 1)",
        description="Adam first-moment exponential decay rate.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.adam.params.b2",
        type_name="float",
        default=0.999,
        constraints="finite float in [0, 1)",
        description="Adam second-moment exponential decay rate.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.adam.params.eps",
        type_name="float",
        default=1e-8,
        constraints="finite float > 0",
        description="Adam numerical stability epsilon.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.adam.params.weight_decay",
        type_name="float",
        default=0.0,
        constraints="finite float >= 0",
        description="Weight decay coefficient.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.adam.params.decoupled_weight_decay",
        type_name="bool",
        default=False,
        constraints="bool",
        description="Apply AdamW decoupled weight decay instead of L2 penalty.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.adam.params.norm_seq_grad",
        type_name="bool",
        default=False,
        constraints="bool",
        description="Normalize sequence gradients before Adam moment updates.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.adam.params.grad_norm_eps",
        type_name="float",
        default=1e-7,
        constraints="finite float > 0",
        description="Numerical denominator epsilon for sequence gradient normalization.",
    ),
    ParameterSpec(
        path="optimizer.hallucination_lab.adam.params.norm_seq_grad_scope",
        type_name="str",
        default="per_var",
        constraints="one of {'per_var', 'global'}",
        description="Reduction scope for sequence gradient normalization.",
    ),
)

CONFIG_SCHEMA: Final[Mapping[str, ParameterSpec]] = MappingProxyType({
    spec.path: spec for spec in _SCHEMA_LIST
})


def _schema_default(path: str) -> Any:
    """Return an independent mutable JSON copy of the authoritative default in CONFIG_SCHEMA."""
    spec = CONFIG_SCHEMA[path]
    if not spec.has_default:
        raise KeyError(f"CONFIG_SCHEMA[{path!r}] has no default value.")
    return thaw_json_value(spec.default)


def _schema_children(prefix: str) -> tuple[str, ...]:
    """Return sorted direct child names declared under ``prefix`` in CONFIG_SCHEMA."""
    head = f"{prefix}."
    names: list[str] = []
    for path in CONFIG_SCHEMA:
        if path.startswith(head):
            rest = path[len(head):]
            if "." not in rest and "[" not in rest:
                names.append(rest)
    return tuple(sorted(names))


def _schema_defaults_map(prefix: str) -> dict[str, Any]:
    """Build a fresh mutable mapping of direct child defaults from CONFIG_SCHEMA."""
    out: dict[str, Any] = {}
    for name in _schema_children(prefix):
        spec = CONFIG_SCHEMA[f"{prefix}.{name}"]
        if spec.has_default:
            out[name] = thaw_json_value(spec.default)
    return out


_BUILTIN_SGD_DEFAULTS: Final[Mapping[str, Any]] = freeze_json_value(
    _schema_defaults_map("optimizer.hallucination_lab.sgd.params")
)
_BUILTIN_ADAM_DEFAULTS: Final[Mapping[str, Any]] = freeze_json_value(
    _schema_defaults_map("optimizer.hallucination_lab.adam.params")
)


# ---------------------------------------------------------------------------
# Single canonical source/path segment formatter & path-error message helper
# ---------------------------------------------------------------------------

_BARE_SOURCE_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]+$")


def _append_source_key(prefix: str, key: str) -> str:
    """Append an object key to a canonical provenance/sort path without delimiter collisions.

    Ordinary keys matching ``[A-Za-z0-9_-]+`` keep dot notation (``a.b``). Any other
    legal JSON key (containing ``.``, ``[``, ``]``, quotes, backslashes, whitespace,
    or non-ASCII/control characters) uses JSON-quoted bracket notation (``a["g.p"]``),
    making object keys strictly disjoint from dot paths and integer array indices.
    """
    if _BARE_SOURCE_KEY_RE.fullmatch(key):
        return f"{prefix}.{key}" if prefix else key
    quoted = json.dumps(key, ensure_ascii=True)
    return f"{prefix}[{quoted}]"


def _append_source_index(prefix: str, index: int) -> str:
    """Append a non-negative integer array index (``[0]``) to a canonical path."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError(f"Array path index must be a non-negative int, got {index!r}.")
    return f"{prefix}[{index}]"


def _prune_source_descendants(sources: dict[str, str], ancestor_path: str) -> list[str]:
    """Remove and return all descendant provenance keys strictly under canonical ``ancestor_path``."""
    prefix_dot = f"{ancestor_path}."
    prefix_idx = f"{ancestor_path}["
    ghost_keys = [k for k in sources if k.startswith(prefix_dot) or k.startswith(prefix_idx)]
    for gk in ghost_keys:
        del sources[gk]
    return ghost_keys


def _invalid_path_message(field: str, val: Any, reason: str) -> str:
    """Return a safe static diagnostic message for an invalid path value (zero raw echo)."""
    if reason == "nul":
        return f"{field} must not contain NUL bytes."
    if reason == "encoding":
        return f"{field} contains characters not representable as an OS path."
    if reason == "empty":
        return f"{field} must be a non-empty path string."
    return f"{field} must be a valid path string or PathLike, got {type(val).__name__}."



# ---------------------------------------------------------------------------
# Error helpers, phase error collector & strict file reading
# ---------------------------------------------------------------------------

def _config_error(field: str, message: str, *, phase: str = "config") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONFIG,
            phase=phase,
            field=field,
            impact="Invalid configuration rejected before execution.",
            message=message,
        )
    )


def _usage_error(field: str, message: str, *, phase: str = "usage") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.USAGE,
            phase=phase,
            field=field,
            impact="Invalid request or command arguments.",
            message=message,
        )
    )


def _read_error(
    field: str,
    message: str,
    *,
    reason: str,
    phase: str = "read",
) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.READ,
            phase=phase,
            field=field,
            impact="Required source path is missing or unreadable.",
            message=message,
            related_ids={"reason": reason},
        )
    )


def _build_known_schema_patterns() -> frozenset[str]:
    """Build static allowlist of known schema path patterns derived from CONFIG_SCHEMA."""
    patterns: set[str] = {
        "version",
        "run",
        "model",
        "precision",
        "eval",
        "eval.loss",
        "problem",
        "schedule",
        "schedule.phases",
        "schedule.terminal_spec",
        "schedule.adaptive_plateau",
        "loss",
        "optimizer",
        "optimizer.params",
        "precision_policy",
    }

    def _add_with_prefixes(path: str) -> None:
        parts = path.split(".")
        for i in range(1, len(parts) + 1):
            patterns.add(".".join(parts[:i]))

    for spath, spec in CONFIG_SCHEMA.items():
        _add_with_prefixes(spath)
        # Curve-capable parameters accept inline ParamCurve subfields
        if "curve" in spec.type_name:
            for csub in ("start", "end", "curve", "endpoint_convention"):
                _add_with_prefixes(f"{spath}.{csub}")
        # Constant & preset schedule keys appear directly under schedule.<key> in config/overrides
        for sched_pref in (
            "schedule.constant.",
            "schedule.colabdesign_3stage.",
            "schedule.bindcraft2_3stage.",
            "schedule.switchcraft_4stage.",
        ):
            if spath.startswith(sched_pref):
                leaf = spath[len(sched_pref) :]
                _add_with_prefixes(f"schedule.{leaf}")
                if "curve" in spec.type_name:
                    for csub in ("start", "end", "curve", "endpoint_convention"):
                        _add_with_prefixes(f"schedule.{leaf}.{csub}")
        # schedule.terminal_spec shares all schedule.phases[] fields
        if spath.startswith("schedule.phases[]."):
            leaf = spath[len("schedule.phases[].") :]
            _add_with_prefixes(f"schedule.terminal_spec.{leaf}")
            if "curve" in spec.type_name:
                for csub in ("start", "end", "curve", "endpoint_convention"):
                    _add_with_prefixes(f"schedule.terminal_spec.{leaf}.{csub}")
        # Built-in optimizer params appear under optimizer.params.<key>
        for opt_pref in (
            "optimizer.hallucination_lab.adam.params.",
            "optimizer.hallucination_lab.sgd.params.",
        ):
            if spath.startswith(opt_pref):
                leaf = spath[len(opt_pref) :]
                _add_with_prefixes(f"optimizer.params.{leaf}")

    for pp_field in dataclasses.fields(PrecisionPolicy):
        _add_with_prefixes(f"precision_policy.{pp_field.name}")

    return frozenset(patterns)


_KNOWN_SCHEMA_PATTERNS: Final[frozenset[str]] = _build_known_schema_patterns()


def _normalize_schema_segment(seg: str) -> tuple[str, str] | None:
    """Normalize a path segment with optional bounded integer indices (e.g. ``phases[0]`` -> ``phases[]``).

    Returns ``(safe_seg, norm_seg)`` or ``None`` if bracket syntax is malformed or suspiciously long.
    """
    if "[" not in seg and "]" not in seg:
        return seg, seg
    lb = seg.find("[")
    if lb <= 0:
        return None
    head = seg[:lb]
    rest = seg[lb:]
    norm_suffix = ""
    safe_suffix = ""
    idx = 0
    while idx < len(rest):
        if rest[idx] != "[":
            return None
        rb = rest.find("]", idx + 1)
        if rb < 0:
            return None
        num = rest[idx + 1 : rb]
        if not num.isdigit() or len(num) > 6:
            return None
        norm_suffix += "[]"
        safe_suffix += f"[{num}]"
        idx = rb + 1
    return f"{head}{safe_suffix}", f"{head}{norm_suffix}"


def _safe_schema_location(raw_field: str, *, fallback: str = "config") -> tuple[str, bool]:
    """Resolve ``raw_field`` to a safe known schema location without echoing arbitrary unknown keys.

    Returns ``(safe_location, is_exact_known_path)``. Known schema keys and static
    section prefixes are preserved verbatim; unknown keys and arbitrary user map
    keys are never echoed in default diagnostics.
    """
    if not isinstance(raw_field, str) or not raw_field:
        return fallback, False
    segs = raw_field.split(".")
    safe_parts: list[str] = []
    norm_parts: list[str] = []
    for seg in segs:
        if not seg:
            return (".".join(safe_parts) if safe_parts else fallback), False
        norm_pair = _normalize_schema_segment(seg)
        if norm_pair is None:
            return (".".join(safe_parts) if safe_parts else fallback), False
        safe_seg, norm_seg = norm_pair
        cand_norm = ".".join([*norm_parts, norm_seg])
        if cand_norm in _KNOWN_SCHEMA_PATTERNS:
            safe_parts.append(safe_seg)
            norm_parts.append(norm_seg)
            continue
        # Wildcard named reference structure map: replace user ref name with static '<name>'
        cur_norm = ".".join(norm_parts)
        if cur_norm == "problem.states[].reference_structures":
            safe_parts.append("<name>")
            norm_parts.append("<name>")
            continue
        return (".".join(safe_parts) if safe_parts else fallback), False
    return (".".join(safe_parts) if safe_parts else fallback), True


def safe_schema_location(raw_field: str, *, fallback: str = "config") -> tuple[str, bool]:
    """Public alias of ``_safe_schema_location`` for shared diagnostic sanitization."""
    return _safe_schema_location(raw_field, fallback=fallback)


class _ErrorCollector:
    """Collects CONFIG diagnostics in one phase and raises the lexicographically first field."""

    def __init__(self, phase: str) -> None:
        self.phase = phase
        self._items: list[tuple[str, int, HallucinationLabError]] = []
        self._source_path_blockers: list[str] = []

    def add(
        self,
        field: str,
        message: str,
        *,
        sort_key: str | None = None,
        cause: BaseException | None = None,
    ) -> None:
        err = _config_error(field, message, phase=self.phase)
        if cause is not None:
            err.__cause__ = cause
        self._items.append((field if sort_key is None else sort_key, len(self._items), err))

    def add_error(
        self,
        err: HallucinationLabError,
        *,
        sort_key: str | None = None,
    ) -> None:
        field = err.diagnostic.field or ""
        self._items.append((field if sort_key is None else sort_key, len(self._items), err))

    def mark_source_path_blocker(self, path: str) -> None:
        self._source_path_blockers.append(path)

    @property
    def source_path_blockers(self) -> tuple[str, ...]:
        return tuple(self._source_path_blockers)

    def has_errors(self) -> bool:
        return bool(self._items)

    def raise_first(self) -> None:
        if self._items:
            self._items.sort(key=lambda item: (item[0], item[1]))
            raise self._items[0][2]


def _is_int_str_digits_limit_error(exc: ValueError) -> bool:
    """Return True iff ``exc`` is CPython's ``int_max_str_digits`` conversion limit ValueError."""
    msg = str(exc)
    return "Exceeds the limit" in msg and "integer string conversion" in msg


def _exceeds_int_str_digits_limit(value: int) -> bool:
    """Return True iff ``value`` cannot be decimal-serialized under ``sys.get_int_max_str_digits()``."""
    limit = sys.get_int_max_str_digits()
    if limit <= 0:
        return False
    # Exact integer bounds: 2**(3*limit) = 8**limit < 10**limit < 16**limit = 2**(4*limit).
    bits = value.bit_length()
    if bits < limit * 3:
        return False
    if bits > limit * 4:
        return True
    try:
        str(value)
    except ValueError as exc:
        if _is_int_str_digits_limit_error(exc):
            return True
        raise
    return False


def _safe_sort_key(key: Any) -> tuple[str, str]:
    if isinstance(key, int) and not isinstance(key, bool) and _exceeds_int_str_digits_limit(key):
        sign = "-" if key < 0 else "+"
        return (f"<int_over_limit:{sign}:{key.bit_length():012d}:{hex(abs(key))}>", type(key).__name__)
    return (str(key), type(key).__name__)


def _safe_sorted_items(mapping: Mapping[Any, Any]) -> list[tuple[Any, Any]]:
    """Sort arbitrary mapping entries deterministically without bare TypeError on mixed key types."""
    return sorted(mapping.items(), key=lambda kv: _safe_sort_key(kv[0]))


def read_bytes_strict(
    path: str | os.PathLike[str],
    *,
    field: str,
    phase: str = "read",
) -> bytes:
    """Read raw file bytes with ``READ`` reason classification (missing vs permission)."""
    raw, reason = validate_path_value(path)
    if reason is not None or raw is None:
        raise _usage_error(field, _invalid_path_message(field, path, reason or "type"))
    p = Path(raw)
    try:
        if p.exists() and p.is_dir():
            raise _read_error(
                field,
                f"Expected file for {field}, but path is a directory.",
                reason="not_a_file",
                phase=phase,
            )
        return p.read_bytes()
    except ValueError as exc:
        raise _usage_error(field, f"{field} is not a valid OS path.") from exc
    except FileNotFoundError as exc:
        raise _read_error(
            field,
            f"Source file for {field} does not exist.",
            reason="missing",
            phase=phase,
        ) from exc
    except PermissionError as exc:
        raise _read_error(
            field,
            f"Permission denied reading source file for {field}.",
            reason="permission",
            phase=phase,
        ) from exc
    except IsADirectoryError as exc:
        raise _read_error(
            field,
            f"Expected file for {field}, but path is a directory.",
            reason="not_a_file",
            phase=phase,
        ) from exc
    except OSError as exc:
        raise _read_error(
            field,
            f"Failed to read source file for {field}: {type(exc).__name__}.",
            reason="io_error",
            phase=phase,
        ) from exc


def check_path_readable(
    path: str | os.PathLike[str],
    *,
    field: str,
    expect_dir: bool = False,
    allow_dir_or_file: bool = False,
    phase: str = "read",
) -> Path:
    """Verify a path exists and is readable without modifying it."""
    raw, reason = validate_path_value(path)
    if reason is not None or raw is None:
        raise _usage_error(field, _invalid_path_message(field, path, reason or "type"))
    p = Path(raw)
    try:
        p.stat()
    except ValueError as exc:
        raise _usage_error(field, f"{field} is not a valid OS path.") from exc
    except FileNotFoundError as exc:
        raise _read_error(
            field,
            f"Source path for {field} does not exist.",
            reason="missing",
            phase=phase,
        ) from exc
    except PermissionError as exc:
        raise _read_error(
            field,
            f"Permission denied accessing source path for {field}.",
            reason="permission",
            phase=phase,
        ) from exc
    except OSError as exc:
        raise _read_error(
            field,
            f"Cannot access source path for {field}: {type(exc).__name__}.",
            reason="io_error",
            phase=phase,
        ) from exc
    if not allow_dir_or_file:
        if expect_dir and not p.is_dir():
            raise _read_error(
                field,
                f"Expected directory for {field}, but found a non-directory.",
                reason="not_a_directory",
                phase=phase,
            )
        if not expect_dir and p.is_dir():
            raise _read_error(
                field,
                f"Expected file for {field}, but found a directory.",
                reason="not_a_file",
                phase=phase,
            )
    if p.is_dir():
        try:
            os.listdir(p)
        except PermissionError as exc:
            raise _read_error(
                field,
                f"Permission denied listing directory for {field}.",
                reason="permission",
                phase=phase,
            ) from exc
        except OSError as exc:
            raise _read_error(
                field,
                f"Cannot read directory for {field}: {type(exc).__name__}.",
                reason="io_error",
                phase=phase,
            ) from exc
    else:
        try:
            with p.open("rb"):
                pass
        except PermissionError as exc:
            raise _read_error(
                field,
                f"Permission denied reading file for {field}.",
                reason="permission",
                phase=phase,
            ) from exc
        except OSError as exc:
            raise _read_error(
                field,
                f"Cannot open file for {field}: {type(exc).__name__}.",
                reason="io_error",
                phase=phase,
            ) from exc
    return p


def load_toml_config(
    path: str | os.PathLike[str],
    *,
    field: str = "config_path",
) -> tuple[dict[str, Any], Path]:
    """Load and parse a UTF-8 TOML config file (READ -> decode -> syntax)."""
    raw_str, reason = validate_path_value(path)
    if reason is not None or raw_str is None:
        raise _usage_error(field, _invalid_path_message(field, path, reason or "type"))
    raw_bytes = read_bytes_strict(raw_str, field=field, phase="read.config")
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise _config_error(
            field,
            f"Configuration file is not valid UTF-8 (byte offset {exc.start}).",
            phase="config.decode",
        ) from exc
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise _config_error(
            field,
            "Configuration file contains a TOML syntax error.",
            phase="config.syntax",
        ) from exc
    except ValueError as exc:
        if not _is_int_str_digits_limit_error(exc):
            raise
        raise _config_error(
            field,
            "Configuration file contains an integer exceeding the supported decimal digit limit.",
            phase="config.syntax",
        ) from exc
    if not isinstance(parsed, dict):
        raise _config_error(field, "TOML document root must be a table.", phase="config.syntax")
    return parsed, Path(raw_str).resolve().parent


def validate_export_format(value: Any, *, field: str = "format") -> Literal["json", "markdown"]:
    """Validate export format at CONFIG phase."""
    if not isinstance(value, str) or value not in _ALLOWED_EXPORT_FORMATS:
        raise _config_error(
            field,
            f"Unsupported export format; expected one of {sorted(_ALLOWED_EXPORT_FORMATS)}.",
            phase="config.export",
        )
    return value  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Override string parsing & dotted-path nesting (CLI --set helper, zero eval)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class DeferredOverrideLiteral:
    """Deferred CLI ``--set`` value literal decoded in Phase 3c (``config.overrides``).

    Preserves error precedence so a broken TOML value literal in ``--set``
    never raises ``CONFIG (2)`` before Stage 1 (USAGE), Stage 2 (READ), or
    earlier Stage 3 phases (decode/syntax/version/raw base fields).
    """

    key: str
    raw_value: str


def _safe_override_field_and_label(key: str) -> tuple[str, str]:
    """Return ``(safe_field, safe_context_phrase)`` without echoing unknown keys."""
    safe_loc, is_exact = _safe_schema_location(key, fallback="overrides")
    if is_exact:
        return safe_loc, f"for '{safe_loc}'"
    return safe_loc, f"under '{safe_loc}'"


def _parse_override_value_literal(key: str, raw_val: str) -> Any:
    safe_field, label = _safe_override_field_and_label(key)
    if raw_val.lstrip(" \t").startswith(("\n", "\r")):
        raise _config_error(
            safe_field,
            f"Override {label} must start its value on the same line (leading newlines or trailing statements are not allowed).",
            phase="config.overrides",
        )
    val_stripped = raw_val.strip()
    if val_stripped == "null":
        return None
    if val_stripped == "":
        return ""
    try:
        doc = tomllib.loads(f"v = {val_stripped}")
    except tomllib.TOMLDecodeError as exc:
        if (
            val_stripped[0] in ('"', "'", "[", "{")
            or "\n" in val_stripped
            or "\r" in val_stripped
            or "\x00" in val_stripped
        ):
            raise _config_error(
                safe_field,
                f"Invalid TOML literal in override {label}.",
                phase="config.overrides",
            ) from exc
        return val_stripped
    except ValueError as exc:
        if not _is_int_str_digits_limit_error(exc):
            raise
        raise _config_error(
            safe_field,
            f"Integer literal in override {label} exceeds the supported decimal digit limit.",
            phase="config.overrides",
        ) from exc
    if len(doc) != 1 or "v" not in doc:
        raise _config_error(
            safe_field,
            f"Override {label} must contain exactly one TOML value (trailing fields or statements are not allowed).",
            phase="config.overrides",
        )
    parsed = doc["v"]
    if isinstance(parsed, (datetime.datetime, datetime.date, datetime.time)):
        return parsed.isoformat()
    return parsed


def _has_invalid_dotted_segments(segs: Sequence[str]) -> bool:
    return any(
        not seg or seg != seg.strip() or "\n" in seg or "\r" in seg or "\x00" in seg
        for seg in segs
    )


def parse_override_assignment(
    assignment: str,
    *,
    field: str = "overrides",
    defer_value_parse: bool = False,
) -> tuple[str, Any]:
    """Parse ``dotted.key=value`` using safe TOML literal parsing (zero eval).

    When ``defer_value_parse=True``, Stage 1 USAGE checks (``KEY=VALUE`` form
    and valid dotted key syntax) run immediately while the raw literal value is
    wrapped in ``DeferredOverrideLiteral`` for Phase 3c decoding in
    ``resolve_config``.
    """
    if not isinstance(assignment, str) or "=" not in assignment:
        raise _usage_error(field, f"Override must have form KEY=VALUE (got invalid {type(assignment).__name__}).")
    key, raw_val = assignment.split("=", 1)
    key = key.strip()
    segs = key.split(".")
    if not key or _has_invalid_dotted_segments(segs):
        raise _usage_error(field, "Invalid dotted override key syntax.")
    if defer_value_parse:
        return key, DeferredOverrideLiteral(key=key, raw_value=raw_val)
    return key, _parse_override_value_literal(key, raw_val)


def _source_path_blocker_for_override_path(raw_key: str, safe_field: str) -> str | None:
    """Return the blocked source-path prefix iff an override decode failure affects source paths."""
    for candidate in (raw_key, safe_field):
        if candidate in ("model", "model.weights_path"):
            return "model.weights_path"
        if candidate == "problem":
            return "problem"
        if candidate == "problem.init_vars_path":
            return "problem.init_vars_path"
        if candidate == "problem.states" or candidate.startswith(("problem.states[", "problem.states.")):
            return "problem.states"
    return None


def _materialize_deferred_overrides(
    mapping: Mapping[Any, Any],
    errs: _ErrorCollector,
    *,
    prefix: str = "",
) -> tuple[dict[Any, Any], bool]:
    """Decode ``DeferredOverrideLiteral`` leaves during Phase 3c (``config.overrides``).

    Collects literal parse failures into ``errs`` with internal ``sort_key`` set
    to the raw dotted path while exposing only safe schema locations in
    ``Diagnostic.field`` and ``Diagnostic.message``.
    """
    out: dict[Any, Any] = {}
    had_failure = False
    for k, v in _safe_sorted_items(mapping):
        if isinstance(k, str) and k:
            path = f"{prefix}.{k}" if prefix else k
        else:
            path = prefix or "overrides"
        if isinstance(v, DeferredOverrideLiteral):
            raw_key = v.key or path
            try:
                out[k] = _parse_override_value_literal(raw_key, v.raw_value)
            except HallucinationLabError as exc:
                safe_f, _ = _safe_schema_location(exc.diagnostic.field or raw_key, fallback="overrides")
                errs.add(
                    safe_f,
                    exc.diagnostic.message,
                    sort_key=raw_key,
                    cause=exc.__cause__,
                )
                blocker = _source_path_blocker_for_override_path(raw_key, safe_f)
                if blocker is not None:
                    errs.mark_source_path_blocker(blocker)
                had_failure = True
        elif isinstance(v, Mapping):
            child_out, child_failed = _materialize_deferred_overrides(v, errs, prefix=path)
            if child_failed:
                had_failure = True
            if len(v) == 0 or len(child_out) > 0:
                out[k] = child_out
        else:
            out[k] = v
    return out, had_failure


def nest_dotted_overrides(
    pairs: Sequence[tuple[str, Any]],
    *,
    field: str = "overrides",
) -> dict[str, Any]:
    """Convert dotted ``(key, value)`` pairs into a nested dict, collecting all USAGE collisions deterministically.

    Sorts all collected syntax/duplicate/parent-child USAGE errors by raw dotted
    key while displaying only safe schema locations in ``Diagnostic.field`` and
    ``Diagnostic.message``.
    """
    root: dict[str, Any] = {}
    seen_keys: set[str] = set()
    usage_errs: list[tuple[str, str, HallucinationLabError]] = []

    def _add_usage(sort_key: str, diag_field: str, msg: str) -> None:
        usage_errs.append((sort_key, msg, _usage_error(diag_field, msg, phase="usage.overrides")))

    for dotted_key, val in pairs:
        if not isinstance(dotted_key, str) or not dotted_key:
            _add_usage(field, field, "Override key must be a non-empty dotted string.")
            continue
        parts = dotted_key.split(".")
        if _has_invalid_dotted_segments(parts):
            _add_usage(dotted_key, field, "Invalid dotted override key syntax.")
            continue
        safe_key_field, key_is_known = _safe_schema_location(dotted_key, fallback=field)
        if dotted_key in seen_keys:
            msg = (
                f"Duplicate override option for key '{safe_key_field}'."
                if key_is_known
                else "Duplicate override option key."
            )
            _add_usage(dotted_key, safe_key_field, msg)
            continue
        # Reject child key if ANY strict ancestor was already explicitly assigned
        # (including parent=null, parent={}, or parent=scalar).
        ancestor_conflict: str | None = None
        for idx in range(1, len(parts)):
            prefix = ".".join(parts[:idx])
            if prefix in seen_keys:
                ancestor_conflict = prefix
                break
        if ancestor_conflict is not None:
            safe_pref, pref_is_known = _safe_schema_location(ancestor_conflict, fallback=field)
            msg = (
                f"Conflicting parent/child overrides under '{safe_pref}'."
                if pref_is_known
                else "Conflicting parent/child override keys."
            )
            _add_usage(ancestor_conflict, safe_pref, msg)
            continue

        cursor = root
        conflict_hit = False
        for idx, part in enumerate(parts[:-1]):
            if part not in cursor:
                nxt: dict[str, Any] = {}
                cursor[part] = nxt
                cursor = nxt
            elif isinstance(cursor[part], dict):
                cursor = cursor[part]
            else:
                prefix = ".".join(parts[: idx + 1])
                safe_pref, pref_is_known = _safe_schema_location(prefix, fallback=field)
                msg = (
                    f"Conflicting parent/child overrides under '{safe_pref}'."
                    if pref_is_known
                    else "Conflicting parent/child override keys."
                )
                _add_usage(prefix, safe_pref, msg)
                conflict_hit = True
                break
        if conflict_hit:
            continue
        leaf = parts[-1]
        if leaf in cursor:
            msg = (
                f"Conflicting parent/child overrides under '{safe_key_field}'."
                if key_is_known
                else "Conflicting parent/child override keys."
            )
            _add_usage(dotted_key, safe_key_field, msg)
            continue
        seen_keys.add(dotted_key)
        cursor[leaf] = val

    if usage_errs:
        usage_errs.sort(key=lambda item: (item[0], item[1]))
        raise usage_errs[0][2]
    return root


# ---------------------------------------------------------------------------
# Strict primitive & nested validators (error-collecting, safe diagnostics)
# ---------------------------------------------------------------------------

_INVALID: Final[object] = object()


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _safe_to_finite_float(v: Any) -> float | None:
    """Convert non-bool int/float to finite IEEE-754 float64, returning None on non-finite or OverflowError."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        fv = float(v)
    except OverflowError:
        return None
    return fv if math.isfinite(fv) else None


def _is_finite_number(v: Any) -> bool:
    return _safe_to_finite_float(v) is not None


def _check_mapping(val: Any, field: str, errs: _ErrorCollector) -> Mapping[Any, Any] | None:
    if not isinstance(val, Mapping):
        errs.add(field, f"{field} must be a mapping/table, got {type(val).__name__}.")
        return None
    return val


def _check_section_keys(
    mapping: Mapping[Any, Any],
    allowed: frozenset[str],
    prefix: str,
    errs: _ErrorCollector,
) -> list[str]:
    """Validate mapping keys (strict str, no unknown keys) and return valid sorted known keys."""
    valid_known: list[str] = []
    for k, _ in _safe_sorted_items(mapping):
        if not isinstance(k, str) or not k:
            target_field = prefix or "config"
            errs.add(target_field, f"{target_field} keys must be non-empty strings, got {type(k).__name__}.")
            continue
        if k not in allowed:
            full_field = f"{prefix}.{k}" if prefix else k
            fallback_loc = "overrides" if errs.phase == "config.overrides" else "config"
            safe_loc = prefix or fallback_loc
            errs.add(
                safe_loc,
                f"Unknown configuration field in '{safe_loc}'.",
                sort_key=full_field,
            )
            continue
        valid_known.append(k)
    return valid_known


def _check_bool(val: Any, field: str, errs: _ErrorCollector) -> Any:
    if not isinstance(val, bool):
        errs.add(field, f"{field} must be bool, got {type(val).__name__}.")
        return _INVALID
    return val


def _check_int(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
    nullable: bool = False,
) -> Any:
    if val is None and nullable:
        return None
    if not _is_int(val):
        errs.add(field, f"{field} must be int, got {type(val).__name__}.")
        return _INVALID
    iv = int(val)
    if _exceeds_int_str_digits_limit(iv):
        errs.add(field, f"{field} exceeds the supported integer decimal digit limit.")
        return _INVALID
    if min_val is not None and iv < min_val:
        errs.add(field, f"{field} must be >= {min_val}.")
        return _INVALID
    if max_val is not None and iv > max_val:
        errs.add(field, f"{field} must be <= {max_val}.")
        return _INVALID
    return iv


def _check_float(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    min_val: float | None = None,
    min_exclusive: bool = False,
    max_val: float | None = None,
    max_exclusive: bool = False,
    nullable: bool = False,
) -> Any:
    if val is None and nullable:
        return None
    if isinstance(val, float) and not math.isfinite(val):
        errs.add(field, f"{field} must be a finite real number (got non-finite float).")
        return _INVALID
    if isinstance(val, int) and not isinstance(val, bool):
        fv = _safe_to_finite_float(val)
        if fv is None:
            errs.add(field, f"{field} integer value overflows IEEE-754 float64 range.")
            return _INVALID
    else:
        fv = _safe_to_finite_float(val)
        if fv is None:
            errs.add(field, f"{field} must be a finite real number, got {type(val).__name__}.")
            return _INVALID
    if min_val is not None:
        if (min_exclusive and fv <= min_val) or (not min_exclusive and fv < min_val):
            op = ">" if min_exclusive else ">="
            errs.add(field, f"{field} must be {op} {min_val}.")
            return _INVALID
    if max_val is not None:
        if (max_exclusive and fv >= max_val) or (not max_exclusive and fv > max_val):
            op = "<" if max_exclusive else "<="
            errs.add(field, f"{field} must be {op} {max_val}.")
            return _INVALID
    return fv


def _check_str(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    non_empty: bool = True,
    allowed: frozenset[str] | None = None,
    nullable: bool = False,
) -> Any:
    if val is None and nullable:
        return None
    if not isinstance(val, str):
        errs.add(field, f"{field} must be str, got {type(val).__name__}.")
        return _INVALID
    if non_empty and not val.strip():
        errs.add(field, f"{field} must be a non-empty string.")
        return _INVALID
    if allowed is not None and val not in allowed:
        errs.add(field, f"{field} must be one of {sorted(allowed)}.")
        return _INVALID
    return val


def _check_path_str(
    val: Any,
    field: str,
    origin_dir: Path,
    errs: _ErrorCollector,
    *,
    nullable: bool = False,
    sort_key: str | None = None,
) -> Any:
    if val is None and nullable:
        return None
    raw, reason = validate_path_value(val)
    if reason is not None or raw is None:
        errs.add(field, _invalid_path_message(field, val, reason or "type"), sort_key=sort_key)
        errs.mark_source_path_blocker(field)
        return _INVALID
    p = Path(raw)
    if p.is_absolute():
        return os.path.abspath(str(p))
    return os.path.abspath(str(origin_dir / p))


def _check_json_finite(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    _sort_prefix: str | None = None,
) -> Any:
    skey = field if _sort_prefix is None else _sort_prefix
    if val is None or isinstance(val, (bool, str)):
        return val
    if isinstance(val, int):
        if _exceeds_int_str_digits_limit(val):
            errs.add(field, f"{field} integer exceeds the supported decimal digit limit.", sort_key=skey)
            return _INVALID
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            errs.add(field, f"{field} must contain finite numbers only.", sort_key=skey)
            return _INVALID
        return val
    if isinstance(val, datetime.date) and not isinstance(val, datetime.datetime):
        return val.isoformat()
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        ok = True
        for k, v in _safe_sorted_items(val):
            if not isinstance(k, str) or not k:
                errs.add(
                    field,
                    f"{field} keys must be non-empty strings, got {type(k).__name__}.",
                    sort_key=skey,
                )
                ok = False
                continue
            cv = _check_json_finite(v, field, errs, _sort_prefix=_append_source_key(skey, k))
            if cv is _INVALID:
                ok = False
            else:
                out[k] = cv
        return out if ok else _INVALID
    if isinstance(val, (list, tuple)):
        out_list: list[Any] = []
        ok = True
        for i, v in enumerate(val):
            cv = _check_json_finite(v, field, errs, _sort_prefix=_append_source_index(skey, i))
            if cv is _INVALID:
                ok = False
            else:
                out_list.append(cv)
        return out_list if ok else _INVALID
    errs.add(
        field,
        f"{field} contains unsupported non-JSON data type {type(val).__name__}.",
        sort_key=skey,
    )
    return _INVALID


def _check_aa_bias(val: Any, field: str, errs: _ErrorCollector) -> Any:
    """Validate ``aa_bias`` against CONFIG_SCHEMA & contracts (global (20,) or per-var (L_v, 20), or null).

    Preserves exact Python IEEE-754 float64 values (no float32 truncation) and
    never rejects legal non-empty string VarId keys or empty mapping ``{}``.
    """
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        if len(val) != 20:
            errs.add(field, f"{field} global bias vector must have exact length 20 (got {len(val)}).")
            return _INVALID
        out_vec: list[float] = []
        ok = True
        for idx, elem in enumerate(val):
            if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                errs.add(
                    f"{field}[{idx}]",
                    f"{field}[{idx}] must be a finite number (not bool), got {type(elem).__name__}.",
                )
                ok = False
                continue
            fval = _safe_to_finite_float(elem)
            if fval is None:
                errs.add(f"{field}[{idx}]", f"{field}[{idx}] must be a finite float64-representable number.")
                ok = False
                continue
            out_vec.append(fval)
        return out_vec if ok else _INVALID
    if isinstance(val, Mapping):
        out_map: dict[str, list[list[float]]] = {}
        ok = True
        for k, rows in _safe_sorted_items(val):
            if not isinstance(k, str) or not k.strip():
                errs.add(field, f"{field} keys must be non-empty strings, got {type(k).__name__}.")
                ok = False
                continue
            vsort = f"{field}.{k}"
            if not isinstance(rows, (list, tuple)) or len(rows) == 0:
                errs.add(field, f"{field} entry must be a non-empty 2D sequence of shape (L_v, 20).", sort_key=vsort)
                ok = False
                continue
            norm_rows: list[list[float]] = []
            var_ok = True
            for r_idx, row in enumerate(rows):
                rsort = f"{vsort}[{r_idx}]"
                if not isinstance(row, (list, tuple)) or len(row) != 20:
                    errs.add(field, f"{field} row {r_idx} must be a 20-element finite numeric vector.", sort_key=rsort)
                    var_ok = False
                    continue
                norm_row: list[float] = []
                row_ok = True
                for c_idx, elem in enumerate(row):
                    if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                        errs.add(
                            field,
                            f"{field} entry at [{r_idx}][{c_idx}] must be a finite number (not bool), got {type(elem).__name__}.",
                            sort_key=f"{rsort}[{c_idx}]",
                        )
                        row_ok = False
                        continue
                    fval = _safe_to_finite_float(elem)
                    if fval is None:
                        errs.add(field, f"{field} entry at [{r_idx}][{c_idx}] must be a finite float64-representable number.", sort_key=f"{rsort}[{c_idx}]")
                        row_ok = False
                        continue
                    norm_row.append(fval)
                if row_ok:
                    norm_rows.append(norm_row)
                else:
                    var_ok = False
            if var_ok:
                out_map[k] = norm_rows
            else:
                ok = False
        return out_map if ok else _INVALID
    errs.add(
        field,
        f"{field} must be a 20-element numeric vector, a per-variable mapping, or null (got {type(val).__name__}).",
    )
    return _INVALID


def _check_allowed_aa_mask(val: Any, field: str, errs: _ErrorCollector) -> Any:
    """Validate ``allowed_aa_mask`` against CONFIG_SCHEMA & contracts (per-var (L_v, 20) bool, or null).

    Never rejects legal non-empty string VarId keys or empty mapping ``{}``;
    requires strict Python bool entries and at least one True per position.
    """
    if val is None:
        return None
    if not isinstance(val, Mapping):
        errs.add(
            field,
            f"{field} must be a per-variable mapping of boolean (L_v, 20) masks or null (got {type(val).__name__}).",
        )
        return _INVALID
    out_map: dict[str, list[list[bool]]] = {}
    ok = True
    for k, rows in _safe_sorted_items(val):
        if not isinstance(k, str) or not k.strip():
            errs.add(field, f"{field} keys must be non-empty strings, got {type(k).__name__}.")
            ok = False
            continue
        vsort = f"{field}.{k}"
        if not isinstance(rows, (list, tuple)) or len(rows) == 0:
            errs.add(field, f"{field} entry must be a non-empty 2D sequence of boolean rows of length 20.", sort_key=vsort)
            ok = False
            continue
        norm_rows: list[list[bool]] = []
        var_ok = True
        for r_idx, row in enumerate(rows):
            rsort = f"{vsort}[{r_idx}]"
            if not isinstance(row, (list, tuple)) or len(row) != 20:
                errs.add(field, f"{field} row {r_idx} must be a 20-element boolean mask row.", sort_key=rsort)
                var_ok = False
                continue
            norm_row: list[bool] = []
            row_ok = True
            for c_idx, elem in enumerate(row):
                if not isinstance(elem, bool):
                    errs.add(
                        field,
                        f"{field} entry at [{r_idx}][{c_idx}] must be a boolean, got {type(elem).__name__}.",
                        sort_key=f"{rsort}[{c_idx}]",
                    )
                    row_ok = False
                    continue
                norm_row.append(elem)
            if row_ok and not any(norm_row):
                errs.add(field, f"{field} row {r_idx} must allow at least one amino acid (at least one true entry).", sort_key=rsort)
                row_ok = False
            if row_ok:
                norm_rows.append(norm_row)
            else:
                var_ok = False
        if var_ok:
            out_map[k] = norm_rows
        else:
            ok = False
    return out_map if ok else _INVALID


_MAX_NESTED_ARRAY_DEPTH: Final[int] = 8


def _walk_nested_typed_array(
    val: Any,
    *,
    field: str,
    sort_prefix: str,
    allow_bool: bool,
    errs: _ErrorCollector,
    _depth: int = 0,
) -> tuple[Any, tuple[int, ...] | None]:
    """Strictly validate a non-empty rectangular nested sequence before any NumPy cast.

    When ``allow_bool=False``: every leaf must be a non-bool finite float64-representable number.
    When ``allow_bool=True``: every leaf must be a Python ``bool`` or finite float64-representable number
    (strictly rejecting strings such as ``"false"``, ``None``, mappings, and arbitrary objects).
    """
    if _depth >= _MAX_NESTED_ARRAY_DEPTH:
        errs.add(
            field,
            f"{field} exceeds maximum supported array nesting depth ({_MAX_NESTED_ARRAY_DEPTH}).",
            sort_key=sort_prefix,
        )
        return _INVALID, None
    if not isinstance(val, (list, tuple)):
        errs.add(
            field,
            f"{field} must be a non-empty rectangular sequence, got {type(val).__name__}.",
            sort_key=sort_prefix,
        )
        return _INVALID, None
    if len(val) == 0:
        errs.add(
            field,
            f"{field} must be a non-empty rectangular array.",
            sort_key=sort_prefix,
        )
        return _INVALID, None

    has_seq = any(isinstance(x, (list, tuple)) for x in val)
    has_leaf = any(not isinstance(x, (list, tuple)) for x in val)
    if has_seq and has_leaf:
        errs.add(
            field,
            f"{field} must have a rectangular array shape (mixed nested sequences and scalars).",
            sort_key=sort_prefix,
        )
        return _INVALID, None

    if has_seq:
        out_rows: list[Any] = []
        expected_sub: tuple[int, ...] | None = None
        ok = True
        for idx, sub in enumerate(val):
            sub_val, sub_shape = _walk_nested_typed_array(
                sub,
                field=field,
                sort_prefix=f"{sort_prefix}[{idx}]",
                allow_bool=allow_bool,
                errs=errs,
                _depth=_depth + 1,
            )
            if sub_val is _INVALID or sub_shape is None:
                ok = False
                continue
            if expected_sub is None:
                expected_sub = sub_shape
            elif sub_shape != expected_sub:
                errs.add(
                    field,
                    f"{field} must have a rectangular array shape (no ragged dimensions).",
                    sort_key=f"{sort_prefix}[{idx}]",
                )
                ok = False
                continue
            out_rows.append(sub_val)
        if not ok or expected_sub is None:
            return _INVALID, None
        return out_rows, (len(val), *expected_sub)

    out_leaves: list[Any] = []
    ok = True
    for idx, elem in enumerate(val):
        ekey = f"{sort_prefix}[{idx}]"
        if allow_bool:
            if isinstance(elem, bool):
                out_leaves.append(elem)
                continue
            if isinstance(elem, (int, float)):
                fv = _safe_to_finite_float(elem)
                if fv is None:
                    errs.add(
                        field,
                        f"{field} entries must be finite booleans or float64-representable numbers.",
                        sort_key=ekey,
                    )
                    ok = False
                    continue
                out_leaves.append(int(elem) if isinstance(elem, int) else fv)
                continue
            errs.add(
                field,
                f"{field} entries must be boolean or finite numeric (got {type(elem).__name__}).",
                sort_key=ekey,
            )
            ok = False
            continue
        if isinstance(elem, bool) or not isinstance(elem, (int, float)):
            errs.add(
                field,
                f"{field} entries must be finite numbers (not bool), got {type(elem).__name__}.",
                sort_key=ekey,
            )
            ok = False
            continue
        fv = _safe_to_finite_float(elem)
        if fv is None:
            errs.add(
                field,
                f"{field} entries must be finite float64-representable numbers.",
                sort_key=ekey,
            )
            ok = False
            continue
        out_leaves.append(fv)
    if not ok:
        return _INVALID, None
    return out_leaves, (len(val),)


def _check_init_vars_mapping(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    param_dtype: str | None = None,
) -> Any:
    """Validate ``problem.init_vars`` mapping ``var_id -> (L_v, 20)`` finite non-bool numeric arrays.

    When ``param_dtype`` is provided (one of ``'float64'``, ``'float32'``, ``'bfloat16'``),
    also verifies that every element converts to a finite value in ``param_dtype`` using
    pure-host IEEE-754 thresholds (zero JAX/NumPy imports).
    """
    im = _check_mapping(val, field, errs)
    if im is None:
        return _INVALID
    out_map: dict[str, list[list[float]]] = {}
    ok = True
    for k, rows in _safe_sorted_items(im):
        if not isinstance(k, str) or not k.strip():
            errs.add(field, f"{field} keys must be non-empty strings, got {type(k).__name__}.")
            ok = False
            continue
        vsort = f"{field}.{k}"
        if not isinstance(rows, (list, tuple)) or len(rows) == 0:
            errs.add(
                field,
                f"{field} entry must be a non-empty 2D finite numeric sequence of shape (L_v, 20).",
                sort_key=vsort,
            )
            ok = False
            continue
        norm_rows: list[list[float]] = []
        var_ok = True
        for r_idx, row in enumerate(rows):
            rsort = f"{vsort}[{r_idx}]"
            if not isinstance(row, (list, tuple)) or len(row) != 20:
                errs.add(
                    field,
                    f"{field} row {r_idx} must be a 20-element finite numeric vector.",
                    sort_key=rsort,
                )
                var_ok = False
                continue
            norm_row: list[float] = []
            row_ok = True
            for c_idx, elem in enumerate(row):
                if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                    errs.add(
                        field,
                        f"{field} entry at [{r_idx}][{c_idx}] must be a finite number (not bool), got {type(elem).__name__}.",
                        sort_key=f"{rsort}[{c_idx}]",
                    )
                    row_ok = False
                    continue
                fval = _safe_to_finite_float(elem)
                if fval is None:
                    errs.add(
                        field,
                        f"{field} entry at [{r_idx}][{c_idx}] must be a finite float64-representable number.",
                        sort_key=f"{rsort}[{c_idx}]",
                    )
                    row_ok = False
                    continue
                if param_dtype is not None and _converts_nonfinite_in_param_dtype(fval, param_dtype):
                    errs.add(
                        field,
                        (
                            f"{field} entry at [{r_idx}][{c_idx}] overflows to non-finite in "
                            f"precision.param_dtype={param_dtype!r}; use finite representable values "
                            f"or higher precision (e.g. 'float32'/'float64')."
                        ),
                        sort_key=f"{rsort}[{c_idx}]",
                    )
                    row_ok = False
                    continue
                norm_row.append(fval)
            if row_ok:
                norm_rows.append(norm_row)
            else:
                var_ok = False
        if var_ok:
            out_map[k] = norm_rows
        else:
            ok = False
    return out_map if ok else _INVALID


def _check_reference_coordinates(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    sort_prefix: str | None = None,
) -> tuple[Any, tuple[int, ...] | None]:
    """Validate reference structure coordinates as a non-empty rectangular (..., 3) finite numeric array (no bool)."""
    sp = field if sort_prefix is None else sort_prefix
    norm, shape = _walk_nested_typed_array(
        val,
        field=field,
        sort_prefix=sp,
        allow_bool=False,
        errs=errs,
    )
    if norm is _INVALID or shape is None:
        return _INVALID, None
    if len(shape) < 2 or shape[-1] != 3:
        errs.add(
            field,
            f"{field} must be a rectangular numeric array with shape (..., 3) and ndim >= 2 (got shape {shape}).",
            sort_key=sp,
        )
        return _INVALID, None
    return norm, shape


def _check_reference_atom_mask(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    expected_shape: tuple[int, ...] | None = None,
    sort_prefix: str | None = None,
) -> tuple[Any, tuple[int, ...] | None]:
    """Validate reference structure atom_mask as a rectangular boolean/finite-numeric array (rejecting str/objects)."""
    sp = field if sort_prefix is None else sort_prefix
    norm, shape = _walk_nested_typed_array(
        val,
        field=field,
        sort_prefix=sp,
        allow_bool=True,
        errs=errs,
    )
    if norm is _INVALID or shape is None:
        return _INVALID, None
    if expected_shape is not None and shape != expected_shape:
        errs.add(
            field,
            f"{field} shape {shape} does not match reference coordinates leading shape {expected_shape}.",
            sort_key=sp,
        )
        return _INVALID, None
    return norm, shape


def validate_init_vars_mapping(
    raw: Any,
    *,
    field: str = "problem.init_vars",
    phase: str = "config.inputs",
    param_dtype: str | None = None,
) -> dict[str, list[list[float]]]:
    """Public shared pure-stdlib validator for ``init_vars`` mappings before any NumPy cast.

    When ``param_dtype`` is provided, also enforces finite representability in that
    ``PrecisionPolicy.param_dtype`` (``'float64'``, ``'float32'``, or ``'bfloat16'``).
    """
    if param_dtype is not None and (not isinstance(param_dtype, str) or param_dtype not in _ALLOWED_FLOAT_DTYPES):
        raise _config_error(
            "precision.param_dtype",
            f"Unsupported param_dtype for init_vars validation.",
            phase=phase,
        )
    errs = _ErrorCollector(phase=phase)
    res = _check_init_vars_mapping(raw, field, errs, param_dtype=param_dtype)
    errs.raise_first()
    assert isinstance(res, dict)
    return res


def validate_reference_coordinates(
    raw: Any,
    *,
    field: str = "problem.states[0].reference_structures.<name>.coordinates",
    phase: str = "config.inputs",
) -> tuple[list[Any], tuple[int, ...]]:
    """Public shared pure-stdlib validator for reference structure coordinates before any NumPy cast."""
    errs = _ErrorCollector(phase=phase)
    res, shape = _check_reference_coordinates(raw, field, errs)
    errs.raise_first()
    assert isinstance(res, list) and shape is not None
    return res, shape


def validate_reference_atom_mask(
    raw: Any,
    *,
    expected_shape: tuple[int, ...] | None = None,
    field: str = "problem.states[0].reference_structures.<name>.atom_mask",
    phase: str = "config.inputs",
) -> tuple[list[Any], tuple[int, ...]]:
    """Public shared pure-stdlib validator for reference structure atom_mask before any NumPy cast."""
    errs = _ErrorCollector(phase=phase)
    res, shape = _check_reference_atom_mask(raw, field, errs, expected_shape=expected_shape)
    errs.raise_first()
    assert isinstance(res, list) and shape is not None
    return res, shape


def _parse_nonneg_index_key(key: Any, field: str, errs: _ErrorCollector) -> int | None:
    """Strictly parse a mapping index key (non-negative int or ASCII decimal digits; no bool)."""
    if isinstance(key, bool):
        errs.add(field, f"{field} key must be a non-negative integer index, got bool.")
        return None
    if isinstance(key, int):
        if key < 0:
            errs.add(field, f"{field} key must be >= 0.")
            return None
        if _exceeds_int_str_digits_limit(key):
            errs.add(field, f"{field} key exceeds the supported integer decimal digit limit.")
            return None
        return int(key)
    if isinstance(key, str):
        if key.isascii() and key.isdigit():
            try:
                return int(key)
            except ValueError as exc:
                if not _is_int_str_digits_limit_error(exc):
                    raise
                errs.add(field, f"{field} key exceeds the supported integer decimal digit limit.")
                return None
        errs.add(field, f"{field} key must be a non-negative integer index string.")
        return None
    errs.add(field, f"{field} key must be a non-negative integer index, got {type(key).__name__}.")
    return None


def _canonicalize_raw(val: Any) -> Any:
    """Convert raw config mapping (preserving original path strings) to canonical JSON data."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else str(val)
    if isinstance(val, os.PathLike):
        return os.fspath(val)
    if isinstance(val, datetime.date):
        return val.isoformat()
    if isinstance(val, Mapping):
        return {str(k): _canonicalize_raw(v) for k, v in _safe_sorted_items(val)}
    if isinstance(val, (list, tuple)):
        return [_canonicalize_raw(v) for v in val]
    return str(val)


# ---------------------------------------------------------------------------
# Section Validators (error-collecting, no premature defaults in mapping sections)
# ---------------------------------------------------------------------------

def _validate_run_section(
    raw: Mapping[Any, Any],
    errs: _ErrorCollector,
    *,
    operation: Literal["run", "score"],
) -> dict[str, Any]:
    allowed = frozenset(_schema_children("run"))
    keys = _check_section_keys(raw, allowed, "run", errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "root_seed":
            v = _check_int(val, "run.root_seed", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "eval_seed":
            v = _check_int(val, "run.eval_seed", errs, nullable=True)
            if v is not _INVALID:
                out[key] = v
        elif key == "vjp_mode":
            v = _check_str(val, "run.vjp_mode", errs, allowed=_ALLOWED_VJP_MODES)
            if v is not _INVALID:
                out[key] = v
        elif key == "return_aux_embeddings":
            v = _check_bool(val, "run.return_aux_embeddings", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "retain_distograms":
            v = _check_bool(val, "run.retain_distograms", errs)
            if v is not _INVALID:
                if operation == "run" and not v:
                    errs.add(
                        "run.retain_distograms",
                        "Persistent run requires run.retain_distograms=true so final and best always preserve per-state Distograms.",
                    )
                else:
                    out[key] = v
    return out


def _validate_model_section(raw: Mapping[Any, Any], origin_dir: Path, errs: _ErrorCollector) -> dict[str, Any]:
    allowed = frozenset(_schema_children("model"))
    keys = _check_section_keys(raw, allowed, "model", errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "backend":
            v = _check_str(val, "model.backend", errs, allowed=_ALLOWED_MODEL_BACKENDS)
            if v is not _INVALID:
                out[key] = v
        elif key == "weights_path":
            v = _check_path_str(val, "model.weights_path", origin_dir, errs, nullable=True)
            if v is not _INVALID:
                out[key] = v
        elif key == "model_name":
            v = _check_str(val, "model.model_name", errs, nullable=True)
            if v is not _INVALID:
                out[key] = v
        elif key == "num_msa":
            v = _check_int(val, "model.num_msa", errs, min_val=1)
            if v is not _INVALID:
                out[key] = v
        elif key == "msa_sampling":
            v = _check_str(val, "model.msa_sampling", errs, allowed=VALID_MSA_SAMPLING_MODES)
            if v is not _INVALID:
                out[key] = v
        elif key == "remat_pairformer":
            v = _check_bool(val, "model.remat_pairformer", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "remat_recycle":
            v = _check_bool(val, "model.remat_recycle", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "implementation":
            v = _check_str(val, "model.implementation", errs, allowed=VALID_IMPLEMENTATIONS)
            if v is not _INVALID:
                out[key] = v
        elif key == "execution_mode":
            v = _check_str(val, "model.execution_mode", errs, allowed=VALID_EXECUTION_MODES)
            if v is not _INVALID:
                out[key] = v
        elif key == "cuda_grad_precision":
            v = _check_str(
                val,
                "model.cuda_grad_precision",
                errs,
                allowed=VALID_CUDA_GRAD_PRECISIONS,
                nullable=True,
            )
            if v is not _INVALID:
                out[key] = v
        elif key == "compute_backend":
            v = _check_str(val, "model.compute_backend", errs, allowed=VALID_COMPUTE_BACKENDS)
            if v is not _INVALID:
                out[key] = v
    return out


def _validate_precision_section(raw: Mapping[Any, Any], errs: _ErrorCollector) -> dict[str, Any]:
    allowed = frozenset(_schema_children("precision"))
    keys = _check_section_keys(raw, allowed, "precision", errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "tier":
            v = _check_str(val, "precision.tier", errs, allowed=VALID_PRECISION_TIERS)
        elif key in ("param_dtype", "output_dtype", "loss_dtype", "model_compute_dtype"):
            v = _check_str(val, f"precision.{key}", errs, allowed=_ALLOWED_FLOAT_DTYPES)
        elif key == "model_weights_storage_dtype":
            v = _check_str(val, f"precision.{key}", errs, allowed=_ALLOWED_WEIGHT_STORAGE_DTYPES)
        elif key == "matmul_precision":
            v = _check_str(val, f"precision.{key}", errs, allowed=_ALLOWED_MATMUL_PRECISIONS)
        elif key == "flash_attention_implementation":
            v = _check_str(val, f"precision.{key}", errs, allowed=_ALLOWED_FLASH_ATTN_IMPLS)
        elif key == "use_glu_kernel":
            v = _check_bool(val, f"precision.{key}", errs)
        elif key == "index_dtype":
            v = _check_str(val, f"precision.{key}", errs, allowed=frozenset({"int32"}))
        elif key == "mask_dtype":
            v = _check_str(val, f"precision.{key}", errs, allowed=frozenset({"bool"}))
        else:
            v = _INVALID
        if v is not _INVALID:
            out[key] = v
    # Check explicit intra-section incompatibility right away so overrides cannot mask it.
    if "model_compute_dtype" in out and "model_weights_storage_dtype" in out:
        if out["model_compute_dtype"] == "float32" and out["model_weights_storage_dtype"] == "native_mixed_bf16_fp32":
            errs.add(
                "precision",
                "precision.model_compute_dtype='float32' requires precision.model_weights_storage_dtype='float32'.",
            )
        elif out["model_compute_dtype"] == "bfloat16" and out["model_weights_storage_dtype"] == "float64":
            errs.add(
                "precision",
                "Incompatible precision.model_weights_storage_dtype='float64' with model_compute_dtype='bfloat16'.",
            )
    if out.get("tier") in ("balanced", "fast"):
        if "model_compute_dtype" in out and out["model_compute_dtype"] != "bfloat16":
            errs.add(
                "precision",
                f"precision.tier={out['tier']!r} currently requires model_compute_dtype='bfloat16'.",
            )
        if out.get("model_weights_storage_dtype") == "float64":
            errs.add(
                "precision",
                f"Incompatible precision.model_weights_storage_dtype='float64' with precision.tier={out['tier']!r}.",
            )
    return out


def _validate_loss_section(raw: Mapping[Any, Any], prefix: str, errs: _ErrorCollector) -> dict[str, Any]:
    allowed = frozenset(_schema_children("loss"))
    keys = _check_section_keys(raw, allowed, prefix, errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "id":
            v = _check_str(val, f"{prefix}.id", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "version":
            v = _check_str(val, f"{prefix}.version", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "params":
            pmap = _check_mapping(val, f"{prefix}.params", errs)
            if pmap is not None:
                v = _check_json_finite(pmap, f"{prefix}.params", errs)
                if v is not _INVALID:
                    out[key] = v
        elif key == "direction":
            v = _check_str(val, f"{prefix}.direction", errs, allowed=_ALLOWED_DIRECTIONS, nullable=True)
            if v is not _INVALID:
                out[key] = v
        elif key == "comparability_scope":
            v = _check_str(val, f"{prefix}.comparability_scope", errs, nullable=True)
            if v is not _INVALID:
                out[key] = v
    return out


def _validate_eval_section(
    raw: Mapping[Any, Any],
    errs: _ErrorCollector,
    *,
    skip_loss: bool = False,
) -> dict[str, Any]:
    allowed = frozenset(_schema_children("eval"))
    keys = _check_section_keys(raw, allowed, "eval", errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "atomic_feature_mode":
            v = _check_str(val, "eval.atomic_feature_mode", errs, allowed=_ALLOWED_ATOMIC_MODES)
            if v is not _INVALID:
                out[key] = v
        elif key == "recycle_count":
            v = _check_int(val, "eval.recycle_count", errs, min_val=0)
            if v is not _INVALID:
                out[key] = v
        elif key == "rng_policy":
            v = _check_str(val, "eval.rng_policy", errs, allowed=_ALLOWED_EVAL_RNG_POLICIES)
            if v is not _INVALID:
                out[key] = v
        elif key == "loss":
            if skip_loss:
                continue
            if val is None:
                out[key] = None
            else:
                lmap = _check_mapping(val, "eval.loss", errs)
                if lmap is not None:
                    out[key] = _validate_loss_section(lmap, "eval.loss", errs)
    return out


def _validate_builtin_optimizer_params_partial(
    opt_id: str,
    params: Mapping[Any, Any],
    errs: _ErrorCollector,
) -> dict[str, Any]:
    """Validate provided built-in optimizer params without injecting defaults (base/override phase)."""
    if opt_id == "hallucination_lab.sgd":
        allowed = frozenset(_BUILTIN_SGD_DEFAULTS.keys())
        keys = _check_section_keys(params, allowed, "optimizer.params", errs)
        out: dict[str, Any] = {}
        for k in keys:
            v = params[k]
            if k == "learning_rate":
                cv = _check_float(v, "optimizer.params.learning_rate", errs, min_val=0.0)
            elif k == "momentum":
                cv = _check_float(v, "optimizer.params.momentum", errs, min_val=0.0, max_val=1.0, max_exclusive=True)
            elif k == "nesterov":
                cv = _check_bool(v, "optimizer.params.nesterov", errs)
            elif k == "weight_decay":
                cv = _check_float(v, "optimizer.params.weight_decay", errs, min_val=0.0)
            elif k == "norm_seq_grad":
                cv = _check_bool(v, "optimizer.params.norm_seq_grad", errs)
            elif k == "grad_norm_eps":
                cv = _check_float(v, "optimizer.params.grad_norm_eps", errs, min_val=0.0, min_exclusive=True)
            elif k == "norm_seq_grad_scope":
                cv = _check_str(v, "optimizer.params.norm_seq_grad_scope", errs, allowed=_ALLOWED_GRAD_NORM_SCOPES)
            else:
                cv = _INVALID
            if cv is not _INVALID:
                out[k] = cv
        if out.get("nesterov") is True and "momentum" in out and out["momentum"] == 0.0:
            errs.add(
                "optimizer.params.nesterov",
                "SGDOptimizer nesterov=True requires momentum > 0.",
            )
        return out

    if opt_id == "hallucination_lab.adam":
        allowed = frozenset(_BUILTIN_ADAM_DEFAULTS.keys())
        keys = _check_section_keys(params, allowed, "optimizer.params", errs)
        out = {}
        for k in keys:
            v = params[k]
            if k == "learning_rate":
                cv = _check_float(v, "optimizer.params.learning_rate", errs, min_val=0.0)
            elif k == "b1":
                cv = _check_float(v, "optimizer.params.b1", errs, min_val=0.0, max_val=1.0, max_exclusive=True)
            elif k == "b2":
                cv = _check_float(v, "optimizer.params.b2", errs, min_val=0.0, max_val=1.0, max_exclusive=True)
            elif k == "eps":
                cv = _check_float(v, "optimizer.params.eps", errs, min_val=0.0, min_exclusive=True)
            elif k == "weight_decay":
                cv = _check_float(v, "optimizer.params.weight_decay", errs, min_val=0.0)
            elif k == "decoupled_weight_decay":
                cv = _check_bool(v, "optimizer.params.decoupled_weight_decay", errs)
            elif k == "norm_seq_grad":
                cv = _check_bool(v, "optimizer.params.norm_seq_grad", errs)
            elif k == "grad_norm_eps":
                cv = _check_float(v, "optimizer.params.grad_norm_eps", errs, min_val=0.0, min_exclusive=True)
            elif k == "norm_seq_grad_scope":
                cv = _check_str(v, "optimizer.params.norm_seq_grad_scope", errs, allowed=_ALLOWED_GRAD_NORM_SCOPES)
            else:
                cv = _INVALID
            if cv is not _INVALID:
                out[k] = cv
        return out

    checked = _check_json_finite(params, "optimizer.params", errs)
    return {} if checked is _INVALID else dict(checked)


def _validate_optimizer_section(
    raw: Mapping[Any, Any],
    errs: _ErrorCollector,
    *,
    effective_opt_id: str | None = None,
) -> dict[str, Any]:
    allowed = frozenset(_schema_children("optimizer"))
    keys = _check_section_keys(raw, allowed, "optimizer", errs)
    out: dict[str, Any] = {}

    # Determine built-in optimizer identity upfront so raw base params cannot hide errors.
    resolved_opt_id: str | None = effective_opt_id
    if "id" in keys:
        v_id = _check_str(raw["id"], "optimizer.id", errs)
        if v_id is not _INVALID:
            out["id"] = v_id
            resolved_opt_id = v_id
    elif resolved_opt_id is None:
        resolved_opt_id = str(_schema_default("optimizer.id"))

    is_builtin = resolved_opt_id in BUILTIN_OPTIMIZER_IDS

    for key in keys:
        if key == "id":
            continue
        val = raw[key]
        if key == "version":
            v = _check_str(val, "optimizer.version", errs)
            if v is not _INVALID:
                if is_builtin and v != "1.0.0":
                    errs.add(
                        "optimizer.version",
                        f"Built-in optimizer '{resolved_opt_id}' only supports version '1.0.0'.",
                    )
                else:
                    out[key] = v
        elif key == "params":
            pmap = _check_mapping(val, "optimizer.params", errs)
            if pmap is not None:
                if is_builtin and resolved_opt_id is not None:
                    out[key] = _validate_builtin_optimizer_params_partial(resolved_opt_id, pmap, errs)
                else:
                    checked = _check_json_finite(pmap, "optimizer.params", errs)
                    if checked is not _INVALID:
                        out[key] = checked
        elif key == "state_version":
            v = _check_int(val, "optimizer.state_version", errs, min_val=1, nullable=True)
            if v is not _INVALID:
                if is_builtin and v is not None and v != 1:
                    errs.add(
                        "optimizer.state_version",
                        f"Built-in optimizer '{resolved_opt_id}' requires state_version=1.",
                    )
                else:
                    out[key] = v
        elif key == "restore_compatibility":
            v = _check_str(val, "optimizer.restore_compatibility", errs, nullable=True)
            if v is not _INVALID:
                out[key] = v
    return out


@dataclasses.dataclass(frozen=True)
class _CurveFieldBounds:
    min_val: float | None = None
    min_exclusive: bool = False
    max_val: float | None = None
    nullable: bool = False
    scalar_int: bool = False


_PHASE_CURVE_BOUNDS: Final[Mapping[str, _CurveFieldBounds]] = MappingProxyType({
    "alpha": _CurveFieldBounds(min_val=0.0, min_exclusive=True),
    "temperature": _CurveFieldBounds(min_val=0.0, min_exclusive=True),
    "soft_weight": _CurveFieldBounds(min_val=0.0, max_val=1.0),
    "hard_weight": _CurveFieldBounds(min_val=0.0, max_val=1.0),
    "recycle_count": _CurveFieldBounds(min_val=0.0, scalar_int=True),
    "learning_rate": _CurveFieldBounds(min_val=0.0, nullable=True),
    "step_scale": _CurveFieldBounds(min_val=0.0),
})


def _materialize_and_validate_curve(
    curve_map: dict[str, Any],
    field: str,
    errs: _ErrorCollector,
    *,
    sources: dict[str, str] | None,
) -> Any:
    """Materialize schema defaults & dynamic ``end = start`` on a complete/merged curve table."""
    if "start" not in curve_map:
        errs.add(f"{field}.start", f"Curve table {field} requires 'start'.")
        return _INVALID

    start = curve_map["start"]
    if "end" not in curve_map or curve_map["end"] is None:
        curve_map["end"] = start
        if sources is not None:
            sources.setdefault(_append_source_key(field, "end"), "default")
    if "curve" not in curve_map:
        curve_map["curve"] = _schema_default("schedule.curve.curve")
        if sources is not None:
            sources.setdefault(_append_source_key(field, "curve"), "default")
    if "endpoint_convention" not in curve_map:
        curve_map["endpoint_convention"] = _schema_default("schedule.curve.endpoint_convention")
        if sources is not None:
            sources.setdefault(_append_source_key(field, "endpoint_convention"), "default")

    if sources is not None:
        sources.pop(field, None)

    if curve_map["curve"] == "exponential" and (curve_map["start"] <= 0.0 or curve_map["end"] <= 0.0):
        errs.add(field, f"Exponential curve {field} requires positive start and end.")
        return _INVALID

    return {
        "start": curve_map["start"],
        "end": curve_map["end"],
        "curve": curve_map["curve"],
        "endpoint_convention": curve_map["endpoint_convention"],
    }


def _validate_curve_or_scalar(
    val: Any,
    field: str,
    errs: _ErrorCollector,
    *,
    min_val: float | None = None,
    min_exclusive: bool = False,
    max_val: float | None = None,
    nullable: bool = False,
    scalar_int: bool = False,
    partial: bool = False,
    require_start: bool = True,
) -> Any:
    if val is None and nullable:
        return None
    if isinstance(val, Mapping):
        allowed = frozenset(_schema_children("schedule.curve"))
        keys = _check_section_keys(val, allowed, field, errs)
        key_set = set(keys)
        out: dict[str, Any] = {}
        valid = True

        if "start" in key_set:
            start = _check_float(
                val["start"],
                f"{field}.start",
                errs,
                min_val=min_val,
                min_exclusive=min_exclusive,
                max_val=max_val,
            )
            if start is _INVALID:
                valid = False
            else:
                out["start"] = start
        elif require_start:
            errs.add(f"{field}.start", f"Curve table {field} requires 'start'.")
            valid = False

        if "end" in key_set:
            if val["end"] is None:
                out["end"] = None
            else:
                end = _check_float(
                    val["end"],
                    f"{field}.end",
                    errs,
                    min_val=min_val,
                    min_exclusive=min_exclusive,
                    max_val=max_val,
                )
                if end is _INVALID:
                    valid = False
                else:
                    out["end"] = end

        if "curve" in key_set:
            curve = _check_str(val["curve"], f"{field}.curve", errs, allowed=_ALLOWED_CURVE_KINDS)
            if curve is _INVALID:
                valid = False
            else:
                out["curve"] = curve

        if "endpoint_convention" in key_set:
            ep = _check_str(
                val["endpoint_convention"],
                f"{field}.endpoint_convention",
                errs,
                allowed=_ALLOWED_ENDPOINT_CONVENTIONS,
            )
            if ep is _INVALID:
                valid = False
            else:
                out["endpoint_convention"] = ep

        if not valid:
            return _INVALID

        if out.get("curve") == "exponential":
            s_val = out.get("start")
            e_val = out.get("end")
            if (isinstance(s_val, float) and s_val <= 0.0) or (isinstance(e_val, float) and e_val <= 0.0):
                errs.add(field, f"Exponential curve {field} requires positive start and end.")
                return _INVALID

        if partial:
            return out

        return _materialize_and_validate_curve(out, field, errs, sources=None)

    if scalar_int:
        return _check_int(val, field, errs, min_val=0 if min_val is None else int(min_val))
    return _check_float(val, field, errs, min_val=min_val, min_exclusive=min_exclusive, max_val=max_val)


def _validate_phase_spec(
    raw: Mapping[Any, Any],
    prefix: str,
    errs: _ErrorCollector,
    *,
    partial: bool = False,
    is_override: bool = False,
) -> dict[str, Any]:
    """Validate a SchedulePhaseSpec table.

    When ``partial=False`` (elements of ``schedule.phases``), missing optional fields
    receive defaults from ``CONFIG_SCHEMA`` and ``phase_id`` is required.
    When ``partial=True`` (e.g. ``schedule.terminal_spec``), only provided keys
    (including sparse curve sub-tables) are validated so base/override merge preserves
    unoverridden curve fields and accurate provenance before merged default materialization.
    """
    allowed = frozenset(_schema_children("schedule.phases[]"))
    keys = _check_section_keys(raw, allowed, prefix, errs)
    key_set = set(keys)
    out: dict[str, Any] = {}

    if not partial and "phase_id" not in key_set:
        errs.add(f"{prefix}.phase_id", f"{prefix} requires non-empty 'phase_id'.")

    def _present(name: str) -> bool:
        return name in key_set

    def _raw_or_default(name: str) -> Any:
        if name in key_set:
            return raw[name]
        return _schema_default(f"schedule.phases[].{name}")

    for name in sorted(allowed):
        if partial and not _present(name):
            continue
        if name == "phase_id":
            if _present("phase_id"):
                v = _check_str(raw["phase_id"], f"{prefix}.phase_id", errs)
                if v is not _INVALID:
                    out[name] = v
        elif name == "steps":
            v = _check_int(_raw_or_default(name), f"{prefix}.steps", errs, min_val=1)
            if v is not _INVALID:
                out[name] = v
        elif name == "mode":
            v = _check_str(_raw_or_default(name), f"{prefix}.mode", errs, allowed=_ALLOWED_SEQ_REP_MODES)
            if v is not _INVALID:
                out[name] = v
        elif name in _PHASE_CURVE_BOUNDS:
            bounds = _PHASE_CURVE_BOUNDS[name]
            v = _validate_curve_or_scalar(
                _raw_or_default(name),
                f"{prefix}.{name}",
                errs,
                min_val=bounds.min_val,
                min_exclusive=bounds.min_exclusive,
                max_val=bounds.max_val,
                nullable=bounds.nullable,
                scalar_int=bounds.scalar_int,
                partial=partial,
                require_start=not (partial and is_override),
            )
            if v is not _INVALID:
                out[name] = v
        elif name == "atomic_feature_mode":
            v = _check_str(_raw_or_default(name), f"{prefix}.atomic_feature_mode", errs, allowed=_ALLOWED_ATOMIC_MODES)
            if v is not _INVALID:
                out[name] = v
        elif name == "recycle_grad_mode":
            v = _check_str(_raw_or_default(name), f"{prefix}.recycle_grad_mode", errs, allowed=_ALLOWED_RECYCLE_GRAD_MODES)
            if v is not _INVALID:
                out[name] = v
        elif name == "bias_placement":
            v = _check_str(_raw_or_default(name), f"{prefix}.bias_placement", errs, allowed=_ALLOWED_BIAS_PLACEMENTS)
            if v is not _INVALID:
                out[name] = v
        elif name == "discrete_projection_mode":
            v = _check_str(
                _raw_or_default(name),
                f"{prefix}.discrete_projection_mode",
                errs,
                allowed=_ALLOWED_DISCRETE_PROJ_MODES,
            )
            if v is not _INVALID:
                out[name] = v
        elif name == "ste_backend":
            v = _check_str(_raw_or_default(name), f"{prefix}.ste_backend", errs, allowed=_ALLOWED_STE_BACKENDS)
            if v is not _INVALID:
                out[name] = v
        elif name in ("logits_mask_zero", "msa_query_grad", "profile_grad", "temp_lr_scaling"):
            v = _check_bool(_raw_or_default(name), f"{prefix}.{name}", errs)
            if v is not _INVALID:
                out[name] = v
        elif name in ("token_seq_source", "msa_query_source", "profile_source"):
            v = _check_str(_raw_or_default(name), f"{prefix}.{name}", errs, allowed=_ALLOWED_SEQ_CHANNEL_SOURCES)
            if v is not _INVALID:
                out[name] = v
        elif name == "aa_bias":
            v = _check_aa_bias(_raw_or_default(name), f"{prefix}.{name}", errs)
            if v is not _INVALID:
                out[name] = v
        elif name == "allowed_aa_mask":
            v = _check_allowed_aa_mask(_raw_or_default(name), f"{prefix}.{name}", errs)
            if v is not _INVALID:
                out[name] = v
        elif name in ("loss_params", "opt_params"):
            m = _check_mapping(_raw_or_default(name), f"{prefix}.{name}", errs)
            if m is not None:
                v = _check_json_finite(m, f"{prefix}.{name}", errs)
                if v is not _INVALID:
                    out[name] = v

    if not partial:
        _check_phase_mode_consistency(out, prefix, errs, terminal_only=False)
    elif "mode" in out:
        _check_phase_mode_consistency(out, prefix, errs, terminal_only=True, partial_override=is_override)
    return out


def _can_eval_mode_weight(spec: Any, *, partial_override: bool) -> bool:
    if not partial_override or not isinstance(spec, Mapping):
        return True
    # A sparse override curve may inherit curve/start/end from base; only evaluate
    # during config.overrides when the override alone determines terminal_value().
    curve = spec.get("curve")
    if not isinstance(curve, str):
        return False
    if curve == "constant":
        return "start" in spec
    return "start" in spec and "end" in spec


def _check_phase_mode_consistency(
    phase_map: Mapping[str, Any],
    prefix: str,
    errs: _ErrorCollector,
    *,
    terminal_only: bool = False,
    partial_override: bool = False,
) -> None:
    """Validate fixed ``mode`` against scalar or ``ParamCurve`` ``soft_weight``/``hard_weight`` endpoints.

    All 5 ``ParamCurve`` kinds are monotonic on ``u in [0, 1]``, so checking
    executed endpoints (``local_step=0`` and ``steps-1`` for active phases;
    ``terminal=True`` i.e. ``u=1.0`` for ``terminal_spec`` and ``last_phase_end``)
    matches ``SeqRepresentationParams.__post_init__`` in O(1) per phase.
    Checks ``soft_weight`` and ``hard_weight`` independently when present and
    evaluable so single-sided base conflicts are never masked by overrides while
    sparse overrides without complete curve endpoints defer to merged checks.
    """
    mode = phase_map.get("mode")
    if mode not in ("logits", "soft", "hard"):
        return
    has_sw = "soft_weight" in phase_map
    has_hw = "hard_weight" in phase_map
    if not has_sw and not has_hw:
        return

    if terminal_only:
        sample_points: tuple[tuple[int, int, bool], ...] = ((0, 1, True),)
    else:
        raw_steps = phase_map.get("steps")
        if not isinstance(raw_steps, int) or isinstance(raw_steps, bool) or raw_steps < 1:
            return
        if raw_steps == 1:
            sample_points = ((0, 1, False),)
        else:
            sample_points = ((0, raw_steps, False), (raw_steps - 1, raw_steps, False))

    sw_spec = phase_map.get("soft_weight")
    hw_spec = phase_map.get("hard_weight")
    for local_step, phase_steps, is_term in sample_points:
        sw_val: float | None = None
        hw_val: float | None = None
        if has_sw and _can_eval_mode_weight(sw_spec, partial_override=partial_override):
            sw_val, _ = _eval_static_schedule_scalar(sw_spec, local_step, phase_steps, terminal=is_term)
        if has_hw and _can_eval_mode_weight(hw_spec, partial_override=partial_override):
            hw_val, _ = _eval_static_schedule_scalar(hw_spec, local_step, phase_steps, terminal=is_term)

        if mode == "logits":
            if (hw_val is not None and hw_val != 0.0) or (sw_val is not None and sw_val >= 1.0):
                errs.add(f"{prefix}.mode", "mode='logits' requires hard_weight==0 and soft_weight<1.")
                return
        elif mode == "soft":
            if (hw_val is not None and hw_val != 0.0) or (sw_val is not None and sw_val != 1.0):
                errs.add(f"{prefix}.mode", "mode='soft' requires soft_weight==1 and hard_weight==0.")
                return
        elif mode == "hard":
            if hw_val is not None and hw_val <= 0.0:
                errs.add(f"{prefix}.mode", "mode='hard' requires hard_weight>0.")
                return


def _check_last_phase_end_consistency(
    sched_map: Mapping[str, Any],
    errs: _ErrorCollector,
    *,
    raw_phase_count: int | None = None,
) -> None:
    """Validate ``phases[-1]`` at terminal ``u=1.0`` when ``terminal_rule == 'last_phase_end'`` and ``phases`` is non-empty."""
    if sched_map.get("terminal_rule") != "last_phase_end":
        return
    phases = sched_map.get("phases")
    if not isinstance(phases, list) or not phases:
        return
    if raw_phase_count is not None and len(phases) != raw_phase_count:
        return
    last_phase = phases[-1]
    if isinstance(last_phase, Mapping):
        _check_phase_mode_consistency(
            last_phase,
            f"schedule.phases[{len(phases) - 1}]",
            errs,
            terminal_only=True,
        )


def _validate_adaptive_plateau_partial(raw: Mapping[Any, Any], errs: _ErrorCollector) -> dict[str, Any]:
    """Validate provided adaptive_plateau keys without injecting defaults prematurely."""
    allowed = frozenset(_schema_children("schedule.adaptive_plateau"))
    keys = _check_section_keys(raw, allowed, "schedule.adaptive_plateau", errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "enabled":
            v = _check_bool(val, "schedule.adaptive_plateau.enabled", errs)
        elif key == "patience":
            v = _check_int(val, "schedule.adaptive_plateau.patience", errs, min_val=1)
        elif key == "decay_factor":
            v = _check_float(val, "schedule.adaptive_plateau.decay_factor", errs, min_val=0.0, min_exclusive=True, max_val=1.0)
        elif key == "min_lr_multiplier":
            v = _check_float(val, "schedule.adaptive_plateau.min_lr_multiplier", errs, min_val=0.0, min_exclusive=True, max_val=1.0)
        elif key == "min_delta":
            v = _check_float(val, "schedule.adaptive_plateau.min_delta", errs, min_val=0.0)
        else:
            v = _INVALID
        if v is not _INVALID:
            out[key] = v
    return out


def _validate_schedule_section(
    raw: Mapping[Any, Any],
    errs: _ErrorCollector,
    *,
    is_override: bool = False,
    operation: Literal["run", "score"] = "run",
) -> dict[str, Any]:
    raw_kind = raw.get("kind", _schema_default("schedule.kind"))
    kind = _check_str(raw_kind, "schedule.kind", errs, allowed=_ALLOWED_SCHEDULE_KINDS)
    if kind is _INVALID:
        # Still report unknown non-string keys if any, then stop descending into kind-specific keys.
        return {}
    out: dict[str, Any] = {}
    if "kind" in raw:
        out["kind"] = kind

    if kind == "phased":
        allowed = frozenset(_schema_children("schedule"))
        keys = _check_section_keys(raw, allowed, "schedule", errs)
        for key in keys:
            if key == "kind":
                continue
            val = raw[key]
            if key == "terminal_rule":
                v = _check_str(val, "schedule.terminal_rule", errs, allowed=_ALLOWED_TERMINAL_RULES)
                if v is not _INVALID:
                    out[key] = v
            elif key == "phases":
                if not isinstance(val, (list, tuple)):
                    errs.add("schedule.phases", "schedule.phases must be a list of phase tables.")
                else:
                    phases_out: list[dict[str, Any]] = []
                    for i, p in enumerate(val):
                        pm = _check_mapping(p, f"schedule.phases[{i}]", errs)
                        if pm is not None:
                            phases_out.append(_validate_phase_spec(pm, f"schedule.phases[{i}]", errs, partial=False))
                    out[key] = phases_out
            elif key == "terminal_spec":
                if val is None:
                    out[key] = None
                else:
                    tm = _check_mapping(val, "schedule.terminal_spec", errs)
                    if tm is not None:
                        out[key] = _validate_phase_spec(
                            tm,
                            "schedule.terminal_spec",
                            errs,
                            partial=True,
                            is_override=is_override,
                        )
            elif key == "adaptive_plateau":
                if val is None:
                    out[key] = None
                else:
                    am = _check_mapping(val, "schedule.adaptive_plateau", errs)
                    if am is not None:
                        out[key] = _validate_adaptive_plateau_partial(am, errs)
        raw_phases_val = raw.get("phases")
        raw_phase_count = len(raw_phases_val) if isinstance(raw_phases_val, (list, tuple)) else None
        _check_last_phase_end_consistency(out, errs, raw_phase_count=raw_phase_count)
        if operation == "run":
            if (
                out.get("terminal_rule") == "explicit"
                and "terminal_spec" in out
                and out["terminal_spec"] is None
            ):
                errs.add(
                    "schedule.terminal_spec",
                    "schedule.terminal_rule='explicit' requires 'schedule.terminal_spec'.",
                )
            if (
                raw_phase_count == 0
                and "terminal_spec" in out
                and out["terminal_spec"] is None
            ):
                errs.add(
                    "schedule.phases",
                    "Phased schedule requires non-empty 'schedule.phases' or explicit 'schedule.terminal_spec'.",
                )
    elif kind == "constant":
        allowed = frozenset(_schema_children("schedule.constant")) | frozenset({"kind", "adaptive_plateau"})
        keys = _check_section_keys(raw, allowed, "schedule", errs)
        for key in keys:
            if key == "kind":
                continue
            val = raw[key]
            if key == "total_steps":
                v = _check_int(val, "schedule.total_steps", errs, min_val=0)
            elif key == "mode":
                v = _check_str(val, "schedule.mode", errs, allowed=_ALLOWED_CONSTANT_SEQ_REP_MODES)
            elif key in ("alpha", "temperature"):
                v = _check_float(val, f"schedule.{key}", errs, min_val=0.0, min_exclusive=True)
            elif key in ("soft_weight", "hard_weight"):
                v = _check_float(val, f"schedule.{key}", errs, min_val=0.0, max_val=1.0)
            elif key == "atomic_feature_mode":
                v = _check_str(val, "schedule.atomic_feature_mode", errs, allowed=_ALLOWED_ATOMIC_MODES)
            elif key == "recycle_count":
                v = _check_int(val, "schedule.recycle_count", errs, min_val=0)
            elif key == "recycle_grad_mode":
                v = _check_str(val, "schedule.recycle_grad_mode", errs, allowed=_ALLOWED_RECYCLE_GRAD_MODES)
            elif key == "bias_placement":
                v = _check_str(val, "schedule.bias_placement", errs, allowed=_ALLOWED_BIAS_PLACEMENTS)
            elif key == "discrete_projection_mode":
                v = _check_str(val, "schedule.discrete_projection_mode", errs, allowed=_ALLOWED_DISCRETE_PROJ_MODES)
            elif key == "ste_backend":
                v = _check_str(val, "schedule.ste_backend", errs, allowed=_ALLOWED_STE_BACKENDS)
            elif key in ("logits_mask_zero", "msa_query_grad", "profile_grad"):
                v = _check_bool(val, f"schedule.{key}", errs)
            elif key in ("token_seq_source", "msa_query_source", "profile_source"):
                v = _check_str(val, f"schedule.{key}", errs, allowed=_ALLOWED_SEQ_CHANNEL_SOURCES)
            elif key == "aa_bias":
                v = _check_aa_bias(val, f"schedule.{key}", errs)
            elif key == "allowed_aa_mask":
                v = _check_allowed_aa_mask(val, f"schedule.{key}", errs)
            elif key in ("loss_params", "opt_params"):
                m = _check_mapping(val, f"schedule.{key}", errs)
                v = _INVALID if m is None else _check_json_finite(m, f"schedule.{key}", errs)
            elif key == "learning_rate":
                v = _check_float(val, "schedule.learning_rate", errs, min_val=0.0, nullable=True)
            elif key == "phase_id":
                v = _check_str(val, "schedule.phase_id", errs)
            elif key == "adaptive_plateau":
                if val is None:
                    v = None
                else:
                    am = _check_mapping(val, "schedule.adaptive_plateau", errs)
                    v = _INVALID if am is None else _validate_adaptive_plateau_partial(am, errs)
            else:
                v = _INVALID
            if v is not _INVALID:
                out[key] = v
        if "mode" in out:
            _check_phase_mode_consistency(out, "schedule", errs, terminal_only=True)
    else:
        allowed = frozenset(_schema_children(f"schedule.{kind}")) | frozenset({"kind", "adaptive_plateau"})
        keys = _check_section_keys(raw, allowed, "schedule", errs)
        for key in keys:
            if key == "kind":
                continue
            val = raw[key]
            if key.endswith("_iters") or key == "recycle_count":
                v = _check_int(val, f"schedule.{key}", errs, min_val=0)
            elif key in ("alpha", "end_temperature"):
                v = _check_float(val, f"schedule.{key}", errs, min_val=0.0, min_exclusive=True)
            elif key in ("learning_rate", "warmup_lr"):
                v = _check_float(val, f"schedule.{key}", errs, min_val=0.0)
            elif key in ("pssm_hard", "ramp_recycles"):
                v = _check_bool(val, f"schedule.{key}", errs)
            elif key == "atomic_feature_mode":
                v = _check_str(val, "schedule.atomic_feature_mode", errs, allowed=_ALLOWED_ATOMIC_MODES)
            elif key == "recycle_grad_mode":
                v = _check_str(val, "schedule.recycle_grad_mode", errs, allowed=_ALLOWED_RECYCLE_GRAD_MODES)
            elif key == "aa_bias":
                v = _check_aa_bias(val, f"schedule.{key}", errs)
            elif key == "allowed_aa_mask":
                v = _check_allowed_aa_mask(val, f"schedule.{key}", errs)
            elif key == "adaptive_plateau":
                if val is None:
                    v = None
                else:
                    am = _check_mapping(val, "schedule.adaptive_plateau", errs)
                    v = _INVALID if am is None else _validate_adaptive_plateau_partial(am, errs)
            else:
                v = _INVALID
            if v is not _INVALID:
                out[key] = v
    return out


def _validate_template_spec(
    raw: Mapping[Any, Any],
    prefix: str,
    origin_dir: Path,
    errs: _ErrorCollector,
) -> dict[str, Any]:
    allowed = frozenset(_schema_children("problem.states[].chains[].templates[]"))
    keys = _check_section_keys(raw, allowed, prefix, errs)
    key_set = set(keys)
    has_inline = "mmcif" in key_set and raw["mmcif"] is not None
    has_path = "mmcif_path" in key_set and raw["mmcif_path"] is not None
    out: dict[str, Any] = {}
    if has_inline == has_path:
        errs.add(prefix, f"{prefix} requires exactly one of 'mmcif' or 'mmcif_path'.")
        errs.mark_source_path_blocker(f"{prefix}.mmcif_path")
    elif has_inline:
        v = _check_str(raw["mmcif"], f"{prefix}.mmcif", errs)
        if v is not _INVALID:
            out["mmcif"] = v
    else:
        v = _check_path_str(raw["mmcif_path"], f"{prefix}.mmcif_path", origin_dir, errs)
        if v is not _INVALID:
            out["mmcif_path"] = v

    has_map = "query_to_template_map" in key_set and raw["query_to_template_map"] is not None
    has_lists = "query_indices" in key_set or "template_indices" in key_set
    if has_map and has_lists:
        errs.add(prefix, f"{prefix} cannot combine query_to_template_map with query_indices/template_indices.")
    elif not has_map and not has_lists:
        errs.add(prefix, f"{prefix} requires query_to_template_map or (query_indices, template_indices).")
    elif has_map:
        qmap = _check_mapping(raw["query_to_template_map"], f"{prefix}.query_to_template_map", errs)
        if qmap is not None:
            norm_map: dict[str, int] = {}
            seen_qi: set[int] = set()
            for qk, tv in _safe_sorted_items(qmap):
                qk_field = f"{prefix}.query_to_template_map"
                qi_v = _parse_nonneg_index_key(qk, qk_field, errs)
                if qi_v is None:
                    continue
                if qi_v in seen_qi:
                    errs.add(
                        f"{prefix}.query_to_template_map.{qi_v}",
                        f"Duplicate query residue index {qi_v} in template mapping.",
                    )
                    continue
                seen_qi.add(qi_v)
                ti_v = _check_int(tv, f"{prefix}.query_to_template_map.{qi_v}", errs, min_val=0)
                if ti_v is not _INVALID:
                    norm_map[str(qi_v)] = ti_v
            out["query_to_template_map"] = norm_map
    else:
        q_idxs = raw.get("query_indices")
        t_idxs = raw.get("template_indices")
        if not isinstance(q_idxs, (list, tuple)) or not isinstance(t_idxs, (list, tuple)):
            errs.add(prefix, f"{prefix}.query_indices and template_indices must be lists of ints.")
        elif len(q_idxs) != len(t_idxs):
            errs.add(prefix, f"{prefix}.query_indices and template_indices must have equal length.")
        else:
            norm_q: list[int] = []
            norm_t: list[int] = []
            q_ok = True
            for i, x in enumerate(q_idxs):
                vx = _check_int(x, f"{prefix}.query_indices[{i}]", errs, min_val=0)
                if vx is _INVALID:
                    q_ok = False
                else:
                    norm_q.append(vx)
            for i, x in enumerate(t_idxs):
                vx = _check_int(x, f"{prefix}.template_indices[{i}]", errs, min_val=0)
                if vx is not _INVALID:
                    norm_t.append(vx)
            if q_ok and len(set(norm_q)) != len(norm_q):
                errs.add(f"{prefix}.query_indices", "Duplicate query_indices in template.")
            out["query_indices"] = norm_q
            out["template_indices"] = norm_t
    return out


_PROTEIN_CHAIN_KEYS: Final[frozenset[str]] = frozenset({
    "kind", "chain_id", "business_entity_id", "copy_index", "sequence", "length",
    "fixed_residues", "unpaired_msa", "unpaired_msa_path", "paired_msa", "paired_msa_path",
    "homolog_site_mask", "templates", "ptms",
})
_LIGAND_CHAIN_KEYS: Final[frozenset[str]] = frozenset({
    "kind", "chain_id", "business_entity_id", "copy_index",
    "ligand_kind", "ccd_ids", "smiles", "user_ccd_mmcif", "user_ccd_path", "description",
})


def _validate_chain_spec(
    raw: Mapping[Any, Any],
    prefix: str,
    origin_dir: Path,
    errs: _ErrorCollector,
) -> dict[str, Any]:
    if "kind" not in raw:
        errs.add(f"{prefix}.kind", f"{prefix} requires 'kind' in {{'protein', 'ligand'}}.")
        errs.mark_source_path_blocker(prefix)
        return {}
    kind = _check_str(raw["kind"], f"{prefix}.kind", errs, allowed=_ALLOWED_CHAIN_KINDS)
    if kind is _INVALID:
        errs.mark_source_path_blocker(prefix)
        return {}

    if kind == "protein":
        keys = _check_section_keys(raw, _PROTEIN_CHAIN_KEYS, prefix, errs)
        key_set = set(keys)
        if "chain_id" not in key_set:
            errs.add(f"{prefix}.chain_id", f"{prefix} requires non-empty 'chain_id'.")
            chain_id: Any = _INVALID
        else:
            chain_id = _check_str(raw["chain_id"], f"{prefix}.chain_id", errs)

        beid = _check_str(
            raw["business_entity_id"] if "business_entity_id" in key_set else _schema_default("problem.states[].chains[].business_entity_id"),
            f"{prefix}.business_entity_id",
            errs,
            nullable=True,
        )
        copy_idx = _check_int(
            raw["copy_index"] if "copy_index" in key_set else _schema_default("problem.states[].chains[].copy_index"),
            f"{prefix}.copy_index",
            errs,
            min_val=1,
        )
        seq = _check_str(
            raw["sequence"] if "sequence" in key_set else _schema_default("problem.states[].chains[].sequence"),
            f"{prefix}.sequence",
            errs,
            nullable=True,
        )
        length = _check_int(
            raw["length"] if "length" in key_set else _schema_default("problem.states[].chains[].length"),
            f"{prefix}.length",
            errs,
            min_val=1,
            nullable=True,
        )

        eff_seq: str | None = None if seq is _INVALID else seq
        eff_len: int | None = None if length is _INVALID else length

        if seq is not _INVALID and length is not _INVALID:
            if eff_seq is None and eff_len is None:
                errs.add(prefix, f"Protein chain {prefix} requires 'sequence' or 'length'.")
            elif eff_seq is not None:
                if set(eff_seq) - _AA_SET:
                    errs.add(
                        f"{prefix}.sequence",
                        "Unsupported amino acid letter(s) in protein sequence; only the 20 standard amino acids are supported.",
                    )
                if eff_len is not None and eff_len != len(eff_seq):
                    errs.add(f"{prefix}.length", "length disagrees with len(sequence).")
                eff_len = len(eff_seq)

        if "ptms" in key_set and raw["ptms"] is not None:
            ptms_val = raw["ptms"]
            if not isinstance(ptms_val, (list, tuple)):
                errs.add(f"{prefix}.ptms", f"{prefix}.ptms must be an empty list, got {type(ptms_val).__name__}.")
            elif len(ptms_val) > 0:
                errs.add(f"{prefix}.ptms", "PTMs/modifications are unsupported.")

        norm_fixed: dict[str, str] | None = None
        if "fixed_residues" in key_set and raw["fixed_residues"] is not None:
            fmap = _check_mapping(raw["fixed_residues"], f"{prefix}.fixed_residues", errs)
            if fmap is not None:
                norm_fixed = {}
                seen_pos: set[int] = set()
                for k, aa in _safe_sorted_items(fmap):
                    pos = _parse_nonneg_index_key(k, f"{prefix}.fixed_residues", errs)
                    if pos is None:
                        continue
                    if pos in seen_pos:
                        errs.add(
                            f"{prefix}.fixed_residues.{pos}",
                            f"Duplicate residue index {pos} in fixed_residues.",
                        )
                        continue
                    seen_pos.add(pos)
                    if eff_len is not None and pos >= eff_len:
                        errs.add(f"{prefix}.fixed_residues.{pos}", f"{prefix}.fixed_residues.{pos} must be <= {eff_len - 1}.")
                        continue
                    aa_s = _check_str(aa, f"{prefix}.fixed_residues.{pos}", errs, allowed=_AA_SET)
                    if aa_s is _INVALID:
                        continue
                    if eff_seq is not None and pos < len(eff_seq) and eff_seq[pos] != aa_s:
                        errs.add(
                            f"{prefix}.fixed_residues.{pos}",
                            f"fixed_residues entry at position {pos} conflicts with chain sequence.",
                        )
                    else:
                        norm_fixed[str(pos)] = aa_s

        out: dict[str, Any] = {
            "kind": "protein",
            "chain_id": None if chain_id is _INVALID else chain_id,
            "business_entity_id": None if beid is _INVALID else beid,
            "copy_index": 1 if copy_idx is _INVALID else copy_idx,
            "sequence": eff_seq,
            "length": eff_len,
            "ptms": [],
            "fixed_residues": norm_fixed,
        }

        for msa_name in ("unpaired_msa", "paired_msa"):
            path_key = f"{msa_name}_path"
            has_in = msa_name in key_set and raw[msa_name] is not None and raw[msa_name] != ""
            has_p = path_key in key_set and raw[path_key] is not None
            if has_in and has_p:
                errs.add(f"{prefix}.{msa_name}", f"Cannot specify both {msa_name} and {path_key}.")
                errs.mark_source_path_blocker(f"{prefix}.{path_key}")
                out[msa_name] = ""
                out[path_key] = None
            elif has_p:
                pv = _check_path_str(raw[path_key], f"{prefix}.{path_key}", origin_dir, errs)
                out[path_key] = None if pv is _INVALID else pv
                out[msa_name] = ""
            else:
                v = raw.get(msa_name, _schema_default(f"problem.states[].chains[].{msa_name}")) if msa_name in key_set else _schema_default(f"problem.states[].chains[].{msa_name}")
                if v is None:
                    v = ""
                if not isinstance(v, str):
                    errs.add(f"{prefix}.{msa_name}", f"{msa_name} must be str, got {type(v).__name__}.")
                    out[msa_name] = ""
                else:
                    out[msa_name] = v
                out[path_key] = None

        if "homolog_site_mask" in key_set and raw["homolog_site_mask"] is not None:
            mask = raw["homolog_site_mask"]
            if not isinstance(mask, (list, tuple)) or (eff_len is not None and len(mask) != eff_len):
                errs.add(
                    f"{prefix}.homolog_site_mask",
                    "homolog_site_mask must be a list[bool] matching protein chain length.",
                )
                out["homolog_site_mask"] = None
            else:
                mask_out: list[bool] = []
                for i, x in enumerate(mask):
                    bx = _check_bool(x, f"{prefix}.homolog_site_mask[{i}]", errs)
                    if bx is not _INVALID:
                        mask_out.append(bx)
                out["homolog_site_mask"] = mask_out
        else:
            out["homolog_site_mask"] = None

        if "templates" in key_set:
            tpls = raw["templates"]
            if not isinstance(tpls, (list, tuple)):
                errs.add(f"{prefix}.templates", "templates must be a list.")
                errs.mark_source_path_blocker(f"{prefix}.templates")
                out["templates"] = []
            else:
                tpl_out: list[dict[str, Any]] = []
                for i, t in enumerate(tpls):
                    tm = _check_mapping(t, f"{prefix}.templates[{i}]", errs)
                    if tm is not None:
                        tpl_out.append(_validate_template_spec(tm, f"{prefix}.templates[{i}]", origin_dir, errs))
                    else:
                        errs.mark_source_path_blocker(f"{prefix}.templates")
                out["templates"] = tpl_out
        else:
            out["templates"] = _schema_default("problem.states[].chains[].templates")
        return out

    # Ligand chain
    keys = _check_section_keys(raw, _LIGAND_CHAIN_KEYS, prefix, errs)
    key_set = set(keys)
    if "chain_id" not in key_set:
        errs.add(f"{prefix}.chain_id", f"{prefix} requires non-empty 'chain_id'.")
        chain_id = _INVALID
    else:
        chain_id = _check_str(raw["chain_id"], f"{prefix}.chain_id", errs)

    if "ligand_kind" not in key_set:
        errs.add(f"{prefix}.ligand_kind", f"{prefix} requires 'ligand_kind' in {{'ccd', 'smiles', 'user_ccd'}}.")
        lig_kind: Any = _INVALID
    else:
        lig_kind = _check_str(raw["ligand_kind"], f"{prefix}.ligand_kind", errs, allowed=_ALLOWED_LIGAND_KINDS)

    has_uccd_in = "user_ccd_mmcif" in key_set and raw["user_ccd_mmcif"] is not None
    has_uccd_p = "user_ccd_path" in key_set and raw["user_ccd_path"] is not None
    if has_uccd_in and has_uccd_p:
        errs.add(f"{prefix}.user_ccd_mmcif", "Cannot specify both user_ccd_mmcif and user_ccd_path.")
        errs.mark_source_path_blocker(f"{prefix}.user_ccd_path")

    ccd_ids: list[str] = []
    ccd_ok = True
    if "ccd_ids" in key_set:
        ccd_raw = raw["ccd_ids"]
        if not isinstance(ccd_raw, (list, tuple)):
            errs.add(f"{prefix}.ccd_ids", "ccd_ids must be a list of strings.")
            ccd_ok = False
        else:
            for i, c in enumerate(ccd_raw):
                vc = _check_str(c, f"{prefix}.ccd_ids[{i}]", errs)
                if vc is _INVALID:
                    ccd_ok = False
                else:
                    ccd_ids.append(vc)

    smiles = _check_str(
        raw["smiles"] if "smiles" in key_set else _schema_default("problem.states[].chains[].smiles"),
        f"{prefix}.smiles",
        errs,
        nullable=True,
    )
    user_ccd_mmcif = (
        _check_str(raw["user_ccd_mmcif"], f"{prefix}.user_ccd_mmcif", errs, nullable=True)
        if has_uccd_in
        else None
    )
    user_ccd_path = (
        _check_path_str(raw["user_ccd_path"], f"{prefix}.user_ccd_path", origin_dir, errs)
        if has_uccd_p
        else None
    )
    beid = _check_str(
        raw["business_entity_id"] if "business_entity_id" in key_set else _schema_default("problem.states[].chains[].business_entity_id"),
        f"{prefix}.business_entity_id",
        errs,
        nullable=True,
    )
    copy_idx = _check_int(
        raw["copy_index"] if "copy_index" in key_set else _schema_default("problem.states[].chains[].copy_index"),
        f"{prefix}.copy_index",
        errs,
        min_val=1,
    )
    desc = _check_str(
        raw["description"] if "description" in key_set else _schema_default("problem.states[].chains[].description"),
        f"{prefix}.description",
        errs,
        nullable=True,
    )

    if lig_kind is not _INVALID and ccd_ok and smiles is not _INVALID:
        if lig_kind == "ccd" and (not ccd_ids or smiles is not None):
            errs.add(prefix, "CCD ligand requires non-empty ccd_ids and smiles=None.")
        elif lig_kind == "smiles" and (not smiles or ccd_ids):
            errs.add(prefix, "SMILES ligand requires non-empty smiles and empty ccd_ids.")
        elif lig_kind == "user_ccd" and (not ccd_ids or (not has_uccd_in and not has_uccd_p)):
            errs.add(prefix, "user_ccd ligand requires non-empty ccd_ids and user_ccd_mmcif/user_ccd_path.")

    return {
        "kind": "ligand",
        "chain_id": None if chain_id is _INVALID else chain_id,
        "business_entity_id": None if beid is _INVALID else beid,
        "copy_index": 1 if copy_idx is _INVALID else copy_idx,
        "ligand_kind": None if lig_kind is _INVALID else lig_kind,
        "ccd_ids": ccd_ids,
        "smiles": None if smiles is _INVALID else smiles,
        "user_ccd_mmcif": None if user_ccd_mmcif is _INVALID else user_ccd_mmcif,
        "user_ccd_path": None if user_ccd_path is _INVALID else user_ccd_path,
        "description": None if desc is _INVALID else desc,
    }


def _validate_state_spec(
    raw: Mapping[Any, Any],
    prefix: str,
    origin_dir: Path,
    errs: _ErrorCollector,
) -> dict[str, Any]:
    allowed = frozenset(_schema_children("problem.states[]"))
    keys = _check_section_keys(raw, allowed, prefix, errs)
    key_set = set(keys)

    if "state_id" not in key_set:
        errs.add(f"{prefix}.state_id", f"{prefix} requires non-empty 'state_id'.")
        state_id: Any = _INVALID
    else:
        state_id = _check_str(raw["state_id"], f"{prefix}.state_id", errs)

    chains: list[dict[str, Any]] = []
    if "chains" not in key_set or not isinstance(raw["chains"], (list, tuple)) or not raw["chains"]:
        errs.add(f"{prefix}.chains", f"{prefix} requires non-empty 'chains' list.")
        errs.mark_source_path_blocker(f"{prefix}.chains")
    else:
        for i, c in enumerate(raw["chains"]):
            cm = _check_mapping(c, f"{prefix}.chains[{i}]", errs)
            if cm is not None:
                chains.append(_validate_chain_spec(cm, f"{prefix}.chains[{i}]", origin_dir, errs))
            else:
                errs.mark_source_path_blocker(f"{prefix}.chains")

    has_uccd_in = "user_ccd_mmcif" in key_set and raw["user_ccd_mmcif"] is not None
    has_uccd_p = "user_ccd_path" in key_set and raw["user_ccd_path"] is not None
    if has_uccd_in and has_uccd_p:
        errs.add(f"{prefix}.user_ccd_mmcif", "Cannot specify both user_ccd_mmcif and user_ccd_path.")
        errs.mark_source_path_blocker(f"{prefix}.user_ccd_path")

    bindings: list[dict[str, Any]] = []
    if "design_bindings" in key_set:
        bindings_raw = raw["design_bindings"]
        if not isinstance(bindings_raw, (list, tuple)):
            errs.add(f"{prefix}.design_bindings", "design_bindings must be a list.")
        else:
            b_allowed = frozenset(_schema_children("problem.states[].design_bindings[]"))
            for i, b in enumerate(bindings_raw):
                b_prefix = f"{prefix}.design_bindings[{i}]"
                bm = _check_mapping(b, b_prefix, errs)
                if bm is None:
                    continue
                b_keys = set(_check_section_keys(bm, b_allowed, b_prefix, errs))
                missing_req = False
                for req in ("chain_id", "residue_indices", "var_id", "var_indices"):
                    if req not in b_keys:
                        errs.add(f"{b_prefix}.{req}", f"Missing required field '{req}'.")
                        missing_req = True
                if missing_req:
                    continue
                v_idxs = bm["var_indices"]
                r_idxs = bm["residue_indices"]
                nv: list[int] = []
                nr: list[int] = []
                if (
                    not isinstance(v_idxs, (list, tuple))
                    or not isinstance(r_idxs, (list, tuple))
                    or not v_idxs
                    or len(v_idxs) != len(r_idxs)
                ):
                    errs.add(b_prefix, "var_indices and residue_indices must be non-empty equal-length int lists.")
                else:
                    for j, x in enumerate(v_idxs):
                        vx = _check_int(x, f"{b_prefix}.var_indices[{j}]", errs, min_val=0)
                        if vx is not _INVALID:
                            nv.append(vx)
                    r_ok = True
                    for j, x in enumerate(r_idxs):
                        rx = _check_int(x, f"{b_prefix}.residue_indices[{j}]", errs, min_val=0)
                        if rx is _INVALID:
                            r_ok = False
                        else:
                            nr.append(rx)
                    if r_ok and len(set(nr)) != len(nr):
                        errs.add(f"{b_prefix}.residue_indices", "Duplicate residue_indices in binding.")
                vid = _check_str(bm["var_id"], f"{b_prefix}.var_id", errs)
                cid = _check_str(bm["chain_id"], f"{b_prefix}.chain_id", errs)
                bindings.append({
                    "var_id": None if vid is _INVALID else vid,
                    "var_indices": nv,
                    "chain_id": None if cid is _INVALID else cid,
                    "residue_indices": nr,
                })

    bonded: list[list[list[Any]]] = []
    if "bonded_atom_pairs" in key_set:
        bonded_raw = raw["bonded_atom_pairs"]
        if not isinstance(bonded_raw, (list, tuple)):
            errs.add(f"{prefix}.bonded_atom_pairs", "bonded_atom_pairs must be a list.")
        else:
            for i, pair in enumerate(bonded_raw):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    errs.add(f"{prefix}.bonded_atom_pairs[{i}]", "Each bonded_atom_pair must have 2 endpoints.")
                    continue
                norm_pair: list[list[Any]] = []
                pair_ok = True
                for j, ep in enumerate(pair):
                    if not isinstance(ep, (list, tuple)) or len(ep) != 3:
                        errs.add(f"{prefix}.bonded_atom_pairs[{i}][{j}]", "Endpoint must be [chain_id, res_id, atom_name].")
                        pair_ok = False
                        continue
                    cid = _check_str(ep[0], f"{prefix}.bonded_atom_pairs[{i}][{j}][0]", errs)
                    rid = _check_int(ep[1], f"{prefix}.bonded_atom_pairs[{i}][{j}][1]", errs, min_val=1)
                    aname = _check_str(ep[2], f"{prefix}.bonded_atom_pairs[{i}][{j}][2]", errs)
                    if cid is _INVALID or rid is _INVALID or aname is _INVALID:
                        pair_ok = False
                    else:
                        norm_pair.append([cid, rid, aname])
                if pair_ok:
                    bonded.append(norm_pair)

    token_buckets: list[int] | None = None
    if "token_buckets" in key_set and raw["token_buckets"] is not None:
        tb_raw = raw["token_buckets"]
        if not isinstance(tb_raw, (list, tuple)) or not tb_raw:
            errs.add(f"{prefix}.token_buckets", "token_buckets must be a non-empty list of ints or null.")
        else:
            tb_vals: list[int] = []
            tb_ok = True
            for i, b in enumerate(tb_raw):
                vb = _check_int(b, f"{prefix}.token_buckets[{i}]", errs, min_val=1)
                if vb is _INVALID:
                    tb_ok = False
                else:
                    tb_vals.append(vb)
            if tb_ok and any(tb_vals[i] >= tb_vals[i + 1] for i in range(len(tb_vals) - 1)):
                errs.add(f"{prefix}.token_buckets", "token_buckets must be strictly increasing.")
            elif tb_ok:
                token_buckets = tb_vals

    ref_date: str | None = None
    if "ref_max_modified_date" in key_set and raw["ref_max_modified_date"] is not None:
        rd_raw = raw["ref_max_modified_date"]
        if isinstance(rd_raw, datetime.date) and not isinstance(rd_raw, datetime.datetime):
            rd_raw = rd_raw.isoformat()
        rd_s = _check_str(rd_raw, f"{prefix}.ref_max_modified_date", errs)
        if rd_s is not _INVALID:
            try:
                datetime.date.fromisoformat(rd_s)
                ref_date = rd_s
            except ValueError as exc:
                errs.add(
                    f"{prefix}.ref_max_modified_date",
                    "Invalid ISO-8601 date format (expected YYYY-MM-DD).",
                    cause=exc,
                )

    norm_refs: dict[str, dict[str, Any]] = {}
    if "reference_structures" in key_set:
        refs_map = _check_mapping(raw["reference_structures"], f"{prefix}.reference_structures", errs)
        if refs_map is None:
            errs.mark_source_path_blocker(f"{prefix}.reference_structures")
        else:
            ref_allowed = frozenset(_schema_children("problem.states[].reference_structures.<name>"))
            for rname, rval in _safe_sorted_items(refs_map):
                if not isinstance(rname, str) or not rname.strip():
                    errs.add(
                        f"{prefix}.reference_structures",
                        f"{prefix}.reference_structures keys must be non-empty strings, got {type(rname).__name__}.",
                    )
                    errs.mark_source_path_blocker(f"{prefix}.reference_structures")
                    continue
                r_prefix = f"{prefix}.reference_structures.<name>"
                rm = _check_mapping(rval, r_prefix, errs)
                if rm is None:
                    errs.mark_source_path_blocker(f"{r_prefix}.coordinates_path")
                    continue
                r_keys = set(_check_section_keys(rm, ref_allowed, r_prefix, errs))
                has_c_in = "coordinates" in r_keys and rm["coordinates"] is not None
                has_c_p = "coordinates_path" in r_keys and rm["coordinates_path"] is not None
                if has_c_in == has_c_p:
                    errs.add(r_prefix, "Reference structure requires exactly one of 'coordinates' or 'coordinates_path'.")
                    errs.mark_source_path_blocker(f"{r_prefix}.coordinates_path")

                meta_raw = rm["metadata"] if "metadata" in r_keys else _schema_default("problem.states[].reference_structures.<name>.metadata")
                meta_map = _check_mapping(meta_raw, f"{r_prefix}.metadata", errs)
                meta_val = {} if meta_map is None else _check_json_finite(meta_map, f"{r_prefix}.metadata", errs)

                tok_val: list[int] | None = None
                if "token_indices" in r_keys and rm["token_indices"] is not None:
                    ti_raw = rm["token_indices"]
                    if not isinstance(ti_raw, (list, tuple)):
                        errs.add(f"{r_prefix}.token_indices", "token_indices must be a list of ints or null.")
                    else:
                        tok_list: list[int] = []
                        for i, x in enumerate(ti_raw):
                            vx = _check_int(x, f"{r_prefix}.token_indices[{i}]", errs, min_val=0)
                            if vx is not _INVALID:
                                tok_list.append(vx)
                        tok_val = tok_list

                entry: dict[str, Any] = {
                    "metadata": {} if meta_val is _INVALID else meta_val,
                    "token_indices": tok_val,
                    "coordinates": None,
                    "coordinates_path": None,
                    "atom_mask": None,
                }
                r_sort_base = _append_source_key(f"{prefix}.reference_structures", rname)
                if has_c_in:
                    cv, c_shape = _check_reference_coordinates(
                        rm["coordinates"],
                        f"{r_prefix}.coordinates",
                        errs,
                        sort_prefix=f"{r_sort_base}.coordinates",
                    )
                    entry["coordinates"] = None if cv is _INVALID else cv
                    if "atom_mask" not in r_keys or rm["atom_mask"] is None:
                        errs.add(
                            f"{r_prefix}.atom_mask",
                            "Inline reference coordinates require atom_mask.",
                            sort_key=f"{r_sort_base}.atom_mask",
                        )
                    else:
                        am, _ = _check_reference_atom_mask(
                            rm["atom_mask"],
                            f"{r_prefix}.atom_mask",
                            errs,
                            expected_shape=None if c_shape is None else c_shape[:-1],
                            sort_prefix=f"{r_sort_base}.atom_mask",
                        )
                        entry["atom_mask"] = None if am is _INVALID else am
                elif has_c_p:
                    cp = _check_path_str(
                        rm["coordinates_path"],
                        f"{r_prefix}.coordinates_path",
                        origin_dir,
                        errs,
                        sort_key=f"{r_sort_base}.coordinates_path",
                    )
                    entry["coordinates_path"] = None if cp is _INVALID else cp
                    if "atom_mask" in r_keys and rm["atom_mask"] is not None:
                        am, _ = _check_reference_atom_mask(
                            rm["atom_mask"],
                            f"{r_prefix}.atom_mask",
                            errs,
                            expected_shape=None,
                            sort_prefix=f"{r_sort_base}.atom_mask",
                        )
                        entry["atom_mask"] = None if am is _INVALID else am
                norm_refs[rname] = entry

    def _sval(name: str) -> Any:
        return raw[name] if name in key_set else _schema_default(f"problem.states[].{name}")

    uccd_mmcif = (
        _check_str(raw["user_ccd_mmcif"], f"{prefix}.user_ccd_mmcif", errs, nullable=True)
        if has_uccd_in
        else None
    )
    uccd_path = (
        _check_path_str(raw["user_ccd_path"], f"{prefix}.user_ccd_path", origin_dir, errs)
        if has_uccd_p
        else None
    )
    need_pairing_raw = _sval("need_msa_pairing")
    need_pairing = None if need_pairing_raw is None else _check_bool(need_pairing_raw, f"{prefix}.need_msa_pairing", errs)
    resolve_ov = _check_bool(_sval("resolve_msa_overlaps"), f"{prefix}.resolve_msa_overlaps", errs)
    max_tpl = _check_int(_sval("max_templates"), f"{prefix}.max_templates", errs, min_val=0)
    msa_crop = _check_int(_sval("msa_crop_size"), f"{prefix}.msa_crop_size", errs, min_val=1)
    max_paired = _check_int(_sval("max_paired_sequence_per_species"), f"{prefix}.max_paired_sequence_per_species", errs, min_val=1)
    feat_seed = _check_int(_sval("feature_seed"), f"{prefix}.feature_seed", errs, min_val=0, max_val=2**32 - 1, nullable=True)
    conf_iter = _check_int(_sval("conformer_max_iterations"), f"{prefix}.conformer_max_iterations", errs, min_val=1, nullable=True)
    drop_leaving = _check_bool(_sval("drop_ligand_leaving_atoms"), f"{prefix}.drop_ligand_leaving_atoms", errs)
    fix_glycans = _check_bool(_sval("fix_standalone_glycans"), f"{prefix}.fix_standalone_glycans", errs)

    return {
        "state_id": None if state_id is _INVALID else state_id,
        "chains": chains,
        "design_bindings": bindings,
        "bonded_atom_pairs": bonded,
        "user_ccd_mmcif": None if uccd_mmcif is _INVALID else uccd_mmcif,
        "user_ccd_path": None if uccd_path is _INVALID else uccd_path,
        "reference_structures": norm_refs,
        "need_msa_pairing": None if need_pairing is _INVALID else need_pairing,
        "resolve_msa_overlaps": True if resolve_ov is _INVALID else resolve_ov,
        "max_templates": 4 if max_tpl is _INVALID else max_tpl,
        "msa_crop_size": 16384 if msa_crop is _INVALID else msa_crop,
        "max_paired_sequence_per_species": 600 if max_paired is _INVALID else max_paired,
        "token_buckets": token_buckets,
        "feature_seed": None if feat_seed is _INVALID else feat_seed,
        "conformer_max_iterations": None if conf_iter is _INVALID else conf_iter,
        "ref_max_modified_date": ref_date,
        "drop_ligand_leaving_atoms": True if drop_leaving is _INVALID else drop_leaving,
        "fix_standalone_glycans": False if fix_glycans is _INVALID else fix_glycans,
    }


def _validate_problem_section(raw: Mapping[Any, Any], origin_dir: Path, errs: _ErrorCollector) -> dict[str, Any]:
    allowed = frozenset(_schema_children("problem"))
    keys = _check_section_keys(raw, allowed, "problem", errs)
    out: dict[str, Any] = {}
    for key in keys:
        val = raw[key]
        if key == "aa_alphabet":
            if (
                not isinstance(val, (list, tuple))
                or len(val) != 20
                or not all(isinstance(ch, str) for ch in val)
                or set(val) != _AA_SET
            ):
                errs.add(
                    "problem.aa_alphabet",
                    "problem.aa_alphabet must be a 20-letter bijection of the standard amino acids.",
                )
            else:
                out[key] = list(val)
        elif key == "init_mode":
            v = _check_str(val, "problem.init_mode", errs, allowed=_ALLOWED_INIT_MODES)
            if v is not _INVALID:
                out[key] = v
        elif key == "init_std":
            v = _check_float(val, "problem.init_std", errs, min_val=0.0)
            if v is not _INVALID:
                out[key] = v
        elif key == "init_sequence_logit":
            v = _check_float(val, "problem.init_sequence_logit", errs)
            if v is not _INVALID:
                out[key] = v
        elif key == "init_sequences":
            if val is None:
                out[key] = None
            else:
                sm = _check_mapping(val, "problem.init_sequences", errs)
                if sm is not None:
                    norm_s: dict[str, str] = {}
                    for vid, raw_seq in _safe_sorted_items(sm):
                        if not isinstance(vid, str) or not vid.strip():
                            errs.add(
                                "problem.init_sequences",
                                f"problem.init_sequences keys must be non-empty strings, got {type(vid).__name__}.",
                            )
                            continue
                        if not isinstance(raw_seq, str) or not raw_seq.strip():
                            errs.add(
                                "problem.init_sequences",
                                f"problem.init_sequences values must be non-empty strings, got {type(raw_seq).__name__}.",
                                sort_key=f"problem.init_sequences.{vid}",
                            )
                            continue
                        seq = raw_seq
                        if set(seq) - _AA_SET:
                            errs.add(
                                "problem.init_sequences",
                                "Sequence contains unsupported amino acid letter(s); only the 20 standard amino acids are supported.",
                                sort_key=f"problem.init_sequences.{vid}",
                            )
                        else:
                            norm_s[vid] = seq
                    out[key] = norm_s
        elif key == "init_vars":
            if val is None:
                out[key] = None
            else:
                v = _check_init_vars_mapping(val, "problem.init_vars", errs)
                if v is not _INVALID:
                    out[key] = v
        elif key == "init_vars_path":
            v = _check_path_str(val, "problem.init_vars_path", origin_dir, errs, nullable=True)
            if v is not _INVALID:
                out[key] = v
        elif key == "design_vars":
            dm = _check_mapping(val, "problem.design_vars", errs)
            if dm is not None:
                norm_dv: dict[str, int] = {}
                for vid, vlen in _safe_sorted_items(dm):
                    if not isinstance(vid, str) or not vid.strip():
                        errs.add(
                            "problem.design_vars",
                            f"problem.design_vars keys must be non-empty strings, got {type(vid).__name__}.",
                        )
                        continue
                    if not _is_int(vlen) or vlen < 1:
                        errs.add(
                            "problem.design_vars",
                            f"problem.design_vars values must be int >= 1 (got {type(vlen).__name__}).",
                            sort_key=f"problem.design_vars.{vid}",
                        )
                        iv = _INVALID
                    elif _exceeds_int_str_digits_limit(vlen):
                        errs.add(
                            "problem.design_vars",
                            "problem.design_vars values exceed the supported integer decimal digit limit.",
                            sort_key=f"problem.design_vars.{vid}",
                        )
                        iv = _INVALID
                    else:
                        iv = int(vlen)
                    if iv is not _INVALID:
                        norm_dv[vid] = iv
                out[key] = norm_dv
        elif key == "states":
            if not isinstance(val, (list, tuple)) or not val:
                errs.add("problem.states", "problem.states must be a non-empty list of state tables.")
                errs.mark_source_path_blocker("problem.states")
            else:
                states_out: list[dict[str, Any]] = []
                for i, s in enumerate(val):
                    sm = _check_mapping(s, f"problem.states[{i}]", errs)
                    if sm is not None:
                        states_out.append(_validate_state_spec(sm, f"problem.states[{i}]", origin_dir, errs))
                    else:
                        errs.mark_source_path_blocker("problem.states")
                out[key] = states_out
    if out.get("init_vars") is not None and out.get("init_vars_path") is not None:
        errs.add("problem.init_vars", "Cannot specify both problem.init_vars and problem.init_vars_path.")
        errs.mark_source_path_blocker("problem.init_vars_path")
    return out


def _validate_document_sections(
    mapping: Mapping[Any, Any],
    origin_dir: Path,
    errs: _ErrorCollector,
    *,
    operation: Literal["run", "score"],
    effective_opt_id: str | None = None,
    skip_sections: frozenset[str] = frozenset(),
    skip_eval_loss: bool = False,
    is_override: bool = False,
) -> dict[str, Any]:
    keys = _check_section_keys(mapping, _TOP_LEVEL_SECTIONS, "", errs)
    out: dict[str, Any] = {}
    for sec in keys:
        if sec in skip_sections:
            continue
        val = mapping[sec]
        if sec == "version":
            out["version"] = val
        elif sec == "run":
            m = _check_mapping(val, "run", errs)
            if m is not None:
                out["run"] = _validate_run_section(m, errs, operation=operation)
        elif sec == "model":
            m = _check_mapping(val, "model", errs)
            if m is not None:
                out["model"] = _validate_model_section(m, origin_dir, errs)
            else:
                errs.mark_source_path_blocker("model.weights_path")
        elif sec == "precision":
            m = _check_mapping(val, "precision", errs)
            if m is not None:
                out["precision"] = _validate_precision_section(m, errs)
        elif sec == "eval":
            m = _check_mapping(val, "eval", errs)
            if m is not None:
                out["eval"] = _validate_eval_section(m, errs, skip_loss=skip_eval_loss)
        elif sec == "problem":
            m = _check_mapping(val, "problem", errs)
            if m is not None:
                out["problem"] = _validate_problem_section(m, origin_dir, errs)
            else:
                errs.mark_source_path_blocker("problem")
        elif sec == "schedule":
            m = _check_mapping(val, "schedule", errs)
            if m is not None:
                out["schedule"] = _validate_schedule_section(
                    m,
                    errs,
                    is_override=is_override,
                    operation=operation,
                )
        elif sec == "loss":
            m = _check_mapping(val, "loss", errs)
            if m is not None:
                out["loss"] = _validate_loss_section(m, "loss", errs)
        elif sec == "optimizer":
            m = _check_mapping(val, "optimizer", errs)
            if m is not None:
                out["optimizer"] = _validate_optimizer_section(m, errs, effective_opt_id=effective_opt_id)
    return out


def _check_immutable_overrides(
    overrides: Mapping[Any, Any],
    errs: _ErrorCollector,
) -> tuple[frozenset[str], bool]:
    """Record all immutable leaf & parent-replacement/clearing override violations in ``errs``.

    Returns ``(skip_top_sections, skip_eval_loss)`` so section validators do not emit
    duplicate errors on already-flagged non-mapping parent overrides.
    """
    skip_top: set[str] = set()
    skip_eval_loss = False

    def _walk(node: Mapping[Any, Any], prefix: str) -> None:
        nonlocal skip_eval_loss
        for k, v in _safe_sorted_items(node):
            if not isinstance(k, str) or not k:
                continue
            path = _append_source_key(prefix, k)
            if path in IMMUTABLE_OVERRIDE_PATHS:
                errs.add(
                    path,
                    f"Field '{path}' is a version or identity field and cannot be changed via overrides.",
                )
                continue
            if path in _IMMUTABLE_PARENT_PATHS and not isinstance(v, Mapping):
                errs.add(
                    path,
                    f"Field '{path}' contains version or identity fields and cannot be cleared or replaced via overrides.",
                )
                if path == "model":
                    errs.mark_source_path_blocker("model.weights_path")
                elif path == "problem":
                    errs.mark_source_path_blocker("problem")
                if not prefix:
                    skip_top.add(k)
                elif path == "eval.loss":
                    skip_eval_loss = True
                continue
            if isinstance(v, Mapping):
                _walk(v, path)

    _walk(overrides, "")
    return frozenset(skip_top), skip_eval_loss


def _deep_merge_with_sources(
    defaults: Mapping[str, Any],
    base: Mapping[str, Any],
    overrides: Mapping[str, Any],
    *,
    prefix: str = "",
    sources: dict[str, str],
) -> dict[str, Any]:
    """Merge dicts with strict overrides > base > defaults precedence and per-field provenance."""
    all_keys = sorted(set(defaults.keys()) | set(base.keys()) | set(overrides.keys()))
    merged: dict[str, Any] = {}
    for k in all_keys:
        path = _append_source_key(prefix, k)
        in_ov = k in overrides
        in_base = k in base
        in_def = k in defaults
        ov_v = overrides.get(k)
        base_v = base.get(k)
        def_v = defaults.get(k)

        if (
            isinstance(ov_v, Mapping)
            or (not in_ov and isinstance(base_v, Mapping))
            or (not in_ov and not in_base and isinstance(def_v, Mapping))
        ):
            if (in_ov and ov_v is None) or (not in_ov and in_base and base_v is None):
                merged[k] = None
                sources[path] = "override" if in_ov else "config"
            else:
                child = _deep_merge_with_sources(
                    def_v if isinstance(def_v, Mapping) else {},
                    base_v if isinstance(base_v, Mapping) else {},
                    ov_v if isinstance(ov_v, Mapping) else {},
                    prefix=path,
                    sources=sources,
                )
                merged[k] = child
                if not child:
                    if in_ov:
                        sources[path] = "override"
                    elif in_base:
                        sources[path] = "config"
                    elif in_def:
                        sources[path] = "default"
        elif in_ov:
            merged[k] = thaw_json_value(ov_v)
            sources[path] = "override"
        elif in_base:
            merged[k] = thaw_json_value(base_v)
            sources[path] = "config"
        elif in_def:
            merged[k] = thaw_json_value(def_v)
            sources[path] = "default"
    return merged


def _clear_mutually_exclusive_field(
    parent_map: dict[str, Any],
    key: str,
    full_path: str,
    sources: dict[str, str],
) -> None:
    """Clear a mutually-exclusive sibling field due to an override, pruning ghost descendants.

    Marks ``sources[full_path] = "override"`` ONLY when clearing an actually active
    (non-None) sibling or pruning existing ghost descendants; preserves existing
    ``"default"`` / ``"config"`` provenance when the sibling was already ``None``.
    """
    ghost_keys = _prune_source_descendants(sources, full_path)
    was_active = parent_map.get(key) is not None or bool(ghost_keys)
    parent_map[key] = None
    if was_active:
        sources[full_path] = "override"


def _record_curve_or_leaf_sources(
    raw_val: Any,
    eff_val: Any,
    path: str,
    src_tag: str,
    sources: dict[str, str],
) -> None:
    if isinstance(eff_val, Mapping) and isinstance(raw_val, Mapping):
        if not eff_val:
            sources[path] = src_tag
            return
        for k in sorted(eff_val.keys()):
            child_path = _append_source_key(path, k)
            if k in raw_val:
                _record_curve_or_leaf_sources(raw_val[k], eff_val[k], child_path, src_tag, sources)
            else:
                sources[child_path] = "default"
    else:
        sources[path] = src_tag


def _record_phase_nested_sources(
    raw_phase: Mapping[Any, Any],
    eff_phase: Mapping[str, Any],
    prefix: str,
    src_tag: str,
    sources: dict[str, str],
) -> None:
    for k in sorted(eff_phase.keys()):
        child_path = _append_source_key(prefix, k)
        if k in raw_phase:
            _record_curve_or_leaf_sources(raw_phase[k], eff_phase[k], child_path, src_tag, sources)
        else:
            sources[child_path] = "default"


def _record_states_nested_sources(
    raw_states: Sequence[Mapping[Any, Any]],
    eff_states: Sequence[Mapping[str, Any]],
    src_tag: str,
    sources: dict[str, str],
) -> None:
    for i, (raw_s, eff_s) in enumerate(zip(raw_states, eff_states)):
        sp = _append_source_index("problem.states", i)
        for k in sorted(eff_s.keys()):
            sk_path = _append_source_key(sp, k)
            if k == "chains":
                sources[sk_path] = src_tag if "chains" in raw_s else "default"
                raw_chains = raw_s.get("chains", [])
                for j, (raw_c, eff_c) in enumerate(zip(raw_chains, eff_s["chains"])):
                    cp = _append_source_index(sk_path, j)
                    for ck in sorted(eff_c.keys()):
                        ck_path = _append_source_key(cp, ck)
                        if ck == "templates":
                            sources[ck_path] = src_tag if "templates" in raw_c else "default"
                            raw_tpls = raw_c.get("templates", [])
                            for t_idx, (raw_t, eff_t) in enumerate(zip(raw_tpls, eff_c["templates"])):
                                tp = _append_source_index(ck_path, t_idx)
                                for tk in sorted(eff_t.keys()):
                                    sources[_append_source_key(tp, tk)] = src_tag if tk in raw_t else "default"
                        else:
                            sources[ck_path] = src_tag if ck in raw_c else "default"
            elif k == "design_bindings":
                sources[sk_path] = src_tag if "design_bindings" in raw_s else "default"
                raw_bs = raw_s.get("design_bindings", [])
                for b_idx, (raw_b, eff_b) in enumerate(zip(raw_bs, eff_s["design_bindings"])):
                    bp = _append_source_index(sk_path, b_idx)
                    for bk in sorted(eff_b.keys()):
                        sources[_append_source_key(bp, bk)] = src_tag if bk in raw_b else "default"
            elif k == "reference_structures":
                sources[sk_path] = src_tag if "reference_structures" in raw_s else "default"
                raw_refs = raw_s.get("reference_structures", {})
                for rname, eff_r in sorted(eff_s["reference_structures"].items()):
                    raw_r = raw_refs.get(rname, {}) if isinstance(raw_refs, Mapping) else {}
                    rp = _append_source_key(sk_path, rname)
                    for rk in sorted(eff_r.keys()):
                        rk_path = _append_source_key(rp, rk)
                        if rk in raw_r:
                            _record_curve_or_leaf_sources(raw_r[rk], eff_r[rk], rk_path, src_tag, sources)
                        else:
                            sources[rk_path] = "default"
            else:
                sources[sk_path] = src_tag if k in raw_s else "default"


def _default_config_tree() -> dict[str, Any]:
    """Build the default configuration tree directly from CONFIG_SCHEMA (single source of truth)."""
    return {
        "version": SCHEMA_VERSION,
        "run": _schema_defaults_map("run"),
        "model": _schema_defaults_map("model"),
        "precision": _schema_defaults_map("precision"),
        "eval": _schema_defaults_map("eval"),
        "problem": _schema_defaults_map("problem"),
        "optimizer": _schema_defaults_map("optimizer"),
    }


# ---------------------------------------------------------------------------
# Request Version Validation & Built-in Optimizer Precision Guard (CONFIG)
# ---------------------------------------------------------------------------

def validate_request_version(
    request_version: Any,
    *,
    field: str = "version",
    phase: str = "config.version",
) -> None:
    """Validate ``Request.version == SCHEMA_VERSION`` at Stage 3 ``config.version``.

    Shared by ``resolve_config(..., request_version=...)`` (strictly after config
    ``READ -> decode -> syntax``) and non-config API entrypoints after Stage 2 ``READ``.
    """
    if (
        isinstance(request_version, bool)
        or not isinstance(request_version, int)
        or request_version != SCHEMA_VERSION
    ):
        raise _config_error(
            field,
            f"Unsupported Request version; only version {SCHEMA_VERSION} is supported.",
            phase=phase,
        )


# Empirically verified exact IEEE-754 float32 RNE thresholds for bfloat16 conversion
# (matches jax.numpy.asarray(..., jnp.bfloat16) and ml_dtypes.bfloat16 to 1 float64 ULP):
#   - 1.0 - 2^-9     (0x3F7F8000): midpoint between max bf16 < 1 (0x3F7F) and 1.0 (0x3F80, even)
#   - 2^-134         (0x00008000): midpoint between 0.0 (0x0000, even) and min bf16 subnormal (0x0001)
#   - (2-2^-8)*2^127 (0x7F7F8000): midpoint between max finite bf16 (0x7F7F) and +inf (0x7F80, even)
_BF16_ROUNDS_TO_ONE_F32: Final[float] = 1.0 - 2.0**-9
_BF16_UNDERFLOWS_TO_ZERO_F32: Final[float] = 2.0**-134
_BF16_OVERFLOWS_TO_INF_F32: Final[float] = (2.0 - 2.0**-8) * (2.0**127)


def _cast_to_f32_or_inf(value: float) -> float:
    """Convert Python float64 to IEEE-754 binary32, returning signed inf on OverflowError."""
    fx = _safe_to_finite_float(value)
    if fx is None:
        if isinstance(value, int) and not isinstance(value, bool):
            return math.inf if value >= 0 else -math.inf
        return float(value) if isinstance(value, float) else math.nan
    try:
        return struct.unpack(">f", struct.pack(">f", fx))[0]
    except OverflowError:
        return math.copysign(math.inf, fx)


def _converts_nonfinite_in_param_dtype(value: float, param_dtype: str) -> bool:
    """Return True iff ``value`` becomes NaN or +-Inf when cast to ``param_dtype``."""
    fx = _safe_to_finite_float(value)
    if fx is None:
        return True
    if param_dtype == "float64":
        return False
    x_f32 = _cast_to_f32_or_inf(fx)
    if not math.isfinite(x_f32):
        return True
    if param_dtype == "bfloat16":
        return abs(x_f32) >= _BF16_OVERFLOWS_TO_INF_F32
    return False


def _rounds_to_one_in_param_dtype(value: float, param_dtype: str) -> bool:
    """Return True iff non-negative ``value`` casts to >= 1.0 (or non-finite) in ``param_dtype``."""
    if _converts_nonfinite_in_param_dtype(value, param_dtype):
        return True
    fx = _safe_to_finite_float(value)
    if fx is None:
        return True
    if param_dtype == "float64":
        return fx >= 1.0
    x_f32 = _cast_to_f32_or_inf(fx)
    if param_dtype == "float32":
        return x_f32 >= 1.0
    if param_dtype == "bfloat16":
        return x_f32 >= _BF16_ROUNDS_TO_ONE_F32
    return False


def _underflows_to_zero_in_param_dtype(value: float, param_dtype: str) -> bool:
    """Return True iff finite non-negative ``value`` casts to <= 0.0 in ``param_dtype``."""
    fx = _safe_to_finite_float(value)
    if fx is None:
        return False
    if param_dtype == "float64":
        return fx <= 0.0
    x_f32 = _cast_to_f32_or_inf(fx)
    if param_dtype == "float32":
        return x_f32 <= 0.0
    if param_dtype == "bfloat16":
        return x_f32 <= _BF16_UNDERFLOWS_TO_ZERO_F32
    return False


def _eval_static_schedule_scalar(
    spec: Any,
    local_step: int,
    phase_steps: int,
    *,
    terminal: bool = False,
) -> tuple[float | None, bool]:
    """Evaluate a validated static scalar or ``ParamCurve`` mapping at ``(local_step, phase_steps)`` or terminal ``u=1``.

    Returns ``(value, is_numeric_or_curve)``. Matches ``core/schedule.py:ParamCurve.evaluate``
    and ``ParamCurve.terminal_value`` exactly for pure stdlib static preflight
    (no JAX/NumPy, O(1) per sampled step).
    """
    if isinstance(spec, bool):
        return None, False
    if isinstance(spec, (int, float)):
        return _safe_to_finite_float(spec), True
    if isinstance(spec, Mapping) and "start" in spec:
        s = _safe_to_finite_float(spec.get("start"))
        raw_end = spec.get("end")
        e = s if raw_end is None else _safe_to_finite_float(raw_end)
        if s is None or e is None:
            return None, True
        if terminal:
            u = 1.0
        else:
            if phase_steps <= 0:
                return None, True
            conv = spec.get("endpoint_convention", "zero_to_one")
            if conv == "zero_to_one":
                u = 0.0 if phase_steps == 1 else local_step / (phase_steps - 1)
            elif conv == "colabdesign_1based":
                u = (local_step + 1) / phase_steps
            elif conv == "switchcraft_0based":
                u = local_step / phase_steps
            else:
                return None, True
        curve = spec.get("curve", "linear")
        try:
            if curve == "constant" or s == e:
                val = s
            elif curve == "linear":
                val = s + (e - s) * u
            elif curve == "quadratic_decay":
                val = e + (s - e) * ((1.0 - u) ** 2)
            elif curve == "cosine":
                val = e + 0.5 * (s - e) * (1.0 + math.cos(math.pi * u))
            elif curve == "exponential":
                if s <= 0.0 or e <= 0.0:
                    return None, True
                val = s * ((e / s) ** u)
            else:
                return None, True
        except (OverflowError, ZeroDivisionError, ValueError):
            return None, True
        return (val if math.isfinite(val) else None), True
    return None, False


def _collect_active_effective_lr_errors(
    effective_cfg: Mapping[str, Any],
    *,
    base_lr: float | None,
    param_dtype: str,
    errs: _ErrorCollector,
) -> None:
    """Sound O(num_phases) static preflight for active ``eff_lr = raw_lr * raw_scale`` in ``param_dtype``.

    Follows exact ``core/schedule.py:SchedulePhaseSpec.evaluate_state`` and
    ``core/optimizer.py:_resolve_effective_lr`` precedence:
      - ``raw_lr``: ``opt_params['learning_rate']`` > phase/schedule ``learning_rate`` > ``optimizer.params.learning_rate``
      - ``raw_scale``: ``opt_params['lr_scale']`` > ``step_scale * ((1 - soft_weight) + soft_weight * temperature)`` (when ``temp_lr_scaling``) else ``step_scale``
      - Only final Python-float product ``eff_lr = raw_lr * raw_scale`` is cast to ``param_dtype``.
      - Evaluates at most 3 provable executed integer steps ``{0, steps // 2, steps - 1}`` per active phase.
      - Never falsely rejects inactive overridden ``base_lr``, zero-step schedules, compensating factors
        (e.g. ``1e100 * 1e-100 == 1.0``), or correlated compensating curves.
      - Under ``adaptive_plateau``, step ``global_step == 0`` uses ``lr_mult == 1.0``; steps ``>= 1``
        only reject if ``eff_lr * min_lr_multiplier`` still overflows in ``param_dtype``.
    """
    sched_cfg = effective_cfg.get("schedule")
    recorded_fields: set[str] = set()

    def _record_once(field_name: str, message: str) -> None:
        if field_name not in recorded_fields:
            recorded_fields.add(field_name)
            errs.add(field_name, message)

    # Standalone caller without [schedule]: base optimizer learning_rate is active directly with scale 1.0.
    if not isinstance(sched_cfg, Mapping):
        if base_lr is not None and (base_lr < 0.0 or _converts_nonfinite_in_param_dtype(base_lr, param_dtype)):
            _record_once(
                "optimizer.params.learning_rate",
                (
                    f"optimizer.params.learning_rate is not finite/non-negative when converted to "
                    f"precision.param_dtype={param_dtype!r}; use a finite representable value "
                    f"or higher precision (e.g. 'float32'/'float64')."
                ),
            )
        return

    kind = sched_cfg.get("kind") if "kind" in sched_cfg else _schema_default("schedule.kind")
    if not isinstance(kind, str):
        return

    ap = sched_cfg.get("adaptive_plateau")
    ap_enabled = isinstance(ap, Mapping) and bool(ap.get("enabled", True))
    ap_min_lr_mult = 1.0
    if ap_enabled:
        m_val = _safe_to_finite_float(ap.get("min_lr_multiplier", 0.05))
        ap_min_lr_mult = m_val if (m_val is not None and m_val > 0.0) else 0.0

    # Each active phase tuple:
    # (steps, lr_spec, lr_field, step_scale_spec, scale_field, temp_lr_scaling, soft_spec, temp_spec, temp_field, opt_params, opt_params_field)
    active_phases: list[tuple[int, Any, str, Any, str, bool, Any, Any, str, Mapping[str, Any], str]] = []

    if kind == "constant":
        t_steps = sched_cfg.get("total_steps")
        if not isinstance(t_steps, int) or isinstance(t_steps, bool) or t_steps <= 0:
            return  # 0-step / no-update schedule: optimizer.step never executes
        opt_p = sched_cfg.get("opt_params")
        opt_p_map = opt_p if isinstance(opt_p, Mapping) else {}
        lr_spec = sched_cfg.get("learning_rate")
        active_phases.append((
            t_steps,
            lr_spec if lr_spec is not None else base_lr,
            "schedule.learning_rate" if lr_spec is not None else "optimizer.params.learning_rate",
            1.0,
            "schedule.learning_rate" if lr_spec is not None else "optimizer.params.learning_rate",
            False,
            0.0,
            1.0,
            "schedule.temperature",
            opt_p_map,
            "schedule.opt_params",
        ))
    elif kind == "phased":
        raw_phases = sched_cfg.get("phases")
        if not isinstance(raw_phases, (list, tuple)) or not raw_phases:
            return  # 0-step phased schedule (terminal_spec is pure hard eval only)
        for p_idx, ph in enumerate(raw_phases):
            if not isinstance(ph, Mapping):
                continue
            p_steps = ph.get("steps")
            if not isinstance(p_steps, int) or isinstance(p_steps, bool) or p_steps <= 0:
                continue
            prefix = f"schedule.phases[{p_idx}]"
            opt_p = ph.get("opt_params")
            opt_p_map = opt_p if isinstance(opt_p, Mapping) else {}
            ph_lr = ph.get("learning_rate")
            active_phases.append((
                p_steps,
                ph_lr if ph_lr is not None else base_lr,
                f"{prefix}.learning_rate" if ph_lr is not None else "optimizer.params.learning_rate",
                ph.get("step_scale", 1.0),
                f"{prefix}.step_scale",
                bool(ph.get("temp_lr_scaling", False)),
                ph.get("soft_weight", 1.0),
                ph.get("temperature", 1.0),
                f"{prefix}.temperature",
                opt_p_map,
                f"{prefix}.opt_params",
            ))
    elif kind == "colabdesign_3stage":
        lr_val = sched_cfg.get("learning_rate", 0.1)
        end_temp = sched_cfg.get("end_temperature", 0.01)
        s_iters = sched_cfg.get("soft_iters", 300)
        t_iters = sched_cfg.get("temp_iters", 100)
        h_iters = sched_cfg.get("hard_iters", 10)
        if isinstance(s_iters, int) and not isinstance(s_iters, bool) and s_iters > 0:
            active_phases.append((
                s_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.learning_rate",
                True,
                {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "colabdesign_1based"},
                1.0, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(t_iters, int) and not isinstance(t_iters, bool) and t_iters > 0:
            active_phases.append((
                t_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.end_temperature",
                True,
                1.0,
                {"start": 1.0, "end": end_temp, "curve": "quadratic_decay", "endpoint_convention": "colabdesign_1based"},
                "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(h_iters, int) and not isinstance(h_iters, bool) and h_iters > 0:
            active_phases.append((
                h_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.end_temperature",
                True,
                1.0, end_temp, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
    elif kind == "bindcraft2_3stage":
        lr_val = sched_cfg.get("learning_rate", 0.1)
        end_temp = sched_cfg.get("end_temperature", 0.01)
        l_iters = sched_cfg.get("logit_iters", 75)
        a_iters = sched_cfg.get("anneal_iters", 45)
        h_iters = sched_cfg.get("hard_iters", 15)
        if isinstance(l_iters, int) and not isinstance(l_iters, bool) and l_iters > 0:
            active_phases.append((
                l_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.learning_rate",
                True,
                {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "colabdesign_1based"},
                1.0, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(a_iters, int) and not isinstance(a_iters, bool) and a_iters > 0:
            active_phases.append((
                a_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.end_temperature",
                True,
                1.0,
                {"start": 1.0, "end": end_temp, "curve": "quadratic_decay", "endpoint_convention": "colabdesign_1based"},
                "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(h_iters, int) and not isinstance(h_iters, bool) and h_iters > 0:
            active_phases.append((
                h_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.end_temperature",
                True,
                1.0, end_temp, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
    elif kind == "switchcraft_4stage":
        w_lr = sched_cfg.get("warmup_lr", 0.2)
        lr_val = sched_cfg.get("learning_rate", 0.1)
        end_temp = sched_cfg.get("end_temperature", 0.01)
        w_iters = sched_cfg.get("warmup_iters", 30)
        e_iters = sched_cfg.get("explore_iters", 100)
        a_iters = sched_cfg.get("anneal_iters", 100)
        h_iters = sched_cfg.get("hard_iters", 10)
        if isinstance(w_iters, int) and not isinstance(w_iters, bool) and w_iters > 0:
            active_phases.append((
                w_iters, w_lr, "schedule.warmup_lr",
                1.0, "schedule.warmup_lr",
                True, 1.0, 1.0, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(e_iters, int) and not isinstance(e_iters, bool) and e_iters > 0:
            active_phases.append((
                e_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.learning_rate",
                True,
                {"start": 0.0, "end": 1.0, "curve": "linear", "endpoint_convention": "switchcraft_0based"},
                1.0, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(a_iters, int) and not isinstance(a_iters, bool) and a_iters > 0:
            active_phases.append((
                a_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.end_temperature",
                True,
                1.0,
                {"start": 1.0, "end": end_temp, "curve": "quadratic_decay", "endpoint_convention": "switchcraft_0based"},
                "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))
        if isinstance(h_iters, int) and not isinstance(h_iters, bool) and h_iters > 0:
            active_phases.append((
                h_iters, lr_val, "schedule.learning_rate",
                1.0, "schedule.end_temperature",
                True, 1.0, end_temp, "schedule.end_temperature",
                {}, "schedule.opt_params",
            ))

    global_step_offset = 0
    for (
        p_steps,
        lr_spec,
        lr_field,
        step_scale_spec,
        scale_field,
        temp_lr_scaling,
        soft_spec,
        temp_spec,
        temp_field,
        opt_p_map,
        opt_p_field,
    ) in active_phases:
        sample_steps = sorted({0, p_steps // 2, p_steps - 1})
        for local_step in sample_steps:
            gstep = global_step_offset + local_step
            lr_mult_lb = 1.0 if (not ap_enabled or gstep == 0) else ap_min_lr_mult

            # Precedence 1: opt_params['learning_rate'] > phase/schedule learning_rate > optimizer base_lr
            # NOTE: core/schedule preserves opt_params as plain JSON values (never ParamCurve),
            # so built-in optimizer._resolve_effective_lr strictly requires a finite non-negative scalar.
            if "learning_rate" in opt_p_map:
                raw_lr = _safe_to_finite_float(opt_p_map["learning_rate"])
                eff_lr_field = opt_p_field
                if raw_lr is None or raw_lr < 0.0:
                    _record_once(
                        eff_lr_field,
                        (
                            f"{eff_lr_field} learning_rate must be a finite non-negative scalar number "
                            f"for built-in optimizers (ParamCurve tables are supported on phase "
                            f"learning_rate/step_scale, not opt_params)."
                        ),
                    )
                    continue
            else:
                raw_lr, _ = _eval_static_schedule_scalar(lr_spec, local_step, p_steps)
                eff_lr_field = lr_field
                if raw_lr is None or raw_lr < 0.0:
                    _record_once(
                        eff_lr_field,
                        f"{eff_lr_field} evaluates to a non-finite or negative learning rate.",
                    )
                    continue

            # Precedence 2: opt_params['lr_scale'] > step_scale * ((1 - soft) + soft * temp) else step_scale
            # Built-in opt_params['lr_scale'] must likewise be a finite non-negative scalar (not a curve dict).
            if "lr_scale" in opt_p_map:
                raw_scale = _safe_to_finite_float(opt_p_map["lr_scale"])
                eff_scale_field = opt_p_field
                if raw_scale is None or raw_scale < 0.0:
                    _record_once(
                        eff_scale_field,
                        (
                            f"{eff_scale_field} lr_scale must be a finite non-negative scalar number "
                            f"for built-in optimizers (ParamCurve tables are supported on phase "
                            f"learning_rate/step_scale, not opt_params)."
                        ),
                    )
                    continue
            else:
                step_scale_v, _ = _eval_static_schedule_scalar(step_scale_spec, local_step, p_steps)
                if step_scale_v is None or step_scale_v < 0.0:
                    _record_once(
                        scale_field,
                        f"{scale_field} evaluates to a non-finite or negative step scale.",
                    )
                    continue
                if temp_lr_scaling:
                    soft_v, _ = _eval_static_schedule_scalar(soft_spec, local_step, p_steps)
                    temp_v, _ = _eval_static_schedule_scalar(temp_spec, local_step, p_steps)
                    if soft_v is None or temp_v is None:
                        continue
                    temp_factor = (1.0 - soft_v) + soft_v * temp_v
                    raw_scale = step_scale_v * temp_factor
                    eff_scale_field = (
                        temp_field
                        if (not math.isfinite(temp_factor) or _converts_nonfinite_in_param_dtype(temp_factor, param_dtype))
                        else scale_field
                    )
                else:
                    raw_scale = step_scale_v
                    eff_scale_field = scale_field

            if not math.isfinite(raw_scale) or raw_scale < 0.0:
                _record_once(
                    eff_scale_field,
                    f"{eff_scale_field} produces a non-finite effective lr_scale in precision.param_dtype={param_dtype!r}.",
                )
                continue

            # Exact AdaptivePlateauSchedule._wrap_state + core/optimizer.py:_resolve_effective_lr order:
            # lr_scale is multiplied by lr_multiplier first, then multiplied by raw_lr in Python float64.
            # Compensating finite factors (e.g. 1e100 * 1e-100 == 1.0 or 1e100 * 0.0 == 0.0) stay finite!
            eff_scale_proven = float(raw_scale) * lr_mult_lb
            eff_lr_proven = float(raw_lr) * eff_scale_proven
            if not math.isfinite(eff_lr_proven) or _converts_nonfinite_in_param_dtype(eff_lr_proven, param_dtype):
                if _converts_nonfinite_in_param_dtype(raw_lr, param_dtype):
                    target_field = eff_lr_field
                elif _converts_nonfinite_in_param_dtype(raw_scale, param_dtype):
                    target_field = eff_scale_field
                else:
                    target_field = min(eff_lr_field, eff_scale_field)
                _record_once(
                    target_field,
                    (
                        f"Active effective learning rate from {target_field} overflows to non-finite "
                        f"in precision.param_dtype={param_dtype!r}; use a finite representable value "
                        f"or higher precision (e.g. 'float32'/'float64')."
                    ),
                )
        global_step_offset += p_steps


def _collect_builtin_optimizer_precision_errors(
    effective_cfg: Mapping[str, Any],
    errs: _ErrorCollector,
) -> None:
    """Validate built-in optimizer effective coefficients against ``precision.param_dtype``.

    Integrates into ``resolve_config``'s ``config.merged`` collector for ``operation='run'``
    and powers standalone ``validate_builtin_optimizer_precision`` for ``resume`` /
    ``check(resume)`` so both paths share one authoritative rule and preserve same-stage
    lexicographic field precedence.
    """
    if not isinstance(effective_cfg, Mapping):
        return
    opt_cfg = effective_cfg.get("optimizer")
    prec_cfg = effective_cfg.get("precision")
    if not isinstance(opt_cfg, Mapping) or not isinstance(prec_cfg, Mapping):
        return

    opt_id = opt_cfg.get("id")
    if opt_id not in BUILTIN_OPTIMIZER_IDS:
        return

    param_dtype = prec_cfg.get("param_dtype")
    if param_dtype not in _ALLOWED_FLOAT_DTYPES:
        return

    raw_params = opt_cfg.get("params")
    if not isinstance(raw_params, Mapping):
        return

    defaults_map = _BUILTIN_SGD_DEFAULTS if opt_id == "hallucination_lab.sgd" else _BUILTIN_ADAM_DEFAULTS

    def _eff_param(name: str) -> Any:
        if name in raw_params:
            return raw_params[name]
        return defaults_map.get(name)

    def _as_real(val: Any) -> float | None:
        return _safe_to_finite_float(val)

    norm_seq_grad = bool(_eff_param("norm_seq_grad"))

    # Direct-cast non-negative weight_decay: preserve deliberate legal 0.0, reject non-finite conversion.
    wd_val = _as_real(_eff_param("weight_decay"))
    if wd_val is not None and (wd_val < 0.0 or _converts_nonfinite_in_param_dtype(wd_val, param_dtype)):
        errs.add(
            "optimizer.params.weight_decay",
            (
                f"optimizer.params.weight_decay is not finite/non-negative when converted to "
                f"precision.param_dtype={param_dtype!r}; use a finite representable value "
                f"or higher precision (e.g. 'float32'/'float64')."
            ),
        )

    # Sound active effective learning rate check following actual schedule/opt_params precedence.
    base_lr = _as_real(_eff_param("learning_rate"))
    _collect_active_effective_lr_errors(
        effective_cfg,
        base_lr=base_lr,
        param_dtype=param_dtype,
        errs=errs,
    )

    if opt_id == "hallucination_lab.adam":
        for beta_name in ("b1", "b2"):
            val = _as_real(_eff_param(beta_name))
            if val is None:
                continue
            if val < 0.0 or _converts_nonfinite_in_param_dtype(val, param_dtype):
                errs.add(
                    f"optimizer.params.{beta_name}",
                    (
                        f"optimizer.params.{beta_name} is not a finite valid decay in [0, 1) "
                        f"under precision.param_dtype={param_dtype!r}."
                    ),
                )
            elif _rounds_to_one_in_param_dtype(val, param_dtype):
                errs.add(
                    f"optimizer.params.{beta_name}",
                    (
                        f"optimizer.params.{beta_name} rounds to 1.0 in "
                        f"precision.param_dtype={param_dtype!r}, causing 1 - {beta_name}**t == 0 "
                        f"(NaN) in built-in Adam; use precision.param_dtype='float32'/'float64', "
                        f"a representable {beta_name} < 1 in {param_dtype!r}, or SGD/a custom optimizer."
                    ),
                )

        eps_val = _as_real(_eff_param("eps"))
        if eps_val is not None:
            if _converts_nonfinite_in_param_dtype(eps_val, param_dtype):
                errs.add(
                    "optimizer.params.eps",
                    (
                        f"optimizer.params.eps overflows to non-finite in "
                        f"precision.param_dtype={param_dtype!r}."
                    ),
                )
            elif _underflows_to_zero_in_param_dtype(eps_val, param_dtype):
                errs.add(
                    "optimizer.params.eps",
                    (
                        f"optimizer.params.eps underflows to 0.0 in "
                        f"precision.param_dtype={param_dtype!r}, risking 0/0 NaN in built-in Adam; "
                        f"use a larger representable eps or precision.param_dtype='float32'/'float64'."
                    ),
                )

    elif opt_id == "hallucination_lab.sgd":
        mom_val = _as_real(_eff_param("momentum"))
        nesterov = bool(_eff_param("nesterov"))
        if mom_val is not None:
            if mom_val < 0.0 or _converts_nonfinite_in_param_dtype(mom_val, param_dtype):
                errs.add(
                    "optimizer.params.momentum",
                    (
                        f"optimizer.params.momentum is not a finite valid decay in [0, 1) "
                        f"under precision.param_dtype={param_dtype!r}."
                    ),
                )
            elif mom_val > 0.0 and _rounds_to_one_in_param_dtype(mom_val, param_dtype):
                errs.add(
                    "optimizer.params.momentum",
                    (
                        f"optimizer.params.momentum rounds to 1.0 in "
                        f"precision.param_dtype={param_dtype!r}, violating the SGD [0, 1) "
                        f"momentum decay domain; use a representable momentum < 1 or higher precision."
                    ),
                )
            elif nesterov and mom_val == 0.0:
                errs.add(
                    "optimizer.params.nesterov",
                    "SGDOptimizer nesterov=True requires momentum > 0.",
                )
            elif nesterov and mom_val > 0.0 and _underflows_to_zero_in_param_dtype(mom_val, param_dtype):
                errs.add(
                    "optimizer.params.momentum",
                    (
                        f"optimizer.params.momentum underflows to 0.0 in "
                        f"precision.param_dtype={param_dtype!r}, violating SGDOptimizer "
                        f"nesterov=True requirement (effective momentum > 0)."
                    ),
                )

    if norm_seq_grad:
        gne_val = _as_real(_eff_param("grad_norm_eps"))
        if gne_val is not None:
            if _converts_nonfinite_in_param_dtype(gne_val, param_dtype):
                errs.add(
                    "optimizer.params.grad_norm_eps",
                    (
                        f"optimizer.params.grad_norm_eps overflows to non-finite in "
                        f"precision.param_dtype={param_dtype!r}."
                    ),
                )
            elif _underflows_to_zero_in_param_dtype(gne_val, param_dtype):
                errs.add(
                    "optimizer.params.grad_norm_eps",
                    (
                        f"optimizer.params.grad_norm_eps underflows to 0.0 in "
                        f"precision.param_dtype={param_dtype!r} while norm_seq_grad=True, "
                        f"risking 0/0 NaN during gradient normalization; use a larger representable "
                        f"grad_norm_eps or higher precision."
                    ),
                )


def validate_builtin_optimizer_precision(
    effective_cfg: Mapping[str, Any],
    *,
    phase: str = "config.merged",
) -> None:
    """Validate built-in optimizer effective coefficients against ``precision.param_dtype``.

    Public shared CONFIG guard (pure stdlib, zero NumPy/JAX imports) used by both
    ``resolve_config(..., operation="run")`` and public ``resume`` / ``check(resume)``
    preflight. Raises ``HallucinationLabError(ErrorCode.CONFIG, phase=phase, field=...)``
    for the lexicographically first incompatible field.
    """
    errs = _ErrorCollector(phase=phase)
    _collect_builtin_optimizer_precision_errors(effective_cfg, errs)
    errs.raise_first()


def _resolve_compute_policy(
    effective: dict[str, Any],
    sources: dict[str, str],
    merged_errs: _ErrorCollector,
) -> PrecisionPolicy | None:
    """Apply compute defaults in place and record where the chosen tier came from.

    An explicit implementation determines its tier. Preserve conflicts for
    the normal field-ordered error collector instead of failing early.
    """
    model_eff = effective["model"]
    prec_eff = effective["precision"]
    tier_source = sources.get("precision.tier", "default")
    implementation_source = sources.get("model.implementation", "default")
    explicit_tier = tier_source in ("config", "override")
    explicit_impl = implementation_source in ("config", "override")
    has_explicit_cuda_precision = sources.get("model.cuda_grad_precision", "default") in ("config", "override")
    explicit_backend = (
        model_eff.get("compute_backend")
        if sources.get("model.compute_backend") in ("config", "override")
        else None
    )
    default_tier = resolve_default_precision_tier(
        explicit_precision_tier=explicit_tier,
        explicit_implementation=explicit_impl,
        explicit_cuda_grad_precision=has_explicit_cuda_precision,
        explicit_compute_backend=explicit_backend,
    )
    # Legacy backend-only and high-precision configurations keep their native defaults.
    if (
        not explicit_tier
        and not explicit_impl
        and not has_explicit_cuda_precision
        and (
            default_tier == "native"
            or prec_eff.get("model_compute_dtype", "bfloat16") != "bfloat16"
            or prec_eff.get("model_weights_storage_dtype", "native_mixed_bf16_fp32") == "float64"
        )
    ):
        prec_eff["tier"] = "native"
    if explicit_impl:
        raw_impl = model_eff["implementation"]
        derived_tier = tier_for_implementation(raw_impl)
        if implementation_source == "override" and tier_source != "override":
            prec_eff["tier"] = derived_tier
            sources["precision.tier"] = "override"
            explicit_tier = True
        elif not explicit_tier:
            prec_eff["tier"] = derived_tier
            sources["precision.tier"] = implementation_source
            explicit_tier = True
        elif prec_eff.get("tier") != derived_tier:
            merged_errs.add(
                "model.implementation",
                f"Conflicting precision.tier={prec_eff.get('tier')!r} and "
                f"model.implementation={raw_impl!r}: {raw_impl!r} requires precision.tier={derived_tier!r}.",
            )
    else:
        model_eff["implementation"] = default_implementation_for_tier(
            prec_eff.get("tier", DEFAULT_PRECISION_TIER)
        )

    precision_policy: PrecisionPolicy | None = None
    try:
        precision_policy = PrecisionPolicy(**dict(prec_eff))
    except (TypeError, ValueError) as exc:
        merged_errs.add("precision", f"Invalid precision policy ({type(exc).__name__}).", cause=exc)

    if precision_policy is not None:
        cuda_precision = (
            model_eff.get("cuda_grad_precision")
            if sources.get("model.cuda_grad_precision") in ("config", "override")
            else None
        )
        states_eff = (
            effective["problem"].get("states")
            if isinstance(effective.get("problem"), Mapping)
            else None
        )
        num_states_eff = len(states_eff) if isinstance(states_eff, list) and states_eff else None
        max_bucket_eff: int | None = None
        if isinstance(states_eff, list):
            buckets: list[int] = []
            for st in states_eff:
                if isinstance(st, Mapping) and isinstance(st.get("token_buckets"), list):
                    for b in st["token_buckets"]:
                        if isinstance(b, int) and not isinstance(b, bool):
                            buckets.append(int(b))
            if buckets:
                max_bucket_eff = max(buckets)
        if tier_for_implementation(model_eff["implementation"]) == precision_policy.tier:
            cuda_precision_valid = True
            if cuda_precision is not None and model_eff["implementation"] not in CUDA_IMPLEMENTATIONS:
                cuda_precision_valid = False
                merged_errs.add(
                    "model.cuda_grad_precision",
                    "model.cuda_grad_precision is only valid for CUDA implementations ['balanced_cuda', 'fast'].",
                )
            try:
                exec_plan = resolve_execution_plan(
                    precision_tier=precision_policy.tier,
                    execution_mode=model_eff.get("execution_mode", "auto"),
                    implementation=model_eff["implementation"],
                    explicit_compute_backend=explicit_backend,
                    explicit_precision_tier=explicit_tier,
                    explicit_implementation=explicit_impl,
                    cuda_grad_precision=cuda_precision if cuda_precision_valid else None,
                    num_states=num_states_eff,
                    max_token_bucket=max_bucket_eff,
                    vjp_mode=effective["run"].get("vjp_mode", "auto"),
                )
                model_eff["compute_backend"] = exec_plan["effective_compute_backend"]
                model_eff["implementation"] = exec_plan["implementation"]
                # Store the implementation-specific default explicitly so a snapshot
                # retains the same precision when loaded by a later release.
                model_eff["cuda_grad_precision"] = exec_plan["effective_cuda_grad_precision"]
            except ValueError as exc:
                merged_errs.add("model.compute_backend", str(exc), cause=exc)
    return precision_policy


def resolve_config(
    *,
    config_path: str | os.PathLike[str] | None = None,
    config: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
    base_dir: str | os.PathLike[str] | None = None,
    operation: Literal["run", "score"] = "run",
    allow_missing_loss: bool = False,
    allow_missing_optimizer: bool = False,
    request_version: Any = SCHEMA_VERSION,
    _pre_merged_read_hook: Callable[..., None] | None = None,
    _extra_merged_check_hook: Callable[[Mapping[str, Any], PrecisionPolicy | None, _ErrorCollector], None] | None = None,
) -> ResolvedConfig:
    """Resolve and validate a full v1 configuration (UTF-8 TOML or typed mapping)."""
    if operation not in ("run", "score"):
        raise _usage_error("operation", "Unsupported config target operation; expected 'run' or 'score'.")
    has_path = config_path is not None
    has_map = config is not None and (not isinstance(config, Mapping) or len(config) > 0)
    if has_path and has_map:
        raise _usage_error(
            "config",
            "Provide at most one base configuration source (either config_path or config mapping, not both).",
        )
    if not has_path and config is None:
        raise _usage_error(
            "config",
            "A base configuration source (config_path or config mapping) is required.",
        )

    if base_dir is not None:
        raw_base_dir, base_dir_reason = validate_path_value(base_dir)
        if base_dir_reason is not None or raw_base_dir is None:
            raise _usage_error("base_dir", _invalid_path_message("base_dir", base_dir, base_dir_reason or "type"))
        try:
            override_origin_dir = Path(raw_base_dir).resolve()
        except ValueError as exc:
            raise _usage_error("base_dir", "base_dir is not a valid OS path.") from exc
        except (OSError, RuntimeError) as exc:
            raise _read_error(
                "base_dir",
                f"Cannot resolve base_dir: {type(exc).__name__}.",
                reason="io_error",
                phase="read.config",
            ) from exc
    else:
        override_origin_dir = Path.cwd().resolve()

    if has_path:
        assert config_path is not None
        raw_base_map, base_origin_dir = load_toml_config(config_path, field="config_path")
    else:
        if not isinstance(config, Mapping):
            raise _config_error("config", f"config must be a Mapping, got {type(config).__name__}.", phase="config.base")
        raw_base_map = dict(config)
        base_origin_dir = override_origin_dir

    # Phase 3a: Version checks strictly AFTER READ -> decode -> TOML syntax, BEFORE base/overrides/merged
    validate_request_version(request_version, field="version", phase="config.version")
    if "version" not in raw_base_map:
        raise _config_error(
            "version",
            f"Missing required configuration field 'version'; expected {SCHEMA_VERSION}.",
            phase="config.version",
        )
    raw_ver = raw_base_map["version"]
    if not _is_int(raw_ver) or raw_ver != SCHEMA_VERSION:
        raise _config_error(
            "version",
            f"Unsupported configuration version; only version {SCHEMA_VERSION} is supported (no implicit migration).",
            phase="config.version",
        )

    # Phase 3b: Validate ALL raw base fields BEFORE applying overrides (collect errors without early raise
    # when a READ hook is supplied, so determinable source-file READ errors precede unrelated CONFIG errors).
    base_errs = _ErrorCollector("config.base")
    validated_base = _validate_document_sections(
        raw_base_map,
        base_origin_dir,
        base_errs,
        operation=operation,
    )
    if _pre_merged_read_hook is None:
        base_errs.raise_first()

    # Effective optimizer.id is immutable under overrides, so overrides validate against it.
    effective_base_opt_id = (
        validated_base["optimizer"]["id"]
        if isinstance(validated_base.get("optimizer"), Mapping) and "id" in validated_base["optimizer"]
        else str(_schema_default("optimizer.id"))
    )

    # Phase 3c: Validate ALL overrides (deferred literal decode + immutable + schema unified & sorted).
    validated_overrides: dict[str, Any] = {}
    materialized_overrides: dict[Any, Any] = {}
    ov_errs: _ErrorCollector | None = None
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            base_errs.raise_first()
            raise _config_error(
                "overrides",
                f"overrides must be a Mapping, got {type(overrides).__name__}.",
                phase="config.overrides",
            )
        if overrides:
            ov_errs = _ErrorCollector("config.overrides")
            materialized_overrides, _had_deferred_err = _materialize_deferred_overrides(overrides, ov_errs)
            skip_top, skip_eval_loss = _check_immutable_overrides(materialized_overrides, ov_errs)
            ov_for_val = dict(materialized_overrides)
            injected_sched_kind = False
            if (
                "schedule" in ov_for_val
                and isinstance(ov_for_val["schedule"], Mapping)
                and "kind" not in ov_for_val["schedule"]
            ):
                base_sched_kind = (
                    validated_base.get("schedule", {}).get("kind", _schema_default("schedule.kind"))
                    if isinstance(validated_base.get("schedule"), Mapping)
                    else _schema_default("schedule.kind")
                )
                ov_for_val["schedule"] = {"kind": base_sched_kind, **dict(ov_for_val["schedule"])}
                injected_sched_kind = True

            validated_overrides = _validate_document_sections(
                ov_for_val,
                override_origin_dir,
                ov_errs,
                operation=operation,
                effective_opt_id=effective_base_opt_id,
                skip_sections=skip_top,
                skip_eval_loss=skip_eval_loss,
                is_override=True,
            )
            if injected_sched_kind and "schedule" in validated_overrides:
                validated_overrides["schedule"].pop("kind", None)
            if _pre_merged_read_hook is None:
                ov_errs.raise_first()

    # Merge defaults < base < overrides with per-field provenance
    defaults = _default_config_tree()
    sources: dict[str, str] = {}
    base_for_merge = dict(validated_base)
    if (
        isinstance(validated_overrides.get("schedule"), Mapping)
        and "kind" in validated_overrides["schedule"]
        and isinstance(validated_base.get("schedule"), Mapping)
        and validated_base["schedule"].get("kind", _schema_default("schedule.kind")) != validated_overrides["schedule"]["kind"]
    ):
        base_for_merge.pop("schedule", None)
    effective = _deep_merge_with_sources(defaults, base_for_merge, validated_overrides, sources=sources)

    if "init_vars" in validated_overrides.get("problem", {}) and validated_overrides["problem"]["init_vars"] is not None:
        _clear_mutually_exclusive_field(effective["problem"], "init_vars_path", "problem.init_vars_path", sources)
    if "init_vars_path" in validated_overrides.get("problem", {}) and validated_overrides["problem"]["init_vars_path"] is not None:
        _clear_mutually_exclusive_field(effective["problem"], "init_vars", "problem.init_vars", sources)

    if (
        ov_errs is not None
        and effective.get("problem", {}).get("init_vars_path") is not None
        and isinstance(overrides, Mapping)
        and isinstance(overrides.get("problem"), Mapping)
        and "init_vars" in overrides["problem"]
        and overrides["problem"]["init_vars"] is not None
        and "init_vars" not in validated_overrides.get("problem", {})
    ):
        ov_errs.mark_source_path_blocker("problem.init_vars_path")

    # Stage 2b READ hook: once decode/syntax/version and container/path structure are parsed and merged,
    # verify determinable declared external source files exist & are readable BEFORE raising unrelated
    # base/overrides/merged/candidate CONFIG errors.
    if _pre_merged_read_hook is not None:
        blockers = base_errs.source_path_blockers + (ov_errs.source_path_blockers if ov_errs is not None else ())
        _pre_merged_read_hook(effective, blocked_paths=blockers)

    # Preserve strict CONFIG sub-stage precedence base -> overrides -> merged (base errors never masked by overrides).
    base_errs.raise_first()
    if ov_errs is not None:
        ov_errs.raise_first()

    # Record nested per-field provenance for problem.states (only reached once base & overrides are valid)
    if "states" in effective.get("problem", {}) and isinstance(effective["problem"]["states"], list):
        if "states" in validated_overrides.get("problem", {}):
            raw_states_src = materialized_overrides["problem"]["states"]  # type: ignore[index]
            states_tag = "override"
        else:
            raw_states_src = raw_base_map.get("problem", {}).get("states", [])
            states_tag = "config"
        if isinstance(raw_states_src, (list, tuple)):
            _record_states_nested_sources(raw_states_src, effective["problem"]["states"], states_tag, sources)

    # Phase 3d: Merged required & cross-field constraints (ALL collected, lexicographically first raised).
    merged_errs = _ErrorCollector("config.merged")

    # 1. [eval.loss]
    eval_loss_cfg = effective["eval"].get("loss")
    if eval_loss_cfg is not None:
        for req_k in ("id", "version"):
            if req_k not in eval_loss_cfg:
                merged_errs.add(f"eval.loss.{req_k}", f"[eval.loss] requires '{req_k}'.")
        for opt_k in ("params", "direction", "comparability_scope"):
            if opt_k not in eval_loss_cfg:
                eval_loss_cfg[opt_k] = _schema_default(f"eval.loss.{opt_k}")
                sources.setdefault(_append_source_key("eval.loss", opt_k), "default")
        if eval_loss_cfg:
            sources.pop("eval.loss", None)

    # 2. [loss]
    if "loss" in effective and isinstance(effective["loss"], Mapping):
        for req_k in ("id", "version"):
            if req_k not in effective["loss"]:
                merged_errs.add(f"loss.{req_k}", f"[loss] requires '{req_k}'.")
        for opt_k in ("params", "direction", "comparability_scope"):
            if opt_k not in effective["loss"]:
                effective["loss"][opt_k] = _schema_default(f"loss.{opt_k}")
                sources.setdefault(_append_source_key("loss", opt_k), "default")
        if effective["loss"]:
            sources.pop("loss", None)
    elif not allow_missing_loss and (operation == "run" or eval_loss_cfg is None):
        merged_errs.add("loss", "Configuration requires a [loss] section (or [eval.loss] for score).")

    # 3. [optimizer]
    if "optimizer" in effective and isinstance(effective["optimizer"], Mapping):
        opt_cfg = effective["optimizer"]
        for req_k in ("id", "version"):
            if req_k not in opt_cfg:
                merged_errs.add(f"optimizer.{req_k}", f"[optimizer] requires '{req_k}'.")
        if "params" not in opt_cfg:
            opt_cfg["params"] = _schema_default("optimizer.params")
            sources.setdefault("optimizer.params", "default")
        if opt_cfg.get("id") in BUILTIN_OPTIMIZER_IDS:
            opt_id = opt_cfg["id"]
            if opt_cfg.get("version") != "1.0.0":
                merged_errs.add(
                    "optimizer.version",
                    f"Built-in optimizer '{opt_id}' only supports version '1.0.0'.",
                )
            if opt_cfg.get("state_version") is not None and opt_cfg["state_version"] != 1:
                merged_errs.add(
                    "optimizer.state_version",
                    f"Built-in optimizer '{opt_id}' requires state_version=1.",
                )
            defaults_map = _BUILTIN_SGD_DEFAULTS if opt_id == "hallucination_lab.sgd" else _BUILTIN_ADAM_DEFAULTS
            merged_opt_params = dict(opt_cfg["params"])
            for pk, pdef in sorted(defaults_map.items()):
                if pk not in merged_opt_params:
                    merged_opt_params[pk] = thaw_json_value(pdef)
                    sources.setdefault(_append_source_key("optimizer.params", pk), "default")
            if merged_opt_params:
                sources.pop("optimizer.params", None)
            if opt_id == "hallucination_lab.sgd" and merged_opt_params.get("nesterov") and merged_opt_params.get("momentum") == 0.0:
                merged_errs.add(
                    "optimizer.params.nesterov",
                    "SGDOptimizer nesterov=True requires momentum > 0.",
                )
            opt_cfg["params"] = merged_opt_params
    elif not allow_missing_optimizer and operation == "run":
        merged_errs.add("optimizer", "Configuration requires an [optimizer] section.")

    # Resolve the backend before validating implementation-specific schedule defaults.
    precision_policy = _resolve_compute_policy(effective, sources, merged_errs)
    model_eff = effective["model"]

    # 5. [problem]
    prob_eff = effective["problem"]
    declared_dv = prob_eff.get("design_vars")
    declared_var_set = set(declared_dv.keys()) if isinstance(declared_dv, Mapping) else set()
    init_seqs_eff = prob_eff.get("init_sequences")
    if isinstance(init_seqs_eff, Mapping):
        unknown_init_seq_vids = sorted(k for k in init_seqs_eff.keys() if k not in declared_var_set)
        if unknown_init_seq_vids:
            merged_errs.add(
                "problem.init_sequences",
                "problem.init_sequences contains unknown design variable identifier(s) not declared in problem.design_vars.",
                sort_key=f"problem.init_sequences.{unknown_init_seq_vids[0]}",
            )

    init_mode_eff = prob_eff["init_mode"]
    if init_mode_eff == "explicit":
        if prob_eff.get("init_vars") is None and prob_eff.get("init_vars_path") is None:
            merged_errs.add(
                "problem.init_vars",
                "problem.init_mode='explicit' requires 'problem.init_vars' or 'problem.init_vars_path'.",
            )

    # Active initial-variable coefficient pre-cast param_dtype finiteness & domain check
    # (follows exact core/inputs.py:_initialize_design_vars active init_mode precedence;
    # skips when design_vars is empty or when a field is inactive under the chosen init_mode).
    if precision_policy is not None and declared_var_set:
        p_dtype = precision_policy.param_dtype
        if init_mode_eff == "explicit":
            inline_iv = prob_eff.get("init_vars")
            if isinstance(inline_iv, Mapping):
                for vid, rows in _safe_sorted_items(inline_iv):
                    if not isinstance(rows, (list, tuple)):
                        continue
                    for r_idx, row in enumerate(rows):
                        if not isinstance(row, (list, tuple)):
                            continue
                        for c_idx, elem in enumerate(row):
                            if _converts_nonfinite_in_param_dtype(elem, p_dtype):
                                merged_errs.add(
                                    "problem.init_vars",
                                    (
                                        f"problem.init_vars entry at [{r_idx}][{c_idx}] overflows to non-finite in "
                                        f"precision.param_dtype={p_dtype!r}; use finite representable values "
                                        f"or higher precision (e.g. 'float32'/'float64')."
                                    ),
                                    sort_key=f"problem.init_vars.{vid}[{r_idx}][{c_idx}]",
                                )
        elif init_mode_eff == "sequence":
            logit_v = _safe_to_finite_float(prob_eff.get("init_sequence_logit"))
            if logit_v is None or _converts_nonfinite_in_param_dtype(logit_v, p_dtype):
                merged_errs.add(
                    "problem.init_sequence_logit",
                    (
                        f"problem.init_sequence_logit overflows to non-finite when cast to "
                        f"precision.param_dtype={p_dtype!r}; use a finite representable value "
                        f"or higher precision (e.g. 'float32'/'float64')."
                    ),
                )
        elif init_mode_eff == "random":
            std_v = _safe_to_finite_float(prob_eff.get("init_std"))
            if std_v is None or std_v < 0.0 or _converts_nonfinite_in_param_dtype(std_v, p_dtype):
                merged_errs.add(
                    "problem.init_std",
                    (
                        f"problem.init_std is not finite/non-negative when cast to "
                        f"precision.param_dtype={p_dtype!r}; use a finite representable value >= 0 "
                        f"or higher precision (e.g. 'float32'/'float64')."
                    ),
                )

    if "states" not in prob_eff or not prob_eff["states"]:
        merged_errs.add("problem.states", "Configuration requires non-empty 'problem.states'.")

    # 6. [run]
    if operation == "run" and not effective["run"]["retain_distograms"]:
        merged_errs.add(
            "run.retain_distograms",
            "Persistent run requires run.retain_distograms=true so final and best always preserve per-state Distograms.",
        )

    # 7. [schedule]
    if "schedule" in effective and isinstance(effective["schedule"], Mapping):
        sched = effective["schedule"]
        if "kind" not in sched:
            sched["kind"] = _schema_default("schedule.kind")
            sources.setdefault("schedule.kind", "default")
        sched_kind = sched["kind"]
        if sched.get("adaptive_plateau") is not None and isinstance(sched["adaptive_plateau"], Mapping):
            ap = sched["adaptive_plateau"]
            for ak, adef in sorted(_schema_defaults_map("schedule.adaptive_plateau").items()):
                if ak not in ap:
                    ap[ak] = adef
                    sources.setdefault(_append_source_key("schedule.adaptive_plateau", ak), "default")
            if ap:
                sources.pop("schedule.adaptive_plateau", None)

        if sched_kind == "phased":
            if "terminal_rule" not in sched:
                sched["terminal_rule"] = _schema_default("schedule.terminal_rule")
                sources.setdefault("schedule.terminal_rule", "default")
            phases = sched.get("phases", [])
            term_spec = sched.get("terminal_spec")
            if isinstance(phases, list):
                if "phases" in validated_overrides.get("schedule", {}):
                    raw_phases_src = materialized_overrides["schedule"]["phases"]  # type: ignore[index]
                    phases_tag = "override"
                else:
                    raw_phases_src = raw_base_map.get("schedule", {}).get("phases", [])
                    phases_tag = "config"
                if isinstance(raw_phases_src, (list, tuple)):
                    for i, (rp, ep) in enumerate(zip(raw_phases_src, phases)):
                        if isinstance(rp, Mapping) and isinstance(ep, Mapping):
                            _record_phase_nested_sources(
                                rp, ep, _append_source_index("schedule.phases", i), phases_tag, sources
                            )
            if isinstance(term_spec, dict):
                if "phase_id" not in term_spec:
                    merged_errs.add("schedule.terminal_spec.phase_id", "schedule.terminal_spec requires non-empty 'phase_id'.")
                for pk, pdef in sorted(_schema_defaults_map("schedule.phases[]").items()):
                    if pk not in term_spec:
                        term_spec[pk] = pdef
                        sources.setdefault(_append_source_key("schedule.terminal_spec", pk), "default")
                for ck in sorted(_PHASE_CURVE_BOUNDS.keys()):
                    cval = term_spec.get(ck)
                    if isinstance(cval, dict):
                        mat_curve = _materialize_and_validate_curve(
                            cval,
                            _append_source_key("schedule.terminal_spec", ck),
                            merged_errs,
                            sources=sources,
                        )
                        if mat_curve is not _INVALID:
                            term_spec[ck] = mat_curve
                if term_spec:
                    sources.pop("schedule.terminal_spec", None)
                _check_phase_mode_consistency(
                    term_spec,
                    "schedule.terminal_spec",
                    merged_errs,
                    terminal_only=True,
                )
            if isinstance(model_eff, Mapping) and model_eff.get("implementation") in CUDA_IMPLEMENTATIONS:
                if isinstance(phases, list):
                    for i, ep in enumerate(phases):
                        if isinstance(ep, dict):
                            rgm_key = _append_source_key(_append_source_index("schedule.phases", i), "recycle_grad_mode")
                            if sources.get(rgm_key) == "default":
                                ep["recycle_grad_mode"] = "last_only"
                if isinstance(term_spec, dict) and sources.get("schedule.terminal_spec.recycle_grad_mode") == "default":
                    term_spec["recycle_grad_mode"] = "last_only"
            _check_last_phase_end_consistency(sched, merged_errs)
            if operation == "run":
                if not phases and term_spec is None:
                    merged_errs.add(
                        "schedule.phases",
                        "Phased schedule requires non-empty 'schedule.phases' or explicit 'schedule.terminal_spec'.",
                    )
                if sched["terminal_rule"] == "explicit" and term_spec is None:
                    merged_errs.add(
                        "schedule.terminal_spec",
                        "schedule.terminal_rule='explicit' requires 'schedule.terminal_spec'.",
                    )
        elif sched_kind == "constant":
            if operation == "run" and "total_steps" not in sched:
                merged_errs.add("schedule.total_steps", "constant schedule requires 'schedule.total_steps'.")
            for ck, cdef in sorted(_schema_defaults_map("schedule.constant").items()):
                if ck not in sched:
                    sched[ck] = cdef
                    sources.setdefault(_append_source_key("schedule", ck), "default")
            if (
                isinstance(model_eff, Mapping)
                and model_eff.get("implementation") in CUDA_IMPLEMENTATIONS
                and sources.get("schedule.recycle_grad_mode") == "default"
            ):
                sched["recycle_grad_mode"] = "last_only"
            _check_phase_mode_consistency(sched, "schedule", merged_errs, terminal_only=True)
        else:
            for pk, pdef in sorted(_schema_defaults_map(f"schedule.{sched_kind}").items()):
                if pk not in sched:
                    sched[pk] = pdef
                    sources.setdefault(_append_source_key("schedule", pk), "default")
            if (
                isinstance(model_eff, Mapping)
                and model_eff.get("implementation") in CUDA_IMPLEMENTATIONS
                and sources.get("schedule.recycle_grad_mode") == "default"
            ):
                sched["recycle_grad_mode"] = "last_only"
        if sched:
            sources.pop("schedule", None)
            if operation == "run":
                _preset_iter_keys: dict[str, tuple[str, ...]] = {
                    "colabdesign_3stage": ("soft_iters", "temp_iters", "hard_iters"),
                    "bindcraft2_3stage": ("logit_iters", "anneal_iters", "hard_iters"),
                    "switchcraft_4stage": ("warmup_iters", "explore_iters", "anneal_iters", "hard_iters"),
                }
                iter_keys = _preset_iter_keys.get(sched_kind)
                if iter_keys is not None:
                    total_preset_iters = sum(
                        int(sched.get(ik, 0))
                        for ik in iter_keys
                        if isinstance(sched.get(ik, 0), int) and not isinstance(sched.get(ik, 0), bool)
                    )
                    if total_preset_iters <= 0:
                        merged_errs.add(
                            "schedule",
                            (
                                f"schedule.kind='{sched_kind}' requires at least one stage with iters > 0 "
                                f"(use kind='constant' with total_steps=0 or kind='phased' with "
                                f"terminal_spec for 0-step evaluation)."
                            ),
                        )
    elif operation == "run":
        merged_errs.add("schedule", "Optimization run requires a [schedule] section.")

    # 7b. Fixed MSA strategy requires msa_crop_size >= model.num_msa for every state
    #     (official AF3 padding requires msa_bucket >= num_msa with no silent shortening).
    model_eff = effective.get("model")
    if (
        isinstance(model_eff, Mapping)
        and model_eff.get("msa_sampling") == "fixed"
        and isinstance(model_eff.get("num_msa"), int)
        and not isinstance(model_eff.get("num_msa"), bool)
    ):
        eff_num_msa = int(model_eff["num_msa"])
        prob_states_eff = effective.get("problem", {}).get("states", [])
        if isinstance(prob_states_eff, list):
            for si, st in enumerate(prob_states_eff):
                if not isinstance(st, Mapping):
                    continue
                crop_sz = st.get("msa_crop_size")
                if isinstance(crop_sz, int) and not isinstance(crop_sz, bool) and crop_sz < eff_num_msa:
                    merged_errs.add(
                        f"problem.states[{si}].msa_crop_size",
                        (
                            f"problem.states[{si}].msa_crop_size ({crop_sz}) must be >= model.num_msa "
                            f"({eff_num_msa}) when model.msa_sampling='fixed'."
                        ),
                    )

    # 8. Built-in optimizer vs precision.param_dtype compatibility (operation="run" only; skip score)
    #    Runs AFTER all section/schedule defaults (including default schedule.kind='phased') are materialized,
    #    while sharing merged_errs so lexicographic field priority across config.merged stays exact.
    if operation == "run" and precision_policy is not None:
        _collect_builtin_optimizer_precision_errors(effective, merged_errs)

    if _extra_merged_check_hook is not None:
        _extra_merged_check_hook(effective, precision_policy, merged_errs)

    merged_errs.raise_first()
    assert precision_policy is not None

    effective["precision"] = _precision_policy_to_dict(precision_policy, include_default_tier=True)

    raw_snapshot = _canonicalize_raw(raw_base_map)
    effective_frozen = freeze_json_value(effective)
    config_digest = sha256_canonical_json(effective_frozen)

    return ResolvedConfig(
        raw=freeze_json_value(raw_snapshot),
        effective=effective_frozen,
        sources=MappingProxyType(dict(sorted(sources.items()))),
        precision_policy=precision_policy,
        config_digest=config_digest,
        version=SCHEMA_VERSION,
    )


# ---------------------------------------------------------------------------
# Typed configuration for the in-memory API
# ---------------------------------------------------------------------------

_RUN_CONFIG_FIELDS: Final[tuple[str, ...]] = (
    "version",
    "root_seed",
    "eval_seed",
    "precision_policy",
    "eval_atomic_feature_mode",
    "eval_recycle_count",
    "eval_rng_policy",
    "vjp_mode",
    "return_aux_embeddings",
    "retain_distograms",
    "remat_pairformer",
    "remat_recycle",
    "msa_sampling",
    "num_msa",
    "implementation",
    "execution_mode",
    "cuda_grad_precision",
    "compute_backend",
    "model_weights_path",
    "model_name",
)
_RUN_CONFIG_FIELD_SET: Final[frozenset[str]] = frozenset(_RUN_CONFIG_FIELDS)
_IMMUTABLE_OVERRIDE_FIELDS: Final[frozenset[str]] = frozenset({"version", "model_name"})


def _precision_policy_to_dict(
    policy: PrecisionPolicy,
    *,
    include_default_tier: bool = False,
) -> dict[str, Any]:
    policy.verify_digest()
    out = {
        "version": policy.version,
        "param_dtype": policy.param_dtype,
        "model_weights_storage_dtype": policy.model_weights_storage_dtype,
        "model_compute_dtype": policy.model_compute_dtype,
        "output_dtype": policy.output_dtype,
        "loss_dtype": policy.loss_dtype,
        "matmul_precision": policy.matmul_precision,
        "flash_attention_implementation": policy.flash_attention_implementation,
        "use_glu_kernel": policy.use_glu_kernel,
        "index_dtype": policy.index_dtype,
        "mask_dtype": policy.mask_dtype,
        "policy_digest": policy.policy_digest,
    }
    if include_default_tier or policy.tier != "native":
        out["tier"] = policy.tier
    return out


def _coerce_precision_policy(value: Any, *, field: str = "precision_policy") -> PrecisionPolicy:
    if isinstance(value, PrecisionPolicy):
        try:
            value.verify_digest()
        except ValueError as exc:
            raise _config_error(field, f"Invalid PrecisionPolicy ({type(exc).__name__}).") from exc
        return value
    if isinstance(value, Mapping):
        allowed = {f.name for f in dataclasses.fields(PrecisionPolicy)}
        unknown = sorted(str(k) for k in value.keys() if not isinstance(k, str) or k not in allowed)
        if unknown:
            raise _config_error(
                field,
                f"Unknown PrecisionPolicy key in '{field}'.",
            )
        if "version" in value and (isinstance(value["version"], bool) or value["version"] != SCHEMA_VERSION):
            raise _config_error(
                f"{field}.version",
                f"Unsupported PrecisionPolicy version; expected {SCHEMA_VERSION}.",
            )
        try:
            return PrecisionPolicy(**dict(value))
        except (TypeError, ValueError) as exc:
            raise _config_error(field, f"Invalid PrecisionPolicy ({type(exc).__name__}).") from exc
    raise _config_error(
        field,
        f"precision_policy must be a PrecisionPolicy or Mapping, got {type(value).__name__}.",
    )


def _validate_field_value(name: str, value: Any, *, phase: str = "config") -> Any:
    if name == "version":
        if not isinstance(value, int) or isinstance(value, bool) or value != SCHEMA_VERSION:
            raise _config_error(
                "version",
                f"Unsupported config version; only version {SCHEMA_VERSION} is supported.",
                phase=phase,
            )
        return value
    if name == "root_seed":
        if not isinstance(value, int) or isinstance(value, bool):
            raise _config_error(name, f"root_seed must be int, got {type(value).__name__}.", phase=phase)
        iv = int(value)
        if _exceeds_int_str_digits_limit(iv):
            raise _config_error(name, f"{name} exceeds the supported integer decimal digit limit.", phase=phase)
        return iv
    if name == "eval_seed":
        if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
            raise _config_error(name, f"eval_seed must be int or None, got {type(value).__name__}.", phase=phase)
        if value is None:
            return None
        iv = int(value)
        if _exceeds_int_str_digits_limit(iv):
            raise _config_error(name, f"{name} exceeds the supported integer decimal digit limit.", phase=phase)
        return iv
    if name == "precision_policy":
        return _coerce_precision_policy(value, field=name)
    if name == "eval_atomic_feature_mode":
        if not isinstance(value, str) or value not in _ALLOWED_ATOMIC_MODES:
            raise _config_error(
                name,
                f"eval_atomic_feature_mode must be one of {sorted(_ALLOWED_ATOMIC_MODES)}.",
                phase=phase,
            )
        return value
    if name == "eval_recycle_count":
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise _config_error(name, "eval_recycle_count must be int >= 0.", phase=phase)
        iv = int(value)
        if _exceeds_int_str_digits_limit(iv):
            raise _config_error(name, f"{name} exceeds the supported integer decimal digit limit.", phase=phase)
        return iv
    if name == "eval_rng_policy":
        if not isinstance(value, str) or value not in _ALLOWED_EVAL_RNG_POLICIES:
            raise _config_error(
                name,
                f"eval_rng_policy must be one of {sorted(_ALLOWED_EVAL_RNG_POLICIES)}.",
                phase=phase,
            )
        return value
    if name == "vjp_mode":
        if not isinstance(value, str) or value not in _ALLOWED_VJP_MODES:
            raise _config_error(
                name,
                f"vjp_mode must be one of {sorted(_ALLOWED_VJP_MODES)}.",
                phase=phase,
            )
        return value
    if name in (
        "return_aux_embeddings",
        "retain_distograms",
        "remat_pairformer",
        "remat_recycle",
    ):
        if not isinstance(value, bool):
            raise _config_error(name, f"{name} must be bool, got {type(value).__name__}.", phase=phase)
        return value
    if name == "model_weights_path":
        if value is not None:
            raw, reason = validate_path_value(value)
            if reason is not None or raw is None:
                raise _config_error(name, _invalid_path_message(name, value, reason or "type"), phase=phase)
            return raw
        return None
    if name == "msa_sampling":
        if not isinstance(value, str) or value not in VALID_MSA_SAMPLING_MODES:
            raise _config_error(
                name,
                f"msa_sampling must be one of {sorted(VALID_MSA_SAMPLING_MODES)}, got {value!r}.",
                phase=phase,
            )
        return value
    if name == "implementation":
        if value is None:
            return None
        if not isinstance(value, str) or value not in VALID_IMPLEMENTATIONS:
            raise _config_error(
                name,
                f"implementation must be one of {sorted(VALID_IMPLEMENTATIONS)}, got {value!r}.",
                phase=phase,
            )
        return value
    if name == "execution_mode":
        if not isinstance(value, str) or value not in VALID_EXECUTION_MODES:
            raise _config_error(
                name,
                f"execution_mode must be one of {sorted(VALID_EXECUTION_MODES)}, got {value!r}.",
                phase=phase,
            )
        return value
    if name == "cuda_grad_precision":
        if value is None:
            return None
        if not isinstance(value, str) or value not in VALID_CUDA_GRAD_PRECISIONS:
            raise _config_error(
                name,
                f"cuda_grad_precision must be one of {sorted(VALID_CUDA_GRAD_PRECISIONS)} or None.",
                phase=phase,
            )
        return value
    if name == "compute_backend":
        if value is None:
            return None
        if not isinstance(value, str) or value not in VALID_COMPUTE_BACKENDS:
            raise _config_error(
                name,
                f"compute_backend must be one of {sorted(VALID_COMPUTE_BACKENDS)}, got {value!r}.",
                phase=phase,
            )
        return value
    if name == "num_msa":
        if value is None:
            return None
        if not _is_int(value) or value < 1:
            raise _config_error(name, f"num_msa must be int >= 1 or None, got {value!r}.", phase=phase)
        iv = int(value)
        if _exceeds_int_str_digits_limit(iv):
            raise _config_error(name, f"{name} exceeds the supported integer decimal digit limit.", phase=phase)
        return iv
    if name == "model_name":
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise _config_error(name, f"{name} must be a non-empty str or None.", phase=phase)
        return value
    raise _config_error("config", "Unknown configuration field in 'config'.", phase=phase)


def _validate_mapping_fields(
    mapping: Mapping[Any, Any],
    *,
    phase: str,
    forbid_immutable: bool = False,
) -> dict[str, Any]:
    if not isinstance(mapping, Mapping):
        raise _config_error(
            phase,
            f"Configuration source must be a Mapping, got {type(mapping).__name__}.",
            phase=phase,
        )
    if not forbid_immutable and "version" in mapping:
        _validate_field_value("version", mapping["version"], phase="config.version")
    errs = _ErrorCollector(phase)
    validated: dict[str, Any] = {}
    for key, val in _safe_sorted_items(mapping):
        if not isinstance(key, str) or not key:
            errs.add(phase, f"{phase} keys must be non-empty strings, got {type(key).__name__}.")
            continue
        if forbid_immutable and key in _IMMUTABLE_OVERRIDE_FIELDS:
            errs.add(key, f"Field '{key}' cannot be changed via overrides.")
            continue
        if key not in _RUN_CONFIG_FIELD_SET:
            safe_loc = "overrides" if phase == "config.overrides" else "config"
            errs.add(safe_loc, f"Unknown configuration field in '{safe_loc}'.", sort_key=key)
            continue
        try:
            validated[key] = _validate_field_value(key, val, phase=phase)
        except HallucinationLabError as exc:
            errs.add(exc.diagnostic.field, exc.diagnostic.message, cause=exc.__cause__)
    errs.raise_first()
    return validated


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunConfig:
    """Typed configuration for ``check_problem``, ``score_candidate``, and ``run_in_memory``."""

    version: int = SCHEMA_VERSION
    root_seed: int = 0
    eval_seed: int | None = None
    precision_policy: PrecisionPolicy | None = None
    eval_atomic_feature_mode: AtomicFeatureMode = "dynamic_argmax"
    eval_recycle_count: int = 0
    eval_rng_policy: EvalRngPolicy = "fixed"
    vjp_mode: MultistateVjpMode = "auto"
    return_aux_embeddings: bool = False
    retain_distograms: bool = False
    remat_pairformer: bool = True
    remat_recycle: bool = True
    msa_sampling: MsaSamplingMode = "af3"
    num_msa: int | None = None
    implementation: Implementation | None = None
    execution_mode: ExecutionMode = "auto"
    # Forward and backward use the same final-pass precision. If omitted,
    # balanced_cuda selects TF32 and fast selects BF16. Only CUDA paths
    # accept an explicit value (tf32, bf16 or fp32).
    cuda_grad_precision: CudaGradPrecision | None = None
    compute_backend: ComputeBackend | None = None
    model_weights_path: str | None = None
    model_name: str | None = None

    def __post_init__(self) -> None:
        raw_pp = self.precision_policy
        raw_impl = _validate_field_value("implementation", self.implementation)
        raw_cgp = _validate_field_value("cuda_grad_precision", self.cuda_grad_precision)
        raw_cb = _validate_field_value("compute_backend", self.compute_backend)
        object.__setattr__(self, "_explicit_precision_policy", raw_pp is not None)
        object.__setattr__(self, "_explicit_implementation", raw_impl is not None)
        object.__setattr__(self, "_explicit_cuda_grad_precision", raw_cgp is not None)
        object.__setattr__(self, "_explicit_compute_backend", raw_cb is not None)
        object.__setattr__(self, "implementation", raw_impl)
        if raw_pp is None:
            if raw_impl == "native":
                resolved_pp = PrecisionPolicy.native_af3()
            elif raw_impl == "fast":
                resolved_pp = PrecisionPolicy.fast_af3()
            elif raw_impl in ("balanced_cuda", "balanced_jax"):
                resolved_pp = PrecisionPolicy.balanced_af3()
            else:
                default_rc_tier = resolve_default_precision_tier(
                    explicit_precision_tier=False,
                    explicit_implementation=False,
                    explicit_cuda_grad_precision=(raw_cgp is not None),
                    explicit_compute_backend=raw_cb,
                )
                resolved_pp = (
                    PrecisionPolicy.native_af3()
                    if default_rc_tier == "native"
                    else PrecisionPolicy.balanced_af3()
                )
            object.__setattr__(self, "precision_policy", resolved_pp)
        for field_name in _RUN_CONFIG_FIELDS:
            coerced = _validate_field_value(field_name, getattr(self, field_name))
            object.__setattr__(self, field_name, coerced)
        try:
            _, eff_impl = resolve_tier_and_implementation(
                precision_tier=self.precision_policy.tier,
                implementation=self.implementation,
            )
        except ValueError as exc:
            raise _config_error("implementation", str(exc)) from exc
        object.__setattr__(self, "implementation", eff_impl)
        if raw_cgp is not None and eff_impl not in CUDA_IMPLEMENTATIONS:
            raise _config_error(
                "cuda_grad_precision",
                "cuda_grad_precision is only valid for CUDA implementations ['balanced_cuda', 'fast'].",
            )
        try:
            plan = resolve_execution_plan(
                precision_tier=self.precision_policy.tier,
                execution_mode=self.execution_mode,
                implementation=eff_impl,
                explicit_compute_backend=self.compute_backend,
                explicit_precision_tier=(raw_pp is not None),
                explicit_implementation=(raw_impl is not None),
                cuda_grad_precision=raw_cgp,
                vjp_mode=self.vjp_mode,
            )
        except ValueError as exc:
            raise _config_error("compute_backend", str(exc)) from exc
        object.__setattr__(self, "compute_backend", plan["effective_compute_backend"])
        object.__setattr__(self, "cuda_grad_precision", plan["effective_cuda_grad_precision"])

    @property
    def precision_tier(self) -> PrecisionTier:
        return self.precision_policy.tier

    def to_mapping(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible mapping."""
        out: dict[str, Any] = {
            "version": self.version,
            "root_seed": self.root_seed,
            "eval_seed": self.eval_seed,
            "precision_policy": _precision_policy_to_dict(self.precision_policy),
            "eval_atomic_feature_mode": self.eval_atomic_feature_mode,
            "eval_recycle_count": self.eval_recycle_count,
            "eval_rng_policy": self.eval_rng_policy,
            "vjp_mode": self.vjp_mode,
            "return_aux_embeddings": self.return_aux_embeddings,
            "retain_distograms": self.retain_distograms,
            "remat_pairformer": self.remat_pairformer,
            "remat_recycle": self.remat_recycle,
            "msa_sampling": self.msa_sampling,
            "num_msa": self.num_msa,
            "compute_backend": self.compute_backend,
            "model_weights_path": self.model_weights_path,
            "model_name": self.model_name,
        }
        if self.execution_mode != "auto":
            out["execution_mode"] = self.execution_mode
        if self.implementation != "native":
            out["implementation"] = self.implementation
        # Always emit explicit cuda_grad_precision for CUDA implementations so new configs/snapshots
        # unambiguously carry their resolved precision (None and explicit default still share digest).
        if self.cuda_grad_precision is not None:
            out["cuda_grad_precision"] = self.cuda_grad_precision
        return out

    def build_eval_protocol(self, eval_loss_metadata: LossMetadata) -> EvalProtocol:
        """Build a frozen pure-hard ``EvalProtocol`` from this config and ``LossMetadata``."""
        if not isinstance(eval_loss_metadata, LossMetadata):
            raise _config_error(
                "eval_loss_metadata",
                f"Expected LossMetadata, got {type(eval_loss_metadata).__name__}.",
            )
        return EvalProtocol(
            atomic_feature_mode=self.eval_atomic_feature_mode,
            recycle_count=self.eval_recycle_count,
            eval_rng_policy=self.eval_rng_policy,
            eval_direction=eval_loss_metadata.direction,
            precision_policy=self.precision_policy,
            loss_id=eval_loss_metadata.loss_id,
            loss_version=eval_loss_metadata.loss_version,
            loss_params=dict(eval_loss_metadata.params),
            comparability_scope=eval_loss_metadata.comparability_scope,
        )


def resolve_run_config(
    base: RunConfig | Mapping[str, Any] | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> tuple[RunConfig, ResolvedConfig]:
    """Validate and resolve a ``RunConfig`` into ``(effective_config, ResolvedConfig)``."""
    defaults = RunConfig()
    default_values = {f: getattr(defaults, f) for f in _RUN_CONFIG_FIELDS}

    raw_snapshot: dict[str, Any] = {}
    base_values: dict[str, Any] = {}
    if base is None:
        pass
    elif isinstance(base, RunConfig):
        raw_snapshot = base.to_mapping()
        base_values = {f: getattr(base, f) for f in _RUN_CONFIG_FIELDS}
    elif isinstance(base, Mapping):
        base_values = _validate_mapping_fields(base, phase="config.base")
        raw_snapshot = {
            k: (_precision_policy_to_dict(v) if isinstance(v, PrecisionPolicy) else v)
            for k, v in base_values.items()
        }
    else:
        raise _config_error(
            "config",
            f"config must be RunConfig, Mapping, or None; got {type(base).__name__}.",
        )

    override_values: dict[str, Any] = {}
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise _config_error(
                "overrides",
                f"overrides must be a Mapping or None; got {type(overrides).__name__}.",
                phase="config.overrides",
            )
        override_values = _validate_mapping_fields(overrides, phase="config.overrides", forbid_immutable=True)

    effective_kwargs: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for field_name in _RUN_CONFIG_FIELDS:
        if field_name in override_values:
            effective_kwargs[field_name] = override_values[field_name]
            sources[field_name] = "override"
        elif field_name in base_values:
            effective_kwargs[field_name] = base_values[field_name]
            sources[field_name] = "config"
        else:
            effective_kwargs[field_name] = (
                None
                if field_name in ("compute_backend", "cuda_grad_precision", "implementation", "precision_policy")
                else default_values[field_name]
            )
            sources[field_name] = "default"

    # Track whether base explicitly pinned precision_policy / implementation / compute_backend.
    if isinstance(base, RunConfig):
        base_explicit_pp = bool(getattr(base, "_explicit_precision_policy", False))
        base_explicit_impl = bool(
            getattr(base, "_explicit_implementation", False)
            or base.implementation != default_implementation_for_tier(base.precision_policy.tier)
        )
        base_explicit_cb = bool(getattr(base, "_explicit_compute_backend", False))
        base_explicit_cgp = bool(getattr(base, "_explicit_cuda_grad_precision", False))
        if not base_explicit_pp and "precision_policy" not in override_values:
            effective_kwargs["precision_policy"] = None
            sources["precision_policy"] = "default"
        if not base_explicit_impl and "implementation" not in override_values:
            effective_kwargs["implementation"] = None
            sources["implementation"] = "default"
        if not base_explicit_cb and "compute_backend" not in override_values:
            effective_kwargs["compute_backend"] = None
            sources["compute_backend"] = "default"
        if not base_explicit_cgp and "cuda_grad_precision" not in override_values:
            effective_kwargs["cuda_grad_precision"] = None
            sources["cuda_grad_precision"] = "default"
    else:
        base_explicit_pp = "precision_policy" in base_values and base_values["precision_policy"] is not None
        base_explicit_impl = "implementation" in base_values and base_values["implementation"] is not None
        base_explicit_cb = "compute_backend" in base_values and base_values["compute_backend"] is not None
        base_explicit_cgp = "cuda_grad_precision" in base_values and base_values["cuda_grad_precision"] is not None

    # Re-derive dependent execution fields uniformly across RunConfig and Mapping bases:
    # 1) Overriding precision_policy without overriding implementation:
    #    - Same tier -> KEEP explicit implementation (e.g., balanced_cuda stays balanced_cuda).
    #    - Cross tier -> reject if base explicitly pinned implementation (matches TOML/CLI),
    #      otherwise allow RunConfig to derive the default implementation for the new tier.
    if (
        "implementation" not in override_values
        and "precision_policy" in override_values
        and override_values["precision_policy"] is not None
    ):
        cur_impl = effective_kwargs.get("implementation")
        new_tier = override_values["precision_policy"].tier
        if cur_impl is not None and tier_for_implementation(cur_impl) != new_tier and not base_explicit_impl:
            effective_kwargs["implementation"] = None
    # 2) Overriding implementation without overriding precision_policy:
    #    - Cross tier -> clear base precision_policy so RunConfig derives the matching tier policy
    #      (matches TOML/CLI where overriding model.implementation supersedes base precision.tier).
    #    - Same tier -> keep base precision_policy knobs (e.g., use_glu_kernel).
    if (
        "precision_policy" not in override_values
        and "implementation" in override_values
        and override_values["implementation"] is not None
    ):
        cur_pp = effective_kwargs.get("precision_policy")
        ov_tier = tier_for_implementation(override_values["implementation"])
        if cur_pp is not None and cur_pp.tier != ov_tier:
            effective_kwargs["precision_policy"] = None
    # 3) Explicit base compute_backend is preserved across overrides (only derived compute_backend
    #    was cleared above to None so RunConfig re-derives it), matching Mapping/TOML/CLI semantics.

    effective_cfg = RunConfig(**effective_kwargs)
    effective_map = effective_cfg.to_mapping()
    config_digest = sha256_canonical_json(effective_map)

    resolved = ResolvedConfig(
        raw=freeze_json_value(raw_snapshot),
        effective=freeze_json_value(effective_map),
        sources=MappingProxyType(sources),
        precision_policy=effective_cfg.precision_policy,
        config_digest=config_digest,
        version=SCHEMA_VERSION,
    )
    return effective_cfg, resolved
