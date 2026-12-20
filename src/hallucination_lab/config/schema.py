"""Single authoritative configuration schema, defaults, and path-sanitization helpers.

Change any configuration default in ``_SCHEMA_LIST`` (exposed as ``CONFIG_SCHEMA``).
All TOML, CLI, and Python ``RunConfig`` entrypoints derive shared defaults here.
Dependencies: Python standard library and ``hallucination_lab.contracts`` only.
"""

from __future__ import annotations

import dataclasses
import json
import re
from types import MappingProxyType
from typing import Any, Final, Mapping

from hallucination_lab.contracts import (
    DEFAULT_IMPLEMENTATION,
    DEFAULT_PRECISION_TIER,
    ParameterSpec,
    PrecisionPolicy,
    SCHEMA_VERSION,
    freeze_json_value,
    resolve_execution_plan,
    thaw_json_value,
)

# Reference PrecisionPolicy and execution plan so precision.* and execution
# defaults in CONFIG_SCHEMA stay locked to contracts without duplication.
_DEFAULT_PRECISION_POLICY: Final[PrecisionPolicy] = PrecisionPolicy()
_DEFAULT_EXECUTION_PLAN: Final[Mapping[str, Any]] = resolve_execution_plan()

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
        default=_DEFAULT_EXECUTION_PLAN["execution_mode"],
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
        default=_DEFAULT_EXECUTION_PLAN["effective_compute_backend"],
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
        default=_DEFAULT_PRECISION_POLICY.param_dtype,
        constraints="one of {'float32', 'float64', 'bfloat16'}",
        description="DesignVars and gradient storage floating-point dtype.",
    ),
    ParameterSpec(
        path="precision.model_weights_storage_dtype",
        type_name="str",
        default=_DEFAULT_PRECISION_POLICY.model_weights_storage_dtype,
        constraints="one of {'native_mixed_bf16_fp32', 'float32', 'float64'}",
        description="On-device AF3 parameter storage dtype.",
    ),
    ParameterSpec(
        path="precision.model_compute_dtype",
        type_name="str",
        default=_DEFAULT_PRECISION_POLICY.model_compute_dtype,
        constraints="one of {'bfloat16', 'float32', 'float64'}",
        description="AF3 trunk internal compute dtype.",
    ),
    ParameterSpec(
        path="precision.output_dtype",
        type_name="str",
        default=_DEFAULT_PRECISION_POLICY.output_dtype,
        constraints="one of {'float32', 'float64', 'bfloat16'}",
        description="Distogram and auxiliary output floating-point dtype.",
    ),
    ParameterSpec(
        path="precision.loss_dtype",
        type_name="str",
        default=_DEFAULT_PRECISION_POLICY.loss_dtype,
        constraints="one of {'float32', 'float64', 'bfloat16'}",
        description="Scalar loss and term floating-point dtype.",
    ),
    ParameterSpec(
        path="precision.matmul_precision",
        type_name="str",
        default=_DEFAULT_PRECISION_POLICY.matmul_precision,
        constraints="one of {'default', 'highest'}",
        description="JAX default_matmul_precision setting for AF3 trunk.",
    ),
    ParameterSpec(
        path="precision.flash_attention_implementation",
        type_name="str",
        default=_DEFAULT_PRECISION_POLICY.flash_attention_implementation,
        constraints="one of {'triton', 'xla'}",
        description="AF3 flash attention kernel implementation.",
    ),
    ParameterSpec(
        path="precision.use_glu_kernel",
        type_name="bool",
        default=_DEFAULT_PRECISION_POLICY.use_glu_kernel,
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
        default=_DEFAULT_PRECISION_POLICY.index_dtype,
        constraints="== 'int32'",
        description="Integer index array dtype.",
    ),
    ParameterSpec(
        path="precision.mask_dtype",
        type_name="str",
        default=_DEFAULT_PRECISION_POLICY.mask_dtype,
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
    # [schedule] kind='constant' parameters (aligned with engine.schedule.constant_schedule)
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
    """Return a safe static diagnostic message for an invalid path value without echoing raw input."""
    if reason == "nul":
        return f"{field} must not contain NUL bytes."
    if reason == "encoding":
        return f"{field} contains characters not representable as an OS path."
    if reason == "empty":
        return f"{field} must be a non-empty path string."
    return f"{field} must be a valid path string or PathLike, got {type(val).__name__}."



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


def safe_schema_location(raw_field: str, *, fallback: str = "config") -> tuple[str, bool]:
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



_safe_schema_location = safe_schema_location

# ---------------------------------------------------------------------------
# Section-specific schema descriptors & default tree
# ---------------------------------------------------------------------------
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


_PROTEIN_CHAIN_KEYS: Final[frozenset[str]] = frozenset({
    "kind", "chain_id", "business_entity_id", "copy_index", "sequence", "length",
    "fixed_residues", "unpaired_msa", "unpaired_msa_path", "paired_msa", "paired_msa_path",
    "homolog_site_mask", "templates", "ptms",
})
_LIGAND_CHAIN_KEYS: Final[frozenset[str]] = frozenset({
    "kind", "chain_id", "business_entity_id", "copy_index",
    "ligand_kind", "ccd_ids", "smiles", "user_ccd_mmcif", "user_ccd_path", "description",
})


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
