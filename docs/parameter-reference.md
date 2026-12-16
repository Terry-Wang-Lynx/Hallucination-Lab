# Configuration Parameter Reference (`version = 1`)

[Back to README](../README.md) · [Getting Started](getting-started.md) · [API & CLI](api-and-cli.md) · [Batch Runtime](batch-runtime.md)

This reference covers the 225 entries in `hallucination_lab.config.CONFIG_SCHEMA` for `version = 1`. Use a UTF-8 TOML file or a Python dictionary.

Sections: [`eval`](#eval-9-parameters) (9) · [`loss`](#loss-5-parameters) (5) · [`model`](#model-11-parameters) (11) · [`optimizer`](#optimizer-21-parameters) (21) · [`precision`](#precision-11-parameters) (11) · [`problem`](#problem-61-parameters) (61) · [`run`](#run-5-parameters) (5) · [`schedule`](#schedule-101-parameters) (101) · [`version`](#version-1-parameter) (1)

## Schema keys vs. config paths

Several schema entries describe grouped variants or nested shapes rather than literal `--set` keys:

- `optimizer.<id>.params.*` → write under `[optimizer.params]`: built-in defaults live under `optimizer.hallucination_lab.adam.params.*` and `optimizer.hallucination_lab.sgd.params.*`. Select the optimizer with `optimizer.id`, then set parameters under `[optimizer.params]` or `--set optimizer.params.<key>=...`.
- `schedule.constant.*` and presets (`schedule.colabdesign_3stage.*`, `schedule.bindcraft2_3stage.*`, `schedule.switchcraft_4stage.*`) → write under `[schedule]`: choose the schedule with `schedule.kind` and place fields directly under `[schedule]` or `schedule.<key>` (for example `schedule.total_steps = 40` or `--set 'schedule.recycle_count=2'`), not `schedule.constant.total_steps`.
- `schedule.curve.*` → `ParamCurve` value shape: not a `[schedule.curve]` section. Write `{ curve = "linear", start = 1.0, end = 0.01 }` (or a sub-table) in any phase field that accepts a curve (`temperature`, `alpha`, `soft_weight`, `hard_weight`, `learning_rate`, `step_scale`, `recycle_count`).
- `[]` → TOML array-of-tables elements: paths such as `problem.states[].chains[]` or `schedule.phases[]` refer to fields inside `[[problem.states]]`, `[[problem.states.chains]]`, or `[[schedule.phases]]`. CLI `--set` does not accept `[]` subscripts; edit elements in TOML or replace the full list.

```toml
[optimizer]
id = "hallucination_lab.adam"
[optimizer.params]        # schema: optimizer.hallucination_lab.adam.params.*
learning_rate = 0.05      # CLI: --set 'optimizer.params.learning_rate=0.05'

[schedule]
kind = "constant"
total_steps = 20          # schema: schedule.constant.total_steps
recycle_count = 0         # CLI: --set 'schedule.recycle_count=0'
```

## Resolution rules

- Precedence: explicit overrides (`--set KEY=TOML_VAL` or `Request.overrides`) > base config file > schema defaults. Environment variables do not implicitly override config parameters.
- Relative paths: paths in a TOML file resolve relative to that file's parent directory. Inline mappings and single-task overrides resolve relative to `cwd` (or `inputs["base_dir"]`). In `batch` queues, request-level overrides resolve against each task's `base_dir` (see [batch-runtime.md](batch-runtime.md)).
- Resolved defaults vs. raw schema defaults:
  - When `precision.tier`, `model.implementation`, and `model.cuda_grad_precision` are all omitted, runs default to `precision.tier = "balanced"` (`balanced_cuda`, FP16/BF16 non-differentiable recycle prefix, TF32 differentiable final recycle, `model.execution_mode = "auto"`, `model.compute_backend = "pr2_m2"`).
  - With those three selectors omitted, resolution keeps the legacy `native` tier only when the config explicitly sets `model.compute_backend` (`native`, `pr2_m1`, or `pr2_m2`), sets `precision.model_compute_dtype` to a value other than `bfloat16`, or sets `precision.model_weights_storage_dtype` to `float64`.
  - The raw schema default for `recycle_grad_mode` in `schedule.*` is `'full'`. When `model.implementation` resolves to CUDA (`balanced_cuda` or `fast`) and `recycle_grad_mode` is omitted, resolution sets it to `'last_only'` across `phased` (`phases[]` and `terminal_spec`), `constant`, and preset schedules; non-CUDA implementations keep `'full'`.
- Immutability: parameters with `Immut. Override = yes` (such as `version`, `model.backend`, `problem.aa_alphabet`, and extension identity fields) cannot be changed by overrides.

## `eval` (9 parameters)

| Parameter | Type | Req | Nullable | Default | Unit | Immut. Override | Constraints | Description |
|---|---|---|---|---|---|---|---|---|
| `eval.atomic_feature_mode` | `str` | no | no | `'dynamic_argmax'` | — | no | one of {'dynamic_argmax', 'fixed_x'} | Frozen atomic feature strategy for pure-hard EvalProtocol. |
| `eval.loss` | `table` | no | yes | `None` | — | no | optional loss table; defaults to [loss] | Optional distinct pure-hard evaluation loss specification. |
| `eval.loss.comparability_scope` | `str` | no | yes | `None` | — | yes | non-empty string or null | Optional declared comparability scope verified against LossMetadata. |
| `eval.loss.direction` | `str` | no | yes | `None` | — | no | one of {'minimize', 'maximize'} or null | Optional declared evaluation direction verified against LossMetadata.direction. |
| `eval.loss.id` | `str` | yes | no | *(none)* | — | yes | non-empty string (required when [eval.loss] is set) | Explicit pure-hard evaluation Loss implementation identity. |
| `eval.loss.params` | `table` | no | no | `mappingproxy({})` | — | no | finite JSON-serializable parameter mapping | Explicit evaluation Loss parameters verified against LossMetadata.params. |
| `eval.loss.version` | `str` | yes | no | *(none)* | — | yes | non-empty string (required when [eval.loss] is set) | Explicit pure-hard evaluation Loss implementation version. |
| `eval.recycle_count` | `int` | no | no | `0` | `recycles` | no | int >= 0 | Frozen AF3 recycle count for pure-hard EvalProtocol. |
| `eval.rng_policy` | `str` | no | no | `'fixed'` | — | no | one of {'fixed', 'per_step'} | Deterministic RNG policy for pure-hard EvalProtocol. |

## `loss` (5 parameters)

| Parameter | Type | Req | Nullable | Default | Unit | Immut. Override | Constraints | Description |
|---|---|---|---|---|---|---|---|---|
| `loss.comparability_scope` | `str` | no | yes | `None` | — | yes | non-empty string or null | Optional declared comparability scope verified against LossMetadata. |
| `loss.direction` | `str` | no | yes | `None` | — | no | one of {'minimize', 'maximize'} (opt loss requires 'minimize') | Optional declared evaluation direction verified against LossMetadata.direction. |
| `loss.id` | `str` | yes | no | *(none)* | — | yes | non-empty string | Explicit optimization Loss implementation identity. |
| `loss.params` | `table` | no | no | `mappingproxy({})` | — | no | finite JSON-serializable parameter mapping | Explicit Loss parameters verified against LossMetadata.params. |
| `loss.version` | `str` | yes | no | *(none)* | — | yes | non-empty string | Explicit optimization Loss implementation version. |

## `model` (11 parameters)

| Parameter | Type | Req | Nullable | Default | Unit | Immut. Override | Constraints | Description |
|---|---|---|---|---|---|---|---|---|
| `model.backend` | `str` | no | no | `'af3'` | — | yes | == 'af3' | Model backend. This engine uses the AF3 trunk and distogram head. |
| `model.compute_backend` | `str` | no | no | `'pr2_m2'` | — | no | one of {'native', 'pr2_m1', 'pr2_m2'} | Advanced execution backend. native uses the reference path. pr2_m1 compiles feature preparation and postprocessing and caches static inputs. pr2_m2 also saves memory by recomputing MSA and template intermediates. Leave unset to derive the backend from the execution plan. |
| `model.cuda_grad_precision` | `str` | no | yes | `None` | — | no | one of {'bf16', 'tf32', 'fp32'} or null (CUDA implementations only) | Set both forward and backward precision on the differentiable final CUDA pass. Defaults to tf32 for balanced_cuda and bf16 for fast. Omit this option for native or balanced_jax. |
| `model.execution_mode` | `str` | no | no | `'auto'` | — | no | one of {'auto', 'speed', 'memory'} | For accelerated runs, auto uses a joint backward pass for up to two states and two_pass for three or more. Speed mode favors a joint pass. Memory mode uses two_pass for multiple states. Native records the setting without changing computation. |
| `model.implementation` | `str` | no | no | `'balanced_cuda'` | — | no | one of {'native', 'balanced_jax', 'balanced_cuda', 'fast'} | Choose the model implementation independently of execution_mode. By default the balanced tier uses balanced_cuda, with FP16/BF16 for prefix passes and TF32 on the final pass. Other options are native (AF3 reference), balanced_jax (JAX/XLA) and fast (FP8 prefix, BF16 final pass). |
| `model.model_name` | `str` | no | yes | `None` | — | yes | non-empty string or null | Optional AF3 model name when weights_path is a directory. |
| `model.msa_sampling` | `str` | no | no | `'af3'` | — | no | one of {'af3', 'fixed'} | Background MSA row selection strategy: official per-recycle AF3 sampling ('af3') or deterministic fixed per-state selection ('fixed'). |
| `model.num_msa` | `int` | no | no | `1024` | `sequences` | no | int >= 1 | AF3 Evoformer MSA sampling budget (must satisfy msa_bucket >= num_msa). |
| `model.remat_pairformer` | `bool` | no | no | `True` | — | no | bool | Enable gradient checkpointing (rematerialization) across Pairformer blocks. |
| `model.remat_recycle` | `bool` | no | no | `True` | — | no | bool | Enable gradient checkpointing across AF3 recycle iterations. |
| `model.weights_path` | `path` | no | yes | `None` | — | no | readable path to official af3.bin / af3.bin.zst or weights dir | Path to official AF3 weights (resolved relative to config source). *(path)* |

## `optimizer` (21 parameters)

| Parameter | Type | Req | Nullable | Default | Unit | Immut. Override | Constraints | Description |
|---|---|---|---|---|---|---|---|---|
| `optimizer.hallucination_lab.adam.params.b1` | `float` | no | no | `0.9` | — | no | finite float in [0, 1) | Adam first-moment exponential decay rate. |
| `optimizer.hallucination_lab.adam.params.b2` | `float` | no | no | `0.999` | — | no | finite float in [0, 1) | Adam second-moment exponential decay rate. |
| `optimizer.hallucination_lab.adam.params.decoupled_weight_decay` | `bool` | no | no | `False` | — | no | bool | Apply AdamW decoupled weight decay instead of L2 penalty. |
| `optimizer.hallucination_lab.adam.params.eps` | `float` | no | no | `1e-08` | — | no | finite float > 0 | Adam numerical stability epsilon. |
| `optimizer.hallucination_lab.adam.params.grad_norm_eps` | `float` | no | no | `1e-07` | — | no | finite float > 0 | Numerical denominator epsilon for sequence gradient normalization. |
| `optimizer.hallucination_lab.adam.params.learning_rate` | `float` | no | no | `0.1` | — | no | finite float >= 0 | Base Adam step size. |
| `optimizer.hallucination_lab.adam.params.norm_seq_grad` | `bool` | no | no | `False` | — | no | bool | Normalize sequence gradients before Adam moment updates. |
| `optimizer.hallucination_lab.adam.params.norm_seq_grad_scope` | `str` | no | no | `'per_var'` | — | no | one of {'per_var', 'global'} | Reduction scope for sequence gradient normalization. |
| `optimizer.hallucination_lab.adam.params.weight_decay` | `float` | no | no | `0.0` | — | no | finite float >= 0 | Weight decay coefficient. |
| `optimizer.hallucination_lab.sgd.params.grad_norm_eps` | `float` | no | no | `1e-07` | — | no | finite float > 0 | Numerical denominator epsilon for sequence gradient normalization. |
| `optimizer.hallucination_lab.sgd.params.learning_rate` | `float` | no | no | `0.1` | — | no | finite float >= 0 | Base SGD step size. |
| `optimizer.hallucination_lab.sgd.params.momentum` | `float` | no | no | `0.0` | — | no | finite float in [0, 1) | SGD heavy-ball momentum coefficient. |
| `optimizer.hallucination_lab.sgd.params.nesterov` | `bool` | no | no | `False` | — | no | bool (requires momentum > 0 when true) | Enable Nesterov accelerated gradient. |
| `optimizer.hallucination_lab.sgd.params.norm_seq_grad` | `bool` | no | no | `False` | — | no | bool | Normalize sequence gradients by sqrt(eff_L) / (\|\|g\|\|_2 + eps). |
| `optimizer.hallucination_lab.sgd.params.norm_seq_grad_scope` | `str` | no | no | `'per_var'` | — | no | one of {'per_var', 'global'} | Reduction scope for sequence gradient normalization. |
| `optimizer.hallucination_lab.sgd.params.weight_decay` | `float` | no | no | `0.0` | — | no | finite float >= 0 | L2 weight decay coefficient. |
| `optimizer.id` | `str` | no | no | `'hallucination_lab.adam'` | — | yes | non-empty string | Explicit Optimizer implementation identity. |
| `optimizer.params` | `table` | no | no | `mappingproxy({})` | — | no | finite JSON-serializable parameter mapping | Explicit Optimizer parameters verified against OptimizerMetadata.params. |
| `optimizer.restore_compatibility` | `str` | no | yes | `None` | — | yes | non-empty string or null | Optional declared Optimizer restore_compatibility verified against OptimizerMetadata. |
| `optimizer.state_version` | `int` | no | yes | `None` | — | yes | int >= 1 or null | Optional declared Optimizer state_version verified against OptimizerMetadata. |
| `optimizer.version` | `str` | no | no | `'1.0.0'` | — | yes | non-empty string | Explicit Optimizer implementation version. |

## `precision` (11 parameters)

| Parameter | Type | Req | Nullable | Default | Unit | Immut. Override | Constraints | Description |
|---|---|---|---|---|---|---|---|---|
| `precision.flash_attention_implementation` | `str` | no | no | `'triton'` | — | no | one of {'triton', 'xla'} | AF3 flash attention kernel implementation. |
| `precision.index_dtype` | `str` | no | no | `'int32'` | — | no | == 'int32' | Integer index array dtype. |
| `precision.loss_dtype` | `str` | no | no | `'float32'` | — | no | one of {'float32', 'float64', 'bfloat16'} | Scalar loss and term floating-point dtype. |
| `precision.mask_dtype` | `str` | no | no | `'bool'` | — | no | == 'bool' | Boolean mask array dtype. |
| `precision.matmul_precision` | `str` | no | no | `'default'` | — | no | one of {'default', 'highest'} | JAX default_matmul_precision setting for AF3 trunk. |
| `precision.model_compute_dtype` | `str` | no | no | `'bfloat16'` | — | no | one of {'bfloat16', 'float32', 'float64'} | AF3 trunk internal compute dtype. |
| `precision.model_weights_storage_dtype` | `str` | no | no | `'native_mixed_bf16_fp32'` | — | no | one of {'native_mixed_bf16_fp32', 'float32', 'float64'} | On-device AF3 parameter storage dtype. |
| `precision.output_dtype` | `str` | no | no | `'float32'` | — | no | one of {'float32', 'float64', 'bfloat16'} | Distogram and auxiliary output floating-point dtype. |
| `precision.param_dtype` | `str` | no | no | `'float32'` | — | no | one of {'float32', 'float64', 'bfloat16'} | DesignVars and gradient storage floating-point dtype. |
| `precision.tier` | `str` | no | no | `'balanced'` | — | no | one of {'native', 'balanced', 'fast'} | Select balanced (default), native or fast. Balanced uses balanced_cuda by default and stores design variables, losses and optimizer state in FP32. Native keeps the AF3 reference path. Fast uses an FP8 prefix and defaults to BF16 for the final pass. |
| `precision.use_glu_kernel` | `bool` | no | no | `True` | — | no | bool | Enable AF3 Evoformer.Config exposed fused GLU kernel switches (pairformer/msa_stack/template; does not alter official atom_cross_att_encoder transition_block fixed use_glu_kernel=True with tokamax default dispatch, independent of model_compute_dtype). |

## `problem` (61 parameters)

| Parameter | Type | Req | Nullable | Default | Unit | Immut. Override | Constraints | Description |
|---|---|---|---|---|---|---|---|---|
| `problem.aa_alphabet` | `list[str]` | no | no | `('A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V')` | — | yes | bijection of the 20 standard amino-acid letters | Explicit 20-AA channel ordering bound into DesignSpace and snapshots. |
| `problem.design_vars` | `table` | no | no | `mappingproxy({})` | `residues` | no | mapping var_id -> positive int length | Global editable design variable lengths. |
| `problem.init_mode` | `str` | no | no | `'random'` | — | no | one of {'random', 'sequence', 'explicit'} | Initial DesignVars construction strategy. |
| `problem.init_sequence_logit` | `float` | no | no | `5.0` | `logits` | no | finite float | Initial logit amplitude on starting amino acids when init_mode='sequence'. |
| `problem.init_sequences` | `table` | no | yes | `None` | — | no | mapping var_id -> standard 20-AA string | Optional explicit starting sequences per design variable. |
| `problem.init_std` | `float` | no | no | `0.01` | `logits` | no | finite float >= 0 | Gaussian standard deviation when init_mode='random'. |
| `problem.init_vars` | `table` | no | yes | `None` | — | no | mapping var_id -> (L_v, 20) finite float array (mutually exclusive with init_vars_path) | Explicit starting logits tensor per design variable. |
| `problem.init_vars_path` | `path` | no | yes | `None` | — | no | readable .npz/.json file (mutually exclusive with init_vars) | Path to file holding explicit starting logits per design variable. *(path)* |
| `problem.states` | `list[table]` | yes | no | *(none)* | — | no | non-empty list of state specifications with chains, MSA, templates, ligands, bindings | Single-state or multistate problem definitions. |
| `problem.states[].bonded_atom_pairs` | `list` | no | no | `()` | — | no | list of [[chain_id, res_id>=1, atom_name], [chain_id, res_id>=1, atom_name]] pairs | Optional covalent bonded atom pairs. |
| `problem.states[].chains` | `list[table]` | yes | no | *(none)* | — | no | non-empty list of protein or ligand chain tables | Ordered chains belonging to this state. |
| `problem.states[].chains[].business_entity_id` | `str` | no | yes | `None` | — | no | non-empty string or null | Optional logical entity identifier grouping homomer copies. |
| `problem.states[].chains[].ccd_ids` | `list[str]` | no | no | `()` | — | no | non-empty list of CCD codes for ccd/user_ccd; empty for smiles | Chemical Component Dictionary identifiers for a ligand chain. |
| `problem.states[].chains[].chain_id` | `str` | yes | no | *(none)* | — | no | non-empty string unique within state | Chain identifier within the state. |
| `problem.states[].chains[].copy_index` | `int` | no | no | `1` | — | no | int >= 1 | 1-based copy index for identical-sequence entity copies. |
| `problem.states[].chains[].description` | `str` | no | yes | `None` | — | no | non-empty string or null | Optional human-readable ligand description. |
| `problem.states[].chains[].fixed_residues` | `table` | no | yes | `None` | — | no | mapping 0-based residue index -> standard 20-AA letter, or null | Explicit fixed residue identities for partially designed chains. |
| `problem.states[].chains[].homolog_site_mask` | `list[bool]` | no | yes | `None` | — | no | list[bool] of chain length, or null | Per-residue boolean mask controlling homolog MSA site coverage independently of editability. |
| `problem.states[].chains[].kind` | `str` | yes | no | *(none)* | — | no | one of {'protein', 'ligand'} | Specify a protein chain or a supplied ligand. |
| `problem.states[].chains[].length` | `int` | no | yes | `None` | `residues` | no | int >= 1 or null (must match len(sequence) if both provided) | Protein chain length in residues. |
| `problem.states[].chains[].ligand_kind` | `str` | yes | no | *(none)* | — | no | one of {'ccd', 'smiles', 'user_ccd'} (required for ligand chains) | Ligand definition kind. |
| `problem.states[].chains[].paired_msa` | `str` | no | no | `''` | — | no | A3M text (mutually exclusive with paired_msa_path) | Inline paired MSA in A3M format. |
| `problem.states[].chains[].paired_msa_path` | `path` | no | yes | `None` | — | no | readable path or null (mutually exclusive with paired_msa) | Path to paired MSA A3M file. *(path)* |
| `problem.states[].chains[].ptms` | `list` | no | no | `()` | — | no | must be an empty list | Post-translational modifications are unsupported. |
| `problem.states[].chains[].sequence` | `str` | no | yes | `None` | — | no | standard 20-AA string or null (protein requires sequence or length) | Protein chain sequence (standard 20 amino acids). |
| `problem.states[].chains[].smiles` | `str` | no | yes | `None` | — | no | non-empty SMILES string for ligand_kind='smiles'; null for ccd | SMILES definition for a ligand chain. |
| `problem.states[].chains[].templates` | `list[table]` | no | no | `()` | — | no | list of TemplateInputSpec tables | Custom structural templates for this protein chain. |
| `problem.states[].chains[].templates[].mmcif` | `str` | no | yes | `None` | — | no | non-empty mmCIF text (mutually exclusive with mmcif_path) | Inline template structure mmCIF. |
| `problem.states[].chains[].templates[].mmcif_path` | `path` | no | yes | `None` | — | no | readable mmCIF path (mutually exclusive with mmcif) | Path to template structure mmCIF file. *(path)* |
| `problem.states[].chains[].templates[].query_indices` | `list[int]` | no | yes | `None` | `residue_index` | no | unique non-negative ints equal-length with template_indices | 0-based query residue indices aligned to template_indices. |
| `problem.states[].chains[].templates[].query_to_template_map` | `table` | no | yes | `None` | — | no | mapping 0-based query_index -> 0-based template_index (mutually exclusive with index lists) | Explicit residue mapping from query chain to template chain. |
| `problem.states[].chains[].templates[].template_indices` | `list[int]` | no | yes | `None` | `residue_index` | no | non-negative ints equal-length with query_indices | 0-based template residue indices aligned to query_indices. |
| `problem.states[].chains[].unpaired_msa` | `str` | no | no | `''` | — | no | A3M text (mutually exclusive with unpaired_msa_path) | Inline unpaired MSA in A3M format. |
| `problem.states[].chains[].unpaired_msa_path` | `path` | no | yes | `None` | — | no | readable path or null (mutually exclusive with unpaired_msa) | Path to unpaired MSA A3M file. *(path)* |
| `problem.states[].chains[].user_ccd_mmcif` | `str` | no | yes | `None` | — | no | non-empty mmCIF string or null (mutually exclusive with user_ccd_path) | Inline userCCD mmCIF for ligand_kind='user_ccd'. |
| `problem.states[].chains[].user_ccd_path` | `path` | no | yes | `None` | — | no | readable file path or null (mutually exclusive with user_ccd_mmcif) | Path to userCCD mmCIF for ligand_kind='user_ccd'. *(path)* |
| `problem.states[].conformer_max_iterations` | `int` | no | yes | `None` | `iterations` | no | int >= 1 or null | Optional RDKit conformer generation iteration cap for ligands. |
| `problem.states[].design_bindings` | `list[table]` | no | no | `()` | — | no | list of DesignBinding mappings from design_vars to protein residues | Editable variable-to-residue bindings for this state. |
| `problem.states[].design_bindings[].chain_id` | `str` | yes | no | *(none)* | — | no | non-empty string matching a protein chain_id in the state | Target protein chain identifier. |
| `problem.states[].design_bindings[].residue_indices` | `list[int]` | yes | no | *(none)* | `residue_index` | no | non-empty list of unique int >= 0 matching len(var_indices) | 0-based target residue indices within the protein chain. |
| `problem.states[].design_bindings[].var_id` | `str` | yes | no | *(none)* | — | no | non-empty string matching a key in problem.design_vars | Source design variable identifier. |
| `problem.states[].design_bindings[].var_indices` | `list[int]` | yes | no | *(none)* | `slot_index` | no | non-empty list of int >= 0 matching len(residue_indices) | 0-based source slot indices within the design variable. |
| `problem.states[].drop_ligand_leaving_atoms` | `bool` | no | no | `True` | — | no | bool | Drop leaving atoms on covalently bonded ligands per AF3 conventions. |
| `problem.states[].feature_seed` | `int` | no | yes | `None` | — | no | 0 <= int <= 2**32 - 1, or null | Optional deterministic seed for state feature generation. |
| `problem.states[].fix_standalone_glycans` | `bool` | no | no | `False` | — | no | bool | Apply AF3 standalone glycan fixups. |
| `problem.states[].max_paired_sequence_per_species` | `int` | no | no | `600` | `sequences` | no | int >= 1 | Maximum paired MSA rows retained per species. |
| `problem.states[].max_templates` | `int` | no | no | `4` | `templates` | no | int >= 0 | Maximum number of structural templates per protein chain. |
| `problem.states[].msa_crop_size` | `int` | no | no | `16384` | `sequences` | no | int >= 1 | AF3 MSA crop budget per state. |
| `problem.states[].need_msa_pairing` | `bool` | no | yes | `None` | — | no | bool or null (auto-inferred by AF3 input pipeline) | Override whether cross-chain MSA pairing is enabled for this state. |
| `problem.states[].ref_max_modified_date` | `str` | no | yes | `None` | `ISO-8601 date` | no | YYYY-MM-DD ISO date string or null | Optional reference structure max modified date cutoff. |
| `problem.states[].reference_structures` | `table` | no | no | `mappingproxy({})` | — | no | mapping ref_name -> ReferenceStructure table (never enters model template channel) | Optional external comparison reference structures for Loss evaluation. |
| `problem.states[].reference_structures.<name>.atom_mask` | `list` | no | yes | `None` | — | no | finite boolean/numeric mask (required when coordinates is inline) | Valid-atom mask for reference structure coordinates. |
| `problem.states[].reference_structures.<name>.coordinates` | `list` | no | yes | `None` | `angstrom` | no | finite nested float array (mutually exclusive with coordinates_path) | Inline reference atomic coordinates. |
| `problem.states[].reference_structures.<name>.coordinates_path` | `path` | no | yes | `None` | — | no | readable file path (mutually exclusive with coordinates) | Path to external reference coordinates file. *(path)* |
| `problem.states[].reference_structures.<name>.metadata` | `table` | no | no | `mappingproxy({})` | — | no | finite JSON-serializable metadata mapping | Arbitrary finite metadata describing the reference structure. |
| `problem.states[].reference_structures.<name>.token_indices` | `list[int]` | no | yes | `None` | `token_index` | no | list of int >= 0, or null | Optional token indices associated with reference coordinates. |
| `problem.states[].resolve_msa_overlaps` | `bool` | no | no | `True` | — | no | bool | Resolve overlapping query/homolog rows during AF3 MSA construction. |
| `problem.states[].state_id` | `str` | yes | no | *(none)* | — | no | non-empty string unique within problem.states | Unique state identifier. |
| `problem.states[].token_buckets` | `list[int]` | no | yes | `None` | `tokens` | no | strictly increasing list of int >= 1, or null | Optional explicit AF3 token padding bucket sizes. |
| `problem.states[].user_ccd_mmcif` | `str` | no | yes | `None` | — | no | non-empty mmCIF text or null (mutually exclusive with user_ccd_path) | Inline custom chemical component dictionary (userCCD) mmCIF. |
| `problem.states[].user_ccd_path` | `path` | no | yes | `None` | — | no | readable file path or null (mutually exclusive with user_ccd_mmcif) | Path to custom userCCD mmCIF file. *(path)* |

## `run` (5 parameters)

| Parameter | Type | Req | Nullable | Default | Unit | Immut. Override | Constraints | Description |
|---|---|---|---|---|---|---|---|---|
| `run.eval_seed` | `int` | no | yes | `None` | — | no | integer or null (defaults to run.root_seed) | Deterministic PRNG seed for pure-hard EvalProtocol evaluations. |
| `run.retain_distograms` | `bool` | no | no | `True` | — | no | bool (must be true for persistent run) | Retain and persist per-state Distogram outputs for confirmed candidates. |
| `run.return_aux_embeddings` | `bool` | no | no | `False` | — | no | bool | Expose differentiable AF3 trunk single/pair embeddings to Loss. |
| `run.root_seed` | `int` | no | no | `0` | — | no | integer | Deterministic root PRNG seed for initialization and optimization steps. |
| `run.vjp_mode` | `str` | no | no | `'auto'` | — | no | one of {'auto', 'joint', 'two_pass'} | Multistate reverse-mode VJP execution strategy. |

## `schedule` (101 parameters)

| Parameter | Type | Req | Nullable | Default | Unit | Immut. Override | Constraints | Description |
|---|---|---|---|---|---|---|---|---|
| `schedule.adaptive_plateau` | `table` | no | yes | `None` | — | no | optional causal AdaptivePlateauSchedule wrapper settings | Optional adaptive learning-rate plateau decay wrapper. |
| `schedule.adaptive_plateau.decay_factor` | `float` | no | no | `0.5` | — | no | finite float in (0, 1] | Multiplicative learning-rate decay factor on plateau. |
| `schedule.adaptive_plateau.enabled` | `bool` | no | no | `True` | — | no | bool | Enable causal AdaptivePlateauSchedule learning-rate decay. |
| `schedule.adaptive_plateau.min_delta` | `float` | no | no | `1e-06` | — | no | finite float >= 0 | Minimum optimization loss improvement required to reset plateau counter. |
| `schedule.adaptive_plateau.min_lr_multiplier` | `float` | no | no | `0.05` | — | no | finite float in (0, 1] | Lower bound on cumulative plateau learning-rate multiplier. |
| `schedule.adaptive_plateau.patience` | `int` | no | no | `3` | `steps` | no | int >= 1 | Consecutive non-improving steps before decaying learning rate. |
| `schedule.bindcraft2_3stage.aa_bias` | `list\|table` | no | yes | `None` | `logits` | no | finite 20-AA bias vector (20,) or per-var mapping {var_id: (L_v, 20)}, or null | Optional per-amino-acid logit bias. |
| `schedule.bindcraft2_3stage.allowed_aa_mask` | `table` | no | yes | `None` | — | no | per-var mapping {var_id: boolean (L_v, 20) mask} (>=1 True/row), or null | Optional allowed amino-acid mask. |
| `schedule.bindcraft2_3stage.alpha` | `float` | no | no | `2.0` | — | no | finite float > 0 | Logits scaling factor alpha. |
| `schedule.bindcraft2_3stage.anneal_iters` | `int` | no | no | `45` | `steps` | no | int >= 0 | Stage-2 temperature annealing iterations. |
| `schedule.bindcraft2_3stage.atomic_feature_mode` | `str` | no | no | `'dynamic_argmax'` | — | no | one of {'dynamic_argmax', 'fixed_x'} | Atomic feature strategy. |
| `schedule.bindcraft2_3stage.end_temperature` | `float` | no | no | `0.01` | — | no | finite float > 0 | Final annealed temperature. |
| `schedule.bindcraft2_3stage.hard_iters` | `int` | no | no | `15` | `steps` | no | int >= 0 | Stage-3 hard STE iterations. |
| `schedule.bindcraft2_3stage.learning_rate` | `float` | no | no | `0.1` | — | no | finite float >= 0 | Base learning rate. |
| `schedule.bindcraft2_3stage.logit_iters` | `int` | no | no | `75` | `steps` | no | int >= 0 | Stage-1 logits transition iterations. |
| `schedule.bindcraft2_3stage.recycle_count` | `int` | no | no | `0` | `recycles` | no | int >= 0 | AF3 recycle count. |
| `schedule.bindcraft2_3stage.recycle_grad_mode` | `str` | no | no | `'full'` | — | no | one of {'full', 'last_only'} | Recycle differentiation strategy. |
| `schedule.colabdesign_3stage.aa_bias` | `list\|table` | no | yes | `None` | `logits` | no | finite 20-AA bias vector (20,) or per-var mapping {var_id: (L_v, 20)}, or null | Optional per-amino-acid logit bias. |
| `schedule.colabdesign_3stage.allowed_aa_mask` | `table` | no | yes | `None` | — | no | per-var mapping {var_id: boolean (L_v, 20) mask} (>=1 True/row), or null | Optional allowed amino-acid mask. |
| `schedule.colabdesign_3stage.alpha` | `float` | no | no | `2.0` | — | no | finite float > 0 | Logits scaling factor alpha. |
| `schedule.colabdesign_3stage.atomic_feature_mode` | `str` | no | no | `'dynamic_argmax'` | — | no | one of {'dynamic_argmax', 'fixed_x'} | Atomic feature strategy. |
| `schedule.colabdesign_3stage.end_temperature` | `float` | no | no | `0.01` | — | no | finite float > 0 | Final annealed softmax temperature. |
| `schedule.colabdesign_3stage.hard_iters` | `int` | no | no | `10` | `steps` | no | int >= 0 | Stage-3 hard STE refinement iterations. |
| `schedule.colabdesign_3stage.learning_rate` | `float` | no | no | `0.1` | — | no | finite float >= 0 | Base learning rate across preset stages. |
| `schedule.colabdesign_3stage.pssm_hard` | `bool` | no | no | `False` | — | no | bool | Use hard_ste instead of pseudo for MSA profile channel. |
| `schedule.colabdesign_3stage.ramp_recycles` | `bool` | no | no | `False` | — | no | bool | Linearly ramp recycles during Stage 1. |
| `schedule.colabdesign_3stage.recycle_count` | `int` | no | no | `0` | `recycles` | no | int >= 0 | Target AF3 recycle count. |
| `schedule.colabdesign_3stage.recycle_grad_mode` | `str` | no | no | `'full'` | — | no | one of {'full', 'last_only'} | Recycle differentiation strategy. |
| `schedule.colabdesign_3stage.soft_iters` | `int` | no | no | `300` | `steps` | no | int >= 0 | Stage-1 logits-to-soft transition iterations. |
| `schedule.colabdesign_3stage.temp_iters` | `int` | no | no | `100` | `steps` | no | int >= 0 | Stage-2 temperature annealing iterations. |
| `schedule.constant.aa_bias` | `list\|table` | no | yes | `None` | `logits` | no | finite 20-AA bias vector (20,) or per-var mapping {var_id: (L_v, 20)}, or null | Optional per-amino-acid logit bias. |
| `schedule.constant.allowed_aa_mask` | `table` | no | yes | `None` | — | no | per-var mapping {var_id: boolean (L_v, 20) mask} (>=1 True/row), or null | Optional allowed amino-acid mask. |
| `schedule.constant.alpha` | `float` | no | no | `2.0` | — | no | finite float > 0 | Fixed logits scaling factor alpha. |
| `schedule.constant.atomic_feature_mode` | `str` | no | no | `'dynamic_argmax'` | — | no | one of {'dynamic_argmax', 'fixed_x'} | Fixed atomic feature strategy. |
| `schedule.constant.bias_placement` | `str` | no | no | `'pre_temp'` | — | no | one of {'pre_temp', 'post_temp'} | Placement of aa_bias relative to temperature scaling. |
| `schedule.constant.discrete_projection_mode` | `str` | no | no | `'logits_argmax'` | — | no | one of {'logits_argmax', 'probs_argmax'} | Discrete projection rule. |
| `schedule.constant.hard_weight` | `float` | no | no | `0.0` | — | no | finite float in [0, 1] | Fixed hard sequence weight. |
| `schedule.constant.learning_rate` | `float` | no | yes | `None` | — | no | finite float >= 0 or null | Optional fixed learning rate override. |
| `schedule.constant.logits_mask_zero` | `bool` | no | no | `True` | — | no | bool | Zero disallowed amino-acid logits. |
| `schedule.constant.loss_params` | `table` | no | no | `mappingproxy({})` | — | no | finite JSON-serializable mapping | Constant auxiliary loss schedule parameters. |
| `schedule.constant.mode` | `str` | no | no | `'soft'` | — | no | one of {'logits', 'soft', 'hard'} | Fixed sequence representation mode for constant schedule. |
| `schedule.constant.msa_query_grad` | `bool` | no | no | `True` | — | no | bool | Allow gradients through MSA query channel. |
| `schedule.constant.msa_query_source` | `str` | no | no | `'pseudo'` | — | no | one of {'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'} | MSA query channel source. |
| `schedule.constant.opt_params` | `table` | no | no | `mappingproxy({})` | — | no | finite JSON-serializable mapping | Constant auxiliary optimizer schedule parameters. |
| `schedule.constant.phase_id` | `str` | no | no | `'constant'` | — | no | non-empty string | Phase identifier for constant schedule. |
| `schedule.constant.profile_grad` | `bool` | no | no | `True` | — | no | bool | Allow gradients through MSA profile channel. |
| `schedule.constant.profile_source` | `str` | no | no | `'pseudo'` | — | no | one of {'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'} | MSA profile channel source. |
| `schedule.constant.recycle_count` | `int` | no | no | `0` | `recycles` | no | int >= 0 | Fixed AF3 recycle count. |
| `schedule.constant.recycle_grad_mode` | `str` | no | no | `'full'` | — | no | one of {'full', 'last_only'} | Fixed recycle differentiation strategy. |
| `schedule.constant.soft_weight` | `float` | no | no | `1.0` | — | no | finite float in [0, 1] | Fixed soft sequence weight. |
| `schedule.constant.ste_backend` | `str` | no | no | `'softmax'` | — | no | one of {'softmax', 'identity', 'none'} | Straight-through estimator gradient backend. |
| `schedule.constant.temperature` | `float` | no | no | `1.0` | — | no | finite float > 0 | Fixed softmax temperature. |
| `schedule.constant.token_seq_source` | `str` | no | no | `'pseudo'` | — | no | one of {'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'} | Token sequence channel source. |
| `schedule.constant.total_steps` | `int` | yes | no | *(none)* | `steps` | no | int >= 0 | Total number of optimization update steps for constant schedule. |
| `schedule.curve.curve` | `str` | no | no | `'linear'` | — | no | one of {'constant', 'linear', 'quadratic_decay', 'cosine', 'exponential'} | Interpolation curve shape. |
| `schedule.curve.end` | `float` | no | yes | `None` | — | no | finite real number respecting host parameter bounds (defaults to start) | Ending value of a ParamCurve. |
| `schedule.curve.endpoint_convention` | `str` | no | no | `'zero_to_one'` | — | no | one of {'zero_to_one', 'colabdesign_1based', 'switchcraft_0based'} | Progress endpoint normalization convention. |
| `schedule.curve.start` | `float` | yes | no | *(none)* | — | no | finite real number respecting host parameter bounds | Starting value of a ParamCurve. |
| `schedule.kind` | `str` | no | no | `'phased'` | — | no | one of {'phased', 'constant', 'colabdesign_3stage', 'bindcraft2_3stage', 'switchcraft_4stage'} | Optimization schedule specification kind. |
| `schedule.phases` | `list[table]` | no | no | `()` | — | no | list of SchedulePhaseSpec tables (when kind='phased') | Ordered optimization phases defining representation, atomic mode, recycle, and curves. |
| `schedule.phases[].aa_bias` | `list\|table` | no | yes | `None` | `logits` | no | finite 20-AA bias vector (20,) or per-var mapping {var_id: (L_v, 20)}, or null | Optional per-amino-acid logit bias. |
| `schedule.phases[].allowed_aa_mask` | `table` | no | yes | `None` | — | no | per-var mapping {var_id: boolean (L_v, 20) mask} (>=1 True/row), or null | Optional per-variable allowed amino-acid mask. |
| `schedule.phases[].alpha` | `float\|curve` | no | no | `2.0` | — | no | finite float > 0 or ParamCurve table | Logits scaling factor alpha. |
| `schedule.phases[].atomic_feature_mode` | `str` | no | no | `'dynamic_argmax'` | — | no | one of {'dynamic_argmax', 'fixed_x'} | Atomic feature strategy for this phase. |
| `schedule.phases[].bias_placement` | `str` | no | no | `'pre_temp'` | — | no | one of {'pre_temp', 'post_temp'} | Whether aa_bias is applied before or after temperature scaling. |
| `schedule.phases[].discrete_projection_mode` | `str` | no | no | `'logits_argmax'` | — | no | one of {'logits_argmax', 'probs_argmax'} | Discrete projection rule producing hard_aa_ids. |
| `schedule.phases[].hard_weight` | `float\|curve` | no | no | `0.0` | — | no | finite float in [0, 1] or ParamCurve table | Hard sequence straight-through interpolation weight. |
| `schedule.phases[].learning_rate` | `float\|curve` | no | yes | `None` | — | no | finite float >= 0, ParamCurve table, or null (uses optimizer default) | Optional phase-specific learning rate or curve. |
| `schedule.phases[].logits_mask_zero` | `bool` | no | no | `True` | — | no | bool | Zero out disallowed amino-acid channels in continuous logits. |
| `schedule.phases[].loss_params` | `table` | no | no | `mappingproxy({})` | — | no | finite JSON-serializable mapping | Phase-specific auxiliary loss schedule parameters. |
| `schedule.phases[].mode` | `str` | no | no | `'auto'` | — | no | one of {'auto', 'logits', 'soft', 'hard'} | Sequence representation mode for this phase. |
| `schedule.phases[].msa_query_grad` | `bool` | no | no | `True` | — | no | bool | Allow gradient flow through MSA query channel. |
| `schedule.phases[].msa_query_source` | `str` | no | no | `'pseudo'` | — | no | one of {'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'} | Sequence tensor source injected into MSA query channel. |
| `schedule.phases[].opt_params` | `table` | no | no | `mappingproxy({})` | — | no | finite JSON-serializable mapping | Phase-specific auxiliary optimizer schedule parameters. |
| `schedule.phases[].phase_id` | `str` | yes | no | *(none)* | — | no | non-empty string | Identifier for an optimization schedule phase. |
| `schedule.phases[].profile_grad` | `bool` | no | no | `True` | — | no | bool | Allow gradient flow through MSA profile channel. |
| `schedule.phases[].profile_source` | `str` | no | no | `'pseudo'` | — | no | one of {'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'} | Sequence tensor source injected into MSA profile channel. |
| `schedule.phases[].recycle_count` | `int\|curve` | no | no | `0` | `recycles` | no | int >= 0 or ParamCurve table with values >= 0 | Number of AF3 recycles in this phase. |
| `schedule.phases[].recycle_grad_mode` | `str` | no | no | `'full'` | — | no | one of {'full', 'last_only'} | Differentiation strategy across AF3 recycles (CUDA implementations resolve omitted default to 'last_only'; non-CUDA keeps 'full'). |
| `schedule.phases[].soft_weight` | `float\|curve` | no | no | `1.0` | — | no | finite float in [0, 1] or ParamCurve table | Soft sequence interpolation weight. |
| `schedule.phases[].ste_backend` | `str` | no | no | `'softmax'` | — | no | one of {'softmax', 'identity', 'none'} | Straight-through estimator gradient backend for hard mode. |
| `schedule.phases[].step_scale` | `float\|curve` | no | no | `1.0` | — | no | finite float >= 0 or ParamCurve table | Multiplicative learning-rate step scale. |
| `schedule.phases[].steps` | `int` | no | no | `1` | `steps` | no | int >= 1 | Number of optimization update steps in this phase. |
| `schedule.phases[].temp_lr_scaling` | `bool` | no | no | `False` | — | no | bool | Scale learning rate by active temperature. |
| `schedule.phases[].temperature` | `float\|curve` | no | no | `1.0` | — | no | finite float > 0 or ParamCurve table | Softmax temperature for sequence representation. |
| `schedule.phases[].token_seq_source` | `str` | no | no | `'pseudo'` | — | no | one of {'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'} | Sequence tensor source injected into token sequence channel. |
| `schedule.switchcraft_4stage.aa_bias` | `list\|table` | no | yes | `None` | `logits` | no | finite 20-AA bias vector (20,) or per-var mapping {var_id: (L_v, 20)}, or null | Optional per-amino-acid logit bias. |
| `schedule.switchcraft_4stage.allowed_aa_mask` | `table` | no | yes | `None` | — | no | per-var mapping {var_id: boolean (L_v, 20) mask} (>=1 True/row), or null | Optional allowed amino-acid mask. |
| `schedule.switchcraft_4stage.alpha` | `float` | no | no | `2.0` | — | no | finite float > 0 | Logits scaling factor alpha. |
| `schedule.switchcraft_4stage.anneal_iters` | `int` | no | no | `100` | `steps` | no | int >= 0 | Stage-3 annealing iterations. |
| `schedule.switchcraft_4stage.atomic_feature_mode` | `str` | no | no | `'fixed_x'` | — | no | one of {'dynamic_argmax', 'fixed_x'} | Atomic feature strategy (SwitchCraft defaults to fixed_x). |
| `schedule.switchcraft_4stage.end_temperature` | `float` | no | no | `0.01` | — | no | finite float > 0 | Final annealed temperature. |
| `schedule.switchcraft_4stage.explore_iters` | `int` | no | no | `100` | `steps` | no | int >= 0 | Stage-2 exploration iterations. |
| `schedule.switchcraft_4stage.hard_iters` | `int` | no | no | `10` | `steps` | no | int >= 0 | Stage-4 hard STE iterations. |
| `schedule.switchcraft_4stage.learning_rate` | `float` | no | no | `0.1` | — | no | finite float >= 0 | Post-warmup learning rate. |
| `schedule.switchcraft_4stage.recycle_count` | `int` | no | no | `0` | `recycles` | no | int >= 0 | AF3 recycle count. |
| `schedule.switchcraft_4stage.recycle_grad_mode` | `str` | no | no | `'full'` | — | no | one of {'full', 'last_only'} | Recycle differentiation strategy. |
| `schedule.switchcraft_4stage.warmup_iters` | `int` | no | no | `30` | `steps` | no | int >= 0 | Stage-1 warmup iterations. |
| `schedule.switchcraft_4stage.warmup_lr` | `float` | no | no | `0.2` | — | no | finite float >= 0 | Stage-1 warmup learning rate. |
| `schedule.terminal_rule` | `str` | no | no | `'last_phase_end'` | — | no | one of {'last_phase_end', 'explicit'} | Closed-interval [0, N] terminal state rule for phased schedules. |
| `schedule.terminal_spec` | `table` | no | yes | `None` | — | no | SchedulePhaseSpec table (required if terminal_rule='explicit' or phases empty) | Explicit terminal state specification at step k=N. |

## `version` (1 parameter)

| Parameter | Type | Req | Nullable | Default | Unit | Immut. Override | Constraints | Description |
|---|---|---|---|---|---|---|---|---|
| `version` | `int` | yes | no | *(none)* | — | yes | == 1 | Configuration schema version (v1 only; no implicit migration). |
