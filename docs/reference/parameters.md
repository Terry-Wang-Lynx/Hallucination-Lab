# Engine configuration reference

This page covers the full `version = 1` engine configuration fields accepted by `hallucination_lab.config.resolve_config` and `hl.Task("engine", ...)`. For compact `hl` task files, start with [inputs](../user-guide/inputs.md) and the [task guides](../README.md). The tables below describe the full engine configuration after task-specific options have been translated.

[run](#run) · [model](#model) · [precision](#precision) · [problem](#problem) · [loss](#loss) · [eval](#eval) · [optimizer](#optimizer) · [schedule](#schedule)

## Reading the tables

- Select a section, then find the field by name. **Required** applies when the enclosing table or variant is in use.
- Defaults are configuration values before resolution. `None` means unset and allows Python `None`. Omit that field in TOML. `[]` and `{}` indicate an empty list and table. String values need quotes in TOML, booleans use `true` and `false`. Numeric inputs must be finite.
- Configurations come from a UTF-8 TOML file (loaded via `hl.load` / `hl check` / `hl run`) or a Python mapping passed to `hl.Task("engine", ...)` or `resolve_config(config=..., base_dir=...)`. `ResolvedConfig.effective` holds the normalized values and `precision_policy` holds the resolved precision settings. Environment variables do not implicitly override engine fields, except `HL_WEIGHTS_PATH` (or saved `.venv/hl-paths/HL_WEIGHTS_PATH`) filling an omitted `model.weights_path` in `Task`.
- Relative paths in TOML resolve from the file's directory. Python mappings resolve from `base_dir` (defaulting to the working directory).
- In section paths below, `[]` denotes an array element. For example, `problem.states[].chains[]` is written as `[[problem.states.chains]]` in TOML.

## version

The root field must precede the first TOML table.

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `version` | `int` | **Required** | Only the integer `1` is accepted |

## run

The [mathematics page](../developer-guide/math.md) describes when an automatic VJP uses one or two passes.

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `root_seed` | `int` | `0` | Initialization and optimization seed |
| `eval_seed` | `int` | `None` | Evaluation seed, defaults to `root_seed` |
| `vjp_mode` | `str` | `'auto'` | Reverse-mode strategy · `auto`, `joint`, `two_pass` |
| `retain_distograms` | `bool` | `true` | Save per-step distance distributions (`distograms-<step>.npz` for saved runs) |
| `return_aux_embeddings` | `bool` | `false` | Expose single and pair embeddings to the loss |

## model

In full `version = 1` configurations the default implementation is `balanced_cuda`. The task-level `backend="auto"` also checks the local installation and falls back to `native` when CUDA is incompatible or unavailable. The [architecture guide](../developer-guide/architecture.md) explains how to verify the actual backend.

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `backend` | `str` | `'af3'` | Only `af3` |
| `implementation` | `str` | `'balanced_cuda'` | Backend implementation · `native`, `balanced_jax`, `balanced_cuda`, `fast` |
| `execution_mode` | `str` | `'auto'` | Automatic VJP selection on accelerated backends · `auto`, `speed`, `memory` |
| `cuda_grad_precision` | `str` | `None` | Final CUDA pass only, forward and backward · `bf16`, `tf32`, `fp32` |
| `compute_backend` | `str` | `'cached_remat'` | Low-level execution path, normally derived · `native`, `cached`, `cached_remat` |
| `weights_path` | `path` | `None` | Readable AF3 weights file or directory |
| `model_name` | `str` | `None` | Nonempty name when selecting from a directory |
| `msa_sampling` | `str` | `'af3'` | Per-recycle or fixed MSA rows · `af3`, `fixed` |
| `num_msa` | `int` | `1024` | MSA row budget ≥ 1, within the MSA bucket |
| `remat_pairformer` | `bool` | `true` | Recompute Pairformer intermediates |
| `remat_recycle` | `bool` | `true` | Recompute recycle intermediates |

An omitted `cuda_grad_precision` resolves to `tf32` for `balanced_cuda` and `bf16` for `fast`. Omit this field for `native` and `balanced_jax`. The CUDA path requires a single uncompressed checkpoint. The reference path also supports compressed weights.

## precision

The configuration accepts the data types below across adapters. The standard AF3 trunk rejects `float64` for `model_compute_dtype`, `model_weights_storage_dtype`, `param_dtype` and `output_dtype`. A `float64` loss is allowed if the other types are supported.

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `tier` | `str` | `'balanced'` | Precision tier · `native`, `balanced`, `fast` |
| `model_compute_dtype` | `str` | `'bfloat16'` | Trunk computation · `bfloat16`, `float32`, `float64` |
| `model_weights_storage_dtype` | `str` | `'native_mixed_bf16_fp32'` | Weight storage · `native_mixed_bf16_fp32`, `float32`, `float64` |
| `output_dtype` | `str` | `'float32'` | Output tensors · `float32`, `float64`, `bfloat16` |
| `param_dtype` | `str` | `'float32'` | Variables and optimizer state · `float32`, `float64`, `bfloat16` |
| `loss_dtype` | `str` | `'float32'` | Loss and term dtype · `float32`, `float64`, `bfloat16` |
| `index_dtype` | `str` | `'int32'` | Only `int32` |
| `mask_dtype` | `str` | `'bool'` | Only `bool` |
| `matmul_precision` | `str` | `'default'` | Matrix multiplication precision · `default`, `highest` |
| `flash_attention_implementation` | `str` | `'triton'` | Attention implementation · `triton`, `xla` |
| `use_glu_kernel` | `bool` | `true` | Use exposed GLU kernel switches |

<details>
<summary>When the resolved tier differs from the default</summary>

An explicit implementation determines its tier. If `precision.tier`, `model.implementation` and `model.cuda_grad_precision` are all omitted, an explicit `model.compute_backend`, a `model_compute_dtype` other than `bfloat16` or `model_weights_storage_dtype="float64"` selects `native` defaults. The low-level `cached` path caches static inputs, while `cached_remat` also recomputes MSA and template intermediates.

</details>

## problem

The default alphabet is the ordered list `A R N D C Q E G H I L K M F P S T W Y V`. Residue and variable slot indices start at zero. Bonded atom residue IDs and copy numbers start at one. Compact task inputs have [their own conventions](../user-guide/inputs.md).

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `aa_alphabet` | `list[str]` | AF3 order | Permutation of all 20 standard letters |
| `design_vars` | `table` | `{}` | Map each `var_id` to a positive length `L_v` |
| `init_mode` | `str` | `'random'` | Initial variable source · `random`, `sequence`, `explicit` |
| `init_sequence_logit` | `float` | `5.0` | Logit assigned to the initial sequence |
| `init_sequences` | `table` | `None` | Map `var_id` to a standard amino acid string |
| `init_std` | `float` | `0.01` | Random logit standard deviation ≥ 0 |
| `init_vars` | `table` | `None` | Map `var_id` to an `(L_v, 20)` array, excludes `init_vars_path` |
| `init_vars_path` | `path` | `None` | Readable `.npz` or `.json` file, excludes `init_vars` |
| `states` | `list[table]` | **Required** | At least one state |

### `problem.states[]`

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `state_id` | `str` | **Required** | Nonempty and unique in `problem.states` |
| `chains` | `list[table]` | **Required** | At least one protein or ligand chain |
| `design_bindings` | `list[table]` | `[]` | Variable-to-residue mappings |
| `bonded_atom_pairs` | `list` | `[]` | Pairs of `[chain_id, res_id, atom_name]` triples with `res_id ≥ 1` |
| `feature_seed` | `int` | `None` | Feature seed in `[0, 2^32 − 1]` |
| `token_buckets` | `list[int]` | `None` | Strictly increasing positive bucket sizes |
| `msa_crop_size` | `int` | `16384` | MSA crop size ≥ 1 |
| `max_paired_sequence_per_species` | `int` | `600` | Paired MSA rows per species ≥ 1 |
| `need_msa_pairing` | `bool` | `None` | Cross-chain MSA pairing, inferred if omitted |
| `resolve_msa_overlaps` | `bool` | `true` | Resolve overlapping MSA rows |
| `max_templates` | `int` | `4` | Template limit per protein chain ≥ 0 |
| `reference_structures` | `table` | `{}` | Named references available to the loss only |
| `ref_max_modified_date` | `str` | `None` | Reference date cutoff `YYYY-MM-DD` |
| `conformer_max_iterations` | `int` | `None` | RDKit conformer iteration limit ≥ 1 |
| `drop_ligand_leaving_atoms` | `bool` | `true` | AF3 removal of leaving atoms in bonded ligands |
| `fix_standalone_glycans` | `bool` | `false` | Apply AF3 standalone glycan corrections |
| `user_ccd_mmcif` | `str` | `None` | Nonempty inline user CCD mmCIF, excludes `user_ccd_path` |
| `user_ccd_path` | `path` | `None` | Readable user CCD file, excludes `user_ccd_mmcif` |

### `problem.states[].chains[]`

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `chain_id` | `str` | **Required** | Nonempty and unique within a state |
| `kind` | `str` | **Required** | Chain type · `protein`, `ligand` |
| `business_entity_id` | `str` | `None` | Nonempty identifier grouping identical copies |
| `copy_index` | `int` | `1` | Copy number ≥ 1 |
| `sequence` | `str` | `None` | Standard amino acids only. A protein needs this or `length`. |
| `length` | `int` | `None` | Residues ≥ 1, must agree with `sequence` length |
| `fixed_residues` | `table` | `None` | Map a zero-based residue index to a standard letter |
| `homolog_site_mask` | `list[bool]` | `None` | One homolog coverage flag per residue |
| `paired_msa` | `str` | `''` | Inline A3M text, excludes the corresponding path |
| `paired_msa_path` | `path` | `None` | Readable A3M path, excludes inline text |
| `unpaired_msa` | `str` | `''` | Inline A3M text, excludes the corresponding path |
| `unpaired_msa_path` | `path` | `None` | Readable A3M path, excludes inline text |
| `templates` | `list[table]` | `[]` | Custom template tables for this chain |
| `ptms` | `list` | `[]` | Must be empty |
| `ligand_kind` | `str` | **Required** | Required for a ligand chain · `ccd`, `smiles`, `user_ccd` |
| `ccd_ids` | `list[str]` | `[]` | CCD codes, nonempty for `ccd` or `user_ccd`, empty for `smiles` |
| `smiles` | `str` | `None` | Nonempty for `smiles`, omit for `ccd` |
| `user_ccd_mmcif` | `str` | `None` | Nonempty inline user CCD mmCIF, excludes `user_ccd_path` |
| `user_ccd_path` | `path` | `None` | Readable user CCD file, excludes `user_ccd_mmcif` |
| `description` | `str` | `None` | Nonempty ligand description |

### `problem.states[].chains[].templates[]`

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `mmcif` | `str` | `None` | Nonempty inline mmCIF, excludes `mmcif_path` |
| `mmcif_path` | `path` | `None` | Readable mmCIF file, excludes `mmcif` |
| `query_indices` | `list[int]` | `None` | Unique zero-based query indices paired with `template_indices` |
| `query_to_template_map` | `table` | `None` | Zero-based query → template mapping, excludes index lists |
| `template_indices` | `list[int]` | `None` | Zero-based template indices paired with `query_indices` |

### `problem.states[].design_bindings[]`

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `chain_id` | `str` | **Required** | Existing protein chain in the state |
| `residue_indices` | `list[int]` | **Required** | Nonempty unique zero-based indices paired with `var_indices` |
| `var_id` | `str` | **Required** | Key in `problem.design_vars` |
| `var_indices` | `list[int]` | **Required** | Nonempty zero-based slot indices paired with `residue_indices` |

### `problem.states[].reference_structures.<name>`

Replace `<name>` with the reference key. These records are separate from model templates.

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `atom_mask` | `list` | `None` | Boolean or numeric mask, required with inline coordinates |
| `coordinates` | `list` | `None` | Nested coordinates in Å, excludes `coordinates_path` |
| `coordinates_path` | `path` | `None` | Readable coordinates file, excludes inline coordinates |
| `metadata` | `table` | `{}` | JSON-compatible reference metadata |
| `token_indices` | `list[int]` | `None` | Nonnegative token indices |

## loss

Declare the implementation identity and parameters here. For non-built-in losses, supply the implementation through [callbacks and extensions](api.md).

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `id` | `str` | **Required** | Nonempty loss identifier |
| `version` | `str` | **Required** | Nonempty loss version |
| `params` | `table` | `{}` | JSON-compatible parameters matching metadata |
| `direction` | `str` | `None` | Optimization requires `minimize` · `minimize`, `maximize` |
| `comparability_scope` | `str` | `None` | Nonempty scope matching `LossMetadata` |

## eval

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `atomic_feature_mode` | `str` | `'dynamic_argmax'` | Atomic features for discrete evaluation · `dynamic_argmax`, `fixed_x` |
| `recycle_count` | `int` | `0` | Evaluation recycle count ≥ 0 |
| `rng_policy` | `str` | `'fixed'` | Evaluation seed policy · `fixed`, `per_step` |
| `loss` | `table` | `None` | Separate scoring loss, otherwise use `[loss]` |

### `eval.loss`

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `id` | `str` | **Required** | Nonempty loss identifier |
| `version` | `str` | **Required** | Nonempty loss version |
| `params` | `table` | `{}` | JSON-compatible parameters matching metadata |
| `direction` | `str` | `None` | Scoring direction matching metadata · `minimize`, `maximize` |
| `comparability_scope` | `str` | `None` | Nonempty scope matching `LossMetadata` |

## optimizer

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `id` | `str` | `'hallucination_lab.adam'` | Nonempty optimizer identifier |
| `version` | `str` | `'1.0.0'` | Nonempty implementation version, `1.0.0` for built-ins |
| `params` | `table` | `{}` | JSON-compatible parameters matching metadata |
| `state_version` | `int` | `None` | State version ≥ 1, fixed at 1 for built-ins |
| `restore_compatibility` | `str` | `None` | Nonempty restore compatibility identifier |

Put optimizer-specific parameters under `[optimizer.params]` matching the selected `optimizer.id` (for example `learning_rate` for either built-in optimizer).

### `hallucination_lab.adam`

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `b1` | `float` | `0.9` | First-moment decay in `[0, 1)` |
| `b2` | `float` | `0.999` | Second-moment decay in `[0, 1)` |
| `decoupled_weight_decay` | `bool` | `false` | Decouple weight decay from the gradient |
| `eps` | `float` | `1e-08` | Denominator offset > 0 |
| `grad_norm_eps` | `float` | `1e-07` | Gradient normalization offset > 0 |
| `learning_rate` | `float` | `0.1` | Learning rate ≥ 0 |
| `norm_seq_grad` | `bool` | `false` | Normalize sequence gradients |
| `norm_seq_grad_scope` | `str` | `'per_var'` | Normalization scope · `per_var`, `global` |
| `weight_decay` | `float` | `0.0` | Weight decay ≥ 0 |

### `hallucination_lab.sgd`

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `grad_norm_eps` | `float` | `1e-07` | Gradient normalization offset > 0 |
| `learning_rate` | `float` | `0.1` | Learning rate ≥ 0 |
| `momentum` | `float` | `0.0` | Momentum in `[0, 1)` |
| `nesterov` | `bool` | `false` | Nesterov update requires positive momentum |
| `norm_seq_grad` | `bool` | `false` | Normalize sequence gradients |
| `norm_seq_grad_scope` | `str` | `'per_var'` | Normalization scope · `per_var`, `global` |
| `weight_decay` | `float` | `0.0` | Weight decay ≥ 0 |

## schedule

`kind` chooses the available fields. For `constant` and the three presets, put the fields directly under `[schedule]` (for example `total_steps` under `[schedule]`). For `phased`, each phase goes under `[[schedule.phases]]`.

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `kind` | `str` | `'phased'` | Schedule variant · `phased`, `constant`, `colabdesign_3stage`, `bindcraft2_3stage`, `switchcraft_4stage` |
| `phases` | `list[table]` | `[]` | List of phase tables for `phased` |
| `terminal_rule` | `str` | `'last_phase_end'` | Terminal evaluation rule · `last_phase_end`, `explicit` |
| `terminal_spec` | `table` | `None` | Phase table required for `explicit` or empty `phases` |
| `adaptive_plateau` | `table` | `None` | Optional adaptive learning-rate wrapper |

### `schedule.phases[]`

Fields marked with `curve` also accept a parameter curve. The same bounds apply throughout the phase. `terminal_spec` uses this same field layout.

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `phase_id` | `str` | **Required** | Nonempty phase identifier |
| `steps` | `int` | `1` | Updates in this phase ≥ 1 |
| `mode` | `str` | `'auto'` | Sequence representation · `auto`, `logits`, `soft`, `hard` |
| `aa_bias` | `list / table` | `None` | Bias vector `(20,)` or per-variable `(L_v, 20)` arrays |
| `allowed_aa_mask` | `table` | `None` | Boolean `(L_v, 20)` mask per variable, at least one true per row |
| `alpha` | `float / curve` | `2.0` | Logit scale > 0 |
| `atomic_feature_mode` | `str` | `'dynamic_argmax'` | Atomic feature mode · `dynamic_argmax`, `fixed_x` |
| `bias_placement` | `str` | `'pre_temp'` | Apply bias before or after temperature scaling · `pre_temp`, `post_temp` |
| `discrete_projection_mode` | `str` | `'logits_argmax'` | Discrete sequence projection · `logits_argmax`, `probs_argmax` |
| `hard_weight` | `float / curve` | `0.0` | Hard weight in `[0, 1]` |
| `learning_rate` | `float / curve` | `None` | Learning rate ≥ 0, otherwise inherit from optimizer |
| `logits_mask_zero` | `bool` | `true` | Zero masked raw logits |
| `loss_params` | `table` | `{}` | JSON-compatible phase loss parameters |
| `msa_query_grad` | `bool` | `true` | Allow gradients through the MSA query |
| `msa_query_source` | `str` | `'pseudo'` | MSA query channel · `pseudo`, `soft`, `pssm`, `hard_ste`, `hard_stop` |
| `opt_params` | `table` | `{}` | JSON-compatible phase optimizer parameters |
| `profile_grad` | `bool` | `true` | Allow gradients through the profile |
| `profile_source` | `str` | `'pseudo'` | Profile channel · `pseudo`, `soft`, `pssm`, `hard_ste`, `hard_stop` |
| `recycle_count` | `int / curve` | `0` | Recycle count ≥ 0 |
| `recycle_grad_mode` | `str` | `'full'` | CUDA resolves an omitted value to `last_only` · `full`, `last_only` |
| `soft_weight` | `float / curve` | `1.0` | Soft weight in `[0, 1]` |
| `ste_backend` | `str` | `'softmax'` | Straight-through gradient proxy · `softmax`, `identity`, `none` |
| `step_scale` | `float / curve` | `1.0` | Learning rate multiplier ≥ 0 |
| `temp_lr_scaling` | `bool` | `false` | Scale learning rate by temperature |
| `temperature` | `float / curve` | `1.0` | Softmax temperature > 0 |
| `token_seq_source` | `str` | `'pseudo'` | Token sequence channel · `pseudo`, `soft`, `pssm`, `hard_ste`, `hard_stop` |

### `schedule.curve`

This table describes the inline curve value of a phase field. For example, `{ curve = "linear", start = 1.0, end = 0.01 }` is an inline table. There is no separate `[schedule.curve]` section. See [progress and interpolation](../developer-guide/math.md).

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `curve` | `str` | `'linear'` | Interpolation function · `constant`, `linear`, `quadratic_decay`, `cosine`, `exponential` |
| `start` | `float` | **Required** | Start value within field bounds |
| `end` | `float` | `None` | End value within field bounds, defaults to `start` |
| `endpoint_convention` | `str` | `'zero_to_one'` | Local progress convention · `zero_to_one`, `colabdesign_1based`, `switchcraft_0based` |

### `schedule.adaptive_plateau`

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `enabled` | `bool` | `true` | Enable plateau detection |
| `patience` | `int` | `3` | Consecutive steps without improvement ≥ 1 |
| `min_delta` | `float` | `1e-06` | Minimum improvement to reset the counter ≥ 0 |
| `decay_factor` | `float` | `0.5` | Decay multiplier in `(0, 1]` |
| `min_lr_multiplier` | `float` | `0.05` | Minimum cumulative multiplier in `(0, 1]` |

### `constant`

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `total_steps` | `int` | **Required** | Update count ≥ 0 |
| `phase_id` | `str` | `'constant'` | Nonempty phase identifier |
| `mode` | `str` | `'soft'` | Sequence representation · `logits`, `soft`, `hard` |
| `aa_bias` | `list / table` | `None` | Bias vector `(20,)` or per-variable `(L_v, 20)` arrays |
| `allowed_aa_mask` | `table` | `None` | Boolean `(L_v, 20)` mask per variable, at least one true per row |
| `alpha` | `float` | `2.0` | Logit scale > 0 |
| `atomic_feature_mode` | `str` | `'dynamic_argmax'` | Atomic feature mode · `dynamic_argmax`, `fixed_x` |
| `bias_placement` | `str` | `'pre_temp'` | Apply bias before or after temperature scaling · `pre_temp`, `post_temp` |
| `discrete_projection_mode` | `str` | `'logits_argmax'` | Discrete sequence projection · `logits_argmax`, `probs_argmax` |
| `hard_weight` | `float` | `0.0` | Hard weight in `[0, 1]` |
| `learning_rate` | `float` | `None` | Learning rate ≥ 0, otherwise inherit from optimizer |
| `logits_mask_zero` | `bool` | `true` | Zero masked raw logits |
| `loss_params` | `table` | `{}` | JSON-compatible phase loss parameters |
| `msa_query_grad` | `bool` | `true` | Allow gradients through the MSA query |
| `msa_query_source` | `str` | `'pseudo'` | MSA query channel · `pseudo`, `soft`, `pssm`, `hard_ste`, `hard_stop` |
| `opt_params` | `table` | `{}` | JSON-compatible phase optimizer parameters |
| `profile_grad` | `bool` | `true` | Allow gradients through the profile |
| `profile_source` | `str` | `'pseudo'` | Profile channel · `pseudo`, `soft`, `pssm`, `hard_ste`, `hard_stop` |
| `recycle_count` | `int` | `0` | Recycle count ≥ 0 |
| `recycle_grad_mode` | `str` | `'full'` | CUDA resolves an omitted value to `last_only` · `full`, `last_only` |
| `soft_weight` | `float` | `1.0` | Soft weight in `[0, 1]` |
| `ste_backend` | `str` | `'softmax'` | Straight-through gradient proxy · `softmax`, `identity`, `none` |
| `temperature` | `float` | `1.0` | Softmax temperature > 0 |
| `token_seq_source` | `str` | `'pseudo'` | Token sequence channel · `pseudo`, `soft`, `pssm`, `hard_ste`, `hard_stop` |

### `colabdesign_3stage`

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `aa_bias` | `list / table` | `None` | Bias vector `(20,)` or per-variable `(L_v, 20)` arrays |
| `allowed_aa_mask` | `table` | `None` | Boolean `(L_v, 20)` mask per variable, at least one true per row |
| `alpha` | `float` | `2.0` | Logit scale > 0 |
| `atomic_feature_mode` | `str` | `'dynamic_argmax'` | Atomic feature mode · `dynamic_argmax`, `fixed_x` |
| `end_temperature` | `float` | `0.01` | End temperature > 0 |
| `hard_iters` | `int` | `10` | Hard stage steps ≥ 0 |
| `learning_rate` | `float` | `0.1` | Learning rate ≥ 0 |
| `pssm_hard` | `bool` | `false` | Use `hard_ste` for the profile channel |
| `ramp_recycles` | `bool` | `false` | Increase recycles linearly in the first stage |
| `recycle_count` | `int` | `0` | Recycle count ≥ 0 |
| `recycle_grad_mode` | `str` | `'full'` | CUDA resolves an omitted value to `last_only` · `full`, `last_only` |
| `soft_iters` | `int` | `300` | Logit-to-soft steps ≥ 0 |
| `temp_iters` | `int` | `100` | Temperature annealing steps ≥ 0 |

### `bindcraft2_3stage`

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `aa_bias` | `list / table` | `None` | Bias vector `(20,)` or per-variable `(L_v, 20)` arrays |
| `allowed_aa_mask` | `table` | `None` | Boolean `(L_v, 20)` mask per variable, at least one true per row |
| `alpha` | `float` | `2.0` | Logit scale > 0 |
| `anneal_iters` | `int` | `45` | Annealing steps ≥ 0 |
| `atomic_feature_mode` | `str` | `'dynamic_argmax'` | Atomic feature mode · `dynamic_argmax`, `fixed_x` |
| `end_temperature` | `float` | `0.01` | End temperature > 0 |
| `hard_iters` | `int` | `15` | Hard stage steps ≥ 0 |
| `learning_rate` | `float` | `0.1` | Learning rate ≥ 0 |
| `logit_iters` | `int` | `75` | Logit stage steps ≥ 0 |
| `recycle_count` | `int` | `0` | Recycle count ≥ 0 |
| `recycle_grad_mode` | `str` | `'full'` | CUDA resolves an omitted value to `last_only` · `full`, `last_only` |

### `switchcraft_4stage`

| Field | Type | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `aa_bias` | `list / table` | `None` | Bias vector `(20,)` or per-variable `(L_v, 20)` arrays |
| `allowed_aa_mask` | `table` | `None` | Boolean `(L_v, 20)` mask per variable, at least one true per row |
| `alpha` | `float` | `2.0` | Logit scale > 0 |
| `anneal_iters` | `int` | `100` | Annealing steps ≥ 0 |
| `atomic_feature_mode` | `str` | `'fixed_x'` | Atomic feature mode · `dynamic_argmax`, `fixed_x` |
| `end_temperature` | `float` | `0.01` | End temperature > 0 |
| `explore_iters` | `int` | `100` | Exploration steps ≥ 0 |
| `hard_iters` | `int` | `10` | Hard stage steps ≥ 0 |
| `learning_rate` | `float` | `0.1` | Learning rate ≥ 0 |
| `recycle_count` | `int` | `0` | Recycle count ≥ 0 |
| `recycle_grad_mode` | `str` | `'full'` | CUDA resolves an omitted value to `last_only` · `full`, `last_only` |
| `warmup_iters` | `int` | `30` | Warmup steps ≥ 0 |
| `warmup_lr` | `float` | `0.2` | Warmup learning rate ≥ 0 |
