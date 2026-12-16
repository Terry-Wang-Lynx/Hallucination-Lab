# Configuration Parameter Reference (`version = 1`)

[Back to README](../README.md) · [Getting Started](getting-started.md) · [API & CLI](api-and-cli.md) · [Batch Runtime](batch-runtime.md)

This reference covers the 225 entries in `hallucination_lab.config.CONFIG_SCHEMA` for `version = 1`. Use a UTF-8 TOML file or a Python dictionary.

Jump to [`eval`](#eval-9-parameters) (9) · [`loss`](#loss-5-parameters) (5) · [`model`](#model-11-parameters) (11) · [`optimizer`](#optimizer-21-parameters) (21) · [`precision`](#precision-11-parameters) (11) · [`problem`](#problem-61-parameters) (61) · [`run`](#run-5-parameters) (5) · [`schedule`](#schedule-101-parameters) (101) · [`version`](#version-1-parameter) (1)

## Entry labels and defaults

Each entry shows the type, default and constraints. Labels appear only when they apply.

- **Required** means you must supply a value.
- **Allows null** means Python accepts `None`.
- **Cannot override** means overrides cannot change this field. Examples include `version`, `model.backend`, `problem.aa_alphabet` and extension identifiers.

Defaults use Python notation. `No default` means the schema supplies no value. A default of `None` means the field starts unset. TOML has no `None` literal.

## Schema keys vs. config paths

Some schema keys represent variant groups or nested tables rather than literal config or `--set` paths.

- `optimizer.<id>.params.*` maps to `[optimizer.params]` after selecting `optimizer.id`. Override with `--set optimizer.params.<key>=...`.
- `schedule.constant.*` and preset keys map directly to `[schedule]` after selecting `schedule.kind`. Set fields under `[schedule]` or `schedule.<key>`.
- `schedule.curve.*` describes an inline `ParamCurve` table or sub-table inside a curve-accepting phase field, not a `[schedule.curve]` section.
- `[]` marks TOML array-of-tables elements, mapping paths like `problem.states[].chains[]` and `schedule.phases[]` to `[[problem.states]]`, `[[problem.states.chains]]`, and `[[schedule.phases]]`. CLI `--set` does not accept `[]` subscripts, so edit elements in TOML or replace the full list.

<details>
<summary>TOML examples and preset fields</summary>

Built-in optimizer defaults live under `optimizer.hallucination_lab.adam.params.*` and `optimizer.hallucination_lab.sgd.params.*`.

The schedule presets that map into `[schedule]` are `schedule.colabdesign_3stage.*`, `schedule.bindcraft2_3stage.*`, and `schedule.switchcraft_4stage.*`. For example, use `schedule.total_steps = 40` or `--set 'schedule.recycle_count=2'`, not `schedule.constant.total_steps`.

Write a `ParamCurve` value such as `{ curve = "linear", start = 1.0, end = 0.01 }` or a sub-table in any phase field that accepts a curve. Those fields are `temperature`, `alpha`, `soft_weight`, `hard_weight`, `learning_rate`, `step_scale`, and `recycle_count`.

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

</details>

## Resolution rules

Explicit overrides via `--set KEY=TOML_VAL` or `Request.overrides` take priority over the base config file, which takes priority over schema defaults. Environment variables do not implicitly override config parameters.

Relative paths in a TOML file resolve against that file's parent directory. Inline mappings and single-task overrides resolve against `cwd` or `inputs["base_dir"]`. In `batch` queues, request-level overrides resolve against each task's `base_dir`, as described in [batch-runtime.md](batch-runtime.md).

When `precision.tier`, `model.implementation`, and `model.cuda_grad_precision` are omitted, runs default to `precision.tier = "balanced"` with `balanced_cuda`, unless explicit backend or dtype overrides keep `native`. Whenever `model.implementation` resolves to CUDA, an omitted `recycle_grad_mode` switches from `'full'` to `'last_only'`.

<details>
<summary>When precision defaults change</summary>

When `precision.tier`, `model.implementation`, and `model.cuda_grad_precision` are all omitted, resolution defaults to `precision.tier = "balanced"`. This tier selects `balanced_cuda`, `model.execution_mode = "auto"`, and `model.compute_backend = "pr2_m2"`, with an FP16/BF16 non-differentiable recycle prefix and a TF32 differentiable final recycle.

With those three fields omitted, resolution keeps the `native` tier only if the config explicitly sets any of the following fields.

- `model.compute_backend` to `native`, `pr2_m1`, or `pr2_m2`
- `precision.model_compute_dtype` to a value other than `bfloat16`
- `precision.model_weights_storage_dtype` to `float64`

The raw schema default for `recycle_grad_mode` in `schedule.*` is `'full'`. When `model.implementation` resolves to `balanced_cuda` or `fast` and `recycle_grad_mode` is omitted, resolution sets it to `'last_only'` across `phases[]` and `terminal_spec` in `phased` schedules, `constant` schedules, and preset schedules. Non-CUDA implementations keep `'full'`.

</details>

## `eval` (9 parameters)

<details>
<summary>Scoring, recycles and random seeds</summary>

`eval.atomic_feature_mode` — The atomic feature mode stays fixed when the engine scores discrete sequences.<br>
`str` · Default `'dynamic_argmax'` · one of `{'dynamic_argmax', 'fixed_x'}`

`eval.loss` — A separate loss for scoring discrete sequences. If omitted, evaluation uses the loss in `[loss]`.<br>
`table` · Default `None` · Allows null · optional loss table, defaults to `[loss]`

`eval.loss.comparability_scope` — If set, the comparability scope must match `LossMetadata`.<br>
`str` · Default `None` · Allows null · Cannot override · non-empty string or null

`eval.loss.direction` — If set, the scoring direction must match `LossMetadata.direction`.<br>
`str` · Default `None` · Allows null · one of `{'minimize', 'maximize'}` or null

`eval.loss.id` — Identifier of the loss used to score discrete sequences.<br>
`str` · No default · Required · Cannot override · non-empty string (required when `[eval.loss]` is set)

`eval.loss.params` — Parameters for the evaluation loss. The engine checks them against `LossMetadata.params`.<br>
`table` · Default `mappingproxy({})` · finite JSON-serializable parameter mapping

`eval.loss.version` — Version of the evaluation loss.<br>
`str` · No default · Required · Cannot override · non-empty string (required when `[eval.loss]` is set)

`eval.recycle_count` — The number of AlphaFold 3 recycles stays fixed during evaluation.<br>
`int` · Default `0` · Unit `recycles` · int >= 0

`eval.rng_policy` — Controls whether evaluation uses a fixed seed or a reproducible seed for each step.<br>
`str` · Default `'fixed'` · one of `{'fixed', 'per_step'}`

</details>

## `loss` (5 parameters)

<details>
<summary>Loss function and parameters</summary>

`loss.comparability_scope` — Optional declared comparability scope verified against `LossMetadata`.<br>
`str` · Default `None` · Allows null · Cannot override · non-empty string or null

`loss.direction` — Optional declared evaluation direction verified against `LossMetadata.direction`.<br>
`str` · Default `None` · Allows null · one of `{'minimize', 'maximize'}` (opt loss requires `'minimize'`)

`loss.id` — Explicit optimization Loss implementation identity.<br>
`str` · No default · Required · Cannot override · non-empty string

`loss.params` — Explicit Loss parameters verified against `LossMetadata.params`.<br>
`table` · Default `mappingproxy({})` · finite JSON-serializable parameter mapping

`loss.version` — Explicit optimization Loss implementation version.<br>
`str` · No default · Required · Cannot override · non-empty string

</details>

## `model` (11 parameters)

<details>
<summary>Backend, weights and MSA settings</summary>

`model.backend` — Model backend. This engine uses the AF3 trunk and distogram head.<br>
`str` · Default `'af3'` · Cannot override · `== 'af3'`

`model.compute_backend` — Advanced execution backend. `native` uses the reference path. `pr2_m1` compiles feature preparation and postprocessing and caches static inputs. `pr2_m2` also saves memory by recomputing MSA and template intermediates. Leave unset to derive the backend from the execution plan.<br>
`str` · Default `'pr2_m2'` · one of `{'native', 'pr2_m1', 'pr2_m2'}`

`model.cuda_grad_precision` — Set both forward and backward precision on the differentiable final CUDA pass. Defaults to `tf32` for `balanced_cuda` and `bf16` for `fast`. Omit this option for `native` or `balanced_jax`.<br>
`str` · Default `None` · Allows null · one of `{'bf16', 'tf32', 'fp32'}` or null (CUDA implementations only)

`model.execution_mode` — For accelerated runs, `auto` uses a joint backward pass for up to two states and `two_pass` for three or more. Speed mode favors a joint pass. Memory mode uses `two_pass` for multiple states. Native records the setting without changing computation.<br>
`str` · Default `'auto'` · one of `{'auto', 'speed', 'memory'}`

`model.implementation` — Choose the model implementation independently of `execution_mode`. By default the balanced tier uses `balanced_cuda`, with FP16/BF16 for prefix passes and TF32 on the final pass. Other options are `native` (AF3 reference), `balanced_jax` (JAX/XLA) and `fast` (FP8 prefix, BF16 final pass).<br>
`str` · Default `'balanced_cuda'` · one of `{'native', 'balanced_jax', 'balanced_cuda', 'fast'}`

`model.model_name` — Optional AF3 model name when `weights_path` is a directory.<br>
`str` · Default `None` · Allows null · Cannot override · non-empty string or null

`model.msa_sampling` — Background MSA row selection strategy, either official per-recycle AF3 sampling (`'af3'`) or deterministic fixed per-state selection (`'fixed'`).<br>
`str` · Default `'af3'` · one of `{'af3', 'fixed'}`

`model.num_msa` — AF3 Evoformer MSA sampling budget (must satisfy `msa_bucket >= num_msa`).<br>
`int` · Default `1024` · Unit `sequences` · int >= 1

`model.remat_pairformer` — Enable gradient checkpointing (rematerialization) across Pairformer blocks.<br>
`bool` · Default `True` · bool

`model.remat_recycle` — Enable gradient checkpointing across AF3 recycle iterations.<br>
`bool` · Default `True` · bool

`model.weights_path` — Path to official AF3 weights (resolved relative to config source). *(path)*<br>
`path` · Default `None` · Allows null · readable path to official `af3.bin` / `af3.bin.zst` or weights dir

</details>

## `optimizer` (21 parameters)

<details>
<summary>Adam</summary>

`optimizer.hallucination_lab.adam.params.b1` — Adam first-moment exponential decay rate.<br>
`float` · Default `0.9` · finite float in `[0, 1)`

`optimizer.hallucination_lab.adam.params.b2` — Adam second-moment exponential decay rate.<br>
`float` · Default `0.999` · finite float in `[0, 1)`

`optimizer.hallucination_lab.adam.params.decoupled_weight_decay` — Apply AdamW decoupled weight decay instead of L2 penalty.<br>
`bool` · Default `False` · bool

`optimizer.hallucination_lab.adam.params.eps` — Adam numerical stability epsilon.<br>
`float` · Default `1e-08` · finite float > 0

`optimizer.hallucination_lab.adam.params.grad_norm_eps` — Numerical denominator epsilon for sequence gradient normalization.<br>
`float` · Default `1e-07` · finite float > 0

`optimizer.hallucination_lab.adam.params.learning_rate` — Base Adam step size.<br>
`float` · Default `0.1` · finite float >= 0

`optimizer.hallucination_lab.adam.params.norm_seq_grad` — Normalize sequence gradients before Adam moment updates.<br>
`bool` · Default `False` · bool

`optimizer.hallucination_lab.adam.params.norm_seq_grad_scope` — Reduction scope for sequence gradient normalization.<br>
`str` · Default `'per_var'` · one of `{'per_var', 'global'}`

`optimizer.hallucination_lab.adam.params.weight_decay` — Weight decay coefficient.<br>
`float` · Default `0.0` · finite float >= 0

</details>

<details>
<summary>SGD</summary>

`optimizer.hallucination_lab.sgd.params.grad_norm_eps` — Numerical denominator epsilon for sequence gradient normalization.<br>
`float` · Default `1e-07` · finite float > 0

`optimizer.hallucination_lab.sgd.params.learning_rate` — Base SGD step size.<br>
`float` · Default `0.1` · finite float >= 0

`optimizer.hallucination_lab.sgd.params.momentum` — SGD heavy-ball momentum coefficient.<br>
`float` · Default `0.0` · finite float in `[0, 1)`

`optimizer.hallucination_lab.sgd.params.nesterov` — Enable Nesterov accelerated gradient.<br>
`bool` · Default `False` · bool (requires `momentum > 0` when true)

`optimizer.hallucination_lab.sgd.params.norm_seq_grad` — Normalize sequence gradients by `sqrt(eff_L) / (||g||_2 + eps)`.<br>
`bool` · Default `False` · bool

`optimizer.hallucination_lab.sgd.params.norm_seq_grad_scope` — Reduction scope for sequence gradient normalization.<br>
`str` · Default `'per_var'` · one of `{'per_var', 'global'}`

`optimizer.hallucination_lab.sgd.params.weight_decay` — L2 weight decay coefficient.<br>
`float` · Default `0.0` · finite float >= 0

</details>

<details>
<summary>Optimizer choice and checkpoint compatibility</summary>

`optimizer.id` — Explicit Optimizer implementation identity.<br>
`str` · Default `'hallucination_lab.adam'` · Cannot override · non-empty string

`optimizer.params` — Explicit Optimizer parameters verified against `OptimizerMetadata.params`.<br>
`table` · Default `mappingproxy({})` · finite JSON-serializable parameter mapping

`optimizer.restore_compatibility` — Optional declared Optimizer `restore_compatibility` verified against `OptimizerMetadata`.<br>
`str` · Default `None` · Allows null · Cannot override · non-empty string or null

`optimizer.state_version` — Optional declared Optimizer `state_version` verified against `OptimizerMetadata`.<br>
`int` · Default `None` · Allows null · Cannot override · int >= 1 or null

`optimizer.version` — Explicit Optimizer implementation version.<br>
`str` · Default `'1.0.0'` · Cannot override · non-empty string

</details>

## `precision` (11 parameters)

<details>
<summary>Data types and kernel options</summary>

`precision.flash_attention_implementation` — AF3 flash attention kernel implementation.<br>
`str` · Default `'triton'` · one of `{'triton', 'xla'}`

`precision.index_dtype` — Integer index array dtype.<br>
`str` · Default `'int32'` · `== 'int32'`

`precision.loss_dtype` — Scalar loss and term floating-point dtype.<br>
`str` · Default `'float32'` · one of `{'float32', 'float64', 'bfloat16'}`

`precision.mask_dtype` — Boolean mask array dtype.<br>
`str` · Default `'bool'` · `== 'bool'`

`precision.matmul_precision` — JAX `default_matmul_precision` setting for AF3 trunk.<br>
`str` · Default `'default'` · one of `{'default', 'highest'}`

`precision.model_compute_dtype` — AF3 trunk internal compute dtype.<br>
`str` · Default `'bfloat16'` · one of `{'bfloat16', 'float32', 'float64'}`

`precision.model_weights_storage_dtype` — On-device AF3 parameter storage dtype.<br>
`str` · Default `'native_mixed_bf16_fp32'` · one of `{'native_mixed_bf16_fp32', 'float32', 'float64'}`

`precision.output_dtype` — Distogram and auxiliary output floating-point dtype.<br>
`str` · Default `'float32'` · one of `{'float32', 'float64', 'bfloat16'}`

`precision.param_dtype` — `DesignVars` and gradient storage floating-point dtype.<br>
`str` · Default `'float32'` · one of `{'float32', 'float64', 'bfloat16'}`

`precision.tier` — Select `balanced` (default), `native` or `fast`. Balanced uses `balanced_cuda` by default and stores design variables, losses and optimizer state in FP32. Native keeps the AF3 reference path. Fast uses an FP8 prefix and defaults to BF16 for the final pass.<br>
`str` · Default `'balanced'` · one of `{'native', 'balanced', 'fast'}`

`precision.use_glu_kernel` — Enable AF3 `Evoformer.Config` exposed fused GLU kernel switches (`pairformer`/`msa_stack`/`template`). It does not alter official `atom_cross_att_encoder` `transition_block` fixed `use_glu_kernel=True` with `tokamax` default dispatch, independent of `model_compute_dtype`.<br>
`bool` · Default `True` · bool

</details>

## `problem` (61 parameters)

<details>
<summary>Alphabet and starting values</summary>

`problem.aa_alphabet` — Explicit 20-AA channel ordering bound into `DesignSpace` and snapshots.<br>
`list[str]` · Default `('A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V')` · Cannot override · bijection of the 20 standard amino-acid letters

`problem.design_vars` — Global editable design variable lengths.<br>
`table` · Default `mappingproxy({})` · Unit `residues` · mapping `var_id` -> positive int length

`problem.init_mode` — Initial `DesignVars` construction strategy.<br>
`str` · Default `'random'` · one of `{'random', 'sequence', 'explicit'}`

`problem.init_sequence_logit` — Initial logit amplitude on starting amino acids when `init_mode='sequence'`.<br>
`float` · Default `5.0` · Unit `logits` · finite float

`problem.init_sequences` — Optional explicit starting sequences per design variable.<br>
`table` · Default `None` · Allows null · mapping `var_id` -> standard 20-AA string

`problem.init_std` — Gaussian standard deviation when `init_mode='random'`.<br>
`float` · Default `0.01` · Unit `logits` · finite float >= 0

`problem.init_vars` — Explicit starting logits tensor per design variable.<br>
`table` · Default `None` · Allows null · mapping `var_id` -> `(L_v, 20)` finite float array (mutually exclusive with `init_vars_path`)

`problem.init_vars_path` — Path to file holding explicit starting logits per design variable. *(path)*<br>
`path` · Default `None` · Allows null · readable `.npz`/`.json` file (mutually exclusive with `init_vars`)

</details>

<details>
<summary>States, chains, ligands and paired MSAs</summary>

`problem.states` — Single-state or multistate problem definitions.<br>
`list[table]` · No default · Required · non-empty list of state specifications with chains, MSA, templates, ligands, bindings

`problem.states[].bonded_atom_pairs` — Optional covalent bonded atom pairs.<br>
`list` · Default `()` · list of `[[chain_id, res_id>=1, atom_name], [chain_id, res_id>=1, atom_name]]` pairs

`problem.states[].chains` — Ordered chains belonging to this state.<br>
`list[table]` · No default · Required · non-empty list of protein or ligand chain tables

`problem.states[].chains[].business_entity_id` — Optional logical entity identifier grouping homomer copies.<br>
`str` · Default `None` · Allows null · non-empty string or null

`problem.states[].chains[].ccd_ids` — Chemical Component Dictionary identifiers for a ligand chain.<br>
`list[str]` · Default `()` · non-empty list of CCD codes for `ccd`/`user_ccd`, empty for `smiles`

`problem.states[].chains[].chain_id` — Chain identifier within the state.<br>
`str` · No default · Required · non-empty string unique within state

`problem.states[].chains[].copy_index` — 1-based copy index for identical-sequence entity copies.<br>
`int` · Default `1` · int >= 1

`problem.states[].chains[].description` — Optional human-readable ligand description.<br>
`str` · Default `None` · Allows null · non-empty string or null

`problem.states[].chains[].fixed_residues` — Explicit fixed residue identities for partially designed chains.<br>
`table` · Default `None` · Allows null · mapping 0-based residue index -> standard 20-AA letter, or null

`problem.states[].chains[].homolog_site_mask` — Per-residue boolean mask controlling homolog MSA site coverage independently of editability.<br>
`list[bool]` · Default `None` · Allows null · `list[bool]` of chain length, or null

`problem.states[].chains[].kind` — Specify a protein chain or a supplied ligand.<br>
`str` · No default · Required · one of `{'protein', 'ligand'}`

`problem.states[].chains[].length` — Protein chain length in residues.<br>
`int` · Default `None` · Unit `residues` · Allows null · int >= 1 or null (must match `len(sequence)` if both provided)

`problem.states[].chains[].ligand_kind` — Ligand definition kind.<br>
`str` · No default · Required · one of `{'ccd', 'smiles', 'user_ccd'}` (required for ligand chains)

`problem.states[].chains[].paired_msa` — Inline paired MSA in A3M format.<br>
`str` · Default `''` · A3M text (mutually exclusive with `paired_msa_path`)

`problem.states[].chains[].paired_msa_path` — Path to paired MSA A3M file. *(path)*<br>
`path` · Default `None` · Allows null · readable path or null (mutually exclusive with `paired_msa`)

`problem.states[].chains[].ptms` — Post-translational modifications are unsupported.<br>
`list` · Default `()` · must be an empty list

`problem.states[].chains[].sequence` — Protein chain sequence (standard 20 amino acids).<br>
`str` · Default `None` · Allows null · standard 20-AA string or null (protein requires `sequence` or `length`)

`problem.states[].chains[].smiles` — SMILES definition for a ligand chain.<br>
`str` · Default `None` · Allows null · non-empty SMILES string for `ligand_kind='smiles'`, null for `ccd`

</details>

<details>
<summary>Templates, unpaired MSAs and custom CCDs</summary>

`problem.states[].chains[].templates` — Custom structural templates for this protein chain.<br>
`list[table]` · Default `()` · list of `TemplateInputSpec` tables

`problem.states[].chains[].templates[].mmcif` — Inline template structure mmCIF.<br>
`str` · Default `None` · Allows null · non-empty mmCIF text (mutually exclusive with `mmcif_path`)

`problem.states[].chains[].templates[].mmcif_path` — Path to template structure mmCIF file. *(path)*<br>
`path` · Default `None` · Allows null · readable mmCIF path (mutually exclusive with `mmcif`)

`problem.states[].chains[].templates[].query_indices` — 0-based query residue indices aligned to `template_indices`.<br>
`list[int]` · Default `None` · Unit `residue_index` · Allows null · unique non-negative ints equal-length with `template_indices`

`problem.states[].chains[].templates[].query_to_template_map` — Explicit residue mapping from query chain to template chain.<br>
`table` · Default `None` · Allows null · mapping 0-based `query_index` -> 0-based `template_index` (mutually exclusive with index lists)

`problem.states[].chains[].templates[].template_indices` — 0-based template residue indices aligned to `query_indices`.<br>
`list[int]` · Default `None` · Unit `residue_index` · Allows null · non-negative ints equal-length with `query_indices`

`problem.states[].chains[].unpaired_msa` — Inline unpaired MSA in A3M format.<br>
`str` · Default `''` · A3M text (mutually exclusive with `unpaired_msa_path`)

`problem.states[].chains[].unpaired_msa_path` — Path to unpaired MSA A3M file. *(path)*<br>
`path` · Default `None` · Allows null · readable path or null (mutually exclusive with `unpaired_msa`)

`problem.states[].chains[].user_ccd_mmcif` — Inline userCCD mmCIF for `ligand_kind='user_ccd'`.<br>
`str` · Default `None` · Allows null · non-empty mmCIF string or null (mutually exclusive with `user_ccd_path`)

`problem.states[].chains[].user_ccd_path` — Path to userCCD mmCIF for `ligand_kind='user_ccd'`. *(path)*<br>
`path` · Default `None` · Allows null · readable file path or null (mutually exclusive with `user_ccd_mmcif`)

</details>

<details>
<summary>Ligand conformers and residue mappings</summary>

`problem.states[].conformer_max_iterations` — Optional RDKit conformer generation iteration cap for ligands.<br>
`int` · Default `None` · Unit `iterations` · Allows null · int >= 1 or null

`problem.states[].design_bindings` — Editable variable-to-residue bindings for this state.<br>
`list[table]` · Default `()` · list of `DesignBinding` mappings from `design_vars` to protein residues

`problem.states[].design_bindings[].chain_id` — Target protein chain identifier.<br>
`str` · No default · Required · non-empty string matching a protein `chain_id` in the state

`problem.states[].design_bindings[].residue_indices` — 0-based target residue indices within the protein chain.<br>
`list[int]` · No default · Unit `residue_index` · Required · non-empty list of unique int >= 0 matching `len(var_indices)`

`problem.states[].design_bindings[].var_id` — Source design variable identifier.<br>
`str` · No default · Required · non-empty string matching a key in `problem.design_vars`

`problem.states[].design_bindings[].var_indices` — 0-based source slot indices within the design variable.<br>
`list[int]` · No default · Unit `slot_index` · Required · non-empty list of int >= 0 matching `len(residue_indices)`

</details>

<details>
<summary>Feature settings and input limits</summary>

`problem.states[].drop_ligand_leaving_atoms` — Drop leaving atoms on covalently bonded ligands per AF3 conventions.<br>
`bool` · Default `True` · bool

`problem.states[].feature_seed` — Optional deterministic seed for state feature generation.<br>
`int` · Default `None` · Allows null · `0 <= int <= 2**32 - 1`, or null

`problem.states[].fix_standalone_glycans` — Apply AF3 standalone glycan fixups.<br>
`bool` · Default `False` · bool

`problem.states[].max_paired_sequence_per_species` — Maximum paired MSA rows retained per species.<br>
`int` · Default `600` · Unit `sequences` · int >= 1

`problem.states[].max_templates` — Maximum number of structural templates per protein chain.<br>
`int` · Default `4` · Unit `templates` · int >= 0

`problem.states[].msa_crop_size` — AF3 MSA crop budget per state.<br>
`int` · Default `16384` · Unit `sequences` · int >= 1

`problem.states[].need_msa_pairing` — Override whether cross-chain MSA pairing is enabled for this state.<br>
`bool` · Default `None` · Allows null · bool or null (auto-inferred by AF3 input pipeline)

`problem.states[].ref_max_modified_date` — Optional reference structure max modified date cutoff.<br>
`str` · Default `None` · Unit `ISO-8601 date` · Allows null · `YYYY-MM-DD` ISO date string or null

</details>

<details>
<summary>Reference structures</summary>

`problem.states[].reference_structures` — Optional external comparison reference structures for Loss evaluation.<br>
`table` · Default `mappingproxy({})` · mapping `ref_name` -> `ReferenceStructure` table (never enters model template channel)

`problem.states[].reference_structures.<name>.atom_mask` — Valid-atom mask for reference structure coordinates.<br>
`list` · Default `None` · Allows null · finite boolean/numeric mask (required when `coordinates` is inline)

`problem.states[].reference_structures.<name>.coordinates` — Inline reference atomic coordinates.<br>
`list` · Default `None` · Unit `angstrom` · Allows null · finite nested float array (mutually exclusive with `coordinates_path`)

`problem.states[].reference_structures.<name>.coordinates_path` — Path to external reference coordinates file. *(path)*<br>
`path` · Default `None` · Allows null · readable file path (mutually exclusive with `coordinates`)

`problem.states[].reference_structures.<name>.metadata` — Arbitrary finite metadata describing the reference structure.<br>
`table` · Default `mappingproxy({})` · finite JSON-serializable metadata mapping

`problem.states[].reference_structures.<name>.token_indices` — Optional token indices associated with reference coordinates.<br>
`list[int]` · Default `None` · Unit `token_index` · Allows null · list of int >= 0, or null

</details>

<details>
<summary>State IDs, MSA overlap and padding</summary>

`problem.states[].resolve_msa_overlaps` — Resolve overlapping query/homolog rows during AF3 MSA construction.<br>
`bool` · Default `True` · bool

`problem.states[].state_id` — Unique state identifier.<br>
`str` · No default · Required · non-empty string unique within `problem.states`

`problem.states[].token_buckets` — Optional explicit AF3 token padding bucket sizes.<br>
`list[int]` · Default `None` · Unit `tokens` · Allows null · strictly increasing list of int >= 1, or null

`problem.states[].user_ccd_mmcif` — Inline custom chemical component dictionary (userCCD) mmCIF.<br>
`str` · Default `None` · Allows null · non-empty mmCIF text or null (mutually exclusive with `user_ccd_path`)

`problem.states[].user_ccd_path` — Path to custom userCCD mmCIF file. *(path)*<br>
`path` · Default `None` · Allows null · readable file path or null (mutually exclusive with `user_ccd_mmcif`)

</details>

## `run` (5 parameters)

<details>
<summary>Seeds, outputs and gradients</summary>

`run.eval_seed` — Random seed for scoring discrete sequences.<br>
`int` · Default `None` · Allows null · integer or null (defaults to `run.root_seed`)

`run.retain_distograms` — Retain and persist per-state Distogram outputs for confirmed candidates.<br>
`bool` · Default `True` · bool (must be true for persistent run)

`run.return_aux_embeddings` — Expose differentiable AF3 trunk single/pair embeddings to Loss.<br>
`bool` · Default `False` · bool

`run.root_seed` — Deterministic root PRNG seed for initialization and optimization steps.<br>
`int` · Default `0` · integer

`run.vjp_mode` — Multistate reverse-mode VJP execution strategy.<br>
`str` · Default `'auto'` · one of `{'auto', 'joint', 'two_pass'}`

</details>

## `schedule` (101 parameters)

<details>
<summary>Learning rate decay</summary>

`schedule.adaptive_plateau` — Optional adaptive learning-rate plateau decay wrapper.<br>
`table` · Default `None` · Allows null · optional causal `AdaptivePlateauSchedule` wrapper settings

`schedule.adaptive_plateau.decay_factor` — Multiplicative learning-rate decay factor on plateau.<br>
`float` · Default `0.5` · finite float in `(0, 1]`

`schedule.adaptive_plateau.enabled` — Enable causal `AdaptivePlateauSchedule` learning-rate decay.<br>
`bool` · Default `True` · bool

`schedule.adaptive_plateau.min_delta` — Minimum optimization loss improvement required to reset plateau counter.<br>
`float` · Default `1e-06` · finite float >= 0

`schedule.adaptive_plateau.min_lr_multiplier` — Lower bound on cumulative plateau learning-rate multiplier.<br>
`float` · Default `0.05` · finite float in `(0, 1]`

`schedule.adaptive_plateau.patience` — Consecutive non-improving steps before decaying learning rate.<br>
`int` · Default `3` · Unit `steps` · int >= 1

</details>

<details>
<summary>BindCraft2 preset</summary>

`schedule.bindcraft2_3stage.aa_bias` — Optional per-amino-acid logit bias.<br>
`list|table` · Default `None` · Unit `logits` · Allows null · finite 20-AA bias vector `(20,)` or per-var mapping `{var_id: (L_v, 20)}`, or null

`schedule.bindcraft2_3stage.allowed_aa_mask` — Optional allowed amino-acid mask.<br>
`table` · Default `None` · Allows null · per-var mapping `{var_id: boolean (L_v, 20) mask}` (`>=1 True/row`), or null

`schedule.bindcraft2_3stage.alpha` — Logits scaling factor alpha.<br>
`float` · Default `2.0` · finite float > 0

`schedule.bindcraft2_3stage.anneal_iters` — Stage-2 temperature annealing iterations.<br>
`int` · Default `45` · Unit `steps` · int >= 0

`schedule.bindcraft2_3stage.atomic_feature_mode` — Atomic feature strategy.<br>
`str` · Default `'dynamic_argmax'` · one of `{'dynamic_argmax', 'fixed_x'}`

`schedule.bindcraft2_3stage.end_temperature` — Final annealed temperature.<br>
`float` · Default `0.01` · finite float > 0

`schedule.bindcraft2_3stage.hard_iters` — Stage-3 hard STE iterations.<br>
`int` · Default `15` · Unit `steps` · int >= 0

`schedule.bindcraft2_3stage.learning_rate` — Base learning rate.<br>
`float` · Default `0.1` · finite float >= 0

`schedule.bindcraft2_3stage.logit_iters` — Stage-1 logits transition iterations.<br>
`int` · Default `75` · Unit `steps` · int >= 0

`schedule.bindcraft2_3stage.recycle_count` — AF3 recycle count.<br>
`int` · Default `0` · Unit `recycles` · int >= 0

`schedule.bindcraft2_3stage.recycle_grad_mode` — Recycle differentiation strategy.<br>
`str` · Default `'full'` · one of `{'full', 'last_only'}`

</details>

<details>
<summary>ColabDesign preset</summary>

`schedule.colabdesign_3stage.aa_bias` — Optional per-amino-acid logit bias.<br>
`list|table` · Default `None` · Unit `logits` · Allows null · finite 20-AA bias vector `(20,)` or per-var mapping `{var_id: (L_v, 20)}`, or null

`schedule.colabdesign_3stage.allowed_aa_mask` — Optional allowed amino-acid mask.<br>
`table` · Default `None` · Allows null · per-var mapping `{var_id: boolean (L_v, 20) mask}` (`>=1 True/row`), or null

`schedule.colabdesign_3stage.alpha` — Logits scaling factor alpha.<br>
`float` · Default `2.0` · finite float > 0

`schedule.colabdesign_3stage.atomic_feature_mode` — Atomic feature strategy.<br>
`str` · Default `'dynamic_argmax'` · one of `{'dynamic_argmax', 'fixed_x'}`

`schedule.colabdesign_3stage.end_temperature` — Final annealed softmax temperature.<br>
`float` · Default `0.01` · finite float > 0

`schedule.colabdesign_3stage.hard_iters` — Stage-3 hard STE refinement iterations.<br>
`int` · Default `10` · Unit `steps` · int >= 0

`schedule.colabdesign_3stage.learning_rate` — Base learning rate across preset stages.<br>
`float` · Default `0.1` · finite float >= 0

`schedule.colabdesign_3stage.pssm_hard` — Use `hard_ste` instead of `pseudo` for MSA profile channel.<br>
`bool` · Default `False` · bool

`schedule.colabdesign_3stage.ramp_recycles` — Linearly ramp recycles during Stage 1.<br>
`bool` · Default `False` · bool

`schedule.colabdesign_3stage.recycle_count` — Target AF3 recycle count.<br>
`int` · Default `0` · Unit `recycles` · int >= 0

`schedule.colabdesign_3stage.recycle_grad_mode` — Recycle differentiation strategy.<br>
`str` · Default `'full'` · one of `{'full', 'last_only'}`

`schedule.colabdesign_3stage.soft_iters` — Stage-1 logits-to-soft transition iterations.<br>
`int` · Default `300` · Unit `steps` · int >= 0

`schedule.colabdesign_3stage.temp_iters` — Stage-2 temperature annealing iterations.<br>
`int` · Default `100` · Unit `steps` · int >= 0

</details>

<details>
<summary>Constant schedule</summary>

`schedule.constant.aa_bias` — Optional per-amino-acid logit bias.<br>
`list|table` · Default `None` · Unit `logits` · Allows null · finite 20-AA bias vector `(20,)` or per-var mapping `{var_id: (L_v, 20)}`, or null

`schedule.constant.allowed_aa_mask` — Optional allowed amino-acid mask.<br>
`table` · Default `None` · Allows null · per-var mapping `{var_id: boolean (L_v, 20) mask}` (`>=1 True/row`), or null

`schedule.constant.alpha` — Fixed logits scaling factor alpha.<br>
`float` · Default `2.0` · finite float > 0

`schedule.constant.atomic_feature_mode` — Fixed atomic feature strategy.<br>
`str` · Default `'dynamic_argmax'` · one of `{'dynamic_argmax', 'fixed_x'}`

`schedule.constant.bias_placement` — Placement of `aa_bias` relative to temperature scaling.<br>
`str` · Default `'pre_temp'` · one of `{'pre_temp', 'post_temp'}`

`schedule.constant.discrete_projection_mode` — Discrete projection rule.<br>
`str` · Default `'logits_argmax'` · one of `{'logits_argmax', 'probs_argmax'}`

`schedule.constant.hard_weight` — Fixed hard sequence weight.<br>
`float` · Default `0.0` · finite float in `[0, 1]`

`schedule.constant.learning_rate` — Optional fixed learning rate override.<br>
`float` · Default `None` · Allows null · finite float >= 0 or null

`schedule.constant.logits_mask_zero` — Zero disallowed amino-acid logits.<br>
`bool` · Default `True` · bool

`schedule.constant.loss_params` — Constant auxiliary loss schedule parameters.<br>
`table` · Default `mappingproxy({})` · finite JSON-serializable mapping

`schedule.constant.mode` — Fixed sequence representation mode for constant schedule.<br>
`str` · Default `'soft'` · one of `{'logits', 'soft', 'hard'}`

`schedule.constant.msa_query_grad` — Allow gradients through MSA query channel.<br>
`bool` · Default `True` · bool

`schedule.constant.msa_query_source` — MSA query channel source.<br>
`str` · Default `'pseudo'` · one of `{'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'}`

`schedule.constant.opt_params` — Constant auxiliary optimizer schedule parameters.<br>
`table` · Default `mappingproxy({})` · finite JSON-serializable mapping

`schedule.constant.phase_id` — Phase identifier for constant schedule.<br>
`str` · Default `'constant'` · non-empty string

`schedule.constant.profile_grad` — Allow gradients through MSA profile channel.<br>
`bool` · Default `True` · bool

`schedule.constant.profile_source` — MSA profile channel source.<br>
`str` · Default `'pseudo'` · one of `{'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'}`

`schedule.constant.recycle_count` — Fixed AF3 recycle count.<br>
`int` · Default `0` · Unit `recycles` · int >= 0

`schedule.constant.recycle_grad_mode` — Fixed recycle differentiation strategy.<br>
`str` · Default `'full'` · one of `{'full', 'last_only'}`

`schedule.constant.soft_weight` — Fixed soft sequence weight.<br>
`float` · Default `1.0` · finite float in `[0, 1]`

`schedule.constant.ste_backend` — Straight-through estimator gradient backend.<br>
`str` · Default `'softmax'` · one of `{'softmax', 'identity', 'none'}`

`schedule.constant.temperature` — Fixed softmax temperature.<br>
`float` · Default `1.0` · finite float > 0

`schedule.constant.token_seq_source` — Token sequence channel source.<br>
`str` · Default `'pseudo'` · one of `{'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'}`

`schedule.constant.total_steps` — Total number of optimization update steps for constant schedule.<br>
`int` · No default · Unit `steps` · Required · int >= 0

</details>

<details>
<summary>Curves and schedule type</summary>

`schedule.curve.curve` — Interpolation curve shape.<br>
`str` · Default `'linear'` · one of `{'constant', 'linear', 'quadratic_decay', 'cosine', 'exponential'}`

`schedule.curve.end` — Ending value of a `ParamCurve`.<br>
`float` · Default `None` · Allows null · finite real number respecting host parameter bounds (defaults to `start`)

`schedule.curve.endpoint_convention` — Progress endpoint normalization convention.<br>
`str` · Default `'zero_to_one'` · one of `{'zero_to_one', 'colabdesign_1based', 'switchcraft_0based'}`

`schedule.curve.start` — Starting value of a `ParamCurve`.<br>
`float` · No default · Required · finite real number respecting host parameter bounds

`schedule.kind` — Optimization schedule specification kind.<br>
`str` · Default `'phased'` · one of `{'phased', 'constant', 'colabdesign_3stage', 'bindcraft2_3stage', 'switchcraft_4stage'}`

</details>

<details>
<summary>Phase settings</summary>

`schedule.phases` — Ordered optimization phases defining representation, atomic mode, recycle, and curves.<br>
`list[table]` · Default `()` · list of `SchedulePhaseSpec` tables (when `kind='phased'`)

`schedule.phases[].aa_bias` — Optional per-amino-acid logit bias.<br>
`list|table` · Default `None` · Unit `logits` · Allows null · finite 20-AA bias vector `(20,)` or per-var mapping `{var_id: (L_v, 20)}`, or null

`schedule.phases[].allowed_aa_mask` — Optional per-variable allowed amino-acid mask.<br>
`table` · Default `None` · Allows null · per-var mapping `{var_id: boolean (L_v, 20) mask}` (`>=1 True/row`), or null

`schedule.phases[].alpha` — Logits scaling factor alpha.<br>
`float|curve` · Default `2.0` · finite float > 0 or `ParamCurve` table

`schedule.phases[].atomic_feature_mode` — Atomic feature strategy for this phase.<br>
`str` · Default `'dynamic_argmax'` · one of `{'dynamic_argmax', 'fixed_x'}`

`schedule.phases[].bias_placement` — Whether `aa_bias` is applied before or after temperature scaling.<br>
`str` · Default `'pre_temp'` · one of `{'pre_temp', 'post_temp'}`

`schedule.phases[].discrete_projection_mode` — Discrete projection rule producing `hard_aa_ids`.<br>
`str` · Default `'logits_argmax'` · one of `{'logits_argmax', 'probs_argmax'}`

`schedule.phases[].hard_weight` — Hard sequence straight-through interpolation weight.<br>
`float|curve` · Default `0.0` · finite float in `[0, 1]` or `ParamCurve` table

`schedule.phases[].learning_rate` — Optional phase-specific learning rate or curve.<br>
`float|curve` · Default `None` · Allows null · finite float >= 0, `ParamCurve` table, or null (uses optimizer default)

`schedule.phases[].logits_mask_zero` — Zero out disallowed amino-acid channels in continuous logits.<br>
`bool` · Default `True` · bool

`schedule.phases[].loss_params` — Phase-specific auxiliary loss schedule parameters.<br>
`table` · Default `mappingproxy({})` · finite JSON-serializable mapping

`schedule.phases[].mode` — Sequence representation mode for this phase.<br>
`str` · Default `'auto'` · one of `{'auto', 'logits', 'soft', 'hard'}`

`schedule.phases[].msa_query_grad` — Allow gradient flow through MSA query channel.<br>
`bool` · Default `True` · bool

`schedule.phases[].msa_query_source` — Sequence tensor source injected into MSA query channel.<br>
`str` · Default `'pseudo'` · one of `{'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'}`

`schedule.phases[].opt_params` — Phase-specific auxiliary optimizer schedule parameters.<br>
`table` · Default `mappingproxy({})` · finite JSON-serializable mapping

`schedule.phases[].phase_id` — Identifier for an optimization schedule phase.<br>
`str` · No default · Required · non-empty string

`schedule.phases[].profile_grad` — Allow gradient flow through MSA profile channel.<br>
`bool` · Default `True` · bool

`schedule.phases[].profile_source` — Sequence tensor source injected into MSA profile channel.<br>
`str` · Default `'pseudo'` · one of `{'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'}`

`schedule.phases[].recycle_count` — Number of AF3 recycles in this phase.<br>
`int|curve` · Default `0` · Unit `recycles` · int >= 0 or `ParamCurve` table with values >= 0

`schedule.phases[].recycle_grad_mode` — Differentiation strategy across AF3 recycles (CUDA implementations resolve omitted default to `'last_only'`, and non-CUDA keeps `'full'`).<br>
`str` · Default `'full'` · one of `{'full', 'last_only'}`

`schedule.phases[].soft_weight` — Soft sequence interpolation weight.<br>
`float|curve` · Default `1.0` · finite float in `[0, 1]` or `ParamCurve` table

`schedule.phases[].ste_backend` — Straight-through estimator gradient backend for hard mode.<br>
`str` · Default `'softmax'` · one of `{'softmax', 'identity', 'none'}`

`schedule.phases[].step_scale` — Multiplicative learning-rate step scale.<br>
`float|curve` · Default `1.0` · finite float >= 0 or `ParamCurve` table

`schedule.phases[].steps` — Number of optimization update steps in this phase.<br>
`int` · Default `1` · Unit `steps` · int >= 1

`schedule.phases[].temp_lr_scaling` — Scale learning rate by active temperature.<br>
`bool` · Default `False` · bool

`schedule.phases[].temperature` — Softmax temperature for sequence representation.<br>
`float|curve` · Default `1.0` · finite float > 0 or `ParamCurve` table

`schedule.phases[].token_seq_source` — Sequence tensor source injected into token sequence channel.<br>
`str` · Default `'pseudo'` · one of `{'pseudo', 'soft', 'pssm', 'hard_ste', 'hard_stop'}`

</details>

<details>
<summary>SwitchCraft preset</summary>

`schedule.switchcraft_4stage.aa_bias` — Optional per-amino-acid logit bias.<br>
`list|table` · Default `None` · Unit `logits` · Allows null · finite 20-AA bias vector `(20,)` or per-var mapping `{var_id: (L_v, 20)}`, or null

`schedule.switchcraft_4stage.allowed_aa_mask` — Optional allowed amino-acid mask.<br>
`table` · Default `None` · Allows null · per-var mapping `{var_id: boolean (L_v, 20) mask}` (`>=1 True/row`), or null

`schedule.switchcraft_4stage.alpha` — Logits scaling factor alpha.<br>
`float` · Default `2.0` · finite float > 0

`schedule.switchcraft_4stage.anneal_iters` — Stage-3 annealing iterations.<br>
`int` · Default `100` · Unit `steps` · int >= 0

`schedule.switchcraft_4stage.atomic_feature_mode` — Atomic feature strategy (SwitchCraft defaults to `fixed_x`).<br>
`str` · Default `'fixed_x'` · one of `{'dynamic_argmax', 'fixed_x'}`

`schedule.switchcraft_4stage.end_temperature` — Final annealed temperature.<br>
`float` · Default `0.01` · finite float > 0

`schedule.switchcraft_4stage.explore_iters` — Stage-2 exploration iterations.<br>
`int` · Default `100` · Unit `steps` · int >= 0

`schedule.switchcraft_4stage.hard_iters` — Stage-4 hard STE iterations.<br>
`int` · Default `10` · Unit `steps` · int >= 0

`schedule.switchcraft_4stage.learning_rate` — Post-warmup learning rate.<br>
`float` · Default `0.1` · finite float >= 0

`schedule.switchcraft_4stage.recycle_count` — AF3 recycle count.<br>
`int` · Default `0` · Unit `recycles` · int >= 0

`schedule.switchcraft_4stage.recycle_grad_mode` — Recycle differentiation strategy.<br>
`str` · Default `'full'` · one of `{'full', 'last_only'}`

`schedule.switchcraft_4stage.warmup_iters` — Stage-1 warmup iterations.<br>
`int` · Default `30` · Unit `steps` · int >= 0

`schedule.switchcraft_4stage.warmup_lr` — Stage-1 warmup learning rate.<br>
`float` · Default `0.2` · finite float >= 0

</details>

<details>
<summary>Final step</summary>

`schedule.terminal_rule` — Closed-interval `[0, N]` terminal state rule for phased schedules.<br>
`str` · Default `'last_phase_end'` · one of `{'last_phase_end', 'explicit'}`

`schedule.terminal_spec` — Explicit terminal state specification at step `k=N`.<br>
`table` · Default `None` · Allows null · `SchedulePhaseSpec` table (required if `terminal_rule='explicit'` or `phases` empty)

</details>

## `version` (1 parameter)

<details>
<summary>Configuration version</summary>

`version` — Configuration schema version (v1 only, no implicit migration).<br>
`int` · No default · Required · Cannot override · `== 1`

</details>
