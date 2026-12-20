# De novo Design

[Examples](../README.md) · [README](../../README.md) · [简体中文](README.zh-CN.md)

De novo Design generates a single-chain protein from scratch by length, or redesigns an existing chain in full or at selected positions, with optional helix bias. The built-in example (`monomer_100`) designs a 100-residue single chain without templates or extra MSA rows. For multi-chain complexes see [Multi-chain Design](../multichain/README.md); for small-molecule binding see [Ligand Binder Design](../ligand_binder/README.md) or [Pocket Design](../pocket/README.md).

[Quick start](#quick-start) · [Default configuration](#default-configuration) · [Use your own inputs](#use-your-own-inputs) · [Loss and tunable defaults](#loss-and-tunable-defaults) · [Outputs](#outputs) · [Reference](#reference)

## Quick start

After [installation](../../docs/getting-started.md#prerequisites), set your local `af3.bin` path and run a CPU preflight, GPU job, and export:

```bash
AF3_WEIGHTS="/path/to/af3.bin"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 1. CPU preflight (confirm request_status="DONE" and payload.ok=true)
hallucination-lab-denovo check --operation run --weights "$AF3_WEIGHTS"

# 2. GPU run (100-residue chain, 100 steps, balanced_cuda)
hallucination-lab-denovo run --weights "$AF3_WEIGHTS" --output ./runs/denovo_s0

# 3. Confirm completion (run_status="COMPLETED") and export
hallucination-lab-denovo status --run-dir ./runs/denovo_s0
hallucination-lab-denovo export --run-dir ./runs/denovo_s0 --output ./exports/denovo_s0 --format markdown
```

Use a new `--output` directory for each run or export. Common extra commands (from the repository root):

```bash
# Run from the bundled TOML config
hallucination-lab-denovo run --config examples/denovo/monomer_100.toml --weights "$AF3_WEIGHTS" --output ./runs/denovo_toml

# Score an explicit candidate sequence on GPU (use --wt only when redesigning an existing sequence)
hallucination-lab-denovo score --weights "$AF3_WEIGHTS" --var-seq "denovo=REPLACE_WITH_100AA_SEQUENCE"

# Optional helix bias: positive encourages helices, negative suppresses them, or restrict to an interval
hallucination-lab-denovo run --weights "$AF3_WEIGHTS" --set 'loss.params.helix_bias=0.5' --output ./runs/denovo_helix_pos
hallucination-lab-denovo run --weights "$AF3_WEIGHTS" --set 'loss.params.helix_bias=-0.5' --output ./runs/denovo_helix_neg
hallucination-lab-denovo run --weights "$AF3_WEIGHTS" \
  --set 'loss.params.helix_bias_regions=[{chain_id="A", start_1based=15, end_1based=45, bias=0.5}]' \
  --output ./runs/denovo_helix_local

# Switch compute implementation (native | balanced_jax | balanced_cuda | fast) or run a multi-seed batch
hallucination-lab-denovo run --weights "$AF3_WEIGHTS" --implementation native --output ./runs/denovo_native
hallucination-lab-denovo batch --seeds 0,1,2 --weights "$AF3_WEIGHTS" --output ./runs/denovo_batch
```

Checkpoint/resume and batch resume follow the core workflow ([API and CLI](../../docs/api-and-cli.md#snapshots-resume-control-and-export), [Batch runtime](../../docs/batch-runtime.md)).

## Default configuration

| Item | Built-in preset (`monomer_100`) |
| --- | --- |
| Protein chain | Chain `A`: 100 aa, de novo (`var_id = "denovo"`, query-only `num_msa = 2`, no templates) |
| Initialization | `init_mode = "random"`, `init_std = 0.02`, `root_seed = 0`, `feature_seed = 101`, `token_buckets = [128]` |
| Schedule and optimizer | `colabdesign_3stage` (`40` soft + `40` temp + `20` hard = 100 steps, `recycle_count = 1`), `Adam` (`learning_rate = 0.1`) |
| Backend | Default `balanced_cuda`; supports `native`, `balanced_jax`, `balanced_cuda`, and `fast` |

[`monomer_100.toml`](monomer_100.toml) matches this preset for file edits or the core CLI (`hallucination-lab run --config examples/denovo/monomer_100.toml --loss-impl hallucination_lab.applications.denovo.loss:build_denovo_loss ...`). Inspect the compiled JSON config with `hallucination-lab-denovo show-config`.

## Use your own inputs

Use `hallucination_lab.applications.denovo` to customize your own design run. The two examples below are independent. Replace `/path/to/af3.bin` to run the first example, and also supply your own sequence in the second example.

### De novo single-chain design

```python
from hallucination_lab.applications import denovo

cfg_denovo = denovo.build_denovo_config(
    preset=None,
    length=120,
    fixed_residues_1based={10: "C", 25: "H"},  # optional
    helix_bias_regions=[{"chain_id": "A", "start_1based": 15, "end_1based": 45, "bias": 0.5}],
    weights_path="/path/to/af3.bin",
)

denovo.check(target_operation="run", config=cfg_denovo)
denovo.run(output_dir="./runs/denovo_120", config=cfg_denovo)
denovo.export(run_dir="./runs/denovo_120", output_dir="./exports/denovo_120", format="markdown")
```

### Partial redesign of an existing sequence

```python
from hallucination_lab.applications import denovo

cfg_redesign = denovo.build_denovo_config(
    preset=None,
    sequence="REPLACE_WITH_EXISTING_SEQUENCE",
    editable_residues_1based=[12, 13, 14, 15, 30, 31, 32],  # omit for full-chain redesign
    # unpaired_msa_path="/path/to/query.a3m",               # optional; also supports paired_msa_path and templates
    init_mode="wt_noisy",
    weights_path="/path/to/af3.bin",
)

denovo.check(target_operation="run", config=cfg_redesign)
denovo.run(output_dir="./runs/denovo_redesign", config=cfg_redesign)
denovo.export(run_dir="./runs/denovo_redesign", output_dir="./exports/denovo_redesign", format="markdown")
```

With `sequence`, lock positions via `fixed_residues_1based` (`[pos, ...]` or `{pos: aa}`) or list mutable sites via `editable_residues_1based`. For quick CLI edits use repeatable `--set` overrides (e.g. `--set 'run.root_seed=7' --set 'schedule.learning_rate=0.05'`; see [Parameter reference](../../docs/parameter-reference.md)), or plug in custom losses/optimizers via `--loss-impl` and `--optimizer-impl`.

## Loss and tunable defaults

`DenovoDesignLoss` (`hallucination_lab.applications.denovo.design_loss`) minimizes `F = 0.80 * intra_contact + 0.20 * intra_entropy` (lower is better), plus an optional additive helix bias:

| Term | Default weight | Tunable defaults | Meaning |
| --- | ---: | --- | --- |
| `intra_contact` | `0.80` | `intra_cutoff_A = 14.0`, `intra_top_k = 2`, `intra_seqsep = 9` | Long-range (`\|i - j\| >= intra_seqsep`) contact NLL (`-log(P + 1e-8) / ln(64)`) from AF3 distogram lower bin edges; each residue averages its best `intra_top_k` valid contacts |
| `intra_entropy` | `0.20` | — | Mean normalized Shannon entropy (`/ ln(64)`) across all valid long-range pairs |
| `helix_bias` / `helix_bias_regions` | `0.0` (off) | `helix_cutoff_A = 6.0` | Optional additive `-bias * mean(P)` on same-chain, same-interval `(i, i+3)` pairs (`< 6.0 Å`); positive encourages helices, negative suppresses them, `0` leaves `base_loss` unchanged |

`helix_bias_regions` entries take `chain_id` (optional), 1-based inclusive `start_1based` / `end_1based` (`end - start >= 3`; omit both for the full chain), and `bias`. Negative helix bias does not guarantee a specific β-sheet fold. When comparing different bias weights, compare `base_loss` alongside total score, and verify candidate folds across multiple seeds with independent 3D structure prediction.

## Outputs

After `export --format markdown`, start with `./exports/denovo_s0/report.md`:

- `summary.json`: run status and `final` (last completed step) and `best` (lowest comparable discrete evaluation score, earliest step on ties) sequences and scores.
- `history.json`: per-step scores including `base_loss`, `folding`, `intra_contact`, `intra_entropy`, `intra_contact_nll`, per-chain terms (`folding:A`, `intra_contact:A`, `intra_entropy:A`), and `helix_bias_loss` (`helix_contact_prob` or per-region keys when active).
- `resolved_config.json` and `distograms/`: effective config and exported distograms; actual backend and any JAX fallback are recorded in `runs/denovo_s0/revisions/manifest_*.json` and `report.md`.

## Reference

- [ColabDesign](https://github.com/sokrypton/ColabDesign/blob/main/colabdesign/af/loss.py#L283-L309) and [BindCraft](https://github.com/martinpacesa/BindCraft/blob/main/functions/colabdesign_utils.py#L352-L376) — distogram contact, entropy, and helix-bias conventions.
