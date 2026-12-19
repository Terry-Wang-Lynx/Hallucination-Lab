# Protein Binder Design

[Examples](../README.md) · [README](../../README.md) · [简体中文](README.zh-CN.md)

Protein Binder Design designs a de novo protein binder or redesigns an existing binder (in full or at selected residues) against a fixed single- or multi-chain protein target. Plain protein sequences work directly with no CDR or antibody annotations. The built-in example designs an 80-residue binder against hen egg-white lysozyme (HEL).

**Recommended tool** [BindCraft2](https://www.pacesalab.com/bindcraft) is a dedicated pipeline for protein binder design.

[Quick start](#quick-start) · [Default configuration](#default-configuration) · [Use your own inputs](#use-your-own-inputs) · [Loss and tunable defaults](#loss-and-tunable-defaults) · [Outputs](#outputs) · [Reference](#reference)

## Quick start

Follow the [installation guide](../../docs/getting-started.md#prerequisites), then set your local `af3.bin` weights path and disable JAX GPU memory preallocation once in the current Bash session:

```bash
AF3_WEIGHTS="/path/to/af3.bin"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

Run a read-only CPU preflight check, then run on a GPU and export results:

```bash
# 1. CPU preflight (confirm request_status="DONE" and payload.ok=true)
hallucination-lab-binder check --operation run --weights "$AF3_WEIGHTS"

# 2. GPU run (default 100 steps, balanced_cuda)
hallucination-lab-binder run --weights "$AF3_WEIGHTS" --output ./runs/binder_s0

# 3. Confirm completion (run_status="COMPLETED") and export
hallucination-lab-binder status --run-dir ./runs/binder_s0
hallucination-lab-binder export --run-dir ./runs/binder_s0 --output ./exports/binder_s0 --format markdown
```

Use a new `--output` directory for each run or export. Common extra commands:

```bash
# Score an explicit candidate binder sequence on GPU (de novo presets have no wild-type binder; use --wt only when redesigning an existing binder sequence)
hallucination-lab-binder score --weights "$AF3_WEIGHTS" --var-seq "binder=REPLACE_WITH_80AA_SEQUENCE"

# Switch compute implementation (native | balanced_jax | balanced_cuda | fast)
hallucination-lab-binder run --weights "$AF3_WEIGHTS" --implementation native --output ./runs/binder_native

# Multi-seed batch in one GPU process
hallucination-lab-binder batch --seeds 0,1,2 --weights "$AF3_WEIGHTS" --output ./runs/binder_batch
```

Single-run checkpoint/resume and batch resume follow the core engine workflow ([Batch runtime](../../docs/batch-runtime.md)).

## Default configuration

| Item | Built-in preset (`hel_binder`) |
| --- | --- |
| Target (fixed) | Chain `A`: HEL (129 aa, PDB `6JB8` chain B), 64-sequence fixed MSA ([`hel_fixed64.a3m`](hel_fixed64.a3m), `num_msa = 64`), hotspots `A: [52, 61, 101, 103]` |
| Binder | Chain `B`: 80-residue de novo chain (`binder = 80`, all 80 positions editable) |
| Initialization | `init_mode = "random"`, `init_std = 0.02`, `root_seed = 0`, `feature_seed = 101` |
| Schedule and optimizer | `colabdesign_3stage` (`40` soft + `40` temp + `20` hard = 100 steps, `recycle_count = 1`), `Adam` (`learning_rate = 0.1`) |
| Backend | Default `balanced_cuda`; supports `native`, `balanced_jax`, `balanced_cuda`, `fast` |

The same-directory static config [`hel_binder.toml`](hel_binder.toml) matches the built-in preset and can be copied for file-based edits or run with the general CLI (`hallucination-lab run --config examples/binder/hel_binder.toml --loss-impl hallucination_lab.applications.binder.loss:build_binder_loss ...`). Inspect the compiled JSON configuration anytime with `hallucination-lab-binder show-config`.

## Use your own inputs

Use the Python API (`hallucination_lab.applications.binder`) for de novo design, full or partial binder redesign, and single- or multi-chain fixed targets:

```python
from hallucination_lab.applications import binder

# Example 1: De novo binder of custom length against a single-chain target (hotspots optional)
cfg_denovo = binder.build_binder_config(
    preset=None,
    target_sequence="REPLACE_WITH_TARGET_SEQUENCE",
    target_unpaired_msa_path="/path/to/target.a3m",  # optional
    hotspot_residues_1based=[18, 22, 45],            # optional; if omitted, loss scores best contact sites in current prediction
    binder_length=70,
    weights_path="/path/to/af3.bin",
)

# Example 2: Partial redesign of an existing binder against a multi-chain fixed target
cfg_redesign = binder.build_binder_config(
    preset=None,
    target_chains=[
        {"chain_id": "A", "sequence": "REPLACE_WITH_TARGET_CHAIN_A"},
        {"chain_id": "C", "sequence": "REPLACE_WITH_TARGET_CHAIN_C"},
    ],
    hotspot_residues_1based={"A": [15, 19], "C": [40, 44]},
    binder_sequence="REPLACE_WITH_EXISTING_BINDER_SEQUENCE",
    binder_chain_id="B",
    editable_residues_1based=[10, 11, 12, 13, 14, 15],  # omit to redesign the full binder sequence
    init_mode="wt_noisy",                                # default when binder_sequence is given
    weights_path="/path/to/af3.bin",
)

binder.check(target_operation="run", config=cfg_redesign)
binder.run(output_dir="./runs/binder_redesign", config=cfg_redesign)
binder.export(run_dir="./runs/binder_redesign", output_dir="./exports/binder_redesign", format="markdown")
```

For quick CLI tweaks on the default preset or a copied TOML, pass repeatable `--set` overrides (see [Parameter Reference](../../docs/parameter-reference.md)):

```bash
hallucination-lab-binder run \
  --weights "$AF3_WEIGHTS" \
  --set 'run.root_seed=7' \
  --set 'loss.params.interface_cutoff_A=12.0' \
  --output ./runs/binder_s7
```

## Loss and tunable defaults

`BinderDesignLoss` (`hallucination_lab.applications.binder.design_loss`) is an independent coordinate-free distogram objective (`total = 0.50 * interface_contact + 0.30 * binder_folding + 0.20 * interface_entropy`):

| Term | Default weight | Key tunable defaults | Meaning |
| --- | ---: | --- | --- |
| `interface_contact` | `0.50` | `interface_cutoff_A = 14.0`, `interface_top_k = 8`, `binder_target_top_k = 2`, `interface_patch_size = 12` | Target–binder contact NLL / `ln(64)` (anchored to hotspots when set; otherwise evaluates the top `interface_patch_size` best-contacting sites in the current prediction) |
| `binder_folding` | `0.30` | `intra_cutoff_A = 14.0`, `intra_top_k = 2`, `intra_seqsep = 9` | Intra-binder long-range contact NLL / `ln(64)` |
| `interface_entropy` | `0.20` | — | Mean normalized distogram Shannon entropy across active target–binder pairs |

Default weights, distance cutoffs, and top-k/patch parameters can be adjusted in `[loss.params]` or via `--set 'loss.params.<key>=...'` (pass weights directly to `build_binder_config(...)` and other loss fields via `overrides`). Optimization outputs discrete sequences and distogram predictions.

## Outputs

After `export --format markdown`, start with `./exports/binder_s0/report.md`. Structured outputs live in the same directory:

- `summary.json`: run status, chain assignments, and the `final` and `best` discrete sequences and scores.
  - `final` is the sequence from the last completed step (`commit 100` under the default 40+40+20 schedule).
  - `best` is the sequence with the lowest discrete evaluation score across comparable commits (`0..N`), breaking ties by the earliest step.
- `history.json`: per-step optimization and evaluation scores, including `interface_contact`, `binder_folding`, `interface_entropy`, and diagnostics (`interface_contact_nll`, `binder_folding_nll`, `binder_entropy`).
- `resolved_config.json` and `distograms/`: effective config and exported distogram arrays. Actual backend execution and any JAX fallback are recorded in `runs/binder_s0/revisions/manifest_*.json` and `report.md`.

## Reference

Target HEL sequence from RCSB PDB [6JB8](https://www.rcsb.org/structure/6JB8) chain B ([Akiba et al., *Scientific Reports*, 2019](https://doi.org/10.1038/s41598-019-50722-y)); UniProt `P00698`.
