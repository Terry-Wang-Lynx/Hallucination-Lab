# Pocket Design

[Examples](../README.md) · [README](../../README.md) · [简体中文](README.zh-CN.md)

Pocket Design redesigns an existing small-molecule binding pocket or designs a new pocket on an existing single- or multi-chain protein scaffold for one or more given ligands (`ccd`, `smiles`, or `user_ccd`). Reference scaffold structures are optional. The built-in example redesigns 18 pocket positions on an NTF2-like scaffold (`8UQF`) bound to cortisol (`HCY`).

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
hallucination-lab-pocket check --operation run --weights "$AF3_WEIGHTS"

# 2. GPU run (default 100 steps, balanced_cuda)
hallucination-lab-pocket run --weights "$AF3_WEIGHTS" --output ./runs/pocket_s0

# 3. Confirm completion (run_status="COMPLETED") and export
hallucination-lab-pocket status --run-dir ./runs/pocket_s0
hallucination-lab-pocket export --run-dir ./runs/pocket_s0 --output ./exports/pocket_s0 --format markdown
```

Use a new `--output` directory for each run or export. Common extra commands:

```bash
# Score the wild-type 8UQF pocket sequence on GPU without creating a run directory
hallucination-lab-pocket score --wt --weights "$AF3_WEIGHTS"

# Switch compute implementation (native | balanced_jax | balanced_cuda | fast)
hallucination-lab-pocket run --weights "$AF3_WEIGHTS" --implementation native --output ./runs/pocket_native

# Multi-seed batch in one GPU process
hallucination-lab-pocket batch --seeds 0,1,2 --weights "$AF3_WEIGHTS" --output ./runs/pocket_batch
```

Single-run checkpoint/resume and batch resume follow the core engine workflow ([Batch runtime](../../docs/batch-runtime.md)).

## Default configuration

| Item | Built-in preset (`ntf2_cortisol`) |
| --- | --- |
| Protein scaffold | Chain `A`: NTF2-like `hcy129_mpnn5` (135 aa, PDB `8UQF` chain A, `num_msa = 2`) |
| Ligand (fixed) | Chain `C`: cortisol (CCD `HCY`) |
| Editable region | 18 pocket residues (`20, 21, 24, 56, 59, 60, 63, 68, 70, 94, 96, 105, 107, 109, 111, 125, 127, 129`, 1-based); remaining 117 scaffold residues stay fixed |
| Reference scaffold | 1,102 fixed-scaffold Cβ–Cβ (Cα for Gly) distance bins from `8UQF` (`scaffold_weight = 0.25`) |
| Initialization | `init_mode = "random"`, `init_std = 0.02`, `root_seed = 0`, `feature_seed = 101`, `token_buckets = [192]` |
| Schedule and optimizer | `colabdesign_3stage` (`40` soft + `40` temp + `20` hard = 100 steps, `recycle_count = 1`), `Adam` (`learning_rate = 0.1`) |
| Backend | Default `balanced_cuda`; supports `native`, `balanced_jax`, `balanced_cuda`, `fast` |

The same-directory static config [`ntf2_cortisol.toml`](ntf2_cortisol.toml) matches the built-in preset and can be copied for file-based edits or run with the general CLI (`hallucination-lab run --config examples/pocket/ntf2_cortisol.toml --loss-impl hallucination_lab.applications.pocket.loss:build_pocket_loss ...`). Inspect the compiled JSON configuration anytime with `hallucination-lab-pocket show-config`.

## Use your own inputs

Use the Python API (`hallucination_lab.applications.pocket`) to replace the ligand, design a new pocket without a reference structure, or define multi-chain pockets with multiple ligands:

```python
from hallucination_lab.applications import pocket

# Example 1: New pocket on an existing scaffold without a reference structure (SMILES ligand)
cfg_new_pocket = pocket.build_pocket_config(
    preset=None,
    sequence="REPLACE_WITH_YOUR_SCAFFOLD_SEQUENCE",
    pocket_residues_1based=[15, 18, 22, 45, 48, 72, 75, 90],
    ligand={"kind": "smiles", "chain_id": "C", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
    weights_path="/path/to/af3.bin",
)

# Example 2: Multi-chain pocket + multiple ligands + optional mmCIF/PDB scaffold reference
cfg_multi = pocket.build_pocket_config(
    preset=None,
    protein_chains=[
        {"chain_id": "A", "sequence": "REPLACE_WITH_CHAIN_A"},
        {"chain_id": "B", "sequence": "REPLACE_WITH_CHAIN_B"},
    ],
    pocket_residues_1based={"A": [12, 16, 40], "B": [25, 29, 52]},
    ligands=[
        {"kind": "ccd", "chain_id": "C", "ccd_ids": ["HCY"]},
        {"kind": "smiles", "chain_id": "D", "smiles": "CCO"},
    ],
    ligand_pocket_map={"C": {"A": [12, 16], "B": [25]}, "D": {"A": [40], "B": [29, 52]}},  # optional
    reference_structure="/path/to/scaffold.cif",  # optional (.cif/.mmcif/.pdb); omit for no reference
    weights_path="/path/to/af3.bin",
)

pocket.check(target_operation="run", config=cfg_new_pocket)
pocket.run(output_dir="./runs/pocket_new", config=cfg_new_pocket)
pocket.export(run_dir="./runs/pocket_new", output_dir="./exports/pocket_new", format="markdown")
```

Supported ligand formats are `ccd` (`ccd_ids`), `smiles` (`smiles`), and `user_ccd` (`ccd_ids` together with `user_ccd_mmcif` or `user_ccd_path`). Multi-model reference files use the first model. To disable reference scaffold supervision on the built-in preset, pass `use_reference_scaffold=False` in Python or `--set 'loss.params.scaffold_weight=0.0'` on the CLI.

## Loss and tunable defaults

`PocketDesignLoss` (`hallucination_lab.applications.pocket.design_loss`) combines three ligand-averaged distogram terms (`pocket_contact`, `ligand_coverage`, `pocket_entropy`) with a single `scaffold_preservation` term (`total = 0.45 * pocket_contact + 0.35 * ligand_coverage + 0.20 * pocket_entropy + 0.25 * scaffold_preservation`):

| Term | Default weight | Key tunable defaults | Meaning |
| --- | ---: | --- | --- |
| `pocket_contact` | `0.45` | `clash_cutoff_A = 2.3125`, `contact_cutoff_A = 8.0`, `pocket_top_k = 3` | Pocket-residue to ligand-atom top-k contact NLL / `ln(64)`, selecting distogram bins by lower edge (`clash_cutoff_A <= lower < contact_cutoff_A`, default bins 1–19) |
| `ligand_coverage` | `0.35` | `clash_cutoff_A = 2.3125`, `contact_cutoff_A = 8.0`, `ligand_top_k = 2` | Ligand-atom to pocket-residue top-k contact NLL / `ln(64)`, selecting distogram bins by lower edge (`clash_cutoff_A <= lower < contact_cutoff_A`, default bins 1–19) |
| `pocket_entropy` | `0.20` | — | Mean normalized distogram Shannon entropy across pocket–ligand pairs |
| `scaffold_preservation` | `0.25` (`0.0` without reference) | `reference_structure` / `reference_scaffold_pairs` | Fixed-scaffold reference distogram cross-entropy / `ln(64)` (Cβ, Cα for Gly; missing sites skipped; `0` without reference) |

Default weights, distance cutoffs, and top-k parameters can be adjusted in `[loss.params]`, via `--set 'loss.params.<key>=...'`, or in `build_pocket_config(...)`. Optimization outputs discrete sequences and distogram predictions.

## Outputs

After `export --format markdown`, start with `./exports/pocket_s0/report.md`. Structured outputs live in the same directory:

- `summary.json`: run status, chain and ligand assignments, and the `final` and `best` discrete sequences and scores.
  - `final` is the sequence from the last completed step (`commit 100` under the default 40+40+20 schedule).
  - `best` is the sequence with the lowest discrete evaluation score across comparable commits (`0..N`), breaking ties by the earliest step.
- `history.json`: per-step optimization and evaluation scores, including `pocket_contact`, `ligand_coverage`, `pocket_entropy`, `scaffold_preservation`, and unnormalized diagnostics (`pocket_contact_nll`, `ligand_coverage_nll`, `scaffold_nll`).
- `resolved_config.json` and `distograms/`: effective config and exported distogram arrays. Actual backend execution and any JAX fallback are recorded in `runs/pocket_s0/revisions/manifest_*.json` and `report.md`.

## Reference

NTF2-like cortisol-binding scaffold (`hcy129_mpnn5`) and bound cortisol complex from RCSB PDB [8UQF](https://www.rcsb.org/structure/8UQF) ([Lee et al., *Nature Communications*, 2026](https://doi.org/10.1038/s41467-026-70953-8)); cortisol ligand definition from RCSB CCD [HCY](https://www.rcsb.org/ligand/HCY).
