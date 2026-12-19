# VHH CDR Redesign

[Examples](../README.md) · [README](../../README.md) · [简体中文](README.zh-CN.md)

VHH CDR Redesign edits selected CDR positions on an existing nanobody (VHH) while keeping the framework, unselected CDRs, and single- or multi-chain target fixed. The built-in example pairs hen egg-white lysozyme (HEL) with the D3-L11 VHH and runs without writing a config file.

**Recommended tools** [BindCraft2](https://www.pacesalab.com/bindcraft) supports VHH design. [Germinal](https://github.com/SantiagoMille/germinal) focuses on epitope-specific antibody design.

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
hallucination-lab-vhh check --operation run --weights "$AF3_WEIGHTS"

# 2. GPU run (default 100 steps, balanced_cuda)
hallucination-lab-vhh run --weights "$AF3_WEIGHTS" --output ./runs/vhh_s0

# 3. Confirm completion (run_status="COMPLETED") and export
hallucination-lab-vhh status --run-dir ./runs/vhh_s0
hallucination-lab-vhh export --run-dir ./runs/vhh_s0 --output ./exports/vhh_s0 --format markdown
```

Use a new `--output` directory for each run or export. Common extra commands:

```bash
# Score the wild-type D3-L11 sequence on GPU without creating a run directory
hallucination-lab-vhh score --wt --weights "$AF3_WEIGHTS"

# Switch compute implementation (native | balanced_jax | balanced_cuda | fast)
hallucination-lab-vhh run --weights "$AF3_WEIGHTS" --implementation native --output ./runs/vhh_native

# Multi-seed batch in one GPU process
hallucination-lab-vhh batch --seeds 0,1,2 --weights "$AF3_WEIGHTS" --output ./runs/vhh_batch
```

Single-run checkpoint/resume and batch resume follow the core engine workflow ([Batch runtime](../../docs/batch-runtime.md)).

## Default configuration

| Item | Built-in preset (`hel_d3l11`) |
| --- | --- |
| Target (fixed) | Chain `A`: HEL (129 aa, PDB `6JB8` chain B), 64-sequence fixed MSA ([`hel_fixed64.a3m`](hel_fixed64.a3m), `num_msa = 64`), hotspots `A: [52, 61, 101, 103]` |
| VHH | Chain `B`: D3-L11 variable domain (127 aa, PDB `6JB8` chain A, residues 1–127) |
| Editable region | IMGT CDR1 (`26–33`), CDR2 (`51–58`), CDR3 (`97–116`), 36 residues total (`vhh_cdr`); 91 framework residues stay fixed |
| Initialization | `init_mode = "random"`, `init_std = 0.02`, `root_seed = 0`, `feature_seed = 101` |
| Schedule and optimizer | `colabdesign_3stage` (`40` soft + `40` temp + `20` hard = 100 steps, `recycle_count = 1`), `Adam` (`learning_rate = 0.1`) |
| Backend | Default `balanced_cuda`; supports `native`, `balanced_jax`, `balanced_cuda`, `fast` |

The same-directory static config [`hel_d3l11.toml`](hel_d3l11.toml) matches the built-in preset and can be copied for file-based edits or run with the general CLI (`hallucination-lab run --config examples/vhh/hel_d3l11.toml --loss-impl hallucination_lab.applications.vhh.loss:build_vhh_loss ...`). Inspect the compiled JSON configuration anytime with `hallucination-lab-vhh show-config`.

## Use your own inputs

Use the Python API (`hallucination_lab.applications.vhh`) to substitute your own target, VHH sequence, CDR spans, or editable CDR subset. Framework residues outside `cdr_spans_1based` / `cdr_residues_1based` are always held fixed and cannot be added to `editable_residues_1based`.

```python
from hallucination_lab.applications import vhh

# Example 1: Keep the built-in HEL + D3-L11 preset, edit CDR3 only, start near wild type
cfg_cdr3 = vhh.build_vhh_config(
    editable_cdrs=["CDR3"],
    init_mode="wt_noisy",
    weights_path="/path/to/af3.bin",
)

# Example 2: Custom multi-chain target + custom VHH (replace sequences and indices)
cfg_custom = vhh.build_vhh_config(
    preset=None,
    target_chains=[
        {"chain_id": "A", "sequence": "REPLACE_WITH_TARGET_CHAIN_A", "unpaired_msa_path": "/path/to/target_a.a3m"},
        {"chain_id": "C", "sequence": "REPLACE_WITH_TARGET_CHAIN_C"},
    ],
    hotspot_residues_1based={"A": [30, 35, 42]},  # optional; omit or pass None to use all target residues
    vhh_sequence="REPLACE_WITH_YOUR_VHH_SEQUENCE",
    vhh_chain_id="B",
    cdr_spans_1based={"CDR1": [26, 33], "CDR2": [51, 58], "CDR3": [97, 110]},
    editable_cdrs=["CDR1", "CDR2", "CDR3"],
    weights_path="/path/to/af3.bin",
)

vhh.check(target_operation="run", config=cfg_custom)
vhh.run(output_dir="./runs/vhh_custom", config=cfg_custom)
vhh.export(run_dir="./runs/vhh_custom", output_dir="./exports/vhh_custom", format="markdown")
```

For quick CLI tweaks on the default preset or a copied TOML, pass repeatable `--set` overrides (see [Parameter Reference](../../docs/parameter-reference.md)):

```bash
hallucination-lab-vhh run \
  --weights "$AF3_WEIGHTS" \
  --set 'run.root_seed=7' \
  --set 'loss.params.cdr_localization_weight=0.4' \
  --output ./runs/vhh_s7
```

## Loss and tunable defaults

`VhhDesignLoss` (`hallucination_lab.applications.vhh.hdc_loss`) combines three coordinate-free HDC distogram terms (`total = 0.50 * patch_contact + 0.30 * cdr_localization + 0.20 * intra_consistency`, with each NLL normalized by `ln(64)`):

| Term | Default weight | Key tunable defaults | Meaning |
| --- | ---: | --- | --- |
| `patch_contact` | `0.50` | `hotspot_cutoff_A = 20.0`, `hotspot_top_k = 10` | Target hotspot (or full target if omitted) to VHH CDR top-k contact NLL / `ln(64)` |
| `cdr_localization` | `0.30` | `framework_cutoff_A = 20.0`, `framework_top_k = 10`, `framework_margin = 1.0` | Framework contact avoidance hinge `relu(margin - framework_contact_nll)` / `ln(64)` |
| `intra_consistency` | `0.20` | `intra_cutoff_A = 14.0`, `intra_top_k = 2`, `intra_seqsep = 9` | Intra-VHH long-range contact NLL / `ln(64)` |

Default weights, distance cutoffs, top-k counts, and margins can be adjusted in `[loss.params]` or via `--set 'loss.params.<key>=...'` (pass weights directly to `build_vhh_config(...)` and other loss fields via `overrides`). Optimization outputs discrete sequences and distogram predictions.

## Outputs

After `export --format markdown`, start with `./exports/vhh_s0/report.md`. Structured outputs live in the same directory:

- `summary.json`: run status, chain assignments, and the `final` and `best` discrete sequences and scores.
  - `final` is the sequence from the last completed step (`commit 100` under the default 40+40+20 schedule).
  - `best` is the sequence with the lowest discrete evaluation score across comparable commits (`0..N`), breaking ties by the earliest step.
- `history.json`: per-step optimization and evaluation scores, including `patch_contact`, `cdr_localization`, `intra_consistency`, and unnormalized diagnostics (`hotspot_cdr_nll`, `framework_contact_nll`, `framework_avoid_nll`, `intra_nll`).
- `resolved_config.json` and `distograms/`: effective config and exported distogram arrays. Actual backend execution and any JAX fallback are recorded in `runs/vhh_s0/revisions/manifest_*.json` and `report.md`.

## Reference

Complex and sequences from RCSB PDB [6JB8](https://www.rcsb.org/structure/6JB8) ([Akiba et al., *Scientific Reports*, 2019](https://doi.org/10.1038/s41598-019-50722-y)); HEL sequence corresponds to UniProt `P00698`.
