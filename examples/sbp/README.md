# SBP Design

[Examples](../README.md) · [README](../../README.md) · [Method](method.md) · [Public statistics](data/README.md) · [简体中文](README.zh-CN.md)

SBP Design models a solute-binding protein in two states, with and without a small molecule, using the same sequence. The built-in example pairs *E. coli* RbsB with cortisol and needs no configuration file.

A run produces `final` and `best` candidate sequences and distance-distribution predictions, and `export` writes them out into `summary.json`, `distograms/`, and optional `report.md`. Full 3D structure prediction, inverse folding, and screening are external steps documented in [Method](method.md) and [Outputs](#outputs).

[Install](#install) · [Quick start](#quick-start) · [Python](#python) · [Configuration](#configuration) · [Resume](#resume) · [Outputs](#outputs)

## Install

Model runs require Linux x86-64, an NVIDIA GPU, Python 3.12 with official AlphaFold 3, and authorized `af3.bin` weights. Follow [Getting Started](../../docs/getting-started.md#prerequisites) to check requirements and install Hallucination Lab. The native CUDA backend ([CUDA guide](../../cuda/README.md)) is optional acceleration, and runs fall back to JAX without it. Check the CLI after installation.

```bash
hallucination-lab-sbp --version
hallucination-lab-sbp --help
```

## Quick start

The commands below run the built-in RbsB–cortisol example directly with `hallucination-lab-sbp` (starting from the wild-type sequence plus small seeded noise) without `--config`. The optional [`rbsb_cortisol.toml`](rbsb_cortisol.toml) file alongside this guide is a separate static config (fixed wild-type start without noise) for file-based edits or the core `hallucination-lab` CLI, covered in [Configuration](#configuration).

Run these commands from any writable directory after activating the AlphaFold 3 Python 3.12 environment from [Install](#install). Relative paths such as `./runs/rbsb_s0` and `./exports/rbsb_s0` are created under your current working directory.

In your current Bash session, replace `/path/to/af3.bin` with the absolute path to your local `af3.bin` file once so the commands below reuse `"$AF3_WEIGHTS"`.

```bash
AF3_WEIGHTS="/path/to/af3.bin"
```

### CPU preflight

Run `check` first without a GPU to validate the config and inputs. It still requires the installed AlphaFold 3 environment and an existing `--weights` file.

```bash
hallucination-lab-sbp check --operation run --weights "$AF3_WEIGHTS"
```

Before starting a GPU run, confirm that `stdout` prints JSON with `request_status` set to `"DONE"` and `payload.ok` set to `true` (exit `0`). In that output, `payload.execution_preview` shows the expected settings from the config. The backend actually used is recorded in `revisions/manifest_*.json` after a GPU run.

### GPU run and export

Run the default 100-step dual-state Hallucination job (seed `0`) into a new `--output` directory.

```bash
hallucination-lab-sbp run --weights "$AF3_WEIGHTS" --output ./runs/rbsb_s0
```

Check the run directory to confirm that the job finished (for example, `run_status` is `"COMPLETED"`).

```bash
hallucination-lab-sbp status --run-dir ./runs/rbsb_s0
```

After the run finishes, export the results into a separate new directory and pass the same run directory to `--run-dir`. Use a new `--output` directory whenever you rerun or export again.

```bash
hallucination-lab-sbp export --run-dir ./runs/rbsb_s0 --output ./exports/rbsb_s0 --format markdown
```

Open `./exports/rbsb_s0/report.md` first to read the results. Without `--format`, `export` writes JSON files by default, and adding `--format markdown` generates `report.md` as well.

- `final` is the sequence from the last completed step.
- `best` is the sequence with the lowest evaluation score across the run, picking the earliest step on a tie.
- `summary.json` stores run status along with the `final` and `best` sequences, scores, and distogram paths.
- `history.json` stores every committed evaluation step and optimization step from the run.

See [Outputs](#outputs) for loss term definitions and downstream external steps.

As an optional GPU check, you can score the wild-type RbsB–cortisol baseline without creating a run directory. Skip this command if you only want to run and export the example.

```bash
hallucination-lab-sbp score --wt --weights "$AF3_WEIGHTS"
```

Successful commands print one JSON object to `stdout` (exit `0`), and errors print one JSON object to `stderr` (exits `1–5`). Check `request_status`, `run_status`, and (for batches) `payload.batch_status` in the output.

### Multi-seed batch

Run multiple independent seeded starts sequentially in one resident GPU process, reusing `"$AF3_WEIGHTS"` with a new `--output` directory.

```bash
hallucination-lab-sbp batch \
  --seeds 0,1,2 \
  --weights "$AF3_WEIGHTS" \
  --output ./runs/rbsb_batch
```

## Python

`hallucination_lab.applications.sbp` mirrors the CLI and shares the same `version = 1` engine configuration dictionary:

```python
from hallucination_lab.applications import sbp

# Build the default v1 configuration dictionary (replace with your real weights path)
cfg = sbp.build_sbp_config(
    weights_path="/path/to/af3.bin",
    root_seed=0,
    feature_seed=101,
)

# CPU preflight check
check_rc = sbp.check(target_operation="run", config=cfg)

# Score wild-type baseline (GPU)
wt_rc = sbp.score(config=cfg, wt=True)

# Run optimization and export results (GPU)
run_rc = sbp.run(output_dir="./runs/rbsb_py", config=cfg)
exp_rc = sbp.export(run_dir="./runs/rbsb_py", output_dir="./exports/rbsb_py", format="markdown")

# Multi-seed batch sweep (each seed gets its own seeded WT-noisy start)
batch_rc = sbp.batch(
    output_dir="./runs/rbsb_py_batch",
    seeds=[0, 1, 2],
    weights_path="/path/to/af3.bin",
)
```

## Configuration

A config file is optional for the built-in RbsB–cortisol default. All engine settings remain open via `--set`, an edited TOML file, or `build_sbp_config(...)` arguments (see [Parameter Reference](../../docs/parameter-reference.md)).

### Common CLI overrides

```bash
# Adjust loss weights or disable hinge prior
hallucination-lab-sbp run \
  --weights /path/to/af3.bin \
  --set 'run.root_seed=7' \
  --set 'loss.params.holo_weight=2.0' \
  --set 'loss.params.hinge_enabled=false' \
  --output ./runs/rbsb_custom_loss

# Switch final-recycle CUDA gradient precision to BF16
hallucination-lab-sbp score --wt \
  --weights /path/to/af3.bin \
  --cuda-grad-precision bf16

# Swap optimizer to Adam (SGD-only keys are cleared automatically)
hallucination-lab-sbp check --operation run \
  --weights /path/to/af3.bin \
  --set 'optimizer.id="hallucination_lab.adam"' \
  --set 'optimizer.params.learning_rate=0.05'
```

By default, the engine uses `balanced_cuda`, running the earlier recycles without gradients in `FP16/BF16` and the final gradient recycle in `TF32`. Passing `--cuda-grad-precision bf16` changes only that final gradient recycle.

### Static TOML config and core engine CLI (optional)

`show-config` prints the built-in RbsB–cortisol configuration as read-only JSON without a GPU or weights. `--config` expects TOML, so edit a copy of [`rbsb_cortisol.toml`](rbsb_cortisol.toml) when customizing via a file. Commands with `examples/` paths run from the repository root, because installing the wheel alone does not include `examples/` (see [Run your first job](../../docs/getting-started.md#run-your-first-job) to unpack them from the source distribution).

```bash
# Inspect the compiled built-in RbsB-cortisol configuration (JSON view only)
hallucination-lab-sbp show-config --output ./sbp_default.json

# CPU preflight for the static TOML example (fixed wild-type start)
hallucination-lab-sbp check --operation run \
  --config examples/sbp/rbsb_cortisol.toml \
  --weights /path/to/af3.bin
```

Starting point difference: omitting `--config` starts from the wild-type sequence with small seeded noise (`wt_noisy`: float32 `N(0, 0.03)` noise plus `+1.0` on wild-type logits). Passing [`rbsb_cortisol.toml`](rbsb_cortisol.toml) starts from a fixed wild-type sequence (`init_mode = "sequence"`, `init_sequence_logit = 1.0`) with no added noise.

You can also run the static TOML directly through the core engine CLI without the SBP wrapper:

```bash
hallucination-lab run \
  --config examples/sbp/rbsb_cortisol.toml \
  --loss-impl hallucination_lab.applications.sbp.loss:build_sbp_loss \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --output ./runs/rbsb_toml
```

### Replacing the ligand or scaffold in Python

Example 1 replaces only `ligand`. It keeps the RbsB–cortisol [mutable region, hinge, contact windows, and distance settings](method.md#mutable-region-contact-windows-and-partition-in-rbsbcortisol) and does not recompute them for a new ligand.

```python
from hallucination_lab.applications import sbp

# 1. Keep the RbsB preset and replace only the ligand
cfg_smiles = sbp.build_sbp_config(
    ligand={"kind": "smiles", "chain_id": "C", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
    weights_path="/path/to/af3.bin",
)

# 2. Custom SBP template (preset=None): replace sequence, indices, and weights_path before running
cfg_custom = sbp.build_sbp_config(
    preset=None,
    sequence="REPLACE_WITH_YOUR_FULL_PROTEIN_SEQUENCE",  # must cover all 1-based indices below
    mutable_residues_1based=[10, 11, 12, 40, 41, 135, 136],
    hinge_residues_1based=[40, 41],  # must be a subset of mutable_residues_1based
    ligand={"kind": "ccd", "chain_id": "C", "ccd_ids": ["HCY"]},
    apo_layers=[
        {
            "name": "cleft",
            "width_A": 6.5,
            "ceiling": 0.05,
            "coverage_scale": 0.15,
            "weight": 1.0,
            "pairs_1based": [[10, 135], [11, 136]],
        }
    ],
    holo_windows=[
        {
            "name": "win_n",
            "lobe": "N",
            "sites": [{"residue_1based": 10, "distance_cap_A": 6.375}],
        },
        {
            "name": "win_c",
            "lobe": "C",
            "sites": [{"residue_1based": 135, "distance_cap_A": 5.4375}],
        },
    ],
    weights_path="/path/to/af3.bin",
)
```

Supported ligand formats are `ccd` (`ccd_ids`), `smiles` (`smiles`), and `user_ccd` (`ccd_ids` together with `user_ccd_mmcif` or `user_ccd_path`). You can also plug in any custom `LossProtocol` or `OptimizerProtocol` via `--loss-impl` / `--optimizer-impl` or `ExtensionBindings` (see [API & CLI](../../docs/api-and-cli.md#custom-losses-and-optimizers)).

## Resume

Single runs and batches reuse the core engine lifecycle ([Batch Runtime](../../docs/batch-runtime.md)) and automatically rebind `SbpDesignLoss` when resuming SBP jobs:

```bash
# While ./runs/rbsb_s0 is running, request a checkpoint and stop from a second terminal
hallucination-lab-sbp checkpoint --run-dir ./runs/rbsb_s0
hallucination-lab-sbp stop --run-dir ./runs/rbsb_s0

# Once the run exits, check status and read the confirmed snapshot_id from payload.snapshots
hallucination-lab-sbp status --run-dir ./runs/rbsb_s0

# Resume into a new output directory (replace snap_000002 with the confirmed snapshot_id)
hallucination-lab-sbp resume \
  --run-dir ./runs/rbsb_s0 \
  --snapshot-id snap_000002 \
  --output ./runs/rbsb_s0_resumed

# Resume an interrupted multi-seed batch directly from its manifest
hallucination-lab-sbp batch \
  --output ./runs/rbsb_batch \
  --resume-mode auto
```

Under `--resume-mode auto`, verified completed tasks are skipped without overwriting finished outputs; `STOPPED` or `INTERRUPTED` tasks with a confirmed snapshot resume from that snapshot; runnable tasks without a snapshot start a new attempt; and `FAILED` tasks stay failed by default (see [Batch Runtime](../../docs/batch-runtime.md) for retry options and full rules).

## Outputs

### Exported files and `SbpDesignLoss` terms

By default (`--format json`), `export` writes `summary.json`, `resolved_config.json`, `history.json`, `export_manifest.json`, and `distograms/` without a Markdown report; pass `--format markdown` (Python `format="markdown"`) to also generate `report.md` (while `run_dir/commits/` preserves every committed step):

- `final` is the discrete sequence at the last completed step (`commit 100` under the default 40/40/20 schedule).
- `best` is the discrete sequence with the lowest pure-hard `eval_score` across all comparable commits (`0..N`), breaking ties by earliest commit.

| Term | Meaning |
|---|---|
| `apo_loss` | Weighted sum of squared normalized excess across active apo opening layers |
| `holo_loss` | Weighted mean squared contact deficit across active holo pocket windows (`holo_weight * holo_unscaled`) |
| `holo_unscaled` | Unweighted mean squared window contact deficit |
| `hinge_prior` | Weighted wild-type retention penalty on mutable hinge sites |
| `apo_max_violation` | Largest normalized layer excess across active apo layers (`0` when all layers are at or below ceiling) |
| `holo_max_violation` | Largest normalized window deficit (`max_deficit / holo_tau`; `0` when all windows meet `holo_tau`) |
| `maximum_violation` | `max(apo_max_violation, holo_max_violation)` |

### Handoff to external AF3, LASErMPNN, and filtering

Hallucination Lab runs only the dual-state distogram hallucination step and does not bundle structure-prediction wrappers, inverse-folding pipelines, or automated filters (see [SBP Design Method](method.md) for the full rationale and workflow). After exporting candidate sequences from `summary.json` or `commits/`:

1. **Predict 3D `apo` and `holo` structures** with official [AlphaFold 3](https://github.com/google-deepmind/alphafold3) (full Diffusion + Confidence pipeline). Use empty `unpairedMsa` and `pairedMsa` (and `templates = []`) for query-only screening; include the ligand (`ccdCodes: ["HCY"]` or SMILES/user CCD) only in the `holo` input.
2. **Select paired backbones and prepare inputs for LASErMPNN.** Check per-lobe folding, open/closed contrast, and cleft placement on the predicted structures. For each selected pair, export `apo` (protein only) and `holo` (protein + protonated ligand with hydrogens and CONECT records) PDB files and set B-factors (`1.0` fixed, `0.0` designable) to define a core-protected or full-mutable mask.
3. **Run tied dual-state inverse folding** with external [LASErMPNN](https://github.com/polizzilab/LASErMPNN): pass the two PDB files to `run_inference_tied.py` with `--fix_beta`, and explicitly set `--tied_probability_interpolation_lambda 0.5` for equal dual-state weighting (its default is `0.0`), then deduplicate redesigned sequences.
4. **Screen and verify** redesigned sequences with external full AlphaFold 3 first without extra MSA (initial screen → multi-seed replication) and then with homologous MSA (query matching the candidate, no templates), followed by manual structural review prior to experimental testing.

## External tools, data sources, and licenses

External tools and structures referenced in the SBP workflow are obtained separately under their own terms:

| Resource | Role in workflow | Official source | License / terms |
|---|---|---|---|
| AlphaFold 3 | Full 3D structure prediction & two-tier filtering | [google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3) · [Paper](https://doi.org/10.1038/s41586-024-07487-w) | Apache-2.0 (code); separate model weight & output terms |
| LASErMPNN | Ligand-aware tied dual-state inverse folding | [polizzilab/LASErMPNN](https://github.com/polizzilab/LASErMPNN) · [Paper](https://doi.org/10.1038/s41586-026-10670-w) | MIT License |
| RCSB PDB `1URP` | Reference open *E. coli* RbsB crystal structure | [rcsb.org/structure/1URP](https://www.rcsb.org/structure/1URP) | PDB Archive (CC0 1.0) |
| RCSB PDB `2DRI` | Reference closed *E. coli* RbsB crystal structure | [rcsb.org/structure/2DRI](https://www.rcsb.org/structure/2DRI) | PDB Archive (CC0 1.0) |
| RCSB CCD `HCY` | Cortisol ligand chemical definition | [rcsb.org/ligand/HCY](https://www.rcsb.org/ligand/HCY) | PDB Archive (CC0 1.0) |

See [NOTICE](../../NOTICE) and [CITATION.cff](../../CITATION.cff) for repository attribution and licensing.
