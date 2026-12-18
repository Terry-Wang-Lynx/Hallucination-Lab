# Examples

[README](../README.md) · [Getting Started](../docs/getting-started.md) · [简体中文](README.zh-CN.md)

Commands with `examples/` paths run from the repository root, with `PYTHONPATH="$PWD"` when importing `examples.*` modules. Installing only the wheel does not include `examples/`, so follow [Run your first job](../docs/getting-started.md#run-your-first-job) to unpack them from the source distribution when working outside a source checkout.

For a clean install check without AlphaFold 3, a GPU, or model weights, run the [minimal CPU example](../docs/getting-started.md#minimal-cpu-example). If AlphaFold 3 is installed and you want an offline CPU mock demo without a GPU or weights, jump to [In-memory Python API](#in-memory-python-api).

## Applications

### SBP Design

[SBP Design](sbp/README.md) designs a solute-binding protein across ligand-free (`apo`) and ligand-bound (`holo`) states with the built-in `SbpDesignLoss`, pairing *E. coli* RbsB with cortisol by default.

Open and closed *E. coli* RbsB reference structures come from RCSB PDB [1URP](https://www.rcsb.org/structure/1URP) and [2DRI](https://www.rcsb.org/structure/2DRI). Cortisol (CCD [HCY](https://www.rcsb.org/ligand/HCY)) is supplied separately as the example ligand and is not present in either structure.

## Engine examples

Minimal configs and Python scripts for core engine features. The binder, antibody, and pocket-redesign examples use simple test objectives from [`probe_loss.py`](probe_loss.py) to check the workflow and do not represent mature design objectives.

### How to read and run the probe examples

Binder, Antibody, and Pocket redesign share the same workflow.

- Look up config fields in [Parameter Reference](../docs/parameter-reference.md) and extension binding flags (`--loss-impl`, `--optimizer-impl`) in [Custom losses and optimizers](../docs/api-and-cli.md#custom-losses-and-optimizers).
- Follow [Preflight check](../docs/getting-started.md#preflight-check) and [Run on a GPU](../docs/getting-started.md#run-on-a-gpu), which run `examples/vhh_alfa_probe.toml` (Antibody) with `--loss-impl examples.probe_loss:build_distogram_bin_probe`.
- To run Binder or Pocket redesign, replace `examples/vhh_alfa_probe.toml` in those commands with `examples/gfp_binder_probe.toml` or `examples/pocket_redesign_probe.toml`.
- For each new run, set `--output` to a directory that does not yet exist. Use that same path for `--run-dir` when inspecting or exporting results.
- For common issues, see [Troubleshooting](../docs/known-limitations.md).

### Binder

Edits a short binder chain against a fixed eGFP target using [`gfp_binder_probe.toml`](gfp_binder_probe.toml) and [`probe_loss.py`](probe_loss.py) ([Run this example](#how-to-read-and-run-the-probe-examples)).

Structure from RCSB PDB [9F22](https://www.rcsb.org/structure/9F22) ([Winkelvoss et al., Communications Biology, 2025](https://doi.org/10.1038/s42003-025-08352-w)).

### Antibody

Edits selected positions in a single-domain antibody (NbALFA VHH + ALFA-tag) using [`vhh_alfa_probe.toml`](vhh_alfa_probe.toml) and [`probe_loss.py`](probe_loss.py) ([Run this example](#how-to-read-and-run-the-probe-examples)).

Structure from RCSB PDB [6I2G](https://www.rcsb.org/structure/6I2G) ([Götzke et al., Nature Communications, 2019](https://doi.org/10.1038/s41467-019-12301-7)).

### Pocket redesign

Redesigns pocket positions around a fixed caffeine ligand on an NTF2 scaffold using [`pocket_redesign_probe.toml`](pocket_redesign_probe.toml) and [`probe_loss.py`](probe_loss.py) ([Run this example](#how-to-read-and-run-the-probe-examples)).

Protein scaffold from RCSB PDB [8UQF](https://www.rcsb.org/structure/8UQF) ([Lee et al., Nature Communications, 2026](https://doi.org/10.1038/s41467-026-70953-8)). Caffeine (CCD [CFF](https://www.rcsb.org/ligand/CFF)) is supplied separately as the example ligand and is not part of 8UQF.

### Custom extensions

Plugs in a custom loss (`ContactEntropyLoss`) and custom optimizer (`ClippedRMSPropOptimizer`) with checkpoint state serialization for resume, using [`custom_extensions.py`](custom_extensions.py) and [`custom_extensions.toml`](custom_extensions.toml) (see [Custom losses and optimizers](../docs/api-and-cli.md#custom-losses-and-optimizers)).

```bash
PYTHONPATH="$PWD" hallucination-lab check --operation run \
  --config examples/custom_extensions.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.custom_extensions:build_contact_loss \
  --optimizer-impl examples.custom_extensions:build_clipped_rmsprop
```

### Batch runs

Runs independent tasks sequentially on one GPU with per-task overrides and resume support. See [`batch_example.toml`](batch_example.toml) and [Batch Runtime](../docs/batch-runtime.md) for preflight, run, and resume commands.

### In-memory Python API

[`in_memory_reference.py`](in_memory_reference.py) calls `check_problem`, `score_candidate`, and `run_in_memory` directly in Python without creating a run directory (see [API & CLI](../docs/api-and-cli.md)). It still requires an installed AlphaFold 3 Python 3.12 environment, and its `--cpu-contract-demo` mock mode runs on CPU without a GPU or `af3.bin` weights (see the script header for GPU runs, or the [minimal CPU example](../docs/getting-started.md#minimal-cpu-example) without AlphaFold 3).

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" \
PYTHONPATH="$PWD" python examples/in_memory_reference.py --cpu-contract-demo
```
