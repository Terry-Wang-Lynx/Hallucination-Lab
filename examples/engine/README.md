# Engine examples

[Examples](../README.md) · [README](../../README.md) · [Getting Started](../../docs/getting-started.md) · [简体中文](README.zh-CN.md)

Minimal configs and Python scripts for core engine features. Run commands with `examples/` paths from the repository root, and set `PYTHONPATH="$PWD"` when importing `examples.*` modules.

If you installed the wheel, follow [Run your first job](../../docs/getting-started.md#run-your-first-job) to get the example files.

To check an install without AlphaFold 3, a GPU, or weights, run the [minimal CPU example](../../docs/getting-started.md#minimal-cpu-example).

## Test objective

[`probe_loss.py`](probe_loss.py) (`examples.engine.probe_loss`) provides minimal single-bin distogram test objectives for verifying preflight, updates, scoring, batch queues, and export end to end. Three pipeline-check configs pair with it:

- [`vhh_alfa.toml`](vhh_alfa.toml): fixed target plus a 4-residue local edit slice (NbALFA + ALFA-tag, PDB `6I2G`), also used as the base config in [`batch.toml`](batch.toml).
- [`gfp.toml`](gfp.toml): fixed target protein plus a 15-residue random-start chain (eGFP, PDB `9F22`).
- [`ntf2_caffeine.toml`](ntf2_caffeine.toml): fixed protein scaffold plus 18 editable positions and a fixed CCD ligand (NTF2 + caffeine `CFF`, PDB `8UQF`).

For built-in design task guides, see [Examples](../README.md); for custom task losses, see [Custom extensions](#custom-extensions).

## Custom extensions

[`custom_extensions.py`](custom_extensions.py) and [`custom_extensions.toml`](custom_extensions.toml) plug in a custom loss (`ContactEntropyLoss`) and a custom optimizer (`ClippedRMSPropOptimizer`), including state serialization for checkpoint and resume. See [Custom losses and optimizers](../../docs/api-and-cli.md#custom-losses-and-optimizers).

```bash
PYTHONPATH="$PWD" hallucination-lab check --operation run \
  --config examples/engine/custom_extensions.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.engine.custom_extensions:build_contact_loss \
  --optimizer-impl examples.engine.custom_extensions:build_clipped_rmsprop
```

## Batch runs

[`batch.toml`](batch.toml) configures independent tasks that run sequentially on one GPU, with per-task overrides and resume support. See [Batch Runtime](../../docs/batch-runtime.md) for preflight, run, and resume commands.

## In-memory Python API

[`in_memory.py`](in_memory.py) calls `check_problem`, `score_candidate`, and `run_in_memory` in Python without creating a run directory (see [API & CLI](../../docs/api-and-cli.md)).

It requires Python 3.12 with AlphaFold 3 installed. Pass `--cpu-contract-demo` to run the mock backend on CPU without a GPU or `af3.bin` weights. See the script header for GPU runs with real weights.

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" \
PYTHONPATH="$PWD" python examples/engine/in_memory.py --cpu-contract-demo
```
