# Engine examples

[Examples](../README.md) · [README](../../README.md) · [Getting Started](../../docs/getting-started.md) · [简体中文](README.zh-CN.md)

Minimal configs and Python scripts for core engine features. Run commands with `examples/` paths from the repository root, and set `PYTHONPATH="$PWD"` when importing `examples.*` modules.

If you installed the wheel, follow [Run your first job](../../docs/getting-started.md#run-your-first-job) to get the example files.

To check an install without AlphaFold 3, a GPU, or weights, run the [minimal CPU example](../../docs/getting-started.md#minimal-cpu-example).

## Test objective

[`probe_loss.py`](probe_loss.py) (`examples.engine.probe_loss`) provides the simple test objectives shared by [Binder](../binder/README.md), [Antibody](../antibody/README.md), and [Pocket redesign](../pocket_redesign/README.md). Each objective reads a single distogram distance bin to check that preflight, updates, scoring, and export run end to end. For actual design tasks, write a custom loss (see [Custom extensions](#custom-extensions)).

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
