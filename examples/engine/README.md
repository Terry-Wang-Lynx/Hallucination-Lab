# Engine examples

Minimal configs and Python scripts for core engine features. Run commands with `examples/` paths from the repository root, and set `PYTHONPATH="$PWD"` when importing `examples.*` modules.

If you installed from a wheel outside a source checkout, clone the repository or extract `examples/` from the source distribution (`hallucination_lab-*.tar.gz`); see [Installation](../../docs/getting-started/install.md). To check an install without AlphaFold 3, a GPU, or weights, see [Contributing and tests](../../docs/developer-guide/contributing.md) or run the offline CPU contract walkthrough below.

## Test objective

[`probe_loss.py`](probe_loss.py) (`examples.engine.probe_loss`) provides minimal single-bin distogram test objectives for verifying preflight, updates, scoring, batch queues, and export end to end. Three pipeline-check configs pair with it:

- [`vhh_alfa.toml`](vhh_alfa.toml): fixed target plus a 4-residue local edit slice (NbALFA + ALFA-tag, PDB `6I2G`), also used as the base config in [`batch.toml`](batch.toml).
- [`gfp.toml`](gfp.toml): fixed target protein plus a 15-residue random-start chain (eGFP, PDB `9F22`).
- [`ntf2_caffeine.toml`](ntf2_caffeine.toml): fixed protein scaffold plus 18 editable positions and a fixed CCD ligand (NTF2 + caffeine `CFF`, PDB `8UQF`).

For built-in design task guides, see [Choose a task](../README.md); for custom task losses, see [Custom extensions](#custom-extensions).

## Custom extensions

[`custom_extensions.py`](custom_extensions.py) and [`custom_extensions.toml`](custom_extensions.toml) plug in a custom loss (`ContactEntropyLoss`) and a custom optimizer (`ClippedRMSPropOptimizer`), including state serialization for checkpoint and resume. See [Python API](../../docs/reference/api.md) and [Command line](../../docs/reference/cli.md).

```bash
PYTHONPATH="$PWD" hallucination-lab check --operation run   --config examples/engine/custom_extensions.toml   --set model.weights_path=/path/to/af3.bin   --loss-impl examples.engine.custom_extensions:build_contact_loss   --optimizer-impl examples.engine.custom_extensions:build_clipped_rmsprop
```

> **AI prompt · Check custom extensions:** Activate `.venv` in the repository root, replace `/path/to/af3.bin` with my weights path, and run the `hallucination-lab check --operation run` command above. Report validation status and `planned_backend`, then stop without launching a run or reporting this check as a completed run.

## Batch runs

[`batch.toml`](batch.toml) configures independent tasks that run sequentially on one GPU, with per-task overrides and resume support. See [Command line](../../docs/reference/cli.md) and [Running](../../docs/user-guide/running.md) for preflight, run, and resume commands.

## In-memory Python API

[`in_memory.py`](in_memory.py) calls `check_problem`, `score_candidate`, and `run_in_memory` in Python without creating a run directory (see [Python API](../../docs/reference/api.md)).

It requires Python 3.12 with AlphaFold 3 installed. Pass `--cpu-contract-demo` to run the mock backend on CPU without a GPU or `af3.bin` weights. See the script header for GPU runs with real weights.

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD" python examples/engine/in_memory.py --cpu-contract-demo
```

> **AI prompt · Run CPU contract check:** Activate `.venv` in the repository root and run `examples/engine/in_memory.py --cpu-contract-demo` with the CPU environment variables above. Report whether the mock-backend check passed and note that it does not test a GPU or real AlphaFold 3 weights.

[All tasks](../README.md) · [Developer guide](../../docs/developer-guide/README.md) · [Command line](../../docs/reference/cli.md) · [Python API](../../docs/reference/api.md) · [Parameters](../../docs/reference/parameters.md) · [简体中文](README.zh-CN.md)
