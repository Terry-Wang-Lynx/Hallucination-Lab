# Binder

[Examples](../README.md) · [README](../../README.md) · [简体中文](README.zh-CN.md)

[`gfp.toml`](gfp.toml) keeps eGFP fixed and edits a short candidate binder chain. It uses a simple [test objective](../engine/README.md#test-objective) to check that the workflow runs, and does not validate real-world design performance.

## Prerequisites

On a Linux x86-64 machine with an NVIDIA GPU, follow the [installation guide](../../docs/getting-started.md#prerequisites) to set up Python 3.12, AlphaFold 3, and Hallucination Lab, and have your authorized weights file ready.

After activating the environment, open Bash in the source root directory containing `examples/`. Run the commands below in order in that same terminal.

## Run

Replace the placeholder path in `model.weights_path` with the absolute path to your weights file, then run the preflight check.

```bash
args=(
  --config examples/binder/gfp.toml
  --set 'model.weights_path="/path/to/af3.bin"'
  --loss-impl examples.engine.probe_loss:build_distogram_bin_probe
)

PYTHONPATH="$PWD" hallucination-lab check --operation run "${args[@]}"
```

A passing check prints JSON with `request_status` set to `"DONE"` and `payload.ok` set to `true`.

Next, run the example on a GPU. For a repeat run, choose a new `--output` directory and pass that same path to `--run-dir` in the next step.

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab run \
  "${args[@]}" \
  --output ./runs/gfp_binder
```

After the run finishes, confirm that `status` reports `run_status` as `"COMPLETED"`, then export to a new `--output` directory with `--format markdown`.

```bash
hallucination-lab status --run-dir ./runs/gfp_binder

hallucination-lab export \
  --run-dir ./runs/gfp_binder \
  --output ./exports/gfp_binder \
  --format markdown
```

## Outputs

After export finishes, open `./exports/gfp_binder/report.md` for a readable summary. Read `./exports/gfp_binder/summary.json` for structured `final` and `best` results, and `./exports/gfp_binder/history.json` for the per-step record.

- `final` is the sequence from the last completed step.
- `best` is the sequence with the lowest evaluation score across completed steps, choosing the earliest step on a tie.

## Reference

Structure from RCSB PDB [9F22](https://www.rcsb.org/structure/9F22) ([Winkelvoss et al., Communications Biology, 2025](https://doi.org/10.1038/s42003-025-08352-w)).
