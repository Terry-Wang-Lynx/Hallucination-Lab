# Pocket redesign

[Examples](../README.md) · [README](../../README.md) · [简体中文](README.zh-CN.md)

[`ntf2_caffeine.toml`](ntf2_caffeine.toml) keeps a caffeine ligand fixed on an NTF2 protein scaffold and edits selected pocket positions. It uses a simple [test objective](../engine/README.md#test-objective) to check that the workflow runs, and does not validate real-world design performance.

## Prerequisites

On a Linux x86-64 machine with an NVIDIA GPU, follow the [installation guide](../../docs/getting-started.md#prerequisites) to set up Python 3.12, AlphaFold 3, and Hallucination Lab, and have your authorized weights file ready.

After activating the environment, open Bash in the source root directory containing `examples/`. Run the commands below in order in that same terminal.

## Run

Replace the placeholder path in `model.weights_path` with the absolute path to your weights file, then run the preflight check.

```bash
args=(
  --config examples/pocket_redesign/ntf2_caffeine.toml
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
  --output ./runs/ntf2_caffeine
```

After the run finishes, confirm that `status` reports `run_status` as `"COMPLETED"`, then export to a new `--output` directory with `--format markdown`.

```bash
hallucination-lab status --run-dir ./runs/ntf2_caffeine

hallucination-lab export \
  --run-dir ./runs/ntf2_caffeine \
  --output ./exports/ntf2_caffeine \
  --format markdown
```

## Outputs

After export finishes, open `./exports/ntf2_caffeine/report.md` for a readable summary. Read `./exports/ntf2_caffeine/summary.json` for structured `final` and `best` results, and `./exports/ntf2_caffeine/history.json` for the per-step record.

- `final` is the sequence from the last completed step.
- `best` is the sequence with the lowest evaluation score across completed steps, choosing the earliest step on a tie.

## Reference

Protein scaffold from RCSB PDB [8UQF](https://www.rcsb.org/structure/8UQF) ([Lee et al., Nature Communications, 2026](https://doi.org/10.1038/s41467-026-70953-8)). Caffeine (CCD [CFF](https://www.rcsb.org/ligand/CFF)) is supplied separately as the example ligand and is not part of 8UQF.
