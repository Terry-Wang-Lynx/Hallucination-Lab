# Troubleshooting

[Back to README](../README.md) · [Getting Started](getting-started.md) · [API & CLI](api-and-cli.md) · [Core Math](core-math.md)

## Runs fall back to JAX instead of using native CUDA

Native CUDA falls back to JAX under any of these conditions.

- `HALLUCINATION_LAB_CUDA_DIR` is unset
- `model.num_msa > 1024`
- `run.return_aux_embeddings = true`
- `recycle_count > 0` and `recycle_grad_mode = "full"`
- `recycle_count > 0`, `model.num_msa > 1`, and `model.msa_sampling = "af3"`

To use multi-recycle native CUDA with multiple MSA rows, set `model.msa_sampling = "fixed"`.

`hallucination-lab check` reports the planned backend from the config without loading CUDA `.so` libraries. To confirm what actually ran, check `provenance.fast_cuda_execution` in the run manifest or `Execution Backend` in exported `report.md`. See [CUDA Build](../cuda/README.md).

## Native CUDA fails when `JAX_PLATFORMS=cuda` is set alone

AF3 Gumbel MSA row selection uses JAX's CPU device (`jax.devices("cpu")[0]`) when `recycle_count = 0`, `model.msa_sampling = "af3"`, and more than one MSA row is active. Single-row MSA and `model.msa_sampling = "fixed"` do not use this path.

Set `JAX_PLATFORMS=cuda,cpu` so CUDA stays the primary backend while CPU remains visible. See [CUDA Build](../cuda/README.md).

## GPU out-of-memory (OOM)

In single runs, the Native JAX path (`--precision native`) can run out of memory during reverse-mode optimization on larger complexes. This can happen even with `remat_pairformer = true` and `remat_recycle = true`. See [API & CLI](api-and-cli.md) for backend and execution-mode options.

In mixed JAX and CUDA batch queues, `batch` sets `XLA_PYTHON_CLIENT_ALLOCATOR=platform` automatically if it runs before `import jax` and the variable is unset. If `jax` was already imported or another allocator is set, `batch` keeps the existing allocator and logs a warning. See [Batch Runtime](batch-runtime.md).

## Repeated runs with the same seed diverge across empty caches

Default XLA autotuning can introduce small floating-point differences across separate empty compilation caches. On flat random starts at step 0, those differences can flip an early discrete `argmax` and lead to different `final` and `best` sequences.

To keep compilation consistent on the same GPU and software environment, reuse the full compilation cache or set `XLA_FLAGS="--xla_gpu_autotune_level=0"`.

## Scores or gradients differ across backends or compilation settings

Different XLA compilation graphs can produce small FP32 differences. Examples include forward-only runs versus `value_and_grad`, and runs with `remat` enabled versus disabled.

The default `balanced_cuda` backend uses `FP16/BF16` recycle prefixes and a `TF32` differentiable final pass, so results are not bitwise identical to Native JAX. See [Core Math](core-math.md) for precision behavior.

## `resume` fails with `INTEGRITY` (exit `4`)

Snapshot recovery checks artifact hashes, runtime settings, extension identities, and environment compatibility. See [API & CLI](api-and-cli.md) for resume requirements and workflow.

## Batch fails on task IDs, locks, or moved directories

- A `task_id` longer than 128 characters after multi-seed expansion (including `_s<seed>` or `_<seed>`) fails with `CONFIG` (exit `2`).
- A busy batch output directory fails with `DESTINATION` (exit `3`). Only one writer can use a batch directory at a time, while read-only `check` remains available.
- A moved batch output directory also fails with `DESTINATION` (exit `3`). Resume a batch in its original directory path.

See [Batch Runtime](batch-runtime.md) for batch integrity and resume rules.

## Unsupported inputs

Input configs support the 20 standard unmodified amino acids and given ligands (`CCD`, `SMILES`, `user_ccd`), along with user-supplied MSAs and templates. See [Parameter Reference](parameter-reference.md) for input schema rules.
