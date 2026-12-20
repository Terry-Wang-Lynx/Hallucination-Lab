# Troubleshooting

<details>
<summary>AI prompt · Diagnose an error</summary>

```text
Locate the reported Hallucination Lab error using the current docs, task files,
and run status/logs. Fix project-local configuration or dependency issues
without deleting existing runs, then re-run only the failed read-only check
(`hl doctor`, `hl check`, or `hl status`). Do not launch a GPU run unless I ask.
Report the root cause, changes made, verification output, and any remaining
issue.
```

</details>

## `hl` command not found

Activate `.venv` from the repository root and check the environment:

```bash
source .venv/bin/activate
hl doctor
```

**AI prompt · Activate and check**

```text
Activate .venv in the Hallucination Lab repository root and run `hl doctor` (read-only). Report dependency, GPU, and weights status without modifying files or starting a run.
```

If `.venv` does not exist, confirm you are in the repository root and finish [Installation](../getting-started/install.md).

## `hl doctor` shows `Check only` or cannot see a GPU

- On a cluster, run `hl doctor` on an allocated GPU node rather than a login node.
- Check `CUDA_VISIBLE_DEVICES` (empty or `-1` hides GPUs) and `JAX_PLATFORMS` (setting `cpu` first skips GPU detection).
- Confirm the NVIDIA driver version (`>= 525` for Native JAX; `>= 580` for optional native CUDA).

## Input file not found or `hl check` rejects a file

Run `hl check my-run.toml` and check the resolved paths and error field.

**AI prompt · Check configuration only**

```text
Activate .venv in the repository root and run `hl check my-run.toml`. Report resolved input paths, planned backend, output directory, and every validation error without starting a run.
```

Common causes:

- **Relative paths**: inputs resolve relative to **the TOML file's directory**, not the current working directory.
- **Extensionless files**: an existing file without an extension next to the TOML is read as a file before being parsed as an inline sequence.
- **Unknown or mixed fields**: unknown keys, `base_dir`, mixing `input = "example"` with custom inputs, and incomplete custom inputs all fail `hl check`. See [Task configuration](inputs.md).

## Repeated runs create `runs/<name>-1`, or `hl init` says the file exists

- `hl run` never overwrites an existing output folder. Rerunning the same `name` without `--resume` creates `runs/<name>-1/`, `runs/<name>-2/`, etc. To keep experiments distinct, copy the TOML and change `name`; to continue an unfinished run instead, pass `--resume`.
- `hl init` never overwrites an existing `.toml` file. Choose a different `--name` or pass `-o new-name.toml`.

<details>
<summary>AI prompt · Copy config with a new name</summary>

```text
Inspect my task TOML and existing output folders without modifying or deleting
previous runs. Copy the configuration to a new TOML file with an unused `name`,
activate .venv, and run `hl check` on the copy to confirm all inputs resolve to
the same files. Return the new config path and planned output directory without
starting a run.
```

</details>

## No `report.md` yet, or a run stopped early

`report.md` is written when an attempt ends. While a run is active (or right after a stop or failure), check progress with `hl status`:

```bash
hl status runs/my-run
```

**AI prompt · Check progress (read-only)**

```text
Activate .venv in the repository root and run `hl status runs/my-run` (or the directory I specify) in read-only mode. Report status, step progress, liveness, and the first error if failed. Do not resubmit or start a run.
```

## `--resume` refuses to continue

| Cause | Fix |
| --- | --- |
| Multiple runs share the same `name` (e.g. `runs/my-run`, `runs/my-run-1`) | Pass the exact folder: `hl run my-run.toml --resume runs/my-run-1`. |
| TOML settings, inputs, or backend changed | Restore the original file/inputs, or start a fresh run without `--resume`. |
| Another process still owns the run (`Liveness alive`) | Wait for the active process to finish. |
| Run used an in-process Python callback | Resume requires importable `ExtensionRef` extensions; see [Python API](../reference/api.md). |
| Engine `hallucination-lab` / batch errors (`INTEGRITY` exit `4`, `DESTINATION` exit `3`, `CONFIG` exit `2`) | Resume an engine batch in its original directory (do not move it), keep only one writer per batch directory, verify snapshot hashes, and keep expanded `task_id` names within 128 characters. See [CLI reference](../reference/cli.md). |

## Final and Best are identical

This is normal. The last step can also have the best score, and ties always select the earliest step. Compare the step numbers in `report.md`, then compare the sequences.

## Runs fall back to JAX instead of native CUDA

Native CUDA falls back to JAX (or fails `hl check` when `--backend cuda` is pinned) under any of these conditions:

- Optional CUDA libraries or verified exported weights are missing/disabled (`HALLUCINATION_LAB_CUDA_DIR`, `HALLUCINATION_LAB_DISABLE_CUDA=1`), driver `< 580`, GPU `sm_*` mismatches the build, or the checkpoint is compressed (`.zst`) or sharded instead of one uncompressed `af3.bin`.
- `model.num_msa > 1024`
- `run.return_aux_embeddings = true`
- `recycle_count > 0` with `recycle_grad_mode = "full"`
- `recycle_count > 0`, `model.num_msa > 1`, and `model.msa_sampling = "af3"` (set `model.msa_sampling = "fixed"` for multi-recycle multi-row MSA on CUDA)

Check `Actual backend` and `Fallback reason` in `report.md` or `summary.json` to confirm what ran. See [CUDA setup](../../cuda/README.md).

## Native CUDA fails when `JAX_PLATFORMS=cuda` is set alone

When `recycle_count = 0`, `model.msa_sampling = "af3"`, and more than one MSA row is active, AF3 Gumbel MSA row selection uses JAX's CPU device (`jax.devices("cpu")[0]`). Single-row MSA and `model.msa_sampling = "fixed"` do not use this path.

Set `JAX_PLATFORMS=cuda,cpu` so CUDA stays primary while CPU remains visible. See [CUDA setup](../../cuda/README.md).

## GPU out-of-memory (OOM)

- **Single runs**: Native JAX (`--backend native`) uses more GPU memory on larger complexes, even with `remat_pairformer = true` and `remat_recycle = true`. Use the default `auto` / `cuda` backend when available; see [Parameter reference](../reference/parameters.md).
- **Mixed JAX and CUDA engine batches** (`hallucination-lab batch`): `batch` automatically sets `XLA_PYTHON_CLIENT_ALLOCATOR=platform` before `import jax` when unset so JAX releases GPU memory between tasks. If `jax` was already imported or another allocator is set, start a fresh process or set `XLA_PYTHON_CLIENT_ALLOCATOR=platform` beforehand, or run pure-CUDA and pure-JAX queues separately. See [CLI reference](../reference/cli.md).

## Same seed diverges across empty caches or backends

- Default XLA autotuning can introduce small FP32 differences across separate empty compilation caches, which can flip an early step-0 `argmax`. Reuse the compilation cache or set `XLA_FLAGS="--xla_gpu_autotune_level=0"`.
- `balanced_cuda` uses an FP16/BF16 recycle prefix and a TF32 differentiable final pass, so scores and gradients are not bitwise identical to Native JAX. See [Mathematical definitions](../developer-guide/math.md).

## Unsupported inputs

Input configurations support the 20 standard unmodified amino acids, single-molecule `.sdf` files (molecular graph and stereochemistry only—no multi-record SDFs, disconnected fragments, 3D coordinates, or SD properties), `ccd:CODE`, `smiles:...`, `user_ccd`, and user-supplied MSAs and templates in full `version = 1` configs. See [Task configuration](inputs.md) and [Parameter reference](../reference/parameters.md).

---

[Installation](../getting-started/install.md) · [Task configuration](inputs.md) · [Running tasks](running.md) · [Read your results](results.md)
