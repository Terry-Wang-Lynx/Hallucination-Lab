# Native CUDA runtime

This directory contains the CUDA C++ sources and build script (`cuda/build.sh`) for the default `balanced_cuda` backend and the optional `fast` backend.

<details>
<summary>Precision profile and wrapper script</summary>

The `balanced_cuda` backend uses `auto` execution mode, an FP16/BF16 non-differentiable recycle prefix, and a TF32 differentiable final recycle. Sequence variables, loss, and the default optimizer stay in FP32.

This directory also includes `cuda/export_weights.py`, a CLI wrapper around `hallucination_lab.backends.cuda_weights`.

</details>

## Prerequisites

- Linux x86-64 with an NVIDIA GPU (tested on RTX 4090, `sm_89`).
- CUDA 13 toolkit (`nvcc`, `libcudart`, `libcublas`, `libcublasLt`). Set `NVCC=/path/to/nvcc` if `nvcc` is not in `/usr/local/cuda-13.0/bin`, `/usr/local/cuda/bin`, or `PATH`.
- Authorized official AlphaFold 3 weights (`af3.bin`, uncompressed). Decompress `af3.bin.zst` first with `zstd -d af3.bin.zst -o af3.bin`.
- Python 3.12 and `numpy` for weight conversion. You also need an installed `hallucination-lab` wheel or the sibling `src/` directory from a full checkout or extracted sdist. Weight conversion does not import JAX, AlphaFold 3, or `libcifpp`.

## Build the CUDA libraries

Building the native libraries needs only the sources under `cuda/`.

```bash
# Default target architecture is sm_89 (RTX 4090); output defaults to ./build/cuda
bash cuda/build.sh --arch 89 build/cuda
```

If you plan to run on a host with NVIDIA Driver >= 580 and an older system CUDA toolkit, bundle the CUDA 13 runtime libraries (`libcudart`, `libcublas`, `libcublasLt`) alongside the build output.

```bash
bash cuda/build.sh --arch 89 --bundle-cuda-runtime build/cuda
```

<details>
<summary>AI prompt · Build the CUDA libraries</summary>

```text
In the Hallucination Lab repository root, check Linux x86-64, the NVIDIA GPU architecture, and CUDA 13 nvcc (or NVCC).
If the host is incompatible or nvcc is missing, stop and report what is missing.
Otherwise run bash cuda/build.sh --arch <sm_arch> build/cuda using the matching architecture (add --bundle-cuda-runtime only if I ask for it).
Confirm that build/cuda/libhl_af3_trunk_r10.so, build/cuda/libhl_af3_grad_r10.so, build_receipt_trunk.json, and build_receipt_grad.json exist, and report the output directory and build status.
```

</details>

The build writes these files:

- `build/cuda/libhl_af3_trunk_r10.so` — forward recycle prefix runtime
- `build/cuda/libhl_af3_grad_r10.so` — differentiable final-recycle forward/backward runtime
- `build/cuda/build_receipt_trunk.json` and `build/cuda/build_receipt_grad.json` — build receipts

## Convert and verify AF3 weights

After installing the wheel (recommended), convert and verify weights without needing a source checkout. `export-weights` verifies automatically unless `--no-verify` is passed.

```bash
python -m hallucination_lab.backends.cuda_weights export-weights /path/to/af3.bin /path/to/cuda_weights
python -m hallucination_lab.backends.cuda_weights verify-weights /path/to/af3.bin /path/to/cuda_weights
```

Before installing the wheel, run `cuda/export_weights.py` from a full source checkout or extracted sdist. The script imports from sibling `../src`, so it needs `src/` alongside `cuda/` or an installed wheel.

```bash
python cuda/export_weights.py /path/to/af3.bin build/cuda/weights
python cuda/export_weights.py --verify /path/to/af3.bin build/cuda/weights
```

> **AI prompt · Verify converted weights:** Activate `.venv` and run `python -m hallucination_lab.backends.cuda_weights verify-weights` (or `python cuda/export_weights.py --verify`) against my `af3.bin` and existing CUDA weights directory without re-exporting or overwriting shards. Report whether verification passed and the verified directory path.

## Configure environment variables

Point Hallucination Lab to the built CUDA directory and disable JAX GPU memory preallocation before running.

```bash
export HALLUCINATION_LAB_CUDA_DIR=/path/to/build/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Optional: only needed if weights live outside <HALLUCINATION_LAB_CUDA_DIR>/weights
export HALLUCINATION_LAB_CUDA_WEIGHTS_DIR=/path/to/cuda_weights
```

- Set `JAX_PLATFORMS=cuda,cpu` for GPU runs with native CUDA enabled. CUDA stays primary while JAX keeps its CPU device visible for exact `af3` Gumbel MSA row selection when `recycle_count = 0` and more than one MSA row is active.
- Set `HALLUCINATION_LAB_DISABLE_CUDA=1` to disable the native CUDA libraries and force JAX without unsetting `HALLUCINATION_LAB_CUDA_DIR`.

Inputs with `model.msa_sampling = "fixed"` or a single active MSA row do not call `jax.devices("cpu")`. Multi-recycle, multi-row `af3` inputs fall back to JAX instead.

## Multi-recycle, MSA, and JAX fallback rules

Under `balanced_cuda` and `fast`, omitting `recycle_grad_mode` defaults to `last_only`, using a non-differentiable prefix and a differentiable final recycle.

Multi-recycle native CUDA (`recycle_count > 0`) with `model.num_msa > 1` requires `model.msa_sampling = "fixed"`. Runs fall back to JAX under any of these conditions:

- `HALLUCINATION_LAB_CUDA_DIR` is unset.
- `recycle_count > 0` with explicit `recycle_grad_mode = "full"`.
- `recycle_count > 0`, `model.num_msa > 1`, and `model.msa_sampling = "af3"`.
- `model.num_msa > 1024`.
- `run.return_aux_embeddings = true`.

<details>
<summary>Preflight preview, fallback reason, and manifest provenance</summary>

When `recycle_count > 0`, `model.num_msa > 1`, and `model.msa_sampling = "af3"`, the engine falls back to JAX and records `af3_random_msa_multirecycle_unsupported_by_fast_cuda` with `actual_cuda_grad_precision = null`.

`hallucination-lab check` inspects configuration only and does not verify whether CUDA `.so` files exist or load.

- For single tasks, `check` reports `planned_backend` and `config_fallback_reason` in `payload.execution_preview`.
- For batches, `check` reports `planned_backend` and `fallback_reason` in `payload.batch_preview.backend_plan.tasks[task_id]`.

After execution, the run manifest records loaded libraries, SHA-256 hashes, precision, and runtime fallbacks in `provenance.fast_cuda_execution` and `provenance.model.effective_kernel_policy`.

When execution stats are present, the `Execution Backend` section of exported `report.md` summarizes the implementation, backend, precision, and fallback status without printing `.so` hashes.

</details>

## Third-party code

`cuda/upstream/` contains code from Sergey Ovchinnikov’s ColabFold CUDA and `colabfold-cpp`. See [NOTICE](../NOTICE) for the exact versions and the [Beer-Ware License](upstream/LICENSE) for the original terms.

[Installation](../docs/getting-started/install.md) · [Architecture](../docs/developer-guide/architecture.md) · [Parameters](../docs/reference/parameters.md) · [Developer guide](../docs/developer-guide/README.md) · [简体中文](README.zh-CN.md)
