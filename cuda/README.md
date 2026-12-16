# Native CUDA Runtime (`cuda/`)

[Back to README](../README.md) · [Getting Started](../docs/getting-started.md)

This directory contains the CUDA C++ sources and build script (`cuda/build.sh`) for the default `balanced_cuda` backend (FP16/BF16 non-differentiable recycle prefix, TF32 differentiable final recycle, FP32 sequence variables, loss, and default optimizer, `auto` execution mode) and the optional `fast` backend. It also provides `cuda/export_weights.py`, a CLI wrapper around `hallucination_lab.core.cuda_weights`. No model weights are included.

## Prerequisites

- Linux x86-64 with an NVIDIA GPU (tested on RTX 4090, `sm_89`).
- CUDA 13 toolkit (`nvcc`, `libcudart`, `libcublas`, `libcublasLt`). Set `NVCC=/path/to/nvcc` if `nvcc` is not in `/usr/local/cuda-13.0/bin`, `/usr/local/cuda/bin`, or `PATH`.
- Authorized official AlphaFold 3 weights (`af3.bin`, uncompressed; decompress `af3.bin.zst` first with `zstd -d af3.bin.zst -o af3.bin`).
- For weight conversion: Python 3.12 and `numpy`, plus either an installed `hallucination-lab` wheel or the sibling `src/` directory from a full checkout or extracted sdist (does not import JAX, AlphaFold 3, or `libcifpp`).

## Build the CUDA libraries

Building the native libraries uses only the sources under `cuda/` and does not require `hallucination-lab` to be installed first:

```bash
# Default target architecture is sm_89 (RTX 4090); output defaults to ./build/cuda
bash cuda/build.sh --arch 89 build/cuda
```

If you plan to run on a host with NVIDIA Driver >= 580 and an older system CUDA toolkit, bundle the CUDA 13 runtime libraries (`libcudart`, `libcublas`, `libcublasLt`) alongside the build output:

```bash
bash cuda/build.sh --arch 89 --bundle-cuda-runtime build/cuda
```

Outputs:
- `build/cuda/libsbp_af3_trunk_r10.so` — forward recycle prefix runtime
- `build/cuda/libsbp_af3_grad_r10.so` — differentiable final-recycle forward/backward runtime
- `build/cuda/build_receipt_trunk.json` and `build/cuda/build_receipt_grad.json` — build receipts

## Convert and verify AF3 weights

After installing the wheel (recommended; works without a source checkout, and `export-weights` verifies automatically unless `--no-verify` is passed):

```bash
python -m hallucination_lab.core.cuda_weights export-weights /path/to/af3.bin /path/to/cuda_weights
python -m hallucination_lab.core.cuda_weights verify-weights /path/to/af3.bin /path/to/cuda_weights
```

From a full source checkout or extracted sdist before installing the wheel (`cuda/export_weights.py` imports from sibling `../src`, so do not ship or copy `cuda/` alone without `src/` or an installed wheel):

```bash
python cuda/export_weights.py /path/to/af3.bin build/cuda/weights
python cuda/export_weights.py --verify /path/to/af3.bin build/cuda/weights
```

## Configure environment variables

Point Hallucination Lab to the built CUDA directory before running:

```bash
export HALLUCINATION_LAB_CUDA_DIR=/path/to/build/cuda
# Optional: only needed if weights live outside <HALLUCINATION_LAB_CUDA_DIR>/weights
export HALLUCINATION_LAB_CUDA_WEIGHTS_DIR=/path/to/cuda_weights
```

- Set `JAX_PLATFORMS=cuda,cpu` for GPU runs with native CUDA enabled. CUDA remains primary while JAX's CPU backend stays visible for exact `af3` Gumbel MSA row selection when `recycle_count = 0` and more than one MSA row is active; `model.msa_sampling = "fixed"` and single-active-row inputs do not call `jax.devices("cpu")`, and multi-recycle multi-row `af3` inputs fall back to JAX first.
- Set `HALLUCINATION_LAB_DISABLE_CUDA=1` to disable the native CUDA libraries and force JAX without unsetting `HALLUCINATION_LAB_CUDA_DIR`.

## Multi-recycle, MSA, and JAX fallback rules

- Under `balanced_cuda` and `fast`, omitting `recycle_grad_mode` defaults to `last_only` (non-differentiable prefix and differentiable final recycle). Explicit `recycle_grad_mode = "full"` and legacy saved snapshots keep their original semantics.
- Multi-recycle CUDA (`recycle_count > 0`) with `model.num_msa > 1` requires `model.msa_sampling = "fixed"`. With `model.msa_sampling = "af3"`, the engine falls back to JAX and records `af3_random_msa_multirecycle_unsupported_by_fast_cuda` (`actual_cuda_grad_precision = null`).
- Runs also fall back to JAX when `HALLUCINATION_LAB_CUDA_DIR` is unset, `recycle_count > 0` with explicit `recycle_grad_mode = "full"`, `model.num_msa > 1024`, or `run.return_aux_embeddings = true`.
- `hallucination-lab check` inspects configuration only and does not verify whether CUDA `.so` files exist or load. It reports the planned backend in `payload.execution_preview` (`planned_backend`, `config_fallback_reason`) for single tasks and `payload.batch_preview.backend_plan.tasks[task_id]` (`planned_backend`, `fallback_reason`) for batches.
- After execution, the run manifest records loaded libraries, SHA-256 hashes, precision, and runtime fallbacks in `provenance.fast_cuda_execution` and `provenance.model.effective_kernel_policy`. When execution stats are present, exported `report.md` (`Execution Backend`) summarizes the implementation, backend, precision, and fallback status without printing `.so` hashes.

## Upstream attribution

Minimal vendored upstream headers under `cuda/upstream/` derive from ColabFold CUDA (`11f29c46747a7c20627436b85bf5c46a70245545`) and `colabfold-cpp` (`0356327bb18325f7c4403c9d7d4f65bb9b63bbb0`) by Sergey Ovchinnikov under THE BEER-WARE LICENSE (Revision 42). See [cuda/upstream/LICENSE](upstream/LICENSE) and [NOTICE](../NOTICE).
