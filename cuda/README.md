# Native CUDA runtime

This directory contains the CUDA C++ sources and build script (`cuda/build.sh`) for the default `balanced_cuda` backend and the optional `fast` backend.

<details>
<summary>Precision profile</summary>

The `balanced_cuda` backend uses `auto` execution mode, an FP16/BF16 non-differentiable recycle prefix, and a TF32 differentiable final recycle. Sequence variables, loss, and the default optimizer stay in FP32.

</details>

## Prerequisites

- Linux x86-64 with an NVIDIA GPU (tested on RTX 4090, `sm_89`).
- CUDA 13 toolkit (`nvcc`, `libcudart`, `libcublas`, `libcublasLt`). Set `NVCC=/path/to/nvcc` if `nvcc` is not in `/usr/local/cuda-13.0/bin`, `/usr/local/cuda/bin`, or `PATH`.
- Authorized official AlphaFold 3 weights (`af3.bin`, uncompressed). Decompress `af3.bin.zst` first with `zstd -d af3.bin.zst -o af3.bin`.
- Weight conversion uses Python 3.12 and NumPy. Install Hallucination Lab or set `export PYTHONPATH="$PWD/src"` from the repository root.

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
Confirm that build/cuda/libhl_af3_trunk_r10.so and build/cuda/libhl_af3_grad_r10.so exist, and report the output directory and build status.
```

</details>

The build writes these files:

- `build/cuda/libhl_af3_trunk_r10.so` — forward recycle prefix runtime
- `build/cuda/libhl_af3_grad_r10.so` — differentiable final-recycle forward/backward runtime

## Convert and verify AF3 weights

Conversion verifies each shard. To check an existing directory, replace `export-weights` with `verify-weights`.

```bash
python -m hallucination_lab.backends.cuda_weights export-weights /path/to/af3.bin /path/to/cuda_weights
```

> **AI prompt · Verify converted weights:** Activate `.venv` and run `python -m hallucination_lab.backends.cuda_weights verify-weights` against my `af3.bin` and existing CUDA weights directory without re-exporting or overwriting shards. Report whether verification passed and the verified directory path.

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

With more than one MSA row, multi-recycle CUDA execution requires fixed sampling.
Use `hl check FILE --json` to see the selected backend and `execution_preview`.
Auto selection chooses Native when CUDA is unavailable or incompatible.
An explicit CUDA request reports the conflict. After execution, `summary.json`
and `report.md` show the backend used and any fallback reason.

## Pair-only distogram runs

In the AF3 Pairformer, the single representation reads the pair representation.
The pair path does not read the single path. The distogram uses only the pair result.
The standard trunk entry point still computes both. The optional
`hl_trunk_run_pair_only` entry point omits both single pointers in the device view.
Older libraries without that symbol continue to use the regular prefix.

Set `HALLUCINATION_LAB_PARK_PAIRS=1` **before creating a runtime** to let a
deterministic TF32 joint VJP keep one additional stack of pair checkpoints.
This is off by default. It can trade up to 4 GiB of device memory for avoiding a
second Pairformer forward when one state displaces another. It requires the
engine stream, at most 384 tokens, no retained tail blocks, and sufficient free
memory. It is an optimization for immutable forward inputs. Scope exit clears
Python references, and releasing saved state or scratch frees the extra slab.
A miss uses normal replay. A mismatched input or mask after a ticket was
accepted raises an error to prevent mixing two states. Restart the runtime to
change this option. This does not change the recycle schedule or skip scoring.

For a GPU smoke test, use the local authorized weights and a fresh process
after rebuilding. The tests compare synthetic tensors and the bundled monomer example across
padding, single-track inputs, prefix modes and checkpoint settings.

```bash
HL_TEST_PAIRFORMER_CUDA=1 python -m pytest -q tests/test_build.py -k pairformer
```

## Ada kernels for 352 tokens

On an sm_89 GPU, build the specialized kernels in a separate directory.

```bash
HL_CUDA_ADA352=1 bash cuda/build.sh --arch 89 build/ada352
export HALLUCINATION_LAB_CUDA_DIR="$PWD/build/ada352"
HL_CUDA_ADA352=1 HL_TEST_PAIRFORMER_CUDA=1 python -m pytest -q tests/test_build.py -k pairformer
```

The flag is off by default. At 352 tokens the prefix can fuse grid projections
with attention and combine column output with the following transition.
The deterministic TF32 Pairformer also tiles projections and fuses
normalization with layout changes when no tail blocks are retained.

Other bucket sizes use the regular kernels. Keep the same bucket when
comparing builds. Extra padding can cost more than the specialization saves.
Tiling can change cuBLAS algorithm selection, so compare logits and gradients
on your GPU before using this build. The pair checkpoint switch is independent.

## Third-party code

`cuda/upstream/` contains code from Sergey Ovchinnikov’s ColabFold CUDA and `colabfold-cpp`. See [NOTICE](../NOTICE) for the exact versions and the [Beer-Ware License](upstream/LICENSE) for the original terms.

[Installation](../docs/getting-started/install.md) · [Architecture](../docs/developer-guide/architecture.md) · [Parameters](../docs/reference/parameters.md) · [Developer guide](../docs/developer-guide/README.md) · [简体中文](README.zh-CN.md)
