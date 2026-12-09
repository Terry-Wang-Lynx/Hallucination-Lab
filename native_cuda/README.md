# Native CUDA AF3 R10

This optional backend uses the CUDA trunk and adjoint primitives from
[ColabFold CUDA](https://github.com/sokrypton/colabfold-cuda) by Sergey
Ovchinnikov and contributors. It runs ten detached AF3 passes and saves the
eleventh (final) pass for one input-gradient calculation. The weight
parameters are always fixed. Training uses the distogram head and the
JAX sequence relaxation and objective. The JAX AF3 backend remains the
default. See [NOTICE](../NOTICE) for attribution.

## Supported inputs

Linux and NVIDIA CUDA. The qualified build is CUDA 13.0 on a GeForce RTX
4090 (SM89). Use the [existing AF3 runtime](../environments/af3-runtime.json).
Supply prepared AF3 JSON with inline MSA data and a token bucket that holds
all chains and any ligand. This backend accepts these inputs:

| Design input | Homolog MSA |
| --- | --- |
| One designed protein, optionally one standard noncovalent CCD ligand | Empty or on the designed protein |
| Two noncovalent proteins with a query-only designed binder | On the fixed target |

Use `templates: []` and `pairedMsa: ""` on each protein. Put the unpaired
A3M in `unpairedMsa`, with the input sequence as the first record. For a
query-only chain use `unpairedMsa: ""`. Set `design_chain` to the chain
whose sequence should change. Only the designated mutable positions
receive a sequence gradient. The one-protein query-only path retains its
two-row carrier and can share a CUDA runtime across sequential conditions.

For homolog MSA set `cuda_r10.msa_cap` (or `CudaR10Runtime(msa_cap=...)` in
Python) to a budget greater than 2 and at most 1024. The CUDA trunk drops
padding and preserves the full native AF3 profile and deletion mean. If
the alignment is deeper than the budget, it selects a reproducible
subset of active rows for each key and keeps the original query in row
zero. All eleven passes in one evaluation use the same selected rows.
Original AF3 can resample its rows at every recycle. On the pinned AF3
runtime, the backend also caches deterministic reference conformers and
lets AF3 apply its usual per-input augmentation. Compare the structure
predictions and throughput on your workload when changing the row budget.

Training uses distogram logits and can also score the relaxed sequence
directly. The inherited coordinate export uses the original JAX AF3
path and its native alignment. For independently reproduced hard-sequence
validation, run original AF3 R10 on the full prepared input.

## Build the native libraries and pack local weights

From a Hallucination Lab checkout or source distribution, with the AF3
runtime active:

```bash
git clone https://github.com/sokrypton/colabfold-cuda.git
git -C colabfold-cuda checkout 11f29c46747a7c20627436b85bf5c46a70245545
git -C colabfold-cuda submodule update --init cpp

# Build in a separate directory. NVCC and CXX may override the toolchain.
bash native_cuda/build.sh colabfold-cuda cuda-build 89

# Use your own authorized, uncompressed original AF3 parameter file.
python native_cuda/export_weights.py path/to/af3.bin cuda-weights
python native_cuda/export_weights.py path/to/af3.bin cuda-weights --verify
```

The runtime verifies the parameter manifest and shards against the local
verification receipt. The backend checks that the parameter bytes selected
by AF3 match its CUDA bundle. Keep both the original files and the derived
bundle private under the applicable parameter terms. No parameters,
compiled libraries or internal experiment data are included.

Add the following to the [AF3 example configuration](../examples/af3.config.json)
and choose the bucket for your input. In a subprocess with a GPU AF3 JAX runtime,
set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before model initialization so that
JAX and the native libraries can share memory. Use `msa_cap: 2` for
the one-protein query-only path.

```json
{
  "recycles": 10,
  "cuda_r10": {
    "forward_library": "cuda-build/forward/libsbp_af3_trunk_r10.so",
    "gradient_library": "cuda-build/gradient/libsbp_af3_grad_r10.so",
    "weight_bundle": "cuda-weights",
    "precision": "mixed",
    "msa_cap": 1024
  }
}
```

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=examples \
  hallulab run af3:build --config my_af3.json
```

For Python workflows use `AF3CUDA` and `CudaR10Runtime` from
`hallucination_lab.backends.af3_cuda`. Open a single runtime as a context
manager, create each condition's backend with the same `runtime`, then
combine via [Composite](../src/hallucination_lab/backends/composite.py)
or use `backend.evaluate()` directly. Close the runtime after the run.

`precision="fp32"` selects FP32 for both the CUDA prefix and the final
adjoint. `precision="mixed"` selects an FP16/BF16 prefix with FP32 pair
state between passes and a BF16-enabled adjoint. The distogram head and
sequence gradient interface stay FP32 in both modes. The default build
uses the same prefix fast-math flag in both modes. Even FP32 CUDA and JAX
can give different numerical trajectories. Compare speed and final
validated outputs on the same seeds and inputs for your workload.
