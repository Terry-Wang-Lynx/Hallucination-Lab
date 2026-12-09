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
The input is standard AF3 JSON with one unmodified protein, optionally one
noncovalent, single-code CCD ligand, query-only MSA and empty templates.
Use explicit empty `unpairedMsa`, `pairedMsa` and `templates` fields for a
query-only protein. The native carrier requires the two identical query
rows generated for this input by the pinned AF3 featuriser. Use a bucket
that holds all protein and ligand tokens. Both conditions can share the
same CUDA runtime and run sequentially.

The supported optimization output is distogram logits. Objectives may
also directly use the relaxed design sequence. Dropout, homolog MSA,
real templates, pair/single embedding gradients and diffusion gradients
are outside this backend's scope. Coordinate export via inherited
`AF3` methods uses JAX. Use independently installed original AF3 R10 for
hard-sequence validation against an original-AF3 protocol.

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
JAX and the native libraries can share memory.

```json
{
  "recycles": 10,
  "cuda_r10": {
    "forward_library": "cuda-build/forward/libsbp_af3_trunk_r10.so",
    "gradient_library": "cuda-build/gradient/libsbp_af3_grad_r10.so",
    "weight_bundle": "cuda-weights",
    "precision": "mixed"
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
