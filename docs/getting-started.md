# Getting Started

[README](../README.md) · [中文 README](../README.zh-CN.md) · [API & CLI](api-and-cli.md) · [Batch Runtime](batch-runtime.md) · [Examples](../examples/README.md) · [Troubleshooting](known-limitations.md)

## Prerequisites

Prepare these before installing or running models:

- System and `uv`: Linux x86-64, an NVIDIA GPU for model runs, and [`uv`](https://docs.astral.sh/uv/) to build and install the wheel.
- Python 3.12 environment with AlphaFold 3: an existing Python 3.12 (`>=3.12,<3.13`) environment with official AlphaFold 3 installed (commit `b2f3d45fbfcacc5183bd5345d15df93571b8437f`), providing `alphafold3`, `alphafold3.cpp`, `jax[cuda12]==0.9.1`, `tokamax==0.0.11`, and the `libcifpp` `components.cif` dictionary. Adding another venv's `site-packages` to `PYTHONPATH` is not enough unless `alphafold3.cpp` can also find `components.cif` (through `share/libcifpp` or `LIBCIFPP_DATA_DIR`).
- AlphaFold 3 weights (`af3.bin`): authorized weights passed at runtime through `model.weights_path`.
- CUDA 13 toolkit (recommended): required only if you build the native CUDA backend ([CUDA setup](../cuda/README.md)). Without it, runs fall back to JAX.

## Install

Build the package from a checkout, install the wheel into your AlphaFold 3 Python 3.12 environment, and activate it (or call `/path/to/af3_venv/bin/hallucination-lab` and `/path/to/af3_venv/bin/python` directly):

```bash
uv build --sdist --wheel --out-dir ./dist
uv pip install --python /path/to/af3_venv/bin/python ./dist/hallucination_lab-0.2.0.dev0-py3-none-any.whl
source /path/to/af3_venv/bin/activate
```

Verify the CLI and AlphaFold 3 C++ import (no GPU needed):

```bash
hallucination-lab --version
hallucination-lab --help
python -c "import alphafold3, alphafold3.cpp; print('AF3 C++ OK')"
```

<details>
<summary>Offline install</summary>

```bash
uv pip install --python /path/to/af3_venv/bin/python --offline --no-index \
  ./dist/hallucination_lab-0.2.0.dev0-py3-none-any.whl
source /path/to/af3_venv/bin/activate
```

</details>

### Native CUDA backend (recommended)

Runs default to Balanced CUDA when native libraries are available and fall back to JAX otherwise (pass `--precision native` to force native JAX); see [CUDA setup](../cuda/README.md).

```bash
# Match --arch to your GPU (for example, 89 for RTX 4090)
bash cuda/build.sh --arch 89 build/cuda

# Export uncompressed af3.bin into FP32 CUDA shards and verify byte parity
python -m hallucination_lab.core.cuda_weights export-weights /path/to/af3.bin build/cuda/weights

# Point the runtime at the built libraries and weights
export HALLUCINATION_LAB_CUDA_DIR="$PWD/build/cuda"
```

Run `cuda/export_weights.py` from the installed environment or a checkout with `src/`; see [CUDA setup](../cuda/README.md) for `--bundle-cuda-runtime`, `HALLUCINATION_LAB_CUDA_WEIGHTS_DIR`, and multi-recycle MSA settings.

## Run your first job

The bundled probe configs use a minimal single-bin loss (`examples.probe_loss:build_distogram_bin_probe`) to verify the workflow. Replace `/path/to/af3.bin` with your weights path.

<details>
<summary>Installed from a wheel outside a source checkout</summary>

Unpack `examples/` from the source distribution first:

```bash
mkdir -p ./hl-quickstart && cd ./hl-quickstart
tar -xzf /path/to/dist/hallucination_lab-0.2.0.dev0.tar.gz \
  --strip-components=1 hallucination_lab-0.2.0.dev0/examples
```

</details>

### Preflight check

Run a read-only check before allocating a GPU:

```bash
PYTHONPATH="$PWD" hallucination-lab check --operation run \
  --config examples/vhh_alfa_probe.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.probe_loss:build_distogram_bin_probe
```

Look for `"request_status": "DONE"` and `"ok": true` on `stdout`; `payload.execution_preview` reflects config only, while actual backend execution and fallback details are written to `revisions/manifest_*.json` (see [API & CLI](api-and-cli.md)).

### Run on a GPU

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab run \
  --config examples/vhh_alfa_probe.toml \
  --output ./runs/vhh_probe \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.probe_loss:build_distogram_bin_probe
```

Keep `JAX_PLATFORMS=cuda,cpu` so CUDA stays primary while CPU remains available for native CUDA MSA selection, and set `PYTHONPATH="$PWD"` when loading local `examples.*` modules (see [API & CLI](api-and-cli.md) and [Troubleshooting](known-limitations.md)).

### Inspect results

```bash
hallucination-lab status --run-dir ./runs/vhh_probe
```

A finished run directory (`./runs/vhh_probe`) contains:

- `current.json` and `revisions/manifest_*.json` — run state, backend provenance (`fast_cuda_execution` and `model.effective_kernel_policy`), and `final` / `best` summaries.
- `config/resolved_config.json` — resolved `version = 1` config and digest.
- `commits/` and `opt_steps/` — per-step evaluation scores, sequences, distograms, and optimization records.
- `snapshots/snap_XXXXXX/` — written only when you run `hallucination-lab checkpoint` during an active run; see [API & CLI](api-and-cli.md).

`final` is the last completed commit (`commit_seq = N`). `best` is the lowest evaluation score across the run (or highest when `direction = "maximize"`), breaking ties toward the earliest `commit_seq`.

<details>
<summary>More commands: export, score, and multi-seed batch</summary>

```bash
# Export summary.json, history.json, distograms/, and report.md
hallucination-lab export \
  --run-dir ./runs/vhh_probe \
  --output ./exports/vhh_probe \
  --format markdown

# Evaluate one candidate sequence without creating a run directory
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab score \
  --config examples/vhh_alfa_probe.toml \
  --var-seq vhh_local_demo=HVLE \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.probe_loss:build_distogram_bin_probe

# Run multiple seeds in one resident GPU process
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab batch \
  --config examples/vhh_alfa_probe.toml \
  --seeds 101,102,103 \
  --output ./runs/vhh_batch \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.probe_loss:build_distogram_bin_probe
```

For heterogeneous queues, custom extension aliases, and batch resume, see [Batch runtime](batch-runtime.md) and [`examples/batch_example.toml`](../examples/batch_example.toml).

</details>

<details>
<summary>Python API and offline CPU walkthrough</summary>

Every CLI operation has a matching function in `hallucination_lab`:

```python
import hallucination_lab as hl

receipt = hl.check(
    hl.Request(
        operation="check",
        inputs={
            "target_operation": "run",
            "config_path": "examples/custom_extensions.toml",
        },
        overrides={"model": {"weights_path": "/path/to/af3.bin"}},
    ),
    extensions=hl.ExtensionBindings(
        opt_loss=hl.ExtensionRef("examples.custom_extensions:build_contact_loss"),
        optimizer=hl.ExtensionRef("examples.custom_extensions:build_clipped_rmsprop"),
    ),
)
assert receipt.payload["ok"] is True
```

To run in memory without creating a run directory (`check_problem`, `score_candidate`, `run_in_memory`), see [`examples/in_memory_reference.py`](../examples/in_memory_reference.py), or run its offline CPU walkthrough without a GPU or weights:

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" \
PYTHONPATH="$PWD" python examples/in_memory_reference.py --cpu-contract-demo
```

</details>

More docs: [Parameter reference](parameter-reference.md) · [CUDA setup](../cuda/README.md) · [Contributing](contributing.md)
