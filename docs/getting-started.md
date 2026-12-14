# Getting Started

[Back to README](../README.md) · [简体中文 README](../README.zh-CN.md)

First-principles AlphaFold 3 Distogram Hallucination core reference engine (`hallucination-lab`, development snapshot `0.1.0.dev0`).

Targets unmodified official AlphaFold 3 (`b2f3d45fbfcacc5183bd5345d15df93571b8437f`) Trunk + Distogram only (**zero** `DiffusionHead` and **zero** `ConfidenceHead` invocations).

> **Scope Note**: Computational outputs do not prove 3D chirality or experimental biological function.

## Documentation

- [docs/core-math.md](core-math.md): Mathematical specification, differentiation boundaries, and pre-registered verification criteria for all 13 core modules (`4.1`–`4.13`).
- [docs/parameter-reference.md](parameter-reference.md): Complete `version = 1` parameter table generated directly from `CONFIG_SCHEMA` (220 parameters).
- [docs/M4-config-and-cli.md](M4-config-and-cli.md): Unified Python API / CLI contract (all 8 operations, error precedence, exit codes `0`–`5`, extension identity verification, snapshot recovery, and export bundle layout).
- [docs/performance-baseline.md](performance-baseline.md): Reproducible RTX 4090 performance baseline (cold startup, JAX compilation vs. compile-free steady-state latency, end-to-end wall time, peak GPU/host memory, throughput, and shortest reproduction steps).
- [docs/known-limitations.md](known-limitations.md): Verified limitations, deferred items (cross-compilation-graph consistency & 24 GB VRAM scaling), and current scope boundaries.
- [examples/README.md](../examples/README.md): Three reproducible minimal probe examples and custom Loss / Optimizer extension examples.

## Prerequisites & Standalone Installation

### Explicit External Prerequisites (Not Bundled)

- **OS & Python**: Linux x86-64, Python `3.12.11` (`requires-python = ">=3.12,<3.13"`).
- **Unmodified Official AlphaFold 3 (`b2f3d45`)**: Installed into your target isolated Python `3.12` environment before (or alongside) `hallucination-lab` per the official Google DeepMind AlphaFold 3 installation instructions (read-only; provides `alphafold3`, `alphafold3.cpp`, `jax[cuda12]==0.9.1`, `tokamax==0.0.11`, and required CUDA runtime wheels on GPU hosts).
- **Official AF3 Model Weights (`af3.bin`)**: Legally obtained by the user under Google DeepMind's terms of use and supplied explicitly at runtime via `model.weights_path`.

### Direct Package Dependencies & Build

`pyproject.toml` declares the 6 direct PyPI runtime dependencies (`absl-py>=2.3.1`, `dm-haiku==0.0.16`, `jax==0.9.1`, `ml-dtypes>=0.5.4`, `numpy>=2.4.1,<3`, `rdkit==2025.9.4`), keeps `pytest` strictly under `[dependency-groups].dev` (not in runtime dependencies), declares `Apache-2.0` (`LICENSE`, `NOTICE`), stays synchronized with `uv.lock`, and exposes the `hallucination-lab` console script (`hallucination_lab.cli:cli_entrypoint`).

Importing `hallucination_lab`, `contracts`, `config`, `results`, `storage`, `reports`, `runtime`, `api`, or `cli` never eagerly imports `jax`, `numpy`, or `alphafold3`.

```sh
# Build standard sdist (includes docs/, examples/, LICENSE, NOTICE) and wheel
uv build --sdist --wheel --out-dir ./dist

# Install the wheel into an isolated Python 3.12 environment where official AF3 is already installed
uv pip install --python /path/to/your_af3_venv/bin/python ./dist/hallucination_lab-0.1.0.dev0-py3-none-any.whl
```

To verify offline dependency resolution against a pre-populated isolated AF3 environment without touching network indexes, omit `--no-deps` and pass `--offline --no-index`:

```sh
uv pip install --python /path/to/your_af3_venv/bin/python --offline --no-index ./dist/hallucination_lab-0.1.0.dev0-py3-none-any.whl
```

## Quick Start (Standalone Outside the Development Tree)

Public configs and example custom extensions are shipped in `examples/` inside the standard source distribution (`hallucination_lab-0.1.0.dev0.tar.gz`). To run completely outside any source checkout:

```sh
# 1. Extract examples/ from the source distribution into a clean working directory
mkdir -p ./hl-quickstart && cd ./hl-quickstart
tar -xzf /path/to/dist/hallucination_lab-0.1.0.dev0.tar.gz \
  --strip-components=1 hallucination_lab-0.1.0.dev0/examples

# 2. Verify the installed CLI (hallucination_lab imports from site-packages;
#    PYTHONPATH="$PWD" exposes only the extracted ./examples directory)
PYTHONPATH="$PWD" hallucination-lab check --operation run \
  --config examples/m5_case2_vhh_alfa_6i2g.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.m5_probe_loss:build_distogram_bin_probe

# 3. Run a minimal neutral-probe example on an idle GPU
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab run \
  --config examples/m5_case2_vhh_alfa_6i2g.toml \
  --output ./runs/case2_run \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.m5_probe_loss:build_distogram_bin_probe

# 4. Standalone pure-hard scoring and verified read-only export
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab score \
  --config examples/m5_case2_vhh_alfa_6i2g.toml \
  --var-seq vhh_local_demo=HVLE \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.m5_probe_loss:build_distogram_bin_probe

hallucination-lab status --run-dir ./runs/case2_run
hallucination-lab export --run-dir ./runs/case2_run --output ./exports/case2_md --format markdown
```

### Custom Loss & Custom Optimizer Example

```sh
PYTHONPATH="$PWD" hallucination-lab check --operation run \
  --config examples/m4_example_config.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.m4_custom_extensions:build_contact_loss \
  --optimizer-impl examples.m4_custom_extensions:build_clipped_rmsprop
```

Equivalent Python API (`from hallucination_lab import Request, ExtensionBindings, ExtensionRef, check, score, run, status, checkpoint, resume, stop, export, execute`), run from `./hl-quickstart` with `PYTHONPATH="$PWD"`:

```python
from hallucination_lab import ExtensionBindings, ExtensionRef, Request, check

receipt = check(
    Request(
        operation="check",
        inputs={
            "target_operation": "run",
            "config_path": "examples/m4_example_config.toml",
        },
        overrides={"model": {"weights_path": "/path/to/af3.bin"}},
    ),
    extensions=ExtensionBindings(
        opt_loss=ExtensionRef("examples.m4_custom_extensions:build_contact_loss"),
        optimizer=ExtensionRef("examples.m4_custom_extensions:build_clipped_rmsprop"),
    ),
)
assert receipt.payload["ok"] is True
```

> **Note on `PYTHONPATH` for examples**: Installed console scripts (`hallucination-lab`) do not add the current working directory to `sys.path`. Passing `PYTHONPATH="$PWD"` (or placing your custom extension module in an installed package on `sys.path`) allows both the main process and the clean locator verification subprocess to resolve `examples.*` without referencing any source checkout.

### Background MSA Sampling (`model.msa_sampling`)

Background MSA sampling defaults to `model.msa_sampling = "af3"` (unmodified AF3 per-recycle sampling) with budget `model.num_msa = 1024`. To fix background MSA row selection per `(run.root_seed, state_id)` across steps, recycles, scoring, forward/backward recomputation, and `resume`, set `model.msa_sampling = "fixed"` in TOML, via `--set 'model.msa_sampling="fixed"'`, or via `overrides={"model": {"msa_sampling": "fixed"}}` in Python. Disk snapshots bind `code_digest`, `config_digest`, `model.msa_sampling`, `model.num_msa`, `msa_selection_digests`, and `effective_kernel_policy`.

## In-Memory Core Reference API (`hallucination_lab.api`)

In-memory core primitives:
- `check_problem(...)`, `score_candidate(...)`, `run_in_memory(...)`, `build_candidate_from_var_seqs(...)`, `build_fixed_candidate(...)`.
- Standard 20-AA protein chains + given ligands (CCD, SMILES, `user_ccd`), paired/unpaired MSA, per-chain isolated templates, loss-only `ReferenceStructure`, `dynamic_argmax` and `fixed_x` atomic feature modes, independent `logits`/`soft`/`hard` sequence representations, multistate `joint`/`two_pass` VJP, explicit `PrecisionPolicy`, and pure-hard `EvalProtocol`.

## Testing (Source Checkout)

### Prerequisites

- **Source checkout & dev tool**: Run tests from a source checkout (tests are not bundled in wheels/sdists) with `pytest` (`[dependency-groups].dev`, excluded from runtime dependencies).
- **Existing AF3 environment**: Use an existing isolated Python `3.12.11` environment where unmodified official AlphaFold 3 (`b2f3d45`) is already installed (read-only; do not mutate external environments).
- **Real-AF3 GPU suites**: Additionally require an explicit idle GPU (`CUDA_VISIBLE_DEVICES`) and legally obtained `af3.bin` (`HALLUCINATION_LAB_AF3_WEIGHTS`). Keep all temporary files and caches inside project-local `.tmp/`.

### Test Grouping (Separate Processes)

Run the FP64-enabled core suite and the default-precision config/CLI, fixed-MSA, and examples suites in **two separate Python processes** so process-global `jax_enable_x64 = True` stays isolated:

```sh
mkdir -p .tmp/test-tmp .tmp/test-cache .tmp/pytest
(
  export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  export TMPDIR="$PWD/.tmp/test-tmp" TEMP="$PWD/.tmp/test-tmp" TMP="$PWD/.tmp/test-tmp"
  export XDG_CACHE_HOME="$PWD/.tmp/test-cache" PYTHONPATH="$PWD/src:$PWD"

  # CPU Process 1: FP64 core suite
  python -B -m pytest -o cache_dir="$PWD/.tmp/pytest" \
    --ignore-glob='*/test_m4_*' --ignore-glob='*/test_fixed_msa_*' --ignore-glob='*/test_m5_*' \
    tests/unit tests/integration

  # CPU Process 2: Default-precision config/CLI, fixed-MSA, and examples suites
  python -B -m pytest -o cache_dir="$PWD/.tmp/pytest" \
    tests/unit/test_m4_*.py tests/integration/test_m4_*.py \
    tests/unit/test_fixed_msa_*.py tests/integration/test_fixed_msa_*.py \
    tests/integration/test_m5_*.py
)
```

Without real-AF3 opt-in variables, real-AF3 GPU tests skip automatically on CPU and are not counted as passed (`tests/integration/test_fixed_msa_af3_adapter.py` runs without `af3.bin`). For real-AF3 GPU opt-in suites, also keep the core and config/CLI suites in separate processes:

```sh
mkdir -p .tmp/gpu-tmp .tmp/gpu-cache .tmp/jax-cache .tmp/cuda-cache .tmp/pytest
(
  export CUDA_VISIBLE_DEVICES="YOUR_IDLE_GPU_INDEX" PYTHONDONTWRITEBYTECODE=1
  export HALLUCINATION_LAB_RUN_REAL_AF3=1 HALLUCINATION_LAB_AF3_WEIGHTS="/path/to/af3.bin"
  export TMPDIR="$PWD/.tmp/gpu-tmp" TEMP="$PWD/.tmp/gpu-tmp" TMP="$PWD/.tmp/gpu-tmp"
  export XDG_CACHE_HOME="$PWD/.tmp/gpu-cache" PYTHONPATH="$PWD/src:$PWD"
  export JAX_COMPILATION_CACHE_DIR="$PWD/.tmp/jax-cache" CUDA_CACHE_PATH="$PWD/.tmp/cuda-cache"

  # GPU Process 1: Core real-AF3 suite
  python -B -m pytest -o cache_dir="$PWD/.tmp/pytest" \
    tests/integration/test_af3_adapter_parity_and_grad.py \
    tests/integration/test_feature_matrix_af3.py \
    tests/integration/test_real_opt_loop.py

  # GPU Process 2: Config/CLI real-AF3 suite
  python -B -m pytest -o cache_dir="$PWD/.tmp/pytest" \
    tests/integration/test_m4_real_af3.py
)
```

### Known Failures, Reproducibility Scope & Engineering Baseline

- **Fixed-condition reproducibility**: Empirically verified **only on Case 1 (`9F22`)** under `XLA_FLAGS="--xla_gpu_autotune_level=0"` on the same RTX 4090 environment; general cross-hardware, cross-version, or multi-case reproducibility is not claimed.
- **Known failures (retained as `FAIL`, see [docs/known-limitations.md](known-limitations.md))**: (1) Case 1 (`9F22`) default empty-cache cold-compile reproducibility under default XLA flags; (2) 372-token (`3OGO`) reverse-mode optimization on 24 GB VRAM (`RTX 4090`). Cross-compilation-graph numerical stabilization is deferred.
- **Engineering performance baseline**: Startup, compilation, steady-state latency, memory, throughput, and shortest reproduction steps are documented in [docs/performance-baseline.md](performance-baseline.md).
