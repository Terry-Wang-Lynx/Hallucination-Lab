# Contributing and Testing

[Back to README](../README.md) · [Getting Started](getting-started.md) · [Core Math](core-math.md) · [Repository Rules](../AGENTS.md)

## Repository layout

```text
Hallucination-Lab/
├── src/hallucination_lab/    # Python package (API, CLI, config, batch, storage, core/)
│   ├── api.py                # Unified Python API (check, score, run, batch, resume, ...)
│   ├── cli.py                # CLI entrypoint (hallucination-lab)
│   ├── config.py             # CONFIG_SCHEMA (version = 1)
│   ├── contracts.py          # Stdlib-only shared types, exit codes, and policy helpers
│   ├── runtime.py            # Single-task execution and provenance recording
│   ├── _batch.py             # Single-GPU batch runtime and resume checks
│   ├── storage.py            # Atomic manifests, snapshots, and export bundles
│   ├── results.py / reports.py
│   └── core/                 # Inputs, features, representation, AF3/CUDA adapters, VJP, engine
├── cuda/                     # CUDA C++ sources, build.sh, and export_weights.py
├── docs/                     # User guides, math, troubleshooting, and site docs
├── examples/                 # Runnable configs, custom extensions, probe losses, benchmark tool
├── tests/                    # Unit, integration, fixtures, and release install checks
└── .github/workflows/        # CI packaging and isolated wheel install checks
```

## Architectural rules

See [AGENTS.md](../AGENTS.md) for the full repository rules. Changes must follow these key constraints.

- Keep `contracts.py` and `core/alphabet.py` restricted to the Python standard library.
- Non-compute modules (`hallucination_lab`, `contracts`, `core`, `core.alphabet`, `config`, `results`, `storage`, `reports`, `runtime`, `api`, `cli`, and `_batch`) must not eagerly import `jax`, `numpy`, or `alphafold3`.
- Importing those non-compute modules must not initialize accelerators.
- Keep `core/` dependencies one-way. Modules in `core/` may import only `contracts.py` and sibling `core/` modules.
- Keep `version = 1` config files non-executable.
- Keep `src/` and `cuda/` free of local paths and model weights.
- When changing `CONFIG_SCHEMA`, update [docs/parameter-reference.md](parameter-reference.md) to match.

## Running tests

Run tests from a source checkout using `pytest` from `[dependency-groups].dev`. Use an isolated Python 3.12 environment with unmodified official AlphaFold 3 (`b2f3d45`) installed read-only. Keep all temporary files and caches under `.tmp/`.

### CPU unit and contract suites

Run the FP64 suites and the default-precision suite in separate Python processes so process-global `jax_enable_x64 = True` does not leak across suites.

```bash
mkdir -p .tmp/test-tmp .tmp/test-cache .tmp/pytest
(
  export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  export TMPDIR="$PWD/.tmp/test-tmp" TEMP="$PWD/.tmp/test-tmp" TMP="$PWD/.tmp/test-tmp"
  export XDG_CACHE_HOME="$PWD/.tmp/test-cache" PYTHONPATH="$PWD/src:$PWD"

  # Process 1: FP64 core unit tests
  python -B -m pytest -o cache_dir="$PWD/.tmp/pytest" \
    --ignore-glob='*/test_runtime_*' \
    --ignore-glob='*/test_backend_*' \
    --ignore='tests/unit/test_effective_kernel_policy.py' \
    --ignore='tests/unit/test_fixed_msa_sampling.py' \
    tests/unit

  # Process 2: FP64 backend unit tests (enable jax_enable_x64)
  python -B -m pytest -o cache_dir="$PWD/.tmp/pytest" \
    tests/unit/test_backend_selection.py \
    tests/unit/test_backend_memory.py \
    tests/unit/test_backend_precision_modes.py

  # Process 3: Default-precision unit and integration tests
  python -B -m pytest -o cache_dir="$PWD/.tmp/pytest" \
    tests/unit/test_runtime_*.py \
    tests/unit/test_backend_fast_cuda.py \
    tests/unit/test_backend_two_pass.py \
    tests/unit/test_backend_batch.py \
    tests/unit/test_backend_balanced_cuda.py \
    tests/unit/test_effective_kernel_policy.py \
    tests/unit/test_fixed_msa_sampling.py \
    tests/integration/test_workflow_*.py \
    tests/integration/test_fixed_msa_workflows.py \
    tests/integration/test_fixed_msa_af3_adapter.py \
    tests/integration/test_examples_and_extensions.py
)
```

### Real-AF3 GPU integration tests (optional)

These four test modules are skipped unless `HALLUCINATION_LAB_RUN_REAL_AF3=1` is set. They require an idle GPU (`CUDA_VISIBLE_DEVICES`) and authorized `af3.bin` weights (`HALLUCINATION_LAB_AF3_WEIGHTS`). Built CUDA libraries (`HALLUCINATION_LAB_CUDA_DIR`) are optional. Because the CPU command above runs in a subshell, export the `.tmp/` variables again before running these tests.

```bash
mkdir -p .tmp/test-tmp .tmp/test-cache .tmp/pytest
(
  export CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
  export HALLUCINATION_LAB_RUN_REAL_AF3=1
  export HALLUCINATION_LAB_AF3_WEIGHTS=/path/to/af3.bin
  export PYTHONDONTWRITEBYTECODE=1
  export TMPDIR="$PWD/.tmp/test-tmp" TEMP="$PWD/.tmp/test-tmp" TMP="$PWD/.tmp/test-tmp"
  export XDG_CACHE_HOME="$PWD/.tmp/test-cache" PYTHONPATH="$PWD/src:$PWD"

  python -B -m pytest -o cache_dir="$PWD/.tmp/pytest" \
    tests/integration/test_af3_adapter_parity_and_grad.py \
    tests/integration/test_feature_matrix_af3.py \
    tests/integration/test_real_opt_loop.py \
    tests/integration/test_af3_runtime.py
)
```

## Packaging and install check

Build the source distribution and wheel, then check that the wheel installs in a clean environment. CI also checks the archive contents, license files and CLI help.

```bash
uv build --sdist --wheel --out-dir .tmp/dist
WHL=(.tmp/dist/*.whl)
SHA=$(sha256sum "${WHL[0]}" | awk '{print $1}')
python -m venv .tmp/wheel-env
.tmp/wheel-env/bin/python -m pip install --no-deps "${WHL[0]}"
.tmp/wheel-env/bin/python -I tests/release/verify_install.py --wheel "${WHL[0]}" --sha256 "$SHA"
.tmp/wheel-env/bin/hallucination-lab --version
```

If you modify files under `cuda/`, rebuild with `bash cuda/build.sh --arch 89 build/cuda` and verify affected GPU forward and backward paths before opening a pull request. See [cuda/README.md](../cuda/README.md) for build details.
