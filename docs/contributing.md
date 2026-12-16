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

See [AGENTS.md](../AGENTS.md) for the full repository rules. Key constraints:

- Keep `contracts.py` and `core/alphabet.py` standard-library only.
- Importing top-level non-compute modules (`hallucination_lab`, `contracts`, `core`, `core.alphabet`, `config`, `results`, `storage`, `reports`, `runtime`, `api`, `cli`, `_batch`) must not eagerly import `jax`, `numpy`, or `alphafold3`, and must not initialize accelerators.
- Keep dependencies one-way: `core/` may import only `contracts.py` and sibling `core/` modules.
- Keep `version = 1` config files non-executable, and keep `src/` and `cuda/` free of local paths or model weights.
- When changing `CONFIG_SCHEMA`, update [docs/parameter-reference.md](parameter-reference.md) to match.

## Running tests

Run tests from a source checkout with `pytest` (`[dependency-groups].dev`) in an isolated Python 3.12 environment where unmodified official AlphaFold 3 (`b2f3d45`) is installed read-only. Keep all temporary files and caches under `.tmp/`.

### CPU unit and contract suites

Run the FP64 core unit tests and default-precision suites in two separate Python processes so process-global `jax_enable_x64 = True` does not leak across suites:

```bash
mkdir -p .tmp/test-tmp .tmp/test-cache .tmp/pytest
(
  export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  export TMPDIR="$PWD/.tmp/test-tmp" TEMP="$PWD/.tmp/test-tmp" TMP="$PWD/.tmp/test-tmp"
  export XDG_CACHE_HOME="$PWD/.tmp/test-cache" PYTHONPATH="$PWD/src:$PWD"

  # Process 1: FP64 core algebra and differentiation suite
  python -B -m pytest -o cache_dir="$PWD/.tmp/pytest" \
    --ignore-glob='*/test_m4_*' \
    --ignore-glob='*/test_pr2_*' \
    --ignore='tests/integration/test_m5_examples_and_extensions.py' \
    --ignore='tests/unit/test_effective_kernel_policy.py' \
    --ignore='tests/unit/test_fixed_msa_sampling.py' \
    --ignore='tests/integration/test_fixed_msa_af3_adapter.py' \
    --ignore='tests/integration/test_fixed_msa_workflows.py' \
    tests/unit

  # Process 2: Default-precision config, API/CLI, fixed-MSA (incl. tiny self-contained adapter test), CUDA policy, batch, and examples
  python -B -m pytest -o cache_dir="$PWD/.tmp/pytest" \
    tests/unit/test_m4_*.py \
    tests/unit/test_pr2_*.py \
    tests/unit/test_effective_kernel_policy.py \
    tests/unit/test_fixed_msa_sampling.py \
    tests/integration/test_m4_contract_workflows.py \
    tests/integration/test_m4_repair*_workflows.py \
    tests/integration/test_fixed_msa_workflows.py \
    tests/integration/test_fixed_msa_af3_adapter.py \
    tests/integration/test_m5_examples_and_extensions.py
)
```

### Real-AF3 GPU integration tests (optional)

These four tests skip unless `HALLUCINATION_LAB_RUN_REAL_AF3=1` is set. They require an idle GPU (`CUDA_VISIBLE_DEVICES`), authorized `af3.bin` weights (`HALLUCINATION_LAB_AF3_WEIGHTS`), and optionally built CUDA libraries (`HALLUCINATION_LAB_CUDA_DIR`). Because the CPU command above runs in a subshell, export the `.tmp/` variables again here:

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
    tests/integration/test_m4_real_af3.py
)
```

## Packaging and install check

Verify the sdist, wheel, and isolated install (matches `.github/workflows/tests.yml`):

```bash
uv build --sdist --wheel --out-dir .tmp/dist
WHL=(.tmp/dist/*.whl)
SHA=$(sha256sum "${WHL[0]}" | awk '{print $1}')
python -m venv .tmp/wheel-env
.tmp/wheel-env/bin/python -m pip install --no-deps "${WHL[0]}"
.tmp/wheel-env/bin/python -I tests/release/verify_install.py --wheel "${WHL[0]}" --sha256 "$SHA"
.tmp/wheel-env/bin/hallucination-lab --version
```

If you modify files under `cuda/`, rebuild with `bash cuda/build.sh --arch 89 build/cuda` (see [cuda/README.md](../cuda/README.md)) and verify affected GPU forward/backward paths before opening a pull request.
