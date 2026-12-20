# Getting Started

[README](../README.md) · [中文 README](../README.zh-CN.md) · [API & CLI](api-and-cli.md) · [Batch Runtime](batch-runtime.md) · [Examples](../examples/README.md) · [Troubleshooting](known-limitations.md)

## Prerequisites

- Linux x86-64, an NVIDIA GPU for model runs, and [`uv`](https://docs.astral.sh/uv/) to build and install the wheel.
- An existing Python 3.12 (`>=3.12,<3.13`) environment with official AlphaFold 3 installed at commit `b2f3d45fbfcacc5183bd5345d15df93571b8437f`.
  - The environment must provide `alphafold3`, `alphafold3.cpp`, `jax[cuda12]==0.9.1`, `tokamax==0.0.11`, and the `libcifpp` `components.cif` dictionary.
  - For an environment assembled by adding another venv's `site-packages` to `PYTHONPATH`, `alphafold3.cpp` must also find `components.cif` through `share/libcifpp` or `LIBCIFPP_DATA_DIR`.
- Authorized AlphaFold 3 weights (`af3.bin`), passed at runtime through `model.weights_path`.
- CUDA 13 toolkit (recommended), required only if you build the native CUDA backend ([CUDA setup](../cuda/README.md)). Without it, runs fall back to JAX.

## Install

Build the package from a checkout, install the wheel into your AlphaFold 3 Python 3.12 environment, and activate it. You can also call `/path/to/af3_venv/bin/hallucination-lab` and `/path/to/af3_venv/bin/python` directly.

```bash
mkdir -p .tmp && DIST_DIR=$(mktemp -d .tmp/dist-XXXXXX)
uv build --sdist --wheel --out-dir "$DIST_DIR"
uv pip install --python /path/to/af3_venv/bin/python \
  "$DIST_DIR"/hallucination_lab-*.whl
source /path/to/af3_venv/bin/activate
```

Verify the CLI and the AlphaFold 3 C++ import without a GPU.

```bash
hallucination-lab --version
hallucination-lab --help
python -c "import alphafold3, alphafold3.cpp; print('AF3 C++ OK')"
```

<details>
<summary>Offline install</summary>

```bash
uv pip install --python /path/to/af3_venv/bin/python --offline --no-index \
  "$DIST_DIR"/hallucination_lab-*.whl
source /path/to/af3_venv/bin/activate
```

</details>

### Native CUDA backend (recommended)

By default, runs use Balanced CUDA when `HALLUCINATION_LAB_CUDA_DIR` is set and the config is supported by native CUDA. Otherwise they fall back to JAX. See the [JAX fallback rules](../cuda/README.md#multi-recycle-msa-and-jax-fallback-rules) for the exact conditions, or pass `--precision native` to force native JAX.

```bash
# Match --arch to your GPU (for example, 89 for RTX 4090)
bash cuda/build.sh --arch 89 build/cuda

# Export uncompressed af3.bin into FP32 CUDA shards and verify byte parity
python -m hallucination_lab.core.cuda_weights export-weights /path/to/af3.bin build/cuda/weights

# Point the runtime at the built libraries and weights
export HALLUCINATION_LAB_CUDA_DIR="$PWD/build/cuda"
```

The `python -m hallucination_lab.core.cuda_weights` command runs from the installed environment and verifies byte parity automatically. To export weights before installing the wheel, use `cuda/export_weights.py` from a source checkout with `src/`.

See [CUDA setup](../cuda/README.md) for `--bundle-cuda-runtime`, `HALLUCINATION_LAB_CUDA_WEIGHTS_DIR`, and multi-recycle MSA settings.

## Minimal CPU example

Verify a clean Python 3.12 install without AlphaFold 3, a GPU, or model weights.

```bash
mkdir -p .tmp && WORK=$(mktemp -d .tmp/cpu-XXXXXX)
uv build --wheel --out-dir "$WORK/dist"
uv venv --python 3.12 "$WORK/venv"
uv pip install --python "$WORK/venv/bin/python" --no-deps \
  "$WORK/dist"/hallucination_lab-*.whl
"$WORK/venv/bin/hallucination-lab" --version
"$WORK/venv/bin/python" - <<'PY'
import hallucination_lab as hl

cfg, base_dir = hl.load_toml_config("examples/engine/vhh_alfa.toml")
print(cfg["version"], base_dir.name)
PY
```

This prints `hallucination-lab <version>` on stderr and `1 engine` on stdout (schema `version = 1` and resolved directory `engine`, without importing JAX, NumPy, or AlphaFold 3).

## Run your first job

The bundled probe configs use the general `hallucination-lab` CLI and a minimal single-bin loss (`examples.engine.probe_loss:build_distogram_bin_probe`) to verify the workflow. For built-in design tasks (SBP Design, VHH Design, Protein Binder Design, Pocket Design, Multi-chain Design, De novo Design, and Ligand Binder Design), use their dedicated CLIs in the [Examples index](../examples/README.md). Replace `/path/to/af3.bin` with your weights path.

<details>
<summary>Installed from a wheel outside a source checkout</summary>

Unpack `examples/` from the source distribution first using GNU `tar` (standard on Linux).

```bash
mkdir -p ./hl-quickstart && cd ./hl-quickstart
tar -xzf /path/to/dist/hallucination_lab-*.tar.gz \
  --strip-components=1 --wildcards 'hallucination_lab-*/examples'
```

</details>

### Preflight check

Run a read-only check before allocating a GPU.

```bash
PYTHONPATH="$PWD" hallucination-lab check --operation run \
  --config examples/engine/vhh_alfa.toml \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.engine.probe_loss:build_distogram_bin_probe
```

Look for `request_status` set to `"DONE"` and `payload.ok` set to `true` on `stdout`. The `payload.execution_preview` field reflects the config only. Actual backend execution and fallback details are written to `revisions/manifest_*.json` (see [API & CLI](api-and-cli.md)).

### Run on a GPU

Choose an unused path for `--output`. If you use a path other than `./runs/vhh_probe`, pass the same path to `--run-dir` below.

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab run \
  --config examples/engine/vhh_alfa.toml \
  --output ./runs/vhh_probe \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.engine.probe_loss:build_distogram_bin_probe
```

Keep `JAX_PLATFORMS=cuda,cpu` so CUDA stays primary while CPU remains available for native CUDA MSA selection. Set `PYTHONPATH="$PWD"` when loading local `examples.*` modules. See [API & CLI](api-and-cli.md) and [Troubleshooting](known-limitations.md).

### Inspect results

```bash
hallucination-lab status --run-dir ./runs/vhh_probe
```

A finished run directory (`./runs/vhh_probe`) contains these files and directories.

- `current.json` and `revisions/manifest_*.json` record run state, backend provenance (`fast_cuda_execution` and `model.effective_kernel_policy`), and `final` / `best` summaries.
- `config/resolved_config.json` stores the resolved `version = 1` config and its digest.
- `commits/` and `opt_steps/` store per-step evaluation scores, sequences, distograms, and optimization records.
- `snapshots/snap_XXXXXX/` is written only when you run `hallucination-lab checkpoint` during an active run (see [API & CLI](api-and-cli.md)).

The `final` and `best` summaries pick two sequences from the run.

- `final` is the sequence from the last completed step (`commit_seq = N`).
- `best` is the sequence with the lowest evaluation score, or the highest if `direction = "maximize"`. If scores tie, the earliest result wins (lowest `commit_seq`).

### Export results

`export` reads the finished run directory (`./runs/vhh_probe`) without changing it and writes the export to a new directory (`./exports/vhh_probe`). Use a new `--output` path each time you run `export`.

```bash
hallucination-lab export \
  --run-dir ./runs/vhh_probe \
  --output ./exports/vhh_probe \
  --format markdown
```

In `./exports/vhh_probe`, `export` writes these key outputs alongside `resolved_config.json` and `export_manifest.json`.

- `summary.json` holds the run summary, including the `final` and `best` sequences and scores.
- `history.json` holds the step-by-step evaluation and optimization history.
- `distograms/` holds the exported `.npz` distogram arrays.
- `report.md` is added only when you pass `--format markdown`, giving a readable summary of the run.

<details>
<summary>Score and multi-seed batch</summary>

```bash
# Evaluate one candidate sequence without creating a run directory
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab score \
  --config examples/engine/vhh_alfa.toml \
  --var-seq vhh_local_demo=HVLE \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.engine.probe_loss:build_distogram_bin_probe

# Run multiple seeds in one resident GPU process
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD" hallucination-lab batch \
  --config examples/engine/vhh_alfa.toml \
  --seeds 101,102,103 \
  --output ./runs/vhh_batch \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.engine.probe_loss:build_distogram_bin_probe
```

For heterogeneous queues, custom extension aliases, and batch resume, see [Batch runtime](batch-runtime.md) and [`examples/engine/batch.toml`](../examples/engine/batch.toml).

</details>

<details>
<summary>Python API and offline CPU walkthrough</summary>

Every CLI operation has a matching function in `hallucination_lab`.

```python
import hallucination_lab as hl

receipt = hl.check(
    hl.Request(
        operation="check",
        inputs={
            "target_operation": "run",
            "config_path": "examples/engine/custom_extensions.toml",
        },
        overrides={"model": {"weights_path": "/path/to/af3.bin"}},
    ),
    extensions=hl.ExtensionBindings(
        opt_loss=hl.ExtensionRef("examples.engine.custom_extensions:build_contact_loss"),
        optimizer=hl.ExtensionRef("examples.engine.custom_extensions:build_clipped_rmsprop"),
    ),
)
assert receipt.payload["ok"] is True
```

For in-memory execution without a run directory (`check_problem`, `score_candidate`, `run_in_memory`), see [`examples/engine/in_memory.py`](../examples/engine/in_memory.py). Its offline CPU walkthrough uses a mock backend without a GPU or weights, but still requires an installed AlphaFold 3 environment.

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" \
PYTHONPATH="$PWD" python examples/engine/in_memory.py --cpu-contract-demo
```

</details>

See also [Parameter reference](parameter-reference.md), [CUDA setup](../cuda/README.md), and [Contributing](contributing.md).
