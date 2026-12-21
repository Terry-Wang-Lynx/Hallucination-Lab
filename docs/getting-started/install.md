# Installation

Running designs requires Linux (x86-64), an NVIDIA GPU, [`uv`](https://docs.astral.sh/uv/), an existing Python 3.12 AlphaFold 3 environment, and authorized AlphaFold 3 model weights (`af3.bin`). All seven tasks, the `hl` CLI, and the Python API share one virtual environment. Without a GPU or model weights, `hl check` still runs static pre-checks (no design runs).

## Install

Already have a checkout? Start in the repository root and skip the first two lines. Already have `.venv`? Try the last two lines first.

```bash
git clone https://github.com/Terry-Wang-Lynx/Hallucination-Lab.git
cd Hallucination-Lab
HL_AF3_ENV=/path/to/af3_venv HL_WEIGHTS_PATH=/path/to/af3.bin bash install.sh
source .venv/bin/activate
hl doctor
```

<details>
<summary>AI prompt · Install and verify</summary>

```text
Install Hallucination Lab without running any design task.
Check Linux, uv, Python 3.12, the NVIDIA driver, and GPU availability. Reuse a
local checkout or clone https://github.com/Terry-Wang-Lynx/Hallucination-Lab.git

If .venv exists, activate it and run `hl doctor --json`. If `status` is Ready,
reuse it. For static checks only, skip both resource paths. Otherwise verify
the GPU, HL_AF3_ENV, and HL_WEIGHTS_PATH, ask only for missing paths, and stop
if required resources are unavailable.

When installation is needed, run `bash install.sh` from the repository root,
activate .venv, and re-run `hl doctor --json`. Report `status`, install
directory, `native`/`cuda`, and `message`.
```

</details>

`install.sh` creates `.venv` in the repository root and remembers your paths under `.venv/hl-paths/` across reinstalls. If an AlphaFold 3 environment is already active (`VIRTUAL_ENV` or `CONDA_PREFIX`), `HL_AF3_ENV` is detected automatically. For static config checks only, run `bash install.sh` from the repository root without either path. When a compatible GPU and CUDA 13 toolkit are available, the installer also sets up the optional native CUDA backend; set `HALLUCINATION_LAB_DISABLE_CUDA=1` to stay on Native (JAX).

## Check your environment

`hl doctor` is read-only and never allocates GPU memory. Pass `--model-path /path/to/af3.bin` to test another checkpoint without changing saved paths, or `--json` for structured fields (`status`, `native`, `cuda`, `weights_path`, `message`). On a cluster, run it on an allocated GPU node.

```bash
source .venv/bin/activate
hl doctor
```

**AI prompt · Check environment**

```text
Activate .venv in the Hallucination Lab repository root and run `hl doctor --json` (read-only). Report `status`, `native`, `cuda`, `weights_path`, and `message` without modifying files or starting a run.
```

| Status | Next step |
| --- | --- |
| `Ready` | Continue to [Quick start](quickstart.md). |
| `Check only` | No NVIDIA GPU is visible or the driver is too old for CUDA 12 (requires 525 or newer). See `message`. Use `hl check FILE` to check inputs and repeat `hl doctor` on a compatible GPU node. |
| `Missing` | Fix the dependency or path listed in `message`, then rerun `bash install.sh`. You can still check inputs with `hl check FILE`. |

## Additional setup notes

<details>
<summary>Environment and version details</summary>

- Tested with Python 3.12 (`>=3.12,<3.13`), official AlphaFold 3 (`b2f3d45fbfcacc5183bd5345d15df93571b8437f`), `alphafold3.cpp`, `jax==0.9.1` (CUDA 12 plugins), `tokamax`, and `libcifpp` `components.cif`.
- If your AlphaFold 3 environment links packages from another venv, ensure `alphafold3.cpp` can locate `components.cif` via `share/libcifpp` or `LIBCIFPP_DATA_DIR`.
- Native (JAX) requires a CUDA 12–capable NVIDIA driver (`>= 525`). The optional native CUDA backend uses driver `>= 580`, a CUDA 13 toolkit (`nvcc`), and a single uncompressed checkpoint (`af3.bin`, not `.zst` or sharded).
- Saved paths in `.venv/hl-paths/` cover `HL_WEIGHTS_PATH`, `HALLUCINATION_LAB_CUDA_DIR`, and `HALLUCINATION_LAB_CUDA_WEIGHTS_DIR`; shell environment variables override saved values.

</details>

<details>
<summary>Manual or offline wheel install</summary>

Build a wheel from a checkout and install it directly into an existing Python 3.12 AlphaFold 3 environment:

```bash
mkdir -p .tmp && DIST_DIR=$(mktemp -d .tmp/dist-XXXXXX)
uv build --sdist --wheel --out-dir "$DIST_DIR"
uv pip install --python /path/to/af3_venv/bin/python \
  "$DIST_DIR"/hallucination_lab-*.whl
source /path/to/af3_venv/bin/activate
```

Add `--offline --no-index` for an offline install, then verify without a GPU:

```bash
hl doctor
python -c "import alphafold3, alphafold3.cpp; print('AF3 C++ OK')"
```

To unpack `examples/` outside a source checkout:

```bash
mkdir -p ./hl-examples && cd ./hl-examples
tar -xzf /path/to/dist/hallucination_lab-*.tar.gz \
  --strip-components=1 --wildcards 'hallucination_lab-*/examples'
```

</details>

<details>
<summary>Manual CUDA backend build</summary>

Follow [CUDA setup](../../cuda/README.md) (`cuda/build.sh` and `python -m hallucination_lab.backends.cuda_weights export-weights`), then set `HALLUCINATION_LAB_CUDA_DIR` (and `HALLUCINATION_LAB_CUDA_WEIGHTS_DIR` if stored separately) before running `hl doctor`.

</details>

---

[Quick start](quickstart.md) · [Task configuration](../user-guide/inputs.md) · [CUDA setup](../../cuda/README.md) · [Troubleshooting](../user-guide/faq.md) · [All docs](../README.md)
