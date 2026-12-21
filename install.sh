#!/usr/bin/env bash
# Optionally set HL_AF3_ENV to an existing Python 3.12 environment and
# HL_WEIGHTS_PATH to an authorized af3.bin before the first installation.
set -euo pipefail
cd -- "$(dirname -- "$0")"

command -v uv >/dev/null || { echo "Install uv, then rerun bash install.sh." >&2; exit 1; }
if [[ -L .venv ]]; then
    echo "Use a local .venv. To reuse another environment, set HL_AF3_ENV." >&2
    exit 1
fi
export UV_PROJECT_ENVIRONMENT="$PWD/.venv" PYTHONDONTWRITEBYTECODE=1
external=${HL_AF3_ENV:-${VIRTUAL_ENV:-${CONDA_PREFIX:-}}}
site=lib/python3.12/site-packages
python=${UV_PYTHON:-3.12}
if [[ -n "$external" && -d "$external/$site/alphafold3" ]]; then
    python="$external/bin/python"
elif [[ -n "${HL_AF3_ENV:-}" ]]; then
    echo "HL_AF3_ENV must point to a Python 3.12 environment containing AlphaFold 3." >&2
    exit 1
else
    external=
fi
if [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
    "$python" -I -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' ||
        { echo "Existing .venv must use Python 3.12." >&2; exit 1; }
fi
unset VIRTUAL_ENV PYTHONPATH
uv sync --locked --no-dev --inexact --python "$python"
export PATH="$PWD/.venv/bin:$PATH"

# Link external packages after locked dependencies and keep bytecode local.
if [[ -n "$external" && ! "$external" -ef .venv ]]; then
    python - "$external/$site" "${LIBCIFPP_DATA_DIR:-}" <<'PY'
from pathlib import Path
import sys, sysconfig
site = Path(sys.argv[1]).resolve()
cif = Path(sys.argv[2] or site / "share/libcifpp").resolve()
pth = Path(sysconfig.get_path("purelib")) / "hl_af3.pth"
pth.write_text(
    "import os, sys; sys.pycache_prefix = sys.pycache_prefix or sys.prefix + '/__pycache__'; "
    f"os.environ.setdefault('LIBCIFPP_DATA_DIR', {str(cif)!r})\n{site}\n"
)
PY
fi

# Keep paths inside this virtual environment, including across reinstalls.
paths=.venv/hl-paths
mkdir -p "$paths"
# Only invalidate the installer's own export. Keep the old files.
cache_record="$paths/HALLUCINATION_LAB_CUDA_WEIGHTS_DIR"
if [[ -n "${HL_WEIGHTS_PATH:-}" &&
      -z "${HALLUCINATION_LAB_CUDA_WEIGHTS_DIR:-}" &&
      -s "$paths/HL_WEIGHTS_PATH" &&
      -s "$cache_record" ]]; then
    old_weights=$(<"$paths/HL_WEIGHTS_PATH")
    new_weights=$(realpath -m -- "$HL_WEIGHTS_PATH")
    saved_cuda=$(<"$cache_record")
    if [[ "$new_weights" != "$old_weights" &&
          "$saved_cuda" =~ ^"$PWD"/\.venv/cuda-weights\.[A-Za-z0-9]{6}/bundle$ ]]; then
        : > "$cache_record"
    fi
fi
for key in HL_WEIGHTS_PATH HALLUCINATION_LAB_CUDA_DIR HALLUCINATION_LAB_CUDA_WEIGHTS_DIR; do
    if [[ -n "${!key:-}" ]]; then
        realpath -m -- "${!key}" > "$paths/$key"
    fi
done

setup_cuda() {
    local gpu cuda weights compiler toolkit
    gpu=$(python -c 'from hallucination_lab.environment import _gpu; driver, sm = _gpu() or (0, 0); print(sm if driver >= 580 else 0)')
    [[ "$gpu" != 0 ]] || return 1
    cuda="$PWD/.venv/cuda"
    if [[ -s "$paths/HALLUCINATION_LAB_CUDA_DIR" ]]; then
        cuda=$(cat "$paths/HALLUCINATION_LAB_CUDA_DIR")
    elif [[ -f build/cuda/libhl_af3_trunk_r10.so && -f build/cuda/libhl_af3_grad_r10.so ]]; then
        cuda="$PWD/build/cuda"
    elif [[ ! -f "$cuda/libhl_af3_grad_r10.so" || ! -f "$cuda/libhl_af3_trunk_r10.so" ]]; then
        compiler=${NVCC:-/usr/local/cuda-13.0/bin/nvcc}
        if [[ ! -x "$compiler" ]]; then compiler=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc); fi
        "$compiler" --version 2>/dev/null | grep -q 'release 13\.' || return 1
        # The host linker needs to resolve cuBLAS before the libraries are bundled.
        toolkit=$(cd "$(dirname -- "$compiler")/.." && pwd) || return 1
        LD_LIBRARY_PATH="$toolkit/targets/x86_64-linux/lib:$toolkit/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            NVCC="$compiler" bash cuda/build.sh --arch "$gpu" --bundle-cuda-runtime "$cuda" || return 1
    fi
    [[ -f "$cuda/libhl_af3_trunk_r10.so" && -f "$cuda/libhl_af3_grad_r10.so" ]] || return 1
    printf '%s\n' "$cuda" > "$paths/HALLUCINATION_LAB_CUDA_DIR"
    if [[ ! -s "$paths/HALLUCINATION_LAB_CUDA_WEIGHTS_DIR" && ! -f "$cuda/weights/weight_verification.json" ]]; then
        [[ -s "$paths/HL_WEIGHTS_PATH" ]] || return 1
        # Publish only a verified export. A partial attempt must not block a retry.
        weights=$(mktemp -d "$PWD/.venv/cuda-weights.XXXXXX") || return 1
        python -m hallucination_lab.backends.cuda_weights export-weights \
            "$(cat "$paths/HL_WEIGHTS_PATH")" "$weights/bundle" || return 1
        printf '%s\n' "$weights/bundle" > "$paths/HALLUCINATION_LAB_CUDA_WEIGHTS_DIR"
    fi
}

if [[ "${HALLUCINATION_LAB_DISABLE_CUDA:-}" != 1 ]] && ! setup_cuda; then
    echo "Optional CUDA setup skipped or failed." >&2
fi
echo "Run source .venv/bin/activate and hl doctor."
