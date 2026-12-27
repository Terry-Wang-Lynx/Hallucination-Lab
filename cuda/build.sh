#!/usr/bin/env bash
# Unified builder for Hallucination-Lab native CUDA AF3 trunk + grad libraries.
# Builds libhl_af3_trunk_r10.so (prefix) and libhl_af3_grad_r10.so (last-recycle fwd/bwd)
# directly from the vendored minimal source tree under cuda/.
set -euo pipefail

arch="89"
bundle_runtime=0
out_dir=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) arch="$2"; shift 2 ;;
    --bundle-cuda-runtime) bundle_runtime=1; shift ;;
    -h|--help)
      printf "Usage: %s [--arch SM_ARCH=89] [--bundle-cuda-runtime] [OUTPUT_DIR]\n" "$0" >&2
      exit 0
      ;;
    *)
      if [[ -z "$out_dir" ]]; then
        out_dir="$1"; shift
      else
        printf "Unexpected argument: %s\n" "$1" >&2; exit 2
      fi
      ;;
  esac
done

here=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ -z "$out_dir" ]]; then
  out_dir="$(cd -- "$here/.." && pwd)/build/cuda"
fi

nvcc_bin="${NVCC:-}"
if [[ -z "$nvcc_bin" ]]; then
  for cand in /usr/local/cuda-13.0/bin/nvcc /usr/local/cuda/bin/nvcc "$(command -v nvcc 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      nvcc_bin="$cand"
      break
    fi
  done
fi
[[ -n "$nvcc_bin" && -x "$nvcc_bin" ]] || { echo "ERROR: nvcc not found (set NVCC)" >&2; exit 1; }

mkdir -p -- "$out_dir"
stage=$(mktemp -d "$out_dir/.build.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
src="$here/upstream"
case "$arch" in 90|100) arch+="a" ;; esac
common=(-O1 -std=c++17 "-arch=sm_$arch" --default-stream per-thread)
# Experimental Ada specialization. Keep the default build unchanged.
case "${HL_CUDA_ADA352:-0}" in
  0) ;;
  1) [[ "$arch" == 89 ]] || { echo "HL_CUDA_ADA352 requires --arch 89" >&2; exit 2; }
     common+=(-DHL_CUDA_ADA352=1) ;;
  *) echo "HL_CUDA_ADA352 must be 0 or 1" >&2; exit 2 ;;
esac
includes=(-I "$src/af3/src" -I "$src/cpp/featurise")
link=("-arch=sm_$arch" -shared)
libs=(-lcublas -lcublasLt -ldl -lpthread)

build_forward() {
  local flags=("${common[@]}" --split-compile 0 -Xcompiler=-fPIC --use_fast_math -I "$here/forward" "${includes[@]}")
  "$nvcc_bin" "${flags[@]}" -c "$here/forward/hl_trunk_forward.cu" -o "$stage/trunk.o"
  "$nvcc_bin" "${flags[@]}" -c "$src/af3/src/fp8pair.cu" -o "$stage/fp8pair.o"
  "$nvcc_bin" "${link[@]}" "$stage/trunk.o" "$stage/fp8pair.o" "${libs[@]}" \
    -o "$stage/libhl_af3_trunk_r10.so"
}

build_gradient() {
  "$nvcc_bin" "${common[@]}" -Xcompiler=-fPIC,-fvisibility=hidden \
    -I "$here/gradient" -I "$src/grad" "${includes[@]}" -c "$here/gradient/hl_trunk_grad.cu" -o "$stage/grad.o"
  "$nvcc_bin" "${link[@]}" "$stage/grad.o" "${libs[@]}" -o "$stage/libhl_af3_grad_r10.so"
}

build_forward &
pid_fwd=$!
build_gradient &
pid_grad=$!
rc_fwd=0; wait "$pid_fwd" || rc_fwd=$?
rc_grad=0; wait "$pid_grad" || rc_grad=$?
if [[ $rc_fwd -ne 0 || $rc_grad -ne 0 ]]; then
  echo "ERROR: CUDA build failed (forward rc=$rc_fwd, gradient rc=$rc_grad)" >&2
  exit 1
fi

if [[ $bundle_runtime -eq 1 ]]; then
  cuda_root=$(cd -- "$(dirname -- "$nvcc_bin")/.." && pwd)
  rt_dir=""
  for d in "$cuda_root/targets/x86_64-linux/lib" "$cuda_root/lib64"; do
    if [[ -f "$d/libcublas.so.13" && -f "$d/libcublasLt.so.13" ]]; then
      rt_dir="$d"
      break
    fi
  done
  [[ -n "$rt_dir" ]] || { echo "ERROR: CUDA 13 runtime libs not found under $cuda_root" >&2; exit 1; }
  for lib in libcudart.so.13 libcublas.so.13 libcublasLt.so.13; do
    [[ -f "$rt_dir/$lib" ]] || { echo "ERROR: Missing $rt_dir/$lib" >&2; exit 1; }
    cp -L -- "$rt_dir/$lib" "$stage/$lib"
  done
fi

if [[ "${HL_CUDA_ADA352:-0}" == 1 ]]; then
  printf '{"arch":"sm_%s","ada352":1}\n' "$arch" > "$stage/cuda_build_manifest.json"
else
  printf '{"arch":"sm_%s"}\n' "$arch" > "$stage/cuda_build_manifest.json"
fi
mv -f -- "$stage"/*.so* "$stage/cuda_build_manifest.json" "$out_dir/"
printf 'Built CUDA libraries for sm_%s in %s\n' "$arch" "$out_dir"
