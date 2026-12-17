#!/usr/bin/env bash
# Build libsbp_af3_trunk_r10.so and sbp_af3_trunk_r10 against a read-only
# colabfold-cuda checkout pinned to 11f29c4 (including its cpp/ submodule).
set -euo pipefail

no_fast_math=0
args=()
for a in "$@"; do
  case "$a" in
    --no-fast-math) no_fast_math=1 ;;
    -h|--help)
      printf 'Usage: %s [--no-fast-math] COLABFOLD_CUDA_SOURCE OUTPUT_DIR [SM_ARCH=89]\n' "$0" >&2
      exit 0
      ;;
    *) args+=("$a") ;;
  esac
done

if [[ ${#args[@]} -lt 2 || ${#args[@]} -gt 3 ]]; then
  printf 'Usage: %s [--no-fast-math] COLABFOLD_CUDA_SOURCE OUTPUT_DIR [SM_ARCH=89]\n' "$0" >&2
  exit 2
fi

src=$(cd -- "${args[0]}" && pwd)
out_dir=${args[1]}
cc=${args[2]:-89}
here=$(cd -- "$(dirname -- "$0")" && pwd)

[[ -f "$src/af3/src/trunk.cuh" && -f "$src/af3/src/atom.cuh" && -f "$src/af3/src/fp8pair.cu" ]] || {
  echo "Missing AF3 CUDA sources under $src/af3/src" >&2
  exit 1
}
[[ -f "$src/cpp/featurise/af3_weights.h" ]] || {
  echo "Missing $src/cpp/featurise/af3_weights.h (cpp/ submodule required)" >&2
  exit 1
}

nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[[ -x "$nvcc" ]] || nvcc=$(command -v nvcc)
cxx=${CXX:-g++}
command -v "$cxx" >/dev/null || { echo "C++ compiler not found: $cxx" >&2; exit 1; }

arch="sm_${cc}"
[[ "$cc" == "90" ]] && arch="sm_90a"
[[ "$cc" == "100" ]] && arch="sm_100a"

fast_flag=("--use_fast_math")
if [[ $no_fast_math -eq 1 ]]; then
  fast_flag=()
fi

mkdir -p -- "$out_dir"
out_dir=$(cd -- "$out_dir" && pwd)
tmp_dir=$(mktemp -d "$out_dir/.build.XXXXXX")
trap 'rm -rf -- "$tmp_dir"' EXIT

common_nvcc=(
  -O1 -std=c++17 "-arch=$arch" --split-compile 0 --default-stream per-thread
  -Xcompiler=-fPIC
  ${fast_flag[@]+"${fast_flag[@]}"}
  -I "$here" -I "$src/af3/src" -I "$src/cpp/featurise"
)

"$nvcc" "${common_nvcc[@]}" -c "$here/sbp_trunk_forward.cu" -o "$tmp_dir/sbp_trunk_forward.o"
"$nvcc" "${common_nvcc[@]}" -c "$src/af3/src/fp8pair.cu" -o "$tmp_dir/fp8pair.o"

lib_out="$out_dir/libsbp_af3_trunk_r10.so"
"$nvcc" "-arch=$arch" -shared "$tmp_dir/sbp_trunk_forward.o" "$tmp_dir/fp8pair.o" \
  -lcublas -lcublasLt -ldl -lpthread -o "$tmp_dir/libsbp_af3_trunk_r10.so"
mv -f -- "$tmp_dir/libsbp_af3_trunk_r10.so" "$lib_out"

cli_out="$out_dir/sbp_af3_trunk_r10"
# Search beside the CLI for both the project library and its bundled CUDA dependencies.
"$cxx" -O2 -std=c++17 -Wall -Wextra -I "$here" "$here/sbp_trunk_cli.cpp" \
  -L"$out_dir" "-l:${lib_out##*/}" "-Wl,--disable-new-dtags,-rpath,\$ORIGIN" -o "$tmp_dir/sbp_af3_trunk_r10"
mv -f -- "$tmp_dir/sbp_af3_trunk_r10" "$cli_out"

upstream_rev=$(git -C "$src" rev-parse HEAD 2>/dev/null || echo "unknown")
cpp_rev=$(git -C "$src/cpp" rev-parse HEAD 2>/dev/null || echo "unknown")
sha_cmd=$(command -v sha256sum || echo "shasum -a 256")
lib_sha=$($sha_cmd "$lib_out" | awk '{print $1}')
cli_sha=$($sha_cmd "$cli_out" | awk '{print $1}')
nvcc_ver=$("$nvcc" --version | tail -n 1 | tr '"' "'")

cat > "$tmp_dir/build_receipt.json" <<EOF
{
  "upstream_dir": "$src",
  "upstream_git_head": "$upstream_rev",
  "cpp_git_head": "$cpp_rev",
  "arch": "$arch",
  "use_fast_math": $( [[ $no_fast_math -eq 0 ]] && echo "true" || echo "false" ),
  "nvcc": "$nvcc",
  "nvcc_version": "$nvcc_ver",
  "cxx": "$cxx",
  "library": "$lib_out",
  "library_sha256": "$lib_sha",
  "cli": "$cli_out",
  "cli_sha256": "$cli_sha"
}
EOF
mv -f -- "$tmp_dir/build_receipt.json" "$out_dir/build_receipt.json"
printf 'Built %s and %s (%s)\n' "$lib_out" "$cli_out" "$arch"
