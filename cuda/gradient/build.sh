#!/usr/bin/env bash
# Build libsbp_af3_grad_r10.so and sbp_af3_grad_r10 (or *_f64 with --f64)
# against a read-only colabfold-cuda checkout pinned to 11f29c4 (with cpp/).
set -euo pipefail

f64=0
fast_math=0
args=()
for a in "$@"; do
  case "$a" in
    --f64) f64=1 ;;
    --fast-math) fast_math=1 ;;
    -h|--help)
      printf 'Usage: %s [--f64] [--fast-math] COLABFOLD_CUDA_SOURCE OUTPUT_DIR [SM_ARCH=89]\n' "$0" >&2
      exit 0
      ;;
    *) args+=("$a") ;;
  esac
done

if [[ ${#args[@]} -lt 2 || ${#args[@]} -gt 3 ]]; then
  printf 'Usage: %s [--f64] [--fast-math] COLABFOLD_CUDA_SOURCE OUTPUT_DIR [SM_ARCH=89]\n' "$0" >&2
  exit 2
fi

if [[ $f64 -eq 1 && $fast_math -eq 1 ]]; then
  echo "Refusing to combine --f64 with --fast-math" >&2
  exit 2
fi

src=$(cd -- "${args[0]}" && pwd)
out_dir=${args[1]}
cc=${args[2]:-89}
here=$(cd -- "$(dirname -- "$0")" && pwd)

for req in \
  "$src/af3/src/common.cuh" \
  "$src/cpp/featurise/af3_weights.h" \
  "$src/cpp/featurise/msa_draw.h" \
  "$src/grad/core.cuh" \
  "$src/grad/ops.cuh" \
  "$src/grad/pair.cuh" \
  "$src/grad/af3.cuh" \
  "$src/grad/af3embed.cuh" \
  "$src/grad/af3tmpl.cuh"; do
  [[ -f "$req" ]] || { echo "Missing required upstream header: $req" >&2; exit 1; }
done

nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
if [[ ! -x "$nvcc" ]]; then
  nvcc=$(command -v nvcc || true)
fi
if [[ -z "$nvcc" || ! -x "$nvcc" ]]; then
  echo "nvcc not found (set NVCC or run on a CUDA host)" >&2
  exit 1
fi
cxx=${CXX:-g++}
command -v "$cxx" >/dev/null || { echo "C++ compiler not found: $cxx" >&2; exit 1; }

arch="sm_${cc}"
[[ "$cc" == "90" ]] && arch="sm_90a"
[[ "$cc" == "100" ]] && arch="sm_100a"

suffix=""
extra_defs=()
opt_flag="-O1"
if [[ $f64 -eq 1 ]]; then
  suffix="_f64"
  extra_defs+=("-DGRAD_F64")
  opt_flag="-O2"
fi
if [[ $fast_math -eq 1 ]]; then
  extra_defs+=("--use_fast_math")
fi

mkdir -p -- "$out_dir"
out_dir=$(cd -- "$out_dir" && pwd)
tmp_dir=$(mktemp -d "$out_dir/.build.XXXXXX")
trap 'rm -rf -- "$tmp_dir"' EXIT

nvcc_flags=(
  "$opt_flag" -std=c++17 "-arch=$arch" --default-stream per-thread
  -Xcompiler=-fPIC,-fvisibility=hidden
  ${extra_defs[@]+"${extra_defs[@]}"}
  -I "$here" -I "$src/grad" -I "$src/af3/src" -I "$src/cpp/featurise"
)

"$nvcc" "${nvcc_flags[@]}" -c "$here/sbp_trunk_grad.cu" -o "$tmp_dir/sbp_trunk_grad.o"

lib_name="libsbp_af3_grad_r10${suffix}.so"
cli_name="sbp_af3_grad_r10${suffix}"
lib_out="$out_dir/$lib_name"
cli_out="$out_dir/$cli_name"

"$nvcc" "-arch=$arch" -shared "$tmp_dir/sbp_trunk_grad.o" \
  -lcublas -lcublasLt -ldl -lpthread -o "$tmp_dir/$lib_name"
mv -f -- "$tmp_dir/$lib_name" "$lib_out"

# Search beside the CLI for both the project library and its bundled CUDA dependencies.
"$cxx" -O2 -std=c++17 -Wall -Wextra -I "$here" "$here/sbp_trunk_grad_cli.cpp" \
  -L"$out_dir" "-l:${lib_out##*/}" "-Wl,--disable-new-dtags,-rpath,\$ORIGIN" -o "$tmp_dir/$cli_name"
mv -f -- "$tmp_dir/$cli_name" "$cli_out"

upstream_rev=$(git -C "$src" rev-parse HEAD 2>/dev/null || echo "unknown")
cpp_rev=$(git -C "$src/cpp" rev-parse HEAD 2>/dev/null || echo "unknown")
sha_cmd=$(command -v sha256sum || echo "shasum -a 256")
lib_sha=$($sha_cmd "$lib_out" | awk '{print $1}')
cli_sha=$($sha_cmd "$cli_out" | awk '{print $1}')
nvcc_ver=$("$nvcc" --version | tail -n 1 | tr '"' "'")

receipt_out="$out_dir/build_receipt${suffix}.json"
cat > "$tmp_dir/build_receipt.json" <<EOF
{
  "upstream_dir": "$src",
  "upstream_git_head": "$upstream_rev",
  "cpp_git_head": "$cpp_rev",
  "arch": "$arch",
  "real_bytes": $( [[ $f64 -eq 1 ]] && echo 8 || echo 4 ),
  "use_fast_math": $( [[ $fast_math -eq 1 ]] && echo "true" || echo "false" ),
  "nvcc": "$nvcc",
  "nvcc_version": "$nvcc_ver",
  "cxx": "$cxx",
  "library": "$lib_out",
  "library_sha256": "$lib_sha",
  "cli": "$cli_out",
  "cli_sha256": "$cli_sha"
}
EOF
mv -f -- "$tmp_dir/build_receipt.json" "$receipt_out"
printf 'Built %s and %s (%s)\n' "$lib_out" "$cli_out" "$arch"
