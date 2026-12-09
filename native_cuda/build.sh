#!/usr/bin/env bash
# Build the two AF3 R10 libraries from the qualified, pinned CUDA source.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  printf 'Usage: %s COLABFOLD_CUDA_SOURCE OUTPUT_DIR [SM_ARCH=89]\n' "$0" >&2
  exit 2
fi

source_root=$(cd -- "$1" && pwd)
here=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ $(git -C "$source_root" rev-parse HEAD) != 11f29c46747a7c20627436b85bf5c46a70245545 ||
      $(git -C "$source_root/cpp" rev-parse HEAD) != 0356327bb18325f7c4403c9d7d4f65bb9b63bbb0 ||
      -n $(git -C "$source_root" status --porcelain --untracked-files=all) ||
      -n $(git -C "$source_root/cpp" status --porcelain --untracked-files=all) ]]; then
  echo "Use the clean colabfold-cuda revision and cpp submodule specified in native_cuda/README.md." >&2
  exit 1
fi

bash "$here/forward/build.sh" "$source_root" "$2/forward" "${3:-89}"
bash "$here/gradient/build.sh" "$source_root" "$2/gradient" "${3:-89}"
