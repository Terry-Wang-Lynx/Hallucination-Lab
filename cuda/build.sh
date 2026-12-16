#!/usr/bin/env bash
# Unified builder for Hallucination-Lab native CUDA AF3 trunk + grad libraries.
# Builds libsbp_af3_trunk_r10.so (prefix) and libsbp_af3_grad_r10.so (last-recycle fwd/bwd)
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
export NVCC="$nvcc_bin"

mkdir -p -- "$out_dir"
out_dir=$(cd -- "$out_dir" && pwd)
stage_fwd="$out_dir/.stage_fwd.$$"
stage_grad="$out_dir/.stage_grad.$$"
trap 'rm -rf -- "$stage_fwd" "$stage_grad"' EXIT
mkdir -p -- "$stage_fwd" "$stage_grad"

bash "$here/forward/build.sh" "$here/upstream" "$stage_fwd" "$arch" &
pid_fwd=$!
bash "$here/gradient/build.sh" "$here/upstream" "$stage_grad" "$arch" &
pid_grad=$!

rc_fwd=0; wait "$pid_fwd" || rc_fwd=$?
rc_grad=0; wait "$pid_grad" || rc_grad=$?
if [[ $rc_fwd -ne 0 || $rc_grad -ne 0 ]]; then
  echo "ERROR: CUDA build failed (forward rc=$rc_fwd, gradient rc=$rc_grad)" >&2
  exit 1
fi

mv -f -- "$stage_fwd/libsbp_af3_trunk_r10.so" "$out_dir/libsbp_af3_trunk_r10.so"
mv -f -- "$stage_fwd/sbp_af3_trunk_r10" "$out_dir/sbp_af3_trunk_r10"
mv -f -- "$stage_fwd/build_receipt.json" "$out_dir/build_receipt_trunk.json"

mv -f -- "$stage_grad/libsbp_af3_grad_r10.so" "$out_dir/libsbp_af3_grad_r10.so"
mv -f -- "$stage_grad/sbp_af3_grad_r10" "$out_dir/sbp_af3_grad_r10"
mv -f -- "$stage_grad/build_receipt.json" "$out_dir/build_receipt_grad.json"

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
    cp -L -- "$rt_dir/$lib" "$out_dir/$lib"
  done
fi

python3 - "$here" "$out_dir" "$arch" "$nvcc_bin" "$bundle_runtime" << "PY"
import hashlib, json, subprocess, sys
from pathlib import Path

here = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
arch = sys.argv[3]
nvcc_bin = sys.argv[4]
bundled = sys.argv[5] == "1"

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

nvcc_ver = subprocess.check_output([nvcc_bin, "--version"], text=True).strip().splitlines()[-1]
artifacts = {}
for name in [
    "libsbp_af3_trunk_r10.so",
    "sbp_af3_trunk_r10",
    "libsbp_af3_grad_r10.so",
    "sbp_af3_grad_r10",
    "libcudart.so.13",
    "libcublas.so.13",
    "libcublasLt.so.13",
]:
    p = out_dir / name
    if p.is_file():
        artifacts[name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

# The component scripts ran in temporary staging directories. Record the
# paths after installation and use the pinned upstream revisions. Running
# git in the vendored tree can return the enclosing project's commit.
src_manifest_p = here / "source_manifest.json"
upstream = json.loads(src_manifest_p.read_text(encoding="utf-8"))["upstream_commits"]
for component in ("trunk", "grad"):
    receipt_path = out_dir / f"build_receipt_{component}.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    for key in ("library", "cli"):
        receipt[key] = str(out_dir / Path(receipt[key]).name)
    receipt["upstream_git_head"] = upstream["upstream"]
    receipt["cpp_git_head"] = upstream["cpp"]
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

manifest = {
    "arch": f"sm_{arch}" if arch not in ("90", "100") else f"sm_{arch}a",
    "nvcc": nvcc_bin,
    "nvcc_version": nvcc_ver,
    "bundled_cuda_runtime": bundled,
    "source_manifest_sha256": sha256_file(src_manifest_p),
    "artifacts": artifacts,
}
(out_dir / "cuda_build_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(manifest, indent=2, sort_keys=True))
PY
