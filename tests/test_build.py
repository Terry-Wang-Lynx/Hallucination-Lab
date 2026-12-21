"""Check installer behavior and the host-side CUDA interface."""

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

import pytest


@pytest.fixture
def installer(repo_root, tmp_path):
    work = tmp_path / "project with spaces"
    bin_dir = work / ".venv/bin"
    bin_dir.mkdir(parents=True)
    shutil.copy(repo_root / "install.sh", work)
    for name, script in (("uv", "exit 0"), ("python", '[ "$1" = "-I" ] || echo 89')):
        path = bin_dir / name
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o755)

    def install(**options):
        env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "NVCC": "/missing/nvcc", **options}
        subprocess.run(["bash", "install.sh"], cwd=work, env=env, check=True)
        return work / ".venv/hl-paths"

    return work, install


@pytest.mark.parametrize("managed", [True, False])
def test_switching_weights_clears_only_managed_cuda_link(installer, managed):
    work, install = installer
    bundle = (work / ".venv" if managed else work) / "cuda-weights.Ab12Cd/bundle"
    bundle.mkdir(parents=True)
    old, new = work / "a.bin", work / "b.bin"
    old.touch()
    new.touch()
    install(HL_WEIGHTS_PATH=old, HALLUCINATION_LAB_CUDA_WEIGHTS_DIR=bundle)
    paths = install(HL_WEIGHTS_PATH=new)
    saved = (paths / "HALLUCINATION_LAB_CUDA_WEIGHTS_DIR").read_text().strip()
    assert saved == ("" if managed else str(bundle))
    assert bundle.is_dir()


def test_prebuilt_cuda_needs_both_libraries(installer):
    work, install = installer
    build = work / "build/cuda"
    (build / "weights").mkdir(parents=True)
    (build / "weights/weight_verification.json").write_text("{}")
    (build / "libhl_af3_grad_r10.so").touch()
    record = install() / "HALLUCINATION_LAB_CUDA_DIR"
    assert not record.exists()
    (build / "libhl_af3_trunk_r10.so").touch()
    install()
    assert record.read_text().strip() == str(build)


def test_converted_weights_can_be_checked_without_rewriting(tmp_path):
    from hallucination_lab.backends.cuda_weights import export_cuda_weight_bundle, file_digest, verify_cuda_weight_bundle

    def record(scope, name, dtype, data):
        header = struct.pack("<5i", len(scope), len(name), len(dtype), 1, len(data))
        return header + scope + name + dtype + struct.pack("<i", 1) + data

    source = tmp_path / "weights.bin"
    source.write_bytes(
        record(b"__meta__", b"__identifier__", b"uint8", b"x")
        + record(b"block", b"w", b"bfloat16", b"\x80\x3f")
    )
    target = tmp_path / "bundle"
    export_cuda_weight_bundle(source, target)
    shard = target / "weights-001.bin"
    assert shard.read_bytes() == struct.pack("<f", 1.0)
    proof = target / "weight_verification.json"
    saved = json.loads(proof.read_text())
    digest = saved["shards"][shard.name]
    assert file_digest(shard) == digest
    proof.unlink()
    verify_cuda_weight_bundle(source, target)
    assert not proof.exists()
    before = shard.stat()
    shard.write_bytes(struct.pack("<f", 2.0))
    os.utime(shard, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert file_digest(shard) != digest
    with pytest.raises(ValueError, match="weights-001.bin"):
        verify_cuda_weight_bundle(source, target)
    assert shard.read_bytes() == struct.pack("<f", 2.0)


def test_cuda_host_headers(repo_root: Path, tmp_path: Path):
    cuda_dir = repo_root / "cuda"
    cxx = shutil.which("g++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler (g++ or c++) required to check CUDA host headers"

    probe_cpp = tmp_path / "host_headers_probe.cpp"
    probe_bin = tmp_path / "host_headers_probe"
    probe_cpp.write_text(
        """#include <cassert>
#include <cstdint>
#include <string>
#include <vector>

#include "forward/hl_trunk_forward.h"
#include "forward/hl_trunk_host.h"
#include "gradient/hl_trunk_grad.h"
#include "gradient/hl_trunk_grad_host.h"

int main() {
  std::string err;

  HlTrunkConfig fcfg;
  hl_trunk_config_init(&fcfg);
  assert(!hl_trunk::validateConfig(&fcfg, err));
  fcfg.bundle_dir = "/tmp/bundle";
  assert(hl_trunk::validateConfig(&fcfg, err));
  fcfg.struct_size = 0;
  assert(!hl_trunk::validateConfig(&fcfg, err));

  hl_trunk::CarrierLayoutSig sig;
  sig.tokens = 5;
  sig.dense = 24;
  sig.subsets = 1;
  sig.queries = 32;
  sig.keys = 128;
  sig.msa_rows = 4;
  sig.template_has_geom = {0};
  auto plan = hl_trunk::buildCarrierSlabPlan(sig);
  for (const auto& slot : plan.slots) {
    assert((slot.word_offset % 4u) == 0u);
  }

  hl_trunk::LruCache<int> cache(2);
  hl_trunk::AtomCacheKey k1{1, 1, 1, 1, 1, {}}, k2{2, 1, 1, 1, 1, {}}, k3{3, 1, 1, 1, 1, {}};
  int evicted = 0;
  cache.put(k1, 10, [&](int&) { ++evicted; });
  cache.put(k2, 20, [&](int&) { ++evicted; });
  assert(cache.find(k1) != nullptr && *cache.find(k1) == 10);
  cache.put(k3, 30, [&](int&) { ++evicted; });
  assert(evicted == 1 && cache.find(k2) == nullptr && cache.find(k1) != nullptr);

  HlGradConfig gcfg;
  hl_grad_config_init(&gcfg);
  gcfg.bundle_dir = "/tmp/bundle";
  assert(hl_grad::validateConfig(&gcfg, 4u, err));
  assert(!hl_grad::validateConfig(&gcfg, 8u, err));
  gcfg.precision = HL_GRAD_PREC_FP64;
  assert(hl_grad::validateConfig(&gcfg, 8u, err));
  assert(!hl_grad::validateConfig(&gcfg, 4u, err));

  int32_t mask_i32[3] = {0, 1, 0};
  int32_t is_lig[3] = {0, 1, 0};
  float seq_mask[3] = {1.0f, 1.0f, 1.0f};
  std::vector<int32_t> resolved_mask, resolved_tokens;
  assert(hl_grad::resolveDesignMaskHost(3, mask_i32, nullptr, nullptr, 0, resolved_mask, resolved_tokens, err));
  assert(resolved_tokens.size() == 1 && resolved_tokens[0] == 1);
  assert(!hl_grad::checkDesignChemistryHost(resolved_mask, seq_mask, is_lig, nullptr, nullptr, nullptr, err));

  return 0;
}
""",
        encoding="utf-8",
    )

    subprocess.run(
        [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", cuda_dir, probe_cpp, "-o", probe_bin],
        check=True,
    )
    subprocess.run([probe_bin], check=True)
