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

  hl_trunk::GraphKey full, pair_only;
  assert(full == pair_only);
  pair_only.pair_only = true;
  assert(full != pair_only);
  HlTrunkDeviceView view{};
  HlGradPrevState prev{};
  float pair = 1.f;
  view.tokens = 1;
  view.pair_dtype = HL_TRUNK_DTYPE_F32;
  assert(hl_grad_prev_from_prefix_view(&view, 0, &prev) == HL_GRAD_ERR_STATE);
  view.pair = &pair;
  assert(hl_grad_prev_from_prefix_view(&view, 0, &prev) == HL_GRAD_OK);
  assert(prev.prev_pair == view.pair && prev.prev_single == nullptr);
  assert(hl_grad::validatePrevState(&prev, 1, err));
  float single = 2.f;
  view.single = &single;
  assert(hl_grad_prev_from_prefix_view(&view, 0, &prev) == HL_GRAD_OK);
  assert(prev.prev_single == view.single);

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


@pytest.mark.skipif(os.environ.get("HL_TEST_PAIRFORMER_CUDA") != "1",
                    reason="opt-in CUDA integration test requires a GPU and local AF3 weights")
def test_pairformer_distogram_vjp_cuda():
    """Check the stock distogram dependency and rematerialization on synthetic tensors."""
    import ctypes as c

    import numpy as np

    from hallucination_lab import environment
    from hallucination_lab.backends import cuda_runtime as cuda

    bundle, error = cuda.try_resolve_verified_bundle(environment.weights_path())
    assert bundle is not None, error
    runtime = cuda.CudaRuntime(bundle, fwd_precision="FP16_BF16", grad_precision="TF32")
    try:
        assert hasattr(runtime._grad_lib, "hl_grad_vjp_parked")
        fn = runtime._grad_lib.hl_grad_pairformer_vjp
        fp = cuda._c_f32_p
        fn.argtypes = [
            c.c_void_p, c.c_int32, c.c_void_p, c.c_int32, fp, fp, fp, c.c_int32,
            c.POINTER(cuda._CGradRunOptions), fp, fp, fp, c.c_int32, c.POINTER(cuda._CGradStats),
        ]
        fn.restype = c.c_int32
        for size, padding in ((64, 0), (65, 3), (96, 1), (352, 0), (352, 1), (352, 19), (352, -1)):
            rng = np.random.default_rng(811 + size)
            pair = rng.standard_normal((size, size, 128), dtype=np.float32) * np.float32(0.21)
            mask = np.ones(size, dtype=np.float32)
            if padding == -1:
                mask[3::17] = 0  # Exercise both attention directions with interior holes.
            else:
                mask[size - padding:] = 0
            delta = rng.standard_normal((size, size, 64), dtype=np.float32) * np.float32(1e-4)
            precisions = (cuda.GradPrecision.FP32, cuda.GradPrecision.TF32)
            for precision in precisions if size < 352 else (cuda.GradPrecision.TF32,):
                reference = None
                for keep in (0, 1):
                    single = rng.standard_normal((size, 384), dtype=np.float32)
                    logits, dpair, dsingle = (np.full_like(x, np.nan) for x in (delta, pair, single))
                    opts = cuda._CGradRunOptions(
                        struct_size=c.sizeof(cuda._CGradRunOptions),
                        precision_override=int(precision), keep_pf_saves_override=keep,
                        strict_distogram_f32=1, check_finite=1,
                    )
                    stats = cuda._CGradStats()
                    rc = fn(
                        runtime._grad_handle, size, pair.ctypes.data, int(cuda.PairDtype.F32),
                        cuda._f32_p(single), cuda._f32_p(mask), cuda._f32_p(delta),
                        int(cuda.MemorySpace.HOST), c.byref(opts),
                        cuda._f32_p(logits), cuda._f32_p(dpair), cuda._f32_p(dsingle),
                        int(cuda.MemorySpace.HOST), c.byref(stats),
                    )
                    runtime._check_grad(rc, "hl_grad_pairformer_vjp")
                    assert stats.precision_used == precision and stats.keep_pf_saves_used == keep
                    assert stats.strict_distogram_f32 and np.all(dsingle == 0)
                    assert np.isfinite(logits).all() and np.isfinite(dpair).all()
                    assert np.any(dpair != 0)
                    if reference is None:
                        reference = logits, dpair
                    else:
                        np.testing.assert_array_equal(logits, reference[0])
                        np.testing.assert_array_equal(dpair, reference[1])
    finally:
        runtime.close()


@pytest.mark.skipif(os.environ.get("HL_TEST_PAIRFORMER_CUDA") != "1",
                    reason="opt-in CUDA integration test requires a GPU and local AF3 weights")
@pytest.mark.parametrize("bucket", [128, 352])
def test_pairformer_checkpoint_replay(monkeypatch, bucket):
    """A displaced state must give the same pullback as a fresh forward."""
    import ctypes as c

    import numpy as np

    import hallucination_lab as hl
    from hallucination_lab.backends.cuda_runtime import CudaRuntime
    from hallucination_lab.backends.resident_runtime import ResidentRuntime

    monkeypatch.setenv("HALLUCINATION_LAB_PARK_PAIRS", "1")
    task = hl.Task(
        "denovo", input="example", backend="cuda", eval_recycle_count=2, token_buckets=[bucket],
    )
    inputs = []
    forward = CudaRuntime.forward_and_save

    def capture(self, carrier, hybrid, **kwargs):
        inputs.append((carrier, hybrid))
        return forward(self, carrier, hybrid, **kwargs)

    monkeypatch.setattr(CudaRuntime, "forward_and_save", capture)
    with ResidentRuntime() as session:
        for residue in ("A", "L"):
            task.score({"denovo": residue * 100}, runtime=session)
        rt = session._cuda_runtime
        first, second = inputs
        assert first[0].tokens == bucket
        if os.getenv("HL_CUDA_ADA352") == "1":
            manifest = rt.bundle.cuda_dir / "cuda_build_manifest.json"
            assert json.loads(manifest.read_text())["ada352"] == 1
        assert rt._park_enabled and rt._fwd_lib.hl_trunk_run_pair_only

        def prefix():
            return rt._run_prefix_recycles(*first, recycles=2, rng_seed_u64=0)

        view, pair, _ = prefix()
        assert not view.single
        with monkeypatch.context() as patch:
            patch.setattr(rt._fwd_lib, "hl_trunk_run_pair_only", None)
            full, reference, _ = prefix()
            assert full.single
            np.testing.assert_array_equal(reference, pair)

        def pullback(generation, previous):
            return rt.backward_three_channel(
                delta, carrier=first[0], hyb=first[1],
                saved_generation=generation, prev_host_fallback=previous,
            )

        logits, generation, previous = forward(rt, *first, recycles=2, rng_seed_u64=0)
        delta = np.random.default_rng(42).standard_normal(logits.shape, dtype=np.float32) * 1e-4
        expected = pullback(generation, previous)
        with rt.track_traced_ctx_scope():
            _, generation, previous = forward(rt, *first, recycles=2, rng_seed_u64=0)
            forward(rt, *second, recycles=2, rng_seed_u64=0)
            assert rt._parked_pair is not None
            assert rt._parked_pair.generation == generation
            stored = c.c_int32()
            assert rt._grad_lib.hl_grad_park_pairs(rt._grad_handle, generation, c.byref(stored)) == 0
            assert not stored.value
            actual = pullback(generation, previous)
            assert rt._parked_pair is None
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)

        # Changing an input in place must never return an unrelated gradient.
        with rt.track_traced_ctx_scope():
            _, generation, previous = forward(rt, *first, recycles=2, rng_seed_u64=0)
            forward(rt, *second, recycles=2, rng_seed_u64=0)
            previous[0][0, 0, 0] += 4
            with pytest.raises(RuntimeError, match="input or mask mismatch"):
                pullback(generation, previous)
