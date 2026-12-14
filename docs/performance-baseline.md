# Hallucination Lab · PR1 Performance Baseline (M6)

This document establishes the reproducible PR1 performance reference baseline for future
PR2 optimization comparisons. All measurements use the unmodified PR1 engine
(`0.1.0.dev0`, zero acceleration edits, zero Diffusion) installed from the standard wheel
into an isolated Python 3.12 environment outside the source checkout, running the three
fixed bio-function-neutral minimal probe examples (`examples/m5_case*.toml`,
`examples.m5_probe_loss:build_distogram_bin_probe`, `bin_index = 31`, `recycle_count = 0`,
`remat_pairformer = true`, `remat_recycle = true`, `precision = native_af3` mixed BF16
compute / FP32 design vars & output).

## 1. Hardware, Software & Measurement Conditions

| Dimension | Specification |
|---|---|
| GPU & Concurrency | NVIDIA GeForce RTX 4090 (24,564 MiB VRAM), one dedicated GPU per process; up to three cases ran concurrently on the same host (separate idle GPUs `0, 1, 2`, with GPU `3` reserved) |
| CPU / Host RAM | Intel Xeon Gold 6240R @ 2.40 GHz (96 logical CPUs), 251 GiB RAM |
| OS / Kernel | Ubuntu Linux x86-64 (`6.8.0-149-generic`, glibc 2.35) |
| Python / Scientific Stack | Python `3.12.11`, official AlphaFold 3 `b2f3d45`, `jax 0.9.1`, `jaxlib 0.9.1`, `jax-cuda12-plugin 0.9.1`, `dm-haiku 0.0.16`, `tokamax 0.0.11`, `numpy 2.4.1`, `rdkit 2025.9.4`, `ml-dtypes 0.5.4`, `absl-py 2.3.1` |
| Allocator & Cache Settings | `JAX_PLATFORMS=cuda`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `PYTHONHASHSEED=0`; fresh empty `JAX_COMPILATION_CACHE_DIR` & `CUDA_CACHE_PATH` for every cold measurement |
| Timing Scope & Non-Additivity | Separate subprocess measurements (`import_probe`, `eval_probe`, `traj_probe`, CLI `run`, CLI `score`) come from distinct runs and **must not be added across processes**. Engine `wall_seconds` (recorded inside `manifest`) excludes outer CLI process launch/exit and is **not** equal to subprocess launch-to-exit wall time. |
| Synchronization | Explicit `jax.block_until_ready(...)` on output arrays (`forward_outputs`, `design_vars`, `optimizer_state`) before stopping timers |
| Compile vs. Execution Separation | Compilation durations recorded via JAX 0.9.1 `jax.monitoring` duration listeners (`jaxpr_trace_duration`, `jaxpr_to_mlir_module_duration`, `backend_compile_duration`). First cold calls are **never** labeled pure compilation time; steady-state windows verify `0` JAX compile events on the measured warm calls/steps. |
| Memory Methodology & Limits | GPU peak reports both JAX BFC allocator `device.memory_stats()["peak_bytes_in_use"]` (exact live BFC peak; excludes CUDA context/cuDNN workspace outside BFC) and external `nvidia-smi --query-compute-apps` polling at `50 ms` interval (a **sampled peak / lower bound**, not an absolute peak; captures driver-level process VRAM including CUDA/cuDNN overhead, but may miss spikes shorter than `50 ms`). Host peak uses Linux kernel `VmHWM` / `ru_maxrss` (exact per-process high-water mark). |

## 2. Cold Startup Breakdown (Fresh Process, Empty Cache)

Stand-alone lazy import is measured in a dedicated CPU subprocess (`import_probe`); the
four startup stages below come from the cold `eval_probe` GPU subprocess (separate process
from `traj_probe` and CLI `run`).

| Case | Valid / Bucket Tokens (`num_msa`) | Standalone `import hallucination_lab` (0 JAX/AF3) | `eval_probe`: `import hallucination_lab` | `eval_probe`: `import jax` + CUDA init | `eval_probe`: Config + `InputPrepare` | `eval_probe`: `af3.bin` Weight Load + Adapter | `eval_probe`: Startup Total to Ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. GFP Binder (`9F22`) | 256 / 256 (`16`) | `16.26 ms` | `0.016 s` | `0.732 s` | `7.833 s` | `4.224 s` | `12.806 s` |
| 2. ALFA-tag + VHH (`6I2G`) | 139 / 144 (`1024`) | `16.48 ms` | `0.016 s` | `0.836 s` | `7.706 s` | `4.498 s` | `13.056 s` |
| 3. NTF2 + Caffeine (`8UQF+CFF`) | 149 / 160 (`1024`) | `16.27 ms` | `0.016 s` | `0.811 s` | `7.737 s` | `4.418 s` | `12.982 s` |

## 3. Pure-Hard Forward Evaluation (`score_candidate`, `recycle = 0`)

Measured inside `eval_probe` (`hard_eval_cache = None`, `atom_map_cache = None`, so each
call runs full `dynamic_argmax` atom featurization + AF3 Trunk + Distogram forward).
Steady-state uses `N = 5` synchronized warm calls after 1 discarded warm-up call, with `0`
JAX compile events verified across all 5 calls. Aggregate throughput is `N / sum(latencies)`
(reciprocal of median `1 / median` is shown separately for reference).

| Case | Cold First Call Wall | Main `jit(_compiled)` Backend Compile | Summed `trace / mlir / backend` Events* | Warm Steady Latency (`mean` / `median`, `min`–`max`, `N=5`, 0 compiles) | Aggregate Throughput `5/sum` (`eval/s` \| `valid` / `bucket tok/s`) | Reciprocal Median `1/med` (`eval/s`) | Peak GPU (JAX BFC / `nvidia-smi` 50 ms sampled) | Peak Host (`VmHWM`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. `9F22` (256/256) | `32.748 s` | `25.187 s` | `2.764 / 1.409 / 27.575 s` | `1.9001 s` / `1.8973 s` (`1.8839`–`1.9214 s`) | `0.5263` \| `134.7 / 134.7` | `0.5271` | `0.674 GB` / `1,608 MiB` | `6,180.3 MiB` |
| 2. `6I2G` (139/144) | `33.457 s` | `26.169 s` | `3.342 / 1.735 / 28.588 s` | `0.9812 s` / `0.9829 s` (`0.9742`–`0.9889 s`) | `1.0191` \| `141.7 / 146.8` | `1.0174` | `0.665 GB` / `1,588 MiB` | `6,136.0 MiB` |
| 3. `8UQF+CFF` (149/160) | `32.787 s` | `25.407 s` | `3.411 / 1.780 / 27.844 s` | `1.0228 s` / `1.0230 s` (`1.0167`–`1.0271 s`) | `0.9777` \| `145.7 / 156.4` | `0.9775` | `0.614 GB` / `1,594 MiB` | `6,127.6 MiB` |

*\*Note*: Summed `jax.monitoring` per-event durations across nested or concurrent sub-compilations can exceed sequential wall time; main `jit(_compiled)` backend compile duration is listed separately alongside event sums.

## 4. End-to-End 4-Step Optimization (`run`) & Warm Steady-State Update Steps

Each case runs its unmodified 4-step M5 schedule (`commit 0` initial pure-hard eval + 3
`soft` update steps + 1 `hard` update step). Warm steady-state update-step timings are
measured inside `traj_probe` via two warm repeats of unmodified public `api.run_in_memory`
reusing the already-compiled `AF3Adapter` (`2 x 4 = 8` update steps = `commits 1..4` per
pass). All **8 warm update steps** had `0` JAX compile events (`event_count == 0`); this
window **excludes** per-pass initialization `commit 0` (in Cases 2 and 3, `warm_pass_1`
`commit 0` still recorded 362 compile/cache events over `9.44 s` / `9.40 s`, while
`warm_pass_2` `commit 0` recorded `0` events in `0.978 s` / `1.008 s`; in Case 1, both warm
`commit 0` calls recorded `0` events in `1.933 s` / `1.946 s`).

### 4.1 End-to-End Timing Summary (By Distinct Measurement Source)

| Case | Default Cold CLI `run`: Engine `wall_seconds`* | Cold CLI `score`: Subprocess Wall (launch-to-exit) | `traj_probe` Cold In-Process Total (`startup` + `4step` in same process) | `traj_probe` Cold `commit 0` / `step 0` (incl. compile; `be=` segment total)† | `traj_probe` Peak GPU (JAX BFC / `nvidia-smi` 50 ms sampled)‡ | Peak Host (`traj_probe` `VmHWM` at read‡ / CLI `run` `max_rss`) |
|---|---:|---:|---:|---:|---:|---:|
| 1. `9F22` (256/256, `msa=16`) | `117.03 s` | `48.23 s` | `121.92 s` (`12.56 + 109.37 s`) | `32.73 s` (`be=27.55 s`) / `68.14 s` (`be=54.63 s`) | `16.032 GB` / `17,072 MiB` | `7,307.6 MiB` / `7,327.9 MiB` |
| 2. `6I2G` (139/144, `msa=1024`) | `108.22 s` | `48.36 s` | `116.79 s` (`12.74 + 104.05 s`) | `33.97 s` (`be=29.14 s`) / `68.84 s` (`be=57.04 s`) | `8.377 GB` / `8,844 MiB` | `7,089.9 MiB` / `6,636.5 MiB` |
| 3. `8UQF+CFF` (149/160, `msa=1024`) | `105.52 s` | `48.63 s` | `115.35 s` (`12.86 + 102.48 s`) | `33.35 s` (`be=28.29 s`) / `67.79 s` (`be=56.62 s`) | `9.666 GB` / `17,046 MiB` | `7,338.0 MiB` / `6,902.7 MiB` |

*\*Note on CLI `run` outer subprocess wall time*: For the three initial default cold CLI `run` executions, outer subprocess launch-to-exit wall time was not persisted because the initial wrapper hit a manifest key error after `hallucination-lab run` exited; only engine `wall_seconds` (`manifest.provenance.resource_metrics.wall_seconds`) is reported for those three runs (not equated with full subprocess time). Where full CLI `run` subprocess launch-to-exit wall time was persisted on Case 1: `XLA_FLAGS="--xla_gpu_autotune_level=0"` empty-cache runs took `131.76 s` / `128.90 s` subprocess wall (`115.06 s` / `112.33 s` engine wall), and cache-copy cross-checks took `121.38 s` (`104.95 s` engine) and `117.34 s` (`101.18 s` engine). Measured CPU CLI `export` (`json` / `markdown`, with verified source immutability): Case 1 `3.116 s` / `3.139 s`, Case 2 `0.367 s` / `0.368 s`, Case 3 `0.397 s` / `0.398 s`.

*†Note on `be=`*: `be=` in column 5 is the summed `backend_compile_duration` across all JAX backend compile events recorded during that segment (not a single main-graph compile event).

*‡Note on `traj_probe` memory columns*: Peak GPU (JAX BFC `peak_bytes_in_use` and `50 ms` `nvidia-smi` sampled peak) in column 6 is taken from `traj_probe` (separate process from CLI `run`); `VmHWM` in column 7 is the Linux kernel high-water mark at the time `/proc/self/status` was read at the end of `traj_probe`.

### 4.2 Warm Steady-State Update Steps (`N = 8` Update Steps, `0` Compile Events, Excludes `commit 0`)

| Case | Warm 8-Step Sum / Mean / Median (`min`–`max`) | Aggregate Throughput `8/sum` (`steps/s` \| `valid` / `bucket tok/s`) | Reciprocal Median `1/med` (`steps/s`) | Measured Cache Regime |
|---|---:|---:|---:|---|
| 1. `9F22` (256/256, `msa=16`) | `22.1341 s` / `2.7668 s` / `2.7575 s` (`2.7491`–`2.7937 s`) | `0.3614` \| `92.5 / 92.5` | `0.3626` | `cache_hit=False` (discrete seq flipped every step: VJP + Adam + `prepare_atom_map` + pure-hard eval) |
| 2. `6I2G` (139/144, `msa=1024`) | `2.7676 s` / `0.3460 s` / `0.3430 s` (`0.3349`–`0.3670 s`) | `2.8905` \| `401.8 / 416.2` | `2.9151` | `cache_hit=True` (discrete seq unchanged across all 4 steps: VJP + Adam; uncached flip-step cost not directly measured) |
| 3. `8UQF+CFF` (149/160, `msa=1024`) | `3.0634 s` / `0.3829 s` / `0.3772 s` (`0.3740`–`0.4081 s`) | `2.6115` \| `389.1 / 417.8` | `2.6512` | `cache_hit=True` (discrete seq unchanged across all 4 steps: VJP + Adam; uncached flip-step cost not directly measured) |

*Memory observation*: In Case 3, the `50 ms` `nvidia-smi` poller observed a `17,046 MiB` driver-level VRAM sample while JAX BFC `peak_bytes_in_use` was `9.666 GB`. A plausible hypothesis (not separately profiled at the CUDA allocator level) is transient driver/workspace or pool allocation outside live BFC tensors.

## 5. Numerical Stability & Cold-Compile Reproducibility Findings

- **Cases 2 (`6I2G`) & 3 (`8UQF+CFF`)**: Clean-env cold CLI runs match historical M5 reference runs strictly on all discrete sequences, fixed residues, ligands, and `final`/`best` commit indices, with maximum scalar absolute differences `9.31e-10` (Case 2) and `0.0` (Case 3), within the pre-registered `1e-4` tolerance.
- **Case 1 (`9F22`) default cold-compile divergence (`FAIL` retained)**: Under default XLA flags with an empty compilation cache, Case 1 starts with identical `commit 0` sequence (`eval_score` diff `1.01e-7`, `grad_norm` diff `1.48e-8`), flips 1 residue at `commit 1` (`E -> D` at position 2 on `init_std = 0.02` random logits), and diverges up to `1.869e-4` (`eval_score`) / `1.927e-4` (`opt_loss`), exceeding `1e-4`. This default cold-compile comparison remains explicitly **`FAIL`**.
  - **Cache-copy cross-check**: Under the same isolated installed wheel environment, copying each full compilation cache directory (`JAX_COMPILATION_CACHE_DIR` including `xla_gpu_per_fusion_autotune_cache_dir`, plus `CUDA_CACHE_PATH`) reproduced each respective source run (`0.0` diff on recorded scalars and identical 5-step sequences for both Run A vs. M5 and Run B vs. the new cold run). Both runs still wrote 3 new `jit__compiled` files (not a full cache hit), while `xla_gpu_per_fusion_autotune_cache_dir` had 0 new entries and 50 of 323 identically named entries differed between the two original empty-cache builds. These observations support sensitivity to compilation-cache state rather than wheel-installation drift, without isolating every cache factor or single operator.
  - **Fixed-compile option tested (`XLA_FLAGS="--xla_gpu_autotune_level=0"`)**: In one tested approach without changing engine code or config, two independent empty-cache CLI runs of Case 1 on the same RTX 4090 in the same environment matched strictly on all 5 discrete sequences, `final`/`best`, and all three recorded scalar series (`eval_score`, `opt_loss`, `grad_norm` max diff `0.0`; subprocess wall `131.76 s` / `128.90 s`, engine wall `115.06 s` / `112.33 s`). Its trajectory differs from both default autotuned runs, and this test does not establish a general guarantee across other hardware, software versions, or uncompared internal tensors; see [known-limitations.md](known-limitations.md).

## 6. Shortest Reproduction Steps (Outside the Development Tree)

After installing `hallucination-lab` into an isolated Python 3.12 environment with official
AlphaFold 3 (`b2f3d45`) and extracting `examples/` from `hallucination_lab-0.1.0.dev0.tar.gz`:

```sh
# Use fresh empty cache dirs and an explicit idle GPU
mkdir -p ./repro_tmp ./repro_xdg ./repro_jax ./repro_cuda
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 \
TMPDIR="$PWD/repro_tmp" XDG_CACHE_HOME="$PWD/repro_xdg" \
JAX_COMPILATION_CACHE_DIR="$PWD/repro_jax" CUDA_CACHE_PATH="$PWD/repro_cuda" \
PYTHONPATH="$PWD" hallucination-lab run \
  --config examples/m5_case2_vhh_alfa_6i2g.toml \
  --output ./repro_run_case2 \
  --set 'model.weights_path="/path/to/af3.bin"' \
  --loss-impl examples.m5_probe_loss:build_distogram_bin_probe
```

Setting `XLA_FLAGS="--xla_gpu_autotune_level=0"` matched in two tested empty-cache Case 1
runs on the same RTX 4090/environment; it is not a general reproducibility guarantee, and
default Case 1 cold-compile remains `FAIL` (see [known-limitations.md](known-limitations.md)).

## 7. Independent Offline Recomputation, Comparison & Resampling Scope

Both `examples/benchmark_summary.py` (pure Python standard library, no AF3/JAX imports)
and `examples/m6_baseline_metrics.json` (sanitized raw M6 timing, compile, memory, and
cache-hit numbers—no sequences, conformations, paths, accounts, hostnames, or private IDs)
are shipped in `examples/` inside the source distribution (`sdist`).

```sh
# 1. Independently recompute Tables 2, 3, 4.1, and 4.2 from archived M6 numbers (CPU/offline)
python3 examples/benchmark_summary.py examples/m6_baseline_metrics.json
python3 examples/benchmark_summary.py examples/m6_baseline_metrics.json --json

# 2. Compare a newly measured same-schema JSON dataset against the PR1 M6 baseline
python3 examples/benchmark_summary.py --compare /path/to/new_metrics.json examples/m6_baseline_metrics.json

# 3. Generic process launch-to-exit timing helper (works on any local command)
python3 examples/benchmark_summary.py --time-cmd --repeats 3 -- python3 -c "sum(range(50000))"
```

- **Archived recomputation**: Running `benchmark_summary.py` on `m6_baseline_metrics.json`
  verifies all published summary statistics, throughputs, unit conversions (`GB`/`MiB`),
  zero-compile checks, cache-hit regimes, and separated CLI columns offline without a GPU.
- **Live resampling boundary**: `benchmark_summary.py` (`--time-cmd` and importable
  `stage_timer`) is a generic timing utility—not a model runner. Re-sampling CLI wall times
  or the full multi-table GPU baseline requires installing official AlphaFold 3 (`b2f3d45`)
  and legally obtained `af3.bin` weights on an idle GPU and collecting separate subprocess
  measurements (`import_probe`, `eval_probe`, `traj_probe`, CLI `run`/`score`/`export`); a
  single `hallucination-lab run` CLI invocation does **not** reproduce the full multi-process
  baseline tables.
