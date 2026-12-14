# Hallucination Lab · Known Limitations & Deferred Items (PR1)

This document records verified engineering limitations, deferred work, and scope
boundaries for the PR1 reference engine (`0.1.0.dev0`). None of the items below are hidden
or reclassified as passed.

## 1. Cross-Compilation-Graph Numerical Consistency (Deferred to PR2)

- **Observation**: Under identical precision/kernel policy and compilation path, forward
  outputs match unmodified official AlphaFold 3 (`b2f3d45`) Trunk + Distogram within
  verified tolerances (`logits <= 1e-5`, `probs <= 1e-6`, `contact_probs <= 1e-6`), and
  reverse-mode gradients pass independent JVP, Two-Pass, and calibrated finite-difference
  checks. Across *different* XLA compilation graphs for mathematically equivalent
  computations (e.g., pure forward vs. `value_and_grad`, JVP vs. VJP primals, `remat` on
  vs. off, or differing recycle scan / `stop_gradient` decompositions in `float32`),
  compiler fusion and floating-point reassociation can introduce small discrepancies in
  distogram logits and scalar primal values that exceed a strict cross-graph `1e-4`
  threshold in supplementary checks (e.g., up to `1.45e-4` raw scalar primal difference in
  fixed-MSA supplementary checks; `3.26e-6`–`1.56e-5` observed on hard steps of the three
  minimal examples).
- **Status**: Dedicated cross-compilation-graph numerical stabilization is explicitly
  deferred to **PR2**. The downstream effect of cross-graph differences on long multi-step
  trajectories, logit-sensitive custom losses, and design quality is **unverified**; small
  single-step probability differences do not prove full-trajectory invariance.

## 1b. Default Cold-Compile Reproducibility Sensitivity Across Empty Caches

- **Observation**: Across independent empty-cache cold compilations on the same RTX 4090
  under default XLA flags, Case 1 (`9F22` GFP Binder, flat random-start logits with
  `init_std = 0.02`) showed an initial `~1e-8`–`1e-7` difference at `commit 0` / `step 0`,
  flipped one discrete `argmax` residue at `commit 1`, and diverged up to `1.869e-4` in
  `eval_score` (`1.927e-4` in `opt_loss`) vs. the historical M5 cold compilation (exceeding
  `1e-4`; retained explicitly as **`FAIL`** under default flags). In cache-copy
  cross-checks using the same isolated installed wheel, copying each full compilation
  cache directory (`JAX_COMPILATION_CACHE_DIR` including
  `xla_gpu_per_fusion_autotune_cache_dir`, plus `CUDA_CACHE_PATH`) reproduced each
  respective trajectory (`0.0` diff on recorded scalars and identical sequences), while
  both runs still wrote 3 new `jit__compiled` files (not a full cache hit) and 50 of 323
  identically named autotune entries differed between the two original empty-cache builds.
  This supports dependence on compilation-cache state rather than wheel packaging, without
  isolating every cache factor or single operator.
- **Tested fixed-compile option & limits**: Passing `XLA_FLAGS="--xla_gpu_autotune_level=0"`
  is one empirically tested option without modifying engine code or configuration: across 2
  independent empty-cache CLI runs of Case 1 on the same RTX 4090 in the same environment,
  all 5 discrete sequences, `final`/`best`, and the three recorded scalar series
  (`eval_score`, `opt_loss`, `grad_norm`) matched (`0.0` observed diff). This produces a
  discrete trajectory different from both default autotuned runs, does not verify general
  cross-hardware or cross-version reproducibility, and does not cover uncompared internal
  tensors or cross-compilation-graph differences.

## 2. 24 GB GPU VRAM Scaling Limit (372-Token GFP-VHH Failure Retained as `FAIL`)

- **Observation**: On a 24 GB NVIDIA GeForce RTX 4090 (`XLA_PYTHON_CLIENT_PREALLOCATE=false`),
  a larger 372-token complex (`3OGO` GFP + VHH) passes pure-hard forward (`commit_000000`)
  but **fails** reverse-mode optimization even with `remat_pairformer = true` and
  `remat_recycle = true`. Later attempts recorded explicit GPU out-of-memory allocation
  failures, while earlier abnormal exits were accompanied by memory warnings; not every
  earlier failure can be attributed solely to one single cause. That original failure is
  retained as **`FAIL`** (not reclassified as pass).
- **Status**: The PR1 VHH example uses the smaller `6I2G` (NbALFA VHH + ALFA-tag, 139
  tokens, bucket `[144]`, `num_msa = 1024`). Reverse-mode memory scaling for larger
  complexes ($\gtrsim 350$ tokens at default `num_msa = 1024`) on 24 GB GPUs remains an
  open limitation and a target for PR2 performance/memory engineering (un-rematted
  `msa_stack` is a plausible contributing factor to be investigated in PR2).

## 3. Minimal Example Conditions & Non-Equivalence Boundaries

- **Case 1 (`9F22` GFP Binder, 256 tokens)**: Uses a 15-residue random-start demo chain
  and single-row query-only input with explicit `model.num_msa = 16` (no valid MSA rows
  are truncated, as valid depth is 1; numerical equivalence to `model.num_msa = 1024` is
  **not** claimed). Engine default remains `model.num_msa = 1024`.
- **Case 2 (`6I2G` NbALFA VHH + ALFA-tag, 139 tokens)**: In `6I2G.cif`, chain `B` terminal
  prolines are chemically modified (`N7P` / `LPD`). Because PR1 supports only the 20
  standard unmodified amino acids, both are represented as unmodified `Pro` (`P`,
  `PSRLEEELRRRLTEP`); chemical terminal modifications are **not** modeled.
- **Neutral probe loss only**: All three PR1 minimal examples use the bio-function-neutral
  single-bin Distogram probe (`examples.m5_probe_loss:build_distogram_bin_probe`,
  `bin_index = 31`). They verify software execution, gradient flow, fixed-region
  invariance, `final`/`best`, `score`, `checkpoint`/`resume`, and `export` only—**not**
  binding affinity, design quality, or experimental biological function.
- **Custom optimizer GPU coverage**: Custom Loss replacement is verified on both CPU and
  real AF3 GPU; custom Optimizer replacement (`ClippedRMSPropOptimizer`) is verified
  end-to-end with cross-process `resume` on CPU and contract tests, while the three GPU
  examples use the built-in `AdamOptimizer`.

## 4. Non-Blocking Diagnostic Ordering Note (P2)

- When a malformed inline `problem.init_vars` mapping and a missing `problem.init_vars_path`
  are supplied simultaneously, the reported error precedence differs slightly from other
  mutually exclusive input combinations. Invalid input is still rejected with a non-zero
  exit code and zero writes; valid runs and numerical outputs are unaffected.

## 5. Precision, Scientific, and PR1 Scope Boundaries

- **Precision**: AF3 trunk numerical verification covers FP32 design-variable profiles
  (`native_af3` mixed BF16 compute and `fp32_verification`). `fp64_unit` applies solely to
  core algebraic unit tests (AF3 trunk explicitly rejects `float64`). Untested `bfloat16`
  design variables carry no global numerical accuracy guarantee.
- **Scientific interpretation**: Distogram outputs are reflection-invariant distance
  distributions; they do **not** prove 3D chirality, binding affinity, or experimental
  biological efficacy. All computational predictions remain **experimentally unverified**.
- **External prerequisites**: Official unmodified AlphaFold 3 (`b2f3d45`) and legally
  obtained `af3.bin` weights are explicit external prerequisites not bundled into the
  `hallucination-lab` wheel or sdist.
- **Out of PR1 scope (deferred or separate tracks)**:
  - Performance acceleration, kernel fusion, and `msa_stack` rematerialization (PR2).
  - Application-specific losses/optimizers for general Binder, Antibody, Small-Molecule
    Pocket, and general Protein Design (separate follow-up application PRs).
  - Small-molecule de novo hallucination (separate long-term track; PR1/PR2 only condition
    on given ligands).
  - Continuous local template strength control (separate follow-up track) and extra
    chirality constraints (deferred).
  - DNA, RNA, non-standard amino acids, PTMs, automatic MSA/template search, other model
    backends, GUI, cluster scheduling, and workflow orchestration platforms.
