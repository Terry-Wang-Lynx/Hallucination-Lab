# Hallucination Lab

Start with the guide for your task. Open the parameter reference and source files as needed.

## Navigation

- **Install & CUDA** [docs/getting-started.md](docs/getting-started.md) [cuda/README.md](cuda/README.md)
- **Examples** [examples/README.md](examples/README.md)
- **CLI & API** [docs/api-and-cli.md](docs/api-and-cli.md)
- **Batch** [docs/batch-runtime.md](docs/batch-runtime.md)
- **Parameters (as needed)** [docs/parameter-reference.md](docs/parameter-reference.md)
- **Math** [docs/core-math.md](docs/core-math.md)
- **Contributing, tests & troubleshooting** [docs/contributing.md](docs/contributing.md) [docs/known-limitations.md](docs/known-limitations.md)

## CLI requests vs. task status

- For CLI operations, read one JSON `Receipt` from `stdout` on exit `0` or from `stderr` on exits `1`–`5`. The help and version flags print plain text.
- Check `request_status` for `DONE`, `ACCEPTED` or `REJECTED`. Read `run_status` for the actual outcome.
- In `batch` mode, `continue_on_error` defaults to `true`. A partial failure can return exit `0` with `run_status="FAILED"` and `payload.batch_status="COMPLETED_WITH_FAILURES"`.
- After an accepted `checkpoint` or `stop` request, use `status` to confirm the snapshot or the terminal state.

## Repository rules

- **Scope:** AlphaFold 3 Trunk and Distogram head only (never `DiffusionHead` or `ConfidenceHead`). Support only the 20 standard unmodified amino acids plus given AF3-supported ligands (CCD, SMILES, `user_ccd`). Explicitly reject nucleic acids, non-standard amino acids, and chemical modifications.
- **Open core:** Keep research parameters open via user-supplied `LossProtocol` and `OptimizerProtocol`. Never hardcode application-specific loss libraries in `src/hallucination_lab/core/`.
- **Stdlib & lazy imports:** `contracts.py` and `core/alphabet.py` are stdlib-only. Non-compute modules (`hallucination_lab`, `contracts`, `core`, `core.alphabet`, `config`, `results`, `storage`, `reports`, `runtime`, `api`, `cli`, `_batch`) must not eagerly import `jax`, `numpy`, or `alphafold3`, or initialize accelerators.
- **One-way `core/`:** `core/` imports only `contracts.py` and sibling `core/` modules—never `api`, `cli`, `runtime`, `_batch`, `storage`, `reports`, or external apps.
- **Static configs:** Keep `version = 1` TOML/JSON configs non-executable. Bind extensions explicitly via CLI flags or `ExtensionBindings`.
- **Compute defaults:** Default to `balanced_cuda` (FP16/BF16 non-differentiable recycle prefix, TF32 differentiable final recycle, FP32 design variables, loss, and optimizer, `auto` execution mode). Keep `native` as reference and preserve `balanced_jax`, `fast`, `speed`/`memory`, and `bf16`/`tf32`/`fp32` overrides.
- **Fallbacks, NaNs & CUDA:** Disclose JAX fallbacks in preflight previews, manifests, and reports. Never suppress NaNs or relax tolerances after failures. Keep `cuda/` rebuildable from source without weights or host paths.
- **Test isolation:** Run FP64 core unit tests and default-precision tests in separate Python processes so `jax_enable_x64` never leaks across suites.
- **Hygiene:** Keep caches and temporary test outputs in project-local `.tmp/`. Never write to `/tmp`, mutate external read-only environments, or commit private archives, local host paths, credentials, model weights, or scratch artifacts.
