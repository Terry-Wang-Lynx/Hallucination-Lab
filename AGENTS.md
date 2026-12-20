# Hallucination Lab

Start with the guide for your task. Consult the parameter reference and source files as needed.

## Navigation

| Topic | Guide |
| --- | --- |
| Installation | [docs/getting-started.md](docs/getting-started.md) |
| CUDA setup | [cuda/README.md](cuda/README.md) |
| Examples and design tasks | [examples/README.md](examples/README.md) |
| Built-in task apps (`hallucination-lab-{sbp,vhh,binder,pocket,multichain,denovo,ligand-binder}`) | [SBP](examples/sbp/README.md) · [VHH](examples/vhh/README.md) · [Binder](examples/binder/README.md) · [Pocket](examples/pocket/README.md) · [Multi-chain](examples/multichain/README.md) · [De novo](examples/denovo/README.md) · [Ligand Binder](examples/ligand_binder/README.md) |
| Engine examples | [examples/engine/README.md](examples/engine/README.md) |
| CLI and API | [docs/api-and-cli.md](docs/api-and-cli.md) |
| Batch runtime | [docs/batch-runtime.md](docs/batch-runtime.md) |
| Parameters | [docs/parameter-reference.md](docs/parameter-reference.md) |
| Core math | [docs/core-math.md](docs/core-math.md) |
| Contributing and tests | [docs/contributing.md](docs/contributing.md) |
| Troubleshooting | [docs/known-limitations.md](docs/known-limitations.md) |

## CLI requests vs. task status

- For normal CLI operations, exit `0` means the CLI returned one JSON `Receipt` on `stdout`, not that every request or task succeeded. Exits `1`–`5` write one JSON error `Receipt` to `stderr` with empty `stdout`. As an exception, `--help` and `--version` exit `0` and write plain text to `stderr`.
- Check `request_status` (`DONE` or `ACCEPTED`), and also `run_status` and `payload.batch_status` when applicable.
- In `batch` mode, `continue_on_error` defaults to `true`. A partial failure can return exit `0` with `run_status="FAILED"` and `payload.batch_status="COMPLETED_WITH_FAILURES"`.
- An `ACCEPTED` receipt means only that the request is queued. After an accepted `checkpoint` or `stop` request, use `status` to confirm `payload.snapshots` and `payload.control_requests`. If the run finishes after the request is queued, its entry in `payload.control_requests` can be recorded as `REJECTED`.

## Repository rules

### Model and input scope

- Use only the AlphaFold 3 Trunk and Distogram head. Do not use `DiffusionHead` or `ConfidenceHead`.
- Support only the 20 standard unmodified amino acids and given AF3-supported ligands (CCD, SMILES, and `user_ccd`).
- Explicitly reject nucleic acids, non-standard amino acids, and chemical modifications.

### Open core

- Keep research parameters open through user-supplied `LossProtocol` and `OptimizerProtocol`.
- Do not hardcode application-specific loss libraries in `src/hallucination_lab/core/`.

### Module boundaries and imports

- Keep `contracts/` (`hallucination_lab.contracts`), `core/alphabet.py`, and their submodules restricted to the Python standard library, allowing only one-way, cycle-free imports within `contracts/`.
- Non-compute modules (`hallucination_lab`, `contracts`, `core`, `core.alphabet`, `config`, `results`, `storage`, `reports`, `runtime`, `api`, `cli`, and their submodules including `runtime.batch` and `results.reports`) must not eagerly import `jax`, `numpy`, or `alphafold3`.
- Importing those non-compute modules must not initialize accelerators.
- Keep `core/` dependencies one-way. Modules in `core/` may import only `contracts` and sibling `core/` modules.
- Do not import `api`, `cli`, `runtime`, `storage`, `results`, `reports`, or external apps from `core/`.

### Static configs

- Keep `version = 1` TOML and JSON config files non-executable.
- Bind extensions explicitly through CLI flags or `ExtensionBindings`.

### Compute defaults

- Default to `balanced_cuda` with `auto` execution mode.
- In `balanced_cuda`, run the non-differentiable recycle prefix in FP16/BF16 and the differentiable final recycle in TF32. Keep design variables, loss, and optimizer in FP32.
- Keep `native` as the reference.
- Keep the `balanced_jax`, `fast`, `speed`/`memory`, and `bf16`/`tf32`/`fp32` overrides.

### Fallbacks, numerics, and CUDA

- Disclose JAX fallbacks in preflight previews, manifests, and reports.
- Do not suppress NaNs.
- Do not relax tolerances after failures.
- Keep `cuda/` rebuildable from source without weights or host paths.

### Test isolation

- Run FP64 core unit tests and default-precision tests in separate Python processes so `jax_enable_x64` does not leak across suites.

### Workspace hygiene

- Store caches and temporary test outputs in the project-local `.tmp/` directory.
- Do not write to `/tmp`.
- Leave external read-only environments untouched.
- Do not commit credentials, model weights, or local host paths.
- Do not commit private archives or scratch artifacts.
