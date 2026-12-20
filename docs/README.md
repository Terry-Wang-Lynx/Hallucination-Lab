# Hallucination Lab

Protein sequence design with AlphaFold 3 distograms; guides include copyable **AI prompts** for assistants with terminal access.

- **[Installation](getting-started/install.md)** — Set up the shared environment and verify with `hl doctor`.
- **[Quickstart](getting-started/quickstart.md)** — Check and run the bundled De novo Design example.
- **[Example output](user-guide/report.md)** — Preview a simulated report, Final, Best, and output files without a GPU.
- **[Use your own inputs](user-guide/inputs.md)** — Create a task file with `hl init` and check inputs before running.
- **[Developer guide](developer-guide/README.md)** — Use the Python API, custom losses, or lower-level engine.

## Design tasks

Each guide covers a runnable example, input fields, and outputs. [Compare tasks](../examples/README.md)

| Starting point | Design goal | Guide |
| --- | --- | --- |
| Length or sequence | Design a single chain or redesign an existing sequence. | [De novo Design](../examples/denovo/README.md) |
| Protein target | Design a binder for a target or redesign an existing one. | [Protein Binder Design](../examples/binder/README.md) |
| Nanobody | Redesign selected CDRs while keeping the framework fixed. | [VHH Design](../examples/vhh/README.md) |
| Small molecule | Design or redesign a protein that binds a small molecule. | [Ligand Binder Design](../examples/ligand_binder/README.md) |
| Protein scaffold | Create or reshape a small-molecule binding pocket. | [Pocket Design](../examples/pocket/README.md) |
| Multiple chains | Jointly design interacting chains, with optional symmetry. | [Multi-chain Design](../examples/multichain/README.md) |
| Solute-binding protein | Design one sequence for both open and ligand-bound closed states. | [Multi-state Design](../examples/sbp/README.md) |

## Runs and results

- **[Running tasks](user-guide/running.md)** — Backends, batches, resuming, and live status.
- **[Read results](user-guide/results.md)** — Output files, sequences, Final, and Best.
- **[FAQ](user-guide/faq.md)** — Common setup, path, and run errors.
- **[CLI reference](reference/cli.md)** — `hl` and `hallucination-lab` commands, options, and exit codes.

## Reference and development

- **[Python API](reference/api.md)** — Load tasks, preview plans, run in memory, and open saved runs.
- **[Parameters](reference/parameters.md)** — Full configuration fields and defaults.
- **[Architecture](developer-guide/architecture.md)** — Execution flow, backends, and module boundaries.
- **[Mathematical definitions](developer-guide/math.md)** — Tensor axes, distance bins, gradients, and ranking rules.
- **[Engine examples](../examples/engine/README.md)** — Custom losses, extensions, and lower-level workflows.
- **[CUDA setup](../cuda/README.md)** — Optional native CUDA build and weight export.
- **[Contributing](developer-guide/contributing.md)** — Development environment and test suites.
- **[Agent guide](../AGENTS.md)** — Rules for assistants checking or running tasks.
