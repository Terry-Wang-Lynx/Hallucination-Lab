# Choose a task

Hallucination Lab provides seven built-in design tasks through the `hl` command. Open any task guide below to run its bundled `example.toml` or supply your own inputs.

| Design task | Task key | Description |
| --- | --- | --- |
| [De novo Design](denovo/README.md) | `denovo` | Design a single protein chain from scratch by length, or redesign an existing chain in full or in part. |
| [Protein Binder Design](binder/README.md) | `binder` | Design a new binder or redesign an existing binder against a fixed single- or multi-chain protein target. |
| [VHH Design](vhh/README.md) | `vhh` | Redesign manually annotated CDR positions on a nanobody (VHH) while keeping the framework and target fixed. |
| [Ligand Binder Design](ligand_binder/README.md) | `ligand_binder` | Design a new protein or redesign an existing chain to bind one or more fixed ligands without a pre-specified pocket. |
| [Pocket Design](pocket/README.md) | `pocket` | Redesign an existing pocket or create a new small-molecule pocket on an existing protein scaffold. |
| [Multi-chain Design](multichain/README.md) | `multichain` | Jointly design multiple protein chains by specifying interacting chain pairs, with optional symmetry. |
| [Multi-state Design](sbp/README.md) | `sbp` | Design one sequence for both the open (`apo`) and ligand-bound (`holo`) states of a solute-binding protein (SBP). |

> **AI prompt** Based on my goal and existing files, tell me which built-in Hallucination Lab task fits best, explain what its `example.toml` sets up, list the required inputs, and link to its guide. Read-only; do not create files or start a run.

For custom extensions, lower-level batch queues, or the in-memory Python API, see [Engine examples](engine/README.md).

[Quickstart](../docs/getting-started/quickstart.md) · [Inputs](../docs/user-guide/inputs.md) · [Running](../docs/user-guide/running.md) · [Results](../docs/user-guide/results.md) · [Documentation](../docs/README.md) · [简体中文](README.zh-CN.md)
